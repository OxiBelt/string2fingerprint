//! Scores a binary corpus or measures bounded rewrite searches over attacks.
//!
//! Usage: `robustness_probe --corpus PATH (--preset NAME | --model FILE
//! --thresholds FILE) --mode score|evade [--budget N] [--seed N] [--dilute]
//! [--context] [--fields]`.
//!
//! Each corpus record is a little-endian `u32` payload length, one label-mask
//! byte, and that many payload bytes. Output contains numeric TSV only; payload
//! bytes are never written. Record indexes are zero-based.

use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use string2fingerprint::evasion::{Rewrite, Search};
use string2fingerprint::model::Model;
use string2fingerprint::{Category, CategorySet, Detector, Preset, Scorer, Thresholds};

const MAX_RECORD_BYTES: usize = 65_536;
const MAX_RECORDS: usize = 1_000_000;
// The format has at most four layers and hidden dimensions of 256. This cap
// exceeds the largest valid encoding while bounding reads before validation.
const MAX_MODEL_FILE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Score,
    Evade,
}

#[derive(Debug, PartialEq, Eq)]
struct Options {
    corpus: PathBuf,
    preset: Option<Preset>,
    model: Option<PathBuf>,
    thresholds: Option<PathBuf>,
    mode: Mode,
    budget: usize,
    seed: u64,
    dilute: bool,
    context: bool,
    fields: bool,
}

fn parse(arguments: &[String]) -> Result<Options, &'static str> {
    let mut corpus = None;
    let mut preset = None;
    let mut model = None;
    let mut thresholds = None;
    let mut mode = None;
    let mut budget = 2000;
    let mut seed = 0;
    let mut dilute = false;
    let mut context = false;
    let mut fields = false;
    let mut index = 0;

    while index < arguments.len() {
        let argument = arguments[index].as_str();
        index += 1;
        match argument {
            "--corpus" => corpus = Some(PathBuf::from(option_value(arguments, &mut index)?)),
            "--preset" => {
                preset = Some(
                    Preset::from_name(option_value(arguments, &mut index)?)
                        .ok_or("invalid preset")?,
                );
            }
            "--model" => model = Some(PathBuf::from(option_value(arguments, &mut index)?)),
            "--thresholds" => {
                thresholds = Some(PathBuf::from(option_value(arguments, &mut index)?));
            }
            "--mode" => {
                mode = Some(match option_value(arguments, &mut index)? {
                    "score" => Mode::Score,
                    "evade" => Mode::Evade,
                    _ => return Err("invalid mode"),
                });
            }
            "--budget" => {
                budget = option_value(arguments, &mut index)?
                    .parse()
                    .map_err(|_| "invalid budget")?;
            }
            "--seed" => {
                seed = option_value(arguments, &mut index)?
                    .parse()
                    .map_err(|_| "invalid seed")?;
            }
            "--dilute" => dilute = true,
            "--context" => context = true,
            "--fields" => fields = true,
            _ => return Err("invalid argument"),
        }
    }

    let corpus = corpus.ok_or("missing corpus")?;
    let mode = mode.ok_or("missing mode")?;
    let custom_any = model.is_some() || thresholds.is_some();
    if custom_any {
        if preset.is_some() || model.is_none() || thresholds.is_none() {
            return Err("select one preset or both custom files");
        }
    } else if preset.is_none() {
        return Err("missing model selection");
    }

    Ok(Options {
        corpus,
        preset,
        model,
        thresholds,
        mode,
        budget,
        seed,
        dilute,
        context,
        fields,
    })
}

fn option_value<'a>(arguments: &'a [String], index: &mut usize) -> Result<&'a str, &'static str> {
    let value = arguments.get(*index).ok_or("missing option value")?;
    *index += 1;
    Ok(value)
}

fn fixed_read_error(_: io::Error) -> &'static str {
    "input file error"
}

fn parse_thresholds(bytes: &[u8]) -> Result<Thresholds, &'static str> {
    let encoded: [u8; Thresholds::BYTES] =
        bytes.try_into().map_err(|_| "invalid thresholds file")?;
    Thresholds::from_bytes(&encoded).ok_or("invalid thresholds file")
}

fn read_bounded(reader: &mut impl Read, limit: usize) -> Result<Vec<u8>, &'static str> {
    let mut bytes = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(fixed_read_error)?;
    if bytes.len() > limit {
        return Err("input file too large");
    }
    Ok(bytes)
}

fn read_bounded_file(path: &Path, limit: usize) -> Result<Vec<u8>, &'static str> {
    let mut file = File::open(path).map_err(fixed_read_error)?;
    read_bounded(&mut file, limit)
}

fn load_detector(options: &Options) -> Result<Detector, &'static str> {
    if let Some(preset) = options.preset {
        return Ok(Detector::with_preset(preset));
    }

    let model_bytes = read_bounded_file(
        options.model.as_ref().ok_or("missing model")?,
        MAX_MODEL_FILE_BYTES,
    )?;
    let model = Model::from_bytes(&model_bytes).map_err(|_| "invalid model file")?;
    let threshold_bytes = read_bounded_file(
        options.thresholds.as_ref().ok_or("missing thresholds")?,
        Thresholds::BYTES,
    )?;
    let thresholds = parse_thresholds(&threshold_bytes)?;
    Ok(Detector::from_parts(Scorer::with_model(model), thresholds))
}

/// Reads one bounded record. `Ok(None)` means clean EOF before a new header.
fn read_record(reader: &mut impl Read) -> Result<Option<(u8, Vec<u8>)>, &'static str> {
    let mut header = [0u8; 5];
    loop {
        match reader.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(1) => break,
            Ok(_) => unreachable!("one-byte read cannot return more than one byte"),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("corpus read error"),
        }
    }
    reader
        .read_exact(&mut header[1..])
        .map_err(|_| "truncated corpus record")?;
    let length = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    if length > MAX_RECORD_BYTES {
        return Err("corpus record too large");
    }
    let mut payload = vec![0; length];
    reader
        .read_exact(&mut payload)
        .map_err(|_| "truncated corpus record")?;
    Ok(Some((header[4], payload)))
}

fn write_score_row(
    out: &mut impl Write,
    index: usize,
    labels: u8,
    detector: &Detector,
    payload: &[u8],
) -> io::Result<()> {
    let scores = detector.scorer().score(payload);
    let whole = detector.decide(scores).flagged().bits();
    let fields = detector
        .scorer()
        .score_fields(payload.split(|&byte| byte == b'&'))
        .flagged(&detector.thresholds())
        .bits();
    write!(out, "{index}\t{labels}\t")?;
    for (position, score) in scores.as_array().iter().enumerate() {
        if position != 0 {
            out.write_all(b",")?;
        }
        write!(out, "{score}")?;
    }
    writeln!(out, "\t{whole}\t{fields}")
}

fn rewrites(category: Category, dilute: bool, context: bool) -> Vec<Rewrite> {
    let mut rewrites = Rewrite::equivalences(category).to_vec();
    if dilute {
        rewrites.extend(Rewrite::dilutions(category));
    }
    if context {
        rewrites.push(Rewrite::Context);
    }
    rewrites
}

fn write_evade_row(
    out: &mut impl Write,
    index: usize,
    labels: u8,
    detector: &Detector,
    payload: &[u8],
    options: &Options,
) -> io::Result<()> {
    let category = Category::from_index(labels.trailing_zeros() as usize)
        .expect("single category label has a valid index");
    let rewrites = rewrites(category, options.dilute, options.context);
    let search = Search::new(detector)
        .categories(CategorySet::only(category))
        .rewrites(&rewrites)
        .fields(options.fields.then_some(b'&'))
        .budget(options.budget)
        .seed(options.seed);
    let target = search.clone().run(payload);
    let all = search.evade_all(true).run(payload);
    writeln!(
        out,
        "{index}\t{labels}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        target.initial().flagged().bits(),
        target.detection().flagged().bits(),
        all.detection().flagged().bits(),
        target.evaluations(),
        all.evaluations(),
        target.initial_margin(),
        target.margin(),
    )
}

fn run(options: &Options) -> Result<(), &'static str> {
    let detector = load_detector(options)?;
    eprintln!("backend={}", detector.scorer().backend());
    let file = File::open(&options.corpus).map_err(fixed_read_error)?;
    let mut reader = BufReader::new(file);
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut index = 0usize;

    loop {
        if index == MAX_RECORDS {
            let mut probe = [0u8; 1];
            loop {
                match reader.read(&mut probe) {
                    Ok(0) => return out.flush().map_err(|_| "output error"),
                    Ok(_) => return Err("too many corpus records"),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return Err("corpus read error"),
                }
            }
        }
        let Some((labels, payload)) = read_record(&mut reader)? else {
            break;
        };
        match options.mode {
            Mode::Score => write_score_row(&mut out, index, labels, &detector, &payload)
                .map_err(|_| "output error")?,
            Mode::Evade if labels.count_ones() == 1 && labels & 0b1111_1100 != 0 => {
                write_evade_row(&mut out, index, labels, &detector, &payload, options)
                    .map_err(|_| "output error")?;
            }
            Mode::Evade => {}
        }
        index += 1;
    }
    out.flush().map_err(|_| "output error")
}

fn main() -> ExitCode {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let result = parse(&arguments).and_then(|options| run(&options));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("robustness_probe: {message}");
            if message == "invalid argument" || message.starts_with("missing") {
                eprintln!(
                    "usage: robustness_probe --corpus PATH (--preset NAME | --model FILE --thresholds FILE) --mode score|evade [--budget N] [--seed N] [--dilute] [--context] [--fields]"
                );
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_accepts_preset_and_rejects_incomplete_custom_pair() {
        let args = [
            "--corpus".into(),
            "samples.bin".into(),
            "--preset".into(),
            "balanced".into(),
            "--mode".into(),
            "score".into(),
        ];
        let parsed = parse(&args).unwrap();
        assert_eq!(parsed.preset, Some(Preset::Balanced));
        assert_eq!(parsed.mode, Mode::Score);

        let incomplete = [
            "--corpus".into(),
            "samples.bin".into(),
            "--model".into(),
            "model.bin".into(),
            "--mode".into(),
            "evade".into(),
        ];
        assert_eq!(
            parse(&incomplete),
            Err("select one preset or both custom files")
        );
    }

    #[test]
    fn thresholds_require_exact_canonical_bytes() {
        let bytes = [0u8; Thresholds::BYTES];
        assert!(parse_thresholds(&bytes).is_ok());
        assert!(parse_thresholds(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.to_vec();
        trailing.push(0);
        assert!(parse_thresholds(&trailing).is_err());
        let too_high = [0xff, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(parse_thresholds(&too_high).is_err());
        assert_eq!(
            read_bounded(
                &mut [0u8; Thresholds::BYTES + 1].as_slice(),
                Thresholds::BYTES
            ),
            Err("input file too large")
        );
        assert_eq!(
            read_bounded(&mut [0u8; Thresholds::BYTES].as_slice(), Thresholds::BYTES),
            Ok(vec![0u8; Thresholds::BYTES])
        );
    }

    #[test]
    fn corpus_reader_rejects_truncated_and_oversized_records() {
        assert_eq!(read_record(&mut &b""[..]), Ok(None));
        assert_eq!(
            read_record(&mut &b"\x03\x00\x00"[..]),
            Err("truncated corpus record")
        );
        assert_eq!(
            read_record(&mut &b"\x03\x00\x00\x00\x04ab"[..]),
            Err("truncated corpus record")
        );
        let oversized = ((MAX_RECORD_BYTES + 1) as u32).to_le_bytes();
        let mut encoded = oversized.to_vec();
        encoded.push(0);
        assert_eq!(
            read_record(&mut encoded.as_slice()),
            Err("corpus record too large")
        );
        assert_eq!(
            read_record(&mut &b"\x02\x00\x00\x00\x04ab"[..]),
            Ok(Some((4, b"ab".to_vec())))
        );
    }

    #[test]
    fn score_output_contains_only_numeric_fields() {
        let detector = Detector::with_preset(Preset::Fast);
        let secret = b"payload-must-not-appear";
        let mut output = Vec::new();
        write_score_row(&mut output, 3, 0x20, &detector, secret).unwrap();
        assert!(!output.windows(secret.len()).any(|window| window == secret));
        assert!(
            std::str::from_utf8(&output)
                .unwrap()
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'\t' | b',' | b'\n'))
        );
    }
}
