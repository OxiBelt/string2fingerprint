//! Mines bounded, model-guided failures from a reviewed training corpus.
//!
//! Usage: `replay_mine --corpus FILE --model NAME_OR_FILE --threshold N
//! --category NAME --mode spelling|words|context --carrier other|query|form
//! --seed N --budget N --out FILE --stats FILE` (feature `evasion`).
//!
//! Input and output use the corpus format of `tools/train/dataset.py`.
//! Sources are training data, not evaluation cases. The caller validates their
//! provenance and keeps the output private. The budget is 1 to 2,000
//! evaluations per search, and output paths must not already exist. Only
//! aggregate counts are logged.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use string2fingerprint::evasion::{Rewrite, Search};
use string2fingerprint::model::{EmbeddedModel, Model};
use string2fingerprint::{Category, Detector, Scorer, Threshold, Thresholds};

const MAX_MODEL_BYTES: u64 = 4 * 1024 * 1024;
const MAX_RECORDS: usize = 2048;
const MAX_ANCHOR_BYTES: usize = 256;
const MAX_REPLAY_BYTES: usize = 512;
const MAX_BUDGET: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Spelling,
    Words,
    Context,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carrier {
    Other,
    Query,
    Form,
}

struct Options {
    corpus: PathBuf,
    model: String,
    threshold: u8,
    category: Category,
    mode: Mode,
    carrier: Carrier,
    seed: u64,
    budget: usize,
    out: PathBuf,
    stats: PathBuf,
}

fn parse(arguments: &[String]) -> Result<Options, &'static str> {
    let mut corpus = None;
    let mut model = None;
    let mut threshold = None;
    let mut category = None;
    let mut mode = None;
    let mut carrier = None;
    let mut seed = None;
    let mut budget = None;
    let mut out = None;
    let mut stats = None;
    let mut rest = arguments.iter();
    while let Some(option) = rest.next() {
        let value = rest.next().ok_or("missing option value")?;
        match option.as_str() {
            "--corpus" if corpus.is_none() => corpus = Some(PathBuf::from(value)),
            "--model" if model.is_none() => model = Some(value.clone()),
            "--threshold" if threshold.is_none() => {
                threshold = Some(value.parse().map_err(|_| "invalid threshold")?);
            }
            "--category" if category.is_none() => {
                let parsed = Category::from_name(value).ok_or("invalid category")?;
                if parsed.index() < 2 {
                    return Err("category has no attack rewrites");
                }
                category = Some(parsed);
            }
            "--mode" if mode.is_none() => {
                mode = Some(match value.as_str() {
                    "spelling" => Mode::Spelling,
                    "words" => Mode::Words,
                    "context" => Mode::Context,
                    _ => return Err("invalid mode"),
                });
            }
            "--carrier" if carrier.is_none() => {
                carrier = Some(match value.as_str() {
                    "other" => Carrier::Other,
                    "query" => Carrier::Query,
                    "form" => Carrier::Form,
                    _ => return Err("invalid carrier"),
                });
            }
            "--seed" if seed.is_none() => {
                seed = Some(value.parse().map_err(|_| "invalid seed")?);
            }
            "--budget" if budget.is_none() => {
                let value: usize = value.parse().map_err(|_| "invalid budget")?;
                if !(1..=MAX_BUDGET).contains(&value) {
                    return Err("budget must be from 1 to 2000");
                }
                budget = Some(value);
            }
            "--out" if out.is_none() => out = Some(PathBuf::from(value)),
            "--stats" if stats.is_none() => stats = Some(PathBuf::from(value)),
            _ => return Err("invalid or repeated option"),
        }
    }
    let mode = mode.ok_or("missing mode")?;
    let carrier = carrier.ok_or("missing carrier")?;
    if mode == Mode::Context && carrier == Carrier::Other {
        return Err("context search needs query or form carrier");
    }
    Ok(Options {
        corpus: corpus.ok_or("missing corpus")?,
        model: model.ok_or("missing model")?,
        threshold: threshold.ok_or("missing threshold")?,
        category: category.ok_or("missing category")?,
        mode,
        carrier,
        seed: seed.ok_or("missing seed")?,
        budget: budget.ok_or("missing budget")?,
        out: out.ok_or("missing out")?,
        stats: stats.ok_or("missing stats")?,
    })
}

fn read_model(name: &str) -> Result<Model, &'static str> {
    if let Some(embedded) = EmbeddedModel::from_name(name) {
        return Ok(embedded.load());
    }
    let mut file = File::open(name).map_err(|_| "model file error")?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file)
        .take(MAX_MODEL_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "model file error")?;
    if bytes.len() as u64 > MAX_MODEL_BYTES {
        return Err("model file too large");
    }
    Model::from_bytes(&bytes).map_err(|_| "invalid model file")
}

fn read_record(reader: &mut impl Read) -> Result<Option<(u8, Vec<u8>)>, &'static str> {
    let mut first = [0; 1];
    let length = loop {
        match reader.read(&mut first) {
            Ok(0) => return Ok(None),
            Ok(1) => break first[0],
            Ok(_) => unreachable!("one-byte read"),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("corpus read error"),
        }
    };
    let mut rest = [0; 4];
    reader
        .read_exact(&mut rest)
        .map_err(|_| "truncated corpus header")?;
    let length = u32::from_le_bytes([length, rest[0], rest[1], rest[2]]) as usize;
    if length > MAX_ANCHOR_BYTES {
        return Err("corpus anchor too long");
    }
    let mut payload = vec![0; length];
    reader
        .read_exact(&mut payload)
        .map_err(|_| "truncated corpus payload")?;
    Ok(Some((rest[3], payload)))
}

fn is_malformed(input: &[u8]) -> bool {
    if std::str::from_utf8(input).is_err()
        || input
            .iter()
            .any(|&byte| byte < 0x20 && !matches!(byte, b'\t' | b'\n' | b'\r'))
    {
        return true;
    }
    for (index, &byte) in input.iter().enumerate() {
        if byte == b'%'
            && (index + 2 >= input.len()
                || !input[index + 1].is_ascii_hexdigit()
                || !input[index + 2].is_ascii_hexdigit())
        {
            return true;
        }
    }
    false
}

fn valid_fields(input: &[u8], carrier: Carrier) -> bool {
    let body = match carrier {
        Carrier::Query => match input.iter().position(|&byte| byte == b'?') {
            Some(index) => &input[index + 1..],
            None => return false,
        },
        Carrier::Form => input,
        Carrier::Other => return false,
    };
    body.split(|&byte| byte == b'&').all(|field| {
        let Some(equal) = field.iter().position(|&byte| byte == b'=') else {
            return false;
        };
        (1..=32).contains(&equal)
            && field[..equal]
                .iter()
                .all(|&byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    })
}

fn write_record(out: &mut impl Write, label: u8, payload: &[u8]) -> io::Result<()> {
    out.write_all(&(payload.len() as u32).to_le_bytes())?;
    out.write_all(&[label])?;
    out.write_all(payload)
}

fn partial_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".partial");
    PathBuf::from(name)
}

fn normalized_path(path: &Path) -> io::Result<PathBuf> {
    match fs::symlink_metadata(path) {
        Ok(_) => path.canonicalize(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let name = path
                .file_name()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing file name"))?;
            Ok(parent.canonicalize()?.join(name))
        }
        Err(error) => Err(error),
    }
}

fn validate_paths(options: &Options) -> Result<(PathBuf, PathBuf), &'static str> {
    let out_partial = partial_path(&options.out);
    let stats_partial = partial_path(&options.stats);
    let model_path = PathBuf::from(&options.model);
    let protected = [&options.corpus, &model_path];
    let outputs = [&options.out, &options.stats, &out_partial, &stats_partial];
    let normalized: Vec<_> = outputs.iter().map(|p| normalized_path(p)).collect();
    let normalized: Vec<_> = normalized
        .into_iter()
        .collect::<io::Result<_>>()
        .map_err(|_| "output path error")?;
    for (index, path) in outputs.iter().enumerate() {
        if path.exists() || fs::symlink_metadata(path).is_ok() {
            return Err("output path already exists");
        }
        if normalized[..index].contains(&normalized[index]) {
            return Err("output paths alias");
        }
        for input in protected {
            if !input.is_file() {
                continue;
            }
            if normalized_path(input).map_err(|_| "input path error")? == normalized[index] {
                return Err("output aliases an input");
            }
        }
    }
    Ok((out_partial, stats_partial))
}

#[derive(Default)]
struct Stats {
    records: usize,
    eligible: usize,
    initial_misses: usize,
    category_evasions: usize,
    fully_unflagged: usize,
    written: usize,
}

impl Stats {
    fn json(&self) -> String {
        format!(
            "{{\"records\":{},\"eligible\":{},\"initial_misses\":{},\"category_evasions\":{},\"fully_unflagged\":{},\"written\":{}}}\n",
            self.records,
            self.eligible,
            self.initial_misses,
            self.category_evasions,
            self.fully_unflagged,
            self.written
        )
    }
}

fn mine(
    reader: &mut impl Read,
    out: &mut impl Write,
    options: &Options,
    detector: &Detector,
) -> Result<Stats, &'static str> {
    let mut stats = Stats::default();
    let mut rewrites = Rewrite::equivalences(options.category).to_vec();
    if options.mode != Mode::Spelling {
        rewrites.extend(Rewrite::dilutions(options.category));
    }
    if options.mode == Mode::Context {
        rewrites.push(Rewrite::Context);
    }
    while let Some((label, payload)) = read_record(reader)? {
        if stats.records == MAX_RECORDS {
            return Err("too many corpus records");
        }
        let index = stats.records;
        stats.records += 1;
        if label != 1 << options.category.index()
            || payload.len() < 2
            || is_malformed(&payload)
            || (options.mode == Mode::Context && !valid_fields(&payload, options.carrier))
        {
            continue;
        }
        stats.eligible += 1;
        let search = Search::new(detector)
            .categories(options.category)
            .rewrites(&rewrites)
            .budget(options.budget)
            .growth(256)
            .seed(options.seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let target = search.clone().run(&payload);
        if !target.initial().contains(options.category) {
            stats.initial_misses += 1;
            write_record(out, label, &payload).map_err(|_| "output error")?;
            stats.written += 1;
            continue;
        }
        let mut emitted = Vec::new();
        if target.evaded() {
            stats.category_evasions += 1;
            emitted.push(target.input().to_vec());
        }
        let all = search.evade_all(true).run(&payload);
        if all.unflagged() {
            stats.fully_unflagged += 1;
            if !emitted.iter().any(|candidate| candidate == all.input()) {
                emitted.push(all.into_input());
            }
        }
        for candidate in emitted {
            if candidate.len() > MAX_REPLAY_BYTES {
                continue;
            }
            let label = label | u8::from(is_malformed(&candidate));
            write_record(out, label, &candidate).map_err(|_| "output error")?;
            stats.written += 1;
        }
    }
    Ok(stats)
}

fn run(options: &Options) -> Result<Stats, &'static str> {
    let (out_partial, stats_partial) = validate_paths(options)?;
    let detector = Detector::from_parts(
        Scorer::with_model(read_model(&options.model)?),
        Thresholds::uniform(Threshold::at(options.threshold)),
    );
    let file = File::open(&options.corpus).map_err(|_| "corpus file error")?;
    let mut reader = BufReader::new(file);
    let result = (|| {
        let mut out = BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&out_partial)
                .map_err(|_| "output file error")?,
        );
        let stats = mine(&mut reader, &mut out, options, &detector)?;
        out.flush().map_err(|_| "output error")?;
        let mut stats_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stats_partial)
            .map_err(|_| "stats file error")?;
        stats_file
            .write_all(stats.json().as_bytes())
            .map_err(|_| "stats file error")?;
        Ok::<Stats, &'static str>(stats)
    })();
    match result {
        Ok(stats) => {
            if fs::rename(&stats_partial, &options.stats).is_err() {
                let _ = fs::remove_file(&out_partial);
                let _ = fs::remove_file(&stats_partial);
                return Err("stats file error");
            }
            if fs::rename(&out_partial, &options.out).is_err() {
                let _ = fs::remove_file(&options.stats);
                let _ = fs::remove_file(&out_partial);
                return Err("output file error");
            }
            Ok(stats)
        }
        Err(error) => {
            let _ = fs::remove_file(out_partial);
            let _ = fs::remove_file(stats_partial);
            Err(error)
        }
    }
}

fn main() -> ExitCode {
    let arguments: Result<Vec<String>, _> = env::args_os()
        .skip(1)
        .map(|argument| argument.into_string())
        .collect();
    let result = arguments
        .map_err(|_| "non-UTF-8 argument")
        .and_then(|args| parse(&args))
        .and_then(|options| run(&options));
    match result {
        Ok(stats) => {
            eprintln!(
                "replay_mine: {} records, {} eligible, {} failures written",
                stats.records, stats.eligible, stats.written
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("replay_mine: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path =
                env::temp_dir().join(format!("s2fp-replay-mine-{}-{stamp}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn malformed_matches_the_training_rule() {
        assert!(!is_malformed(b"a\r\nb%20"));
        assert!(is_malformed(b"a%2"));
        assert!(is_malformed(b"a\0b"));
        assert!(is_malformed(b"\xff"));
    }

    #[test]
    fn context_requires_well_formed_fields() {
        assert!(valid_fields(b"/x?id=1&sort=a", Carrier::Query));
        assert!(valid_fields(b"id=1&sort=a", Carrier::Form));
        assert!(!valid_fields(b"id=1&bad", Carrier::Form));
        assert!(!valid_fields(b"id=1", Carrier::Query));
    }

    #[test]
    fn truncated_records_are_rejected() {
        assert_eq!(
            read_record(&mut [1u8, 0, 0, 0].as_slice()),
            Err("truncated corpus header")
        );
        assert_eq!(
            read_record(&mut [2u8, 0, 0, 0, 4, b'a'].as_slice()),
            Err("truncated corpus payload")
        );
    }

    #[test]
    fn invalid_context_selection_is_rejected() {
        let args = ["--mode", "context", "--carrier", "other"].map(str::to_owned);
        assert!(matches!(
            parse(&args),
            Err("context search needs query or form carrier")
        ));
    }

    #[test]
    fn budget_above_the_work_limit_is_rejected() {
        let args = [
            "--budget",
            "2001",
            "--mode",
            "spelling",
            "--carrier",
            "other",
        ]
        .map(str::to_owned);
        assert!(matches!(parse(&args), Err("budget must be from 1 to 2000")));
    }

    #[test]
    fn symlink_and_hardlink_outputs_cannot_replace_the_source() {
        let dir = TestDir::new();
        let corpus = dir.0.join("source.bin");
        fs::write(&corpus, b"source bytes").unwrap();
        let stats = dir.0.join("stats.json");
        let mut options = Options {
            corpus: corpus.clone(),
            model: "default".to_owned(),
            threshold: 128,
            category: Category::SqlInjection,
            mode: Mode::Spelling,
            carrier: Carrier::Other,
            seed: 1,
            budget: 16,
            out: dir.0.join("output.bin"),
            stats: stats.clone(),
        };
        std::os::unix::fs::symlink(&corpus, &stats).unwrap();
        assert_eq!(
            validate_paths(&options).err(),
            Some("output path already exists")
        );
        fs::remove_file(&stats).unwrap();
        fs::hard_link(&corpus, &stats).unwrap();
        assert_eq!(
            validate_paths(&options).err(),
            Some("output path already exists")
        );
        fs::remove_file(&stats).unwrap();
        options.stats = dir.0.join("./source.bin");
        assert_eq!(
            validate_paths(&options).err(),
            Some("output path already exists")
        );
        assert_eq!(fs::read(&corpus).unwrap(), b"source bytes");
    }

    #[test]
    fn initially_missed_attack_is_replayed_with_its_label() {
        let mut corpus = Vec::new();
        let category = Category::SqlInjection;
        write_record(&mut corpus, 1 << category.index(), b"id=1 OR 1=1").unwrap();
        write_record(&mut corpus, 0, b"ordinary text").unwrap();
        let options = Options {
            corpus: PathBuf::new(),
            model: String::new(),
            threshold: 255,
            category,
            mode: Mode::Spelling,
            carrier: Carrier::Other,
            seed: 1,
            budget: 16,
            out: PathBuf::new(),
            stats: PathBuf::new(),
        };
        let detector = Detector::from_parts(
            Scorer::with_model(EmbeddedModel::Default.load()),
            Thresholds::uniform(Threshold::NEVER),
        );
        let mut replay = Vec::new();
        let stats = mine(&mut corpus.as_slice(), &mut replay, &options, &detector).unwrap();
        assert_eq!(stats.records, 2);
        assert_eq!(stats.eligible, 1);
        assert_eq!(stats.initial_misses, 1);
        assert_eq!(stats.written, 1);
        assert_eq!(replay, corpus[..5 + b"id=1 OR 1=1".len()]);
    }
}
