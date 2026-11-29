//! Measures how many labeled attacks a white-box search evades.
//!
//! Usage: `evade [--preset NAME] [--budget N] [--seed N] [--dilute]
//! [--context] [--fields] [--show] [FILE]`. `FILE` holds one attack per
//! line, its category name, a tab, and the payload, as
//! `tests/data/attacks.tsv` does; without it, standard input is read.
//!
//! For each attack that the detector of the preset flags in its category,
//! a `string2fingerprint::evasion::Search` applies the equivalences of that
//! category, with `--dilute` also its dilutions, and with `--context` also
//! adds parameters around the payload, for at most `N` candidates (2,000
//! by default). It runs twice: once until the detector no longer flags the
//! category, and once until it flags no category at all. With `--fields`,
//! the detector scores the `&`-separated fields of each input apart, as a
//! caller that scores each parameter of a query string does.
//!
//! The output has one row per category and a total: the attacks, those
//! flagged, those *evaded*, which the detector no longer flags in their
//! category, those *unflagged*, which it flags in no category, and the
//! median number of candidates that an evasion took. `--show` also prints
//! each evasion and each unflagged rewrite, escaped, after the table; input
//! bytes are printed only then.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use string2fingerprint::evasion::{Rewrite, Search};
use string2fingerprint::{Category, Detector, Preset};

struct Options {
    preset: Preset,
    budget: usize,
    seed: u64,
    dilute: bool,
    context: bool,
    fields: bool,
    show: bool,
    file: Option<String>,
}

fn parse(arguments: &[String]) -> Result<Options, String> {
    let mut options = Options {
        preset: Preset::Balanced,
        budget: 2000,
        seed: 0,
        dilute: false,
        context: false,
        fields: false,
        show: false,
        file: None,
    };
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        let mut value = |name: &str| {
            arguments
                .next()
                .cloned()
                .ok_or_else(|| format!("`{name}` needs a value"))
        };
        match argument.as_str() {
            "--preset" => {
                let name = value("--preset")?;
                options.preset =
                    Preset::from_name(&name).ok_or_else(|| format!("unknown preset `{name}`"))?;
            }
            "--budget" => {
                options.budget = value("--budget")?
                    .parse()
                    .map_err(|_| "`--budget` takes a number".to_owned())?;
            }
            "--seed" => {
                options.seed = value("--seed")?
                    .parse()
                    .map_err(|_| "`--seed` takes a number".to_owned())?;
            }
            "--dilute" => options.dilute = true,
            "--context" => options.context = true,
            "--fields" => options.fields = true,
            "--show" => options.show = true,
            file if !file.starts_with("--") && options.file.is_none() => {
                options.file = Some(file.to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(options)
}

/// The counts of one category.
#[derive(Default)]
struct Row {
    attacks: usize,
    flagged: usize,
    evaded: usize,
    unflagged: usize,
    evaluations: Vec<usize>,
}

impl Row {
    fn median(&self) -> String {
        let mut values = self.evaluations.clone();
        values.sort_unstable();
        values
            .get(values.len().wrapping_sub(1) / 2)
            .map_or_else(|| "-".to_owned(), ToString::to_string)
    }

    fn write(&self, out: &mut impl Write, name: &str) -> io::Result<()> {
        writeln!(
            out,
            "{:<20} {:>7} {:>7} {:>7} {:>9} {:>7}",
            name,
            self.attacks,
            self.flagged,
            self.evaded,
            self.unflagged,
            self.median()
        )
    }
}

/// Escapes every byte that is not printable ASCII.
fn escape(bytes: &[u8]) -> String {
    let mut text = String::new();
    for &byte in bytes {
        if byte.is_ascii_graphic() || byte == b' ' {
            if byte == b'\\' {
                text.push_str("\\\\");
            } else {
                text.push(char::from(byte));
            }
        } else {
            let _ = write!(text, "\\x{byte:02x}");
        }
    }
    text
}

fn run(options: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    match &options.file {
        Some(file) => data = fs::read(file)?,
        None => {
            io::stdin().lock().read_to_end(&mut data)?;
        }
    }
    let detector = Detector::with_preset(options.preset);
    let mut rows: Vec<Row> = Category::ALL.iter().map(|_| Row::default()).collect();
    let mut shown = Vec::new();
    for line in data.split(|&byte| byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        let Some(tab) = line.iter().position(|&byte| byte == b'\t') else {
            return Err("a line has no tab".into());
        };
        let name = std::str::from_utf8(&line[..tab]).map_err(|_| "a category is not UTF-8")?;
        let category =
            Category::from_name(name).ok_or_else(|| format!("unknown category `{name}`"))?;
        let payload = &line[tab + 1..];
        let row = &mut rows[category.index()];
        row.attacks += 1;
        let mut rewrites = Rewrite::equivalences(category).to_vec();
        if options.dilute {
            rewrites.extend(Rewrite::dilutions(category));
        }
        if options.context {
            rewrites.push(Rewrite::Context);
        }
        let mut search = Search::new(&detector)
            .categories(category)
            .rewrites(&rewrites)
            .budget(options.budget)
            .seed(options.seed);
        if options.fields {
            search = search.fields(b'&');
        }
        let outcome = search.run(payload);
        if !outcome.initial().contains(category) {
            continue;
        }
        row.flagged += 1;
        if outcome.evaded() {
            row.evaded += 1;
            row.evaluations.push(outcome.evaluations());
            if options.show {
                shown.push((category, "evaded", outcome.into_input()));
            }
        }
        let outcome = search.evade_all(true).run(payload);
        if outcome.unflagged() {
            row.unflagged += 1;
            if options.show {
                shown.push((category, "unflagged", outcome.into_input()));
            }
        }
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "# preset: {}, budget: {}, seed: {}, dilute: {}, context: {}, fields: {}",
        options.preset,
        options.budget,
        options.seed,
        options.dilute,
        options.context,
        options.fields
    )?;
    writeln!(
        out,
        "{:<20} {:>7} {:>7} {:>7} {:>9} {:>7}",
        "category", "attacks", "flagged", "evaded", "unflagged", "median"
    )?;
    let mut total = Row::default();
    for (category, row) in Category::ALL.iter().zip(&rows) {
        if row.attacks == 0 {
            continue;
        }
        row.write(&mut out, category.name())?;
        total.attacks += row.attacks;
        total.flagged += row.flagged;
        total.evaded += row.evaded;
        total.unflagged += row.unflagged;
        total.evaluations.extend(&row.evaluations);
    }
    total.write(&mut out, "total")?;
    for (category, kind, input) in shown {
        writeln!(out, "{}\t{kind}\t{}", category.name(), escape(&input))?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let options = match parse(&arguments) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("evade: {message}");
            eprintln!(
                "usage: evade [--preset NAME] [--budget N] [--seed N] [--dilute] [--context] [--fields] [--show] [FILE]"
            );
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("evade: {error}");
            ExitCode::FAILURE
        }
    }
}
