//! Writes the generated seed inputs to `corpus/<target>/`, relative to the
//! current directory, normally `fuzz/`, where `cargo fuzz run` looks.
//!
//! An existing corpus is kept: seeds are added to it under fixed names.

use std::fs;
use std::path::Path;

fn main() -> std::io::Result<()> {
    for &(name, _harness, seeds) in string2fingerprint_fuzz::TARGETS {
        let dir = Path::new("corpus").join(name);
        fs::create_dir_all(&dir)?;
        let seeds = seeds();
        for (index, seed) in seeds.iter().enumerate() {
            fs::write(dir.join(format!("seed-{index:03}")), seed)?;
        }
        println!("{name}: {} seeds", seeds.len());
    }
    Ok(())
}
