#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| string2fingerprint_fuzz::version::run(data));
