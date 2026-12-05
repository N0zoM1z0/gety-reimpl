//! Measures model load (parse + plan + weight packing) time.
//!
//! ```text
//! cargo run --release -p gy-infer --example loadtime -- MODEL [THREADS...]
//! ```

use std::time::Instant;

use gy_infer::{Model, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().ok_or("usage: loadtime MODEL [THREADS...]")?;
    let threads: Vec<usize> = if args.len() > 1 { args[1..].iter().map(|t| t.parse()).collect::<Result<_, _>>()? } else { vec![1, 4] };
    for _ in 0..3 {
        for &t in &threads {
            let t0 = Instant::now();
            let m = Model::load_with(path, Options::with_threads(t))?;
            println!("threads={t}: {:.0} ms ({} steps)", t0.elapsed().as_secs_f64() * 1e3, m.plan_len());
        }
    }
    Ok(())
}
