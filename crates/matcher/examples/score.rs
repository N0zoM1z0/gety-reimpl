//! Score one name: `cargo run --example score -- [--fuzzy] <query> <name>...`
use gy_matcher::{Matcher, MatcherKind};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let kind = if let Some(i) = args.iter().position(|a| a == "--fuzzy") {
        args.remove(i);
        MatcherKind::Fuzzy
    } else {
        MatcherKind::Keyword
    };
    let Some((q, names)) = args.split_first() else {
        eprintln!("usage: score [--fuzzy] <query> <name>...");
        std::process::exit(2);
    };
    let m = Matcher::new(q, kind);
    for n in names {
        match m.find(n) {
            Some(hit) => {
                let marked: String = n
                    .char_indices()
                    .map(|(i, c)| if hit.ranges.iter().any(|r| r.contains(&i)) { format!("[{c}]") } else { c.to_string() })
                    .collect();
                println!("{:>7}  {marked}", hit.score);
            }
            None => println!("      -  {n}"),
        }
    }
}
