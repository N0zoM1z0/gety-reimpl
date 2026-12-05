//! Compare our token counts with the reference's per-document sizes:
//! `token_counts <ref-docs.json> <ref-fts-docsize.json>` (files written by
//! the RE tools under build/oracle/).
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let docs = std::fs::read_to_string(&args[0]).expect("docs");
    let sizes = std::fs::read_to_string(&args[1]).expect("sizes");
    // Minimal JSON scraping to stay dependency-free: "iid":N … "content":"…"
    let sizes: std::collections::HashMap<u64, u32> = sizes
        .trim_matches(['{', '}', '\n'])
        .split(", ")
        .filter_map(|kv| {
            let (k, v) = kv.split_once(": ")?;
            Some((k.trim_matches('"').parse().ok()?, v.parse().ok()?))
        })
        .collect();
    let mut ok = 0;
    let mut total = 0;
    for d in docs.split("{\"iid\": ").skip(1) {
        let iid: u64 = d.split(',').next().unwrap().parse().unwrap();
        let c = d.split("\"content\": \"").nth(1).unwrap();
        let mut s = String::new();
        let mut chars = c.chars();
        while let Some(ch) = chars.next() {
            match ch {
                '"' => break,
                '\\' => match chars.next() {
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some('u') => {
                        let h: String = chars.by_ref().take(4).collect();
                        s.push(char::from_u32(u32::from_str_radix(&h, 16).unwrap()).unwrap_or('?'));
                    }
                    Some(o) => s.push(o),
                    None => {}
                },
                o => s.push(o),
            }
        }
        total += 1;
        if sizes.get(&iid) == Some(&gy_text::token_count(&s)) {
            ok += 1;
        } else {
            println!("iid {iid}: ours {} ref {:?}", gy_text::token_count(&s), sizes.get(&iid));
        }
    }
    println!("token counts identical: {ok}/{total}");
}
