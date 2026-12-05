//! Dump the pinyin table as `U+XXXX<TAB>reading,reading,...` lines (for
//! comparing reading coverage against other tables).
use pinyin::ToPinyinMulti;

fn main() {
    for cp in 0x3400u32..=0x9FFF {
        let Some(c) = char::from_u32(cp) else { continue };
        let Some(multi) = c.to_pinyin_multi() else { continue };
        let r: Vec<String> = multi.into_iter().map(|p| p.plain().replace('ü', "v")).collect();
        println!("{cp:04X}\t{}", r.join(","));
    }
}
