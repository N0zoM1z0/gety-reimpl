mod common;

use common::{cfb, run, summary_info, utf16};
use gy_extract::{ContentFormat, Error, Kind, extract_bytes};

// ----- Word 97 binary ---------------------------------------------------------------

struct WordParts {
    piece1: String,
    piece2: String,
    ccp_text: usize,
    ccp_ftn: usize,
    ccp_hdd: usize,
}

fn word_doc(parts: &WordParts, flags: u16, nfib: u16) -> Vec<u8> {
    const P1: usize = 1024;
    const P2: usize = 2048;
    const FKP_PN: usize = 6;
    let mut wd = vec![0u8; 4096];
    wd[0..2].copy_from_slice(&0xA5ECu16.to_le_bytes());
    wd[2..4].copy_from_slice(&nfib.to_le_bytes());
    wd[0x0A..0x0C].copy_from_slice(&flags.to_le_bytes());
    wd[0x20..0x22].copy_from_slice(&14u16.to_le_bytes());
    wd[0x3E..0x40].copy_from_slice(&22u16.to_le_bytes());
    let lw = 0x40;
    for (i, v) in [(3, parts.ccp_text), (4, parts.ccp_ftn), (5, parts.ccp_hdd)] {
        wd[lw + i * 4..lw + i * 4 + 4].copy_from_slice(&(v as u32).to_le_bytes());
    }
    wd[0x98..0x9A].copy_from_slice(&93u16.to_le_bytes());
    let fclcb = 0x9A;
    let set_pair = |wd: &mut Vec<u8>, i: usize, fc: u32, lcb: u32| {
        wd[fclcb + i * 8..fclcb + i * 8 + 4].copy_from_slice(&fc.to_le_bytes());
        wd[fclcb + i * 8 + 4..fclcb + i * 8 + 8].copy_from_slice(&lcb.to_le_bytes());
    };
    let (p1, _, _) = encoding_rs::WINDOWS_1252.encode(&parts.piece1);
    assert!(p1.len() < 1024);
    wd[P1..P1 + p1.len()].copy_from_slice(&p1);
    let p2 = utf16(&parts.piece2);
    wd[P2..P2 + p2.len()].copy_from_slice(&p2);

    // PAPX FKP marking every "\x07\x07" second mark as a table row end.
    let ttp_ends: Vec<u32> = p1
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w == &[7, 7])
        .map(|(i, _)| (P1 + i + 2) as u32)
        .collect();
    // Paragraph boundaries: each row-end mark is a one-character paragraph;
    // the runs between them carry no PAPX.
    let mut fcs: Vec<u32> = ttp_ends.iter().flat_map(|&e| [e - 1, e]).collect();
    fcs.dedup();
    let page = FKP_PN * 512;
    let crun = fcs.len() - 1;
    let bx: Vec<u8> = fcs
        .windows(2)
        .map(|w| {
            if ttp_ends.contains(&w[1]) && w[1] - w[0] == 1 {
                0x80
            } else {
                0
            }
        })
        .collect();
    for (i, fc) in fcs.iter().enumerate() {
        wd[page + i * 4..page + i * 4 + 4].copy_from_slice(&fc.to_le_bytes());
    }
    for (i, b) in bx.iter().enumerate() {
        wd[page + 4 * (crun + 1) + 13 * i] = *b;
    }
    wd[page + 0x100] = 3;
    wd[page + 0x103..page + 0x106].copy_from_slice(&[0x17, 0x24, 0x01]);
    wd[page + 511] = crun as u8;

    // Table stream: CLX (one Prc, then the piece table) and PlcBtePapx.
    let n1 = parts.piece1.chars().count() as u32;
    let n2 = parts.piece2.encode_utf16().count() as u32;
    let mut table = Vec::new();
    table.extend_from_slice(&[0x01, 0x02, 0x00, 0xAA, 0xBB]);
    table.push(0x02);
    table.extend_from_slice(&28u32.to_le_bytes());
    for cp in [0, n1, n1 + n2] {
        table.extend_from_slice(&cp.to_le_bytes());
    }
    for fc in [(P1 as u32 * 2) | 0x4000_0000, P2 as u32] {
        table.extend_from_slice(&[0, 0]);
        table.extend_from_slice(&fc.to_le_bytes());
        table.extend_from_slice(&[0, 0]);
    }
    let clx_len = table.len() as u32;
    let bte_at = table.len() as u32;
    for v in [P1 as u32, (P1 + p1.len()) as u32, FKP_PN as u32] {
        table.extend_from_slice(&v.to_le_bytes());
    }
    set_pair(&mut wd, 33, 0, clx_len);
    set_pair(&mut wd, 13, bte_at, 12);
    let table_name = if flags & 0x0200 != 0 {
        "1Table"
    } else {
        "0Table"
    };
    cfb(&[
        ("WordDocument", wd),
        (table_name, table),
        ("\u{5}SummaryInformation", summary_info("Legacy Title")),
    ])
}

fn word_parts() -> WordParts {
    let main1 = "Hello Word binary.\rTable:\ra\x07b\x07\x07c\x07d\x07\x07After table \x13 HYPERLINK \"x\" \x14link\x15 done.\r";
    let main2 = "Ünïcödé 中文\r";
    let ftn = "Footnote text\r";
    let hdd = "Header text\r";
    WordParts {
        piece1: main1.to_owned(),
        piece2: format!("{main2}{ftn}{hdd}"),
        ccp_text: main1.chars().count() + main2.encode_utf16().count(),
        ccp_ftn: ftn.len(),
        ccp_hdd: hdd.len(),
    }
}

#[test]
fn word_binary() {
    let data = word_doc(&word_parts(), 0x0200, 0x00C1);
    let e = run(Kind::Doc, &data);
    assert_eq!(e.format, ContentFormat::Plaintext);
    assert_eq!(e.title.as_deref(), Some("Legacy Title"));
    assert_eq!(
        e.text,
        "Hello Word binary.\nTable:\na\tb\nc\td\nAfter table link done.\nÜnïcödé 中文\n\nFootnote text"
    );
    // Kingsoft WPS Writer files take the same path.
    assert_eq!(gy_extract::kind_for_extension("wps"), Some(Kind::Doc));
}

#[test]
fn word_binary_variants() {
    let enc = word_doc(&word_parts(), 0x0200 | 0x0100, 0x00C1);
    assert!(matches!(
        extract_bytes(Kind::Doc, &enc, &common::opts()),
        Err(Error::Encrypted)
    ));
    let old = word_doc(&word_parts(), 0x0200, 0x0065);
    assert!(matches!(
        extract_bytes(Kind::Doc, &old, &common::opts()),
        Err(Error::Unsupported(_))
    ));
    // An RTF or HTML file saved with a .doc extension.
    assert_eq!(
        run(Kind::Doc, b"{\\rtf1 rtf in disguise}").text,
        "rtf in disguise"
    );
    assert_eq!(
        run(Kind::Doc, b"<html><body><p>web page</p></body></html>").text,
        "web page"
    );
    // An encrypted OOXML package is a compound file with EncryptedPackage.
    let ole = cfb(&[
        ("EncryptionInfo", vec![4, 0, 4, 0]),
        ("EncryptedPackage", vec![1; 64]),
    ]);
    assert!(matches!(
        extract_bytes(Kind::Docx, &ole, &common::opts()),
        Err(Error::Encrypted)
    ));
}

// ----- PowerPoint 97 binary -----------------------------------------------------------

fn rec(ver: u16, inst: u16, typ: u16, body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + body.len());
    v.extend_from_slice(&(ver | (inst << 4)).to_le_bytes());
    v.extend_from_slice(&typ.to_le_bytes());
    v.extend_from_slice(&(body.len() as u32).to_le_bytes());
    v.extend_from_slice(body);
    v
}

fn cont(typ: u16, inst: u16, children: &[Vec<u8>]) -> Vec<u8> {
    rec(0xF, inst, typ, &children.concat())
}

fn header(t: u32) -> Vec<u8> {
    rec(0, 0, 0x0F9F, &t.to_le_bytes())
}

fn chars(s: &str) -> Vec<u8> {
    rec(0, 0, 0x0FA0, &utf16(s))
}

fn bytes(s: &str) -> Vec<u8> {
    rec(
        0,
        0,
        0x0FA8,
        &s.chars().map(|c| c as u8).collect::<Vec<_>>(),
    )
}

fn persist(id: u32, slide: u32) -> Vec<u8> {
    let body: Vec<u8> = [id, 0, 0, slide, 0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    rec(0, 0, 0x03F3, &body)
}

fn slide_atom(notes: u32) -> Vec<u8> {
    let mut b = vec![0u8; 24];
    b[16..20].copy_from_slice(&notes.to_le_bytes());
    rec(2, 0, 0x03EF, &b)
}

fn textbox(children: &[Vec<u8>]) -> Vec<u8> {
    cont(
        0x040C,
        0,
        &[cont(
            0xF002,
            0,
            &[cont(
                0xF003,
                0,
                &[cont(0xF004, 0, &[cont(0xF00D, 0, children)])],
            )],
        )],
    )
}

fn ppt(with_current_user: bool) -> Vec<u8> {
    let doc = cont(
        0x03E8,
        0,
        &[
            cont(0x03F2, 0, &[chars("environment junk")]),
            cont(
                0x0FF0,
                0,
                &[
                    persist(2, 256),
                    header(0),
                    chars("Slide One Title"),
                    header(1),
                    bytes("Body line 1\rBody line 2"),
                    persist(3, 257),
                    header(6),
                    chars("Second 中文"),
                ],
            ),
            cont(0x0FF0, 2, &[persist(4, 300)]),
        ],
    );
    let slide1 = cont(
        0x03EE,
        0,
        &[
            slide_atom(300),
            textbox(&[header(4), chars("Text box on slide one")]),
        ],
    );
    let slide2 = cont(0x03EE, 0, &[slide_atom(0)]);
    let notes = cont(
        0x03F0,
        0,
        &[textbox(&[header(2), chars("Speaker notes one")])],
    );
    let master = cont(
        0x03F8,
        0,
        &[textbox(&[
            header(0),
            chars("Click to edit Master title style"),
        ])],
    );
    let mut stream = Vec::new();
    let mut offsets = Vec::new();
    for part in [&doc, &slide1, &slide2, &notes, &master] {
        offsets.push(stream.len() as u32);
        stream.extend_from_slice(part);
    }
    let dir_off = stream.len() as u32;
    let mut dir = (1u32 | (5 << 20)).to_le_bytes().to_vec();
    for o in &offsets {
        dir.extend_from_slice(&o.to_le_bytes());
    }
    stream.extend(rec(0, 0, 0x1772, &dir));
    let edit_off = stream.len() as u32;
    let mut edit = Vec::new();
    edit.extend_from_slice(&0u32.to_le_bytes());
    edit.extend_from_slice(&[0, 0, 0, 3]);
    edit.extend_from_slice(&0u32.to_le_bytes());
    edit.extend_from_slice(&dir_off.to_le_bytes());
    edit.extend_from_slice(&1u32.to_le_bytes());
    edit.extend_from_slice(&6u32.to_le_bytes());
    edit.extend_from_slice(&[1, 0, 0, 0]);
    stream.extend(rec(0, 0, 0x0FF5, &edit));
    let mut cu = Vec::new();
    cu.extend_from_slice(&0x14u32.to_le_bytes());
    cu.extend_from_slice(&0xE391_C05Fu32.to_le_bytes());
    cu.extend_from_slice(&edit_off.to_le_bytes());
    cu.extend_from_slice(&[0, 0, 0xF4, 0x03, 3, 0, 0, 0]);
    let mut streams = vec![("PowerPoint Document", stream)];
    if with_current_user {
        streams.push(("Current User", rec(0, 0, 0x0FF6, &cu)));
    }
    streams.push(("\u{5}SummaryInformation", summary_info("Deck")));
    cfb(&streams)
}

#[test]
fn powerpoint_binary() {
    let e = run(Kind::Ppt, &ppt(true));
    assert_eq!(e.title.as_deref(), Some("Deck"));
    assert_eq!(
        e.text,
        "# Slide One Title\n\nBody line 1\n\nBody line 2\n\nText box on slide one\n\nSpeaker notes one\n\n# Second 中文"
    );
    assert_eq!(e.pages.len(), 2);
    assert_eq!(&e.text[e.pages[1].range.clone()], "# Second 中文");
    assert!(!e.text.contains("Master"));
}

#[test]
fn powerpoint_binary_fallback() {
    let e = run(Kind::Ppt, &ppt(false));
    assert_eq!(e.pages.len(), 1);
    assert!(e.text.contains("Slide One Title"));
    assert!(e.text.contains("Text box on slide one"));
    assert!(!e.text.contains("Master"));
}

// ----- Excel 97 binary -------------------------------------------------------------------

fn biff(typ: u16, body: &[u8]) -> Vec<u8> {
    let mut v = typ.to_le_bytes().to_vec();
    v.extend_from_slice(&(body.len() as u16).to_le_bytes());
    v.extend_from_slice(body);
    v
}

fn cell(r: u16, c: u16, xf: u16) -> Vec<u8> {
    [r.to_le_bytes(), c.to_le_bytes(), xf.to_le_bytes()].concat()
}

fn xl_string(s: &str) -> Vec<u8> {
    let units: Vec<u16> = s.encode_utf16().collect();
    let mut v = (units.len() as u16).to_le_bytes().to_vec();
    if units.iter().all(|&u| u < 256) {
        v.push(0);
        v.extend(units.iter().map(|&u| u as u8));
    } else {
        v.push(1);
        v.extend(units.iter().flat_map(|u| u.to_le_bytes()));
    }
    v
}

fn bof(dt: u16) -> Vec<u8> {
    let mut b = vec![0u8; 16];
    b[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    b[2..4].copy_from_slice(&dt.to_le_bytes());
    biff(0x0809, &b)
}

fn globals(sheet_pos: [u32; 2], encrypted: bool) -> Vec<u8> {
    let mut g = bof(0x0005);
    if encrypted {
        g.extend(biff(0x002F, &[0, 0]));
    }
    g.extend(biff(0x0042, &1200u16.to_le_bytes()));
    g.extend(biff(0x0022, &0u16.to_le_bytes()));
    let mut fmt = 164u16.to_le_bytes().to_vec();
    fmt.extend(xl_string("yyyy-mm-dd"));
    g.extend(biff(0x041E, &fmt));
    for ifmt in [0u16, 164, 14] {
        let mut xf = vec![0u8; 20];
        xf[2..4].copy_from_slice(&ifmt.to_le_bytes());
        g.extend(biff(0x00E0, &xf));
    }
    for (pos, name) in sheet_pos.iter().zip(["Data 中", "Données"]) {
        let mut b = pos.to_le_bytes().to_vec();
        b.extend_from_slice(&[0, 0]);
        let units: Vec<u16> = name.encode_utf16().collect();
        b.push(units.len() as u8);
        if units.iter().all(|&u| u < 256) {
            b.push(0);
            b.extend(units.iter().map(|&u| u as u8));
        } else {
            b.push(1);
            b.extend(units.iter().flat_map(|u| u.to_le_bytes()));
        }
        g.extend(biff(0x0085, &b));
    }
    // SST: the third string continues in a CONTINUE record in UTF-16.
    let mut sst = Vec::new();
    sst.extend_from_slice(&3u32.to_le_bytes());
    sst.extend_from_slice(&3u32.to_le_bytes());
    sst.extend(xl_string("Header"));
    sst.extend(xl_string("中文 text"));
    sst.extend_from_slice(&12u16.to_le_bytes());
    sst.push(0);
    sst.extend_from_slice(b"split ac");
    g.extend(biff(0x00FC, &sst));
    let mut cont = vec![1u8];
    cont.extend(utf16("ross"));
    g.extend(biff(0x003C, &cont));
    g.extend(biff(0x000A, &[]));
    g
}

fn sheet1() -> Vec<u8> {
    let mut s = bof(0x0010);
    s.extend(biff(
        0x00FD,
        &[cell(0, 0, 0), 0u32.to_le_bytes().to_vec()].concat(),
    ));
    s.extend(biff(
        0x0203,
        &[cell(0, 1, 0), 3.25f64.to_le_bytes().to_vec()].concat(),
    ));
    s.extend(biff(
        0x027E,
        &[cell(1, 0, 0), ((42u32 << 2) | 2).to_le_bytes().to_vec()].concat(),
    ));
    let rk_float = (2.5f64.to_bits() >> 32) as u32;
    let mut mulrk = [1u16.to_le_bytes(), 1u16.to_le_bytes()].concat();
    mulrk.extend_from_slice(&0u16.to_le_bytes());
    mulrk.extend_from_slice(&((1234u32 << 2) | 3).to_le_bytes());
    mulrk.extend_from_slice(&0u16.to_le_bytes());
    mulrk.extend_from_slice(&rk_float.to_le_bytes());
    mulrk.extend_from_slice(&2u16.to_le_bytes());
    s.extend(biff(0x00BD, &mulrk));
    let mut f = cell(2, 0, 0);
    f.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0xFF]);
    f.extend_from_slice(&[0u8; 6]);
    s.extend(biff(0x0006, &f));
    s.extend(biff(0x0207, &xl_string("formula text")));
    let mut f = cell(2, 1, 0);
    f.extend_from_slice(&7.0f64.to_le_bytes());
    f.extend_from_slice(&[0u8; 6]);
    s.extend(biff(0x0006, &f));
    s.extend(biff(0x0205, &[cell(2, 2, 0), vec![1, 0]].concat()));
    s.extend(biff(0x0205, &[cell(2, 3, 0), vec![0x07, 1]].concat()));
    s.extend(biff(
        0x0203,
        &[cell(3, 0, 1), 45292f64.to_le_bytes().to_vec()].concat(),
    ));
    s.extend(biff(
        0x0204,
        &[cell(3, 1, 0), xl_string("label é")].concat(),
    ));
    s.extend(biff(
        0x00FD,
        &[cell(4, 1, 0), 2u32.to_le_bytes().to_vec()].concat(),
    ));
    s.extend(biff(
        0x00FD,
        &[cell(4, 0, 0), 1u32.to_le_bytes().to_vec()].concat(),
    ));
    // An embedded chart substream is skipped.
    s.extend(bof(0x0020));
    s.extend(biff(
        0x0204,
        &[cell(9, 9, 0), xl_string("chart label")].concat(),
    ));
    s.extend(biff(0x000A, &[]));
    s.extend(biff(0x000A, &[]));
    s
}

#[test]
fn legacy_fuzz() {
    common::fuzz(Kind::Doc, &word_doc(&word_parts(), 0x0200, 0x00C1));
    common::fuzz(Kind::Ppt, &ppt(true));
    common::fuzz(Kind::Ppt, &ppt(false));
    common::fuzz(Kind::Xls, &xls(false));
}

fn xls(encrypted: bool) -> Vec<u8> {
    let g_len = globals([0, 0], encrypted).len() as u32;
    let s1 = sheet1();
    let mut s2 = bof(0x0010);
    s2.extend(biff(
        0x00FD,
        &[cell(0, 0, 0), 0u32.to_le_bytes().to_vec()].concat(),
    ));
    s2.extend(biff(0x000A, &[]));
    let mut wb = globals([g_len, g_len + s1.len() as u32], encrypted);
    wb.extend(s1);
    wb.extend(s2);
    cfb(&[
        ("Workbook", wb),
        ("\u{5}SummaryInformation", summary_info("Book Title")),
    ])
}

#[test]
fn excel_binary() {
    let e = run(Kind::Xls, &xls(false));
    assert_eq!(e.title.as_deref(), Some("Book Title"));
    assert_eq!(
        e.text,
        "Data 中\nHeader\t3.25\n42\t12.34\t2.5\nformula text\t7\tTRUE\t#DIV/0!\n2024-01-01\tlabel é\n中文 text\tsplit across\n\nDonnées\nHeader"
    );
    assert_eq!(e.anchors.len(), 14);
    let a = e
        .anchors
        .iter()
        .find(|a| &e.text[a.range.clone()] == "split across")
        .unwrap();
    assert_eq!((a.sheet, a.row, a.column), (0, 4, 1));
    assert!(matches!(
        extract_bytes(Kind::Xls, &xls(true), &common::opts()),
        Err(Error::Encrypted)
    ));
}
