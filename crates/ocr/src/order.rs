//! Reading order: rows top to bottom, boxes left to right within a row.

use crate::Line;
use crate::Quad;

struct Geo {
    cy: f32,
    h: f32,
    left: f32,
}

fn geo(q: &Quad) -> Geo {
    let d = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    Geo {
        cy: q.iter().map(|p| p.1).sum::<f32>() / 4.0,
        // Height across the text direction (corners are clockwise from
        // top-left, so p0-p3 and p1-p2 are the vertical sides).
        h: ((d(q[0], q[3]) + d(q[1], q[2])) / 2.0).max(1.0),
        left: q.iter().map(|p| p.0).fold(f32::MAX, f32::min),
    }
}

/// Groups boxes into visual rows and orders them: boxes are taken by
/// vertical centre, and a box joins the current row when its centre is
/// within half a line height (the mean of its height and the row's) of
/// the row's mean centre. Rows keep their top-to-bottom order; boxes in a
/// row are sorted by their left edge. Returns indices into `quads`.
pub(crate) fn rows(quads: &[Quad]) -> Vec<Vec<usize>> {
    let g: Vec<Geo> = quads.iter().map(geo).collect();
    let mut idx: Vec<usize> = (0..quads.len()).collect();
    idx.sort_by(|&a, &b| g[a].cy.total_cmp(&g[b].cy).then(g[a].left.total_cmp(&g[b].left)));
    let mut rows: Vec<(Vec<usize>, f32, f32)> = Vec::new(); // members, sum cy, sum h
    for i in idx {
        if let Some((members, sum_cy, sum_h)) = rows.last_mut() {
            let n = members.len() as f32;
            let (cy, h) = (*sum_cy / n, *sum_h / n);
            if (g[i].cy - cy).abs() < 0.5 * (g[i].h + h) / 2.0 {
                members.push(i);
                *sum_cy += g[i].cy;
                *sum_h += g[i].h;
                continue;
            }
        }
        rows.push((vec![i], g[i].cy, g[i].h));
    }
    rows.into_iter()
        .map(|(mut m, _, _)| {
            m.sort_by(|&a, &b| g[a].left.total_cmp(&g[b].left));
            m
        })
        .collect()
}

/// Joins recognised lines in reading order: lines on the same visual row
/// are separated by a space, rows by `'\n'`.
pub fn text_of(lines: &[Line]) -> String {
    let quads: Vec<Quad> = lines.iter().map(|l| l.quad).collect();
    let mut out = String::new();
    for (r, row) in rows(&quads).into_iter().enumerate() {
        if r > 0 {
            out.push('\n');
        }
        for (k, &i) in row.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            out.push_str(&lines[i].text);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Quad {
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    }

    fn line(text: &str, q: Quad) -> Line {
        Line { text: text.into(), score: 1.0, quad: q }
    }

    #[test]
    fn rows_and_columns() {
        // Two rows; the right box of row 1 sits 3 px lower, the first box of
        // row 2 is given first.
        let lines = [
            line("c", rect(10.0, 40.0, 50.0, 20.0)),
            line("b", rect(100.0, 13.0, 50.0, 20.0)),
            line("a", rect(10.0, 10.0, 50.0, 20.0)),
            line("d", rect(100.0, 41.0, 30.0, 20.0)),
        ];
        assert_eq!(text_of(&lines), "a b\nc d");
    }

    #[test]
    fn mixed_heights() {
        // A 40 px heading next to a 12 px label whose centre is 10 px lower
        // shares the row; 12 px text 26 px below the heading's centre does not.
        let lines = [
            line("Title", rect(0.0, 0.0, 200.0, 40.0)),
            line("tag", rect(220.0, 24.0, 40.0, 12.0)),
            line("body", rect(0.0, 40.0, 300.0, 12.0)),
        ];
        assert_eq!(text_of(&lines), "Title tag\nbody");
        assert_eq!(text_of(&[]), "");
    }

    #[test]
    fn slanted_row_stays_together() {
        // Boxes drifting down by 3 px each along a slightly rotated line.
        let lines: Vec<Line> = (0..5).map(|i| line(&i.to_string(), rect(i as f32 * 60.0, i as f32 * 3.0, 50.0, 20.0))).collect();
        assert_eq!(text_of(&lines), "0 1 2 3 4");
    }
}
