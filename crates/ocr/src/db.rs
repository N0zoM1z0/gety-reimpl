//! DB (Differentiable Binarization) post-processing: turns the detector's
//! probability map into text quadrilaterals, following PaddleOCR's
//! `DBPostProcess` in "fast" score mode.
//!
//! 1. Binarise the map at `thresh`.
//! 2. Find 8-connected components (PaddleOCR traces their outer contours
//!    with `cv2.findContours`; the convex hull of a component's pixel
//!    centres is the same as that of its contour).
//! 3. Minimum-area rotated rectangle of each component; drop it if its
//!    shorter side is below 3 px.
//! 4. Score = mean probability inside the rectangle; drop below
//!    `box_thresh`.
//! 5. Unclip: grow every side by `area * unclip_ratio / perimeter`
//!    (PaddleOCR offsets the polygon with pyclipper's round joins; for a
//!    rectangle the minimum-area rectangle of that result is exactly the
//!    rectangle grown by the distance, computed here directly). Drop if the
//!    shorter side is below 5 px.
//! 6. Scale to the original image, round, order the corners clockwise
//!    from top-left, clip, and drop boxes with a side of 3 px or less.

use crate::Quad;
type P = (f64, f64);

/// DB post-processing parameters (`PostProcess` in the detector's
/// `inference.yml`).
#[derive(Clone, Debug)]
pub(crate) struct DbParams {
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
    pub max_candidates: usize,
}

const MIN_SIZE: f64 = 3.0;

/// Text boxes from a `w x h` probability map, in the coordinates of a
/// `dest_w x dest_h` image, with their scores.
pub(crate) fn boxes_from_map(prob: &[f32], w: usize, h: usize, dest_w: usize, dest_h: usize, p: &DbParams) -> Vec<(Quad, f32)> {
    debug_assert_eq!(prob.len(), w * h);
    let mut out = Vec::new();
    for points in components(prob, w, h, p.thresh).into_iter().take(p.max_candidates) {
        let hull = convex_hull(points);
        let Some((rect, sw, sh)) = min_area_rect(&hull) else { continue };
        if sw.min(sh) < MIN_SIZE {
            continue;
        }
        let rect = mini_box(rect);
        let score = box_score_fast(prob, w, h, &rect);
        if score < p.box_thresh {
            continue;
        }
        let (grown, gw, gh) = unclip(&rect, f64::from(p.unclip_ratio));
        if gw.min(gh) < MIN_SIZE + 2.0 {
            continue;
        }
        let grown = mini_box(grown);
        let (sx, sy) = (dest_w as f64 / w as f64, dest_h as f64 / h as f64);
        let scaled = grown.map(|(x, y)| ((x * sx).round_ties_even().clamp(0.0, dest_w as f64), (y * sy).round_ties_even().clamp(0.0, dest_h as f64)));
        let mut q = order_clockwise(scaled);
        for pt in &mut q {
            pt.0 = pt.0.clamp(0.0, (dest_w - 1) as f64).trunc();
            pt.1 = pt.1.clamp(0.0, (dest_h - 1) as f64).trunc();
        }
        let dist = |a: P, b: P| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        if dist(q[0], q[1]).trunc() <= 3.0 || dist(q[0], q[3]).trunc() <= 3.0 {
            continue;
        }
        out.push((q.map(|(x, y)| (x as f32, y as f32)), score));
    }
    out
}

/// Pixel coordinates of the end points of every horizontal run of each
/// 8-connected component of `prob > thresh`, components ordered by their
/// first pixel in raster order. Runs are linked with union-find.
fn components(prob: &[f32], w: usize, h: usize, thresh: f32) -> Vec<Vec<(i32, i32)>> {
    struct Run {
        y: i32,
        x0: i32,
        x1: i32,
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut parent: Vec<u32> = Vec::new();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut prev = 0..0;
    for y in 0..h {
        let row = &prob[y * w..(y + 1) * w];
        let start = runs.len();
        let mut x = 0;
        while x < w {
            if row[x] > thresh {
                let x0 = x;
                while x < w && row[x] > thresh {
                    x += 1;
                }
                runs.push(Run { y: y as i32, x0: x0 as i32, x1: x as i32 - 1 });
                parent.push(parent.len() as u32);
            } else {
                x += 1;
            }
        }
        // Link with runs of the previous row that touch, diagonals included.
        let mut j = prev.start;
        for i in start..runs.len() {
            while j < prev.end && runs[j].x1 < runs[i].x0 - 1 {
                j += 1;
            }
            let mut k = j;
            while k < prev.end && runs[k].x0 <= runs[i].x1 + 1 {
                let (a, b) = (find(&mut parent, i as u32), find(&mut parent, k as u32));
                if a != b {
                    // Keep the older root so components stay in raster order.
                    let (lo, hi) = (a.min(b), a.max(b));
                    parent[hi as usize] = lo;
                }
                k += 1;
            }
        }
        prev = start..runs.len();
    }
    let mut index = vec![u32::MAX; runs.len()];
    let mut comps: Vec<Vec<(i32, i32)>> = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        let r = find(&mut parent, i as u32) as usize;
        if index[r] == u32::MAX {
            index[r] = comps.len() as u32;
            comps.push(Vec::new());
        }
        let c = &mut comps[index[r] as usize];
        c.push((run.x0, run.y));
        if run.x1 != run.x0 {
            c.push((run.x1, run.y));
        }
    }
    comps
}

/// Convex hull (Andrew's monotone chain), counter-clockwise in image
/// coordinates' mathematical orientation, without collinear points.
fn convex_hull(mut pts: Vec<(i32, i32)>) -> Vec<P> {
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return pts.into_iter().map(|(x, y)| (f64::from(x), f64::from(y))).collect();
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| -> i64 {
        i64::from(a.0 - o.0) * i64::from(b.1 - o.1) - i64::from(a.1 - o.1) * i64::from(b.0 - o.0)
    };
    let mut hull: Vec<(i32, i32)> = Vec::with_capacity(pts.len() + 1);
    // Lower hull on the forward pass, upper hull on the way back (never
    // popping into the lower hull).
    for &p in &pts {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower = hull.len() + 1;
    for &p in pts.iter().rev().skip(1) {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull.into_iter().map(|(x, y)| (f64::from(x), f64::from(y))).collect()
}

/// Minimum-area enclosing rectangle of a convex polygon (rotating
/// calipers over its edges): corners and side lengths (along the chosen
/// edge, across it). `None` for fewer than three points.
fn min_area_rect(hull: &[P]) -> Option<([P; 4], f64, f64)> {
    if hull.len() < 3 {
        return None;
    }
    let mut best: Option<(f64, [P; 4], f64, f64)> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        if len == 0.0 {
            continue;
        }
        let u = ((b.0 - a.0) / len, (b.1 - a.1) / len);
        let v = (-u.1, u.0);
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in hull {
            let du = p.0 * u.0 + p.1 * u.1;
            let dv = p.0 * v.0 + p.1 * v.1;
            u0 = u0.min(du);
            u1 = u1.max(du);
            v0 = v0.min(dv);
            v1 = v1.max(dv);
        }
        let area = (u1 - u0) * (v1 - v0);
        if best.as_ref().is_none_or(|b| area < b.0 - 1e-9) {
            let at = |s: f64, t: f64| (u.0 * s + v.0 * t, u.1 * s + v.1 * t);
            best = Some((area, [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)], u1 - u0, v1 - v0));
        }
    }
    best.map(|(_, r, w, h)| (r, w, h))
}

/// PaddleOCR's `get_mini_boxes` corner order: of the two left-most corners
/// the upper one first, then the upper and lower right-most, then the lower
/// left-most.
fn mini_box(rect: [P; 4]) -> [P; 4] {
    let mut pts = rect;
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (i1, i4) = if pts[1].1 > pts[0].1 { (0, 1) } else { (1, 0) };
    let (i2, i3) = if pts[3].1 > pts[2].1 { (2, 3) } else { (3, 2) };
    [pts[i1], pts[i2], pts[i3], pts[i4]]
}

/// Mean probability over the pixels of the box (PaddleOCR's
/// `box_score_fast`: the polygon is filled with its corners truncated to
/// integers, relative to the floor/ceil bounding box).
fn box_score_fast(prob: &[f32], w: usize, h: usize, rect: &[P; 4]) -> f32 {
    let clampi = |v: f64, hi: usize| (v as i64).clamp(0, hi as i64 - 1);
    let xmin = clampi(rect.iter().map(|p| p.0).fold(f64::MAX, f64::min).floor(), w);
    let xmax = clampi(rect.iter().map(|p| p.0).fold(f64::MIN, f64::max).ceil(), w);
    let ymin = clampi(rect.iter().map(|p| p.1).fold(f64::MAX, f64::min).floor(), h);
    let ymax = clampi(rect.iter().map(|p| p.1).fold(f64::MIN, f64::max).ceil(), h);
    let poly: Vec<(f64, f64)> = rect.iter().map(|p| ((p.0 - xmin as f64).trunc(), (p.1 - ymin as f64).trunc())).collect();
    let (mw, mh) = (xmax - xmin + 1, ymax - ymin + 1);
    let (mut sum, mut n) = (0f64, 0usize);
    for r in 0..mh {
        let rf = r as f64;
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            if (a.1 - rf) * (b.1 - rf) > 0.0 {
                continue;
            }
            if a.1 == b.1 {
                lo = lo.min(a.0.min(b.0));
                hi = hi.max(a.0.max(b.0));
            } else {
                let x = a.0 + (rf - a.1) * (b.0 - a.0) / (b.1 - a.1);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        if lo > hi {
            continue;
        }
        let x0 = ((lo + 0.5).floor() as i64).max(0);
        let x1 = ((hi + 0.5).floor() as i64).min(mw - 1);
        let row = &prob[(ymin + r) as usize * w..];
        for x in x0..=x1 {
            sum += f64::from(row[(xmin + x) as usize]);
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

/// Grows a rectangle by `area * ratio / perimeter` on every side; returns
/// the new corners and side lengths.
fn unclip(rect: &[P; 4], ratio: f64) -> ([P; 4], f64, f64) {
    let dist = |a: P, b: P| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let (w, h) = (dist(rect[0], rect[1]), dist(rect[0], rect[3]));
    let area = w * h;
    let perimeter = 2.0 * (w + h);
    let d = if perimeter > 0.0 { area * ratio / perimeter } else { 0.0 };
    let c = (rect.iter().map(|p| p.0).sum::<f64>() / 4.0, rect.iter().map(|p| p.1).sum::<f64>() / 4.0);
    let unit = |a: P, b: P, l: f64| if l > 0.0 { ((b.0 - a.0) / l, (b.1 - a.1) / l) } else { (0.0, 0.0) };
    let u = unit(rect[0], rect[1], w);
    let v = unit(rect[0], rect[3], h);
    let (hw, hh) = (w / 2.0 + d, h / 2.0 + d);
    let at = |s: f64, t: f64| (c.0 + u.0 * s + v.0 * t, c.1 + u.1 * s + v.1 * t);
    ([at(-hw, -hh), at(hw, -hh), at(hw, hh), at(-hw, hh)], 2.0 * hw, 2.0 * hh)
}

/// `order_points_clockwise`: the two left-most points (by x) sorted by y
/// give top-left and bottom-left, the two right-most give top-right and
/// bottom-right.
fn order_clockwise(pts: [P; 4]) -> [P; 4] {
    let mut p = pts;
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut l, mut r) = ([p[0], p[1]], [p[2], p[3]]);
    l.sort_by(|a, b| a.1.total_cmp(&b.1));
    r.sort_by(|a, b| a.1.total_cmp(&b.1));
    [l[0], r[0], r[1], l[1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: DbParams = DbParams { thresh: 0.3, box_thresh: 0.6, unclip_ratio: 1.5, max_candidates: 1000 };

    fn map(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        (0..w * h).map(|i| f(i % w, i / w)).collect()
    }

    #[test]
    fn axis_aligned_box() {
        // Pixels x 10..=40, y 8..=15: centres span 30 x 7.
        let m = map(64, 32, |x, y| if (10..=40).contains(&x) && (8..=15).contains(&y) { 0.9 } else { 0.0 });
        let b = boxes_from_map(&m, 64, 32, 64, 32, &P);
        assert_eq!(b.len(), 1);
        // d = 210 * 1.5 / 74 = 4.257: x 25 +- 19.26, y 11.5 +- 7.76.
        assert_eq!(b[0].0, [(6.0, 4.0), (44.0, 4.0), (44.0, 19.0), (6.0, 19.0)]);
        assert!((b[0].1 - 0.9).abs() < 1e-6);
        // Scaled to a 2x larger destination (and clipped at its border).
        let b = boxes_from_map(&m, 64, 32, 128, 64, &P);
        assert_eq!(b[0].0, [(11.0, 7.0), (89.0, 7.0), (89.0, 39.0), (11.0, 39.0)]);
    }

    #[test]
    fn rotated_box_keeps_its_angle() {
        // A 60 x 12 bar rotated by 30 degrees around (50, 40).
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let m = map(100, 80, |x, y| {
            let (dx, dy) = (x as f64 - 50.0, y as f64 - 40.0);
            let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
            if u.abs() <= 30.0 && v.abs() <= 6.0 { 0.95 } else { 0.05 }
        });
        let b = boxes_from_map(&m, 100, 80, 100, 80, &P);
        assert_eq!(b.len(), 1);
        let q = b[0].0;
        let angle = f64::from(q[1].1 - q[0].1).atan2(f64::from(q[1].0 - q[0].0)).to_degrees();
        assert!((angle - 30.0).abs() < 3.0, "angle {angle}");
        let len = f64::from((q[1].0 - q[0].0).hypot(q[1].1 - q[0].1));
        // Bar ~60 x 11.5 px plus 2 * d (d = 60 * 11.5 * 1.5 / 143 ~ 7.2).
        assert!((len - 74.5).abs() < 3.0, "len {len}");
    }

    #[test]
    fn filters_small_and_weak_components() {
        let m = map(64, 32, |x, y| {
            if (2..=3).contains(&x) && (2..=3).contains(&y) {
                0.99 // too small
            } else if (10..=40).contains(&x) && (20..=28).contains(&y) {
                0.5 // above thresh, below box_thresh
            } else {
                0.0
            }
        });
        assert!(boxes_from_map(&m, 64, 32, 64, 32, &P).is_empty());
    }

    #[test]
    fn eight_connectivity_and_order() {
        // Two blocks touching only diagonally form one component; a third
        // block further down is separate.
        let m = map(80, 60, |x, y| {
            let a = (5..=20).contains(&x) && (5..=12).contains(&y);
            let b = (21..=40).contains(&x) && (13..=20).contains(&y);
            let c = (10..=60).contains(&x) && (40..=50).contains(&y);
            if a || b || c { 0.9 } else { 0.0 }
        });
        let comps = components(&m, 80, 60, 0.3);
        assert_eq!(comps.len(), 2);
        assert!(comps[0].iter().all(|p| p.1 <= 20) && comps[1].iter().all(|p| p.1 >= 40));
        // The diagonal pair fills too little of its rectangle to pass
        // box_thresh; the lower block becomes the only box.
        let b = boxes_from_map(&m, 80, 60, 80, 60, &P);
        assert_eq!(b.len(), 1);
        assert!(b[0].0.iter().all(|p| p.1 >= 30.0));
    }

    #[test]
    fn geometry_helpers() {
        let hull = convex_hull(vec![(0, 0), (4, 0), (4, 2), (0, 2), (2, 1), (2, 0)]);
        assert_eq!(hull.len(), 4);
        let (r, w, h) = min_area_rect(&hull).unwrap();
        assert_eq!((w * h).round(), 8.0);
        assert_eq!(mini_box(r), [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]);
        let (g, gw, gh) = unclip(&[(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)], 1.5);
        // d = 8 * 1.5 / 12 = 1.
        assert_eq!((gw, gh), (6.0, 4.0));
        assert_eq!(g, [(-1.0, -1.0), (5.0, -1.0), (5.0, 3.0), (-1.0, 3.0)]);
        assert_eq!(order_clockwise([(5.0, 3.0), (-1.0, -1.0), (-1.0, 3.0), (5.0, -1.0)]), g);
        // Score of a half-filled box.
        let m = map(10, 4, |x, _| if x < 5 { 1.0 } else { 0.0 });
        let s = box_score_fast(&m, 10, 4, &[(0.0, 0.0), (9.0, 0.0), (9.0, 3.0), (0.0, 3.0)]);
        assert!((s - 0.5).abs() < 1e-6);
    }
}
