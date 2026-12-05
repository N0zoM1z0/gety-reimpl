//! Turning encoder output into the stored chunk embedding.
//!
//! The reference embeds `"passage: " + chunk text`, mean-pools the last
//! hidden state over the attention mask, and stores the vector as 384
//! signed bytes scaled so that its largest component is ±127
//! (`chunks.embedding`, `embedding_version` 4). Cosine similarity is
//! scale-invariant, so the per-vector scale is not stored.

/// Prefix the reference puts before every chunk text it embeds.
pub const PASSAGE_PREFIX: &str = "passage: ";
/// E5 query prefix (by the model family's convention).
pub const QUERY_PREFIX: &str = "query: ";

/// Mean of the hidden states of one sequence over the positions whose mask
/// is non-zero. `hidden` is `seq × dim`, row-major.
pub fn mean_pool(hidden: &[f32], mask: &[i64], seq: usize, dim: usize) -> Vec<f32> {
    assert!(
        hidden.len() >= seq * dim && mask.len() >= seq,
        "hidden/mask shorter than seq × dim"
    );
    let mut sum = vec![0f32; dim];
    let mut count = 0f32;
    for (row, &m) in hidden.chunks_exact(dim).take(seq).zip(mask) {
        if m != 0 {
            for (s, &h) in sum.iter_mut().zip(row) {
                *s += h;
            }
            count += 1.0;
        }
    }
    // Same clamp as sentence-transformers: an all-padding row stays zero.
    let denom = count.max(1e-9);
    for s in &mut sum {
        *s /= denom;
    }
    sum
}

/// [`mean_pool`] for a `batch × seq × dim` tensor and a `batch × seq` mask.
pub fn mean_pool_batch(hidden: &[f32], mask: &[i64], batch: usize, seq: usize, dim: usize) -> Vec<Vec<f32>> {
    (0..batch)
        .map(|b| {
            mean_pool(
                &hidden[b * seq * dim..(b + 1) * seq * dim],
                &mask[b * seq..(b + 1) * seq],
                seq,
                dim,
            )
        })
        .collect()
}

/// Scales `v` to unit Euclidean length (a zero vector stays zero).
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v {
            *x /= norm;
        }
    }
}

/// The reference's int8 code: `round(x · 127 / max|x|)`, so the largest
/// component maps to ±127 and -128 never occurs. A zero vector encodes to
/// zeros.
pub fn quantize_i8(v: &[f32]) -> Vec<i8> {
    let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if max == 0.0 || !max.is_finite() {
        return vec![0; v.len()];
    }
    let scale = 127.0 / max;
    v.iter()
        .map(|x| (x * scale).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

/// Inverse of [`quantize_i8`] up to the lost scale: the unit vector in the
/// direction of the code.
pub fn dequantize_i8(q: &[i8]) -> Vec<f32> {
    let mut v: Vec<f32> = q.iter().map(|&x| x as f32 / 127.0).collect();
    l2_normalize(&mut v);
    v
}

/// The stored BLOB bytes of a code (two's complement, one byte per dim).
pub fn i8_to_bytes(q: &[i8]) -> Vec<u8> {
    q.iter().map(|&x| x as u8).collect()
}

/// Reads a stored BLOB back into a code.
pub fn bytes_to_i8(b: &[u8]) -> Vec<i8> {
    b.iter().map(|&x| x as i8).collect()
}

/// Cosine similarity of two codes.
pub fn cosine_i8(a: &[i8], b: &[i8]) -> f32 {
    let (mut dot, mut na, mut nb) = (0i64, 0i64, 0i64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as i64, y as i64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f64 / ((na as f64).sqrt() * (nb as f64).sqrt())) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_pool_respects_mask() {
        let hidden = [1.0, 2.0, 3.0, 4.0, 100.0, 100.0];
        assert_eq!(mean_pool(&hidden, &[1, 1, 0], 3, 2), [2.0, 3.0]);
        assert_eq!(mean_pool(&hidden, &[0, 0, 0], 3, 2), [0.0, 0.0]);
        let b = mean_pool_batch(&[1.0, 3.0, 5.0, 7.0], &[1, 1, 1, 0], 2, 2, 1);
        assert_eq!(b, [vec![2.0], vec![5.0]]);
    }

    #[test]
    fn normalize() {
        let mut v = [3.0, 4.0];
        l2_normalize(&mut v);
        assert_eq!(v, [0.6, 0.8]);
        let mut z = [0.0, 0.0];
        l2_normalize(&mut z);
        assert_eq!(z, [0.0, 0.0]);
    }

    #[test]
    fn int8_code() {
        let q = quantize_i8(&[0.5, -0.25, 0.1, -0.5]);
        assert_eq!(q, [127, -64, 25, -127]);
        assert_eq!(quantize_i8(&[0.0; 3]), [0, 0, 0]);
        let v = dequantize_i8(&q);
        assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(bytes_to_i8(&i8_to_bytes(&q)), q);
        assert!((cosine_i8(&q, &q) - 1.0).abs() < 1e-6);
    }
}
