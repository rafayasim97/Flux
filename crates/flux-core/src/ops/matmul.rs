use crate::autograd::tape::{NodeId, Tape};
use crate::{FluxError, Result, Shape};
use rayon::prelude::*;

/// Multiplies `[m, k]` by `[k, n]`.
pub fn matmul(tape: &mut Tape, a: NodeId, b: NodeId) -> Result<NodeId> {
    let (m, k) = tape.shape(a).dim2()?;
    let (k2, n) = tape.shape(b).dim2()?;
    if k != k2 {
        return Err(FluxError::Shape(format!(
            "matmul: {m}x{k} does not fit {k2}x{n}"
        )));
    }
    let (av, bv) = (tape.values(a)?, tape.values(b)?);
    let out = multiply(&av, &bv, m, k, n);
    tape.op(Shape::new([m, n]), &out, &[a, b], move |t, g| {
        if t.requires_grad(a) {
            t.add_grad(a, &multiply(g, &transpose(&bv, k, n), m, n, k))?;
        }
        if t.requires_grad(b) {
            t.add_grad(b, &multiply(&transpose(&av, m, k), g, k, m, n))?;
        }
        Ok(())
    })
}

/// Turns `[rows, cols]` into `[cols, rows]`.
pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// Plain matrix multiplication, spread over all CPU cores.
pub fn multiply(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut out = vec![0f32; m * n];
    if out.is_empty() || k == 0 {
        return out;
    }
    // Small jobs are not worth handing to other threads.
    let rows = if m * k * n < 32_768 {
        m
    } else {
        m.div_ceil(rayon::current_num_threads() * 4)
    };
    out.par_chunks_mut(rows * n)
        .zip(a.par_chunks(rows * k))
        .for_each(|(out, a)| rows_times(out, a, b, k, n));
    out
}

fn rows_times(out: &mut [f32], a: &[f32], b: &[f32], k: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the CPU features this version is compiled for were just checked.
        return unsafe { rows_times_avx2(out, a, b, k, n) };
    }
    rows_times_any::<false>(out, a, b, k, n)
}

/// The same code as below, compiled to use wider CPU instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_times_avx2(out: &mut [f32], a: &[f32], b: &[f32], k: usize, n: usize) {
    rows_times_any::<true>(out, a, b, k, n)
}

/// Adds four rows of `b` at a time, which touches `out` a quarter as often.
#[inline(always)]
fn rows_times_any<const FMA: bool>(out: &mut [f32], a: &[f32], b: &[f32], k: usize, n: usize) {
    let madd = |acc: f32, x: f32, y: f32| if FMA { x.mul_add(y, acc) } else { acc + x * y };
    // Work through `b` in blocks that fit in cache.
    let step = (32_768 / n.max(1)).clamp(4, 256) & !3;
    for start in (0..k).step_by(step) {
        let end = (start + step).min(k);
        for (out, a) in out.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
            let mut i = start;
            while i + 4 <= end {
                let (b0, rest) = b[i * n..(i + 4) * n].split_at(n);
                let (b1, rest) = rest.split_at(n);
                let (b2, b3) = rest.split_at(n);
                for ((((o, b0), b1), b2), b3) in out.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3) {
                    let mut acc = *o;
                    acc = madd(acc, a[i], *b0);
                    acc = madd(acc, a[i + 1], *b1);
                    acc = madd(acc, a[i + 2], *b2);
                    acc = madd(acc, a[i + 3], *b3);
                    *o = acc;
                }
                i += 4;
            }
            for i in i..end {
                for (o, b) in out.iter_mut().zip(&b[i * n..(i + 1) * n]) {
                    *o = madd(*o, a[i], *b);
                }
            }
        }
    }
}
