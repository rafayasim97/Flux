use super::loss::softmax;
use crate::autograd::tape::{NodeId, Tape};
use crate::{FluxError, Result};
use rayon::prelude::*;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add_scaled(out: &mut [f32], x: &[f32], s: f32) {
    out.iter_mut().zip(x).for_each(|(o, x)| *o += x * s);
}

/// Causal self-attention: each position looks back at earlier positions (and
/// itself) and mixes in what it finds. It can never look ahead.
///
/// `q`, `k` and `v` are `[batch * seq, width]`, with the positions of one
/// sequence next to each other. The width is split evenly between `heads`.
pub fn causal_attention(
    tape: &mut Tape,
    q: NodeId,
    k: NodeId,
    v: NodeId,
    seq: usize,
    heads: usize,
) -> Result<NodeId> {
    let (rows, width) = tape.shape(q).dim2()?;
    if tape.shape(k) != tape.shape(q) || tape.shape(v) != tape.shape(q) {
        return Err(FluxError::Shape("attention: q, k and v differ".into()));
    }
    if seq == 0 || heads == 0 || rows % seq != 0 || width % heads != 0 {
        return Err(FluxError::Shape(format!(
            "attention: cannot split {rows}x{width} into sequences of {seq} and {heads} heads"
        )));
    }
    let hd = width / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let (qv, kv, vv) = (tape.values(q)?, tape.values(k)?, tape.values(v)?);

    // The slice for one head at one position, within one sequence.
    let at = move |pos: usize, h: usize| pos * width + h * hd..pos * width + (h + 1) * hd;

    let block = seq * width;
    let mut out = vec![0f32; rows * width];
    // Attention weights: [batch, heads, seq, seq].
    let mut probs = vec![0f32; rows / seq * heads * seq * seq];
    out.par_chunks_mut(block)
        .zip(probs.par_chunks_mut(heads * seq * seq))
        .enumerate()
        .for_each(|(b, (out, probs))| {
            let span = b * block..(b + 1) * block;
            let (q, k, v) = (&qv[span.clone()], &kv[span.clone()], &vv[span]);
            for h in 0..heads {
                for i in 0..seq {
                    let start = (h * seq + i) * seq;
                    let p = &mut probs[start..start + i + 1];
                    for (j, p) in p.iter_mut().enumerate() {
                        *p = dot(&q[at(i, h)], &k[at(j, h)]) * scale;
                    }
                    softmax(p);
                    for (j, &p) in p.iter().enumerate() {
                        add_scaled(&mut out[at(i, h)], &v[at(j, h)], p);
                    }
                }
            }
        });

    let shape = tape.shape(q).clone();
    tape.op(shape, &out, &[q, k, v], move |t, g| {
        let mut gq = vec![0f32; g.len()];
        let mut gk = vec![0f32; g.len()];
        let mut gv = vec![0f32; g.len()];
        gq.par_chunks_mut(block)
            .zip(gk.par_chunks_mut(block))
            .zip(gv.par_chunks_mut(block))
            .enumerate()
            .for_each(|(b, ((gq, gk), gv))| {
                let span = b * block..(b + 1) * block;
                let (q, k, v) = (&qv[span.clone()], &kv[span.clone()], &vv[span.clone()]);
                let g = &g[span];
                let probs = &probs[b * heads * seq * seq..];
                let mut dp = vec![0f32; seq];
                for h in 0..heads {
                    for i in 0..seq {
                        let start = (h * seq + i) * seq;
                        let p = &probs[start..start + i + 1];
                        let gi = &g[at(i, h)];
                        let mut mean = 0.0;
                        for j in 0..=i {
                            add_scaled(&mut gv[at(j, h)], gi, p[j]);
                            dp[j] = dot(gi, &v[at(j, h)]);
                            mean += p[j] * dp[j];
                        }
                        for j in 0..=i {
                            let ds = p[j] * (dp[j] - mean) * scale;
                            add_scaled(&mut gq[at(i, h)], &k[at(j, h)], ds);
                            add_scaled(&mut gk[at(j, h)], &q[at(i, h)], ds);
                        }
                    }
                }
            });
        t.add_grad(q, &gq)?;
        t.add_grad(k, &gk)?;
        t.add_grad(v, &gv)
    })
}
