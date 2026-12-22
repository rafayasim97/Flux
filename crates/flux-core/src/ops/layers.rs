use crate::autograd::tape::{NodeId, Tape};
use crate::{FluxError, Result, Shape};

/// Looks up one row of `weight` per id, giving `[ids, width]`.
pub fn embedding(tape: &mut Tape, weight: NodeId, ids: &[usize]) -> Result<NodeId> {
    let (rows, width) = tape.shape(weight).dim2()?;
    if let Some(bad) = ids.iter().find(|&&i| i >= rows) {
        return Err(FluxError::Shape(format!(
            "embedding: id {bad} is outside the table of {rows}"
        )));
    }
    let wv = tape.values(weight)?;
    let mut out = Vec::with_capacity(ids.len() * width);
    for &i in ids {
        out.extend_from_slice(&wv[i * width..(i + 1) * width]);
    }
    let shape = Shape::new([ids.len(), width]);
    let ids = ids.to_vec();
    tape.op(shape, &out, &[weight], move |t, g| {
        let mut gw = vec![0f32; rows * width];
        for (&i, g) in ids.iter().zip(g.chunks(width)) {
            let row = &mut gw[i * width..(i + 1) * width];
            row.iter_mut().zip(g).for_each(|(w, g)| *w += g);
        }
        t.add_grad(weight, &gw)
    })
}

/// Rescales each row of `x` to mean 0 and variance 1, then applies a learned
/// `gain` and `bias`. This keeps deep networks stable while they train.
pub fn layer_norm(tape: &mut Tape, x: NodeId, gain: NodeId, bias: NodeId) -> Result<NodeId> {
    const EPS: f32 = 1e-5;
    let (rows, width) = tape.shape(x).dim2()?;
    if tape.shape(gain).numel() != width || tape.shape(bias).numel() != width {
        return Err(FluxError::Shape(
            "layer_norm: gain and bias must match the width".into(),
        ));
    }
    let (mut norm, gv, bv) = (tape.values(x)?, tape.values(gain)?, tape.values(bias)?);
    let n = width as f32;
    let mut inv_std = Vec::with_capacity(rows);
    for row in norm.chunks_mut(width) {
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + EPS).sqrt();
        row.iter_mut().for_each(|v| *v = (*v - mean) * inv);
        inv_std.push(inv);
    }
    let mut out = norm.clone();
    for row in out.chunks_mut(width) {
        for j in 0..width {
            row[j] = row[j] * gv[j] + bv[j];
        }
    }
    let shape = tape.shape(x).clone();
    tape.op(shape, &out, &[x, gain, bias], move |t, g| {
        let mut gx = vec![0f32; g.len()];
        let (mut gg, mut gb) = (vec![0f32; width], vec![0f32; width]);
        for (r, &inv) in inv_std.iter().enumerate() {
            let span = r * width..(r + 1) * width;
            let (g, z, gx) = (&g[span.clone()], &norm[span.clone()], &mut gx[span]);
            let (mut mean, mut along) = (0.0, 0.0);
            for j in 0..width {
                gg[j] += g[j] * z[j];
                gb[j] += g[j];
                gx[j] = g[j] * gv[j];
                mean += gx[j] / n;
                along += gx[j] * z[j] / n;
            }
            for j in 0..width {
                gx[j] = (gx[j] - mean - z[j] * along) * inv;
            }
        }
        t.add_grad(x, &gx)?;
        t.add_grad(gain, &gg)?;
        t.add_grad(bias, &gb)
    })
}
