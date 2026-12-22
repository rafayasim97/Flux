use crate::autograd::tape::{NodeId, Tape};
use crate::{FluxError, Result, Shape};

/// Mean squared error between a prediction and a target of the same shape.
pub fn mse(tape: &mut Tape, pred: NodeId, target: NodeId) -> Result<NodeId> {
    if tape.shape(pred) != tape.shape(target) {
        return Err(FluxError::Shape("mse: shapes differ".into()));
    }
    let (pv, tv) = (tape.values(pred)?, tape.values(target)?);
    let n = pv.len() as f32;
    let diff: Vec<f32> = pv.iter().zip(&tv).map(|(p, t)| p - t).collect();
    let loss = diff.iter().map(|d| d * d).sum::<f32>() / n;
    tape.op(Shape::new([1]), &[loss], &[pred, target], move |t, g| {
        let gp: Vec<f32> = diff.iter().map(|d| g[0] * 2.0 * d / n).collect();
        t.add_grad(pred, &gp)?;
        let gt: Vec<f32> = gp.iter().map(|g| -g).collect();
        t.add_grad(target, &gt)
    })
}

/// How surprised the model is by the right answers.
///
/// `logits` is `[rows, classes]` and `targets` holds the right class per row.
/// Guessing at random scores `ln(classes)`; a perfect model scores 0.
pub fn cross_entropy(tape: &mut Tape, logits: NodeId, targets: &[usize]) -> Result<NodeId> {
    let (rows, classes) = tape.shape(logits).dim2()?;
    if targets.len() != rows || targets.iter().any(|&t| t >= classes) {
        return Err(FluxError::Shape("cross_entropy: bad targets".into()));
    }
    let mut probs = tape.values(logits)?;
    let mut loss = 0.0;
    for (row, &target) in probs.chunks_mut(classes).zip(targets) {
        softmax(row);
        loss -= row[target].max(f32::MIN_POSITIVE).ln();
    }
    let n = rows as f32;
    let targets = targets.to_vec();
    tape.op(Shape::new([1]), &[loss / n], &[logits], move |t, g| {
        // The gradient is simply (probabilities - right answer) / rows.
        let mut gl = probs.clone();
        for (row, &target) in gl.chunks_mut(classes).zip(&targets) {
            row[target] -= 1.0;
            row.iter_mut().for_each(|v| *v *= g[0] / n);
        }
        t.add_grad(logits, &gl)
    })
}

/// Turns scores into probabilities that sum to 1.
pub fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    row.iter_mut().for_each(|v| *v /= sum);
}
