use crate::autograd::tape::{NodeId, Tape};
use crate::{FluxError, Result};

fn same_shape(tape: &Tape, name: &str, a: NodeId, b: NodeId) -> Result<()> {
    if tape.shape(a) != tape.shape(b) {
        return Err(FluxError::Shape(format!(
            "{name}: {:?} and {:?} differ",
            tape.shape(a).dims,
            tape.shape(b).dims
        )));
    }
    Ok(())
}

pub fn add(tape: &mut Tape, a: NodeId, b: NodeId) -> Result<NodeId> {
    same_shape(tape, "add", a, b)?;
    let (av, bv) = (tape.values(a)?, tape.values(b)?);
    let out: Vec<f32> = av.iter().zip(&bv).map(|(x, y)| x + y).collect();
    tape.op(tape.shape(a).clone(), &out, &[a, b], move |t, g| {
        t.add_grad(a, g)?;
        t.add_grad(b, g)
    })
}

/// Multiplies element by element.
pub fn mul(tape: &mut Tape, a: NodeId, b: NodeId) -> Result<NodeId> {
    same_shape(tape, "mul", a, b)?;
    let (av, bv) = (tape.values(a)?, tape.values(b)?);
    let out: Vec<f32> = av.iter().zip(&bv).map(|(x, y)| x * y).collect();
    tape.op(tape.shape(a).clone(), &out, &[a, b], move |t, g| {
        let ga: Vec<f32> = g.iter().zip(&bv).map(|(g, y)| g * y).collect();
        let gb: Vec<f32> = g.iter().zip(&av).map(|(g, x)| g * x).collect();
        t.add_grad(a, &ga)?;
        t.add_grad(b, &gb)
    })
}

/// Applies `f` to every element. `df` is its slope.
fn unary(tape: &mut Tape, a: NodeId, f: fn(f32) -> f32, df: fn(f32) -> f32) -> Result<NodeId> {
    let av = tape.values(a)?;
    let out: Vec<f32> = av.iter().map(|&x| f(x)).collect();
    tape.op(tape.shape(a).clone(), &out, &[a], move |t, g| {
        let ga: Vec<f32> = g.iter().zip(&av).map(|(g, &x)| g * df(x)).collect();
        t.add_grad(a, &ga)
    })
}

pub fn relu(tape: &mut Tape, a: NodeId) -> Result<NodeId> {
    unary(tape, a, |x| x.max(0.0), |x| if x > 0.0 { 1.0 } else { 0.0 })
}

// sqrt(2 / pi)
const GELU_K: f32 = 0.797_884_6;

/// GELU of one number, using the tanh approximation (as GPT-2 does).
pub fn gelu_value(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_K * (x + 0.044715 * x * x * x)).tanh())
}

/// A smooth version of relu.
pub fn gelu(tape: &mut Tape, a: NodeId) -> Result<NodeId> {
    unary(tape, a, gelu_value, |x| {
        let t = (GELU_K * (x + 0.044715 * x * x * x)).tanh();
        let inner = GELU_K * (1.0 + 3.0 * 0.044715 * x * x);
        0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * inner
    })
}
