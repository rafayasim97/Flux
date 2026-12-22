//! Compares every operation's gradient with a numerical estimate: nudge each
//! input a little, see how the loss moves, and check that autograd agrees.

use flux_core::autograd::tape::{NodeId, Tape};
use flux_core::ops::nn;
use flux_core::{device, Result, Shape, Tensor};

/// Repeatable numbers between -1 and 1.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as f32 / u32::MAX as f32 * 2.0 - 1.0
        })
        .collect()
}

fn check(shapes: &[&[usize]], f: impl Fn(&mut Tape, &[NodeId]) -> Result<NodeId>) {
    let inputs: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| noise(s.iter().product(), i as u32 + 1))
        .collect();
    let run = |inputs: &[Vec<f32>]| -> (Tape, Vec<NodeId>, NodeId) {
        let mut tape = Tape::new();
        let ids: Vec<NodeId> = inputs
            .iter()
            .zip(shapes)
            .map(|(v, s)| {
                let t = Tensor::from_f32(Shape::new(*s), device::default_device(), v).unwrap();
                tape.param(&t)
            })
            .collect();
        let mut out = f(&mut tape, &ids).unwrap();
        if tape.shape(out).numel() != 1 {
            // Turn any output into one number by comparing it with fixed noise.
            let shape = tape.shape(out).clone();
            let target = noise(shape.numel(), 99);
            let target = Tensor::from_f32(shape, device::default_device(), &target).unwrap();
            let target = tape.constant(&target);
            out = nn::mse(&mut tape, out, target).unwrap();
        }
        (tape, ids, out)
    };

    let (mut tape, ids, loss) = run(&inputs);
    tape.backward(loss).unwrap();
    let eps = 1e-2;
    for (n, &id) in ids.iter().enumerate() {
        let grad = tape.take_grad(id);
        for i in 0..grad.len() {
            let at = |delta: f32| {
                let mut moved = inputs.clone();
                moved[n][i] += delta;
                let (tape, _, loss) = run(&moved);
                tape.values(loss).unwrap()[0]
            };
            let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
            let gap = (grad[i] - numeric).abs();
            assert!(
                gap < 2e-3 + 0.01 * numeric.abs(),
                "input {n}, element {i}: autograd {} but numeric {numeric}",
                grad[i]
            );
        }
    }
}

#[test]
fn matmul() {
    check(&[&[3, 5], &[5, 2]], |t, x| nn::matmul(t, x[0], x[1]));
}

#[test]
fn add_and_mul() {
    check(&[&[2, 3], &[2, 3]], |t, x| nn::add(t, x[0], x[1]));
    check(&[&[2, 3], &[2, 3]], |t, x| nn::mul(t, x[0], x[1]));
}

#[test]
fn relu_and_gelu() {
    check(&[&[3, 4]], |t, x| nn::gelu(t, x[0]));
    check(&[&[3, 4]], |t, x| nn::relu(t, x[0]));
}

#[test]
fn layer_norm() {
    check(&[&[3, 6], &[6], &[6]], |t, x| {
        nn::layer_norm(t, x[0], x[1], x[2])
    });
}

#[test]
fn embedding_with_repeated_ids() {
    check(&[&[4, 3]], |t, x| nn::embedding(t, x[0], &[2, 0, 2, 3]));
}

#[test]
fn mse_both_sides() {
    check(&[&[2, 3], &[2, 3]], |t, x| nn::mse(t, x[0], x[1]));
}

#[test]
fn cross_entropy() {
    check(&[&[3, 4]], |t, x| nn::cross_entropy(t, x[0], &[1, 3, 0]));
}

#[test]
fn causal_attention() {
    // Two sequences of three positions, two heads.
    check(&[&[6, 4], &[6, 4], &[6, 4]], |t, x| {
        nn::causal_attention(t, x[0], x[1], x[2], 3, 2)
    });
}

/// The old engine overwrote gradients in relu and mse, so this gave wrong answers.
#[test]
fn a_tensor_used_twice_adds_up_its_gradients() {
    check(&[&[2, 3]], |t, x| {
        let a = nn::relu(t, x[0])?;
        let b = nn::gelu(t, x[0])?;
        let c = nn::mul(t, a, x[0])?;
        nn::add(t, b, c)
    });
}

#[test]
fn backward_skips_what_the_loss_does_not_use() {
    let mut tape = Tape::new();
    let t = Tensor::from_f32(Shape::new([1, 2]), device::default_device(), &[1.0, 2.0]).unwrap();
    let a = tape.param(&t);
    let unused = nn::relu(&mut tape, a).unwrap();
    let zero = Tensor::from_f32(Shape::new([1, 2]), device::default_device(), &[0.0; 2]).unwrap();
    let zero = tape.constant(&zero);
    let loss = nn::mse(&mut tape, a, zero).unwrap();
    tape.backward(loss).unwrap();
    assert_eq!(tape.grad(a).unwrap(), &[1.0, 2.0]);
    assert!(tape.grad(unused).is_none());
}
