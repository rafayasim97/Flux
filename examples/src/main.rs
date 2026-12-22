//! The smallest useful network: two layers learning four examples.

use flux_core::autograd::tape::Tape;
use flux_core::ops::nn;
use flux_core::optim::adamw::AdamW;
use flux_core::{device, Result, Shape, Tensor};
use rand::thread_rng;
use rand_distr::{Distribution, Normal};

fn main() -> Result<()> {
    let x = tensor(
        [4, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    )?;
    let y = tensor([4, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])?;

    let mut weights = [random(3, 8)?, random(8, 2)?];
    let mut opt = AdamW::new(0.05);

    for step in 0..200 {
        // Forward: make a guess and measure how wrong it is.
        let mut tape = Tape::new();
        let (x, y) = (tape.constant(&x), tape.constant(&y));
        let (w1, w2) = (tape.param(&weights[0]), tape.param(&weights[1]));
        let h = nn::matmul(&mut tape, x, w1)?;
        let h = nn::relu(&mut tape, h)?;
        let guess = nn::matmul(&mut tape, h, w2)?;
        let loss = nn::mse(&mut tape, guess, y)?;

        // Backward: work out which way each weight should move.
        tape.backward(loss)?;

        // Update: nudge the weights.
        let grads = [tape.take_grad(w1), tape.take_grad(w2)];
        opt.step(&mut weights, &grads)?;

        if step % 20 == 0 {
            println!("step {step} loss {}", tape.values(loss)?[0]);
        }
    }
    Ok(())
}

fn tensor(shape: [usize; 2], values: &[f32]) -> Result<Tensor> {
    Tensor::from_f32(Shape::new(shape), device::default_device(), values)
}

fn random(rows: usize, cols: usize) -> Result<Tensor> {
    let normal = Normal::new(0.0, 0.02).expect("the spread is positive");
    let values: Vec<f32> = (0..rows * cols)
        .map(|_| normal.sample(&mut thread_rng()))
        .collect();
    tensor([rows, cols], &values)
}
