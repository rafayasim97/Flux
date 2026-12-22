# Flux

A small machine learning engine written from scratch in Rust. It aims to be short enough to read in one sitting, so you can see how tensors, automatic differentiation and training fit together.

**Status: early and experimental.** It trains small networks on the CPU. The API will change, and it is not ready for production use.

## Quick start

You need a recent stable [Rust toolchain](https://rustup.rs).

```sh
git clone https://github.com/rafayasim97/Flux.git
cd Flux
cargo test
cargo run -p examples
```

The example trains a two-layer network on four data points and prints the loss as it falls.

## Example

```rust
use flux_core::autograd::tape::Tape;
use flux_core::ops::nn;
use flux_core::{device, Result, Shape, Tensor};

fn main() -> Result<()> {
    let dev = device::default_device();
    let mut tape = Tape::new();

    let x = Tensor::from_f32(Shape::new(vec![1, 2]), dev.clone(), &[1.0, 2.0])?.with_grad(&mut tape);
    let w = Tensor::from_f32(Shape::new(vec![2, 1]), dev.clone(), &[0.5, -0.5])?.with_grad(&mut tape);
    let y = Tensor::from_f32(Shape::new(vec![1, 1]), dev, &[1.0])?.with_grad(&mut tape);

    let pred_id = nn::matmul(&mut tape, &x, &w)?;
    let pred = tape.tensor(pred_id).clone();
    let loss_id = nn::mse(&mut tape, &pred, &y)?;
    tape.backward(loss_id)?;

    println!("loss: {:?}", tape.tensor(loss_id).to_vec_f32()?);
    Ok(())
}
```

A full training loop is in [`examples/src/main.rs`](examples/src/main.rs).

## What works

| Area | State |
| --- | --- |
| Tensors | `f32` on the CPU |
| Autograd | Tape-based reverse mode, scalar loss |
| Operations | `matmul`, `add`, `relu`, `mse` |
| Optimiser | `AdamW` (see limitations) |
| Apple Metal | Device detection, memory allocation and copies only. No compute yet |
| safetensors | Not implemented |
| CLI (`flux bench`) | Not implemented |

## Known limitations

- `AdamW` currently adds weight decay to the gradient, which is Adam with L2 regularisation, not the decoupled decay of true AdamW.
- `relu` and `mse` overwrite their input's gradient instead of adding to it, so gradients can be wrong when a tensor feeds more than one operation.
- `f16` and `bf16` types are defined, but no operation supports them.

## Repository layout

- `crates/flux-core`: the engine (tensors, autograd, operations, optimiser, devices)
- `crates/flux-cli`: command line tool, currently a placeholder
- `examples`: the small training example
- `flux_vs_cpp/flux_proto`: an earlier prototype of a small language that compiles training pipelines to Rust. It builds separately from the main workspace
- `visualizer`: Python scripts and audio from the prototype's speech experiments

## Roadmap

1. Decoupled weight decay and gradient accumulation in every operation
2. Gradient checks for every operation, run in CI
3. safetensors loading
4. Metal compute kernels
5. Working `train` and `bench` commands

## Contributing

Issues and pull requests are welcome. Please run `cargo test` first, and add a gradient check for any new operation.

## Licence

[MIT](LICENSE)
