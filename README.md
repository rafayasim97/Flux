# Flux

A small machine learning engine written from scratch in Rust. It trains its own small GPT, and runs OpenAI's GPT-2. It aims to be short enough to read, so you can see how tensors, automatic differentiation, transformers and training fit together.

**Status: early and experimental.** It trains small models on the CPU. The API will change, and it is not ready for production use.

## Train a tiny GPT

You need a recent stable [Rust toolchain](https://rustup.rs) and a plain text file. [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) is a good first one: save it as `input.txt`.

```sh
git clone https://github.com/rafayasim97/Flux.git
cd Flux
cargo run --release -- train input.txt --steps 3000
cargo run --release -- generate model.safetensors --prompt "ROMEO:"
```

With those settings the model has 351,744 weights and took just under 6 minutes on a 2-core cloud machine. Its loss on text it had never seen fell from 4.18 to 1.69, and it wrote this:

```text
ROMEO:
When ear; wheth need lawled dead?

First Keeperise:
He do him days harm bear to here prodater,
And o' they told prospers blood rath,
```

It has learned the shape of a play, some real words and plenty of invented ones. It has no idea what any of it means. A bigger model and longer training (`--width`, `--layers`, `--context`, `--steps`) do better, but take longer.

`cargo run --release -- bench` measures the speed on your computer.

## Run GPT-2

Download GPT-2 small (about 550 MB) from Hugging Face into a folder called `gpt2`. These commands work on Windows, macOS and Linux:

```sh
mkdir gpt2
curl -L -o gpt2/model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
curl -L -o gpt2/vocab.json https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json
curl -L -o gpt2/merges.txt https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt
curl -L -o gpt2/config.json https://huggingface.co/openai-community/gpt2/resolve/main/config.json
cargo run --release -- generate gpt2 --prompt "The meaning of life is" --length 60
```

Add `--temperature 0` to always pick the most likely next word. The bigger sizes (`gpt2-medium`, `gpt2-large`, `gpt2-xl`) use the same files and commands. They need more memory and write more slowly.

Flux runs GPT-2 on the CPU. On a 2-core cloud machine a GPT-2 small sized model wrote 36 tokens a second (a token is about three quarters of a word). GPT-2 is OpenAI's, released under a modified MIT licence.

## Use the engine directly

```rust
use flux_core::autograd::tape::Tape;
use flux_core::ops::nn;
use flux_core::{device, Result, Shape, Tensor};

fn main() -> Result<()> {
    let dev = device::default_device();
    let x = Tensor::from_f32(Shape::new([1, 2]), dev.clone(), &[1.0, 2.0])?;
    let w = Tensor::from_f32(Shape::new([2, 1]), dev.clone(), &[0.5, -0.5])?;
    let y = Tensor::from_f32(Shape::new([1, 1]), dev, &[1.0])?;

    let mut tape = Tape::new();
    let (x, w, y) = (tape.constant(&x), tape.param(&w), tape.constant(&y));
    let guess = nn::matmul(&mut tape, x, w)?;
    let loss = nn::mse(&mut tape, guess, y)?;
    tape.backward(loss)?;

    println!("loss {:?}, gradient {:?}", tape.values(loss)?, tape.grad(w));
    Ok(())
}
```

[`examples/src/main.rs`](examples/src/main.rs) is a full training loop in about 60 lines. Run it with `cargo run -p examples`.

## What works

| Area | State |
| --- | --- |
| Tensors | `f32` on the CPU |
| Autograd | Tape-based reverse mode, scalar loss |
| Operations | `matmul`, `add`, `mul`, `relu`, `gelu`, `embedding`, `layer_norm`, `causal_attention`, `mse`, `cross_entropy` |
| Optimiser | AdamW with decoupled weight decay, gradient clipping |
| Speed | Multi-threaded, with AVX2 where the CPU has it |
| Writing | Keeps a cache, so each new token only does its own work |
| Tokenizers | One character at a time, or GPT-2's word pieces (byte-level BPE) |
| Pretrained models | GPT-2, any size, for writing |
| safetensors | Load `F32`, `F16` and `BF16`; save `F32` |
| GPU | None yet. Apple Metal can hold data but not compute |

Every operation is checked against a numerical estimate of its gradient, and so is the whole GPT. The GPT-2 code is checked against a separate numpy version of GPT-2 (`crates/flux-lm/tests/data`), and the tokenizer gave the same 340,174 tokens as the `gpt-tokenizer` package on all of Tiny Shakespeare plus tricky Unicode.

## Known limitations

- Everything runs in `f32` on the CPU. Half-precision files are converted when loaded.
- GPT-2 can write but not be trained further yet.
- `<|endoftext|>` in a prompt is read as ordinary text, not as GPT-2's special token.

## Repository layout

- `crates/flux-core`: the engine (tensors, autograd, operations, optimiser, devices)
- `crates/flux-lm`: the GPT, GPT-2, tokenizers and the writing cache
- `crates/flux-cli`: the `flux` command (`train`, `generate`, `bench`)
- `examples`: the smallest useful network
- `flux_vs_cpp/flux_proto`: an earlier prototype of a small language that compiles training pipelines to Rust. It builds separately from the main workspace
- `visualizer`: Python scripts and audio from the prototype's speech experiments

## Roadmap

1. GPU compute
2. Fine-tune GPT-2 on your own text
3. Smaller, faster weights (8-bit)

## Contributing

Issues and pull requests are welcome. Please run `cargo test --workspace` first, and add a gradient check for any new operation.

## Licence

[MIT](LICENSE)
