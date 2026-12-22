//! Runs OpenAI's GPT-2 from the files Hugging Face publishes.

use crate::bpe::Bpe;
use crate::infer::{Layer, Linear, Model, Norm};
use flux_core::io::safetensors;
use flux_core::{FluxError, Result, Shape};
use std::collections::BTreeMap;
use std::path::Path;

/// GPT-2 and its tokenizer, loaded from one folder.
pub struct Gpt2 {
    pub model: Model,
    pub tokenizer: Bpe,
}

impl Gpt2 {
    /// Expects `model.safetensors`, `vocab.json` and `merges.txt`, and
    /// optionally `config.json`.
    pub fn load(folder: impl AsRef<Path>) -> Result<Self> {
        let dir = folder.as_ref();
        let tokenizer = Bpe::load(dir)?;
        let model = load_model(dir.join("model.safetensors"))?;
        if model.vocab() != tokenizer.len() {
            return Err(FluxError::Shape(format!(
                "the model knows {} tokens but the tokenizer has {}",
                model.vocab(),
                tokenizer.len()
            )));
        }
        Ok(Self { model, tokenizer })
    }
}

type Tensors = BTreeMap<String, (Shape, Vec<f32>)>;

fn take(t: &mut Tensors, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    let (shape, values) = t
        .remove(name)
        .ok_or_else(|| FluxError::Io(format!("{name} is missing; is this a GPT-2 model?")))?;
    if shape.dims != dims {
        return Err(FluxError::Shape(format!(
            "{name} is {:?}, expected {dims:?}",
            shape.dims
        )));
    }
    Ok(values)
}

fn dims2(t: &Tensors, name: &str) -> Result<(usize, usize)> {
    t.get(name)
        .ok_or_else(|| FluxError::Io(format!("{name} is missing; is this a GPT-2 model?")))?
        .0
        .dim2()
}

/// Loads GPT-2 weights of any size (small, medium, large or XL).
pub fn load_model(path: impl AsRef<Path>) -> Result<Model> {
    let path = path.as_ref();
    // Skip the stored attention masks and the output layer, which is a copy
    // of the token table.
    let file = safetensors::load_file_where(path, |n| {
        !n.ends_with(".attn.bias")
            && !n.ends_with(".attn.masked_bias")
            && !n.ends_with("lm_head.weight")
    })?;
    let mut t: Tensors = file
        .tensors
        .into_iter()
        .map(|(k, v)| {
            (
                k.strip_prefix("transformer.")
                    .map(str::to_string)
                    .unwrap_or(k),
                v,
            )
        })
        .collect();

    let (vocab, width) = dims2(&t, "wte.weight")?;
    let (context, _) = dims2(&t, "wpe.weight")?;
    let tokens = take(&mut t, "wte.weight", &[vocab, width])?;
    let positions = take(&mut t, "wpe.weight", &[context, width])?;
    let heads = read_heads(path, width)?;

    let mut layers = vec![];
    while t.contains_key(&format!("h.{}.ln_1.weight", layers.len())) {
        let p = format!("h.{}.", layers.len());
        let (_, hidden) = dims2(&t, &format!("{p}mlp.c_fc.weight"))?;
        let mut get = |name: &str, dims: &[usize]| take(&mut t, &format!("{p}{name}"), dims);
        let norm1 = Norm {
            gain: get("ln_1.weight", &[width])?,
            bias: get("ln_1.bias", &[width])?,
        };
        // Query, key and value are stored side by side in one matrix.
        let qkv = get("attn.c_attn.weight", &[width, 3 * width])?;
        let qkv_bias = get("attn.c_attn.bias", &[3 * width])?;
        let part = |n: usize| Linear {
            weight: qkv
                .chunks_exact(3 * width)
                .flat_map(|row| &row[n * width..(n + 1) * width])
                .copied()
                .collect(),
            bias: Some(qkv_bias[n * width..(n + 1) * width].to_vec()),
            outputs: width,
        };
        let (query, key, value) = (part(0), part(1), part(2));
        let mut linear = |name: &str, inputs: usize, outputs: usize| -> Result<Linear> {
            Ok(Linear {
                weight: get(&format!("{name}.weight"), &[inputs, outputs])?,
                bias: Some(get(&format!("{name}.bias"), &[outputs])?),
                outputs,
            })
        };
        let out = linear("attn.c_proj", width, width)?;
        let up = linear("mlp.c_fc", width, hidden)?;
        let down = linear("mlp.c_proj", hidden, width)?;
        let norm2 = Norm {
            gain: get("ln_2.weight", &[width])?,
            bias: get("ln_2.bias", &[width])?,
        };
        layers.push(Layer {
            norm1,
            query,
            key,
            value,
            out,
            norm2,
            up,
            down,
        });
    }
    let norm = Norm {
        gain: take(&mut t, "ln_f.weight", &[width])?,
        bias: take(&mut t, "ln_f.bias", &[width])?,
    };
    Model {
        width,
        heads,
        context,
        vocab,
        tokens,
        positions,
        layers,
        norm,
        unembed: None,
    }
    .checked()
}

/// The number of attention heads isn't in the weights, so it comes from
/// `config.json`. Without one, every GPT-2 size uses heads of 64 numbers.
fn read_heads(model: &Path, width: usize) -> Result<usize> {
    let config = model.with_file_name("config.json");
    if let Ok(text) = std::fs::read_to_string(&config) {
        let json: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| FluxError::Io(format!("{}: {e}", config.display())))?;
        if let Some(n) = json["n_head"].as_u64() {
            return Ok(n as usize);
        }
    }
    if width.is_multiple_of(64) {
        Ok(width / 64)
    } else {
        Err(FluxError::Io(format!(
            "{} is missing, so the number of heads is unknown",
            config.display()
        )))
    }
}
