use crate::infer::{Layer, Linear, Model, Norm, Sampling};
use crate::Vocab;
use flux_core::autograd::tape::{NodeId, Tape};
use flux_core::io::safetensors;
use flux_core::ops::matmul::transpose;
use flux_core::ops::nn;
use flux_core::{device, FluxError, Result, Shape, Tensor};
use rand::Rng;
use rand_distr::{Distribution, Normal};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// How many characters the model can look back at.
    pub context: usize,
    /// How many numbers describe each character inside the model.
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
}

pub struct Gpt {
    pub config: Config,
    pub vocab: Vocab,
    names: Vec<String>,
    pub params: Vec<Tensor>,
}

/// Name, shape and starting values of every weight, in the order `forward`
/// uses them. `None` means all ones; otherwise it is the random spread.
fn layout(c: &Config, vocab: usize) -> Vec<(String, Vec<usize>, Option<f32>)> {
    let w = c.width;
    let spread = Some(0.02);
    // Layers add up, so the ones that write to the running total start smaller.
    let out = Some(0.02 / (2.0 * c.layers as f32).sqrt());
    let zero = Some(0.0);
    let mut all = vec![
        ("characters".into(), vec![vocab, w], spread),
        ("positions".into(), vec![c.context, w], spread),
    ];
    for l in 0..c.layers {
        let mut add = |name: &str, dims: Vec<usize>, init| {
            all.push((format!("layers.{l}.{name}"), dims, init));
        };
        add("norm1.gain", vec![w], None);
        add("norm1.bias", vec![w], zero);
        add("attention.query", vec![w, w], spread);
        add("attention.key", vec![w, w], spread);
        add("attention.value", vec![w, w], spread);
        add("attention.out", vec![w, w], out);
        add("norm2.gain", vec![w], None);
        add("norm2.bias", vec![w], zero);
        add("mlp.up", vec![w, 4 * w], spread);
        add("mlp.down", vec![4 * w, w], out);
    }
    all.push(("norm.gain".into(), vec![w], None));
    all.push(("norm.bias".into(), vec![w], zero));
    all.push(("head".into(), vec![w, vocab], spread));
    all
}

impl Gpt {
    pub fn new(config: Config, vocab: Vocab, rng: &mut impl Rng) -> Result<Self> {
        check(&config, &vocab)?;
        let (mut names, mut params) = (vec![], vec![]);
        for (name, dims, init) in layout(&config, vocab.len()) {
            let n = dims.iter().product();
            let values: Vec<f32> = match init {
                None => vec![1.0; n],
                Some(spread) => {
                    let normal = Normal::new(0.0, spread).expect("spread is never negative");
                    (0..n).map(|_| normal.sample(rng)).collect()
                }
            };
            names.push(name);
            params.push(Tensor::from_f32(
                Shape::new(dims),
                device::default_device(),
                &values,
            )?);
        }
        Ok(Self {
            config,
            vocab,
            names,
            params,
        })
    }

    pub fn num_params(&self) -> usize {
        self.params.iter().map(|p| p.shape.numel()).sum()
    }

    /// Scores every possible next character at every position.
    ///
    /// `ids` holds one or more sequences of `seq` characters, end to end.
    pub fn forward(
        &self,
        tape: &mut Tape,
        params: &[NodeId],
        ids: &[usize],
        seq: usize,
    ) -> Result<NodeId> {
        if seq == 0 || seq > self.config.context || !ids.len().is_multiple_of(seq) {
            return Err(FluxError::Shape(format!(
                "{} characters do not split into sequences of {seq} (context is {})",
                ids.len(),
                self.config.context
            )));
        }
        let mut params = params.iter().copied();
        let mut next = || params.next().expect("one node per weight");

        // What each character is, plus where it sits.
        let positions: Vec<usize> = (0..ids.len()).map(|i| i % seq).collect();
        let what = nn::embedding(tape, next(), ids)?;
        let place = nn::embedding(tape, next(), &positions)?;
        let mut x = nn::add(tape, what, place)?;

        for _ in 0..self.config.layers {
            // Attention: gather information from earlier characters.
            let h = nn::layer_norm(tape, x, next(), next())?;
            let q = nn::matmul(tape, h, next())?;
            let k = nn::matmul(tape, h, next())?;
            let v = nn::matmul(tape, h, next())?;
            let h = nn::causal_attention(tape, q, k, v, seq, self.config.heads)?;
            let h = nn::matmul(tape, h, next())?;
            x = nn::add(tape, x, h)?;

            // MLP: think about what was gathered.
            let h = nn::layer_norm(tape, x, next(), next())?;
            let h = nn::matmul(tape, h, next())?;
            let h = nn::gelu(tape, h)?;
            let h = nn::matmul(tape, h, next())?;
            x = nn::add(tape, x, h)?;
        }
        let x = nn::layer_norm(tape, x, next(), next())?;
        nn::matmul(tape, x, next())
    }

    /// Runs one batch and returns the loss and the gradient of every weight.
    pub fn loss_and_grads(&self, x: &[usize], y: &[usize]) -> Result<(f32, Vec<Vec<f32>>)> {
        let mut tape = Tape::new();
        let ids: Vec<NodeId> = self.params.iter().map(|p| tape.param(p)).collect();
        let logits = self.forward(&mut tape, &ids, x, self.config.context)?;
        let loss = nn::cross_entropy(&mut tape, logits, y)?;
        tape.backward(loss)?;
        let grads = ids.iter().map(|&id| tape.take_grad(id)).collect();
        Ok((tape.values(loss)?[0], grads))
    }

    pub fn loss(&self, x: &[usize], y: &[usize]) -> Result<f32> {
        let mut tape = Tape::new();
        let ids: Vec<NodeId> = self.params.iter().map(|p| tape.constant(p)).collect();
        let logits = self.forward(&mut tape, &ids, x, self.config.context)?;
        let loss = nn::cross_entropy(&mut tape, logits, y)?;
        Ok(tape.values(loss)?[0])
    }

    /// Continues `prompt`, calling `on_char` as each new character arrives.
    pub fn generate(
        &self,
        prompt: &str,
        length: usize,
        sampling: Sampling,
        rng: &mut impl Rng,
        mut on_char: impl FnMut(&str),
    ) -> Result<String> {
        let ids = self.vocab.encode(prompt)?;
        let new = self
            .to_inference()?
            .generate(&ids, length, sampling, rng, |id| {
                on_char(&self.vocab.decode(&[id]));
            })?;
        Ok(self.vocab.decode(&new))
    }

    /// A copy of the model that writes quickly, using a cache.
    pub fn to_inference(&self) -> Result<Model> {
        let values = self
            .params
            .iter()
            .map(|p| p.to_vec_f32())
            .collect::<Result<Vec<_>>>()?;
        let mut values = values.into_iter();
        let mut next = || values.next().expect("one list per weight");
        let (w, vocab) = (self.config.width, self.vocab.len());
        let linear = |weight: Vec<f32>, outputs: usize| Linear {
            weight,
            bias: None,
            outputs,
        };
        let tokens = next();
        let positions = next();
        let layers = (0..self.config.layers)
            .map(|_| Layer {
                norm1: Norm {
                    gain: next(),
                    bias: next(),
                },
                query: linear(next(), w),
                key: linear(next(), w),
                value: linear(next(), w),
                out: linear(next(), w),
                norm2: Norm {
                    gain: next(),
                    bias: next(),
                },
                up: linear(next(), 4 * w),
                down: linear(next(), w),
            })
            .collect();
        let norm = Norm {
            gain: next(),
            bias: next(),
        };
        let head = next();
        Model {
            width: w,
            heads: self.config.heads,
            context: self.config.context,
            vocab,
            tokens,
            positions,
            layers,
            norm,
            unembed: Some(transpose(&head, w, vocab)),
        }
        .checked()
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let c = &self.config;
        let metadata = BTreeMap::from([
            ("format".to_string(), "flux-lm".to_string()),
            ("vocab".to_string(), self.vocab.as_text()),
            ("context".to_string(), c.context.to_string()),
            ("width".to_string(), c.width.to_string()),
            ("layers".to_string(), c.layers.to_string()),
            ("heads".to_string(), c.heads.to_string()),
        ]);
        let tensors: Vec<(String, Tensor)> = self
            .names
            .iter()
            .cloned()
            .zip(self.params.iter().cloned())
            .collect();
        safetensors::save_file(path, &tensors, &metadata)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = safetensors::load_file(path)?;
        let text = |key: &str| {
            file.metadata
                .get(key)
                .ok_or_else(|| FluxError::Io(format!("not a Flux model: {key} is missing")))
        };
        let number = |key: &str| -> Result<usize> {
            text(key)?
                .parse()
                .map_err(|_| FluxError::Io(format!("{key} is not a number")))
        };
        let config = Config {
            context: number("context")?,
            width: number("width")?,
            layers: number("layers")?,
            heads: number("heads")?,
        };
        let vocab = Vocab::from_text(text("vocab")?);
        check(&config, &vocab)?;
        if config.layers > file.tensors.len() {
            return Err(FluxError::Io("layers are missing from the file".into()));
        }
        let (mut names, mut params) = (vec![], vec![]);
        for (name, dims, _) in layout(&config, vocab.len()) {
            let (shape, values) = file
                .tensors
                .remove(&name)
                .ok_or_else(|| FluxError::Io(format!("{name} is missing from the file")))?;
            if shape.dims != dims {
                return Err(FluxError::Shape(format!(
                    "{name} is {:?}, expected {dims:?}",
                    shape.dims
                )));
            }
            names.push(name);
            params.push(Tensor::from_f32(shape, device::default_device(), &values)?);
        }
        Ok(Self {
            config,
            vocab,
            names,
            params,
        })
    }
}

fn check(c: &Config, vocab: &Vocab) -> Result<()> {
    if c.context == 0 || c.width == 0 || c.layers == 0 || c.heads == 0 || vocab.is_empty() {
        return Err(FluxError::Shape(
            "every size must be at least 1, and the text cannot be empty".into(),
        ));
    }
    if !c.width.is_multiple_of(c.heads) {
        return Err(FluxError::Shape(format!(
            "width {} does not divide evenly into {} heads",
            c.width, c.heads
        )));
    }
    Ok(())
}
