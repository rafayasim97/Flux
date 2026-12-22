//! Writing text one token at a time, without the tape.
//!
//! Each step keeps the keys and values it worked out (the cache), so the next
//! token only does its own work instead of rereading everything before it.

use flux_core::ops::elemwise::gelu_value;
use flux_core::ops::loss::softmax;
use flux_core::ops::matmul::{dot, mat_times_vec, vec_times};
use flux_core::{FluxError, Result};
use rand::Rng;
use rayon::prelude::*;

/// `x` times `weight` (`[inputs, outputs]`), plus an optional bias.
pub(crate) struct Linear {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub outputs: usize,
}

impl Linear {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec_times(x, &self.weight, self.outputs);
        if let Some(b) = &self.bias {
            y.iter_mut().zip(b).for_each(|(y, b)| *y += b);
        }
        y
    }

    fn fits(&self, inputs: usize, outputs: usize) -> bool {
        self.outputs == outputs
            && self.weight.len() == inputs * outputs
            && self.bias.as_ref().is_none_or(|b| b.len() == outputs)
    }
}

pub(crate) struct Norm {
    pub gain: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        x.iter()
            .zip(&self.gain)
            .zip(&self.bias)
            .map(|((x, g), b)| (x - mean) * inv * g + b)
            .collect()
    }
}

pub(crate) struct Layer {
    pub norm1: Norm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub out: Linear,
    pub norm2: Norm,
    pub up: Linear,
    pub down: Linear,
}

/// A transformer ready to write.
pub struct Model {
    pub(crate) width: usize,
    pub(crate) heads: usize,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    /// One row per token, `[vocab, width]`.
    pub(crate) tokens: Vec<f32>,
    /// One row per position, `[context, width]`.
    pub(crate) positions: Vec<f32>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) norm: Norm,
    /// Turns the result back into a score per token, `[vocab, width]`.
    /// `None` reuses `tokens`, as GPT-2 does.
    pub(crate) unembed: Option<Vec<f32>>,
}

/// What the model remembers about the tokens it has read so far.
pub struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// How to choose each next token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 always picks the most likely token; higher values take more risks.
    pub temperature: f32,
    /// Only choose among this many of the most likely tokens. 0 means all.
    pub top_k: usize,
}

impl Sampling {
    pub const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_k: 0,
    };
}

impl Model {
    /// Checks that every part has the size the others expect.
    pub(crate) fn checked(self) -> Result<Self> {
        let w = self.width;
        let bad = |why: String| Err(FluxError::Shape(format!("model: {why}")));
        if w == 0 || self.heads == 0 || !w.is_multiple_of(self.heads) {
            return bad(format!(
                "width {w} does not split into {} heads",
                self.heads
            ));
        }
        if self.vocab == 0 || self.context == 0 || self.layers.is_empty() {
            return bad("it needs tokens, positions and at least one layer".into());
        }
        if self.tokens.len() != self.vocab * w || self.positions.len() != self.context * w {
            return bad("the token or position table has the wrong size".into());
        }
        if self
            .unembed
            .as_ref()
            .is_some_and(|u| u.len() != self.vocab * w)
        {
            return bad("the output table has the wrong size".into());
        }
        let norm_fits = |n: &Norm| n.gain.len() == w && n.bias.len() == w;
        for (i, l) in self.layers.iter().enumerate() {
            let hidden = l.up.outputs;
            let fits = norm_fits(&l.norm1)
                && norm_fits(&l.norm2)
                && [&l.query, &l.key, &l.value, &l.out]
                    .iter()
                    .all(|x| x.fits(w, w))
                && l.up.fits(w, hidden)
                && l.down.fits(hidden, w);
            if !fits {
                return bad(format!("layer {i} has a part of the wrong size"));
            }
        }
        if !norm_fits(&self.norm) {
            return bad("the final norm has the wrong size".into());
        }
        Ok(self)
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The most tokens the model can look back at.
    pub fn context(&self) -> usize {
        self.context
    }

    pub fn num_params(&self) -> usize {
        let linear = |l: &Linear| l.weight.len() + l.bias.as_ref().map_or(0, Vec::len);
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                4 * self.width
                    + [&l.query, &l.key, &l.value, &l.out, &l.up, &l.down]
                        .into_iter()
                        .map(linear)
                        .sum::<usize>()
            })
            .sum();
        self.tokens.len()
            + self.positions.len()
            + layers
            + 2 * self.width
            + self.unembed.as_ref().map_or(0, Vec::len)
    }

    pub fn cache(&self) -> Cache {
        Cache {
            keys: vec![vec![]; self.layers.len()],
            values: vec![vec![]; self.layers.len()],
            len: 0,
        }
    }

    /// Reads one more token and scores every possible next one.
    pub fn step(&self, cache: &mut Cache, token: usize) -> Result<Vec<f32>> {
        if token >= self.vocab {
            return Err(FluxError::Shape(format!(
                "token {token} is outside the vocabulary of {}",
                self.vocab
            )));
        }
        let (w, at) = (self.width, cache.len);
        if at >= self.context {
            return Err(FluxError::Shape(format!(
                "the model can only look back {} tokens",
                self.context
            )));
        }
        let mut x: Vec<f32> = self.tokens[token * w..][..w]
            .iter()
            .zip(&self.positions[at * w..][..w])
            .map(|(t, p)| t + p)
            .collect();
        for (l, layer) in self.layers.iter().enumerate() {
            let h = layer.norm1.apply(&x);
            let q = layer.query.apply(&h);
            cache.keys[l].extend(layer.key.apply(&h));
            cache.values[l].extend(layer.value.apply(&h));
            let a = attend(&q, &cache.keys[l], &cache.values[l], self.heads);
            add_into(&mut x, &layer.out.apply(&a));

            let h = layer.norm2.apply(&x);
            let mut h = layer.up.apply(&h);
            h.iter_mut().for_each(|v| *v = gelu_value(*v));
            add_into(&mut x, &layer.down.apply(&h));
        }
        cache.len += 1;
        let x = self.norm.apply(&x);
        Ok(mat_times_vec(
            self.unembed.as_ref().unwrap_or(&self.tokens),
            &x,
        ))
    }

    /// Reads several tokens and returns the scores after the last one.
    pub fn read(&self, cache: &mut Cache, tokens: &[usize]) -> Result<Vec<f32>> {
        let mut scores = vec![];
        for &t in tokens {
            scores = self.step(cache, t)?;
        }
        Ok(scores)
    }

    /// Continues `prompt` by `length` tokens, calling `on_token` as each one
    /// arrives. When the model runs out of room it starts again from the most
    /// recent half of the text.
    pub fn generate(
        &self,
        prompt: &[usize],
        length: usize,
        sampling: Sampling,
        rng: &mut impl Rng,
        mut on_token: impl FnMut(usize),
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(FluxError::Io("the prompt is empty".into()));
        }
        let mut ids = prompt.to_vec();
        let mut cache = self.cache();
        let mut scores = self.read(&mut cache, &ids[ids.len().saturating_sub(self.context)..])?;
        let start = ids.len();
        for i in 0..length {
            let id = pick(&scores, sampling, rng);
            on_token(id);
            ids.push(id);
            if i + 1 == length {
                break;
            }
            scores = if cache.len < self.context {
                self.step(&mut cache, id)?
            } else {
                cache = self.cache();
                let keep = (self.context / 2).max(1);
                self.read(&mut cache, &ids[ids.len() - keep..])?
            };
        }
        Ok(ids.split_off(start))
    }

    /// A model of the given size filled with made-up numbers, for measuring speed.
    #[doc(hidden)]
    pub fn for_benchmark(
        vocab: usize,
        context: usize,
        width: usize,
        layers: usize,
        heads: usize,
    ) -> Result<Self> {
        let fill = |n: usize| {
            (0..n)
                .map(|i| ((i % 97) as f32 - 48.0) * 1e-3)
                .collect::<Vec<f32>>()
        };
        let linear = |i: usize, o: usize| Linear {
            weight: fill(i * o),
            bias: Some(fill(o)),
            outputs: o,
        };
        let norm = || Norm {
            gain: vec![1.0; width],
            bias: vec![0.0; width],
        };
        Model {
            width,
            heads,
            context,
            vocab,
            tokens: fill(vocab * width),
            positions: fill(context * width),
            layers: (0..layers)
                .map(|_| Layer {
                    norm1: norm(),
                    query: linear(width, width),
                    key: linear(width, width),
                    value: linear(width, width),
                    out: linear(width, width),
                    norm2: norm(),
                    up: linear(width, 4 * width),
                    down: linear(4 * width, width),
                })
                .collect(),
            norm: norm(),
            unembed: None,
        }
        .checked()
    }
}

fn add_into(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// Causal attention for the newest position: it can see every cached one.
fn attend(q: &[f32], keys: &[f32], values: &[f32], heads: usize) -> Vec<f32> {
    let w = q.len();
    let hd = w / heads;
    let seen = keys.len() / w;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; w];
    out.par_chunks_mut(hd).enumerate().for_each(|(h, out)| {
        let q = &q[h * hd..][..hd];
        let mut p: Vec<f32> = (0..seen)
            .map(|t| dot(q, &keys[t * w + h * hd..][..hd]) * scale)
            .collect();
        softmax(&mut p);
        for (t, p) in p.iter().enumerate() {
            add_into_scaled(out, &values[t * w + h * hd..][..hd], *p);
        }
    });
    out
}

fn add_into_scaled(x: &mut [f32], y: &[f32], s: f32) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y * s);
}

fn pick(scores: &[f32], s: Sampling, rng: &mut impl Rng) -> usize {
    let best = (0..scores.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .expect("the vocabulary is never empty");
    if s.temperature <= 0.0 {
        return best;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if s.top_k > 0 && s.top_k < scores.len() {
        order.select_nth_unstable_by(s.top_k - 1, |&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(s.top_k);
    }
    let mut probs: Vec<f32> = order.iter().map(|&i| scores[i] / s.temperature).collect();
    softmax(&mut probs);
    let mut dice: f32 = rng.gen();
    for (&i, p) in order.iter().zip(&probs) {
        dice -= p;
        if dice < 0.0 {
            return i;
        }
    }
    best
}
