use flux_core::{FluxError, Result};
use rand::Rng;

/// Gives every character that appears in the text its own number.
#[derive(Clone, Debug, PartialEq)]
pub struct Vocab {
    chars: Vec<char>,
}

impl Vocab {
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self { chars }
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        text.chars()
            .map(|c| {
                self.chars.binary_search(&c).map_err(|_| {
                    FluxError::Io(format!("the model has never seen the character {c:?}"))
                })
            })
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.chars[i]).collect()
    }

    pub fn as_text(&self) -> String {
        self.chars.iter().collect()
    }
}

/// Text split into a part to learn from and a part kept back for testing.
pub struct Dataset {
    pub vocab: Vocab,
    train: Vec<usize>,
    held_back: Vec<usize>,
    context: usize,
}

impl Dataset {
    pub fn new(text: &str, context: usize) -> Result<Self> {
        let vocab = Vocab::from_text(text);
        let mut train = vocab.encode(text)?;
        let held_back = train.split_off(train.len() * 9 / 10);
        if held_back.len() < context + 1 {
            return Err(FluxError::Io(format!(
                "the text is too short: a context of {context} needs at least {} characters",
                (context + 1) * 10
            )));
        }
        Ok(Self {
            vocab,
            train,
            held_back,
            context,
        })
    }

    /// Picks random snippets. The targets are the same text shifted by one, so
    /// the model always learns to predict the next character.
    pub fn batch(
        &self,
        size: usize,
        held_back: bool,
        rng: &mut impl Rng,
    ) -> (Vec<usize>, Vec<usize>) {
        let ids = if held_back {
            &self.held_back
        } else {
            &self.train
        };
        let (mut x, mut y) = (vec![], vec![]);
        for _ in 0..size {
            let at = rng.gen_range(0..ids.len() - self.context);
            x.extend_from_slice(&ids[at..at + self.context]);
            y.extend_from_slice(&ids[at + 1..at + self.context + 1]);
        }
        (x, y)
    }
}
