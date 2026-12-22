//! GPT-2's tokenizer: byte-level byte-pair encoding.
//!
//! Text is cut into words, each word is turned into bytes, and the most common
//! pairs are merged step by step, in the order GPT-2 learned them.

use flux_core::{FluxError, Result};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

pub struct Bpe {
    decoder: Vec<String>,
    /// The byte each character in the vocabulary stands for.
    bytes: HashMap<char, u8>,
    /// Token id for each single byte.
    byte_ids: [usize; 256],
    /// For each pair of tokens: when GPT-2 learned to merge them, and the result.
    merges: HashMap<(usize, usize), (usize, usize)>,
    cache: Mutex<HashMap<String, Vec<usize>>>,
}

/// GPT-2 stores bytes as printable characters, so spaces and control bytes
/// show up in the vocabulary. A space, for example, becomes `Ġ`.
pub fn byte_to_char(b: u8) -> char {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    if printable(b) {
        return char::from(b);
    }
    let before = (0..b).filter(|&x| !printable(x)).count() as u32;
    char::from_u32(256 + before).expect("always a valid character")
}

fn bad(why: impl std::fmt::Display) -> FluxError {
    FluxError::Io(format!("tokenizer: {why}"))
}

impl Bpe {
    /// Loads `vocab.json` and `merges.txt` (Hugging Face names), or
    /// `encoder.json` and `vocab.bpe` (OpenAI names), from a folder.
    pub fn load(folder: impl AsRef<Path>) -> Result<Self> {
        let dir = folder.as_ref();
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
        let (vocab, merges) = match (read("vocab.json"), read("merges.txt")) {
            (Some(v), Some(m)) => (v, m),
            _ => match (read("encoder.json"), read("vocab.bpe")) {
                (Some(v), Some(m)) => (v, m),
                _ => {
                    return Err(bad(format!(
                        "{} needs vocab.json and merges.txt",
                        dir.display()
                    )))
                }
            },
        };
        Self::from_strs(&vocab, &merges)
    }

    pub fn from_strs(vocab_json: &str, merges: &str) -> Result<Self> {
        let encoder: HashMap<String, usize> = serde_json::from_str(vocab_json).map_err(bad)?;
        let mut decoder = vec![None; encoder.len()];
        for (token, &id) in &encoder {
            match decoder.get_mut(id) {
                Some(slot @ None) => *slot = Some(token.clone()),
                _ => return Err(bad(format!("id {id} is used twice or out of range"))),
            }
        }
        let decoder: Vec<String> = decoder
            .into_iter()
            .map(|t| t.expect("all ids are filled"))
            .collect();

        let bytes: HashMap<char, u8> = (0..=255u8).map(|b| (byte_to_char(b), b)).collect();
        let mut byte_ids = [0; 256];
        for b in 0..=255u8 {
            byte_ids[b as usize] = *encoder
                .get(&byte_to_char(b).to_string())
                .ok_or_else(|| bad(format!("the vocabulary has no token for byte {b}")))?;
        }
        if let Some(t) = decoder
            .iter()
            .find(|t| t.chars().any(|c| !bytes.contains_key(&c)))
        {
            return Err(bad(format!("{t:?} is not a byte-level token")));
        }

        let mut ranked = HashMap::new();
        let lines = merges
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"));
        for (rank, line) in lines.enumerate() {
            let (a, b) = line
                .split_once(' ')
                .ok_or_else(|| bad(format!("merge line {line:?} is not two tokens")))?;
            if let (Some(&a_id), Some(&b_id), Some(&merged)) = (
                encoder.get(a),
                encoder.get(b),
                encoder.get(&format!("{a}{b}")),
            ) {
                ranked.entry((a_id, b_id)).or_insert((rank, merged));
            }
        }
        Ok(Self {
            decoder,
            bytes,
            byte_ids,
            merges: ranked,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn len(&self) -> usize {
        self.decoder.len()
    }

    pub fn is_empty(&self) -> bool {
        self.decoder.is_empty()
    }

    /// Turns text into token ids. Special tokens such as `<|endoftext|>` are
    /// treated as ordinary text.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = vec![];
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        for word in split_words(text) {
            if let Some(ids) = cache.get(word) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.merge(word);
            out.extend_from_slice(&ids);
            if cache.len() < 100_000 {
                cache.insert(word.to_string(), ids);
            }
        }
        out
    }

    fn merge(&self, word: &str) -> Vec<usize> {
        let mut parts: Vec<usize> = word.bytes().map(|b| self.byte_ids[b as usize]).collect();
        while parts.len() > 1 {
            // The pair GPT-2 learned to merge first.
            let best = parts
                .windows(2)
                .filter_map(|p| {
                    self.merges
                        .get(&(p[0], p[1]))
                        .map(|&(rank, id)| (rank, p[0], p[1], id))
                })
                .min();
            let Some((_, a, b, merged)) = best else { break };
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == a && parts[i + 1] == b {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(parts[i]);
                    i += 1;
                }
            }
            parts = next;
        }
        parts
    }

    /// The raw bytes behind some tokens. One character can be split across
    /// two tokens, so this is safer than `decode` while text is streaming.
    pub fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        let mut out = vec![];
        for &id in ids {
            let token = self
                .decoder
                .get(id)
                .ok_or_else(|| bad(format!("token {id} is outside the vocabulary")))?;
            out.extend(token.chars().map(|c| self.bytes[&c]));
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Letter,
    Number,
    Space,
    Other,
}

fn kind(c: char) -> Kind {
    if c.is_whitespace() {
        Kind::Space
    } else if c.is_alphabetic() {
        Kind::Letter
    } else if c.is_numeric() {
        Kind::Number
    } else {
        Kind::Other
    }
}

/// Cuts text into words the way GPT-2 does before merging. This follows its
/// pattern `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
pub fn split_words(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let offset = |i: usize| chars.get(i).map_or(text.len(), |c| c.0);
    let mut words = vec![];
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        if chars[i].1 == '\'' {
            if let Some(len) = contraction(&chars[i + 1..]) {
                i += 1 + len;
                words.push(&text[offset(start)..offset(i)]);
                continue;
            }
        }
        let next = chars.get(i + 1).map(|c| kind(c.1));
        let k = match next {
            // A single space joins the word after it.
            Some(k) if chars[i].1 == ' ' && k != Kind::Space => {
                i += 1;
                k
            }
            _ => kind(chars[i].1),
        };
        let run_end = |mut j: usize| {
            while j < chars.len() && kind(chars[j].1) == k {
                j += 1;
            }
            j
        };
        let end = run_end(i);
        // A run of spaces before a word leaves its last one for that word.
        i = if k == Kind::Space && end < chars.len() && end - i > 1 {
            end - 1
        } else {
            end
        };
        words.push(&text[offset(start)..offset(i)]);
    }
    words
}

fn contraction(rest: &[(usize, char)]) -> Option<usize> {
    let two: String = rest.iter().take(2).map(|c| c.1).collect();
    if matches!(two.as_str(), "re" | "ve" | "ll") {
        return Some(2);
    }
    match rest.first().map(|c| c.1) {
        Some('s' | 't' | 'm' | 'd') => Some(1),
        _ => None,
    }
}
