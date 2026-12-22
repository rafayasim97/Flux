//! A small GPT that learns to write one character at a time.

mod data;
mod gpt;

pub use data::{Dataset, Vocab};
pub use gpt::{Config, Gpt};
