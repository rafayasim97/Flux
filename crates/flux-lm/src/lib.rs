//! Language models on top of the Flux engine: a small GPT that learns to write
//! one character at a time, and a loader for OpenAI's GPT-2.

pub mod bpe;
mod data;
mod gpt;
pub mod gpt2;
pub mod infer;

pub use bpe::Bpe;
pub use data::{Dataset, Vocab};
pub use gpt::{Config, Gpt};
pub use gpt2::Gpt2;
pub use infer::Sampling;
