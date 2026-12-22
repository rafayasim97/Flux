use flux_lm::bpe::{byte_to_char, split_words};
use flux_lm::{gpt2, Bpe};
use serde_json::Value;
use std::path::Path;

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// The tiny model's scores must match the numpy version of GPT-2.
#[test]
fn matches_the_reference_gpt2() {
    let model = gpt2::load_model(data("tiny-gpt2/model.safetensors")).unwrap();
    let expected: Value =
        serde_json::from_str(&std::fs::read_to_string(data("tiny-gpt2/expected.json")).unwrap())
            .unwrap();
    let mut cache = model.cache();
    for (i, id) in expected["ids"].as_array().unwrap().iter().enumerate() {
        let scores = model
            .step(&mut cache, id.as_u64().unwrap() as usize)
            .unwrap();
        for (got, want) in scores.iter().zip(expected["scores"][i].as_array().unwrap()) {
            let want = want.as_f64().unwrap() as f32;
            assert!(
                (got - want).abs() < 1e-3 * (1.0 + want.abs()),
                "position {i}: {got} against {want}"
            );
        }
    }
}

#[test]
fn splits_words_like_gpt2() {
    let cases: Vec<(String, Vec<String>)> =
        serde_json::from_str(&std::fs::read_to_string(data("splits.json")).unwrap()).unwrap();
    for (text, words) in cases {
        assert_eq!(split_words(&text), words, "{text:?}");
    }
}

/// A made-up vocabulary: every byte, plus three merges.
#[test]
fn merges_in_the_order_learned() {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    tokens.extend(["he", "Ġt", "Ġthe"].map(String::from));
    let vocab: serde_json::Map<String, Value> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), Value::from(i)))
        .collect();
    let merges = "#version: 0.2\nh e\nĠ t\nĠt he\n";
    let bpe = Bpe::from_strs(&Value::Object(vocab).to_string(), merges).unwrap();
    // " the" merges fully; " hello" keeps its space (32) as a token of its own.
    assert_eq!(bpe.encode(" the hello"), [258, 32, 256, 108, 108, 111]);
    assert_eq!(
        bpe.decode(&bpe.encode("naïve 日本 🎉")).unwrap(),
        "naïve 日本 🎉"
    );
    assert!(bpe.decode(&[999]).is_err());
}

/// Runs only when FLUX_GPT2_DIR points at a folder holding GPT-2.
#[test]
fn real_gpt2_tokenizer() {
    let Some(dir) = std::env::var_os("FLUX_GPT2_DIR") else {
        return;
    };
    let bpe = Bpe::load(Path::new(&dir)).unwrap();
    assert_eq!(bpe.len(), 50257);
    assert_eq!(bpe.encode("Hello world"), [15496, 995]);
}
