use flux_core::autograd::tape::Tape;
use flux_core::optim::adamw::AdamW;
use flux_lm::{Config, Dataset, Gpt, Vocab};
use rand::{rngs::StdRng, SeedableRng};

const TINY: Config = Config {
    context: 8,
    width: 16,
    layers: 2,
    heads: 2,
};

fn tiny(text: &str) -> Gpt {
    Gpt::new(TINY, Vocab::from_text(text), &mut StdRng::seed_from_u64(1)).unwrap()
}

/// Nudges all the weights along the gradient at once. The loss must change by
/// exactly as much as the gradient predicts.
#[test]
fn whole_model_gradient_is_right() {
    let mut gpt = tiny("abcdefgh");
    let x = [0, 1, 2, 3, 4, 5, 6, 7, 3, 3, 1, 0, 7, 2, 5, 4];
    let y = [1, 2, 3, 4, 5, 6, 7, 0, 3, 1, 0, 7, 2, 5, 4, 6];
    let (_, grads) = gpt.loss_and_grads(&x, &y).unwrap();
    let length = grads.iter().flatten().map(|g| g * g).sum::<f32>().sqrt();
    let start: Vec<Vec<f32>> = gpt.params.iter().map(|p| p.to_vec_f32().unwrap()).collect();
    let mut at = |step: f32| {
        for ((p, s), g) in gpt.params.iter_mut().zip(&start).zip(&grads) {
            let moved: Vec<f32> = s
                .iter()
                .zip(g)
                .map(|(s, g)| s + step * g / length)
                .collect();
            p.write_f32(&moved).unwrap();
        }
        gpt.loss(&x, &y).unwrap()
    };
    let numeric = (at(0.01) - at(-0.01)) / 0.02;
    assert!(
        (numeric - length).abs() < 0.01 * length,
        "gradient says {length}, measured {numeric}"
    );
}

#[test]
fn cannot_see_the_future() {
    let gpt = tiny("abcdefgh");
    let scores = |ids: &[usize]| {
        let mut tape = Tape::new();
        let params: Vec<_> = gpt.params.iter().map(|p| tape.constant(p)).collect();
        let out = gpt.forward(&mut tape, &params, ids, ids.len()).unwrap();
        tape.values(out).unwrap()
    };
    let a = scores(&[0, 1, 2, 3, 4, 5]);
    let b = scores(&[0, 1, 2, 3, 7, 7]);
    assert_eq!(a[..4 * 8], b[..4 * 8]);
    assert_ne!(a[4 * 8..], b[4 * 8..]);
}

#[test]
fn learns_a_pattern_then_survives_saving() {
    let text = "hello flux! ".repeat(40);
    let data = Dataset::new(&text, TINY.context).unwrap();
    let mut rng = StdRng::seed_from_u64(2);
    let mut gpt = Gpt::new(TINY, data.vocab.clone(), &mut rng).unwrap();
    let mut opt = AdamW::new(0.01);
    for _ in 0..150 {
        let (x, y) = data.batch(8, false, &mut rng);
        let (_, grads) = gpt.loss_and_grads(&x, &y).unwrap();
        opt.step(&mut gpt.params, &grads).unwrap();
    }
    let say = |g: &Gpt| {
        let mut rng = StdRng::seed_from_u64(3);
        g.generate("hello ", 18, 0.0, &mut rng, |_| {}).unwrap()
    };
    assert_eq!(say(&gpt), "flux! hello flux! ");

    let path = std::env::temp_dir().join(format!("flux-gpt-{}.safetensors", std::process::id()));
    gpt.save(&path).unwrap();
    let back = Gpt::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(back.config, gpt.config);
    assert_eq!(say(&back), "flux! hello flux! ");
}

#[test]
fn clear_errors_for_bad_input() {
    let gpt = tiny("abc");
    let mut rng = StdRng::seed_from_u64(1);
    assert!(gpt.generate("z", 1, 1.0, &mut rng, |_| {}).is_err());
    assert!(gpt.generate("", 1, 1.0, &mut rng, |_| {}).is_err());
    assert!(Dataset::new("too short", 8).is_err());
    let odd = Config { heads: 3, ..TINY };
    assert!(Gpt::new(odd, Vocab::from_text("abc"), &mut rng).is_err());
}
