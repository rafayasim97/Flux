use flux_core::io::safetensors;
use flux_core::ops::matmul::multiply;
use flux_core::optim::adamw::{clip_grad_norm, AdamW};
use flux_core::{device, Shape, Tensor};
use std::collections::BTreeMap;

fn tensor(dims: &[usize], v: &[f32]) -> Tensor {
    Tensor::from_f32(Shape::new(dims), device::default_device(), v).unwrap()
}

#[test]
fn multiply_known_answer() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    assert_eq!(multiply(&a, &b, 2, 3, 2), [58.0, 64.0, 139.0, 154.0]);
}

/// The fast version must agree with the textbook one at awkward sizes, too.
#[test]
fn multiply_matches_the_textbook() {
    for (m, k, n) in [(1, 1, 1), (3, 7, 5), (37, 41, 43), (65, 300, 130)] {
        let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 - 6.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32 - 3.0).collect();
        let fast = multiply(&a, &b, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let slow: f32 = (0..k).map(|x| a[i * k + x] * b[x * n + j]).sum();
                assert_eq!(fast[i * n + j], slow, "{m}x{k}x{n} at {i},{j}");
            }
        }
    }
}

#[test]
fn adamw_decay_is_decoupled() {
    // With no gradient, a matrix only shrinks by lr * decay, and a bias stays put.
    let mut params = [tensor(&[1, 1], &[2.0]), tensor(&[1], &[2.0])];
    let mut opt = AdamW::new(0.1);
    opt.weight_decay = 0.5;
    opt.step(&mut params, &[vec![0.0], vec![0.0]]).unwrap();
    assert!((params[0].to_vec_f32().unwrap()[0] - 1.9).abs() < 1e-6);
    assert_eq!(params[1].to_vec_f32().unwrap()[0], 2.0);

    // The first step moves by lr, whatever the size of the gradient.
    let mut params = [tensor(&[1], &[2.0])];
    AdamW::new(0.1).step(&mut params, &[vec![37.0]]).unwrap();
    assert!((params[0].to_vec_f32().unwrap()[0] - 1.9).abs() < 1e-6);
}

#[test]
fn clipping_keeps_direction() {
    let mut g = vec![vec![3.0], vec![4.0]];
    assert_eq!(clip_grad_norm(&mut g, 1.0), 5.0);
    assert!((g[0][0] - 0.6).abs() < 1e-6 && (g[1][0] - 0.8).abs() < 1e-6);
}

#[test]
fn safetensors_round_trip_and_bad_files() {
    let path = std::env::temp_dir().join(format!("flux-test-{}.safetensors", std::process::id()));
    let saved = [("w".to_string(), tensor(&[2, 2], &[1.0, -2.5, 3.0, 0.1]))];
    let meta = BTreeMap::from([("note".to_string(), "hi \"there\"".to_string())]);
    safetensors::save_file(&path, &saved, &meta).unwrap();
    let back = safetensors::load_file(&path).unwrap();
    assert_eq!(back.metadata, meta);
    assert_eq!(back.tensors["w"].0.dims, [2, 2]);
    assert_eq!(back.tensors["w"].1, [1.0, -2.5, 3.0, 0.1]);

    // Damaged files must give an error, not a crash.
    let good = std::fs::read(&path).unwrap();
    for bad in [&good[..4], &good[..good.len() - 1], &[0xff; 32][..]] {
        std::fs::write(&path, bad).unwrap();
        assert!(safetensors::load_file(&path).is_err());
    }
    std::fs::remove_file(&path).unwrap();
}
