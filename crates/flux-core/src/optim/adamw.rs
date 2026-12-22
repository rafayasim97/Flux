use crate::{FluxError, Result, Tensor};

/// AdamW: Adam with decoupled weight decay (Loshchilov and Hutter, 2017).
///
/// Decay shrinks the weights directly and never enters the running averages.
/// It only applies to matrices, so gains and biases are left alone.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step: i32,
    /// Running averages of the gradient and its square, one pair per parameter.
    state: Vec<(Vec<f32>, Vec<f32>)>,
}

impl AdamW {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 0,
            state: vec![],
        }
    }

    /// Updates `params` in place. Pass them in the same order every time,
    /// because the running averages are matched by position.
    pub fn step(&mut self, params: &mut [Tensor], grads: &[Vec<f32>]) -> Result<()> {
        if self.state.is_empty() {
            self.state = params
                .iter()
                .map(|p| (vec![0.0; p.shape.numel()], vec![0.0; p.shape.numel()]))
                .collect();
        }
        let fits = params.len() == grads.len()
            && params.len() == self.state.len()
            && params
                .iter()
                .zip(grads)
                .zip(&self.state)
                .all(|((p, g), s)| p.shape.numel() == g.len() && g.len() == s.0.len());
        if !fits {
            return Err(FluxError::Shape(
                "AdamW: parameters and gradients do not match".into(),
            ));
        }

        self.step += 1;
        let fix1 = 1.0 - self.beta1.powi(self.step);
        let fix2 = 1.0 - self.beta2.powi(self.step);
        for ((p, g), (m, v)) in params.iter_mut().zip(grads).zip(&mut self.state) {
            let mut w = p.to_vec_f32()?;
            let keep = if p.shape.rank() >= 2 {
                1.0 - self.lr * self.weight_decay
            } else {
                1.0
            };
            for i in 0..w.len() {
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g[i];
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g[i] * g[i];
                w[i] = w[i] * keep - self.lr * (m[i] / fix1) / ((v[i] / fix2).sqrt() + self.eps);
            }
            p.write_f32(&w)?;
        }
        Ok(())
    }
}

/// Shrinks all gradients together if their combined length is above `max`.
/// Returns the length before shrinking.
pub fn clip_grad_norm(grads: &mut [Vec<f32>], max: f32) -> f32 {
    let norm = grads.iter().flatten().map(|g| g * g).sum::<f32>().sqrt();
    if norm > max {
        let s = max / norm;
        grads.iter_mut().flatten().for_each(|g| *g *= s);
    }
    norm
}
