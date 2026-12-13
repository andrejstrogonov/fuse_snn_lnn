//! Liquid neural network layer (continuous-time RNN, LTC-style).
//! Params: tau0 = 1.0, hidden = 16.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const TAU0: f32 = 1.0;

pub struct LiquidLayer {
    w_rec: Vec<Vec<f32>>,
    w_in: Vec<Vec<f32>>,
    bias: Vec<f32>,
    tau: Vec<f32>,
    pub hidden: usize,
}

impl LiquidLayer {
    pub fn new(input_dim: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let scale = 1.0 / (hidden as f32).sqrt();
        let w_rec = (0..hidden)
            .map(|_| (0..hidden).map(|_| rng.random_range(-1.0..1.0) * scale).collect())
            .collect();
        let w_in = (0..hidden)
            .map(|_| (0..input_dim).map(|_| rng.random_range(-1.0..1.0) * scale).collect())
            .collect();
        let bias = (0..hidden).map(|_| rng.random_range(-0.1..0.1)).collect();
        let tau = (0..hidden).map(|_| TAU0 * rng.random_range(0.5..1.5)).collect();
        Self { w_rec, w_in, bias, tau, hidden }
    }

    #[allow(dead_code)]
    pub fn w_rec(&self) -> &[Vec<f32>] {
        &self.w_rec
    }

    #[allow(dead_code)]
    pub fn w_in(&self) -> &[Vec<f32>] {
        &self.w_in
    }

    #[allow(dead_code)]
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    #[allow(dead_code)]
    pub fn tau(&self) -> &[f32] {
        &self.tau
    }

    /// Euler-integrate `tau_i * dh_i/dt = -h_i + tanh(W_r h + W_x x + b)`
    /// driven by per-step inputs `drive[t]`. Returns the time-averaged
    /// hidden state (16 values).
    pub fn forward(&self, drive: &[Vec<f32>]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.hidden];
        let mut mean = vec![0.0f32; self.hidden];
        let dt = 1.0f32;
        for step_input in drive {
            for i in 0..self.hidden {
                let mut acc = self.bias[i];
                for (j, &hi) in h.iter().enumerate() {
                    acc += self.w_rec[i][j] * hi;
                }
                for (j, &xi) in step_input.iter().enumerate() {
                    acc += self.w_in[i][j] * xi;
                }
                h[i] += dt / self.tau[i] * (-h[i] + acc.tanh());
            }
            for i in 0..self.hidden {
                mean[i] += h[i];
            }
        }
        let n = drive.len().max(1) as f32;
        mean.iter().map(|m| m / n).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_shape() {
        let lnn = LiquidLayer::new(8, 16, 2);
        let drive = vec![vec![1.0f32; 8]; 32];
        let state = lnn.forward(&drive);
        assert_eq!(state.len(), 16);
        assert!(state.iter().all(|v| v.is_finite()));
    }
}
