//! LIF spiking layer with rate (frequency) coding.
//! Params: v_th = 1.0, r_max = 32 spikes/window, hidden = 16.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const V_TH: f32 = 1.0;
pub const R_MAX: u32 = 32;
const TAU_M_STEPS: f32 = 20.0;

pub struct RateLif {
    w_in: Vec<Vec<f32>>,
    pub hidden: usize,
    steps: usize,
    decay: f32,
}

impl RateLif {
    pub fn new(input_dim: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let w_in = (0..hidden)
            .map(|_| (0..input_dim).map(|_| rng.random_range(-0.5..0.5)).collect())
            .collect();
        Self {
            w_in,
            hidden,
            steps: R_MAX as usize,
            decay: (-1.0f32 / TAU_M_STEPS).exp(),
        }
    }

    #[allow(dead_code)]
    pub fn w_in(&self) -> &[Vec<f32>] {
        &self.w_in
    }

    /// Run the LIF layer over a spike train `spikes[t][j]` (spike of input
    /// channel `j` at step `t`). Returns firing rates normalized to [0, 1]
    /// (spike count / r_max).
    pub fn forward(&self, spikes: &[Vec<f32>]) -> Vec<f32> {
        let input_dim = self.w_in.first().map(Vec::len).unwrap_or(0);
        let mut v = vec![0.0f32; self.hidden];
        let mut counts = vec![0u32; self.hidden];
        for step in spikes.iter().take(self.steps) {
            for (i, vi) in v.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                let row = &self.w_in[i];
                for j in 0..input_dim {
                    acc += row[j] * step[j];
                }
                *vi = self.decay * *vi + acc;
                if *vi >= V_TH {
                    counts[i] += 1;
                    *vi = 0.0;
                }
            }
        }
        counts.iter().map(|&c| c as f32 / R_MAX as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_shape_and_range() {
        let lif = RateLif::new(8, 16, 1);
        let spikes = vec![vec![1.0f32; 8]; 32];
        let rates = lif.forward(&spikes);
        assert_eq!(rates.len(), 16);
        assert!(rates.iter().all(|r| (0.0..=1.0).contains(r)));
    }
}
