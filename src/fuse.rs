//! Fused SNN + LNN encoder (`fuse_snn_lnn`).
//!
//! One rate-coded spike train (r_max = 32, 32-step window) drives both a
//! LIF spiking layer (v_th = 1.0) and a liquid layer (tau0 = 1.0), each with
//! 16 units. Outputs are concatenated and L2-normalized into a single
//! 32-dim fused representation.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::lnn::LiquidLayer;
use crate::snn::RateLif;

#[cfg(feature = "gpu")]
use std::sync::Mutex;

#[cfg(feature = "gpu")]
type GpuBackend = Mutex<crate::gpu::GpuModel>;
#[cfg(not(feature = "gpu"))]
type GpuBackend = ();

pub const SNN_HIDDEN: usize = 16;
pub const LNN_HIDDEN: usize = 16;
pub const FUSED_DIM: usize = SNN_HIDDEN + LNN_HIDDEN;
pub const R_MAX: u32 = 32;

pub struct FuseSnnLnn {
    snn: RateLif,
    lnn: LiquidLayer,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    gpu: Option<GpuBackend>,
}

impl FuseSnnLnn {
    pub fn new(input_dim: usize) -> Self {
        let snn = RateLif::new(input_dim, SNN_HIDDEN, 0x5EED_0001);
        let lnn = LiquidLayer::new(input_dim, LNN_HIDDEN, 0x5EED_0002);

        #[cfg(feature = "gpu")]
        let gpu = match std::panic::catch_unwind(|| crate::gpu::GpuModel::new(input_dim, &snn, &lnn))
        {
            Ok(Ok(g)) => {
                tracing::info!(input_dim, backend = "CUDA", "fuse_snn_lnn running on NVIDIA GPU");
                Some(Mutex::new(g))
            }
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "fuse_snn_lnn: NVIDIA GPU unavailable, running on CPU");
                None
            }
            Err(_) => {
                tracing::warn!("fuse_snn_lnn: CUDA init panicked (no NVIDIA driver?), running on CPU");
                None
            }
        };
        #[cfg(not(feature = "gpu"))]
        let gpu = {
            tracing::info!(backend = "CPU", "fuse_snn_lnn: built without `gpu` feature, running on CPU");
            None
        };

        Self { snn, lnn, gpu }
    }

    /// `x01` is the input vector scaled to [0, 1] (e.g. an OpenAI embedding
    /// after min-max normalization). Returns the 32-dim fused vector with
    /// unit L2 norm. All math runs on the NVIDIA GPU when available.
    pub fn encode(&self, x01: &[f32]) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.lock().expect("gpu mutex poisoned").encode(x01) {
                Ok(v) => return v,
                Err(e) => tracing::warn!(error = %e, "GPU encode failed, using CPU fallback"),
            }
        }

        let spikes = self.rate_code(x01);
        let snn_rates = self.snn.forward(&spikes);
        let lnn_state = self.lnn.forward(&spikes);
        let mut fused = snn_rates;
        fused.extend(lnn_state);
        l2_normalize(&mut fused);
        fused
    }

    /// Frequency coding: input value in [0, 1] -> Bernoulli spikes with
    /// rate r = x * r_max over a 32-step window.
    fn rate_code(&self, x01: &[f32]) -> Vec<Vec<f32>> {
        let mut rng = StdRng::seed_from_u64(0x5EED_C0DE);
        (0..R_MAX as usize)
            .map(|_| x01.iter().map(|&x| if rng.random::<f32>() < x { 1.0 } else { 0.0 }).collect())
            .collect()
    }
}

fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 {
        for x in v {
            *x /= n;
        }
    }
}

/// Min-max normalization of a raw vector into [0, 1].
pub fn min_max_01(x: &[f32]) -> Vec<f32> {
    let min = x.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max - min < 1e-12 {
        return vec![0.5; x.len()];
    }
    x.iter().map(|&v| (v - min) / (max - min)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_vector_is_32dim_and_normalized() {
        let model = FuseSnnLnn::new(8);
        let v = model.encode(&[0.1, 0.5, 0.9, 0.0, 1.0, 0.3, 0.7, 0.2]);
        assert_eq!(v.len(), FUSED_DIM);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn similar_inputs_give_close_vectors() {
        let model = FuseSnnLnn::new(16);
        let a = model.encode(&min_max_01(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]));
        let b = model.encode(&min_max_01(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6]));
        let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!(dot > 0.9, "cosine similarity too low: {dot}");
    }

    #[test]
    fn constant_vector_maps_to_half() {
        let v = min_max_01(&[0.42; 5]);
        assert!(v.iter().all(|&x| (x - 0.5).abs() < 1e-6));
    }
}
