//! CUDA backend (NVIDIA GPU): all neural math of `fuse_snn_lnn` runs as
//! CUDA kernels. Kernels are compiled at runtime via NVRTC; cudarc loads
//! libcuda/libnvrtc dynamically, so no CUDA toolkit is needed at build time.
//!
//! Pipeline per encode(): rate_code -> lif_forward -> liquid_forward ->
//! fuse_normalize, all on the GPU. Only the fused 32-dim vector returns
//! to the host.

use anyhow::{Context, Result};
use std::mem::size_of;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

use crate::fuse::{FUSED_DIM, LNN_HIDDEN, R_MAX, SNN_HIDDEN};
use crate::lnn::LiquidLayer;
use crate::snn::{RateLif, V_TH};

const SEED_RATE_CODE: u32 = 0x5EED_C0DE;
// Membrane leak factor, e^(-1/20) (`.exp()` is not const-callable).
const DECAY: f32 = 0.951_229_4;
const DT: f32 = 1.0;

const CUDA_SRC: &str = r#"
extern "C" __global__ void rate_code(const float* x, int input_dim, int steps,
                                     unsigned int seed, float* spikes) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= input_dim) return;
    unsigned int s = seed ^ ((unsigned int)j * 2654435761u) ^ 0x9E3779B9u;
    if (s == 0u) s = 1u;
    for (int t = 0; t < steps; t++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float r = (float)s * (1.0f / 4294967296.0f);
        spikes[t * input_dim + j] = (r < x[j]) ? 1.0f : 0.0f;
    }
}

extern "C" __global__ void lif_forward(const float* w_in, const float* spikes,
                                       int input_dim, int steps, float decay,
                                       float v_th, int hidden, int offset, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float v = 0.0f;
    int count = 0;
    for (int t = 0; t < steps; t++) {
        const float* sp = spikes + t * input_dim;
        const float* wrow = w_in + i * input_dim;
        float acc = 0.0f;
        for (int j = 0; j < input_dim; j++) acc += wrow[j] * sp[j];
        v = decay * v + acc;
        if (v >= v_th) { count++; v = 0.0f; }
    }
    out[offset + i] = (float)count / (float)steps;
}

extern "C" __global__ void liquid_forward(const float* w_rec, const float* w_in,
                                          const float* bias, const float* tau,
                                          const float* spikes, int input_dim, int steps,
                                          float dt, int hidden, int offset, float* out) {
    int i = threadIdx.x;
    if (i >= hidden) return;
    extern __shared__ float h[];
    float* target = h + hidden;
    h[i] = 0.0f;
    __syncthreads();
    float local_mean = 0.0f;
    for (int t = 0; t < steps; t++) {
        const float* sp = spikes + t * input_dim;
        float acc = bias[i];
        for (int j = 0; j < hidden; j++) acc += w_rec[i * hidden + j] * h[j];
        for (int j = 0; j < input_dim; j++) acc += w_in[i * input_dim + j] * sp[j];
        target[i] = tanhf(acc);
        __syncthreads();
        h[i] += dt / tau[i] * (-h[i] + target[i]);
        __syncthreads();
        local_mean += h[i];
    }
    out[offset + i] = local_mean / (float)steps;
}

extern "C" __global__ void fuse_normalize(float* v, int n) {
    __shared__ float sq[32];
    int i = threadIdx.x;
    if (i >= n) return;
    sq[i] = v[i] * v[i];
    __syncthreads();
    if (i == 0) {
        float s = 0.0f;
        for (int k = 0; k < n; k++) s += sq[k];
        sq[1] = rsqrtf(fmaxf(s, 1e-12f));
    }
    __syncthreads();
    v[i] *= sq[1];
}
"#;

/// cudarc error types implement only `Debug`; map into anyhow via `{:?}`.
fn ah<T, E: std::fmt::Debug>(r: Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e:?}"))
}

pub struct GpuModel {
    _module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    input_dim: usize,
    f_rate_code: CudaFunction,
    f_lif: CudaFunction,
    f_liquid: CudaFunction,
    f_normalize: CudaFunction,
    w_snn: CudaSlice<f32>,
    w_rec: CudaSlice<f32>,
    w_lnn: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    tau: CudaSlice<f32>,
}

impl GpuModel {
    pub fn new(input_dim: usize, snn: &RateLif, lnn: &LiquidLayer) -> Result<Self> {
        let ptx = ah(compile_ptx(CUDA_SRC)).context("nvrtc: CUDA kernel compilation failed")?;
        let ctx = ah(CudaContext::new(0)).context("cuda: no NVIDIA GPU/driver available")?;
        let module = ah(ctx.load_module(ptx)).context("cuda: PTX module load failed")?;
        let stream = ctx.default_stream();

        let w_snn = ah(stream.clone_htod(&flatten(snn.w_in())))?;
        let w_rec = ah(stream.clone_htod(&flatten(lnn.w_rec())))?;
        let w_lnn = ah(stream.clone_htod(&flatten(lnn.w_in())))?;
        let bias = ah(stream.clone_htod(lnn.bias()))?;
        let tau = ah(stream.clone_htod(lnn.tau()))?;

        Ok(Self {
            f_rate_code: ah(module.load_function("rate_code"))?,
            f_lif: ah(module.load_function("lif_forward"))?,
            f_liquid: ah(module.load_function("liquid_forward"))?,
            f_normalize: ah(module.load_function("fuse_normalize"))?,
            _module: module,
            stream,
            input_dim,
            w_snn,
            w_rec,
            w_lnn,
            bias,
            tau,
        })
    }

    /// Runs the full fused SNN+LNN pipeline on the GPU and returns the
    /// 32-dim L2-normalized vector.
    pub fn encode(&self, x01: &[f32]) -> Result<Vec<f32>> {
        let input_dim = self.input_dim;
        let steps = R_MAX as usize;

        let x = ah(self.stream.clone_htod(x01))?;
        let mut spikes = ah(self.stream.alloc_zeros::<f32>(steps * input_dim))?;
        let mut fused = ah(self.stream.alloc_zeros::<f32>(FUSED_DIM))?;

        unsafe {
            ah(self
                .stream
                .launch_builder(&self.f_rate_code)
                .arg(&x)
                .arg(&(input_dim as i32))
                .arg(&(steps as i32))
                .arg(&SEED_RATE_CODE)
                .arg(&mut spikes)
                .launch(LaunchConfig::for_num_elems(input_dim as u32)))?;

            ah(self
                .stream
                .launch_builder(&self.f_lif)
                .arg(&self.w_snn)
                .arg(&spikes)
                .arg(&(input_dim as i32))
                .arg(&(steps as i32))
                .arg(&DECAY)
                .arg(&V_TH)
                .arg(&(SNN_HIDDEN as i32))
                .arg(&0i32)
                .arg(&mut fused)
                .launch(LaunchConfig::for_num_elems(SNN_HIDDEN as u32)))?;

            ah(self
                .stream
                .launch_builder(&self.f_liquid)
                .arg(&self.w_rec)
                .arg(&self.w_lnn)
                .arg(&self.bias)
                .arg(&self.tau)
                .arg(&spikes)
                .arg(&(input_dim as i32))
                .arg(&(steps as i32))
                .arg(&DT)
                .arg(&(LNN_HIDDEN as i32))
                .arg(&(SNN_HIDDEN as i32))
                .arg(&mut fused)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (LNN_HIDDEN as u32, 1, 1),
                    shared_mem_bytes: (2 * LNN_HIDDEN * size_of::<f32>()) as u32,
                }))?;

            ah(self
                .stream
                .launch_builder(&self.f_normalize)
                .arg(&mut fused)
                .arg(&(FUSED_DIM as i32))
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (FUSED_DIM as u32, 1, 1),
                    shared_mem_bytes: 0,
                }))?;
        }

        ah(self.stream.clone_dtoh(&fused))
    }
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuse::min_max_01;

    #[test]
    fn gpu_encode_matches_contract() {
        let snn = RateLif::new(8, SNN_HIDDEN, 0x5EED_0001);
        let lnn = LiquidLayer::new(8, LNN_HIDDEN, 0x5EED_0002);
        let gpu = match std::panic::catch_unwind(|| GpuModel::new(8, &snn, &lnn)) {
            Ok(Ok(g)) => g,
            Ok(Err(e)) => {
                eprintln!("skipping: GPU unavailable: {e:?}");
                return;
            }
            Err(_) => {
                eprintln!("skipping: CUDA init panicked (no NVIDIA driver/NVRTC)");
                return;
            }
        };
        let v = gpu
            .encode(&min_max_01(&[0.1, 0.5, 0.9, 0.0, 1.0, 0.3, 0.7, 0.2]))
            .unwrap();
        assert_eq!(v.len(), FUSED_DIM);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3);
        assert!(v.iter().all(|x| x.is_finite()));
    }
}
