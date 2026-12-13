# syntax=docker/dockerfile:1

# ---- Build stage -----------------------------------------------------------
# ubuntu 22.04 base to match the runtime image's glibc; CUDA devel provides
# the full toolchain. cudarc uses dynamic-loading, so cargo needs no CUDA
# toolkit itself, but building on this image keeps everything consistent.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /src
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release --features gpu

# ---- Runtime stage ---------------------------------------------------------
# Contains libnvrtc.so.12; libcuda.so.1 is injected from the host driver by
# nvidia-container-toolkit (run with `--gpus all`).
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN ln -sf /usr/local/cuda/lib64/libnvrtc.so.12 /usr/local/cuda/lib64/libnvrtc.so
COPY --from=build /src/target/release/fuse_snn_lnn /usr/local/bin/fuse_snn_lnn

ENV PORT=8080 \
    OPENAI_BASE_URL=https://api.openai.com/v1 \
    EMBEDDING_MODEL=text-embedding-3-small \
    CHAT_MODEL=gpt-4o-mini \
    EMBEDDING_DIM=1536 \
    QDRANT_URL=http://qdrant:6333 \
    QDRANT_COLLECTION=fuse_snn_lnn \
    RUST_LOG=info

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/fuse_snn_lnn"]
