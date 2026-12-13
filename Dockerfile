# syntax=docker/dockerfile:1

FROM rust:1-slim AS build
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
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
