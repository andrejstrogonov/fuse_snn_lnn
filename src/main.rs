mod api;
mod fuse;
mod metrics;
#[cfg(feature = "gpu")]
mod gpu;
mod lnn;
mod openai;
mod qdrant;
mod snn;

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use tracing::warn;

use crate::api::{AppState, router};
use crate::fuse::{FUSED_DIM, FuseSnnLnn};
use crate::openai::OpenAi;
use crate::qdrant::Qdrant;

struct Config {
    openai_api_key: Option<String>,
    chat_base_url: String,
    embed_base_url: String,
    embed_model: String,
    chat_model: String,
    embed_dim: usize,
    qdrant_url: String,
    qdrant_collection: String,
    port: u16,
    upstream_timeout_secs: u64,
}

impl Config {
    fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            openai_api_key: std::env::var("OPENAI_API_KEY").ok(),
            chat_base_url: std::env::var("CHAT_MODEL_URL")
                .or_else(|_| std::env::var("OPENAI_BASE_URL"))
                .unwrap_or_else(|_| "https://api.openai.com/v1".into()),
            embed_base_url: std::env::var("EMBEDDING_MODEL_URL")
                .or_else(|_| std::env::var("CHAT_MODEL_URL"))
                .or_else(|_| std::env::var("OPENAI_BASE_URL"))
                .unwrap_or_else(|_| "https://api.openai.com/v1".into()),
            embed_model: std::env::var("EMBEDDING_MODEL")
                .unwrap_or_else(|_| "text-embedding-3-small".into()),
            chat_model: std::env::var("CHAT_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()),
            embed_dim: std::env::var("EMBEDDING_DIM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1536),
            qdrant_url: std::env::var("QDRANT_URL").unwrap_or_else(|_| "http://localhost:6333".into()),
            qdrant_collection: std::env::var("QDRANT_COLLECTION")
                .unwrap_or_else(|_| "fuse_snn_lnn".into()),
            port: std::env::var("PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8080),
            upstream_timeout_secs: std::env::var("UPSTREAM_TIMEOUT_SECS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(300),
        })
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cfg = Config::from_env()?;
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(cfg.upstream_timeout_secs))
        .connect_timeout(Duration::from_secs(10))
        .build()
        .context("build http client")?;
    tracing::info!(timeout_secs = cfg.upstream_timeout_secs, "upstream timeout configured");
    let openai = OpenAi::new(
        http.clone(),
        cfg.chat_base_url.clone(),
        cfg.embed_base_url.clone(),
        cfg.openai_api_key.clone(),
        cfg.embed_model.clone(),
        cfg.chat_model.clone(),
    );
    let qdrant = Qdrant::new(http.clone(), cfg.qdrant_url.clone(), cfg.qdrant_collection.clone());

    let mut ready = false;
    for attempt in 0..10 {
        match qdrant.ensure_collection(FUSED_DIM).await {
            Ok(()) => {
                ready = true;
                break;
            }
            Err(e) => warn!(attempt, error = %e, "qdrant is not ready yet, retrying in 2 s"),
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    if !ready {
        bail!("qdrant unreachable at {}", cfg.qdrant_url);
    }

    let state = Arc::new(AppState {
        model: FuseSnnLnn::new(cfg.embed_dim),
        openai,
        qdrant,
        chat_model: cfg.chat_model.clone(),
        fused_tag: format!("fuse_snn_lnn-v{}", env!("CARGO_PKG_VERSION")),
    });

    let app = router(state);
    let addr = format!("0.0.0.0:{}", cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    tracing::info!("fuse_snn_lnn listening on http://{addr} (fused dim {FUSED_DIM})");
    axum::serve(listener, app).await?;
    Ok(())
}
