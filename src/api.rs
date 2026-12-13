//! OpenAI-compatible HTTP API for Kilo Code integration.

use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::fuse::{FUSED_DIM, FuseSnnLnn, min_max_01};
use crate::openai::OpenAi;
use crate::qdrant::Qdrant;

const MEMORY_TOP_K: usize = 5;

pub struct AppState {
    pub model: FuseSnnLnn,
    pub openai: OpenAi,
    pub qdrant: Qdrant,
    pub chat_model: String,
    pub fused_tag: String,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/memory/search", post(memory_search))
        .with_state(state)
}

async fn healthz() -> Json<Value> {
    Json(json!({ "status": "ok", "model": "fuse_snn_lnn", "fused_dim": FUSED_DIM }))
}

async fn models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            { "id": state.openai.chat_model(), "object": "model", "created": 0, "owned_by": "fuse-snn-lnn" },
            { "id": state.openai.embed_model(), "object": "model", "created": 0, "owned_by": "fuse-snn-lnn" }
        ]
    }))
}

/// OpenAI-compatible embeddings endpoint: the returned embedding is the
/// 32-dim fused SNN+LNN representation. Every embedding is stored in Qdrant.
async fn embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let texts = extract_texts(&req)?;
    let key = client_bearer(&headers);
    let raw = state.openai.embeddings(&texts, key).await?;

    let mut data = Vec::with_capacity(raw.len());
    for (i, (text, emb)) in texts.iter().zip(raw.iter()).enumerate() {
        let fused = state.model.encode(&min_max_01(emb));
        if let Err(e) = state
            .qdrant
            .upsert(&fused, json!({ "text": text, "source": "embeddings" }))
            .await
        {
            tracing::warn!(error = %e, "qdrant upsert failed");
        }
        data.push(json!({ "object": "embedding", "index": i, "embedding": fused }));
    }

    Ok(Json(json!({
        "object": "list",
        "model": state.fused_tag,
        "data": data,
        "usage": { "prompt_tokens": 0, "total_tokens": 0 }
    })))
}

/// OpenAI-compatible chat completions with RAG: the last user message is
/// encoded by fuse_snn_lnn, nearest memories are pulled from Qdrant and
/// injected as a system message before proxying to the OpenAI API.
async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut req): Json<Value>,
) -> Result<Response, ApiError> {
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let key = client_bearer(&headers);

    if let Some(query) = last_user_text(&req).filter(|q| !q.trim().is_empty()) {
        match retrieve_context(&state, key, &query).await {
            Ok(context) if !context.is_empty() => {
                if let Some(messages) = req.get("messages").and_then(Value::as_array).cloned() {
                    let mut messages = messages;
                    messages.insert(
                        0,
                        json!({ "role": "system", "content": format!("Relevant memory retrieved with fuse_snn_lnn:\n{context}") }),
                    );
                    if let Some(obj) = req.as_object_mut() {
                        obj.insert("messages".into(), Value::Array(messages));
                    }
                }
            }
            Err(e) => tracing::warn!(error = %e, "memory retrieval failed, continuing without context"),
            _ => {}
        }
    }

    let model_missing = req.get("model").and_then(Value::as_str).map(str::is_empty).unwrap_or(true);
    if model_missing && let Some(obj) = req.as_object_mut() {
        obj.insert("model".into(), json!(state.chat_model));
    }

    let upstream = state.openai.chat(req, stream, key).await?;
    let status = upstream.status();
    if stream {
        let mut resp = Response::new(Body::from_stream(upstream.bytes_stream()));
        *resp.status_mut() = status;
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        Ok(resp)
    } else {
        let body = upstream.text().await?;
        let mut resp = (status, body).into_response();
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        Ok(resp)
    }
}

/// Direct search over the fused-vector memory in Qdrant.
async fn memory_search(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SearchReq>,
) -> Result<Json<Value>, ApiError> {
    let key = client_bearer(&headers);
    let emb = state.openai.embeddings(std::slice::from_ref(&req.query), key).await?;
    let first = emb.first().ok_or_else(|| anyhow::anyhow!("empty embeddings response"))?;
    let fused = state.model.encode(&min_max_01(first));
    let hits = state.qdrant.search(&fused, req.top_k).await?;
    let results: Vec<Value> = hits
        .into_iter()
        .map(|(score, payload)| json!({ "score": score, "payload": payload }))
        .collect();
    Ok(Json(json!({ "query": req.query, "results": results })))
}

#[derive(Deserialize)]
struct SearchReq {
    query: String,
    #[serde(default = "default_top_k")]
    top_k: usize,
}

fn default_top_k() -> usize {
    5
}

async fn retrieve_context(state: &AppState, key: Option<&str>, query: &str) -> anyhow::Result<String> {
    let emb = state.openai.embeddings(std::slice::from_ref(&query.to_string()), key).await?;
    let first = emb.first().ok_or_else(|| anyhow::anyhow!("empty embeddings response"))?;
    let fused = state.model.encode(&min_max_01(first));
    let hits = state.qdrant.search(&fused, MEMORY_TOP_K).await?;
    let lines: Vec<String> = hits
        .iter()
        .enumerate()
        .filter_map(|(i, (_, p))| p["text"].as_str().map(|t| format!("{}. {t}", i + 1)))
        .collect();
    Ok(lines.join("\n"))
}

fn extract_texts(req: &Value) -> Result<Vec<String>, ApiError> {
    let texts = match req.get("input") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    if texts.is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "`input` must be a string or an array of strings",
        ));
    }
    Ok(texts)
}

fn last_user_text(req: &Value) -> Option<String> {
    let messages = req.get("messages")?.as_array()?;
    messages
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|m| message_text(m.get("content").unwrap_or(&Value::Null)))
}

fn message_text(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => Some(
            parts
                .iter()
                .filter_map(|p| {
                    if p["type"] == "text" {
                        p["text"].as_str().map(str::to_string)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => None,
    }
}

fn client_bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({ "error": { "message": self.message, "type": "fuse_snn_lnn_error" } })),
        )
            .into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    }
}

impl From<reqwest::Error> for ApiError {
    fn from(e: reqwest::Error) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, e.to_string())
    }
}
