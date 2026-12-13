//! OpenAI-compatible HTTP API for Kilo Code integration.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::middleware;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::fuse::{FUSED_DIM, FuseSnnLnn, min_max_01};
use crate::metrics;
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
        .route("/metrics", get(metrics::expose))
        .layer(middleware::from_fn(metrics::track))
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
    let store = req.get("store").and_then(Value::as_bool).unwrap_or(true);
    let key = client_bearer(&headers);
    metrics::global().upstream_requests.fetch_add(1, Ordering::Relaxed);
    let raw = match state.openai.embeddings(&texts, key).await {
        Ok(raw) => raw,
        Err(first) => {
            tracing::warn!(error = %first, "embeddings upstream failed, retrying once");
            metrics::global().upstream_retries.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(1000)).await;
            match state.openai.embeddings(&texts, key).await {
                Ok(raw) => {
                    metrics::global().upstream_recovered.fetch_add(1, Ordering::Relaxed);
                    raw
                }
                Err(e) => {
                    metrics::note_upstream_failure("embeddings", StatusCode::BAD_GATEWAY, &e.to_string());
                    return Err(e.into());
                }
            }
        }
    };
    metrics::global().texts_embedded.fetch_add(raw.len() as u64, Ordering::Relaxed);

    let mut data = Vec::with_capacity(raw.len());
    for (i, (text, emb)) in texts.iter().zip(raw.iter()).enumerate() {
        let fused = state.model.encode(&min_max_01(emb));
        if !store {
            metrics::global().embeddings_queries.fetch_add(1, Ordering::Relaxed);
        } else if metrics::global().remember_memory(text) {
            metrics::global().memory_upserts_skipped.fetch_add(1, Ordering::Relaxed);
        } else if let Err(e) = state
            .qdrant
            .upsert(&fused, json!({ "text": text, "source": "embeddings" }))
            .await
        {
            metrics::global().qdrant_errors.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, "qdrant upsert failed");
        } else {
            metrics::global().memory_upserts.fetch_add(1, Ordering::Relaxed);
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

    if !req.is_object() || req.get("messages").and_then(Value::as_array).is_none() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "chat request must be a JSON object with a `messages` array",
        ));
    }

    let repaired = sanitize_messages(&mut req);
    if repaired > 0 {
        metrics::global().messages_repaired.fetch_add(repaired, Ordering::Relaxed);
        tracing::warn!(repaired, "chat request messages sanitized: missing content filled with empty string");
    }

    if let Some(query) = last_user_text(&req).filter(|q| !q.trim().is_empty()) {
        match retrieve_context(&state, key, &query).await {
            Ok(context) if !context.is_empty() => {
                metrics::global().rag_context_injected.fetch_add(1, Ordering::Relaxed);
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

    const MAX_ATTEMPTS: u32 = 3;
    let mut injected = has_rag_context(&req);
    let mut attempt: u32 = 0;
    let upstream = loop {
        attempt += 1;
        if attempt > 1 {
            metrics::global().upstream_retries.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(1500 * u64::from(attempt))).await;
        }
        metrics::global().upstream_requests.fetch_add(1, Ordering::Relaxed);
        let (status, body) = match state.openai.chat(req.clone(), stream, key).await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    if attempt > 1 {
                        metrics::global().upstream_recovered.fetch_add(1, Ordering::Relaxed);
                    }
                    break resp;
                }
                (status, resp.text().await.unwrap_or_default())
            }
            Err(e) => (StatusCode::BAD_GATEWAY, e.to_string()),
        };
        let reason = metrics::classify_error_reason(&body);

        // llama.cpp reports client-side problems as 500. When the oversized
        // prompt is partly ours (injected RAG context), drop it and retry so
        // the agent keeps its step instead of seeing a 5xx.
        if status.is_server_error()
            && reason == "context_overflow"
            && injected
            && attempt == 1
        {
            strip_rag_context(&mut req);
            injected = false;
            metrics::global().context_shrink_recovered.fetch_add(1, Ordering::Relaxed);
            tracing::warn!("upstream context exceeded: dropped injected RAG context, retrying");
            continue;
        }

        if status.is_client_error() || client_side_reason(reason) {
            metrics::note_upstream_failure("chat", status, &body);
            return Ok(upstream_error_response(status, reason, &body));
        }

        if status.is_server_error() && attempt < MAX_ATTEMPTS {
            tracing::warn!(attempt, status = status.as_u16(), reason, "upstream failed, retrying");
            continue;
        }

        metrics::note_upstream_failure("chat", status, &body);
        return Ok(upstream_error_response(status, reason, &body));
    };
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
    metrics::global().memory_searches.fetch_add(1, Ordering::Relaxed);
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
    metrics::global().memory_searches.fetch_add(1, Ordering::Relaxed);
    metrics::global().upstream_requests.fetch_add(1, Ordering::Relaxed);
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

/// llama.cpp (Docker Model Runner) rejects requests with bare `content`-less
/// messages or malformed `tool_calls` — typical after an agent compacts its
/// context. Repair the request so the agent does not lose the step:
/// drop broken tool_calls, fill `type`/`arguments`/`content`, demote orphaned
/// `tool` results to plain user messages.
fn sanitize_messages(req: &mut Value) -> u64 {
    let mut repaired = 0u64;
    let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return 0;
    };

    let mut known_ids: Vec<String> = Vec::new();
    for m in messages.iter_mut() {
        let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        let before = calls.len();
        calls.retain(|c| {
            c.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(|n| !n.trim().is_empty())
                .unwrap_or(false)
        });
        for c in calls.iter_mut() {
            let Some(obj) = c.as_object_mut() else { continue };
            obj.entry("type").or_insert(json!("function"));
            let f = obj.entry("function").or_insert(json!({}));
            if let Some(fobj) = f.as_object_mut()
                && !fobj.contains_key("arguments")
            {
                fobj.insert("arguments".into(), json!("{}"));
            }
            if let Some(id) = obj.get("id").and_then(Value::as_str) {
                known_ids.push(id.to_string());
            }
        }
        let now_empty = calls.is_empty();
        repaired += (before - calls.len()) as u64;
        drop(calls);
        if now_empty
            && let Some(obj) = m.as_object_mut()
        {
            obj.remove("tool_calls");
        }
    }

    for m in messages.iter_mut() {
        let is_orphan_tool = {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            role == "tool"
                && !m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| known_ids.iter().any(|k| k == id))
        };
        if is_orphan_tool
            && let Some(obj) = m.as_object_mut()
        {
            obj.insert("role".into(), json!("user"));
            obj.remove("tool_call_id");
            repaired += 1;
        }
        let missing = matches!(m.get("content"), None | Some(Value::Null));
        if missing {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let has_calls = m.get("tool_calls").is_some();
            if role != "assistant" || !has_calls {
                m["content"] = json!("");
                repaired += 1;
            }
        }
    }
    repaired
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

const RAG_PREFIX: &str = "Relevant memory retrieved with fuse_snn_lnn:";

fn has_rag_context(req: &Value) -> bool {
    req.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|ms| {
            ms.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.starts_with(RAG_PREFIX))
            })
        })
}

fn strip_rag_context(req: &mut Value) {
    if let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) {
        messages.retain(|m| {
            !m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.starts_with(RAG_PREFIX))
        });
    }
}

/// Reasons that indicate the request itself is broken — llama.cpp often
/// signals these with a 500, which must not surface as a server 5xx.
fn client_side_reason(reason: &str) -> bool {
    matches!(
        reason,
        "context_overflow" | "malformed_messages" | "invalid_json" | "tool_xml" | "content_policy"
    )
}

fn map_status_for_reason(status: u16, reason: &str) -> u16 {
    if (400..500).contains(&status) {
        status
    } else if client_side_reason(reason) {
        400
    } else if status >= 500 {
        502
    } else {
        status
    }
}

fn upstream_error_response(status: StatusCode, reason: &str, body: &str) -> Response {
    let mapped =
        StatusCode::from_u16(map_status_for_reason(status.as_u16(), reason)).unwrap_or(StatusCode::BAD_GATEWAY);
    (
        mapped,
        Json(json!({
            "error": {
                "message": metrics::truncate(body, 2000),
                "type": "fuse_snn_lnn_upstream_error",
                "reason": reason,
                "upstream_status": status.as_u16(),
            }
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::sanitize_messages;
    use serde_json::json;

    #[test]
    fn repairs_kilo_compacted_messages() {
        let mut req = json!({
            "messages": [
                { "role": "user" },
                { "role": "assistant", "tool_calls": [{ "id": "1", "type": "function" }] },
                { "role": "tool", "tool_call_id": "1" },
                { "role": "user", "content": "ok" }
            ]
        });
        let repaired = sanitize_messages(&mut req);
        assert!(repaired >= 4, "repaired={repaired}");
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["content"], "");
        assert!(msgs[1].get("tool_calls").is_none());
        assert_eq!(msgs[1]["content"], "");
        assert_eq!(msgs[2]["role"], "user");
        assert!(msgs[2].get("tool_call_id").is_none());
        assert_eq!(msgs[3]["content"], "ok");
    }

    #[test]
    fn keeps_valid_tool_flow() {
        let mut req = json!({
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": "calling", "tool_calls": [
                    { "id": "1", "type": "function", "function": { "name": "f", "arguments": "{}" } }
                ] },
                { "role": "tool", "tool_call_id": "1", "content": "res" }
            ]
        });
        assert_eq!(sanitize_messages(&mut req), 0);
    }

    #[test]
    fn fills_missing_type_and_arguments() {
        let mut req = json!({
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": "c", "tool_calls": [
                    { "id": "1", "function": { "name": "f" } }
                ] }
            ]
        });
        assert_eq!(sanitize_messages(&mut req), 0);
        let tc = &req["messages"][1]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["arguments"], "{}");
    }

    #[test]
    fn leaves_valid_requests_untouched() {
        let mut req = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        assert_eq!(sanitize_messages(&mut req), 0);
    }

    #[test]
    fn maps_llama_client_faults_out_of_5xx() {
        use super::{client_side_reason, map_status_for_reason};
        assert!(client_side_reason("context_overflow"));
        assert!(client_side_reason("malformed_messages"));
        assert!(!client_side_reason("other"));
        assert_eq!(map_status_for_reason(500, "invalid_json"), 400);
        assert_eq!(map_status_for_reason(500, "other"), 502);
        assert_eq!(map_status_for_reason(404, "other"), 404);
        assert_eq!(map_status_for_reason(429, "other"), 429);
    }

    #[test]
    fn error_response_carries_mapped_status() {
        use super::upstream_error_response;
        use axum::http::StatusCode;
        let resp = upstream_error_response(StatusCode::INTERNAL_SERVER_ERROR, "invalid_json", "boom");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = upstream_error_response(StatusCode::INTERNAL_SERVER_ERROR, "other", "boom");
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn strips_only_injected_rag_context() {
        use super::{has_rag_context, strip_rag_context};
        let mut req = json!({ "messages": [
            { "role": "system", "content": "Relevant memory retrieved with fuse_snn_lnn:\n1. doc" },
            { "role": "system", "content": "user own system prompt" },
            { "role": "user", "content": "hi" }
        ]});
        assert!(has_rag_context(&req));
        strip_rag_context(&mut req);
        assert!(!has_rag_context(&req));
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["content"], "user own system prompt");
    }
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
