//! Minimal Prometheus text exposition built on atomics (no extra deps).

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

const BUCKETS_SECS: [f64; 12] =
    [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

#[derive(Default)]
struct Hist {
    buckets: [AtomicU64; BUCKETS_SECS.len()],
    inf: AtomicU64,
    sum_micros: AtomicU64,
    count: AtomicU64,
}

impl Hist {
    fn record(&self, secs: f64) {
        for (i, b) in BUCKETS_SECS.iter().enumerate() {
            if secs <= *b {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.inf.fetch_add(1, Ordering::Relaxed);
        self.sum_micros.fetch_add((secs * 1e6) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct Metrics {
    http_total: Mutex<BTreeMap<(String, String), u64>>,
    durations: Mutex<BTreeMap<String, Hist>>,
    error_reasons: Mutex<BTreeMap<(String, String, String), u64>>,
    seen_memory: Mutex<HashSet<u64>>,
    pub texts_embedded: AtomicU64,
    pub embeddings_queries: AtomicU64,
    pub messages_repaired: AtomicU64,
    pub memory_upserts: AtomicU64,
    pub memory_upserts_skipped: AtomicU64,
    pub memory_searches: AtomicU64,
    pub rag_context_injected: AtomicU64,
    pub upstream_requests: AtomicU64,
    pub upstream_errors: AtomicU64,
    pub upstream_retries: AtomicU64,
    pub upstream_recovered: AtomicU64,
    pub context_shrink_recovered: AtomicU64,
    pub qdrant_errors: AtomicU64,
}

impl Metrics {
    fn record_http(&self, route: &str, status: u16, secs: f64) {
        *self
            .http_total
            .lock()
            .unwrap()
            .entry((route.to_string(), status.to_string()))
            .or_insert(0) += 1;
        let mut d = self.durations.lock().unwrap();
        d.entry(route.to_string()).or_default().record(secs);
    }

    fn record_error_reason(&self, route: &str, status: u16, reason: &str) {
        *self
            .error_reasons
            .lock()
            .unwrap()
            .entry((route.to_string(), status.to_string(), reason.to_string()))
            .or_insert(0) += 1;
    }

    /// Returns true when this exact text was stored into memory before, so the
    /// upsert can be skipped (idempotent memory writes).
    pub fn remember_memory(&self, text: &str) -> bool {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        text.hash(&mut h);
        let key = h.finish();
        let mut seen = self.seen_memory.lock().unwrap();
        if seen.contains(&key) {
            return true;
        }
        if seen.len() >= 50_000 {
            seen.clear();
        }
        seen.insert(key);
        false
    }

    fn expose(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(out, "# HELP fuse_http_requests_total Total HTTP requests by route and status.");
        let _ = writeln!(out, "# TYPE fuse_http_requests_total counter");
        for ((route, status), c) in self.http_total.lock().unwrap().iter() {
            let _ = writeln!(out, "fuse_http_requests_total{{route=\"{route}\",status=\"{status}\"}} {c}");
        }
        let _ = writeln!(out, "# HELP fuse_http_request_duration_seconds HTTP request duration in seconds.");
        let _ = writeln!(out, "# TYPE fuse_http_request_duration_seconds histogram");
        let durations = self.durations.lock().unwrap();
        for (route, h) in durations.iter() {
            for (i, b) in BUCKETS_SECS.iter().enumerate() {
                let v = h.buckets[i].load(Ordering::Relaxed);
                let _ = writeln!(out, "fuse_http_request_duration_seconds_bucket{{route=\"{route}\",le=\"{b}\"}} {v}");
            }
            let count = h.count.load(Ordering::Relaxed);
            let sum = h.sum_micros.load(Ordering::Relaxed) as f64 / 1e6;
            let _ = writeln!(out, "fuse_http_request_duration_seconds_bucket{{route=\"{route}\",le=\"+Inf\"}} {}", h.inf.load(Ordering::Relaxed));
            let _ = writeln!(out, "fuse_http_request_duration_seconds_count{{route=\"{route}\"}} {count}");
            let _ = writeln!(out, "fuse_http_request_duration_seconds_sum{{route=\"{route}\"}} {sum}");
        }
        let _ = writeln!(out, "# HELP fuse_texts_embedded_total Texts embedded via upstream.");
        let _ = writeln!(out, "# TYPE fuse_texts_embedded_total counter");
        let _ = writeln!(out, "fuse_texts_embedded_total {}", self.texts_embedded.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_embeddings_queries_total Query embeddings computed with store=false (not persisted).");
        let _ = writeln!(out, "# TYPE fuse_embeddings_queries_total counter");
        let _ = writeln!(out, "fuse_embeddings_queries_total {}", self.embeddings_queries.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_messages_repaired_total Message objects auto-filled with empty content before proxying.");
        let _ = writeln!(out, "# TYPE fuse_messages_repaired_total counter");
        let _ = writeln!(out, "fuse_messages_repaired_total {}", self.messages_repaired.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_memory_upserts_total Vectors stored in Qdrant.");
        let _ = writeln!(out, "# TYPE fuse_memory_upserts_total counter");
        let _ = writeln!(out, "fuse_memory_upserts_total {}", self.memory_upserts.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_memory_upserts_skipped_total Duplicate memory writes skipped by content dedup.");
        let _ = writeln!(out, "# TYPE fuse_memory_upserts_skipped_total counter");
        let _ = writeln!(out, "fuse_memory_upserts_skipped_total {}", self.memory_upserts_skipped.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_memory_searches_total Memory searches performed.");
        let _ = writeln!(out, "# TYPE fuse_memory_searches_total counter");
        let _ = writeln!(out, "fuse_memory_searches_total {}", self.memory_searches.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_rag_context_injected_total Chat requests enriched with retrieved memory.");
        let _ = writeln!(out, "# TYPE fuse_rag_context_injected_total counter");
        let _ = writeln!(out, "fuse_rag_context_injected_total {}", self.rag_context_injected.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_upstream_requests_total Calls to the OpenAI-compatible upstream.");
        let _ = writeln!(out, "# TYPE fuse_upstream_requests_total counter");
        let _ = writeln!(out, "fuse_upstream_requests_total {}", self.upstream_requests.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_upstream_errors_total Failed upstream calls.");
        let _ = writeln!(out, "# TYPE fuse_upstream_errors_total counter");
        let _ = writeln!(out, "fuse_upstream_errors_total {}", self.upstream_errors.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_upstream_retries_total Retried upstream attempts after transient failures.");
        let _ = writeln!(out, "# TYPE fuse_upstream_retries_total counter");
        let _ = writeln!(out, "fuse_upstream_retries_total {}", self.upstream_retries.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_upstream_recovered_total Requests that succeeded after a retry.");
        let _ = writeln!(out, "# TYPE fuse_upstream_recovered_total counter");
        let _ = writeln!(out, "fuse_upstream_recovered_total {}", self.upstream_recovered.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_context_shrink_recovered_total Requests recovered by dropping injected RAG context after context overflow.");
        let _ = writeln!(out, "# TYPE fuse_context_shrink_recovered_total counter");
        let _ = writeln!(out, "fuse_context_shrink_recovered_total {}", self.context_shrink_recovered.load(Ordering::Relaxed));
        let _ = writeln!(out, "# HELP fuse_upstream_error_total Upstream failures by route, status and classified reason.");
        let _ = writeln!(out, "# TYPE fuse_upstream_error_total counter");
        for ((route, status, reason), c) in self.error_reasons.lock().unwrap().iter() {
            let _ = writeln!(out, "fuse_upstream_error_total{{route=\"{route}\",status=\"{status}\",reason=\"{reason}\"}} {c}");
        }
        let _ = writeln!(out, "# HELP fuse_qdrant_errors_total Qdrant operation errors.");
        let _ = writeln!(out, "# TYPE fuse_qdrant_errors_total counter");
        let _ = writeln!(out, "fuse_qdrant_errors_total {}", self.qdrant_errors.load(Ordering::Relaxed));
        out
    }
}

pub fn global() -> &'static Metrics {
    static M: OnceLock<Metrics> = OnceLock::new();
    M.get_or_init(Metrics::default)
}

pub fn route_label(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions" => "chat",
        "/v1/embeddings" => "embeddings",
        "/memory/search" => "memory_search",
        "/v1/models" => "models",
        "/healthz" => "healthz",
        "/metrics" => "metrics",
        _ => "other",
    }
}

pub async fn track(req: Request, next: Next) -> Response {
    let route = route_label(req.uri().path());
    let start = Instant::now();
    let resp = next.run(req).await;
    if route != "metrics" {
        global().record_http(route, resp.status().as_u16(), start.elapsed().as_secs_f64());
    }
    resp
}

pub async fn expose() -> Response {
    (
        [(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        global().expose(),
    )
        .into_response()
}

pub fn classify_error_reason(body: &str) -> &'static str {
    let lower = body.to_lowercase();
    if lower.contains("context")
        || lower.contains("n_ctx")
        || (lower.contains("token") && (lower.contains("exceed") || lower.contains("too long") || lower.contains("size")))
    {
        "context_overflow"
    } else if lower.contains("must contain") || lower.contains("tool_calls") || lower.contains("'content'") {
        // Typical after context compaction: assistant tool_calls without content.
        "malformed_messages"
    } else if lower.contains("json") || lower.contains("parse") || lower.contains("expected value") {
        "invalid_json"
    } else if lower.contains("xml") || lower.contains("</") || lower.contains("<write_to_file") {
        "tool_xml"
    } else if lower.contains("content policy") || lower.contains("sensitive") {
        "content_policy"
    } else {
        "other"
    }
}

pub fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let t: String = s.chars().take(max_chars).collect();
        format!("{t}...[truncated]")
    }
}

/// Log + count a failed upstream exchange. `body` is the (possibly partial)
/// upstream response body explaining the failure.
pub fn note_upstream_failure(route: &str, status: StatusCode, body: &str) {
    let reason = classify_error_reason(body);
    global().upstream_errors.fetch_add(1, Ordering::Relaxed);
    global().record_error_reason(route, status.as_u16(), reason);
    tracing::warn!(
        route,
        status = status.as_u16(),
        reason,
        body = %truncate(body, 500),
        "upstream request failed"
    );
}

#[cfg(test)]
mod tests {
    use super::{Metrics, classify_error_reason};

    #[test]
    fn dedups_repeated_memory_writes() {
        let m = Metrics::default();
        assert!(!m.remember_memory("doc a"));
        assert!(m.remember_memory("doc a"));
        assert!(!m.remember_memory("doc b"));
    }

    #[test]
    fn classifies_known_llama_errors() {
        assert_eq!(
            classify_error_reason("All non-assistant messages must contain 'content'"),
            "malformed_messages"
        );
        assert_eq!(
            classify_error_reason("the request exceeds the available context size, try increasing it"),
            "context_overflow"
        );
        assert_eq!(
            classify_error_reason("Failed to parse JSON: expected value at line 1 column 1"),
            "invalid_json"
        );
        assert_eq!(classify_error_reason("something odd"), "other");
    }
}
