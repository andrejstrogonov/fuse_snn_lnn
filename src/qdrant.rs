//! Qdrant REST client (points storage + cosine search).

use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use uuid::Uuid;

pub struct Qdrant {
    http: reqwest::Client,
    base_url: String,
    pub collection: String,
}

impl Qdrant {
    pub fn new(http: reqwest::Client, base_url: String, collection: String) -> Self {
        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            collection,
        }
    }

    pub async fn ensure_collection(&self, dim: usize) -> Result<()> {
        let url = format!("{}/collections/{}", self.base_url, self.collection);
        if self.http.get(&url).send().await?.status().is_success() {
            return Ok(());
        }
        let body = json!({ "vectors": { "size": dim, "distance": "Cosine" } });
        let resp = self.http.put(&url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("qdrant create collection failed: {status}: {text}"));
        }
        Ok(())
    }

    pub async fn upsert(&self, vector: &[f32], payload: Value) -> Result<()> {
        let url = format!("{}/collections/{}/points?wait=true", self.base_url, self.collection);
        let body = json!({
            "points": [{ "id": Uuid::new_v4().to_string(), "vector": vector, "payload": payload }]
        });
        let resp = self.http.put(&url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("qdrant upsert failed: {status}: {text}"));
        }
        Ok(())
    }

    /// Returns `(score, payload)` pairs sorted by cosine similarity.
    pub async fn search(&self, vector: &[f32], top_k: usize) -> Result<Vec<(f32, Value)>> {
        let url = format!("{}/collections/{}/points/search", self.base_url, self.collection);
        let body = json!({ "vector": vector, "limit": top_k, "with_payload": true });
        let resp = self.http.post(&url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("qdrant search failed: {status}: {text}"));
        }
        let v: Value = serde_json::from_str(&text)?;
        let mut out = Vec::new();
        if let Some(points) = v["result"].as_array() {
            for p in points {
                out.push((p["score"].as_f64().unwrap_or(0.0) as f32, p["payload"].clone()));
            }
        }
        Ok(out)
    }
}
