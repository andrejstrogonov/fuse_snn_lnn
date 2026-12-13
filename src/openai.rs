//! Minimal OpenAI API client (chat completions + embeddings).

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

pub struct OpenAi {
    http: reqwest::Client,
    chat_base_url: String,
    embed_base_url: String,
    api_key: Option<String>,
    embed_model: String,
    chat_model: String,
}

impl OpenAi {
    pub fn new(
        http: reqwest::Client,
        chat_base_url: String,
        embed_base_url: String,
        api_key: Option<String>,
        embed_model: String,
        chat_model: String,
    ) -> Self {
        Self {
            http,
            chat_base_url: chat_base_url.trim_end_matches('/').to_string(),
            embed_base_url: embed_base_url.trim_end_matches('/').to_string(),
            api_key,
            embed_model,
            chat_model,
        }
    }

    fn bearer(&self, client_key: Option<&str>) -> Result<String> {
        client_key
            .filter(|k| !k.trim().is_empty())
            .map(str::to_string)
            .or_else(|| self.api_key.clone())
            .ok_or_else(|| anyhow!("no OpenAI API key: set OPENAI_API_KEY or send an Authorization header"))
    }

    pub fn embed_model(&self) -> &str {
        &self.embed_model
    }

    pub fn chat_model(&self) -> &str {
        &self.chat_model
    }

    pub async fn embeddings(&self, input: &[String], client_key: Option<&str>) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/embeddings", self.embed_base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(self.bearer(client_key)?)
            .json(&json!({ "model": self.embed_model, "input": input }))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("openai embeddings failed: {status}: {text}"));
        }
        let v: Value = serde_json::from_str(&text).context("openai embeddings: invalid json")?;
        let data = v["data"].as_array().context("openai embeddings: missing `data`")?;
        let mut out = Vec::with_capacity(data.len());
        for item in data {
            let emb: Vec<f32> = serde_json::from_value(item["embedding"].clone())
                .context("openai embeddings: bad `embedding`")?;
            out.push(emb);
        }
        Ok(out)
    }

    /// Send a chat completion request. `stream` enables SSE passthrough.
    pub async fn chat(&self, mut body: Value, stream: bool, client_key: Option<&str>) -> Result<reqwest::Response> {
        let url = format!("{}/chat/completions", self.chat_base_url);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("stream".into(), json!(stream));
        }
        let resp = self
            .http
            .post(&url)
            .bearer_auth(self.bearer(client_key)?)
            .json(&body)
            .send()
            .await?;
        Ok(resp)
    }
}
