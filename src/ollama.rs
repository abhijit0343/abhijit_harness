use crate::error::{AppError, AppResult};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;

pub const OLLAMA_PROBE_URLS: [&str; 3] = [
    "http://127.0.0.1:11434",
    "http://127.0.0.1:11435",
    "http://127.0.0.1:11436",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub name: String,
    pub size: u64,
    pub digest: String,
    pub modified_at: Option<String>,
    pub family: String,
    pub parameter_size: String,
    pub quantization: String,
    pub context_length: Option<u64>,
    pub capabilities: Vec<String>,
    pub cloud: bool,
    pub remote_host: Option<String>,
}

impl ModelInfo {
    pub fn has_capability(&self, cap: &str) -> bool {
        self.capabilities.iter().any(|c| c == cap)
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListedModels {
    pub models: Vec<ModelInfo>,
    pub ollama_url: String,
}

fn http_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub fn normalize_ollama_url(input: &str) -> String {
    let mut value = input.trim().to_string();
    if value.is_empty() {
        return String::new();
    }
    if let Some(rest) = value
        .strip_prefix("ollama://")
        .or_else(|| value.strip_prefix("OLLAMA://"))
    {
        value = format!("http://{rest}");
    }
    if !value.to_lowercase().starts_with("http://") && !value.to_lowercase().starts_with("https://") {
        value = format!("http://{value}");
    }
    match Url::parse(&value) {
        Ok(mut url) => {
            if matches!(url.host_str(), Some("0.0.0.0") | Some("::") | Some("[::]")) {
                let _ = url.set_host(Some("127.0.0.1"));
            }
            url.to_string().trim_end_matches('/').to_string()
        }
        Err(_) => value.trim_end_matches('/').to_string(),
    }
}

fn error_detail_from_body(text: &str, status: u16) -> String {
    let raw = text.trim();
    if raw.is_empty() {
        return format!("Ollama returned HTTP {status}.");
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
        for key in ["error", "message"] {
            if let Some(detail) = parsed.get(key).and_then(|v| v.as_str()) {
                if !detail.trim().is_empty() {
                    return detail.trim().to_string();
                }
            }
        }
    }
    raw.chars().take(600).collect()
}

fn origin_of(url: &str) -> String {
    Url::parse(url)
        .ok()
        .and_then(|u| {
            let host = u.host_str()?.to_string();
            let port = u.port().map(|p| format!(":{p}")).unwrap_or_default();
            Some(format!("{}://{}{}", u.scheme(), host, port))
        })
        .unwrap_or_else(|| url.to_string())
}

async fn fetch_json(
    url: &str,
    method: reqwest::Method,
    body: Option<Value>,
    timeout: Duration,
) -> AppResult<Value> {
    let client = http_client(timeout);
    let mut request = client.request(method, url);
    if let Some(payload) = body {
        request = request.json(&payload);
    }
    let response = request.send().await.map_err(|_| {
        AppError::new(502, format!("Can't reach Ollama at {}. Is it running?", origin_of(url)))
    })?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(AppError::new(status.max(400), error_detail_from_body(&text, status)));
    }
    response
        .json::<Value>()
        .await
        .map_err(|_| AppError::new(502, "Ollama returned an unreadable response."))
}

pub async fn discover_ollama_url(env: &HashMap<String, String>) -> String {
    let endpoint = env
        .get("YANTRA_OLLAMA_URL")
        .or_else(|| env.get("ABHI_OLLAMA_URL"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    if let Some(endpoint) = endpoint {
        return normalize_ollama_url(endpoint);
    }
    if let Some(host) = env.get("OLLAMA_HOST").map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return normalize_ollama_url(host);
    }

    let probes = OLLAMA_PROBE_URLS.map(|url| async move {
        let req = fetch_json(
            &format!("{url}/api/tags"),
            reqwest::Method::GET,
            None,
            Duration::from_millis(1200),
        )
        .await;
        match req {
            Ok(tags) => {
                let count = tags
                    .get("models")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                Some((url, count))
            }
            Err(_) => None,
        }
    });
    let results = futures_util::future::join_all(probes).await;
    let mut first_alive: Option<&str> = None;
    for probe in results.into_iter().flatten() {
        if first_alive.is_none() {
            first_alive = Some(probe.0);
        }
        if probe.1 > 0 {
            return probe.0.to_string();
        }
    }
    first_alive.unwrap_or(OLLAMA_PROBE_URLS[0]).to_string()
}

fn context_length_from_show(show: &Value) -> Option<u64> {
    if let Some(info) = show.get("model_info").and_then(|v| v.as_object()) {
        for (key, value) in info {
            if key == "context_length" || key.ends_with(".context_length") {
                if let Some(n) = value.as_u64().or_else(|| value.as_f64().map(|f| f as u64)) {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
        }
    }
    show.pointer("/details/context_length")
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
        .filter(|n| *n > 0)
}

pub async fn list_models(base_url: &str) -> AppResult<ListedModels> {
    let tags = fetch_json(
        &format!("{base_url}/api/tags"),
        reqwest::Method::GET,
        None,
        Duration::from_secs(8),
    )
    .await?;

    let raw_models = tags
        .get("models")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut tasks = Vec::new();
    for item in raw_models {
        let base = base_url.to_string();
        tasks.push(async move {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .or_else(|| item.get("model").and_then(|v| v.as_str()))
                .unwrap_or("")
                .to_string();
            let model_ref = item
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(&name)
                .to_string();
            let mut capabilities: Option<Vec<String>> = item
                .get("capabilities")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                });
            let details = item.get("details");
            let mut context_length = details
                .and_then(|d| d.get("context_length"))
                .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
                .filter(|n| *n > 0);
            let mut show: Option<Value> = None;

            if capabilities.is_none() || context_length.is_none() {
                if let Ok(value) = fetch_json(
                    &format!("{base}/api/show"),
                    reqwest::Method::POST,
                    Some(serde_json::json!({ "model": model_ref })),
                    Duration::from_secs(6),
                )
                .await
                {
                    show = Some(value);
                }
            }
            if capabilities.is_none() {
                capabilities = show
                    .as_ref()
                    .and_then(|s| s.get("capabilities"))
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    });
            }
            if context_length.is_none() {
                if let Some(show_value) = show.as_ref() {
                    context_length = context_length_from_show(show_value);
                }
            }
            let mut caps: HashSet<String> = capabilities.unwrap_or_default().into_iter().collect();
            caps.insert("completion".into());
            let mut sorted_caps: Vec<String> = caps.into_iter().collect();
            sorted_caps.sort();

            let cloud = item.get("remote_host").map(|v| !v.is_null()).unwrap_or(false)
                || item.get("remote_model").map(|v| !v.is_null()).unwrap_or(false)
                || name.to_lowercase().contains("-cloud");
            let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            ModelInfo {
                name,
                size,
                digest: item
                    .get("digest")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                modified_at: item
                    .get("modified_at")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                family: details
                    .and_then(|d| d.get("family"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                parameter_size: details
                    .and_then(|d| d.get("parameter_size"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                quantization: details
                    .and_then(|d| d.get("quantization_level"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                context_length,
                capabilities: sorted_caps,
                cloud,
                remote_host: item
                    .get("remote_host")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
            }
        });
    }
    let models = futures_util::future::join_all(tasks).await;
    Ok(ListedModels {
        models,
        ollama_url: base_url.to_string(),
    })
}

fn parse_ndjson_line(line: &str) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(trimmed).ok()
}

pub async fn pull_model(
    base_url: &str,
    model: &str,
    cancel: CancellationToken,
    on_progress: impl FnMut(Value),
) -> AppResult<Value> {
    let name = model.trim();
    if name.is_empty() {
        return Err(AppError::bad_request("Enter a model name to pull."));
    }
    let client = http_client(Duration::from_secs(24 * 60 * 60));
    let response = client
        .post(format!("{base_url}/api/pull"))
        .json(&serde_json::json!({ "model": name, "stream": true }))
        .send()
        .await
        .map_err(|_| AppError::new(502, format!("Can't reach Ollama at {base_url}. Is it running?")))?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(AppError::new(status.max(400), error_detail_from_body(&text, status)));
    }
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut last = Value::Null;
    let mut on_progress = on_progress;
    loop {
        let chunk = tokio::select! {
            _ = cancel.cancelled() => return Err(AppError::aborted()),
            next = stream.next() => next,
        };
        let Some(chunk) = chunk else { break };
        let bytes = chunk.map_err(|e| AppError::new(502, format!("Pull stream failed: {e}")))?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].to_string();
            buffer.drain(..=pos);
            if let Some(value) = parse_ndjson_line(&line) {
                if let Some(err) = value.get("error").and_then(|v| v.as_str()) {
                    return Err(AppError::new(502, err.to_string()));
                }
                on_progress(value.clone());
                last = value;
            }
        }
    }
    if let Some(value) = parse_ndjson_line(&buffer) {
        if let Some(err) = value.get("error").and_then(|v| v.as_str()) {
            return Err(AppError::new(502, err.to_string()));
        }
        on_progress(value.clone());
        last = value;
    }
    Ok(last)
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ChatChunk {
    #[serde(default)]
    pub message: ChatMessage,
    #[serde(default)]
    pub done: bool,
    pub prompt_eval_count: Option<u64>,
    pub eval_count: Option<u64>,
    pub total_duration: Option<u64>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ChatMessage {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
}

pub async fn stream_chat(
    base_url: &str,
    payload: &Value,
    cancel: CancellationToken,
    mut on_chunk: impl FnMut(ChatChunk),
) -> AppResult<()> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let send = client
        .post(format!("{base_url}/api/chat"))
        .json(payload)
        .send();
    let response = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::aborted()),
        result = send => result.map_err(|_| AppError::new(502, format!("Can't reach Ollama at {base_url}. Is it running?")))?,
    };
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(AppError::new(status.max(400), error_detail_from_body(&text, status)));
    }
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    loop {
        let chunk = tokio::select! {
            _ = cancel.cancelled() => return Err(AppError::aborted()),
            next = stream.next() => next,
        };
        let Some(chunk) = chunk else { break };
        let bytes = chunk.map_err(|e| {
            if cancel.is_cancelled() {
                AppError::aborted()
            } else {
                AppError::new(502, format!("Chat stream failed: {e}"))
            }
        })?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].to_string();
            buffer.drain(..=pos);
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(mut parsed) = serde_json::from_str::<ChatChunk>(trimmed) {
                if let Some(err) = parsed.error.take() {
                    return Err(AppError::new(502, err));
                }
                on_chunk(parsed);
            }
        }
    }
    let trimmed = buffer.trim();
    if !trimmed.is_empty() {
        if let Ok(mut parsed) = serde_json::from_str::<ChatChunk>(trimmed) {
            if let Some(err) = parsed.error.take() {
                return Err(AppError::new(502, err));
            }
            on_chunk(parsed);
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub type ProgressSender = mpsc::UnboundedSender<Value>;
