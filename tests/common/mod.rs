#![allow(dead_code)]

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

#[derive(Clone, Debug)]
pub enum FakeReply {
    Json(u16, Value),
    Ndjson(Vec<Value>),
    NdjsonStall(Vec<Value>),
}

impl IntoResponse for FakeReply {
    fn into_response(self) -> Response {
        match self {
            FakeReply::Json(status, value) => {
                let body = serde_json::to_string(&value).unwrap();
                Response::builder()
                    .status(StatusCode::from_u16(status).unwrap_or(StatusCode::OK))
                    .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
                    .body(axum::body::Body::from(body))
                    .unwrap()
            }
            FakeReply::Ndjson(chunks) => {
                let mut body = String::new();
                for chunk in chunks {
                    body.push_str(&serde_json::to_string(&chunk).unwrap());
                    body.push('\n');
                }
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
                    .body(axum::body::Body::from(body))
                    .unwrap()
            }
            FakeReply::NdjsonStall(chunks) => {
                use futures_util::StreamExt;
                let lines: Vec<Result<bytes::Bytes, std::io::Error>> = chunks
                    .into_iter()
                    .map(|chunk| {
                        let mut line = serde_json::to_string(&chunk).unwrap();
                        line.push('\n');
                        Ok(bytes::Bytes::from(line))
                    })
                    .collect();
                let stream = futures_util::stream::iter(lines)
                    .chain(futures_util::stream::pending());
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
                    .body(axum::body::Body::from_stream(stream))
                    .unwrap()
            }
        }
    }
}

pub type ChatHandler = Arc<dyn Fn(&Value, usize, &[Value]) -> FakeReply + Send + Sync>;
pub type PullHandler =
    Arc<dyn Fn(&Value, usize, &Arc<Mutex<Vec<Value>>>) -> FakeReply + Send + Sync>;

pub struct FakeOptions {
    pub models: Vec<Value>,
    pub chat: Option<ChatHandler>,
    pub pull: Option<PullHandler>,
}

impl Default for FakeOptions {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            chat: None,
            pull: None,
        }
    }
}

#[derive(Clone)]
struct FakeState {
    requests: Arc<Mutex<Vec<Value>>>,
    chat_count: Arc<AtomicUsize>,
    pull_count: Arc<AtomicUsize>,
    models: Arc<Mutex<Vec<Value>>>,
    models_calls: Arc<AtomicUsize>,
    chat: Option<ChatHandler>,
    pull: Option<PullHandler>,
}

pub struct FakeOllama {
    pub url: String,
    pub requests: Arc<Mutex<Vec<Value>>>,
    pub models: Arc<Mutex<Vec<Value>>>,
    pub models_calls: Arc<AtomicUsize>,
    handle: JoinHandle<()>,
}

impl FakeOllama {
    pub fn recorded(&self) -> Vec<Value> {
        self.requests.lock().unwrap().clone()
    }
    pub async fn close(self) {
        self.handle.abort();
    }
}

async fn tags(State(state): State<FakeState>) -> Json<Value> {
    state.models_calls.fetch_add(1, Ordering::SeqCst);
    Json(json!({ "models": state.models.lock().unwrap().clone() }))
}

async fn show(State(state): State<FakeState>, Json(body): Json<Value>) -> Json<Value> {
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let found = state
        .models
        .lock()
        .unwrap()
        .iter()
        .find(|m| m.get("name").and_then(|v| v.as_str()) == Some(model))
        .cloned()
        .unwrap_or(Value::Null);
    let caps = found
        .get("capabilities")
        .cloned()
        .unwrap_or_else(|| json!(["completion"]));
    let ctx = found
        .pointer("/details/context_length")
        .cloned()
        .unwrap_or(Value::Null);
    Json(json!({
        "capabilities": caps,
        "model_info": { "llama.context_length": ctx },
        "details": found.get("details").cloned().unwrap_or_else(|| json!({})),
    }))
}

async fn chat(State(state): State<FakeState>, Json(body): Json<Value>) -> Response {
    let index = state.chat_count.fetch_add(1, Ordering::SeqCst);
    state.requests.lock().unwrap().push(body.clone());
    let Some(handler) = state.chat.clone() else {
        return FakeReply::Json(500, json!({ "error": "No chat handler configured." })).into_response();
    };
    let snapshot = state.requests.lock().unwrap().clone();
    handler(&body, index, &snapshot).into_response()
}

async fn pull_with_models(State(state): State<FakeState>, Json(body): Json<Value>) -> Response {
    let index = state.pull_count.fetch_add(1, Ordering::SeqCst);
    state.requests.lock().unwrap().push(body.clone());
    let Some(handler) = state.pull.clone() else {
        return FakeReply::Ndjson(vec![json!({ "status": "success" })]).into_response();
    };
    handler(&body, index, &state.models).into_response()
}

pub async fn start_fake_ollama(models: Vec<Value>) -> FakeOllama {
    start_fake(FakeOptions {
        models,
        ..Default::default()
    })
    .await
}

pub async fn start_fake(options: FakeOptions) -> FakeOllama {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let models = Arc::new(Mutex::new(options.models));
    let models_calls = Arc::new(AtomicUsize::new(0));
    let state = FakeState {
        requests: requests.clone(),
        chat_count: Arc::new(AtomicUsize::new(0)),
        pull_count: Arc::new(AtomicUsize::new(0)),
        models: models.clone(),
        models_calls: models_calls.clone(),
        chat: options.chat,
        pull: options.pull,
    };
    let app = Router::new()
        .route("/api/tags", get(tags))
        .route("/api/show", post(show))
        .route("/api/chat", post(chat))
        .route("/api/pull", post(pull_with_models))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    FakeOllama {
        url: format!("http://127.0.0.1:{}", addr.port()),
        requests,
        models,
        models_calls,
        handle,
    }
}

pub fn fake_model(name: &str, capabilities: &[&str]) -> Value {
    json!({
        "name": name,
        "model": name,
        "size": 400_000_000u64,
        "digest": "sha256:test",
        "details": {
            "family": "llama",
            "parameter_size": "2B",
            "quantization_level": "Q4_K_M",
            "context_length": 8192,
        },
        "capabilities": capabilities,
    })
}

pub fn model_info(name: &str, capabilities: &[&str]) -> yantra::ollama::ModelInfo {
    yantra::ollama::ModelInfo {
        name: name.to_string(),
        size: 400_000_000,
        digest: String::new(),
        modified_at: None,
        family: "llama".into(),
        parameter_size: "2B".into(),
        quantization: "Q4_K_M".into(),
        context_length: Some(8192),
        capabilities: capabilities.iter().map(|s| s.to_string()).collect(),
        cloud: false,
        remote_host: None,
    }
}

pub fn reply_chunks(content: &str) -> Vec<Value> {
    vec![
        json!({ "message": { "role": "assistant", "content": content }, "done": false }),
        json!({
            "done": true,
            "prompt_eval_count": 20,
            "eval_count": 8,
            "total_duration": 12_000_000u64,
        }),
    ]
}

pub fn reply_chunks_with(
    content: &str,
    thinking: Option<&str>,
    prompt: u64,
    eval: u64,
    duration_ms: u64,
) -> Vec<Value> {
    let mut chunks = Vec::new();
    if let Some(thinking) = thinking {
        chunks.push(json!({
            "message": { "role": "assistant", "thinking": thinking },
            "done": false
        }));
    }
    if !content.is_empty() {
        chunks.push(json!({
            "message": { "role": "assistant", "content": content },
            "done": false
        }));
    }
    chunks.push(json!({
        "done": true,
        "prompt_eval_count": prompt,
        "eval_count": eval,
        "total_duration": duration_ms * 1_000_000u64,
    }));
    chunks
}

pub fn tool_call_chunks(calls: Vec<Value>, done_usage: Option<(u64, u64, u64)>) -> Vec<Value> {
    let tool_calls = calls
        .into_iter()
        .map(|call| {
            json!({
                "function": {
                    "name": call["name"].clone(),
                    "arguments": call["arguments"].clone(),
                }
            })
        })
        .collect::<Vec<_>>();
    let mut chunks = vec![json!({
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": tool_calls,
        },
        "done": false,
    })];
    if let Some((prompt, eval, duration_ms)) = done_usage {
        chunks.push(json!({
            "done": true,
            "prompt_eval_count": prompt,
            "eval_count": eval,
            "total_duration": duration_ms * 1_000_000u64,
        }));
    } else {
        chunks.push(json!({ "done": true }));
    }
    chunks
}

pub fn make_wav(frames: &[Vec<f32>], sample_rate: u32, channels: u16, float: bool) -> Vec<u8> {
    let frame_count = frames.len();
    let bytes_per_sample = if float { 4 } else { 2 };
    let data_size = frame_count * channels as usize * bytes_per_sample;
    let mut out = vec![0u8; 44 + data_size];
    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&((36 + data_size) as u32).to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    out[22..24].copy_from_slice(&channels.to_le_bytes());
    out[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    out[28..32].copy_from_slice(&(sample_rate * channels as u32 * bytes_per_sample as u32).to_le_bytes());
    out[32..34].copy_from_slice(&(channels * bytes_per_sample as u16).to_le_bytes());
    out[34..36].copy_from_slice(&((bytes_per_sample * 8) as u16).to_le_bytes());
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&(data_size as u32).to_le_bytes());
    let mut offset = 44;
    for frame in frames {
        for ch in 0..channels as usize {
            let value = frame.get(ch).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
            if float {
                out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                offset += 4;
            } else {
                let sample = (value * 32767.0).round() as i16;
                out[offset..offset + 2].copy_from_slice(&sample.to_le_bytes());
                offset += 2;
            }
        }
    }
    out
}

pub fn mono_wav(frames: &[f32], sample_rate: u32) -> Vec<u8> {
    let data: Vec<Vec<f32>> = frames.iter().map(|v| vec![*v]).collect();
    make_wav(&data, sample_rate, 1, false)
}

pub fn tone(seconds: f64, sample_rate: u32) -> Vec<f32> {
    let count = (seconds * sample_rate as f64).round() as usize;
    (0..count)
        .map(|i| {
            (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sample_rate as f64).sin() as f32 * 0.5
        })
        .collect()
}

pub fn temp_dir(prefix: &str) -> PathBuf {
    let dir = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .unwrap()
        .keep();
    std::fs::canonicalize(dir).unwrap()
}

pub fn write_file(root: &Path, rel: &str, content: impl AsRef<[u8]>) -> PathBuf {
    let abs = root.join(rel);
    if let Some(parent) = abs.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&abs, content).unwrap();
    abs
}

pub fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

pub fn parse_ndjson(text: &str) -> Vec<Value> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

pub fn flatten_file_paths(nodes: &[yantra::workspace::TreeNode]) -> Vec<String> {
    let mut out = Vec::new();
    for node in nodes {
        match node {
            yantra::workspace::TreeNode::File { path, .. } => out.push(path.clone()),
            yantra::workspace::TreeNode::Dir { children, .. } => {
                out.extend(flatten_file_paths(children));
            }
        }
    }
    out
}


use axum::body::Body;
use axum::http::{HeaderMap, Request as HttpRequest};
use tower::ServiceExt;
use yantra::app::{build_router, ServerOptions, YantraApp};
use yantra::voice::VoiceService;

pub fn fake_model_params(name: &str, capabilities: &[&str], parameter_size: &str) -> Value {
    json!({
        "name": name,
        "model": name,
        "size": 400_000_000u64,
        "digest": "sha256:test",
        "details": {
            "family": "llama",
            "parameter_size": parameter_size,
            "quantization_level": "Q4_K_M",
            "context_length": 8192,
        },
        "capabilities": capabilities,
    })
}

pub struct TestAppOptions {
    pub chat: Option<ChatHandler>,
    pub models: Option<Vec<Value>>,
    pub pull: Option<PullHandler>,
    pub voice: Option<Arc<VoiceService>>,
    pub env: Vec<(String, String)>,
}

impl Default for TestAppOptions {
    fn default() -> Self {
        Self {
            chat: None,
            models: None,
            pull: None,
            voice: None,
            env: Vec::new(),
        }
    }
}

pub struct TestResponse {
    pub status: u16,
    pub headers: HeaderMap,
    pub text: String,
    pub data: Option<Value>,
}

pub struct TestApp {
    pub root: PathBuf,
    pub ws: PathBuf,
    pub app_home: PathBuf,
    pub fake: FakeOllama,
    pub app: Arc<YantraApp>,
    pub router: Router,
}

impl TestApp {
    pub async fn request_raw(
        &self,
        method: &str,
        path: &str,
        body: Vec<u8>,
        content_type: Option<&str>,
    ) -> TestResponse {
        let mut builder = HttpRequest::builder().method(method).uri(path);
        if let Some(content_type) = content_type {
            builder = builder.header("content-type", content_type);
        } else if !body.is_empty() {
            builder = builder.header("content-type", "application/json");
        }
        let request = builder.body(Body::from(body)).unwrap();
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&bytes).to_string();
        let data = if text.is_empty() {
            None
        } else {
            serde_json::from_str(&text).ok()
        };
        TestResponse {
            status,
            headers,
            text,
            data,
        }
    }

    pub async fn get(&self, path: &str) -> TestResponse {
        self.request_raw("GET", path, Vec::new(), None).await
    }

    pub async fn post_json(&self, path: &str, value: Value) -> TestResponse {
        self.request_raw(
            "POST",
            path,
            serde_json::to_vec(&value).unwrap(),
            Some("application/json"),
        )
        .await
    }

    pub async fn post(&self, path: &str) -> TestResponse {
        self.post_json(path, json!({})).await
    }

    pub async fn cleanup(self) {
        self.fake.close().await;
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

pub async fn start_test_app(options: TestAppOptions) -> TestApp {
    let root = temp_dir("yantra-app-");
    let ws = root.join("workspace");
    let app_home = root.join("home");
    std::fs::create_dir_all(ws.join("sub")).unwrap();
    std::fs::create_dir_all(&app_home).unwrap();
    std::fs::write(ws.join("a.txt"), "alpha\n").unwrap();
    std::fs::write(ws.join("b.txt"), "beta\n").unwrap();
    std::fs::write(ws.join("sub").join("c.txt"), "gamma\n").unwrap();
    let real_ws = std::fs::canonicalize(&ws).unwrap();
    std::fs::write(
        app_home.join("config.json"),
        json!({ "workspace": real_ws, "recent": [real_ws] }).to_string(),
    )
    .unwrap();

    let models = options.models.unwrap_or_else(|| {
        vec![
            fake_model_params("fake-tools:latest", &["completion", "tools"], "2B"),
            fake_model_params("fake-chat:latest", &["completion", "thinking"], "7B"),
        ]
    });
    let fake = start_fake(FakeOptions {
        models,
        chat: options.chat,
        pull: options.pull,
    })
    .await;
    let env: HashMap<String, String> = options.env.into_iter().collect();
    let app = YantraApp::create(ServerOptions {
        env,
        app_home: Some(app_home.clone()),
        ollama_url: Some(fake.url.clone()),
        voice: options.voice,
    })
    .await;
    let router = build_router(app.clone());
    TestApp {
        root,
        ws: real_ws,
        app_home,
        fake,
        app,
        router,
    }
}
