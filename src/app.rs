use crate::agent::{
    parse_effort, parse_num_ctx, run_agent, HistoryTurn, RunAgentArgs, RunState, MAX_PROMPT_CHARS,
};
use crate::config::{
    default_workspace_candidates, resolve_app_home, ConfigStore, APP_NAME, APP_VERSION,
};
use crate::error::{AppError, AppResult};
use crate::ollama::{
    discover_ollama_url, list_models, normalize_ollama_url, pull_model, ListedModels, ModelInfo,
    OLLAMA_PROBE_URLS,
};
use crate::pdfs::{
    delete_draft, mark_draft_saved, prune_drafts, read_draft,
};
use crate::voice::{VoiceService, MAX_VOICE_UPLOAD_BYTES};
use crate::voice_parse::parse_voice_transcript;
use crate::workspace::{
    apply_proposals, atomic_write_file, backup_before_write, build_workspace_tree,
    get_workspace_info, is_directory, pick_folder, resolve_workspace_input, resolve_workspace_output,
    restore_run,
};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::response::Response;
use axum::Router;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const INDEX_HTML: &[u8] = include_bytes!("../public/index.html");
const APP_JS: &[u8] = include_bytes!("../public/app.js");
const STYLE_CSS: &[u8] = include_bytes!("../public/style.css");
const ICON_SVG: &[u8] = include_bytes!("../public/icon.svg");

struct ModelsCache {
    listed: ListedModels,
    at: Instant,
}

pub struct ServerOptions {
    pub env: HashMap<String, String>,
    pub app_home: Option<PathBuf>,
    pub ollama_url: Option<String>,
    pub voice: Option<Arc<VoiceService>>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            env: HashMap::new(),
            app_home: None,
            ollama_url: None,
            voice: None,
        }
    }
}

pub struct YantraApp {
    pub env: HashMap<String, String>,
    pub app_home: PathBuf,
    pub ollama_explicit: bool,
    config: Mutex<ConfigStore>,
    ollama_url: Mutex<String>,
    models_cache: Mutex<Option<ModelsCache>>,
    workspace: Mutex<Option<String>>,
    voice: Arc<VoiceService>,
}

fn env_truthy(env: &HashMap<String, String>, key: &str) -> bool {
    env.get(key)
        .map(|s| !s.is_empty())
        .unwrap_or(false)
}

impl YantraApp {
    pub async fn create(options: ServerOptions) -> Arc<Self> {
        let env = options.env;
        let app_home = match options.app_home {
            Some(path) => {
                if path.is_absolute() {
                    path
                } else {
                    std::env::current_dir()
                        .unwrap_or_else(|_| PathBuf::from("."))
                        .join(path)
                }
            }
            None => resolve_app_home(&env),
        };
        let config = ConfigStore::load(&app_home);
        let ollama_explicit = options
            .ollama_url
            .as_ref()
            .map(|s| !s.is_empty())
            .unwrap_or(false)
            || env_truthy(&env, "YANTRA_OLLAMA_URL")
            || env_truthy(&env, "ABHI_OLLAMA_URL")
            || env_truthy(&env, "OLLAMA_HOST");
        let ollama_url = match options.ollama_url {
            Some(url) => normalize_ollama_url(&url),
            None => discover_ollama_url(&env).await,
        };
        let voice = options
            .voice
            .unwrap_or_else(|| VoiceService::new(Some(&app_home), &env));

        let app = Arc::new(Self {
            env,
            app_home,
            ollama_explicit,
            config: Mutex::new(config),
            ollama_url: Mutex::new(ollama_url),
            models_cache: Mutex::new(None),
            workspace: Mutex::new(None),
            voice,
        });

        let mut workspace: Option<String> = None;
        if let Some(saved) = app.config.lock().unwrap().workspace().map(|s| s.to_string()) {
            if let Ok(real) = resolve_workspace_input(&saved) {
                workspace = Some(real);
            }
        }
        if workspace.is_none() {
            for candidate in default_workspace_candidates() {
                if is_directory(&candidate) {
                    if let Ok(real) = resolve_workspace_input(&candidate.to_string_lossy()) {
                        workspace = Some(real);
                        break;
                    }
                }
            }
        }
        if let Some(ws) = &workspace {
            app.config.lock().unwrap().set_workspace(ws);
        }
        *app.workspace.lock().unwrap() = workspace;
        prune_drafts(&app.app_home);
        app
    }

    pub fn current_ollama_url(&self) -> String {
        self.ollama_url.lock().unwrap().clone()
    }

    pub fn current_workspace(&self) -> Option<String> {
        self.workspace.lock().unwrap().clone()
    }

    pub fn clear_models_cache(&self) {
        *self.models_cache.lock().unwrap() = None;
    }

    async fn load_models(&self, refresh: bool) -> AppResult<ListedModels> {
        let current_url = self.current_ollama_url();
        if !refresh {
            let cache = self.models_cache.lock().unwrap();
            if let Some(cached) = cache.as_ref() {
                if cached.listed.ollama_url == current_url
                    && cached.at.elapsed() < Duration::from_millis(3000)
                {
                    return Ok(cached.listed.clone());
                }
            }
        }
        let primary = current_url;
        let mut primary_result: Option<ListedModels> = None;
        let mut primary_error: Option<AppError> = None;
        match list_models(&primary).await {
            Ok(result) => {
                if !result.models.is_empty() {
                    self.store_models_cache(result.clone());
                    return Ok(result);
                }
                primary_result = Some(result);
            }
            Err(error) => {
                primary_error = Some(error);
            }
        }

        let mut fallback: Option<ListedModels> = None;
        if !self.ollama_explicit {
            let alternatives: Vec<&str> = OLLAMA_PROBE_URLS
                .iter()
                .copied()
                .filter(|url| *url != primary)
                .collect();
            for url in alternatives {
                match list_models(url).await {
                    Ok(result) => {
                        if !result.models.is_empty() {
                            *self.ollama_url.lock().unwrap() = url.to_string();
                            self.store_models_cache(result.clone());
                            return Ok(result);
                        }
                        if fallback.is_none() {
                            fallback = Some(result);
                        }
                    }
                    Err(_) => {}
                }
            }
        }

        if let Some(result) = primary_result {
            self.store_models_cache(result.clone());
            return Ok(result);
        }
        if let Some(result) = fallback {
            *self.ollama_url.lock().unwrap() = result.ollama_url.clone();
            self.store_models_cache(result.clone());
            return Ok(result);
        }
        Err(primary_error.unwrap_or_else(|| {
            AppError::new(502, format!("Can't reach Ollama at {primary}."))
        }))
    }

    fn store_models_cache(&self, listed: ListedModels) {
        *self.models_cache.lock().unwrap() = Some(ModelsCache {
            listed,
            at: Instant::now(),
        });
    }

    async fn find_model(&self, name: &str) -> AppResult<ModelInfo> {
        let needs_refresh = {
            let cache = self.models_cache.lock().unwrap();
            match cache.as_ref() {
                None => true,
                Some(cached) => {
                    cached.listed.ollama_url != self.current_ollama_url()
                        || cached.at.elapsed() > Duration::from_secs(30)
                }
            }
        };
        if needs_refresh {
            self.load_models(true).await?;
        }
        let mut found = {
            self.models_cache
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|cache| cache.listed.models.iter().find(|m| m.name == name).cloned())
        };
        if found.is_none() {
            self.load_models(true).await?;
            found = self
                .models_cache
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|cache| cache.listed.models.iter().find(|m| m.name == name).cloned());
        }
        found.ok_or_else(|| {
            AppError::new(
                400,
                format!(
                    "Model \"{name}\" is not available in Ollama. Refresh the model list and try again."
                ),
            )
        })
    }

    async fn workspace_payload(&self) -> Value {
        let recent = self.config.lock().unwrap().recent();
        let workspace = self.current_workspace();
        match workspace {
            None => json!({
                "workspace": Value::Null,
                "tree": [],
                "totalFiles": 0,
                "truncated": false,
                "recent": recent,
            }),
            Some(ws) => {
                let tree = build_workspace_tree(Path::new(&ws));
                json!({
                    "workspace": get_workspace_info(&ws),
                    "tree": tree.tree,
                    "totalFiles": tree.total_files,
                    "truncated": tree.truncated,
                    "recent": recent,
                })
            }
        }
    }

    async fn set_workspace_from_input(&self, input: &str) -> AppResult<Value> {
        let real = resolve_workspace_input(input)?;
        *self.workspace.lock().unwrap() = Some(real.clone());
        self.config.lock().unwrap().set_workspace(&real);
        Ok(self.workspace_payload().await)
    }

    fn friendly_error(&self, error: &AppError) -> Option<String> {
        if error.aborted {
            return None;
        }
        if error.message.to_lowercase().contains("fetch failed") {
            return Some("Lost the connection to Ollama. Make sure it is still running.".into());
        }
        let trimmed = error.message.trim();
        Some(if trimmed.is_empty() {
            "Something went wrong.".into()
        } else {
            trimmed.to_string()
        })
    }
}

pub fn build_router(app: Arc<YantraApp>) -> Router {
    Router::new()
        .fallback(handle_request)
        .with_state(app)
}

fn json_response(status: StatusCode, value: &Value) -> Response {
    let body = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let length = body.len();
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .header(header::CONTENT_LENGTH, length.to_string())
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-Content-Type-Options", "nosniff")
        .body(Body::from(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn json_ok(value: Value) -> Response {
    json_response(StatusCode::OK, &value)
}

fn error_response(error: AppError) -> Response {
    let mut map = Map::new();
    let message = if error.message.trim().is_empty() {
        "Something went wrong.".to_string()
    } else {
        error.message
    };
    map.insert("error".into(), Value::String(message));
    if let Some(code) = error.code {
        map.insert("code".into(), Value::String(code));
    }
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    json_response(status, &Value::Object(map))
}

fn plain_not_found() -> Response {
    Response::builder()
        .status(StatusCode::NOT_FOUND)
        .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Body::from("Not found"))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn static_response(file_name: &str) -> Response {
    let (bytes, mime): (&'static [u8], &'static str) = match file_name {
        "index.html" => (INDEX_HTML, "text/html; charset=utf-8"),
        "app.js" => (APP_JS, "text/javascript; charset=utf-8"),
        "style.css" => (STYLE_CSS, "text/css; charset=utf-8"),
        "icon.svg" => (ICON_SVG, "image/svg+xml"),
        _ => (b"", "application/octet-stream"),
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header(header::CONTENT_LENGTH, bytes.len().to_string())
        .header(header::CACHE_CONTROL, "no-cache")
        .header("X-Content-Type-Options", "nosniff")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn static_file_for(pathname: &str) -> Option<&'static str> {
    match pathname {
        "/" | "/index.html" => Some("index.html"),
        "/app.js" => Some("app.js"),
        "/style.css" => Some("style.css"),
        "/icon.svg" | "/favicon.ico" => Some("icon.svg"),
        _ => None,
    }
}

enum BodyReadError {
    TooLarge,
    Io,
}

async fn read_limited(body: Body, limit: usize) -> Result<Vec<u8>, BodyReadError> {
    let mut stream = body.into_data_stream();
    let mut out: Vec<u8> = Vec::new();
    let mut too_large = false;
    while let Some(chunk) = stream.next().await {
        let bytes = match chunk {
            Ok(bytes) => bytes,
            Err(_) => {
                if too_large {
                    return Err(BodyReadError::TooLarge);
                }
                return Err(BodyReadError::Io);
            }
        };
        if !too_large {
            if out.len() + bytes.len() > limit {
                too_large = true;
                out.clear();
            } else {
                out.extend_from_slice(&bytes);
            }
        }
    }
    if too_large {
        Err(BodyReadError::TooLarge)
    } else {
        Ok(out)
    }
}

async fn read_json_body(body: Body, limit: usize) -> AppResult<Value> {
    let bytes = match read_limited(body, limit).await {
        Ok(bytes) => bytes,
        Err(BodyReadError::TooLarge) => {
            return Err(AppError::new(413, "Request is too large."));
        }
        Err(BodyReadError::Io) => return Err(AppError::new(500, "Something went wrong.")),
    };
    if bytes.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let text = String::from_utf8_lossy(&bytes);
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|_| AppError::new(400, "Request body is not valid JSON."))?;
    match parsed {
        Value::Object(map) => Ok(Value::Object(map)),
        _ => Err(AppError::new(400, "Request body must be a JSON object.")),
    }
}

async fn read_raw_body(
    body: Body,
    limit: usize,
    too_large_message: &str,
    empty_message: &str,
) -> AppResult<Vec<u8>> {
    let bytes = match read_limited(body, limit).await {
        Ok(bytes) => bytes,
        Err(BodyReadError::TooLarge) => {
            return Err(AppError::new(413, too_large_message));
        }
        Err(BodyReadError::Io) => return Err(AppError::new(500, "Something went wrong.")),
    };
    if bytes.is_empty() {
        return Err(AppError::new(400, empty_message));
    }
    Ok(bytes)
}

fn query_has(query: &str, key: &str) -> bool {
    url::form_urlencoded::parse(query.as_bytes()).any(|(k, _)| k == key)
}

fn query_get(query: &str, key: &str) -> Option<String> {
    url::form_urlencoded::parse(query.as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

fn decode_route_param(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return String::new();
            }
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            let Some(hi) = hex(bytes[i + 1]) else {
                return String::new();
            };
            let Some(lo) = hex(bytes[i + 2]) else {
                return String::new();
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

fn ndjson_response(rx: mpsc::UnboundedReceiver<Value>) -> Response {
    let stream = futures_util::stream::unfold(rx, |mut receiver| async move {
        match receiver.recv().await {
            Some(value) => {
                let mut line = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string());
                line.push('\n');
                Some((Ok::<Bytes, std::io::Error>(Bytes::from(line)), receiver))
            }
            None => None,
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache, no-transform")
        .header("X-Accel-Buffering", "no")
        .header("X-Content-Type-Options", "nosniff")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn js_number_or_zero(value: Option<&Value>) -> Value {
    let number = match value {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                0.0
            } else {
                trimmed.parse::<f64>().unwrap_or(0.0)
            }
        }
        Some(Value::Bool(b)) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    if !number.is_finite() || number == 0.0 {
        json!(0)
    } else if number.fract() == 0.0 && number.abs() < 9_007_199_254_740_992.0 {
        json!(number as i64)
    } else {
        json!(number)
    }
}

fn js_truthy_string(value: Option<&String>) -> Option<String> {
    value.filter(|s| !s.is_empty()).cloned()
}

async fn handle_request(State(app): State<Arc<YantraApp>>, req: Request) -> Response {
    match handle_inner(app, req).await {
        Ok(response) => response,
        Err(error) => error_response(error),
    }
}

async fn handle_inner(app: Arc<YantraApp>, req: Request) -> AppResult<Response> {
    let (parts, body) = req.into_parts();
    let method = parts.method;
    let pathname = parts.uri.path().to_string();
    let query = parts.uri.query().unwrap_or("").to_string();
    let headers = parts.headers;

    // Static frontend.
    if method == Method::GET {
        if let Some(file_name) = static_file_for(&pathname) {
            return Ok(static_response(file_name));
        }
    }

    if pathname == "/api/status" && method == Method::GET {
        let workspace = app
            .current_workspace()
            .map(|ws| serde_json::to_value(get_workspace_info(&ws)).unwrap_or(Value::Null))
            .unwrap_or(Value::Null);
        return Ok(json_ok(json!({
            "ok": true,
            "name": APP_NAME,
            "version": APP_VERSION,
            "ollamaUrl": app.current_ollama_url(),
            "workspace": workspace,
        })));
    }

    if pathname == "/api/models" && method == Method::GET {
        let refresh = query_has(&query, "refresh");
        match app.load_models(refresh).await {
            Ok(result) => {
                return Ok(json_ok(json!({
                    "models": result.models,
                    "ollamaUrl": result.ollama_url,
                    "count": result.models.len(),
                    "explicit": app.ollama_explicit,
                })));
            }
            Err(error) => {
                let message = app
                    .friendly_error(&error)
                    .unwrap_or_else(|| "Something went wrong.".into());
                let mut map = Map::new();
                map.insert("error".into(), Value::String(message));
                map.insert(
                    "ollamaUrl".into(),
                    Value::String(app.current_ollama_url()),
                );
                return Ok(json_response(
                    StatusCode::BAD_GATEWAY,
                    &Value::Object(map),
                ));
            }
        }
    }

    if pathname == "/api/models/pull" && method == Method::POST {
        let parsed = read_json_body(body, 64 * 1024).await?;
        let model_name = parsed
            .get("model")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if model_name.is_empty() {
            return Err(AppError::new(400, "Enter a model name to pull."));
        }
        if crate::agent::js_len(&model_name) > 200
            || model_name.chars().any(|c| c.is_whitespace())
        {
            return Err(AppError::new(
                400,
                "Enter a valid Ollama model name, for example qwen2.5:7b.",
            ));
        }
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        let cancel = CancellationToken::new();
        let base_url = app.current_ollama_url();
        let tx_watch = tx.clone();
        let cancel_watch = cancel.clone();
        let watcher = tokio::spawn(async move {
            tx_watch.closed().await;
            cancel_watch.cancel();
        });
        let tx_stream = tx.clone();
        tokio::spawn(async move {
            let pull_cancel = cancel.clone();
            let progress_tx = tx_stream.clone();
            let result = pull_model(&base_url, &model_name, pull_cancel, |chunk| {
                let status = chunk
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let digest = chunk
                    .get("digest")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let event = json!({
                    "type": "progress",
                    "status": status,
                    "digest": digest,
                    "completed": js_number_or_zero(chunk.get("completed")),
                    "total": js_number_or_zero(chunk.get("total")),
                });
                let _ = progress_tx.send(event);
            })
            .await;
            match result {
                Ok(_) => {
                    if !cancel.is_cancelled() {
                        app.clear_models_cache();
                        let _ = tx_stream.send(json!({
                            "type": "done",
                            "model": model_name,
                        }));
                    }
                }
                Err(error) => {
                    if !cancel.is_cancelled() {
                        if let Some(message) = app.friendly_error(&error) {
                            let _ = tx_stream.send(json!({
                                "type": "error",
                                "message": message,
                            }));
                        }
                    }
                }
            }
            watcher.abort();
        });
        return Ok(ndjson_response(rx));
    }

    if pathname == "/api/workspace" && method == Method::GET {
        return Ok(json_ok(app.workspace_payload().await));
    }

    if pathname == "/api/workspace" && method == Method::POST {
        let parsed = read_json_body(body, 64 * 1024).await?;
        let input = parsed
            .get("path")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_default();
        if input.trim().is_empty() {
            return Err(AppError::new(400, "Enter a folder path."));
        }
        match app.set_workspace_from_input(&input).await {
            Ok(payload) => return Ok(json_ok(payload)),
            Err(error) => {
                let status = if error.status >= 400 && error.status < 600 {
                    error.status
                } else {
                    400
                };
                let message = if error.message.trim().is_empty() {
                    "Could not open that folder.".to_string()
                } else {
                    error.message
                };
                return Err(AppError::new(status, message));
            }
        }
    }

    if pathname == "/api/workspace/pick" && method == Method::POST {
        let workspace = app.current_workspace();
        match pick_folder(workspace.as_deref(), &app.env) {
            Ok(Some(picked)) => match app.set_workspace_from_input(&picked).await {
                Ok(payload) => {
                    let mut map = Map::new();
                    map.insert("cancelled".into(), Value::Bool(false));
                    if let Value::Object(inner) = payload {
                        for (key, value) in inner {
                            map.insert(key, value);
                        }
                    }
                    return Ok(json_ok(Value::Object(map)));
                }
                Err(error) => {
                    let message = if error.message.trim().is_empty() {
                        "Could not open that folder.".to_string()
                    } else {
                        error.message
                    };
                    return Err(AppError::new(400, message));
                }
            },
            Ok(None) => return Ok(json_ok(json!({ "cancelled": true }))),
            Err(error) => {
                if error.code.as_deref() == Some("PICKER_UNAVAILABLE") {
                    return Err(AppError::new(
                        501,
                        "Folder picker is not available here. Type the folder path instead.",
                    )
                    .with_code("PICKER_UNAVAILABLE"));
                }
                let status = if error.status >= 400 && error.status < 600 {
                    error.status
                } else {
                    500
                };
                let message = if error.message.trim().is_empty() {
                    "Could not open the folder picker.".to_string()
                } else {
                    error.message
                };
                return Err(AppError::new(status, message));
            }
        }
    }

    // Local voice dictation: status, model warmup, and WAV transcription.
    if pathname == "/api/voice/status" && method == Method::GET {
        let status = app.voice.status();
        let value = serde_json::to_value(&status).map_err(|e| AppError::new(500, e.to_string()))?;
        return Ok(json_ok(value));
    }

    if pathname == "/api/voice/warmup" && method == Method::POST {
        let _ = read_json_body(body, 64 * 1024).await?;
        let status = app.voice.warmup();
        let value = serde_json::to_value(&status).map_err(|e| AppError::new(500, e.to_string()))?;
        return Ok(json_ok(value));
    }

    if pathname == "/api/voice/transcribe" && method == Method::POST {
        let content_type = headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();
        if !content_type.starts_with("audio/")
            && !content_type.starts_with("application/octet-stream")
        {
            return Err(AppError::new(415, "Send the recording as audio/wav."));
        }
        let audio = read_raw_body(
            body,
            MAX_VOICE_UPLOAD_BYTES,
            "That recording is too long. Keep voice prompts under 3 minutes.",
            "No audio was received. Try recording again.",
        )
        .await?;
        let result = app.voice.transcribe(&audio).await?;
        let mut value = serde_json::to_value(&result)
            .map_err(|e| AppError::new(500, e.to_string()))?;
        let wants_parse = query_get(&query, "parse")
            .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let env_parser = js_truthy_string(
            app.env
                .get("YANTRA_VOICE_PARSER_MODEL")
                .or_else(|| app.env.get("ABHI_VOICE_PARSER_MODEL")),
        )
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
        let parser_model_name = env_parser.or_else(|| {
            query_get(&query, "model")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
        let result_text = result.text.clone();
        if wants_parse && !result_text.is_empty() {
            if let Some(parser_model_name) = parser_model_name {
                let raw_text = result_text.clone();
                let parsed_result: Result<(bool, Option<String>, Option<String>, Option<String>), AppError> = async {
                    let parser_model = match app.find_model(&parser_model_name).await {
                        Ok(model) => model,
                        Err(err) => {
                            let msg = if err.message.trim().is_empty() {
                                "Voice parser model is not available in Ollama.".to_string()
                            } else {
                                err.message
                            };
                            return Err(AppError::new(500, msg));
                        }
                    };
                    let cleaned = parse_voice_transcript(
                        &app.current_ollama_url(),
                        &parser_model.name,
                        &raw_text,
                        parser_model.has_capability("thinking"),
                        None,
                        60_000,
                    )
                    .await?;
                    if !cleaned.is_empty() && cleaned != raw_text {
                        Ok((
                            true,
                            Some(cleaned),
                            Some(raw_text.clone()),
                            Some(parser_model.name.clone()),
                        ))
                    } else {
                        Ok((false, None, Some(raw_text.clone()), Some(parser_model.name.clone())))
                    }
                }
                .await;
                match parsed_result {
                    Ok((parsed, cleaned, raw, model_name)) => {
                        if let Value::Object(map) = &mut value {
                            if let Some(raw) = raw {
                                map.insert("rawText".into(), Value::String(raw));
                            }
                            if let Some(cleaned) = cleaned {
                                map.insert("text".into(), Value::String(cleaned));
                            }
                            map.insert("parsed".into(), Value::Bool(parsed));
                            if let Some(model_name) = model_name {
                                map.insert("parserModel".into(), Value::String(model_name));
                            }
                        }
                    }
                    Err(err) => {
                        if let Value::Object(map) = &mut value {
                            map.insert("parsed".into(), Value::Bool(false));
                            let msg = if err.message.trim().is_empty() {
                                "Could not clean up the transcript.".to_string()
                            } else {
                                err.message
                            };
                            map.insert("parseError".into(), Value::String(msg));
                        }
                    }
                }
            }
        }
        return Ok(json_ok(value));
    }

    if pathname == "/api/chat" && method == Method::POST {
        let parsed = read_json_body(body, 3 * 1024 * 1024).await?;
        return handle_chat(app, parsed).await;
    }

    // PDF preview drafts: view inline, download into the workspace, or discard.
    if method == Method::GET {
        if let Some(rest) = pathname.strip_prefix("/api/pdf/") {
            if !rest.is_empty() && !rest.contains('/') {
                let id = decode_route_param(rest);
                let draft = read_draft(&app.app_home, &id)?;
                let Some(draft) = draft else {
                    return Err(AppError::new(
                        404,
                        "That PDF preview is no longer available.",
                    ));
                };
                let safe_name: String = draft
                    .meta
                    .name
                    .chars()
                    .map(|c| {
                        let code = c as u32;
                        if !(0x20..=0x7e).contains(&code) || c == '"' || c == '\\' {
                            '_'
                        } else {
                            c
                        }
                    })
                    .collect();
                let disposition = format!("inline; filename=\"{safe_name}\"");
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/pdf")
                    .header(header::CONTENT_LENGTH, draft.buffer.len().to_string())
                    .header(header::CONTENT_DISPOSITION, disposition)
                    .header(header::CACHE_CONTROL, "no-store")
                    .header("X-Content-Type-Options", "nosniff")
                    .body(Body::from(draft.buffer))
                    .map_err(|e| AppError::new(500, e.to_string()));
            }
        }
    }

    if method == Method::POST {
        if let Some(rest) = pathname.strip_prefix("/api/pdf/") {
            let mut segments = rest.splitn(2, '/');
            let raw_id = segments.next().unwrap_or("");
            let action = segments.next().unwrap_or("");
            if !raw_id.is_empty()
                && (action == "save" || action == "discard")
                && !action.contains('/')
            {
                let _ = read_json_body(body, 64 * 1024).await?;
                let id = decode_route_param(raw_id);
                let draft = read_draft(&app.app_home, &id)?;
                let Some(draft) = draft else {
                    return Err(AppError::new(
                        404,
                        "That PDF preview is no longer available.",
                    ));
                };
                if action == "discard" {
                    delete_draft(&app.app_home, &id)?;
                    return Ok(json_ok(json!({ "ok": true })));
                }
                let meta = draft.meta;
                let buffer = draft.buffer;
                let target = match resolve_workspace_output(
                    Path::new(&meta.workspace),
                    &meta.path,
                    &[".pdf"],
                ) {
                    Ok(target) => target,
                    Err(error) => {
                        let status = if error.status >= 400 && error.status < 600 {
                            error.status
                        } else {
                            400
                        };
                        let message = if error.message.trim().is_empty() {
                            "Could not save the PDF into the folder.".to_string()
                        } else {
                            error.message
                        };
                        return Err(AppError::new(status, message));
                    }
                };
                let save_result: AppResult<()> = async {
                    backup_before_write(&app.app_home, &meta.run_id, &meta.workspace, &target.rel)?;
                    if let Some(parent) = target.abs.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    atomic_write_file(&target.abs, &buffer)?;
                    mark_draft_saved(&app.app_home, &id, Some(&target.rel))?;
                    Ok(())
                }
                .await;
                if let Err(error) = save_result {
                    let status = if error.status >= 400 && error.status < 600 {
                        error.status
                    } else {
                        400
                    };
                    let message = if error.message.trim().is_empty() {
                        "Could not save the PDF into the folder.".to_string()
                    } else {
                        error.message
                    };
                    return Err(AppError::new(status, message));
                }
                return Ok(json_ok(json!({
                    "ok": true,
                    "path": target.rel,
                    "workspace": meta.workspace,
                    "runId": meta.run_id,
                    "size": buffer.len(),
                })));
            }
        }
    }

    if pathname == "/api/undo" && method == Method::POST {
        let parsed = read_json_body(body, 64 * 1024).await?;
        let run_id = parsed
            .get("runId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if run_id.is_empty() {
            return Err(AppError::new(400, "Missing runId."));
        }
        match restore_run(&app.app_home, run_id) {
            Ok(files) => return Ok(json_ok(json!({ "ok": true, "files": files }))),
            Err(error) => {
                let status = if error.status >= 400 && error.status < 600 {
                    error.status
                } else {
                    400
                };
                let message = if error.message.trim().is_empty() {
                    "Could not undo changes.".to_string()
                } else {
                    error.message
                };
                return Err(AppError::new(status, message));
            }
        }
    }

    if pathname == "/api/apply" && method == Method::POST {
        let parsed = read_json_body(body, 64 * 1024).await?;
        let run_id = parsed
            .get("runId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if run_id.is_empty() {
            return Err(AppError::new(400, "Missing runId."));
        }
        match apply_proposals(&app.app_home, run_id) {
            Ok(files) => return Ok(json_ok(json!({ "ok": true, "files": files }))),
            Err(error) => {
                let status = if error.status >= 400 && error.status < 600 {
                    error.status
                } else {
                    400
                };
                let message = if error.message.trim().is_empty() {
                    "Could not apply the proposed changes.".to_string()
                } else {
                    error.message
                };
                return Err(AppError::new(status, message));
            }
        }
    }

    if pathname.starts_with("/api/") {
        return Err(AppError::new(404, "Not found."));
    }
    if method == Method::GET && static_file_for(&pathname).is_some() {
        return Err(AppError::new(404, "Not found."));
    }
    Ok(plain_not_found())
}

async fn handle_chat(app: Arc<YantraApp>, body: Value) -> AppResult<Response> {
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if model_name.is_empty() {
        return Err(AppError::new(400, "Select a model first."));
    }
    let prompt_raw = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let prompt = prompt_raw.trim().to_string();
    if prompt.is_empty() {
        return Err(AppError::new(400, "Type a prompt first."));
    }
    let prompt_len = crate::agent::js_len(&prompt);
    if prompt_len > MAX_PROMPT_CHARS {
        return Err(AppError::new(
            413,
            format!(
                "That prompt is too long. Keep it under {} characters.",
                crate::agent::format_int(MAX_PROMPT_CHARS as u64)
            ),
        ));
    }
    let Some(run_workspace) = app.current_workspace() else {
        return Err(AppError::new(409, "Open a folder first."));
    };
    let effort = parse_effort(body.get("effort"));

    let num_ctx_value: Value = match body.get("numCtx") {
        Some(value) if !value.is_null() => value.clone(),
        _ => app
            .env
            .get("YANTRA_NUM_CTX")
            .map(|s| Value::String(s.clone()))
            .unwrap_or(Value::Null),
    };
    let _parsed_num_ctx = parse_num_ctx(Some(&num_ctx_value));

    let files: Vec<String> = body
        .get("files")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let history: Vec<HistoryTurn> = body
        .get("history")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let obj = item.as_object()?;
                    let role = obj.get("role")?.as_str()?;
                    if role != "user" && role != "assistant" {
                        return None;
                    }
                    let content = obj.get("content")?.as_str()?;
                    Some(HistoryTurn {
                        role: role.to_string(),
                        content: content.to_string(),
                    })
                })
                .collect::<Vec<_>>()
        })
        .map(|mut items| {
            if items.len() > 60 {
                items.split_off(items.len() - 60)
            } else {
                items
            }
        })
        .unwrap_or_default();

    let model = match app.find_model(&model_name).await {
        Ok(model) => model,
        Err(error) => {
            if error.status == 400 && error.code.is_none() && !error.aborted {
                return Err(error);
            }
            let message = app
                .friendly_error(&error)
                .unwrap_or_else(|| "Something went wrong.".into());
            return Err(AppError::new(502, message));
        }
    };

    let pdf_id = body
        .get("pdfId")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let web = matches!(body.get("web"), Some(Value::Bool(true)))
        || matches!(body.get("web"), Some(Value::String(s)) if s == "true");
    let terminal = matches!(body.get("terminal"), Some(Value::Bool(true)))
        || matches!(body.get("terminal"), Some(Value::String(s)) if s == "true");

    let (tx, rx) = mpsc::unbounded_channel::<Value>();
    let cancel = CancellationToken::new();
    let run_id = uuid::Uuid::new_v4().to_string();
    let started = Instant::now();
    let started_at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let _ = tx.send(json!({
        "type": "start",
        "runId": run_id,
        "model": model.name,
        "effort": effort.key,
        "startedAt": started_at,
    }));

    let tx_watch = tx.clone();
    let cancel_watch = cancel.clone();
    let watcher = tokio::spawn(async move {
        tx_watch.closed().await;
        cancel_watch.cancel();
    });

    let state = Arc::new(Mutex::new(RunState::default()));
    let state_for_run = state.clone();
    let tx_for_run = tx.clone();
    let cancel_for_run = cancel.clone();
    let app_for_run = app.clone();
    let model_name_for_run = model.name.clone();
    let run_id_for_run = run_id.clone();
    let base_url = app.current_ollama_url();

    tokio::spawn(async move {
        let result = run_agent(RunAgentArgs {
            base_url: &base_url,
            model: &model,
            effort_input: body.get("effort"),
            workspace: &run_workspace,
            files,
            prompt: &prompt,
            pdf_id,
            history,
            web,
            terminal,
            num_ctx_input: Some(&num_ctx_value),
            on_event: tx_for_run.clone(),
            cancel: cancel_for_run.clone(),
            app_home: &app_for_run.app_home,
            run_id: run_id_for_run.clone(),
            state: state_for_run,
            env: &app_for_run.env,
        })
        .await;
        match result {
            Ok(result) => {
                if !cancel.is_cancelled() {
                    let proposals: Vec<Value> = result
                        .proposals
                        .iter()
                        .map(|item| {
                            json!({
                                "path": item.path,
                                "lines": item.lines,
                                "chars": crate::agent::js_len(&item.content),
                            })
                        })
                        .collect();
                    let usage = result
                        .usage
                        .as_ref()
                        .map(|u| serde_json::to_value(u).unwrap_or(Value::Null))
                        .unwrap_or(Value::Null);
                    let _ = tx.send(json!({
                        "type": "done",
                        "runId": run_id,
                        "changed": result.changed,
                        "proposals": proposals,
                        "pdfs": result.pdfs,
                        "usage": usage,
                        "steps": result.steps,
                        "durationMs": started.elapsed().as_millis() as u64,
                    }));
                }
            }
            Err(error) => {
                if !cancel.is_cancelled() {
                    if let Some(message) = app.friendly_error(&error) {
                        let changed = state.lock().unwrap().changed.clone();
                        let _ = tx.send(json!({
                            "type": "error",
                            "message": message,
                            "runId": run_id,
                            "changed": changed,
                        }));
                    }
                }
            }
        }
        watcher.abort();
        let _ = model_name_for_run;
    });

    Ok(ndjson_response(rx))
}
