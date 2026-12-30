use crate::error::{AppError, AppResult};
use async_trait::async_trait;
use regex::Regex;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{watch, Mutex as AsyncMutex};

pub const DEFAULT_WHISPER_MODEL: &str = "Xenova/whisper-base.en";
pub const MAX_VOICE_SECONDS: usize = 180;
pub const MAX_VOICE_UPLOAD_BYTES: usize = 16 * 1024 * 1024;
pub const TARGET_SAMPLE_RATE: u32 = 16000;

#[derive(Clone, Debug)]
pub struct VoiceError {
    pub status: u16,
    pub message: String,
    pub code: String,
}

impl VoiceError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            code: "VOICE_ERROR".into(),
        }
    }
    pub fn with_status_code(mut self, status: u16, code: impl Into<String>) -> Self {
        self.status = status;
        self.code = code.into();
        self
    }
    pub fn into_app_error(self) -> AppError {
        AppError::new(self.status, self.message).with_code(self.code)
    }
}

fn parse_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}
fn parse_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}
fn parse_i16(data: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([data[offset], data[offset + 1]])
}
fn parse_f32(data: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

struct Format {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    let ratio = from_rate as f64 / to_rate as f64;
    let length = ((input.len() as f64 / ratio).round()).max(1.0) as usize;
    let mut output = vec![0.0f32; length];
    for (i, slot) in output.iter_mut().enumerate() {
        let position = i as f64 * ratio;
        let lower = position.floor().min((input.len() - 1) as f64).max(0.0) as usize;
        let upper = (lower + 1).min(input.len() - 1);
        let fraction = position - position.floor();
        *slot = input[lower] as f64 as f32 + (input[upper] - input[lower]) * fraction as f32;
    }
    output
}

/// Parse a PCM WAV recording into mono 16 kHz float samples for Whisper.
pub fn parse_wav(input: &[u8]) -> Result<Vec<f32>, VoiceError> {
    if input.len() < 44 || &input[0..4] != b"RIFF" || &input[8..12] != b"WAVE" {
        return Err(VoiceError::new("That recording is not a valid WAV file."));
    }
    let mut format: Option<Format> = None;
    let mut data_range: Option<(usize, usize)> = None;
    let mut offset = 12usize;
    while offset + 8 <= input.len() {
        let id = &input[offset..offset + 4];
        let declared_size = parse_u32(input, offset + 4) as usize;
        let start = offset + 8;
        let mut end = start.saturating_add(declared_size);
        if id == b"data" && (declared_size == 0 || end > input.len()) {
            end = input.len();
        }
        if end > input.len() {
            break;
        }
        if id == b"fmt " && end - start >= 16 {
            format = Some(Format {
                audio_format: parse_u16(input, start),
                channels: parse_u16(input, start + 2),
                sample_rate: parse_u32(input, start + 4),
                bits_per_sample: parse_u16(input, start + 14),
            });
        } else if id == b"data" {
            data_range = Some((start, end));
        }
        let next = start
            .saturating_add(declared_size)
            .saturating_add(declared_size % 2);
        if next <= offset {
            break;
        }
        offset = next;
        if format.is_some() && data_range.is_some() {
            break;
        }
    }
    let Some(fmt) = format else {
        return Err(VoiceError::new("That recording is missing audio data."));
    };
    let Some((start, end)) = data_range else {
        return Err(VoiceError::new("That recording is missing audio data."));
    };
    let data = &input[start..end];
    let supported_bits = (fmt.audio_format == 1 && (fmt.bits_per_sample == 8 || fmt.bits_per_sample == 16))
        || (fmt.audio_format == 3 && fmt.bits_per_sample == 32);
    if !supported_bits {
        return Err(VoiceError::new(
            "Unsupported WAV encoding. Recordings must be 8/16-bit PCM or 32-bit float.",
        ));
    }
    if fmt.channels < 1 || fmt.channels > 2 {
        return Err(VoiceError::new(
            "Unsupported channel count. Recordings must be mono or stereo.",
        ));
    }
    if fmt.sample_rate < 8000 || fmt.sample_rate > 192000 {
        return Err(VoiceError::new("Unsupported sample rate in the recording."));
    }
    let bytes_per_sample = (fmt.bits_per_sample / 8) as usize;
    let frame_size = fmt.channels as usize * bytes_per_sample;
    let frame_count = data.len() / frame_size;
    if frame_count == 0 {
        return Err(VoiceError::new("The recording is empty."));
    }
    let seconds = frame_count as f64 / fmt.sample_rate as f64;
    if seconds > MAX_VOICE_SECONDS as f64 {
        return Err(VoiceError::new(format!(
            "That recording is too long ({}s). Keep voice prompts under {} minutes.",
            seconds.round() as u64,
            MAX_VOICE_SECONDS / 60
        ))
        .with_status_code(413, "VOICE_TOO_LONG"));
    }
    let mut mono = vec![0.0f32; frame_count];
    if fmt.audio_format == 1 && fmt.bits_per_sample == 16 {
        let stride = fmt.channels as usize * 2;
        for i in 0..frame_count {
            if fmt.channels == 1 {
                mono[i] = parse_i16(data, i * 2) as f32 / 32768.0;
            } else {
                let base = i * stride;
                mono[i] = (parse_i16(data, base) as f32 + parse_i16(data, base + 2) as f32) / 65536.0;
            }
        }
    } else if fmt.audio_format == 1 && fmt.bits_per_sample == 8 {
        let stride = fmt.channels as usize;
        for i in 0..frame_count {
            if fmt.channels == 1 {
                mono[i] = (data[i] as f32 - 128.0) / 128.0;
            } else {
                let base = i * stride;
                mono[i] = ((data[base] as f32 - 128.0) + (data[base + 1] as f32 - 128.0)) / 256.0;
            }
        }
    } else {
        let stride = fmt.channels as usize * 4;
        for i in 0..frame_count {
            if fmt.channels == 1 {
                mono[i] = parse_f32(data, i * 4);
            } else {
                let base = i * stride;
                mono[i] = (parse_f32(data, base) + parse_f32(data, base + 4)) / 2.0;
            }
        }
    }
    if fmt.sample_rate == TARGET_SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, fmt.sample_rate, TARGET_SAMPLE_RATE))
    }
}

/// Reject silent/empty captures so the model does not hallucinate stray words.
pub fn has_speech_energy(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return false;
    }
    let mut peak = 0.0f64;
    let mut sum_squares = 0.0f64;
    for value in samples {
        let v = *value as f64;
        let magnitude = v.abs();
        if magnitude > peak {
            peak = magnitude;
        }
        sum_squares += v * v;
    }
    let rms = (sum_squares / samples.len() as f64).sqrt();
    peak >= 0.004 && rms >= 0.0008
}

pub fn clean_transcript(text: &str) -> String {
    let re_blank = Regex::new(r"(?i)\[(?:blank_audio|music|silence|no_speech|inaudible)\]").unwrap();
    let without = re_blank.replace_all(text, " ");
    let re_ws = Regex::new(r"\s+").unwrap();
    let collapsed = re_ws.replace_all(&without, " ").trim().to_string();
    let re_prefix = Regex::new(r"^[,.;:!?-]+\s*").unwrap();
    re_prefix.replace(&collapsed, "").to_string()
}

#[derive(Clone, Debug, Default)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub task: Option<String>,
}

#[async_trait]
pub trait Transcriber: Send + Sync {
    async fn transcribe(&self, samples: Vec<f32>, options: TranscribeOptions) -> AppResult<String>;
}

#[async_trait]
pub trait VoiceLoader: Send + Sync {
    fn available(&self) -> bool {
        true
    }
    fn module_error(&self) -> Option<String> {
        None
    }
    async fn load(
        &self,
        model: &str,
        dtype: &str,
        cache_dir: &Path,
    ) -> AppResult<Arc<dyn Transcriber>>;
}

/// Default loader used when no custom loader is injected.
///
/// When Yantra is built with the `voice` feature (enabled by default), speech
/// recognition runs locally through whisper.cpp via `whisper-rs`. Models named
/// after Hugging Face Transformers checkpoints (`Xenova/whisper-base.en`) are
/// mapped to the equivalent ggml Whisper model and downloaded once into the
/// cache directory. A local `.bin` path can also be supplied directly.
pub struct DefaultVoiceLoader;

#[cfg(feature = "voice")]
struct WhisperTranscriber {
    context: std::sync::Arc<whisper_rs::WhisperContext>,
}

#[cfg(feature = "voice")]
#[async_trait]
impl Transcriber for WhisperTranscriber {
    async fn transcribe(&self, samples: Vec<f32>, options: TranscribeOptions) -> AppResult<String> {
        use whisper_rs::{FullParams, SamplingStrategy};
        let context = self.context.clone();
        tokio::task::spawn_blocking(move || {
            let mut state = context
                .create_state()
                .map_err(|error| AppError::new(500, format!("Whisper state error: {error}")))?;
            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().min(8) as i32)
                .unwrap_or(4);
            params.set_n_threads(threads);
            params.set_translate(options.task.as_deref() == Some("translate"));
            if let Some(language) = options.language.as_deref() {
                if !language.is_empty() {
                    params.set_language(Some(language));
                }
            }
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_suppress_blank(true);
            state
                .full(params, &samples)
                .map_err(|error| AppError::new(500, format!("Whisper transcription error: {error}")))?;
            let mut text = String::new();
            for segment in state.as_iter() {
                let piece = segment.to_str_lossy().unwrap_or_default();
                text.push_str(piece.trim());
                text.push(' ');
            }
            Ok(text.trim().to_string())
        })
        .await
        .map_err(|error| AppError::new(500, format!("Whisper task error: {error}")))?
    }
}

/// Map a configured model name to the corresponding ggml Whisper model file.
///
/// Accepts Hugging Face Transformers IDs (`Xenova/whisper-base.en`), plain
/// Whisper sizes (`tiny.en`, `base`, `small`, `large-v3-turbo`) and ggml file
/// names (`ggml-base.en.bin`). Rejects names that could escape the cache folder.
pub fn whisper_model_filename(model: &str) -> Result<String, String> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err("No Whisper model name configured.".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    let name = if lower.ends_with(".bin") {
        Path::new(trimmed)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "Invalid Whisper model file name.".to_string())?
            .to_ascii_lowercase()
    } else {
        let mut base = lower.as_str();
        for prefix in [
            "xenova/",
            "openai/",
            "onnx-community/",
            "ggerganov/whisper.cpp/",
        ] {
            if let Some(rest) = base.strip_prefix(prefix) {
                base = rest;
                break;
            }
        }
        base = base.strip_prefix("whisper-").unwrap_or(base);
        base = base.strip_prefix("ggml-").unwrap_or(base);
        base = base.strip_suffix(".bin").unwrap_or(base);
        format!("ggml-{base}.bin")
    };
    if name.is_empty()
        || !name.starts_with("ggml-")
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err(format!("Unsupported Whisper model name: {model}"));
    }
    Ok(name)
}

#[cfg(feature = "voice")]
fn resolve_local_model_path(model: &str) -> Option<PathBuf> {
    let trimmed = model.trim();
    let expanded = crate::config::expand_home(trimmed);
    let looks_like_path = trimmed == "~"
        || trimmed.starts_with("~/")
        || trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.ends_with(".bin");
    if looks_like_path && expanded.is_file() {
        Some(expanded)
    } else {
        None
    }
}

#[cfg(feature = "voice")]
async fn download_whisper_model(
    model: &str,
    filename: &str,
    cache_dir: &Path,
) -> Result<PathBuf, String> {
    let dir = cache_dir.to_path_buf();
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|error| format!("could not create cache folder {}: {error}", dir.display()))?;
    let target = dir.join(filename);
    if tokio::fs::metadata(&target)
        .await
        .map(|meta| meta.is_file() && meta.len() > 1024)
        .unwrap_or(false)
    {
        return Ok(target);
    }
    let url = format!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}");
    let client = reqwest::Client::builder()
        .user_agent(concat!("Yantra/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| format!("HTTP client error: {error}"))?;
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|error| format!("download failed: {error}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "download failed with HTTP {} for {url}",
            response.status().as_u16()
        ));
    }
    let temp = dir.join(format!(".{filename}.part"));
    let mut file = tokio::fs::File::create(&temp)
        .await
        .map_err(|error| format!("could not create {}: {error}", temp.display()))?;
    use tokio::io::AsyncWriteExt;
    let mut stream = response.bytes_stream();
    let mut written: u64 = 0;
    while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => {
                let _ = tokio::fs::remove_file(&temp).await;
                return Err(format!("download interrupted: {error}"));
            }
        };
        if let Err(error) = file.write_all(&chunk).await {
            let _ = tokio::fs::remove_file(&temp).await;
            return Err(format!("could not write {}: {error}", temp.display()));
        }
        written += chunk.len() as u64;
    }
    if let Err(error) = file.flush().await {
        let _ = tokio::fs::remove_file(&temp).await;
        return Err(format!("could not flush {}: {error}", temp.display()));
    }
    drop(file);
    if written < 1024 {
        let _ = tokio::fs::remove_file(&temp).await;
        return Err(format!("downloaded model for {model} was unexpectedly small"));
    }
    tokio::fs::rename(&temp, &target)
        .await
        .map_err(|error| format!("could not finalize {}: {error}", target.display()))?;
    Ok(target)
}

#[async_trait]
impl VoiceLoader for DefaultVoiceLoader {
    fn available(&self) -> bool {
        cfg!(feature = "voice")
    }
    fn module_error(&self) -> Option<String> {
        if self.available() {
            None
        } else {
            Some(
                "Speech recognition is not installed. Rebuild Yantra with the `voice` feature enabled and restart."
                    .into(),
            )
        }
    }
    async fn load(
        &self,
        model: &str,
        _dtype: &str,
        cache_dir: &Path,
    ) -> AppResult<Arc<dyn Transcriber>> {
        #[cfg(feature = "voice")]
        {
            use whisper_rs::{WhisperContext, WhisperContextParameters};
            let path = if let Some(local) = resolve_local_model_path(model) {
                local
            } else {
                let filename = whisper_model_filename(model)
                    .map_err(|error| {
                        AppError::new(502, error).with_code("VOICE_MODEL_FAILED")
                    })?;
                let target = cache_dir.join(&filename);
                if tokio::fs::metadata(&target)
                    .await
                    .map(|meta| meta.is_file() && meta.len() > 1024)
                    .unwrap_or(false)
                {
                    target
                } else {
                    download_whisper_model(model, &filename, cache_dir)
                        .await
                        .map_err(|error| {
                            eprintln!("[yantra] voice model failed: {error}");
                            AppError::new(
                                502,
                                format!(
                                    "Could not load the speech model ({model}). The first use downloads it, so check your internet connection and try again."
                                ),
                            )
                            .with_code("VOICE_MODEL_FAILED")
                        })?
                }
            };
            let context = tokio::task::spawn_blocking(move || {
                whisper_rs::install_logging_hooks();
                let mut params = WhisperContextParameters::default();
                params.use_gpu(false);
                WhisperContext::new_with_params(&path, params)
            })
            .await
            .map_err(|error| {
                AppError::new(502, format!("Whisper task error: {error}"))
                    .with_code("VOICE_MODEL_FAILED")
            })?
            .map_err(|error| {
                eprintln!("[yantra] voice model failed: {error}");
                AppError::new(
                    502,
                    format!(
                        "Could not load the speech model ({model}). The first use downloads it, so check your internet connection and try again."
                    ),
                )
                .with_code("VOICE_MODEL_FAILED")
            })?;
            Ok(Arc::new(WhisperTranscriber {
                context: std::sync::Arc::new(context),
            }))
        }
        #[cfg(not(feature = "voice"))]
        {
            let _ = (model, _dtype, cache_dir);
            Err(AppError::new(
                503,
                self.module_error()
                    .unwrap_or_else(|| "Speech recognition is unavailable.".into()),
            )
            .with_code("VOICE_UNAVAILABLE"))
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceStatus {
    pub engine: &'static str,
    pub model: String,
    pub available: bool,
    pub ready: bool,
    pub loading: bool,
    pub error: Option<String>,
    pub max_seconds: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscribeResult {
    pub text: String,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silent: Option<bool>,
}

type LoadFuture = Result<Arc<dyn Transcriber>, AppError>;

struct Inner {
    pipeline: Option<Arc<dyn Transcriber>>,
    loading: bool,
    last_error: Option<AppError>,
    in_flight: Option<watch::Receiver<Option<LoadFuture>>>,
}

pub struct VoiceService {
    loader: Arc<dyn VoiceLoader>,
    pub model: String,
    dtype: String,
    language: String,
    cache_dir: PathBuf,
    inner: Arc<Mutex<Inner>>,
    queue: AsyncMutex<()>,
}

impl VoiceService {
    pub fn new(app_home: Option<&Path>, env: &std::collections::HashMap<String, String>) -> Arc<Self> {
        Self::with_loader(app_home, env, Arc::new(DefaultVoiceLoader))
    }

    pub fn with_loader(
        app_home: Option<&Path>,
        env: &std::collections::HashMap<String, String>,
        loader: Arc<dyn VoiceLoader>,
    ) -> Arc<Self> {
        let model = env
            .get("YANTRA_WHISPER_MODEL")
            .or_else(|| env.get("ABHI_WHISPER_MODEL"))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_WHISPER_MODEL)
            .to_string();
        let dtype = env
            .get("YANTRA_WHISPER_DTYPE")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("q8")
            .to_string();
        let language = env
            .get("YANTRA_WHISPER_LANGUAGE")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("en")
            .to_string();
        let cache_dir = match env
            .get("YANTRA_WHISPER_CACHE")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            Some(path) => crate::config::expand_home(path),
            None => app_home
                .map(|p| p.join("whisper"))
                .unwrap_or_else(|| {
                    std::env::current_dir()
                        .unwrap_or_else(|_| PathBuf::from("."))
                        .join("whisper")
                }),
        };
        Arc::new(Self {
            loader,
            model,
            dtype,
            language,
            cache_dir,
            inner: Arc::new(Mutex::new(Inner {
                pipeline: None,
                loading: false,
                last_error: None,
                in_flight: None,
            })),
            queue: AsyncMutex::new(()),
        })
    }

    fn module_error(&self) -> Option<String> {
        if self.loader.available() {
            None
        } else {
            self.loader
                .module_error()
                .or_else(|| Some("Speech recognition is not installed. Rebuild Yantra with the `voice` feature enabled and restart.".into()))
        }
    }

    fn spawn_load(&self) {
        let (tx, rx) = watch::channel(None);
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.pipeline.is_some() || inner.in_flight.is_some() {
                return;
            }
            inner.loading = true;
            inner.last_error = None;
            inner.in_flight = Some(rx);
        }
        let loader = self.loader.clone();
        let model = self.model.clone();
        let dtype = self.dtype.clone();
        let cache_dir = self.cache_dir.clone();
        let inner = self.inner.clone();
        tokio::spawn(async move {
            let result = loader.load(&model, &dtype, &cache_dir).await;
            let mapped: LoadFuture = match result {
                Ok(transcriber) => Ok(transcriber),
                Err(err) => Err(if err.code.is_some() {
                    err
                } else {
                    AppError::new(
                        503,
                        format!(
                            "Could not load the speech model ({}). The first use downloads it, so check your internet connection and try again.",
                            model
                        ),
                    )
                    .with_code("VOICE_MODEL_FAILED")
                }),
            };
            {
                let mut guard = inner.lock().unwrap();
                guard.loading = false;
                match &mapped {
                    Ok(t) => {
                        guard.pipeline = Some(t.clone());
                        guard.last_error = None;
                    }
                    Err(err) => {
                        guard.pipeline = None;
                        guard.last_error = Some(err.clone());
                    }
                }
                guard.in_flight = None;
            }
            let _ = tx.send(Some(mapped));
        });
    }

    async fn ensure_transcriber(&self) -> AppResult<Arc<dyn Transcriber>> {
        if !self.loader.available() {
            return Err(AppError::new(
                503,
                self.module_error().unwrap_or_else(|| "Speech recognition is not installed.".into()),
            )
            .with_code("VOICE_UNAVAILABLE"));
        }
        loop {
            let (pipeline, rx_opt) = {
                let inner = self.inner.lock().unwrap();
                (inner.pipeline.clone(), inner.in_flight.clone())
            };
            if let Some(pipeline) = pipeline {
                return Ok(pipeline);
            }
            let Some(mut rx) = rx_opt else {
                self.spawn_load();
                continue;
            };
            let outcome = loop {
                if let Some(value) = rx.borrow().clone() {
                    break value;
                }
                if rx.changed().await.is_err() {
                    break Err(AppError::new(503, "Could not load the speech model.").with_code("VOICE_MODEL_FAILED"));
                }
            };
            return match outcome {
                Ok(t) => Ok(t),
                Err(err) => {
                    if err.code.is_some() {
                        Err(err)
                    } else {
                        Err(AppError::new(
                            503,
                            format!(
                                "Could not load the speech model ({}). The first use downloads it, so check your internet connection and try again.",
                                self.model
                            ),
                        )
                        .with_code("VOICE_MODEL_FAILED"))
                    }
                }
            };
        }
    }

    pub fn status(&self) -> VoiceStatus {
        let inner = self.inner.lock().unwrap();
        let module_error = self.module_error();
        let error = inner
            .last_error
            .as_ref()
            .map(|e| e.message.clone())
            .or(module_error);
        VoiceStatus {
            engine: "whisper",
            model: self.model.clone(),
            available: self.loader.available(),
            ready: inner.pipeline.is_some(),
            loading: inner.loading,
            error,
            max_seconds: MAX_VOICE_SECONDS,
        }
    }

    pub fn warmup(&self) -> VoiceStatus {
        let should_start = {
            let inner = self.inner.lock().unwrap();
            inner.pipeline.is_none() && !inner.loading
        };
        if should_start {
            self.spawn_load();
        }
        self.status()
    }

    pub async fn transcribe(&self, buffer: &[u8]) -> AppResult<TranscribeResult> {
        let samples = parse_wav(buffer).map_err(|e| e.into_app_error())?;
        let duration_ms = (samples.len() as f64 / TARGET_SAMPLE_RATE as f64 * 1000.0).round() as u64;
        if !has_speech_energy(&samples) {
            return Ok(TranscribeResult {
                text: String::new(),
                duration_ms,
                silent: Some(true),
            });
        }
        let _guard = self.queue.lock().await;
        let transcriber = match self.ensure_transcriber().await {
            Ok(t) => t,
            Err(err) => {
                let mapped = if err.code.as_deref() == Some("VOICE_MODEL_FAILED")
                    || err.code.as_deref() == Some("VOICE_UNAVAILABLE")
                {
                    err
                } else {
                    AppError::new(
                        503,
                        format!(
                            "Could not load the speech model ({}). The first use downloads it, so check your internet connection and try again.",
                            self.model
                        ),
                    )
                    .with_code("VOICE_MODEL_FAILED")
                };
                return Err(mapped);
            }
        };
        let options = if self.model.to_lowercase().ends_with(".en") {
            TranscribeOptions::default()
        } else {
            TranscribeOptions {
                language: Some(self.language.clone()),
                task: Some("transcribe".into()),
            }
        };
        match tokio::time::timeout(
            Duration::from_secs(300),
            transcriber.transcribe(samples, options),
        )
        .await
        {
            Ok(Ok(text)) => Ok(TranscribeResult {
                text: clean_transcript(&text),
                duration_ms,
                silent: None,
            }),
            Ok(Err(_)) => Err(AppError::new(500, "Could not transcribe that recording. Try again.")
                .with_code("VOICE_TRANSCRIBE_FAILED")),
            Err(_) => Err(AppError::new(500, "Could not transcribe that recording. Try again.")
                .with_code("VOICE_TRANSCRIBE_FAILED")),
        }
    }
}
