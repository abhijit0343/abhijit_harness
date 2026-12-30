mod common;

use async_trait::async_trait;
use common::{env_map, make_wav, mono_wav, tone};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::Semaphore;
use yantra::error::{AppError, AppResult};
use yantra::voice::*;

struct RecordingTranscriber {
    calls: Arc<Mutex<Vec<(usize, TranscribeOptions)>>>,
    text: String,
}

#[async_trait]
impl Transcriber for RecordingTranscriber {
    async fn transcribe(&self, samples: Vec<f32>, options: TranscribeOptions) -> AppResult<String> {
        self.calls.lock().unwrap().push((samples.len(), options));
        Ok(self.text.clone())
    }
}

struct MockLoader {
    loads: Arc<AtomicUsize>,
    calls: Arc<Mutex<Vec<(usize, TranscribeOptions)>>>,
    fail_attempts: AtomicUsize,
    text: String,
    gate: Option<Arc<Semaphore>>,
    expected_model: Option<String>,
}

#[async_trait]
impl VoiceLoader for MockLoader {
    async fn load(
        &self,
        model: &str,
        _dtype: &str,
        _cache_dir: &Path,
    ) -> AppResult<Arc<dyn Transcriber>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if let Some(expected) = &self.expected_model {
            assert_eq!(model, expected);
        }
        if let Some(gate) = &self.gate {
            gate.acquire().await.unwrap().forget();
        }
        if self.fail_attempts.load(Ordering::SeqCst) > 0 {
            self.fail_attempts.fetch_sub(1, Ordering::SeqCst);
            return Err(AppError::new(500, "network down"));
        }
        Ok(Arc::new(RecordingTranscriber {
            calls: self.calls.clone(),
            text: self.text.clone(),
        }))
    }
}

fn build_service(
    env: &[(&str, &str)],
    text: &str,
    fail_attempts: usize,
) -> (Arc<VoiceService>, Arc<AtomicUsize>, Arc<Mutex<Vec<(usize, TranscribeOptions)>>>) {
    let loads = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let loader = Arc::new(MockLoader {
        loads: loads.clone(),
        calls: calls.clone(),
        fail_attempts: AtomicUsize::new(fail_attempts),
        text: text.to_string(),
        gate: None,
        expected_model: None,
    });
    let service = VoiceService::with_loader(
        Some(Path::new("/tmp/yantra-voice-test")),
        &env_map(env),
        loader,
    );
    (service, loads, calls)
}

#[test]
fn parse_wav_decodes_mono_stereo_pcm_and_float_recordings_to_16khz_mono() {
    let mono = parse_wav(&mono_wav(&[0.0, 0.5, -0.5, 1.0], 16000)).unwrap();
    assert_eq!(mono.len(), 4);
    assert!((mono[1] - 0.5).abs() < 0.001);
    assert!((mono[2] + 0.5).abs() < 0.001);
    assert!((mono[3] - 1.0).abs() < 0.001);

    let stereo = parse_wav(&make_wav(
        &[vec![0.5, -0.5], vec![1.0, 0.0]],
        16000,
        2,
        false,
    ))
    .unwrap();
    assert_eq!(stereo.len(), 2);
    assert!(stereo[0].abs() < 0.001);
    assert!((stereo[1] - 0.5).abs() < 0.001);

    let float = parse_wav(&make_wav(
        &[vec![0.25], vec![-0.25]],
        16000,
        1,
        true,
    ))
    .unwrap();
    assert_eq!(float, vec![0.25, -0.25]);

    let hi_rate = parse_wav(&mono_wav(&tone(0.1, 32000), 32000)).unwrap();
    assert_eq!(hi_rate.len(), 1600);
    assert!(has_speech_energy(&hi_rate));
}

#[test]
fn parse_wav_rejects_invalid_empty_and_overly_long_recordings() {
    let err = parse_wav(b"not a wav file").unwrap_err();
    assert!(err.message.contains("not a valid WAV"));
    let empty = parse_wav(&make_wav(&[], 16000, 1, false)).unwrap_err();
    assert!(empty.message.contains("empty"));
    let long_frames = vec![0.0f32; (MAX_VOICE_SECONDS + 5) * 8000];
    let too_long = parse_wav(&mono_wav(&long_frames, 8000)).unwrap_err();
    assert!(too_long.message.contains("too long"));
    assert_eq!(too_long.status, 413);
    assert_eq!(too_long.code, "VOICE_TOO_LONG");
}

#[test]
fn silence_detection_and_transcript_cleanup() {
    let silence = parse_wav(&mono_wav(&vec![0.0; 1600], 16000)).unwrap();
    assert!(!has_speech_energy(&silence));
    let speech = parse_wav(&mono_wav(&tone(0.1, 16000), 16000)).unwrap();
    assert!(has_speech_energy(&speech));
    assert_eq!(clean_transcript("  [Music] hello   world.  "), "hello world.");
    assert_eq!(clean_transcript("... hi there"), "hi there");
}

#[tokio::test]
async fn voice_service_skips_silence_runs_whisper_with_right_options_and_reports_readiness() {
    let (service, loads, calls) = build_service(
        &[("YANTRA_WHISPER_MODEL", "Xenova/whisper-tiny.en")],
        "  make a PDF about strings in java  ",
        0,
    );
    let before = service.status();
    assert!(before.available);
    assert!(!before.ready);
    assert_eq!(before.model, "Xenova/whisper-tiny.en");

    let silent = service
        .transcribe(&mono_wav(&vec![0.0; 1600], 16000))
        .await
        .unwrap();
    assert_eq!(silent.text, "");
    assert_eq!(silent.silent, Some(true));
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    assert!(calls.lock().unwrap().is_empty());

    let result = service.transcribe(&mono_wav(&tone(0.2, 16000), 16000)).await.unwrap();
    assert_eq!(result.text, "make a PDF about strings in java");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, 3200);
        assert!(calls[0].1.language.is_none());
        assert!(calls[0].1.task.is_none());
    }
    assert!(service.status().ready);

    service.transcribe(&mono_wav(&tone(0.1, 16000), 16000)).await.unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert_eq!(calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn multilingual_models_get_language_and_task_options_and_load_failures_surface_cleanly() {
    let (service, _, calls) = build_service(
        &[
            ("YANTRA_WHISPER_MODEL", "Xenova/whisper-base"),
            ("YANTRA_WHISPER_LANGUAGE", "hi"),
        ],
        "नमस्ते",
        0,
    );
    let hindi = service.transcribe(&mono_wav(&tone(0.1, 16000), 16000)).await.unwrap();
    assert_eq!(hindi.text, "नमस्ते");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls[0].1.language.as_deref(), Some("hi"));
        assert_eq!(calls[0].1.task.as_deref(), Some("transcribe"));
    }

    let (failing, attempts, _) = build_service(&[], "recovered", 1);
    let failed_status = failing.status();
    assert!(failed_status.available);
    let err = failing
        .transcribe(&mono_wav(&tone(0.1, 16000), 16000))
        .await
        .unwrap_err();
    assert!(err.message.contains("Could not load the speech model"));
    assert_eq!(err.status, 503);
    assert_eq!(err.code.as_deref(), Some("VOICE_MODEL_FAILED"));
    let status = failing.status();
    assert!(status
        .error
        .as_deref()
        .unwrap_or("")
        .to_lowercase()
        .contains("check your internet connection"));
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
    let recovered = failing
        .transcribe(&mono_wav(&tone(0.1, 16000), 16000))
        .await
        .unwrap();
    assert_eq!(recovered.text, "recovered");
    assert!(failing.status().ready);
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn warmup_starts_loading_once_and_shares_the_in_flight_load() {
    let loads = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let gate = Arc::new(Semaphore::new(0));
    let loader = Arc::new(MockLoader {
        loads: loads.clone(),
        calls,
        fail_attempts: AtomicUsize::new(0),
        text: "warmed up".into(),
        gate: Some(gate.clone()),
        expected_model: None,
    });
    let service = VoiceService::with_loader(
        Some(Path::new("/tmp/yantra-voice-test")),
        &env_map(&[]),
        loader,
    );

    let first = service.warmup();
    assert!(first.loading);
    assert!(!first.ready);
    let second = service.warmup();
    assert!(second.loading);
    tokio::task::yield_now().await;
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    gate.add_permits(1);
    let result = service.transcribe(&mono_wav(&tone(0.1, 16000), 16000)).await.unwrap();
    assert_eq!(result.text, "warmed up");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    let status = service.status();
    assert!(status.ready);
    assert!(!status.loading);
}

#[test]
fn whisper_model_names_map_to_ggml_file_names_and_reject_unsafe_names() {
    assert_eq!(whisper_model_filename("Xenova/whisper-base.en").unwrap(), "ggml-base.en.bin");
    assert_eq!(whisper_model_filename("whisper-tiny").unwrap(), "ggml-tiny.bin");
    assert_eq!(whisper_model_filename("large-v3-turbo").unwrap(), "ggml-large-v3-turbo.bin");
    assert_eq!(whisper_model_filename("ggml-small.bin").unwrap(), "ggml-small.bin");
    assert!(whisper_model_filename("").is_err());
    assert!(whisper_model_filename("../escape").is_err());
    assert!(whisper_model_filename("bad name").is_err());
}

#[allow(dead_code)]
fn _unused(_: PathBuf) {}
