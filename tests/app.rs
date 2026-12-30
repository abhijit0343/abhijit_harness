mod common;

use async_trait::async_trait;
use common::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;
use uuid::Uuid;
use yantra::error::{AppError, AppResult};
use yantra::pdf::find_browser;
use yantra::pdfs::create_draft;
use yantra::voice::{Transcriber, TranscribeOptions, VoiceLoader, VoiceService};

struct FixedTranscriber {
    text: String,
}

#[async_trait]
impl Transcriber for FixedTranscriber {
    async fn transcribe(&self, _samples: Vec<f32>, _options: TranscribeOptions) -> AppResult<String> {
        Ok(self.text.clone())
    }
}

struct FixedLoader {
    text: String,
    fail_message: Option<String>,
    loads: Arc<AtomicUsize>,
    gate: Option<Arc<Semaphore>>,
}

#[async_trait]
impl VoiceLoader for FixedLoader {
    async fn load(
        &self,
        _model: &str,
        _dtype: &str,
        _cache_dir: &Path,
    ) -> AppResult<Arc<dyn Transcriber>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.acquire().await.unwrap().forget();
        }
        if let Some(message) = &self.fail_message {
            return Err(AppError::new(503, message.clone()).with_code("VOICE_MODEL_FAILED"));
        }
        Ok(Arc::new(FixedTranscriber {
            text: self.text.clone(),
        }))
    }
}

fn fixed_voice(
    env: &[(&str, &str)],
    text: &str,
    fail_message: Option<&str>,
    gate: Option<Arc<Semaphore>>,
) -> (Arc<VoiceService>, Arc<AtomicUsize>) {
    let loads = Arc::new(AtomicUsize::new(0));
    let env: HashMap<String, String> = env
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let service = VoiceService::with_loader(
        None,
        &env,
        Arc::new(FixedLoader {
            text: text.to_string(),
            fail_message: fail_message.map(str::to_string),
            loads: loads.clone(),
            gate,
        }),
    );
    (service, loads)
}

fn tools_from(request: &Value) -> Vec<String> {
    request["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
        .collect()
}

fn valid_wav(seconds: f64) -> Vec<u8> {
    mono_wav(&tone(seconds, 16000), 16000)
}

#[tokio::test]
async fn http_api_static_files_status_models_and_the_initial_workspace() {
    let ctx = start_test_app(TestAppOptions::default()).await;

    let home = ctx.get("/").await;
    assert_eq!(home.status, 200);
    assert!(home.headers["content-type"].to_str().unwrap().contains("text/html"));
    assert!(home.text.contains("<title>Yantra</title>"));
    assert!(home.text.contains("id=\"modelList\""));

    let js = ctx.get("/app.js").await;
    assert_eq!(js.status, 200);
    assert!(js.headers["content-type"].to_str().unwrap().contains("javascript"));
    let css = ctx.get("/style.css").await;
    assert_eq!(css.status, 200);
    assert!(css.headers["content-type"].to_str().unwrap().contains("text/css"));
    let icon = ctx.get("/icon.svg").await;
    assert_eq!(icon.status, 200);
    assert!(icon.headers["content-type"].to_str().unwrap().contains("image/svg+xml"));
    assert_eq!(ctx.get("/favicon.ico").await.status, 200);

    let missing = ctx.get("/does-not-exist").await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.headers["content-type"].to_str().unwrap(), "text/plain; charset=utf-8");

    let api_missing = ctx.get("/api/nope").await;
    assert_eq!(api_missing.status, 404);
    assert_eq!(api_missing.data.unwrap(), json!({ "error": "Not found." }));

    let status = ctx.get("/api/status").await;
    assert_eq!(status.status, 200);
    assert_eq!(
        status.data.unwrap(),
        json!({
            "ok": true,
            "name": "Yantra",
            "version": "1.0.0",
            "ollamaUrl": ctx.fake.url,
            "workspace": { "path": ctx.ws, "name": "workspace" },
        })
    );

    let models = ctx.get("/api/models").await;
    assert_eq!(models.status, 200);
    let data = models.data.unwrap();
    assert_eq!(data["count"], 2);
    assert_eq!(data["ollamaUrl"], ctx.fake.url);
    assert_eq!(data["explicit"], true);
    let rows: Vec<Value> = data["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| {
            json!([
                model["name"],
                model["capabilities"],
                model["contextLength"],
                model["cloud"]
            ])
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            json!(["fake-tools:latest", ["completion", "tools"], 8192, false]),
            json!(["fake-chat:latest", ["completion", "thinking"], 8192, false]),
        ]
    );

    let ws = ctx.get("/api/workspace").await;
    assert_eq!(ws.status, 200);
    let data = ws.data.unwrap();
    assert_eq!(data["workspace"]["path"], ctx.ws.to_str().unwrap());
    assert_eq!(data["totalFiles"], 3);
    assert_eq!(data["truncated"], false);
    let flat = data["tree"].to_string();
    assert!(flat.contains("\"path\":\"a.txt\""));
    assert!(flat.contains("\"path\":\"sub/c.txt\""));
    assert!(data["recent"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str() == Some(ctx.ws.to_str().unwrap())));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_workspace_validation_switching_and_picker_fallback() {
    let ctx = start_test_app(TestAppOptions::default()).await;

    let empty = ctx.post_json("/api/workspace", json!({ "path": "  " })).await;
    assert_eq!(empty.status, 400);
    assert_eq!(empty.data.unwrap(), json!({ "error": "Enter a folder path." }));

    let missing = ctx
        .post_json("/api/workspace", json!({ "path": ctx.root.join("nope") }))
        .await;
    assert_eq!(missing.status, 400);
    assert!(missing.data.unwrap()["error"].as_str().unwrap().contains("Folder not found"));

    let file = ctx
        .post_json("/api/workspace", json!({ "path": ctx.ws.join("a.txt") }))
        .await;
    assert_eq!(file.status, 400);
    assert!(file.data.unwrap()["error"].as_str().unwrap().contains("Not a folder"));

    let other = ctx.root.join("other");
    fs::create_dir_all(other.join("nested")).unwrap();
    fs::write(other.join("nested").join("one.txt"), "1\n").unwrap();
    let other_real = fs::canonicalize(&other).unwrap();
    let switched = ctx
        .post_json("/api/workspace", json!({ "path": other }))
        .await;
    assert_eq!(switched.status, 200);
    let data = switched.data.unwrap();
    assert_eq!(
        data["workspace"],
        json!({ "path": other_real, "name": "other" })
    );
    assert_eq!(data["totalFiles"], 1);
    let recent = data["recent"].as_array().unwrap();
    assert_eq!(recent[0], other_real.to_str().unwrap());
    assert_eq!(recent[1], ctx.ws.to_str().unwrap());

    let status = ctx.get("/api/status").await;
    assert_eq!(status.data.unwrap()["workspace"]["path"], other_real.to_str().unwrap());

    let picked = ctx.post("/api/workspace/pick").await;
    assert_eq!(picked.status, 501);
    let data = picked.data.unwrap();
    assert_eq!(data["code"], "PICKER_UNAVAILABLE");
    assert!(data["error"].as_str().unwrap().contains("Folder picker is not available"));

    let malformed = ctx
        .request_raw(
            "POST",
            "/api/workspace",
            b"{bad json".to_vec(),
            Some("application/json"),
        )
        .await;
    assert_eq!(malformed.status, 400);
    assert_eq!(
        malformed.data.unwrap()["error"],
        "Request body is not valid JSON."
    );

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_chat_streams_tool_events_edits_a_file_and_undo_restores_it() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "replace_in_file",
                        "arguments": { "path": "a.txt", "old_text": "alpha", "new_text": "ALPHA" }
                    })],
                    Some((30, 7, 2)),
                ))
            } else {
                FakeReply::Ndjson(reply_chunks_with(
                    "Changed **alpha** to ALPHA in `a.txt`.",
                    None,
                    45,
                    11,
                    9,
                ))
            }
        })),
        ..Default::default()
    })
    .await;

    let chat = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "effort": "low",
                "files": ["a.txt"],
                "prompt": "Make alpha uppercase in a.txt",
                "history": [],
            }),
        )
        .await;
    assert_eq!(chat.status, 200);
    assert!(chat
        .headers["content-type"]
        .to_str()
        .unwrap()
        .contains("application/x-ndjson"));
    let events = parse_ndjson(&chat.text);
    let types: Vec<&str> = events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        vec!["start", "tool_start", "tool_end", "content", "done"]
    );
    let run_id = events[0]["runId"].as_str().unwrap().to_string();
    assert_eq!(run_id.len(), 36);
    assert_eq!(events[0]["type"], "start");
    assert_eq!(events[0]["runId"], run_id);
    assert_eq!(events[0]["model"], "fake-tools:latest");
    assert_eq!(events[0]["effort"], "low");
    assert!(events[0]["startedAt"].as_str().unwrap().contains('T'));
    assert_eq!(
        events[1],
        json!({
            "type": "tool_start",
            "id": "call_0_0",
            "name": "replace_in_file",
            "args": { "path": "a.txt", "old_text": "alpha", "new_text": "ALPHA" }
        })
    );
    assert_eq!(
        events[2],
        json!({
            "type": "tool_end",
            "id": "call_0_0",
            "name": "replace_in_file",
            "ok": true,
            "summary": "Replaced 1 occurrence in a.txt"
        })
    );
    assert_eq!(
        events[3],
        json!({ "type": "content", "delta": "Changed **alpha** to ALPHA in `a.txt`." })
    );
    assert_eq!(events[4]["type"], "done");
    assert_eq!(events[4]["runId"], run_id);
    assert_eq!(events[4]["changed"], json!(["a.txt"]));
    assert_eq!(events[4]["proposals"], json!([]));
    assert_eq!(
        events[4]["usage"],
        json!({ "promptTokens": 45, "outputTokens": 11, "totalDurationMs": 9 })
    );
    assert_eq!(events[4]["steps"], 2);
    assert!(events[4]["durationMs"].is_number());
    assert_eq!(fs::read_to_string(ctx.ws.join("a.txt")).unwrap(), "ALPHA\n");

    let missing = ctx.post_json("/api/undo", json!({})).await;
    assert_eq!(missing.status, 400);
    assert_eq!(missing.data.unwrap(), json!({ "error": "Missing runId." }));

    let bad = ctx.post_json("/api/undo", json!({ "runId": "bogus" })).await;
    assert_eq!(bad.status, 404);
    assert!(bad.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("No saved changes were found"));

    let undo = ctx.post_json("/api/undo", json!({ "runId": run_id })).await;
    assert_eq!(undo.status, 200);
    assert_eq!(
        undo.data.unwrap(),
        json!({ "ok": true, "files": ["a.txt"] })
    );
    assert_eq!(fs::read_to_string(ctx.ws.join("a.txt")).unwrap(), "alpha\n");

    let again = ctx.post_json("/api/undo", json!({ "runId": run_id })).await;
    assert_eq!(again.status, 409);
    let message = again.data.unwrap()["error"].as_str().unwrap().to_string();
    assert!(message.contains("already") && message.contains("undone"), "{message}");

    let apply = ctx.post_json("/api/apply", json!({ "runId": run_id })).await;
    assert_eq!(apply.status, 400);
    assert!(apply.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("no proposed changes"));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_chat_only_proposals_can_be_applied_and_undone_and_history_is_forwarded() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, _index, _reqs| {
            let chunks = {
                let mut chunks = vec![json!({
                    "message": { "role": "assistant", "thinking": "Planning the rewrite." },
                    "done": false
                })];
                chunks.push(json!({
                    "message": {
                        "role": "assistant",
                        "content": "Here is the change.\n<file path=\"b.txt\">\nbeta proposed\n</file>\nDone."
                    },
                    "done": false
                }));
                chunks.push(json!({ "done": true }));
                chunks
            };
            FakeReply::Ndjson(chunks)
        })),
        ..Default::default()
    })
    .await;

    let chat = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-chat:latest",
                "effort": "urgent",
                "files": ["b.txt"],
                "prompt": "Rewrite b.txt",
                "history": [
                    { "role": "user", "content": "Hello" },
                    { "role": "assistant", "content": "Hi there" },
                    { "role": "system", "content": "should be dropped" },
                    { "role": "assistant", "content": 123 }
                ]
            }),
        )
        .await;
    assert_eq!(chat.status, 200);
    let events = parse_ndjson(&chat.text);
    let run_id = events[0]["runId"].as_str().unwrap().to_string();
    assert_eq!(events[0]["effort"], "medium");
    let types: Vec<&str> = events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        vec!["start", "thinking", "content", "proposal", "done"]
    );
    assert_eq!(
        events[1],
        json!({ "type": "thinking", "delta": "Planning the rewrite." })
    );
    assert!(events[2]["delta"]
        .as_str()
        .unwrap()
        .contains("<file path=\"b.txt\">"));
    assert_eq!(
        events[3],
        json!({
            "type": "proposal",
            "runId": run_id,
            "files": [{ "path": "b.txt", "lines": 1, "chars": 13 }]
        })
    );
    assert_eq!(
        events[4]["proposals"],
        json!([{ "path": "b.txt", "lines": 1, "chars": 13 }])
    );
    assert_eq!(events[4]["changed"], json!([]));

    assert_eq!(ctx.fake.requests.lock().unwrap().len(), 1);
    let payload = ctx.fake.recorded()[0].clone();
    assert_eq!(payload["think"], true);
    assert!(payload.get("tools").is_none());
    let roles: Vec<&str> = payload["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
    assert_eq!(
        payload["messages"][1],
        json!({ "role": "user", "content": "Hello" })
    );
    assert_eq!(
        payload["messages"][2],
        json!({ "role": "assistant", "content": "Hi there" })
    );
    assert_eq!(
        payload["messages"][3],
        json!({ "role": "user", "content": "Rewrite b.txt" })
    );
    assert!(payload["messages"][0]["content"]
        .as_str()
        .unwrap()
        .contains("<attached_files>"));
    assert_eq!(fs::read_to_string(ctx.ws.join("b.txt")).unwrap(), "beta\n");

    let applied = ctx.post_json("/api/apply", json!({ "runId": run_id })).await;
    assert_eq!(applied.status, 200);
    assert_eq!(
        applied.data.unwrap(),
        json!({ "ok": true, "files": ["b.txt"] })
    );
    assert_eq!(
        fs::read_to_string(ctx.ws.join("b.txt")).unwrap(),
        "beta proposed"
    );

    let twice = ctx.post_json("/api/apply", json!({ "runId": run_id })).await;
    assert_eq!(twice.status, 400);
    let message = twice.data.unwrap()["error"].as_str().unwrap().to_string();
    assert!(message.contains("already") && message.contains("applied"), "{message}");

    let undone = ctx.post_json("/api/undo", json!({ "runId": run_id })).await;
    assert_eq!(undone.status, 200);
    assert_eq!(
        undone.data.unwrap(),
        json!({ "ok": true, "files": ["b.txt"] })
    );
    assert_eq!(fs::read_to_string(ctx.ws.join("b.txt")).unwrap(), "beta\n");

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_chat_validation_and_ollama_errors_are_reported_cleanly() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|body, _index, _reqs| {
            let last = body["messages"].as_array().unwrap().last().unwrap();
            if last["content"]
                .as_str()
                .unwrap_or("")
                .contains("TRIGGER_402")
            {
                return FakeReply::Json(
                    402,
                    json!({ "error": "Add usage credits to your Ollama account to use this cloud model." }),
                );
            }
            FakeReply::Ndjson(reply_chunks("noop"))
        })),
        ..Default::default()
    })
    .await;

    let no_model = ctx.post_json("/api/chat", json!({ "prompt": "hi" })).await;
    assert_eq!(no_model.status, 400);
    assert_eq!(no_model.data.unwrap()["error"], "Select a model first.");

    let no_prompt = ctx
        .post_json(
            "/api/chat",
            json!({ "model": "fake-chat:latest", "prompt": "   " }),
        )
        .await;
    assert_eq!(no_prompt.status, 400);
    assert_eq!(no_prompt.data.unwrap()["error"], "Type a prompt first.");

    let too_long = ctx
        .post_json(
            "/api/chat",
            json!({ "model": "fake-chat:latest", "prompt": "x".repeat(20001) }),
        )
        .await;
    assert_eq!(too_long.status, 413);
    assert!(too_long.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));

    let unknown = ctx
        .post_json(
            "/api/chat",
            json!({ "model": "not-installed:latest", "prompt": "hi" }),
        )
        .await;
    assert_eq!(unknown.status, 400);
    assert!(unknown.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("not available in Ollama"));

    let not_object = ctx
        .request_raw("POST", "/api/chat", b"[]".to_vec(), Some("application/json"))
        .await;
    assert_eq!(not_object.status, 400);
    assert_eq!(
        not_object.data.unwrap()["error"],
        "Request body must be a JSON object."
    );

    let failed = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-chat:latest",
                "effort": "low",
                "files": [],
                "prompt": "TRIGGER_402",
                "history": []
            }),
        )
        .await;
    assert_eq!(failed.status, 200);
    assert!(failed
        .headers["content-type"]
        .to_str()
        .unwrap()
        .contains("application/x-ndjson"));
    let events = parse_ndjson(&failed.text);
    let types: Vec<&str> = events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect();
    assert_eq!(types, vec!["start", "error"]);
    assert_eq!(events[1]["runId"], events[0]["runId"]);
    assert_eq!(
        events[1]["message"],
        "Add usage credits to your Ollama account to use this cloud model."
    );
    assert_eq!(events[1]["changed"], json!([]));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_pdf_previews_stay_drafts_until_downloaded_then_can_be_undone_and_discarding_deletes_them() {
    if find_browser(&HashMap::new()).unwrap().is_none() {
        eprintln!("skipping: Chrome/Chromium is not available");
        return;
    }
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks("# Notes\n\nBody text for the PDF.\n"))
        })),
        ..Default::default()
    })
    .await;

    let chat = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-chat:latest",
                "effort": "low",
                "files": [],
                "prompt": "Make a PDF called notes.pdf",
                "history": []
            }),
        )
        .await;
    assert_eq!(chat.status, 200);
    let events = parse_ndjson(&chat.text);
    let pdf_event = events
        .iter()
        .find(|event| event["type"] == "pdf")
        .expect("expected a pdf event");
    assert_eq!(pdf_event["pdf"]["path"], "notes.pdf");
    assert_eq!(pdf_event["pdf"]["name"], "notes.pdf");
    let done = events
        .iter()
        .find(|event| event["type"] == "done")
        .unwrap();
    assert_eq!(done["pdfs"].as_array().unwrap().len(), 1);
    assert_eq!(done["pdfs"][0]["id"], pdf_event["pdf"]["id"]);
    assert_eq!(done["changed"], json!([]));
    let pdf_id = pdf_event["pdf"]["id"].as_str().unwrap().to_string();
    let run_id = done["runId"].as_str().unwrap().to_string();

    let pdf_path = ctx.ws.join("notes.pdf");
    assert!(!pdf_path.exists());

    let preview = ctx.get(&format!("/api/pdf/{pdf_id}")).await;
    assert_eq!(preview.status, 200);
    assert_eq!(preview.headers["content-type"], "application/pdf");
    assert_eq!(
        preview.headers["content-disposition"],
        "inline; filename=\"notes.pdf\""
    );
    assert!(preview.text.starts_with("%PDF-"));

    let saved = ctx.post(&format!("/api/pdf/{pdf_id}/save")).await;
    assert_eq!(saved.status, 200);
    let data = saved.data.unwrap();
    assert_eq!(data["ok"], true);
    assert_eq!(data["path"], "notes.pdf");
    assert_eq!(data["workspace"], ctx.ws.to_str().unwrap());
    assert_eq!(data["runId"], run_id);
    let saved_bytes = fs::read(&pdf_path).unwrap();
    assert!(saved_bytes.starts_with(b"%PDF-"));
    assert_eq!(saved_bytes.len() as u64, data["size"].as_u64().unwrap());

    let undo = ctx.post_json("/api/undo", json!({ "runId": run_id })).await;
    assert_eq!(undo.status, 200);
    assert_eq!(
        undo.data.unwrap(),
        json!({ "ok": true, "files": ["notes.pdf"] })
    );
    assert!(!pdf_path.exists());

    let discarded = ctx.post(&format!("/api/pdf/{pdf_id}/discard")).await;
    assert_eq!(discarded.status, 200);
    assert_eq!(discarded.data.unwrap(), json!({ "ok": true }));
    assert_eq!(ctx.get(&format!("/api/pdf/{pdf_id}")).await.status, 404);
    let again = ctx.post(&format!("/api/pdf/{pdf_id}/discard")).await;
    assert_eq!(again.status, 404);
    assert!(again.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("no longer available"));
    assert_eq!(ctx.get("/api/pdf/not-a-draft").await.status, 404);
    assert!(!pdf_path.exists());

    ctx.cleanup().await;
}


async fn post_review(ctx: &TestApp, prompt: &str, pdf_id: Option<&str>) -> TestResponse {
    let mut body = json!({ "model": "fake-tools:latest", "prompt": prompt });
    if let Some(pdf_id) = pdf_id {
        body["pdfId"] = Value::String(pdf_id.to_string());
    }
    ctx.post_json("/api/chat", body).await
}

#[tokio::test]
async fn pdf_review_reads_an_unsaved_draft_in_independent_read_only_calls_without_exporting_feedback() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks("OK: immutable strings."))
        })),
        ..Default::default()
    })
    .await;

    let draft = create_draft(
        &ctx.app_home,
        &Uuid::new_v4().to_string(),
        ctx.ws.to_str().unwrap(),
        "java-strings-guide.pdf",
        "Java Strings Guide",
        b"draft",
        "# Java\nStrings are immutable.",
    )
    .unwrap();

    let events = post_review(
        &ctx,
        "Okay, now use 5 agents to review the PDF and make the 5 agents give a reply that whether the PDF is okay or not.",
        Some(&draft.id),
    )
    .await;
    let events = parse_ndjson(&events.text);
    let requests = ctx.fake.recorded();
    assert_eq!(requests.len(), 5);
    let system_contents: std::collections::HashSet<&str> = requests
        .iter()
        .map(|req| req["messages"][0]["content"].as_str().unwrap())
        .collect();
    assert_eq!(system_contents.len(), 5);
    for req in &requests {
        assert!(req.get("tools").is_none());
        assert!(req["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("Strings are immutable"));
        assert_eq!(req["messages"].as_array().unwrap().len(), 2);
    }
    assert_eq!(
        events.iter().filter(|event| event["type"] == "pdf").count(),
        0
    );
    let done = events.last().unwrap();
    assert_eq!(done["changed"], json!([]));

    let by_name = parse_ndjson(
        &post_review(&ctx, "Review java-strings-guide.pdf", None)
            .await
            .text,
    );
    assert_eq!(by_name.last().unwrap()["type"], "done");

    yantra::pdfs::delete_draft(&ctx.app_home, &draft.id).unwrap();
    let missing = parse_ndjson(
        &post_review(&ctx, "Review the PDF", Some(&draft.id))
            .await
            .text,
    );
    assert_eq!(missing.last().unwrap()["type"], "error");
    assert_eq!(ctx.fake.recorded().len(), 6);

    ctx.cleanup().await;
}

#[tokio::test]
async fn agent_requests_share_selected_text_but_never_other_agents_answers_or_unrelated_previews() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, index, _reqs| {
            FakeReply::Ndjson(reply_chunks(&format!("Answer {index}")))
        })),
        ..Default::default()
    })
    .await;

    let chat = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "files": ["a.txt"],
                "pdfId": "unrelated",
                "prompt": "Use three independent agents to review this file."
            }),
        )
        .await;
    let events = parse_ndjson(&chat.text);
    assert_eq!(events.last().unwrap()["type"], "done");
    let requests = ctx.fake.recorded();
    assert_eq!(requests.len(), 3);
    let output: String = events
        .iter()
        .filter(|event| event["type"] == "content")
        .map(|event| event["delta"].as_str().unwrap())
        .collect();
    for (index, req) in requests.iter().enumerate() {
        assert!(req.get("tools").is_none());
        assert!(req["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("alpha"));
        let messages = req["messages"].to_string();
        assert!(!messages.contains(&format!("Answer {index}")));
        assert!(!messages.contains("beta"));
        assert!(output.contains(&format!("Answer {index}")));
    }

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_voice_status_warmup_and_local_transcription_endpoints() {
    let (service, _loads) = fixed_voice(
        &[("YANTRA_WHISPER_MODEL", "fake-whisper")],
        "heard: RIFF-audio",
        None,
        None,
    );
    let ctx = start_test_app(TestAppOptions {
        voice: Some(service),
        env: vec![("YANTRA_WHISPER_MODEL".into(), "fake-whisper".into())],
        ..Default::default()
    })
    .await;

    let status = ctx.get("/api/voice/status").await;
    assert_eq!(status.status, 200);
    let data = status.data.unwrap();
    assert_eq!(data["available"], true);
    assert_eq!(data["model"], "fake-whisper");

    let warmup = ctx.post("/api/voice/warmup").await;
    assert_eq!(warmup.status, 200);
    let data = warmup.data.unwrap();
    assert_eq!(data["available"], true);
    assert_eq!(data["ready"].as_bool().unwrap() || data["loading"].as_bool().unwrap(), true);

    let audio = valid_wav(0.25);
    let transcribed = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe",
            audio.clone(),
            Some("audio/wav"),
        )
        .await;
    assert_eq!(transcribed.status, 200);
    assert_eq!(
        transcribed.data.unwrap(),
        json!({ "text": "heard: RIFF-audio", "durationMs": 250 })
    );

    let wrong_type = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe",
            audio.clone(),
            Some("text/plain"),
        )
        .await;
    assert_eq!(wrong_type.status, 415);
    assert!(wrong_type.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("audio/wav"));

    let empty = ctx
        .request_raw("POST", "/api/voice/transcribe", Vec::new(), Some("audio/wav"))
        .await;
    assert_eq!(empty.status, 400);
    assert!(empty.data.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("No audio was received"));

    ctx.cleanup().await;

    let (failing, _) = fixed_voice(
        &[("YANTRA_WHISPER_MODEL", "fake-whisper")],
        "",
        Some("The speech model could not load."),
        None,
    );
    let failed_ctx = start_test_app(TestAppOptions {
        voice: Some(failing),
        env: vec![("YANTRA_WHISPER_MODEL".into(), "fake-whisper".into())],
        ..Default::default()
    })
    .await;
    let failed = failed_ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe",
            valid_wav(0.25),
            Some("audio/wav"),
        )
        .await;
    assert_eq!(failed.status, 503);
    let data = failed.data.unwrap();
    assert_eq!(data["error"], "The speech model could not load.");
    assert_eq!(data["code"], "VOICE_MODEL_FAILED");
    failed_ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_chat_enables_web_tools_only_when_the_web_flag_is_true() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks("ok"))
        })),
        ..Default::default()
    })
    .await;

    let with_web = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "effort": "low",
                "prompt": "Search the web for news",
                "files": [],
                "web": true
            }),
        )
        .await;
    assert_eq!(with_web.status, 200);
    assert_eq!(ctx.fake.recorded().len(), 1);
    assert_eq!(
        tools_from(&ctx.fake.recorded()[0]),
        vec![
            "read_file",
            "replace_in_file",
            "write_file",
            "list_directory",
            "create_directory",
            "delete_file",
            "move_file",
            "create_pdf",
            "web_search",
            "web_fetch"
        ]
    );
    assert!(ctx.fake.recorded()[0]["messages"][0]["content"]
        .as_str()
        .unwrap()
        .contains("Web access is enabled"));

    let without_web = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "effort": "low",
                "prompt": "Search the web for news",
                "files": []
            }),
        )
        .await;
    assert_eq!(without_web.status, 200);
    let requests = ctx.fake.recorded();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        tools_from(&requests[1]),
        vec![
            "read_file",
            "replace_in_file",
            "write_file",
            "list_directory",
            "create_directory",
            "delete_file",
            "move_file",
            "create_pdf"
        ]
    );
    let system = requests[1]["messages"][0]["content"].as_str().unwrap();
    assert!(!system.contains("Web access is enabled"));
    assert!(!system.contains("web_search"));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_chat_enables_terminal_tools_only_when_the_terminal_flag_is_true() {
    let ctx = start_test_app(TestAppOptions {
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks("ok"))
        })),
        ..Default::default()
    })
    .await;

    let with_terminal = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "effort": "low",
                "prompt": "Run npm test",
                "files": [],
                "terminal": true
            }),
        )
        .await;
    assert_eq!(with_terminal.status, 200);
    assert_eq!(ctx.fake.recorded().len(), 1);
    assert_eq!(
        tools_from(&ctx.fake.recorded()[0]),
        vec![
            "read_file",
            "replace_in_file",
            "write_file",
            "list_directory",
            "create_directory",
            "delete_file",
            "move_file",
            "create_pdf",
            "run_command"
        ]
    );
    assert!(ctx.fake.recorded()[0]["messages"][0]["content"]
        .as_str()
        .unwrap()
        .contains("Terminal access is enabled"));

    let without_terminal = ctx
        .post_json(
            "/api/chat",
            json!({
                "model": "fake-tools:latest",
                "effort": "low",
                "prompt": "Run npm test",
                "files": []
            }),
        )
        .await;
    assert_eq!(without_terminal.status, 200);
    let requests = ctx.fake.recorded();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        tools_from(&requests[1]),
        vec![
            "read_file",
            "replace_in_file",
            "write_file",
            "list_directory",
            "create_directory",
            "delete_file",
            "move_file",
            "create_pdf"
        ]
    );
    let system = requests[1]["messages"][0]["content"].as_str().unwrap();
    assert!(!system.contains("Terminal access is enabled"));
    assert!(!system.contains("run_command"));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_voice_transcription_can_be_cleaned_up_by_an_ollama_parser_model() {
    let parser_fails = Arc::new(AtomicBool::new(false));
    let parser_fails_for_handler = parser_fails.clone();
    let (service, _) = fixed_voice(
        &[("YANTRA_WHISPER_MODEL", "fake-whisper")],
        "um so like make a pdf about java strings",
        None,
        None,
    );
    let ctx = start_test_app(TestAppOptions {
        voice: Some(service),
        env: vec![("YANTRA_WHISPER_MODEL".into(), "fake-whisper".into())],
        chat: Some(Arc::new(move |body, _index, _reqs| {
            if body["stream"] == false {
                if parser_fails_for_handler.load(Ordering::SeqCst) {
                    return FakeReply::Json(500, json!({ "error": "parser crashed" }));
                }
                return FakeReply::Json(
                    200,
                    json!({
                        "message": {
                            "role": "assistant",
                            "content": "\"Make a PDF about Java strings.\""
                        },
                        "done": true
                    }),
                );
            }
            FakeReply::Ndjson(reply_chunks("ok"))
        })),
        ..Default::default()
    })
    .await;

    let audio = valid_wav(0.3);
    let cleaned = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe?parse=1&model=fake-tools:latest",
            audio.clone(),
            Some("audio/wav"),
        )
        .await;
    assert_eq!(cleaned.status, 200);
    assert_eq!(
        cleaned.data.unwrap(),
        json!({
            "text": "Make a PDF about Java strings.",
            "durationMs": 300,
            "rawText": "um so like make a pdf about java strings",
            "parsed": true,
            "parserModel": "fake-tools:latest"
        })
    );
    let requests = ctx.fake.recorded();
    assert_eq!(requests.len(), 1);
    let parser_request = &requests[0];
    assert_eq!(parser_request["model"], "fake-tools:latest");
    assert_eq!(parser_request["stream"], false);
    let roles: Vec<&str> = parser_request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    assert!(parser_request["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("\"\"\"\num so like make a pdf about java strings\n\"\"\""));
    assert!(parser_request.get("think").is_none());

    let thinking_model = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe?parse=1&model=fake-chat:latest",
            audio.clone(),
            Some("audio/wav"),
        )
        .await;
    assert_eq!(thinking_model.status, 200);
    assert_eq!(thinking_model.data.unwrap()["parsed"], true);
    assert_eq!(ctx.fake.recorded()[1]["think"], false);

    parser_fails.store(true, Ordering::SeqCst);
    let failed_parser = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe?parse=1&model=fake-tools:latest",
            audio.clone(),
            Some("audio/wav"),
        )
        .await;
    assert_eq!(failed_parser.status, 200);
    let data = failed_parser.data.unwrap();
    assert_eq!(data["text"], "um so like make a pdf about java strings");
    assert_eq!(data["parsed"], false);
    assert!(data["parseError"].as_str().unwrap().contains("parser crashed"));

    let missing_parser = ctx
        .request_raw(
            "POST",
            "/api/voice/transcribe?parse=1&model=missing:latest",
            audio,
            Some("audio/wav"),
        )
        .await;
    assert_eq!(missing_parser.status, 200);
    let data = missing_parser.data.unwrap();
    assert_eq!(data["text"], "um so like make a pdf about java strings");
    assert_eq!(data["parsed"], false);
    assert!(data["parseError"].as_str().unwrap().contains("not available"));

    ctx.cleanup().await;
}

#[tokio::test]
async fn http_api_pulling_a_model_streams_progress_refreshes_models_and_rejects_bad_names() {
    let pull_handler: PullHandler = Arc::new(|body, _index, models| {
        let name = body["model"].as_str().unwrap().to_string();
        models
            .lock()
            .unwrap()
            .push(fake_model_params(&name, &["completion", "tools"], "2B"));
        FakeReply::Ndjson(vec![
            json!({ "status": "pulling manifest" }),
            json!({
                "status": "pulling abc",
                "digest": "sha256:abc",
                "completed": 50,
                "total": 100
            }),
            json!({ "status": "success" }),
        ])
    });
    let ctx = start_test_app(TestAppOptions {
        pull: Some(pull_handler),
        ..Default::default()
    })
    .await;

    let response = ctx
        .post_json("/api/models/pull", json!({ "model": "new-model:7b" }))
        .await;
    assert_eq!(response.status, 200);
    assert!(response
        .headers["content-type"]
        .to_str()
        .unwrap()
        .contains("application/x-ndjson"));
    let events = parse_ndjson(&response.text);
    let pull_requests: Vec<Value> = ctx
        .fake
        .recorded()
        .into_iter()
        .filter(|req| req["model"] == "new-model:7b")
        .collect();
    assert_eq!(pull_requests.len(), 1);
    assert_eq!(events[0]["type"], "progress");
    assert_eq!(events[0]["status"], "pulling manifest");
    assert_eq!(events[1]["completed"], 50);
    assert_eq!(events[1]["total"], 100);
    let last = events.last().unwrap();
    assert_eq!(last["type"], "done");
    assert_eq!(last["model"], "new-model:7b");

    let refreshed = ctx.get("/api/models?refresh=1").await;
    assert!(refreshed.data.unwrap()["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|model| model["name"] == "new-model:7b"));

    let empty = ctx
        .post_json("/api/models/pull", json!({ "model": "  " }))
        .await;
    assert_eq!(empty.status, 400);
    let spaced = ctx
        .post_json("/api/models/pull", json!({ "model": "bad name" }))
        .await;
    assert_eq!(spaced.status, 400);
    let rejected = ctx
        .post_json("/api/models/pull", json!({ "model": "bad\nname" }))
        .await;
    assert_eq!(rejected.status, 400);

    ctx.cleanup().await;
}
