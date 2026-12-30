mod common;

use common::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use yantra::agent::*;
use yantra::error::AppResult;
use yantra::ollama::ModelInfo;
use yantra::pdf::find_browser;
use yantra::workspace::{apply_proposals, read_run_manifest, restore_run, LoadedFile};

struct Workspace {
    root: PathBuf,
    app_home: PathBuf,
}

impl Workspace {
    fn new(files: &[(&str, &str)]) -> Self {
        let root = temp_dir("yantra-agent-ws-");
        let app_home = temp_dir("yantra-agent-home-");
        for (rel, content) in files {
            write_file(&root, rel, content);
        }
        Self { root, app_home }
    }
    fn cleanup(self) {
        let _ = fs::remove_dir_all(&self.root);
        let _ = fs::remove_dir_all(&self.app_home);
    }
}

struct RunOut {
    result: AppResult<AgentResult>,
    events: Vec<Value>,
    run_id: String,
}

async fn run_default(
    base_url: &str,
    model: &ModelInfo,
    effort: &str,
    ws: &Workspace,
    files: &[&str],
    prompt: &str,
    web: bool,
    terminal: bool,
) -> RunOut {
    run_full(
        base_url,
        model,
        effort,
        ws,
        files,
        prompt,
        web,
        terminal,
        None,
        Vec::new(),
        None,
        CancellationToken::new(),
    )
    .await
}

async fn run_full(
    base_url: &str,
    model: &ModelInfo,
    effort: &str,
    ws: &Workspace,
    files: &[&str],
    prompt: &str,
    web: bool,
    terminal: bool,
    num_ctx: Option<Value>,
    history: Vec<HistoryTurn>,
    pdf_id: Option<String>,
    cancel: CancellationToken,
) -> RunOut {
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let effort_val = Value::String(effort.to_string());
    let run_id = Uuid::new_v4().to_string();
    let state = Arc::new(Mutex::new(RunState::default()));
    let env = HashMap::new();
    let files_vec: Vec<String> = files.iter().map(|s| s.to_string()).collect();
    let result = run_agent(RunAgentArgs {
        base_url,
        model,
        effort_input: Some(&effort_val),
        workspace: ws.root.to_str().unwrap(),
        files: files_vec,
        prompt,
        pdf_id,
        history,
        web,
        terminal,
        num_ctx_input: num_ctx.as_ref(),
        on_event: tx,
        cancel,
        app_home: &ws.app_home,
        run_id: run_id.clone(),
        state,
        env: &env,
    })
    .await;
    let mut events = Vec::new();
    while let Ok(event) = rx.try_recv() {
        events.push(event);
    }
    RunOut {
        result,
        events,
        run_id,
    }
}

async fn run_with_cancel(
    base_url: &str,
    model: &ModelInfo,
    ws: &Workspace,
    prompt: &str,
    cancel: CancellationToken,
    on_event: impl Fn(&Value, &CancellationToken) + Send + Sync + 'static,
) -> (AppResult<AgentResult>, Vec<Value>, String) {
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let events_clone = events.clone();
    let cancel_clone = cancel.clone();
    let observer = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            on_event(&event, &cancel_clone);
            events_clone.lock().unwrap().push(event);
        }
    });
    let run_id = Uuid::new_v4().to_string();
    let state = Arc::new(Mutex::new(RunState::default()));
    let env = HashMap::new();
    let effort_val = json!("low");
    let result = run_agent(RunAgentArgs {
        base_url,
        model,
        effort_input: Some(&effort_val),
        workspace: ws.root.to_str().unwrap(),
        files: Vec::new(),
        prompt,
        pdf_id: None,
        history: Vec::new(),
        web: false,
        terminal: false,
        num_ctx_input: None,
        on_event: tx,
        cancel,
        app_home: &ws.app_home,
        run_id: run_id.clone(),
        state,
        env: &env,
    })
    .await;
    observer.await.unwrap();
    let events = events.lock().unwrap().clone();
    (result, events, run_id)
}

#[test]
fn effort_parsing_context_sizing_and_token_estimates() {
    assert_eq!(parse_effort(Some(&json!("low"))).key, "low");
    assert_eq!(parse_effort(Some(&json!("HIGH"))).key, "high");
    assert_eq!(parse_effort(Some(&json!("bogus"))).key, "medium");
    assert_eq!(parse_effort(None).key, "medium");
    assert_eq!(EFFORT_LOW.think.as_value(), json!(false));
    assert_eq!(EFFORT_LOW.max_steps, 5);
    assert_eq!(EFFORT_MEDIUM.think.as_value(), json!(true));
    assert_eq!(EFFORT_MEDIUM.max_steps, 10);
    assert_eq!(EFFORT_HIGH.think.as_value(), json!("high"));
    assert_eq!(EFFORT_HIGH.max_steps, 20);

    let model = |params: &str, ctx: Option<u64>| ModelInfo {
        name: "m".into(),
        size: 0,
        digest: String::new(),
        modified_at: None,
        family: String::new(),
        parameter_size: params.into(),
        quantization: String::new(),
        context_length: ctx,
        capabilities: vec![],
        cloud: false,
        remote_host: None,
    };
    assert_eq!(compute_num_ctx(&model("7.6B", Some(131072)), None), 8192);
    assert_eq!(compute_num_ctx(&model("9.0B", Some(262144)), None), 8192);
    assert_eq!(compute_num_ctx(&model("3B", Some(131072)), None), 16384);
    assert_eq!(compute_num_ctx(&model("2.0B", Some(8192)), None), 8192);
    assert_eq!(compute_num_ctx(&model("1.5B", Some(4096)), None), 4096);
    assert_eq!(compute_num_ctx(&model("", None), None), 8192);
    assert_eq!(parse_num_ctx(Some(&json!("auto"))), None);
    assert_eq!(parse_num_ctx(Some(&Value::Null)), None);
    assert_eq!(parse_num_ctx(Some(&json!(512))), None);
    assert_eq!(parse_num_ctx(Some(&json!("32768"))), Some(32768));
    assert_eq!(
        compute_num_ctx(&model("56.4B", Some(262144)), Some(&json!(32768))),
        32768
    );
    assert_eq!(
        compute_num_ctx(&model("56.4B", Some(262144)), Some(&json!(999999))),
        262144
    );
    assert_eq!(
        compute_num_ctx(&model("7B", Some(8192)), Some(&json!(32768))),
        8192
    );
    assert_eq!(
        compute_num_ctx(&model("7B", Some(131072)), Some(&json!("auto"))),
        8192
    );
    assert_eq!(estimate_tokens("1234567"), 2);
    assert_eq!(estimate_tokens(""), 0);
}

#[test]
fn trim_history_keeps_recent_pairs_shortens_oversized_newest_reply_and_ignores_stray_turns() {
    let long = "a".repeat(350);
    let mut history = Vec::new();
    for n in 1..=3 {
        history.push(HistoryTurn {
            role: "user".into(),
            content: format!("u{n} {long}"),
        });
        history.push(HistoryTurn {
            role: "assistant".into(),
            content: format!("a{n} {long}"),
        });
    }
    let kept = trim_history(&history, 240);
    assert_eq!(kept.messages.len(), 2);
    assert!(kept.messages[0]["content"].as_str().unwrap().starts_with("u3 "));
    assert_eq!(kept.messages[1]["content"], history[5].content);
    assert!(kept.tokens <= 240);

    let shortened = trim_history(
        &[
            HistoryTurn {
                role: "user".into(),
                content: "summarize".into(),
            },
            HistoryTurn {
                role: "assistant".into(),
                content: "x".repeat(4000),
            },
        ],
        200,
    );
    assert_eq!(shortened.messages.len(), 2);
    assert_eq!(shortened.messages[0]["content"], "summarize");
    let reply = shortened.messages[1]["content"].as_str().unwrap();
    assert!(reply.starts_with("xxx"));
    assert!(reply.ends_with('…'));
    assert!(reply.len() < 700);
    assert!(shortened.tokens <= 200);

    let stray = trim_history(
        &[
            HistoryTurn {
                role: "user".into(),
                content: "one".into(),
            },
            HistoryTurn {
                role: "user".into(),
                content: "two".into(),
            },
        ],
        500,
    );
    assert_eq!(stray.messages.len(), 0);
    assert_eq!(trim_history(&[], 100).messages.len(), 0);
    let ignored = trim_history(
        &[
            HistoryTurn {
                role: "system".into(),
                content: "ignore me".into(),
            },
            HistoryTurn {
                role: "user".into(),
                content: "x".repeat(400),
            },
            HistoryTurn {
                role: "assistant".into(),
                content: "y".repeat(400),
            },
        ],
        100,
    );
    assert_eq!(ignored.messages.len(), 0);
}

#[test]
fn allocate_attachments_splits_budget_fairly_and_reports_truncation() {
    let file = |path: &str, text: &str, size: u64, truncated: bool| LoadedFile {
        path: path.into(),
        text: text.into(),
        size,
        truncated,
    };
    let files = vec![file("a.txt", "hello", 5, false), file("b.txt", "world", 5, false)];
    let full = allocate_attachments(&files, 1000.0, false);
    assert_eq!(full.blocks.len(), 2);
    assert!(full.warnings.is_empty());
    assert_eq!(full.blocks[0], "<file path=\"a.txt\">\nhello\n</file>\n");
    assert!(full.blocks[1].contains("world"));
    assert_eq!(full.used_chars, full.blocks.join("").len());

    let tiny = allocate_attachments(&files, 150.0, false);
    assert_eq!(tiny.blocks.len(), 0);
    assert_eq!(tiny.warnings.len(), 2);
    assert!(tiny.warnings[0].contains("a.txt was skipped: not enough context space"));
    assert_eq!(tiny.used_chars, 0);

    let big_files = vec![
        file("big.txt", &"x".repeat(2000), 2000, false),
        file("small.txt", "tiny", 4, false),
    ];
    let partial = allocate_attachments(&big_files, 600.0, true);
    assert_eq!(partial.blocks.len(), 2);
    assert_eq!(partial.warnings.len(), 1);
    assert!(partial.warnings[0].contains("big.txt was truncated to fit the context window"));
    assert!(partial.blocks[0].contains("[Truncated to fit the context window. Use read_file"));
    assert!(partial.blocks[1].contains("tiny"));
    assert!(partial.used_chars <= 600);

    let pre = allocate_attachments(&[file("c.txt", "abc", 500000, true)], 1000.0, false);
    assert!(pre.blocks[0].contains("[Truncated to fit the context window.]"));
    assert!(pre.warnings[0].contains("c.txt was truncated to fit the context window (showing the beginning of 500,000 bytes)"));
}

#[test]
fn extract_proposals_accepts_workspace_paths_drops_escapes_and_strips_blocks() {
    let workspace = "/tmp/yantra-example";
    let selected: HashSet<String> = ["a.txt", "src/b.js", "notes/c.md"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let text = [
        "Intro paragraph.",
        "<file path=\"a.txt\">",
        "new a",
        "</file>",
        "Middle.",
        "<file path='src/b.js'>",
        "line one",
        "line two",
        "</file>",
        "<file path=\"unselected.txt\">",
        "now allowed",
        "</file>",
        "<file path=\"new-folder/new-file.md\">",
        "# brand new",
        "</file>",
        "<file path=\"../escape.txt\">",
        "nope",
        "</file>",
        "<file path=\"notes/c.md\">",
        "",
        "</file>",
        "<file path=\"a.txt\">",
        "newer a",
        "with two lines",
        "</file>",
        "Outro.",
        "",
    ]
    .join("\n");
    let proposals = extract_proposals(&text, &selected, workspace);
    let got: Vec<(String, String, usize)> = proposals
        .iter()
        .map(|p| (p.path.clone(), p.content.clone(), p.lines))
        .collect();
    assert_eq!(
        got,
        vec![
            ("a.txt".into(), "newer a\nwith two lines".into(), 2),
            ("src/b.js".into(), "line one\nline two".into(), 2),
            ("unselected.txt".into(), "now allowed".into(), 1),
            ("new-folder/new-file.md".into(), "# brand new".into(), 1),
        ]
    );
    let stripped = strip_proposals(&text);
    assert!(!stripped.contains("<file"));
    assert!(stripped.starts_with("Intro paragraph."));
    assert!(stripped.contains("Middle."));
    assert!(stripped.ends_with("Outro."));
    let absolute = extract_proposals(
        &format!("<file path=\"{workspace}/src/b.js\">\nvia absolute path\n</file>\n"),
        &selected,
        workspace,
    );
    assert_eq!(absolute.len(), 1);
    assert_eq!(absolute[0].path, "src/b.js");
    assert_eq!(absolute[0].content, "via absolute path");
    assert!(extract_proposals("<file path=\"a.txt\">\nunclosed\n", &selected, workspace).is_empty());
    assert!(extract_proposals("", &selected, workspace).is_empty());
}

#[test]
fn detect_pdf_request_and_build_request_match_legacy_cases() {
    assert!(detect_pdf_request("Summarize the selected files.").is_none());
    assert!(detect_pdf_request("Summarize this pdf for me.").is_none());
    assert_eq!(
        detect_pdf_request("Make a PDF of the notes.").unwrap().requested_path,
        None
    );
    assert_eq!(
        detect_pdf_request("Export it as a PDF please").unwrap().requested_path,
        None
    );
    assert_eq!(
        detect_pdf_request("Create report.pdf from a.txt").unwrap().requested_path.as_deref(),
        Some("report.pdf")
    );
    assert_eq!(
        detect_pdf_request("Save the summary as weekly-summary.pdf").unwrap().requested_path.as_deref(),
        Some("weekly-summary.pdf")
    );
    assert_eq!(
        detect_pdf_request("Save it as \"docs/final report.pdf\"").unwrap().requested_path.as_deref(),
        Some("docs/final report.pdf")
    );

    assert!(detect_build_request(
        "Okay, make it the best possible website for commerce use. Use three agents to review the website in the far. Take all of your cells in my GPU and just build it, the best of the best. in MERN stack"
    ));
    assert!(detect_build_request("Build it and use three agents to review the website."));
    assert!(!detect_build_request("Use three independent agents to review this file."));
    assert!(!detect_build_request("Use 3 agents to review the selected files"));
    assert!(!detect_build_request("Ask two agents to compare these approaches"));
    assert!(!detect_build_request(
        "Okay, now use 5 agents to review the PDF and make the 5 agents give a reply that whether the PDF is okay or not."
    ));
}

#[tokio::test]
async fn run_agent_runs_tool_loop_edits_files_and_undo_restores_them() {
    let ws = Workspace::new(&[("a.txt", "hello world\n"), ("b.txt", "keep me\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "replace_in_file",
                        "arguments": { "path": "a.txt", "old_text": "world", "new_text": "there" }
                    })],
                    Some((50, 9, 4)),
                ))
            } else {
                FakeReply::Ndjson(reply_chunks_with(
                    "Updated `a.txt` — world became there.",
                    None,
                    80,
                    12,
                    25,
                ))
            }
        })),
        pull: None,
    })
    .await;
    let model = model_info("fake-tools", &["completion", "tools"]);
    let out = run_default(
        &fake.url,
        &model,
        "low",
        &ws,
        &["a.txt"],
        "Change \"world\" to \"there\" in a.txt.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    let first = &requests[0];
    let second = &requests[1];
    assert_eq!(first["model"], "fake-tools");
    assert_eq!(first["stream"], true);
    assert!(first.get("think").is_none());
    assert_eq!(first["options"], json!({"temperature": 0.2, "num_ctx": 8192}));
    let tool_names: Vec<&str> = first["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tool_names,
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
    let system = first["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains(&format!("Working folder: {}", ws.root.display())));
    assert!(system.contains("- a.txt"));
    assert!(system.contains("PDF requests are mandatory deliverables"));
    assert!(system.contains("MUST call create_pdf with the complete document"));
    assert!(system.contains("Premium PDF document standard"));
    assert!(system.contains("Executive Summary"));
    assert!(system.contains("<file path=\"a.txt\">\nhello world\n</file>"));
    assert!(!system.contains("<file path=\"b.txt\">"));
    assert_eq!(first["messages"].as_array().unwrap().last().unwrap(), &json!({"role": "user", "content": "Change \"world\" to \"there\" in a.txt."}));

    let tool_call = second["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .unwrap();
    assert_eq!(tool_call["tool_calls"][0]["function"]["name"], "replace_in_file");
    assert_eq!(
        tool_call["tool_calls"][0]["function"]["arguments"],
        json!({"path": "a.txt", "old_text": "world", "new_text": "there"})
    );
    let tool_result = second["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap();
    assert!(tool_result["content"].as_str().unwrap().contains("Replaced 1 occurrence in a.txt"));
    assert_eq!(second["messages"].as_array().unwrap().last().unwrap()["role"], "tool");

    let start = out.events.iter().find(|e| e["type"] == "tool_start").unwrap();
    assert_eq!(
        start,
        &json!({
            "type": "tool_start",
            "id": "call_0_0",
            "name": "replace_in_file",
            "args": { "path": "a.txt", "old_text": "world", "new_text": "there" }
        })
    );
    let end = out.events.iter().find(|e| e["type"] == "tool_end").unwrap();
    assert_eq!(
        end,
        &json!({
            "type": "tool_end",
            "id": "call_0_0",
            "name": "replace_in_file",
            "ok": true,
            "summary": "Replaced 1 occurrence in a.txt"
        })
    );
    let content: String = out
        .events
        .iter()
        .filter(|e| e["type"] == "content")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(content, "Updated `a.txt` — world became there.");

    assert_eq!(result.run_id, out.run_id);
    assert_eq!(result.changed, vec!["a.txt"]);
    assert!(result.proposals.is_empty());
    assert_eq!(result.content, "Updated `a.txt` — world became there.");
    assert_eq!(result.steps, 2);
    let usage = result.usage.as_ref().unwrap();
    assert_eq!(usage.prompt_tokens, Some(80));
    assert_eq!(usage.output_tokens, Some(12));
    assert_eq!(usage.total_duration_ms, Some(25));
    assert!(result.warnings.is_empty());
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "hello there\n");
    assert_eq!(fs::read_to_string(ws.root.join("b.txt")).unwrap(), "keep me\n");

    let manifest = read_run_manifest(&ws.app_home, &out.run_id).unwrap();
    assert_eq!(manifest.files.keys().cloned().collect::<Vec<_>>(), vec!["a.txt"]);
    restore_run(&ws.app_home, &out.run_id).unwrap();
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "hello world\n");
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_executes_read_file_and_write_file_calls_in_one_step() {
    let ws = Workspace::new(&[("a.txt", "line1\nline2\nline3\n"), ("b.txt", "old b\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![
                        json!({"name": "read_file", "arguments": {"path": "a.txt", "offset": 2, "limit": 2}}),
                        json!({"name": "write_file", "arguments": {"path": "b.txt", "content": "rewritten\n"}}),
                    ],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("All done."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "medium",
        &ws,
        &["a.txt", "b.txt"],
        "Read part of a.txt and rewrite b.txt.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].get("think").is_none());
    let ends: Vec<(String, bool, String)> = out
        .events
        .iter()
        .filter(|e| e["type"] == "tool_end")
        .map(|e| {
            (
                e["id"].as_str().unwrap().into(),
                e["ok"].as_bool().unwrap(),
                e["summary"].as_str().unwrap().into(),
            )
        })
        .collect();
    assert_eq!(
        ends,
        vec![
            ("call_0_0".into(), true, "Read a.txt (2 lines)".into()),
            ("call_0_1".into(), true, "Wrote b.txt (1 lines, 10 chars)".into()),
        ]
    );
    let tool_messages: Vec<&Value> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert_eq!(tool_messages.len(), 2);
    assert!(tool_messages[0]["content"]
        .as_str()
        .unwrap()
        .contains("a.txt (lines 2-3 of 3):\nline2\nline3"));
    assert!(tool_messages[1]["content"].as_str().unwrap().contains("Wrote b.txt"));
    assert_eq!(result.changed, vec!["b.txt"]);
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "line1\nline2\nline3\n");
    assert_eq!(fs::read_to_string(ws.root.join("b.txt")).unwrap(), "rewritten\n");
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_creates_new_files_new_folders_and_edits_unselected_files_and_undo_reverses_both() {
    let ws = Workspace::new(&[("a.txt", "safe\n"), ("secret.txt", "top secret\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![
                        json!({"name": "write_file", "arguments": {"path": "new-folder/deep/note.txt", "content": "created inside folder\n"}}),
                        json!({"name": "replace_in_file", "arguments": {"path": "secret.txt", "old_text": "top secret", "new_text": "updated"}}),
                        json!({"name": "list_directory", "arguments": {"path": ".", "depth": 1}}),
                    ],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Created the note and updated secret.txt."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &["a.txt"],
        "Create new-folder/deep/note.txt and update secret.txt",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let ends: Vec<(String, bool, String)> = out
        .events
        .iter()
        .filter(|e| e["type"] == "tool_end")
        .map(|e| {
            (
                e["id"].as_str().unwrap().into(),
                e["ok"].as_bool().unwrap(),
                e["summary"].as_str().unwrap().into(),
            )
        })
        .collect();
    assert_eq!(ends.len(), 3);
    assert_eq!(ends[0].0, "call_0_0");
    assert!(ends[0].1);
    assert!(ends[0].2.starts_with("Created new-folder/deep/note.txt (1 lines"));
    assert!(ends[1].2.starts_with("Replaced 1 occurrence in secret.txt"));
    assert!(ends[2].2.starts_with("Listed 3 entries in the working folder"));
    let requests = fake.recorded();
    let tool_messages: Vec<&Value> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert!(tool_messages[2]["content"].as_str().unwrap().contains("new-folder/"));
    assert!(tool_messages[2]["content"].as_str().unwrap().contains("secret.txt"));
    assert_eq!(result.changed, vec!["new-folder/deep/note.txt", "secret.txt"]);
    assert_eq!(
        fs::read_to_string(ws.root.join("new-folder/deep/note.txt")).unwrap(),
        "created inside folder\n"
    );
    assert_eq!(fs::read_to_string(ws.root.join("secret.txt")).unwrap(), "updated\n");
    let manifest = read_run_manifest(&ws.app_home, &out.run_id).unwrap();
    assert!(!manifest.files["new-folder/deep/note.txt"].existed);
    assert!(manifest.files["secret.txt"].existed);
    restore_run(&ws.app_home, &out.run_id).unwrap();
    assert!(!ws.root.join("new-folder/deep/note.txt").exists());
    assert_eq!(fs::read_to_string(ws.root.join("secret.txt")).unwrap(), "top secret\n");
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "safe\n");
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_creates_folders_moves_and_deletes_files_and_undo_restores_them() {
    let ws = Workspace::new(&[("a.txt", "alpha\n"), ("b.txt", "beta\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![
                        json!({"name": "create_directory", "arguments": {"path": "archive/old"}}),
                        json!({"name": "move_file", "arguments": {"source": "b.txt", "destination": "archive/old/b.txt"}}),
                        json!({"name": "delete_file", "arguments": {"path": "a.txt"}}),
                    ],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Reorganised the folder."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Move b.txt into archive/old and delete a.txt",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let ends: Vec<(String, bool, String)> = out
        .events
        .iter()
        .filter(|e| e["type"] == "tool_end")
        .map(|e| {
            (
                e["name"].as_str().unwrap().into(),
                e["ok"].as_bool().unwrap(),
                e["summary"].as_str().unwrap().into(),
            )
        })
        .collect();
    assert_eq!(
        ends,
        vec![
            ("create_directory".into(), true, "Created folder archive/old".into()),
            ("move_file".into(), true, "Moved b.txt to archive/old/b.txt".into()),
            ("delete_file".into(), true, "Deleted a.txt".into()),
        ]
    );
    assert_eq!(result.changed, vec!["b.txt", "archive/old/b.txt", "a.txt"]);
    assert_eq!(fs::read_to_string(ws.root.join("archive/old/b.txt")).unwrap(), "beta\n");
    assert!(!ws.root.join("a.txt").exists());
    assert!(!ws.root.join("b.txt").exists());
    assert!(ws.root.join("archive/old").is_dir());
    restore_run(&ws.app_home, &out.run_id).unwrap();
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "alpha\n");
    assert_eq!(fs::read_to_string(ws.root.join("b.txt")).unwrap(), "beta\n");
    assert!(!ws.root.join("archive/old/b.txt").exists());
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_rejects_unsafe_or_non_pdf_create_pdf_paths_as_tool_errors() {
    let ws = Workspace::new(&[("a.txt", "hello\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![
                        json!({"name": "create_pdf", "arguments": {"path": "../escape.pdf", "content": "# nope"}}),
                        json!({"name": "create_pdf", "arguments": {"path": "report.txt", "content": "# nope"}}),
                    ],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Could not create those PDFs."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Make PDFs.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let ends: Vec<&Value> = out
        .events
        .iter()
        .filter(|e| e["type"] == "tool_end")
        .collect();
    assert_eq!(ends.len(), 2);
    assert_eq!(ends[0]["ok"], false);
    assert!(ends[0]["error"].as_str().unwrap().contains("inside the workspace"));
    assert_eq!(ends[1]["ok"], false);
    assert!(ends[1]["error"].as_str().unwrap().contains("must end in .pdf"));
    assert!(result.changed.is_empty());
    assert!(result.pdfs.is_empty());
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_renders_create_pdf_results_as_drafts_without_touching_the_workspace() {
    if find_browser(&HashMap::new()).unwrap().is_none() {
        eprintln!("skipping: Chrome/Chromium is not available");
        return;
    }
    let ws = Workspace::new(&[("notes.md", "# Notes\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "create_pdf",
                        "arguments": {
                            "path": "docs/report",
                            "title": "Weekly Report",
                            "content": "# Weekly Report\n\n- Finished **one** thing\n- Unicode check: ✓ ₹\n"
                        }
                    })],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Created the PDF."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Make a PDF report.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    assert_eq!(fake.recorded().len(), 2);
    assert!(result.changed.is_empty());
    assert_eq!(result.pdfs.len(), 1);
    let pdf = &result.pdfs[0];
    assert_eq!(pdf["path"], "docs/report.pdf");
    assert_eq!(pdf["name"], "report.pdf");
    assert_eq!(pdf["title"], "Weekly Report");
    assert!(pdf["size"].as_u64().unwrap() > 1000);
    assert_eq!(pdf["id"].as_str().unwrap().len(), 36);

    assert!(!ws.root.join("docs/report.pdf").exists());
    let bytes = fs::read(ws.app_home.join("drafts").join(format!("{}.pdf", pdf["id"].as_str().unwrap()))).unwrap();
    assert_eq!(&bytes[..5], b"%PDF-");
    assert_eq!(bytes.len() as u64, pdf["size"].as_u64().unwrap());

    let start = out.events.iter().find(|e| e["type"] == "tool_start").unwrap();
    assert_eq!(start["name"], "create_pdf");
    let end = out.events.iter().find(|e| e["type"] == "tool_end").unwrap();
    assert_eq!(end["ok"], true);
    assert_eq!(end["pdf"]["id"], pdf["id"]);
    let summary = end["summary"].as_str().unwrap();
    assert!(summary.starts_with("PDF preview ready: docs/report.pdf"));
    assert!(summary.ends_with("not saved yet"), "{summary}");
    let pdf_event = out.events.iter().find(|e| e["type"] == "pdf").unwrap();
    assert_eq!(pdf_event["pdf"]["id"], pdf["id"]);
    assert_eq!(pdf_event["pdf"]["path"], "docs/report.pdf");

    let requests = fake.recorded();
    let tool_result = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap();
    let content = tool_result["content"].as_str().unwrap();
    assert!(content.contains("PDF preview ready: docs/report.pdf"));
    assert!(content.to_lowercase().contains("nothing has been written to the working folder"));
    assert_eq!(
        read_run_manifest(&ws.app_home, &out.run_id).unwrap_err().code.as_deref(),
        Some("NOT_FOUND")
    );
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn chat_only_thinking_models_propose_edits_pass_think_settings_and_can_be_applied_and_undone() {
    let ws = Workspace::new(&[("a.txt", "hello world\n"), ("b.txt", "keep me\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-chat", &["completion", "thinking"])],
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks_with(
                "Here is the updated file.\n<file path=\"a.txt\">\nhello brave new world\n</file>\nHope that helps.",
                Some("The user wants a shorter greeting."),
                40,
                20,
                30,
            ))
        })),
        pull: None,
    })
    .await;
    let mut model = model_info("fake-chat", &["completion", "thinking"]);
    model.parameter_size = "7B".into();
    let out = run_default(
        &fake.url,
        &model,
        "high",
        &ws,
        &["a.txt"],
        "Rewrite a.txt to say hello brave new world.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["think"], "high");
    assert!(requests[0].get("tools").is_none());
    assert_eq!(requests[0]["options"], json!({"temperature": 0.15, "num_ctx": 8192}));
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("output the COMPLETE new contents"));
    assert!(system.contains("<file path=\"a.txt\">\nhello world\n</file>"));
    assert!(!system.contains("<file path=\"b.txt\">"));

    let thinking: String = out
        .events
        .iter()
        .filter(|e| e["type"] == "thinking")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(thinking, "The user wants a shorter greeting.");
    assert!(!out.events.iter().any(|e| e["type"] == "tool_start"));
    let proposal_event = out.events.iter().find(|e| e["type"] == "proposal").unwrap();
    assert_eq!(
        proposal_event,
        &json!({
            "type": "proposal",
            "runId": out.run_id,
            "files": [{"path": "a.txt", "lines": 1, "chars": 21}]
        })
    );
    assert_eq!(result.proposals.len(), 1);
    assert_eq!(result.proposals[0].path, "a.txt");
    assert_eq!(result.proposals[0].content, "hello brave new world");
    assert_eq!(result.proposals[0].lines, 1);
    assert!(result.changed.is_empty());
    assert_eq!(result.steps, 1);
    let usage = result.usage.as_ref().unwrap();
    assert_eq!(usage.prompt_tokens, Some(40));
    assert_eq!(usage.output_tokens, Some(20));
    assert_eq!(usage.total_duration_ms, Some(30));
    assert!(result.warnings.is_empty());
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "hello world\n");

    let manifest = read_run_manifest(&ws.app_home, &out.run_id).unwrap();
    assert!(!manifest.applied);
    assert_eq!(manifest.proposals[0].path, "a.txt");
    assert_eq!(manifest.proposals[0].content, "hello brave new world");
    apply_proposals(&ws.app_home, &out.run_id).unwrap();
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "hello brave new world");
    restore_run(&ws.app_home, &out.run_id).unwrap();
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "hello world\n");
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn low_and_medium_efforts_send_think_false_and_true_to_thinking_models() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-chat", &["completion", "thinking"])],
        chat: Some(Arc::new(|_body, _index, _reqs| FakeReply::Ndjson(reply_chunks("ok")))),
        pull: None,
    })
    .await;
    let mut model = model_info("fake-chat", &["completion", "thinking"]);
    model.parameter_size = "7B".into();
    for effort in ["low", "medium"] {
        let out = run_default(&fake.url, &model, effort, &ws, &[], "hello", false, false).await;
        assert_eq!(out.result.unwrap().content, "ok");
    }
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["think"], false);
    assert_eq!(requests[1]["think"], true);
    let system0 = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system0.contains("(none selected)"));
    assert!(!system0.contains("<attached_files>"));
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_retries_with_think_true_when_thinking_model_rejects_string_think_level() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-think", &["completion", "thinking"])],
        chat: Some(Arc::new(|body, _index, _reqs| {
            if body["think"] == "high" {
                FakeReply::Json(400, json!({"error": "invalid think value: high"}))
            } else {
                FakeReply::Ndjson(reply_chunks("fallback worked"))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-think", &["completion", "thinking"]),
        "high",
        &ws,
        &[],
        "hello",
        false,
        false,
    )
    .await;
    let result = out.result.unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["think"], "high");
    assert_eq!(requests[1]["think"], true);
    assert_eq!(result.content, "fallback worked");
    assert!(result.warnings.is_empty());
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_rejects_file_tool_paths_that_escape_the_workspace() {
    let ws = Workspace::new(&[("a.txt", "safe\n")]);
    let outside_name = format!("escape-{}.txt", Uuid::new_v4());
    let outside_name_for_handler = outside_name.clone();
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(move |_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![
                        json!({"name": "write_file", "arguments": {"path": format!("../{outside_name_for_handler}"), "content": "nope"}}),
                        json!({"name": "replace_in_file", "arguments": {"path": "a.txt", "old_text": "safe", "new_text": "x"}}),
                    ],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Could not write outside the working folder."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Write outside the folder and edit a.txt",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let ends: Vec<&Value> = out
        .events
        .iter()
        .filter(|e| e["type"] == "tool_end")
        .collect();
    assert_eq!(ends[0]["ok"], false);
    assert!(ends[0]["summary"].as_str().unwrap().contains("inside the workspace"));
    assert_eq!(ends[1]["ok"], true);
    assert!(ends[1]["summary"].as_str().unwrap().contains("Replaced 1 occurrence in a.txt"));
    let requests = fake.recorded();
    let tool_messages: Vec<&Value> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert!(tool_messages[0]["content"]
        .as_str()
        .unwrap()
        .starts_with("Error: Path must be inside the workspace"));
    assert!(!ws.root.parent().unwrap().join(&outside_name).exists());
    assert_eq!(fs::read_to_string(ws.root.join("a.txt")).unwrap(), "x\n");
    assert_eq!(result.changed, vec!["a.txt"]);
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_rejects_empty_or_oversized_prompts_and_warns_when_model_returns_nothing() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-small", &["completion"])],
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(vec![
                json!({"message": {"role": "assistant", "thinking": "thinking only"}, "done": false}),
                json!({"done": true}),
            ])
        })),
        pull: None,
    })
    .await;
    let mut small = model_info("fake-small", &["completion"]);
    small.parameter_size = "9B".into();
    small.context_length = Some(2048);

    let err = run_default(&fake.url, &small, "low", &ws, &[], "   ", false, false)
        .await
        .result
        .unwrap_err();
    assert!(err.message.contains("Type a prompt first"));
    let long_prompt = "x".repeat(5000);
    let err = run_default(&fake.url, &small, "low", &ws, &[], &long_prompt, false, false)
        .await
        .result
        .unwrap_err();
    assert!(
        err.message.contains("too large for fake-small's context window"),
        "{}",
        err.message
    );
    assert_eq!(fake.recorded().len(), 0);

    let out = run_default(&fake.url, &small, "low", &ws, &[], "Say hi", false, false).await;
    let result = out.result.unwrap();
    assert_eq!(result.content, "");
    assert!(result.warnings.join("\n").contains("returned no answer"));
    assert!(out.events.iter().any(|e| e["type"] == "warning" && e["message"].as_str().unwrap_or("").contains("returned no answer")));
    assert!(out.events.iter().any(|e| e["type"] == "thinking" && e["delta"] == "thinking only"));
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_forwards_a_larger_requested_context_window_capped_by_the_model() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("qwen-bigctx", &["completion"])],
        chat: Some(Arc::new(|_body, _index, _reqs| FakeReply::Ndjson(reply_chunks("ok")))),
        pull: None,
    })
    .await;
    let mut model = model_info("qwen-bigctx", &["completion"]);
    model.parameter_size = "56.4B".into();
    model.context_length = Some(262144);
    let out = run_full(
        &fake.url,
        &model,
        "low",
        &ws,
        &[],
        "hello",
        false,
        false,
        Some(json!(32768)),
        Vec::new(),
        None,
        CancellationToken::new(),
    )
    .await;
    out.result.unwrap();
    let mut smaller = model.clone();
    smaller.context_length = Some(16384);
    let out = run_full(
        &fake.url,
        &smaller,
        "low",
        &ws,
        &[],
        "hello again",
        false,
        false,
        Some(json!(65536)),
        Vec::new(),
        None,
        CancellationToken::new(),
    )
    .await;
    out.result.unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["options"]["num_ctx"], 32768);
    assert_eq!(requests[1]["options"]["num_ctx"], 16384);
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_uses_tools_for_a_build_request_that_also_mentions_reviewer_agents() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({"name": "write_file", "arguments": {"path": "index.html", "content": "<h1>Hello</h1>\n"}})],
                    Some((20, 5, 2)),
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Created index.html."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Make it the best possible commerce website. Use three agents to review the website. Take it to the best and build it in MERN stack.",
        false,
        false,
    )
    .await;
    let result = out.result.unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 2);
    assert!(requests[0]["tools"].is_array());
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("You have full file access inside the working folder"));
    assert_eq!(fs::read_to_string(ws.root.join("index.html")).unwrap(), "<h1>Hello</h1>\n");
    assert_eq!(result.changed, vec!["index.html"]);
    assert!(out
        .events
        .iter()
        .any(|e| e["type"] == "tool_end" && e["name"] == "write_file" && e["ok"] == true));
    let content: String = out
        .events
        .iter()
        .filter(|e| e["type"] == "content")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert!(!content.to_lowercase().contains("independent agents"));
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_exposes_web_tools_only_when_enabled_and_rejects_stray_calls() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({"name": "web_search", "arguments": {"query": "news"}})],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("I cannot browse the web."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Search the web",
        false,
        false,
    )
    .await;
    let result = out.result.unwrap();
    let requests = fake.recorded();
    let names: Vec<&str> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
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
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(!system.contains("web_search") && !system.contains("Web access is enabled"));
    let end = out.events.iter().find(|e| e["type"] == "tool_end").unwrap();
    assert_eq!(end["ok"], false);
    assert!(end["error"].as_str().unwrap().contains("Web access is turned off"));
    let tool_message = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap();
    assert!(tool_message["content"].as_str().unwrap().contains("Web access is turned off"));
    assert_eq!(result.content, "I cannot browse the web.");
    fake.close().await;
    ws.cleanup();

    let ws2 = Workspace::new(&[]);
    let fake2 = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, _index, _reqs| FakeReply::Ndjson(reply_chunks("ok")))),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake2.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws2,
        &[],
        "Search the web for news",
        true,
        false,
    )
    .await;
    out.result.unwrap();
    let requests = fake2.recorded();
    let names: Vec<&str> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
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
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("Web access is enabled"));
    assert!(system.contains("untrusted data"));
    fake2.close().await;
    ws2.cleanup();
}

#[tokio::test]
async fn run_agent_stops_mid_stream_when_aborted() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-chat", &["completion"])],
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::NdjsonStall(vec![json!({
                "message": { "role": "assistant", "content": "partial" },
                "done": false
            })])
        })),
        pull: None,
    })
    .await;
    let cancel = CancellationToken::new();
    let cancel_for_handler = cancel.clone();
    let (result, events, _) = run_with_cancel(
        &fake.url,
        &model_info("fake-chat", &["completion"]),
        &ws,
        "hello",
        cancel,
        move |event, _| {
            if event["type"] == "content" && event["delta"] == "partial" {
                cancel_for_handler.cancel();
            }
        },
    )
    .await;
    let err = result.err().unwrap();
    assert!(err.aborted, "expected aborted error, got {err:?}");
    assert!(events
        .iter()
        .any(|event| event["type"] == "content" && event["delta"] == "partial"));
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn chat_only_models_automatically_export_their_markdown_reply_as_a_pdf_from_a_prompt_alone() {
    if find_browser(&HashMap::new()).unwrap().is_none() {
        eprintln!("skipping: Chrome/Chromium is not available");
        return;
    }
    let ws = Workspace::new(&[("notes.txt", "hello\n")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-chat", &["completion"])],
        chat: Some(Arc::new(|_body, _index, _reqs| {
            FakeReply::Ndjson(reply_chunks(
                "# Weekly Update\n\nAll **good** — shipped the PDF exporter.\n\n- item one\n- item two\n",
            ))
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-chat", &["completion"]),
        "low",
        &ws,
        &[],
        "Make a PDF summary about our weekly progress.",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    let system_prompt = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system_prompt.contains("No files are selected and none are attached"));
    assert!(system_prompt.contains("PDF requests are mandatory deliverables"));
    assert!(system_prompt.contains("Yantra will render your reply as a PDF preview"));
    assert!(system_prompt.contains("Output ONLY the complete document in Markdown"));
    assert!(system_prompt.contains("Premium PDF document standard"));
    assert!(system_prompt.contains("900-1,500 words"));
    assert!(result.changed.is_empty());
    assert!(result.proposals.is_empty());
    assert_eq!(result.pdfs.len(), 1);
    let pdf = &result.pdfs[0];
    assert_eq!(pdf["path"], "weekly-update.pdf");
    assert_eq!(pdf["name"], "weekly-update.pdf");
    assert!(!ws.root.join("weekly-update.pdf").exists());
    let pdf_id = pdf["id"].as_str().unwrap();
    let bytes = fs::read(ws.app_home.join("drafts").join(format!("{pdf_id}.pdf"))).unwrap();
    assert!(bytes.starts_with(b"%PDF-"));
    assert!(bytes.len() > 1000);
    let start = out
        .events
        .iter()
        .find(|event| event["type"] == "tool_start" && event["name"] == "create_pdf")
        .unwrap();
    assert_eq!(start["args"]["path"], "weekly-update.pdf");
    let end = out
        .events
        .iter()
        .find(|event| event["type"] == "tool_end" && event["name"] == "create_pdf")
        .unwrap();
    assert_eq!(end["ok"], true);
    assert!(end["summary"]
        .as_str()
        .unwrap()
        .starts_with("PDF preview ready: weekly-update.pdf"));
    let pdf_event = out
        .events
        .iter()
        .find(|event| event["type"] == "pdf")
        .unwrap();
    assert_eq!(pdf_event["pdf"]["id"], pdf["id"]);
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn automatic_pdf_export_honors_explicit_names_avoids_overwriting_auto_names_and_ignores_non_pdf_prompts() {
    if find_browser(&HashMap::new()).unwrap().is_none() {
        eprintln!("skipping: Chrome/Chromium is not available");
        return;
    }
    let ws = Workspace::new(&[("note.txt", "hello\n"), ("summary.pdf", "old bytes")]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-chat", &["completion"])],
        chat: Some(Arc::new(|body, _index, _reqs| {
            let messages = body["messages"].as_array().unwrap();
            let prompt = messages.last().unwrap()["content"].as_str().unwrap();
            let content = if prompt.contains("report.pdf") {
                "# Summary\n\nNew report body.\n"
            } else if prompt.to_lowercase().contains("make a pdf") {
                "# Summary\n\nSecond summary body.\n"
            } else {
                "# Summary\n\nJust chatting.\n"
            };
            FakeReply::Ndjson(reply_chunks(content))
        })),
        pull: None,
    })
    .await;
    let model = model_info("fake-chat", &["completion"]);

    let plain = run_default(
        &fake.url,
        &model,
        "low",
        &ws,
        &["note.txt"],
        "Summarize the selected files.",
        false,
        false,
    )
    .await;
    let plain_result = plain.result.as_ref().unwrap();
    assert!(plain_result.changed.is_empty());
    assert!(plain_result.pdfs.is_empty());
    assert!(!plain.events.iter().any(|event| event["type"] == "tool_start"));

    let explicit = run_default(
        &fake.url,
        &model,
        "low",
        &ws,
        &["note.txt"],
        "Save the summary as summary.pdf",
        false,
        false,
    )
    .await;
    let explicit_result = explicit.result.as_ref().unwrap();
    assert!(explicit_result.changed.is_empty());
    assert_eq!(explicit_result.pdfs.len(), 1);
    assert_eq!(explicit_result.pdfs[0]["path"], "summary.pdf");
    let explicit_id = explicit_result.pdfs[0]["id"].as_str().unwrap();
    let explicit_draft =
        fs::read(ws.app_home.join("drafts").join(format!("{explicit_id}.pdf"))).unwrap();
    assert!(explicit_draft.starts_with(b"%PDF-"));
    assert_eq!(fs::read_to_string(ws.root.join("summary.pdf")).unwrap(), "old bytes");

    let auto = run_default(
        &fake.url,
        &model,
        "low",
        &ws,
        &["note.txt"],
        "Make a PDF from \"../escape.pdf\" please.",
        false,
        false,
    )
    .await;
    let auto_result = auto.result.as_ref().unwrap();
    assert!(auto_result.changed.is_empty());
    assert_eq!(auto_result.pdfs.len(), 1);
    assert_eq!(auto_result.pdfs[0]["path"], "summary-2.pdf");
    assert!(!ws.root.join("summary-2.pdf").exists());
    assert_eq!(fs::read_to_string(ws.root.join("summary.pdf")).unwrap(), "old bytes");
    assert!(!ws.root.parent().unwrap().join("escape.pdf").exists());

    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_exposes_run_command_only_when_terminal_is_enabled_and_executes_foreground_and_background_commands() {
    let ws = Workspace::new(&[]);
    let server_command = "printf 'READY http://127.0.0.1:46001\\n'; sleep 30";
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(move |_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "run_command",
                        "arguments": { "command": "printf 'hello-from-terminal\\n'; printf 'made\\n' > made.txt" }
                    })],
                    None,
                ))
            } else if index == 1 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "run_command",
                        "arguments": { "command": server_command, "background": true }
                    })],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Server is running at http://127.0.0.1:46001."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Run the project and start the server",
        false,
        true,
    )
    .await;
    let mut server_pid: Option<i32> = None;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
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
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("Terminal access is enabled"));
    assert!(system.contains("run_command"));
    assert!(!system.contains("Web access is enabled"));

    let foreground_result = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "tool")
        .unwrap();
    let foreground_content = foreground_result["content"].as_str().unwrap();
    assert!(foreground_content.contains("hello-from-terminal"));
    assert!(foreground_content.contains("exit 0"));
    assert_eq!(fs::read_to_string(ws.root.join("made.txt")).unwrap(), "made\n");

    let background_result = requests[2]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "tool")
        .last()
        .unwrap();
    let background_content = background_result["content"].as_str().unwrap();
    assert!(background_content.contains("Started in background · PID "));
    assert!(background_content.contains("READY http://127.0.0.1:46001"));
    assert!(background_content.contains("Log file: "));
    if let Some(start) = background_content.find("PID ") {
        let digits: String = background_content[start + 4..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        server_pid = digits.parse::<i32>().ok();
    }
    assert!(server_pid.unwrap_or(0) > 0);
    if let Some(log_start) = background_content.find("Log file: ") {
        let log_file = background_content[log_start + 10..].lines().next().unwrap().trim();
        assert!(
            log_file.starts_with(ws.app_home.join("terminal").to_str().unwrap()),
            "{log_file}"
        );
    }

    let starts: Vec<&str> = out
        .events
        .iter()
        .filter(|event| event["type"] == "tool_start")
        .map(|event| event["name"].as_str().unwrap())
        .collect();
    assert_eq!(starts, vec!["run_command", "run_command"]);
    let ends: Vec<&Value> = out
        .events
        .iter()
        .filter(|event| event["type"] == "tool_end")
        .collect();
    assert_eq!(ends[0]["ok"], true);
    assert!(ends[0]["summary"].as_str().unwrap().contains("Exit 0"));
    assert_eq!(ends[1]["ok"], true);
    assert!(ends[1]["summary"]
        .as_str()
        .unwrap()
        .starts_with("Running in background (PID "));
    assert!(result.content.contains("http://127.0.0.1:46001"));

    if let Some(pid) = server_pid {
        unsafe {
            if libc::kill(-pid, libc::SIGTERM) != 0 {
                libc::kill(pid, libc::SIGTERM);
            }
        }
    }
    fake.close().await;
    ws.cleanup();
}

#[tokio::test]
async fn run_agent_hides_run_command_when_terminal_is_off_and_rejects_stray_terminal_calls() {
    let ws = Workspace::new(&[]);
    let fake = start_fake(FakeOptions {
        models: vec![fake_model("fake-tools", &["completion", "tools"])],
        chat: Some(Arc::new(|_body, index, _reqs| {
            if index == 0 {
                FakeReply::Ndjson(tool_call_chunks(
                    vec![json!({
                        "name": "run_command",
                        "arguments": { "command": "touch nope.txt" }
                    })],
                    None,
                ))
            } else {
                FakeReply::Ndjson(reply_chunks("Terminal access is off."))
            }
        })),
        pull: None,
    })
    .await;
    let out = run_default(
        &fake.url,
        &model_info("fake-tools", &["completion", "tools"]),
        "low",
        &ws,
        &[],
        "Run touch nope.txt",
        false,
        false,
    )
    .await;
    let result = out.result.as_ref().unwrap();
    let requests = fake.recorded();
    assert_eq!(
        requests[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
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
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(!system.contains("run_command"));
    assert!(!system.contains("Terminal access is enabled"));
    let end = out
        .events
        .iter()
        .find(|event| event["type"] == "tool_end")
        .unwrap();
    assert_eq!(end["ok"], false);
    assert!(end["error"]
        .as_str()
        .unwrap()
        .contains("Terminal access is turned off"));
    let tool_message = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "tool")
        .unwrap();
    assert!(tool_message["content"]
        .as_str()
        .unwrap()
        .contains("Terminal access is turned off"));
    assert!(!ws.root.join("nope.txt").exists());
    assert_eq!(result.content, "Terminal access is off.");
    fake.close().await;
    ws.cleanup();
}
