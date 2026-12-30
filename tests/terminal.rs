mod common;

use common::temp_dir;
use std::fs;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use yantra::terminal::{run_command, start_background_command};

fn kill_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        unsafe {
            if libc::kill(-(pid as i32), libc::SIGTERM) != 0 {
                libc::kill(pid as i32, libc::SIGTERM);
            }
        }
    }
}

#[tokio::test]
async fn run_command_captures_output_exit_codes_cwd_and_enforces_timeouts() {
    let dir = temp_dir("yantra-term-");
    let cancel = CancellationToken::new();
    let ok = run_command(
        "printf \"hello-out\\n\"; printf \"hello-err\\n\" >&2; pwd",
        &dir,
        5000,
        14000,
        cancel.clone(),
    )
    .await
    .unwrap();
    assert!(ok.ok);
    assert_eq!(ok.exit_code, Some(0));
    assert!(!ok.timed_out);
    assert!(ok.output.contains("hello-out"), "{}", ok.output);
    assert!(ok.output.contains("hello-err"), "{}", ok.output);
    assert!(ok.output.contains(dir.to_str().unwrap()), "{}", ok.output);

    let failed = run_command(
        "printf \"boom\\n\"; exit 3",
        &dir,
        5000,
        14000,
        cancel.clone(),
    )
    .await
    .unwrap();
    assert!(!failed.ok);
    assert_eq!(failed.exit_code, Some(3));
    assert!(failed.output.contains("boom"));

    let started = Instant::now();
    let timed = run_command(
        "printf \"starting\\n\"; sleep 5",
        &dir,
        150,
        14000,
        cancel.clone(),
    )
    .await
    .unwrap();
    assert!(!timed.ok);
    assert!(timed.timed_out);
    assert!(timed.output.contains("starting"));
    assert!(started.elapsed() < Duration::from_secs(4));

    let capped = run_command(
        "printf \"%s\" \"$(head -c 5000 /dev/zero | tr \"\\0\" x)\"",
        &dir,
        5000,
        1000,
        cancel.clone(),
    )
    .await
    .unwrap();
    assert!(capped.truncated);
    assert!(capped.output.contains("characters of output omitted"));
    assert!(capped.output.chars().count() < 1300);

    let aborted_cancel = CancellationToken::new();
    aborted_cancel.cancel();
    let aborted = run_command("sleep 5", &dir, 5000, 14000, aborted_cancel).await;
    assert!(aborted.is_err());
    assert!(aborted.err().unwrap().aborted);

    fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn start_background_command_keeps_processes_running_logs_output_and_reports_immediate_exits() {
    let dir = temp_dir("yantra-term-bg-");
    let log_dir = dir.join("logs");
    let started = start_background_command(
        "printf 'READY http://127.0.0.1:45999\\n'; sleep 10",
        &dir,
        &log_dir,
        700,
        14000,
    )
    .await
    .unwrap();
    assert!(started.ok, "{:?}", started.error);
    assert!(!started.exited);
    assert!(started.pid.unwrap_or(0) > 0);
    assert!(started.log_file.starts_with(log_dir.to_str().unwrap()));
    assert!(
        started.log.contains("READY http://127.0.0.1:45999"),
        "{}",
        started.log
    );
    kill_group(started.pid);

    let quick = start_background_command(
        "printf 'finished-fast\\n'",
        &dir,
        &log_dir,
        400,
        14000,
    )
    .await
    .unwrap();
    assert!(quick.ok);
    assert!(quick.exited);
    assert_eq!(quick.exit_code, Some(0));
    assert!(quick.log.contains("finished-fast"), "{}", quick.log);

    let bad = start_background_command(
        "printf 'broken\\n'; exit 4",
        &dir,
        &log_dir,
        400,
        14000,
    )
    .await
    .unwrap();
    assert!(!bad.ok);
    assert!(bad.exited);
    assert_eq!(bad.exit_code, Some(4));
    assert!(bad.log.contains("broken"), "{}", bad.log);

    fs::remove_dir_all(&dir).unwrap();
}
