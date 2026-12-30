use crate::error::{AppError, AppResult};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub const DEFAULT_TIMEOUT_SECONDS: u64 = 60;
pub const MIN_TIMEOUT_SECONDS: u64 = 1;
pub const MAX_TIMEOUT_SECONDS: u64 = 600;
pub const MAX_COMMAND_CHARS: usize = 8000;
pub const MAX_OUTPUT_CHARS: usize = 14000;
pub const BACKGROUND_PROBE_MS: u64 = 900;
const KILL_GRACE_MS: u64 = 1200;

fn validate_command(command: &str) -> AppResult<()> {
    if command.trim().is_empty() {
        return Err(AppError::bad_request(
            "command must be a non-empty shell command.",
        ));
    }
    if command.chars().count() > MAX_COMMAND_CHARS {
        return Err(AppError::bad_request(format!(
            "Command is too long ({} character limit).",
            MAX_COMMAND_CHARS
        )));
    }
    Ok(())
}

fn shell_command(command: &str) -> Command {
    let shell = if Path::new("/bin/bash").exists() {
        "/bin/bash"
    } else {
        "/bin/sh"
    };
    let mut cmd = Command::new(shell);
    cmd.arg("-lc").arg(command);
    cmd
}

fn apply_env(cmd: &mut Command, extra: Option<&HashMap<String, String>>) {
    if let Some(extra) = extra {
        cmd.envs(extra);
    }
    cmd.env("FORCE_COLOR", "0")
        .env("NO_COLOR", "1")
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .env("GIT_TERMINAL_PROMPT", "0");
}

fn detach(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.as_std_mut().pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }
}

struct Collector {
    max_chars: usize,
    head_limit: usize,
    tail_limit: usize,
    head: String,
    tail: String,
    total_chars: usize,
}

impl Collector {
    fn new(max_chars: usize) -> Self {
        let limit = max_chars.max(500);
        let head_limit = (limit as f64 * 0.55).ceil() as usize;
        let tail_limit = limit - head_limit;
        Self {
            max_chars: limit,
            head_limit,
            tail_limit,
            head: String::new(),
            tail: String::new(),
            total_chars: 0,
        }
    }

    fn push(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let chars: Vec<char> = text.chars().collect();
        self.total_chars += chars.len();
        let mut rest: &[char] = &chars;
        if self.head.chars().count() < self.head_limit {
            let room = self.head_limit - self.head.chars().count();
            let take = room.min(rest.len());
            self.head.extend(rest[..take].iter());
            rest = &rest[take..];
        }
        if !rest.is_empty() {
            self.tail.extend(rest.iter());
            let tail_chars: Vec<char> = self.tail.chars().collect();
            if tail_chars.len() > self.tail_limit * 2 {
                let start = tail_chars.len() - self.tail_limit;
                self.tail = tail_chars[start..].iter().collect();
            }
        }
    }

    fn text(&mut self) -> String {
        let tail_chars: Vec<char> = self.tail.chars().collect();
        if tail_chars.len() > self.tail_limit {
            let start = tail_chars.len() - self.tail_limit;
            self.tail = tail_chars[start..].iter().collect();
        }
        let head_len = self.head.chars().count();
        let tail_len = self.tail.chars().count();
        let omitted = self.total_chars.saturating_sub(head_len + tail_len);
        if omitted > 0 {
            format!(
                "{}\n…[{omitted} characters of output omitted]…\n{}",
                self.head, self.tail
            )
        } else {
            format!("{}{}", self.head, self.tail)
        }
    }

    fn truncated(&self) -> bool {
        let tail_len = self.tail.chars().count().min(self.tail_limit);
        let head_len = self.head.chars().count();
        self.total_chars > head_len + tail_len
    }

    fn max_chars(&self) -> usize {
        self.max_chars
    }
}

fn kill_tree(pid: Option<u32>, signal: i32) {
    let Some(pid) = pid else { return };
    #[cfg(unix)]
    unsafe {
        if libc::kill(-(pid as i32), signal) != 0 {
            let _ = libc::kill(pid as i32, signal);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = signal;
        let _ = pid;
    }
}

pub struct CommandResult {
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub signal: Option<String>,
    pub timed_out: bool,
    pub aborted: bool,
    pub duration_ms: u64,
    pub output: String,
    pub total_output_chars: usize,
    pub truncated: bool,
}

fn spawn_output_reader<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    collector: Arc<Mutex<Collector>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Ok(mut guard) = collector.lock() {
                        guard.push(&text);
                    }
                }
            }
        }
    })
}

pub async fn run_command(
    command: &str,
    cwd: &Path,
    timeout_ms: u64,
    max_output_chars: usize,
    cancel: CancellationToken,
) -> AppResult<CommandResult> {
    validate_command(command)?;
    if cancel.is_cancelled() {
        return Err(AppError::aborted());
    }
    let effective_timeout = if timeout_ms > 0 {
        timeout_ms
    } else {
        DEFAULT_TIMEOUT_SECONDS * 1000
    };
    let started = Instant::now();
    let mut cmd = shell_command(command);
    apply_env(&mut cmd, None);
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    detach(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| AppError::new(500, format!("Could not start the command: {e}")))?;
    let pid = child.id();
    let collector = Arc::new(Mutex::new(Collector::new(max_output_chars)));
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let mut readers = Vec::new();
    if let Some(out) = stdout {
        readers.push(spawn_output_reader(out, collector.clone()));
    }
    if let Some(err) = stderr {
        readers.push(spawn_output_reader(err, collector.clone()));
    }

    let mut timed_out = false;
    let mut aborted = false;
    let deadline = tokio::time::sleep(Duration::from_millis(effective_timeout));
    tokio::pin!(deadline);
    let status;
    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                aborted = true;
                kill_tree(pid, libc::SIGTERM);
                let wait = tokio::time::timeout(Duration::from_millis(KILL_GRACE_MS), child.wait());
                match wait.await {
                    Ok(_) => {}
                    Err(_) => { kill_tree(pid, libc::SIGKILL); let _ = child.wait().await; }
                }
                status = None;
                break;
            }
            _ = &mut deadline => {
                timed_out = true;
                kill_tree(pid, libc::SIGTERM);
                let wait = tokio::time::timeout(Duration::from_millis(KILL_GRACE_MS), child.wait());
                match wait.await {
                    Ok(res) => { status = res.ok(); }
                    Err(_) => { kill_tree(pid, libc::SIGKILL); status = child.wait().await.ok(); }
                }
                break;
            }
            res = child.wait() => {
                status = res.ok();
                break;
            }
        }
    }
    for reader in readers {
        let _ = tokio::time::timeout(Duration::from_millis(300), reader).await;
    }
    if aborted {
        return Err(AppError::aborted());
    }
    let exit_code = status.and_then(|s| s.code());
    #[cfg(unix)]
    let signal = status.and_then(|s| {
        use std::os::unix::process::ExitStatusExt;
        s.signal().map(|sig| format!("SIG{sig}"))
    });
    #[cfg(not(unix))]
    let signal: Option<String> = None;
    let (output, total_output_chars, truncated) = {
        let mut guard = collector.lock().unwrap();
        let output = guard.text();
        let total = guard.total_chars;
        let truncated = guard.truncated();
        let _ = guard.max_chars();
        (output, total, truncated)
    };
    let ok = exit_code == Some(0) && !timed_out && !aborted;
    Ok(CommandResult {
        ok,
        exit_code,
        signal,
        timed_out,
        aborted,
        duration_ms: started.elapsed().as_millis() as u64,
        output,
        total_output_chars,
        truncated,
    })
}

pub struct BackgroundResult {
    pub ok: bool,
    pub pid: Option<u32>,
    pub log_file: String,
    pub exited: bool,
    pub exit_code: Option<i32>,
    pub signal: Option<String>,
    pub log: String,
    pub error: Option<String>,
}

fn read_log_file(log_file: &Path, max_chars: usize) -> String {
    let Ok(meta) = fs::metadata(log_file) else {
        return String::new();
    };
    if meta.len() == 0 {
        return String::new();
    }
    let bytes = fs::read(log_file).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let limit = max_chars.max(500);
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= limit {
        return text;
    }
    let head_limit = (limit as f64 * 0.55).ceil() as usize;
    let tail_limit = limit - head_limit;
    let head: String = chars[..head_limit].iter().collect();
    let tail: String = chars[chars.len() - tail_limit..].iter().collect();
    let omitted_bytes = bytes.len().saturating_sub(head.len() + tail.len());
    format!("{head}\n…[{omitted_bytes} bytes of log omitted]…\n{tail}")
}

pub async fn start_background_command(
    command: &str,
    cwd: &Path,
    log_dir: &Path,
    probe_ms: u64,
    max_output_chars: usize,
) -> AppResult<BackgroundResult> {
    validate_command(command)?;
    fs::create_dir_all(log_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(log_dir, fs::Permissions::from_mode(0o700));
    }
    let stamp = chrono::Utc::now()
        .format("%Y%m%d%H%M%S")
        .to_string();
    let uid = &Uuid::new_v4().to_string()[..8];
    let log_file = log_dir.join(format!("terminal-{stamp}-{uid}.log"));
    let log_handle = fs::File::create(&log_file)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&log_file, fs::Permissions::from_mode(0o600));
    }
    let stderr_handle = log_handle.try_clone()?;
    let mut cmd = shell_command(command);
    apply_env(&mut cmd, None);
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_handle))
        .stderr(Stdio::from(stderr_handle));
    detach(&mut cmd);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return Ok(BackgroundResult {
                ok: false,
                pid: None,
                log_file: log_file.to_string_lossy().to_string(),
                exited: true,
                exit_code: None,
                signal: None,
                log: String::new(),
                error: Some(err.to_string()),
            });
        }
    };
    let pid = child.id();
    tokio::time::sleep(Duration::from_millis(probe_ms.max(0))).await;
    let early_status = child.try_wait().ok().flatten();
    let log = read_log_file(&log_file, max_output_chars);
    if let Some(status) = early_status {
        #[cfg(unix)]
        let signal = {
            use std::os::unix::process::ExitStatusExt;
            status.signal().map(|sig| format!("SIG{sig}"))
        };
        #[cfg(not(unix))]
        let signal: Option<String> = None;
        return Ok(BackgroundResult {
            ok: status.code() == Some(0),
            pid,
            log_file: log_file.to_string_lossy().to_string(),
            exited: true,
            exit_code: status.code(),
            signal,
            log,
            error: None,
        });
    }
    // Detach: dropping the Child handle does not kill the process.
    drop(child);
    Ok(BackgroundResult {
        ok: true,
        pid,
        log_file: log_file.to_string_lossy().to_string(),
        exited: false,
        exit_code: None,
        signal: None,
        log,
        error: None,
    })
}

#[allow(dead_code)]
fn _flush_writer(mut writer: impl Write) {
    let _ = writer.flush();
}
