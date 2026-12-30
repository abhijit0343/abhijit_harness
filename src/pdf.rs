use crate::error::{AppError, AppResult};
use regex::Regex;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use uuid::Uuid;

fn escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn safe_href(url: &str) -> Option<&str> {
    let lower = url.to_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:")
        || url.starts_with('#')
    {
        Some(url)
    } else {
        None
    }
}

fn render_inline(raw: &str) -> String {
    // Code spans first, using null-delimited placeholders like the original.
    let mut spans: Vec<String> = Vec::new();
    let mut text = String::new();
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '`' {
            if let Some(rel_end) = chars[i + 1..].iter().position(|c| *c == '`') {
                let end = i + 1 + rel_end;
                if end > i + 1 {
                    let code: String = chars[i + 1..end].iter().collect();
                    spans.push(format!("<code>{}</code>", escape_html(&code)));
                    text.push('\u{0000}');
                    text.push_str(&(spans.len() - 1).to_string());
                    text.push('\u{0000}');
                    i = end + 1;
                    continue;
                }
            }
        }
        text.push(chars[i]);
        i += 1;
    }
    let mut text = escape_html(&text);

    let re_image = Regex::new(r"!\[([^\]]*)\]\(([^)\s]+)\)").unwrap();
    text = re_image.replace_all(&text, "$1").to_string();

    let re_link = Regex::new(r"\[([^\]]+)\]\(([^)\s]+)\)").unwrap();
    text = re_link
        .replace_all(&text, |caps: &regex::Captures| {
            let label = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let url = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            match safe_href(url) {
                Some(href) => format!("<a href=\"{href}\">{label}</a>"),
                None => label.to_string(),
            }
        })
        .to_string();

    let replacements: [(&str, &str); 6] = [
        (r"\*\*\*([^*]+)\*\*\*", "<strong><em>$1</em></strong>"),
        (r"\*\*([^*]+)\*\*", "<strong>$1</strong>"),
        (r"__([^_]+)__", "<strong>$1</strong>"),
        (r"(^|[\s(])\*([^*\n]+)\*", "$1<em>$2</em>"),
        (r"(^|[\s(])_([^_\n]+)_", "$1<em>$2</em>"),
        (r"~~([^~]+)~~", "<del>$1</del>"),
    ];
    for (pattern, replacement) in replacements {
        text = Regex::new(pattern)
            .unwrap()
            .replace_all(&text, replacement)
            .to_string();
    }
    let re_placeholder = Regex::new(r"\u{0000}(\d+)\u{0000}").unwrap();
    text = re_placeholder
        .replace_all(&text, |caps: &regex::Captures| {
            let idx = caps
                .get(1)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            spans.get(idx).cloned().unwrap_or_default()
        })
        .to_string();
    text
}

fn is_table_separator(line: &str) -> bool {
    let re = Regex::new(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$").unwrap();
    re.is_match(line)
}

fn table_header_at(lines: &[String], index: usize) -> bool {
    index + 1 < lines.len() && lines[index].contains('|') && is_table_separator(&lines[index + 1])
}

fn starts_block(lines: &[String], index: usize) -> bool {
    let line = &lines[index];
    if line.trim().is_empty() {
        return true;
    }
    if Regex::new(r"^\s*(```|~~~)")
        .unwrap()
        .is_match(line)
    {
        return true;
    }
    if Regex::new(r"^\s{0,3}#{1,6}\s+")
        .unwrap()
        .is_match(line)
    {
        return true;
    }
    if is_hr(line) {
        return true;
    }
    if Regex::new(r"^\s{0,3}>\s?")
        .unwrap()
        .is_match(line)
    {
        return true;
    }
    if Regex::new(r"^\s*([-*+]|\d+[.)])\s+")
        .unwrap()
        .is_match(line)
    {
        return true;
    }
    table_header_at(lines, index)
}

fn is_hr(line: &str) -> bool {
    // Equivalent to /^\s{0,3}([-*_])(\s*\1){2,}\s*$/ (Rust regex lacks backreferences).
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    while i < chars.len() && chars[i].is_whitespace() && i < 3 {
        i += 1;
    }
    if i >= chars.len() || !matches!(chars[i], '-' | '*' | '_') {
        return false;
    }
    let marker = chars[i];
    let mut count = 1usize;
    i += 1;
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    while i < chars.len() && chars[i] == marker {
        count += 1;
        i += 1;
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
    }
    count >= 3 && i == chars.len()
}

fn split_table_row(row: &str) -> Vec<String> {
    let trimmed = row.trim();
    let trimmed = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let trimmed = trimmed.strip_suffix('|').unwrap_or(trimmed);
    trimmed.split('|').map(|cell| cell.trim().to_string()).collect()
}

pub fn markdown_to_html(markdown: &str) -> String {
    let normalized = markdown.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<String> = normalized.split('\n').map(|s| s.to_string()).collect();
    let mut html: Vec<String> = Vec::new();
    let mut i = 0usize;

    let re_blank = Regex::new(r"^\s*$").unwrap();
    let re_fence = Regex::new(r"^\s*(```|~~~)").unwrap();
    let re_heading = Regex::new(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$").unwrap();
    let re_quote = Regex::new(r"^\s{0,3}>\s?").unwrap();
    let re_quote_prefix = Regex::new(r"^\s{0,3}>\s?").unwrap();
    let re_list = Regex::new(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$").unwrap();

    while i < lines.len() {
        let line = &lines[i];

        if re_blank.is_match(line) {
            i += 1;
            continue;
        }

        if let Some(caps) = re_fence.captures(line) {
            let marker = caps.get(1).map(|m| m.as_str()).unwrap_or("```").to_string();
            let closing = Regex::new(&format!(r"^\s*{}\s*$", regex::escape(&marker))).unwrap();
            let mut code = Vec::new();
            i += 1;
            while i < lines.len() && !closing.is_match(&lines[i]) {
                code.push(lines[i].clone());
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            html.push(format!(
                "<pre><code>{}</code></pre>",
                escape_html(&code.join("\n"))
            ));
            continue;
        }

        if let Some(caps) = re_heading.captures(line) {
            let level = caps.get(1).map(|m| m.as_str().len()).unwrap_or(1);
            let content = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            html.push(format!("<h{level}>{}</h{level}>", render_inline(content)));
            i += 1;
            continue;
        }

        if is_hr(line) {
            html.push("<hr>".into());
            i += 1;
            continue;
        }

        if table_header_at(&lines, i) {
            let headers = split_table_row(line);
            i += 2;
            let mut rows: Vec<Vec<String>> = Vec::new();
            while i < lines.len() && !lines[i].trim().is_empty() && lines[i].contains('|') {
                rows.push(split_table_row(&lines[i]));
                i += 1;
            }
            let head = headers
                .iter()
                .map(|cell| format!("<th>{}</th>", render_inline(cell)))
                .collect::<String>();
            let body = rows
                .iter()
                .map(|row| {
                    let cells = headers
                        .iter()
                        .enumerate()
                        .map(|(col, _)| {
                            let cell = row.get(col).map(|s| s.as_str()).unwrap_or("");
                            format!("<td>{}</td>", render_inline(cell))
                        })
                        .collect::<String>();
                    format!("<tr>{cells}</tr>")
                })
                .collect::<String>();
            html.push(format!(
                "<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
            ));
            continue;
        }

        if re_quote.is_match(line) {
            let mut quoted = Vec::new();
            while i < lines.len() && re_quote.is_match(&lines[i]) {
                quoted.push(
                    re_quote_prefix
                        .replace(&lines[i], "")
                        .to_string(),
                );
                i += 1;
            }
            html.push(format!(
                "<blockquote>{}</blockquote>",
                markdown_to_html(&quoted.join("\n"))
            ));
            continue;
        }

        if let Some(list_start) = re_list.captures(line) {
            let base_indent = list_start.get(1).map(|m| m.as_str().len()).unwrap_or(0);
            let marker = list_start.get(2).map(|m| m.as_str()).unwrap_or("-");
            let ordered = marker.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false);
            let mut items: Vec<String> = Vec::new();
            let mut current: Option<String> = None;
            while i < lines.len() {
                if let Some(item_match) = re_list.captures(&lines[i]) {
                    let indent = item_match.get(1).map(|m| m.as_str().len()).unwrap_or(0);
                    let item_marker = item_match.get(2).map(|m| m.as_str()).unwrap_or("");
                    let item_ordered = item_marker
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_digit())
                        .unwrap_or(false);
                    if indent == base_indent && item_ordered == ordered {
                        if let Some(prev) = current.take() {
                            items.push(prev);
                        }
                        current = Some(
                            item_match
                                .get(3)
                                .map(|m| m.as_str().to_string())
                                .unwrap_or_default(),
                        );
                        i += 1;
                        continue;
                    }
                }
                let is_indented = lines[i].starts_with(char::is_whitespace);
                if current.is_some() && !lines[i].trim().is_empty() && is_indented {
                    if let Some(prev) = current.as_mut() {
                        prev.push(' ');
                        prev.push_str(lines[i].trim());
                    }
                    i += 1;
                    continue;
                }
                if current.is_some() && lines[i].trim().is_empty() && i + 1 < lines.len() {
                    if let Some(next) = re_list.captures(&lines[i + 1]) {
                        let indent = next.get(1).map(|m| m.as_str().len()).unwrap_or(0);
                        let next_marker = next.get(2).map(|m| m.as_str()).unwrap_or("");
                        let next_ordered = next_marker
                            .chars()
                            .next()
                            .map(|c| c.is_ascii_digit())
                            .unwrap_or(false);
                        if indent == base_indent && next_ordered == ordered {
                            i += 1;
                            continue;
                        }
                    }
                }
                break;
            }
            if let Some(prev) = current.take() {
                items.push(prev);
            }
            let tag = if ordered { "ol" } else { "ul" };
            let body = items
                .iter()
                .map(|item| format!("<li>{}</li>", render_inline(item)))
                .collect::<String>();
            html.push(format!("<{tag}>{body}</{tag}>"));
            continue;
        }

        let mut paragraph = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            if !paragraph.is_empty() && starts_block(&lines, i) {
                break;
            }
            paragraph.push(lines[i].trim().to_string());
            i += 1;
        }
        html.push(format!("<p>{}</p>", render_inline(&paragraph.join("\n"))));
    }

    html.join("\n")
}

const DOCUMENT_CSS: &str = r##"
@page { size: A4; margin: 20mm 18mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  margin: 0;
  font-family: "Inter", "Noto Sans", "DejaVu Sans", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.62;
  color: #1f2937;
  background: #ffffff;
}
h1, h2, h3, h4, h5, h6 {
  margin: 1.5em 0 0.6em;
  font-weight: 700;
  line-height: 1.22;
  color: #0f172a;
  break-after: avoid;
}
h1 {
  font-size: 27pt;
  letter-spacing: -0.02em;
  margin-top: 0;
  margin-bottom: 0.35em;
  padding-bottom: 0.35em;
  border-bottom: 3px solid #1d4ed8;
}
h1 + p:has(> em:only-child) {
  margin: -0.1em 0 1.5em;
  padding-bottom: 1em;
  border-bottom: 1px solid #e2e8f0;
}
h1 + p > em:only-child {
  font-size: 12.5pt;
  color: #475569;
  font-style: italic;
  line-height: 1.45;
}
h2 {
  font-size: 16pt;
  color: #0b3b8c;
  letter-spacing: -0.01em;
  padding-bottom: 0.28em;
  border-bottom: 1px solid #dbe4f0;
  margin-top: 1.7em;
}
h3 { font-size: 12.5pt; color: #16325c; margin-top: 1.35em; }
h4 { font-size: 11pt; color: #1e293b; }
h5, h6 { font-size: 10.5pt; color: #334155; }
p { margin: 0 0 0.85em; orphans: 3; widows: 3; overflow-wrap: break-word; }
strong { color: #0f172a; font-weight: 700; }
ul, ol { margin: 0 0 1em; padding-left: 1.4em; }
li { margin: 0.3em 0; padding-left: 0.15em; overflow-wrap: break-word; }
li::marker { color: #1d4ed8; font-weight: 600; }
li > p { margin: 0.2em 0; }
code {
  font-family: "JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", Consolas, monospace;
  font-size: 0.88em;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  padding: 0.1em 0.34em;
  border-radius: 4px;
  color: #0f172a;
}
pre {
  margin: 0 0 1.1em;
  padding: 12px 14px;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 7px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  break-inside: avoid;
}
pre code { background: none; border: none; color: inherit; padding: 0; font-size: 9pt; line-height: 1.5; }
blockquote {
  margin: 1.1em 0;
  padding: 10px 14px;
  background: #f1f6ff;
  border-left: 4px solid #1d4ed8;
  border-radius: 0 6px 6px 0;
  color: #1e3a5f;
  break-inside: avoid;
}
blockquote p { margin: 0 0 0.4em; }
blockquote > :last-child { margin-bottom: 0; }
table {
  width: 100%;
  margin: 0.4em 0 1.2em;
  border-collapse: collapse;
  font-size: 9.5pt;
  line-height: 1.45;
  break-inside: avoid;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { padding: 8px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid #e2e8f0; }
th { background: #16325c; color: #ffffff; font-weight: 600; letter-spacing: 0.01em; border-bottom: 2px solid #16325c; }
tbody tr:nth-child(even) { background: #f8fafc; }
hr { margin: 1.8em 0; border: none; border-top: 1px solid #e2e8f0; }
a { color: #1d4ed8; text-decoration: underline; text-decoration-color: #93c5fd; overflow-wrap: anywhere; }
del { color: #6b7280; }
img { max-width: 100%; }
"##;

pub fn build_document_html(title: &str, markdown: &str) -> String {
    let safe_title = escape_html(if title.is_empty() { "Document" } else { title });
    let content = markdown_to_html(markdown);
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{safe_title}</title>\n<style>{DOCUMENT_CSS}</style>\n</head>\n<body>\n<main class=\"document\">\n{content}\n</main>\n</body>\n</html>\n"
    )
}

fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

pub fn find_browser(env: &HashMap<String, String>) -> AppResult<Option<String>> {
    if let Some(configured) = env
        .get("YANTRA_CHROME")
        .or_else(|| env.get("ABHI_CHROME"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        if is_executable(Path::new(configured)) {
            return Ok(Some(configured.to_string()));
        }
        return Err(AppError::new(
            500,
            format!("Configured Chrome path is not an executable file: {configured}"),
        ));
    }
    let commands = [
        "google-chrome-stable",
        "google-chrome",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
        "chrome.exe",
        "msedge.exe",
        "chromium.exe",
    ];
    let env_path = env.get("PATH").cloned();
    let sys_path = std::env::var("PATH").ok();
    let path_var = env_path.as_deref().or(sys_path.as_deref());
    if let Some(path_var) = path_var {
        for name in commands {
            for dir in std::env::split_paths(path_var) {
                let candidate = dir.join(name);
                if is_executable(&candidate) {
                    return Ok(Some(candidate.to_string_lossy().to_string()));
                }
            }
        }
    }
    let static_paths = [
        "/usr/bin/google-chrome-stable",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/snap/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    ];
    for candidate in static_paths {
        if is_executable(Path::new(candidate)) {
            return Ok(Some(candidate.to_string()));
        }
    }
    Ok(None)
}

fn file_url(path: &Path) -> String {
    let raw = path.to_string_lossy().replace(' ', "%20");
    if raw.starts_with('/') {
        format!("file://{raw}")
    } else {
        format!("file:///{raw}")
    }
}

pub async fn render_pdf_from_html(
    html: &str,
    env: &HashMap<String, String>,
    timeout_ms: u64,
) -> AppResult<Vec<u8>> {
    let browser = find_browser(env)?.ok_or_else(|| {
        AppError::new(
            500,
            "No Chrome or Chromium browser was found. Install Google Chrome/Chromium or set YANTRA_CHROME to the browser executable.",
        )
    })?;
    let tmp_dir = std::env::temp_dir().join(format!("yantra-pdf-{}", Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir)?;
    let html_path = tmp_dir.join("document.html");
    let pdf_path = tmp_dir.join("document.pdf");
    let result = async {
        fs::write(&html_path, html)?;
        let args = [
            "--headless=new".to_string(),
            "--disable-gpu".to_string(),
            "--no-sandbox".to_string(),
            "--disable-dev-shm-usage".to_string(),
            "--disable-extensions".to_string(),
            "--disable-background-networking".to_string(),
            "--disable-sync".to_string(),
            "--mute-audio".to_string(),
            "--no-first-run".to_string(),
            "--disable-default-apps".to_string(),
            "--no-pdf-header-footer".to_string(),
            format!("--user-data-dir={}", tmp_dir.join("profile").display()),
            format!("--print-to-pdf={}", pdf_path.display()),
            file_url(&html_path),
        ];
        let mut cmd = tokio::process::Command::new(&browser);
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        let child = cmd.spawn().map_err(|err| {
            AppError::new(500, format!("Could not start the browser: {err}"))
        })?;
        let output = tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output())
            .await
            .map_err(|_| AppError::new(500, "PDF rendering timed out."))?
            .map_err(|err| AppError::new(500, err.to_string()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = stderr.trim();
            let detail = if detail.is_empty() {
                String::new()
            } else {
                let tail: String = detail
                    .chars()
                    .rev()
                    .take(500)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                format!(": {tail}")
            };
            return Err(AppError::new(
                500,
                format!("Browser exited with code {}{detail}", output.status.code().unwrap_or(-1)),
            ));
        }
        let pdf = fs::read(&pdf_path)?;
        if !pdf.starts_with(b"%PDF-") {
            return Err(AppError::new(
                500,
                "The browser did not produce a valid PDF file.",
            ));
        }
        Ok(pdf)
    }
    .await;
    let _ = fs::remove_dir_all(&tmp_dir);
    result
}

pub async fn generate_pdf(
    markdown: &str,
    title: &str,
    env: &HashMap<String, String>,
) -> AppResult<Vec<u8>> {
    let html = build_document_html(title, markdown);
    render_pdf_from_html(&html, env, 30000).await
}

#[allow(dead_code)]
pub fn _unused(_: PathBuf) {}
