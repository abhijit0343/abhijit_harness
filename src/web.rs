use crate::error::{AppError, AppResult};
use fancy_regex::Regex as FancyRegex;
use futures_util::StreamExt;
use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use url::Url;
use uuid::Uuid;

pub const WEB_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const SEARCH_TIMEOUT_MS: u64 = 15000;
const FETCH_TIMEOUT_MS: u64 = 20000;
const MAX_REDIRECTS: usize = 5;
const MAX_HTML_BYTES: usize = 2 * 1024 * 1024;
const MAX_PDF_BYTES: usize = 15 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub struct WebSearch {
    pub provider: &'static str,
    pub results: Vec<SearchResult>,
    pub fallback: bool,
}

pub struct FetchedPage {
    pub url: String,
    pub title: String,
    pub text: String,
    pub truncated: bool,
    pub total_chars: usize,
    pub content_type: String,
}

fn named_entity(code: &str) -> Option<&'static str> {
    Some(match code {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        "nbsp" => " ",
        "ndash" => "–",
        "mdash" => "—",
        "hellip" => "…",
        "lsquo" => "‘",
        "rsquo" => "’",
        "ldquo" => "“",
        "rdquo" => "”",
        "laquo" => "«",
        "raquo" => "»",
        "copy" => "©",
        "reg" => "®",
        "trade" => "™",
        "middot" => "·",
        "bull" => "•",
        "deg" => "°",
        "times" => "×",
        "divide" => "÷",
        "euro" => "€",
        "pound" => "£",
        "yen" => "¥",
        _ => return None,
    })
}

pub fn decode_html_entities(text: &str) -> String {
    let re = Regex::new(r"&(#x?[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);").unwrap();
    re.replace_all(text, |caps: &regex::Captures| {
        let code = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if let Some(rest) = code.strip_prefix('#') {
            let (radix, digits) = if let Some(hex) = rest.strip_prefix('x').or_else(|| rest.strip_prefix('X')) {
                (16, hex)
            } else {
                (10, rest)
            };
            if let Ok(num) = u32::from_str_radix(digits, radix) {
                if num > 0 && num <= 0x10ffff {
                    if let Some(ch) = char::from_u32(num) {
                        return ch.to_string();
                    }
                }
            }
            return caps.get(0).unwrap().as_str().to_string();
        }
        named_entity(&code.to_lowercase())
            .map(|s| s.to_string())
            .unwrap_or_else(|| caps.get(0).unwrap().as_str().to_string())
    })
    .to_string()
}

fn strip_html_inline(html: &str) -> String {
    let re_tag = Regex::new(r"<[^>]*>").unwrap();
    let re_space = Regex::new(r"\s+").unwrap();
    let stripped = re_tag.replace_all(html, " ");
    decode_html_entities(&re_space.replace_all(&stripped, " "))
        .trim()
        .to_string()
}

fn extract_title(html: &str) -> String {
    let patterns = [
        r#"(?is)<meta\b[^>]*\bproperty=["']og:title["'][^>]*\bcontent=["']([^"']+)["'][^>]*>"#,
        r#"(?is)<meta\b[^>]*\bcontent=["']([^"']+)["'][^>]*\bproperty=["']og:title["'][^>]*>"#,
        r#"(?is)<meta\b[^>]*\bname=["']twitter:title["'][^>]*\bcontent=["']([^"']+)["'][^>]*>"#,
        r#"(?is)<title\b[^>]*>([\s\S]*?)</title\s*>"#,
    ];
    for pattern in patterns {
        if let Ok(re) = Regex::new(pattern) {
            if let Some(caps) = re.captures(html) {
                if let Some(m) = caps.get(1) {
                    let title = strip_html_inline(m.as_str());
                    if !title.is_empty() {
                        return title;
                    }
                }
            }
        }
    }
    String::new()
}

fn pick_readable_html(html: &str) -> String {
    for tag in ["article", "main"] {
        if let Ok(re) = Regex::new(&format!(r"(?is)<{tag}\b[^>]*>([\s\S]*?)</{tag}\s*>")) {
            let best = re
                .captures_iter(html)
                .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
                .max_by_key(|s| strip_html_inline(s).chars().count());
            if let Some(best) = best {
                if strip_html_inline(&best).chars().count() > 300 {
                    return best;
                }
            }
        }
    }
    if let Ok(re) = Regex::new(r"(?is)<body\b[^>]*>([\s\S]*?)</body\s*>") {
        if let Some(caps) = re.captures(html) {
            if let Some(m) = caps.get(1) {
                return m.as_str().to_string();
            }
        }
    }
    html.to_string()
}

pub fn html_to_text(html: &str) -> String {
    let mut text = html.to_string();
    let f = |pattern: &str, source: &str, rep: &str| -> String {
        FancyRegex::new(pattern)
            .ok()
            .map(|re| re.replace_all(source, rep).into_owned())
            .unwrap_or_else(|| source.to_string())
    };
    text = f(r"(?s)<!--[\s\S]*?-->", &text, " ");
    text = f(
        r"(?is)<(script|style|noscript|svg|template|canvas|iframe)\b[^>]*>[\s\S]*?</\1\s*>",
        &text,
        " ",
    );
    text = f(
        r"(?is)<(nav|footer|aside|form)\b[^>]*>[\s\S]*?</\1\s*>",
        &text,
        " ",
    );
    text = f(r"(?i)<\s*br\s*/?>", &text, "\n");
    text = f(r"(?i)<\s*li\b[^>]*>", &text, "\n- ");
    text = f(
        r"(?i)</(p|div|section|article|main|ul|ol|li|h[1-6]|tr|table|blockquote|pre|dt|dd|figcaption|header|body)\s*>",
        &text,
        "\n",
    );
    text = f(r"(?i)</(td|th)\s*>", &text, " | ");
    text = f(r"</?[a-zA-Z][^>]*>", &text, " ");
    text = decode_html_entities(&text);
    text = text.replace("\r\n", "\n").replace('\r', "\n");
    let re_ws = Regex::new(r"[ \t\x0c\x0b]+").unwrap();
    text = re_ws.replace_all(&text, " ").to_string();
    let re_line = Regex::new(r" *\n *").unwrap();
    text = re_line.replace_all(&text, "\n").to_string();
    let re_nl = Regex::new(r"\n{3,}").unwrap();
    re_nl.replace_all(&text, "\n\n").trim().to_string()
}

fn parse_anchor_attributes(raw: &str) -> HashMap<String, String> {
    let re = Regex::new(r#"([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))"#).unwrap();
    let mut attrs = HashMap::new();
    for caps in re.captures_iter(raw) {
        let key = caps
            .get(1)
            .map(|m| m.as_str().to_lowercase())
            .unwrap_or_default();
        let value = caps
            .get(2)
            .or_else(|| caps.get(3))
            .or_else(|| caps.get(4))
            .map(|m| decode_html_entities(m.as_str()))
            .unwrap_or_default();
        attrs.insert(key, value);
    }
    attrs
}

struct Anchor {
    attrs: HashMap<String, String>,
    text: String,
}

fn collect_anchors(html: &str) -> Vec<Anchor> {
    let re = Regex::new(r"(?is)<a\b([^>]*)>([\s\S]*?)</a\s*>").unwrap();
    re.captures_iter(html)
        .map(|caps| Anchor {
            attrs: parse_anchor_attributes(caps.get(1).map(|m| m.as_str()).unwrap_or("")),
            text: strip_html_inline(caps.get(2).map(|m| m.as_str()).unwrap_or("")),
        })
        .collect()
}

fn domain_is(host: &str, domain: &str) -> bool {
    host == domain || host.ends_with(&format!(".{domain}"))
}

fn normalize_result_url(raw: &str) -> String {
    let mut value = raw.trim().to_string();
    if value.is_empty() {
        return String::new();
    }
    if value.starts_with("//") {
        value = format!("https:{value}");
    }
    let Ok(mut url) = Url::parse(&value) else {
        return String::new();
    };
    let host = url.host_str().unwrap_or("").to_lowercase();
    if domain_is(&host, "duckduckgo.com") && url.path().starts_with("/l/") {
        let target = url
            .query_pairs()
            .find(|(k, _)| k == "uddg")
            .map(|(_, v)| v.to_string())
            .unwrap_or_default();
        if target.is_empty() {
            return String::new();
        }
        let Ok(next) = Url::parse(&target) else {
            return String::new();
        };
        url = next;
    }
    if !matches!(url.scheme(), "http" | "https") {
        return String::new();
    }
    let host = url.host_str().unwrap_or("").to_lowercase();
    if domain_is(&host, "duckduckgo.com") && (url.path().starts_with("/y.js") || url.path().starts_with("/l/")) {
        return String::new();
    }
    if domain_is(&host, "bing.com") && url.path().starts_with("/aclick") {
        return String::new();
    }
    url.set_fragment(None);
    url.to_string()
}

pub fn parse_duckduckgo_html(html: &str, limit: usize) -> Vec<SearchResult> {
    let anchors = collect_anchors(html);
    let mut snippet_by_url: HashMap<String, String> = HashMap::new();
    let mut snippet_list: Vec<String> = Vec::new();
    for anchor in &anchors {
        if anchor
            .attrs
            .get("class")
            .map(|c| Regex::new(r"\bresult__snippet\b").unwrap().is_match(c))
            .unwrap_or(false)
        {
            let url = normalize_result_url(anchor.attrs.get("href").map(|s| s.as_str()).unwrap_or(""));
            if !url.is_empty() {
                snippet_by_url.insert(url.clone(), anchor.text.clone());
            }
            snippet_list.push(anchor.text.clone());
        }
    }
    let re_a = Regex::new(r"\bresult__a\b").unwrap();
    let mut results = Vec::new();
    let mut seen = HashSet::new();
    let mut snippet_index = 0usize;
    for anchor in &anchors {
        if !anchor
            .attrs
            .get("class")
            .map(|c| re_a.is_match(c))
            .unwrap_or(false)
        {
            continue;
        }
        let url = normalize_result_url(anchor.attrs.get("href").map(|s| s.as_str()).unwrap_or(""));
        if url.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        let snippet = snippet_by_url
            .get(&url)
            .cloned()
            .or_else(|| snippet_list.get(snippet_index).cloned())
            .unwrap_or_default();
        snippet_index += 1;
        let title = if anchor.text.is_empty() {
            url.clone()
        } else {
            anchor.text.clone()
        };
        results.push(SearchResult {
            title,
            url,
            snippet,
        });
        if results.len() >= limit {
            break;
        }
    }
    results
}

fn http_client(timeout_ms: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_millis(timeout_ms))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

async fn search_duckduckgo(
    query: &str,
    limit: usize,
    cancel: CancellationToken,
) -> AppResult<Vec<SearchResult>> {
    let client = http_client(SEARCH_TIMEOUT_MS);
    let req = client
        .post("https://html.duckduckgo.com/html/")
        .header("User-Agent", WEB_USER_AGENT)
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.9")
        .form(&[("q", query), ("kl", "us-en")])
        .send();
    let response = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::aborted()),
        res = req => res.map_err(|e| AppError::new(502, format!("DuckDuckGo request failed: {e}")))?,
    };
    if !response.status().is_success() {
        return Err(AppError::new(
            502,
            format!("DuckDuckGo returned HTTP {}.", response.status().as_u16()),
        ));
    }
    let html = response.text().await.map_err(|e| AppError::new(502, e.to_string()))?;
    let lower = html.to_lowercase();
    if lower.contains("anomaly") && !html.contains("result__") {
        return Err(AppError::new(502, "DuckDuckGo asked for verification."));
    }
    Ok(parse_duckduckgo_html(&html, limit))
}

async fn search_wikipedia(
    query: &str,
    limit: usize,
    cancel: CancellationToken,
) -> AppResult<Vec<SearchResult>> {
    let client = http_client(SEARCH_TIMEOUT_MS);
    let req = client
        .get("https://en.wikipedia.org/w/api.php")
        .header("User-Agent", WEB_USER_AGENT)
        .header("Accept", "application/json")
        .query(&[
            ("action", "query"),
            ("list", "search"),
            ("srsearch", query),
            ("format", "json"),
            ("srlimit", &limit.to_string()),
            ("origin", "*"),
        ])
        .send();
    let response = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::aborted()),
        res = req => res.map_err(|e| AppError::new(502, format!("Wikipedia request failed: {e}")))?,
    };
    if !response.status().is_success() {
        return Err(AppError::new(
            502,
            format!("Wikipedia returned HTTP {}.", response.status().as_u16()),
        ));
    }
    let data: Value = response.json().await.map_err(|e| AppError::new(502, e.to_string()))?;
    let hits = data
        .pointer("/query/search")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    Ok(hits
        .into_iter()
        .take(limit)
        .map(|hit| {
            let title = hit
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .replace('_', " ");
            let encoded = percent_encoding::utf8_percent_encode(
                &title.replace(' ', "_"),
                percent_encoding::NON_ALPHANUMERIC,
            )
            .to_string();
            let snippet = strip_html_inline(
                hit.get("snippet").and_then(|v| v.as_str()).unwrap_or(""),
            );
            SearchResult {
                url: format!("https://en.wikipedia.org/wiki/{encoded}"),
                title,
                snippet,
            }
        })
        .collect())
}

pub async fn search_web(
    query: &str,
    limit: usize,
    cancel: CancellationToken,
) -> AppResult<WebSearch> {
    let q: String = query.trim().chars().take(400).collect();
    if q.is_empty() {
        return Err(AppError::bad_request("Search query cannot be empty."));
    }
    let max = limit.clamp(1, 8);
    let primary_error: Option<String>;
    match search_duckduckgo(&q, max, cancel.clone()).await {
        Ok(results) if !results.is_empty() => {
            return Ok(WebSearch {
                provider: "duckduckgo",
                results,
                fallback: false,
            })
        }
        Ok(_) => primary_error = Some("DuckDuckGo returned no results.".into()),
        Err(err) => {
            if err.aborted || cancel.is_cancelled() {
                return Err(AppError::aborted());
            }
            primary_error = Some(err.message);
        }
    }
    match search_wikipedia(&q, max, cancel.clone()).await {
        Ok(results) if !results.is_empty() => {
            return Ok(WebSearch {
                provider: "wikipedia",
                results,
                fallback: true,
            })
        }
        Err(err) => {
            if err.aborted || cancel.is_cancelled() {
                return Err(AppError::aborted());
            }
        }
        _ => {}
    }
    Err(AppError::new(
        502,
        format!(
            "Web search failed for \"{q}\"{}",
            primary_error
                .map(|m| format!(": {m}"))
                .unwrap_or_default()
        ),
    ))
}

pub fn is_private_address(address: &str) -> bool {
    let value = address.trim().to_lowercase();
    let value = value.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = IpAddr::from_str(value) {
        return match ip {
            IpAddr::V4(v4) => {
                let parts = v4.octets();
                let (a, b) = (parts[0], parts[1]);
                a == 0
                    || a == 10
                    || a == 127
                    || (a == 100 && (64..=127).contains(&b))
                    || (a == 169 && b == 254)
                    || (a == 172 && (16..=31).contains(&b))
                    || (a == 192 && b == 168)
                    || (a == 192 && b == 0)
                    || (a == 198 && (b == 18 || b == 19))
                    || a >= 224
            }
            IpAddr::V6(v6) => {
                let zone_free = value.split('%').next().unwrap_or(value);
                if zone_free == "::" || zone_free == "::1" {
                    return true;
                }
                if let Some(tail) = zone_free.strip_prefix("::ffff:") {
                    if let Ok(v4) = tail.parse::<std::net::Ipv4Addr>() {
                        return is_private_address(&v4.to_string());
                    }
                    let pieces: Vec<&str> = tail.split(':').collect();
                    if pieces.len() == 2 {
                        if let (Ok(hi), Ok(lo)) = (
                            u16::from_str_radix(pieces[0], 16),
                            u16::from_str_radix(pieces[1], 16),
                        ) {
                            let addr = format!("{}.{}.{}.{}", hi >> 8, hi & 255, lo >> 8, lo & 255);
                            return is_private_address(&addr);
                        }
                    }
                    return true;
                }
                if !zone_free.starts_with('2') && !zone_free.starts_with('3') {
                    return true;
                }
                if zone_free.starts_with("2001:db8") {
                    return true;
                }
                let _ = v6;
                false
            }
        };
    }
    true
}

fn is_blocked_hostname(hostname: &str) -> bool {
    let host = hostname
        .to_lowercase()
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    if host.is_empty() {
        return true;
    }
    host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".home.arpa")
        || host == "metadata.google.internal"
}

pub async fn validate_public_url(input: &str) -> AppResult<Url> {
    let mut value = input.trim().to_string();
    if value.is_empty() {
        return Err(AppError::bad_request("URL cannot be empty."));
    }
    if !Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
        .unwrap()
        .is_match(&value)
    {
        value = format!("https://{value}");
    }
    let url = Url::parse(&value)
        .map_err(|_| AppError::bad_request(format!("That is not a valid URL: {input}")))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(AppError::bad_request(
            "Only http:// and https:// URLs can be fetched.",
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(AppError::bad_request(
            "URLs with embedded credentials are not allowed.",
        ));
    }
    let hostname = url
        .host_str()
        .unwrap_or("")
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    if is_blocked_hostname(&hostname) {
        return Err(AppError::bad_request(format!(
            "Refusing to fetch local or private host \"{hostname}\"."
        )));
    }
    if let Ok(ip) = IpAddr::from_str(&hostname) {
        if is_private_address(&ip.to_string()) {
            return Err(AppError::bad_request(format!(
                "Refusing to fetch local or private address \"{hostname}\"."
            )));
        }
        return Ok(url);
    }
    let lookup = tokio::net::lookup_host((hostname.as_str(), 80)).await;
    let Ok(addrs) = lookup else {
        return Err(AppError::bad_request(format!(
            "Could not resolve hostname \"{hostname}\"."
        )));
    };
    let addresses: Vec<String> = addrs.map(|addr| addr.ip().to_string()).collect();
    if addresses.is_empty() {
        return Err(AppError::bad_request(format!(
            "Could not resolve hostname \"{hostname}\"."
        )));
    }
    if addresses.iter().any(|addr| is_private_address(addr)) {
        return Err(AppError::bad_request(format!(
            "Refusing to fetch \"{hostname}\" because it resolves to a local or private address."
        )));
    }
    Ok(url)
}

fn clean_document_text(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let re_ws = Regex::new(r"[ \t\x0c\x0b]+").unwrap();
    let text = re_ws.replace_all(&text, " ").to_string();
    let re_line = Regex::new(r" *\n *").unwrap();
    let text = re_line.replace_all(&text, "\n").to_string();
    let re_nl = Regex::new(r"\n{3,}").unwrap();
    re_nl.replace_all(&text, "\n\n").trim().to_string()
}

async fn read_limited_body(
    mut stream: impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Unpin,
    max_bytes: usize,
    cancel: CancellationToken,
) -> AppResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let next = tokio::select! {
            _ = cancel.cancelled() => return Err(AppError::aborted()),
            next = stream.next() => next,
        };
        let Some(chunk) = next else { break };
        let chunk = chunk.map_err(|e| AppError::new(502, format!("Could not read response: {e}")))?;
        if out.len() + chunk.len() > max_bytes {
            return Err(AppError::new(
                413,
                format!("The page is larger than the {} MB limit.", max_bytes / (1024 * 1024)),
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn pdf_buffer_to_text(buffer: &[u8], cancel: CancellationToken) -> AppResult<String> {
    let file: PathBuf = std::env::temp_dir().join(format!("yantra-web-{}.pdf", Uuid::new_v4()));
    let write_result = tokio::fs::write(&file, buffer).await;
    if let Err(err) = write_result {
        return Err(AppError::new(500, err.to_string()));
    }
    let result: std::io::Result<std::process::Output> = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = tokio::fs::remove_file(&file).await;
            return Err(AppError::aborted());
        }
        out = tokio::process::Command::new("pdftotext").arg(&file).arg("-").output() => out,
    };
    let _ = tokio::fs::remove_file(&file).await;
    match result {
        Ok(output) if output.status.success() => {
            Ok(clean_document_text(&String::from_utf8_lossy(&output.stdout)))
        }
        Ok(_) => Err(AppError::new(502, "Could not extract text from that PDF.")),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(AppError::new(
            502,
            "Reading PDF links requires pdftotext (install poppler-utils).",
        )),
        Err(_) => Err(AppError::new(502, "Could not extract text from that PDF.")),
    }
}

fn truncate_text(full: &str, limit: usize) -> (String, bool) {
    let chars: Vec<char> = full.chars().collect();
    if chars.len() <= limit {
        return (full.to_string(), false);
    }
    let cut_pos = chars[..limit]
        .iter()
        .rposition(|c| *c == '\n')
        .filter(|idx| *idx > (limit as f64 * 0.7) as usize);
    let end = cut_pos.unwrap_or(limit);
    (chars[..end].iter().collect::<String>().trim_end().to_string(), true)
}

pub async fn fetch_web_page(
    input: &str,
    max_chars: usize,
    cancel: CancellationToken,
) -> AppResult<FetchedPage> {
    let limit = max_chars.clamp(2000, 20000);
    let mut url = validate_public_url(input).await?;
    let client = http_client(FETCH_TIMEOUT_MS);
    let mut response: Option<reqwest::Response> = None;
    for redirects in 0..=MAX_REDIRECTS {
        let req = client
            .get(url.as_str())
            .header("User-Agent", WEB_USER_AGENT)
            .header(
                "Accept",
                "text/html,application/xhtml+xml,text/plain;q=0.9,application/pdf;q=0.8,*/*;q=0.5",
            )
            .header("Accept-Language", "en-US,en;q=0.9")
            .send();
        let next = tokio::select! {
            _ = cancel.cancelled() => return Err(AppError::aborted()),
            res = req => res.map_err(|e| AppError::new(502, format!("Could not fetch {}: {e}", url.host_str().unwrap_or(""))))?,
        };
        let status = next.status();
        if ![301, 302, 303, 307, 308].contains(&status.as_u16()) {
            response = Some(next);
            break;
        }
        let location = next
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        if location.is_none() {
            return Err(AppError::new(
                502,
                format!(
                    "The server returned a redirect without a location (HTTP {}).",
                    status.as_u16()
                ),
            ));
        }
        if redirects == MAX_REDIRECTS {
            return Err(AppError::new(502, "Too many redirects."));
        }
        let target = url
            .join(location.as_deref().unwrap_or(""))
            .map_err(|_| AppError::new(502, "Invalid redirect target."))?;
        url = validate_public_url(target.as_str()).await?;
    }
    let Some(response) = response else {
        return Err(AppError::new(502, "Could not fetch that URL."));
    };
    if !response.status().is_success() {
        return Err(AppError::new(
            502,
            format!("The page returned HTTP {}.", response.status().as_u16()),
        ));
    }
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let final_url = url.to_string();
    let looks_pdf = content_type == "application/pdf"
        || (content_type.is_empty() && url.path().to_lowercase().ends_with(".pdf"));
    if looks_pdf {
        let buffer = read_limited_body(response.bytes_stream(), MAX_PDF_BYTES, cancel.clone()).await?;
        let title = url
            .path()
            .rsplit('/')
            .next()
            .map(|s| {
                percent_encoding::percent_decode_str(s)
                    .decode_utf8_lossy()
                    .to_string()
            })
            .map(|s| {
                if s.to_lowercase().ends_with(".pdf") {
                    s[..s.len() - 4].to_string()
                } else {
                    s
                }
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "PDF document".into());
        let full_text = pdf_buffer_to_text(&buffer, cancel.clone()).await?;
        let total_chars = full_text.chars().count();
        let (text, truncated) = truncate_text(&full_text, limit);
        return Ok(FetchedPage {
            url: final_url,
            title,
            text,
            truncated,
            total_chars,
            content_type: "application/pdf".into(),
        });
    }
    let is_text = content_type.starts_with("text/")
        || matches!(
            content_type.as_str(),
            "application/json"
                | "application/ld+json"
                | "application/xml"
                | "application/xhtml+xml"
                | "application/rss+xml"
                | "application/atom+xml"
                | "application/markdown"
                | ""
        );
    if !is_text {
        return Err(AppError::new(
            502,
            format!(
                "Unsupported content type \"{}\". web_fetch reads web pages, text files and PDFs.",
                if content_type.is_empty() {
                    "unknown"
                } else {
                    &content_type
                }
            ),
        ));
    }
    let buffer = read_limited_body(response.bytes_stream(), MAX_HTML_BYTES, cancel.clone()).await?;
    let raw = String::from_utf8_lossy(&buffer).to_string();
    let is_html = content_type == "text/html"
        || content_type == "application/xhtml+xml"
        || (content_type.is_empty()
            && (raw.to_lowercase().contains("<html")
                || raw.to_lowercase().contains("<body")
                || Regex::new(r"(?i)<p\b").unwrap().is_match(&raw)));
    let (title, full_text) = if is_html {
        let t = extract_title(&raw);
        (t, html_to_text(&pick_readable_html(&raw)))
    } else {
        (String::new(), clean_document_text(&raw))
    };
    let total_chars = full_text.chars().count();
    let (text, truncated) = truncate_text(&full_text, limit);
    Ok(FetchedPage {
        url: final_url,
        title,
        text,
        truncated,
        total_chars,
        content_type: if content_type.is_empty() {
            if is_html {
                "text/html".into()
            } else {
                "text/plain".into()
            }
        } else {
            content_type
        },
    })
}
