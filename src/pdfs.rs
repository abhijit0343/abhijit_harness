use crate::error::{AppError, AppResult};
use crate::workspace::{atomic_write_file, is_valid_uuid};
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DRAFT_MAX_AGE_MS: u64 = 14 * 24 * 60 * 60 * 1000;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftMeta {
    pub id: String,
    #[serde(default)]
    pub run_id: String,
    pub workspace: String,
    pub path: String,
    pub name: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub markdown: String,
    pub size: u64,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_path: Option<String>,
}

pub struct Draft {
    pub meta: DraftMeta,
    pub buffer: Vec<u8>,
}

pub fn is_draft_id(id: &str) -> bool {
    is_valid_uuid(id)
}

fn drafts_dir(app_home: &Path) -> PathBuf {
    app_home.join("drafts")
}

fn draft_paths(app_home: &Path, id: &str) -> Option<(PathBuf, PathBuf)> {
    if !is_draft_id(id) {
        return None;
    }
    let dir = drafts_dir(app_home);
    Some((
        dir.join(format!("{id}.json")),
        dir.join(format!("{id}.pdf")),
    ))
}

pub fn create_draft(
    app_home: &Path,
    run_id: &str,
    workspace: &str,
    rel: &str,
    title: &str,
    buffer: &[u8],
    markdown: &str,
) -> AppResult<DraftMeta> {
    if buffer.is_empty() {
        return Err(AppError::bad_request("Cannot store an empty PDF."));
    }
    let id = uuid::Uuid::new_v4().to_string();
    let dir = drafts_dir(app_home);
    fs::create_dir_all(&dir)?;
    let name = rel.rsplit('/').next().unwrap_or("document.pdf").to_string();
    let meta = DraftMeta {
        id: id.clone(),
        run_id: run_id.to_string(),
        workspace: workspace.to_string(),
        path: rel.to_string(),
        name,
        title: title.to_string(),
        markdown: markdown.to_string(),
        size: buffer.len() as u64,
        created_at: chrono::Utc::now().to_rfc3339(),
        saved_at: None,
        saved_path: None,
    };
    let (meta_path, pdf_path) = draft_paths(app_home, &id).unwrap();
    fs::write(&pdf_path, buffer)?;
    fs::write(
        &meta_path,
        serde_json::to_string(&meta).map_err(|e| AppError::new(500, e.to_string()))?,
    )?;
    set_private(&pdf_path);
    set_private(&meta_path);
    Ok(meta)
}

fn set_private(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
}

pub fn read_draft(app_home: &Path, id: &str) -> AppResult<Option<Draft>> {
    let Some((meta_path, pdf_path)) = draft_paths(app_home, id) else {
        return Ok(None);
    };
    let raw = match fs::read_to_string(&meta_path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let meta: DraftMeta = match serde_json::from_str(&raw) {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    if meta.id != id {
        return Ok(None);
    }
    let buffer = match fs::read(&pdf_path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    Ok(Some(Draft { meta, buffer }))
}

pub fn read_draft_meta(app_home: &Path, id: &str) -> Option<DraftMeta> {
    let (meta_path, _) = draft_paths(app_home, id)?;
    let raw = fs::read_to_string(meta_path).ok()?;
    let meta: DraftMeta = serde_json::from_str(&raw).ok()?;
    if meta.id == id {
        Some(meta)
    } else {
        None
    }
}

pub struct ReviewSource {
    pub name: String,
    pub text: String,
}

pub async fn review_source(
    app_home: &Path,
    workspace: &str,
    id: Option<&str>,
    prompt: &str,
) -> AppResult<ReviewSource> {
    let mut meta = match id {
        Some(id) => read_draft_meta(app_home, id),
        None => None,
    };
    if Regex::new(r"\S\.pdf\b").unwrap().is_match(prompt).unwrap_or(false) {
        let mut matches: Vec<DraftMeta> = Vec::new();
        if let Ok(entries) = fs::read_dir(drafts_dir(app_home)) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !name.ends_with(".json") {
                    continue;
                }
                let Some(item) = read_draft_meta(app_home, &name[..name.len() - 5]) else {
                    continue;
                };
                if item.workspace != workspace || item.name.is_empty() {
                    continue;
                }
                let escaped = regex::escape(&item.name);
                let pattern = format!(r#"(?:^|[\s/"'(`]){escaped}(?![\w-])"#);
                let re = Regex::new(&format!("(?i){pattern}")).ok();
                if re.map(|r| r.is_match(prompt).unwrap_or(false)).unwrap_or(false) {
                    matches.push(item);
                }
            }
        }
        matches.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        meta = matches.into_iter().next();
    }
    let Some(meta) = meta.filter(|m| m.workspace == workspace) else {
        return Err(AppError::bad_request(
            "No matching PDF preview in this folder. Specify the preview filename or use Review on its card.",
        ));
    };
    let mut text = meta.markdown.clone();
    if text.trim().is_empty() {
        let (_, pdf_path) = draft_paths(app_home, &meta.id).ok_or_else(|| {
            AppError::bad_request("Cannot extract this older preview. Check that it still exists and pdftotext is installed.")
        })?;
        let output = tokio::process::Command::new("pdftotext")
            .arg(&pdf_path)
            .arg("-")
            .output()
            .await
            .map_err(|_| {
                AppError::bad_request(
                    "Cannot extract this older preview. Check that it still exists and pdftotext is installed.",
                )
            })?;
        if !output.status.success() {
            return Err(AppError::bad_request(
                "Cannot extract this older preview. Check that it still exists and pdftotext is installed.",
            ));
        }
        text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    }
    if text.trim().is_empty() {
        return Err(AppError::bad_request("This preview has no readable text."));
    }
    Ok(ReviewSource {
        name: meta.name,
        text,
    })
}

pub fn mark_draft_saved(app_home: &Path, id: &str, saved_path: Option<&str>) -> AppResult<Option<DraftMeta>> {
    let Some((meta_path, _)) = draft_paths(app_home, id) else {
        return Ok(None);
    };
    let Ok(raw) = fs::read_to_string(&meta_path) else {
        return Ok(None);
    };
    let Ok(mut meta) = serde_json::from_str::<DraftMeta>(&raw) else {
        return Ok(None);
    };
    meta.saved_at = Some(chrono::Utc::now().to_rfc3339());
    if let Some(p) = saved_path {
        meta.saved_path = Some(p.to_string());
    }
    let json = serde_json::to_string_pretty(&meta).map_err(|e| AppError::new(500, e.to_string()))?;
    atomic_write_file(&meta_path, json.as_bytes())?;
    Ok(Some(meta))
}

pub fn delete_draft(app_home: &Path, id: &str) -> AppResult<bool> {
    let Some((meta_path, pdf_path)) = draft_paths(app_home, id) else {
        return Ok(false);
    };
    let mut removed = false;
    for target in [pdf_path, meta_path] {
        match fs::remove_file(target) {
            Ok(()) => removed = true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
    }
    Ok(removed)
}

pub fn prune_drafts(app_home: &Path) -> usize {
    let dir = drafts_dir(app_home);
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !(name.ends_with(".pdf") || name.ends_with(".json")) {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            if let Ok(modified) = meta.modified() {
                if let Ok(age) = now.duration_since(modified) {
                    if age > Duration::from_millis(DRAFT_MAX_AGE_MS) {
                        if fs::remove_file(entry.path()).is_ok() {
                            removed += 1;
                        }
                    }
                }
            }
        }
    }
    removed
}

#[allow(dead_code)]
fn _unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
