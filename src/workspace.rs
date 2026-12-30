use crate::config::expand_home;
use crate::error::{AppError, AppResult};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const MAX_TREE_FILES: usize = 4000;
pub const MAX_TREE_DEPTH: usize = 12;
pub const MAX_READ_BYTES: u64 = 200 * 1024;
pub const MAX_SELECTED_FILES: usize = 40;
pub const MAX_CHAT_FILES: usize = 60;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".cache",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".parcel-cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
    "dist",
    "build",
    "target",
    "coverage",
    ".nyc_output",
    "site-packages",
    ".gradle",
    ".idea",
    ".dart_tool",
    ".angular",
    ".expo",
    "Pods",
    ".terraform",
    ".pnpm-store",
    ".yarn",
    ".vite",
    ".rollup.cache",
    ".output",
    ".vercel",
    ".netlify",
    ".firebase",
    "__MACOSX",
];

pub fn is_valid_run_id(run_id: &str) -> bool {
    let bytes = run_id.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (i, b) in bytes.iter().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) {
            if *b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

pub fn is_valid_uuid(id: &str) -> bool {
    is_valid_run_id(id)
}

pub fn to_posix(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn is_ignored_dir(name: &str) -> bool {
    if IGNORED_DIRS.contains(&name) {
        return true;
    }
    if name.ends_with(".egg-info") {
        return true;
    }
    name.starts_with('.') && name != ".github"
}

pub fn is_inside(root: &Path, target: &Path) -> bool {
    target != root && target.starts_with(root)
}

pub fn is_directory(path: &Path) -> bool {
    fs::metadata(path).map(|m| m.is_dir()).unwrap_or(false)
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceInfo {
    pub path: String,
    pub name: String,
}

pub fn get_workspace_info(workspace: &str) -> WorkspaceInfo {
    let path = Path::new(workspace);
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| workspace.to_string());
    WorkspaceInfo {
        path: workspace.to_string(),
        name,
    }
}

pub fn resolve_workspace_input(input: &str) -> AppResult<String> {
    if input.trim().is_empty() {
        return Err(AppError::bad_request("Enter a folder path."));
    }
    let expanded = expand_home(input);
    let absolute = if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(&expanded)
    };
    let real = fs::canonicalize(&absolute).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AppError::bad_request(format!("Folder not found: {}", absolute.display()))
        } else {
            AppError::bad_request(format!("Can't open {}: {}", absolute.display(), err))
        }
    })?;
    if !is_directory(&real) {
        return Err(AppError::bad_request(format!(
            "Not a folder: {}",
            absolute.display()
        )));
    }
    Ok(to_posix(&real))
}

#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum TreeNode {
    Dir {
        #[serde(rename = "type")]
        kind: &'static str,
        name: String,
        path: String,
        children: Vec<TreeNode>,
    },
    File {
        #[serde(rename = "type")]
        kind: &'static str,
        name: String,
        path: String,
        size: u64,
    },
}

impl TreeNode {
    pub fn path(&self) -> &str {
        match self {
            TreeNode::Dir { path, .. } | TreeNode::File { path, .. } => path,
        }
    }
    pub fn kind(&self) -> &str {
        match self {
            TreeNode::Dir { .. } => "dir",
            TreeNode::File { .. } => "file",
        }
    }
    pub fn children(&self) -> Option<&Vec<TreeNode>> {
        match self {
            TreeNode::Dir { children, .. } => Some(children),
            TreeNode::File { .. } => None,
        }
    }
    pub fn name(&self) -> &str {
        match self {
            TreeNode::Dir { name, .. } | TreeNode::File { name, .. } => name,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TreeResponse {
    pub tree: Vec<TreeNode>,
    #[serde(rename = "totalFiles")]
    pub total_files: usize,
    pub truncated: bool,
}

fn natural_sort_key(name: &str) -> Vec<(u64, String)> {
    let mut key = Vec::new();
    let mut current = String::new();
    let mut digits = String::new();
    for ch in name.to_lowercase().chars() {
        if ch.is_ascii_digit() {
            if !current.is_empty() {
                key.push((0, std::mem::take(&mut current)));
            }
            digits.push(ch);
        } else {
            if !digits.is_empty() {
                key.push((digits.parse::<u64>().unwrap_or(0), std::mem::take(&mut digits)));
            }
            current.push(ch);
        }
    }
    if !digits.is_empty() {
        key.push((digits.parse::<u64>().unwrap_or(0), String::new()));
    }
    if !current.is_empty() {
        key.push((0, current));
    }
    key
}

fn sort_entries(entries: &mut Vec<fs::DirEntry>) {
    entries.sort_by(|a, b| {
        let a_dir = a.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let b_dir = b.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if a_dir != b_dir {
            return if a_dir {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            };
        }
        let a_name = a.file_name().to_string_lossy().to_string();
        let b_name = b.file_name().to_string_lossy().to_string();
        natural_sort_key(&a_name).cmp(&natural_sort_key(&b_name))
    });
}

struct TreeState {
    file_count: usize,
    truncated: bool,
    max_files: usize,
    max_depth: usize,
}

fn walk_tree(dir: &Path, rel_dir: &str, depth: usize, state: &mut TreeState) -> Vec<TreeNode> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<fs::DirEntry> = read_dir.flatten().collect();
    sort_entries(&mut entries);
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in entries {
        if state.file_count >= state.max_files {
            state.truncated = true;
            break;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let rel = if rel_dir.is_empty() {
            name.clone()
        } else {
            format!("{rel_dir}/{name}")
        };
        let abs = entry.path();
        if file_type.is_dir() {
            if is_ignored_dir(&name) {
                continue;
            }
            if depth >= state.max_depth {
                state.truncated = true;
                continue;
            }
            let children = walk_tree(&abs, &rel, depth + 1, state);
            if !children.is_empty() {
                dirs.push(TreeNode::Dir {
                    kind: "dir",
                    name,
                    path: rel,
                    children,
                });
            }
        } else if file_type.is_file() {
            let size = fs::metadata(&abs).map(|m| m.len()).unwrap_or(0);
            files.push(TreeNode::File {
                kind: "file",
                name,
                path: rel,
                size,
            });
            state.file_count += 1;
        }
    }
    dirs.extend(files);
    dirs
}

pub fn build_workspace_tree(root: &Path) -> TreeResponse {
    let mut state = TreeState {
        file_count: 0,
        truncated: false,
        max_files: MAX_TREE_FILES,
        max_depth: MAX_TREE_DEPTH,
    };
    let tree = walk_tree(root, "", 0, &mut state);
    TreeResponse {
        tree,
        total_files: state.file_count,
        truncated: state.truncated,
    }
}

pub fn lexical_normalize_posix(input: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for part in input.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return None;
                }
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

fn relative_from(root: &Path, target: &Path) -> Option<String> {
    let root_components: Vec<Component> = root.components().collect();
    let target_components: Vec<Component> = target.components().collect();
    if !target.is_absolute() || !root.is_absolute() {
        return None;
    }
    let mut common = 0;
    while common < root_components.len()
        && common < target_components.len()
        && root_components[common] == target_components[common]
    {
        common += 1;
    }
    if common != root_components.len() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for comp in &target_components[common..] {
        match comp {
            Component::Normal(s) => parts.push(s.to_string_lossy().to_string()),
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

pub fn normalize_workspace_path(requested: &str, workspace: &str) -> AppResult<String> {
    if requested.trim().is_empty() {
        return Err(AppError::bad_request("Missing file path."));
    }
    let mut clean = requested.trim().replace('\\', "/");
    let looks_absolute = clean.starts_with('/')
        || (clean.len() >= 3
            && clean.as_bytes()[0].is_ascii_alphabetic()
            && clean.as_bytes()[1] == b':'
            && clean.as_bytes()[2] == b'/');
    if looks_absolute {
        let ws_path = Path::new(workspace);
        let clean_path = Path::new(&clean);
        let absolute = if clean_path.is_absolute() {
            clean_path.to_path_buf()
        } else {
            ws_path.join(clean_path)
        };
        match relative_from(ws_path, &absolute) {
            Some(rel) => clean = rel,
            None => return Err(AppError::bad_request("Path must be inside the workspace.")),
        }
    }
    let normalized = lexical_normalize_posix(&clean).ok_or_else(|| {
        AppError::bad_request("Path must be inside the workspace.")
    })?;
    if normalized.is_empty() || normalized == "." || normalized == ".." || normalized.starts_with("../")
    {
        return Err(AppError::bad_request("Path must be inside the workspace."));
    }
    Ok(normalized)
}

/// Match a path supplied by a model or the client against the selected files.
/// Accepts exact relative paths, workspace-absolute paths, or a unique trailing suffix.
pub fn match_selected_path(
    requested: &str,
    selected_files: &HashSet<String>,
    workspace: &str,
) -> AppResult<String> {
    if requested.trim().is_empty() {
        return Err(AppError::bad_request("Missing file path."));
    }
    let mut clean = requested.trim().replace('\\', "/");
    let looks_absolute = clean.starts_with('/')
        || (clean.len() >= 3
            && clean.as_bytes()[0].is_ascii_alphabetic()
            && clean.as_bytes()[1] == b':'
            && clean.as_bytes()[2] == b'/');
    if looks_absolute {
        let ws_path = Path::new(workspace);
        let clean_path = Path::new(&clean);
        let absolute = if clean_path.is_absolute() {
            clean_path.to_path_buf()
        } else {
            ws_path.join(clean_path)
        };
        match relative_from(ws_path, &absolute) {
            Some(rel) => clean = rel,
            None => {
                return Err(AppError::bad_request(
                    "Path must be inside the workspace and selected.",
                ))
            }
        }
    }
    let normalized = lexical_normalize_posix(&clean).ok_or_else(|| {
        AppError::bad_request("Path must be inside the workspace and selected.")
    })?;
    if normalized.is_empty() || normalized == "." || normalized == ".." || normalized.starts_with("../")
    {
        return Err(AppError::bad_request(
            "Path must be inside the workspace and selected.",
        ));
    }
    if selected_files.contains(&normalized) {
        return Ok(normalized);
    }
    let mut matches: Vec<String> = selected_files
        .iter()
        .filter(|candidate| {
            *candidate == &normalized || candidate.ends_with(&format!("/{normalized}"))
        })
        .cloned()
        .collect();
    matches.sort();
    if matches.len() == 1 {
        return Ok(matches.remove(0));
    }
    if matches.len() > 1 {
        return Err(AppError::bad_request(format!(
            "\"{requested}\" matches more than one selected file ({}). Use the full relative path.",
            matches.join(", ")
        )));
    }
    let mut available: Vec<String> = selected_files.iter().cloned().collect();
    available.sort();
    let available = if available.is_empty() {
        "(none)".to_string()
    } else {
        available.join(", ")
    };
    Err(AppError::bad_request(format!(
        "\"{requested}\" is not one of the selected files. Only these files can be used: {available}"
    )))
}

#[derive(Clone, Debug)]
pub struct ResolvedTarget {
    pub rel: String,
    pub abs: PathBuf,
}

pub fn resolve_workspace_target(root: &Path, rel: &str) -> AppResult<ResolvedTarget> {
    let clean = normalize_workspace_path(rel, &to_posix(root))?;
    let real_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let absolute = real_root.join(&clean);
    if !is_inside(&real_root, &absolute) {
        // allow root? JS requires non-empty and isInside false for root.
        return Err(AppError::bad_request("Path must be inside the workspace."));
    }
    let mut probe = absolute.clone();
    loop {
        match fs::canonicalize(&probe) {
            Ok(real_probe) => {
                if real_probe != real_root && !real_probe.starts_with(&real_root) {
                    return Err(AppError::bad_request("Path must be inside the workspace."));
                }
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let Some(parent) = probe.parent() else {
                    return Err(AppError::bad_request("Path must be inside the workspace."));
                };
                if parent == probe {
                    return Err(AppError::bad_request("Path must be inside the workspace."));
                }
                probe = parent.to_path_buf();
            }
            Err(err) => {
                return Err(AppError::new(500, err.to_string()));
            }
        }
    }
    let rel_out = relative_from(&real_root, &absolute).ok_or_else(|| {
        AppError::bad_request("Path must be inside the workspace.")
    })?;
    if rel_out.is_empty() || rel_out.starts_with("../") {
        return Err(AppError::bad_request("Path must be inside the workspace."));
    }
    Ok(ResolvedTarget {
        rel: rel_out,
        abs: absolute,
    })
}

pub fn resolve_workspace_output(
    root: &Path,
    rel: &str,
    extensions: &[&str],
) -> AppResult<ResolvedTarget> {
    let target = resolve_workspace_target(root, rel)?;
    if !extensions.is_empty() {
        let lower = target.rel.to_lowercase();
        if !extensions.iter().any(|ext| lower.ends_with(&ext.to_lowercase())) {
            return Err(AppError::bad_request(format!(
                "Path must end in {}.",
                extensions.join(" or ")
            )));
        }
    }
    if let Ok(meta) = fs::metadata(&target.abs) {
        if meta.is_dir() {
            return Err(AppError::bad_request(format!(
                "Not a file: {}",
                target.rel
            )));
        }
    }
    Ok(target)
}

#[derive(Clone, Debug)]
pub struct ResolvedFile {
    pub rel: String,
    pub abs: PathBuf,
    pub size: u64,
}

pub fn resolve_workspace_file(root: &Path, rel: &str) -> AppResult<ResolvedFile> {
    let clean = normalize_workspace_path(rel, &to_posix(root))?;
    let real_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let absolute = real_root.join(&clean);
    if !is_inside(&real_root, &absolute) {
        return Err(AppError::bad_request("Path must be inside the workspace."));
    }
    let real_abs = fs::canonicalize(&absolute).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AppError::bad_request(format!("File not found: {clean}"))
        } else {
            AppError::new(500, err.to_string())
        }
    })?;
    if !is_inside(&real_root, &real_abs) {
        return Err(AppError::bad_request("Path must be inside the workspace."));
    }
    let meta = fs::metadata(&real_abs).map_err(|e| AppError::new(500, e.to_string()))?;
    if !meta.is_file() {
        return Err(AppError::bad_request(format!("Not a file: {clean}")));
    }
    let rel_out = relative_from(&real_root, &real_abs)
        .ok_or_else(|| AppError::bad_request("Path must be inside the workspace."))?;
    Ok(ResolvedFile {
        rel: rel_out,
        abs: real_abs,
        size: meta.len(),
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct ListedEntry {
    #[serde(rename = "type")]
    pub kind: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
}

pub struct DirectoryListing {
    pub path: String,
    pub entries: Vec<ListedEntry>,
    pub truncated: bool,
}

fn walk_directory(
    dir: &Path,
    rel_dir: &str,
    depth: usize,
    depth_limit: usize,
    limit: usize,
    entries: &mut Vec<ListedEntry>,
    truncated: &mut bool,
) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<fs::DirEntry> = read_dir.flatten().collect();
    sort_entries(&mut children);
    for child in children {
        if entries.len() >= limit {
            *truncated = true;
            return;
        }
        let Ok(file_type) = child.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = child.file_name().to_string_lossy().to_string();
        let rel_path = if rel_dir.is_empty() {
            name.clone()
        } else {
            format!("{rel_dir}/{name}")
        };
        if file_type.is_dir() {
            if is_ignored_dir(&name) {
                continue;
            }
            entries.push(ListedEntry {
                kind: "dir".into(),
                path: rel_path.clone(),
                size: None,
            });
            if depth < depth_limit {
                walk_directory(
                    &child.path(),
                    &rel_path,
                    depth + 1,
                    depth_limit,
                    limit,
                    entries,
                    truncated,
                );
            }
        } else if file_type.is_file() {
            let size = fs::metadata(child.path()).map(|m| m.len()).unwrap_or(0);
            entries.push(ListedEntry {
                kind: "file".into(),
                path: rel_path,
                size: Some(size),
            });
        }
    }
}

pub fn list_workspace_directory(
    root: &Path,
    rel: Option<&str>,
    max_depth: i64,
    max_entries: i64,
) -> AppResult<DirectoryListing> {
    let clean = rel.unwrap_or(".").trim();
    let (target_rel, abs) = if clean.is_empty() || clean == "." || clean == "./" {
        (
            String::new(),
            fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf()),
        )
    } else {
        let target = resolve_workspace_target(root, clean)?;
        (target.rel, target.abs)
    };
    let meta = fs::metadata(&abs).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AppError::bad_request(format!("Folder not found: {}", clean))
        } else {
            AppError::new(500, err.to_string())
        }
    })?;
    if !meta.is_dir() {
        return Err(AppError::bad_request(format!("Not a folder: {clean}")));
    }
    let depth_limit = max_depth.clamp(1, 3) as usize;
    let limit = max_entries.clamp(1, 1000) as usize;
    let mut entries = Vec::new();
    let mut truncated = false;
    walk_directory(
        &abs,
        &target_rel,
        1,
        depth_limit,
        limit,
        &mut entries,
        &mut truncated,
    );
    Ok(DirectoryListing {
        path: if target_rel.is_empty() {
            ".".into()
        } else {
            target_rel
        },
        entries,
        truncated,
    })
}

pub fn read_text_file(abs: &Path, max_bytes: u64) -> AppResult<ReadTextResult> {
    let meta = fs::metadata(abs)?;
    let size = meta.len();
    let limit = size.min(max_bytes);
    let mut data = Vec::new();
    if limit > 0 {
        use std::io::Read;
        let mut file = fs::File::open(abs)?;
        let mut buf = vec![0u8; limit as usize];
        let read = file.read(&mut buf)?;
        buf.truncate(read);
        data = buf;
    }
    let truncated = size > data.len() as u64;
    let binary = data.iter().take(8192).any(|b| *b == 0);
    Ok(ReadTextResult {
        binary,
        text: if binary {
            String::new()
        } else {
            String::from_utf8_lossy(&data).to_string()
        },
        size,
        truncated,
        bytes_read: data.len() as u64,
    })
}

pub struct ReadTextResult {
    pub binary: bool,
    pub text: String,
    pub size: u64,
    pub truncated: bool,
    #[allow(dead_code)]
    pub bytes_read: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SkippedFile {
    pub path: String,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct LoadedFile {
    pub path: String,
    pub text: String,
    pub size: u64,
    pub truncated: bool,
}

pub struct SelectedFilesResult {
    pub files: Vec<LoadedFile>,
    pub skipped: Vec<SkippedFile>,
}

pub fn read_selected_files(root: &Path, rel_paths: &[String]) -> SelectedFilesResult {
    let mut files = Vec::new();
    let mut skipped = Vec::new();
    let list: Vec<&String> = rel_paths
        .iter()
        .filter(|p| !p.trim().is_empty())
        .collect();
    if list.len() > MAX_CHAT_FILES {
        skipped.push(SkippedFile {
            path: format!("{} extra file(s)", list.len() - MAX_CHAT_FILES),
            reason: format!("Only the first {MAX_CHAT_FILES} selected files are used."),
        });
    }
    let mut seen = HashSet::new();
    for requested in list.into_iter().take(MAX_CHAT_FILES) {
        let file = match resolve_workspace_file(root, requested) {
            Ok(f) => f,
            Err(err) => {
                let path: String = requested.chars().take(120).collect();
                skipped.push(SkippedFile {
                    path,
                    reason: err.message,
                });
                continue;
            }
        };
        if !seen.insert(file.rel.clone()) {
            continue;
        }
        match read_text_file(&file.abs, MAX_READ_BYTES) {
            Ok(read) => {
                if read.binary {
                    skipped.push(SkippedFile {
                        path: file.rel,
                        reason: "binary file (not text)".into(),
                    });
                    continue;
                }
                files.push(LoadedFile {
                    path: file.rel,
                    text: read.text,
                    size: read.size,
                    truncated: read.truncated,
                });
            }
            Err(err) => skipped.push(SkippedFile {
                path: file.rel,
                reason: format!("Could not read: {}", err.message),
            }),
        }
    }
    SelectedFilesResult { files, skipped }
}

pub fn atomic_write_file(abs: &Path, data: &[u8]) -> AppResult<()> {
    let dir = abs.parent().unwrap_or_else(|| Path::new("."));
    let base = abs
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".into());
    let tmp = dir.join(format!(
        ".{base}.yantra-{}-{}.tmp",
        std::process::id(),
        &Uuid::new_v4().to_string()[..8]
    ));
    let existing_mode = fs::metadata(abs).ok().map(|m| {
        use std::os::unix::fs::PermissionsExt;
        m.permissions().mode() & 0o777
    });
    let result = (|| -> AppResult<()> {
        fs::write(&tmp, data)?;
        if let Some(mode) = existing_mode {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
        }
        fs::rename(&tmp, abs)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct FileBackup {
    #[serde(rename = "originalB64")]
    pub original_b64: Option<String>,
    pub existed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ProposalEntry {
    pub path: String,
    pub content: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RunManifest {
    pub run_id: String,
    pub workspace: String,
    pub created_at: String,
    #[serde(default)]
    pub files: BTreeMap<String, FileBackup>,
    #[serde(default)]
    pub proposals: Vec<ProposalEntry>,
    #[serde(default)]
    pub applied: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub undone_at: Option<String>,
}

fn manifest_path(app_home: &Path, run_id: &str) -> AppResult<PathBuf> {
    if !is_valid_run_id(run_id) {
        return Err(
            AppError::new(404, "No saved changes were found for that run.").with_code("NOT_FOUND"),
        );
    }
    Ok(app_home.join("runs").join(run_id).join("manifest.json"))
}

pub fn read_run_manifest(app_home: &Path, run_id: &str) -> AppResult<RunManifest> {
    let path = manifest_path(app_home, run_id)?;
    let raw = fs::read_to_string(&path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AppError::new(404, "No saved changes were found for that run.").with_code("NOT_FOUND")
        } else {
            AppError::new(500, err.to_string())
        }
    })?;
    serde_json::from_str(&raw).map_err(|_| {
        AppError::new(500, "Saved run data is unreadable.").with_code("BAD_MANIFEST")
    })
}

fn write_run_manifest(app_home: &Path, run_id: &str, manifest: &RunManifest) -> AppResult<()> {
    let file = manifest_path(app_home, run_id)?;
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = file.with_extension(format!("json.{}.tmp", std::process::id()));
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|e| AppError::new(500, e.to_string()))?;
    fs::write(&tmp, json)?;
    fs::rename(&tmp, &file)?;
    Ok(())
}

pub fn backup_before_write(
    app_home: &Path,
    run_id: &str,
    workspace: &str,
    rel: &str,
) -> AppResult<RunManifest> {
    let mut manifest = match read_run_manifest(app_home, run_id) {
        Ok(m) => m,
        Err(err) if err.code.as_deref() == Some("NOT_FOUND") => RunManifest {
            run_id: run_id.to_string(),
            workspace: workspace.to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
            files: BTreeMap::new(),
            proposals: Vec::new(),
            applied: true,
            proposed_at: None,
            applied_at: None,
            undone_at: None,
        },
        Err(err) => return Err(err),
    };
    let target = resolve_workspace_target(Path::new(workspace), rel)?;
    if !manifest.files.contains_key(&target.rel) {
        let (original_b64, existed) = match fs::read(&target.abs) {
            Ok(bytes) => (
                Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
                true,
            ),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => (None, false),
            Err(err) => return Err(err.into()),
        };
        manifest.files.insert(
            target.rel,
            FileBackup {
                original_b64,
                existed,
            },
        );
        write_run_manifest(app_home, run_id, &manifest)?;
    }
    Ok(manifest)
}

pub fn save_proposals(
    app_home: &Path,
    run_id: &str,
    workspace: &str,
    proposals: &[ProposalEntry],
) -> AppResult<()> {
    let mut manifest = match read_run_manifest(app_home, run_id) {
        Ok(m) => m,
        Err(err) if err.code.as_deref() == Some("NOT_FOUND") => RunManifest {
            run_id: run_id.to_string(),
            workspace: workspace.to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
            files: BTreeMap::new(),
            proposals: Vec::new(),
            applied: false,
            proposed_at: None,
            applied_at: None,
            undone_at: None,
        },
        Err(err) => return Err(err),
    };
    manifest.proposals = proposals.to_vec();
    manifest.applied = false;
    manifest.proposed_at = Some(chrono::Utc::now().to_rfc3339());
    write_run_manifest(app_home, run_id, &manifest)?;
    Ok(())
}

pub fn apply_proposals(app_home: &Path, run_id: &str) -> AppResult<Vec<String>> {
    let mut manifest = read_run_manifest(app_home, run_id)?;
    if manifest.proposals.is_empty() {
        return Err(AppError::bad_request(
            "This run has no proposed changes to apply.",
        ));
    }
    if manifest.undone_at.is_some() {
        return Err(AppError::bad_request(
            "These proposed changes were already undone.",
        ));
    }
    if manifest.applied {
        return Err(AppError::bad_request(
            "These proposed changes were already applied.",
        ));
    }
    let mut applied = Vec::new();
    for proposal in manifest.proposals.clone() {
        let target = resolve_workspace_output(Path::new(&manifest.workspace), &proposal.path, &[])?;
        if !manifest.files.contains_key(&target.rel) {
            let (original_b64, existed) = match fs::read(&target.abs) {
                Ok(bytes) => (
                    Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
                    true,
                ),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => (None, false),
                Err(err) => return Err(err.into()),
            };
            manifest.files.insert(
                target.rel.clone(),
                FileBackup {
                    original_b64,
                    existed,
                },
            );
            write_run_manifest(app_home, run_id, &manifest)?;
        }
        if let Some(parent) = target.abs.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_file(&target.abs, proposal.content.as_bytes())?;
        applied.push(target.rel);
    }
    manifest.applied = true;
    manifest.applied_at = Some(chrono::Utc::now().to_rfc3339());
    write_run_manifest(app_home, run_id, &manifest)?;
    Ok(applied)
}

pub fn restore_run(app_home: &Path, run_id: &str) -> AppResult<Vec<String>> {
    let mut manifest = read_run_manifest(app_home, run_id)?;
    if manifest.undone_at.is_some() {
        return Err(AppError::new(409, "These changes were already undone.")
            .with_code("ALREADY_UNDONE"));
    }
    if manifest.files.is_empty() {
        return Err(AppError::bad_request("This run has no changes to undo."));
    }
    let entries: Vec<(String, FileBackup)> = manifest
        .files
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (rel, backup) in &entries {
        if !backup.existed {
            let target = resolve_workspace_target(Path::new(&manifest.workspace), rel)?;
            match fs::remove_file(&target.abs) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            continue;
        }
        let file = resolve_workspace_output(Path::new(&manifest.workspace), rel, &[])?;
        if let Some(parent) = file.abs.parent() {
            fs::create_dir_all(parent)?;
        }
        let original = base64::engine::general_purpose::STANDARD
            .decode(backup.original_b64.clone().unwrap_or_default())
            .unwrap_or_default();
        atomic_write_file(&file.abs, &original)?;
    }
    manifest.undone_at = Some(chrono::Utc::now().to_rfc3339());
    write_run_manifest(app_home, run_id, &manifest)?;
    Ok(entries.into_iter().map(|(rel, _)| rel).collect())
}

pub fn pick_folder(
    start_path: Option<&str>,
    env: &HashMap<String, String>,
) -> AppResult<Option<String>> {
    let has_display = env
        .get("DISPLAY")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
        || env
            .get("WAYLAND_DISPLAY")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
    if !has_display {
        return Err(
            AppError::new(501, "No graphical display is available for the folder picker.")
                .with_code("PICKER_UNAVAILABLE"),
        );
    }
    let mut cmd = std::process::Command::new("zenity");
    cmd.arg("--file-selection")
        .arg("--directory")
        .arg("--title=Choose a folder for Yantra");
    if let Some(start) = start_path.filter(|s| !s.is_empty()) {
        let trimmed = start.trim_end_matches('/');
        cmd.arg(format!("--filename={trimmed}/"));
    }
    cmd.env_clear();
    cmd.envs(env.iter());
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(AppError::new(
                501,
                "Folder picker is not available. Type the folder path instead.",
            )
            .with_code("PICKER_UNAVAILABLE"));
        }
        Err(err) => {
            return Err(AppError::new(
                501,
                format!("Could not open the folder picker: {err}"),
            )
            .with_code("PICKER_UNAVAILABLE"));
        }
    };
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = child.wait_with_output().map_err(|e| AppError::new(500, e.to_string()))?;
                if status.code() == Some(0) {
                    let picked = String::from_utf8_lossy(&output.stdout).trim().to_string();
                    if picked.is_empty() {
                        return Err(AppError::new(501, "The folder picker returned no path.")
                            .with_code("PICKER_UNAVAILABLE"));
                    }
                    return Ok(Some(picked));
                }
                if status.code() == Some(1) {
                    return Ok(None);
                }
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(AppError::new(
                    501,
                    if stderr.is_empty() {
                        format!("Folder picker failed (exit {}).", status.code().unwrap_or(-1))
                    } else {
                        stderr
                    },
                )
                .with_code("PICKER_UNAVAILABLE"));
            }
            Ok(None) => {
                if started.elapsed() > Duration::from_secs(600) {
                    let _ = child.kill();
                    return Err(AppError::new(504, "The folder picker timed out.")
                        .with_code("PICKER_TIMEOUT"));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => return Err(AppError::new(500, err.to_string())),
        }
    }
}
