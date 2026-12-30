use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "Yantra";
pub const APP_VERSION: &str = "1.0.0";

pub fn expand_home(input: &str) -> PathBuf {
    let value = input.trim();
    if value == "~" {
        return dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
    }
    if let Some(rest) = value.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(value)
}

pub fn resolve_app_home(env: &std::collections::HashMap<String, String>) -> PathBuf {
    let share = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".local")
        .join("share");
    let legacy = share.join("abhi");
    let home = share.join("yantra");
    let configured = env
        .get("YANTRA_HOME")
        .or_else(|| env.get("ABHI_HOME"))
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            if legacy.join("config.json").exists() && !home.join("config.json").exists() {
                legacy.to_string_lossy().to_string()
            } else {
                home.to_string_lossy().to_string()
            }
        });
    let expanded = expand_home(&configured);
    if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(expanded)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ConfigData {
    workspace: Option<String>,
    recent: Vec<String>,
}

impl Default for ConfigData {
    fn default() -> Self {
        Self {
            workspace: None,
            recent: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConfigStore {
    file: PathBuf,
    data: ConfigData,
}

impl ConfigStore {
    pub fn load(app_home: &Path) -> Self {
        let file = app_home.join("config.json");
        let data = fs::read_to_string(&file)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .map(|parsed| ConfigData {
                workspace: parsed
                    .get("workspace")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                recent: parsed
                    .get("recent")
                    .and_then(|v| v.as_array())
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default(),
            })
            .unwrap_or_default();
        Self { file, data }
    }

    pub fn workspace(&self) -> Option<&str> {
        self.data.workspace.as_deref()
    }

    pub fn recent(&self) -> Vec<String> {
        self.data.recent.clone()
    }

    fn persist(&self) {
        if let Some(parent) = self.file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.data) {
            let tmp = self.file.with_extension(format!(
                "json.{}.tmp",
                std::process::id()
            ));
            if fs::write(&tmp, json).is_ok() {
                let _ = fs::rename(&tmp, &self.file);
            }
        }
    }

    pub fn set_workspace(&mut self, workspace: &str) {
        self.data.workspace = Some(workspace.to_string());
        self.data
            .recent
            .retain(|item| item.as_str() != workspace);
        self.data.recent.insert(0, workspace.to_string());
        self.data.recent.truncate(6);
        self.persist();
    }

    #[allow(dead_code)]
    pub fn clear_workspace(&mut self) {
        self.data.workspace = None;
        self.persist();
    }
}

pub fn default_workspace_candidates() -> Vec<PathBuf> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    vec![
        home.join("Projects").join("projects"),
        home.join("Projects"),
        home.join("Documents"),
        home.join("Desktop"),
    ]
}
