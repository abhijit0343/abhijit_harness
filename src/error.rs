use std::fmt;

#[derive(Debug, Clone)]
pub struct AppError {
    pub status: u16,
    pub message: String,
    pub code: Option<String>,
    pub aborted: bool,
}

impl AppError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
            aborted: false,
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, message)
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn aborted() -> Self {
        Self {
            status: 499,
            message: "Aborted".into(),
            code: None,
            aborted: true,
        }
    }

    pub fn friendly(&self) -> Option<String> {
        if self.aborted {
            return None;
        }
        let msg = self.message.trim();
        if msg.to_lowercase().contains("fetch failed") || msg.to_lowercase().contains("connection refused")
        {
            return Some("Lost the connection to Ollama. Make sure it is still running.".into());
        }
        Some(if msg.is_empty() {
            "Something went wrong.".into()
        } else {
            msg.to_string()
        })
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for AppError {}

impl From<std::io::Error> for AppError {
    fn from(err: std::io::Error) -> Self {
        Self::new(500, err.to_string())
    }
}

pub type AppResult<T> = Result<T, AppError>;
