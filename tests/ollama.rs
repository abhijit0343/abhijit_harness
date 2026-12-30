use std::collections::HashMap;
use yantra::ollama::{discover_ollama_url, normalize_ollama_url};

#[test]
fn normalize_ollama_url_accepts_host_port_ollama_scheme_and_strips_paths() {
    assert_eq!(normalize_ollama_url("127.0.0.1:11435"), "http://127.0.0.1:11435");
    assert_eq!(normalize_ollama_url("0.0.0.0:11434/"), "http://127.0.0.1:11434");
    assert_eq!(normalize_ollama_url("ollama://localhost:11434/"), "http://localhost:11434");
    assert_eq!(normalize_ollama_url("https://ollama.example.com/"), "https://ollama.example.com");
    assert_eq!(normalize_ollama_url(""), "");
}

#[tokio::test]
async fn discover_ollama_url_prefers_yantra_then_abhi_then_ollama_host() {
    let env = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    assert_eq!(
        discover_ollama_url(&env(&[
            ("YANTRA_OLLAMA_URL", "ollama://localhost:9998/"),
            ("ABHI_OLLAMA_URL", "ollama://localhost:9999/"),
            ("OLLAMA_HOST", "127.0.0.1:1234"),
        ]))
        .await,
        "http://localhost:9998"
    );
    assert_eq!(
        discover_ollama_url(&env(&[
            ("ABHI_OLLAMA_URL", "ollama://localhost:9999/"),
            ("OLLAMA_HOST", "127.0.0.1:1234"),
        ]))
        .await,
        "http://localhost:9999"
    );
    assert_eq!(
        discover_ollama_url(&env(&[("OLLAMA_HOST", "127.0.0.1:1234")])).await,
        "http://127.0.0.1:1234"
    );
}
