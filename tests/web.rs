use tokio_util::sync::CancellationToken;
use yantra::web::*;

const DDG_HTML: &str = r#"
<div class="result results_links">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://example.com/a?x=1&amp;y=2">Example &amp; <b>Title</b></a></h2>
  <a class="result__snippet" href="https://example.com/a?x=1&amp;y=2">A <b>snippet</b> here.</a>
</div>
<div class="result results_links">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpaper&amp;rut=abc">Paper</a></h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpaper">Abstract.</a>
</div>
<div class="result result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Ad</a></div>
"#;

#[test]
fn html_to_text_strips_boilerplate_decodes_entities_and_keeps_readable_structure() {
    let html = r#"<!doctype html><html><head><title>Test &amp; Page</title><style>.x{color:red}</style></head>
    <body><nav>Site menu</nav><main><h1>Hello</h1><p>World &mdash; wide &amp; bold.</p>
    <ul><li>One</li><li>Two</li></ul><script>alert('x')</script></main><footer>Foot</footer></body></html>"#;
    let text = html_to_text(html);
    assert!(text.contains("Hello"), "{text}");
    assert!(text.contains("World — wide & bold."), "{text}");
    assert!(text.contains("- One"), "{text}");
    assert!(text.contains("- Two"), "{text}");
    for unwanted in ["Site menu", "Foot", "alert", "color:red"] {
        assert!(!text.contains(unwanted), "{unwanted} in {text}");
    }
    assert_eq!(
        decode_html_entities("&#x41; &#66; &amp; &unknown;"),
        "A B & &unknown;"
    );
}

#[test]
fn parse_duckduckgo_html_extracts_titles_urls_and_snippets_and_skips_ads() {
    let results = parse_duckduckgo_html(DDG_HTML, 5);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].title, "Example & Title");
    assert_eq!(results[0].url, "https://example.com/a?x=1&y=2");
    assert_eq!(results[0].snippet, "A snippet here.");
    assert_eq!(results[1].title, "Paper");
    assert_eq!(results[1].url, "https://example.org/paper");
    assert_eq!(results[1].snippet, "Abstract.");
    assert_eq!(parse_duckduckgo_html(DDG_HTML, 1).len(), 1);
}

#[tokio::test]
async fn private_and_local_addresses_are_rejected() {
    for address in [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "::",
        "fc00::1",
        "fd12:3456::1",
        "fe80::1",
        "::ffff:127.0.0.1",
    ] {
        assert!(is_private_address(address), "{address}");
    }
    for address in ["93.184.216.34", "8.8.8.8", "2606:2800:220:1:248:1893:25c8:1946"] {
        assert!(!is_private_address(address), "{address}");
    }

    for bad in [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com/",
        "http://localhost:8080/",
        "http://127.0.0.1/",
        "http://127.1/",
    ] {
        assert!(validate_public_url(bad).await.is_err(), "{bad}");
    }
    let internal = validate_public_url("https://internal.example/").await.unwrap_err();
    assert!(
        internal.message.contains("Could not resolve") || internal.message.contains("local or private"),
        "{}",
        internal.message
    );
    let ok = validate_public_url("https://93.184.216.34/page").await.unwrap();
    assert_eq!(ok.to_string(), "https://93.184.216.34/page");
}

#[tokio::test]
async fn search_web_validates_empty_queries_and_cancellation() {
    let cancel = CancellationToken::new();
    let err = search_web("   ", 5, cancel.clone()).await.err().unwrap();
    assert!(err.message.contains("cannot be empty"));
    cancel.cancel();
    let err = search_web("anything", 5, cancel).await.err().unwrap();
    assert!(err.aborted || err.status == 499, "{:?}", err);
}

