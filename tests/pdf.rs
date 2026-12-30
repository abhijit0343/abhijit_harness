use std::collections::HashMap;
use yantra::pdf::{build_document_html, find_browser, generate_pdf, markdown_to_html};

#[test]
fn markdown_to_html_renders_supported_markdown_and_escapes_raw_html() {
    let source = [
        "# Head",
        "",
        "Hello **bold** and *em* and `code` [link](https://example.com) [bad](javascript:alert(1)).",
        "",
        "- one",
        "- two",
        "",
        "1. first",
        "2. second",
        "",
        "> quoted",
        "",
        "```js",
        "const x = <1>;",
        "```",
        "",
        "| A | B |",
        "|---|---|",
        "| 1 | 2 |",
        "",
        "<script>alert(1)</script>",
    ]
    .join("\n");
    let html = markdown_to_html(&source);
    assert!(html.contains("<h1>Head</h1>"));
    assert!(html.contains("<strong>bold</strong>"));
    assert!(html.contains("<em>em</em>"));
    assert!(html.contains("<code>code</code>"));
    assert!(html.contains("<a href=\"https://example.com\">link</a>"));
    assert!(!html.contains("href=\"javascript:"));
    assert!(html.contains("<ul><li>one</li><li>two</li></ul>"));
    assert!(html.contains("<ol><li>first</li><li>second</li></ol>"));
    assert!(html.contains("<blockquote><p>quoted</p></blockquote>"));
    assert!(html.contains("<pre><code>const x = &lt;1&gt;;</code></pre>"));
    assert!(html.contains(
        "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>"
    ));
    assert!(!html.contains("<script>"));
    assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
}

#[test]
fn build_document_html_escapes_the_title_and_includes_the_document_body() {
    let html = build_document_html("A <Report> & \"Notes\"", "# Hello\n\nWorld");
    assert!(html.contains("<title>A &lt;Report&gt; &amp; &quot;Notes&quot;</title>"));
    assert!(html.contains("<h1>Hello</h1>"));
    assert!(html.contains("<p>World</p>"));
    assert!(html.contains("@page { size: A4;"));
    assert!(html.contains("font-size: 27pt;"));
    assert!(html.contains("blockquote {"));
}

#[tokio::test]
async fn generate_pdf_produces_a_valid_pdf_with_headless_chrome() {
    let env = HashMap::new();
    if find_browser(&env).unwrap().is_none() {
        eprintln!("skipping: Chrome/Chromium is not available");
        return;
    }
    let buffer = generate_pdf(
        "# Test Document\n\nHello **PDF** — Unicode ✓ ₹\n\n- item one\n- item two\n",
        "Test Document",
        &env,
    )
    .await
    .unwrap();
    assert_eq!(&buffer[..5], b"%PDF-");
    assert!(buffer.len() > 1000);
    assert!(buffer.windows(5).any(|w| w == b"%%EOF"));
}
