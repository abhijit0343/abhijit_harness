mod common;

use common::temp_dir;
use std::fs;
use std::time::{Duration, SystemTime};
use uuid::Uuid;
use yantra::pdfs::*;

#[tokio::test]
async fn pdf_drafts_store_bytes_under_app_home_and_never_touch_the_workspace() {
    let app_home = temp_dir("yantra-pdfs-");
    let run_id = Uuid::new_v4().to_string();
    let bytes = b"%PDF-1.7 test\n".to_vec();
    let meta = create_draft(
        &app_home,
        &run_id,
        "/tmp/some-workspace",
        "docs/report.pdf",
        "Report",
        &bytes,
        "# Report\n\nBody",
    )
    .unwrap();
    assert_eq!(meta.id.len(), 36);
    assert_eq!(meta.name, "report.pdf");
    assert_eq!(meta.size, bytes.len() as u64);
    assert_eq!(meta.path, "docs/report.pdf");
    assert!(!std::path::Path::new("/tmp/some-workspace").exists());

    let draft = read_draft(&app_home, &meta.id).unwrap().unwrap();
    assert_eq!(draft.meta.run_id, run_id);
    assert_eq!(draft.buffer, bytes);
    let saved = mark_draft_saved(&app_home, &meta.id, Some("docs/report.pdf"))
        .unwrap()
        .unwrap();
    assert_eq!(saved.saved_path.as_deref(), Some("docs/report.pdf"));
    assert!(saved.saved_at.is_some());
    assert_eq!(read_draft(&app_home, &meta.id).unwrap().unwrap().buffer, bytes);

    assert!(delete_draft(&app_home, &meta.id).unwrap());
    assert!(read_draft(&app_home, &meta.id).unwrap().is_none());
    assert!(!delete_draft(&app_home, &meta.id).unwrap());
    assert!(read_draft(&app_home, "not-a-draft").unwrap().is_none());
    assert!(read_draft(&app_home, "../escape").unwrap().is_none());
    fs::remove_dir_all(&app_home).unwrap();
}

#[tokio::test]
async fn review_source_reads_an_unsaved_draft_and_matches_by_filename_or_id() {
    let app_home = temp_dir("yantra-review-");
    let ws = "/tmp/yantra-review-workspace";
    let run_id = Uuid::new_v4().to_string();
    let draft = create_draft(
        &app_home,
        &run_id,
        ws,
        "java-strings-guide.pdf",
        "Java",
        b"draft",
        "# Java\nStrings are immutable.",
    )
    .unwrap();
    let source = review_source(&app_home, ws, Some(&draft.id), "Review the PDF")
        .await
        .unwrap();
    assert_eq!(source.name, "java-strings-guide.pdf");
    assert_eq!(source.text, "# Java\nStrings are immutable.");
    let by_name = review_source(&app_home, ws, None, "Review java-strings-guide.pdf")
        .await
        .unwrap();
    assert_eq!(by_name.text, "# Java\nStrings are immutable.");
    let missing = review_source(&app_home, "/tmp/other-ws", Some(&draft.id), "Review")
        .await
        .err()
        .expect("review should fail");
    assert!(missing.message.contains("No matching PDF preview"));
    delete_draft(&app_home, &draft.id).unwrap();
    assert!(review_source(&app_home, ws, Some(&draft.id), "Review")
        .await
        .is_err());
    fs::remove_dir_all(&app_home).unwrap();
}

#[tokio::test]
async fn prune_drafts_removes_stale_draft_files_and_keeps_recent_ones() {
    let app_home = temp_dir("yantra-prune-");
    let old = create_draft(
        &app_home,
        &Uuid::new_v4().to_string(),
        "/tmp/ws",
        "old.pdf",
        "Old",
        b"%PDF- old",
        "old",
    )
    .unwrap();
    let fresh = create_draft(
        &app_home,
        &Uuid::new_v4().to_string(),
        "/tmp/ws",
        "fresh.pdf",
        "Fresh",
        b"%PDF- fresh",
        "fresh",
    )
    .unwrap();
    let dir = app_home.join("drafts");
    let old_time = SystemTime::now() - Duration::from_secs(30 * 24 * 60 * 60);
    for name in [format!("{}.pdf", old.id), format!("{}.json", old.id)] {
        let file = fs::File::options().write(true).open(dir.join(name)).unwrap();
        file.set_modified(old_time).unwrap();
    }
    let removed = prune_drafts(&app_home);
    assert_eq!(removed, 2);
    assert!(read_draft(&app_home, &old.id).unwrap().is_none());
    assert!(read_draft(&app_home, &fresh.id).unwrap().is_some());
    fs::remove_dir_all(&app_home).unwrap();
}
