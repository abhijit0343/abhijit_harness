mod common;

use base64::Engine;
use common::{flatten_file_paths, temp_dir, write_file};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use uuid::Uuid;
use yantra::workspace::*;

#[test]
fn build_workspace_tree_walks_files_skips_ignored_dirs_and_symlinks_and_sorts_dirs_first() {
    let root = temp_dir("yantra-ws-");
    let outside = temp_dir("yantra-outside-");
    write_file(&root, "README.md", "# readme\n");
    write_file(&root, ".gitignore", "node_modules\n");
    write_file(&root, "src/app.js", "app\n");
    write_file(&root, "src/utils/helper.js", "helper\n");
    write_file(&root, "node_modules/pkg/index.js", "nope\n");
    write_file(&root, ".git/HEAD", "ref: refs/heads/main\n");
    write_file(&root, ".hidden/secret.txt", "nope\n");
    write_file(&root, "dist/out.js", "nope\n");
    write_file(&root, ".github/workflows/ci.yml", "name: ci\n");
    fs::create_dir_all(root.join("empty")).unwrap();
    let outside_file = write_file(&outside, "secret.txt", "outside\n");
    symlink(&outside_file, root.join("link.txt")).unwrap();
    symlink(&outside, root.join("linked-dir")).unwrap();
    symlink(root.join("README.md"), root.join("src/readme-link.md")).unwrap();

    let result = build_workspace_tree(&root);
    assert!(!result.truncated);
    assert_eq!(result.total_files, 5);
    let top: Vec<String> = result
        .tree
        .iter()
        .map(|n| format!("{}:{}", n.kind(), n.path()))
        .collect();
    assert_eq!(
        top,
        vec![
            "dir:.github",
            "dir:src",
            "file:.gitignore",
            "file:README.md"
        ]
    );
    let src = result.tree.iter().find(|n| n.path() == "src").unwrap();
    let src_children: Vec<String> = src
        .children()
        .unwrap()
        .iter()
        .map(|n| format!("{}:{}", n.kind(), n.path()))
        .collect();
    assert_eq!(src_children, vec!["dir:src/utils", "file:src/app.js"]);

    let mut paths = flatten_file_paths(&result.tree);
    paths.sort();
    assert_eq!(
        paths,
        vec![
            ".github/workflows/ci.yml",
            ".gitignore",
            "README.md",
            "src/app.js",
            "src/utils/helper.js"
        ]
    );
    assert!(!paths.iter().any(|p| p.starts_with("node_modules/")));
    assert!(!paths.iter().any(|p| p == "link.txt"));

    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

#[tokio::test]
async fn resolve_workspace_input_validates_folders_and_expands_tilde() {
    let root = temp_dir("yantra-ws-");
    assert_eq!(resolve_workspace_input(root.to_str().unwrap()).unwrap(), root.to_string_lossy());
    assert_eq!(
        resolve_workspace_input(&format!("  {}  ", root.display())).unwrap(),
        root.to_string_lossy()
    );
    let home = fs::canonicalize(dirs::home_dir().unwrap()).unwrap();
    assert_eq!(resolve_workspace_input("~").unwrap(), home.to_string_lossy());

    let file = write_file(&root, "file.txt", "x");
    assert!(resolve_workspace_input(file.to_str().unwrap()).unwrap_err().message.contains("Not a folder"));
    assert!(resolve_workspace_input(root.join("missing").to_str().unwrap())
        .unwrap_err()
        .message
        .contains("Folder not found"));
    assert_eq!(resolve_workspace_input("").unwrap_err().message, "Enter a folder path.");
    assert_eq!(resolve_workspace_input("   ").unwrap_err().message, "Enter a folder path.");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn resolve_workspace_file_keeps_reads_inside_the_workspace() {
    let root = temp_dir("yantra-ws-");
    let outside = temp_dir("yantra-outside-");
    write_file(&root, "src/app.js", "console.log(\"hi\");\n");
    write_file(&root, "dir/keep.txt", "keep\n");
    let outside_file = write_file(&outside, "secret.txt", "secret\n");
    symlink(&outside_file, root.join("escape.txt")).unwrap();

    let file = resolve_workspace_file(&root, "src/app.js").unwrap();
    assert_eq!(file.rel, "src/app.js");
    assert_eq!(file.abs, root.join("src/app.js"));
    assert_eq!(file.size, "console.log(\"hi\");\n".len() as u64);
    let absolute = resolve_workspace_file(&root, root.join("src/app.js").to_str().unwrap()).unwrap();
    assert_eq!(absolute.rel, "src/app.js");

    for (path, needle) in [
        ("../outside/secret.txt", "inside the workspace"),
        (outside_file.to_str().unwrap(), "inside the workspace"),
        ("escape.txt", "inside the workspace"),
        ("missing.txt", "File not found"),
        ("src", "Not a file"),
        ("", "Missing file path"),
    ] {
        let err = resolve_workspace_file(&root, path).unwrap_err();
        assert!(err.message.contains(needle), "{path}: {}", err.message);
    }
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

#[test]
fn read_selected_files_reads_text_skips_binary_and_missing_and_caps_the_list() {
    let root = temp_dir("yantra-ws-");
    write_file(&root, "ok.txt", "hello\n");
    write_file(&root, "dir/note.md", "# note\n");
    write_file(&root, "bin.dat", [0x61u8, 0x00, 0x62, 0x63]);
    let big = "a".repeat(MAX_READ_BYTES as usize + 5000);
    write_file(&root, "big.txt", &big);

    let result = read_selected_files(
        &root,
        &[
            "ok.txt".into(),
            "ok.txt".into(),
            "./ok.txt".into(),
            "dir/note.md".into(),
            "bin.dat".into(),
            "missing.txt".into(),
            "big.txt".into(),
        ],
    );
    let paths: Vec<&str> = result.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, vec!["ok.txt", "dir/note.md", "big.txt"]);
    assert_eq!(result.files[0].text, "hello\n");
    assert!(result.files[2].truncated);
    assert_eq!(result.files[2].size, MAX_READ_BYTES + 5000);
    assert_eq!(result.files[2].text.len() as u64, MAX_READ_BYTES);
    assert_eq!(result.skipped.len(), 2);
    assert!(result.skipped[0].reason.contains("binary"));
    assert!(result.skipped[1].reason.contains("File not found"));

    let mut names = Vec::new();
    for i in 0..(MAX_CHAT_FILES + 2) {
        let name = format!("many/f{i:02}.txt");
        write_file(&root, &name, format!("file {i}\n"));
        names.push(name);
    }
    let capped = read_selected_files(&root, &names);
    assert_eq!(capped.files.len(), MAX_CHAT_FILES);
    assert_eq!(capped.files.last().unwrap().path, names[MAX_CHAT_FILES - 1]);
    assert_eq!(capped.skipped.len(), 1);
    assert!(capped.skipped[0]
        .reason
        .contains(&format!("Only the first {MAX_CHAT_FILES} selected files")));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn atomic_write_file_replaces_content_preserves_mode_and_leaves_no_temp_files() {
    let root = temp_dir("yantra-ws-");
    let existing = write_file(&root, "script.sh", "old\n");
    fs::set_permissions(&existing, fs::Permissions::from_mode(0o640)).unwrap();
    atomic_write_file(&existing, b"new content\n").unwrap();
    assert_eq!(fs::read_to_string(&existing).unwrap(), "new content\n");
    assert_eq!(fs::metadata(&existing).unwrap().permissions().mode() & 0o777, 0o640);

    let fresh = root.join("fresh.txt");
    atomic_write_file(&fresh, b"fresh\n").unwrap();
    assert_eq!(fs::read_to_string(&fresh).unwrap(), "fresh\n");
    let leftovers: Vec<String> = fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .filter(|name| name.contains(".yantra-"))
        .collect();
    assert!(leftovers.is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn backups_keep_the_original_file_and_undo_restores_every_changed_file_once() {
    let root = temp_dir("yantra-undo-ws-");
    let app_home = temp_dir("yantra-undo-home-");
    let a = write_file(&root, "a.txt", "hello\n");
    let b = write_file(&root, "b.txt", "world\n");
    let run_id = Uuid::new_v4().to_string();

    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "a.txt").unwrap();
    fs::write(&a, "changed once\n").unwrap();
    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "a.txt").unwrap();
    fs::write(&a, "changed twice\n").unwrap();
    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "b.txt").unwrap();
    fs::write(&b, "changed b\n").unwrap();

    let manifest = read_run_manifest(&app_home, &run_id).unwrap();
    assert_eq!(manifest.workspace, root.to_string_lossy());
    let keys: Vec<&String> = manifest.files.keys().collect();
    assert_eq!(keys, vec!["a.txt", "b.txt"]);
    let original = base64::engine::general_purpose::STANDARD
        .decode(manifest.files["a.txt"].original_b64.clone().unwrap())
        .unwrap();
    assert_eq!(original, b"hello\n");
    assert!(manifest.files["a.txt"].existed);

    let mut restored = restore_run(&app_home, &run_id).unwrap();
    restored.sort();
    assert_eq!(restored, vec!["a.txt", "b.txt"]);
    assert_eq!(fs::read_to_string(&a).unwrap(), "hello\n");
    assert_eq!(fs::read_to_string(&b).unwrap(), "world\n");
    assert!(read_run_manifest(&app_home, &run_id).unwrap().undone_at.is_some());

    let err = restore_run(&app_home, &run_id).unwrap_err();
    assert_eq!(err.code.as_deref(), Some("ALREADY_UNDONE"));
    assert_eq!(err.status, 409);
    let err = restore_run(&app_home, "not-a-run-id").unwrap_err();
    assert_eq!(err.code.as_deref(), Some("NOT_FOUND"));
    assert_eq!(err.status, 404);
    let err = read_run_manifest(&app_home, &Uuid::new_v4().to_string()).unwrap_err();
    assert_eq!(err.status, 404);
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&app_home).unwrap();
}

#[test]
fn proposals_are_saved_applied_once_and_can_be_undone() {
    let root = temp_dir("yantra-apply-ws-");
    let app_home = temp_dir("yantra-apply-home-");
    let a = write_file(&root, "a.txt", "hello\n");
    let run_id = Uuid::new_v4().to_string();
    save_proposals(
        &app_home,
        &run_id,
        root.to_str().unwrap(),
        &[ProposalEntry {
            path: "a.txt".into(),
            content: "proposed a\n".into(),
        }],
    )
    .unwrap();
    assert_eq!(fs::read_to_string(&a).unwrap(), "hello\n");
    let before = read_run_manifest(&app_home, &run_id).unwrap();
    assert!(!before.applied);
    assert_eq!(before.proposals.len(), 1);

    let applied = apply_proposals(&app_home, &run_id).unwrap();
    assert_eq!(applied, vec!["a.txt"]);
    assert_eq!(fs::read_to_string(&a).unwrap(), "proposed a\n");
    let after = read_run_manifest(&app_home, &run_id).unwrap();
    assert!(after.applied);
    assert!(after.applied_at.is_some());
    assert_eq!(
        base64::engine::general_purpose::STANDARD
            .decode(after.files["a.txt"].original_b64.clone().unwrap())
            .unwrap(),
        b"hello\n"
    );
    assert!(apply_proposals(&app_home, &run_id).unwrap_err().message.contains("already applied"));
    restore_run(&app_home, &run_id).unwrap();
    assert_eq!(fs::read_to_string(&a).unwrap(), "hello\n");
    assert!(apply_proposals(&app_home, &run_id).unwrap_err().message.contains("already undone"));

    let tool_run = Uuid::new_v4().to_string();
    backup_before_write(&app_home, &tool_run, root.to_str().unwrap(), "a.txt").unwrap();
    assert!(apply_proposals(&app_home, &tool_run)
        .unwrap_err()
        .message
        .contains("no proposed changes"));
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&app_home).unwrap();
}

#[test]
fn resolve_workspace_output_allows_new_nested_files_and_rejects_escapes_or_wrong_extensions() {
    let root = temp_dir("yantra-out-ws-");
    let outside = temp_dir("yantra-out-outside-");
    let ok = resolve_workspace_output(&root, "docs/report.pdf", &[".pdf"]).unwrap();
    assert_eq!(ok.rel, "docs/report.pdf");
    assert_eq!(ok.abs, root.join("docs/report.pdf"));
    assert!(resolve_workspace_output(&root, "../escape.pdf", &[".pdf"])
        .unwrap_err()
        .message
        .contains("inside the workspace"));
    assert!(resolve_workspace_output(&root, "/tmp/escape.pdf", &[".pdf"])
        .unwrap_err()
        .message
        .contains("inside the workspace"));
    assert!(resolve_workspace_output(&root, "report.txt", &[".pdf"])
        .unwrap_err()
        .message
        .contains("must end in .pdf"));
    fs::create_dir_all(root.join("real")).unwrap();
    symlink(&outside, root.join("link")).unwrap();
    assert!(resolve_workspace_output(&root, "link/report.pdf", &[".pdf"])
        .unwrap_err()
        .message
        .contains("inside the workspace"));
    write_file(&root, "plain.txt", "x");
    assert_eq!(resolve_workspace_output(&root, "plain.txt", &[]).unwrap().rel, "plain.txt");
    assert!(resolve_workspace_output(&root, "plain.txt", &[".pdf"])
        .unwrap_err()
        .message
        .contains("must end in .pdf"));
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

#[test]
fn normalize_workspace_path_accepts_workspace_paths_and_rejects_escapes() {
    let workspace = "/tmp/yantra-example";
    assert_eq!(normalize_workspace_path("src/app.js", workspace).unwrap(), "src/app.js");
    assert_eq!(
        normalize_workspace_path("./docs/new folder/plan.md", workspace).unwrap(),
        "docs/new folder/plan.md"
    );
    assert_eq!(
        normalize_workspace_path("/tmp/yantra-example/src/app.js", workspace).unwrap(),
        "src/app.js"
    );
    assert_eq!(normalize_workspace_path("a\\b\\c.txt", workspace).unwrap(), "a/b/c.txt");
    for (path, needle) in [
        ("../outside.txt", "inside the workspace"),
        ("/etc/passwd", "inside the workspace"),
        ("", "Missing file path"),
        (".", "inside the workspace"),
    ] {
        let err = normalize_workspace_path(path, workspace).unwrap_err();
        assert!(err.message.contains(needle), "{path}: {}", err.message);
    }
}

#[test]
fn list_workspace_directory_lists_entries_honours_depth_and_limits_and_rejects_escapes() {
    let root = temp_dir("yantra-ws-");
    let outside = temp_dir("yantra-outside-");
    write_file(&root, "top.txt", "top\n");
    write_file(&root, "src/app.js", "app\n");
    write_file(&root, "src/utils/helper.js", "helper\n");
    write_file(&root, "node_modules/pkg/index.js", "nope\n");
    write_file(&root, ".git/HEAD", "nope\n");
    let outside_file = write_file(&outside, "secret.txt", "secret\n");
    symlink(&outside_file, root.join("link.txt")).unwrap();
    symlink(&outside, root.join("linked-dir")).unwrap();

    let flat = list_workspace_directory(&root, None, 1, 200).unwrap();
    assert_eq!(flat.path, ".");
    let flat_json: Vec<_> = flat
        .entries
        .iter()
        .map(|e| (&e.kind, &e.path, e.size))
        .collect();
    assert_eq!(
        flat_json,
        vec![
            (&"dir".to_string(), &"src".to_string(), None),
            (&"file".to_string(), &"top.txt".to_string(), Some(4)),
        ]
    );
    assert!(!flat.truncated);

    let deep = list_workspace_directory(&root, Some("src"), 2, 200).unwrap();
    let deep_json: Vec<_> = deep
        .entries
        .iter()
        .map(|e| (&e.kind, &e.path, e.size))
        .collect();
    assert_eq!(
        deep_json,
        vec![
            (&"dir".to_string(), &"src/utils".to_string(), None),
            (&"file".to_string(), &"src/utils/helper.js".to_string(), Some(7)),
            (&"file".to_string(), &"src/app.js".to_string(), Some(4)),
        ]
    );
    let limited = list_workspace_directory(&root, Some("."), 2, 1).unwrap();
    assert_eq!(limited.entries.len(), 1);
    assert!(limited.truncated);

    assert!(list_workspace_directory(&root, Some("../"), 1, 50)
        .err().unwrap()
        .message
        .contains("inside the workspace"));
    assert!(list_workspace_directory(&root, Some("linked-dir"), 1, 50)
        .err().unwrap()
        .message
        .contains("inside the workspace"));
    assert!(list_workspace_directory(&root, Some("top.txt"), 1, 50)
        .err().unwrap()
        .message
        .contains("Not a folder"));
    assert!(list_workspace_directory(&root, Some("missing"), 1, 50)
        .err().unwrap()
        .message
        .contains("Folder not found"));
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

#[test]
fn proposals_create_new_files_in_new_folders_and_undo_removes_them() {
    let root = temp_dir("yantra-propose-ws-");
    let app_home = temp_dir("yantra-propose-home-");
    let run_id = Uuid::new_v4().to_string();
    save_proposals(
        &app_home,
        &run_id,
        root.to_str().unwrap(),
        &[ProposalEntry {
            path: "docs/deep/new.md".into(),
            content: "# new\n".into(),
        }],
    )
    .unwrap();
    let applied = apply_proposals(&app_home, &run_id).unwrap();
    assert_eq!(applied, vec!["docs/deep/new.md"]);
    assert_eq!(fs::read_to_string(root.join("docs/deep/new.md")).unwrap(), "# new\n");
    assert!(!read_run_manifest(&app_home, &run_id).unwrap().files["docs/deep/new.md"].existed);
    restore_run(&app_home, &run_id).unwrap();
    assert!(!root.join("docs/deep/new.md").exists());
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&app_home).unwrap();
}

#[test]
fn undo_restores_deleted_file_and_removes_created_file() {
    let root = temp_dir("yantra-delete-ws-");
    let app_home = temp_dir("yantra-delete-home-");
    let run_id = Uuid::new_v4().to_string();
    let existing = write_file(&root, "gone.txt", "original\n");
    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "gone.txt").unwrap();
    fs::remove_file(&existing).unwrap();
    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "nested/new.txt").unwrap();
    fs::create_dir_all(root.join("nested")).unwrap();
    fs::write(root.join("nested/new.txt"), "new\n").unwrap();
    restore_run(&app_home, &run_id).unwrap();
    assert_eq!(fs::read_to_string(root.join("gone.txt")).unwrap(), "original\n");
    assert!(!root.join("nested/new.txt").exists());
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&app_home).unwrap();
}

#[test]
fn new_files_are_backed_up_as_not_existing_and_undo_removes_them() {
    let root = temp_dir("yantra-new-ws-");
    let app_home = temp_dir("yantra-new-home-");
    let run_id = Uuid::new_v4().to_string();
    let target = root.join("docs/new.pdf");
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    backup_before_write(&app_home, &run_id, root.to_str().unwrap(), "docs/new.pdf").unwrap();
    fs::write(&target, "%PDF-new").unwrap();
    let manifest = read_run_manifest(&app_home, &run_id).unwrap();
    let backup = &manifest.files["docs/new.pdf"];
    assert!(backup.original_b64.is_none());
    assert!(!backup.existed);
    assert_eq!(restore_run(&app_home, &run_id).unwrap(), vec!["docs/new.pdf"]);
    assert!(!target.exists());
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&app_home).unwrap();
}

#[test]
fn match_selected_path_accepts_selected_paths_suffixes_and_workspace_absolute_paths() {
    let workspace = "/tmp/yantra-example";
    let selected: HashSet<String> = ["src/app.js", "x/a.js", "y/a.js", "src/utils/a.js"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    assert_eq!(match_selected_path("src/app.js", &selected, workspace).unwrap(), "src/app.js");
    assert_eq!(match_selected_path("./src/app.js", &selected, workspace).unwrap(), "src/app.js");
    assert_eq!(match_selected_path("app.js", &selected, workspace).unwrap(), "src/app.js");
    assert_eq!(
        match_selected_path("utils/a.js", &selected, workspace).unwrap(),
        "src/utils/a.js"
    );
    assert_eq!(
        match_selected_path(&format!("{workspace}/src/app.js"), &selected, workspace).unwrap(),
        "src/app.js"
    );

    for (path, needle) in [
        ("a.js", "more than one selected file"),
        ("other.txt", "not one of the selected files"),
        ("../src/app.js", "inside the workspace and selected"),
        ("..\\src\\app.js", "inside the workspace and selected"),
        (&format!("{workspace}/../../etc/passwd")[..], "inside the workspace and selected"),
        ("", "Missing file path"),
    ] {
        let err = match_selected_path(path, &selected, workspace).unwrap_err();
        assert!(err.message.contains(needle), "{path}: {}", err.message);
    }
}
