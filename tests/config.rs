#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::config::{
    Config, WorkspaceEnsureOutcome, ensure_workspace_config_with_io, list_profiles_in,
    profile_config_path, validate_profile_name,
};
use std::io::Cursor;

#[test]
fn tool_groups_expand_in_enabled_core_provenance_and_cli() {
    let mut cfg = Config::default();
    cfg.app.enabled_tools = vec!["@code".into(), "@rust".into(), "@mycustom".into()];
    cfg.app.core_tools = vec!["@code".into()];
    // Explicitly define the groups referenced above (no compiled-in defaults).
    cfg.tool_groups.insert(
        "code".into(),
        vec![
            "read_file".into(),
            "edit_file".into(),
            "create_file".into(),
            "search".into(),
            "repo_map".into(),
            "fs".into(),
        ],
    );
    cfg.tool_groups
        .insert("git".into(), vec!["git".into(), "github_repo".into()]);
    cfg.tool_groups.insert("rust".into(), vec!["cargo".into()]);
    cfg.tool_groups
        .insert("planning".into(), vec!["plan".into(), "todo".into()]);
    cfg.tool_groups
        .insert("mycustom".into(), vec!["sqlite".into(), "@planning".into()]);
    cfg.tool_groups
        .insert("cyclic_a".into(), vec!["@cyclic_b".into(), "git".into()]);
    cfg.tool_groups
        .insert("cyclic_b".into(), vec!["@cyclic_a".into(), "cargo".into()]);

    // Enabled tools expanded through top-level and nested custom groups.
    assert!(archon::tools::is_tool_enabled("read_file", &cfg));
    assert!(archon::tools::is_tool_enabled("cargo", &cfg));
    assert!(archon::tools::is_tool_enabled("sqlite", &cfg));
    assert!(archon::tools::is_tool_enabled("plan", &cfg));
    assert!(archon::tools::is_tool_enabled("todo", &cfg));
    assert!(!archon::tools::is_tool_enabled("git", &cfg));

    // Core tools expanded through `@code`.
    assert!(archon::tools::is_core_tool("read_file", &cfg));
    assert!(archon::tools::is_core_tool("repo_map", &cfg));
    assert!(!archon::tools::is_core_tool("cargo", &cfg));

    // Cyclic custom groups terminate safely without infinite recursion.
    let cyclic = archon::tools::resolve_tool_group("@cyclic_a", &cfg.tool_groups).unwrap();
    assert!(cyclic.contains(&"git".to_string()));
    assert!(cyclic.contains(&"cargo".to_string()));

    // CLI `--allowed-tools` validation & restriction with `@group`.
    assert!(cfg.validate_allowed_tools(&["@mycustom".into()]).is_ok());
    assert!(
        cfg.validate_allowed_tools(&["@nonexistent".into()])
            .is_err()
    );

    cfg.restrict_enabled_tools(&["@mycustom".into()]);
    assert!(archon::tools::is_tool_enabled("sqlite", &cfg));
    assert!(archon::tools::is_tool_enabled("plan", &cfg));
    assert!(!archon::tools::is_tool_enabled("read_file", &cfg));
}

#[test]
fn config_load_applies_workspaces_toml_overrides_and_allows_unconfigured_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let history_dir = tmp.path().join("history");

    let proj_dir = tmp.path().join("my-proj");
    let other_dir = tmp.path().join("unconfigured-proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();

    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();
    let canon_other = dunce::canonicalize(&other_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            r#"
            [app]
            history_dir = "{}"
            allow_hidden = false
            enabled_tools = ["read_file", "git"]
            exclude = ["dist/**"]
            max_files = 5000

            # Legacy removed sections should be ignored gracefully.
            [workspace_snapshot]
            file = ["global.md"]

            [[schedules]]
            name = "global-job"
            on_calendar = "daily"
            prompt = "global"
            "#,
            history_dir.display()
        ),
    )
    .unwrap();

    std::fs::write(
        &workspaces_path,
        format!(
            r#"
            [my-proj]
            workspace = "{}"

            [my-proj.app]
            allow_hidden = true
            enabled_tools = ["read_file", "cargo"]
            git_root = false
            exclude = ["generated/**"]
            max_size = 524288

            # Legacy removed workspace schedules should be ignored gracefully.
            [[my-proj.schedules]]
            name = "proj-job"
            on_calendar = "hourly"
            prompt = "local"
            "#,
            canon_proj.display()
        ),
    )
    .unwrap();

    // 1. Configured directory receives overrides cleanly.
    let (cfg, err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(err.is_none(), "unexpected config err: {err:?}");
    assert!(cfg.has_workspace_config);
    assert_eq!(
        cfg.workspace.as_deref(),
        Some(canon_proj.to_string_lossy().as_ref())
    );
    assert_eq!(cfg.workspace_name.as_deref(), Some("my-proj"));
    assert!(cfg.app.allow_hidden);
    assert!(!cfg.app.git_root);
    assert_eq!(cfg.app.enabled_tools, vec!["read_file", "cargo"]);
    assert_eq!(cfg.app.exclude, vec!["generated/**"]);
    assert_eq!(cfg.app.max_size, 524_288);
    assert_eq!(cfg.app.max_files, 5000);

    // 2. Unconfigured directory runs cleanly with global config without creating any workspace dir.
    let (other_cfg, other_err) = Config::load(&base_cfg_path, &workspaces_path, &other_dir);
    assert!(other_err.is_none(), "unexpected config err: {other_err:?}");
    assert!(!other_cfg.has_workspace_config);
    assert_eq!(
        other_cfg.workspace.as_deref(),
        Some(canon_other.to_string_lossy().as_ref())
    );
    assert_eq!(other_cfg.workspace_name, None);
    assert!(!other_cfg.app.allow_hidden);
    assert_eq!(other_cfg.app.enabled_tools, vec!["read_file", "git"]);
    assert!(!tmp.path().join("workspaces").exists());
}

#[test]
fn ensure_workspace_config_defaults_to_no_and_exits_without_adding_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("new-proj");
    std::fs::create_dir_all(&proj_dir).unwrap();

    // Empty Enter (default = No)
    let mut out = Vec::new();
    let mut reader = Cursor::new(b"\n".as_slice());
    let outcome =
        ensure_workspace_config_with_io(&workspaces_path, &proj_dir, Some(&mut reader), &mut out)
            .unwrap();
    assert_eq!(outcome, WorkspaceEnsureOutcome::Declined);
    let printed = String::from_utf8(out).unwrap();
    assert!(printed.contains("[y/N]:"), "{printed}");
    let (cfg, _) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(!cfg.has_workspace_config);

    // Explicit "n"
    let mut out2 = Vec::new();
    let mut reader2 = Cursor::new(b"n\n".as_slice());
    let outcome2 =
        ensure_workspace_config_with_io(&workspaces_path, &proj_dir, Some(&mut reader2), &mut out2)
            .unwrap();
    assert_eq!(outcome2, WorkspaceEnsureOutcome::Declined);
    let (cfg2, _) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(!cfg2.has_workspace_config);
}

#[test]
fn ensure_workspace_config_adds_entry_on_yes_and_skips_prompt_when_already_configured() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("my.proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();

    let mut out = Vec::new();
    let mut reader = Cursor::new(b"y\n".as_slice());
    let outcome =
        ensure_workspace_config_with_io(&workspaces_path, &proj_dir, Some(&mut reader), &mut out)
            .unwrap();
    assert_eq!(outcome, WorkspaceEnsureOutcome::Configured);

    let (cfg, err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(err.is_none(), "unexpected config err: {err:?}");
    assert!(cfg.has_workspace_config);
    assert_eq!(
        cfg.workspace.as_deref(),
        Some(canon_proj.to_string_lossy().as_ref())
    );
    assert_eq!(cfg.workspace_name.as_deref(), Some("my.proj"));

    // Subsequent call (even non-interactive with reader = None) succeeds silently.
    let mut out2 = Vec::new();
    let outcome2 = ensure_workspace_config_with_io::<Cursor<&[u8]>, _>(
        &workspaces_path,
        &proj_dir,
        None,
        &mut out2,
    )
    .unwrap();
    assert_eq!(outcome2, WorkspaceEnsureOutcome::Configured);
    assert!(out2.is_empty());
}

#[test]
fn ensure_workspace_config_handles_collisions_reserved_names_and_non_interactive_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");

    let work_api = tmp.path().join("work").join("api");
    let personal_api = tmp.path().join("personal").join("api");
    let reserved_dir = tmp.path().join("workspaces");
    let unconfigured = tmp.path().join("unconfigured");
    std::fs::create_dir_all(&work_api).unwrap();
    std::fs::create_dir_all(&personal_api).unwrap();
    std::fs::create_dir_all(&reserved_dir).unwrap();
    std::fs::create_dir_all(&unconfigured).unwrap();

    // Non-interactive call on an unconfigured directory must refuse without modifying workspaces.toml.
    let mut out_no_tty = Vec::new();
    let outcome_no_tty = ensure_workspace_config_with_io::<Cursor<&[u8]>, _>(
        &workspaces_path,
        &unconfigured,
        None,
        &mut out_no_tty,
    )
    .unwrap();
    assert_eq!(
        outcome_no_tty,
        WorkspaceEnsureOutcome::NoInteractiveTerminal
    );
    let (cfg_unconf, _) = Config::load(&base_cfg_path, &workspaces_path, &unconfigured);
    assert!(!cfg_unconf.has_workspace_config);

    // Add work/api -> [api]
    let mut out1 = Vec::new();
    let mut r1 = Cursor::new(b"yes\n".as_slice());
    assert_eq!(
        ensure_workspace_config_with_io(&workspaces_path, &work_api, Some(&mut r1), &mut out1)
            .unwrap(),
        WorkspaceEnsureOutcome::Configured
    );

    // Add personal/api -> must not collide with [api]
    let mut out2 = Vec::new();
    let mut r2 = Cursor::new(b"y\n".as_slice());
    assert_eq!(
        ensure_workspace_config_with_io(&workspaces_path, &personal_api, Some(&mut r2), &mut out2)
            .unwrap(),
        WorkspaceEnsureOutcome::Configured
    );

    // Add directory literally named `workspaces` -> must not collide with reserved key `workspaces`
    let mut out3 = Vec::new();
    let mut r3 = Cursor::new(b"y\n".as_slice());
    assert_eq!(
        ensure_workspace_config_with_io(&workspaces_path, &reserved_dir, Some(&mut r3), &mut out3)
            .unwrap(),
        WorkspaceEnsureOutcome::Configured
    );

    let (c1, e1) = Config::load(&base_cfg_path, &workspaces_path, &work_api);
    let (c2, e2) = Config::load(&base_cfg_path, &workspaces_path, &personal_api);
    let (c3, e3) = Config::load(&base_cfg_path, &workspaces_path, &reserved_dir);
    assert!(e1.is_none(), "{e1:?}");
    assert!(e2.is_none(), "{e2:?}");
    assert!(e3.is_none(), "{e3:?}");
    assert_eq!(c1.workspace_name.as_deref(), Some("api"));
    assert_eq!(c2.workspace_name.as_deref(), Some("personal-api"));
    assert_ne!(c3.workspace_name.as_deref(), Some("workspaces"));
}

#[test]
fn ensure_workspace_config_errors_without_mutating_invalid_toml() {
    let tmp = tempfile::tempdir().unwrap();
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("proj");
    std::fs::create_dir_all(&proj_dir).unwrap();

    let broken = "[broken\nworkspace = \"/tmp\"\n";
    std::fs::write(&workspaces_path, broken).unwrap();

    let mut out = Vec::new();
    let mut r = Cursor::new(b"y\n".as_slice());
    let err = ensure_workspace_config_with_io(&workspaces_path, &proj_dir, Some(&mut r), &mut out)
        .unwrap_err();
    assert!(err.to_string().contains("parse error"), "{err}");
    assert_eq!(std::fs::read_to_string(&workspaces_path).unwrap(), broken);
}

#[test]
fn knowledge_db_path_defaults_overrides_and_blank_fallback() {
    use archon::config::{DEFAULT_KNOWLEDGE_DB_PATH, KnowledgeSettings, expand_tilde};

    // Default uses ~/.local/share/archon/knowledge.db
    let def = KnowledgeSettings::default();
    assert_eq!(def.db_path, DEFAULT_KNOWLEDGE_DB_PATH);
    assert_eq!(
        def.resolved_db_path(),
        expand_tilde(DEFAULT_KNOWLEDGE_DB_PATH)
    );

    // Blank/whitespace falls back to default
    let blank = KnowledgeSettings {
        db_path: "   ".into(),
        ..KnowledgeSettings::default()
    };
    assert_eq!(
        blank.resolved_db_path(),
        expand_tilde(DEFAULT_KNOWLEDGE_DB_PATH)
    );

    // Base config and workspace overrides both support `[knowledge] db_path`
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("proj");
    let other_dir = tmp.path().join("other");
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();

    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();
    let global_kb = tmp.path().join("global-kb.db");
    let ws_kb = tmp.path().join("proj-kb.db");

    std::fs::write(
        &base_cfg_path,
        format!("[knowledge]\ndb_path = \"{}\"\n", global_kb.display()),
    )
    .unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            "[proj]\nworkspace = \"{}\"\n\n[proj.knowledge]\ndb_path = \"{}\"\n",
            canon_proj.display(),
            ws_kb.display()
        ),
    )
    .unwrap();

    let (other_cfg, other_err) = Config::load(&base_cfg_path, &workspaces_path, &other_dir);
    assert!(other_err.is_none(), "{other_err:?}");
    assert_eq!(other_cfg.knowledge.resolved_db_path(), global_kb);

    let (proj_cfg, proj_err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(proj_err.is_none(), "{proj_err:?}");
    assert_eq!(proj_cfg.knowledge.resolved_db_path(), ws_kb);
}

#[test]
fn ipc_settings_defaults_and_toml_overrides() {
    use archon::config::IpcSettings;

    let def = IpcSettings::default();
    assert!(!def.enabled);
    assert_eq!(def.host, archon::ipc::DEFAULT_HOST);
    assert_eq!(def.port, archon::ipc::DEFAULT_PORT);

    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("proj");
    let other_dir = tmp.path().join("other");
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        "[ipc]\nenabled = true\nhost = \"::1\"\nport = 48123\n",
    )
    .unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            "[proj]\nworkspace = \"{}\"\n\n[proj.ipc]\nport = 48999\n",
            canon_proj.display()
        ),
    )
    .unwrap();

    let (other_cfg, other_err) = Config::load(&base_cfg_path, &workspaces_path, &other_dir);
    assert!(other_err.is_none(), "{other_err:?}");
    assert!(other_cfg.ipc.enabled);
    assert_eq!(other_cfg.ipc.host, "::1");
    assert_eq!(other_cfg.ipc.port, 48123);

    let (proj_cfg, proj_err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(proj_err.is_none(), "{proj_err:?}");
    assert!(proj_cfg.ipc.enabled);
    assert_eq!(proj_cfg.ipc.host, "::1");
    assert_eq!(proj_cfg.ipc.port, 48999);
}

#[test]
fn comfyui_settings_defaults_and_workspace_overrides() {
    use archon::config::{
        ComfyUiSettings, DEFAULT_COMFYUI_POLL_INTERVAL_MS, DEFAULT_COMFYUI_POLL_TIMEOUT_SECS,
        DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS, DEFAULT_COMFYUI_URL,
    };

    let def = ComfyUiSettings::default();
    assert_eq!(def.server_url, DEFAULT_COMFYUI_URL);
    assert!(def.api_key.is_empty());
    assert!(def.headers.is_empty());
    assert!(!def.allow_private);
    assert_eq!(
        def.request_timeout_secs,
        DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS
    );
    assert_eq!(def.poll_timeout_secs, DEFAULT_COMFYUI_POLL_TIMEOUT_SECS);
    assert_eq!(def.poll_interval_ms, DEFAULT_COMFYUI_POLL_INTERVAL_MS);
    assert!(def.output_dir.is_empty());
    assert!(def.image_preset.is_empty());

    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let proj_dir = tmp.path().join("proj");
    let other_dir = tmp.path().join("other");
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        r#"
[comfyui]
server_url = "https://remote-comfy.example.com"
api_key = "global-key"
allow_private = true
request_timeout_secs = 45
poll_timeout_secs = 300
poll_interval_ms = 2000
output_dir = "~/global-images"
image_preset = "moss_image"

[comfyui.headers]
X-Global = "yes"
"#,
    )
    .unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            r#"
[proj]
workspace = "{}"

[proj.comfyui]
server_url = "http://192.168.1.50:8188"
poll_timeout_secs = 600
output_dir = "./renders"
image_preset = "krea2"

[proj.comfyui.headers]
X-Workspace = "true"
"#,
            canon_proj.display()
        ),
    )
    .unwrap();

    let (other_cfg, other_err) = Config::load(&base_cfg_path, &workspaces_path, &other_dir);
    assert!(other_err.is_none(), "{other_err:?}");
    assert_eq!(
        other_cfg.comfyui.server_url,
        "https://remote-comfy.example.com"
    );
    assert_eq!(other_cfg.comfyui.api_key, "global-key");
    assert!(other_cfg.comfyui.allow_private);
    assert_eq!(other_cfg.comfyui.request_timeout_secs, 45);
    assert_eq!(other_cfg.comfyui.poll_timeout_secs, 300);
    assert_eq!(other_cfg.comfyui.poll_interval_ms, 2000);
    assert_eq!(other_cfg.comfyui.output_dir, "~/global-images");
    assert_eq!(other_cfg.comfyui.image_preset, "moss_image");
    assert_eq!(
        other_cfg.comfyui.headers.get("X-Global"),
        Some(&"yes".to_string())
    );

    let (proj_cfg, proj_err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(proj_err.is_none(), "{proj_err:?}");
    assert_eq!(proj_cfg.comfyui.server_url, "http://192.168.1.50:8188");
    // Workspace changed `server_url` to a different origin without specifying
    // credentials, so global `api_key` and `headers` must NOT be inherited.
    assert!(proj_cfg.comfyui.api_key.is_empty());
    assert!(proj_cfg.comfyui.allow_private);
    assert_eq!(proj_cfg.comfyui.request_timeout_secs, 45);
    assert_eq!(proj_cfg.comfyui.poll_timeout_secs, 600);
    assert_eq!(proj_cfg.comfyui.poll_interval_ms, 2000);
    assert_eq!(proj_cfg.comfyui.output_dir, "./renders");
    assert_eq!(proj_cfg.comfyui.image_preset, "krea2");
    assert!(!proj_cfg.comfyui.headers.contains_key("X-Global"));
    assert_eq!(
        proj_cfg.comfyui.headers.get("X-Workspace"),
        Some(&"true".to_string())
    );

    // Same-origin workspace override (different path only) preserves global credentials.
    let same_origin_dir = tmp.path().join("same-origin");
    std::fs::create_dir_all(&same_origin_dir).unwrap();
    let canon_same = dunce::canonicalize(&same_origin_dir).unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            r#"
[proj]
workspace = "{}"

[proj.comfyui]
server_url = "https://remote-comfy.example.com/subpath/"

[proj.comfyui.headers]
X-Workspace = "true"
"#,
            canon_same.display()
        ),
    )
    .unwrap();
    let (same_cfg, same_err) = Config::load(&base_cfg_path, &workspaces_path, &same_origin_dir);
    assert!(same_err.is_none(), "{same_err:?}");
    assert_eq!(same_cfg.comfyui.api_key, "global-key");
    assert_eq!(
        same_cfg.comfyui.headers.get("X-Global"),
        Some(&"yes".to_string())
    );
    assert_eq!(
        same_cfg.comfyui.headers.get("X-Workspace"),
        Some(&"true".to_string())
    );

    // Profile changing `server_url` to a different origin also drops global credentials,
    // even when a workspace adds its own non-origin header override.
    let profile_path = tmp.path().join("profiles").join("local.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(
        &profile_path,
        "[comfyui]\nserver_url = \"http://10.0.0.5:8188\"\n",
    )
    .unwrap();
    let ws_extra_hdr = tmp.path().join("ws-extra");
    std::fs::create_dir_all(&ws_extra_hdr).unwrap();
    let canon_ws_extra = dunce::canonicalize(&ws_extra_hdr).unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            "[extra]\nworkspace = \"{}\"\n\n[extra.comfyui.headers]\nX-Ws-Only = \"1\"\n",
            canon_ws_extra.display()
        ),
    )
    .unwrap();
    let (prof_cfg, prof_err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &ws_extra_hdr,
        Some(&profile_path),
    );
    assert!(prof_err.is_none(), "{prof_err:?}");
    assert_eq!(prof_cfg.comfyui.server_url, "http://10.0.0.5:8188");
    assert!(prof_cfg.comfyui.api_key.is_empty());
    assert!(!prof_cfg.comfyui.headers.contains_key("X-Global"));
    assert_eq!(
        prof_cfg.comfyui.headers.get("X-Ws-Only"),
        Some(&"1".to_string())
    );
}

#[test]
fn profile_name_validation_and_path_resolution() {
    // Valid names are accepted and map to `<profiles>/<name>.toml`.
    assert!(validate_profile_name("work").is_ok());
    assert!(validate_profile_name("my-profile_2").is_ok());
    let path = profile_config_path("work").unwrap();
    assert!(
        path.ends_with("profiles/work.toml"),
        "unexpected path: {}",
        path.display()
    );

    // Traversal, empty, and non-identifier names are rejected.
    assert!(validate_profile_name("").is_err());
    assert!(validate_profile_name("   ").is_err());
    assert!(validate_profile_name(".").is_err());
    assert!(validate_profile_name("..").is_err());
    assert!(validate_profile_name("../etc").is_err());
    assert!(validate_profile_name("a/b").is_err());
    assert!(validate_profile_name("a\\b").is_err());
    assert!(validate_profile_name("my profile").is_err());
    assert!(validate_profile_name(".hidden").is_err());
    assert!(validate_profile_name("a.b").is_err());
    assert!(validate_profile_name("bad\0name").is_err());
    assert!(profile_config_path("../evil").is_err());
}

#[test]
fn profile_layers_over_base_and_under_workspace() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let history_dir = tmp.path().join("history");

    let proj_dir = tmp.path().join("my-proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();

    // Base config (the default profile) sets a model and max_files.
    std::fs::write(
        &base_cfg_path,
        format!(
            r#"
            [app]
            history_dir = "{}"
            default_model = "base-model"
            max_files = 1000
            "#,
            history_dir.display()
        ),
    )
    .unwrap();

    // Profile overrides only the model; max_files should be inherited from base.
    let profile_path = tmp.path().join("profiles").join("work.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(&profile_path, "[app]\ndefault_model = \"profile-model\"\n").unwrap();

    // Workspace override sets a different model (highest precedence).
    std::fs::write(
        &workspaces_path,
        format!(
            "[my-proj]\nworkspace = \"{}\"\n\n[my-proj.app]\ndefault_model = \"ws-model\"\n",
            canon_proj.display()
        ),
    )
    .unwrap();

    // Configured dir: workspace override wins over both base and profile.
    let (base_cfg, err) = Config::load(&base_cfg_path, &workspaces_path, &proj_dir);
    assert!(err.is_none(), "{err:?}");
    assert_eq!(base_cfg.app.default_model, "ws-model");
    assert_eq!(base_cfg.app.max_files, 1000);

    let (prof_cfg, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &proj_dir,
        Some(&profile_path),
    );
    assert!(err.is_none(), "{err:?}");
    assert_eq!(prof_cfg.app.default_model, "ws-model"); // workspace > profile
    assert_eq!(prof_cfg.app.max_files, 1000); // inherited from base

    // Unconfigured dir (no workspace override): profile wins over base.
    let other_dir = tmp.path().join("unconfigured");
    std::fs::create_dir_all(&other_dir).unwrap();

    let (base_other, err) = Config::load(&base_cfg_path, &workspaces_path, &other_dir);
    assert!(err.is_none(), "{err:?}");
    assert_eq!(base_other.app.default_model, "base-model");
    assert!(base_other.profile_name.is_none());

    let (prof_other, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &other_dir,
        Some(&profile_path),
    );
    assert!(err.is_none(), "{err:?}");
    assert_eq!(prof_other.app.default_model, "profile-model"); // profile > base
    assert_eq!(prof_other.app.max_files, 1000); // inherited from base
    assert_eq!(prof_other.profile_name.as_deref(), Some("work"));
}

#[test]
fn missing_profile_file_returns_warning() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let history_dir = tmp.path().join("history");
    let missing_profile = tmp.path().join("profiles").join("ghost.toml");
    let ws_dir = tmp.path().join("ws");
    std::fs::create_dir_all(&ws_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            "[app]\nhistory_dir = \"{}\"\ndefault_model = \"base-model\"\n",
            history_dir.display()
        ),
    )
    .unwrap();

    let (cfg, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &ws_dir,
        Some(&missing_profile),
    );
    let err = err.expect("expected warning when requested profile file is missing");
    assert!(err.contains("ghost.toml"), "unexpected error: {err}");
    assert!(err.contains("not found"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert!(cfg.profile_name.is_none());
}

#[test]
fn list_profiles_in_returns_sorted_toml_names() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("profiles");
    std::fs::create_dir_all(&dir).unwrap();

    // Valid files are listed sorted.
    std::fs::write(dir.join("zeta.toml"), "x").unwrap();
    std::fs::write(dir.join("alpha.toml"), "x").unwrap();

    // Non-.toml files, empty stems, invalid profile names, and directories are ignored.
    std::fs::write(dir.join("notes.txt"), "x").unwrap();
    std::fs::write(dir.join(".toml"), "x").unwrap();
    std::fs::write(dir.join("my profile.toml"), "x").unwrap();
    std::fs::write(dir.join("a.b.toml"), "x").unwrap();
    std::fs::write(dir.join(" padded .toml"), "x").unwrap();
    std::fs::create_dir_all(dir.join("dir_profile.toml")).unwrap();

    #[cfg(unix)]
    {
        let target = tmp.path().join("linked-target.toml");
        std::fs::write(&target, "[app]\nmax_files = 42\n").unwrap();
        std::os::unix::fs::symlink(&target, dir.join("linked.toml")).unwrap();
        // Broken symlink should be ignored.
        std::os::unix::fs::symlink(tmp.path().join("missing.toml"), dir.join("broken.toml"))
            .unwrap();
    }

    let names = list_profiles_in(&dir);
    #[cfg(unix)]
    assert_eq!(
        names,
        vec![
            "alpha".to_string(),
            "linked".to_string(),
            "zeta".to_string()
        ]
    );
    #[cfg(not(unix))]
    assert_eq!(names, vec!["alpha".to_string(), "zeta".to_string()]);

    // Missing directory -> empty list.
    assert!(list_profiles_in(&tmp.path().join("does-not-exist")).is_empty());
}

#[test]
fn broken_profile_toml_preserves_base_and_workspace_and_clears_profile_name() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let history_dir = tmp.path().join("history");
    let proj_dir = tmp.path().join("proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    let canon_proj = dunce::canonicalize(&proj_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            "[app]\nhistory_dir = \"{}\"\ndefault_model = \"base-model\"\nmax_files = 777\n",
            history_dir.display()
        ),
    )
    .unwrap();
    std::fs::write(
        &workspaces_path,
        format!(
            "[proj]\nworkspace = \"{}\"\n\n[proj.app]\nmax_msg_lines = 42\n",
            canon_proj.display()
        ),
    )
    .unwrap();

    // 1. Invalid TOML syntax in profile must NOT discard base config.toml or workspaces.toml.
    let bad_syntax = tmp.path().join("profiles").join("bad_syntax.toml");
    std::fs::create_dir_all(bad_syntax.parent().unwrap()).unwrap();
    std::fs::write(&bad_syntax, "[app\ndefault_model = \"oops\"\n").unwrap();

    let (cfg, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &proj_dir,
        Some(&bad_syntax),
    );
    let err = err.expect("expected warning for malformed profile TOML");
    assert!(err.contains("bad_syntax.toml"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert_eq!(cfg.app.max_files, 777);
    assert_eq!(cfg.app.max_msg_lines, 42);
    assert!(cfg.profile_name.is_none());

    // 2. Wrong field type in profile is also isolated without resetting base/workspace.
    let bad_type = tmp.path().join("profiles").join("bad_type.toml");
    std::fs::write(&bad_type, "[app]\nmax_files = \"not-a-number\"\n").unwrap();

    let (cfg, err) =
        Config::load_with_profile(&base_cfg_path, &workspaces_path, &proj_dir, Some(&bad_type));
    let err = err.expect("expected warning for type error in profile TOML");
    assert!(err.contains("bad_type.toml"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert_eq!(cfg.app.max_files, 777);
    assert_eq!(cfg.app.max_msg_lines, 42);
    assert!(cfg.profile_name.is_none());

    // 3. A directory at the profile path is rejected cleanly.
    let dir_profile = tmp.path().join("profiles").join("dir_prof.toml");
    std::fs::create_dir_all(&dir_profile).unwrap();
    let (cfg, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &proj_dir,
        Some(&dir_profile),
    );
    let err = err.expect("expected warning when profile path is a directory");
    assert!(err.contains("is a directory"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert!(cfg.profile_name.is_none());

    // 4. When the base config itself fails to parse, fallback defaults must NOT claim
    //    the profile is active.
    let broken_base = tmp.path().join("broken_base.toml");
    std::fs::write(&broken_base, "[app\nbroken = true\n").unwrap();
    let valid_profile = tmp.path().join("profiles").join("valid.toml");
    std::fs::write(&valid_profile, "[app]\nmax_files = 123\n").unwrap();

    let (cfg, err) = Config::load_with_profile(
        &broken_base,
        &workspaces_path,
        &proj_dir,
        Some(&valid_profile),
    );
    let err = err.expect("expected error for broken base config");
    assert!(err.contains("Config error"), "unexpected error: {err}");
    assert!(
        cfg.profile_name.is_none(),
        "profile_name must be None when config extraction falls back to defaults"
    );
}

#[test]
fn profile_table_merges_key_by_key_and_arrays_replace() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");
    let history_dir = tmp.path().join("history");
    let ws_dir = tmp.path().join("ws");
    std::fs::create_dir_all(&ws_dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            r#"
            [app]
            history_dir = "{}"
            exclude = ["target/**", "node_modules/**"]

            [tool_groups]
            base_group = ["read_file", "search"]
            shared = ["read_file"]
            "#,
            history_dir.display()
        ),
    )
    .unwrap();

    let profile_path = tmp.path().join("profiles").join("work.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(
        &profile_path,
        r#"
        [app]
        exclude = ["dist/**"]

        [tool_groups]
        work_group = ["git"]
        shared = ["edit_file"]
        "#,
    )
    .unwrap();

    let (cfg, err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &ws_dir,
        Some(&profile_path),
    );
    assert!(err.is_none(), "{err:?}");
    // Arrays replace completely (Figment semantics).
    assert_eq!(cfg.app.exclude, vec!["dist/**".to_string()]);
    // Tables merge key-by-key.
    assert_eq!(
        cfg.tool_groups.get("base_group"),
        Some(&vec!["read_file".to_string(), "search".to_string()])
    );
    assert_eq!(
        cfg.tool_groups.get("work_group"),
        Some(&vec!["git".to_string()])
    );
    assert_eq!(
        cfg.tool_groups.get("shared"),
        Some(&vec!["edit_file".to_string()])
    );
}
