#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::config::{Config, list_profiles_in, profile_config_path, validate_profile_name};

#[test]
fn tool_groups_expand_in_enabled_core_provenance_and_cli() {
    let mut cfg = Config::default();
    cfg.app.enabled_tools = vec!["@code".into(), "@rust".into(), "@mycustom".into()];
    cfg.app.core_tools = vec!["@code".into()];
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

    assert!(archon::tools::is_tool_enabled("read_file", &cfg));
    assert!(archon::tools::is_tool_enabled("cargo", &cfg));
    assert!(archon::tools::is_tool_enabled("sqlite", &cfg));
    assert!(archon::tools::is_tool_enabled("plan", &cfg));
    assert!(archon::tools::is_tool_enabled("todo", &cfg));
    assert!(!archon::tools::is_tool_enabled("git", &cfg));

    assert!(archon::tools::is_core_tool("read_file", &cfg));
    assert!(archon::tools::is_core_tool("repo_map", &cfg));
    assert!(!archon::tools::is_core_tool("cargo", &cfg));

    let cyclic = archon::tools::resolve_tool_group("@cyclic_a", &cfg.tool_groups).unwrap();
    assert!(cyclic.contains(&"git".to_string()));
    assert!(cyclic.contains(&"cargo".to_string()));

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
fn config_load_sets_cwd_and_ignores_legacy_sections() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let dir = tmp.path().join("any-dir");
    std::fs::create_dir_all(&dir).unwrap();
    let canon = dunce::canonicalize(&dir).unwrap();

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

    let (cfg, err) = Config::load(&base_cfg_path, &dir);
    assert!(err.is_none(), "{err:?}");
    assert_eq!(cfg.workspace.as_deref(), Some(canon.to_str().unwrap()));
    assert!(!cfg.app.allow_hidden);
    assert_eq!(cfg.app.max_files, 5000);
    assert_eq!(cfg.app.exclude, vec!["dist/**".to_string()]);
}

#[test]
fn knowledge_db_path_defaults_overrides_and_blank_fallback() {
    use archon::config::{DEFAULT_KNOWLEDGE_DB_PATH, KnowledgeSettings, expand_tilde};

    let def = KnowledgeSettings::default();
    assert_eq!(def.db_path, DEFAULT_KNOWLEDGE_DB_PATH);
    assert_eq!(
        def.resolved_db_path(),
        expand_tilde(DEFAULT_KNOWLEDGE_DB_PATH)
    );

    let blank = KnowledgeSettings {
        db_path: "   ".into(),
        ..KnowledgeSettings::default()
    };
    assert_eq!(
        blank.resolved_db_path(),
        expand_tilde(DEFAULT_KNOWLEDGE_DB_PATH)
    );

    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let profile_path = tmp.path().join("work.toml");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

    let global_kb = tmp.path().join("global-kb.db");
    let prof_kb = tmp.path().join("work-kb.db");

    std::fs::write(
        &base_cfg_path,
        format!("[knowledge]\ndb_path = \"{}\"\n", global_kb.display()),
    )
    .unwrap();
    std::fs::write(
        &profile_path,
        format!("[knowledge]\ndb_path = \"{}\"\n", prof_kb.display()),
    )
    .unwrap();

    let (base_cfg, base_err) = Config::load(&base_cfg_path, &dir);
    assert!(base_err.is_none(), "{base_err:?}");
    assert_eq!(base_cfg.knowledge.resolved_db_path(), global_kb);

    let (prof_cfg, prof_err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&profile_path));
    assert!(prof_err.is_none(), "{prof_err:?}");
    assert_eq!(prof_cfg.knowledge.resolved_db_path(), prof_kb);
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
    let profile_path = tmp.path().join("alt.toml");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        "[ipc]\nenabled = true\nhost = \"::1\"\nport = 48123\n",
    )
    .unwrap();
    std::fs::write(&profile_path, "[ipc]\nport = 48999\n").unwrap();

    let (base_cfg, base_err) = Config::load(&base_cfg_path, &dir);
    assert!(base_err.is_none(), "{base_err:?}");
    assert!(base_cfg.ipc.enabled);
    assert_eq!(base_cfg.ipc.host, "::1");
    assert_eq!(base_cfg.ipc.port, 48123);

    let (prof_cfg, prof_err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&profile_path));
    assert!(prof_err.is_none(), "{prof_err:?}");
    assert!(prof_cfg.ipc.enabled);
    assert_eq!(prof_cfg.ipc.host, "::1");
    assert_eq!(prof_cfg.ipc.port, 48999);
}

#[test]
fn comfyui_settings_defaults_and_profile_overrides() {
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
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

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

    let (base_cfg, base_err) = Config::load(&base_cfg_path, &dir);
    assert!(base_err.is_none(), "{base_err:?}");
    assert_eq!(
        base_cfg.comfyui.server_url,
        "https://remote-comfy.example.com"
    );
    assert_eq!(base_cfg.comfyui.api_key, "global-key");
    assert!(base_cfg.comfyui.allow_private);
    assert_eq!(base_cfg.comfyui.request_timeout_secs, 45);
    assert_eq!(base_cfg.comfyui.poll_timeout_secs, 300);
    assert_eq!(base_cfg.comfyui.poll_interval_ms, 2000);
    assert_eq!(base_cfg.comfyui.output_dir, "~/global-images");
    assert_eq!(base_cfg.comfyui.image_preset, "moss_image");
    assert_eq!(
        base_cfg.comfyui.headers.get("X-Global"),
        Some(&"yes".to_string())
    );

    // Profile changing `server_url` to a different origin drops global credentials.
    let diff_origin_profile = tmp.path().join("profiles").join("local.toml");
    std::fs::create_dir_all(diff_origin_profile.parent().unwrap()).unwrap();
    std::fs::write(
        &diff_origin_profile,
        r#"
[comfyui]
server_url = "http://192.168.1.50:8188"
poll_timeout_secs = 600
output_dir = "./renders"
image_preset = "krea2"

[comfyui.headers]
X-Profile = "true"
"#,
    )
    .unwrap();

    let (prof_cfg, prof_err) =
        Config::load_with_profile(&base_cfg_path, &dir, Some(&diff_origin_profile));
    assert!(prof_err.is_none(), "{prof_err:?}");
    assert_eq!(prof_cfg.comfyui.server_url, "http://192.168.1.50:8188");
    assert!(prof_cfg.comfyui.api_key.is_empty());
    assert!(prof_cfg.comfyui.allow_private);
    assert_eq!(prof_cfg.comfyui.request_timeout_secs, 45);
    assert_eq!(prof_cfg.comfyui.poll_timeout_secs, 600);
    assert_eq!(prof_cfg.comfyui.output_dir, "./renders");
    assert_eq!(prof_cfg.comfyui.image_preset, "krea2");
    assert!(!prof_cfg.comfyui.headers.contains_key("X-Global"));
    assert_eq!(
        prof_cfg.comfyui.headers.get("X-Profile"),
        Some(&"true".to_string())
    );

    // Same-origin profile override (different path only) preserves global credentials.
    let same_origin_profile = tmp.path().join("profiles").join("same.toml");
    std::fs::write(
        &same_origin_profile,
        r#"
[comfyui]
server_url = "https://remote-comfy.example.com/subpath/"

[comfyui.headers]
X-Profile = "true"
"#,
    )
    .unwrap();
    let (same_cfg, same_err) =
        Config::load_with_profile(&base_cfg_path, &dir, Some(&same_origin_profile));
    assert!(same_err.is_none(), "{same_err:?}");
    assert_eq!(same_cfg.comfyui.api_key, "global-key");
    assert_eq!(
        same_cfg.comfyui.headers.get("X-Global"),
        Some(&"yes".to_string())
    );
    assert_eq!(
        same_cfg.comfyui.headers.get("X-Profile"),
        Some(&"true".to_string())
    );
}

#[test]
fn profile_name_validation_and_path_resolution() {
    assert!(validate_profile_name("work").is_ok());
    assert!(validate_profile_name("my-profile_2").is_ok());
    let path = profile_config_path("work").unwrap();
    assert!(
        path.ends_with("profiles/work.toml"),
        "unexpected path: {}",
        path.display()
    );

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
fn profile_layers_over_base() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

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

    let profile_path = tmp.path().join("profiles").join("work.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(&profile_path, "[app]\ndefault_model = \"profile-model\"\n").unwrap();

    let (base_cfg, err) = Config::load(&base_cfg_path, &dir);
    assert!(err.is_none(), "{err:?}");
    assert_eq!(base_cfg.app.default_model, "base-model");
    assert_eq!(base_cfg.app.max_files, 1000);
    assert!(base_cfg.profile_name.is_none());

    let (prof_cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&profile_path));
    assert!(err.is_none(), "{err:?}");
    assert_eq!(prof_cfg.app.default_model, "profile-model");
    assert_eq!(prof_cfg.app.max_files, 1000);
    assert_eq!(prof_cfg.profile_name.as_deref(), Some("work"));
}

#[test]
fn missing_profile_file_returns_warning() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let missing_profile = tmp.path().join("profiles").join("ghost.toml");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            "[app]\nhistory_dir = \"{}\"\ndefault_model = \"base-model\"\n",
            history_dir.display()
        ),
    )
    .unwrap();

    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&missing_profile));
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

    std::fs::write(dir.join("zeta.toml"), "x").unwrap();
    std::fs::write(dir.join("alpha.toml"), "x").unwrap();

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

    assert!(list_profiles_in(&tmp.path().join("does-not-exist")).is_empty());
}

#[test]
fn broken_profile_toml_preserves_base_and_clears_profile_name() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            "[app]\nhistory_dir = \"{}\"\ndefault_model = \"base-model\"\nmax_files = 777\n",
            history_dir.display()
        ),
    )
    .unwrap();

    let bad_syntax = tmp.path().join("profiles").join("bad_syntax.toml");
    std::fs::create_dir_all(bad_syntax.parent().unwrap()).unwrap();
    std::fs::write(&bad_syntax, "[app\ndefault_model = \"oops\"\n").unwrap();

    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&bad_syntax));
    let err = err.expect("expected warning for malformed profile TOML");
    assert!(err.contains("bad_syntax.toml"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert_eq!(cfg.app.max_files, 777);
    assert!(cfg.profile_name.is_none());

    let bad_type = tmp.path().join("profiles").join("bad_type.toml");
    std::fs::write(&bad_type, "[app]\nmax_files = \"not-a-number\"\n").unwrap();

    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&bad_type));
    let err = err.expect("expected warning for type error in profile TOML");
    assert!(err.contains("bad_type.toml"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert_eq!(cfg.app.max_files, 777);
    assert!(cfg.profile_name.is_none());

    let dir_profile = tmp.path().join("profiles").join("dir_prof.toml");
    std::fs::create_dir_all(&dir_profile).unwrap();
    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&dir_profile));
    let err = err.expect("expected warning when profile path is a directory");
    assert!(err.contains("is a directory"), "unexpected error: {err}");
    assert_eq!(cfg.app.default_model, "base-model");
    assert!(cfg.profile_name.is_none());

    let broken_base = tmp.path().join("broken_base.toml");
    std::fs::write(&broken_base, "[app\nbroken = true\n").unwrap();
    let valid_profile = tmp.path().join("profiles").join("valid.toml");
    std::fs::write(&valid_profile, "[app]\nmax_files = 123\n").unwrap();

    let (cfg, err) = Config::load_with_profile(&broken_base, &dir, Some(&valid_profile));
    let err = err.expect("expected error for broken base config");
    assert!(err.contains("Config error"), "unexpected error: {err}");
    assert!(
        cfg.profile_name.is_none(),
        "profile_name must be None when config extraction falls back to defaults"
    );
}

#[test]
fn missing_commas_in_auto_approve_returns_config_error() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        r#"
[app]
auto_approve = [
    "read_file"
    "search"
]
"#,
    )
    .unwrap();

    let (_cfg, err) = Config::load(&base_cfg_path, &dir);
    let err = err.expect("expected config error for missing comma in auto_approve");
    assert!(err.contains("Config error"), "unexpected error: {err}");
    assert!(
        !err.contains("using defaults"),
        "error should not claim defaults are used: {err}"
    );
    assert!(
        err.contains(&base_cfg_path.display().to_string()),
        "expected config file path in error: {err}"
    );
}

#[cfg(unix)]
#[test]
fn binary_exits_nonzero_on_invalid_config_toml() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg_dir = tmp.path().join("archon");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_path = cfg_dir.join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
[app]
auto_approve = [
    "read_file"
    "search"
]
"#,
    )
    .unwrap();

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_archon"))
        .env("XDG_CONFIG_HOME", tmp.path())
        .env("HOME", tmp.path())
        .current_dir(tmp.path())
        .arg("-p")
        .arg("hello")
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "expected non-zero exit status on invalid config.toml, stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Config error"),
        "expected 'Config error' on stderr, got: {stderr}"
    );
    assert!(
        stderr.contains(&cfg_path.display().to_string()),
        "expected config path on stderr, got: {stderr}"
    );
}

#[test]
fn profile_table_merges_key_by_key_and_arrays_replace() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let dir = tmp.path().join("dir");
    std::fs::create_dir_all(&dir).unwrap();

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

    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&profile_path));
    assert!(err.is_none(), "{err:?}");
    assert_eq!(cfg.app.exclude, vec!["dist/**".to_string()]);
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

#[test]
fn profile_negation_only_enabled_tools_hides_tool_from_model() {
    let tmp = tempfile::tempdir().unwrap();
    let base_cfg_path = tmp.path().join("config.toml");
    let history_dir = tmp.path().join("history");
    let dir = tmp.path().join("proj");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        &base_cfg_path,
        format!(
            r#"
            [app]
            history_dir = "{}"

            [tool_groups]
            web = ["browser", "fetch_url", "curl"]
            "#,
            history_dir.display()
        ),
    )
    .unwrap();

    let profile_path = tmp.path().join("profiles").join("offline.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(
        &profile_path,
        r#"
        [app]
        enabled_tools = ["!@web"]
        "#,
    )
    .unwrap();

    let (cfg, err) = Config::load_with_profile(&base_cfg_path, &dir, Some(&profile_path));
    assert!(err.is_none(), "{err:?}");
    assert!(cfg.unresolved_group_refs().is_empty());
    assert!(cfg.unresolved_tool_names().is_empty());

    assert!(archon::tools::is_tool_enabled("read_file", &cfg));
    assert!(archon::tools::is_tool_enabled("git", &cfg));
    assert!(!archon::tools::is_tool_enabled("browser", &cfg));
    assert!(!archon::tools::is_tool_enabled("fetch_url", &cfg));
    assert!(!archon::tools::is_tool_enabled("curl", &cfg));
    assert!(
        !archon::tools::is_tool_enabled("process_runner", &cfg),
        "opt-in tools must remain disabled under negation-only enabled_tools"
    );

    let session_tools = archon::tools::SessionToolState::default();
    let turn_tools = archon::tools::TurnToolSet::new(&cfg, &session_tools, None);
    let deferred = turn_tools.deferred_catalog();
    assert!(!deferred.iter().any(|t| t == "browser"));
    assert!(!deferred.iter().any(|t| t == "fetch_url"));
    assert!(!deferred.iter().any(|t| t == "curl"));
    assert!(!deferred.iter().any(|t| t == "process_runner"));
    assert!(deferred.iter().any(|t| t == "git"));
}
