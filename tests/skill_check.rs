#![allow(clippy::unwrap_used, clippy::expect_used)]
use std::fs;
use std::path::Path;

use archon::config::Config;
use archon::skills::check::check_skills_in_dir;

#[test]
fn skill_check_flags_optional_no_default_arg_for_required_hook_param() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("opt-hook")).unwrap();
    fs::write(
        dir.join("opt-hook/SKILL.md"),
        r#"+++
name = "opt-hook"
tools = ["read_file"]

[[args]]
name = "file"
type = "path"
required = false

[[hooks]]
trigger = "on_activate"
tool = "read_file"
args = { files = [{ file_path = "{{file}}" }] }
+++
Read optional file."#,
    )
    .unwrap();

    let cfg = Config::default();
    let report = check_skills_in_dir(dir, "global", &cfg, false, None);
    let opt_hook = report
        .results
        .iter()
        .find(|r| r.name == "opt-hook")
        .unwrap();
    assert!(!opt_hook.is_ok(false));
    assert!(
        opt_hook
            .diagnostics
            .iter()
            .any(|d| d.message.contains("when optional argument(s) are omitted")),
        "{:?}",
        opt_hook.diagnostics
    );
}

#[test]
fn skill_check_flags_super_in_hooks_and_root_disabled_inherited_tools_and_duplicate_shadowing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Duplicate name in same scope: `a_dup` has broken `extends`, `b_dup` is valid.
    fs::create_dir_all(dir.join("a_dup")).unwrap();
    fs::write(
        dir.join("a_dup/SKILL.md"),
        "+++\nname = \"dup\"\nextends = \"missing-parent\"\n+++\nBroken dup.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("b_dup")).unwrap();
    fs::write(
        dir.join("b_dup/SKILL.md"),
        "+++\nname = \"dup\"\n+++\nValid dup.",
    )
    .unwrap();

    // Root skill using `{{super}}` in prompt and hook.
    fs::create_dir_all(dir.join("bad-super")).unwrap();
    fs::write(
        dir.join("bad-super/SKILL.md"),
        r#"+++
name = "bad-super"
tools = ["repo_map"]

[[hooks]]
trigger = "on_activate"
tool = "repo_map"
args = { action = "map", target_path = "{{super}}" }
+++
Use {{super}} without extends."#,
    )
    .unwrap();

    // Parent with a tool disabled in config; child inherits it.
    fs::create_dir_all(dir.join("base-edit")).unwrap();
    fs::write(
        dir.join("base-edit/SKILL.md"),
        "+++\nname = \"base-edit\"\nabstract = true\ntools = [\"edit_file\"]\n+++\nBase.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("child-edit")).unwrap();
    fs::write(
        dir.join("child-edit/SKILL.md"),
        "+++\nname = \"child-edit\"\nextends = \"base-edit\"\ntools = [\"read_file\"]\n+++\nChild.",
    )
    .unwrap();

    let mut cfg = Config::default();
    cfg.app.enabled_tools.retain(|t| t != "edit_file");

    let report = check_skills_in_dir(dir, "test", &cfg, true, None);

    // `a_dup` must retain its own `unknown parent skill 'missing-parent'` error rather than inheriting `b_dup`.
    let a_dup = report
        .results
        .iter()
        .find(|r| r.file_path.ends_with("a_dup/SKILL.md"))
        .unwrap();
    assert!(
        a_dup
            .diagnostics
            .iter()
            .any(|d| d.message.contains("unknown parent skill 'missing-parent'")),
        "{:?}",
        a_dup.diagnostics
    );

    // `bad-super` must flag `{{super}}` in both hook and prompt.
    let bad_super = report
        .results
        .iter()
        .find(|r| r.name == "bad-super")
        .unwrap();
    assert!(
        bad_super
            .diagnostics
            .iter()
            .any(|d| d.message.contains("Hook #1") && d.message.contains("{{super}}")),
        "{:?}",
        bad_super.diagnostics
    );
    assert!(
        bad_super.diagnostics.iter().any(|d| d
            .message
            .contains("Prompt references undeclared template variable `{{super}}`")),
        "{:?}",
        bad_super.diagnostics
    );

    // `child-edit` must warn that inherited `edit_file` is disabled even when filtered to `child-edit`.
    let child_only = check_skills_in_dir(dir, "test", &cfg, true, Some("child-edit"));
    assert_eq!(child_only.results.len(), 1);
    assert!(
        child_only.results[0].diagnostics.iter().any(|d| d
            .message
            .contains("Inherited tool 'edit_file' is not enabled")),
        "{:?}",
        child_only.results[0].diagnostics
    );
}

#[test]
fn skill_check_validates_auto_approve_rules() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("base-aa")).unwrap();
    fs::write(
        dir.join("base-aa/SKILL.md"),
        "+++\nname = \"base-aa\"\nabstract = true\ntools = [\"cargo\", \"edit_file\"]\nauto_approve = [\"*\"]\n+++\nBase.",
    )
    .unwrap();

    // Valid child using `!*` and `cargo:check`.
    fs::create_dir_all(dir.join("valid-child")).unwrap();
    fs::write(
        dir.join("valid-child/SKILL.md"),
        "+++\nname = \"valid-child\"\nextends = \"base-aa\"\nauto_approve = [\"!*\", \"cargo:check\", \"edit_file\"]\n+++\nValid.",
    )
    .unwrap();

    // Invalid rules: unknown tool, unsupported subaction, unknown subaction, whitespace around `:`.
    fs::create_dir_all(dir.join("bad-rules")).unwrap();
    fs::write(
        dir.join("bad-rules/SKILL.md"),
        "+++\nname = \"bad-rules\"\ntools = [\"read_file\", \"cargo\"]\nauto_approve = [\"no_such_tool\", \"read_file:sub\", \"cargo:bogus\", \"cargo : check\"]\n+++\nBad.",
    )
    .unwrap();

    // Warnings: negation without `extends`, and rule targeting tool excluded from skill's `tools`.
    fs::create_dir_all(dir.join("warn-rules")).unwrap();
    fs::write(
        dir.join("warn-rules/SKILL.md"),
        "+++\nname = \"warn-rules\"\ntools = [\"read_file\"]\nauto_approve = [\"!edit_file\", \"edit_file\"]\n+++\nWarn.",
    )
    .unwrap();

    let cfg = Config::default();
    let report = check_skills_in_dir(dir, "test", &cfg, false, None);

    let valid_child = report
        .results
        .iter()
        .find(|r| r.name == "valid-child")
        .unwrap();
    assert!(
        valid_child.is_ok(true),
        "valid-child should pass strict skill check: {:?}",
        valid_child.diagnostics
    );

    let bad_rules = report
        .results
        .iter()
        .find(|r| r.name == "bad-rules")
        .unwrap();
    assert!(!bad_rules.is_ok(false));
    let bad_msgs: Vec<&str> = bad_rules
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        bad_msgs
            .iter()
            .any(|m| m.contains("Unknown tool 'no_such_tool'")),
        "{bad_msgs:?}"
    );
    assert!(
        bad_msgs
            .iter()
            .any(|m| m.contains("does not support subactions")),
        "{bad_msgs:?}"
    );
    assert!(
        bad_msgs
            .iter()
            .any(|m| m.contains("Unknown subaction 'bogus'")),
        "{bad_msgs:?}"
    );
    assert!(
        bad_msgs
            .iter()
            .any(|m| m.contains("Unexpected whitespace around ':'")),
        "{bad_msgs:?}"
    );

    let warn_rules = report
        .results
        .iter()
        .find(|r| r.name == "warn-rules")
        .unwrap();
    assert!(warn_rules.is_ok(false));
    assert!(!warn_rules.is_ok(true));
    let warn_msgs: Vec<&str> = warn_rules
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        warn_msgs
            .iter()
            .any(|m| m.contains("has no effect on a skill without `extends`")),
        "{warn_msgs:?}"
    );
    assert!(
        warn_msgs
            .iter()
            .any(|m| m.contains("not enabled by this skill's `tools`")),
        "{warn_msgs:?}"
    );
}

#[test]
fn repo_skills_directory_passes_skill_check() {
    let repo_skills = Path::new(env!("CARGO_MANIFEST_DIR")).join("skills");
    if repo_skills.is_dir() {
        let cfg = Config::default();
        let report = check_skills_in_dir(&repo_skills, "repo", &cfg, false, None);
        assert!(
            report.is_ok(true),
            "Repo skills check failed:\n{}",
            report.format_report(true)
        );
    }
}

#[test]
fn skill_check_and_resolve_support_tool_groups() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("base-all")).unwrap();
    fs::write(
        dir.join("base-all/SKILL.md"),
        "+++\nname = \"base-all\"\nabstract = true\ntools = [\"*\"]\n+++\nBase.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("git-helper")).unwrap();
    fs::write(
        dir.join("git-helper/SKILL.md"),
        "+++\nname = \"git-helper\"\ntools = [\"@git\", \"read_file\"]\n+++\nGit helper.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("offline-agent")).unwrap();
    fs::write(
        dir.join("offline-agent/SKILL.md"),
        "+++\nname = \"offline-agent\"\nextends = \"base-all\"\ntools = [\"!@web\"]\n+++\nOffline.",
    )
    .unwrap();

    let mut cfg = Config::default();
    cfg.tool_groups
        .insert("git".into(), vec!["git".into(), "github_repo".into()]);
    cfg.tool_groups.insert(
        "web".into(),
        vec!["fetch_url".into(), "curl".into(), "browser".into()],
    );
    let report = check_skills_in_dir(dir, "test", &cfg, true, None);
    assert!(
        report.is_ok(true),
        "Expected group-based skills to pass check:\n{}",
        report.format_report(true)
    );

    let skills =
        archon::skills::discover_skills_with_groups(&dir.to_string_lossy(), &cfg.tool_groups);
    let git_helper = skills.iter().find(|s| s.name == "git-helper").unwrap();
    assert!(git_helper.allows_tool("git"));
    assert!(git_helper.allows_tool("github_repo"));
    assert!(git_helper.allows_tool("read_file"));
    assert!(!git_helper.allows_tool("cargo"));

    let offline = skills.iter().find(|s| s.name == "offline-agent").unwrap();
    assert!(!offline.allows_tool("fetch_url"));
    assert!(!offline.allows_tool("curl"));
    assert!(!offline.allows_tool("browser"));
    assert!(offline.allows_tool("git"));
}

#[test]
fn skill_check_and_resolve_support_custom_tool_groups_and_catch_bad_members() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("custom-ok")).unwrap();
    fs::write(
        dir.join("custom-ok/SKILL.md"),
        "+++\nname = \"custom-ok\"\ntools = [\"@myteam\"]\n+++\nUse custom team tools.",
    )
    .unwrap();

    fs::create_dir_all(dir.join("custom-bad")).unwrap();
    fs::write(
        dir.join("custom-bad/SKILL.md"),
        "+++\nname = \"custom-bad\"\ntools = [\"@broken\"]\n+++\nBroken group.",
    )
    .unwrap();

    fs::create_dir_all(dir.join("custom-empty")).unwrap();
    fs::write(
        dir.join("custom-empty/SKILL.md"),
        "+++\nname = \"custom-empty\"\ntools = [\"@empty\"]\n+++\nEmpty group.",
    )
    .unwrap();

    let mut cfg = Config::default();
    cfg.tool_groups
        .insert("myteam".into(), vec!["git".into(), "cargo".into()]);
    cfg.tool_groups
        .insert("broken".into(), vec!["git".into(), "@no_such_sub".into()]);
    cfg.tool_groups.insert("empty".into(), vec![]);

    let report_ok = check_skills_in_dir(dir, "test", &cfg, true, Some("custom-ok"));
    assert!(
        report_ok.is_ok(true),
        "Expected custom tool group skill to pass:\n{}",
        report_ok.format_report(true)
    );

    let report_bad = check_skills_in_dir(dir, "test", &cfg, true, Some("custom-bad"));
    assert!(
        !report_bad.is_ok(false),
        "Expected broken nested custom group to fail skill check"
    );

    let skills =
        archon::skills::discover_skills_with_groups(&dir.to_string_lossy(), &cfg.tool_groups);
    let custom_ok = skills.iter().find(|s| s.name == "custom-ok").unwrap();
    assert!(custom_ok.allows_tool("git"));
    assert!(custom_ok.allows_tool("cargo"));
    assert!(!custom_ok.allows_tool("browser"));

    // Unresolved nested `@group` sentinels do not leak into resolved skill tools.
    let custom_bad = skills.iter().find(|s| s.name == "custom-bad").unwrap();
    assert_eq!(custom_bad.tools, vec!["git"]);

    // An empty custom group keeps a root skill restricted instead of allowing all tools.
    let custom_empty = skills.iter().find(|s| s.name == "custom-empty").unwrap();
    assert!(custom_empty.tools_restricted);
    assert!(!custom_empty.allows_tool("git"));
}

#[test]
fn skill_check_validates_multi_step_skills() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Valid leaf skills
    fs::create_dir_all(dir.join("coder")).unwrap();
    fs::write(
        dir.join("coder/SKILL.md"),
        "+++\nname = \"coder\"\ntools = [\"*\"]\n+++\nImplement.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("review")).unwrap();
    fs::write(
        dir.join("review/SKILL.md"),
        "+++\nname = \"review\"\ntools = [\"git\", \"review_verdict\"]\n+++\nReview.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("review-no-verdict")).unwrap();
    fs::write(
        dir.join("review-no-verdict/SKILL.md"),
        "+++\nname = \"review-no-verdict\"\ntools = [\"git\"]\n+++\nReview without verdict tool.",
    )
    .unwrap();
    fs::create_dir_all(dir.join("base")).unwrap();
    fs::write(
        dir.join("base/SKILL.md"),
        "+++\nname = \"base\"\nabstract = true\ntools = [\"git\"]\n+++\nBase.",
    )
    .unwrap();

    // Valid multi-step skill
    fs::create_dir_all(dir.join("ship")).unwrap();
    fs::write(
        dir.join("ship/SKILL.md"),
        r#"+++
name = "ship"
description = "Implement then review."
max_iterations = 3

[[steps]]
label = "implement"
skill = "coder"
args = "{{task}}"
gate = "plan"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "implement"
+++"#,
    )
    .unwrap();

    // Broken multi-step skill: unknown target, abstract target, nested multi-step target,
    // missing gate tool, unknown loop_to, extends, and unused prompt body.
    fs::create_dir_all(dir.join("broken-wf")).unwrap();
    fs::write(
        dir.join("broken-wf/SKILL.md"),
        r#"+++
name = "broken-wf"
extends = "base"

[[steps]]
label = "s1"
skill = "does-not-exist"

[[steps]]
label = "s2"
skill = "base"

[[steps]]
label = "s3"
skill = "ship"

[[steps]]
label = "s4"
skill = "review-no-verdict"
gate = "verdict"
loop_to = "missing-label"
+++
Unused prompt body."#,
    )
    .unwrap();

    let mut cfg = Config::default();
    cfg.app.plan_autoloop = true;

    let report = check_skills_in_dir(dir, "test", &cfg, true, None);
    let ship = report.results.iter().find(|r| r.name == "ship").unwrap();
    assert!(
        ship.is_ok(true),
        "expected valid multi-step skill to pass strictly:\n{}",
        report.format_report(true)
    );
    assert_eq!(ship.step_count, 2);

    let broken = report
        .results
        .iter()
        .find(|r| r.name == "broken-wf")
        .unwrap();
    assert!(!broken.is_ok(false));
    let msgs: Vec<&str> = broken
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        msgs.iter().any(|m| m.contains("cannot use `extends`")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("unknown skill 'does-not-exist'")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter().any(|m| m.contains("abstract skill 'base'")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("cannot invoke another multi-step skill 'ship'")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("does not allow the `review_verdict` tool")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("unknown label 'missing-label'")),
        "{msgs:?}"
    );
    assert!(
        msgs.iter().any(|m| m.contains("Prompt body is ignored")),
        "{msgs:?}"
    );
}

#[test]
fn repo_feature_skill_passes_skill_check() {
    let repo_skills = Path::new(env!("CARGO_MANIFEST_DIR")).join("skills");
    let mut cfg = Config::default();
    cfg.app.plan_autoloop = true;
    let report = check_skills_in_dir(&repo_skills, "repo", &cfg, true, Some("feature"));
    assert_eq!(report.results.len(), 1);
    assert!(
        report.is_ok(true),
        "repo 'feature' skill should pass strict skill check:\n{}",
        report.format_report(true)
    );
    assert_eq!(report.results[0].step_count, 4);
}

#[test]
fn repo_feature_v2_skill_passes_skill_check() {
    let repo_skills = Path::new(env!("CARGO_MANIFEST_DIR")).join("skills");
    let mut cfg = Config::default();
    cfg.app.plan_autoloop = true;
    let report = check_skills_in_dir(&repo_skills, "repo", &cfg, true, Some("feature-v2"));
    assert_eq!(report.results.len(), 1);
    assert!(
        report.is_ok(true),
        "repo 'feature-v2' skill should pass strict skill check:\n{}",
        report.format_report(true)
    );
    assert_eq!(report.results[0].step_count, 5);
}

#[test]
fn repo_research_skill_passes_skill_check() {
    let repo_skills = Path::new(env!("CARGO_MANIFEST_DIR")).join("skills");
    let cfg = Config::default();
    let report = check_skills_in_dir(&repo_skills, "repo", &cfg, true, Some("research"));
    assert_eq!(report.results.len(), 1);
    assert!(
        report.is_ok(true),
        "repo skills/research/SKILL.md should pass strict skill check:\n{}",
        report.format_report(true)
    );
}

#[test]
fn repo_git_branch_skill_passes_skill_check() {
    let repo_skills = Path::new(env!("CARGO_MANIFEST_DIR")).join("skills");
    let cfg = Config::default();
    let report = check_skills_in_dir(&repo_skills, "repo", &cfg, true, Some("git-branch"));
    assert_eq!(report.results.len(), 1);
    assert!(
        report.is_ok(true),
        "repo skills/git-branch/SKILL.md should pass strict skill check:\n{}",
        report.format_report(true)
    );
}

#[test]
fn skill_check_validates_model_and_gate_model_rules() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("helper")).unwrap();
    fs::write(
        dir.join("helper/SKILL.md"),
        "+++\nname = \"helper\"\nmodel = \"unconfigured-leaf\"\n+++\nHelper.",
    )
    .unwrap();

    fs::create_dir_all(dir.join("reviewer")).unwrap();
    fs::write(
        dir.join("reviewer/SKILL.md"),
        "+++\nname = \"reviewer\"\ntools = [\"git\"]\n+++\nReview.",
    )
    .unwrap();

    // Multi-step skill with:
    // - top-level `model` (warning)
    // - step 0 `gate_model` on `gate = "always"` + unconfigured `model` (warnings)
    // - step 1 `gate = "verdict"` + `gate_model` (waives `review_verdict` tool requirement!)
    fs::create_dir_all(dir.join("flow")).unwrap();
    fs::write(
        dir.join("flow/SKILL.md"),
        r#"+++
name = "flow"
model = "ignored-top"

[[steps]]
label = "prep"
skill = "helper"
model = "unconfigured-step"
gate_model = "unconfigured-gate"

[[steps]]
label = "rev"
skill = "reviewer"
gate = "verdict"
gate_model = "known-model"
+++"#,
    )
    .unwrap();

    let mut cfg = Config::default();
    cfg.models.push(archon::config::ModelPreset {
        name: "known-model".into(),
        api_model: None,
        context: 32_768,
        max_tool_output_size: 16_384,
        base_url: None,
        think: None,
        temperature: None,
        num_predict: None,
        num_batch: None,
        repeat_penalty: None,
        cost_per_million_input: None,
        cost_per_million_output: None,
        provider: None,
    });

    let report = check_skills_in_dir(dir, "test", &cfg, true, None);
    let helper_res = report.results.iter().find(|r| r.name == "helper").unwrap();
    assert!(
        helper_res
            .diagnostics
            .iter()
            .any(|d| d.message.contains("unconfigured-leaf")),
        "{:?}",
        helper_res.diagnostics
    );

    let flow_res = report.results.iter().find(|r| r.name == "flow").unwrap();
    let flow_msgs: Vec<&str> = flow_res
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    // Errors must be zero: `gate_model` waives `review_verdict` requirement on `reviewer`.
    assert!(flow_res.is_ok(false), "unexpected errors: {flow_msgs:?}");
    assert!(
        flow_msgs
            .iter()
            .any(|m| m.contains("`model` is ignored on a multi-step skill")),
        "{flow_msgs:?}"
    );
    assert!(
        flow_msgs.iter().any(|m| m.contains("unconfigured-step")),
        "{flow_msgs:?}"
    );
    assert!(
        flow_msgs.iter().any(|m| m.contains("unconfigured-gate")),
        "{flow_msgs:?}"
    );
    assert!(
        flow_msgs
            .iter()
            .any(|m| m.contains("does not use a gate model")),
        "{flow_msgs:?}"
    );
}

/*
#[test]
fn skill_check_and_resolve_support_knowledge_frontmatter() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    fs::create_dir_all(dir.join("base-kb")).unwrap();
    fs::write(
        dir.join("base-kb/SKILL.md"),
        "+++\nname = \"base-kb\"\nabstract = true\ntools = [\"read_file\", \"knowledge\"]\nknowledge = [\"coder\", \"rust-ecosystem\"]\n+++\nBase KB.",
    )
    .unwrap();

    fs::create_dir_all(dir.join("child-kb")).unwrap();
    fs::write(
        dir.join("child-kb/SKILL.md"),
        "+++\nname = \"child-kb\"\nextends = \"base-kb\"\nknowledge = [\"!rust-ecosystem\", \"archon-implementation\"]\n+++\nChild KB.",
    )
    .unwrap();

    // Skill declaring `knowledge` while disallowing the `knowledge` tool -> warning.
    fs::create_dir_all(dir.join("no-kb-tool")).unwrap();
    fs::write(
        dir.join("no-kb-tool/SKILL.md"),
        "+++\nname = \"no-kb-tool\"\ntools = [\"read_file\"]\nknowledge = [\"coder\"]\n+++\nNo KB tool.",
    )
    .unwrap();

    // Verify inheritance + `!negation` resolution.
    let scanned = archon::skills::scan_skills_dir(dir);
    let resolved = archon::skills::resolve_skills(scanned);
    let child = resolved.iter().find(|s| s.name == "child-kb").unwrap();
    assert_eq!(child.knowledge, vec!["coder", "archon-implementation"]);

    // Verify `skill check` diagnostics and report metadata.
    let cfg = Config::default();
    let report = check_skills_in_dir(dir, "test", &cfg, false, None);
    let child_res = report
        .results
        .iter()
        .find(|r| r.name == "child-kb")
        .unwrap();
    assert!(child_res.is_ok(true), "{:?}", child_res.diagnostics);
    assert_eq!(child_res.knowledge_count, 2);
    assert!(
        report
            .format_report(false)
            .contains("2 knowledge collections")
    );

    let no_kb_res = report
        .results
        .iter()
        .find(|r| r.name == "no-kb-tool")
        .unwrap();
    assert!(
        no_kb_res
            .diagnostics
            .iter()
            .any(|d| d.message.contains("does not allow the `knowledge` tool")),
        "{:?}",
        no_kb_res.diagnostics
    );
}
*/
