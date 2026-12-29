#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::cli::{CliArgs, SendCommand, SkillCommand};
use archon::engine::PlanSource;
use std::path::PathBuf;

fn parse_skill(args: &[&str]) -> anyhow::Result<SkillCommand> {
    CliArgs::parse_skill_args(args.iter().map(|s| (*s).to_string()))
}

fn parse_send(args: &[&str]) -> anyhow::Result<SendCommand> {
    CliArgs::parse_send_args(args.iter().map(|s| (*s).to_string()))
}

#[test]
fn parse_skill_subcommands_and_flags() {
    assert_eq!(
        parse_skill(&["check"]).unwrap(),
        SkillCommand::Check {
            name: None,
            dir: None,
            strict: false,
        }
    );
    assert_eq!(
        parse_skill(&["check", "coder", "--strict", "--dir", "./skills"]).unwrap(),
        SkillCommand::Check {
            name: Some("coder".to_string()),
            dir: Some(PathBuf::from("./skills")),
            strict: true,
        }
    );
    assert_eq!(
        parse_skill(&["list", "--dir", "./skills"]).unwrap(),
        SkillCommand::List {
            dir: Some(PathBuf::from("./skills")),
        }
    );
    assert!(parse_skill(&["check", "a", "b"]).is_err());
    assert!(parse_skill(&["check", "--global"]).is_err());
    assert!(parse_skill(&["list", "--strict"]).is_err());
    assert!(parse_skill(&["list", "extra"]).is_err());
    assert!(parse_skill(&["bogus"]).is_err());
}

#[test]
fn parse_plan_flag() {
    let cli = CliArgs::parse_from(
        ["--plan", "./plans/my plan.md", "-p", "hello"]
            .into_iter()
            .map(String::from),
        None,
    )
    .unwrap();
    assert_eq!(
        cli.plan,
        Some(PlanSource::File(PathBuf::from("./plans/my plan.md")))
    );
    assert_eq!(cli.prompt.as_deref(), Some("hello"));
    assert!(cli.headless);

    // `--plan clipboard` selects the system clipboard as the source.
    let cli =
        CliArgs::parse_from(["--plan", "clipboard"].into_iter().map(String::from), None).unwrap();
    assert_eq!(cli.plan, Some(PlanSource::Clipboard));

    // `--plan` without a value is rejected.
    let err = CliArgs::parse_from(["--plan"].into_iter().map(String::from), None).unwrap_err();
    assert!(err.to_string().contains("value"), "{err}");

    // By default no plan is set.
    let cli = CliArgs::parse_from(["-p", "hi"].into_iter().map(String::from), None).unwrap();
    assert!(cli.plan.is_none());
}

#[test]
fn parse_workspace_flags_and_missing_value() {
    for flag in ["-w", "--workspace", "-C"] {
        let cli = CliArgs::parse_from(
            [flag, "/tmp/my-repo", "-p", "hello"]
                .into_iter()
                .map(String::from),
            None,
        )
        .unwrap();
        assert_eq!(cli.workspace, Some(PathBuf::from("/tmp/my-repo")));
        assert_eq!(cli.prompt.as_deref(), Some("hello"));
        assert!(cli.headless);

        let err = CliArgs::parse_from([flag].into_iter().map(String::from), None).unwrap_err();
        assert!(err.to_string().contains("value"), "{err}");
    }
}

#[test]
fn parse_scratch_flag_and_conflict_with_workspace() {
    // `--scratch` on its own is accepted and leaves workspace unset.
    let cli = CliArgs::parse_from(
        ["--scratch", "-p", "hello"].into_iter().map(String::from),
        None,
    )
    .unwrap();
    assert!(cli.scratch);
    assert_eq!(cli.workspace, None);
    assert_eq!(cli.prompt.as_deref(), Some("hello"));

    // `--scratch` and `--workspace` are mutually exclusive (either order).
    let err = CliArgs::parse_from(
        ["--scratch", "-w", "/tmp/x"].into_iter().map(String::from),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("cannot be used with"), "{err}");

    let err = CliArgs::parse_from(
        ["-w", "/tmp/x", "--scratch"].into_iter().map(String::from),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("cannot be used with"), "{err}");

    // Default: scratch is off.
    let cli = CliArgs::parse_from(["-p", "hi"].into_iter().map(String::from), None).unwrap();
    assert!(!cli.scratch);
    assert_eq!(cli.workspace, None);
}

#[test]
fn scratch_dir_for_pid_is_under_tempdir_and_unique_per_pid() {
    let a = archon::cli::scratch_dir_for_pid(1234);
    let b = archon::cli::scratch_dir_for_pid(5678);
    assert!(a.starts_with(std::env::temp_dir()), "{a:?}");
    assert!(a.ends_with("archon-scratch-1234"), "{a:?}");
    assert_ne!(a, b);
}

#[test]
fn resolve_scratch_dir_at_creates_and_canonicalizes() {
    let tmp = tempfile::tempdir().unwrap();
    let target = tmp.path().join("nested/scratch-target");
    assert!(!target.exists());
    let resolved = archon::cli::resolve_scratch_dir_at(&target).unwrap();
    assert!(resolved.is_dir(), "{resolved:?}");
    assert_eq!(dunce::canonicalize(&target).unwrap(), resolved);
}

#[test]
fn parse_send_subcommand() {
    // Basic: positional text
    let cmd = parse_send(&["hello world"]).unwrap();
    assert_eq!(cmd.text, vec!["hello world".to_string()]);
    assert!(!cmd.submit);
    assert!(cmd.host.is_none());
    assert!(cmd.port.is_none());

    // Multiple positional words
    let cmd = parse_send(&["fix", "the", "bug"]).unwrap();
    assert_eq!(
        cmd.text,
        vec!["fix".to_string(), "the".to_string(), "bug".to_string()]
    );

    // --submit flag
    let cmd = parse_send(&["hello", "--submit"]).unwrap();
    assert_eq!(cmd.text, vec!["hello".to_string()]);
    assert!(cmd.submit);

    // --host / --port overrides
    let cmd = parse_send(&["hi", "--host", "127.0.0.1", "--port", "47810"]).unwrap();
    assert_eq!(cmd.host.as_deref(), Some("127.0.0.1"));
    assert_eq!(cmd.port, Some(47810));

    // Empty (no positional args) — valid, text will come from stdin
    let cmd = parse_send(&[]).unwrap();
    assert!(cmd.text.is_empty());
    assert!(!cmd.submit);
}

#[test]
fn parse_listen_flag() {
    let cli = CliArgs::parse_from(["--listen"].into_iter().map(String::from), None).unwrap();
    assert!(cli.listen);

    // Default: listen is off.
    let cli = CliArgs::parse_from(["-p", "hi"].into_iter().map(String::from), None).unwrap();
    assert!(!cli.listen);
}

#[test]
fn parse_voice_flag_and_subcommands() {
    let cli = CliArgs::parse_from(["--voice"].into_iter().map(String::from), None).unwrap();
    assert!(cli.voice);

    let check = CliArgs::parse_from(
        ["voice", "check", "--url", "http://10.0.0.15:8000"]
            .into_iter()
            .map(String::from),
        None,
    )
    .unwrap();
    assert!(matches!(
        check.command,
        Some(archon::cli::ArchonCommand::Voice(ref g))
            if matches!(
                g.command,
                archon::cli::VoiceCommand::Check { ref url }
                    if url.as_deref() == Some("http://10.0.0.15:8000")
            )
    ));

    let mic = CliArgs::parse_from(
        [
            "voice", "mic", "--loop", "--inject", "--submit", "--skill", "feature", "--lang",
            "auto",
        ]
        .into_iter()
        .map(String::from),
        None,
    )
    .unwrap();
    assert!(matches!(
        mic.command,
        Some(archon::cli::ArchonCommand::Voice(ref g))
            if matches!(
                g.command,
                archon::cli::VoiceCommand::Mic {
                    keep_listening: true,
                    inject: true,
                    submit: true,
                    ref skill,
                    ref lang,
                    ..
                } if skill.as_deref() == Some("feature") && lang.as_deref() == Some("auto")
            )
    ));

    let file = CliArgs::parse_from(
        ["voice", "file", "clip.wav", "--lang", "de"]
            .into_iter()
            .map(String::from),
        None,
    )
    .unwrap();
    assert!(matches!(
        file.command,
        Some(archon::cli::ArchonCommand::Voice(ref g))
            if matches!(
                g.command,
                archon::cli::VoiceCommand::File {
                    ref path,
                    ref lang,
                    ..
                } if path == std::path::Path::new("clip.wav") && lang.as_deref() == Some("de")
            )
    ));
}

#[test]
fn parse_profile_flag() {
    let cli = CliArgs::parse_from(["-P", "work"].into_iter().map(String::from), None).unwrap();
    assert_eq!(cli.profile.as_deref(), Some("work"));

    let cli = CliArgs::parse_from(
        ["--profile", "personal"].into_iter().map(String::from),
        None,
    )
    .unwrap();
    assert_eq!(cli.profile.as_deref(), Some("personal"));

    let cli = CliArgs::parse_from(["--profile", ""].into_iter().map(String::from), None).unwrap();
    assert_eq!(cli.profile.as_deref(), Some(""));

    let cli = CliArgs::parse_from(["-p", "hi"].into_iter().map(String::from), None).unwrap();
    assert!(cli.profile.is_none());

    // `--profile` is global, so it works both before and after subcommands.
    let before = CliArgs::parse_from(
        ["--profile", "work", "skill", "list"]
            .into_iter()
            .map(String::from),
        None,
    )
    .unwrap();
    assert_eq!(before.profile.as_deref(), Some("work"));
    assert!(matches!(
        before.command,
        Some(archon::cli::ArchonCommand::Skill(ref g))
            if g.command == SkillCommand::List { dir: None }
    ));

    let after = CliArgs::parse_from(
        ["skill", "list", "--profile", "work"]
            .into_iter()
            .map(String::from),
        None,
    )
    .unwrap();
    assert_eq!(after.profile.as_deref(), Some("work"));
    assert!(matches!(
        after.command,
        Some(archon::cli::ArchonCommand::Skill(ref g))
            if g.command == SkillCommand::List { dir: None }
    ));

    // Piped stdin must not turn a subcommand invocation (with leading `--profile`)
    // into a headless prompt.
    let send_with_pipe = CliArgs::parse_from(
        ["--profile", "work", "send"].into_iter().map(String::from),
        Some("hello from pipe"),
    )
    .unwrap();
    assert_eq!(send_with_pipe.profile.as_deref(), Some("work"));
    assert!(matches!(
        send_with_pipe.command,
        Some(archon::cli::ArchonCommand::Send(ref s)) if s.text.is_empty()
    ));
    assert!(send_with_pipe.prompt.is_none());
    assert!(!send_with_pipe.headless);
}
