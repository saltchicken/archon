#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::config::ScheduleConfig;
use archon::schedule::{
    quote_systemd_arg, render_service, render_service_with_profile, render_timer,
    sanitize_unit_component, unit_base_name, workspace_scope,
};
use std::path::Path;

#[test]
fn sanitize_unit_component_normalizes_names() {
    assert_eq!(sanitize_unit_component("Daily_Audit!"), "daily-audit");
    assert_eq!(sanitize_unit_component("---"), "default");
    assert_eq!(
        unit_base_name("archon", "daily_check"),
        "archon-sched-archon--daily-check"
    );
}

#[test]
fn workspace_scope_reserves_global_name() {
    assert_eq!(workspace_scope("archon"), "archon");
    assert_eq!(workspace_scope("global"), "ws-global");
    assert_eq!(workspace_scope("Global!"), "ws-global");
    assert_eq!(workspace_scope("---"), "default");
}

#[test]
fn quote_systemd_arg_escapes_special_chars_and_dollars() {
    assert_eq!(
        quote_systemd_arg("Check $HOME and ${USER} 100% \"now\"\n"),
        "\"Check $$HOME and $${USER} 100%% \\\"now\\\"\\n\""
    );
}

#[test]
fn render_service_and_timer_produce_valid_systemd_units() {
    let sched = ScheduleConfig {
        name: "nightly-review".to_string(),
        enabled: true,
        on_calendar: "*-*-* 02:00:00".to_string(),
        persistent: true,
        skill: Some("review".to_string()),
        prompt: "Review $BRANCH (100%)".to_string(),
        model: Some("gemini-2.5-pro".to_string()),
        system_prompt: None,
        auto_approve: true,
        no_tools: false,
        enabled_tools: Some(vec!["read_file".to_string(), "search".to_string()]),
        save_session: false,
    };

    let service = render_service(
        &sched,
        "archon",
        Path::new("/home/user/project"),
        Path::new("/usr/bin/archon"),
    );
    assert!(service.contains("WorkingDirectory=/home/user/project\n"));
    assert!(!service.contains("WorkingDirectory=\""));
    assert!(service.contains(
        "ExecStart=\"/usr/bin/archon\" --skill \"review\" --model \"gemini-2.5-pro\" -y --allowed-tools \"read_file,search\" --no-save -p \"Review $$BRANCH (100%%)\""
    ));

    let timer = render_timer(
        &sched,
        "archon",
        Path::new("/home/user/project"),
        "archon-sched-archon--nightly-review.service",
    );
    assert!(timer.contains("OnCalendar=*-*-* 02:00:00\n"));
    assert!(timer.contains("Persistent=true\n"));
    assert!(timer.contains("Unit=archon-sched-archon--nightly-review.service\n"));
}

#[test]
fn render_service_with_profile_includes_profile_flag() {
    let sched = ScheduleConfig {
        name: "daily".to_string(),
        enabled: true,
        on_calendar: "daily".to_string(),
        persistent: true,
        skill: None,
        prompt: "Check status".to_string(),
        model: None,
        system_prompt: None,
        auto_approve: false,
        no_tools: true,
        enabled_tools: None,
        save_session: false,
    };

    let with_prof = render_service_with_profile(
        &sched,
        "global",
        Path::new("/home/user"),
        Path::new("/usr/bin/archon"),
        Some("work"),
    );
    assert!(
        with_prof.contains(
            "ExecStart=\"/usr/bin/archon\" --profile \"work\" --no-tools --no-save -p \"Check status\""
        ),
        "unexpected unit:\n{with_prof}"
    );

    let blank_prof = render_service_with_profile(
        &sched,
        "global",
        Path::new("/home/user"),
        Path::new("/usr/bin/archon"),
        Some("   "),
    );
    assert!(
        !blank_prof.contains("--profile"),
        "unexpected --profile in:\n{blank_prof}"
    );
}
