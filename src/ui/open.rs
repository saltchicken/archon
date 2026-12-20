//! Opens URLs and local files.
//!
//! URLs are handed to the browser via the OS default handler (`xdg-open` on
//! Linux, `open` on macOS, `cmd /C start` on Windows). Local image/file
//! references are opened directly with mpv (see `IMAGE_OPENER`) so they show in
//! a dedicated viewer instead of falling through to the browser.

use anyhow::{Context, Result};

/// Application used to open local image/file references. Kept separate from the
/// system default handler so images don't open in the browser. Change this to
/// point at a different viewer (e.g. `"eog"`, `"nomacs"`) if preferred.
const IMAGE_OPENER: &str = "mpv";

/// Open `raw` (a URL or a local file path) with an appropriate handler.
///
/// Surrounding quotes/backticks and whitespace are stripped so that references
/// copied out of inline code (e.g. `` `"http://x.com"` ``) still resolve. A
/// bare `www.` host is promoted to an explicit `https://` URL. URLs open in the
/// browser; anything else is treated as a local file and opened with mpv.
pub fn open_target(raw: &str) -> Result<()> {
    let target = raw
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim();
    if target.is_empty() {
        return Ok(());
    }

    let is_url = target.starts_with("http://")
        || target.starts_with("https://")
        || target.starts_with("www.");

    if is_url {
        let url = if target.starts_with("www.") {
            format!("https://{target}")
        } else {
            target.to_string()
        };
        return open_in_browser(&url);
    }

    // Local image/file reference → dedicated viewer.
    spawn_app(IMAGE_OPENER, &[target])
}

/// Open `url` in the system browser via the OS default handler.
fn open_in_browser(url: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        return spawn_app("open", &[url]);
    }

    #[cfg(windows)]
    {
        // `start` requires an explicit (empty) window-title before the URL.
        return std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .context("failed to launch `start`")?;
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        spawn_app("xdg-open", &[url])
    }
}

/// Spawn `program` with `args`, detaching stdio so it never blocks the TUI.
fn spawn_app(program: &str, args: &[&str]) -> Result<()> {
    std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .context(format!("failed to launch `{program}` (is it installed?)"))?;
    Ok(())
}
