//! Opens URLs and local files with the system default handler.
//!
//! URLs are handed to the browser; image/file paths are handed to the desktop
//! environment's default application (e.g. an image viewer). On Linux this is
//! `xdg-open`, on macOS `open`, and on Windows `cmd /C start`.

use anyhow::{Context, Result};

/// Open `raw` (a URL or a local file path) with the system default handler.
///
/// Surrounding quotes/backticks and whitespace are stripped so that references
/// copied out of inline code (e.g. `` `"http://x.com"` ``) still resolve. A
/// bare `www.` host is promoted to an explicit `https://` URL.
pub fn open_target(raw: &str) -> Result<()> {
    let target = raw
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim();
    if target.is_empty() {
        return Ok(());
    }

    let arg = if target.starts_with("www.") {
        format!("https://{target}")
    } else {
        target.to_string()
    };

    #[cfg(unix)]
    {
        std::process::Command::new("xdg-open")
            .arg(&arg)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .context(
                "failed to launch `xdg-open` (is a desktop environment / xdg-desktop-portal available?)",
            )?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&arg)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .context("failed to launch `open`")?;
        Ok(())
    }

    #[cfg(windows)]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &arg])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .context("failed to launch `start`")?;
        Ok(())
    }
}
