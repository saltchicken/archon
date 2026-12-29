//! Opens clickable TUI link targets: HTTP/HTTPS URLs open in the browser via the
//! OS default handler (`xdg-open` on Linux, `open` on macOS), and local media
//! (video and audio) files open in mpv with a unique window title ("Archon Viewer")
//! and `--force-window=yes` so window managers (e.g. Hyprland) can float
//! Archon-spawned players—even for audio-only files—without over-matching the
//! user's own mpv windows (mpv's class is always "mpv", default title = filename).
//! Local raster images are instead embedded directly into the conversation window
//! (see `ui/images.rs`).

use super::LinkTarget;
use anyhow::{Context, Result};

const fn browser_opener() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "open"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "xdg-open"
    }
}

/// Normalize an HTTP/HTTPS/`www.` URL, lowercasing the ASCII scheme and
/// promoting bare `www.` prefixes to `https://`. Returns `None` if empty or
/// lacking a recognized HTTP(S) prefix.
fn normalize_url(raw: &str) -> Option<String> {
    let target = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim();
    if target.is_empty() {
        return None;
    }

    let bytes = target.as_bytes();
    if bytes
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
    {
        let rest = &target[7..];
        (!rest.is_empty()).then(|| format!("http://{rest}"))
    } else if bytes
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
    {
        let rest = &target[8..];
        (!rest.is_empty()).then(|| format!("https://{rest}"))
    } else if bytes
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"www."))
    {
        let rest = &target[4..];
        (!rest.is_empty()).then(|| format!("https://{target}"))
    } else {
        None
    }
}

/// Resolve a [`LinkTarget`] into `(program, args)` to launch.
fn resolve_launch_command(target: &LinkTarget) -> Option<(&'static str, Vec<String>)> {
    match target {
        LinkTarget::Url(raw) => {
            let url = normalize_url(raw)?;
            Some((browser_opener(), vec![url]))
        }
        LinkTarget::LocalFile(path) => {
            let p = path.trim();
            if p.is_empty() {
                return None;
            }
            // Open local media in mpv with a unique window title so window managers
            // (e.g. Hyprland) can float Archon-spawned players without over-matching
            // the user's own mpv windows (mpv's class is always "mpv" and its default
            // title is just the filename). `--force-window=yes` ensures audio-only
            // files still open a controllable window instead of running headless with
            // detached stdio. macOS falls back to the OS default handler, where no
            // such WM rule applies.
            if cfg!(target_os = "macos") {
                Some((browser_opener(), vec![p.to_string()]))
            } else {
                Some((
                    "mpv",
                    vec![
                        "--title=Archon Viewer".to_string(),
                        "--force-window=yes".to_string(),
                        p.to_string(),
                    ],
                ))
            }
        }
    }
}

/// Open `target` with the appropriate external handler.
pub(super) fn open_link(target: &LinkTarget) -> Result<()> {
    let Some((program, args)) = resolve_launch_command(target) else {
        return Ok(());
    };
    if let LinkTarget::LocalFile(path) = target {
        tracing::info!(program, path = %path.trim(), "Opening local file link");
    }
    spawn_app(program, &args)
}

/// Open a local image file with the OS default image viewer (`xdg-open` on
/// Linux, `open` on macOS).
pub(super) fn open_image_file(path: &std::path::Path) -> Result<()> {
    let path_str = path.to_string_lossy().into_owned();
    if path_str.trim().is_empty() {
        return Ok(());
    }
    let program = browser_opener();
    tracing::info!(program, path = %path_str, "Opening image in external viewer");
    spawn_app(program, &[path_str])
}

/// Open a local file (such as `archon.log`) with the OS default handler
/// (`xdg-open` on Linux, `open` on macOS).
pub(super) fn open_with_system(path: &std::path::Path) -> Result<()> {
    let path_str = path.to_string_lossy().into_owned();
    if path_str.trim().is_empty() {
        return Ok(());
    }
    let program = browser_opener();
    tracing::info!(program, path = %path_str, "Opening file with system handler");
    spawn_app(program, &[path_str])
}

/// Spawn `program` with `args`, detaching stdio so it never blocks the TUI and
/// reaping the child on a background thread so exited viewers do not accumulate
/// as zombie processes.
fn spawn_app(program: &str, args: &[String]) -> Result<()> {
    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .with_context(|| format!("failed to launch `{program}` (is it installed?)"))?;

    let _ = std::thread::Builder::new()
        .name("archon-open-reaper".into())
        .spawn(move || {
            let _ = child.wait();
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn url_normalization_handles_case_and_www_promotion() {
        let (prog, args) =
            resolve_launch_command(&LinkTarget::Url("HTTPS://Example.COM/Path?a=1&b=2".into()))
                .unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["https://Example.COM/Path?a=1&b=2"]);

        let (prog, args) =
            resolve_launch_command(&LinkTarget::Url("WWW.example.com/test".into())).unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["https://WWW.example.com/test"]);

        assert!(resolve_launch_command(&LinkTarget::Url("http://".into())).is_none());
        assert!(resolve_launch_command(&LinkTarget::Url("www.".into())).is_none());
        assert!(resolve_launch_command(&LinkTarget::Url("not-a-url".into())).is_none());
    }

    #[test]
    fn non_ascii_url_prefix_does_not_panic() {
        assert!(resolve_launch_command(&LinkTarget::Url("日本語テスト".into())).is_none());
    }

    #[test]
    fn local_file_resolves_to_video_opener() {
        let path = "/home/u/videos/clip.mp4";
        let (prog, args) = resolve_launch_command(&LinkTarget::LocalFile(path.into())).unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(prog, browser_opener());
            assert_eq!(args, vec![path]);
        } else {
            assert_eq!(prog, "mpv");
            assert_eq!(
                args,
                vec!["--title=Archon Viewer", "--force-window=yes", path]
            );
        }

        // Surrounding whitespace is trimmed.
        let (prog, args) =
            resolve_launch_command(&LinkTarget::LocalFile("  /tmp/clip.mov  ".into())).unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(args, vec!["/tmp/clip.mov"]);
        } else {
            assert_eq!(prog, "mpv");
            assert_eq!(
                args,
                vec![
                    "--title=Archon Viewer",
                    "--force-window=yes",
                    "/tmp/clip.mov"
                ]
            );
        }

        // Audio-only files also open in mpv with a forced window.
        let audio_path = "/home/u/audio/track.flac";
        let (prog, args) =
            resolve_launch_command(&LinkTarget::LocalFile(audio_path.into())).unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(prog, browser_opener());
            assert_eq!(args, vec![audio_path]);
        } else {
            assert_eq!(prog, "mpv");
            assert_eq!(
                args,
                vec!["--title=Archon Viewer", "--force-window=yes", audio_path]
            );
        }

        // Blank paths are rejected (nothing to open).
        assert!(resolve_launch_command(&LinkTarget::LocalFile("   ".into())).is_none());
        assert!(resolve_launch_command(&LinkTarget::LocalFile(String::new())).is_none());
    }
}
