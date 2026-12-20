//! Opens URLs and local image files from clickable TUI links.
//!
//! URLs (and `.svg` files, which `mpv` cannot render) are handed to the browser
//! via the OS default handler (`xdg-open` on Linux, `open` on macOS). Local
//! raster image references are opened directly with `mpv` (see `IMAGE_OPENER`)
//! with `--title` (see `IMAGE_WINDOW_TITLE`, so window managers can target this
//! instance), `--image-display-duration=inf`, and `--` so static images stay
//! open and leading `-` filenames cannot be parsed as options.

use super::LinkTarget;
use anyhow::{Context, Result};

/// Application used to open local raster image references. Kept separate from
/// the system default handler so images don't open in the browser. Change this
/// to point at a different viewer (e.g. `"eog"`, `"nomacs"`) if preferred.
const IMAGE_OPENER: &str = "mpv";

/// Window title applied to the image viewer so a window manager can target
/// *this* mpv instance specifically. Matching on `class` would hit every mpv
/// window (mpv always reports class `mpv`), but only Archon sets this title —
/// keep in sync with the matching `windowrule` in
/// `~/.config/hypr/config/windowrules.lua`.
const IMAGE_WINDOW_TITLE: &str = "Archon Image Viewer";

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

/// Expand a leading `~/` against `$HOME` (since we invoke programs directly
/// without a shell).
fn expand_tilde_with_home(path: &str, home: Option<&str>) -> String {
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = home
        && !home.is_empty()
    {
        let home = home.trim_end_matches('/');
        return format!("{home}/{rest}");
    }
    path.to_string()
}

/// Resolve a [`LinkTarget`] into `(program, args)` to launch.
fn resolve_launch_command_with_home(
    target: &LinkTarget,
    home: Option<&str>,
) -> Option<(&'static str, Vec<String>)> {
    match target {
        LinkTarget::Url(raw) => {
            let url = normalize_url(raw)?;
            Some((browser_opener(), vec![url]))
        }
        LinkTarget::Image(raw) => {
            let cleaned = raw
                .trim()
                .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
                .trim();
            if cleaned.is_empty() {
                return None;
            }
            let path = expand_tilde_with_home(cleaned, home);
            let is_svg =
                path.len() >= 4 && path.as_bytes()[path.len() - 4..].eq_ignore_ascii_case(b".svg");
            if is_svg {
                // `mpv` does not render vector SVGs; hand them to the OS handler.
                // Guard leading `-` so `xdg-open`/`open` cannot treat it as a flag.
                let safe_path = if path.starts_with('-') {
                    format!("./{path}")
                } else {
                    path
                };
                Some((browser_opener(), vec![safe_path]))
            } else {
                Some((
                    IMAGE_OPENER,
                    vec![
                        format!("--title={IMAGE_WINDOW_TITLE}"),
                        "--image-display-duration=inf".to_string(),
                        "--autofit=1920x1080".to_string(),
                        "--".to_string(),
                        path,
                    ],
                ))
            }
        }
    }
}

/// Open `target` with the appropriate external handler.
pub(super) fn open_link(target: &LinkTarget) -> Result<()> {
    let home = std::env::var("HOME").ok();
    let Some((program, args)) = resolve_launch_command_with_home(target, home.as_deref()) else {
        return Ok(());
    };
    spawn_app(program, &args)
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
        let (prog, args) = resolve_launch_command_with_home(
            &LinkTarget::Url("HTTPS://Example.COM/Path?a=1&b=2".into()),
            None,
        )
        .unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["https://Example.COM/Path?a=1&b=2"]);

        let (prog, args) =
            resolve_launch_command_with_home(&LinkTarget::Url("WWW.example.com/test".into()), None)
                .unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["https://WWW.example.com/test"]);

        assert!(
            resolve_launch_command_with_home(&LinkTarget::Url("http://".into()), None).is_none()
        );
        assert!(resolve_launch_command_with_home(&LinkTarget::Url("www.".into()), None).is_none());
        assert!(
            resolve_launch_command_with_home(&LinkTarget::Url("not-a-url".into()), None).is_none()
        );
    }

    #[test]
    fn raster_image_passes_duration_and_double_dash_to_mpv() {
        let (prog, args) =
            resolve_launch_command_with_home(&LinkTarget::Image("ComfyUI_00042_.png".into()), None)
                .unwrap();
        assert_eq!(prog, IMAGE_OPENER);
        assert_eq!(
            args,
            vec![
                format!("--title={IMAGE_WINDOW_TITLE}"),
                "--image-display-duration=inf".to_string(),
                "--autofit=1920x1080".to_string(),
                "--".to_string(),
                "ComfyUI_00042_.png".to_string()
            ]
        );
    }

    #[test]
    fn option_like_image_filename_is_isolated_after_double_dash() {
        let (prog, args) = resolve_launch_command_with_home(
            &LinkTarget::Image("--script=/tmp/evil.png".into()),
            None,
        )
        .unwrap();
        assert_eq!(prog, IMAGE_OPENER);
        assert_eq!(
            args,
            vec![
                format!("--title={IMAGE_WINDOW_TITLE}"),
                "--image-display-duration=inf".to_string(),
                "--autofit=1920x1080".to_string(),
                "--".to_string(),
                "--script=/tmp/evil.png".to_string()
            ]
        );
    }

    #[test]
    fn image_tilde_path_expands_against_home() {
        let (prog, args) = resolve_launch_command_with_home(
            &LinkTarget::Image("~/Pictures/shot.webp".into()),
            Some("/home/tester/"),
        )
        .unwrap();
        assert_eq!(prog, IMAGE_OPENER);
        assert_eq!(
            args,
            vec![
                format!("--title={IMAGE_WINDOW_TITLE}"),
                "--image-display-duration=inf".to_string(),
                "--autofit=1920x1080".to_string(),
                "--".to_string(),
                "/home/tester/Pictures/shot.webp".to_string()
            ]
        );
    }

    #[test]
    fn svg_routes_to_browser_opener_and_guards_leading_dash() {
        let (prog, args) =
            resolve_launch_command_with_home(&LinkTarget::Image("-diagram.SVG".into()), None)
                .unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["./-diagram.SVG"]);

        let (prog, args) =
            resolve_launch_command_with_home(&LinkTarget::Image("/tmp/diagram.svg".into()), None)
                .unwrap();
        assert_eq!(prog, browser_opener());
        assert_eq!(args, vec!["/tmp/diagram.svg"]);
    }

    #[test]
    fn non_ascii_url_prefix_does_not_panic() {
        assert!(
            resolve_launch_command_with_home(&LinkTarget::Url("日本語テスト".into()), None)
                .is_none()
        );
    }
}
