use anyhow::{Context, Result, bail};
use globset::{Glob, GlobSet, GlobSetBuilder};
use std::{
    env, fs,
    path::{Component, Path, PathBuf},
};

pub fn workspace_root() -> Result<PathBuf> {
    Ok(dunce::canonicalize(env::current_dir()?)?)
}

pub fn canonicalize_workspace_dir(raw: &str) -> Result<PathBuf> {
    let expanded = crate::config::expand_tilde(raw);
    let canon = dunce::canonicalize(&expanded)
        .with_context(|| format!("Workspace directory does not exist: '{raw}'"))?;
    if !canon.is_dir() {
        bail!("Workspace path is not a directory: '{}'", canon.display());
    }
    Ok(canon)
}

pub fn workspace_root_from_config(config: &crate::config::Config) -> Result<PathBuf> {
    if let Some(raw) = config
        .workspace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return canonicalize_workspace_dir(raw);
    }
    workspace_root()
}

pub fn ensure_within_root(path: &Path, root: &Path, label: &str) -> Result<PathBuf> {
    let canon = dunce::canonicalize(path)?;
    if !canon.starts_with(root) {
        bail!("Security violation: '{label}' escapes workspace");
    }
    Ok(canon)
}

pub fn ensure_parent_dir(target: &Path, root: &Path, label: &str) -> Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).context("Error creating parent directories")?;
        ensure_within_root(parent, root, label)?;
    }
    Ok(())
}

pub fn validate_relative_path(raw: &str) -> Result<&Path> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Security violation: path cannot be empty");
    }
    let rel = Path::new(trimmed);
    if rel.is_absolute() {
        bail!(
            "Security violation: path must be relative to current working directory: '{trimmed}'"
        );
    }
    if rel
        .components()
        .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        bail!("Security violation: path traversal blocked for '{trimmed}'");
    }
    Ok(rel)
}

pub fn ensure_ancestor_within_root(target: &Path, root: &Path, label: &str) -> Result<PathBuf> {
    if let Some(existing) = target
        .ancestors()
        .find(|p| p.exists() || p.symlink_metadata().is_ok())
    {
        // Always canonicalize a directory, never a file. On some filesystems
        // (btrfs subvolumes, overlay mounts), canonicalizing a file path can
        // produce a different result than canonicalizing its parent + filename.
        // When the first existing ancestor IS the target file, step up to its
        // parent for canonicalization to stay consistent with the non-existing case.
        if existing == target && target.is_file()
            && let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty())
        {
            let canon_parent = ensure_within_root(parent, root, label)?;
            let file_name = target.file_name().ok_or_else(|| {
                anyhow::anyhow!("Cannot determine file name from path: {}", target.display())
            })?;
            let joined = canon_parent.join(file_name);
            // The parent (never the file) was canonicalized for btrfs/overlay
            // consistency, so a top-level symlink at the final component is not
            // resolved by that step. Resolve it explicitly to preserve the
            // security boundary: a symlink pointing outside `root` must still be
            // rejected, and one pointing inside resolves to its real location.
            if joined
                .symlink_metadata()
                .is_ok_and(|m| m.file_type().is_symlink())
            {
                return ensure_within_root(&joined, root, label);
            }
            return Ok(joined);
        }

        let canon_anc = ensure_within_root(existing, root, label)?;
        if let Ok(rem) = target.strip_prefix(existing) {
            return Ok(canon_anc.join(rem));
        }
        return Ok(canon_anc);
    }
    Ok(target.to_path_buf())
}

pub fn resolve_existing_under(base_root: &Path, raw: &str, escape_label: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(base_root.to_path_buf());
    }
    let candidate = base_root.join(validate_relative_path(trimmed)?);
    if !candidate.exists() {
        bail!("Target path does not exist: '{trimmed}'");
    }
    ensure_within_root(&candidate, base_root, escape_label)
}

pub fn has_git_dir_component(path: &Path) -> bool {
    path.components().any(|c| c.as_os_str() == ".git")
}

pub fn has_hidden_component(path: &Path) -> bool {
    path.components().any(|c| {
        matches!(
            c,
            Component::Normal(os) if os.as_encoded_bytes().first() == Some(&b'.')
        )
    })
}

pub fn partition_negated_patterns<'a, I>(patterns: I) -> (Vec<String>, Vec<String>)
where
    I: IntoIterator<Item = &'a str>,
{
    let mut neg = Vec::new();
    let mut pos = Vec::new();
    for pat in patterns
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (target, raw) = match pat.strip_prefix('!') {
            Some(s) => (&mut neg, s.trim()),
            None => (&mut pos, pat),
        };
        let cleaned = raw.trim_start_matches('/');
        if !cleaned.is_empty() {
            target.push(cleaned.to_string());
        }
    }
    (neg, pos)
}

pub fn build_globset(patterns: &[String], allow_recursive_shorthand: bool) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        builder.add(Glob::new(pat).with_context(|| format!("Invalid glob pattern: {pat}"))?);
        if let Some(dir_prefix) = pat.strip_suffix("/**").filter(|p| !p.is_empty()) {
            builder.add(
                Glob::new(dir_prefix)
                    .with_context(|| format!("Invalid glob pattern: {dir_prefix}"))?,
            );
            if allow_recursive_shorthand && !dir_prefix.contains(['/', '\\']) {
                let rec_dir = format!("**/{dir_prefix}");
                builder.add(
                    Glob::new(&rec_dir)
                        .with_context(|| format!("Invalid glob pattern: {rec_dir}"))?,
                );
            }
        }
        if allow_recursive_shorthand && !pat.contains(['/', '\\']) {
            let rec = format!("**/{pat}");
            builder.add(Glob::new(&rec).with_context(|| format!("Invalid glob pattern: {rec}"))?);
        }
    }
    Ok(builder.build()?)
}

pub fn build_ancestor_dir_globset(patterns: &[String]) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let mut cur = pat.trim_end_matches("/**").trim_end_matches('/');
        while let Some((parent, _)) = cur.rsplit_once('/') {
            let parent = parent.trim_end_matches('/');
            if parent.is_empty() || parent == "**" {
                break;
            }
            builder
                .add(Glob::new(parent).with_context(|| format!("Invalid glob pattern: {parent}"))?);
            cur = parent;
        }
    }
    Ok(builder.build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use tempfile::TempDir;

    #[test]
    fn workspace_root_from_config_uses_configured_directory() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            workspace: Some(format!("  {}  ", dir.path().display())),
            ..Config::default()
        };
        let resolved = workspace_root_from_config(&cfg).unwrap();
        assert_eq!(resolved, dunce::canonicalize(dir.path()).unwrap());
    }

    #[test]
    fn workspace_root_from_config_rejects_file_and_missing_paths() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("not-a-dir.txt");
        fs::write(&file, "hello").unwrap();

        let file_cfg = Config {
            workspace: Some(file.to_string_lossy().into_owned()),
            ..Config::default()
        };
        let err = workspace_root_from_config(&file_cfg).unwrap_err();
        assert!(err.to_string().contains("not a directory"), "{err}");

        let missing = dir.path().join("does-not-exist");
        let missing_cfg = Config {
            workspace: Some(missing.to_string_lossy().into_owned()),
            ..Config::default()
        };
        let err = workspace_root_from_config(&missing_cfg).unwrap_err();
        assert!(
            err.to_string()
                .contains("Workspace directory does not exist"),
            "{err}"
        );
        assert!(err.to_string().contains("does-not-exist"), "{err}");
    }

    #[test]
    fn workspace_root_from_config_falls_back_when_blank_or_none() {
        let expected = workspace_root().unwrap();

        let none_cfg = Config {
            workspace: None,
            ..Config::default()
        };
        assert_eq!(workspace_root_from_config(&none_cfg).unwrap(), expected);

        let blank_cfg = Config {
            workspace: Some("   ".to_string()),
            ..Config::default()
        };
        assert_eq!(workspace_root_from_config(&blank_cfg).unwrap(), expected);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_ancestor_within_root_rejects_final_component_symlink_escape() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();

        // A secret file that lives OUTSIDE the workspace root.
        let outside = TempDir::new().unwrap();
        let secret = outside.path().join("secret.txt");
        fs::write(&secret, "top secret").unwrap();

        // A symlink INSIDE the root pointing at that outside file. The final
        // component is a symlink, so it must be resolved and rejected even
        // though its parent directory is within the root.
        let link = root.join("link-to-secret");
        symlink(&secret, &link).unwrap();

        let err = ensure_ancestor_within_root(&link, &root, "link").unwrap_err();
        assert!(err.to_string().contains("escapes workspace"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn ensure_ancestor_within_root_allows_regular_and_internal_symlink() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();

        // Regular file in the root: must resolve within the root.
        let regular = root.join("regular.txt");
        fs::write(&regular, "hello").unwrap();
        let resolved = ensure_ancestor_within_root(&regular, &root, "regular").unwrap();
        assert!(
            resolved.starts_with(&root),
            "resolved {} escapes root {}",
            resolved.display(),
            root.display()
        );

        // Symlink in the root pointing at another file in the root: allowed,
        // and resolves to its real in-root location.
        let link = root.join("internal-link");
        symlink(&regular, &link).unwrap();
        let resolved = ensure_ancestor_within_root(&link, &root, "link").unwrap();
        assert!(
            resolved.starts_with(&root),
            "resolved {} escapes root {}",
            resolved.display(),
            root.display()
        );
    }
}
