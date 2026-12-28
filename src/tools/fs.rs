use super::{
    BlockingTool, SessionToolState, ToolContext, ToolMeta,
    executor::approval,
    executor::utils::{
        fs::{format_size, render_directory_listing},
        path::{ensure_parent_dir, ensure_within_root, has_git_dir_component},
    },
    parse_args,
};
use crate::config::{Config, format_tilde_path};
use anyhow::{Context, Result, bail};
use pathdiff::diff_paths;
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FsAction {
    /// List files and directories at `path` (defaults to current working directory; also accepts paths under `read_roots` or `write_roots`) with sizes and entry counts.
    List,
    /// Move or rename a file or directory from `path` to `destination` (within CWD or `app.write_roots`).
    Rename,
    /// Copy a file or directory from `path` (CWD, `read_roots`, or `write_roots`) to `destination` (CWD or `write_roots`).
    Copy,
    /// Remove a file or directory at `path` (within CWD or `app.write_roots`). Non-empty directories require `recursive: true`.
    Remove,
}

#[derive(Deserialize, JsonSchema)]
pub struct FsArgs {
    /// The filesystem operation to perform.
    action: FsAction,
    /// Source path (relative to CWD, or absolute/`~/` under allowed roots; defaults to "." for `list`, required for `rename`, `copy`, and `remove`).
    #[serde(default)]
    path: String,
    /// Destination path (relative to CWD, or absolute/`~/` under `app.write_roots`; required for `rename` and `copy`).
    #[serde(default)]
    destination: String,
    /// When `action` is `list`, maximum directory traversal depth (default: 1, max: 5).
    #[serde(default)]
    max_depth: Option<usize>,
    /// When `action` is `remove`, set to `true` to allow deleting a non-empty directory recursively.
    #[serde(default)]
    recursive: bool,
}

fn ensure_not_git_metadata(path: &Path, base_root: &Path) -> Result<()> {
    let rel = diff_paths(path, base_root).unwrap_or_else(|| path.to_path_buf());
    if has_git_dir_component(&rel) {
        bail!("Security violation: cannot modify or delete '.git' repository metadata");
    }
    Ok(())
}

fn check_allowed_for_root(
    rel: &Path,
    base_root: &Path,
    ctx: &ToolContext,
    exclude_set: &globset::GlobSet,
    neg_exclude_set: &globset::GlobSet,
) -> Result<()> {
    if base_root == ctx.root {
        ctx.check_rel_path_allowed(rel, exclude_set, neg_exclude_set)
    } else {
        ctx.check_rel_path_allowed_read_root(rel, exclude_set, neg_exclude_set)
    }
}

fn ensure_dir_children_allowed(
    src_dir: &Path,
    src_root: &Path,
    dst_dir: Option<(&Path, &Path)>,
    check_symlinks: bool,
    ctx: &ToolContext,
) -> Result<()> {
    let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(&[], true)?;

    fn walk(
        src: &Path,
        src_root: &Path,
        dst: Option<(&Path, &Path)>,
        check_symlinks: bool,
        ctx: &ToolContext,
        exclude_set: &globset::GlobSet,
        neg_exclude_set: &globset::GlobSet,
    ) -> Result<()> {
        for entry in fs::read_dir(src)
            .with_context(|| format!("Failed to read directory {}", src.display()))?
        {
            let entry = entry?;
            let ft = entry.file_type()?;
            let src_path = entry.path();
            if ft.is_symlink() && check_symlinks {
                bail!(
                    "Security violation: copying symlinks is not supported ({})",
                    src_path.display()
                );
            }
            let src_rel = diff_paths(&src_path, src_root).unwrap_or_else(|| src_path.clone());
            check_allowed_for_root(&src_rel, src_root, ctx, exclude_set, neg_exclude_set)?;

            let dst_child = dst.map(|(d, d_root)| (d.join(entry.file_name()), d_root));
            if let Some((ref dp, d_root)) = dst_child {
                let dst_rel = diff_paths(dp, d_root).unwrap_or_else(|| dp.clone());
                check_allowed_for_root(&dst_rel, d_root, ctx, exclude_set, neg_exclude_set)?;
            }

            if ft.is_dir() {
                let canon_src = dunce::canonicalize(&src_path).unwrap_or_else(|_| src_path.clone());
                ensure_within_root(&canon_src, src_root, "directory entry")?;
                let canon_rel =
                    diff_paths(&canon_src, src_root).unwrap_or_else(|| canon_src.clone());
                check_allowed_for_root(&canon_rel, src_root, ctx, exclude_set, neg_exclude_set)?;
                walk(
                    &src_path,
                    src_root,
                    dst_child.as_ref().map(|(p, r)| (p.as_path(), *r)),
                    check_symlinks,
                    ctx,
                    exclude_set,
                    neg_exclude_set,
                )?;
            }
        }
        Ok(())
    }

    walk(
        src_dir,
        src_root,
        dst_dir,
        check_symlinks,
        ctx,
        &exclude_set,
        &neg_exclude_set,
    )
}

struct TransferPaths {
    src: PathBuf,
    src_root: PathBuf,
    dst: PathBuf,
    dst_root: PathBuf,
}

fn validate_transfer_paths(args: &FsArgs, ctx: &ToolContext, verb: &str) -> Result<TransferPaths> {
    let is_copy = matches!(args.action, FsAction::Copy);
    let (src_root, src) = if is_copy {
        ctx.resolve_readable_path_with_root(&args.path)?
    } else {
        ctx.resolve_existing_writable_path_with_root(&args.path)?
    };
    if !is_copy && ctx.is_protected_root(&src) {
        bail!("Cannot {verb} protected root directory");
    }
    ensure_not_git_metadata(&src, &src_root)?;

    let (dst_root, dst, _) = ctx.resolve_writable_path_with_root(&args.destination, false)?;
    ensure_not_git_metadata(&dst, &dst_root)?;
    if dst.starts_with(&src) {
        bail!("Cannot {verb} a directory into a subdirectory of itself");
    }
    if src.is_dir() {
        ensure_dir_children_allowed(&src, &src_root, Some((&dst, &dst_root)), is_copy, ctx)?;
    }
    Ok(TransferPaths {
        src,
        src_root,
        dst,
        dst_root,
    })
}

fn copy_dir_recursive(
    src: &Path,
    src_root: &Path,
    dst: &Path,
    dst_root: &Path,
    ctx: &ToolContext,
) -> Result<usize> {
    fs::create_dir_all(dst)
        .with_context(|| format!("Failed to create directory {}", dst.display()))?;
    ensure_within_root(dst, dst_root, "copied directory")?;

    let src_skip_hidden = src_root != ctx.root;
    let dst_skip_hidden = dst_root != ctx.root;

    let mut copied_files = 0usize;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            bail!(
                "Security violation: copying symlinks is not supported ({})",
                entry.path().display()
            );
        }
        let src_path = entry.path();
        ctx.ensure_not_excluded_under_opts(&src_path, src_root, src_skip_hidden)?;
        let dst_path = dst.join(entry.file_name());
        ctx.ensure_not_excluded_under_opts(&dst_path, dst_root, dst_skip_hidden)?;
        if file_type.is_dir() {
            copied_files += copy_dir_recursive(&src_path, src_root, &dst_path, dst_root, ctx)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
            copied_files += 1;
        }
    }
    Ok(copied_files)
}

fn count_dir_items(dir: &Path) -> (usize, usize, u64) {
    let mut stats = (0usize, 0usize, 0u64);
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            let (f, d, b) = count_dir_items(&entry.path());
            stats = (stats.0 + f, stats.1 + 1 + d, stats.2.saturating_add(b));
        } else if ft.is_file() {
            let len = entry.metadata().map_or(0, |m| m.len());
            stats = (stats.0 + 1, stats.1, stats.2.saturating_add(len));
        }
    }
    stats
}

fn resolve_remove_target(raw: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let (root, target) = ctx.resolve_existing_writable_path_with_root(raw)?;
    if ctx.is_protected_root(&target) {
        bail!("Cannot remove protected root directory");
    }
    ensure_not_git_metadata(&target, &root)?;
    if target.is_dir() {
        ensure_dir_children_allowed(&target, &root, None, false, ctx)?;
    }
    Ok(target)
}

fn preview_action(args: &FsArgs, ctx: &ToolContext) -> Result<(String, Option<(String, String)>)> {
    match args.action {
        FsAction::List => {
            let (_, target) = ctx.resolve_readable_dir_with_root(&args.path)?;
            Ok((format!("List directory: {}", target.display()), None))
        }
        FsAction::Rename | FsAction::Copy => {
            let is_rename = matches!(args.action, FsAction::Rename);
            let transfer =
                validate_transfer_paths(args, ctx, if is_rename { "move" } else { "copy" })?;
            let kind = if transfer.src.is_dir() {
                "directory"
            } else {
                "file"
            };
            let title = if is_rename { "Move" } else { "Copy" };
            Ok((
                format!(
                    "{title} {kind} '{}' -> '{}'",
                    args.path.trim(),
                    args.destination.trim()
                ),
                None,
            ))
        }
        FsAction::Remove => {
            let target = resolve_remove_target(&args.path, ctx)?;
            let path_str = args.path.trim();

            if target.is_dir() {
                let (files, dirs, bytes) = count_dir_items(&target);
                if (files > 0 || dirs > 0) && !args.recursive {
                    bail!(
                        "Directory '{path_str}' is not empty ({files} files, {dirs} subdirs). Set `recursive: true` to remove it"
                    );
                }
                Ok((
                    format!(
                        "Remove directory '{path_str}' ({files} file(s), {dirs} subdir(s), {})",
                        format_size(bytes)
                    ),
                    None,
                ))
            } else {
                let size = target.metadata().map_or(0, |m| m.len());
                let diff_preview = (size <= 64 * 1024)
                    .then(|| {
                        fs::read_to_string(&target)
                            .ok()
                            .map(|c| (path_str.to_string(), c))
                    })
                    .flatten();
                Ok((
                    format!("Remove file '{path_str}' ({})", format_size(size)),
                    diff_preview,
                ))
            }
        }
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "fs";
    const DESCRIPTION: &'static str = "Performs filesystem operations: list directory contents (CWD, read_roots, or write_roots), rename/move paths, copy files/directories, or remove files/directories (within CWD or write_roots).";
    const SUBACTIONS: &'static [&'static str] = &["list", "rename", "copy", "remove"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "<list|rename|copy|remove> [path] [destination]";
    const SHORT_SUMMARY: &'static str =
        "List directory contents or rename, copy, and remove files/directories.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = FsArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "path", "destination"]
    }

    fn format_approval(
        out: &mut String,
        args: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        config: &Config,
        active_skill: Option<&str>,
    ) {
        approval::append_filtered_kvs(out, obj, &[]);
        let preview = parse_args::<FsArgs>(args, Self::NAME).and_then(|parsed| {
            preview_action(
                &parsed,
                &ToolContext::new(config, active_skill, None, &SessionToolState::default(), 0)?,
            )
        });
        match preview {
            Ok((summary, maybe_diff)) => {
                let _ = write!(out, "\n--- OPERATION ---\n{summary}\n");
                if let Some((file_path, deleted_content)) = maybe_diff {
                    approval::append_unified_diff(out, &file_path, &deleted_content, "");
                }
            }
            Err(e) => approval::append_warning(out, &e),
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let src_str = args.path.trim();
        let dst_str = args.destination.trim();

        match args.action {
            FsAction::List => {
                let (base_root, target) = ctx.resolve_readable_dir_with_root(src_str)?;
                let display_label = if base_root == ctx.root {
                    diff_paths(&target, &ctx.root)
                        .filter(|p| !p.as_os_str().is_empty())
                        .map_or_else(|| ".".into(), |p| p.to_string_lossy().into_owned())
                } else {
                    format_tilde_path(&target)
                };
                let max_depth = args.max_depth.unwrap_or(1).clamp(1, 5);
                let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(&[], true)?;
                let neg_exclude_ancestors = ctx.build_neg_exclude_ancestor_globset()?;
                render_directory_listing(
                    &target,
                    &base_root,
                    &display_label,
                    max_depth,
                    ctx.max_output_size,
                    |path| {
                        let rel =
                            diff_paths(path, &base_root).unwrap_or_else(|| path.to_path_buf());
                        if path.is_dir() && neg_exclude_ancestors.is_match(&rel) {
                            return true;
                        }
                        check_allowed_for_root(
                            &rel,
                            &base_root,
                            ctx,
                            &exclude_set,
                            &neg_exclude_set,
                        )
                        .is_ok()
                    },
                )
            }
            FsAction::Rename => {
                let transfer = validate_transfer_paths(&args, ctx, "move")?;
                ensure_parent_dir(&transfer.dst, &transfer.dst_root, "destination parent")?;
                fs::rename(&transfer.src, &transfer.dst)
                    .with_context(|| format!("Failed to rename '{src_str}' to '{dst_str}'"))?;
                Ok(format!("Successfully moved '{src_str}' to '{dst_str}'"))
            }
            FsAction::Copy => {
                let transfer = validate_transfer_paths(&args, ctx, "copy")?;
                ensure_parent_dir(&transfer.dst, &transfer.dst_root, "destination parent")?;
                if transfer.src.is_dir() {
                    let count = copy_dir_recursive(
                        &transfer.src,
                        &transfer.src_root,
                        &transfer.dst,
                        &transfer.dst_root,
                        ctx,
                    )?;
                    Ok(format!(
                        "Successfully copied directory '{src_str}' to '{dst_str}' ({count} file(s))"
                    ))
                } else {
                    let bytes = fs::copy(&transfer.src, &transfer.dst)
                        .with_context(|| format!("Failed to copy '{src_str}' to '{dst_str}'"))?;
                    Ok(format!(
                        "Successfully copied '{src_str}' to '{dst_str}' ({})",
                        format_size(bytes)
                    ))
                }
            }
            FsAction::Remove => {
                let target = resolve_remove_target(src_str, ctx)?;

                if target.is_dir() {
                    if fs::read_dir(&target)?.next().is_some() && !args.recursive {
                        bail!(
                            "Directory '{src_str}' is not empty. Pass `recursive: true` to delete non-empty directories."
                        );
                    }
                    let res = if args.recursive {
                        fs::remove_dir_all(&target)
                    } else {
                        fs::remove_dir(&target)
                    };
                    res.with_context(|| format!("Failed to remove directory '{src_str}'"))?;
                    Ok(format!("Successfully removed directory '{src_str}'"))
                } else {
                    fs::remove_file(&target)
                        .with_context(|| format!("Failed to remove file '{src_str}'"))?;
                    Ok(format!("Successfully removed file '{src_str}'"))
                }
            }
        }
    }
}
