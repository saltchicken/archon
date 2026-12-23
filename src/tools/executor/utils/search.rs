use super::fs::read_utf8_capped;
use anyhow::{Context, Result, bail};
use regex::RegexBuilder;
use std::{fmt::Write as _, path::PathBuf};

fn truncate_long_line(line: &str, max_chars: usize) -> String {
    match line.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}... [line truncated]", &line[..idx]),
        None => line.to_string(),
    }
}

pub struct SearchExecutionParams<'a> {
    pub pattern: &'a str,
    pub fixed_strings: bool,
    pub files_with_matches: bool,
    pub case_sensitive: Option<bool>,
    pub context_lines: Option<usize>,
    pub max_results: Option<usize>,
    pub max_matches_per_file: Option<usize>,
    pub max_file_size: u64,
    pub max_output_size: usize,
}

pub fn search_candidate_files(
    candidate_files: Vec<(PathBuf, String)>,
    params: &SearchExecutionParams<'_>,
) -> Result<String> {
    if params.pattern.is_empty() {
        bail!("'pattern' cannot be empty");
    }

    let case_sensitive = params
        .case_sensitive
        .unwrap_or_else(|| params.pattern.chars().any(char::is_uppercase));
    let effective_pattern = if params.fixed_strings {
        regex::escape(params.pattern)
    } else {
        params.pattern.to_string()
    };

    let matcher = RegexBuilder::new(&effective_pattern)
        .case_insensitive(!case_sensitive)
        .build()
        .with_context(|| format!("Invalid regex pattern: '{}'", params.pattern))?;

    let context_radius = params.context_lines.unwrap_or(0).min(10);
    let max_results = params.max_results.unwrap_or(100).clamp(1, 500);
    let single_file_scope = candidate_files.len() == 1;
    let per_file_cap = if single_file_scope {
        params
            .max_matches_per_file
            .unwrap_or(max_results)
            .clamp(1, max_results)
    } else {
        params
            .max_matches_per_file
            .unwrap_or(20)
            .clamp(1, max_results)
    };
    let max_file_size = params.max_file_size;
    let byte_budget = params.max_output_size.saturating_sub(160).max(256);

    if params.files_with_matches {
        let mut file_hits: Vec<(String, usize, usize)> = Vec::new();
        let mut total_matches = 0usize;

        for (abs_path, display_path) in candidate_files {
            let Some(content) = read_utf8_capped(&abs_path, max_file_size) else {
                continue;
            };
            let mut count = 0usize;
            let mut first_line = 0usize;
            for (idx, line) in content.lines().enumerate() {
                if matcher.is_match(line) {
                    if count == 0 {
                        first_line = idx + 1;
                    }
                    count += 1;
                }
            }
            if count > 0 {
                total_matches += count;
                file_hits.push((display_path, count, first_line));
            }
        }

        if file_hits.is_empty() {
            return Ok(format!(
                "No matches found for pattern '{}'.",
                params.pattern
            ));
        }

        file_hits.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total_matched_files = file_hits.len();
        let mut shown_files = 0usize;
        let mut out = String::new();

        for (display_path, count, first_line) in file_hits.into_iter().take(max_results) {
            let plural = if count == 1 { "match" } else { "matches" };
            let entry = format!("{display_path} ({count} {plural}, first at L{first_line})\n");
            if shown_files > 0 && out.len() + entry.len() > byte_budget {
                break;
            }
            out.push_str(&entry);
            shown_files += 1;
        }

        let suffix = if shown_files < total_matched_files {
            format!(" — showing top {shown_files} files")
        } else {
            String::new()
        };
        let _ = write!(
            out,
            "\n[Found {total_matches} match(es) across {total_matched_files} file(s){suffix}]"
        );
        return Ok(out);
    }

    let total_candidates = candidate_files.len();
    let mut out = String::new();
    let mut overall_matches = 0usize;
    let mut overall_files = 0usize;
    let mut shown_matches = 0usize;
    let mut shown_files = 0usize;
    let mut hit_limit = false;
    let mut unscanned_files = 0usize;

    for (file_idx, (abs_path, display_path)) in candidate_files.into_iter().enumerate() {
        if hit_limit {
            unscanned_files = total_candidates - file_idx;
            break;
        }

        let Some(content) = read_utf8_capped(&abs_path, max_file_size) else {
            continue;
        };

        let lines: Vec<&str> = content.lines().collect();
        let mut all_file_matches = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if matcher.is_match(line) {
                all_file_matches.push(idx);
            }
        }

        if all_file_matches.is_empty() {
            continue;
        }

        overall_files += 1;
        overall_matches += all_file_matches.len();

        let remaining_global = max_results.saturating_sub(shown_matches);
        if remaining_global == 0 {
            hit_limit = true;
            continue;
        }

        let take_in_file = all_file_matches
            .len()
            .min(per_file_cap)
            .min(remaining_global);
        let match_indices = &all_file_matches[..take_in_file];
        let omitted_in_file = all_file_matches.len() - take_in_file;

        let mut file_block = String::new();
        if !out.is_empty() {
            file_block.push('\n');
        }
        let _ = writeln!(file_block, "=== {display_path} ===");

        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &idx in match_indices {
            let start = idx.saturating_sub(context_radius);
            let end = (idx + context_radius).min(lines.len().saturating_sub(1));
            if let Some(last) = ranges.last_mut().filter(|l| start <= l.1 + 1) {
                last.1 = last.1.max(end);
            } else {
                ranges.push((start, end));
            }
        }

        let mut emitted_in_file = 0usize;
        let mut stopped_for_bytes = false;
        for (r_idx, (start, end)) in ranges.into_iter().enumerate() {
            let mut range_block = String::new();
            if context_radius > 0 && r_idx > 0 {
                let _ = writeln!(range_block, "--");
            }
            let mut range_matches = 0usize;
            for (idx, &line) in lines.iter().enumerate().take(end + 1).skip(start) {
                let is_hit = match_indices.binary_search(&idx).is_ok();
                if is_hit {
                    range_matches += 1;
                }
                let sep = if is_hit { ':' } else { '-' };
                let _ = writeln!(
                    range_block,
                    "{}{sep} {}",
                    idx + 1,
                    truncate_long_line(line, 300)
                );
            }

            if (shown_files > 0 || emitted_in_file > 0)
                && out.len() + file_block.len() + range_block.len() > byte_budget
            {
                stopped_for_bytes = true;
                hit_limit = true;
                break;
            }
            file_block.push_str(&range_block);
            emitted_in_file += range_matches;
        }

        if emitted_in_file == 0 {
            hit_limit = true;
            continue;
        }

        let total_omitted = all_file_matches.len() - emitted_in_file;
        if total_omitted > 0 && !stopped_for_bytes {
            let _ = writeln!(
                file_block,
                "    ... ({total_omitted} more match(es) in {display_path}; pass path=\"{display_path}\" to inspect all)"
            );
        } else if total_omitted > 0 && omitted_in_file > 0 {
            let _ = writeln!(
                file_block,
                "    ... ({total_omitted} more match(es) omitted)"
            );
        }

        out.push_str(&file_block);
        shown_files += 1;
        shown_matches += emitted_in_file;
        if shown_matches >= max_results {
            hit_limit = true;
        }
    }

    if overall_matches == 0 {
        return Ok(format!(
            "No matches found for pattern '{}'.",
            params.pattern
        ));
    }

    if unscanned_files > 0 {
        let _ = write!(
            out,
            "\n[Showing {shown_matches} match(es) across {shown_files} file(s) — limit reached ({unscanned_files} file(s) not scanned); refine path/include or use files_with_matches=true]"
        );
    } else {
        let suffix = if shown_matches < overall_matches || shown_files < overall_files {
            format!(" — showing {shown_matches} match(es) across {shown_files} file(s)")
        } else {
            String::new()
        };
        let _ = write!(
            out,
            "\n[Found {overall_matches} match(es) across {overall_files} file(s){suffix}]"
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn per_file_cap_prevents_noisy_file_from_starving_other_files() {
        let dir = TempDir::new().unwrap();
        let noisy = dir.path().join("a_noisy.rs");
        let quiet = dir.path().join("b_target.rs");

        let noisy_body: String = (1..=60).map(|i| format!("let hit = {i};\n")).collect();
        fs::write(&noisy, noisy_body).unwrap();
        fs::write(&quiet, "let hit = 999;\n").unwrap();

        let out = search_candidate_files(
            vec![(noisy, "a_noisy.rs".into()), (quiet, "b_target.rs".into())],
            &SearchExecutionParams {
                pattern: "let hit",
                fixed_strings: true,
                files_with_matches: false,
                case_sensitive: None,
                context_lines: Some(0),
                max_results: Some(25),
                max_matches_per_file: Some(5),
                max_file_size: 1024 * 1024,
                max_output_size: 16_384,
            },
        )
        .unwrap();

        assert!(out.contains("=== a_noisy.rs ==="), "{out}");
        assert!(
            out.contains("55 more match(es) in a_noisy.rs"),
            "should report omitted per-file count: {out}"
        );
        assert!(
            out.contains("=== b_target.rs ==="),
            "second file must not be starved: {out}"
        );
        assert!(
            out.contains("1: let hit = 999;"),
            "expected compact unpadded line number prefix: {out}"
        );
        assert!(
            out.contains(
                "[Found 61 match(es) across 2 file(s) — showing 6 match(es) across 2 file(s)]"
            ),
            "{out}"
        );
    }

    /*
    #[test]
    fn stops_scanning_remaining_files_after_hitting_limit() {
        let dir = TempDir::new().unwrap();
        let f1 = dir.path().join("a.rs");
        let f2 = dir.path().join("b.rs");
        let f3 = dir.path().join("c.rs");

        fs::write(&f1, "let hit = 1;\nlet hit = 2;\n").unwrap();
        fs::write(&f2, "let hit = 3;\n").unwrap();
        fs::write(&f3, "let hit = 4;\n").unwrap();

        let out = search_candidate_files(
            vec![
                (f1, "a.rs".into()),
                (f2, "b.rs".into()),
                (f3, "c.rs".into()),
            ],
            &SearchExecutionParams {
                pattern: "let hit",
                fixed_strings: true,
                files_with_matches: false,
                case_sensitive: None,
                context_lines: Some(0),
                max_results: Some(2),
                max_matches_per_file: Some(5),
                max_file_size: 1024 * 1024,
                max_output_size: 16_384,
            },
        )
        .unwrap();

        assert!(out.contains("1: let hit = 1;"), "{out}");
        assert!(out.contains("2: let hit = 2;"), "{out}");
        assert!(!out.contains("=== b.rs ==="), "{out}");
        assert!(
            out.contains("limit reached (2 file(s) not scanned)"),
            "should report early stop without scanning remaining files: {out}"
        );
    }
    */
}
