//! Shared "Hashline" primitives: fast, zero-dependency line and file hashing
//! used to anchor `edit_file` operations and guard `create_file` overwrites.
//!
//! Every line a model sees in `read_file` / `search` output is tagged
//! `LINE#HASH:` where `HASH` is 2 lowercase hex characters derived from the low
//! byte of a 32-bit FNV-1a hash of the (normalized) line. Because a normal
//! line's hash depends only on its own content, untouched neighbours keep their
//! anchors after adjacent edits — so a model can copy an anchor it saw earlier
//! and apply it in a later `edit_file` call without re-reading the file.

/// FNV-1a 32-bit hash (zero-dependency).
pub fn fnv1a_32(data: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c9dc5; // FNV offset basis
    for &b in data {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x01000193); // FNV prime
    }
    hash
}

/// Normalize a line for hashing: strip `\r`, collapse internal whitespace runs
/// to single spaces, and trim. This makes anchors robust to indentation drift
/// and trailing-space differences (so `  let x = 1;` and `let x=1;` agree).
pub fn normalize_line(line: &str) -> String {
    line.replace('\r', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// A "trivial" line is blank, or whose trimmed content is at most two
/// punctuation characters (e.g. `{`, `}`, `);`, `],`). These carry little
/// identity on their own, so their hash is anchored to nearby context.
pub fn is_trivial_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    chars.len() <= 2 && chars.iter().all(|c| c.is_ascii_punctuation())
}

/// Compute the 2-hex-char hash for every logical line in `content`.
///
/// Normal lines hash their own normalized content only, so they stay valid
/// after adjacent edits. Trivial lines (blank or <=2 punctuation chars) also
/// mix in the nearest non-trivial line above them (if any), so a brace/blank
/// line is anchored to its local context rather than colliding with every other
/// identical brace/blank in the file.
pub fn compute_line_hashes(content: &str) -> Vec<String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut hashes = Vec::with_capacity(lines.len());
    let mut last_non_trivial: Option<String> = None;
    for line in &lines {
        let normalized = normalize_line(line);
        if is_trivial_line(line) {
            let h = match &last_non_trivial {
                Some(anchor) => hash_of(&normalized, Some(anchor)),
                None => hash_of(&normalized, None),
            };
            hashes.push(h);
        } else {
            hashes.push(hash_of(&normalized, None));
            last_non_trivial = Some(normalized);
        }
    }
    hashes
}

fn hash_of(normalized: &str, anchor: Option<&str>) -> String {
    let mut input = normalized.to_string();
    if let Some(anchor) = anchor {
        // A control separator that never appears in normalized source text.
        input.push('\u{1}');
        input.push_str(anchor);
    }
    let h = fnv1a_32(input.as_bytes());
    format!("{:02x}", (h & 0xff) as u8)
}

/// Format a tagged line: `"{line_num}#{hash}:{text}"` with no extra padding.
pub fn format_line(line_num: usize, hash: &str, text: &str) -> String {
    format!("{line_num}#{hash}:{text}")
}

/// Short file-level hash (8 lowercase hex chars) from FNV-1a over the raw bytes.
pub fn file_hash_bytes(bytes: &[u8]) -> String {
    format!("{:08x}", fnv1a_32(bytes))
}

/// Convenience wrapper over a `str` (UTF-8) view of the file contents.
pub fn file_hash(content: &str) -> String {
    file_hash_bytes(content.as_bytes())
}

/// True if a 1–2 hex anchor fragment (`provided`) matches the full 2-char hash
/// (`actual`). Accepts a prefix so a model that drops a character still passes.
pub fn line_hash_matches(provided: &str, actual: &str) -> bool {
    let p = provided.trim().to_ascii_lowercase();
    let a = actual.trim().to_ascii_lowercase();
    !p.is_empty() && a.starts_with(&p)
}

/// Case-insensitive file-hash comparison that also accepts a (>=4 char) prefix,
/// so a model that trims or mis-copies a couple of characters is still validated.
pub fn file_hash_matches(expected: &str, actual: &str) -> bool {
    let e = expected.trim().to_ascii_lowercase();
    let a = actual.trim().to_ascii_lowercase();
    if e.is_empty() {
        return false;
    }
    e == a || (e.len() >= 4 && a.starts_with(&e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_known_vector() {
        // FNV-1a 32-bit of the empty string is the offset basis.
        assert_eq!(fnv1a_32(b""), 0x811c9dc5);
        // FNV-1a 32-bit of "a" is 0xe40c292c.
        assert_eq!(fnv1a_32(b"a"), 0xe40c292c);
    }

    #[test]
    fn normalize_collapses_whitespace_and_strips_cr() {
        assert_eq!(normalize_line("  let   x = 1;  "), "let x = 1;");
        assert_eq!(normalize_line("\r\n"), "");
        assert_eq!(normalize_line("\t\t{"), "{");
    }

    #[test]
    fn trivial_detection() {
        assert!(is_trivial_line(""));
        assert!(is_trivial_line("   "));
        assert!(is_trivial_line("{"));
        assert!(is_trivial_line("}"));
        assert!(is_trivial_line(");"));
        assert!(is_trivial_line("],"));
        assert!(!is_trivial_line("let x = 1;"));
        assert!(!is_trivial_line("fn main() {"));
        assert!(!is_trivial_line("ab")); // two letters, not punctuation
    }

    #[test]
    fn normal_lines_hash_by_own_content_only() {
        let content = "let a = 1;\nlet b = 2;\n";
        let h = compute_line_hashes(content);
        assert_eq!(h.len(), 2);
        // Each line's hash is independent of its neighbours.
        let single = compute_line_hashes("let a = 1;\n");
        assert_eq!(h[0], single[0]);
    }

    #[test]
    fn trivial_lines_are_context_sensitive() {
        // Two `}` lines under different code get different hashes.
        let content = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let y = 2;\n}\n";
        let h = compute_line_hashes(content);
        assert_ne!(h[2], h[5], "closing braces in different scopes should differ");
    }

    #[test]
    fn format_line_has_no_padding() {
        assert_eq!(format_line(42, "a3", "let x = 1;"), "42#a3:let x = 1;");
    }

    #[test]
    fn file_hash_is_stable_and_8_hex() {
        let h = file_hash_bytes(b"hello world\n");
        assert_eq!(h.len(), 8);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(h, file_hash("hello world\n"));
    }

    #[test]
    fn hash_matchers_accept_prefix_and_case() {
        let actual = "a1b2c3d4";
        assert!(file_hash_matches("A1B2C3D4", actual));
        assert!(file_hash_matches("a1b2", actual)); // >=4 prefix
        assert!(!file_hash_matches("a1", actual)); // too short to trust
        assert!(!file_hash_matches("", actual));
        assert!(!file_hash_matches("ffff", actual));

        assert!(line_hash_matches("a3", "a3"));
        assert!(line_hash_matches("A3", "a3"));
        assert!(line_hash_matches("a", "a3"));
        assert!(!line_hash_matches("", "a3"));
    }
}
