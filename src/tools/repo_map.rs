use super::{
    BlockingTool, ToolContext, ToolMeta,
    executor::utils::{
        fs::read_utf8_capped,
        path::{build_globset, has_git_dir_component, resolve_existing_under},
    },
};
use crate::config::{expand_tilde, format_tilde_path};
use crate::session::truncate_str;
use anyhow::{Result, bail};
use ignore::WalkBuilder;
use pathdiff::diff_paths;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
    time::SystemTime,
};
use tree_sitter::{Language, Node, Parser, Tree};

const PAGERANK_ITERATIONS: usize = 25;
const PAGERANK_DAMPING: f64 = 0.85;
const MAX_PARSE_CACHE_ENTRIES: usize = 4096;

/// Bounded probe walk size for the codebase-density guard.
const CODEBASE_PROBE_MAX_ENTRIES: usize = 500;
/// Minimum supported-language files required in the probe when a directory
/// has many non-source files and no `.git` or project marker.
const CODEBASE_MIN_SOURCE_FILES: usize = 3;
/// Maximum `total_files / source_files` ratio (4 => at least 25% source files)
/// that allows a small unmarked directory with 1–2 source files (e.g. a scratch
/// scripts folder) while still refusing diluted non-code dirs like `~/Downloads`.
const CODEBASE_SMALL_DIR_MAX_RATIO: usize = 4;
/// Project marker files that identify a scan root (or ancestor up to `base_root`)
/// as a codebase. `.git` (dir or worktree file) is also checked separately.
const PROJECT_MARKERS: &[&str] = &[
    "Cargo.toml",
    "package.json",
    "tsconfig.json",
    "pyproject.toml",
    "requirements.txt",
    "go.mod",
    "CMakeLists.txt",
    "meson.build",
    "Makefile",
    "Justfile",
    "justfile",
    "setup.py",
    "build.gradle",
    "pom.xml",
    "Gemfile",
    "composer.json",
    "deno.json",
    "flake.nix",
    "build.zig",
    "mix.exs",
];

pub struct Tool;

#[derive(Default, Clone, Copy, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RepoMapAction {
    /// Generate a PageRank-ranked AST repository map of file skeletons and symbol signatures (default).
    #[default]
    Map,
    /// Generate a lightweight `.gitignore`-guided directory tree without reading file contents.
    Tree,
    /// Extract the full source implementation (including leading comments/attributes and 1-based line numbers) of a named function, method, struct, enum, trait, impl, class, interface, or type.
    Definition,
    /// Find all AST identifier references/usages of `symbol` across the workspace, grouped by file and enclosing AST scope (e.g., which function or method calls it).
    References,
}

#[derive(Deserialize, JsonSchema)]
pub struct RepoMapArgs {
    /// The operation to perform: `map` (default), `tree`, `definition`, or `references`.
    #[serde(default)]
    action: RepoMapAction,
    /// Target symbol name when `action` is `definition` or `references`. Supports bare names (e.g. `sanitize_schema_for_gemini`, `CoreEngine`) or qualified names (e.g. `CoreEngine::handle_command`, `Provider.stream_turn`). If passed when `action` is `map`, automatically boosts PageRank personalization for that symbol.
    #[serde(default)]
    symbol: String,
    /// Optional focus symbols or query terms when `action` is `map` (e.g. `["CoreEngine", "Provider"]`). Boosts PageRank personalization toward files defining or referencing these symbols.
    #[serde(default)]
    focus_symbols: Vec<String>,
    /// Optional crate name (e.g. `"ratatui"`, `"ratatui-textarea"`, `"tree_sitter"`) to inspect an installed Rust crate's source inside `~/.cargo/registry/src` instead of the workspace. Automatically resolves the version matching `Cargo.lock` (or the latest installed version in the registry cache).
    #[serde(default)]
    crate_name: String,
    /// Optional cached GitHub repo (`"owner/repo"`) previously fetched with `github_repo` (`action: "fetch"`) to inspect its AST map, symbol definitions, or references. Takes precedence over `crate_name` if both are set.
    #[serde(default)]
    github_repo: String,
    /// Optional relative directory or file path within the workspace (or within the crate/repo root when `crate_name` or `github_repo` is set) to scope the operation. Also accepts a direct path inside `~/.cargo/registry/src`.
    #[serde(default)]
    target_path: String,
    /// Optional glob patterns to filter included files (e.g. `["src/**/*.rs", "**/*.ts"]`).
    #[serde(default)]
    include: Vec<String>,
    /// Optional glob patterns to exclude.
    #[serde(default)]
    exclude: Vec<String>,
    /// When `action` is `map`, whether to include leading doc comments above AST symbol signatures (default: true).
    #[serde(default = "default_true")]
    include_docs: bool,
    /// When `action` is `map`, approximate token budget for the rendered repository map (default: 8000, min: 500, max: 64000).
    #[serde(default)]
    max_tokens: Option<usize>,
    /// When `action` is `definition` or `references`, maximum number of matches to return (default: 20 for `definition`, 100 for `references`).
    #[serde(default)]
    max_results: Option<usize>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SupportedLang {
    Rust,
    TypeScript,
    Tsx,
    Python,
    Go,
    Lua,
}

impl SupportedLang {
    fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "js" | "mjs" | "cjs" => Some(Self::TypeScript),
            "tsx" | "jsx" => Some(Self::Tsx),
            "py" => Some(Self::Python),
            "go" => Some(Self::Go),
            "lua" => Some(Self::Lua),
            _ => None,
        }
    }

    fn ts_language(self) -> Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::Go => tree_sitter_go::LANGUAGE.into(),
            Self::Lua => tree_sitter_lua::LANGUAGE.into(),
        }
    }

    fn code_fence_tag(self) -> &'static str {
        match self {
            Self::Rust => "rs",
            Self::TypeScript => "ts",
            Self::Tsx => "tsx",
            Self::Python => "py",
            Self::Go => "go",
            Self::Lua => "lua",
        }
    }
}

#[derive(Clone)]
struct SymbolDef {
    name: String,
    kind: &'static str,
    signature: String,
    doc: Option<String>,
    start_line: usize,
    end_line: usize,
    depth: usize,
    cross_file_refs: usize,
    score: f64,
}

struct ParsedFile {
    display_path: String,
    lang: SupportedLang,
    total_lines: usize,
    defs: Vec<SymbolDef>,
    ident_counts: Arc<HashMap<String, usize>>,
    pagerank: f64,
}

#[derive(Clone)]
struct CachedParseEntry {
    modified: SystemTime,
    len: u64,
    total_lines: usize,
    defs: Vec<SymbolDef>,
    ident_counts: Arc<HashMap<String, usize>>,
}

static PARSE_CACHE: LazyLock<Mutex<HashMap<PathBuf, CachedParseEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

struct SymbolMatch {
    display_path: String,
    lang: SupportedLang,
    kind: &'static str,
    qualified_name: String,
    start_line: usize,
    end_line: usize,
    snippet: String,
}

struct ReferenceHit {
    line: usize,
    col: usize,
    enclosing_scope: String,
    line_text: String,
}

fn is_noise_identifier(name: &str) -> bool {
    name.len() < 2
        || matches!(
            name,
            "self"
                | "Self"
                | "super"
                | "crate"
                | "new"
                | "default"
                | "from"
                | "into"
                | "clone"
                | "iter"
                | "next"
                | "len"
                | "is_empty"
                | "push"
                | "get"
                | "set"
                | "fmt"
                | "Result"
                | "Option"
                | "Some"
                | "None"
                | "Ok"
                | "Err"
                | "String"
                | "Vec"
                | "Box"
                | "Arc"
                | "Path"
                | "PathBuf"
                | "Value"
                | "Error"
                | "Context"
                | "true"
                | "false"
                | "main"
                | "init"
                | "test"
        )
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_leading_docs(node: Node<'_>, source: &str) -> Option<String> {
    let mut docs = Vec::new();
    let mut cur = node.prev_sibling();
    let mut expected_end_row = node.start_position().row;

    while let Some(sib) = cur {
        let kind = sib.kind();
        if expected_end_row.saturating_sub(sib.end_position().row) > 1 {
            break;
        }
        if matches!(
            kind,
            "attribute_item" | "inner_attribute_item" | "decorator"
        ) {
            expected_end_row = sib.start_position().row;
            cur = sib.prev_sibling();
            continue;
        }
        if !kind.contains("comment") {
            break;
        }

        for line in source[sib.byte_range()].lines().rev().map(str::trim) {
            let cleaned = [
                "///", "//!", "//", "---", "--[[", "--", "#", "/**", "/*", "*",
            ]
            .iter()
            .find_map(|p| line.strip_prefix(p))
            .map(|s| s.trim_end_matches("*/").trim_end_matches("]]").trim())
            .filter(|c| !c.is_empty() && !c.starts_with('@'));
            if let Some(c) = cleaned {
                docs.push(c.to_string());
            }
        }
        expected_end_row = sib.start_position().row;
        cur = sib.prev_sibling();
    }

    docs.last().map(|s| truncate_str(s, 140))
}

fn extract_python_docstring(node: Node<'_>, source: &str) -> Option<String> {
    let body = node.child_by_field_name("body")?;
    let mut cursor = body.walk();
    for child in body.named_children(&mut cursor) {
        if child.kind() == "expression_statement"
            && let Some(first) = child.named_child(0).filter(|n| n.kind() == "string")
        {
            let line = source[first.byte_range()]
                .trim_matches(['"', '\''])
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())?;
            return Some(line.chars().take(140).collect());
        }
        if !child.kind().contains("comment") {
            break;
        }
    }
    None
}

fn find_lua_assigned_function(node: Node<'_>) -> Option<Node<'_>> {
    let assign = if node.kind() == "assignment_statement" {
        node
    } else {
        let mut cursor = node.walk();
        node.named_children(&mut cursor)
            .find(|c| c.kind() == "assignment_statement")?
    };
    let mut cursor = assign.walk();
    let expr_list = assign
        .named_children(&mut cursor)
        .find(|c| c.kind() == "expression_list")?;
    let mut expr_cursor = expr_list.walk();
    expr_list
        .named_children(&mut expr_cursor)
        .find(|c| c.kind() == "function_definition")
}

fn find_body_start_byte(node: Node<'_>, lang: SupportedLang) -> Option<usize> {
    if lang == SupportedLang::Lua {
        if let Some(params) = node
            .child_by_field_name("parameters")
            .or_else(|| find_lua_assigned_function(node)?.child_by_field_name("parameters"))
        {
            return Some(params.end_byte());
        }
        let assign = if node.kind() == "assignment_statement" {
            Some(node)
        } else {
            let mut cursor = node.walk();
            node.named_children(&mut cursor)
                .find(|c| c.kind() == "assignment_statement")
        };
        if let Some(assign) = assign {
            let mut cursor = assign.walk();
            if let Some(expr_list) = assign
                .named_children(&mut cursor)
                .find(|c| c.kind() == "expression_list")
            {
                let mut expr_cursor = expr_list.walk();
                if let Some(table) = expr_list
                    .named_children(&mut expr_cursor)
                    .find(|c| c.kind() == "table_constructor")
                    && table.end_position().row > table.start_position().row
                {
                    return Some(table.start_byte());
                }
            }
        }
    }

    let is_short_rust_adt = lang == SupportedLang::Rust
        && matches!(node.kind(), "struct_item" | "enum_item")
        && node
            .end_position()
            .row
            .saturating_sub(node.start_position().row)
            <= 10;

    if let Some(body) = node.child_by_field_name("body") {
        return (!is_short_rust_adt).then(|| body.start_byte());
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if matches!(
            child.kind(),
            "block"
                | "statement_block"
                | "class_body"
                | "interface_body"
                | "declaration_list"
                | "field_declaration_list"
                | "enum_variant_list"
        ) {
            if is_short_rust_adt
                && matches!(child.kind(), "field_declaration_list" | "enum_variant_list")
            {
                return None;
            }
            return Some(child.start_byte());
        }
    }
    None
}

fn format_node_signature(node: Node<'_>, source: &str, lang: SupportedLang) -> String {
    let start = node.start_byte();
    let end = find_body_start_byte(node, lang).unwrap_or_else(|| node.end_byte());
    let slice = &source[start..end.max(start).min(source.len())];

    if lang == SupportedLang::Rust
        && matches!(node.kind(), "struct_item" | "enum_item")
        && end == node.end_byte()
    {
        let joined = collapse_whitespace(
            &slice
                .lines()
                .map(str::trim)
                .filter(|l| !l.starts_with("//") && !l.starts_with('#'))
                .collect::<Vec<_>>()
                .join(" "),
        );
        if joined.len() <= 140 {
            return joined;
        }
    }

    truncate_str(
        &collapse_whitespace(slice.trim().trim_end_matches(['{', ':', ';'])),
        160,
    )
}

fn extract_node_name(node: Node<'_>, source: &str, lang: SupportedLang) -> Option<String> {
    if let Some(n) = node.child_by_field_name("name") {
        let name = source[n.byte_range()].trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }

    if lang == SupportedLang::Rust
        && node.kind() == "impl_item"
        && let Some(ty) = node.child_by_field_name("type")
    {
        let ty_name = collapse_whitespace(&source[ty.byte_range()]);
        return Some(match node.child_by_field_name("trait") {
            Some(tr) => format!(
                "{} for {ty_name}",
                collapse_whitespace(&source[tr.byte_range()])
            ),
            None => ty_name,
        });
    }

    let mut cursor = node.walk();
    if lang == SupportedLang::Go
        && matches!(
            node.kind(),
            "type_declaration" | "const_declaration" | "var_declaration"
        )
    {
        return node
            .named_children(&mut cursor)
            .find(|c| c.kind().ends_with("_spec"))
            .and_then(|c| c.child_by_field_name("name"))
            .map(|n| source[n.byte_range()].trim().to_string());
    }

    if matches!(lang, SupportedLang::TypeScript | SupportedLang::Tsx)
        && node.kind() == "lexical_declaration"
    {
        return node
            .named_children(&mut cursor)
            .find(|c| c.kind() == "variable_declarator")
            .and_then(|c| c.child_by_field_name("name"))
            .map(|n| source[n.byte_range()].trim().to_string());
    }

    if lang == SupportedLang::Lua
        && matches!(node.kind(), "variable_declaration" | "assignment_statement")
    {
        let var_list = if node.kind() == "assignment_statement" {
            node.named_children(&mut cursor)
                .find(|c| c.kind() == "variable_list")
        } else {
            node.named_children(&mut cursor).find_map(|c| {
                if c.kind() == "variable_list" {
                    Some(c)
                } else if c.kind() == "assignment_statement" {
                    let mut ac = c.walk();
                    c.named_children(&mut ac)
                        .find(|sub| sub.kind() == "variable_list")
                } else {
                    None
                }
            })
        };
        return var_list
            .and_then(|vl| vl.child_by_field_name("name").or_else(|| vl.named_child(0)))
            .map(|n| collapse_whitespace(source[n.byte_range()].trim()))
            .filter(|s| !s.is_empty());
    }

    None
}

fn classify_symbol_node(node: Node<'_>, lang: SupportedLang) -> Option<(&'static str, bool)> {
    let k = node.kind();
    match lang {
        SupportedLang::Rust => match k {
            "struct_item" => Some(("struct", false)),
            "enum_item" => Some(("enum", false)),
            "trait_item" => Some(("trait", true)),
            "impl_item" => Some(("impl", true)),
            "function_item" | "function_signature_item" => Some(("fn", false)),
            "mod_item" => Some(("mod", true)),
            "type_item" => Some(("type", false)),
            "const_item" | "static_item" => Some(("const", false)),
            "macro_definition" => Some(("macro", false)),
            _ => None,
        },
        SupportedLang::TypeScript | SupportedLang::Tsx => match k {
            "function_declaration" | "generator_function_declaration" => Some(("fn", false)),
            "method_definition" | "method_signature" => Some(("method", false)),
            "class_declaration" | "abstract_class_declaration" => Some(("class", true)),
            "interface_declaration" => Some(("interface", true)),
            "type_alias_declaration" => Some(("type", false)),
            "enum_declaration" => Some(("enum", false)),
            "lexical_declaration"
                if node
                    .parent()
                    .is_some_and(|p| matches!(p.kind(), "program" | "export_statement")) =>
            {
                Some(("const", false))
            }
            _ => None,
        },
        SupportedLang::Python => match k {
            "class_definition" => Some(("class", true)),
            "function_definition" => {
                let is_method = node
                    .parent()
                    .and_then(|p| p.parent())
                    .is_some_and(|gp| gp.kind() == "class_definition");
                Some((if is_method { "method" } else { "def" }, false))
            }
            _ => None,
        },
        SupportedLang::Go => match k {
            "function_declaration" => Some(("func", false)),
            "method_declaration" => Some(("method", false)),
            "type_declaration" => Some(("type", false)),
            "const_declaration" => Some(("const", false)),
            _ => None,
        },
        SupportedLang::Lua => match k {
            "function_declaration" => {
                let is_method = node
                    .child_by_field_name("name")
                    .is_some_and(|n| n.kind() == "method_index_expression");
                Some((if is_method { "method" } else { "fn" }, false))
            }
            "variable_declaration" if node.parent().is_some_and(|p| p.kind() == "chunk") => {
                if find_lua_assigned_function(node).is_some() {
                    Some(("fn", false))
                } else {
                    Some(("local", false))
                }
            }
            "assignment_statement"
                if node.parent().is_some_and(|p| p.kind() == "chunk")
                    && find_lua_assigned_function(node).is_some() =>
            {
                Some(("fn", false))
            }
            _ => None,
        },
    }
}

fn walk_symbol_tree<F>(
    node: Node<'_>,
    source: &str,
    lang: SupportedLang,
    parent_scope: Option<&str>,
    depth: usize,
    visitor: &mut F,
) where
    F: FnMut(Node<'_>, &'static str, &str, Option<&str>, usize) -> bool,
{
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        let kind = child.kind();
        if matches!(kind, "export_statement" | "decorated_definition") {
            walk_symbol_tree(child, source, lang, parent_scope, depth, visitor);
            continue;
        }

        if let Some((sym_kind, recurse_into_body)) = classify_symbol_node(child, lang) {
            if let Some(name) = extract_node_name(child, source, lang) {
                if !visitor(child, sym_kind, &name, parent_scope, depth) {
                    return;
                }
                if recurse_into_body && depth < 2 {
                    let body = child.child_by_field_name("body").unwrap_or(child);
                    walk_symbol_tree(body, source, lang, Some(&name), depth + 1, visitor);
                }
            }
        } else if matches!(
            kind,
            "declaration_list" | "class_body" | "interface_body" | "block"
        ) {
            walk_symbol_tree(child, source, lang, parent_scope, depth, visitor);
        }
    }
}

fn collect_ast_symbols(
    node: Node<'_>,
    source: &str,
    lang: SupportedLang,
    defs: &mut Vec<SymbolDef>,
) {
    walk_symbol_tree(
        node,
        source,
        lang,
        None,
        0,
        &mut |child, sym_kind, name, _, depth| {
            let doc = extract_leading_docs(child, source).or_else(|| {
                (lang == SupportedLang::Python)
                    .then(|| extract_python_docstring(child, source))
                    .flatten()
            });
            defs.push(SymbolDef {
                name: name.to_string(),
                kind: sym_kind,
                signature: format_node_signature(child, source, lang),
                doc,
                start_line: child.start_position().row + 1,
                end_line: child.end_position().row + 1,
                depth,
                cross_file_refs: 0,
                score: 0.0,
            });
            true
        },
    );
}

fn is_identifier_node(node: Node<'_>) -> bool {
    matches!(
        node.kind(),
        "identifier"
            | "type_identifier"
            | "field_identifier"
            | "property_identifier"
            | "shorthand_property_identifier"
    )
}

fn collect_identifiers(node: Node<'_>, source: &str, counts: &mut HashMap<String, usize>) {
    if is_identifier_node(node) {
        let ident = source[node.byte_range()].trim();
        if !is_noise_identifier(ident) {
            *counts.entry(ident.to_string()).or_insert(0) += 1;
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_identifiers(child, source, counts);
    }
}

fn parse_ast_file(
    parser: &mut Parser,
    abs_path: &Path,
    lang: SupportedLang,
    max_file_size: u64,
    required_substring: Option<&str>,
) -> Option<(String, Tree)> {
    let source = read_utf8_capped(abs_path, max_file_size)?;
    if let Some(needle) = required_substring
        && !source.contains(needle)
    {
        return None;
    }
    parser.set_language(&lang.ts_language()).ok()?;
    let tree = parser.parse(&source, None)?;
    Some((source, tree))
}

fn parse_source_file(
    parser: &mut Parser,
    abs_path: &Path,
    display_path: String,
    lang: SupportedLang,
    max_file_size: u64,
) -> Option<ParsedFile> {
    let meta = fs::metadata(abs_path).ok()?;
    let len = meta.len();
    if len == 0 || len > max_file_size {
        return None;
    }
    let modified = meta.modified().ok();

    if let Some(mtime) = modified
        && let Ok(cache) = PARSE_CACHE.lock()
        && let Some(cached) = cache.get(abs_path)
        && cached.modified == mtime
        && cached.len == len
    {
        return Some(ParsedFile {
            display_path,
            lang,
            total_lines: cached.total_lines,
            defs: cached.defs.clone(),
            ident_counts: Arc::clone(&cached.ident_counts),
            pagerank: 0.0,
        });
    }

    let (source, tree) = parse_ast_file(parser, abs_path, lang, max_file_size, None)?;
    let root = tree.root_node();

    let mut defs = Vec::new();
    collect_ast_symbols(root, &source, lang, &mut defs);

    let mut ident_counts = HashMap::new();
    collect_identifiers(root, &source, &mut ident_counts);
    let ident_counts = Arc::new(ident_counts);
    let total_lines = source.lines().count().max(1);

    if let Some(mtime) = modified
        && let Ok(mut cache) = PARSE_CACHE.lock()
    {
        if cache.len() >= MAX_PARSE_CACHE_ENTRIES && !cache.contains_key(abs_path) {
            cache.clear();
        }
        cache.insert(
            abs_path.to_path_buf(),
            CachedParseEntry {
                modified: mtime,
                len,
                total_lines,
                defs: defs.clone(),
                ident_counts: Arc::clone(&ident_counts),
            },
        );
    }

    Some(ParsedFile {
        display_path,
        lang,
        total_lines,
        defs,
        ident_counts,
        pagerank: 0.0,
    })
}

fn clean_def_symbol_key(raw_name: &str) -> &str {
    let base = raw_name
        .rsplit_once(" for ")
        .map_or(raw_name, |(_, rhs)| rhs);
    let base = base.split('<').next().unwrap_or(base).trim();
    base.rsplit_once(['.', ':'])
        .map_or(base, |(_, rhs)| rhs.trim())
}

fn compute_pagerank_and_scores(files: &mut [ParsedFile], focus_terms: &[String]) {
    let n = files.len();
    if n == 0 {
        return;
    }

    let mut symbol_definers: HashMap<String, Vec<usize>> = HashMap::new();
    for (file_idx, file) in files.iter().enumerate() {
        let mut seen = HashSet::new();
        for def in &file.defs {
            let key = clean_def_symbol_key(&def.name);
            if !is_noise_identifier(key) && seen.insert(key.to_string()) {
                symbol_definers
                    .entry(key.to_string())
                    .or_default()
                    .push(file_idx);
            }
        }
    }

    let mut adj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    let mut cross_file_symbol_hits: HashMap<(usize, String), usize> = HashMap::new();

    for src_idx in 0..n {
        for (ident, &count) in files[src_idx].ident_counts.iter() {
            let Some(definers) = symbol_definers.get(ident) else {
                continue;
            };
            let edge_delta = (count as f64).ln_1p() / (definers.len() as f64).sqrt();
            for &dst_idx in definers.iter().filter(|&&d| d != src_idx) {
                *adj[src_idx].entry(dst_idx).or_insert(0.0) += edge_delta;
                *cross_file_symbol_hits
                    .entry((dst_idx, ident.clone()))
                    .or_insert(0) += count;
            }
        }
    }

    let mut personalization = vec![1.0f64; n];
    let lower_focus: Vec<String> = focus_terms.iter().map(|s| s.to_ascii_lowercase()).collect();

    for (i, file) in files.iter().enumerate() {
        let p = file.display_path.as_str();
        if [
            "main.rs",
            "lib.rs",
            "mod.rs",
            "index.ts",
            "__init__.py",
            "init.lua",
        ]
        .iter()
        .any(|s| p.ends_with(s))
        {
            personalization[i] += 0.5;
        }
        if !lower_focus.is_empty() {
            let path_lower = p.to_ascii_lowercase();
            if lower_focus.iter().any(|q| path_lower.contains(q)) {
                personalization[i] += 5.0;
            }
            for def in &file.defs {
                let name_lower = def.name.to_ascii_lowercase();
                if lower_focus.iter().any(|q| name_lower.contains(q)) {
                    personalization[i] += 8.0;
                }
            }
        }
    }

    let pers_sum: f64 = personalization.iter().sum::<f64>().max(1e-9);
    for v in &mut personalization {
        *v /= pers_sum;
    }

    let mut ranks = personalization.clone();
    for _ in 0..PAGERANK_ITERATIONS {
        let mut next_ranks = vec![0.0f64; n];
        let mut dangling_mass = 0.0f64;

        for src in 0..n {
            let out_sum: f64 = adj[src].values().sum();
            if out_sum <= 1e-12 {
                dangling_mass += ranks[src];
            } else {
                for (&dst, &w) in &adj[src] {
                    next_ranks[dst] += PAGERANK_DAMPING * ranks[src] * (w / out_sum);
                }
            }
        }

        for i in 0..n {
            next_ranks[i] += PAGERANK_DAMPING * dangling_mass * personalization[i]
                + (1.0 - PAGERANK_DAMPING) * personalization[i];
        }
        ranks = next_ranks;
    }

    for (i, file) in files.iter_mut().enumerate() {
        file.pagerank = ranks[i];
        for def in &mut file.defs {
            let key = clean_def_symbol_key(&def.name);
            let refs = cross_file_symbol_hits
                .get(&(i, key.to_string()))
                .copied()
                .unwrap_or(0);
            def.cross_file_refs = refs;

            let kind_boost = match def.kind {
                "trait" | "interface" | "struct" | "enum" | "class" => 1.4,
                "impl" | "mod" => 1.2,
                _ => 1.0,
            };
            let focus_boost = if lower_focus
                .iter()
                .any(|q| def.name.to_ascii_lowercase().contains(q))
            {
                4.0
            } else {
                1.0
            };

            def.score = file.pagerank
                * (1.0 + (refs as f64).ln_1p())
                * kind_boost
                * focus_boost
                * if def.depth == 0 { 1.15 } else { 0.9 };
        }
    }
}

fn parse_symbol_query(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim();
    if let Some((parent, leaf)) = trimmed
        .rsplit_once("::")
        .or_else(|| trimmed.rsplit_once('.'))
        .or_else(|| trimmed.rsplit_once(':'))
    {
        let p = parent
            .rsplit_once("::")
            .or_else(|| parent.rsplit_once('.'))
            .or_else(|| parent.rsplit_once(':'))
            .map_or(parent, |(_, rhs)| rhs)
            .trim();
        (
            (!p.is_empty()).then(|| p.to_string()),
            leaf.trim().to_string(),
        )
    } else {
        (None, trimmed.to_string())
    }
}

fn expand_start_row_for_docs_and_attrs(node: Node<'_>) -> usize {
    let mut start_row = node.start_position().row;
    let mut cur = node.prev_sibling();

    while let Some(sib) = cur {
        let kind = sib.kind();
        if start_row.saturating_sub(sib.end_position().row) > 1 {
            break;
        }
        if kind.contains("comment")
            || matches!(
                kind,
                "attribute_item" | "inner_attribute_item" | "decorator"
            )
        {
            start_row = sib.start_position().row;
            cur = sib.prev_sibling();
        } else {
            break;
        }
    }
    start_row
}

fn format_numbered_slice(lines: &[&str], start_row: usize, end_row: usize) -> String {
    let mut out = String::new();
    let clamped_end = end_row.min(lines.len().saturating_sub(1));
    for (idx, &line) in lines
        .iter()
        .enumerate()
        .take(clamped_end + 1)
        .skip(start_row)
    {
        let _ = writeln!(out, "{:>4}: {}", idx + 1, line);
    }
    out
}

fn matches_symbol_name(
    def_name: &str,
    parent_scope: Option<&str>,
    target_parent: Option<&str>,
    target_leaf: &str,
) -> bool {
    let clean_name = clean_def_symbol_key(def_name);
    if clean_name != target_leaf && def_name != target_leaf {
        return false;
    }
    target_parent.is_none_or(|req_parent| {
        parent_scope.is_some_and(|actual| {
            clean_def_symbol_key(actual).eq_ignore_ascii_case(req_parent)
                || actual.eq_ignore_ascii_case(req_parent)
        }) || def_name
            .rsplit_once(['.', ':'])
            .is_some_and(|(prefix, _)| prefix.trim().eq_ignore_ascii_case(req_parent))
    })
}

fn find_enclosing_scope(mut node: Node<'_>, source: &str, lang: SupportedLang) -> String {
    let mut scopes = Vec::new();
    while let Some(parent) = node.parent() {
        if let Some((kind, _)) = classify_symbol_node(parent, lang)
            && let Some(name) = extract_node_name(parent, source, lang)
        {
            scopes.push(format!("{kind} {name}"));
            if scopes.len() >= 2 {
                break;
            }
        }
        node = parent;
    }

    if scopes.is_empty() {
        "(top-level)".into()
    } else {
        scopes.reverse();
        scopes.join(" -> ")
    }
}

fn walk_references(
    node: Node<'_>,
    source: &str,
    lines: &[&str],
    lang: SupportedLang,
    target_leaf: &str,
    hits: &mut Vec<ReferenceHit>,
    max_results: usize,
) {
    if hits.len() >= max_results {
        return;
    }

    if is_identifier_node(node) {
        let ident = source[node.byte_range()].trim();
        if ident == target_leaf {
            let row = node.start_position().row;
            let col = node.start_position().column + 1;
            let line_no = row + 1;

            if hits.last().is_none_or(|last| last.line != line_no) {
                let raw_line = lines.get(row).copied().unwrap_or("").trim();
                let line_text = truncate_str(raw_line, 240);
                hits.push(ReferenceHit {
                    line: line_no,
                    col,
                    enclosing_scope: find_enclosing_scope(node, source, lang),
                    line_text,
                });
            }
        }
    }

    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if hits.len() >= max_results {
            break;
        }
        walk_references(child, source, lines, lang, target_leaf, hits, max_results);
    }
}

fn cargo_registry_src_dir() -> Result<PathBuf> {
    let base = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".cargo")))
        .ok_or_else(|| anyhow::anyhow!("Cannot determine ~/.cargo directory"))?;
    let src = base.join("registry").join("src");
    if !src.is_dir() {
        bail!(
            "Cargo registry source directory not found at '{}'",
            src.display()
        );
    }
    Ok(dunce::canonicalize(&src).unwrap_or(src))
}

fn normalize_crate_ident(name: &str) -> String {
    name.trim().replace('-', "_").to_ascii_lowercase()
}

fn parse_version_sort_key(ver: &str) -> (Vec<u64>, bool, String) {
    let (core, pre) = ver.split_once('-').unwrap_or((ver, ""));
    let nums = core
        .split('.')
        .map(|s| s.parse::<u64>().unwrap_or(0))
        .collect();
    (nums, pre.is_empty(), ver.to_string())
}

fn split_crate_dir_version<'a>(dir_name: &'a str, crate_norm: &str) -> Option<&'a str> {
    for (idx, _) in dir_name.rmatch_indices('-') {
        let (pkg, rest) = dir_name.split_at(idx);
        let ver = &rest[1..];
        if ver.as_bytes().first().is_some_and(u8::is_ascii_digit)
            && normalize_crate_ident(pkg) == crate_norm
        {
            return Some(ver);
        }
    }
    None
}

fn find_locked_crate_versions(workspace_root: &Path, crate_norm: &str) -> Vec<String> {
    let lock_path = workspace_root
        .ancestors()
        .map(|a| a.join("Cargo.lock"))
        .find(|p| p.is_file());
    let Some(lock_path) = lock_path else {
        return Vec::new();
    };
    let Ok(raw) = fs::read_to_string(lock_path) else {
        return Vec::new();
    };
    let Ok(parsed) = toml::from_str::<toml::Value>(&raw) else {
        return Vec::new();
    };

    let mut versions = Vec::new();
    if let Some(pkgs) = parsed.get("package").and_then(toml::Value::as_array) {
        for pkg in pkgs {
            let Some(name) = pkg.get("name").and_then(toml::Value::as_str) else {
                continue;
            };
            let Some(version) = pkg.get("version").and_then(toml::Value::as_str) else {
                continue;
            };
            if normalize_crate_ident(name) == crate_norm {
                versions.push(version.to_string());
            }
        }
    }
    versions.sort_by_key(|a| std::cmp::Reverse(parse_version_sort_key(a)));
    versions.dedup();
    versions
}

fn resolve_installed_crate_dir(
    workspace_root: &Path,
    raw_crate: &str,
) -> Result<(PathBuf, String)> {
    let trimmed = raw_crate.trim();
    if trimmed.is_empty() {
        bail!("crate_name cannot be empty");
    }

    let (requested_name, explicit_ver) = match trimmed.rsplit_once('@') {
        Some((n, v)) if !n.trim().is_empty() && !v.trim().is_empty() => {
            (n.trim(), Some(v.trim().trim_start_matches('v')))
        }
        _ => (trimmed, None),
    };

    let crate_norm = normalize_crate_ident(requested_name);
    let cargo_src_dir = cargo_registry_src_dir()?;

    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for index_entry in fs::read_dir(&cargo_src_dir).into_iter().flatten().flatten() {
        let index_path = index_entry.path();
        if !index_path.is_dir() {
            continue;
        }
        for crate_entry in fs::read_dir(&index_path).into_iter().flatten().flatten() {
            let crate_path = crate_entry.path();
            if !crate_path.is_dir() {
                continue;
            }
            let Some(dir_name) = crate_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(ver) = split_crate_dir_version(dir_name, &crate_norm) {
                if let Some(req_ver) = explicit_ver
                    && ver != req_ver
                    && !ver.starts_with(&format!("{req_ver}."))
                {
                    continue;
                }
                let ver_owned = ver.to_string();
                let canon = dunce::canonicalize(&crate_path).unwrap_or(crate_path);
                candidates.push((ver_owned, canon));
            }
        }
    }

    if candidates.is_empty() {
        bail!(
            "Crate '{trimmed}' not found in '{}'. Ensure it is downloaded in the Cargo cache.",
            format_tilde_path(&cargo_src_dir)
        );
    }

    candidates.sort_by_key(|a| std::cmp::Reverse(parse_version_sort_key(&a.0)));

    let best_path = explicit_ver
        .is_none()
        .then(|| find_locked_crate_versions(workspace_root, &crate_norm))
        .into_iter()
        .flatten()
        .find_map(|locked| {
            candidates
                .iter()
                .find(|(v, _)| *v == locked)
                .map(|(_, p)| p.clone())
        })
        .unwrap_or_else(|| {
            candidates
                .first()
                .map(|(_, p)| p.clone())
                .unwrap_or_default()
        });

    let label = best_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(requested_name)
        .to_string();
    Ok((best_path, label))
}

/// Resolved external (non-workspace) scan target:
/// `(base_root, scan_root, label, respect_gitignore)`.
///
/// `respect_gitignore` is `true` only for cached GitHub repos, whose own
/// `.gitignore` files meaningfully mark generated/third-party noise (e.g.
/// committed `node_modules/`). Registry crate sources carry no such signal,
/// so they keep the historical walk behavior.
type ExternalScanTarget = (PathBuf, PathBuf, Option<String>, bool);

fn resolve_external_cargo_roots(
    ctx: &ToolContext,
    args: &RepoMapArgs,
) -> Result<Option<ExternalScanTarget>> {
    let gh_arg = args.github_repo.trim();
    if !gh_arg.is_empty() {
        let (repo_root, repo_label) = super::github_repo::resolve_cached_repo_dir(gh_arg)?;
        let scan_root = resolve_existing_under(
            &repo_root,
            &args.target_path,
            "target_path escapes cached repo root",
        )?;
        return Ok(Some((repo_root, scan_root, Some(repo_label), true)));
    }

    let crate_arg = args.crate_name.trim();
    if !crate_arg.is_empty() {
        let (crate_root, crate_label) = resolve_installed_crate_dir(&ctx.root, crate_arg)?;
        let scan_root = resolve_existing_under(
            &crate_root,
            &args.target_path,
            "target_path escapes crate root",
        )?;
        return Ok(Some((crate_root, scan_root, Some(crate_label), false)));
    }

    let raw_target = args.target_path.trim();
    if raw_target.is_empty() {
        return Ok(None);
    }

    let expanded = expand_tilde(raw_target);
    if !expanded.is_absolute() {
        return Ok(None);
    }

    let Ok(cargo_src_dir) = cargo_registry_src_dir() else {
        return Ok(None);
    };
    if !expanded.exists() {
        if expanded.starts_with(&cargo_src_dir) {
            bail!("Target path does not exist: '{raw_target}'");
        }
        return Ok(None);
    }

    let canon_target = dunce::canonicalize(&expanded)?;
    if !canon_target.starts_with(&cargo_src_dir) {
        return Ok(None);
    }

    let rel = canon_target
        .strip_prefix(&cargo_src_dir)
        .unwrap_or(&canon_target);
    let mut comps = rel.components();
    let base_root = if let (Some(idx_comp), Some(crate_comp)) = (comps.next(), comps.next()) {
        cargo_src_dir.join(idx_comp).join(crate_comp)
    } else {
        canon_target.clone()
    };
    let label = base_root
        .file_name()
        .and_then(|n| n.to_str())
        .map(String::from);

    Ok(Some((base_root, canon_target, label, false)))
}

fn walk_external_crate_files(
    ctx: &ToolContext,
    base_root: &Path,
    scan_root: &Path,
    crate_label: Option<&str>,
    respect_gitignore: bool,
    include_patterns: &[String],
    call_exclude: &[String],
) -> Result<Vec<(PathBuf, String)>> {
    // Cached GitHub repos carry their own `.gitignore` files, which reliably
    // mark generated/third-party noise even when it is committed; registry
    // crate sources do not, so they keep the historical walk behavior.
    let walker = WalkBuilder::new(scan_root)
        .hidden(false)
        .git_ignore(respect_gitignore)
        .git_global(false)
        .git_exclude(false)
        .build()
        .flatten();
    ctx.walk_filtered_files(
        base_root,
        scan_root,
        include_patterns,
        call_exclude,
        walker,
        |rel| {
            let rel_str = rel.to_string_lossy();
            match crate_label {
                Some(label) if !rel_str.is_empty() => format!("{label}/{rel_str}"),
                Some(label) => label.to_string(),
                None => format_tilde_path(&base_root.join(rel)),
            }
        },
    )
}

/// Refuses whole-home scans: when Archon is launched from `~` (or the
/// workspace root resolves to `$HOME`), an unscoped walk would traverse
/// thousands of unrelated dotfiles, caches, and project trees. Only triggers
/// when the resolved scan root *is* the home directory itself; scans scoped by
/// `target_path`, `crate_name`, or `github_repo` are unaffected.
fn ensure_not_home_scan(scan_root: &Path) -> Result<()> {
    let Some(home) = dirs::home_dir() else {
        return Ok(());
    };
    ensure_not_home_scan_at(scan_root, &dunce::canonicalize(&home).unwrap_or(home))
}

fn ensure_not_home_scan_at(scan_root: &Path, home: &Path) -> Result<()> {
    if scan_root == home {
        bail!(
            "Refusing to scan the entire home directory: the workspace root is ~. \
             Pass `target_path` to scope the scan (e.g. \"Desktop/archon\"), set \
             `workspace` in config.toml, or /cd into a project directory."
        );
    }
    Ok(())
}

/// Returns `true` if `scan_root` or any ancestor up to (and including)
/// `base_root` has a `.git` entry or a project marker file. Never treats
/// `home` itself as a project root marker.
fn has_project_marker_up_to(scan_root: &Path, base_root: &Path, home: Option<&Path>) -> bool {
    let mut dir = Some(scan_root);
    while let Some(cur) = dir {
        if !cur.starts_with(base_root) || home.is_some_and(|h| cur == h) {
            break;
        }
        if cur.join(".git").exists() || PROJECT_MARKERS.iter().any(|m| cur.join(m).is_file()) {
            return true;
        }
        if cur == base_root {
            break;
        }
        dir = cur.parent();
    }
    false
}

struct CodebaseProbe {
    source_files: usize,
    total_files: usize,
    hit_cap: bool,
}

/// Refuses scans of directories that don't look like codebases (e.g. `~/Music`):
/// requires `.git` or a project marker file on `scan_root` (or an ancestor up
/// to `base_root`), or supported-language source files in a bounded probe walk
/// (at least `CODEBASE_MIN_SOURCE_FILES`, or 1–2 source files making up at
/// least 25% of a small directory). Single-file scan roots are exempt.
fn ensure_codebase_scan(ctx: &ToolContext, base_root: &Path, scan_root: &Path) -> Result<()> {
    let home = dirs::home_dir().map(|h| dunce::canonicalize(&h).unwrap_or(h));
    ensure_codebase_scan_with_home(ctx, base_root, scan_root, home.as_deref())
}

fn ensure_codebase_scan_with_home(
    ctx: &ToolContext,
    base_root: &Path,
    scan_root: &Path,
    home: Option<&Path>,
) -> Result<()> {
    if !scan_root.is_dir() {
        return Ok(());
    }
    if has_project_marker_up_to(scan_root, base_root, home) {
        return Ok(());
    }
    let probe = probe_source_files(ctx, base_root, scan_root)?;
    let enough_sources = probe.source_files >= CODEBASE_MIN_SOURCE_FILES
        || (probe.source_files >= 1
            && !probe.hit_cap
            && probe.source_files * CODEBASE_SMALL_DIR_MAX_RATIO >= probe.total_files);
    if enough_sources {
        return Ok(());
    }
    bail!(
        "Refusing to scan `{}`: it doesn't look like a codebase (no `.git` or project \
         marker and only {} supported source file(s) out of {} file(s) in the first {} \
         entries). Use `fs` (`action: \"list\"`) to browse non-code directories, or pass \
         `target_path` to scope `repo_map` to a code directory.",
        format_tilde_path(scan_root),
        probe.source_files,
        probe.total_files,
        CODEBASE_PROBE_MAX_ENTRIES
    );
}

/// Counts allowed supported-language files and total allowed files in a bounded
/// walk of `scan_root`, reusing `ctx.build_walker` and `ctx.check_rel_path_allowed`
/// so `.git`, hidden directories, `.gitignore`, and configured excludes match
/// actual `repo_map` scans. Stops early once `CODEBASE_MIN_SOURCE_FILES` is met.
fn probe_source_files(
    ctx: &ToolContext,
    base_root: &Path,
    scan_root: &Path,
) -> Result<CodebaseProbe> {
    let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(&[], true)?;
    let mut probe = CodebaseProbe {
        source_files: 0,
        total_files: 0,
        hit_cap: false,
    };

    for (idx, entry) in ctx.build_walker(scan_root).enumerate() {
        if idx >= CODEBASE_PROBE_MAX_ENTRIES {
            probe.hit_cap = true;
            break;
        }
        let path = entry.path();
        if path == scan_root || has_git_dir_component(path) {
            continue;
        }
        let is_file = entry
            .file_type()
            .map_or_else(|| path.is_file(), |ft| ft.is_file());
        if !is_file {
            continue;
        }
        let Some(rel) = diff_paths(path, base_root).or_else(|| diff_paths(path, scan_root)) else {
            continue;
        };
        if ctx
            .check_rel_path_allowed(&rel, &exclude_set, &neg_exclude_set)
            .is_err()
        {
            continue;
        }
        probe.total_files += 1;
        if SupportedLang::from_path(path).is_some() {
            probe.source_files += 1;
            if probe.source_files >= CODEBASE_MIN_SOURCE_FILES {
                break;
            }
        }
    }

    Ok(probe)
}

fn collect_candidate_files(
    args: &RepoMapArgs,
    ctx: &ToolContext,
) -> Result<Vec<(PathBuf, String, SupportedLang)>> {
    let walked = if let Some((base_root, scan_root, crate_label, respect_gitignore)) =
        resolve_external_cargo_roots(ctx, args)?
    {
        walk_external_crate_files(
            ctx,
            &base_root,
            &scan_root,
            crate_label.as_deref(),
            respect_gitignore,
            &args.include,
            &args.exclude,
        )?
    } else {
        let (base_root, scan_root) =
            ctx.resolve_scan_roots(&args.target_path, "target_path escapes workspace root")?;
        ensure_not_home_scan(&scan_root)?;
        ensure_codebase_scan(ctx, &base_root, &scan_root)?;
        ctx.walk_workspace_files(&base_root, &scan_root, &args.include, &args.exclude)?
    };

    Ok(walked
        .into_iter()
        .filter_map(|(abs_path, rel_display)| {
            let lang = SupportedLang::from_path(&abs_path)?;
            Some((abs_path, rel_display, lang))
        })
        .collect())
}

struct TreeEntry {
    rel_from_scan: PathBuf,
    is_dir: bool,
    ancestor_only: bool,
}

fn build_tree_entries<I>(
    ctx: &ToolContext,
    base_root: &Path,
    scan_root: &Path,
    include_patterns: &[String],
    call_exclude: &[String],
    walker: I,
) -> Result<(Vec<TreeEntry>, bool)>
where
    I: IntoIterator<Item = ignore::DirEntry>,
{
    let include_set = (!include_patterns.is_empty())
        .then(|| build_globset(include_patterns, true))
        .transpose()?;
    let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(call_exclude, true)?;
    let neg_ancestors = ctx.build_neg_exclude_ancestor_globset()?;

    if scan_root != base_root {
        let rel = diff_paths(scan_root, base_root).unwrap_or_else(|| scan_root.to_path_buf());
        if !(scan_root.is_dir() && neg_ancestors.is_match(&rel)) {
            ctx.check_rel_path_allowed(&rel, &exclude_set, &neg_exclude_set)?;
        }
    }

    if scan_root.is_file() {
        let name = scan_root
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| scan_root.to_path_buf());
        return Ok((
            vec![TreeEntry {
                rel_from_scan: name,
                is_dir: false,
                ancestor_only: false,
            }],
            false,
        ));
    }

    let max_entries = ctx.config.app.max_files;
    let mut entries = Vec::new();
    let mut truncated = false;

    for entry in walker {
        if entries.len() >= max_entries {
            truncated = true;
            break;
        }
        let path = entry.path();
        if path == scan_root || has_git_dir_component(path) {
            continue;
        }
        let Some(rel_from_base) = diff_paths(path, base_root).filter(|r| !r.as_os_str().is_empty())
        else {
            continue;
        };
        let Some(rel_from_scan) = diff_paths(path, scan_root).filter(|r| !r.as_os_str().is_empty())
        else {
            continue;
        };
        let is_dir = entry
            .file_type()
            .map_or_else(|| path.is_dir(), |ft| ft.is_dir());

        let allowed = ctx
            .check_rel_path_allowed(&rel_from_base, &exclude_set, &neg_exclude_set)
            .is_ok();
        let ancestor_only = !allowed && is_dir && neg_ancestors.is_match(&rel_from_base);
        if !allowed && !ancestor_only {
            continue;
        }

        if let Some(ref inc) = include_set {
            if is_dir {
                continue;
            }
            if !inc.is_match(&rel_from_base) {
                continue;
            }
        }

        entries.push(TreeEntry {
            rel_from_scan,
            is_dir,
            ancestor_only,
        });
    }

    if include_set.is_some() {
        // Reconstruct ancestor directories for matched files so filtered trees
        // stay structured without emitting empty non-matching directories.
        let mut dir_set: HashSet<PathBuf> = HashSet::new();
        for e in &entries {
            let mut cur = e.rel_from_scan.parent();
            while let Some(parent) = cur {
                if parent.as_os_str().is_empty() {
                    break;
                }
                if !dir_set.insert(parent.to_path_buf()) {
                    break;
                }
                cur = parent.parent();
            }
        }
        for dir in dir_set {
            entries.push(TreeEntry {
                rel_from_scan: dir,
                is_dir: true,
                ancestor_only: false,
            });
        }
    } else if entries.iter().any(|e| e.ancestor_only) {
        // Drop directories that only survived via `neg_exclude_ancestors` if
        // they contain no kept non-ancestor descendant.
        let mut live_ancestors: HashSet<PathBuf> = HashSet::new();
        for e in &entries {
            if !e.ancestor_only {
                let mut cur = e.rel_from_scan.parent();
                while let Some(parent) = cur {
                    if parent.as_os_str().is_empty() {
                        break;
                    }
                    if !live_ancestors.insert(parent.to_path_buf()) {
                        break;
                    }
                    cur = parent.parent();
                }
            }
        }
        entries.retain(|e| !e.ancestor_only || live_ancestors.contains(&e.rel_from_scan));
    }

    entries.sort_by(|a, b| a.rel_from_scan.cmp(&b.rel_from_scan));
    Ok((entries, truncated))
}

fn execute_tree(args: &RepoMapArgs, ctx: &ToolContext) -> Result<String> {
    let (title, entries, truncated_by_limit) =
        if let Some((base_root, scan_root, label, respect_gitignore)) =
            resolve_external_cargo_roots(ctx, args)?
        {
            let mut builder = WalkBuilder::new(&scan_root);
            builder
                .hidden(false)
                .git_ignore(respect_gitignore)
                .git_global(false)
                .git_exclude(false);
            if respect_gitignore && !scan_root.ancestors().any(|a| a.join(".git").exists()) {
                builder.require_git(false).parents(false);
            }
            let walker = builder.build().flatten();
            let (entries, truncated) = build_tree_entries(
                ctx,
                &base_root,
                &scan_root,
                &args.include,
                &args.exclude,
                walker,
            )?;
            let base_label = label.unwrap_or_else(|| format_tilde_path(&base_root));
            let title = if scan_root == base_root {
                base_label
            } else {
                let rel = diff_paths(&scan_root, &base_root)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if rel.is_empty() {
                    base_label
                } else {
                    format!("{base_label}/{rel}")
                }
            };
            (title, entries, truncated)
        } else {
            let (base_root, scan_root) =
                ctx.resolve_scan_roots(&args.target_path, "target_path escapes workspace root")?;
            ensure_not_home_scan(&scan_root)?;
            ensure_codebase_scan(ctx, &base_root, &scan_root)?;
            let (entries, truncated) = build_tree_entries(
                ctx,
                &base_root,
                &scan_root,
                &args.include,
                &args.exclude,
                ctx.build_walker(&scan_root),
            )?;
            let workspace_name = base_root
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("workspace");
            let title = if scan_root == base_root {
                workspace_name.to_string()
            } else {
                let rel = diff_paths(&scan_root, &base_root)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if rel.is_empty() {
                    workspace_name.to_string()
                } else {
                    format!("{workspace_name}/{rel}")
                }
            };
            (title, entries, truncated)
        };

    if entries.is_empty() {
        return Ok("No files or directories found in scope.".into());
    }

    let header = format!("# Directory Tree: {title}\n\n```text\n");
    let footer = "\n```";
    let note_reserve = 160;
    let byte_budget = ctx
        .max_output_size
        .saturating_sub(header.len() + footer.len() + note_reserve);

    let mut tree_out = String::new();
    let mut omitted_by_budget = 0usize;

    for (idx, entry) in entries.iter().enumerate() {
        let depth = entry.rel_from_scan.components().count();
        let indent = "    ".repeat(depth.saturating_sub(1));
        let name = entry
            .rel_from_scan
            .file_name()
            .and_then(|n| n.to_str())
            .map_or_else(
                || entry.rel_from_scan.to_string_lossy().into_owned(),
                String::from,
            );
        let marker = if entry.is_dir { "/" } else { "" };
        let line = format!("{indent}{name}{marker}\n");

        if !tree_out.is_empty() && tree_out.len() + line.len() > byte_budget {
            omitted_by_budget = entries.len() - idx;
            break;
        }
        tree_out.push_str(&line);
    }

    let mut out = format!("{header}{}{footer}", tree_out.trim_end());
    if omitted_by_budget > 0 {
        let _ = write!(
            out,
            "\n\n*[Output budget reached: omitted {omitted_by_budget} entry(s). Narrow with `target_path`, `include`, or `exclude`.]*"
        );
    } else if truncated_by_limit {
        let _ = write!(
            out,
            "\n\n*[Reached `app.max_files` limit ({}). Narrow with `target_path`, `include`, or `exclude`.]*",
            ctx.config.app.max_files
        );
    }

    Ok(out)
}

fn execute_map(
    args: RepoMapArgs,
    candidate_files: Vec<(PathBuf, String, SupportedLang)>,
    max_file_size: u64,
    max_output_size: usize,
) -> Result<String> {
    let mut parser = Parser::new();
    let mut parsed_files: Vec<ParsedFile> = candidate_files
        .into_iter()
        .filter_map(|(abs_path, display_path, lang)| {
            parse_source_file(&mut parser, &abs_path, display_path, lang, max_file_size)
        })
        .collect();

    if parsed_files.is_empty() {
        return Ok(
            "No supported source files (.rs, .ts, .tsx, .js, .jsx, .py, .go, .lua) found in scope."
                .into(),
        );
    }

    let mut focus_terms = args.focus_symbols;
    if !args.symbol.trim().is_empty() {
        focus_terms.push(args.symbol.trim().to_string());
    }

    compute_pagerank_and_scores(&mut parsed_files, &focus_terms);
    parsed_files.sort_by(|a, b| {
        b.pagerank
            .partial_cmp(&a.pagerank)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.display_path.cmp(&b.display_path))
    });

    let token_budget = args.max_tokens.unwrap_or(8_000).clamp(500, 64_000);
    let byte_budget = (token_budget.saturating_mul(4)).min(max_output_size.saturating_sub(256));
    let total_symbols: usize = parsed_files.iter().map(|f| f.defs.len()).sum();

    let mut out = format!(
        "# AST Repository Map ({} files parsed, {total_symbols} symbols extracted — ranked by PageRank)\n\n",
        parsed_files.len()
    );

    let mut top_symbols: Vec<(&str, &SymbolDef)> = parsed_files
        .iter()
        .flat_map(|f| {
            f.defs
                .iter()
                .filter(|d| d.depth == 0 && d.cross_file_refs > 0)
                .map(move |d| (f.display_path.as_str(), d))
        })
        .collect();
    top_symbols.sort_by(|a, b| {
        b.1.score
            .partial_cmp(&a.1.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if !top_symbols.is_empty() {
        out.push_str("## Top Central Symbols (Cross-File Hotspots)\n\n");
        for (file_path, def) in top_symbols.into_iter().take(15) {
            let _ = writeln!(
                out,
                "- `{}` ({}) — `{file_path}:{}-{}` ({} cross-file refs)",
                def.name, def.kind, def.start_line, def.end_line, def.cross_file_refs
            );
        }
        out.push('\n');
    }

    out.push_str("## Ranked File Skeletons\n\n");
    let mut omitted_files = 0usize;

    for (rank_idx, file) in parsed_files.iter().enumerate() {
        let mut block = format!(
            "### {}. `{}` (rank: {:.3}, {} lines, {} symbols)\n\n",
            rank_idx + 1,
            file.display_path,
            file.pagerank,
            file.total_lines,
            file.defs.len()
        );

        if file.defs.is_empty() {
            block.push_str("*(No top-level AST declarations)*\n\n");
        } else {
            let _ = writeln!(block, "```{}", file.lang.code_fence_tag());
            for def in &file.defs {
                let indent = "    ".repeat(def.depth);
                if args.include_docs
                    && let Some(doc) = &def.doc
                {
                    let _ = writeln!(block, "{indent}/// {doc}");
                }
                let ref_tag = if def.cross_file_refs > 0 {
                    format!(
                        " // [L{}-L{} | {} refs]",
                        def.start_line, def.end_line, def.cross_file_refs
                    )
                } else {
                    format!(" // [L{}-L{}]", def.start_line, def.end_line)
                };
                let _ = writeln!(block, "{indent}{}{ref_tag}", def.signature);
            }
            block.push_str("```\n\n");
        }

        if out.len() + block.len() > byte_budget {
            omitted_files = parsed_files.len() - rank_idx;
            break;
        }
        out.push_str(&block);
    }

    if omitted_files > 0 {
        let _ = writeln!(
            out,
            "*[Budget reached ({token_budget} tokens): omitted {omitted_files} lower-ranked file(s). Pass `target_path`, `focus_symbols`, or a higher `max_tokens` to inspect deeper.]*"
        );
    }

    Ok(out.trim_end().to_string())
}

fn execute_definition(
    args: &RepoMapArgs,
    candidate_files: Vec<(PathBuf, String, SupportedLang)>,
    max_file_size: u64,
    max_output_size: usize,
) -> Result<String> {
    let (target_parent, target_leaf) = parse_symbol_query(&args.symbol);
    if target_leaf.is_empty() {
        bail!("'symbol' is required when `action` is `definition`");
    }

    let max_results = args.max_results.unwrap_or(20).clamp(1, 100);
    let mut matches = Vec::new();
    let mut parser = Parser::new();

    for (abs_path, display_path, lang) in candidate_files {
        if matches.len() >= max_results {
            break;
        }
        let Some((source, tree)) = parse_ast_file(
            &mut parser,
            &abs_path,
            lang,
            max_file_size,
            Some(&target_leaf),
        ) else {
            continue;
        };

        let lines: Vec<&str> = source.lines().collect();
        walk_symbol_tree(
            tree.root_node(),
            &source,
            lang,
            None,
            0,
            &mut |child, sym_kind, name, parent_scope, _| {
                if matches.len() >= max_results {
                    return false;
                }
                if matches_symbol_name(name, parent_scope, target_parent.as_deref(), &target_leaf) {
                    let start_row = expand_start_row_for_docs_and_attrs(child);
                    let end_row = child.end_position().row;
                    let qualified_name = match parent_scope {
                        Some(p) => format!("{p}::{name}"),
                        None => name.to_string(),
                    };
                    matches.push(SymbolMatch {
                        display_path: display_path.clone(),
                        lang,
                        kind: sym_kind,
                        qualified_name,
                        start_line: start_row + 1,
                        end_line: end_row + 1,
                        snippet: format_numbered_slice(&lines, start_row, end_row),
                    });
                }
                matches.len() < max_results
            },
        );
    }

    if matches.is_empty() {
        return Ok(format!(
            "No AST definition found for symbol '{}'. Try `repo_map` (`action: \"map\"`) or `search`.",
            args.symbol.trim()
        ));
    }

    let mut out = format!(
        "# AST Definitions for `{}` ({} found)\n\n",
        args.symbol.trim(),
        matches.len()
    );

    for m in &matches {
        let block = format!(
            "## `{}` ({}) — `{}:{}-{}`\n\n```{}\n{}```\n\n",
            m.qualified_name,
            m.kind,
            m.display_path,
            m.start_line,
            m.end_line,
            m.lang.code_fence_tag(),
            m.snippet
        );
        if out.len() + block.len() > max_output_size {
            let _ = writeln!(
                out,
                "*[Output budget reached; narrow `target_path` or `symbol` to inspect remaining definitions.]*"
            );
            break;
        }
        out.push_str(&block);
    }

    Ok(out.trim_end().to_string())
}

fn execute_references(
    args: &RepoMapArgs,
    candidate_files: Vec<(PathBuf, String, SupportedLang)>,
    max_file_size: u64,
    max_output_size: usize,
) -> Result<String> {
    let (_, target_leaf) = parse_symbol_query(&args.symbol);
    if target_leaf.is_empty() {
        bail!("'symbol' is required when `action` is `references`");
    }

    let max_results = args.max_results.unwrap_or(100).clamp(1, 500);
    let mut total_hits = 0usize;
    let mut matched_files = 0usize;
    let mut out = String::new();
    let mut parser = Parser::new();

    for (abs_path, display_path, lang) in candidate_files {
        if total_hits >= max_results || out.len() > max_output_size {
            break;
        }
        let Some((source, tree)) = parse_ast_file(
            &mut parser,
            &abs_path,
            lang,
            max_file_size,
            Some(&target_leaf),
        ) else {
            continue;
        };

        let lines: Vec<&str> = source.lines().collect();
        let remaining = max_results - total_hits;
        let mut file_hits = Vec::new();
        walk_references(
            tree.root_node(),
            &source,
            &lines,
            lang,
            &target_leaf,
            &mut file_hits,
            remaining,
        );

        if file_hits.is_empty() {
            continue;
        }

        matched_files += 1;
        total_hits += file_hits.len();
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = writeln!(out, "=== {display_path} ({} refs) ===", file_hits.len());
        for hit in file_hits {
            let _ = writeln!(
                out,
                "{:>4}:{:<3} [{}] {}",
                hit.line, hit.col, hit.enclosing_scope, hit.line_text
            );
            if out.len() > max_output_size {
                break;
            }
        }
    }

    if total_hits == 0 {
        return Ok(format!(
            "No AST identifier references found for '{}'.",
            target_leaf
        ));
    }

    let suffix = if total_hits >= max_results {
        format!(" — stopped at limit ({max_results})")
    } else {
        String::new()
    };
    let _ = write!(
        out,
        "\n[Found {total_hits} AST reference(s) across {matched_files} file(s){suffix}]"
    );
    Ok(out)
}

impl ToolMeta for Tool {
    const NAME: &'static str = "repo_map";
    const DESCRIPTION: &'static str = "AST-accurate code intelligence and `.gitignore`-guided directory tree powered by Tree-sitter across Rust, TypeScript/JavaScript, Python, Go, and Lua. Supports four actions: `map` (default; generates a PageRank-ranked repository map of signatures and 1-based line ranges), `tree` (outputs a lightweight `.gitignore`-guided directory tree without reading file contents), `definition` (reads the exact source implementation of a symbol without needing its file path or line range), and `references` (finds all AST call sites and usages of a symbol grouped by enclosing function/scope). Pass `crate_name` (or a `~/.cargo/registry/src/...` `target_path`) to inspect installed Rust crate APIs and definitions directly, or `github_repo` (e.g. `owner/repo`) to inspect a cached GitHub repository fetched with the `github_repo` tool (`action: fetch`). Refuses non-codebase directories (use `fs` `list` to browse non-code directories).";
    const SUBACTIONS: &'static [&'static str] = &["map", "tree", "definition", "references"];
    const PARAM_HINT: &'static str =
        "[map|tree|definition|references] [symbol|target_path] [target_path] [crate_name=...]";
    const SHORT_SUMMARY: &'static str = "Tree-sitter AST code intelligence and `.gitignore`-guided directory tree (map, tree, definitions, references).";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = RepoMapArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            if token == "tree" {
                &["action", "target_path"]
            } else {
                &["action", "symbol", "target_path"]
            }
        } else if map.get("action").and_then(Value::as_str) == Some("tree") {
            &["target_path"]
        } else {
            &["symbol", "target_path"]
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("map");
        let symbol = args
            .get("symbol")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let crate_name = args
            .get("crate_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let github_repo = args
            .get("github_repo")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let target_path = args
            .get("target_path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();

        let mut parts = vec![action.to_string()];
        if !symbol.is_empty() {
            parts.push(symbol.to_string());
        } else if !crate_name.is_empty() {
            parts.push(crate_name.to_string());
        } else if !github_repo.is_empty() {
            parts.push(github_repo.to_string());
        } else if !target_path.is_empty() {
            parts.push(target_path.to_string());
        }
        Some(parts.join(": "))
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if args.action == RepoMapAction::Tree {
            return execute_tree(&args, ctx);
        }

        let candidate_files = collect_candidate_files(&args, ctx)?;
        if candidate_files.is_empty() {
            return Ok(
                "No supported source files (.rs, .ts, .tsx, .js, .jsx, .py, .go, .lua) found in scope."
                    .into(),
            );
        }

        let max_file_size = ctx.config.app.max_size;
        match args.action {
            RepoMapAction::Map => {
                execute_map(args, candidate_files, max_file_size, ctx.max_output_size)
            }
            RepoMapAction::Definition => {
                execute_definition(&args, candidate_files, max_file_size, ctx.max_output_size)
            }
            RepoMapAction::References => {
                execute_references(&args, candidate_files, max_file_size, ctx.max_output_size)
            }
            RepoMapAction::Tree => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn lua_map_definition_and_references_work() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();

        let core_lua = root.join("core.lua");
        let init_lua = root.join("init.lua");

        fs::write(
            &core_lua,
            r#"local M = {}

--- Initialize the core module with options
--- @param opts table
function M.setup(opts)
    return opts
end

function M:run_action(name)
    return M.setup({ action = name })
end

M.assign_fn = function(x, y)
    return x + y
end

local helper = function(val)
    return M.assign_fn(val, 1)
end

return M
"#,
        )
        .unwrap();

        fs::write(
            &init_lua,
            r#"local core = require("core")

local function bootstrap()
    core.setup({ debug = true })
    core:run_action("start")
end

bootstrap()
"#,
        )
        .unwrap();

        let candidates = vec![
            (core_lua.clone(), "core.lua".into(), SupportedLang::Lua),
            (init_lua.clone(), "init.lua".into(), SupportedLang::Lua),
        ];
        let max_file_size = crate::config::AppSettings::default().max_size;

        // 1. Test `map`
        let map_args = RepoMapArgs {
            action: RepoMapAction::Map,
            symbol: String::new(),
            focus_symbols: Vec::new(),
            crate_name: String::new(),
            github_repo: String::new(),
            target_path: String::new(),
            include: Vec::new(),
            exclude: Vec::new(),
            include_docs: true,
            max_tokens: Some(4000),
            max_results: None,
        };
        let map_out = execute_map(map_args, candidates.clone(), max_file_size, 65536).unwrap();
        assert!(map_out.contains("```lua"));
        assert!(map_out.contains("/// Initialize the core module with options"));
        assert!(map_out.contains("function M.setup(opts)"));
        assert!(map_out.contains("function M:run_action(name)"));
        assert!(map_out.contains("M.assign_fn = function(x, y)"));
        assert!(map_out.contains("local helper = function(val)"));
        assert!(map_out.contains("local function bootstrap()"));

        // 2. Test `definition` with both qualified (`M.setup`, `M:run_action`) and bare (`setup`) names
        for query in [
            "setup",
            "M.setup",
            "M:run_action",
            "M.assign_fn",
            "bootstrap",
        ] {
            let def_args = RepoMapArgs {
                action: RepoMapAction::Definition,
                symbol: query.into(),
                focus_symbols: Vec::new(),
                crate_name: String::new(),
                github_repo: String::new(),
                target_path: String::new(),
                include: Vec::new(),
                exclude: Vec::new(),
                include_docs: true,
                max_tokens: None,
                max_results: None,
            };
            let def_out =
                execute_definition(&def_args, candidates.clone(), max_file_size, 65536).unwrap();
            assert!(
                def_out.contains("# AST Definitions for"),
                "Expected definition for {query}, got: {def_out}"
            );
        }

        // 3. Test `references` and enclosing scope detection
        let ref_args = RepoMapArgs {
            action: RepoMapAction::References,
            symbol: "M.setup".into(),
            focus_symbols: Vec::new(),
            crate_name: String::new(),
            github_repo: String::new(),
            target_path: String::new(),
            include: Vec::new(),
            exclude: Vec::new(),
            include_docs: true,
            max_tokens: None,
            max_results: None,
        };
        let ref_out = execute_references(&ref_args, candidates, max_file_size, 65536).unwrap();
        assert!(ref_out.contains("[method M:run_action]"));
        assert!(ref_out.contains("[fn bootstrap]"));
    }

    #[test]
    fn cached_repo_gitignore_marks_noise_but_crate_walk_does_not() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();

        // Cached GitHub repos are git clones, so model one: the `ignore`
        // crate only applies `.gitignore` rules when a `.git` directory is
        // present in the tree (`require_git` defaults to `true`).
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("vendor_noise")).unwrap();
        fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(
            root.join("vendor_noise/generated.rs"),
            "pub fn generated() {}\n",
        )
        .unwrap();
        fs::write(root.join(".gitignore"), "vendor_noise/\n").unwrap();

        let mut ctx = ToolContext {
            root: root.clone(),
            max_output_size: 65536,
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: crate::config::Config::default(),
            attachments: None,
            bg_tasks: None,
        };
        // Neutralize the default `!.gitignore` negation so the `.gitignore`
        // file itself stays hidden and out of the walk results.
        ctx.config.app.exclude = Vec::new();

        // Cached GitHub repo path: the repo's own `.gitignore` marks noise.
        let walked =
            walk_external_crate_files(&ctx, &root, &root, Some("owner/repo"), true, &[], &[])
                .unwrap();
        let rels: Vec<String> = walked.iter().map(|(_, r)| r.clone()).collect();
        assert_eq!(rels, vec!["owner/repo/src/main.rs"]);

        // Registry crate path: historical behavior, `.gitignore` not honored.
        let walked = walk_external_crate_files(
            &ctx,
            &root,
            &root,
            Some("some-crate-1.0.0"),
            false,
            &[],
            &[],
        )
        .unwrap();
        let rels: Vec<String> = walked.iter().map(|(_, r)| r.clone()).collect();
        assert_eq!(
            rels,
            vec![
                "some-crate-1.0.0/src/main.rs",
                "some-crate-1.0.0/vendor_noise/generated.rs"
            ]
        );
    }

    #[test]
    fn whole_home_scan_is_refused_but_scoped_subdir_allowed() {
        let tmp = tempfile::tempdir().unwrap();
        let home = dunce::canonicalize(tmp.path()).unwrap();
        let proj = home.join("Desktop").join("archon");
        fs::create_dir_all(&proj).unwrap();

        // Scan root equal to the home directory is refused...
        let err = ensure_not_home_scan_at(&home, &home).unwrap_err();
        assert!(err.to_string().contains("home directory"), "got: {err}");

        // ...but a scoped subdirectory of home is fine.
        ensure_not_home_scan_at(&proj, &home).unwrap();
    }

    #[test]
    fn non_codebase_scan_is_refused_but_marker_git_subdir_and_density_allowed() {
        // 1. Empty directory with no markers and no source files is refused and
        //    steers callers toward `fs` (`action: "list"`).
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();
        let ctx = make_tree_ctx(root.clone());
        let err = ensure_codebase_scan(&ctx, &root, &root).unwrap_err();
        assert!(
            err.to_string().contains("doesn't look like a codebase"),
            "got: {err}"
        );
        assert!(
            err.to_string().contains("`fs` (`action: \"list\"`)"),
            "expected fs:list hint, got: {err}"
        );

        // 2. A project marker file at `base_root` allows both the root and
        //    sparse/non-code subdirectories (e.g. `scripts/` or `skills/`).
        fs::write(root.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        fs::create_dir_all(root.join("scripts")).unwrap();
        fs::write(root.join("scripts/stage.py"), "print('ok')\n").unwrap();
        fs::create_dir_all(root.join("skills/review")).unwrap();
        fs::write(root.join("skills/review/SKILL.md"), "# review\n").unwrap();
        ensure_codebase_scan(&ctx, &root, &root).unwrap();
        ensure_codebase_scan(&ctx, &root, &root.join("scripts")).unwrap();
        ensure_codebase_scan(&ctx, &root, &root.join("skills")).unwrap();

        // 3. `.git` at `base_root` also counts as a codebase marker (even for
        //    non-Tree-sitter repos like docs or dotfiles).
        let git_tmp = tempfile::tempdir().unwrap();
        let git_root = dunce::canonicalize(git_tmp.path()).unwrap();
        fs::create_dir_all(git_root.join(".git")).unwrap();
        fs::create_dir_all(git_root.join("docs")).unwrap();
        fs::write(git_root.join("docs/readme.md"), "# hi\n").unwrap();
        let git_ctx = make_tree_ctx(git_root.clone());
        ensure_codebase_scan(&git_ctx, &git_root, &git_root).unwrap();
        ensure_codebase_scan(&git_ctx, &git_root, &git_root.join("docs")).unwrap();

        // 4. A `$HOME` marker must NOT bleed into non-code child directories.
        let home_tmp = tempfile::tempdir().unwrap();
        let fake_home = dunce::canonicalize(home_tmp.path()).unwrap();
        fs::write(fake_home.join("Makefile"), "all:\n").unwrap();
        let fake_music = fake_home.join("Music");
        fs::create_dir_all(&fake_music).unwrap();
        fs::write(fake_music.join("track.mp3"), "audio").unwrap();
        let home_ctx = make_tree_ctx(fake_home.clone());
        let err =
            ensure_codebase_scan_with_home(&home_ctx, &fake_home, &fake_music, Some(&fake_home))
                .unwrap_err();
        assert!(
            err.to_string().contains("doesn't look like a codebase"),
            "got: {err}"
        );

        // 5. Small unmarked scratch folder with 1–2 source files (≥ 25% source)
        //    is allowed, while a diluted folder (e.g. 1 stray script among many
        //    non-code files) is refused.
        let scratch_tmp = tempfile::tempdir().unwrap();
        let scratch = dunce::canonicalize(scratch_tmp.path()).unwrap();
        fs::write(scratch.join("script.py"), "x = 1\n").unwrap();
        fs::write(scratch.join("README.md"), "# scratch\n").unwrap();
        let scratch_ctx = make_tree_ctx(scratch.clone());
        ensure_codebase_scan(&scratch_ctx, &scratch, &scratch).unwrap();

        for i in 0..10 {
            fs::write(scratch.join(format!("doc{i}.pdf")), "pdf").unwrap();
        }
        let err = ensure_codebase_scan(&scratch_ctx, &scratch, &scratch).unwrap_err();
        assert!(
            err.to_string().contains("doesn't look like a codebase"),
            "diluted dir with 1 source out of 12 files should be refused, got: {err}"
        );

        // 6. Reaching `CODEBASE_MIN_SOURCE_FILES` allows even a non-code-heavy
        //    unmarked directory, and single-file scan roots are always exempt.
        for i in 0..CODEBASE_MIN_SOURCE_FILES {
            fs::write(scratch.join(format!("mod{i}.rs")), "fn main() {}\n").unwrap();
        }
        ensure_codebase_scan(&scratch_ctx, &scratch, &scratch).unwrap();
        ensure_codebase_scan(&scratch_ctx, &scratch, &scratch.join("doc0.pdf")).unwrap();
    }

    #[test]
    fn codebase_probe_respects_hidden_excludes_and_standalone_gitignore() {
        // Hidden directories and gitignored generated files must not count
        // toward source-file density, and end-to-end Tool::execute must refuse
        // both `tree` and `map` on the non-code directory.
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();
        fs::create_dir_all(root.join(".hidden_cache")).unwrap();
        fs::create_dir_all(root.join("ignored_gen")).unwrap();
        fs::write(root.join(".gitignore"), "ignored_gen/\n").unwrap();
        for i in 0..CODEBASE_MIN_SOURCE_FILES {
            fs::write(
                root.join(format!(".hidden_cache/h{i}.rs")),
                "fn hidden() {}\n",
            )
            .unwrap();
            fs::write(
                root.join(format!("ignored_gen/g{i}.rs")),
                "fn ignored() {}\n",
            )
            .unwrap();
        }
        fs::write(root.join("song.mp3"), "audio").unwrap();

        let ctx = make_tree_ctx(root);

        let tree_err = Tool::execute(make_tree_args(), &ctx).unwrap_err();
        assert!(
            tree_err
                .to_string()
                .contains("doesn't look like a codebase"),
            "tree should refuse non-code dir with only hidden/ignored sources, got: {tree_err}"
        );

        let mut map_args = make_tree_args();
        map_args.action = RepoMapAction::Map;
        let map_err = Tool::execute(map_args, &ctx).unwrap_err();
        assert!(
            map_err.to_string().contains("doesn't look like a codebase"),
            "map should refuse non-code dir with only hidden/ignored sources, got: {map_err}"
        );
    }

    fn make_tree_ctx(root: PathBuf) -> ToolContext {
        ToolContext {
            root,
            max_output_size: 65_536,
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: crate::config::Config::default(),
            attachments: None,
            bg_tasks: None,
        }
    }

    fn make_tree_args() -> RepoMapArgs {
        RepoMapArgs {
            action: RepoMapAction::Tree,
            symbol: String::new(),
            focus_symbols: Vec::new(),
            crate_name: String::new(),
            github_repo: String::new(),
            target_path: String::new(),
            include: Vec::new(),
            exclude: Vec::new(),
            include_docs: true,
            max_tokens: None,
            max_results: None,
        }
    }

    #[test]
    fn tree_action_is_guided_by_gitignore_with_and_without_git_dir() {
        for with_git_dir in [false, true] {
            let tmp = tempfile::tempdir().unwrap();
            let root = dunce::canonicalize(tmp.path()).unwrap();
            if with_git_dir {
                fs::create_dir_all(root.join(".git")).unwrap();
            }
            fs::create_dir_all(root.join("src")).unwrap();
            fs::create_dir_all(root.join("ignored_dir")).unwrap();
            fs::create_dir_all(root.join(".hidden_dir")).unwrap();
            fs::write(root.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
            fs::write(root.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
            fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
            fs::write(root.join("ignored_dir/gen.rs"), "pub fn x() {}\n").unwrap();
            fs::write(root.join("debug.log"), "noise\n").unwrap();
            fs::write(root.join(".hidden_dir/secret.txt"), "hidden\n").unwrap();
            fs::write(root.join(".env"), "API_KEY=nope\n").unwrap();

            let ctx = make_tree_ctx(root);
            let out = Tool::execute(make_tree_args(), &ctx).expect("tree should succeed");

            assert!(out.contains("# Directory Tree:"), "got: {out}");
            assert!(out.contains("Cargo.toml"), "got: {out}");
            assert!(out.contains("src/\n    main.rs"), "got: {out}");
            assert!(
                out.contains(".gitignore"),
                "default `!.gitignore` negation should keep .gitignore visible: {out}"
            );
            assert!(
                !out.contains("ignored_dir"),
                "with_git_dir={with_git_dir}: .gitignore must hide ignored_dir: {out}"
            );
            assert!(
                !out.contains("debug.log"),
                "with_git_dir={with_git_dir}: .gitignore must hide *.log: {out}"
            );
            assert!(!out.contains(".hidden_dir"), "got: {out}");
            assert!(!out.contains(".env"), "got: {out}");
            assert!(!out.contains("fn main()"), "tree must not read contents");
        }
    }

    #[test]
    fn tree_action_supports_target_path_include_pruning_and_exclude() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();
        fs::create_dir_all(root.join("src/nested")).unwrap();
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(root.join("src/nested/keep.rs"), "pub fn k() {}\n").unwrap();
        fs::write(root.join("src/nested/skip.rs"), "pub fn s() {}\n").unwrap();
        fs::write(root.join("docs/guide.md"), "# Guide\n").unwrap();

        let ctx = make_tree_ctx(root);

        // 1. target_path scopes output and resets indentation depth.
        let mut scoped_args = make_tree_args();
        scoped_args.target_path = "src".into();
        let scoped = Tool::execute(scoped_args, &ctx).unwrap();
        assert!(scoped.contains("main.rs\nnested/\n    keep.rs"), "{scoped}");
        assert!(!scoped.contains("docs"), "{scoped}");

        // 2. include prunes non-matching directories and exclude drops skip.rs.
        let mut filtered_args = make_tree_args();
        filtered_args.include = vec!["**/*.rs".into()];
        filtered_args.exclude = vec!["**/skip.rs".into()];
        let filtered = Tool::execute(filtered_args, &ctx).unwrap();
        assert!(filtered.contains("src/"), "{filtered}");
        assert!(filtered.contains("    nested/"), "{filtered}");
        assert!(filtered.contains("        keep.rs"), "{filtered}");
        assert!(!filtered.contains("skip.rs"), "{filtered}");
        assert!(!filtered.contains("docs"), "{filtered}");
    }

    #[test]
    fn tree_action_respects_max_files_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();
        fs::write(root.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        fs::write(root.join("a.txt"), "a").unwrap();
        fs::write(root.join("b.txt"), "b").unwrap();
        fs::write(root.join("c.txt"), "c").unwrap();
        fs::write(root.join("d.txt"), "d").unwrap();

        let mut ctx = make_tree_ctx(root);
        ctx.config.app.max_files = 2;
        let out = Tool::execute(make_tree_args(), &ctx).unwrap();
        assert!(out.contains("app.max_files"), "expected limit note: {out}");
    }
}
