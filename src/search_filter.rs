use std::collections::{HashMap, HashSet};

use crate::model::{DualPred, SalienceModel};
use crate::session::{fnv1a64, format_marker, Session};
use crate::shield::{compute_safety_pins, is_prompt_injection_line, PinMode};

fn is_noise_path_lower(low: &str) -> bool {
    low.contains("node_modules/")
        || low.contains("node_modules\\")
        || low.contains("/.git/")
        || low.contains("\\.git\\")
        || low.starts_with(".git/")
        || low.starts_with(".git\\")
        || low.contains("/target/debug/")
        || low.contains("\\target\\debug\\")
        || low.contains("/target/release/")
        || low.contains("\\target\\release\\")
        || low.starts_with("target/debug/")
        || low.starts_with("target\\debug\\")
        || low.starts_with("target/release/")
        || low.starts_with("target\\release\\")
        || low.contains("/dist/")
        || low.contains("\\dist\\")
        || low.starts_with("dist/")
        || low.starts_with("dist\\")
        || low.contains("/build/")
        || low.contains("\\build\\")
        || low.contains("/__pycache__/")
        || low.contains("\\__pycache__\\")
        || low.contains(".min.js")
        || low.contains(".min.css")
        || low.contains(".bundle.js")
        || low.contains(".map:")
        || low.contains("package-lock.json")
        || low.contains("yarn.lock")
        || low.contains("pnpm-lock.yaml")
        || low.contains("cargo.lock")
        || low.contains("poetry.lock")
        || low.contains("uv.lock")
        || low.contains("bun.lock")
        || low.contains("flake.lock")
        || low.contains("mix.lock")
        || low.contains("package.resolved")
        || low.contains("pipfile.lock")
        || low.contains("pdm.lock")
        || low.contains("pubspec.lock")
        || low.contains("gradle.lockfile")
        || low.contains("conda-lock.yml")
        || low.contains("go.sum")
        || low.contains(".pyc")
        || low.contains("/vendor/")
        || low.contains("\\vendor\\")
        || low.contains("/fixtures/")
        || low.contains("\\fixtures\\")
        || low.contains("/snapshots/")
        || low.contains("\\snapshots\\")
        || low.contains(".snap:")
}

fn is_noise_path(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    is_noise_path_lower(&low)
}

fn is_test_or_doc_path_lower(low: &str) -> bool {
    low.starts_with("test/")
        || low.starts_with("test\\")
        || low.starts_with("tests/")
        || low.starts_with("tests\\")
        || low.starts_with("docs/")
        || low.starts_with("docs\\")
        || low.starts_with("doc/")
        || low.starts_with("doc\\")
        || low.contains("/test/")
        || low.contains("\\test\\")
        || low.contains("/tests/")
        || low.contains("\\tests\\")
        || low.contains("/__tests__/")
        || low.contains("\\__tests__\\")
        || low.contains("_test.")
        || low.contains(".test.")
        || low.contains(".spec.")
        || low.ends_with(".md")
        || low.ends_with(".rst")
        || low.ends_with(".txt")
}

fn is_test_or_doc_path(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    is_test_or_doc_path_lower(&low)
}

#[inline]
fn to_lower_reuse<'a>(src: &str, buf: &'a mut String) -> &'a str {
    buf.clear();
    if src.is_ascii() {
        buf.push_str(src);
        buf.make_ascii_lowercase();
    } else {
        for ch in src.chars() {
            buf.push(ch.to_ascii_lowercase());
        }
    }
    buf.as_str()
}

#[allow(dead_code)]
fn parse_grep_line(line: &str) -> Option<(&str, &str)> {
    parse_grep_line_ext(line).map(|(f, c, _)| (f, c))
}

#[inline]
fn looks_like_timestamp_prefix(left: &str, rest: &str) -> bool {
    let l = left.trim_start_matches(['[', '(']);
    let b = l.as_bytes();

    if b.len() >= 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        return true;
    }

    if b.len() == 2 && b[0].is_ascii_digit() && b[1].is_ascii_digit() {
        let rb = rest.as_bytes();
        if rb.len() >= 5
            && rb[0].is_ascii_digit()
            && rb[1].is_ascii_digit()
            && rb[2] == b':'
            && rb[3].is_ascii_digit()
            && rb[4].is_ascii_digit()
        {
            return true;
        }
    }
    false
}

#[inline]
fn is_log_severity_line(line: &str) -> bool {
    line.contains(" WARN ")
        || line.contains(" ERROR ")
        || line.contains(" FATAL ")
        || line.contains(" PANIC ")
        || line.contains("\tWARN\t")
        || line.contains("\tERROR\t")
        || line.contains("[WARN]")
        || line.contains("[ERROR]")
        || line.contains("[FATAL]")
        || line.contains("[PANIC]")
        || line.contains("level=warn")
        || line.contains("level=error")
        || line.contains("level=fatal")
        || line.contains("\"level\":\"warn\"")
        || line.contains("\"level\":\"error\"")
        || line.contains("\"level\":\"fatal\"")
        || line.contains("\"level\": \"warn\"")
        || line.contains("\"level\": \"error\"")
        || line.contains("\"level\": \"fatal\"")
}

fn parse_grep_line_ext(line: &str) -> Option<(&str, &str, bool)> {
    let off = crate::shield::skip_windows_drive_prefix(line);
    if let Some(rel) = line[off..].find(':') {
        let c1 = off + rel;
        if c1 > 0 && c1 <= 240 {
            let left = &line[..c1];
            if !left.contains(' ') {
                let rest = &line[c1 + 1..];
                if looks_like_timestamp_prefix(left, rest) {
                    return None;
                }
                if off == 0 && c1 <= 7 && left.bytes().all(|b| b.is_ascii_digit()) {
                    return Some(("<file>", rest, false));
                }
                if let Some(c2) = rest.find(':') {
                    if c2 > 0 && c2 <= 8 && rest[..c2].bytes().all(|b| b.is_ascii_digit()) {
                        return Some((left, &rest[c2 + 1..], false));
                    }
                }
                if left.contains('/') || left.contains('\\') || left.contains('.') {
                    return Some((left, rest, false));
                }
            }
        }
    }

    if let Some(rel) = line[off..].find('-') {
        let d1 = off + rel;
        if off == 0 && d1 > 0 && d1 <= 7 && line[..d1].bytes().all(|b| b.is_ascii_digit()) {
            let rest = &line[d1 + 1..];

            let rb = rest.as_bytes();
            if d1 == 4
                && rb.len() >= 5
                && rb[0].is_ascii_digit()
                && rb[1].is_ascii_digit()
                && rb[2] == b'-'
                && rb[3].is_ascii_digit()
                && rb[4].is_ascii_digit()
            {
                return None;
            }
            return Some(("<file>", rest, true));
        }
        if d1 > 0 && d1 <= 240 {
            let left = &line[..d1];
            if !left.contains(' ') && (left.contains('/') || left.contains('\\') || left.contains('.')) {
                let rest = &line[d1 + 1..];
                if let Some(d2) = rest.find('-') {
                    if d2 > 0 && d2 <= 8 && rest[..d2].bytes().all(|b| b.is_ascii_digit()) {
                        return Some((left, &rest[d2 + 1..], true));
                    }
                }
            }
        }
    }
    None
}

fn is_heading_file_line(line: &str) -> bool {
    if line.is_empty() || line.len() > 240 {
        return false;
    }
    let b = line.as_bytes();
    if b[0] == b' ' || b[0] == b'\t' || line.contains(' ') {
        return false;
    }
    if line.starts_with("//")
        || line.starts_with("/*")
        || line.starts_with('#')
        || line.starts_with("--")
        || line.contains(';')
        || line.contains('{')
        || line.contains('}')
        || line.contains('(')
    {
        return false;
    }
    (line.contains('/') || line.contains('\\') || line.contains('.'))
        && parse_grep_line_ext(line).is_none()
}

fn looks_like_rg_heading(lines: &[&str]) -> bool {
    let limit = lines.len().min(60);
    for i in 0..limit.saturating_sub(1) {
        if is_heading_file_line(lines[i]) {
            if let Some((f, _, _)) = parse_grep_line_ext(lines[i + 1]) {
                if f == "<file>" {
                    return true;
                }
            }
        }
    }
    false
}

fn is_definition_hit(content: &str) -> bool {
    let t = content.trim();
    t.starts_with("def ")
        || t.starts_with("async def ")
        || t.starts_with("class ")
        || t.starts_with("abstract class ")
        || t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("pub async fn ")
        || t.starts_with("pub unsafe fn ")
        || t.starts_with("pub const fn ")
        || t.starts_with("pub(crate) fn ")
        || t.starts_with("pub(crate) unsafe fn ")
        || t.starts_with("pub(crate) async fn ")
        || t.starts_with("pub(crate) const fn ")
        || t.starts_with("pub(crate) struct ")
        || t.starts_with("pub(crate) enum ")
        || t.starts_with("pub(crate) trait ")
        || t.starts_with("pub(crate) type ")
        || t.starts_with("pub(super) fn ")
        || t.starts_with("pub(super) async fn ")
        || t.starts_with("pub(super) unsafe fn ")
        || t.starts_with("pub(in ")
        || t.starts_with("async fn ")
        || t.starts_with("unsafe fn ")
        || t.starts_with("const fn ")
        || t.starts_with("struct ")
        || t.starts_with("pub struct ")
        || t.starts_with("enum ")
        || t.starts_with("pub enum ")
        || t.starts_with("trait ")
        || t.starts_with("pub trait ")
        || t.starts_with("pub type ")
        || t.starts_with("pub const ")
        || t.starts_with("pub static ")
        || t.starts_with("pub mod ")
        || t.starts_with("macro_rules! ")
        || t.starts_with("impl ")
        || t.starts_with("impl<")
        || t.starts_with("func ")
        || t.starts_with("type ")
        || t.starts_with("interface ")
        || t.starts_with("function ")
        || t.starts_with("async function ")
        || t.starts_with("export function ")
        || t.starts_with("export async function ")
        || t.starts_with("export default function")
        || t.starts_with("export default async function")
        || t.starts_with("export class ")
        || t.starts_with("export default class ")
        || t.starts_with("export interface ")
        || t.starts_with("export type ")
        || (t.starts_with("export const ") && (t.contains("=>") || t.contains("function")))
        || (t.starts_with("const ")
            && (t.contains("=>")
                || t.contains("= function")
                || t.contains("= async (")
                || t.contains("= (")))
        || t.starts_with("module.exports")
        || t.starts_with("public class ")
        || t.starts_with("public abstract class ")
        || t.starts_with("public interface ")
        || t.starts_with("public enum ")
        || t.starts_with("public record ")
}

#[inline]
fn take_ident(s: &str) -> &str {
    let b = s.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return "";
    }
    let mut i = 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    &s[..i]
}

fn extract_decl_ident(content: &str) -> Option<&str> {
    let t = content.trim();
    if let Some(after_func) = t.strip_prefix("func ") {
        let a = after_func.trim_start();
        let target = if a.starts_with('(') {
            a.find(')').map(|p| a[p + 1..].trim_start())?
        } else {
            a
        };
        let ident = take_ident(target);
        if !ident.is_empty() {
            return Some(ident);
        }
    }
    const DECL_KWS: &[&str] = &[
        "fn ",
        "def ",
        "class ",
        "struct ",
        "enum ",
        "trait ",
        "interface ",
        "function ",
        "type ",
        "record ",
        "macro_rules! ",
        "const ",
        "static ",
        "mod ",
    ];
    for kw in DECL_KWS {
        if let Some(pos) = t.find(kw) {
            if pos > 0 {
                let prev = t.as_bytes()[pos - 1];
                if prev != b' ' && prev != b'\t' && prev != b')' {
                    continue;
                }
            }
            let head = &t[..pos];
            if head.contains('=')
                || head.contains('{')
                || head.contains('"')
                || head.contains('\'')
            {
                continue;
            }
            if head.contains('(') && !head.contains("pub(") {
                continue;
            }
            let after = t[pos + kw.len()..].trim_start();
            let ident = take_ident(after);
            if !ident.is_empty() {
                return Some(ident);
            }
        }
    }
    None
}

fn is_query_named_def(content: &str, query_terms: &[String], buf: &mut String) -> bool {
    if query_terms.is_empty() {
        return false;
    }
    if let Some(ident) = extract_decl_ident(content) {
        let ident_low = to_lower_reuse(ident, buf);
        for qt in query_terms {
            if qt.len() >= 3 && (ident_low == qt.as_str() || ident_low.contains(qt.as_str())) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_runtime_error_hit(content: &str) -> bool {
    content.contains("raise ")
        || content.contains("throw ")
        || content.contains("panic!")
        || content.contains("FATAL")
        || content.contains("ERROR")
        || content.contains("Error(")
        || content.contains("Exception(")
}

#[inline]
fn is_passive_error_hit(content: &str) -> bool {
    content.contains("Error") || content.contains("Exception")
}

fn is_comment_only_hit(content: &str) -> bool {
    let t = content.trim();

    let is_hash_comment = t.starts_with('#')
        && !t.starts_with("#[")
        && !t.starts_with("#![")
        && !t.starts_with("#include")
        && !t.starts_with("#define")
        && !t.starts_with("#if")
        && !t.starts_with("#else")
        && !t.starts_with("#elif")
        && !t.starts_with("#endif")
        && !t.starts_with("#pragma");
    is_hash_comment
        || t.starts_with("//")
        || t.starts_with("/*")
        || t.starts_with('*')
        || t.starts_with("///")
        || t.starts_with("//!")
        || t.starts_with("-- ")
}

fn is_import_hit(content: &str) -> bool {

    let indent = content
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    if indent >= 4 {
        return false;
    }
    let t = content.trim();
    t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with("use ")
        || t.starts_with("#include ")
}

fn split_shell_stages_for_search(cmd: &str) -> Vec<&str> {
    let bytes = cmd.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_sq = false;
    let mut in_dq = false;
    while i < n {
        let b = bytes[i];
        if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
            i += 1;
            continue;
        }
        if in_dq {
            if b == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_dq = false;
            }
            i += 1;
            continue;
        }
        if b == b'\\' && i + 1 < n {
            i += 2;
            continue;
        }
        if b == b'\'' {
            in_sq = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_dq = true;
            i += 1;
            continue;
        }
        if b == b';' || b == b'\n' {
            let s = cmd[start..i].trim();
            if !s.is_empty() {
                out.push(s);
            }
            i += 1;
            start = i;
            continue;
        }
        if (b == b'&' && i + 1 < n && bytes[i + 1] == b'&')
            || (b == b'|' && i + 1 < n && bytes[i + 1] == b'|')
        {
            let s = cmd[start..i].trim();
            if !s.is_empty() {
                out.push(s);
            }
            i += 2;
            start = i;
            continue;
        }
        if b == b'|' {
            let s = cmd[start..i].trim();
            if !s.is_empty() {
                out.push(s);
            }
            i += 1;
            start = i;
            continue;
        }
        i += 1;
    }
    if start < n {
        let s = cmd[start..n].trim();
        if !s.is_empty() {
            out.push(s);
        }
    }
    out
}

fn tokenize_search_stage(stage: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = stage.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        while i < n && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut tok = String::new();
        while i < n && !matches!(bytes[i], b' ' | b'\t') {
            let b = bytes[i];
            if b == b'\'' {
                i += 1;
                while i < n && bytes[i] != b'\'' {
                    tok.push(bytes[i] as char);
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            } else if b == b'"' {
                i += 1;
                while i < n && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 1;
                    }
                    tok.push(bytes[i] as char);
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            } else {
                if b == b'\\' && i + 1 < n {
                    i += 1;
                }
                tok.push(bytes[i] as char);
                i += 1;
            }
        }
        if !tok.is_empty() {
            out.push(tok);
        }
    }
    out
}

fn push_ident_terms_from_pattern(pat: &str, terms: &mut Vec<String>) {
    let bytes = pat.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let s = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i - s >= 3 {
                let low = pat[s..i].to_ascii_lowercase();
                if !terms.contains(&low) {
                    terms.push(low);
                }
            }
        } else {
            i += 1;
        }
    }
}

fn extract_grep_patterns_from_cmd(cmd: &str) -> (Vec<String>, bool) {
    let mut patterns = Vec::new();
    let mut saw_any_grep_stage = false;

    for stage in split_shell_stages_for_search(cmd) {
        let toks = tokenize_search_stage(stage);
        if toks.is_empty() {
            continue;
        }

        let mut ti = 0usize;
        while ti < toks.len() {
            let t = toks[ti].as_str();
            if t == "env" || t == "xargs" || t == "command" {
                ti += 1;
                while ti < toks.len() && toks[ti].starts_with('-') {
                    ti += 1;
                }
                continue;
            }
            if t.contains('=') && !t.starts_with('-') && !t.starts_with('/') {
                ti += 1;
                continue;
            }
            break;
        }
        if ti >= toks.len() {
            continue;
        }
        let exe = toks[ti].rsplit(['/', '\\']).next().unwrap_or(toks[ti].as_str());
        let arg_start = if matches!(exe, "rg" | "grep" | "egrep" | "fgrep" | "ag") {
            ti + 1
        } else if exe == "git" && toks.get(ti + 1).map(|s| s.as_str()) == Some("grep") {
            ti + 2
        } else {
            continue;
        };
        saw_any_grep_stage = true;

        let mut is_invert = false;
        let mut is_count = false;
        let mut stage_pats: Vec<String> = Vec::new();
        let mut positional_pat: Option<String> = None;
        let mut idx = arg_start;
        while idx < toks.len() {
            let t = toks[idx].as_str();
            if t == "--" {
                if positional_pat.is_none() {
                    if let Some(p) = toks.get(idx + 1) {
                        positional_pat = Some(p.clone());
                    }
                }
                break;
            }
            if t == "-e" || t == "--regexp" {
                if let Some(p) = toks.get(idx + 1) {
                    stage_pats.push(p.clone());
                }
                idx += 2;
                continue;
            }
            if let Some(p) = t.strip_prefix("--regexp=") {
                if !p.is_empty() {
                    stage_pats.push(p.to_string());
                }
                idx += 1;
                continue;
            }
            if t == "--invert-match" {
                is_invert = true;
                idx += 1;
                continue;
            }
            if t == "--count" {
                is_count = true;
                idx += 1;
                continue;
            }
            if t.starts_with('-') && t.len() > 1 {
                if !t.starts_with("--") {
                    for b in t[1..].bytes() {
                        if b == b'v' {
                            is_invert = true;
                        } else if b == b'c' {
                            is_count = true;
                        }
                    }
                }
                if matches!(
                    t,
                    "-f" | "-g"
                        | "-t"
                        | "-A"
                        | "-B"
                        | "-C"
                        | "-m"
                        | "--glob"
                        | "--type"
                        | "--include"
                        | "--exclude"
                        | "--exclude-dir"
                        | "--max-count"
                        | "--context"
                        | "--after-context"
                        | "--before-context"
                ) {
                    idx += 2;
                    continue;
                }
                idx += 1;
                continue;
            }
            if positional_pat.is_none() {
                positional_pat = Some(t.to_string());
            }
            idx += 1;
        }
        if is_invert || is_count {
            continue;
        }
        if !stage_pats.is_empty() {
            patterns.extend(stage_pats);
        } else if let Some(p) = positional_pat {
            patterns.push(p);
        }
    }

    (patterns, saw_any_grep_stage)
}

fn extract_query_terms_from_cmd(cmd_hint: Option<&str>) -> Vec<String> {
    let cmd = match cmd_hint {
        Some(c) if !c.is_empty() => c,
        _ => return Vec::new(),
    };
    let mut terms = Vec::new();
    let (stage_pats, saw_any_grep_stage) = extract_grep_patterns_from_cmd(cmd);
    if saw_any_grep_stage {
        for pat in &stage_pats {
            push_ident_terms_from_pattern(pat, &mut terms);
        }
        return terms;
    }

    for q in ['\'', '"'] {
        if let Some(s) = cmd.find(q) {
            if let Some(e) = cmd[s + 1..].find(q) {
                let candidate = &cmd[s + 1..s + 1 + e];
                if !candidate.is_empty() {
                    push_ident_terms_from_pattern(candidate, &mut terms);
                    break;
                }
            }
        }
    }
    terms
}

#[inline]
fn is_comment_annotation_term(term_low: &str) -> bool {
    matches!(
        term_low,
        "bug"
            | "bugs"
            | "fixme"
            | "todo"
            | "todos"
            | "hack"
            | "xxx"
            | "note"
            | "notes"
            | "warn"
            | "warning"
            | "security"
            | "invariant"
            | "deprecated"
            | "workaround"
            | "comment"
            | "comments"
            | "concurrently"
    )
}

fn cmd_targets_comments(cmd_hint: Option<&str>, query_terms: &[String]) -> bool {
    if query_terms.iter().any(|t| is_comment_annotation_term(t)) {
        return true;
    }
    let Some(cmd) = cmd_hint else {
        return false;
    };
    let (pats, saw) = extract_grep_patterns_from_cmd(cmd);
    if saw {
        for p in &pats {
            if p.contains("//") || p.contains("/*") || p.contains("-- ") || p.starts_with("# ") {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_critical_comment_annotation(content: &str) -> bool {
    let t = content.trim();
    t.contains("BUG:")
        || t.contains("BUG ")
        || t.contains("FIXME")
        || t.contains("SECURITY:")
        || t.contains("SECURITY ")
        || t.contains("XXX:")
        || t.contains("HACK:")
        || t.contains("TODO:")
}

fn detect_sequential_numbered_code_lines(lines: &[&str]) -> Vec<bool> {
    let n = lines.len();
    let mut seq = vec![false; n];
    if n < 8 {
        return seq;
    }
    fn parse_num_prefix(line: &str) -> Option<(usize, &str)> {
        let b = line.as_bytes();
        let d = b.iter().take_while(|c| c.is_ascii_digit()).count();
        if (1..=7).contains(&d) && b.get(d) == Some(&b':') {
            let num = line[..d].parse::<usize>().ok()?;
            Some((num, &line[d + 1..]))
        } else {
            None
        }
    }

    let mut i = 0usize;
    while i < n {
        let Some((start_num, first_rest)) = parse_num_prefix(lines[i]) else {
            i += 1;
            continue;
        };
        let mut expected = start_num.saturating_add(1);
        let mut j = i + 1;
        let mut has_structural_code_line = first_rest.trim().is_empty()
            || matches!(first_rest.trim(), "{" | "}" | "};" | ");");
        while j < n {
            if let Some((num, rest)) = parse_num_prefix(lines[j]) {
                if num == expected {
                    let rt = rest.trim();
                    if rt.is_empty() || matches!(rt, "{" | "}" | "};" | ");") {
                        has_structural_code_line = true;
                    }
                    expected = expected.saturating_add(1);
                    j += 1;
                    continue;
                }
            }
            break;
        }
        let run_len = j - i;
        if run_len >= 8 && run_len <= 160 && (start_num <= 5 || has_structural_code_line) {
            for flag in &mut seq[i..j] {
                *flag = true;
            }
        }
        i = j;
    }
    seq
}

#[inline]
fn is_sql_diagnostic_other_line(line: &str) -> bool {
    let t = line.trim();
    if t.matches(" | ").count() >= 2 {
        return true;
    }
    if t.starts_with("-- ===")
        || t.starts_with("-- NOTE:")
        || t.starts_with("-- CREATE INDEX")
        || t.starts_with("-- Host:")
        || t.starts_with("-- PostgreSQL")
    {
        return true;
    }
    if t.len() >= 10
        && (t.contains("-+-") || t.contains("---+---"))
        && t.bytes().all(|b| matches!(b, b'-' | b'+' | b'|' | b'=' | b' '))
    {
        return true;
    }
    false
}

fn line_matches_only_query_terms_buf(
    line: &str,
    query_terms: &[String],
    doc_focus: &crate::session::DocFocus,
    lower_buf: &mut String,
    clean_buf: &mut String,
) -> bool {
    if query_terms.is_empty() {
        return false;
    }
    to_lower_reuse(line, lower_buf);
    clean_buf.clear();
    clean_buf.push_str(lower_buf);
    for qt in query_terms {
        if qt.len() >= 3 && clean_buf.contains(qt.as_str()) {
            lower_buf.clear();
            let mut rest = clean_buf.as_str();
            while let Some(pos) = rest.find(qt.as_str()) {
                lower_buf.push_str(&rest[..pos]);
                lower_buf.push(' ');
                rest = &rest[pos + qt.len()..];
            }
            lower_buf.push_str(rest);
            std::mem::swap(lower_buf, clean_buf);
        }
    }
    let h = doc_focus.score_text(clean_buf);
    !(h.has_rare_exact_t3 || h.has_rare_t2_or_t3)
}

#[inline]
fn digit_collapse_line_hash(s: &str) -> u64 {
    let bytes = s.trim().as_bytes();
    let max_len = bytes.len().min(256);
    let mut h: u64 = 0xcbf29ce484222325;
    let mut in_digits = false;
    let mut in_ws = false;
    for &b in &bytes[..max_len] {
        if b.is_ascii_digit() {
            in_ws = false;
            if !in_digits {
                h ^= b'#' as u64;
                h = h.wrapping_mul(0x100000001b3);
                in_digits = true;
            }
        } else if b.is_ascii_whitespace() {
            in_digits = false;
            if !in_ws {
                h ^= b' ' as u64;
                h = h.wrapping_mul(0x100000001b3);
                in_ws = true;
            }
        } else {
            in_digits = false;
            in_ws = false;
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

struct SearchEntry<'a> {
    orig_idx: usize,
    file: &'a str,
    line: &'a str,
    content_hash: u64,
    exact_hash: u64,
    is_pin: bool,
    is_heading: bool,
    is_ctx: bool,
    is_primary_def: bool,
    is_def: bool,
    is_err_hit: bool,
    is_focus: bool,
    has_secondary_focus: bool,
    is_mk_shield: bool,
    is_test_doc: bool,
    sal_prob: f32,
    score: f32,
}

#[allow(dead_code)]
pub fn filter_grep_output(raw: &str, session: &mut Session, model: &SalienceModel) -> String {
    filter_grep_output_with_cmd(raw, None, session, model)
}

pub fn filter_grep_output_with_cmd(
    raw: &str,
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_grep_output_with_cmd_and_query(raw, cmd_hint, session, model, None)
}

pub fn filter_grep_output_with_cmd_and_query(
    raw: &str,
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&crate::query::CompiledQuery>,
) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    let n = lines.len();
    if n <= 36 && raw.len() <= 3200 {
        return raw.to_string();
    }

    let pins = compute_safety_pins(&lines, PinMode::Search);

    let has_any_pin = pins.iter().any(|&p| p);
    let search_key = format!("search:{:016x}", fnv1a64(cmd_hint.unwrap_or("").as_bytes()));
    let raw_hash = fnv1a64(raw.as_bytes());
    if !has_any_pin && raw.len() > 2400 {
        if let Some(prev) = session.seen_files.get(&search_key).cloned() {
            if prev.hash == raw_hash && session.turn.saturating_sub(prev.turn) <= 6 {
                return format_marker(
                    &prev.handle,
                    n,
                    &format!("unchanged search, seen turn {}", prev.turn),
                );
            }
        }
        let _ = session.record_seen_file(&search_key, raw, 1, n, n, false);
    }

    let doc_focus = session.build_doc_focus(&lines);
    let query_terms = extract_query_terms_from_cmd(cmd_hint);
    let cmd_low = cmd_hint.unwrap_or("").to_ascii_lowercase();
    let searching_imports =
        cmd_low.contains("import") || cmd_low.contains("use ") || cmd_low.contains("from ");
    let searching_attrs = cmd_low.contains("#[") || cmd_low.contains("#\\[");
    let searching_comments = cmd_targets_comments(cmd_hint, &query_terms);
    let is_heading_format = looks_like_rg_heading(&lines);
    let seq_numbered_code = if is_heading_format {
        vec![false; n]
    } else {
        detect_sequential_numbered_code_lines(&lines)
    };

    let mut noise_lines: Vec<&str> = Vec::new();
    let mut comment_lines: Vec<&str> = Vec::new();
    let mut import_lines: Vec<&str> = Vec::new();

    let mut raw_entries: Vec<(usize, &str, &str, &str, bool, bool)> = Vec::new();
    let mut lower_buf = String::with_capacity(256);
    let mut clean_buf = String::with_capacity(256);

    let mut parsed_non_noise: Vec<(usize, Option<(&str, &str, bool)>, bool, bool)> =
        Vec::with_capacity(n);
    let mut non_comment_count = 0usize;
    let mut comment_count = 0usize;
    let mut last_file_noise: (&str, bool) = ("", false);
    let mut cur_heading: Option<&str> = None;

    for (idx, &line) in lines.iter().enumerate() {
        if is_heading_format && line.is_empty() {
            cur_heading = None;
            continue;
        }
        let mut parsed = parse_grep_line_ext(line);
        let mut is_heading = false;
        if is_heading_format {
            if parsed.is_none() && is_heading_file_line(line) {
                let next_is_lno = lines
                    .get(idx + 1)
                    .and_then(|nl| parse_grep_line_ext(nl))
                    .map_or(false, |(f, _, _)| f == "<file>");
                if next_is_lno {
                    cur_heading = Some(line);
                    is_heading = true;
                }
            } else if let Some((f, c, is_ctx)) = parsed {
                if f == "<file>" {
                    if let Some(hf) = cur_heading {
                        parsed = Some((hf, c, is_ctx));
                    }
                }
            }
        }

        let effective_file = if is_heading {
            Some(line)
        } else {
            parsed.map(|(f, _, _)| f)
        };
        let is_noise = if pins[idx] {
            false
        } else if let Some(f) = effective_file {
            if f == last_file_noise.0 {
                last_file_noise.1
            } else {
                let res = is_noise_path_lower(to_lower_reuse(f, &mut lower_buf));
                last_file_noise = (f, res);
                res
            }
        } else {
            is_noise_path_lower(to_lower_reuse(line, &mut lower_buf))
        };
        if is_noise {
            noise_lines.push(line);
            continue;
        }
        let is_comm = !is_heading && parsed.map_or(false, |(_, content, _)| is_comment_only_hit(content));
        if !is_heading && parsed.is_some() {
            if is_comm {
                comment_count += 1;
            } else {
                non_comment_count += 1;
            }
        }
        parsed_non_noise.push((idx, parsed, is_comm, is_heading));
    }

    let comment_dominated = comment_count >= 16 && non_comment_count >= 1;
    let fold_comments = !searching_comments && (non_comment_count >= 10 || comment_dominated);
    let fold_imports = non_comment_count >= 18 && !searching_imports;
    let mut kept_first_comment_exemplar = false;

    for (idx, parsed, is_comm, is_heading) in parsed_non_noise {
        let line = lines[idx];
        if is_heading {
            raw_entries.push((idx, line, "", line, false, true));
            continue;
        }
        if let Some((p, content, is_ctx)) = parsed {
            if fold_comments
                && !pins[idx]
                && !seq_numbered_code[idx]
                && is_comm
                && !is_critical_comment_annotation(content)
                && !doc_focus.score_text(line).has_rare_exact_t3
            {
                if comment_dominated && !kept_first_comment_exemplar {
                    kept_first_comment_exemplar = true;
                    raw_entries.push((idx, p, content, line, is_ctx, false));
                    continue;
                }
                comment_lines.push(line);
                continue;
            }
            if fold_imports
                && !pins[idx]
                && !seq_numbered_code[idx]
                && is_import_hit(content)
                && !doc_focus.score_text(line).has_rare_exact_t3
            {
                import_lines.push(line);
                continue;
            }
            raw_entries.push((idx, p, content, line, is_ctx, false));
        } else {
            raw_entries.push((idx, "<other>", line, line, false, false));
        }
    }

    let total = raw_entries.iter().filter(|e| !e.5).count();
    if total == 0 {
        let mut out = Vec::new();
        flush_bucket(&mut out, import_lines, "import matches", session);
        flush_bucket(&mut out, comment_lines, "comment matches", session);
        flush_bucket(&mut out, noise_lines, "vendor/build/lock matches", session);
        return out.join("\n");
    }

    let mut path_focused_count = 0usize;
    let mut test_doc_count = 0usize;
    let mut any_err_cnt = 0usize;
    let mut runtime_err_cnt = 0usize;
    let mut unique_files: HashSet<&str> = HashSet::new();
    let track_dups = total > 40;
    let mut dup_counts: HashMap<u64, u32> = if track_dups {
        HashMap::with_capacity(total.min(512))
    } else {
        HashMap::new()
    };
    let mut exact_dup_counts: HashMap<u64, u32> = if track_dups {
        HashMap::with_capacity(total.min(512))
    } else {
        HashMap::new()
    };
    let mut per_file_tpl_counts: HashMap<(&str, u64), u32> = if track_dups {
        HashMap::with_capacity(total.min(512))
    } else {
        HashMap::new()
    };
    let mut last_td_file: (&str, bool) = ("", false);

    for &(_, file, content, _, is_ctx, is_heading) in &raw_entries {
        if is_heading {
            continue;
        }
        unique_files.insert(file);
        if file != "<file>" && file != "<other>" {
            if doc_focus.score_path(file) >= 2.0 {
                path_focused_count += 1;
            }
            let td = if file == last_td_file.0 {
                last_td_file.1
            } else {
                let v = is_test_or_doc_path_lower(to_lower_reuse(file, &mut lower_buf));
                last_td_file = (file, v);
                v
            };
            if td {
                test_doc_count += 1;
            }
        }
        if !is_ctx {
            let r_err = is_runtime_error_hit(content);
            if r_err {
                runtime_err_cnt += 1;
                any_err_cnt += 1;
            } else if is_passive_error_hit(content) {
                any_err_cnt += 1;
            }
        }
        if track_dups {
            let trimmed = content.trim();
            let th = digit_collapse_line_hash(trimmed);
            *dup_counts.entry(th).or_insert(0) += 1;
            *per_file_tpl_counts.entry((file, th)).or_insert(0) += 1;
            let eh = fnv1a64(trimmed.as_bytes());
            *exact_dup_counts.entry(eh).or_insert(0) += 1;
        }
    }
    let mut tpl_max_per_file: HashMap<u64, u32> = if track_dups {
        HashMap::with_capacity(dup_counts.len())
    } else {
        HashMap::new()
    };
    for ((_, th), cnt) in per_file_tpl_counts {
        let e = tpl_max_per_file.entry(th).or_insert(0);
        if cnt > *e {
            *e = cnt;
        }
    }

    let path_focus_ubiquitous = path_focused_count * 2 > total;
    let all_test_search = total > 0 && test_doc_count * 100 >= total * 70;
    let non_test_count = total.saturating_sub(test_doc_count);
    let any_err_ubiquitous = total > 0 && any_err_cnt * 100 > total * 35;
    let runtime_err_ubiquitous = total > 0 && runtime_err_cnt * 100 > total * 35;

    let use_model = model.loaded && total > 38;
    let (mk_pin_thresh, mk_boost_thresh) = if model.is_v6() {

        (0.92f32, 0.74f32)
    } else {
        (0.86f32, 0.62f32)
    };
    let dual_pred: Option<DualPred> = if use_model {
        let entry_lines: Vec<&str> = raw_entries.iter().map(|e| e.3).collect();
        let q_slice: [&str; 1];
        let qctx_raw: &[&str] = match query {
            Some(q) if !q.raw_context.is_empty() => {
                q_slice = [q.raw_context.as_str()];
                &q_slice
            }
            _ => &[],
        };
        Some(model.predict_doc_dual_with_context(
            &entry_lines,
            "search",
            &doc_focus,
            Some(&doc_focus),
            None,
            cmd_hint,
            qctx_raw,
        ))
    } else {
        None
    };

    let raw_entries_len = raw_entries.len();
    let mut entries: Vec<SearchEntry> = Vec::with_capacity(raw_entries_len);
    let mut last_file_meta: (&str, bool, f32) = ("", false, 0.0);
    let mut seen_sev_templates: HashMap<u64, usize> = HashMap::new();

    for (pos, (orig_idx, file, content, line, is_ctx, is_heading)) in
        raw_entries.into_iter().enumerate()
    {
        if is_heading {
            entries.push(SearchEntry {
                orig_idx,
                file,
                line,
                content_hash: 0,
                exact_hash: 0,
                is_pin: false,
                is_heading: true,
                is_ctx: false,
                is_primary_def: false,
                is_def: false,
                is_err_hit: false,
                is_focus: false,
                has_secondary_focus: false,
                is_mk_shield: false,
                is_test_doc: false,
                sal_prob: 0.0,
                score: -1000.0,
            });
            continue;
        }

        let is_unique_log_sev = !is_ctx
            && is_log_severity_line(line)
            && !is_prompt_injection_line(content.trim())
            && {
                let tpl = crate::log_cluster::line_template_hash(line);
                let cnt = seen_sev_templates.entry(tpl).or_insert(0);
                *cnt += 1;
                *cnt == 1 && seen_sev_templates.len() <= 32
            };
        let (content_hash, exact_hash) = if track_dups {
            let trimmed = content.trim();
            (digit_collapse_line_hash(trimmed), fnv1a64(trimmed.as_bytes()))
        } else {
            (0, 0)
        };
        let is_seq_code_line =
            seq_numbered_code[orig_idx] && !is_prompt_injection_line(content.trim());
        let is_targeted_comment_hit = !is_ctx
            && !is_prompt_injection_line(content.trim())
            && is_comment_only_hit(content)
            && ((searching_comments && comment_count <= 32)
                || (is_critical_comment_annotation(content) && comment_count <= 24));
        let is_rare_sql_diag_other = file == "<other>"
            && is_sql_diagnostic_other_line(line)
            && !is_prompt_injection_line(line.trim())
            && dup_counts.get(&content_hash).copied().unwrap_or(1) < 5;
        let is_section_banner = file == "<other>"
            && line.starts_with("== ")
            && line.len() <= 140
            && !is_prompt_injection_line(line);
        let is_pin = pins[orig_idx]
            || is_unique_log_sev
            || is_section_banner
            || is_seq_code_line
            || is_targeted_comment_hit
            || is_rare_sql_diag_other;
        let is_def = !is_ctx && is_definition_hit(content);
        let is_primary_def = is_def
            && (is_query_named_def(content, &query_terms, &mut lower_buf)
                || extract_decl_ident(content).map_or(false, |id| {
                    doc_focus.has_exact_def_name(fnv1a64(
                        to_lower_reuse(id, &mut lower_buf).as_bytes(),
                    ))
                }));
        let fhit = doc_focus.score_text(line);
        let (is_test_doc, pscore) = if file == "<file>" || file == "<other>" {
            (false, 0.0)
        } else if file == last_file_meta.0 {
            (last_file_meta.1, last_file_meta.2)
        } else {
            let td = is_test_or_doc_path_lower(to_lower_reuse(file, &mut lower_buf));
            let ps = if !path_focus_ubiquitous {
                doc_focus.score_path(file)
            } else {
                0.0
            };
            last_file_meta = (file, td, ps);
            (td, ps)
        };

        let mut score = 0.0f32;
        if is_pin {
            score += 100.0;
        }
        if is_primary_def {
            score += 18.0;
        } else if is_def {
            score += 8.0;
        }
        if is_ctx {
            score -= 2.5;
        } else if !is_def {

            let ct = content.trim();
            if ct.starts_with("self,")
                || ct.starts_with("&self,")
                || ct.starts_with("&mut self,")
                || (ct.contains(": ") && (ct.ends_with("):") || ct.contains(") -> ")))
            {
                score += 4.0;
            }
        }

        let is_runtime_err = !is_ctx && !runtime_err_ubiquitous && is_runtime_error_hit(content);
        let is_passive_err =
            !is_ctx && !any_err_ubiquitous && !is_runtime_err && is_passive_error_hit(content);
        let is_err_hit = is_runtime_err || is_passive_err;
        if is_runtime_err {
            score += 10.0;
        } else if is_passive_err {
            score += 8.0;
        }
        if searching_attrs && content.contains("#[") {
            score += 9.0;
        }

        let has_secondary_focus = (fhit.has_rare_exact_t3 || fhit.has_rare_t2_or_t3)
            && !line_matches_only_query_terms_buf(
                line,
                &query_terms,
                &doc_focus,
                &mut lower_buf,
                &mut clean_buf,
            );
        if has_secondary_focus && fhit.has_rare_exact_t3 {
            score += 12.0;
        } else if has_secondary_focus {
            score += 8.0;
        } else if fhit.score >= 2.0 {
            score += (fhit.score * 1.1).min(5.0);
        }
        score += (pscore * 2.0).min(8.0);

        if file != "<file>" && file != "<other>" && !all_test_search {
            if is_test_doc {
                score -= 2.0;
            } else {
                score += 2.0;
            }
        }

        let is_sf_rep_boilerplate = unique_files.len() <= 1
            && track_dups
            && !is_pin
            && !is_err_hit
            && !has_secondary_focus
            && dup_counts.get(&content_hash).copied().unwrap_or(0) >= 8
            && tpl_max_per_file.get(&content_hash).copied().unwrap_or(0) >= 5;
        let mut sal_prob = 0.5f32;
        let mut is_mk_shield = false;
        if let Some(ref dual) = dual_pred {
            let p_sal = dual.sal[pos];
            let p_mk = dual.mk[pos];
            sal_prob = p_sal;
            if !is_pin && !is_prompt_injection_line(content.trim()) {
                if !is_sf_rep_boilerplate {
                    score += p_sal * 6.5;
                }
                if p_mk >= mk_boost_thresh {
                    score += (p_mk - mk_boost_thresh) * 5.0;
                }
                if !is_ctx && p_mk >= mk_pin_thresh {
                    is_mk_shield = true;
                }
            }
        }

        let is_focus = !is_ctx && (has_secondary_focus || pscore >= 2.5);
        entries.push(SearchEntry {
            orig_idx,
            file,
            line,
            content_hash,
            exact_hash,
            is_pin,
            is_heading: false,
            is_ctx,
            is_primary_def,
            is_def,
            is_err_hit,
            is_focus,
            has_secondary_focus,
            is_mk_shield,
            is_test_doc,
            sal_prob,
            score,
        });
    }

    let is_single_file = unique_files.len() <= 1;
    let max_per_file = if is_single_file {
        if total > 100 {
            14
        } else if total > 50 {
            18
        } else {
            22
        }
    } else if total > 100 {
        2
    } else if total > 40 {
        3
    } else {
        4
    };
    let global_cap = if total > 180 {
        24
    } else if total > 100 {
        28
    } else if total > 50 {
        34
    } else {
        38
    };
    let focus_per_file_cap = if is_single_file {
        max_per_file + 2
    } else {
        (max_per_file * 2).max(6)
    };
    let focus_global_cap = global_cap + 10;
    let max_search_bytes: usize = 4200;

    if let Some(q) = query.filter(|q| q.has_rich_query && q.is_nl_query) {
        let entry_texts: Vec<&str> = entries.iter().map(|e| e.line).collect();
        let qs = crate::query::QueryScores::compute(&entry_texts, q);
        if qs.has_rich_query && qs.query_found_count > 0 {
            for (idx, e) in entries.iter_mut().enumerate() {
                if !e.is_heading {
                    e.score += 0.35 * qs.bm25_norm[idx]
                        + 0.25 * qs.sub_bm25_norm[idx]
                        + 0.60 * qs.sole_witness[idx];
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..entries.len())
        .filter(|&i| !entries[i].is_heading)
        .collect();
    crate::session::heapsort_by(&mut order, |&a, &b| {
        entries[b]
            .score
            .partial_cmp(&entries[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| entries[a].orig_idx.cmp(&entries[b].orig_idx))
    });

    let mut selected = vec![false; entries.len()];
    let mut per_file_kept: HashMap<&str, usize> = HashMap::with_capacity(unique_files.len().min(64));
    let mut kept_files_order: Vec<&str> = Vec::with_capacity(16);
    let mut dup_kept: HashMap<u64, usize> = HashMap::new();
    let mut total_kept = 0usize;
    let mut bytes_kept = 0usize;
    let mut defs_kept = 0usize;
    let mut primary_defs_kept = 0usize;
    let mut errs_kept = 0usize;
    let mut mk_shield_kept = 0usize;
    let mut test_docs_kept = 0usize;

    macro_rules! pick {
        ($idx:expr) => {{
            let i = $idx;
            let e = &entries[i];
            selected[i] = true;
            let fk = per_file_kept.entry(e.file).or_insert(0);
            if *fk == 0 {
                kept_files_order.push(e.file);
            }
            *fk += 1;
            total_kept += 1;
            if !e.is_pin {
                bytes_kept += e.line.len().min(200) + 1;
            }
            if e.is_def {
                defs_kept += 1;
            }
            if e.is_primary_def {
                primary_defs_kept += 1;
            }
            let _ = primary_defs_kept;
            if e.is_err_hit {
                errs_kept += 1;
            }
            if e.is_mk_shield {
                mk_shield_kept += 1;
            }
            if e.is_test_doc {
                test_docs_kept += 1;
            }
            if track_dups && e.content_hash != 0 {
                *dup_kept.entry(e.content_hash).or_insert(0) += 1;
            }
        }};
    }

    let is_boilerplate_def_tpl = |e: &SearchEntry<'_>, kept_map: &HashMap<u64, usize>| -> bool {
        track_dups
            && !e.is_pin
            && !e.is_err_hit
            && !e.has_secondary_focus
            && dup_counts.get(&e.content_hash).copied().unwrap_or(0) >= 8
            && tpl_max_per_file.get(&e.content_hash).copied().unwrap_or(0) >= 5
            && kept_map.get(&e.content_hash).copied().unwrap_or(0) >= 2
    };

    for &idx in &order {
        if entries[idx].is_pin {
            pick!(idx);
        }
    }

    for &idx in &order {
        if selected[idx] {
            continue;
        }
        let e = &entries[idx];
        if !e.is_primary_def {
            continue;
        }
        if primary_defs_kept >= 20 {
            break;
        }
        if is_boilerplate_def_tpl(e, &dup_kept) {
            continue;
        }
        let fk = per_file_kept.get(e.file).copied().unwrap_or(0);
        if fk < 12 {
            pick!(idx);
        }
    }

    if !is_single_file {
        let mut diverse_files = 0usize;
        for &idx in &order {
            if diverse_files >= 14 || total_kept >= global_cap {
                break;
            }
            if selected[idx] {
                continue;
            }
            let e = &entries[idx];
            if total > 50 && e.is_ctx {
                continue;
            }
            if e.file == "<file>" || e.file == "<other>" {
                continue;
            }
            if e.is_test_doc && !all_test_search {
                continue;
            }
            if per_file_kept.get(e.file).copied().unwrap_or(0) > 0 {
                continue;
            }
            if is_boilerplate_def_tpl(e, &dup_kept) {
                continue;
            }
            if track_dups
                && !e.is_pin
                && !e.is_primary_def
                && !e.is_def
                && !e.is_err_hit
                && !e.has_secondary_focus
                && dup_kept.get(&e.content_hash).copied().unwrap_or(0) >= 2
            {
                let tpl_cnt = dup_counts.get(&e.content_hash).copied().unwrap_or(0);
                let exact_cnt = exact_dup_counts.get(&e.exact_hash).copied().unwrap_or(0);
                let max_pf = tpl_max_per_file.get(&e.content_hash).copied().unwrap_or(0);
                if tpl_cnt >= 5 && (exact_cnt >= 5 || tpl_cnt >= 12 || max_pf >= 2) {
                    continue;
                }
            }
            let exempt_bytes = (e.is_def && defs_kept < 12)
                || (e.is_err_hit && errs_kept < 6)
                || (e.is_focus && total_kept < 24);
            if !exempt_bytes && total_kept >= 12 && bytes_kept >= max_search_bytes {
                continue;
            }
            pick!(idx);
            diverse_files += 1;
        }
    }

    let cap_test_docs_globally = !all_test_search && non_test_count >= 15 && total > 80;
    for &idx in &order {
        if selected[idx] {
            continue;
        }
        let e = &entries[idx];
        if total > 50 && e.is_ctx {
            continue;
        }
        if is_boilerplate_def_tpl(e, &dup_kept) {
            continue;
        }
        if track_dups
            && !e.is_pin
            && !e.is_primary_def
            && !e.is_def
            && !e.is_err_hit
            && !e.has_secondary_focus
            && dup_counts.get(&e.content_hash).copied().unwrap_or(0) >= 5
            && dup_kept.get(&e.content_hash).copied().unwrap_or(0) >= 2
        {
            continue;
        }
        if cap_test_docs_globally && e.is_test_doc && test_docs_kept >= 4 {
            continue;
        }
        let exempt_bytes = (e.is_def && defs_kept < 12)
            || (e.is_err_hit && errs_kept < 6)
            || (e.is_mk_shield && model.is_v6() && mk_shield_kept < 3)
            || (e.is_focus && total_kept < 24);
        if !exempt_bytes && total_kept >= 12 && bytes_kept >= max_search_bytes {
            continue;
        }

        if use_model
            && total > 120
            && total_kept >= 14
            && !e.is_def
            && !e.is_primary_def
            && !e.is_err_hit
            && !e.is_focus
            && !e.is_mk_shield
            && e.sal_prob < 0.08
        {
            continue;
        }
        let file_cap = if !is_single_file && e.is_test_doc && !all_test_search {
            if total > 80 { 1 } else { 2 }
        } else {
            max_per_file
        };
        let fk = per_file_kept.get(e.file).copied().unwrap_or(0);
        if fk >= file_cap {
            if !(e.is_def && fk < focus_per_file_cap)
                && !(e.is_focus && fk < focus_per_file_cap)
                && !(e.is_err_hit && fk < 4)
                && !(e.is_mk_shield && mk_shield_kept < 2 && fk < focus_per_file_cap)
            {
                continue;
            }
        }
        if total_kept >= global_cap {
            let allow_def = e.is_def && defs_kept < 16 && total_kept < focus_global_cap;
            let allow_focus = e.is_focus && total_kept < focus_global_cap;
            let allow_err = e.is_err_hit && errs_kept < 10 && total_kept < focus_global_cap;
            let allow_mk =
                e.is_mk_shield && model.is_v6() && mk_shield_kept < 3 && total_kept < focus_global_cap;
            if !allow_def && !allow_focus && !allow_err && !allow_mk {
                continue;
            }
        }
        pick!(idx);
    }

    if is_heading_format {
        let mut files_with_kept: HashSet<&str> = HashSet::new();
        for (i, e) in entries.iter().enumerate() {
            if selected[i] && !e.is_heading {
                files_with_kept.insert(e.file);
            }
        }
        for (i, e) in entries.iter().enumerate() {
            if e.is_heading && files_with_kept.contains(e.file) {
                selected[i] = true;
            }
        }
    }

    let mut out: Vec<String> = Vec::with_capacity(total_kept + 16);
    let mut pending_unselected: Vec<(&str, &str)> = Vec::new();

    let flush_unselected =
        |out: &mut Vec<String>, buf: &mut Vec<(&str, &str)>, session: &mut Session| {
            if buf.is_empty() {
                return;
            }
            let cnt = buf.len();
            let span_bytes: usize = buf.iter().map(|(_, l)| l.len() + 1).sum();
            if cnt < 3 || (cnt < 4 && span_bytes < 140) {
                for &(_, l) in buf.iter() {
                    out.push(l.to_string());
                }
            } else {
                let first_f = buf[0].0;
                let same_file = buf.iter().all(|&(f, _)| f == first_f);
                let detail = if same_file && first_f != "<file>" && first_f != "<other>" {
                    format!("matches in {}", first_f)
                } else {
                    let mut uniq_seen: HashSet<&str> = HashSet::with_capacity(buf.len().min(64));
                    let mut first_two: [&str; 2] = ["", ""];
                    let mut uniq_count = 0usize;
                    for &(f, _) in buf.iter() {
                        if f != "<file>" && f != "<other>" && uniq_seen.insert(f) {
                            if uniq_count < 2 {
                                first_two[uniq_count] = f;
                            }
                            uniq_count += 1;
                        }
                    }
                    if uniq_count == 0 {
                        "search matches".to_string()
                    } else if uniq_count == 1 {
                        let f0 = first_two[0].rsplit(['/', '\\']).next().unwrap_or(first_two[0]);
                        format!("in {}", f0)
                    } else if uniq_count == 2 {
                        let f0 = first_two[0].rsplit(['/', '\\']).next().unwrap_or(first_two[0]);
                        let f1 = first_two[1].rsplit(['/', '\\']).next().unwrap_or(first_two[1]);
                        format!("in {}, {}", f0, f1)
                    } else {
                        let f0 = first_two[0].rsplit(['/', '\\']).next().unwrap_or(first_two[0]);
                        let f1 = first_two[1].rsplit(['/', '\\']).next().unwrap_or(first_two[1]);
                        format!("in {}, {} +{} files", f0, f1, uniq_count - 2)
                    }
                };
                let wm = session.pending_blob_watermark();
                let saved_nh = session.next_handle;
                let raw_span = join_pair_lines(buf);
                let h = session.store_blob(&raw_span);
                let marker = format_marker(&h, cnt, &detail);
                let omitted_bytes = span_bytes.saturating_sub(1);
                if marker.len() < omitted_bytes {
                    out.push(marker);
                } else {
                    let bare = format_marker(&h, cnt, "");
                    if bare.len() < omitted_bytes {
                        out.push(bare);
                    } else {
                        session.truncate_pending_blobs(wm, saved_nh);
                        for &(_, l) in buf.iter() {
                            out.push(l.to_string());
                        }
                    }
                }
            }
            buf.clear();
        };

    let mut i = 0;
    while i < entries.len() {
        let f = entries[i].file;
        let f_start = i;
        while i < entries.len() && entries[i].file == f {
            i += 1;
        }
        let f_end = i;

        if f == "<file>" || f == "<other>" {

            flush_unselected(&mut out, &mut pending_unselected, session);
            let mut k = f_start;
            while k < f_end {
                if selected[k] {
                    out.push(entries[k].line.to_string());
                    k += 1;
                } else {
                    let s = k;
                    while k < f_end && !selected[k] {
                        k += 1;
                    }
                    let cnt = k - s;
                    let span_bytes: usize = entries[s..k].iter().map(|e| e.line.len() + 1).sum();
                    if cnt < 4 || span_bytes < 160 {
                        for e in &entries[s..k] {
                            out.push(e.line.to_string());
                        }
                    } else {
                        let raw_span = join_entry_lines(&entries[s..k]);
                        let h = session.store_blob(&raw_span);
                        out.push(format_marker(&h, cnt, "search matches"));
                    }
                }
            }
            continue;
        }

        let any_selected = (f_start..f_end).any(|k| selected[k]);
        if !any_selected {

            if (f_start..f_end).any(|k| !entries[k].is_heading) {
                for e in &entries[f_start..f_end] {
                    pending_unselected.push((e.file, e.line));
                }
            }
            continue;
        }

        flush_unselected(&mut out, &mut pending_unselected, session);

        let mut folded_lines: Vec<&str> = Vec::new();
        let mut folded_bytes = 0usize;
        for k in f_start..f_end {
            if !selected[k] {
                folded_lines.push(entries[k].line);
                folded_bytes += entries[k].line.len() + 1;
            }
        }
        let all_folded_heavy_dup = track_dups
            && !folded_lines.is_empty()
            && (f_start..f_end)
                .filter(|&k| !selected[k])
                .all(|k| dup_counts.get(&entries[k].content_hash).copied().unwrap_or(0) >= 12);
        if (folded_lines.len() < 3 && !(all_folded_heavy_dup && folded_lines.len() >= 2 && folded_bytes >= 110))
            || folded_bytes < 110
            || (!all_folded_heavy_dup && folded_bytes < 140)
        {
            let next_file_all_folded = f_end < entries.len() && {
                let nf = entries[f_end].file;
                if nf == "<file>" || nf == "<other>" {
                    false
                } else {
                    let mut ne = f_end;
                    let mut any_sel = false;
                    while ne < entries.len() && entries[ne].file == nf {
                        if selected[ne] {
                            any_sel = true;
                        }
                        ne += 1;
                    }
                    !any_sel
                }
            };
            if next_file_all_folded && !folded_lines.is_empty() {
                for k in f_start..f_end {
                    if selected[k] {
                        out.push(entries[k].line.to_string());
                    }
                }
                for fl in folded_lines {
                    pending_unselected.push((f, fl));
                }
            } else {

                for e in &entries[f_start..f_end] {
                    out.push(e.line.to_string());
                }
            }
        } else {
            for k in f_start..f_end {
                if selected[k] {
                    out.push(entries[k].line.to_string());
                }
            }
            let h = session.store_folded_lines(&folded_lines, None, 0, folded_lines.len());
            out.push(format_marker(
                &h,
                folded_lines.len(),
                &format!("other matches in {}", f),
            ));
        }
    }
    flush_unselected(&mut out, &mut pending_unselected, session);

    flush_bucket(&mut out, import_lines, "import matches", session);
    flush_bucket(&mut out, comment_lines, "comment matches", session);
    flush_bucket(&mut out, noise_lines, "vendor/build/lock matches", session);

    if !query_terms.is_empty() {
        session.boost_focus_terms(&query_terms, 1.6);
    }
    let mut seeded_files = 0usize;
    for &f in &kept_files_order {
        if seeded_files >= 3 {
            break;
        }
        if f != "<file>" && f != "<other>" && !is_test_or_doc_path(f) {
            session.boost_focus_from_text(f, 1.1);
            seeded_files += 1;
        }
    }

    let joined = out.join("\n");
    crate::code_fold::fold_giant_lines_in_text(&joined, &doc_focus, session).unwrap_or(joined)
}

fn join_entry_lines(slice: &[SearchEntry<'_>]) -> String {
    let cap: usize = slice.iter().map(|e| e.line.len() + 1).sum();
    let mut s = String::with_capacity(cap);
    for e in slice {
        s.push_str(e.line);
        s.push('\n');
    }
    s
}

fn join_pair_lines(slice: &[(&str, &str)]) -> String {
    let cap: usize = slice.iter().map(|(_, l)| l.len() + 1).sum();
    let mut s = String::with_capacity(cap);
    for &(_, l) in slice {
        s.push_str(l);
        s.push('\n');
    }
    s
}

fn flush_bucket(out: &mut Vec<String>, lines: Vec<&str>, label: &str, session: &mut Session) {
    if lines.is_empty() {
        return;
    }
    if lines.len() >= 3 {
        let h = session.store_folded_lines(&lines, None, 0, lines.len());
        out.push(format_marker(&h, lines.len(), label));
    } else {
        for l in lines {
            out.push(l.to_string());
        }
    }
}

#[inline]
pub(crate) fn is_ls_long_line(l: &str) -> bool {
    let b = l.as_bytes();
    if b.len() < 11 {
        return false;
    }
    matches!(b[0], b'-' | b'd' | b'l' | b'c' | b'b' | b'p' | b's')
        && matches!(b[1], b'r' | b'-')
        && matches!(b[2], b'w' | b'-')
        && matches!(b[3], b'x' | b's' | b'S' | b't' | b'T' | b'-')
        && matches!(b[4], b'r' | b'-')
        && matches!(b[5], b'w' | b'-')
}

#[inline]
pub(crate) fn is_ls_total_line(l: &str) -> bool {
    l.strip_prefix("total ").map_or(false, |rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'K' | b'M' | b'G' | b'B' | b'.'))
    })
}

fn ls_entry_name(l: &str) -> &str {
    let trimmed = l.trim_end();
    let before_arrow = match trimmed.find(" -> ") {
        Some(pos) => &trimmed[..pos],
        None => trimmed,
    };
    before_arrow
        .rsplit(|c: char| c == ' ' || c == '\t')
        .next()
        .unwrap_or("")
}

fn is_root_manifest_file(name: &str) -> bool {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let low = base.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "cargo.toml"
            | "package.json"
            | "pyproject.toml"
            | "setup.py"
            | "setup.cfg"
            | "requirements.txt"
            | "go.mod"
            | "pom.xml"
            | "build.gradle"
            | "build.gradle.kts"
            | "settings.gradle"
            | "settings.gradle.kts"
            | "makefile"
            | "gnumakefile"
            | "cmakelists.txt"
            | "justfile"
            | "dockerfile"
            | "docker-compose.yml"
            | "docker-compose.yaml"
            | "compose.yml"
            | "compose.yaml"
            | "readme"
            | "readme.md"
            | "readme.rst"
            | "readme.txt"
            | "claude.md"
            | "agents.md"
            | "contributing.md"
            | "license"
            | "license.md"
            | "license.txt"
            | "license-mit"
            | "license-apache"
            | "tsconfig.json"
            | "jsconfig.json"
            | "jest.config.js"
            | "jest.config.ts"
            | "vitest.config.ts"
            | "vitest.config.js"
            | "vite.config.ts"
            | "vite.config.js"
            | "webpack.config.js"
            | "next.config.js"
            | "next.config.mjs"
            | "next.config.ts"
            | "eslint.config.js"
            | "eslint.config.mjs"
            | ".eslintrc"
            | ".eslintrc.json"
            | ".eslintrc.js"
            | ".oxlintrc.json"
            | ".rustfmt.toml"
            | "rustfmt.toml"
            | ".clippy.toml"
            | "clippy.toml"
            | "deny.toml"
            | ".golangci.yml"
            | ".golangci.yaml"
            | ".fallowrc"
            | ".fallowrc.json"
            | ".env.example"
            | ".gitignore"
            | "ruff.toml"
            | ".flake8"
            | "mypy.ini"
            | "pytest.ini"
            | "tox.ini"
            | "gemfile"
            | "composer.json"
            | "mix.exs"
            | "build.sbt"
            | "flake.nix"
    ) || low.starts_with("readme.")
        || low.starts_with("tsconfig.")
        || low.starts_with("dockerfile.")
        || low.starts_with("docker-compose.")
}

fn is_repo_root_path(path: &str) -> bool {
    let trimmed = path.strip_prefix("./").unwrap_or(path);
    !trimmed.contains('/') && !trimmed.contains('\\')
}

pub fn filter_file_list(raw: &str, session: &mut Session) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() <= 28 && raw.len() <= 1800 {
        return raw.to_string();
    }
    if raw.len() >= 1200 {
        let lkey = format!("filelist:{:016x}", fnv1a64(lines[0].as_bytes()));
        let rhash = fnv1a64(raw.as_bytes());
        if let Some(prev) = session.seen_files.get(&lkey).cloned() {
            if prev.hash == rhash && session.turn.saturating_sub(prev.turn) <= 4 {
                return format_marker(
                    &prev.handle,
                    lines.len(),
                    &format!("unchanged file list, seen turn {}", prev.turn),
                );
            }
        }
        let _ = session.record_seen_file(&lkey, raw, 1, lines.len(), lines.len(), false);
    }

    let doc_focus = session.build_doc_focus(&lines);

    if let Some(ls_start) = lines
        .iter()
        .take(6)
        .position(|l| is_ls_total_line(l) || is_ls_long_line(l))
    {
        let mut ls_end = ls_start;
        let mut ls_long_cnt = 0usize;
        while ls_end < lines.len() {
            let l = lines[ls_end];
            if is_ls_long_line(l) {
                ls_long_cnt += 1;
                ls_end += 1;
            } else if is_ls_total_line(l) {
                ls_end += 1;
            } else if l.is_empty()
                && ls_end + 1 < lines.len()
                && (is_ls_total_line(lines[ls_end + 1]) || is_ls_long_line(lines[ls_end + 1]))
            {
                ls_end += 1;
            } else {
                break;
            }
        }
        if ls_long_cnt >= 5 {
            let ls_lines = &lines[ls_start..ls_end];
            let mut keep = vec![false; ls_lines.len()];
            let compact_root_ls = ls_long_cnt <= 45;
            let mut dirs_kept = 0usize;
            let mut files_kept = 0usize;

            for (idx, &l) in ls_lines.iter().enumerate() {
                if is_ls_total_line(l) || l.is_empty() {
                    keep[idx] = true;
                    continue;
                }
                let name = ls_entry_name(l);
                let is_dot = name.starts_with('.');
                let is_dir = l.starts_with('d');
                let is_manifest = is_root_manifest_file(name);
                let is_focused = doc_focus.score_text(l).score >= 2.5;

                if is_manifest || is_focused {
                    keep[idx] = true;
                } else if compact_root_ls {

                    if !is_dot {
                        keep[idx] = true;
                    }
                } else {

                    if is_dir && !is_dot && dirs_kept < 16 {
                        keep[idx] = true;
                        dirs_kept += 1;
                    } else if !is_dir && !is_dot && files_kept < 8 {
                        keep[idx] = true;
                        files_kept += 1;
                    } else if idx + 2 >= ls_lines.len() {
                        keep[idx] = true;
                    }
                }
            }

            let mut parts: Vec<String> = Vec::new();
            if ls_start > 0 {
                parts.push(lines[..ls_start].join("\n"));
            }
            parts.push(crate::log_cluster::emit_with_markers(
                ls_lines,
                &keep,
                session,
                "ls entries",
            ));
            if ls_end < lines.len() {
                let tail_lines = &lines[ls_end..];
                if tail_lines.len() <= 28 {
                    parts.push(tail_lines.join("\n"));
                } else {
                    let tail_raw = tail_lines.join("\n");
                    let tail_looks_like_paths = tail_lines
                        .iter()
                        .take(20)
                        .filter(|l| {
                            !l.is_empty()
                                && !l.starts_with(' ')
                                && !l.starts_with('\t')
                                && !l.contains(' ')
                                && (l.contains('/') || l.contains('.'))
                        })
                        .count()
                        >= 12;
                    if tail_looks_like_paths {
                        parts.push(filter_file_list(&tail_raw, session));
                    } else {
                        let tail_pins = compute_safety_pins(tail_lines, PinMode::Log);
                        let mut tail_keep = vec![false; tail_lines.len()];
                        for (ti, &tl) in tail_lines.iter().enumerate() {
                            if tail_pins[ti]
                                || ti < 15
                                || ti + 5 >= tail_lines.len()
                                || doc_focus.score_text(tl).score >= 2.5
                            {
                                tail_keep[ti] = true;
                            }
                        }
                        parts.push(crate::log_cluster::emit_with_markers(
                            tail_lines,
                            &tail_keep,
                            session,
                            "trailing command output",
                        ));
                    }
                }
            }
            return parts.join("\n");
        }
    }

    let mut noise: Vec<&str> = Vec::new();
    let mut dir_idx_map: HashMap<&str, usize> = HashMap::new();
    let mut by_dir: Vec<(&str, Vec<&str>)> = Vec::new();

    for &line in &lines {
        if is_noise_path(line) {
            noise.push(line);
            continue;
        }
        let dir = match line.rfind(['/', '\\']) {
            Some(pos) => &line[..=pos],
            None => "./",
        };
        if let Some(&di) = dir_idx_map.get(dir) {
            by_dir[di].1.push(line);
        } else {
            let di = by_dir.len();
            dir_idx_map.insert(dir, di);
            by_dir.push((dir, vec![line]));
        }
    }

    let per_dir_cap = if lines.len() > 120 { 3 } else { 4 };
    let mut out = Vec::new();
    for (dir, files) in by_dir {
        if files.len() <= per_dir_cap + 1 {
            for f in files {
                out.push(f.to_string());
            }
        } else {
            let mut folded = Vec::new();
            let last_idx = files.len();
            for (idx, f) in files.iter().enumerate() {
                if idx < per_dir_cap
                    || idx + 1 >= last_idx
                    || (is_repo_root_path(f) && is_root_manifest_file(f))
                    || doc_focus.score_path(f) >= 2.5
                {
                    out.push((*f).to_string());
                } else {
                    folded.push(*f);
                }
            }
            if folded.len() >= 3 {
                let h = session.store_folded_lines(&folded, None, 0, folded.len());
                out.push(format_marker(&h, folded.len(), &format!("files in {}", dir)));
            } else {
                for f in folded {
                    out.push(f.to_string());
                }
            }
        }
    }

    flush_bucket(&mut out, noise, "vendor/build/cache paths", session);
    let joined = out.join("\n");
    crate::code_fold::fold_giant_lines_in_text(&joined, &doc_focus, session).unwrap_or(joined)
}

pub fn filter_search_output(
    raw: &str,
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_search_output_with_query(raw, cmd_hint, session, model, None)
}

pub fn filter_search_output_with_query(
    raw: &str,
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&crate::query::CompiledQuery>,
) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() <= 22 && raw.len() <= 1600 {
        return raw.to_string();
    }

    if looks_like_rg_heading(&lines) {
        return filter_grep_output_with_cmd_and_query(raw, cmd_hint, session, model, query);
    }

    let mut non_empty_sample = 0usize;
    let mut grep_lines = 0usize;
    let mut code_like_lines = 0usize;
    for &l in lines.iter().take(40) {
        if l.is_empty() || l == "--" {
            continue;
        }
        non_empty_sample += 1;
        if parse_grep_line_ext(l).is_some() {
            grep_lines += 1;
        }
        if l.starts_with(' ')
            || l.starts_with('\t')
            || l.contains("//")
            || l.contains('{')
            || l.contains('}')
            || l.contains(';')
            || l.contains("=>")
        {
            code_like_lines += 1;
        }
        if non_empty_sample >= 30 {
            break;
        }
    }
    if non_empty_sample > 0 && grep_lines * 3 >= non_empty_sample {
        return filter_grep_output_with_cmd_and_query(raw, cmd_hint, session, model, query);
    }

    let cmd_low = cmd_hint.unwrap_or("").to_ascii_lowercase();
    let is_explicit_file_list_cmd = cmd_low.contains("find ")
        || cmd_low == "find"
        || cmd_low.contains("fd ")
        || cmd_low == "fd"
        || cmd_low.starts_with("ls")
        || cmd_low.starts_with("tree")
        || cmd_low == "glob"
        || cmd_low == "list"
        || cmd_low.contains("--files")
        || cmd_low.contains(" -l ")
        || cmd_low.ends_with(" -l");

    if is_explicit_file_list_cmd {
        return filter_file_list(raw, session);
    }

    let is_explicit_grep_cmd = cmd_low.starts_with("rg ")
        || cmd_low == "rg"
        || cmd_low.starts_with("grep ")
        || cmd_low == "grep"
        || cmd_low.starts_with("egrep ")
        || cmd_low.starts_with("fgrep ")
        || cmd_low.starts_with("ag ")
        || cmd_low.contains(" grep ")
        || cmd_low.contains(";grep ")
        || cmd_low.contains(" rg ")
        || cmd_low.contains(";rg ");

    let has_log_lines = lines
        .iter()
        .take(40)
        .filter(|l| is_log_severity_line(l) || l.split_once(':').map_or(false, |(a, b)| looks_like_timestamp_prefix(a, b)))
        .count()
        >= 3;

    if is_explicit_grep_cmd
        || has_log_lines
        || (non_empty_sample > 0 && code_like_lines * 4 >= non_empty_sample)
    {
        return filter_grep_output_with_cmd_and_query(raw, cmd_hint, session, model, query);
    }

    filter_file_list(raw, session)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_session(tag: &str) -> Session {
        let sid = format!("ut_sf_{}_{}", tag, std::process::id());
        let sess = Session::load(&sid);
        let _ = std::fs::remove_dir_all(&sess.dir);
        Session::load(&sid)
    }

    #[test]
    fn test_primary_def_beats_ubiquitous_error_type() {
        let mut sess = test_session("primary_def");
        let model = SalienceModel::load_embedded();
        let mut lines = Vec::new();

        for i in 1..=35 {
            lines.push(format!(
                "src/error.rs:{}:    let b = ErrorImpl::backtrace_call_{}(&self.inner);",
                i * 10,
                i
            ));
        }

        lines.push("src/error.rs:414:    pub fn backtrace(&self) -> &Backtrace {".to_string());
        lines.push(
            "src/error.rs:968:    pub(crate) unsafe fn backtrace(this: Ref<Self>) -> &Backtrace {"
                .to_string(),
        );
        for i in 1..=25 {
            lines.push(format!(
                "src/fmt.rs:{}:    let s = ErrorImpl::fmt_backtrace_{}(f);",
                i * 5,
                i
            ));
        }
        let raw = lines.join("\n");
        let out = filter_grep_output_with_cmd(
            &raw,
            Some("rg -n 'backtrace|BacktraceStatus' src"),
            &mut sess,
            &model,
        );
        assert!(
            out.contains("src/error.rs:414:    pub fn backtrace(&self) -> &Backtrace {"),
            "expected pub fn backtrace preserved, got:\n{}",
            out
        );
        assert!(
            out.contains(
                "src/error.rs:968:    pub(crate) unsafe fn backtrace(this: Ref<Self>) -> &Backtrace {"
            ),
            "expected pub(crate) unsafe fn backtrace preserved, got:\n{}",
            out
        );

        let err_markers = out
            .lines()
            .filter(|l| l.contains("pare recall") && l.contains("src/error.rs"))
            .count();
        assert!(
            err_markers <= 1,
            "expected <=1 marker for src/error.rs, got {}",
            err_markers
        );
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn test_all_test_search_preserves_test_hits() {
        let mut sess = test_session("all_test");
        let model = SalienceModel::load_embedded();
        let mut lines = Vec::new();
        for i in 1..=12 {
            lines.push(format!(
                "tests/test_from.rs:{}:    #[from] source: io::Error_{},",
                i * 8,
                i
            ));
        }
        for i in 1..=14 {
            lines.push(format!(
                "tests/test_source.rs:{}:    #[from] inner: CustomErr_{},",
                i * 7,
                i
            ));
        }
        let raw = lines.join("\n");
        let out = filter_grep_output_with_cmd(&raw, Some("rg -n '#[from]' tests"), &mut sess, &model);
        let kept_from = out
            .lines()
            .filter(|l| l.starts_with("tests/test_from.rs:"))
            .count();

        assert!(
            kept_from >= 4,
            "expected >=4 hits kept in tests/test_from.rs under all_test_search, got {}:\n{}",
            kept_from,
            out
        );
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn test_rg_heading_routing_and_preservation() {
        let mut sess = test_session("rg_heading");
        let model = SalienceModel::load_embedded();
        let mut lines = Vec::new();
        lines.push("src/router.rs".to_string());
        for i in 1..=15 {
            lines.push(format!("{}:    // comment path /api/v1/item/{}", i, i));
        }
        lines.push("20:pub fn dispatch_route(req: Request) -> Response {".to_string());
        lines.push(String::new());
        lines.push("src/handler.rs".to_string());
        for i in 1..=15 {
            lines.push(format!("{}:    let x = dispatch_route(req_{});", i, i));
        }
        let raw = lines.join("\n");
        let out = filter_search_output(
            &raw,
            Some("rg --heading -n dispatch_route src"),
            &mut sess,
            &model,
        );
        assert!(
            !out.contains("files in "),
            "rg --heading must never be misrouted to filter_file_list:\n{}",
            out
        );
        assert!(
            out.contains("src/router.rs"),
            "expected file heading preserved:\n{}",
            out
        );
        assert!(
            out.contains("20:pub fn dispatch_route(req: Request) -> Response {"),
            "expected primary def preserved:\n{}",
            out
        );
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn test_ls_long_manifest_pinning_and_compound_tail() {
        let mut sess = test_session("ls_manifest");
        let mut lines = vec!["total 148".to_string()];

        for dot in [
            ".", "..", ".git", ".github", ".cache", ".vscode", ".idea", ".tmp1", ".tmp2", ".tmp3",
            ".tmp4", ".tmp5", ".tmp6", ".tmp7",
        ] {
            lines.push(format!(
                "-rw-r--r--  1 root root   128 Nov 28 10:00 {}",
                dot
            ));
        }
        for mf in [
            ".oxlintrc.json",
            "AGENTS.md",
            "CLAUDE.md",
            "Cargo.toml",
            "Makefile",
            "README.md",
        ] {
            lines.push(format!(
                "-rw-r--r--  1 root root  2048 Nov 28 10:00 {}",
                mf
            ));
        }
        lines.push("drwxr-xr-x  8 root root   256 Nov 28 10:00 src".to_string());
        lines.push("drwxr-xr-x  4 root root   128 Nov 28 10:00 tests".to_string());

        for i in 1..=10 {
            lines.push(format!("a1b2c3{} fix: important commit {}", i, i));
        }
        let raw = lines.join("\n");
        let out = filter_file_list(&raw, &mut sess);
        for must in [
            "Cargo.toml",
            "README.md",
            "CLAUDE.md",
            "AGENTS.md",
            "Makefile",
            ".oxlintrc.json",
            "a1b2c31 fix: important commit 1",
            "a1b2c310 fix: important commit 10",
        ] {
            assert!(
                out.contains(must),
                "expected '{}' preserved in ls -la output, got:\n{}",
                must,
                out
            );
        }
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn test_file_diversity_no_starvation() {
        let mut sess = test_session("diversity");
        let model = SalienceModel::load_embedded();
        let mut lines = Vec::new();

        for f in 0..4 {
            for i in 1..=20 {
                lines.push(format!(
                    "src/noisy_{}.rs:{}:    let val_{} = process_item(x);",
                    f, i, i
                ));
            }
        }
        for f in 0..10 {
            lines.push(format!(
                "src/module_{}.rs:42:    let res = process_item(input_{});",
                f, f
            ));
        }
        let raw = lines.join("\n");
        let out = filter_grep_output_with_cmd(&raw, Some("rg -n process_item src"), &mut sess, &model);
        let mut distinct_kept = HashSet::new();
        for l in out.lines() {
            if let Some((f, _, _)) = parse_grep_line_ext(l) {
                distinct_kept.insert(f);
            }
        }
        assert!(
            distinct_kept.len() >= 12,
            "expected >=12 distinct files preserved by Stage-1 diversity, got {}:\n{}",
            distinct_kept.len(),
            out
        );
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn test_dual_head_neural_coupling_changes_search_ranking() {
        let real_model = SalienceModel::load_embedded();
        let mut flat_model = SalienceModel::load_embedded();
        flat_model.loaded = false;

        let mut lines = Vec::new();
        for f in 0..8 {
            for i in 1..=20 {
                if f == 3 && i == 11 {
                    lines.push(format!(
                        "src/billing_{}.rs:{}:    return Err(BillingError::RateLimitExceeded(token_quota));",
                        f, i
                    ));
                } else {
                    lines.push(format!(
                        "src/billing_{}.rs:{}:    let val_{} = token_quota + {};",
                        f, i, i, i
                    ));
                }
            }
        }
        let raw = lines.join("\n");
        let mut sess_real = test_session("couple_real");
        let mut sess_flat = test_session("couple_flat");
        let out_real = filter_grep_output_with_cmd(&raw, Some("rg -n token_quota src"), &mut sess_real, &real_model);
        let out_flat = filter_grep_output_with_cmd(&raw, Some("rg -n token_quota src"), &mut sess_flat, &flat_model);

        assert_ne!(
            out_real, out_flat,
            "PARM dual-head coupling must genuinely change search_filter ranking/pruning vs flat/unloaded model"
        );
        assert!(out_real.contains("RateLimitExceeded"));
        let _ = std::fs::remove_dir_all(&sess_real.dir);
        let _ = std::fs::remove_dir_all(&sess_flat.dir);
    }

    #[test]
    fn test_p0_iso8601_timestamp_not_parsed_as_file_and_unique_warn_error_kept() {

        assert!(parse_grep_line_ext("2026-11-18T03:14:22.408Z WARN  [node-b] stale_leader_commit").is_none());
        assert!(parse_grep_line_ext("[2026-11-18T03:14:22Z] ERROR [node-a] merkle_divergence").is_none());
        assert!(parse_grep_line_ext("03:14:22.408Z ERROR [node-b] disk_io_stall").is_none());
        assert!(parse_grep_line_ext("2026-11-18 03:14:22 WARN [node-c] clock_skew").is_none());

        assert_eq!(
            parse_grep_line_ext("src/consensus.rs:42:    return Err(StaleEpoch);"),
            Some(("src/consensus.rs", "    return Err(StaleEpoch);", false))
        );
        assert_eq!(
            parse_grep_line_ext("42:    return Err(StaleEpoch);"),
            Some(("<file>", "    return Err(StaleEpoch);", false))
        );

        let mut lines = Vec::new();
        lines.push("== logs/node-a.log".to_string());
        for i in 0..40 {
            lines.push(format!(
                "2026-11-18T03:14:{:02}.100Z INFO  [node-a] heartbeat_ok peer=node-b seq={}",
                i % 60,
                i
            ));
        }
        lines.push("2026-11-18T03:14:24.085Z WARN  [node-a] jvm_stw_gc_pause duration_ms=4200".to_string());
        lines.push("2026-11-18T03:14:25.100Z WARN  [node-a] stale_leader_commit tx=tx-8841".to_string());
        lines.push("2026-11-18T03:14:26.200Z ERROR [node-a] merkle_divergence shard=shard-09".to_string());
        lines.push("== logs/node-b.log".to_string());
        for i in 0..40 {
            lines.push(format!(
                "2026-11-18T03:14:{:02}.200Z INFO  [node-b] replica_sync_ok offset={}",
                i % 60,
                i * 10
            ));
        }
        lines.push("2026-11-18T03:14:28.500Z ERROR [node-b] discovered_higher_epoch epoch=47".to_string());
        lines.push("2026-11-18T03:14:29.900Z WARN  [node-b] elected_leader node=node-b term=47".to_string());

        let raw = lines.join("\n");
        let model = SalienceModel::load_embedded();
        let mut sess = test_session("p0_iso_ts");
        let out = filter_search_output(
            &raw,
            Some("for f in logs/*.log; do echo \"== $f\"; grep -hE ' (WARN|ERROR|INFO) ' \"$f\"; done"),
            &mut sess,
            &model,
        );
        assert!(
            !out.contains("2026-11-18T03)"),
            "ISO-8601 timestamp must never become fake filename in fold marker:\n{}",
            out
        );
        for needle in [
            "== logs/node-a.log",
            "== logs/node-b.log",
            "jvm_stw_gc_pause",
            "stale_leader_commit",
            "merkle_divergence",
            "discovered_higher_epoch",
            "elected_leader",
        ] {
            assert!(
                out.contains(needle),
                "unique WARN/ERROR/banner '{}' must survive timestamped log grep:\n{}",
                needle,
                out
            );
        }
        let _ = std::fs::remove_dir_all(&sess.dir);
    }

    #[test]
    fn w5_digit_template_grep_dedup_and_comment_dominated_guard() {
        let model = SalienceModel::load_embedded();

        let mut lines = Vec::new();
        for f in 1..=20 {
            for r in 1..=3 {
                lines.push(format!(
                    "src/routes/route_{:02}.rs:{}:    register_route(\"/api/v1/route_{:02}_{}\", RateLimitV2::default());",
                    f,
                    r * 10,
                    f,
                    r
                ));
            }
        }
        lines.push("src/ratelimit.rs:42:pub fn enforce_rate_limit(req: &Request) -> bool {".to_string());
        let raw = lines.join("\n");
        let mut sess = test_session("w5_tpl_dedup");
        let out = filter_grep_output_with_cmd(&raw, Some("rg -n RateLimitV2 src"), &mut sess, &model);
        assert!(
            out.contains("pub fn enforce_rate_limit"),
            "real def must survive digit-template dedup:\n{}",
            out
        );
        let kept_boilerplate = out.lines().filter(|l| l.contains("register_route(")).count();
        assert!(
            kept_boilerplate <= 2,
            "digit-collapsed boilerplate template must cap at <= 2 exemplars, got {}:\n{}",
            kept_boilerplate,
            out
        );
        let _ = std::fs::remove_dir_all(&sess.dir);

        let mut sf_lines = Vec::new();
        for i in 1..=26 {
            sf_lines.push(format!("{}:#[allow(dead_code)]", i * 4));
            sf_lines.push(format!(
                "{}:pub fn validator_settlement_bucket_{:02}(x: u64) -> u64 {{ x + {} }}",
                i * 4 + 1,
                i,
                i
            ));
        }
        sf_lines.push("500:pub fn settle_ledger(batch: &Batch) -> Result<()> {".to_string());
        let sf_raw = sf_lines.join("\n");
        let mut sess2 = test_session("w5_sf_boilerplate_defs");
        let sf_out = filter_grep_output_with_cmd(
            &sf_raw,
            Some("grep -nE 'dead_code|validator_settlement|settle_ledger' tests/validator_suite.rs"),
            &mut sess2,
            &model,
        );
        assert!(
            sf_out.contains("pub fn settle_ledger"),
            "real settle_ledger def must survive:\n{}",
            sf_out
        );
        let kept_buckets = sf_out
            .lines()
            .filter(|l| l.contains("validator_settlement_bucket_"))
            .count();
        assert!(
            kept_buckets <= 2,
            "repetitive numbered bucket defs must cap at <= 2, got {}:\n{}",
            kept_buckets,
            sf_out
        );
        let _ = std::fs::remove_dir_all(&sess2.dir);

        let mut cm_lines = Vec::new();
        for i in 1..=40 {
            cm_lines.push(format!(
                "src/api/handler_{:02}.ts:{}: // RateLimitV2 configured for endpoint route {}",
                i, i, i
            ));
        }
        cm_lines.push("src/api/limiter.ts:88: return applyRateLimitV2(ctx, policy);".to_string());
        let cm_raw = cm_lines.join("\n");
        let mut sess3 = test_session("w5_comment_dom");
        let cm_out =
            filter_grep_output_with_cmd(&cm_raw, Some("rg -n RateLimitV2 src"), &mut sess3, &model);
        assert!(
            cm_out.contains("applyRateLimitV2(ctx, policy)"),
            "sole real code callsite must survive comment-dominated grep:\n{}",
            cm_out
        );
        assert!(
            cm_out.contains("comment matches"),
            "comment-dominated grep must fold repetitive comment wall:\n{}",
            cm_out
        );
        let kept_comments = cm_out
            .lines()
            .filter(|l| l.contains("// RateLimitV2 configured"))
            .count();
        assert_eq!(
            kept_comments, 1,
            "expected exactly 1st comment exemplar kept verbatim, got {}:\n{}",
            kept_comments, cm_out
        );
        let _ = std::fs::remove_dir_all(&sess3.dir);
    }

    #[test]
    fn w5b_bug_comment_grep_awk_numbered_code_and_sql_pid_guards() {
        let model = SalienceModel::load_embedded();

        let mut lines = Vec::new();
        lines.push("1: // High-Throughput Async Write-Through Event Batcher".to_string());
        lines.push("2: ".to_string());
        lines.push("3: export class AsyncWriteBatcher<T> {".to_string());
        for i in 4..=48 {
            lines.push(format!("{}:   private step_{}(): void {{ return; }}", i, i));
        }
        lines.push("49:     // BUG 3: Clears `this.buffer = []` AFTER `await this.sink(...)`".to_string());
        lines.push("50:     const current = this.buffer;".to_string());
        lines.push("51:     await this.sink(current);".to_string());
        lines.push("52:     this.buffer = [];".to_string());
        lines.push("53: }".to_string());
        for (f, ln, msg) in [
            ("packages/cache/src/singleflight.ts", 33, "// BUG 1A: Awaits microtask BEFORE registering"),
            ("packages/cache/src/singleflight.ts", 35, "// BUG 1B: Never deletes key on rejection"),
            ("packages/cache/src/swr_cache.ts", 69, "// BUG 2A: Does NOT refresh LRU recency"),
            ("packages/cache/src/swr_cache.ts", 74, "// BUG 2B: Launches background refresh every read"),
            ("packages/client/src/http_adapter.ts", 21, "// BUG 4B: Ignores V2 x-tenant-id header"),
            ("packages/auth/src/token_verifier.ts", 23, "// BUG 4A: Splits scopes on whitespace"),
            ("packages/gateway/src/pipeline.ts", 39, "// BUG 4C: Forgot assertRequiredScope"),
        ] {
            lines.push(format!("{}:{}:    {}", f, ln, msg));
        }
        let raw = lines.join("\n");
        let cmd = r#"awk '/SloBucket01/{exit} {print NR": "$0}' packages/gateway/src/write_batcher.ts; grep -n "BUG" -r packages"#;
        let qterms = extract_query_terms_from_cmd(Some(cmd));
        assert!(
            qterms.contains(&"bug".to_string()),
            "compound query extractor must extract 'bug' from grep stage, not awk: {:?}",
            qterms
        );
        let mut sess = test_session("w5b_awk_bug");
        let out = filter_grep_output_with_cmd(&raw, Some(cmd), &mut sess, &model);
        for must in [
            "52:     this.buffer = [];",
            "BUG 1A:",
            "BUG 1B:",
            "BUG 2A:",
            "BUG 2B:",
            "BUG 3:",
            "BUG 4A:",
            "BUG 4B:",
            "BUG 4C:",
        ] {
            assert!(
                out.contains(must),
                "expected '{}' preserved verbatim in search_filter, got:\n{}",
                must,
                out
            );
        }
        assert!(
            !out.contains("comment matches"),
            "explicit BUG comment grep must never fold into (comment matches):\n{}",
            out
        );
        let _ = std::fs::remove_dir_all(&sess.dir);

        let mut sql = vec![
            "-- PostgreSQL 16.4 Production Diagnostics & Schema Dump".to_string(),
            "-- === Query 1: pg_stat_activity (active & waiting sessions) ===".to_string(),
            "  pid  |   usename    |       application_name       |   state   | wait_event_type |  wait_event  |    duration     | query_snippet".to_string(),
            "-------+--------------+------------------------------+-----------+-----------------+--------------+-----------------+------------------".to_string(),
            " 41892 | svc_migrator | flyway-migrator-job-49102    | active    | IO              | DataFileRead | 00:14:38.912004 | ALTER TABLE public.orders ADD COLUMN fulfillment_region".to_string(),
            "-- === Query 2: pg_locks summary on public.orders (oid=16842) ===".to_string(),
            "  pid  | relation_oid |  relation_name |        mode         | granted | waiting_sessions_blocked".to_string(),
            "-------+--------------+----------------+---------------------+---------+--------------------------".to_string(),
            " 41892 |        16842 | public.orders  | AccessExclusiveLock | t       |                      187".to_string(),
            "-- === Query 3: pg_settings (timeouts & connection caps) ===".to_string(),
            " lock_timeout      | 0       | ms   | configuration file".to_string(),
            " statement_timeout | 0       | ms   | configuration file".to_string(),
            "-- NOTE: Missing concurrent index required for post-remediation query path:".to_string(),
            "-- CREATE INDEX CONCURRENTLY idx_orders_tenant_fulfillment_created ON public.orders (merchant_id, fulfillment_region, created_at DESC);".to_string(),
        ];
        for s in 1..=8 {
            sql.push(format!("CREATE TABLE public.commerce_ledger_shard_{:03} (", s));
            sql.push("    id BIGSERIAL PRIMARY KEY,".to_string());
            sql.push("    merchant_id VARCHAR(64) NOT NULL,".to_string());
            sql.push("    amount_cents BIGINT NOT NULL,".to_string());
            sql.push("    currency CHAR(3) NOT NULL DEFAULT 'USD',".to_string());
            sql.push("    created_at TIMESTAMPTZ NOT NULL DEFAULT now()".to_string());
            sql.push(");".to_string());
        }
        sql.push("187".to_string());
        let sql_raw = sql.join("\n");
        let sql_cmd = r#"f=db/psql_prod_diagnostics_and_schema.sql; grep -vE "checkout-api-worker-[0-9]+ " $f | head -80; grep -c "checkout-api-worker-" $f"#;
        let mut sess2 = test_session("w5b_sql_pid");
        let sql_out = filter_grep_output_with_cmd(&sql_raw, Some(sql_cmd), &mut sess2, &model);
        for must in [
            "41892 | svc_migrator",
            "41892 |        16842 | public.orders  | AccessExclusiveLock",
            "lock_timeout      | 0",
            "CREATE INDEX CONCURRENTLY idx_orders_tenant_fulfillment_created",
        ] {
            assert!(
                sql_out.contains(must),
                "expected SQL diagnostic '{}' preserved in search_filter, got:\n{}",
                must,
                sql_out
            );
        }
        let _ = std::fs::remove_dir_all(&sess2.dir);
    }
}
