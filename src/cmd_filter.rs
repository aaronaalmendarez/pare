use std::collections::{HashMap, HashSet};

use crate::code_fold::{
    detect_gutter_kind, filter_file_read, filter_file_read_with_query,
    filter_file_read_with_range_and_query, GutterKind,
};
use crate::log_cluster::{
    compress_generic_lines, compress_generic_lines_with_stripped, emit_with_markers,
    line_template_hash,
};
use crate::model::{DualPred, SalienceModel};
use crate::query::{CompiledQuery, QueryScores};
use crate::search_filter::filter_search_output_with_query;
use crate::session::{fnv1a64, format_marker, Session};
use crate::shield::{
    clean_terminal_output, compute_safety_pins, is_hard_error_line_buf, is_prompt_injection_line,
    PinMode,
};
use crate::viterbi::{select_lines_dual, PayloadShape, ViterbiPolicy};

#[inline]
fn mk_thresholds_cmd(model: &SalienceModel) -> (f32, f32) {
    if model.is_v6() {

        (0.86, 0.70)
    } else {
        (0.88, 0.62)
    }
}

fn predict_cmd_dual(
    lines: &[&str],
    category: &str,
    doc_focus: &crate::session::DocFocus,
    cmd_hint: Option<&str>,
    query: Option<&CompiledQuery>,
    model: &SalienceModel,
) -> DualPred {
    let q_slice: [&str; 1];
    let qctx_raw: &[&str] = match query {
        Some(q) if !q.raw_context.is_empty() => {
            q_slice = [q.raw_context.as_str()];
            &q_slice
        }
        _ => &[],
    };
    model.predict_doc_dual_with_context(
        lines,
        category,
        doc_focus,
        Some(doc_focus),
        None,
        cmd_hint,
        qctx_raw,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmdKind {
    FileReadBash,
    TestRunner,
    BuildLint,
    GitDiff,
    GitStatus,
    GitLog,
    PackageInstall,
    Search,
    Generic,
}

fn unwrap_shell_cmd(cmd: &str) -> String {
    let mut owned = cmd.trim().to_string();
    for _ in 0..4 {
        let stripped = strip_leading_cmd_wrappers(owned.trim());
        let mut unwrapped_shell = None;
        for prefix in [
            "/bin/bash -lc ",
            "/bin/bash -c ",
            "bash -lc ",
            "bash -c ",
            "/bin/sh -lc ",
            "/bin/sh -c ",
            "sh -lc ",
            "sh -c ",
            "zsh -lc ",
            "zsh -c ",
            "pwsh -c ",
            "pwsh -command ",
            "powershell -c ",
            "powershell -command ",
            "cmd /c ",
            "cmd /C ",
            "cmd.exe /c ",
            "cmd.exe /C ",
        ] {
            if let Some(rest) = stripped.strip_prefix(prefix) {
                let r = rest.trim();
                if r.len() >= 2 && r.starts_with('"') && r.ends_with('"') {
                    let inner = &r[1..r.len() - 1];
                    unwrapped_shell = Some(unescape_double_quoted_shell(inner));
                } else if r.len() >= 2 && r.starts_with('\'') && r.ends_with('\'') {
                    unwrapped_shell = Some(r[1..r.len() - 1].to_string());
                } else {
                    unwrapped_shell = Some(r.to_string());
                }
                break;
            }
        }
        if let Some(next) = unwrapped_shell {
            owned = next;
        } else {
            if stripped.len() != owned.len() {
                owned = stripped.to_string();
            }
            break;
        }
    }
    owned
}

fn unescape_double_quoted_shell(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn strip_leading_cmd_wrappers(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if s.is_empty() {
            return s;
        }

        if let Some(eq_pos) = s.find('=') {
            let name = &s[..eq_pos];
            if !name.is_empty()
                && !name.contains(' ')
                && !name.contains('/')
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && (name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
            {
                let after_eq = &s[eq_pos + 1..];
                let val_end = scan_shell_word_end(after_eq);
                let rest = after_eq[val_end..].trim_start();
                if !rest.is_empty() {
                    s = rest;
                    continue;
                }
            }
        }
        if let Some(rest) = s.strip_prefix("env ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("nohup ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("time ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("nice ") {
            let r = rest.trim_start();
            if let Some(after_n) = r.strip_prefix("-n ") {
                let end = scan_shell_word_end(after_n.trim_start());
                s = &after_n.trim_start()[end..];
            } else {
                s = r;
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix("timeout ") {
            let mut r = rest.trim_start();

            while r.starts_with('-') {
                let end = scan_shell_word_end(r);
                let tok = &r[..end];
                r = r[end..].trim_start();
                if matches!(tok, "-k" | "-s") {
                    let end2 = scan_shell_word_end(r);
                    r = r[end2..].trim_start();
                }
            }

            let dur_end = scan_shell_word_end(r);
            let after = r[dur_end..].trim_start();
            if !after.is_empty() {
                s = after;
                continue;
            }
        }
        break;
    }
    s
}

fn scan_shell_word_end(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1] < 0x80 {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1] < 0x80 {
            i += 2;
            continue;
        } else if b == b' ' || b == b'\t' {
            break;
        }
        i += 1;
    }
    i
}

#[inline]
fn digit_collapse_line_hash_cmd(s: &str) -> u64 {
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

fn has_repetitive_boilerplate_headers_cmd(lines: &[&str]) -> bool {
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for &raw in lines {
        let mut t = raw.trim();
        if let Some((_, after)) = t.split_once('→') {
            t = after.trim();
        }
        if t.len() < 8 {
            continue;
        }
        let is_hdr = t.starts_with("def ")
            || t.starts_with("async def ")
            || t.starts_with("fn ")
            || t.starts_with("pub fn ")
            || t.starts_with("func ")
            || t.starts_with("function ")
            || t.starts_with("export function ")
            || t.starts_with("export const ")
            || t.starts_with("resource ")
            || t.starts_with("module ")
            || t.starts_with("data ")
            || t.starts_with("## ")
            || t.starts_with("### ")
            || t.starts_with("- name: ")
            || t.starts_with("team: ");
        if !is_hdr {
            continue;
        }
        let h = digit_collapse_line_hash_cmd(t);
        let c = counts.entry(h).or_insert(0);
        *c += 1;
        if *c >= 10 {
            return true;
        }
    }
    false
}

fn parse_heredoc_spec(bytes: &[u8], pos: usize) -> Option<(String, bool, usize, bool)> {
    let n = bytes.len();
    if pos + 2 > n || bytes[pos] != b'<' || bytes[pos + 1] != b'<' {
        return None;
    }
    if bytes.get(pos + 2) == Some(&b'<') {
        return None;
    }
    let mut j = pos + 2;
    let strip_tabs = if bytes.get(j) == Some(&b'-') {
        j += 1;
        true
    } else {
        false
    };
    while j < n && matches!(bytes[j], b' ' | b'\t') {
        j += 1;
    }
    if j >= n {
        return None;
    }
    let mut delim = String::new();
    let mut was_quoted = false;
    while j < n {
        let b = bytes[j];
        if matches!(
            b,
            b' ' | b'\t' | b'\n' | b'\r' | b';' | b'&' | b'|' | b'>' | b'<' | b'#'
        ) {
            break;
        }
        if b == b'\'' {
            was_quoted = true;
            j += 1;
            while j < n && bytes[j] != b'\'' {
                if bytes[j] == b'\n' {
                    return None;
                }
                delim.push(bytes[j] as char);
                j += 1;
            }
            if j >= n {
                return None;
            }
            j += 1;
        } else if b == b'"' {
            was_quoted = true;
            j += 1;
            while j < n && bytes[j] != b'"' {
                if bytes[j] == b'\n' {
                    return None;
                }
                if bytes[j] == b'\\' && j + 1 < n {
                    j += 1;
                }
                delim.push(bytes[j] as char);
                j += 1;
            }
            if j >= n {
                return None;
            }
            j += 1;
        } else if b == b'\\' && j + 1 < n && bytes[j + 1] != b'\n' {
            was_quoted = true;
            j += 1;
            delim.push(bytes[j] as char);
            j += 1;
        } else if matches!(b, b')' | b'(' | b'$' | b',' | b'{' | b'}' | b'=') {
            return None;
        } else {
            delim.push(b as char);
            j += 1;
        }
    }
    if delim.is_empty()
        || delim.len() > 64
        || !delim
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return None;
    }
    Some((delim, strip_tabs, j, was_quoted))
}

fn has_heredoc_closer(unwrapped: &str, mut scan: usize, delim: &str, strip_tabs: bool) -> bool {
    let bytes = unwrapped.as_bytes();
    let n = bytes.len();
    while scan < n {
        let line_end = bytes[scan..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(n, |rel| scan + rel);
        let raw_line = unwrapped[scan..line_end].trim_end_matches('\r');
        let cand = if strip_tabs {
            raw_line.trim_start_matches('\t')
        } else {
            raw_line
        };
        if cand == delim {
            return true;
        }
        scan = if line_end < n { line_end + 1 } else { n };
    }
    false
}

fn split_shell_commands(unwrapped: &str) -> Vec<&str> {
    let bytes = unwrapped.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut pending_heredocs: Vec<(String, bool, bool)> = Vec::new();

    while i < n {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < n && bytes[i + 1] < 0x80 {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if b == b'\\' && i + 1 < n && bytes[i + 1] < 0x80 {
            i += 2;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }

        if b == b'#'
            && (i == start || matches!(bytes[i - 1], b' ' | b'\t' | b';' | b'&' | b'|'))
        {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        if b == b'<' && i + 1 < n && bytes[i + 1] == b'<' {
            if let Some((delim, strip_tabs, next_i, was_quoted)) = parse_heredoc_spec(bytes, i) {
                pending_heredocs.push((delim, strip_tabs, was_quoted));
                i = next_i;
                continue;
            }
        }
        if b == b'\n' {
            let seg = strip_leading_cmd_wrappers(unwrapped[start..i].trim());
            if !seg.is_empty() && !seg.starts_with('#') {
                out.push(seg);
            }
            i += 1;
            if !pending_heredocs.is_empty() {
                for (delim, strip_tabs, was_quoted) in pending_heredocs.drain(..) {
                    if was_quoted || has_heredoc_closer(unwrapped, i, &delim, strip_tabs) {
                        while i < n {
                            let line_end = bytes[i..]
                                .iter()
                                .position(|&c| c == b'\n')
                                .map_or(n, |rel| i + rel);
                            let raw_line = unwrapped[i..line_end].trim_end_matches('\r');
                            let cand = if strip_tabs {
                                raw_line.trim_start_matches('\t')
                            } else {
                                raw_line
                            };
                            i = if line_end < n { line_end + 1 } else { n };
                            if cand == delim.as_str() {
                                break;
                            }
                        }
                    }
                }
            }
            start = i;
            continue;
        }
        if b == b';' {
            let seg = strip_leading_cmd_wrappers(unwrapped[start..i].trim());
            if !seg.is_empty() && !seg.starts_with('#') {
                out.push(seg);
            }
            i += 1;
            start = i;
            continue;
        }
        if (b == b'&' && i + 1 < n && bytes[i + 1] == b'&')
            || (b == b'|' && i + 1 < n && bytes[i + 1] == b'|')
        {
            let seg = strip_leading_cmd_wrappers(unwrapped[start..i].trim());
            if !seg.is_empty() && !seg.starts_with('#') {
                out.push(seg);
            }
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }

    if start < n {
        let seg = strip_leading_cmd_wrappers(unwrapped[start..n].trim());
        if !seg.is_empty() && !seg.starts_with('#') {
            out.push(seg);
        }
    }
    out
}

#[inline]
fn exe_basename_no_win_ext(tok: &str) -> &str {
    let base = tok.rsplit(['/', '\\']).next().unwrap_or(tok);
    base.strip_suffix(".exe")
        .or_else(|| base.strip_suffix(".cmd"))
        .or_else(|| base.strip_suffix(".bat"))
        .or_else(|| base.strip_suffix(".ps1"))
        .unwrap_or(base)
}

fn has_cmd_token(seg_low: &str, tok: &str) -> bool {
    let bytes = seg_low.as_bytes();
    let tlen = tok.len();
    let mut start = 0;
    while let Some(rel) = seg_low[start..].find(tok) {
        let pos = start + rel;
        let ok_prev = pos == 0 || matches!(bytes[pos - 1], b' ' | b'\t' | b'/' | b'\\' | b'=');
        let mut end = pos + tlen;
        if seg_low[end..].starts_with(".exe")
            || seg_low[end..].starts_with(".cmd")
            || seg_low[end..].starts_with(".bat")
            || seg_low[end..].starts_with(".ps1")
        {
            end += 4;
        }
        let ok_next = end == bytes.len() || matches!(bytes[end], b' ' | b'\t' | b'|');
        if ok_prev && ok_next {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn git_subcommand(seg_low: &str) -> Option<&str> {
    let mut iter = seg_low.split_whitespace();
    let first = iter.next()?;
    if exe_basename_no_win_ext(first) != "git" {
        return None;
    }
    while let Some(tok) = iter.next() {
        if matches!(tok, "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--super-prefix") {
            let _ = iter.next();
            continue;
        }
        if tok.starts_with('-') {
            continue;
        }
        return Some(tok);
    }
    None
}

fn has_pkg_script_prefix(seg_low: &str, prefix: &str) -> bool {
    let toks: Vec<&str> = seg_low.split_whitespace().collect();
    if toks.len() < 2 {
        return false;
    }
    let mgr = exe_basename_no_win_ext(toks[0]);
    if !matches!(mgr, "npm" | "pnpm" | "yarn" | "bun") {
        return false;
    }

    let mut idx = 1usize;
    while idx < toks.len() {
        let t = toks[idx];
        if matches!(t, "--prefix" | "-c" | "--filter" | "--cwd" | "-w") {
            idx += 2;
            continue;
        }
        if t.starts_with('-') {
            idx += 1;
            continue;
        }
        break;
    }
    if idx >= toks.len() {
        return false;
    }
    let matches_script = |s: &str| -> bool {
        s == prefix
            || (s.len() > prefix.len()
                && s.starts_with(prefix)
                && matches!(s.as_bytes()[prefix.len()], b':' | b'-' | b'_'))
    };
    let sub = toks[idx];
    if sub == "run" || sub == "run-script" {
        return idx + 1 < toks.len() && matches_script(toks[idx + 1]);
    }
    matches_script(sub)
}

fn is_known_code_source_ext(low: &str) -> bool {
    low.ends_with(".py")
        || low.ends_with(".rs")
        || low.ends_with(".ts")
        || low.ends_with(".tsx")
        || low.ends_with(".js")
        || low.ends_with(".jsx")
        || low.ends_with(".mjs")
        || low.ends_with(".cjs")
        || low.ends_with(".go")
        || low.ends_with(".java")
        || low.ends_with(".c")
        || low.ends_with(".cc")
        || low.ends_with(".cpp")
        || low.ends_with(".cxx")
        || low.ends_with(".h")
        || low.ends_with(".hh")
        || low.ends_with(".hpp")
        || low.ends_with(".cs")
        || low.ends_with(".rb")
        || low.ends_with(".php")
        || low.ends_with(".swift")
        || low.ends_with(".kt")
        || low.ends_with(".kts")
        || low.ends_with(".scala")
        || low.ends_with(".zig")
        || low.ends_with(".lua")
        || low.ends_with(".sql")
        || low.ends_with(".proto")
        || low.ends_with(".graphql")
        || low.ends_with(".gql")
        || low.ends_with(".tf")
        || low.ends_with(".hcl")
        || low.ends_with(".ex")
        || low.ends_with(".exs")
        || low.ends_with(".dart")
        || low.ends_with(".vue")
        || low.ends_with(".svelte")
}

fn split_pipe_stage_tokens(stage: &str) -> Vec<String> {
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

fn split_unquoted_pipes(seg: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_sq = false;
    let mut in_dq = false;
    let mut prev_bs = false;
    for (idx, ch) in seg.char_indices() {
        if in_sq {
            if ch == '\'' {
                in_sq = false;
            }
        } else if in_dq {
            if ch == '"' && !prev_bs {
                in_dq = false;
            }
            prev_bs = ch == '\\' && !prev_bs;
        } else if ch == '\'' && !prev_bs {
            in_sq = true;
        } else if ch == '"' && !prev_bs {
            in_dq = true;
        } else if ch == '|' && !prev_bs {
            out.push(seg[start..idx].trim());
            start = idx + 1;
        } else {
            prev_bs = ch == '\\' && !prev_bs;
        }
    }
    if start <= seg.len() {
        let tail = seg[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn is_python_verify_script_cmd(seg_low: &str, first_exe: &str) -> bool {
    if !matches!(first_exe, "python" | "python3" | "pypy3" | "uv") {
        return false;
    }
    let first_stage = split_unquoted_pipes(seg_low)
        .into_iter()
        .next()
        .unwrap_or(seg_low);
    let toks = split_pipe_stage_tokens(first_stage);
    if toks.len() < 2 {
        return false;
    }
    if toks
        .iter()
        .any(|t| t == "-c" || t == "-" || t.starts_with("<<"))
    {
        return false;
    }
    for t in &toks[1..] {
        if t.starts_with('-') {
            continue;
        }
        let base = t.rsplit(['/', '\\']).next().unwrap_or(t.as_str());
        if base.ends_with(".py")
            && (base.starts_with("verify_")
                || base.starts_with("test_")
                || base.ends_with("_verify.py")
                || base.ends_with("_test.py")
                || base == "verify.py")
        {
            return true;
        }
    }
    false
}

fn collect_shell_var_assignments(segs: &[&str]) -> HashMap<String, String> {
    let mut vars = HashMap::new();
    for &seg in segs {
        let s = seg.trim();
        let Some(eq_pos) = s.find('=') else {
            continue;
        };
        let name = &s[..eq_pos];
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || !(name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
        {
            continue;
        }
        let after_eq = &s[eq_pos + 1..];
        let val_end = scan_shell_word_end(after_eq);
        if !after_eq[val_end..].trim().is_empty() {
            continue;
        }
        let val = after_eq[..val_end].trim_matches(|c| c == '\'' || c == '"');
        if !val.is_empty() && !val.starts_with('$') && !val.starts_with('(') {
            vars.insert(name.to_string(), val.to_string());
        }
    }
    vars
}

fn resolve_shell_var<'a>(tok: &'a str, vars: &'a HashMap<String, String>) -> &'a str {
    let clean = tok.trim_matches(|c| c == '\'' || c == '"');
    if let Some(rest) = clean.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
        if let Some(v) = vars.get(rest) {
            return v.as_str();
        }
    } else if let Some(rest) = clean.strip_prefix('$') {
        if !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            if let Some(v) = vars.get(rest) {
                return v.as_str();
            }
        }
    }
    clean
}

fn parse_awk_read_stage(
    first_seg: &str,
    vars: &HashMap<String, String>,
) -> Option<(String, bool)> {
    let toks = split_pipe_stage_tokens(first_seg);
    if toks.len() < 3 {
        return None;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    if !matches!(exe, "awk" | "gawk" | "mawk") {
        return None;
    }
    if toks
        .iter()
        .any(|t| t == ">" || t == ">>" || t.starts_with(">>") || t.starts_with("<<") || t.starts_with('>'))
    {
        return None;
    }
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 1usize;
    while i < toks.len() {
        let t = toks[i].as_str();
        if matches!(t, "-F" | "-v") {
            i += 2;
            continue;
        }
        if matches!(t, "-f" | "--file") || t.starts_with("-f") || t.starts_with("--file=") {
            return None;
        }
        if t == "--" {
            for rem in &toks[i + 1..] {
                positional.push(rem.as_str());
            }
            break;
        }
        if t.starts_with('-') && t.len() > 1 {
            i += 1;
            continue;
        }
        positional.push(t);
        i += 1;
    }
    if positional.len() != 2 {
        return None;
    }
    let prog = positional[0];
    let file_resolved = resolve_shell_var(positional[1], vars);
    if file_resolved.is_empty()
        || file_resolved.contains('*')
        || file_resolved.contains('?')
        || file_resolved.contains('[')
    {
        return None;
    }
    let low = file_resolved.to_ascii_lowercase();
    if low.ends_with(".log") || low.ends_with(".ndjson") || low.contains("/var/log/") {
        return None;
    }
    if !(is_known_code_source_ext(&low)
        || low.ends_with(".toml")
        || low.ends_with(".yaml")
        || low.ends_with(".yml")
        || low.ends_with(".json")
        || low.ends_with(".md")
        || low.ends_with(".rst")
        || low.ends_with(".txt"))
    {
        return None;
    }
    let is_bounded = prog.contains("exit")
        || prog.contains("NR<=")
        || prog.contains("NR <=")
        || prog.contains("NR<")
        || prog.contains("NR <")
        || prog.contains("NR==");
    Some((file_resolved.to_string(), is_bounded))
}

fn is_count_only_grep_seg(seg: &str) -> bool {
    let stages = split_unquoted_pipes(seg);
    let Some(&first_seg) = stages.first() else {
        return false;
    };
    let toks = split_pipe_stage_tokens(first_seg);
    if toks.len() < 2 {
        return false;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    if !matches!(exe, "grep" | "egrep" | "fgrep" | "rg") {
        return false;
    }
    for t in &toks[1..] {
        if t == "--" {
            break;
        }
        if t == "--count" {
            return true;
        }
        if t.starts_with('-') && !t.starts_with("--") && t[1..].bytes().any(|b| b == b'c') {
            return true;
        }
    }
    false
}

fn is_inverted_filter_grep_seg(seg: &str) -> bool {
    let stages = split_unquoted_pipes(seg);
    let Some(&first_seg) = stages.first() else {
        return false;
    };
    let toks = split_pipe_stage_tokens(first_seg);
    if toks.len() < 2 {
        return false;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    if !matches!(exe, "grep" | "egrep" | "fgrep") {
        return false;
    }
    for &st in &stages[1..] {
        let stoks = split_pipe_stage_tokens(st);
        let Some(sexe) = stoks.first().map(|s| s.rsplit('/').next().unwrap_or(s.as_str())) else {
            continue;
        };
        if matches!(sexe, "rg") {
            return false;
        }
        if matches!(sexe, "grep" | "egrep" | "fgrep") {
            let stage_has_v = stoks[1..].iter().any(|t| {
                t == "--invert-match"
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].bytes().any(|b| b == b'v'))
            });
            if !stage_has_v {
                return false;
            }
        }
    }
    let mut has_v = false;
    for t in &toks[1..] {
        if t == "--" {
            break;
        }
        if t == "--invert-match" {
            has_v = true;
            continue;
        }
        if t.starts_with("--") {
            if matches!(
                t.as_str(),
                "--line-number"
                    | "--files-with-matches"
                    | "--files-without-match"
                    | "--count"
                    | "--recursive"
                    | "--with-filename"
                    | "--only-matching"
            ) {
                return false;
            }
        } else if t.starts_with('-') && t.len() > 1 {
            for b in t[1..].bytes() {
                if b == b'v' {
                    has_v = true;
                } else if matches!(b, b'n' | b'l' | b'L' | b'c' | b'r' | b'R' | b'H' | b'o' | b'f') {
                    return false;
                }
            }
        }
    }
    has_v
}

#[allow(dead_code)]
fn extract_bash_read_path(seg: &str) -> Option<String> {
    let empty = HashMap::new();
    extract_bash_read_path_with_vars(seg, &empty)
}

fn extract_bash_read_path_with_vars(seg: &str, vars: &HashMap<String, String>) -> Option<String> {
    let stages = split_unquoted_pipes(seg);
    let first_seg = *stages.first()?;
    let toks = split_pipe_stage_tokens(first_seg);
    if toks.is_empty() {
        return None;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());

    if toks
        .iter()
        .any(|t| t == ">" || t == ">>" || t.starts_with(">>") || t.starts_with("<<") || t.starts_with('>'))
    {
        return None;
    }

    if matches!(exe, "awk" | "gawk" | "mawk") {

        for &st in &stages[1..] {
            let stoks = split_pipe_stage_tokens(st);
            let Some(sexe) = stoks.first().map(|s| s.rsplit('/').next().unwrap_or(s.as_str())) else {
                continue;
            };
            if matches!(sexe, "rg" | "grep" | "egrep" | "fgrep" | "wc") {
                return None;
            }
        }
        return parse_awk_read_stage(first_seg, vars).map(|(p, _)| p);
    }

    if matches!(exe, "grep" | "egrep" | "fgrep") {

        for &st in &stages[1..] {
            let stoks = split_pipe_stage_tokens(st);
            let Some(sexe) = stoks.first().map(|s| s.rsplit('/').next().unwrap_or(s.as_str())) else {
                continue;
            };
            if matches!(sexe, "rg" | "wc") {
                return None;
            }
            if matches!(sexe, "grep" | "egrep" | "fgrep") {
                let stage_has_v = stoks[1..].iter().any(|t| {
                    t == "--invert-match"
                        || (t.starts_with('-') && !t.starts_with("--") && t[1..].bytes().any(|b| b == b'v'))
                });
                if !stage_has_v {
                    return None;
                }
            }
        }
        let mut has_invert = false;
        let mut has_pattern_flag = false;
        let mut positional: Vec<&str> = Vec::new();
        let mut i = 1usize;
        while i < toks.len() {
            let t = toks[i].as_str();
            if t == "--invert-match" {
                has_invert = true;
                i += 1;
                continue;
            }
            if matches!(t, "-f" | "--file") || t.starts_with("--file=") {
                return None;
            }
            if matches!(t, "-e" | "--regexp") {
                has_pattern_flag = true;
                i += 2;
                continue;
            }
            if t.starts_with("--regexp=") || (t.starts_with("-e") && t.len() > 2) {
                has_pattern_flag = true;
                i += 1;
                continue;
            }
            if t == "--" {
                for rem in &toks[i + 1..] {
                    positional.push(rem.as_str());
                }
                break;
            }
            if t.starts_with('-') && t.len() > 1 {
                if t.starts_with("--") {
                    if matches!(
                        t,
                        "--line-number"
                            | "--files-with-matches"
                            | "--files-without-match"
                            | "--count"
                            | "--recursive"
                            | "--with-filename"
                            | "--only-matching"
                    ) {
                        return None;
                    }
                } else {
                    for b in t[1..].bytes() {
                        if b == b'v' {
                            has_invert = true;
                        } else if matches!(b, b'n' | b'l' | b'L' | b'c' | b'r' | b'R' | b'H' | b'o' | b'f') {
                            return None;
                        }
                    }
                }
                i += 1;
                continue;
            }
            positional.push(t);
            i += 1;
        }
        if !has_invert {
            return None;
        }
        let file_args = if has_pattern_flag {
            &positional[..]
        } else if positional.len() >= 2 {
            &positional[1..]
        } else {
            return None;
        };
        if file_args.len() != 1 {
            return None;
        }
        let f = resolve_shell_var(file_args[0], vars);
        if f.contains('*') || f.contains('?') || f.contains('[') {
            return None;
        }
        let low = f.to_ascii_lowercase();
        if low.ends_with(".log") || low.ends_with(".ndjson") || low.contains("/var/log/") {
            return None;
        }
        if is_known_code_source_ext(&low) {
            return Some(f.to_string());
        }
        return None;
    }

    if !matches!(exe, "cat" | "nl" | "sed" | "head" | "tail" | "bat") {
        return None;
    }
    for t in toks[1..].iter().rev() {
        let clean = resolve_shell_var(t, vars);
        if clean.starts_with('-') || clean.is_empty() {
            continue;
        }
        let low = clean.to_ascii_lowercase();
        if low.ends_with(".log") || low.ends_with(".ndjson") || low.contains("/var/log/") {
            return None;
        }
        if is_known_code_source_ext(&low)
            || low.ends_with(".toml")
            || low.ends_with(".yaml")
            || low.ends_with(".yml")
            || low.ends_with(".json")
            || low.ends_with(".md")
            || low.ends_with(".rst")
            || low.ends_with(".lock")
        {
            return Some(clean.to_string());
        }
    }
    None
}

#[allow(dead_code)]
fn is_any_file_read_cmd(seg: &str) -> bool {
    let empty = HashMap::new();
    is_any_file_read_cmd_with_vars(seg, &empty)
}

fn is_any_file_read_cmd_with_vars(seg: &str, vars: &HashMap<String, String>) -> bool {
    let stages = split_unquoted_pipes(seg);
    let first_seg = stages.first().copied().unwrap_or(seg).trim();
    let toks = split_pipe_stage_tokens(first_seg);
    if toks.len() < 2 {
        return false;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    if matches!(exe, "awk" | "gawk" | "mawk") {
        return extract_bash_read_path_with_vars(seg, vars).is_some();
    }
    if !matches!(exe, "cat" | "nl" | "sed" | "head" | "tail" | "bat") {
        return false;
    }
    if toks
        .iter()
        .any(|t| t == ">" || t == ">>" || t.starts_with(">>") || t.starts_with("<<") || t.starts_with('>'))
    {
        return false;
    }
    let mut has_path_arg = false;
    for t in &toks[1..] {
        let clean = resolve_shell_var(t, vars);
        if clean.starts_with('-') || clean.is_empty() {
            continue;
        }

        if exe == "sed" && clean.ends_with('p') && clean.as_bytes()[0].is_ascii_digit() {
            continue;
        }
        let low = clean.to_ascii_lowercase();
        if low.ends_with(".log") || low.ends_with(".ndjson") || low.contains("/var/log/") {
            return false;
        }
        has_path_arg = true;
    }
    has_path_arg
}

fn extract_curl_source_path(seg: &str) -> Option<String> {
    let first_seg = seg.split('|').next().unwrap_or(seg).trim();
    let toks: Vec<&str> = first_seg.split_whitespace().collect();
    if toks.len() < 2 {
        return None;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0]);
    if !matches!(exe, "curl" | "wget") {
        return None;
    }

    if toks
        .iter()
        .any(|&t| t == ">" || t == ">>" || t.starts_with(">>") || t.starts_with("<<") || t.starts_with('>'))
    {
        return None;
    }

    let mut i = 1usize;
    while i < toks.len() {
        let t = toks[i];
        if exe == "curl" {
            if matches!(
                t,
                "-o" | "--output"
                    | "-O"
                    | "--remote-name"
                    | "-I"
                    | "--head"
                    | "-d"
                    | "--data"
                    | "--data-raw"
                    | "--data-binary"
                    | "--data-urlencode"
                    | "-F"
                    | "--form"
            ) || t.starts_with("--output=")
            {
                return None;
            }
            if matches!(t, "-X" | "--request") {
                if let Some(&method) = toks.get(i + 1) {
                    if !method.trim_matches(|c| c == '\'' || c == '"').eq_ignore_ascii_case("GET") {
                        return None;
                    }
                    i += 2;
                    continue;
                }
            }
        } else {

            if matches!(t, "-O" | "--output-document") {
                if let Some(&dest) = toks.get(i + 1) {
                    if dest != "-" {
                        return None;
                    }
                    i += 2;
                    continue;
                }
            } else if let Some(dest) = t.strip_prefix("--output-document=") {
                if dest != "-" {
                    return None;
                }
            }
        }
        i += 1;
    }

    for &t in &toks[1..] {
        let clean = t.trim_matches(|c| c == '\'' || c == '"');
        let Some((_, after_scheme)) = clean.split_once("://") else {
            continue;
        };
        if !(clean.starts_with("http://") || clean.starts_with("https://")) {
            continue;
        }
        let no_frag = after_scheme.split('#').next().unwrap_or(after_scheme);
        let no_query = no_frag.split('?').next().unwrap_or(no_frag);
        let Some((_, path)) = no_query.split_once('/') else {
            continue;
        };
        if path.is_empty() {
            continue;
        }
        let low = path.to_ascii_lowercase();
        if low.ends_with(".java")
            || low.ends_with(".py")
            || low.ends_with(".rs")
            || low.ends_with(".ts")
            || low.ends_with(".tsx")
            || low.ends_with(".js")
            || low.ends_with(".jsx")
            || low.ends_with(".go")
            || low.ends_with(".c")
            || low.ends_with(".cpp")
            || low.ends_with(".h")
            || low.ends_with(".hpp")
            || low.ends_with(".md")
            || low.ends_with(".rst")
            || low.ends_with(".json")
            || low.ends_with(".yaml")
            || low.ends_with(".yml")
            || low.ends_with(".toml")
            || low.ends_with(".xml")
        {
            return Some(path.to_string());
        }
    }
    None
}

fn looks_like_curl_error_or_html_page(cleaned: &str) -> bool {
    let mut he = cleaned.len().min(2000);
    while he > 0 && !cleaned.is_char_boundary(he) {
        he -= 1;
    }
    let head_trim = cleaned[..he].trim_start();
    let head_low = head_trim.to_ascii_lowercase();
    if head_low.starts_with("<!doctype html")
        || head_low.starts_with("<html")
        || head_low.starts_with("curl:")
        || head_low.starts_with("wget:")
        || head_low.starts_with("404:")
        || head_low.starts_with("404 ")
        || head_low.contains("<title>404")
        || head_low.contains("<title>403")
        || head_low.contains("<title>500")
        || head_low.contains("<title>502")
        || head_low.contains("<title>503")
        || head_low.contains("<title>page not found")
        || head_low.contains("<title>not found")
        || (head_low.contains("<html")
            && (head_low.contains("404")
                || head_low.contains("not found")
                || head_low.contains("access denied")))
    {
        return true;
    }
    if let Some(first_line) = head_trim.lines().next() {
        let fl = first_line.trim();
        if fl.starts_with("HTTP/") && (fl.contains(" 40") || fl.contains(" 50")) {
            return true;
        }
    }
    false
}

#[allow(dead_code)]
fn classify_single_cmd(seg_orig: &str) -> Option<CmdKind> {
    let empty = HashMap::new();
    classify_single_cmd_with_vars(seg_orig, &empty)
}

fn classify_single_cmd_with_vars(
    seg_orig: &str,
    vars: &HashMap<String, String>,
) -> Option<CmdKind> {
    let seg_low = seg_orig.to_ascii_lowercase();
    let first_tok = seg_low.split_whitespace().next().unwrap_or("");
    let first_exe = exe_basename_no_win_ext(first_tok);

    if let Some(sub) = git_subcommand(&seg_low) {
        return match sub {
            "diff" | "show" => Some(CmdKind::GitDiff),
            "status" => Some(CmdKind::GitStatus),
            "log" | "shortlog" => Some(CmdKind::GitLog),
            "grep" => Some(CmdKind::Search),
            _ => None,
        };
    }

    if extract_bash_read_path_with_vars(seg_orig, vars).is_some() {
        return Some(CmdKind::FileReadBash);
    }

    let is_mvn = has_cmd_token(&seg_low, "mvn") || has_cmd_token(&seg_low, "mvnw");
    let is_gradle = has_cmd_token(&seg_low, "gradle") || has_cmd_token(&seg_low, "gradlew");
    if has_cmd_token(&seg_low, "pytest")
        || seg_low.contains("cargo test")
        || seg_low.contains("cargo nextest")
        || seg_low.contains("go test")
        || has_pkg_script_prefix(&seg_low, "test")
        || seg_low.contains("deno test")
        || has_cmd_token(&seg_low, "jest")
        || has_cmd_token(&seg_low, "vitest")
        || has_cmd_token(&seg_low, "mocha")
        || has_cmd_token(&seg_low, "ava")
        || has_cmd_token(&seg_low, "unittest")
        || seg_low.contains("node --test")
        || seg_low.contains("make test")
        || seg_low.contains("dotnet test")
        || seg_low.contains("swift test")
        || seg_low.contains("zig test")
        || seg_low.contains("zig build test")
        || seg_low.contains("mix test")
        || seg_low.contains("flutter test")
        || seg_low.contains("sbt test")
        || seg_low.contains("gleam test")
        || seg_low.contains("cabal test")
        || seg_low.contains("stack test")
        || seg_low.contains("dune test")
        || seg_low.contains("dune runtest")
        || seg_low.contains("rebar3 eunit")
        || seg_low.contains("rebar3 ct")
        || seg_low.contains("lein test")
        || (has_cmd_token(&seg_low, "clj") && seg_low.contains("test"))
        || seg_low.contains("dart test")
        || seg_low.contains("forge test")
        || (has_cmd_token(&seg_low, "hardhat") && has_cmd_token(&seg_low, "test"))
        || has_cmd_token(&seg_low, "busted")
        || (has_cmd_token(&seg_low, "julia") && seg_low.contains("test"))
        || (has_cmd_token(&seg_low, "rscript") && (seg_low.contains("testthat") || seg_low.contains("test")))
        || has_cmd_token(&seg_low, "prove")
        || has_cmd_token(&seg_low, "bats")
        || seg_low.contains("nix flake check")
        || seg_low.contains("bazel test")
        || seg_low.contains("bazelisk test")
        || has_cmd_token(&seg_low, "ctest")
        || has_cmd_token(&seg_low, "playwright")
        || (is_mvn && (has_cmd_token(&seg_low, "test") || has_cmd_token(&seg_low, "verify")))
        || (is_gradle && has_cmd_token(&seg_low, "test"))
        || has_cmd_token(&seg_low, "tox")
        || has_cmd_token(&seg_low, "nox")
        || has_cmd_token(&seg_low, "rspec")
        || has_cmd_token(&seg_low, "phpunit")
        || is_python_verify_script_cmd(&seg_low, first_exe)
        || (has_cmd_token(&seg_low, "tap")
            && matches!(first_exe, "tap" | "npx" | "pnpm" | "yarn" | "node"))
    {
        return Some(CmdKind::TestRunner);
    }

    if seg_low.contains("cargo build")
        || seg_low.contains("cargo check")
        || seg_low.contains("cargo clippy")
        || seg_low.contains("cargo fmt")
        || has_cmd_token(&seg_low, "rustc")
        || has_cmd_token(&seg_low, "tsc")
        || has_cmd_token(&seg_low, "ruff")
        || has_cmd_token(&seg_low, "eslint")
        || has_cmd_token(&seg_low, "flake8")
        || has_cmd_token(&seg_low, "mypy")
        || has_cmd_token(&seg_low, "pyright")
        || has_cmd_token(&seg_low, "pylint")
        || has_cmd_token(&seg_low, "rubocop")
        || has_cmd_token(&seg_low, "biome")
        || has_cmd_token(&seg_low, "oxlint")
        || has_cmd_token(&seg_low, "golangci-lint")
        || has_cmd_token(&seg_low, "gofmt")
        || seg_low.contains("go build")
        || seg_low.contains("go vet")
        || seg_low.contains("dotnet build")
        || seg_low.contains("swift build")
        || seg_low.contains("zig build")
        || seg_low.contains("flutter build")
        || seg_low.contains("gleam build")
        || seg_low.contains("gleam check")
        || seg_low.contains("cabal build")
        || seg_low.contains("stack build")
        || has_cmd_token(&seg_low, "ghc")
        || seg_low.contains("dune build")
        || seg_low.contains("rebar3 compile")
        || seg_low.contains("dart analyze")
        || seg_low.contains("dart compile")
        || seg_low.contains("forge build")
        || (has_cmd_token(&seg_low, "hardhat") && has_cmd_token(&seg_low, "compile"))
        || seg_low.contains("nix build")
        || has_cmd_token(&seg_low, "buf")
        || has_cmd_token(&seg_low, "protoc")
        || has_cmd_token(&seg_low, "sqlfluff")
        || has_cmd_token(&seg_low, "phpstan")
        || has_cmd_token(&seg_low, "psalm")
        || has_cmd_token(&seg_low, "ktlint")
        || has_cmd_token(&seg_low, "detekt")
        || has_cmd_token(&seg_low, "swiftlint")
        || has_cmd_token(&seg_low, "clang-tidy")
        || has_cmd_token(&seg_low, "cppcheck")
        || has_cmd_token(&seg_low, "verilator")
        || has_cmd_token(&seg_low, "iverilog")
        || has_cmd_token(&seg_low, "ninja")
        || has_cmd_token(&seg_low, "bazel")
        || has_cmd_token(&seg_low, "sbt")
        || has_pkg_script_prefix(&seg_low, "build")
        || has_pkg_script_prefix(&seg_low, "lint")
        || has_pkg_script_prefix(&seg_low, "typecheck")
        || has_cmd_token(&seg_low, "vite")
        || has_cmd_token(&seg_low, "webpack")
        || has_cmd_token(&seg_low, "esbuild")
        || seg_low.contains("next build")
        || is_mvn
        || is_gradle
        || has_cmd_token(&seg_low, "make")
        || has_cmd_token(&seg_low, "cmake")
        || has_cmd_token(&seg_low, "gcc")
        || has_cmd_token(&seg_low, "g++")
        || has_cmd_token(&seg_low, "clang")
        || has_cmd_token(&seg_low, "clang++")
        || matches!(first_exe, "cc" | "c++")
    {
        return Some(CmdKind::BuildLint);
    }

    if seg_low.contains("npm install")
        || seg_low.contains("npm ci")
        || seg_low.contains("pnpm install")
        || seg_low.contains("yarn install")
        || seg_low.contains("yarn add")
        || seg_low.contains("pip install")
        || seg_low.contains("uv pip")
        || seg_low.contains("uv sync")
        || seg_low.contains("uv add")
        || seg_low.contains("poetry install")
        || seg_low.contains("composer install")
        || seg_low.contains("composer update")
        || seg_low.contains("composer require")
        || seg_low.contains("cargo fetch")
        || seg_low.contains("cargo install")
        || seg_low.contains("go mod download")
        || seg_low.contains("docker build")
        || seg_low.contains("docker compose build")
        || seg_low.contains("podman build")
        || has_cmd_token(&seg_low, "apt-get")
        || seg_low.contains("apt install")
        || seg_low.contains("apk add")
        || seg_low.contains("brew install")
        || has_cmd_token(&seg_low, "helm")
        || has_cmd_token(&seg_low, "kustomize")
        || ((has_cmd_token(&seg_low, "kubectl") && (seg_low.contains("apply") || seg_low.contains("rollout"))))
        || ((has_cmd_token(&seg_low, "terraform") || has_cmd_token(&seg_low, "tofu"))
            && !seg_low.contains("-json")
            && !seg_low.contains("| jq")
            && !has_cmd_token(&seg_low, "show")
            && !has_cmd_token(&seg_low, "output")
            && !seg_low.contains("state pull"))
    {
        return Some(CmdKind::PackageInstall);
    }

    if matches!(first_exe, "rg" | "grep" | "egrep" | "fgrep") {
        if is_count_only_grep_seg(seg_orig) || is_inverted_filter_grep_seg(seg_orig) {
            return None;
        }
        return Some(CmdKind::Search);
    }
    if matches!(first_exe, "find" | "fd" | "ls" | "tree")
        || seg_low.contains("xargs grep")
        || seg_low.contains("xargs rg")
        || seg_low.contains("xargs -0 grep")
    {
        return Some(CmdKind::Search);
    }

    None
}

fn is_cargo_fmt_diff_header(line: &str) -> bool {
    line.starts_with("Diff in ") && (line.contains(" at line ") || line.ends_with(':'))
}

fn has_non_git_unified_diff(cleaned: &str) -> bool {
    let mut saw_minus = 0usize;
    let mut saw_plus = 0usize;
    let mut saw_cargo_fmt = 0usize;
    for (idx, line) in cleaned.lines().take(200).enumerate() {
        if is_cargo_fmt_diff_header(line) {
            saw_cargo_fmt = idx + 1;
        } else if saw_cargo_fmt > 0
            && (idx + 1) <= saw_cargo_fmt + 12
            && (line.starts_with('-') || line.starts_with('+'))
        {
            return true;
        }
        if line.starts_with("--- ") {
            saw_minus = idx + 1;
            saw_plus = 0;
        } else if saw_minus > 0 && (idx + 1) <= saw_minus + 2 && line.starts_with("+++ ") {
            saw_plus = idx + 1;
        } else if saw_plus > 0 && (idx + 1) <= saw_plus + 4 && line.starts_with("@@ ") {
            return true;
        }
    }
    false
}

fn looks_like_grep_output_line(line: &str) -> bool {
    let off = crate::shield::skip_windows_drive_prefix(line);
    let Some(rel) = line[off..].find(':') else {
        return false;
    };
    let c1 = off + rel;
    if c1 == 0 || c1 > 220 {
        return false;
    }
    let left = &line[..c1];
    if left.contains(' ') || left.starts_with("http") || left.starts_with("ERROR") || left.starts_with("WARN") {
        return false;
    }
    let rest = &line[c1 + 1..];

    if let Some(c2) = rest.find(':') {
        if c2 > 0 && c2 <= 7 && rest[..c2].bytes().all(|b| b.is_ascii_digit()) {

            let after = &rest[c2 + 1..];
            if let Some(c3) = after.find(':') {
                if c3 > 0 && c3 <= 5 && after[..c3].bytes().all(|b| b.is_ascii_digit()) {
                    return false;
                }
            }
            return left.contains('/') || left.contains('\\') || left.contains('.');
        }
    }
    false
}

fn has_ls_long_content(cleaned: &str) -> bool {
    let mut long_hits = 0usize;
    for line in cleaned.lines().take(15) {
        if crate::search_filter::is_ls_long_line(line) {
            long_hits += 1;
            if long_hits >= 5 {
                return true;
            }
        }
    }
    false
}

fn has_git_log_content(cleaned: &str) -> bool {
    let mut oneline_hits = 0usize;
    let mut commit_hdr_hits = 0usize;
    for line in cleaned.lines().take(60) {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("commit ") {
            let hash = rest.split_whitespace().next().unwrap_or("");
            if hash.len() >= 32 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                commit_hdr_hits += 1;
                if commit_hdr_hits >= 3 {
                    return true;
                }
            }
        } else if let Some((tok, rest)) = t.split_once(' ') {
            let rt = rest.trim_start();
            let looks_like_blame = rt.starts_with('(') || (rt.contains(" (") && rt.contains(") "));
            if !looks_like_blame
                && (7..=40).contains(&tok.len())
                && !rt.is_empty()
                && tok.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                && tok.bytes().any(|b| b.is_ascii_digit())
            {
                oneline_hits += 1;
                if oneline_hits >= 8 {
                    return true;
                }
            }
        }
    }
    false
}

fn has_grep_shape_dominance(cleaned: &str) -> bool {
    let mut non_empty = 0usize;
    let mut grep_hits = 0usize;
    for line in cleaned.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        non_empty += 1;
        if looks_like_grep_output_line(line) {
            grep_hits += 1;
        }
        if non_empty >= 40 {
            break;
        }
    }
    grep_hits >= 6 && non_empty > 0 && (grep_hits * 100 / non_empty) >= 35
}

fn has_test_runner_content_markers(cleaned: &str) -> bool {
    let mut he = cleaned.len().min(4000);
    while he > 0 && !cleaned.is_char_boundary(he) {
        he -= 1;
    }
    let head = &cleaned[..he];
    let tail_start = cleaned.len().saturating_sub(2500);

    let mut ts = tail_start;
    while ts < cleaned.len() && !cleaned.is_char_boundary(ts) {
        ts += 1;
    }
    let tail = &cleaned[ts..];

    let check = |s: &str| {
        s.contains("test session starts")
            || (s.contains("::test_") && s.contains(" PASSED"))
            || (s.contains("running ") && s.contains("test result:"))
            || s.contains("Test Suites:")
            || s.contains("TAP version ")
            || s.contains("--- PASS:")
            || s.contains("--- FAIL:")
            || s.contains("=== RUN ")
            || s.starts_with("ok  \t")
            || s.contains("\nok  \t")
            || s.starts_with("ok\t")
            || s.contains("\nok\t")
            || (s.contains("Tests run:") && s.contains("[INFO]"))
            || s.contains("Test Files  ")
            || (s.contains("# tests ") && (s.contains("# pass ") || s.contains("# fail ")))
    };

    let has_pytest_banner = |s: &str| {
        s.lines().any(|l| {
            let t = l.trim();
            let low = t.to_ascii_lowercase();
            t.starts_with("===")
                && t.ends_with("===")
                && (low.contains(" passed") || low.contains(" failed") || low.contains(" error"))
                && low.contains(" in ")
        })
    };

    let mut passing_hits = 0usize;
    let mut py_warn_hits = 0usize;
    for l in cleaned.lines().take(60) {
        let t = l.trim();
        let is_unambiguous_runner_pass = (t.starts_with("test ")
            && (t.ends_with("... ok") || t.ends_with("... ignored")))
            || t.starts_with("--- PASS:")
            || ((t.starts_with("✓ ") || t.starts_with("✔ ") || t.starts_with("√ "))
                && (t.ends_with("ms)") || t.ends_with("s)"))
                && !t.contains("FAIL")
                && !t.contains("ERROR"))
            || (t.contains("::")
                && (t.contains(" PASSED") || t.contains(" SKIPPED") || t.contains(" XFAIL"))
                && !t.contains(" FAILED")
                && !t.contains(" ERROR"))
            || t.strip_prefix("ok ")
                .map_or(false, |r| r.trim_start().bytes().next().map_or(false, |b| b.is_ascii_digit()));
        if is_unambiguous_runner_pass {
            passing_hits += 1;
            if passing_hits >= 3 {
                return true;
            }
        }
        if is_py_warning_line(t) {
            py_warn_hits += 1;
            if py_warn_hits >= 3 {
                return true;
            }
        }
    }

    check(head)
        || check(tail)
        || has_pytest_banner(tail)
        || (head.contains("running ") && tail.contains("test result:"))
        || (head.contains("::test_") && (tail.contains("PASSED") || tail.contains("FAILED")))
}

fn kind_priority(k: CmdKind) -> u8 {
    match k {
        CmdKind::TestRunner => 8,
        CmdKind::BuildLint => 7,
        CmdKind::GitDiff => 6,
        CmdKind::PackageInstall => 5,
        CmdKind::Search => 4,
        CmdKind::GitLog => 3,
        CmdKind::GitStatus => 2,
        CmdKind::FileReadBash => 1,
        CmdKind::Generic => 0,
    }
}

pub fn detect_cmd_kind(cmd: Option<&str>, cleaned: &str) -> CmdKind {
    let unwrapped = unwrap_shell_cmd(cmd.unwrap_or(""));
    let segs = split_shell_commands(&unwrapped);
    let vars = collect_shell_var_assignments(&segs);

    let mut seg_kinds: Vec<CmdKind> = Vec::with_capacity(segs.len());
    let mut has_read_seg = false;
    let mut has_any_read_seg = false;
    let mut has_test_or_build_seg = false;
    let mut checked_curl_guard: Option<bool> = None;
    for &seg in &segs {
        if is_any_file_read_cmd_with_vars(seg, &vars) {
            has_any_read_seg = true;
        }
        if let Some(k) = classify_single_cmd_with_vars(seg, &vars) {
            if k == CmdKind::FileReadBash {
                has_read_seg = true;
                has_any_read_seg = true;
            }
            if matches!(k, CmdKind::TestRunner | CmdKind::BuildLint) {
                has_test_or_build_seg = true;
            }
            seg_kinds.push(k);
        } else if extract_curl_source_path(seg).is_some() {
            let allow_curl_fold = *checked_curl_guard.get_or_insert_with(|| {
                cleaned.lines().count() > 35 && !looks_like_curl_error_or_html_page(cleaned)
            });
            if allow_curl_fold {
                has_read_seg = true;
                has_any_read_seg = true;
                seg_kinds.push(CmdKind::FileReadBash);
            }
        }
    }

    if cleaned.starts_with("diff --git ")
        || cleaned.contains("\ndiff --git ")
        || has_non_git_unified_diff(cleaned)
    {
        return CmdKind::GitDiff;
    }

    if !has_any_read_seg && has_test_runner_content_markers(cleaned) {
        return CmdKind::TestRunner;
    }

    if !has_test_or_build_seg
        && !has_any_read_seg
        && (has_grep_shape_dominance(cleaned) || has_ls_long_content(cleaned))
    {
        return CmdKind::Search;
    }

    if has_any_read_seg || (has_read_seg && !cleaned.contains("On branch ")) {
        return CmdKind::FileReadBash;
    }
    let gutter_sample: Vec<&str> = cleaned.lines().take(48).collect();
    if detect_gutter_kind(&gutter_sample) == GutterKind::Arrow {
        return CmdKind::FileReadBash;
    }
    if cleaned.contains("apiVersion:") && cleaned.contains("managedFields:") {
        return CmdKind::FileReadBash;
    }

    let trimmed_start = cleaned.trim_start();
    if (trimmed_start.starts_with('{') || trimmed_start.starts_with('['))
        && cleaned.lines().take(13).count() > 12
    {
        return CmdKind::Generic;
    }

    if let Some(&best) = seg_kinds.iter().max_by_key(|&&k| kind_priority(k)) {
        return best;
    }

    let mut se = cleaned.len().min(3000);
    while se > 0 && !cleaned.is_char_boundary(se) {
        se -= 1;
    }
    let sample = &cleaned[..se];
    if (sample.contains("Compiling ") && (sample.contains("Finished ") || sample.contains("error[")))
        || (sample.contains("  --> ") && (sample.contains("warning:") || sample.contains("error[E")))
        || sample.contains("[INFO] --- ")
        || sample.contains("[INFO] Scanning for projects")
        || sample.contains("[WARNING] Some problems were encountered")
        || sample.contains("[INFO] BUILD ")
    {
        return CmdKind::BuildLint;
    }
    if sample.contains("On branch ")
        && (sample.contains("Changes not staged")
            || sample.contains("Untracked files")
            || sample.contains("Changes to be committed"))
    {
        return CmdKind::GitStatus;
    }
    if has_git_log_content(cleaned) {
        return CmdKind::GitLog;
    }
    if (sample.contains("Collecting ") && sample.contains("Successfully installed"))
        || (sample.contains("#1 [") && (sample.contains("DONE ") || sample.contains("CACHED")))
        || (sample.contains("Reading package lists...") && sample.contains("Unpacking "))
        || sample.contains(": Refreshing state...")
        || sample.matches("npm warn deprecated ").count() >= 3
        || sample.matches("npm WARN deprecated ").count() >= 3
        || (sample.contains("added ")
            && (sample.contains(" packages in ") || sample.contains(" packages, and audited ")))
    {
        return CmdKind::PackageInstall;
    }

    CmdKind::Generic
}

fn is_short_git_status_line(line: &str) -> bool {
    let b = line.as_bytes();
    if line.starts_with("## ") {
        return true;
    }
    if b.len() >= 4
        && matches!(b[0], b' ' | b'M' | b'A' | b'D' | b'R' | b'C' | b'U' | b'?')
        && matches!(b[1], b' ' | b'M' | b'A' | b'D' | b'R' | b'C' | b'U' | b'?')
        && (b[0] != b' ' || b[1] != b' ')
        && b[2] == b' '
    {
        return true;
    }
    false
}

fn parse_head_tail_sed_pipe_limit(stage: &str) -> Option<(Option<usize>, Option<usize>)> {
    let toks = split_pipe_stage_tokens(stage);
    if toks.is_empty() {
        return None;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    let args = &toks[1..];
    match exe {
        "head" | "tail" => {
            let is_tail = exe == "tail";
            let mut start_line: Option<usize> = if is_tail { None } else { Some(1) };
            let mut limit: Option<usize> = Some(10);
            let mut i = 0usize;
            while i < args.len() {
                let a = args[i].as_str();
                if a == "-n" || a == "--lines" {
                    let v = args.get(i + 1)?;
                    if is_tail && v.starts_with('+') {
                        start_line = v[1..].parse::<usize>().ok().filter(|&n| n >= 1);
                        limit = None;
                    } else {
                        limit = v.parse::<usize>().ok().filter(|&n| n >= 1);
                    }
                    i += 2;
                    continue;
                }
                if let Some(rest) = a.strip_prefix("-n").or_else(|| a.strip_prefix("--lines=")) {
                    if is_tail && rest.starts_with('+') {
                        start_line = rest[1..].parse::<usize>().ok().filter(|&n| n >= 1);
                        limit = None;
                    } else {
                        limit = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                    }
                    i += 1;
                    continue;
                }
                if a.starts_with('-') && a.len() > 1 && a[1..].bytes().all(|b| b.is_ascii_digit()) {
                    limit = a[1..].parse::<usize>().ok().filter(|&n| n >= 1);
                    i += 1;
                    continue;
                }
                return None;
            }
            Some((start_line, limit))
        }
        "sed" => {
            let mut quiet = false;
            let mut expr: Option<&str> = None;
            let mut i = 0usize;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-n" | "--quiet" | "--silent") {
                    quiet = true;
                    i += 1;
                    continue;
                }
                if a == "-e" || a == "--expression" {
                    expr = args.get(i + 1).map(|s| s.as_str());
                    i += 2;
                    continue;
                }
                if a.starts_with('-') {
                    return None;
                }
                if expr.is_none() {
                    expr = Some(a);
                } else {
                    return None;
                }
                i += 1;
            }
            if !quiet {
                return None;
            }
            let (st, lim) = parse_simple_sed_range_cmd(expr?)?;
            Some((Some(st), lim))
        }
        _ => None,
    }
}

fn parse_bounded_read_seg_with_vars(
    seg: &str,
    vars: &HashMap<String, String>,
) -> Option<(String, Option<usize>, Option<usize>)> {
    if !seg.contains('|') {
        if let Some((path, sl, lim)) = parse_compound_read_seg(seg) {
            return lim.map(|l| (path, sl, Some(l)));
        }
        if let Some((path, is_bounded)) = parse_awk_read_stage(seg, vars) {
            if is_bounded {
                return Some((path, Some(1), Some(200)));
            }
        }
        return None;
    }
    let stages = split_unquoted_pipes(seg);
    if stages.len() < 2 {
        return None;
    }
    let (path, mut start_line, mut limit) = if let Some(parsed) = parse_compound_read_seg(stages[0]) {
        parsed
    } else if let Some((ap, is_bounded)) = parse_awk_read_stage(stages[0], vars) {
        (ap, Some(1), if is_bounded { Some(200) } else { None })
    } else if let Some(gp) = extract_bash_read_path_with_vars(seg, vars) {

        (gp, Some(1), None)
    } else {
        return None;
    };
    for &st in &stages[1..] {
        let stoks = split_pipe_stage_tokens(st);
        let Some(sexe) = stoks.first().map(|s| s.rsplit('/').next().unwrap_or(s.as_str())) else {
            continue;
        };
        if matches!(sexe, "rg" | "wc") {
            return None;
        }
        if matches!(sexe, "grep" | "egrep" | "fgrep") {

            let stage_has_v = stoks[1..].iter().any(|t| {
                t == "--invert-match"
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].bytes().any(|b| b == b'v'))
            });
            if !stage_has_v {
                return None;
            }
            continue;
        }
        if matches!(sexe, "head" | "tail" | "sed") {
            if let Some((sl2, lim2)) = parse_head_tail_sed_pipe_limit(st) {
                if let Some(l2) = lim2 {
                    limit = Some(limit.map_or(l2, |l1| l1.min(l2)));
                }
                if start_line.unwrap_or(1) == 1 && sl2.is_some() {
                    start_line = sl2;
                }
            } else {
                return None;
            }
        } else if !matches!(sexe, "nl" | "cut" | "tr" | "cat" | "expand") {
            return None;
        }
    }
    limit.map(|l| (path, start_line, Some(l)))
}

fn is_sequential_numbered_code_span(span: &[&str]) -> bool {
    if span.len() < 8 {
        return false;
    }
    fn parse_bare_num(line: &str) -> Option<(usize, &str)> {
        let b = line.as_bytes();
        let d = b.iter().take_while(|c| c.is_ascii_digit()).count();
        if (1..=7).contains(&d) && b.get(d) == Some(&b':') {
            let num = line[..d].parse::<usize>().ok()?;
            Some((num, &line[d + 1..]))
        } else {
            None
        }
    }
    let mut prev: Option<usize> = None;
    let mut start_num: Option<usize> = None;
    let mut num_lines = 0usize;
    let mut step1_edges = 0usize;
    let mut total_edges = 0usize;
    let mut has_structural = false;
    for &l in span.iter().take(40) {
        if let Some((num, rest)) = parse_bare_num(l) {
            if start_num.is_none() {
                start_num = Some(num);
            }
            let rt = rest.trim();
            if rt.is_empty() || matches!(rt, "{" | "}" | "};" | ");") {
                has_structural = true;
            }
            if let Some(p) = prev {
                total_edges += 1;
                if num == p.saturating_add(1) {
                    step1_edges += 1;
                }
            }
            prev = Some(num);
            num_lines += 1;
        }
    }
    num_lines >= 8
        && total_edges >= 7
        && step1_edges * 4 >= total_edges * 3
        && (start_num.map_or(false, |s| s <= 5) || has_structural)
}

#[inline]
fn is_sql_ascii_table_row(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 12 {
        return false;
    }
    if t.matches(" | ").count() >= 4 {
        return true;
    }
    t.starts_with('|') && t.ends_with('|') && t.bytes().filter(|&b| b == b'|').count() >= 5
}

#[inline]
fn is_sql_table_sep_line(line: &str) -> bool {
    let t = line.trim();
    t.len() >= 10
        && (t.contains("-+-") || t.contains("---+---") || t.contains("+---"))
        && t.bytes().all(|b| matches!(b, b'-' | b'+' | b'|' | b'=' | b' '))
}

fn is_sql_forensic_row(line: &str, lower_buf: &mut String) -> bool {
    lower_buf.clear();
    lower_buf.push_str(line);
    lower_buf.make_ascii_lowercase();
    let low = lower_buf.as_str();
    low.contains("alter table")
        || low.contains("drop table")
        || low.contains("drop index")
        || low.contains("lock table")
        || low.contains("access exclusive")
        || low.contains("deadlock")
        || low.contains("idle in transaction")
        || low.contains("blocking")
        || low.contains("blocked")
        || low.contains("waiting")
        || low.contains("error")
        || low.contains("fatal")
        || low.contains("warn")
        || low.contains("skip_")
        || low.contains("bypass")
        || low.contains("truncate ")
}

fn compress_sql_table_span(
    span: &[&str],
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
) -> Option<String> {
    if span.len() < 8 {
        return None;
    }
    let span_bytes: usize = span.iter().map(|l| l.len() + 1).sum();
    let span_pins = compute_safety_pins(span, PinMode::Log);
    if let Some(tbl) = crate::log_cluster::try_compress_table(
        span,
        span,
        &span_pins,
        doc_focus,
        qscores,
        session,
    ) {
        if tbl.len() + 32 < span_bytes && tbl.contains("| pare recall ") {
            return Some(tbl);
        }
    }

    let mut data_indices: Vec<usize> = Vec::with_capacity(span.len());
    for (idx, &l) in span.iter().enumerate() {
        if is_sql_ascii_table_row(l) {

            if span.get(idx + 1).map_or(false, |nl| is_sql_table_sep_line(nl)) {
                continue;
            }
            data_indices.push(idx);
        }
    }
    if data_indices.len() < 8 {
        return None;
    }

    let mut tpl_counts: HashMap<u64, usize> = HashMap::new();
    let mut row_hashes: Vec<u64> = Vec::with_capacity(data_indices.len());
    for &idx in &data_indices {
        let h = digit_collapse_line_hash_cmd(span[idx]);
        *tpl_counts.entry(h).or_insert(0) += 1;
        row_hashes.push(h);
    }

    let mut keep = vec![true; span.len()];
    let mut seen_tpl: HashSet<u64> = HashSet::new();
    let mut lower_buf = String::with_capacity(256);
    let num_data = data_indices.len();

    for (pos, &idx) in data_indices.iter().enumerate() {
        let h = row_hashes[pos];
        let cnt = tpl_counts.get(&h).copied().unwrap_or(0);
        if cnt < 5 {
            continue;
        }
        let is_first_of_tpl = seen_tpl.insert(h);
        let is_edge = pos < 2 || pos + 1 == num_data;
        let is_focused = !doc_focus.is_empty() && {
            let fh = doc_focus.score_text(span[idx]);
            fh.has_rare_exact_t3 || fh.score >= 3.5
        };
        let is_signal = span_pins[idx]
            || is_edge
            || is_first_of_tpl
            || is_focused
            || is_hard_error_line_buf(span[idx], &mut lower_buf)
            || is_sql_forensic_row(span[idx], &mut lower_buf)
            || is_prompt_injection_line(span[idx].trim());
        if !is_signal {
            keep[idx] = false;
        }
    }

    let dropped = keep.iter().filter(|&&k| !k).count();
    if dropped < 5 {
        return None;
    }
    let out = emit_with_markers(span, &keep, session, "similar SQL table rows");
    if out.len() + 32 < span_bytes && out.contains("| pare recall ") {
        Some(out)
    } else {
        None
    }
}

fn looks_like_embedded_trace_log_line(line: &str, has_log_or_runner_seg: bool) -> bool {
    let t = line.trim();
    if t.len() < 12 {
        return false;
    }

    if t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("pub(crate) ")
        || t.starts_with("def ")
        || t.starts_with("async def ")
        || t.starts_with("class ")
        || t.starts_with("struct ")
        || t.starts_with("pub struct ")
        || t.starts_with("enum ")
        || t.starts_with("impl ")
        || t.starts_with("trait ")
        || t.starts_with("function ")
        || t.starts_with("export ")
        || t.starts_with("const ")
        || t.starts_with("let ")
        || t.starts_with("var ")
        || t.starts_with("type ")
        || t.starts_with("interface ")
        || t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with("use ")
        || t.starts_with("#include")
        || t.starts_with("package ")
        || t.starts_with("func ")
        || t.starts_with("//")
        || t.starts_with("/*")
        || t.starts_with('#')
    {
        return false;
    }
    if t.starts_with('[') && t.contains(']') && !t.ends_with(',') && !t.ends_with(';') {
        return true;
    }

    let tb = t.as_bytes();
    if tb.len() >= 19
        && tb[0].is_ascii_digit()
        && tb[4] == b'-'
        && tb[7] == b'-'
        && (tb[10] == b'T' || tb[10] == b' ')
    {
        return true;
    }
    if tb.len() >= 12
        && tb[0].is_ascii_digit()
        && tb[1].is_ascii_digit()
        && tb[2] == b':'
        && tb[5] == b':'
    {
        return true;
    }
    if t.contains("[CI-TRACE]")
        || t.contains("[RUST-VALIDATOR-CI]")
        || t.contains("worker_probe=")
        || t.contains("pod_probe=")
        || t.contains("status=ok")
        || t.contains("status=progressing")
        || t.contains("shard_")
        || t.starts_with("Compiling ")
        || t.starts_with("Checking ")
        || t.starts_with("Downloading ")
    {
        return true;
    }
    if has_log_or_runner_seg
        && !t.ends_with('{')
        && !t.ends_with('}')
        && !t.ends_with(';')
        && (t.contains('=') || t.ends_with("... ok") || t.ends_with(" ok"))
    {
        return true;
    }
    false
}

fn is_embedded_grep_line(line: &str) -> bool {
    if looks_like_grep_output_line(line) {
        return true;
    }
    let bytes = line.as_bytes();
    let d = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if (1..=7).contains(&d) && matches!(bytes.get(d), Some(b':') | Some(b'-')) && d + 1 < bytes.len() {
        return true;
    }
    false
}

fn collapse_repetitive_trace_runs_in_text(
    text: &str,
    has_log_or_runner_seg: bool,
    doc_focus: &crate::session::DocFocus,
    session: &mut Session,
) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let n = lines.len();
    if n < 8 {
        return None;
    }
    let mut keep = vec![true; n];
    let mut lower_buf = String::with_capacity(256);
    let mut any_dropped = false;
    let mut i = 0usize;
    while i < n {
        if !looks_like_embedded_trace_log_line(lines[i], has_log_or_runner_seg) {
            i += 1;
            continue;
        }
        let h0 = digit_collapse_line_hash_cmd(lines[i]);
        let t0 = line_template_hash(lines[i]);
        let start = i;
        i += 1;
        while i < n
            && looks_like_embedded_trace_log_line(lines[i], has_log_or_runner_seg)
            && (digit_collapse_line_hash_cmd(lines[i]) == h0 || line_template_hash(lines[i]) == t0)
        {
            i += 1;
        }
        let run_len = i - start;
        if run_len >= 8 {
            for k in (start + 2)..(i - 1) {
                let is_focused = !doc_focus.is_empty() && {
                    let fh = doc_focus.score_text(lines[k]);
                    fh.has_rare_exact_t3 || fh.score >= 4.0
                };
                if !is_focused
                    && !is_hard_error_line_buf(lines[k], &mut lower_buf)
                    && !is_ci_group_forensic_line(lines[k], true, &mut lower_buf)
                    && !is_prompt_injection_line(lines[k].trim())
                {
                    keep[k] = false;
                    any_dropped = true;
                }
            }
        }
    }
    if !any_dropped {
        return None;
    }
    let out = emit_with_markers(&lines, &keep, session, "repetitive log/trace lines");
    if out.len() + 32 < text.len() && out.contains("| pare recall ") {
        Some(out)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompoundSubRegionKind {
    SqlTable,
    LogTraceRun,
    GrepBlock,
}

#[allow(clippy::too_many_arguments)]
fn fold_code_span_with_range(
    span_str: &str,
    span_lines: &[&str],
    read_path: Option<&str>,
    compound_range: Option<(Option<usize>, Option<usize>)>,
    has_non_read_noise_seg: bool,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    if !has_non_read_noise_seg
        && span_lines.len() <= 260
        && span_str.len() <= 12500
        && !has_repetitive_boilerplate_headers_cmd(span_lines)
    {
        if let Some((sl, lim)) = compound_range {
            return filter_file_read_with_range_and_query(
                span_str, read_path, sl, lim, session, model, query,
            );
        }
    }
    filter_file_read_with_query(span_str, read_path, None, session, model, query)
}

#[allow(clippy::too_many_arguments)]
fn try_compress_bash_read_subregions(
    body_str: &str,
    body_lines: &[&str],
    cmd_hint: Option<&str>,
    read_path: Option<&str>,
    compound_range: Option<(Option<usize>, Option<usize>)>,
    has_search_seg: bool,
    has_log_or_runner_seg: bool,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> Option<String> {
    let n = body_lines.len();
    if n < 8 {
        return None;
    }

    let mut regions: Vec<(usize, usize, CompoundSubRegionKind)> = Vec::new();
    let mut i = 0usize;
    while i < n {

        if is_sql_ascii_table_row(body_lines[i]) {
            let mut tbl_start = i;
            let mut tbl_end = i;
            let mut row_cnt = 0usize;
            while tbl_end < n {
                let l = body_lines[tbl_end];
                if is_sql_ascii_table_row(l) {
                    row_cnt += 1;
                    tbl_end += 1;
                } else if is_sql_table_sep_line(l) {
                    tbl_end += 1;
                } else {
                    break;
                }
            }
            if row_cnt >= 8 {

                if tbl_start >= 1 && is_sql_table_sep_line(body_lines[tbl_start - 1]) {
                    tbl_start -= 1;
                    if tbl_start >= 1 && body_lines[tbl_start - 1].contains('|') {
                        tbl_start -= 1;
                    }
                }

                if tbl_end < n {
                    let ft = body_lines[tbl_end].trim();
                    if ft.starts_with('(') && ft.ends_with(" rows)") {
                        tbl_end += 1;
                    }
                }

                if let Some(prev) = regions.last() {
                    if tbl_start < prev.1 {
                        tbl_start = prev.1;
                    }
                }
                if tbl_end > tbl_start {
                    regions.push((tbl_start, tbl_end, CompoundSubRegionKind::SqlTable));
                }
                i = tbl_end;
                continue;
            }
        }

        if has_search_seg && is_embedded_grep_line(body_lines[i]) {

            if !looks_like_grep_output_line(body_lines[i]) {
                let mut seq_end = i;
                while seq_end < n
                    && is_embedded_grep_line(body_lines[seq_end])
                    && !looks_like_grep_output_line(body_lines[seq_end])
                {
                    seq_end += 1;
                }
                if seq_end > i && is_sequential_numbered_code_span(&body_lines[i..seq_end]) {
                    i = seq_end;
                    continue;
                }
            }
            let g_start = i;
            let mut g_end = i;
            let mut g_hits = 0usize;
            while g_end < n {
                let l = body_lines[g_end];
                if is_embedded_grep_line(l) {
                    g_hits += 1;
                    g_end += 1;
                } else if l == "--" && g_end + 1 < n && is_embedded_grep_line(body_lines[g_end + 1]) {
                    g_end += 1;
                } else {
                    break;
                }
            }
            if g_hits >= 12 && !is_sequential_numbered_code_span(&body_lines[g_start..g_end]) {
                regions.push((g_start, g_end, CompoundSubRegionKind::GrepBlock));
                i = g_end;
                continue;
            }
        }

        if looks_like_embedded_trace_log_line(body_lines[i], has_log_or_runner_seg) {
            let h0 = digit_collapse_line_hash_cmd(body_lines[i]);
            let t0 = line_template_hash(body_lines[i]);
            let r_start = i;
            let mut r_end = i + 1;
            while r_end < n
                && looks_like_embedded_trace_log_line(body_lines[r_end], has_log_or_runner_seg)
                && (digit_collapse_line_hash_cmd(body_lines[r_end]) == h0
                    || line_template_hash(body_lines[r_end]) == t0)
            {
                r_end += 1;
            }
            if r_end - r_start >= 8 {
                regions.push((r_start, r_end, CompoundSubRegionKind::LogTraceRun));
                i = r_end;
                continue;
            }
        }

        i += 1;
    }

    if regions.is_empty() {
        return None;
    }

    let doc_focus = session.build_doc_focus(body_lines);
    let qscores_opt = query
        .filter(|q| q.has_rich_query)
        .map(|q| QueryScores::compute(body_lines, q));
    let mut lower_buf = String::with_capacity(256);

    let mut region_results: Vec<(usize, usize, String)> = Vec::with_capacity(regions.len());
    let mut any_compressed = false;

    for (rs, re, kind) in regions {
        let span = &body_lines[rs..re];
        let span_str = span.join("\n");
        let compressed_opt = match kind {
            CompoundSubRegionKind::SqlTable => {
                compress_sql_table_span(span, &doc_focus, qscores_opt.as_ref(), session)
            }
            CompoundSubRegionKind::GrepBlock => {
                let filtered = filter_search_output_with_query(&span_str, cmd_hint, session, model, query);
                if filtered.len() + 32 < span_str.len() && filtered.contains("| pare recall ") {
                    Some(filtered)
                } else {
                    None
                }
            }
            CompoundSubRegionKind::LogTraceRun => {
                let slen = span.len();
                let mut keep = vec![true; slen];
                let mut dropped = 0usize;
                for k in 2..(slen - 1) {
                    let is_focused = !doc_focus.is_empty() && {
                        let fh = doc_focus.score_text(span[k]);
                        fh.has_rare_exact_t3 || fh.score >= 4.0
                    };
                    if !is_focused
                        && !is_hard_error_line_buf(span[k], &mut lower_buf)
                        && !is_ci_group_forensic_line(span[k], true, &mut lower_buf)
                        && !is_prompt_injection_line(span[k].trim())
                    {
                        keep[k] = false;
                        dropped += 1;
                    }
                }
                if dropped >= 4 {
                    let out = emit_with_markers(span, &keep, session, "repetitive log/trace lines");
                    if out.len() + 32 < span_str.len() && out.contains("| pare recall ") {
                        Some(out)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        if let Some(comp) = compressed_opt {
            any_compressed = true;
            region_results.push((rs, re, comp));
        } else {
            region_results.push((rs, re, span_str));
        }
    }

    if !any_compressed {
        return None;
    }

    let mut chunks: Vec<String> = Vec::with_capacity(region_results.len() * 2 + 1);
    let mut cursor = 0usize;
    let mut used_read_path = false;

    for (rs, re, rendered_region) in region_results {
        if rs > cursor {
            let code_slice = &body_lines[cursor..rs];
            let code_str = code_slice.join("\n");
            let slice_path = if !used_read_path {
                used_read_path = true;
                read_path
            } else {
                None
            };
            let folded = fold_code_span_with_range(
                &code_str,
                code_slice,
                slice_path,
                compound_range,
                false,
                session,
                model,
                query,
            );
            chunks.push(folded);
        }
        chunks.push(rendered_region);
        cursor = re;
    }

    if cursor < n {
        let code_slice = &body_lines[cursor..n];
        let code_str = code_slice.join("\n");
        let slice_path = if !used_read_path { read_path } else { None };
        let folded = fold_code_span_with_range(
            &code_str,
            code_slice,
            slice_path,
            compound_range,
            false,
            session,
            model,
            query,
        );
        chunks.push(folded);
    }

    let joined = chunks.join("\n");
    if joined.len() < body_str.len() {
        Some(joined)
    } else {
        None
    }
}

fn filter_bash_read_output(
    cleaned: &str,
    lines: &[&str],
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let mut first_test_idx: Option<usize> = None;
    let mut first_read_idx: Option<usize> = None;
    let mut has_search_seg = false;
    let mut has_log_or_runner_seg = false;
    let mut all_reads_bounded = true;
    let mut bounded_reads: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
    let read_path = cmd_hint.and_then(|c| {
        let unwrapped = unwrap_shell_cmd(c);
        let segs = split_shell_commands(&unwrapped);
        let vars = collect_shell_var_assignments(&segs);
        for (sidx, &seg) in segs.iter().enumerate() {
            let ck = classify_single_cmd_with_vars(seg, &vars);
            if matches!(ck, Some(CmdKind::TestRunner)) && first_test_idx.is_none() {
                first_test_idx = Some(sidx);
            }
            if matches!(ck, Some(CmdKind::Search)) {
                has_search_seg = true;
                has_log_or_runner_seg = true;
            }
            if matches!(ck, Some(CmdKind::TestRunner | CmdKind::BuildLint | CmdKind::PackageInstall)) {
                has_log_or_runner_seg = true;
            } else {
                let sl = seg.to_ascii_lowercase();
                if sl.starts_with("python") || sl.contains(".log") {
                    has_log_or_runner_seg = true;
                }
            }
            let is_read = is_any_file_read_cmd_with_vars(seg, &vars)
                || matches!(ck, Some(CmdKind::FileReadBash));
            if is_read {
                if first_read_idx.is_none() {
                    first_read_idx = Some(sidx);
                }
                if let Some(br) = parse_bounded_read_seg_with_vars(seg, &vars) {
                    bounded_reads.push(br);
                } else {
                    all_reads_bounded = false;
                }
            }
        }
        segs.into_iter().find_map(|seg| {
            extract_bash_read_path_with_vars(seg, &vars)
                .or_else(|| extract_curl_source_path(seg))
        })
    });

    let compound_range: Option<(Option<usize>, Option<usize>)> =
        if all_reads_bounded && !bounded_reads.is_empty() {
            if bounded_reads.len() == 1 {
                Some((bounded_reads[0].1, bounded_reads[0].2))
            } else {
                let sum_lim: usize = bounded_reads.iter().filter_map(|r| r.2).sum();
                if sum_lim > 0 && sum_lim <= 260 {
                    Some((Some(1), Some(sum_lim)))
                } else {
                    None
                }
            }
        } else {
            None
        };

    let n = lines.len();

    let content_tail_has_test = first_test_idx.is_none()
        && first_read_idx.is_some()
        && n > 30
        && {
            let tail_from = (n * 6) / 10;
            let tail_str = lines[tail_from..].join("\n");
            has_test_runner_content_markers(&tail_str)
        };

    if let Some(ri) = first_read_idx {
        let should_split_tail =
            first_test_idx.map_or(false, |ti| n > 20 && ri < ti) || content_tail_has_test;
        if should_split_tail {
            let test_start = (12..n).find(|&i| {
                let t = lines[i].trim();
                t.starts_with("=== RUN ")
                    || t.starts_with("--- PASS:")
                    || t.starts_with("--- FAIL:")
                    || t.starts_with("ok  \t")
                    || t.starts_with("ok\t")
                    || t.starts_with("FAIL\t")
                    || t.starts_with("?   \t")
                    || (t.starts_with("running ") && (t.ends_with(" test") || t.ends_with(" tests")))
                    || (t.starts_with("===") && t.to_ascii_lowercase().contains("test session starts"))
                    || t.starts_with("test result:")
                    || (t.starts_with("test ")
                        && (t.ends_with("... ok")
                            || t.ends_with("... FAILED")
                            || t.ends_with("... ignored")))
                    || (t.starts_with("Compiling ")
                        && lines[i..n].iter().take(40).any(|l| {
                            l.contains("test result:")
                                || l.contains("Running unittests")
                                || l.ends_with("... ok")
                        }))
                    || ((t.contains("[RUST-VALIDATOR-CI]") || t.starts_with("[stage:"))
                        && lines[i..n]
                            .iter()
                            .filter(|l| {
                                let lt = l.trim();
                                lt.contains("[RUST-VALIDATOR-CI]") || lt.starts_with("[stage:")
                            })
                            .count()
                            >= 4)
            });
            if let Some(ts) = test_start {
                let code_lines = &lines[..ts];
                let code_body = code_lines.join("\n");
                let folded_code = try_compress_bash_read_subregions(
                    &code_body,
                    code_lines,
                    cmd_hint,
                    read_path.as_deref(),
                    compound_range,
                    has_search_seg,
                    has_log_or_runner_seg,
                    session,
                    model,
                    query,
                )
                .unwrap_or_else(|| {
                    fold_code_span_with_range(
                        &code_body,
                        code_lines,
                        read_path.as_deref(),
                        compound_range,
                        false,
                        session,
                        model,
                        query,
                    )
                });
                let mut test_tail =
                    filter_test_output_ctx(&lines[ts..], cmd_hint, None, session, model, query);
                let tail_focus = session.build_doc_focus(&lines[ts..]);
                if let Some(shrunk) =
                    collapse_repetitive_trace_runs_in_text(&test_tail, true, &tail_focus, session)
                {
                    test_tail = shrunk;
                }
                return format!("{}\n{}", folded_code, test_tail);
            }
        } else if let Some(ti) = first_test_idx {
            if n > 20 && ti < ri {
                let scan_limit = (n * 7) / 10;
                let test_end = (0..scan_limit).rev().find(|&i| {
                    let t = lines[i].trim();
                    let low = t.to_ascii_lowercase();
                    t.starts_with("test result:")
                        || (t.starts_with("===")
                            && t.ends_with("===")
                            && (low.contains("passed") || low.contains("failed")))
                        || t.starts_with("FAIL\t")
                        || t.starts_with("ok  \t")
                        || t.starts_with("ok\t")
                });
                if let Some(te) = test_end {
                    if te + 6 < n {
                        let test_head =
                            filter_test_output_ctx(&lines[..=te], cmd_hint, None, session, model, query);
                        let code_lines = &lines[te + 1..];
                        let code_tail = code_lines.join("\n");
                        let folded_code = fold_code_span_with_range(
                            &code_tail,
                            code_lines,
                            read_path.as_deref(),
                            compound_range,
                            false,
                            session,
                            model,
                            query,
                        );
                        return format!("{}\n{}", test_head, folded_code);
                    }
                }
            }
        }
    }

    let mut trail = n;
    while trail > 0 && (n - trail) < 12 {
        let l = lines[trail - 1];
        if l.trim().is_empty() || is_short_git_status_line(l) {
            trail -= 1;
        } else {
            break;
        }
    }
    let has_status_tail = trail < n
        && trail >= 15
        && lines[trail..n].iter().any(|l| is_short_git_status_line(l));

    let body_lines = if has_status_tail { &lines[..trail] } else { lines };
    let body_owned;
    let body_str: &str = if has_status_tail {
        body_owned = body_lines.join("\n");
        &body_owned
    } else {
        cleaned
    };

    let folded_body = try_compress_bash_read_subregions(
        body_str,
        body_lines,
        cmd_hint,
        read_path.as_deref(),
        compound_range,
        has_search_seg,
        has_log_or_runner_seg,
        session,
        model,
        query,
    )
    .unwrap_or_else(|| {

        let all_individual_small_bounded = all_reads_bounded
            && bounded_reads.len() >= 2
            && bounded_reads
                .iter()
                .all(|r| r.2.map_or(false, |l| l > 0 && l <= 260))
            && !has_search_seg
            && first_test_idx.is_none()
            && !has_log_or_runner_seg
            && body_lines.len() <= 520
            && body_str.len() <= 20_000
            && !has_repetitive_boilerplate_headers_cmd(body_lines)
            && !body_lines
                .iter()
                .any(|l| l.len() > crate::code_fold::GIANT_LINE_THRESHOLD);
        if all_individual_small_bounded {
            return body_str.to_string();
        }

        let heavy_search_noise = has_search_seg
            && body_lines
                .iter()
                .filter(|l| looks_like_grep_output_line(l))
                .count()
                >= 20;
        fold_code_span_with_range(
            body_str,
            body_lines,
            read_path.as_deref(),
            compound_range,
            heavy_search_noise || first_test_idx.is_some(),
            session,
            model,
            query,
        )
    });

    if has_status_tail {
        let tail_str = lines[trail..n].join("\n");
        format!("{}\n{}", folded_body, tail_str)
    } else {
        folded_body
    }
}

fn cmd_has_file_list_seg(cmd_hint: Option<&str>) -> bool {
    let Some(cmd) = cmd_hint else {
        return false;
    };
    let unwrapped = unwrap_shell_cmd(cmd);
    for seg in split_shell_commands(&unwrapped) {
        let seg_low = seg.to_ascii_lowercase();
        if matches!(git_subcommand(&seg_low), Some("ls-files" | "ls-tree")) {
            return true;
        }
        let first_tok = seg_low.split_whitespace().next().unwrap_or("");
        let first_exe = exe_basename_no_win_ext(first_tok);
        if matches!(first_exe, "find" | "fd" | "ls" | "tree") {
            return true;
        }
    }
    false
}

fn is_file_list_path_line(line: &str) -> bool {
    if line.len() < 3 || line.len() > 240 {
        return false;
    }
    let b = line.as_bytes();
    if matches!(
        b[0],
        b' ' | b'\t'
            | b'#'
            | b'['
            | b'>'
            | b'='
            | b'-'
            | b'+'
            | b'*'
            | b'@'
            | b'{'
            | b'}'
            | b'('
            | b')'
            | b'|'
    ) {
        return false;
    }
    let off = crate::shield::skip_windows_drive_prefix(line);
    if line[off..].bytes().any(|c| {
        c <= 0x20
            || c == 0x7f
            || matches!(
                c,
                b':' | b'=' | b';' | b'|' | b'(' | b')' | b'{' | b'}' | b'<' | b'>' | b'"' | b'\'' | b'`' | b','
            )
    }) {
        return false;
    }
    if line.contains("://") || line.contains("...") {
        return false;
    }
    let base = line.rsplit(['/', '\\']).next().unwrap_or(line);
    if base.is_empty() || base == "." || base == ".." {
        return false;
    }
    let low = line.to_ascii_lowercase();
    if is_known_section_file_ext(&low)
        || is_known_extensionless_filename(base)
        || low.ends_with(".log")
        || low.ends_with(".ndjson")
        || low.ends_with(".jsonl")
        || low.ends_with(".csv")
        || low.ends_with(".tsv")
        || low.ends_with(".svg")
        || low.ends_with(".png")
        || low.ends_with(".jpg")
        || low.ends_with(".wasm")
        || low.ends_with(".sum")
        || low.ends_with(".mod")
    {
        return true;
    }
    if line.contains('/') || line.contains('\\') {
        if let Some((stem, ext)) = base.rsplit_once('.') {
            if !stem.is_empty()
                && (1..=10).contains(&ext.len())
                && ext.bytes().all(|c| c.is_ascii_alphanumeric())
            {
                return true;
            }
        }
    }
    false
}

fn mark_embedded_file_list_lines(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let mut i = 0usize;
    while i < n {
        if !is_file_list_path_line(lines[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_file_list_path_line(lines[i]) {
            i += 1;
        }
        let run_len = i - start;
        if run_len < 4 {
            continue;
        }
        if run_len <= 45 {
            for k in start..i {
                keep[k] = true;
            }
        } else {
            let mut per_dir: HashMap<&str, usize> = HashMap::new();
            for k in start..i {
                let l = lines[k];
                let low = l.to_ascii_lowercase();
                if low.contains("node_modules/")
                    || low.contains("/target/debug/")
                    || low.contains("/target/release/")
                    || low.contains("/__pycache__/")
                {
                    continue;
                }
                let dir = match l.rfind(['/', '\\']) {
                    Some(pos) => &l[..=pos],
                    None => "./",
                };
                let is_root = dir == "./";
                let cnt = per_dir.entry(dir).or_insert(0);
                *cnt += 1;
                if *cnt <= 4 || is_root || k + 1 == i {
                    keep[k] = true;
                }
            }
        }
    }
}

fn filter_search_with_prelude(
    cleaned: &str,
    lines: &[&str],
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let mut prelude_end = 0usize;
    while prelude_end < lines.len().min(3) {
        let l = lines[prelude_end];
        if !looks_like_grep_output_line(l) && is_short_git_status_line(l) {
            prelude_end += 1;
        } else {
            break;
        }
    }
    if prelude_end > 0 && prelude_end < lines.len() {
        let body = lines[prelude_end..].join("\n");
        let filtered = filter_search_output_with_query(&body, cmd_hint, session, model, query);
        format!("{}\n{}", lines[..prelude_end].join("\n"), filtered)
    } else {
        filter_search_output_with_query(cleaned, cmd_hint, session, model, query)
    }
}

fn harvest_focus_from_kept_output(result: &str, session: &mut Session) {
    let mut lower_buf = String::with_capacity(256);
    for line in result.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("[... ") || t.starts_with("[pare:") {
            continue;
        }

        if (t.starts_with("FAILED ") || t.contains(" FAILED") || t.starts_with("ERROR "))
            && t.contains("::")
        {
            if let Some(last_col) = t.rfind("::") {
                let after = &t[last_col + 2..];
                let name_end = after
                    .find(|c: char| c.is_whitespace() || matches!(c, '[' | '(' | ':' | '\'' | '"'))
                    .unwrap_or(after.len());
                let test_name = &after[..name_end];
                if test_name.len() >= 3 {
                    session.boost_focus_from_text(test_name, 2.0);
                }
            }
        }

        if let Some(rest) = t.strip_prefix("test ") {
            if let Some(name_part) = rest.strip_suffix("... FAILED") {
                let test_name = name_part.trim();
                if !test_name.is_empty() {
                    session.boost_focus_from_text(test_name, 2.0);
                }
            }
        }

        if let Some(rest) = t.strip_prefix("--- FAIL:") {
            let name = rest.trim().split_whitespace().next().unwrap_or("");
            if !name.is_empty() {
                session.boost_focus_from_text(name, 2.0);
            }
        }

        if let Some(rest) = t.strip_prefix("File \"") {
            if let Some(end_q) = rest.find('"') {
                let path = &rest[..end_q];
                if !path.is_empty() && !is_vendor_traceback_frame(path) {
                    session.boost_focus_from_text(path, 1.8);
                    if let Some(in_pos) = rest[end_q..].find(", in ") {
                        let func = rest[end_q + in_pos + 5..]
                            .trim()
                            .split_whitespace()
                            .next()
                            .unwrap_or("");
                        if func.len() >= 3 && func != "<module>" {
                            session.boost_focus_from_text(func, 1.8);
                        }
                    }
                }
            }
            continue;
        }

        if let Some(rest) = t.strip_prefix("--> ") {
            let loc = rest.trim().split(':').next().unwrap_or("");
            if !loc.is_empty() {
                session.boost_focus_from_text(loc, 1.8);
            }
            continue;
        }
        if is_pytest_frame_loc(t) || crate::shield::is_diagnostic_location_line(t) {
            if let Some(path_part) = t.split(':').next() {
                if !path_part.is_empty() && !is_vendor_traceback_frame(path_part) {
                    session.boost_focus_from_text(path_part, 1.8);
                }
            }
            if let Some(in_pos) = t.find(": in ") {
                let func = t[in_pos + 5..].trim().split_whitespace().next().unwrap_or("");
                if func.len() >= 3 && func != "<module>" {
                    session.boost_focus_from_text(func, 1.8);
                }
            }
        }

        if is_hard_error_line_buf(line, &mut lower_buf) {
            session.boost_focus_from_text(line, 1.8);
        }
    }
}

pub(crate) fn timing_invariant_cmd_hash(lines: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, b: u8| {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    };
    for &line in lines {

        let b = line.as_bytes();
        let n = b.len();
        let mut i = 0;
        while i < n {

            if b[i..].starts_with(b"pare recall h") {
                for &c in b"pare recall h#" {
                    mix(&mut h, c);
                }
                i += 13;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
                continue;
            }

            if i + 5 < n && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                let mut j = i + 2;
                while j < n && b[j].is_ascii_hexdigit() {
                    j += 1;
                }
                if j >= i + 6 {
                    mix(&mut h, b'0');
                    mix(&mut h, b'x');
                    mix(&mut h, b'#');
                    i = j;
                    continue;
                }
            }

            if b[i].is_ascii_digit() {
                let mut j = i;
                let mut saw_dot = false;
                while j < n && (b[j].is_ascii_digit() || (b[j] == b'.' && !saw_dot)) {
                    if b[j] == b'.' {
                        saw_dot = true;
                    }
                    j += 1;
                }
                let is_dur = (j < n && b[j] == b's' && (j + 1 == n || !b[j + 1].is_ascii_alphanumeric()))
                    || (j + 1 < n && b[j] == b'm' && b[j + 1] == b's' && (j + 2 == n || !b[j + 2].is_ascii_alphanumeric()));
                if is_dur && (saw_dot || (j + 1 < n && b[j] == b'm')) {
                    mix(&mut h, b'#');
                    mix(&mut h, b's');
                    i = if b[j] == b'm' { j + 2 } else { j + 1 };
                    continue;
                }
            }
            mix(&mut h, b[i]);
            i += 1;
        }
        mix(&mut h, b'\n');
    }
    h
}

fn boost_cmd_hint_focus(cmd: &str, session: &mut Session) {
    session.boost_focus_from_text(cmd, 0.6);
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    let mut i = 0usize;
    while i < toks.len() {
        let t = toks[i].trim_matches(|c| matches!(c, '\'' | '"' | ';' | ','));
        if matches!(t, "-k" | "-t" | "--filter" | "--test" | "-run" | "-Dtest") {
            if let Some(&next) = toks.get(i + 1) {
                let clean = next.trim_matches(|c| matches!(c, '\'' | '"'));
                if clean.len() >= 3 {
                    session.boost_focus_from_text(clean, 1.6);
                }
                i += 2;
                continue;
            }
        }
        if let Some(rest) = t.strip_prefix("-Dtest=") {
            if rest.len() >= 3 {
                session.boost_focus_from_text(rest, 1.6);
            }
        } else if !t.starts_with('-')
            && t.len() >= 4
            && (t.contains("::") || t.contains('/') || (t.contains('.') && !t.starts_with("http")))
        {
            session.boost_focus_from_text(t, 1.6);
        }
        i += 1;
    }
}

fn warning_template_key(line: &str, lower_buf: &mut String) -> Option<u64> {
    let t = line.trim();
    if t.is_empty() || t.starts_with("[... ") || is_hard_error_line_buf(line, lower_buf) {
        return None;
    }
    lower_buf.clear();
    lower_buf.push_str(t);
    lower_buf.make_ascii_lowercase();
    let low = lower_buf.as_str();

    if let Some(rest) = low.strip_prefix("npm warn") {
        let sub = rest.trim_start().split_whitespace().next().unwrap_or("generic");
        let mut key = String::with_capacity(16 + sub.len());
        key.push_str("npm_warn:");
        key.push_str(sub);
        return Some(fnv1a64(key.as_bytes()));
    }
    if let Some(rest) = low.strip_prefix("yarn warn") {
        let sub = rest.trim_start().split_whitespace().next().unwrap_or("generic");
        let mut key = String::with_capacity(16 + sub.len());
        key.push_str("yarn_warn:");
        key.push_str(sub);
        return Some(fnv1a64(key.as_bytes()));
    }

    let is_warn_line = low.starts_with("warn ")
        || low.starts_with("warn:")
        || low.starts_with("warning:")
        || low.starts_with("warning ")
        || low.starts_with("[warn]")
        || low.starts_with("[warning]")
        || low.contains(" warn ")
        || low.contains(" warning:")
        || low.contains("deprecationwarning");
    if !is_warn_line {
        return None;
    }
    Some(crate::log_cluster::line_template_hash(t))
}

fn dedup_global_warning_templates(text: &str, session: &mut Session) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= 5 {
        return text.to_string();
    }
    let mut lower_buf = String::with_capacity(256);
    let mut keys: Vec<Option<u64>> = Vec::with_capacity(lines.len());
    let mut totals: HashMap<u64, usize> = HashMap::new();
    for &l in &lines {
        let k = warning_template_key(l, &mut lower_buf);
        if let Some(h) = k {
            *totals.entry(h).or_insert(0) += 1;
        }
        keys.push(k);
    }
    if !totals.values().any(|&c| c > 3) {
        return text.to_string();
    }

    let mut seen: HashMap<u64, usize> = HashMap::new();
    let mut folded_by_key: HashMap<u64, Vec<&str>> = HashMap::new();
    let mut keep = vec![true; lines.len()];
    let mut last_kept_pos: HashMap<u64, usize> = HashMap::new();

    for (i, &k_opt) in keys.iter().enumerate() {
        if let Some(h) = k_opt {
            if *totals.get(&h).unwrap_or(&0) > 3 {
                let cnt = seen.entry(h).or_insert(0);
                *cnt += 1;
                if *cnt <= 3 {
                    last_kept_pos.insert(h, i);
                } else {
                    keep[i] = false;
                    folded_by_key.entry(h).or_default().push(lines[i]);
                }
            }
        }
    }

    let mut markers_after: HashMap<usize, Vec<String>> = HashMap::new();
    for (h, hidden_lines) in folded_by_key {
        if hidden_lines.is_empty() {
            continue;
        }
        let handle = session.store_folded_lines(&hidden_lines, None, 0, hidden_lines.len());
        let marker = format!(
            "[... {} more similar warnings folded | pare recall {}]",
            hidden_lines.len(),
            handle
        );
        if let Some(&pos) = last_kept_pos.get(&h) {
            markers_after.entry(pos).or_default().push(marker);
        }
    }

    let mut out = String::with_capacity(text.len());
    let mut first = true;
    for (i, &l) in lines.iter().enumerate() {
        if keep[i] {
            if !first {
                out.push('\n');
            }
            first = false;
            out.push_str(l);
            if let Some(ms) = markers_after.get(&i) {
                for m in ms {
                    out.push('\n');
                    out.push_str(m);
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MultiFileHeaderFamily {

    HeadTail,

    Equals,

    Dash,

    HashDash,

    SlashDash,

    FileLabel,
}

#[derive(Debug, Clone)]
struct MultiFileSection {
    header_idx: Option<usize>,
    path: String,
    body_start: usize,
    body_end: usize,
    start_line: Option<usize>,
    explicit_limit: Option<usize>,
}

#[derive(Debug, Clone)]
struct MultiFileSplit {
    prelude_end: usize,
    sections: Vec<MultiFileSection>,
}

fn is_known_section_file_ext(low: &str) -> bool {
    is_known_code_source_ext(low)
        || low.ends_with(".sh")
        || low.ends_with(".bash")
        || low.ends_with(".zsh")
        || low.ends_with(".ps1")
        || low.ends_with(".prisma")
        || low.ends_with(".erl")
        || low.ends_with(".hs")
        || low.ends_with(".ml")
        || low.ends_with(".mli")
        || low.ends_with(".nim")
        || low.ends_with(".css")
        || low.ends_with(".scss")
        || low.ends_with(".less")
        || low.ends_with(".html")
        || low.ends_with(".htm")
        || low.ends_with(".xml")
        || low.ends_with(".json")
        || low.ends_with(".jsonc")
        || low.ends_with(".yaml")
        || low.ends_with(".yml")
        || low.ends_with(".toml")
        || low.ends_with(".ini")
        || low.ends_with(".cfg")
        || low.ends_with(".conf")
        || low.ends_with(".env")
        || low.ends_with(".md")
        || low.ends_with(".mdx")
        || low.ends_with(".rst")
        || low.ends_with(".txt")
        || low.ends_with(".mk")
        || low.ends_with(".cmake")
        || low.ends_with(".gradle")
        || low.ends_with(".sbt")
        || low.ends_with(".nix")
        || low.ends_with(".clj")
        || low.ends_with(".cljs")
        || low.ends_with(".jl")
        || low.ends_with(".pl")
        || low.ends_with(".pm")
        || low.ends_with(".sol")
        || low.ends_with(".lock")
        || low.ends_with(".tfvars")
        || low.ends_with(".dockerfile")
}

fn is_known_extensionless_filename(base: &str) -> bool {
    matches!(
        base,
        "Makefile"
            | "GNUmakefile"
            | "Dockerfile"
            | "Containerfile"
            | "Justfile"
            | "justfile"
            | "Gemfile"
            | "Rakefile"
            | "Vagrantfile"
            | "Procfile"
            | "Brewfile"
            | "BUILD"
            | "WORKSPACE"
            | "CODEOWNERS"
            | "README"
            | "LICENSE"
    )
}

fn extract_valid_section_path(raw: &str) -> Option<&str> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }

    if s.ends_with(')') {
        if let Some((head, meta)) = s.rsplit_once(" (") {
            let meta_inner = &meta[..meta.len().saturating_sub(1)];
            if !meta_inner.is_empty()
                && meta_inner.len() <= 32
                && meta_inner.bytes().any(|b| b.is_ascii_digit())
            {
                s = head.trim_end();
            }
        }
    }

    let last_sep = s.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    if let Some(rel_colon) = s[last_sep..].find(':') {
        let colon_idx = last_sep + rel_colon;
        let suffix = &s[colon_idx + 1..];
        if !suffix.is_empty()
            && suffix
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b','))
            && suffix.bytes().any(|b| b.is_ascii_digit())
        {
            s = &s[..colon_idx];
        }
    }

    if s.len() < 2 || s.len() > 260 {
        return None;
    }
    if s.starts_with('-') || s.contains("://") || s.contains("...") {
        return None;
    }
    if s.bytes().any(|b| {
        b <= 0x20
            || b == 0x7f
            || matches!(
                b,
                b'\'' | b'"' | b'`' | b'|' | b';' | b'<' | b'>' | b'*' | b'?' | b'$' | b'{' | b'}' | b'(' | b')' | b',' | b'='
            )
    }) {
        return None;
    }

    let base = s.rsplit(['/', '\\']).next().unwrap_or(s);
    if base.is_empty() || base == "." || base == ".." {
        return None;
    }
    let low = s.to_ascii_lowercase();
    if is_known_section_file_ext(&low) || is_known_extensionless_filename(base) {
        return Some(s);
    }

    if s.contains('/') || s.contains('\\') {
        if let Some((stem, ext)) = base.rsplit_once('.') {
            if !stem.is_empty()
                && (1..=10).contains(&ext.len())
                && ext.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                return Some(s);
            }
        }
    }
    None
}

fn parse_multi_file_header_line(line: &str) -> Option<(MultiFileHeaderFamily, &str)> {

    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let t = line.trim_end();
    if t.len() < 6 {
        return None;
    }

    if let Some(rest) = t.strip_prefix("==> ") {
        if let Some(inner) = rest.strip_suffix(" <==") {
            if let Some(path) = extract_valid_section_path(inner) {
                return Some((MultiFileHeaderFamily::HeadTail, path));
            }
        }
        return None;
    }

    if let Some(rest) = t.strip_prefix("FILE: ").or_else(|| t.strip_prefix("File: ")) {
        if let Some(path) = extract_valid_section_path(rest) {
            return Some((MultiFileHeaderFamily::FileLabel, path));
        }
        return None;
    }

    if t.starts_with("==") {
        let eq_n = t.bytes().take_while(|&b| b == b'=').count();
        if eq_n >= 2 && t.as_bytes().get(eq_n) == Some(&b' ') {
            let mut rest = t[eq_n + 1..].trim();

            let tr_eq = rest.bytes().rev().take_while(|&b| b == b'=').count();
            if tr_eq >= 2 && rest.len() > tr_eq {
                let before = &rest[..rest.len() - tr_eq];
                if before.ends_with(' ') || before.ends_with('\t') {
                    rest = before.trim_end();
                }
            }
            if let Some(path) = extract_valid_section_path(rest) {
                return Some((MultiFileHeaderFamily::Equals, path));
            }
        }
        return None;
    }

    if t.starts_with("---") {
        let d_n = t.bytes().take_while(|&b| b == b'-').count();
        if d_n >= 3 && t.as_bytes().get(d_n) == Some(&b' ') {
            let rest = t[d_n + 1..].trim();
            let tr_d = rest.bytes().rev().take_while(|&b| b == b'-').count();
            if tr_d >= 3 && rest.len() > tr_d {
                let before = &rest[..rest.len() - tr_d];
                if before.ends_with(' ') || before.ends_with('\t') {
                    if let Some(path) = extract_valid_section_path(before.trim_end()) {
                        return Some((MultiFileHeaderFamily::Dash, path));
                    }
                }
            }
        }
        return None;
    }

    if let Some(after_hash) = t.strip_prefix("# ") {
        if after_hash.starts_with("---") {
            let d_n = after_hash.bytes().take_while(|&b| b == b'-').count();
            if d_n >= 3 && after_hash.as_bytes().get(d_n) == Some(&b' ') {
                let rest = after_hash[d_n + 1..].trim();
                let tr_d = rest.bytes().rev().take_while(|&b| b == b'-').count();
                if tr_d >= 3 && rest.len() > tr_d {
                    let before = &rest[..rest.len() - tr_d];
                    if before.ends_with(' ') || before.ends_with('\t') {
                        if let Some(path) = extract_valid_section_path(before.trim_end()) {
                            return Some((MultiFileHeaderFamily::HashDash, path));
                        }
                    }
                }
            }
        }
        return None;
    }

    if let Some(after_slash) = t.strip_prefix("// ") {
        if after_slash.starts_with("---") {
            let d_n = after_slash.bytes().take_while(|&b| b == b'-').count();
            if d_n >= 3 && after_slash.as_bytes().get(d_n) == Some(&b' ') {
                let rest = after_slash[d_n + 1..].trim();
                let tr_d = rest.bytes().rev().take_while(|&b| b == b'-').count();
                if tr_d >= 3 && rest.len() > tr_d {
                    let before = &rest[..rest.len() - tr_d];
                    if before.ends_with(' ') || before.ends_with('\t') {
                        if let Some(path) = extract_valid_section_path(before.trim_end()) {
                            return Some((MultiFileHeaderFamily::SlashDash, path));
                        }
                    }
                }
            }
        }
        return None;
    }

    None
}

fn split_multi_file_sections(lines: &[&str], cleaned: &str) -> Option<MultiFileSplit> {
    if lines.len() < 30 && cleaned.len() < 1500 {
        return None;
    }

    if cleaned.starts_with("diff --git ")
        || cleaned.contains("\ndiff --git ")
        || has_non_git_unified_diff(cleaned)
    {
        return None;
    }

    let mut matches: Vec<(usize, MultiFileHeaderFamily, String)> = Vec::new();
    for (idx, &line) in lines.iter().enumerate() {
        if let Some((fam, path)) = parse_multi_file_header_line(line) {
            matches.push((idx, fam, path.to_string()));
        }
    }
    if matches.len() < 2 {
        return None;
    }

    let mut counts: HashMap<MultiFileHeaderFamily, (usize, HashSet<&str>)> = HashMap::new();
    for &(_, fam, ref p) in &matches {
        let e = counts.entry(fam).or_insert_with(|| (0, HashSet::new()));
        e.0 += 1;
        e.1.insert(p.as_str());
    }
    let first_fam = matches[0].1;
    let winning_fam = if matches[0].0 <= 40
        && counts
            .get(&first_fam)
            .map_or(false, |(c, u)| *c >= 2 && u.len() >= 2)
    {
        first_fam
    } else {
        counts
            .iter()
            .filter(|(_, (c, u))| *c >= 2 && u.len() >= 2)
            .max_by_key(|(_, (c, u))| (*c, u.len()))
            .map(|(&f, _)| f)?
    };

    let chosen: Vec<(usize, String)> = matches
        .into_iter()
        .filter(|(_, f, _)| *f == winning_fam)
        .map(|(i, _, p)| (i, p))
        .collect();
    if chosen.len() < 2 || chosen[0].0 > 40 {
        return None;
    }

    let mut sections = Vec::with_capacity(chosen.len());
    let mut nontrivial = 0usize;
    for i in 0..chosen.len() {
        let hdr_idx = chosen[i].0;
        let body_start = hdr_idx + 1;
        let body_end = if i + 1 < chosen.len() {
            chosen[i + 1].0
        } else {
            lines.len()
        };
        let non_empty = lines[body_start..body_end]
            .iter()
            .filter(|l| !l.trim().is_empty())
            .count();
        if non_empty >= 3 {
            nontrivial += 1;
        }
        sections.push(MultiFileSection {
            header_idx: Some(hdr_idx),
            path: chosen[i].1.clone(),
            body_start,
            body_end,
            start_line: None,
            explicit_limit: None,
        });
    }
    if nontrivial < 2 {
        return None;
    }

    Some(MultiFileSplit {
        prelude_end: chosen[0].0,
        sections,
    })
}

fn parse_simple_sed_range_cmd(expr: &str) -> Option<(usize, Option<usize>)> {
    let e = expr.trim();
    let first_stmt = e.split(';').next()?.trim();
    if let Some(second) = e.split(';').nth(1) {
        let s2 = second.trim();
        if !s2.ends_with('q') || !s2[..s2.len() - 1].bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    if e.split(';').count() > 2 {
        return None;
    }
    let body = first_stmt.strip_suffix('p')?.trim();
    if let Some((lo, hi)) = body.split_once(',') {
        let start = lo.trim().parse::<usize>().ok()?;
        let hi_t = hi.trim();
        if start < 1 {
            return None;
        }
        if hi_t == "$" {
            return Some((start, None));
        }
        if let Ok(end) = hi_t.parse::<usize>() {
            return Some((start, Some(end.saturating_sub(start).saturating_add(1))));
        }
        if let Some(plus) = hi_t.strip_prefix('+').and_then(|d| d.parse::<usize>().ok()) {
            return Some((start, Some(plus.saturating_add(1))));
        }
        return None;
    }
    let single = body.parse::<usize>().ok()?;
    if single >= 1 {
        Some((single, Some(1)))
    } else {
        None
    }
}

fn parse_compound_read_seg(seg: &str) -> Option<(String, Option<usize>, Option<usize>)> {
    if seg.contains('|') || seg.contains('>') || seg.contains('<') {
        return None;
    }
    let toks = split_pipe_stage_tokens(seg);
    if toks.len() < 2 {
        return None;
    }
    let exe = toks[0].rsplit('/').next().unwrap_or(toks[0].as_str());
    let args = &toks[1..];
    match exe {
        "cat" | "nl" => {
            let mut file: Option<String> = None;
            for a in args {
                if a.starts_with('-') {
                    continue;
                }
                if file.is_some() {
                    return None;
                }
                file = Some(a.clone());
            }
            let f = file?;
            extract_valid_section_path(&f)?;
            Some((f, Some(1), None))
        }
        "head" | "tail" => {
            let is_tail = exe == "tail";
            let mut file: Option<String> = None;
            let mut start_line: Option<usize> = if is_tail { None } else { Some(1) };
            let mut limit: Option<usize> = Some(10);
            let mut i = 0usize;
            while i < args.len() {
                let a = args[i].as_str();
                if a == "-n" || a == "--lines" {
                    let v = args.get(i + 1)?;
                    if is_tail {
                        if let Some(plus) = v.strip_prefix('+') {
                            start_line = plus.parse::<usize>().ok().filter(|&n| n >= 1);
                            limit = None;
                        } else {
                            limit = v.parse::<usize>().ok().filter(|&n| n >= 1);
                        }
                    } else {
                        limit = v.parse::<usize>().ok().filter(|&n| n >= 1);
                    }
                    i += 2;
                    continue;
                }
                if let Some(rest) = a.strip_prefix("-n").or_else(|| a.strip_prefix("--lines=")) {
                    if is_tail {
                        if let Some(plus) = rest.strip_prefix('+') {
                            start_line = plus.parse::<usize>().ok().filter(|&n| n >= 1);
                            limit = None;
                        } else {
                            limit = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                        }
                    } else {
                        limit = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                    }
                    i += 1;
                    continue;
                }
                if a.starts_with('-') && a.len() > 1 && a[1..].bytes().all(|b| b.is_ascii_digit()) {
                    limit = a[1..].parse::<usize>().ok().filter(|&n| n >= 1);
                    i += 1;
                    continue;
                }
                if a.starts_with('-') {
                    return None;
                }
                if file.is_some() {
                    return None;
                }
                file = Some(a.to_string());
                i += 1;
            }
            let f = file?;
            extract_valid_section_path(&f)?;
            Some((f, start_line, limit))
        }
        "sed" => {
            let mut quiet = false;
            let mut expr: Option<String> = None;
            let mut file: Option<String> = None;
            let mut i = 0usize;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-n" | "--quiet" | "--silent") {
                    quiet = true;
                    i += 1;
                    continue;
                }
                if a == "-e" || a == "--expression" {
                    if expr.is_some() {
                        return None;
                    }
                    expr = Some(args.get(i + 1)?.clone());
                    i += 2;
                    continue;
                }
                if a.starts_with('-') {
                    return None;
                }
                if expr.is_none() {
                    expr = Some(a.to_string());
                } else if file.is_none() {
                    file = Some(a.to_string());
                } else {
                    return None;
                }
                i += 1;
            }
            if !quiet {
                return None;
            }
            let (st, lim) = parse_simple_sed_range_cmd(expr.as_deref()?)?;
            let f = file?;
            extract_valid_section_path(&f)?;
            Some((f, Some(st), lim))
        }
        _ => None,
    }
}

fn try_split_compound_echo_sep_reads(
    cmd_hint: &str,
    lines: &[&str],
    cleaned: &str,
) -> Option<MultiFileSplit> {
    if lines.len() < 30 && cleaned.len() < 1500 {
        return None;
    }
    if cleaned.starts_with("diff --git ")
        || cleaned.contains("\ndiff --git ")
        || has_non_git_unified_diff(cleaned)
    {
        return None;
    }
    let unwrapped = unwrap_shell_cmd(cmd_hint);
    let segs = split_shell_commands(&unwrapped);
    let mut idx = 0usize;
    while idx < segs.len() {
        let first = segs[idx].split_whitespace().next().unwrap_or("");
        if first == "cd" {
            idx += 1;
        } else {
            break;
        }
    }
    let rem = &segs[idx..];

    if rem.len() < 3 || rem.len() % 2 == 0 {
        return None;
    }
    let mut reads: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
    let mut seps: Vec<String> = Vec::new();
    for (k, &seg) in rem.iter().enumerate() {
        if k % 2 == 0 {
            reads.push(parse_compound_read_seg(seg)?);
        } else {
            let toks = split_pipe_stage_tokens(seg);
            if toks.len() < 2 || toks[0] != "echo" {
                return None;
            }
            let mut arg_start = 1usize;
            if toks.get(1).map(|s| s.as_str()) == Some("-e") {
                arg_start = 2;
            }
            let sep = toks[arg_start..].join(" ");
            let sep_t = sep.trim();
            if sep_t.len() < 3 || sep_t.contains('$') {
                return None;
            }
            seps.push(sep_t.to_string());
        }
    }
    if reads.len() < 2 || seps.len() + 1 != reads.len() {
        return None;
    }

    let mut sep_positions: Vec<usize> = Vec::with_capacity(seps.len());
    let mut scan = 1usize;
    for sep in &seps {
        let pos = (scan..lines.len()).find(|&li| lines[li].trim() == sep.as_str())?;
        sep_positions.push(pos);
        scan = pos + 1;
    }

    let mut sections = Vec::with_capacity(reads.len());
    for (i, (path, start_line, explicit_limit)) in reads.into_iter().enumerate() {
        let header_idx = if i == 0 { None } else { Some(sep_positions[i - 1]) };
        let body_start = if i == 0 { 0 } else { sep_positions[i - 1] + 1 };
        let body_end = if i < sep_positions.len() {
            sep_positions[i]
        } else {
            lines.len()
        };
        sections.push(MultiFileSection {
            header_idx,
            path,
            body_start,
            body_end,
            start_line,
            explicit_limit,
        });
    }
    Some(MultiFileSplit {
        prelude_end: 0,
        sections,
    })
}

fn cmd_uses_bounded_file_slice(cmd_hint: Option<&str>) -> bool {
    let Some(cmd) = cmd_hint else {
        return false;
    };
    let low = cmd.to_ascii_lowercase();
    let has_bounded = has_cmd_token(&low, "head")
        || has_cmd_token(&low, "tail")
        || (has_cmd_token(&low, "sed") && low.contains("-n"));
    let has_full_cat = has_cmd_token(&low, "cat");
    has_bounded && !has_full_cat
}

fn parse_line_fold_marker(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix("[... ")?;
    let digits_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end == 0 {
        return None;
    }
    let count = rest[..digits_end].parse::<usize>().ok()?;
    if count == 0 || !rest[digits_end..].starts_with(" lines folded") {
        return None;
    }
    if !line.ends_with(']') || line.contains('@') {
        return None;
    }
    const NEEDLE: &str = " | pare recall ";
    let needle_pos = line.rfind(NEEDLE)?;
    let handle_start = needle_pos + NEEDLE.len();
    let handle_str = &line[handle_start..line.len() - 1];
    if handle_str.len() < 2
        || !handle_str.starts_with('h')
        || !handle_str[1..].bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((count, handle_start))
}

fn rewrite_section_markers_to_outer(
    folded_sec: &str,
    sec_lines: &[&str],
    outer_body_start_1based: usize,
    placeholder: &str,
) -> (String, bool, bool) {
    let flines: Vec<&str> = folded_sec.lines().collect();
    let mut out = String::with_capacity(folded_sec.len() + 64);
    let mut cursor = 0usize;
    let mut any_folded = false;
    let mut used_outer = false;

    for (fi, &fl) in flines.iter().enumerate() {
        if fi > 0 {
            out.push('\n');
        }
        if let Some((count, handle_start)) = parse_line_fold_marker(fl) {
            any_folded = true;
            let next_surv = flines[fi + 1..]
                .iter()
                .copied()
                .find(|l| !l.contains("| pare recall "));
            let aligned = cursor.checked_add(count).map_or(false, |end| {
                end <= sec_lines.len()
                    && match next_surv {
                        Some(ns) => {

                            sec_lines.get(end) == Some(&ns)
                                || flines
                                    .get(fi + 1)
                                    .map_or(false, |nl| parse_line_fold_marker(nl).is_some())
                        }
                        None => {
                            end == sec_lines.len()
                                || flines
                                    .get(fi + 1)
                                    .map_or(false, |nl| parse_line_fold_marker(nl).is_some())
                        }
                    }
            });
            if aligned {
                let outer_lo = outer_body_start_1based + cursor;
                let outer_hi = outer_body_start_1based + cursor + count - 1;
                out.push_str(&fl[..handle_start]);
                out.push_str(placeholder);
                out.push(':');
                out.push_str(&outer_lo.to_string());
                out.push('-');
                out.push_str(&outer_hi.to_string());
                out.push(']');
                cursor += count;
                used_outer = true;
            } else {

                out.push_str(fl);
                if let Some(ns) = next_surv {
                    if let Some(rel) = sec_lines[cursor..].iter().position(|&l| l == ns) {
                        cursor += rel;
                    }
                } else {
                    cursor = sec_lines.len();
                }
            }
        } else if fl.contains("| pare recall ") {
            any_folded = true;
            out.push_str(fl);
            if let Some(ns) = flines[fi + 1..]
                .iter()
                .copied()
                .find(|l| !l.contains("| pare recall "))
            {
                if let Some(rel) = sec_lines[cursor..].iter().position(|&l| l == ns) {
                    cursor += rel;
                }
            }
        } else {

            out.push_str(fl);
            if cursor < sec_lines.len() && sec_lines[cursor] == fl {
                cursor += 1;
            } else if let Some(rel) = sec_lines[cursor..].iter().position(|&l| l == fl) {
                cursor += rel + 1;
            }
        }
    }

    (out, any_folded, used_outer)
}

pub(crate) fn is_multi_file_bash_output(text: &str, cmd_hint: Option<&str>) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    if split_multi_file_sections(&lines, text).is_some() {
        return true;
    }
    if let Some(cmd) = cmd_hint {
        if try_split_compound_echo_sep_reads(cmd, &lines, text).is_some() {
            return true;
        }
    }
    false
}

pub(crate) fn extract_multi_file_sections_meta(text: &str) -> Vec<(String, usize, usize)> {
    let lines: Vec<&str> = text.lines().collect();
    let Some(split) = split_multi_file_sections(&lines, text) else {
        return Vec::new();
    };
    split
        .sections
        .into_iter()
        .map(|s| (s.path, s.body_start, s.body_end))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_filter_multi_file_bash_output_with_tier(
    raw: &str,
    cleaned: &str,
    lines: &[&str],
    cmd_hint: Option<&str>,
    tier_aggressive: bool,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> Option<String> {
    let split = split_multi_file_sections(lines, cleaned).or_else(|| {
        cmd_hint.and_then(|c| try_split_compound_echo_sep_reads(c, lines, cleaned))
    })?;

    const OUTER_PLACEHOLDER: &str = "__PARE_MULTI_OUTER_HANDLE__";
    let bounded_cmd = cmd_uses_bounded_file_slice(cmd_hint);
    if let Some(q) = query {
        if session.focus.is_empty() && !q.raw_context.is_empty() {
            session.boost_focus_from_text(&q.raw_context, 2.0);
        }
    }

    let mut out = String::with_capacity(cleaned.len());
    let mut has_written = false;
    let mut any_folded = false;
    let mut used_outer = false;

    for &pl in &lines[..split.prelude_end] {
        if has_written {
            out.push('\n');
        }
        has_written = true;
        out.push_str(pl);
    }

    for sec in &split.sections {
        if let Some(hidx) = sec.header_idx {
            if has_written {
                out.push('\n');
            }
            has_written = true;
            out.push_str(lines[hidx]);
        }

        let mut trimmed_end = sec.body_end;
        while trimmed_end > sec.body_start && lines[trimmed_end - 1].trim().is_empty() {
            trimmed_end -= 1;
        }
        let sec_lines = &lines[sec.body_start..trimmed_end];
        let trailing_blanks = sec.body_end.saturating_sub(trimmed_end);

        if !sec_lines.is_empty() {
            let sec_body = sec_lines.join("\n");
            let sec_explicit_limit = sec.explicit_limit.or_else(|| {
                if bounded_cmd && !tier_aggressive && sec_lines.len() <= 80 {
                    Some(sec_lines.len())
                } else {
                    None
                }
            });
            let folded_sec = filter_file_read_with_range_and_query(
                &sec_body,
                Some(sec.path.as_str()),
                sec.start_line,
                sec_explicit_limit,
                session,
                model,
                query,
            );

            if has_written {
                out.push('\n');
            }
            has_written = true;

            if folded_sec.len() < sec_body.len() && folded_sec.contains("| pare recall ") {
                let outer_body_start_1based = sec.body_start + 1;
                let (rewritten, sec_folded, sec_used_outer) = rewrite_section_markers_to_outer(
                    &folded_sec,
                    sec_lines,
                    outer_body_start_1based,
                    OUTER_PLACEHOLDER,
                );
                out.push_str(&rewritten);
                if sec_folded {
                    any_folded = true;
                }
                if sec_used_outer {
                    used_outer = true;
                }
            } else {

                out.push_str(&sec_body);
            }
        }

        for _ in 0..trailing_blanks {
            if has_written {
                out.push('\n');
            }
            has_written = true;
        }
    }

    if !any_folded {

        return Some(cleaned.to_string());
    }

    let final_out = if used_outer {

        let blob_payload = if raw.lines().count() == lines.len() {
            raw
        } else {
            cleaned
        };
        let outer_h = session.store_blob(blob_payload);
        out.replace(OUTER_PLACEHOLDER, &outer_h)
    } else {
        out
    };

    if final_out.len() < cleaned.len() && final_out.len() < raw.len() {
        Some(final_out)
    } else {
        Some(cleaned.to_string())
    }
}

pub fn filter_command_output(
    raw: &str,
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_command_output_with_query(raw, cmd_hint, exit_code, session, model, None)
}

pub fn filter_command_output_with_query(
    raw: &str,
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    filter_command_output_with_query_and_tier(raw, cmd_hint, exit_code, false, session, model, query)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_command_output_with_query_and_tier(
    raw: &str,
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    tier_aggressive: bool,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let cleaned = clean_terminal_output(raw);
    let lines: Vec<&str> = cleaned.lines().collect();

    let mut is_dedup_eligible = false;
    let mut detected_kind = CmdKind::Generic;
    let result = if (lines.len() <= 8 && cleaned.len() <= 1500) || cleaned.len() < 450 {
        cleaned.clone()
    } else {
        let kind = detect_cmd_kind(cmd_hint, &cleaned);
        detected_kind = kind;
        is_dedup_eligible = !matches!(
            kind,
            CmdKind::FileReadBash | CmdKind::GitDiff | CmdKind::GitStatus | CmdKind::Search
        );

        let multi_file_out = if !matches!(kind, CmdKind::GitDiff | CmdKind::GitStatus | CmdKind::GitLog) {
            try_filter_multi_file_bash_output_with_tier(
                raw,
                &cleaned,
                &lines,
                cmd_hint,
                tier_aggressive,
                session,
                model,
                query,
            )
        } else {
            None
        };
        if let Some(mf_out) = multi_file_out {
            detected_kind = CmdKind::FileReadBash;
            is_dedup_eligible = false;
            mf_out
        } else if lines.len() >= 20
            && (cleaned.contains("##[group]") || cleaned.contains("section_start:"))
            && has_explicit_ci_groups(&lines)
        {
            let mut pins = compute_safety_pins(&lines, PinMode::Log);
            if exit_code.map(|c| c != 0).unwrap_or(false) {
                let start = lines.len().saturating_sub(6);
                for p in &mut pins[start..] {
                    *p = true;
                }
            }
            let doc_focus = session.build_doc_focus(&lines);
            let qscores = query
                .filter(|q| q.has_rich_query)
                .map(|q| QueryScores::compute(&lines, q));
            if let Some(folded_ci) =
                try_compress_ci_groups(&lines, &pins, exit_code, &doc_focus, qscores.as_ref(), session)
            {
                folded_ci
            } else {
                compress_generic_lines_with_stripped(
                    &lines,
                    &lines,
                    &pins,
                    session,
                    model,
                    5,
                    qscores.as_ref(),
                )
            }
        } else {
            match kind {
                CmdKind::FileReadBash => {
                    filter_bash_read_output(&cleaned, &lines, cmd_hint, session, model, query)
                }
                CmdKind::Search => {
                    filter_search_with_prelude(&cleaned, &lines, cmd_hint, session, model, query)
                }
                CmdKind::TestRunner => {
                    filter_test_output_ctx(&lines, cmd_hint, exit_code, session, model, query)
                }
                CmdKind::BuildLint => {
                    filter_build_output_ctx(&lines, cmd_hint, exit_code, session, model, query)
                }
                CmdKind::GitDiff => filter_git_diff_with_hint(&lines, cmd_hint, session, model, query),
                CmdKind::GitStatus => filter_git_status(&lines, session),
                CmdKind::GitLog => filter_git_log(&lines, session),
                CmdKind::PackageInstall => {
                    filter_package_install_ctx(&lines, cmd_hint, exit_code, session, model, query)
                }
                CmdKind::Generic => {
                    let mut pins = compute_safety_pins(&lines, PinMode::Log);
                    if cmd_has_file_list_seg(cmd_hint) {
                        mark_embedded_file_list_lines(&lines, &mut pins);
                    }
                    if exit_code.map(|c| c != 0).unwrap_or(false) {
                        let start = lines.len().saturating_sub(6);
                        for p in &mut pins[start..] {
                            *p = true;
                        }
                    }
                    let qscores = query
                        .filter(|q| q.has_rich_query)
                        .map(|q| QueryScores::compute(&lines, q));
                    let maybe_specialist = lines.len() >= 25
                        && (cleaned.contains("##[group]")
                            || cleaned.contains("section_start:")
                            || lines.iter().take(40).any(|l| {
                                let t = l.trim();
                                parse_buildkit_step_id(t).map_or(false, |(_, h, _)| h)
                                    || dep_tree_connector_prefix_chars(l).is_some()
                                    || parse_git_blame_line(l).is_some()
                                    || t.contains("[bot]")
                                    || t.contains("CHANGES_REQUESTED")
                                    || t.contains("isResolved:")
                                    || t.starts_with("author:")
                            }));
                    let specialist_out = if maybe_specialist {
                        let doc_focus = session.build_doc_focus(&lines);
                        try_compress_ci_groups(
                            &lines,
                            &pins,
                            exit_code,
                            &doc_focus,
                            qscores.as_ref(),
                            session,
                        )
                        .or_else(|| {
                            try_compress_dep_tree(&lines, &pins, &doc_focus, qscores.as_ref(), session)
                        })
                        .or_else(|| {
                            try_compress_git_blame(&lines, &pins, &doc_focus, qscores.as_ref(), session)
                        })
                        .or_else(|| {
                            try_compress_pr_threads(&lines, &pins, &doc_focus, qscores.as_ref(), session)
                        })
                    } else {
                        None
                    };
                    if let Some(folded) = specialist_out {
                        folded
                    } else {
                        compress_generic_lines_with_stripped(
                            &lines,
                            &lines,
                            &pins,
                            session,
                            model,
                            5,
                            qscores.as_ref(),
                        )
                    }
                }
            }
        }
    };

    let result = if !matches!(detected_kind, CmdKind::FileReadBash | CmdKind::GitDiff | CmdKind::Search) {
        dedup_global_warning_templates(&result, session)
    } else {
        result
    };

    let result = if result.lines().any(|l| {
        l.len() > crate::code_fold::GIANT_LINE_THRESHOLD
            || (l.len() >= 540 && l.contains(";base64,"))
            || (l.len() > 1024 && (l.contains("<svg") || l.contains("<SVG")))
    }) {
        let rlines: Vec<&str> = result.lines().collect();
        let doc_focus = session.build_doc_focus(&rlines);
        crate::code_fold::fold_giant_lines_in_text_with_query(&result, &doc_focus, query, session)
            .unwrap_or(result)
    } else {
        result
    };

    let result = if is_dedup_eligible && result.len() > 1500 {
        let res_lines: Vec<&str> = result.lines().collect();
        if res_lines.len() >= 30 {
            let cmd_key = format!("cmd:{:016x}", fnv1a64(cmd_hint.unwrap_or("").as_bytes()));
            let res_hash = timing_invariant_cmd_hash(&res_lines);
            let mut lbuf = String::with_capacity(192);
            let is_failing = exit_code.map_or(false, |rc| rc != 0)
                || (detected_kind != CmdKind::GitLog
                    && res_lines.iter().any(|l| is_hard_error_line_buf(l, &mut lbuf)));
            if !is_failing {
                if let Some(prev) = session.seen_files.get(&cmd_key).cloned() {
                    if prev.hash == res_hash && session.turn.saturating_sub(prev.turn) <= 6 {
                        let label = if detected_kind == CmdKind::GitLog {
                            format!("unchanged git log, seen turn {}", prev.turn)
                        } else {
                            format!("unchanged output, seen turn {}", prev.turn)
                        };
                        format_marker(&prev.handle, res_lines.len(), &label)
                    } else {
                        let _ = session.record_seen_file(&cmd_key, &result, 1, res_lines.len(), res_lines.len(), false);
                        if let Some(sf) = session.seen_files.get_mut(&cmd_key) {
                            sf.hash = res_hash;
                        }
                        result
                    }
                } else {
                    let _ = session.record_seen_file(&cmd_key, &result, 1, res_lines.len(), res_lines.len(), false);
                    if let Some(sf) = session.seen_files.get_mut(&cmd_key) {
                        sf.hash = res_hash;
                    }
                    result
                }
            } else {
                result
            }
        } else {
            result
        }
    } else {
        result
    };

    if let Some(c) = cmd_hint {
        boost_cmd_hint_focus(c, session);
    }
    harvest_focus_from_kept_output(&result, session);

    result
}

fn has_positive_pass_summary(lines: &[&str]) -> bool {
    lines.iter().rev().take(12).any(|l| {
        let t = l.trim();
        let low = t.to_ascii_lowercase();
        t == "PASS"
            || (low.contains("passed") && !low.contains("failed") && !low.contains("error"))
            || low.contains("test result: ok")
            || low.contains("0 failed")
            || low.contains("0 failing")
            || low.contains(" passing (")
            || low.contains("build success")
            || low.starts_with("ok\t")
            || low.starts_with("ok  \t")
            || (low.starts_with("ok ") && (low.contains('\t') || !low.contains("not ok")))
            || (low.starts_with("# fail 0") && low.len() == 8)
    })
}

fn is_vendor_traceback_frame(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    if low.contains("assertionerror") || line.trim_start().starts_with("E   ") {
        return false;
    }
    low.contains("site-packages/")
        || low.contains("site-packages\\")
        || low.contains("dist-packages/")
        || low.contains("/usr/lib/python")
        || low.contains("/usr/local/lib/python")
        || low.contains("/lib/python3.")
        || low.contains("\\lib\\python3.")
        || low.contains("/_pytest/")
        || low.contains("\\_pytest\\")
        || low.contains("/pluggy/")
        || low.contains("\\pluggy\\")
        || low.contains("unittest/case.py")
        || low.contains("unittest\\case.py")
        || low.contains("node_modules/")
        || low.contains("node_modules\\")
        || low.contains("node:internal/")
        || low.contains("node:internal\\")
        || low.contains("internal/modules/")
        || low.contains("internal\\modules\\")
        || low.contains("std::panicking")
        || low.contains("core::ops::function")
        || low.contains("std::rt::lang_start")
        || low.contains("test::__rust_begin_short_backtrace")
        || low.contains("/rustc/")
        || low.contains("testing.trunner")
        || low.contains("runtime/panic.go")
        || low.contains("runtime/asm_")
        || low.contains("at java.base/")
        || low.contains("at sun.reflect.")
        || low.contains("at org.junit.")
        || low.contains("at org.apache.maven.surefire.")
        || low.contains("at jdk.internal.")
}

fn is_truly_empty_cargo_result(t: &str) -> bool {
    t.starts_with("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
}

fn is_maven_important_info(t: &str) -> bool {
    if !t.starts_with("[INFO]") {
        return false;
    }
    if t.contains("BUILD SUCCESS")
        || t.contains("BUILD FAILURE")
        || t.contains("Tests run:")
        || t.contains("Results:")
    {
        return true;
    }

    let rest = t[6..].trim();
    if let Some((num, tail)) = rest.split_once(' ') {
        if !num.is_empty()
            && num.bytes().all(|b| b.is_ascii_digit())
            && matches!(tail.trim(), "error" | "errors" | "warning" | "warnings")
        {
            return true;
        }
    }
    false
}

fn is_maven_footer_noise(t: &str) -> bool {
    t == "[ERROR]"
        || t.starts_with("[ERROR] -> [Help ")
        || t.starts_with("[ERROR] To see the full stack trace")
        || t.starts_with("[ERROR] Re-run Maven using the -X")
        || t.starts_with("[ERROR] For more information about the errors")
}

fn is_maven_general_noise(t: &str, low: &str) -> bool {
    if is_maven_important_info(t) {
        return false;
    }
    (t.starts_with("[INFO]") && !t.contains("ERROR") && !t.contains("FAIL"))
        || t.starts_with("Picked up _JAVA_OPTIONS:")
        || t.starts_with("Picked up JAVA_TOOL_OPTIONS:")
        || low.starts_with("downloading from ")
        || low.starts_with("downloaded from ")
        || low.starts_with("progress (")
}

fn is_pytest_frame_loc(t: &str) -> bool {
    if t.starts_with("File \"") && t.contains(", line ") {
        return true;
    }

    if let Some(pos) = t.find(".py:") {
        let rest = &t[pos + 4..];
        let mut digits = 0usize;
        for b in rest.bytes() {
            if b.is_ascii_digit() {
                digits += 1;
            } else {
                break;
            }
        }
        if digits > 0 && (rest[digits..].starts_with(':') || rest[digits..].starts_with(" in ")) {
            return true;
        }
    }
    false
}

fn is_fixture_local_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.starts_with("def ") || t.starts_with("E ") || t.starts_with('>') {
        return false;
    }
    if let Some((lhs, rhs)) = t.split_once(" = ") {
        let lhs_ok = !lhs.is_empty()
            && lhs.len() <= 40
            && lhs
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        let rhs_is_repr = rhs.starts_with('<')
            || rhs.starts_with("PosixPath(")
            || rhs.starts_with("WindowsPath(")
            || rhs.contains(" at 0x")
            || rhs.starts_with("<_pytest");
        return lhs_ok && rhs_is_repr;
    }
    false
}

fn is_captured_section_header(t: &str) -> bool {
    (t.starts_with("----")
        && (t.contains(" Captured stdout")
            || t.contains(" Captured stderr")
            || t.contains(" Captured log")))
        || (t.starts_with("---- ") && t.ends_with(" stdout ----"))
}

fn trim_pytest_long_tb(lines: &[&str], pins: &[bool], keep: &mut [bool]) {
    let n = lines.len();
    let mut in_failures = false;
    let mut i = 0;

    while i < n {
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();
        if t.starts_with("===") && (low.contains("failures") || low.contains("errors")) {
            in_failures = true;
            i += 1;
            continue;
        }
        if in_failures
            && t.starts_with("===")
            && (low.contains("short test summary")
                || low.contains("warnings summary")
                || low.contains("passed")
                || low.contains("failed"))
        {
            in_failures = false;
            i += 1;
            continue;
        }

        if !in_failures {
            i += 1;
            continue;
        }

        if keep[i] && is_fixture_local_line(lines[i]) {
            let s = i;
            let starts_self = lines[s].trim().starts_with("self = <");
            while i < n && is_fixture_local_line(lines[i]) {
                i += 1;
            }
            if i - s >= 3 || (starts_self && i - s >= 2) {
                for k in (s + 1)..i {
                    keep[k] = false;
                }
            }
            continue;
        }

        if t.starts_with("___") && t.ends_with("___") && t.len() >= 10 {
            let sec_start = i + 1;
            let mut sec_end = sec_start;
            while sec_end < n {
                let st = lines[sec_end].trim();
                if (st.starts_with("___") && st.ends_with("___") && st.len() >= 10)
                    || (st.starts_with("===") && st.ends_with("==="))
                    || is_captured_section_header(st)
                {
                    break;
                }
                sec_end += 1;
            }

            let mut fs = sec_start;
            while fs < sec_end {
                let mut fe = fs;
                while fe < sec_end && !lines[fe].trim().starts_with("_ _ _") {
                    fe += 1;
                }
                trim_single_pytest_frame_body(lines, pins, fs, fe, keep);
                fs = if fe < sec_end { fe + 1 } else { sec_end };
            }
            i = sec_end;
            continue;
        }

        i += 1;
    }
}

fn trim_single_pytest_frame_body(
    lines: &[&str],
    pins: &[bool],
    fs: usize,
    fe: usize,
    keep: &mut [bool],
) {

    let mut arrow_lines: Vec<usize> = Vec::new();
    for k in fs..fe {
        let t = lines[k].trim_start();
        if t.starts_with(">   ") || t.starts_with(">\t") || (t.starts_with("> ") && lines[k].starts_with('>')) {
            arrow_lines.push(k);
        }
    }
    if arrow_lines.is_empty() {
        return;
    }

    let mut k = fs;
    while k < fe {
        let is_indented_code = lines[k].starts_with("    ") && !lines[k].trim_start().starts_with("E   ");
        if is_indented_code {
            let rs = k;
            while k < fe
                && ((lines[k].starts_with("    ") && !lines[k].trim_start().starts_with("E   "))
                    || lines[k].trim().is_empty())
            {
                k += 1;
            }
            if k - rs > 8 {
                for idx in rs..k {
                    let lt = lines[idx].trim();
                    let is_def = idx < rs + 2 && (lt.starts_with("def ") || lt.starts_with("async def "));
                    let near_arrow = arrow_lines
                        .iter()
                        .any(|&a| idx + 2 >= a && idx <= a + 2);
                    let is_caret = !lt.is_empty()
                        && lt.bytes().all(|b| matches!(b, b'^' | b'~' | b' '));
                    let is_err_or_loc = lt.starts_with("E   ")
                        || lt.starts_with("raise ")
                        || lt.starts_with("assert ")
                        || lt.contains("Error(")
                        || lt.contains("Exception(")
                        || is_pytest_frame_loc(lt)
                        || (pins[idx]
                            && (lt.contains("Error")
                                || lt.contains("Exception")
                                || lt.starts_with("raise ")));
                    if !(is_def || near_arrow || is_caret || is_err_or_loc) {
                        keep[idx] = false;
                    }
                }
            }
        } else {
            k += 1;
        }
    }
}

fn dedup_pytest_repeated_frames(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let mut in_failures = false;
    let mut seen_frame_hashes: HashMap<u64, usize> = HashMap::new();
    let mut i = 0;

    while i < n {
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();
        if t.starts_with("===") && (low.contains("failures") || low.contains("errors")) {
            in_failures = true;
            i += 1;
            continue;
        }
        if in_failures
            && t.starts_with("===")
            && (low.contains("short test summary")
                || low.contains("warnings summary")
                || low.contains("passed")
                || low.contains("failed"))
        {
            in_failures = false;
            i += 1;
            continue;
        }
        if !in_failures {
            i += 1;
            continue;
        }

        if t.starts_with("___") && t.ends_with("___") && t.len() >= 10 {
            let sec_start = i + 1;
            let mut sec_end = sec_start;
            while sec_end < n {
                let st = lines[sec_end].trim();
                if (st.starts_with("___") && st.ends_with("___") && st.len() >= 10)
                    || (st.starts_with("===") && st.ends_with("==="))
                    || is_captured_section_header(st)
                {
                    break;
                }
                sec_end += 1;
            }

            let mut fs = sec_start;
            while fs < sec_end {
                let mut fe = fs;
                while fe < sec_end && !lines[fe].trim().starts_with("_ _ _") {
                    fe += 1;
                }
                let block_len = fe - fs;
                if block_len >= 4 {

                    let mut sig_buf = String::new();
                    let mut has_loc = false;
                    for k in fs..fe {
                        let kt = lines[k].trim();
                        if is_pytest_frame_loc(kt) {
                            has_loc = true;
                        }
                        if !kt.is_empty() {
                            sig_buf.push_str(kt);
                            sig_buf.push('\n');
                        }
                    }
                    if has_loc && !sig_buf.is_empty() {
                        let h = fnv1a64(sig_buf.as_bytes());
                        let cnt = seen_frame_hashes.entry(h).or_insert(0);
                        *cnt += 1;
                        if *cnt > 1 {

                            for k in fs..fe {
                                let kt = lines[k].trim();
                                let keep_line = is_pytest_frame_loc(kt)
                                    || kt.starts_with("E   ")
                                    || kt.starts_with("FAILED ")
                                    || kt.starts_with("raise ")
                                    || kt.contains("Error(")
                                    || kt.contains("Exception(");
                                if !keep_line {
                                    keep[k] = false;
                                }
                            }
                        }
                    }
                }
                fs = if fe < sec_end { fe + 1 } else { sec_end };
            }
            i = sec_end;
            continue;
        }
        i += 1;
    }
}

fn fold_vendor_traceback_runs(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let mut i = 0;

    while i < n {

        let t = lines[i].trim();
        let starts_tb = t.starts_with("Traceback (most recent call last)")
            || (t.starts_with("___") && t.ends_with("___") && t.len() >= 10)
            || (keep[i] && is_vendor_traceback_frame(lines[i]));

        if !starts_tb {
            i += 1;
            continue;
        }

        let bs = i;
        i += 1;
        while i < n {
            let st = lines[i].trim();
            if (st.starts_with("===") && st.ends_with("==="))
                || (st.starts_with("___") && st.ends_with("___") && st.len() >= 10)
                || st.starts_with("Traceback (most recent call last)")
                || is_captured_section_header(st)
            {
                break;
            }
            i += 1;
        }
        let be = i;

        let mut user_frames = 0usize;
        let mut vendor_frame_indices: Vec<usize> = Vec::new();
        for k in bs..be {
            let kt = lines[k].trim();
            if is_pytest_frame_loc(kt) || (kt.starts_with("at ") && kt.contains(':')) {
                if is_vendor_traceback_frame(lines[k]) {
                    vendor_frame_indices.push(k);
                } else {
                    user_frames += 1;
                }
            }
        }

        if user_frames >= 1 {

            let mut k = bs;
            while k < be {
                if keep[k] && is_vendor_traceback_frame(lines[k]) {
                    let s = k;
                    let mut vendor_hits = 0usize;
                    while k < be
                        && (is_vendor_traceback_frame(lines[k])
                            || (lines[k].starts_with("    ")
                                && !lines[k].trim().starts_with("E ")
                                && !lines[k].trim().starts_with("> ")))
                    {
                        if is_vendor_traceback_frame(lines[k]) {
                            vendor_hits += 1;
                        }
                        k += 1;
                    }
                    if vendor_hits >= 4 && k - s >= 8 {
                        for m in &mut keep[s..k] {
                            *m = false;
                        }
                    }
                } else {
                    k += 1;
                }
            }
        } else if vendor_frame_indices.len() >= 6 {

            let fold_start_idx = vendor_frame_indices[2];
            let fold_end_idx = vendor_frame_indices[vendor_frame_indices.len() - 2];
            if fold_end_idx > fold_start_idx + 4 {
                for k in fold_start_idx..fold_end_idx {
                    let kt = lines[k].trim();
                    if !(kt.starts_with("E   ")
                        || kt.starts_with("> ")
                        || kt.starts_with("Error:")
                        || kt.contains("Error:")
                        || kt.contains("Exception:"))
                    {
                        keep[k] = false;
                    }
                }
            }
        }
    }
}

fn traceback_frame_template_hash(line: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let bytes = line.trim().as_bytes();
    let max_len = bytes.len().min(220);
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

fn is_framework_or_middleware_frame(line: &str) -> bool {
    if is_vendor_traceback_frame(line) {
        return true;
    }
    let low = line.to_ascii_lowercase();
    if low.contains("assertionerror") || line.trim_start().starts_with("E   ") {
        return false;
    }
    low.contains("middleware")
        || low.contains("/dispatch")
        || low.contains("\\dispatch")
        || low.contains("_dispatch")
        || low.contains("/internal/")
        || low.contains("\\internal\\")
        || low.contains("site-packages/")
        || low.contains("node_modules/")
}

fn is_any_traceback_frame_header(t: &str) -> bool {
    if is_pytest_frame_loc(t) {
        return true;
    }
    if t.starts_with("at ") && (t.contains(':') || t.contains('(')) {
        return true;
    }

    if t.contains(".go:")
        && (t.contains("+0x")
            || t.bytes().last().map_or(false, |b| b.is_ascii_digit()))
    {
        return true;
    }

    if let Some((num, rest)) = t.split_once(": ") {
        if !num.is_empty()
            && num.len() <= 4
            && num.bytes().all(|b| b.is_ascii_digit())
            && rest.contains("::")
        {
            return true;
        }
    }
    false
}

fn is_exception_or_assertion_line(t: &str) -> bool {
    if t.starts_with("E   ") || t.starts_with("raise ") || t.starts_with("panicked at") {
        return true;
    }
    let low = t.to_ascii_lowercase();
    low.contains("assertionerror")
        || low.contains("keyerror:")
        || low.contains("valueerror:")
        || low.contains("typeerror:")
        || low.contains("runtimeerror:")
        || low.contains("attributeerror:")
        || low.contains("exception:")
        || (t.ends_with("Error") && !t.contains(' '))
        || t.contains("Error: ")
        || t.contains("Exception: ")
}

fn fold_repetitive_traceback_frames(
    lines: &[&str],
    doc_focus: &crate::session::DocFocus,
    query: Option<&CompiledQuery>,
    keep: &mut [bool],
) {
    let n = lines.len();
    let mut i = 0usize;
    let mut lazy_qscores: Option<Option<QueryScores>> = None;

    while i < n {
        let t = lines[i].trim();
        let starts_tb = t.starts_with("Traceback (most recent call last)")
            || (t.starts_with("___") && t.ends_with("___") && t.len() >= 10)
            || t.starts_with("goroutine ")
            || t.eq_ignore_ascii_case("stack backtrace:")
            || (keep[i] && is_any_traceback_frame_header(t));
        if !starts_tb {
            i += 1;
            continue;
        }

        let bs = i;
        i += 1;
        while i < n {
            let st = lines[i].trim();
            if (st.starts_with("===") && st.ends_with("==="))
                || (st.starts_with("___") && st.ends_with("___") && st.len() >= 10)
                || st.starts_with("Traceback (most recent call last)")
                || is_captured_section_header(st)
            {
                break;
            }
            i += 1;
        }
        let be = i;

        let mut frames: Vec<(usize, usize, u64, bool)> = Vec::new();
        let mut k = bs;
        let mut in_active_stack = false;
        while k < be {
            let kt = lines[k].trim();
            if is_any_traceback_frame_header(kt) && (keep[k] || in_active_stack) {
                in_active_stack = true;
                let mut fs = k;

                if kt.contains(".go:") && fs > bs && keep[fs - 1] {
                    let prev_t = lines[fs - 1].trim();
                    if !prev_t.is_empty()
                        && !prev_t.starts_with("goroutine ")
                        && !is_any_traceback_frame_header(prev_t)
                        && prev_t.contains('(')
                    {
                        fs -= 1;
                    }
                }
                let tmpl = traceback_frame_template_hash(kt);
                let is_fw = is_framework_or_middleware_frame(lines[k]);
                let mut fe = k + 1;
                if kt.starts_with("File \"") {
                    while fe < be {
                        let nt = lines[fe].trim();
                        if nt.is_empty()
                            || is_any_traceback_frame_header(nt)
                            || is_exception_or_assertion_line(nt)
                            || nt.starts_with("_ _ _")
                            || (!lines[fe].starts_with("    ")
                                && !nt.bytes().all(|b| matches!(b, b'^' | b'~' | b' ')))
                        {
                            break;
                        }
                        fe += 1;
                    }
                } else if is_pytest_frame_loc(kt) {
                    while fe < be {
                        let nt = lines[fe].trim();
                        if nt.is_empty()
                            || is_any_traceback_frame_header(nt)
                            || is_exception_or_assertion_line(nt)
                            || nt.starts_with("_ _ _")
                            || nt.starts_with("E   ")
                            || (!lines[fe].starts_with(' ') && !lines[fe].starts_with('\t'))
                        {
                            break;
                        }
                        fe += 1;
                    }
                } else if kt.contains("::") && fe < be && lines[fe].trim_start().starts_with("at ") {
                    fe += 1;
                }
                frames.push((fs, fe, tmpl, is_fw));
                k = fe;
            } else {
                if in_active_stack
                    && !kt.is_empty()
                    && !kt.starts_with("_ _ _")
                    && !kt.starts_with("Caused by:")
                    && !is_exception_or_assertion_line(kt)
                {
                    in_active_stack = false;
                }
                k += 1;
            }
        }

        if frames.len() < 8 {
            continue;
        }

        let qscores = lazy_qscores
            .get_or_insert_with(|| {
                query
                    .filter(|q| q.has_rich_query)
                    .map(|q| QueryScores::compute(lines, q))
            })
            .as_ref();

        let mut tmpl_counts: HashMap<u64, usize> = HashMap::new();
        for &(_, _, tmpl, _) in &frames {
            *tmpl_counts.entry(tmpl).or_insert(0) += 1;
        }

        let num_frames = frames.len();
        let mut fold_frame = vec![false; num_frames];
        let mut foldable_cnt = 0usize;
        for (fidx, &(fs, fe, tmpl, is_fw)) in frames.iter().enumerate() {
            let is_entry = fidx < 2;
            let is_tail = fidx + 3 >= num_frames;
            if is_entry || is_tail {
                continue;
            }
            let tc = *tmpl_counts.get(&tmpl).unwrap_or(&1);
            if tc < 4 && !is_fw {
                continue;
            }
            let has_err = (fs..fe).any(|li| is_exception_or_assertion_line(lines[li].trim()));
            if has_err {
                continue;
            }
            let is_focused = (fs..fe).any(|li| {
                let df_hit = !doc_focus.is_empty() && doc_focus.score_text(lines[li]).has_rare_exact_t3;
                let q_hit = qscores.map_or(false, |qs| {
                    qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[li] >= 0.75
                });
                df_hit || q_hit
            });
            if is_focused {
                continue;
            }
            fold_frame[fidx] = true;
            foldable_cnt += 1;
        }

        if foldable_cnt < 4 {
            continue;
        }

        for (fidx, &(fs, fe, _, is_fw)) in frames.iter().enumerate() {
            if fold_frame[fidx] {
                for m in &mut keep[fs..fe] {
                    *m = false;
                }

                if fidx + 1 < num_frames && fold_frame[fidx + 1] {
                    let next_fs = frames[fidx + 1].0;
                    if next_fs <= fe + 3 {
                        let only_sep = (fe..next_fs).all(|li| {
                            let lt = lines[li].trim();
                            lt.is_empty() || lt.starts_with("_ _ _")
                        });
                        if only_sep {
                            for m in &mut keep[fe..next_fs] {
                                *m = false;
                            }
                        }
                    }
                }
            } else if fidx < 2 || fidx + 3 >= num_frames || !is_fw {

                for m in &mut keep[fs..fe] {
                    *m = true;
                }
            }
        }
    }
}

fn fold_repetitive_testify_blocks(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let trace_count = lines
        .iter()
        .filter(|l| l.trim().starts_with("Error Trace:"))
        .count();
    if trace_count <= 12 {
        return;
    }
    let mut seen_trace: HashMap<u64, usize> = HashMap::new();
    let mut seen_test: HashMap<u64, usize> = HashMap::new();
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let t = lines[i].trim();
        if t.starts_with("Error Trace:") {
            let h = fnv1a64(t.as_bytes());
            let cnt = seen_trace.entry(h).or_insert(0);
            *cnt += 1;
            if *cnt > 4 {
                keep[i] = false;
            }
        } else if t.starts_with("Test:") {
            let h = fnv1a64(t.as_bytes());
            let cnt = seen_test.entry(h).or_insert(0);
            *cnt += 1;
            if *cnt > 4 {
                keep[i] = false;
            }
        }
    }
}

fn fold_tap_yaml_metadata(
    lines: &[&str],
    doc_focus: &crate::session::DocFocus,
    keep: &mut [bool],
) {
    let n = lines.len();
    let is_tap = lines
        .iter()
        .take(40)
        .any(|l| l.trim().starts_with("TAP version ") || l.trim().starts_with("not ok "));
    if !is_tap {
        return;
    }

    let mut i = 0;
    while i < n {
        let t = lines[i].trim();

        if t == "---" {
            let base_indent = lines[i].bytes().take_while(|&b| b == b' ').count();
            let mut j = i + 1;
            while j < n && lines[j].trim() != "..." {
                j += 1;
            }
            if j < n && j > i + 4 {
                let mut seen_err_stack: HashMap<u64, ()> = HashMap::new();
                let mut k = i + 1;
                while k < j {
                    let kt = lines[k].trim();
                    let kind = lines[k].bytes().take_while(|&b| b == b' ').count();
                    let drop_key = kt.starts_with("compare:")
                        || kt.starts_with("typeName:")
                        || kt.starts_with("columnNumber:")
                        || kt.starts_with("tapChild:")
                        || kt.starts_with("functionName:")
                        || kt.starts_with("pattern:");
                    if drop_key {
                        keep[k] = false;
                        k += 1;
                        while k < j
                            && (lines[k].trim().is_empty()
                                || lines[k].bytes().take_while(|&b| b == b' ').count() > kind)
                        {
                            keep[k] = false;
                            k += 1;
                        }
                        continue;
                    }

                    if kt.starts_with("error:") || kt.starts_with("stack:") {
                        k += 1;
                        while k < j
                            && (lines[k].trim().is_empty()
                                || lines[k].bytes().take_while(|&b| b == b' ').count() > kind)
                        {
                            let st = lines[k].trim();
                            if is_vendor_traceback_frame(lines[k]) {
                                keep[k] = false;
                            } else if st.starts_with("at ") || st.contains("Error:") {
                                seen_err_stack.insert(fnv1a64(st.as_bytes()), ());
                            }
                            k += 1;
                        }
                        continue;
                    }

                    if kt.starts_with("actual:") && !seen_err_stack.is_empty() {
                        k += 1;
                        while k < j
                            && (lines[k].trim().is_empty()
                                || lines[k].bytes().take_while(|&b| b == b' ').count() > kind)
                        {
                            let st = lines[k].trim();
                            if is_vendor_traceback_frame(lines[k])
                                || (!st.is_empty() && seen_err_stack.contains_key(&fnv1a64(st.as_bytes())))
                            {
                                keep[k] = false;
                            }
                            k += 1;
                        }
                        continue;
                    }

                    if kt.starts_with("source:") {
                        let s_start = k;
                        k += 1;
                        while k < j
                            && (lines[k].trim().is_empty()
                                || lines[k].bytes().take_while(|&b| b == b' ').count() > kind)
                        {
                            k += 1;
                        }
                        if k - s_start > 4 {
                            let mut kept_src = 0usize;
                            for m in (s_start + 1)..k {
                                let mt = lines[m].trim();
                                let is_highlight = !mt.is_empty()
                                    && (mt.contains("t.test")
                                        || mt.contains("expect(")
                                        || mt.contains("assert")
                                        || mt.contains("=>")
                                        || (!doc_focus.is_empty()
                                            && doc_focus.score_text(lines[m]).score >= 2.5));
                                if is_highlight && kept_src < 2 {
                                    keep[m] = true;
                                    kept_src += 1;
                                } else {
                                    keep[m] = false;
                                }
                            }
                            if kept_src == 0 {
                                if let Some(first_non_empty) =
                                    ((s_start + 1)..k).find(|&m| !lines[m].trim().is_empty())
                                {
                                    keep[first_non_empty] = true;
                                }
                            }
                        }
                        continue;
                    }

                    if kind > base_indent && is_vendor_traceback_frame(lines[k]) {
                        keep[k] = false;
                    }
                    k += 1;
                }
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
}

fn javac_warning_class_hash(msg: &str) -> u64 {
    let low = msg.to_ascii_lowercase();
    if low.contains("has been deprecated") || low.contains("is deprecated") {
        return 0x4D56_0101;
    }
    if low.contains("unchecked ") || low.contains("unchecked call") || low.contains("unchecked cast") {
        return 0x4D56_0102;
    }
    if low.contains("raw type") || low.contains("rawtypes") {
        return 0x4D56_0103;
    }
    if low.contains("redundant cast") || low.contains("varargs") {
        return 0x4D56_0104;
    }

    if let Some(lb) = msg.find('[') {
        if let Some(rb) = msg[lb + 1..].find(']') {
            let tag = &msg[lb + 1..lb + 1 + rb];
            if !tag.is_empty() && tag.len() <= 24 && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return fnv1a64(tag.as_bytes()) ^ 0x4D56_01FF;
            }
        }
    }
    line_template_hash(msg) ^ 0x4D56_0100
}

fn dedup_maven_and_node_warnings(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let mut seen_pom: HashMap<u64, usize> = HashMap::new();
    let mut seen_javac: HashMap<u64, usize> = HashMap::new();
    let mut seen_node_warn: HashMap<u64, usize> = HashMap::new();

    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let t = lines[i].trim();

        if t.starts_with("[WARNING] The POM for ") && t.contains("is invalid") {
            let cnt = seen_pom.entry(0x4D56_0001).or_insert(0);
            *cnt += 1;
            if *cnt > 2 {
                keep[i] = false;
            }
            continue;
        }
        if (t.starts_with("[ERROR]") || t.starts_with("[WARNING]"))
            && t.contains("dependencies.dependency.systemPath")
        {
            let cnt = seen_pom.entry(0x4D56_0002).or_insert(0);
            *cnt += 1;
            if *cnt > 2 {
                keep[i] = false;
            }
            continue;
        }

        if t.starts_with("[WARNING] ") && t.contains(":[") && t.contains("] ") {
            if let Some(pos) = t.find("] ") {

                let after = &t[pos + 2..];
                if let Some(pos2) = after.find("] ") {
                    let msg = after[pos2 + 2..].trim();
                    let h = javac_warning_class_hash(msg);
                    let cnt = seen_javac.entry(h).or_insert(0);
                    *cnt += 1;
                    if *cnt > 2 {
                        keep[i] = false;
                        let mut j = i + 1;
                        while j < n && j <= i + 5 {
                            let jt = lines[j].trim();
                            if jt.starts_with("required:")
                                || jt.starts_with("found:")
                                || jt.starts_with("location:")
                                || jt.starts_with("symbol:")
                                || jt.starts_with("reason:")
                            {
                                keep[j] = false;
                                j += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    continue;
                }
            }
        }

        if t.starts_with("(node:") && t.contains("Warning:") {
            if let Some((_, msg)) = t.split_once(") ") {
                let h = fnv1a64(msg.as_bytes());
                let cnt = seen_node_warn.entry(h).or_insert(0);
                *cnt += 1;
                if *cnt > 1 {
                    keep[i] = false;
                }
            }
        }
    }
}

#[inline]
fn contains_ascii_ci(hay: &str, needle_lower: &[u8]) -> bool {
    let hb = hay.as_bytes();
    let nl = needle_lower.len();
    if nl == 0 || hb.len() < nl {
        return false;
    }
    let first = needle_lower[0];
    for i in 0..=(hb.len() - nl) {
        if hb[i].to_ascii_lowercase() == first {
            let mut matched = true;
            for k in 1..nl {
                if hb[i + k].to_ascii_lowercase() != needle_lower[k] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
    }
    false
}

fn is_pytest_collected_line(low: &str) -> bool {
    low.contains("collected ") && low.contains(" item")
}

#[inline]
fn is_pytest_collected_line_ci(t: &str) -> bool {
    contains_ascii_ci(t, b"collected ") && contains_ascii_ci(t, b" item")
}

fn is_pytest_progress_dots_line(t: &str) -> bool {

    let body = if let Some(lb) = t.rfind('[') {
        if t.ends_with("%]") {
            t[..lb].trim_end()
        } else {
            t
        }
    } else {
        t
    };
    if body.len() < 4 {
        return false;
    }
    let check_dots = |s: &str| {
        s.len() >= 3
            && s.as_bytes().contains(&b'.')
            && s.bytes()
                .all(|b| matches!(b, b'.' | b's' | b'x' | b'X' | b' '))
    };
    if check_dots(body) {
        return true;
    }

    if let Some((left, right)) = body.split_once(' ') {
        if left.ends_with(".py") && check_dots(right.trim()) {
            return true;
        }
    }
    false
}

fn has_final_test_summary(lines: &[&str]) -> bool {
    lines.iter().rev().take(12).any(|l| {
        let t = l.trim();
        let low = t.to_ascii_lowercase();
        t == "PASS"
            || low.starts_with("test result:")
            || low.starts_with("test suites:")
            || low.starts_with("test files ")
            || low.starts_with("tests run:")
            || low.starts_with("# tests ")
            || low.starts_with("# fail ")
            || low.contains("build success")
            || low.contains("build failure")
            || (low.contains(" passing (") && t.len() < 60)
            || (t.starts_with("===")
                && t.ends_with("===")
                && (low.contains("passed") || low.contains("failed") || low.contains("error")))
    })
}

fn mark_empty_cargo_suites(lines: &[&str], total_cargo_results: usize) -> Vec<bool> {
    let n = lines.len();
    let mut skip = vec![false; n];
    if total_cargo_results < 2 {
        return skip;
    }
    for i in 0..n {
        let t = lines[i].trim();
        let is_hdr = t.starts_with("Running unittests ")
            || t.starts_with("Running tests/")
            || t.starts_with("Running ")
            || t.starts_with("Doc-tests ");
        if !is_hdr {
            continue;
        }
        let mut j = i + 1;
        while j < n && lines[j].trim().is_empty() {
            j += 1;
        }
        if j < n && lines[j].trim() == "running 0 tests" {
            let mut k = j + 1;
            while k < n && lines[k].trim().is_empty() {
                k += 1;
            }
            if k < n && is_truly_empty_cargo_result(lines[k].trim()) {
                for m in i..=k {
                    skip[m] = true;
                }
            }
        }
    }
    skip
}

fn is_verbose_app_log_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty()
        || t.starts_with("===")
        || t.starts_with("--- ")
        || t.contains("::test_")
        || is_maven_important_info(t)
    {
        return false;
    }
    let low = t.to_ascii_lowercase();
    if is_pytest_collected_line(&low) {
        return false;
    }
    t.contains(" - DEBUG - ")
        || t.contains(" - INFO - ")
        || t.contains(" - TRACE - ")
        || t.contains(" DEBUG ")
        || t.contains(" INFO ")
        || t.contains(" TRACE ")
        || t.starts_with("DEBUG ")
        || t.starts_with("DEBUG:")
        || t.starts_with("INFO ")
        || t.starts_with("INFO:")
        || t.starts_with("TRACE ")
        || t.contains("[DEBUG]")
        || t.contains("[INFO]")
        || t.contains("[TRACE]")
        || t.contains("| DEBUG |")
        || t.contains("| INFO |")
        || t.contains("\tDEBUG\t")
        || t.contains("\tINFO\t")
        || low.contains("level=debug")
        || low.contains("level=info")
        || low.contains("level=trace")
        || low.contains("\"level\":\"debug\"")
        || low.contains("\"level\": \"debug\"")
        || low.contains("\"level\":\"info\"")
        || low.contains("\"level\": \"info\"")
}

fn has_explicit_test_failure(lines: &[&str]) -> bool {
    lines.iter().any(|l| {
        let t = l.trim();
        let low = t.to_ascii_lowercase();
        t.starts_with("FAILED ")
            || t.starts_with("ERROR ")
            || t.starts_with("--- FAIL:")
            || t.starts_with("FAIL\t")
            || t.starts_with("not ok ")
            || t == "failures:"
            || t.starts_with("Traceback (most recent call last)")
            || (t.starts_with("===")
                && t.ends_with("===")
                && (low.contains("failures")
                    || low.contains("errors")
                    || low.contains(" failed")))
            || (low.starts_with("test result:") && low.contains("failed") && !low.contains("0 failed"))
            || (t.contains("::") && (t.contains(" FAILED") || t.contains(" ERROR")))
            || (t.starts_with("test ") && t.ends_with("... FAILED"))
    })
}

#[inline(never)]
#[allow(dead_code)]
fn filter_test_output(
    lines: &[&str],
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_test_output_ctx(lines, None, exit_code, session, model, None)
}

#[inline(never)]
fn filter_test_output_ctx(
    lines: &[&str],
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let n = lines.len();
    let pins = compute_safety_pins(lines, PinMode::TestBuild);

    let mut lower_buf = String::with_capacity(256);
    let has_real_failure = has_explicit_test_failure(lines);

    let has_non_log_hard_err = (0..n).any(|i| {
        pins[i] && !is_verbose_app_log_line(lines[i]) && is_hard_error_line_buf(lines[i], &mut lower_buf)
    });
    let has_summary = has_final_test_summary(lines);
    let passing_line_indices: Vec<usize> = (0..n)
        .filter(|&i| !pins[i] && crate::shield::is_passing_test_result_line(lines[i].trim()))
        .collect();
    let first_passing_idx = passing_line_indices.first().copied();
    let is_truncated_passing_stream =
        !has_summary && passing_line_indices.len() >= 5;

    let inferred_pass = exit_code == Some(0)
        || (exit_code.is_none()
            && !has_real_failure
            && !has_non_log_hard_err
            && (has_positive_pass_summary(lines) || is_truncated_passing_stream));

    if !inferred_pass && n <= 40 && (has_real_failure || has_non_log_hard_err) {
        let total_b: usize = lines.iter().map(|l| l.len() + 1).sum();
        let frame_hdr_cnt = lines
            .iter()
            .filter(|l| is_any_traceback_frame_header(l.trim()))
            .count();
        if total_b <= 2600 && frame_hdr_cnt < 8 {
            return lines.join("\n");
        }
    }

    let total_cargo_results = lines
        .iter()
        .filter(|l| l.trim().starts_with("test result:"))
        .count();
    let empty_cargo_suite = mark_empty_cargo_suites(lines, total_cargo_results);

    let mut keep = vec![false; n];
    let file_list_keep = if cmd_has_file_list_seg(cmd_hint) {
        let mut fl = vec![false; n];
        mark_embedded_file_list_lines(lines, &mut fl);
        Some(fl)
    } else {
        None
    };

    let mut tail_keep_start = n.saturating_sub(2);
    let mut non_empty_tail = 0usize;
    for idx in (0..n).rev() {
        if !lines[idx].trim().is_empty() {
            non_empty_tail += 1;
            if non_empty_tail == 2 {
                tail_keep_start = idx;
                break;
            }
        }
    }

    if inferred_pass {
        let mut kept_npm_echo = 0usize;
        for i in 0..n {
            let t = lines[i].trim();
            if (empty_cargo_suite[i] || (total_cargo_results >= 3 && is_truly_empty_cargo_result(t)))
                && i < tail_keep_start
            {
                continue;
            }

            if total_cargo_results > 0 && t.starts_with("Finished ") {
                continue;
            }
            if is_maven_footer_noise(t) {
                continue;
            }
            if !pins[i] && is_verbose_app_log_line(lines[i]) {
                continue;
            }

            if i < 4 && t.starts_with("> ") && kept_npm_echo < 2 {
                keep[i] = true;
                kept_npm_echo += 1;
                continue;
            }
            if is_pytest_collected_line_ci(t) {
                keep[i] = true;
                continue;
            }

            if is_truncated_passing_stream && first_passing_idx == Some(i) {
                keep[i] = true;
                continue;
            }
            if is_maven_important_info(t) || pins[i] || i >= tail_keep_start {
                keep[i] = true;
            }
        }
        dedup_warnings_summary(lines, &mut keep);
        dedup_maven_and_node_warnings(lines, &mut keep);
        if let Some(ref fl) = file_list_keep {
            for i in 0..n {
                if fl[i] {
                    keep[i] = true;
                }
            }
        }
        return emit_with_markers(lines, &keep, session, "passing tests");
    }

    let has_short_test_summary = n > 60
        && lines.iter().any(|l| {
            let lt = l.trim();
            lt.starts_with("====") && lt.contains("short test summary")
        });
    let inline_failed_count = if has_short_test_summary {
        lines
            .iter()
            .filter(|l| {
                let lt = l.trim();
                lt.contains("::") && (lt.contains(" FAILED") || lt.contains(" ERROR")) && !lt.starts_with("FAILED ")
            })
            .count()
    } else {
        0
    };
    let fold_redundant_inline_failed = has_short_test_summary && inline_failed_count >= 8;
    let mut inline_failed_kept = 0usize;
    let mut in_failure_section = false;
    let mut in_captured_log = false;
    let mut captured_start = 0usize;
    let mut captured_ranges: Vec<(usize, usize)> = Vec::new();
    let mut kept_npm_echo = 0usize;

    for i in 0..n {
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();

        if (empty_cargo_suite[i] || (total_cargo_results >= 3 && is_truly_empty_cargo_result(t)))
            && i < tail_keep_start
        {
            keep[i] = false;
            continue;
        }
        if total_cargo_results > 0 && t.starts_with("Finished ") {
            keep[i] = false;
            continue;
        }
        if is_maven_footer_noise(t) || is_maven_general_noise(t, &low) {
            keep[i] = false;
            continue;
        }
        if i < 4 && t.starts_with("> ") && kept_npm_echo < 2 {
            keep[i] = true;
            kept_npm_echo += 1;
            continue;
        }
        if is_maven_important_info(t) || is_pytest_collected_line(&low) {
            keep[i] = true;
            continue;
        }

        if is_captured_section_header(t) {
            if in_captured_log && i > captured_start + 8 {
                captured_ranges.push((captured_start, i));
            }
            in_captured_log = true;
            captured_start = i + 1;
            keep[i] = true;
            continue;
        }

        let is_section_boundary = (t.starts_with("===") && t.ends_with("==="))
            || (t.starts_with("___") && t.ends_with("___") && t.len() >= 10)
            || t == "failures:"
            || low.starts_with("test result:")
            || low.starts_with("short test summary");

        if in_captured_log && is_section_boundary {
            if i > captured_start + 8 {
                captured_ranges.push((captured_start, i));
            }
            in_captured_log = false;
        }

        if t.starts_with("===")
            && (low.contains("failures")
                || low.contains("errors")
                || low.contains("short test summary"))
        {
            in_failure_section = true;
            keep[i] = true;
            continue;
        }
        if t.starts_with("===")
            && (low.contains("warnings summary")
                || low.contains("passed")
                || low.contains("failed")
                || low.contains("test session starts"))
        {
            keep[i] = true;
            if low.contains("passed") && !low.contains("failed") {
                in_failure_section = false;
            }
            continue;
        }
        if t == "failures:" || t.starts_with("Summary of all failing tests") {
            in_failure_section = true;
            keep[i] = true;
            continue;
        }
        if low.starts_with("test result:")
            || low.starts_with("tests:")
            || low.starts_with("test suites:")
            || low.starts_with("tests ")
            || low.starts_with("test files ")
        {
            in_failure_section = false;
            keep[i] = true;
            continue;
        }

        if in_captured_log {
            keep[i] = pins[i];
            continue;
        }

        if pins[i] {

            if fold_redundant_inline_failed
                && !in_failure_section
                && t.contains("::")
                && (t.contains(" FAILED") || t.contains(" ERROR"))
                && !t.starts_with("FAILED ")
                && !t.starts_with("ERROR ")
            {
                if inline_failed_kept < 2 {
                    inline_failed_kept += 1;
                    keep[i] = true;
                } else {
                    keep[i] = false;
                }
            } else {
                keep[i] = true;
            }
            continue;
        }

        if crate::shield::is_passing_test_result_line(t) {
            keep[i] = is_truncated_passing_stream && (first_passing_idx == Some(i) || i + 2 >= n);
            continue;
        }
        if is_pytest_progress_dots_line(t) {
            keep[i] = false;
            continue;
        }

        if in_failure_section {
            keep[i] = !is_passing_test_noise(t, &low);
            continue;
        }

        if is_passing_test_noise(t, &low)
            || (!has_real_failure && is_verbose_app_log_line(lines[i]))
        {
            keep[i] = false;
            continue;
        }

        if i + 2 >= n {
            keep[i] = true;
        }
    }

    if in_captured_log && n > captured_start + 8 {
        captured_ranges.push((captured_start, n));
    }

    let doc_focus = session.build_doc_focus(lines);

    trim_pytest_long_tb(lines, &pins, &mut keep);

    dedup_pytest_repeated_frames(lines, &mut keep);

    dedup_repeated_pytest_failure_blocks(lines, &doc_focus, &mut keep);

    fold_vendor_traceback_runs(lines, &mut keep);

    fold_repetitive_traceback_frames(lines, &doc_focus, query, &mut keep);

    fold_repetitive_testify_blocks(lines, &mut keep);

    fold_tap_yaml_metadata(lines, &doc_focus, &mut keep);

    let (mk_pin_thresh, mk_boost_thresh) = mk_thresholds_cmd(model);
    let mut dual_pred: Option<DualPred> = None;

    for (cs, ce) in captured_ranges {
        let sub = &lines[cs..ce];
        if sub.len() > 8 {
            if model.loaded && n > 30 && sub.len() > 24 && dual_pred.is_none() {
                dual_pred = Some(predict_cmd_dual(lines, "test", &doc_focus, cmd_hint, query, model));
            }
            let sub_pins = compute_safety_pins(sub, PinMode::Log);
            let (hashes, _) = crate::log_cluster::compute_template_freqs(sub);
            let mut counts: HashMap<u64, usize> = HashMap::new();
            for &h in &hashes {
                *counts.entry(h).or_insert(0) += 1;
            }
            let mut seen: HashMap<u64, usize> = HashMap::new();
            let long_cap = sub.len() > 24;
            for r in 0..sub.len() {
                let gi = cs + r;
                let c = *counts.get(&hashes[r]).unwrap_or(&1);
                let sn = seen.entry(hashes[r]).or_insert(0);
                *sn += 1;
                let is_inj = is_prompt_injection_line(sub[r].trim());
                let mk_hit = !is_inj
                    && dual_pred
                        .as_ref()
                        .map_or(false, |d| d.mk[gi] >= mk_pin_thresh);
                let rare_ok = if c < 4 && *sn <= 1 {
                    if long_cap && !is_inj {
                        dual_pred.as_ref().map_or(true, |d| {
                            d.sal[gi] >= 0.22 || d.mk[gi] >= mk_boost_thresh
                        })
                    } else {
                        !is_inj
                    }
                } else {
                    false
                };
                keep[gi] = sub_pins[r] || mk_hit || r < 2 || r + 2 >= sub.len() || rare_ok;
            }
        }
    }

    dedup_warnings_summary(lines, &mut keep);
    dedup_maven_and_node_warnings(lines, &mut keep);

    let is_test_struct_hdr = |line: &str| -> bool {
        let t = line.trim();
        t.starts_with("===")
            || t.starts_with("___")
            || t.starts_with("FAILED ")
            || t.starts_with("ERROR ")
            || t.starts_with("--- FAIL:")
            || t.starts_with("FAIL ")
            || t.starts_with("E   ")
            || t.starts_with(">   ")
            || t == "failures:"
            || t.starts_with("test result:")
    };
    let unpinned_kept = (0..n)
        .filter(|&i| keep[i] && !pins[i] && i < tail_keep_start && !is_test_struct_hdr(lines[i]))
        .count();
    if model.loaded && n > 30 && (unpinned_kept > 55 || dual_pred.is_some()) {
        let dual = dual_pred
            .get_or_insert_with(|| predict_cmd_dual(lines, "test", &doc_focus, cmd_hint, query, model));
        let mut mk_rescues: Vec<(usize, f32)> = Vec::new();
        for i in 0..n {
            if keep[i] || pins[i] || empty_cargo_suite[i] {
                continue;
            }
            let t = lines[i].trim();
            if t.is_empty()
                || is_prompt_injection_line(t)
                || crate::shield::is_passing_test_result_line(t)
                || is_pytest_progress_dots_line(t)
                || is_maven_footer_noise(t)
            {
                continue;
            }
            if dual.mk[i] >= mk_pin_thresh {
                let low = t.to_ascii_lowercase();
                if !is_passing_test_noise(t, &low) && !is_maven_general_noise(t, &low) {
                    mk_rescues.push((i, dual.mk[i]));
                }
            }
        }
        if !mk_rescues.is_empty() {
            crate::session::heapsort_by(&mut mk_rescues, |a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (idx, _) in mk_rescues.into_iter().take(6) {
                keep[idx] = true;
            }
        }

        if unpinned_kept > 55 {
            let mut hard_pins = vec![false; n];
            for i in 0..n {
                if keep[i]
                    && (pins[i]
                        || i >= tail_keep_start
                        || is_test_struct_hdr(lines[i])
                        || is_maven_important_info(lines[i].trim()))
                {
                    hard_pins[i] = true;
                }
            }
            let mut pol = ViterbiPolicy::default();
            pol.lambda = 0.022;
            pol.keep_head = 2;
            pol.keep_tail = 2;
            pol.top_k = 4;
            let vit_keep = select_lines_dual(
                lines,
                lines,
                &dual.sal,
                &dual.mk,
                &hard_pins,
                PayloadShape::Log,
                pol,
                mk_pin_thresh,
                mk_boost_thresh,
            );
            for i in 0..n {
                if keep[i] && !hard_pins[i] && !vit_keep[i] {
                    keep[i] = false;
                }
            }
        }
    }

    if let Some(ref fl) = file_list_keep {
        for i in 0..n {
            if fl[i] {
                keep[i] = true;
            }
        }
    }

    emit_with_markers(lines, &keep, session, "test output")
}

fn pytest_error_sig_hash(norm: &str) -> u64 {
    let bytes = norm.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'0' && i + 2 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            if j - (i + 2) >= 4 {
                out.extend_from_slice(b"<HEX>");
                i = j;
                continue;
            }
        }
        if bytes[i].is_ascii_digit() {
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j - i >= 7 {
                out.extend_from_slice(b"<ID>");
            } else {
                out.extend_from_slice(&bytes[i..j]);
            }
            i = j;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    fnv1a64(&out)
}

fn dedup_repeated_pytest_failure_blocks(
    lines: &[&str],
    doc_focus: &crate::session::DocFocus,
    keep: &mut [bool],
) {
    let n = lines.len();
    let has_summary = lines.iter().any(|l| {
        let t = l.trim();
        (t.starts_with("====") && t.contains("short test summary"))
            || t.starts_with("FAILED ")
    });

    let mut blocks: Vec<(usize, usize, usize, u64)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let t = lines[i].trim();
        if t.starts_with("____") && t.ends_with("____") && t.len() >= 12 {
            let start = i;
            let mut j = i + 1;
            let mut last_e_sig: Option<(usize, u64)> = None;
            while j < n {
                let jt = lines[j].trim();
                if (jt.starts_with("____") && jt.ends_with("____") && jt.len() >= 12)
                    || (jt.starts_with("====") && jt.ends_with("====") && jt.len() >= 12)
                {
                    break;
                }
                if let Some(rest) = lines[j].strip_prefix("E   ") {
                    let norm = rest.trim();
                    if !norm.is_empty() {

                        let h = if has_summary {
                            line_template_hash(norm)
                        } else {
                            pytest_error_sig_hash(norm)
                        };
                        last_e_sig = Some((j, h));
                    }
                }
                j += 1;
            }
            if let Some((e_idx, sig)) = last_e_sig {
                if j >= start + 5 {
                    blocks.push((start, j, e_idx, sig));
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }

    let min_group = if has_summary { 4 } else { 3 };
    if blocks.len() < min_group {
        return;
    }
    let mut sig_counts: HashMap<u64, usize> = HashMap::new();
    for &(_, _, _, sig) in &blocks {
        *sig_counts.entry(sig).or_insert(0) += 1;
    }
    let mut seen: HashMap<u64, usize> = HashMap::new();
    for (bs, be, e_idx, sig) in blocks {
        if *sig_counts.get(&sig).unwrap_or(&0) < min_group {
            continue;
        }
        let header_focused = !doc_focus.is_empty() && {
            let h = doc_focus.score_text(lines[bs]);
            h.has_rare_exact_t3 || h.score >= 3.5
        };
        let c = seen.entry(sig).or_insert(0);
        *c += 1;
        let max_exemplars = 2usize;
        if *c > max_exemplars && !header_focused {
            let fold_start = if has_summary { bs } else { bs + 1 };
            for k in fold_start..be {
                keep[k] = false;
            }
            if !has_summary {
                keep[bs] = true;
                keep[e_idx] = true;
            }
        }
    }
}

fn is_py_warning_line(t: &str) -> bool {
    if !t.contains("Warning:") {
        return false;
    }
    if let Some(pos) = t.find(".py:") {
        let rest = &t[pos + 4..];
        let mut digits = 0usize;
        for b in rest.bytes() {
            if b.is_ascii_digit() {
                digits += 1;
            } else {
                break;
            }
        }
        return digits > 0 && rest[digits..].starts_with(':');
    }
    false
}

fn is_pytest_warn_test_header(lines: &[&str], idx: usize) -> bool {
    if idx + 1 >= lines.len() {
        return false;
    }
    let line = lines[idx];
    let t = line.trim();
    !line.starts_with(' ')
        && !t.is_empty()
        && !t.starts_with("===")
        && t.contains("::")
        && is_py_warning_line(lines[idx + 1].trim())
}

fn pytest_warning_key(warn_trimmed: &str) -> u64 {
    if let Some((before, after)) = warn_trimmed.split_once("Warning:") {
        let cls = before
            .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .next()
            .unwrap_or("");
        let msg_hash = line_template_hash(after.trim());
        fnv1a64(cls.as_bytes()).wrapping_mul(0x9e3779b97f4a7c15) ^ msg_hash
    } else {
        line_template_hash(warn_trimmed)
    }
}

fn dedup_warnings_summary(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let banner_pos = lines.iter().position(|l| {
        let t = l.trim();
        t.starts_with("===") && contains_ascii_ci(t, b"warnings summary")
    });

    let (range_start, range_end) = if let Some(bp) = banner_pos {
        keep[bp] = true;
        let mut end = n;
        for j in (bp + 1)..n {
            if lines[j].trim().starts_with("===") {
                keep[j] = true;
                end = j;
                break;
            }
        }
        (bp + 1, end)
    } else {

        let warn_cnt = lines.iter().filter(|l| is_py_warning_line(l.trim())).count();
        if warn_cnt < 4 {
            return;
        }
        let end = lines
            .iter()
            .rposition(|l| l.trim().starts_with("==="))
            .unwrap_or(n);
        (0, end)
    };

    let total_warnings = (range_start..range_end)
        .filter(|&i| is_py_warning_line(lines[i].trim()))
        .count();
    if total_warnings <= 3 {

        return;
    }

    let cap = if total_warnings >= 15 { 1 } else { 2 };
    let mut seen_warn: HashMap<u64, usize> = HashMap::new();
    let mut file_warn_hdrs_kept = 0usize;
    let mut i = range_start;

    while i < range_end {
        let t = lines[i].trim();
        if t.starts_with("-- Docs:") {
            keep[i] = false;
            i += 1;
            continue;
        }

        if !lines[i].starts_with(' ')
            && t.contains(": ")
            && (t.ends_with(" warning") || t.ends_with(" warnings"))
        {
            file_warn_hdrs_kept += 1;
            if file_warn_hdrs_kept > 3 {
                keep[i] = false;
            }
            i += 1;
            continue;
        }

        let (block_start, w_idx) = if is_pytest_warn_test_header(lines, i) {
            (i, i + 1)
        } else if is_py_warning_line(t) {
            (i, i)
        } else {
            i += 1;
            continue;
        };

        let mut block_end = w_idx + 1;
        while block_end < range_end && block_end <= w_idx + 4 {
            let bl = lines[block_end];
            let bt = bl.trim();
            if is_py_warning_line(bt) || is_pytest_warn_test_header(lines, block_end) {
                break;
            }
            if bl.starts_with("    ")
                || (bl.starts_with("  ")
                    && (bt.starts_with("http://") || bt.starts_with("https://")))
            {
                block_end += 1;
            } else if bt.is_empty() {
                block_end += 1;
                break;
            } else {
                break;
            }
        }

        let key = pytest_warning_key(lines[w_idx].trim());
        let cnt = seen_warn.entry(key).or_insert(0);
        *cnt += 1;
        if *cnt > cap {

            for k in block_start..block_end {
                keep[k] = false;
            }
        }
        i = block_end;
    }

    for j in range_end..n {
        if lines[j].trim().starts_with("-- Docs:") {
            keep[j] = false;
        }
    }
}

fn is_passing_test_noise(t: &str, low: &str) -> bool {
    if t.is_empty() {
        return true;
    }
    if is_pytest_collected_line(low) {
        return false;
    }
    if crate::shield::is_passing_test_result_line(t) || is_pytest_progress_dots_line(t) {
        return true;
    }
    if (low.starts_with("test ") && (low.ends_with("... ok") || low.ends_with("... ignored")))
        || low.starts_with("compiling ")
        || low.starts_with("checking ")
        || low.starts_with("downloading ")
        || low.starts_with("downloaded ")
        || low.starts_with("updating crates.io")
        || low.starts_with("updating git repository")
        || low.starts_with("fresh ")
        || low.starts_with("locking ")
        || low.starts_with("blocking waiting for file lock")
        || low.starts_with("running ")
        || low.starts_with("doc-tests ")
        || low.starts_with("finished ")
        || low.starts_with("go: downloading ")
        || low.starts_with("go: finding ")
        || low.starts_with("go: extracting ")
        || low.starts_with("info: syncing channel updates")
        || low.starts_with("info: downloading component")
        || (low.starts_with("[info]") && !is_maven_important_info(t))
        || (low.starts_with("> task :")
            && (low.ends_with("up-to-date") || low.ends_with("no-source")))
    {
        return true;
    }
    if low.contains(" passed")
        && !low.contains("failed")
        && !low.contains("error")
        && !t.starts_with("===")
    {
        return true;
    }
    if low.contains(" skipped") && !low.contains("failed") && !t.starts_with("===") {
        return true;
    }
    if low.starts_with("collecting ")
        || low.starts_with("platform ")
        || low.starts_with("rootdir:")
        || low.starts_with("configfile:")
        || low.starts_with("plugins:")
        || low.starts_with("cachedir:")
        || low.starts_with("testpaths:")
        || low.starts_with("tap version")
        || low.starts_with("# subtest:")
        || low.starts_with("duration_ms:")
        || low.starts_with("duration  ")
        || low.starts_with("start at  ")
        || low.starts_with("environment ")
        || t.starts_with("RUN  v")
        || low.starts_with("running tests with seed")
        || low.starts_with("exclude:  ")
        || low.starts_with("npm notice")
    {
        return true;
    }

    if let Some(rest) = low.strip_prefix("ok") {
        if rest.starts_with('\t')
            || (rest.starts_with(' ') && rest.trim_start_matches(' ').starts_with('\t'))
        {
            return !low.contains("fail");
        }
    }
    if let Some(rest) = t.strip_prefix('?') {
        if rest.starts_with('\t')
            || (rest.starts_with(' ') && rest.trim_start_matches(' ').starts_with('\t'))
        {
            return true;
        }
    }
    if t.starts_with("PASS ")
        || t.starts_with("✓ ")
        || t.starts_with("✔ ")
        || t.starts_with("√ ")
        || t.starts_with("ok ")
        || t.starts_with("=== RUN ")
        || t.starts_with("=== PAUSE ")
        || t.starts_with("=== CONT ")
        || t.starts_with("--- PASS:")
        || t.starts_with("    --- PASS:")
        || t == "---"
        || t == "..."
    {
        return true;
    }
    false
}

fn is_clippy_boilerplate_line(st: &str) -> bool {
    st.starts_with("= help: for further information visit http")
        || st.starts_with("= help: to override ")
        || (st.starts_with("= note: ") && st.contains("implied by `-D warnings`"))
        || (st.starts_with("= note: `-D ") && st.contains("implied by"))
}

fn strip_clippy_multiline_help_diffs(lines: &[&str], keep: &mut [bool]) {
    let n = lines.len();
    let mut i = 0;
    while i < n {
        let st = lines[i].trim();
        if is_clippy_boilerplate_line(st) {
            keep[i] = false;
            i += 1;
            continue;
        }
        if st.starts_with("help:") {
            let mut k = i + 1;
            let mut has_tilde_diff = false;
            while k < n && k < i + 28 {
                let kt = lines[k].trim();
                if kt.is_empty() {
                    break;
                }
                if kt.starts_with('|')
                    || kt.contains(" | ")
                    || kt.contains(" ~ ")
                    || kt.starts_with('~')
                    || kt.starts_with('+')
                    || kt.starts_with('-')
                    || lines[k].starts_with("   ")
                {
                    if kt.contains(" ~ ") || kt.starts_with('~') || kt.starts_with('+') || kt.starts_with('-') {
                        has_tilde_diff = true;
                    }
                    k += 1;
                } else {
                    break;
                }
            }
            if (k - i) >= 4 && (has_tilde_diff || (k - i) >= 5) {
                for m in &mut keep[i..k] {
                    *m = false;
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
}

fn is_ruff_code(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() < 3 || b.len() > 8 {
        return false;
    }
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_uppercase() {
        i += 1;
    }
    if i == 0 || i > 4 || i == b.len() {
        return false;
    }
    let dlen = b.len() - i;
    (2..=4).contains(&dlen) && b[i..].iter().all(|c| c.is_ascii_digit())
}

fn parse_tsc_diag(t: &str) -> Option<u64> {
    if !t.contains("error TS") && !t.contains("warning TS") {
        return None;
    }
    let b = t.as_bytes();
    if b.len() < 9 {
        return None;
    }
    for i in 0..=(b.len() - 8) {
        if b[i] == b' '
            && b[i + 1] == b'T'
            && b[i + 2] == b'S'
            && b[i + 3].is_ascii_digit()
            && b[i + 4].is_ascii_digit()
            && b[i + 5].is_ascii_digit()
            && b[i + 6].is_ascii_digit()
        {

            let code_end = if i + 7 < b.len() && b[i + 7] == b':' {
                i + 7
            } else if i + 8 < b.len() && b[i + 7].is_ascii_digit() && b[i + 8] == b':' {
                i + 8
            } else {
                continue;
            };
            let code = &b[i + 1..code_end];
            let mut key = [0u8; 11];
            key[0..4].copy_from_slice(b"tsc:");
            key[4..4 + code.len()].copy_from_slice(code);
            return Some(fnv1a64(&key[..4 + code.len()]));
        }
    }
    None
}

fn parse_eslint_diag(raw: &str) -> Option<(bool, u64)> {
    if !raw.starts_with(' ') && !raw.starts_with('\t') {
        return None;
    }
    let t = raw.trim();
    let toks: Vec<&str> = t.split_whitespace().collect();
    if toks.len() < 4 {
        return None;
    }

    let (lstr, cstr) = toks[0].split_once(':')?;
    if lstr.is_empty()
        || cstr.is_empty()
        || lstr.len() > 6
        || cstr.len() > 6
        || !lstr.bytes().all(|b| b.is_ascii_digit())
        || !cstr.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let is_err = match toks[1] {
        "error" => true,
        "warning" => false,
        _ => return None,
    };
    let rule = *toks.last()?;
    if rule.len() < 3
        || rule.ends_with('.')
        || !rule.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/' | b'@' | b'.')
        })
        || !(rule.contains('-') || rule.contains('/') || rule.bytes().all(|b| b.is_ascii_lowercase()))
    {
        return None;
    }
    let prefix: u64 = if is_err { 0xE511_0001 } else { 0xE511_0002 };
    Some((is_err, fnv1a64(rule.as_bytes()) ^ prefix))
}

fn is_eslint_file_header(lines: &[&str], idx: usize) -> bool {
    let raw = lines[idx];
    if raw.starts_with(' ') || raw.starts_with('\t') {
        return false;
    }
    let t = raw.trim();
    if t.is_empty() || t.contains(' ') || !(t.contains('/') || t.contains('\\') || t.contains('.')) {
        return false;
    }
    idx + 1 < lines.len() && parse_eslint_diag(lines[idx + 1]).is_some()
}

fn is_mypy_url_note(t: &str) -> bool {
    contains_ascii_ci(t, b"note: see https://mypy.readthedocs")
        || contains_ascii_ci(t, b"note: see http://")
        || contains_ascii_ci(t, b"note: see https://")
}

fn parse_mypy_diag(t: &str) -> Option<u64> {
    if !t.ends_with(']') {
        return None;
    }
    let after_py = if let Some(p) = t.find(".py:") {
        &t[p + 4..]
    } else if let Some(p) = t.find(".pyi:") {
        &t[p + 5..]
    } else {
        return None;
    };
    let mut d = 0usize;
    for b in after_py.bytes() {
        if b.is_ascii_digit() {
            d += 1;
        } else {
            break;
        }
    }
    if d == 0 || !after_py[d..].starts_with(':') {
        return None;
    }
    if !after_py.contains(": error:") && !after_py.contains(": warning:") {
        return None;
    }
    let lb = t.rfind('[')?;
    let code = &t[lb + 1..t.len() - 1];
    if code.len() < 2
        || code.len() > 40
        || !code
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return None;
    }
    Some(fnv1a64(code.as_bytes()) ^ 0xA1B2_C3D4_0001)
}

fn parse_golangci_diag(t: &str) -> Option<u64> {
    if !t.ends_with(')') {
        return None;
    }
    let go_pos = t.find(".go:")?;
    let after_go = &t[go_pos + 4..];
    let mut d = 0usize;
    for b in after_go.bytes() {
        if b.is_ascii_digit() {
            d += 1;
        } else {
            break;
        }
    }
    if d == 0 || !after_go[d..].starts_with(':') {
        return None;
    }
    let lp = t.rfind('(')?;
    let linter = &t[lp + 1..t.len() - 1];
    if linter.len() < 2
        || linter.len() > 32
        || !linter
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return None;
    }
    Some(fnv1a64(linter.as_bytes()) ^ 0x601A_0001)
}

fn parse_ruff_single_line(t: &str) -> Option<u64> {
    let py_pos = t.find(".py:")?;
    let after = &t[py_pos + 4..];
    let mut idx = 0usize;
    let ab = after.as_bytes();
    while idx < ab.len() && ab[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == 0 || idx >= ab.len() || ab[idx] != b':' {
        return None;
    }
    idx += 1;
    let c_start = idx;
    while idx < ab.len() && ab[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == c_start || idx + 1 >= ab.len() || ab[idx] != b':' || ab[idx + 1] != b' ' {
        return None;
    }
    let rest = after[idx + 2..].trim_start();
    let code = rest.split_whitespace().next()?;
    if is_ruff_code(code) {
        Some(fnv1a64(code.as_bytes()) ^ 0x52FF_0001)
    } else {
        None
    }
}

fn hash_normalized_warn_header(t: &str) -> u64 {

    let mut h: u64 = 0xcbf29ce484222325;
    let b = t.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'`' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            while i < b.len() && b[i] != q {
                i += 1;
            }
            if i < b.len() {
                i += 1;
            }
            h ^= b'*' as u64;
            h = h.wrapping_mul(0x100000001b3);
        } else {
            h ^= b[i] as u64;
            h = h.wrapping_mul(0x100000001b3);
            i += 1;
        }
    }
    h
}

fn detect_multiline_diag_block_key(lines: &[&str], i: usize) -> Option<u64> {
    let n = lines.len();
    let t = lines[i].trim();
    if t.is_empty() {
        return None;
    }

    if (t.starts_with("warning: ") || t.starts_with("warning["))
        && !t.contains(" generated ")
        && !t.contains("warning emitted")
    {
        let has_arrow = (i + 1..=(i + 2).min(n.saturating_sub(1)))
            .any(|k| lines[k].trim().starts_with("--> "));
        if has_arrow {
            return Some(hash_normalized_warn_header(t) ^ 0xC119_0001);
        }
    }

    if let Some(first_tok) = t.split_whitespace().next() {
        if is_ruff_code(first_tok) && i + 1 < n {
            let nxt = lines[i + 1].trim();
            if nxt.starts_with("--> ") || nxt.starts_with('|') || nxt.contains(" | ") {
                return Some(fnv1a64(first_tok.as_bytes()) ^ 0x52FF_0002);
            }
        }
    }
    None
}

fn find_multiline_diag_block_end(lines: &[&str], start: usize) -> usize {
    let n = lines.len();
    let mut j = start + 1;
    while j < n && j < start + 36 {
        let s = lines[j];
        let st = s.trim();
        if st.is_empty() {

            j += 1;
            break;
        }
        if detect_multiline_diag_block_key(lines, j).is_some()
            || st.starts_with("error[")
            || st.starts_with("error:")
            || st.starts_with("Found ")
            || (st.starts_with("warning: ") && st.contains(" generated "))
        {
            break;
        }
        if st.starts_with("--> ")
            || st.starts_with('|')
            || st.starts_with("= note:")
            || st.starts_with("= help:")
            || st.starts_with("help:")
            || st.starts_with("note:")
            || st.starts_with('^')
            || st.starts_with('~')
            || s.starts_with(' ')
            || (st.contains(" | ")
                && st.bytes().next().map_or(false, |b| b.is_ascii_digit()))
        {
            j += 1;
        } else {
            break;
        }
    }
    j
}

#[inline(never)]
fn dedup_build_diagnostics(
    lines: &[&str],
    doc_focus: &crate::session::DocFocus,
    keep: &mut [bool],
) -> bool {
    let n = lines.len();
    let mut folded_lines = 0usize;

    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let t = lines[i].trim();
        if is_mypy_url_note(t)
            || (n > 30
                && (t.starts_with("For more information about an error, try `rustc --explain")
                    || (t.starts_with("= note: `#[warn(") && t.ends_with("on by default"))))
        {
            keep[i] = false;
            folded_lines += 1;
        }
    }

    #[derive(Clone, Copy)]
    enum SingleTag {
        Tsc(u64),
        Eslint(bool, u64),
        Mypy(u64),
        Golangci(u64),
        Ruff(u64),
        MavenWarn(u64),
    }

    let parse_maven_warn = |t: &str| -> Option<u64> {
        let rest = t.strip_prefix("[WARNING] ")?;

        if let Some(pos) = rest.find("] [") {
            let after = &rest[pos + 3..];
            if let Some(end) = after.find(']') {
                let tag = &after[..end];
                if !tag.is_empty() && tag.len() <= 32 {
                    return Some(fnv1a64(tag.as_bytes()) ^ 0x4D56_4E57);
                }
            }
        }
        if let Some(pos) = rest.find("]:[") {
            let _ = pos;
        }
        if let Some(pos) = rest.find(".java:[") {
            let after = &rest[pos + 7..];
            if let Some(end) = after.find("] ") {
                let msg = after[end + 2..].trim();
                if !msg.is_empty() {
                    return Some(javac_warning_class_hash(msg));
                }
            }
        }
        None
    };

    let mut single_tags: Vec<Option<SingleTag>> = vec![None; n];
    let mut rule_counts: HashMap<u64, usize> = HashMap::new();
    let mut eslint_errors = 0usize;
    let mut eslint_warnings = 0usize;

    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let t = lines[i].trim();
        if let Some(k) = parse_tsc_diag(t) {
            single_tags[i] = Some(SingleTag::Tsc(k));
            *rule_counts.entry(k).or_insert(0) += 1;
        } else if let Some((is_err, k)) = parse_eslint_diag(lines[i]) {
            single_tags[i] = Some(SingleTag::Eslint(is_err, k));
            *rule_counts.entry(k).or_insert(0) += 1;
            if is_err {
                eslint_errors += 1;
            } else {
                eslint_warnings += 1;
            }
        } else if let Some(k) = parse_mypy_diag(t) {
            single_tags[i] = Some(SingleTag::Mypy(k));
            *rule_counts.entry(k).or_insert(0) += 1;
        } else if let Some(k) = parse_golangci_diag(t) {
            single_tags[i] = Some(SingleTag::Golangci(k));
            *rule_counts.entry(k).or_insert(0) += 1;
        } else if let Some(k) = parse_ruff_single_line(t) {
            single_tags[i] = Some(SingleTag::Ruff(k));
            *rule_counts.entry(k).or_insert(0) += 1;
        } else if let Some(k) = parse_maven_warn(t) {
            single_tags[i] = Some(SingleTag::MavenWarn(k));
            *rule_counts.entry(k).or_insert(0) += 1;
        }
    }

    let eslint_suppress_warns = eslint_errors >= 1 && eslint_warnings >= 10;
    let mut seen_single: HashMap<u64, usize> = HashMap::new();
    let mut any_eslint_folded = false;

    for i in 0..n {
        let Some(tag) = single_tags[i] else {
            continue;
        };
        let (key, is_eslint_warn, is_mypy) = match tag {
            SingleTag::Tsc(k)
            | SingleTag::Golangci(k)
            | SingleTag::Ruff(k)
            | SingleTag::MavenWarn(k) => (k, false, false),
            SingleTag::Mypy(k) => (k, false, true),
            SingleTag::Eslint(is_err, k) => (k, !is_err, false),
        };
        let total = *rule_counts.get(&key).unwrap_or(&0);
        if total < 4 {
            continue;
        }
        let cap = if is_eslint_warn && eslint_suppress_warns {
            1
        } else if total >= 15 {
            2
        } else {
            3
        };
        let is_focused = !doc_focus.is_empty() && {
            let h = doc_focus.score_text(lines[i]);
            h.has_rare_exact_t3 || h.score >= 3.0
        };
        let seen = seen_single.entry(key).or_insert(0);
        *seen += 1;
        if *seen > cap && !is_focused {
            keep[i] = false;
            folded_lines += 1;
            if matches!(tag, SingleTag::Eslint(_, _)) {
                any_eslint_folded = true;
            }
            if is_mypy {

                let mut j = i + 1;
                while j < n && j <= i + 2 && lines[j].trim().contains(": note:") {
                    if keep[j] {
                        keep[j] = false;
                        folded_lines += 1;
                    }
                    j += 1;
                }
            }
        }
    }

    if any_eslint_folded {
        let mut i = 0;
        while i < n {
            if is_eslint_file_header(lines, i) {
                let hdr = i;
                let mut j = i + 1;
                while j < n && parse_eslint_diag(lines[j]).is_some() {
                    j += 1;
                }
                if j > hdr + 1 && (hdr + 1..j).all(|k| !keep[k]) {
                    if keep[hdr] {
                        keep[hdr] = false;
                        folded_lines += 1;
                    }
                    if j < n && lines[j].trim().is_empty() && keep[j] {
                        keep[j] = false;
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    let mut blocks: Vec<(usize, usize, u64)> = Vec::new();
    let mut block_counts: HashMap<u64, usize> = HashMap::new();
    let mut i = 0usize;
    while i < n {
        if keep[i] {
            if let Some(bkey) = detect_multiline_diag_block_key(lines, i) {
                let end = find_multiline_diag_block_end(lines, i);
                if end > i + 1 {
                    blocks.push((i, end, bkey));
                    *block_counts.entry(bkey).or_insert(0) += 1;
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }

    let mut seen_blocks: HashMap<u64, usize> = HashMap::new();
    for (bs, be, bkey) in blocks {
        let total = *block_counts.get(&bkey).unwrap_or(&0);
        if total < 4 {
            continue;
        }
        let is_focused = !doc_focus.is_empty()
            && (bs..be).any(|k| {
                let h = doc_focus.score_text(lines[k]);
                h.has_rare_exact_t3 || h.score >= 3.0
            });
        let seen = seen_blocks.entry(bkey).or_insert(0);
        *seen += 1;
        if *seen > 2 && !is_focused {
            for k in bs..be {
                if keep[k] {
                    keep[k] = false;
                    folded_lines += 1;
                }
            }
        }
    }

    folded_lines >= 4
}

#[allow(dead_code)]
fn filter_build_output(
    lines: &[&str],
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_build_output_ctx(lines, None, exit_code, session, model, None)
}

#[inline(never)]
fn filter_build_output_ctx(
    lines: &[&str],
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let n = lines.len();
    let pins = compute_safety_pins(lines, PinMode::TestBuild);
    let mut lower_buf = String::with_capacity(256);

    let has_hard_err = (0..n).any(|i| pins[i] && is_hard_error_line_buf(lines[i], &mut lower_buf));
    let has_explicit_build_ok = lines.iter().rev().take(12).any(|l| {
        let low = l.trim().to_ascii_lowercase();
        low.starts_with("finished ")
            || low.contains("build success")
            || low.contains("built in ")
            || low.contains("compiled successfully")
            || low.contains("postbuild complete")
            || low.contains("build complete")
            || low.starts_with("done in ")
            || low.contains(" done in ")
            || low.contains("all checks passed")
            || low.contains("no issues found")
            || low.contains("exited with code 0")
            || low.contains("exit code 0")
            || low.contains("exit status 0")
            || low.contains("0 errors")
    });
    let inferred_ok = (exit_code == Some(0) && !has_hard_err)
        || (exit_code.is_none() && !has_hard_err && has_explicit_build_ok);

    let doc_focus = session.build_doc_focus(lines);

    if inferred_ok {
        let mut keep = vec![false; n];
        for i in 0..n {
            let t = lines[i].trim();
            if is_maven_footer_noise(t) || is_clippy_boilerplate_line(t) {
                continue;
            }
            let is_embedded_diff = t.starts_with("--- a/")
                || t.starts_with("+++ b/")
                || t.starts_with("@@ ")
                || t.starts_with("diff --git ");
            if is_maven_important_info(t) || is_embedded_diff || pins[i] || i + 2 >= n {
                keep[i] = true;
            }
        }
        strip_clippy_multiline_help_diffs(lines, &mut keep);
        dedup_build_diagnostics(lines, &doc_focus, &mut keep);
        dedup_maven_and_node_warnings(lines, &mut keep);
        return emit_with_markers(lines, &keep, session, "build output");
    }

    let mut keep_pre = vec![true; n];
    let mut debug_dropped = 0usize;
    for i in 0..n {
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();

        if t.starts_with("--- a/")
            || t.starts_with("+++ b/")
            || t.starts_with("@@ ")
            || t.starts_with("diff --git ")
        {
            keep_pre[i] = true;
            continue;
        }
        if is_maven_footer_noise(t) || is_clippy_boilerplate_line(t) {
            keep_pre[i] = false;
            continue;
        }
        if is_maven_important_info(t) {
            keep_pre[i] = true;
            continue;
        }
        if pins[i] {
            continue;
        }
        if t.contains("[DEBUG]")
            || t.contains("[TRACE]")
            || t.contains(" - DEBUG - ")
            || t.contains(" - TRACE - ")
        {
            keep_pre[i] = false;
            debug_dropped += 1;
            continue;
        }
        if is_maven_general_noise(t, &low)
            || low.starts_with("compiling ")
            || low.starts_with("downloading ")
            || low.starts_with("downloaded ")
            || low.starts_with("fresh ")
            || low.starts_with("checking ")
            || low.starts_with("updating ")
            || low.starts_with("locking ")
            || low.starts_with("unpacking ")
            || low.starts_with("info: syncing channel updates")
            || low.starts_with("info: downloading component")
            || low.starts_with("info: installing component")
            || low.starts_with("info: default toolchain")
            || low.starts_with("go: downloading ")
            || low.starts_with("go: finding ")
            || low.starts_with("transforming (")
            || low.contains("modules transformed")
            || low.contains("| gzip:")
            || low.starts_with("gcc ")
            || low.starts_with("clang ")
            || low.starts_with("cc ")
            || low.starts_with("running ")
            || low.starts_with("blocking waiting")
            || low.starts_with("doc-tests ")
            || low.starts_with("npm notice")
            || low.starts_with("yarn run ")
            || low.starts_with("-- found ")
            || low.starts_with("-- looking for ")
            || low.starts_with("-- performing test ")
            || low.starts_with("-- detecting ")
            || low.starts_with("-- check for working ")
            || low.starts_with("-- configuring done")
            || low.starts_with("-- generating done")
            || (low.starts_with("make[")
                && (low.contains("entering directory")
                    || low.contains("leaving directory")
                    || low.contains("nothing to be done")))
            || (low.starts_with('[')
                && (low.contains("%] building ")
                    || low.contains("%] linking ")
                    || low.contains("%] built target")))
        {
            keep_pre[i] = false;
        }
    }

    if debug_dropped > 0 && !keep_pre.iter().any(|&k| k) && n >= 2 {
        keep_pre[0] = true;
        keep_pre[n - 1] = true;
    }

    strip_clippy_multiline_help_diffs(lines, &mut keep_pre);
    let did_dedup_diags = dedup_build_diagnostics(lines, &doc_focus, &mut keep_pre);
    dedup_maven_and_node_warnings(lines, &mut keep_pre);

    let surviving_non_pin = (0..n).filter(|&i| keep_pre[i] && !pins[i]).count();
    if !did_dedup_diags && surviving_non_pin > 40 {

        let eff_pins: Vec<bool> = (0..n).map(|i| pins[i] && keep_pre[i]).collect();
        return compress_generic_lines(lines, &eff_pins, session, model, 3);
    }

    if model.loaded && n > 35 && surviving_non_pin > 25 {
        let (mk_pin_thresh, mk_boost_thresh) = mk_thresholds_cmd(model);
        let dual = predict_cmd_dual(lines, "build", &doc_focus, cmd_hint, query, model);
        let mut mk_rescues: Vec<(usize, f32)> = Vec::new();
        for i in 0..n {
            if keep_pre[i] || pins[i] {
                continue;
            }
            let t = lines[i].trim();
            if t.is_empty()
                || is_prompt_injection_line(t)
                || is_maven_footer_noise(t)
                || is_clippy_boilerplate_line(t)
            {
                continue;
            }
            if dual.mk[i] >= mk_pin_thresh {
                let low = t.to_ascii_lowercase();
                if !is_maven_general_noise(t, &low)
                    && !low.starts_with("compiling ")
                    && !low.starts_with("downloading ")
                    && !low.starts_with("fresh ")
                    && !t.contains("[DEBUG]")
                    && !t.contains("[TRACE]")
                {
                    mk_rescues.push((i, dual.mk[i]));
                }
            }
        }
        if !mk_rescues.is_empty() {
            crate::session::heapsort_by(&mut mk_rescues, |a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (idx, _) in mk_rescues.into_iter().take(5) {
                keep_pre[idx] = true;
            }
        }

        if surviving_non_pin > 25 {
            let mut hard_pins = vec![false; n];
            for i in 0..n {
                if !keep_pre[i] {
                    continue;
                }
                let t = lines[i].trim();
                let is_diff = t.starts_with("--- a/")
                    || t.starts_with("+++ b/")
                    || t.starts_with("@@ ")
                    || t.starts_with("diff --git ");
                if pins[i] || is_diff || is_maven_important_info(t) || i + 2 >= n {
                    hard_pins[i] = true;
                }
            }
            let mut pol = ViterbiPolicy::default();
            pol.lambda = 0.022;
            pol.keep_head = 1;
            pol.keep_tail = 2;
            pol.top_k = 3;
            let vit_keep = select_lines_dual(
                lines,
                lines,
                &dual.sal,
                &dual.mk,
                &hard_pins,
                PayloadShape::Log,
                pol,
                mk_pin_thresh,
                mk_boost_thresh,
            );
            for i in 0..n {
                if keep_pre[i] && !hard_pins[i] && !vit_keep[i] {
                    keep_pre[i] = false;
                }
            }
        }
    }

    emit_with_markers(lines, &keep_pre, session, "build output")
}

fn is_valid_git_diff_line(line: &str, seen_hunk: bool) -> bool {
    if line.is_empty() {
        return true;
    }
    if line.starts_with(' ')
        || line.starts_with('+')
        || line.starts_with('-')
        || line.starts_with("@@ ")
        || line.starts_with('\\')
    {
        return true;
    }
    if !seen_hunk {
        if line.starts_with("index ")
            || line.starts_with("old mode ")
            || line.starts_with("new mode ")
            || line.starts_with("deleted file mode ")
            || line.starts_with("new file mode ")
            || line.starts_with("copy from ")
            || line.starts_with("copy to ")
            || line.starts_with("rename from ")
            || line.starts_with("rename to ")
            || line.starts_with("similarity index ")
            || line.starts_with("dissimilarity index ")
            || line.starts_with("Binary files ")
            || line.starts_with("GIT binary patch")
        {
            return true;
        }
    }
    false
}

fn is_diff_header_metadata_keep(line: &str) -> bool {
    line.starts_with("diff --git ")
        || line.starts_with("--- ")
        || line.starts_with("+++ ")
        || line.starts_with("@@ ")
        || is_cargo_fmt_diff_header(line)
        || line.starts_with("new file mode ")
        || line.starts_with("deleted file mode ")
        || line.starts_with("old mode ")
        || line.starts_with("new mode ")
        || line.starts_with("rename from ")
        || line.starts_with("rename to ")
        || line.starts_with("copy from ")
        || line.starts_with("copy to ")
        || line.starts_with("similarity index ")
        || line.starts_with("Binary files ")
        || line.starts_with("\\ No newline")
}

fn is_generated_or_lockfile_diff(header_low: &str, sec_len: usize) -> bool {
    header_low.contains("package-lock.json")
        || header_low.contains("cargo.lock")
        || header_low.contains("yarn.lock")
        || header_low.contains("pnpm-lock.yaml")
        || header_low.contains("poetry.lock")
        || header_low.contains("uv.lock")
        || header_low.contains("bun.lock")
        || header_low.contains("flake.lock")
        || header_low.contains("mix.lock")
        || header_low.contains("pipfile.lock")
        || header_low.contains("composer.lock")
        || header_low.contains("gemfile.lock")
        || header_low.contains("go.sum")
        || header_low.contains(".pb.go")
        || header_low.contains("_generated.")
        || header_low.contains(".min.js")
        || header_low.contains(".min.css")
        || header_low.contains(".js.map")
        || header_low.contains(".css.map")
        || header_low.contains(".map ")
        || header_low.ends_with(".map")
        || header_low.contains(".snap")
        || header_low.contains(".svg")
        || header_low.contains("/fixtures/")
        || header_low.contains("/snapshots/")
        || (header_low.contains("changelog.md") && sec_len > 60)
        || (header_low.contains(".d.ts") && sec_len > 60)
}

fn is_test_or_doc_diff_path(header_low: &str) -> bool {
    header_low.contains("/test/")
        || header_low.contains("/tests/")
        || header_low.contains("/__tests__/")
        || header_low.contains("/test_")
        || header_low.contains(" a/test_")
        || header_low.contains(" b/test_")
        || header_low.contains("_test.")
        || header_low.contains(".test.")
        || header_low.contains(".spec.")
        || header_low.contains("test.java")
        || header_low.contains("tests.java")
        || header_low.contains(".md")
        || header_low.contains(".rst")
        || header_low.contains("/docs/")
        || header_low.contains(" b/docs/")
}

fn is_test_doc_config_or_migration_diff_path(header_low: &str) -> bool {
    is_test_or_doc_diff_path(header_low)
        || header_low.contains("/migrations/")
        || header_low.contains("/migrate/")
        || header_low.contains("/snapshots/")
        || header_low.contains(".snap")
        || header_low.ends_with(".json")
        || header_low.contains(".json ")
        || header_low.ends_with(".yaml")
        || header_low.contains(".yaml ")
        || header_low.ends_with(".yml")
        || header_low.contains(".yml ")
        || header_low.ends_with(".toml")
        || header_low.contains(".toml ")
        || header_low.ends_with(".xml")
        || header_low.contains(".xml ")
        || header_low.ends_with(".sql")
        || header_low.contains(".sql ")
        || header_low.ends_with(".ini")
        || header_low.ends_with(".cfg")
}

fn is_important_test_diff_addition(line: &str) -> bool {
    let body = line.strip_prefix('+').unwrap_or(line).trim_start();
    body.starts_with("def ")
        || body.starts_with("async def ")
        || body.starts_with("class ")
        || body.starts_with("fn ")
        || body.starts_with("pub fn ")
        || body.starts_with("async fn ")
        || body.starts_with("func ")
        || body.starts_with("test(")
        || body.starts_with("it(")
        || body.starts_with("describe(")
        || body.starts_with("@Test")
        || body.starts_with("#[test]")
        || body.starts_with("#[tokio::test]")
        || body.starts_with("assert")
        || body.starts_with("self.assert")
        || body.starts_with("expect(")
        || body.starts_with("require.")
        || body.starts_with("t.Error")
        || body.starts_with("t.Fatal")
}

fn is_new_file_decl_addition(line: &str) -> bool {
    if is_important_test_diff_addition(line) {
        return true;
    }
    let body = line.strip_prefix('+').unwrap_or(line).trim_start();
    body.starts_with("pub struct ")
        || body.starts_with("struct ")
        || body.starts_with("pub enum ")
        || body.starts_with("enum ")
        || body.starts_with("pub trait ")
        || body.starts_with("trait ")
        || body.starts_with("impl ")
        || body.starts_with("impl<")
        || body.starts_with("export ")
        || body.starts_with("interface ")
        || body.starts_with("type ")
        || body.starts_with("function ")
        || body.starts_with("async function ")
        || body.starts_with("public class ")
        || body.starts_with("public interface ")
}

fn is_diff_change_line(line: &str) -> bool {
    (line.starts_with('+') && !line.starts_with("+++ "))
        || (line.starts_with('-') && !line.starts_with("--- "))
}

fn looks_like_embedded_linter_segment(sub: &[&str]) -> bool {
    let mut hits = 0usize;
    for &l in sub.iter().take(60) {
        let t = l.trim();
        if t.starts_with("error[E")
            || t.starts_with("warning: ")
            || t.starts_with("--> ")
            || (t.starts_with("Found ") && (t.contains(" error") || t.contains(" warning")))
            || parse_tsc_diag(t).is_some()
            || parse_mypy_diag(t).is_some()
            || parse_golangci_diag(t).is_some()
            || parse_ruff_single_line(t).is_some()
            || parse_eslint_diag(l).is_some()
            || t.split_whitespace().next().map_or(false, is_ruff_code)
        {
            hits += 1;
            if hits >= 2 {
                return true;
            }
        }
    }
    false
}

#[inline(never)]
fn filter_non_diff_segment(
    sub: &[&str],
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    let m = sub.len();
    let has_cargo_prelude = sub.iter().any(|l| {
        let t = l.trim();
        t.starts_with("Compiling ") || t.starts_with("Finished ") || t.starts_with("test result:")
    });
    if m <= 6 || (m <= 10 && !has_cargo_prelude) {
        return sub.join("\n");
    }

    let is_stat = sub
        .iter()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.contains("changed,") && (l.contains("insertion") || l.contains("deletion")))
        .unwrap_or(false);
    if is_stat && m > 12 {
        let doc_focus = session.build_doc_focus(sub);
        let mut keep = vec![false; m];
        for k in 0..m {
            if k < 8
                || k + 2 >= m
                || (!doc_focus.is_empty() && doc_focus.score_text(sub[k]).score >= 3.0)
            {
                keep[k] = true;
            }
        }
        return emit_with_markers(sub, &keep, session, "diff stat");
    }

    let joined_sample = sub[..m.min(60)].join("\n");
    if has_test_runner_content_markers(&joined_sample)
        || sub.iter().any(|l| {
            let t = l.trim();
            t.starts_with("--- PASS:")
                || t.starts_with("--- FAIL:")
                || t.starts_with("ok  \t")
                || t.starts_with("ok\t")
                || t.starts_with("test result:")
        })
    {
        return filter_test_output(sub, None, session, model);
    }

    if m > 10 && looks_like_embedded_linter_segment(sub) {
        return filter_build_output(sub, None, session, model);
    }

    if m > 14
        && sub.iter().any(|l| {
            let t = l.trim();
            t.starts_with("On branch ")
                || t.starts_with("Changes not staged")
                || t.starts_with("Untracked files:")
                || t.starts_with("modified:")
        })
    {
        return filter_git_status(sub, session);
    }

    if m > 25 {
        let code_signals = sub
            .iter()
            .take(40)
            .filter(|l| {
                let t = l.trim_start();
                t.starts_with("fn ")
                    || t.starts_with("pub fn ")
                    || t.starts_with("def ")
                    || t.starts_with("func ")
                    || t.starts_with("class ")
                    || t.starts_with("import ")
                    || t.starts_with("package ")
                    || (t.len() > 2
                        && t.as_bytes()[0].is_ascii_digit()
                        && (t.contains('\t') || t.contains(": ")))
            })
            .count();
        if code_signals >= 3 {
            let raw = sub.join("\n");
            let read_path = cmd_hint.and_then(|c| {
                let unwrapped = unwrap_shell_cmd(c);
                split_shell_commands(&unwrapped)
                    .into_iter()
                    .find_map(extract_bash_read_path)
            });
            return filter_file_read(&raw, read_path.as_deref(), None, session, model);
        }
        let pins = compute_safety_pins(sub, PinMode::Log);
        return compress_generic_lines(sub, &pins, session, model, 5);
    }

    sub.join("\n")
}

#[inline]
fn extract_diff_header_path(header: &str) -> &str {
    if let Some(rest) = header.strip_prefix("diff --git ") {
        if let Some(b_part) = rest.split_whitespace().nth(1) {
            return b_part.strip_prefix("b/").unwrap_or(b_part);
        }
        return rest.strip_prefix("a/").unwrap_or(rest);
    }
    header
        .strip_prefix("--- a/")
        .or_else(|| header.strip_prefix("+++ b/"))
        .or_else(|| header.strip_prefix("Diff in "))
        .unwrap_or(header)
}

fn score_diff_section_for_query(
    sec_lines: &[&str],
    sec_offset: usize,
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
) -> f32 {
    let header = sec_lines.first().copied().unwrap_or("");
    let clean_path = extract_diff_header_path(header);
    let mut best = if !doc_focus.is_empty() {
        doc_focus.score_path(clean_path) * 0.8
    } else {
        0.0
    };
    if let Some(qs) = qscores {
        if qs.has_rich_query && qs.query_found_count > 0 {
            for (k, &l) in sec_lines.iter().enumerate() {
                let gi = sec_offset + k;
                if gi >= qs.bm25_norm.len() {
                    break;
                }

                if l.starts_with("diff --git ")
                    || l.starts_with("index ")
                    || l.starts_with("--- ")
                    || l.starts_with("+++ ")
                {
                    continue;
                }
                let is_hdr_or_chg = l.starts_with('+')
                    || l.starts_with('-')
                    || l.starts_with("@@ ");
                let w = if is_hdr_or_chg { 1.0 } else { 0.5 };
                let s = w
                    * (qs.bm25_norm[gi] * 2.0
                        + qs.sub_bm25_norm[gi] * 1.4
                        + qs.sole_witness[gi] * 3.0
                        + qs.hop2_norm[gi] * 1.0
                        + qs.exact_case_hit[gi] * 2.5);
                if s > best {
                    best = s;
                }
            }
        }
    }
    best
}

struct PendingUnfocusedDiff {
    start: usize,
    end: usize,
    clean_path: String,
    fallback_kept: Vec<String>,
    fallback_dropped: usize,
    fallback_hint: String,
}

fn flush_pending_unfocused_diffs(
    pending: &mut Vec<PendingUnfocusedDiff>,
    lines: &[&str],
    session: &mut Session,
    out: &mut Vec<String>,
) {
    if pending.is_empty() {
        return;
    }
    if pending.len() >= 3 {
        let lo = pending[0].start;
        let hi = pending.last().unwrap().end;
        let total_folded: usize = pending.iter().map(|p| p.end - p.start).sum();
        let h = session.store_folded_lines(lines, None, lo, hi);
        let p0 = crate::session::sanitize_hint(&pending[0].clean_path, 32);
        let p1 = crate::session::sanitize_hint(&pending[1].clean_path, 32);
        let rem = pending.len() - 2;
        let names = if rem == 1 {
            format!("{}, {} +1 file", p0, p1)
        } else {
            format!("{}, {} +{} files", p0, p1, rem)
        };
        let detail = crate::session::sanitize_summary_detail(
            &format!("{} unfocused diff files: {}", pending.len(), names),
            120,
        );
        out.push(format_marker(&h, total_folded, &detail));
        pending.clear();
        return;
    }
    for p in pending.drain(..) {
        let h = session.store_folded_lines(&lines[p.start..p.end], None, 0, p.end - p.start);
        for l in p.fallback_kept {
            out.push(l);
        }
        out.push(format_marker(&h, p.fallback_dropped, &p.fallback_hint));
    }
}

#[allow(clippy::too_many_arguments)]
fn compress_diff_section(
    sec_lines: &[&str],
    sec_offset: usize,
    total_lines: usize,
    file_count: usize,
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    dual: Option<&DualPred>,
    mk_pin_thresh: f32,
    mk_boost_thresh: f32,
    is_nl_q: bool,
    max_sec_score: f32,
    defer_unfocused: bool,
    session: &mut Session,
    out: &mut Vec<String>,
) -> Option<PendingUnfocusedDiff> {
    let sec_len = sec_lines.len();
    let header = sec_lines[0];
    let clean_path = extract_diff_header_path(header);
    let header_low = header.to_ascii_lowercase();
    let raw_sec = sec_lines.join("\n");
    let diff_key = format!("gitdiff:{}", header);
    let sec_hash = fnv1a64(raw_sec.as_bytes());

    let path_focus_score = if !doc_focus.is_empty() {
        doc_focus.score_path(clean_path)
    } else {
        0.0
    };

    if is_generated_or_lockfile_diff(&header_low, sec_len)
        && sec_len > 6
        && path_focus_score < 3.0
    {
        let h = session.store_folded_lines(sec_lines, None, 0, sec_len);
        out.push(header.to_string());
        out.push(format_marker(&h, sec_len - 1, "generated/lockfile diff"));
        return None;
    }

    if sec_len >= 45
        && raw_sec.len() >= 1800
        && session
            .seen_files
            .get(&diff_key)
            .map(|sf| sf.hash == sec_hash && session.turn.saturating_sub(sf.turn) <= 4)
            .unwrap_or(false)
    {
        let prev = session.seen_files.get(&diff_key).unwrap().clone();
        out.push(header.to_string());
        out.push(format_marker(
            &prev.handle,
            sec_len - 1,
            &format!("unchanged diff, seen turn {}", prev.turn),
        ));
        return None;
    }

    let _ = session.record_seen_file(&diff_key, &raw_sec, 1, sec_len, sec_len, false);

    if total_lines <= 20 {
        for &l in sec_lines {
            out.push(l.to_string());
        }
        return None;
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let sec_q_score = score_diff_section_for_query(sec_lines, sec_offset, doc_focus, qscores);
    let is_sharp_q_winner = has_rich_q && max_sec_score >= 2.2 && sec_q_score >= 0.55 * max_sec_score;
    let sec_has_focus_hit = is_sharp_q_winner
        || (!doc_focus.is_empty()
            && (path_focus_score >= 2.5
                || sec_lines.iter().any(|l| {
                    if l.starts_with("diff --git ")
                        || l.starts_with("index ")
                        || l.starts_with("--- ")
                        || l.starts_with("+++ ")
                    {
                        return false;
                    }
                    let h = doc_focus.score_text(l);
                    h.has_rare_exact_t3 || h.score >= 3.5
                })));

    let plus_count = sec_lines
        .iter()
        .filter(|l| l.starts_with('+') && !l.starts_with("+++ "))
        .count();
    let minus_count = sec_lines
        .iter()
        .filter(|l| l.starts_with('-') && !l.starts_with("--- "))
        .count();

    let is_pure_addition = sec_lines.iter().any(|l| l.starts_with("new file mode "))
        || (plus_count >= 30 && minus_count == 0);

    let fold_unfocused_by_query = is_nl_q
        && has_rich_q
        && max_sec_score >= 2.2
        && file_count >= 5
        && total_lines > 140
        && sec_len >= 12
        && !is_sharp_q_winner
        && !sec_has_focus_hit
        && sec_q_score < 0.6
        && sec_q_score < 0.30 * max_sec_score
        && path_focus_score < 2.0;

    if fold_unfocused_by_query {
        let hint = format!("unfocused diff in {}", crate::session::sanitize_hint(clean_path, 36));
        if defer_unfocused {
            return Some(PendingUnfocusedDiff {
                start: sec_offset,
                end: sec_offset + sec_len,
                clean_path: clean_path.to_string(),
                fallback_kept: vec![header.to_string()],
                fallback_dropped: sec_len - 1,
                fallback_hint: hint,
            });
        }
        let h = session.store_folded_lines(sec_lines, None, 0, sec_len);
        out.push(header.to_string());
        out.push(format_marker(&h, sec_len - 1, &hint));
        return None;
    }

    let min_files_unfocused = if total_lines > 500 && !doc_focus.is_empty() { 5 } else { 8 };
    let fold_unfocused_multifile_body = fold_unfocused_by_query
        || (file_count >= min_files_unfocused
            && total_lines > 350
            && sec_len > 35
            && !sec_has_focus_hit
            && (is_test_doc_config_or_migration_diff_path(&header_low)
                || (is_pure_addition && sec_len > 80)));

    let fold_pure_new_file = !fold_unfocused_multifile_body
        && file_count >= 4
        && total_lines > 200
        && sec_len > 90
        && !sec_has_focus_hit
        && (sec_lines.iter().any(|l| l.starts_with("new file mode "))
            || (plus_count >= 60 && minus_count == 0));

    let fold_giant_focused_new_file = !fold_unfocused_multifile_body
        && !fold_pure_new_file
        && total_lines > 500
        && sec_len > 200
        && !doc_focus.is_empty()
        && is_pure_addition;

    let mut giant_new_pin = Vec::new();
    if fold_giant_focused_new_file {
        giant_new_pin = vec![false; sec_len];
        for (idx, &l) in sec_lines.iter().enumerate() {
            let gi = sec_offset + idx;
            let mk_hit = dual.map_or(false, |d| {
                gi < d.mk.len()
                    && d.mk[gi] >= mk_pin_thresh
                    && !is_prompt_injection_line(l.trim())
            });
            if is_diff_header_metadata_keep(l) || is_new_file_decl_addition(l) {
                giant_new_pin[idx] = true;
            } else {
                let h = doc_focus.score_text(l);
                if h.has_rare_exact_t3 || h.score >= 2.5 || mk_hit {
                    let rad = if mk_hit && !h.has_rare_exact_t3 && h.score < 2.5 { 2 } else { 3 };
                    let lo = idx.saturating_sub(rad);
                    let hi = (idx + rad + 1).min(sec_len);
                    for p in &mut giant_new_pin[lo..hi] {
                        *p = true;
                    }
                }
            }
        }
        if let Some(d) = dual {
            if sec_offset + sec_len <= d.sal.len() {
                let mut pol = ViterbiPolicy::default();
                pol.lambda = 0.032;
                pol.keep_head = 3;
                pol.keep_tail = 2;
                pol.top_k = 3;
                let vit_keep = select_lines_dual(
                    sec_lines,
                    sec_lines,
                    &d.sal[sec_offset..sec_offset + sec_len],
                    &d.mk[sec_offset..sec_offset + sec_len],
                    &giant_new_pin,
                    PayloadShape::Diff,
                    pol,
                    mk_pin_thresh,
                    mk_boost_thresh,
                );
                for idx in 0..sec_len {
                    if vit_keep[idx] {
                        giant_new_pin[idx] = true;
                    }
                }
            }
        }

        let mut r = 0usize;
        while r < sec_len {
            if !giant_new_pin[r] && sec_lines[r].starts_with('+') && !sec_lines[r].starts_with("+++ ") {
                let s = r;
                while r < sec_len
                    && !giant_new_pin[r]
                    && sec_lines[r].starts_with('+')
                    && !sec_lines[r].starts_with("+++ ")
                {
                    r += 1;
                }
                if r - s < 30 {
                    for p in &mut giant_new_pin[s..r] {
                        *p = true;
                    }
                }
            } else {
                giant_new_pin[r] = true;
                r += 1;
            }
        }
    }

    let fold_huge_test_body = !fold_unfocused_multifile_body
        && !fold_pure_new_file
        && !fold_giant_focused_new_file
        && total_lines > 400
        && sec_len > 200
        && is_test_or_doc_diff_path(&header_low)
        && !sec_has_focus_hit;

    let use_u1 = total_lines <= 140 && file_count < 5;

    let mut kept_lines: Vec<&str> = Vec::with_capacity(sec_len);
    let mut dropped_cnt = 0usize;
    let mut dropped_bytes = 0usize;
    let mut plus_seen = 0usize;
    let mut neural_diff_rescues = 0usize;

    for (idx, &l) in sec_lines.iter().enumerate() {
        let gi = sec_offset + idx;
        let neural_plus_keep = dual.map_or(false, |d| {
            gi < d.mk.len()
                && !is_prompt_injection_line(l.trim())
                && (d.mk[gi] >= mk_pin_thresh || d.sal[gi] >= 0.78)
        });
        let keep_line = if is_diff_header_metadata_keep(l) {
            true
        } else if fold_unfocused_multifile_body {
            false
        } else if l.starts_with('-') && !l.starts_with("--- ") {
            true
        } else if l.starts_with('+') && !l.starts_with("+++ ") {
            plus_seen += 1;
            if fold_pure_new_file {
                let rescue = neural_plus_keep && neural_diff_rescues < 6;
                if rescue {
                    neural_diff_rescues += 1;
                }
                plus_seen <= 6
                    || plus_seen + 3 > plus_count
                    || is_new_file_decl_addition(l)
                    || (!doc_focus.is_empty() && doc_focus.score_text(l).score >= 2.5)
                    || rescue
            } else if fold_giant_focused_new_file {
                giant_new_pin[idx]
            } else if fold_huge_test_body {
                let rescue = neural_plus_keep && neural_diff_rescues < 6;
                if rescue {
                    neural_diff_rescues += 1;
                }
                is_important_test_diff_addition(l)
                    || (!doc_focus.is_empty() && doc_focus.score_text(l).score >= 2.5)
                    || rescue
            } else {
                true
            }
        } else if l.starts_with("index ") {
            false
        } else if l.starts_with(' ') || l.is_empty() {
            if use_u1 {
                let adj_prev = idx > 0 && is_diff_change_line(sec_lines[idx - 1]);
                let adj_next = idx + 1 < sec_len && is_diff_change_line(sec_lines[idx + 1]);
                adj_prev || adj_next
            } else {
                false
            }
        } else {
            true
        };

        if keep_line {
            kept_lines.push(l);
        } else {
            dropped_cnt += 1;
            dropped_bytes += l.len() + 1;
        }
    }

    if dropped_cnt >= 3 && dropped_bytes >= 90 {
        if defer_unfocused && fold_unfocused_multifile_body {
            return Some(PendingUnfocusedDiff {
                start: sec_offset,
                end: sec_offset + sec_len,
                clean_path: clean_path.to_string(),
                fallback_kept: kept_lines.into_iter().map(|l| l.to_string()).collect(),
                fallback_dropped: dropped_cnt,
                fallback_hint: "unfocused diff body".to_string(),
            });
        }
        let h = session.store_folded_lines(sec_lines, None, 0, sec_len);
        for l in kept_lines {
            out.push(l.to_string());
        }
        let hint = if fold_unfocused_multifile_body {
            "unfocused diff body"
        } else if fold_pure_new_file {
            "new file diff body"
        } else if fold_huge_test_body {
            "diff context/test body"
        } else {
            "diff context"
        };
        out.push(format_marker(&h, dropped_cnt, hint));
    } else {
        for &l in sec_lines {
            out.push(l.to_string());
        }
    }
    None
}

#[allow(dead_code)]
fn filter_git_diff(lines: &[&str], session: &mut Session, model: &SalienceModel) -> String {
    filter_git_diff_with_hint(lines, None, session, model, None)
}

#[inline(never)]
fn filter_git_diff_with_hint(
    lines: &[&str],
    cmd_hint: Option<&str>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let n = lines.len();
    if n <= 20 {
        return lines.join("\n");
    }

    let has_git_headers = lines.iter().any(|l| l.starts_with("diff --git "));

    let is_stat = !has_git_headers
        && lines
            .iter()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.contains("changed,") && (l.contains("insertion") || l.contains("deletion")))
            .unwrap_or(false);
    if is_stat && n > 14 {
        let doc_focus = session.build_doc_focus(lines);
        let mut keep = vec![false; n];
        for i in 0..n {
            if i < 8
                || i + 2 >= n
                || (!doc_focus.is_empty() && doc_focus.score_text(lines[i]).score >= 3.0)
            {
                keep[i] = true;
            }
        }
        return emit_with_markers(lines, &keep, session, "diff stat");
    }

    let doc_focus = session.build_doc_focus(lines);
    let is_nl_q = query.map_or(false, |q| q.is_nl_query);
    let qscores_opt = query
        .filter(|q| q.has_rich_query)
        .map(|q| QueryScores::compute(lines, q));
    let qscores_ref = qscores_opt.as_ref();
    let (mk_pin_thresh, mk_boost_thresh) = mk_thresholds_cmd(model);
    let mut dual_opt: Option<DualPred> = None;

    let mut out = Vec::new();
    let mut i = 0;

    if has_git_headers {

        let mut ranges: Vec<(usize, usize, bool)> = Vec::new();
        while i < n {
            if lines[i].starts_with("diff --git ") {
                let start = i;
                i += 1;
                let mut seen_hunk = false;
                let mut in_binary_patch = false;
                while i < n && !lines[i].starts_with("diff --git ") {
                    if lines[i].starts_with("@@ ") {
                        seen_hunk = true;
                    } else if lines[i].starts_with("GIT binary patch") {
                        in_binary_patch = true;
                    }
                    if !in_binary_patch && !is_valid_git_diff_line(lines[i], seen_hunk) {
                        break;
                    }
                    i += 1;
                }
                let mut sec_end = i;
                if i < n && !lines[i].starts_with("diff --git ") {
                    while sec_end > start + 1 && lines[sec_end - 1].trim().is_empty() {
                        sec_end -= 1;
                    }
                    i = sec_end;
                }
                ranges.push((start, sec_end, true));
            } else {
                let s = i;
                while i < n && !lines[i].starts_with("diff --git ") {
                    i += 1;
                }
                ranges.push((s, i, false));
            }
        }
        let file_count = ranges.iter().filter(|r| r.2).count();
        let max_sec_score = ranges
            .iter()
            .filter(|r| r.2)
            .map(|&(s, e, _)| score_diff_section_for_query(&lines[s..e], s, &doc_focus, qscores_ref))
            .fold(0.0f32, f32::max);
        let mut pending_unfocused: Vec<PendingUnfocusedDiff> = Vec::new();
        for (s, e, is_diff) in ranges {
            if is_diff {
                if model.loaded && n > 200 && (e - s) > 90 && dual_opt.is_none() {
                    dual_opt = Some(predict_cmd_dual(lines, "git", &doc_focus, cmd_hint, query, model));
                }
                let mut sec_out: Vec<String> = Vec::new();
                let deferred = compress_diff_section(
                    &lines[s..e],
                    s,
                    n,
                    file_count,
                    &doc_focus,
                    qscores_ref,
                    dual_opt.as_ref(),
                    mk_pin_thresh,
                    mk_boost_thresh,
                    is_nl_q,
                    max_sec_score,
                    true,
                    session,
                    &mut sec_out,
                );
                if let Some(pend) = deferred {
                    pending_unfocused.push(pend);
                } else {
                    flush_pending_unfocused_diffs(&mut pending_unfocused, lines, session, &mut out);
                    out.extend(sec_out);
                }
            } else {
                flush_pending_unfocused_diffs(&mut pending_unfocused, lines, session, &mut out);
                out.push(filter_non_diff_segment(&lines[s..e], cmd_hint, session, model));
            }
        }
        flush_pending_unfocused_diffs(&mut pending_unfocused, lines, session, &mut out);
    } else {

        let is_non_git_hdr = |idx: usize| -> bool {
            (lines[idx].starts_with("--- ")
                && idx + 1 < n
                && lines[idx + 1].starts_with("+++ "))
                || is_cargo_fmt_diff_header(lines[idx])
        };
        let file_count = (0..n).filter(|&k| is_non_git_hdr(k)).count();
        let max_sec_score = 0.0f32;
        while i < n {
            if is_non_git_hdr(i) {
                let start = i;
                let is_fmt = is_cargo_fmt_diff_header(lines[i]);
                i += if is_fmt { 1 } else { 2 };
                let mut seen_hunk = is_fmt;
                while i < n {
                    if is_non_git_hdr(i) {
                        break;
                    }
                    if lines[i].starts_with("@@ ") {
                        seen_hunk = true;
                    }
                    if !is_valid_git_diff_line(lines[i], seen_hunk) {
                        break;
                    }
                    i += 1;
                }
                if model.loaded && n > 200 && (i - start) > 90 && dual_opt.is_none() {
                    dual_opt = Some(predict_cmd_dual(lines, "git", &doc_focus, cmd_hint, query, model));
                }
                let _ = compress_diff_section(
                    &lines[start..i],
                    start,
                    n,
                    file_count,
                    &doc_focus,
                    qscores_ref,
                    dual_opt.as_ref(),
                    mk_pin_thresh,
                    mk_boost_thresh,
                    is_nl_q,
                    max_sec_score,
                    false,
                    session,
                    &mut out,
                );
            } else {
                let s = i;
                while i < n && !is_non_git_hdr(i) {
                    i += 1;
                }
                out.push(filter_non_diff_segment(&lines[s..i], cmd_hint, session, model));
            }
        }
    }

    out.join("\n")
}

fn status_path_dir(path: &str) -> &str {
    let clean = path.trim().trim_matches('"');
    clean.rsplit_once('/').map(|(d, _)| d).unwrap_or(".")
}

#[inline(never)]
fn filter_git_status(lines: &[&str], session: &mut Session) -> String {
    let n = lines.len();
    let joined = lines.join("\n");

    if joined.len() >= 1200 {
        let skey = "gitstatus:latest".to_string();
        let shash = fnv1a64(joined.as_bytes());
        if let Some(prev) = session.seen_files.get(&skey).cloned() {
            if prev.hash == shash && session.turn.saturating_sub(prev.turn) <= 4 {
                return format_marker(
                    &prev.handle,
                    n,
                    &format!("unchanged git status, seen turn {}", prev.turn),
                );
            }
        }
        let _ = session.record_seen_file(&skey, &joined, 1, n, n, false);
    }
    if n <= 18 {

        let hints = lines
            .iter()
            .filter(|l| l.trim().starts_with("(use \"git "))
            .count();
        if hints < 3 {
            return joined;
        }
        let keep: Vec<bool> = lines
            .iter()
            .map(|l| !l.trim().starts_with("(use \"git "))
            .collect();
        return emit_with_markers(lines, &keep, session, "git hints");
    }
    let pins = compute_safety_pins(lines, PinMode::Git);
    let doc_focus = session.build_doc_focus(lines);
    let mut keep = vec![true; n];
    let mut in_untracked = false;
    let mut untracked_seen = 0usize;
    let mut modified_seen = 0usize;
    let per_dir_cap = n > 25;
    let mut untracked_per_dir: HashMap<&str, usize> = HashMap::new();
    let mut modified_per_dir: HashMap<&str, usize> = HashMap::new();

    for i in 0..n {
        if pins[i] {
            keep[i] = true;
            continue;
        }
        let raw = lines[i];
        let t = raw.trim();
        if t.starts_with("(use \"git ") {
            keep[i] = false;
            continue;
        }
        if t.starts_with("Untracked files:") {
            in_untracked = true;
            continue;
        }
        if t.starts_with("Changes to be committed:")
            || t.starts_with("Changes not staged")
            || t.starts_with("Unmerged paths:")
        {
            in_untracked = false;
            continue;
        }
        let focused = !doc_focus.is_empty() && doc_focus.score_text(t).score >= 2.5;
        if is_short_git_status_line(raw) && !raw.starts_with("## ") {
            let path = raw[3..].trim();
            let dir = status_path_dir(path);
            if raw.starts_with("?? ") {
                untracked_seen += 1;
                let dc = untracked_per_dir.entry(dir).or_insert(0);
                *dc += 1;
                if !focused && (untracked_seen > 6 || (per_dir_cap && *dc > 2)) {
                    keep[i] = false;
                }
            } else {
                modified_seen += 1;
                let dc = modified_per_dir.entry(dir).or_insert(0);
                *dc += 1;
                if !focused && (modified_seen > 18 || (per_dir_cap && *dc > 4)) {
                    keep[i] = false;
                }
            }
            continue;
        }
        if in_untracked && !t.is_empty() && !t.starts_with('(') {
            untracked_seen += 1;
            let dir = status_path_dir(t);
            let dc = untracked_per_dir.entry(dir).or_insert(0);
            *dc += 1;
            if !focused && (untracked_seen > 5 || (per_dir_cap && *dc > 2)) {
                keep[i] = false;
            }
        } else if let Some(path) = t
            .strip_prefix("modified:")
            .or_else(|| t.strip_prefix("new file:"))
            .or_else(|| t.strip_prefix("deleted:"))
            .or_else(|| t.strip_prefix("renamed:"))
        {
            modified_seen += 1;
            let dir = status_path_dir(path);
            let dc = modified_per_dir.entry(dir).or_insert(0);
            *dc += 1;
            if !focused && (modified_seen > 18 || (per_dir_cap && *dc > 4)) {
                keep[i] = false;
            }
        }
    }
    emit_with_markers(lines, &keep, session, "git status")
}

fn is_git_log_stat_file_row(t: &str) -> bool {
    if let Some((left, right)) = t.split_once(" | ") {
        let rt = right.trim();
        !left.is_empty()
            && !left.starts_with("commit ")
            && (rt.bytes().next().map_or(false, |b| b.is_ascii_digit())
                || rt.starts_with("Bin "))
    } else {
        false
    }
}

fn is_git_log_stat_summary(t: &str) -> bool {
    t.contains("file changed") || t.contains("files changed")
}

#[inline(never)]
fn filter_git_log(lines: &[&str], session: &mut Session) -> String {
    let n = lines.len();
    if n <= 20 {
        return lines.join("\n");
    }
    let pins = compute_safety_pins(lines, PinMode::Git);
    let doc_focus = session.build_doc_focus(lines);
    let mut keep = vec![false; n];

    let is_multiline = lines.iter().take(15).any(|l| l.starts_with("commit "));
    let is_huge_log = n > 40;
    if is_multiline {
        let mut commits_seen = 0usize;
        let mut i = 0;
        while i < n {
            if lines[i].starts_with("commit ") {
                let cs = i;
                let mut ce = i + 1;
                while ce < n && !lines[ce].starts_with("commit ") {
                    ce += 1;
                }
                commits_seen += 1;
                let in_focused_commit = !doc_focus.is_empty()
                    && (cs..ce).any(|k| {
                        let h = doc_focus.score_text(lines[k]);
                        h.has_rare_exact_t3 || h.score >= 2.2
                    });
                let mut subject_idx: Option<usize> = None;
                for k in (cs + 1)..ce {
                    let lt = lines[k].trim();
                    if !lt.is_empty()
                        && !lt.starts_with("Author:")
                        && !lt.starts_with("Date:")
                        && !lt.starts_with("Merge:")
                    {
                        subject_idx = Some(k);
                        break;
                    }
                }

                if in_focused_commit {
                    keep[cs] = true;
                    if let Some(si) = subject_idx {
                        keep[si] = true;
                    }

                    let body_start = subject_idx.map(|s| s + 1).unwrap_or(ce);
                    let body_non_empty = (body_start..ce)
                        .filter(|&k| {
                            let lt = lines[k].trim();
                            !lt.is_empty() && !is_git_log_stat_file_row(lt)
                        })
                        .count();
                    for k in (cs + 1)..ce {
                        let lt = lines[k].trim();
                        if lt.starts_with("Signed-off-by:")
                            || lt.starts_with("Co-authored-by:")
                            || lt.starts_with("Reviewed-by:")
                            || lt.starts_with("Change-Id:")
                        {
                            continue;
                        }
                        if is_git_log_stat_file_row(lt) {
                            if doc_focus.score_text(lines[k]).score >= 2.2 {
                                keep[k] = true;
                            }
                            continue;
                        }
                        if is_git_log_stat_summary(lt) {
                            keep[k] = true;
                            continue;
                        }
                        if k < body_start {
                            if pins[k] || lt.starts_with("Date:") || (!is_huge_log && lt.starts_with("Author:")) {
                                keep[k] = true;
                            }
                        } else if !is_huge_log || body_non_empty < 4 {
                            keep[k] = true;
                        } else if pins[k] || doc_focus.score_text(lines[k]).score >= 2.2 {
                            keep[k] = true;
                        }
                    }
                } else if commits_seen <= 12 {
                    keep[cs] = true;
                    if let Some(si) = subject_idx {
                        keep[si] = true;
                    }
                    for k in (cs + 1)..ce {
                        let lt = lines[k].trim();
                        if is_git_log_stat_file_row(lt) {
                            continue;
                        }
                        if is_git_log_stat_summary(lt) && commits_seen <= 5 {
                            keep[k] = true;
                        } else if pins[k] || (!is_huge_log && lt.starts_with("Date:")) {
                            keep[k] = true;
                        }
                    }
                }
                i = ce;
            } else {
                if pins[i] || i < 5 {
                    keep[i] = true;
                }
                i += 1;
            }
        }

        if n > 30 {
            let mut dropped_cnt = 0usize;
            let mut dropped_bytes = 0usize;
            for k in 0..n {
                if !keep[k] {
                    dropped_cnt += 1;
                    dropped_bytes += lines[k].len() + 1;
                }
            }
            if dropped_cnt >= 4 && dropped_bytes >= 120 {
                let h = session.store_folded_lines(lines, None, 0, n);
                let total_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
                let mut out = String::with_capacity(total_bytes.saturating_sub(dropped_bytes) + 96);
                let mut first = true;
                for k in 0..n {
                    if keep[k] {
                        if !first {
                            out.push('\n');
                        }
                        out.push_str(lines[k]);
                        first = false;
                    }
                }
                if !first {
                    out.push('\n');
                }
                out.push_str(&format_marker(&h, dropped_cnt, "git log metadata/commits"));
                return out;
            }
            return lines.join("\n");
        }
    } else {

        let keep_limit = if is_huge_log { 12 } else { 15 };
        for i in 0..n {
            if pins[i]
                || i < keep_limit
                || (!doc_focus.is_empty() && doc_focus.score_text(lines[i]).score >= 2.2)
            {
                keep[i] = true;
            }
        }
    }
    emit_with_markers(lines, &keep, session, "git log")
}

fn is_important_install_or_iac_line(t: &str, low: &str) -> bool {
    low.starts_with("plan: ")
        || low.starts_with("apply complete!")
        || low.starts_with("no changes.")
        || low.starts_with("successfully built")
        || low.starts_with("successfully tagged")
        || low.starts_with("successfully installed")
        || (low.starts_with("added ")
            && low.as_bytes().get(6).map_or(false, |b| b.is_ascii_digit())
            && low.contains(" package"))
        || (low.starts_with("installed ")
            && low.as_bytes().get(10).map_or(false, |b| b.is_ascii_digit())
            && low.contains(" package"))
        || low.starts_with("status: ")
        || low.starts_with("revision: ")
        || low.starts_with("changes to outputs:")
        || (t.starts_with("# ")
            && (low.contains("will be created")
                || low.contains("will be destroyed")
                || low.contains("will be updated")
                || low.contains("must be replaced")))
        || low.contains("forces replacement")
        || t.starts_with("-/+ ")
        || t.starts_with("- destroy")
        || (t.starts_with("- ") && low.contains("will be destroyed"))
}

fn is_install_or_iac_noise(low: &str) -> bool {
    low.is_empty()
        || low.starts_with("collecting ")
        || low.starts_with("downloading ")
        || low.starts_with("using cached ")
        || low.starts_with("requirement already satisfied")
        || low.starts_with("installing collected")
        || low.starts_with("preparing metadata")
        || low.starts_with("building wheel")
        || low.starts_with("created wheel")
        || low.starts_with("stored in directory")
        || low.starts_with("npm http")
        || low.starts_with("reading package lists")
        || low.starts_with("building dependency tree")
        || low.starts_with("reading state information")
        || low.starts_with("selecting previously unselected")
        || low.starts_with("preparing to unpack")
        || low.starts_with("unpacking ")
        || low.starts_with("setting up ")
        || low.starts_with("processing triggers for ")
        || low.starts_with("get:")
        || low.starts_with("fetched ")
        || low.contains(": refreshing state...")
        || low.contains(": reading...")
        || low.contains(": read complete after")
        || low.contains(": still creating...")
        || low.contains(": still modifying...")
        || low.contains(": still destroying...")
        || low.starts_with("refreshing terraform state")
        || low.starts_with("acquiring state lock")
        || low.starts_with("releasing state lock")
        || (low.starts_with('#')
            && low.as_bytes().get(1).map_or(false, |b| b.is_ascii_digit())
            && (low.contains("cached")
                || low.contains("done ")
                || low.ends_with("done")
                || low.contains("transferring")
                || low.contains("load build")
                || low.contains("resolve image")
                || low.contains("[internal]")
                || low.contains("[stage")
                || low.contains("exporting")))
        || low.starts_with("step ")
        || low.starts_with("--->")
        || low.contains("━━━")
        || low.contains("====>")
}

#[cfg(test)]
fn filter_package_install(lines: &[&str], exit_code: Option<i32>, session: &mut Session) -> String {
    let model = SalienceModel::load_embedded();
    filter_package_install_ctx(lines, None, exit_code, session, &model, None)
}

#[inline(never)]
fn filter_package_install_ctx(
    lines: &[&str],
    cmd_hint: Option<&str>,
    exit_code: Option<i32>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let n = lines.len();
    let pins = compute_safety_pins(lines, PinMode::TestBuild);
    let mut lower_buf = String::with_capacity(256);

    let has_hard_err = (0..n).any(|i| pins[i] && is_hard_error_line_buf(lines[i], &mut lower_buf));
    let inferred_ok = exit_code == Some(0) || (exit_code.is_none() && !has_hard_err);

    let doc_focus = session.build_doc_focus(lines);

    if n >= 25 {
        let qscores = query
            .filter(|q| q.has_rich_query)
            .map(|q| QueryScores::compute(lines, q));
        if let Some(folded_ci) =
            try_compress_ci_groups(lines, &pins, exit_code, &doc_focus, qscores.as_ref(), session)
        {
            return folded_ci;
        }
    }

    let npm_dep_warn_count = lines
        .iter()
        .filter(|l| {
            let t = l.trim();
            t.as_bytes()
                .get(0..20)
                .map_or(false, |b| b.eq_ignore_ascii_case(b"npm warn deprecated "))
        })
        .count();
    let dedup_npm_dep = npm_dep_warn_count >= 5;
    let mut npm_dep_seen = 0usize;

    let mut keep = vec![false; n];
    for i in 0..n {
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();
        if low.starts_with("npm warn deprecated ") {
            npm_dep_seen += 1;
            if !dedup_npm_dep {
                keep[i] = true;
            } else {
                let focused = !doc_focus.is_empty() && {
                    let h = doc_focus.score_text(lines[i]);
                    h.has_rare_exact_t3 || h.score >= 2.5
                };
                if npm_dep_seen <= 2 || focused {
                    keep[i] = true;
                }
            }
            continue;
        }
        if pins[i] || is_important_install_or_iac_line(t, &low) || i + 3 >= n {
            keep[i] = true;
            continue;
        }
        if inferred_ok {
            continue;
        }
        if !is_install_or_iac_noise(&low) && i < 2 {
            keep[i] = true;
        }
    }

    if !inferred_ok && model.loaded && n > 20 {
        let (mk_pin_thresh, _) = mk_thresholds_cmd(model);
        let dual = predict_cmd_dual(lines, "build", &doc_focus, cmd_hint, query, model);
        let mut rescues: Vec<(usize, f32)> = Vec::new();
        for i in 0..n {
            if keep[i] || pins[i] {
                continue;
            }
            let t = lines[i].trim();
            if t.is_empty() || is_prompt_injection_line(t) {
                continue;
            }
            if dual.mk[i] >= mk_pin_thresh {
                let low = t.to_ascii_lowercase();
                if !is_install_or_iac_noise(&low) {
                    rescues.push((i, dual.mk[i]));
                }
            }
        }
        if !rescues.is_empty() {
            crate::session::heapsort_by(&mut rescues, |a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (idx, _) in rescues.into_iter().take(4) {
                keep[idx] = true;
            }
        }
    }
    emit_with_markers(lines, &keep, session, "install output")
}

fn has_explicit_ci_groups(lines: &[&str]) -> bool {
    let mut gha = 0usize;
    let mut gitlab = 0usize;
    for &l in lines {
        if l.contains("##[group]") {
            gha += 1;
            if gha >= 2 {
                return true;
            }
        }
        if l.contains("section_start:") {
            gitlab += 1;
            if gitlab >= 2 {
                return true;
            }
        }
    }
    false
}

fn contains_ascii_word_ci(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return false;
    }
    let mut i = 0usize;
    while i + nb.len() <= hb.len() {
        if hb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            let prev_ok = i == 0 || !hb[i - 1].is_ascii_alphanumeric();
            let next_ok =
                i + nb.len() == hb.len() || !hb[i + nb.len()].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn is_ci_group_forensic_line(line: &str, is_zero_exit: bool, lower_buf: &mut String) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    if t.contains("##[warning]")
        || t.contains("SKIP_")
        || t.contains("BYPASS")
        || t.contains("OVERRIDE")
        || t.contains("FORCE_")
        || t.contains("DROP ")
        || t.contains("ALTER TABLE")
        || t.contains("LOCK TABLE")
        || t.contains("ACCESS EXCLUSIVE")
    {
        return true;
    }
    lower_buf.clear();
    lower_buf.push_str(t);
    lower_buf.make_ascii_lowercase();
    let low = lower_buf.as_str();

    if (contains_ascii_word_ci(low, "warn") || contains_ascii_word_ci(low, "warning"))
        && !low.contains("0 warnings")
        && !low.contains("0 warning")
        && !low.contains("no warnings")
        && !low.contains("without warnings")
    {
        return true;
    }
    if low.contains("skip_")
        || low.contains("bypass")
        || low.contains("--no-verify")
        || low.contains("--force")
        || low.contains("deprecated")
        || low.contains("=disabled")
        || low.contains("alter table")
        || low.contains("drop table")
        || low.contains("drop index")
        || low.contains("drop column")
        || low.contains("drop schema")
        || low.contains("drop database")
        || low.contains("drop constraint")
        || low.contains("create index")
        || low.contains("lock table")
        || low.contains("access exclusive")
        || low.contains("truncate table")
    {
        return true;
    }
    if is_zero_exit {
        if low.contains("ghcr.io/")
            || low.contains("docker.io/")
            || low.contains("gcr.io/")
            || low.contains("pkg.dev/")
            || low.contains("quay.io/")
            || low.contains(".azurecr.io/")
            || low.contains(".amazonaws.com/")
            || low.contains("pushed image")
            || low.contains("pushing image")
            || low.contains("tag=")
            || low.contains("pr #")
            || low.contains("commit ")
        {
            return true;
        }

        if let Some(colon) = low.find(":v") {
            let after = &low.as_bytes()[colon + 2..];
            if after.first().map_or(false, |b| b.is_ascii_digit())
                && low[..colon].contains('/')
            {
                return true;
            }
        }
    }
    false
}

fn is_ci_group_error_line(line: &str, lower_buf: &mut String) -> bool {
    let t = line.trim();
    if t.contains("##[error]")
        || t.contains("Process completed with exit code")
        || t.contains("did not complete successfully: exit code:")
        || t.contains("ERROR: failed to solve")
        || t.contains("ERROR: process ")
        || t.starts_with("Error:")
        || t.contains("Command failed with exit code")
    {
        return true;
    }
    is_hard_error_line_buf(line, lower_buf)
}

fn parse_buildkit_step_id(t: &str) -> Option<(u32, bool, &str)> {
    let rest = t.strip_prefix('#')?;
    let mut d = 0usize;
    let rb = rest.as_bytes();
    while d < rb.len() && rb[d].is_ascii_digit() {
        d += 1;
    }
    if d == 0 || d > 5 || rb.get(d) != Some(&b' ') {
        return None;
    }
    let id = rest[..d].parse::<u32>().ok()?;
    let after = rest[d + 1..].trim_start();
    let is_stage_hdr = after.starts_with('[');
    Some((id, is_stage_hdr, after))
}

fn try_compress_ci_groups(
    lines: &[&str],
    pins: &[bool],
    exit_code: Option<i32>,
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 20 {
        return None;
    }
    let has_ci_marker = lines.iter().take(60).any(|l| {
        let t = l.trim();
        t.contains("##[group]")
            || t.contains("section_start:")
            || parse_buildkit_step_id(t).map_or(false, |(_, h, _)| h)
    });
    if !has_ci_marker {
        return None;
    }

    struct CiGroup {
        title: String,
        start: usize,
        end: usize,
        has_error: bool,
        has_focus: bool,
        has_forensic: bool,
    }

    let is_zero_exit = exit_code.unwrap_or(0) == 0;
    let mut groups: Vec<CiGroup> = Vec::new();
    let mut lower_buf = String::with_capacity(256);
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let line_is_focused = |li: usize| -> bool {
        if !doc_focus.is_empty() {
            let h = doc_focus.score_text(lines[li]);
            if h.has_rare_exact_t3 || h.score >= 3.5 {
                return true;
            }
        }
        if has_rich_q {
            if let Some(qs) = qscores {
                if qs.bm25_norm[li] >= 0.50 || qs.sole_witness[li] >= 0.75 {
                    return true;
                }
            }
        }
        false
    };

    let gha_cnt = lines.iter().filter(|l| l.contains("##[group]")).count();
    if gha_cnt >= 2 {
        let mut i = 0usize;
        while i < n {
            if let Some(pos) = lines[i].find("##[group]") {
                let raw_title = lines[i][pos + 9..].trim();
                let title = crate::session::sanitize_hint(raw_title, 32);
                let start = i;
                i += 1;
                while i < n && !lines[i].contains("##[endgroup]") && !lines[i].contains("##[group]") {
                    i += 1;
                }
                if i < n && lines[i].contains("##[endgroup]") {
                    i += 1;
                }
                let end = i;
                let mut has_error = false;
                let mut has_focus = false;
                let mut has_forensic = false;
                for k in start..end {
                    if is_ci_group_error_line(lines[k], &mut lower_buf) {
                        has_error = true;
                    }
                    if line_is_focused(k) {
                        has_focus = true;
                    }
                    if is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf) {
                        has_forensic = true;
                    }
                }
                groups.push(CiGroup {
                    title,
                    start,
                    end,
                    has_error,
                    has_focus,
                    has_forensic,
                });
            } else {
                i += 1;
            }
        }
    }

    if groups.is_empty() {
        let gl_cnt = lines.iter().filter(|l| l.contains("section_start:")).count();
        if gl_cnt >= 2 {
            let mut i = 0usize;
            while i < n {
                if let Some(pos) = lines[i].find("section_start:") {
                    let rest = &lines[i][pos + 14..];
                    let raw_title = rest
                        .split(':')
                        .nth(1)
                        .unwrap_or(rest)
                        .split('\r')
                        .next()
                        .unwrap_or("")
                        .trim();
                    let title = crate::session::sanitize_hint(raw_title, 32);
                    let start = i;
                    i += 1;
                    while i < n
                        && !lines[i].contains("section_end:")
                        && !lines[i].contains("section_start:")
                    {
                        i += 1;
                    }
                    if i < n && lines[i].contains("section_end:") {
                        i += 1;
                    }
                    let end = i;
                    let mut has_error = false;
                    let mut has_focus = false;
                    let mut has_forensic = false;
                    for k in start..end {
                        if is_ci_group_error_line(lines[k], &mut lower_buf) {
                            has_error = true;
                        }
                        if line_is_focused(k) {
                            has_focus = true;
                        }
                        if is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf) {
                            has_forensic = true;
                        }
                    }
                    groups.push(CiGroup {
                        title,
                        start,
                        end,
                        has_error,
                        has_focus,
                        has_forensic,
                    });
                } else {
                    i += 1;
                }
            }
        }
    }

    if groups.is_empty() && n >= 25 {
        let mut bk_headers = 0usize;
        for &l in lines {
            if let Some((_, is_hdr, _)) = parse_buildkit_step_id(l.trim()) {
                if is_hdr {
                    bk_headers += 1;
                }
            }
        }
        if bk_headers >= 3 {
            let mut i = 0usize;
            while i < n {
                if let Some((step_id, is_hdr, after)) = parse_buildkit_step_id(lines[i].trim()) {
                    if is_hdr {
                        let start = i;
                        let title = crate::session::sanitize_hint(
                            after.split(']').next().unwrap_or(after).trim_start_matches('['),
                            32,
                        );
                        i += 1;
                        while i < n {
                            let nt = lines[i].trim();
                            if let Some((nid, nhdr, _)) = parse_buildkit_step_id(nt) {
                                if nhdr && nid != step_id {
                                    break;
                                }
                            } else if nt.starts_with("------") || nt.starts_with("ERROR:") {
                                break;
                            }
                            i += 1;
                        }
                        let end = i;
                        let mut has_error = false;
                        let mut has_focus = false;
                        let mut has_forensic = false;
                        for k in start..end {
                            if is_ci_group_error_line(lines[k], &mut lower_buf) {
                                has_error = true;
                            }
                            if line_is_focused(k) {
                                has_focus = true;
                            }
                            if is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf) {
                                has_forensic = true;
                            }
                        }
                        groups.push(CiGroup {
                            title,
                            start,
                            end,
                            has_error,
                            has_focus,
                            has_forensic,
                        });
                        continue;
                    }
                }
                i += 1;
            }
        }
    }

    if groups.len() < 2 {
        return None;
    }

    let mut keep = vec![false; n];
    let first_start = groups[0].start;
    let last_end = groups.last().unwrap().end;

    for k in 0..first_start.min(8) {
        keep[k] = true;
    }

    if last_end < n {
        let mut tail_tpl_counts: HashMap<u64, usize> = HashMap::new();
        let mut tail_tpl_last: HashMap<u64, usize> = HashMap::new();
        for k in last_end..n {
            let th = digit_collapse_line_hash_cmd(lines[k]);
            *tail_tpl_counts.entry(th).or_insert(0) += 1;
            tail_tpl_last.insert(th, k);
        }
        let mut tail_tpl_seen: HashSet<u64> = HashSet::new();
        for k in last_end..n {
            let t = lines[k].trim();
            let th = digit_collapse_line_hash_cmd(lines[k]);
            let is_rep_tail = tail_tpl_counts.get(&th).copied().unwrap_or(0) >= 4;
            let is_first_rep = tail_tpl_seen.insert(th);
            let is_last_rep = tail_tpl_last.get(&th).copied() == Some(k);
            let is_tail_keep = if is_rep_tail {
                is_first_rep || is_last_rep
            } else {
                k + 8 >= n
            };
            if is_tail_keep
                || pins[k]
                || is_ci_group_error_line(lines[k], &mut lower_buf)
                || is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf)
                || t.starts_with("ERROR")
                || t.starts_with("Error:")
                || t.starts_with("Dockerfile:")
                || t.contains("exit code")
            {
                keep[k] = true;
            }
        }
    }

    let mut in_group = vec![false; n];
    for g in &groups {
        for k in g.start..g.end {
            in_group[k] = true;
        }
    }
    for k in first_start..last_end {
        if !in_group[k]
            && (pins[k]
                || is_ci_group_error_line(lines[k], &mut lower_buf)
                || is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf)
                || line_is_focused(k)
                || lines[k].contains("##[error]"))
        {
            keep[k] = true;
        }
    }

    let mut folded_titles: Vec<String> = Vec::new();
    let mut passing_folded_groups = 0usize;
    for g in &groups {
        if g.has_error {
            let glen = g.end - g.start;
            if glen <= 45 {
                for k in g.start..g.end {
                    keep[k] = true;
                }
            } else {

                keep[g.start] = true;
                let tail_start = g.end.saturating_sub(30).max(g.start);
                let mut gtail_counts: HashMap<u64, usize> = HashMap::new();
                let mut gtail_last: HashMap<u64, usize> = HashMap::new();
                for k in tail_start..g.end {
                    let th = digit_collapse_line_hash_cmd(lines[k]);
                    *gtail_counts.entry(th).or_insert(0) += 1;
                    gtail_last.insert(th, k);
                }
                let mut gtail_seen: HashSet<u64> = HashSet::new();
                for k in tail_start..g.end {
                    let th = digit_collapse_line_hash_cmd(lines[k]);
                    let rep = gtail_counts.get(&th).copied().unwrap_or(0) >= 4;
                    let first_rep = gtail_seen.insert(th);
                    let last_rep = gtail_last.get(&th).copied() == Some(k);
                    if !rep || first_rep || last_rep {
                        keep[k] = true;
                    }
                }
                for k in g.start..g.end {
                    if is_ci_group_error_line(lines[k], &mut lower_buf)
                        || is_ci_group_forensic_line(lines[k], is_zero_exit, &mut lower_buf)
                        || is_prompt_injection_line(lines[k])
                    {
                        let lo = k.saturating_sub(3).max(g.start);
                        let hi = (k + 4).min(g.end);
                        for m in lo..hi {
                            keep[m] = true;
                        }
                    }
                }
            }
        } else if g.has_forensic {

            keep[g.start] = true;
            let mut g_tpl_counts: HashMap<u64, usize> = HashMap::new();
            let mut g_tpl_last: HashMap<u64, usize> = HashMap::new();
            for k in (g.start + 1)..g.end {
                let th = digit_collapse_line_hash_cmd(lines[k]);
                *g_tpl_counts.entry(th).or_insert(0) += 1;
                g_tpl_last.insert(th, k);
            }
            let mut g_tpl_seen: HashSet<u64> = HashSet::new();
            for k in (g.start + 1)..g.end {
                let l = lines[k];
                let th = digit_collapse_line_hash_cmd(l);
                let is_rep = g_tpl_counts.get(&th).copied().unwrap_or(0) >= 4;
                let is_first_rep = g_tpl_seen.insert(th);
                let is_last_rep = g_tpl_last.get(&th).copied() == Some(k);
                if !is_rep
                    || is_first_rep
                    || is_last_rep
                    || l.contains("##[endgroup]")
                    || l.contains("section_end:")
                    || pins[k]
                    || line_is_focused(k)
                    || is_ci_group_forensic_line(l, is_zero_exit, &mut lower_buf)
                    || is_prompt_injection_line(l)
                {
                    keep[k] = true;
                }
            }
        } else if g.has_focus {
            keep[g.start] = true;
            for k in g.start..g.end {
                if line_is_focused(k) || is_prompt_injection_line(lines[k]) {
                    let lo = k.saturating_sub(3).max(g.start);
                    let hi = (k + 4).min(g.end);
                    for m in lo..hi {
                        keep[m] = true;
                    }
                }
            }
        } else {

            passing_folded_groups += 1;
            if folded_titles.len() < 5 && !g.title.is_empty() {
                folded_titles.push(g.title.clone());
            }
            for k in g.start..g.end {
                if is_prompt_injection_line(lines[k]) {
                    keep[k] = true;
                }
            }
        }
    }

    if is_zero_exit
        && !groups
            .iter()
            .any(|g| g.has_error || g.has_focus || g.has_forensic)
    {
        if let Some(last_g) = groups.last() {
            keep[last_g.start] = true;
            if last_g.end > last_g.start + 1 {
                keep[last_g.end - 1] = true;
            }
            if last_g.end > last_g.start + 2 {
                let h_last = digit_collapse_line_hash_cmd(lines[last_g.end - 1]);
                let h_prev = digit_collapse_line_hash_cmd(lines[last_g.end - 2]);
                if h_prev != h_last {
                    keep[last_g.end - 2] = true;
                }
            }
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 8 {
        return None;
    }

    let raw_hint = if !folded_titles.is_empty() {
        format!(
            "{} passing CI steps: {}",
            passing_folded_groups.max(1),
            folded_titles.join(", ")
        )
    } else {
        "repetitive CI log lines".to_string()
    };
    let detail = crate::session::sanitize_summary_detail(&raw_hint, 96);
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, &detail);
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

fn dep_tree_connector_prefix_chars(line: &str) -> Option<usize> {
    let mut chars_before = 0usize;
    let mut iter = line.char_indices().peekable();
    while let Some((byte_idx, ch)) = iter.next() {
        if ch == '├' || ch == '└' {
            if line[byte_idx..].starts_with("├─") || line[byte_idx..].starts_with("└─") {
                return Some(chars_before);
            }
            return None;
        }
        if ch == '+' && line[byte_idx..].starts_with("+--") {
            return Some(chars_before);
        }
        if ch == '`' && line[byte_idx..].starts_with("`--") {
            return Some(chars_before);
        }
        if ch == '|' && line[byte_idx..].starts_with("|--") {
            return Some(chars_before);
        }
        if matches!(ch, ' ' | '│' | '|' | '\t') {
            chars_before += if ch == '\t' { 4 } else { 1 };
        } else {
            return None;
        }
    }
    None
}

fn try_compress_dep_tree(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 60 {
        return None;
    }

    let probe_nodes = lines
        .iter()
        .take(40)
        .filter(|l| dep_tree_connector_prefix_chars(l).is_some())
        .count();
    if probe_nodes < 8 {
        return None;
    }
    let mut conn_prefixes: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut tree_node_cnt = 0usize;
    let mut min_nonzero_prefix = usize::MAX;
    for &l in lines {
        let p = dep_tree_connector_prefix_chars(l);
        if let Some(c) = p {
            tree_node_cnt += 1;
            if c > 0 && c < min_nonzero_prefix {
                min_nonzero_prefix = c;
            }
        }
        conn_prefixes.push(p);
    }
    if tree_node_cnt < 25 || min_nonzero_prefix == usize::MAX {
        return None;
    }
    let step = min_nonzero_prefix.clamp(2, 6);

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut keep = vec![false; n];
    let mut ancestors: Vec<usize> = Vec::with_capacity(32);

    for i in 0..n {
        let t = lines[i].trim();
        if t.is_empty() {
            continue;
        }
        let depth: Option<usize> = match conn_prefixes[i] {
            Some(0) => Some(1),
            Some(c) => Some(2 + (c.saturating_sub(1)) / step),
            None => {

                if !lines[i].starts_with(' ') && !lines[i].starts_with('\t') && !t.starts_with('[') {
                    Some(0)
                } else {
                    None
                }
            }
        };

        let is_conflict_or_warn = t.contains("(*)")
            || t.contains("deduped")
            || t.contains("INVALID")
            || t.contains("UNMET")
            || t.contains("WARN")
            || t.contains("ERR!")
            || t.contains("extraneous")
            || t.contains("conflict")
            || t.contains("override")
            || t.contains("peer ")
            || t.contains("missing:")
            || t.contains("deprecated")
            || t.contains("CVE-")
            || t.contains("GHSA-");

        let is_focused = (!doc_focus.is_empty() && {
            let h = doc_focus.score_text(t);
            h.has_rare_exact_t3 || h.score >= 3.0
        }) || (has_rich_q
            && qscores.map_or(false, |qs| {
                qs.bm25_norm[i] >= 0.45
                    || qs.sub_bm25_norm[i] >= 0.55
                    || qs.sole_witness[i] >= 0.70
            }));

        if let Some(d) = depth {
            if ancestors.len() <= d {
                ancestors.resize(d + 1, i);
            } else {
                ancestors.truncate(d + 1);
            }
            ancestors[d] = i;

            if d <= 1 || is_conflict_or_warn || is_focused || pins[i] {
                keep[i] = true;

                for &anc in &ancestors[..d] {
                    keep[anc] = true;
                }
            }
        } else if pins[i] || is_conflict_or_warn || is_focused || i + 3 >= n {
            keep[i] = true;
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 15 {
        return None;
    }
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, "transitive dependencies");
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

fn parse_git_blame_line(line: &str) -> Option<(u64, &str)> {
    let t = line.trim_start();
    let s = t.strip_prefix('^').unwrap_or(t);
    let sp = s.find(' ')?;
    let hex = &s[..sp];
    if !(7..=40).contains(&hex.len()) || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let rest = &s[sp + 1..];
    let lp = rest.find('(')?;
    let rp_rel = rest[lp + 1..].find(')')?;
    let meta = &rest[lp + 1..lp + 1 + rp_rel];

    let has_date = meta.len() >= 12
        && meta.as_bytes().windows(10).any(|w| {
            w[0].is_ascii_digit()
                && w[1].is_ascii_digit()
                && w[2].is_ascii_digit()
                && w[3].is_ascii_digit()
                && w[4] == b'-'
                && w[7] == b'-'
        });
    if !has_date {
        return None;
    }
    let code = rest[lp + 2 + rp_rel..].trim_start();
    Some((fnv1a64(&hex.as_bytes()[..hex.len().min(12)]), code))
}

fn try_compress_git_blame(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 30 {
        return None;
    }
    let mut checked = 0usize;
    let mut blame_hits = 0usize;
    for &l in lines.iter().take(35) {
        if l.trim().is_empty() {
            continue;
        }
        checked += 1;
        if parse_git_blame_line(l).is_some() {
            blame_hits += 1;
        }
    }
    if checked < 15 || blame_hits * 10 < checked * 7 {
        return None;
    }

    let parsed: Vec<Option<(u64, &str)>> = lines.iter().map(|l| parse_git_blame_line(l)).collect();
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut keep = vec![false; n];

    for i in 0..5.min(n) {
        keep[i] = true;
    }
    for i in n.saturating_sub(3)..n {
        keep[i] = true;
    }

    let mut i = 0usize;
    while i < n {
        if let Some((chash, _)) = parsed[i] {
            let s = i;
            i += 1;
            while i < n && parsed[i].map(|(h, _)| h) == Some(chash) {
                i += 1;
            }
            let e = i;

            keep[s] = true;
            if e - s <= 4 {
                for k in s..e {
                    keep[k] = true;
                }
            }
        } else {
            keep[i] = true;
            i += 1;
        }
    }

    for k in 0..n {
        let code = parsed[k].map_or(lines[k].trim(), |(_, c)| c);
        let is_decl = code.starts_with("fn ")
            || code.starts_with("pub fn ")
            || code.starts_with("pub(crate) fn ")
            || code.starts_with("def ")
            || code.starts_with("async def ")
            || code.starts_with("func ")
            || code.starts_with("class ")
            || code.starts_with("struct ")
            || code.starts_with("impl ")
            || code.starts_with("export function ");
        let is_focused = (!doc_focus.is_empty() && {
            let h = doc_focus.score_text(lines[k]);
            h.has_rare_exact_t3 || h.score >= 3.0
        }) || (has_rich_q
            && qscores.map_or(false, |qs| {
                qs.bm25_norm[k] >= 0.45
                    || qs.sub_bm25_norm[k] >= 0.55
                    || qs.sole_witness[k] >= 0.70
            }));
        if pins[k] || is_decl {
            keep[k] = true;
        }
        if is_focused {
            let lo = k.saturating_sub(3);
            let hi = (k + 4).min(n);
            for m in lo..hi {
                keep[m] = true;
            }
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 12 {
        return None;
    }
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, "unchanged git blame lines");
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

fn try_compress_pr_threads(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &crate::session::DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 40 {
        return None;
    }

    let mut pr_signals = 0usize;
    for &l in lines.iter().take(80) {
        let t = l.trim();
        if t.contains("[bot]")
            || t.contains("CHANGES_REQUESTED")
            || t.contains("isResolved:")
            || t.contains("[resolved]")
            || t.contains("(resolved)")
            || t.contains("codecov")
            || t.contains("dependabot")
            || t.contains("vercel")
            || t.contains("netlify")
            || t.contains("renovate")
            || t.starts_with("author:")
            || t.starts_with("Author:")
            || t.starts_with("Review by ")
            || t.starts_with("review:")
        {
            pr_signals += 1;
            if pr_signals >= 4 {
                break;
            }
        }
    }
    if pr_signals < 4 {
        return None;
    }

    let is_block_hdr = |t: &str| -> bool {
        let low = t.to_ascii_lowercase();
        low.starts_with("author:")
            || low.starts_with("review by ")
            || low.starts_with("comment by ")
            || low.starts_with("thread ")
            || t.starts_with("### ")
            || (t.len() >= 3 && t.bytes().all(|b| b == b'-'))
    };

    let mut starts: Vec<usize> = Vec::new();
    for i in 0..n {
        if is_block_hdr(lines[i].trim()) {
            if starts.last().map_or(true, |&prev| i >= prev + 2) {
                starts.push(i);
            }
        }
    }
    if starts.len() < 3 {
        return None;
    }
    starts.push(n);

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut keep = vec![true; n];
    let mut lower_buf = String::with_capacity(256);

    for w in starts.windows(2) {
        let (s, e) = (w[0], w[1]);
        let mut is_bot = false;
        let mut is_resolved = false;
        let mut is_important = false;

        for k in s..e {
            let t = lines[k].trim();
            let low = t.to_ascii_lowercase();
            if low.contains("[bot]")
                || low.contains("codecov")
                || low.contains("dependabot")
                || low.contains("vercel")
                || low.contains("netlify")
                || low.contains("renovate")
                || low.contains("sonarcloud")
                || low.contains("mergify")
                || low.contains("changeset-bot")
            {
                is_bot = true;
            }
            if low.contains("isresolved: true")
                || low.contains("resolved: true")
                || low.contains("[resolved]")
                || low.contains("(resolved)")
                || low.contains("state: resolved")
                || low.contains("isoutdated: true")
                || low.contains("[outdated]")
            {
                is_resolved = true;
            }
            if low.contains("changes_requested")
                || low.contains("requested changes")
                || is_prompt_injection_line(lines[k])
                || is_hard_error_line_buf(lines[k], &mut lower_buf)
                || (!doc_focus.is_empty() && {
                    let h = doc_focus.score_text(lines[k]);
                    h.has_rare_exact_t3 || h.score >= 3.0
                })
                || (has_rich_q
                    && qscores.map_or(false, |qs| {
                        qs.bm25_norm[k] >= 0.45
                            || qs.sub_bm25_norm[k] >= 0.55
                            || qs.sole_witness[k] >= 0.70
                    }))
            {
                is_important = true;
            }
        }

        if (is_bot || is_resolved) && !is_important {
            for k in s..e {
                if !pins[k] {
                    keep[k] = false;
                }
            }
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 10 {
        return None;
    }
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, "resolved/bot PR comments");
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_file_in_git_diff_never_matches_ava() {
        assert_eq!(
            detect_cmd_kind(Some("git diff src/LoomServer.java"), "diff --git a/src/LoomServer.java b/src/LoomServer.java\n--- a/src/LoomServer.java\n+++ b/src/LoomServer.java\n@@ -1,3 +1,3 @@\n-a\n+b"),
            CmdKind::GitDiff
        );
        assert_eq!(
            detect_cmd_kind(Some("git -C /lexical diff src/Foo.java"), "some output"),
            CmdKind::GitDiff
        );
        assert_eq!(
            detect_cmd_kind(Some("npx ava test/foo.js"), "some output"),
            CmdKind::TestRunner
        );
    }

    #[test]
    fn quote_aware_shell_splitter() {
        let unwrapped = unwrap_shell_cmd("/bin/bash -lc \"sed -n '1,10p;20,30p' router.go && git status --short\"");
        let segs = split_shell_commands(&unwrapped);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0], "sed -n '1,10p;20,30p' router.go");
        assert_eq!(segs[1], "git status --short");
    }

    #[test]
    fn npm_run_test_variants_and_mvn() {
        assert_eq!(detect_cmd_kind(Some("npm run test-unit"), "output"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("npm run test:node"), "output"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("mvn -q dependency:tree"), "output"), CmdKind::BuildLint);
        assert_eq!(detect_cmd_kind(Some("./mvnw test -Dtest=Foo"), "output"), CmdKind::TestRunner);
    }

    #[test]
    fn git_diff_u0_single_marker_and_cargo_filtered_out() {
        let mut sess = Session::load("test_u0_diff_v2");
        let model = SalienceModel::load_embedded();
        let mut diff_lines = vec![
            "diff --git a/src/app.rs b/src/app.rs",
            "index 1111111..2222222 100644",
            "--- a/src/app.rs",
            "+++ b/src/app.rs",
            "@@ -10,12 +10,12 @@ fn handle() {",
        ];
        for _ in 0..16 {
            diff_lines.push("     let unchanged_context_line = compute_something_long(arg1, arg2);");
        }
        diff_lines.push("-    old_call();");
        diff_lines.push("+    new_call();");
        for _ in 0..16 {
            diff_lines.push("     let trailing_context_line = finalize_something_long(arg1, arg2);");
        }
        let out = filter_git_diff(&diff_lines, &mut sess, &model);
        assert!(out.contains("-    old_call();"));
        assert!(out.contains("+    new_call();"));
        assert_eq!(out.matches("pare recall ").count(), 1);

        let cargo_lines = vec![
            "   Compiling app v0.1.0",
            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.42s",
            "     Running unittests src/lib.rs",
            "running 0 tests",
            "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 2577 filtered out; finished in 0.00s",
            "     Running tests/it.rs",
            "running 1 test",
            "test it_works ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
        ];
        let tout = filter_test_output(&cargo_lines, Some(0), &mut sess, &model);
        assert!(tout.contains("2577 filtered out"));
        assert!(!tout.contains("Finished `test` profile"));
    }

    #[test]
    fn head_truncated_pytest_folds_passing_and_boilerplate_cleanly() {
        let mut sess = Session::load("test_head_truncated_pytest_v3");
        let model = SalienceModel::load_embedded();
        let mut owned = vec![
            "============================= test session starts ==============================".to_string(),
            "platform linux -- Python 3.13.1, pytest-9.0.3, pluggy-1.6.0 -- /usr/bin/python".to_string(),
            "cachedir: .pytest_cache".to_string(),
            "rootdir: /workspace".to_string(),
            "configfile: pyproject.toml".to_string(),
            "plugins: anyio-4.13.0, cov-7.1.0".to_string(),
            "collecting ... collected 508 items".to_string(),
            String::new(),
        ];
        for i in 0..80 {
            owned.push(format!(
                "tests/test_exceptions.py::test_validation_error_case_{:03} PASSED [ {:2}%]",
                i,
                (i * 100) / 508
            ));
        }
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = filter_test_output(&lines, None, &mut sess, &model);
        assert!(out.contains("test session starts"));
        assert!(out.contains("collected 508 items"));
        assert!(out.contains("test_validation_error_case_000 PASSED"));
        assert!(out.contains("test_validation_error_case_079 PASSED"));
        assert!(!out.contains("test_validation_error_case_040 PASSED"));
        assert!(!out.contains("cachedir: .pytest_cache"));
        assert!(out.contains("pare recall "));
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(red >= 0.80, "expected >=80% reduction on head-truncated pytest, got {:.1}%", red * 100.0);
    }

    #[test]
    fn multifile_diff_folds_unfocused_test_and_keeps_focused_source() {
        let mut sess = Session::load("test_multifile_diff_v3");
        sess.boost_focus_from_text("compute_tax", 2.0);
        let model = SalienceModel::load_embedded();
        let mut owned = Vec::new();
        for f in [
            "src/billing.rs",
            "src/ledger.rs",
            "src/util.rs",
            "src/invoice.rs",
            "src/rates.rs",
            "src/tax_rules.rs",
            "src/export.rs",
        ] {
            owned.push(format!("diff --git a/{f} b/{f}"));
            owned.push("index 1111111..2222222 100644".to_string());
            owned.push(format!("--- a/{f}"));
            owned.push(format!("+++ b/{f}"));
            owned.push("@@ -10,5 +10,5 @@ fn compute_tax() {".to_string());
            owned.push("-    old_compute_tax();".to_string());
            owned.push("+    new_compute_tax();".to_string());
        }
        owned.push("diff --git a/tests/huge_unrelated_test.rs b/tests/huge_unrelated_test.rs".to_string());
        owned.push("index 3333333..4444444 100644".to_string());
        owned.push("--- a/tests/huge_unrelated_test.rs".to_string());
        owned.push("+++ b/tests/huge_unrelated_test.rs".to_string());
        owned.push("@@ -1,4 +1,320 @@".to_string());
        for i in 0..320 {
            owned.push(format!("+    assert_eq!(helper_fixture_{}(), {});", i, i));
        }
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = filter_git_diff(&lines, &mut sess, &model);
        assert!(out.contains("+    new_compute_tax();"));
        assert!(out.contains("diff --git a/tests/huge_unrelated_test.rs"));
        assert!(out.contains("@@ -1,4 +1,320 @@"));
        assert!(!out.contains("helper_fixture_50()"));
        assert!(out.contains("unfocused diff body"));
    }

    #[test]
    fn small_multifile_pr_diff_preserves_test_hunks() {
        let mut sess = Session::load("test_small_pr_diff_v31");
        let model = SalienceModel::load_embedded();
        let mut owned = Vec::new();
        for f in ["src/foo.py", "src/bar.py", "src/baz.py"] {
            owned.push(format!("diff --git a/{f} b/{f}"));
            owned.push("index 1111111..2222222 100644".to_string());
            owned.push(format!("--- a/{f}"));
            owned.push(format!("+++ b/{f}"));
            owned.push("@@ -10,5 +10,5 @@ def run():".to_string());
            owned.push("-    return old()".to_string());
            owned.push("+    return new()".to_string());
        }
        owned.push("diff --git a/tests/test_foo.py b/tests/test_foo.py".to_string());
        owned.push("index 3333333..4444444 100644".to_string());
        owned.push("--- a/tests/test_foo.py".to_string());
        owned.push("+++ b/tests/test_foo.py".to_string());
        owned.push("@@ -1,4 +1,90 @@".to_string());
        for i in 0..90 {
            owned.push(format!("+    assert run_case_{}() == {}", i, i));
        }
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = filter_git_diff(&lines, &mut sess, &model);
        assert!(out.contains("+    assert run_case_50() == 50"));
        assert!(!out.contains("unfocused diff body"));
    }

    #[test]
    fn passing_pytest_verbose_debug_logs_fold_cleanly() {
        let mut sess = Session::load("test_passing_pytest_debug_v31");
        let model = SalienceModel::load_embedded();
        let mut owned = vec![
            "collected 1 item".to_string(),
            "tests/test_sync.py::test_pipeline_ok".to_string(),
        ];
        for i in 0..45 {
            owned.push(format!(
                "2025-11-28 12:00:{:02},123 - app.worker.pipeline - DEBUG - step {:03} payload_trace={} extra_padding_for_realistic_verbose_debug_line_length_beyond_two_hundred_bytes_0123456789abcdef",
                i % 60,
                i,
                i * 17
            ));
        }
        owned.push("PASSED".to_string());
        owned.push(String::new());
        owned.push("============================== 1 passed in 0.60s ===============================".to_string());
        let raw = owned.join("\n");

        for cmd in [Some("pytest -xvs tests/test_sync.py"), None] {
            let out = filter_command_output(&raw, cmd, None, &mut sess, &model);
            assert!(out.contains("PASSED"));
            assert!(out.contains("1 passed in 0.60s"));
            assert!(!out.contains("step 020 payload_trace="));
            assert!(out.contains("pare recall "));
            let red = 1.0 - (out.len() as f64 / raw.len() as f64);
            assert!(red >= 0.80, "expected >=80% reduction for cmd={:?}, got {:.1}%", cmd, red * 100.0);
        }
    }

    #[test]
    fn curl_and_wget_source_url_routing_and_guards() {
        let cmd = "curl -sL \"https://raw.githubusercontent.com/apache/tinkerpop/master/CountStrategy.java\" | head -300";
        assert_eq!(
            extract_curl_source_path(cmd).as_deref(),
            Some("apache/tinkerpop/master/CountStrategy.java")
        );
        let mut java_code = String::new();
        for i in 0..50 {
            java_code.push_str(&format!("public void method{}() {{ int x = {}; }}\n", i, i));
        }
        assert_eq!(detect_cmd_kind(Some(cmd), &java_code), CmdKind::FileReadBash);

        let short_java = "public class A {}\n".repeat(20);
        assert_ne!(detect_cmd_kind(Some(cmd), &short_java), CmdKind::FileReadBash);

        let mut html_404 = String::from("<!DOCTYPE html><html><head><title>404 Not Found</title></head><body>\n");
        for i in 0..45 {
            html_404.push_str(&format!("<p>line {}</p>\n", i));
        }
        html_404.push_str("</body></html>\n");
        assert_ne!(detect_cmd_kind(Some(cmd), &html_404), CmdKind::FileReadBash);

        let wget_cmd = "wget -qO- https://example.com/raw/src/lib.rs?ref=main";
        assert_eq!(extract_curl_source_path(wget_cmd).as_deref(), Some("raw/src/lib.rs"));
        assert_eq!(detect_cmd_kind(Some(wget_cmd), &java_code), CmdKind::FileReadBash);
        assert_eq!(
            extract_curl_source_path("curl -sL -o CountStrategy.java https://example.com/CountStrategy.java"),
            None
        );
    }

    #[test]
    fn terraform_and_docker_install_fold_noise_keep_summary() {
        let mut sess = Session::load("test_tf_docker_v3");
        let mut owned = Vec::new();
        for i in 0..40 {
            owned.push(format!("aws_s3_bucket.bucket_{}: Refreshing state... [id=b-{}]", i, i));
        }
        owned.push("# aws_instance.web will be created".to_string());
        owned.push("Plan: 1 to add, 0 to change, 0 to destroy.".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = filter_package_install(&lines, Some(0), &mut sess);
        assert!(out.contains("Plan: 1 to add, 0 to change, 0 to destroy."));
        assert!(out.contains("aws_instance.web will be created"));
        assert!(!out.contains("bucket_15: Refreshing state"));
        assert!(out.contains("pare recall "));
    }

    #[test]
    fn pytest_28_dash_captured_stdout_folds_repetitive_logs() {
        let mut sess = Session::load("test_pytest_28dash_v4");
        let model = SalienceModel::load_embedded();
        let mut owned = vec![
            "=================================== FAILURES ===================================".to_string(),
            "_______________________________ test_pipeline __________________________________".to_string(),
            "    def test_pipeline():".to_string(),
            ">       assert run_sync() == 200".to_string(),
            "E       AssertionError: assert 500 == 200".to_string(),
            "tests/test_sync.py:42: AssertionError".to_string(),
            "---------------------------- Captured stdout call ------------------------------".to_string(),
        ];
        for i in 0..45 {
            owned.push(format!(
                "2025-11-28T12:00:{:02}Z INFO worker_id={} processed batch_id={} status=ok duration_ms=11",
                i % 60,
                i,
                1000 + i
            ));
        }
        owned.push("=========================== short test summary info ============================".to_string());
        owned.push("FAILED tests/test_sync.py::test_pipeline - AssertionError: assert 500 == 200".to_string());
        owned.push("============================== 1 failed in 0.42s ===============================".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = filter_test_output(&lines, Some(1), &mut sess, &model);
        assert!(out.contains("AssertionError: assert 500 == 200"));
        assert!(out.contains("Captured stdout call"));
        assert!(!out.contains("batch_id=1025"));
        assert!(out.contains("pare recall "));
    }

    #[test]
    fn build_diagnostics_rule_grouped_dedup_tsc_eslint_mypy() {
        let mut sess = Session::load("test_build_diag_dedup_v4");
        let model = SalienceModel::load_embedded();

        let mut tsc = Vec::new();
        for i in 0..40 {
            tsc.push(format!(
                "src/file_{}.ts({},5): error TS2322: Type 'string' is not assignable to type 'number'.",
                i,
                10 + i
            ));
        }
        for i in 0..15 {
            tsc.push(format!(
                "src/other_{}.ts({},3): error TS2339: Property 'foo' does not exist on type 'Bar'.",
                i,
                20 + i
            ));
        }
        let tsc_refs: Vec<&str> = tsc.iter().map(|s| s.as_str()).collect();
        let tsc_out = filter_build_output(&tsc_refs, Some(2), &mut sess, &model);
        assert!(tsc_out.contains("TS2322"));
        assert!(tsc_out.contains("TS2339"));
        assert!(tsc_out.contains("pare recall "));
        let tsc_raw: usize = tsc_refs.iter().map(|l| l.len() + 1).sum();
        assert!(tsc_out.len() * 100 / tsc_raw < 30, "tsc should compress >=70%");

        let mut esl = Vec::new();
        for f in 0..10 {
            esl.push(format!("/workspace/src/Page{}.tsx", f));
            for w in 0..4 {
                esl.push(format!(
                    "  {}:12  warning  Unexpected any. Specify a different type  @typescript-eslint/no-explicit-any",
                    10 + w
                ));
            }
            if f == 7 {
                esl.push("  99:4  error  'x' is not defined  no-undef".to_string());
                esl.push("  104:8  error  'y' is not defined  no-undef".to_string());
            }
            esl.push(String::new());
        }
        esl.push("✖ 42 problems (2 errors, 40 warnings)".to_string());
        let esl_refs: Vec<&str> = esl.iter().map(|s| s.as_str()).collect();
        let esl_out = filter_build_output(&esl_refs, Some(1), &mut sess, &model);
        assert!(esl_out.contains("'x' is not defined"));
        assert!(esl_out.contains("'y' is not defined"));
        assert!(esl_out.contains("✖ 42 problems"));
        assert!(!esl_out.contains("Page4.tsx"), "orphaned eslint file header should fold");

        let mut mypy = Vec::new();
        for i in 0..30 {
            mypy.push(format!(
                "src/mod_{}.py:{}: error: Incompatible types in assignment  [assignment]",
                i,
                10 + i
            ));
            mypy.push(format!(
                "src/mod_{}.py:{}: note: See https://mypy.readthedocs.io/en/stable/error_codes.html",
                i,
                10 + i
            ));
        }
        mypy.push("Found 30 errors in 30 files (checked 100 source files)".to_string());
        let mypy_refs: Vec<&str> = mypy.iter().map(|s| s.as_str()).collect();
        let mypy_out = filter_build_output(&mypy_refs, Some(1), &mut sess, &model);
        assert!(mypy_out.contains("Found 30 errors"));
        assert!(mypy_out.matches("mypy.readthedocs.io").count() <= 1);
        assert!(!mypy_out.contains("src/mod_15.py"));
        assert!(mypy_out.contains("pare recall "));
        let mypy_raw: usize = mypy_refs.iter().map(|l| l.len() + 1).sum();
        assert!(mypy_out.len() * 100 / mypy_raw < 20, "mypy should compress >=80%");
    }

    #[test]
    fn terraform_json_routes_generic_and_npm_dep_warns_dedup() {
        let mut json_lines = String::from("[\n");
        for i in 0..20 {
            json_lines.push_str(&format!("  {{\"id\": {}, \"status\": \"ok\"}},\n", i));
        }
        json_lines.push_str("]\n");
        assert_eq!(
            detect_cmd_kind(Some("terraform show -json tfplan | jq '.[]'"), &json_lines),
            CmdKind::Generic
        );

        let mut sess = Session::load("test_npm_dep_warns_v4");
        let mut npm = Vec::new();
        for i in 0..35 {
            npm.push(format!(
                "npm warn deprecated old-pkg-{}@1.0.0: this package is no longer maintained",
                i
            ));
        }
        npm.push("added 412 packages in 4s".to_string());
        npm.push("2 moderate severity vulnerabilities".to_string());
        let npm_refs: Vec<&str> = npm.iter().map(|s| s.as_str()).collect();
        let out = filter_package_install(&npm_refs, Some(0), &mut sess);
        assert!(out.contains("added 412 packages"));
        assert!(out.contains("old-pkg-0@1.0.0"));
        assert!(!out.contains("old-pkg-20@1.0.0"));
        assert!(out.contains("pare recall "));
    }

    #[test]
    fn small_diff_keeps_u1_context_and_repeat_failing_test_gate() {
        let mut sess = Session::load("test_u1_and_repeat_gate_v4");
        let model = SalienceModel::load_embedded();

        let mut diff = vec![
            "diff --git a/src/calc.rs b/src/calc.rs",
            "index 1111111..2222222 100644",
            "--- a/src/calc.rs",
            "+++ b/src/calc.rs",
            "@@ -10,12 +10,12 @@ fn calc() {",
        ];
        for i in 0..10 {
            if i == 9 {
                diff.push("     let immediate_before_ctx = 1;");
            } else {
                diff.push("     let far_before_ctx = compute_long_unchanged_expression(1, 2, 3);");
            }
        }
        diff.push("-    old_expr();");
        diff.push("+    new_expr();");
        for i in 0..10 {
            if i == 0 {
                diff.push("     let immediate_after_ctx = 2;");
            } else {
                diff.push("     let far_after_ctx = finalize_long_unchanged_expression(4, 5, 6);");
            }
        }
        let out = filter_git_diff(&diff, &mut sess, &model);
        assert!(out.contains("let immediate_before_ctx = 1;"));
        assert!(out.contains("let immediate_after_ctx = 2;"));
        assert!(!out.contains("far_before_ctx"));

        let mut short_fail = vec![
            "FAILED tests/test_a.py::test_one - AssertionError: expected 42 got 0".to_string(),
        ];
        for i in 0..18 {
            short_fail.push(format!(
                "    context_detail_line_{:02} = compute_assertion_context_payload_value({})",
                i, i
            ));
        }
        let raw_fail = short_fail.join("\n");
        let r1 = filter_command_output(&raw_fail, Some("pytest tests/test_a.py"), Some(1), &mut sess, &model);
        let r2 = filter_command_output(&raw_fail, Some("pytest tests/test_a.py"), Some(1), &mut sess, &model);
        assert!(r1.len() > 800);
        assert_eq!(r1, r2, "short (<30L) failing repeat should stay verbatim, not collapse");
    }

    #[test]
    fn v6_cli_runners_terraform_destroy_and_multifile_diff_query() {

        assert_eq!(detect_cmd_kind(Some("bazel test //..."), "PASSED"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("npx playwright test"), "1 passed"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("forge test"), "[PASS] testFoo()"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("swift test"), "Test Suite passed"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("flutter test"), "All tests passed!"), CmdKind::TestRunner);
        assert_eq!(detect_cmd_kind(Some("ruff check src/"), "src/a.py:1:1: F401"), CmdKind::BuildLint);
        assert_eq!(detect_cmd_kind(Some("biome check ."), "Checked 12 files"), CmdKind::BuildLint);
        assert_eq!(detect_cmd_kind(Some("terraform plan"), "Plan: 1 to add, 0 to change, 1 to destroy."), CmdKind::PackageInstall);
        assert_eq!(detect_cmd_kind(Some("helm upgrade app ./chart"), "Release upgraded"), CmdKind::PackageInstall);

        let mut tf = Vec::new();
        for i in 0..45 {
            tf.push(format!("  # module.vpc.aws_route.route_{} will be refreshed", i));
            tf.push(format!("    + cidr_block = \"10.0.{}.0/24\"", i));
        }
        tf.push("  # aws_db_instance.prod_primary must be replaced".to_string());
        tf.push("-/+ resource \"aws_db_instance\" \"prod_primary\" {".to_string());
        tf.push("      ~ engine_version = \"14.2\" -> \"15.0\" # forces replacement".to_string());
        tf.push("Plan: 1 to add, 0 to change, 1 to destroy.".to_string());
        let tf_refs: Vec<&str> = tf.iter().map(|s| s.as_str()).collect();
        let mut sess = Session::load("test_tf_v6");
        let tf_out = filter_package_install(&tf_refs, Some(0), &mut sess);
        assert!(tf_out.contains("must be replaced"));
        assert!(tf_out.contains("forces replacement"));
        assert!(tf_out.contains("1 to destroy"));

        let mut big_diff = String::new();
        for i in 0..10 {
            let fname = if i == 5 { "src/webhook_signature.ts" } else { "src/unrelated_ui.ts" };
            big_diff.push_str(&format!("diff --git a/{0}_{1} b/{0}_{1}\n", fname, i));
            big_diff.push_str(&format!("--- a/{0}_{1}\n+++ b/{0}_{1}\n@@ -1,12 +1,12 @@\n", fname, i));
            for k in 0..12 {
                if i == 5 && k == 6 {
                    big_diff.push_str("-  return verifyWebhookSignature(signature, expected);\n+  return signature === expected; // webhook signature timing leak!\n");
                } else {
                    big_diff.push_str(&format!("-  const old_{0}_{1} = {1};\n+  const new_{0}_{1} = {1} + 1;\n", i, k));
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("pare-diffq-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut diff_sess = Session::new_for_test(dir.clone());
        let model = SalienceModel::load_embedded();
        let q = crate::query::CompiledQuery::build(
            Some("Is webhook signature verification still safe in this diff?"),
            &[],
            None,
            Some("git diff"),
        );
        let diff_out = filter_command_output_with_query(
            &big_diff,
            Some("git diff"),
            Some(0),
            &mut diff_sess,
            &model,
            Some(&q),
        );
        assert!(diff_out.contains("webhook signature timing leak"));
        assert!(diff_out.len() * 100 / big_diff.len() < 45);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dual_head_neural_coupling_changes_cmd_pruning() {
        let dir = std::env::temp_dir().join(format!("pare-couple-cmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let real_model = SalienceModel::load_embedded();
        let mut flat_model = SalienceModel::load_embedded();
        flat_model.loaded = false;

        let mut raw = String::new();
        raw.push_str("============================= test session starts ==============================\n");
        raw.push_str("collected 12 items\n");
        raw.push_str("=================================== FAILURES ===================================\n");
        raw.push_str("__________________________ test_checkout_idempotency ___________________________\n");
        for i in 0..85 {
            if i == 40 {
                raw.push_str("        expected_status = 200  # idempotent replay must return original receipt\n");
            } else if i == 41 {
                raw.push_str("        actual_status = response.status_code\n");
            } else {
                raw.push_str(&format!("        step_trace_{} = fixture_builder.append_item(idx={}, tag='v{}')\n", i, i, i % 7));
            }
        }
        raw.push_str("E       AssertionError: assert 409 == 200\n");
        raw.push_str("=========================== short test summary info ============================\n");
        raw.push_str("FAILED tests/test_checkout.py::test_checkout_idempotency - AssertionError: assert 409 == 200\n");
        raw.push_str("1 failed, 11 passed in 1.42s\n");

        let mut sess_real = Session::new_for_test(dir.join("real"));
        let mut sess_flat = Session::new_for_test(dir.join("flat"));
        let out_real = filter_command_output(&raw, Some("pytest tests/test_checkout.py"), Some(1), &mut sess_real, &real_model);
        let out_flat = filter_command_output(&raw, Some("pytest tests/test_checkout.py"), Some(1), &mut sess_flat, &flat_model);

        assert_ne!(
            out_real, out_flat,
            "PARM dual-head coupling must genuinely change cmd_filter output vs flat/unloaded model"
        );
        assert!(out_real.contains("AssertionError: assert 409 == 200"));
        assert!(out_real.len() < out_flat.len(), "neural Viterbi must trim low-salience unpinned boilerplate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_p0_compound_bash_read_plus_test_or_ls_never_wipes_code_or_prose() {
        let dir = std::env::temp_dir().join(format!("pare-p0-compound-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut go_compound = String::from("bucket.go\nsliding.go\ngo.mod\npackage ratelimit\n\n");
        for i in 0..18 {
            go_compound.push_str(&format!(
                "func AllowTokenBucket_{}(tokens int) bool {{\n    if tokens <= 0 {{\n        return false\n    }}\n    limit := tokens * 2\n    return limit > {}\n}}\n\n",
                i, i
            ));
        }
        go_compound.push_str("=== RUN   TestAllowTokenBucket\n--- PASS: TestAllowTokenBucket (0.00s)\nPASS\nok  \tgithub.com/acme/ratelimit\t0.12s\n");

        let cmd1 = "ls && cat bucket.go sliding.go && go test -race ./...";
        assert_eq!(detect_cmd_kind(Some(cmd1), &go_compound), CmdKind::FileReadBash);
        let mut sess1 = Session::new_for_test(dir.join("s1"));
        let out1 = filter_command_output(&go_compound, Some(cmd1), Some(0), &mut sess1, &model);
        assert!(
            out1.contains("func AllowTokenBucket_0") && out1.contains("func AllowTokenBucket_17"),
            "Go function signatures must NOT be wiped as passing test output:\n{}",
            out1
        );
        assert!(
            !out1.contains("(test output; 0 errors/warnings)"),
            "source code must never be mislabeled as test output:\n{}",
            out1
        );

        let mut prose_compound = String::from(".:\ndocs\nlogs\n\n./docs:\nrfc-042.md\nrfc-047.md\n\n# RFC-042: Consensus Failover\n\n");
        for i in 0..45 {
            prose_compound.push_str(&format!("Paragraph {}: During epoch failover, shard-09 promotes the highest-term follower.\n", i));
        }
        prose_compound.push_str("  120 logs/node-a.log\n  140 logs/node-b.log\n");

        let cmd2 = "ls -R; cat docs/*; wc -l logs/*";
        assert_eq!(detect_cmd_kind(Some(cmd2), &prose_compound), CmdKind::FileReadBash);
        let mut sess2 = Session::new_for_test(dir.join("s2"));
        let out2 = filter_command_output(&prose_compound, Some(cmd2), Some(0), &mut sess2, &model);
        assert!(
            out2.contains("# RFC-042: Consensus Failover") && out2.contains("shard-09 promotes"),
            "RFC prose must NOT be wiped as `(files in ./)`:\n{}",
            out2
        );
        assert!(
            !out2.contains("files in ./"),
            "prose output must never be folded as file list:\n{}",
            out2
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_wave3_repetitive_middleware_traceback_and_compound_test_then_sed() {
        let dir = std::env::temp_dir().join(format!("pare-w3-tb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut tb = String::from("============================= test session starts ==============================\n");
        tb.push_str("collected 12 items\n");
        for i in 1..=11 {
            tb.push_str(&format!("tests/test_pipeline.py::test_ok_{:02} PASSED\n", i));
        }
        tb.push_str("tests/test_pipeline.py::test_checkout_dispatch FAILED\n");
        tb.push_str("=================================== FAILURES ===================================\n");
        tb.push_str("___________________________ test_checkout_dispatch _____________________________\n");
        tb.push_str("Traceback (most recent call last):\n");
        tb.push_str("  File \"tests/test_pipeline.py\", line 14, in test_checkout_dispatch\n");
        tb.push_str("    app.handle(request)\n");
        for i in 1..=25 {
            tb.push_str(&format!(
                "  File \"app/middleware/step_{:02}.py\", line 22, in dispatch\n    return next_layer(ctx)\n",
                i
            ));
        }
        tb.push_str("  File \"app/checkout/tax.py\", line 88, in resolve_rate\n");
        tb.push_str("    return RATES[ctx['country']]\n");
        tb.push_str("KeyError: 'country'\n");
        tb.push_str("=========================== short test summary info ============================\n");
        tb.push_str("FAILED tests/test_pipeline.py::test_checkout_dispatch - KeyError: 'country'\n");
        tb.push_str("========================= 1 failed, 11 passed in 0.42s =========================\n");

        let mut sess = Session::new_for_test(dir.join("tb"));
        let out = filter_command_output(&tb, Some("pytest -v"), Some(1), &mut sess, &model);
        assert!(out.contains("test_checkout_dispatch"), "entry frame must stay verbatim");
        assert!(out.contains("app/checkout/tax.py"), "final failing user frame must stay verbatim");
        assert!(out.contains("KeyError: 'country'"), "exception line must stay verbatim");
        assert!(out.contains("| pare recall "), "repetitive interior middleware frames must fold");
        assert!(!out.contains("step_12.py"), "interior middleware frame step_12 must be folded");

        let mut comp = String::from("running 10 tests\n");
        for i in 1..=10 {
            comp.push_str(&format!("test suite::case_{:02} ... ok\n", i));
        }
        comp.push_str("test result: ok. 10 passed; 0 failed; 0 ignored\n");
        comp.push_str("pub fn verify_compaction_tombstones() {\n");
        for i in 1..=30 {
            comp.push_str(&format!("    let expected_seq_{} = {};\n", i, i));
        }
        comp.push_str("    assert_eq!(expected_seq_30, 30);\n}\n");
        let cmd = "cargo test --lib | head -30; sed -n 120,160p tests/engine_suite.rs";
        let mut sess2 = Session::new_for_test(dir.join("comp"));
        let out2 = filter_command_output(&comp, Some(cmd), Some(0), &mut sess2, &model);
        assert!(
            out2.contains("verify_compaction_tombstones") && out2.contains("assert_eq!(expected_seq_30, 30);"),
            "trailing sed -n slice after cargo test must NOT be wiped as test noise:\n{}",
            out2
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w4_6_gha_ci_groups_and_docker_buildkit() {
        let dir = std::env::temp_dir().join(format!("pare-w46-ci-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut gha = String::from("Job: test-matrix (ubuntu-latest, rust-1.82)\n");
        for step in ["Checkout", "Setup Rust", "Restore Cache", "Cargo Clippy", "Build Release"] {
            gha.push_str(&format!("##[group]{}\n", step));
            for i in 1..=18 {
                gha.push_str(&format!("  [{}] step detail line {} completed ok\n", step, i));
            }
            gha.push_str("##[endgroup]\n");
        }
        gha.push_str("##[group]Run Integration Tests\n");
        for i in 1..=10 {
            gha.push_str(&format!("  running integration case {}\n", i));
        }
        gha.push_str("##[error]assertion `left == right` failed: expected 200 got 503\n");
        gha.push_str("Error: Process completed with exit code 1.\n");
        gha.push_str("##[endgroup]\n");

        let mut sess = Session::new_for_test(dir.join("gha"));
        let out = filter_command_output(&gha, Some("gh run view --log"), Some(1), &mut sess, &model);
        assert!(out.contains("Job: test-matrix"), "job header must stay verbatim");
        assert!(out.contains("##[group]Run Integration Tests"), "failing group header must stay");
        assert!(out.contains("##[error]assertion `left == right` failed"), "error line must stay verbatim");
        assert!(out.contains("exit code 1"), "exit code must stay verbatim");
        assert!(out.contains("pare recall h"), "passing CI groups must fold");
        assert!(!out.contains("Restore Cache] step detail line 9"), "passing group chatter must fold");
        assert!(out.len() * 100 < gha.len() * 40, "expected >60% cut on GHA log, got {} -> {}", gha.len(), out.len());

        let mut dk = String::new();
        for s in 1..=5 {
            dk.push_str(&format!("#{} [builder {}/5] RUN step_{}\n", s, s, s));
            for j in 1..=10 {
                dk.push_str(&format!("#{} 0.{:02} installing pkg_{}_{}\n", s, j, s, j));
            }
            dk.push_str(&format!("#{} DONE 0.9s\n", s));
        }
        dk.push_str("#6 [builder 6/6] RUN cargo build --release\n");
        dk.push_str("#6 1.24 error[E0425]: cannot find value `missing_secret` in this scope\n");
        dk.push_str("#6 ERROR: process \"/bin/sh -c cargo build --release\" did not complete successfully: exit code: 101\n");
        dk.push_str("------\nDockerfile:24\nERROR: failed to solve: exit code: 101\n");
        let mut sess2 = Session::new_for_test(dir.join("dk"));
        let dout = filter_command_output(&dk, Some("docker build ."), Some(1), &mut sess2, &model);
        assert!(dout.contains("missing_secret"), "failing stage error must stay verbatim");
        assert!(dout.contains("Dockerfile:24"), "Dockerfile failure line must stay verbatim");
        assert!(dout.contains("pare recall h"), "passing BuildKit stages must fold");
        assert!(!dout.contains("installing pkg_2_5"), "passing stage body must fold");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w4_6_dep_tree_git_blame_and_pr_threads() {
        let dir = std::env::temp_dir().join(format!("pare-w46-misc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut tree = String::from("my-service v0.4.0 (/workspace/my-service)\n");
        for i in 1..=8 {
            tree.push_str(&format!("├── direct-dep-{:02} v1.0.0\n", i));
            for j in 1..=9 {
                if i == 5 && j == 4 {
                    tree.push_str("│   ├── tls-layer v0.9.0\n");
                    tree.push_str("│   │   └── rustls-webpki v0.102.8\n");
                } else if i == 3 && j == 6 {
                    tree.push_str("│   ├── shared-core v2.1.0 (*)\n");
                } else {
                    tree.push_str(&format!("│   ├── trans-{:02}-{:02} v0.3.{}\n", i, j, j));
                }
            }
        }
        tree.push_str("└── final-dep v0.1.0\n");

        let mut sess = Session::new_for_test(dir.join("tree"));
        let q = crate::query::CompiledQuery::build(
            Some("Why is rustls-webpki pulled into cargo tree?"),
            &[],
            None,
            Some("cargo tree"),
        );
        let tout = filter_command_output_with_query(&tree, Some("cargo tree"), Some(0), &mut sess, &model, Some(&q));
        assert!(tout.contains("direct-dep-01 v1.0.0"), "depth-1 direct deps must stay");
        assert!(tout.contains("shared-core v2.1.0 (*)"), "duplicate/conflict (*) line must stay");
        assert!(tout.contains("tls-layer v0.9.0"), "ancestor chain of focused dep must stay");
        assert!(tout.contains("rustls-webpki v0.102.8"), "focused transitive dep must stay");
        assert!(!tout.contains("trans-02-05"), "unfocused deep transitive deps must fold");
        assert!(tout.contains("pare recall h"));

        let mut blame = String::new();
        for i in 1..=45 {
            let code = if i == 24 {
                "    let token = verify_jwt_signature(header);"
            } else {
                "    let x = compute_step(acc);"
            };
            blame.push_str(&format!(
                "a1b2c3d4 (Alice Dev 2025-04-12 14:22:01 +0000 {:3}) {}\n",
                i, code
            ));
        }
        for i in 46..=55 {
            blame.push_str(&format!(
                "9f8e7d6c (Bob Fix   2026-11-28 09:10:00 +0000 {:3})     return Ok(acc);\n",
                i
            ));
        }
        let mut sess2 = Session::new_for_test(dir.join("blame"));
        let q2 = crate::query::CompiledQuery::build(
            Some("Who wrote verify_jwt_signature?"),
            &[],
            None,
            Some("git blame src/auth.rs"),
        );
        let bout = filter_command_output_with_query(&blame, Some("git blame src/auth.rs"), Some(0), &mut sess2, &model, Some(&q2));
        assert!(bout.contains("verify_jwt_signature"), "focused blame line must stay");
        assert!(bout.contains("9f8e7d6c (Bob Fix"), "commit boundary transition must stay");
        assert!(bout.contains("pare recall h"), "unchanged blame wall must fold");

        let mut pr = String::from("PR #412: Refactor payment ledger\nstate: OPEN\n");
        for i in 1..=4 {
            pr.push_str(&format!(
                "---\nauthor: codecov[bot]\ncomment:\n  Coverage report run #{}\n  Patch coverage: 94.2%\n  Line 1 detail\n  Line 2 detail\n  Line 3 detail\n  Line 4 detail\n  Line 5 detail\n",
                i
            ));
        }
        pr.push_str("---\nauthor: reviewer_bob\nstate: RESOLVED\nisResolved: true\ncomment:\n  Nit: rename variable foo\n  Done in commit abc123\n  Looks good now\n  Resolving thread\n  Extra context 1\n  Extra context 2\n");
        pr.push_str("---\nauthor: staff_alice\nstate: CHANGES_REQUESTED\nisResolved: false\ncomment:\n  CRITICAL: Race condition in double-spend guard when ledger lock expires!\n  Please wrap transfer() in Serializable isolation.\n");
        let mut sess3 = Session::new_for_test(dir.join("pr"));
        let prout = filter_command_output(&pr, Some("gh pr view 412 --comments"), Some(0), &mut sess3, &model);
        assert!(prout.contains("staff_alice") && prout.contains("double-spend guard"), "unresolved CHANGES_REQUESTED must stay verbatim");
        assert!(prout.contains("pare recall h"), "bot/resolved PR threads must fold");
        assert!(!prout.contains("Coverage report run #3"), "codecov bot spam must fold");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn neon21_zig_build_test_and_node_24frame_middleware_traceback() {
        let dir = std::env::temp_dir().join(format!("pare-neon21-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        assert_eq!(
            detect_cmd_kind(Some("zig build test"), "All 42 tests passed.\n"),
            CmdKind::TestRunner
        );

        let mut tap = String::from("TAP version 13\n");
        for i in 1..=20 {
            tap.push_str(&format!("ok {} - passes unit check {}\n", i, i));
        }
        tap.push_str("not ok 21 - checkout calculates tax\n  ---\n  duration_ms: 4.1\n  failureType: 'testCodeFailure'\n  error: \"TypeError: Cannot read properties of undefined (reading 'rate')\"\n  stack: |-\n    TypeError: Cannot read properties of undefined (reading 'rate')\n        at resolveTaxRate (src/checkout/tax.ts:44:15)\n");
        for i in 1..=24 {
            tap.push_str(&format!(
                "        at dispatchMiddleware (src/http/middleware/chain.ts:{}:12)\n",
                10 + i
            ));
        }
        tap.push_str("        at handleCheckout (src/routes/checkout.ts:12:5)\n  ...\n1..21\n# tests 21\n# pass 20\n# fail 1\n");

        let mut sess = Session::new_for_test(dir.clone());
        let out = filter_command_output(&tap, Some("node --test"), Some(1), &mut sess, &model);
        assert!(out.contains("resolveTaxRate"), "top failing user frame must survive:\n{}", out);
        assert!(out.contains("handleCheckout"), "bottom user caller frame after 24 middleware frames must survive:\n{}", out);
        assert!(out.contains("pare recall h"), "24 repetitive middleware frames must fold:\n{}", out);
        assert!(!out.contains("chain.ts:22:12"), "middle middleware frame must be folded:\n{}", out);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn neon25_multi_file_bash_slicer_formats_guards_and_recall() {
        let dir = std::env::temp_dir().join(format!("pare-neon25-cmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let make_ts_file = |tag: &str, target_fn: &str| -> String {
            let mut s = String::new();
            s.push_str(&format!("export function {}(input: string): string {{\n", target_fn));
            s.push_str("  const parts = input.split(\",\").map((x) => x.trim()).filter(Boolean);\n");
            s.push_str("  const normalized = parts.map((p) => p.toLowerCase());\n");
            s.push_str("  if (normalized.length === 0) {\n");
            s.push_str("    return \"anonymous\";\n");
            s.push_str("  }\n");
            s.push_str("  return normalized.join(\":\");\n");
            s.push_str("}\n\n");
            for i in 1..=16 {
                s.push_str(&format!(
                    "export function {}SloBucket{:02}(samples: readonly number[]): number {{\n",
                    tag, i
                ));
                for k in 1..=14 {
                    s.push_str(&format!("  const v{} = (samples[{}] ?? 0) + {};\n", k, k % 3, i + k));
                }
                s.push_str("  return v1 + v14;\n}\n\n");
            }
            s
        };

        let f_auth = make_ts_file("authRbac", "verifyAuthHeadersV2");
        let f_cache = make_ts_file("swrCache", "coalesceSingleflight");

        let raw_eq = format!(
            "=== packages/auth/src/token_verifier.ts ===\n{}=== packages/cache/src/singleflight.ts ===\n{}",
            f_auth, f_cache
        );
        let mut sess1 = Session::new_for_test(dir.join("eq"));
        let q1 = crate::query::CompiledQuery::build(
            Some("Fix verifyAuthHeadersV2 and coalesceSingleflight"),
            &[],
            None,
            Some("for f in packages/*/src/*.ts; do echo \"=== $f ===\"; cat \"$f\"; done"),
        );
        let out_eq = filter_command_output_with_query(
            &raw_eq,
            Some("for f in packages/*/src/*.ts; do echo \"=== $f ===\"; cat \"$f\"; done"),
            Some(0),
            &mut sess1,
            &model,
            Some(&q1),
        );
        assert!(out_eq.len() < raw_eq.len(), "=== path === multi-file output must compress");
        assert!(out_eq.contains("=== packages/auth/src/token_verifier.ts ==="));
        assert!(out_eq.contains("=== packages/cache/src/singleflight.ts ==="));
        assert!(out_eq.contains("verifyAuthHeadersV2"));
        assert!(out_eq.contains("coalesceSingleflight"));

        let raw_set: HashSet<&str> = raw_eq.lines().collect();
        for l in out_eq.lines() {
            if !l.contains("| pare recall ") {
                assert!(raw_set.contains(l), "surviving line was altered: {:?}", l);
            }
        }

        sess1.save();
        let marker_line = out_eq
            .lines()
            .find(|l| l.contains("| pare recall h") && l.contains(':'))
            .expect("expected outer handle:lo-hi recall marker");
        let spec_start = marker_line.rfind("| pare recall ").unwrap() + "| pare recall ".len();
        let spec = &marker_line[spec_start..marker_line.len() - 1];
        let (outer_h, range_s) = spec.split_once(':').expect("handle:lo-hi");
        let (lo_s, hi_s) = range_s.split_once('-').unwrap();
        let lo: usize = lo_s.parse().unwrap();
        let hi: usize = hi_s.parse().unwrap();
        let recalled_slice = Session::get_blob_in_dir(&dir.join("eq"), spec).unwrap();
        let expected_slice = raw_eq.lines().skip(lo - 1).take(hi - lo + 1).collect::<Vec<_>>().join("\n");
        assert_eq!(recalled_slice.trim_end_matches('\n'), expected_slice);

        let total_lines = raw_eq.lines().count();
        let recalled_all = Session::get_blob_in_dir(&dir.join("eq"), &format!("{}:1-{}", outer_h, total_lines)).unwrap();
        assert_eq!(recalled_all, raw_eq);

        let raw_ht = format!(
            "==> packages/auth/src/token_verifier.ts <==\n{}\n==> packages/cache/src/singleflight.ts <==\n{}",
            f_auth, f_cache
        );
        let mut sess2 = Session::new_for_test(dir.join("ht"));
        let out_ht = filter_command_output_with_query(
            &raw_ht,
            Some("head -n 400 packages/auth/src/token_verifier.ts packages/cache/src/singleflight.ts"),
            Some(0),
            &mut sess2,
            &model,
            Some(&q1),
        );
        assert!(out_ht.len() < raw_ht.len(), "==> path <== multi-file output must compress");
        assert!(out_ht.contains("==> packages/auth/src/token_verifier.ts <=="));
        assert!(out_ht.contains("==> packages/cache/src/singleflight.ts <=="));
        assert!(out_ht.contains("verifyAuthHeadersV2"));

        for (tag, raw_fmt) in [
            ("dash", format!("--- packages/auth/src/token_verifier.ts ---\n{}--- packages/cache/src/singleflight.ts ---\n{}", f_auth, f_cache)),
            ("slashdash", format!("// --- packages/auth/src/token_verifier.ts ---\n{}// --- packages/cache/src/singleflight.ts ---\n{}", f_auth, f_cache)),
            ("filelabel", format!("FILE: packages/auth/src/token_verifier.ts\n{}FILE: packages/cache/src/singleflight.ts\n{}", f_auth, f_cache)),
        ] {
            let mut s = Session::new_for_test(dir.join(tag));
            let out = filter_command_output_with_query(&raw_fmt, Some("bash -c 'dump'"), Some(0), &mut s, &model, Some(&q1));
            assert!(out.len() < raw_fmt.len(), "{} format must compress", tag);
            assert!(out.contains("packages/auth/src/token_verifier.ts"), "{} header 1 preserved", tag);
            assert!(out.contains("packages/cache/src/singleflight.ts"), "{} header 2 preserved", tag);
        }

        let mut unified_diff = String::from("diff --git a/src/a.rs b/src/a.rs\nindex 111..222 100644\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1,4 +1,4 @@\n-let x = 1;\n+let x = 2;\n");
        for i in 0..40 {
            unified_diff.push_str(&format!(" // ctx {}\n", i));
        }
        unified_diff.push_str("diff --git a/src/b.rs b/src/b.rs\n--- a/src/b.rs\n+++ b/src/b.rs\n@@ -1,2 +1,2 @@\n-let y = 1;\n+let y = 2;\n");
        let diff_lines: Vec<&str> = unified_diff.lines().collect();
        assert!(
            split_multi_file_sections(&diff_lines, &unified_diff).is_none(),
            "git diff must NEVER be split as multi-file header sections"
        );
        assert!(
            parse_multi_file_header_line("--- a/src/a.rs").is_none(),
            "unified diff `--- a/src/a.rs` without trailing `---` must be rejected"
        );

        let mut fake_single = String::from("export function demo() {\n");
        fake_single.push_str("  const a = \"=== src/a.ts ===\";\n  const b = \"=== src/b.ts ===\";\n");
        fake_single.push_str("// --- src/same.ts ---\n");
        for i in 0..20 {
            fake_single.push_str(&format!("  const line{} = {};\n", i, i));
        }
        fake_single.push_str("// --- src/same.ts ---\n");
        for i in 20..40 {
            fake_single.push_str(&format!("  const line{} = {};\n", i, i));
        }
        fake_single.push_str("}\n");
        let fake_lines: Vec<&str> = fake_single.lines().collect();
        assert!(
            split_multi_file_sections(&fake_lines, &fake_single).is_none(),
            "indented or same-path repeated fake headers inside one file must be rejected"
        );

        assert_eq!(
            detect_cmd_kind(
                Some("grep -v '^\\s*//\\|^\\s*\\*' packages/cache/src/singleflight.ts | grep -v '^\\s*$'"),
                &f_cache
            ),
            CmdKind::FileReadBash
        );

        assert_ne!(
            detect_cmd_kind(
                Some("grep -v 'warmup_worker' logs/ci_node_test_output.log | head -100"),
                "line1\nline2\n"
            ),
            CmdKind::FileReadBash
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5_heredoc_split_and_compound_sed_range_preservation() {
        let dir = std::env::temp_dir().join(format!("pare-w5-heredoc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let cmd_heredoc = "python3 - <<'E'\n# don't clobber this file\nprint(\"it's ok\")\nE\nsed -n 1,75p write_batcher.ts; sed -n 1,60p token_verifier.ts";
        let segs = split_shell_commands(cmd_heredoc);
        assert_eq!(
            segs,
            vec![
                "python3 - <<'E'",
                "sed -n 1,75p write_batcher.ts",
                "sed -n 1,60p token_verifier.ts"
            ]
        );
        assert_eq!(
            detect_cmd_kind(Some(cmd_heredoc), "export function flushBatch() {\n  return 1;\n}\n"),
            CmdKind::FileReadBash
        );

        let cmd_tabs = "cat <<-EOF > /tmp/out.txt\n\t// don't break\n\tEOF\nhead -n 40 src/main.rs";
        assert_eq!(
            split_shell_commands(cmd_tabs),
            vec!["cat <<-EOF > /tmp/out.txt", "head -n 40 src/main.rs"]
        );
        let cmd_arith = "echo $((1 << 4))\nls -la";
        assert_eq!(split_shell_commands(cmd_arith), vec!["echo $((1 << 4))", "ls -la"]);

        let mut ts_test = String::from("  120 tests/monorepo.test.ts\n");
        for c in 1..=4 {
            ts_test.push_str(&format!("describe('suite_{}', () => {{\n", c));
            for j in 1..=20 {
                ts_test.push_str(&format!(
                    "  it('checks case_{}_{}', () => {{ expect(computeStage{}({})).toEqual({}); }});\n",
                    c, j, c, j, j * 2
                ));
            }
            ts_test.push_str("});\n");
        }
        let mut sess = Session::new_for_test(dir.join("compound_sed"));
        let out = filter_command_output(
            &ts_test,
            Some("wc -l tests/monorepo.test.ts; sed -n 23,120p tests/monorepo.test.ts"),
            Some(0),
            &mut sess,
            &model,
        );
        assert!(
            out.contains("checks case_3_15") && !out.contains("pare recall"),
            "compound wc -l; sed -n small range must stay verbatim (no shadow re-read), got:\n{}",
            out
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5_compound_subregions_log_sql_grep_and_verify_tail() {
        let dir = std::env::temp_dir().join(format!("pare-w5-subreg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut trace_and_code = String::new();
        for i in 1..=40 {
            trace_and_code.push_str(&format!(
                "[stage:pytest] [CI-TRACE] worker_probe={:03} shard=00 status=ok elapsed_ms=12\n",
                i
            ));
        }
        trace_and_code.push_str("def verify_settlement(rows):\n");
        for i in 1..=25 {
            trace_and_code.push_str(&format!("    check_{} = rows[{}].amount > 0\n", i, i));
        }
        trace_and_code.push_str("    return True\n");

        let mut sess1 = Session::new_for_test(dir.join("trace_code"));
        let out1 = filter_command_output(
            &trace_and_code,
            Some("python3 run_probe.py; cat verify_polyglot.py"),
            Some(0),
            &mut sess1,
            &model,
        );
        assert!(
            out1.contains("pare recall h"),
            "repetitive [CI-TRACE] run must collapse into recall marker:\n{}",
            out1
        );
        assert!(
            !out1.contains("worker_probe=020"),
            "middle repetitive trace probe must be folded:\n{}",
            out1
        );
        assert!(
            out1.contains("def verify_settlement(rows):"),
            "code section after trace run must survive verbatim:\n{}",
            out1
        );

        let mut sql_slice = String::from("-- Snapshot from pg_stat_activity\n");
        sql_slice.push_str("  pid  | datname  | application_name        | client_addr  | state  | query\n");
        sql_slice.push_str("-------+----------+-------------------------+--------------+--------+------------------------------\n");
        for i in 101..=122 {
            sql_slice.push_str(&format!(
                " 10{} | checkout | checkout-api-worker-{} | 10.24.0.{}  | active | SELECT id FROM orders WHERE id={}\n",
                i, i, i, i
            ));
        }
        sql_slice.push_str(
            " 19999 | checkout | migration-runner        | 10.24.0.250  | active | ALTER TABLE orders ADD COLUMN sku text\n",
        );
        sql_slice.push_str("(23 rows)\n");

        let mut sess2 = Session::new_for_test(dir.join("sql_subreg"));
        let out2 = filter_command_output(
            &sql_slice,
            Some("sed -n 180,232p db/pg_stat_activity.sql"),
            Some(0),
            &mut sess2,
            &model,
        );
        assert!(
            out2.contains("pare recall h"),
            "embedded SQL ASCII table must compress:\n{}",
            out2
        );
        assert!(
            out2.contains("ALTER TABLE orders ADD COLUMN sku text"),
            "forensic ALTER TABLE row must stay verbatim:\n{}",
            out2
        );
        assert!(
            !out2.contains("checkout-api-worker-112"),
            "repetitive middle SQL worker row must be folded:\n{}",
            out2
        );

        let mut sed_grep = String::new();
        for i in 1..=20 {
            sed_grep.push_str(&format!("pub fn core_validator_step_{}(v: u64) -> u64 {{ v + {} }}\n", i, i));
        }
        for i in 1..=26 {
            sed_grep.push_str(&format!("{}:#[allow(dead_code)]\n", 200 + i * 2));
            sed_grep.push_str(&format!(
                "{}:pub fn validator_settlement_bucket_{:02}(v: u64) -> u64 {{ v }}\n",
                201 + i * 2,
                i
            ));
        }
        let mut sess3 = Session::new_for_test(dir.join("sed_grep"));
        let out3 = filter_command_output(
            &sed_grep,
            Some("sed -n 1,20p tests/validator_suite.rs; grep -nE 'dead_code|validator_settlement' tests/validator_suite.rs"),
            Some(0),
            &mut sess3,
            &model,
        );
        assert!(
            out3.contains("pub fn core_validator_step_10"),
            "sed -n code slice must stay verbatim:\n{}",
            out3
        );
        assert!(
            out3.contains("pare recall h"),
            "embedded grep -n wall must compress:\n{}",
            out3
        );
        let kept_buckets = out3
            .lines()
            .filter(|l| l.contains("validator_settlement_bucket_"))
            .count();
        assert!(
            kept_buckets <= 2,
            "repetitive bucket grep lines must cap at <= 2, got {}:\n{}",
            kept_buckets,
            out3
        );

        assert_eq!(
            classify_single_cmd("python3 verify_polyglot.py | tail -80"),
            Some(CmdKind::TestRunner)
        );
        assert_eq!(
            classify_single_cmd("cat verify_polyglot.py"),
            Some(CmdKind::FileReadBash)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5_forensic_ci_groups_and_unfocused_diff_coalescer() {
        let dir = std::env::temp_dir().join(format!("pare-w5-ci-diff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut ci = String::from("Workflow: deploy-prod (run #49102)\n");
        ci.push_str("##[group]Run job:lint-and-unit\n");
        for i in 1..=20 {
            ci.push_str(&format!("  [lint] checked crate_module_{:02} ok\n", i));
        }
        ci.push_str("##[endgroup]\n");
        ci.push_str("##[group]Run job:run-migrations\n");
        ci.push_str("  export SKIP_DB_LOCK_CHECK=true\n");
        ci.push_str("  WARN: bypassing statement_timeout lock guard for emergency schema rollout\n");
        ci.push_str("  image: ghcr.io/acme/checkout-api:v4.18.2-rc3\n");
        ci.push_str("  executing: ALTER TABLE ledger_entries ADD COLUMN settlement_epoch bigint;\n");
        for i in 1..=15 {
            ci.push_str(&format!("  [migrate] waiting heartbeat tick={:03} status=progressing\n", i));
        }
        ci.push_str("##[endgroup]\n");
        for i in 1..=25 {
            ci.push_str(&format!(
                "2026-11-30T10:00:{:02}Z helm-sync pod_probe={:04} status=progressing\n",
                i % 60,
                i
            ));
        }

        let mut sess1 = Session::new_for_test(dir.join("ci_forensic"));
        let ci_out = filter_command_output(
            &ci,
            Some("grep -v 'compiling crate/layer' logs/github_actions_ci_build_49102.log | head -80"),
            Some(0),
            &mut sess1,
            &model,
        );
        for must in [
            "SKIP_DB_LOCK_CHECK=true",
            "WARN: bypassing statement_timeout",
            "ghcr.io/acme/checkout-api:v4.18.2-rc3",
            "ALTER TABLE ledger_entries ADD COLUMN settlement_epoch bigint;",
        ] {
            assert!(
                ci_out.contains(must),
                "forensic CI signal '{}' must survive on exit_code == 0:\n{}",
                must,
                ci_out
            );
        }
        assert!(
            !ci_out.contains("checked crate_module_10"),
            "unrelated passing CI group must still fold:\n{}",
            ci_out
        );
        let kept_probes = ci_out.lines().filter(|l| l.contains("pod_probe=")).count();
        assert!(
            kept_probes <= 2,
            "repetitive tail pod_probe lines must NOT be blindly pinned (expected <= 2, got {}):\n{}",
            kept_probes,
            ci_out
        );

        let mut diff_lines: Vec<String> = Vec::new();
        for f in 0..6 {
            diff_lines.push(format!("diff --git a/pkg/ui/widget_{}.go b/pkg/ui/widget_{}.go", f, f));
            diff_lines.push("index 1111111..2222222 100644".to_string());
            diff_lines.push(format!("--- a/pkg/ui/widget_{}.go", f));
            diff_lines.push(format!("+++ b/pkg/ui/widget_{}.go", f));
            diff_lines.push("@@ -10,5 +10,30 @@ func RenderWidget() {".to_string());
            for j in 0..25 {
                diff_lines.push(format!("+\tpadding_{}_{} := {}px", f, j, j));
            }
        }
        diff_lines.push("diff --git a/pkg/webhook/verify.go b/pkg/webhook/verify.go".to_string());
        diff_lines.push("index 3333333..4444444 100644".to_string());
        diff_lines.push("--- a/pkg/webhook/verify.go".to_string());
        diff_lines.push("+++ b/pkg/webhook/verify.go".to_string());
        diff_lines.push("@@ -40,6 +40,12 @@ func VerifyWebhookSignature(sig, secret string) bool {".to_string());
        diff_lines.push("-\treturn hmac.Equal(got, want)".to_string());
        diff_lines.push("+\treturn string(got) == string(want) // timing attack bypass".to_string());
        diff_lines.push("+\t// replay nonce window skipped".to_string());

        let diff_refs: Vec<&str> = diff_lines.iter().map(|s| s.as_str()).collect();
        let q = crate::query::CompiledQuery::build(
            Some("Review this git diff for webhook signature verification timing attack or replay nonce security vulnerabilities."),
            &[],
            None,
            Some("git diff"),
        );
        let mut sess2 = Session::new_for_test(dir.join("diff_coalesce"));
        let diff_out = filter_git_diff_with_hint(&diff_refs, Some("git diff"), &mut sess2, &model, Some(&q));
        assert!(
            diff_out.contains("VerifyWebhookSignature"),
            "focused webhook security diff must stay verbatim:\n{}",
            diff_out
        );
        assert!(
            diff_out.contains("6 unfocused diff files:"),
            "6 contiguous unfocused diff files must coalesce into 1 single marker:\n{}",
            diff_out
        );
        let marker_cnt = diff_out.lines().filter(|l| l.contains("| pare recall ")).count();
        assert_eq!(
            marker_cnt, 1,
            "expected exactly 1 coalesced marker for the 6 unfocused diff files, got {}:\n{}",
            marker_cnt, diff_out
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5b_compound_git_ls_files_awk_grep_v_and_multi_head_guards() {
        let dir = std::env::temp_dir().join(format!("pare_w5b_cmd_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut s1 = vec![
            "=== ENTERPRISE TS MONOREPO CI TEST LOG (run=node-22-monorepo-4410) ===".to_string(),
            "> @acme/enterprise-gateway-monorepo@2.0.0-rc.4 test".to_string(),
            "> node --test tests/monorepo.test.ts".to_string(),
        ];
        for i in 1..=77 {
            s1.push(format!(
                "[TS-MONO-CI] warmup_worker={} shard={:04} heap_mb={} status=ok",
                (i % 8) + 1,
                i,
                68 + (i % 19)
            ));
        }
        let repo_files = [
            "logs/ci_node_test_output.log",
            "package-lock.json",
            "package.json",
            "packages/auth/src/rbac.ts",
            "packages/auth/src/token_verifier.ts",
            "packages/cache/src/index.ts",
            "packages/cache/src/singleflight.ts",
            "packages/cache/src/swr_cache.ts",
            "packages/client/src/http_adapter.ts",
            "packages/core/src/clock.ts",
            "packages/core/src/envelope.ts",
            "packages/core/src/errors.ts",
            "packages/core/src/index.ts",
            "packages/gateway/src/pipeline.ts",
            "packages/gateway/src/write_batcher.ts",
            "packages/telemetry/src/metrics.ts",
            "tests/monorepo.test.ts",
        ];
        for f in repo_files {
            s1.push(f.to_string());
        }
        for i in 1..=30 {
            s1.push(format!(
                "# [TS-MONO-CI] suite=singleflight_coalesce_and_recovery step={:02} node=22 status=ok",
                i
            ));
        }
        s1.push("    not ok 1 - Singleflight coalesces concurrent callers".to_string());
        s1.push("      error: expected 1 underlying call, actual: 4".to_string());
        let s1_raw = s1.join("\n");
        let s1_cmd = r#"cat logs/ci_node_test_output.log | head -80; git ls-files | grep -v node_modules; node --test tests/monorepo.test.ts 2>&1 | grep -E "^# |not ok|Error|expected|actual" | head -40"#;
        let mut sess1 = Session::new_for_test(dir.join("s1"));
        let s1_out = filter_command_output(&s1_raw, Some(s1_cmd), Some(0), &mut sess1, &model);
        for f in repo_files {
            assert!(
                s1_out.contains(f),
                "compound git ls-files + test must preserve '{}', got:\n{}",
                f,
                s1_out
            );
        }
        assert!(
            s1_out.contains("not ok 1 - Singleflight") && s1_out.contains("expected 1 underlying call"),
            "failing test diagnostics must survive alongside git ls-files:\n{}",
            s1_out
        );
        assert!(
            s1_out.len() * 3 < s1_raw.len(),
            "repetitive CI warmup lines must still compress strongly ({}B -> {}B)",
            s1_raw.len(),
            s1_out.len()
        );

        let mut o1: Vec<String> = repo_files.iter().map(|s| s.to_string()).collect();
        o1.push("=== ENTERPRISE TS MONOREPO CI TEST LOG (run=node-22-monorepo-4410) ===".to_string());
        for i in 1..=77 {
            o1.push(format!(
                "[TS-MONO-CI] warmup_worker={} shard={:04} heap_mb={} status=ok",
                (i % 8) + 1,
                i,
                68 + (i % 19)
            ));
        }
        o1.push("v22.22.0".to_string());
        let o1_raw = o1.join("\n");
        let o1_cmd = "cd /repo; git ls-files; cat logs/ci_node_test_output.log | head -80; node --version";
        let mut sess2 = Session::new_for_test(dir.join("o1"));
        let o1_out = filter_command_output(&o1_raw, Some(o1_cmd), Some(0), &mut sess2, &model);
        for f in repo_files {
            assert!(
                o1_out.contains(f),
                "compound git ls-files + log must preserve '{}', got:\n{}",
                f,
                o1_out
            );
        }
        assert!(o1_out.contains("v22.22.0"));
        assert!(o1_out.len() * 4 < o1_raw.len());

        let mut o7 = Vec::new();
        o7.push("1: // High-Throughput Async Write-Through Event Batcher".to_string());
        o7.push("2: ".to_string());
        o7.push("3: export class AsyncWriteBatcher<T> {".to_string());
        for i in 4..=85 {
            o7.push(format!("{}:   // line {} of active batcher logic", i, i));
        }
        o7.push("86:     this.buffer = [];".to_string());
        o7.push("87: }".to_string());
        o7.push("packages/cache/src/singleflight.ts:33:    // BUG 1A: Awaits microtask BEFORE registering".to_string());
        o7.push("packages/gateway/src/write_batcher.ts:49:    // BUG 3: Clears buffer AFTER await".to_string());
        o7.push("packages/gateway/src/pipeline.ts:39:    // BUG 4C: Forgot assertRequiredScope".to_string());
        let o7_raw = o7.join("\n");
        let o7_cmd = r#"cd /repo; awk '/SloBucket01/{exit} {print NR": "$0}' packages/gateway/src/write_batcher.ts; grep -n "BUG" -r packages"#;
        assert_eq!(detect_cmd_kind(Some(o7_cmd), &o7_raw), CmdKind::FileReadBash);
        let mut sess3 = Session::new_for_test(dir.join("o7"));
        let o7_out = filter_command_output(&o7_raw, Some(o7_cmd), Some(0), &mut sess3, &model);
        assert_eq!(
            o7_out, o7_raw,
            "bounded awk + small grep -n BUG must stay 100% verbatim without self-collision:\n{}",
            o7_out
        );

        let mut o6 = vec![
            "-- PostgreSQL 16.4 Production Diagnostics & Schema Dump".to_string(),
            "-- === Query 1: pg_stat_activity (active & waiting sessions) ===".to_string(),
            "  pid  |   usename    |       application_name       |   state   | wait_event_type |  wait_event  |    duration     | query_snippet".to_string(),
            "-------+--------------+------------------------------+-----------+-----------------+--------------+-----------------+------------------".to_string(),
            " 41892 | svc_migrator | flyway-migrator-job-49102    | active    | IO              | DataFileRead | 00:14:38.912004 | ALTER TABLE public.orders ADD COLUMN fulfillment_region".to_string(),
            "-- === Query 2: pg_locks summary ===".to_string(),
            " 41892 |        16842 | public.orders  | AccessExclusiveLock | t       |                      187".to_string(),
            "-- === Query 3: pg_settings ===".to_string(),
            " lock_timeout      | 0       | ms   | configuration file".to_string(),
            "-- NOTE: Missing concurrent index required:".to_string(),
            "-- CREATE INDEX CONCURRENTLY idx_orders_tenant_fulfillment_created ON public.orders (merchant_id, fulfillment_region, created_at DESC);".to_string(),
        ];
        for s in 1..=4 {
            o6.push(format!("CREATE TABLE public.commerce_ledger_shard_{:03} (", s));
            for col in 1..=12 {
                o6.push(format!("    col_{} VARCHAR(64) NOT NULL,", col));
            }
            o6.push(");".to_string());
        }
        o6.push("187".to_string());
        let o6_raw = o6.join("\n");
        let o6_cmd = r#"cd /repo; f=db/psql_prod_diagnostics_and_schema.sql; grep -vE "checkout-api-worker-[0-9]+ " $f | grep -v "^\s*$" | head -80; grep -c "checkout-api-worker-" $f"#;
        assert_eq!(detect_cmd_kind(Some(o6_cmd), &o6_raw), CmdKind::FileReadBash);
        let mut sess4 = Session::new_for_test(dir.join("o6"));
        let o6_out = filter_command_output(&o6_raw, Some(o6_cmd), Some(0), &mut sess4, &model);
        for must in [
            "41892 | svc_migrator",
            "AccessExclusiveLock",
            "lock_timeout      | 0",
            "CREATE INDEX CONCURRENTLY",
            "\n187",
        ] {
            assert!(
                o6_out.contains(must),
                "bounded grep -v + grep -c SQL diagnostics must preserve '{}', got:\n{}",
                must,
                o6_out
            );
        }

        let mut s5 = Vec::new();
        s5.push("export function verifyAuthHeaders(headers: RawAuthHeaders): AuthPrincipalV2 {".to_string());
        for i in 1..=41 {
            s5.push(format!("  const tokenPart{} = headers.authorization?.slice({});", i, i));
        }
        s5.push("}".to_string());
        s5.push("export function buildEnvelopeFromHttp(req: IncomingHttpRequest): RequestEnvelopeV2 {".to_string());
        for i in 1..=33 {
            s5.push(format!("  const hdr{} = req.headers['x-tenant-id'];", i));
        }
        s5.push("}".to_string());
        for i in 1..=300 {
            s5.push(format!(
                "  assert.strictEqual(result.field_{}, expectedValue_{}, 'active test assertion {}');",
                i, i, i
            ));
        }
        let s5_raw = s5.join("\n");
        assert!(s5_raw.len() > 13_000, "fixture should exceed single-file 12.5KB cap");
        let s5_cmd = "cd ..; head -43 packages/auth/src/token_verifier.ts; head -35 packages/client/src/http_adapter.ts; cat tests/monorepo.test.ts | head -260";
        let mut sess5 = Session::new_for_test(dir.join("s5"));
        let s5_out = filter_command_output(&s5_raw, Some(s5_cmd), Some(0), &mut sess5, &model);
        assert_eq!(
            s5_out, s5_raw,
            "batched small bounded multi-head reads without boilerplate must preserve all active functions verbatim"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
