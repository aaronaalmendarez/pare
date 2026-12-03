use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::Command;
use std::time::SystemTime;

use crate::cmd_filter::filter_command_output;
use crate::code_fold::filter_file_read_with_range_and_query;
use crate::json::{self, Json};
use crate::model::SalienceModel;
use crate::search_filter::filter_search_output;
use crate::session::Session;

fn session_meta_mtime(dir: &Path) -> Option<SystemTime> {
    fs::metadata(dir.join("meta.bin"))
        .or_else(|_| fs::metadata(dir.join("meta.tsv")))
        .and_then(|m| m.modified())
        .ok()
}

fn ensure_session_fresh(
    session_id: &str,
    sess: &mut Session,
    last_mtime: &mut Option<SystemTime>,
) {
    let cur_mtime = session_meta_mtime(&sess.dir);
    if cur_mtime != *last_mtime {
        *sess = Session::load(session_id);
        *last_mtime = cur_mtime;
    }
}

#[cold]
#[inline(never)]
pub fn run_mcp_server(session_id: &str) {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = io::BufWriter::with_capacity(32768, stdout.lock());
    let model = SalienceModel::load_embedded();

    let mut sess = Session::load(session_id);
    let mut last_mtime = session_meta_mtime(&sess.dir);
    let mut line = String::with_capacity(4096);

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match json::parse(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

        if id.is_none() {
            continue;
        }
        let req_id = id.unwrap();

        let resp = match method {
            "initialize" => handle_initialize(req_id),
            "tools/list" => handle_tools_list(req_id),
            "tools/call" => {
                handle_tools_call(req_id, &req, session_id, &mut sess, &mut last_mtime, &model)
            }
            "ping" => ok_response(req_id, Json::Obj(Vec::new())),
            _ => err_response(req_id, -32601, &format!("Method not found: {}", method)),
        };

        let encoded = resp.to_string_compact();
        let _ = out.write_all(encoded.as_bytes());
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }
}

fn ok_response(id: Json, result: Json) -> Json {
    Json::Obj(vec![
        ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
        ("id".to_string(), id),
        ("result".to_string(), result),
    ])
}

fn err_response(id: Json, code: i64, msg: &str) -> Json {
    let e = vec![
        ("code".to_string(), Json::Num(code.to_string())),
        ("message".to_string(), Json::Str(msg.to_string())),
    ];
    Json::Obj(vec![
        ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
        ("id".to_string(), id),
        ("error".to_string(), Json::Obj(e)),
    ])
}

fn handle_initialize(id: Json) -> Json {
    let info = vec![
        ("name".to_string(), Json::Str("pare".to_string())),
        (
            "version".to_string(),
            Json::Str(env!("CARGO_PKG_VERSION").to_string()),
        ),
    ];

    let caps = vec![("tools".to_string(), Json::Obj(Vec::new()))];

    let res = vec![
        (
            "protocolVersion".to_string(),
            Json::Str("2024-11-05".to_string()),
        ),
        ("capabilities".to_string(), Json::Obj(caps)),
        ("serverInfo".to_string(), Json::Obj(info)),
    ];
    ok_response(id, Json::Obj(res))
}

fn tool_def(name: &str, desc: &str, props: &[(&str, &str, &str)], required: &[&str]) -> Json {
    let mut pmap = Vec::with_capacity(props.len());
    for (pname, ptype, pdesc) in props {
        let p = vec![
            ("type".to_string(), Json::Str((*ptype).to_string())),
            ("description".to_string(), Json::Str((*pdesc).to_string())),
        ];
        pmap.push(((*pname).to_string(), Json::Obj(p)));
    }
    let schema = vec![
        ("type".to_string(), Json::Str("object".to_string())),
        ("properties".to_string(), Json::Obj(pmap)),
        (
            "required".to_string(),
            Json::Arr(required.iter().map(|s| Json::Str((*s).to_string())).collect()),
        ),
    ];

    Json::Obj(vec![
        ("name".to_string(), Json::Str(name.to_string())),
        ("description".to_string(), Json::Str(desc.to_string())),
        ("inputSchema".to_string(), Json::Obj(schema)),
    ])
}

#[cold]
#[inline(never)]
fn handle_tools_list(id: Json) -> Json {
    let tools = vec![
        tool_def(
            "pare_read",
            "Read a file with focus-aware structural folding and cross-turn delta deduplication. Folded blocks include 1-step recall handles.",
            &[
                ("path", "string", "Path to the file to read"),
                ("focus", "string", "Optional comma-separated symbols/keywords you are focused on"),
                ("start_line", "integer", "Optional 1-based start line"),
                ("end_line", "integer", "Optional 1-based end line"),
            ],
            &["path"],
        ),
        tool_def(
            "pare_search",
            "Search code (ripgrep/grep) with vendor/lockfile noise folding and verbatim matches.",
            &[
                ("pattern", "string", "Search pattern"),
                ("path", "string", "Optional directory or file path (defaults to .)"),
            ],
            &["pattern"],
        ),
        tool_def(
            "pare_run",
            "Execute a shell command and filter noisy output while preserving all errors, warnings, and failures verbatim.",
            &[
                ("command", "string", "Shell command to run"),
                ("cwd", "string", "Optional working directory"),
            ],
            &["command"],
        ),
        tool_def(
            "pare_get",
            "Retrieve the exact hidden lines for a pare recall handle (e.g. 'h001' or 'h001:1-40').",
            &[("handle", "string", "Recall handle (e.g. h001 or h001:10-50)")],
            &["handle"],
        ),
    ];

    ok_response(
        id,
        Json::Obj(vec![("tools".to_string(), Json::Arr(tools))]),
    )
}

fn text_result(id: Json, text: String, is_error: bool) -> Json {
    let item = vec![
        ("type".to_string(), Json::Str("text".to_string())),
        ("text".to_string(), Json::Str(text)),
    ];
    let mut res = vec![("content".to_string(), Json::Arr(vec![Json::Obj(item)]))];
    if is_error {
        res.push(("isError".to_string(), Json::Bool(true)));
    }
    ok_response(id, Json::Obj(res))
}

fn handle_tools_call(
    id: Json,
    req: &Json,
    session_id: &str,
    sess: &mut Session,
    last_mtime: &mut Option<SystemTime>,
    model: &SalienceModel,
) -> Json {
    let params = match req.get("params") {
        Some(p) => p,
        None => return err_response(id, -32602, "missing params"),
    };
    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = params.get("arguments");

    match name {
        "pare_get" => {
            let handle = args
                .and_then(|a| a.get("handle"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match Session::get_blob(Some(session_id), handle) {
                Ok(text) => {
                    sess.stats.recalls += 1;
                    *last_mtime = session_meta_mtime(&sess.dir);
                    text_result(id, text, false)
                }
                Err(e) => text_result(id, e, true),
            }
        }
        "pare_read" => {
            let path = args
                .and_then(|a| a.get("path"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let focus = args
                .and_then(|a| a.get("focus"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let start_line = args
                .and_then(|a| a.get("start_line"))
                .and_then(|v| v.as_i64())
                .map(|v| v.max(1) as usize);
            let end_line = args
                .and_then(|a| a.get("end_line"))
                .and_then(|v| v.as_i64())
                .map(|v| v.max(1) as usize);

            let raw_bytes = match fs::read(path) {
                Ok(b) => b,
                Err(e) => return text_result(id, format!("Error reading {}: {}", path, e), true),
            };
            if let Some(summary) = crate::code_fold::detect_binary_file_summary(path, &raw_bytes) {
                return text_result(id, summary, false);
            }
            let raw = String::from_utf8(raw_bytes)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            let sliced = slice_numbered(&raw, start_line, end_line);
            ensure_session_fresh(session_id, sess, last_mtime);
            sess.advance_turn();
            if !focus.is_empty() {
                sess.boost_focus_from_text(focus, 2.0);
            }
            let explicit_limit = match (start_line, end_line) {
                (Some(sv), Some(ev)) if ev >= sv => Some(ev.saturating_sub(sv).saturating_add(1)),
                (None, Some(ev)) if ev >= 1 => Some(ev),
                _ => None,
            };
            let out = filter_file_read_with_range_and_query(
                &sliced,
                Some(path),
                start_line,
                explicit_limit,
                sess,
                model,
                None,
            );
            sess.stats.raw_bytes += sliced.len() as u64;
            sess.stats.out_bytes += out.len() as u64;
            sess.stats.calls += 1;
            sess.save();
            *last_mtime = session_meta_mtime(&sess.dir);
            text_result(id, out, false)
        }
        "pare_search" => {
            let pattern = args
                .and_then(|a| a.get("pattern"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let path = args
                .and_then(|a| a.get("path"))
                .and_then(|v| v.as_str())
                .unwrap_or(".");
            let output = run_search_cmd(pattern, path);
            ensure_session_fresh(session_id, sess, last_mtime);
            sess.advance_turn();
            sess.boost_focus_from_text(pattern, 2.2);
            let mut cmd_hint = String::with_capacity(pattern.len() + 6);
            cmd_hint.push_str("rg ");
            if !pattern.contains('\'') {
                cmd_hint.push('\'');
                cmd_hint.push_str(pattern);
                cmd_hint.push('\'');
            } else {
                cmd_hint.push_str(pattern);
            }
            let out = filter_search_output(&output, Some(&cmd_hint), sess, model);
            sess.stats.raw_bytes += output.len() as u64;
            sess.stats.out_bytes += out.len() as u64;
            sess.stats.calls += 1;
            sess.save();
            *last_mtime = session_meta_mtime(&sess.dir);
            text_result(id, out, false)
        }
        "pare_run" => {
            let cmd = args
                .and_then(|a| a.get("command"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let cwd = args.and_then(|a| a.get("cwd")).and_then(|v| v.as_str());
            let (combined, exit_code) = run_shell_cmd(cmd, cwd);
            ensure_session_fresh(session_id, sess, last_mtime);
            sess.advance_turn();
            let mut out = filter_command_output(&combined, Some(cmd), Some(exit_code), sess, model);
            if exit_code != 0 {
                out.push_str("\n[exit code: ");
                push_i32(&mut out, exit_code);
                out.push(']');
            }
            sess.stats.raw_bytes += combined.len() as u64;
            sess.stats.out_bytes += out.len() as u64;
            sess.stats.calls += 1;
            sess.save();
            *last_mtime = session_meta_mtime(&sess.dir);
            text_result(id, out, exit_code != 0)
        }
        _ => err_response(id, -32602, &format!("Unknown tool: {}", name)),
    }
}

#[inline]
fn push_usize(out: &mut String, mut n: usize) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    for &b in &buf[i..] {
        out.push(b as char);
    }
}

#[inline]
fn push_i32(out: &mut String, n: i32) {
    if n < 0 {
        out.push('-');
    }
    push_usize(out, n.unsigned_abs() as usize);
}

pub fn slice_numbered(raw: &str, start_line: Option<usize>, end_line: Option<usize>) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let s = start_line.unwrap_or(1).max(1);
    let e = end_line.unwrap_or(usize::MAX);
    if s > e {
        return String::new();
    }
    let est_cap = if start_line.is_none() && end_line.is_none() {
        raw.len().saturating_add((raw.len() / 16).max(64))
    } else {
        let span = e.saturating_sub(s).saturating_add(1).min(4096);
        span.saturating_mul(48)
            .min(raw.len().saturating_add(span.saturating_mul(8)))
    };
    let mut out = String::with_capacity(est_cap);
    let mut first = true;
    for (idx, line) in raw.lines().enumerate() {
        let lno = idx + 1;
        if lno < s {
            continue;
        }
        if lno > e {
            break;
        }
        if !first {
            out.push('\n');
        }
        first = false;
        push_usize(&mut out, lno);
        out.push_str(": ");
        out.push_str(line);
    }
    out
}

pub fn run_search_cmd(pattern: &str, path: &str) -> String {
    let try_rg = Command::new("rg")
        .args(["-n", "--no-heading", "--color=never", "--", pattern, path])
        .output();
    if let Ok(o) = try_rg {
        let mut s = String::from_utf8_lossy(&o.stdout).to_string();
        if !o.stderr.is_empty() {
            if !s.is_empty() {
                s.push('\n');
            }
            s.push_str(&String::from_utf8_lossy(&o.stderr));
        }
        return s;
    }

    let try_grep = Command::new("grep")
        .args(["-rn", "--", pattern, path])
        .output();
    match try_grep {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            if !o.stderr.is_empty() {
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(&String::from_utf8_lossy(&o.stderr));
            }
            s
        }
        Err(e) => format!("Search error: {}", e),
    }
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 byte 0x{:02x}", b)),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i] as u32;
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if i + 1 < bytes.len() { TABLE[((triple >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if i + 2 < bytes.len() { TABLE[(triple & 0x3F) as usize] as char } else { '=' });
        i += 3;
    }
    out
}

pub fn decode_pwsh_cmd_b64(b64: &str) -> Result<(String, String), String> {
    let raw = decode_base64(b64)?;

    let is_utf16le = raw.len() >= 2
        && raw.len() % 2 == 0
        && raw.chunks_exact(2).take(16).filter(|c| c[1] == 0).count() * 2
            >= raw.chunks_exact(2).take(16).count();
    if is_utf16le {
        let u16s: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let text = String::from_utf16_lossy(&u16s);
        let clean_b64 = encode_base64(&raw);
        Ok((text, clean_b64))
    } else {
        let text = String::from_utf8(raw).map_err(|e| format!("invalid utf8 in --cmd-b64: {}", e))?;
        let mut utf16_bytes = Vec::with_capacity(text.len() * 2);
        for cu in text.encode_utf16() {
            utf16_bytes.extend_from_slice(&cu.to_le_bytes());
        }
        Ok((text, encode_base64(&utf16_bytes)))
    }
}

pub fn run_shell_cmd(cmd: &str, cwd: Option<&str>) -> (String, i32) {
    run_shell_cmd_with(cmd, cwd, None, None)
}

#[cfg(windows)]
fn find_git_bash() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("CLAUDE_CODE_GIT_BASH_PATH") {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for cand in [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
    ] {
        let pb = std::path::PathBuf::from(cand);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

pub fn run_shell_cmd_with(
    cmd: &str,
    cwd: Option<&str>,
    shell: Option<&str>,
    pwsh_encoded_b64: Option<&str>,
) -> (String, i32) {
    let build_cmd = |shell_kind: Option<&str>| -> Command {
        match shell_kind.map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("bash") | Some("git-bash") => {
                #[cfg(windows)]
                let mut c = if let Some(gb) = find_git_bash() {
                    Command::new(gb)
                } else {
                    Command::new("bash")
                };
                #[cfg(not(windows))]
                let mut c = Command::new("bash");
                c.args(["-c", cmd]);
                c
            }
            Some("sh") => {
                let mut c = Command::new("sh");
                c.args(["-c", cmd]);
                c
            }
            Some("pwsh") | Some("powershell") => {
                let bin = if shell_kind.map(|s| s.eq_ignore_ascii_case("powershell")).unwrap_or(false) {
                    "powershell"
                } else {
                    "pwsh"
                };
                let mut c = Command::new(bin);
                if let Some(enc) = pwsh_encoded_b64 {
                    c.args(["-NoProfile", "-NonInteractive", "-EncodedCommand", enc]);
                } else {
                    c.args(["-NoProfile", "-NonInteractive", "-Command", cmd]);
                }
                c
            }
            Some("cmd") => {
                let mut c = Command::new("cmd");
                c.args(["/C", cmd]);
                c
            }
            _ => {
                #[cfg(windows)]
                {
                    let mut c = Command::new("cmd");
                    c.args(["/C", cmd]);
                    c
                }
                #[cfg(not(windows))]
                {
                    let mut c = Command::new("sh");
                    c.args(["-c", cmd]);
                    c
                }
            }
        }
    };

    let mut c = build_cmd(shell);
    if let Some(dir) = cwd {
        c.current_dir(dir);
    }
    match c.output() {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            let err = String::from_utf8_lossy(&o.stderr);
            if !err.is_empty() {
                if !s.is_empty() && !s.ends_with('\n') {
                    s.push('\n');
                }
                s.push_str(&err);
            }
            (s, o.status.code().unwrap_or(1))
        }
        Err(e) => {

            if shell.map(|s| s.eq_ignore_ascii_case("pwsh")).unwrap_or(false) {
                let mut fb = build_cmd(Some("powershell"));
                if let Some(dir) = cwd {
                    fb.current_dir(dir);
                }
                if let Ok(o) = fb.output() {
                    let mut s = String::from_utf8_lossy(&o.stdout).to_string();
                    let err = String::from_utf8_lossy(&o.stderr);
                    if !err.is_empty() {
                        if !s.is_empty() && !s.ends_with('\n') {
                            s.push('\n');
                        }
                        s.push_str(&err);
                    }
                    return (s, o.status.code().unwrap_or(1));
                }
            }
            (format!("Execution error: {}", e), 127)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slice_numbered_parity() {
        assert_eq!(slice_numbered("", None, None), "");
        assert_eq!(slice_numbered("a\nb\nc\n", None, None), "1: a\n2: b\n3: c");
        assert_eq!(slice_numbered("a\nb\nc", Some(2), Some(2)), "2: b");
        assert_eq!(slice_numbered("a\nb\nc", Some(0), Some(1)), "1: a");
        assert_eq!(slice_numbered("a\nb", Some(5), Some(10)), "");
        assert_eq!(slice_numbered("a\r\nb\r\n", Some(1), Some(2)), "1: a\n2: b");
    }
}
