mod cmd_filter;
mod code_fold;
mod delta;
mod hooks;
mod json;
mod log_cluster;
mod mcp;
mod model;
mod proxy;
mod query;
mod search_filter;
mod session;
mod shield;
mod viterbi;

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process;

use cmd_filter::{filter_command_output, filter_command_output_with_query};
use code_fold::{
    detect_gutter_kind, filter_file_read_with_range_and_query, GutterKind,
};
use model::SalienceModel;
use query::{is_exhaustive_or_bare_query, CompiledQuery};
use search_filter::{filter_search_output, filter_search_output_with_query};
use session::Session;

fn print_usage() {
    eprintln!(
        "pare {}: fast, instant-recall token filter & cache-safe API proxy for AI coding agents

USAGE:
  pare filter [--kind auto|cmd|command|read|file_read|search] [--cmd STR] [--path FILE] [--range S:E] [--exit-code RC] [--session ID] [--focus SYM,...] [--context TEXT] [--raw]
  pare run    [--session ID] [--focus SYM,...] [--shell bash|pwsh|sh|cmd] [--cmd-b64 B64] [--raw] -- <command...>
  pare read   [--session ID] [--focus SYM,...] [--lines START:END] [--context TEXT] [--raw] <file>
  pare search [--session ID] [--focus SYM,...] [--raw] <pattern> [path]
  pare focus  [--session ID] [--path FILE] [--sym S1,S2]
  pare recall [--session ID] <handle>[:start-end]   (alias: pare get; supports h<N> & proxy p<N>)
  pare stats  [--session ID]
  pare proxy  [OPTIONS]                             (run 'pare proxy --help' for full flags)
  pare mcp    [--session ID]
  pare hook   <claude|antigravity>
  pare init   <claude|codex|opencode|cursor> [dir]",
        env!("CARGO_PKG_VERSION")
    );
}

fn has_help_flag(args: &[String], value_flags: &[&str], stop_at_positional: bool) -> bool {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "-h" || a == "--help" {
            return true;
        }
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if stop_at_positional && !a.starts_with('-') {
            break;
        }
        i += 1;
    }
    false
}

fn subcommand_help_text(subcmd: &str, args: &[String]) -> Option<&'static str> {
    match subcmd {
        "filter" => {
            if has_help_flag(
                args,
                &[
                    "--kind",
                    "--cmd",
                    "--path",
                    "--range",
                    "--exit-code",
                    "--session",
                    "--focus",
                    "--context",
                ],
                false,
            ) {
                Some(
                    "Usage: pare filter [OPTIONS] < stdin

Filter tool output from stdin with lossless recall handles.

OPTIONS:
  --kind MODE      auto | cmd | command | read | file_read | search (default: auto)
  --cmd STR        Source command hint for command/search filtering
  --path FILE      Source file path hint for file_read filtering
  --range S:E      Line range hint (e.g. 1:200)
  --exit-code RC   Command exit code hint
  --session ID     Session namespace (env: PARE_SESSION; default: default)
  --focus SYM,...  Comma-separated focus symbols to preserve
  --context TEXT   User/task query context for relevance scoring
  --raw            Bypass compression (or set PARE_RAW=1)
  -h, --help       Show this help",
                )
            } else {
                None
            }
        }
        "run" => {
            if has_help_flag(args, &["--session", "--focus", "--shell", "--cmd-b64"], true) {
                Some(
                    "Usage: pare run [OPTIONS] -- <command...>

Execute a shell command and filter its output with lossless recall handles.

OPTIONS:
  --session ID      Session namespace (env: PARE_SESSION; default: default)
  --focus SYM,...   Comma-separated focus symbols to preserve
  --shell SHELL     Shell executable: bash | pwsh | sh | cmd
  --cmd-b64 B64     Base64-encoded command payload
  --raw             Bypass compression (or set PARE_RAW=1)
  -h, --help        Show this help",
                )
            } else {
                None
            }
        }
        "read" => {
            if has_help_flag(args, &["--session", "--focus", "--lines", "--context"], false) {
                Some(
                    "Usage: pare read [OPTIONS] <file>

Read and filter a source file with lossless recall handles.

OPTIONS:
  --session ID      Session namespace (env: PARE_SESSION; default: default)
  --focus SYM,...   Comma-separated focus symbols to preserve
  --lines START:END Line range to read (e.g. 1:200)
  --context TEXT    User/task query context for relevance scoring
  --raw             Bypass compression (or set PARE_RAW=1)
  -h, --help        Show this help",
                )
            } else {
                None
            }
        }
        "search" => {
            if has_help_flag(args, &["--session", "--focus"], false) {
                Some(
                    "Usage: pare search [OPTIONS] <pattern> [path]

Search files and filter matches with lossless recall handles.

OPTIONS:
  --session ID      Session namespace (env: PARE_SESSION; default: default)
  --focus SYM,...   Comma-separated focus symbols to preserve
  --raw             Bypass compression (or set PARE_RAW=1)
  -h, --help        Show this help",
                )
            } else {
                None
            }
        }
        "focus" => {
            if has_help_flag(args, &["--session", "--path", "--sym", "--focus"], false) {
                Some(
                    "Usage: pare focus [--session ID] [--path FILE] [--sym S1,S2]

Register edited files and symbols into session focus for downstream filtering.

OPTIONS:
  --session ID      Session namespace (env: PARE_SESSION; default: default)
  --path FILE       File path to index and boost in session focus
  --sym S1,S2       Comma-separated symbol names to boost
  --focus SYM,...   Alias for --sym
  -h, --help        Show this help",
                )
            } else {
                None
            }
        }
        "get" | "recall" => {
            if has_help_flag(args, &["--session"], false) {
                Some(
                    "Usage: pare recall [--session ID] <handle>[:start-end]
Alias: pare get

Recall folded content losslessly by handle.
Supports CLI handles (h<N>) and proxy handles (p<N>, using PARE_PROXY_SESSION or --session).

OPTIONS:
  --session ID   Session namespace (env: PARE_SESSION / PARE_PROXY_SESSION; default: default)
  -h, --help     Show this help",
                )
            } else {
                None
            }
        }
        "stats" | "gain" => {
            if has_help_flag(args, &["--session"], false) {
                Some(
                    "Usage: pare stats [--session ID]
Alias: pare gain

Show cumulative byte-savings and recall stats for a session.

OPTIONS:
  --session ID   Session namespace (env: PARE_SESSION; default: default)
  -h, --help     Show this help",
                )
            } else {
                None
            }
        }
        "mcp" => {
            if has_help_flag(args, &["--session"], false) {
                Some(
                    "Usage: pare mcp [--session ID]

Run pare as a JSON-RPC stdio MCP server (pare_run, pare_read, pare_search, pare_get).

OPTIONS:
  --session ID   Session namespace (default: mcp)
  -h, --help     Show this help",
                )
            } else {
                None
            }
        }
        "hook" => {
            if has_help_flag(args, &[], false) {
                Some(
                    "Usage: pare hook <claude|antigravity>

Handle native harness PreToolUse/PostToolUse hook JSON on stdin.

TARGETS:
  claude       Claude Code hook handler
  antigravity  Antigravity PreToolUse hook handler",
                )
            } else {
                None
            }
        }
        "init" => {
            if has_help_flag(args, &[], false) {
                Some(
                    "Usage: pare init <claude|codex|opencode|cursor> [dir]

Configure pare integration for an AI coding harness.

TARGETS:
  claude    Install Claude Code hooks & MCP config
  codex     Install Codex CLI MCP config
  opencode  Install OpenCode plugin & MCP config
  cursor    Install Grok Build (Cursor) MCP config (.cursor/mcp.json) & proxy instructions",
                )
            } else {
                None
            }
        }
        _ => None,
    }
}

fn write_stdout_buffered(text: &str, ensure_newline: bool, force_newline: bool) {
    let mut stdout = io::BufWriter::with_capacity(32768, io::stdout().lock());
    let _ = stdout.write_all(text.as_bytes());
    if force_newline || (ensure_newline && !text.is_empty() && !text.ends_with('\n')) {
        let _ = stdout.write_all(b"\n");
    }
    let _ = stdout.flush();
}

fn is_raw_bypass(args: &[String]) -> bool {
    if env::var("PARE_RAW").ok().as_deref() == Some("1") {
        return true;
    }
    args.iter().any(|a| a == "--raw")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    if let Some(help_text) = subcommand_help_text(args[1].as_str(), &args[2..]) {
        eprintln!("{}", help_text);
        return;
    }

    match args[1].as_str() {
        "-h" | "--help" | "help" => print_usage(),
        "-V" | "--version" | "version" => {
            println!("pare {}", env!("CARGO_PKG_VERSION"));
        }
        "filter" => cmd_filter_cli(&args[2..]),
        "run" => cmd_run_cli(&args[2..]),
        "read" => cmd_read_cli(&args[2..]),
        "search" => cmd_search_cli(&args[2..]),
        "focus" => cmd_focus_cli(&args[2..]),
        "get" | "recall" => cmd_get_cli(&args[2..]),
        "stats" | "gain" => cmd_stats_cli(&args[2..]),
        "proxy" => proxy::run_proxy_cli(&args[2..]),
        "mcp" => {
            let sid = parse_flag(&args[2..], "--session").unwrap_or_else(|| "mcp".to_string());
            mcp::run_mcp_server(&sid);
        }
        "hook" => match args.get(2).map(|s| s.as_str()) {
            Some("claude") => hooks::handle_claude_hook(),
            Some("antigravity") => hooks::handle_antigravity_hook(),
            _ => {
                eprintln!("Usage: pare hook <claude|antigravity>");
                process::exit(1);
            }
        },
        "init" => {
            let target = match args.get(2) {
                Some(t) => t.as_str(),
                None => {
                    eprintln!("Usage: pare init <claude|codex|opencode|cursor> [dir]");
                    process::exit(1);
                }
            };
            let dir = args
                .get(3)
                .map(|s| Path::new(s).to_path_buf())
                .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf()));
            match hooks::init_harness(target, &dir) {
                Ok(msg) => println!("{}", msg),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown subcommand '{}'", other);
            print_usage();
            process::exit(1);
        }
    }
}

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        if let Some(rest) = args[i].strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn parse_focus_list(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--focus" && i + 1 < args.len() {
            for part in args[i + 1].split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    out.push(p.to_string());
                }
            }
            i += 2;
        } else if let Some(rest) = args[i].strip_prefix("--focus=") {
            for part in rest.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    out.push(p.to_string());
                }
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

fn cmd_filter_cli(args: &[String]) {
    let raw_bypass = is_raw_bypass(args);
    let kind = parse_flag(args, "--kind").unwrap_or_else(|| "auto".to_string());
    let cmd_hint = parse_flag(args, "--cmd");
    let path_hint = parse_flag(args, "--path");
    let range_hint = parse_flag(args, "--range");
    let exit_code: Option<i32> = parse_flag(args, "--exit-code").and_then(|s| s.parse().ok());
    let context_str = parse_flag(args, "--context");
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let focus = parse_focus_list(args);

    let mut raw_bytes = Vec::with_capacity(65536);
    if io::stdin().lock().read_to_end(&mut raw_bytes).is_err() {
        return;
    }
    if raw_bypass {
        let mut stdout = io::BufWriter::with_capacity(32768, io::stdout().lock());
        let _ = stdout.write_all(&raw_bytes);
        let _ = stdout.flush();
        return;
    }
    if let Some(summary) = code_fold::detect_binary_file_summary(
        path_hint.as_deref().unwrap_or("<stdin>"),
        &raw_bytes,
    ) {
        println!("{}", summary);
        return;
    }

    if let Some(ref ctx) = context_str {
        if is_exhaustive_or_bare_query(ctx) {
            let mut stdout = io::BufWriter::with_capacity(32768, io::stdout().lock());
            let _ = stdout.write_all(&raw_bytes);
            let _ = stdout.flush();
            return;
        }
    }
    let raw = String::from_utf8(raw_bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());

    let model = SalienceModel::load_embedded();
    let mut sess = Session::load(&sid);
    sess.advance_turn();
    if !focus.is_empty() {
        sess.boost_focus_terms(&focus, 2.2);
    }
    if let Some(ref ctx) = context_str {
        if !ctx.trim().is_empty() {
            sess.boost_focus_from_text(ctx, 2.4);
        }
    }

    let compiled_query = CompiledQuery::build(
        context_str.as_deref(),
        &focus,
        path_hint.as_deref(),
        cmd_hint.as_deref(),
    );
    let q_ref = if compiled_query.has_rich_query {
        Some(&compiled_query)
    } else {
        None
    };

    let eff_kind = if kind == "auto" {
        if path_hint.is_some() || raw.starts_with("<path>") {
            "read"
        } else if let Some(ref c) = cmd_hint {
            let cl = c.trim().to_ascii_lowercase();
            let first_tok = cl.split_whitespace().next().unwrap_or("");
            let is_compound = cl.contains("&&") || cl.contains(';') || cl.contains('\n') || cl.contains("||");
            if !is_compound
                && matches!(first_tok, "rg" | "grep" | "egrep" | "fgrep" | "find" | "fd" | "glob" | "list")
            {
                "search"
            } else {
                "cmd"
            }
        } else {

            let sample: Vec<&str> = raw.lines().take(48).collect();
            if matches!(detect_gutter_kind(&sample), GutterKind::Arrow | GutterKind::Tab) {
                "read"
            } else {
                "cmd"
            }
        }
    } else {
        kind.as_str()
    };

    let (range_start, range_limit): (Option<usize>, Option<usize>) = match range_hint.as_deref() {
        Some(r) => {
            if let Some((a, b)) = r.split_once(':').or_else(|| r.split_once('-')) {
                let s = a.parse::<usize>().ok();
                let e = b.parse::<usize>().ok();
                let lim = match (s, e) {
                    (Some(sv), Some(ev)) if ev >= sv => Some(ev.saturating_sub(sv).saturating_add(1)),
                    _ => None,
                };
                (s, lim)
            } else {
                (r.parse::<usize>().ok(), None)
            }
        }
        None => (None, None),
    };

    let out = match eff_kind {
        "read" | "file" | "file_read" => filter_file_read_with_range_and_query(
            &raw,
            path_hint.as_deref(),
            range_start,
            range_limit,
            &mut sess,
            &model,
            q_ref,
        ),
        "search" | "grep" | "glob" => {
            filter_search_output_with_query(&raw, cmd_hint.as_deref(), &mut sess, &model, q_ref)
        }
        _ => filter_command_output_with_query(
            &raw,
            cmd_hint.as_deref(),
            exit_code,
            &mut sess,
            &model,
            q_ref,
        ),
    };

    sess.stats.raw_bytes += raw.len() as u64;
    sess.stats.out_bytes += out.len() as u64;
    sess.stats.calls += 1;
    sess.save();

    let mut stdout = io::BufWriter::with_capacity(32768, io::stdout().lock());
    let _ = stdout.write_all(out.as_bytes());
    let need_trailing_nl = raw.ends_with('\n')
        && (!out.ends_with('\n')
            || (((raw.ends_with("\n\n") && !out.ends_with("\n\n"))
                || (raw.ends_with("\r\n\r\n") && !out.ends_with("\r\n\r\n")))
                && out != raw));
    if need_trailing_nl {
        let _ = stdout.write_all(b"\n");
    }
    let _ = stdout.flush();
}

fn cmd_run_cli(args: &[String]) {
    let raw_bypass = is_raw_bypass(args);
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let focus = parse_focus_list(args);
    let shell_opt = parse_flag(args, "--shell");
    let cmd_b64_opt = parse_flag(args, "--cmd-b64");

    let (cmd_str, pwsh_enc_b64, direct_argv) = if let Some(ref b64) = cmd_b64_opt {
        match mcp::decode_pwsh_cmd_b64(b64) {
            Ok((decoded, enc)) => (decoded, Some(enc), None),
            Err(e) => {
                eprintln!("Error decoding --cmd-b64: {}", e);
                process::exit(1);
            }
        }
    } else {

        let cmd_tokens: Vec<String> = if let Some(pos) = args.iter().position(|a| a == "--") {
            args[pos + 1..].to_vec()
        } else {
            let mut out = Vec::new();
            let mut i = 0;
            while i < args.len() {
                if matches!(args[i].as_str(), "--session" | "--focus" | "--shell" | "--cmd-b64") {
                    i += 2;
                } else if args[i] == "--raw"
                    || args[i].starts_with("--session=")
                    || args[i].starts_with("--focus=")
                    || args[i].starts_with("--shell=")
                    || args[i].starts_with("--cmd-b64=")
                {
                    i += 1;
                } else {
                    out.extend_from_slice(&args[i..]);
                    break;
                }
            }
            out
        };

        if cmd_tokens.is_empty() {
            eprintln!("Usage: pare run [--session ID] [--shell bash|pwsh] [--cmd-b64 B64] [--raw] -- <command...>");
            process::exit(1);
        }

        let s = if cmd_tokens.len() == 1 {
            cmd_tokens[0].clone()
        } else {
            cmd_tokens.join(" ")
        };
        let has_shell_meta = cmd_tokens.iter().any(|t| {
            matches!(t.as_str(), "|" | "&&" | "||" | ";" | ">" | ">>" | "<" | "2>&1")
        });
        let argv = if cmd_tokens.len() > 1 && shell_opt.is_none() && !has_shell_meta {
            Some(cmd_tokens)
        } else {
            None
        };
        (s, None, argv)
    };

    let (raw, code) = if let Some(ref argv) = direct_argv {
        match process::Command::new(&argv[0]).args(&argv[1..]).output() {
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
            Err(e) => (format!("Execution error: {}", e), 127),
        }
    } else {
        mcp::run_shell_cmd_with(
            &cmd_str,
            None,
            shell_opt.as_deref(),
            pwsh_enc_b64.as_deref(),
        )
    };
    if raw_bypass {
        write_stdout_buffered(&raw, true, false);
        process::exit(code);
    }

    let model = SalienceModel::load_embedded();
    let mut sess = Session::load(&sid);
    sess.advance_turn();
    if !focus.is_empty() {
        sess.boost_focus_terms(&focus, 2.2);
    }

    let out = filter_command_output(&raw, Some(&cmd_str), Some(code), &mut sess, &model);
    sess.stats.raw_bytes += raw.len() as u64;
    sess.stats.out_bytes += out.len() as u64;
    sess.stats.calls += 1;
    sess.save();

    write_stdout_buffered(&out, true, false);
    process::exit(code);
}

fn cmd_read_cli(args: &[String]) {
    let raw_bypass = is_raw_bypass(args);
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let focus = parse_focus_list(args);
    let lines_spec = parse_flag(args, "--lines");
    let context_str = parse_flag(args, "--context");

    let mut path_arg = None;
    let mut i = 0;
    while i < args.len() {
        if matches!(args[i].as_str(), "--session" | "--focus" | "--lines" | "--context") {
            i += 2;
        } else if args[i].starts_with("--") {
            i += 1;
        } else {
            path_arg = Some(args[i].clone());
            break;
        }
    }
    let path = match path_arg {
        Some(p) => p,
        None => {
            eprintln!("Usage: pare read [--session ID] [--focus SYM,...] [--lines S:E] [--context TEXT] [--raw] <file>");
            process::exit(1);
        }
    };

    let raw_bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading {}: {}", path, e);
            process::exit(1);
        }
    };
    if !raw_bypass {
        if let Some(summary) = code_fold::detect_binary_file_summary(&path, &raw_bytes) {
            println!("{}", summary);
            return;
        }
    }
    let raw = String::from_utf8(raw_bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());

    let (start_line, end_line) = match lines_spec {
        Some(spec) => {
            let (a, b) = spec
                .split_once(':')
                .or_else(|| spec.split_once('-'))
                .unwrap_or((&spec, &spec));
            (a.parse::<usize>().ok(), b.parse::<usize>().ok())
        }
        None => (None, None),
    };

    let numbered = mcp::slice_numbered(&raw, start_line, end_line);
    if raw_bypass
        || context_str
            .as_deref()
            .map_or(false, is_exhaustive_or_bare_query)
    {
        write_stdout_buffered(&numbered, false, true);
        return;
    }

    let model = SalienceModel::load_embedded();
    let mut sess = Session::load(&sid);
    sess.advance_turn();
    if !focus.is_empty() {
        sess.boost_focus_terms(&focus, 2.2);
    }
    if let Some(ref ctx) = context_str {
        if !ctx.trim().is_empty() {
            sess.boost_focus_from_text(ctx, 2.4);
        }
    }
    let cq = CompiledQuery::build(context_str.as_deref(), &focus, Some(&path), None);
    let q_ref = if cq.has_rich_query { Some(&cq) } else { None };

    let explicit_limit = match (start_line, end_line) {
        (Some(sv), Some(ev)) if ev >= sv => Some(ev.saturating_sub(sv).saturating_add(1)),
        (None, Some(ev)) if ev >= 1 => Some(ev),
        _ => None,
    };
    let out = filter_file_read_with_range_and_query(
        &numbered,
        Some(&path),
        start_line,
        explicit_limit,
        &mut sess,
        &model,
        q_ref,
    );
    sess.stats.raw_bytes += numbered.len() as u64;
    sess.stats.out_bytes += out.len() as u64;
    sess.stats.calls += 1;
    sess.save();

    write_stdout_buffered(&out, false, true);
}

fn cmd_search_cli(args: &[String]) {
    let raw_bypass = is_raw_bypass(args);
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let focus = parse_focus_list(args);

    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if matches!(args[i].as_str(), "--session" | "--focus") {
            i += 2;
        } else if args[i].starts_with("--") {
            i += 1;
        } else {
            positional.push(args[i].clone());
            i += 1;
        }
    }
    if positional.is_empty() {
        eprintln!("Usage: pare search [--session ID] [--focus SYM,...] [--raw] <pattern> [path]");
        process::exit(1);
    }
    let pattern = &positional[0];
    let path = positional.get(1).map(|s| s.as_str()).unwrap_or(".");
    let raw = mcp::run_search_cmd(pattern, path);
    if raw_bypass {
        write_stdout_buffered(&raw, true, false);
        return;
    }

    let mut sess = Session::load(&sid);
    sess.advance_turn();
    sess.boost_focus_from_text(pattern, 2.2);
    if !focus.is_empty() {
        sess.boost_focus_terms(&focus, 2.2);
    }

    let model = SalienceModel::load_embedded();
    let mut cmd_hint = String::with_capacity(pattern.len() + 6);
    cmd_hint.push_str("rg ");
    if !pattern.contains('\'') {
        cmd_hint.push('\'');
        cmd_hint.push_str(pattern);
        cmd_hint.push('\'');
    } else {
        cmd_hint.push_str(pattern);
    }
    let out = filter_search_output(&raw, Some(&cmd_hint), &mut sess, &model);
    sess.stats.raw_bytes += raw.len() as u64;
    sess.stats.out_bytes += out.len() as u64;
    sess.stats.calls += 1;
    sess.save();

    write_stdout_buffered(&out, true, false);
}

fn extract_symbols_from_file(content: &str, max_syms: usize) -> Vec<String> {
    let mut out = Vec::new();
    const PREFIXES: &[&str] = &[
        "pub async fn ", "pub fn ", "async fn ", "fn ",
        "pub struct ", "struct ", "pub enum ", "enum ", "pub trait ", "trait ",
        "async def ", "def ", "class ",
        "export async function ", "export function ", "async function ", "function ",
        "export class ", "export interface ", "interface ", "type ",
        "func ", "local function ", "defmodule ", "defp ",
    ];
    for line in content.lines().take(600) {
        if out.len() >= max_syms {
            break;
        }
        let t = line.trim();
        for &pref in PREFIXES {
            if let Some(rest) = t.strip_prefix(pref) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if name.len() >= 3 && !out.contains(&name) {
                    out.push(name);
                }
                break;
            }
        }
    }
    out
}

fn cmd_focus_cli(args: &[String]) {
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let path_opt = parse_flag(args, "--path");
    let sym_opt = parse_flag(args, "--sym");
    let mut terms = parse_focus_list(args);
    if let Some(ref s) = sym_opt {
        for part in s.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                terms.push(p.to_string());
            }
        }
    }
    if path_opt.is_none() && terms.is_empty() {
        eprintln!("Usage: pare focus [--session ID] [--path FILE] [--sym S1,S2]");
        process::exit(1);
    }

    let mut sess = Session::load(&sid);
    let mut extracted_count = 0usize;
    if let Some(ref p) = path_opt {
        sess.boost_focus_from_text(p, 2.4);
        if let Ok(content) = fs::read_to_string(p) {
            let syms = extract_symbols_from_file(&content, 24);
            extracted_count = syms.len();
            if !syms.is_empty() {
                sess.boost_focus_terms(&syms, 1.8);
            }
        }
    }
    if !terms.is_empty() {
        sess.boost_focus_terms(&terms, 2.5);
    }
    sess.save();
    println!(
        "focused session={} path={} explicit_syms={} extracted_syms={}",
        sess.id,
        path_opt.as_deref().unwrap_or("-"),
        terms.len(),
        extracted_count
    );
}

fn cmd_get_cli(args: &[String]) {
    let sid = parse_flag(args, "--session").or_else(|| env::var("PARE_SESSION").ok());
    let mut handle = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--session" {
            i += 2;
        } else if args[i].starts_with("--") {
            i += 1;
        } else {
            handle = Some(args[i].clone());
            break;
        }
    }
    let h = match handle {
        Some(h) => h,
        None => {
            eprintln!("Usage: pare recall [--session ID] <handle>[:start-end]  (alias: pare get; supports h<N> and proxy p<N> handles)");
            process::exit(1);
        }
    };
    match Session::get_blob(sid.as_deref(), &h) {
        Ok(content) => {
            let mut stdout = io::BufWriter::with_capacity(32768, io::stdout().lock());
            let _ = stdout.write_all(content.as_bytes());
            let _ = stdout.flush();
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    }
}

fn cmd_stats_cli(args: &[String]) {
    let sid = parse_flag(args, "--session")
        .or_else(|| env::var("PARE_SESSION").ok())
        .unwrap_or_else(|| "default".to_string());
    let sess = Session::load(&sid);
    let saved = sess.stats.raw_bytes.saturating_sub(sess.stats.out_bytes);
    let pct10 = if sess.stats.raw_bytes > 0 {
        let raw = sess.stats.raw_bytes as u128;
        (((saved as u128) * 1000 + raw / 2) / raw) as u64
    } else {
        0
    };
    println!(
        "session={} calls={} recalls={} raw_bytes={} out_bytes={} saved_bytes={} ({}.{}%)",
        sess.id,
        sess.stats.calls,
        sess.stats.recalls,
        sess.stats.raw_bytes,
        sess.stats.out_bytes,
        saved,
        pct10 / 10,
        pct10 % 10
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_w5_cli_subcommand_help_dispatch() {
        for sub in [
            "init", "recall", "get", "filter", "mcp", "run", "stats", "gain", "read", "search",
            "focus", "hook",
        ] {
            for flag in ["--help", "-h"] {
                let txt = subcommand_help_text(sub, &sv(&[flag]))
                    .unwrap_or_else(|| panic!("expected help text for `pare {} {}`", sub, flag));
                assert!(
                    txt.contains("Usage: pare "),
                    "help text for `pare {}` missing Usage header",
                    sub
                );
            }
        }

        let init_help = subcommand_help_text("init", &sv(&["--help"])).unwrap();
        for harness in ["claude", "codex", "opencode", "cursor"] {
            assert!(init_help.contains(harness), "init --help missing {}", harness);
        }

        let recall_help = subcommand_help_text("recall", &sv(&["--help"])).unwrap();
        assert!(recall_help.contains("p<N>"), "recall --help must document proxy p<N> handles");
        assert!(
            recall_help.contains("PARE_PROXY_SESSION"),
            "recall --help must document PARE_PROXY_SESSION"
        );

        let read_help = subcommand_help_text("read", &sv(&["--help"])).unwrap();
        assert!(read_help.contains("--context"), "read --help must document --context");

        assert!(subcommand_help_text("run", &sv(&["--", "ls", "--help"])).is_none());
        assert!(subcommand_help_text("run", &sv(&["ls", "--help"])).is_none());
        assert!(subcommand_help_text("run", &sv(&["--session", "s1", "--help"])).is_some());

        assert!(subcommand_help_text("filter", &sv(&["--cmd", "--help"])).is_none());
        assert!(subcommand_help_text("filter", &sv(&["--context", "--help"])).is_none());
    }
}
