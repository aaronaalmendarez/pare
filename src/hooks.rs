use std::fs;
use std::io::{self, Read};
use std::path::Path;

use crate::json::{self, Json};

#[cold]
#[inline(never)]
pub fn handle_claude_hook() {
    if std::env::var("PARE_RAW").ok().as_deref() == Some("1") {
        return;
    }
    let mut input = String::new();
    if io::stdin().read_to_string(&mut input).is_err() || input.trim().is_empty() {
        return;
    }
    let val = match json::parse(&input) {
        Ok(v) => v,
        Err(_) => return,
    };

    let tool_name = val
        .get("tool_name")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if tool_name != "Bash" {
        return;
    }
    let cmd = val
        .get("tool_input")
        .and_then(|v| v.get("command"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let sid = val
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("claude");
    if cmd.trim().is_empty() {
        return;
    }
    let wrapped = if needs_session_env_inject(cmd) {
        format!("export PARE_SESSION={}; {}", posix_single_quote(sid), cmd)
    } else if should_skip_bash_wrap(cmd) {
        return;
    } else {
        let pare_bin = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "pare".to_string());

        wrap_claude_bash_cmd(&pare_bin, sid, cmd)
    };

    let mut updated: Vec<(String, Json)> = Vec::new();
    if let Some(orig_map) = val.get("tool_input").and_then(|v| v.as_obj()) {
        for (k, v) in orig_map {
            if k != "command" {
                updated.push((k.clone(), v.clone()));
            }
        }
    }
    updated.push(("command".to_string(), Json::Str(wrapped)));

    let hso = vec![
        (
            "hookEventName".to_string(),
            Json::Str("PreToolUse".to_string()),
        ),
        ("updatedInput".to_string(), Json::Obj(updated)),
    ];

    let root = vec![("hookSpecificOutput".to_string(), Json::Obj(hso))];

    println!("{}", Json::Obj(root).to_string_compact());
}

#[cold]
#[inline(never)]
pub fn handle_antigravity_hook() {
    if std::env::var("PARE_RAW").ok().as_deref() == Some("1") {
        return;
    }
    let mut input = String::new();
    if io::stdin().read_to_string(&mut input).is_err() || input.trim().is_empty() {
        return;
    }
    let val = match json::parse(&input) {
        Ok(v) => v,
        Err(_) => return,
    };

    let native_call = val.get("toolCall");
    let is_native = native_call.is_some();

    let tool_name = if let Some(tc) = native_call {
        tc.get("name").and_then(|v| v.as_str()).unwrap_or("")
    } else {
        val.get("tool_name")
            .or_else(|| val.get("toolName"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
    };
    let is_cmd_tool = matches!(
        tool_name.to_ascii_lowercase().as_str(),
        "run_command" | "bash" | "shell" | "terminal"
    );
    if !is_cmd_tool {
        return;
    }

    let tool_input = if let Some(tc) = native_call {
        match tc.get("args") {
            Some(v) => v,
            None => return,
        }
    } else {
        match val.get("tool_input").or_else(|| val.get("toolInput")) {
            Some(v) => v,
            None => return,
        }
    };

    if tool_input
        .get("IsDaemon")
        .or_else(|| tool_input.get("isDaemon"))
        .or_else(|| tool_input.get("is_daemon"))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return;
    }

    let (cmd_key, cmd) = if let Some(c) = tool_input.get("CommandLine").and_then(|v| v.as_str()) {
        ("CommandLine", c)
    } else if let Some(c) = tool_input.get("command").and_then(|v| v.as_str()) {
        ("command", c)
    } else {
        return;
    };
    let sid = val
        .get("session_id")
        .or_else(|| val.get("sessionId"))
        .or_else(|| val.get("conversation_id"))
        .or_else(|| val.get("conversationId"))
        .and_then(|v| v.as_str())
        .unwrap_or("antigravity");
    if cmd.trim().is_empty() {
        return;
    }

    let wrapped = if needs_session_env_inject(cmd) {
        if cfg!(windows) {
            format!("$env:PARE_SESSION='{}'; {}", sid.replace('\'', "''"), cmd)
        } else {
            format!("export PARE_SESSION={}; {}", posix_single_quote(sid), cmd)
        }
    } else if should_skip_bash_wrap(cmd) {
        return;
    } else {
        let pare_bin = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "pare".to_string());

        wrap_antigravity_cmd(&pare_bin, sid, cmd)
    };

    if is_native {
        let overwrite = vec![(cmd_key.to_string(), Json::Str(wrapped))];
        let root = vec![
            ("decision".to_string(), Json::Str("allow".to_string())),
            ("overwrite".to_string(), Json::Obj(overwrite)),
        ];
        println!("{}", Json::Obj(root).to_string_compact());
        return;
    }

    let mut updated: Vec<(String, Json)> = Vec::new();
    if let Some(orig_map) = tool_input.as_obj() {
        for (k, v) in orig_map {
            if k != cmd_key {
                updated.push((k.clone(), v.clone()));
            }
        }
    }
    updated.push((cmd_key.to_string(), Json::Str(wrapped)));

    let hso = vec![
        (
            "hookEventName".to_string(),
            Json::Str("PreToolUse".to_string()),
        ),
        ("updatedInput".to_string(), Json::Obj(updated)),
    ];
    let root = vec![("hookSpecificOutput".to_string(), Json::Obj(hso))];
    println!("{}", Json::Obj(root).to_string_compact());
}

fn parse_pare_subcmd(cmd: &str) -> Option<&str> {
    let mut t = cmd.trim();
    if let Some(rest) = t.strip_prefix('&') {
        t = rest.trim_start();
    }
    let (tok, rest) = if let Some(after_q) = t.strip_prefix('"') {
        let end = after_q.find('"')?;
        (&after_q[..end], after_q[end + 1..].trim_start())
    } else if let Some(after_q) = t.strip_prefix('\'') {
        let end = after_q.find('\'')?;
        (&after_q[..end], after_q[end + 1..].trim_start())
    } else {
        match t.find(char::is_whitespace) {
            Some(pos) => (&t[..pos], t[pos..].trim_start()),
            None => (t, ""),
        }
    };
    let base = tok.rsplit(['/', '\\']).next().unwrap_or(tok);
    if base.eq_ignore_ascii_case("pare") || base.eq_ignore_ascii_case("pare.exe") {
        let sub = rest.split_whitespace().next().unwrap_or("");
        Some(sub)
    } else {
        None
    }
}

fn needs_session_env_inject(cmd: &str) -> bool {
    let t = cmd.trim();
    if t.contains("--session") || t.contains("PARE_SESSION") {
        return false;
    }
    matches!(parse_pare_subcmd(t), Some("recall" | "get" | "stats" | "gain"))
}

fn posix_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn wrap_claude_bash_cmd(pare_bin: &str, sid: &str, cmd: &str) -> String {
    if cfg!(windows) {
        let b64 = crate::mcp::encode_base64(cmd.as_bytes());
        format!(
            "{} run --session {} --shell bash --cmd-b64 {}",
            shell_quote(pare_bin),
            shell_quote(sid),
            b64
        )
    } else {
        format!(
            "{} run --session {} --shell bash -- {}",
            shell_quote(pare_bin),
            shell_quote(sid),
            shell_quote(cmd)
        )
    }
}

fn wrap_antigravity_cmd(pare_bin: &str, sid: &str, cmd: &str) -> String {
    if cfg!(windows) {
        let b64 = crate::mcp::encode_base64(cmd.as_bytes());
        format!(
            "& \"{}\" run --session \"{}\" --shell pwsh --cmd-b64 {}",
            pare_bin.replace('"', "`\""),
            sid.replace('"', ""),
            b64
        )
    } else {
        format!(
            "{} run --session {} --shell bash -- {}",
            shell_quote(pare_bin),
            shell_quote(sid),
            shell_quote(cmd)
        )
    }
}

fn has_inline_pare_raw(t: &str) -> bool {
    let needle = "PARE_RAW=1";
    let bytes = t.as_bytes();
    let mut offset = 0usize;
    while let Some(rel) = t[offset..].find(needle) {
        let pos = offset + rel;
        let before_ok = pos == 0
            || matches!(bytes[pos - 1], b' ' | b'\t' | b';' | b'&' | b'|' | b'\n');
        let end = pos + needle.len();
        let after_ok = end == bytes.len()
            || matches!(bytes[end], b' ' | b'\t' | b';' | b'&' | b'|' | b'\n');
        if before_ok && after_ok {
            return true;
        }
        offset = end;
    }
    false
}

fn should_skip_bash_wrap(cmd: &str) -> bool {
    let t = cmd.trim();
    if parse_pare_subcmd(t).is_some()
        || t.contains("pare get ")
        || t.contains("pare recall ")
        || t.contains("pare run ")
        || t.contains("pare.exe\" run ")
        || t.contains("pare.exe' run ")
        || has_inline_pare_raw(t)
        || (t.starts_with("cd ") && !t.contains("&&") && !t.contains(';'))
        || t.starts_with("export ")
        || t.starts_with("vim ")
        || t.starts_with("nano ")
        || t.starts_with("less ")
        || t.starts_with("ssh ")
        || t.contains("<<")
    {
        return true;
    }

    let is_compound =
        t.contains("&&") || t.contains("||") || t.contains(';') || t.contains('\n');
    if !is_compound {
        let has_pipe = t.contains('|');
        let first = t.split_whitespace().next().unwrap_or("");
        if !has_pipe
            && matches!(
                first,
                "pwd"
                    | "whoami"
                    | "which"
                    | "wc"
                    | "echo"
                    | "mkdir"
                    | "rm"
                    | "mv"
                    | "cp"
                    | "touch"
                    | "chmod"
            )
        {
            return true;
        }
        if !has_pipe
            && (t == "git status"
                || t.starts_with("git status ")
                || t == "git branch"
                || t.starts_with("git branch ")
                || t == "git rev-parse"
                || t.starts_with("git rev-parse "))
        {
            return true;
        }
    }
    false
}

fn shell_quote(s: &str) -> String {
    #[cfg(windows)]
    {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\\\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
        out
    }
    #[cfg(not(windows))]
    {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('\'');
        for ch in s.chars() {
            if ch == '\'' {
                out.push_str("'\\''");
            } else {
                out.push(ch);
            }
        }
        out.push('\'');
        out
    }
}

pub fn opencode_plugin_source(pare_bin: &str) -> String {
    format!(
        r#"// Auto-generated by `pare init opencode`
// Filters read, grep, glob, and bash outputs on arrival (KV-cache safe, 1-step recall via `pare get <id>`).
import {{ spawnSync }} from "node:child_process";

const PARE_BIN = {bin:?};

export const ParePlugin = async () => ({{
  "tool.execute.after": async (input, output) => {{
    try {{
      const tool = (input?.tool || "").toLowerCase();
      const raw = typeof output?.output === "string" ? output.output : "";
      if (!raw || raw.length < 320) return;

      const sid = input?.sessionID || "opencode";
      const args = ["filter", "--session", String(sid)];

      if (tool === "read") {{
        args.push("--kind", "read");
        const fp = output?.args?.filePath || input?.args?.filePath || output?.metadata?.display?.path || "";
        if (fp) args.push("--path", String(fp));
        const off = output?.args?.offset ?? input?.args?.offset;
        const lim = output?.args?.limit ?? input?.args?.limit;
        if (typeof off === "number" && Number.isFinite(off) && off >= 1) {{
          const end = typeof lim === "number" && Number.isFinite(lim) ? off + lim - 1 : off + 199;
          args.push("--range", `${{off}}:${{end}}`);
        }}
      }} else if (tool === "grep" || tool === "glob" || tool === "list") {{
        args.push("--kind", "search", "--cmd", tool);
        const pat = output?.args?.pattern || input?.args?.pattern || "";
        if (pat) {{
          const toks = String(pat).match(/[A-Za-z_][A-Za-z0-9_]{{2,}}/g);
          if (toks && toks.length > 0) args.push("--focus", [...new Set(toks)].slice(0, 8).join(","));
        }}
      }} else if (tool === "bash") {{
        const cmd = output?.args?.command || input?.args?.command || "";
        if (cmd.includes("pare get ") || cmd.includes("pare recall ")) return;
        args.push("--kind", "cmd");
        if (cmd) args.push("--cmd", String(cmd));
        const rc = output?.metadata?.exit ?? output?.metadata?.exitCode ?? output?.metadata?.code ?? 0;
        if (typeof rc === "number" && Number.isFinite(rc)) {{
          args.push("--exit-code", String(rc));
        }}
      }} else {{
        return;
      }}

      const res = spawnSync(PARE_BIN, args, {{
        input: raw,
        encoding: "utf8",
        maxBuffer: 32 * 1024 * 1024,
        timeout: 3000,
      }});
      if (res.status === 0 && typeof res.stdout === "string" && res.stdout.length > 0 && res.stdout.length < raw.length) {{
        output.output = res.stdout;
      }}
    }} catch (_e) {{
      // Fail open: never break agent execution
    }}
  }},
}});

export default ParePlugin;
"#,
        bin = pare_bin
    )
}

#[cold]
#[inline(never)]
pub fn init_harness(target: &str, dir: &Path) -> Result<String, String> {
    let pare_bin = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "pare".to_string());

    match target.to_ascii_lowercase().as_str() {
        "opencode" => {
            let pdir = dir.join(".opencode").join("plugins");
            fs::create_dir_all(&pdir).map_err(|e| e.to_string())?;
            let pfile = pdir.join("pare.js");
            fs::write(&pfile, opencode_plugin_source(&pare_bin)).map_err(|e| e.to_string())?;
            Ok(format!(
                "Installed OpenCode plugin at {}\nOpenCode will automatically filter read/grep/glob/bash outputs via pare.",
                pfile.display()
            ))
        }
        "claude" => {
            let cdir = dir.join(".claude");
            fs::create_dir_all(&cdir).map_err(|e| e.to_string())?;
            let sfile = cdir.join("settings.json");
            let mut hook_cmd_json = String::new();
            json::write_escaped_str(&format!("{} hook claude", pare_bin), &mut hook_cmd_json);
            let mut bin_json = String::new();
            json::write_escaped_str(&pare_bin, &mut bin_json);
            let settings = format!(
                r#"{{
  "hooks": {{
    "PreToolUse": [
      {{
        "matcher": "Bash",
        "hooks": [
          {{
            "type": "command",
            "command": {}
          }}
        ]
      }}
    ]
  }}
}}
"#,
                hook_cmd_json
            );
            fs::write(&sfile, settings).map_err(|e| e.to_string())?;
            let mcp_file = dir.join(".mcp.json");
            let mcp = format!(
                r#"{{
  "mcpServers": {{
    "pare": {{
      "command": {},
      "args": ["mcp"]
    }}
  }}
}}
"#,
                bin_json
            );
            fs::write(&mcp_file, mcp).map_err(|e| e.to_string())?;
            let claude_md = dir.join("CLAUDE.md");
            let rule = "\n## pare Token Filter\n- Bash outputs are filtered automatically; if a needed span is folded (`pare recall <id>`), run `pare recall <id>` (or `pare recall <id>:START-END`) instead of re-running the command.\n- Use `pare_read` / `pare_search` for very large files or logs (>400 lines); use native `Read` for normal files <=400 lines.\n";
            let existing_md = fs::read_to_string(&claude_md).unwrap_or_default();
            if !existing_md.contains("pare_read") {
                let mut combined = existing_md;
                combined.push_str(rule);
                fs::write(&claude_md, combined).map_err(|e| e.to_string())?;
            }
            Ok(format!(
                "Installed Claude Code hook at {}, MCP config at {}, and CLAUDE.md rule at {}\nRun Claude Code in this project to automatically filter Bash commands and enable pare_read/pare_search/pare_get MCP tools.",
                sfile.display(),
                mcp_file.display(),
                claude_md.display()
            ))
        }
        "codex" => {
            let cdir = dir.join(".codex");
            fs::create_dir_all(&cdir).map_err(|e| e.to_string())?;
            let cfg = cdir.join("pare-mcp.toml");
            let toml = format!(
                "[mcp_servers.pare]\ncommand = {:?}\nargs = [\"mcp\"]\n",
                pare_bin
            );
            fs::write(&cfg, toml).map_err(|e| e.to_string())?;
            Ok(format!(
                "Wrote Codex MCP snippet to {}\nRegister directly with:\n  codex mcp add pare -- {} mcp",
                cfg.display(),
                pare_bin
            ))
        }
        "cursor" => {
            let cdir = dir.join(".cursor");
            fs::create_dir_all(&cdir).map_err(|e| e.to_string())?;
            let mcp_file = cdir.join("mcp.json");
            let mut bin_json = String::new();
            json::write_escaped_str(&pare_bin, &mut bin_json);
            let mcp = format!(
                r#"{{
  "mcpServers": {{
    "pare": {{
      "command": {},
      "args": ["mcp"]
    }}
  }}
}}
"#,
                bin_json
            );
            fs::write(&mcp_file, mcp).map_err(|e| e.to_string())?;
            Ok(format!(
                "Installed Cursor MCP config at {}\nTo also compress all Cursor API tool outputs transparently with zero cache busts:\n  1. Run: {} proxy --listen 127.0.0.1:4141\n  2. In Cursor Settings -> Models -> Override OpenAI Base URL: http://127.0.0.1:4141/openai/v1\n     (or Anthropic Base URL: http://127.0.0.1:4141)",
                mcp_file.display(),
                pare_bin
            ))
        }
        other => Err(format!(
            "Unknown harness '{}'. Supported: opencode, claude, codex, cursor",
            other
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unix_hooks_pass_shell_bash() {
        let cmd = "cargo test; echo \"exit=${PIPESTATUS[0]}\"";
        let claude = wrap_claude_bash_cmd("/usr/local/bin/pare", "sess-1", cmd);
        let ag = wrap_antigravity_cmd("/usr/local/bin/pare", "sess-2", cmd);
        #[cfg(not(windows))]
        {
            assert!(
                claude.contains("--shell bash -- "),
                "claude hook must pass --shell bash on Unix: {}",
                claude
            );
            assert!(
                ag.contains("--shell bash -- "),
                "antigravity hook must pass --shell bash on Unix: {}",
                ag
            );
        }
        #[cfg(windows)]
        {
            assert!(claude.contains("--shell bash --cmd-b64 "));
            assert!(ag.contains("--shell pwsh --cmd-b64 "));
        }
    }

    #[test]
    fn test_should_skip_bash_wrap_inline_raw_and_trivial_cmds() {

        assert!(should_skip_bash_wrap("PARE_RAW=1 pytest -q"));
        assert!(should_skip_bash_wrap("env PARE_RAW=1 cargo test"));
        assert!(should_skip_bash_wrap("cd sub && PARE_RAW=1 make test"));
        assert!(should_skip_bash_wrap("echo ok; PARE_RAW=1 ls -la"));
        assert!(!should_skip_bash_wrap("PARE_RAW=10 pytest -q"));

        assert!(should_skip_bash_wrap("git status"));
        assert!(should_skip_bash_wrap("git status --short"));
        assert!(should_skip_bash_wrap("git branch -a"));
        assert!(should_skip_bash_wrap("git rev-parse HEAD"));
        assert!(should_skip_bash_wrap("wc -l src/*.rs"));
        assert!(should_skip_bash_wrap("pwd"));
        assert!(should_skip_bash_wrap("which python3"));
        assert!(should_skip_bash_wrap("echo hello world"));

        assert!(!should_skip_bash_wrap("echo list | xargs cat"));
        assert!(!should_skip_bash_wrap("git status && cargo test"));
        assert!(!should_skip_bash_wrap("cargo test --release"));
        assert!(!should_skip_bash_wrap("pytest -vv"));
        assert!(!should_skip_bash_wrap("cat src/main.rs"));
    }

    #[test]
    fn test_init_claude_md_no_pare_raw_and_400l_threshold() {
        let dir = std::env::temp_dir().join(format!("pare-hooks-claude-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let res = init_harness("claude", &dir);
        assert!(res.is_ok(), "init_harness failed: {:?}", res);
        let md = fs::read_to_string(dir.join("CLAUDE.md")).unwrap();
        assert!(
            !md.contains("PARE_RAW"),
            "CLAUDE.md must not advertise PARE_RAW=1 escape hatch: {}",
            md
        );
        assert!(
            !md.contains("--raw"),
            "CLAUDE.md must not advertise --raw escape hatch: {}",
            md
        );
        assert!(
            md.contains(">400"),
            "CLAUDE.md must raise pare_read guidance to >400 lines: {}",
            md
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_init_cursor_and_other_harnesses() {
        let dir = std::env::temp_dir().join(format!("pare-hooks-cursor-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let msg = init_harness("cursor", &dir).expect("pare init cursor must succeed");
        assert!(msg.contains("mcp.json"), "cursor output should mention mcp.json: {}", msg);
        assert!(msg.contains("proxy"), "cursor output should mention proxy setup: {}", msg);
        let mcp_raw = fs::read_to_string(dir.join(".cursor").join("mcp.json")).unwrap();
        let parsed = json::parse(&mcp_raw).expect(".cursor/mcp.json must be valid JSON");
        assert!(
            parsed
                .get("mcpServers")
                .and_then(|s| s.get("pare"))
                .and_then(|p| p.get("args"))
                .and_then(|a| a.as_arr())
                .map(|a| a.len() == 1 && a[0].as_str() == Some("mcp"))
                .unwrap_or(false),
            "unexpected .cursor/mcp.json content: {}",
            mcp_raw
        );

        assert!(init_harness("opencode", &dir).is_ok());
        assert!(dir.join(".opencode").join("plugins").join("pare.js").exists());
        assert!(init_harness("codex", &dir).is_ok());
        assert!(dir.join(".codex").join("pare-mcp.toml").exists());
        assert!(init_harness("unknown_tool", &dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
