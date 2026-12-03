<div align="center">

<a href="https://pare-cli.vercel.app">
  <img src="assets/hero.png" alt="pare: Your agent reads too much." width="100%" />
</a>

<br />

<p>
  <strong>Save up to 41% on coding agent usage &amp; API bills. Keep every important line untouched.</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1e6b3d?style=flat-square" alt="MIT License" /></a>
  <a href="LICENSES.md"><img src="https://img.shields.io/badge/dependencies-0%20crates-163524?style=flat-square" alt="Zero Dependencies" /></a>
  <img src="https://img.shields.io/badge/rust-pure%20std%20%2B%20AVX2-163524?style=flat-square" alt="Pure Rust + AVX2" />
  <img src="https://img.shields.io/badge/binary-18.7%20MB%20offline-ffe04a?style=flat-square&labelColor=163524" alt="18.7 MB Single Binary" />
  <a href="https://pare-cli.vercel.app"><img src="https://img.shields.io/badge/site-pare--cli.vercel.app-b9dfea?style=flat-square&labelColor=163524" alt="Website" /></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;·&nbsp;
  <a href="#proxy-reference">Proxy</a> &nbsp;·&nbsp;
  <a href="#cli-reference">CLI</a> &nbsp;·&nbsp;
  <a href="#faq">FAQ</a>
</p>

</div>

---

| Up to **−41%** | **−84%** | **~1.7×** | **~2 ms** |
| :---: | :---: | :---: | :---: |
| Lower API &amp; usage bills on long sessions | Fewer tool tokens read by your agent | Longer context before compaction | Local CPU, 100% offline |

Every time your coding agent reads a file, runs a search, or executes a test suite, it dumps thousands of lines of boilerplate into its context window. That burns usage limits, raises bills, and triggers context compaction halfway through your task.

**`pare`** is a single **18.7 MB** local Rust binary that sits between your tools and your coding agent. It cuts **up to ~40% off API and usage costs** on long sessions by hiding the noise in **~2 ms** on your CPU, leaves every kept line **100% untouched**, and lets your agent pull any hidden block back with one command.

- **Nothing is rewritten or summarized.** Every line that stays matches the original character for character. No altered code, paths, numbers, or stack traces.
- **Nothing is lost.** Hidden lines sit behind a short handle (`[... 29 lines folded | pare recall h2]`). One command brings any section or exact line range right back.
- **Prompt-cache safe.** In proxy mode, earlier turns stay untouched so upstream prompt caches keep hitting at 100%; only new tool results are trimmed.
- **100% offline, zero dependencies.** Pure Rust `std` (`0` external crates), no cloud calls, no telemetry, MIT licensed.

<div align="center">
  <img src="assets/recall-diff.png" alt="Real pytest output before and after pare, with instant recall" width="100%" />
</div>

---

## Quickstart

### 1. Install

**Option A: Prebuilt binary (Linux & Windows x86_64)**

Download `pare.zip` from [pare-cli.vercel.app](https://pare-cli.vercel.app) or grab a binary from [GitHub Releases](https://github.com/aaronaalmendarez/pare/releases):

```bash
# Linux
install -Dm755 pare-linux-x86_64 ~/.local/bin/pare
pare --version

# Windows (PowerShell)
Copy-Item pare-windows-x86_64.exe "$env:LOCALAPPDATA\Microsoft\WindowsApps\pare.exe"
pare --version
```

**Option B: Build from source (macOS, Linux, Windows)**

Requires Rust 1.75+. Downloads zero crates:

```bash
git clone https://github.com/aaronaalmendarez/pare.git
cd pare
cargo build --release
install -Dm755 target/release/pare ~/.local/bin/pare
```

<details>
<summary><strong>Option C: Paste a prompt and let your coding agent install pare for you</strong></summary>

```text
Install pare for me and connect it to you, the agent reading this.
pare is a small command-line tool that trims tool output before a coding agent reads it: https://pare-cli.vercel.app

1. Download https://pare-cli.vercel.app/downloads/pare.zip (or clone https://github.com/aaronaalmendarez/pare and run `cargo build --release`).
2. Put the `pare` binary on my PATH and verify `pare --version`.
3. In this project, connect pare to yourself:
   - Claude Code: pare init claude
   - Codex: pare init codex, then codex mcp add pare -- pare mcp
   - Grok Build (Cursor): pare init cursor
   - OpenCode: pare init opencode
   - Anything else: run pare proxy --listen 127.0.0.1:4141 and point your base URL at http://127.0.0.1:4141
4. Tell me what you installed and changed.
```

</details>

---

### 2. Connect to Your Coding Agent

`pare` works as **native hooks / MCP tools** (`pare init <agent>`), as a **transparent local HTTP proxy** (`pare proxy`), or both together.

| Coding Agent | One-Command Project Setup | Optional Transparent Proxy |
| :--- | :--- | :--- |
| **Claude Code** | `pare init claude` | `ANTHROPIC_BASE_URL=http://127.0.0.1:4141 claude` |
| **Codex CLI** | `pare init codex` &nbsp;·&nbsp; `codex mcp add pare -- pare mcp` | `OPENAI_BASE_URL=http://127.0.0.1:4141/openai/v1 codex` |
| **Grok Build (Cursor)** | `pare init cursor` | Set Base URL to `http://127.0.0.1:4141/openai/v1` |
| **OpenCode** | `pare init opencode` | `OPENAI_BASE_URL=http://127.0.0.1:4141/openai/v1 opencode` |
| **Antigravity / MCP** | `pare mcp` | `pare proxy --listen 127.0.0.1:4141` |

To start the multi-protocol local proxy (handles Anthropic `/v1/messages`, OpenAI `/v1/responses`, and `/v1/chat/completions` on one port):

```bash
pare proxy --listen 127.0.0.1:4141
```

---

## Benchmarks

### 50 Real Tool Outputs (`594,168` tokens)

Every tool evaluated on identical real-world file reads, code searches, and build/test/shell outputs from open-source repositories:

<div align="center">
  <img src="assets/benchmark-pareto.png" alt="Pareto chart comparing pare against Caveman 5.1, rtk, tokf, headroom, sqz, squeez, and simple cut-off" width="100%" />
</div>

| Tool | Tokens Removed | Essential Lines Kept | Median Latency | Kept Lines Untouched | Instant Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pare`** | **`84.15%`** | **`90.99%`** | **`3.90 ms`** | **100%** | **Yes (`pare recall`)** |
| `Caveman 5.1` | `82.46%` | `78.38%` | `100.85 ms` | `89.6%` (rewrites) | No |
| `rtk 1.2` | `54.44%` | `81.08%` | `5.74 ms` | `99.6%` | No |
| `sqz 2.2` | `36.27%` | `69.37%` | `97.38 ms` | `72.8%` | No |
| `tokf 0.2` | `31.88%` | `83.78%` | n/a | `99.6%` | No |
| `headroom 0.45` | `26.34%` | `86.49%` | n/a | n/a | No |
| `simple cut-off` | `92.36%` | `44.14%` | `0.04 ms` | `98.7%` | No |
| `squeez 1.50` | `92.77%` | `32.43%` | `1.44 ms` | `87.4%` | No |
| `no filter` | `0.00%` | `100.00%` | `0.00 ms` | `100%` | n/a |

> **By workload on `pare`:** **91.30%** cut on code searches · **85.55%** cut on build/test commands · **65.87%** cut on source file reads.

### 31 Multi-Domain Tasks (`247,538` tokens, `111` required facts)

| Engine | Tokens Removed | Remaining Tokens | Required Facts Kept | Cold CLI p50 | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pare`** | **`89.47%`** | **`26,056` (`−28.4%`)** | **`111 / 111` (100%)** | **`1.98 ms` (`25×` faster)** | **100% untouched + recall** |
| `Caveman 5.1 (trim-2)` | `85.29%` | `36,413` | `111 / 111` (100%) | `~50.0 ms` | Lossy rewrite |

### Live Long-Horizon Agent Sessions

<div align="center">
  <img src="assets/context-runway.png" alt="~1.7x longer context runway before compaction with pare" width="100%" />
</div>

Across live paid multi-file repository tasks (all **3 / 3 tasks solved** in both direct and `pare` arms):
- **43–61% fewer tool tokens sent on the wire** across Claude Haiku (`60.8%`), Sonnet (`45.6%`), and Opus (`42.6%`).
- **~1.7× longer context runway** before hitting the compaction wall.
- **Up to −41.1% billed API cost** on long runs, **12.5% faster** wall-clock completion (`336s` vs `384s`), and **only 1 recall needed** across 3 full multi-file tasks.
- **0 prompt-cache breaks** across every tested model tier.

---

## How It Works

<div align="center">
  <img src="assets/architecture.png" alt="Eight teacher models distilled to 7,616 tiny trees in 17 MB, running in 1.615 ms in pure Rust + AVX2" width="100%" />
</div>

```mermaid
flowchart LR
    A["Files, Searches &<br/>Build / Test Logs"] --> B["Structure + Shield<br/>45 langs · 25+ runners<br/>errors always pinned"]
    B --> C["128 Signals + 7,616 Trees<br/>17 MB embedded · AVX2<br/>1.6 ms / 1,000 lines"]
    C --> D["Coding Agent<br/>only what matters,<br/>100% untouched"]
    C -. "folded lines stored locally" .-> E["pare recall hN<br/>instant 1-step restore"]
    E -. "on demand" .-> D
```

1. **Structure & safety first.** `pare` understands 45+ programming/config languages and 25+ build, test, and CI runners. Compiler errors, test failures, stack traces, panics, and prompt-injection guards are pinned before any scoring happens.
2. **Distilled local scoring.** We trained 8 teacher models (`XGBoost`, `CatBoost`, `LightGBM`, `ResMLP`, `CatLex`, `RoPE`, `ModernBERT-large`, `Qwen2.5-Coder 7B`) on an RTX PRO 6000 (96 GB Blackwell) and distilled them into **7,616 quantized decision trees** (`17 MB`), aligned to 64 bytes directly inside the binary for zero model loading delay.
3. **Pure Rust + hand-written AVX2.** Extracts 128 per-line signals in `0.985 ms` and runs tree inference in `0.630 ms` (`1.615 ms` total per 1,000 lines) with zero external crates.
4. **Local instant recall.** Every folded block is saved locally in your session store under a short handle (`h1`, `p3`), ready for instant full or line-range recall.

---

## Proxy Reference

<details>
<summary><strong>Expand full <code>pare proxy</code> flags, endpoints, and environment variables</strong></summary>

```bash
pare proxy \
  --listen 127.0.0.1:4141 \
  --upstream https://api.anthropic.com \
  --openai-upstream https://api.openai.com \
  --session proxy
```

**Built-in proxy protections:**
- **Multi-protocol on one port:** Anthropic `/v1/messages`, OpenAI `/v1/responses`, and `/v1/chat/completions` (plus `/openai/v1/*`).
- **Cross-turn deduplication & deltas:** Repeated identical reads collapse to a 1-line recall handle (`pare recall pN`); edited re-reads keep changed lines untouched and fold unchanged context.
- **Fail-safe defaults:** Refuses non-loopback bind without `--auth-token`; retries upstream `4xx` responses once with the unmodified original body; skips `pare recall` outputs to prevent recall loops.

| Option / Endpoint / Env | Default / Description |
| :--- | :--- |
| `--listen <ADDR>` (`PARE_PROXY_LISTEN`) | Local bind address (`127.0.0.1:4141`) |
| `--upstream <URL>` (`PARE_UPSTREAM`) | Anthropic upstream URL (`https://api.anthropic.com`) |
| `--openai-upstream <URL>` (`PARE_OPENAI_UPSTREAM`) | OpenAI upstream URL (`https://api.openai.com`) |
| `--auth-token <TOKEN>` (`PARE_PROXY_TOKEN`) | Required when binding non-loopback interfaces |
| `--mode <MODE>` | `compress` (default), `observe`, or `passthrough` (`PARE_RAW=1` forces passthrough) |
| `--aged-compaction-budget-tokens <N>` | Opt-in budget-triggered aged turn compaction (`0` = off) |
| `--aged-compaction-ttl-sec <SEC>` | Opt-in idle-TTL aged turn compaction (`0` = off) |
| `--tls-backend <MODE>` | Outbound HTTPS backend: `auto`, `curl`, or `openssl-pool` |
| `--session <ID>` (`PARE_PROXY_SESSION`) | Recall storage namespace (`proxy`) |
| `GET /healthz` | Health check (`200 OK` JSON) |
| `GET /pare/stats` | Live proxy compression, dedup, and token-savings metrics |

</details>

---

## CLI Reference

<details>
<summary><strong>Expand full CLI commands and examples</strong></summary>

```bash
# Filter stdin from any pipe or custom tool
pare filter --kind file_read --path src/lib.rs --context "fix parse_header" < src/lib.rs
pare filter --kind search --cmd "rg parse_header" < grep_out.txt
pare filter --kind command --cmd "pytest -v" --exit-code 1 < test_out.txt

# Direct file read, search, and command execution
pare read --focus parse_header --lines 1:300 --context "fix header parsing" src/lib.rs
pare search --focus parse_header parse_header src/
pare run -- cargo test

# Instant recall (CLI h<N> and proxy p<N> handles, with optional line ranges)
pare recall h1
pare recall h1:1-40
pare get p3:25-60

# Guide what stays in focus across commands
pare focus --path src/lib.rs --sym parse_header,HeaderError

# View session savings & recall stats (alias: `pare gain`)
pare stats

# Run MCP server or shell hook
pare mcp [--session ID]
pare hook <claude|antigravity>

# Bypass trimming completely for one command
PARE_RAW=1 cargo test
pare read --raw src/lib.rs
```

</details>

---

## Supported Languages & Runners

<details>
<summary><strong>45+ source/config languages, 25+ build &amp; test runners, and structured formats</strong></summary>

- **Systems:** Rust, C, C++, Go, Zig
- **JVM, .NET & Mobile:** Java, C#, Kotlin, Swift, Scala, Dart
- **Scripting & Web:** Python, TypeScript / TSX, JavaScript, Ruby, PHP, Lua, Perl, Julia, R, HTML, CSS / SCSS, Vue, Svelte
- **Functional:** Elixir, Erlang, Haskell, OCaml, Clojure, Gleam
- **Shell & Infrastructure:** Bash, PowerShell, Nix, SQL, HCL / Terraform, Dockerfile, CMake, Makefile
- **Config, Schemas & Hardware:** YAML, TOML, JSON, NDJSON, CSV / TSV, OpenAPI, Protobuf, GraphQL, Prisma, Solidity, Verilog
- **Build, Test & CI Runners:** Cargo, pytest, ruff, mypy, uv, vitest, jest, bun, pnpm, tsc, eslint, biome, `go test`/`go build`, Maven, Gradle, dotnet, Docker / Compose, kubectl, helm, Terraform / OpenTofu, Git & CI logs

</details>

---

## FAQ

<details>
<summary><strong>Does pare rewrite or summarize anything?</strong></summary>

No. Every line is either kept exactly as it appeared in the original output or folded away behind a recall handle. `pare` never rewords code, file paths, numbers, or error messages.
</details>

<details>
<summary><strong>What if pare hides a line my agent ends up needing?</strong></summary>

Compiler errors, test failures, stack traces, and panics are always pinned. For anything else, your agent runs `pare recall h1` (or `pare recall h1:25-40` for a slice) to restore the hidden lines untouched, or bypasses trimming with `--raw` / `PARE_RAW=1`.
</details>

<details>
<summary><strong>Does the proxy break prompt caching?</strong></summary>

No. By default, `pare proxy` only trims newly appended tool results and leaves earlier turns identical, keeping Anthropic and OpenAI prompt caches warm.
</details>

<details>
<summary><strong>Does anything leave my machine?</strong></summary>

Only the API requests your agent already sends. `pare` makes zero cloud calls of its own, runs no external LLM, and collects zero telemetry.
</details>

---

## License

MIT. See [LICENSE](LICENSE) and [LICENSES.md](LICENSES.md). Zero third-party runtime dependencies.
