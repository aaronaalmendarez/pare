use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{self, Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cmd_filter::filter_command_output_with_query;
use crate::code_fold::filter_file_read_with_range_and_query;
use crate::delta::{compute_delta_spans, DeltaSpan};
use crate::json::{
    decode_str_span, find_field_span, parse as parse_json, scan_array_elements, scan_root_object,
    splice_string_spans, write_escaped_str, JsonSpan,
};
use crate::model::SalienceModel;
use crate::query::{CompiledQuery, QueryScores};
use crate::search_filter::filter_search_output_with_query;
use crate::session::{
    fnv1a64, format_marker, normalize_file_key, push_u64, push_usize, sanitize_session_id,
    sanitize_summary_detail, state_root, Session,
};

const MAX_ACTIVE_CONNS: usize = 64;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_REWRITE_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_HARD_BODY_BYTES: usize = 128 * 1024 * 1024;
const MIN_COMPRESS_INPUT_BYTES: usize = 512;
const MIN_SAVED_BYTES: usize = 128;
const MIN_SAVED_PCT: usize = 15;
const MAX_MEMO_ENTRIES: usize = 16_384;
const MAX_MEMO_BYTES: usize = 64 * 1024 * 1024;
const MAX_WAL_BYTES: u64 = 32 * 1024 * 1024;
const MAX_POOL_CONNS: usize = 8;
const POOL_IDLE_TTL_SECS: u64 = 45;
const RECENT_CALL_META_CAP: usize = 2048;
const RECENT_CALL_META_TTL_SECS: u64 = 30 * 60;
const MAX_TOOL_INPUT_PARSE_BYTES: usize = 16 * 1024;
const MAX_USER_QUERY_BYTES: usize = 16 * 1024;
const MAX_ASSISTANT_INTENT_BYTES: usize = 300;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyMode {
    Compress,
    Observe,
    Passthrough,
}

impl ProxyMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProxyMode::Compress => "compress",
            ProxyMode::Observe => "observe",
            ProxyMode::Passthrough => "passthrough",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compress" => Ok(ProxyMode::Compress),
            "observe" | "dry-run" => Ok(ProxyMode::Observe),
            "passthrough" | "raw" => Ok(ProxyMode::Passthrough),
            other => Err(format!("invalid --mode '{}' (expected compress|observe|passthrough)", other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsBackend {
    Auto,
    Curl,
    OpenSslPool,
}

impl TlsBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            TlsBackend::Auto => "auto",
            TlsBackend::Curl => "curl",
            TlsBackend::OpenSslPool => "openssl-pool",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(TlsBackend::Auto),
            "curl" => Ok(TlsBackend::Curl),
            "openssl-pool" | "openssl" => Ok(TlsBackend::OpenSslPool),
            other => Err(format!("invalid --tls-backend '{}' (expected auto|curl|openssl-pool)", other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

impl UpstreamUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let (scheme, rest) = if let Some(r) = s.strip_prefix("https://") {
            ("https".to_string(), r)
        } else if let Some(r) = s.strip_prefix("http://") {
            ("http".to_string(), r)
        } else {
            return Err(format!("upstream URL must start with http:// or https://: '{}'", raw));
        };

        let (authority, path_raw) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if authority.is_empty() || authority.contains('@') {
            return Err(format!("invalid upstream authority in '{}'", raw));
        }

        let default_port = if scheme == "https" { 443 } else { 80 };
        let (host, port) = if let Some(r) = authority.strip_prefix('[') {
            let end = r.find(']').ok_or_else(|| format!("unclosed IPv6 host in '{}'", raw))?;
            let h = &r[..end];
            let after = &r[end + 1..];
            let p = if after.is_empty() {
                default_port
            } else if let Some(ps) = after.strip_prefix(':') {
                ps.parse::<u16>().map_err(|_| format!("invalid port in '{}'", raw))?
            } else {
                return Err(format!("invalid IPv6 authority in '{}'", raw));
            };
            (h.to_string(), p)
        } else if let Some((h, ps)) = authority.rsplit_once(':') {
            let p = ps.parse::<u16>().map_err(|_| format!("invalid port in '{}'", raw))?;
            (h.to_string(), p)
        } else {
            (authority.to_string(), default_port)
        };

        if host.is_empty() || host.bytes().any(|b| b <= 0x20 || b == b'\r' || b == b'\n') {
            return Err(format!("invalid upstream host in '{}'", raw));
        }
        let base_path = path_raw.trim_end_matches('/').to_string();
        Ok(UpstreamUrl {
            scheme,
            host,
            port,
            base_path,
        })
    }

    pub fn host_header(&self) -> String {
        let is_default = (self.scheme == "https" && self.port == 443)
            || (self.scheme == "http" && self.port == 80);
        if self.host.contains(':') {
            if is_default {
                format!("[{}]", self.host)
            } else {
                format!("[{}]:{}", self.host, self.port)
            }
        } else if is_default {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    pub fn full_url(&self, request_target: &str) -> String {
        let mut out = String::with_capacity(self.host.len() + request_target.len() + 24);
        out.push_str(&self.scheme);
        out.push_str("://");
        out.push_str(&self.host_header());
        out.push_str(&self.base_path);
        if !request_target.starts_with('/') {
            out.push('/');
        }
        out.push_str(request_target);
        out
    }

    pub fn display_origin(&self) -> String {
        format!("{}://{}{}", self.scheme, self.host_header(), self.base_path)
    }

    pub fn is_https(&self) -> bool {
        self.scheme == "https"
    }
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub listen: String,
    pub upstream: UpstreamUrl,
    pub openai_upstream: UpstreamUrl,
    pub explicit_upstream: bool,
    pub explicit_openai_upstream: bool,
    pub tls_backend: TlsBackend,
    pub mode: ProxyMode,
    pub session_ns: String,
    pub auth_token: Option<String>,
    pub max_body_bytes: usize,
    pub connect_timeout_ms: u64,
    pub header_timeout_ms: u64,
    pub idle_timeout_sec: u64,
    pub aged_compaction_ttl_sec: u64,
    pub aged_compaction_budget_tokens: u64,
    pub quiet: bool,
    pub force_curl_http: bool,
    pub state_dir_override: Option<PathBuf>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        ProxyConfig {
            listen: "127.0.0.1:4141".to_string(),
            upstream: UpstreamUrl::parse("https://api.anthropic.com").unwrap(),
            openai_upstream: UpstreamUrl::parse("https://api.openai.com").unwrap(),
            explicit_upstream: false,
            explicit_openai_upstream: false,
            tls_backend: TlsBackend::Auto,
            mode: ProxyMode::Compress,
            session_ns: "proxy".to_string(),
            auth_token: None,
            max_body_bytes: DEFAULT_MAX_REWRITE_BODY_BYTES,
            connect_timeout_ms: 15_000,
            header_timeout_ms: 900_000,
            idle_timeout_sec: 0,
            aged_compaction_ttl_sec: 0,
            aged_compaction_budget_tokens: 0,
            quiet: false,
            force_curl_http: false,
            state_dir_override: None,
        }
    }
}

impl ProxyConfig {
    pub fn proxy_state_dir(&self) -> PathBuf {
        let root = self
            .state_dir_override
            .clone()
            .unwrap_or_else(state_root);
        root.join(sanitize_session_id(&self.session_ns))
    }

    pub fn effective_tls_backend(&self) -> TlsBackend {
        match self.tls_backend {
            TlsBackend::Curl => TlsBackend::Curl,
            TlsBackend::OpenSslPool => {
                if cfg!(target_os = "linux") && !has_env_proxy() && openssl_available() {
                    TlsBackend::OpenSslPool
                } else {
                    TlsBackend::Curl
                }
            }
            TlsBackend::Auto => TlsBackend::Curl,
        }
    }
}

fn has_env_proxy() -> bool {
    for k in ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"] {
        if env::var(k).ok().filter(|v| !v.is_empty()).is_some() {
            return true;
        }
    }
    false
}

fn openssl_available() -> bool {
    Command::new("openssl")
        .arg("version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub fn is_loopback_listen(addr: &str) -> bool {
    let trimmed = addr.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            let host = &rest[..end];
            return host == "::1" || host == "0:0:0:0:0:0:0:1";
        }
        return false;
    }
    let host = match trimmed.rsplit_once(':') {
        Some((h, _)) => h,
        None => trimmed,
    };
    host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || host == "::1"
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= (ba ^ bb) as usize;
    }
    diff == 0
}

fn print_proxy_help() {
    eprintln!(
        "pare proxy {}: zero-dependency cache-safe local HTTP API proxy

USAGE:
  pare proxy [OPTIONS]

OPTIONS:
  --listen <ADDR>                  Bind address (default: 127.0.0.1:4141; env: PARE_PROXY_LISTEN)
  --upstream <URL>                 Default / Anthropic upstream (default: https://api.anthropic.com; env: PARE_UPSTREAM)
  --openai-upstream <URL>          OpenAI upstream for /v1/responses, /v1/chat/completions & /openai/* (default: https://api.openai.com; env: PARE_OPENAI_UPSTREAM)
  --tls-backend <MODE>             Outbound HTTPS backend: auto | curl | openssl-pool (default: auto)
  --mode <MODE>                    compress | observe | passthrough (default: compress)
  --session <ID>                   Blob store namespace (default: proxy)
  --auth-token <TOKEN>             Required if --listen is non-loopback (env: PARE_PROXY_TOKEN)
  --max-body-mb <N>                Max request body size eligible for rewrite (default: 32)
  --connect-timeout-ms <MS>        Upstream TCP/TLS connect timeout (default: 15000)
  --header-timeout-ms <MS>         Upstream response-header timeout (default: 900000)
  --idle-timeout-sec <SEC>         Optional auto-exit after idle period (default: 0 = never)
  --aged-compaction-ttl-sec <SEC>  Opt-in TTL-aligned aged-turn compaction after idle gap (default: 0 = off)
  --aged-compaction-budget-tokens <N>
                                   Opt-in mid-session budget-triggered aged compaction governed by cache break-even law (default: 0 = off)
  --quiet                          Suppress per-request summary logs on stderr
  -h, --help                       Show this help

ENDPOINTS:
  GET /healthz                     Liveness probe (200 OK JSON)
  GET /pare/stats                  Live proxy telemetry & token-savings JSON

ENV:
  PARE_PROXY_SESSION               Proxy session namespace read by 'pare recall p<N>' (default: proxy)
  PARE_RAW=1                       Force passthrough mode (bypass all compression)",
        env!("CARGO_PKG_VERSION")
    );
}

pub fn parse_proxy_args(args: &[String]) -> Result<Option<ProxyConfig>, String> {
    let mut cfg = ProxyConfig::default();

    if let Ok(v) = env::var("PARE_PROXY_LISTEN") {
        if !v.trim().is_empty() {
            cfg.listen = v;
        }
    }
    if let Ok(v) = env::var("PARE_UPSTREAM") {
        if !v.trim().is_empty() {
            cfg.upstream = UpstreamUrl::parse(&v)?;
            cfg.explicit_upstream = true;
        }
    }
    if let Ok(v) = env::var("PARE_OPENAI_UPSTREAM") {
        if !v.trim().is_empty() {
            cfg.openai_upstream = UpstreamUrl::parse(&v)?;
            cfg.explicit_openai_upstream = true;
        }
    }
    if let Ok(v) = env::var("PARE_PROXY_TOKEN") {
        if !v.is_empty() {
            cfg.auth_token = Some(v);
        }
    }
    if env::var("PARE_RAW").ok().as_deref() == Some("1") {
        cfg.mode = ProxyMode::Passthrough;
    }

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", name))
        };
        match arg {
            "-h" | "--help" => {
                print_proxy_help();
                return Ok(None);
            }
            "--listen" => cfg.listen = next_val(&mut i, "--listen")?,
            "--upstream" => {
                let u = next_val(&mut i, "--upstream")?;
                cfg.upstream = UpstreamUrl::parse(&u)?;
                cfg.explicit_upstream = true;
            }
            "--openai-upstream" => {
                let u = next_val(&mut i, "--openai-upstream")?;
                cfg.openai_upstream = UpstreamUrl::parse(&u)?;
                cfg.explicit_openai_upstream = true;
            }
            "--tls-backend" => {
                let b = next_val(&mut i, "--tls-backend")?;
                cfg.tls_backend = TlsBackend::parse(&b)?;
            }
            "--mode" => {
                let m = next_val(&mut i, "--mode")?;
                cfg.mode = ProxyMode::parse(&m)?;
            }
            "--session" => cfg.session_ns = next_val(&mut i, "--session")?,
            "--auth-token" => {
                let t = next_val(&mut i, "--auth-token")?;
                cfg.auth_token = if t.is_empty() { None } else { Some(t) };
            }
            "--max-body-mb" => {
                let s = next_val(&mut i, "--max-body-mb")?;
                let mb = s.parse::<usize>().map_err(|_| format!("invalid --max-body-mb '{}'", s))?;
                cfg.max_body_bytes = mb.saturating_mul(1024 * 1024).clamp(64 * 1024, MAX_HARD_BODY_BYTES);
            }
            "--connect-timeout-ms" => {
                let s = next_val(&mut i, "--connect-timeout-ms")?;
                cfg.connect_timeout_ms = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --connect-timeout-ms '{}'", s))?;
            }
            "--header-timeout-ms" => {
                let s = next_val(&mut i, "--header-timeout-ms")?;
                cfg.header_timeout_ms = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --header-timeout-ms '{}'", s))?;
            }
            "--idle-timeout-sec" => {
                let s = next_val(&mut i, "--idle-timeout-sec")?;
                cfg.idle_timeout_sec = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --idle-timeout-sec '{}'", s))?;
            }
            "--aged-compaction-ttl-sec" => {
                let s = next_val(&mut i, "--aged-compaction-ttl-sec")?;
                cfg.aged_compaction_ttl_sec = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --aged-compaction-ttl-sec '{}'", s))?;
            }
            "--aged-compaction-budget-tokens" => {
                let s = next_val(&mut i, "--aged-compaction-budget-tokens")?;
                cfg.aged_compaction_budget_tokens = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --aged-compaction-budget-tokens '{}'", s))?;
            }
            "--quiet" => cfg.quiet = true,
            "--force-curl" => cfg.force_curl_http = true,
            other => return Err(format!("unknown pare proxy option: '{}'", other)),
        }
        i += 1;
    }

    if !is_loopback_listen(&cfg.listen) && cfg.auth_token.as_deref().unwrap_or("").is_empty() {
        return Err(format!(
            "refusing to bind non-loopback address '{}' without --auth-token or PARE_PROXY_TOKEN",
            cfg.listen
        ));
    }

    Ok(Some(cfg))
}

pub fn run_proxy_cli(args: &[String]) {
    let cfg = match parse_proxy_args(args) {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            eprintln!("pare proxy error: {}", e);
            process::exit(2);
        }
    };

    let server = match ProxyServer::bind(cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("pare proxy startup error: {}", e);
            process::exit(1);
        }
    };

    if let Err(e) = server.run_blocking() {
        eprintln!("pare proxy runtime error: {}", e);
        process::exit(1);
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut chunks = data.chunks_exact(64);
    for block in &mut chunks {
        sha256_compress(&mut h, block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut h, &tail[..64]);
    if total_tail == 128 {
        sha256_compress(&mut h, &tail[64..128]);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_compress(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

pub type ContentHash128 = [u8; 16];

fn content_hash_128(bytes: &[u8]) -> ContentHash128 {
    let digest = sha256(bytes);
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

fn create_dir_private(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut b = fs::DirBuilder::new();
        b.recursive(true).mode(0o700);
        b.create(dir)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

fn open_secret_file_new(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Hash, Eq, PartialEq, Clone, Debug)]
struct ToolIdKey {
    tool_use_id: String,
    content_hash: ContentHash128,
}

#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
struct ContentQueryKey {
    content_hash: ContentHash128,
    query_hash: u64,
    scope_hash: u64,
}

#[derive(Clone, Debug)]
enum MemoDecision {
    Compressed(Arc<String>),
    KeepRaw,
}

#[derive(Clone)]
struct MemoRecord {
    tool_use_id: Option<String>,
    content_hash: ContentHash128,
    query_hash: u64,
    scope_hash: u64,
    decision: MemoDecision,
    last_seq: u64,
}

struct PrefixMemo {
    by_tool_id: HashMap<ToolIdKey, usize>,
    by_content_query: HashMap<ContentQueryKey, usize>,
    records: HashMap<usize, MemoRecord>,
    next_slot: usize,
    seq: u64,
    total_bytes: usize,
    wal_path: PathBuf,
    last_request_epoch: u64,
    request_counter: u64,
    last_budget_epoch_req: u64,
}

impl PrefixMemo {
    fn open(dir: &Path) -> Self {
        let _ = create_dir_private(dir);
        let wal_path = dir.join("prefix_memo.bin");
        let mut memo = PrefixMemo {
            by_tool_id: HashMap::new(),
            by_content_query: HashMap::new(),
            records: HashMap::new(),
            next_slot: 1,
            seq: 1,
            total_bytes: 0,
            wal_path,
            last_request_epoch: 0,
            request_counter: 0,
            last_budget_epoch_req: 0,
        };
        memo.load_wal();
        memo
    }

    fn lookup(
        &mut self,
        tool_use_id: Option<&str>,
        content_hash: ContentHash128,
        query_hash: u64,
        scope_hash: u64,
    ) -> Option<MemoDecision> {
        if let Some(tid) = tool_use_id {
            let tk = ToolIdKey {
                tool_use_id: tid.to_string(),
                content_hash,
            };
            if let Some(&slot) = self.by_tool_id.get(&tk) {
                if let Some(rec) = self.records.get_mut(&slot) {
                    self.seq = self.seq.saturating_add(1);
                    rec.last_seq = self.seq;
                    return Some(rec.decision.clone());
                }
            }
        }
        let cqk = ContentQueryKey {
            content_hash,
            query_hash,
            scope_hash,
        };
        if let Some(&slot) = self.by_content_query.get(&cqk) {
            if let Some(rec) = self.records.get_mut(&slot) {
                self.seq = self.seq.saturating_add(1);
                rec.last_seq = self.seq;
                let dec = rec.decision.clone();
                if let Some(tid) = tool_use_id {
                    let tk = ToolIdKey {
                        tool_use_id: tid.to_string(),
                        content_hash,
                    };
                    self.by_tool_id.insert(tk, slot);
                }
                return Some(dec);
            }
        }
        None
    }

    fn insert(
        &mut self,
        tool_use_id: Option<String>,
        content_hash: ContentHash128,
        query_hash: u64,
        scope_hash: u64,
        decision: MemoDecision,
        persist: bool,
    ) {
        self.insert_inner(
            tool_use_id.clone(),
            content_hash,
            query_hash,
            scope_hash,
            decision.clone(),
        );
        if persist {
            self.append_wal(
                tool_use_id.as_deref(),
                content_hash,
                query_hash,
                scope_hash,
                &decision,
            );
        }
    }

    fn insert_inner(
        &mut self,
        tool_use_id: Option<String>,
        content_hash: ContentHash128,
        query_hash: u64,
        scope_hash: u64,
        decision: MemoDecision,
    ) {
        let added_bytes = match &decision {
            MemoDecision::Compressed(s) => s.len(),
            MemoDecision::KeepRaw => 0,
        };

        if let Some(ref tid) = tool_use_id {
            let tk = ToolIdKey {
                tool_use_id: tid.clone(),
                content_hash,
            };
            if let Some(&slot) = self.by_tool_id.get(&tk) {
                if let Some(rec) = self.records.get_mut(&slot) {
                    if let MemoDecision::Compressed(ref old) = rec.decision {
                        self.total_bytes = self.total_bytes.saturating_sub(old.len());
                    }
                    self.total_bytes = self.total_bytes.saturating_add(added_bytes);
                    self.seq = self.seq.saturating_add(1);
                    rec.decision = decision;
                    rec.last_seq = self.seq;
                    return;
                }
            }
        }

        let slot = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        self.seq = self.seq.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(added_bytes);

        if let Some(ref tid) = tool_use_id {
            self.by_tool_id.insert(
                ToolIdKey {
                    tool_use_id: tid.clone(),
                    content_hash,
                },
                slot,
            );
        }
        self.by_content_query.insert(
            ContentQueryKey {
                content_hash,
                query_hash,
                scope_hash,
            },
            slot,
        );
        self.records.insert(
            slot,
            MemoRecord {
                tool_use_id,
                content_hash,
                query_hash,
                scope_hash,
                decision,
                last_seq: self.seq,
            },
        );

        self.evict_if_needed();
    }

    fn evict_if_needed(&mut self) {
        if self.records.len() <= MAX_MEMO_ENTRIES && self.total_bytes <= MAX_MEMO_BYTES {
            return;
        }
        let mut order: Vec<(u64, usize)> = self
            .records
            .iter()
            .map(|(&slot, rec)| (rec.last_seq, slot))
            .collect();
        order.sort_unstable_by_key(|&(seq, _)| seq);

        let target_entries = (MAX_MEMO_ENTRIES * 3) / 4;
        let target_bytes = (MAX_MEMO_BYTES * 3) / 4;
        for (_, slot) in order {
            if self.records.len() <= target_entries && self.total_bytes <= target_bytes {
                break;
            }
            if let Some(rec) = self.records.remove(&slot) {
                if let MemoDecision::Compressed(ref s) = rec.decision {
                    self.total_bytes = self.total_bytes.saturating_sub(s.len());
                }
                if let Some(ref tid) = rec.tool_use_id {
                    let tk = ToolIdKey {
                        tool_use_id: tid.clone(),
                        content_hash: rec.content_hash,
                    };
                    if self.by_tool_id.get(&tk) == Some(&slot) {
                        self.by_tool_id.remove(&tk);
                    }
                }
                let cqk = ContentQueryKey {
                    content_hash: rec.content_hash,
                    query_hash: rec.query_hash,
                    scope_hash: rec.scope_hash,
                };
                if self.by_content_query.get(&cqk) == Some(&slot) {
                    self.by_content_query.remove(&cqk);
                }
            }
        }
    }

    fn encode_record(
        buf: &mut Vec<u8>,
        tool_use_id: Option<&str>,
        content_hash: ContentHash128,
        query_hash: u64,
        scope_hash: u64,
        decision: &MemoDecision,
    ) {
        let (tag, comp_bytes): (u8, &[u8]) = match decision {
            MemoDecision::Compressed(s) => (1u8, s.as_bytes()),
            MemoDecision::KeepRaw => (0u8, b""),
        };
        let tid_bytes = tool_use_id.unwrap_or("").as_bytes();
        let tid_len = tid_bytes.len().min(u16::MAX as usize);
        if comp_bytes.len() > u32::MAX as usize {
            return;
        }
        buf.push(tag);
        buf.extend_from_slice(&content_hash);
        buf.extend_from_slice(&query_hash.to_le_bytes());
        buf.extend_from_slice(&scope_hash.to_le_bytes());
        buf.extend_from_slice(&(tid_len as u16).to_le_bytes());
        buf.extend_from_slice(&tid_bytes[..tid_len]);
        buf.extend_from_slice(&(comp_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(comp_bytes);
    }

    fn append_wal(
        &mut self,
        tool_use_id: Option<&str>,
        content_hash: ContentHash128,
        query_hash: u64,
        scope_hash: u64,
        decision: &MemoDecision,
    ) {
        if let Some(parent) = self.wal_path.parent() {
            let _ = create_dir_private(parent);
        }
        let exists_nonempty = fs::metadata(&self.wal_path)
            .map(|m| m.len() >= 4)
            .unwrap_or(false);
        let file_len = fs::metadata(&self.wal_path).map(|m| m.len()).unwrap_or(0);
        if file_len > MAX_WAL_BYTES {
            self.compact_wal();
            return;
        }
        let mut buf = Vec::with_capacity(64);
        if !exists_nonempty {
            buf.extend_from_slice(b"PMM1");
        }
        Self::encode_record(
            &mut buf,
            tool_use_id,
            content_hash,
            query_hash,
            scope_hash,
            decision,
        );
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.wal_path)
        {
            let _ = f.write_all(&buf);
        }
    }

    fn compact_wal(&self) {
        let mut buf = Vec::with_capacity(self.total_bytes.saturating_add(4096));
        buf.extend_from_slice(b"PMM1");
        for rec in self.records.values() {
            Self::encode_record(
                &mut buf,
                rec.tool_use_id.as_deref(),
                rec.content_hash,
                rec.query_hash,
                rec.scope_hash,
                &rec.decision,
            );
        }
        let tmp = self.wal_path.with_extension(format!("bin.{}.tmp", process::id()));
        if fs::write(&tmp, &buf).is_ok() && fs::rename(&tmp, &self.wal_path).is_err() {
            let _ = fs::write(&self.wal_path, &buf);
            let _ = fs::remove_file(&tmp);
        }
    }

    fn load_wal(&mut self) {
        let bytes = match fs::read(&self.wal_path) {
            Ok(b) if b.len() >= 4 && &b[..4] == b"PMM1" => b,
            _ => return,
        };
        let mut pos = 4usize;
        while pos < bytes.len() {

            let hdr_end = match pos.checked_add(35) {
                Some(e) if e <= bytes.len() => e,
                _ => break,
            };
            let tag = bytes[pos];
            let mut ch = [0u8; 16];
            ch.copy_from_slice(&bytes[pos + 1..pos + 17]);
            let qh = u64::from_le_bytes([
                bytes[pos + 17],
                bytes[pos + 18],
                bytes[pos + 19],
                bytes[pos + 20],
                bytes[pos + 21],
                bytes[pos + 22],
                bytes[pos + 23],
                bytes[pos + 24],
            ]);
            let sh = u64::from_le_bytes([
                bytes[pos + 25],
                bytes[pos + 26],
                bytes[pos + 27],
                bytes[pos + 28],
                bytes[pos + 29],
                bytes[pos + 30],
                bytes[pos + 31],
                bytes[pos + 32],
            ]);
            let tid_len = u16::from_le_bytes([bytes[pos + 33], bytes[pos + 34]]) as usize;
            let tid_end = match hdr_end.checked_add(tid_len) {
                Some(e) if e <= bytes.len() => e,
                _ => break,
            };
            let tid_str = match std::str::from_utf8(&bytes[hdr_end..tid_end]) {
                Ok(s) => s,
                Err(_) => break,
            };
            let clen_end = match tid_end.checked_add(4) {
                Some(e) if e <= bytes.len() => e,
                _ => break,
            };
            let comp_len = u32::from_le_bytes([
                bytes[tid_end],
                bytes[tid_end + 1],
                bytes[tid_end + 2],
                bytes[tid_end + 3],
            ]) as usize;
            let comp_end = match clen_end.checked_add(comp_len) {
                Some(e) if e <= bytes.len() => e,
                _ => break,
            };
            let decision = match tag {
                0 => MemoDecision::KeepRaw,
                1 => match std::str::from_utf8(&bytes[clen_end..comp_end]) {
                    Ok(s) => MemoDecision::Compressed(Arc::new(s.to_string())),
                    Err(_) => break,
                },
                _ => break,
            };
            let tool_use_id = if tid_str.is_empty() {
                None
            } else {
                Some(tid_str.to_string())
            };
            self.insert_inner(tool_use_id, ch, qh, sh, decision);
            pos = comp_end;
        }
    }
}

struct ProxyBlobStore {
    dir: PathBuf,
    next_id: u64,
}

impl ProxyBlobStore {
    fn open(dir: PathBuf) -> Self {
        let _ = create_dir_private(&dir);
        let mut max_id = 0u64;
        let idx_path = dir.join("blobs.idx");
        if let Ok(idx_str) = fs::read_to_string(&idx_path) {
            for line in idx_str.lines() {
                if let Some(h) = line.split('\t').next() {
                    if let Some(num_s) = h.strip_prefix('p') {
                        if let Ok(n) = num_s.parse::<u64>() {
                            if n > max_id {
                                max_id = n;
                            }
                        }
                    }
                }
            }
        }
        ProxyBlobStore {
            dir,
            next_id: max_id.saturating_add(1),
        }
    }

    fn alloc_handle(&mut self) -> String {
        let n = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mut s = String::with_capacity(12);
        s.push('p');
        push_u64(&mut s, n);
        s
    }

    fn store_raw_blob(&mut self, content: &str) -> Result<String, String> {
        let _ = create_dir_private(&self.dir);
        let dat_path = self.dir.join("blobs.dat");
        let idx_path = self.dir.join("blobs.idx");

        let mut dat_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&dat_path)
            .map_err(|e| format!("open proxy blobs.dat: {}", e))?;
        let base_off = dat_file.seek(SeekFrom::End(0)).unwrap_or(0);
        let bytes = content.as_bytes();
        if !bytes.is_empty() {
            dat_file
                .write_all(bytes)
                .map_err(|e| format!("write proxy blobs.dat: {}", e))?;
        }

        let p_id = self.alloc_handle();
        let mut line = String::with_capacity(p_id.len() + 28);
        line.push_str(&p_id);
        line.push('\t');
        push_u64(&mut line, base_off);
        line.push('\t');
        push_usize(&mut line, bytes.len());
        line.push('\n');

        let mut idx_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&idx_path)
            .map_err(|e| format!("open proxy blobs.idx: {}", e))?;
        idx_file
            .write_all(line.as_bytes())
            .map_err(|e| format!("write proxy blobs.idx: {}", e))?;

        Ok(p_id)
    }

    fn find_handle_byte_len(&self, handle: &str) -> Option<usize> {
        let idx_str = fs::read_to_string(self.dir.join("blobs.idx")).ok()?;
        let mut found = None;
        for line in idx_str.lines() {
            let mut parts = line.split('\t');
            if parts.next() == Some(handle) {
                if let (Some(_off), Some(len_s)) = (parts.next(), parts.next()) {
                    if let Ok(len) = len_s.parse::<usize>() {
                        found = Some(len);
                    }
                }
            }
        }
        found
    }

    fn commit_staged_blobs(&mut self, stage_dir: &Path, filtered: &str) -> Result<String, String> {
        let referenced = collect_referenced_h_handles(filtered);
        if referenced.is_empty() {
            return Ok(filtered.to_string());
        }
        let stage_idx_path = stage_dir.join("blobs.idx");
        let stage_dat_path = stage_dir.join("blobs.dat");
        let idx_str = match fs::read_to_string(&stage_idx_path) {
            Ok(s) if !s.is_empty() => s,
            _ => return Ok(filtered.to_string()),
        };
        let dat_bytes = fs::read(&stage_dat_path).unwrap_or_default();

        let _ = create_dir_private(&self.dir);
        let dat_path = self.dir.join("blobs.dat");
        let idx_path = self.dir.join("blobs.idx");

        let mut dat_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&dat_path)
            .map_err(|e| format!("open proxy blobs.dat: {}", e))?;
        let mut cur_off = dat_file.seek(SeekFrom::End(0)).unwrap_or(0);

        let mut h_to_p: HashMap<String, String> = HashMap::new();
        let mut out_idx = String::with_capacity(idx_str.len() + 64);

        for line in idx_str.lines() {
            let mut parts = line.split('\t');
            let (Some(h_id), Some(off_s), Some(len_s)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if !referenced.contains(h_id) {
                continue;
            }
            let (Ok(rel_off), Ok(blen)) = (off_s.parse::<usize>(), len_s.parse::<usize>()) else {
                continue;
            };
            let Some(end) = rel_off.checked_add(blen) else {
                continue;
            };
            let Some(slice) = dat_bytes.get(rel_off..end) else {
                continue;
            };
            if !slice.is_empty() {
                dat_file
                    .write_all(slice)
                    .map_err(|e| format!("write proxy blobs.dat: {}", e))?;
            }
            let p_id = self.alloc_handle();
            out_idx.push_str(&p_id);
            out_idx.push('\t');
            push_u64(&mut out_idx, cur_off);
            out_idx.push('\t');
            push_usize(&mut out_idx, blen);
            out_idx.push('\n');
            cur_off = cur_off.saturating_add(blen as u64);
            h_to_p.insert(h_id.to_string(), p_id);
        }

        if !out_idx.is_empty() {
            let mut idx_file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&idx_path)
                .map_err(|e| format!("open proxy blobs.idx: {}", e))?;
            idx_file
                .write_all(out_idx.as_bytes())
                .map_err(|e| format!("write proxy blobs.idx: {}", e))?;
        }

        Ok(remap_recall_handles(filtered, &h_to_p))
    }
}

fn collect_referenced_h_handles(text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    const NEEDLE: &str = "| pare recall ";
    let mut rest = text;
    while let Some(idx) = rest.find(NEEDLE) {
        rest = &rest[idx + NEEDLE.len()..];
        if rest.starts_with('h') {
            let digit_end = rest[1..]
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count()
                + 1;
            if digit_end > 1 {
                let next_byte = rest.as_bytes().get(digit_end).copied();
                if matches!(next_byte, Some(b']') | Some(b':') | Some(b'@') | None) {
                    set.insert(rest[..digit_end].to_string());
                    rest = &rest[digit_end..];
                }
            }
        }
    }
    set
}

fn remap_recall_handles(text: &str, h_to_p: &HashMap<String, String>) -> String {
    if h_to_p.is_empty() || !text.contains("| pare recall h") {
        return text.to_string();
    }
    const NEEDLE: &str = "| pare recall ";
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text;
    while let Some(idx) = rest.find(NEEDLE) {
        let after_needle = idx + NEEDLE.len();
        out.push_str(&rest[..after_needle]);
        rest = &rest[after_needle..];

        if rest.starts_with('h') {
            let digit_end = rest[1..]
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count()
                + 1;
            if digit_end > 1 {
                let next_byte = rest.as_bytes().get(digit_end).copied();
                if matches!(next_byte, Some(b']') | Some(b':') | Some(b'@') | None) {
                    let h_handle = &rest[..digit_end];
                    if let Some(p_handle) = h_to_p.get(h_handle) {
                        out.push_str(p_handle);
                        rest = &rest[digit_end..];
                        continue;
                    }
                }
            }
        }
    }
    out.push_str(rest);
    out
}

#[allow(dead_code)]
pub fn read_proxy_blob(handle: &str, range: Option<(usize, usize)>) -> Option<String> {
    let (raw_h, inline_range) = if let Some((h, r)) = handle.split_once(':') {
        let (s_str, e_str) = r.trim().split_once('-').unwrap_or((r.trim(), r.trim()));
        let s = s_str.parse::<usize>().ok().unwrap_or(1).max(1);
        let e = e_str.parse::<usize>().ok().unwrap_or(usize::MAX);
        (h.trim(), Some((s, e)))
    } else {
        (handle.trim(), None)
    };
    let clean_h: String = raw_h
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if clean_h.is_empty() {
        return None;
    }

    let ns = env::var("PARE_PROXY_SESSION")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "proxy".to_string());
    let dir = state_root().join(sanitize_session_id(&ns));
    let content = read_blob_raw_from_dir(&dir, &clean_h)?;
    let eff_range = range.or(inline_range);
    Some(apply_line_range(&content, eff_range))
}

fn read_blob_raw_from_dir(dir: &Path, handle: &str) -> Option<String> {
    let idx_path = dir.join("blobs.idx");
    let idx_str = fs::read_to_string(&idx_path).ok()?;
    let mut found: Option<(u64, usize)> = None;
    for line in idx_str.lines() {
        let mut parts = line.split('\t');
        if parts.next() == Some(handle) {
            if let (Some(off_s), Some(len_s)) = (parts.next(), parts.next()) {
                if let (Ok(off), Ok(len)) = (off_s.parse::<u64>(), len_s.parse::<usize>()) {
                    found = Some((off, len));
                }
            }
        }
    }
    let (off, len) = found?;
    let mut f = File::open(dir.join("blobs.dat")).ok()?;
    f.seek(SeekFrom::Start(off)).ok()?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn apply_line_range(content: &str, range: Option<(usize, usize)>) -> String {
    let Some((start_in, end_in)) = range else {
        return content.to_string();
    };
    let start = start_in.max(1);
    let end = end_in;
    let raw_lines: Vec<&str> = content.split_inclusive('\n').collect();

    let parse_leading_lno = |line: &str| -> Option<usize> {
        let ts = line.trim_start_matches(' ');
        let digits = ts.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=7).contains(&digits) {
            let rest = &ts[digits..];
            if rest.starts_with(": ")
                || rest.starts_with(':')
                || rest.starts_with('\t')
                || rest.starts_with('→')
            {
                return ts[..digits].parse::<usize>().ok();
            }
        }
        None
    };

    let first_lno = raw_lines.first().and_then(|l| parse_leading_lno(l));
    let last_lno = raw_lines.last().and_then(|l| parse_leading_lno(l));
    let use_file_lines = matches!(
        (first_lno, last_lno),
        (Some(fl), Some(ll))
            if fl > 1
                && ll >= fl
                && start <= ll
                && end >= fl
                && (start > raw_lines.len() || start >= fl)
    );
    if use_file_lines {
        let matched: Vec<&str> = raw_lines
            .iter()
            .copied()
            .filter(|l| match parse_leading_lno(l) {
                Some(n) => n >= start && n <= end,
                None => false,
            })
            .collect();
        if !matched.is_empty() {
            let mut joined = String::new();
            for (idx, seg) in matched.iter().enumerate() {
                if idx + 1 == matched.len() {
                    joined.push_str(seg.strip_suffix('\n').unwrap_or(seg));
                } else {
                    joined.push_str(seg);
                }
            }
            return joined;
        }
    }

    let lo = (start - 1).min(raw_lines.len());
    let hi = end.min(raw_lines.len());
    if lo >= hi {
        return String::new();
    }
    let mut joined = String::new();
    for (idx, seg) in raw_lines[lo..hi].iter().enumerate() {
        if idx + 1 == hi - lo {
            joined.push_str(seg.strip_suffix('\n').unwrap_or(seg));
        } else {
            joined.push_str(seg);
        }
    }
    joined
}

#[derive(Default)]
pub struct ProxyStats {
    pub requests: AtomicU64,
    pub intercepted: AtomicU64,
    pub passthrough: AtomicU64,
    pub retried_4xx: AtomicU64,
    pub raw_bytes: AtomicU64,
    pub compressed_bytes: AtomicU64,
    pub saved_bytes: AtomicU64,
    pub would_save_bytes: AtomicU64,
    pub memo_hits: AtomicU64,
    pub memo_misses: AtomicU64,
    pub frozen_replays: AtomicU64,
    pub live_compressions: AtomicU64,
    pub aged_compactions: AtomicU64,
    pub dedup_hits: AtomicU64,
    pub delta_hits: AtomicU64,
    pub input_tokens: AtomicU64,
    pub cache_creation_input_tokens: AtomicU64,
    pub cache_read_input_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub last_prefix_tokens: AtomicU64,
    pub active_conns: AtomicUsize,
}

impl ProxyStats {
    fn to_json(&self, mode: ProxyMode) -> String {
        format!(
            "{{\"version\":\"{}\",\"mode\":\"{}\",\"requests\":{},\"intercepted\":{},\"passthrough\":{},\"retried_4xx\":{},\"raw_bytes\":{},\"compressed_bytes\":{},\"saved_bytes\":{},\"would_save_bytes\":{},\"memo_hits\":{},\"memo_misses\":{},\"frozen_replays\":{},\"live_compressions\":{},\"aged_compactions\":{},\"dedup_hits\":{},\"delta_hits\":{},\"input_tokens\":{},\"cache_creation_input_tokens\":{},\"cache_read_input_tokens\":{},\"cached_tokens\":{},\"active_conns\":{}}}",
            env!("CARGO_PKG_VERSION"),
            mode.as_str(),
            self.requests.load(Ordering::Relaxed),
            self.intercepted.load(Ordering::Relaxed),
            self.passthrough.load(Ordering::Relaxed),
            self.retried_4xx.load(Ordering::Relaxed),
            self.raw_bytes.load(Ordering::Relaxed),
            self.compressed_bytes.load(Ordering::Relaxed),
            self.saved_bytes.load(Ordering::Relaxed),
            self.would_save_bytes.load(Ordering::Relaxed),
            self.memo_hits.load(Ordering::Relaxed),
            self.memo_misses.load(Ordering::Relaxed),
            self.frozen_replays.load(Ordering::Relaxed),
            self.live_compressions.load(Ordering::Relaxed),
            self.aged_compactions.load(Ordering::Relaxed),
            self.dedup_hits.load(Ordering::Relaxed),
            self.delta_hits.load(Ordering::Relaxed),
            self.input_tokens.load(Ordering::Relaxed),
            self.cache_creation_input_tokens.load(Ordering::Relaxed),
            self.cache_read_input_tokens.load(Ordering::Relaxed),
            self.cached_tokens.load(Ordering::Relaxed),
            self.active_conns.load(Ordering::Relaxed),
        )
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    client_wants_close: bool,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug)]
enum ReadReqError {
    Eof,
    HeadersTooLarge,
    BadRequest(String),
    Io,
}

fn read_http_request<R: BufRead>(reader: &mut R) -> Result<HttpRequest, ReadReqError> {
    let mut head = Vec::with_capacity(1024);
    let mut line_buf = Vec::with_capacity(256);

    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf).map_err(|_| ReadReqError::Io)?;
        if n == 0 {
            if head.is_empty() {
                return Err(ReadReqError::Eof);
            }
            return Err(ReadReqError::BadRequest("unexpected EOF in HTTP headers".to_string()));
        }
        if head.len().saturating_add(n) > MAX_HEADER_BYTES {
            return Err(ReadReqError::HeadersTooLarge);
        }
        let is_blank = line_buf == b"\r\n" || line_buf == b"\n";
        head.extend_from_slice(&line_buf);
        if is_blank {
            break;
        }
    }

    let head_str = std::str::from_utf8(&head)
        .map_err(|_| ReadReqError::BadRequest("non-UTF-8 HTTP headers".to_string()))?;
    let mut lines = head_str.lines();
    let req_line = lines
        .next()
        .ok_or_else(|| ReadReqError::BadRequest("empty request line".to_string()))?
        .trim_end_matches('\r');
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadReqError::BadRequest("missing method".to_string()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| ReadReqError::BadRequest("missing target".to_string()))?
        .to_string();
    let version = parts
        .next()
        .ok_or_else(|| ReadReqError::BadRequest("missing HTTP version".to_string()))?
        .to_string();

    if method.is_empty() || target.is_empty() || !version.starts_with("HTTP/") {
        return Err(ReadReqError::BadRequest("malformed request line".to_string()));
    }

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut client_wants_close = version == "HTTP/1.0";

    for raw_line in lines {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(ReadReqError::BadRequest("malformed header line".to_string()));
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() {
            return Err(ReadReqError::BadRequest("empty header name".to_string()));
        }
        if key.eq_ignore_ascii_case("content-length") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| ReadReqError::BadRequest("invalid Content-Length".to_string()))?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(ReadReqError::BadRequest(
                        "conflicting Content-Length headers".to_string(),
                    ));
                }
            }
            content_length = Some(parsed);
        } else if key.eq_ignore_ascii_case("transfer-encoding")
            && val.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        } else if key.eq_ignore_ascii_case("connection") {
            let lower = val.to_ascii_lowercase();
            if lower.split(',').any(|t| t.trim() == "close") {
                client_wants_close = true;
            } else if lower.split(',').any(|t| t.trim() == "keep-alive") {
                client_wants_close = false;
            }
        }
        headers.push((key.to_string(), val.to_string()));
    }

    let body = if is_chunked {
        read_chunked_body(reader, MAX_HARD_BODY_BYTES)?
    } else if let Some(cl) = content_length {
        if cl > MAX_HARD_BODY_BYTES {
            return Err(ReadReqError::BadRequest("request body exceeds hard limit".to_string()));
        }
        let mut buf = vec![0u8; cl];
        reader.read_exact(&mut buf).map_err(|_| ReadReqError::Io)?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        target,
        headers,
        body,
        client_wants_close,
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, ReadReqError> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|_| ReadReqError::Io)?;
        if n == 0 {
            return Err(ReadReqError::BadRequest("unexpected EOF in chunk size".to_string()));
        }
        let size_token = line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_token, 16)
            .map_err(|_| ReadReqError::BadRequest("invalid chunk size".to_string()))?;
        if chunk_len == 0 {

            loop {
                line.clear();
                let tn = reader.read_line(&mut line).map_err(|_| ReadReqError::Io)?;
                if tn == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(ReadReqError::BadRequest("chunked body exceeds hard limit".to_string()));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ReadReqError::Io)?;

        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ReadReqError::Io)?;
        if crlf != *b"\r\n" {
            return Err(ReadReqError::BadRequest("missing CRLF after chunk".to_string()));
        }
    }
    Ok(out)
}

fn collect_hop_by_hop_headers(headers: &[(String, String)]) -> HashSet<String> {
    let mut drop: HashSet<String> = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "expect",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    for (k, v) in headers {
        if k.eq_ignore_ascii_case("connection") {
            for tok in v.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    drop.insert(t);
                }
            }
        }
    }
    drop
}

fn sanitize_outbound_headers(
    in_headers: &[(String, String)],
    strip_proxy_auth: Option<&str>,
    force_identity_encoding: bool,
) -> Vec<(String, String)> {
    let drop = collect_hop_by_hop_headers(in_headers);
    let mut out = Vec::with_capacity(in_headers.len() + 3);
    for (k, v) in in_headers {
        let kl = k.to_ascii_lowercase();
        if drop.contains(&kl) {
            continue;
        }
        if kl == "x-pare-token" {
            continue;
        }
        if force_identity_encoding && kl == "accept-encoding" {
            continue;
        }
        if let Some(tok) = strip_proxy_auth {
            if kl == "authorization" {
                if let Some(bearer) = v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")) {
                    if constant_time_eq(bearer.trim().as_bytes(), tok.as_bytes()) {
                        continue;
                    }
                }
            }
        }
        if has_crlf_or_nul(k) || has_crlf_or_nul(v) {
            continue;
        }
        out.push((k.clone(), v.clone()));
    }
    if force_identity_encoding {
        out.push(("Accept-Encoding".to_string(), "identity".to_string()));
    }
    out
}

fn has_crlf_or_nul(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

#[derive(Debug)]
struct HttpResponseHead {
    status_line: String,
    status_code: u16,
    headers: Vec<(String, String)>,
    content_length: Option<usize>,
    is_chunked: bool,
    is_sse: bool,
    is_json: bool,
    has_content_encoding: bool,
    upstream_wants_close: bool,
}

fn read_response_head<R: BufRead>(reader: &mut R) -> Result<HttpResponseHead, String> {
    loop {
        let mut raw = Vec::with_capacity(1024);
        let mut line = Vec::with_capacity(256);
        loop {
            line.clear();
            let n = reader
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("upstream read error: {}", e))?;
            if n == 0 {
                return Err("upstream closed connection before response headers".to_string());
            }
            if raw.len().saturating_add(n) > MAX_HEADER_BYTES {
                return Err("upstream response headers exceed 64 KiB".to_string());
            }
            let is_blank = line == b"\r\n" || line == b"\n";
            raw.extend_from_slice(&line);
            if is_blank {
                break;
            }
        }

        let head_str = std::str::from_utf8(&raw)
            .map_err(|_| "upstream sent non-UTF-8 response headers".to_string())?;
        let mut lines = head_str.lines();
        let status_line = lines
            .next()
            .ok_or_else(|| "empty upstream status line".to_string())?
            .trim_end_matches('\r')
            .to_string();

        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("malformed upstream status line: '{}'", status_line))?;

        if (100..200).contains(&status_code) {
            continue;
        }
        if status_code == 200
            && status_line
                .to_ascii_lowercase()
                .contains("connection established")
        {
            continue;
        }

        let mut headers = Vec::new();
        let mut content_length = None;
        let mut is_chunked = false;
        let mut is_sse = false;
        let mut is_json = false;
        let mut has_content_encoding = false;
        let mut upstream_wants_close = status_line.starts_with("HTTP/1.0");

        for raw_line in lines {
            let l = raw_line.trim_end_matches('\r');
            if l.is_empty() {
                continue;
            }
            if let Some((k, v)) = l.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                let kl = key.to_ascii_lowercase();
                if kl == "content-length" {
                    content_length = val.parse::<usize>().ok();
                } else if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                    is_chunked = true;
                } else if kl == "content-type" {
                    let vl = val.to_ascii_lowercase();
                    if vl.contains("text/event-stream") {
                        is_sse = true;
                    } else if vl.contains("application/json") || vl.contains("+json") {
                        is_json = true;
                    }
                } else if kl == "content-encoding" {
                    let vl = val.to_ascii_lowercase();
                    if !vl.is_empty() && vl != "identity" {
                        has_content_encoding = true;
                    }
                } else if kl == "connection" {
                    let vl = val.to_ascii_lowercase();
                    if vl.split(',').any(|t| t.trim() == "close") {
                        upstream_wants_close = true;
                    } else if vl.split(',').any(|t| t.trim() == "keep-alive") {
                        upstream_wants_close = false;
                    }
                }
                headers.push((key.to_string(), val.to_string()));
            }
        }

        return Ok(HttpResponseHead {
            status_line,
            status_code,
            headers,
            content_length,
            is_chunked,
            is_sse,
            is_json,
            has_content_encoding,
            upstream_wants_close,
        });
    }
}

fn write_response_head_to_client(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    force_close: bool,
) -> io::Result<()> {
    let mut out = String::with_capacity(512);
    out.push_str(&head.status_line);
    out.push_str("\r\n");

    let mut drop: HashSet<String> = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for (k, v) in &head.headers {
        if k.eq_ignore_ascii_case("connection") {
            for tok in v.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    drop.insert(t);
                }
            }
        }
    }

    for (k, v) in &head.headers {
        if drop.contains(&k.to_ascii_lowercase()) {
            continue;
        }
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    if force_close {
        out.push_str("Connection: close\r\n");
    } else {
        out.push_str("Connection: keep-alive\r\n");
    }
    out.push_str("\r\n");
    client.write_all(out.as_bytes())?;
    client.flush()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkedState {
    SizeLine { saw_cr: bool, has_digit: bool, size: usize, in_ext: bool },
    Data { remaining: usize },
    DataCr,
    DataLf,
    TrailerStart,
    TrailerLine { saw_cr: bool },
    TrailerEndLf,
    Done,
    Invalid,
}

impl ChunkedState {
    fn new() -> Self {
        ChunkedState::SizeLine {
            saw_cr: false,
            has_digit: false,
            size: 0,
            in_ext: false,
        }
    }

    fn feed(&mut self, data: &[u8]) {
        self.feed_extract(data, |_| {});
    }

    fn feed_extract<F: FnMut(&[u8])>(&mut self, data: &[u8], mut on_payload: F) {
        let mut i = 0usize;
        while i < data.len() {
            if let ChunkedState::Data { remaining } = *self {
                let take = remaining.min(data.len() - i);
                if take > 0 {
                    on_payload(&data[i..i + take]);
                }
                i += take;
                *self = if take >= remaining {
                    ChunkedState::DataCr
                } else {
                    ChunkedState::Data {
                        remaining: remaining - take,
                    }
                };
                continue;
            }
            let b = data[i];
            i += 1;
            *self = match *self {
                ChunkedState::SizeLine {
                    saw_cr,
                    has_digit,
                    size,
                    in_ext,
                } => {
                    if saw_cr {
                        if b == b'\n' && has_digit {
                            if size == 0 {
                                ChunkedState::TrailerStart
                            } else {
                                ChunkedState::Data { remaining: size }
                            }
                        } else {
                            ChunkedState::Invalid
                        }
                    } else if b == b'\r' {
                        ChunkedState::SizeLine {
                            saw_cr: true,
                            has_digit,
                            size,
                            in_ext,
                        }
                    } else if b == b';' {
                        ChunkedState::SizeLine {
                            saw_cr: false,
                            has_digit,
                            size,
                            in_ext: true,
                        }
                    } else if in_ext {
                        ChunkedState::SizeLine {
                            saw_cr: false,
                            has_digit,
                            size,
                            in_ext: true,
                        }
                    } else if let Some(d) = hex_val(b) {
                        match size.checked_mul(16).and_then(|v| v.checked_add(d)) {
                            Some(next) => ChunkedState::SizeLine {
                                saw_cr: false,
                                has_digit: true,
                                size: next,
                                in_ext: false,
                            },
                            None => ChunkedState::Invalid,
                        }
                    } else if b == b' ' || b == b'\t' {
                        ChunkedState::SizeLine {
                            saw_cr: false,
                            has_digit,
                            size,
                            in_ext,
                        }
                    } else {
                        ChunkedState::Invalid
                    }
                }
                ChunkedState::Data { remaining } => {
                    if remaining <= 1 {
                        ChunkedState::DataCr
                    } else {
                        ChunkedState::Data {
                            remaining: remaining - 1,
                        }
                    }
                }
                ChunkedState::DataCr => {
                    if b == b'\r' {
                        ChunkedState::DataLf
                    } else {
                        ChunkedState::Invalid
                    }
                }
                ChunkedState::DataLf => {
                    if b == b'\n' {
                        ChunkedState::new()
                    } else {
                        ChunkedState::Invalid
                    }
                }
                ChunkedState::TrailerStart => {
                    if b == b'\r' {
                        ChunkedState::TrailerEndLf
                    } else if b == b'\n' {
                        ChunkedState::Done
                    } else {
                        ChunkedState::TrailerLine { saw_cr: false }
                    }
                }
                ChunkedState::TrailerLine { saw_cr } => {
                    if saw_cr {
                        if b == b'\n' {
                            ChunkedState::TrailerStart
                        } else {
                            ChunkedState::Invalid
                        }
                    } else if b == b'\r' {
                        ChunkedState::TrailerLine { saw_cr: true }
                    } else {
                        ChunkedState::TrailerLine { saw_cr: false }
                    }
                }
                ChunkedState::TrailerEndLf => {
                    if b == b'\n' {
                        ChunkedState::Done
                    } else {
                        ChunkedState::Invalid
                    }
                }
                ChunkedState::Done => ChunkedState::Done,
                ChunkedState::Invalid => ChunkedState::Invalid,
            };
        }
    }

    fn is_done(&self) -> bool {
        *self == ChunkedState::Done
    }
}

fn hex_val(b: u8) -> Option<usize> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as usize),
        b'a'..=b'f' => Some((b - b'a' + 10) as usize),
        b'A'..=b'F' => Some((b - b'A' + 10) as usize),
        _ => None,
    }
}

struct UsageTap {
    enabled: bool,
    buf: Vec<u8>,
    input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    cached_tokens: u64,
    committed: bool,
}

impl UsageTap {
    fn new(enabled: bool) -> Self {
        UsageTap {
            enabled,
            buf: Vec::new(),
            input_tokens: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            cached_tokens: 0,
            committed: false,
        }
    }

    fn feed(&mut self, chunk: &[u8], recent_calls: &Mutex<RecentCallMeta>) {
        if !self.enabled || chunk.is_empty() {
            return;
        }
        const CAP: usize = 64 * 1024;
        if self.buf.len().saturating_add(chunk.len()) > CAP {

            self.flush_lines(recent_calls);
            if self.buf.len().saturating_add(chunk.len()) > CAP {
                self.buf.clear();
                if chunk.len() > CAP {
                    self.buf.extend_from_slice(&chunk[chunk.len() - CAP..]);
                    return;
                }
            }
        }
        self.buf.extend_from_slice(chunk);
        self.flush_lines(recent_calls);
    }

    fn finish(&mut self, stats: &ProxyStats, recent_calls: &Mutex<RecentCallMeta>) {
        if !self.enabled {
            return;
        }
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            if let Ok(s) = std::str::from_utf8(&tail) {
                self.inspect_line(s, recent_calls);
            }
        }
        if !self.committed {
            self.committed = true;
            if self.input_tokens > 0 {
                stats
                    .input_tokens
                    .fetch_add(self.input_tokens, Ordering::Relaxed);
            }
            if self.cache_creation_input_tokens > 0 {
                stats
                    .cache_creation_input_tokens
                    .fetch_add(self.cache_creation_input_tokens, Ordering::Relaxed);
            }
            if self.cache_read_input_tokens > 0 {
                stats
                    .cache_read_input_tokens
                    .fetch_add(self.cache_read_input_tokens, Ordering::Relaxed);
            }
            if self.cached_tokens > 0 {
                stats
                    .cached_tokens
                    .fetch_add(self.cached_tokens, Ordering::Relaxed);
            }
            let total_prefix = self
                .cache_read_input_tokens
                .max(self.cached_tokens)
                .saturating_add(self.cache_creation_input_tokens)
                .saturating_add(self.input_tokens);
            if total_prefix > 0 {
                stats
                    .last_prefix_tokens
                    .store(total_prefix, Ordering::Relaxed);
            }
        }
    }

    fn flush_lines(&mut self, recent_calls: &Mutex<RecentCallMeta>) {
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            if let Ok(s) = std::str::from_utf8(&line_bytes) {
                self.inspect_line(s, recent_calls);
            }
        }
    }

    fn inspect_line(&mut self, line: &str, recent_calls: &Mutex<RecentCallMeta>) {
        let trimmed = line.trim();
        let payload = trimmed
            .strip_prefix("data:")
            .map(|s| s.trim())
            .unwrap_or(trimmed);
        if !payload.starts_with('{') {
            return;
        }

        let is_text_delta = payload.contains("\"type\":\"content_block_delta\"")
            || payload.contains("\"type\": \"content_block_delta\"")
            || payload.contains("\"type\":\"response.output_text.delta\"")
            || payload.contains("\"type\": \"response.output_text.delta\"");

        if !is_text_delta {
            let usage_slice = if let Some(u) = payload.find("\"usage\"") {
                &payload[u..]
            } else {
                payload
            };
            let has_usage = usage_slice.contains("\"input_tokens\"")
                || usage_slice.contains("\"prompt_tokens\"")
                || usage_slice.contains("\"cache_creation_input_tokens\"")
                || usage_slice.contains("\"cache_read_input_tokens\"")
                || usage_slice.contains("\"cached_tokens\"");
            if has_usage {
                if let Some(n) = extract_json_u64_field(usage_slice, "input_tokens")
                    .or_else(|| extract_json_u64_field(usage_slice, "prompt_tokens"))
                {
                    if n > self.input_tokens {
                        self.input_tokens = n;
                    }
                }
                if let Some(n) = extract_json_u64_field(usage_slice, "cache_creation_input_tokens")
                {
                    if n > self.cache_creation_input_tokens {
                        self.cache_creation_input_tokens = n;
                    }
                }
                if let Some(n) = extract_json_u64_field(usage_slice, "cache_read_input_tokens") {
                    if n > self.cache_read_input_tokens {
                        self.cache_read_input_tokens = n;
                    }
                }
                if let Some(n) = extract_json_u64_field(usage_slice, "cached_tokens") {
                    if n > self.cached_tokens {
                        self.cached_tokens = n;
                    }
                }
            }
        }

        let maybe_call = (payload.contains("\"call_id\"")
            && (payload.contains("\"function_call\"")
                || payload.contains("\"custom_tool_call\"")
                || payload.contains("\"local_shell_call\"")
                || payload.contains("\"shell_call\"")
                || payload.contains("\"computer_call\"")))
            || payload.contains("\"mcp_call\"");
        if maybe_call {
            if let Ok(v) = parse_json(payload) {
                if let Some(item) = v.get("item") {
                    if let Some((cid, meta)) = extract_responses_call_meta_from_json(item, "", "") {
                        if let Ok(mut guard) = recent_calls.lock() {
                            guard.insert(cid, meta);
                        }
                    }
                } else if let Some(out_arr) = v.get("output").and_then(|o| o.as_arr()) {
                    if let Ok(mut guard) = recent_calls.lock() {
                        for elem in out_arr {
                            if let Some((cid, meta)) =
                                extract_responses_call_meta_from_json(elem, "", "")
                            {
                                guard.insert(cid, meta);
                            }
                        }
                    }
                } else if let Some((cid, meta)) = extract_responses_call_meta_from_json(&v, "", "")
                {
                    if let Ok(mut guard) = recent_calls.lock() {
                        guard.insert(cid, meta);
                    }
                }
            }
        }
    }
}

fn extract_json_u64_field(text: &str, key: &str) -> Option<u64> {
    let mut pat = String::with_capacity(key.len() + 3);
    pat.push('"');
    pat.push_str(key);
    pat.push('"');
    let mut offset = 0usize;
    while let Some(rel) = text[offset..].find(&pat) {
        let after_key = &text[offset + rel + pat.len()..];
        let after_ws = after_key.trim_start();
        if let Some(after_colon) = after_ws.strip_prefix(':') {
            let rest = after_colon.trim_start();
            let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_len > 0 {
                if let Ok(n) = rest[..digits_len].parse::<u64>() {
                    return Some(n);
                }
            }
        }
        offset += rel + pat.len();
    }
    None
}

fn pump_response_body<R: BufRead>(
    reader: &mut R,
    head: &HttpResponseHead,
    client: &mut TcpStream,
    stats: &ProxyStats,
    recent_calls: &Mutex<RecentCallMeta>,
) -> Result<bool, String> {
    let mut tap = UsageTap::new(!head.has_content_encoding && (head.is_sse || head.is_json));
    let mut buf = [0u8; 8192];

    if head.status_code == 204 || head.status_code == 304 {
        return Ok(!head.upstream_wants_close);
    }

    if head.is_chunked {
        let mut cstate = ChunkedState::new();
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("upstream chunk read: {}", e))?;
            if n == 0 {
                if cstate.is_done() {
                    tap.finish(stats, recent_calls);
                    return Ok(!head.upstream_wants_close);
                }
                return Err("truncated chunked response from upstream".to_string());
            }
            let slice = &buf[..n];
            client
                .write_all(slice)
                .map_err(|e| format!("client write: {}", e))?;
            client.flush().map_err(|e| format!("client flush: {}", e))?;
            cstate.feed_extract(slice, |payload| {
                tap.feed(payload, recent_calls);
            });
            if cstate.is_done() {
                tap.finish(stats, recent_calls);
                return Ok(!head.upstream_wants_close);
            }
        }
    } else if let Some(mut remaining) = head.content_length {
        while remaining > 0 {
            let want = remaining.min(buf.len());
            let n = reader
                .read(&mut buf[..want])
                .map_err(|e| format!("upstream body read: {}", e))?;
            if n == 0 {
                return Err("truncated Content-Length response from upstream".to_string());
            }
            let slice = &buf[..n];
            client
                .write_all(slice)
                .map_err(|e| format!("client write: {}", e))?;
            client.flush().map_err(|e| format!("client flush: {}", e))?;
            remaining -= n;
            tap.feed(slice, recent_calls);
        }
        tap.finish(stats, recent_calls);
        Ok(!head.upstream_wants_close)
    } else {

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("upstream eof-body read: {}", e))?;
            if n == 0 {
                tap.finish(stats, recent_calls);
                return Ok(false);
            }
            let slice = &buf[..n];
            client
                .write_all(slice)
                .map_err(|e| format!("client write: {}", e))?;
            client.flush().map_err(|e| format!("client flush: {}", e))?;
            tap.feed(slice, recent_calls);
        }
    }
}

fn drain_response_body<R: BufRead>(reader: &mut R, head: &HttpResponseHead) -> bool {
    let mut buf = [0u8; 8192];
    if head.status_code == 204 || head.status_code == 304 {
        return !head.upstream_wants_close;
    }
    if head.is_chunked {
        let mut cstate = ChunkedState::new();
        loop {
            match reader.read(&mut buf) {
                Ok(0) => return cstate.is_done() && !head.upstream_wants_close,
                Ok(n) => {
                    cstate.feed(&buf[..n]);
                    if cstate.is_done() {
                        return !head.upstream_wants_close;
                    }
                }
                Err(_) => return false,
            }
        }
    } else if let Some(mut rem) = head.content_length {
        while rem > 0 {
            let want = rem.min(buf.len());
            match reader.read(&mut buf[..want]) {
                Ok(0) | Err(_) => return false,
                Ok(n) => rem -= n,
            }
        }
        !head.upstream_wants_close
    } else {
        let _ = io::copy(reader, &mut io::sink());
        false
    }
}

struct PooledTcp {
    stream: TcpStream,
    last_used: Instant,
}

struct TcpPool {
    idle: Mutex<HashMap<(String, u16), Vec<PooledTcp>>>,
}

impl TcpPool {
    fn new() -> Self {
        TcpPool {
            idle: Mutex::new(HashMap::new()),
        }
    }

    fn take(&self, host: &str, port: u16) -> Option<TcpStream> {
        let mut map = self.idle.lock().ok()?;
        let list = map.get_mut(&(host.to_string(), port))?;
        let now = Instant::now();
        while let Some(item) = list.pop() {
            if now.duration_since(item.last_used) < Duration::from_secs(POOL_IDLE_TTL_SECS) {
                return Some(item.stream);
            }
        }
        None
    }

    fn put(&self, host: &str, port: u16, stream: TcpStream) {
        if let Ok(mut map) = self.idle.lock() {
            let list = map.entry((host.to_string(), port)).or_default();
            if list.len() < MAX_POOL_CONNS {
                list.push(PooledTcp {
                    stream,
                    last_used: Instant::now(),
                });
            }
        }
    }
}

struct PooledOpenSsl {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    last_used: Instant,
}

struct OpenSslPool {
    idle: Mutex<HashMap<(String, u16), Vec<PooledOpenSsl>>>,
}

impl OpenSslPool {
    fn new() -> Self {
        OpenSslPool {
            idle: Mutex::new(HashMap::new()),
        }
    }

    fn take(&self, host: &str, port: u16) -> Option<PooledOpenSsl> {
        let mut map = self.idle.lock().ok()?;
        let list = map.get_mut(&(host.to_string(), port))?;
        let now = Instant::now();
        while let Some(mut item) = list.pop() {
            let alive = item.child.try_wait().ok().flatten().is_none();
            if alive
                && now.duration_since(item.last_used) < Duration::from_secs(POOL_IDLE_TTL_SECS)
            {
                return Some(item);
            }
            let _ = item.child.kill();
            let _ = item.child.wait();
        }
        None
    }

    fn put(&self, host: &str, port: u16, mut item: PooledOpenSsl) {
        if let Ok(mut map) = self.idle.lock() {
            let list = map.entry((host.to_string(), port)).or_default();
            if list.len() < MAX_POOL_CONNS {
                item.last_used = Instant::now();
                list.push(item);
                return;
            }
        }
        let _ = item.child.kill();
        let _ = item.child.wait();
    }

    fn spawn(host: &str, port: u16) -> Result<PooledOpenSsl, String> {
        let connect_arg = format!("{}:{}", host, port);
        let mut child = Command::new("openssl")
            .args([
                "s_client",
                "-connect",
                &connect_arg,
                "-servername",
                host,
                "-verify_hostname",
                host,
                "-verify_return_error",
                "-quiet",
                "-nocommands",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn openssl s_client: {}", e))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "openssl s_client missing stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "openssl s_client missing stdout".to_string())?;
        Ok(PooledOpenSsl {
            child,
            stdin,
            stdout: BufReader::with_capacity(16 * 1024, stdout),
            last_used: Instant::now(),
        })
    }
}

struct SecretConfigGuard {
    path: PathBuf,
    byte_len: usize,
}

impl SecretConfigGuard {
    fn create(tmp_dir: &Path, content: &str) -> Result<Self, String> {
        create_dir_private(tmp_dir).map_err(|e| format!("create tmp dir: {}", e))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = tmp_dir.join(format!("req-{}-{}.cfg", process::id(), seq));
        let mut f = open_secret_file_new(&path)
            .map_err(|e| format!("create secret curl config: {}", e))?;
        if let Err(e) = f.write_all(content.as_bytes()) {
            let _ = fs::remove_file(&path);
            return Err(format!("write secret curl config: {}", e));
        }
        Ok(SecretConfigGuard {
            path,
            byte_len: content.len(),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SecretConfigGuard {
    fn drop(&mut self) {
        if let Ok(mut f) = OpenOptions::new().write(true).open(&self.path) {
            let zeros = vec![0u8; self.byte_len.min(64 * 1024)];
            let _ = f.write_all(&zeros);
            let _ = f.flush();
        }
        let _ = fs::remove_file(&self.path);
    }
}

fn escape_curl_config_value(s: &str) -> Result<String, String> {
    if has_crlf_or_nul(s) {
        return Err("header/url contains forbidden CR/LF/NUL byte".to_string());
    }
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    Ok(out)
}

fn build_curl_config(
    method: &str,
    full_url: &str,
    headers: &[(String, String)],
    body_len: usize,
    connect_timeout_ms: u64,
) -> Result<String, String> {
    let mut cfg = String::with_capacity(512);
    cfg.push_str("request = \"");
    cfg.push_str(&escape_curl_config_value(method)?);
    cfg.push_str("\"\nurl = \"");
    cfg.push_str(&escape_curl_config_value(full_url)?);
    cfg.push_str("\"\nhttp1.1\nno-buffer\nraw\nsilent\nshow-error\ninclude\n");
    let timeout_secs = (connect_timeout_ms.saturating_add(999) / 1000).max(1);
    cfg.push_str("connect-timeout = \"");
    push_u64(&mut cfg, timeout_secs);
    cfg.push_str("\"\nheader = \"Expect:\"\n");
    if body_len > 0 || matches!(method, "POST" | "PUT" | "PATCH") {
        cfg.push_str("header = \"Content-Length: ");
        push_usize(&mut cfg, body_len);
        cfg.push_str("\"\n");
    }
    for (k, v) in headers {
        let mut hv = String::with_capacity(k.len() + v.len() + 2);
        hv.push_str(k);
        hv.push_str(": ");
        hv.push_str(v);
        cfg.push_str("header = \"");
        cfg.push_str(&escape_curl_config_value(&hv)?);
        cfg.push_str("\"\n");
    }
    Ok(cfg)
}

fn build_http1_request_head(
    method: &str,
    upstream_path: &str,
    upstream: &UpstreamUrl,
    headers: &[(String, String)],
    body_len: usize,
    keep_alive: bool,
) -> Vec<u8> {
    let mut out = String::with_capacity(512);
    out.push_str(method);
    out.push(' ');
    if !upstream.base_path.is_empty() {
        out.push_str(&upstream.base_path);
    }
    if !upstream_path.starts_with('/') {
        out.push('/');
    }
    out.push_str(upstream_path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(&upstream.host_header());
    out.push_str("\r\n");
    if keep_alive {
        out.push_str("Connection: keep-alive\r\n");
    } else {
        out.push_str("Connection: close\r\n");
    }
    if body_len > 0 || matches!(method, "POST" | "PUT" | "PATCH") {
        out.push_str("Content-Length: ");
        push_usize(&mut out, body_len);
        out.push_str("\r\n");
    }
    for (k, v) in headers {
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    out.push_str("\r\n");
    out.into_bytes()
}

enum ForwardOutcome {
    Streamed { keep_client_alive: bool },
    Retryable4xx,
    TransportError(String),
}

fn connect_tcp(host: &str, port: u16, connect_timeout_ms: u64, header_timeout_ms: u64) -> Result<TcpStream, String> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolve {}:{}: {}", host, port, e))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for {}:{}", host, port));
    }
    let timeout = Duration::from_millis(connect_timeout_ms.max(100));
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                if header_timeout_ms > 0 {
                    let _ = s.set_read_timeout(Some(Duration::from_millis(header_timeout_ms)));
                }
                let _ = s.set_write_timeout(Some(Duration::from_secs(60)));
                return Ok(s);
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!(
        "TCP connect {}:{}: {}",
        host,
        port,
        last_err.map(|e| e.to_string()).unwrap_or_else(|| "failed".to_string())
    ))
}

#[allow(clippy::too_many_arguments)]
fn forward_via_tcp_pool(
    pool: &TcpPool,
    upstream: &UpstreamUrl,
    method: &str,
    upstream_path: &str,
    headers: &[(String, String)],
    body: &[u8],
    allow_4xx_retry: bool,
    client_wants_close: bool,
    cfg: &ProxyConfig,
    client: &mut TcpStream,
    stats: &ProxyStats,
    recent_calls: &Mutex<RecentCallMeta>,
) -> ForwardOutcome {
    let req_head = build_http1_request_head(method, upstream_path, upstream, headers, body.len(), true);

    for attempt in 0..2 {
        let (mut stream, was_pooled) = if attempt == 0 {
            match pool.take(&upstream.host, upstream.port) {
                Some(s) => {
                    if cfg.header_timeout_ms > 0 {
                        let _ = s.set_read_timeout(Some(Duration::from_millis(cfg.header_timeout_ms)));
                    }
                    (s, true)
                }
                None => match connect_tcp(
                    &upstream.host,
                    upstream.port,
                    cfg.connect_timeout_ms,
                    cfg.header_timeout_ms,
                ) {
                    Ok(s) => (s, false),
                    Err(e) => return ForwardOutcome::TransportError(e),
                },
            }
        } else {
            match connect_tcp(
                &upstream.host,
                upstream.port,
                cfg.connect_timeout_ms,
                cfg.header_timeout_ms,
            ) {
                Ok(s) => (s, false),
                Err(e) => return ForwardOutcome::TransportError(e),
            }
        };

        if let Err(e) = stream.write_all(&req_head).and_then(|_| {
            if !body.is_empty() {
                stream.write_all(body)?;
            }
            stream.flush()
        }) {
            if was_pooled && attempt == 0 {
                continue;
            }
            return ForwardOutcome::TransportError(format!("upstream write: {}", e));
        }

        let mut reader = BufReader::with_capacity(16 * 1024, stream);
        let head = match read_response_head(&mut reader) {
            Ok(h) => h,
            Err(e) => {
                if was_pooled && attempt == 0 {
                    continue;
                }
                return ForwardOutcome::TransportError(e);
            }
        };

        let _ = reader.get_ref().set_read_timeout(None);

        if allow_4xx_retry && (head.status_code == 400 || head.status_code == 422) && !head.is_sse {
            let reusable = drain_response_body(&mut reader, &head);
            if reusable {
                pool.put(&upstream.host, upstream.port, reader.into_inner());
            }
            return ForwardOutcome::Retryable4xx;
        }

        let eof_delimited = !head.is_chunked && head.content_length.is_none() && head.status_code != 204 && head.status_code != 304;
        let force_close = client_wants_close || eof_delimited;
        if let Err(e) = write_response_head_to_client(client, &head, force_close) {
            return ForwardOutcome::TransportError(format!("write client head: {}", e));
        }

        match pump_response_body(&mut reader, &head, client, stats, recent_calls) {
            Ok(reusable) => {
                if reusable {
                    pool.put(&upstream.host, upstream.port, reader.into_inner());
                }
                return ForwardOutcome::Streamed {
                    keep_client_alive: !force_close,
                };
            }
            Err(_) => {

                let _ = client.shutdown(std::net::Shutdown::Both);
                return ForwardOutcome::Streamed {
                    keep_client_alive: false,
                };
            }
        }
    }

    ForwardOutcome::TransportError("upstream connection failed after retry".to_string())
}

#[allow(clippy::too_many_arguments)]
fn forward_via_curl(
    tmp_dir: &Path,
    upstream: &UpstreamUrl,
    method: &str,
    upstream_path: &str,
    headers: &[(String, String)],
    body: &[u8],
    allow_4xx_retry: bool,
    client_wants_close: bool,
    cfg: &ProxyConfig,
    client: &mut TcpStream,
    stats: &ProxyStats,
    recent_calls: &Mutex<RecentCallMeta>,
) -> ForwardOutcome {
    let full_url = upstream.full_url(upstream_path);
    let cfg_text = match build_curl_config(method, &full_url, headers, body.len(), cfg.connect_timeout_ms) {
        Ok(c) => c,
        Err(e) => return ForwardOutcome::TransportError(e),
    };
    let guard = match SecretConfigGuard::create(tmp_dir, &cfg_text) {
        Ok(g) => g,
        Err(e) => return ForwardOutcome::TransportError(e),
    };

    #[cfg(windows)]
    let curl_bin = "curl.exe";
    #[cfg(not(windows))]
    let curl_bin = "curl";

    let mut cmd = Command::new(curl_bin);
    cmd.arg("-K").arg(guard.path());
    if !body.is_empty() {
        cmd.arg("--data-binary").arg("@-");
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ForwardOutcome::TransportError(format!("spawn {}: {}", curl_bin, e)),
    };

    let writer_handle = if !body.is_empty() {
        let mut stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return ForwardOutcome::TransportError("curl stdin unavailable".to_string());
            }
        };
        let owned_body = body.to_vec();
        Some(thread::spawn(move || {
            let _ = stdin.write_all(&owned_body);
            let _ = stdin.flush();
            drop(stdin);
        }))
    } else {
        None
    };

    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = writer_handle {
                let _ = h.join();
            }
            return ForwardOutcome::TransportError("curl stdout unavailable".to_string());
        }
    };

    let mut reader = BufReader::with_capacity(16 * 1024, stdout);
    let head = match read_response_head(&mut reader) {
        Ok(h) => h,
        Err(e) => {
            let mut err_msg = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err_msg);
            }
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = writer_handle {
                let _ = h.join();
            }
            drop(guard);
            let detail = err_msg.trim();
            if detail.is_empty() {
                return ForwardOutcome::TransportError(e);
            }
            return ForwardOutcome::TransportError(format!("curl error: {}", detail));
        }
    };

    if allow_4xx_retry && (head.status_code == 400 || head.status_code == 422) && !head.is_sse {
        let _ = drain_response_body(&mut reader, &head);
        let _ = child.wait();
        if let Some(h) = writer_handle {
            let _ = h.join();
        }
        drop(guard);
        return ForwardOutcome::Retryable4xx;
    }

    let eof_delimited = !head.is_chunked && head.content_length.is_none() && head.status_code != 204 && head.status_code != 304;
    let force_close = client_wants_close || eof_delimited;
    if let Err(e) = write_response_head_to_client(client, &head, force_close) {
        let _ = child.kill();
        let _ = child.wait();
        if let Some(h) = writer_handle {
            let _ = h.join();
        }
        drop(guard);
        return ForwardOutcome::TransportError(format!("write client head: {}", e));
    }

    let pump_res = pump_response_body(&mut reader, &head, client, stats, recent_calls);
    let _ = child.wait();
    if let Some(h) = writer_handle {
        let _ = h.join();
    }
    drop(guard);

    match pump_res {
        Ok(_) => ForwardOutcome::Streamed {
            keep_client_alive: !force_close,
        },
        Err(_) => {
            let _ = client.shutdown(std::net::Shutdown::Both);
            ForwardOutcome::Streamed {
                keep_client_alive: false,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_via_openssl_pool(
    pool: &OpenSslPool,
    upstream: &UpstreamUrl,
    method: &str,
    upstream_path: &str,
    headers: &[(String, String)],
    body: &[u8],
    allow_4xx_retry: bool,
    client_wants_close: bool,
    client: &mut TcpStream,
    stats: &ProxyStats,
    recent_calls: &Mutex<RecentCallMeta>,
) -> ForwardOutcome {
    let req_head = build_http1_request_head(method, upstream_path, upstream, headers, body.len(), true);

    for attempt in 0..2 {
        let (mut tunnel, was_pooled) = if attempt == 0 {
            match pool.take(&upstream.host, upstream.port) {
                Some(t) => (t, true),
                None => match OpenSslPool::spawn(&upstream.host, upstream.port) {
                    Ok(t) => (t, false),
                    Err(e) => return ForwardOutcome::TransportError(e),
                },
            }
        } else {
            match OpenSslPool::spawn(&upstream.host, upstream.port) {
                Ok(t) => (t, false),
                Err(e) => return ForwardOutcome::TransportError(e),
            }
        };

        if let Err(e) = tunnel.stdin.write_all(&req_head).and_then(|_| {
            if !body.is_empty() {
                tunnel.stdin.write_all(body)?;
            }
            tunnel.stdin.flush()
        }) {
            let _ = tunnel.child.kill();
            let _ = tunnel.child.wait();
            if was_pooled && attempt == 0 {
                continue;
            }
            return ForwardOutcome::TransportError(format!("openssl write: {}", e));
        }

        let head = match read_response_head(&mut tunnel.stdout) {
            Ok(h) => h,
            Err(e) => {
                let _ = tunnel.child.kill();
                let _ = tunnel.child.wait();
                if was_pooled && attempt == 0 {
                    continue;
                }
                return ForwardOutcome::TransportError(e);
            }
        };

        if allow_4xx_retry && (head.status_code == 400 || head.status_code == 422) && !head.is_sse {
            let reusable = drain_response_body(&mut tunnel.stdout, &head);
            if reusable {
                pool.put(&upstream.host, upstream.port, tunnel);
            } else {
                let _ = tunnel.child.kill();
                let _ = tunnel.child.wait();
            }
            return ForwardOutcome::Retryable4xx;
        }

        let eof_delimited = !head.is_chunked && head.content_length.is_none() && head.status_code != 204 && head.status_code != 304;
        let force_close = client_wants_close || eof_delimited;
        if let Err(e) = write_response_head_to_client(client, &head, force_close) {
            let _ = tunnel.child.kill();
            let _ = tunnel.child.wait();
            return ForwardOutcome::TransportError(format!("write client head: {}", e));
        }

        match pump_response_body(&mut tunnel.stdout, &head, client, stats, recent_calls) {
            Ok(reusable) => {
                if reusable {
                    pool.put(&upstream.host, upstream.port, tunnel);
                } else {
                    let _ = tunnel.child.kill();
                    let _ = tunnel.child.wait();
                }
                return ForwardOutcome::Streamed {
                    keep_client_alive: !force_close,
                };
            }
            Err(_) => {
                let _ = tunnel.child.kill();
                let _ = tunnel.child.wait();
                let _ = client.shutdown(std::net::Shutdown::Both);
                return ForwardOutcome::Streamed {
                    keep_client_alive: false,
                };
            }
        }
    }
    ForwardOutcome::TransportError("openssl tunnel failed".to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiDialect {
    AnthropicMessages,
    OpenAiResponses,
    OpenAiChat,
    Passthrough,
}

#[derive(Debug, Clone)]
struct ToolCallMeta {
    tool_name: String,
    origin_user_query: String,
    assistant_intent: String,
    file_path: Option<String>,
    command: Option<String>,
    pattern: Option<String>,
    url: Option<String>,
    sql: Option<String>,
    start_line: Option<usize>,
    explicit_limit: Option<usize>,
    is_recall_tool: bool,
}

struct RecentCallMeta {
    map: HashMap<String, (ToolCallMeta, u64)>,
    order: VecDeque<String>,
}

impl RecentCallMeta {
    fn new() -> Self {
        RecentCallMeta {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn insert(&mut self, call_id: String, meta: ToolCallMeta) {
        let now = now_epoch_secs();
        if !self.map.contains_key(&call_id) {
            self.order.push_back(call_id.clone());
        }
        self.map.insert(call_id, (meta, now));
        while self.map.len() > RECENT_CALL_META_CAP {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
    }

    fn get(&self, call_id: &str) -> Option<ToolCallMeta> {
        let (meta, ts) = self.map.get(call_id)?;
        let now = now_epoch_secs();
        if now.saturating_sub(*ts) <= RECENT_CALL_META_TTL_SECS {
            Some(meta.clone())
        } else {
            None
        }
    }
}

struct CandidateBlock {
    msg_idx: usize,
    span: JsonSpan,
    tool_use_id: Option<String>,
    raw_text: String,
    is_live: bool,
    aged_eligible: bool,
    meta: Option<ToolCallMeta>,
    user_query: String,
    rich_query: String,
    turns_since_user: usize,
}

#[derive(Clone)]
struct LiveMutationKey {
    tool_use_id: Option<String>,
    content_hash: ContentHash128,
    query_hash: u64,
    scope_hash: u64,
}

struct RewriteResult {
    body: Vec<u8>,
    mutated: bool,
    raw_bytes: usize,
    out_bytes: usize,
    would_save_bytes: usize,
    live_keys: Vec<LiveMutationKey>,
}

fn classify_route(method: &str, target: &str, cfg: &ProxyConfig) -> (ApiDialect, UpstreamUrl, String) {
    let path_only = target.split('?').next().unwrap_or(target);
    let query_suffix = target.find('?').map(|i| &target[i..]).unwrap_or("");

    let (use_openai_upstream, stripped_path) = if let Some(rest) = path_only.strip_prefix("/openai") {
        (true, if rest.is_empty() { "/" } else { rest })
    } else if let Some(rest) = path_only.strip_prefix("/anthropic") {
        (false, if rest.is_empty() { "/" } else { rest })
    } else {
        let is_openai_path = path_only == "/v1/responses"
            || path_only.starts_with("/v1/responses/")
            || path_only == "/v1/chat/completions"
            || path_only == "/v1/embeddings";
        let use_oa = is_openai_path
            && (cfg.explicit_openai_upstream
                || !cfg.explicit_upstream
                || cfg.upstream.host.to_ascii_lowercase().contains("openai"));
        (use_oa, path_only)
    };

    let upstream = if use_openai_upstream {
        cfg.openai_upstream.clone()
    } else {
        cfg.upstream.clone()
    };

    let mut upstream_target = String::with_capacity(stripped_path.len() + query_suffix.len());
    upstream_target.push_str(stripped_path);
    upstream_target.push_str(query_suffix);

    if !method.eq_ignore_ascii_case("POST") {
        return (ApiDialect::Passthrough, upstream, upstream_target);
    }

    let dialect = match stripped_path {
        "/v1/messages" => ApiDialect::AnthropicMessages,
        "/v1/responses" => ApiDialect::OpenAiResponses,
        "/v1/chat/completions" => ApiDialect::OpenAiChat,
        _ => ApiDialect::Passthrough,
    };

    (dialect, upstream, upstream_target)
}

fn is_harness_envelope_prefix(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with("<system-reminder>")
        || t.starts_with("<ide_opened_file>")
        || t.starts_with("<ide_selection>")
        || t.starts_with("<local-command-caveat>")
        || t.starts_with("<command-name>")
        || t.starts_with("<command-message>")
}

struct EnvelopeSplit<'a> {
    prefix: &'a str,
    core: &'a str,
    suffix: &'a str,
    standalone: bool,
}

fn split_harness_envelopes(raw: &str) -> EnvelopeSplit<'_> {
    const TAGS: [(&str, &str); 6] = [
        ("<system-reminder>", "</system-reminder>"),
        ("<ide_opened_file>", "</ide_opened_file>"),
        ("<ide_selection>", "</ide_selection>"),
        ("<local-command-caveat>", "</local-command-caveat>"),
        ("<command-name>", "</command-name>"),
        ("<command-message>", "</command-message>"),
    ];

    let mut start = 0usize;
    let mut end = raw.len();

    loop {
        let slice = &raw[start..end];
        let ws_len = slice.len() - slice.trim_start().len();
        let after_ws = &slice[ws_len..];
        let mut matched_close: Option<usize> = None;
        for &(open, close) in &TAGS {
            if after_ws.starts_with(open) {
                if let Some(cpos) = after_ws.find(close) {
                    let next = start + ws_len + cpos + close.len();
                    let extra_nl = if raw[next..end].starts_with("\r\n") {
                        2
                    } else if raw[next..end].starts_with('\n') {
                        1
                    } else {
                        0
                    };
                    matched_close = Some(next + extra_nl);
                    break;
                }
            }
        }
        if let Some(next_start) = matched_close {
            start = next_start.min(end);
        } else {
            break;
        }
    }

    loop {
        let slice = &raw[start..end];
        let trimmed_end = slice.trim_end();
        if let Some(before_close) = trimmed_end.strip_suffix("</system-reminder>") {
            if let Some(open_pos) = before_close.rfind("<system-reminder>") {
                let mut cut = start + open_pos;
                if cut > start && raw.as_bytes()[cut - 1] == b'\n' {
                    cut -= 1;
                    if cut > start && raw.as_bytes()[cut - 1] == b'\r' {
                        cut -= 1;
                    }
                }
                end = cut;
                continue;
            }
        }
        break;
    }

    let core = &raw[start..end];
    let standalone = core.trim().is_empty()
        || (start == 0 && end == raw.len() && is_harness_envelope_prefix(raw));
    EnvelopeSplit {
        prefix: &raw[..start],
        core,
        suffix: &raw[end..],
        standalone,
    }
}

struct EffectiveCore<'a> {
    env_prefix: &'a str,
    env_suffix: &'a str,
    codex_json_prefix: &'a str,
    codex_json_suffix: &'a str,
    is_codex_json_wrapped: bool,
    exit_code: Option<i32>,
    core: Cow<'a, str>,
    standalone: bool,
}

impl<'a> EffectiveCore<'a> {
    fn reassemble(&self, new_core: &str) -> String {
        if self.is_codex_json_wrapped {
            let mut out = String::with_capacity(
                self.env_prefix.len()
                    + self.codex_json_prefix.len()
                    + new_core.len()
                    + 32
                    + self.codex_json_suffix.len()
                    + self.env_suffix.len(),
            );
            out.push_str(self.env_prefix);
            out.push_str(self.codex_json_prefix);
            write_escaped_str(new_core, &mut out);
            out.push_str(self.codex_json_suffix);
            out.push_str(self.env_suffix);
            out
        } else {
            let mut out = String::with_capacity(
                self.env_prefix.len() + new_core.len() + self.env_suffix.len(),
            );
            out.push_str(self.env_prefix);
            out.push_str(new_core);
            out.push_str(self.env_suffix);
            out
        }
    }
}

fn parse_json_i32_span(bytes: &[u8], sp: JsonSpan) -> Option<i32> {
    let s = std::str::from_utf8(bytes.get(sp.start..sp.end)?).ok()?.trim();
    s.parse::<i32>().ok()
}

fn extract_effective_core<'a>(raw: &'a str) -> EffectiveCore<'a> {
    let env_split = split_harness_envelopes(raw);
    if !env_split.standalone {
        let core_bytes = env_split.core.as_bytes();
        let trimmed = env_split.core.trim_start();
        if trimmed.starts_with('{') && env_split.core.contains("\"output\"") {
            if let Some(root) = scan_root_object(core_bytes) {
                if let Some(out_sp) = find_field_span(core_bytes, root, "output") {
                    if core_bytes.get(out_sp.start) == Some(&b'"') {
                        let meta_sp = find_field_span(core_bytes, root, "metadata");
                        let root_ec_sp = find_field_span(core_bytes, root, "exit_code");
                        if meta_sp.is_some() || root_ec_sp.is_some() {
                            if let Ok(decoded) = decode_str_span(core_bytes, out_sp) {
                                let exit_code = meta_sp
                                    .filter(|ms| core_bytes.get(ms.start) == Some(&b'{'))
                                    .and_then(|ms| find_field_span(core_bytes, ms, "exit_code"))
                                    .and_then(|ec| parse_json_i32_span(core_bytes, ec))
                                    .or_else(|| {
                                        root_ec_sp.and_then(|ec| parse_json_i32_span(core_bytes, ec))
                                    });
                                return EffectiveCore {
                                    env_prefix: env_split.prefix,
                                    env_suffix: env_split.suffix,
                                    codex_json_prefix: &env_split.core[..out_sp.start],
                                    codex_json_suffix: &env_split.core[out_sp.end..],
                                    is_codex_json_wrapped: true,
                                    exit_code,
                                    core: Cow::Owned(decoded),
                                    standalone: false,
                                };
                            }
                        }
                    }
                }
            }
        }
    }
    EffectiveCore {
        env_prefix: env_split.prefix,
        env_suffix: env_split.suffix,
        codex_json_prefix: "",
        codex_json_suffix: "",
        is_codex_json_wrapped: false,
        exit_code: None,
        core: Cow::Borrowed(env_split.core),
        standalone: env_split.standalone,
    }
}

fn is_exhaustive_code_query(user_query: &str) -> bool {
    let low = user_query.to_ascii_lowercase();
    low.contains("entire file")
        || low.contains("whole file")
        || low.contains("line by line")
        || low.contains("every line")
        || low.contains("every single line")
        || low.contains("verbatim")
        || low.contains("do not skip")
        || low.contains("don't skip")
        || low.contains("without skipping")
        || low.contains("full contents")
}

fn is_recall_tool_call(tool_name: &str, command: Option<&str>) -> bool {
    let low = tool_name.to_ascii_lowercase();
    if low == "pare_get"
        || low == "pare_recall"
        || low == "mcp__pare__pare_get"
        || low.ends_with("__pare_get")
        || low.ends_with("__pare_recall")
        || low.ends_with("_retrieve")
    {
        return true;
    }
    let is_shell = matches!(
        low.as_str(),
        "bash"
            | "run_command"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "local_shell_call"
            | "shell_call"
            | "terminal"
            | "execute_command"
            | "exec_command"
    );
    if is_shell {
        if let Some(cmd) = command {
            if cmd.contains("pare recall ") || cmd.contains("pare get ") {
                return true;
            }
        }
    }
    false
}

fn trailing_utf8_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

fn build_tool_meta_from_args(
    tool_name: &str,
    args_json: &str,
    origin_user_query: &str,
    assistant_text: &str,
) -> ToolCallMeta {
    let mut file_path = None;
    let mut command = None;
    let mut pattern = None;
    let mut url = None;
    let mut sql = None;
    let mut start_line = None;
    let mut explicit_limit = None;

    if args_json.len() <= MAX_TOOL_INPUT_PARSE_BYTES {
        if let Ok(v) = parse_json(args_json) {
            for k in ["file_path", "path", "filename", "file", "target_file"] {
                if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                    if !s.is_empty() {
                        file_path = Some(s.to_string());
                        break;
                    }
                }
            }
            for k in ["command", "cmd", "script"] {
                if let Some(val) = v.get(k) {
                    if let Some(s) = val.as_str() {
                        if !s.is_empty() {
                            command = Some(s.to_string());
                            break;
                        }
                    } else if let Some(cmd_joined) = join_shell_command_json_value(val) {
                        command = Some(cmd_joined);
                        break;
                    }
                }
            }
            if command.is_none() {
                if let Some(act_cmd) = v
                    .get("action")
                    .and_then(|a| a.get("command"))
                    .and_then(join_shell_command_json_value)
                {
                    command = Some(act_cmd);
                }
            }
            for k in ["pattern", "query", "regex", "glob"] {
                if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                    if !s.is_empty() {
                        pattern = Some(s.to_string());
                        break;
                    }
                }
            }
            for k in ["url", "uri", "endpoint", "href"] {
                if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                    if !s.is_empty() {
                        url = Some(s.to_string());
                        break;
                    }
                }
            }
            for k in ["sql", "statement"] {
                if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                    if !s.is_empty() {
                        sql = Some(s.to_string());
                        break;
                    }
                }
            }
            for k in ["offset", "start_line", "line"] {
                if let Some(n) = v.get(k).and_then(|x| x.as_i64()) {
                    if n >= 1 {
                        start_line = Some(n as usize);
                        break;
                    }
                }
            }
            for k in ["limit", "max_lines", "num_lines"] {
                if let Some(n) = v.get(k).and_then(|x| x.as_i64()) {
                    if n >= 1 {
                        explicit_limit = Some(n as usize);
                        break;
                    }
                }
            }
            if explicit_limit.is_none() {
                if let Some(end_l) = v.get("end_line").and_then(|x| x.as_i64()) {
                    if end_l >= 1 {
                        let s = start_line.unwrap_or(1);
                        explicit_limit = Some((end_l as usize).saturating_sub(s).saturating_add(1));
                    }
                }
            }
        }
    }

    let is_recall_tool = is_recall_tool_call(tool_name, command.as_deref());
    let mut intent = String::new();
    let tail_asst = trailing_utf8_slice(assistant_text, MAX_ASSISTANT_INTENT_BYTES).trim();
    if !tail_asst.is_empty() {
        intent.push_str(tail_asst);
    }
    if tool_name.to_ascii_lowercase().starts_with("mcp__") {
        if !intent.is_empty() {
            intent.push(' ');
        }
        intent.push_str(tool_name);
    }
    if let Some(ref fp) = file_path {
        if !intent.is_empty() {
            intent.push(' ');
        }
        intent.push_str(fp);
    }
    if let Some(ref u) = url {
        if !intent.is_empty() {
            intent.push(' ');
        }
        intent.push_str(trailing_utf8_slice(u, 200));
    }
    if let Some(ref sq) = sql {
        if !intent.is_empty() {
            intent.push(' ');
        }
        intent.push_str(trailing_utf8_slice(sq, 200));
    }
    if let Some(ref pat) = pattern {
        if !intent.is_empty() {
            intent.push(' ');
        }
        intent.push_str(pat);
    }
    if let Some(ref cmd) = command {
        if !intent.is_empty() {
            intent.push(' ');
        }
        let c_tail = trailing_utf8_slice(cmd, 200);
        intent.push_str(c_tail);
    }

    ToolCallMeta {
        tool_name: tool_name.to_string(),
        origin_user_query: origin_user_query.to_string(),
        assistant_intent: intent,
        file_path,
        command,
        pattern,
        url,
        sql,
        start_line,
        explicit_limit,
        is_recall_tool,
    }
}

fn join_shell_command_json_value(val: &crate::json::Json) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        return if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    let arr = val.as_arr()?;
    let parts: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
    if parts.is_empty() {
        return None;
    }

    if parts.len() == 3 {
        let base = parts[0].rsplit('/').next().unwrap_or(parts[0]);
        if matches!(base, "bash" | "sh" | "zsh") && matches!(parts[1], "-c" | "-lc" | "-cl") {
            let inner = parts[2].trim();
            if !inner.is_empty() {
                return Some(inner.to_string());
            }
        }
    }
    let joined = parts.join(" ");
    if joined.trim().is_empty() {
        None
    } else {
        Some(joined)
    }
}

fn extract_responses_call_meta_from_json(
    item: &crate::json::Json,
    origin_user: &str,
    asst_ctx: &str,
) -> Option<(String, ToolCallMeta)> {
    let it_type = item.get("type").and_then(|x| x.as_str())?;
    match it_type {
        "function_call" => {
            let cid = item.get("call_id").and_then(|x| x.as_str())?;
            let name = item.get("name").and_then(|x| x.as_str())?;
            let args_str = item.get("arguments").and_then(|x| x.as_str()).unwrap_or("");
            Some((
                cid.to_string(),
                build_tool_meta_from_args(name, args_str, origin_user, asst_ctx),
            ))
        }
        "custom_tool_call" => {
            let cid = item.get("call_id").and_then(|x| x.as_str())?;
            let name = item.get("name").and_then(|x| x.as_str())?;
            let args_str = item
                .get("input")
                .map(|x| {
                    x.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| x.to_string_compact())
                })
                .unwrap_or_default();
            Some((
                cid.to_string(),
                build_tool_meta_from_args(name, &args_str, origin_user, asst_ctx),
            ))
        }
        "local_shell_call" | "shell_call" => {
            let cid = item.get("call_id").and_then(|x| x.as_str())?;
            let cmd = item
                .get("action")
                .and_then(|a| a.get("command"))
                .and_then(join_shell_command_json_value)
                .or_else(|| item.get("command").and_then(join_shell_command_json_value));
            let mut args_buf = String::new();
            if let Some(ref c) = cmd {
                args_buf.push_str("{\"command\":");
                write_escaped_str(c, &mut args_buf);
                args_buf.push('}');
            }
            Some((
                cid.to_string(),
                build_tool_meta_from_args(it_type, &args_buf, origin_user, asst_ctx),
            ))
        }
        "mcp_call" => {
            let cid = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|x| x.as_str())?;
            let raw_name = item.get("name").and_then(|x| x.as_str()).unwrap_or("mcp");
            let server_label = item.get("server_label").and_then(|x| x.as_str()).unwrap_or("");
            let full_name = if raw_name.to_ascii_lowercase().starts_with("mcp__") {
                raw_name.to_string()
            } else if !server_label.is_empty() {
                format!("mcp__{}__{}", server_label, raw_name)
            } else {
                format!("mcp__{}", raw_name)
            };
            let args_str = item
                .get("arguments")
                .map(|x| {
                    x.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| x.to_string_compact())
                })
                .unwrap_or_default();
            Some((
                cid.to_string(),
                build_tool_meta_from_args(&full_name, &args_str, origin_user, asst_ctx),
            ))
        }
        "computer_call" => {
            let cid = item.get("call_id").and_then(|x| x.as_str())?;
            let args_str = item
                .get("action")
                .map(|x| x.to_string_compact())
                .unwrap_or_default();
            Some((
                cid.to_string(),
                build_tool_meta_from_args("computer_call", &args_str, origin_user, asst_ctx),
            ))
        }
        _ => None,
    }
}

fn message_role(body: &[u8], msg_span: JsonSpan) -> Option<String> {
    let sp = find_field_span(body, msg_span, "role")?;
    decode_str_span(body, sp).ok()
}

fn message_has_content_cache_control(body: &[u8], msg_span: JsonSpan) -> bool {
    if find_field_span(body, msg_span, "cache_control").is_some() {
        return true;
    }
    let Some(content_sp) = find_field_span(body, msg_span, "content") else {
        return false;
    };
    if body.get(content_sp.start) != Some(&b'[') {
        return false;
    }
    let Some(blocks) = scan_array_elements(body, content_sp) else {
        return false;
    };
    for blk in blocks {
        if body.get(blk.start) == Some(&b'{')
            && find_field_span(body, blk, "cache_control").is_some()
        {
            return true;
        }
    }
    false
}

fn message_has_tool_result(body: &[u8], msg_span: JsonSpan) -> bool {
    let Some(content_sp) = find_field_span(body, msg_span, "content") else {
        return false;
    };
    if body.get(content_sp.start) != Some(&b'[') {
        return false;
    }
    let Some(blocks) = scan_array_elements(body, content_sp) else {
        return false;
    };
    for blk in blocks {
        if body.get(blk.start) == Some(&b'{') {
            if let Some(tsp) = find_field_span(body, blk, "type") {
                if decode_str_span(body, tsp).ok().as_deref() == Some("tool_result") {
                    return true;
                }
            }
        }
    }
    false
}

fn compute_anthropic_frozen_floor(body: &[u8], msg_spans: &[JsonSpan]) -> usize {
    if msg_spans.is_empty() {
        return 0;
    }
    let mut saw_cc = false;
    let mut floor = 0usize;
    for (i, &span) in msg_spans.iter().enumerate() {
        if message_has_content_cache_control(body, span) {
            saw_cc = true;
            floor = i + 1;
        }
    }
    if !saw_cc {

        for i in (0..msg_spans.len()).rev() {
            if message_role(body, msg_spans[i]).as_deref() == Some("user") {
                return i;
            }
        }
        return msg_spans.len().saturating_sub(1);
    }
    let last = msg_spans.len() - 1;
    if floor > last {
        if last > 0
            && message_role(body, msg_spans[last]).as_deref() == Some("system")
            && message_has_tool_result(body, msg_spans[last - 1])
        {
            return last - 1;
        }
        return last;
    }
    floor
}

fn extract_anthropic_candidates(
    body: &[u8],
    root: JsonSpan,
    aged_ttl_expired: bool,
) -> Option<Vec<CandidateBlock>> {

    if let Some(thread_sp) = find_field_span(body, root, "thread") {
        if body.get(thread_sp.start) == Some(&b'{') {
            if let Some(tsp) = find_field_span(body, thread_sp, "type") {
                if decode_str_span(body, tsp).ok().as_deref() == Some("continue") {
                    return None;
                }
            }
        }
    }

    let msgs_sp = find_field_span(body, root, "messages")?;
    let msg_spans = scan_array_elements(body, msgs_sp)?;
    let frozen_floor = compute_anthropic_frozen_floor(body, &msg_spans);
    let aged_cutoff = msg_spans.len().saturating_sub(2);

    let mut cur_user_query = String::new();
    let mut cur_assistant_text = String::new();
    let mut prev_assistant_text = String::new();
    let mut turns_since_user: usize = 0;
    let mut tool_by_id: HashMap<String, ToolCallMeta> = HashMap::new();
    let mut candidates = Vec::new();

    for (idx, &msg_sp) in msg_spans.iter().enumerate() {
        if body.get(msg_sp.start) != Some(&b'{') {
            continue;
        }
        let role = match message_role(body, msg_sp) {
            Some(r) => r,
            None => continue,
        };
        let Some(content_sp) = find_field_span(body, msg_sp, "content") else {
            continue;
        };
        let is_live = idx >= frozen_floor;
        let aged_eligible = aged_ttl_expired && idx < aged_cutoff && !is_live;

        if role == "assistant" {
            turns_since_user = turns_since_user.saturating_add(1);
            if !cur_assistant_text.trim().is_empty() {
                prev_assistant_text = cur_assistant_text.clone();
            }
            cur_assistant_text.clear();
            if body.get(content_sp.start) == Some(&b'"') {
                if let Ok(t) = decode_str_span(body, content_sp) {
                    cur_assistant_text = trailing_utf8_slice(&t, MAX_ASSISTANT_INTENT_BYTES).to_string();
                }
            } else if body.get(content_sp.start) == Some(&b'[') {
                if let Some(blocks) = scan_array_elements(body, content_sp) {
                    for blk in blocks {
                        if body.get(blk.start) != Some(&b'{') {
                            continue;
                        }
                        let btype = find_field_span(body, blk, "type")
                            .and_then(|s| decode_str_span(body, s).ok())
                            .unwrap_or_default();
                        if btype == "text" {
                            if let Some(tsp) = find_field_span(body, blk, "text") {
                                if let Ok(t) = decode_str_span(body, tsp) {
                                    if !cur_assistant_text.is_empty() {
                                        cur_assistant_text.push('\n');
                                    }
                                    cur_assistant_text.push_str(&t);
                                    if cur_assistant_text.len() > MAX_ASSISTANT_INTENT_BYTES {
                                        cur_assistant_text = trailing_utf8_slice(
                                            &cur_assistant_text,
                                            MAX_ASSISTANT_INTENT_BYTES,
                                        )
                                        .to_string();
                                    }
                                }
                            }
                        } else if btype == "tool_use" {
                            let id = find_field_span(body, blk, "id")
                                .and_then(|s| decode_str_span(body, s).ok());
                            let name = find_field_span(body, blk, "name")
                                .and_then(|s| decode_str_span(body, s).ok());
                            if let (Some(id), Some(name)) = (id, name) {
                                let args_slice = find_field_span(body, blk, "input")
                                    .and_then(|isp| body.get(isp.start..isp.end))
                                    .and_then(|b| std::str::from_utf8(b).ok())
                                    .unwrap_or("");
                                let asst_ctx = if !cur_assistant_text.trim().is_empty() {
                                    cur_assistant_text.as_str()
                                } else {
                                    prev_assistant_text.as_str()
                                };
                                let meta = build_tool_meta_from_args(
                                    &name,
                                    args_slice,
                                    &cur_user_query,
                                    asst_ctx,
                                );
                                tool_by_id.insert(id, meta);
                            }
                        }
                    }
                }
            }
        } else if role == "user" {
            let mut deferred_user_texts: Vec<String> = Vec::new();
            let recent_asst = if !cur_assistant_text.trim().is_empty() {
                cur_assistant_text.as_str()
            } else {
                prev_assistant_text.as_str()
            };
            if body.get(content_sp.start) == Some(&b'"') {
                if let Ok(t) = decode_str_span(body, content_sp) {
                    if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                        deferred_user_texts.push(t);
                    }
                }
            } else if body.get(content_sp.start) == Some(&b'[') {
                if let Some(blocks) = scan_array_elements(body, content_sp) {
                    for blk in blocks {
                        if body.get(blk.start) != Some(&b'{') {
                            continue;
                        }
                        let btype = find_field_span(body, blk, "type")
                            .and_then(|s| decode_str_span(body, s).ok())
                            .unwrap_or_default();
                        if btype == "tool_result" {
                            let tid = find_field_span(body, blk, "tool_use_id")
                                .and_then(|s| decode_str_span(body, s).ok());
                            let meta = tid.as_deref().and_then(|id| tool_by_id.get(id)).cloned();
                            if meta.as_ref().map(|m| m.is_recall_tool).unwrap_or(false) {
                                continue;
                            }
                            let origin_user = meta
                                .as_ref()
                                .map(|m| m.origin_user_query.clone())
                                .unwrap_or_else(|| cur_user_query.clone());
                            let rich = build_rich_query(
                                meta.as_ref(),
                                &origin_user,
                                recent_asst,
                                turns_since_user,
                            );
                            if let Some(tr_content) = find_field_span(body, blk, "content") {
                                if body.get(tr_content.start) == Some(&b'"') {
                                    if let Ok(raw_text) = decode_str_span(body, tr_content) {
                                        candidates.push(CandidateBlock {
                                            msg_idx: idx,
                                            span: tr_content,
                                            tool_use_id: tid.clone(),
                                            raw_text,
                                            is_live,
                                            aged_eligible,
                                            meta: meta.clone(),
                                            user_query: origin_user.clone(),
                                            rich_query: rich.clone(),
                                            turns_since_user,
                                        });
                                    }
                                } else if body.get(tr_content.start) == Some(&b'[') {
                                    if let Some(parts) = scan_array_elements(body, tr_content) {
                                        for (p_idx, part) in parts.into_iter().enumerate() {
                                            if body.get(part.start) != Some(&b'{') {
                                                continue;
                                            }
                                            let ptype = find_field_span(body, part, "type")
                                                .and_then(|s| decode_str_span(body, s).ok())
                                                .unwrap_or_default();
                                            if matches!(ptype.as_str(), "text" | "input_text" | "output_text" | "") {
                                                if let Some(tsp) = find_field_span(body, part, "text") {
                                                    if let Ok(raw_text) = decode_str_span(body, tsp) {
                                                        let part_tid = tid.as_ref().map(|id| {
                                                            if p_idx == 0 {
                                                                id.clone()
                                                            } else {
                                                                format!("{}#{}", id, p_idx)
                                                            }
                                                        });
                                                        candidates.push(CandidateBlock {
                                                            msg_idx: idx,
                                                            span: tsp,
                                                            tool_use_id: part_tid,
                                                            raw_text,
                                                            is_live,
                                                            aged_eligible,
                                                            meta: meta.clone(),
                                                            user_query: origin_user.clone(),
                                                            rich_query: rich.clone(),
                                                            turns_since_user,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if btype == "text" {
                            if let Some(tsp) = find_field_span(body, blk, "text") {
                                if let Ok(t) = decode_str_span(body, tsp) {
                                    if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                                        deferred_user_texts.push(t);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !deferred_user_texts.is_empty() {
                let joined = deferred_user_texts.join("\n");
                cur_user_query = trailing_utf8_slice(&joined, MAX_USER_QUERY_BYTES).to_string();
                turns_since_user = 0;
            }
        }
    }

    Some(candidates)
}

fn extract_openai_responses_candidates(
    body: &[u8],
    root: JsonSpan,
    recent_calls: &Mutex<RecentCallMeta>,
    aged_ttl_expired: bool,
) -> Option<Vec<CandidateBlock>> {
    let input_sp = find_field_span(body, root, "input")?;
    if body.get(input_sp.start) != Some(&b'[') {
        return None;
    }
    let items = scan_array_elements(body, input_sp)?;
    let has_prev_resp = find_field_span(body, root, "previous_response_id")
        .map(|sp| body.get(sp.start..sp.end) != Some(b"null"))
        .unwrap_or(false);

    let mut is_tool_out = vec![false; items.len()];
    let mut latest_tool_idx: Option<usize> = None;
    for (i, &it) in items.iter().enumerate() {
        if body.get(it.start) == Some(&b'{') {
            let t = find_field_span(body, it, "type")
                .and_then(|s| decode_str_span(body, s).ok())
                .unwrap_or_default();
            let is_out = matches!(
                t.as_str(),
                "function_call_output"
                    | "custom_tool_call_output"
                    | "local_shell_call_output"
                    | "shell_call_output"
                    | "computer_call_output"
            ) || (t == "mcp_call"
                && find_field_span(body, it, "output")
                    .map(|sp| body.get(sp.start..sp.end) != Some(b"null"))
                    .unwrap_or(false));
            if is_out {
                is_tool_out[i] = true;
                latest_tool_idx = Some(i);
            }
        }
    }

    let mut live_flags = vec![false; items.len()];
    if has_prev_resp {
        for i in 0..items.len() {
            if is_tool_out[i] {
                live_flags[i] = true;
            }
        }
    } else if let Some(last_idx) = latest_tool_idx {
        let mut k = last_idx;
        loop {
            if is_tool_out[k] {
                live_flags[k] = true;
            } else {
                break;
            }
            if k == 0 {
                break;
            }
            k -= 1;
        }
    }

    let aged_cutoff = items.len().saturating_sub(2);
    let mut cur_user_query = String::new();
    let mut cur_assistant_text = String::new();
    let mut prev_assistant_text = String::new();
    let mut turns_since_user: usize = 0;
    let mut tool_by_id: HashMap<String, ToolCallMeta> = HashMap::new();
    let mut candidates = Vec::new();

    for (idx, &it) in items.iter().enumerate() {
        if body.get(it.start) != Some(&b'{') {
            continue;
        }
        let it_type = find_field_span(body, it, "type")
            .and_then(|s| decode_str_span(body, s).ok())
            .unwrap_or_default();
        let role = message_role(body, it).unwrap_or_default();

        if role == "user" {
            if let Some(csp) = find_field_span(body, it, "content") {
                let mut texts = Vec::new();
                if body.get(csp.start) == Some(&b'"') {
                    if let Ok(t) = decode_str_span(body, csp) {
                        if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                            texts.push(t);
                        }
                    }
                } else if body.get(csp.start) == Some(&b'[') {
                    if let Some(parts) = scan_array_elements(body, csp) {
                        for p in parts {
                            if body.get(p.start) != Some(&b'{') {
                                continue;
                            }
                            let pt = find_field_span(body, p, "type")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            if matches!(pt.as_str(), "text" | "input_text") {
                                if let Some(tsp) = find_field_span(body, p, "text") {
                                    if let Ok(t) = decode_str_span(body, tsp) {
                                        if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                                            texts.push(t);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !texts.is_empty() {
                    let joined = texts.join("\n");
                    cur_user_query = trailing_utf8_slice(&joined, MAX_USER_QUERY_BYTES).to_string();
                    turns_since_user = 0;
                }
            }
        } else if role == "assistant" {
            turns_since_user = turns_since_user.saturating_add(1);
            if !cur_assistant_text.trim().is_empty() {
                prev_assistant_text = cur_assistant_text.clone();
            }
            cur_assistant_text.clear();
            if let Some(csp) = find_field_span(body, it, "content") {
                if body.get(csp.start) == Some(&b'"') {
                    if let Ok(t) = decode_str_span(body, csp) {
                        cur_assistant_text =
                            trailing_utf8_slice(&t, MAX_ASSISTANT_INTENT_BYTES).to_string();
                    }
                } else if body.get(csp.start) == Some(&b'[') {
                    if let Some(parts) = scan_array_elements(body, csp) {
                        for p in parts {
                            if let Some(tsp) = find_field_span(body, p, "text") {
                                if let Ok(t) = decode_str_span(body, tsp) {
                                    if !cur_assistant_text.is_empty() {
                                        cur_assistant_text.push('\n');
                                    }
                                    cur_assistant_text.push_str(&t);
                                }
                            }
                        }
                        cur_assistant_text =
                            trailing_utf8_slice(&cur_assistant_text, MAX_ASSISTANT_INTENT_BYTES)
                                .to_string();
                    }
                }
            }
        } else if matches!(
            it_type.as_str(),
            "function_call"
                | "custom_tool_call"
                | "local_shell_call"
                | "shell_call"
                | "computer_call"
        ) {
            let asst_ctx = if !cur_assistant_text.trim().is_empty() {
                cur_assistant_text.as_str()
            } else {
                prev_assistant_text.as_str()
            };
            if it_type == "function_call" || it_type == "custom_tool_call" {
                let call_id = find_field_span(body, it, "call_id")
                    .and_then(|s| decode_str_span(body, s).ok());
                let name = find_field_span(body, it, "name")
                    .and_then(|s| decode_str_span(body, s).ok());
                if let (Some(cid), Some(name)) = (call_id, name) {
                    let args_str = if it_type == "function_call" {
                        find_field_span(body, it, "arguments")
                            .and_then(|s| decode_str_span(body, s).ok())
                            .unwrap_or_default()
                    } else {
                        find_field_span(body, it, "input")
                            .and_then(|s| {
                                if body.get(s.start) == Some(&b'"') {
                                    decode_str_span(body, s).ok()
                                } else {
                                    body.get(s.start..s.end)
                                        .and_then(|b| std::str::from_utf8(b).ok())
                                        .map(|x| x.to_string())
                                }
                            })
                            .unwrap_or_default()
                    };
                    let meta = build_tool_meta_from_args(
                        &name,
                        &args_str,
                        &cur_user_query,
                        asst_ctx,
                    );
                    if let Ok(mut guard) = recent_calls.lock() {
                        guard.insert(cid.clone(), meta.clone());
                    }
                    tool_by_id.insert(cid, meta);
                }
            } else if let Some(slice) = body
                .get(it.start..it.end)
                .filter(|b| b.len() <= MAX_TOOL_INPUT_PARSE_BYTES)
                .and_then(|b| std::str::from_utf8(b).ok())
            {
                if let Ok(v) = parse_json(slice) {
                    if let Some((cid, meta)) =
                        extract_responses_call_meta_from_json(&v, &cur_user_query, asst_ctx)
                    {
                        if let Ok(mut guard) = recent_calls.lock() {
                            guard.insert(cid.clone(), meta.clone());
                        }
                        tool_by_id.insert(cid, meta);
                    }
                }
            }
        } else if matches!(
            it_type.as_str(),
            "function_call_output"
                | "custom_tool_call_output"
                | "local_shell_call_output"
                | "shell_call_output"
                | "computer_call_output"
                | "mcp_call"
        ) {
            let call_id = find_field_span(body, it, "call_id")
                .or_else(|| find_field_span(body, it, "id"))
                .and_then(|s| decode_str_span(body, s).ok());
            let recent_asst = if !cur_assistant_text.trim().is_empty() {
                cur_assistant_text.as_str()
            } else {
                prev_assistant_text.as_str()
            };
            let meta = if it_type == "mcp_call" {
                let raw_name = find_field_span(body, it, "name")
                    .and_then(|s| decode_str_span(body, s).ok())
                    .unwrap_or_else(|| "mcp".to_string());
                let server_label = find_field_span(body, it, "server_label")
                    .and_then(|s| decode_str_span(body, s).ok())
                    .unwrap_or_default();
                let full_name = if raw_name.to_ascii_lowercase().starts_with("mcp__") {
                    raw_name
                } else if !server_label.is_empty() {
                    format!("mcp__{}__{}", server_label, raw_name)
                } else {
                    format!("mcp__{}", raw_name)
                };
                let args_str = find_field_span(body, it, "arguments")
                    .and_then(|s| {
                        if body.get(s.start) == Some(&b'"') {
                            decode_str_span(body, s).ok()
                        } else {
                            body.get(s.start..s.end)
                                .and_then(|b| std::str::from_utf8(b).ok())
                                .map(|x| x.to_string())
                        }
                    })
                    .unwrap_or_default();
                let m = build_tool_meta_from_args(&full_name, &args_str, &cur_user_query, recent_asst);
                if let Some(ref cid) = call_id {
                    if let Ok(mut guard) = recent_calls.lock() {
                        guard.insert(cid.clone(), m.clone());
                    }
                    tool_by_id.insert(cid.clone(), m.clone());
                }
                Some(m)
            } else {
                call_id
                    .as_deref()
                    .and_then(|id| tool_by_id.get(id).cloned())
                    .or_else(|| {
                        call_id
                            .as_deref()
                            .and_then(|id| recent_calls.lock().ok().and_then(|g| g.get(id)))
                    })
                    .or_else(|| {
                        if matches!(
                            it_type.as_str(),
                            "local_shell_call_output" | "shell_call_output"
                        ) {
                            Some(build_tool_meta_from_args(
                                "local_shell_call",
                                "",
                                &cur_user_query,
                                recent_asst,
                            ))
                        } else if it_type == "computer_call_output" {
                            Some(build_tool_meta_from_args(
                                "computer_call",
                                "",
                                &cur_user_query,
                                recent_asst,
                            ))
                        } else {
                            None
                        }
                    })
            };
            if meta.as_ref().map(|m| m.is_recall_tool).unwrap_or(false) {
                continue;
            }
            let origin_user = meta
                .as_ref()
                .filter(|m| !m.origin_user_query.is_empty())
                .map(|m| m.origin_user_query.clone())
                .unwrap_or_else(|| cur_user_query.clone());
            let rich = build_rich_query(meta.as_ref(), &origin_user, recent_asst, turns_since_user);
            let is_live = live_flags[idx];
            let aged_eligible = aged_ttl_expired && idx < aged_cutoff && !is_live;

            if let Some(out_sp) = find_field_span(body, it, "output") {
                if body.get(out_sp.start) == Some(&b'"') {
                    if let Ok(raw_text) = decode_str_span(body, out_sp) {
                        candidates.push(CandidateBlock {
                            msg_idx: idx,
                            span: out_sp,
                            tool_use_id: call_id,
                            raw_text,
                            is_live,
                            aged_eligible,
                            meta,
                            user_query: origin_user,
                            rich_query: rich,
                            turns_since_user,
                        });
                    }
                } else if body.get(out_sp.start) == Some(&b'{') {
                    if let Some(tsp) = find_field_span(body, out_sp, "text") {
                        if body.get(tsp.start) == Some(&b'"') {
                            if let Ok(raw_text) = decode_str_span(body, tsp) {
                                candidates.push(CandidateBlock {
                                    msg_idx: idx,
                                    span: tsp,
                                    tool_use_id: call_id,
                                    raw_text,
                                    is_live,
                                    aged_eligible,
                                    meta,
                                    user_query: origin_user,
                                    rich_query: rich,
                                    turns_since_user,
                                });
                            }
                        }
                    }
                } else if body.get(out_sp.start) == Some(&b'[') {

                    if let Some(parts) = scan_array_elements(body, out_sp) {
                        for (p_idx, part) in parts.into_iter().enumerate() {
                            if body.get(part.start) != Some(&b'{') {
                                continue;
                            }
                            let ptype = find_field_span(body, part, "type")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            if matches!(ptype.as_str(), "input_text" | "text" | "output_text" | "") {
                                if let Some(tsp) = find_field_span(body, part, "text") {
                                    if let Ok(raw_text) = decode_str_span(body, tsp) {
                                        let part_cid = call_id.as_ref().map(|id| {
                                            if p_idx == 0 {
                                                id.clone()
                                            } else {
                                                format!("{}#{}", id, p_idx)
                                            }
                                        });
                                        candidates.push(CandidateBlock {
                                            msg_idx: idx,
                                            span: tsp,
                                            tool_use_id: part_cid,
                                            raw_text,
                                            is_live,
                                            aged_eligible,
                                            meta: meta.clone(),
                                            user_query: origin_user.clone(),
                                            rich_query: rich.clone(),
                                            turns_since_user,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Some(candidates)
}

fn extract_openai_chat_candidates(
    body: &[u8],
    root: JsonSpan,
    aged_ttl_expired: bool,
) -> Option<Vec<CandidateBlock>> {
    let msgs_sp = find_field_span(body, root, "messages")?;
    let msgs = scan_array_elements(body, msgs_sp)?;

    let mut is_tool_msg = vec![false; msgs.len()];
    let mut latest_tool_idx: Option<usize> = None;
    for (i, &m) in msgs.iter().enumerate() {
        if message_role(body, m).as_deref() == Some("tool") {
            is_tool_msg[i] = true;
            latest_tool_idx = Some(i);
        }
    }

    let mut live_flags = vec![false; msgs.len()];
    if let Some(last_idx) = latest_tool_idx {
        let mut k = last_idx;
        loop {
            if is_tool_msg[k] {
                live_flags[k] = true;
            } else {
                break;
            }
            if k == 0 {
                break;
            }
            k -= 1;
        }
    }

    let aged_cutoff = msgs.len().saturating_sub(2);
    let mut cur_user_query = String::new();
    let mut cur_assistant_text = String::new();
    let mut prev_assistant_text = String::new();
    let mut turns_since_user: usize = 0;
    let mut tool_by_id: HashMap<String, ToolCallMeta> = HashMap::new();
    let mut candidates = Vec::new();

    for (idx, &m) in msgs.iter().enumerate() {
        let role = match message_role(body, m) {
            Some(r) => r,
            None => continue,
        };
        if role == "user" {
            if let Some(csp) = find_field_span(body, m, "content") {
                let mut texts = Vec::new();
                if body.get(csp.start) == Some(&b'"') {
                    if let Ok(t) = decode_str_span(body, csp) {
                        if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                            texts.push(t);
                        }
                    }
                } else if body.get(csp.start) == Some(&b'[') {

                    if let Some(parts) = scan_array_elements(body, csp) {
                        for p in parts {
                            if body.get(p.start) != Some(&b'{') {
                                continue;
                            }
                            let pt = find_field_span(body, p, "type")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            if matches!(pt.as_str(), "text" | "input_text" | "") {
                                if let Some(tsp) = find_field_span(body, p, "text") {
                                    if let Ok(t) = decode_str_span(body, tsp) {
                                        if !is_harness_envelope_prefix(&t) && !t.trim().is_empty() {
                                            texts.push(t);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !texts.is_empty() {
                    let joined = texts.join("\n");
                    cur_user_query = trailing_utf8_slice(&joined, MAX_USER_QUERY_BYTES).to_string();
                    turns_since_user = 0;
                }
            }
        } else if role == "assistant" {
            turns_since_user = turns_since_user.saturating_add(1);
            if !cur_assistant_text.trim().is_empty() {
                prev_assistant_text = cur_assistant_text.clone();
            }
            cur_assistant_text.clear();
            if let Some(csp) = find_field_span(body, m, "content") {
                if body.get(csp.start) == Some(&b'"') {
                    if let Ok(t) = decode_str_span(body, csp) {
                        cur_assistant_text =
                            trailing_utf8_slice(&t, MAX_ASSISTANT_INTENT_BYTES).to_string();
                    }
                } else if body.get(csp.start) == Some(&b'[') {
                    if let Some(parts) = scan_array_elements(body, csp) {
                        for p in parts {
                            if body.get(p.start) != Some(&b'{') {
                                continue;
                            }
                            let pt = find_field_span(body, p, "type")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            if matches!(pt.as_str(), "text" | "output_text" | "") {
                                if let Some(tsp) = find_field_span(body, p, "text") {
                                    if let Ok(t) = decode_str_span(body, tsp) {
                                        if !cur_assistant_text.is_empty() {
                                            cur_assistant_text.push('\n');
                                        }
                                        cur_assistant_text.push_str(&t);
                                    }
                                }
                            }
                        }
                        cur_assistant_text =
                            trailing_utf8_slice(&cur_assistant_text, MAX_ASSISTANT_INTENT_BYTES)
                                .to_string();
                    }
                }
            }
            if let Some(tc_sp) = find_field_span(body, m, "tool_calls") {
                if let Some(calls) = scan_array_elements(body, tc_sp) {
                    for c in calls {
                        let id = find_field_span(body, c, "id")
                            .and_then(|s| decode_str_span(body, s).ok());
                        let fn_obj = find_field_span(body, c, "function");
                        if let (Some(id), Some(fsp)) = (id, fn_obj) {
                            let name = find_field_span(body, fsp, "name")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            let args = find_field_span(body, fsp, "arguments")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            let asst_ctx = if !cur_assistant_text.trim().is_empty() {
                                cur_assistant_text.as_str()
                            } else {
                                prev_assistant_text.as_str()
                            };
                            let meta = build_tool_meta_from_args(
                                &name,
                                &args,
                                &cur_user_query,
                                asst_ctx,
                            );
                            tool_by_id.insert(id, meta);
                        }
                    }
                }
            }
        } else if role == "tool" {
            let tid = find_field_span(body, m, "tool_call_id")
                .and_then(|s| decode_str_span(body, s).ok());
            let meta = tid.as_deref().and_then(|id| tool_by_id.get(id)).cloned();
            if meta.as_ref().map(|x| x.is_recall_tool).unwrap_or(false) {
                continue;
            }
            let origin_user = meta
                .as_ref()
                .map(|x| x.origin_user_query.clone())
                .unwrap_or_else(|| cur_user_query.clone());
            let recent_asst = if !cur_assistant_text.trim().is_empty() {
                cur_assistant_text.as_str()
            } else {
                prev_assistant_text.as_str()
            };
            let rich = build_rich_query(meta.as_ref(), &origin_user, recent_asst, turns_since_user);
            let is_live = live_flags[idx];
            let aged_eligible = aged_ttl_expired && idx < aged_cutoff && !is_live;

            if let Some(csp) = find_field_span(body, m, "content") {
                if body.get(csp.start) == Some(&b'"') {
                    if let Ok(raw_text) = decode_str_span(body, csp) {
                        candidates.push(CandidateBlock {
                            msg_idx: idx,
                            span: csp,
                            tool_use_id: tid,
                            raw_text,
                            is_live,
                            aged_eligible,
                            meta,
                            user_query: origin_user,
                            rich_query: rich,
                            turns_since_user,
                        });
                    }
                } else if body.get(csp.start) == Some(&b'[') {
                    if let Some(parts) = scan_array_elements(body, csp) {
                        for (p_idx, part) in parts.into_iter().enumerate() {
                            if body.get(part.start) != Some(&b'{') {
                                continue;
                            }
                            let ptype = find_field_span(body, part, "type")
                                .and_then(|s| decode_str_span(body, s).ok())
                                .unwrap_or_default();
                            if matches!(ptype.as_str(), "text" | "input_text" | "output_text" | "") {
                                if let Some(tsp) = find_field_span(body, part, "text") {
                                    if let Ok(raw_text) = decode_str_span(body, tsp) {
                                        let part_tid = tid.as_ref().map(|id| {
                                            if p_idx == 0 {
                                                id.clone()
                                            } else {
                                                format!("{}#{}", id, p_idx)
                                            }
                                        });
                                        candidates.push(CandidateBlock {
                                            msg_idx: idx,
                                            span: tsp,
                                            tool_use_id: part_tid,
                                            raw_text,
                                            is_live,
                                            aged_eligible,
                                            meta: meta.clone(),
                                            user_query: origin_user.clone(),
                                            rich_query: rich.clone(),
                                            turns_since_user,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Some(candidates)
}

fn build_rich_query(
    meta: Option<&ToolCallMeta>,
    origin_user: &str,
    recent_assistant: &str,
    turns_since_user: usize,
) -> String {
    let mut recent = String::new();
    if let Some(m) = meta {
        if !m.assistant_intent.is_empty() {
            recent.push_str(trailing_utf8_slice(&m.assistant_intent, 2048));
        }
    }
    let ra_trim = trailing_utf8_slice(recent_assistant, 1024).trim();
    if !ra_trim.is_empty() && !recent.contains(ra_trim) {
        if !recent.is_empty() {
            recent.push('\n');
        }
        recent.push_str(ra_trim);
    }

    if turns_since_user >= 4 && recent.trim().len() >= 16 {
        return recent;
    }
    let mut out = recent;
    if !origin_user.trim().is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(origin_user);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DispatchKind {
    FileRead,
    Search,
    Command,
    StructuredPayload,
    BrowserDom,
    WebDoc,
    Auto,
}

impl DispatchKind {
    fn tag(&self) -> &'static str {
        match self {
            DispatchKind::FileRead => "read",
            DispatchKind::Search => "search",
            DispatchKind::Command => "cmd",
            DispatchKind::StructuredPayload => "structured",
            DispatchKind::BrowserDom => "dom",
            DispatchKind::WebDoc => "webdoc",
            DispatchKind::Auto => "auto",
        }
    }
}

fn is_shell_tool_name(low: &str) -> bool {
    matches!(
        low,
        "bash"
            | "run_command"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "local_shell_call"
            | "shell_call"
            | "execute_command"
            | "terminal"
            | "exec_command"
    )
}

fn split_simple_shell_tokens(cmd: &str) -> Option<Vec<String>> {
    let bytes = cmd.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    while i < n {
        while i < n && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= n {
            break;
        }
        if matches!(bytes[i], b'|' | b'&' | b';' | b'>' | b'<' | b'\n' | b'\r' | b'`') {
            return None;
        }
        let mut tok = String::new();
        while i < n {
            let b = bytes[i];
            if matches!(b, b' ' | b'\t') {
                break;
            }
            if matches!(b, b'|' | b'&' | b';' | b'>' | b'<' | b'\n' | b'\r' | b'`') {
                return None;
            }
            if b == b'\'' {
                i += 1;
                while i < n && bytes[i] != b'\'' {
                    tok.push(bytes[i] as char);
                    i += 1;
                }
                if i >= n {
                    return None;
                }
                i += 1;
            } else if b == b'"' {
                i += 1;
                while i < n && bytes[i] != b'"' {
                    if bytes[i] == b'`' || (bytes[i] == b'$' && i + 1 < n && bytes[i + 1] == b'(') {
                        return None;
                    }
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 1;
                    }
                    tok.push(bytes[i] as char);
                    i += 1;
                }
                if i >= n {
                    return None;
                }
                i += 1;
            } else {
                if matches!(b, b'*' | b'?' | b'[' | b']')
                    || (b == b'$' && i + 1 < n && bytes[i + 1] == b'(')
                {
                    return None;
                }
                if b == b'\\' && i + 1 < n {
                    i += 1;
                }
                tok.push(bytes[i] as char);
                i += 1;
            }
        }
        tokens.push(tok);
    }
    if tokens.is_empty() {
        None
    } else {
        Some(tokens)
    }
}

fn is_valid_single_file_arg(arg: &str) -> bool {
    !arg.is_empty()
        && arg != "-"
        && !arg.starts_with('-')
        && !arg.starts_with("/dev/")
        && !arg.starts_with("/proc/")
}

fn parse_sed_print_range(expr: &str) -> Option<(usize, Option<usize>)> {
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

fn strip_leading_cd_prefix(cmd: &str) -> &str {
    let s = cmd.trim_start();
    let Some(after_cd) = s.strip_prefix("cd") else {
        return s;
    };
    if !after_cd.starts_with(' ') && !after_cd.starts_with('\t') {
        return s;
    }
    let bytes = after_cd.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i >= n {
        return s;
    }

    let mut tok_len = 0usize;
    while i < n && !matches!(bytes[i], b' ' | b'\t' | b';' | b'&') {
        let b = bytes[i];
        if matches!(b, b'|' | b'>' | b'<' | b'`' | b'\n' | b'\r') {
            return s;
        }
        if b == b'\'' {
            i += 1;
            while i < n && bytes[i] != b'\'' {
                i += 1;
                tok_len += 1;
            }
            if i >= n {
                return s;
            }
            i += 1;
        } else if b == b'"' {
            i += 1;
            while i < n && bytes[i] != b'"' {
                if bytes[i] == b'`' || (bytes[i] == b'$' && i + 1 < n && bytes[i + 1] == b'(') {
                    return s;
                }
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 1;
                }
                i += 1;
                tok_len += 1;
            }
            if i >= n {
                return s;
            }
            i += 1;
        } else {
            if b == b'$' && i + 1 < n && bytes[i + 1] == b'(' {
                return s;
            }
            if b == b'\\' && i + 1 < n {
                i += 1;
            }
            i += 1;
            tok_len += 1;
        }
    }
    if tok_len == 0 {
        return s;
    }
    while i < n && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i < n && bytes[i] == b';' {
        after_cd[i + 1..].trim_start()
    } else if i + 1 < n && bytes[i] == b'&' && bytes[i + 1] == b'&' {
        after_cd[i + 2..].trim_start()
    } else {
        s
    }
}

fn parse_single_file_bash_read(cmd: &str) -> Option<(String, Option<usize>, Option<usize>)> {
    let eff_cmd = strip_leading_cd_prefix(cmd);
    let tokens = split_simple_shell_tokens(eff_cmd)?;
    let mut idx = 0usize;

    while idx < tokens.len()
        && tokens[idx].contains('=')
        && !tokens[idx].starts_with('=')
        && !tokens[idx].starts_with('-')
    {
        idx += 1;
    }
    let prog = tokens.get(idx)?.as_str();
    let base = prog.rsplit('/').next().unwrap_or(prog);
    let args = &tokens[idx + 1..];

    match base {
        "cat" => {
            let mut file: Option<String> = None;
            let mut after_dd = false;
            for arg in args {
                if !after_dd && arg == "--" {
                    after_dd = true;
                    continue;
                }
                if !after_dd && arg.starts_with('-') && arg.len() > 1 {
                    let ok = matches!(
                        arg.as_str(),
                        "--number" | "--number-nonblank" | "--squeeze-blank" | "--show-ends" | "--show-tabs" | "--show-all"
                    ) || (!arg.starts_with("--")
                        && arg[1..]
                            .bytes()
                            .all(|b| matches!(b, b'n' | b'b' | b's' | b'A' | b'E' | b'T' | b'v' | b'e' | b't' | b'u')));
                    if !ok {
                        return None;
                    }
                    continue;
                }
                if file.is_some() || !is_valid_single_file_arg(arg) {
                    return None;
                }
                file = Some(arg.clone());
            }
            file.map(|f| (f, Some(1), None))
        }
        "nl" => {
            let mut file: Option<String> = None;
            let mut start_line: Option<usize> = Some(1);
            let mut i = 0usize;
            let mut after_dd = false;
            while i < args.len() {
                let arg = args[i].as_str();
                if !after_dd && arg == "--" {
                    after_dd = true;
                    i += 1;
                    continue;
                }
                if !after_dd && arg.starts_with('-') && arg.len() > 1 {
                    if arg == "-v" {
                        let val = args.get(i + 1)?;
                        start_line = val.parse::<usize>().ok().filter(|&n| n >= 1);
                        i += 2;
                        continue;
                    }
                    if let Some(rest) = arg.strip_prefix("-v") {
                        start_line = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                        i += 1;
                        continue;
                    }
                    if matches!(arg, "-b" | "-d" | "-f" | "-h" | "-i" | "-l" | "-n" | "-s" | "-w") {
                        i += 2;
                        if i > args.len() {
                            return None;
                        }
                        continue;
                    }
                    if arg.starts_with("--")
                        || matches!(
                            arg.as_bytes().get(1).copied(),
                            Some(b'b' | b'd' | b'f' | b'h' | b'i' | b'l' | b'n' | b'p' | b's' | b'w')
                        )
                    {
                        i += 1;
                        continue;
                    }
                    return None;
                }
                if file.is_some() || !is_valid_single_file_arg(arg) {
                    return None;
                }
                file = Some(arg.to_string());
                i += 1;
            }
            file.map(|f| (f, start_line, None))
        }
        "head" | "tail" => {
            let is_tail = base == "tail";
            let mut file: Option<String> = None;
            let mut start_line: Option<usize> = if is_tail { None } else { Some(1) };
            let mut explicit_limit: Option<usize> = Some(10);
            let mut i = 0usize;
            let mut after_dd = false;
            while i < args.len() {
                let arg = args[i].as_str();
                if !after_dd && arg == "--" {
                    after_dd = true;
                    i += 1;
                    continue;
                }
                if !after_dd && arg.starts_with('-') && arg.len() > 1 {
                    if arg == "-n" || arg == "--lines" {
                        let val = args.get(i + 1)?;
                        if is_tail {
                            if let Some(plus) = val.strip_prefix('+') {
                                start_line = plus.parse::<usize>().ok().filter(|&n| n >= 1);
                                explicit_limit = None;
                            } else {
                                explicit_limit = val.parse::<usize>().ok().filter(|&n| n >= 1);
                            }
                        } else {
                            explicit_limit = val.parse::<usize>().ok().filter(|&n| n >= 1);
                        }
                        i += 2;
                        continue;
                    }
                    if let Some(rest) = arg.strip_prefix("-n").or_else(|| arg.strip_prefix("--lines=")) {
                        if is_tail {
                            if let Some(plus) = rest.strip_prefix('+') {
                                start_line = plus.parse::<usize>().ok().filter(|&n| n >= 1);
                                explicit_limit = None;
                            } else {
                                explicit_limit = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                            }
                        } else {
                            explicit_limit = rest.parse::<usize>().ok().filter(|&n| n >= 1);
                        }
                        i += 1;
                        continue;
                    }
                    if arg[1..].bytes().all(|b| b.is_ascii_digit()) {
                        explicit_limit = arg[1..].parse::<usize>().ok().filter(|&n| n >= 1);
                        i += 1;
                        continue;
                    }
                    if matches!(arg, "-q" | "-v" | "--quiet" | "--silent" | "--verbose") {
                        i += 1;
                        continue;
                    }

                    return None;
                }
                if file.is_some() || !is_valid_single_file_arg(arg) {
                    return None;
                }
                file = Some(arg.to_string());
                i += 1;
            }
            file.map(|f| (f, start_line, explicit_limit))
        }
        "sed" => {
            let mut quiet = false;
            let mut expr: Option<String> = None;
            let mut file: Option<String> = None;
            let mut i = 0usize;
            while i < args.len() {
                let arg = args[i].as_str();
                if matches!(arg, "-n" | "--quiet" | "--silent") {
                    quiet = true;
                    i += 1;
                    continue;
                }
                if arg == "-e" || arg == "--expression" {
                    if expr.is_some() {
                        return None;
                    }
                    expr = Some(args.get(i + 1)?.clone());
                    i += 2;
                    continue;
                }
                if arg.starts_with('-') {

                    return None;
                }
                if expr.is_none() {
                    expr = Some(arg.to_string());
                } else if file.is_none() && is_valid_single_file_arg(arg) {
                    file = Some(arg.to_string());
                } else {
                    return None;
                }
                i += 1;
            }
            if !quiet {
                return None;
            }
            let (start, limit) = parse_sed_print_range(expr.as_deref()?)?;
            file.map(|f| (f, Some(start), limit))
        }
        _ => None,
    }
}

fn effective_file_read_info(meta: Option<&ToolCallMeta>) -> (Option<String>, Option<usize>, Option<usize>) {
    let Some(m) = meta else {
        return (None, None, None);
    };
    if let Some(ref fp) = m.file_path {
        return (Some(fp.clone()), m.start_line, m.explicit_limit);
    }
    let low = m.tool_name.to_ascii_lowercase();
    if is_shell_tool_name(&low) {
        if let Some((fp, sl, lim)) = m.command.as_deref().and_then(parse_single_file_bash_read) {
            return (Some(fp), sl.or(m.start_line), lim.or(m.explicit_limit));
        }
    }
    (None, m.start_line, m.explicit_limit)
}

fn is_code_file_path(path: Option<&str>) -> bool {
    let Some(p) = path else {
        return false;
    };
    let low = p.to_ascii_lowercase();
    for ext in [
        ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".java", ".c", ".cc",
        ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cs", ".rb", ".php", ".swift", ".kt", ".kts",
        ".scala", ".zig", ".lua", ".sh", ".bash", ".zsh", ".ps1", ".sql", ".proto", ".graphql",
        ".gql", ".prisma", ".tf", ".hcl", ".ex", ".exs", ".erl", ".hs", ".ml", ".nim", ".dart",
        ".vue", ".svelte", ".css", ".scss",
    ] {
        if low.ends_with(ext) {
            return true;
        }
    }
    false
}

fn looks_like_aria_snapshot(text: &str) -> bool {
    let mut aria_hits = 0usize;
    let mut ref_hits = 0usize;
    for line in text.lines().take(80) {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("- ") {
            let role = rest.split([' ', ':', '"', '[']).next().unwrap_or("");
            if matches!(
                role,
                "generic"
                    | "navigation"
                    | "main"
                    | "banner"
                    | "contentinfo"
                    | "complementary"
                    | "region"
                    | "button"
                    | "link"
                    | "heading"
                    | "textbox"
                    | "searchbox"
                    | "combobox"
                    | "listbox"
                    | "option"
                    | "checkbox"
                    | "radio"
                    | "switch"
                    | "slider"
                    | "tab"
                    | "tablist"
                    | "tabpanel"
                    | "menuitem"
                    | "menu"
                    | "list"
                    | "listitem"
                    | "dialog"
                    | "alert"
                    | "status"
                    | "table"
                    | "row"
                    | "cell"
                    | "columnheader"
                    | "grid"
                    | "gridcell"
                    | "img"
                    | "paragraph"
                    | "text"
                    | "none"
                    | "presentation"
                    | "document"
                    | "article"
                    | "section"
                    | "form"
                    | "group"
                    | "toolbar"
                    | "tree"
                    | "treeitem"
            ) {
                aria_hits += 1;
            }
            if rest.contains("[ref=") || rest.contains("aria-ref=") {
                ref_hits += 1;
            }
        }
    }
    aria_hits >= 5 || (aria_hits >= 3 && ref_hits >= 2)
}

fn looks_like_html_or_xml(text: &str) -> bool {
    let ts = text.trim_start();
    let head = &ts[..ts.len().min(512)];
    let low = head.to_ascii_lowercase();
    low.starts_with("<!doctype html")
        || low.starts_with("<html")
        || low.starts_with("<?xml")
        || (low.starts_with('<')
            && (low.contains("<head")
                || low.contains("<body")
                || low.contains("<div")
                || low.contains("<section")
                || low.contains("<article")
                || low.contains("<main")))
}

fn looks_like_sql_or_csv_table(text: &str) -> bool {
    let mut lines_checked = 0usize;
    let mut pipe_rows = 0usize;
    let mut box_rows = 0usize;
    let mut sep_seen = false;
    let mut comma_cols: Option<usize> = None;
    let mut comma_consistent = 0usize;
    for line in text.lines().take(40) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        lines_checked += 1;
        if t.contains('│') || t.starts_with('┌') || t.starts_with('├') || t.starts_with('└') {
            box_rows += 1;
        }
        if t.contains(" | ") || (t.starts_with('|') && t.ends_with('|')) {
            pipe_rows += 1;
        }
        if (t.contains("---+") || t.contains("+---") || t.contains("---|---") || t.contains("|---"))
            && t.len() >= 5
        {
            sep_seen = true;
        }
        if !t.starts_with('{') && !t.starts_with('[') && !t.starts_with('<') {
            let commas = t.bytes().filter(|&b| b == b',').count();
            if commas >= 2 {
                match comma_cols {
                    None => {
                        comma_cols = Some(commas);
                        comma_consistent = 1;
                    }
                    Some(prev) if prev == commas => {
                        comma_consistent += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    box_rows >= 5
        || (sep_seen && pipe_rows >= 4)
        || (lines_checked >= 15 && comma_consistent * 10 >= lines_checked * 8)
}

fn looks_like_yaml_payload(text: &str) -> bool {
    let mut kv = 0usize;
    let mut non_empty = 0usize;
    for line in text.lines().take(40) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        non_empty += 1;
        if t.contains(": ") || t.ends_with(':') || t.starts_with("- ") {
            kv += 1;
        }
    }
    non_empty >= 8 && kv * 100 >= non_empty * 70
}

fn looks_like_structured_payload(text: &str) -> bool {
    let ts = text.trim_start();
    if ts.starts_with('{') || ts.starts_with('[') {
        return true;
    }
    looks_like_sql_or_csv_table(text)
}

fn classify_tool_dispatch(meta: Option<&ToolCallMeta>, core: &str) -> DispatchKind {
    if let Some(m) = meta {
        let low = m.tool_name.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "read" | "read_file" | "view_file" | "cat" | "open_file"
        ) || low.ends_with("__read_file")
        {
            return DispatchKind::FileRead;
        }
        if matches!(
            low.as_str(),
            "grep" | "glob" | "grep_search" | "find_by_name" | "list_dir" | "ripgrep" | "rg"
        ) {
            return DispatchKind::Search;
        }
        if is_shell_tool_name(&low) {
            if m.command.as_deref().and_then(parse_single_file_bash_read).is_some() {
                return DispatchKind::FileRead;
            }
            return DispatchKind::Command;
        }

        if low.contains("snapshot")
            || low.contains("aria")
            || low.contains("accessibility")
            || low.contains("browser_dom")
            || (low == "computer_call" && (looks_like_aria_snapshot(core) || looks_like_html_or_xml(core)))
        {
            return DispatchKind::BrowserDom;
        }

        if !is_code_file_path(m.file_path.as_deref())
            && (matches!(
                low.as_str(),
                "webfetch" | "web_fetch" | "fetch" | "fetch_url" | "http_get" | "web_search" | "websearch"
            ) || low.ends_with("__webfetch")
                || low.ends_with("__web_fetch")
                || low.ends_with("__fetch")
                || low.ends_with("__fetch_url"))
        {
            let ts = core.trim_start();
            if ts.starts_with('{') || ts.starts_with('[') {
                return DispatchKind::StructuredPayload;
            }
            return DispatchKind::WebDoc;
        }

        if low.starts_with("mcp__") {
            if is_code_file_path(m.file_path.as_deref()) {
                return DispatchKind::FileRead;
            }
            if looks_like_aria_snapshot(core) {
                return DispatchKind::BrowserDom;
            }
            if looks_like_html_or_xml(core) {
                return DispatchKind::WebDoc;
            }
            return DispatchKind::StructuredPayload;
        }

        if m.sql.is_some() && !is_code_file_path(m.file_path.as_deref()) {
            return DispatchKind::StructuredPayload;
        }
    }
    if looks_like_aria_snapshot(core) {
        return DispatchKind::BrowserDom;
    }
    if looks_like_numbered_source(core) {
        return DispatchKind::FileRead;
    }
    if meta.map_or(true, |m| !is_code_file_path(m.file_path.as_deref())) {
        if looks_like_structured_payload(core) {
            return DispatchKind::StructuredPayload;
        }
        if looks_like_html_or_xml(core) {
            return DispatchKind::WebDoc;
        }
    }
    DispatchKind::Auto
}

fn looks_like_numbered_source(text: &str) -> bool {
    let mut numbered = 0usize;
    let mut non_empty = 0usize;
    for line in text.lines().take(20) {
        if line.trim().is_empty() {
            continue;
        }
        non_empty += 1;
        let ts = line.trim_start_matches(' ');
        let d = ts.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=6).contains(&d) {
            let rest = &ts[d..];
            if rest.starts_with('→') || rest.starts_with(": ") || rest.starts_with('\t') {
                numbered += 1;
            }
        }
    }
    non_empty >= 4 && numbered * 2 >= non_empty
}

fn looks_like_binary_payload(text: &str) -> bool {
    let sample = &text.as_bytes()[..text.len().min(4096)];
    if sample.is_empty() {
        return false;
    }
    let bad = sample
        .iter()
        .filter(|&&b| b == 0 || (b < 0x09) || (b > 0x0d && b < 0x20 && b != 0x1b))
        .count();
    bad * 20 > sample.len()
}

fn make_ephemeral_session(stage_dir: PathBuf) -> Session {
    let mut sess = Session::load("__pare_proxy_ephemeral__");

    for _ in 0..24 {
        sess.advance_turn();
    }
    sess.id = "proxy_block".to_string();
    sess.dir = stage_dir;
    sess.next_handle = 1;
    sess.turn = 1;
    sess.focus.clear();
    sess.path_focus.clear();
    sess.seen_files.clear();
    sess.stats = Default::default();
    sess
}

fn line_has_failure_signal(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.len() > 400 {
        return false;
    }
    let low = t.to_ascii_lowercase();
    if low.contains("0 failed")
        || low.contains("0 failures")
        || low.contains("0 errors")
        || low.contains("... ok")
        || low.starts_with("--- pass:")
    {
        return false;
    }
    t.contains("FAILED")
        || t.contains("--- FAIL:")
        || t.contains("ERROR")
        || t.contains("WARN ")
        || low.contains("error:")
        || low.contains("error[")
        || low.contains("panicked at")
        || low.contains("panic:")
        || low.contains("assertionerror")
        || low.contains("typeerror:")
        || low.contains("referenceerror:")
        || low.contains("traceback (most recent")
        || low.contains("assertion `")
        || low.starts_with("fail:")
        || low.starts_with("failed ")
}

fn push_unique_focus_token(out: &mut Vec<String>, tok: &str, cap: usize) {
    if out.len() >= cap || tok.len() < 4 || tok.len() > 72 {
        return;
    }
    let has_ident_signal = tok.contains('_')
        || tok.contains("::")
        || (tok.bytes().any(|b| b.is_ascii_uppercase())
            && tok.bytes().any(|b| b.is_ascii_lowercase()));
    if !has_ident_signal {
        return;
    }
    if !out.iter().any(|existing| existing.eq_ignore_ascii_case(tok)) {
        out.push(tok.to_string());
    }
}

fn extract_prefix_error_lines(text: &str, out_text: &mut String, out_terms: &mut Vec<String>) {

    let head = if text.len() > 20 * 1024 {
        let mut end = 12 * 1024;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };
    let tail = if text.len() > 20 * 1024 {
        trailing_utf8_slice(text, 8 * 1024)
    } else {
        ""
    };

    let mut matched_lines = 0usize;
    for chunk in [head, tail] {
        for line in chunk.lines() {
            if matched_lines >= 24 || out_text.len() >= 3072 {
                break;
            }
            if !line_has_failure_signal(line) {
                continue;
            }
            matched_lines += 1;
            if !out_text.is_empty() {
                out_text.push('\n');
            }
            out_text.push_str(line.trim());
            for raw_tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':') {
                let clean = raw_tok.trim_matches(':');
                if let Some(last_seg) = clean.rsplit("::").next() {
                    push_unique_focus_token(out_terms, last_seg, 12);
                }
                push_unique_focus_token(out_terms, clean, 12);
            }
        }
    }
}

fn parse_leading_line_no(line: &str) -> Option<usize> {
    let ts = line.trim_start_matches(' ');
    let d = ts.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=7).contains(&d) {
        let rest = &ts[d..];
        if rest.starts_with('→') || rest.starts_with(": ") || rest.starts_with('\t') {
            return ts[..d].parse::<usize>().ok().filter(|&n| n >= 1);
        }
    }
    None
}

fn estimate_line_span(core: &str, start_hint: Option<usize>) -> (usize, usize, usize) {
    let lines: Vec<&str> = core.lines().collect();
    let n = lines.len();
    let first = start_hint
        .or_else(|| lines.iter().take(12).find_map(|l| parse_leading_line_no(l)))
        .unwrap_or(1);
    let last = lines
        .iter()
        .rev()
        .take(12)
        .find_map(|l| parse_leading_line_no(l))
        .unwrap_or_else(|| first.saturating_add(n.saturating_sub(1)));
    (first, last, n)
}

fn timing_invariant_cmd_hash(lines: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, b: u8| {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    };
    for &line in lines {
        let b = line.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {

            if b[i..].starts_with(b"pare recall h") || b[i..].starts_with(b"pare recall p") {
                for &c in b"pare recall #" {
                    mix(&mut h, c);
                }
                i += 13;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
                continue;
            }

            if i + 19 <= n
                && b[i].is_ascii_digit()
                && b[i + 1].is_ascii_digit()
                && b[i + 2].is_ascii_digit()
                && b[i + 3].is_ascii_digit()
                && b[i + 4] == b'-'
                && b[i + 5].is_ascii_digit()
                && b[i + 6].is_ascii_digit()
                && b[i + 7] == b'-'
                && b[i + 8].is_ascii_digit()
                && b[i + 9].is_ascii_digit()
                && (b[i + 10] == b'T' || b[i + 10] == b' ')
                && b[i + 11].is_ascii_digit()
                && b[i + 12].is_ascii_digit()
                && b[i + 13] == b':'
                && b[i + 14].is_ascii_digit()
                && b[i + 15].is_ascii_digit()
                && b[i + 16] == b':'
                && b[i + 17].is_ascii_digit()
                && b[i + 18].is_ascii_digit()
            {
                let mut j = i + 19;
                if j < n && (b[j] == b'.' || b[j] == b',') {
                    j += 1;
                    while j < n && b[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                if j < n && b[j] == b'Z' {
                    j += 1;
                } else if j + 3 <= n && (b[j] == b'+' || b[j] == b'-') && b[j + 1].is_ascii_digit() {
                    j += 1;
                    while j < n && (b[j].is_ascii_digit() || b[j] == b':') {
                        j += 1;
                    }
                }
                for &c in b"#TS" {
                    mix(&mut h, c);
                }
                i = j;
                continue;
            }

            if i + 8 <= n
                && b[i].is_ascii_digit()
                && b[i + 1].is_ascii_digit()
                && b[i + 2] == b':'
                && b[i + 3].is_ascii_digit()
                && b[i + 4].is_ascii_digit()
                && b[i + 5] == b':'
                && b[i + 6].is_ascii_digit()
                && b[i + 7].is_ascii_digit()
                && (i == 0 || !b[i - 1].is_ascii_digit())
            {
                let mut j = i + 8;
                if j < n && (b[j] == b'.' || b[j] == b',') {
                    j += 1;
                    while j < n && b[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                for &c in b"#TM" {
                    mix(&mut h, c);
                }
                i = j;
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

            if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
                let mut j = i;
                let mut saw_dot = false;
                while j < n && (b[j].is_ascii_digit() || (b[j] == b'.' && !saw_dot)) {
                    if b[j] == b'.' {
                        saw_dot = true;
                    }
                    j += 1;
                }
                let unit_len = if j < n
                    && b[j] == b's'
                    && saw_dot
                    && (j + 1 == n || !b[j + 1].is_ascii_alphanumeric())
                {
                    1
                } else if j + 1 < n
                    && matches!(
                        (b[j], b[j + 1]),
                        (b'm', b's') | (b'u', b's') | (b'n', b's')
                    )
                    && (j + 2 == n || !b[j + 2].is_ascii_alphanumeric())
                {
                    2
                } else if j + 2 < n
                    && b[j] == 0xc2
                    && b[j + 1] == 0xb5
                    && b[j + 2] == b's'
                    && (j + 3 == n || !b[j + 3].is_ascii_alphanumeric())
                {
                    3
                } else {
                    0
                };
                if unit_len > 0 {
                    mix(&mut h, b'#');
                    mix(&mut h, b's');
                    i = j + unit_len;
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

fn normalize_ws_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(256));
    for tok in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
        if out.len() >= 256 {
            break;
        }
    }
    out
}

fn logical_source_key(meta: Option<&ToolCallMeta>, kind: DispatchKind) -> Option<String> {
    let (eff_path, _, _) = effective_file_read_info(meta);
    if let Some(fp) = eff_path {
        return Some(format!("file:{}", normalize_file_key(&fp)));
    }
    let m = meta?;
    if let Some(ref u) = m.url {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return Some(format!("url:{}", trimmed));
        }
    }
    if let Some(ref sq) = m.sql {
        let norm = normalize_ws_key(sq);
        if !norm.is_empty() {
            return Some(format!("sql:{}", norm));
        }
    }
    if let Some(ref cmd) = m.command {
        let norm = normalize_ws_key(cmd);
        if !norm.is_empty() {
            return Some(format!("cmd:{}", norm));
        }
    }
    if kind == DispatchKind::BrowserDom {
        return Some(format!("dom:{}", m.tool_name.to_ascii_lowercase()));
    }
    if let Some(ref pat) = m.pattern {
        let t = pat.trim();
        if !t.is_empty() {
            return Some(format!("search:{}:{}", m.tool_name.to_ascii_lowercase(), t));
        }
    }
    let low = m.tool_name.to_ascii_lowercase();
    if low.starts_with("mcp__") {
        return Some(format!("mcp:{}", low));
    }
    None
}

fn has_failure_summary(text: &str) -> bool {
    for line in text.lines().rev().take(40) {
        if line_has_failure_signal(line) {
            return true;
        }
    }
    for line in text.lines().take(20) {
        if line_has_failure_signal(line) {
            return true;
        }
    }
    false
}

fn extract_top_failure_lines(text: &str, max_lines: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= max_lines {
            break;
        }
        if line_has_failure_signal(line) {
            out.push(truncate_line_utf8(line, 160).to_string());
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SizeTier {
    Tier0Passthrough,
    Tier1Balanced,
    Tier2Aggressive,
}

impl SizeTier {
    fn tag(&self) -> &'static str {
        match self {
            SizeTier::Tier0Passthrough => "t0",
            SizeTier::Tier1Balanced => "t1",
            SizeTier::Tier2Aggressive => "t2",
        }
    }
}

fn tier0_line_template_hash(trimmed: &str) -> Option<u64> {
    if trimmed.len() < 16 {
        return None;
    }
    if trimmed.starts_with('"') && trimmed.contains("\":") {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut h: u64 = 0xcbf29ce484222325;
    let mut alpha_cnt = 0usize;
    let mut i = 0usize;
    let n = bytes.len();
    let mut prev_space = false;

    while i < n {
        let b = bytes[i];
        if b == b' ' || b == b'\t' {
            if !prev_space {
                h ^= b' ' as u64;
                h = h.wrapping_mul(0x100000001b3);
                prev_space = true;
            }
            i += 1;
            continue;
        }
        prev_space = false;

        if b == b'0'
            && i + 2 < n
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes[i + 2].is_ascii_hexdigit()
        {
            i += 2;
            while i < n && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            h ^= b'#' as u64;
            h = h.wrapping_mul(0x100000001b3);
            continue;
        }

        if b.is_ascii_alphanumeric() {
            let start = i;
            let mut all_hex = true;
            let mut has_digit = false;
            while i < n && bytes[i].is_ascii_alphanumeric() {
                let c = bytes[i];
                if c.is_ascii_digit() {
                    has_digit = true;
                }
                if !c.is_ascii_hexdigit() {
                    all_hex = false;
                }
                i += 1;
            }
            let tok = &bytes[start..i];
            if tok.len() >= 4 && all_hex && has_digit {
                h ^= b'#' as u64;
                h = h.wrapping_mul(0x100000001b3);
            } else {
                let mut in_digits = false;
                for &c in tok {
                    if c.is_ascii_digit() {
                        if !in_digits {
                            h ^= b'#' as u64;
                            h = h.wrapping_mul(0x100000001b3);
                            in_digits = true;
                        }
                    } else {
                        in_digits = false;
                        if c.is_ascii_alphabetic() {
                            alpha_cnt += 1;
                        }
                        h ^= c as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
            }
            continue;
        }

        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += 1;
    }

    if alpha_cnt < 4 {
        return None;
    }
    Some(h)
}

fn is_tier0_sql_table_row(trimmed: &str) -> bool {
    if trimmed.len() < 12 || trimmed.contains("||") {
        return false;
    }
    if trimmed.matches(" | ").count() >= 3 {
        return true;
    }
    trimmed.starts_with('|')
        && trimmed.ends_with('|')
        && trimmed.bytes().filter(|&b| b == b'|').count() >= 4
}

fn is_tier0_test_boilerplate_line(trimmed: &str) -> bool {
    trimmed.starts_with("Compiling ")
        || trimmed.starts_with("Checking ")
        || trimmed.starts_with("Downloading ")
        || trimmed.starts_with("Downloaded ")
        || trimmed.starts_with("Fresh ")
        || trimmed.starts_with("Finished ")
        || trimmed.starts_with("Running unittests ")
        || trimmed.starts_with("Running tests/")
        || trimmed.starts_with("Running `")
        || trimmed.starts_with("Doc-tests ")
        || (trimmed.starts_with("test ")
            && (trimmed.ends_with(" ... ok") || trimmed.ends_with(" ... ignored")))
        || (trimmed.starts_with("running ") && trimmed.ends_with(" tests"))
        || trimmed.starts_with("test result: ok.")
        || trimmed.starts_with("--- PASS:")
        || trimmed.starts_with("PASS ")
        || (trimmed.contains("::") && trimmed.ends_with(" PASSED"))
}

fn has_dense_tier0_noise(core: &str) -> bool {
    if core.len() < 1536 {
        return false;
    }
    let mut tpl_counts: [(u64, u8); 64] = [(0, 0); 64];
    let mut tpl_len = 0usize;
    let mut sql_rows = 0usize;
    let mut test_noise = 0usize;

    for line in core.lines().take(66) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if is_tier0_sql_table_row(t) {
            sql_rows += 1;
            if sql_rows >= 8 {
                return true;
            }
        }
        if is_tier0_test_boilerplate_line(t) {
            test_noise += 1;
            if test_noise >= 6 {
                return true;
            }
        }
        if let Some(h) = tier0_line_template_hash(t) {
            let mut found = false;
            for slot in &mut tpl_counts[..tpl_len] {
                if slot.0 == h {
                    slot.1 = slot.1.saturating_add(1);
                    if slot.1 >= 8 {
                        return true;
                    }
                    found = true;
                    break;
                }
            }
            if !found && tpl_len < tpl_counts.len() {
                tpl_counts[tpl_len] = (h, 1);
                tpl_len += 1;
            }
        }
    }
    false
}

fn classify_size_tier(kind: DispatchKind, core: &str, orig_body_len: usize) -> SizeTier {
    let is_file_like = kind == DispatchKind::FileRead
        || (kind == DispatchKind::Auto && looks_like_numbered_source(core));
    let bypass_tier0 = matches!(
        kind,
        DispatchKind::Command | DispatchKind::StructuredPayload | DispatchKind::Auto
    ) && has_dense_tier0_noise(core);
    if !is_file_like && !bypass_tier0 && core.len() <= 4096 && core.lines().take(66).count() <= 65 {
        return SizeTier::Tier0Passthrough;
    }
    if core.len() >= 16 * 1024 || orig_body_len >= 280 * 1024 {
        return SizeTier::Tier2Aggressive;
    }
    SizeTier::Tier1Balanced
}

fn aged_compaction_breaks_even(t_prefix: u64, delta_aged: u64, r_est: u64) -> bool {
    if delta_aged == 0 || t_prefix == 0 {
        return false;
    }
    if delta_aged >= t_prefix {
        return true;
    }
    let remaining = t_prefix.saturating_sub(delta_aged);
    (10u128)
        .saturating_mul(r_est as u128)
        .saturating_mul(delta_aged as u128)
        > (125u128).saturating_mul(remaining as u128)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveCompressionOutcome {
    Standard,
    ExactDedup,
    NearDelta,
}

fn alloc_or_reuse_proxy_blob(
    core: &str,
    prior_handle: Option<&str>,
    blob_store: &Mutex<ProxyBlobStore>,
    persist_blobs: bool,
) -> Option<String> {
    if !persist_blobs {
        return Some("p0".to_string());
    }
    let mut store = blob_store.lock().ok()?;
    if let Some(h) = prior_handle {
        if store.find_handle_byte_len(h) == Some(core.len()) {
            return Some(h.to_string());
        }
    }
    store.store_raw_blob(core).ok()
}

fn try_cross_turn_exact_dedup(
    core: &str,
    cand: &CandidateBlock,
    kind: DispatchKind,
    exit_code: Option<i32>,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    prior_tombstoned: &[bool],
    prior_p_handles: &[Option<String>],
    blob_store: &Mutex<ProxyBlobStore>,
    persist_blobs: bool,
) -> Option<String> {
    if !cand.is_live || is_exhaustive_code_query(&cand.user_query) {
        return None;
    }
    let cur_lines: Vec<&str> = core.lines().collect();
    let cur_n = cur_lines.len();
    if cur_n <= 25 && core.len() <= 1536 {
        return None;
    }

    let cur_hash = content_hash_128(core.as_bytes());
    let cur_src_key = logical_source_key(cand.meta.as_ref(), kind);
    let mut cur_ti_hash: Option<u64> = None;

    let mut distinct_turns = 0usize;
    let mut last_msg_idx: Option<usize> = None;
    let mut matched: Option<(usize, usize)> = None;

    for i in (0..prior_cands.len()).rev() {
        let p = &prior_cands[i];
        if p.msg_idx >= cand.msg_idx || p.is_live {
            continue;
        }
        if last_msg_idx != Some(p.msg_idx) {
            distinct_turns += 1;
            last_msg_idx = Some(p.msg_idx);
            if distinct_turns > 12 {
                break;
            }
        }
        if prior_tombstoned.get(i).copied().unwrap_or(false) {
            continue;
        }
        let was_folded = prior_was_folded.get(i).copied().unwrap_or(false);
        if was_folded && p.user_query != cand.user_query {

            continue;
        }
        let p_eff = extract_effective_core(&p.raw_text);
        if p_eff.standalone || p_eff.core.is_empty() {
            continue;
        }
        let p_core = p_eff.core.as_ref();

        if p_core.len() == core.len()
            && content_hash_128(p_core.as_bytes()) == cur_hash
            && p_core == core
        {
            matched = Some((i, distinct_turns));
            break;
        }

        if let Some(ref ckey) = cur_src_key {
            let p_kind = classify_tool_dispatch(p.meta.as_ref(), p_core);
            let p_src_key = logical_source_key(p.meta.as_ref(), p_kind);
            if p_src_key.as_deref() == Some(ckey.as_str()) {
                let p_lines: Vec<&str> = p_core.lines().collect();
                if p_lines.len() == cur_n {
                    let cur_ti = *cur_ti_hash.get_or_insert_with(|| timing_invariant_cmd_hash(&cur_lines));
                    if timing_invariant_cmd_hash(&p_lines) == cur_ti {
                        matched = Some((i, distinct_turns));
                        break;
                    }
                }
            }
        }
    }

    let (prior_idx, turn_age) = matched?;
    let prior_handle = prior_p_handles.get(prior_idx).and_then(|h| h.as_deref());
    let handle = alloc_or_reuse_proxy_blob(core, prior_handle, blob_store, persist_blobs)?;

    let stub_line = format!(
        "[unchanged from earlier turn ({} lines) | pare recall {}]",
        cur_n, handle
    );

    let is_failing_cmd = matches!(kind, DispatchKind::Command | DispatchKind::Auto)
        && (exit_code.map_or(false, |c| c != 0) || has_failure_summary(core));
    let stub = if is_failing_cmd && turn_age >= 4 {
        let errs = extract_top_failure_lines(core, 5);
        if errs.is_empty() {
            stub_line
        } else {
            format!("{}\n{}", errs.join("\n"), stub_line)
        }
    } else {
        stub_line
    };

    let saved = core.len().saturating_sub(stub.len());
    if saved >= MIN_SAVED_BYTES && saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT)
    {
        Some(stub)
    } else {
        None
    }
}

fn compute_cross_turn_near_delta_draft(
    core: &str,
    cand: &CandidateBlock,
    kind: DispatchKind,
    eff_start_line: Option<usize>,
    eff_limit: Option<usize>,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    prior_tombstoned: &[bool],
) -> Option<String> {
    if !cand.is_live || is_exhaustive_code_query(&cand.user_query) {
        return None;
    }
    if core.len() < 1536 {
        return None;
    }

    if kind == DispatchKind::FileRead
        && eff_limit.map_or(false, |l| l <= 260)
        && eff_start_line.map_or(false, |s| s > 1)
    {
        return None;
    }
    let cur_src_key = logical_source_key(cand.meta.as_ref(), kind)?;
    let cur_lines: Vec<&str> = core.lines().collect();
    let cur_n = cur_lines.len();
    if cur_n < 26 {
        return None;
    }

    let mut distinct_turns = 0usize;
    let mut last_msg_idx: Option<usize> = None;
    let mut matched_prior: Option<(usize, usize)> = None;

    for i in (0..prior_cands.len()).rev() {
        let p = &prior_cands[i];
        if p.msg_idx >= cand.msg_idx || p.is_live {
            continue;
        }
        if last_msg_idx != Some(p.msg_idx) {
            distinct_turns += 1;
            last_msg_idx = Some(p.msg_idx);
            if distinct_turns > 12 {
                break;
            }
        }
        if prior_tombstoned.get(i).copied().unwrap_or(false) {
            continue;
        }
        let was_folded = prior_was_folded.get(i).copied().unwrap_or(false);
        if was_folded && (p.user_query != cand.user_query || distinct_turns > 6) {
            continue;
        }
        let p_eff = extract_effective_core(&p.raw_text);
        if p_eff.standalone || p_eff.core.is_empty() {
            continue;
        }
        let p_core = p_eff.core.as_ref();
        let p_kind = classify_tool_dispatch(p.meta.as_ref(), p_core);
        if logical_source_key(p.meta.as_ref(), p_kind).as_deref() == Some(cur_src_key.as_str()) {
            if p_core != core {
                matched_prior = Some((i, distinct_turns));
                break;
            }
        }
    }

    let (prior_idx, turn_age) = matched_prior?;
    let p_eff = extract_effective_core(&prior_cands[prior_idx].raw_text);
    let p_lines: Vec<&str> = p_eff.core.lines().collect();
    if p_lines.is_empty() {
        return None;
    }

    if kind == DispatchKind::FileRead && cur_n.saturating_add(5) < p_lines.len() && cur_n <= 250 {
        return None;
    }

    let spans = compute_delta_spans(&p_lines, &cur_lines, 2)?;
    let unchanged_lines: usize = spans
        .iter()
        .filter_map(|sp| match sp {
            DeltaSpan::Unchanged(s, e) => Some(e.saturating_sub(*s)),
            DeltaSpan::Keep(_, _) => None,
        })
        .sum();
    if unchanged_lines.saturating_mul(100) < cur_n.saturating_mul(55) {
        return None;
    }

    let base_lno = eff_start_line
        .or_else(|| cur_lines.iter().take(8).find_map(|l| parse_leading_line_no(l)))
        .unwrap_or(1);

    let mut out = String::with_capacity(core.len() / 3 + 128);
    let mut first = true;
    for sp in spans {
        match sp {
            DeltaSpan::Keep(s, e) => {
                for &line in &cur_lines[s..e] {
                    if !first {
                        out.push('\n');
                    }
                    first = false;
                    out.push_str(line);
                }
            }
            DeltaSpan::Unchanged(s, e) => {
                let count = e.saturating_sub(s);
                let l_start = parse_leading_line_no(cur_lines[s]).unwrap_or(base_lno + s);
                let l_end = parse_leading_line_no(cur_lines[e - 1]).unwrap_or(base_lno + e - 1);
                if !first {
                    out.push('\n');
                }
                first = false;
                out.push_str(&format!(
                    "[... {} lines folded (unchanged L{}-{}, -{}t) | pare recall __PARE_DELTA_HANDLE__:{}-{}]",
                    count, l_start, l_end, turn_age, l_start, l_end
                ));
            }
        }
    }

    let saved = core.len().saturating_sub(out.len());
    if saved >= MIN_SAVED_BYTES && saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT)
    {
        Some(out)
    } else {
        None
    }
}

fn tighten_tier2_unfocused_dump(
    filtered: &str,
    query_ref: Option<&CompiledQuery>,
    focus_terms: &[String],
    sess: &mut Session,
) -> Option<String> {
    if filtered.len() <= 6144 {
        return None;
    }
    let lines: Vec<&str> = filtered.lines().collect();
    let n = lines.len();
    if n <= 80 {
        return None;
    }

    let qscores = query_ref.map(|q| QueryScores::compute(&lines, q));
    let focus_low: Vec<String> = focus_terms
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| t.len() >= 4)
        .collect();

    let mut keep = vec![false; n];
    for k in keep.iter_mut().take(12.min(n)) {
        *k = true;
    }
    for k in keep.iter_mut().skip(n.saturating_sub(10)) {
        *k = true;
    }

    for (i, &line) in lines.iter().enumerate() {
        let mut important = line.contains("| pare recall ") || line_has_failure_signal(line);
        if !important {
            if let Some(ref qs) = qscores {
                if qs.has_rich_query
                    && (qs.bm25[i] > 0.0
                        || qs.sub_bm25[i] > 0.0
                        || qs.exact_case_hit[i] > 0.0
                        || qs.sole_witness[i] > 0.0)
                {
                    important = true;
                }
            }
        }
        if !important && !focus_low.is_empty() {
            let low = line.to_ascii_lowercase();
            if focus_low.iter().any(|tok| low.contains(tok.as_str())) {
                important = true;
            }
        }
        if important {
            let lo = i.saturating_sub(1);
            let hi = (i + 2).min(n);
            for k in &mut keep[lo..hi] {
                *k = true;
            }
        }
    }

    let mut out = String::with_capacity(filtered.len() / 2);
    let mut first = true;
    let mut folded_any = false;
    let mut i = 0usize;
    while i < n {
        if keep[i] {
            if !first {
                out.push('\n');
            }
            first = false;
            out.push_str(lines[i]);
            i += 1;
        } else {
            let start = i;
            while i < n && !keep[i] {
                i += 1;
            }
            let run_len = i - start;
            if run_len < 8 {
                for &l in &lines[start..i] {
                    if !first {
                        out.push('\n');
                    }
                    first = false;
                    out.push_str(l);
                }
            } else {
                folded_any = true;
                let h = sess.store_folded_lines(&lines, None, start, i);
                if !first {
                    out.push('\n');
                }
                first = false;
                out.push_str(&format_marker(&h, run_len, "unfocused dump compacted"));
            }
        }
    }

    if folded_any && out.len() + MIN_SAVED_BYTES < filtered.len() {
        Some(out)
    } else {
        None
    }
}

fn seed_session_from_prefix(
    sess: &mut Session,
    cand: &CandidateBlock,
    kind: DispatchKind,
    eff_path: Option<&str>,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    prior_tombstoned: &[bool],
) -> Vec<String> {
    let mut prefix_err_text = String::new();
    let mut prefix_terms: Vec<String> = Vec::new();
    let mut prior_turn_count = 0u64;
    let mut last_seen_msg_idx: Option<usize> = None;

    let mut target_keys: HashSet<String> = HashSet::new();
    if kind == DispatchKind::FileRead {
        if let Some(fp) = eff_path {
            target_keys.insert(normalize_file_key(fp));
        }
    } else if kind == DispatchKind::Command {
        let cur_eff = extract_effective_core(&cand.raw_text);
        for (sec_path, _, _) in
            crate::cmd_filter::extract_multi_file_sections_meta(cur_eff.core.as_ref())
                .into_iter()
                .take(32)
        {
            target_keys.insert(normalize_file_key(&sec_path));
        }
    }

    let mut matched_prev_reads: HashMap<String, (usize, u64, bool, Option<(usize, usize)>)> =
        HashMap::new();

    for (i, p) in prior_cands.iter().enumerate() {
        if p.msg_idx >= cand.msg_idx || p.is_live {
            continue;
        }
        if last_seen_msg_idx != Some(p.msg_idx) {
            prior_turn_count = prior_turn_count.saturating_add(1);
            last_seen_msg_idx = Some(p.msg_idx);
        }
        if let Some(ref pm) = p.meta {
            if let Some(ref pat) = pm.pattern {
                if !pat.is_empty() {
                    sess.boost_focus_from_text(pat, 1.1);
                }
            }
        }

        if !target_keys.is_empty() && !prior_tombstoned.get(i).copied().unwrap_or(false) {
            let was_folded = prior_was_folded.get(i).copied().unwrap_or(false);
            let (p_path, _, _) = effective_file_read_info(p.meta.as_ref());
            if let Some(ref pp) = p_path {
                let pkey = normalize_file_key(pp);
                if target_keys.contains(&pkey) {
                    matched_prev_reads
                        .insert(pkey, (i, prior_turn_count.max(1), was_folded, None));
                }
            } else if p.meta.as_ref().map_or(true, |m| {
                is_shell_tool_name(&m.tool_name.to_ascii_lowercase())
            }) {
                let p_eff = extract_effective_core(&p.raw_text);
                for (sec_path, bstart, bend) in
                    crate::cmd_filter::extract_multi_file_sections_meta(p_eff.core.as_ref())
                {
                    let pkey = normalize_file_key(&sec_path);
                    if target_keys.contains(&pkey) {
                        matched_prev_reads.insert(
                            pkey,
                            (i, prior_turn_count.max(1), was_folded, Some((bstart, bend))),
                        );
                    }
                }
            }
        }
    }

    for p in prior_cands.iter().rev() {
        if p.msg_idx >= cand.msg_idx || p.is_live {
            continue;
        }
        let p_eff = extract_effective_core(&p.raw_text);
        extract_prefix_error_lines(p_eff.core.as_ref(), &mut prefix_err_text, &mut prefix_terms);
    }

    let has_recent_context = !prefix_err_text.is_empty()
        || cand
            .meta
            .as_ref()
            .map_or(false, |m| !m.assistant_intent.trim().is_empty());
    let stale_t1_decay = cand.turns_since_user >= 4 && has_recent_context;

    if !prefix_err_text.is_empty() {
        sess.boost_focus_from_text(&prefix_err_text, if stale_t1_decay { 2.6 } else { 2.2 });
    }
    if !cand.user_query.is_empty() {
        sess.boost_focus_from_text(&cand.user_query, if stale_t1_decay { 0.5 } else { 2.4 });
    }
    if let Some(ref m) = cand.meta {
        if !m.assistant_intent.is_empty() {
            sess.boost_focus_from_text(&m.assistant_intent, if stale_t1_decay { 2.8 } else { 1.8 });
        }
        if let Some(ref pat) = m.pattern {
            sess.boost_focus_from_text(pat, 2.2);
        }
        if let Some(ref u) = m.url {
            sess.boost_focus_from_text(u, 1.8);
        }
        if let Some(ref sq) = m.sql {
            sess.boost_focus_from_text(sq, 2.0);
        }
    }
    if let Some(fp) = eff_path {
        sess.boost_focus_from_text(fp, 2.0);
    }

    let mut matched_sorted: Vec<(String, (usize, u64, bool, Option<(usize, usize)>))> =
        matched_prev_reads.into_iter().collect();
    matched_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    for (tkey, (prev_idx, prev_turn, prev_was_folded, sec_span)) in matched_sorted {
        let prev = &prior_cands[prev_idx];
        let prev_eff = extract_effective_core(&prev.raw_text);
        let prev_core = prev_eff.core.as_ref();
        let (sec_owned, prev_slice, prev_start_hint) = if let Some((bstart, bend)) = sec_span {
            let plines: Vec<&str> = prev_core.lines().collect();
            let mut te = bend.min(plines.len());
            while te > bstart && plines[te - 1].trim().is_empty() {
                te -= 1;
            }
            if bstart >= te {
                continue;
            }
            let joined = plines[bstart..te].join("\n");
            (Some(joined), None, Some(1))
        } else {
            let (_, sh, _) = effective_file_read_info(prev.meta.as_ref());
            (None, Some(prev_core), sh)
        };
        let body_str = sec_owned
            .as_deref()
            .or(prev_slice)
            .unwrap_or("");
        let (first_lno, last_lno, line_count) = estimate_line_span(body_str, prev_start_hint);
        if line_count >= 15 {
            sess.turn = prev_turn;
            let _ = sess.record_seen_file(
                &tkey,
                body_str,
                first_lno,
                last_lno,
                line_count,
                prev_was_folded,
            );

            if prev_was_folded && prev.user_query != cand.user_query {
                if let Some(sf) = sess.seen_files.get_mut(&tkey) {
                    sf.focus_hash = fnv1a64(prev.user_query.as_bytes()) ^ 0x9e37_79b9_7f4a_7c15;
                }
            }
        }
    }

    sess.turn = prior_turn_count.saturating_add(1).max(1);
    prefix_terms
}

fn compute_prefix_state_hash(
    cand: &CandidateBlock,
    kind: DispatchKind,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    prior_tombstoned: &[bool],
) -> u64 {
    let mut acc: u64 = 0xcbf29ce484222325;
    let cur_src_key = logical_source_key(cand.meta.as_ref(), kind);
    let mut cur_file_keys: HashSet<String> = HashSet::new();
    if kind == DispatchKind::FileRead {
        let (ep, _, _) = effective_file_read_info(cand.meta.as_ref());
        if let Some(fp) = ep {
            cur_file_keys.insert(normalize_file_key(&fp));
        }
    } else if kind == DispatchKind::Command {
        let cur_eff = extract_effective_core(&cand.raw_text);
        for (sec_path, _, _) in
            crate::cmd_filter::extract_multi_file_sections_meta(cur_eff.core.as_ref())
                .into_iter()
                .take(32)
        {
            cur_file_keys.insert(normalize_file_key(&sec_path));
        }
    }
    let mut prior_turn_count = 0u64;
    let mut last_msg: Option<usize> = None;
    for (i, p) in prior_cands.iter().enumerate() {
        if p.msg_idx >= cand.msg_idx || p.is_live {
            continue;
        }
        if last_msg != Some(p.msg_idx) {
            prior_turn_count = prior_turn_count.saturating_add(1);
            last_msg = Some(p.msg_idx);
        }
        let folded_bit = prior_was_folded.get(i).copied().unwrap_or(false) as u64;
        let tomb_bit = prior_tombstoned.get(i).copied().unwrap_or(false) as u64;
        let p_core_hash = fnv1a64(p.raw_text.as_bytes());
        let p_eff = extract_effective_core(&p.raw_text);
        let same_src = if let Some(ref ckey) = cur_src_key {
            let p_kind = classify_tool_dispatch(p.meta.as_ref(), p_eff.core.as_ref());
            logical_source_key(p.meta.as_ref(), p_kind).as_deref() == Some(ckey.as_str())
        } else {
            false
        };
        let shares_file = if !cur_file_keys.is_empty() {
            let (p_path, _, _) = effective_file_read_info(p.meta.as_ref());
            if let Some(ref pp) = p_path {
                cur_file_keys.contains(&normalize_file_key(pp))
            } else {
                crate::cmd_filter::extract_multi_file_sections_meta(p_eff.core.as_ref())
                    .into_iter()
                    .any(|(sp, _, _)| cur_file_keys.contains(&normalize_file_key(&sp)))
            }
        } else {
            false
        };
        if same_src || shares_file || p.raw_text.len() == cand.raw_text.len() {
            acc ^= p_core_hash ^ (folded_bit << 1) ^ (tomb_bit << 2);
            acc = acc.wrapping_mul(0x100000001b3);
            acc ^= prior_turn_count;
        }
    }
    acc ^ prior_turn_count.wrapping_mul(0x517cc1b727220a95)
}

#[allow(dead_code)]
fn compress_live_core(
    core: &str,
    cand: &CandidateBlock,
    kind: DispatchKind,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    model: &SalienceModel,
    blob_store: &Mutex<ProxyBlobStore>,
    tmp_dir: &Path,
    persist_blobs: bool,
) -> Option<String> {
    compress_live_core_ex(
        core,
        cand,
        kind,
        None,
        core.len(),
        prior_cands,
        prior_was_folded,
        &[],
        &[],
        model,
        blob_store,
        tmp_dir,
        persist_blobs,
    )
    .map(|(s, _)| s)
}

#[allow(clippy::too_many_arguments)]
fn compress_live_core_ex(
    core: &str,
    cand: &CandidateBlock,
    kind: DispatchKind,
    exit_code: Option<i32>,
    orig_body_len: usize,
    prior_cands: &[CandidateBlock],
    prior_was_folded: &[bool],
    prior_tombstoned: &[bool],
    prior_p_handles: &[Option<String>],
    model: &SalienceModel,
    blob_store: &Mutex<ProxyBlobStore>,
    tmp_dir: &Path,
    persist_blobs: bool,
) -> Option<(String, LiveCompressionOutcome)> {
    if core.len() < MIN_COMPRESS_INPUT_BYTES {
        return None;
    }
    if core.contains("| pare recall ") || looks_like_binary_payload(core) {
        return None;
    }
    if kind == DispatchKind::FileRead && is_exhaustive_code_query(&cand.user_query) {
        return None;
    }

    if let Some(dedup_stub) = try_cross_turn_exact_dedup(
        core,
        cand,
        kind,
        exit_code,
        prior_cands,
        prior_was_folded,
        prior_tombstoned,
        prior_p_handles,
        blob_store,
        persist_blobs,
    ) {
        return Some((dedup_stub, LiveCompressionOutcome::ExactDedup));
    }

    let (eff_path, eff_start_line, eff_limit) = effective_file_read_info(cand.meta.as_ref());

    let delta_draft = compute_cross_turn_near_delta_draft(
        core,
        cand,
        kind,
        eff_start_line,
        eff_limit,
        prior_cands,
        prior_was_folded,
        prior_tombstoned,
    );

    let tier = classify_size_tier(kind, core, orig_body_len);
    if tier == SizeTier::Tier0Passthrough {
        if let Some(draft) = delta_draft {
            let handle = alloc_or_reuse_proxy_blob(core, None, blob_store, persist_blobs)?;
            let final_delta = draft.replace("__PARE_DELTA_HANDLE__", &handle);
            let delta_saved = core.len().saturating_sub(final_delta.len());
            if delta_saved >= MIN_SAVED_BYTES
                && delta_saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT)
            {
                return Some((final_delta, LiveCompressionOutcome::NearDelta));
            }
        }
        return None;
    }

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = tmp_dir.join(format!("stage-{}-{}", process::id(), seq));
    let mut sess = make_ephemeral_session(stage_dir.clone());

    let mut focus_terms = seed_session_from_prefix(
        &mut sess,
        cand,
        kind,
        eff_path.as_deref(),
        prior_cands,
        prior_was_folded,
        prior_tombstoned,
    );
    if let Some(ref m) = cand.meta {
        if let Some(ref pat) = m.pattern {
            if !pat.is_empty() {
                focus_terms.push(pat.clone());
            }
        }
        if let Some(ref u) = m.url {
            for seg in u.split(['/', '?', '&', '=', '#']) {
                let s = seg.trim();
                if s.len() >= 4
                    && !matches!(s, "http:" | "https:" | "www" | "com" | "org" | "html")
                {
                    focus_terms.push(s.to_string());
                }
            }
        }
        if let Some(ref sq) = m.sql {
            if !sq.is_empty() {
                focus_terms.push(sq.clone());
            }
        }
        if m.tool_name.to_ascii_lowercase().starts_with("mcp__") {
            for part in m.tool_name.split("__").skip(1) {
                if part.len() >= 3 {
                    focus_terms.push(part.to_string());
                }
            }
        }
    }

    let search_cmd_hint = cand.meta.as_ref().and_then(|m| {
        m.pattern
            .as_deref()
            .map(|p| format!("rg '{}'", p))
            .or_else(|| m.command.clone())
    });
    let query_cmd_hint = match kind {
        DispatchKind::Search => search_cmd_hint.as_deref(),
        DispatchKind::Command | DispatchKind::Auto => {
            cand.meta.as_ref().and_then(|m| m.command.as_deref())
        }
        DispatchKind::StructuredPayload => cand
            .meta
            .as_ref()
            .and_then(|m| m.sql.as_deref().or(m.url.as_deref()).or(Some(m.tool_name.as_str()))),
        DispatchKind::BrowserDom | DispatchKind::WebDoc => cand
            .meta
            .as_ref()
            .and_then(|m| m.url.as_deref().or(Some(m.tool_name.as_str()))),
        DispatchKind::FileRead => None,
    };
    let query_ctx = if !cand.rich_query.trim().is_empty() {
        Some(cand.rich_query.as_str())
    } else if !cand.user_query.trim().is_empty() {
        Some(cand.user_query.as_str())
    } else {
        None
    };
    let compiled_query = CompiledQuery::build(
        query_ctx,
        &focus_terms,
        eff_path.as_deref(),
        query_cmd_hint,
    );
    let query_ref = if compiled_query.has_rich_query || !compiled_query.raw_context.is_empty() {
        Some(&compiled_query)
    } else {
        None
    };

    let cmd_hint_str = cand.meta.as_ref().and_then(|m| m.command.as_deref());
    let is_multi_file_cmd = matches!(kind, DispatchKind::Command | DispatchKind::Auto)
        && crate::cmd_filter::is_multi_file_bash_output(core, cmd_hint_str);

    let mut filtered = match kind {
        DispatchKind::FileRead => filter_file_read_with_range_and_query(
            core,
            eff_path.as_deref(),
            eff_start_line,
            eff_limit,
            &mut sess,
            model,
            query_ref,
        ),
        DispatchKind::Search => filter_search_output_with_query(
            core,
            search_cmd_hint.as_deref(),
            &mut sess,
            model,
            query_ref,
        ),
        DispatchKind::Command => crate::cmd_filter::filter_command_output_with_query_and_tier(
            core,
            cmd_hint_str,
            exit_code,
            tier == SizeTier::Tier2Aggressive,
            &mut sess,
            model,
            query_ref,
        ),
        DispatchKind::BrowserDom => {
            if looks_like_aria_snapshot(core) {
                filter_file_read_with_range_and_query(
                    core,
                    Some("snapshot.txt"),
                    None,
                    None,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else if looks_like_html_or_xml(core) {
                filter_file_read_with_range_and_query(
                    core,
                    Some("snapshot.html"),
                    None,
                    None,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else if core.trim_start().starts_with('{') || core.trim_start().starts_with('[') {
                filter_file_read_with_range_and_query(
                    core,
                    Some("snapshot.json"),
                    None,
                    None,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else {
                filter_command_output_with_query(
                    core,
                    cand.meta.as_ref().map(|m| m.tool_name.as_str()),
                    exit_code,
                    &mut sess,
                    model,
                    query_ref,
                )
            }
        }
        DispatchKind::WebDoc => {
            let synth_path = if looks_like_html_or_xml(core) {
                "webfetch.html"
            } else {
                "webfetch.md"
            };
            filter_file_read_with_range_and_query(
                core,
                Some(synth_path),
                None,
                None,
                &mut sess,
                model,
                query_ref,
            )
        }
        DispatchKind::StructuredPayload => {
            let ts = core.trim_start();
            if looks_like_sql_or_csv_table(core) {
                let raw_lines: Vec<&str> = core.lines().collect();
                let doc_focus = sess.build_doc_focus(&raw_lines);
                let qscores = query_ref.map(|q| QueryScores::compute(&raw_lines, q));
                let pins = vec![false; raw_lines.len()];
                if let Some(tbl) = crate::log_cluster::try_compress_table(
                    &raw_lines,
                    &raw_lines,
                    &pins,
                    &doc_focus,
                    qscores.as_ref(),
                    &mut sess,
                ) {
                    tbl
                } else {
                    filter_file_read_with_range_and_query(
                        core,
                        Some("payload.csv"),
                        None,
                        None,
                        &mut sess,
                        model,
                        query_ref,
                    )
                }
            } else if ts.starts_with('{') || ts.starts_with('[') {
                let har_out = if core.contains("\"entries\"") && core.contains("\"request\"") {
                    let raw_lines: Vec<&str> = core.lines().collect();
                    let doc_focus = sess.build_doc_focus(&raw_lines);
                    let qscores = query_ref.map(|q| QueryScores::compute(&raw_lines, q));
                    let pins = vec![false; raw_lines.len()];
                    crate::log_cluster::try_compress_har_json(
                        &raw_lines,
                        &pins,
                        &doc_focus,
                        qscores.as_ref(),
                        &mut sess,
                    )
                } else {
                    None
                };
                if let Some(h) = har_out {
                    h
                } else {
                    filter_file_read_with_range_and_query(
                        core,
                        Some("payload.json"),
                        None,
                        None,
                        &mut sess,
                        model,
                        query_ref,
                    )
                }
            } else if looks_like_yaml_payload(core) {
                filter_file_read_with_range_and_query(
                    core,
                    Some("payload.yaml"),
                    None,
                    None,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else if looks_like_html_or_xml(core) {
                filter_file_read_with_range_and_query(
                    core,
                    Some("payload.xml"),
                    None,
                    None,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else {
                filter_command_output_with_query(
                    core,
                    cand.meta.as_ref().map(|m| m.tool_name.as_str()),
                    exit_code,
                    &mut sess,
                    model,
                    query_ref,
                )
            }
        }
        DispatchKind::Auto => {
            if looks_like_numbered_source(core) {
                filter_file_read_with_range_and_query(
                    core,
                    eff_path.as_deref(),
                    eff_start_line,
                    eff_limit,
                    &mut sess,
                    model,
                    query_ref,
                )
            } else {
                filter_command_output_with_query(
                    core,
                    cand.meta.as_ref().and_then(|m| m.command.as_deref()),
                    exit_code,
                    &mut sess,
                    model,
                    query_ref,
                )
            }
        }
    };

    if tier == SizeTier::Tier2Aggressive && kind != DispatchKind::FileRead && !is_multi_file_cmd {
        if let Some(tighter) =
            tighten_tier2_unfocused_dump(&filtered, query_ref, &focus_terms, &mut sess)
        {
            filtered = tighter;
        }
    }

    let live_saved = core.len().saturating_sub(filtered.len());
    let live_ok = live_saved >= MIN_SAVED_BYTES
        && live_saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT);

    if let Some(draft) = delta_draft {
        let delta_beats_live = !live_ok || draft.len() < filtered.len();
        if delta_beats_live {
            let _ = fs::remove_dir_all(&stage_dir);
            let handle = alloc_or_reuse_proxy_blob(core, None, blob_store, persist_blobs)?;
            let final_delta = draft.replace("__PARE_DELTA_HANDLE__", &handle);
            let delta_saved = core.len().saturating_sub(final_delta.len());
            if delta_saved >= MIN_SAVED_BYTES
                && delta_saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT)
            {
                return Some((final_delta, LiveCompressionOutcome::NearDelta));
            }
        }
    }

    if !live_ok {
        let _ = fs::remove_dir_all(&stage_dir);
        return None;
    }

    if !persist_blobs {
        let _ = fs::remove_dir_all(&stage_dir);
        return Some((filtered, LiveCompressionOutcome::Standard));
    }

    let _ = create_dir_private(&stage_dir);
    sess.save();
    let remapped = match blob_store.lock() {
        Ok(mut store) => store.commit_staged_blobs(&stage_dir, &filtered),
        Err(_) => Err("blob store lock poisoned".to_string()),
    };
    let _ = fs::remove_dir_all(&stage_dir);

    match remapped {
        Ok(final_text) => {
            let final_saved = core.len().saturating_sub(final_text.len());
            if final_saved >= MIN_SAVED_BYTES
                && final_saved.saturating_mul(100) >= core.len().saturating_mul(MIN_SAVED_PCT)
            {
                Some((final_text, LiveCompressionOutcome::Standard))
            } else {
                None
            }
        }
        Err(_) => None,
    }
}

const AGED_TOMBSTONE_MIN_LINES: usize = 30;
const AGED_TOMBSTONE_MIN_BYTES: usize = 1536;

fn is_large_for_aged_tombstone(text: &str) -> bool {
    text.len() > AGED_TOMBSTONE_MIN_BYTES || text.lines().count() > AGED_TOMBSTONE_MIN_LINES
}

fn find_single_p_handle(text: &str) -> Option<String> {
    const NEEDLE: &str = "| pare recall ";
    let mut found: Option<String> = None;
    let mut rest = text;
    while let Some(idx) = rest.find(NEEDLE) {
        rest = &rest[idx + NEEDLE.len()..];
        if rest.starts_with('p') {
            let end = rest[1..]
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count()
                + 1;
            if end > 1 {
                let h = rest[..end].to_string();
                if found.is_some() {
                    return None;
                }
                found = Some(h);
                rest = &rest[end..];
            }
        }
    }
    found
}

fn truncate_line_utf8(s: &str, max_bytes: usize) -> &str {
    let trimmed = s.trim();
    if trimmed.len() <= max_bytes {
        return trimmed;
    }
    let mut end = max_bytes;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    &trimmed[..end]
}

fn build_aged_tombstone(core: &str, cand: &CandidateBlock, handle: &str) -> String {
    let total_lines = core.lines().count().max(1);
    let mut first_line: Option<&str> = None;
    let mut signal_line: Option<&str> = None;

    for line in core.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if first_line.is_none() {
            first_line = Some(t);
            continue;
        }
        if signal_line.is_none() {
            let low = t.to_ascii_lowercase();
            if line_has_failure_signal(t)
                || low.contains("test result:")
                || low.contains(" passed")
                || low.contains(" failed")
            {
                signal_line = Some(t);
                break;
            }
        }
    }

    let label = if let Some(ref m) = cand.meta {
        let (eff_path, _, _) = effective_file_read_info(Some(m));
        if let Some(fp) = eff_path {
            format!("aged output compacted: {} {}", m.tool_name, fp)
        } else if let Some(ref cmd) = m.command {
            format!(
                "aged output compacted: {} {}",
                m.tool_name,
                truncate_line_utf8(cmd, 36)
            )
        } else if let Some(ref pat) = m.pattern {
            format!(
                "aged output compacted: {} {}",
                m.tool_name,
                truncate_line_utf8(pat, 36)
            )
        } else {
            format!("aged output compacted: {}", m.tool_name)
        }
    } else {
        "aged output compacted".to_string()
    };
    let detail = sanitize_summary_detail(&label, 64);
    let marker = format_marker(handle, total_lines, &detail);

    let mut out = String::with_capacity(marker.len() + 256);
    if let Some(fl) = first_line {
        out.push_str(truncate_line_utf8(fl, 120));
        out.push('\n');
    }
    if let Some(sl) = signal_line {
        out.push_str(truncate_line_utf8(sl, 140));
        out.push('\n');
    }
    out.push_str(&marker);
    out
}

fn tombstone_aged_core(
    raw_core: &str,
    cand: &CandidateBlock,
    existing_comp_core: Option<&str>,
    blob_store: &Mutex<ProxyBlobStore>,
    persist_blobs: bool,
) -> Option<String> {
    let check_text = existing_comp_core.unwrap_or(raw_core);
    if check_text.contains("aged output compacted") || !is_large_for_aged_tombstone(check_text) {
        return None;
    }
    if looks_like_binary_payload(raw_core) {
        return None;
    }

    let handle = if !persist_blobs {
        "p0".to_string()
    } else {
        let mut store = blob_store.lock().ok()?;
        let reused = existing_comp_core
            .and_then(find_single_p_handle)
            .filter(|h| store.find_handle_byte_len(h) == Some(raw_core.len()));
        match reused {
            Some(h) => h,
            None => store.store_raw_blob(raw_core).ok()?,
        }
    };

    let tomb = build_aged_tombstone(raw_core, cand, &handle);
    if tomb.len() + MIN_SAVED_BYTES <= check_text.len() {
        Some(tomb)
    } else {
        None
    }
}

fn intercept_request_body(
    dialect: ApiDialect,
    orig_body: &[u8],
    cfg: &ProxyConfig,
    memo: &Mutex<PrefixMemo>,
    blob_store: &Mutex<ProxyBlobStore>,
    recent_calls: &Mutex<RecentCallMeta>,
    model: &SalienceModel,
    stats: &ProxyStats,
    tmp_dir: &Path,
) -> RewriteResult {
    let passthrough = || RewriteResult {
        body: orig_body.to_vec(),
        mutated: false,
        raw_bytes: orig_body.len(),
        out_bytes: orig_body.len(),
        would_save_bytes: 0,
        live_keys: Vec::new(),
    };

    if dialect == ApiDialect::Passthrough
        || cfg.mode == ProxyMode::Passthrough
        || orig_body.is_empty()
        || orig_body.len() > cfg.max_body_bytes
    {
        return passthrough();
    }

    let Some(root) = scan_root_object(orig_body) else {
        return passthrough();
    };

    let (aged_ttl_expired, req_num, last_budget_epoch_req) = if let Ok(mut guard) = memo.lock() {
        guard.request_counter = guard.request_counter.saturating_add(1);
        let req_n = guard.request_counter;
        let last_ep = guard.last_budget_epoch_req;
        let now = now_epoch_secs();
        let prev = guard.last_request_epoch;
        guard.last_request_epoch = now;
        let expired = cfg.aged_compaction_ttl_sec > 0
            && prev > 0
            && now.saturating_sub(prev) >= cfg.aged_compaction_ttl_sec;
        (expired, req_n, last_ep)
    } else {
        (false, 0, 0)
    };

    let candidates = match dialect {
        ApiDialect::AnthropicMessages => extract_anthropic_candidates(orig_body, root, aged_ttl_expired),
        ApiDialect::OpenAiResponses => {
            extract_openai_responses_candidates(orig_body, root, recent_calls, aged_ttl_expired)
        }
        ApiDialect::OpenAiChat => extract_openai_chat_candidates(orig_body, root, aged_ttl_expired),
        ApiDialect::Passthrough => return passthrough(),
    };

    let Some(mut candidates) = candidates else {
        return passthrough();
    };
    if candidates.is_empty() {
        return passthrough();
    }

    if cfg.aged_compaction_budget_tokens > 0
        && !aged_ttl_expired
        && candidates.len() >= 2
        && (last_budget_epoch_req == 0 || req_num.saturating_sub(last_budget_epoch_req) >= 15)
    {
        let last_tok = stats.last_prefix_tokens.load(Ordering::Relaxed);
        let t_prefix = if last_tok > 0 {
            last_tok
        } else {
            (orig_body.len() as u64) / 4
        };
        if t_prefix >= cfg.aged_compaction_budget_tokens {
            let total_msgs = match dialect {
                ApiDialect::OpenAiResponses => find_field_span(orig_body, root, "input"),
                _ => find_field_span(orig_body, root, "messages"),
            }
            .and_then(|sp| scan_array_elements(orig_body, sp))
            .map(|v| v.len())
            .unwrap_or(0);
            let aged_cutoff = total_msgs.saturating_sub(2);

            let mut active_files: HashSet<String> = HashSet::new();
            for c in candidates.iter().filter(|c| c.is_live) {
                let (fp, _, _) = effective_file_read_info(c.meta.as_ref());
                if let Some(p) = fp {
                    active_files.insert(normalize_file_key(&p));
                }
            }
            let mut protected = vec![false; candidates.len()];
            let mut latest_by_file: HashMap<String, usize> = HashMap::new();
            let mut latest_cmd_status: HashMap<String, (usize, bool)> = HashMap::new();
            for (ci, c) in candidates.iter().enumerate() {
                let eff = extract_effective_core(&c.raw_text);
                let (fp, _, _) = effective_file_read_info(c.meta.as_ref());
                if let Some(p) = fp {
                    latest_by_file.insert(normalize_file_key(&p), ci);
                }
                if let Some(ref m) = c.meta {
                    if let Some(ref cmd) = m.command {
                        let k = normalize_ws_key(cmd);
                        let failed = eff.exit_code.map_or(false, |ec| ec != 0)
                            || has_failure_summary(eff.core.as_ref());
                        latest_cmd_status.insert(k, (ci, failed));
                    }
                }
            }
            for af in &active_files {
                if let Some(&idx) = latest_by_file.get(af) {
                    protected[idx] = true;
                }
            }
            for &(idx, failed) in latest_cmd_status.values() {
                if failed {
                    protected[idx] = true;
                }
            }

            let mut eligible_idxs: Vec<usize> = Vec::new();
            let mut reclaimable_bytes: usize = 0;
            for (ci, c) in candidates.iter().enumerate() {
                if c.is_live || c.msg_idx >= aged_cutoff || protected[ci] {
                    continue;
                }
                let eff = extract_effective_core(&c.raw_text);
                if eff.standalone || looks_like_binary_payload(eff.core.as_ref()) {
                    continue;
                }
                let ch = content_hash_128(c.raw_text.as_bytes());
                let cur_text_len = memo
                    .lock()
                    .ok()
                    .and_then(|mut m| {
                        c.tool_use_id.as_deref().and_then(|tid| {
                            m.lookup(Some(tid), ch, 0, 0).map(|d| match d {
                                MemoDecision::Compressed(s) => {
                                    if s.contains("aged output compacted") {
                                        0
                                    } else {
                                        extract_effective_core(&s).core.len()
                                    }
                                }
                                MemoDecision::KeepRaw => eff.core.len(),
                            })
                        })
                    })
                    .unwrap_or_else(|| eff.core.len());
                if cur_text_len > AGED_TOMBSTONE_MIN_BYTES {
                    eligible_idxs.push(ci);
                    reclaimable_bytes =
                        reclaimable_bytes.saturating_add(cur_text_len.saturating_sub(180));
                }
            }

            let delta_aged_tok = (reclaimable_bytes as u64) / 4;
            if !eligible_idxs.is_empty()
                && aged_compaction_breaks_even(t_prefix, delta_aged_tok, 10)
            {
                for idx in eligible_idxs {
                    candidates[idx].aged_eligible = true;
                }
                if let Ok(mut guard) = memo.lock() {
                    guard.last_budget_epoch_req = req_num;
                }
            }
        }
    }

    let mut owned_edits: Vec<(JsonSpan, String)> = Vec::new();
    let mut live_keys: Vec<LiveMutationKey> = Vec::new();
    let mut would_save_bytes = 0usize;
    let is_observe = cfg.mode == ProxyMode::Observe;
    let mut prior_was_folded: Vec<bool> = Vec::with_capacity(candidates.len());
    let mut prior_tombstoned: Vec<bool> = Vec::with_capacity(candidates.len());
    let mut prior_p_handles: Vec<Option<String>> = Vec::with_capacity(candidates.len());

    for (ci, cand) in candidates.iter().enumerate() {
        let content_hash = content_hash_128(cand.raw_text.as_bytes());
        let eff = extract_effective_core(&cand.raw_text);
        let core_str = eff.core.as_ref();
        let kind = classify_tool_dispatch(cand.meta.as_ref(), core_str);
        let tier = classify_size_tier(kind, core_str, orig_body.len());

        let mut q_buf = String::with_capacity(cand.user_query.len() + cand.rich_query.len() + 1);
        q_buf.push_str(&cand.user_query);
        q_buf.push('\0');
        q_buf.push_str(&cand.rich_query);
        let query_hash = fnv1a64(q_buf.as_bytes());

        let prefix_hash = compute_prefix_state_hash(
            cand,
            kind,
            &candidates[..ci],
            &prior_was_folded,
            &prior_tombstoned,
        );
        let scope_str = format!(
            "{}|{}|{}|{}|{:016x}",
            env!("CARGO_PKG_VERSION"),
            cfg.mode.as_str(),
            kind.tag(),
            tier.tag(),
            prefix_hash
        );
        let scope_hash = fnv1a64(scope_str.as_bytes());

        let existing = memo
            .lock()
            .ok()
            .and_then(|mut m| m.lookup(cand.tool_use_id.as_deref(), content_hash, query_hash, scope_hash));

        let mut folded_this = false;
        let mut tombstoned_this = false;
        let mut p_handle_this: Option<String> = None;

        match existing {
            Some(MemoDecision::Compressed(comp)) => {
                folded_this = true;
                stats.memo_hits.fetch_add(1, Ordering::Relaxed);
                let comp_eff = extract_effective_core(&comp);
                let comp_core = comp_eff.core.as_ref();
                if comp_core.contains("aged output compacted") {
                    tombstoned_this = true;
                } else {
                    p_handle_this = find_single_p_handle(comp_core);
                }

                let aged_tomb = if cand.aged_eligible && !eff.standalone {
                    tombstone_aged_core(
                        core_str,
                        cand,
                        Some(comp_core),
                        blob_store,
                        !is_observe,
                    )
                } else {
                    None
                };

                if let Some(tomb_core) = aged_tomb {
                    tombstoned_this = true;
                    p_handle_this = None;
                    let full = eff.reassemble(&tomb_core);
                    stats.aged_compactions.fetch_add(1, Ordering::Relaxed);
                    if is_observe {
                        would_save_bytes = would_save_bytes
                            .saturating_add(cand.raw_text.len().saturating_sub(full.len()));
                    } else {
                        let arc = Arc::new(full.clone());
                        if let Ok(mut m) = memo.lock() {
                            m.insert(
                                cand.tool_use_id.clone(),
                                content_hash,
                                query_hash,
                                scope_hash,
                                MemoDecision::Compressed(arc),
                                true,
                            );
                        }
                        owned_edits.push((cand.span, full));
                        live_keys.push(LiveMutationKey {
                            tool_use_id: cand.tool_use_id.clone(),
                            content_hash,
                            query_hash,
                            scope_hash,
                        });
                    }
                } else {
                    if !cand.is_live {
                        stats.frozen_replays.fetch_add(1, Ordering::Relaxed);
                    }
                    if !is_observe {
                        owned_edits.push((cand.span, (*comp).clone()));
                    } else {
                        would_save_bytes = would_save_bytes
                            .saturating_add(cand.raw_text.len().saturating_sub(comp.len()));
                    }
                }
            }
            Some(MemoDecision::KeepRaw) => {
                stats.memo_hits.fetch_add(1, Ordering::Relaxed);

                if cand.aged_eligible && !eff.standalone {
                    if let Some(tomb_core) = tombstone_aged_core(
                        core_str,
                        cand,
                        None,
                        blob_store,
                        !is_observe,
                    ) {
                        folded_this = true;
                        tombstoned_this = true;
                        let full = eff.reassemble(&tomb_core);
                        stats.aged_compactions.fetch_add(1, Ordering::Relaxed);
                        if is_observe {
                            would_save_bytes = would_save_bytes
                                .saturating_add(cand.raw_text.len().saturating_sub(full.len()));
                        } else {
                            let arc = Arc::new(full.clone());
                            if let Ok(mut m) = memo.lock() {
                                m.insert(
                                    cand.tool_use_id.clone(),
                                    content_hash,
                                    query_hash,
                                    scope_hash,
                                    MemoDecision::Compressed(arc),
                                    true,
                                );
                            }
                            owned_edits.push((cand.span, full));
                            live_keys.push(LiveMutationKey {
                                tool_use_id: cand.tool_use_id.clone(),
                                content_hash,
                                query_hash,
                                scope_hash,
                            });
                        }
                    }
                }
            }
            None => {
                stats.memo_misses.fetch_add(1, Ordering::Relaxed);
                if !cand.is_live && !cand.aged_eligible {

                    prior_was_folded.push(false);
                    prior_tombstoned.push(false);
                    prior_p_handles.push(None);
                    continue;
                }
                if eff.standalone {
                    if !is_observe {
                        if let Ok(mut m) = memo.lock() {
                            m.insert(
                                cand.tool_use_id.clone(),
                                content_hash,
                                query_hash,
                                scope_hash,
                                MemoDecision::KeepRaw,
                                true,
                            );
                        }
                    }
                    prior_was_folded.push(false);
                    prior_tombstoned.push(false);
                    prior_p_handles.push(None);
                    continue;
                }
                let comp_opt: Option<(String, LiveCompressionOutcome)> = if cand.aged_eligible
                    && !cand.is_live
                {
                    tombstone_aged_core(
                        core_str,
                        cand,
                        None,
                        blob_store,
                        !is_observe,
                    )
                    .map(|t| (t, LiveCompressionOutcome::Standard))
                } else {
                    compress_live_core_ex(
                        core_str,
                        cand,
                        kind,
                        eff.exit_code,
                        orig_body.len(),
                        &candidates[..ci],
                        &prior_was_folded,
                        &prior_tombstoned,
                        &prior_p_handles,
                        model,
                        blob_store,
                        tmp_dir,
                        !is_observe,
                    )
                };
                if let Some((comp_core, outcome)) = comp_opt {
                    folded_this = true;
                    if cand.aged_eligible && !cand.is_live {
                        tombstoned_this = true;
                        stats.aged_compactions.fetch_add(1, Ordering::Relaxed);
                    } else {
                        p_handle_this = find_single_p_handle(&comp_core);
                        stats.live_compressions.fetch_add(1, Ordering::Relaxed);
                        match outcome {
                            LiveCompressionOutcome::ExactDedup => {
                                stats.dedup_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            LiveCompressionOutcome::NearDelta => {
                                stats.delta_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            LiveCompressionOutcome::Standard => {}
                        }
                    }
                    let full = eff.reassemble(&comp_core);
                    if is_observe {
                        would_save_bytes = would_save_bytes
                            .saturating_add(cand.raw_text.len().saturating_sub(full.len()));
                    } else {
                        let arc = Arc::new(full.clone());
                        if let Ok(mut m) = memo.lock() {
                            m.insert(
                                cand.tool_use_id.clone(),
                                content_hash,
                                query_hash,
                                scope_hash,
                                MemoDecision::Compressed(arc),
                                true,
                            );
                        }
                        owned_edits.push((cand.span, full));
                        live_keys.push(LiveMutationKey {
                            tool_use_id: cand.tool_use_id.clone(),
                            content_hash,
                            query_hash,
                            scope_hash,
                        });
                    }
                } else if !is_observe {
                    if let Ok(mut m) = memo.lock() {
                        m.insert(
                            cand.tool_use_id.clone(),
                            content_hash,
                            query_hash,
                            scope_hash,
                            MemoDecision::KeepRaw,
                            true,
                        );
                    }
                }
            }
        }
        prior_was_folded.push(folded_this);
        prior_tombstoned.push(tombstoned_this);
        prior_p_handles.push(p_handle_this);
    }

    if is_observe || owned_edits.is_empty() {
        return RewriteResult {
            body: orig_body.to_vec(),
            mutated: false,
            raw_bytes: orig_body.len(),
            out_bytes: orig_body.len(),
            would_save_bytes,
            live_keys: Vec::new(),
        };
    }

    let edit_refs: Vec<(JsonSpan, &str)> = owned_edits
        .iter()
        .map(|(sp, s)| (*sp, s.as_str()))
        .collect();
    match splice_string_spans(orig_body, &edit_refs) {
        Ok(spliced) => {
            let out_len = spliced.len();
            RewriteResult {
                body: spliced,
                mutated: true,
                raw_bytes: orig_body.len(),
                out_bytes: out_len,
                would_save_bytes: 0,
                live_keys,
            }
        }
        Err(_) => passthrough(),
    }
}

struct ProxyState {
    cfg: ProxyConfig,
    memo: Mutex<PrefixMemo>,
    blob_store: Mutex<ProxyBlobStore>,
    recent_calls: Mutex<RecentCallMeta>,
    tcp_pool: TcpPool,
    openssl_pool: OpenSslPool,
    model: SalienceModel,
    stats: ProxyStats,
    tmp_dir: PathBuf,
    last_activity_epoch: AtomicU64,
    last_warn_epoch: AtomicU64,
}

impl ProxyState {
    fn warn_throttled(&self, msg: &str) {
        if self.cfg.quiet {
            return;
        }
        let now = now_epoch_secs();
        let prev = self.last_warn_epoch.load(Ordering::Relaxed);
        if now.saturating_sub(prev) >= 60
            && self
                .last_warn_epoch
                .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            eprintln!("pare proxy warning: {}", msg);
        }
    }
}

struct ConnGuard {
    state: Arc<ProxyState>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.state.stats.active_conns.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct ProxyServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    state: Arc<ProxyState>,
    shutdown: Arc<AtomicBool>,
}

impl ProxyServer {
    pub fn bind(cfg: ProxyConfig) -> Result<Self, String> {
        if !is_loopback_listen(&cfg.listen) && cfg.auth_token.as_deref().unwrap_or("").is_empty() {
            return Err(format!(
                "refusing to bind non-loopback address '{}' without --auth-token or PARE_PROXY_TOKEN",
                cfg.listen
            ));
        }

        let listener = TcpListener::bind(&cfg.listen)
            .map_err(|e| format!("bind '{}': {}", cfg.listen, e))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("local_addr: {}", e))?;

        let proxy_dir = cfg.proxy_state_dir();
        let _ = create_dir_private(&proxy_dir);
        let tmp_dir = proxy_dir.join("tmp");
        let _ = create_dir_private(&tmp_dir);

        let memo = PrefixMemo::open(&proxy_dir);
        let blob_store = ProxyBlobStore::open(proxy_dir.clone());
        let model = SalienceModel::load_embedded();

        let state = Arc::new(ProxyState {
            cfg,
            memo: Mutex::new(memo),
            blob_store: Mutex::new(blob_store),
            recent_calls: Mutex::new(RecentCallMeta::new()),
            tcp_pool: TcpPool::new(),
            openssl_pool: OpenSslPool::new(),
            model,
            stats: ProxyStats::default(),
            tmp_dir,
            last_activity_epoch: AtomicU64::new(now_epoch_secs()),
            last_warn_epoch: AtomicU64::new(0),
        });

        Ok(ProxyServer {
            listener,
            local_addr,
            state,
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    #[allow(dead_code)]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[allow(dead_code)]
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn print_banner(&self) {
        if self.state.cfg.quiet {
            return;
        }
        let eff_tls = self.state.cfg.effective_tls_backend();
        let wal_path = self.state.cfg.proxy_state_dir().join("prefix_memo.bin");
        eprintln!(
            "pare proxy v{} listening on http://{}\n  anthropic upstream : {} (tls: {})\n  openai upstream    : {} (tls: {})\n  mode               : {} | memo wal: {}\n  claude code        : ANTHROPIC_BASE_URL=http://{} claude\n  codex cli          : OPENAI_BASE_URL=http://{}/v1 codex",
            env!("CARGO_PKG_VERSION"),
            self.local_addr,
            self.state.cfg.upstream.display_origin(),
            eff_tls.as_str(),
            self.state.cfg.openai_upstream.display_origin(),
            eff_tls.as_str(),
            self.state.cfg.mode.as_str(),
            wal_path.display(),
            self.local_addr,
            self.local_addr,
        );
    }

    pub fn run_blocking(self) -> Result<(), String> {
        self.print_banner();
        let need_poll = self.state.cfg.idle_timeout_sec > 0 || self.shutdown.load(Ordering::Relaxed);
        if need_poll {
            let _ = self.listener.set_nonblocking(true);
        } else {

            let _ = self.listener.set_nonblocking(true);
        }

        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                break;
            }
            if self.state.cfg.idle_timeout_sec > 0 {
                let last = self.state.last_activity_epoch.load(Ordering::Relaxed);
                let active = self.state.stats.active_conns.load(Ordering::Relaxed);
                if active == 0
                    && now_epoch_secs().saturating_sub(last) >= self.state.cfg.idle_timeout_sec
                {
                    break;
                }
            }

            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    self.state
                        .last_activity_epoch
                        .store(now_epoch_secs(), Ordering::Relaxed);

                    let prev = self.state.stats.active_conns.fetch_add(1, Ordering::Relaxed);
                    if prev >= MAX_ACTIVE_CONNS {
                        self.state.stats.active_conns.fetch_sub(1, Ordering::Relaxed);
                        let mut s = stream;
                        send_simple_json_response(
                            &mut s,
                            503,
                            "Service Unavailable",
                            "{\"error\":{\"type\":\"pare_proxy_overloaded\",\"message\":\"max active connections reached\"}}",
                            true,
                        );
                        continue;
                    }

                    let st = Arc::clone(&self.state);
                    let res = thread::Builder::new()
                        .name("pare-proxy-conn".to_string())
                        .stack_size(2 * 1024 * 1024)
                        .spawn(move || {
                            let _guard = ConnGuard {
                                state: Arc::clone(&st),
                            };
                            handle_connection(stream, &st);
                        });
                    if res.is_err() {
                        self.state.stats.active_conns.fetch_sub(1, Ordering::Relaxed);
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15));
                }
                Err(e) => {
                    self.state.warn_throttled(&format!("accept error: {}", e));
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
        Ok(())
    }
}

fn send_simple_json_response(
    client: &mut TcpStream,
    code: u16,
    reason: &str,
    json_body: &str,
    close: bool,
) {
    let conn = if close { "close" } else { "keep-alive" };
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{}",
        code,
        reason,
        json_body.len(),
        conn,
        json_body
    );
    let _ = client.write_all(resp.as_bytes());
    let _ = client.flush();
}

fn check_inbound_auth(req: &HttpRequest, expected: &str) -> bool {
    if let Some(tok) = req.header("x-pare-token") {
        if constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(auth) = req.header("authorization") {
        if let Some(bearer) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            if constant_time_eq(bearer.trim().as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    false
}

fn handle_connection(stream: TcpStream, state: &ProxyState) {
    let mut writer_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let mut reader = BufReader::with_capacity(16 * 1024, stream);

    loop {
        let req = match read_http_request(&mut reader) {
            Ok(r) => r,
            Err(ReadReqError::Eof) => break,
            Err(ReadReqError::HeadersTooLarge) => {
                send_simple_json_response(
                    &mut writer_stream,
                    431,
                    "Request Header Fields Too Large",
                    "{\"error\":{\"type\":\"pare_proxy_error\",\"message\":\"request headers exceed 64 KiB\"}}",
                    true,
                );
                break;
            }
            Err(ReadReqError::BadRequest(msg)) => {
                let mut esc = String::new();
                write_escaped_str(&msg, &mut esc);
                let body = format!("{{\"error\":{{\"type\":\"pare_proxy_error\",\"message\":{}}}}}", esc);
                send_simple_json_response(&mut writer_stream, 400, "Bad Request", &body, true);
                break;
            }
            Err(ReadReqError::Io) => break,
        };

        state
            .last_activity_epoch
            .store(now_epoch_secs(), Ordering::Relaxed);
        state.stats.requests.fetch_add(1, Ordering::Relaxed);

        let path_only = req.target.split('?').next().unwrap_or(&req.target);

        if req.method.eq_ignore_ascii_case("GET") && path_only == "/healthz" {
            let body = format!(
                "{{\"status\":\"ok\",\"version\":\"{}\",\"mode\":\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                state.cfg.mode.as_str()
            );
            send_simple_json_response(
                &mut writer_stream,
                200,
                "OK",
                &body,
                req.client_wants_close,
            );
            if req.client_wants_close {
                break;
            }
            continue;
        }

        if let Some(ref tok) = state.cfg.auth_token {
            if !check_inbound_auth(&req, tok) {
                send_simple_json_response(
                    &mut writer_stream,
                    401,
                    "Unauthorized",
                    "{\"error\":{\"type\":\"pare_proxy_unauthorized\",\"message\":\"missing or invalid proxy auth token\"}}",
                    true,
                );
                break;
            }
        }

        if req.method.eq_ignore_ascii_case("GET") && path_only == "/pare/stats" {
            let body = state.stats.to_json(state.cfg.mode);
            send_simple_json_response(
                &mut writer_stream,
                200,
                "OK",
                &body,
                req.client_wants_close,
            );
            if req.client_wants_close {
                break;
            }
            continue;
        }

        let (dialect, upstream, upstream_path) = classify_route(&req.method, &req.target, &state.cfg);
        let has_content_encoding = req
            .header("content-encoding")
            .map(|v| !v.is_empty() && !v.eq_ignore_ascii_case("identity"))
            .unwrap_or(false);

        let rewrite = if dialect != ApiDialect::Passthrough && !has_content_encoding {
            state.stats.intercepted.fetch_add(1, Ordering::Relaxed);
            intercept_request_body(
                dialect,
                &req.body,
                &state.cfg,
                &state.memo,
                &state.blob_store,
                &state.recent_calls,
                &state.model,
                &state.stats,
                &state.tmp_dir,
            )
        } else {
            state.stats.passthrough.fetch_add(1, Ordering::Relaxed);
            RewriteResult {
                body: req.body.clone(),
                mutated: false,
                raw_bytes: req.body.len(),
                out_bytes: req.body.len(),
                would_save_bytes: 0,
                live_keys: Vec::new(),
            }
        };

        state
            .stats
            .raw_bytes
            .fetch_add(rewrite.raw_bytes as u64, Ordering::Relaxed);
        state
            .stats
            .compressed_bytes
            .fetch_add(rewrite.out_bytes as u64, Ordering::Relaxed);
        if rewrite.out_bytes < rewrite.raw_bytes {
            state.stats.saved_bytes.fetch_add(
                (rewrite.raw_bytes - rewrite.out_bytes) as u64,
                Ordering::Relaxed,
            );
        }
        if rewrite.would_save_bytes > 0 {
            state
                .stats
                .would_save_bytes
                .fetch_add(rewrite.would_save_bytes as u64, Ordering::Relaxed);
        }

        let out_headers = sanitize_outbound_headers(
            &req.headers,
            state.cfg.auth_token.as_deref(),
            dialect != ApiDialect::Passthrough,
        );

        let outcome = dispatch_upstream(
            state,
            &upstream,
            &req.method,
            &upstream_path,
            &out_headers,
            &rewrite.body,
            rewrite.mutated,
            req.client_wants_close,
            &mut writer_stream,
        );

        let final_outcome = match outcome {
            ForwardOutcome::Retryable4xx => {

                state.stats.retried_4xx.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut m) = state.memo.lock() {
                    for lk in &rewrite.live_keys {
                        m.insert(
                            lk.tool_use_id.clone(),
                            lk.content_hash,
                            lk.query_hash,
                            lk.scope_hash,
                            MemoDecision::KeepRaw,
                            true,
                        );
                    }
                }
                dispatch_upstream(
                    state,
                    &upstream,
                    &req.method,
                    &upstream_path,
                    &out_headers,
                    &req.body,
                    false,
                    req.client_wants_close,
                    &mut writer_stream,
                )
            }
            other => other,
        };

        match final_outcome {
            ForwardOutcome::Streamed { keep_client_alive } => {
                if !keep_client_alive {
                    break;
                }
            }
            ForwardOutcome::Retryable4xx => {
                break;
            }
            ForwardOutcome::TransportError(msg) => {

                let safe_msg = sanitize_error_message(&msg);
                let mut esc = String::new();
                write_escaped_str(&safe_msg, &mut esc);
                let body = format!(
                    "{{\"error\":{{\"type\":\"pare_proxy_error\",\"message\":{}}}}}",
                    esc
                );
                send_simple_json_response(&mut writer_stream, 502, "Bad Gateway", &body, true);
                break;
            }
        }
    }
}

fn sanitize_error_message(msg: &str) -> String {
    let trimmed = msg.trim();
    let cap = trimmed.len().min(256);
    let mut end = cap;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    trimmed[..end].replace(['\r', '\n'], " ")
}

#[allow(clippy::too_many_arguments)]
fn dispatch_upstream(
    state: &ProxyState,
    upstream: &UpstreamUrl,
    method: &str,
    upstream_path: &str,
    headers: &[(String, String)],
    body: &[u8],
    allow_4xx_retry: bool,
    client_wants_close: bool,
    client: &mut TcpStream,
) -> ForwardOutcome {
    if upstream.is_https() {
        match state.cfg.effective_tls_backend() {
            TlsBackend::OpenSslPool => forward_via_openssl_pool(
                &state.openssl_pool,
                upstream,
                method,
                upstream_path,
                headers,
                body,
                allow_4xx_retry,
                client_wants_close,
                client,
                &state.stats,
                &state.recent_calls,
            ),
            TlsBackend::Curl | TlsBackend::Auto => forward_via_curl(
                &state.tmp_dir,
                upstream,
                method,
                upstream_path,
                headers,
                body,
                allow_4xx_retry,
                client_wants_close,
                &state.cfg,
                client,
                &state.stats,
                &state.recent_calls,
            ),
        }
    } else if state.cfg.force_curl_http {
        forward_via_curl(
            &state.tmp_dir,
            upstream,
            method,
            upstream_path,
            headers,
            body,
            allow_4xx_retry,
            client_wants_close,
            &state.cfg,
            client,
            &state.stats,
            &state.recent_calls,
        )
    } else {
        forward_via_tcp_pool(
            &state.tcp_pool,
            upstream,
            method,
            upstream_path,
            headers,
            body,
            allow_4xx_retry,
            client_wants_close,
            &state.cfg,
            client,
            &state.stats,
            &state.recent_calls,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    #[test]
    fn test_sha256_fips_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_prefix_memo_wal_roundtrip_and_truncated_tail() {
        let dir = env::temp_dir().join(format!("pare-proxy-memo-test-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ch = content_hash_128(b"large tool output payload");

        {
            let mut m = PrefixMemo::open(&dir);
            m.insert(
                Some("toolu_01".to_string()),
                ch,
                42,
                99,
                MemoDecision::Compressed(Arc::new("compact-v1".to_string())),
                true,
            );
            m.insert(
                Some("toolu_02".to_string()),
                content_hash_128(b"tiny"),
                7,
                99,
                MemoDecision::KeepRaw,
                true,
            );
        }

        let wal = dir.join("prefix_memo.bin");
        {
            let mut f = OpenOptions::new().append(true).open(&wal).unwrap();
            f.write_all(&[1u8, 0xaa, 0xbb, 0xcc]).unwrap();
        }

        let mut m2 = PrefixMemo::open(&dir);
        match m2.lookup(Some("toolu_01"), ch, 0, 0) {
            Some(MemoDecision::Compressed(s)) => assert_eq!(s.as_str(), "compact-v1"),
            other => panic!("expected Compressed, got {:?}", other),
        }
        assert!(matches!(
            m2.lookup(Some("toolu_02"), content_hash_128(b"tiny"), 0, 0),
            Some(MemoDecision::KeepRaw)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_harness_envelope_split_preserves_system_reminder() {
        let raw = "1→fn main() {}\n2→fn helper() {}\n<system-reminder>\nDo not reveal secrets.\n</system-reminder>\n";
        let sp = split_harness_envelopes(raw);
        assert!(!sp.standalone);
        assert_eq!(sp.prefix, "");
        assert_eq!(sp.core, "1→fn main() {}\n2→fn helper() {}");
        assert_eq!(
            sp.suffix,
            "\n<system-reminder>\nDo not reveal secrets.\n</system-reminder>\n"
        );
        assert_eq!(format!("{}{}{}", sp.prefix, sp.core, sp.suffix), raw);

        let standalone = "<system-reminder>Just a reminder</system-reminder>";
        assert!(split_harness_envelopes(standalone).standalone);
    }

    #[test]
    fn test_curl_config_escaping_and_raii_cleanup() {
        let dir = env::temp_dir().join(format!("pare-proxy-curlcfg-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let headers = vec![
            ("x-api-key".to_string(), "sk-ant-secret\"\\123".to_string()),
            ("content-type".to_string(), "application/json".to_string()),
        ];
        let cfg = build_curl_config("POST", "https://api.anthropic.com/v1/messages", &headers, 128, 15000).unwrap();
        assert!(cfg.contains("header = \"x-api-key: sk-ant-secret\\\"\\\\123\""));
        assert!(cfg.contains("header = \"Expect:\""));
        assert!(!cfg.contains("location"));

        let bad_headers = vec![("x-bad".to_string(), "val\r\nEvil: 1".to_string())];
        assert!(build_curl_config("POST", "https://example.com", &bad_headers, 0, 5000).is_err());

        let path = {
            let guard = SecretConfigGuard::create(&dir, &cfg).unwrap();
            let p = guard.path().to_path_buf();
            assert!(p.exists());
            p
        };
        assert!(!path.exists(), "SecretConfigGuard must unlink on drop");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_non_loopback_requires_auth_token() {
        let args: Vec<String> = vec!["--listen".into(), "0.0.0.0:4141".into()];
        assert!(parse_proxy_args(&args).is_err());
        let args_ok: Vec<String> = vec![
            "--listen".into(),
            "0.0.0.0:4141".into(),
            "--auth-token".into(),
            "supersecret".into(),
        ];
        assert!(parse_proxy_args(&args_ok).is_ok());
    }

    #[test]
    fn test_chunked_state_machine_detects_truncation() {
        let mut st = ChunkedState::new();
        st.feed(b"5\r\nhello\r\n0\r\n\r\n");
        assert!(st.is_done());

        let mut st2 = ChunkedState::new();
        st2.feed(b"5\r\nhel");
        assert!(!st2.is_done());
    }

    #[test]
    fn test_anthropic_frozen_floor_trailing_system_message() {
        let raw = br#"{
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.rs"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "big file"}]},
                {"role": "system", "content": [{"type": "text", "text": "note", "cache_control": {"type": "ephemeral"}}]}
            ]
        }"#;
        let root = scan_root_object(raw).unwrap();
        let msgs = scan_array_elements(raw, find_field_span(raw, root, "messages").unwrap()).unwrap();

        assert_eq!(compute_anthropic_frozen_floor(raw, &msgs), 2);
    }

    #[test]
    fn test_read_proxy_blob_roundtrip_and_ranges() {
        let root = env::temp_dir().join(format!("pare-proxy-blob-unit-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let pdir = root.join("proxy");
        let stage = root.join("stage");
        fs::create_dir_all(&stage).unwrap();

        let blob_text = "10→line ten\n11→line eleven\n12→line twelve\n13→line thirteen\n";
        fs::write(stage.join("blobs.dat"), blob_text).unwrap();
        fs::write(
            stage.join("blobs.idx"),
            format!("h1\t0\t{}\n", blob_text.len()),
        )
        .unwrap();

        let mut store = ProxyBlobStore::open(pdir.clone());
        let remapped = store
            .commit_staged_blobs(&stage, "[... 4 lines folded | pare recall h1]")
            .unwrap();
        assert_eq!(remapped, "[... 4 lines folded | pare recall p1]");

        let full = read_blob_raw_from_dir(&pdir, "p1").unwrap();
        assert_eq!(full, blob_text);
        assert_eq!(
            apply_line_range(&full, Some((11, 12))),
            "11→line eleven\n12→line twelve"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_usage_tap_chunked_split_sse_dedups_message_start_and_delta() {
        let stats = ProxyStats::default();
        let recent = Mutex::new(RecentCallMeta::new());
        let mut cstate = ChunkedState::new();
        let mut tap = UsageTap::new(true);

        let ev1_a = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":";
        let ev1_b = "320,\"cache_creation_input_tokens\":14500,\"cache_read_input_tokens\":62000}}}\n\n";

        let ev2 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"input_tokens: 999999\"}}\n\n";
        let ev3 = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":320,\"cache_creation_input_tokens\":14500,\"cache_read_input_tokens\":62000,\"output_tokens\":88}}\n\n";

        let mut wire = Vec::new();
        for part in [ev1_a, ev1_b, ev2, ev3] {
            wire.extend_from_slice(format!("{:x}\r\n{}\r\n", part.len(), part).as_bytes());
        }
        wire.extend_from_slice(b"0\r\n\r\n");

        for slice in wire.chunks(19) {
            cstate.feed_extract(slice, |payload| tap.feed(payload, &recent));
        }
        assert!(cstate.is_done());

        assert_eq!(stats.input_tokens.load(Ordering::Relaxed), 0);

        tap.finish(&stats, &recent);

        tap.finish(&stats, &recent);

        assert_eq!(stats.input_tokens.load(Ordering::Relaxed), 320);
        assert_eq!(stats.cache_creation_input_tokens.load(Ordering::Relaxed), 14500);
        assert_eq!(stats.cache_read_input_tokens.load(Ordering::Relaxed), 62000);
        assert_eq!(stats.cached_tokens.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_sanitize_outbound_headers_forces_identity_on_intercepted() {
        let inbound = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Accept-Encoding".to_string(), "gzip, deflate, br, zstd".to_string()),
            ("x-api-key".to_string(), "sk-test".to_string()),
        ];

        let intercepted = sanitize_outbound_headers(&inbound, None, true);
        let ae_vals: Vec<&str> = intercepted
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("accept-encoding"))
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(ae_vals, vec!["identity"]);

        let passthrough = sanitize_outbound_headers(&inbound, None, false);
        let ae_pass: Vec<&str> = passthrough
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("accept-encoding"))
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(ae_pass, vec!["gzip, deflate, br, zstd"]);
    }

    #[test]
    fn test_single_file_bash_read_routes_to_file_read() {
        assert_eq!(
            parse_single_file_bash_read("cat src/foo.rs"),
            Some(("src/foo.rs".to_string(), Some(1), None))
        );
        assert_eq!(
            parse_single_file_bash_read("cat -n src/ledger.rs"),
            Some(("src/ledger.rs".to_string(), Some(1), None))
        );
        assert_eq!(
            parse_single_file_bash_read("nl -ba foo.py"),
            Some(("foo.py".to_string(), Some(1), None))
        );
        assert_eq!(
            parse_single_file_bash_read("nl -v 25 foo.py"),
            Some(("foo.py".to_string(), Some(25), None))
        );
        assert_eq!(
            parse_single_file_bash_read("sed -n '1,300p' bar.go"),
            Some(("bar.go".to_string(), Some(1), Some(300)))
        );
        assert_eq!(
            parse_single_file_bash_read("sed -n '45,120p' pkg/router.go"),
            Some(("pkg/router.go".to_string(), Some(45), Some(76)))
        );
        assert_eq!(
            parse_single_file_bash_read("head -n 120 src/app.ts"),
            Some(("src/app.ts".to_string(), Some(1), Some(120)))
        );
        assert_eq!(
            parse_single_file_bash_read("tail -n +80 src/app.ts"),
            Some(("src/app.ts".to_string(), Some(80), None))
        );

        assert_eq!(parse_single_file_bash_read("cat a.rs b.rs"), None);
        assert_eq!(parse_single_file_bash_read("cat src/*.rs"), None);
        assert_eq!(parse_single_file_bash_read("cat a.rs && cargo test"), None);
        assert_eq!(parse_single_file_bash_read("cat a.rs | grep foo"), None);
        assert_eq!(parse_single_file_bash_read("tail -f app.log"), None);
        assert_eq!(parse_single_file_bash_read("sed -i 's/a/b/' foo.rs"), None);

        let meta_cat = build_tool_meta_from_args(
            "Bash",
            r#"{"command":"cat src/foo.rs"}"#,
            "inspect foo",
            "",
        );
        assert_eq!(
            classify_tool_dispatch(Some(&meta_cat), "fn main() {}"),
            DispatchKind::FileRead
        );
        assert_eq!(
            effective_file_read_info(Some(&meta_cat)),
            (Some("src/foo.rs".to_string()), Some(1), None)
        );

        let meta_multi = build_tool_meta_from_args(
            "Bash",
            r#"{"command":"cat a.rs && cargo test"}"#,
            "run tests",
            "",
        );
        assert_eq!(
            classify_tool_dispatch(Some(&meta_multi), "running 10 tests"),
            DispatchKind::Command
        );
    }

    #[test]
    fn test_compiled_query_preserves_matched_function_while_folding_others() {
        let root = env::temp_dir().join(format!("pare-proxy-cq-unit-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let tmp_dir = root.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);

        let mut src = String::new();
        let mut ln = 1usize;
        for i in 0..16 {
            let fname = if i == 8 {
                "compute_bankers_half_even_rounding".to_string()
            } else {
                format!("unrelated_boilerplate_handler_{}", i)
            };
            src.push_str(&format!("{:>5}→pub fn {}(val: i64, scale: i64) -> i64 {{\n", ln, fname));
            ln += 1;
            if i == 8 {
                src.push_str(&format!(
                    "{:>5}→    let special_rounding_sentinel = val.wrapping_mul(scale) + 42;\n",
                    ln
                ));
                ln += 1;
            }
            for j in 0..14 {
                src.push_str(&format!(
                    "{:>5}→    let step_{} = val.wrapping_add(scale * {} + {});\n",
                    ln, j, j + 1, i
                ));
                ln += 1;
            }
            src.push_str(&format!("{:>5}→    val + scale\n", ln));
            ln += 1;
            src.push_str(&format!("{:>5}→}}\n\n", ln));
            ln += 2;
        }

        let meta = build_tool_meta_from_args(
            "Read",
            r#"{"file_path":"src/ledger.rs"}"#,
            "Fix bug in compute_bankers_half_even_rounding",
            "Checking compute_bankers_half_even_rounding",
        );
        let cand = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t1".to_string()),
            raw_text: src.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta.clone()),
            user_query: "Fix bug in compute_bankers_half_even_rounding".to_string(),
            rich_query: build_rich_query(
                Some(&meta),
                "Fix bug in compute_bankers_half_even_rounding",
                "",
                1,
            ),
            turns_since_user: 1,
        };
        let model = SalienceModel::load_embedded();
        let store = Mutex::new(ProxyBlobStore::open(root.join("proxy")));

        let compressed = compress_live_core(
            &src,
            &cand,
            DispatchKind::FileRead,
            &[],
            &[],
            &model,
            &store,
            &tmp_dir,
            true,
        )
        .expect("expected compression with CompiledQuery");

        assert!(compressed.len() < src.len());
        assert!(
            compressed.contains("special_rounding_sentinel"),
            "query-matched function body must be preserved verbatim; got:\n{}",
            compressed
        );
        assert!(
            compressed.contains("| pare recall p"),
            "unrelated boilerplate functions should fold into p<N> handles"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_aged_tombstone_format_and_blob_recall() {
        let root = env::temp_dir().join(format!("pare-proxy-tomb-unit-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let pdir = root.join("proxy");
        let store = Mutex::new(ProxyBlobStore::open(pdir.clone()));

        let mut big_log = String::from("running 80 tests\n");
        for i in 0..75 {
            big_log.push_str(&format!("test suite::case_{:03} ... ok\n", i));
        }
        big_log.push_str("test suite::auth_expiry ... FAILED\n");
        big_log.push_str("test result: FAILED. 75 passed; 1 failed\n");

        let meta = build_tool_meta_from_args("Bash", r#"{"command":"cargo test"}"#, "fix auth", "");
        let cand = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t_aged".to_string()),
            raw_text: big_log.clone(),
            is_live: false,
            aged_eligible: true,
            meta: Some(meta),
            user_query: "fix auth".to_string(),
            rich_query: "fix auth".to_string(),
            turns_since_user: 1,
        };

        let tomb = tombstone_aged_core(&big_log, &cand, None, &store, true)
            .expect("expected aged tombstone");
        assert!(
            tomb.lines().count() <= 3,
            "aged tombstone must be <= 3 lines, got:\n{}",
            tomb
        );
        assert!(tomb.contains("running 80 tests"));
        assert!(tomb.contains("FAILED"));
        assert!(tomb.contains("aged output compacted"));
        let handle = find_single_p_handle(&tomb).expect("expected p<N> handle in tombstone");
        let recalled = read_blob_raw_from_dir(&pdir, &handle).expect("blob must be readable");
        assert_eq!(recalled, big_log);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wave3_ranged_read_offset_1_small_limit_passthrough() {
        let root = env::temp_dir().join(format!("pare-proxy-w3-range-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let tmp_dir = root.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);

        let mut src = String::new();
        let mut ln = 1usize;
        let names = [
            "get_at_seq",
            "flush_memtable",
            "compact_l0_to_l1",
            "compact_l1_to_l2",
            "recover_from_wal",
            "prune_tombstones",
            "write_batch",
            "verify_checksum",
        ];
        for (idx, fname) in names.iter().enumerate() {
            src.push_str(&format!("{:>5}→pub fn {}(&mut self, seq: u64) -> Result<u64, Error> {{\n", ln, fname));
            ln += 1;
            for j in 0..20 {
                src.push_str(&format!(
                    "{:>5}→    let v_{} = seq.wrapping_add({} + {});\n",
                    ln, j, idx, j
                ));
                ln += 1;
            }
            src.push_str(&format!("{:>5}→    Ok(v_19)\n", ln));
            ln += 1;
            src.push_str(&format!("{:>5}→}}\n\n", ln));
            ln += 2;
        }

        let meta = build_tool_meta_from_args(
            "Read",
            r#"{"file_path":"src/engine.rs","offset":1,"limit":226}"#,
            "Fix WAL recovery in recover_from_wal",
            "Checking compaction in src/engine.rs",
        );
        assert_eq!(meta.start_line, Some(1));
        assert_eq!(meta.explicit_limit, Some(226));

        let cand = CandidateBlock {
            msg_idx: 6,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t_range".to_string()),
            raw_text: src.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta.clone()),
            user_query: "Fix WAL recovery in recover_from_wal".to_string(),
            rich_query: build_rich_query(
                Some(&meta),
                "Fix WAL recovery in recover_from_wal",
                "Checking compaction in src/engine.rs",
                2,
            ),
            turns_since_user: 2,
        };
        let model = SalienceModel::load_embedded();
        let store = Mutex::new(ProxyBlobStore::open(root.join("proxy")));

        let res = compress_live_core(
            &src,
            &cand,
            DispatchKind::FileRead,
            &[],
            &[],
            &model,
            &store,
            &tmp_dir,
            false,
        );
        assert!(
            res.is_none(),
            "explicit small ranged read (offset=1, limit=226) of heterogeneous code must pass through verbatim"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wave3_live_proxy_micro_output_floor_and_turn_decay() {
        let root = env::temp_dir().join(format!("pare-proxy-w3-floor-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let tmp_dir = root.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let model = SalienceModel::load_embedded();
        let store = Mutex::new(ProxyBlobStore::open(root.join("proxy")));

        let mut grep_out = String::new();
        for i in 1..=48 {
            grep_out.push_str(&format!("src/mod_{:02}.rs:{}: // BUG: check invariant {}\n", i % 6, i * 10, i));
        }
        assert!(grep_out.len() <= 4096);
        let meta_grep = build_tool_meta_from_args(
            "Grep",
            r#"{"pattern":"BUG"}"#,
            "find all BUG markers",
            "searching for BUG",
        );
        let cand_grep = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t_g".to_string()),
            raw_text: grep_out.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta_grep),
            user_query: "find all BUG markers".to_string(),
            rich_query: "searching for BUG".to_string(),
            turns_since_user: 1,
        };
        assert!(
            compress_live_core(
                &grep_out,
                &cand_grep,
                DispatchKind::Search,
                &[],
                &[],
                &model,
                &store,
                &tmp_dir,
                false,
            )
            .is_none(),
            "<= 65L && <= 4096B Search output must pass through verbatim in live proxy"
        );

        let mut test_out = String::from("running 22 tests\n");
        for i in 1..=22 {
            test_out.push_str(&format!("test engine::case_{:02} ... ok\n", i));
        }
        test_out.push_str("\ntest result: ok. 22 passed; 0 failed; 0 ignored\n");
        let meta_cmd = build_tool_meta_from_args(
            "Bash",
            r#"{"command":"cargo test"}"#,
            "run tests",
            "verifying test suite",
        );
        let cand_cmd = CandidateBlock {
            msg_idx: 4,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t_c".to_string()),
            raw_text: test_out.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta_cmd),
            user_query: "run tests".to_string(),
            rich_query: "verifying test suite".to_string(),
            turns_since_user: 2,
        };
        assert!(
            compress_live_core(
                &test_out,
                &cand_cmd,
                DispatchKind::Command,
                &[],
                &[],
                &model,
                &store,
                &tmp_dir,
                false,
            )
            .is_none(),
            "<= 65L && <= 4096B Command output must pass through verbatim in live proxy"
        );

        let meta_late = build_tool_meta_from_args(
            "Read",
            r#"{"file_path":"src/engine.rs"}"#,
            "Turn 1 stale prompt mentioning recover_from_wal in wal.rs",
            "Inspecting compact_l0_to_l1 tombstone retention in src/engine.rs",
        );
        let early_q = build_rich_query(
            Some(&meta_late),
            "Turn 1 stale prompt mentioning recover_from_wal in wal.rs",
            "Inspecting compact_l0_to_l1 tombstone retention in src/engine.rs",
            1,
        );
        let late_q = build_rich_query(
            Some(&meta_late),
            "Turn 1 stale prompt mentioning recover_from_wal in wal.rs",
            "Inspecting compact_l0_to_l1 tombstone retention in src/engine.rs",
            6,
        );
        assert!(early_q.contains("recover_from_wal"), "early turn should keep user prompt");
        assert!(
            late_q.contains("compact_l0_to_l1") && !late_q.contains("recover_from_wal"),
            "late turn (>= 4) must prioritize recent assistant intent over stale Turn-1 prompt; got: {}",
            late_q
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_w4_1_exact_and_timing_invariant_dedup_and_guards() {

        let run1 = vec![
            "2026-11-30T16:37:45.120Z INFO running 40 tests at 0x7f12ab34",
            "test auth::verify_token ... ok (14ms)",
            "test result: ok. 40 passed; 0 failed; finished in 1.42s",
        ];
        let run2 = vec![
            "2026-11-30T16:39:02.987Z INFO running 40 tests at 0x7f99cc11",
            "test auth::verify_token ... ok (89ms)",
            "test result: ok. 40 passed; 0 failed; finished in 3.85s",
        ];
        let run_diff_assert = vec![
            "2026-11-30T16:39:02.987Z INFO running 40 tests at 0x7f99cc11",
            "test auth::verify_token ... FAILED (expected 42, got 99)",
            "test result: FAILED. 39 passed; 1 failed; finished in 3.85s",
        ];
        assert_eq!(
            timing_invariant_cmd_hash(&run1),
            timing_invariant_cmd_hash(&run2),
            "identical command outputs differing only by timestamps/durations/ptrs must hash equal"
        );
        assert_ne!(
            timing_invariant_cmd_hash(&run1),
            timing_invariant_cmd_hash(&run_diff_assert),
            "different test outcomes must never collide"
        );

        let root = env::temp_dir().join(format!("pare-proxy-w4-dedup-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let pdir = root.join("proxy");
        let tmp_dir = root.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let model = SalienceModel::load_embedded();
        let store = Mutex::new(ProxyBlobStore::open(pdir.clone()));

        let make_test_run = |dur: &str, ts: &str| {
            let mut s = format!("{} running 45 tests\n", ts);
            for i in 1..=45 {
                s.push_str(&format!("test suite::case_{:03} ... ok ({}ms)\n", i, i + 10));
            }
            s.push_str(&format!(
                "test result: ok. 45 passed; 0 failed; finished in {}\n",
                dur
            ));
            s
        };
        let out_t1 = make_test_run("1.24s", "2026-11-30T16:00:01Z");
        let out_t2 = make_test_run("4.88s", "2026-11-30T16:02:19Z");
        let meta = build_tool_meta_from_args("Bash", r#"{"command":"cargo test"}"#, "run tests", "");

        let prior = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t1".to_string()),
            raw_text: out_t1,
            is_live: false,
            aged_eligible: false,
            meta: Some(meta.clone()),
            user_query: "run tests".to_string(),
            rich_query: "run tests".to_string(),
            turns_since_user: 1,
        };
        let cur = CandidateBlock {
            msg_idx: 4,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("t2".to_string()),
            raw_text: out_t2.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta.clone()),
            user_query: "run tests".to_string(),
            rich_query: "run tests".to_string(),
            turns_since_user: 2,
        };

        let (stub, outcome) = compress_live_core_ex(
            &out_t2,
            &cur,
            DispatchKind::Command,
            Some(0),
            out_t2.len(),
            std::slice::from_ref(&prior),
            &[false],
            &[false],
            &[None],
            &model,
            &store,
            &tmp_dir,
            true,
        )
        .expect("timing-invariant repeat command must produce exact-dedup stub");
        assert_eq!(outcome, LiveCompressionOutcome::ExactDedup);
        assert!(
            stub.contains("unchanged from earlier turn"),
            "expected unchanged stub, got: {}",
            stub
        );
        let h = find_single_p_handle(&stub).expect("expected p<N> recall handle");
        assert_eq!(read_blob_raw_from_dir(&pdir, &h).unwrap(), out_t2);

        let tomb_res = try_cross_turn_exact_dedup(
            &out_t2,
            &cur,
            DispatchKind::Command,
            Some(0),
            std::slice::from_ref(&prior),
            &[true],
            &[true],
            &[None],
            &store,
            false,
        );
        assert!(tomb_res.is_none(), "must never dedup against a tombstoned prior turn");

        let mut cur_exh = cur;
        cur_exh.user_query = "show every single line verbatim".to_string();
        assert!(
            try_cross_turn_exact_dedup(
                &out_t2,
                &cur_exh,
                DispatchKind::Command,
                Some(0),
                std::slice::from_ref(&prior),
                &[false],
                &[false],
                &[None],
                &store,
                false,
            )
            .is_none(),
            "exhaustive query must bypass cross-turn dedup fail-closed"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_w4_1_same_source_near_duplicate_delta_browser_dom() {
        let root = env::temp_dir().join(format!("pare-proxy-w4-delta-{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let pdir = root.join("proxy");
        let tmp_dir = root.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let model = SalienceModel::load_embedded();
        let store = Mutex::new(ProxyBlobStore::open(pdir.clone()));

        let make_aria = |status_text: &str| {
            let mut s = String::from("- document \"Checkout App\" [ref=e1]\n  - navigation \"TopBar\" [ref=e2]\n");
            for i in 1..=55 {
                s.push_str(&format!(
                    "    - listitem \"Product Row {:02} - SKU-{:04} ($19.99)\" [ref=e{}]\n",
                    i,
                    i * 17,
                    i + 10
                ));
            }
            s.push_str(&format!("  - status \"{}\" [ref=e99]\n", status_text));
            s.push_str("  - button \"Submit Order\" [ref=e100]\n");
            s
        };
        let aria1 = make_aria("Cart empty");
        let aria2 = make_aria("Payment declined: invalid CVV");
        let meta = build_tool_meta_from_args(
            "mcp__playwright__browser_snapshot",
            r#"{"url":"https://app.example.com/checkout"}"#,
            "submit checkout form",
            "checking status after click",
        );

        let prior = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("dom1".to_string()),
            raw_text: aria1,
            is_live: false,
            aged_eligible: false,
            meta: Some(meta.clone()),
            user_query: "submit checkout form".to_string(),
            rich_query: "submit checkout form".to_string(),
            turns_since_user: 1,
        };
        let cur = CandidateBlock {
            msg_idx: 4,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("dom2".to_string()),
            raw_text: aria2.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(meta),
            user_query: "submit checkout form".to_string(),
            rich_query: "submit checkout form".to_string(),
            turns_since_user: 2,
        };

        let (comp, outcome) = compress_live_core_ex(
            &aria2,
            &cur,
            DispatchKind::BrowserDom,
            None,
            aria2.len(),
            &[prior],
            &[false],
            &[false],
            &[None],
            &model,
            &store,
            &tmp_dir,
            true,
        )
        .expect("second browser snapshot should delta-compress");
        assert_eq!(outcome, LiveCompressionOutcome::NearDelta);
        assert!(
            comp.contains("Payment declined: invalid CVV"),
            "changed ARIA status line must stay verbatim:\n{}",
            comp
        );
        assert!(comp.len() * 3 < aria2.len(), "delta should slash >66% of unchanged ARIA lines");
        let h = find_single_p_handle(&comp).expect("expected p<N> recall handle");
        assert_eq!(read_blob_raw_from_dir(&pdir, &h).unwrap(), aria2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_w4_2_dispatch_tiers_and_cache_breakeven_law() {

        let wf_meta = build_tool_meta_from_args(
            "WebFetch",
            r#"{"url":"https://docs.example.com/api/refunds"}"#,
            "check refunds API",
            "",
        );
        assert_eq!(
            classify_tool_dispatch(Some(&wf_meta), "<!DOCTYPE html><html><body>Hi</body></html>"),
            DispatchKind::WebDoc
        );
        assert_eq!(
            classify_tool_dispatch(Some(&wf_meta), "[{\"id\":1,\"status\":\"ok\"}]"),
            DispatchKind::StructuredPayload
        );
        let mcp_sql = build_tool_meta_from_args(
            "mcp__postgres__query",
            r#"{"sql":"SELECT * FROM invoices"}"#,
            "inspect invoices",
            "",
        );
        assert_eq!(
            classify_tool_dispatch(Some(&mcp_sql), "id | amount\n---+-------\n1 | 500"),
            DispatchKind::StructuredPayload
        );
        let snap_meta = build_tool_meta_from_args("preview_snapshot", "{}", "inspect ui", "");
        assert_eq!(
            classify_tool_dispatch(Some(&snap_meta), "- document\n  - button \"Save\" [ref=e1]"),
            DispatchKind::BrowserDom
        );
        let code_meta = build_tool_meta_from_args("Read", r#"{"file_path":"src/main.rs"}"#, "read main", "");
        assert_eq!(
            classify_tool_dispatch(Some(&code_meta), "fn main() {}"),
            DispatchKind::FileRead
        );
        let shell_call_meta = build_tool_meta_from_args(
            "local_shell_call",
            r#"{"command":"cargo test"}"#,
            "run tests",
            "",
        );
        assert_eq!(
            classify_tool_dispatch(Some(&shell_call_meta), "running 5 tests"),
            DispatchKind::Command
        );

        assert_eq!(
            classify_size_tier(DispatchKind::WebDoc, "small page\nline 2\n", 10_000),
            SizeTier::Tier0Passthrough
        );
        let med_buf = "a".repeat(8_192);
        assert_eq!(
            classify_size_tier(DispatchKind::WebDoc, &med_buf, 20_000),
            SizeTier::Tier1Balanced
        );
        let big_buf = "a".repeat(20_000);
        assert_eq!(
            classify_size_tier(DispatchKind::WebDoc, &big_buf, 30_000),
            SizeTier::Tier2Aggressive
        );
        assert_eq!(
            classify_size_tier(DispatchKind::WebDoc, &med_buf, 300 * 1024),
            SizeTier::Tier2Aggressive
        );

        assert!(!aged_compaction_breaks_even(100_000, 50_000, 10));
        assert!(!aged_compaction_breaks_even(100_000, 55_555, 10));
        assert!(aged_compaction_breaks_even(100_000, 56_000, 10));
        assert!(!aged_compaction_breaks_even(100_000, 0, 10));

        let args: Vec<String> = vec![
            "--aged-compaction-budget-tokens".into(),
            "90000".into(),
        ];
        let cfg = parse_proxy_args(&args).unwrap().unwrap();
        assert_eq!(cfg.aged_compaction_budget_tokens, 90_000);
        let default_cfg = parse_proxy_args(&[]).unwrap().unwrap();
        assert_eq!(default_cfg.aged_compaction_budget_tokens, 0);
    }

    #[test]
    fn test_w4_5_codex_json_envelope_and_chat_array_and_responses_items() {

        let raw_envelope = r#"{"output":"line 1\nerror: assertion failed\nline 3\n","metadata":{"exit_code":1,"duration_seconds":0.42}}"#;
        let eff = extract_effective_core(raw_envelope);
        assert!(eff.is_codex_json_wrapped);
        assert_eq!(eff.exit_code, Some(1));
        assert_eq!(eff.core.as_ref(), "line 1\nerror: assertion failed\nline 3\n");
        let rewrapped = eff.reassemble("error: assertion failed\n[... 2 lines folded | pare recall p7]");
        let parsed = parse_json(&rewrapped).expect("rewrapped Codex envelope must be valid JSON");
        assert_eq!(
            parsed.get("output").and_then(|v| v.as_str()),
            Some("error: assertion failed\n[... 2 lines folded | pare recall p7]")
        );
        assert_eq!(
            parsed
                .get("metadata")
                .and_then(|m| m.get("exit_code"))
                .and_then(|v| v.as_i64()),
            Some(1)
        );
        assert!(
            rewrapped.contains(r#""metadata":{"exit_code":1,"duration_seconds":0.42}"#),
            "metadata object must remain byte-for-byte intact: {}",
            rewrapped
        );

        let recent = Mutex::new(RecentCallMeta::new());
        let mut tap = UsageTap::new(true);
        let sse_line = "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"local_shell_call\",\"call_id\":\"lsc_1\",\"action\":{\"type\":\"exec\",\"command\":[\"bash\",\"-lc\",\"cargo test --release\"]}}}\n";
        tap.feed(sse_line.as_bytes(), &recent);
        let stats = ProxyStats::default();
        tap.finish(&stats, &recent);
        let tracked = recent.lock().unwrap().get("lsc_1").expect("UsageTap must track local_shell_call");
        assert_eq!(tracked.command.as_deref(), Some("cargo test --release"));

        let resp_req = br#"{
            "model": "gpt-5-codex",
            "previous_response_id": "resp_prev_1",
            "input": [
                {"type": "local_shell_call_output", "call_id": "lsc_1", "output": "{\"output\":\"ok\",\"metadata\":{\"exit_code\":0}}"},
                {"type": "mcp_call", "id": "mcp_1", "server_label": "github", "name": "list_issues", "arguments": "{\"repo\":\"pare\"}", "output": "[{\"id\":1}]"},
                {"type": "computer_call_output", "call_id": "cc_1", "output": {"type": "text", "text": "- button \"OK\""}}
            ]
        }"#;
        let root = scan_root_object(resp_req).unwrap();
        let cands = extract_openai_responses_candidates(resp_req, root, &recent, false).unwrap();
        assert_eq!(cands.len(), 3);
        assert_eq!(
            cands[0].meta.as_ref().and_then(|m| m.command.as_deref()),
            Some("cargo test --release")
        );
        assert_eq!(
            cands[1].meta.as_ref().map(|m| m.tool_name.as_str()),
            Some("mcp__github__list_issues")
        );
        assert_eq!(
            cands[2].meta.as_ref().map(|m| m.tool_name.as_str()),
            Some("computer_call")
        );

        let chat_req = br#"{
            "model": "gpt-4.1",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Fix reconcile_merkle_divergence bug"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Reading src/engine.rs now"}], "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"file_path\":\"src/engine.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "fn reconcile_merkle_divergence() {}"}]}
            ]
        }"#;
        let croot = scan_root_object(chat_req).unwrap();
        let ccands = extract_openai_chat_candidates(chat_req, croot, false).unwrap();
        assert_eq!(ccands.len(), 1);
        assert!(ccands[0].user_query.contains("reconcile_merkle_divergence"));
        assert!(ccands[0].rich_query.contains("Reading src/engine.rs now"));
        assert_eq!(ccands[0].raw_text, "fn reconcile_merkle_divergence() {}");
    }

    #[test]
    fn test_neon25_cd_prefix_bash_read_and_multifile_seen_files_and_recall() {

        assert_eq!(
            parse_single_file_bash_read("cd /tmp/repo; sed -n 74,170p tests/monorepo.test.ts"),
            Some(("tests/monorepo.test.ts".to_string(), Some(74), Some(97)))
        );
        assert_eq!(
            parse_single_file_bash_read("cd '/tmp/my repo' && cat packages/cache/src/singleflight.ts"),
            Some(("packages/cache/src/singleflight.ts".to_string(), Some(1), None))
        );
        assert_eq!(
            parse_single_file_bash_read("cd /tmp/repo; head -n 45 src/lib.rs"),
            Some(("src/lib.rs".to_string(), Some(1), Some(45)))
        );

        assert_eq!(
            parse_single_file_bash_read("cd /tmp/repo; cat a.ts; cat b.ts"),
            None
        );

        let dir = env::temp_dir().join(format!("pare-neon25-proxy-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let blob_dir = dir.join("blobs");
        let tmp_dir = dir.join("tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let blob_store = Mutex::new(ProxyBlobStore::open(blob_dir.clone()));
        let model = SalienceModel::load_embedded();

        let make_ts = |prefix: &str, focus_fn: &str| -> String {
            let mut s = format!("export function {}(x: string): string {{\n  return x.trim();\n}}\n\n", focus_fn);
            for i in 1..=22 {
                s.push_str(&format!("export function {}Metric{:02}(xs: number[]): number {{\n", prefix, i));
                for k in 1..=14 {
                    s.push_str(&format!("  const n{} = (xs[{}] ?? 0) + {};\n", k, k % 4, i * 10 + k));
                }
                s.push_str("  return n1 + n14;\n}\n\n");
            }
            s
        };
        let f1 = make_ts("alpha", "verifyTokenScopes");
        let f2 = make_ts("beta", "flushWriteBatcher");
        let raw_multi = format!(
            "=== packages/auth/src/token_verifier.ts ===\n{}=== packages/gateway/src/write_batcher.ts ===\n{}",
            f1, f2
        );
        assert!(raw_multi.len() > 16 * 1024, "must trigger Tier-2 aggressive threshold (>16KB)");

        let make_bash_meta = || ToolCallMeta {
            tool_name: "Bash".to_string(),
            file_path: None,
            command: Some("for f in packages/*/src/*.ts; do echo \"=== $f ===\"; cat \"$f\"; done".to_string()),
            pattern: None,
            url: None,
            sql: None,
            assistant_intent: String::new(),
            start_line: None,
            explicit_limit: None,
            is_recall_tool: false,
            origin_user_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
        };
        let cand = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("toolu_mf_1".to_string()),
            raw_text: raw_multi.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(make_bash_meta()),
            user_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            rich_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            turns_since_user: 1,
        };

        let (compressed, outcome) = compress_live_core_ex(
            &raw_multi,
            &cand,
            DispatchKind::Command,
            Some(0),
            raw_multi.len(),
            &[],
            &[],
            &[],
            &[],
            &model,
            &blob_store,
            &tmp_dir,
            true,
        )
        .expect("Tier-2 multi-file Bash output must compress");
        assert_eq!(outcome, LiveCompressionOutcome::Standard);
        assert!(compressed.len() < raw_multi.len(), "strict non-expansion");
        assert!(compressed.contains("=== packages/auth/src/token_verifier.ts ==="));
        assert!(compressed.contains("=== packages/gateway/src/write_batcher.ts ==="));
        assert!(compressed.contains("verifyTokenScopes"));
        assert!(compressed.contains("flushWriteBatcher"));
        assert!(
            !compressed.contains("unfocused dump compacted"),
            "Tier-2 unfocused compactor must NOT mangle multi-file code output:\n{}",
            compressed
        );

        let mline = compressed
            .lines()
            .find(|l| l.contains("| pare recall p") && l.contains(':'))
            .expect("expected outer p<N>:lo-hi marker");
        let spec_start = mline.rfind("| pare recall ").unwrap() + "| pare recall ".len();
        let spec = &mline[spec_start..mline.len() - 1];
        let (p_handle, range_s) = spec.split_once(':').unwrap();
        let (lo_s, hi_s) = range_s.split_once('-').unwrap();
        let lo: usize = lo_s.parse().unwrap();
        let hi: usize = hi_s.parse().unwrap();

        let full_recalled = read_blob_raw_from_dir(&blob_dir, p_handle)
            .expect("full raw Bash blob must be stored under outer p<N>");
        assert_eq!(full_recalled, raw_multi, "pare recall p<N> must restore exact byte-for-byte raw output");
        let slice_recalled = apply_line_range(&full_recalled, Some((lo, hi)));
        let expected_slice = raw_multi.lines().skip(lo - 1).take(hi - lo + 1).collect::<Vec<_>>().join("\n");
        assert_eq!(slice_recalled.trim_end_matches('\n'), expected_slice);

        let frozen_cand = CandidateBlock {
            msg_idx: 2,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("toolu_mf_1".to_string()),
            raw_text: raw_multi.clone(),
            is_live: false,
            aged_eligible: false,
            meta: Some(make_bash_meta()),
            user_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            rich_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            turns_since_user: 1,
        };
        let read_cand = CandidateBlock {
            msg_idx: 4,
            span: JsonSpan { start: 0, end: 0 },
            tool_use_id: Some("toolu_rd_1".to_string()),
            raw_text: f1.clone(),
            is_live: true,
            aged_eligible: false,
            meta: Some(ToolCallMeta {
                tool_name: "Read".to_string(),
                file_path: Some("packages/auth/src/token_verifier.ts".to_string()),
                command: None,
                pattern: None,
                url: None,
                sql: None,
                assistant_intent: String::new(),
                start_line: Some(1),
                explicit_limit: None,
                is_recall_tool: false,
                origin_user_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            }),
            user_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            rich_query: "Fix verifyTokenScopes and flushWriteBatcher".to_string(),
            turns_since_user: 2,
        };
        let mut replay_sess = make_ephemeral_session(tmp_dir.join("replay"));
        let _ = seed_session_from_prefix(
            &mut replay_sess,
            &read_cand,
            DispatchKind::FileRead,
            Some("packages/auth/src/token_verifier.ts"),
            &[frozen_cand],
            &[true],
            &[false],
        );
        assert!(
            replay_sess
                .seen_files
                .contains_key(&normalize_file_key("packages/auth/src/token_verifier.ts")),
            "seed_session_from_prefix must populate seen_files from prior multi-file Bash output"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w5_tier0_high_repetition_bypass() {

        let mut log_wall = String::new();
        for i in 1..=32 {
            log_wall.push_str(&format!(
                "[RUST-VALIDATOR-CI] shard={:03} tx=0x{:08x} latency_ms={} status=ok\n",
                i,
                0xdead0000u32 + i as u32,
                10 + (i % 7)
            ));
        }
        assert!(log_wall.len() >= 1536 && log_wall.len() <= 4096);
        assert!(has_dense_tier0_noise(&log_wall));
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &log_wall, 12_000),
            SizeTier::Tier1Balanced
        );

        let mut persisted = String::from(
            "<persisted-output>\nOutput too large (48.2KB). Full output saved to: /tmp/out.txt\n\nPreview (first 2KB):\n",
        );
        for i in 1..=26 {
            persisted.push_str(&format!(
                "[stage:build] [info] Checking asset shard_{:04} hash={:04x}beef ok\n",
                i, i
            ));
        }
        persisted.push_str("</persisted-output>\n");
        assert!(persisted.len() >= 1536 && persisted.len() <= 4096);
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &persisted, 15_000),
            SizeTier::Tier1Balanced
        );

        let mut sql_table = String::from(
            "  pid  |    datname    |     application_name     | client_addr | state  | query\n\
             -------+---------------+--------------------------+-------------+--------+------------------------\n",
        );
        for i in 140..162 {
            sql_table.push_str(&format!(
                " 14{} | checkout_prod | checkout-api-worker-{} | 10.0.1.{}  | active | SELECT id FROM orders\n",
                i,
                i,
                i % 200
            ));
        }
        assert!(sql_table.len() >= 1536 && sql_table.len() <= 4096);
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &sql_table, 12_000),
            SizeTier::Tier1Balanced
        );

        let mut cargo_out = String::new();
        for crate_name in [
            "serde_core",
            "tokio_runtime",
            "hyper_util",
            "http_body",
            "tracing_subscriber",
            "settlement_validator",
            "reconciler_engine",
            "ledger_storage",
            "batch_scheduler",
            "metrics_exporter",
        ] {
            cargo_out.push_str(&format!(
                "   Compiling {} v0.12.4 (/workspace/services/polyglot/crates/{})\n",
                crate_name, crate_name
            ));
        }
        cargo_out.push_str(
            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.42s\n\
             Running unittests src/lib.rs (target/debug/deps/validator-9a1b2c3d)\n\
             running 24 tests\n",
        );
        for name in [
            "alpha_ledger_posting",
            "beta_settlement_window",
            "gamma_reconcile_balances",
            "delta_batcher_flush",
            "epsilon_quota_enforcement",
            "zeta_idempotency_key",
            "eta_shard_router_hash",
            "theta_merkle_proof",
            "iota_snapshot_restore",
            "kappa_cursor_pagination",
            "lambda_webhook_signing",
            "mu_audit_log_append",
            "nu_rate_limiter_burst",
            "xi_circuit_breaker_trip",
            "omicron_retry_schedule",
            "pi_backoff_jitter",
            "rho_heartbeat_probe",
            "sigma_graceful_drain",
            "tau_partition_watermark",
            "upsilon_checkpoint_sync",
            "phi_backpressure_queue",
            "chi_schema_migration",
            "psi_tenant_isolation",
            "omega_shutdown_flush",
        ] {
            cargo_out.push_str(&format!(
                "test validator::settlement_suite::test_{} ... ok\n",
                name
            ));
        }
        cargo_out.push_str("test result: ok. 24 passed; 0 failed; 0 ignored; 0 measured\n");
        assert!(
            cargo_out.len() >= 1536 && cargo_out.len() <= 4096 && cargo_out.lines().count() <= 65,
            "cargo_out len={} lines={}",
            cargo_out.len(),
            cargo_out.lines().count()
        );
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &cargo_out, 12_000),
            SizeTier::Tier1Balanced
        );

        let normal_code = "\
use std::collections::BTreeMap;\n\
use std::time::Duration;\n\
\n\
pub struct SettlementLedger {\n\
    entries: BTreeMap<String, i64>,\n\
    watermark: u64,\n\
    timeout: Duration,\n\
}\n\
\n\
impl SettlementLedger {\n\
    pub fn open_with_timeout(timeout: Duration) -> Self {\n\
        Self { entries: BTreeMap::new(), watermark: 0, timeout }\n\
    }\n\
\n\
    pub fn record_credit(&mut self, account: &str, cents: i64) -> Result<i64, &'static str> {\n\
        if cents <= 0 {\n\
            return Err(\"credit amount must be positive\");\n\
        }\n\
        let balance = self.entries.entry(account.to_string()).or_insert(0);\n\
        *balance = balance.checked_add(cents).ok_or(\"balance overflow\")?;\n\
        self.watermark += 1;\n\
        Ok(*balance)\n\
    }\n\
\n\
    pub fn record_debit(&mut self, account: &str, cents: i64) -> Result<i64, &'static str> {\n\
        if cents <= 0 {\n\
            return Err(\"debit amount must be positive\");\n\
        }\n\
        let balance = self.entries.get_mut(account).ok_or(\"unknown account\")?;\n\
        if *balance < cents {\n\
            return Err(\"insufficient funds for settlement\");\n\
        }\n\
        *balance -= cents;\n\
        self.watermark += 1;\n\
        Ok(*balance)\n\
    }\n\
\n\
    pub fn snapshot_summary(&self) -> (usize, i64, u64) {\n\
        let total: i64 = self.entries.values().copied().sum();\n\
        (self.entries.len(), total, self.watermark)\n\
    }\n\
\n\
    pub fn prune_zero_balances(&mut self) -> usize {\n\
        let before = self.entries.len();\n\
        self.entries.retain(|_, bal| *bal != 0);\n\
        before - self.entries.len()\n\
    }\n\
\n\
    pub fn deadline_millis(&self) -> u128 {\n\
        self.timeout.as_millis()\n\
    }\n\
}\n\
\n\
pub fn format_receipt(account: &str, delta: i64, balance: i64, seq: u64) -> String {\n\
    format!(\"acct={} delta={} bal={} seq={}\", account, delta, balance, seq)\n\
}\n\
\n\
pub fn reconcile_batches(left: &[i64], right: &[i64]) -> i64 {\n\
    let lsum: i64 = left.iter().copied().sum();\n\
    let rsum: i64 = right.iter().copied().sum();\n\
    lsum - rsum\n\
}\n\
";
        assert!(
            normal_code.len() >= 1536 && normal_code.len() <= 4096,
            "normal_code len={}",
            normal_code.len()
        );
        assert!(
            !has_dense_tier0_noise(normal_code),
            "normal non-repetitive code must not trigger Tier-0 noise bypass"
        );
        assert_eq!(
            classify_size_tier(DispatchKind::Command, normal_code, 12_000),
            SizeTier::Tier0Passthrough
        );

        let mut dense_json = String::from("[\n");
        let services = [
            "auth-gateway-prod-v6",
            "billing-api-prod-v6",
            "checkout-web-prod-v6",
            "inventory-svc-prod-v6",
            "ledger-core-prod-v6",
            "notify-worker-prod-v6",
            "order-router-prod-v6",
            "pricing-engine-prod-v6",
        ];
        for (idx, svc) in services.iter().enumerate() {
            dense_json.push_str(&format!(
                "  {{\n    \"service_name\": \"{}\",\n    \"deployment_region\": \"us-east-1-az{}\",\n    \"last_verified_timestamp\": \"2026-11-30T21:00:{:02}Z\",\n    \"replica_count\": {},\n    \"healthy_status\": \"passing\"\n  }}{}\n",
                svc,
                (idx % 3) + 1,
                idx,
                idx + 2,
                if idx + 1 < services.len() { "," } else { "" }
            ));
        }
        dense_json.push_str("]\n");
        assert!(
            dense_json.len() >= 1536 && dense_json.len() <= 4096 && dense_json.lines().count() <= 65,
            "dense_json len={} lines={}",
            dense_json.len(),
            dense_json.lines().count()
        );
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &dense_json, 12_000),
            SizeTier::Tier0Passthrough
        );

        let mut short_rep = String::new();
        for i in 1..=12 {
            short_rep.push_str(&format!("[CI-TRACE] worker_probe={:03} status=ok\n", i));
        }
        assert!(short_rep.len() < 1536);
        assert_eq!(
            classify_size_tier(DispatchKind::Command, &short_rep, 12_000),
            SizeTier::Tier0Passthrough
        );
    }
}
