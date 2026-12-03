use crate::session::{fnv1a64, fnv1a64_lower, light_stem};

pub const MAX_Q_TERMS: usize = 64;
pub const MAX_EXACT_TERMS: usize = 24;
pub const MAX_PATH_TERMS: usize = 16;
pub const MAX_ANCHOR_TERMS: usize = 32;

const BM25_K1: f32 = 1.5;
const BM25_B: f32 = 0.75;

const BARE_CONTINUATIONS: &[&str] = &[
    "continue",
    "yes",
    "yep",
    "yeah",
    "ok",
    "okay",
    "sure",
    "proceed",
    "go ahead",
    "do it",
    "fix it",
    "lgtm",
    "looks good",
    "look good",
    "ship it",
    "carry on",
    "继续",
    "好的",
    "可以",
];

const MULTILINGUAL_EXHAUSTIVE: &[&str] = &[
    "逐行",
    "整个文件",
    "全部行",
    "列出所有行",
    "todo el archivo",
    "línea por línea",
    "linea por linea",
];

#[inline]
fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

pub fn is_exhaustive_or_bare_query(context: &str) -> bool {
    let trimmed = context.trim();
    if trimmed.is_empty() {
        return false;
    }

    if trimmed.len() <= 48 {
        let stripped = trimmed.trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '.' | '!' | '?' | ',' | ';' | ':' | '。' | '！' | '？')
        });
        if !stripped.is_empty() && stripped.len() <= 32 {

            let mut buf = [0u8; 32];
            let mut len = 0usize;
            let mut prev_ws = false;
            let mut fits = true;
            for b in stripped.bytes() {
                if b.is_ascii_whitespace() {
                    if !prev_ws {
                        if len >= 32 {
                            fits = false;
                            break;
                        }
                        buf[len] = b' ';
                        len += 1;
                        prev_ws = true;
                    }
                } else {
                    if len >= 32 {
                        fits = false;
                        break;
                    }
                    buf[len] = b.to_ascii_lowercase();
                    len += 1;
                    prev_ws = false;
                }
            }
            if fits && len <= 24 {
                if let Ok(norm) = std::str::from_utf8(&buf[..len]) {
                    let norm = norm.trim();
                    if BARE_CONTINUATIONS.contains(&norm) {
                        return true;
                    }
                }
            }
        }
    }

    if trimmed.len() <= 8192 {
        scan_unquoted_exhaustive(trimmed)
    } else {
        let head_end = floor_char_boundary(trimmed, 4096);
        let tail_start = ceil_char_boundary(trimmed, trimmed.len() - 4096);
        scan_unquoted_exhaustive(&trimmed[..head_end])
            || scan_unquoted_exhaustive(&trimmed[tail_start..])
    }
}

fn scan_unquoted_exhaustive(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    let mut in_bt = false;
    let mut in_dq = false;
    let mut seg_start = 0usize;
    let mut unquoted_ranges: Vec<(usize, usize)> = Vec::with_capacity(8);

    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b == b'\\' && in_dq && i + 1 < n {
            i += 2;
            continue;
        }
        if b == b'`' && !in_dq {
            if !in_bt {
                if i > seg_start {
                    unquoted_ranges.push((seg_start, i));
                }
                in_bt = true;
            } else {
                in_bt = false;
                seg_start = i + 1;
            }
            i += 1;
            continue;
        }
        if b == b'"' && !in_bt {
            if !in_dq {
                if i > seg_start {
                    unquoted_ranges.push((seg_start, i));
                }
                in_dq = true;
            } else {
                in_dq = false;
                seg_start = i + 1;
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    if !in_bt && !in_dq && seg_start < n {
        unquoted_ranges.push((seg_start, n));
    }

    if unquoted_ranges.is_empty() && !text.contains('"') && !text.contains('`') {
        unquoted_ranges.push((0, n));
    }

    for &(s, e) in &unquoted_ranges {
        let seg = &text[s..e];

        for &phrase in MULTILINGUAL_EXHAUSTIVE {
            if seg.contains(phrase) {
                return true;
            }
        }
        if seg.to_ascii_lowercase().contains("linea por linea") {
            return true;
        }

        if scan_clause_words(seg) {
            return true;
        }
    }
    false
}

fn is_exhaustive_verb(w: &str) -> bool {
    matches!(
        w,
        "review"
            | "read"
            | "audit"
            | "inspect"
            | "show"
            | "print"
            | "dump"
            | "check"
            | "summarize"
            | "explain"
            | "analyze"
            | "analyse"
            | "return"
            | "output"
            | "list"
    )
}

fn is_determiner(w: &str) -> bool {
    matches!(w, "the" | "this" | "that" | "my")
}

fn is_whole_scope(w: &str) -> bool {
    matches!(w, "whole" | "entire" | "full" | "complete")
}

fn is_scope_modifier(w: &str) -> bool {
    matches!(w, "source" | "config" | "log" | "raw" | "original")
}

fn is_payload_noun(w: &str) -> bool {
    matches!(
        w,
        "file"
            | "files"
            | "output"
            | "diff"
            | "log"
            | "logs"
            | "document"
            | "doc"
            | "content"
            | "contents"
            | "code"
            | "text"
            | "payload"
            | "response"
            | "script"
            | "module"
    )
}

fn is_exhaustive_item_noun(w: &str) -> bool {
    matches!(
        w,
        "line"
            | "lines"
            | "function"
            | "functions"
            | "func"
            | "funcs"
            | "method"
            | "methods"
            | "handler"
            | "handlers"
            | "route"
            | "routes"
            | "endpoint"
            | "endpoints"
            | "entry"
            | "entries"
            | "row"
            | "rows"
            | "record"
            | "records"
            | "rule"
            | "rules"
            | "clause"
            | "clauses"
            | "symbol"
            | "symbols"
            | "definition"
            | "definitions"
            | "export"
            | "exports"
            | "import"
            | "imports"
            | "occurrence"
            | "occurrences"
            | "error"
            | "errors"
    )
}

fn scan_clause_words(seg: &str) -> bool {

    for clause in seg.split(['.', '?', '!', ';', '\n']) {
        let mut words: Vec<String> = Vec::with_capacity(24);
        let bytes = clause.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'\'') {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let start = i;

            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'\'' || bytes[i] == b'-')
            {
                i += 1;
            }
            let raw_tok = &clause[start..i];
            let lower = raw_tok.trim_matches('-').to_ascii_lowercase();
            if lower.is_empty() {
                continue;
            }
            if lower == "line-by-line" {
                return true;
            }
            if lower.contains('-') {
                for part in lower.split('-') {
                    if !part.is_empty() {
                        words.push(part.to_string());
                    }
                }
            } else {
                words.push(lower);
            }
            if words.len() >= 128 {
                break;
            }
        }

        let wlen = words.len();
        for idx in 0..wlen {
            let w0 = words[idx].as_str();
            let w1 = words.get(idx + 1).map(|s| s.as_str()).unwrap_or("");
            let w2 = words.get(idx + 2).map(|s| s.as_str()).unwrap_or("");
            let w3 = words.get(idx + 3).map(|s| s.as_str()).unwrap_or("");

            if w0 == "line" && w1 == "by" && w2 == "line" {
                return true;
            }
            if w0 == "every" && (w1 == "line" || (w1 == "single" && w2 == "line")) {
                return true;
            }
            if matches!(
                w0,
                "list" | "show" | "print" | "dump" | "read" | "return" | "output"
            ) && w1 == "all"
                && w2 == "lines"
            {
                return true;
            }
            if matches!(w0, "list" | "enumerate" | "audit" | "review" | "inspect")
                && w1 == "all"
                && ((w2 != "error" && w2 != "errors" && is_exhaustive_item_noun(w2))
                    || matches!(w2, "files" | "modules" | "contents"))
            {
                return true;
            }
            if (w0 == "do" && w1 == "not" && w2 == "fold")
                || (w0 == "don't" && w1 == "fold")
                || (w0 == "without" && matches!(w1, "folding" | "truncating" | "truncation"))
                || (w0 == "no" && matches!(w1, "truncation" | "folding"))
            {
                return true;
            }

            if w0 == "exact" && w1 == "count" && matches!(w2, "of" | "for") && matches!(w3, "every" | "all") {
                return true;
            }
            if matches!(w0, "count" | "enumerate" | "audit")
                && w1 == "every"
                && is_exhaustive_item_noun(w2)
            {
                return true;
            }

            if is_exhaustive_verb(w0) {
                let mut pos = idx + 1;
                if pos < wlen && is_determiner(&words[pos]) {
                    pos += 1;
                }
                if pos < wlen && is_whole_scope(&words[pos]) {
                    pos += 1;

                    if pos >= wlen {
                        return true;
                    }
                    if is_scope_modifier(&words[pos]) && pos + 1 < wlen {
                        pos += 1;
                    }
                    if pos < wlen && is_payload_noun(&words[pos]) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[inline]
fn first_char_bit(b: u8) -> u32 {
    let lb = b.to_ascii_lowercase();
    if lb.is_ascii_lowercase() {
        1u32 << (lb - b'a')
    } else if lb == b'_' {
        1u32 << 26
    } else {
        1u32 << 27
    }
}

#[inline]
fn exact_case_bit(b: u8) -> u32 {
    if b.is_ascii_lowercase() {
        1u32 << ((b - b'a') & 31)
    } else if b.is_ascii_uppercase() {
        1u32 << (((b - b'A') + 6) & 31)
    } else {
        1u32 << 31
    }
}

#[inline]
fn is_query_stopword(low: &str) -> bool {
    matches!(
        low,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "by"
            | "for"
            | "from"
            | "how"
            | "in"
            | "is"
            | "it"
            | "of"
            | "on"
            | "or"
            | "that"
            | "the"
            | "this"
            | "to"
            | "was"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "with"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "not"
            | "but"
            | "if"
            | "then"
            | "else"
            | "into"
            | "onto"
            | "about"
            | "than"
            | "very"
            | "just"
            | "also"
            | "only"
            | "please"
            | "help"
            | "using"
            | "used"
            | "use"
            | "make"
            | "need"
            | "want"
            | "look"
            | "check"
            | "find"
            | "show"
            | "tell"
            | "give"
            | "file"
            | "line"
            | "lines"
            | "code"
            | "function"
            | "method"
            | "class"
            | "struct"
            | "return"
            | "returns"
            | "returning"
            | "without"
            | "being"
            | "there"
            | "their"
            | "they"
            | "them"
            | "these"
            | "those"
            | "some"
            | "any"
            | "all"
            | "each"
            | "more"
            | "most"
            | "other"
            | "such"
    )
}

#[inline]
fn is_generic_path_segment(low: &str) -> bool {
    matches!(
        low,
        "src"
            | "lib"
            | "mod"
            | "index"
            | "main"
            | "test"
            | "tests"
            | "spec"
            | "utils"
            | "util"
            | "pkg"
            | "cmd"
            | "internal"
            | "app"
            | "apps"
            | "core"
            | "common"
            | "shared"
            | "tmp"
            | "home"
            | "root"
            | "var"
            | "usr"
            | "etc"
            | "opt"
    )
}

#[inline]
fn is_compound_ident(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.len() < 4 {
        return false;
    }
    let has_under = b.contains(&b'_');
    let has_upper = b.iter().any(|c| c.is_ascii_uppercase());
    let has_lower = b.iter().any(|c| c.is_ascii_lowercase());
    let is_camel = has_upper && has_lower && b[1..].iter().any(|c| c.is_ascii_uppercase());
    let is_screaming = has_upper && !has_lower && has_under;
    has_under || is_camel || is_screaming
}

fn concept_expansions(low: &str) -> &'static [&'static str] {
    match low {
        "hang" | "hangs" | "hanging" | "freeze" | "freezes" | "frozen" | "deadlock" | "deadlocks" | "stall" | "stalls" => {
            &["lock", "mutex", "rlock", "rwmutex", "chan", "channel", "wait", "deadlock", "acquire"]
        }
        "login" | "signin" | "authenticate" | "authentication" => {
            &["auth", "credential", "credentials", "verify", "password", "session", "token"]
        }
        "timeout" | "timeouts" | "slow" | "latency" => {
            &["timeout", "deadline", "duration", "retry", "backoff", "sleep", "cancel"]
        }
        "overflow" | "underflow" | "negative" => {
            &["checked", "saturating", "overflow", "underflow", "drain", "balance", "credit"]
        }
        "rounding" | "round" | "precision" | "cents" | "pennies" | "prorated" => {
            &["round", "floor", "ceil", "decimal", "cents", "prorate", "refund", "billing"]
        }
        "leak" | "leaks" | "oom" | "memory" => {
            &["close", "drop", "free", "release", "evict", "cache", "alloc", "buffer"]
        }
        "crash" | "crashes" | "panic" | "panics" | "nil" | "null" => {
            &["panic", "unwrap", "expect", "nil", "null", "none", "err"]
        }
        "race" | "concurrent" | "concurrency" | "atomic" => {
            &["atomic", "mutex", "lock", "cas", "compare", "sync", "guard", "arc"]
        }
        "permission" | "permissions" | "unauthorized" | "forbidden" | "idor" | "tenant" | "isolation" => {
            &["auth", "verify", "org", "tenant", "role", "access", "rls", "policy", "rbac"]
        }
        "signature" | "webhook" | "hmac" | "spoof" | "replay" => {
            &["hmac", "sign", "signature", "verify", "constant", "timing", "webhook", "secret"]
        }
        "governing" | "governed" | "jurisdiction" => &["govern", "governing", "jurisdiction", "law", "state"],
        "liability" | "cap" | "uncapped" | "indemnification" => &["liability", "cap", "uncapped", "months", "fees", "indemnif"],
        "renewal" | "renews" | "notice" | "termination" => &["renew", "renewal", "notice", "days", "terminat"],
        "subprocessor" | "subprocessors" | "objection" => &["subprocessor", "objection", "business", "days"],
        "breaching" | "breach" | "degraded" | "outage" | "incident" => &["critical", "breach", "degraded", "outage", "error", "alert"],
        _ => &[],
    }
}

#[inline]
pub fn for_each_sub_token<F: FnMut(&str)>(raw: &str, mut emit: F) {
    let b = raw.as_bytes();
    let n = b.len();
    if n < 2 {
        return;
    }

    if !raw.is_ascii() {
        let mut prev_ch: Option<char> = None;
        let mut buf = [0u8; 16];
        for ch in raw.chars() {
            if !ch.is_ascii() && ch.is_alphanumeric() {
                if let Some(p) = prev_ch {
                    let l1 = p.encode_utf8(&mut buf[..4]).len();
                    let l2 = ch.encode_utf8(&mut buf[l1..l1 + 4]).len();
                    if let Ok(bi) = std::str::from_utf8(&buf[..l1 + l2]) {
                        emit(bi);
                    }
                }
                prev_ch = Some(ch);
            } else {
                prev_ch = None;
            }
        }

    }

    let mut start = 0usize;
    let mut i = 0usize;
    let mut lower_buf = [0u8; 64];

    let emit_span = |s: usize, e: usize, buf: &mut [u8; 64], cb: &mut F| {
        let len = e.saturating_sub(s);
        if len < 2 {
            return;
        }
        let take = len.min(64);
        let mut any_alnum = false;
        for (dst, &src) in buf[..take].iter_mut().zip(&b[s..s + take]) {
            if src.is_ascii_alphanumeric() {
                any_alnum = true;
            }
            *dst = src.to_ascii_lowercase();
        }
        if !any_alnum {
            return;
        }
        if let Ok(tok) = std::str::from_utf8(&buf[..take]) {
            cb(tok);
        }
    };

    while i < n {
        let c = b[i];
        if !c.is_ascii_alphanumeric() {
            if i > start {
                emit_span(start, i, &mut lower_buf, &mut emit);
            }
            i += 1;
            start = i;
            continue;
        }
        if i > start {
            let prev = b[i - 1];
            let next_is_lower = i + 1 < n && b[i + 1].is_ascii_lowercase();
            let boundary = (prev.is_ascii_lowercase() && c.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && c.is_ascii_uppercase() && next_is_lower)
                || (prev.is_ascii_alphabetic() && c.is_ascii_digit())
                || (prev.is_ascii_digit() && c.is_ascii_alphabetic());
            if boundary {
                emit_span(start, i, &mut lower_buf, &mut emit);
                start = i;
            }
        }
        i += 1;
    }
    if n > start {
        emit_span(start, n, &mut lower_buf, &mut emit);
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CompiledQuery {
    pub has_rich_query: bool,
    pub is_nl_query: bool,
    pub is_long_nl_prompt: bool,
    pub is_question_prompt: bool,
    pub whole_hashes: [u64; MAX_Q_TERMS],
    pub whole_weights: [f32; MAX_Q_TERMS],
    pub whole_tail_mask: u64,
    pub whole_len: u8,
    pub whole_first_mask: u32,
    pub whole_bloom: u64,

    pub sub_hashes: [u64; MAX_Q_TERMS],
    pub sub_weights: [f32; MAX_Q_TERMS],
    pub sub_tail_mask: u64,
    pub sub_len: u8,
    pub sub_first_mask: u32,
    pub sub_bloom: u64,

    pub exact_case_hashes: [u64; MAX_EXACT_TERMS],
    pub exact_case_len: u8,
    pub exact_case_first_mask: u32,
    pub exact_case_bloom: u64,

    pub path_stem_hashes: [u64; MAX_PATH_TERMS],
    pub path_stem_len: u8,

    pub raw_context: String,
}

impl Default for CompiledQuery {
    fn default() -> Self {
        Self {
            has_rich_query: false,
            is_nl_query: false,
            is_long_nl_prompt: false,
            is_question_prompt: false,
            whole_hashes: [0; MAX_Q_TERMS],
            whole_weights: [0.0; MAX_Q_TERMS],
            whole_tail_mask: 0,
            whole_len: 0,
            whole_first_mask: 0,
            whole_bloom: 0,
            sub_hashes: [0; MAX_Q_TERMS],
            sub_weights: [0.0; MAX_Q_TERMS],
            sub_tail_mask: 0,
            sub_len: 0,
            sub_first_mask: 0,
            sub_bloom: 0,
            exact_case_hashes: [0; MAX_EXACT_TERMS],
            exact_case_len: 0,
            exact_case_first_mask: 0,
            exact_case_bloom: 0,
            path_stem_hashes: [0; MAX_PATH_TERMS],
            path_stem_len: 0,
            raw_context: String::new(),
        }
    }
}

impl CompiledQuery {
    fn add_whole(&mut self, low: &str, weight: f32, is_tail: bool) {
        if low.len() < 2 || is_query_stopword(low) {
            return;
        }
        let h = fnv1a64(low.as_bytes());
        let len = self.whole_len as usize;
        for idx in 0..len {
            if self.whole_hashes[idx] == h {
                if weight > self.whole_weights[idx] {
                    self.whole_weights[idx] = weight;
                }
                if is_tail {
                    self.whole_tail_mask |= 1u64 << idx;
                }
                return;
            }
        }
        if len < MAX_Q_TERMS {
            self.whole_hashes[len] = h;
            self.whole_weights[len] = weight;
            self.whole_bloom |= 1u64 << (h & 63);
            if is_tail {
                self.whole_tail_mask |= 1u64 << len;
            }
            if let Some(&b0) = low.as_bytes().first() {
                self.whole_first_mask |= first_char_bit(b0);
            }
            self.whole_len = (len + 1) as u8;
        }
    }

    fn add_sub(&mut self, low: &str, weight: f32, is_tail: bool) {
        if low.len() < 2 || is_query_stopword(low) {
            return;
        }
        let h = fnv1a64(low.as_bytes());
        let len = self.sub_len as usize;
        for idx in 0..len {
            if self.sub_hashes[idx] == h {
                if weight > self.sub_weights[idx] {
                    self.sub_weights[idx] = weight;
                }
                if is_tail {
                    self.sub_tail_mask |= 1u64 << idx;
                }
                return;
            }
        }
        if len < MAX_Q_TERMS {
            self.sub_hashes[len] = h;
            self.sub_weights[len] = weight;
            self.sub_bloom |= 1u64 << (h & 63);
            if is_tail {
                self.sub_tail_mask |= 1u64 << len;
            }
            if let Some(&b0) = low.as_bytes().first() {
                self.sub_first_mask |= first_char_bit(b0);
            }
            self.sub_len = (len + 1) as u8;
        }
    }

    fn add_exact_case(&mut self, raw: &str) {
        if raw.len() < 4 || !is_compound_ident(raw) {
            return;
        }
        let h = fnv1a64(raw.as_bytes());
        let len = self.exact_case_len as usize;
        for idx in 0..len {
            if self.exact_case_hashes[idx] == h {
                return;
            }
        }
        if len < MAX_EXACT_TERMS {
            self.exact_case_hashes[len] = h;
            self.exact_case_bloom |= 1u64 << (h & 63);
            if let Some(&b0) = raw.as_bytes().first() {
                self.exact_case_first_mask |= exact_case_bit(b0);
            }
            self.exact_case_len = (len + 1) as u8;
        }
    }

    fn add_path_stem(&mut self, low: &str) {
        if low.len() < 3 || is_generic_path_segment(low) || is_query_stopword(low) {
            return;
        }
        let h = fnv1a64(low.as_bytes());
        let len = self.path_stem_len as usize;
        for idx in 0..len {
            if self.path_stem_hashes[idx] == h {
                return;
            }
        }
        if len < MAX_PATH_TERMS {
            self.path_stem_hashes[len] = h;
            self.path_stem_len = (len + 1) as u8;
        }
        self.add_sub(low, 0.65, false);
    }

    fn ingest_token(&mut self, raw: &str, base_weight: f32, is_tail: bool, expand_concepts: bool) {
        let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if trimmed.len() < 2 || trimmed.len() > 96 {
            return;
        }
        let compound = is_compound_ident(trimmed);
        let w = if compound {
            (base_weight * 1.4).min(2.2)
        } else {
            base_weight
        };
        if compound {
            self.add_exact_case(trimmed);
        }
        let low = trimmed.to_ascii_lowercase();
        if !is_query_stopword(&low) {
            self.add_whole(&low, w, is_tail);
            self.add_sub(&low, w * 0.9, is_tail);
            if let Some(stem) = light_stem(&low) {
                self.add_sub(stem, w * 0.75, is_tail);
            }
        }

        let mut sub_buf: Vec<String> = Vec::with_capacity(6);
        for_each_sub_token(trimmed, |sub| {
            if sub != low && sub.len() >= 2 && !is_query_stopword(sub) {
                sub_buf.push(sub.to_string());
            }
        });
        for sub in &sub_buf {
            self.add_sub(sub, base_weight * 0.95, is_tail);
            if let Some(stem) = light_stem(sub) {
                self.add_sub(stem, base_weight * 0.72, is_tail);
            }
        }
        if expand_concepts {
            for &syn in concept_expansions(&low) {
                self.add_sub(syn, 0.55, is_tail);
            }
        }
    }

    pub fn build(
        context: Option<&str>,
        focus: &[String],
        path: Option<&str>,
        cmd: Option<&str>,
    ) -> Self {
        let mut q = CompiledQuery::default();

        if let Some(ctx_raw) = context {
            let trimmed = ctx_raw.trim();
            if !trimmed.is_empty() {
                let end = floor_char_boundary(trimmed, trimmed.len().min(1800));
                q.raw_context.push_str(&trimmed[..end]);
            }
        }
        for sym in focus {
            let s = sym.trim();
            if !s.is_empty() && q.raw_context.len() + s.len() + 1 <= 2048 {
                if !q.raw_context.is_empty() {
                    q.raw_context.push(' ');
                }
                q.raw_context.push_str(s);
            }
        }

        for sym in focus {
            for tok in sym.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.')
            {
                q.ingest_token(tok, 1.5, true, false);
            }
        }

        if let Some(ctx_raw) = context {
            let ctx = ctx_raw.trim();
            if !ctx.is_empty() {
                let capped = if ctx.len() > 8192 {
                    &ctx[..floor_char_boundary(ctx, 8192)]
                } else {
                    ctx
                };

                let space_words = capped.split_whitespace().take(12).count();
                q.is_nl_query = space_words >= 3;
                q.is_question_prompt = capped.contains('?');
                q.is_long_nl_prompt = q.is_question_prompt || space_words >= 10;

                let tail_start = capped
                    .len()
                    .saturating_sub(120)
                    .max(
                        capped
                            .rfind(['.', '?', '\n'])
                            .map(|p| (p + 1).min(capped.len()))
                            .unwrap_or(0),
                    );

                let mut offset = 0usize;
                for part in capped.split(|c: char| {
                    c.is_whitespace()
                        || matches!(
                            c,
                            ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!' | '<' | '>' | '='
                        )
                }) {
                    let is_tail = offset >= tail_start;
                    offset = offset.saturating_add(part.len() + 1);
                    if part.len() < 2 {
                        continue;
                    }

                    if part.contains('/') || part.contains('\\') {
                        for seg in part.split(['/', '\\']) {
                            let stem = seg.split('.').next().unwrap_or(seg);
                            let low_stem = stem.to_ascii_lowercase();
                            q.add_path_stem(&low_stem);
                            if is_compound_ident(stem) {
                                q.ingest_token(stem, 1.15, is_tail, false);
                            }
                        }
                        continue;
                    }
                    q.ingest_token(part, 1.0, is_tail, q.is_nl_query);
                }
            }
        }

        if let Some(cmd_str) = cmd {
            let mut skip_next = false;
            for (idx, tok) in cmd_str.split_whitespace().enumerate() {
                if idx == 0 {
                    continue;
                }
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if tok.starts_with('-') {
                    if matches!(tok, "-t" | "-g" | "--glob" | "-A" | "-B" | "-C" | "-m" | "-n") {
                        skip_next = true;
                    }
                    continue;
                }
                let cleaned = tok.trim_matches(|c: char| matches!(c, '\'' | '"' | '`' | ';'));
                if cleaned.contains('/') {
                    for seg in cleaned.split('/') {
                        let stem = seg.split('.').next().unwrap_or(seg);
                        q.add_path_stem(&stem.to_ascii_lowercase());
                    }
                } else {
                    q.ingest_token(cleaned, 1.1, false, false);
                }
            }
        }

        if let Some(p) = path {
            let parts: Vec<&str> = p.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
            if let Some(&base) = parts.last() {
                let stem = base.split('.').next().unwrap_or(base);
                q.add_path_stem(&stem.to_ascii_lowercase());
                for_each_sub_token(stem, |sub| {
                    if !is_generic_path_segment(sub) {
                        q.add_sub(sub, 0.65, false);
                    }
                });
            }
            if parts.len() >= 2 {
                let parent = parts[parts.len() - 2];
                q.add_path_stem(&parent.to_ascii_lowercase());
            }
        }

        q.has_rich_query =
            q.whole_len >= 2 || q.exact_case_len >= 1 || !focus.is_empty() || (q.whole_len == 1 && q.sub_len >= 2);
        q
    }
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct QueryScores {
    pub has_rich_query: bool,
    pub query_term_count: u16,
    pub query_found_count: u16,
    pub bm25: Vec<f32>,
    pub bm25_norm: Vec<f32>,
    pub bm25_zscore: Vec<f32>,
    pub bm25_tail_norm: Vec<f32>,
    pub sub_bm25: Vec<f32>,
    pub sub_bm25_norm: Vec<f32>,
    pub sub_bm25_zscore: Vec<f32>,
    pub sole_witness: Vec<f32>,
    pub hop2_norm: Vec<f32>,
    pub exact_case_hit: Vec<f32>,
    pub q_coverage: Vec<f32>,
    pub doc_bm25_gini: f32,
}

impl QueryScores {
    pub fn empty(n: usize) -> Self {
        Self {
            has_rich_query: false,
            query_term_count: 0,
            query_found_count: 0,
            bm25: vec![0.0; n],
            bm25_norm: vec![0.0; n],
            bm25_zscore: vec![0.0; n],
            bm25_tail_norm: vec![0.0; n],
            sub_bm25: vec![0.0; n],
            sub_bm25_norm: vec![0.0; n],
            sub_bm25_zscore: vec![0.0; n],
            sole_witness: vec![0.0; n],
            hop2_norm: vec![0.0; n],
            exact_case_hit: vec![0.0; n],
            q_coverage: vec![0.0; n],
            doc_bm25_gini: 0.0,
        }
    }

    pub fn compute(stripped: &[&str], q: &CompiledQuery) -> Self {
        let n = stripped.len();
        if n == 0 || !q.has_rich_query {
            return Self::empty(n);
        }

        let w_len = q.whole_len as usize;
        let s_len = q.sub_len as usize;
        let e_len = q.exact_case_len as usize;

        let mut dl: Vec<u16> = vec![0; n];
        let mut sub_dl: Vec<u16> = vec![0; n];
        let mut q_df = [0u32; MAX_Q_TERMS];
        let mut s_df = [0u32; MAX_Q_TERMS];

        let mut whole_hits: Vec<(u32, u8, u8)> = Vec::with_capacity((n / 2).max(16));
        let mut sub_hits: Vec<(u32, u8, u8)> = Vec::with_capacity(n.max(16));
        let mut exact_case_hit: Vec<f32> = vec![0.0; n];

        let mut w_tf = [0u8; MAX_Q_TERMS];
        let mut s_tf = [0u8; MAX_Q_TERMS];
        let mut w_touched = [0u8; MAX_Q_TERMS];
        let mut s_touched = [0u8; MAX_Q_TERMS];
        let mut stem_buf = [0u8; 64];

        let mut total_dl: u64 = 0;
        let mut total_sub_dl: u64 = 0;

        for (line_idx, &line) in stripped.iter().enumerate() {
            let bytes = line.as_bytes();
            let b_len = bytes.len();
            if b_len == 0 {
                continue;
            }
            let mut l_dl: u16 = 0;
            let mut l_sub_dl: u16 = 0;
            let mut w_tcnt = 0usize;
            let mut s_tcnt = 0usize;

            let mut pos = 0usize;
            while pos < b_len {
                while pos < b_len
                    && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_' || bytes[pos] >= 0x80)
                {
                    pos += 1;
                }
                if pos >= b_len {
                    break;
                }
                let t_start = pos;
                let mut is_ascii_tok = true;
                let mut has_split_cue = false;
                while pos < b_len {
                    let b = bytes[pos];
                    if b.is_ascii_alphanumeric() || b == b'_' {
                        if b == b'_' || b.is_ascii_uppercase() || b.is_ascii_digit() {
                            has_split_cue = true;
                        }
                        pos += 1;
                    } else if b >= 0x80 {
                        is_ascii_tok = false;
                        has_split_cue = true;
                        pos += 1;
                    } else {
                        break;
                    }
                }
                let tok_len = pos - t_start;
                if tok_len < 2 {
                    continue;
                }
                l_dl = l_dl.saturating_add(1);
                let b0 = bytes[t_start];
                let raw_bytes = &bytes[t_start..pos];

                if e_len > 0 && (q.exact_case_first_mask & exact_case_bit(b0)) != 0 {
                    let eh = fnv1a64(raw_bytes);
                    if (q.exact_case_bloom & (1u64 << (eh & 63))) != 0 {
                        for k in 0..e_len {
                            if q.exact_case_hashes[k] == eh {
                                exact_case_hit[line_idx] = 1.0;
                                break;
                            }
                        }
                    }
                }

                if is_ascii_tok {
                    let fbit = first_char_bit(b0);
                    let w_may = w_len > 0 && (q.whole_first_mask & fbit) != 0;
                    let s_may = s_len > 0 && (q.sub_first_mask & fbit) != 0;
                    if s_len > 0 {
                        l_sub_dl = l_sub_dl.saturating_add(1);
                    }
                    if w_may || s_may {
                        let h = fnv1a64_lower(raw_bytes);
                        let hbit = 1u64 << (h & 63);
                        if w_may && (q.whole_bloom & hbit) != 0 {
                            for idx in 0..w_len {
                                if q.whole_hashes[idx] == h {
                                    if w_tf[idx] == 0 {
                                        w_touched[w_tcnt] = idx as u8;
                                        w_tcnt += 1;
                                    }
                                    w_tf[idx] = w_tf[idx].saturating_add(1);
                                    break;
                                }
                            }
                        }
                        if s_may {
                            if (q.sub_bloom & hbit) != 0 {
                                for idx in 0..s_len {
                                    if q.sub_hashes[idx] == h {
                                        if s_tf[idx] == 0 {
                                            s_touched[s_tcnt] = idx as u8;
                                            s_tcnt += 1;
                                        }
                                        s_tf[idx] = s_tf[idx].saturating_add(1);
                                        break;
                                    }
                                }
                            }
                            let last_l = bytes[pos - 1].to_ascii_lowercase();
                            if tok_len >= 5
                                && tok_len <= 48
                                && matches!(last_l, b's' | b'd' | b'g' | b'e' | b'y')
                            {
                                for (dst, &src) in stem_buf[..tok_len].iter_mut().zip(raw_bytes) {
                                    *dst = src.to_ascii_lowercase();
                                }
                                if let Ok(low_s) = std::str::from_utf8(&stem_buf[..tok_len]) {
                                    if let Some(stem) = light_stem(low_s) {
                                        let sh = fnv1a64(stem.as_bytes());
                                        if (q.sub_bloom & (1u64 << (sh & 63))) != 0 {
                                            for idx in 0..s_len {
                                                if q.sub_hashes[idx] == sh {
                                                    if s_tf[idx] == 0 {
                                                        s_touched[s_tcnt] = idx as u8;
                                                        s_tcnt += 1;
                                                    }
                                                    s_tf[idx] = s_tf[idx].saturating_add(1);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if s_len > 0 && has_split_cue {
                    if !is_ascii_tok {
                        for_each_sub_token(&line[t_start..pos], |sub| {
                            if sub.len() < 2 {
                                return;
                            }
                            l_sub_dl = l_sub_dl.saturating_add(1);
                            let sh = fnv1a64(sub.as_bytes());
                            if (q.sub_bloom & (1u64 << (sh & 63))) != 0 {
                                for idx in 0..s_len {
                                    if q.sub_hashes[idx] == sh {
                                        if s_tf[idx] == 0 {
                                            s_touched[s_tcnt] = idx as u8;
                                            s_tcnt += 1;
                                        }
                                        s_tf[idx] = s_tf[idx].saturating_add(1);
                                        break;
                                    }
                                }
                            }
                        });
                    } else {

                        let mut ss = t_start;
                        let mut p = t_start;
                        while p <= pos {
                            let at_end = p == pos;
                            let is_sep = !at_end && bytes[p] == b'_';
                            let is_bound = !at_end
                                && !is_sep
                                && p > ss
                                && {
                                    let prev = bytes[p - 1];
                                    let c = bytes[p];
                                    let next_lo = p + 1 < pos && bytes[p + 1].is_ascii_lowercase();
                                    (prev.is_ascii_lowercase() && c.is_ascii_uppercase())
                                        || (prev.is_ascii_uppercase() && c.is_ascii_uppercase() && next_lo)
                                        || (prev.is_ascii_alphabetic() && c.is_ascii_digit())
                                        || (prev.is_ascii_digit() && c.is_ascii_alphabetic())
                                };
                            if at_end || is_sep || is_bound {
                                let slen = p - ss;
                                if slen >= 2 && !(ss == t_start && p == pos) {
                                    l_sub_dl = l_sub_dl.saturating_add(1);
                                    if (q.sub_first_mask & first_char_bit(bytes[ss])) != 0 {
                                        let sub_b = &bytes[ss..p];
                                        let sh = fnv1a64_lower(sub_b);
                                        if (q.sub_bloom & (1u64 << (sh & 63))) != 0 {
                                            for idx in 0..s_len {
                                                if q.sub_hashes[idx] == sh {
                                                    if s_tf[idx] == 0 {
                                                        s_touched[s_tcnt] = idx as u8;
                                                        s_tcnt += 1;
                                                    }
                                                    s_tf[idx] = s_tf[idx].saturating_add(1);
                                                    break;
                                                }
                                            }
                                        }
                                        let last_l = bytes[p - 1].to_ascii_lowercase();
                                        if slen >= 5
                                            && slen <= 48
                                            && matches!(last_l, b's' | b'd' | b'g' | b'e' | b'y')
                                        {
                                            for (dst, &src) in stem_buf[..slen].iter_mut().zip(sub_b) {
                                                *dst = src.to_ascii_lowercase();
                                            }
                                            if let Ok(low_s) = std::str::from_utf8(&stem_buf[..slen]) {
                                                if let Some(stem) = light_stem(low_s) {
                                                    let sth = fnv1a64(stem.as_bytes());
                                                    if (q.sub_bloom & (1u64 << (sth & 63))) != 0 {
                                                        for idx in 0..s_len {
                                                            if q.sub_hashes[idx] == sth {
                                                                if s_tf[idx] == 0 {
                                                                    s_touched[s_tcnt] = idx as u8;
                                                                    s_tcnt += 1;
                                                                }
                                                                s_tf[idx] = s_tf[idx].saturating_add(1);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                ss = if is_sep { p + 1 } else { p };
                            }
                            p += 1;
                        }
                    }
                }
            }

            dl[line_idx] = l_dl;
            sub_dl[line_idx] = l_sub_dl;
            total_dl += l_dl as u64;
            total_sub_dl += l_sub_dl as u64;

            for &idx_u8 in &w_touched[..w_tcnt] {
                let idx = idx_u8 as usize;
                let tf = w_tf[idx];
                w_tf[idx] = 0;
                q_df[idx] += 1;
                whole_hits.push((line_idx as u32, idx_u8, tf));
            }
            for &idx_u8 in &s_touched[..s_tcnt] {
                let idx = idx_u8 as usize;
                let tf = s_tf[idx];
                s_tf[idx] = 0;
                s_df[idx] += 1;
                sub_hits.push((line_idx as u32, idx_u8, tf));
            }
        }

        let n_f = n as f32;
        let mut q_idf = [0.0f32; MAX_Q_TERMS];
        let mut s_idf = [0.0f32; MAX_Q_TERMS];
        let mut total_q_idf = 0.0f32;
        let mut found_terms = 0u16;

        for idx in 0..w_len {
            let df = q_df[idx] as f32;
            if q_df[idx] > 0 {
                found_terms += 1;
            }
            let idf = (1.0 + (n_f - df + 0.5) / (df + 0.5)).ln().max(0.0);
            q_idf[idx] = idf;
            total_q_idf += idf;
        }
        let mut sub_found = 0u16;
        for idx in 0..s_len {
            let df = s_df[idx] as f32;
            if s_df[idx] > 0 {
                sub_found += 1;
            }
            s_idf[idx] = (1.0 + (n_f - df + 0.5) / (df + 0.5)).ln().max(0.0);
        }
        if found_terms == 0 {
            found_terms = sub_found;
        }

        let avg_dl = (total_dl as f32 / n_f).max(1.0);
        let avg_sub_dl = (total_sub_dl as f32 / n_f).max(1.0);

        let mut bm25 = vec![0.0f32; n];
        let mut bm25_tail = vec![0.0f32; n];
        let mut sub_bm25 = vec![0.0f32; n];
        let mut sole_witness = vec![0.0f32; n];
        let mut q_coverage = vec![0.0f32; n];

        for &(li, idx_u8, tf_u8) in &whole_hits {
            let i = li as usize;
            let idx = idx_u8 as usize;
            let tf = tf_u8 as f32;
            let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl[i] as f32) / avg_dl);
            let contrib = q.whole_weights[idx] * q_idf[idx] * (tf * (BM25_K1 + 1.0)) / denom;
            bm25[i] += contrib;
            if (q.whole_tail_mask & (1u64 << idx)) != 0 {
                bm25_tail[i] += contrib;
            }
            q_coverage[i] += q_idf[idx];
            let df = q_df[idx];
            if df == 1 || (n >= 20 && df == 2) {
                sole_witness[i] += q.whole_weights[idx] / (df as f32);
            }
        }

        for &(li, idx_u8, tf_u8) in &sub_hits {
            let i = li as usize;
            let idx = idx_u8 as usize;
            let tf = tf_u8 as f32;
            let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (sub_dl[i] as f32) / avg_sub_dl);
            let contrib = q.sub_weights[idx] * s_idf[idx] * (tf * (BM25_K1 + 1.0)) / denom;
            sub_bm25[i] += contrib;
            let df = s_df[idx];
            if df == 1 || (n >= 20 && df == 2) {
                sole_witness[i] += 0.6 * q.sub_weights[idx] / (df as f32);
            }
        }

        let inv_cov = if total_q_idf > 1e-6 {
            1.0 / total_q_idf
        } else {
            0.0
        };
        if inv_cov > 0.0 {
            for v in &mut q_coverage {
                *v = (*v * inv_cov).clamp(0.0, 1.0);
            }
        }

        let (bm25_norm, bm25_zscore, doc_bm25_gini) = normalize_and_stats(&bm25, true);
        let (sub_bm25_norm, sub_bm25_zscore, _) = normalize_and_stats(&sub_bm25, false);
        let max_tail = bm25_tail.iter().copied().fold(0.0f32, f32::max);
        let bm25_tail_norm = if max_tail > 1e-6 {
            bm25_tail.iter().map(|&v| (v / max_tail).clamp(0.0, 1.0)).collect()
        } else {
            vec![0.0; n]
        };

        let hop2_norm = compute_hop2_expansion(
            stripped,
            q,
            &bm25_norm,
            &sub_bm25_norm,
            &sole_witness,
        );

        QueryScores {
            has_rich_query: true,
            query_term_count: (q.whole_len as u16).max(q.sub_len as u16),
            query_found_count: found_terms,
            bm25,
            bm25_norm,
            bm25_zscore,
            bm25_tail_norm,
            sub_bm25,
            sub_bm25_norm,
            sub_bm25_zscore,
            sole_witness,
            hop2_norm,
            exact_case_hit,
            q_coverage,
            doc_bm25_gini,
        }
    }
}

fn normalize_and_stats(vals: &[f32], compute_gini: bool) -> (Vec<f32>, Vec<f32>, f32) {
    let n = vals.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let mut max_v = 0.0f32;
    let mut sum = 0.0f64;
    for &v in vals {
        if v > max_v {
            max_v = v;
        }
        sum += v as f64;
    }
    if max_v <= 1e-6 {
        return (vec![0.0; n], vec![0.0; n], 0.0);
    }
    let inv_max = 1.0 / max_v;
    let mean = sum / (n as f64);
    let mut var_sum = 0.0f64;
    let mut norm = Vec::with_capacity(n);
    for &v in vals {
        norm.push((v * inv_max).clamp(0.0, 1.0));
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    let std = (var_sum / (n as f64)).sqrt();
    let zscore: Vec<f32> = if std > 1e-6 {
        vals.iter()
            .map(|&v| (((v as f64 - mean) / std) as f32 / 3.0).clamp(-1.0, 1.0))
            .collect()
    } else {
        vec![0.0; n]
    };

    let gini = if compute_gini && sum > 1e-6 {
        let mut pos: Vec<f32> = vals.iter().copied().filter(|&v| v > 1e-6).collect();
        if pos.is_empty() {
            0.0
        } else {
            pos.sort_by(|a, b| a.total_cmp(b));
            let k = pos.len();
            let zeros = n - k;
            let mut weighted = 0.0f64;
            for (rank, &v) in pos.iter().enumerate() {
                let idx_1based = (zeros + rank + 1) as f64;
                weighted += (2.0 * idx_1based - (n as f64) - 1.0) * (v as f64);
            }
            (weighted / ((n as f64) * sum)).clamp(0.0, 1.0) as f32
        }
    } else {
        0.0
    };

    (norm, zscore, gini)
}

#[inline]
fn contains_ascii_ci(hay: &[u8], needle_lower: &[u8]) -> bool {
    let n = needle_lower.len();
    if n == 0 || hay.len() < n {
        return false;
    }
    let first = needle_lower[0];
    let first_up = first.to_ascii_uppercase();
    let end = hay.len() - n;
    let mut i = 0usize;
    while i <= end {
        let b = hay[i];
        if b == first || b == first_up {
            let mut matched = true;
            for k in 1..n {
                if hay[i + k].to_ascii_lowercase() != needle_lower[k] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[inline]
fn is_error_anchor_line(line: &str) -> bool {
    let b = line.as_bytes();
    if b.len() < 6 {
        return false;
    }

    let has_colon = b.contains(&b':');
    if has_colon {
        if contains_ascii_ci(b, b"error:")
            || contains_ascii_ci(b, b"panic:")
            || contains_ascii_ci(b, b"exception:")
            || contains_ascii_ci(b, b"fatal:")
        {
            return true;
        }
    }
    contains_ascii_ci(b, b"traceback") || contains_ascii_ci(b, b"failed ")
}

fn compute_hop2_expansion(
    stripped: &[&str],
    q: &CompiledQuery,
    bm25_norm: &[f32],
    sub_bm25_norm: &[f32],
    sole_witness: &[f32],
) -> Vec<f32> {
    let n = stripped.len();
    if n < 6 {
        return vec![0.0; n];
    }

    let mut top_anchors: [(usize, f32); 6] = [(usize::MAX, 0.0); 6];
    let mut top_cnt = 0usize;
    let mut err_anchors: [usize; 4] = [usize::MAX; 4];
    let mut err_cnt = 0usize;

    for i in 0..n {
        let seed = bm25_norm[i] + 0.7 * sub_bm25_norm[i] + 0.8 * sole_witness[i];
        if seed > 0.25 {
            if top_cnt < 6 {
                top_anchors[top_cnt] = (i, seed);
                top_cnt += 1;
            } else {
                let mut min_k = 0usize;
                for k in 1..6 {
                    if top_anchors[k].1 < top_anchors[min_k].1 {
                        min_k = k;
                    }
                }
                if seed > top_anchors[min_k].1 {
                    top_anchors[min_k] = (i, seed);
                }
            }
        }
        if err_cnt < 4 && is_error_anchor_line(stripped[i]) {
            err_anchors[err_cnt] = i;
            err_cnt += 1;
        }
    }

    if top_cnt == 0 && err_cnt == 0 {
        return vec![0.0; n];
    }

    let mut anchor_hashes = [0u64; MAX_ANCHOR_TERMS];
    let mut anchor_weights = [0.0f32; MAX_ANCHOR_TERMS];
    let mut a_len = 0usize;
    let mut a_first_mask = 0u32;
    let mut a_bloom = 0u64;

    let w_len = q.whole_len as usize;
    let s_len = q.sub_len as usize;

    let mut add_anchor_line = |line: &str| {
        let bytes = line.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() && a_len < MAX_ANCHOR_TERMS {
            while pos < bytes.len() && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let st = pos;
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let tok = &line[st..pos];
            if tok.len() < 4 || tok.len() > 64 {
                continue;
            }
            if tok.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let h = fnv1a64_lower(tok.as_bytes());
            let low = tok.to_ascii_lowercase();
            if is_query_stopword(&low)
                || matches!(
                    low.as_str(),
                    "true" | "false" | "none" | "null" | "self" | "this" | "const" | "async" | "await" | "match" | "while" | "break" | "string" | "number" | "boolean" | "error" | "result" | "option" | "value" | "index" | "count" | "length"
                )
            {
                continue;
            }
            let mut in_q = false;
            for k in 0..w_len {
                if q.whole_hashes[k] == h {
                    in_q = true;
                    break;
                }
            }
            if !in_q {
                for k in 0..s_len {
                    if q.sub_hashes[k] == h {
                        in_q = true;
                        break;
                    }
                }
            }
            if in_q {
                continue;
            }
            let mut dup = false;
            for k in 0..a_len {
                if anchor_hashes[k] == h {
                    dup = true;
                    break;
                }
            }
            if dup {
                continue;
            }
            anchor_hashes[a_len] = h;
            anchor_weights[a_len] = if is_compound_ident(tok) { 1.4 } else { 1.0 };
            a_first_mask |= first_char_bit(bytes[st]);
            a_bloom |= 1u64 << (h & 63);
            a_len += 1;
        }
    };

    for k in 0..top_cnt {
        add_anchor_line(stripped[top_anchors[k].0]);
    }
    for k in 0..err_cnt {
        add_anchor_line(stripped[err_anchors[k]]);
    }

    if a_len == 0 {
        return vec![0.0; n];
    }

    let mut a_df = [0u32; MAX_ANCHOR_TERMS];
    let mut a_hits: Vec<(u32, u8)> = Vec::with_capacity((n / 4).max(16));

    for (line_idx, &line) in stripped.iter().enumerate() {
        let bytes = line.as_bytes();
        let mut seen_mask = 0u32;
        let mut pos = 0usize;
        while pos < bytes.len() {
            while pos < bytes.len() && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let st = pos;
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let len = pos - st;
            if len < 4 || len > 64 {
                continue;
            }
            if (a_first_mask & first_char_bit(bytes[st])) == 0 {
                continue;
            }
            let h = fnv1a64_lower(&bytes[st..pos]);
            if (a_bloom & (1u64 << (h & 63))) == 0 {
                continue;
            }
            for k in 0..a_len {
                if anchor_hashes[k] == h {
                    let bit = 1u32 << k;
                    if (seen_mask & bit) == 0 {
                        seen_mask |= bit;
                        a_df[k] += 1;
                        a_hits.push((line_idx as u32, k as u8));
                    }
                    break;
                }
            }
        }
    }

    let max_df = (n / 30).max(3) as u32;
    let n_f = n as f32;
    let mut a_idf = [0.0f32; MAX_ANCHOR_TERMS];
    for k in 0..a_len {
        let df = a_df[k];
        if df >= 2 && df <= max_df {
            let df_f = df as f32;
            a_idf[k] = anchor_weights[k] * (1.0 + (n_f - df_f + 0.5) / (df_f + 0.5)).ln().max(0.0);
        }
    }

    let mut hop2 = vec![0.0f32; n];
    let mut max_h2 = 0.0f32;
    for &(li, k_u8) in &a_hits {
        let w = a_idf[k_u8 as usize];
        if w > 0.0 {
            let i = li as usize;
            hop2[i] += w;
            if hop2[i] > max_h2 {
                max_h2 = hop2[i];
            }
        }
    }
    if max_h2 > 1e-6 {
        let inv = 1.0 / max_h2;
        for v in &mut hop2 {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    }
    hop2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exhaustive_query_guard_fail_closed() {
        let positives = [
            "review the whole file",
            "Please review this entire file carefully",
            "Read this file line by line",
            "Inspect line-by-line for subtle issues",
            "Show every line of the output",
            "Check every single line in the diff",
            "read the entire",
            "review the whole",
            "list all lines",
            "do not fold this output",
            "Give me an exact count of every handler in this file",
            "continue",
            "Continue.",
            "yes",
            "ok",
            "OK!",
            "looks good!",
            "继续",
            "请逐行审查这个文件",
        ];
        for p in positives {
            assert!(
                is_exhaustive_or_bare_query(p),
                "expected fail-closed true for {:?}",
                p
            );
        }
    }

    #[test]
    fn test_exhaustive_query_guard_no_false_positives() {
        let negatives = [
            "",
            "   ",
            "Fix parse_semver_prerelease empty prerelease handling",
            "Check all retry edge cases in src/client.rs",
            "Fix continue statement handling in loop_parser.py",
            "Verify full path normalization on Windows",
            "Bug: crash when \"every line\" has trailing CR",
            "Error message says `review the whole file` in parser test",
            "Why does user login hang forever without returning?",
            "Find where the liability cap and governing law are defined",
        ];
        for n in negatives {
            assert!(
                !is_exhaustive_or_bare_query(n),
                "unexpected false positive for {:?}",
                n
            );
        }
    }

    #[test]
    fn test_query_bm25_subident_sole_witness_and_2hop() {
        let mut lines: Vec<String> = (0..60)
            .map(|i| format!("fn helper_fn_{}() {{ let v = {}; v + 1 }}", i, i))
            .collect();
        lines[12] = "fn parseSemverPrerelease(raw: &str) -> Result<PrereleaseToken, Err> {".to_string();
        lines[13] = "    let state = InternalSemverCursor::new(raw);".to_string();
        lines[45] = "fn advance(cur: &mut InternalSemverCursor) -> Option<u8> {".to_string();

        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let q = CompiledQuery::build(
            Some("Fix semver prerelease parsing bug"),
            &[],
            Some("src/semver.rs"),
            None,
        );
        let scores = QueryScores::compute(&refs, &q);

        assert!(scores.has_rich_query);
        assert!(scores.query_found_count >= 2);

        assert!(
            scores.sub_bm25_norm[12] >= 0.9,
            "sub_bm25_norm[12] = {}",
            scores.sub_bm25_norm[12]
        );
        assert!(
            scores.sole_witness[12] > 0.5,
            "sole_witness[12] = {}",
            scores.sole_witness[12]
        );

        assert!(scores.bm25_norm[0] < 0.01);

        let mut lines2 = lines.clone();
        lines2[12] = "fn parseSemverPrerelease(cur: &mut InternalSemverCursor) {".to_string();
        let refs2: Vec<&str> = lines2.iter().map(|s| s.as_str()).collect();
        let scores2 = QueryScores::compute(&refs2, &q);
        assert!(
            scores2.hop2_norm[45] >= 0.5,
            "2-hop must rescue line 45 via InternalSemverCursor, got {}",
            scores2.hop2_norm[45]
        );
    }

    #[test]
    fn test_query_latency_under_budget_1k_lines() {
        let lines: Vec<String> = (0..1000)
            .map(|i| {
                if i == 742 {
                    "    pub fn process_worker_batch_742(ctx: &mut WorkerContext, items: &[BatchItem]) -> Result<usize, WorkerError> {".to_string()
                } else {
                    format!("    let item_{} = compute_regular_step(state, {});", i, i)
                }
            })
            .collect();
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let q = CompiledQuery::build(
            Some("Fix process_worker_batch_742 retry timeout when WorkerError occurs"),
            &[],
            Some("src/worker.rs"),
            None,
        );
        let mut best_us = u128::MAX;
        let mut last_scores = QueryScores::empty(0);
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            last_scores = QueryScores::compute(&refs, &q);
            let dt = t0.elapsed().as_micros();
            if dt < best_us {
                best_us = dt;
            }
        }
        assert!(last_scores.bm25_norm[742] > 0.8);
        #[cfg(not(debug_assertions))]
        assert!(
            best_us < 1500,
            "release 1K-line query scoring took {} us (expected < 1500 us under parallel test load)",
            best_us
        );
        let _ = best_us;
    }
}
