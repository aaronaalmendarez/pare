use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct U64IdHasher(u64);

impl Hasher for U64IdHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = fnv1a64(bytes);
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

pub type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<U64IdHasher>>;

pub(crate) fn heapsort_by<T, F: FnMut(&T, &T) -> std::cmp::Ordering>(arr: &mut [T], mut cmp: F) {
    let len = arr.len();
    if len <= 1 {
        return;
    }
    let sift = |a: &mut [T], mut root: usize, end: usize, cmp: &mut F| {
        loop {
            let left = 2 * root + 1;
            if left >= end {
                break;
            }
            let right = left + 1;
            let mut largest = root;
            if cmp(&a[largest], &a[left]) == std::cmp::Ordering::Less {
                largest = left;
            }
            if right < end && cmp(&a[largest], &a[right]) == std::cmp::Ordering::Less {
                largest = right;
            }
            if largest == root {
                break;
            }
            a.swap(root, largest);
            root = largest;
        }
    };
    for i in (0..len / 2).rev() {
        sift(arr, i, len, &mut cmp);
    }
    for end in (1..len).rev() {
        arr.swap(0, end);
        sift(arr, 0, end, &mut cmp);
    }
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub fn fnv1a64_lower(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub(crate) fn push_u64(buf: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = 20;
    loop {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }

    if let Ok(s) = std::str::from_utf8(&tmp[i..20]) {
        buf.push_str(s);
    }
}

#[inline]
pub(crate) fn push_usize(buf: &mut String, n: usize) {
    push_u64(buf, n as u64);
}

#[inline]
fn make_handle(n: u64) -> String {
    let mut s = String::with_capacity(12);
    s.push('h');
    push_u64(&mut s, n);
    s
}

pub fn state_root() -> PathBuf {
    if let Ok(dir) = std::env::var("PARE_STATE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    std::env::temp_dir().join("pare-state")
}

pub fn session_dir_for(session_id: &str) -> PathBuf {
    if let Ok(dir) = std::env::var("PARE_SESSION_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    state_root().join(sanitize_session_id(session_id))
}

pub fn sanitize_session_id(id: &str) -> String {
    let s: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if s.is_empty() {
        "default".to_string()
    } else {
        s
    }
}

#[inline]
pub fn format_marker(handle: &str, count: usize, detail: &str) -> String {
    let mut s = String::with_capacity(42 + handle.len() + detail.len());
    s.push_str("[... ");
    push_usize(&mut s, count);
    if detail.is_empty() {
        s.push_str(" lines folded | pare recall ");
    } else {
        s.push_str(" lines folded (");
        s.push_str(detail);
        s.push_str(") | pare recall ");
    }
    s.push_str(handle);
    s.push(']');
    s
}

pub fn sanitize_hint(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | ':' | '-' | '/' | ' ') {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

pub fn sanitize_summary_detail(raw: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || raw.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len().min(max_bytes));
    let mut prev_space = true;
    for b in raw.bytes() {
        let ok = b.is_ascii_alphanumeric()
            || matches!(b, b'_' | b'.' | b':' | b'-' | b'/' | b',' | b';' | b'+' | b'=' | b' ');
        if !ok {
            continue;
        }
        if b == b' ' {
            if prev_space {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        if out.len() >= max_bytes {
            if max_bytes >= 4 {
                while out.len() > max_bytes - 3 {
                    out.pop();
                }
                while out.ends_with(' ') || out.ends_with(',') || out.ends_with(';') {
                    out.pop();
                }
                out.push_str("...");
            }
            break;
        }
        out.push(b as char);
    }
    let trimmed = out.trim();
    if trimmed.len() == out.len() {
        out
    } else {
        trimmed.to_string()
    }
}

#[inline]
fn has_zero_count_prefix(low: &str, pos: usize) -> bool {
    let bytes = low.as_bytes();
    if pos >= 2 && bytes[pos - 1] == b' ' && bytes[pos - 2] == b'0' {
        let prev_ok = pos == 2 || !bytes[pos - 3].is_ascii_alphanumeric();
        if prev_ok {
            return true;
        }
    }
    if pos >= 3 && bytes[pos - 1] == b' ' && bytes[pos - 2] == b'o' && bytes[pos - 3] == b'n' {
        let prev_ok = pos == 3 || !bytes[pos - 4].is_ascii_alphanumeric();
        if prev_ok {
            return true;
        }
    }
    false
}

pub(crate) fn summarize_verified_log_span(stripped: &[&str], base_hint: &str) -> String {
    let mut non_blank = 0usize;
    let mut err_cnt = 0usize;
    let mut warn_cnt = 0usize;
    let mut info_cnt = 0usize;
    let mut pass_cnt = 0usize;
    let mut status200_cnt = 0usize;

    for &raw_line in stripped {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        non_blank += 1;

        let clean_owned;
        let t = if trimmed.as_bytes().contains(&0x1b) {
            clean_owned = crate::shield::clean_terminal_output(trimmed);
            clean_owned.trim()
        } else {
            trimmed
        };
        if t.is_empty() {
            continue;
        }

        let low = t.to_ascii_lowercase();
        let is_zero_err_line = low.contains("0 errors")
            || low.contains("0 failed")
            || low.contains("0 failures")
            || low.contains("err_count=0")
            || low.contains("errors=0")
            || low.contains("error_count=0")
            || low.contains("failed=0");
        let is_zero_warn_line = low.contains("0 warnings")
            || low.contains("warnings=0")
            || low.contains("warn_count=0");

        let is_err = if is_zero_err_line {
            low.contains("level=error")
                || low.contains("level=fatal")
                || low.contains("\"level\":\"error\"")
                || low.contains("\"level\":\"fatal\"")
                || low.contains("panic:")
                || low.contains("traceback")
                || low.contains("oomkilled")
                || low.contains("segfault")
        } else {
            let err_kw = low.contains("level=error")
                || low.contains("level=fatal")
                || low.contains("level=panic")
                || low.contains("\"level\":\"error\"")
                || low.contains("\"level\":\"fatal\"")
                || low.contains("\"level\":\"panic\"")
                || low.contains("[error]")
                || low.contains("[fatal]")
                || low.contains("[crit]")
                || low.contains(" error ")
                || low.contains(" fatal ")
                || low.contains(" crit ")
                || low.starts_with("error ")
                || low.starts_with("fatal ")
                || low.contains("fatal:")
                || low.contains("panic:")
                || low.contains("traceback (most recent")
                || low.contains("exception:")
                || low.contains("assertionerror")
                || low.contains("typeerror:")
                || low.contains("oomkilled")
                || low.contains("segfault")
                || low.contains("--- fail:")
                || low.contains("status=5")
                || low.contains("\"status\":5")
                || low.starts_with("failed ")
                || low.contains(" failed:");
            if err_kw {
                true
            } else if let Some(pos) = low.find("error:") {
                !has_zero_count_prefix(&low, pos)
            } else {
                false
            }
        };

        let is_warn = !is_err && !is_zero_warn_line && {
            if low.contains("level=warn")
                || low.contains("\"level\":\"warn\"")
                || low.contains("[warn]")
                || low.contains("[warning]")
                || low.contains(" warn ")
                || low.contains(" warning ")
                || low.starts_with("warn ")
                || low.starts_with("warning ")
                || low.contains("npm warn")
            {
                true
            } else if let Some(pos) = low.find("warning:") {
                !has_zero_count_prefix(&low, pos)
            } else {
                false
            }
        };

        if is_err {
            err_cnt += 1;
        } else if is_warn {
            warn_cnt += 1;
        }

        if low.contains(" info ")
            || low.contains("[info]")
            || low.contains("level=info")
            || low.contains("\"level\":\"info\"")
            || low.starts_with("info ")
        {
            info_cnt += 1;
        }
        if low.contains("passed")
            || low.contains("... ok")
            || low.contains("--- pass:")
            || low.contains("cached")
            || low.starts_with("ok ")
            || low.starts_with("ok\t")
        {
            pass_cnt += 1;
        }
        if low.contains("status=200")
            || low.contains("\"status\":200")
            || low.contains(" 200 ")
        {
            status200_cnt += 1;
        }
    }

    let hint = sanitize_summary_detail(base_hint, 28);
    if non_blank == 0 {
        return hint;
    }

    if err_cnt == 0 && warn_cnt == 0 {
        if info_cnt == non_blank && status200_cnt == non_blank {
            if hint.is_empty() {
                "0 errors/warnings; INFO 200".to_string()
            } else {
                sanitize_summary_detail(&format!("{}; 0 errors/warnings; INFO 200", hint), 64)
            }
        } else if info_cnt == non_blank {
            if hint.is_empty() {
                "0 errors/warnings; all INFO".to_string()
            } else {
                sanitize_summary_detail(&format!("{}; 0 errors/warnings; all INFO", hint), 64)
            }
        } else if hint == "passing tests" || (hint.is_empty() && pass_cnt == non_blank) {
            "passing tests; 0 errors/warnings".to_string()
        } else if !hint.is_empty() {
            sanitize_summary_detail(&format!("{}; 0 errors/warnings", hint), 64)
        } else {
            "0 errors/warnings".to_string()
        }
    } else if err_cnt == 0 && warn_cnt > 0 {
        if hint == "compiler warnings" {
            format!("{} compiler warnings", warn_cnt)
        } else if !hint.is_empty() {
            sanitize_summary_detail(&format!("{}; {} warnings", hint, warn_cnt), 64)
        } else {
            format!("{} warnings", warn_cnt)
        }
    } else if warn_cnt == 0 {
        if !hint.is_empty() {
            sanitize_summary_detail(&format!("{}; {} errors", hint, err_cnt), 64)
        } else {
            format!("{} errors", err_cnt)
        }
    } else if !hint.is_empty() {
        sanitize_summary_detail(
            &format!("{}; {} errors, {} warnings", hint, err_cnt, warn_cnt),
            64,
        )
    } else {
        format!("{} errors, {} warnings", err_cnt, warn_cnt)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FocusEntry {
    pub weight: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct SeenFile {
    pub turn: u64,
    pub hash: u64,
    pub start_line: usize,
    pub end_line: usize,
    pub line_count: usize,
    pub handle: String,
    pub was_folded: bool,
    pub focus_hash: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SessionStats {
    pub raw_bytes: u64,
    pub out_bytes: u64,
    pub calls: u64,
    pub recalls: u64,
}

#[derive(Debug, Clone)]
enum PendingBlob {
    Owned {
        handle: String,
        data: String,
    },
    Slice {
        handle: String,
        base_idx: usize,
        byte_off: usize,
        byte_len: usize,
    },
}

#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MetaStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

#[cfg(not(unix))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MetaStamp;

#[inline]
fn meta_stamp_from_metadata(m: &fs::Metadata) -> Option<MetaStamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(MetaStamp {
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            mtime_sec: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime_sec: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = m;
        None
    }
}

#[derive(Debug, Clone)]
pub struct Session {
    pub id: String,
    pub dir: PathBuf,
    pub next_handle: u64,
    pub turn: u64,

    pub focus: HashMap<String, FocusEntry>,

    pub path_focus: HashMap<String, f32>,

    pub seen_files: HashMap<String, SeenFile>,
    pub stats: SessionStats,

    def_focus: HashMap<String, f32>,
    pending_blobs: Vec<PendingBlob>,

    base_stats: SessionStats,

    dirty_seen_files: Vec<String>,

    loaded_meta_stamp: Option<MetaStamp>,
}

#[inline(always)]
fn first_char_bit(b: u8) -> u32 {
    let low = b.to_ascii_lowercase();
    if low.is_ascii_lowercase() {
        1u32 << (low - b'a')
    } else if low == b'_' {
        1u32 << 26
    } else {
        0
    }
}

pub struct DocFocus {
    terms: Vec<CompiledFocusTerm>,
    by_hash: FastU64Map<(usize, f32)>,
    exact_name_hashes: FastU64Map<f32>,
    path_hashes: FastU64Map<f32>,
    path_stem_hashes: FastU64Map<f32>,
    first_char_mask: u32,
    small_len: u8,
    small_keys: [(u64, u16, f32); 12],
    num_units: usize,
    is_block_mode: bool,
}

#[derive(Debug, Clone, Copy)]
struct CompiledFocusTerm {
    weight: f32,
    spec: f32,
    tier: u8,
    t2_bit: u8,
    df: u32,
    idf: f32,
    raw_idf: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LineFocusHit {
    pub score: f32,
    pub unfilt_score: f32,
    pub raw_hits: u16,
    pub has_rare_exact_t3: bool,
    pub has_rare_t2_or_t3: bool,
    pub rare_t2_mask: u32,
}

pub(crate) struct DocFocusScan {
    pub doc_focus: DocFocus,
    pub line_hits: Vec<LineFocusHit>,

    matches: Vec<(u16, u8)>,
    line_offsets: Vec<u32>,
}

impl DocFocusScan {

    pub(crate) fn build_block_view(&self, block_ranges: &[(usize, usize)]) -> (DocFocus, Vec<LineFocusHit>) {
        let m = block_ranges.len();
        let n_lines = self.line_hits.len();
        let mut terms = self.doc_focus.terms.clone();
        for t in &mut terms {
            t.df = 0;
            t.idf = 0.0;
            t.raw_idf = 0.0;
        }
        if !terms.is_empty() && m > 0 {
            let mut seen = [u16::MAX; 48];
            for &(s, e) in block_ranges {
                let mut seen_len = 0usize;
                let hi = e.min(n_lines);
                let lo = s.min(hi);
                for li in lo..hi {
                    let m0 = self.line_offsets[li] as usize;
                    let m1 = self.line_offsets[li + 1] as usize;
                    for &(tid, _) in &self.matches[m0..m1] {
                        if !seen[..seen_len].contains(&tid) {
                            if seen_len < seen.len() {
                                seen[seen_len] = tid;
                                seen_len += 1;
                            }
                            terms[tid as usize].df += 1;
                        }
                    }
                }
            }
            apply_block_idf(&mut terms, m);
        }

        let block_focus = DocFocus {
            terms,
            by_hash: self.doc_focus.by_hash.clone(),
            exact_name_hashes: self.doc_focus.exact_name_hashes.clone(),
            path_hashes: self.doc_focus.path_hashes.clone(),
            path_stem_hashes: self.doc_focus.path_stem_hashes.clone(),
            first_char_mask: self.doc_focus.first_char_mask,
            small_len: self.doc_focus.small_len,
            small_keys: self.doc_focus.small_keys,
            num_units: m,
            is_block_mode: true,
        };

        let mut block_line_hits = vec![LineFocusHit::default(); n_lines];
        if !block_focus.terms.is_empty() {
            let (rare_t3_df, rare_t2_df) = block_focus.rare_df_thresholds();
            for li in 0..n_lines {
                let m0 = self.line_offsets[li] as usize;
                let m1 = self.line_offsets[li + 1] as usize;
                if m0 == m1 {
                    continue;
                }
                let mut hit = LineFocusHit::default();
                for &(tid, flags) in &self.matches[m0..m1] {
                    let term = &block_focus.terms[tid as usize];
                    let is_full = (flags & 1) != 0;
                    let kind_mult = if (flags & 2) != 0 { 1.5f32 } else { 0.7f32 };
                    let mult = if is_full { kind_mult } else { kind_mult * 0.65 };
                    hit.unfilt_score += term.weight * term.spec * term.raw_idf * mult;
                    hit.raw_hits = hit.raw_hits.saturating_add(1);
                    if term.idf <= 0.0 {
                        continue;
                    }
                    hit.score += term.weight * term.spec * term.idf * mult;
                    if is_full && kind_mult >= 1.2 && term.tier == 3 && term.df <= rare_t3_df {
                        hit.has_rare_exact_t3 = true;
                    }
                    if term.tier >= 2 && term.df <= rare_t2_df && term.idf >= 0.8 {
                        hit.has_rare_t2_or_t3 = true;
                        if term.tier == 2 && term.t2_bit < 32 {
                            hit.rare_t2_mask |= 1u32 << term.t2_bit;
                        }
                    }
                }
                block_line_hits[li] = hit;
            }
        }

        (block_focus, block_line_hits)
    }
}

impl DocFocus {
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.exact_name_hashes.is_empty()
    }

    #[inline]
    pub fn richness_count(&self) -> usize {
        self.terms.len() + self.path_hashes.len()
    }

    #[inline(always)]
    fn lookup_hash(&self, h: u64) -> Option<(usize, f32)> {
        if self.small_len <= 12 {
            let slice = &self.small_keys[..self.small_len as usize];
            for &(k, tidx, mult) in slice {
                if k == h {
                    return Some((tidx as usize, mult));
                }
            }
            None
        } else {
            self.by_hash.get(&h).copied()
        }
    }

    #[inline(always)]
    fn rare_df_thresholds(&self) -> (u32, u32) {
        if self.is_block_mode && self.num_units >= 5 {
            (
                2u32.max((self.num_units / 6) as u32).min(5),
                2u32.max((self.num_units / 8) as u32).min(4),
            )
        } else {
            (
                3u32.max((self.num_units / 8) as u32),
                3u32.max((self.num_units / 6) as u32),
            )
        }
    }

    #[inline]
    pub fn has_exact_def_name(&self, name_hash_lower: u64) -> bool {
        self.exact_name_hashes.contains_key(&name_hash_lower)
    }

    pub fn find_match_byte_offsets(&self, text: &str, max_hits: usize) -> Vec<(usize, usize)> {
        let mut hits = Vec::new();
        if self.is_empty() || max_hits == 0 {
            return hits;
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut lower_buf = [0u8; 64];
        while i < n && hits.len() < max_hits {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let len = i - start;
                if (2..=64).contains(&len) {
                    for (k, &b) in bytes[start..i].iter().enumerate() {
                        lower_buf[k] = b.to_ascii_lowercase();
                    }
                    let h = fnv1a64(&lower_buf[..len]);
                    let matched = self.exact_name_hashes.contains_key(&h)
                        || self
                            .lookup_hash(h)
                            .map_or(false, |(tidx, _)| self.terms[tidx].tier >= 2);
                    if matched {
                        hits.push((start, i));
                    }
                }
            } else {
                i += 1;
            }
        }
        hits
    }

    pub fn has_path_stem_match(&self, line: &str) -> bool {
        if self.path_stem_hashes.is_empty() {
            return false;
        }
        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        let mut lower_buf = [0u8; 64];
        while i < n {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let len = i - start;
                if (3..=64).contains(&len) {
                    for (k, &b) in bytes[start..i].iter().enumerate() {
                        lower_buf[k] = b.to_ascii_lowercase();
                    }
                    let h = fnv1a64(&lower_buf[..len]);
                    if self.path_stem_hashes.contains_key(&h) {
                        return true;
                    }
                }
            } else {
                i += 1;
            }
        }
        false
    }

    pub fn score_text(&self, text: &str) -> LineFocusHit {
        if self.terms.is_empty() {
            return LineFocusHit::default();
        }
        let mut seen = [u16::MAX; 32];
        let mut seen_len = 0usize;
        let mut hit = LineFocusHit::default();
        let (rare_t3_df, rare_t2_df) = self.rare_df_thresholds();

        for_each_ident_hash_filtered(text, self.first_char_mask, |h, is_full| {
            if let Some((tidx, kind_mult)) = self.lookup_hash(h) {
                let tid = tidx as u16;
                if seen[..seen_len].contains(&tid) {
                    return;
                }
                if seen_len < seen.len() {
                    seen[seen_len] = tid;
                    seen_len += 1;
                }
                let term = &self.terms[tidx];
                let m = if is_full { kind_mult } else { kind_mult * 0.65 };
                hit.unfilt_score += term.weight * term.spec * term.raw_idf * m;
                hit.raw_hits = hit.raw_hits.saturating_add(1);
                if term.idf <= 0.0 {
                    return;
                }
                hit.score += term.weight * term.spec * term.idf * m;
                if is_full && kind_mult >= 1.2 && term.tier == 3 && term.df <= rare_t3_df {
                    hit.has_rare_exact_t3 = true;
                }

                if term.tier >= 2 && term.df <= rare_t2_df && term.idf >= 0.8 {
                    hit.has_rare_t2_or_t3 = true;
                    if term.tier == 2 && term.t2_bit < 32 {
                        hit.rare_t2_mask |= 1u32 << term.t2_bit;
                    }
                }
            }
        });

        hit
    }

    pub fn score_path(&self, path: &str) -> f32 {
        let mut score = 0.0f32;
        if !self.path_hashes.is_empty() {
            let p_trim = path.trim();
            let needs_norm =
                p_trim.starts_with("./") || p_trim.contains('\\') || p_trim.contains("//");
            let norm_owned;
            let p = if needs_norm {
                norm_owned = normalize_file_key(p_trim);
                norm_owned.as_str()
            } else {
                p_trim
            };
            let full_h = fnv1a64_lower(p.as_bytes());
            if let Some(&w) = self.path_hashes.get(&full_h) {
                score += w * 3.0;
            }
            if let Some(fname) = p.rsplit('/').next() {
                if !fname.is_empty() {
                    let fh = fnv1a64_lower(fname.as_bytes());
                    if let Some(&w) = self.path_hashes.get(&fh) {
                        score += w * 2.5;
                    }
                    let stem = fname.split('.').next().unwrap_or(fname);
                    let sh = fnv1a64_lower(stem.as_bytes());
                    if let Some(&w) = self.path_hashes.get(&sh) {
                        score += w * 2.0;
                    }
                }
            }
        }
        score += self.score_text(path).score * 0.4;
        score
    }
}

fn apply_line_idf(terms: &mut [CompiledFocusTerm], m: usize) {
    let mf = m as f32;
    for term in terms {
        term.raw_idf = ((mf + 2.0) / (term.df as f32 + 1.0)).ln().clamp(0.25, 4.0);
        if m >= 8 && (term.df as f32) / mf > 0.45 {
            term.idf = 0.0;
        } else if m < 8 {
            let raw_idf = ((mf + 2.0) / (term.df as f32 + 1.0)).ln();
            term.idf = if term.tier == 3 {
                raw_idf.max(0.5)
            } else {
                raw_idf.max(0.15)
            };
        } else {
            term.idf = ((mf + 1.0) / (term.df as f32 + 1.0)).ln().min(4.0).max(0.0);
        }
    }
}

fn apply_block_idf(terms: &mut [CompiledFocusTerm], m: usize) {
    let mf = m as f32;
    for term in terms {
        term.raw_idf = ((mf + 2.0) / (term.df as f32 + 1.0)).ln().clamp(0.25, 4.0);
        if m >= 5 && (term.df as f32) / mf > 0.38 {
            term.idf = 0.0;
        } else if m < 5 {
            let raw_idf = ((mf + 2.0) / (term.df as f32 + 1.0)).ln();
            term.idf = if term.tier == 3 {
                raw_idf.max(0.5)
            } else {
                raw_idf.max(0.15)
            };
        } else {
            term.idf = ((mf + 1.0) / (term.df as f32 + 1.0)).ln().min(4.0).max(0.0);
        }
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Some(s)
    }
    fn read_u8(&mut self) -> Option<u8> {
        Some(self.read_bytes(1)?[0])
    }
    fn read_u16(&mut self) -> Option<u16> {
        let b = self.read_bytes(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&mut self) -> Option<u32> {
        let b = self.read_bytes(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&mut self) -> Option<u64> {
        let b = self.read_bytes(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_f32(&mut self) -> Option<f32> {
        let b = self.read_bytes(4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_str_u8(&mut self) -> Option<String> {
        let len = self.read_u8()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b).ok().map(|s| s.to_string())
    }
    fn read_str_u16(&mut self) -> Option<String> {
        let len = self.read_u16()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b).ok().map(|s| s.to_string())
    }
}

fn write_str_u8(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let mut len = bytes.len().min(255);
    while len > 0 && !s.is_char_boundary(len) {
        len -= 1;
    }
    buf.push(len as u8);
    buf.extend_from_slice(&bytes[..len]);
}

fn write_str_u16(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let mut len = bytes.len().min(u16::MAX as usize);
    while len > 0 && !s.is_char_boundary(len) {
        len -= 1;
    }
    buf.extend_from_slice(&(len as u16).to_le_bytes());
    buf.extend_from_slice(&bytes[..len]);
}

struct DirLock {
    path: PathBuf,
    acquired: bool,
}

impl DirLock {
    fn acquire(dir: &Path) -> Self {
        let path = dir.join("meta.lock");
        let mut created_dir = false;
        for _ in 0..400 {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => return DirLock { path, acquired: true },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !created_dir => {
                    let _ = create_dir_private(dir);
                    created_dir = true;
                    continue;
                }
                Err(_) => {
                    if let Ok(meta) = fs::metadata(&path) {
                        if let Ok(mod_t) = meta.modified() {
                            if mod_t
                                .elapsed()
                                .map(|d| d > std::time::Duration::from_secs(5))
                                .unwrap_or(false)
                            {
                                let _ = fs::remove_file(&path);
                                continue;
                            }
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
        }
        DirLock {
            path,
            acquired: false,
        }
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        if self.acquired {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Session {
    #[cfg(test)]
    pub(crate) fn new_for_test(dir: PathBuf) -> Self {
        Session {
            id: "test".to_string(),
            dir,
            next_handle: 1,
            turn: 1,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats::default(),
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        }
    }

    fn empty_in_dir(id: String, dir: PathBuf) -> Self {
        Session {
            id,
            dir,
            next_handle: 1,
            turn: 0,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats::default(),
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        }
    }

    pub fn load(session_id: &str) -> Self {
        let id = sanitize_session_id(session_id);
        let dir = session_dir_for(&id);
        Self::load_from_dir(id, dir)
    }

    fn load_from_dir(id: String, dir: PathBuf) -> Self {
        let mut sess = Self::empty_in_dir(id, dir.clone());
        let meta_path = dir.join("meta.bin");
        if let Ok(mut f) = fs::File::open(&meta_path) {
            let meta = f.metadata().ok();
            let cap = meta
                .as_ref()
                .map(|m| (m.len() as usize).min(65536).saturating_add(1))
                .unwrap_or(512);
            let mut bytes = Vec::with_capacity(cap);
            if f.read_to_end(&mut bytes).is_ok() && sess.decode_pmb1(&bytes).is_some() {
                sess.loaded_meta_stamp = meta.as_ref().and_then(meta_stamp_from_metadata);
            }
        }
        sess.base_stats = sess.stats.clone();
        sess
    }

    fn decode_pmb1(&mut self, bytes: &[u8]) -> Option<()> {
        let mut r = BinReader::new(bytes);
        if r.read_bytes(4)? != b"PMB1" {
            return None;
        }
        self.next_handle = r.read_u64()?;
        self.turn = r.read_u64()?;
        self.stats.raw_bytes = r.read_u64()?;
        self.stats.out_bytes = r.read_u64()?;
        self.stats.calls = r.read_u64()?;
        self.stats.recalls = r.read_u64()?;

        let f_cnt = r.read_u16()? as usize;
        self.focus.reserve(f_cnt);
        for _ in 0..f_cnt {
            let key = r.read_str_u8()?;
            let weight = r.read_f32()?;
            let tier = r.read_u8()?;
            if weight > 0.05 {
                self.focus.insert(key, FocusEntry { weight, tier });
            }
        }

        let pf_cnt = r.read_u16()? as usize;
        self.path_focus.reserve(pf_cnt);
        for _ in 0..pf_cnt {
            let key = r.read_str_u16()?;
            let weight = r.read_f32()?;
            if weight > 0.05 {
                self.path_focus.insert(key, weight);
            }
        }

        let sf_cnt = r.read_u16()? as usize;
        self.seen_files.reserve(sf_cnt);
        for _ in 0..sf_cnt {
            let key = r.read_str_u16()?;
            let turn = r.read_u64()?;
            let hash = r.read_u64()?;
            let start_line = r.read_u32()? as usize;
            let end_line = r.read_u32()? as usize;
            let line_count = r.read_u32()? as usize;
            let handle = r.read_str_u8()?;
            let was_folded = r.read_u8()? != 0;
            let focus_hash = r.read_u64()?;
            self.seen_files.insert(
                key,
                SeenFile {
                    turn,
                    hash,
                    start_line,
                    end_line,
                    line_count,
                    handle,
                    was_folded,
                    focus_hash,
                },
            );
        }

        if r.pos < bytes.len() {
            let df_cnt = r.read_u16()? as usize;
            self.def_focus.reserve(df_cnt);
            for _ in 0..df_cnt {
                let key = r.read_str_u8()?;
                let weight = r.read_f32()?;
                if weight > 0.05 {
                    self.def_focus.insert(key, weight);
                }
            }
        }
        Some(())
    }

    fn encode_pmb1(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(2048);
        buf.extend_from_slice(b"PMB1");
        buf.extend_from_slice(&self.next_handle.to_le_bytes());
        buf.extend_from_slice(&self.turn.to_le_bytes());
        buf.extend_from_slice(&self.stats.raw_bytes.to_le_bytes());
        buf.extend_from_slice(&self.stats.out_bytes.to_le_bytes());
        buf.extend_from_slice(&self.stats.calls.to_le_bytes());
        buf.extend_from_slice(&self.stats.recalls.to_le_bytes());

        let mut fvec: Vec<(&String, &FocusEntry)> = self
            .focus
            .iter()
            .filter(|(_, v)| v.weight > 0.05)
            .collect();
        heapsort_by(&mut fvec, |a, b| {
            let sa = a.1.weight * tier_spec(a.1.tier);
            let sb = b.1.weight * tier_spec(b.1.tier);
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let f_keep = fvec.len().min(120);
        buf.extend_from_slice(&(f_keep as u16).to_le_bytes());
        for (k, v) in fvec.into_iter().take(f_keep) {
            write_str_u8(&mut buf, k);
            buf.extend_from_slice(&v.weight.to_le_bytes());
            buf.push(v.tier);
        }

        let mut pfvec: Vec<(&String, f32)> = self
            .path_focus
            .iter()
            .filter(|(_, &v)| v > 0.05)
            .map(|(k, &v)| (k, v))
            .collect();
        heapsort_by(&mut pfvec, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let pf_keep = pfvec.len().min(60);
        buf.extend_from_slice(&(pf_keep as u16).to_le_bytes());
        for (k, v) in pfvec.into_iter().take(pf_keep) {
            write_str_u16(&mut buf, k);
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let sf_keep = self.seen_files.len().min(u16::MAX as usize);
        buf.extend_from_slice(&(sf_keep as u16).to_le_bytes());
        for (k, sf) in self.seen_files.iter().take(sf_keep) {
            write_str_u16(&mut buf, k);
            buf.extend_from_slice(&sf.turn.to_le_bytes());
            buf.extend_from_slice(&sf.hash.to_le_bytes());
            buf.extend_from_slice(&(sf.start_line as u32).to_le_bytes());
            buf.extend_from_slice(&(sf.end_line as u32).to_le_bytes());
            buf.extend_from_slice(&(sf.line_count as u32).to_le_bytes());
            write_str_u8(&mut buf, &sf.handle);
            buf.push(if sf.was_folded { 1 } else { 0 });
            buf.extend_from_slice(&sf.focus_hash.to_le_bytes());
        }

        let mut dfvec: Vec<(&String, f32)> = self
            .def_focus
            .iter()
            .filter(|(_, &v)| v > 0.05)
            .map(|(k, &v)| (k, v))
            .collect();
        heapsort_by(&mut dfvec, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let df_keep = dfvec.len().min(32);
        buf.extend_from_slice(&(df_keep as u16).to_le_bytes());
        for (k, v) in dfvec.into_iter().take(df_keep) {
            write_str_u8(&mut buf, k);
            buf.extend_from_slice(&v.to_le_bytes());
        }

        buf
    }

    pub fn save(&mut self) {
        let _lock = DirLock::acquire(&self.dir);
        if !self.pending_blobs.is_empty() {
            let dat_path = self.dir.join("blobs.dat");
            let idx_path = self.dir.join("blobs.idx");
            let open_dat = || OpenOptions::new().create(true).append(true).open(&dat_path);
            let dat_res = open_dat().or_else(|_| {
                let _ = create_dir_private(&self.dir);
                open_dat()
            });
            if let Ok(mut dat) = dat_res {
                let mut offset = dat.seek(SeekFrom::End(0)).unwrap_or(0);
                let mut owned_nonempty_count = 0usize;
                let mut single_owned_idx = 0usize;
                let mut total_bytes = 0usize;
                let mut has_slices = false;
                for (i, pb) in self.pending_blobs.iter().enumerate() {
                    match pb {
                        PendingBlob::Owned { data, .. } => {
                            if !data.is_empty() {
                                owned_nonempty_count += 1;
                                single_owned_idx = i;
                                total_bytes += data.len();
                            }
                        }
                        PendingBlob::Slice { .. } => {
                            has_slices = true;
                        }
                    }
                }
                let mut dat_buf = if owned_nonempty_count > 1 {
                    Vec::with_capacity(total_bytes)
                } else {
                    Vec::new()
                };
                let mut idx_buf = String::with_capacity(self.pending_blobs.len() * 24);
                let mut owned_offsets: Vec<Option<(u64, usize)>> = if has_slices {
                    vec![None; self.pending_blobs.len()]
                } else {
                    Vec::new()
                };

                for (i, pb) in self.pending_blobs.iter().enumerate() {
                    if let PendingBlob::Owned { handle, data } = pb {
                        let bytes = data.as_bytes();
                        if has_slices {
                            owned_offsets[i] = Some((offset, bytes.len()));
                        }
                        if owned_nonempty_count > 1 {
                            dat_buf.extend_from_slice(bytes);
                        }
                        if !handle.is_empty() {
                            idx_buf.push_str(handle);
                            idx_buf.push('\t');
                            push_u64(&mut idx_buf, offset);
                            idx_buf.push('\t');
                            push_usize(&mut idx_buf, bytes.len());
                            idx_buf.push('\n');
                        }
                        offset += bytes.len() as u64;
                    }
                }

                if has_slices {
                    for pb in &self.pending_blobs {
                        if let PendingBlob::Slice {
                            handle,
                            base_idx,
                            byte_off,
                            byte_len,
                        } = pb
                        {
                            if let Some(Some((base_off, base_len))) = owned_offsets.get(*base_idx) {
                                if byte_off.saturating_add(*byte_len) <= *base_len
                                    && !handle.is_empty()
                                {
                                    idx_buf.push_str(handle);
                                    idx_buf.push('\t');
                                    push_u64(&mut idx_buf, *base_off + *byte_off as u64);
                                    idx_buf.push('\t');
                                    push_usize(&mut idx_buf, *byte_len);
                                    idx_buf.push('\n');
                                }
                            }
                        }
                    }
                }

                if !idx_buf.is_empty() {
                    let write_ok = if owned_nonempty_count == 0 {
                        true
                    } else if owned_nonempty_count == 1 {
                        if let PendingBlob::Owned { data, .. } =
                            &self.pending_blobs[single_owned_idx]
                        {
                            dat.write_all(data.as_bytes()).is_ok()
                        } else {
                            false
                        }
                    } else {
                        dat.write_all(&dat_buf).is_ok()
                    };
                    if write_ok {
                        if let Ok(mut idxf) =
                            OpenOptions::new().create(true).append(true).open(&idx_path)
                        {
                            let _ = idxf.write_all(idx_buf.as_bytes());
                        }
                    }
                }
                self.pending_blobs.clear();
            } else {
                self.pending_blobs.clear();
            }
        }

        let meta_path = self.dir.join("meta.bin");

        let need_disk_merge = match fs::metadata(&meta_path) {
            Ok(m) => {
                let disk_stamp = meta_stamp_from_metadata(&m);
                !(self.loaded_meta_stamp.is_some() && disk_stamp == self.loaded_meta_stamp)
            }
            Err(_) => false,
        };
        if need_disk_merge {
            if let Ok(disk_bytes) = fs::read(&meta_path) {
                let mut disk = Self::empty_in_dir(self.id.clone(), self.dir.clone());
                if disk.decode_pmb1(&disk_bytes).is_some() {
                    disk.next_handle = disk.next_handle.max(self.next_handle);
                    disk.turn = disk.turn.max(self.turn);
                    disk.stats.raw_bytes = disk.stats.raw_bytes.saturating_add(
                        self.stats
                            .raw_bytes
                            .saturating_sub(self.base_stats.raw_bytes),
                    );
                    disk.stats.out_bytes = disk.stats.out_bytes.saturating_add(
                        self.stats
                            .out_bytes
                            .saturating_sub(self.base_stats.out_bytes),
                    );
                    disk.stats.calls = disk
                        .stats
                        .calls
                        .saturating_add(self.stats.calls.saturating_sub(self.base_stats.calls));
                    disk.stats.recalls = disk.stats.recalls.saturating_add(
                        self.stats.recalls.saturating_sub(self.base_stats.recalls),
                    );
                    for key in &self.dirty_seen_files {
                        if let Some(sf) = self.seen_files.get(key) {
                            disk.seen_files.insert(key.clone(), sf.clone());
                        }
                    }
                    for (k, v) in &self.focus {
                        disk.focus
                            .entry(k.clone())
                            .and_modify(|e| {
                                if v.weight > e.weight {
                                    e.weight = v.weight;
                                }
                                if v.tier > e.tier {
                                    e.tier = v.tier;
                                }
                            })
                            .or_insert(*v);
                    }
                    for (k, &w) in &self.path_focus {
                        disk.path_focus
                            .entry(k.clone())
                            .and_modify(|e| {
                                if w > *e {
                                    *e = w;
                                }
                            })
                            .or_insert(w);
                    }
                    for (k, &w) in &self.def_focus {
                        disk.def_focus
                            .entry(k.clone())
                            .and_modify(|e| {
                                if w > *e {
                                    *e = w;
                                }
                            })
                            .or_insert(w);
                    }
                    self.next_handle = disk.next_handle;
                    self.turn = disk.turn;
                    self.stats = disk.stats;
                    self.seen_files = disk.seen_files;
                    self.focus = disk.focus;
                    self.path_focus = disk.path_focus;
                    self.def_focus = disk.def_focus;
                }
            }
        }

        let buf = self.encode_pmb1();
        let tmp_path = self.dir.join(format!("meta.bin.{}.tmp", std::process::id()));
        if fs::write(&tmp_path, &buf).is_err() {
            let _ = create_dir_private(&self.dir);
            let _ = fs::write(&tmp_path, &buf);
        }
        if fs::rename(&tmp_path, &meta_path).is_err() {
            let _ = fs::write(&meta_path, &buf);
            let _ = fs::remove_file(&tmp_path);
        }
        self.base_stats = self.stats.clone();
        self.dirty_seen_files.clear();
        self.loaded_meta_stamp = None;
    }

    pub fn advance_turn(&mut self) {
        self.turn += 1;
        for v in self.focus.values_mut() {
            v.weight *= 0.85;
        }
        self.focus.retain(|_, v| v.weight > 0.15);
        for v in self.path_focus.values_mut() {
            *v *= 0.86;
        }
        self.path_focus.retain(|_, v| *v > 0.15);
        for v in self.def_focus.values_mut() {
            *v *= 0.83;
        }
        self.def_focus.retain(|_, v| *v > 0.15);
    }

    pub fn boost_focus_from_text(&mut self, text: &str, boost: f32) {

        for raw_word in text.split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '`')
        }) {
            let w = raw_word.trim_matches(|c: char| matches!(c, ':' | '.' | ','));
            if w.len() < 3 {
                continue;
            }
            if is_path_like(w) {
                let norm = normalize_file_key(w).to_ascii_lowercase();
                let entry = self.path_focus.entry(norm).or_insert(0.0);
                *entry = (*entry + boost).min(5.0);
                if let Some(fname) = w.rsplit(['/', '\\']).next() {
                    let fl = fname.to_ascii_lowercase();
                    let fe = self.path_focus.entry(fl.clone()).or_insert(0.0);
                    *fe = (*fe + boost).min(5.0);
                    let stem = fl.split('.').next().unwrap_or(&fl);
                    if stem.len() >= 4 && !is_generic_filename_stem(stem) {
                        let se = self.path_focus.entry(stem.to_string()).or_insert(0.0);
                        *se = (*se + boost * 0.8).min(5.0);
                    }
                }
                continue;
            }

            extract_classified_idents(
                w,
                |tok, tier, mult| {
                    let entry = self
                        .focus
                        .entry(tok)
                        .or_insert(FocusEntry { weight: 0.0, tier });
                    entry.weight = (entry.weight + boost * mult).min(5.0);
                    if tier > entry.tier {
                        entry.tier = tier;
                    }
                },
                |def_tok| {
                    let entry = self.def_focus.entry(def_tok).or_insert(0.0);
                    *entry = (*entry + boost).min(5.0);
                },
            );
        }
    }

    pub fn boost_focus_terms(&mut self, terms: &[String], boost: f32) {
        for raw in terms {
            self.boost_focus_from_text(raw, boost);
        }
    }

    fn compile_focus_tables(
        &self,
    ) -> (
        Vec<CompiledFocusTerm>,
        FastU64Map<(usize, f32)>,
        u32,
        u8,
        [(u64, u16, f32); 12],
        FastU64Map<f32>,
        FastU64Map<f32>,
        FastU64Map<f32>,
    ) {

        let mut focus_items: Vec<(&String, &FocusEntry)> = self.focus.iter().collect();
        if focus_items.len() > 128 || focus_items.iter().filter(|(_, e)| e.tier == 2).count() > 32 {
            heapsort_by(&mut focus_items, |a, b| {
                let sa = a.1.weight * tier_spec(a.1.tier);
                let sb = b.1.weight * tier_spec(b.1.tier);
                sb.partial_cmp(&sa)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(b.0))
            });
        }

        let cap = focus_items.len().min(128);
        let mut terms: Vec<CompiledFocusTerm> = Vec::with_capacity(cap);
        let mut by_hash: FastU64Map<(usize, f32)> =
            FastU64Map::with_capacity_and_hasher(cap * 2, Default::default());
        let mut first_char_mask = 0u32;
        let mut next_t2_bit = 0u8;

        for (tok, entry) in focus_items.into_iter().take(128) {
            let tidx = terms.len();
            let t2_bit = if entry.tier == 2 && next_t2_bit < 32 {
                let b = next_t2_bit;
                next_t2_bit += 1;
                b
            } else {
                255
            };
            terms.push(CompiledFocusTerm {
                weight: entry.weight,
                spec: tier_spec(entry.tier),
                tier: entry.tier,
                t2_bit,
                df: 0,
                idf: 0.0,
                raw_idf: 0.0,
            });
            if let Some(&fb) = tok.as_bytes().first() {
                first_char_mask |= first_char_bit(fb);
            }
            let h = fnv1a64(tok.as_bytes());
            by_hash.insert(h, (tidx, 1.5));

            if entry.tier >= 2 {
                if let Some(stem) = light_stem(tok) {
                    if stem != tok.as_str() {
                        if let Some(&fb) = stem.as_bytes().first() {
                            first_char_mask |= first_char_bit(fb);
                        }
                        let sh = fnv1a64(stem.as_bytes());
                        by_hash.entry(sh).or_insert((tidx, 0.7));
                    }
                }
            }
        }

        let mut small_keys = [(0u64, 0u16, 0.0f32); 12];
        let small_len = if by_hash.len() <= 12 {
            for (idx, (&h, &(tidx, mult))) in by_hash.iter().enumerate() {
                small_keys[idx] = (h, tidx as u16, mult);
            }
            by_hash.len() as u8
        } else {
            255u8
        };

        let mut exact_name_hashes: FastU64Map<f32> =
            FastU64Map::with_capacity_and_hasher(self.def_focus.len() + cap, Default::default());
        for (k, &w) in &self.def_focus {
            if w > 0.38 {
                exact_name_hashes.insert(fnv1a64(k.as_bytes()), w);
            }
        }
        for (k, entry) in &self.focus {
            if entry.weight > 0.38 && entry.tier >= 2 {
                exact_name_hashes
                    .entry(fnv1a64(k.as_bytes()))
                    .or_insert(entry.weight);
            }
        }

        let mut path_hashes: FastU64Map<f32> =
            FastU64Map::with_capacity_and_hasher(self.path_focus.len(), Default::default());
        let mut path_stem_hashes: FastU64Map<f32> =
            FastU64Map::with_capacity_and_hasher(self.path_focus.len(), Default::default());
        for (k, &w) in &self.path_focus {
            path_hashes.insert(fnv1a64(k.as_bytes()), w);
            let fname = k.rsplit(['/', '\\']).next().unwrap_or(k.as_str());
            let stem = fname.split('.').next().unwrap_or(fname);
            if stem.len() >= 3
                && !matches!(
                    stem,
                    "mod" | "lib" | "main" | "index" | "init" | "__init__" | "test" | "tests"
                )
            {
                path_stem_hashes
                    .entry(fnv1a64(stem.as_bytes()))
                    .or_insert(w);
            }
        }

        (
            terms,
            by_hash,
            first_char_mask,
            small_len,
            small_keys,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
        )
    }

    pub(crate) fn scan_doc_focus(&self, lines: &[&str]) -> DocFocusScan {
        let m = lines.len();
        let (
            mut terms,
            by_hash,
            first_char_mask,
            small_len,
            small_keys,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
        ) = self.compile_focus_tables();

        let mut line_offsets = Vec::with_capacity(m + 1);
        let mut matches: Vec<(u16, u8)> = Vec::new();
        line_offsets.push(0);

        if !terms.is_empty() && m > 0 {
            let mut seen_idx = [u16::MAX; 32];
            let mut seen_flags = [0u8; 32];
            for &unit in lines {
                let mut seen_len = 0usize;
                for_each_ident_hash_filtered(unit, first_char_mask, |h, is_full| {
                    let found = if small_len <= 12 {
                        let mut res = None;
                        for &(k, tidx, mult) in &small_keys[..small_len as usize] {
                            if k == h {
                                res = Some((tidx as usize, mult));
                                break;
                            }
                        }
                        res
                    } else {
                        by_hash.get(&h).copied()
                    };
                    if let Some((tidx, kind_mult)) = found {
                        let tid = tidx as u16;
                        let flags = (if is_full { 1u8 } else { 0u8 })
                            | (if kind_mult >= 1.2 { 2u8 } else { 0u8 });
                        if let Some(pos) = seen_idx[..seen_len].iter().position(|&x| x == tid) {

                            if flags > seen_flags[pos] {
                                seen_flags[pos] = flags;
                            }
                        } else {
                            if seen_len < seen_idx.len() {
                                seen_idx[seen_len] = tid;
                                seen_flags[seen_len] = flags;
                                seen_len += 1;
                            }
                            terms[tidx].df += 1;
                        }
                    }
                });
                for k in 0..seen_len {
                    matches.push((seen_idx[k], seen_flags[k]));
                }
                line_offsets.push(matches.len() as u32);
            }
            apply_line_idf(&mut terms, m);
        } else {
            line_offsets.resize(m + 1, 0);
        }

        let doc_focus = DocFocus {
            terms,
            by_hash,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
            first_char_mask,
            small_len,
            small_keys,
            num_units: m,
            is_block_mode: false,
        };

        let mut line_hits = vec![LineFocusHit::default(); m];
        if !doc_focus.terms.is_empty() {
            let (rare_t3_df, rare_t2_df) = doc_focus.rare_df_thresholds();
            for li in 0..m {
                let m0 = line_offsets[li] as usize;
                let m1 = line_offsets[li + 1] as usize;
                if m0 == m1 {
                    continue;
                }
                let mut hit = LineFocusHit::default();
                for &(tid, flags) in &matches[m0..m1] {
                    let term = &doc_focus.terms[tid as usize];
                    let is_full = (flags & 1) != 0;
                    let kind_mult = if (flags & 2) != 0 { 1.5f32 } else { 0.7f32 };
                    let mult = if is_full { kind_mult } else { kind_mult * 0.65 };
                    hit.unfilt_score += term.weight * term.spec * term.raw_idf * mult;
                    hit.raw_hits = hit.raw_hits.saturating_add(1);
                    if term.idf <= 0.0 {
                        continue;
                    }
                    hit.score += term.weight * term.spec * term.idf * mult;
                    if is_full && kind_mult >= 1.2 && term.tier == 3 && term.df <= rare_t3_df {
                        hit.has_rare_exact_t3 = true;
                    }
                    if term.tier >= 2 && term.df <= rare_t2_df && term.idf >= 0.8 {
                        hit.has_rare_t2_or_t3 = true;
                        if term.tier == 2 && term.t2_bit < 32 {
                            hit.rare_t2_mask |= 1u32 << term.t2_bit;
                        }
                    }
                }
                line_hits[li] = hit;
            }
        }

        DocFocusScan {
            doc_focus,
            line_hits,
            matches,
            line_offsets,
        }
    }

    pub fn build_doc_focus(&self, units: &[&str]) -> DocFocus {
        let m = units.len();
        let (
            mut terms,
            by_hash,
            first_char_mask,
            small_len,
            small_keys,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
        ) = self.compile_focus_tables();

        if !terms.is_empty() && m > 0 {
            let mut seen = [u16::MAX; 32];
            for &unit in units {
                let mut seen_len = 0usize;
                for_each_ident_hash_filtered(unit, first_char_mask, |h, _is_full| {
                    let tidx_opt = if small_len <= 12 {
                        small_keys[..small_len as usize]
                            .iter()
                            .find(|&&(k, _, _)| k == h)
                            .map(|&(_, t, _)| t as usize)
                    } else {
                        by_hash.get(&h).map(|&(t, _)| t)
                    };
                    if let Some(tidx) = tidx_opt {
                        let tid = tidx as u16;
                        if !seen[..seen_len].contains(&tid) {
                            if seen_len < seen.len() {
                                seen[seen_len] = tid;
                                seen_len += 1;
                            }
                            terms[tidx].df += 1;
                        }
                    }
                });
            }
            apply_line_idf(&mut terms, m);
        }

        DocFocus {
            terms,
            by_hash,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
            first_char_mask,
            small_len,
            small_keys,
            num_units: m,
            is_block_mode: false,
        }
    }

    pub fn build_block_focus(&self, stripped: &[&str], block_ranges: &[(usize, usize)]) -> DocFocus {
        let m = block_ranges.len();
        let (
            mut terms,
            by_hash,
            first_char_mask,
            small_len,
            small_keys,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
        ) = self.compile_focus_tables();

        if !terms.is_empty() && m > 0 {
            let mut seen = [u16::MAX; 48];
            for &(s, e) in block_ranges {
                let mut seen_len = 0usize;
                let hi = e.min(stripped.len());
                for &line in &stripped[s.min(hi)..hi] {
                    for_each_ident_hash_filtered(line, first_char_mask, |h, _is_full| {
                        let tidx_opt = if small_len <= 12 {
                            small_keys[..small_len as usize]
                                .iter()
                                .find(|&&(k, _, _)| k == h)
                                .map(|&(_, t, _)| t as usize)
                        } else {
                            by_hash.get(&h).map(|&(t, _)| t)
                        };
                        if let Some(tidx) = tidx_opt {
                            let tid = tidx as u16;
                            if !seen[..seen_len].contains(&tid) {
                                if seen_len < seen.len() {
                                    seen[seen_len] = tid;
                                    seen_len += 1;
                                }
                                terms[tidx].df += 1;
                            }
                        }
                    });
                }
            }
            apply_block_idf(&mut terms, m);
        }

        DocFocus {
            terms,
            by_hash,
            exact_name_hashes,
            path_hashes,
            path_stem_hashes,
            first_char_mask,
            small_len,
            small_keys,
            num_units: m,
            is_block_mode: true,
        }
    }

    pub fn store_blob(&mut self, content: &str) -> String {
        let id = make_handle(self.next_handle);
        self.next_handle += 1;
        self.pending_blobs.push(PendingBlob::Owned {
            handle: id.clone(),
            data: content.to_string(),
        });
        id
    }

    pub(crate) fn stage_slice_base(&mut self, raw_content: &str) -> usize {
        let idx = self.pending_blobs.len();
        self.pending_blobs.push(PendingBlob::Owned {
            handle: String::new(),
            data: raw_content.to_string(),
        });
        idx
    }

    pub(crate) fn store_blob_slice(&mut self, base_idx: usize, byte_off: usize, byte_len: usize) -> String {
        let id = make_handle(self.next_handle);
        self.next_handle += 1;
        self.pending_blobs.push(PendingBlob::Slice {
            handle: id.clone(),
            base_idx,
            byte_off,
            byte_len,
        });
        id
    }

    pub(crate) fn store_folded_lines(
        &mut self,
        lines: &[&str],
        slice_base: Option<(usize, usize, usize)>,
        start: usize,
        end: usize,
    ) -> String {
        debug_assert!(start < end && end <= lines.len());
        if let Some((base_idx, base_ptr, base_len)) = slice_base {
            let s_ptr = lines[start].as_ptr() as usize;
            let e_ptr = lines[end - 1].as_ptr() as usize + lines[end - 1].len();
            if s_ptr >= base_ptr && e_ptr <= base_ptr + base_len && e_ptr >= s_ptr {
                let start_off = s_ptr - base_ptr;
                let mut end_off = e_ptr - base_ptr;
                let mut has_term = false;
                if let Some(PendingBlob::Owned { data, .. }) = self.pending_blobs.get(base_idx) {
                    let b = data.as_bytes();
                    if b.get(end_off..end_off + 2) == Some(b"\r\n") {
                        end_off += 2;
                        has_term = true;
                    } else if b.get(end_off) == Some(&b'\n') {
                        end_off += 1;
                        has_term = true;
                    }
                }

                if has_term || !lines[end - 1].is_empty() {
                    return self.store_blob_slice(base_idx, start_off, end_off - start_off);
                }
            }
        }

        let cap: usize = lines[start..end].iter().map(|l| l.len() + 1).sum();
        let mut raw = String::with_capacity(cap);
        for &l in &lines[start..end] {
            raw.push_str(l);
            raw.push('\n');
        }
        self.store_blob(&raw)
    }

    #[allow(dead_code)]
    pub(crate) fn store_folded_owned_lines(&mut self, lines: &[String]) -> String {
        let cap: usize = lines.iter().map(|l| l.len() + 1).sum();
        let mut raw = String::with_capacity(cap);
        for l in lines {
            raw.push_str(l);
            raw.push('\n');
        }
        self.store_blob(&raw)
    }

    pub(crate) fn pending_blob_watermark(&self) -> usize {
        self.pending_blobs.len()
    }

    pub(crate) fn truncate_pending_blobs(&mut self, watermark: usize, saved_next_handle: u64) {
        self.pending_blobs.truncate(watermark);
        self.next_handle = saved_next_handle;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_seen_file_base(
        &mut self,
        base_idx: usize,
        file_key: &str,
        content_hash: u64,
        start_line: usize,
        end_line: usize,
        line_count: usize,
        was_folded: bool,
        focus_hash: u64,
    ) -> String {
        let id = make_handle(self.next_handle);
        self.next_handle += 1;
        if let Some(PendingBlob::Owned { handle, .. }) = self.pending_blobs.get_mut(base_idx) {
            *handle = id.clone();
        }
        self.dirty_seen_files.push(file_key.to_string());
        self.seen_files.insert(
            file_key.to_string(),
            SeenFile {
                turn: self.turn,
                hash: content_hash,
                start_line,
                end_line,
                line_count,
                handle: id.clone(),
                was_folded,
                focus_hash,
            },
        );
        id
    }

    pub fn focus_fingerprint(&self) -> u64 {
        let mut acc: u64 = 0xcbf29ce484222325;
        let mut count: u64 = 0;
        for (k, v) in &self.focus {
            if v.weight > 0.35 {
                let kh = fnv1a64(k.as_bytes()).wrapping_mul(0x9e3779b97f4a7c15);
                acc = acc.wrapping_add(kh ^ (kh >> 31));
                count += 1;
            }
        }
        acc ^ count.wrapping_mul(0x517cc1b727220a95)
    }

    pub fn record_seen_file(
        &mut self,
        file_key: &str,
        raw_content: &str,
        start_line: usize,
        end_line: usize,
        line_count: usize,
        was_folded: bool,
    ) -> String {
        let hash = fnv1a64(raw_content.as_bytes());
        let focus_hash = self.focus_fingerprint();
        let handle = self.store_blob(raw_content);
        self.dirty_seen_files.push(file_key.to_string());
        self.seen_files.insert(
            file_key.to_string(),
            SeenFile {
                turn: self.turn,
                hash,
                start_line,
                end_line,
                line_count,
                handle: handle.clone(),
                was_folded,
                focus_hash,
            },
        );
        handle
    }

    pub fn load_seen_file_snapshot(&self, file_key: &str) -> Option<String> {
        let sf = self.seen_files.get(file_key)?;

        for pb in &self.pending_blobs {
            match pb {
                PendingBlob::Owned { handle, data } if handle == &sf.handle => {
                    return Some(data.clone());
                }
                PendingBlob::Slice {
                    handle,
                    base_idx,
                    byte_off,
                    byte_len,
                } if handle == &sf.handle => {
                    if let Some(PendingBlob::Owned { data, .. }) = self.pending_blobs.get(*base_idx)
                    {
                        if let Some(end) = byte_off.checked_add(*byte_len) {
                            if let Some(s) = data.as_bytes().get(*byte_off..end) {
                                if let Ok(st) = std::str::from_utf8(s) {
                                    return Some(st.to_string());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        read_blob_from_dir(&self.dir, &sf.handle)
    }

    pub fn get_blob(session_id: Option<&str>, handle_spec: &str) -> Result<String, String> {
        let (handle, line_range, byte_range) = if let Some((h, r)) = handle_spec.split_once(':') {
            (h.trim(), Some(r.trim()), None)
        } else if let Some((h, r)) = handle_spec.split_once('@') {
            (h.trim(), None, Some(r.trim()))
        } else {
            (handle_spec.trim(), None, None)
        };
        let clean_h: String = handle
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if clean_h.is_empty() {
            return Err("empty handle".to_string());
        }

        let allow_cross_session =
            std::env::var("PARE_CROSS_SESSION_RECALL").ok().as_deref() == Some("1");
        let env_session_dir = std::env::var("PARE_SESSION_DIR")
            .ok()
            .filter(|s| !s.is_empty());

        let mut candidate_dirs = Vec::new();
        let is_proxy_handle = clean_h.len() >= 2
            && clean_h.as_bytes()[0] == b'p'
            && clean_h.as_bytes()[1..].iter().all(|b| b.is_ascii_digit());
        if let Some(sid) = session_id {
            candidate_dirs.push(state_root().join(sanitize_session_id(sid)));
        } else if let Some(ref env_dir) = env_session_dir {
            candidate_dirs.push(PathBuf::from(env_dir));
            if is_proxy_handle {
                let pdir = state_root().join("proxy");
                if !candidate_dirs.contains(&pdir) {
                    candidate_dirs.push(pdir);
                }
            }
        } else {

            if is_proxy_handle {
                candidate_dirs.push(state_root().join("proxy"));
            }

            let def_dir = state_root().join("default");
            candidate_dirs.push(def_dir);
            if let Ok(entries) = fs::read_dir(state_root()) {
                let mut others: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
                for ent in entries.flatten() {
                    let p = ent.path();
                    if p.is_dir() && !candidate_dirs.contains(&p) {
                        let mtime = fs::metadata(p.join("blobs.dat"))
                            .or_else(|_| fs::metadata(p.join("state.json")))
                            .or_else(|_| fs::metadata(&p))
                            .and_then(|m| m.modified())
                            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                        others.push((mtime, p));
                    }
                }
                if others.len() == 1 || allow_cross_session {
                    others.sort_by(|a, b| b.0.cmp(&a.0));
                    for (_, p) in others {
                        candidate_dirs.push(p);
                    }
                }
            }
        }
        if allow_cross_session && (env_session_dir.is_some() || session_id.is_some()) {
            if let Ok(entries) = fs::read_dir(state_root()) {
                let mut others: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
                for ent in entries.flatten() {
                    let p = ent.path();
                    if p.is_dir() && !candidate_dirs.contains(&p) {
                        let mtime = fs::metadata(p.join("blobs.dat"))
                            .or_else(|_| fs::metadata(&p))
                            .and_then(|m| m.modified())
                            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                        others.push((mtime, p));
                    }
                }
                others.sort_by(|a, b| b.0.cmp(&a.0));
                for (_, p) in others {
                    candidate_dirs.push(p);
                }
            }
        }

        let content = candidate_dirs
            .iter()
            .find_map(|dir| read_blob_from_dir(dir, &clean_h))
            .ok_or_else(|| {
                let mut err = String::from("pare handle '");
                err.push_str(&clean_h);
                err.push_str("' not found");
                err
            })?;

        if let Some(sid) = session_id {
            let mut sess = Session::load(sid);
            sess.stats.recalls += 1;
            sess.save();
        } else if env_session_dir.is_some() {
            let mut sess = Session::load("default");
            sess.stats.recalls += 1;
            sess.save();
        }

        Self::format_recalled_blob(content, &clean_h, line_range, byte_range)
    }

    #[cfg(test)]
    pub(crate) fn get_blob_in_dir(dir: &Path, handle_spec: &str) -> Result<String, String> {
        let (handle, line_range, byte_range) = if let Some((h, r)) = handle_spec.split_once(':') {
            (h.trim(), Some(r.trim()), None)
        } else if let Some((h, r)) = handle_spec.split_once('@') {
            (h.trim(), None, Some(r.trim()))
        } else {
            (handle_spec.trim(), None, None)
        };
        let clean_h: String = handle
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let content = read_blob_from_dir(dir, &clean_h)
            .ok_or_else(|| format!("pare handle '{}' not found", clean_h))?;
        Self::format_recalled_blob(content, &clean_h, line_range, byte_range)
    }

    fn format_recalled_blob(
        content: String,
        clean_h: &str,
        line_range: Option<&str>,
        byte_range: Option<&str>,
    ) -> Result<String, String> {

        if let Some(br) = byte_range {
            let (s_str, e_str) = br.split_once('-').unwrap_or((br, ""));
            let mut lo = s_str.parse::<usize>().unwrap_or(0).min(content.len());
            let mut hi = if e_str.is_empty() {
                lo.saturating_add(8000).min(content.len())
            } else {
                e_str.parse::<usize>().unwrap_or(content.len()).min(content.len())
            };
            while lo < content.len() && !content.is_char_boundary(lo) {
                lo += 1;
            }
            while hi > lo && !content.is_char_boundary(hi) {
                hi -= 1;
            }
            if lo >= hi {
                return Ok(String::new());
            }
            return Ok(content[lo..hi].to_string());
        }

        if let Some(r) = line_range {
            let (s_str, e_str) = r.split_once('-').unwrap_or((r, r));
            let start = s_str.parse::<usize>().unwrap_or(1).max(1);
            let end = e_str.parse::<usize>().unwrap_or(usize::MAX);

            let raw_lines: Vec<&str> = content.split_inclusive('\n').collect();

            let parse_leading_lno = |line: &str| -> Option<usize> {
                let ts = line.trim_start_matches([' ', '\t']);
                let bytes = ts.as_bytes();
                let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
                if (1..=7).contains(&digits) {
                    let rest = &ts[digits..];
                    if rest.starts_with(": ") || rest.starts_with('\t') || rest.starts_with('→') {
                        return ts[..digits].parse::<usize>().ok();
                    }
                    if rest.starts_with(':') {

                        let is_hms = digits == 2
                            && bytes.len() > digits + 3
                            && bytes[digits + 1].is_ascii_digit()
                            && bytes[digits + 2].is_ascii_digit()
                            && bytes[digits + 3] == b':';
                        if !is_hms {
                            return ts[..digits].parse::<usize>().ok();
                        }
                    }
                }
                None
            };
            let first_lno = raw_lines.first().and_then(|l| parse_leading_lno(l));
            let last_lno = raw_lines.last().and_then(|l| parse_leading_lno(l));
            let use_file_lines = match (first_lno, last_lno) {
                (Some(fl), Some(ll))
                    if fl > 1
                        && ll >= fl
                        && start <= ll
                        && end >= fl
                        && (start > raw_lines.len() || start >= fl) =>
                {
                    true
                }
                _ => false,
            };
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
                    for seg in &matched {
                        joined.push_str(seg);
                    }
                    return Ok(joined);
                }
            }

            let lo = (start - 1).min(raw_lines.len());
            let hi = end.min(raw_lines.len());
            if lo >= hi {
                return Ok(String::new());
            }
            let mut joined = String::new();
            for seg in &raw_lines[lo..hi] {
                joined.push_str(seg);
            }
            return Ok(joined);
        }

        let approx_lines = if content.is_empty() {
            0
        } else {
            content.bytes().filter(|&b| b == b'\n').count()
                + usize::from(!content.ends_with('\n'))
        };
        if approx_lines > 180 || content.len() > 8000 {
            let lines: Vec<&str> = content.split_inclusive('\n').collect();
            let total = lines.len();
            if total == 1 && content.len() > 131_072 {
                let mut cut = 8000.min(content.len());
                while cut > 0 && !content.is_char_boundary(cut) {
                    cut -= 1;
                }
                let rem = content.len().saturating_sub(cut);
                let next_end = cut.saturating_add(8000).min(content.len());
                let mut out = String::with_capacity(cut + 96);
                out.push_str(&content[..cut]);
                out.push_str("\n[... ");
                push_usize(&mut out, rem);
                out.push_str(" more bytes in ");
                out.push_str(&clean_h);
                out.push_str(" | pare recall ");
                out.push_str(&clean_h);
                out.push('@');
                push_usize(&mut out, cut);
                out.push('-');
                push_usize(&mut out, next_end);
                out.push(']');
                return Ok(out);
            }
            if total > 150 || (content.len() > 8000 && total > 1) {
                let mut keep_n = total.min(150);
                if content.len() > 8000 {
                    let mut bytes = 0usize;
                    let mut cut = 0usize;
                    for (idx, l) in lines.iter().take(keep_n).enumerate() {
                        bytes += l.len();
                        cut = idx + 1;
                        if bytes >= 8000 {
                            break;
                        }
                    }
                    keep_n = cut.max(1);
                }
                if keep_n < total {
                    let rem = total - keep_n;
                    let next_start = keep_n + 1;
                    let next_end = (keep_n + 150).min(total);
                    let mut out = String::with_capacity(8192);
                    for l in &lines[..keep_n] {
                        out.push_str(l);
                    }
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("[... ");
                    push_usize(&mut out, rem);
                    out.push_str(" more lines in ");
                    out.push_str(&clean_h);
                    out.push_str(" | pare recall ");
                    out.push_str(&clean_h);
                    out.push(':');
                    push_usize(&mut out, next_start);
                    out.push('-');
                    push_usize(&mut out, next_end);
                    out.push(']');
                    return Ok(out);
                }
            }
        }

        Ok(content)
    }
}

#[inline]
fn tier_spec(tier: u8) -> f32 {
    match tier {
        3 => 3.0,
        2 => 1.4,
        _ => 0.25,
    }
}

fn read_blob_from_dir(dir: &Path, handle: &str) -> Option<String> {
    let idx_path = dir.join("blobs.idx");
    if let Ok(idx_str) = fs::read_to_string(&idx_path) {
        let mut found = None;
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
        if let Some((off, len)) = found {
            if let Ok(mut f) = fs::File::open(dir.join("blobs.dat")) {
                if f.seek(SeekFrom::Start(off)).is_ok() {
                    let mut buf = vec![0u8; len];
                    if f.read_exact(&mut buf).is_ok() {
                        return String::from_utf8(buf).ok();
                    }
                }
            }
        }
    }
    let mut fname = String::with_capacity(handle.len() + 4);
    fname.push_str(handle);
    fname.push_str(".txt");
    fs::read_to_string(dir.join("blobs").join(fname)).ok()
}

#[allow(dead_code)]
pub fn for_each_ident_hash<F: FnMut(u64, bool)>(text: &str, cb: F) {
    for_each_ident_hash_filtered(text, u32::MAX, cb);
}

#[inline]
fn for_each_ident_hash_filtered<F: FnMut(u64, bool)>(
    text: &str,
    first_char_mask: u32,
    mut cb: F,
) {
    if first_char_mask == 0 {
        return;
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut lower_buf = [0u8; 64];
    let mut bi_buf = [0u8; 64];

    while i < n {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            let mut has_us = bytes[i] == b'_';
            let mut has_upper = bytes[i].is_ascii_uppercase();
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                let b = bytes[i];
                if b == b'_' {
                    has_us = true;
                } else if b.is_ascii_uppercase() {
                    has_upper = true;
                }
                i += 1;
            }
            let raw = &bytes[start..i];
            let len = raw.len();
            if !(3..=64).contains(&len) {
                continue;
            }
            let first_ok = (first_char_mask & first_char_bit(raw[0])) != 0;
            if !has_us && !has_upper && !first_ok {
                continue;
            }

            for (k, &b) in raw.iter().enumerate() {
                lower_buf[k] = b.to_ascii_lowercase();
            }
            if first_ok {
                let full_h = fnv1a64(&lower_buf[..len]);
                cb(full_h, true);

                if len >= 5 {
                    if let Ok(s) = std::str::from_utf8(&lower_buf[..len]) {
                        if let Some(st) = light_stem(s) {
                            if st.len() != len {
                                cb(fnv1a64(st.as_bytes()), false);
                            }
                        }
                    }
                }
            }

            if has_us || has_upper {
                let mut sub_start = 0usize;
                let mut prev_sub: Option<(usize, usize)> = None;
                for k in 0..=len {
                    let is_boundary = k == len
                        || raw[k] == b'_'
                        || (k > sub_start
                            && raw[k].is_ascii_uppercase()
                            && raw[k - 1].is_ascii_lowercase());
                    if is_boundary {
                        let slen = k - sub_start;
                        if slen >= 2 && slen < len {
                            if slen >= 4 && (first_char_mask & first_char_bit(lower_buf[sub_start])) != 0 {
                                cb(fnv1a64(&lower_buf[sub_start..k]), false);
                                if slen >= 5 {
                                    if let Ok(sub_s) = std::str::from_utf8(&lower_buf[sub_start..k]) {
                                        if let Some(st) = light_stem(sub_s) {
                                            if st.len() != slen {
                                                cb(fnv1a64(st.as_bytes()), false);
                                            }
                                        }
                                    }
                                }
                            }

                            if let Some((ps, pe)) = prev_sub {
                                let plen = pe - ps;
                                let blen = plen + 1 + slen;
                                if blen <= 64
                                    && blen < len
                                    && (first_char_mask & first_char_bit(lower_buf[ps])) != 0
                                {
                                    bi_buf[..plen].copy_from_slice(&lower_buf[ps..pe]);
                                    bi_buf[plen] = b'_';
                                    bi_buf[plen + 1..blen]
                                        .copy_from_slice(&lower_buf[sub_start..k]);
                                    cb(fnv1a64(&bi_buf[..blen]), true);
                                }
                            }
                            prev_sub = Some((sub_start, k));
                        }
                        sub_start = if k < len && raw[k] == b'_' { k + 1 } else { k };
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

fn extract_classified_idents<F, D>(text: &str, mut cb: F, mut def_cb: D)
where
    F: FnMut(String, u8, f32),
    D: FnMut(String),
{
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &text[start..i];
            if !(3..=64).contains(&raw.len()) {
                continue;
            }
            let low = raw.to_ascii_lowercase();

            if !is_def_focus_stopword(&low) {
                def_cb(low.clone());
            }

            if is_hard_stopword(&low) {
                continue;
            }
            let is_snake = raw.contains('_') && raw.len() >= 5;
            let is_camel = raw.len() >= 5
                && raw.bytes().skip(1).any(|b| b.is_ascii_uppercase())
                && raw.bytes().any(|b| b.is_ascii_lowercase());
            let is_screaming_generic = matches!(
                low.as_str(),
                "error" | "debug" | "trace" | "warn" | "fatal" | "false" | "print" | "apply"
                    | "panic" | "abort" | "alert" | "parse" | "match" | "while" | "break"
                    | "const" | "class" | "async" | "await" | "yield" | "raise" | "throw"
                    | "catch" | "final" | "super" | "where" | "trait" | "union" | "table"
                    | "index" | "value" | "count" | "total" | "start" | "close" | "write"
            );
            let is_screaming = raw.len() >= 5
                && raw.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                && raw.bytes().any(|b| b.is_ascii_uppercase())
                && (raw.contains('_') || !is_screaming_generic);

            let is_generic_exc = matches!(
                low.as_str(),
                "runtimeerror" | "valueerror" | "typeerror" | "keyerror" | "attributeerror"
                    | "ioerror" | "oserror" | "exception" | "baseexception"
                    | "notimplementederror" | "indexerror" | "assertionerror"
                    | "illegalstateexception" | "illegalargumentexception"
                    | "nullpointerexception" | "runtimeexception" | "ioexception"
            );

            let (tier, base_mult) = if is_generic_exc {
                (2, 0.6)
            } else if is_snake || is_camel || is_screaming {
                (3, 1.0)
            } else if raw.len() >= 4 && !is_tier1_common_word(&low) {
                (2, 1.0)
            } else {
                (1, 1.0)
            };

            cb(low.clone(), tier, base_mult);

            if is_snake || is_camel {
                for sub in split_subtokens(raw) {
                    if sub.len() >= 4 && sub != low && !is_hard_stopword(&sub) {
                        cb(sub, 1, 0.5);
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

fn split_subtokens(raw: &str) -> Vec<String> {
    let mut res = Vec::new();
    let mut cur = String::new();
    let bytes = raw.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            if !cur.is_empty() {
                res.push(cur.to_ascii_lowercase());
                cur.clear();
            }
        } else if b.is_ascii_uppercase() && idx > 0 && bytes[idx - 1].is_ascii_lowercase() {
            if !cur.is_empty() {
                res.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            cur.push(b as char);
        } else {
            cur.push(b as char);
        }
    }
    if !cur.is_empty() {
        res.push(cur.to_ascii_lowercase());
    }
    res
}

pub(crate) fn light_stem(w: &str) -> Option<&str> {
    if w.len() < 5 {
        return None;
    }
    if let Some(s) = w.strip_suffix("ies") {
        if s.len() >= 3 {
            return Some(s);
        }
    }
    if let Some(s) = w.strip_suffix("ing") {
        if s.len() >= 4 {
            return Some(s);
        }
    }
    if let Some(s) = w.strip_suffix("es") {
        if s.len() >= 4 {
            return Some(s);
        }
    }
    if let Some(s) = w.strip_suffix("ed") {
        if s.len() >= 4 {
            return Some(s);
        }
    }
    if let Some(s) = w.strip_suffix('s') {
        if s.len() >= 4 && !s.ends_with('s') {
            return Some(s);
        }
    }
    if let Some(s) = w.strip_suffix('y') {
        if s.len() >= 3 {
            return Some(s);
        }
    }

    if let Some(s) = w.strip_suffix('e') {
        if s.len() >= 4 && !s.ends_with('e') {
            return Some(s);
        }
    }
    None
}

fn is_path_like(w: &str) -> bool {
    if w.contains('/') || w.contains('\\') {
        return true;
    }
    if let Some((_, ext)) = w.rsplit_once('.') {
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "py" | "pyi" | "rs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "go" | "java"
                | "c" | "h" | "cpp" | "hpp" | "cc" | "cxx" | "hh" | "hxx" | "inl" | "m" | "mm"
                | "cs" | "kt" | "kts" | "swift" | "scala" | "dart" | "php" | "sol" | "groovy"
                | "rb" | "lua" | "luau" | "ex" | "exs" | "jl" | "zig" | "wgsl" | "hlsl" | "glsl"
                | "cu" | "cuh" | "tf" | "hcl" | "proto" | "graphql" | "gql" | "r" | "ml" | "hs"
                | "nix" | "clj" | "ps1" | "psm1" | "json" | "jsonl" | "ndjson" | "yaml" | "yml"
                | "toml" | "md" | "rst" | "lock" | "log" | "txt" | "sh" | "bash" | "zsh" | "sql"
                | "csv" | "tsv" | "xml" | "html" | "htm" | "svg" | "csproj" | "svelte" | "vue"
                | "astro"
        )
    } else {
        false
    }
}

fn is_generic_filename_stem(s: &str) -> bool {
    matches!(
        s,
        "mod" | "lib" | "main" | "index" | "init" | "__init__" | "utils" | "util"
            | "common" | "helpers" | "helper" | "types" | "config" | "app"
            | "client" | "server" | "test" | "tests" | "base" | "core" | "errors"
    )
}

fn is_def_focus_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "with" | "from" | "this" | "that" | "have" | "has" | "are"
            | "was" | "were" | "not" | "but" | "you" | "your" | "can" | "will" | "def" | "class"
            | "return" | "import" | "pub" | "let" | "mut" | "const" | "var" | "function"
            | "async" | "await" | "true" | "false" | "none" | "null" | "self" | "str" | "int"
            | "bool" | "string" | "usize" | "vec" | "option" | "result" | "struct" | "impl"
            | "trait" | "enum" | "match" | "else" | "elif" | "while" | "break" | "continue"
            | "try" | "except" | "finally" | "raise" | "throw" | "catch" | "new" | "export"
            | "default" | "type" | "interface" | "void" | "static" | "final" | "public"
            | "private" | "protected" | "package" | "use" | "mod" | "where" | "file" | "line"
            | "lines" | "path" | "src" | "lib" | "test" | "tests" | "cmd" | "echo" | "cat"
            | "grep" | "find" | "http" | "https" | "error" | "errors" | "failed" | "module"
            | "into" | "onto" | "over" | "under" | "about" | "does" | "done" | "been" | "being"
            | "they" | "them" | "their" | "then" | "than" | "what" | "which" | "some" | "each"
            | "both" | "more" | "most" | "other" | "such" | "fix" | "bug" | "issue" | "code"
            | "should" | "would" | "could" | "when" | "instead" | "behavior" | "failing"
            | "broken" | "wrong" | "expected" | "actual" | "ensure" | "support" | "allow"
            | "using" | "based" | "given" | "calls" | "called" | "calling" | "returns"
            | "returned" | "returning" | "passing" | "inside" | "without" | "before" | "after"
            | "between" | "during" | "through" | "because" | "already" | "always" | "never"
            | "still" | "also" | "only" | "just" | "make" | "makes" | "need" | "needs" | "want"
            | "wants" | "work" | "works" | "working" | "change" | "changes" | "changed"
            | "checks" | "checked" | "verify" | "problem" | "crash" | "hang" | "slow" | "fast"
            | "output" | "input" | "object" | "func" | "method" | "investigate" | "inspect"
            | "review" | "understand" | "explain" | "refactor" | "something" | "anything"
            | "currently"
    )
}

pub(crate) fn is_hard_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "with" | "from" | "this" | "that" | "have" | "has" | "are"
            | "was" | "were" | "not" | "but" | "you" | "your" | "can" | "will" | "def" | "class"
            | "return" | "import" | "pub" | "let" | "mut" | "const" | "var" | "function"
            | "async" | "await" | "true" | "false" | "none" | "null" | "self" | "str" | "int"
            | "bool" | "string" | "usize" | "vec" | "option" | "result" | "struct" | "impl"
            | "trait" | "enum" | "match" | "else" | "elif" | "while" | "break" | "continue"
            | "try" | "except" | "finally" | "raise" | "throw" | "catch" | "new" | "export"
            | "default" | "type" | "interface" | "void" | "static" | "final" | "public"
            | "private" | "protected" | "package" | "use" | "mod" | "where" | "file" | "line"
            | "lines" | "path" | "src" | "lib" | "test" | "tests" | "run" | "cmd" | "echo"
            | "cat" | "grep" | "find" | "info" | "debug" | "trace" | "get" | "post" | "put"
            | "delete" | "patch" | "head" | "http" | "https" | "status" | "level" | "time"
            | "timestamp" | "msg" | "message" | "logger" | "duration" | "method" | "url"
            | "uri" | "host" | "port" | "client" | "server" | "service" | "worker" | "task"
            | "tasks" | "pass" | "passed" | "clean" | "record" | "bytes" | "api" | "log"
            | "logs" | "tail" | "json" | "csv" | "ndjson" | "docker" | "kubectl" | "curl"
            | "select" | "fix" | "bug" | "check" | "issue" | "code" | "value" | "data"
            | "item" | "items" | "name" | "args" | "kwargs" | "options" | "config" | "error"
            | "errors" | "failed" | "module" | "into" | "onto" | "over" | "under" | "about"
            | "does" | "done" | "been" | "being" | "they" | "them" | "their" | "then" | "than"
            | "what" | "which" | "some" | "each" | "both" | "more" | "most" | "other" | "such"
    )
}

fn is_tier1_common_word(w: &str) -> bool {

    matches!(
        w,
        "handle" | "handling" | "create" | "update" | "remove" | "open" | "close"
            | "read" | "write" | "send" | "load" | "save" | "next" | "prev" | "first"
            | "last" | "start" | "stop" | "begin" | "count" | "size" | "length"
            | "entry" | "entries" | "helper" | "helpers" | "util" | "utils" | "common"
            | "base" | "core" | "main" | "should" | "would" | "could" | "when"
            | "instead" | "behavior" | "failing" | "broken" | "wrong" | "expected"
            | "actual" | "ensure" | "support" | "allow" | "using" | "based" | "given"
            | "calls" | "called" | "calling" | "returns" | "returned" | "returning"
            | "passing" | "inside" | "without" | "before" | "after" | "between"
            | "during" | "through" | "because" | "already" | "always" | "never"
            | "still" | "also" | "only" | "just" | "make" | "makes" | "need" | "needs"
            | "want" | "wants" | "work" | "works" | "working" | "change" | "changes"
            | "changed" | "checks" | "checked" | "verify" | "problem" | "crash"
            | "hang" | "slow" | "fast" | "output" | "input" | "object" | "func"
            | "method" | "investigate" | "inspect" | "review" | "understand"
            | "explain" | "refactor" | "something" | "anything" | "currently"
    )
}

fn create_dir_private(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn normalize_file_key(path: &str) -> String {
    let s = path.trim();
    let is_unc = s.starts_with("\\\\") || s.starts_with("//");
    let mut tmp = String::with_capacity(s.len());
    let mut prev_slash = false;
    for (idx, ch) in s.chars().enumerate() {
        let c = if ch == '\\' { '/' } else { ch };
        if c == '/' {
            if is_unc && idx < 2 {
                tmp.push('/');
            } else if !prev_slash {
                tmp.push('/');
            }
            prev_slash = true;
        } else {
            tmp.push(c);
            prev_slash = false;
        }
    }
    let mut slice = tmp.as_str();
    while let Some(rest) = slice.strip_prefix("./") {
        slice = rest;
    }
    #[cfg(windows)]
    {
        let b = slice.as_bytes();
        if b.len() >= 3 && b[0].is_ascii_uppercase() && b[1] == b':' && b[2] == b'/' {
            let mut out = String::with_capacity(slice.len());
            out.push((b[0].to_ascii_lowercase()) as char);
            out.push_str(&slice[1..]);
            return out;
        }
    }
    slice.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pmb1_roundtrip_and_slice_blobs() {
        let dir = std::env::temp_dir().join(format!("pare-pmb1-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut sess = Session {
            id: "t1".to_string(),
            dir: dir.clone(),
            next_handle: 1,
            turn: 3,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats {
                raw_bytes: 12345,
                out_bytes: 4321,
                calls: 7,
                recalls: 1,
            },
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        };
        sess.boost_focus_from_text("Fix pop load debug SIGINT src/base.py", 2.0);
        let body = "line_one\nline_two\nline_three\nline_four";
        let base_idx = sess.stage_slice_base(body);
        let slice_h = sess.store_blob_slice(base_idx, 9, 19);
        let fp = sess.focus_fingerprint();
        let base_h = sess.commit_seen_file_base(base_idx, "src/a.rs", fnv1a64(body.as_bytes()), 1, 4, 4, true, fp);
        sess.save();

        let mut sess2 = Session {
            id: "t1".to_string(),
            dir: dir.clone(),
            next_handle: 1,
            turn: 0,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats::default(),
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        };
        let bytes = fs::read(dir.join("meta.bin")).unwrap();
        assert_eq!(&bytes[..4], b"PMB1");
        assert!(sess2.decode_pmb1(&bytes).is_some());
        assert_eq!(sess2.turn, 3);
        assert_eq!(sess2.stats.raw_bytes, 12345);
        assert_eq!(sess2.stats.out_bytes, 4321);
        assert_eq!(sess2.stats.calls, 7);
        assert_eq!(sess2.stats.recalls, 1);
        assert!(sess2.focus.contains_key("sigint"));
        assert_eq!(sess2.focus["sigint"].tier, 3);
        assert!(sess2.def_focus.contains_key("pop"));
        assert!(sess2.def_focus.contains_key("load"));
        assert!(sess2.def_focus.contains_key("debug"));
        assert_eq!(sess2.seen_files["src/a.rs"].handle, base_h);
        assert_eq!(
            read_blob_from_dir(&dir, &slice_h).as_deref(),
            Some("line_two\nline_three")
        );
        assert_eq!(read_blob_from_dir(&dir, &base_h).as_deref(), Some(body));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_silent_e_stemming_and_compound_bigrams() {
        assert_eq!(light_stem("executing"), Some("execut"));
        assert_eq!(light_stem("execute"), Some("execut"));
        assert_eq!(light_stem("validating"), Some("validat"));
        assert_eq!(light_stem("validate"), Some("validat"));

        let mut sess = Session {
            id: "stem".to_string(),
            dir: PathBuf::new(),
            next_handle: 1,
            turn: 0,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats::default(),
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        };
        sess.boost_focus_from_text("executing bound_targets pop", 2.0);
        let doc = sess.build_doc_focus(&["func CanExecuteBackup() {}", "fn template_visible_bound_targets() {}", "def other(): pass"]);
        let h_exec = doc.score_text("func CanExecuteBackup() {}");
        assert!(h_exec.score > 0.0, "silent-'e' subtoken stem must match CanExecuteBackup");
        let h_bi = doc.score_text("fn template_visible_bound_targets() {}");
        assert!(h_bi.has_rare_exact_t3, "2-subtoken bigram must match bound_targets");
        assert!(doc.has_exact_def_name(fnv1a64_lower(b"pop")));
    }

    #[test]
    fn test_focus_decay_086_and_rare_t2_mask() {
        let mut sess = Session {
            id: "decay".to_string(),
            dir: PathBuf::new(),
            next_handle: 1,
            turn: 0,
            focus: HashMap::new(),
            path_focus: HashMap::new(),
            seen_files: HashMap::new(),
            stats: SessionStats::default(),
            def_focus: HashMap::new(),
            pending_blobs: Vec::new(),
            base_stats: SessionStats::default(),
            dirty_seen_files: Vec::new(),
            loaded_meta_stamp: None,
        };
        sess.boost_focus_from_text("spawn argv", 2.0);
        sess.advance_turn();
        assert!((sess.focus["spawn"].weight - 1.70).abs() < 0.01);
        assert!((sess.def_focus["spawn"] - 1.66).abs() < 0.01);
        let units: Vec<&str> = (0..10)
            .map(|i| if i == 0 { "spawn(argv)" } else { "let x = 1;" })
            .collect();
        let doc = sess.build_doc_focus(&units);
        let hit = doc.score_text("spawn(argv)");
        assert!(hit.rare_t2_mask.count_ones() >= 2);
    }

    #[test]
    fn test_parallel_save_merges_stats_and_seen_files() {
        let dir = std::env::temp_dir().join(format!("pare-merge-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut s1 = Session::empty_in_dir("m1".to_string(), dir.clone());
        s1.stats.calls = 1;
        s1.stats.raw_bytes = 1000;
        s1.stats.out_bytes = 200;
        s1.record_seen_file("src/a.rs", "1: fn a() {}", 1, 1, 1, false);

        let mut s2 = Session::empty_in_dir("m1".to_string(), dir.clone());
        s2.stats.calls = 1;
        s2.stats.raw_bytes = 2000;
        s2.stats.out_bytes = 500;
        s2.record_seen_file("src/b.rs", "1: fn b() {}", 1, 1, 1, false);

        s1.save();
        s2.save();

        let mut merged = Session::empty_in_dir("m1".to_string(), dir.clone());
        let bytes = fs::read(dir.join("meta.bin")).unwrap();
        assert!(merged.decode_pmb1(&bytes).is_some());
        assert_eq!(merged.stats.calls, 2);
        assert_eq!(merged.stats.raw_bytes, 3000);
        assert_eq!(merged.stats.out_bytes, 700);
        assert!(merged.seen_files.contains_key("src/a.rs"));
        assert!(merged.seen_files.contains_key("src/b.rs"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_recall_accepts_absolute_file_line_numbers() {
        let dir = std::env::temp_dir().join(format!("pare-absline-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut sess = Session::empty_in_dir("al".to_string(), dir.clone());
        let blob = "337: fn wndproc() {\n338:     let x = 1;\n339:     let y = 2;\n340: }\n";
        let h = sess.store_blob(blob);
        sess.save();

        let abs_res = Session::get_blob_in_dir(&dir, &format!("{}:336-339", h)).unwrap();
        assert!(abs_res.contains("337: fn wndproc()"));
        assert!(abs_res.contains("339:     let y = 2;"));
        assert!(!abs_res.contains("340: }"));

        let rel_res = Session::get_blob_in_dir(&dir, &format!("{}:1-2", h)).unwrap();
        assert!(rel_res.contains("337: fn wndproc()"));
        assert!(rel_res.contains("338:     let x = 1;"));
        assert!(!rel_res.contains("339:"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_recall_trailing_blank_exact_172_lines() {
        let dir = std::env::temp_dir().join(format!(
            "pare-tb-172-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut sess = Session::empty_in_dir("tb172".to_string(), dir.clone());

        let mut raw_lf = String::new();
        for i in 1..=171 {
            raw_lf.push_str(&format!("line_{:03}: payload_data_item_{}\n", i, i));
        }
        raw_lf.push('\n');
        let lf_lines: Vec<&str> = raw_lf.lines().collect();
        assert_eq!(lf_lines.len(), 172);
        let base_lf = sess.stage_slice_base(&raw_lf);
        let h_lf = sess.store_folded_lines(
            &lf_lines,
            Some((base_lf, raw_lf.as_ptr() as usize, raw_lf.len())),
            0,
            lf_lines.len(),
        );

        let mut raw_crlf = String::new();
        for i in 1..=171 {
            raw_crlf.push_str(&format!("crlf_{:03}: payload_data_item_{}\r\n", i, i));
        }
        raw_crlf.push_str("\r\n");
        let crlf_lines: Vec<&str> = raw_crlf.lines().collect();
        assert_eq!(crlf_lines.len(), 172);
        let base_crlf = sess.stage_slice_base(&raw_crlf);
        let h_crlf = sess.store_folded_lines(
            &crlf_lines,
            Some((base_crlf, raw_crlf.as_ptr() as usize, raw_crlf.len())),
            0,
            crlf_lines.len(),
        );

        let h_owned = sess.store_folded_lines(&lf_lines, None, 0, lf_lines.len());

        let mut big_lines: Vec<String> = (1..=171)
            .map(|i| format!("big_{:03}: {}", i, "x".repeat(64)))
            .collect();
        big_lines.push(String::new());
        let big_refs: Vec<&str> = big_lines.iter().map(|s| s.as_str()).collect();
        let h_big = sess.store_folded_lines(&big_refs, None, 0, big_refs.len());

        sess.save();

        for handle in [&h_lf, &h_crlf, &h_owned] {
            let unranged = Session::get_blob_in_dir(&dir, handle).unwrap();
            assert_eq!(unranged.lines().count(), 172, "unranged recall of {} must have 172 lines", handle);
            let ranged_all = Session::get_blob_in_dir(&dir, &format!("{}:1-172", handle)).unwrap();
            assert_eq!(ranged_all.lines().count(), 172, "ranged 1-172 recall of {} must have 172 lines", handle);
            let last_blank = Session::get_blob_in_dir(&dir, &format!("{}:172-172", handle)).unwrap();
            assert_eq!(last_blank.lines().count(), 1, "ranged 172-172 recall of {} must preserve 1 blank line", handle);
            assert_eq!(last_blank.lines().next(), Some(""));
        }

        let big_page = Session::get_blob_in_dir(&dir, &h_big).unwrap();
        assert!(
            big_page.contains("-172]"),
            "paginated >8KB recall must report exact end line 172, got tail: {}",
            &big_page[big_page.len().saturating_sub(160)..]
        );
        let big_ranged = Session::get_blob_in_dir(&dir, &format!("{}:1-172", h_big)).unwrap();
        assert_eq!(big_ranged.lines().count(), 172);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_verified_log_summary_zero_errors_vs_nonzero() {
        let clean = vec![
            "2026-01-01 10:00:00 INFO request ok status=200",
            "2026-01-01 10:00:01 INFO request ok status=200",
            "2026-01-01 10:00:02 DEBUG heartbeat",
        ];
        assert!(summarize_verified_log_span(&clean, "logs").contains("0 errors/warnings"));

        let with_err = vec![
            "2026-01-01 10:00:00 INFO request ok",
            "2026-01-01 10:00:01 \x1b[31mERROR\x1b[0m database connection refused",
            "2026-01-01 10:00:02 WARN retrying backoff",
        ];
        let s = summarize_verified_log_span(&with_err, "logs");
        assert!(s.contains("1 error"), "got: {}", s);
        assert!(s.contains("1 warning"), "got: {}", s);
        assert!(!s.contains("0 errors"));

        let dirty = sanitize_summary_detail("foo\x1b[31m[bar]\n\r\t`evil`", 40);
        assert!(!dirty.contains('\x1b'));
        assert!(!dirty.contains('['));
        assert!(!dirty.contains(']'));
        assert!(!dirty.contains('\n'));
    }

    #[test]
    fn test_w5_fast_session_io_cold_dir_single_blob_and_warm_concurrent_merge() {
        let dir = std::env::temp_dir().join(format!(
            "pare-w5-io-test-{}-{}",
            std::process::id(),
            fnv1a64(b"w5-io")
        ));
        let _ = fs::remove_dir_all(&dir);

        let mut s0 = Session::load_from_dir("w5".to_string(), dir.clone());
        let payload = "alpha_line_1\nbeta_line_2\ngamma_line_3\n";
        let h1 = s0.store_blob(payload);
        s0.stats.calls += 1;
        s0.stats.raw_bytes += payload.len() as u64;
        s0.stats.out_bytes += 12;
        s0.save();
        assert_eq!(read_blob_from_dir(&dir, &h1).as_deref(), Some(payload));

        let mut s1 = Session::load_from_dir("w5".to_string(), dir.clone());
        let mut s2 = Session::load_from_dir("w5".to_string(), dir.clone());
        s1.stats.calls += 1;
        s1.stats.raw_bytes += 500;
        s1.record_seen_file("src/one.rs", "1: fn one() {}", 1, 1, 1, false);
        s1.save();

        s2.stats.calls += 1;
        s2.stats.raw_bytes += 700;
        let b2 = "delta_line_1\nepsilon_line_2\n";
        let h2 = s2.store_blob(b2);
        s2.record_seen_file("src/two.rs", "1: fn two() {}", 1, 1, 1, false);
        s2.save();

        let reloaded = Session::load_from_dir("w5".to_string(), dir.clone());
        assert_eq!(reloaded.stats.calls, 3);
        assert_eq!(reloaded.stats.raw_bytes, payload.len() as u64 + 1200);
        assert!(reloaded.seen_files.contains_key("src/one.rs"));
        assert!(reloaded.seen_files.contains_key("src/two.rs"));
        assert_eq!(read_blob_from_dir(&dir, &h1).as_deref(), Some(payload));
        assert_eq!(read_blob_from_dir(&dir, &h2).as_deref(), Some(b2));

        let _ = fs::remove_dir_all(&dir);
    }
}
