use crate::session::{fnv1a64, format_marker, DocFocus, FastU64Map, Session};

#[derive(Clone, Copy)]
struct FnvStream(u64);

impl FnvStream {
    #[inline]
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.0 ^= b as u64;
        self.0 = self.0.wrapping_mul(0x100000001b3);
    }
    #[inline]
    fn push_bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.push_byte(b);
        }
    }
    #[inline]
    fn finish(self) -> u64 {
        self.0
    }
}

#[inline]
fn push_tok_collapse_digits(h: &mut FnvStream, tok: &[u8]) {
    if tok.iter().any(|c| c.is_ascii_digit()) {
        let mut in_digits = false;
        for &c in tok {
            if c.is_ascii_digit() {
                if !in_digits {
                    h.push_byte(b'#');
                    in_digits = true;
                }
            } else {
                in_digits = false;
                h.push_byte(c);
            }
        }
    } else {
        h.push_bytes(tok);
    }
}

#[inline]
fn push_usize(out: &mut String, mut v: usize) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut k = 0;
    while v > 0 {
        buf[k] = b'0' + (v % 10) as u8;
        v /= 10;
        k += 1;
    }
    while k > 0 {
        k -= 1;
        out.push(buf[k] as char);
    }
}

pub fn line_template_hash(line: &str) -> u64 {
    let t = line.trim();
    if t.is_empty() {
        return fnv1a64(b"<EMPTY>");
    }

    if t.starts_with('{') && (t.ends_with('}') || t.ends_with("},")) {
        return json_line_template_hash(t);
    }

    let pipes = t.bytes().filter(|&b| b == b'|').count();
    if pipes >= 2 {
        let is_sep = t
            .bytes()
            .all(|b| matches!(b, b'-' | b'+' | b'|' | b'=' | b' '));
        let mut h = FnvStream::new();
        h.push_bytes(if is_sep { b"SQL_SEP:" } else { b"SQL_ROW:" });
        h.push_byte(pipes.min(255) as u8);
        return h.finish();
    }

    if t.starts_with("INSERT INTO ") || t.starts_with("insert into ") {
        if let Some(vals_pos) = t.find(" VALUES ") {
            let mut h = FnvStream::new();
            h.push_bytes(b"SQL_INS:");
            h.push_bytes(&t.as_bytes()[..vals_pos.min(96)]);
            return h.finish();
        }
    }

    let tabs = t.bytes().filter(|&b| b == b'\t').count();
    if tabs >= 2 && !t.starts_with('{') && !t.starts_with('[') && !t.starts_with("at ") {
        let mut h = FnvStream::new();
        h.push_bytes(b"TSV_ROW:");
        h.push_byte(tabs.min(255) as u8);
        return h.finish();
    }

    let commas = t.bytes().filter(|&b| b == b',').count();
    if commas >= 3 && !t.starts_with('{') && !t.starts_with('[') {
        let mut unquoted_commas = 0usize;
        let mut unquoted_colon_space = false;
        let mut in_q = false;
        let tb = t.as_bytes();
        for idx in 0..tb.len() {
            if tb[idx] == b'"' {
                in_q = !in_q;
            } else if !in_q {
                if tb[idx] == b',' {
                    unquoted_commas += 1;
                } else if tb[idx] == b':' && idx + 1 < tb.len() && tb[idx + 1] == b' ' {
                    unquoted_colon_space = true;
                }
            }
        }
        if unquoted_commas >= 2 && !unquoted_colon_space {
            let mut h = FnvStream::new();
            h.push_bytes(b"CSV_ROW:");
            h.push_byte(unquoted_commas.min(255) as u8);
            return h.finish();
        }
    }

    if t.starts_with("├──")
        || t.starts_with("└──")
        || t.starts_with("│")
        || t.starts_with("├─")
        || t.starts_with("└─")
        || t.starts_with("|-- ")
        || t.starts_with("`-- ")
        || t.starts_with("+-- ")
    {
        let mut h = FnvStream::new();
        h.push_bytes(b"TREE_ROW:");

        let depth = (line.len() - t.len()).min(16) / 4;
        h.push_byte(depth as u8);
        if t.contains("UNMET") || t.contains("invalid") || t.contains("missing") || t.contains("WARN") {
            h.push_bytes(b":ANOM");
        }
        return h.finish();
    }

    if !t.starts_with('{') && !t.starts_with('[') && !t.contains(": ") {
        let mut gaps = 0usize;
        let tb = t.as_bytes();
        let mut k = 0usize;
        while k + 1 < tb.len() {
            if tb[k] == b' ' && tb[k + 1] == b' ' {
                gaps += 1;
                while k < tb.len() && tb[k] == b' ' {
                    k += 1;
                }
            } else {
                k += 1;
            }
        }
        if gaps >= 2 {

            let alpha_cnt = tb.iter().filter(|b| b.is_ascii_alphabetic()).count();
            let upper_cnt = tb.iter().filter(|b| b.is_ascii_uppercase()).count();
            if alpha_cnt >= 6 && upper_cnt * 100 >= alpha_cnt * 85 {
                return fnv1a64(tb);
            }
            let mut h = FnvStream::new();
            h.push_bytes(b"WS_TBL:");
            h.push_byte(gaps.min(12) as u8);

            for tok in t.split_whitespace() {
                if matches!(
                    tok,
                    "Running"
                        | "Completed"
                        | "Succeeded"
                        | "Ready"
                        | "Healthy"
                        | "Up"
                        | "Active"
                        | "Bound"
                        | "Available"
                        | "Pending"
                        | "Terminating"
                        | "ContainerCreating"
                        | "Init:0/1"
                        | "Error"
                        | "Failed"
                        | "CrashLoopBackOff"
                        | "ImagePullBackOff"
                        | "ErrImagePull"
                        | "OOMKilled"
                        | "Evicted"
                        | "CreateContainerConfigError"
                        | "NotReady"
                        | "Unhealthy"
                        | "Exited"
                        | "Dead"
                        | "Stopped"
                        | "Degraded"
                        | "Unknown"
                ) {
                    h.push_byte(b'|');
                    h.push_bytes(tok.as_bytes());
                }
            }
            return h.finish();
        }
    }

    let mut h = FnvStream::new();
    let bytes = t.as_bytes();
    let max_len = bytes.len().min(240);
    let mut i = 0;

    while i < max_len {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            let start = i;
            while i < max_len && bytes[i] != q {
                if bytes[i] == b'\\' && i + 1 < max_len {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let inner = &bytes[start..i];
            if i < max_len {
                i += 1;
            }
            if inner.len() <= 8
                && matches!(
                    inner,
                    b"GET"
                        | b"POST"
                        | b"PUT"
                        | b"DELETE"
                        | b"PATCH"
                        | b"HEAD"
                        | b"INFO"
                        | b"DEBUG"
                        | b"WARN"
                        | b"ERROR"
                )
            {
                h.push_byte(b'"');
                h.push_bytes(inner);
                h.push_byte(b'"');
            } else {
                h.push_bytes(b"\"*\"");
            }
        } else if b == b'[' || b == b'(' {

            let close = if b == b'[' { b']' } else { b')' };
            let mut j = i + 1;
            let mut saw_slash = false;
            let mut all_prog = true;
            while j < max_len && bytes[j] != close && (j - i) < 16 {
                if bytes[j] == b'/' {
                    saw_slash = true;
                } else if !bytes[j].is_ascii_digit() && bytes[j] != b' ' && bytes[j] != b'%' {
                    all_prog = false;
                    break;
                }
                j += 1;
            }
            if saw_slash && all_prog && j < max_len && bytes[j] == close {
                h.push_bytes(b"[#/#]");
                i = j + 1;
            } else {
                h.push_byte(b);
                i += 1;
            }
        } else if b == b'/'
            && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'"' || bytes[i - 1] == b'=')
        {
            h.push_byte(b'/');
            i += 1;
            let mut segs = 0;
            while i < max_len && !matches!(bytes[i], b' ' | b'\t' | b'"' | b'\'' | b',' | b')' | b']') {
                if bytes[i] == b'/' {
                    segs += 1;
                    if segs <= 1 {
                        h.push_byte(b'/');
                    }
                } else if segs == 0 && !bytes[i].is_ascii_digit() {
                    h.push_byte(bytes[i]);
                }
                i += 1;
            }
            if segs > 0 {
                h.push_byte(b'*');
            }
        } else if is_uuid_or_hex_at(bytes, i, max_len) {

            while i < max_len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'-') {
                i += 1;
            }
            h.push_byte(b'#');
        } else if b.is_ascii_digit() {
            while i < max_len
                && (bytes[i].is_ascii_hexdigit()
                    || matches!(
                        bytes[i],
                        b'.' | b':' | b'-' | b'/' | b'T' | b'Z' | b'+' | b'_' | b'm' | b's' | b'u' | b'%'
                    ))
            {
                i += 1;
            }
            h.push_byte(b'#');
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < max_len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-') {
                i += 1;
            }
            let tok = &bytes[start..i];
            if i < max_len && bytes[i] == b'=' {
                let keep_val = tok.eq_ignore_ascii_case(b"level")
                    || tok.eq_ignore_ascii_case(b"lvl")
                    || tok.eq_ignore_ascii_case(b"severity")
                    || tok.eq_ignore_ascii_case(b"status")
                    || tok.eq_ignore_ascii_case(b"code")
                    || tok.eq_ignore_ascii_case(b"method");
                if keep_val {
                    h.push_bytes(tok);
                } else {
                    push_tok_collapse_digits(&mut h, tok);
                }
                h.push_byte(b'=');
                i += 1;
                let vstart = i;
                while i < max_len && !matches!(bytes[i], b' ' | b'\t' | b',' | b';' | b']' | b')') {
                    i += 1;
                }
                if keep_val {
                    h.push_bytes(&bytes[vstart..i]);
                } else {
                    h.push_byte(b'*');
                }
            } else if i + 3 <= max_len
                && &bytes[i..i + 3] == b"://"
                && !tok.is_empty()
                && tok.iter().all(|c| c.is_ascii_alphabetic())
            {

                h.push_bytes(tok);
                h.push_bytes(b"://");
                i += 3;
                let mut in_path = false;
                while i < max_len
                    && !matches!(bytes[i], b' ' | b'\t' | b'"' | b'\'' | b',' | b')' | b']')
                {
                    if bytes[i] == b'/' {
                        in_path = true;
                        break;
                    }
                    h.push_byte(bytes[i]);
                    i += 1;
                }
                if in_path {
                    while i < max_len
                        && !matches!(bytes[i], b' ' | b'\t' | b'"' | b'\'' | b',' | b')' | b']')
                    {
                        i += 1;
                    }
                    h.push_bytes(b"/*");
                }
            } else if i < max_len
                && bytes[i] == b'/'
                && i + 1 < max_len
                && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_' || bytes[i + 1] == b'.')
            {

                push_tok_collapse_digits(&mut h, tok);
                h.push_bytes(b"/*");
                let pstart = i;
                while i < max_len
                    && !matches!(bytes[i], b' ' | b'\t' | b'"' | b'\'' | b',' | b')' | b']' | b';')
                {
                    i += 1;
                }
                let pslice = &bytes[pstart..i];
                let has_colon = pslice.ends_with(b":");
                let pclean = if has_colon {
                    &pslice[..pslice.len() - 1]
                } else {
                    pslice
                };
                if let Some(dot) = pclean.iter().rposition(|&c| c == b'.') {
                    let ext = &pclean[dot..];
                    if ext.len() >= 2 && ext.len() <= 6 && ext[1..].iter().all(|c| c.is_ascii_alphanumeric()) {
                        h.push_bytes(ext);
                    }
                }
                if has_colon {
                    h.push_byte(b':');
                }
            } else {

                push_tok_collapse_digits(&mut h, tok);
            }
        } else if b == b' ' || b == b'\t' {
            while i < max_len && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            h.push_byte(b' ');
        } else {
            h.push_byte(b);
            i += 1;
        }
    }
    h.finish()
}

fn is_uuid_or_hex_at(bytes: &[u8], start: usize, max_len: usize) -> bool {
    if !bytes[start].is_ascii_hexdigit() {
        return false;
    }
    let mut j = start;
    let mut hex_count = 0usize;
    let mut has_digit = false;
    let mut has_dash = false;
    while j < max_len && (bytes[j].is_ascii_hexdigit() || bytes[j] == b'-') {
        if bytes[j] == b'-' {
            has_dash = true;
        } else {
            hex_count += 1;
            if bytes[j].is_ascii_digit() {
                has_digit = true;
            }
        }
        j += 1;
    }
    let at_boundary = j == max_len || !bytes[j].is_ascii_alphanumeric();
    at_boundary && has_digit && (hex_count >= 8 || (has_dash && hex_count >= 6))
}

fn json_line_template_hash(t: &str) -> u64 {
    let mut h = FnvStream::new();
    h.push_bytes(b"JSON:");
    let bytes = t.as_bytes();
    let max_len = bytes.len().min(4096);
    let mut i = 0;
    while i < max_len {
        if bytes[i] == b'"' {
            i += 1;
            let kstart = i;
            while i < max_len && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < max_len {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let key = &bytes[kstart..i];
            if i < max_len {
                i += 1;
            }
            let mut j = i;
            while j < max_len && bytes[j] == b' ' {
                j += 1;
            }
            if j < max_len && bytes[j] == b':' {
                h.push_bytes(key);
                h.push_byte(b'|');
                if key.eq_ignore_ascii_case(b"level")
                    || key.eq_ignore_ascii_case(b"severity")
                    || key.eq_ignore_ascii_case(b"status")
                    || key.eq_ignore_ascii_case(b"status_code")
                    || key.eq_ignore_ascii_case(b"code")
                    || key.eq_ignore_ascii_case(b"event")
                    || key.eq_ignore_ascii_case(b"type")
                {
                    j += 1;
                    while j < max_len && bytes[j] == b' ' {
                        j += 1;
                    }
                    let vstart = j;
                    while j < max_len && !matches!(bytes[j], b',' | b'}' | b' ') && (j - vstart) < 20 {
                        j += 1;
                    }
                    h.push_byte(b'=');
                    h.push_bytes(&bytes[vstart..j]);
                    h.push_byte(b'|');
                }
                i = j;
            }
        } else {
            i += 1;
        }
    }
    h.finish()
}

pub fn compute_template_freqs(lines: &[&str]) -> (Vec<u64>, Vec<f32>) {
    let n = lines.len().max(1);
    let mut hashes = Vec::with_capacity(lines.len());
    let mut counts: FastU64Map<usize> =
        FastU64Map::with_capacity_and_hasher(lines.len().min(1024), Default::default());
    for &l in lines {
        let h = line_template_hash(l);
        hashes.push(h);
        *counts.entry(h).or_insert(0) += 1;
    }
    let ratios: Vec<f32> = hashes
        .iter()
        .map(|h| (*counts.get(h).unwrap_or(&1) as f32) / (n as f32))
        .collect();
    (hashes, ratios)
}

fn is_standalone_frame_header(trimmed: &str) -> bool {
    (trimmed.starts_with("File \"") && trimmed.contains(", line "))
        || (trimmed.starts_with("at ") && trimmed.contains(':'))
}

fn is_vendor_or_stdlib_frame(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    low.contains("site-packages/")
        || low.contains("site-packages\\")
        || low.contains("/usr/lib/python")
        || low.contains("/usr/local/lib/python")
        || low.contains("/lib/python3.")
        || low.contains("\\lib\\python3.")
        || low.contains("/_pytest/")
        || low.contains("\\_pytest\\")
        || low.contains("/pluggy/")
        || low.contains("\\pluggy\\")
        || low.contains("unittest/")
        || low.contains("unittest\\")
        || low.contains("importlib")
        || low.contains("<frozen ")
        || low.contains("node_modules/")
        || low.contains("node_modules\\")
        || low.contains("node:internal/")
        || low.contains("node:internal\\")
        || low.contains("internal/modules/")
        || low.contains("internal\\modules\\")
        || low.contains("at java.base/")
        || low.contains("at sun.reflect.")
        || low.contains("at jdk.internal.")
        || low.contains("at org.junit.")
        || low.contains("at org.apache.maven.surefire.")
}

fn is_python_squiggle_or_ellipsis_line(t: &str) -> bool {
    if t.is_empty() {
        return false;
    }
    if t.bytes().all(|b| matches!(b, b'^' | b'~' | b' ')) {
        return true;
    }
    t.starts_with("...<") && t.ends_with(">...")
}

fn is_debug_trace_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    t.contains(" - DEBUG - ")
        || t.contains("[DEBUG]")
        || t.contains(" DEBUG ")
        || t.contains("[TRACE]")
        || t.contains(" - TRACE - ")
        || t.contains(" TRACE ")
        || t.starts_with("DEBUG ")
        || t.starts_with("DEBUG:")
        || t.starts_with("TRACE ")
        || t.contains("level=debug")
        || t.contains("level=trace")
        || t.contains("\"level\":\"debug\"")
        || t.contains("\"level\": \"debug\"")
}

fn try_compress_standalone_traceback(
    lines: &[&str],
    doc_focus: &DocFocus,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let t = lines[i].trim();
        if is_standalone_frame_header(t) {
            let start = i;
            i += 1;

            if t.starts_with("File \"") {
                while i < n {
                    let nt = lines[i].trim();
                    if nt.is_empty()
                        || is_standalone_frame_header(nt)
                        || nt.starts_with("Traceback")
                        || (!lines[i].starts_with("    ")
                            && !is_python_squiggle_or_ellipsis_line(nt))
                    {
                        break;
                    }
                    i += 1;
                }
            }
            frames.push((start, i));
        } else {
            i += 1;
        }
    }

    if frames.len() < 6 {
        return None;
    }

    let mut frame_sig_counts: FastU64Map<usize> = FastU64Map::default();
    let mut frame_tmpl_counts: FastU64Map<usize> = FastU64Map::default();
    let mut frame_sigs: Vec<u64> = Vec::with_capacity(frames.len());
    let mut frame_tmpls: Vec<u64> = Vec::with_capacity(frames.len());
    for &(fs, _) in &frames {
        let trimmed = lines[fs].trim();
        let sig = fnv1a64(trimmed.as_bytes());
        let tmpl = {
            let mut h = FnvStream::new();
            let bs = trimmed.as_bytes();
            let mut in_d = false;
            for &b in &bs[..bs.len().min(220)] {
                if b.is_ascii_digit() {
                    if !in_d {
                        h.push_byte(b'#');
                        in_d = true;
                    }
                } else {
                    in_d = false;
                    h.push_byte(b);
                }
            }
            h.finish()
        };
        frame_sigs.push(sig);
        frame_tmpls.push(tmpl);
        *frame_sig_counts.entry(sig).or_insert(0) += 1;
        *frame_tmpl_counts.entry(tmpl).or_insert(0) += 1;
    }

    let mut keep = vec![true; n];

    for &(fs, fe) in &frames {
        for k in fs..fe {
            keep[k] = false;
        }
    }

    let num_frames = frames.len();
    let mut seen_sig: FastU64Map<usize> = FastU64Map::default();
    let mut stripped_squiggles = 0usize;
    for (fidx, &(fs, fe)) in frames.iter().enumerate() {
        let sig = frame_sigs[fidx];
        let tmpl = frame_tmpls[fidx];
        let total = *frame_sig_counts.get(&sig).unwrap_or(&1);
        let tmpl_total = *frame_tmpl_counts.get(&tmpl).unwrap_or(&1);
        let seen = seen_sig.entry(sig).or_insert(0);
        *seen += 1;

        let is_head_or_tail = fidx < 2 || fidx + 3 >= num_frames;
        let low_hdr = lines[fs].to_ascii_lowercase();
        let is_vendor = is_vendor_or_stdlib_frame(lines[fs])
            || (num_frames >= 8
                && (low_hdr.contains("middleware")
                    || low_hdr.contains("/dispatch")
                    || low_hdr.contains("_dispatch")
                    || low_hdr.contains("/internal/")));
        let is_dup_recursion = (total >= 4 && *seen > 2) || (num_frames >= 8 && tmpl_total >= 4);
        let is_focused = !doc_focus.is_empty()
            && (fs..fe).any(|k| {
                let h = doc_focus.score_text(lines[k]);
                if is_dup_recursion || is_vendor {
                    h.has_rare_exact_t3
                } else {
                    h.has_rare_t2_or_t3 || h.score >= 2.5
                }
            });

        if is_head_or_tail || is_focused || (!is_vendor && !is_dup_recursion) {
            let is_final_frame = fidx + 1 == num_frames;
            for k in fs..fe {
                if !is_final_frame && is_python_squiggle_or_ellipsis_line(lines[k].trim()) {
                    stripped_squiggles += 1;
                    continue;
                }
                keep[k] = true;
            }
        }
    }

    let mut dropped = 0usize;
    let mut dropped_bytes = 0usize;
    for k in 0..n {
        if !keep[k] {
            dropped += 1;
            dropped_bytes += lines[k].len() + 1;
        }
    }
    if dropped < 5 || dropped_bytes < 120 {
        return None;
    }

    if stripped_squiggles > 0 {
        let raw_cap: usize = lines.iter().map(|l| l.len() + 1).sum();
        let handle = session.store_folded_lines(lines, None, 0, lines.len());
        let mut out = String::with_capacity(raw_cap.saturating_sub(dropped_bytes) + 96);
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
        out.push_str(&format_marker(&handle, dropped, "traceback frames"));
        return Some(out);
    }

    Some(emit_with_markers(lines, &keep, session, "traceback frames"))
}

pub fn compress_generic_lines(
    lines: &[&str],
    pins: &[bool],
    session: &mut Session,
    model: &crate::model::SalienceModel,
    category_id: u8,
) -> String {
    compress_generic_lines_with_stripped(lines, lines, pins, session, model, category_id, None)
}

pub fn compress_generic_lines_with_stripped(
    raw_lines: &[&str],
    stripped_lines: &[&str],
    pins: &[bool],
    session: &mut Session,
    model: &crate::model::SalienceModel,
    category_id: u8,
    qscores: Option<&crate::query::QueryScores>,
) -> String {
    let n = raw_lines.len();
    let total_bytes: usize = raw_lines.iter().map(|l| l.len() + 1).sum();
    let has_giant = raw_lines
        .iter()
        .any(|l| l.len() > crate::code_fold::GIANT_LINE_THRESHOLD);
    if (n <= 6 || (n <= 14 && total_bytes < 900)) && !has_giant {
        return raw_lines.join("\n");
    }
    if n <= 6 && has_giant {
        let doc_focus = session.build_doc_focus(stripped_lines);
        let joined = raw_lines.join("\n");
        return crate::code_fold::fold_giant_lines_in_text(&joined, &doc_focus, session)
            .unwrap_or(joined);
    }

    let same_slice = std::ptr::eq(raw_lines.as_ptr(), stripped_lines.as_ptr());
    let doc_focus = session.build_doc_focus(stripped_lines);

    if same_slice && n >= 24 && is_pretty_json_document(stripped_lines) {
        if let Some(folded_har) = try_compress_har_json(raw_lines, pins, &doc_focus, qscores, session) {
            return folded_har;
        }
    }

    if same_slice && is_pretty_json_document(stripped_lines) {
        if let Some(folded_arr) = try_compress_json_array_with_stripped(
            raw_lines,
            stripped_lines,
            pins,
            &doc_focus,
            qscores,
            false,
            session,
        ) {
            return folded_arr;
        }
        if n > 35 {
            if let Some(folded_json) = try_compress_pretty_json(raw_lines, pins, &doc_focus, session) {
                return folded_json;
            }
        }
    }

    if same_slice && n >= 24 && is_xml_or_html_document(stripped_lines) {
        if let Some(folded_xml) = try_compress_xml(raw_lines, pins, &doc_focus, session) {
            return folded_xml;
        }
    }

    if n >= 20 {
        if let Some(folded_tbl) =
            try_compress_table(raw_lines, stripped_lines, pins, &doc_focus, qscores, session)
        {
            return folded_tbl;
        }
    }

    if same_slice && n >= 18 {
        if let Some(folded_net) =
            try_compress_network_log(raw_lines, pins, &doc_focus, qscores, session)
        {
            return folded_net;
        }
    }

    if same_slice && n >= 16 {
        if let Some(folded_tb) = try_compress_standalone_traceback(raw_lines, &doc_focus, session) {
            return folded_tb;
        }
    }

    let is_debug: Vec<bool> = stripped_lines.iter().map(|l| is_debug_trace_line(l)).collect();
    let unpinned_debug_count = (0..n).filter(|&i| is_debug[i] && !pins[i]).count();
    let fold_debug_class = total_bytes >= 1000 && unpinned_debug_count >= 6;
    let last_unpinned_debug = if fold_debug_class {
        (0..n).rev().find(|&i| is_debug[i] && !pins[i])
    } else {
        None
    };

    let (hashes, _ratios) = compute_template_freqs(stripped_lines);
    let mut template_counts: FastU64Map<usize> =
        FastU64Map::with_capacity_and_hasher(n.min(1024), Default::default());
    let mut template_bytes: FastU64Map<usize> =
        FastU64Map::with_capacity_and_hasher(n.min(1024), Default::default());
    for (idx, &h) in hashes.iter().enumerate() {
        *template_counts.entry(h).or_insert(0) += 1;
        *template_bytes.entry(h).or_insert(0) += stripped_lines[idx].len();
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut rare_hits = vec![false; n];
    if !doc_focus.is_empty() || has_rich_q {
        for i in 0..n {
            let mut hit = false;
            if !doc_focus.is_empty() {
                let h = doc_focus.score_text(stripped_lines[i]);
                hit = h.has_rare_exact_t3 || h.score >= 4.5;
            }
            if !hit {
                if let Some(qs) = qscores {
                    if qs.has_rich_query && qs.query_found_count > 0 {
                        if qs.sole_witness[i] >= 0.9
                            || (qs.bm25_norm[i] >= 0.65 && qs.doc_bm25_gini >= 0.45)
                            || (qs.sub_bm25_norm[i] >= 0.78 && qs.doc_bm25_gini >= 0.45)
                        {
                            hit = true;
                        }
                    }
                }
            }
            rare_hits[i] = hit;
        }
    }

    let mut head_tail = vec![false; n];
    let mut first_head_hash: Option<u64> = None;
    let mut kept_head = 0usize;
    for i in 0..n {
        if !stripped_lines[i].trim().is_empty() {
            let h = hashes[i];
            let total_t = *template_counts.get(&h).unwrap_or(&1);
            if kept_head == 0 {
                head_tail[i] = true;
                first_head_hash = Some(h);
                kept_head = 1;
            } else {
                if (first_head_hash != Some(h) || total_t < 4)
                    && !(fold_debug_class && is_debug[i])
                {
                    head_tail[i] = true;
                }
                break;
            }
        }
    }
    let mut first_tail_hash: Option<u64> = None;
    let mut kept_tail = 0usize;
    for i in (0..n).rev() {
        if !stripped_lines[i].trim().is_empty() {
            let h = hashes[i];
            let total_t = *template_counts.get(&h).unwrap_or(&1);
            if kept_tail == 0 {
                head_tail[i] = true;
                first_tail_hash = Some(h);
                kept_tail = 1;
            } else if kept_tail == 1 {
                if (first_tail_hash != Some(h) || total_t < 4)
                    && !(fold_debug_class && is_debug[i])
                {
                    head_tail[i] = true;
                }
                kept_tail = 2;
                if (total_t >= 4 && first_tail_hash == Some(h))
                    || (fold_debug_class && is_debug[i])
                {
                    break;
                }
            } else {
                if total_t < 4 && !(fold_debug_class && is_debug[i]) {
                    head_tail[i] = true;
                }
                break;
            }
        }
    }

    let mut keep = vec![false; n];
    let outlier_pins = detect_numeric_outliers(stripped_lines, &hashes, &template_counts);
    let mut seen_per_template: FastU64Map<usize> =
        FastU64Map::with_capacity_and_hasher(n.min(1024), Default::default());
    let mut focus_rescued_per_template: FastU64Map<usize> = FastU64Map::default();
    let mut debug_kept_first = false;
    let mut dual_pred: Option<crate::model::DualPred> = None;
    let (mk_pin_thresh, mk_boost_thresh) = if model.is_v6() {
        (0.58f32, 0.30f32)
    } else {
        (0.90f32, 0.72f32)
    };
    let cat_str = match category_id {
        0 => "file_read",
        1 => "search",
        2 => "test",
        3 => "build",
        4 => "git",
        _ => "cmd_other",
    };
    let allow_model = model.loaded && (n > 50 || (n > 35 && total_bytes > 3000));
    let mut mk_rescued_per_template: FastU64Map<usize> = FastU64Map::default();
    let mut mk_rescued_total = 0usize;

    for i in 0..n {
        let h = hashes[i];
        if crate::shield::is_prompt_injection_line(stripped_lines[i].trim()) {
            continue;
        }
        if pins[i] || outlier_pins[i] {
            keep[i] = true;
            *seen_per_template.entry(h).or_insert(0) += 1;
            continue;
        }
        if head_tail[i] {
            keep[i] = true;
            if is_debug[i] {
                debug_kept_first = true;
            }
            *seen_per_template.entry(h).or_insert(0) += 1;
            continue;
        }

        let total_t = *template_counts.get(&h).unwrap_or(&1);
        let avg_len = *template_bytes.get(&h).unwrap_or(&0) / total_t.max(1);
        let is_rep = total_t >= 4 || (total_t >= 3 && avg_len >= 80);

        if rare_hits[i] {
            if is_rep {
                let cap = if total_t >= 8 { 2 } else { 3 };
                let fr = focus_rescued_per_template.entry(h).or_insert(0);
                if *fr < cap {
                    *fr += 1;
                    *seen_per_template.entry(h).or_insert(0) += 1;
                    keep[i] = true;
                    continue;
                }
            } else {
                *seen_per_template.entry(h).or_insert(0) += 1;
                keep[i] = true;
                continue;
            }
        }

        if fold_debug_class && is_debug[i] {
            if !debug_kept_first || last_unpinned_debug == Some(i) {
                debug_kept_first = true;
                keep[i] = true;
            }
            continue;
        }

        let seen_t = seen_per_template.entry(h).or_insert(0);
        *seen_t += 1;

        if is_rep && *seen_t > 1 {
            if allow_model && model.is_v6() && stripped_lines[i].len() <= 320 && mk_rescued_total < 4 {
                let dual = dual_pred.get_or_insert_with(|| {
                    model.predict_doc_dual_with_context(
                        stripped_lines,
                        cat_str,
                        &doc_focus,
                        Some(&doc_focus),
                        None,
                        None,
                        &[],
                    )
                });
                if dual.mk[i] >= mk_pin_thresh {
                    let mr = mk_rescued_per_template.entry(h).or_insert(0);
                    if *mr < 1 {
                        *mr += 1;
                        mk_rescued_total += 1;
                        keep[i] = true;
                    }
                }
            }
            continue;
        }

        if n > 50 || (n > 35 && total_bytes > 3000) {
            if allow_model {
                let dual = dual_pred.get_or_insert_with(|| {
                    model.predict_doc_dual_with_context(
                        stripped_lines,
                        cat_str,
                        &doc_focus,
                        Some(&doc_focus),
                        None,
                        None,
                        &[],
                    )
                });
                let sal_thresh = if n > 50 { 0.56 } else { 0.42 };
                if dual.sal[i] >= sal_thresh || dual.mk[i] >= mk_boost_thresh {
                    keep[i] = true;
                }
            }
        } else {
            keep[i] = true;
        }
    }

    emit_with_markers_raw(raw_lines, stripped_lines, &keep, session, "")
}

#[inline]
fn is_metric_field_name(key_lower: &str) -> bool {
    const EXACT_OR_SUB: &[&str] = &[
        "ms", "us", "ns", "sec", "dur", "latency", "elapsed", "time", "mem", "mb", "gb", "kb",
        "rss", "heap", "err", "drop", "retries", "retry", "lag", "queue", "depth", "cpu", "pct",
        "frame", "delay", "wait", "stall", "alloc", "gc", "rtt", "jitter", "slow", "timeout",
        "backoff", "pending", "backlog", "loss", "p95", "p99", "bytes", "size",
    ];

    if matches!(
        key_lower,
        "id" | "pid" | "tid" | "uid" | "gid" | "port" | "seq" | "idx" | "index" | "line" | "status" | "code"
    ) {
        return false;
    }
    for &kw in EXACT_OR_SUB {
        if key_lower == kw
            || key_lower.ends_with(kw)
            || key_lower.starts_with(kw)
            || (kw.len() >= 3 && key_lower.contains(kw))
        {
            return true;
        }
    }
    false
}

fn extract_metric_numeric_slots(line: &str, out: &mut Vec<(u64, f64)>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len().min(384);
    let mut i = 0usize;
    let mut unit_slot = 0u64;
    let mut key_buf = [0u8; 48];

    while i < n {
        let b = bytes[i];

        if b.is_ascii_alphabetic() || b == b'_' {
            let kstart = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-') {
                i += 1;
            }
            let klen = i - kstart;
            let mut sep = i;
            if sep < n && bytes[sep] == b'"' {
                sep += 1;
            }
            while sep < n && bytes[sep] == b' ' {
                sep += 1;
            }
            if klen >= 2 && klen <= 48 && sep < n && (bytes[sep] == b'=' || bytes[sep] == b':') {
                let mut vs = sep + 1;
                while vs < n && bytes[vs] == b' ' {
                    vs += 1;
                }
                if vs < n && (bytes[vs].is_ascii_digit() || (bytes[vs] == b'-' && vs + 1 < n && bytes[vs + 1].is_ascii_digit())) {
                    let mut ve = vs;
                    if bytes[ve] == b'-' {
                        ve += 1;
                    }
                    let mut dot_seen = false;
                    while ve < n {
                        if bytes[ve].is_ascii_digit() {
                            ve += 1;
                        } else if bytes[ve] == b'.' && !dot_seen {
                            dot_seen = true;
                            ve += 1;
                        } else {
                            break;
                        }
                    }

                    let after_ok = ve == n
                        || !matches!(bytes[ve], b':' | b'-' | b'/' | b'.');
                    if after_ok && ve > vs {
                        for k in 0..klen {
                            key_buf[k] = bytes[kstart + k].to_ascii_lowercase();
                        }
                        if let Ok(kstr) = std::str::from_utf8(&key_buf[..klen]) {
                            if is_metric_field_name(kstr) {
                                if let Ok(v) = line[vs..ve].parse::<f64>() {
                                    if v.is_finite() {
                                        let sh = fnv1a64(&key_buf[..klen]);
                                        out.push((sh, v));
                                    }
                                }
                            }
                        }
                        i = ve;
                        continue;
                    }
                }
            }
            continue;
        }

        if b.is_ascii_digit() && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t' | b'(' | b'[' | b',')) {
            let vs = i;
            let mut dot_seen = false;
            while i < n {
                if bytes[i].is_ascii_digit() {
                    i += 1;
                } else if bytes[i] == b'.' && !dot_seen {
                    dot_seen = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let ve = i;
            if ve < n {
                let ustart = ve;
                while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'%') && (i - ustart) < 4 {
                    i += 1;
                }
                let unit = &bytes[ustart..i];
                let is_unit = unit.eq_ignore_ascii_case(b"ms")
                    || unit.eq_ignore_ascii_case(b"us")
                    || unit.eq_ignore_ascii_case(b"ns")
                    || unit.eq_ignore_ascii_case(b"s")
                    || unit.eq_ignore_ascii_case(b"sec")
                    || unit.eq_ignore_ascii_case(b"kb")
                    || unit.eq_ignore_ascii_case(b"mb")
                    || unit.eq_ignore_ascii_case(b"gb")
                    || unit == b"%";
                let term_ok = i == n || !bytes[i].is_ascii_alphanumeric();
                if is_unit && term_ok {
                    if let Ok(v) = line[vs..ve].parse::<f64>() {
                        if v.is_finite() {
                            unit_slot += 1;
                            let mut hs = FnvStream::new();
                            hs.push_bytes(b"UNIT:");
                            hs.push_byte(unit_slot.min(255) as u8);
                            for &ub in unit {
                                hs.push_byte(ub.to_ascii_lowercase());
                            }
                            out.push((hs.finish(), v));
                        }
                    }
                }
            }
            continue;
        }
        i += 1;
    }
}

fn detect_numeric_outliers(
    lines: &[&str],
    hashes: &[u64],
    template_counts: &FastU64Map<usize>,
) -> Vec<bool> {
    let n = lines.len();
    let mut out_pins = vec![false; n];
    if n < 8 {
        return out_pins;
    }

    let mut slot_values: FastU64Map<Vec<(usize, f64)>> = FastU64Map::default();
    let mut slots_buf: Vec<(u64, f64)> = Vec::with_capacity(8);

    for i in 0..n {
        let th = hashes[i];
        if *template_counts.get(&th).unwrap_or(&0) < 8 {
            continue;
        }
        extract_metric_numeric_slots(lines[i], &mut slots_buf);
        for &(sh, val) in &slots_buf {
            let key = th.wrapping_mul(0x9e3779b97f4a7c15) ^ sh;
            slot_values.entry(key).or_default().push((i, val));
        }
    }

    for vals in slot_values.values() {
        let m = vals.len();
        if m < 8 {
            continue;
        }
        let mut sorted: Vec<f64> = vals.iter().map(|&(_, v)| v).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let median = sorted[m / 2];

        let trim = (m / 10).max(1).min(m / 4);
        let core = &sorted[trim..m - trim];
        let mut w_n = 0.0f64;
        let mut w_mean = 0.0f64;
        let mut w_m2 = 0.0f64;
        for &x in core {
            w_n += 1.0;
            let delta = x - w_mean;
            w_mean += delta / w_n;
            let delta2 = x - w_mean;
            w_m2 += delta * delta2;
        }
        let std = if w_n > 1.0 { (w_m2 / (w_n - 1.0)).sqrt() } else { 0.0 };
        let baseline = median.max(w_mean).max(0.0);

        let mut anomalies: Vec<(usize, f64)> = Vec::new();
        for &(line_idx, v) in vals {
            if v <= 0.0 {
                continue;
            }
            let diff = v - baseline;

            let clears_floor = diff >= 2.0 || (baseline >= 0.5 && v >= 5.0 * baseline);
            if !clears_floor {
                continue;
            }
            let is_5x = baseline > 1e-6 && v >= 5.0 * baseline;
            let is_4sig = if std > 1e-6 {
                (v - w_mean) > 4.0 * std && v > baseline * 1.75
            } else {

                diff >= 4.0 && (baseline <= 1e-6 || v >= 2.5 * baseline)
            };
            if is_5x || is_4sig {
                anomalies.push((line_idx, diff));
            }
        }

        if !anomalies.is_empty() && anomalies.len() * 5 <= m {
            let cap = (m / 10).max(3).min(12);
            if anomalies.len() > cap {
                anomalies.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                anomalies.truncate(cap);
            }
            for (idx, _) in anomalies {
                out_pins[idx] = true;
            }
        }
    }

    out_pins
}

fn is_pretty_json_document(lines: &[&str]) -> bool {
    let first = lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim())
        .unwrap_or("");
    let last = lines
        .iter()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim())
        .unwrap_or("");
    let first_is_single_obj =
        first.starts_with('{') && (first.ends_with('}') || first.ends_with("},"));
    if first_is_single_obj {
        return false;
    }
    (first == "{" && last == "}")
        || (first == "[" && last == "]")
        || (first.starts_with('{') && !first.ends_with('}') && last.ends_with('}'))
        || (first.starts_with('[') && !first.ends_with(']') && last.ends_with(']'))
}

fn json_indent(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ' || b == b'\t').count()
}

fn is_json_status_key(key: &[u8]) -> bool {
    key.eq_ignore_ascii_case(b"phase")
        || key.eq_ignore_ascii_case(b"status")
        || key.eq_ignore_ascii_case(b"state")
        || key.eq_ignore_ascii_case(b"level")
        || key.eq_ignore_ascii_case(b"severity")
        || key.eq_ignore_ascii_case(b"error")
        || key.eq_ignore_ascii_case(b"ok")
        || key.eq_ignore_ascii_case(b"healthy")
        || key.eq_ignore_ascii_case(b"ready")
        || key.eq_ignore_ascii_case(b"restarts")
        || key.eq_ignore_ascii_case(b"exitCode")
        || key.eq_ignore_ascii_case(b"exit_code")
        || key.eq_ignore_ascii_case(b"code")
        || key.eq_ignore_ascii_case(b"result")
}

fn json_object_signature(obj_lines: &[&str]) -> u64 {
    let mut h = FnvStream::new();
    h.push_bytes(b"JSON_OBJ:");
    for &line in obj_lines.iter().skip(1) {
        let t = line.trim();
        if !t.starts_with('"') {
            continue;
        }
        let bytes = t.as_bytes();
        let mut i = 1usize;
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
            } else {
                i += 1;
            }
        }
        if i >= bytes.len() {
            continue;
        }
        let key = &bytes[1..i];
        let mut j = i + 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b':' {
            continue;
        }
        h.push_bytes(key);
        h.push_byte(b'|');
        if is_json_status_key(key) {
            j += 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            let mut vend = bytes.len();
            while vend > j && matches!(bytes[vend - 1], b',' | b' ' | b'\t' | b'\r') {
                vend -= 1;
            }
            h.push_byte(b'=');
            h.push_bytes(&bytes[j..vend]);
            h.push_byte(b'|');
        }
    }
    h.finish()
}

fn match_json_object_at(
    lines: &[&str],
    start: usize,
    expected_ind: usize,
) -> Option<(usize, bool)> {
    let n = lines.len();
    if start >= n || json_indent(lines[start]) != expected_ind {
        return None;
    }
    let t0 = lines[start].trim();
    let is_obj_open = t0 == "{" || (t0.starts_with('"') && t0.ends_with(": {"));
    if !is_obj_open {
        return None;
    }
    let limit = (start + 300).min(n);
    for j in (start + 1)..limit {
        let t = lines[j].trim();
        if t.is_empty() {
            continue;
        }
        let ind = json_indent(lines[j]);
        if ind < expected_ind {
            return None;
        }
        if ind == expected_ind {
            if t == "}," {
                return Some((j + 1, true));
            } else if t == "}" {
                return Some((j + 1, false));
            } else {
                return None;
            }
        }
    }
    None
}

fn extract_json_kv_line(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if !t.starts_with('"') {
        return None;
    }
    let bytes = t.as_bytes();
    let mut i = 1usize;
    while i < bytes.len() && bytes[i] != b'"' {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
        } else {
            i += 1;
        }
    }
    if i >= bytes.len() {
        return None;
    }
    let key = &t[1..i];
    let mut j = i + 1;
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b':' {
        return None;
    }
    j += 1;
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
        j += 1;
    }
    let mut vend = bytes.len();
    while vend > j && matches!(bytes[vend - 1], b',' | b' ' | b'\t' | b'\r') {
        vend -= 1;
    }
    Some((key, &t[j..vend]))
}

fn json_object_has_error_or_warning(obj_lines: &[&str]) -> bool {
    for &line in obj_lines {
        let Some((key, val)) = extract_json_kv_line(line) else {
            continue;
        };
        let klow = key.to_ascii_lowercase();
        let vlow = val.to_ascii_lowercase();
        if matches!(
            klow.as_str(),
            "error"
                | "errors"
                | "err"
                | "warning"
                | "warnings"
                | "exception"
                | "trace"
                | "stack_trace"
                | "stacktrace"
        ) {
            if !matches!(vlow.as_str(), "null" | "false" | "\"\"" | "[]" | "{}" | "0" | "") {
                return true;
            }
        }
        if matches!(
            klow.as_str(),
            "status"
                | "state"
                | "level"
                | "severity"
                | "phase"
                | "result"
                | "ok"
                | "healthy"
                | "ready"
                | "statuscode"
                | "status_code"
                | "exitcode"
                | "exit_code"
                | "code"
        ) {
            if (klow == "ok" || klow == "healthy" || klow == "ready") && vlow == "false" {
                return true;
            }
            if vlow.contains("error")
                || vlow.contains("fail")
                || vlow.contains("crit")
                || vlow.contains("fatal")
                || vlow.contains("breach")
                || vlow.contains("timeout")
                || vlow.contains("denied")
                || vlow.contains("unhealthy")
                || vlow.contains("degraded")
                || vlow.contains("outage")
                || vlow.contains("crashloop")
                || vlow.contains("oomkilled")
                || vlow.contains("evicted")
            {
                return true;
            }
            if let Ok(code) = val.parse::<i64>() {
                if (klow == "exitcode" || klow == "exit_code") && code != 0 {
                    return true;
                }
                if (klow == "status" || klow == "statuscode" || klow == "status_code" || klow == "code")
                    && code >= 400
                {
                    return true;
                }
            }
        }
    }
    false
}

fn detect_json_run_mad_outliers(stripped: &[&str], run: &[(usize, usize)]) -> Vec<bool> {
    let m = run.len();
    let mut outlier_flags = vec![false; m];
    if m < 6 {
        return outlier_flags;
    }

    let mut field_vals: FastU64Map<Vec<(usize, f64)>> = FastU64Map::default();
    let mut seen_in_elem: Vec<u64> = Vec::with_capacity(16);

    for (idx, &(s, e)) in run.iter().enumerate() {
        seen_in_elem.clear();
        let base_ind = json_indent(stripped[s]);
        for &line in &stripped[s + 1..e.saturating_sub(1)] {

            let ind = json_indent(line);
            if ind > base_ind + 6 {
                continue;
            }
            let Some((key, val)) = extract_json_kv_line(line) else {
                continue;
            };
            if val.is_empty() || val.starts_with('"') || val.starts_with('{') || val.starts_with('[') {
                continue;
            }
            let Ok(v) = val.parse::<f64>() else {
                continue;
            };
            if !v.is_finite() {
                continue;
            }
            let kh = fnv1a64(key.as_bytes());
            if seen_in_elem.contains(&kh) {
                continue;
            }
            seen_in_elem.push(kh);
            field_vals.entry(kh).or_default().push((idx, v));
        }
    }

    let mut candidates: Vec<(usize, f64)> = Vec::new();
    for pairs in field_vals.values() {
        if pairs.len() < 6 || pairs.len() * 10 < m * 7 {
            continue;
        }
        let mut vals: Vec<f64> = pairs.iter().map(|&(_, v)| v).collect();
        let mid = vals.len() / 2;
        vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let med = vals[mid];

        let mut abs_devs: Vec<f64> = Vec::with_capacity(pairs.len());
        let mut non_med_cnt = 0usize;
        for &(_, v) in pairs {
            let d = (v - med).abs();
            if d > 1e-12 {
                non_med_cnt += 1;
            }
            abs_devs.push(d);
        }
        abs_devs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let mad = abs_devs[mid];

        let mut field_outliers: Vec<(usize, f64)> = Vec::new();
        if mad > 1e-12 {
            let thresh = 3.5 * mad;
            for &(idx, v) in pairs {
                let dev = (v - med).abs();
                if dev > thresh && (dev >= 1.5 || (med.abs() >= 0.5 && dev >= med.abs())) {
                    field_outliers.push((idx, dev / mad));
                }
            }
        } else if non_med_cnt > 0 && non_med_cnt * 5 <= pairs.len() {
            for &(idx, v) in pairs {
                let dev = (v - med).abs();
                if dev >= 2.0 && (med.abs() <= 1e-6 || v.abs() >= 2.5 * med.abs()) {
                    field_outliers.push((idx, dev));
                }
            }
        }

        if !field_outliers.is_empty() && field_outliers.len() * 5 <= pairs.len() {
            candidates.extend(field_outliers);
        }
    }

    if !candidates.is_empty() {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut pinned = 0usize;
        for (idx, _) in candidates {
            if !outlier_flags[idx] {
                outlier_flags[idx] = true;
                pinned += 1;
                if pinned >= 8 {
                    break;
                }
            }
        }
    }
    outlier_flags
}

fn extract_json_sample_keys(obj_lines: &[&str]) -> String {
    if obj_lines.is_empty() {
        return String::new();
    }
    let base_ind = json_indent(obj_lines[0]);
    let mut keys: Vec<&str> = Vec::with_capacity(4);
    for &line in obj_lines.iter().skip(1) {
        let ind = json_indent(line);
        if ind > base_ind && ind <= base_ind + 4 {
            if let Some((k, _)) = extract_json_kv_line(line) {
                if !k.is_empty() && k.len() <= 20 && !keys.contains(&k) {
                    keys.push(k);
                    if keys.len() >= 4 {
                        break;
                    }
                }
            }
        }
    }
    if keys.is_empty() {
        return String::new();
    }
    let joined = keys.join(",");
    let clean = crate::session::sanitize_summary_detail(&joined, 36);
    clean.replace('"', "'").replace('\\', "/")
}

pub(crate) fn try_compress_json_array_with_stripped(
    raw_lines: &[&str],
    stripped_lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&crate::query::QueryScores>,
    emit_valid_json_sentinel: bool,
    session: &mut Session,
) -> Option<String> {
    let n = raw_lines.len();
    if n < 14 || stripped_lines.len() != n {
        return None;
    }

    let mut keep = vec![true; n];

    struct FoldedRunMeta {
        start: usize,
        end: usize,
        is_map_entry: bool,
        sample_keys: String,
        item_starts: Vec<usize>,
    }
    let mut run_metas: Vec<FoldedRunMeta> = Vec::new();
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut i = 0usize;

    while i < n {
        let t0 = stripped_lines[i].trim();
        let is_arr_elem = t0 == "{";
        let is_map_entry = !is_arr_elem && t0.starts_with('"') && t0.ends_with(": {");
        if !is_arr_elem && !is_map_entry {
            i += 1;
            continue;
        }
        let ind = json_indent(stripped_lines[i]);

        if is_map_entry && ind <= 2 {
            i += 1;
            continue;
        }
        let Some((first_end, first_comma)) = match_json_object_at(stripped_lines, i, ind) else {
            i += 1;
            continue;
        };

        let mut run: Vec<(usize, usize)> = vec![(i, first_end)];
        let mut cur = first_end;
        let mut prev_had_comma = first_comma;

        while prev_had_comma && cur < n {
            let mut next = cur;
            while next < n && stripped_lines[next].trim().is_empty() {
                next += 1;
            }
            if next >= n {
                break;
            }
            if let Some((obj_end, has_comma)) = match_json_object_at(stripped_lines, next, ind) {
                run.push((next, obj_end));
                cur = obj_end;
                prev_had_comma = has_comma;
            } else {
                break;
            }
        }

        if run.len() >= 6 {
            let mut sigs: Vec<u64> = Vec::with_capacity(run.len());
            let mut sig_counts: FastU64Map<usize> = FastU64Map::default();
            for &(s, e) in &run {
                let sig = json_object_signature(&stripped_lines[s..e]);
                sigs.push(sig);
                *sig_counts.entry(sig).or_insert(0) += 1;
            }

            let mut dom_sig = 0u64;
            let mut dom_count = 0usize;
            for &sig in &sigs {
                let cnt = *sig_counts.get(&sig).unwrap_or(&0);
                if cnt > dom_count {
                    dom_count = cnt;
                    dom_sig = sig;
                }
            }

            if dom_count >= 4 {

                let arr_focus_opt = if !doc_focus.is_empty() {
                    Some(session.build_block_focus(stripped_lines, &run))
                } else {
                    None
                };

                let mad_outliers = detect_json_run_mad_outliers(stripped_lines, &run);

                let mut q_bm25_hits = vec![false; run.len()];
                let mut q_bm25_hit_cnt = 0usize;
                if has_rich_q {
                    if let Some(qs) = qscores {
                        for (idx, &(s, e)) in run.iter().enumerate() {
                            if (s..e).any(|k| qs.bm25_norm[k] >= 0.55 || qs.sub_bm25_norm[k] >= 0.65) {
                                q_bm25_hits[idx] = true;
                                q_bm25_hit_cnt += 1;
                            }
                        }
                    }
                }
                let bm25_is_discriminative = q_bm25_hit_cnt > 0 && q_bm25_hit_cnt <= (run.len() / 5).max(2);

                let mut minor_kept = 0usize;
                let mut repeated_minor_exemplar: FastU64Map<bool> = FastU64Map::default();
                let mut any_folded_in_run = false;

                for (idx, &(s, e)) in run.iter().enumerate() {
                    let is_edge = idx < 2 || idx + 1 == run.len();
                    let is_err_or_warn = json_object_has_error_or_warning(&stripped_lines[s..e]);
                    let has_pin = (s..e).any(|k| pins[k]);
                    let is_mad_outlier = mad_outliers[idx];

                    let has_arr_focus = arr_focus_opt.as_ref().map_or(false, |af| {
                        (s..e).any(|k| {
                            let h = af.score_text(stripped_lines[k]);
                            h.has_rare_exact_t3 || h.score >= 3.0
                        })
                    });
                    let has_sole_q = has_rich_q
                        && qscores.map_or(false, |qs| (s..e).any(|k| qs.sole_witness[k] >= 0.70));
                    let has_disc_q = bm25_is_discriminative && q_bm25_hits[idx];

                    let keep_minority = if sigs[idx] != dom_sig {
                        let sc = *sig_counts.get(&sigs[idx]).unwrap_or(&0);
                        if sc >= 4 {
                            let ex = repeated_minor_exemplar.entry(sigs[idx]).or_insert(false);
                            if !*ex {
                                *ex = true;
                                minor_kept += 1;
                                true
                            } else {
                                false
                            }
                        } else if minor_kept < 12 {
                            minor_kept += 1;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if !(is_edge
                        || is_err_or_warn
                        || has_pin
                        || is_mad_outlier
                        || has_arr_focus
                        || has_sole_q
                        || has_disc_q
                        || keep_minority)
                    {
                        for k in s..e {
                            keep[k] = false;
                        }
                        any_folded_in_run = true;
                    }
                }

                if any_folded_in_run {
                    let sample_keys = extract_json_sample_keys(&stripped_lines[run[0].0..run[0].1]);
                    let item_starts: Vec<usize> = run.iter().map(|&(s, _)| s).collect();
                    run_metas.push(FoldedRunMeta {
                        start: run[0].0,
                        end: run.last().unwrap().1,
                        is_map_entry,
                        sample_keys,
                        item_starts,
                    });
                }
            }
            i = cur;
        } else {
            i += 1;
        }
    }

    let mut k = 1usize;
    while k + 1 < n {
        if keep[k] && stripped_lines[k].trim().is_empty() && !keep[k - 1] {
            let bs = k;
            while k < n && keep[k] && stripped_lines[k].trim().is_empty() {
                k += 1;
            }
            if k < n && !keep[k] && (bs..k).all(|m| !pins[m]) {
                for m in bs..k {
                    keep[m] = false;
                }
            }
        } else {
            k += 1;
        }
    }

    let mut dropped = 0usize;
    let mut dropped_bytes = 0usize;
    for idx in 0..n {
        if !keep[idx] {
            dropped += 1;
            dropped_bytes += raw_lines[idx].len() + 1;
        }
    }
    if dropped < 10 || dropped_bytes < 220 {
        return None;
    }

    let whole_wm = session.pending_blob_watermark();
    let whole_nh = session.next_handle;
    if !emit_valid_json_sentinel {
        let out = emit_with_markers_raw(raw_lines, stripped_lines, &keep, session, "similar JSON items");
        let raw_bytes: usize = raw_lines.iter().map(|l| l.len() + 1).sum();
        if out.len() + 32 >= raw_bytes {
            session.truncate_pending_blobs(whole_wm, whole_nh);
            return None;
        }
        return Some(out);
    }

    let orig_bytes: usize = raw_lines.iter().map(|l| l.len() + 1).sum();
    let est_cap = orig_bytes.saturating_sub(dropped_bytes) + 256;
    let mut out = String::with_capacity(est_cap);
    let mut first_out = true;
    let mut idx = 0usize;
    while idx < n {
        if keep[idx] {
            if !first_out {
                out.push('\n');
            }
            out.push_str(raw_lines[idx]);
            first_out = false;
            idx += 1;
        } else {
            let start = idx;
            while idx < n && !keep[idx] {
                idx += 1;
            }
            let span_bytes: usize = raw_lines[start..idx].iter().map(|l| l.len() + 1).sum();
            let omitted_bytes = span_bytes.saturating_sub(1);
            let meta_opt = run_metas
                .iter()
                .find(|m| start >= m.start && idx <= m.end);
            let folded_items = meta_opt
                .map(|m| {
                    m.item_starts
                        .iter()
                        .filter(|&&s| s >= start && s < idx)
                        .count()
                })
                .unwrap_or(0)
                .max(1);
            let is_map_entry = meta_opt.map_or(false, |m| m.is_map_entry);
            let keys_hint = meta_opt.map(|m| m.sample_keys.as_str()).unwrap_or("");
            let ind_len = json_indent(stripped_lines[start]);
            let ind_str = &stripped_lines[start][..ind_len];
            let last_ne = (start..idx)
                .rev()
                .find(|&li| !stripped_lines[li].trim().is_empty())
                .unwrap_or(idx - 1);
            let comma = if stripped_lines[last_ne].trim().ends_with(',') {
                ","
            } else {
                ""
            };

            let wm = session.pending_blob_watermark();
            let saved_nh = session.next_handle;
            let handle = session.store_folded_lines(raw_lines, None, start, idx);

            let mut sentinel = String::with_capacity(ind_len + 96);
            sentinel.push_str(ind_str);
            if is_map_entry {
                sentinel.push_str("\"_pare_folded_");
                sentinel.push_str(&handle);
                sentinel.push_str("\": \"");
            } else {
                sentinel.push_str("{\"_pare_folded\": \"");
            }
            push_usize(&mut sentinel, folded_items);
            sentinel.push_str(" similar JSON items");
            if !keys_hint.is_empty() {
                sentinel.push_str(" (keys: ");
                sentinel.push_str(keys_hint);
                sentinel.push(')');
            }
            sentinel.push_str(" | pare recall ");
            sentinel.push_str(&handle);
            if is_map_entry {
                sentinel.push('"');
            } else {
                sentinel.push_str("\"}");
            }
            sentinel.push_str(comma);

            if sentinel.len() < omitted_bytes {
                if !first_out {
                    out.push('\n');
                }
                out.push_str(&sentinel);
                first_out = false;
            } else {
                session.truncate_pending_blobs(wm, saved_nh);
                for &l in &raw_lines[start..idx] {
                    if !first_out {
                        out.push('\n');
                    }
                    out.push_str(l);
                    first_out = false;
                }
            }
        }
    }

    if out.len() + 32 >= orig_bytes {
        session.truncate_pending_blobs(whole_wm, whole_nh);
        return None;
    }
    Some(out)
}

fn try_compress_pretty_json(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();

    let mut items: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let ind = lines[i].bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        let t = lines[i].trim();
        if (2..=6).contains(&ind) && t == "{" {
            let start = i;
            let mut j = i + 1;
            while j < n {
                let ji = lines[j].bytes().take_while(|&b| b == b' ' || b == b'\t').count();
                let jt = lines[j].trim();
                if ji == ind && (jt == "}" || jt == "},") {
                    items.push((start, j + 1));
                    i = j + 1;
                    break;
                }
                j += 1;
            }
            if j >= n {
                break;
            }
            continue;
        }
        i += 1;
    }

    if items.len() >= 4 {
        let mut keep = vec![false; n];

        let first_item_s = items[0].0;
        let last_item_e = items.last().unwrap().1;
        for k in 0..first_item_s.min(12) {
            keep[k] = true;
        }
        for k in last_item_e..n {
            keep[k] = true;
        }
        for (idx, &(s, e)) in items.iter().enumerate() {
            let has_pin = (s..e).any(|k| pins[k]);
            let has_focus = !doc_focus.is_empty()
                && (s..e).any(|k| {
                    let h = doc_focus.score_text(lines[k]);
                    h.has_rare_exact_t3 || h.score >= 4.0
                });
            if idx == 0 || idx + 1 == items.len() || has_pin || has_focus {
                for k in s..e {
                    keep[k] = true;
                }
            }
        }
        return Some(emit_with_markers(lines, &keep, session, "JSON items"));
    }

    None
}

fn is_xml_or_html_document(lines: &[&str]) -> bool {
    let first = lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim())
        .unwrap_or("");
    let starts_markup = first.starts_with("<?xml")
        || first.starts_with("<!DOCTYPE")
        || first.starts_with("<!doctype")
        || first.starts_with("<!--")
        || extract_xml_open_tag(first).is_some();
    if !starts_markup {
        return false;
    }
    let mut non_empty = 0usize;
    let mut tag_lines = 0usize;
    for &l in lines.iter().take(80) {
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        non_empty += 1;
        if t.starts_with('<') || t.ends_with('>') {
            tag_lines += 1;
        }
    }
    non_empty >= 10 && (tag_lines * 100 / non_empty) >= 35
}

fn extract_xml_open_tag(trimmed: &str) -> Option<&str> {
    let b = trimmed.as_bytes();
    if b.len() < 3 || b[0] != b'<' || !b[1].is_ascii_alphabetic() {
        return None;
    }
    let mut end = 2;
    while end < b.len()
        && (b[end].is_ascii_alphanumeric() || matches!(b[end], b'-' | b'_' | b':' | b'.'))
    {
        end += 1;
    }
    if end < b.len() && matches!(b[end], b'>' | b' ' | b'\t' | b'/' | b'\r') {
        Some(&trimmed[1..end])
    } else if end == b.len() {

        Some(&trimmed[1..end])
    } else {
        None
    }
}

fn line_contains_xml_close_tag(trimmed: &str, tag: &str) -> bool {
    let tb = trimmed.as_bytes();
    let tagb = tag.as_bytes();
    let need = tagb.len() + 3;
    if tb.len() < need {
        return false;
    }
    for i in 0..=tb.len() - need {
        if tb[i] == b'<'
            && tb[i + 1] == b'/'
            && &tb[i + 2..i + 2 + tagb.len()] == tagb
            && tb[i + 2 + tagb.len()] == b'>'
        {
            return true;
        }
    }
    false
}

fn line_opens_xml_tag(trimmed: &str, tag: &str) -> bool {
    let tb = trimmed.as_bytes();
    let tagb = tag.as_bytes();
    if tb.len() < tagb.len() + 1 || tb[0] != b'<' || &tb[1..1 + tagb.len()] != tagb {
        return false;
    }
    let after = 1 + tagb.len();
    let boundary = after == tb.len() || matches!(tb[after], b'>' | b' ' | b'\t' | b'/');
    boundary && !trimmed.ends_with("/>") && !line_contains_xml_close_tag(trimmed, tag)
}

fn is_html_void_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

pub(crate) fn try_compress_xml_lines(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    session: &mut Session,
) -> Option<String> {
    try_compress_xml(lines, pins, doc_focus, session)
}

#[inline(never)]
fn try_compress_xml(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();

    let mut groups: FastU64Map<(usize, Vec<(usize, usize)>)> = FastU64Map::default();
    let mut prop_containers: Vec<(usize, usize)> = Vec::new();

    for i in 0..n {
        let t = lines[i].trim();
        let Some(tag) = extract_xml_open_tag(t) else {
            continue;
        };
        let ind = lines[i].bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        let is_single = t.ends_with("/>") || is_html_void_tag(tag) || line_contains_xml_close_tag(t, tag);

        let block_end = if is_single {
            Some(i + 1)
        } else {

            let mut depth = 1usize;
            let limit = (i + 120).min(n);
            let mut found = None;
            for j in (i + 1)..limit {
                let jt = lines[j].trim();
                if line_opens_xml_tag(jt, tag) {
                    depth += 1;
                }
                if line_contains_xml_close_tag(jt, tag) {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        found = Some(j + 1);
                        break;
                    }
                }
            }
            found
        };

        if let Some(end) = block_end {
            if tag.eq_ignore_ascii_case("properties") && end > i + 7 {
                prop_containers.push((i, end));
            }
            let key = fnv1a64(tag.as_bytes()).wrapping_mul(0x9e3779b97f4a7c15) ^ (ind as u64);
            let entry = groups.entry(key).or_insert_with(|| (ind, Vec::new()));

            if entry.1.last().map_or(true, |&(_, prev_e)| i >= prev_e) {
                entry.1.push((i, end));
            }
        }
    }

    let mut keep = vec![true; n];

    let mut ordered_groups: Vec<(usize, Vec<(usize, usize)>)> = groups
        .into_values()
        .filter(|(_, blocks)| blocks.len() >= 3)
        .collect();
    crate::session::heapsort_by(&mut ordered_groups, |a, b| {
        (a.0, a.1[0].0).cmp(&(b.0, b.1[0].0))
    });

    for (_ind, blocks) in ordered_groups {

        let active: Vec<(usize, usize)> = blocks.into_iter().filter(|&(s, _)| keep[s]).collect();
        if active.len() < 3 {
            continue;
        }
        let keep_first = if active.len() >= 4 { 1 } else { 2 };
        for (idx, &(s, e)) in active.iter().enumerate() {
            let has_pin = (s..e).any(|k| pins[k]);
            let has_focus = !doc_focus.is_empty()
                && (s..e).any(|k| {
                    let h = doc_focus.score_text(lines[k]);
                    h.has_rare_exact_t3 || h.score >= 3.5
                });
            if idx >= keep_first && !has_pin && !has_focus {
                for k in s..e {
                    keep[k] = false;
                }
            }
        }
    }

    for (ps, pe) in prop_containers {
        if !keep[ps] {
            continue;
        }
        let mut children: Vec<usize> = Vec::new();
        for k in (ps + 1)..(pe - 1) {
            let kt = lines[k].trim();
            if let Some(ctag) = extract_xml_open_tag(kt) {
                if kt.ends_with("/>") || line_contains_xml_close_tag(kt, ctag) {
                    children.push(k);
                }
            }
        }
        if children.len() >= 6 {
            for (idx, &k) in children.iter().enumerate() {
                let has_focus = !doc_focus.is_empty() && {
                    let h = doc_focus.score_text(lines[k]);
                    h.has_rare_exact_t3 || h.score >= 3.5
                };
                if idx >= 2 && !pins[k] && !has_focus {
                    keep[k] = false;
                }
            }
        }
    }

    for i in 1..n.saturating_sub(1) {
        if keep[i] && !pins[i] && lines[i].trim().is_empty() && !keep[i - 1] && !keep[i + 1] {
            keep[i] = false;
        }
    }

    let mut dropped = 0usize;
    let mut dropped_bytes = 0usize;
    for i in 0..n {
        if !keep[i] {
            dropped += 1;
            dropped_bytes += lines[i].len() + 1;
        }
    }
    if dropped < 6 || dropped_bytes < 180 {
        return None;
    }

    Some(emit_with_markers(lines, &keep, session, "XML elements"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableKind {
    Psql,
    MysqlBox,
    UnicodeBox,
    Markdown,
    Csv,
    Tsv,
}

struct DetectedTable {
    kind: TableKind,
    header_idx: usize,
    data_rows: Vec<usize>,
    num_cols: usize,
}

fn is_psql_sep_line(t: &str) -> bool {
    t.len() >= 5
        && t.contains('+')
        && t.contains('-')
        && t.bytes().all(|b| matches!(b, b'-' | b'+' | b' '))
}

fn is_mysql_border_line(t: &str) -> bool {
    t.len() >= 5
        && t.starts_with('+')
        && t.ends_with('+')
        && t.contains('-')
        && t.bytes().all(|b| matches!(b, b'+' | b'-' | b'='))
}

fn is_unicode_top_border(t: &str) -> bool {
    t.starts_with('┌') || t.starts_with('╭') || t.starts_with('╔')
}

fn is_unicode_mid_border(t: &str) -> bool {
    t.starts_with('├') || t.starts_with('╠')
}

fn is_unicode_bot_border(t: &str) -> bool {
    t.starts_with('└') || t.starts_with('╰') || t.starts_with('╚')
}

fn is_unicode_row(t: &str) -> bool {
    (t.starts_with('│') && t.ends_with('│')) || (t.starts_with('║') && t.ends_with('║'))
}

fn is_markdown_table_sep(t: &str) -> bool {
    if !t.contains('|') || !t.contains('-') {
        return false;
    }
    let trimmed = t.trim().trim_matches('|');
    let mut cell_cnt = 0usize;
    for part in trimmed.split('|') {
        let c = part.trim();
        if c.len() < 2 || !c.contains('-') || !c.bytes().all(|b| b == b'-' || b == b':') {
            return false;
        }
        cell_cnt += 1;
    }
    cell_cnt >= 2
}

fn split_csv_cells<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut start = 0usize;
    let mut in_q = false;
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'"' {
            if in_q && i + 1 < n && bytes[i + 1] == b'"' {
                i += 2;
                continue;
            }
            in_q = !in_q;
        } else if bytes[i] == b',' && !in_q {
            let cell = line[start..i].trim();
            let cell = cell
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(cell)
                .trim();
            out.push(cell);
            start = i + 1;
            if out.len() >= 64 {
                return;
            }
        }
        i += 1;
    }
    let cell = line[start..n].trim();
    let cell = cell
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(cell)
        .trim();
    out.push(cell);
}

fn split_table_cells<'a>(line: &'a str, kind: TableKind, out: &mut Vec<&'a str>) {
    out.clear();
    let t = line.trim();
    match kind {
        TableKind::Psql => {
            for part in t.split('|') {
                out.push(part.trim());
                if out.len() >= 64 {
                    break;
                }
            }
        }
        TableKind::MysqlBox | TableKind::Markdown => {
            let inner = t.strip_prefix('|').unwrap_or(t);
            let inner = inner.strip_suffix('|').unwrap_or(inner);
            for part in inner.split('|') {
                out.push(part.trim());
                if out.len() >= 64 {
                    break;
                }
            }
        }
        TableKind::UnicodeBox => {
            let sep = if t.starts_with('║') { '║' } else { '│' };
            let inner = t.strip_prefix(sep).unwrap_or(t);
            let inner = inner.strip_suffix(sep).unwrap_or(inner);
            for part in inner.split(sep) {
                out.push(part.trim());
                if out.len() >= 64 {
                    break;
                }
            }
        }
        TableKind::Tsv => {
            for part in line.split('\t') {
                out.push(part.trim());
                if out.len() >= 64 {
                    break;
                }
            }
        }
        TableKind::Csv => split_csv_cells(line, out),
    }
}

fn detect_table(lines: &[&str]) -> Option<DetectedTable> {
    let n = lines.len();
    if n < 20 {
        return None;
    }
    let scan_lim = n.min(24);
    let mut cells: Vec<&str> = Vec::with_capacity(32);

    for i in 0..scan_lim.saturating_sub(3) {
        let t0 = lines[i].trim();
        let t1 = lines[i + 1].trim();
        let t2 = lines[i + 2].trim();
        if is_mysql_border_line(t0)
            && t1.starts_with('|')
            && t1.ends_with('|')
            && is_mysql_border_line(t2)
        {
            split_table_cells(t1, TableKind::MysqlBox, &mut cells);
            let num_cols = cells.len();
            if num_cols >= 2 {
                let mut data_rows = Vec::new();
                for j in (i + 3)..n {
                    let tj = lines[j].trim();
                    if is_mysql_border_line(tj) {
                        break;
                    }
                    if tj.starts_with('|') && tj.ends_with('|') {
                        data_rows.push(j);
                    } else if !tj.is_empty() {
                        break;
                    }
                }
                if data_rows.len() >= 18 {
                    return Some(DetectedTable {
                        kind: TableKind::MysqlBox,
                        header_idx: i + 1,
                        data_rows,
                        num_cols,
                    });
                }
            }
        }
    }

    for i in 0..scan_lim.saturating_sub(3) {
        if is_unicode_top_border(lines[i].trim()) {
            let mut header_idx = None;
            let mut mid_idx = None;
            for j in (i + 1)..(i + 5).min(n) {
                let tj = lines[j].trim();
                if header_idx.is_none() && is_unicode_row(tj) {
                    header_idx = Some(j);
                } else if is_unicode_mid_border(tj) {
                    mid_idx = Some(j);
                    break;
                }
            }
            if let (Some(hidx), Some(midx)) = (header_idx, mid_idx) {
                split_table_cells(lines[hidx], TableKind::UnicodeBox, &mut cells);
                let num_cols = cells.len();
                if num_cols >= 2 {
                    let mut data_rows = Vec::new();
                    for j in (midx + 1)..n {
                        let tj = lines[j].trim();
                        if is_unicode_bot_border(tj) {
                            break;
                        }
                        if is_unicode_row(tj) {
                            data_rows.push(j);
                        } else if !tj.is_empty() && !is_unicode_mid_border(tj) {
                            break;
                        }
                    }
                    if data_rows.len() >= 18 {
                        return Some(DetectedTable {
                            kind: TableKind::UnicodeBox,
                            header_idx: hidx,
                            data_rows,
                            num_cols,
                        });
                    }
                }
            }
        }
    }

    for i in 1..scan_lim {
        let sep = lines[i].trim();
        let hdr = lines[i - 1].trim();
        if is_psql_sep_line(sep) && hdr.contains('|') {
            split_table_cells(hdr, TableKind::Psql, &mut cells);
            let num_cols = cells.len();
            let expected_pipes = hdr.bytes().filter(|&b| b == b'|').count();
            if num_cols >= 2 && expected_pipes >= 1 {
                let mut data_rows = Vec::new();
                for j in (i + 1)..n {
                    let tj = lines[j].trim();
                    if tj.is_empty()
                        || (tj.starts_with('(') && tj.contains("row"))
                        || tj.starts_with("Time:")
                    {
                        break;
                    }
                    let pipes = tj.bytes().filter(|&b| b == b'|').count();
                    if pipes == expected_pipes {
                        data_rows.push(j);
                    } else if pipes == 0 {
                        break;
                    }
                }
                if data_rows.len() >= 18 {
                    return Some(DetectedTable {
                        kind: TableKind::Psql,
                        header_idx: i - 1,
                        data_rows,
                        num_cols,
                    });
                }
            }
        }
    }

    for i in 1..scan_lim {
        let sep = lines[i].trim();
        let hdr = lines[i - 1].trim();
        if is_markdown_table_sep(sep) && hdr.contains('|') {
            split_table_cells(hdr, TableKind::Markdown, &mut cells);
            let num_cols = cells.len();
            if num_cols >= 2 {
                let mut data_rows = Vec::new();
                for j in (i + 1)..n {
                    let tj = lines[j].trim();
                    if tj.is_empty() || !tj.contains('|') {
                        break;
                    }
                    data_rows.push(j);
                }
                if data_rows.len() >= 20 {
                    return Some(DetectedTable {
                        kind: TableKind::Markdown,
                        header_idx: i - 1,
                        data_rows,
                        num_cols,
                    });
                }
            }
        }
    }

    if n >= 31 {
        let first_ne = (0..n.min(4)).find(|&i| !lines[i].trim().is_empty())?;
        let hdr = lines[first_ne].trim();
        if hdr.starts_with('{')
            || hdr.starts_with('[')
            || hdr.starts_with('<')
            || hdr.starts_with("//")
            || hdr.starts_with("/*")
            || hdr.starts_with("fn ")
            || hdr.starts_with("def ")
            || hdr.contains(": ")
        {
            return None;
        }
        for kind in [TableKind::Tsv, TableKind::Csv] {
            let delim_ok = match kind {
                TableKind::Tsv => lines[first_ne].bytes().filter(|&b| b == b'\t').count() >= 2,
                TableKind::Csv => lines[first_ne].bytes().filter(|&b| b == b',').count() >= 2,
                _ => false,
            };
            if !delim_ok {
                continue;
            }
            split_table_cells(lines[first_ne], kind, &mut cells);
            let num_cols = cells.len();
            if !(3..=64).contains(&num_cols) {
                continue;
            }

            let mut probe_ne = 0usize;
            let mut probe_ok = 0usize;
            for j in (first_ne + 1)..(first_ne + 33).min(n) {
                if lines[j].trim().is_empty() {
                    continue;
                }
                probe_ne += 1;
                split_table_cells(lines[j], kind, &mut cells);
                if cells.len() == num_cols {
                    probe_ok += 1;
                }
            }
            if probe_ne < 15 || probe_ok * 10 < probe_ne * 8 {
                continue;
            }
            let mut data_rows = Vec::with_capacity(n.saturating_sub(first_ne + 1));
            let mut exact_match = 0usize;
            let mut non_empty = 0usize;
            for j in (first_ne + 1)..n {
                if lines[j].trim().is_empty() {
                    continue;
                }
                non_empty += 1;
                split_table_cells(lines[j], kind, &mut cells);
                if cells.len() == num_cols {
                    exact_match += 1;
                    data_rows.push(j);
                } else if cells.len() + 1 == num_cols || cells.len() == num_cols + 1 {
                    data_rows.push(j);
                }
            }
            if data_rows.len() >= 30 && non_empty > 0 && exact_match * 10 >= non_empty * 8 {
                return Some(DetectedTable {
                    kind,
                    header_idx: first_ne,
                    data_rows,
                    num_cols,
                });
            }
        }
    }

    None
}

fn parse_table_number(cell: &str) -> Option<f64> {
    let mut s = cell.trim();
    if s.is_empty() || s.len() > 32 {
        return None;
    }
    if let Some(rest) = s
        .strip_prefix('$')
        .or_else(|| s.strip_prefix('€'))
        .or_else(|| s.strip_prefix('£'))
        .or_else(|| s.strip_prefix('+'))
    {
        s = rest.trim_start();
    }
    for suf in ["ms", "us", "ns", "KB", "MB", "GB", "%", "s", "B"] {
        if let Some(rest) = s.strip_suffix(suf) {
            if rest.as_bytes().last().map_or(false, |b| b.is_ascii_digit()) {
                s = rest.trim_end();
                break;
            }
        }
    }
    if s.is_empty() {
        return None;
    }
    if !s.contains(',') {
        let v = s.parse::<f64>().ok()?;
        return v.is_finite().then_some(v);
    }

    if s.contains(' ') {
        return None;
    }
    let cleaned: String = s.chars().filter(|&c| c != ',').collect();
    let v = cleaned.parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn classify_cell_anomaly(cell: &str, is_status_col: bool) -> u8 {
    let t = cell.trim();
    if t.is_empty() {
        return 0;
    }
    if t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("nil")
        || t.eq_ignore_ascii_case("none")
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("<null>")
        || t == "\\N"
    {
        return 1;
    }
    if t.eq_ignore_ascii_case("error")
        || t.eq_ignore_ascii_case("err")
        || t.eq_ignore_ascii_case("fail")
        || t.eq_ignore_ascii_case("failed")
        || t.eq_ignore_ascii_case("failure")
        || t.eq_ignore_ascii_case("critical")
        || t.eq_ignore_ascii_case("crit")
        || t.eq_ignore_ascii_case("fatal")
        || t.eq_ignore_ascii_case("breach")
        || t.eq_ignore_ascii_case("timeout")
        || t.eq_ignore_ascii_case("panic")
        || t.eq_ignore_ascii_case("unhealthy")
        || t.eq_ignore_ascii_case("denied")
        || t.eq_ignore_ascii_case("rejected")
    {
        return 2;
    }
    if is_status_col && matches!(t, "500" | "502" | "503" | "504" | "429") {
        return 3;
    }
    if t.len() <= 64 {
        let up = t.to_ascii_uppercase();
        if up.contains("ERROR")
            || up.contains("FAIL")
            || up.contains("CRITICAL")
            || up.contains("BREACH")
            || up.contains("TIMEOUT")
            || up.contains("EXCEPTION")
        {
            return 2;
        }
    }
    0
}

fn fmt_compact_stat(v: f64) -> String {
    if v.abs() >= 100.0 || (v.fract().abs() < 1e-6) {
        format!("{:.0}", v)
    } else {
        format!("{:.2}", v)
    }
}

pub(crate) fn try_compress_table(
    raw_lines: &[&str],
    stripped_lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&crate::query::QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let table = detect_table(stripped_lines)?;
    let n = raw_lines.len();
    let num_data = table.data_rows.len();
    let max_cols = table.num_cols.min(32);

    let mut header_cells: Vec<&str> = Vec::with_capacity(max_cols);
    split_table_cells(stripped_lines[table.header_idx], table.kind, &mut header_cells);

    let mut keep = vec![true; n];
    for &li in &table.data_rows {
        keep[li] = false;
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut query_hits: Vec<(usize, f32)> = Vec::new();
    let mut matched_query_rows = 0usize;
    for &li in &table.data_rows {
        let mut is_q_or_f = false;
        if !doc_focus.is_empty() {
            let h = doc_focus.score_text(stripped_lines[li]);
            if h.has_rare_exact_t3 || h.score >= 4.0 {
                is_q_or_f = true;
            }
        }
        if !is_q_or_f && has_rich_q {
            if let Some(qs) = qscores {
                if qs.sole_witness[li] >= 0.50 {
                    is_q_or_f = true;
                } else if qs.bm25_norm[li] >= 0.75
                    || (qs.bm25_norm[li] >= 0.45 && qs.sub_bm25_norm[li] >= 0.75)
                {
                    let sc = qs.bm25_norm[li] + 0.5 * qs.sub_bm25_norm[li];
                    query_hits.push((li, sc));
                }
            }
        }
        if is_q_or_f {
            keep[li] = true;
            matched_query_rows += 1;
        } else if pins[li] {
            keep[li] = true;
        }
    }
    if query_hits.len() <= 16 {
        matched_query_rows += query_hits.len();
        for (li, _) in query_hits {
            keep[li] = true;
        }
    } else {
        query_hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        matched_query_rows += 12;
        for (li, _) in query_hits.into_iter().take(12) {
            keep[li] = true;
        }
    }

    let is_focused_delimited =
        matches!(table.kind, TableKind::Csv | TableKind::Tsv) && has_rich_q && matched_query_rows > 0;
    let head_keep = if is_focused_delimited { 1 } else { 5 };
    let tail_keep = if is_focused_delimited { 1 } else { 2 };
    for pos in 0..head_keep.min(num_data) {
        keep[table.data_rows[pos]] = true;
    }
    for pos in num_data.saturating_sub(tail_keep)..num_data {
        keep[table.data_rows[pos]] = true;
    }

    let num_track_cols = max_cols.min(16);
    let is_status_col: Vec<bool> = (0..max_cols)
        .map(|c| {
            let h = header_cells.get(c).copied().unwrap_or("").to_ascii_lowercase();
            h.contains("status") || h.contains("code") || h.contains("http") || h.contains("resp")
        })
        .collect();

    let mut anom_counts: Vec<[usize; 3]> = vec![[0; 3]; max_cols];
    let mut anom_rows: Vec<[Vec<usize>; 3]> = (0..max_cols)
        .map(|_| [Vec::new(), Vec::new(), Vec::new()])
        .collect();
    let mut col_nums: Vec<Vec<(usize, f64)>> = (0..num_track_cols).map(|_| Vec::new()).collect();

    let mut row_cells: Vec<&str> = Vec::with_capacity(max_cols);
    for (rpos, &li) in table.data_rows.iter().enumerate() {
        split_table_cells(stripped_lines[li], table.kind, &mut row_cells);
        for c in 0..max_cols {
            let cell = row_cells.get(c).copied().unwrap_or("");
            let ak = classify_cell_anomaly(cell, is_status_col[c]);
            if ak > 0 {
                let b = (ak - 1) as usize;
                anom_counts[c][b] += 1;
                if anom_rows[c][b].len() < 12 {
                    anom_rows[c][b].push(rpos);
                }
            }
            if c < num_track_cols && ak != 1 {
                if let Some(v) = parse_table_number(cell) {
                    col_nums[c].push((rpos, v));
                }
            }
        }
    }

    let mut pinned_anom_rows = 0usize;
    for c in 0..max_cols {
        for b in 0..3 {
            let cnt = anom_counts[c][b];
            if cnt == 0 {
                continue;
            }
            if cnt * 100 < num_data * 15 {
                for &rpos in anom_rows[c][b].iter().take(8) {
                    if pinned_anom_rows >= 14 {
                        break;
                    }
                    let li = table.data_rows[rpos];
                    if !keep[li] {
                        keep[li] = true;
                        pinned_anom_rows += 1;
                    }
                }
            }
        }
    }

    let mut outlier_candidates: Vec<(usize, f64)> = Vec::new();
    let mut best_stat_hint: Option<(f64, String)> = None;
    let mut numeric_cols_checked = 0usize;

    for c in 0..num_track_cols {
        if numeric_cols_checked >= 8 {
            break;
        }
        let pairs = &col_nums[c];
        if pairs.len() < 15 || pairs.len() * 10 < num_data * 7 {
            continue;
        }
        numeric_cols_checked += 1;

        let mut vals: Vec<f64> = pairs.iter().map(|&(_, v)| v).collect();
        let mid = vals.len() / 2;
        vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let med = vals[mid];

        let mut max_v = f64::NEG_INFINITY;
        let mut abs_devs: Vec<f64> = Vec::with_capacity(pairs.len());
        let mut sum_dev = 0.0f64;
        let mut non_med_cnt = 0usize;
        for &(_, v) in pairs {
            if v > max_v {
                max_v = v;
            }
            let d = (v - med).abs();
            sum_dev += d;
            if d > 1e-12 {
                non_med_cnt += 1;
            }
            abs_devs.push(d);
        }
        abs_devs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let mad = abs_devs[mid];
        let mean_dev = sum_dev / (pairs.len() as f64);

        let mut col_outliers = 0usize;
        if mad > 1e-12 {
            let thresh = 3.5 * mad;
            for &(rpos, v) in pairs {
                let dev = (v - med).abs();
                if dev > thresh {
                    outlier_candidates.push((rpos, dev / mad));
                    col_outliers += 1;
                }
            }
        } else if non_med_cnt > 0 && non_med_cnt * 100 < pairs.len() * 10 {

            let spike_floor = (3.5 * mean_dev).max(2.0 * med.abs().max(1.0));
            for &(rpos, v) in pairs {
                let dev = (v - med).abs();
                if dev > spike_floor {
                    outlier_candidates.push((rpos, dev / mean_dev.max(1e-9)));
                    col_outliers += 1;
                }
            }
        }

        let cname = header_cells.get(c).copied().unwrap_or("");
        let cname_low = cname.to_ascii_lowercase();
        let is_id_col = cname_low == "id"
            || cname_low.ends_with("_id")
            || cname_low == "row"
            || cname_low == "idx"
            || cname_low == "index"
            || cname_low == "seq";
        if !is_id_col && !cname.is_empty() {
            let score = (col_outliers as f64) * 10.0 + (max_v - med).abs() / med.abs().max(1.0);
            let hint_str = format!(
                "{} p50={} max={}",
                crate::session::sanitize_hint(cname, 20),
                fmt_compact_stat(med),
                fmt_compact_stat(max_v)
            );
            if best_stat_hint.as_ref().map_or(true, |(bs, _)| score > *bs) {
                best_stat_hint = Some((score, hint_str));
            }
        }
    }

    let max_outliers = if is_focused_delimited { 1 } else { 6 };
    outlier_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut pinned_outliers = 0usize;
    for (rpos, _) in outlier_candidates {
        if pinned_outliers >= max_outliers {
            break;
        }
        let li = table.data_rows[rpos];
        if !keep[li] {
            keep[li] = true;
            pinned_outliers += 1;
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 8 {
        return None;
    }

    let mut hint = format!("table {}x{}", num_data, table.num_cols);
    if let Some((_, col_stat)) = best_stat_hint {
        hint.push_str("; ");
        hint.push_str(&col_stat);
    }
    if pinned_anom_rows > 0 || pinned_outliers > 0 {
        hint.push_str("; ");
        if pinned_anom_rows > 0 {
            hint.push_str(&format!("{} anomalies", pinned_anom_rows));
            if pinned_outliers > 0 {
                hint.push_str(&format!(", {} outliers pinned", pinned_outliers));
            } else {
                hint.push_str(" pinned");
            }
        } else {
            hint.push_str(&format!("{} outliers pinned", pinned_outliers));
        }
    }
    let safe_hint = crate::session::sanitize_summary_detail(&hint, 96);

    let orig_bytes: usize = raw_lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers_raw(raw_lines, stripped_lines, &keep, session, &safe_hint);
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

fn is_static_asset_url_or_mime(low: &str) -> bool {
    let url_part = low.split('?').next().unwrap_or(low);
    url_part.ends_with(".js")
        || url_part.ends_with(".mjs")
        || url_part.ends_with(".css")
        || url_part.ends_with(".png")
        || url_part.ends_with(".jpg")
        || url_part.ends_with(".jpeg")
        || url_part.ends_with(".gif")
        || url_part.ends_with(".webp")
        || url_part.ends_with(".ico")
        || url_part.ends_with(".svg")
        || url_part.ends_with(".woff")
        || url_part.ends_with(".woff2")
        || url_part.ends_with(".ttf")
        || url_part.ends_with(".eot")
        || url_part.ends_with(".map")
        || low.contains(".js?")
        || low.contains(".css?")
        || low.contains(".png?")
        || low.contains(".woff2")
        || low.contains(".svg?")
        || low.contains("favicon")
        || low.contains("fonts.googleapis.com")
        || low.contains("fonts.gstatic.com")
        || low.contains("google-analytics.com")
        || low.contains("googletagmanager.com")
        || low.contains("image/")
        || low.contains("font/")
        || low.contains("text/css")
        || low.contains("application/javascript")
        || low.contains("text/javascript")
}

pub(crate) fn try_compress_har_json(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&crate::query::QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 24 {
        return None;
    }
    let mut saw_entries = None;
    let mut saw_log_or_har = false;
    let mut saw_req_or_resp = false;
    for (i, &l) in lines.iter().enumerate().take(n.min(120)) {
        let t = l.trim();
        if t.starts_with("\"entries\"") && t.contains('[') {
            saw_entries = Some(i);
        }
        if t.starts_with("\"log\"")
            || t.starts_with("\"startedDateTime\"")
            || t.starts_with("\"timings\"")
            || t.contains("\"creator\"")
        {
            saw_log_or_har = true;
        }
        if t.starts_with("\"request\"") || t.starts_with("\"response\"") {
            saw_req_or_resp = true;
        }
    }
    let entries_line = saw_entries?;
    if !saw_log_or_har || !saw_req_or_resp {
        return None;
    }

    let mut cur = entries_line + 1;
    while cur < n && lines[cur].trim() != "{" {
        if lines[cur].trim().starts_with(']') {
            return None;
        }
        cur += 1;
    }
    if cur >= n {
        return None;
    }
    let entry_ind = json_indent(lines[cur]);
    let mut entries: Vec<(usize, usize)> = Vec::new();
    while cur < n {
        while cur < n && lines[cur].trim().is_empty() {
            cur += 1;
        }
        if cur >= n || lines[cur].trim().starts_with(']') {
            break;
        }
        if let Some((e_end, has_comma)) = match_json_object_at(lines, cur, entry_ind) {
            entries.push((cur, e_end));
            cur = e_end;
            if !has_comma {
                break;
            }
        } else {
            break;
        }
    }
    if entries.len() < 4 {
        return None;
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut keep = vec![true; n];
    let mut static_folded = 0usize;
    let mut kept_entries = 0usize;

    for &(s, e) in &entries {
        let mut status: Option<u32> = None;
        let mut time_ms: f64 = 0.0;
        let mut is_static = false;
        let mut is_error = false;
        let mut is_focused = false;

        for k in s..e {
            let t = lines[k].trim();
            if pins[k] {
                is_focused = true;
            }
            if !is_focused && !doc_focus.is_empty() {
                let h = doc_focus.score_text(t);
                if h.has_rare_exact_t3 || h.score >= 3.0 {
                    is_focused = true;
                }
            }
            if !is_focused && has_rich_q {
                if let Some(qs) = qscores {
                    if qs.bm25_norm[k] >= 0.45
                        || qs.sub_bm25_norm[k] >= 0.55
                        || qs.sole_witness[k] >= 0.70
                    {
                        is_focused = true;
                    }
                }
            }
            if let Some(rest) = t.strip_prefix("\"status\":") {
                let num = rest.trim().trim_end_matches(',').trim();
                if let Ok(code) = num.parse::<u32>() {
                    status = Some(code);
                    if code >= 400 || code == 0 {
                        is_error = true;
                    }
                }
            } else if let Some(rest) = t.strip_prefix("\"time\":") {
                let num = rest.trim().trim_end_matches(',').trim();
                if let Ok(ms) = num.parse::<f64>() {
                    if ms > time_ms {
                        time_ms = ms;
                    }
                }
            } else if t.starts_with("\"url\":") || t.starts_with("\"mimeType\":") {
                let low = t.to_ascii_lowercase();
                if is_static_asset_url_or_mime(&low) {
                    is_static = true;
                }
            } else if t.contains("\"_error\"")
                || t.contains("\"error\":")
                || t.contains("ERR_")
                || t.contains("CORS")
            {
                let low = t.to_ascii_lowercase();
                if !low.contains("\"error\": null")
                    && !low.contains("\"error\":null")
                    && !low.contains("\"error\": false")
                {
                    is_error = true;
                }
            }
        }

        let is_ok_status = matches!(status, Some(200 | 204 | 304));
        let is_slow = time_ms >= 1000.0;
        let must_keep = is_error || is_slow || is_focused || (!is_static && !is_ok_status);
        if must_keep {
            kept_entries += 1;
        } else if is_static && is_ok_status {
            for k in s..e {
                keep[k] = false;
            }
            static_folded += 1;
        } else if kept_entries >= 2 && entries.len() >= 8 {
            for k in s..e {
                keep[k] = false;
            }
        } else {
            kept_entries += 1;
        }
    }

    if kept_entries == 0 && !entries.is_empty() {
        let (s, e) = entries[0];
        for k in s..e {
            keep[k] = true;
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 8 {
        return None;
    }
    let hint = if static_folded > 0 {
        format!("HAR {} static 200/304 entries", static_folded)
    } else {
        "HAR 200 network entries".to_string()
    };
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, &hint);
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

fn extract_http_status_from_net_line(t: &str) -> Option<u32> {
    for tok in t.split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | '(' | ')' | ',' | ';')) {
        let tok = tok
            .strip_prefix("status=")
            .or_else(|| tok.strip_prefix("status:"))
            .unwrap_or(tok);
        if tok.len() == 3 && tok.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(code) = tok.parse::<u32>() {
                if (100..=599).contains(&code) {
                    return Some(code);
                }
            }
        }
    }
    None
}

fn line_has_slow_latency_ms(t: &str) -> bool {
    let bytes = t.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let s = i;
            let mut dot = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !dot)) {
                if bytes[i] == b'.' {
                    dot = true;
                }
                i += 1;
            }
            if let Ok(v) = t[s..i].parse::<f64>() {
                let rest = t[i..].trim_start();
                if (rest.starts_with("ms") || rest.starts_with("MS")) && v >= 1000.0 {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn try_compress_network_log(
    lines: &[&str],
    pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&crate::query::QueryScores>,
    session: &mut Session,
) -> Option<String> {
    let n = lines.len();
    if n < 18 {
        return None;
    }
    let mut net_lines = 0usize;
    let mut static_ok_lines = 0usize;

    let is_net_req = |t: &str| -> bool {
        t.contains("GET ")
            || t.contains("POST ")
            || t.contains("PUT ")
            || t.contains("DELETE ")
            || t.contains("PATCH ")
            || t.contains("OPTIONS ")
            || t.contains("HEAD ")
            || t.contains("[network]")
            || t.contains("http://")
            || t.contains("https://")
    };

    for &l in lines.iter().take(60) {
        let t = l.trim();
        if is_net_req(t) {
            net_lines += 1;
            let code = extract_http_status_from_net_line(t);
            if matches!(code, Some(200 | 204 | 304)) {
                let low = t.to_ascii_lowercase();
                if is_static_asset_url_or_mime(&low) {
                    static_ok_lines += 1;
                }
            }
        }
    }
    if net_lines < 12 || static_ok_lines < 6 {
        return None;
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let mut keep = vec![true; n];
    let mut kept_static_exemplar = false;

    for i in 0..n {
        if i < 2 || i + 2 >= n || pins[i] {
            continue;
        }
        let t = lines[i].trim();
        let low = t.to_ascii_lowercase();
        let code = extract_http_status_from_net_line(t);
        let is_err_or_console = matches!(code, Some(c) if c >= 400)
            || low.contains("err_")
            || low.contains("cors")
            || low.contains("failed")
            || low.contains("aborted")
            || low.contains("timeout")
            || low.contains("[error]")
            || low.contains("console.error")
            || low.contains("uncaught")
            || low.contains("typeerror")
            || low.contains("referenceerror")
            || line_has_slow_latency_ms(t);
        if is_err_or_console {
            continue;
        }
        let focused = (!doc_focus.is_empty() && {
            let h = doc_focus.score_text(t);
            h.has_rare_exact_t3 || h.score >= 3.0
        }) || (has_rich_q
            && qscores.map_or(false, |qs| {
                qs.bm25_norm[i] >= 0.45
                    || qs.sub_bm25_norm[i] >= 0.55
                    || qs.sole_witness[i] >= 0.70
            }));
        if focused {
            continue;
        }
        if is_net_req(t) && matches!(code, Some(200 | 204 | 304)) && is_static_asset_url_or_mime(&low)
        {
            if !kept_static_exemplar {
                kept_static_exemplar = true;
            } else {
                keep[i] = false;
            }
        }
    }

    let dropped = (0..n).filter(|&i| !keep[i]).count();
    if dropped < 5 {
        return None;
    }
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_with_markers(lines, &keep, session, "static 200/304 asset requests");
    if out.len() + 32 >= orig_bytes {
        return None;
    }
    Some(out)
}

pub fn emit_with_markers(
    lines: &[&str],
    keep: &[bool],
    session: &mut Session,
    detail_hint: &str,
) -> String {
    emit_with_markers_raw(lines, lines, keep, session, detail_hint)
}

pub fn emit_with_markers_raw(
    lines: &[&str],
    stripped: &[&str],
    keep: &[bool],
    session: &mut Session,
    detail_hint: &str,
) -> String {
    let n = lines.len();
    if n == 0 {
        return String::new();
    }
    let est_cap: usize = lines
        .iter()
        .enumerate()
        .filter(|&(idx, _)| keep[idx])
        .map(|(_, l)| l.len() + 1)
        .sum::<usize>()
        + 256;
    let mut out = String::with_capacity(est_cap);
    let mut first = true;
    let mut i = 0;
    while i < n {
        if keep[i] {
            if !first {
                out.push('\n');
            }
            out.push_str(lines[i]);
            first = false;
            i += 1;
        } else {
            let start = i;
            while i < n && !keep[i] {
                i += 1;
            }
            let count = i - start;
            let span_bytes: usize = lines[start..i].iter().map(|l| l.len() + 1).sum();
            let omitted_bytes = span_bytes.saturating_sub(1);
            if count < 3 || span_bytes < 105 {
                for &l in &lines[start..i] {
                    if !first {
                        out.push('\n');
                    }
                    out.push_str(l);
                    first = false;
                }
            } else {
                let wm = session.pending_blob_watermark();
                let saved_nh = session.next_handle;
                let handle = session.store_folded_lines(lines, None, start, i);
                let eff_hint = if detail_hint == "passing tests" {
                    let has_compiler_warn = stripped[start..i].iter().any(|l| {
                        let t = l.trim_start();
                        t.starts_with("warning:")
                            || t.starts_with("warning[")
                            || t.starts_with("--> ")
                            || t.starts_with("= note:")
                    });
                    let has_pass_test = stripped[start..i].iter().any(|l| {
                        l.ends_with("... ok")
                            || l.contains(" PASSED")
                            || l.trim_start().starts_with("✓ ")
                            || l.trim_start().starts_with("Passed ")
                    });
                    if has_compiler_warn && !has_pass_test {
                        "compiler warnings"
                    } else {
                        detail_hint
                    }
                } else {
                    detail_hint
                };

                let use_verified_log = eff_hint.is_empty()
                    || matches!(
                        eff_hint,
                        "passing tests" | "compiler warnings" | "build output" | "test output" | "command output" | "logs"
                    );
                let primary_detail = if use_verified_log {
                    crate::session::summarize_verified_log_span(&stripped[start..i], eff_hint)
                } else {
                    crate::session::sanitize_summary_detail(eff_hint, 64)
                };

                let marker = format_marker(&handle, count, &primary_detail);
                let chosen = if marker.len() < omitted_bytes {
                    Some(marker)
                } else {
                    let fallback_detail = if !eff_hint.is_empty() {
                        crate::session::sanitize_summary_detail(eff_hint, 32)
                    } else {
                        let mut d = String::with_capacity(20);
                        d.push('L');
                        push_usize(&mut d, start + 1);
                        d.push('-');
                        push_usize(&mut d, i);
                        d
                    };
                    let m2 = format_marker(&handle, count, &fallback_detail);
                    if m2.len() < omitted_bytes {
                        Some(m2)
                    } else {
                        let bare = format_marker(&handle, count, "");
                        if bare.len() < omitted_bytes {
                            Some(bare)
                        } else {
                            None
                        }
                    }
                };

                if let Some(m) = chosen {
                    if !first {
                        out.push('\n');
                    }
                    out.push_str(&m);
                    first = false;
                } else {
                    session.truncate_pending_blobs(wm, saved_nh);
                    for &l in &lines[start..i] {
                        if !first {
                            out.push('\n');
                        }
                        out.push_str(l);
                        first = false;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndjson_is_not_pretty_json_and_clusters_trailing_comma_objects() {
        let ndjson = vec![
            "{\"ts\":\"2025-11-28T06:50:40Z\",\"level\":\"info\",\"msg\":\"ok1\"}",
            "{\"ts\":\"2025-11-28T06:50:41Z\",\"level\":\"info\",\"msg\":\"ok2\"}",
        ];
        assert!(!is_pretty_json_document(&ndjson));

        let h1 = line_template_hash("  {\"id\": 1, \"status\": \"ok\"},");
        let h2 = line_template_hash("  {\"id\": 2, \"status\": \"ok\"},");
        assert_eq!(h1, h2);
    }

    #[test]
    fn peak_pareto_one_exemplar_clustering_keeps_single_exemplar_and_pins() {
        let mut sess = Session::load("test_1_exemplar_v3");
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = Vec::new();
        for i in 0..40 {
            owned.push(format!(
                "2025-11-28T06:50:{:02}Z INFO request_id=req_{:04} path=/api/v1/items/{} status=200 duration_ms=12",
                i % 60, i, i
            ));
        }
        owned.insert(20, "2025-11-28T06:50:20Z ERROR database connection timeout after 5000ms".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("ERROR database connection timeout"));
        assert!(out.contains("pare recall "));
        let info_kept = out.lines().filter(|l| l.contains("status=200")).count();
        assert!(info_kept <= 3, "expected <= 3 repetitive INFO exemplars+tail, got {}", info_kept);
    }

    #[test]
    fn xml_pom_folds_repetitive_dependencies_preserving_structure_and_focus() {
        let mut sess = Session::load("test_xml_pom_v3");
        sess.boost_focus_from_text("tinkerpop gremlin-core", 2.0);
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = vec![
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>".to_string(),
            "<project>".to_string(),
            "    <modelVersion>4.0.0</modelVersion>".to_string(),
            "    <dependencies>".to_string(),
        ];
        for i in 0..15 {
            owned.push("        <dependency>".to_string());
            if i == 9 {
                owned.push("            <groupId>org.apache.tinkerpop</groupId>".to_string());
                owned.push("            <artifactId>gremlin-core</artifactId>".to_string());
            } else {
                owned.push(format!("            <groupId>com.example.dep{}</groupId>", i));
                owned.push(format!("            <artifactId>module-{}</artifactId>", i));
            }
            owned.push("            <version>1.2.3</version>".to_string());
            owned.push("        </dependency>".to_string());
            owned.push(String::new());
        }
        owned.push("    </dependencies>".to_string());
        owned.push("</project>".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("<?xml version=\"1.0\""));
        assert!(out.contains("<dependencies>"));
        assert!(out.contains("gremlin-core"), "focused dependency must be kept");
        assert!(out.contains("com.example.dep0"), "first exemplar dependency must be kept");
        assert!(!out.contains("com.example.dep4"), "unfocused middle dependencies should fold");
        assert!(out.contains("XML elements"));
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(red >= 0.65, "expected >=65% XML reduction, got {:.1}%", red * 100.0);
    }

    #[test]
    fn url_and_embedded_digits_share_template_hash() {
        let u1 = line_template_hash(
            "npm http fetch GET 200 https://registry.npmjs.org/mod-001/-/mod-001-1.0.0.tgz 14ms",
        );
        let u2 = line_template_hash(
            "npm http fetch GET 200 https://registry.npmjs.org/mod-259/-/mod-259-1.0.0.tgz 89ms",
        );
        assert_eq!(u1, u2);

        let raw1 = line_template_hash("https://registry.npmjs.org/mod-001/-/mod-001-1.0.0.tgz");
        let raw2 = line_template_hash("https://registry.npmjs.org/mod-259/-/mod-259-1.0.0.tgz");
        assert_eq!(raw1, raw2);

        let e1 = line_template_hash("worker-pool-001 node12_shard3 mod-001-1 level=info status=200");
        let e2 = line_template_hash("worker-pool-042 node99_shard7 mod-259-8 level=info status=200");
        let e3 = line_template_hash("worker-pool-042 node99_shard7 mod-259-8 level=error status=500");
        assert_eq!(e1, e2);
        assert_ne!(e1, e3);
    }

    #[test]
    fn pretty_json_array_folds_homogeneous_pods_and_keeps_anomalous_verbatim() {
        let mut sess = Session::load("test_json_array_pods_v31");
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = vec!["{".to_string(), "  \"items\": [".to_string()];
        for i in 0..20 {
            let comma = if i + 1 < 20 { "," } else { "" };
            let (phase, restarts) = if i == 11 {
                ("CrashLoopBackOff", 7)
            } else {
                ("Running", 0)
            };
            owned.push("    {".to_string());
            owned.push(format!("      \"pod\": \"worker-pool-{:03}\",", i));
            owned.push("      \"namespace\": \"production\",".to_string());
            owned.push(format!("      \"phase\": \"{}\",", phase));
            owned.push(format!("      \"restarts\": {}", restarts));
            owned.push(format!("    }}{}", comma));
        }
        owned.push("  ]".to_string());
        owned.push("}".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("worker-pool-000"), "first pod must be kept verbatim");
        assert!(out.contains("worker-pool-001"), "second pod must be kept verbatim");
        assert!(out.contains("worker-pool-019"), "last pod must be kept verbatim");
        assert!(out.contains("worker-pool-011"), "anomalous pod must be kept verbatim");
        assert!(out.contains("\"phase\": \"CrashLoopBackOff\""), "anomalous phase must be kept verbatim");
        assert!(out.contains("\"restarts\": 7"), "anomalous restarts must be kept verbatim");
        assert!(!out.contains("worker-pool-005"), "middle normal pod should fold");
        assert!(out.contains("similar JSON items"));
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(
            red >= 0.70,
            "expected >=70% reduction on 20-item pod JSON array, got {:.1}%",
            red * 100.0
        );
    }

    #[test]
    fn env_pre_equals_digit_clustering_compresses_numbered_vars() {
        let mut sess = Session::load("test_env_digit_cluster_v4");
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = Vec::new();
        for i in 0..75 {
            owned.push(format!(
                "APP_SHARD_URL_{:02}=postgres://db-{:02}.internal:5432/service_{:02}",
                i, i, i
            ));
        }
        owned.push("DATABASE_PRIMARY_URL=postgres://primary.internal:5432/prod".to_string());
        let h0 = line_template_hash(&owned[0]);
        let h74 = line_template_hash(&owned[74]);
        assert_eq!(h0, h74, "pre-`=` numbered env keys must share template hash");

        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("DATABASE_PRIMARY_URL="));
        assert!(out.contains("pare recall "));
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(red >= 0.85, "expected >=85% reduction on 75 numbered env vars, got {:.1}%", red * 100.0);
    }

    #[test]
    fn small_debug_log_folds_when_over_1kb() {
        let mut sess = Session::load("test_small_debug_v4");
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = Vec::new();
        for i in 0..14 {
            owned.push(format!(
                "2025-11-28 12:00:{:02},000 - dagster.daemon.sensor_{} - DEBUG - unique_payload_{}_evaluating_asset_partition_metadata_with_extra_padding_to_exceed_two_hundred_bytes_0123456789abcdef0123456789",
                i, i, i
            ));
        }
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("pare recall "));
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(red >= 0.70, "expected >=70% reduction on 14 verbose DEBUG lines, got {:.1}%", red * 100.0);
    }

    #[test]
    fn python313_squiggle_traceback_strips_non_final_decorations() {
        let mut sess = Session::load("test_py313_squiggle_v4");
        let model = crate::model::SalienceModel::load_embedded();
        let mut owned = vec!["Traceback (most recent call last):".to_string()];
        for i in 0..8 {
            owned.push(format!("  File \"src/module_{}.py\", line {}, in func_{}", i, 10 + i, i));
            owned.push(format!("    value = compute_step_{}(input_payload_arg, context_obj)", i));
            owned.push("            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~".to_string());
        }
        owned.push("ValueError: invalid shard configuration".to_string());
        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("ValueError: invalid shard configuration"));
        assert!(out.contains("src/module_7.py"));
        assert!(out.contains("pare recall "));
        let squiggle_cnt = out.lines().filter(|l| l.trim().starts_with("~~~~")).count();
        assert_eq!(squiggle_cnt, 1, "only final frame squiggle should survive");
    }

    #[test]
    fn w4_3_sql_ascii_table_mad_outlier_and_null_anomalies() {
        let dir = std::env::temp_dir().join(format!("pare-w43-tbl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sess = Session::new_for_test(dir.clone());
        let model = crate::model::SalienceModel::load_embedded();

        let mut owned = vec![
            " id | service          | status | latency_ms | amount_cents ".to_string(),
            "----+------------------+--------+------------+--------------".to_string(),
        ];
        for i in 1..=80 {
            if i == 33 {
                owned.push(" 33 | billing-worker   | NULL   |         44 |         4900 ".to_string());
            } else if i == 47 {
                owned.push(" 47 | checkout-api     | ERROR  |         51 |         5100 ".to_string());
            } else if i == 61 {

                owned.push(" 61 | ledger-sync      | OK     |      98450 |       998500 ".to_string());
            } else {
                owned.push(format!(
                    " {:2} | svc-shard-{:02}     | OK     | {:10} | {:12} ",
                    i,
                    i,
                    40 + (i % 5),
                    4800 + (i % 7) * 50
                ));
            }
        }
        owned.push("(80 rows)".to_string());

        let lines: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Log);
        let out = compress_generic_lines(&lines, &pins, &mut sess, &model, 5);

        assert!(out.contains("id | service"), "header must survive verbatim");
        assert!(out.contains("(80 rows)"), "footer must survive verbatim");
        assert!(out.contains(" 33 | billing-worker   | NULL"), "minority NULL anomaly must survive verbatim");
        assert!(out.contains(" 47 | checkout-api     | ERROR"), "minority ERROR anomaly must survive verbatim");
        assert!(out.contains(" 61 | ledger-sync      | OK     |      98450"), ">3.5xMAD outlier must survive verbatim");
        assert!(out.contains("pare recall h"), "middle normal rows must fold with recall marker");
        assert!(!out.contains("svc-shard-20"), "normal middle row must be folded");
        let raw_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let red = 1.0 - (out.len() as f64 / raw_len as f64);
        assert!(red >= 0.65, "expected >=65% cut on 80-row SQL table, got {:.1}%:\n{}", red * 100.0, out);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w4_3_csv_and_unicode_box_tables() {
        let dir = std::env::temp_dir().join(format!("pare-w43-csv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = crate::model::SalienceModel::load_embedded();

        let mut csv_owned = vec!["ts,region,service,status,p99_ms".to_string()];
        for i in 1..=60 {
            if i == 25 {
                csv_owned.push("2026-11-30T10:25:00Z,us-east-1,auth-edge,BREACH,24".to_string());
            } else if i == 42 {
                csv_owned.push("2026-11-30T10:42:00Z,eu-west-1,db-proxy,OK,14920".to_string());
            } else {
                csv_owned.push(format!("2026-11-30T10:{:02}:00Z,us-east-1,web-{:02},OK,{}", i % 60, i, 20 + (i % 4)));
            }
        }
        let csv_lines: Vec<&str> = csv_owned.iter().map(|s| s.as_str()).collect();
        let pins = crate::shield::compute_safety_pins(&csv_lines, crate::shield::PinMode::Log);
        let mut sess = Session::new_for_test(dir.join("csv"));
        let out = compress_generic_lines(&csv_lines, &pins, &mut sess, &model, 5);
        assert!(out.contains("ts,region,service,status,p99_ms"));
        assert!(out.contains("BREACH"));
        assert!(out.contains("14920"));
        assert!(out.contains("pare recall h"));

        let mut box_owned = vec![
            "┌────┬──────────┬──────────┐".to_string(),
            "│ id │ endpoint │ rtt_ms   │".to_string(),
            "├────┼──────────┼──────────┤".to_string(),
        ];
        for i in 1..=35 {
            if i == 19 {
                box_owned.push("│ 19 │ /pay     │    12400 │".to_string());
            } else {
                box_owned.push(format!("│ {:2} │ /ok/{:02}   │ {:8} │", i, i, 12 + (i % 3)));
            }
        }
        box_owned.push("└────┴──────────┴──────────┘".to_string());
        let box_lines: Vec<&str> = box_owned.iter().map(|s| s.as_str()).collect();
        let bpins = crate::shield::compute_safety_pins(&box_lines, crate::shield::PinMode::Log);
        let mut sess2 = Session::new_for_test(dir.join("box"));
        let bout = compress_generic_lines(&box_lines, &bpins, &mut sess2, &model, 5);
        assert!(bout.contains("│ id │ endpoint │ rtt_ms   │"));
        assert!(bout.contains("12400"), "MAD outlier in Unicode box table must survive");
        assert!(bout.contains("pare recall h"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w4_6_har_json_and_devtools_network_filter() {
        let dir = std::env::temp_dir().join(format!("pare-w46-har-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = crate::model::SalienceModel::load_embedded();

        let mut har = String::from("{\n  \"log\": {\n    \"version\": \"1.2\",\n    \"entries\": [\n");
        for i in 0..16 {
            har.push_str(&format!(
                "      {{\n        \"startedDateTime\": \"2026-11-30T10:00:{:02}Z\",\n        \"time\": 18.4,\n        \"request\": {{\"method\": \"GET\", \"url\": \"https://cdn.example.com/assets/chunk_{:02}.js\"}},\n        \"response\": {{\"status\": 200, \"content\": {{\"mimeType\": \"application/javascript\"}}}}\n      }},\n",
                i, i
            ));
        }
        har.push_str("      {\n        \"startedDateTime\": \"2026-11-30T10:01:00Z\",\n        \"time\": 92.1,\n        \"request\": {\"method\": \"POST\", \"url\": \"https://api.example.com/v1/checkout\"},\n        \"response\": {\"status\": 500, \"content\": {\"mimeType\": \"application/json\"}}\n      },\n");
        har.push_str("      {\n        \"startedDateTime\": \"2026-11-30T10:01:05Z\",\n        \"time\": 1850.0,\n        \"request\": {\"method\": \"POST\", \"url\": \"https://api.example.com/graphql\"},\n        \"response\": {\"status\": 200, \"content\": {\"mimeType\": \"application/json\"}}\n      }\n");
        har.push_str("    ]\n  }\n}\n");

        let har_lines: Vec<&str> = har.lines().collect();
        let hpins = crate::shield::compute_safety_pins(&har_lines, crate::shield::PinMode::Log);
        let mut sess = Session::new_for_test(dir.join("har"));
        let hout = compress_generic_lines(&har_lines, &hpins, &mut sess, &model, 5);
        assert!(hout.contains("/v1/checkout"), "500 API request must survive verbatim");
        assert!(hout.contains("/graphql"), "slow >=1000ms GraphQL request must survive verbatim");
        assert!(hout.contains("pare recall h"), "200 static JS assets must fold");
        assert!(!hout.contains("chunk_08.js"), "repetitive static JS asset must be folded");

        let mut net_owned: Vec<String> = Vec::new();
        for i in 0..20 {
            net_owned.push(format!(
                "[network] GET https://cdn.example.com/static/icon_{:02}.png 304 12ms",
                i
            ));
        }
        net_owned.push("[network] POST https://api.example.com/v1/orders 502 420ms".to_string());
        net_owned.push("[console] ERROR Uncaught TypeError: Cannot read properties of undefined".to_string());
        net_owned.push("[network] GET https://cdn.example.com/static/footer.css 200 9ms".to_string());
        let net_lines: Vec<&str> = net_owned.iter().map(|s| s.as_str()).collect();
        let npins = crate::shield::compute_safety_pins(&net_lines, crate::shield::PinMode::Log);
        let mut sess2 = Session::new_for_test(dir.join("net"));
        let nout = compress_generic_lines(&net_lines, &npins, &mut sess2, &model, 5);
        assert!(nout.contains("/v1/orders 502"), "502 API call must stay verbatim");
        assert!(nout.contains("Uncaught TypeError"), "console error must stay verbatim");
        assert!(nout.contains("pare recall h"), "static 304/200 assets must fold");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5_u3_json_array_local_idf_mad_outlier_and_valid_json() {
        let dir = std::env::temp_dir().join(format!("pare-w5-u3-lc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut map_json = String::from("{\n  \"services\": {\n");
        for i in 1..=16 {
            let comma = if i < 16 { "," } else { "" };
            let (status, p99) = if i == 7 {
                ("error", 45)
            } else if i == 12 {
                ("ok", 14200)
            } else {
                ("ok", 30 + (i % 4))
            };
            map_json.push_str(&format!(
                "    \"svc_{:02}\": {{\n      \"status\": \"{}\",\n      \"p99_ms\": {},\n      \"region\": \"us-east-1\"\n    }}{}\n",
                i, status, p99, comma
            ));
        }
        map_json.push_str("  }\n}\n");
        let lines: Vec<&str> = map_json.lines().collect();
        let pins = crate::shield::compute_safety_pins(&lines, crate::shield::PinMode::Code);
        let mut sess = Session::new_for_test(dir.clone());
        let doc_focus = sess.build_doc_focus(&lines);
        let q = crate::query::CompiledQuery::build(
            Some("Check status and p99_ms across services"),
            &[],
            Some("services.json"),
            None,
        );
        let qs = crate::query::QueryScores::compute(&lines, &q);
        let out = try_compress_json_array_with_stripped(
            &lines,
            &lines,
            &pins,
            &doc_focus,
            Some(&qs),
            true,
            &mut sess,
        )
        .expect("map-of-objects JSON should compress");
        assert!(
            crate::json::parse(&out).is_ok(),
            "map-of-objects valid JSON sentinel output must parse via RFC-8259 parser:\n{}",
            out
        );
        assert!(out.contains("\"svc_01\"") && out.contains("\"svc_02\""), "first 2 entries must stay");
        assert!(out.contains("\"svc_16\""), "last entry must stay");
        assert!(out.contains("\"svc_07\"") && out.contains("\"error\""), "error entry must stay");
        assert!(out.contains("\"svc_12\"") && out.contains("14200"), "MAD outlier must stay");
        assert!(!out.contains("\"svc_05\""), "middle normal entry must fold");
        assert!(out.contains("pare recall h"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
