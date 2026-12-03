use std::collections::HashMap;

use crate::delta::{compute_delta_spans, DeltaSpan};
use crate::model::{DualPred, SalienceModel};
use crate::query::{CompiledQuery, QueryScores};
use crate::session::{
    fnv1a64, fnv1a64_lower, format_marker, normalize_file_key, push_usize, sanitize_hint,
    sanitize_summary_detail, DocFocus, FastU64Map, LineFocusHit, Session,
};
use crate::shield::{compute_safety_pins, is_prompt_injection_line, PinMode};
use crate::viterbi::{compute_block_headers, select_lines_dual, PayloadShape, ViterbiPolicy};

#[inline]
fn mk_thresholds_code(model: &SalienceModel) -> (f32, f32, f32) {
    if model.is_v6() {

        (0.86, 0.72, 0.91)
    } else {
        (0.90, 0.80, 0.94)
    }
}

fn get_or_predict_dual<'a>(
    cache: &'a mut Option<DualPred>,
    lines: &[&str],
    category: &str,
    doc_focus: &DocFocus,
    path: Option<&str>,
    query: Option<&CompiledQuery>,
    model: &SalienceModel,
) -> &'a DualPred {
    cache.get_or_insert_with(|| {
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
            path,
            None,
            qctx_raw,
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Python,
    Rust,
    JsTs,
    Go,
    CStyle,
    Style,
    Sql,
    Functional,
    Verilog,
    EndBlock,
    BuildFile,
    Tabular,
    Json,
    Notebook,
    YamlToml,
    Xml,
    Markdown,
    Aria,
    Lockfile,
    Sfc,
    Plain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GutterKind {
    None,
    Arrow,
    Tab,
    ColonSpace,
    BareColon,
}

pub(crate) fn detect_binary_file_summary(path: &str, bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    let sample = &bytes[..bytes.len().min(8192)];
    let magic_kind: Option<&'static str> = if sample.starts_with(b"\x7fELF") {
        Some("ELF")
    } else if sample.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("PNG")
    } else if sample.starts_with(b"%PDF-") {
        Some("PDF")
    } else if sample.starts_with(b"PK\x03\x04") {
        Some("ZIP")
    } else if sample.starts_with(b"SQLite format 3\0") {
        Some("SQLite")
    } else if sample.starts_with(b"\x1f\x8b") {
        Some("GZIP")
    } else if sample.starts_with(b"\0asm") {
        Some("WASM")
    } else if sample.starts_with(b"\xfe\xed\xfa\xce")
        || sample.starts_with(b"\xfe\xed\xfa\xcf")
        || sample.starts_with(b"\xcf\xfa\xed\xfe")
        || sample.starts_with(b"\xce\xfa\xed\xfe")
    {
        Some("Mach-O")
    } else if sample.starts_with(b"MZ") && sample.contains(&0) {
        Some("PE")
    } else {
        None
    };

    if let Some(kind) = magic_kind {
        return Some(format!(
            "[binary file: {}, {} bytes, type={}]",
            path,
            bytes.len(),
            kind
        ));
    }

    let is_utf16_bom = sample.starts_with(&[0xFF, 0xFE]) || sample.starts_with(&[0xFE, 0xFF]);
    if !is_utf16_bom {
        let has_nul = sample.contains(&0);
        if has_nul {
            return Some(format!(
                "[binary file: {}, {} bytes, type=binary]",
                path,
                bytes.len()
            ));
        }
        let ctrl_count = sample
            .iter()
            .filter(|&&b| b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r' | 0x0c | 0x1b))
            .count();
        if sample.len() >= 32
            && ctrl_count * 10 > sample.len() * 3
            && std::str::from_utf8(sample).is_err()
        {
            return Some(format!(
                "[binary file: {}, {} bytes, type=binary]",
                path,
                bytes.len()
            ));
        }
    }
    None
}

pub(crate) const GIANT_LINE_THRESHOLD: usize = 2000;

type SliceBase = Option<(usize, usize, usize)>;

#[inline]
fn snap_floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
fn snap_ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn scan_json_value_end(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start >= n {
        return None;
    }
    match bytes[start] {
        b'"' => {
            let mut i = start + 1;
            while i < n {
                match bytes[i] {
                    b'\\' => i += 2,
                    b'"' => return Some(i + 1),
                    _ => i += 1,
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut i = start;
            let mut in_str = false;
            while i < n {
                let b = bytes[i];
                if in_str {
                    if b == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(i + 1);
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < n && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            (i > start).then_some(i)
        }
    }
}

fn find_largest_compact_json_array(
    bytes: &[u8],
    span: crate::json::JsonSpan,
    depth: usize,
) -> Option<(crate::json::JsonSpan, Vec<crate::json::JsonSpan>)> {
    if span.start >= span.end || span.end > bytes.len() || depth > 3 {
        return None;
    }
    let first = bytes[span.start];
    if first == b'[' {
        let elems = crate::json::scan_array_elements(bytes, span)?;
        if elems.len() >= 6 {
            return Some((span, elems));
        }
        return None;
    }
    if first != b'{' {
        return None;
    }

    let mut best: Option<(crate::json::JsonSpan, Vec<crate::json::JsonSpan>)> = None;
    let mut i = span.start + 1;
    let end = span.end.saturating_sub(1);
    while i < end {
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end || bytes[i] == b'}' {
            break;
        }
        if bytes[i] != b'"' {
            break;
        }
        let key_end = scan_json_value_end(bytes, i)?;
        i = key_end;
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end || bytes[i] != b':' {
            break;
        }
        i += 1;
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end {
            break;
        }
        let val_start = i;
        let val_end = scan_json_value_end(bytes, val_start)?;
        let val_span = crate::json::JsonSpan {
            start: val_start,
            end: val_end,
        };
        if matches!(bytes[val_start], b'[' | b'{') && (val_end - val_start) >= 1024 {
            if let Some(cand) = find_largest_compact_json_array(bytes, val_span, depth + 1) {
                let cand_bytes = cand.0.end - cand.0.start;
                let better = best
                    .as_ref()
                    .map_or(true, |(b_sp, _)| cand_bytes > (b_sp.end - b_sp.start));
                if better {
                    best = Some(cand);
                }
            }
        }
        i = val_end;
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < end && bytes[i] == b',' {
            i += 1;
        } else {
            break;
        }
    }
    best
}

fn compact_json_elem_sig_and_keys(elem: &str, collect_keys: &mut Vec<String>) -> (u64, bool) {
    let bytes = elem.as_bytes();
    let n = bytes.len();
    let mut h: u64 = 0xcbf29ce484222325;
    let mut is_anom = false;
    if n >= 2 && bytes[0] == b'{' {
        let mut i = 1usize;
        let end = n - 1;
        while i < end {
            while i < end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= end || bytes[i] != b'"' {
                break;
            }
            let Some(kend) = scan_json_value_end(bytes, i) else {
                break;
            };
            let key = &elem[i + 1..kend.saturating_sub(1)];
            h ^= fnv1a64(key.as_bytes());
            h = h.wrapping_mul(0x100000001b3);
            if collect_keys.len() < 4 && !key.is_empty() && key.len() <= 24 {
                collect_keys.push(key.to_string());
            }
            i = kend;
            while i < end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= end || bytes[i] != b':' {
                break;
            }
            i += 1;
            while i < end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let Some(vend) = scan_json_value_end(bytes, i) else {
                break;
            };
            let val = elem[i..vend].trim();
            let klow = key.to_ascii_lowercase();
            if matches!(
                klow.as_str(),
                "status" | "state" | "level" | "severity" | "result" | "ok" | "error" | "err" | "statuscode" | "status_code"
            ) {
                let vlow = val.to_ascii_lowercase();
                if (klow == "error" || klow == "err")
                    && vlow != "null"
                    && vlow != "false"
                    && vlow != "\"\""
                    && vlow != "0"
                {
                    is_anom = true;
                }
                if klow == "ok" && vlow == "false" {
                    is_anom = true;
                }
                if vlow.contains("error")
                    || vlow.contains("fail")
                    || vlow.contains("crit")
                    || vlow.contains("fatal")
                    || vlow.contains("breach")
                    || vlow.contains("timeout")
                    || vlow.contains("denied")
                    || vlow.contains("unhealthy")
                {
                    is_anom = true;
                }
                if let Ok(code) = val.parse::<u32>() {
                    if code >= 400 {
                        is_anom = true;
                    }
                }

                h ^= fnv1a64_lower(val.as_bytes());
                h = h.wrapping_mul(0x100000001b3);
            }
            i = vend;
            while i < end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < end && bytes[i] == b',' {
                i += 1;
            } else {
                break;
            }
        }
    }
    if !is_anom && elem.len() <= 2048 {
        let low = elem.to_ascii_lowercase();
        if low.contains("\"error\":\"")
            || low.contains("\"error\": \"")
            || low.contains("\"level\":\"error\"")
            || low.contains("\"level\":\"fatal\"")
            || low.contains("\"status\":\"failed\"")
            || low.contains("\"status\":\"error\"")
            || low.contains("\"status\":\"critical\"")
            || low.contains("\"exception\"")
        {
            is_anom = true;
        }
    }
    (h, is_anom)
}

fn try_fold_compact_json_line(
    line: &str,
    doc_focus: &DocFocus,
    query: Option<&CompiledQuery>,
    session: &mut Session,
) -> Option<String> {
    if line.len() <= GIANT_LINE_THRESHOLD {
        return None;
    }
    let bytes = line.as_bytes();
    let trim_start = bytes.iter().position(|b| !b.is_ascii_whitespace())?;
    let trim_end = bytes.iter().rposition(|b| !b.is_ascii_whitespace())? + 1;
    if trim_end <= trim_start + 32 {
        return None;
    }
    let first = bytes[trim_start];
    if first != b'[' && first != b'{' {
        return None;
    }
    let root = crate::json::JsonSpan {
        start: trim_start,
        end: trim_end,
    };
    let (arr_span, elems) = find_largest_compact_json_array(bytes, root, 0)?;
    let m = elems.len();
    if m < 6 {
        return None;
    }

    let mut elem_strs: Vec<&str> = Vec::with_capacity(m);
    let mut sigs: Vec<u64> = Vec::with_capacity(m);
    let mut anom_flags: Vec<bool> = Vec::with_capacity(m);
    let mut sig_counts: FastU64Map<usize> = FastU64Map::default();
    let mut sample_keys: Vec<String> = Vec::new();

    for (idx, sp) in elems.iter().enumerate() {
        let es = &line[sp.start..sp.end];
        elem_strs.push(es);
        let mut keys_tmp = Vec::new();
        let (sig, is_anom) = compact_json_elem_sig_and_keys(
            es,
            if idx == 0 {
                &mut sample_keys
            } else {
                &mut keys_tmp
            },
        );
        sigs.push(sig);
        anom_flags.push(is_anom);
        *sig_counts.entry(sig).or_insert(0) += 1;
    }

    let mut dom_sig = 0u64;
    let mut dom_cnt = 0usize;
    for &sig in &sigs {
        let c = *sig_counts.get(&sig).unwrap_or(&0);
        if c > dom_cnt {
            dom_cnt = c;
            dom_sig = sig;
        }
    }

    let qscores_opt = query
        .filter(|q| q.has_rich_query)
        .map(|q| QueryScores::compute(&elem_strs, q));
    let has_rich_q = qscores_opt
        .as_ref()
        .map_or(false, |qs| qs.has_rich_query && qs.query_found_count > 0);

    let mut keep = vec![false; m];
    let mut anom_kept = 0usize;
    let mut focus_kept = 0usize;
    for idx in 0..m {
        if idx < 2 || idx + 1 == m {
            keep[idx] = true;
            continue;
        }
        let is_err = anom_flags[idx];
        let is_sig_anom = dom_cnt >= 4 && sigs[idx] != dom_sig;
        let is_focus = (!doc_focus.is_empty() && {
            let h = doc_focus.score_text(elem_strs[idx]);
            h.has_rare_exact_t3 || h.score >= 3.0
        }) || (has_rich_q
            && qscores_opt.as_ref().map_or(false, |qs| {
                qs.bm25_norm[idx] >= 0.45
                    || qs.sub_bm25_norm[idx] >= 0.55
                    || qs.sole_witness[idx] >= 0.70
            }));
        if is_err && anom_kept < 16 {
            keep[idx] = true;
            anom_kept += 1;
        } else if is_focus && focus_kept < 12 {
            keep[idx] = true;
            focus_kept += 1;
        } else if is_sig_anom && anom_kept < 12 {
            keep[idx] = true;
            anom_kept += 1;
        }
    }

    let dropped_items = keep.iter().filter(|&&k| !k).count();
    if dropped_items < 3 {
        return None;
    }

    let wm = session.pending_blob_watermark();
    let saved_nh = session.next_handle;
    let handle = session.store_blob(line);

    let key_hint = if !sample_keys.is_empty() {
        let joined = sample_keys.join(",");
        format!("keys: {}", sanitize_summary_detail(&joined, 48))
    } else {
        "compact JSON array".to_string()
    };

    let mut out = String::with_capacity((line.len() / 4).clamp(256, 8192));
    out.push_str(&line[..arr_span.start + 1]);
    let mut need_comma = false;
    let mut i = 0usize;
    while i < m {
        if keep[i] {
            if need_comma {
                out.push(',');
            }
            out.push_str(elem_strs[i]);
            need_comma = true;
            i += 1;
        } else {
            let s = i;
            while i < m && !keep[i] {
                i += 1;
            }
            let cnt = i - s;
            if need_comma {
                out.push(',');
            }
            out.push_str("[... ");
            push_usize(&mut out, cnt);
            out.push_str(" similar JSON items (");
            for ch in key_hint.chars() {
                match ch {
                    '"' => out.push('\''),
                    '\\' => out.push('/'),
                    _ => out.push(ch),
                }
            }
            out.push_str(") | pare recall ");
            out.push_str(&handle);
            out.push(']');
            need_comma = true;
        }
    }
    out.push_str(&line[arr_span.end - 1..]);

    if out.len() + 48 >= line.len() {
        session.truncate_pending_blobs(wm, saved_nh);
        return None;
    }
    Some(out)
}

fn try_fold_inline_base64_or_svg_line(
    line: &str,
    doc_focus: &DocFocus,
    session: &mut Session,
) -> Option<String> {
    if line.len() < 540 || is_prompt_injection_line(line) {
        return None;
    }

    if let Some(data_pos) = line.find("data:") {
        let rest = &line[data_pos..];
        if let Some(b64_rel) = rest[..rest.len().min(96)].find(";base64,") {
            let mime = &rest[..b64_rel];
            let mime_low = mime.to_ascii_lowercase();
            if mime_low.starts_with("data:image/")
                || mime_low.starts_with("data:audio/")
                || mime_low.starts_with("data:video/")
                || mime_low.starts_with("data:font/")
                || mime_low.starts_with("data:application/octet-stream")
                || mime_low.starts_with("data:application/pdf")
            {
                let payload_start = data_pos + b64_rel + 8;
                let payload_len = line[payload_start..]
                    .bytes()
                    .take_while(|b| {
                        b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_' | b'%')
                    })
                    .count();
                if payload_len >= 512 {
                    let wm = session.pending_blob_watermark();
                    let saved_nh = session.next_handle;
                    let handle = session.store_blob(line);
                    let detail = sanitize_summary_detail(
                        &format!("inline base64 {}, {} chars", mime, payload_len),
                        72,
                    );
                    let marker = format_marker(&handle, 1, &detail);
                    if marker.len() + 32 < line.len() {
                        return Some(marker);
                    }
                    session.truncate_pending_blobs(wm, saved_nh);
                }
            }
        }
    }

    if line.len() > 1024 {
        let low = line.to_ascii_lowercase();
        if let Some(s_pos) = low.find("<svg") {
            if let Some(e_rel) = low[s_pos..].rfind("</svg>") {
                let svg_len = e_rel + 6;
                if svg_len > 1024 {
                    let is_focused = !doc_focus.is_empty() && doc_focus.score_text(line).has_rare_exact_t3;
                    if !is_focused {
                        let wm = session.pending_blob_watermark();
                        let saved_nh = session.next_handle;
                        let handle = session.store_blob(line);
                        let detail =
                            sanitize_summary_detail(&format!("inline svg, {} bytes", svg_len), 64);
                        let marker = format_marker(&handle, 1, &detail);
                        if marker.len() + 32 < line.len() {
                            return Some(marker);
                        }
                        session.truncate_pending_blobs(wm, saved_nh);
                    }
                }
            }
        }
    }

    None
}

pub(crate) fn fold_giant_line_with_query(
    line: &str,
    doc_focus: &DocFocus,
    query: Option<&CompiledQuery>,
    session: &mut Session,
) -> Option<String> {
    if let Some(folded_media) = try_fold_inline_base64_or_svg_line(line, doc_focus, session) {
        return Some(folded_media);
    }
    if line.len() <= GIANT_LINE_THRESHOLD {
        return None;
    }
    if let Some(folded_json) = try_fold_compact_json_line(line, doc_focus, query, session) {
        return Some(folded_json);
    }
    let handle = session.store_blob(line);
    let head_end = snap_floor_char_boundary(line, 240);
    let head = &line[..head_end];

    let mut windows: Vec<(usize, usize)> = Vec::new();
    if !doc_focus.is_empty() {
        let hits = doc_focus.find_match_byte_offsets(line, 16);
        for (ms, me) in hits {
            if me <= head_end {
                continue;
            }
            let ws = snap_floor_char_boundary(line, ms.saturating_sub(120).max(head_end));
            let we = snap_ceil_char_boundary(line, (me + 120).min(line.len()));
            if let Some(last) = windows.last_mut() {
                if ws <= last.1 + 16 {
                    last.1 = last.1.max(we);
                    continue;
                }
            }
            if windows.len() < 4 {
                windows.push((ws, we));
            }
        }
    }

    let mut kept_bytes = head.len();
    let mut out = String::with_capacity(head.len() + windows.len() * 260 + 96);
    out.push_str(head);
    for (ws, we) in windows {
        if we > ws {
            out.push_str(" ... ");
            out.push_str(&line[ws..we]);
            kept_bytes += we - ws;
        }
    }
    let omitted = line.len().saturating_sub(kept_bytes);
    out.push_str(" [... ");
    push_usize(&mut out, omitted);
    out.push_str(" chars folded (giant line) | pare recall ");
    out.push_str(&handle);
    out.push(']');
    Some(out)
}

pub(crate) fn fold_giant_lines_in_text(text: &str, doc_focus: &DocFocus, session: &mut Session) -> Option<String> {
    fold_giant_lines_in_text_with_query(text, doc_focus, None, session)
}

pub(crate) fn fold_giant_lines_in_text_with_query(
    text: &str,
    doc_focus: &DocFocus,
    query: Option<&CompiledQuery>,
    session: &mut Session,
) -> Option<String> {
    let needs_scan = text.lines().any(|l| {
        l.len() > GIANT_LINE_THRESHOLD
            || (l.len() >= 540 && l.contains(";base64,"))
            || (l.len() > 1024 && (l.contains("<svg") || l.contains("<SVG")))
    });
    if !needs_scan {
        return None;
    }
    let mut out = String::with_capacity(text.len().min(4096));
    let mut first = true;
    let mut changed = false;
    for line in text.lines() {
        if !first {
            out.push('\n');
        }
        first = false;
        if let Some(folded) = fold_giant_line_with_query(line, doc_focus, query, session) {
            out.push_str(&folded);
            changed = true;
        } else {
            out.push_str(line);
        }
    }
    changed.then_some(out)
}

fn is_aria_snapshot(lines: &[&str]) -> bool {
    let mut aria_hits = 0usize;
    let mut ref_hits = 0usize;
    for &l in lines.iter().take(80) {
        let t = l.trim_start();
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
            ) {
                aria_hits += 1;
                if rest.contains("[ref=") || rest.contains("aria-ref=") || rest.contains("ref=") {
                    ref_hits += 1;
                }
            }
        }
    }
    aria_hits >= 4 && (ref_hits >= 2 || aria_hits >= 10)
}

fn is_ci_or_ops_log_txt(lines: &[&str]) -> bool {
    let mut hits = 0usize;
    let mut md_headings = 0usize;
    for &l in lines.iter().take(120) {
        let t = l.trim();
        if t.starts_with("# ") || t.starts_with("## ") || t.starts_with("### ") {
            md_headings += 1;
        }
        if t.starts_with("PASS ")
            || t.starts_with("FAIL ")
            || t.starts_with("ok ")
            || t.starts_with("not ok ")
            || t.starts_with("##[group]")
            || t.starts_with("[INFO]")
            || t.starts_with("[WARN]")
            || t.starts_with("[ERROR]")
            || t.starts_with("Step ")
            || t.starts_with("#1 ")
            || t.starts_with("Events:")
            || t.starts_with("Conditions:")
            || t.starts_with("Containers:")
            || t.contains("✓ ")
            || t.contains("✖ ")
            || t.contains("] INFO ")
            || t.contains("] WARN ")
            || t.contains("] ERROR ")
            || t.contains("transforming (")
            || t.contains("modules transformed")
            || t.contains("built in ")
            || t.contains("Type      Reason")
        {
            hits += 1;
        }
    }
    hits >= 5 && lines.len() > 40 && md_headings < 2
}

fn is_timestamped_log_stream(lines: &[&str]) -> bool {
    let mut checked = 0usize;
    let mut log_hits = 0usize;
    let mut code_hits = 0usize;
    for &l in lines.iter().take(60) {
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        checked += 1;
        let b = t.as_bytes();
        let has_iso_ts = b.len() >= 19
            && b[0].is_ascii_digit()
            && b[1].is_ascii_digit()
            && b[2].is_ascii_digit()
            && b[3].is_ascii_digit()
            && b[4] == b'-'
            && b[7] == b'-'
            && (b[10] == b'T' || b[10] == b' ');
        let low = t.to_ascii_lowercase();
        let has_logfmt = low.contains("level=info")
            || low.contains("level=warn")
            || low.contains("level=error")
            || low.contains("level=debug")
            || low.contains("[info]")
            || low.contains("[warn]")
            || low.contains("[error]")
            || (t.starts_with('{') && low.contains("\"level\":"));
        if has_iso_ts || has_logfmt {
            log_hits += 1;
        }
        if t.starts_with("fn ")
            || t.starts_with("pub fn ")
            || t.starts_with("def ")
            || t.starts_with("func ")
            || t.starts_with("class ")
            || t.starts_with("import ")
            || t.starts_with("package ")
        {
            code_hits += 1;
        }
    }
    checked >= 8 && log_hits * 4 >= checked && code_hits * 10 < checked
}

fn detect_lang(path: Option<&str>, lines: &[&str]) -> Lang {
    if let Some(p) = path {
        let low = p.to_ascii_lowercase();
        let fname = low.rsplit(['/', '\\']).next().unwrap_or(low.as_str());
        if low.ends_with("package-lock.json")
            || low.ends_with("cargo.lock")
            || low.ends_with("yarn.lock")
            || low.ends_with("pnpm-lock.yaml")
            || low.ends_with("poetry.lock")
            || low.ends_with("uv.lock")
            || low.ends_with("bun.lock")
            || low.ends_with("flake.lock")
            || low.ends_with("mix.lock")
            || low.ends_with("package.resolved")
            || low.ends_with("pipfile.lock")
            || low.ends_with("pdm.lock")
            || low.ends_with("pubspec.lock")
            || low.ends_with("gradle.lockfile")
            || low.ends_with("conda-lock.yml")
            || low.ends_with("go.sum")
            || low.ends_with("composer.lock")
            || low.ends_with("gemfile.lock")
        {
            return Lang::Lockfile;
        }
        if low.ends_with(".ipynb") {
            return Lang::Notebook;
        }
        if low.ends_with(".svelte") || low.ends_with(".vue") || low.ends_with(".astro") {
            return Lang::Sfc;
        }
        if fname == "makefile"
            || fname == "gnumakefile"
            || fname == "justfile"
            || fname == "dockerfile"
            || fname.starts_with("dockerfile.")
            || low.ends_with(".mk")
        {
            return Lang::BuildFile;
        }
        if low.ends_with(".csv") || low.ends_with(".tsv") {
            return Lang::Tabular;
        }
        if low.ends_with(".sql") {

            let mut insert_rows = 0usize;
            let mut create_ddl = 0usize;
            for &l in lines.iter().take(120) {
                let up = l.trim().to_ascii_uppercase();
                if up.starts_with("INSERT INTO ") && up.ends_with(';') {
                    insert_rows += 1;
                } else if up.starts_with("CREATE ") || up.starts_with("ALTER ") {
                    create_ddl += 1;
                }
            }
            if insert_rows >= 12 && create_ddl < 3 {
                return Lang::Tabular;
            }
            return Lang::Sql;
        }
        if low.ends_with(".py") || low.ends_with(".pyi") {
            return Lang::Python;
        }
        if low.ends_with(".rs") {
            return Lang::Rust;
        }
        if low.ends_with(".ts")
            || low.ends_with(".tsx")
            || low.ends_with(".js")
            || low.ends_with(".jsx")
            || low.ends_with(".mjs")
            || low.ends_with(".cjs")
        {
            return Lang::JsTs;
        }
        if low.ends_with(".go") {
            return Lang::Go;
        }
        if low.ends_with(".lua")
            || low.ends_with(".luau")
            || low.ends_with(".rb")
            || low.ends_with(".rake")
            || low.ends_with(".gemspec")
            || low.ends_with(".ex")
            || low.ends_with(".exs")
            || low.ends_with(".jl")
        {
            return Lang::EndBlock;
        }
        if low.ends_with(".hs")
            || low.ends_with(".lhs")
            || low.ends_with(".ml")
            || low.ends_with(".mli")
            || low.ends_with(".erl")
            || low.ends_with(".hrl")
            || low.ends_with(".clj")
            || low.ends_with(".cljs")
            || low.ends_with(".cljc")
            || low.ends_with(".edn")
            || low.ends_with(".cmake")
            || fname == "cmakelists.txt"
            || low.ends_with(".fs")
            || low.ends_with(".fsi")
            || low.ends_with(".nim")
        {
            return Lang::Functional;
        }
        if low.ends_with(".sv") || low.ends_with(".svh") {
            return Lang::Verilog;
        }
        if low.ends_with(".v") {
            let is_verilog = lines.iter().take(120).any(|l| {
                let t = l.trim();
                t.starts_with("module ") || t == "endmodule" || t.starts_with("endmodule")
            });
            return if is_verilog { Lang::Verilog } else { Lang::CStyle };
        }
        if low.ends_with(".scala") || low.ends_with(".sc") {

            let mut brace_defs = 0usize;
            let mut indent_defs = 0usize;
            for &l in lines.iter().take(160) {
                let t = l.trim();
                if t.starts_with("def ") || t.contains(" def ") {
                    if t.ends_with('{') {
                        brace_defs += 1;
                    } else if t.ends_with('=') || t.ends_with(':') {
                        indent_defs += 1;
                    }
                }
            }
            if indent_defs >= 2 && brace_defs == 0 {
                return Lang::Functional;
            }
            return Lang::CStyle;
        }
        if low.ends_with(".css")
            || low.ends_with(".scss")
            || low.ends_with(".sass")
            || low.ends_with(".less")
        {
            return Lang::Style;
        }
        if low.ends_with(".c")
            || low.ends_with(".h")
            || low.ends_with(".cpp")
            || low.ends_with(".hpp")
            || low.ends_with(".cc")
            || low.ends_with(".cxx")
            || low.ends_with(".hxx")
            || low.ends_with(".java")
            || low.ends_with(".cs")
            || low.ends_with(".swift")
            || low.ends_with(".kt")
            || low.ends_with(".kts")
            || low.ends_with(".hlsl")
            || low.ends_with(".glsl")
            || low.ends_with(".wgsl")
            || low.ends_with(".vert")
            || low.ends_with(".frag")
            || low.ends_with(".comp")
            || low.ends_with(".geom")
            || low.ends_with(".tesc")
            || low.ends_with(".tese")
            || low.ends_with(".cu")
            || low.ends_with(".cuh")
            || low.ends_with(".dart")
            || low.ends_with(".sh")
            || low.ends_with(".bash")
            || low.ends_with(".zsh")
            || low.ends_with(".tf")
            || low.ends_with(".hcl")
            || low.ends_with(".proto")
            || low.ends_with(".graphql")
            || low.ends_with(".gql")
            || low.ends_with(".prisma")
            || low.ends_with(".r")
            || low.ends_with(".php")
            || low.ends_with(".zig")
            || low.ends_with(".ps1")
            || low.ends_with(".psm1")
            || low.ends_with(".groovy")
            || low.ends_with(".gradle")
            || low.ends_with(".sol")
            || low.ends_with(".move")
            || low.ends_with(".d")
            || low.ends_with(".nix")
            || low.ends_with(".pl")
            || low.ends_with(".pm")
            || low.ends_with(".gleam")
            || low.ends_with(".m")
            || low.ends_with(".mm")
        {
            return Lang::CStyle;
        }
        if low.ends_with(".json")
            || low.ends_with(".jsonl")
            || low.ends_with(".ndjson")
            || low.ends_with(".har")
        {
            return Lang::Json;
        }
        if low.ends_with(".yaml") || low.ends_with(".yml") || low.ends_with(".toml") {
            return Lang::YamlToml;
        }
        if low.ends_with(".xml")
            || low.ends_with(".html")
            || low.ends_with(".htm")
            || low.ends_with(".svg")
            || low.ends_with(".csproj")
        {
            return Lang::Xml;
        }
        if low.ends_with(".md")
            || low.ends_with(".markdown")
            || low.ends_with(".rst")
            || low.ends_with(".txt")
            || low.ends_with(".log")
        {
            if is_aria_snapshot(lines) {
                return Lang::Aria;
            }

            if low.ends_with(".log")
                || (low.ends_with(".txt")
                    && (is_timestamped_log_stream(lines) || is_ci_or_ops_log_txt(lines)))
            {
                return Lang::Tabular;
            }
            return Lang::Markdown;
        }
    }
    if is_aria_snapshot(lines) {
        return Lang::Aria;
    }
    if is_timestamped_log_stream(lines) {
        return Lang::Tabular;
    }
    let sample = lines.iter().take(40).copied().collect::<Vec<_>>().join("\n");
    let ts = sample.trim_start();
    if ts.starts_with('{') && sample.contains("\"cells\"") && sample.contains("\"nbformat\"") {
        return Lang::Notebook;
    }
    if ts.starts_with("<?xml")
        || ts.starts_with("<project")
        || ts.starts_with("<!DOCTYPE html")
        || ts.starts_with("<!doctype html")
        || ts.starts_with("<html")
    {
        return Lang::Xml;
    }
    if sample.contains("def ") && sample.contains(':') && !sample.contains("\nend") {
        return Lang::Python;
    }
    if sample.contains("fn ")
        && (sample.contains("let ") || sample.contains("pub ") || sample.contains("impl "))
    {
        return Lang::Rust;
    }
    if sample.contains("func ") && sample.contains("package ") {
        return Lang::Go;
    }
    if sample.contains("function ")
        || sample.contains("export ")
        || sample.contains("const ")
        || sample.contains("module.exports")
    {
        let end_lines = lines.iter().take(120).filter(|l| l.trim() == "end").count();
        if end_lines >= 2 && (sample.contains("local function") || sample.contains(" then")) {
            return Lang::EndBlock;
        }
        return Lang::JsTs;
    }
    if ts.starts_with('{') || ts.starts_with('[') {
        return Lang::Json;
    }

    let end_lines = lines.iter().take(120).filter(|l| l.trim() == "end").count();
    if end_lines >= 2
        && (sample.contains("defmodule ")
            || sample.contains("defp ")
            || sample.contains("local function")
            || sample.contains("def ")
            || sample.contains("function "))
    {
        return Lang::EndBlock;
    }

    let sql_hits = lines
        .iter()
        .take(80)
        .filter(|l| {
            let up = l.trim().to_ascii_uppercase();
            up.starts_with("CREATE TABLE")
                || up.starts_with("CREATE OR REPLACE")
                || up.starts_with("CREATE FUNCTION")
                || up.starts_with("CREATE VIEW")
                || up.starts_with("CREATE POLICY")
                || up.starts_with("ALTER TABLE")
        })
        .count();
    if sql_hits >= 2 {
        return Lang::Sql;
    }

    let mut non_empty = 0usize;
    let mut open_br = 0usize;
    let mut close_br = 0usize;
    let mut md_headings = 0usize;
    let mut kv_lines = 0usize;
    let mut code_kw_lines = 0usize;
    for &l in lines.iter().take(120) {
        let t = l.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
            continue;
        }
        non_empty += 1;
        if t.contains('{') {
            open_br += 1;
        }
        if t.contains('}') {
            close_br += 1;
        }
        if t.starts_with("# ") || t.starts_with("## ") || t.starts_with("### ") {
            md_headings += 1;
        }
        if (t.contains(": ") || t.ends_with(':') || (t.starts_with('[') && t.ends_with(']')))
            && !t.starts_with('#')
        {
            kv_lines += 1;
        }
        if t.starts_with("fn ")
            || t.starts_with("def ")
            || t.starts_with("func ")
            || t.starts_with("return ")
            || t.ends_with(';')
        {
            code_kw_lines += 1;
        }
    }
    if non_empty >= 8 && open_br >= 3 && close_br >= 3 && (open_br + close_br) * 100 >= non_empty * 12
    {
        return Lang::CStyle;
    }
    if md_headings >= 2 && non_empty >= 6 && code_kw_lines * 100 < non_empty * 12 {
        return Lang::Markdown;
    }
    if non_empty >= 8
        && kv_lines * 100 >= non_empty * 45
        && md_headings < 2
        && code_kw_lines * 100 < non_empty * 12
    {
        return Lang::YamlToml;
    }
    Lang::Plain
}

fn is_test_file_path(path: Option<&str>) -> bool {
    let Some(p) = path else {
        return false;
    };
    let low = p.to_ascii_lowercase();
    let fname = low.rsplit(['/', '\\']).next().unwrap_or(low.as_str());
    fname.starts_with("test_")
        || fname.contains("_test.")
        || fname.contains(".test.")
        || fname.contains(".spec.")
        || low.contains("/tests/")
        || low.starts_with("tests/")
        || low.contains("\\tests\\")
        || low.contains("/__tests__/")
}

#[inline]
pub(crate) fn parse_gutter_line(line: &str) -> Option<(GutterKind, usize, &str)> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    let d_start = i;
    let mut num = 0usize;
    while i < n && bytes[i].is_ascii_digit() && (i - d_start) < 7 {
        num = num * 10 + (bytes[i] - b'0') as usize;
        i += 1;
    }
    let digits = i - d_start;
    if digits == 0 || i >= n {
        return None;
    }

    if i + 3 <= n && bytes[i] == 0xE2 && bytes[i + 1] == 0x86 && bytes[i + 2] == 0x92 {
        return Some((GutterKind::Arrow, num, &line[i + 3..]));
    }
    if bytes[i] == b'\t' {
        return Some((GutterKind::Tab, num, &line[i + 1..]));
    }
    if bytes[i] == b':' {
        if i + 1 < n && bytes[i + 1] == b' ' {
            return Some((GutterKind::ColonSpace, num, &line[i + 2..]));
        }

        let is_hms = digits == 2
            && i + 3 < n
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3] == b':';
        if !is_hms {
            return Some((GutterKind::BareColon, num, &line[i + 1..]));
        }
    }
    None
}

pub(crate) fn detect_gutter_kind(lines: &[&str]) -> GutterKind {
    let n = lines.len();
    if n == 0 {
        return GutterKind::None;
    }
    let mut indices: Vec<usize> = Vec::with_capacity(64);
    for idx in 0..n.min(32) {
        indices.push(idx);
    }
    if n > 48 {
        let mid = n / 2;
        for idx in mid.saturating_sub(8)..(mid + 8).min(n) {
            if idx >= 32 {
                indices.push(idx);
            }
        }
    }
    if n > 32 {
        for idx in n.saturating_sub(16)..n {
            if !indices.contains(&idx) {
                indices.push(idx);
            }
        }
    }

    let mut checked = 0usize;
    let mut arrow_hits = 0usize;
    let mut tab_hits = 0usize;
    let mut tab_step_ok = 0usize;
    let mut tab_pairs = 0usize;
    let mut prev_tab: Option<(usize, usize)> = None;
    let mut multi_tab_lines = 0usize;
    let mut colon_space_hits = 0usize;
    let mut bare_colon_hits = 0usize;

    for idx in indices {
        let l = lines[idx];
        let t = l.trim();
        if t.is_empty()
            || t.starts_with("[File:")
            || (t.starts_with('(') && t.ends_with("more lines above)"))
            || t.starts_with("<system-reminder>")
            || t.starts_with("</system-reminder>")
        {
            continue;
        }
        checked += 1;
        if let Some((kind, num, body)) = parse_gutter_line(l) {
            match kind {
                GutterKind::Arrow => arrow_hits += 1,
                GutterKind::Tab => {
                    tab_hits += 1;

                    if body.trim_start().contains('\t') {
                        multi_tab_lines += 1;
                    }
                    if let Some((prev_idx, prev_num)) = prev_tab {
                        tab_pairs += 1;
                        let idx_step = idx.saturating_sub(prev_idx);
                        if num > prev_num && (num - prev_num) <= idx_step {
                            tab_step_ok += 1;
                        }
                    }
                    prev_tab = Some((idx, num));
                }
                GutterKind::ColonSpace => {
                    colon_space_hits += 1;
                    bare_colon_hits += 1;
                }
                GutterKind::BareColon => bare_colon_hits += 1,
                GutterKind::None => {}
            }
        }
    }

    if checked >= 2 && arrow_hits * 10 >= checked * 6 {
        return GutterKind::Arrow;
    }
    if checked >= 3
        && tab_hits * 10 >= checked * 6
        && multi_tab_lines * 2 < tab_hits
        && (tab_pairs == 0 || tab_step_ok * 10 >= tab_pairs * 7)
    {
        return GutterKind::Tab;
    }
    if checked >= 3 && colon_space_hits * 10 >= checked * 6 {
        return GutterKind::ColonSpace;
    }
    if detect_colon_numbered(lines) || (checked >= 3 && bare_colon_hits * 10 >= checked * 6) {
        return GutterKind::BareColon;
    }
    GutterKind::None
}

#[inline]
pub(crate) fn strip_gutter(line: &str, kind: GutterKind) -> (Option<usize>, &str) {
    if kind == GutterKind::None {
        return (None, line);
    }
    if let Some((k, num, body)) = parse_gutter_line(line) {
        let matches = match kind {
            GutterKind::Arrow => k == GutterKind::Arrow,
            GutterKind::Tab => k == GutterKind::Tab,
            GutterKind::ColonSpace => k == GutterKind::ColonSpace || k == GutterKind::BareColon,
            GutterKind::BareColon => k == GutterKind::ColonSpace || k == GutterKind::BareColon,
            GutterKind::None => false,
        };
        if matches {
            return (Some(num), body);
        }
    }
    (None, line)
}

pub(crate) fn strip_line_prefix_ex(line: &str, allow_bare_colon: bool) -> (Option<usize>, &str) {
    if let Some((kind, num, body)) = parse_gutter_line(line) {
        if kind != GutterKind::BareColon || allow_bare_colon {
            return (Some(num), body);
        }
    }
    (None, line)
}

pub(crate) fn detect_colon_numbered(lines: &[&str]) -> bool {
    let mut hits = 0usize;
    let mut checked = 0usize;
    for &l in lines.iter().take(16) {
        let t = l.trim();
        if t.is_empty()
            || t.starts_with("[File:")
            || t.starts_with('(')
            || t.starts_with("<system-reminder>")
        {
            continue;
        }
        checked += 1;
        if let Some((kind, _, _)) = parse_gutter_line(l) {
            if matches!(kind, GutterKind::ColonSpace | GutterKind::BareColon) {
                hits += 1;
            }
        }
        if checked >= 12 {
            break;
        }
    }
    hits >= 3
}

fn extract_swe_banner_path(lines: &[&str]) -> (Option<String>, usize) {
    let mut path = None;
    let mut body_start = 0usize;
    for (idx, &l) in lines.iter().take(4).enumerate() {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("[File: ") {
            if let Some(p) = rest.split_whitespace().next() {
                let clean = p.trim_end_matches(']');
                if !clean.is_empty() {
                    path = Some(clean.to_string());
                }
            }
            body_start = idx + 1;
        } else if t.starts_with('(') && t.ends_with("more lines above)") {
            body_start = idx + 1;
        } else {
            break;
        }
    }
    (path, body_start)
}

struct HarnessWrapper {
    prefix: String,
    suffix: String,
    detected_path: Option<String>,
    body: String,
}

fn unwrap_harness_format(raw: &str) -> Option<HarnessWrapper> {
    if !raw.starts_with("<path>") {
        return None;
    }
    let path_end = raw.find("</path>")?;
    let detected_path = Some(raw[6..path_end].trim().to_string());
    let (cstart, tag_len) = if let Some(p) = raw.find("<content>\r\n") {
        (p, "<content>\r\n".len())
    } else if let Some(p) = raw.find("<content>\n") {
        (p, "<content>\n".len())
    } else {
        return None;
    };
    let cend = raw
        .rfind("\r\n</content>")
        .or_else(|| raw.rfind("\n</content>"))?;
    if cend <= cstart + tag_len {
        return None;
    }
    Some(HarnessWrapper {
        prefix: raw[..cstart + tag_len].to_string(),
        suffix: raw[cend..].to_string(),
        detected_path,
        body: raw[cstart + tag_len..cend].to_string(),
    })
}

#[derive(Debug, Clone)]
struct CodeBlock {
    start: usize,
    end: usize,
    sig_end: usize,
    kind: &'static str,
    name: String,
    foldable: bool,
    is_test: bool,
}

pub fn filter_file_read(
    raw: &str,
    path_hint: Option<&str>,
    range_start_hint: Option<usize>,
    session: &mut Session,
    model: &SalienceModel,
) -> String {
    filter_file_read_with_query(raw, path_hint, range_start_hint, session, model, None)
}

pub fn filter_file_read_with_query(
    raw: &str,
    path_hint: Option<&str>,
    range_start_hint: Option<usize>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    filter_file_read_with_range_and_query(
        raw,
        path_hint,
        range_start_hint,
        None,
        session,
        model,
        query,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn filter_file_read_with_range_and_query(
    raw: &str,
    path_hint: Option<&str>,
    range_start_hint: Option<usize>,
    explicit_limit: Option<usize>,
    session: &mut Session,
    model: &SalienceModel,
    query: Option<&CompiledQuery>,
) -> String {
    let (wrapper_prefix, wrapper_suffix, eff_path, body_owned);
    let body: &str;
    if let Some(w) = unwrap_harness_format(raw) {
        wrapper_prefix = Some(w.prefix);
        wrapper_suffix = Some(w.suffix);
        eff_path = path_hint.map(|s| s.to_string()).or(w.detected_path);
        body_owned = w.body;
        body = body_owned.as_str();
    } else {
        wrapper_prefix = None;
        wrapper_suffix = None;
        eff_path = path_hint.map(|s| s.to_string());
        body = raw;
    }

    let lines: Vec<&str> = body.lines().collect();
    let n = lines.len();
    let (swe_path, _) = extract_swe_banner_path(&lines);
    let eff_path = eff_path.or(swe_path);
    let gutter_kind = detect_gutter_kind(&lines);

    let first_lno = range_start_hint
        .or_else(|| {
            lines
                .iter()
                .take(16)
                .find_map(|l| strip_gutter(l, gutter_kind).0)
        })
        .unwrap_or(1);
    let last_lno = lines
        .iter()
        .rev()
        .take(16)
        .find_map(|l| strip_gutter(l, gutter_kind).0)
        .unwrap_or_else(|| first_lno.saturating_add(n.saturating_sub(1)));

    let file_key = eff_path.as_deref().map(normalize_file_key);

    let mut skip_snapshot_update = false;
    let cur_focus_hash = session.focus_fingerprint();
    let cur_hash_opt = file_key.as_ref().map(|_| fnv1a64(body.as_bytes()));

    if let (Some(fkey), Some(cur_hash)) = (file_key.as_deref(), cur_hash_opt) {
        if let Some(prev) = session.seen_files.get(fkey).cloned() {
            let turn_age = session.turn.saturating_sub(prev.turn);

            let allow_exact_repeat = !prev.was_folded
                || (prev.focus_hash == cur_focus_hash && turn_age <= 2);
            if range_start_hint.map_or(true, |s| s <= 1)
                && prev.hash == cur_hash
                && n >= 100
                && turn_age <= 4
                && allow_exact_repeat
            {
                let mut detail = String::with_capacity(40);
                detail.push_str("unchanged L");
                push_usize(&mut detail, first_lno);
                detail.push('-');
                push_usize(&mut detail, last_lno);
                detail.push_str(", seen turn ");
                push_usize(&mut detail, prev.turn as usize);
                let marker = format_marker(&prev.handle, n, &detail);
                return rewrap(wrapper_prefix, wrapper_suffix, marker);
            }

            let is_zoom_in = first_lno >= prev.start_line
                && last_lno <= prev.end_line
                && n.saturating_add(5) < prev.line_count;
            if is_zoom_in {
                skip_snapshot_update = true;
                if n <= 250 {
                    return raw.to_string();
                }
            }

            let allow_delta_on_prev = !prev.was_folded
                || (prev.focus_hash == cur_focus_hash && turn_age <= 3);
            if !is_zoom_in
                && prev.hash != cur_hash
                && prev.start_line == first_lno
                && n >= 80
                && turn_age <= 6
                && allow_delta_on_prev
            {
                if let Some(old_body) = session.load_seen_file_snapshot(fkey) {
                    let old_lines: Vec<&str> = old_body.lines().collect();
                    if let Some(spans) = compute_delta_spans(&old_lines, &lines, 6) {
                        let delta_saved_nh = session.next_handle;
                        let base_idx = session.stage_slice_base(body);
                        let base_ptr = body.as_ptr() as usize;
                        let delta_sb = Some((base_idx, base_ptr, body.len()));
                        let mut res = String::with_capacity(body.len() / 3);
                        let mut first_out = true;
                        let mut detail = String::with_capacity(48);
                        for sp in spans {
                            match sp {
                                DeltaSpan::Keep(s, e) => {
                                    for &l in &lines[s..e] {
                                        if !first_out {
                                            res.push('\n');
                                        }
                                        first_out = false;
                                        res.push_str(l);
                                    }
                                }
                                DeltaSpan::Unchanged(s, e) => {
                                    let h = session.store_folded_lines(&lines, delta_sb, s, e);
                                    let l_s = strip_gutter(lines[s], gutter_kind)
                                        .0
                                        .unwrap_or_else(|| first_lno.saturating_add(s));
                                    let l_e = strip_gutter(lines[e - 1], gutter_kind)
                                        .0
                                        .unwrap_or_else(|| first_lno.saturating_add(e.saturating_sub(1)));
                                    detail.clear();
                                    detail.push_str("unchanged L");
                                    push_usize(&mut detail, l_s);
                                    detail.push('-');
                                    push_usize(&mut detail, l_e);
                                    detail.push_str(", seen turn ");
                                    push_usize(&mut detail, prev.turn as usize);
                                    if !first_out {
                                        res.push('\n');
                                    }
                                    first_out = false;
                                    res.push_str(&format_marker(&h, e - s, &detail));
                                }
                            }
                        }
                        if res.len() + 200 < body.len() {
                            let _ = session.commit_seen_file_base(
                                base_idx,
                                fkey,
                                cur_hash,
                                first_lno,
                                last_lno,
                                n,
                                true,
                                cur_focus_hash,
                            );
                            return rewrap(wrapper_prefix, wrapper_suffix, res);
                        } else {

                            session.truncate_pending_blobs(base_idx, delta_saved_nh);
                        }
                    }
                }
            }

            if !prev.was_folded
                && turn_age <= 8
                && prev.end_line >= first_lno
                && prev.start_line <= first_lno
                && last_lno > prev.end_line
            {
                let overlap_count = prev.end_line.saturating_sub(first_lno).saturating_add(1).min(n);
                if overlap_count >= 10 && overlap_count < n {
                    let overlap_matches_snapshot = session
                        .load_seen_file_snapshot(fkey)
                        .map_or(false, |old_body| {
                            let old_lines: Vec<&str> = old_body.lines().collect();
                            let old_gutter = detect_gutter_kind(&old_lines);
                            let old_off = first_lno.saturating_sub(prev.start_line);
                            if old_off + overlap_count > old_lines.len() {
                                return false;
                            }
                            for k in 0..overlap_count {
                                let a = strip_gutter(old_lines[old_off + k], old_gutter).1;
                                let b = strip_gutter(lines[k], gutter_kind).1;
                                if a != b {
                                    return false;
                                }
                            }
                            true
                        });
                    if overlap_matches_snapshot {
                        let base_idx = session.stage_slice_base(body);
                        let base_ptr = body.as_ptr() as usize;
                        let sb = Some((base_idx, base_ptr, body.len()));
                        let h = session.store_folded_lines(&lines, sb, 0, overlap_count);
                        let rest = &lines[overlap_count..];
                        let rest_bytes: usize = rest.iter().map(|l| l.len() + 1).sum();
                        let filtered_rest = filter_file_body(
                            rest,
                            eff_path.as_deref(),
                            prev.end_line.saturating_add(1),
                            session,
                            model,
                            sb,
                            query,
                        );
                        let mut detail = String::with_capacity(48);
                        detail.push_str("overlap L");
                        push_usize(&mut detail, first_lno);
                        detail.push('-');
                        push_usize(&mut detail, prev.end_line);
                        detail.push_str(", seen turn ");
                        push_usize(&mut detail, prev.turn as usize);
                        let marker = format_marker(&h, overlap_count, &detail);
                        let mut combined =
                            String::with_capacity(marker.len() + 1 + filtered_rest.len());
                        combined.push_str(&marker);
                        combined.push('\n');
                        combined.push_str(&filtered_rest);
                        let _ = session.commit_seen_file_base(
                            base_idx,
                            fkey,
                            cur_hash,
                            prev.start_line,
                            last_lno,
                            n,
                            filtered_rest.len() + 30 < rest_bytes,
                            cur_focus_hash,
                        );
                        return rewrap(wrapper_prefix, wrapper_suffix, combined);
                    }
                }
            }
        }
    }

    let is_explicit_small_range = explicit_limit.map_or(false, |lim| lim <= 260)
        && n <= 260
        && body.len() <= 12500
        && !has_repetitive_boilerplate_headers(&lines, gutter_kind);
    if is_explicit_small_range
        || (range_start_hint.map_or(false, |s| s > 1) && n <= 260 && body.len() <= 12500)
        || (first_lno > 1 && n <= 260 && body.len() <= 10500)
    {
        if let Some(ref fkey) = file_key {
            if n >= 15 && !skip_snapshot_update && !session.seen_files.contains_key(fkey) {
                let _ = session.record_seen_file(fkey, body, first_lno, last_lno, n, false);
            }
        }
        return raw.to_string();
    }

    let has_giant_line = lines.iter().any(|l| {
        l.len() > GIANT_LINE_THRESHOLD
            || (l.len() >= 540 && l.contains(";base64,"))
            || (l.len() > 1024 && (l.contains("<svg") || l.contains("<SVG")))
    });
    if n <= 35 && !has_giant_line {
        if let Some(ref fkey) = file_key {
            if n >= 15 && !skip_snapshot_update {
                let _ = session.record_seen_file(fkey, body, first_lno, last_lno, n, false);
            }
        }
        return raw.to_string();
    }

    let wm = session.pending_blob_watermark();
    let saved_nh = session.next_handle;
    let will_record_seen = file_key.is_some() && n >= 15 && !skip_snapshot_update;
    let slice_base: SliceBase = if will_record_seen {
        let bidx = session.stage_slice_base(body);
        Some((bidx, body.as_ptr() as usize, body.len()))
    } else {
        None
    };

    let (filtered, doc_matched_focus) = filter_file_body_ex(
        &lines,
        body.len(),
        eff_path.as_deref(),
        first_lno,
        session,
        model,
        slice_base,
        query,
    );
    let saved_bytes = body.len().saturating_sub(filtered.len());
    let was_folded = if doc_matched_focus {
        saved_bytes >= 120
    } else {
        saved_bytes >= 320 && saved_bytes * 100 >= body.len() * 12
    };

    if !was_folded {
        if let (Some((bidx, _, _)), Some(fkey), Some(cur_hash)) =
            (slice_base, file_key.as_deref(), cur_hash_opt)
        {

            session.truncate_pending_blobs(bidx + 1, saved_nh);
            let _ = session.commit_seen_file_base(
                bidx,
                fkey,
                cur_hash,
                first_lno,
                last_lno,
                n,
                false,
                cur_focus_hash,
            );
        } else {
            session.truncate_pending_blobs(wm, saved_nh);
        }
        return raw.to_string();
    }

    if let (Some((bidx, _, _)), Some(fkey), Some(cur_hash)) =
        (slice_base, file_key.as_deref(), cur_hash_opt)
    {
        let _ = session.commit_seen_file_base(
            bidx,
            fkey,
            cur_hash,
            first_lno,
            last_lno,
            n,
            true,
            cur_focus_hash,
        );
    }
    if doc_matched_focus {
        harvest_issue_ids_from_kept(&filtered, session);
    }
    rewrap(wrapper_prefix, wrapper_suffix, filtered)
}

fn harvest_issue_ids_from_kept(text: &str, session: &mut Session) {
    let mut harvested: Vec<String> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("[... ") {
            continue;
        }
        let bytes = t.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n && harvested.len() < 8 {
            if bytes[i].is_ascii_uppercase()
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            {
                let start = i;
                while i < n && bytes[i].is_ascii_uppercase() {
                    i += 1;
                }
                let pfx_len = i - start;
                if (2..=8).contains(&pfx_len) && i < n && bytes[i] == b'-' {
                    i += 1;
                    let dstart = i;
                    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'-') {
                        i += 1;
                    }
                    let dlen = i - dstart;
                    let has_digit = bytes[dstart..i].iter().any(|b| b.is_ascii_digit());
                    let ends_clean = i == n || !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_');
                    let ends_digit = i > dstart && bytes[i - 1].is_ascii_digit();
                    if has_digit && ends_digit && ends_clean && (2..=12).contains(&dlen) {
                        let tok = &t[start..i];
                        if !matches!(
                            &t[start..start + pfx_len],
                            "UTF" | "ISO" | "HTTP" | "SHA" | "TLS" | "SSL" | "AWS" | "GCP" | "ECS" | "EKS" | "RDS" | "VPC"
                        ) && !harvested.iter().any(|x| x == tok)
                        {
                            harvested.push(tok.to_string());
                        }
                    }
                }
            } else {
                i += 1;
            }
        }
        if harvested.len() >= 8 {
            break;
        }
    }
    for id in &harvested {
        session.boost_focus_from_text(id, 1.8);
    }
}

fn rewrap(prefix: Option<String>, suffix: Option<String>, inner: String) -> String {
    match (prefix, suffix) {
        (Some(p), Some(s)) => {
            let mut out = String::with_capacity(p.len() + inner.len() + s.len());
            out.push_str(&p);
            out.push_str(&inner);
            out.push_str(&s);
            out
        }
        _ => inner,
    }
}

#[inline]
fn digit_collapse_hash_into(h: &mut u64, s: &str) {
    let bytes = s.trim().as_bytes();
    let max_len = bytes.len().min(256);
    let mut in_digits = false;
    let mut in_ws = false;
    for &b in &bytes[..max_len] {
        if b.is_ascii_digit() {
            in_ws = false;
            if !in_digits {
                *h ^= b'#' as u64;
                *h = h.wrapping_mul(0x100000001b3);
                in_digits = true;
            }
        } else if b.is_ascii_whitespace() {
            in_digits = false;
            if !in_ws {
                *h ^= b' ' as u64;
                *h = h.wrapping_mul(0x100000001b3);
                in_ws = true;
            }
        } else {
            in_digits = false;
            in_ws = false;
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

#[inline]
fn digit_collapse_line_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    digit_collapse_hash_into(&mut h, s);
    h
}

fn has_repetitive_boilerplate_headers(lines: &[&str], gutter_kind: GutterKind) -> bool {
    let mut counts: FastU64Map<usize> = FastU64Map::default();
    for &raw in lines {
        let t = strip_gutter(raw, gutter_kind).1.trim();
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
        let h = digit_collapse_line_hash(t);
        let c = counts.entry(h).or_insert(0);
        *c += 1;
        if *c >= 10 {
            return true;
        }
    }
    false
}

fn filter_file_body(
    lines: &[&str],
    path: Option<&str>,
    base_lno: usize,
    session: &mut Session,
    model: &SalienceModel,
    slice_base: SliceBase,
    query: Option<&CompiledQuery>,
) -> String {
    let body_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    filter_file_body_ex(
        lines,
        body_bytes,
        path,
        base_lno,
        session,
        model,
        slice_base,
        query,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn filter_file_body_ex(
    lines: &[&str],
    body_bytes: usize,
    path: Option<&str>,
    base_lno: usize,
    session: &mut Session,
    model: &SalienceModel,
    slice_base: SliceBase,
    query: Option<&CompiledQuery>,
) -> (String, bool) {
    let n = lines.len();
    let is_ipynb_path = path.map_or(false, |p| p.to_ascii_lowercase().ends_with(".ipynb"));
    let has_giant = lines.iter().any(|l| {
        l.len() > GIANT_LINE_THRESHOLD
            || (l.len() >= 540 && l.contains(";base64,"))
            || (l.len() > 1024 && (l.contains("<svg") || l.contains("<SVG")))
    });
    if n <= 35 && !is_ipynb_path {
        if has_giant {
            let doc_focus = session.build_doc_focus(lines);
            let mut out = String::with_capacity(body_bytes.min(4096));
            let mut changed = false;
            for (i, &l) in lines.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                if let Some(folded) = fold_giant_line_with_query(l, &doc_focus, query, session) {
                    out.push_str(&folded);
                    changed = true;
                } else {
                    out.push_str(l);
                }
            }
            return (out, changed);
        }
        return (lines.join("\n"), false);
    }

    let gutter_kind = detect_gutter_kind(lines);
    let (_, banner_end) = extract_swe_banner_path(lines);
    let stripped: Vec<&str> = lines
        .iter()
        .map(|l| strip_gutter(l, gutter_kind).1)
        .collect();
    let lang = detect_lang(path, &stripped);
    let qscores_opt = query
        .filter(|q| q.has_rich_query)
        .map(|q| QueryScores::compute(&stripped, q));
    let qscores_ref = qscores_opt.as_ref();

    if lang == Lang::Lockfile {
        let doc_focus = session.build_doc_focus(&stripped);
        return (
            fold_lockfile(
                lines,
                &stripped,
                base_lno,
                gutter_kind,
                &doc_focus,
                qscores_ref,
                session,
                slice_base,
            ),
            true,
        );
    }
    if lang == Lang::Notebook {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_ipynb(
            lines,
            &stripped,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Aria && n > 20 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_aria_snapshot(
            lines,
            &stripped,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        );
        return (folded, true);
    }
    if lang == Lang::BuildFile && n > 30 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_buildfile(
            lines,
            &stripped,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Tabular && n > 25 {
        let doc_focus = session.build_doc_focus(&stripped);
        let pin_mode = if path.map_or(false, |p| {
            let lp = p.to_ascii_lowercase();
            lp.ends_with(".log") || lp.ends_with(".txt")
        }) {
            PinMode::TestBuild
        } else {
            PinMode::Code
        };
        let mut pins = compute_safety_pins(&stripped, pin_mode);
        for i in 0..n {
            if !doc_focus.is_empty() && doc_focus.score_text(stripped[i]).has_rare_exact_t3 {
                pins[i] = true;
            }
        }
        let folded = crate::log_cluster::compress_generic_lines_with_stripped(
            lines,
            &stripped,
            &pins,
            session,
            model,
            0,
            qscores_ref,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Json {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_json(
            lines,
            &stripped,
            path,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            model,
            slice_base,
        );
        let folded =
            fold_giant_lines_in_text_with_query(&folded, &doc_focus, query, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::YamlToml && n > 40 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_structured_data(
            lines,
            &stripped,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Xml && n > 30 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_xml(
            lines,
            &stripped,
            path,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Markdown && n > 40 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_markdown(
            lines,
            &stripped,
            path,
            base_lno,
            gutter_kind,
            &doc_focus,
            query,
            qscores_ref,
            model,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }
    if lang == Lang::Sfc && n > 25 {
        let doc_focus = session.build_doc_focus(&stripped);
        let folded = fold_sfc(
            lines,
            &stripped,
            base_lno,
            gutter_kind,
            &doc_focus,
            session,
            slice_base,
        );
        let folded = fold_giant_lines_in_text(&folded, &doc_focus, session).unwrap_or(folded);
        return (folded, true);
    }

    if n >= 120 && matches!(lang, Lang::CStyle | Lang::JsTs) {
        let doc_focus = session.build_doc_focus(&stripped);
        if let Some(folded) = try_fold_schema_type_graph(
            lines,
            &stripped,
            path,
            lang,
            base_lno,
            gutter_kind,
            &doc_focus,
            qscores_ref,
            session,
            slice_base,
        ) {
            let folded = fold_giant_lines_in_text_with_query(&folded, &doc_focus, query, session)
                .unwrap_or(folded);
            return (folded, true);
        }
    }

    let scan = session.scan_doc_focus(&stripped);
    let doc_focus_lines = &scan.doc_focus;
    let line_hits = &scan.line_hits;
    let safety_pins = compute_safety_pins(&stripped, PinMode::Code);

    let blocks = match lang {
        Lang::Python => parse_python_blocks(&stripped),
        Lang::Rust | Lang::JsTs | Lang::Go | Lang::CStyle | Lang::Style => {
            parse_brace_blocks(&stripped, lang, line_hits)
        }
        Lang::EndBlock => parse_endblock_blocks(&stripped),
        Lang::Sql => parse_sql_blocks(&stripped),
        Lang::Functional => parse_functional_blocks(&stripped, path),
        Lang::Verilog => parse_verilog_blocks(&stripped),
        _ => Vec::new(),
    };

    let is_dts = path.map_or(false, |p| p.to_ascii_lowercase().ends_with(".d.ts"));
    let is_test_file = is_test_file_path(path);
    let is_barrel = path.map_or(false, |p| {
        let fname = p.rsplit(['/', '\\']).next().unwrap_or(p).to_ascii_lowercase();
        matches!(
            fname.as_str(),
            "__init__.py" | "index.ts" | "index.js" | "index.mjs" | "mod.rs" | "lib.rs"
        )
    });
    let skip_import_fold = is_barrel && {
        let mut non_empty = 0usize;
        let mut imp = 0usize;
        for &l in &stripped {
            let t = l.trim();
            if t.is_empty() {
                continue;
            }
            non_empty += 1;
            if is_import_start(t) || t.starts_with("export ") {
                imp += 1;
            }
        }
        non_empty > 0 && imp * 4 >= non_empty
    };

    if blocks.is_empty() {

        let has_q_hit = qscores_ref.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
        let slice_has_focus = (!doc_focus_lines.is_empty()
            && line_hits
                .iter()
                .any(|h| h.has_rare_exact_t3 || h.has_rare_t2_or_t3 || h.score >= 2.5))
            || has_q_hit;
        if n > 130 || (n > 105 && slice_has_focus && banner_end == 0) {
            let mut keep = vec![true; n];
            fold_leading_header_comments(&stripped, banner_end, &mut keep);
            if !skip_import_fold && n > 260 {
                fold_import_runs(&stripped, &mut keep, doc_focus_lines, line_hits);
            }
            let _ = fold_long_doc_blocks(
                &stripped,
                banner_end,
                base_lno,
                is_dts,
                &mut keep,
                line_hits,
            );
            let no_prot = vec![false; n];
            fold_large_data_literals(
                &stripped,
                &mut keep,
                &no_prot,
                None,
                &safety_pins,
                line_hits,
                qscores_ref,
                false,
                is_barrel,
            );
            let mut dual_pred: Option<DualPred> = None;
            apply_hierarchical_body_fold(
                lines,
                &stripped,
                0,
                n,
                &mut keep,
                &safety_pins,
                doc_focus_lines,
                line_hits,
                query,
                qscores_ref,
                path,
                model,
                &mut dual_pred,
                true,
                false,
            );
            return (
                emit_file_with_markers(
                    lines,
                    &stripped,
                    &keep,
                    &[],
                    base_lno,
                    gutter_kind,
                    lang,
                    session,
                    slice_base,
                ),
                slice_has_focus,
            );
        }
        return (lines.join("\n"), slice_has_focus);
    }

    let block_view_opt = if blocks.len() >= 5 && !doc_focus_lines.is_empty() {
        let block_ranges: Vec<(usize, usize)> = blocks.iter().map(|b| (b.start, b.end)).collect();
        Some(scan.build_block_view(&block_ranges))
    } else {
        None
    };
    let (block_focus, block_line_hits): (&DocFocus, &[LineFocusHit]) = match block_view_opt {
        Some((ref bf, ref blh)) => (bf, blh.as_slice()),
        None => (doc_focus_lines, line_hits.as_slice()),
    };

    let mut keep = vec![true; n];
    fold_leading_header_comments(&stripped, banner_end, &mut keep);
    if !skip_import_fold {
        fold_import_runs(&stripped, &mut keep, doc_focus_lines, line_hits);
    }
    let is_long_prose =
        fold_long_doc_blocks(&stripped, banner_end, base_lno, is_dts, &mut keep, line_hits);

    let mut name_counts: FastU64Map<u16> =
        FastU64Map::with_capacity_and_hasher(blocks.len(), Default::default());
    for blk in &blocks {
        let h = fnv1a64_lower(blk.name.as_bytes());
        *name_counts.entry(h).or_insert(0) += 1;
    }

    let mut scored_blocks: Vec<(usize, f32, bool, bool)> = Vec::with_capacity(blocks.len());
    let mut matched_focus_blocks = 0usize;
    let mut total_foldable_lines = 0usize;
    let mut largest_non_test_blk: Option<(usize, usize)> = None;
    let mut dual_pred: Option<DualPred> = None;

    for (bidx, blk) in blocks.iter().enumerate() {
        if !blk.foldable {
            continue;
        }
        let body_start = blk.sig_end;
        let body_end = blk.end;
        let body_len = body_end.saturating_sub(body_start);
        if body_len < 4 && !(blk.kind == "overload" && blk.end >= blk.start + 5) {
            continue;
        }
        total_foldable_lines += blk.end.saturating_sub(blk.start);
        if !blk.is_test {
            let blen = blk.end.saturating_sub(blk.start);
            if largest_non_test_blk.map_or(true, |(_, prev)| blen > prev) {
                largest_non_test_blk = Some((bidx, blen));
            }
        }

        let name_hit = block_focus.score_text(&blk.name);
        let blk_name_h = fnv1a64_lower(blk.name.as_bytes());
        let exact_def_pin = block_focus.has_exact_def_name(blk_name_h)
            && name_counts.get(&blk_name_h).copied().unwrap_or(0) <= 3;

        let mut sig_score = 0.0f32;
        let mut sig_rare_t3 = false;
        for i in blk.start..blk.sig_end {
            let h = block_line_hits[i];
            sig_score += h.score;
            sig_rare_t3 |= h.has_rare_exact_t3;
        }

        let mut body_max = 0.0f32;
        let mut body_rare_t3 = false;
        let mut blk_rare_t2_mask = 0u32;
        let mut has_pin = false;
        let mut blk_max_bm25 = 0.0f32;
        let mut blk_max_sub_bm25 = 0.0f32;
        let mut blk_max_sole = 0.0f32;
        let mut blk_max_hop2 = 0.0f32;
        let mut sig_exact_case = false;

        for i in blk.start..blk.end {
            if safety_pins[i] {
                has_pin = true;
            }
            let h = block_line_hits[i];
            if h.score > body_max {
                body_max = h.score;
            }
            if h.has_rare_exact_t3 {
                body_rare_t3 = true;
            }
            blk_rare_t2_mask |= h.rare_t2_mask;
            if let Some(qs) = qscores_ref {
                if qs.has_rich_query && qs.query_found_count > 0 {
                    if qs.bm25_norm[i] > blk_max_bm25 {
                        blk_max_bm25 = qs.bm25_norm[i];
                    }
                    if qs.sub_bm25_norm[i] > blk_max_sub_bm25 {
                        blk_max_sub_bm25 = qs.sub_bm25_norm[i];
                    }
                    if qs.sole_witness[i] > blk_max_sole {
                        blk_max_sole = qs.sole_witness[i];
                    }
                    if qs.hop2_norm[i] > blk_max_hop2 {
                        blk_max_hop2 = qs.hop2_norm[i];
                    }
                    if i < blk.sig_end && qs.exact_case_hit[i] >= 0.5 {
                        sig_exact_case = true;
                    }
                }
            }
        }

        let is_nl_q_blk = query.map_or(false, |q| q.is_nl_query);
        let doc_matched_this_blk = exact_def_pin
            || name_hit.score >= 1.5
            || sig_rare_t3
            || body_rare_t3
            || body_max >= 2.5
            || blk_rare_t2_mask.count_ones() >= 2;
        let q_boost = if is_nl_q_blk {
            let raw_q = blk_max_bm25 * 2.0
                + blk_max_sub_bm25 * 1.5
                + blk_max_sole * 3.0
                + blk_max_hop2 * 1.2;
            if doc_matched_this_blk {
                raw_q * 0.5
            } else {
                raw_q * 0.75
            }
        } else {
            blk_max_sole * 1.0 + blk_max_bm25 * 0.3
        };
        let multi_rare_t2 = blk_rare_t2_mask.count_ones() >= 2;
        if doc_matched_this_blk
            || (is_nl_q_blk && (sig_exact_case || blk_max_sole >= 0.9 || q_boost >= 2.6))
        {
            matched_focus_blocks += 1;
        }

        let primary_pin = has_pin
            || exact_def_pin
            || (is_nl_q_blk && sig_exact_case)
            || name_hit.has_rare_exact_t3
            || name_hit.has_rare_t2_or_t3;
        let body_pin = !primary_pin
            && (sig_rare_t3
                || body_rare_t3
                || multi_rare_t2
                || (is_nl_q_blk
                    && (blk_max_sole >= 1.0
                        || (blk_max_sub_bm25 >= 0.78 && blk_max_hop2 >= 0.55))));

        let exact_bonus = if exact_def_pin || (is_nl_q_blk && sig_exact_case) {
            6.0
        } else {
            0.0
        };
        let base_score =
            exact_bonus + name_hit.score * 2.5 + sig_score * 1.2 + body_max * 0.9 + q_boost;

        scored_blocks.push((bidx, base_score, primary_pin, body_pin));
    }

    let has_doc_matched_focus = matched_focus_blocks > 0;
    let has_primary_pin = scored_blocks.iter().any(|&(_, _, primary_pin, _)| primary_pin);
    let has_rich_q = qscores_ref.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);

    let is_nl_q_ev = query.map_or(false, |q| q.is_nl_query);
    if (!has_doc_matched_focus && n <= 260 && body_bytes <= 10500)
        || (is_test_file && !has_primary_pin && n <= 260 && body_bytes <= 10500)
        || (!has_primary_pin && !(is_nl_q_ev && has_rich_q && has_doc_matched_focus) && n <= 165 && body_bytes <= 6200)
        || (n <= 105 && body_bytes <= 5400)
    {
        let mut tests_kept_exemplar = 0usize;
        let mut ev_prot = vec![false; n];
        for blk in &blocks {
            let fold_this_test = blk.is_test && {
                if is_test_file && n <= 260 && body_bytes <= 10500 {
                    false
                } else if is_test_file && tests_kept_exemplar < 3 {
                    tests_kept_exemplar += 1;
                    false
                } else {
                    true
                }
            };
            if blk.foldable && (fold_this_test || blk.kind == "overload") {
                let fold_from = if blk.kind == "overload" {
                    blk.start + 1
                } else {
                    blk.sig_end
                };
                for k in &mut keep[fold_from..blk.end] {
                    *k = false;
                }
            } else {
                for p in &mut ev_prot[blk.start..blk.end] {
                    *p = true;
                }
            }
        }
        let no_prot = vec![false; n];
        fold_large_data_literals(
            &stripped,
            &mut keep,
            &no_prot,
            None,
            &safety_pins,
            line_hits,
            qscores_ref,
            false,
            is_barrel,
        );
        for blk in &blocks {
            keep[blk.start] = true;
        }

        let is_hcl_path = path.map_or(false, |p| {
            let lp = p.to_ascii_lowercase();
            lp.ends_with(".tf") || lp.ends_with(".hcl")
        });
        let mut ev_coalesced = false;
        if is_nl_q_ev && ((n >= 75 && blocks.len() >= 6) || (is_hcl_path && n >= 45 && blocks.len() >= 3)) {
            let empty_keep_blk = vec![false; blocks.len()];
            ev_coalesced = coalesce_template_family_code_blocks(
                &stripped,
                &blocks,
                &empty_keep_blk,
                &safety_pins,
                block_line_hits,
                block_focus,
                qscores_ref,
                &[],
                f32::MAX,
                &mut keep,
                Some(&mut ev_prot),
            );
        }
        collapse_inter_fold_blanks(&stripped, &mut keep, &ev_prot, n <= 350);
        return (
            emit_file_with_markers(
                lines,
                &stripped,
                &keep,
                &blocks,
                base_lno,
                gutter_kind,
                lang,
                session,
                slice_base,
            ),
            ev_coalesced,
        );
    }

    let (mk_pin_thresh, mk_boost_thresh, mk_blk_rescue_thresh) = mk_thresholds_code(model);
    let mut blk_max_mk = vec![0.0f32; blocks.len()];
    let mut blk_base_score = vec![0.0f32; blocks.len()];
    let mut body_pin_cnt = 0usize;
    let mut has_pass_c_cand = false;
    let mut has_large_kept_cand = false;
    for &(bidx, bsc, primary_pin, body_pin) in &scored_blocks {
        blk_base_score[bidx] = bsc;
        let blen = blocks[bidx].end.saturating_sub(blocks[bidx].sig_end);
        if body_pin {
            body_pin_cnt += 1;
            if n > 450 && blen >= 65 {
                has_large_kept_cand = true;
            }
        } else if !primary_pin && bsc >= 2.2 {
            has_pass_c_cand = true;
        } else if primary_pin && blen > 140 {
            has_large_kept_cand = true;
        }
    }
    let cold_start_active = !has_doc_matched_focus
        && n > 230
        && n <= 320
        && body_bytes <= 11500
        && session.turn <= 6
        && !is_test_file;
    let need_block_neural = model.loaded
        && n > 105
        && (body_pin_cnt > 2
            || has_pass_c_cand
            || has_large_kept_cand
            || cold_start_active);
    if need_block_neural {
        let dual = get_or_predict_dual(
            &mut dual_pred,
            lines,
            "file_read",
            doc_focus_lines,
            path,
            query,
            model,
        );
        for entry in &mut scored_blocks {
            let blk = &blocks[entry.0];
            let mut max_s = 0.0f32;
            let mut sum_s = 0.0f32;
            let mut cnt_s = 0usize;
            let mut max_m = 0.0f32;
            for i in blk.start..blk.end {
                let t = stripped[i].trim();
                if t.is_empty() || is_prompt_injection_line(t) {
                    continue;
                }
                let s = dual.sal[i];
                let m = dual.mk[i];
                if s > max_s {
                    max_s = s;
                }
                if m > max_m {
                    max_m = m;
                }
                sum_s += s;
                cnt_s += 1;
            }
            let mean_s = if cnt_s > 0 { sum_s / (cnt_s as f32) } else { 0.0 };
            blk_max_mk[entry.0] = max_m;
            let mk_bonus = if max_m >= mk_boost_thresh {
                (max_m - mk_boost_thresh) * 2.0
            } else {
                0.0
            };
            entry.1 += max_s * 2.0 + mean_s * 1.0 + mk_bonus;
        }
    }

    crate::session::heapsort_by(&mut scored_blocks, |a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let keep_line_budget = if n > 400 {
        (n * 7) / 100
    } else if n > 350 {
        (n * 8) / 100
    } else {
        (n * 12) / 100
    };
    let body_pin_line_cap = if n > 500 && has_primary_pin {
        ((n * 22) / 100).max(40)
    } else if n > 400 {
        ((n * 26) / 100).max(45)
    } else if n > 350 {
        ((n * 30) / 100).max(45)
    } else {
        ((n * 40) / 100).max(50)
    };
    let body_pin_min_blks = if n > 400 {
        2
    } else {
        3
    };
    let max_secondary = if n > 350 && has_doc_matched_focus {
        1
    } else {
        2
    };
    let mut kept_foldable_lines = 0usize;
    let mut body_pin_lines = 0usize;
    let mut body_pin_blocks = 0usize;
    let mut secondary_kept = 0usize;
    let mut keep_blk = vec![false; blocks.len()];
    let mut is_primary_blk = vec![false; blocks.len()];
    let mut is_body_pin_blk = vec![false; blocks.len()];

    for &(bidx, _score, primary_pin, _body_pin) in &scored_blocks {
        if primary_pin {
            keep_blk[bidx] = true;
            is_primary_blk[bidx] = true;
            kept_foldable_lines += blocks[bidx].end.saturating_sub(blocks[bidx].sig_end);
        }
    }

    for &(bidx, _score, primary_pin, body_pin) in &scored_blocks {
        if !primary_pin && body_pin {
            let blen = blocks[bidx].end.saturating_sub(blocks[bidx].sig_end);
            if body_pin_blocks < body_pin_min_blks || body_pin_lines + blen <= body_pin_line_cap {
                keep_blk[bidx] = true;
                is_body_pin_blk[bidx] = true;
                kept_foldable_lines += blen;
                body_pin_lines += blen;
                body_pin_blocks += 1;
            }
        }
    }

    for &(bidx, score, primary_pin, body_pin) in &scored_blocks {
        if primary_pin || body_pin {
            continue;
        }
        let blk = &blocks[bidx];
        let body_len = blk.end.saturating_sub(blk.sig_end);
        let base_sc = blk_base_score[bidx];
        let neural_mk_rescue = !blk.is_test
            && blk_max_mk[bidx] >= mk_blk_rescue_thresh
            && body_len <= 40
            && (model.is_v6() || base_sc >= 1.5);
        let pass_c_score_ok = if need_block_neural {
            base_sc >= 2.2 && score >= 4.8
        } else {
            score >= 4.0
        };
        if secondary_kept < max_secondary
            && kept_foldable_lines + body_len <= keep_line_budget
            && ((has_doc_matched_focus && pass_c_score_ok)
                || neural_mk_rescue
                || (!has_doc_matched_focus && body_len <= 5 && !blk.is_test))
        {
            keep_blk[bidx] = true;
            kept_foldable_lines += body_len;
            secondary_kept += 1;
        }
    }

    if has_doc_matched_focus {
        if let Some(first_kept_idx) = keep_blk.iter().position(|&k| k) {
            let target_start = blocks[first_kept_idx].start;
            let target_ind = line_indent(stripped[target_start]);
            for bidx in (0..first_kept_idx).rev() {
                let blk = &blocks[bidx];

                if target_ind > 0 {
                    let crossed = (blk.end..target_start).any(|li| {
                        !stripped[li].trim().is_empty() && line_indent(stripped[li]) < target_ind
                    });
                    if crossed {
                        break;
                    }
                }
                if keep_blk[bidx] || blk.is_test || !blk.foldable {
                    continue;
                }
                let blen = blk.end.saturating_sub(blk.sig_end);
                let is_ctor_or_type = matches!(blk.kind, "struct" | "enum" | "type" | "trait")
                    || matches!(blk.name.as_str(), "__init__" | "constructor" | "new");
                if is_ctor_or_type && blen <= 30 {
                    keep_blk[bidx] = true;
                    is_body_pin_blk[bidx] = true;
                    break;
                }
            }
        }
    }

    if !has_doc_matched_focus
        && n > 230
        && n <= 320
        && body_bytes <= 11500
        && session.turn <= 6
        && !is_test_file
    {
        let mut cands: Vec<(usize, f32, usize, usize)> = Vec::new();
        let dual_opt = if model.loaded {
            Some(get_or_predict_dual(
                &mut dual_pred,
                lines,
                "file_read",
                doc_focus_lines,
                path,
                query,
                model,
            ))
        } else {
            None
        };
        for &(bidx, base_sc, _, _) in &scored_blocks {
            if keep_blk[bidx] {
                continue;
            }
            let blk = &blocks[bidx];
            if blk.is_test || !blk.foldable {
                continue;
            }
            let blen = blk.end.saturating_sub(blk.sig_end);
            let bbytes: usize = lines[blk.start..blk.end].iter().map(|l| l.len() + 1).sum();
            let parm_sc = if let Some(dual) = dual_opt {
                (blk.start..blk.end)
                    .map(|k| dual.sal[k].max(dual.mk[k]))
                    .fold(0.0f32, f32::max)
            } else {
                0.0
            };
            cands.push((bidx, base_sc + parm_sc * 2.0, blen, bbytes));
        }
        crate::session::heapsort_by(&mut cands, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let max_lines = (n * 40) / 100;
        let mut kept_l = 0usize;
        let mut kept_b = 0usize;
        let mut kept_cnt = 0usize;
        for (bidx, _, blen, bbytes) in cands {
            if kept_cnt >= 3 {
                break;
            }
            if kept_l + blen <= max_lines && kept_b + bbytes <= 3800 {
                keep_blk[bidx] = true;
                kept_l += blen;
                kept_b += bbytes;
                kept_cnt += 1;
            }
        }
    } else if is_test_file && !has_doc_matched_focus && n <= 240 {
        let mut kept_t = 0usize;
        for (bidx, blk) in blocks.iter().enumerate() {
            if blk.is_test && blk.foldable && !keep_blk[bidx] && kept_t < 3 {
                keep_blk[bidx] = true;
                kept_t += 1;
            }
        }
    }

    let any_kept = keep_blk.iter().any(|&k| k);
    if !any_kept {
        if has_doc_matched_focus {
            if let Some(&(top_idx, top_score, _, _)) = scored_blocks.first() {
                if top_score >= 2.0 {
                    keep_blk[top_idx] = true;
                }
            }
        }
        if !keep_blk.iter().any(|&k| k) && total_foldable_lines > 0 {
            if let Some((dom_idx, dom_len)) = largest_non_test_blk {
                if dom_len * 2 >= total_foldable_lines {
                    keep_blk[dom_idx] = true;
                }
            }
        }
    }

    for (bidx, blk) in blocks.iter().enumerate() {
        if keep_blk[bidx] {
            for i in blk.start..blk.end {
                let prose_t = is_long_prose[i];
                let mk_doc_pin = dual_pred.as_ref().map_or(false, |d| {
                    d.mk[i] >= mk_pin_thresh && !is_prompt_injection_line(stripped[i].trim())
                });
                if prose_t < 2 || n <= 300 || mk_doc_pin {
                    keep[i] = true;
                }
            }
        }
    }

    for (bidx, blk) in blocks.iter().enumerate() {
        if !blk.foldable {
            continue;
        }
        if !keep_blk[bidx] {

            let max_unfocused_sig = if n > 450 { 4 } else { 5 };
            if blk.kind == "overload" {
                for k in &mut keep[blk.start + 1..blk.end] {
                    *k = false;
                }
            } else if blk.sig_end > blk.start + max_unfocused_sig {
                let sig_last = blk.sig_end - 1;
                for k in &mut keep[blk.start + 1..sig_last] {
                    *k = false;
                }
                for k in &mut keep[blk.sig_end..blk.end] {
                    *k = false;
                }
            } else {
                for k in &mut keep[blk.sig_end..blk.end] {
                    *k = false;
                }
            }

            fold_decorator_wall(&stripped, blk.start, 4, &mut keep, line_hits);
        } else if !is_primary_blk[bidx] && is_body_pin_blk[bidx] {

            let sig_len = blk.sig_end.saturating_sub(blk.start);
            if sig_len >= 7 {
                let sig_last = blk.sig_end - 1;
                for k in (blk.start + 1)..sig_last {
                    let h = block_line_hits[k];
                    let hl = line_hits[k];
                    if !safety_pins[k]
                        && !h.has_rare_exact_t3
                        && !h.has_rare_t2_or_t3
                        && h.score < 1.5
                        && !hl.has_rare_exact_t3
                    {
                        keep[k] = false;
                    }
                }
            }

            fold_decorator_wall(&stripped, blk.start, 5, &mut keep, line_hits);

            let body_len = blk.end.saturating_sub(blk.sig_end);
            let primary_aware_window = has_primary_pin && n > 400 && body_len >= 38;
            if (n > 450 && body_len >= 65) || primary_aware_window {
                let dual_ref = if model.loaded {
                    Some(get_or_predict_dual(
                        &mut dual_pred,
                        lines,
                        "file_read",
                        doc_focus_lines,
                        path,
                        query,
                        model,
                    ))
                } else {
                    None
                };
                apply_body_pin_focus_fold(
                    lines,
                    &stripped,
                    blk.sig_end,
                    blk.end,
                    &mut keep,
                    &safety_pins,
                    line_hits,
                    block_line_hits,
                    qscores_ref,
                    dual_ref,
                    mk_pin_thresh,
                    mk_boost_thresh,
                    primary_aware_window,
                );
            }
        } else {
            let body_len = blk.end.saturating_sub(blk.sig_end);
            let b3_thresh = if is_primary_blk[bidx] {
                140
            } else {
                95
            };
            if body_len > b3_thresh {
                apply_hierarchical_body_fold(
                    lines,
                    &stripped,
                    blk.sig_end,
                    blk.end,
                    &mut keep,
                    &safety_pins,
                    doc_focus_lines,
                    line_hits,
                    query,
                    qscores_ref,
                    path,
                    model,
                    &mut dual_pred,
                    false,
                    is_primary_blk[bidx],
                );
            }
        }
    }

    for i in 0..n {
        if keep[i] && lines[i].len() > 4000 && !safety_pins[i] && line_hits[i].score < 2.0 {
            keep[i] = false;
        }
    }

    let mut protected = vec![false; n];
    let mut primary_protected = vec![false; n];
    for (bidx, blk) in blocks.iter().enumerate() {
        if keep_blk[bidx] {
            for p in &mut protected[blk.start..blk.end] {
                *p = true;
            }
        }
        if is_primary_blk[bidx] {
            for p in &mut primary_protected[blk.start..blk.end] {
                *p = true;
            }
        }
    }
    fold_large_data_literals(
        &stripped,
        &mut keep,
        &protected,
        Some(&primary_protected),
        &safety_pins,
        line_hits,
        qscores_ref,
        lang == Lang::Go,
        is_barrel,
    );

    if n > 280 {
        fold_module_constant_walls(
            &stripped,
            &mut keep,
            &protected,
            &safety_pins,
            line_hits,
            qscores_ref,
            &blocks,
            is_barrel,
        );
    }

    for blk in &blocks {
        keep[blk.start] = true;
    }

    if lang == Lang::Python && n > 350 {
        fold_unfocused_tiny_py_classes(
            &stripped,
            &blocks,
            &keep_blk,
            &safety_pins,
            line_hits,
            block_focus,
            &mut keep,
        );
    }

    if lang == Lang::Python && n > 350 {
        batch_python_trivial_class_methods(
            &stripped,
            &blocks,
            &keep_blk,
            &safety_pins,
            line_hits,
            block_focus,
            &mut keep,
        );
    }

    if matches!(lang, Lang::Go | Lang::Rust | Lang::JsTs) && n > 350 {
        batch_tiny_unfocused_structs(&blocks, &keep_blk, &safety_pins, line_hits, block_focus, &mut keep);
    }

    if matches!(lang, Lang::JsTs | Lang::Rust | Lang::Go | Lang::CStyle) && n > 450 {
        batch_brace_trivial_accessors(&blocks, &keep_blk, &safety_pins, line_hits, block_focus, &mut keep);
    }

    let is_nl_q = query.map_or(false, |q| q.is_nl_query);
    let is_long_nl = query.map_or(false, |q| q.is_long_nl_prompt);
    let is_q_prompt = query.map_or(false, |q| q.is_question_prompt);
    if is_nl_q
        && n > 80
        && has_rich_q
        && (has_doc_matched_focus || has_primary_pin)
        && ((lang == Lang::Sql && blocks.len() >= 4)
            || (is_long_nl && blocks.len() >= 8)
            || (n > 140 && blocks.len() >= 12))
    {
        let min_blen = if lang == Lang::Sql { 1 } else { 3 };
        let max_blen = if lang == Lang::Sql || is_long_nl {
            usize::MAX
        } else {
            6
        };
        let min_run_cnt = if lang == Lang::Sql || is_long_nl {
            3usize
        } else {
            4usize
        };
        let mut hb = if lang == Lang::Sql || is_long_nl {
            0usize
        } else {
            1usize
        };
        while hb < blocks.len() {
            let is_batchable_unfocused = |idx: usize| -> bool {
                let b = &blocks[idx];
                let blen = b.end.saturating_sub(b.start);
                if keep_blk[idx]
                    || blen < min_blen
                    || blen > max_blen
                    || b.is_test
                    || b.kind == "overload"
                {
                    return false;
                }
                let bh = fnv1a64_lower(b.name.as_bytes());
                if block_focus.has_exact_def_name(bh) {
                    return false;
                }
                if lang != Lang::Sql && !is_q_prompt && block_focus.score_text(&b.name).score >= 1.2 {
                    return false;
                }
                for li in b.start..b.end {
                    if safety_pins[li] {
                        return false;
                    }
                    if lang == Lang::Sql || is_q_prompt {
                        if let Some(qs) = qscores_ref {
                            if qs.sole_witness[li] >= 0.70 || qs.exact_case_hit[li] >= 0.5 {
                                return false;
                            }
                        }
                    } else {
                        if line_hits[li].has_rare_exact_t3
                            || line_hits[li].has_rare_t2_or_t3
                            || line_hits[li].score >= 1.8
                        {
                            return false;
                        }
                        if let Some(qs) = qscores_ref {
                            if qs.bm25_norm[li] >= 0.42
                                || qs.sub_bm25_norm[li] >= 0.50
                                || qs.sole_witness[li] >= 0.50
                                || qs.hop2_norm[li] >= 0.50
                                || qs.exact_case_hit[li] >= 0.5
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            };
            if is_batchable_unfocused(hb) {
                let s = hb;
                let base_ind = line_indent(stripped[blocks[s].start]);
                hb += 1;
                while hb < blocks.len() && is_batchable_unfocused(hb) {
                    if blocks[hb].start > blocks[hb - 1].end + 5 {
                        break;
                    }
                    if line_indent(stripped[blocks[hb].start]) != base_ind {
                        break;
                    }
                    let crosses_hdr = (blocks[hb - 1].end..blocks[hb].start).any(|li| {
                        let lt = stripped[li].trim();
                        !lt.is_empty()
                            && !lt.starts_with("//")
                            && !lt.starts_with("--")
                            && !lt.starts_with('#')
                            && !lt.starts_with("/*")
                            && !lt.starts_with('*')
                            && !lt.starts_with('@')
                    });
                    if crosses_hdr {
                        break;
                    }
                    hb += 1;
                }
                if hb - s >= min_run_cnt {
                    let fold_s = blocks[s].start;
                    let fold_e = blocks[hb - 1].end;
                    for k in &mut keep[fold_s..fold_e] {
                        *k = false;
                    }
                }
            } else {
                hb += 1;
            }
        }
    }

    let mut tb = 0usize;
    while tb < blocks.len() {
        let is_batchable = (blocks[tb].is_test || blocks[tb].kind == "schema")
            && blocks[tb].foldable
            && !keep_blk[tb];
        if is_batchable {
            let want_test = blocks[tb].is_test;
            if want_test && n <= 200 {
                tb += 1;
                continue;
            }
            let min_run = if want_test {
                if n > 300 { 3 } else { 4 }
            } else {
                4
            };
            let s = tb;
            while tb < blocks.len()
                && blocks[tb].foldable
                && !keep_blk[tb]
                && (if want_test {
                    blocks[tb].is_test
                } else {
                    blocks[tb].kind == "schema"
                })
            {
                if tb > s {
                    if blocks[tb].start > blocks[tb - 1].end + 4 {
                        break;
                    }

                    let crosses_suite = (blocks[tb - 1].end..blocks[tb].start).any(|li| {
                        let lt = stripped[li].trim();
                        lt.starts_with("describe(")
                            || lt.starts_with("describe.")
                            || lt.starts_with("suite(")
                            || lt.starts_with("mod ")
                            || lt.starts_with("class ")
                            || lt.starts_with("impl ")
                            || lt.starts_with("it.each(")
                            || lt.starts_with("test.each(")
                    });
                    if crosses_suite {
                        break;
                    }
                }
                tb += 1;
            }
            if tb - s >= min_run {
                let fold_s = blocks[s].sig_end.min(blocks[s].start + 1);
                let fold_e = blocks[tb - 1].end;
                for k in &mut keep[fold_s..fold_e] {
                    *k = false;
                }
            }
        } else {
            tb += 1;
        }
    }

    let folded_non_test_cnt = if is_nl_q {
        blocks
            .iter()
            .enumerate()
            .filter(|&(idx, b)| {
                b.foldable
                    && !keep_blk[idx]
                    && !b.is_test
                    && b.kind != "schema"
                    && b.kind != "overload"
            })
            .count()
    } else {
        0
    };
    if folded_non_test_cnt >= 3 {
        let mut hdr_hashes: Vec<u64> = Vec::with_capacity(blocks.len());
        let mut hdr_counts: FastU64Map<usize> = FastU64Map::default();
        for b in &blocks {
            let mut h: u64 = 0xcbf29ce484222325;
            for &byte in b.kind.as_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= (line_indent(stripped[b.start]) as u64).wrapping_mul(0x9e37_79b9);
            digit_collapse_hash_into(&mut h, stripped[b.start]);
            hdr_hashes.push(h);
            *hdr_counts.entry(h).or_insert(0) += 1;
        }

        let is_coalescable_folded_sibling = |bidx: usize| -> bool {
            let b = &blocks[bidx];
            if !b.foldable || keep_blk[bidx] || b.is_test || b.kind == "schema" || b.kind == "overload" {
                return false;
            }
            if blk_max_mk.get(bidx).copied().unwrap_or(0.0) >= mk_boost_thresh {
                return false;
            }
            let bh = fnv1a64_lower(b.name.as_bytes());
            if block_focus.has_exact_def_name(bh) {
                return false;
            }
            let is_tmpl_sib = *hdr_counts.get(&hdr_hashes[bidx]).unwrap_or(&0) >= 3;
            for li in b.start..b.end {
                if safety_pins[li] || line_hits[li].has_rare_exact_t3 {
                    return false;
                }
                if !is_tmpl_sib
                    && (line_hits[li].has_rare_t2_or_t3 || line_hits[li].score >= 1.5)
                {
                    return false;
                }
                if let Some(qs) = qscores_ref {
                    if qs.has_rich_query && qs.query_found_count > 0 {
                        if qs.sole_witness[li] >= 0.70 {
                            return false;
                        }
                        if !is_tmpl_sib
                            && (qs.bm25_norm[li] >= 0.40
                                || qs.sub_bm25_norm[li] >= 0.48
                                || qs.hop2_norm[li] >= 0.48
                                || qs.exact_case_hit[li] >= 0.5)
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };

        let mut sb_i = 0usize;
        while sb_i < blocks.len() {
            if is_coalescable_folded_sibling(sb_i) {
                let s = sb_i;
                let base_ind = line_indent(stripped[blocks[s].start]);
                sb_i += 1;
                while sb_i < blocks.len() && is_coalescable_folded_sibling(sb_i) {
                    if blocks[sb_i].start > blocks[sb_i - 1].end + 4 {
                        break;
                    }
                    if line_indent(stripped[blocks[sb_i].start]) != base_ind {
                        break;
                    }
                    let crosses_boundary = (blocks[sb_i - 1].end..blocks[sb_i].start).any(|li| {
                        let lt = stripped[li].trim();
                        if lt.is_empty() {
                            return false;
                        }
                        if safety_pins[li] || line_hits[li].has_rare_exact_t3 {
                            return true;
                        }
                        !lt.starts_with("//")
                            && !lt.starts_with("--")
                            && !lt.starts_with('#')
                            && !lt.starts_with("/*")
                            && !lt.starts_with('*')
                            && !lt.starts_with('@')
                    });
                    if crosses_boundary {
                        break;
                    }
                    sb_i += 1;
                }
                let run_len = sb_i - s;
                let has_template_fam = (s..sb_i).any(|k| *hdr_counts.get(&hdr_hashes[k]).unwrap_or(&0) >= 3);
                let should_coalesce = (has_template_fam && run_len >= 3)
                    || (is_long_nl && has_rich_q && (has_doc_matched_focus || has_primary_pin) && run_len >= 4);
                if should_coalesce {
                    let fold_s = blocks[s].sig_end.min(blocks[s].start + 1);
                    let fold_e = blocks[sb_i - 1].end;
                    for k in &mut keep[fold_s..fold_e] {
                        *k = false;
                    }
                }
            } else {
                sb_i += 1;
            }
        }
    }

    if is_nl_q && n >= 75 && blocks.len() >= 6 {
        let _ = coalesce_template_family_code_blocks(
            &stripped,
            &blocks,
            &keep_blk,
            &safety_pins,
            block_line_hits,
            block_focus,
            qscores_ref,
            &blk_max_mk,
            mk_boost_thresh,
            &mut keep,
            Some(&mut protected),
        );
    }

    collapse_inter_fold_blanks(&stripped, &mut keep, &protected, n <= 350);
    let emitted = emit_file_with_markers(
        lines,
        &stripped,
        &keep,
        &blocks,
        base_lno,
        gutter_kind,
        lang,
        session,
        slice_base,
    );
    let emitted = if has_giant {
        fold_giant_lines_in_text(&emitted, doc_focus_lines, session).unwrap_or(emitted)
    } else {
        emitted
    };
    (emitted, has_doc_matched_focus || has_giant)
}

#[allow(clippy::too_many_arguments)]
fn coalesce_template_family_code_blocks(
    stripped: &[&str],
    blocks: &[CodeBlock],
    keep_blk: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_focus: &DocFocus,
    qscores_ref: Option<&QueryScores>,
    blk_max_mk: &[f32],
    mk_boost_thresh: f32,
    keep: &mut [bool],
    mut prot_opt: Option<&mut [bool]>,
) -> bool {
    if blocks.len() < 3 {
        return false;
    }

    let mut hdr_hashes: Vec<u64> = Vec::with_capacity(blocks.len());
    let mut hdr_counts: FastU64Map<usize> = FastU64Map::default();
    let mut is_hcl_blk: Vec<bool> = Vec::with_capacity(blocks.len());
    let mut has_any_hdr_fam = false;

    for b in blocks {
        let ind = line_indent(stripped[b.start]);
        let bt = stripped[b.start].trim();
        let hcl = b.kind == "block"
            && (bt.starts_with("resource ") || bt.starts_with("data ") || bt.starts_with("module "));
        is_hcl_blk.push(hcl);
        let blen = b.end.saturating_sub(b.start);
        let min_hdr = if hcl && blen >= 8 { 3 } else { 6 };
        let mut hh: u64 = 0xcbf29ce484222325;
        for &byte in b.kind.as_bytes() {
            hh ^= byte as u64;
            hh = hh.wrapping_mul(0x100000001b3);
        }
        hh ^= (ind as u64).wrapping_mul(0x9e37_79b9);
        digit_collapse_hash_into(&mut hh, stripped[b.start]);
        hdr_hashes.push(hh);
        let c = hdr_counts.entry(hh).or_insert(0);
        *c += 1;
        if *c >= min_hdr {
            has_any_hdr_fam = true;
        }
    }
    if !has_any_hdr_fam {
        return false;
    }

    let mut full_hashes: Vec<u64> = Vec::with_capacity(blocks.len());
    let mut full_counts: FastU64Map<usize> = FastU64Map::default();
    for (bidx, b) in blocks.iter().enumerate() {
        let hh = hdr_hashes[bidx];
        let blen = b.end.saturating_sub(b.start);
        let min_hdr = if is_hcl_blk[bidx] && blen >= 8 { 3 } else { 6 };
        if *hdr_counts.get(&hh).unwrap_or(&0) < min_hdr {
            full_hashes.push(0);
            continue;
        }
        let mut fh = hh;
        fh ^= (blen as u64).wrapping_mul(0x517c_c1b7);
        for li in (b.start + 1)..b.end {
            let lt = stripped[li].trim();
            if lt.is_empty() {
                continue;
            }
            fh ^= 0xff;
            fh = fh.wrapping_mul(0x100000001b3);
            digit_collapse_hash_into(&mut fh, lt);
        }
        full_hashes.push(fh);
        *full_counts.entry(fh).or_insert(0) += 1;
    }

    let is_boilerplate = |bidx: usize| -> bool {
        let b = &blocks[bidx];
        let blen = b.end.saturating_sub(b.start);
        let hcl_large = is_hcl_blk[bidx] && blen >= 8;
        let max_blen = if is_hcl_blk[bidx] { 48 } else { 16 };
        if blen == 0 || blen > max_blen || b.is_test || b.kind == "overload" {
            return false;
        }
        let min_hdr = if hcl_large { 3 } else { 6 };
        let min_full = if hcl_large { 3 } else { 5 };
        if *hdr_counts.get(&hdr_hashes[bidx]).unwrap_or(&0) < min_hdr
            || *full_counts.get(&full_hashes[bidx]).unwrap_or(&0) < min_full
        {
            return false;
        }
        if blk_max_mk.get(bidx).copied().unwrap_or(0.0) >= mk_boost_thresh {
            return false;
        }
        let bh = fnv1a64_lower(b.name.as_bytes());
        if block_focus.has_exact_def_name(bh) {
            return false;
        }

        for li in b.start..b.end {
            if safety_pins[li] || line_hits[li].has_rare_exact_t3 {
                return false;
            }
            if let Some(qs) = qscores_ref {
                if qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[li] >= 0.70 {
                    return false;
                }
            }
        }
        let _ = keep_blk;
        true
    };

    let mut any_folded = false;
    let mut i = 0usize;
    while i < blocks.len() {
        if is_boilerplate(i) {
            let s = i;
            let base_ind = line_indent(stripped[blocks[s].start]);
            i += 1;
            while i < blocks.len() && is_boilerplate(i) {
                if blocks[i].start > blocks[i - 1].end + 4 {
                    break;
                }
                if line_indent(stripped[blocks[i].start]) != base_ind {
                    break;
                }
                let crosses_code = (blocks[i - 1].end..blocks[i].start).any(|li| {
                    let lt = stripped[li].trim();
                    if lt.is_empty() {
                        return false;
                    }
                    if safety_pins[li]
                        || line_hits[li].has_rare_exact_t3
                        || line_hits[li].score >= 1.5
                    {
                        return true;
                    }
                    !lt.starts_with("//")
                        && !lt.starts_with("--")
                        && !lt.starts_with('#')
                        && !lt.starts_with("/*")
                        && !lt.starts_with('*')
                        && !lt.starts_with('@')
                });
                if crosses_code {
                    break;
                }
                i += 1;
            }
            let run_len = i - s;
            let avg_blen = blocks[s..i]
                .iter()
                .map(|b| b.end.saturating_sub(b.start))
                .sum::<usize>()
                / run_len.max(1);
            let is_hcl_large_run = is_hcl_blk[s] && avg_blen >= 8;
            let min_run = if is_hcl_large_run { 3 } else { 5 };
            let fold_s = if is_hcl_large_run && s + 1 < i {

                for k in blocks[s].start..blocks[s].end {
                    keep[k] = true;
                }
                blocks[s + 1].start
            } else {
                blocks[s].sig_end.min(blocks[s].start + 1)
            };
            let fold_e = blocks[i - 1].end;
            if run_len >= min_run && fold_e.saturating_sub(fold_s) >= 10 {
                for k in &mut keep[fold_s..fold_e] {
                    *k = false;
                }
                if let Some(ref mut prot) = prot_opt {
                    for p in &mut prot[fold_s..fold_e] {
                        *p = false;
                    }
                }
                any_folded = true;
            }
        } else {
            i += 1;
        }
    }
    any_folded
}

fn fold_decorator_wall(
    stripped: &[&str],
    blk_start: usize,
    min_wall_len: usize,
    keep: &mut [bool],
    line_hits: &[LineFocusHit],
) {
    let mut dec_s = blk_start;
    while dec_s > 0 {
        let prev_t = stripped[dec_s - 1].trim();
        if prev_t.starts_with('@') || prev_t.starts_with("#[") {
            dec_s -= 1;
        } else if prev_t.ends_with(')') || prev_t.ends_with(']') {
            let mut depth = 0i32;
            let mut j = dec_s;
            let mut matched = false;
            while j > 0 && dec_s - j < 40 {
                j -= 1;
                let lt = stripped[j].trim();
                depth += count_char(lt, ')') + count_char(lt, ']')
                    - count_char(lt, '(')
                    - count_char(lt, '[');
                if depth <= 0 {
                    if lt.starts_with('@') || lt.starts_with("#[") {
                        matched = true;
                    }
                    break;
                }
            }
            if matched {
                dec_s = j;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    if blk_start.saturating_sub(dec_s) >= min_wall_len {
        for k in (dec_s + 1)..blk_start {
            if !line_hits[k].has_rare_exact_t3 {
                keep[k] = false;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_body_pin_focus_fold(
    lines: &[&str],
    stripped: &[&str],
    body_start: usize,
    body_end: usize,
    keep: &mut [bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_line_hits: &[LineFocusHit],
    qscores: Option<&QueryScores>,
    dual: Option<&DualPred>,
    mk_pin_thresh: f32,
    mk_boost_thresh: f32,
    primary_aware_window: bool,
) {
    let len = body_end.saturating_sub(body_start);
    let min_len = if primary_aware_window { 38 } else { 48 };
    if len < min_len {
        return;
    }
    let mut pinned = vec![false; len];
    for r in 0..3.min(len) {
        pinned[r] = true;
    }
    for r in len.saturating_sub(2)..len {
        pinned[r] = true;
    }

    let focus_radius = if primary_aware_window { 4 } else { 5 };
    for r in 0..len {
        let i = body_start + r;
        if safety_pins[i] {
            let lo = r.saturating_sub(4);
            let hi = (r + 5).min(len);
            for p in &mut pinned[lo..hi] {
                *p = true;
            }
        }
        let hl = line_hits[i];
        let hb = block_line_hits[i];
        let q_hit = qscores.map_or(false, |qs| {
            qs.has_rich_query
                && qs.query_found_count > 0
                && (qs.sole_witness[i] >= 0.85
                    || qs.bm25_norm[i] >= 0.55
                    || qs.sub_bm25_norm[i] >= 0.68
                    || qs.hop2_norm[i] >= 0.65)
        });
        let mk_hit = dual.map_or(false, |d| {
            d.mk[i] >= mk_pin_thresh && !is_prompt_injection_line(stripped[i].trim())
        });
        if hl.has_rare_exact_t3
            || hb.has_rare_exact_t3
            || hb.has_rare_t2_or_t3
            || hl.score >= 2.0
            || hb.score >= 1.8
            || q_hit
            || mk_hit
        {
            let radius = if mk_hit && !q_hit && hl.score < 2.0 && hb.score < 1.8 {
                2
            } else {
                focus_radius
            };
            let lo = r.saturating_sub(radius);
            let hi = (r + radius + 1).min(len);
            for p in &mut pinned[lo..hi] {
                *p = true;
            }

            let mut target_ind = line_indent(stripped[i]);
            let mut b = r;
            while b > 0 && target_ind > 0 {
                b -= 1;
                let bt = stripped[body_start + b].trim();
                if bt.is_empty() {
                    continue;
                }
                let bi = line_indent(stripped[body_start + b]);
                if bi < target_ind {
                    if is_control_flow_header(bt) {
                        pinned[b] = true;
                    }
                    target_ind = bi;
                }
            }
        }
    }

    let mut proposed = vec![false; len];
    if let Some(d) = dual {
        let mut sal_sub = Vec::with_capacity(len);
        let mut mk_sub = Vec::with_capacity(len);
        for r in 0..len {
            let i = body_start + r;
            let qp = qscores.map_or(0.0, |qs| {
                if qs.has_rich_query && qs.query_found_count > 0 {
                    (qs.bm25_norm[i] * 0.75
                        + qs.sub_bm25_norm[i] * 0.55
                        + (qs.sole_witness[i] * 0.6).min(0.95)
                        + qs.hop2_norm[i] * 0.5)
                        .min(1.0)
                } else {
                    0.0
                }
            });
            let excess_sal = ((d.sal[i] - 0.22).max(0.0) / 0.78).min(1.0);
            sal_sub.push(excess_sal.max(qp));
            mk_sub.push(d.mk[i]);
        }
        let mut pol = ViterbiPolicy::default();
        pol.keep_head = 3;
        pol.keep_tail = 2;
        pol.top_k = 1;
        pol.lambda = if primary_aware_window { 0.055 } else { 0.046 };
        let vit_keep = select_lines_dual(
            &lines[body_start..body_end],
            &stripped[body_start..body_end],
            &sal_sub,
            &mk_sub,
            &pinned,
            PayloadShape::Code,
            pol,
            mk_pin_thresh,
            mk_boost_thresh,
        );
        for r in 0..len {
            if !vit_keep[r] && !pinned[r] {
                proposed[r] = true;
            }
        }
    } else {
        let min_gap = if primary_aware_window { 8 } else { 10 };
        let mut idx = 0;
        while idx < len {
            if !pinned[idx] {
                let s = idx;
                while idx < len && !pinned[idx] {
                    idx += 1;
                }
                if idx - s >= min_gap {
                    for k in s..idx {
                        proposed[k] = true;
                    }
                }
            } else {
                idx += 1;
            }
        }
    }

    let min_saved = if primary_aware_window { 10 } else { 12 };
    let saved = proposed.iter().filter(|&&f| f).count();
    if saved >= min_saved {
        for r in 0..len {
            if proposed[r] {
                keep[body_start + r] = false;
            }
        }
    }
}

fn fold_unfocused_tiny_py_classes(
    stripped: &[&str],
    blocks: &[CodeBlock],
    keep_blk: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_focus: &DocFocus,
    keep: &mut [bool],
) {
    let n = stripped.len();
    let mut i = 0;
    while i < n {
        let line = stripped[i];
        let t = line.trim();
        if line_indent(line) == 0 && t.starts_with("class ") {
            let cls_s = i;
            let cls_name = extract_decl_name(t, &["class "]);
            let cls_h = fnv1a64_lower(cls_name.as_bytes());
            let mut cls_e = i + 1;
            while cls_e < n {
                let s = stripped[cls_e];
                let st = s.trim();
                if !st.is_empty() && line_indent(s) == 0 {
                    break;
                }
                cls_e += 1;
            }
            while cls_e > cls_s + 1 && stripped[cls_e - 1].trim().is_empty() {
                cls_e -= 1;
            }
            if cls_e >= cls_s + 8
                && !block_focus.has_exact_def_name(cls_h)
                && line_hits[cls_s].score < 1.2
            {
                let mut inner_cnt = 0usize;
                let mut can_fold = true;
                for (bidx, blk) in blocks.iter().enumerate() {
                    if blk.start > cls_s && blk.end <= cls_e {
                        inner_cnt += 1;
                        let body_len = blk.end.saturating_sub(blk.sig_end);
                        let blk_h = fnv1a64_lower(blk.name.as_bytes());
                        if keep_blk[bidx] || body_len > 5 || block_focus.has_exact_def_name(blk_h) {
                            can_fold = false;
                            break;
                        }
                    }
                }
                if can_fold && inner_cnt >= 1 {
                    let has_focus_or_pin = (cls_s..cls_e).any(|k| {
                        safety_pins[k]
                            || line_hits[k].has_rare_exact_t3
                            || line_hits[k].has_rare_t2_or_t3
                            || line_hits[k].score >= 1.2
                    });
                    if !has_focus_or_pin {
                        for k in &mut keep[(cls_s + 1)..cls_e] {
                            *k = false;
                        }
                    }
                }
            }
            i = cls_e;
            continue;
        }
        i += 1;
    }
}

fn batch_python_trivial_class_methods(
    stripped: &[&str],
    blocks: &[CodeBlock],
    keep_blk: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_focus: &DocFocus,
    keep: &mut [bool],
) {
    let is_trivial = |bidx: usize| -> (bool, usize) {
        let blk = &blocks[bidx];
        if keep_blk[bidx] || blk.is_test || blk.kind != "def" {
            return (false, blk.start);
        }
        if line_indent(stripped[blk.start]) < 4 {
            return (false, blk.start);
        }
        let blk_h = fnv1a64_lower(blk.name.as_bytes());
        if block_focus.has_exact_def_name(blk_h) {
            return (false, blk.start);
        }
        let has_hit = (blk.start..blk.end).any(|k| {
            safety_pins[k]
                || line_hits[k].has_rare_exact_t3
                || line_hits[k].has_rare_t2_or_t3
                || line_hits[k].score >= 1.2
        });
        if has_hit {
            return (false, blk.start);
        }
        let mut dec_s = blk.start;
        let mut is_prop_dec = false;
        while dec_s > 0 {
            let pt = stripped[dec_s - 1].trim();
            if pt.starts_with('@') {
                if pt == "@property"
                    || pt.ends_with(".setter")
                    || pt.ends_with(".deleter")
                    || pt == "@cached_property"
                {
                    is_prop_dec = true;
                }
                dec_s -= 1;
            } else {
                break;
            }
        }
        let body_len = blk.end.saturating_sub(blk.sig_end);
        let is_dunder = blk.name.starts_with("__")
            && blk.name.ends_with("__")
            && blk.name != "__init__"
            && body_len <= 5;
        let is_tiny_accessor = body_len <= 3
            && (blk.name.starts_with("get_")
                || blk.name.starts_with("set_")
                || blk.name.starts_with("is_")
                || blk.name.starts_with("has_"));
        if is_prop_dec || is_dunder || is_tiny_accessor {
            (true, dec_s)
        } else {
            (false, blk.start)
        }
    };

    let mut i = 0;
    while i < blocks.len() {
        let (ok, first_dec) = is_trivial(i);
        if ok {
            let s = i;
            let mut j = i + 1;
            while j < blocks.len() {
                let (ok_j, dec_j) = is_trivial(j);
                if !ok_j || dec_j < blocks[j - 1].end || dec_j > blocks[j - 1].end + 8 {
                    break;
                }

                let bad_gap = (blocks[j - 1].end..dec_j).any(|li| {
                    let lt = stripped[li].trim();
                    if lt.is_empty() {
                        return false;
                    }
                    if line_indent(stripped[li]) == 0 {
                        return true;
                    }
                    !lt.starts_with('#')
                        || safety_pins[li]
                        || line_hits[li].has_rare_exact_t3
                        || line_hits[li].score >= 1.2
                });
                if bad_gap {
                    break;
                }
                j += 1;
            }
            if j - s >= 3 {
                let fold_e = blocks[j - 1].end;
                for k in &mut keep[first_dec..fold_e] {
                    *k = false;
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

fn batch_tiny_unfocused_structs(
    blocks: &[CodeBlock],
    keep_blk: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_focus: &DocFocus,
    keep: &mut [bool],
) {
    let is_tiny_dto = |bidx: usize| -> bool {
        let blk = &blocks[bidx];
        let blk_h = fnv1a64_lower(blk.name.as_bytes());
        !keep_blk[bidx]
            && !blk.is_test
            && !block_focus.has_exact_def_name(blk_h)
            && matches!(blk.kind, "struct" | "type")
            && blk.end.saturating_sub(blk.start) <= 7
            && !(blk.start..blk.end).any(|k| {
                safety_pins[k]
                    || line_hits[k].has_rare_exact_t3
                    || line_hits[k].has_rare_t2_or_t3
                    || line_hits[k].score >= 1.2
            })
    };
    let mut i = 0;
    while i < blocks.len() {
        if is_tiny_dto(i) {
            let s = i;
            let mut j = i + 1;
            while j < blocks.len() && is_tiny_dto(j) && blocks[j].start <= blocks[j - 1].end + 3 {
                j += 1;
            }
            if j - s >= 3 {
                let fold_s = blocks[s].start + 1;
                let fold_e = blocks[j - 1].end;
                if fold_s < fold_e {
                    for k in &mut keep[fold_s..fold_e] {
                        *k = false;
                    }
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

fn batch_brace_trivial_accessors(
    blocks: &[CodeBlock],
    keep_blk: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    block_focus: &DocFocus,
    keep: &mut [bool],
) {
    let is_trivial_acc = |bidx: usize| -> bool {
        let blk = &blocks[bidx];
        let body_len = blk.end.saturating_sub(blk.sig_end);
        if keep_blk[bidx] || blk.is_test || !matches!(blk.kind, "fn" | "func") || body_len > 3 {
            return false;
        }
        let low = blk.name.to_ascii_lowercase();
        let is_accessor_name = low.starts_with("get_")
            || low.starts_with("set_")
            || low.starts_with("is_")
            || low.starts_with("has_")
            || (blk.name.starts_with("get") && blk.name.len() > 3 && blk.name.as_bytes()[3].is_ascii_uppercase())
            || (blk.name.starts_with("set") && blk.name.len() > 3 && blk.name.as_bytes()[3].is_ascii_uppercase())
            || (blk.name.starts_with("is") && blk.name.len() > 2 && blk.name.as_bytes()[2].is_ascii_uppercase())
            || (blk.name.starts_with("has") && blk.name.len() > 3 && blk.name.as_bytes()[3].is_ascii_uppercase());
        if !is_accessor_name {
            return false;
        }
        let blk_h = fnv1a64_lower(blk.name.as_bytes());
        if block_focus.has_exact_def_name(blk_h) {
            return false;
        }
        !(blk.start..blk.end).any(|k| {
            safety_pins[k]
                || line_hits[k].has_rare_exact_t3
                || line_hits[k].has_rare_t2_or_t3
                || line_hits[k].score >= 1.2
        })
    };
    let mut i = 0;
    while i < blocks.len() {
        if is_trivial_acc(i) {
            let s = i;
            let mut j = i + 1;
            while j < blocks.len() && is_trivial_acc(j) && blocks[j].start <= blocks[j - 1].end + 3 {
                j += 1;
            }
            if j - s >= 3 {
                let fold_s = blocks[s].start + 1;
                let fold_e = blocks[j - 1].end;
                if fold_s < fold_e {
                    for k in &mut keep[fold_s..fold_e] {
                        *k = false;
                    }
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_module_constant_walls(
    stripped: &[&str],
    keep: &mut [bool],
    protected: &[bool],
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    qscores: Option<&QueryScores>,
    blocks: &[CodeBlock],
    is_barrel: bool,
) {
    let n = stripped.len();
    let mut in_block = vec![false; n];
    for blk in blocks {
        for flag in &mut in_block[blk.start..blk.end] {
            *flag = true;
        }
    }

    let is_upper_const_assign = |t: &str| -> bool {
        let b = t.as_bytes();
        if b.len() < 4 || !b[0].is_ascii_uppercase() {
            return false;
        }
        let mut k = 0;
        while k < b.len() && (b[k].is_ascii_uppercase() || b[k].is_ascii_digit() || b[k] == b'_') {
            k += 1;
        }
        if k < 3 {
            return false;
        }
        let rest = t[k..].trim_start();
        rest.starts_with('=') || rest.starts_with(':')
    };

    let is_lang_const_var_decl = |t: &str| -> bool {
        if is_barrel && (t.starts_with("export ") || t.starts_with("__all__")) {
            return false;
        }
        if t.contains("=> {") || t.contains("function(") || t.contains("function ") {
            return false;
        }
        t.starts_with("const ")
            || t.starts_with("const(")
            || t.starts_with("var ")
            || t.starts_with("var(")
            || t.starts_with("static ")
            || t.starts_with("pub const ")
            || t.starts_with("pub static ")
            || t.starts_with("pub(crate) const ")
            || t.starts_with("pub(crate) static ")
            || t.starts_with("export const ")
            || t.starts_with("private static final ")
            || t.starts_with("public static final ")
            || t.starts_with("protected static final ")
            || t.starts_with("static final ")
            || t.starts_with("final static ")
            || t.starts_with("static const ")
            || t.starts_with("constexpr ")
            || t.starts_with("static constexpr ")
            || t.starts_with("public const ")
            || t.starts_with("private const ")
            || t.starts_with("#define ")
    };

    let is_line_focused = |idx: usize| -> bool {
        safety_pins[idx]
            || line_hits[idx].has_rare_exact_t3
            || line_hits[idx].score >= 3.0
            || qscores.map_or(false, |qs| {
                qs.has_rich_query
                    && qs.query_found_count > 0
                    && (qs.sole_witness[idx] >= 0.55 || qs.bm25_norm[idx] >= 0.60)
            })
    };

    let mut i = 0;
    while i < n {
        let t0 = stripped[i].trim();
        let start_upper = is_upper_const_assign(t0);
        let start_lang = !start_upper && is_lang_const_var_decl(t0);
        if keep[i]
            && !protected[i]
            && !in_block[i]
            && !is_line_focused(i)
            && line_indent(stripped[i]) == 0
            && (start_upper || start_lang)
        {

            let mut start = i;
            let mut back = 0usize;
            while start > 4 && back < 5 {
                let prev = start - 1;
                let pt = stripped[prev].trim();
                if keep[prev]
                    && !protected[prev]
                    && !in_block[prev]
                    && !is_line_focused(prev)
                    && line_indent(stripped[prev]) == 0
                    && (pt.starts_with("//") || pt.starts_with('#'))
                {
                    start = prev;
                    back += 1;
                } else {
                    break;
                }
            }

            let mut upper_cnt = 0usize;
            let mut lang_cnt = 0usize;
            let mut in_grouped_paren = false;

            while i < n && !protected[i] && !in_block[i] {
                if is_line_focused(i) {
                    break;
                }
                let s = stripped[i];
                let t = s.trim();
                let ind = line_indent(s);
                if t.is_empty() || t.starts_with('#') && !t.starts_with("#define ") || t.starts_with("//") {
                    i += 1;
                } else if ind == 0 && is_upper_const_assign(t) {
                    upper_cnt += 1;
                    i += 1;
                } else if ind == 0 && is_lang_const_var_decl(t) {
                    if (t.starts_with("const (") || t.starts_with("const(") || t.starts_with("var (") || t.starts_with("var("))
                        && !t.contains(')')
                    {
                        in_grouped_paren = true;
                    } else {
                        lang_cnt += 1;
                    }
                    i += 1;
                } else if ind > 0
                    && !t.starts_with("def ")
                    && !t.starts_with("class ")
                    && !t.starts_with("fn ")
                    && !t.starts_with("func ")
                {
                    if in_grouped_paren && !t.starts_with("//") && !t.starts_with("/*") && !t.starts_with('*') {

                        if t.contains('=') || t.contains(' ') {
                            lang_cnt += 1;
                        }
                    }
                    i += 1;
                } else if ind == 0 && (t == ")" || t == "]" || t == "}" || t == "]," || t == ");" || t == "};") {
                    if t == ")" {
                        in_grouped_paren = false;
                    }
                    i += 1;
                } else {
                    break;
                }
            }

            let mut end = i;
            while end > start && stripped[end - 1].trim().is_empty() {
                end -= 1;
            }

            while end > start + 2 {
                let lt = stripped[end - 1].trim();
                if lt.starts_with("//") || (lt.starts_with('#') && !lt.starts_with("#define ")) {
                    end -= 1;
                } else {
                    break;
                }
            }
            let total_decls = upper_cnt + lang_cnt;
            let qual_upper = upper_cnt >= 3 && end >= start + 12;
            let qual_lang = total_decls >= 4 && end >= start + 14;
            if qual_upper || qual_lang {
                for k in &mut keep[(start + 2)..(end - 1)] {
                    *k = false;
                }
            }
            if i == start {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
}

fn collapse_inter_fold_blanks(
    stripped: &[&str],
    keep: &mut [bool],
    protected: &[bool],
    strict_inter_fold: bool,
) {
    let n = stripped.len();
    for i in 0..n {
        if keep[i] && !protected[i] && stripped[i].trim().is_empty() {
            let prev_folded = i > 0 && !keep[i - 1];
            let next_folded = i + 1 < n && !keep[i + 1];
            if strict_inter_fold {
                if prev_folded && next_folded {
                    keep[i] = false;
                }
            } else {
                let prev_blank = i > 0 && stripped[i - 1].trim().is_empty();
                if prev_folded || (prev_blank && (next_folded || (i > 0 && keep[i - 1]))) {
                    keep[i] = false;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_hierarchical_body_fold(
    lines: &[&str],
    stripped: &[&str],
    body_start: usize,
    body_end: usize,
    keep: &mut [bool],
    safety_pins: &[bool],
    doc_focus: &DocFocus,
    line_hits: &[LineFocusHit],
    query: Option<&CompiledQuery>,
    qscores: Option<&QueryScores>,
    path: Option<&str>,
    model: &SalienceModel,
    dual_pred: &mut Option<DualPred>,
    is_slice: bool,
    is_primary: bool,
) {
    let len = body_end.saturating_sub(body_start);
    if len < 30 {
        return;
    }
    let doc_n = stripped.len();
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let (mk_pin_thresh, mk_boost_thresh, _) = mk_thresholds_code(model);

    let mut pinned = vec![false; len];
    let head_keep = if is_slice { 5 } else { 3 };
    let tail_keep = if is_slice { 5 } else { 3 };
    for r in 0..head_keep.min(len) {
        pinned[r] = true;
    }
    for r in len.saturating_sub(tail_keep)..len {
        pinned[r] = true;
    }

    if model.loaded && dual_pred.is_none() && (is_slice || len >= 60) {
        let _ = get_or_predict_dual(dual_pred, lines, "file_read", doc_focus, path, query, model);
    }

    let mut focus_hit_count = 0usize;
    for r in 0..len {
        let i = body_start + r;
        if safety_pins[i] {
            let lo = r.saturating_sub(2);
            let hi = (r + 3).min(len);
            for p in &mut pinned[lo..hi] {
                *p = true;
            }
        }
        let h = line_hits[i];
        let q_pin = qscores.map_or(false, |qs| {
            qs.has_rich_query
                && qs.query_found_count > 0
                && (qs.sole_witness[i] >= 0.9 || qs.hop2_norm[i] >= 0.75 || qs.bm25_norm[i] >= 0.65)
        });
        let mk_branch_thresh = if model.is_v6() { mk_pin_thresh } else { 0.88 };
        let mk_pin = dual_pred.as_ref().map_or(false, |d| {
            d.mk[i] >= mk_branch_thresh && !is_prompt_injection_line(stripped[i].trim())
        });
        if h.has_rare_exact_t3 || h.has_rare_t2_or_t3 || h.score >= 2.2 || q_pin || mk_pin {
            if !mk_pin || q_pin || h.score >= 2.2 || h.has_rare_t2_or_t3 || h.has_rare_exact_t3 {
                focus_hit_count += 1;
            }
            let radius = if mk_pin && !q_pin && h.score < 2.2 && !h.has_rare_t2_or_t3 && !h.has_rare_exact_t3 {
                1
            } else {
                4
            };
            let lo = r.saturating_sub(radius);
            let hi = (r + radius + 1).min(len);
            for p in &mut pinned[lo..hi] {
                *p = true;
            }

            let mut target_ind = line_indent(stripped[i]);
            let mut b = r;
            while b > 0 && target_ind > 0 {
                b -= 1;
                let bt = stripped[body_start + b].trim();
                if bt.is_empty() {
                    continue;
                }
                let bi = line_indent(stripped[body_start + b]);
                if bi < target_ind {
                    if is_control_flow_header(bt) {
                        pinned[b] = true;
                    }
                    target_ind = bi;
                }
            }
        }
    }

    let mut proposed_fold = vec![false; len];

    let min_branch_len = if (focus_hit_count == 0 && !is_slice && len <= 180)
        || (doc_n <= 320 && !is_slice && is_primary)
    {
        14
    } else if doc_n <= 320 && !is_slice {
        10
    } else {
        5
    };
    let mut r = 0;
    while r < len {
        let t = stripped[body_start + r].trim();
        if is_branch_header(t) {
            let b_ind = line_indent(stripped[body_start + r]);
            let mut end_r = r + 1;
            while end_r < len {
                let et = stripped[body_start + end_r].trim();
                if et.is_empty() {
                    end_r += 1;
                    continue;
                }
                let ei = line_indent(stripped[body_start + end_r]);
                if ei <= b_ind {
                    if et == "}" || et == "}," || et == "};" {
                        end_r += 1;
                    }
                    break;
                }
                end_r += 1;
            }
            while end_r > r + 1 && stripped[body_start + end_r - 1].trim().is_empty() {
                end_r -= 1;
            }
            if end_r >= r + min_branch_len && !(r..end_r).any(|k| pinned[k]) {
                for k in (r + 1)..end_r {
                    proposed_fold[k] = true;
                }
                r = end_r;
                continue;
            }
        }
        r += 1;
    }

    let allow_straight_fold = focus_hit_count > 0 || is_slice || len > 180;
    let min_run = if is_primary { 14 } else { 10 };
    if allow_straight_fold {
        let dual_ref = dual_pred.as_ref();
        if is_slice && has_rich_q && len >= 40 {
            let mut comb_sal = vec![0.02f32; len];
            let mut comb_mk = vec![0.0f32; len];
            for k in 0..len {
                let abs_i = body_start + k;
                let mp = dual_ref.map_or(0.05, |d| ((d.sal[abs_i] - 0.25).max(0.0) / 0.75).min(1.0));
                let mm = dual_ref.map_or(0.0, |d| d.mk[abs_i]);
                let qp = qscores.map_or(0.0, |qs| {
                    (qs.bm25_norm[abs_i] * 0.75
                        + qs.sub_bm25_norm[abs_i] * 0.55
                        + (qs.sole_witness[abs_i] * 0.6).min(0.95)
                        + qs.hop2_norm[abs_i] * 0.5)
                        .min(1.0)
                });
                comb_sal[k] = mp.max(qp);
                comb_mk[k] = mm;
            }
            let vit_keep = select_lines_dual(
                &lines[body_start..body_end],
                &stripped[body_start..body_end],
                &comb_sal,
                &comb_mk,
                &pinned,
                PayloadShape::Code,
                ViterbiPolicy::default(),
                mk_pin_thresh,
                mk_boost_thresh,
            );
            for k in 0..len {
                if !vit_keep[k] && !pinned[k] {
                    proposed_fold[k] = true;
                }
            }
        } else {
            let mut idx = 0;
            while idx < len {
                if !pinned[idx] && !proposed_fold[idx] {
                    let s = idx;
                    while idx < len && !pinned[idx] && !proposed_fold[idx] {
                        idx += 1;
                    }
                    if idx - s >= min_run {
                        let mut sub_sal = vec![0.02f32; idx - s];
                        let mut sub_mk = vec![0.0f32; idx - s];
                        let mut sub_pins = vec![false; idx - s];
                        for (rel, k) in (s..idx).enumerate() {
                            let abs_i = body_start + k;
                            let t = stripped[abs_i].trim();
                            if is_control_flow_header(t) && k == s {
                                sub_pins[rel] = true;
                            }
                            let mp = dual_ref.map_or(0.02, |d| d.sal[abs_i]);
                            let mm = dual_ref.map_or(0.0, |d| d.mk[abs_i]);
                            let qp = qscores.map_or(0.0, |qs| {
                                (qs.bm25_norm[abs_i] * 0.8 + qs.sub_bm25_norm[abs_i] * 0.6 + qs.hop2_norm[abs_i] * 0.5)
                                    .min(1.0)
                            });
                            let p_hi = mp.max(qp);
                            let thresh = if doc_n <= 320 { 0.56 } else { 0.64 };
                            if p_hi >= thresh && !is_prompt_injection_line(t) {
                                let lo = rel.saturating_sub(1);
                                let hi = (rel + 2).min(sub_pins.len());
                                for sp in &mut sub_pins[lo..hi] {
                                    *sp = true;
                                }
                            }

                            sub_sal[rel] = ((p_hi - 0.25).max(0.0) / 0.75).min(1.0);
                            sub_mk[rel] = mm;
                        }
                        let mut pol = ViterbiPolicy::default();
                        pol.keep_head = 0;
                        pol.keep_tail = 0;
                        pol.top_k = 0;
                        pol.lambda = if doc_n <= 320 { 0.055 } else { 0.068 };
                        let vit_keep = select_lines_dual(
                            &lines[body_start + s..body_start + idx],
                            &stripped[body_start + s..body_start + idx],
                            &sub_sal,
                            &sub_mk,
                            &sub_pins,
                            PayloadShape::Code,
                            pol,
                            mk_pin_thresh,
                            mk_boost_thresh,
                        );
                        for (rel, k) in (s..idx).enumerate() {
                            if !vit_keep[rel] && !sub_pins[rel] {
                                proposed_fold[k] = true;
                            }
                        }
                    }
                } else {
                    idx += 1;
                }
            }
        }
    }

    let saved = proposed_fold.iter().filter(|&&f| f).count();
    let min_save = if is_primary {
        12
    } else if is_slice {
        10
    } else {
        8
    };
    if saved >= min_save {
        for r in 0..len {
            if proposed_fold[r] {
                keep[body_start + r] = false;
            }
        }
    }
}

#[inline]
fn line_indent(line: &str) -> usize {
    let mut c = 0;
    for b in line.bytes() {
        match b {
            b' ' => c += 1,
            b'\t' => c += 4,
            _ => break,
        }
    }
    c
}

fn is_control_flow_header(t: &str) -> bool {
    t.starts_with("if ")
        || t.starts_with("elif ")
        || t.starts_with("else")
        || t.starts_with("for ")
        || t.starts_with("while ")
        || t.starts_with("switch ")
        || t.starts_with("case ")
        || t.starts_with("default:")
        || t.starts_with("match ")
        || t.starts_with("try")
        || t.starts_with("except")
        || t.starts_with("catch")
        || t.ends_with("=> {")
}

fn is_branch_header(t: &str) -> bool {
    t.starts_with("case ")
        || t.starts_with("elif ")
        || t.starts_with("if ")
        || t.starts_with("else if ")
        || t.ends_with("=> {")
}

fn fold_leading_header_comments(stripped: &[&str], body_start: usize, keep: &mut [bool]) {
    let mut i = body_start;
    while i < stripped.len().min(body_start + 3)
        && (stripped[i].starts_with("#!") || stripped[i].contains("coding:"))
    {
        i += 1;
    }
    let start = i;
    while i < stripped.len() {
        let t = stripped[i].trim();
        if t.is_empty()
            || t.starts_with('#')
            || t.starts_with("//")
            || t.starts_with("/*")
            || t.starts_with('*')
            || t.starts_with("*/")
        {
            i += 1;
        } else {
            break;
        }
    }
    if i >= start + 6 {
        for k in &mut keep[start + 1..i] {
            *k = false;
        }
    }
}

fn is_type_checking_header(t: &str) -> bool {
    (t.starts_with("if TYPE_CHECKING:")
        || t.starts_with("if t.TYPE_CHECKING:")
        || t.starts_with("if typing.TYPE_CHECKING:")
        || t.starts_with("if _t.TYPE_CHECKING:"))
        && t.ends_with(':')
}

fn is_optional_import_try(stripped: &[&str], idx: usize) -> bool {
    if stripped[idx].trim() != "try:" || line_indent(stripped[idx]) != 0 {
        return false;
    }
    let mut j = idx + 1;
    while j < stripped.len() && j < idx + 6 {
        let t = stripped[j].trim();
        if t.is_empty() || t.starts_with('#') {
            j += 1;
            continue;
        }
        return line_indent(stripped[j]) > 0 && is_import_start(t);
    }
    false
}

fn fold_import_runs(
    stripped: &[&str],
    keep: &mut [bool],
    doc_focus: &DocFocus,
    line_hits: &[LineFocusHit],
) {
    let n = stripped.len();
    if n <= 60 {
        return;
    }
    let mut i = 0;
    while i < n {
        let t0 = stripped[i].trim();
        let starts_imp =
            is_import_start(t0) || is_type_checking_header(t0) || is_optional_import_try(stripped, i);
        if starts_imp {
            let start = i;
            let mut paren = 0i32;
            let mut brace = 0i32;
            let mut import_lines = 0usize;
            let mut stmts: Vec<(usize, usize)> = Vec::new();

            while i < n {
                let s = stripped[i];
                let t = s.trim();
                let in_multi = paren > 0 || brace > 0;
                if in_multi {
                    import_lines += 1;
                    paren += count_char(t, '(') - count_char(t, ')');
                    brace += count_char(t, '{') - count_char(t, '}');
                    i += 1;
                    if let Some(last) = stmts.last_mut() {
                        last.1 = i;
                    }
                } else if is_type_checking_header(t) {
                    let blk_s = i;
                    let base_ind = line_indent(s);
                    i += 1;
                    import_lines += 1;
                    while i < n {
                        let st = stripped[i].trim();
                        if !st.is_empty() && line_indent(stripped[i]) <= base_ind {
                            break;
                        }
                        if !st.is_empty() {
                            import_lines += 1;
                        }
                        i += 1;
                    }
                    stmts.push((blk_s, i));
                } else if is_optional_import_try(stripped, i) {
                    let blk_s = i;
                    i += 1;
                    import_lines += 1;
                    while i < n {
                        let st = stripped[i].trim();
                        let ind = line_indent(stripped[i]);
                        if !st.is_empty()
                            && ind == 0
                            && !st.starts_with("except")
                            && !st.starts_with("else:")
                            && !st.starts_with("finally:")
                        {
                            break;
                        }
                        if !st.is_empty() {
                            import_lines += 1;
                        }
                        i += 1;
                    }
                    stmts.push((blk_s, i));
                } else if is_import_start(t) {
                    let st_s = i;
                    import_lines += 1;
                    paren += count_char(t, '(') - count_char(t, ')');
                    brace += count_char(t, '{') - count_char(t, '}');
                    i += 1;
                    stmts.push((st_s, i));
                } else if t.is_empty() || t.starts_with('#') || t.starts_with("//") {
                    i += 1;
                } else {
                    break;
                }
            }

            if i == start {
                i += 1;
            }
            let mut end = i;
            while end > start && stripped[end - 1].trim().is_empty() {
                end -= 1;
            }

            if (end - start) * 2 >= n {
                continue;
            }

            let min_imp_fold = if n <= 260 { 26 } else { 5 };
            if import_lines >= min_imp_fold && end >= start + min_imp_fold {

                for k in &mut keep[(start + 1)..(end - 1)] {
                    *k = false;
                }
                for (st_s, st_e) in stmts {
                    let se = st_e.min(end);
                    if st_s >= se {
                        continue;
                    }
                    let pinned_stmt = (st_s..se).any(|k| {
                        line_hits[k].has_rare_exact_t3
                            || doc_focus.has_path_stem_match(stripped[k])
                    });
                    if pinned_stmt {
                        for k in st_s..se {
                            keep[k] = true;
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

fn is_import_start(t: &str) -> bool {
    t.starts_with("import ")
        || t.starts_with("import(")
        || t.starts_with("from ")
        || t.starts_with("use ")
        || t.starts_with("pub use ")
        || t.starts_with("#include ")
        || ((t.starts_with("const ") || t.starts_with("let ") || t.starts_with("var "))
            && t.contains("require("))
}

fn py_triple_quote_prefix(t: &str) -> Option<(usize, &'static str)> {
    let b = t.as_bytes();
    let mut pref = 0usize;
    while pref < 2 && pref < b.len() && matches!(b[pref], b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U') {
        pref += 1;
    }
    let rest = &t[pref..];
    if rest.starts_with("\"\"\"") {
        Some((pref, "\"\"\""))
    } else if rest.starts_with("'''") {
        Some((pref, "'''"))
    } else {
        None
    }
}

fn fold_long_doc_blocks(
    stripped: &[&str],
    banner_end: usize,
    base_lno: usize,
    is_dts: bool,
    keep: &mut [bool],
    line_hits: &[LineFocusHit],
) -> Vec<u8> {
    let n = stripped.len();
    let mut is_long_prose = vec![0u8; n];
    let mut i = 0;

    if base_lno > 1 && banner_end + 5 < n {
        let scan_end = (banner_end + 120).min(n);
        let mut saw_code_decl = false;
        let mut close_idx: Option<usize> = None;
        for k in banner_end..scan_end {
            let kt = stripped[k].trim();
            if kt == "\"\"\"" || kt == "'''" {
                if k >= banner_end + 4 {
                    close_idx = Some(k);
                }
                break;
            }
            if kt.starts_with("\"\"\"")
                || kt.starts_with("'''")
                || kt.starts_with("def ")
                || kt.starts_with("async def ")
                || kt.starts_with("class ")
                || kt.starts_with("import ")
                || kt.starts_with("from ")
            {
                saw_code_decl = true;
                break;
            }
        }
        if !saw_code_decl {
            if let Some(ck) = close_idx {
                for k in (banner_end + 1)..ck {
                    if !line_hits[k].has_rare_exact_t3 {
                        keep[k] = false;
                        is_long_prose[k] = 2;
                    }
                }
                i = ck + 1;
            }
        }
    }
    while i < n {
        let t = stripped[i].trim();

        if let Some((pref_len, delim)) = py_triple_quote_prefix(t) {
            if t.len() > pref_len + 3 && t[pref_len + 3..].contains(delim) {
                i += 1;
                continue;
            }
            let start = i;

            if base_lno > 1 && pref_len == 0 && t == delim && start <= banner_end + 3 {
                let prev_opens_block = (banner_end..start)
                    .rev()
                    .find(|&k| !stripped[k].trim().is_empty())
                    .map_or(false, |k| {
                        let pt = stripped[k].trim_end();
                        pt.ends_with(':') || pt.ends_with('=')
                    });
                if !prev_opens_block {
                    i = start + 1;
                    continue;
                }
            }
            let start_ind = line_indent(stripped[start]);
            let mut j = start + 1;
            let mut found_close = false;
            while j < n {
                if stripped[j].contains(delim) {
                    found_close = true;
                    j += 1;
                    break;
                }
                let jt = stripped[j].trim();

                if !jt.is_empty()
                    && line_indent(stripped[j]) <= start_ind
                    && (jt.starts_with("def ")
                        || jt.starts_with("async def ")
                        || jt.starts_with("class "))
                {
                    break;
                }
                j += 1;
            }
            if !found_close {
                i = start + 1;
                continue;
            }
            i = j;
            let span_len = i - start;
            if span_len >= 5 {
                let first_keep_end = if pref_len == 0 && stripped[start].trim() == delim && start + 1 < i {
                    start + 2
                } else {
                    start + 1
                };
                let doc_has_any_focus = (start..i).any(|k| {
                    line_hits[k].has_rare_exact_t3
                        || line_hits[k].has_rare_t2_or_t3
                        || line_hits[k].score >= 2.0
                });
                if span_len >= 6 {
                    let prose_tier = if n <= 200 {
                        if span_len >= 12 && !doc_has_any_focus { 2u8 } else { 0u8 }
                    } else if span_len >= 8 {
                        2u8
                    } else {
                        1u8
                    };
                    for k in first_keep_end..(i - 1) {
                        if !line_hits[k].has_rare_exact_t3 {
                            keep[k] = false;
                            if prose_tier > 0 {
                                is_long_prose[k] = prose_tier;
                            }
                        }
                    }
                } else if !(start..i).any(|k| line_hits[k].has_rare_exact_t3) {
                    for k in first_keep_end..(i - 1) {
                        keep[k] = false;
                    }
                }
            }
            continue;
        }

        if t.starts_with("/*") && !t.contains("*/") {
            let start = i;
            let mut j = start + 1;
            let mut found_close = false;
            while j < n {
                if stripped[j].contains("*/") {
                    found_close = true;
                    j += 1;
                    break;
                }
                j += 1;
            }
            if !found_close {
                i = start + 1;
                continue;
            }
            i = j;
            let span_len = i - start;

            if !is_dts && (span_len >= 7 || (n > 400 && span_len >= 6)) {
                let tier = if span_len >= 7 { 2u8 } else { 1u8 };
                for k in (start + 1)..(i - 1) {
                    if !line_hits[k].has_rare_exact_t3 {
                        keep[k] = false;
                        is_long_prose[k] = tier;
                    }
                }
            }
            continue;
        }

        let is_c_line = |s: &str| {
            s.starts_with("///")
                || s.starts_with("//!")
                || s.starts_with("//")
                || (s.starts_with('#')
                    && !s.starts_with("#[")
                    && !s.starts_with("#![")
                    && !s.starts_with("#include")
                    && !s.starts_with("#define"))
        };
        if is_c_line(t) {
            let start = i;
            while i < n && is_c_line(stripped[i].trim()) {
                i += 1;
            }
            let span_len = i - start;
            if span_len >= 6 {

                let mut c_pin = vec![false; span_len];
                c_pin[0] = true;
                let mut any_focus = false;
                for k in start..i {
                    let h = line_hits[k];
                    if h.has_rare_exact_t3 || h.has_rare_t2_or_t3 || h.score >= 3.0 {
                        any_focus = true;
                        let r = k - start;
                        let lo = r.saturating_sub(1);
                        let hi = (r + 2).min(span_len);
                        for p in &mut c_pin[lo..hi] {
                            *p = true;
                        }
                    }
                }
                if span_len >= 8 {
                    for r in 1..span_len {
                        if !c_pin[r] {
                            keep[start + r] = false;
                            is_long_prose[start + r] = 2;
                        }
                    }
                } else if !any_focus {
                    for r in 1..span_len {
                        keep[start + r] = false;
                        if n > 400 {
                            is_long_prose[start + r] = 1;
                        }
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    is_long_prose
}

enum MultiStrClose {
    Backtick,
    RustRaw(usize),
    TripleQuote(&'static str),
    Heredoc(String),
}

fn count_unescaped_backticks(s: &str) -> usize {
    let b = s.as_bytes();
    let mut cnt = 0usize;
    let mut k = 0usize;
    while k < b.len() {
        if b[k] == b'\\' && k + 1 < b.len() && b[k + 1] == b'`' {
            k += 2;
            continue;
        }
        if b[k] == b'`' {
            cnt += 1;
        }
        k += 1;
    }
    cnt
}

fn detect_multiline_string_open(t: &str) -> Option<MultiStrClose> {
    if t.is_empty()
        || t.starts_with("//")
        || t.starts_with('#')
        || t.starts_with("/*")
        || t.starts_with('*')
        || t.starts_with("--")
    {
        return None;
    }

    if t.contains('`')
        && (t.contains("= `")
            || t.contains(":= `")
            || t.contains("return `")
            || t.contains("(`")
            || t.contains(": `")
            || t.ends_with('`'))
        && (count_unescaped_backticks(t) % 2 == 1)
    {
        return Some(MultiStrClose::Backtick);
    }

    if let Some(hash_pos) = t.find("#\"") {
        let bytes = t.as_bytes();

        let mut p = hash_pos;
        while p > 0 && bytes[p - 1] == b'#' {
            p -= 1;
        }
        if p > 0 && bytes[p - 1] == b'r' {
            let r_pos = p - 1;
            let prefix_ok = r_pos == 0
                || matches!(
                    bytes[r_pos - 1],
                    b' ' | b'\t' | b'=' | b'(' | b'[' | b',' | b':' | b'b' | b'c'
                );
            if prefix_ok {
                let hashes = hash_pos + 1 - p;
                let after = &t[hash_pos + 2..];
                let mut close_pat = String::with_capacity(1 + hashes);
                close_pat.push('"');
                for _ in 0..hashes {
                    close_pat.push('#');
                }
                if !after.contains(&close_pat) {
                    return Some(MultiStrClose::RustRaw(hashes));
                }
            }
        }
    }

    for delim in ["\"\"\"", "'''"] {
        if t.contains(delim)
            && !t.starts_with(delim)
            && (t.contains("= ") || t.contains("=(") || t.starts_with("return ") || t.contains("return "))
        {
            let occ = t.matches(delim).count();
            if occ % 2 == 1 {
                return Some(MultiStrClose::TripleQuote(delim));
            }
        }
    }

    if let Some(pos) = t.find("<<") {
        let mut rest = &t[pos + 2..];
        let mut had_mod = false;
        if let Some(r) = rest.strip_prefix('<') {
            rest = r;
            had_mod = true;
        } else if let Some(r) = rest.strip_prefix('-') {
            rest = r;
            had_mod = true;
        } else if let Some(r) = rest.strip_prefix('~') {
            rest = r;
            had_mod = true;
        }
        let rest = rest.trim_start();
        let quote = if rest.starts_with('\'') {
            Some('\'')
        } else if rest.starts_with('"') {
            Some('"')
        } else {
            None
        };
        let rest = if quote.is_some() { &rest[1..] } else { rest };
        let delim_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if (2..=24).contains(&delim_len) {
            let delim = &rest[..delim_len];
            let after_d = &rest[delim_len..];
            let after_q = if let Some(q) = quote {
                if let Some(stripped_q) = after_d.strip_prefix(q) {
                    stripped_q
                } else {
                    return None;
                }
            } else {
                after_d
            };
            let tail_ok = after_q
                .trim()
                .bytes()
                .all(|b| matches!(b, b';' | b')' | b'|' | b'>' | b'&' | b' ' | b'\t'));
            let is_all_caps = delim
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                && delim.bytes().any(|b| b.is_ascii_uppercase());
            if tail_ok && (quote.is_some() || had_mod || is_all_caps) {
                return Some(MultiStrClose::Heredoc(delim.to_string()));
            }
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn fold_large_data_literals(
    stripped: &[&str],
    keep: &mut [bool],
    protected: &[bool],
    primary_protected: Option<&[bool]>,
    safety_pins: &[bool],
    line_hits: &[LineFocusHit],
    qscores: Option<&QueryScores>,
    allow_huge_inside_protected: bool,
    is_barrel: bool,
) {
    let n = stripped.len();
    let mut i = 0;
    while i < n {
        if !keep[i] {
            i += 1;
            continue;
        }
        let is_prot = protected[i];
        let is_primary_prot = primary_protected.map_or(false, |pp| pp[i]);
        let t = stripped[i].trim();

        if is_barrel && t.starts_with("__all__") {
            i += 1;
            continue;
        }

        if let Some(kind) = detect_multiline_string_open(t) {
            let start = i;
            let limit = (i + 1500).min(n);
            let mut j = i + 1;
            let mut closed = false;
            match kind {
                MultiStrClose::Backtick => {
                    while j < limit {
                        let cnt = count_unescaped_backticks(stripped[j]);
                        j += 1;
                        if cnt % 2 == 1 {
                            closed = true;
                            break;
                        }
                    }
                }
                MultiStrClose::RustRaw(hashes) => {
                    let mut close_pat = String::with_capacity(1 + hashes);
                    close_pat.push('"');
                    for _ in 0..hashes {
                        close_pat.push('#');
                    }
                    while j < limit {
                        let found = stripped[j].contains(&close_pat);
                        j += 1;
                        if found {
                            closed = true;
                            break;
                        }
                    }
                }
                MultiStrClose::TripleQuote(delim) => {
                    while j < limit {
                        let found = stripped[j].contains(delim);
                        j += 1;
                        if found {
                            closed = true;
                            break;
                        }
                    }
                }
                MultiStrClose::Heredoc(ref delim) => {
                    while j < limit {
                        let lt = stripped[j].trim();
                        let found = lt == delim.as_str()
                            || lt.strip_suffix(';').map_or(false, |s| s == delim.as_str());
                        j += 1;
                        if found {
                            closed = true;
                            break;
                        }
                    }
                }
            }
            let min_span = if is_primary_prot {
                40
            } else if is_prot {
                24
            } else {
                12
            };
            if closed && j >= start + min_span {
                let span = j - start;
                let mut pin_lit = vec![false; span];
                pin_lit[0] = true;
                if span > 2 {
                    pin_lit[1] = true;
                }
                pin_lit[span - 1] = true;
                for k in start..j {
                    let h = line_hits[k];
                    let sole_q = qscores.map_or(false, |qs| {
                        qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[k] >= 0.75
                    });
                    if safety_pins[k] || h.has_rare_exact_t3 || h.score >= 3.5 || sole_q {
                        let r = k - start;
                        let lo = r.saturating_sub(2);
                        let hi = (r + 3).min(span);
                        for p in &mut pin_lit[lo..hi] {
                            *p = true;
                        }
                    }
                }
                for r in 0..span {
                    if !pin_lit[r] {
                        keep[start + r] = false;
                    }
                }
                i = j;
                continue;
            }
        }

        if is_prot && !allow_huge_inside_protected {
            i += 1;
            continue;
        }
        let opens_call_init = !is_prot
            && t.ends_with('(')
            && (t.contains("= \"\".join(")
                || t.contains("= ''.join(")
                || t.contains("= re.compile(")
                || t.contains("= frozenset(")
                || t.contains("= tuple("));
        let opens_lit = opens_call_init
            || ((t.contains("= [")
                || t.contains("= {")
                || t.contains("= &[")
                || t.contains("= vec![")
                || t.contains("= (")
                || t.contains(": [")
                || t.contains(": {")
                || t.contains(":= []struct {")
                || t.contains("= []struct {")
                || t.contains(":= map[")
                || t.contains("= map[")
                || t.contains("z.object({")
                || t.contains(".object({")
                || t.contains(".extend({")
                || t.contains("z.enum([")
                || t.contains("z.union(["))
                && (t.ends_with('[') || t.ends_with('{') || t.ends_with('(')));
        if opens_lit {
            let open_ch = if t.ends_with('[') {
                b'['
            } else if t.ends_with('{') {
                b'{'
            } else {
                b'('
            };
            let close_ch = if open_ch == b'[' {
                b']'
            } else if open_ch == b'{' {
                b'}'
            } else {
                b')'
            };
            let start = i;
            let mut depth = 0i32;
            let mut j = i;
            while j < n && j < i + 500 {
                for &b in stripped[j].as_bytes() {
                    if b == open_ch {
                        depth += 1;
                    } else if b == close_ch {
                        depth -= 1;
                    }
                }
                j += 1;
                if depth <= 0 {
                    break;
                }
            }
            let min_len = if is_prot {
                18
            } else if opens_call_init {
                7
            } else {
                9
            };
            if j >= start + min_len {
                let mut pin_lit = vec![false; j - start];
                pin_lit[0] = true;
                if j - start > 2 {
                    pin_lit[1] = true;
                }
                pin_lit[j - start - 1] = true;
                for k in start..j {
                    let h = line_hits[k];
                    if safety_pins[k] || h.has_rare_exact_t3 || h.score >= 3.5 {
                        let r = k - start;
                        let lo = r.saturating_sub(2);
                        let hi = (r + 3).min(j - start);
                        for p in &mut pin_lit[lo..hi] {
                            *p = true;
                        }
                    }
                }
                for r in 0..(j - start) {
                    if !pin_lit[r] {
                        keep[start + r] = false;
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

fn parse_python_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        let line = stripped[i];
        let indent = line_indent(line);
        let t = line.trim();
        let is_def = t.starts_with("def ") || t.starts_with("async def ");
        let is_main = t.starts_with("if __name__") && t.ends_with(':');
        let is_class = t.starts_with("class ") && indent <= 4;
        if (is_def || is_main || is_class) && indent <= 16 {
            let start = i;
            let mut sig_end = i + 1;
            let mut paren = count_char(t, '(') - count_char(t, ')');
            let mut brack = count_char(t, '[') - count_char(t, ']');
            let is_sig_done = |line: &str| {
                let c = strip_py_comment(line).trim_end();
                c.ends_with(':') || c.ends_with(": ...") || c.contains("):")
            };
            while sig_end < n && (paren > 0 || brack > 0 || !is_sig_done(stripped[sig_end - 1])) {
                if sig_end - start > 45 {
                    break;
                }
                let st = strip_py_comment(stripped[sig_end]);
                paren += count_char(st, '(') - count_char(st, ')');
                brack += count_char(st, '[') - count_char(st, ']');
                sig_end += 1;
            }

            let last_sig_code = strip_py_comment(stripped[sig_end - 1]).trim_end();
            if is_def && !last_sig_code.ends_with(':') && !last_sig_code.ends_with(": ...") && last_sig_code.contains("):") {
                let name = extract_decl_name(t, &["async def ", "def "]);
                blocks.push(CodeBlock {
                    start,
                    end: sig_end,
                    sig_end,
                    kind: "def",
                    name,
                    foldable: false,
                    is_test: false,
                });
                i = sig_end;
                continue;
            }

            if is_def && last_sig_code.ends_with(": ...") {
                let name = extract_decl_name(t, &["async def ", "def "]);
                blocks.push(CodeBlock {
                    start,
                    end: sig_end,
                    sig_end,
                    kind: "overload",
                    name,
                    foldable: sig_end >= start + 5,
                    is_test: false,
                });
                i = sig_end;
                continue;
            }

            let mut end = sig_end;
            let mut in_triple: Option<&'static str> = None;
            let mut class_has_def = false;
            while end < n {
                let s = stripped[end];
                let st = s.trim();
                if let Some(delim) = in_triple {
                    if s.contains(delim) {
                        in_triple = None;
                    }
                    end += 1;
                    continue;
                }
                if st.is_empty() {
                    end += 1;
                    continue;
                }
                let ind = line_indent(s);
                if ind <= indent {
                    break;
                }
                if is_class && (st.starts_with("def ") || st.starts_with("async def ")) {
                    class_has_def = true;
                }

                let code_only = strip_py_comment(st);
                if let Some(pos) = code_only.find("\"\"\"") {
                    if !code_only[pos + 3..].contains("\"\"\"") {
                        in_triple = Some("\"\"\"");
                    }
                } else if let Some(pos) = code_only.find("'''") {
                    if !code_only[pos + 3..].contains("'''") {
                        in_triple = Some("'''");
                    }
                }
                end += 1;
            }
            while end > sig_end && stripped[end - 1].trim().is_empty() {
                end -= 1;
            }

            if is_class {
                if !class_has_def && end >= sig_end + 7 {
                    let name = extract_decl_name(t, &["class "]);
                    blocks.push(CodeBlock {
                        start,
                        end,
                        sig_end,
                        kind: "class",
                        name,
                        foldable: true,
                        is_test: false,
                    });
                    i = end;
                    continue;
                }
                i = sig_end;
                continue;
            }
            let name = if is_main {
                "__main__".to_string()
            } else {
                extract_decl_name(t, &["async def ", "def "])
            };
            let is_test = name.starts_with("test_") || name.starts_with("Test");
            blocks.push(CodeBlock {
                start,
                end,
                sig_end,
                kind: if is_main { "main" } else { "def" },
                name,
                foldable: end >= sig_end + 4,
                is_test,
            });
            i = end;
            continue;
        }
        i += 1;
    }
    blocks
}

fn strip_py_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut in_q: Option<u8> = None;
    let mut idx = 0usize;
    while idx < n {
        let b = bytes[idx];
        if let Some(q) = in_q {
            if b == b'\\' && idx + 1 < n {
                idx += 2;
                continue;
            }
            if b == q {
                in_q = None;
            }
        } else if b == b'"' || b == b'\'' {
            in_q = Some(b);
        } else if b == b'#' {
            return &line[..idx];
        }
        idx += 1;
    }
    line
}

fn precompute_brace_deltas(stripped: &[&str], lang: Lang) -> Vec<i16> {
    let n = stripped.len();
    let mut deltas = vec![0i16; n];
    let mut block_comment_depth = 0u32;
    let mut in_str: Option<u8> = None;
    let mut in_raw_hashes: Option<usize> = None;
    for (i, &line) in stripped.iter().enumerate() {
        if block_comment_depth == 0 && in_str.is_none() && in_raw_hashes.is_none() {

            let has_special = line.as_bytes().iter().any(|&b| {
                matches!(b, b'{' | b'}' | b'"' | b'\'' | b'`' | b'/' | b'*' | b'<')
            });
            if !has_special {
                continue;
            }
        }
        let (opens, closes) = count_braces_outside_strings(
            line,
            lang,
            &mut block_comment_depth,
            &mut in_str,
            &mut in_raw_hashes,
        );
        deltas[i] = (opens - closes).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    deltas
}

#[inline]
fn scan_brace_end_fast(brace_deltas: &[i16], open_line: usize) -> usize {
    let n = brace_deltas.len();
    let mut depth = 0i32;
    let mut end = open_line;
    while end < n {
        depth += brace_deltas[end] as i32;
        end += 1;
        if depth <= 0 {
            break;
        }
    }
    end
}

fn parse_brace_blocks(stripped: &[&str], lang: Lang, line_hits: &[LineFocusHit]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let brace_deltas = precompute_brace_deltas(stripped, lang);
    let mut blocks = Vec::new();
    let mut i = 0;
    let mut block_comment_depth = 0u32;

    while i < n {
        let line = stripped[i];
        let t = line.trim();

        if block_comment_depth > 0 {
            let b = t.as_bytes();
            let mut k = 0;
            while k + 1 < b.len() {
                if lang == Lang::Rust && b[k] == b'/' && b[k + 1] == b'*' {
                    block_comment_depth += 1;
                    k += 2;
                } else if b[k] == b'*' && b[k + 1] == b'/' {
                    block_comment_depth = block_comment_depth.saturating_sub(1);
                    k += 2;
                    if block_comment_depth == 0 {
                        break;
                    }
                } else {
                    k += 1;
                }
            }
            i += 1;
            continue;
        }
        if t.starts_with("/*") {
            let b = t.as_bytes();
            let mut k = 0;
            let mut d = 0u32;
            while k + 1 < b.len() {
                if b[k] == b'/' && b[k + 1] == b'*' {
                    if lang == Lang::Rust || d == 0 {
                        d += 1;
                    }
                    k += 2;
                } else if b[k] == b'*' && b[k + 1] == b'/' {
                    d = d.saturating_sub(1);
                    k += 2;
                } else {
                    k += 1;
                }
            }
            if d > 0 {
                block_comment_depth = d;
                i += 1;
                continue;
            }
        }

        if lang == Lang::Rust && (t.starts_with("#[cfg(test)]") || t.starts_with("#[cfg(all(test,")) {
            let mut m = i + 1;
            while m < n && (stripped[m].trim().is_empty() || stripped[m].trim().starts_with("#[")) {
                m += 1;
            }
            if m < n && stripped[m].trim().starts_with("mod ") && stripped[m].contains('{') {
                let end = scan_brace_end_fast(&brace_deltas, m);
                let mod_focus = (i..end)
                    .any(|k| line_hits[k].has_rare_exact_t3 || line_hits[k].score >= 3.5);
                if !mod_focus && end >= m + 6 {
                    blocks.push(CodeBlock {
                        start: i,
                        end,
                        sig_end: m + 1,
                        kind: "mod",
                        name: "cfg_test".to_string(),
                        foldable: true,
                        is_test: true,
                    });
                    i = end;
                    continue;
                }
            }
        }

        let indent = line_indent(line);
        if indent <= 16 {
            if let Some((kind, name, is_test, open_char)) = match_brace_decl(t, lang) {
                let start = i;

                let rust_attr_test = lang == Lang::Rust
                    && ((i > 0 && stripped[i - 1].trim().contains("#[test"))
                        || (i > 1 && stripped[i - 2].trim().contains("#[test")));
                let eff_test = is_test || rust_attr_test;

                let is_each_multiline = lang == Lang::JsTs
                    && (t.starts_with("it.each(")
                        || t.starts_with("test.each(")
                        || t.starts_with("it.only.each(")
                        || t.starts_with("test.only.each(")
                        || t.starts_with("it.skip.each(")
                        || t.starts_with("test.skip.each("))
                    && !t.ends_with('{');

                let mut j = i;
                let mut found_open = false;
                if is_each_multiline {

                    let mut p_depth = 0i32;
                    let mut saw_open_paren = false;
                    let mut past_table = false;
                    while j < n && j < i + 45 {
                        let st = stripped[j].trim();
                        if !past_table {
                            let bytes = st.as_bytes();
                            let mut close_idx = None;
                            for (idx, &b) in bytes.iter().enumerate() {
                                if b == b'(' {
                                    p_depth += 1;
                                    saw_open_paren = true;
                                } else if b == b')' {
                                    p_depth -= 1;
                                    if saw_open_paren && p_depth <= 0 {
                                        past_table = true;
                                        close_idx = Some(idx + 1);
                                        break;
                                    }
                                }
                            }
                            if let Some(cidx) = close_idx {
                                let rest = &st[cidx..];
                                if (rest.contains("=>") || rest.contains("function"))
                                    && rest.contains('{')
                                {
                                    found_open = true;
                                    break;
                                }
                            }
                        } else if (st.contains("=>") || st.contains("function")) && st.contains('{')
                        {
                            found_open = true;
                            break;
                        }
                        j += 1;
                    }
                } else {

                    let mut p_depth = 0i32;
                    let mut after_arrow = false;
                    let is_fn_like_header = lang == Lang::JsTs
                        && (t.starts_with("function ")
                            || t.starts_with("function*")
                            || t.starts_with("async function ")
                            || t.starts_with("export function ")
                            || t.starts_with("export async function ")
                            || t.starts_with("export default function")
                            || t.contains("= ({")
                            || t.contains("= async ({"));
                    while j < n && j < i + 25 {
                        let st = stripped[j].trim();
                        if open_char == '{' {
                            let bytes = st.as_bytes();
                            let mut in_q: Option<u8> = None;
                            let mut found_body_brace = false;
                            let mut k = 0usize;
                            while k < bytes.len() {
                                let b = bytes[k];
                                if let Some(q) = in_q {
                                    if b == b'\\' && k + 1 < bytes.len() {
                                        k += 2;
                                        continue;
                                    }
                                    if b == q {
                                        in_q = None;
                                    }
                                } else {
                                    if b == b'/' && k + 1 < bytes.len() && bytes[k + 1] == b'/' {
                                        break;
                                    }
                                    if b == b'"' || b == b'\'' || b == b'`' {
                                        if !(lang == Lang::Rust && b == b'\'') {
                                            in_q = Some(b);
                                        }
                                    } else if b == b'='
                                        && k + 1 < bytes.len()
                                        && bytes[k + 1] == b'>'
                                    {
                                        after_arrow = true;
                                        k += 2;
                                        continue;
                                    } else if b == b'(' {
                                        p_depth += 1;
                                    } else if b == b')' {
                                        p_depth = (p_depth - 1).max(0);
                                    } else if b == b'{' {
                                        let is_eol_brace = bytes[k + 1..]
                                            .iter()
                                            .all(|c| c.is_ascii_whitespace());
                                        let is_js_callback_or_call_obj = lang == Lang::JsTs
                                            && (after_arrow
                                                || ((kind == "describe" || eff_test)
                                                    && is_eol_brace
                                                    && st.contains("function"))
                                                || (!is_fn_like_header
                                                    && p_depth == 1
                                                    && is_eol_brace
                                                    && st.ends_with("({")));
                                        if p_depth == 0 || is_js_callback_or_call_obj {
                                            found_body_brace = true;
                                            break;
                                        }
                                    }
                                }
                                k += 1;
                            }
                            if found_body_brace {
                                found_open = true;
                                break;
                            }
                        } else if open_char == '(' && st.contains('(') && !st.contains(')') {
                            found_open = true;
                            break;
                        }
                        if p_depth == 0 && st.ends_with(';') && open_char == '{' {
                            break;
                        }
                        j += 1;
                    }
                }
                if !found_open {
                    i += 1;
                    continue;
                }
                let sig_end = j + 1;
                let end = if open_char == '{' {
                    scan_brace_end_fast(&brace_deltas, j)
                } else {
                    scan_paren_end(stripped, j)
                };

                let is_swift_method_container = lang == Lang::CStyle
                    && (t.starts_with("struct ")
                        || t.contains(" struct ")
                        || t.starts_with("actor ")
                        || t.contains(" actor ")
                        || t.starts_with("extension ")
                        || t.contains(" extension "))
                    && end > sig_end + 8
                    && (sig_end..end)
                        .filter(|&k| {
                            let kt = stripped[k].trim();
                            kt.starts_with("func ")
                                || kt.contains(" func ")
                                || kt.starts_with("init(")
                                || kt.contains(" init(")
                        })
                        .count()
                        >= 2;
                let is_sol_or_ns_container = kind == "namespace"
                    || (lang == Lang::CStyle
                        && (t.starts_with("contract ")
                            || t.starts_with("abstract contract ")
                            || t.starts_with("library ")
                            || t.starts_with("namespace ")));
                let should_descend_container = (kind == "describe" && end > sig_end + 30)
                    || is_swift_method_container
                    || (lang == Lang::JsTs
                        && n > 80
                        && (end - start) * 100 > n * 65
                        && end > sig_end + 40)
                    || (is_sol_or_ns_container
                        && n > 50
                        && (end - start) * 100 > n * 55
                        && end > sig_end + 25
                        && (sig_end..end).any(|k| match_brace_decl(stripped[k].trim(), lang).is_some()));
                if should_descend_container {
                    i = sig_end;
                    continue;
                }

                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end,
                    kind,
                    name,
                    foldable: end >= sig_end + 4,
                    is_test: eff_test,
                });
                i = end;
                continue;
            }
        }
        i += 1;
    }
    blocks
}

fn scan_paren_end(stripped: &[&str], open_line: usize) -> usize {
    let n = stripped.len();
    let mut depth = 0i32;
    let mut end = open_line;
    while end < n {
        depth += count_char(stripped[end], '(') - count_char(stripped[end], ')');
        end += 1;
        if depth <= 0 {
            break;
        }
    }
    end
}

fn strip_endblock_code_tokens(
    line: &str,
    in_lua_comment: &mut bool,
    in_ruby_doc: &mut bool,
    in_julia_comment: &mut bool,
    in_triple_str: &mut bool,
) -> String {
    let t = line.trim();
    if *in_ruby_doc {
        if t.starts_with("=end") {
            *in_ruby_doc = false;
        }
        return String::new();
    }
    if t.starts_with("=begin") {
        *in_ruby_doc = true;
        return String::new();
    }
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    let mut in_str: Option<u8> = None;

    while i < n {
        if *in_lua_comment {
            if i + 1 < n && bytes[i] == b']' && bytes[i + 1] == b']' {
                *in_lua_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if *in_julia_comment {
            if i + 1 < n && bytes[i] == b'=' && bytes[i + 1] == b'#' {
                *in_julia_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if *in_triple_str {
            if i + 2 < n && &bytes[i..i + 3] == b"\"\"\"" {
                *in_triple_str = false;
                i += 3;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(q) = in_str {
            if bytes[i] == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if bytes[i] == q {
                in_str = None;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            if i + 3 < n && bytes[i + 2] == b'[' && bytes[i + 3] == b'[' {
                *in_lua_comment = true;
                i += 4;
                continue;
            }
            break;
        }

        if bytes[i] == b'#' {
            if i + 1 < n && bytes[i + 1] == b'=' {
                *in_julia_comment = true;
                i += 2;
                continue;
            }
            break;
        }

        if i + 2 < n && &bytes[i..i + 3] == b"\"\"\"" {
            *in_triple_str = true;
            i += 3;
            out.push(' ');
            continue;
        }

        if i + 1 < n && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b']' && bytes[i + 1] == b']') {
                i += 1;
            }
            if i + 1 < n {
                i += 2;
            }
            out.push(' ');
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            if bytes[i] == b'\''
                && i > 0
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b')' || bytes[i - 1] == b']')
            {
                out.push('\'');
                i += 1;
                continue;
            }
            in_str = Some(bytes[i]);
            out.push(' ');
            i += 1;
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn count_endblock_delta(clean: &str) -> (i32, i32) {
    let t = clean.trim();
    if t.is_empty() {
        return (0, 0);
    }

    if t.contains(", do:") || t.ends_with(" do:") {
        return (0, 0);
    }
    let mut words: Vec<&str> = Vec::new();
    let bytes = t.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let s = i;
            i += 1;
            while i < n
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'!'
                    || bytes[i] == b'?')
            {
                i += 1;
            }
            let prev_dot = s > 0 && (bytes[s - 1] == b'.' || bytes[s - 1] == b':');
            let next_colon = i < n && bytes[i] == b':';
            if !prev_dot && !next_colon {
                words.push(&t[s..i]);
            }
        } else {
            i += 1;
        }
    }
    if words.is_empty() {
        return (0, 0);
    }

    let mut opens = 0i32;
    let mut closes = 0i32;
    let first = words[0];

    let line_opens_from_start = matches!(
        first,
        "function"
            | "def"
            | "defp"
            | "defmodule"
            | "defmacro"
            | "defmacrop"
            | "defimpl"
            | "defprotocol"
            | "class"
            | "module"
            | "baremodule"
            | "struct"
            | "macro"
            | "if"
            | "unless"
            | "for"
            | "while"
            | "until"
            | "case"
            | "begin"
            | "cond"
            | "with"
            | "receive"
            | "try"
            | "let"
            | "quote"
    ) || (first == "local" && words.get(1) == Some(&"function"))
        || (first == "mutable" && words.get(1) == Some(&"struct"))
        || (first == "abstract" && words.get(1) == Some(&"type"))
        || (first == "export" && words.get(1) == Some(&"function"));

    if line_opens_from_start {
        opens += 1;
    }

    for (idx, &w) in words.iter().enumerate() {
        if w == "end" {
            closes += 1;
        } else if w == "function" && idx > 0 && !(idx == 1 && matches!(first, "local" | "export")) {
            opens += 1;
        } else if w == "do" && !line_opens_from_start {
            opens += 1;
        }
    }
    (opens, closes)
}

fn match_endblock_decl(clean: &str) -> Option<(&'static str, String, bool, bool)> {
    let t = clean.trim();
    if t.is_empty() || t.contains(", do:") || t.ends_with(" do:") {
        return None;
    }
    if t.starts_with("defmodule ")
        || t.starts_with("module ")
        || t.starts_with("baremodule ")
        || t.starts_with("class ")
        || t.starts_with("defprotocol ")
        || t.starts_with("defimpl ")
    {
        let name = extract_decl_name(
            t,
            &[
                "defmodule ", "module ", "baremodule ", "class ", "defprotocol ", "defimpl ",
            ],
        );
        return Some(("class", name, false, true));
    }
    if t.starts_with("local function ")
        || t.starts_with("function ")
        || t.starts_with("def ")
        || t.starts_with("defp ")
        || t.starts_with("defmacro ")
        || t.starts_with("defmacrop ")
        || t.starts_with("macro ")
    {
        let name = extract_decl_name(
            t,
            &[
                "local function ", "function ", "def ", "defp ", "defmacro ", "defmacrop ", "macro ",
            ],
        );
        let is_test = name.starts_with("test") || name.starts_with("Test");
        return Some(("fn", name, is_test, false));
    }
    if t.contains("= function(") || t.contains("= function (") {
        let lhs = t.split('=').next().unwrap_or("").trim();
        let name = lhs.strip_prefix("local ").unwrap_or(lhs).trim().to_string();
        if !name.is_empty() {
            let is_test = name.starts_with("test") || name.contains("test_");
            return Some(("fn", name, is_test, false));
        }
    }
    if t.starts_with("struct ") || t.starts_with("mutable struct ") {
        let name = extract_decl_name(t, &["mutable struct ", "struct "]);
        return Some(("struct", name, false, false));
    }
    if (t.starts_with("test ") || t.starts_with("it ") || t.starts_with("describe "))
        && (t.ends_with(" do") || t.contains(" do |"))
    {
        let name = extract_quoted_arg(t).unwrap_or_else(|| "test".to_string());
        let is_container = t.starts_with("describe ");
        return Some(("test", name, true, is_container));
    }
    None
}

fn parse_endblock_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut cleans: Vec<String> = Vec::with_capacity(n);
    let mut deltas: Vec<(i32, i32)> = Vec::with_capacity(n);
    let mut in_lua_c = false;
    let mut in_rb_doc = false;
    let mut in_jl_c = false;
    let mut in_triple = false;
    for &l in stripped {
        let c = strip_endblock_code_tokens(
            l,
            &mut in_lua_c,
            &mut in_rb_doc,
            &mut in_jl_c,
            &mut in_triple,
        );
        let d = count_endblock_delta(&c);
        cleans.push(c);
        deltas.push(d);
    }

    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        if let Some((kind, name, is_test, is_container)) = match_endblock_decl(&cleans[i]) {
            let (op0, cl0) = deltas[i];
            if op0 > 0 && op0 > cl0 {
                let mut depth = op0 - cl0;
                let mut j = i + 1;
                while j < n && depth > 0 {
                    depth += deltas[j].0 - deltas[j].1;
                    j += 1;
                }
                let end = j;
                let span = end.saturating_sub(i);
                if is_container && span > 20 {
                    i += 1;
                    continue;
                }
                if span >= 5 {
                    let sig_end = (i + 1).min(end);
                    blocks.push(CodeBlock {
                        start: i,
                        end,
                        sig_end,
                        kind,
                        name,
                        foldable: true,
                        is_test,
                    });
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    blocks
}

fn parse_sql_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();
        if t.is_empty() || t.starts_with("--") || t.starts_with("/*") {
            i += 1;
            continue;
        }
        let up = t.to_ascii_uppercase();
        let is_sql_start = up.starts_with("CREATE ")
            || up.starts_with("ALTER ")
            || up.starts_with("WITH ")
            || up.starts_with("SELECT ")
            || up.starts_with("INSERT ")
            || up.starts_with("UPDATE ")
            || up.starts_with("DELETE ")
            || up.starts_with("DO ");
        if is_sql_start {
            let start = i;

            let name = extract_sql_object_name(t);
            let kind = if up.contains("FUNCTION") || up.contains("PROCEDURE") || up.contains("TRIGGER") {
                "fn"
            } else if up.contains("TABLE") || up.contains("VIEW") || up.contains("TYPE") {
                "type"
            } else {
                "block"
            };

            let mut in_dollar_tag: Option<String> = None;
            let mut j = i;
            while j < n {
                let lt = stripped[j].trim();

                let code_part = if in_dollar_tag.is_none() {
                    lt.split("--").next().unwrap_or("").trim_end()
                } else {
                    lt
                };

                let bytes = code_part.as_bytes();
                let mut p = 0usize;
                while p < bytes.len() {
                    if bytes[p] == b'$' {
                        let mut q = p + 1;
                        while q < bytes.len() && (bytes[q].is_ascii_alphanumeric() || bytes[q] == b'_') {
                            q += 1;
                        }
                        if q < bytes.len() && bytes[q] == b'$' {
                            let tag = &code_part[p..=q];
                            if let Some(ref cur) = in_dollar_tag {
                                if cur == tag {
                                    in_dollar_tag = None;
                                }
                            } else {
                                in_dollar_tag = Some(tag.to_string());
                            }
                            p = q + 1;
                            continue;
                        }
                    }
                    p += 1;
                }
                j += 1;
                if in_dollar_tag.is_none() && code_part.ends_with(';') {
                    break;
                }
            }
            let end = j;
            let span = end.saturating_sub(start);
            if span >= 1 {
                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end: (start + 1).min(end),
                    kind,
                    name,
                    foldable: span >= 3,
                    is_test: false,
                });
            }
            i = end.max(start + 1);
            continue;
        }
        i += 1;
    }
    blocks
}

fn extract_sql_object_name(first_line: &str) -> String {
    let toks: Vec<&str> = first_line
        .split(|c: char| c.is_whitespace() || matches!(c, '(' | ';'))
        .filter(|s| !s.is_empty())
        .collect();
    let skip = [
        "CREATE", "OR", "REPLACE", "TEMP", "TEMPORARY", "UNLOGGED", "MATERIALIZED",
        "UNIQUE", "TABLE", "VIEW", "FUNCTION", "PROCEDURE", "TRIGGER", "INDEX", "TYPE",
        "POLICY", "IF", "NOT", "EXISTS", "ALTER", "WITH", "RECURSIVE", "RECURSIVELY",
        "CONCURRENTLY", "OR", "PUBLIC",
    ];
    for tok in toks {
        let up = tok.to_ascii_uppercase();
        if !skip.contains(&up.as_str()) {
            let clean = tok.trim_matches(|c| matches!(c, '"' | '`' | '\'' | '[' | ']'));
            let short = clean.rsplit('.').next().unwrap_or(clean);
            let s = sanitize_hint(short, 32);
            if !s.is_empty() {
                return s;
            }
        }
    }
    "sql_stmt".to_string()
}

fn parse_verilog_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") {
            i += 1;
            continue;
        }
        let pair: Option<(&'static str, &'static str, &'static str)> =
            if t.starts_with("module ") || t.starts_with("macromodule ") {
                Some(("module", "endmodule", "module "))
            } else if t.starts_with("function ") || t.starts_with("virtual function ") || t.starts_with("protected function ") {
                Some(("fn", "endfunction", "function "))
            } else if t.starts_with("task ") || t.starts_with("virtual task ") {
                Some(("fn", "endtask", "task "))
            } else if t.starts_with("class ") || t.starts_with("virtual class ") {
                Some(("class", "endclass", "class "))
            } else if t.starts_with("interface ") {
                Some(("type", "endinterface", "interface "))
            } else if t.starts_with("package ") {
                Some(("namespace", "endpackage", "package "))
            } else if t.starts_with("program ") {
                Some(("block", "endprogram", "program "))
            } else {
                None
            };

        if let Some((kind, end_kw, kw_anchor)) = pair {
            let start = i;
            let mut j = i + 1;
            while j < n {
                let lt = stripped[j].trim();
                let code = lt.split("//").next().unwrap_or("").trim();
                j += 1;
                if code == end_kw || code.starts_with(&format!("{} ", end_kw)) || code.starts_with(&format!("{}:", end_kw)) {
                    break;
                }
            }
            let end = j;
            let span = end.saturating_sub(start);

            if matches!(kind, "module" | "class" | "namespace")
                && n > 50
                && span * 100 > n * 55
                && (start + 1..end).any(|k| {
                    let kt = stripped[k].trim();
                    kt.starts_with("function ")
                        || kt.starts_with("task ")
                        || kt.starts_with("virtual function ")
                        || kt.starts_with("virtual task ")
                        || kt.starts_with("always")
                })
            {
                i = start + 1;
                continue;
            }

            let name = if let Some(pos) = t.find(kw_anchor) {
                let rest = &t[pos + kw_anchor.len()..];
                let before_paren = rest.split(['(', ';', '#']).next().unwrap_or(rest).trim();
                let last_tok = before_paren.split_whitespace().last().unwrap_or("block");
                let s = sanitize_hint(last_tok, 32);
                if s.is_empty() { "block".to_string() } else { s }
            } else {
                "block".to_string()
            };
            if span >= 4 {
                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end: (start + 1).min(end),
                    kind,
                    name,
                    foldable: span >= 5,
                    is_test: false,
                });
            }
            i = end;
            continue;
        }

        if (t.starts_with("always ") || t.starts_with("always_ff") || t.starts_with("always_comb") || t.starts_with("always_latch"))
            && (t.contains("begin") || (i + 1 < n && stripped[i + 1].trim().starts_with("begin")))
        {
            let start = i;
            let mut depth = 0i32;
            let mut started = false;
            let mut j = i;
            while j < n {
                let code = stripped[j].split("//").next().unwrap_or("");
                for tok in code.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if tok == "begin" {
                        depth += 1;
                        started = true;
                    } else if tok == "end" {
                        depth -= 1;
                    }
                }
                j += 1;
                if started && depth <= 0 {
                    break;
                }
            }
            let end = j;
            if end >= start + 5 {
                let name = t
                    .split(':')
                    .nth(1)
                    .map(|s| sanitize_hint(s.trim(), 28))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "always".to_string());
                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end: (start + 1).min(end),
                    kind: "block",
                    name,
                    foldable: true,
                    is_test: false,
                });
                i = end;
                continue;
            }
        }
        i += 1;
    }
    blocks
}

fn parse_functional_blocks(stripped: &[&str], path: Option<&str>) -> Vec<CodeBlock> {
    let low_p = path.unwrap_or("").to_ascii_lowercase();
    let fname = low_p.rsplit(['/', '\\']).next().unwrap_or(low_p.as_str());

    if low_p.ends_with(".clj") || low_p.ends_with(".cljs") || low_p.ends_with(".cljc") || low_p.ends_with(".edn") {
        return parse_clojure_blocks(stripped);
    }
    if fname == "cmakelists.txt" || low_p.ends_with(".cmake") {
        return parse_cmake_blocks(stripped);
    }
    if low_p.ends_with(".erl") || low_p.ends_with(".hrl") {
        return parse_erlang_blocks(stripped);
    }
    if low_p.ends_with(".ml") || low_p.ends_with(".mli") || low_p.ends_with(".fs") || low_p.ends_with(".fsi") {
        return parse_ocaml_blocks(stripped);
    }
    if low_p.ends_with(".hs") || low_p.ends_with(".lhs") {
        return parse_haskell_blocks(stripped);
    }

    parse_indent_def_blocks(stripped)
}

fn parse_clojure_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim_start();
        if t.starts_with("(defn ")
            || t.starts_with("(defn- ")
            || t.starts_with("(defmacro ")
            || t.starts_with("(defmethod ")
            || t.starts_with("(defmulti ")
            || t.starts_with("(defprotocol ")
            || t.starts_with("(defrecord ")
            || t.starts_with("(deftype ")
            || t.starts_with("(deftest ")
            || t.starts_with("(def ")
        {
            let start = i;
            let is_test = t.starts_with("(deftest ");
            let name = t
                .split_whitespace()
                .nth(1)
                .map(|s| sanitize_hint(s.trim_end_matches(|c| matches!(c, ')' | '[' | ']')), 32))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "form".to_string());
            let mut depth = 0i32;
            let mut j = i;
            while j < n {
                let bytes = stripped[j].as_bytes();
                let mut in_str = false;
                let mut k = 0usize;
                while k < bytes.len() {
                    let b = bytes[k];
                    if in_str {
                        if b == b'\\' && k + 1 < bytes.len() {
                            k += 2;
                            continue;
                        }
                        if b == b'"' {
                            in_str = false;
                        }
                    } else if b == b';' {
                        break;
                    } else if b == b'"' {
                        in_str = true;
                    } else if b == b'(' {
                        depth += 1;
                    } else if b == b')' {
                        depth -= 1;
                    }
                    k += 1;
                }
                j += 1;
                if depth <= 0 {
                    break;
                }
            }
            let end = j;
            if end >= start + 4 {
                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end: (start + 1).min(end),
                    kind: if is_test { "test" } else { "fn" },
                    name,
                    foldable: end >= start + 5,
                    is_test,
                });
            }
            i = end;
            continue;
        }
        i += 1;
    }
    blocks
}

fn parse_cmake_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let low = stripped[i].trim().to_ascii_lowercase();
        let pair = if low.starts_with("function(") || low.starts_with("function (") {
            Some(("fn", "endfunction"))
        } else if low.starts_with("macro(") || low.starts_with("macro (") {
            Some(("macro", "endmacro"))
        } else {
            None
        };
        if let Some((kind, end_kw)) = pair {
            let start = i;
            let t = stripped[i].trim();
            let name = t
                .find('(')
                .and_then(|lp| t[lp + 1..].split(|c: char| c.is_whitespace() || c == ')').find(|s| !s.is_empty()))
                .map(|s| sanitize_hint(s, 32))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "cmake_fn".to_string());
            let mut j = i + 1;
            while j < n {
                let jl = stripped[j].trim().to_ascii_lowercase();
                j += 1;
                if jl.starts_with(end_kw) {
                    break;
                }
            }
            let end = j;
            if end >= start + 4 {
                blocks.push(CodeBlock {
                    start,
                    end,
                    sig_end: (start + 1).min(end),
                    kind,
                    name,
                    foldable: end >= start + 5,
                    is_test: false,
                });
            }
            i = end;
            continue;
        }
        i += 1;
    }
    blocks
}

fn parse_erlang_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let s = stripped[i];
        let t = s.trim();
        if t.is_empty() || t.starts_with('%') || t.starts_with('-') || line_indent(s) > 0 {
            i += 1;
            continue;
        }

        if let Some(lp) = t.find('(') {
            let name_raw = t[..lp].trim();
            if !name_raw.is_empty()
                && name_raw.as_bytes()[0].is_ascii_lowercase()
                && name_raw.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                let start = i;
                let mut j = i;
                while j < n {
                    let code = stripped[j].split('%').next().unwrap_or("").trim_end();
                    j += 1;
                    if code.ends_with('.') && !code.ends_with("..") {
                        break;
                    }
                }
                let end = j;
                if end >= start + 4 {
                    let is_test = name_raw.ends_with("_test") || name_raw.ends_with("_test_");
                    blocks.push(CodeBlock {
                        start,
                        end,
                        sig_end: (start + 1).min(end),
                        kind: "fn",
                        name: name_raw.to_string(),
                        foldable: end >= start + 5,
                        is_test,
                    });
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    blocks
}

fn parse_ocaml_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let is_ocaml_top = |line: &str| -> Option<(&'static str, String)> {
        if line_indent(line) > 0 {
            return None;
        }
        let t = line.trim();
        if t.starts_with("let rec ") || t.starts_with("let ") || t.starts_with("and ") {
            let name = extract_decl_name(t, &["let rec ", "let ", "and "]);
            return Some(("fn", name));
        }
        if t.starts_with("type ") || t.starts_with("module ") || t.starts_with("class ") {
            let name = extract_decl_name(t, &["type ", "module ", "class "]);
            return Some(("type", name));
        }
        None
    };

    let mut i = 0usize;
    while i < n {
        if let Some((kind, name)) = is_ocaml_top(stripped[i]) {
            let start = i;
            let mut j = i + 1;
            while j < n {
                let l = stripped[j];
                let t = l.trim();
                if !t.is_empty() && line_indent(l) == 0 {
                    if is_ocaml_top(l).is_some()
                        || t.starts_with("open ")
                        || t.starts_with("exception ")
                        || t.starts_with("external ")
                        || t.starts_with("val ")
                        || t.starts_with("(*")
                    {
                        break;
                    }
                }
                j += 1;
            }
            while j > start + 1 && stripped[j - 1].trim().is_empty() {
                j -= 1;
            }
            if j >= start + 4 {
                blocks.push(CodeBlock {
                    start,
                    end: j,
                    sig_end: (start + 1).min(j),
                    kind,
                    name,
                    foldable: j >= start + 5,
                    is_test: false,
                });
            }
            i = j;
            continue;
        }
        i += 1;
    }
    blocks
}

fn parse_haskell_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();

    let hs_decl_name = |line: &str| -> Option<(&'static str, String)> {
        if line_indent(line) > 0 {
            return None;
        }
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("--")
            || t.starts_with("{-")
            || t.starts_with("import ")
            || t.starts_with("module ")
            || t.starts_with("infix")
        {
            return None;
        }
        if t.starts_with("data ") || t.starts_with("newtype ") || t.starts_with("type ") || t.starts_with("class ") || t.starts_with("instance ") {
            let name = extract_decl_name(t, &["data ", "newtype ", "type ", "class ", "instance "]);
            return Some(("type", name));
        }

        let tok = t.split_whitespace().next()?;
        if tok.as_bytes().first().map_or(false, |b| b.is_ascii_lowercase() || *b == b'_')
            && tok.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\''))
            && (t.contains(" :: ") || t.contains(" = ") || t.ends_with('='))
        {
            return Some(("fn", tok.to_string()));
        }
        None
    };

    let mut i = 0usize;
    while i < n {
        if let Some((kind, name)) = hs_decl_name(stripped[i]) {
            let start = i;
            let mut sig_end = i + 1;

            if stripped[i].contains(" :: ") && sig_end < n {
                if let Some((_, ref next_name)) = hs_decl_name(stripped[sig_end]) {
                    if next_name == &name {
                        sig_end += 1;
                    }
                }
            }
            let mut j = sig_end;
            while j < n {
                let l = stripped[j];
                let t = l.trim();
                if t.is_empty() {
                    j += 1;
                    continue;
                }
                if line_indent(l) == 0 {

                    if let Some((_, ref next_name)) = hs_decl_name(l) {
                        if next_name == &name {
                            j += 1;
                            continue;
                        }
                    }
                    break;
                }
                j += 1;
            }
            while j > start + 1 && stripped[j - 1].trim().is_empty() {
                j -= 1;
            }
            if j >= start + 4 {
                blocks.push(CodeBlock {
                    start,
                    end: j,
                    sig_end: sig_end.min(j),
                    kind,
                    name,
                    foldable: j >= start + 5,
                    is_test: false,
                });
            }
            i = j;
            continue;
        }
        i += 1;
    }
    blocks
}

fn parse_indent_def_blocks(stripped: &[&str]) -> Vec<CodeBlock> {
    let n = stripped.len();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let s = stripped[i];
        let t = s.trim();
        let ind = line_indent(s);
        let is_def = t.starts_with("def ")
            || t.starts_with("override def ")
            || t.starts_with("private def ")
            || t.starts_with("protected def ")
            || t.starts_with("inline def ")
            || t.starts_with("proc ")
            || t.starts_with("func ")
            || t.starts_with("method ")
            || t.starts_with("template ")
            || t.starts_with("macro ");
        if is_def && (t.ends_with('=') || t.ends_with(':') || t.contains(" =")) {
            let start = i;
            let name = extract_decl_name(
                t,
                &[
                    "override def ", "private def ", "protected def ", "inline def ", "def ",
                    "proc ", "func ", "method ", "template ", "macro ",
                ],
            );
            let mut j = i + 1;
            while j < n {
                let lt = stripped[j].trim();
                if !lt.is_empty() && line_indent(stripped[j]) <= ind {
                    break;
                }
                j += 1;
            }
            while j > start + 1 && stripped[j - 1].trim().is_empty() {
                j -= 1;
            }
            if j >= start + 4 {
                let is_test = name.starts_with("test") || name.starts_with("Test");
                blocks.push(CodeBlock {
                    start,
                    end: j,
                    sig_end: (start + 1).min(j),
                    kind: "fn",
                    name,
                    foldable: j >= start + 5,
                    is_test,
                });
            }
            i = j;
            continue;
        }
        i += 1;
    }
    blocks
}

fn match_brace_decl(t: &str, lang: Lang) -> Option<(&'static str, String, bool, char)> {
    if t.is_empty()
        || t.starts_with("//")
        || t.starts_with("/*")
        || t.starts_with('*')
        || (lang != Lang::Style && t.starts_with('#'))
        || t.starts_with("if ")
        || t.starts_with("if(")
        || t.starts_with("for ")
        || t.starts_with("for(")
        || t.starts_with("while ")
        || t.starts_with("while(")
        || t.starts_with("switch ")
        || t.starts_with("switch(")
        || t.starts_with("match ")
        || t.starts_with("else")
        || t.starts_with("return ")
        || t.starts_with("throw ")
        || t.starts_with("catch")
        || t.starts_with("try")
    {
        return None;
    }

    match lang {
        Lang::Style => {
            if t.ends_with('{') && !t.starts_with("/*") {
                let hdr = t.trim_end_matches('{').trim();
                if hdr.is_empty() {
                    return None;
                }
                let kind = if hdr.starts_with("@mixin") || hdr.starts_with("@function") {
                    "fn"
                } else if hdr.starts_with("@media") || hdr.starts_with("@supports") || hdr.starts_with("@layer") {
                    "namespace"
                } else {
                    "rule"
                };
                let clean_name = hdr
                    .strip_prefix("@mixin ")
                    .or_else(|| hdr.strip_prefix("@function "))
                    .or_else(|| hdr.strip_prefix("@keyframes "))
                    .unwrap_or(hdr);
                let name = sanitize_hint(clean_name, 36);
                return Some((kind, if name.is_empty() { "rule".to_string() } else { name }, false, '{'));
            }
            None
        }
        Lang::Rust => {
            let mut s = t;
            if let Some(rest) = s.strip_prefix("pub(") {
                if let Some(rp) = rest.find(')') {
                    s = rest[rp + 1..].trim_start();
                }
            } else if let Some(rest) = s.strip_prefix("pub ") {
                s = rest.trim_start();
            }
            loop {
                let mut stripped_any = false;
                for qual in ["default ", "const ", "async ", "unsafe "] {
                    if let Some(rest) = s.strip_prefix(qual) {
                        s = rest.trim_start();
                        stripped_any = true;
                    }
                }
                if !stripped_any {
                    break;
                }
            }
            if let Some(rest) = s.strip_prefix("extern ") {
                let r = rest.trim_start();
                if let Some(after_abi) = r.strip_prefix('"') {
                    if let Some(q) = after_abi.find('"') {
                        s = after_abi[q + 1..].trim_start();
                    }
                } else {
                    s = r;
                }
            }
            if s.starts_with("fn ") {
                let name = extract_decl_name(s, &["fn "]);
                let is_test = name.starts_with("test_");
                return Some(("fn", name, is_test, '{'));
            }
            if s.starts_with("struct ")
                || s.starts_with("enum ")
                || s.starts_with("trait ")
                || s.starts_with("union ")
            {
                let kind = if s.starts_with("struct ") || s.starts_with("union ") {
                    "struct"
                } else if s.starts_with("enum ") {
                    "enum"
                } else {
                    "trait"
                };
                let name = extract_decl_name(s, &["struct ", "enum ", "trait ", "union "]);
                return Some((kind, name, false, '{'));
            }
            if s.starts_with("macro_rules! ") {
                let name = extract_decl_name(s, &["macro_rules! "]);
                return Some(("macro", name, false, '{'));
            }
            None
        }
        Lang::JsTs => {

            if let Some((kind, tname)) = match_js_test_block(t) {
                return Some((kind, tname, true, '{'));
            }

            if t.starts_with("function ")
                || t.starts_with("function*")
                || t.starts_with("async function ")
                || t.starts_with("export function ")
                || t.starts_with("export async function ")
                || t.starts_with("export default function")
            {
                let name = extract_brace_decl_name(t);
                let is_test = name.starts_with("test");
                return Some(("fn", name, is_test, '{'));
            }

            if (t.starts_with("const ")
                || t.starts_with("let ")
                || t.starts_with("var ")
                || t.starts_with("export const ")
                || t.starts_with("export let ")
                || t.starts_with("module.exports.")
                || t.starts_with("exports.")
                || t.contains(".prototype."))
                && (t.contains("=>") || t.contains("function(") || t.contains("function "))
                && (t.ends_with('{') || t.ends_with('(') || t.ends_with("=>"))
            {
                let name = extract_js_assign_name(t);
                return Some(("fn", name, false, '{'));
            }

            if t.starts_with("interface ")
                || t.starts_with("export interface ")
                || t.starts_with("enum ")
                || t.starts_with("export enum ")
                || ((t.starts_with("type ") || t.starts_with("export type ")) && t.ends_with('{'))
            {
                let name = extract_decl_name(
                    t,
                    &[
                        "export interface ",
                        "interface ",
                        "export enum ",
                        "enum ",
                        "export type ",
                        "type ",
                    ],
                );
                return Some(("type", name, false, '{'));
            }

            if t.contains('(')
                && t.ends_with('{')
                && !t.starts_with("new ")
                && !t.starts_with("await ")
                && !t.starts_with('.')
            {
                let eq_before_paren = match (t.find('='), t.find('(')) {
                    (Some(eq), Some(lp)) => eq < lp && !t.contains("=>"),
                    _ => false,
                };
                if !eq_before_paren
                    && !t.starts_with("const ")
                    && !t.starts_with("let ")
                    && !t.starts_with("var ")
                    && !t.starts_with("export const ")
                    && !t.starts_with("export let ")
                    && !t.starts_with("export var ")
                {
                    let name = extract_brace_decl_name(t);
                    return Some(("fn", name, false, '{'));
                }
            }
            None
        }
        Lang::Go => {
            if t.starts_with("func ") {
                let name = extract_go_func_name(t);
                let is_test = name.starts_with("Test") || name.starts_with("Benchmark");
                return Some(("func", name, is_test, '{'));
            }
            if t.starts_with("type ") && (t.contains(" struct {") || t.contains(" interface {")) {
                let name = extract_decl_name(t, &["type "]);
                return Some(("type", name, false, '{'));
            }
            if (t.starts_with("const (") || t.starts_with("var (")) && !t.contains(')') {
                let kind = if t.starts_with("const") { "const" } else { "var" };
                return Some((kind, kind.to_string(), false, '('));
            }
            None
        }
        Lang::CStyle => {
            if t.starts_with("new ")
                || t.contains(" class ")
                || t.starts_with("class ")
                || t.starts_with("public class ")
                || t.starts_with("public interface ")
                || t.starts_with("abstract class ")
                || t.starts_with("final class ")
                || t.starts_with("export class ")
            {
                return None;
            }

            if t.ends_with('{')
                && (t.starts_with("resource ")
                    || t.starts_with("data ")
                    || t.starts_with("module ")
                    || t.starts_with("variable ")
                    || t.starts_with("output ")
                    || t.starts_with("provider ")
                    || t.starts_with("locals ")
                    || t.starts_with("terraform "))
            {
                let name = extract_last_quoted_arg(t)
                    .or_else(|| extract_quoted_arg(t))
                    .unwrap_or_else(|| extract_brace_decl_name(t));
                return Some(("block", name, false, '{'));
            }

            if t.ends_with('{')
                && (t.starts_with("message ")
                    || t.starts_with("service ")
                    || t.starts_with("enum ")
                    || t.starts_with("model ")
                    || t.starts_with("datasource ")
                    || t.starts_with("generator ")
                    || t.starts_with("view ")
                    || t.starts_with("struct ")
                    || t.starts_with("cbuffer ")
                    || t.starts_with("contract ")
                    || t.starts_with("abstract contract ")
                    || t.starts_with("library ")
                    || t.starts_with("interface ")
                    || t.starts_with("namespace ")
                    || t.starts_with("object ")
                    || t.starts_with("type ")
                    || t.starts_with("input ")
                    || t.starts_with("query ")
                    || t.starts_with("mutation ")
                    || t.starts_with("subscription "))
            {
                let name = extract_decl_name(
                    t,
                    &[
                        "abstract contract ", "message ", "service ", "enum ", "model ",
                        "datasource ", "generator ", "view ", "struct ",
                        "cbuffer ", "contract ", "library ", "interface ", "namespace ",
                        "object ", "type ", "input ", "query ", "mutation ", "subscription ",
                    ],
                );
                let kind = if t.starts_with("namespace ") || t.starts_with("object ") {
                    "namespace"
                } else {
                    "type"
                };
                return Some((kind, name, false, '{'));
            }

            if t.starts_with("sub ") {
                let name = extract_decl_name(t, &["sub "]);
                let is_test = name.starts_with("test");
                return Some(("fn", name, is_test, '{'));
            }

            if t.ends_with('{') && t.contains('=') && !t.contains("==") && !t.starts_with("let ") {
                if let Some((lhs, _rhs)) = t.split_once('=') {
                    let lhs_t = lhs.trim();
                    let lhs_clean = lhs_t.trim_matches('"');
                    if !lhs_clean.is_empty()
                        && lhs_clean.len() <= 64
                        && lhs_clean.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                        && lhs_clean.as_bytes()[0].is_ascii_alphabetic()
                    {
                        return Some(("block", lhs_clean.to_string(), false, '{'));
                    }
                }
            }

            let has_allman_tail = !t.ends_with(';')
                && !t.ends_with(',')
                && (t.ends_with(" const")
                    || t.ends_with(" noexcept")
                    || t.ends_with(" override")
                    || t.ends_with(" final")
                    || t.ends_with(" volatile")
                    || t.contains(") const ")
                    || t.contains(") noexcept")
                    || t.contains(") override")
                    || t.contains(") throws ")
                    || t.contains(") -> "));
            if (t.starts_with("public ")
                || t.starts_with("private ")
                || t.starts_with("protected ")
                || t.starts_with("static ")
                || t.starts_with("override ")
                || t.starts_with("virtual ")
                || t.starts_with("async ")
                || t.starts_with("suspend ")
                || t.starts_with("function ")
                || t.starts_with("filter ")
                || t.starts_with("fn ")
                || t.starts_with("pub fn ")
                || t.starts_with("export fn ")
                || t.starts_with("def ")
                || t.starts_with("fun ")
                || t.starts_with("func ")
                || t.starts_with("__global__ ")
                || t.starts_with("__device__ ")
                || t.starts_with("__host__ ")
                || t.starts_with("@compute")
                || t.starts_with("@vertex")
                || t.starts_with("@fragment")
                || t.starts_with("void ")
                || t.starts_with("float")
                || t.starts_with("vec")
                || t.starts_with("int ")
                || t.starts_with("uint ")
                || t.starts_with("bool ")
                || t.starts_with("test ")
                || t.contains("<- function(")
                || t.contains('('))
                && (t.ends_with('{') || t.ends_with(')') || has_allman_tail)
            {

                if t.starts_with("if ")
                    || t.starts_with("if(")
                    || t.starts_with("else ")
                    || t.starts_with("for ")
                    || t.starts_with("for(")
                    || t.starts_with("while ")
                    || t.starts_with("while(")
                    || t.starts_with("switch ")
                    || t.starts_with("switch(")
                    || t.starts_with("catch ")
                    || t.starts_with("catch(")
                    || t.starts_with("foreach ")
                {
                    return None;
                }
                let name = extract_brace_decl_name(t);
                let is_test = name.starts_with("test") || name.starts_with("Test") || t.starts_with("test ");
                return Some(("fn", name, is_test, '{'));
            }
            None
        }
        _ => None,
    }
}

fn match_js_test_block(t: &str) -> Option<(&'static str, String)> {

    if (t.starts_with("it.each(")
        || t.starts_with("test.each(")
        || t.starts_with("it.only.each(")
        || t.starts_with("test.only.each(")
        || t.starts_with("it.skip.each(")
        || t.starts_with("test.skip.each("))
        && !t.ends_with(';')
    {
        return Some((
            "test",
            extract_quoted_arg(t).unwrap_or_else(|| "it.each".to_string()),
        ));
    }

    let has_cb = t.contains("=>") || t.contains("function");
    if !has_cb || !t.ends_with('{') {
        return None;
    }
    let prefixes_describe = ["describe(", "describe.only(", "describe.skip(", "suite("];
    for p in prefixes_describe {
        if t.starts_with(p) {
            return Some((
                "describe",
                extract_quoted_arg(t).unwrap_or_else(|| "suite".to_string()),
            ));
        }
    }
    let prefixes_test = [
        "it(",
        "it.only(",
        "it.skip(",
        "test(",
        "test.only(",
        "test.skip(",
        "bench(",
        "beforeEach(",
        "afterEach(",
        "beforeAll(",
        "afterAll(",
        "before(",
        "after(",
    ];
    for p in prefixes_test {
        if t.starts_with(p) {
            return Some((
                "test",
                extract_quoted_arg(t).unwrap_or_else(|| p.trim_end_matches('(').to_string()),
            ));
        }
    }

    if let Some(dot) = t.find('.') {
        if dot > 0
            && dot <= 12
            && t[..dot]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            let after = &t[dot + 1..];
            if after.starts_with("test(")
                || after.starts_with("only(")
                || after.starts_with("skip(")
            {
                return Some((
                    "test",
                    extract_quoted_arg(t).unwrap_or_else(|| "test".to_string()),
                ));
            }
        }
    }
    None
}

fn extract_last_quoted_arg(t: &str) -> Option<String> {
    if let Some(e) = t.rfind('"') {
        if let Some(s) = t[..e].rfind('"') {
            let val = t[s + 1..e].trim();
            if !val.is_empty() {
                return Some(sanitize_hint(val, 40));
            }
        }
    }
    None
}

fn extract_quoted_arg(t: &str) -> Option<String> {
    let lp = t.find('(')?;
    let rest = &t[lp + 1..];
    for q in ['\'', '"', '`'] {
        if let Some(s) = rest.find(q) {
            if s <= 4 {
                let after = &rest[s + 1..];
                if let Some(e) = after.find(q) {
                    let raw = &after[..e];
                    let clean = sanitize_hint(raw, 32);
                    if !clean.is_empty() {
                        return Some(clean);
                    }
                }
            }
        }
    }
    None
}

fn extract_js_assign_name(t: &str) -> String {
    let before_eq = t.split('=').next().unwrap_or(t).trim();
    let last_tok = before_eq.split_whitespace().last().unwrap_or(before_eq);
    let clean = last_tok
        .trim_start_matches("module.exports.")
        .trim_start_matches("exports.")
        .split(':')
        .next()
        .unwrap_or(last_tok);
    sanitize_hint(clean, 32)
}

fn extract_go_func_name(t: &str) -> String {
    let s = t.strip_prefix("func ").unwrap_or(t).trim_start();
    let after_recv = if s.starts_with('(') {
        if let Some(rp) = s.find(')') {
            s[rp + 1..].trim_start()
        } else {
            s
        }
    } else {
        s
    };
    let name: String = after_recv
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        "func".to_string()
    } else {
        name
    }
}

#[inline]
fn count_char(s: &str, ch: char) -> i32 {
    s.bytes().filter(|&b| b == ch as u8).count() as i32
}

fn count_braces_outside_strings(
    line: &str,
    lang: Lang,
    block_comment_depth: &mut u32,
    in_str: &mut Option<u8>,
    in_raw_hashes: &mut Option<usize>,
) -> (i32, i32) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut opens = 0i32;
    let mut closes = 0i32;
    let mut i = 0;
    let mut last_non_ws: u8 = b';';

    while i < n {
        let b = bytes[i];
        if *block_comment_depth > 0 {
            if lang == Lang::Rust && b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                *block_comment_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                *block_comment_depth = block_comment_depth.saturating_sub(1);
                i += 2;
            } else if lang == Lang::CStyle && b == b'#' && i + 1 < n && bytes[i + 1] == b'>' {
                *block_comment_depth = block_comment_depth.saturating_sub(1);
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(hashes) = *in_raw_hashes {
            if b == b'"' {
                let mut k = 0;
                while k < hashes && i + 1 + k < n && bytes[i + 1 + k] == b'#' {
                    k += 1;
                }
                if k == hashes {
                    *in_raw_hashes = None;
                    i += 1 + hashes;
                    last_non_ws = b'"';
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if let Some(q) = *in_str {
            if b == b'\\' && !(lang == Lang::Go && q == b'`') {
                i += 2;
                continue;
            }
            if b == q {
                *in_str = None;
            }
            i += 1;
            continue;
        }

        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            break;
        }

        if lang == Lang::CStyle && b == b'<' && i + 1 < n && bytes[i + 1] == b'#' {
            *block_comment_depth = 1;
            i += 2;
            continue;
        }

        if lang == Lang::CStyle
            && b == b'#'
            && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t')
        {
            let rest = &bytes[i..];
            let is_c_preproc = rest.starts_with(b"#include")
                || rest.starts_with(b"#define")
                || rest.starts_with(b"#ifdef")
                || rest.starts_with(b"#ifndef")
                || rest.starts_with(b"#if ")
                || rest.starts_with(b"#elif")
                || rest.starts_with(b"#else")
                || rest.starts_with(b"#endif")
                || rest.starts_with(b"#pragma")
                || rest.starts_with(b"#undef")
                || rest.starts_with(b"#version");
            if !is_c_preproc {
                break;
            }
        }
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            *block_comment_depth = 1;
            i += 2;
            continue;
        }

        if lang == Lang::CStyle
            && b == b'R'
            && i + 2 < n
            && bytes[i + 1] == b'"'
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            let d_start = i + 2;
            let mut d_end = d_start;
            while d_end < n && d_end - d_start <= 16 && bytes[d_end] != b'(' && !bytes[d_end].is_ascii_whitespace() {
                d_end += 1;
            }
            if d_end < n && bytes[d_end] == b'(' {
                let delim = &bytes[d_start..d_end];
                let mut k = d_end + 1;
                let mut closed = false;
                while k < n {
                    if bytes[k] == b')'
                        && k + 1 + delim.len() < n
                        && &bytes[k + 1..k + 1 + delim.len()] == delim
                        && bytes[k + 1 + delim.len()] == b'"'
                    {
                        i = k + 2 + delim.len();
                        closed = true;
                        break;
                    }
                    k += 1;
                }
                if closed {
                    last_non_ws = b'"';
                    continue;
                }
            }
        }

        if lang == Lang::CStyle
            && b == b'\''
            && i > 0
            && bytes[i - 1].is_ascii_hexdigit()
            && i + 1 < n
            && bytes[i + 1].is_ascii_hexdigit()
        {
            i += 1;
            continue;
        }

        if lang == Lang::JsTs
            && b == b'\''
            && i > 0
            && bytes[i - 1].is_ascii_alphabetic()
            && i + 1 < n
            && bytes[i + 1].is_ascii_alphabetic()
        {
            i += 1;
            continue;
        }

        if lang == Lang::JsTs
            && b == b'/'
            && matches!(
                last_non_ws,
                b'=' | b'(' | b',' | b':' | b'[' | b'!' | b'&' | b'|' | b'?' | b'{' | b';'
            )
        {
            i += 1;
            let mut in_cc = false;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'[' {
                    in_cc = true;
                } else if bytes[i] == b']' {
                    in_cc = false;
                } else if bytes[i] == b'/' && !in_cc {
                    i += 1;
                    break;
                }
                i += 1;
            }
            last_non_ws = b')';
            continue;
        }

        if lang == Lang::Rust
            && b == b'r'
            && i + 1 < n
            && (bytes[i + 1] == b'#' || bytes[i + 1] == b'"')
        {
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                *in_raw_hashes = Some(hashes);
                i = j + 1;
                last_non_ws = b'"';
                continue;
            }
        }

        if lang == Lang::Rust && b == b'\'' {
            if i + 2 < n && bytes[i + 2] == b'\'' && bytes[i + 1] != b'\\' {
                i += 3;
                last_non_ws = b'\'';
                continue;
            }
            if i + 1 < n && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                let max_j = (i + 12).min(n);
                while j < max_j && bytes[j] != b'\'' {
                    j += 1;
                }
                if j < max_j && bytes[j] == b'\'' {
                    i = j + 1;
                    last_non_ws = b'\'';
                    continue;
                }
            }
            i += 1;
            continue;
        }

        match b {
            b'"' | b'\'' | b'`' => {
                *in_str = Some(b);
                last_non_ws = b;
            }
            b'{' => {
                opens += 1;
                last_non_ws = b'{';
            }
            b'}' => {
                closes += 1;
                last_non_ws = b'}';
            }
            b' ' | b'\t' => {}
            other => {
                last_non_ws = other;
            }
        }
        i += 1;
    }

    if let Some(q) = *in_str {
        let persists = match lang {
            Lang::Rust => q == b'"',
            Lang::JsTs | Lang::Go => q == b'`' || line.trim_end().ends_with('\\'),
            _ => line.trim_end().ends_with('\\'),
        };
        if !persists {
            *in_str = None;
        }
    }
    (opens, closes)
}

fn extract_decl_name(t: &str, prefixes: &[&str]) -> String {
    for p in prefixes {
        if let Some(rest) = t.strip_prefix(p) {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return name;
            }
        }
    }
    "block".to_string()
}

fn extract_brace_decl_name(t: &str) -> String {
    if let Some(lp) = t.find('(') {
        let before = t[..lp].trim_end();
        let name: String = before
            .chars()
            .rev()
            .take_while(|c| {
                c.is_ascii_alphanumeric() || *c == '_' || *c == ':' || *c == '<' || *c == '>'
            })
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if !name.is_empty() {
            return sanitize_hint(&name, 32);
        }
    }
    "block".to_string()
}

fn summarize_folded_span(stripped: &[&str], start: usize, end: usize) -> &'static str {
    let mut imports = 0usize;
    let mut comments = 0usize;
    let mut non_empty = 0usize;
    for &s in &stripped[start..end] {
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        non_empty += 1;
        if is_import_start(t) {
            imports += 1;
        } else if t.starts_with("//")
            || t.starts_with('#')
            || t.starts_with('*')
            || t.starts_with("/*")
            || t.starts_with("\"\"\"")
        {
            comments += 1;
        }
    }
    if non_empty > 0 && imports * 2 >= non_empty {
        "imports"
    } else if non_empty > 0 && comments * 2 >= non_empty {
        "docs/comments"
    } else {
        ""
    }
}

fn compact_symbol_list(names: &[&str], max_show: usize) -> String {
    if names.is_empty() {
        return String::new();
    }

    fn split_stem(s: &str) -> Option<(&str, &str)> {
        let b = s.as_bytes();
        let mut cut = b.len();
        while cut > 0 && b[cut - 1].is_ascii_digit() {
            cut -= 1;
        }
        if cut < b.len() && cut >= 2 {
            Some((&s[..cut], &s[cut..]))
        } else {
            None
        }
    }
    if names.len() >= 3 {
        if let (Some((st0, num0)), Some((st_last, num_last))) =
            (split_stem(names[0]), split_stem(names[names.len() - 1]))
        {
            if st0 == st_last
                && names
                    .iter()
                    .all(|n| split_stem(n).map_or(false, |(st, _)| st == st0))
            {
                return sanitize_summary_detail(&format!("{}{}..{}", st0, num0, num_last), 40);
            }
        }
    }
    let mut out = String::new();
    for (idx, &nm) in names.iter().take(max_show).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&sanitize_hint(nm, 20));
    }
    if names.len() > max_show {
        out.push_str(" +");
        push_usize(&mut out, names.len() - max_show);
    }
    sanitize_summary_detail(&out, 52)
}

fn summarize_structured_span(stripped: &[&str], start: usize, end: usize, lang: Lang) -> String {
    let mut items: Vec<String> = Vec::new();
    match lang {
        Lang::Markdown => {
            let mut total_hdrs = 0usize;
            for i in start..end {
                let t = stripped[i].trim();
                if t.starts_with('#') && !t.starts_with("#!") {
                    let h = t.trim_start_matches('#').trim();
                    let clean = sanitize_hint(h, 22);
                    if !clean.is_empty() {
                        total_hdrs += 1;
                        if items.len() < 3 && !items.contains(&clean) {
                            items.push(clean);
                        }
                    }
                }
            }
            if !items.is_empty() {
                let extra = total_hdrs.saturating_sub(items.len());
                let joined = if extra > 0 {
                    format!("sections: {} +{}", items.join(", "), extra)
                } else {
                    format!("sections: {}", items.join(", "))
                };
                return sanitize_summary_detail(&joined, 64);
            }
        }
        Lang::Json | Lang::YamlToml => {
            let mut min_ind = usize::MAX;
            for &l in &stripped[start..end] {
                let t = l.trim();
                if !t.is_empty() && !t.starts_with('#') && !t.starts_with('}') && !t.starts_with(']') {
                    min_ind = min_ind.min(line_indent(l));
                }
            }
            if min_ind < usize::MAX {
                for &l in &stripped[start..end] {
                    let t = l.trim();
                    if line_indent(l) != min_ind {
                        continue;
                    }
                    let key_opt = if t.starts_with('"') {
                        t[1..].split('"').next()
                    } else if t.starts_with('[') && t.ends_with(']') {
                        Some(t.trim_matches(|c| c == '[' || c == ']'))
                    } else if let Some((k, _)) = t.split_once(':') {
                        Some(k.trim().trim_start_matches("- "))
                    } else {
                        None
                    };
                    if let Some(k) = key_opt {
                        let clean = sanitize_hint(k, 20);
                        if !clean.is_empty() && !items.contains(&clean) {
                            items.push(clean);
                            if items.len() >= 3 {
                                break;
                            }
                        }
                    }
                }
            }
            if !items.is_empty() {
                return sanitize_summary_detail(&format!("keys: {}", items.join(", ")), 64);
            }
        }
        Lang::Xml => {
            for &l in &stripped[start..end] {
                let t = l.trim();
                if t.starts_with('<') && !t.starts_with("</") && !t.starts_with("<!") && !t.starts_with("<?") {
                    let tag = t[1..]
                        .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
                        .next()
                        .unwrap_or("");
                    let clean = sanitize_hint(tag, 18);
                    if !clean.is_empty() && !items.contains(&clean) {
                        items.push(clean);
                        if items.len() >= 3 {
                            break;
                        }
                    }
                }
            }
            if !items.is_empty() {
                return sanitize_summary_detail(&format!("tags: {}", items.join(", ")), 64);
            }
        }
        _ => {}
    }
    String::new()
}

#[allow(clippy::too_many_arguments)]
fn emit_file_with_markers(
    lines: &[&str],
    stripped: &[&str],
    keep: &[bool],
    blocks: &[CodeBlock],
    base_lno: usize,
    gutter_kind: GutterKind,
    lang: Lang,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let est_bytes: usize = lines
        .iter()
        .enumerate()
        .filter(|&(idx, _)| keep[idx])
        .map(|(_, l)| l.len() + 1)
        .sum::<usize>()
        + 512;
    let mut out = String::with_capacity(est_bytes);
    let mut detail = String::with_capacity(72);
    let mut first_out = true;
    let mut i = 0;

    while i < n {
        if keep[i] {
            if !first_out {
                out.push('\n');
            }
            first_out = false;
            out.push_str(lines[i]);
            i += 1;
        } else {
            let start = i;
            while i < n && !keep[i] {
                i += 1;
            }
            let count = i - start;
            let span_bytes: usize = lines[start..i].iter().map(|l| l.len() + 1).sum();
            let omitted_bytes = span_bytes.saturating_sub(1);
            let skip_micro_fold = if lang == Lang::Notebook {
                count < 2 && span_bytes < 200
            } else if lang == Lang::Markdown {
                (count < 2 && span_bytes < 220)
                    || (count < 4 && span_bytes < 240)
                    || span_bytes < 120
            } else if lang == Lang::BuildFile {
                (count < 5 && span_bytes < 4000) || span_bytes < 110
            } else if n <= 350 {
                (count < 5 && span_bytes < 4000)
                    || (count < 7 && span_bytes < 160)
                    || span_bytes < 115
            } else {
                (count < 4 && span_bytes < 4000) || span_bytes < 115
            };
            if skip_micro_fold {
                for &l in &lines[start..i] {
                    if !first_out {
                        out.push('\n');
                    }
                    first_out = false;
                    out.push_str(l);
                }
            } else {
                let wm = session.pending_blob_watermark();
                let saved_nh = session.next_handle;
                let h = session.store_folded_lines(lines, slice_base, start, i);

                let l_s = strip_gutter(lines[start], gutter_kind)
                    .0
                    .unwrap_or_else(|| base_lno.saturating_add(start));
                let l_e = strip_gutter(lines[i - 1], gutter_kind)
                    .0
                    .unwrap_or_else(|| base_lno.saturating_add(i.saturating_sub(1)));

                let covered_blocks: Vec<&CodeBlock> = blocks
                    .iter()
                    .filter(|b| b.start >= start && b.end <= i)
                    .collect();

                detail.clear();
                if covered_blocks.len() >= 2 {
                    let all_tests = covered_blocks.iter().all(|b| b.is_test);
                    let all_schemas = covered_blocks.iter().all(|b| b.kind == "schema");
                    let all_types = covered_blocks
                        .iter()
                        .all(|b| matches!(b.kind, "struct" | "type"));
                    let all_blocks = covered_blocks.iter().all(|b| b.kind == "block");
                    let all_top_fns = covered_blocks.iter().all(|b| {
                        matches!(b.kind, "fn" | "func" | "def")
                            && line_indent(stripped[b.start]) == 0
                    });
                    let kind_lbl = if all_tests {
                        "tests"
                    } else if all_schemas {
                        "schemas"
                    } else if all_types {
                        "types"
                    } else if all_blocks {
                        "blocks"
                    } else if all_top_fns {
                        "functions"
                    } else {
                        "methods"
                    };
                    detail.push('L');
                    push_usize(&mut detail, l_s);
                    detail.push('-');
                    push_usize(&mut detail, l_e);
                    detail.push_str(": ");
                    push_usize(&mut detail, covered_blocks.len());
                    detail.push(' ');
                    detail.push_str(kind_lbl);
                    let names: Vec<&str> = covered_blocks.iter().map(|b| b.name.as_str()).collect();
                    let sym_list = compact_symbol_list(&names, 3);
                    if !sym_list.is_empty() && (!all_tests || sym_list.contains("..")) {
                        detail.push_str(": ");
                        detail.push_str(&sym_list);
                    }
                } else if covered_blocks.len() == 1
                    && !(covered_blocks[0].sig_end == start || covered_blocks[0].start + 1 == start)
                {
                    let b = covered_blocks[0];
                    detail.push('L');
                    push_usize(&mut detail, l_s);
                    detail.push('-');
                    push_usize(&mut detail, l_e);
                    detail.push_str(": ");
                    detail.push_str(b.kind);
                    detail.push(' ');
                    detail.push_str(&sanitize_hint(&b.name, 24));
                } else if blocks.iter().any(|b| {
                    (b.sig_end == start || b.start + 1 == start) && b.end <= i && i <= b.end + 2
                }) {

                } else {
                    let struct_cue = summarize_structured_span(stripped, start, i, lang);
                    if !struct_cue.is_empty() {
                        detail.push('L');
                        push_usize(&mut detail, l_s);
                        detail.push('-');
                        push_usize(&mut detail, l_e);
                        detail.push_str(": ");
                        detail.push_str(&struct_cue);
                    } else {
                        let cue = summarize_folded_span(stripped, start, i);
                        if cue.is_empty() {
                            detail.push('L');
                            push_usize(&mut detail, l_s);
                            detail.push('-');
                            push_usize(&mut detail, l_e);
                        } else {
                            detail.push_str(cue);
                        }
                    }
                }

                let clean_detail = sanitize_summary_detail(&detail, 72);
                let marker = format_marker(&h, count, &clean_detail);
                let chosen = if marker.len() + 12 <= omitted_bytes {
                    Some(marker)
                } else {
                    let bare = format_marker(&h, count, "");
                    if bare.len() < omitted_bytes {
                        Some(bare)
                    } else {
                        None
                    }
                };

                if let Some(m) = chosen {
                    if !first_out {
                        out.push('\n');
                    }
                    first_out = false;
                    out.push_str(&m);
                } else {

                    session.truncate_pending_blobs(wm, saved_nh);
                    for &l in &lines[start..i] {
                        if !first_out {
                            out.push('\n');
                        }
                        first_out = false;
                        out.push_str(l);
                    }
                }
            }
        }
    }
    out
}

#[inline]
fn line_is_focused_with_query(
    line: &str,
    i: usize,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    score_thresh: f32,
) -> bool {
    if !doc_focus.is_empty() {
        let h = doc_focus.score_text(line);
        if h.has_rare_exact_t3 || h.has_rare_t2_or_t3 || h.score >= score_thresh {
            return true;
        }
    }
    if let Some(qs) = qscores {
        if qs.has_rich_query && qs.query_found_count > 0 {
            if qs.sole_witness[i] >= 0.9
                || qs.bm25_norm[i] >= 0.60
                || qs.sub_bm25_norm[i] >= 0.70
                || qs.exact_case_hit[i] >= 0.5
            {
                return true;
            }
        }
    }
    false
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fold_lockfile(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![false; n];
    for i in 0..n {
        if i < 10 || i + 4 >= n {
            keep[i] = true;
            continue;
        }
        let t = stripped[i].trim();
        if is_lockfile_meta_line(t) {
            continue;
        }
        if line_is_focused_with_query(t, i, doc_focus, qscores, 3.0) {
            keep[i] = true;
            for k in (i + 1)..(i + 3).min(n) {
                let kt = stripped[k].trim();
                if kt.starts_with("\"version\":")
                    || kt.starts_with("\"resolved\":")
                    || kt.starts_with("version =")
                {
                    keep[k] = true;
                }
            }
        }
    }
    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Lockfile,
        session,
        slice_base,
    )
}

fn is_lockfile_meta_line(t: &str) -> bool {
    t.starts_with("\"integrity\":")
        || t.starts_with("\"resolved\":")
        || t.starts_with("\"version\":")
        || t.starts_with("\"license\":")
        || t.starts_with("\"dev\":")
        || t.starts_with("\"optional\":")
        || t.starts_with("\"engines\":")
        || t.starts_with("\"funding\":")
        || t.starts_with("\"peer\":")
        || t.starts_with("\"hasInstallScript\":")
        || t.starts_with("checksum =")
        || t.starts_with("source =")
        || t.starts_with("integrity ")
        || t.starts_with("resolved ")
}

#[allow(clippy::too_many_arguments)]
fn fold_json(
    lines: &[&str],
    stripped: &[&str],
    path: Option<&str>,
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    model: &SalienceModel,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let low_p = path.unwrap_or("").to_ascii_lowercase();
    let is_config_json = low_p.ends_with("package.json")
        || low_p.ends_with("tsconfig.json")
        || low_p.ends_with("composer.json")
        || low_p.ends_with("manifest.json");
    if is_config_json && n <= 120 {
        return lines.join("\n");
    }
    if n <= 40 {
        return lines.join("\n");
    }

    let first_non_empty = stripped.iter().find(|l| !l.trim().is_empty()).map(|l| l.trim()).unwrap_or("");
    let is_pretty_obj = first_non_empty == "{";

    if is_pretty_obj && gutter_kind == GutterKind::None {
        let pins = compute_safety_pins(stripped, PinMode::Code);
        if let Some(folded_har) =
            crate::log_cluster::try_compress_har_json(lines, &pins, doc_focus, qscores, session)
        {
            return folded_har;
        }
    }

    if is_pretty_obj && n >= 120 {
        if let Some(folded_oa) = try_fold_openapi_ref_graph(
            lines,
            stripped,
            true,
            base_lno,
            gutter_kind,
            doc_focus,
            qscores,
            session,
            slice_base,
        ) {
            return folded_oa;
        }
    }

    if is_pretty_obj || first_non_empty == "[" {
        let pins = compute_safety_pins(stripped, PinMode::Code);
        if let Some(folded_arr) = crate::log_cluster::try_compress_json_array_with_stripped(
            lines,
            stripped,
            &pins,
            doc_focus,
            qscores,
            false,
            session,
        ) {
            return folded_arr;
        }
    }

    if is_pretty_obj {
        let mut depth1_indent = usize::MAX;
        for &l in stripped.iter().take(120) {
            let t = l.trim();
            if t.starts_with('"') && t.contains("\":") {
                let ind = line_indent(l);
                if ind > 0 && ind < depth1_indent {
                    depth1_indent = ind;
                }
            }
        }
        if depth1_indent < usize::MAX {
            let pins = compute_safety_pins(stripped, PinMode::Code);
            let headers = compute_block_headers(stripped);
            let mut keep = vec![false; n];
            for i in 0..n {
                let ind = line_indent(stripped[i]);
                let t = stripped[i].trim();
                let is_depth1_key = ind == depth1_indent && t.starts_with('"') && t.contains("\":");
                let is_root_brace = ind == 0 && (t == "{" || t == "}" || t == "[" || t == "]");
                let is_focus = line_is_focused_with_query(stripped[i], i, doc_focus, qscores, 3.0);
                if i < 6 || i + 3 >= n || is_root_brace || is_depth1_key || pins[i] || is_focus {
                    keep[i] = true;
                    if is_focus {

                        let mut h = headers[i];
                        let mut steps = 0usize;
                        while h >= 0 && steps < 4 {
                            let hu = h as usize;
                            keep[hu] = true;
                            h = headers[hu];
                            steps += 1;
                        }

                        let block_start = if t.ends_with('{') || t.ends_with('[') {
                            i
                        } else if headers[i] >= 0 && line_indent(stripped[headers[i] as usize]) >= depth1_indent {
                            headers[i] as usize
                        } else {
                            i
                        };
                        let bs_t = stripped[block_start].trim();
                        if bs_t.ends_with('{') || bs_t.ends_with('[') {
                            let base_ind = line_indent(stripped[block_start]);
                            let mut k = block_start;
                            while k < n && k < block_start + 80 {
                                keep[k] = true;
                                if k > block_start {
                                    let kt = stripped[k].trim();
                                    let kind_ind = line_indent(stripped[k]);
                                    if kind_ind <= base_ind && (kt.starts_with('}') || kt.starts_with(']')) {
                                        break;
                                    }
                                }
                                k += 1;
                            }
                        } else {
                            let lo = i.saturating_sub(2);
                            let hi = (i + 4).min(n);
                            for k in &mut keep[lo..hi] {
                                *k = true;
                            }
                        }
                    }
                }
            }

            let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
            let any_focus_line = (0..n).any(|k| line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 3.0));
            if has_rich_q && any_focus_line && n > 60 {
                let mut key_starts: Vec<usize> = Vec::new();
                for i in 0..n {
                    let t = stripped[i].trim();
                    if line_indent(stripped[i]) == depth1_indent && t.starts_with('"') && t.contains("\":") {
                        key_starts.push(i);
                    }
                }

                if key_starts.len() >= 12 && n <= key_starts.len() * 11 {
                    let mut end_idx = n;
                    while end_idx > 0 && stripped[end_idx - 1].trim().is_empty() {
                        end_idx -= 1;
                    }
                    if end_idx > 0 && stripped[end_idx - 1].trim() == "}" {
                        end_idx -= 1;
                    }
                    key_starts.push(end_idx);
                    let mut sec_unfocused: Vec<(usize, usize, bool)> = Vec::with_capacity(key_starts.len());
                    for (sidx, w) in key_starts.windows(2).enumerate() {
                        let (s, e) = (w[0], w[1]);
                        let is_edge = sidx < 1 || sidx + 2 >= key_starts.len();
                        let has_important = is_edge
                            || (s..e).any(|k| {
                                pins[k]
                                    || line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 2.5)
                            });
                        sec_unfocused.push((s, e, !has_important));
                    }
                    let mut idx = 0usize;
                    while idx < sec_unfocused.len() {
                        if sec_unfocused[idx].2 {
                            let rs = idx;
                            while idx < sec_unfocused.len() && sec_unfocused[idx].2 {
                                idx += 1;
                            }
                            if idx - rs >= 3 {
                                let fold_s = sec_unfocused[rs].0;
                                let fold_e = sec_unfocused[idx - 1].1;
                                for k in &mut keep[fold_s..fold_e] {
                                    *k = false;
                                }
                            }
                        } else {
                            idx += 1;
                        }
                    }
                }
            }
            return emit_file_with_markers(
                lines,
                stripped,
                &keep,
                &[],
                base_lno,
                gutter_kind,
                Lang::Json,
                session,
                slice_base,
            );
        }
    }

    let mut pins = compute_safety_pins(stripped, PinMode::Code);
    for i in 0..n {
        if line_is_focused_with_query(stripped[i], i, doc_focus, qscores, 3.5) {
            pins[i] = true;
        }
    }
    crate::log_cluster::compress_generic_lines_with_stripped(
        lines,
        stripped,
        &pins,
        session,
        model,
        0,
        qscores,
    )
}

#[allow(clippy::too_many_arguments)]
fn fold_buildfile(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![false; n];
    let safety_pins = compute_safety_pins(stripped, PinMode::Code);
    let from_count = stripped
        .iter()
        .filter(|l| l.trim_start().starts_with("FROM "))
        .count();
    let is_dockerfile = from_count >= 1;

    for i in 0..n {
        let s = stripped[i];
        let t = s.trim();
        let ind = line_indent(s);
        let is_make_target = ind == 0
            && !t.is_empty()
            && !t.starts_with('#')
            && !t.starts_with('.')
            && t.contains(':')
            && !t.contains(":=")
            && !t.contains("?=");
        let is_docker_hdr = ind == 0
            && (t.starts_with("FROM ")
                || t.starts_with("ARG ")
                || t.starts_with("WORKDIR ")
                || t.starts_with("ENTRYPOINT ")
                || t.starts_with("CMD ")
                || t.starts_with("EXPOSE ")
                || t.starts_with("COPY --from="));
        let is_focus = line_is_focused_with_query(s, i, doc_focus, qscores, 2.5);
        if i < 4 || i + 2 >= n || is_make_target || is_docker_hdr || safety_pins[i] || is_focus {
            keep[i] = true;
            if is_focus {
                if is_dockerfile {
                    if from_count >= 2 {

                        let mut st = i;
                        while st > 0 && !stripped[st].trim_start().starts_with("FROM ") && i - st < 60 {
                            st -= 1;
                        }
                        let mut en = i + 1;
                        while en < n && !stripped[en].trim_start().starts_with("FROM ") && en - st < 25 {
                            en += 1;
                        }
                        if en - st <= 18 {
                            for k in &mut keep[st..en] {
                                *k = true;
                            }
                        } else {
                            keep[st] = true;
                            let lo = i.saturating_sub(2);
                            let mut hi = (i + 3).min(n);
                            let mut k = i;
                            while k < n && stripped[k].trim_end().ends_with('\\') && k < i + 24 {
                                k += 1;
                                hi = (k + 1).min(n);
                            }
                            for flag in &mut keep[lo..hi] {
                                *flag = true;
                            }
                        }
                    } else {

                        let lo = i.saturating_sub(2);
                        let mut hi = (i + 3).min(n);
                        let mut k = i;
                        while k < n && stripped[k].trim_end().ends_with('\\') && k < i + 24 {
                            k += 1;
                            hi = (k + 1).min(n);
                        }
                        for flag in &mut keep[lo..hi] {
                            *flag = true;
                        }
                    }
                } else {

                    let mut st = i;
                    while st > 0 && (stripped[st].starts_with('\t') || line_indent(stripped[st]) > 0) && i - st < 40 {
                        st -= 1;
                    }
                    keep[st] = true;
                    let mut k = st + 1;
                    while k < n && k < st + 80 {
                        let ks = stripped[k];
                        let kt = ks.trim();
                        if !kt.is_empty() && !ks.starts_with('\t') && line_indent(ks) == 0 {
                            break;
                        }
                        keep[k] = true;
                        k += 1;
                    }
                }
            }
        }
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let any_focus = (0..n).any(|k| line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 2.5));
    if is_dockerfile && from_count >= 8 && has_rich_q && any_focus && n > 60 {
        let mut sec_starts: Vec<usize> = Vec::new();
        for i in 0..n {
            let s = stripped[i];
            let t = s.trim();
            if line_indent(s) == 0 && t.starts_with("FROM ") {
                sec_starts.push(i);
            }
        }
        if sec_starts.len() >= 8 {
            sec_starts.push(n);
            let mut sec_unfocused: Vec<(usize, usize, bool)> = Vec::with_capacity(sec_starts.len());
            for (sidx, w) in sec_starts.windows(2).enumerate() {
                let (s, e) = (w[0], w[1]);
                let is_edge = sidx < 1 || sidx + 2 >= sec_starts.len();
                let has_imp = is_edge
                    || (s..e).any(|k| {
                        safety_pins[k]
                            || line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 2.5)
                    });
                sec_unfocused.push((s, e, !has_imp));
            }
            let mut idx = 0usize;
            while idx < sec_unfocused.len() {
                if sec_unfocused[idx].2 {
                    let rs = idx;
                    while idx < sec_unfocused.len() && sec_unfocused[idx].2 {
                        idx += 1;
                    }
                    if idx - rs >= 3 {
                        let fs = sec_unfocused[rs].0;
                        let fe = sec_unfocused[idx - 1].1;
                        for k in &mut keep[fs..fe] {
                            *k = false;
                        }
                    }
                } else {
                    idx += 1;
                }
            }
        }
    }

    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::BuildFile,
        session,
        slice_base,
    )
}

fn is_yaml_depth1_section_key(t: &str) -> bool {
    if t.is_empty() || t.starts_with('#') || t.starts_with('-') {
        return false;
    }
    if let Some((key, rest)) = t.split_once(':') {
        let k = key.trim().trim_matches(|c| c == '"' || c == '\'');
        let r = rest.trim();
        !k.is_empty()
            && !k.contains(' ')
            && k.len() <= 80
            && (r.is_empty() || r.starts_with('#'))
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_structured_data(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();

    if n >= 120 {
        if let Some(folded_oa) = try_fold_openapi_ref_graph(
            lines,
            stripped,
            false,
            base_lno,
            gutter_kind,
            doc_focus,
            qscores,
            session,
            slice_base,
        ) {
            return folded_oa;
        }
    }
    let mut keep = vec![false; n];
    let safety_pins = compute_safety_pins(stripped, PinMode::Code);
    let headers = compute_block_headers(stripped);

    let is_toml = stripped
        .iter()
        .take(60)
        .filter(|l| {
            let t = l.trim();
            t.starts_with('[') && t.ends_with(']') && !t.starts_with("[[")
        })
        .count()
        >= 2;

    let mut depth1_indent = usize::MAX;
    for &l in stripped.iter().take(200) {
        let ind = line_indent(l);
        if ind > 0 && ind <= 4 && is_yaml_depth1_section_key(l.trim()) && ind < depth1_indent {
            depth1_indent = ind;
        }
    }

    let mut k8s_noise = vec![false; n];
    let mut i_k = 0usize;
    while i_k < n {
        let t = stripped[i_k].trim();
        let ind = line_indent(stripped[i_k]);
        if t == "managedFields:"
            || t.starts_with("managedFields:")
            || t.starts_with("kubectl.kubernetes.io/last-applied-configuration:")
        {
            let s = i_k;
            i_k += 1;
            while i_k < n {
                let nt = stripped[i_k].trim();
                if !nt.is_empty() && line_indent(stripped[i_k]) <= ind {
                    break;
                }
                i_k += 1;
            }
            let has_focus = (s..i_k).any(|k| line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 3.0));
            if !has_focus && i_k >= s + 4 {
                for flag in &mut k8s_noise[s..i_k] {
                    *flag = true;
                }
            }
            continue;
        }
        i_k += 1;
    }

    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let any_focus_line = (0..n).any(|k| !k8s_noise[k] && line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 3.0));
    let prune_unfocused_depth1 = n > 200 && has_rich_q && any_focus_line;

    let mut in_metadata = false;
    for i in 0..n {
        if k8s_noise[i] {
            continue;
        }
        let indent = line_indent(stripped[i]);
        let t = stripped[i].trim();
        if indent == 0 {
            in_metadata = t == "metadata:" || t.starts_with("metadata:");
        }
        let is_top_key = indent == 0 && (t == "---" || t.contains(':') || t.starts_with('['));
        let is_depth1_key = !prune_unfocused_depth1 && indent == depth1_indent && is_yaml_depth1_section_key(t);
        let is_k8s_meta = in_metadata
            && indent > 0
            && indent <= 4
            && (t.starts_with("name:") || t.starts_with("namespace:"));
        let is_k8s_alert = t.contains("CrashLoopBackOff")
            || t.contains("OOMKilled")
            || t.contains("ImagePullBackOff")
            || t.contains("ErrImagePull")
            || t.contains("Evicted")
            || t.contains("Ready: False")
            || t.contains("ready: false")
            || (t.starts_with("restartCount:") && !t.ends_with(" 0"));
        let is_focus = line_is_focused_with_query(stripped[i], i, doc_focus, qscores, 3.0);
        if i < 6
            || i + 3 >= n
            || is_top_key
            || is_depth1_key
            || is_k8s_meta
            || is_k8s_alert
            || safety_pins[i]
            || is_focus
        {
            keep[i] = true;
            if is_focus {

                let mut h = headers[i];
                let mut steps = 0usize;
                while h >= 0 && steps < 4 {
                    let hu = h as usize;
                    keep[hu] = true;
                    h = headers[hu];
                    steps += 1;
                }
                if is_toml {

                    let mut st = i;
                    while st > 0 && !stripped[st].trim().starts_with('[') && i - st < 40 {
                        st -= 1;
                    }
                    let mut en = i + 1;
                    while en < n && !stripped[en].trim().starts_with('[') && en - st < 60 {
                        en += 1;
                    }
                    for k in &mut keep[st..en] {
                        *k = true;
                    }
                } else {

                    let is_hdr_hit = is_yaml_depth1_section_key(t) || (indent == 0 && t.ends_with(':'));
                    let blk_start = if is_hdr_hit {
                        i
                    } else if headers[i] >= 0 && line_indent(stripped[headers[i] as usize]) > 0 {
                        headers[i] as usize
                    } else {
                        i
                    };
                    let max_blk = if is_hdr_hit || !has_rich_q { 64 } else { 28 };
                    let base_ind = line_indent(stripped[blk_start]);
                    keep[blk_start] = true;
                    let mut k = blk_start + 1;
                    while k < n && k < blk_start + max_blk {
                        let kt = stripped[k].trim();
                        if !kt.is_empty() && line_indent(stripped[k]) <= base_ind {
                            break;
                        }
                        if !k8s_noise[k] {
                            keep[k] = true;
                        }
                        k += 1;
                    }
                }
            }
        }
    }

    if has_rich_q && any_focus_line && n > 60 {
        let mut top_starts: Vec<usize> = Vec::new();
        for i in 0..n {
            if k8s_noise[i] {
                continue;
            }
            let t = stripped[i].trim();
            if line_indent(stripped[i]) == 0
                && !t.is_empty()
                && !t.starts_with('#')
                && (t.contains(':') || t.starts_with('['))
            {
                top_starts.push(i);
            }
        }

        if top_starts.len() >= 12 && n <= top_starts.len() * 11 {
            top_starts.push(n);
            let mut sec_unfocused: Vec<(usize, usize, bool)> = Vec::with_capacity(top_starts.len());
            for (sidx, w) in top_starts.windows(2).enumerate() {
                let (s, e) = (w[0], w[1]);
                let is_edge = sidx < 2 || sidx + 2 >= top_starts.len();
                let has_important = is_edge
                    || (s..e).any(|k| {
                        safety_pins[k]
                            || line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 2.5)
                    });
                sec_unfocused.push((s, e, !has_important));
            }
            let mut idx = 0usize;
            while idx < sec_unfocused.len() {
                if sec_unfocused[idx].2 {
                    let rs = idx;
                    while idx < sec_unfocused.len() && sec_unfocused[idx].2 {
                        idx += 1;
                    }
                    if idx - rs >= 3 {
                        let fold_s = sec_unfocused[rs].0;
                        let fold_e = sec_unfocused[idx - 1].1;
                        for k in &mut keep[fold_s..fold_e] {
                            *k = false;
                        }
                    }
                } else {
                    idx += 1;
                }
            }
        }
    }

    if !is_toml && n >= 48 {
        coalesce_yaml_template_siblings(stripped, &safety_pins, doc_focus, qscores, &mut keep);
    }
    if n >= 40 {
        coalesce_toml_array_tables(stripped, &safety_pins, doc_focus, qscores, &mut keep);
    }

    if !is_toml {
        let kept_lines: Vec<usize> = (0..n)
            .filter(|&i| {
                keep[i]
                    && !k8s_noise[i]
                    && !stripped[i].trim().is_empty()
                    && !stripped[i].trim().starts_with('#')
            })
            .collect();
        for i in kept_lines {
            let mut h = headers[i];
            let mut steps = 0usize;
            while h >= 0 && steps < 6 {
                let hu = h as usize;
                if !k8s_noise[hu] {
                    keep[hu] = true;
                }
                h = headers[hu];
                steps += 1;
            }
        }
    }

    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::YamlToml,
        session,
        slice_base,
    )
}

fn is_k8s_alert_line(t: &str) -> bool {
    t.contains("CrashLoopBackOff")
        || t.contains("OOMKilled")
        || t.contains("ImagePullBackOff")
        || t.contains("ErrImagePull")
        || t.contains("Evicted")
        || t.contains("Ready: False")
        || t.contains("ready: false")
        || (t.starts_with("restartCount:") && !t.ends_with(" 0"))
}

fn coalesce_yaml_template_siblings(
    stripped: &[&str],
    safety_pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    keep: &mut [bool],
) {
    let n = stripped.len();

    let mut seq_indents: Vec<usize> = Vec::new();
    for &l in stripped {
        let t = l.trim();
        if t.starts_with("- ") || t == "-" {
            let ind = line_indent(l);
            if !seq_indents.contains(&ind) {
                seq_indents.push(ind);
            }
        }
    }
    seq_indents.sort_unstable();

    let mut outer_folded = vec![false; n];

    for &target_ind in &seq_indents {
        let mut i = 0usize;
        while i < n {
            if outer_folded[i] {
                i += 1;
                continue;
            }
            let t = stripped[i].trim();
            if !(line_indent(stripped[i]) == target_ind && (t.starts_with("- ") || t == "-")) {
                i += 1;
                continue;
            }

            let mut items: Vec<(usize, usize, u64)> = Vec::new();
            let mut cur = i;
            while cur < n {
                if outer_folded[cur] {
                    break;
                }
                let ct = stripped[cur].trim();
                if ct.is_empty() || ct.starts_with('#') {
                    cur += 1;
                    continue;
                }
                let cind = line_indent(stripped[cur]);
                if cind < target_ind {
                    break;
                }
                if cind == target_ind && (ct.starts_with("- ") || ct == "-") {
                    let s = cur;
                    cur += 1;
                    while cur < n {
                        let nt = stripped[cur].trim();
                        if !nt.is_empty() && !nt.starts_with('#') && line_indent(stripped[cur]) <= target_ind {
                            break;
                        }
                        cur += 1;
                    }
                    let mut e = cur;
                    while e > s + 1 && stripped[e - 1].trim().is_empty() {
                        e -= 1;
                    }
                    let mut h: u64 = 0xcbf29ce484222325;
                    for li in s..e {
                        let lt = stripped[li].trim();
                        if lt.is_empty() || lt.starts_with('#') {
                            continue;
                        }
                        h ^= (line_indent(stripped[li]) as u64).wrapping_mul(0x9e37_79b9);
                        digit_collapse_hash_into(&mut h, lt);
                        h ^= 0xff;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    items.push((s, e, h));
                } else {
                    break;
                }
            }
            i = cur.max(i + 1);

            if items.len() < 3 {
                continue;
            }
            let mut counts: FastU64Map<usize> = FastU64Map::default();
            let mut line_sums: FastU64Map<usize> = FastU64Map::default();
            for &(s, e, h) in &items {
                *counts.entry(h).or_insert(0) += 1;
                *line_sums.entry(h).or_insert(0) += e.saturating_sub(s);
            }
            let mut kept_exemplar: FastU64Map<bool> = FastU64Map::default();
            for &(s, e, h) in &items {
                if outer_folded[s] {
                    continue;
                }
                let cnt = *counts.get(&h).unwrap_or(&0);
                let avg_h_lines = *line_sums.get(&h).unwrap_or(&0) / cnt.max(1);
                let min_cnt = if avg_h_lines >= 8 { 3 } else { 6 };
                if cnt < min_cnt {
                    continue;
                }
                let has_imp = (s..e).any(|k| {
                    let kt = stripped[k].trim();
                    let rare_df = !doc_focus.is_empty() && doc_focus.score_text(stripped[k]).has_rare_exact_t3;
                    let sole_q = qscores.map_or(false, |qs| {
                        qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[k] >= 0.75
                    });
                    safety_pins[k] || is_k8s_alert_line(kt) || rare_df || sole_q
                });
                if has_imp {
                    continue;
                }
                let ex = kept_exemplar.entry(h).or_insert(false);
                if !*ex {

                    *ex = true;
                    for k in &mut keep[s..e] {
                        *k = true;
                    }
                } else {
                    for k in s..e {
                        keep[k] = false;
                        outer_folded[k] = true;
                    }
                }
            }
        }
    }

    let mut i = 0usize;
    while i < n {
        if outer_folded[i] {
            i += 1;
            continue;
        }
        let ind = line_indent(stripped[i]);
        let is_num_kv = |line: &str, expected_ind: usize| -> Option<u64> {
            let lt = line.trim();
            if lt.is_empty() || lt.starts_with('#') || lt.starts_with("- ") || line_indent(line) != expected_ind {
                return None;
            }
            let (k, v) = lt.split_once(": ")?;
            if v.trim().is_empty() || !k.bytes().any(|b| b.is_ascii_digit()) {
                return None;
            }
            Some(digit_collapse_line_hash(lt))
        };
        if ind > 0 {
            if let Some(h0) = is_num_kv(stripped[i], ind) {
                let s = i;
                i += 1;
                while i < n && !outer_folded[i] && is_num_kv(stripped[i], ind) == Some(h0) {
                    i += 1;
                }
                let e = i;
                if e >= s + 8 {
                    for k in (s + 1)..(e - 1) {
                        let kt = stripped[k].trim();
                        let rare_df = !doc_focus.is_empty() && doc_focus.score_text(stripped[k]).has_rare_exact_t3;
                        let q_hit = qscores.map_or(false, |qs| {
                            qs.has_rich_query
                                && qs.query_found_count > 0
                                && (qs.sole_witness[k] >= 0.50 || qs.bm25_norm[k] >= 0.45)
                        });
                        if !safety_pins[k] && !is_k8s_alert_line(kt) && !rare_df && !q_hit {
                            keep[k] = false;
                        }
                    }
                }
                continue;
            }
        }
        i += 1;
    }
}

fn coalesce_toml_array_tables(
    stripped: &[&str],
    safety_pins: &[bool],
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    keep: &mut [bool],
) {
    let n = stripped.len();
    let mut blocks: Vec<(usize, usize, u64)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();
        if line_indent(stripped[i]) == 0 && t.starts_with("[[") && t.ends_with("]]") {
            let s = i;
            i += 1;
            while i < n {
                let nt = stripped[i].trim();
                if line_indent(stripped[i]) == 0 && nt.starts_with('[') && nt.ends_with(']') {
                    break;
                }
                i += 1;
            }
            let mut e = i;
            while e > s + 1 && stripped[e - 1].trim().is_empty() {
                e -= 1;
            }
            let mut h: u64 = 0xcbf29ce484222325;
            for li in s..e {
                let lt = stripped[li].trim();
                if lt.is_empty() || lt.starts_with('#') {
                    continue;
                }
                digit_collapse_hash_into(&mut h, lt);
                h ^= 0xff;
                h = h.wrapping_mul(0x100000001b3);
            }
            blocks.push((s, e, h));
        } else {
            i += 1;
        }
    }
    if blocks.len() < 3 {
        return;
    }
    let mut counts: FastU64Map<usize> = FastU64Map::default();
    let mut line_sums: FastU64Map<usize> = FastU64Map::default();
    for &(s, e, h) in &blocks {
        *counts.entry(h).or_insert(0) += 1;
        *line_sums.entry(h).or_insert(0) += e.saturating_sub(s);
    }
    let mut kept_ex: FastU64Map<bool> = FastU64Map::default();
    for &(s, e, h) in &blocks {
        let cnt = *counts.get(&h).unwrap_or(&0);
        let avg_len = *line_sums.get(&h).unwrap_or(&0) / cnt.max(1);
        let min_cnt = if avg_len >= 8 { 3 } else { 6 };
        if cnt < min_cnt {
            continue;
        }
        let has_imp = (s..e).any(|k| {
            let rare_df = !doc_focus.is_empty() && doc_focus.score_text(stripped[k]).has_rare_exact_t3;
            let sole_q = qscores.map_or(false, |qs| {
                qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[k] >= 0.75
            });
            safety_pins[k] || rare_df || sole_q
        });
        if has_imp {
            continue;
        }
        let ex = kept_ex.entry(h).or_insert(false);
        if !*ex {
            *ex = true;
            for k in &mut keep[s..e] {
                *k = true;
            }
        } else {
            for k in &mut keep[s..e] {
                *k = false;
            }
        }
    }
}

fn fold_embedded_script_region(
    stripped: &[&str],
    start: usize,
    end: usize,
    keep: &mut [bool],
    safety_pins: &[bool],
    doc_focus: &DocFocus,
) {
    if end <= start + 12 {
        return;
    }
    let inner_start = start + 1;
    let inner_end = end.saturating_sub(1);
    if inner_end <= inner_start + 8 {
        return;
    }
    let slice = &stripped[inner_start..inner_end];
    let hits: Vec<LineFocusHit> = slice.iter().map(|l| doc_focus.score_text(l)).collect();
    let blocks = parse_brace_blocks(slice, Lang::JsTs, &hits);
    if !blocks.is_empty() {
        for blk in &blocks {
            if !blk.foldable {
                continue;
            }
            let has_focus = (blk.start..blk.end).any(|r| {
                let abs_i = inner_start + r;
                safety_pins[abs_i]
                    || hits[r].has_rare_exact_t3
                    || hits[r].has_rare_t2_or_t3
                    || hits[r].score >= 2.5
            });
            if !has_focus {
                for r in blk.sig_end..blk.end {
                    let abs_i = inner_start + r;
                    if !safety_pins[abs_i] {
                        keep[abs_i] = false;
                    }
                }
            }
        }
    } else if inner_end - inner_start >= 24 {

        for abs_i in (inner_start + 4)..(inner_end.saturating_sub(3)) {
            let t = stripped[abs_i].trim();
            let h = doc_focus.score_text(t);
            let is_decl = t.starts_with("import ")
                || t.starts_with("export ")
                || t.starts_with("const ")
                || t.starts_with("let ")
                || t.starts_with("function ")
                || t.starts_with("async function ")
                || t.starts_with("interface ")
                || t.starts_with("type ");
            if !is_decl && !safety_pins[abs_i] && !h.has_rare_exact_t3 && h.score < 2.5 {
                keep[abs_i] = false;
            }
        }
    }
}

fn is_html_anomaly_line(t: &str) -> bool {
    let up = t.to_ascii_uppercase();
    if up.contains("CRITICAL")
        || up.contains("DEGRADED")
        || up.contains("OUTAGE")
        || up.contains("BREACH")
        || up.contains("UNHEALTHY")
        || up.contains("ALERT")
        || up.contains("INCIDENT")
        || up.contains("FAIL")
        || up.contains("ERROR")
        || up.contains("CRASHLOOP")
        || up.contains("OOMKILLED")
        || up.contains("STATUS-CRIT")
        || up.contains("STATUS-ERR")
        || up.contains("BADGE-DANGER")
    {
        return true;
    }

    let bytes = t.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let s = i;
            let mut has_dot = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !has_dot)) {
                if bytes[i] == b'.' {
                    has_dot = true;
                }
                i += 1;
            }
            if let Ok(val) = t[s..i].parse::<f64>() {
                let rest = t[i..].trim_start();
                if (rest.starts_with("ms") || rest.starts_with("MS")) && val >= 1000.0 {
                    return true;
                }
                if rest.starts_with('%') && val >= 15.0 && val <= 100.0 && (t.contains("<td") || t.contains("err")) {

                    if val < 90.0 {
                        return true;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn pin_enclosing_html_block(
    stripped: &[&str],
    start: usize,
    span_len: usize,
    anchor_r: usize,
    pin_r: &mut [bool],
) {
    let li = start + anchor_r;
    let t = stripped[li].trim();
    let lt = t.to_ascii_lowercase();

    fn open_tag_from(low: &str) -> Option<&str> {
        if !low.starts_with('<') || low.starts_with("</") || low.starts_with("<!") {
            return None;
        }
        let tag = low[1..]
            .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .next()?;
        if matches!(
            tag,
            "tr" | "section" | "article" | "div" | "form" | "li" | "ul" | "ol" | "table" | "tbody" | "card" | "main" | "aside" | "dialog"
        ) {
            Some(tag)
        } else {
            None
        }
    }

    let mut blk_r = anchor_r;
    let mut blk_tag = open_tag_from(&lt).map(|s| s.to_string());
    if blk_tag.is_none() || !matches!(blk_tag.as_deref(), Some("tr" | "section" | "article" | "div" | "form" | "li")) {
        let anchor_ind = line_indent(stripped[li]);
        let mut b = anchor_r;
        while b > 0 && anchor_r - b < 24 {
            b -= 1;
            let bt = stripped[start + b].trim().to_ascii_lowercase();
            let bi = line_indent(stripped[start + b]);
            if bi < anchor_ind {
                if let Some(tg) = open_tag_from(&bt) {
                    let close_tok = format!("</{}", tg);
                    if !bt.contains(&close_tok) {
                        blk_r = b;
                        blk_tag = Some(tg.to_string());
                        break;
                    }
                }
            }
        }
    }

    if let Some(tag) = blk_tag {
        let open_pat = format!("<{}", tag);
        let close_pat = format!("</{}", tag);
        let mut depth = 0i32;
        let mut k = blk_r;
        while k < span_len && k < blk_r + 80 {
            pin_r[k] = true;
            let kl = stripped[start + k].trim().to_ascii_lowercase();

            if kl.contains(&open_pat) && !kl.ends_with("/>") {
                depth += 1;
            }
            if kl.contains(&close_pat) {
                depth -= 1;
                if depth <= 0 {
                    break;
                }
            }
            k += 1;
        }
    } else {
        let lo = anchor_r.saturating_sub(3);
        let hi = (anchor_r + 5).min(span_len);
        for p in &mut pin_r[lo..hi] {
            *p = true;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fold_xml(
    lines: &[&str],
    stripped: &[&str],
    path: Option<&str>,
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let is_html = path.map_or(false, |p| {
        let lp = p.to_ascii_lowercase();
        lp.ends_with(".html") || lp.ends_with(".htm")
    }) || stripped.iter().take(20).any(|l| {
        let lt = l.trim().to_ascii_lowercase();
        lt.starts_with("<!doctype html") || lt.starts_with("<html") || lt.starts_with("<head") || lt.starts_with("<body")
    });

    if is_html {
        let mut keep = vec![true; n];
        let mut handled = vec![false; n];
        let safety_pins = compute_safety_pins(stripped, PinMode::Code);
        let mut i = 0usize;
        while i < n {
            let lt = stripped[i].trim().to_ascii_lowercase();
            if lt.starts_with("<style") && !lt.contains("</style") {
                let start = i;
                let mut end = i + 1;
                while end < n && !stripped[end].trim().to_ascii_lowercase().starts_with("</style") {
                    end += 1;
                }
                if end < n {
                    end += 1;
                }
                for h in &mut handled[start..end] {
                    *h = true;
                }
                if end >= start + 8 {
                    let mut kept_sel = 0usize;
                    for k in (start + 1)..(end - 1) {
                        let t = stripped[k].trim();
                        let is_sel = t.ends_with('{') && line_indent(stripped[k]) <= 4 && kept_sel < 6;
                        if is_sel {
                            kept_sel += 1;
                        } else if !safety_pins[k] && !line_is_focused_with_query(t, k, doc_focus, qscores, 3.0) {
                            keep[k] = false;
                        }
                    }
                }
                i = end;
                continue;
            }
            if lt.starts_with("<script") && !lt.contains("</script") {
                let start = i;
                let mut end = i + 1;
                while end < n && !stripped[end].trim().to_ascii_lowercase().starts_with("</script") {
                    end += 1;
                }
                if end < n {
                    end += 1;
                }
                for h in &mut handled[start..end] {
                    *h = true;
                }
                fold_embedded_script_region(stripped, start, end, &mut keep, &safety_pins, doc_focus);
                i = end;
                continue;
            }
            if lt.starts_with("<svg") && !lt.contains("</svg") {
                let start = i;
                let mut end = i + 1;
                while end < n && !stripped[end].trim().to_ascii_lowercase().contains("</svg") {
                    end += 1;
                }
                if end < n {
                    end += 1;
                }
                for h in &mut handled[start..end] {
                    *h = true;
                }
                let svg_bytes: usize = stripped[start..end].iter().map(|l| l.len() + 1).sum();
                if end >= start + 8 || (end >= start + 3 && svg_bytes > 1024) {
                    for k in (start + 1)..(end - 1) {
                        if !safety_pins[k] && !line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 3.0) {
                            keep[k] = false;
                        }
                    }
                }
                i = end;
                continue;
            }
            i += 1;
        }

        let mut r_idx = 0usize;
        while r_idx < n {
            if !handled[r_idx] {
                let start = r_idx;
                while r_idx < n && !handled[r_idx] {
                    r_idx += 1;
                }
                let span_len = r_idx - start;
                if span_len >= 16 {
                    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
                    let any_focus_html = (start..r_idx).any(|li| {
                        line_is_focused_with_query(stripped[li], li, doc_focus, qscores, 2.5)
                    });
                    let rep_section_cnt = (start..r_idx)
                        .filter(|&li| {
                            let lt = stripped[li].trim().to_ascii_lowercase();
                            lt.starts_with("<section") || lt.starts_with("<article") || lt.starts_with("<h2")
                        })
                        .count();
                    let prune_repeated_sections = has_rich_q && any_focus_html && rep_section_cnt >= 10;
                    let mut pin_r = vec![false; span_len];
                    for r in 0..2.min(span_len) {
                        pin_r[r] = true;
                    }
                    for r in span_len.saturating_sub(2)..span_len {
                        pin_r[r] = true;
                    }
                    for r in 0..span_len {
                        let li = start + r;
                        let t = stripped[li].trim();
                        let lt = t.to_ascii_lowercase();
                        let is_landmark = lt.starts_with("<!doctype")
                            || lt.starts_with("<html")
                            || lt.starts_with("</html")
                            || lt.starts_with("<head")
                            || lt.starts_with("</head")
                            || lt.starts_with("<title")
                            || lt.starts_with("<meta ")
                            || lt.starts_with("<link ")
                            || lt.starts_with("<body")
                            || lt.starts_with("</body")
                            || lt.starts_with("<header")
                            || lt.starts_with("<nav")
                            || lt.starts_with("<main")
                            || lt.starts_with("<aside")
                            || lt.starts_with("<footer")
                            || lt.starts_with("<form")
                            || lt.starts_with("<table")
                            || lt.starts_with("<thead")
                            || lt.starts_with("<th")
                            || lt.starts_with("<dialog")
                            || lt.starts_with("<h1")
                            || (!prune_repeated_sections
                                && (lt.starts_with("<section")
                                    || lt.starts_with("<article")
                                    || lt.starts_with("<h2")
                                    || lt.starts_with("<h3")
                                    || lt.starts_with("<button")
                                    || lt.starts_with("<input")
                                    || lt.starts_with("<select")
                                    || lt.starts_with("<textarea")
                                    || lt.starts_with("<label")
                                    || lt.contains(" id=")
                                    || lt.contains("data-testid=")
                                    || lt.contains("aria-label=")));
                        if is_landmark || safety_pins[li] {
                            pin_r[r] = true;
                        }
                        if is_html_anomaly_line(t) || line_is_focused_with_query(t, li, doc_focus, qscores, 2.5) {
                            pin_enclosing_html_block(stripped, start, span_len, r, &mut pin_r);
                        }
                    }
                    for r in 0..span_len {
                        if !pin_r[r] {
                            keep[start + r] = false;
                        }
                    }
                }
            } else {
                r_idx += 1;
            }
        }
        return emit_file_with_markers(
            lines,
            stripped,
            &keep,
            &[],
            base_lno,
            gutter_kind,
            Lang::Xml,
            session,
            slice_base,
        );
    }

    let mut keep = vec![true; n];
    let tags = [
        "<dependency>",
        "<plugin>",
        "<execution>",
        "<exclusion>",
        "<profile>",
        "<item>",
        "<entry>",
        "<resource>",
    ];
    let mut tag_spans: Vec<(&'static str, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let t = stripped[i].trim();
        if let Some(&open_tag) = tags.iter().find(|&&tg| t.starts_with(tg)) {
            let mut close_tag = String::with_capacity(open_tag.len() + 1);
            close_tag.push_str("</");
            close_tag.push_str(&open_tag[1..]);
            let start = i;
            let mut end = i + 1;
            while end < n && end < i + 80 {
                if stripped[end].contains(close_tag.as_str()) {
                    end += 1;
                    break;
                }
                end += 1;
            }
            tag_spans.push((open_tag, start, end));
            i = end;
            continue;
        }
        i += 1;
    }

    let xml_focus_opt = if tag_spans.len() >= 5 && !doc_focus.is_empty() {
        let ranges: Vec<(usize, usize)> = tag_spans.iter().map(|&(_, s, e)| (s, e)).collect();
        Some(session.build_block_focus(stripped, &ranges))
    } else {
        None
    };
    let eff_focus = xml_focus_opt.as_ref().unwrap_or(doc_focus);
    let use_block_idf = xml_focus_opt.is_some();

    let mut seen_tags: HashMap<&str, usize> = HashMap::new();
    for &(open_tag, start, end) in &tag_spans {
        let cnt = seen_tags.entry(open_tag).or_insert(0);
        *cnt += 1;
        let has_focus = (start..end).any(|k| {
            line_is_focused_with_query(
                stripped[k],
                k,
                eff_focus,
                qscores,
                if use_block_idf { 5.0 } else { 3.0 },
            )
        });
        if *cnt > 1 && !has_focus && end >= start + 3 {
            for k in &mut keep[start..end] {
                *k = false;
            }
        }
    }
    if !keep.iter().any(|&k| !k) && n >= 24 && gutter_kind == GutterKind::None {
        let pins = compute_safety_pins(stripped, PinMode::Code);
        if let Some(folded_xml) = crate::log_cluster::try_compress_xml_lines(lines, &pins, doc_focus, session) {
            return folded_xml;
        }
    }
    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Xml,
        session,
        slice_base,
    )
}

fn compute_section_rare_query_masks(
    stripped: &[&str],
    sec_ranges: &[(usize, usize)],
    query: Option<&CompiledQuery>,
) -> (u64, u32, Vec<bool>) {
    let m = sec_ranges.len();
    let Some(q) = query.filter(|q| q.has_rich_query && (q.whole_len > 0 || q.exact_case_len > 0)) else {
        return (0, 0, vec![false; m]);
    };
    let w_len = q.whole_len as usize;
    let e_len = q.exact_case_len as usize;
    let mut sec_w_masks: Vec<u64> = vec![0; m];
    let mut sec_e_masks: Vec<u32> = vec![0; m];
    let mut w_df = [0usize; crate::query::MAX_Q_TERMS];
    let mut e_df = [0usize; crate::query::MAX_EXACT_TERMS];
    let mut stem_buf = [0u8; 64];

    for (sidx, &(s, e)) in sec_ranges.iter().enumerate() {
        let mut wm = 0u64;
        let mut em = 0u32;
        for &line in &stripped[s..e] {
            let bytes = line.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() {
                while pos < bytes.len() && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                    pos += 1;
                }
                let t_start = pos;
                while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                    pos += 1;
                }
                if pos - t_start < 2 {
                    continue;
                }
                let tok = &bytes[t_start..pos];
                if e_len > 0 {
                    let eh = fnv1a64(tok);
                    if (q.exact_case_bloom & (1u64 << (eh & 63))) != 0 {
                        for k in 0..e_len {
                            if q.exact_case_hashes[k] == eh {
                                em |= 1u32 << k;
                                break;
                            }
                        }
                    }
                }
                if w_len > 0 {
                    let h = fnv1a64_lower(tok);
                    let mut matched = false;
                    if (q.whole_bloom & (1u64 << (h & 63))) != 0 {
                        for k in 0..w_len {
                            if q.whole_hashes[k] == h {
                                wm |= 1u64 << k;
                                matched = true;
                                break;
                            }
                        }
                    }
                    if !matched && tok.len() >= 4 && tok.len() <= stem_buf.len() {
                        for (idx, &b) in tok.iter().enumerate() {
                            stem_buf[idx] = b.to_ascii_lowercase();
                        }
                        if let Ok(low_s) = std::str::from_utf8(&stem_buf[..tok.len()]) {
                            if let Some(st) = crate::session::light_stem(low_s) {
                                let sh = fnv1a64(st.as_bytes());
                                if (q.whole_bloom & (1u64 << (sh & 63))) != 0 {
                                    for k in 0..w_len {
                                        if q.whole_hashes[k] == sh {
                                            wm |= 1u64 << k;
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
        sec_w_masks[sidx] = wm;
        sec_e_masks[sidx] = em;
        for k in 0..w_len {
            if (wm & (1u64 << k)) != 0 {
                w_df[k] += 1;
            }
        }
        for k in 0..e_len {
            if (em & (1u32 << k)) != 0 {
                e_df[k] += 1;
            }
        }
    }

    let rare_df_cap = (m / 10).max(2);
    let mut rare_w = 0u64;
    for k in 0..w_len {
        if w_df[k] > 0 && w_df[k] <= rare_df_cap {
            rare_w |= 1u64 << k;
        }
    }
    let mut rare_e = 0u32;
    for k in 0..e_len {
        if e_df[k] > 0 && e_df[k] <= rare_df_cap {
            rare_e |= 1u32 << k;
        }
    }
    let sec_has_rare: Vec<bool> = (0..m)
        .map(|sidx| (sec_w_masks[sidx] & rare_w) != 0 || (sec_e_masks[sidx] & rare_e) != 0)
        .collect();
    (rare_w, rare_e, sec_has_rare)
}

fn line_matches_rare_query_mask(
    line: &str,
    query: Option<&CompiledQuery>,
    rare_w: u64,
    rare_e: u32,
) -> bool {
    if rare_w == 0 && rare_e == 0 {
        return false;
    }
    let Some(q) = query else {
        return false;
    };
    let w_len = q.whole_len as usize;
    let e_len = q.exact_case_len as usize;
    let bytes = line.as_bytes();
    let mut stem_buf = [0u8; 64];
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        let t_start = pos;
        while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        if pos - t_start < 2 {
            continue;
        }
        let tok = &bytes[t_start..pos];
        if rare_e != 0 && e_len > 0 {
            let eh = fnv1a64(tok);
            if (q.exact_case_bloom & (1u64 << (eh & 63))) != 0 {
                for k in 0..e_len {
                    if (rare_e & (1u32 << k)) != 0 && q.exact_case_hashes[k] == eh {
                        return true;
                    }
                }
            }
        }
        if rare_w != 0 && w_len > 0 {
            let h = fnv1a64_lower(tok);
            if (q.whole_bloom & (1u64 << (h & 63))) != 0 {
                for k in 0..w_len {
                    if (rare_w & (1u64 << k)) != 0 && q.whole_hashes[k] == h {
                        return true;
                    }
                }
            }
            if tok.len() >= 4 && tok.len() <= stem_buf.len() {
                for (idx, &b) in tok.iter().enumerate() {
                    stem_buf[idx] = b.to_ascii_lowercase();
                }
                if let Ok(low_s) = std::str::from_utf8(&stem_buf[..tok.len()]) {
                    if let Some(st) = crate::session::light_stem(low_s) {
                        let sh = fnv1a64(st.as_bytes());
                        if (q.whole_bloom & (1u64 << (sh & 63))) != 0 {
                            for k in 0..w_len {
                                if (rare_w & (1u64 << k)) != 0 && q.whole_hashes[k] == sh {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn is_md_clause_or_item_start(t: &str) -> bool {
    if t.starts_with("- ")
        || t.starts_with("* ")
        || t.starts_with("+ ")
        || t.starts_with("> ")
        || t.starts_with("**")
    {
        return true;
    }

    let b = t.as_bytes();
    if !b.is_empty() && b[0].is_ascii_digit() {
        let mut k = 0usize;
        while k < b.len() && (b[k].is_ascii_digit() || b[k] == b'.') {
            k += 1;
        }
        if k > 0 && k < b.len() && matches!(b[k], b' ' | b')' | b':') {
            return true;
        }
    }

    if let Some(sp) = t.find(' ') {
        if sp >= 3 && sp <= 16 && b[0].is_ascii_uppercase() {
            let after = t[sp + 1..].as_bytes();
            if after.first().map_or(false, |c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fold_markdown(
    lines: &[&str],
    stripped: &[&str],
    path: Option<&str>,
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    query: Option<&CompiledQuery>,
    qscores: Option<&QueryScores>,
    model: &SalienceModel,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![false; n];
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    let safety_pins = compute_safety_pins(stripped, PinMode::Code);

    if n >= 30 {
        let md_hdrs = stripped
            .iter()
            .filter(|l| {
                let t = l.trim_start();
                t.starts_with('#') && !t.starts_with("#!")
            })
            .count();
        if md_hdrs <= 2 {
            if let Some(folded_tbl) = crate::log_cluster::try_compress_table(
                lines,
                stripped,
                &safety_pins,
                doc_focus,
                qscores,
                session,
            ) {
                return folded_tbl;
            }
        }
    }
    let (mk_pin_thresh, mk_boost_thresh, _) = mk_thresholds_code(model);
    let mut dual_pred: Option<DualPred> = None;

    let mut sec_starts = vec![0usize];
    let mut record_hdr_cnt = 0usize;
    for i in 1..n {
        let t = stripped[i].trim_start();
        let is_md_hdr = t.starts_with('#') && !t.starts_with("#!");
        let is_rst_hdr = i + 1 < n
            && !t.is_empty()
            && stripped[i + 1].trim().len() >= 4
            && stripped[i + 1]
                .trim()
                .bytes()
                .all(|b| matches!(b, b'=' | b'-' | b'~' | b'^'));
        let is_record_hdr = (t.starts_with("Ticket ")
            || t.starts_with("TICKET ")
            || t.starts_with("TKT-")
            || t.starts_with("[TKT-")
            || t.starts_with("Case #")
            || t.starts_with("Issue #")
            || t.starts_with("Incident ")
            || t.starts_with("Section ")
            || t.starts_with("ARTICLE ")
            || (t.len() >= 3 && t.bytes().all(|b| b == b'=' || b == b'-') && i + 1 < n && !stripped[i + 1].trim().is_empty()))
            && (sec_starts.last().copied().unwrap_or(0) + 2 <= i);
        if is_record_hdr && !is_md_hdr && !is_rst_hdr {
            record_hdr_cnt += 1;
        }
        if is_md_hdr || is_rst_hdr || is_record_hdr {
            sec_starts.push(i);
        }
    }
    sec_starts.push(n);

    let sec_ranges: Vec<(usize, usize)> = sec_starts.windows(2).map(|w| (w[0], w[1])).collect();
    let sec_focus_opt = if sec_ranges.len() >= 5 && !doc_focus.is_empty() {
        Some(session.build_block_focus(stripped, &sec_ranges))
    } else {
        None
    };
    let eff_focus = sec_focus_opt.as_ref().unwrap_or(doc_focus);
    let (rare_q_wmask, rare_q_emask, sec_has_rare_q) =
        compute_section_rare_query_masks(stripped, &sec_ranges, query);

    let mut sec_scores: Vec<(usize, f32, bool)> = Vec::with_capacity(sec_ranges.len());
    for (idx, &(s, e)) in sec_ranges.iter().enumerate() {
        let mut max_sc = 0.0f32;
        let mut has_rare = false;
        let mut max_bm25 = 0.0f32;
        let mut max_sub = 0.0f32;
        let mut max_sole = 0.0f32;
        let mut max_hop2 = 0.0f32;
        let mut max_sal = 0.0f32;
        let mut has_urgent = false;
        for i in s..e {
            let line = stripped[i];
            if !eff_focus.is_empty() {
                let h = eff_focus.score_text(line);
                if h.score > max_sc {
                    max_sc = h.score;
                }
                if h.has_rare_exact_t3 {
                    has_rare = true;
                }
            }
            if let Some(qs) = qscores {
                if qs.has_rich_query && qs.query_found_count > 0 {
                    max_bm25 = max_bm25.max(qs.bm25_norm[i]);
                    max_sub = max_sub.max(qs.sub_bm25_norm[i]);
                    max_sole = max_sole.max(qs.sole_witness[i]);
                    max_hop2 = max_hop2.max(qs.hop2_norm[i]);
                }
            }
            if let Some(ref d) = dual_pred {
                if !is_prompt_injection_line(line.trim()) {
                    max_sal = max_sal.max(d.sal[i]);
                }
            }
            if safety_pins[i] {
                has_urgent = true;
            }
        }
        let q_sec_sc = max_bm25 * 4.0 + max_sub * 3.0 + max_sole * 5.0 + max_hop2 * 2.0;
        let comb_sc = max_sc + if has_rare { 10.0 } else { 0.0 } + q_sec_sc + max_sal * 2.0;
        let has_focus = has_rare
            || max_sc >= 4.0
            || max_sole >= 0.85
            || max_bm25 >= 0.45
            || max_sub >= 0.60
            || q_sec_sc >= 3.2
            || (has_urgent && sec_ranges.len() >= 12);
        sec_scores.push((idx, comb_sc, has_focus));
    }

    let mut sec_is_boilerplate = vec![false; sec_ranges.len()];
    let mut sec_is_bp_outlier = vec![false; sec_ranges.len()];
    let mut sec_hdr_hashes: Vec<u64> = vec![0; sec_ranges.len()];
    let mut has_boilerplate_family = false;
    if n >= 60 && sec_ranges.len() >= 6 {
        let mut hdr_counts: FastU64Map<usize> = FastU64Map::default();
        let mut has_hdr_fam = false;
        for (idx, &(s, _)) in sec_ranges.iter().enumerate() {
            let hh = digit_collapse_line_hash(stripped[s]);
            sec_hdr_hashes[idx] = hh;
            let c = hdr_counts.entry(hh).or_insert(0);
            *c += 1;
            if *c >= 5 {
                has_hdr_fam = true;
            }
        }
        if has_hdr_fam {
            let mut full_hashes: Vec<u64> = Vec::with_capacity(sec_ranges.len());
            let mut struct_hashes: Vec<u64> = Vec::with_capacity(sec_ranges.len());
            let mut full_counts: FastU64Map<usize> = FastU64Map::default();
            let mut struct_counts: FastU64Map<usize> = FastU64Map::default();
            for (idx, &(s, e)) in sec_ranges.iter().enumerate() {
                let hh = sec_hdr_hashes[idx];
                if *hdr_counts.get(&hh).unwrap_or(&0) < 5 {
                    full_hashes.push(0);
                    struct_hashes.push(0);
                    continue;
                }
                let mut fh = hh;
                let mut sh = hh;
                let mut non_empty = 0usize;
                for li in (s + 1)..e {
                    let lt = stripped[li].trim();
                    if lt.is_empty() {
                        continue;
                    }
                    non_empty += 1;
                    fh ^= 0xff;
                    fh = fh.wrapping_mul(0x100000001b3);
                    digit_collapse_hash_into(&mut fh, lt);

                    sh ^= 0xfe;
                    sh = sh.wrapping_mul(0x100000001b3);
                    if let Some((k, _)) = lt.split_once(':') {
                        if k.len() <= 36 {
                            digit_collapse_hash_into(&mut sh, k);
                            sh ^= b':' as u64;
                            sh = sh.wrapping_mul(0x100000001b3);
                        } else {
                            digit_collapse_hash_into(&mut sh, lt);
                        }
                    } else {
                        digit_collapse_hash_into(&mut sh, lt);
                    }
                }
                fh ^= (non_empty as u64).wrapping_mul(0x517c_c1b7);
                sh ^= (non_empty as u64).wrapping_mul(0x517c_c1b7);
                full_hashes.push(fh);
                struct_hashes.push(sh);
                *full_counts.entry(fh).or_insert(0) += 1;
                *struct_counts.entry(sh).or_insert(0) += 1;
            }
            let line_has_issue_id = |s: &str| -> bool {
                let bytes = s.as_bytes();
                let len = bytes.len();
                let mut i = 0usize;
                while i < len {
                    if bytes[i].is_ascii_uppercase()
                        && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                    {
                        let st = i;
                        while i < len && bytes[i].is_ascii_uppercase() {
                            i += 1;
                        }
                        let plen = i - st;
                        if (2..=8).contains(&plen) && i < len && bytes[i] == b'-' {
                            i += 1;
                            let ds = i;
                            while i < len && bytes[i].is_ascii_digit() {
                                i += 1;
                            }
                            if i - ds >= 2 && (i == len || !bytes[i].is_ascii_alphanumeric()) {
                                let pfx = &s[st..st + plen];
                                if !matches!(pfx, "UTF" | "ISO" | "HTTP" | "SHA" | "TLS" | "SSL" | "AWS") {
                                    return true;
                                }
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
                false
            };
            let high_gini = qscores.map_or(false, |qs| {
                qs.has_rich_query && qs.query_found_count > 0 && qs.doc_bm25_gini >= 0.55
            });
            for (idx, &(s, e)) in sec_ranges.iter().enumerate() {
                if idx == 0 {
                    continue;
                }
                let hc = *hdr_counts.get(&sec_hdr_hashes[idx]).unwrap_or(&0);
                let fc = *full_counts.get(&full_hashes[idx]).unwrap_or(&0);
                let sc = *struct_counts.get(&struct_hashes[idx]).unwrap_or(&0);
                if hc >= 5 && (fc >= 5 || sc >= 5) {
                    let exempt = sec_has_rare_q[idx]
                        || (s..e).any(|k| {
                            safety_pins[k]
                                || (fc < 5 && line_has_issue_id(stripped[k]))
                                || (!eff_focus.is_empty() && eff_focus.score_text(stripped[k]).has_rare_exact_t3)
                                || qscores.map_or(false, |qs| {
                                    qs.has_rich_query
                                        && qs.query_found_count > 0
                                        && (qs.sole_witness[k] >= 0.70
                                            || (high_gini
                                                && (qs.bm25_norm[k] >= 0.65 || qs.sub_bm25_norm[k] >= 0.70)))
                                })
                        });
                    if !exempt {
                        sec_is_boilerplate[idx] = true;
                        has_boilerplate_family = true;
                    }
                }
            }
            if has_boilerplate_family {
                for (idx, &(s, e)) in sec_ranges.iter().enumerate() {
                    if idx == 0 || sec_is_boilerplate[idx] {
                        continue;
                    }
                    let fc = *full_counts.get(&full_hashes[idx]).unwrap_or(&0);
                    if (fc <= 1) && (e - s) <= 30 {
                        sec_is_bp_outlier[idx] = true;
                    }
                }
            }
        }
    }

    let focused_sec_cnt = sec_scores
        .iter()
        .filter(|&&(idx, _, hf)| hf && !sec_is_boilerplate[idx])
        .count();
    let mut full_keep_sec = vec![false; sec_ranges.len()];
    if n > 120 {
        let mut ranked: Vec<(usize, f32)> = sec_scores
            .iter()
            .filter(|&&(idx, _, hf)| hf && !sec_is_boilerplate[idx])
            .map(|&(idx, sc, _)| (idx, sc))
            .collect();
        crate::session::heapsort_by(&mut ranked, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let max_full = if has_rich_q { 10 } else { 4 };
        for (idx, _) in ranked.into_iter().take(max_full) {
            full_keep_sec[idx] = true;
        }
    } else {
        for &(idx, _, hf) in &sec_scores {
            if !sec_is_boilerplate[idx] {
                full_keep_sec[idx] = hf;
            }
        }
    }

    let many_short_sections = (record_hdr_cnt >= 6 || sec_ranges.len() >= 20) && n > 80;

    let mut kept_bp_exemplar: FastU64Map<bool> = FastU64Map::default();
    for (idx, &(s, e)) in sec_ranges.iter().enumerate() {
        let sec_len = e - s;
        let has_focus = sec_scores[idx].2;

        if sec_is_boilerplate[idx] {

            let ex = kept_bp_exemplar.entry(sec_hdr_hashes[idx]).or_insert(false);
            if !*ex {
                *ex = true;
                for k in s..e.min(s + 8) {
                    keep[k] = true;
                }
            }
            continue;
        }

        if sec_is_bp_outlier[idx] || (has_boilerplate_family && !has_focus && idx > 0 && sec_len <= 24) {
            for k in &mut keep[s..e] {
                *k = true;
            }
            continue;
        }

        if has_focus && full_keep_sec[idx] && sec_len <= 40 {
            for k in &mut keep[s..e] {
                *k = true;
            }
        } else if has_focus && sec_len > 40 && has_rich_q {

            if model.loaded && dual_pred.is_none() {
                let _ = get_or_predict_dual(&mut dual_pred, lines, "prose_doc", doc_focus, path, query, model);
            }
            let mut probs = vec![0.02f32; sec_len];
            let mut mk_probs = vec![0.0f32; sec_len];
            let mut pins = vec![false; sec_len];
            pins[0] = true;
            if sec_len > 1 {
                pins[1] = true;
            }
            for r in 0..sec_len {
                let i = s + r;
                let neural_s = dual_pred.as_ref().map_or(0.02f32, |d| d.sal[i]);
                mk_probs[r] = dual_pred.as_ref().map_or(0.0f32, |d| d.mk[i]);
                let mut p = (neural_s * 0.25).min(0.25);
                let h = eff_focus.score_text(stripped[i]);
                if h.has_rare_exact_t3 || h.score >= 3.5 {
                    p = p.max(0.85);
                    let lo = r.saturating_sub(2);
                    let hi = (r + 3).min(sec_len);
                    for pin in &mut pins[lo..hi] {
                        *pin = true;
                    }
                }
                if let Some(qs) = qscores {
                    let qp = (qs.bm25_norm[i] * 0.85
                        + qs.sub_bm25_norm[i] * 0.65
                        + (qs.sole_witness[i] * 0.7).min(0.95)
                        + qs.hop2_norm[i] * 0.55)
                        .min(1.0);
                    p = p.max(qp);
                    if qs.sole_witness[i] >= 0.85 || qs.bm25_norm[i] >= 0.55 || qs.sub_bm25_norm[i] >= 0.65 || qs.hop2_norm[i] >= 0.70 {
                        let lo = r.saturating_sub(2);
                        let hi = (r + 3).min(sec_len);
                        for pin in &mut pins[lo..hi] {
                            *pin = true;
                        }
                    }
                }
                probs[r] = p;
            }
            let mut pol = ViterbiPolicy::default();
            pol.lambda = 0.028;
            let vit = select_lines_dual(
                &lines[s..e],
                &stripped[s..e],
                &probs,
                &mk_probs,
                &pins,
                PayloadShape::Prose,
                pol,
                mk_pin_thresh,
                mk_boost_thresh,
            );
            for r in 0..sec_len {
                keep[s + r] = vit[r] || pins[r];
            }
        } else if has_focus {
            keep[s] = true;
            if s + 1 < e {
                keep[s + 1] = true;
            }
            for i in s..e {
                let h = eff_focus.score_text(stripped[i]);
                let q_line_hit = qscores.map_or(false, |qs| {
                    qs.has_rich_query
                        && qs.query_found_count > 0
                        && (qs.sole_witness[i] >= 0.85
                            || qs.bm25_norm[i] >= 0.50
                            || qs.sub_bm25_norm[i] >= 0.60
                            || qs.hop2_norm[i] >= 0.65)
                });
                if h.has_rare_exact_t3 || h.score >= 3.5 || q_line_hit {
                    let lo = i.saturating_sub(2).max(s);
                    let hi = (i + 3).min(e);
                    for k in &mut keep[lo..hi] {
                        *k = true;
                    }
                }
            }
        } else if sec_len <= 8 && !many_short_sections {
            for k in &mut keep[s..e] {
                *k = true;
            }
        } else if many_short_sections && (focused_sec_cnt > 0 || has_rich_q) {

            if idx == 0 {
                for k in s..e.min(s + 5) {
                    keep[k] = true;
                }
            } else if idx + 1 == sec_ranges.len() {
                keep[s] = true;
            }
        } else {
            keep[s] = true;
            if s == 0 {
                for k in 0..e.min(6) {
                    keep[k] = true;
                }
            }
        }
    }

    if has_rich_q && focused_sec_cnt > 0 && sec_ranges.len() >= 4 {
        let mut is_unfocused_coal = vec![false; sec_ranges.len()];
        for (idx, &(s, e)) in sec_ranges.iter().enumerate().skip(1) {
            if sec_scores[idx].2 || sec_is_boilerplate[idx] || sec_is_bp_outlier[idx] || sec_has_rare_q[idx] {
                continue;
            }
            let has_pin = (s..e).any(|k| safety_pins[k]);
            if !has_pin {
                is_unfocused_coal[idx] = true;
            }
        }
        let mut sidx = 1usize;
        while sidx < sec_ranges.len() {
            if is_unfocused_coal[sidx] {
                let rs = sidx;
                while sidx < sec_ranges.len() && is_unfocused_coal[sidx] {
                    sidx += 1;
                }
                if sidx - rs >= 3 {
                    let fold_s = sec_ranges[rs].0;
                    let fold_e = sec_ranges[sidx - 1].1;
                    for k in &mut keep[fold_s..fold_e] {
                        *k = false;
                    }
                }
            } else {
                sidx += 1;
            }
        }
    }

    let mut in_code_or_table = vec![false; n];
    let mut i = 0;
    while i < n {
        let t = stripped[i].trim();
        if t.starts_with("```") {
            let start = i;
            i += 1;
            while i < n && !stripped[i].trim().starts_with("```") {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            for flag in &mut in_code_or_table[start..i] {
                *flag = true;
            }
            if i >= start + 6 {
                let block_focus = (start..i).any(|k| {
                    line_is_focused_with_query(stripped[k], k, eff_focus, qscores, 3.5)
                });
                if !block_focus {
                    for k in &mut keep[start + 2..i - 1] {
                        *k = false;
                    }
                }
            }
            continue;
        }
        let is_lit = t.starts_with(".. literalinclude::");
        if t.starts_with(".. code-block::") || is_lit {
            let start = i;
            let base_ind = line_indent(stripped[i]);
            i += 1;
            while i < n {
                let st = stripped[i].trim();
                if !st.is_empty() && line_indent(stripped[i]) <= base_ind {
                    break;
                }
                i += 1;
            }
            for flag in &mut in_code_or_table[start..i] {
                *flag = true;
            }
            let min_len = if is_lit { 4 } else { 6 };
            if i >= start + min_len {
                let block_focus = (start..i).any(|k| {
                    line_is_focused_with_query(stripped[k], k, eff_focus, qscores, 3.5)
                });
                if !block_focus {
                    let fold_from = (start + 2).min(i);
                    for k in &mut keep[fold_from..i] {
                        *k = false;
                    }
                }
            }
            continue;
        }
        if t.starts_with('|') && t.bytes().filter(|&b| b == b'|').count() >= 2 {
            in_code_or_table[i] = true;
        }
        i += 1;
    }

    let mut is_heading_line = vec![false; n];
    for &(s, _) in &sec_ranges {
        is_heading_line[s] = true;
        if s + 1 < n {
            let nt = stripped[s + 1].trim();
            if nt.len() >= 4 && nt.bytes().all(|b| matches!(b, b'=' | b'-' | b'~' | b'^')) {
                is_heading_line[s + 1] = true;
            }
        }
    }

    let mut paras: Vec<(usize, usize, u64)> = Vec::new();
    let mut para_counts: FastU64Map<usize> = FastU64Map::default();
    let mut p_idx = 0usize;
    while p_idx < n {
        let t = stripped[p_idx].trim();
        if t.is_empty() || is_heading_line[p_idx] || in_code_or_table[p_idx] {
            p_idx += 1;
            continue;
        }
        let ps = p_idx;
        let mut total_chars = t.len();
        p_idx += 1;
        while p_idx < n {
            let nt = stripped[p_idx].trim();
            if nt.is_empty()
                || is_heading_line[p_idx]
                || in_code_or_table[p_idx]
                || is_md_clause_or_item_start(nt)
            {
                break;
            }
            total_chars += 1 + nt.len();
            p_idx += 1;
        }
        let pe = p_idx;
        if total_chars >= 40 {
            let mut h: u64 = 0xcbf29ce484222325;
            for li in ps..pe {
                digit_collapse_hash_into(&mut h, stripped[li]);
                h ^= 0xfe;
                h = h.wrapping_mul(0x100000001b3);
            }
            *para_counts.entry(h).or_insert(0) += 1;
            paras.push((ps, pe, h));
        }
    }

    if para_counts.values().any(|&c| c >= 3) {
        let mut kept_para_exemplar: FastU64Map<bool> = FastU64Map::default();
        let mut any_para_folded = false;
        for &(ps, pe, h) in &paras {
            if *para_counts.get(&h).unwrap_or(&0) < 3 {
                continue;
            }
            if !(ps..pe).any(|k| keep[k]) {
                continue;
            }
            let is_protected_para = (ps..pe).any(|k| {
                safety_pins[k]
                    || (!eff_focus.is_empty() && eff_focus.score_text(stripped[k]).has_rare_exact_t3)
                    || qscores.map_or(false, |qs| {
                        qs.has_rich_query && qs.query_found_count > 0 && qs.sole_witness[k] >= 0.75
                    })
                    || line_matches_rare_query_mask(stripped[k], query, rare_q_wmask, rare_q_emask)
            });
            if is_protected_para {
                continue;
            }
            let ex = kept_para_exemplar.entry(h).or_insert(false);
            if !*ex {
                *ex = true;
            } else {
                for k in &mut keep[ps..pe] {
                    *k = false;
                }
                any_para_folded = true;
            }
        }

        if any_para_folded {
            let mut k = 1usize;
            while k + 1 < n {
                if keep[k] && stripped[k].trim().is_empty() && !keep[k - 1] {
                    let bs = k;
                    while k < n && keep[k] && stripped[k].trim().is_empty() {
                        k += 1;
                    }
                    if k < n && !keep[k] && (bs..k).all(|m| !safety_pins[m]) {
                        for m in bs..k {
                            keep[m] = false;
                        }
                    }
                } else {
                    k += 1;
                }
            }
        }
    }

    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Markdown,
        session,
        slice_base,
    )
}

fn extract_openapi_ref_target(line: &str) -> Option<&str> {
    if !line.contains("#/") {
        return None;
    }
    for prefix in [
        "#/components/schemas/",
        "#/components/parameters/",
        "#/components/responses/",
        "#/components/requestBodies/",
        "#/components/headers/",
        "#/definitions/",
    ] {
        if let Some(pos) = line.find(prefix) {
            let rest = &line[pos + prefix.len()..];
            let end = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '\'' | '"' | ',' | '}' | ']' | '/' | ')')
                })
                .unwrap_or(rest.len());
            if end > 0 {
                return Some(&rest[..end]);
            }
        }
    }
    None
}

fn extract_mapping_key(t: &str, is_json: bool) -> Option<&str> {
    if is_json {
        let rest = t.strip_prefix('"')?;
        let end_q = rest.find('"')?;
        let after = rest[end_q + 1..].trim_start();
        if after.starts_with(':') {
            return Some(&rest[..end_q]);
        }
        None
    } else {
        if t.starts_with('#') || t.starts_with("- ") {
            return None;
        }
        let colon = t.find(':')?;
        let key = t[..colon].trim().trim_matches(|c| c == '\'' || c == '"');
        if key.is_empty() {
            None
        } else {
            Some(key)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fold_openapi_ref_graph(
    lines: &[&str],
    stripped: &[&str],
    is_json: bool,
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> Option<String> {
    let n = stripped.len();
    if n < 120 {
        return None;
    }
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    if !has_rich_q {
        return None;
    }

    let has_oa_hdr = stripped.iter().take(60).any(|l| {
        let t = l.trim();
        if is_json {
            t.starts_with("\"openapi\":") || t.starts_with("\"swagger\":")
        } else {
            t.starts_with("openapi:") || t.starts_with("swagger:")
        }
    });
    if !has_oa_hdr {
        return None;
    }

    let mut containers: Vec<(usize, usize, bool)> = Vec::new();
    let mut in_components = false;
    let top_key_ind = if is_json { 2usize } else { 0usize };
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();
        if let Some(key) = extract_mapping_key(t, is_json) {
            let ind = line_indent(stripped[i]);
            if ind <= top_key_ind {
                in_components = key == "components";
            }
            let is_paths = key == "paths" && ind <= top_key_ind;
            let is_comp_bucket = (key == "definitions" && ind <= top_key_ind)
                || (in_components
                    && ind > top_key_ind
                    && ind <= top_key_ind + 4
                    && matches!(
                        key,
                        "schemas" | "parameters" | "responses" | "requestBodies"
                    ));
            if is_paths || is_comp_bucket {
                let mut e = i + 1;
                while e < n {
                    let nt = stripped[e].trim();
                    if !nt.is_empty() && !nt.starts_with('#') {
                        let nind = line_indent(stripped[e]);
                        if is_json {
                            if nind == ind && (nt == "}" || nt == "},") {
                                e += 1;
                                break;
                            }
                            if nind < ind {
                                break;
                            }
                        } else if nind <= ind {
                            break;
                        }
                    }
                    e += 1;
                }
                if e > i + 4 {
                    containers.push((i, e, is_paths));
                }
            }
        }
        i += 1;
    }
    if containers.is_empty() {
        return None;
    }

    struct OaDef {
        start: usize,
        end: usize,
        name_hash: u64,
        is_schema: bool,
    }
    let mut defs: Vec<OaDef> = Vec::new();
    let mut schema_index: FastU64Map<usize> = FastU64Map::default();
    let mut container_hdr_lines: Vec<usize> = Vec::new();

    for &(cs, ce, is_paths) in &containers {
        container_hdr_lines.push(cs);
        if is_json && ce > cs + 1 && ce <= n {
            let cl = stripped[ce - 1].trim();
            if cl == "}" || cl == "}," {
                container_hdr_lines.push(ce - 1);
            }
        }
        let parent_ind = line_indent(stripped[cs]);
        let mut child_ind = usize::MAX;
        for k in (cs + 1)..ce {
            let kt = stripped[k].trim();
            if kt.is_empty() || kt.starts_with('#') || kt == "}" || kt == "}," {
                continue;
            }
            let kind = line_indent(stripped[k]);
            if kind > parent_ind && extract_mapping_key(kt, is_json).is_some() {
                child_ind = kind;
                break;
            }
        }
        if child_ind == usize::MAX {
            continue;
        }
        let mut k = cs + 1;
        while k < ce {
            let kt = stripped[k].trim();
            if !kt.is_empty() && line_indent(stripped[k]) == child_ind {
                if let Some(name) = extract_mapping_key(kt, is_json) {
                    let ds = k;
                    k += 1;
                    while k < ce {
                        let nt = stripped[k].trim();
                        if !nt.is_empty() && !nt.starts_with('#') {
                            let nind = line_indent(stripped[k]);
                            if is_json {
                                if nind == child_ind && (nt == "}" || nt == "},") {
                                    k += 1;
                                    break;
                                }
                                if nind <= child_ind {
                                    break;
                                }
                            } else if nind <= child_ind {
                                break;
                            }
                        }
                        k += 1;
                    }
                    let mut de = k;
                    while de > ds + 1 && stripped[de - 1].trim().is_empty() {
                        de -= 1;
                    }
                    let h = fnv1a64_lower(name.as_bytes());
                    let idx = defs.len();
                    defs.push(OaDef {
                        start: ds,
                        end: de,
                        name_hash: h,
                        is_schema: !is_paths,
                    });
                    if !is_paths {
                        schema_index.insert(h, idx);
                    }
                    continue;
                }
            }
            k += 1;
        }
    }

    if defs.len() < 6 {
        return None;
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); defs.len()];
    let mut edge_cnt = 0usize;
    for (u, d) in defs.iter().enumerate() {
        for li in d.start..d.end {
            if let Some(target) = extract_openapi_ref_target(stripped[li]) {
                let th = fnv1a64_lower(target.as_bytes());
                if let Some(&v) = schema_index.get(&th) {
                    if v != u && !adj[u].contains(&v) {
                        adj[u].push(v);
                        edge_cnt += 1;
                    }
                }
            }
        }
    }
    if edge_cnt == 0 {
        return None;
    }

    let safety_pins = compute_safety_pins(stripped, PinMode::Code);
    let mut visited = vec![false; defs.len()];
    let mut queue: std::collections::VecDeque<(usize, u8)> = std::collections::VecDeque::new();
    let mut def_scores: Vec<(f32, bool)> = Vec::with_capacity(defs.len());
    let mut max_def_score = 0.0f32;

    for d in &defs {
        let mut sc = 0.0f32;
        let mut hard = false;
        for k in d.start..d.end {
            if safety_pins[k] {
                hard = true;
            }
            if !doc_focus.is_empty() {
                let h = doc_focus.score_text(stripped[k]);
                if h.has_rare_exact_t3 {
                    hard = true;
                }
                sc = sc.max(h.score * 0.25);
            }
            if has_rich_q {
                if let Some(qs) = qscores {
                    let kt = stripped[k].trim();
                    let is_oa_boilerplate = k != d.start
                        && matches!(
                            kt.trim_matches(|c| c == '"' || c == '\'' || c == '{' || c == ','),
                            "schema:"
                                | "schemas:"
                                | "responses:"
                                | "requestBody:"
                                | "content:"
                                | "application/json:"
                                | "properties:"
                                | "items:"
                                | "parameters:"
                                | "required:"
                                | "type: object"
                                | "type: string"
                                | "type: integer"
                                | "type: boolean"
                                | "type: array"
                        );
                    if !is_oa_boilerplate {
                        let hdr_bonus = if k == d.start { 0.65 } else { 0.0 };
                        let q_sc = qs.sole_witness[k] * 4.0
                            + qs.bm25_norm[k] * 1.0
                            + qs.sub_bm25_norm[k] * 0.8
                            + hdr_bonus * (qs.bm25_norm[k] + qs.sub_bm25_norm[k]);
                        if qs.sole_witness[k] >= 0.30 {
                            hard = true;
                        }
                        sc = sc.max(q_sc);
                    }
                }
            }
        }
        if sc > max_def_score {
            max_def_score = sc;
        }
        def_scores.push((sc, hard));
    }

    let any_hard = def_scores.iter().any(|&(_, h)| h);
    let seed_thresh = (max_def_score * 0.72).max(0.35);
    let mut seed_count = 0usize;
    for (u, &(sc, hard)) in def_scores.iter().enumerate() {
        if hard || (!any_hard && max_def_score > 0.0 && sc >= seed_thresh) {
            visited[u] = true;
            queue.push_back((u, 0));
            seed_count += 1;
        }
    }
    if seed_count == 0 {
        return None;
    }

    while let Some((u, depth)) = queue.pop_front() {
        if depth >= 2 {
            continue;
        }
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back((v, depth + 1));
            }
        }
    }

    let unvisited_cnt = visited.iter().filter(|&&v| !v).count();
    if unvisited_cnt < 3 {
        return None;
    }

    let mut keep = vec![false; n];
    let first_container = containers.iter().map(|c| c.0).min().unwrap_or(0);
    for k in 0..first_container.min(18) {
        keep[k] = true;
    }
    for k in 0..n {
        let t = stripped[k].trim();
        let ind = line_indent(stripped[k]);
        if ind == 0 && (t == "{" || t == "}" || t == "components:" || t.starts_with("\"components\":")) {
            keep[k] = true;
        }
        if is_json && ind <= 2 && (t == "}" || t == "},") {
            keep[k] = true;
        }
        if safety_pins[k] {
            keep[k] = true;
        }
    }
    for &ch in &container_hdr_lines {
        if ch < n {
            keep[ch] = true;
        }
    }
    for (u, d) in defs.iter().enumerate() {
        if visited[u] {
            for k in d.start..d.end {
                keep[k] = true;
            }
        }
    }
    let _ = defs.iter().filter(|d| d.is_schema && d.name_hash != 0).count();

    let lang = if is_json { Lang::Json } else { Lang::YamlToml };
    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        lang,
        session,
        slice_base,
    );
    if out.len() * 100 >= orig_bytes * 92 {
        return None;
    }
    Some(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SchemaGraphKind {
    Graphql,
    Protobuf,
    Prisma,
    Drizzle,
}

fn detect_schema_graph_kind(
    stripped: &[&str],
    path: Option<&str>,
    lang: Lang,
) -> Option<SchemaGraphKind> {
    if let Some(p) = path {
        let low = p.to_ascii_lowercase();
        if low.ends_with(".graphql") || low.ends_with(".gql") {
            return Some(SchemaGraphKind::Graphql);
        }
        if low.ends_with(".proto") {
            return Some(SchemaGraphKind::Protobuf);
        }
        if low.ends_with(".prisma") {
            return Some(SchemaGraphKind::Prisma);
        }
    }
    if lang == Lang::JsTs {
        let drizzle_cnt = stripped
            .iter()
            .filter(|l| {
                l.contains("pgTable(") || l.contains("mysqlTable(") || l.contains("sqliteTable(")
            })
            .count();
        if drizzle_cnt >= 4 {
            return Some(SchemaGraphKind::Drizzle);
        }
        return None;
    }
    let mut gql_hits = 0usize;
    let mut proto_hits = 0usize;
    let mut has_proto_syntax = false;
    let mut prisma_hits = 0usize;
    let mut has_prisma_ds = false;
    for &l in stripped.iter().take(200) {
        let t = l.trim();
        if t.starts_with("syntax = \"proto") {
            has_proto_syntax = true;
        }
        if t.starts_with("datasource ") || t.starts_with("generator ") {
            has_prisma_ds = true;
        }
        if t.starts_with("message ") || t.starts_with("service ") {
            proto_hits += 1;
        }
        if t.starts_with("model ") && t.ends_with('{') {
            prisma_hits += 1;
        }
        if (t.starts_with("type ")
            || t.starts_with("input ")
            || t.starts_with("interface ")
            || t.starts_with("union "))
            && (t.ends_with('{') || t.contains('='))
        {
            gql_hits += 1;
        }
    }
    if has_proto_syntax && proto_hits >= 4 {
        return Some(SchemaGraphKind::Protobuf);
    }
    if has_prisma_ds && prisma_hits >= 4 {
        return Some(SchemaGraphKind::Prisma);
    }
    if gql_hits >= 5 {
        return Some(SchemaGraphKind::Graphql);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_fold_schema_type_graph(
    lines: &[&str],
    stripped: &[&str],
    path: Option<&str>,
    lang: Lang,
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> Option<String> {
    let n = stripped.len();
    if n < 120 {
        return None;
    }
    let has_rich_q = qscores.map_or(false, |q| q.has_rich_query && q.query_found_count > 0);
    if !has_rich_q {
        return None;
    }
    let kind = detect_schema_graph_kind(stripped, path, lang)?;

    struct TypeDef {
        start: usize,
        end: usize,
        always_keep: bool,
    }
    let mut defs: Vec<TypeDef> = Vec::new();
    let mut def_index: FastU64Map<usize> = FastU64Map::default();

    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();
        let ind = line_indent(stripped[i]);
        if ind != 0 || t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") {
            i += 1;
            continue;
        }

        let matched: Option<(String, bool, char)> = match kind {
            SchemaGraphKind::Graphql => {
                let s = t.strip_prefix("extend ").unwrap_or(t);
                if s.starts_with("type ")
                    || s.starts_with("input ")
                    || s.starts_with("interface ")
                    || s.starts_with("enum ")
                    || s.starts_with("union ")
                    || s.starts_with("scalar ")
                    || s.starts_with("schema ")
                {
                    let name = extract_decl_name(
                        s,
                        &["type ", "input ", "interface ", "enum ", "union ", "scalar ", "schema "],
                    );
                    let open = if t.contains('{') { '{' } else { ';' };
                    Some((name, s.starts_with("schema "), open))
                } else {
                    None
                }
            }
            SchemaGraphKind::Protobuf => {
                if t.starts_with("message ") || t.starts_with("service ") || t.starts_with("enum ") {
                    let name = extract_decl_name(t, &["message ", "service ", "enum "]);
                    Some((name, false, '{'))
                } else {
                    None
                }
            }
            SchemaGraphKind::Prisma => {
                if t.starts_with("model ")
                    || t.starts_with("enum ")
                    || t.starts_with("type ")
                    || t.starts_with("view ")
                    || t.starts_with("datasource ")
                    || t.starts_with("generator ")
                {
                    let name = extract_decl_name(
                        t,
                        &["model ", "enum ", "type ", "view ", "datasource ", "generator "],
                    );
                    let always = t.starts_with("datasource ") || t.starts_with("generator ");
                    Some((name, always, '{'))
                } else {
                    None
                }
            }
            SchemaGraphKind::Drizzle => {
                let is_tbl = t.contains("pgTable(")
                    || t.contains("mysqlTable(")
                    || t.contains("sqliteTable(")
                    || t.contains("= relations(");
                if is_tbl && (t.starts_with("export const ") || t.starts_with("const ")) {
                    let rest = t
                        .strip_prefix("export const ")
                        .or_else(|| t.strip_prefix("const "))
                        .unwrap_or("");
                    let name = rest
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .next()
                        .unwrap_or("")
                        .to_string();
                    if !name.is_empty() {
                        Some((name, false, '('))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        if let Some((name, always_keep, open_ch)) = matched {
            let ds = i;
            let de = if open_ch == ';' {
                i + 1
            } else {
                let close_ch = if open_ch == '{' { '}' } else { ')' };
                let mut depth = 0i32;
                let mut saw_open = false;
                let mut k = i;
                while k < n {
                    for b in stripped[k].bytes() {
                        if b == open_ch as u8 {
                            depth += 1;
                            saw_open = true;
                        } else if b == close_ch as u8 {
                            depth -= 1;
                        }
                    }
                    k += 1;
                    if saw_open && depth <= 0 {
                        break;
                    }
                }
                k
            };
            let idx = defs.len();
            if !name.is_empty() {
                def_index.insert(fnv1a64_lower(name.as_bytes()), idx);
            }
            defs.push(TypeDef {
                start: ds,
                end: de,
                always_keep,
            });
            i = de.max(i + 1);
            continue;
        }
        i += 1;
    }

    if defs.len() < 5 {
        return None;
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); defs.len()];
    let mut edge_cnt = 0usize;
    for (u, d) in defs.iter().enumerate() {
        for li in d.start..d.end {
            let bytes = stripped[li].as_bytes();
            let mut p = 0usize;
            while p < bytes.len() {
                if bytes[p].is_ascii_alphabetic() || bytes[p] == b'_' {
                    let s = p;
                    p += 1;
                    while p < bytes.len() && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
                        p += 1;
                    }
                    if p - s >= 2 {
                        let th = fnv1a64_lower(&bytes[s..p]);
                        if let Some(&v) = def_index.get(&th) {
                            if v != u && !adj[u].contains(&v) {
                                adj[u].push(v);
                                edge_cnt += 1;
                            }
                        }
                    }
                } else {
                    p += 1;
                }
            }
        }
    }
    if edge_cnt == 0 {
        return None;
    }

    let safety_pins = compute_safety_pins(stripped, PinMode::Code);
    let mut visited = vec![false; defs.len()];
    let mut queue: std::collections::VecDeque<(usize, u8)> = std::collections::VecDeque::new();
    let mut def_scores: Vec<(f32, bool)> = Vec::with_capacity(defs.len());
    let mut max_def_score = 0.0f32;

    for d in &defs {
        if d.always_keep {
            def_scores.push((0.0, false));
            continue;
        }
        let mut sc = 0.0f32;
        let mut hard = false;
        for k in d.start..d.end {
            if safety_pins[k] {
                hard = true;
            }
            if !doc_focus.is_empty() {
                let h = doc_focus.score_text(stripped[k]);
                if h.has_rare_exact_t3 {
                    hard = true;
                }
                sc = sc.max(h.score * 0.25);
            }
            if has_rich_q {
                if let Some(qs) = qscores {
                    let hdr_bonus = if k == d.start { 0.45 } else { 0.0 };
                    let q_sc = qs.sole_witness[k] * 1.4
                        + qs.bm25_norm[k] * 1.0
                        + qs.sub_bm25_norm[k] * 0.8
                        + hdr_bonus * (qs.bm25_norm[k] + qs.sub_bm25_norm[k]);
                    if qs.sole_witness[k] >= 0.35 {
                        hard = true;
                    }
                    sc = sc.max(q_sc);
                }
            }
        }
        if sc > max_def_score {
            max_def_score = sc;
        }
        def_scores.push((sc, hard));
    }

    let any_hard = def_scores.iter().any(|&(_, h)| h);
    let seed_thresh = (max_def_score * 0.72).max(0.35);
    let mut seed_count = 0usize;
    for (u, d) in defs.iter().enumerate() {
        if d.always_keep {
            visited[u] = true;
            continue;
        }
        let (sc, hard) = def_scores[u];
        if hard || (!any_hard && max_def_score > 0.0 && sc >= seed_thresh) {
            visited[u] = true;
            queue.push_back((u, 0));
            seed_count += 1;
        }
    }
    if seed_count == 0 {
        return None;
    }

    while let Some((u, depth)) = queue.pop_front() {
        if depth >= 2 {
            continue;
        }
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back((v, depth + 1));
            }
        }
    }

    let unvisited_cnt = visited.iter().filter(|&&v| !v).count();
    if unvisited_cnt < 3 {
        return None;
    }

    let mut keep = vec![false; n];
    let first_def = defs[0].start;
    for k in 0..first_def.min(20) {
        keep[k] = true;
    }
    for k in 0..n {
        if safety_pins[k] {
            keep[k] = true;
        }
    }
    for (u, d) in defs.iter().enumerate() {
        if visited[u] {
            for k in d.start..d.end {
                keep[k] = true;
            }
        }
    }

    let orig_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
    let out = emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        lang,
        session,
        slice_base,
    );
    if out.len() * 100 >= orig_bytes * 88 {
        return None;
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn fold_aria_snapshot(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![false; n];
    let mut subtree_folded = vec![false; n];
    let headers = compute_block_headers(stripped);

    fn parse_role(t: &str) -> &str {
        t.trim_start()
            .strip_prefix("- ")
            .map(|r| r.split([' ', ':', '"', '[']).next().unwrap_or(""))
            .unwrap_or("")
    }
    let is_interactive_or_key = |role: &str, t: &str| -> bool {
        matches!(
            role,
            "button"
                | "textbox"
                | "searchbox"
                | "combobox"
                | "listbox"
                | "checkbox"
                | "radio"
                | "switch"
                | "slider"
                | "tab"
                | "menuitem"
                | "dialog"
                | "alert"
                | "status"
                | "heading"
        ) || t.contains("[active]")
            || t.contains("[selected]")
            || t.contains("[expanded]")
            || t.contains("[invalid]")
    };
    let is_state_or_alert_line = |role: &str, t: &str| -> bool {
        matches!(role, "alert" | "dialog" | "status")
            || t.contains("[active]")
            || t.contains("[selected]")
            || t.contains("[expanded]")
            || t.contains("[invalid]")
            || t.contains("[checked]")
            || t.contains("expired")
            || t.contains("ERROR")
            || t.contains("Error")
            || t.contains("failed")
    };
    let is_repeatable_container = |role: &str| -> bool {
        matches!(
            role,
            "listitem" | "row" | "option" | "treeitem" | "article" | "link" | "menuitem" | "gridcell"
        )
    };

    let mut idx = 0usize;
    while idx < n {
        let t = stripped[idx].trim();
        let role = parse_role(t);
        if !is_repeatable_container(role) {
            idx += 1;
            continue;
        }
        let run_ind = line_indent(stripped[idx]);
        let mut items: Vec<(usize, usize, u64)> = Vec::new();
        let mut cur = idx;
        while cur < n {
            let ct = stripped[cur].trim();
            if ct.is_empty() {
                cur += 1;
                continue;
            }
            let cind = line_indent(stripped[cur]);
            if cind < run_ind {
                break;
            }
            if cind == run_ind {
                let crole = parse_role(ct);
                if !is_repeatable_container(crole) {
                    break;
                }
                let s = cur;
                cur += 1;
                while cur < n {
                    let nt = stripped[cur].trim();
                    if !nt.is_empty() && line_indent(stripped[cur]) <= run_ind {
                        break;
                    }
                    cur += 1;
                }
                let mut e = cur;
                while e > s + 1 && stripped[e - 1].trim().is_empty() {
                    e -= 1;
                }

                let mut h: u64 = 0xcbf29ce484222325;
                h ^= (run_ind as u64).wrapping_mul(0x9e37_79b9);
                for k in s..e {
                    let kt = stripped[k].trim();
                    if kt.is_empty() {
                        continue;
                    }
                    let rel_ind = line_indent(stripped[k]).saturating_sub(run_ind) as u64;
                    let kr = parse_role(kt);
                    h ^= (rel_ind << 32) ^ fnv1a64(kr.as_bytes());
                    h = h.wrapping_mul(0x100000001b3);
                }
                items.push((s, e, h));
            } else {
                break;
            }
        }

        if items.len() >= 6 {
            let mut hash_counts: FastU64Map<usize> = FastU64Map::default();
            let mut hash_last_idx: FastU64Map<usize> = FastU64Map::default();
            for (pos, &(_, _, h)) in items.iter().enumerate() {
                *hash_counts.entry(h).or_insert(0) += 1;
                hash_last_idx.insert(h, pos);
            }
            let mut hash_seen: FastU64Map<usize> = FastU64Map::default();
            for (pos, &(s, e, h)) in items.iter().enumerate() {
                let total = *hash_counts.get(&h).unwrap_or(&0);
                if total < 6 {
                    continue;
                }
                let seen_n = hash_seen.entry(h).or_insert(0);
                *seen_n += 1;
                let is_edge = *seen_n <= 2 || hash_last_idx.get(&h).copied() == Some(pos);
                let has_important = (s..e).any(|k| {
                    let kt = stripped[k].trim();
                    let kr = parse_role(kt);
                    is_state_or_alert_line(kr, kt)
                        || line_is_focused_with_query(kt, k, doc_focus, qscores, 2.5)
                });
                if is_edge || has_important {
                    for k in s..e {
                        keep[k] = true;
                    }
                } else {
                    for k in s..e {
                        subtree_folded[k] = true;
                        keep[k] = false;
                    }
                }
            }

            let mut ph = headers[items[0].0];
            let mut steps = 0usize;
            while ph >= 0 && steps < 3 {
                let hu = ph as usize;
                let hr = parse_role(stripped[hu].trim());
                if !matches!(hr, "generic" | "none" | "presentation") {
                    keep[hu] = true;
                }
                ph = headers[hu];
                steps += 1;
            }
            idx = cur.max(idx + 1);
        } else {
            idx += 1;
        }
    }

    for i in 0..n {
        if subtree_folded[i] {
            continue;
        }
        let t = stripped[i].trim();
        let role = parse_role(t);
        let is_focus = line_is_focused_with_query(t, i, doc_focus, qscores, 2.5);
        if i < 4 || i + 2 >= n || is_interactive_or_key(role, t) || is_focus {
            keep[i] = true;

            let mut h = headers[i];
            let mut steps = 0usize;
            while h >= 0 && steps < 3 {
                let hu = h as usize;
                let hr = parse_role(stripped[hu].trim());
                if !matches!(hr, "generic" | "none" | "presentation") {
                    keep[hu] = true;
                }
                h = headers[hu];
                steps += 1;
            }
        }
    }

    let mut sibling_counts: FastU64Map<usize> = FastU64Map::default();
    for i in 0..n {
        if keep[i] || subtree_folded[i] {
            continue;
        }
        let t = stripped[i].trim();
        let role = parse_role(t);
        if matches!(role, "generic" | "none" | "presentation") && !t.contains('"') {
            continue;
        }
        let ind = line_indent(stripped[i]);
        let key = ((ind as u64) << 48) ^ fnv1a64(role.as_bytes());
        let cnt = sibling_counts.entry(key).or_insert(0);
        *cnt += 1;
        if *cnt <= 2 {
            keep[i] = true;
        }
    }

    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Aria,
        session,
        slice_base,
    )
}

#[allow(clippy::too_many_arguments)]
fn fold_ipynb(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    qscores: Option<&QueryScores>,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![true; n];
    let mut i = 0usize;
    while i < n {
        let t = stripped[i].trim();

        let is_media_key = t.starts_with("\"image/png\"")
            || t.starts_with("\"image/jpeg\"")
            || t.starts_with("\"image/gif\"")
            || t.starts_with("\"image/webp\"")
            || t.starts_with("\"image/svg+xml\"")
            || t.starts_with("\"application/vnd.plotly");
        if is_media_key {
            let ind = line_indent(stripped[i]);
            if t.ends_with('[') || t.ends_with('{') {
                let s = i + 1;
                let mut e = s;
                while e < n {
                    let et = stripped[e].trim();
                    if line_indent(stripped[e]) <= ind && (et.starts_with(']') || et.starts_with('}')) {
                        break;
                    }
                    e += 1;
                }
                if e > s {
                    for k in &mut keep[s..e] {
                        *k = false;
                    }
                }
                i = e + 1;
                continue;
            } else if lines[i].len() > 200 {

                if !line_is_focused_with_query(t, i, doc_focus, qscores, 3.0) {
                    keep[i] = false;
                }
            }
        }

        if t == "\"metadata\": {" || t.starts_with("\"metadata\": {") {
            let ind = line_indent(stripped[i]);
            let s = i + 1;
            let mut e = s;
            while e < n {
                let et = stripped[e].trim();
                if line_indent(stripped[e]) <= ind && et.starts_with('}') {
                    break;
                }
                e += 1;
            }
            if e >= s + 6
                && !(s..e).any(|k| line_is_focused_with_query(stripped[k], k, doc_focus, qscores, 3.0))
            {
                for k in &mut keep[s..e] {
                    *k = false;
                }
            }
            i = e + 1;
            continue;
        }
        i += 1;
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(n);
    let emitted = emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Notebook,
        session,
        slice_base,
    );
    let mut any_b64_replaced = false;
    for l in emitted.lines() {
        let lt = l.trim();
        if l.len() > 400
            && (lt.starts_with("\"image/png\"")
                || lt.starts_with("\"image/jpeg\"")
                || lt.starts_with("\"image/svg+xml\"")
                || lt.starts_with("\"application/vnd.plotly"))
        {
            let h = session.store_blob(l);
            let mime = lt.split('"').nth(1).unwrap_or("image");
            out_lines.push(format_marker(&h, 1, &format!("ipynb {} {} B", mime, l.len())));
            any_b64_replaced = true;
        } else {
            out_lines.push(l.to_string());
        }
    }
    if any_b64_replaced {
        out_lines.join("\n")
    } else {
        emitted
    }
}

fn fold_sfc(
    lines: &[&str],
    stripped: &[&str],
    base_lno: usize,
    gutter_kind: GutterKind,
    doc_focus: &DocFocus,
    session: &mut Session,
    slice_base: SliceBase,
) -> String {
    let n = lines.len();
    let mut keep = vec![true; n];
    let mut in_script = vec![false; n];
    let mut in_style = vec![false; n];
    let safety_pins = compute_safety_pins(stripped, PinMode::Code);

    let mut i = 0;
    if n > 12 && stripped[0].trim() == "---" {
        if let Some(rel_end) = stripped[1..].iter().position(|l| l.trim() == "---") {
            let end = rel_end + 2;
            for flag in &mut in_script[0..end] {
                *flag = true;
            }
            fold_embedded_script_region(stripped, 0, end, &mut keep, &safety_pins, doc_focus);
            i = end;
        }
    }

    while i < n {
        let t = stripped[i].trim();
        let lt = t.to_ascii_lowercase();
        if lt.starts_with("<script") && !lt.contains("</script") {
            let start = i;
            let mut end = i + 1;
            while end < n && !stripped[end].trim().to_ascii_lowercase().starts_with("</script") {
                end += 1;
            }
            if end < n {
                end += 1;
            }
            for flag in &mut in_script[start..end] {
                *flag = true;
            }
            fold_embedded_script_region(stripped, start, end, &mut keep, &safety_pins, doc_focus);
            i = end;
            continue;
        }
        if lt.starts_with("<style") && !lt.contains("</style") {
            let start = i;
            let mut end = i + 1;
            while end < n && !stripped[end].trim().to_ascii_lowercase().starts_with("</style") {
                end += 1;
            }
            if end < n {
                end += 1;
            }
            for flag in &mut in_style[start..end] {
                *flag = true;
            }

            if end >= start + 8 {
                let mut kept_sel = 0usize;
                for k in (start + 1)..(end - 1) {
                    let st = stripped[k].trim();
                    let h = doc_focus.score_text(st);
                    let is_sel = st.ends_with('{') && line_indent(stripped[k]) <= 2 && kept_sel < 6;
                    if is_sel {
                        kept_sel += 1;
                    } else if !safety_pins[k] && !h.has_rare_exact_t3 && h.score < 3.0 {
                        keep[k] = false;
                    }
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    let mut t_idx = 0;
    while t_idx < n {
        if !in_script[t_idx] && !in_style[t_idx] {
            let start = t_idx;
            while t_idx < n && !in_script[t_idx] && !in_style[t_idx] {
                t_idx += 1;
            }
            let span_len = t_idx - start;
            if span_len >= 10 {
                let mut pin_t = vec![false; span_len];
                for r in 0..2.min(span_len) {
                    pin_t[r] = true;
                }
                for r in span_len.saturating_sub(2)..span_len {
                    pin_t[r] = true;
                }
                for r in 0..span_len {
                    let li = start + r;
                    let t = stripped[li].trim();
                    let is_struct_tag = t.starts_with("<section")
                        || t.starts_with("<form")
                        || t.starts_with("<table")
                        || t.starts_with("<dialog")
                        || t.starts_with("<header")
                        || t.starts_with("<footer")
                        || t.starts_with("<nav")
                        || t.starts_with("<main")
                        || t.starts_with("<template")
                        || t.starts_with("</template")
                        || t.starts_with("{#if")
                        || t.starts_with("{:else")
                        || t.starts_with("{/if")
                        || t.starts_with("{#each")
                        || t.starts_with("{/each")
                        || t.starts_with("{#await")
                        || t.contains(" id=")
                        || t.contains("data-testid=");
                    if is_struct_tag || safety_pins[li] {
                        pin_t[r] = true;
                    }
                    if !doc_focus.is_empty() {
                        let h = doc_focus.score_text(t);
                        if h.has_rare_exact_t3 || h.has_rare_t2_or_t3 || h.score >= 2.5 {
                            let lo = r.saturating_sub(2);
                            let hi = (r + 3).min(span_len);
                            for p in &mut pin_t[lo..hi] {
                                *p = true;
                            }
                        }
                    }
                }
                for r in 0..span_len {
                    if !pin_t[r] {
                        keep[start + r] = false;
                    }
                }
            }
        } else {
            t_idx += 1;
        }
    }

    let prot = vec![false; n];
    collapse_inter_fold_blanks(stripped, &mut keep, &prot, false);
    emit_file_with_markers(
        lines,
        stripped,
        &keep,
        &[],
        base_lno,
        gutter_kind,
        Lang::Sfc,
        session,
        slice_base,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unclosed_triple_quote_parity_safety() {
        let mut lines = vec!["    \"\"\""];
        lines.push("    x = compute_value(1)");
        lines.push("    return x");
        lines.push("");
        lines.push("def target_handler(req):");
        for _ in 0..20 {
            lines.push("    step = req.process()");
        }
        lines.push("    return step");
        let hits = vec![LineFocusHit::default(); lines.len()];
        let mut keep = vec![true; lines.len()];
        let _ = fold_long_doc_blocks(&lines, 0, 1, false, &mut keep, &hits);
        assert!(
            keep[4..].iter().all(|&k| k),
            "stray closing triple-quote must never fold subsequent Python code!"
        );
    }

    #[test]
    fn test_it_each_multiline_parsing_and_describe_boundary() {
        let mut src = vec![
            "describe('POST /api/eval/:id/copy', () => {",
            "  it('first test', () => {",
            "    const a = 1;",
            "    const b = 2;",
            "    const c = 3;",
            "    expect(a + b).toBe(c);",
            "  });",
            "  it.each([",
            "    { name: 'alpha', val: 1 },",
            "    { name: 'beta', val: 2 },",
            "  ])('validates %s', ({ val }) => {",
            "    const x = val * 2;",
            "    const y = x + 1;",
            "    const z = y - 1;",
            "    expect(z).toBe(x);",
            "  });",
        ];

        for _ in 0..4 {
            src.push("  it('extra case', () => {");
            src.push("    const k = 1;");
            src.push("    const m = 2;");
            src.push("    expect(k + m).toBe(3);");
            src.push("  });");
        }
        src.push("});");
        let hits = vec![LineFocusHit::default(); src.len()];
        let blocks = parse_brace_blocks(&src, Lang::JsTs, &hits);
        let each_blk = blocks.iter().find(|b| b.start == 7);
        assert!(each_blk.is_some(), "multi-line it.each([ must be parsed as a test block");
        let eb = each_blk.unwrap();
        assert_eq!(eb.sig_end, 11, "sig_end must advance past object array to callback opening brace");
        assert_eq!(eb.end, 16, "end must cover the full it.each callback body");
        assert!(eb.is_test);
    }

    #[test]
    fn test_partial_overlap_never_swallows_edits() {
        let dir = std::env::temp_dir().join(format!("pare-1c-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut sess = Session::new_for_test(dir.clone());
        let model = SalienceModel::load_embedded();

        let mut t1 = String::new();
        for i in 1..=40 {
            t1.push_str(&format!("{}: let v_{} = {};\n", i, i, i));
        }
        let _ = filter_file_read(&t1, Some("src/demo.rs"), Some(1), &mut sess, &model);
        sess.advance_turn();

        let mut t2 = String::new();
        for i in 1..=60 {
            if i == 20 {
                t2.push_str("20: let EDITED_CRITICAL_FIX = 999;\n");
            } else {
                t2.push_str(&format!("{}: let v_{} = {};\n", i, i, i));
            }
        }
        let out2 = filter_file_read(&t2, Some("src/demo.rs"), Some(1), &mut sess, &model);
        assert!(
            out2.contains("EDITED_CRITICAL_FIX"),
            "1c partial overlap must NEVER swallow an edited line!"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_small_test_file_and_mid_file_slice_preserved() {
        let dir = std::env::temp_dir().join(format!("pare-guard-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sess = Session::new_for_test(dir.clone());
        let model = SalienceModel::load_embedded();

        let mut test_src = String::from("describe('eval', () => {\n");
        for i in 0..8 {
            test_src.push_str(&format!("  it('case {}', () => {{\n", i));
            for j in 0..5 {
                test_src.push_str(&format!("    const v{} = {} + {};\n", j, i, j));
            }
            test_src.push_str("    expect(v4).toBeGreaterThan(0);\n  });\n");
        }
        test_src.push_str("});\n");
        let out_t = filter_file_read(&test_src, Some("test/eval.test.ts"), None, &mut sess, &model);
        assert!(out_t.contains("expect(v4).toBeGreaterThan(0);"));
        assert!(!out_t.contains("lines folded"));

        let mut slice_src = String::new();
        for i in 460..540 {
            slice_src.push_str(&format!("{}: let step_{} = compute({});\n", i, i, i));
        }
        let out_s = filter_file_read(&slice_src, Some("src/runner.rs"), None, &mut sess, &model);
        assert_eq!(out_s, slice_src);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_claude_arrow_gutter_detection_tsv_guard_and_delta() {

        let mut arrow_src = String::new();
        let mut lno = 1usize;
        for i in 0..24 {
            let name = if i == 12 { "target_payment_verify" } else { "helper_fn" };
            arrow_src.push_str(&format!("{:>6}→pub fn {}_{}(x: i64) -> i64 {{\n", lno, name, i));
            lno += 1;
            for k in 0..10 {
                arrow_src.push_str(&format!("{:>6}→    let step_{} = x + {};\n", lno, k, k));
                lno += 1;
            }
            arrow_src.push_str(&format!("{:>6}→    step_9\n", lno));
            lno += 1;
            arrow_src.push_str(&format!("{:>6}→}}\n", lno));
            lno += 1;
        }
        let raw_lines: Vec<&str> = arrow_src.lines().collect();
        assert_eq!(detect_gutter_kind(&raw_lines), GutterKind::Arrow);

        let dir = std::env::temp_dir().join(format!("pare-arrow-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sess = Session::new_for_test(dir.clone());
        let model = SalienceModel::load_embedded();
        let q = crate::query::CompiledQuery::build(
            Some("Check target_payment_verify_12 logic"),
            &[],
            Some("src/payments.rs"),
            None,
        );
        let out = filter_file_read_with_query(
            &arrow_src,
            Some("src/payments.rs"),
            None,
            &mut sess,
            &model,
            Some(&q),
        );
        assert!(out.contains("→pub fn target_payment_verify_12("), "arrow gutter must stay verbatim!");
        assert!(out.contains("→    let step_5 = x + 5;"), "focused function body must stay verbatim!");
        assert!(out.contains("pare recall "), "unfocused helpers must fold!");
        assert!(out.len() * 100 / arrow_src.len() < 45, "must achieve >55% reduction on arrow-guttered file");

        let tsv: Vec<&str> = vec![
            "1001\tAlice\t99.5",
            "1002\tBob\t88.0",
            "1005\tCharlie\t77.2",
            "1010\tDana\t91.0",
            "1012\tEve\t84.5",
        ];
        assert_eq!(detect_gutter_kind(&tsv), GutterKind::None);

        let mut old_s = String::new();
        let mut new_s = String::new();
        for i in 1..=60 {
            old_s.push_str(&format!("{:>6}→let line_val_{} = {};\n", i, i, i));
        }
        for i in 1..=61 {
            if i == 10 {
                new_s.push_str("    10→let INSERTED_FIX = 42;\n");
            } else {
                let orig = if i < 10 { i } else { i - 1 };
                new_s.push_str(&format!("{:>6}→let line_val_{} = {};\n", i, orig, orig));
            }
        }
        let old_l: Vec<&str> = old_s.lines().collect();
        let new_l: Vec<&str> = new_s.lines().collect();
        let spans = crate::delta::compute_delta_spans(&old_l, &new_l, 2)
            .expect("shifted N→ lines should produce compact delta spans");
        let unchanged_lines: usize = spans
            .iter()
            .map(|sp| match sp {
                crate::delta::DeltaSpan::Unchanged(a, b) => b - a,
                crate::delta::DeltaSpan::Keep(_, _) => 0,
            })
            .sum();
        assert!(unchanged_lines >= 45, "expected >=45 unchanged lines, got {}", unchanged_lines);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_all_19_fixed_languages_focused_survival_and_compression() {
        let dir = std::env::temp_dir().join(format!("pare-19lang-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let make_block = |prefix: &str, needle: &str, count: usize| -> String {
            let mut s = String::new();
            for i in 0..count {
                let name = if i == 10 { needle } else { "helper" };
                s.push_str(&prefix.replace("{NAME}", &format!("{}_{}", name, i)).replace("{I}", &i.to_string()));
            }
            s
        };

        let cases: Vec<(&str, &str, String)> = vec![
            (
                "src/engine.hs",
                "targetTokenVerify_10",
                make_block(
                    "{NAME} :: Int -> Int\n{NAME} x =\n  let a = x + 1\n      b = a * 2\n      c = b + 3\n      d = c - 4\n      e = d * 5\n      f = e + 6\n      g = f - 7\n  in g + {I}\n\n",
                    "targetTokenVerify",
                    22,
                ),
            ),
            (
                "src/engine.ml",
                "target_token_verify_10",
                make_block(
                    "let {NAME} x =\n  let a = x + 1 in\n  let b = a * 2 in\n  let c = b + 3 in\n  let d = c - 4 in\n  let e = d * 5 in\n  let f = e + 6 in\n  let g = f - 7 in\n  g + {I}\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "src/engine.erl",
                "target_token_verify_10",
                make_block(
                    "{NAME}(X) ->\n    A = X + 1,\n    B = A * 2,\n    C = B + 3,\n    D = C - 4,\n    E = D * 5,\n    F = E + 6,\n    G = F - 7,\n    G + {I}.\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "src/engine.clj",
                "target-token-verify_10",
                make_block(
                    "(defn {NAME} [x]\n  (let [a (+ x 1)\n        b (* a 2)\n        c (+ b 3)\n        d (- c 4)\n        e (* d 5)\n        f (+ e 6)\n        g (- f 7)]\n    (+ g {I})))\n\n",
                    "target-token-verify",
                    22,
                ),
            ),
            (
                "src/Engine.scala",
                "targetTokenVerify_10",
                make_block(
                    "def {NAME}(x: Int): Int =\n  val a = x + 1\n  val b = a * 2\n  val c = b + 3\n  val d = c - 4\n  val e = d * 5\n  val f = e + 6\n  val g = f - 7\n  g + {I}\n\n",
                    "targetTokenVerify",
                    22,
                ),
            ),
            (
                "scripts/engine.pl",
                "target_token_verify_10",
                make_block(
                    "sub {NAME} {\n    my ($x) = @_;\n    my $a = $x + 1;\n    my $b = $a * 2;\n    my $c = $b + 3;\n    my $d = $c - 4;\n    my $e = $d * 5;\n    my $f = $e + 6;\n    return $f + {I};\n}\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "CMakeLists.txt",
                "target_token_verify_10",
                make_block(
                    "function({NAME} arg)\n  set(A \"${arg}_1\")\n  set(B \"${A}_2\")\n  set(C \"${B}_3\")\n  set(D \"${C}_4\")\n  set(E \"${D}_5\")\n  set(F \"${E}_6\")\n  message(STATUS \"${F}_{I}\")\nendfunction()\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "rtl/alu.sv",
                "target_token_verify_10",
                make_block(
                    "module {NAME}(input logic clk, output logic [7:0] out);\n  logic [7:0] a;\n  logic [7:0] b;\n  logic [7:0] c;\n  logic [7:0] d;\n  logic [7:0] e;\n  logic [7:0] f;\n  assign out = a + b + c + d + e + f + {I};\nendmodule\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "web/styles.css",
                "target-token-verify_10",
                make_block(
                    ".{NAME} {\n  display: flex;\n  flex-direction: column;\n  padding: 12px;\n  margin: 8px;\n  border: 1px solid #333;\n  color: #eee;\n  background: #111;\n  z-index: {I};\n}\n\n",
                    "target-token-verify",
                    22,
                ),
            ),
            (
                "web/styles.scss",
                "target-token-verify_10",
                make_block(
                    "@mixin {NAME}($pad) {\n  display: flex;\n  padding: $pad;\n  margin: 8px;\n  border: 1px solid #333;\n  color: #eee;\n  background: #111;\n  z-index: {I};\n}\n\n",
                    "target-token-verify",
                    22,
                ),
            ),
            (
                "nix/flake.nix",
                "target_token_verify_10",
                make_block(
                    "{NAME} = pkgs.stdenv.mkDerivation {\n  pname = \"pkg-{I}\";\n  version = \"1.0\";\n  src = ./src;\n  buildInputs = [ pkgs.openssl ];\n  configurePhase = \"true\";\n  buildPhase = \"make\";\n  installPhase = \"make install\";\n};\n\n",
                    "target_token_verify",
                    22,
                ),
            ),
            (
                "db/migrations.sql",
                "target_token_verify_10",
                make_block(
                    "CREATE TABLE {NAME} (\n  id BIGSERIAL PRIMARY KEY,\n  tenant_id UUID NOT NULL,\n  status TEXT NOT NULL,\n  amount BIGINT NOT NULL,\n  notes TEXT,\n  created_at TIMESTAMPTZ DEFAULT now()\n);\n\n",
                    "target_token_verify",
                    24,
                ),
            ),
            (
                "config/services.yaml",
                "target_token_verify_10",
                make_block(
                    "{NAME}:\n  replicas: 3\n  image: app/svc:{I}\n  port: 8080\n  timeout: 30s\n  retries: 5\n  env: production\n  health: /healthz\n\n",
                    "target_token_verify",
                    24,
                ),
            ),
            (
                "config/app.toml",
                "target_token_verify_10",
                make_block(
                    "[{NAME}]\nreplicas = 3\nport = 8080\ntimeout = 30\nretries = 5\nenv = \"prod\"\nregion = \"us-east\"\nidx = {I}\n\n",
                    "target_token_verify",
                    24,
                ),
            ),
            (
                "config/schema.json",
                "target_token_verify_10",
                format!(
                    "{{\n{}}}\n",
                    (0..24)
                        .map(|i| {
                            let name = if i == 10 { "target_token_verify_10".to_string() } else { format!("helper_{}", i) };
                            format!(
                                "  \"{}\": {{\n    \"replicas\": 3,\n    \"port\": 8080,\n    \"timeout\": 30,\n    \"retries\": 5,\n    \"env\": \"prod\",\n    \"idx\": {}\n  }}{}\n",
                                name,
                                i,
                                if i < 23 { "," } else { "" }
                            )
                        })
                        .collect::<String>()
                ),
            ),
            (
                "web/dashboard.html",
                "target_token_verify_10",
                format!(
                    "<html><body>\n{}</body></html>\n",
                    make_block(
                        "<section id=\"{NAME}\">\n  <h2>Service {NAME}</h2>\n  <p>Latency: 12ms</p>\n  <p>Status: OK</p>\n  <p>Region: us-east</p>\n  <p>Index: {I}</p>\n</section>\n",
                        "target_token_verify",
                        24,
                    )
                ),
            ),
            (
                "Dockerfile",
                "target_token_verify_10",
                make_block(
                    "FROM alpine:3.20 AS {NAME}\nRUN apk add --no-cache curl\nWORKDIR /app/{NAME}\nCOPY . /app/{NAME}\nENV BUILD_IDX={I}\nRUN echo building {NAME}\nRUN chmod +x /app/{NAME}/run.sh\nCMD [\"/app/{NAME}/run.sh\"]\n\n",
                    "target_token_verify",
                    18,
                ),
            ),
            (
                "Makefile",
                "target_token_verify_10",
                make_block(
                    "{NAME}:\n\t@echo start {NAME}\n\t@mkdir -p build/{I}\n\t@cp src/main.c build/{I}/\n\t@cc -O2 build/{I}/main.c -o build/{I}/app\n\t@echo done {NAME}\n\n",
                    "target_token_verify",
                    24,
                ),
            ),
            (
                "contracts/Vault.sol",
                "target_token_verify_10",
                format!(
                    "pragma solidity ^0.8.20;\ncontract Vault {{\n{}}}\n",
                    make_block(
                        "    function {NAME}(uint256 x) external pure returns (uint256) {\n        uint256 a = x + 1;\n        uint256 b = a * 2;\n        uint256 c = b + 3;\n        uint256 d = c - 4;\n        uint256 e = d * 5;\n        return e + {I};\n    }\n\n",
                        "target_token_verify",
                        22,
                    )
                ),
            ),
        ];

        for (path, needle, src) in cases {
            let mut sess = Session::new_for_test(dir.clone());
            sess.boost_focus_from_text(needle, 3.0);
            let ctx = format!("Inspect {} implementation", needle);
            let q = crate::query::CompiledQuery::build(Some(&ctx), &[], Some(path), None);
            let out = filter_file_read_with_query(&src, Some(path), None, &mut sess, &model, Some(&q));
            assert!(
                out.contains(needle),
                "[{}] focused symbol '{}' must survive verbatim!",
                path,
                needle
            );
            let red_pct = 100.0 * (1.0 - out.len() as f64 / src.len() as f64);
            assert!(
                red_pct >= 30.0,
                "[{}] expected >=30% reduction on unfocused siblings, got {:.1}% ({} -> {})",
                path,
                red_pct,
                src.len(),
                out.len()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tier_s_aria_ipynb_and_k8s_managed_fields() {
        let dir = std::env::temp_dir().join(format!("pare-tiers-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut aria = String::from("- document [ref=e1]:\n  - navigation [ref=e2]:\n");
        for i in 0..80 {
            aria.push_str(&format!("    - link \"Nav Item {}\" [ref=e{}]\n", i, i + 10));
        }
        aria.push_str("  - main [ref=e200]:\n");
        aria.push_str("    - button \"Submit Checkout Order\" [ref=e201]\n");
        aria.push_str("    - alert \"Payment token expired\" [ref=e202]\n");
        let mut sess = Session::new_for_test(dir.clone());
        let q = crate::query::CompiledQuery::build(
            Some("Click Submit Checkout Order button"),
            &[],
            Some("snapshot.txt"),
            None,
        );
        let aria_out = filter_file_read_with_query(&aria, Some("snapshot.txt"), None, &mut sess, &model, Some(&q));
        assert!(aria_out.contains("Submit Checkout Order"));
        assert!(aria_out.contains("Payment token expired"));
        assert!(aria_out.len() * 100 / aria.len() < 45);

        let mut nb = String::from("{\n  \"nbformat\": 4,\n  \"cells\": [\n    {\n      \"cell_type\": \"code\",\n      \"source\": [\"def train_model():\\n\", \"    return 42\\n\"],\n      \"outputs\": [\n        {\n          \"data\": {\n            \"image/png\": \"");
        nb.push_str(&"A".repeat(4000));
        nb.push_str("\"\n          }\n        }\n      ]\n    }\n  ]\n}\n");
        let mut sess2 = Session::new_for_test(dir.clone());
        let nb_out = filter_file_read_with_query(&nb, Some("analysis.ipynb"), None, &mut sess2, &model, None);
        assert!(nb_out.contains("def train_model():"));
        assert!(!nb_out.contains(&"A".repeat(200)));
        assert!(nb_out.contains("pare recall "));

        let mut k8s = String::from("apiVersion: v1\nkind: Pod\nmetadata:\n  name: api-pod\n  managedFields:\n");
        for i in 0..70 {
            k8s.push_str(&format!("    - manager: kube-controller-{}\n      operation: Update\n", i));
        }
        k8s.push_str("spec:\n  containers:\n    - name: api\n      readinessProbe:\n        httpGet:\n          path: /readyz\n          port: 8080\n");
        let mut sess3 = Session::new_for_test(dir.clone());
        let q3 = crate::query::CompiledQuery::build(
            Some("Why is readinessProbe failing?"),
            &[],
            Some("pod.yaml"),
            None,
        );
        let k8s_out = filter_file_read_with_query(&k8s, Some("pod.yaml"), None, &mut sess3, &model, Some(&q3));
        assert!(k8s_out.contains("readinessProbe:"));
        assert!(k8s_out.contains("/readyz"));
        assert!(!k8s_out.contains("kube-controller-50"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dual_head_neural_coupling_changes_code_pruning() {
        let dir = std::env::temp_dir().join(format!("pare-couple-code-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let real_model = SalienceModel::load_embedded();
        let mut flat_model = SalienceModel::load_embedded();
        flat_model.loaded = false;

        let mut src = String::new();
        for f in 0..10 {
            if f == 7 {
                src.push_str("pub fn verify_settlement_signature(payload: &[u8], sig: &[u8]) -> Result<bool, AuthError> {\n");
                src.push_str("    if payload.is_empty() || sig.len() != 32 {\n");
                src.push_str("        return Err(AuthError::InvalidSignatureLength);\n");
                src.push_str("    }\n");
                src.push_str("    let expected = compute_hmac_sha256(payload)?;\n");
                src.push_str("    if !constant_time_eq(&expected, sig) {\n");
                src.push_str("        return Err(AuthError::SignatureMismatch);\n");
                src.push_str("    }\n");
                src.push_str("    Ok(true)\n");
                src.push_str("}\n\n");
            } else {
                src.push_str(&format!("fn pad_helper_{}(v: usize) -> usize {{\n", f));
                for k in 0..27 {
                    src.push_str(&format!("    let x_{} = v + {};\n", k, k));
                }
                src.push_str("    v\n}\n\n");
            }
        }

        let mut sess_real = Session::new_for_test(dir.join("real"));
        let mut sess_flat = Session::new_for_test(dir.join("flat"));

        let out_real = filter_file_read(&src, Some("src/auth.rs"), None, &mut sess_real, &real_model);
        let out_flat = filter_file_read(&src, Some("src/auth.rs"), None, &mut sess_flat, &flat_model);

        assert_ne!(
            out_real, out_flat,
            "PARM dual-head coupling must genuinely change code_fold output vs flat/unloaded model"
        );
        assert!(out_real.contains("verify_settlement_signature"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_wave3_sibling_coalescing_and_template_family_boilerplate() {
        let dir = std::env::temp_dir().join(format!("pare-w3-tmpl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut py = String::new();
        for i in 1..=30 {
            py.push_str(&format!(
                "def compute_metric_{:02}(values):\n    total = 0\n    for v in values:\n        total += v * {}\n    bonus = total + {}\n    return bonus\n\n",
                i, i, i
            ));
        }
        py.push_str("def compute_refund_amount(subtotal, tax_rate):\n    raw = subtotal * (1 + tax_rate)\n    return round(raw, 2)\n");
        let mut s1 = Session::new_for_test(dir.join("py"));
        let q1 = crate::query::CompiledQuery::build(
            Some("fix compute_refund_amount rounding"),
            &[],
            Some("billing/refunds.py"),
            None,
        );
        let out_py = filter_file_read_with_query(&py, Some("billing/refunds.py"), None, &mut s1, &model, Some(&q1));
        assert!(out_py.contains("def compute_refund_amount("), "focused function must stay verbatim");
        assert!(out_py.contains("return round(raw, 2)"), "focused body must stay verbatim");
        let marker_cnt = out_py.matches("| pare recall ").count();
        assert!(
            marker_cnt >= 1 && marker_cnt <= 2,
            "30 contiguous unfocused sibling functions must coalesce into 1-2 markers (got {}):\n{}",
            marker_cnt,
            out_py
        );

        let mut tf = String::from("terraform {\n  required_version = \">= 1.6\"\n}\n\n");
        for i in 1..=24 {
            tf.push_str(&format!(
                "resource \"aws_s3_bucket\" \"internal_artifact_{:02}\" {{\n  bucket = \"corp-internal-artifact-{:02}\"\n}}\n\nresource \"aws_s3_bucket_public_access_block\" \"internal_artifact_{:02}\" {{\n  bucket = aws_s3_bucket.internal_artifact_{:02}.id\n  block_public_acls = true\n  block_public_policy = true\n}}\n\n",
                i, i, i, i
            ));
        }
        tf.push_str("resource \"aws_s3_bucket_public_access_block\" \"customer_exports\" {\n  bucket = aws_s3_bucket.customer_exports.id\n  block_public_acls = false\n  block_public_policy = false\n}\n");
        let mut s2 = Session::new_for_test(dir.join("tf"));
        let q2 = crate::query::CompiledQuery::build(
            Some("Audit aws_s3_bucket_public_access_block drift in main.tf"),
            &[],
            Some("infra/main.tf"),
            None,
        );
        let out_tf = filter_file_read_with_query(&tf, Some("infra/main.tf"), None, &mut s2, &model, Some(&q2));
        assert!(out_tf.contains("customer_exports") && out_tf.contains("block_public_acls = false"));
        assert!(
            out_tf.len() * 100 < tf.len() * 25,
            "48 repetitive HCL blocks must compress >75% (got {} -> {}):\n{}",
            tf.len(),
            out_tf.len(),
            out_tf
        );

        let mut yaml = String::from("apiVersion: networking.k8s.io/v1\nkind: NetworkPolicy\nmetadata:\n  name: api-netpol\nspec:\n  ingress:\n    - from:\n");
        for i in 1..=20 {
            yaml.push_str(&format!(
                "        - podSelector:\n            matchLabels:\n              team: service-{:02}\n",
                i
            ));
        }
        yaml.push_str("        - podSelector:\n            matchLabels:\n              team: payments-gateway\n");
        let mut s3 = Session::new_for_test(dir.join("yaml"));
        let q3 = crate::query::CompiledQuery::build(
            Some("Check network_policy.yaml ingress service access"),
            &[],
            Some("k8s/network_policy.yaml"),
            None,
        );
        let out_yaml = filter_file_read_with_query(&yaml, Some("k8s/network_policy.yaml"), None, &mut s3, &model, Some(&q3));
        assert!(out_yaml.contains("payments-gateway"), "unique YAML outlier must stay verbatim");
        assert!(out_yaml.contains("| pare recall "), "repetitive YAML siblings must coalesce");
        assert!(out_yaml.len() * 100 < yaml.len() * 45);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w4_3_compact_json_array_and_inline_base64_svg() {
        let dir = std::env::temp_dir().join(format!("pare-w43-json-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut arr = String::from("[");
        for i in 1..=70 {
            if i > 1 {
                arr.push(',');
            }
            if i == 29 {
                arr.push_str(
                    "{\"id\":29,\"sku\":\"billing_job\",\"status\":\"error\",\"error\":\"card_declined\",\"latency_ms\":412}",
                );
            } else if i == 44 {
                arr.push_str(
                    "{\"id\":44,\"sku\":\"quantum_widget\",\"status\":\"ok\",\"error\":null,\"latency_ms\":21}",
                );
            } else {
                arr.push_str(&format!(
                    "{{\"id\":{},\"sku\":\"standard_item_{:03}\",\"status\":\"ok\",\"error\":null,\"latency_ms\":{}}}",
                    i,
                    i,
                    15 + (i % 5)
                ));
            }
        }
        arr.push(']');
        assert!(arr.len() > 4096);

        let mut sess = Session::new_for_test(dir.join("arr"));
        let q = crate::query::CompiledQuery::build(
            Some("Check quantum_widget status in orders response"),
            &[],
            Some("orders.json"),
            None,
        );
        let out = filter_file_read_with_query(&arr, Some("orders.json"), None, &mut sess, &model, Some(&q));
        assert!(out.contains("\"id\":1,"), "first item must stay verbatim");
        assert!(out.contains("\"id\":2,"), "second item must stay verbatim");
        assert!(out.contains("\"id\":70,"), "last item must stay verbatim");
        assert!(out.contains("card_declined"), "error item must stay verbatim");
        assert!(out.contains("quantum_widget"), "query-focused item must stay verbatim");
        assert!(!out.contains("standard_item_015"), "normal middle items must fold");
        assert!(out.contains("pare recall h"), "must emit lossless recall handle");
        assert!(out.len() * 100 < arr.len() * 25, "expected >75% reduction, got {} -> {}", arr.len(), out.len());

        let h_start = out.find("pare recall ").unwrap() + 12;
        let handle: String = out[h_start..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        sess.save();
        let restored = Session::get_blob_in_dir(&dir.join("arr"), &handle)
            .expect("recall handle must exist");
        assert_eq!(restored, arr, "recalled compact JSON must match byte-for-byte");

        let b64_payload = "A".repeat(900);
        let svg_path = "M10 10 L90 90 ".repeat(90);
        let html = format!(
            "<html>\n<body>\n<h1>Report</h1>\n<img src=\"data:image/png;base64,{}\" />\n<svg viewBox=\"0 0 100 100\"><path d=\"{}\" /></svg>\n<p>Status: READY</p>\n</body>\n</html>",
            b64_payload, svg_path
        );
        let mut sess2 = Session::new_for_test(dir.join("media"));
        let hout = filter_file_read_with_query(&html, Some("report.html"), None, &mut sess2, &model, None);
        assert!(hout.contains("<h1>Report</h1>"));
        assert!(hout.contains("<p>Status: READY</p>"));
        assert!(!hout.contains(&"A".repeat(120)), "base64 blob must fold");
        assert!(!hout.contains("M10 10 L90 90 M10 10"), "giant inline svg must fold");
        assert!(hout.contains("inline base64"), "base64 fold marker expected");
        assert!(hout.contains("inline svg"), "svg fold marker expected");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w4_6_openapi_ref_2hop_bfs_and_prisma_schema_pruner() {
        let dir = std::env::temp_dir().join(format!("pare-w46-oa-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut oa = String::from(
            "openapi: 3.1.0\ninfo:\n  title: Payments API\n  version: 2.0.0\npaths:\n",
        );
        for i in 1..=12 {
            oa.push_str(&format!(
                "  /v1/resource_{:02}:\n    get:\n      summary: Fetch resource {}\n      responses:\n        '200':\n          content:\n            application/json:\n              schema:\n                $ref: '#/components/schemas/Resource{:02}'\n",
                i, i, i
            ));
        }
        oa.push_str(
            "  /v1/refunds:\n    post:\n      summary: Issue customer refund\n      requestBody:\n        content:\n          application/json:\n            schema:\n              $ref: '#/components/schemas/RefundRequest'\n      responses:\n        '200':\n          description: Refund created\n",
        );
        oa.push_str("components:\n  schemas:\n");
        for i in 1..=12 {
            oa.push_str(&format!(
                "    Resource{:02}:\n      type: object\n      properties:\n        id:\n          type: string\n        label:\n          type: string\n",
                i
            ));
        }
        oa.push_str(
            "    RefundRequest:\n      type: object\n      properties:\n        payment_id:\n          type: string\n        amount:\n          $ref: '#/components/schemas/MoneyAmount'\n    MoneyAmount:\n      type: object\n      properties:\n        currency:\n          type: string\n        cents:\n          type: integer\n",
        );
        assert!(oa.lines().count() >= 120);

        let mut sess = Session::new_for_test(dir.join("oa"));
        let q = crate::query::CompiledQuery::build(
            Some("Inspect /v1/refunds request payload schema"),
            &[],
            Some("openapi.yaml"),
            None,
        );
        let out = filter_file_read_with_query(&oa, Some("openapi.yaml"), None, &mut sess, &model, Some(&q));
        assert!(out.contains("/v1/refunds:"), "matched endpoint must stay verbatim");
        assert!(out.contains("RefundRequest:"), "1-hop $ref schema must stay verbatim");
        assert!(out.contains("MoneyAmount:") && out.contains("cents:"), "2-hop transitive $ref schema must stay verbatim");
        assert!(!out.contains("Resource06:"), "unrelated schema must fold");
        assert!(!out.contains("/v1/resource_06:"), "unrelated endpoint must fold");
        assert!(out.contains("pare recall h"));
        assert!(
            out.len() * 100 < oa.len() * 35,
            "expected >65% cut on OpenAPI spec, got {} -> {}\n---OUT---\n{}",
            oa.len(),
            out.len(),
            out
        );

        let mut pr = String::from("datasource db {\n  provider = \"postgresql\"\n  url = env(\"DATABASE_URL\")\n}\n\n");
        for i in 1..=14 {
            pr.push_str(&format!(
                "model AuditBucket{:02} {{\n  id String @id\n  tenantId String\n  payload String\n  createdAt DateTime @default(now())\n  updatedAt DateTime @updatedAt\n  checksum String\n}}\n\n",
                i
            ));
        }
        pr.push_str("model Invoice {\n  id String @id\n  items LineItem[]\n  totalCents Int\n}\n\n");
        pr.push_str("model LineItem {\n  id String @id\n  invoiceId String\n  currency CurrencyCode\n  unitCents Int\n}\n\n");
        pr.push_str("enum CurrencyCode {\n  USD\n  EUR\n  GBP\n}\n");
        assert!(pr.lines().count() >= 120);

        let mut sess2 = Session::new_for_test(dir.join("prisma"));
        let q2 = crate::query::CompiledQuery::build(
            Some("Check Invoice model definition in schema.prisma"),
            &[],
            Some("prisma/schema.prisma"),
            None,
        );
        let pout = filter_file_read_with_query(&pr, Some("prisma/schema.prisma"), None, &mut sess2, &model, Some(&q2));
        assert!(pout.contains("model Invoice"), "matched Prisma model must stay verbatim");
        assert!(pout.contains("model LineItem"), "1-hop Prisma relation must stay verbatim");
        assert!(pout.contains("enum CurrencyCode"), "2-hop Prisma enum must stay verbatim");
        assert!(!pout.contains("AuditBucket07"), "unrelated Prisma model must fold");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w4_6_aria_subtree_hashing_collapses_cards() {
        let dir = std::env::temp_dir().join(format!("pare-w46-aria-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut aria = String::from("- document [ref=e1]:\n  - main [ref=e2]:\n    - list [ref=e3]:\n");
        for i in 1..=25 {
            if i == 14 {
                aria.push_str("      - listitem [ref=e140] [selected]:\n        - heading \"Selected Pro Monitor\" [ref=e141]\n        - text \"$599\"\n        - button \"Add to cart\" [ref=e142]\n");
            } else if i == 19 {
                aria.push_str("      - listitem [ref=e190]:\n        - heading \"Quantum Keyboard\" [ref=e191]\n        - text \"$199\"\n        - button \"Add to cart\" [ref=e192]\n");
            } else {
                aria.push_str(&format!(
                    "      - listitem [ref=e{}]:\n        - heading \"Catalog Item {:02}\" [ref=e{}]\n        - text \"$49\"\n        - button \"Add to cart\" [ref=e{}]\n",
                    i * 10,
                    i,
                    i * 10 + 1,
                    i * 10 + 2
                ));
            }
        }
        let mut sess = Session::new_for_test(dir.clone());
        let q = crate::query::CompiledQuery::build(
            Some("Click Quantum Keyboard in catalog"),
            &[],
            Some("snapshot.txt"),
            None,
        );
        let out = filter_file_read_with_query(&aria, Some("snapshot.txt"), None, &mut sess, &model, Some(&q));
        assert!(out.contains("Catalog Item 01"), "first card exemplar must stay");
        assert!(out.contains("Catalog Item 02"), "second card exemplar must stay");
        assert!(out.contains("Catalog Item 25"), "last card exemplar must stay");
        assert!(out.contains("Selected Pro Monitor"), "[selected] card must stay verbatim");
        assert!(out.contains("Quantum Keyboard"), "query-focused card must stay verbatim");
        assert!(!out.contains("Catalog Item 08"), "middle repetitive card subtree must collapse completely");
        assert!(out.len() * 100 < aria.len() * 38, "expected >62% cut on 25 cards, got {} -> {}", aria.len(), out.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_swift_struct_method_container_folds_unfocused_methods() {
        let dir = std::env::temp_dir().join(format!("pare-swift-struct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut src = String::from("import Foundation\n\nstruct SyncCoordinator {\n    let tenantId: String\n\n");
        for i in 1..=20 {
            let name = if i == 13 {
                "reconcilePendingCursor".to_string()
            } else {
                format!("syncStep_{:02}", i)
            };
            src.push_str(&format!(
                "    func {}(batch: Int) -> Int {{\n        let a = batch + {}\n        let b = a * 2\n        let c = b + 3\n        let d = c - 1\n        return d\n    }}\n\n",
                name, i
            ));
        }
        src.push_str("}\n");

        let mut sess = Session::new_for_test(dir.clone());
        let q = crate::query::CompiledQuery::build(
            Some("Inspect reconcilePendingCursor in SyncCoordinator.swift"),
            &[],
            Some("Sources/SyncCoordinator.swift"),
            None,
        );
        let out = filter_file_read_with_query(
            &src,
            Some("Sources/SyncCoordinator.swift"),
            None,
            &mut sess,
            &model,
            Some(&q),
        );
        assert!(out.contains("reconcilePendingCursor"), "focused Swift method must stay verbatim");
        assert!(
            out.len() * 100 < src.len() * 45,
            "Swift struct with 20 methods must compress >55%, got {} -> {}:\n{}",
            src.len(),
            out.len(),
            out
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w5_u1_multiline_raw_strings_const_walls_and_body_pin_windowing() {
        let dir = std::env::temp_dir().join(format!("pare-w5-u1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut go_src = String::from("package store\n\nimport (\n\t\"context\"\n\t\"database/sql\"\n)\n\n");

        for i in 1..=10 {
            go_src.push_str(&format!(
                "// defaultPoolParam{:02} configures routine pool backoff tuning.\nconst defaultPoolParam{:02} = {}\n\n",
                i, i, i * 10
            ));
        }

        go_src.push_str("const schemaSQL = `\nCREATE TABLE IF NOT EXISTS audit_events (\n");
        for i in 1..=65 {
            go_src.push_str(&format!("    col_{:02} TEXT NOT NULL DEFAULT '',\n", i));
        }
        go_src.push_str("    created_at TIMESTAMP NOT NULL\n);\n`\n\n");

        go_src.push_str(
            "func computeMedianScale(vals []float64) float64 {\n\tif len(vals) == 0 {\n\t\treturn 0\n\t}\n\treturn vals[len(vals)/2] * 1.4826\n}\n\n",
        );

        go_src.push_str("func selectBestPartition(data []float64) int {\n");
        for i in 1..=20 {
            go_src.push_str(&format!("\tacc{} := float64({}) * 1.1\n\t_ = acc{}\n", i, i, i));
        }
        go_src.push_str("\tscale := computeMedianScale(data)\n\tif scale > 10.0 {\n\t\treturn 1\n\t}\n");
        for i in 21..=40 {
            go_src.push_str(&format!("\ttail{} := float64({}) * 2.2\n\t_ = tail{}\n", i, i, i));
        }
        go_src.push_str("\treturn 0\n}\n\n");

        for i in 1..=35 {
            go_src.push_str(&format!(
                "func helperRoutine{:02}(x int) int {{\n\ta := x + {}\n\tb := a * 2\n\tc := b - 1\n\treturn c\n}}\n\n",
                i, i
            ));
        }
        assert!(go_src.lines().count() > 420);

        let mut sess = Session::new_for_test(dir.join("go"));
        let q = crate::query::CompiledQuery::build(
            Some("Check computeMedianScale implementation in store.go"),
            &[],
            Some("pkg/store.go"),
            None,
        );
        let out = filter_file_read_with_query(&go_src, Some("pkg/store.go"), None, &mut sess, &model, Some(&q));
        assert!(out.contains("func computeMedianScale(vals []float64)"), "primary pin must stay verbatim");
        assert!(out.contains("return vals[len(vals)/2] * 1.4826"), "primary pin body must stay verbatim");
        assert!(out.contains("const schemaSQL = `"), "raw string opening line must stay verbatim");
        assert!(!out.contains("col_35 TEXT NOT NULL"), "middle of giant Go raw backtick string must fold");
        assert!(!out.contains("defaultPoolParam06 = 60"), "unfocused Go const wall must fold");
        assert!(out.contains("scale := computeMedianScale(data)"), "focused callsite in secondary body_pin must stay");
        assert!(!out.contains("acc12 := float64(12)"), "unfocused region of secondary body_pin must window");
        assert!(out.contains("pare recall h"));

        let mut py = String::from("import sqlite3\n\nDDL_SCRIPT = \"\"\"\nCREATE TABLE ledger (\n");
        for i in 1..=30 {
            py.push_str(&format!("    field_{:02} TEXT,\n", i));
        }
        py.push_str("    special_needle_col INTEGER\n);\n\"\"\"\n\ndef run_query():\n    return 1\n");
        for i in 1..=45 {
            py.push_str(&format!("\ndef filler_{:02}(x):\n    y = x + {}\n    z = y * 2\n    return z\n", i, i));
        }
        let mut sess_py = Session::new_for_test(dir.join("py"));
        let q_py = crate::query::CompiledQuery::build(
            Some("Locate special_needle_col in migration.py"),
            &[],
            Some("migration.py"),
            None,
        );
        let out_py = filter_file_read_with_query(&py, Some("migration.py"), None, &mut sess_py, &model, Some(&q_py));
        assert!(out_py.contains("DDL_SCRIPT = \"\"\""), "triple-quote opener must stay");
        assert!(out_py.contains("special_needle_col INTEGER"), "focused line inside triple-quoted string must stay");
        assert!(!out_py.contains("field_15 TEXT"), "unfocused interior of triple-quoted string must fold");

        let mut rs = String::from("pub const GRAPHQL_SDL: &str = r#\"\ntype Query {\n");
        for i in 1..=30 {
            rs.push_str(&format!("  metric_{:02}: Int!\n", i));
        }
        rs.push_str("}\n\"#;\n\npub fn active_handler() -> usize {\n    42\n}\n");
        for i in 1..=45 {
            rs.push_str(&format!("\npub fn unused_fn_{:02}(v: usize) -> usize {{\n    let a = v + {};\n    let b = a * 2;\n    b\n}}\n", i, i));
        }
        let mut sess_rs = Session::new_for_test(dir.join("rs"));
        let q_rs = crate::query::CompiledQuery::build(
            Some("Inspect active_handler in schema.rs"),
            &[],
            Some("src/schema.rs"),
            None,
        );
        let out_rs = filter_file_read_with_query(&rs, Some("src/schema.rs"), None, &mut sess_rs, &model, Some(&q_rs));
        assert!(out_rs.contains("pub const GRAPHQL_SDL: &str = r#\""), "Rust raw string opener must stay");
        assert!(!out_rs.contains("metric_18: Int!"), "unfocused Rust raw string interior must fold");
        assert!(out_rs.contains("pub fn active_handler()"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w5_u2_markdown_two_level_redundancy_and_section_coalescing() {
        let dir = std::env::temp_dir().join(format!("pare-w5-u2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut roadmap = String::from("# Q4 Engineering Roadmap\n\nSummary of Q4 initiatives.\n\n");
        for i in 1..=20 {
            roadmap.push_str(&format!(
                "## Initiative {:02}: Dashboard Polish Track {:02}\nOwner: Platform Team {:02}\nMilestone: M{}\nStatus: Planned\nNotes: Routine visual polish for track {:02} widgets.\n\n",
                i, i, i, (i % 4) + 1, i
            ));
        }
        roadmap.push_str(
            "## Initiative 22: Zero-Downtime Billing Cutover (ENG-884)\nOwner: Payments Core\nMilestone: M2\nStatus: Blocked\nNotes: Requires dual-write ledger verification before cutover.\n\n",
        );
        let mut s1 = Session::new_for_test(dir.join("roadmap"));
        let q1 = crate::query::CompiledQuery::build(
            Some("Audit Owner Milestone Status across Q4 roadmap initiatives"),
            &[],
            Some("q4_roadmap.md"),
            None,
        );
        let out_rm = filter_file_read_with_query(&roadmap, Some("q4_roadmap.md"), None, &mut s1, &model, Some(&q1));
        assert!(out_rm.contains("Initiative 01:"), "1st boilerplate exemplar must stay verbatim");
        assert!(out_rm.contains("ENG-884") && out_rm.contains("dual-write ledger"), "unique minority outlier section must stay verbatim");
        assert!(!out_rm.contains("Initiative 14:"), "middle boilerplate section must fold despite ubiquitous query words");
        assert!(out_rm.len() * 100 < roadmap.len() * 35, "expected >65% cut on roadmap, got {} -> {}:\n{}", roadmap.len(), out_rm.len(), out_rm);

        let mut msa = String::from("# Master Services Agreement\n\n");
        let sec_meta = [
            ("Definitions", "1.1 Defined service scope covers API gateway uptime and commercial liability cap."),
            ("Payment Terms", "2.1 Net thirty invoicing schedule applies with commercial liability cap adjustments."),
            ("Data Processing", "3.1 Subprocessor registry notice period is thirty days under commercial liability cap."),
            ("Confidentiality", "4.1 Proprietary benchmark metrics remain confidential under commercial liability cap."),
            ("Indemnification", "5.1 Intellectual property indemnity excludes customer modifications beyond liability cap."),
            ("Termination", "6.1 Either party may terminate for uncured breach after sixty days commercial liability cap notice."),
        ];
        for (idx, (title, unique_clause)) in sec_meta.iter().enumerate() {
            let sec = idx + 1;
            msa.push_str(&format!("## Section {}: {}\n\n{}\n\n", sec, title, unique_clause));
            for sub in 2..=5 {
                msa.push_str(&format!(
                    "{}.{} Each party shall maintain commercially reasonable administrative, technical, and physical safeguards to protect confidential information in accordance with industry standards.\n\n",
                    sec, sub
                ));
            }
        }
        let mut s2 = Session::new_for_test(dir.join("msa"));
        let q2 = crate::query::CompiledQuery::build(
            Some("Review commercial liability cap clauses in msa.md"),
            &[],
            Some("msa.md"),
            None,
        );
        let out_msa = filter_file_read_with_query(&msa, Some("msa.md"), None, &mut s2, &model, Some(&q2));
        assert!(out_msa.contains("1.1 Defined service scope"), "unique clause 1.1 must stay");
        assert!(out_msa.contains("6.1 Either party may terminate"), "unique clause 6.1 must stay");
        assert!(out_msa.contains("1.2 Each party shall maintain"), "1st global boilerplate exemplar must stay");
        assert!(!out_msa.contains("5.3 Each party shall maintain"), "repeated boilerplate paragraph must fold");
        assert!(out_msa.contains("pare recall h"));
        assert!(out_msa.len() * 100 < msa.len() * 55, "expected >45% cut on MSA boilerplate, got {} -> {}:\n{}", msa.len(), out_msa.len(), out_msa);

        let mut rfc = String::from("# Architecture RFC\n\nOverview of distributed gateway.\n\n");
        let rfc_secs = [
            ("1. Background", "Legacy gateway routed all regional ingress through a single active proxy pool."),
            ("2. Multi-Region Topology", "Regional edge nodes terminate TLS and forward gRPC frames over private links."),
            ("3. Redis Caching Layer", "Ephemeral session metadata is cached locally with a sixty second expiration."),
            ("4. Telemetry Pipeline", "Structured OpenTelemetry spans batch asynchronously every five seconds."),
            ("5. Migration Rollout", "Canary traffic shifts gradually in ten percent increments across zones."),
            ("6. Observability", "Dashboards track tail latency histograms and saturation percentiles."),
        ];
        for (hdr, body) in rfc_secs {
            rfc.push_str(&format!(
                "## {}\n\n{}\nOperational notes describe routine deployment procedures for this subsystem.\nNo query-matched configuration changes are required here.\n\n",
                hdr, body
            ));
        }
        rfc.push_str("## 7. Token Bucket Rate Limiter\n\nThe token bucket enforces 500 req/s burst limits per tenant key.\n");
        assert!(rfc.lines().count() > 40);
        let mut s3 = Session::new_for_test(dir.join("rfc"));
        let q3 = crate::query::CompiledQuery::build(
            Some("Check Token Bucket Rate Limiter burst limits in rfc.md"),
            &[],
            Some("rfc.md"),
            None,
        );
        let out_rfc = filter_file_read_with_query(&rfc, Some("rfc.md"), None, &mut s3, &model, Some(&q3));
        assert!(out_rfc.contains("Token Bucket Rate Limiter"), "focused section must stay");
        assert!(out_rfc.contains("500 req/s burst limits"), "focused content must stay");
        assert!(out_rfc.contains("sections: 1. Background"), "coalesced summary should list folded headings:\n{}", out_rfc);
        assert_eq!(out_rfc.matches("| pare recall ").count(), 1, "6 contiguous unfocused sections must coalesce into 1 marker:\n{}", out_rfc);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w5_u3_pretty_and_compact_json_array_with_valid_rfc8259_sentinels() {
        let dir = std::env::temp_dir().join(format!("pare-w5-u3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut pretty = String::from("{\n  \"service\": \"checkout-gateway\",\n  \"items\": [\n");
        for i in 1..=20 {
            let comma = if i < 20 { "," } else { "" };
            let (status, lat) = if i == 9 {
                ("DEGRADED", 24)
            } else if i == 15 {
                ("OK", 9850)
            } else {
                ("OK", 20 + (i % 4))
            };
            pretty.push_str(&format!(
                "    {{\n      \"id\": {},\n      \"name\": \"worker-node-{:02}\",\n      \"status\": \"{}\",\n      \"latency_ms\": {}\n    }}{}\n",
                i, i, status, lat, comma
            ));
        }
        pretty.push_str("  ]\n}\n");

        let mut s1 = Session::new_for_test(dir.join("pretty"));
        let q1 = crate::query::CompiledQuery::build(
            Some("Inspect status and latency_ms anomalies in tool_output.json"),
            &[],
            Some("tool_output.json"),
            None,
        );
        let out = filter_file_read_with_query(&pretty, Some("tool_output.json"), None, &mut s1, &model, Some(&q1));
        assert!(out.contains("\"service\": \"checkout-gateway\""), "wrapper key must stay verbatim");
        assert!(out.contains("worker-node-01") && out.contains("worker-node-02"), "first 2 items must stay");
        assert!(out.contains("worker-node-20"), "last item must stay");
        assert!(out.contains("worker-node-09") && out.contains("\"DEGRADED\""), "minority status item must stay");
        assert!(out.contains("worker-node-15") && out.contains("9850"), "numeric MAD outlier must stay");
        assert!(!out.contains("worker-node-05"), "normal middle item must fold despite ubiquitous query key 'status'");
        assert!(out.contains("[... "), "canonical pare marker expected:\n{}", out);
        assert!(out.contains("pare recall h"));
        assert!(out.len() * 100 < pretty.len() * 48, "expected >52% cut on pretty JSON array, got {} -> {}:\n{}", pretty.len(), out.len(), out);

        let guttered: String = pretty
            .lines()
            .enumerate()
            .map(|(idx, l)| format!("{:>4}→{}", idx + 1, l))
            .collect::<Vec<_>>()
            .join("\n");
        let mut s2 = Session::new_for_test(dir.join("gutter"));
        let out_g = filter_file_read_with_query(&guttered, Some("tool_output.json"), None, &mut s2, &model, Some(&q1));
        assert!(out_g.contains("→    {"), "gutter must stay intact on surviving lines");
        assert!(out_g.contains("\"DEGRADED\"") && out_g.contains("9850"), "anomalies must survive guttered JSON fold");
        assert!(!out_g.contains("worker-node-05"), "normal middle item must fold in guttered JSON");
        assert!(out_g.contains("pare recall h"));

        let mut compact = String::from("{\"rows\":[");
        for i in 1..=60 {
            if i > 1 {
                compact.push(',');
            }
            if i == 31 {
                compact.push_str("{\"id\":31,\"status\":\"failed\",\"error\":\"timeout\"}");
            } else {
                compact.push_str(&format!(
                    "{{\"id\":{},\"status\":\"ok\",\"name\":\"item_{:03}_payload_padding\"}}",
                    i, i
                ));
            }
        }
        compact.push_str("]}");
        let mut s3 = Session::new_for_test(dir.join("compact"));
        let out_c = filter_file_read_with_query(&compact, Some("rows.json"), None, &mut s3, &model, None);
        assert!(out_c.contains("\"error\":\"timeout\""), "error item must survive");
        assert!(out_c.contains("[... ") && out_c.contains("pare recall h"), "canonical pare recall marker expected:\n{}", out_c);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_w5_u5_k8s_yaml_outer_first_ancestor_repair_and_toml_hcl() {
        let dir = std::env::temp_dir().join(format!("pare-w5-u5-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let model = SalienceModel::load_embedded();

        let mut k8s = String::from(
            "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: payments-api\nspec:\n  template:\n    spec:\n      containers:\n        - name: payments-app\n          image: registry.corp/payments:v4.2\n          readinessProbe:\n            httpGet:\n              path: /healthz/ready\n              port: 8080\n            initialDelaySeconds: 5\n",
        );
        for sc in 1..=4 {
            k8s.push_str(&format!(
                "        - name: telemetry-sidecar-{}\n          image: registry.corp/telemetry:v1.0\n          env:\n",
                sc
            ));
            for opt in 1..=11 {
                k8s.push_str(&format!(
                    "            - name: SIDECAR_{}_OPT_{:02}\n              value: \"enabled\"\n",
                    sc, opt
                ));
            }
        }
        let mut s1 = Session::new_for_test(dir.join("k8s"));
        let q1 = crate::query::CompiledQuery::build(
            Some("Debug readinessProbe on payments-app in deployment.yaml"),
            &[],
            Some("k8s/deployment.yaml"),
            None,
        );
        let out_k8s = filter_file_read_with_query(&k8s, Some("k8s/deployment.yaml"), None, &mut s1, &model, Some(&q1));
        assert!(out_k8s.contains("readinessProbe:") && out_k8s.contains("/healthz/ready"), "focused probe must stay verbatim");
        assert!(out_k8s.contains("containers:"), "ancestor containers: header must stay verbatim");
        assert!(out_k8s.contains("- name: telemetry-sidecar-1"), "1st sidecar exemplar must stay");
        assert!(!out_k8s.contains("SIDECAR_2_OPT_01"), "folded sidecar-2 must NOT leak orphaned inner env exemplar:\n{}", out_k8s);
        assert!(!out_k8s.contains("SIDECAR_3_OPT_01"), "folded sidecar-3 must NOT leak orphaned inner env exemplar:\n{}", out_k8s);
        assert!(!out_k8s.contains("- name: telemetry-sidecar-3"), "duplicate sidecar-3 must fold");
        assert!(out_k8s.contains("pare recall h"));

        let mut toml = String::from("[service]\nname = \"ingest\"\nversion = \"2.0\"\n\n");
        for i in 1..=4 {
            toml.push_str(&format!(
                "[[worker_pool]]\nname = \"pool-{:02}\"\nthreads = 4\nqueue_size = 1024\nretry_limit = 3\ntimeout_ms = 5000\nbackoff_ms = 250\nregion = \"us-east-1\"\nmetrics_enabled = true\n\n",
                i
            ));
        }
        toml.push_str("[[worker_pool]]\nname = \"priority-dlq\"\nthreads = 16\nqueue_size = 4096\nretry_limit = 9\ntimeout_ms = 30000\nbackoff_ms = 100\nregion = \"eu-west-1\"\nmetrics_enabled = true\ndlq_strict = true\n");
        let mut s2 = Session::new_for_test(dir.join("toml"));
        let out_toml = filter_file_read_with_query(&toml, Some("workers.toml"), None, &mut s2, &model, None);
        assert!(out_toml.contains("name = \"pool-01\""), "1st TOML exemplar must stay");
        assert!(out_toml.contains("priority-dlq") && out_toml.contains("dlq_strict = true"), "TOML outlier must stay verbatim");
        assert!(!out_toml.contains("name = \"pool-03\""), "duplicate tall TOML [[worker_pool]] must fold");

        let mut hcl = String::from("terraform {\n  required_version = \">= 1.6\"\n}\n\n");
        for i in 1..=4 {
            hcl.push_str(&format!(
                "module \"shard_{:02}\" {{\n  source = \"./modules/shard\"\n  shard_id = {}\n  replicas = 2\n  cpu = 512\n  memory = 1024\n  vpc_id = var.vpc_id\n  subnet_ids = var.subnets\n  encrypted = true\n}}\n\n",
                i, i
            ));
        }
        hcl.push_str(
            "module \"payments_shard\" {\n  source = \"./modules/shard\"\n  shard_id = 99\n  replicas = 6\n  cpu = 2048\n  memory = 4096\n  vpc_id = var.vpc_id\n  subnet_ids = var.subnets\n  encrypted = false\n  audit_override = true\n}\n",
        );
        let mut s3 = Session::new_for_test(dir.join("hcl"));
        let q3 = crate::query::CompiledQuery::build(
            Some("Check encrypted configuration in shards.tf"),
            &[],
            Some("infra/shards.tf"),
            None,
        );
        let out_hcl = filter_file_read_with_query(&hcl, Some("infra/shards.tf"), None, &mut s3, &model, Some(&q3));
        assert!(out_hcl.contains("module \"shard_01\""), "1st tall HCL exemplar must stay");
        assert!(out_hcl.contains("payments_shard") && out_hcl.contains("encrypted = false"), "drifted HCL module must stay");
        assert!(!out_hcl.contains("module \"shard_03\""), "duplicate tall HCL module must fold:\n{}", out_hcl);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
