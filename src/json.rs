#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),

    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Num(s) => {
                if let Ok(v) = s.parse::<i64>() {
                    return Some(v);
                }
                if let Some((int_part, frac_part)) = s.split_once('.') {
                    if !frac_part.is_empty() && frac_part.bytes().all(|b| b == b'0') {
                        return int_part.parse::<i64>().ok();
                    }
                }
                None
            }
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_obj()?
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(s) => out.push_str(s),
            Json::Str(s) => write_escaped_str(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Json::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn write_escaped_str(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    let bytes = s.as_bytes();
    let mut seg_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if seg_start < i {
            out.push_str(&s[seg_start..i]);
        }
        if let Some(e) = esc {
            out.push_str(e);
        } else {
            out.push_str("\\u00");
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        seg_start = i + 1;
    }
    if seg_start < bytes.len() {
        out.push_str(&s[seg_start..]);
    }
    out.push('"');
}

const MAX_JSON_DEPTH: usize = 128;

pub fn parse(input: &str) -> Result<Json, String> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(Json::Str),
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b't') => self.expect_lit(b"true", Json::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", Json::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err("unexpected byte".to_string()),
            None => Err("unexpected EOF".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err("invalid literal".to_string())
        }
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("leading zero".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number".to_string()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err("invalid fraction".to_string());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err("invalid exponent".to_string());
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number")?;
        Ok(Json::Num(s.to_string()))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected '\"'".to_string());
        }
        self.pos += 1;
        let bytes = self.bytes;
        let len = bytes.len();
        let mut out = String::new();
        let mut seg_start = self.pos;
        while self.pos < len {
            let b = bytes[self.pos];
            if b == b'"' {
                if seg_start < self.pos {
                    let s = std::str::from_utf8(&bytes[seg_start..self.pos])
                        .map_err(|_| "invalid utf8 in string")?;
                    if out.is_empty() {
                        self.pos += 1;
                        return Ok(s.to_string());
                    }
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                if seg_start < self.pos {
                    let s = std::str::from_utf8(&bytes[seg_start..self.pos])
                        .map_err(|_| "invalid utf8 in string")?;
                    out.push_str(s);
                }
                self.pos += 1;
                if self.pos >= len {
                    return Err("unterminated escape".to_string());
                }
                let esc = bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        let cp = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if self.pos + 6 <= len
                                && bytes[self.pos] == b'\\'
                                && bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined =
                                        0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
                seg_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("short \\u escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid hex utf8")?;
        self.pos += 4;
        u32::from_str_radix(s, 16).map_err(|_| "invalid hex".to_string())
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("max nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1;
        let mut items = Vec::new();
        let res = loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                break Ok(Json::Arr(items));
            }
            match self.parse_value() {
                Ok(v) => items.push(v),
                Err(e) => break Err(e),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break Ok(Json::Arr(items));
                }
                _ => break Err("expected ',' or ']'".to_string()),
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("max nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1;
        let mut map: Vec<(String, Json)> = Vec::new();
        let mut key_index: Option<std::collections::HashMap<String, usize>> = None;
        let res = loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break Ok(Json::Obj(map));
            }
            let key = match self.parse_string() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                break Err("expected ':'".to_string());
            }
            self.pos += 1;
            let val = match self.parse_value() {
                Ok(v) => v,
                Err(e) => break Err(e),
            };
            if let Some(ref mut idx_map) = key_index {
                if let Some(&slot_idx) = idx_map.get(&key) {
                    map[slot_idx].1 = val;
                } else {
                    let slot_idx = map.len();
                    idx_map.insert(key.clone(), slot_idx);
                    map.push((key, val));
                }
            } else if map.len() >= 32 {
                let mut idx_map = std::collections::HashMap::with_capacity(map.len() * 2);
                for (i, (k, _)) in map.iter().enumerate() {
                    idx_map.insert(k.clone(), i);
                }
                if let Some(&slot_idx) = idx_map.get(&key) {
                    map[slot_idx].1 = val;
                } else {
                    let slot_idx = map.len();
                    idx_map.insert(key.clone(), slot_idx);
                    map.push((key, val));
                }
                key_index = Some(idx_map);
            } else if let Some(slot) = map.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = val;
            } else {
                map.push((key, val));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break Ok(Json::Obj(map));
                }
                _ => break Err("expected ',' or '}'".to_string()),
            }
        };
        self.depth -= 1;
        res
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonSpan {
    pub start: usize,
    pub end: usize,
}

struct SpanScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    end: usize,
    depth: usize,
}

impl<'a> SpanScanner<'a> {
    fn new(bytes: &'a [u8], start: usize, end: usize) -> Option<Self> {
        if start > end || end > bytes.len() {
            return None;
        }
        Some(SpanScanner {
            bytes,
            pos: start,
            end,
            depth: 0,
        })
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.end {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        if self.pos < self.end {
            self.bytes.get(self.pos).copied()
        } else {
            None
        }
    }

    fn scan_value(&mut self) -> Option<JsonSpan> {
        self.skip_ws();
        let start = self.pos;
        match self.peek()? {
            b'"' => self.skip_string()?,
            b'{' => self.skip_object()?,
            b'[' => self.skip_array()?,
            b't' => self.skip_lit(b"true")?,
            b'f' => self.skip_lit(b"false")?,
            b'n' => self.skip_lit(b"null")?,
            b'-' | b'0'..=b'9' => self.skip_number()?,
            _ => return None,
        }
        Some(JsonSpan {
            start,
            end: self.pos,
        })
    }

    fn skip_lit(&mut self, lit: &[u8]) -> Option<()> {
        let next = self.pos.checked_add(lit.len())?;
        if next <= self.end && self.bytes.get(self.pos..next) == Some(lit) {
            self.pos = next;
            Some(())
        } else {
            None
        }
    }

    fn skip_string(&mut self) -> Option<()> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        while self.pos < self.end {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(());
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.end {
                    return None;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                if esc == b'u' {
                    let hex_end = self.pos.checked_add(4)?;
                    if hex_end > self.end {
                        return None;
                    }
                    for &hb in &self.bytes[self.pos..hex_end] {
                        if !hb.is_ascii_hexdigit() {
                            return None;
                        }
                    }
                    self.pos = hex_end;
                }
            } else if b < 0x20 {
                return None;
            } else {
                self.pos += 1;
            }
        }
        None
    }

    fn skip_number(&mut self) -> Option<()> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek()? {
            b'0' => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return None;
                }
            }
            b'1'..=b'9' => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return None,
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return None;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return None;
            }
        }
        Some(())
    }

    fn skip_array(&mut self) -> Option<()> {
        if self.depth >= MAX_JSON_DEPTH || self.peek() != Some(b'[') {
            return None;
        }
        self.depth += 1;
        self.pos += 1;
        let res = loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                break Some(());
            }
            if self.scan_value().is_none() {
                break None;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break Some(());
                }
                _ => break None,
            }
        };
        self.depth -= 1;
        res
    }

    fn skip_object(&mut self) -> Option<()> {
        if self.depth >= MAX_JSON_DEPTH || self.peek() != Some(b'{') {
            return None;
        }
        self.depth += 1;
        self.pos += 1;
        let res = loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break Some(());
            }
            if self.skip_string().is_none() {
                break None;
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                break None;
            }
            self.pos += 1;
            if self.scan_value().is_none() {
                break None;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break Some(());
                }
                _ => break None,
            }
        };
        self.depth -= 1;
        res
    }
}

pub fn scan_root_object(bytes: &[u8]) -> Option<JsonSpan> {
    let mut s = SpanScanner::new(bytes, 0, bytes.len())?;
    s.skip_ws();
    if s.peek() != Some(b'{') {
        return None;
    }
    let span = s.scan_value()?;
    s.skip_ws();
    if s.pos != bytes.len() {
        return None;
    }
    Some(span)
}

pub fn find_field_span(bytes: &[u8], obj: JsonSpan, target_key: &str) -> Option<JsonSpan> {
    if obj.start >= obj.end || obj.end > bytes.len() || bytes.get(obj.start) != Some(&b'{') {
        return None;
    }
    let mut s = SpanScanner::new(bytes, obj.start + 1, obj.end)?;
    let target_bytes = target_key.as_bytes();
    let mut found: Option<JsonSpan> = None;

    loop {
        s.skip_ws();
        if s.peek() == Some(b'}') {
            s.pos += 1;
            s.skip_ws();
            if s.pos != obj.end {
                return None;
            }
            return found;
        }
        let k_start = s.pos;
        s.skip_string()?;
        let k_end = s.pos;

        s.skip_ws();
        if s.peek() != Some(b':') {
            return None;
        }
        s.pos += 1;
        let val_span = s.scan_value()?;

        let raw_inner = bytes.get(k_start + 1..k_end - 1)?;
        let key_matches = if !raw_inner.contains(&b'\\') {
            raw_inner == target_bytes
        } else {
            decode_str_span(
                bytes,
                JsonSpan {
                    start: k_start,
                    end: k_end,
                },
            )
            .map(|k| k == target_key)
            .unwrap_or(false)
        };
        if key_matches {
            found = Some(val_span);
        }

        s.skip_ws();
        match s.peek() {
            Some(b',') => s.pos += 1,
            Some(b'}') => {
                s.pos += 1;
                s.skip_ws();
                if s.pos != obj.end {
                    return None;
                }
                return found;
            }
            _ => return None,
        }
    }
}

pub fn scan_array_elements(bytes: &[u8], arr: JsonSpan) -> Option<Vec<JsonSpan>> {
    if arr.start >= arr.end || arr.end > bytes.len() || bytes.get(arr.start) != Some(&b'[') {
        return None;
    }
    let mut s = SpanScanner::new(bytes, arr.start + 1, arr.end)?;
    let mut out = Vec::new();
    loop {
        s.skip_ws();
        if s.peek() == Some(b']') {
            s.pos += 1;
            s.skip_ws();
            if s.pos != arr.end {
                return None;
            }
            return Some(out);
        }
        let elem = s.scan_value()?;
        out.push(elem);
        s.skip_ws();
        match s.peek() {
            Some(b',') => s.pos += 1,
            Some(b']') => {
                s.pos += 1;
                s.skip_ws();
                if s.pos != arr.end {
                    return None;
                }
                return Some(out);
            }
            _ => return None,
        }
    }
}

pub fn decode_str_span(bytes: &[u8], span: JsonSpan) -> Result<String, String> {
    if span.start >= span.end || span.end > bytes.len() {
        return Err("span out of bounds".to_string());
    }
    let slice = &bytes[span.start..span.end];
    if slice.first() != Some(&b'"') || slice.last() != Some(&b'"') {
        return Err("span is not a JSON string".to_string());
    }
    let mut p = Parser {
        bytes: slice,
        pos: 0,
        depth: 0,
    };
    let s = p.parse_string()?;
    if p.pos != slice.len() {
        return Err("trailing bytes in string span".to_string());
    }
    Ok(s)
}

pub fn splice_string_spans(orig: &[u8], edits: &[(JsonSpan, &str)]) -> Result<Vec<u8>, String> {
    if edits.is_empty() {
        return Ok(orig.to_vec());
    }
    let mut ordered: Vec<(JsonSpan, &str)> = edits.to_vec();
    ordered.sort_by_key(|(sp, _)| sp.start);

    let mut prev_end = 0usize;
    let mut delta_signed: isize = 0;
    for &(sp, rep) in &ordered {
        if sp.start >= sp.end || sp.end > orig.len() {
            return Err("edit span out of bounds".to_string());
        }
        if sp.start < prev_end {
            return Err("overlapping edit spans".to_string());
        }
        if orig[sp.start] != b'"' || orig[sp.end - 1] != b'"' {
            return Err("edit span is not a JSON string literal".to_string());
        }
        prev_end = sp.end;
        let old_len = (sp.end - sp.start) as isize;
        let est_new = (rep.len().saturating_add(2)) as isize;
        delta_signed = delta_signed.saturating_add(est_new - old_len);
    }

    let cap = if delta_signed >= 0 {
        orig.len().saturating_add(delta_signed as usize)
    } else {
        orig.len().saturating_sub((-delta_signed) as usize)
    };
    let mut out = Vec::with_capacity(cap.max(64));
    let mut escaped = String::new();
    let mut cursor = 0usize;

    for (sp, rep) in ordered {
        out.extend_from_slice(&orig[cursor..sp.start]);
        escaped.clear();
        write_escaped_str(rep, &mut escaped);
        out.extend_from_slice(escaped.as_bytes());
        cursor = sp.end;
    }
    out.extend_from_slice(&orig[cursor..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_large_string_and_escapes() {
        let payload = "a".repeat(16384);
        let raw = format!("{{\"big\":\"{}\",\"esc\":\"hi\\n\\t\\\"\\\\\\u0041\\uD83D\\uDE00\",\"utf8\":\"héllo\"}}", payload);
        let v = parse(&raw).unwrap();
        assert_eq!(v.get("big").and_then(|x| x.as_str()), Some(payload.as_str()));
        assert_eq!(v.get("esc").and_then(|x| x.as_str()), Some("hi\n\t\"\\A😀"));
        assert_eq!(v.get("utf8").and_then(|x| x.as_str()), Some("héllo"));
    }

    #[test]
    fn test_string_backed_numbers_and_escape_roundtrip() {
        let v = parse("{\"id\":-32601,\"f\":10.0,\"pi\":3.14e-2,\"ctrl\":\"a\\u0001b\"}").unwrap();
        assert_eq!(v.get("id").and_then(|x| x.as_i64()), Some(-32601));
        assert_eq!(v.get("f").and_then(|x| x.as_i64()), Some(10));
        assert_eq!(v.get("pi").and_then(|x| x.as_i64()), None);
        let s = v.to_string_compact();
        assert!(s.contains("\"id\":-32601"));
        assert!(s.contains("\"pi\":3.14e-2"));
        assert!(s.contains("\"ctrl\":\"a\\u0001b\""));
        assert!(parse("01").is_err());
        assert!(parse("1.").is_err());
        assert!(parse("1e").is_err());
    }

    #[test]
    fn test_span_scanner_and_byte_exact_splice() {

        let raw = b"  {\n  \"system\": \"keep \\/ \\u003c exact\",\n  \"messages\": [\n    {\"role\": \"assistant\", \"thinking\": {\"signature\": \"sig==\\/\"}},\n    {\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"content\": \"old payload\\nline2\"}]}\n  ],\n  \"dup\": \"first\",\n  \"dup\": \"second\"\n}  ";
        let root = scan_root_object(raw).expect("root obj");
        assert_eq!(raw[root.start], b'{');
        assert_eq!(raw[root.end - 1], b'}');

        let dup_sp = find_field_span(raw, root, "dup").expect("dup");
        assert_eq!(decode_str_span(raw, dup_sp).unwrap(), "second");

        let msgs_sp = find_field_span(raw, root, "messages").expect("messages");
        let msgs = scan_array_elements(raw, msgs_sp).expect("msg elements");
        assert_eq!(msgs.len(), 2);

        let content_sp = find_field_span(raw, msgs[1], "content").expect("content");
        let blocks = scan_array_elements(raw, content_sp).expect("blocks");
        assert_eq!(blocks.len(), 1);
        let tr_content = find_field_span(raw, blocks[0], "content").expect("tr content");
        assert_eq!(
            decode_str_span(raw, tr_content).unwrap(),
            "old payload\nline2"
        );

        let spliced = splice_string_spans(raw, &[(tr_content, "new\ncompact")]).unwrap();
        let s = std::str::from_utf8(&spliced).unwrap();

        assert!(s.contains("\"system\": \"keep \\/ \\u003c exact\""));
        assert!(s.contains("\"signature\": \"sig==\\/\""));
        assert!(s.contains("\"content\": \"new\\ncompact\""));
        assert!(scan_root_object(&spliced).is_some());
    }

    #[test]
    fn test_span_scanner_safety_and_errors() {
        assert!(scan_root_object(b"[1,2,3]").is_none());
        assert!(scan_root_object(b"{\"a\":1} trailing").is_none());
        assert!(scan_root_object(b"{\"a\":\"unterminated}").is_none());
        assert!(scan_root_object(b"{\"a\":\"raw\nctrl\"}").is_none());

        let mut deep = Vec::new();
        for _ in 0..140 {
            deep.extend_from_slice(b"{\"a\":");
        }
        deep.extend_from_slice(b"1");
        for _ in 0..140 {
            deep.push(b'}');
        }
        assert!(scan_root_object(&deep).is_none());

        let raw = br#"{"mes\u0073ages": [1, 2]}"#;
        let root = scan_root_object(raw).unwrap();
        let arr = find_field_span(raw, root, "messages").unwrap();
        assert_eq!(scan_array_elements(raw, arr).unwrap().len(), 2);

        let raw2 = br#"{"a":"hello","b":"world"}"#;
        let root2 = scan_root_object(raw2).unwrap();
        let a_sp = find_field_span(raw2, root2, "a").unwrap();
        assert!(splice_string_spans(raw2, &[(a_sp, "x"), (a_sp, "y")]).is_err());
    }
}
