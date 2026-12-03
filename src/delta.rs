use crate::code_fold::{detect_gutter_kind, strip_gutter};
use crate::session::{fnv1a64, FastU64Map};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaSpan {

    Keep(usize, usize),

    Unchanged(usize, usize),
}

pub fn compute_delta_spans(
    old_lines: &[&str],
    new_lines: &[&str],
    context: usize,
) -> Option<Vec<DeltaSpan>> {
    if new_lines.is_empty() || old_lines.is_empty() {
        return None;
    }

    let n_old = old_lines.len();
    let n_new = new_lines.len();

    let old_gutter = detect_gutter_kind(old_lines);
    let new_gutter = detect_gutter_kind(new_lines);
    let old_s: Vec<&str> = old_lines
        .iter()
        .map(|l| strip_gutter(l, old_gutter).1)
        .collect();
    let new_s: Vec<&str> = new_lines
        .iter()
        .map(|l| strip_gutter(l, new_gutter).1)
        .collect();

    let old_h: Vec<u64> = old_s.iter().map(|l| fnv1a64(l.as_bytes())).collect();
    let new_h: Vec<u64> = new_s.iter().map(|l| fnv1a64(l.as_bytes())).collect();

    let mut old_pos: FastU64Map<Vec<usize>> =
        FastU64Map::with_capacity_and_hasher(n_old, Default::default());
    for (idx, &h) in old_h.iter().enumerate() {
        old_pos.entry(h).or_default().push(idx);
    }

    let mut matched_new = vec![false; n_new];
    let mut deletion_points: Vec<usize> = Vec::new();
    let mut i_old = 0usize;
    let mut i_new = 0usize;

    while i_new < n_new && i_old < n_old {
        if new_h[i_new] == old_h[i_old] && new_s[i_new] == old_s[i_old] {
            matched_new[i_new] = true;
            i_new += 1;
            i_old += 1;
            continue;
        }

        let mut found = None;
        let max_look = 64usize;
        let mut probes = 0usize;
        'outer: for d_new in 0..max_look.min(n_new - i_new) {
            let h = new_h[i_new + d_new];
            if let Some(positions) = old_pos.get(&h) {
                let start_idx = positions.partition_point(|&p| p < i_old);
                let upper = i_old.saturating_add(max_look * 2);
                let per_line_cap = if positions.len() > 32 { 2 } else { 8 };
                for &p in positions[start_idx..].iter().take(per_line_cap) {
                    if p >= upper {
                        break;
                    }
                    probes += 1;
                    if old_s[p] == new_s[i_new + d_new] {

                        let ok2 = (i_new + d_new + 1 >= n_new)
                            || (p + 1 >= n_old)
                            || (new_h[i_new + d_new + 1] == old_h[p + 1]
                                && new_s[i_new + d_new + 1] == old_s[p + 1]);
                        if ok2 {
                            found = Some((d_new, p));
                            break 'outer;
                        }
                    }
                    if probes >= 96 {
                        break 'outer;
                    }
                }
            }
        }
        if let Some((d_new, p)) = found {
            if d_new == 0 && p > i_old {

                deletion_points.push(i_new);
            }
            i_new += d_new;
            i_old = p;
        } else {
            i_new += 1;
        }
    }
    if i_old < n_old && n_new > 0 {

        deletion_points.push(n_new - 1);
    }

    let mut keep = vec![false; n_new];
    let mut changed_count = 0usize;
    for i in 0..n_new {
        if !matched_new[i] {
            changed_count += 1;
            let lo = i.saturating_sub(context);
            let hi = (i + context + 1).min(n_new);
            for k in &mut keep[lo..hi] {
                *k = true;
            }
        }
    }
    for &dp in &deletion_points {
        let lo = dp.saturating_sub(context);
        let hi = (dp + context + 1).min(n_new);
        for k in &mut keep[lo..hi] {
            *k = true;
        }
    }

    if (changed_count as u128) * 100 > (n_new as u128) * 45 {
        return None;
    }

    let mut spans = Vec::new();
    let mut i = 0;
    while i < n_new {
        let k = keep[i];
        let start = i;
        while i < n_new && keep[i] == k {
            i += 1;
        }
        if !k && (i - start) < 6 {

            if let Some(DeltaSpan::Keep(_, ref mut prev_end)) = spans.last_mut() {
                *prev_end = i;
            } else {
                spans.push(DeltaSpan::Keep(start, i));
            }
        } else if k {
            if let Some(DeltaSpan::Keep(_, ref mut prev_end)) = spans.last_mut() {
                *prev_end = i;
            } else {
                spans.push(DeltaSpan::Keep(start, i));
            }
        } else {
            spans.push(DeltaSpan::Unchanged(start, i));
        }
    }

    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shifted_line_numbers_insert_preserves_delta() {
        let old_owned: Vec<String> = (1..=60)
            .map(|i| format!("{}\tlet line_{} = {};", i, i, i * 2))
            .collect();
        let mut new_owned: Vec<String> = Vec::with_capacity(61);
        for i in 1..=20 {
            new_owned.push(format!("{}\tlet line_{} = {};", i, i, i * 2));
        }
        new_owned.push("21\tlet inserted_fix = true;".to_string());
        for i in 21..=60 {
            new_owned.push(format!("{}\tlet line_{} = {};", i + 1, i, i * 2));
        }
        let old_refs: Vec<&str> = old_owned.iter().map(|s| s.as_str()).collect();
        let new_refs: Vec<&str> = new_owned.iter().map(|s| s.as_str()).collect();

        let spans = compute_delta_spans(&old_refs, &new_refs, 3)
            .expect("1-line insert with shifted line numbers must compute delta");

        let kept_inserted = spans.iter().any(|sp| matches!(sp, DeltaSpan::Keep(s, e) if *s <= 20 && 20 < *e));
        assert!(kept_inserted, "inserted line must be kept verbatim");
        let unchanged_lines: usize = spans
            .iter()
            .filter_map(|sp| match sp {
                DeltaSpan::Unchanged(s, e) => Some(e - s),
                _ => None,
            })
            .sum();
        assert!(
            unchanged_lines >= 45,
            "expected >= 45 unchanged lines folded despite shifted prefixes, got {}",
            unchanged_lines
        );
    }

    #[test]
    fn test_deletion_keeps_surrounding_context() {
        let old_owned: Vec<String> = (1..=40).map(|i| format!("{}: row_{}", i, i)).collect();
        let mut new_owned: Vec<String> = Vec::new();
        for i in 1..=19 {
            new_owned.push(format!("{}: row_{}", i, i));
        }
        for i in 22..=40 {
            new_owned.push(format!("{}: row_{}", i - 2, i));
        }
        let old_refs: Vec<&str> = old_owned.iter().map(|s| s.as_str()).collect();
        let new_refs: Vec<&str> = new_owned.iter().map(|s| s.as_str()).collect();
        let spans = compute_delta_spans(&old_refs, &new_refs, 2).expect("deletion delta");
        let has_keep_at_del = spans
            .iter()
            .any(|sp| matches!(sp, DeltaSpan::Keep(s, e) if *s <= 19 && 19 < *e));
        assert!(has_keep_at_del, "deletion boundary must keep context lines");
    }
}
