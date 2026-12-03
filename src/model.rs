use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::code_fold::{detect_colon_numbered, strip_line_prefix_ex};
use crate::session::{fnv1a64, is_hard_stopword, normalize_file_key, DocFocus, FastU64Map, LineFocusHit};

pub const DENSE_DIM_V4: usize = 56;
pub const EA_DIM_V4: usize = 4;
pub const EB_DIM_V4: usize = 4;
pub const IN_DIM_V4: usize = DENSE_DIM_V4 + EA_DIM_V4 + EB_DIM_V4;
pub const MAX_EMITS_A: usize = 32;
pub const MAX_EMITS_B: usize = 24;
const OBLIV_TREE_BYTES: usize = 84;
const HEADER_BYTES_V4: usize = 52;

pub const DENSE_DIM_V5: usize = 96;
pub const CATLEX_DIM_V5: usize = 16;
pub const EA_DIM_V5: usize = 16;
pub const EB_DIM_V5: usize = 16;
pub const EP_DIM_V5: usize = 16;
pub const WIDE_DIM_V5: usize = DENSE_DIM_V5 + CATLEX_DIM_V5;
pub const EMB_SKIP_DIM_V5: usize = EA_DIM_V5 + EB_DIM_V5 + EP_DIM_V5;
pub const IN_DIM_V5: usize = WIDE_DIM_V5 + EMB_SKIP_DIM_V5;
pub const SEQ_DIM_V5: usize = 32;
pub const H_FAST_V5: usize = 32;
pub const H_HEAVY_SHARED_V5: usize = 128;
pub const H_HEAVY_CAT_V5: usize = 128;
pub const H_HEAVY_TOTAL_V5: usize = H_HEAVY_SHARED_V5 + H_HEAVY_CAT_V5;
pub const MAX_EMITS_A_V5: usize = 32;
pub const MAX_EMITS_B_V5: usize = 28;
pub const MAX_EMITS_PATH_V5: usize = 16;
pub const N_OBLIV_CAT_V5: usize = 128;
pub const N_TREE_FEATS_V5: usize = 128;
pub const HEADER_BYTES_V5: usize = 256;
pub const EXPECTED_BIN_BYTES_V5: usize = 4_171_712;
const RELU2_MAX_PRE: f32 = 11.313_708_5;

pub const DENSE_DIM_V6: usize = 128;
pub const CATLEX_DIM_V6: usize = 32;
pub const EA_DIM_V6: usize = 16;
pub const ES_DIM_V6: usize = 16;
pub const EB_DIM_V6: usize = 16;
pub const EP_DIM_V6: usize = 16;
pub const EMB_TOTAL_DIM_V6: usize = EA_DIM_V6 + ES_DIM_V6 + EB_DIM_V6 + EP_DIM_V6;
pub const WIDE_DIM_V6: usize = DENSE_DIM_V6 + CATLEX_DIM_V6;
pub const IN_DIM_V6: usize = WIDE_DIM_V6 + EMB_TOTAL_DIM_V6;
pub const SEQ_DIM_V6: usize = 48;
pub const SEQ_LIN_DIM_V6: usize = 32;
#[allow(dead_code)]
pub const SEQ_MAX_DIM_V6: usize = 16;
pub const H_FAST_V6: usize = 32;
pub const H_HEAVY_SHARED_V6: usize = 128;
pub const H_HEAVY_EXP_V6: usize = 128;
pub const H_HEAVY_TOTAL_V6: usize = H_HEAVY_SHARED_V6 + H_HEAVY_EXP_V6;
pub const NUM_ROUTES_V6: usize = 8;
pub const NUM_EXPERTS_V6: usize = 4;
pub const NUM_SLOTS_V6: usize = NUM_ROUTES_V6 * NUM_EXPERTS_V6;
pub const FILM_BOT_V6: usize = 32;
pub const SEQ_OUT_V6: usize = 6;
pub const HB_A_V6: usize = 262_144;
pub const MASK_A_V6: u32 = (HB_A_V6 - 1) as u32;
pub const HB_S_V6: usize = 131_072;
pub const MASK_S_V6: u32 = (HB_S_V6 - 1) as u32;
pub const HB_B_V6: usize = 131_072;
pub const MASK_B_V6: u32 = (HB_B_V6 - 1) as u32;
pub const HB_PATH_V6: usize = 32_768;
pub const MASK_PATH_V6: u32 = (HB_PATH_V6 - 1) as u32;
pub const MAX_EMITS_A_V6: usize = 24;
pub const MAX_EMITS_S_V6: usize = 24;
pub const MAX_EMITS_B_V6: usize = 18;
pub const MAX_EMITS_PATH_V6: usize = 16;
pub const N_OBLIV_P1_CAP_V6: usize = 192;
pub const N_OBLIV_P2_CAP_V6: usize = 192;
pub const N_TREE_FEATS_P1_V6: usize = 176;
pub const N_TREE_FEATS_P2_V6: usize = 200;
pub const HEADER_BYTES_V6: usize = 768;
pub const EXPECTED_BIN_BYTES_V6: usize = 17_054_784;
const EXPERT_SLOT_BYTES_V6: usize = 42_368;
const SEQ_ROUTE_BYTES_V6: usize = 37_056;
const TREE_SLOT_BYTES_V6: usize = 61_440;
const TREE_PASS_HDR_BYTES_V6: usize = N_OBLIV_P1_CAP_V6 * 32;
const TREE_PASS_LEAF_BYTES_V6: usize = N_OBLIV_P1_CAP_V6 * 128;
const TREE_PASS_BYTES_V6: usize = TREE_PASS_HDR_BYTES_V6 + TREE_PASS_LEAF_BYTES_V6;

#[repr(C, align(64))]
struct AlignedBytes<const N: usize>([u8; N]);

static EMBEDDED_MODEL_ALIGNED: AlignedBytes<{ include_bytes!("../model/salience.bin").len() }> =
    AlignedBytes(*include_bytes!("../model/salience.bin"));

static EMBEDDED_MODEL: &'static [u8] = &EMBEDDED_MODEL_ALIGNED.0;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

const fn fnv1a64_const(bs: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    let mut i = 0;
    while i < bs.len() {
        h ^= bs[i] as u64;
        h = h.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    h
}

#[inline(always)]
fn fnv1a64_cont(mut h: u64, bs: &[u8]) -> u64 {
    for &b in bs {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

const FNV_NUM: u64 = fnv1a64_const(b"<num>");
const FNV_S: u64 = fnv1a64_const(b"s:");
const FNV_P: u64 = fnv1a64_const(b"p:");
const FNV_X: u64 = fnv1a64_const(b"x:");
const FNV_3: u64 = fnv1a64_const(b"3:");
const FNV_O: u64 = fnv1a64_const(b"o:");
const FNV_PSEG: u64 = fnv1a64_const(b"ps:");
const FNV_PEXT: u64 = fnv1a64_const(b"pe:");
const FNV_CMD: u64 = fnv1a64_const(b"cm:");

static INV_SQRT_LUT: [f32; 65] = [
    0.0,
    1.0,
    0.70710678,
    0.57735027,
    0.5,
    0.4472136,
    0.40824829,
    0.37796447,
    0.35355339,
    0.33333333,
    0.31622777,
    0.30151134,
    0.28867513,
    0.2773501,
    0.26726124,
    0.25819889,
    0.25,
    0.24253563,
    0.23570226,
    0.22941573,
    0.2236068,
    0.21821789,
    0.21320072,
    0.20851441,
    0.20412415,
    0.2,
    0.19611614,
    0.19245009,
    0.18898224,
    0.18569534,
    0.18257419,
    0.1796053,
    0.1767767,
    0.17407766,
    0.17149859,
    0.16903085,
    0.16666667,
    0.16439899,
    0.16222142,
    0.16012815,
    0.15811388,
    0.15617376,
    0.15430335,
    0.15249857,
    0.15075567,
    0.1490712,
    0.14744196,
    0.14586499,
    0.14433757,
    0.14285714,
    0.14142136,
    0.14002801,
    0.13867505,
    0.13736056,
    0.13608276,
    0.13483997,
    0.13363062,
    0.13245324,
    0.13130643,
    0.13018891,
    0.12909944,
    0.12803688,
    0.12700013,
    0.12598816,
    0.125,
];

const fn build_to_lower_lut() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = if i >= b'A' as usize && i <= b'Z' as usize {
            (i + 32) as u8
        } else {
            i as u8
        };
        i += 1;
    }
    t
}

static TO_LOWER_LUT: [u8; 256] = build_to_lower_lut();

#[inline(always)]
fn read_le_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn read_le_f32(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn fnv32_bytes(data: &[u8]) -> u32 {
    let mut h = 0x811c9dc5u32;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn round_even_u8_pos(v: f32) -> u8 {

    const MAGIC: f32 = 8_388_608.0;
    ((v + MAGIC) - MAGIC) as u8
}

struct FlatSlotMap {
    keys: Vec<u64>,
    slots: Vec<u32>,
    mask: usize,
    count: u32,
}

impl FlatSlotMap {
    fn new_empty() -> Self {
        Self {
            keys: Vec::new(),
            slots: Vec::new(),
            mask: 0,
            count: 0,
        }
    }

    fn with_expected(expected: usize) -> Self {
        let cap = (expected.max(32) * 2).next_power_of_two();
        Self {
            keys: vec![0u64; cap],
            slots: vec![0u32; cap],
            mask: cap - 1,
            count: 0,
        }
    }

    #[inline]
    fn reset(&mut self, expected: usize) {
        let cap = (expected.max(32) * 2).next_power_of_two();
        if self.slots.len() < cap {
            self.keys.resize(cap, 0u64);
            self.slots.clear();
            self.slots.resize(cap, 0u32);
            self.mask = cap - 1;
        } else {
            self.slots.fill(0u32);
        }
        self.count = 0;
    }

    #[inline]
    fn maybe_shrink(&mut self, max_cap: usize) {
        if self.slots.len() > max_cap {
            *self = Self::new_empty();
        }
    }

    #[inline(always)]
    fn get_or_insert(&mut self, key: u64) -> (u32, bool) {
        if (self.count as usize) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (key as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s == 0 {
                let id = self.count;
                self.count += 1;
                self.keys[idx] = key;
                self.slots[idx] = id + 1;
                return (id, true);
            }
            if self.keys[idx] == key {
                return (s - 1, false);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_slots = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let s = self.slots[i];
            if s != 0 {
                let k = self.keys[i];
                let mut idx = (k as usize) & new_mask;
                while new_slots[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_slots[idx] = s;
            }
        }
        self.keys = new_keys;
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

pub struct DocFeaturesV5 {
    pub dense: Vec<[f32; DENSE_DIM_V5]>,
    pub focus_hits: Vec<LineFocusHit>,
    pub ha_buckets: Vec<u16>,
    pub ha_spans: Vec<(u32, u8)>,
    pub hb_buckets: Vec<u16>,
    pub hb_spans: Vec<(u32, u8)>,
    pub path_buckets: Vec<u16>,
    pub path_spans: Vec<(u32, u8)>,
    pub line_path_idx: Vec<u16>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DualPred {
    pub sal: Vec<f32>,
    pub mk: Vec<f32>,
    pub route: usize,
}

#[derive(Default, Clone)]
pub struct QuerySignalBagV6 {
    pub bm25_q: FastU64Map<()>,
    pub sub_q: FastU64Map<()>,
    pub exact_q: FastU64Map<()>,
    pub base_q: FastU64Map<()>,
    pub pdir_q: FastU64Map<()>,
}

#[allow(dead_code)]
pub struct DocFeaturesV6 {
    pub dense: Vec<[f32; DENSE_DIM_V6]>,
    pub focus_hits: Vec<LineFocusHit>,
    pub route_id: usize,
    pub doc_shape: u8,
    pub ha_buckets: Vec<u32>,
    pub ha_spans: Vec<(u32, u8)>,
    pub hs_buckets: Vec<u32>,
    pub hs_spans: Vec<(u32, u8)>,
    pub hb_buckets: Vec<u32>,
    pub hb_spans: Vec<(u32, u8)>,
    pub path_buckets: Vec<u16>,
    pub path_spans: Vec<(u32, u8)>,
    pub line_path_idx: Vec<u16>,

    pub tpl_slot: Vec<u32>,
    pub blk_id: Vec<i32>,
    pub enclosing_decl_idx: Vec<i32>,
    pub line_bytes: Vec<u32>,
    pub p2_sub_ids: Vec<u32>,
    pub p2_sub_off: Vec<u32>,
    pub p2_sub_df: Vec<u32>,
    pub p2_sub_skip: Vec<u8>,
}

struct CachedV5Doc {
    ptr: usize,
    len: usize,
    cid: u8,
    fp: u64,
    doc: DocFeaturesV5,
}

thread_local! {
    static LAST_V5_DOC: RefCell<Option<CachedV5Doc>> = const { RefCell::new(None) };
}

#[inline(always)]
fn f56_fingerprint(feats: &[[f32; DENSE_DIM_V4]]) -> u64 {
    let n = feats.len();
    if n == 0 {
        return 0;
    }
    let a = feats[0][0].to_bits() as u64;
    let b = feats[n / 2][13].to_bits() as u64;
    let c = feats[n - 1][48].to_bits() as u64;
    (n as u64)
        .wrapping_mul(0x9e3779b97f4a7c15)
        ^ a.rotate_left(11)
        ^ b.rotate_left(29)
        ^ c.rotate_left(47)
}

#[inline(always)]
fn quantize_x_u8_scalar(x: &[f32; IN_DIM_V4]) -> [u8; IN_DIM_V4] {
    let mut out = [0u8; IN_DIM_V4];
    for k in 0..IN_DIM_V4 {
        let v = (x[k].clamp(-1.0f32, 3.0f32) + 1.0f32) * 32.0f32;
        out[k] = round_even_u8_pos(v);
    }
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_x_u8_avx2(x: &[f32; IN_DIM_V4]) -> [u8; IN_DIM_V4] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let xp = x.as_ptr();
    let neg1 = _mm256_set1_ps(-1.0f32);
    let pos1 = _mm256_set1_ps(1.0f32);
    let pos3 = _mm256_set1_ps(3.0f32);
    let s32 = _mm256_set1_ps(32.0f32);

    macro_rules! q8 {
        ($off:expr) => {{
            let v = _mm256_loadu_ps(xp.add($off));
            let vc = _mm256_min_ps(_mm256_max_ps(v, neg1), pos3);
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(vc, pos1), s32))
        }};
    }

    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(0), q8!(8)), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(16), q8!(24)), 0xD8);
    let b0 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);

    let p45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(32), q8!(40)), 0xD8);
    let p67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(48), q8!(56)), 0xD8);
    let b1 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p45, p67), 0xD8);

    let mut out = [0u8; IN_DIM_V4];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, b0);
    _mm256_storeu_si256(out.as_mut_ptr().add(32) as *mut __m256i, b1);
    out
}

#[inline(always)]
fn quantize_x_u8(x: &[f32; IN_DIM_V4]) -> [u8; IN_DIM_V4] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { quantize_x_u8_avx2(x) };
        }
    }
    quantize_x_u8_scalar(x)
}

#[inline(always)]
fn quantize_x_u8_160_scalar(x: &[f32; IN_DIM_V5]) -> [u8; IN_DIM_V5] {
    let mut out = [0u8; IN_DIM_V5];
    for k in 0..IN_DIM_V5 {
        let v = (x[k].clamp(-1.0f32, 3.0f32) + 1.0f32) * 32.0f32;
        out[k] = round_even_u8_pos(v);
    }
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_x_u8_160_avx2(x: &[f32; IN_DIM_V5]) -> [u8; IN_DIM_V5] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let xp = x.as_ptr();
    let neg1 = _mm256_set1_ps(-1.0f32);
    let pos1 = _mm256_set1_ps(1.0f32);
    let pos3 = _mm256_set1_ps(3.0f32);
    let s32 = _mm256_set1_ps(32.0f32);

    macro_rules! q8 {
        ($off:expr) => {{
            let v = _mm256_loadu_ps(xp.add($off));
            let vc = _mm256_min_ps(_mm256_max_ps(v, neg1), pos3);
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(vc, pos1), s32))
        }};
    }

    let mut out = [0u8; IN_DIM_V5];
    for blk in 0..5usize {
        let base = blk * 32;
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(base), q8!(base + 8)), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8!(base + 16), q8!(base + 24)), 0xD8);
        let b = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(out.as_mut_ptr().add(base) as *mut __m256i, b);
    }
    out
}

#[inline(always)]
fn quantize_x_u8_224_scalar(x: &[f32; IN_DIM_V6]) -> [u8; IN_DIM_V6] {
    let mut out = [0u8; IN_DIM_V6];
    for k in 0..IN_DIM_V6 {
        let v = (x[k].clamp(-1.0f32, 3.0f32) + 1.0f32) * 32.0f32;
        out[k] = round_even_u8_pos(v);
    }
    out
}

macro_rules! quantize_x_u8_128_96_into_avx2_inline {
    ($dense128:expr, $tail96:expr, $dst224:expr) => {{
        let d_p: *const f32 = ($dense128).as_ptr();
        let t_p: *const f32 = ($tail96).as_ptr();
        let out_p: *mut u8 = ($dst224).as_mut_ptr();
        let neg1 = _mm256_set1_ps(-1.0f32);
        let pos1 = _mm256_set1_ps(1.0f32);
        let pos3 = _mm256_set1_ps(3.0f32);
        let s32 = _mm256_set1_ps(32.0f32);
        macro_rules! q32_blk {
            ($src:expr, $soff:expr, $doff:expr) => {{
                let v0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(($src).add($soff)), neg1), pos3);
                let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(v0, pos1), s32));
                let v1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(($src).add($soff + 8)), neg1), pos3);
                let q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(v1, pos1), s32));
                let v2 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(($src).add($soff + 16)), neg1), pos3);
                let q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(v2, pos1), s32));
                let v3 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(($src).add($soff + 24)), neg1), pos3);
                let q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(v3, pos1), s32));
                let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
                let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
                let b = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
                _mm256_storeu_si256(out_p.add($doff) as *mut __m256i, b);
            }};
        }
        q32_blk!(d_p, 0, 0);
        q32_blk!(d_p, 32, 32);
        q32_blk!(d_p, 64, 64);
        q32_blk!(d_p, 96, 96);
        q32_blk!(t_p, 0, 128);
        q32_blk!(t_p, 32, 160);
        q32_blk!(t_p, 64, 192);
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(dead_code)]
#[target_feature(enable = "avx2")]
unsafe fn quantize_x_u8_224_avx2(x: &[f32; IN_DIM_V6]) -> [u8; IN_DIM_V6] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut out = [0u8; IN_DIM_V6];
    quantize_x_u8_128_96_into_avx2_inline!(&x[..128], &x[128..], &mut out);
    out
}

fn dot_le_f32_56_scalar(bytes: &[u8], x: &[f32; DENSE_DIM_V4]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..DENSE_DIM_V4 {
        acc += read_le_f32(bytes, i) * x[i];
    }
    acc
}

fn hidden_relu_dot_scalar(
    w1_q: &[u8],
    b1_folded: &[u8],
    w2_folded: &[u8],
    x_u8: &[u8; IN_DIM_V4],
    h1_dim: usize,
) -> f32 {
    let mut z = 0.0f32;
    for j in 0..h1_dim {
        let row = &w1_q[j * IN_DIM_V4..(j + 1) * IN_DIM_V4];
        let mut dot = 0i32;
        for k in 0..IN_DIM_V4 {
            dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
        }
        let pre = (dot as f32) + read_le_f32(b1_folded, j);
        if pre > 0.0 {
            z += pre * read_le_f32(w2_folded, j);
        }
    }
    z
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_shuffle_ps(sum128, sum128, 0b01_00_11_10);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 0b00_00_00_01);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_le_f32_56_avx2(bytes: &[u8], x: &[f32; DENSE_DIM_V4]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let wp = bytes.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < DENSE_DIM_V4 {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i))));
        i += 8;
    }
    hsum256_ps(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hidden_relu_dot_avx2(
    w1_q: &[u8],
    b1_folded: &[u8],
    w2_folded: &[u8],
    x_u8: &[u8; IN_DIM_V4],
    h1_dim: usize,
) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x0 = _mm256_loadu_si256(x_u8.as_ptr() as *const __m256i);
    let x1 = _mm256_loadu_si256(x_u8.as_ptr().add(32) as *const __m256i);
    let ones = _mm256_set1_epi16(1);
    let zero_f = _mm_setzero_ps();

    let wp = w1_q.as_ptr();
    let bp = b1_folded.as_ptr() as *const f32;
    let w2p = w2_folded.as_ptr() as *const f32;

    let mut acc_z = _mm_setzero_ps();
    let mut j = 0usize;

    while j + 4 <= h1_dim {
        let r0 = wp.add(j * IN_DIM_V4);
        let r1 = wp.add((j + 1) * IN_DIM_V4);
        let r2 = wp.add((j + 2) * IN_DIM_V4);
        let r3 = wp.add((j + 3) * IN_DIM_V4);

        let d0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(r0 as *const __m256i)), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_loadu_si256(r0.add(32) as *const __m256i)), ones),
        );
        let d1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(r1 as *const __m256i)), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_loadu_si256(r1.add(32) as *const __m256i)), ones),
        );
        let d2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(r2 as *const __m256i)), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_loadu_si256(r2.add(32) as *const __m256i)), ones),
        );
        let d3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(r3 as *const __m256i)), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_loadu_si256(r3.add(32) as *const __m256i)), ones),
        );

        let h01 = _mm256_hadd_epi32(d0, d1);
        let h23 = _mm256_hadd_epi32(d2, d3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let dots_i32 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        let pre = _mm_max_ps(_mm_add_ps(_mm_cvtepi32_ps(dots_i32), _mm_loadu_ps(bp.add(j))), zero_f);
        acc_z = _mm_add_ps(acc_z, _mm_mul_ps(pre, _mm_loadu_ps(w2p.add(j))));
        j += 4;
    }

    let shuf = _mm_shuffle_ps(acc_z, acc_z, 0b01_00_11_10);
    let sums = _mm_add_ps(acc_z, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 0b00_00_00_01);
    let mut z = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while j < h1_dim {
        let row = &w1_q[j * IN_DIM_V4..(j + 1) * IN_DIM_V4];
        let mut dot = 0i32;
        for k in 0..IN_DIM_V4 {
            dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
        }
        let pre = (dot as f32) + read_le_f32(b1_folded, j);
        if pre > 0.0 {
            z += pre * read_le_f32(w2_folded, j);
        }
        j += 1;
    }
    z
}

struct ParmV5Slices {
    use_relu2: bool,
    ep_scale: f32,
    ecat_a_scale: [f32; 8],
    ecat_b_scale: [f32; 8],
    tau_lo: [f32; 6],
    tau_hi: [f32; 6],
    tree_cat_leaf_scale: [f32; 6],

    w1_fast_q: &'static [u8],
    alpha1_fast: &'static [u8],
    b1_fast_sc: &'static [u8],
    wp_fast_q: &'static [u8],
    sp_fast: &'static [u8],
    bp_fast: &'static [u8],
    w_fast_out: &'static [u8],
    w_wide_cat: &'static [u8],
    w_emb_skip: &'static [u8],
    b_fast_cat: &'static [u8],

    w1_hs_q: &'static [u8],
    alpha1_hs: &'static [u8],
    b1_hs_sc: &'static [u8],
    w1_hc_q: &'static [u8],
    alpha1_hc: &'static [u8],
    b1_hc_sc: &'static [u8],
    wp_hc_q: &'static [u8],
    sp_hc: &'static [u8],
    bp_hc: &'static [u8],

    conv1_k: &'static [u8],
    conv1_b: &'static [u8],
    conv2_k: &'static [u8],
    conv2_b: &'static [u8],
    ssm_params: &'static [u8],
    film_w: &'static [u8],
    film_b: &'static [u8],
    seq_head_w: &'static [u8],
    seq_head_b: &'static [u8],

    tree_headers: &'static [u8],
    tree_leaves: &'static [u8],

    ea_q: &'static [u8],
    eb_q: &'static [u8],
    ecat_a_q: &'static [u8],
    ecat_b_q: &'static [u8],
    ep_q: &'static [u8],
}

struct ParmV6Slices {
    use_relu2: bool,
    ea_scale: f32,
    es_scale: f32,
    eb_scale: f32,
    ep_scale: f32,
    ecat_a_scale: [f32; 8],
    ecat_s_scale: [f32; 8],
    ecat_b_scale: [f32; 8],
    ecat_p_scale: [f32; 8],
    tau_lo: [f32; 8],
    tau_hi: [f32; 8],
    tree_p1_leaf_scale: [f32; 32],
    tree_p2_leaf_scale: [f32; 32],
    tree_p1_active_cnt: [u16; 32],
    tree_p2_active_cnt: [u16; 32],
    validated_slots_mask: AtomicU32,

    w1_fast_q: &'static [u8],
    alpha1_fast: &'static [u8],
    b1_fast_sc: &'static [u8],
    wp_fast_q: &'static [u8],
    sp_fast: &'static [u8],
    bp_fast: &'static [u8],
    w_fast_out: &'static [u8],
    w_wide_cat: &'static [u8],
    w_emb_skip: &'static [u8],
    w_router: &'static [u8],
    b_router: &'static [u8],
    b_fast_cat: &'static [u8],

    w1_hs_q: &'static [u8],
    alpha1_hs: &'static [u8],
    b1_hs_sc: &'static [u8],
    experts: &'static [u8],

    seq_routes: &'static [u8],

    tree_slots: &'static [u8],

    ea_q: &'static [u8],
    es_q: &'static [u8],
    eb_q: &'static [u8],
    ecat_a_q: &'static [u8],
    ecat_s_q: &'static [u8],
    ecat_b_q: &'static [u8],
    ep_q: &'static [u8],
    ecat_p_q: &'static [u8],
}

impl ParmV6Slices {

    #[inline(always)]
    fn ensure_slot_trees_validated(&self, slot: usize) -> bool {
        let bit = 1u32 << slot;
        if (self.validated_slots_mask.load(Ordering::Relaxed) & bit) != 0 {
            return true;
        }
        self.validate_slot_trees_cold(slot, bit)
    }

    #[cold]
    fn validate_slot_trees_cold(&self, slot: usize, bit: u32) -> bool {
        let slot_base = slot * TREE_SLOT_BYTES_V6;
        let p1_cnt = (self.tree_p1_active_cnt[slot] as usize).min(N_OBLIV_P1_CAP_V6);
        for t in 0..p1_cnt {
            let off = slot_base + t * 32;
            for d in 0..6 {
                if (self.tree_slots[off + d] as usize) >= N_TREE_FEATS_P1_V6 {
                    return false;
                }
            }
        }
        let p2_base = slot_base + TREE_PASS_BYTES_V6;
        let p2_cnt = (self.tree_p2_active_cnt[slot] as usize).min(N_OBLIV_P2_CAP_V6);
        for t in 0..p2_cnt {
            let off = p2_base + t * 32;
            for d in 0..6 {
                if (self.tree_slots[off + d] as usize) >= N_TREE_FEATS_P2_V6 {
                    return false;
                }
            }
        }
        self.validated_slots_mask.fetch_or(bit, Ordering::Relaxed);
        true
    }
}

pub struct SalienceModel {
    pub loaded: bool,
    pub version: u32,
    #[allow(dead_code)]
    pub threshold: f32,
    hb_a_mask: usize,
    hb_b_mask: usize,
    h1_dim: usize,
    n_obliv_trees: usize,
    ea_scale: f32,
    eb_scale: f32,
    b2: f32,
    w1_q: &'static [u8],
    b1_folded: &'static [u8],
    w2_folded: &'static [u8],
    w_wide_cat: &'static [u8],
    ea_q: &'static [u8],
    eb_q: &'static [u8],
    obliv_trees: &'static [u8],
    v5: Option<Box<ParmV5Slices>>,
    v6: Option<Box<ParmV6Slices>>,
}

impl SalienceModel {
    fn empty_unloaded() -> Self {
        Self {
            loaded: false,
            version: 0,
            threshold: 0.175,
            hb_a_mask: 0,
            hb_b_mask: 0,
            h1_dim: 0,
            n_obliv_trees: 0,
            ea_scale: 0.0,
            eb_scale: 0.0,
            b2: 0.0,
            w1_q: &[],
            b1_folded: &[],
            w2_folded: &[],
            w_wide_cat: &[],
            ea_q: &[],
            eb_q: &[],
            obliv_trees: &[],
            v5: None,
            v6: None,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn is_v6(&self) -> bool {
        self.loaded && self.version == 6 && self.v6.is_some()
    }

    pub fn load_embedded() -> Self {

        Self::parse_static_bytes_inner(EMBEDDED_MODEL, false).unwrap_or_else(Self::empty_unloaded)
    }

    #[allow(dead_code)]
    pub fn parse_static_bytes(b: &'static [u8]) -> Option<Self> {
        Self::parse_static_bytes_inner(b, true)
    }

    fn parse_static_bytes_inner(b: &'static [u8], verify_checksum: bool) -> Option<Self> {
        if b.len() < HEADER_BYTES_V4 || &b[0..4] != b"PARM" {
            return None;
        }
        let version = read_le_u32(b, 4);
        if version == 6 {
            return Self::parse_v6_blackwell(b, verify_checksum);
        }
        if version == 5 {
            return Self::parse_v5_titan(b, verify_checksum);
        }
        let dense_dim = read_le_u32(b, 8) as usize;
        let hb_a = read_le_u32(b, 12) as usize;
        let ea_dim = read_le_u32(b, 16) as usize;
        let hb_b = read_le_u32(b, 20) as usize;
        let eb_dim = read_le_u32(b, 24) as usize;
        let h1_dim = read_le_u32(b, 28) as usize;
        let n_obliv_trees = read_le_u32(b, 32) as usize;
        let threshold = read_le_f32(b, 9);
        let ea_scale = read_le_f32(b, 10);
        let eb_scale = read_le_f32(b, 11);
        let _flags = read_le_u32(b, 48);

        if version != 4
            || dense_dim != DENSE_DIM_V4
            || !hb_a.is_power_of_two()
            || ea_dim != EA_DIM_V4
            || !hb_b.is_power_of_two()
            || eb_dim != EB_DIM_V4
            || h1_dim == 0
            || n_obliv_trees > 32
        {
            return None;
        }

        let mut off = HEADER_BYTES_V4;
        let w1_bytes = h1_dim * IN_DIM_V4;
        let b1_bytes = h1_dim * 4;
        let w2_bytes = h1_dim * 4;
        let wide_bytes = 6 * DENSE_DIM_V4 * 4;
        let ea_bytes = hb_a * EA_DIM_V4;
        let eb_bytes = hb_b * EB_DIM_V4;
        let ot_bytes = n_obliv_trees * OBLIV_TREE_BYTES;
        let total = off + w1_bytes + b1_bytes + w2_bytes + 4 + wide_bytes + ea_bytes + eb_bytes + ot_bytes;
        if b.len() != total {
            return None;
        }

        let w1_q = &b[off..off + w1_bytes];
        off += w1_bytes;
        let b1_folded = &b[off..off + b1_bytes];
        off += b1_bytes;
        let w2_folded = &b[off..off + w2_bytes];
        off += w2_bytes;
        let b2 = read_le_f32(&b[off..off + 4], 0);
        off += 4;
        let w_wide_cat = &b[off..off + wide_bytes];
        off += wide_bytes;
        let ea_q = &b[off..off + ea_bytes];
        off += ea_bytes;
        let eb_q = &b[off..off + eb_bytes];
        off += eb_bytes;
        let obliv_trees = &b[off..off + ot_bytes];

        let mut m = Self::empty_unloaded();
        m.loaded = true;
        m.version = 4;
        m.threshold = threshold;
        m.hb_a_mask = hb_a - 1;
        m.hb_b_mask = hb_b - 1;
        m.h1_dim = h1_dim;
        m.n_obliv_trees = n_obliv_trees;
        m.ea_scale = ea_scale;
        m.eb_scale = eb_scale;
        m.b2 = b2;
        m.w1_q = w1_q;
        m.b1_folded = b1_folded;
        m.w2_folded = w2_folded;
        m.w_wide_cat = w_wide_cat;
        m.ea_q = ea_q;
        m.eb_q = eb_q;
        m.obliv_trees = obliv_trees;
        Some(m)
    }

    fn parse_v5_titan(b: &'static [u8], verify_checksum: bool) -> Option<Self> {
        if b.len() != EXPECTED_BIN_BYTES_V5 {
            return None;
        }
        let flags = read_le_u32(b, 8);
        let dense_dim = read_le_u32(b, 12) as usize;
        let in_dim = read_le_u32(b, 16) as usize;
        let seq_dim = read_le_u32(b, 20) as usize;
        let h_fast = read_le_u32(b, 24) as usize;
        let h_hs = read_le_u32(b, 28) as usize;
        let h_hc = read_le_u32(b, 32) as usize;
        let hb_a = read_le_u32(b, 36) as usize;
        let ea_dim = read_le_u32(b, 40) as usize;
        let hb_b = read_le_u32(b, 44) as usize;
        let eb_dim = read_le_u32(b, 48) as usize;
        let hb_cat_a = read_le_u32(b, 52) as usize;
        let hb_cat_b = read_le_u32(b, 56) as usize;
        let hb_path = read_le_u32(b, 60) as usize;
        let ep_dim = read_le_u32(b, 64) as usize;
        let n_obliv_g = read_le_u32(b, 68) as usize;
        let n_obliv_c = read_le_u32(b, 72) as usize;
        let n_tree_f = read_le_u32(b, 76) as usize;

        if dense_dim != DENSE_DIM_V5
            || in_dim != IN_DIM_V5
            || seq_dim != SEQ_DIM_V5
            || h_fast != H_FAST_V5
            || h_hs != H_HEAVY_SHARED_V5
            || h_hc != H_HEAVY_CAT_V5
            || hb_a != 65536
            || ea_dim != EA_DIM_V5
            || hb_b != 65536
            || eb_dim != EB_DIM_V5
            || hb_cat_a != 65536
            || hb_cat_b != 65536
            || hb_path != 32768
            || ep_dim != EP_DIM_V5
            || n_obliv_g != 0
            || n_obliv_c != N_OBLIV_CAT_V5
            || n_tree_f != N_TREE_FEATS_V5
        {
            return None;
        }

        let threshold = read_le_f32(b, 20);
        let ea_scale = read_le_f32(b, 21);
        let eb_scale = read_le_f32(b, 22);
        let ep_scale = read_le_f32(b, 23);
        let mut ecat_a_scale = [0.0f32; 8];
        let mut ecat_b_scale = [0.0f32; 8];
        for i in 0..8 {
            ecat_a_scale[i] = read_le_f32(b, 28 + i);
            ecat_b_scale[i] = read_le_f32(b, 36 + i);
        }
        let mut tau_lo = [0.0f32; 6];
        let mut tau_hi = [0.0f32; 6];
        let mut tree_cat_leaf_scale = [0.0f32; 6];
        for i in 0..6 {
            tau_lo[i] = read_le_f32(b, 44 + i);
            tau_hi[i] = read_le_f32(b, 50 + i);
            tree_cat_leaf_scale[i] = read_le_f32(b, 56 + i);
        }
        let expected_cksum = read_le_u32(b, 248);
        if verify_checksum && expected_cksum != 0 && fnv32_bytes(&b[HEADER_BYTES_V5..]) != expected_cksum {
            return None;
        }

        let mut off = HEADER_BYTES_V5;
        let take = |off: &mut usize, len: usize| -> Option<&'static [u8]> {
            if *off + len > b.len() {
                return None;
            }
            let s = &b[*off..*off + len];
            *off += len;
            Some(s)
        };

        let w1_fast_q = take(&mut off, H_FAST_V5 * IN_DIM_V5)?;
        let alpha1_fast = take(&mut off, H_FAST_V5 * 4)?;
        let b1_fast_sc = take(&mut off, H_FAST_V5 * 4)?;
        let wp_fast_q = take(&mut off, SEQ_DIM_V5 * H_FAST_V5)?;
        let sp_fast = take(&mut off, SEQ_DIM_V5 * 4)?;
        let bp_fast = take(&mut off, SEQ_DIM_V5 * 4)?;
        let w_fast_out = take(&mut off, 6 * SEQ_DIM_V5 * 4)?;
        let w_wide_cat = take(&mut off, 6 * WIDE_DIM_V5 * 4)?;
        let w_emb_skip = take(&mut off, 6 * EMB_SKIP_DIM_V5 * 4)?;
        let b_fast_cat = take(&mut off, 6 * 4)?;
        let _pad1 = take(&mut off, 40)?;

        let w1_hs_q = take(&mut off, H_HEAVY_SHARED_V5 * IN_DIM_V5)?;
        let alpha1_hs = take(&mut off, H_HEAVY_SHARED_V5 * 4)?;
        let b1_hs_sc = take(&mut off, H_HEAVY_SHARED_V5 * 4)?;
        let w1_hc_q = take(&mut off, 6 * H_HEAVY_CAT_V5 * IN_DIM_V5)?;
        let alpha1_hc = take(&mut off, 6 * H_HEAVY_CAT_V5 * 4)?;
        let b1_hc_sc = take(&mut off, 6 * H_HEAVY_CAT_V5 * 4)?;
        let wp_hc_q = take(&mut off, 6 * SEQ_DIM_V5 * H_HEAVY_TOTAL_V5)?;
        let sp_hc = take(&mut off, 6 * SEQ_DIM_V5 * 4)?;
        let bp_hc = take(&mut off, 6 * SEQ_DIM_V5 * 4)?;

        let conv1_k = take(&mut off, 6 * 5 * SEQ_DIM_V5 * 4)?;
        let conv1_b = take(&mut off, 6 * SEQ_DIM_V5 * 4)?;
        let conv2_k = take(&mut off, 6 * 5 * SEQ_DIM_V5 * 4)?;
        let conv2_b = take(&mut off, 6 * SEQ_DIM_V5 * 4)?;
        let ssm_params = take(&mut off, 6 * 6 * SEQ_DIM_V5 * 4)?;
        let film_w = take(&mut off, 6 * 64 * 96 * 4)?;
        let film_b = take(&mut off, 6 * 64 * 4)?;
        let seq_head_w = take(&mut off, 6 * 4 * SEQ_DIM_V5 * 4)?;
        let seq_head_b = take(&mut off, 6 * 4 * 4)?;
        let _pad3 = take(&mut off, 32)?;

        let n_trees_tot = 6 * N_OBLIV_CAT_V5;
        let tree_headers = take(&mut off, n_trees_tot * 32)?;
        let tree_leaves = take(&mut off, n_trees_tot * 128)?;

        for t in 0..n_trees_tot {
            let base = t * 32;
            for d in 0..6 {
                if (tree_headers[base + d] as usize) >= N_TREE_FEATS_V5 {
                    return None;
                }
            }
        }

        let ea_q = take(&mut off, hb_a * EA_DIM_V5)?;
        let eb_q = take(&mut off, hb_b * EB_DIM_V5)?;
        let ecat_a_q = take(&mut off, hb_cat_a * 8)?;
        let ecat_b_q = take(&mut off, hb_cat_b * 8)?;
        let ep_q = take(&mut off, hb_path * EP_DIM_V5)?;

        if off != b.len() {
            return None;
        }

        let mut m = Self::empty_unloaded();
        m.loaded = true;
        m.version = 5;
        m.threshold = threshold;
        m.hb_a_mask = hb_a - 1;
        m.hb_b_mask = hb_b - 1;
        m.h1_dim = H_HEAVY_TOTAL_V5;
        m.n_obliv_trees = N_OBLIV_CAT_V5;
        m.ea_scale = ea_scale;
        m.eb_scale = eb_scale;
        m.v5 = Some(Box::new(ParmV5Slices {
            use_relu2: (flags & 1) != 0,
            ep_scale,
            ecat_a_scale,
            ecat_b_scale,
            tau_lo,
            tau_hi,
            tree_cat_leaf_scale,
            w1_fast_q,
            alpha1_fast,
            b1_fast_sc,
            wp_fast_q,
            sp_fast,
            bp_fast,
            w_fast_out,
            w_wide_cat,
            w_emb_skip,
            b_fast_cat,
            w1_hs_q,
            alpha1_hs,
            b1_hs_sc,
            w1_hc_q,
            alpha1_hc,
            b1_hc_sc,
            wp_hc_q,
            sp_hc,
            bp_hc,
            conv1_k,
            conv1_b,
            conv2_k,
            conv2_b,
            ssm_params,
            film_w,
            film_b,
            seq_head_w,
            seq_head_b,
            tree_headers,
            tree_leaves,
            ea_q,
            eb_q,
            ecat_a_q,
            ecat_b_q,
            ep_q,
        }));
        Some(m)
    }

    fn parse_v6_blackwell(b: &'static [u8], verify_checksum: bool) -> Option<Self> {
        if b.len() != EXPECTED_BIN_BYTES_V6 {
            return None;
        }
        let flags = read_le_u32(b, 8);
        let dense_dim = read_le_u32(b, 12) as usize;
        let in_dim = read_le_u32(b, 16) as usize;
        let seq_dim = read_le_u32(b, 20) as usize;
        let h_fast = read_le_u32(b, 24) as usize;
        let h_hs = read_le_u32(b, 28) as usize;
        let h_he = read_le_u32(b, 32) as usize;
        let n_routes = read_le_u32(b, 36) as usize;
        let n_experts = read_le_u32(b, 40) as usize;
        let film_bot = read_le_u32(b, 44) as usize;
        let seq_out = read_le_u32(b, 48) as usize;
        let hb_a = read_le_u32(b, 52) as usize;
        let hb_s = read_le_u32(b, 56) as usize;
        let hb_b = read_le_u32(b, 60) as usize;
        let hb_cat_a = read_le_u32(b, 64) as usize;
        let hb_cat_s = read_le_u32(b, 68) as usize;
        let hb_cat_b = read_le_u32(b, 72) as usize;
        let hb_path = read_le_u32(b, 76) as usize;
        let hb_cat_path = read_le_u32(b, 80) as usize;
        let emb_dims_packed = read_le_u32(b, 84);
        let _max_emits_packed = read_le_u32(b, 88);
        let n_obliv_p1_cap = read_le_u32(b, 92) as usize;
        let n_obliv_p2_cap = read_le_u32(b, 96) as usize;
        let tree_feats_packed = read_le_u32(b, 100);
        let expected_cksum = read_le_u32(b, 104);

        let ea_dim = (emb_dims_packed & 0xFF) as usize;
        let es_dim = ((emb_dims_packed >> 8) & 0xFF) as usize;
        let eb_dim = ((emb_dims_packed >> 16) & 0xFF) as usize;
        let ep_dim = ((emb_dims_packed >> 24) & 0xFF) as usize;
        let n_tf_p1 = (tree_feats_packed & 0xFFFF) as usize;
        let n_tf_p2 = ((tree_feats_packed >> 16) & 0xFFFF) as usize;

        if dense_dim != DENSE_DIM_V6
            || in_dim != IN_DIM_V6
            || seq_dim != SEQ_DIM_V6
            || h_fast != H_FAST_V6
            || h_hs != H_HEAVY_SHARED_V6
            || h_he != H_HEAVY_EXP_V6
            || n_routes != NUM_ROUTES_V6
            || n_experts != NUM_EXPERTS_V6
            || film_bot != FILM_BOT_V6
            || seq_out != SEQ_OUT_V6
            || hb_a != HB_A_V6
            || hb_s != HB_S_V6
            || hb_b != HB_B_V6
            || hb_cat_a != HB_A_V6
            || hb_cat_s != HB_S_V6
            || hb_cat_b != HB_B_V6
            || hb_path != HB_PATH_V6
            || hb_cat_path != HB_PATH_V6
            || ea_dim != EA_DIM_V6
            || es_dim != ES_DIM_V6
            || eb_dim != EB_DIM_V6
            || ep_dim != EP_DIM_V6
            || n_obliv_p1_cap != N_OBLIV_P1_CAP_V6
            || n_obliv_p2_cap != N_OBLIV_P2_CAP_V6
            || n_tf_p1 != N_TREE_FEATS_P1_V6
            || n_tf_p2 != N_TREE_FEATS_P2_V6
        {
            return None;
        }

        let threshold = read_le_f32(b, 27);
        let ea_scale = read_le_f32(b, 28);
        let es_scale = read_le_f32(b, 29);
        let eb_scale = read_le_f32(b, 30);
        let ep_scale = read_le_f32(b, 31);

        let mut ecat_a_scale = [0.0f32; 8];
        let mut ecat_s_scale = [0.0f32; 8];
        let mut ecat_b_scale = [0.0f32; 8];
        let mut ecat_p_scale = [0.0f32; 8];
        let mut tau_lo = [0.0f32; 8];
        let mut tau_hi = [0.0f32; 8];
        for i in 0..8 {
            ecat_a_scale[i] = read_le_f32(b, 35 + i);
            ecat_s_scale[i] = read_le_f32(b, 43 + i);
            ecat_b_scale[i] = read_le_f32(b, 51 + i);
            ecat_p_scale[i] = read_le_f32(b, 59 + i);
            tau_lo[i] = read_le_f32(b, 67 + i);
            tau_hi[i] = read_le_f32(b, 75 + i);
        }

        let mut tree_p1_leaf_scale = [0.0f32; 32];
        let mut tree_p2_leaf_scale = [0.0f32; 32];
        let mut tree_p1_active_cnt = [0u16; 32];
        let mut tree_p2_active_cnt = [0u16; 32];
        for s in 0..32 {
            tree_p1_leaf_scale[s] = read_le_f32(b, 83 + s);
            tree_p2_leaf_scale[s] = read_le_f32(b, 115 + s);
            let c1 = read_le_u16(b, 588 + s * 2);
            let c2 = read_le_u16(b, 652 + s * 2);
            if (c1 as usize) > N_OBLIV_P1_CAP_V6 || (c2 as usize) > N_OBLIV_P2_CAP_V6 {
                return None;
            }
            tree_p1_active_cnt[s] = c1;
            tree_p2_active_cnt[s] = c2;
        }

        if verify_checksum && fnv32_bytes(&b[HEADER_BYTES_V6..]) != expected_cksum {
            return None;
        }

        let mut off = HEADER_BYTES_V6;
        let take = |off: &mut usize, len: usize| -> Option<&'static [u8]> {
            if *off + len > b.len() {
                return None;
            }
            let s = &b[*off..*off + len];
            *off += len;
            Some(s)
        };

        let w1_fast_q = take(&mut off, H_FAST_V6 * IN_DIM_V6)?;
        let alpha1_fast = take(&mut off, H_FAST_V6 * 4)?;
        let b1_fast_sc = take(&mut off, H_FAST_V6 * 4)?;
        let wp_fast_q = take(&mut off, SEQ_DIM_V6 * H_FAST_V6)?;
        let sp_fast = take(&mut off, SEQ_DIM_V6 * 4)?;
        let bp_fast = take(&mut off, SEQ_DIM_V6 * 4)?;
        let w_fast_out = take(&mut off, NUM_ROUTES_V6 * SEQ_DIM_V6 * 4)?;
        let w_wide_cat = take(&mut off, NUM_ROUTES_V6 * WIDE_DIM_V6 * 4)?;
        let w_emb_skip = take(&mut off, NUM_ROUTES_V6 * EMB_TOTAL_DIM_V6 * 4)?;
        let w_router = take(&mut off, NUM_ROUTES_V6 * NUM_EXPERTS_V6 * (SEQ_DIM_V6 * 3) * 4)?;
        let b_router = take(&mut off, NUM_ROUTES_V6 * NUM_EXPERTS_V6 * 4)?;
        let b_fast_cat = take(&mut off, NUM_ROUTES_V6 * 4)?;
        let _pad1 = take(&mut off, 32)?;

        let w1_hs_q = take(&mut off, H_HEAVY_SHARED_V6 * IN_DIM_V6)?;
        let alpha1_hs = take(&mut off, H_HEAVY_SHARED_V6 * 4)?;
        let b1_hs_sc = take(&mut off, H_HEAVY_SHARED_V6 * 4)?;
        let experts = take(&mut off, NUM_SLOTS_V6 * EXPERT_SLOT_BYTES_V6)?;

        let seq_routes = take(&mut off, NUM_ROUTES_V6 * SEQ_ROUTE_BYTES_V6)?;

        let tree_slots = take(&mut off, NUM_SLOTS_V6 * TREE_SLOT_BYTES_V6)?;

        let validated_slots_mask = if verify_checksum {
            for s in 0..NUM_SLOTS_V6 {
                let sbase = s * TREE_SLOT_BYTES_V6;
                for t in 0..N_OBLIV_P1_CAP_V6 {
                    let hbase = sbase + t * 32;
                    for d in 0..6 {
                        if (tree_slots[hbase + d] as usize) >= N_TREE_FEATS_P1_V6 {
                            return None;
                        }
                    }
                }
                let p2base = sbase + TREE_PASS_BYTES_V6;
                for t in 0..N_OBLIV_P2_CAP_V6 {
                    let hbase = p2base + t * 32;
                    for d in 0..6 {
                        if (tree_slots[hbase + d] as usize) >= N_TREE_FEATS_P2_V6 {
                            return None;
                        }
                    }
                }
            }
            AtomicU32::new(u32::MAX)
        } else {
            AtomicU32::new(0)
        };

        let ea_q = take(&mut off, HB_A_V6 * EA_DIM_V6)?;
        let es_q = take(&mut off, HB_S_V6 * ES_DIM_V6)?;
        let eb_q = take(&mut off, HB_B_V6 * EB_DIM_V6)?;
        let ecat_a_q = take(&mut off, HB_A_V6 * NUM_ROUTES_V6)?;
        let ecat_s_q = take(&mut off, HB_S_V6 * NUM_ROUTES_V6)?;
        let ecat_b_q = take(&mut off, HB_B_V6 * NUM_ROUTES_V6)?;
        let ep_q = take(&mut off, HB_PATH_V6 * EP_DIM_V6)?;
        let ecat_p_q = take(&mut off, HB_PATH_V6 * NUM_ROUTES_V6)?;

        if off != b.len() {
            return None;
        }

        let mut m = Self::empty_unloaded();
        m.loaded = true;
        m.version = 6;
        m.threshold = threshold;
        m.hb_a_mask = HB_A_V6 - 1;
        m.hb_b_mask = HB_B_V6 - 1;
        m.h1_dim = H_HEAVY_TOTAL_V6;
        m.n_obliv_trees = N_OBLIV_P1_CAP_V6;
        m.ea_scale = ea_scale;
        m.eb_scale = eb_scale;
        m.v6 = Some(Box::new(ParmV6Slices {
            use_relu2: (flags & 1) != 0,
            ea_scale,
            es_scale,
            eb_scale,
            ep_scale,
            ecat_a_scale,
            ecat_s_scale,
            ecat_b_scale,
            ecat_p_scale,
            tau_lo,
            tau_hi,
            tree_p1_leaf_scale,
            tree_p2_leaf_scale,
            tree_p1_active_cnt,
            tree_p2_active_cnt,
            validated_slots_mask,
            w1_fast_q,
            alpha1_fast,
            b1_fast_sc,
            wp_fast_q,
            sp_fast,
            bp_fast,
            w_fast_out,
            w_wide_cat,
            w_emb_skip,
            w_router,
            b_router,
            b_fast_cat,
            w1_hs_q,
            alpha1_hs,
            b1_hs_sc,
            experts,
            seq_routes,
            tree_slots,
            ea_q,
            es_q,
            eb_q,
            ecat_a_q,
            ecat_s_q,
            ecat_b_q,
            ep_q,
            ecat_p_q,
        }));
        Some(m)
    }

    #[inline(always)]
    fn build_quantized_input(
        &self,
        hash_a_line: &str,
        code_trimmed: &str,
        feats: &[f32; DENSE_DIM_V4],
    ) -> [u8; IN_DIM_V4] {
        let mut x = [0.0f32; IN_DIM_V4];
        x[..DENSE_DIM_V4].copy_from_slice(feats);

        let mut sum_a = [0i32; EA_DIM_V4];
        let mut cnt_a = 0usize;
        for_each_tier_a_hash(hash_a_line, self.hb_a_mask, MAX_EMITS_A, |idx| {
            let base = idx * EA_DIM_V4;
            for d in 0..EA_DIM_V4 {
                sum_a[d] += (self.ea_q[base + d] as i8) as i32;
            }
            cnt_a += 1;
        });
        if cnt_a > 0 {
            let scale = self.ea_scale / (cnt_a as f32).sqrt();
            for d in 0..EA_DIM_V4 {
                x[56 + d] = (sum_a[d] as f32) * scale;
            }
        }

        let mut sum_b = [0i32; EB_DIM_V4];
        let mut cnt_b = 0usize;
        for_each_tier_b_hash(code_trimmed, self.hb_b_mask, MAX_EMITS_B, |idx| {
            let base = idx * EB_DIM_V4;
            for d in 0..EB_DIM_V4 {
                sum_b[d] += (self.eb_q[base + d] as i8) as i32;
            }
            cnt_b += 1;
        });
        if cnt_b > 0 {
            let scale = self.eb_scale / (cnt_b as f32).sqrt();
            for d in 0..EB_DIM_V4 {
                x[60 + d] = (sum_b[d] as f32) * scale;
            }
        }

        quantize_x_u8(&x)
    }

    #[inline(always)]
    fn eval_obliv_trees(&self, feats: &[f32; DENSE_DIM_V4]) -> f32 {
        let mut sum = 0.0f32;
        let buf = self.obliv_trees;
        for t in 0..self.n_obliv_trees {
            let base = t * OBLIV_TREE_BYTES;
            let f0 = (buf[base] as usize).min(DENSE_DIM_V4 - 1);
            let f1 = (buf[base + 1] as usize).min(DENSE_DIM_V4 - 1);
            let f2 = (buf[base + 2] as usize).min(DENSE_DIM_V4 - 1);
            let f3 = (buf[base + 3] as usize).min(DENSE_DIM_V4 - 1);
            let thr_slice = &buf[base + 4..base + 20];
            let b0 = (feats[f0] > read_le_f32(thr_slice, 0)) as usize;
            let b1 = (feats[f1] > read_le_f32(thr_slice, 1)) as usize;
            let b2 = (feats[f2] > read_le_f32(thr_slice, 2)) as usize;
            let b3 = (feats[f3] > read_le_f32(thr_slice, 3)) as usize;
            let leaf_idx = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            sum += read_le_f32(&buf[base + 20..base + OBLIV_TREE_BYTES], leaf_idx);
        }
        sum
    }

    fn score_logit_from_xu8_scalar(
        &self,
        feats: &[f32; DENSE_DIM_V4],
        x_u8: &[u8; IN_DIM_V4],
        category_id: u8,
    ) -> f32 {
        let cid = (category_id as usize).min(5);
        let wide_off = cid * DENSE_DIM_V4 * 4;
        let wide_slice = &self.w_wide_cat[wide_off..wide_off + DENSE_DIM_V4 * 4];
        let mut z = self.b2 + dot_le_f32_56_scalar(wide_slice, feats);
        z += hidden_relu_dot_scalar(self.w1_q, self.b1_folded, self.w2_folded, x_u8, self.h1_dim);
        z += self.eval_obliv_trees(feats);
        z
    }

    fn score_logit_from_xu8(
        &self,
        feats: &[f32; DENSE_DIM_V4],
        x_u8: &[u8; IN_DIM_V4],
        category_id: u8,
    ) -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                let cid = (category_id as usize).min(5);
                let wide_off = cid * DENSE_DIM_V4 * 4;
                let wide_slice = &self.w_wide_cat[wide_off..wide_off + DENSE_DIM_V4 * 4];
                let wide = unsafe { dot_le_f32_56_avx2(wide_slice, feats) };
                let hidden = unsafe {
                    hidden_relu_dot_avx2(self.w1_q, self.b1_folded, self.w2_folded, x_u8, self.h1_dim)
                };
                return self.b2 + wide + hidden + self.eval_obliv_trees(feats);
            }
        }
        self.score_logit_from_xu8_scalar(feats, x_u8, category_id)
    }

    #[inline(never)]
    pub fn score_line_v4_parts(
        &self,
        hash_a_line: &str,
        code_trimmed: &str,
        feats: &[f32; DENSE_DIM_V4],
        category_id: u8,
    ) -> f32 {
        if !self.loaded {
            return 0.5;
        }
        if self.version == 5 || self.version == 6 {
            let ha = [hash_a_line];
            let tr = [code_trimmed];
            let fs = [*feats];
            return self.score_doc_v5_parts(&ha, &tr, &fs, category_id)[0];
        }
        let x_u8 = self.build_quantized_input(hash_a_line, code_trimmed, feats);
        let z = self.score_logit_from_xu8(feats, &x_u8, category_id);
        sigmoid(z.clamp(-20.0, 20.0))
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn score_line_v4(
        &self,
        line: &str,
        feats: &[f32; DENSE_DIM_V4],
        category_id: u8,
    ) -> f32 {
        let cid = category_id.min(5);
        match cid {
            0 => {
                let code = strip_line_prefix_ex(line, false).1;
                self.score_line_v4_parts(code, code.trim(), feats, 0)
            }
            1 => {
                let code = parse_grep_line_v4(line).map_or(line, |(_, c)| c);
                self.score_line_v4_parts(line, code.trim(), feats, 1)
            }
            _ => self.score_line_v4_parts(line, line.trim(), feats, cid),
        }
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn predict_doc_dual(&self, lines: &[&str], category: &str, focus: &DocFocus) -> DualPred {
        self.predict_doc_dual_with_context(lines, category, focus, Some(focus), None, None, &[])
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn predict_doc_dual_with_context(
        &self,
        lines: &[&str],
        category: &str,
        doc_focus: &DocFocus,
        qctx_focus: Option<&DocFocus>,
        obs_path: Option<&str>,
        command: Option<&str>,
        qctx_raw: &[&str],
    ) -> DualPred {
        let n = lines.len();
        let raw_cid = category_str_to_id_v6(category);
        if !self.loaded || n == 0 {
            let route = if self.version == 6 {
                dispatch_route_v6(raw_cid, 0)
            } else {
                (if raw_cid < 6 { raw_cid } else { 0 }) as usize
            };
            return DualPred {
                sal: vec![0.5; n],
                mk: vec![0.5; n],
                route,
            };
        }
        if self.version == 6 {
            let doc = extract_doc_features_v6(
                lines,
                doc_focus,
                qctx_focus,
                raw_cid,
                obs_path,
                command,
                qctx_raw,
            );
            return self.score_doc_v6_dual(&doc);
        }
        let v5_cid = if raw_cid < 6 { raw_cid } else { 0 };
        if self.version == 5 {
            let doc = extract_doc_features_v5(lines, doc_focus, qctx_focus, v5_cid, obs_path);
            let sal = self.score_doc_v5(&doc, v5_cid);
            let mk = sal.clone();
            return DualPred {
                sal,
                mk,
                route: v5_cid as usize,
            };
        }
        let f56 = extract_doc_dense_features_v4(lines, doc_focus, qctx_focus, v5_cid, obs_path);
        let sal = self.score_doc_v5_raw(lines, &f56, v5_cid);
        let mk = sal.clone();
        DualPred {
            sal,
            mk,
            route: v5_cid as usize,
        }
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn predict_doc(&self, lines: &[&str], category: &str, focus: &DocFocus) -> Vec<f32> {
        self.predict_doc_dual(lines, category, focus).sal
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn score_doc_v6_dual(&self, doc: &DocFeaturesV6) -> DualPred {
        let n = doc.dense.len();
        if !self.loaded || n == 0 || self.v6.is_none() {
            return DualPred {
                sal: vec![0.5; n],
                mk: vec![0.5; n],
                route: doc.route_id.min(NUM_ROUTES_V6 - 1),
            };
        }
        let (z_sal, z_mk, route, _expert) = self.score_doc_v6_dual_logits(doc);
        let sal = z_sal.into_iter().map(|z| sigmoid(z.clamp(-20.0, 20.0))).collect();
        let mk = z_mk.into_iter().map(|z| sigmoid(z.clamp(-20.0, 20.0))).collect();
        DualPred { sal, mk, route }
    }

    #[allow(dead_code)]
    pub fn score_doc_v6_dual_logits(&self, doc: &DocFeaturesV6) -> (Vec<f32>, Vec<f32>, usize, usize) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { self.score_doc_v6_dual_logits_avx2_fma(doc) };
            }
        }
        self.score_doc_v6_dual_logits_scalar(doc)
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn score_doc_v5(&self, doc: &DocFeaturesV5, category_id: u8) -> Vec<f32> {
        let n = doc.dense.len();
        if !self.loaded || n == 0 {
            return vec![0.5; n];
        }
        let logits = self.score_doc_v5_logits_from_doc(doc, category_id);
        logits.into_iter().map(|z| sigmoid(z.clamp(-20.0, 20.0))).collect()
    }

    #[inline(never)]
    pub fn score_doc_v5_parts(
        &self,
        ha_lines: &[&str],
        trim_lines: &[&str],
        feats: &[[f32; DENSE_DIM_V4]],
        category_id: u8,
    ) -> Vec<f32> {
        let n = feats.len();
        if !self.loaded || n == 0 {
            return vec![0.5; n];
        }
        if self.version == 6 {
            let doc = build_standalone_v6_doc(ha_lines, trim_lines, feats, category_id);
            return self.score_doc_v6_dual(&doc).sal;
        }
        if self.version != 5 {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(self.score_line_v4_parts(ha_lines[i], trim_lines[i], &feats[i], category_id));
            }
            return out;
        }
        let cid = category_id.min(5);
        let ptr = feats.as_ptr() as usize;
        let fp = f56_fingerprint(feats);
        let cached = LAST_V5_DOC.with(|cell| {
            let b = cell.borrow();
            if let Some(ref entry) = *b {
                if entry.ptr == ptr && entry.len == n && entry.cid == cid && entry.fp == fp {
                    return Some(self.score_doc_v5(&entry.doc, cid));
                }
            }
            None
        });
        if let Some(probs) = cached {
            return probs;
        }

        let doc = build_standalone_v5_doc(ha_lines, trim_lines, feats);
        self.score_doc_v5(&doc, cid)
    }

    #[inline(never)]
    pub fn score_doc_v5_raw(
        &self,
        lines: &[&str],
        feats: &[[f32; DENSE_DIM_V4]],
        category_id: u8,
    ) -> Vec<f32> {
        let n = lines.len();
        if !self.loaded || n == 0 {
            return vec![0.5; n];
        }
        let cid = category_id.min(5);
        if self.version == 5 {
            let ptr = feats.as_ptr() as usize;
            let fp = f56_fingerprint(feats);
            let cached = LAST_V5_DOC.with(|cell| {
                let b = cell.borrow();
                if let Some(ref entry) = *b {
                    if entry.ptr == ptr && entry.len == n && entry.cid == cid && entry.fp == fp {
                        return Some(self.score_doc_v5(&entry.doc, cid));
                    }
                }
                None
            });
            if let Some(probs) = cached {
                return probs;
            }
        }
        match cid {
            0 => {
                let allow_bare = detect_colon_numbered(lines);
                let mut ha = Vec::with_capacity(n);
                let mut tr = Vec::with_capacity(n);
                for &l in lines {
                    let c = strip_line_prefix_ex(l, allow_bare).1;
                    ha.push(c);
                    tr.push(c.trim());
                }
                self.score_doc_v5_parts(&ha, &tr, feats, 0)
            }
            1 => {
                let mut tr = Vec::with_capacity(n);
                for &l in lines {
                    let c = parse_grep_line_v4(l).map_or(l, |(_, c)| c);
                    tr.push(c.trim());
                }
                self.score_doc_v5_parts(lines, &tr, feats, 1)
            }
            _ => {
                let tr: Vec<&str> = lines.iter().map(|l| l.trim()).collect();
                self.score_doc_v5_parts(lines, &tr, feats, cid)
            }
        }
    }

    pub fn score_doc_v5_logits_from_doc(&self, doc: &DocFeaturesV5, category_id: u8) -> Vec<f32> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { self.score_doc_v5_logits_avx2_fma(doc, category_id) };
            }
        }
        self.score_doc_v5_logits_scalar(doc, category_id)
    }

    pub fn score_doc_v5_logits_scalar(&self, doc: &DocFeaturesV5, category_id: u8) -> Vec<f32> {
        let v5 = match self.v5.as_deref() {
            Some(v) => v,
            None => return vec![0.0; doc.dense.len()],
        };
        let n = doc.dense.len();
        if n == 0 {
            return Vec::new();
        }
        let cid = (category_id as usize).min(5);
        let use_relu2 = v5.use_relu2;
        let max_pre = if use_relu2 { RELU2_MAX_PRE } else { 128.0f32 };

        let mut path_embs = vec![[0.0f32; EP_DIM_V5]; doc.path_spans.len().max(1)];
        for (pi, &(st, raw_cnt)) in doc.path_spans.iter().enumerate() {
            if raw_cnt > 0 {
                let mut sp = [0i32; EP_DIM_V5];
                let end = (st as usize) + (raw_cnt as usize);
                for &idx in &doc.path_buckets[st as usize..end.min(doc.path_buckets.len())] {
                    let base = (idx as usize) * EP_DIM_V5;
                    for d in 0..EP_DIM_V5 {
                        sp[d] += (v5.ep_q[base + d] as i8) as i32;
                    }
                }
                let sc = v5.ep_scale * INV_SQRT_LUT[(raw_cnt as usize).min(64)];
                for d in 0..EP_DIM_V5 {
                    path_embs[pi][d] = (sp[d] as f32) * sc;
                }
            }
        }

        let mut x_u8_all = vec![[0u8; IN_DIM_V5]; n];
        let mut catlex_all = vec![[0.0f32; CATLEX_DIM_V5]; n];
        let mut u_all = vec![[0.0f32; SEQ_DIM_V5]; n];
        let mut z_fast = vec![0.0f32; n];

        let b_fast = read_le_f32(v5.b_fast_cat, cid);
        let wide_off = cid * WIDE_DIM_V5;
        let eskip_off = cid * EMB_SKIP_DIM_V5;
        let fout_off = cid * SEQ_DIM_V5;

        for i in 0..n {
            let mut x = [0.0f32; IN_DIM_V5];
            x[..DENSE_DIM_V5].copy_from_slice(&doc.dense[i]);

            let (sa_st, ca_cnt) = doc.ha_spans[i];
            if ca_cnt > 0 {
                let mut sum_a = [0i32; EA_DIM_V5];
                let mut sum_c = [0i32; 8];
                let s = sa_st as usize;
                let e = (s + ca_cnt as usize).min(doc.ha_buckets.len());
                for &idx in &doc.ha_buckets[s..e] {
                    let iu = idx as usize;
                    let ba = iu * EA_DIM_V5;
                    for d in 0..EA_DIM_V5 {
                        sum_a[d] += (v5.ea_q[ba + d] as i8) as i32;
                    }
                    let bc = iu * 8;
                    for c in 0..8 {
                        sum_c[c] += (v5.ecat_a_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(ca_cnt as usize).min(64)];
                let sa = self.ea_scale * inv;
                for d in 0..EA_DIM_V5 {
                    x[112 + d] = (sum_a[d] as f32) * sa;
                }
                for c in 0..8 {
                    let v = (sum_c[c] as f32) * (v5.ecat_a_scale[c] * inv);
                    x[96 + c] = v;
                    catlex_all[i][c] = v;
                }
            }

            let (sb_st, cb_cnt) = doc.hb_spans[i];
            if cb_cnt > 0 {
                let mut sum_b = [0i32; EB_DIM_V5];
                let mut sum_c = [0i32; 8];
                let s = sb_st as usize;
                let e = (s + cb_cnt as usize).min(doc.hb_buckets.len());
                for &idx in &doc.hb_buckets[s..e] {
                    let iu = idx as usize;
                    let bb = iu * EB_DIM_V5;
                    for d in 0..EB_DIM_V5 {
                        sum_b[d] += (v5.eb_q[bb + d] as i8) as i32;
                    }
                    let bc = iu * 8;
                    for c in 0..8 {
                        sum_c[c] += (v5.ecat_b_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(cb_cnt as usize).min(64)];
                let sb = self.eb_scale * inv;
                for d in 0..EB_DIM_V5 {
                    x[128 + d] = (sum_b[d] as f32) * sb;
                }
                for c in 0..8 {
                    let v = (sum_c[c] as f32) * (v5.ecat_b_scale[c] * inv);
                    x[104 + c] = v;
                    catlex_all[i][8 + c] = v;
                }
            }

            let pi = (doc.line_path_idx[i] as usize).min(path_embs.len() - 1);
            x[144..160].copy_from_slice(&path_embs[pi]);

            let x_u8 = quantize_x_u8_160_scalar(&x);
            x_u8_all[i] = x_u8;

            let mut hf_u8 = [0u8; H_FAST_V5];
            for j in 0..H_FAST_V5 {
                let row = &v5.w1_fast_q[j * IN_DIM_V5..(j + 1) * IN_DIM_V5];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V5 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(read_le_f32(v5.alpha1_fast, j), read_le_f32(v5.b1_fast_sc, j));
                let c = pre.clamp(0.0, max_pre);
                let act = if use_relu2 { c * c } else { c };
                hf_u8[j] = round_even_u8_pos(act);
            }
            let mut u = [0.0f32; SEQ_DIM_V5];
            for r in 0..SEQ_DIM_V5 {
                let row = &v5.wp_fast_q[r * H_FAST_V5..(r + 1) * H_FAST_V5];
                let mut dot = 0i32;
                for k in 0..H_FAST_V5 {
                    dot += (hf_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                u[r] = (dot as f32).mul_add(read_le_f32(v5.sp_fast, r), read_le_f32(v5.bp_fast, r));
            }
            u_all[i] = u;

            let mut z = b_fast;
            for k in 0..WIDE_DIM_V5 {
                z = x[k].mul_add(read_le_f32(v5.w_wide_cat, wide_off + k), z);
            }
            for k in 0..EMB_SKIP_DIM_V5 {
                z = x[112 + k].mul_add(read_le_f32(v5.w_emb_skip, eskip_off + k), z);
            }
            for r in 0..SEQ_DIM_V5 {
                z = u[r].mul_add(read_le_f32(v5.w_fast_out, fout_off + r), z);
            }
            z_fast[i] = z;
        }

        let lo = v5.tau_lo[cid];
        let hi = v5.tau_hi[cid];
        let hc_w_off = cid * H_HEAVY_CAT_V5 * IN_DIM_V5;
        let hc_a_off = cid * H_HEAVY_CAT_V5;
        let wp_h_off = cid * SEQ_DIM_V5 * H_HEAVY_TOTAL_V5;
        let sp_h_off = cid * SEQ_DIM_V5;

        for i in 0..n {
            let zf = z_fast[i];
            let is_ew = doc.dense[i][26] > 0.5 || doc.dense[i][27] > 0.5;
            if !((zf >= lo && zf <= hi) || (is_ew && zf <= hi)) {
                continue;
            }
            let x_u8 = &x_u8_all[i];
            let mut h_both = [0u8; H_HEAVY_TOTAL_V5];
            for j in 0..H_HEAVY_SHARED_V5 {
                let row = &v5.w1_hs_q[j * IN_DIM_V5..(j + 1) * IN_DIM_V5];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V5 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(read_le_f32(v5.alpha1_hs, j), read_le_f32(v5.b1_hs_sc, j));
                let c = pre.clamp(0.0, max_pre);
                h_both[j] = round_even_u8_pos(if use_relu2 { c * c } else { c });
            }
            for j in 0..H_HEAVY_CAT_V5 {
                let base = hc_w_off + j * IN_DIM_V5;
                let row = &v5.w1_hc_q[base..base + IN_DIM_V5];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V5 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(
                    read_le_f32(v5.alpha1_hc, hc_a_off + j),
                    read_le_f32(v5.b1_hc_sc, hc_a_off + j),
                );
                let c = pre.clamp(0.0, max_pre);
                h_both[H_HEAVY_SHARED_V5 + j] = round_even_u8_pos(if use_relu2 { c * c } else { c });
            }
            for r in 0..SEQ_DIM_V5 {
                let base = wp_h_off + r * H_HEAVY_TOTAL_V5;
                let row = &v5.wp_hc_q[base..base + H_HEAVY_TOTAL_V5];
                let mut dot = 0i32;
                for k in 0..H_HEAVY_TOTAL_V5 {
                    dot += (h_both[k] as i32) * ((row[k] as i8) as i32);
                }
                u_all[i][r] += (dot as f32).mul_add(
                    read_le_f32(v5.sp_hc, sp_h_off + r),
                    read_le_f32(v5.bp_hc, sp_h_off + r),
                );
            }
        }

        let mut c1 = vec![[0.0f32; SEQ_DIM_V5]; n];
        let mut c2 = vec![[0.0f32; SEQ_DIM_V5]; n];
        let c1k_off = cid * 5 * SEQ_DIM_V5;
        let c1b_off = cid * SEQ_DIM_V5;
        const S1: [isize; 5] = [-2, -1, 0, 1, 2];
        const S2: [isize; 5] = [-4, -2, 0, 2, 4];

        let mut b_c1 = [0.0f32; SEQ_DIM_V5];
        let mut b_c2 = [0.0f32; SEQ_DIM_V5];
        for k in 0..SEQ_DIM_V5 {
            b_c1[k] = read_le_f32(v5.conv1_b, c1b_off + k);
            b_c2[k] = read_le_f32(v5.conv2_b, c1b_off + k);
        }
        for t in 0..n {
            let mut acc = b_c1;
            for (m, &sh) in S1.iter().enumerate() {
                let si = t as isize + sh;
                if si >= 0 && (si as usize) < n {
                    let src = &u_all[si as usize];
                    let off = c1k_off + m * SEQ_DIM_V5;
                    for k in 0..SEQ_DIM_V5 {
                        acc[k] = src[k].mul_add(read_le_f32(v5.conv1_k, off + k), acc[k]);
                    }
                }
            }
            for k in 0..SEQ_DIM_V5 {
                c1[t][k] = acc[k].max(0.0);
            }
        }
        for t in 0..n {
            let mut acc = b_c2;
            for (m, &sh) in S2.iter().enumerate() {
                let si = t as isize + sh;
                if si >= 0 && (si as usize) < n {
                    let src = &c1[si as usize];
                    let off = c1k_off + m * SEQ_DIM_V5;
                    for k in 0..SEQ_DIM_V5 {
                        acc[k] = src[k].mul_add(read_le_f32(v5.conv2_k, off + k), acc[k]);
                    }
                }
            }
            for k in 0..SEQ_DIM_V5 {
                c2[t][k] = acc[k].max(0.0);
            }
        }

        let ssm_base = cid * 6 * SEQ_DIM_V5;
        let mut af = [0.0f32; SEQ_DIM_V5];
        let mut bf = [0.0f32; SEQ_DIM_V5];
        let mut ab = [0.0f32; SEQ_DIM_V5];
        let mut bb = [0.0f32; SEQ_DIM_V5];
        let mut mf = [0.0f32; SEQ_DIM_V5];
        let mut mb = [0.0f32; SEQ_DIM_V5];
        for k in 0..SEQ_DIM_V5 {
            af[k] = read_le_f32(v5.ssm_params, ssm_base + k);
            bf[k] = read_le_f32(v5.ssm_params, ssm_base + 32 + k);
            ab[k] = read_le_f32(v5.ssm_params, ssm_base + 64 + k);
            bb[k] = read_le_f32(v5.ssm_params, ssm_base + 96 + k);
            mf[k] = read_le_f32(v5.ssm_params, ssm_base + 128 + k);
            mb[k] = read_le_f32(v5.ssm_params, ssm_base + 160 + k);
        }

        let mut s_out = vec![[0.0f32; SEQ_DIM_V5]; n];
        let mut hf = [0.0f32; SEQ_DIM_V5];
        let mut g_sum = [0.0f32; SEQ_DIM_V5];
        let mut g_sq = [0.0f32; SEQ_DIM_V5];
        let mut g_max = [f32::NEG_INFINITY; SEQ_DIM_V5];
        for t in 0..n {
            let ut = &u_all[t];
            for k in 0..24 {
                let v = ut[k];
                g_sum[k] += v;
                g_sq[k] = v.mul_add(v, g_sq[k]);
                if v > g_max[k] {
                    g_max[k] = v;
                }
                hf[k] = hf[k].mul_add(af[k], v * bf[k]);
                s_out[t][k] = hf[k] * mf[k];
            }
            for k in 24..32 {
                let v = ut[k];
                g_sum[k] += v;
                g_sq[k] = v.mul_add(v, g_sq[k]);
                if v > g_max[k] {
                    g_max[k] = v;
                }
                hf[k] = (hf[k] * af[k]).max(v * bf[k]);
                s_out[t][k] = hf[k] * mf[k];
            }
        }
        let mut hb = [0.0f32; SEQ_DIM_V5];
        for t in (0..n).rev() {
            let ut = &u_all[t];
            for k in 0..24 {
                hb[k] = hb[k].mul_add(ab[k], ut[k] * bb[k]);
                s_out[t][k] = hb[k].mul_add(mb[k], s_out[t][k]);
            }
            for k in 24..32 {
                hb[k] = (hb[k] * ab[k]).max(ut[k] * bb[k]);
                s_out[t][k] = hb[k].mul_add(mb[k], s_out[t][k]);
            }
        }

        let inv_n = 1.0f32 / (n as f32);
        let mut g_doc = [0.0f32; 96];
        for k in 0..32 {
            g_doc[k] = g_sum[k] * inv_n;
            g_doc[32 + k] = g_max[k];
            g_doc[64 + k] = (g_sq[k] * inv_n + 1e-6).sqrt();
        }
        let fw_off = cid * 64 * 96;
        let fb_off = cid * 64;
        let mut gamma = [0.0f32; 32];
        let mut beta = [0.0f32; 32];
        for r in 0..32 {
            let mut sg = read_le_f32(v5.film_b, fb_off + r);
            let mut sb = read_le_f32(v5.film_b, fb_off + 32 + r);
            let rg = fw_off + r * 96;
            let rb = fw_off + (32 + r) * 96;
            for k in 0..96 {
                sg = g_doc[k].mul_add(read_le_f32(v5.film_w, rg + k), sg);
                sb = g_doc[k].mul_add(read_le_f32(v5.film_w, rb + k), sb);
            }
            gamma[r] = 1.0 + sg.clamp(-0.9, 2.0);
            beta[r] = sb;
        }

        let sw_off = cid * 4 * 32;
        let sb_off = cid * 4;
        let mut seq_all = vec![[0.0f32; 4]; n];
        let mut z_nn = vec![0.0f32; n];
        for t in 0..n {
            let mut y = [0.0f32; 32];
            for k in 0..32 {
                let s = u_all[t][k] + c2[t][k] + s_out[t][k];
                y[k] = gamma[k].mul_add(s, beta[k]).max(0.0);
            }
            for o in 0..4 {
                let mut acc = read_le_f32(v5.seq_head_b, sb_off + o);
                let ro = sw_off + o * 32;
                for k in 0..32 {
                    acc = y[k].mul_add(read_le_f32(v5.seq_head_w, ro + k), acc);
                }
                seq_all[t][o] = acc;
            }
            z_nn[t] = z_fast[t] + seq_all[t][0];
        }

        self.apply_obliv6_v5_scalar(v5, &doc.dense, &catlex_all, &z_fast, &z_nn, &seq_all, cid)
    }

    fn apply_obliv6_v5_scalar(
        &self,
        v5: &ParmV5Slices,
        dense: &[[f32; DENSE_DIM_V5]],
        catlex: &[[f32; CATLEX_DIM_V5]],
        z_fast: &[f32],
        z_nn: &[f32],
        seq_all: &[[f32; 4]],
        cid: usize,
    ) -> Vec<f32> {
        let n = dense.len();
        let mut out = z_nn.to_vec();
        let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
        let var = z_nn.iter().map(|&v| { let d = v - doc_mean; d * d }).sum::<f32>() / (n as f32);
        let doc_std = (var + 1e-4).sqrt();
        let top4_mean = compute_top4_mean(z_nn);

        let hdr_base = cid * N_OBLIV_CAT_V5 * 32;
        let leaf_base = cid * N_OBLIV_CAT_V5 * 128;
        let scale = v5.tree_cat_leaf_scale[cid];

        let mut f128 = [0.0f32; N_TREE_FEATS_V5];
        for t in 0..n {
            fill_tree_feat128_line(&mut f128, dense, catlex, z_fast, z_nn, seq_all, t, doc_mean, doc_std, top4_mean);
            let mut acc_i32 = 0i32;
            for tree in 0..N_OBLIV_CAT_V5 {
                let hp = &v5.tree_headers[hdr_base + tree * 32..hdr_base + (tree + 1) * 32];
                let mut idx = 0usize;
                for d in 0..6 {
                    let fi = hp[d] as usize;
                    let thr = read_le_f32(&hp[8..32], d);
                    if f128[fi] > thr {
                        idx |= 1 << d;
                    }
                }
                let lp = &v5.tree_leaves[leaf_base + tree * 128..leaf_base + (tree + 1) * 128];
                let val_i16 = i16::from_le_bytes([lp[idx], lp[64 + idx]]);
                acc_i32 += val_i16 as i32;
            }
            out[t] += (acc_i32 as f32) * scale;
        }
        out
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_doc_v5_logits_avx2_fma(&self, doc: &DocFeaturesV5, category_id: u8) -> Vec<f32> {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let v5 = match self.v5.as_deref() {
            Some(v) => v,
            None => return vec![0.0; doc.dense.len()],
        };
        let n = doc.dense.len();
        if n == 0 {
            return Vec::new();
        }
        let cid = (category_id as usize).min(5);
        let use_relu2 = v5.use_relu2;

        let mut path_embs = vec![[0.0f32; EP_DIM_V5]; doc.path_spans.len().max(1)];
        let ep_ptr = v5.ep_q.as_ptr();
        for (pi, &(st, raw_cnt)) in doc.path_spans.iter().enumerate() {
            if raw_cnt > 0 {
                let mut acc = _mm256_setzero_si256();
                let s = st as usize;
                let e = (s + raw_cnt as usize).min(doc.path_buckets.len());
                for &idx in &doc.path_buckets[s..e] {
                    let v = _mm256_cvtepi8_epi16(_mm_loadu_si128(ep_ptr.add((idx as usize) << 4) as *const __m128i));
                    acc = _mm256_add_epi16(acc, v);
                }
                let sc = _mm256_set1_ps(v5.ep_scale * INV_SQRT_LUT[(raw_cnt as usize).min(64)]);
                let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc)));
                let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc, 1)));
                _mm256_storeu_ps(path_embs[pi].as_mut_ptr(), _mm256_mul_ps(lo, sc));
                _mm256_storeu_ps(path_embs[pi].as_mut_ptr().add(8), _mm256_mul_ps(hi, sc));
            }
        }

        let mut x_u8_all: Vec<[u8; IN_DIM_V5]> = Vec::with_capacity(n);
        #[allow(clippy::uninit_vec)]
        x_u8_all.set_len(n);
        let mut catlex_all = vec![[0.0f32; CATLEX_DIM_V5]; n];
        let mut z_wide: Vec<f32> = Vec::with_capacity(n);
        #[allow(clippy::uninit_vec)]
        z_wide.set_len(n);

        let ea_ptr = v5.ea_q.as_ptr();
        let eb_ptr = v5.eb_q.as_ptr();
        let eca_ptr = v5.ecat_a_q.as_ptr();
        let ecb_ptr = v5.ecat_b_q.as_ptr();
        let eca_sc_v = _mm256_loadu_ps(v5.ecat_a_scale.as_ptr());
        let ecb_sc_v = _mm256_loadu_ps(v5.ecat_b_scale.as_ptr());
        let w_wide_p = (v5.w_wide_cat.as_ptr() as *const f32).add(cid * WIDE_DIM_V5);
        let w_eskip_p = (v5.w_emb_skip.as_ptr() as *const f32).add(cid * EMB_SKIP_DIM_V5);
        let b_fast = read_le_f32(v5.b_fast_cat, cid);

        for i in 0..n {
            let mut x = [0.0f32; IN_DIM_V5];
            x[..DENSE_DIM_V5].copy_from_slice(doc.dense.get_unchecked(i));

            let (sa_st, ca_cnt) = *doc.ha_spans.get_unchecked(i);
            if ca_cnt > 0 {
                let mut acc_a = _mm256_setzero_si256();
                let mut acc_c = _mm_setzero_si128();
                let s = sa_st as usize;
                let e = (s + ca_cnt as usize).min(doc.ha_buckets.len());
                for &idx in doc.ha_buckets.get_unchecked(s..e) {
                    let iu = idx as usize;
                    let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(ea_ptr.add(iu << 4) as *const __m128i));
                    acc_a = _mm256_add_epi16(acc_a, va);
                    let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(eca_ptr.add(iu << 3) as *const __m128i));
                    acc_c = _mm_add_epi16(acc_c, vc);
                }
                let inv = INV_SQRT_LUT[(ca_cnt as usize).min(64)];
                let sa = _mm256_set1_ps(self.ea_scale * inv);
                let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_a)));
                let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_a, 1)));
                _mm256_storeu_ps(x.as_mut_ptr().add(112), _mm256_mul_ps(lo, sa));
                _mm256_storeu_ps(x.as_mut_ptr().add(120), _mm256_mul_ps(hi, sa));
                let cv = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                    _mm256_mul_ps(eca_sc_v, _mm256_set1_ps(inv)),
                );
                _mm256_storeu_ps(x.as_mut_ptr().add(96), cv);
                _mm256_storeu_ps(catlex_all.get_unchecked_mut(i).as_mut_ptr(), cv);
            }

            let (sb_st, cb_cnt) = *doc.hb_spans.get_unchecked(i);
            if cb_cnt > 0 {
                let mut acc_b = _mm256_setzero_si256();
                let mut acc_c = _mm_setzero_si128();
                let s = sb_st as usize;
                let e = (s + cb_cnt as usize).min(doc.hb_buckets.len());
                for &idx in doc.hb_buckets.get_unchecked(s..e) {
                    let iu = idx as usize;
                    let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(eb_ptr.add(iu << 4) as *const __m128i));
                    acc_b = _mm256_add_epi16(acc_b, vb);
                    let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(ecb_ptr.add(iu << 3) as *const __m128i));
                    acc_c = _mm_add_epi16(acc_c, vc);
                }
                let inv = INV_SQRT_LUT[(cb_cnt as usize).min(64)];
                let sb = _mm256_set1_ps(self.eb_scale * inv);
                let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_b)));
                let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_b, 1)));
                _mm256_storeu_ps(x.as_mut_ptr().add(128), _mm256_mul_ps(lo, sb));
                _mm256_storeu_ps(x.as_mut_ptr().add(136), _mm256_mul_ps(hi, sb));
                let cv = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                    _mm256_mul_ps(ecb_sc_v, _mm256_set1_ps(inv)),
                );
                _mm256_storeu_ps(x.as_mut_ptr().add(104), cv);
                _mm256_storeu_ps(catlex_all.get_unchecked_mut(i).as_mut_ptr().add(8), cv);
            }

            let pi = (*doc.line_path_idx.get_unchecked(i) as usize).min(path_embs.len() - 1);
            x[144..160].copy_from_slice(path_embs.get_unchecked(pi));

            let xp = x.as_ptr();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < WIDE_DIM_V5 {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(k)), _mm256_loadu_ps(w_wide_p.add(k)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(k + 8)), _mm256_loadu_ps(w_wide_p.add(k + 8)), acc1);
                k += 16;
            }
            let mut m = 0usize;
            while m < EMB_SKIP_DIM_V5 {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(112 + m)), _mm256_loadu_ps(w_eskip_p.add(m)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(120 + m)), _mm256_loadu_ps(w_eskip_p.add(m + 8)), acc1);
                m += 16;
            }
            *z_wide.get_unchecked_mut(i) = b_fast + hsum256_ps(_mm256_add_ps(acc0, acc1));
            *x_u8_all.get_unchecked_mut(i) = quantize_x_u8_160_avx2(&x);
        }

        let mut u_all: Vec<[f32; SEQ_DIM_V5]> = Vec::with_capacity(n);
        #[allow(clippy::uninit_vec)]
        u_all.set_len(n);
        let mut z_fast: Vec<f32> = Vec::with_capacity(n);
        #[allow(clippy::uninit_vec)]
        z_fast.set_len(n);
        let w_fout_p = (v5.w_fast_out.as_ptr() as *const f32).add(cid * SEQ_DIM_V5);
        let fo0 = _mm256_loadu_ps(w_fout_p);
        let fo1 = _mm256_loadu_ps(w_fout_p.add(8));
        let fo2 = _mm256_loadu_ps(w_fout_p.add(16));
        let fo3 = _mm256_loadu_ps(w_fout_p.add(24));

        let mut i = 0usize;
        let mut hf4 = [[0u8; 32]; 4];
        while i + 4 <= n {
            let x4 = [
                &*x_u8_all.get_unchecked(i),
                &*x_u8_all.get_unchecked(i + 1),
                &*x_u8_all.get_unchecked(i + 2),
                &*x_u8_all.get_unchecked(i + 3),
            ];
            dense_u8_i8_160_4lines_avx2(
                v5.w1_fast_q.as_ptr(),
                v5.alpha1_fast.as_ptr() as *const f32,
                v5.b1_fast_sc.as_ptr() as *const f32,
                &x4,
                &mut hf4,
                H_FAST_V5,
                use_relu2,
            );
            proj_u8_i8_32x32_4lines_avx2(
                v5.wp_fast_q.as_ptr(),
                v5.sp_fast.as_ptr() as *const f32,
                v5.bp_fast.as_ptr() as *const f32,
                &hf4,
                &mut u_all[i..i + 4],
            );
            for b in 0..4 {
                let up = u_all.get_unchecked(i + b).as_ptr();
                let mut acc = _mm256_mul_ps(_mm256_loadu_ps(up), fo0);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(8)), fo1, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(16)), fo2, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(24)), fo3, acc);
                *z_fast.get_unchecked_mut(i + b) = *z_wide.get_unchecked(i + b) + hsum256_ps(acc);
            }
            i += 4;
        }
        while i < n {
            let x4 = [
                &*x_u8_all.get_unchecked(i),
                &*x_u8_all.get_unchecked(i),
                &*x_u8_all.get_unchecked(i),
                &*x_u8_all.get_unchecked(i),
            ];
            dense_u8_i8_160_4lines_avx2(
                v5.w1_fast_q.as_ptr(),
                v5.alpha1_fast.as_ptr() as *const f32,
                v5.b1_fast_sc.as_ptr() as *const f32,
                &x4,
                &mut hf4,
                H_FAST_V5,
                use_relu2,
            );
            let mut u_tmp = [[0.0f32; 32]; 4];
            proj_u8_i8_32x32_4lines_avx2(
                v5.wp_fast_q.as_ptr(),
                v5.sp_fast.as_ptr() as *const f32,
                v5.bp_fast.as_ptr() as *const f32,
                &hf4,
                &mut u_tmp,
            );
            *u_all.get_unchecked_mut(i) = u_tmp[0];
            let up = u_tmp[0].as_ptr();
            let mut acc = _mm256_mul_ps(_mm256_loadu_ps(up), fo0);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(8)), fo1, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(16)), fo2, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(24)), fo3, acc);
            *z_fast.get_unchecked_mut(i) = *z_wide.get_unchecked(i) + hsum256_ps(acc);
            i += 1;
        }

        let lo = v5.tau_lo[cid];
        let hi = v5.tau_hi[cid];
        let mut active_idx: Vec<usize> = Vec::with_capacity(n / 2 + 4);
        for t in 0..n {
            let zf = *z_fast.get_unchecked(t);
            let is_ew = doc.dense.get_unchecked(t)[26] > 0.5 || doc.dense.get_unchecked(t)[27] > 0.5;
            if (zf >= lo && zf <= hi) || (is_ew && zf <= hi) {
                active_idx.push(t);
            }
        }
        if !active_idx.is_empty() {
            let w1_hc_p = v5.w1_hc_q.as_ptr().add(cid * H_HEAVY_CAT_V5 * IN_DIM_V5);
            let a1_hc_p = (v5.alpha1_hc.as_ptr() as *const f32).add(cid * H_HEAVY_CAT_V5);
            let b1_hc_p = (v5.b1_hc_sc.as_ptr() as *const f32).add(cid * H_HEAVY_CAT_V5);
            let wp_hc_p = v5.wp_hc_q.as_ptr().add(cid * SEQ_DIM_V5 * H_HEAVY_TOTAL_V5);
            let sp_hc_p = (v5.sp_hc.as_ptr() as *const f32).add(cid * SEQ_DIM_V5);
            let bp_hc_p = (v5.bp_hc.as_ptr() as *const f32).add(cid * SEQ_DIM_V5);

            let mut hb4 = [[0u8; H_HEAVY_TOTAL_V5]; 4];
            let mut du4 = [[0.0f32; SEQ_DIM_V5]; 4];
            let m_act = active_idx.len();
            let mut a = 0usize;
            while a < m_act {
                let rem = (m_act - a).min(4);
                let idx0 = *active_idx.get_unchecked(a);
                let idx1 = *active_idx.get_unchecked(a + (1.min(rem - 1)));
                let idx2 = *active_idx.get_unchecked(a + (2.min(rem - 1)));
                let idx3 = *active_idx.get_unchecked(a + (3.min(rem - 1)));
                let x4 = [
                    &*x_u8_all.get_unchecked(idx0),
                    &*x_u8_all.get_unchecked(idx1),
                    &*x_u8_all.get_unchecked(idx2),
                    &*x_u8_all.get_unchecked(idx3),
                ];
                dense_u8_i8_160_heavy_4lines_avx2(
                    v5.w1_hs_q.as_ptr(),
                    v5.alpha1_hs.as_ptr() as *const f32,
                    v5.b1_hs_sc.as_ptr() as *const f32,
                    &x4,
                    &mut hb4,
                    0,
                    H_HEAVY_SHARED_V5,
                    use_relu2,
                );
                dense_u8_i8_160_heavy_4lines_avx2(
                    w1_hc_p,
                    a1_hc_p,
                    b1_hc_p,
                    &x4,
                    &mut hb4,
                    H_HEAVY_SHARED_V5,
                    H_HEAVY_CAT_V5,
                    use_relu2,
                );
                proj_u8_i8_32x256_4lines_avx2(wp_hc_p, sp_hc_p, bp_hc_p, &hb4, &mut du4);
                for b in 0..rem {
                    let ti = *active_idx.get_unchecked(a + b);
                    let up = u_all.get_unchecked_mut(ti).as_mut_ptr();
                    let dp = du4[b].as_ptr();
                    _mm256_storeu_ps(up, _mm256_add_ps(_mm256_loadu_ps(up), _mm256_loadu_ps(dp)));
                    _mm256_storeu_ps(up.add(8), _mm256_add_ps(_mm256_loadu_ps(up.add(8)), _mm256_loadu_ps(dp.add(8))));
                    _mm256_storeu_ps(up.add(16), _mm256_add_ps(_mm256_loadu_ps(up.add(16)), _mm256_loadu_ps(dp.add(16))));
                    _mm256_storeu_ps(up.add(24), _mm256_add_ps(_mm256_loadu_ps(up.add(24)), _mm256_loadu_ps(dp.add(24))));
                }
                a += 4;
            }
        }

        let (z_nn, seq_all) = run_seq_vision_avx2(v5, &u_all, &z_fast, cid);

        self.apply_obliv6_v5_avx2(v5, &doc.dense, &catlex_all, &z_fast, &z_nn, &seq_all, cid)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_obliv6_v5_avx2(
        &self,
        v5: &ParmV5Slices,
        dense: &[[f32; DENSE_DIM_V5]],
        catlex: &[[f32; CATLEX_DIM_V5]],
        z_fast: &[f32],
        z_nn: &[f32],
        seq_all: &[[f32; 4]],
        cid: usize,
    ) -> Vec<f32> {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let n = dense.len();
        let mut out = z_nn.to_vec();
        let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
        let var = z_nn.iter().map(|&v| { let d = v - doc_mean; d * d }).sum::<f32>() / (n as f32);
        let doc_std = (var + 1e-4).sqrt();
        let top4_mean = compute_top4_mean(z_nn);

        let hdr_p_base = v5.tree_headers.as_ptr().add(cid * N_OBLIV_CAT_V5 * 32);
        let leaf_p_base = v5.tree_leaves.as_ptr().add(cid * N_OBLIV_CAT_V5 * 128);
        let leaf_scale = v5.tree_cat_leaf_scale[cid];

        #[repr(align(32))]
        struct AlignedSoA([[f32; 32]; N_TREE_FEATS_V5]);
        let mut f_soa = AlignedSoA([[0.0f32; 32]; N_TREE_FEATS_V5]);
        let mut f_tmp = [0.0f32; N_TREE_FEATS_V5];
        let mut z_tree32 = [0.0f32; 32];

        #[inline(always)]
        unsafe fn lookup64_bytes(tbl64: *const u8, idx: __m256i, m_b4: __m256i, m_b5: __m256i) -> __m256i {
            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64 as *const __m128i));
            let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(16) as *const __m128i));
            let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(32) as *const __m128i));
            let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(48) as *const __m128i));
            let r01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, idx), _mm256_shuffle_epi8(t1, idx), m_b4);
            let r23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t2, idx), _mm256_shuffle_epi8(t3, idx), m_b4);
            _mm256_blendv_epi8(r01, r23, m_b5)
        }

        let mut base = 0usize;
        while base < n {
            let cur = (n - base).min(32);
            for lane in 0..cur {
                fill_tree_feat128_line(
                    &mut f_tmp, dense, catlex, z_fast, z_nn, seq_all, base + lane, doc_mean, doc_std, top4_mean,
                );
                for f in 0..N_TREE_FEATS_V5 {
                    *f_soa.0.get_unchecked_mut(f).get_unchecked_mut(lane) = f_tmp[f];
                }
            }

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            let mut hdr_p = hdr_p_base;
            let mut leaf_p = leaf_p_base;
            for _ in 0..N_OBLIV_CAT_V5 {
                let mut idx32 = _mm256_setzero_si256();
                let thr_p = hdr_p.add(8) as *const f32;
                for d in 0..6usize {
                    let fi = *hdr_p.add(d) as usize;
                    let fp = f_soa.0.get_unchecked(fi).as_ptr();
                    let tv = _mm256_broadcast_ss(&*thr_p.add(d));
                    let c0 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp), tv, _CMP_GT_OQ));
                    let c1 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(8)), tv, _CMP_GT_OQ));
                    let c2 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(16)), tv, _CMP_GT_OQ));
                    let c3 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(24)), tv, _CMP_GT_OQ));
                    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c0, c1), 0xD8);
                    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c2, c3), 0xD8);
                    let mask_u8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                    let bit = _mm256_set1_epi8((1u8 << d) as i8);
                    idx32 = _mm256_or_si256(idx32, _mm256_and_si256(mask_u8, bit));
                }
                let m_b4 = _mm256_slli_epi16(idx32, 3);
                let m_b5 = _mm256_slli_epi16(idx32, 2);
                let lo32 = lookup64_bytes(leaf_p, idx32, m_b4, m_b5);
                let hi32 = lookup64_bytes(leaf_p.add(64), idx32, m_b4, m_b5);

                let lo_l = _mm256_castsi256_si128(lo32);
                let hi_l = _mm256_castsi256_si128(hi32);
                let lo_h = _mm256_extracti128_si256(lo32, 1);
                let hi_h = _mm256_extracti128_si256(hi32, 1);
                acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm_unpacklo_epi8(lo_l, hi_l)));
                acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm_unpackhi_epi8(lo_l, hi_l)));
                acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm_unpacklo_epi8(lo_h, hi_h)));
                acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm_unpackhi_epi8(lo_h, hi_h)));

                hdr_p = hdr_p.add(32);
                leaf_p = leaf_p.add(128);
            }

            let sv = _mm256_set1_ps(leaf_scale);
            _mm256_storeu_ps(z_tree32.as_mut_ptr(), _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), sv));
            _mm256_storeu_ps(z_tree32.as_mut_ptr().add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), sv));
            _mm256_storeu_ps(z_tree32.as_mut_ptr().add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(acc2), sv));
            _mm256_storeu_ps(z_tree32.as_mut_ptr().add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(acc3), sv));
            for lane in 0..cur {
                *out.get_unchecked_mut(base + lane) += z_tree32[lane];
            }
            base += 32;
        }
        out
    }

    #[allow(dead_code)]
    pub fn score_doc_v6_dual_logits_scalar(
        &self,
        doc: &DocFeaturesV6,
    ) -> (Vec<f32>, Vec<f32>, usize, usize) {
        let diag = self.score_doc_v6_diag_scalar(doc);
        (diag.z_final, diag.z_mk, diag.route, diag.expert)
    }

    fn score_doc_v6_diag_scalar(&self, doc: &DocFeaturesV6) -> Parm6Diag {
        let v6 = match self.v6.as_deref() {
            Some(v) => v,
            None => return Parm6Diag::empty(doc.dense.len(), doc.route_id.min(NUM_ROUTES_V6 - 1)),
        };
        let n = doc.dense.len();
        let route = doc.route_id.min(NUM_ROUTES_V6 - 1);
        if n == 0 {
            return Parm6Diag::empty(0, route);
        }
        let use_relu2 = v6.use_relu2;
        let max_pre = if use_relu2 { RELU2_MAX_PRE } else { 128.0f32 };

        let n_paths = doc.path_spans.len().max(1);
        let mut path_embs = vec![[0.0f32; EP_DIM_V6]; n_paths];
        let mut path_cats = vec![[0.0f32; NUM_ROUTES_V6]; n_paths];
        for (pi, &(st, raw_cnt)) in doc.path_spans.iter().enumerate() {
            if raw_cnt > 0 {
                let mut sp = [0i32; EP_DIM_V6];
                let mut sc = [0i32; NUM_ROUTES_V6];
                let s = st as usize;
                let e = (s + raw_cnt as usize).min(doc.path_buckets.len());
                for &idx in &doc.path_buckets[s..e] {
                    let iu = idx as usize;
                    let bp = iu * EP_DIM_V6;
                    for d in 0..EP_DIM_V6 {
                        sp[d] += (v6.ep_q[bp + d] as i8) as i32;
                    }
                    let bc = iu * NUM_ROUTES_V6;
                    for c in 0..NUM_ROUTES_V6 {
                        sc[c] += (v6.ecat_p_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(raw_cnt as usize).min(64)];
                let ep_s = v6.ep_scale * inv;
                for d in 0..EP_DIM_V6 {
                    path_embs[pi][d] = (sp[d] as f32) * ep_s;
                }
                for c in 0..NUM_ROUTES_V6 {
                    path_cats[pi][c] = (sc[c] as f32) * (v6.ecat_p_scale[c] * inv);
                }
            }
        }

        let mut x_u8_all = vec![[0u8; IN_DIM_V6]; n];
        let mut catlex_all = vec![[0.0f32; CATLEX_DIM_V6]; n];
        let mut u_all = vec![[0.0f32; SEQ_DIM_V6]; n];
        let mut z_fast = vec![0.0f32; n];

        let b_fast = read_le_f32(v6.b_fast_cat, route);
        let wide_off = route * WIDE_DIM_V6;
        let eskip_off = route * EMB_TOTAL_DIM_V6;
        let fout_off = route * SEQ_DIM_V6;

        for i in 0..n {
            let mut x = [0.0f32; IN_DIM_V6];
            x[..DENSE_DIM_V6].copy_from_slice(&doc.dense[i]);

            let (sa_st, ca_cnt) = doc.ha_spans[i];
            if ca_cnt > 0 {
                let mut sum_a = [0i32; EA_DIM_V6];
                let mut sum_c = [0i32; NUM_ROUTES_V6];
                let s = sa_st as usize;
                let e = (s + ca_cnt as usize).min(doc.ha_buckets.len());
                for &idx in &doc.ha_buckets[s..e] {
                    let iu = (idx & MASK_A_V6) as usize;
                    let ba = iu * EA_DIM_V6;
                    for d in 0..EA_DIM_V6 {
                        sum_a[d] += (v6.ea_q[ba + d] as i8) as i32;
                    }
                    let bc = iu * NUM_ROUTES_V6;
                    for c in 0..NUM_ROUTES_V6 {
                        sum_c[c] += (v6.ecat_a_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(ca_cnt as usize).min(64)];
                let sa = v6.ea_scale * inv;
                for d in 0..EA_DIM_V6 {
                    x[160 + d] = (sum_a[d] as f32) * sa;
                }
                for c in 0..NUM_ROUTES_V6 {
                    let v = (sum_c[c] as f32) * (v6.ecat_a_scale[c] * inv);
                    x[128 + c] = v;
                    catlex_all[i][c] = v;
                }
            }

            let (ss_st, cs_cnt) = doc.hs_spans[i];
            if cs_cnt > 0 {
                let mut sum_s = [0i32; ES_DIM_V6];
                let mut sum_c = [0i32; NUM_ROUTES_V6];
                let s = ss_st as usize;
                let e = (s + cs_cnt as usize).min(doc.hs_buckets.len());
                for &idx in &doc.hs_buckets[s..e] {
                    let iu = (idx & MASK_S_V6) as usize;
                    let bs = iu * ES_DIM_V6;
                    for d in 0..ES_DIM_V6 {
                        sum_s[d] += (v6.es_q[bs + d] as i8) as i32;
                    }
                    let bc = iu * NUM_ROUTES_V6;
                    for c in 0..NUM_ROUTES_V6 {
                        sum_c[c] += (v6.ecat_s_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(cs_cnt as usize).min(64)];
                let ss = v6.es_scale * inv;
                for d in 0..ES_DIM_V6 {
                    x[176 + d] = (sum_s[d] as f32) * ss;
                }
                for c in 0..NUM_ROUTES_V6 {
                    let v = (sum_c[c] as f32) * (v6.ecat_s_scale[c] * inv);
                    x[136 + c] = v;
                    catlex_all[i][8 + c] = v;
                }
            }

            let (sb_st, cb_cnt) = doc.hb_spans[i];
            if cb_cnt > 0 {
                let mut sum_b = [0i32; EB_DIM_V6];
                let mut sum_c = [0i32; NUM_ROUTES_V6];
                let s = sb_st as usize;
                let e = (s + cb_cnt as usize).min(doc.hb_buckets.len());
                for &idx in &doc.hb_buckets[s..e] {
                    let iu = (idx & MASK_B_V6) as usize;
                    let bb = iu * EB_DIM_V6;
                    for d in 0..EB_DIM_V6 {
                        sum_b[d] += (v6.eb_q[bb + d] as i8) as i32;
                    }
                    let bc = iu * NUM_ROUTES_V6;
                    for c in 0..NUM_ROUTES_V6 {
                        sum_c[c] += (v6.ecat_b_q[bc + c] as i8) as i32;
                    }
                }
                let inv = INV_SQRT_LUT[(cb_cnt as usize).min(64)];
                let sb = v6.eb_scale * inv;
                for d in 0..EB_DIM_V6 {
                    x[192 + d] = (sum_b[d] as f32) * sb;
                }
                for c in 0..NUM_ROUTES_V6 {
                    let v = (sum_c[c] as f32) * (v6.ecat_b_scale[c] * inv);
                    x[144 + c] = v;
                    catlex_all[i][16 + c] = v;
                }
            }

            let pi = (doc.line_path_idx[i] as usize).min(path_embs.len() - 1);
            x[152..160].copy_from_slice(&path_cats[pi]);
            catlex_all[i][24..32].copy_from_slice(&path_cats[pi]);
            x[208..224].copy_from_slice(&path_embs[pi]);

            let x_u8 = quantize_x_u8_224_scalar(&x);
            x_u8_all[i] = x_u8;

            let mut hf_u8 = [0u8; H_FAST_V6];
            for j in 0..H_FAST_V6 {
                let row = &v6.w1_fast_q[j * IN_DIM_V6..(j + 1) * IN_DIM_V6];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V6 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(
                    read_le_f32(v6.alpha1_fast, j),
                    read_le_f32(v6.b1_fast_sc, j),
                );
                let c = pre.clamp(0.0, max_pre);
                hf_u8[j] = round_even_u8_pos(if use_relu2 { c * c } else { c });
            }
            let mut u = [0.0f32; SEQ_DIM_V6];
            for r in 0..SEQ_DIM_V6 {
                let row = &v6.wp_fast_q[r * H_FAST_V6..(r + 1) * H_FAST_V6];
                let mut dot = 0i32;
                for k in 0..H_FAST_V6 {
                    dot += (hf_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                u[r] = (dot as f32).mul_add(read_le_f32(v6.sp_fast, r), read_le_f32(v6.bp_fast, r));
            }
            u_all[i] = u;

            let mut z = b_fast;
            for k in 0..WIDE_DIM_V6 {
                z = x[k].mul_add(read_le_f32(v6.w_wide_cat, wide_off + k), z);
            }
            for k in 0..EMB_TOTAL_DIM_V6 {
                z = x[WIDE_DIM_V6 + k].mul_add(read_le_f32(v6.w_emb_skip, eskip_off + k), z);
            }
            for r in 0..SEQ_DIM_V6 {
                z = u[r].mul_add(read_le_f32(v6.w_fast_out, fout_off + r), z);
            }
            z_fast[i] = z;
        }

        let expert = route_doc_moe_v6(v6, &u_all, route);
        let slot = route * NUM_EXPERTS_V6 + expert;

        let lo = v6.tau_lo[route];
        let hi = v6.tau_hi[route];
        let exp = &v6.experts[slot * EXPERT_SLOT_BYTES_V6..(slot + 1) * EXPERT_SLOT_BYTES_V6];
        let w1_he_q = &exp[0..H_HEAVY_EXP_V6 * IN_DIM_V6];
        let alpha1_he = &exp[28_672..29_184];
        let b1_he_sc = &exp[29_184..29_696];
        let wp_he_q = &exp[29_696..41_984];
        let sp_he = &exp[41_984..42_176];
        let bp_he = &exp[42_176..42_368];

        for i in 0..n {
            let zf = z_fast[i];
            let is_ew = doc.dense[i][26] > 0.5 || doc.dense[i][27] > 0.5;
            if !((zf >= lo && zf <= hi) || (is_ew && zf <= hi)) {
                continue;
            }
            let x_u8 = &x_u8_all[i];
            let mut h_both = [0u8; H_HEAVY_TOTAL_V6];
            for j in 0..H_HEAVY_SHARED_V6 {
                let row = &v6.w1_hs_q[j * IN_DIM_V6..(j + 1) * IN_DIM_V6];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V6 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(
                    read_le_f32(v6.alpha1_hs, j),
                    read_le_f32(v6.b1_hs_sc, j),
                );
                let c = pre.clamp(0.0, max_pre);
                h_both[j] = round_even_u8_pos(if use_relu2 { c * c } else { c });
            }
            for j in 0..H_HEAVY_EXP_V6 {
                let row = &w1_he_q[j * IN_DIM_V6..(j + 1) * IN_DIM_V6];
                let mut dot = 0i32;
                for k in 0..IN_DIM_V6 {
                    dot += (x_u8[k] as i32) * ((row[k] as i8) as i32);
                }
                let pre = (dot as f32).mul_add(read_le_f32(alpha1_he, j), read_le_f32(b1_he_sc, j));
                let c = pre.clamp(0.0, max_pre);
                h_both[H_HEAVY_SHARED_V6 + j] = round_even_u8_pos(if use_relu2 { c * c } else { c });
            }
            for r in 0..SEQ_DIM_V6 {
                let row = &wp_he_q[r * H_HEAVY_TOTAL_V6..(r + 1) * H_HEAVY_TOTAL_V6];
                let mut dot = 0i32;
                for k in 0..H_HEAVY_TOTAL_V6 {
                    dot += (h_both[k] as i32) * ((row[k] as i8) as i32);
                }
                u_all[i][r] += (dot as f32).mul_add(read_le_f32(sp_he, r), read_le_f32(bp_he, r));
            }
        }

        let sr = &v6.seq_routes[route * SEQ_ROUTE_BYTES_V6..(route + 1) * SEQ_ROUTE_BYTES_V6];
        let conv1_k = &sr[0..960];
        let conv1_b = &sr[960..1_152];
        let conv2_k = &sr[1_152..2_112];
        let conv2_b = &sr[2_112..2_304];
        let conv3_k = &sr[2_304..3_264];
        let conv3_b = &sr[3_264..3_456];
        let ssm_params = &sr[3_456..4_608];
        let film_w1 = &sr[4_608..23_040];
        let film_b1 = &sr[23_040..23_168];
        let film_w2 = &sr[23_168..35_456];
        let film_b2 = &sr[35_456..35_840];
        let seq_head_w = &sr[35_840..36_992];
        let seq_head_b = &sr[36_992..37_016];

        let mut c1 = vec![[0.0f32; SEQ_DIM_V6]; n];
        let mut c2 = vec![[0.0f32; SEQ_DIM_V6]; n];
        conv1d_dw_48_scalar(&u_all, conv1_k, conv1_b, 1, &mut c1);
        conv1d_dw_48_scalar(&c1, conv2_k, conv2_b, 2, &mut c2);
        conv1d_dw_48_scalar(&c2, conv3_k, conv3_b, 4, &mut c1);

        let mut af = [0.0f32; SEQ_DIM_V6];
        let mut bf = [0.0f32; SEQ_DIM_V6];
        let mut ab = [0.0f32; SEQ_DIM_V6];
        let mut bb = [0.0f32; SEQ_DIM_V6];
        let mut mf = [0.0f32; SEQ_DIM_V6];
        let mut mb = [0.0f32; SEQ_DIM_V6];
        for k in 0..SEQ_DIM_V6 {
            af[k] = read_le_f32(ssm_params, k);
            bf[k] = read_le_f32(ssm_params, SEQ_DIM_V6 + k);
            ab[k] = read_le_f32(ssm_params, 2 * SEQ_DIM_V6 + k);
            bb[k] = read_le_f32(ssm_params, 3 * SEQ_DIM_V6 + k);
            mf[k] = read_le_f32(ssm_params, 4 * SEQ_DIM_V6 + k);
            mb[k] = read_le_f32(ssm_params, 5 * SEQ_DIM_V6 + k);
        }

        let mut s_out = vec![[0.0f32; SEQ_DIM_V6]; n];
        let mut hf = [0.0f32; SEQ_DIM_V6];
        let mut g_sum = [0.0f32; SEQ_DIM_V6];
        let mut g_sq = [0.0f32; SEQ_DIM_V6];
        let mut g_max = [f32::NEG_INFINITY; SEQ_DIM_V6];
        for t in 0..n {
            let ut = &u_all[t];
            for k in 0..SEQ_LIN_DIM_V6 {
                let v = ut[k];
                g_sum[k] += v;
                g_sq[k] = v.mul_add(v, g_sq[k]);
                if v > g_max[k] {
                    g_max[k] = v;
                }
                hf[k] = hf[k].mul_add(af[k], v * bf[k]);
                s_out[t][k] = hf[k] * mf[k];
            }
            for k in SEQ_LIN_DIM_V6..SEQ_DIM_V6 {
                let v = ut[k];
                g_sum[k] += v;
                g_sq[k] = v.mul_add(v, g_sq[k]);
                if v > g_max[k] {
                    g_max[k] = v;
                }
                hf[k] = (hf[k] * af[k]).max(v * bf[k]);
                s_out[t][k] = hf[k] * mf[k];
            }
        }
        let mut hb = [0.0f32; SEQ_DIM_V6];
        for t in (0..n).rev() {
            let ut = &u_all[t];
            for k in 0..SEQ_LIN_DIM_V6 {
                hb[k] = hb[k].mul_add(ab[k], ut[k] * bb[k]);
                s_out[t][k] = hb[k].mul_add(mb[k], s_out[t][k]);
            }
            for k in SEQ_LIN_DIM_V6..SEQ_DIM_V6 {
                hb[k] = (hb[k] * ab[k]).max(ut[k] * bb[k]);
                s_out[t][k] = hb[k].mul_add(mb[k], s_out[t][k]);
            }
        }

        let inv_n = 1.0f32 / (n as f32);
        let mut g_doc = [0.0f32; SEQ_DIM_V6 * 3];
        for k in 0..SEQ_DIM_V6 {
            g_doc[k] = g_sum[k] * inv_n;
            g_doc[SEQ_DIM_V6 + k] = g_max[k];
            g_doc[2 * SEQ_DIM_V6 + k] = (g_sq[k] * inv_n + 1e-6).sqrt();
        }
        let mut h_film = [0.0f32; FILM_BOT_V6];
        for r in 0..FILM_BOT_V6 {
            let mut acc = read_le_f32(film_b1, r);
            let row = r * (SEQ_DIM_V6 * 3);
            for k in 0..(SEQ_DIM_V6 * 3) {
                acc = g_doc[k].mul_add(read_le_f32(film_w1, row + k), acc);
            }
            h_film[r] = acc.max(0.0);
        }
        let mut gamma = [0.0f32; SEQ_DIM_V6];
        let mut beta = [0.0f32; SEQ_DIM_V6];
        for r in 0..SEQ_DIM_V6 {
            let mut sg = read_le_f32(film_b2, r);
            let mut sb = read_le_f32(film_b2, SEQ_DIM_V6 + r);
            let rg = r * FILM_BOT_V6;
            let rb = (SEQ_DIM_V6 + r) * FILM_BOT_V6;
            for k in 0..FILM_BOT_V6 {
                sg = h_film[k].mul_add(read_le_f32(film_w2, rg + k), sg);
                sb = h_film[k].mul_add(read_le_f32(film_w2, rb + k), sb);
            }
            gamma[r] = 1.0 + sg.clamp(-0.9, 2.0);
            beta[r] = sb;
        }

        let mut seq_all = vec![[0.0f32; SEQ_OUT_V6]; n];
        let mut z_nn = vec![0.0f32; n];
        let mut z_mk = vec![0.0f32; n];
        for t in 0..n {
            let mut y = [0.0f32; SEQ_DIM_V6];
            for k in 0..SEQ_DIM_V6 {
                let s = u_all[t][k] + c1[t][k] + s_out[t][k];
                y[k] = gamma[k].mul_add(s, beta[k]).max(0.0);
            }
            for o in 0..SEQ_OUT_V6 {
                let mut acc = read_le_f32(seq_head_b, o);
                let ro = o * SEQ_DIM_V6;
                for k in 0..SEQ_DIM_V6 {
                    acc = y[k].mul_add(read_le_f32(seq_head_w, ro + k), acc);
                }
                seq_all[t][o] = acc;
            }
            z_nn[t] = z_fast[t] + seq_all[t][0];
            z_mk[t] = seq_all[t][1];
        }

        let trees_valid = v6.ensure_slot_trees_validated(slot);
        let z1 = if trees_valid {
            apply_obliv6_v6_p1_scalar(v6, &doc.dense, &catlex_all, &z_fast, &z_nn, &seq_all, slot)
        } else {
            z_nn.clone()
        };

        let p2_cnt = (v6.tree_p2_active_cnt[slot] as usize).min(N_OBLIV_P2_CAP_V6);
        let p2_scale = v6.tree_p2_leaf_scale[slot];
        let s2_ctx = compute_stage2_ctx_24_doc_v6(&z1, doc);
        let z_final = if trees_valid && p2_cnt > 0 && p2_scale != 0.0 {
            apply_obliv6_v6_p2_scalar(
                v6,
                &doc.dense,
                &catlex_all,
                &z_fast,
                &z_nn,
                &seq_all,
                &z1,
                &s2_ctx,
                slot,
            )
        } else {
            z1.clone()
        };

        Parm6Diag {
            route,
            expert,
            z_fast,
            z_nn,
            z1,
            s2_ctx,
            z_final,
            z_mk,
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_doc_v6_dual_logits_avx2_fma(
        &self,
        doc: &DocFeaturesV6,
    ) -> (Vec<f32>, Vec<f32>, usize, usize) {
        let diag = self.score_doc_v6_diag_avx2_fma(doc, false);
        (diag.z_final, diag.z_mk, diag.route, diag.expert)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_doc_v6_diag_avx2_fma(&self, doc: &DocFeaturesV6, keep_diag: bool) -> Parm6Diag {
        let v6 = match self.v6.as_deref() {
            Some(v) => v,
            None => return Parm6Diag::empty(doc.dense.len(), doc.route_id.min(NUM_ROUTES_V6 - 1)),
        };
        if v6.use_relu2 {
            self.score_doc_v6_diag_avx2_fma_impl::<true>(v6, doc, keep_diag)
        } else {
            self.score_doc_v6_diag_avx2_fma_impl::<false>(v6, doc, keep_diag)
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_doc_v6_diag_avx2_fma_impl<const USE_RELU2: bool>(
        &self,
        v6: &ParmV6Slices,
        doc: &DocFeaturesV6,
        keep_diag: bool,
    ) -> Parm6Diag {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let n = doc.dense.len();
        let route = doc.route_id.min(NUM_ROUTES_V6 - 1);
        if n == 0 {
            return Parm6Diag::empty(0, route);
        }
        let n_paths = doc.path_spans.len().max(1);

        V6_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.prepare(n, n_paths);
            let Parm6Scratch {
                x_u8_all,
                catlex_all,
                z_wide,
                u_all,
                z_fast,
                active_idx,
                c1,
                c2,
                s_out,
                seq_all,
                z_nn,
                z1,
                path_embs,
                path_cats,
                x_tile,
                hf_tile,
                hb_tile,
                f_soa_tiles,
                s2_ctx,
                s2_sc,
            } = &mut *sc;

            let ep_ptr = v6.ep_q.as_ptr();
            let ecp_ptr = v6.ecat_p_q.as_ptr();
            let ecp_sc_v = _mm256_loadu_ps(v6.ecat_p_scale.as_ptr());
            for (pi, &(st, raw_cnt)) in doc.path_spans.iter().enumerate() {
                if raw_cnt > 0 {
                    let mut acc_p = _mm256_setzero_si256();
                    let mut acc_c = _mm_setzero_si128();
                    let s = st as usize;
                    let e = (s + raw_cnt as usize).min(doc.path_buckets.len());
                    for &idx in doc.path_buckets.get_unchecked(s..e) {
                        let iu = (idx as usize) & (MASK_PATH_V6 as usize);
                        let vp = _mm256_cvtepi8_epi16(_mm_loadu_si128(ep_ptr.add(iu << 4) as *const __m128i));
                        acc_p = _mm256_add_epi16(acc_p, vp);
                        let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(ecp_ptr.add(iu << 3) as *const __m128i));
                        acc_c = _mm_add_epi16(acc_c, vc);
                    }
                    let inv = INV_SQRT_LUT[(raw_cnt as usize).min(64)];
                    let sp = _mm256_set1_ps(v6.ep_scale * inv);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_p)));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_p, 1)));
                    _mm256_storeu_ps(path_embs.get_unchecked_mut(pi).as_mut_ptr(), _mm256_mul_ps(lo, sp));
                    _mm256_storeu_ps(path_embs.get_unchecked_mut(pi).as_mut_ptr().add(8), _mm256_mul_ps(hi, sp));
                    let cv = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                        _mm256_mul_ps(ecp_sc_v, _mm256_set1_ps(inv)),
                    );
                    _mm256_storeu_ps(path_cats.get_unchecked_mut(pi).as_mut_ptr(), cv);
                }
            }

            let ea_ptr = v6.ea_q.as_ptr();
            let es_ptr = v6.es_q.as_ptr();
            let eb_ptr = v6.eb_q.as_ptr();
            let eca_ptr = v6.ecat_a_q.as_ptr();
            let ecs_ptr = v6.ecat_s_q.as_ptr();
            let ecb_ptr = v6.ecat_b_q.as_ptr();
            let eca_sc_v = _mm256_loadu_ps(v6.ecat_a_scale.as_ptr());
            let ecs_sc_v = _mm256_loadu_ps(v6.ecat_s_scale.as_ptr());
            let ecb_sc_v = _mm256_loadu_ps(v6.ecat_b_scale.as_ptr());
            let w_wide_p = (v6.w_wide_cat.as_ptr() as *const f32).add(route * WIDE_DIM_V6);
            let w_eskip_p = (v6.w_emb_skip.as_ptr() as *const f32).add(route * EMB_TOTAL_DIM_V6);
            let b_fast = read_le_f32(v6.b_fast_cat, route);
            let z_ps = _mm256_setzero_ps();

            let mut tail = [0.0f32; CATLEX_DIM_V6 + EMB_TOTAL_DIM_V6];
            let tp = tail.as_mut_ptr();

            for i in 0..n {
                let dp = doc.dense.get_unchecked(i).as_ptr();
                let cl_p = catlex_all.get_unchecked_mut(i).as_mut_ptr();

                let (sa_st, ca_cnt) = *doc.ha_spans.get_unchecked(i);
                if ca_cnt > 0 {
                    let mut acc_a = _mm256_setzero_si256();
                    let mut acc_c = _mm_setzero_si128();
                    let s = sa_st as usize;
                    let e = (s + ca_cnt as usize).min(doc.ha_buckets.len());
                    for &idx in doc.ha_buckets.get_unchecked(s..e) {
                        let iu = (idx & MASK_A_V6) as usize;
                        let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(ea_ptr.add(iu << 4) as *const __m128i));
                        acc_a = _mm256_add_epi16(acc_a, va);
                        let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(eca_ptr.add(iu << 3) as *const __m128i));
                        acc_c = _mm_add_epi16(acc_c, vc);
                    }
                    let inv = INV_SQRT_LUT[(ca_cnt as usize).min(64)];
                    let sa = _mm256_set1_ps(v6.ea_scale * inv);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_a)));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_a, 1)));
                    _mm256_storeu_ps(tp.add(32), _mm256_mul_ps(lo, sa));
                    _mm256_storeu_ps(tp.add(40), _mm256_mul_ps(hi, sa));
                    let cv = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                        _mm256_mul_ps(eca_sc_v, _mm256_set1_ps(inv)),
                    );
                    _mm256_storeu_ps(tp, cv);
                    _mm256_storeu_ps(cl_p, cv);
                } else {
                    _mm256_storeu_ps(tp, z_ps);
                    _mm256_storeu_ps(tp.add(32), z_ps);
                    _mm256_storeu_ps(tp.add(40), z_ps);
                    _mm256_storeu_ps(cl_p, z_ps);
                }

                let (ss_st, cs_cnt) = *doc.hs_spans.get_unchecked(i);
                if cs_cnt > 0 {
                    let mut acc_s = _mm256_setzero_si256();
                    let mut acc_c = _mm_setzero_si128();
                    let s = ss_st as usize;
                    let e = (s + cs_cnt as usize).min(doc.hs_buckets.len());
                    for &idx in doc.hs_buckets.get_unchecked(s..e) {
                        let iu = (idx & MASK_S_V6) as usize;
                        let vs = _mm256_cvtepi8_epi16(_mm_loadu_si128(es_ptr.add(iu << 4) as *const __m128i));
                        acc_s = _mm256_add_epi16(acc_s, vs);
                        let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(ecs_ptr.add(iu << 3) as *const __m128i));
                        acc_c = _mm_add_epi16(acc_c, vc);
                    }
                    let inv = INV_SQRT_LUT[(cs_cnt as usize).min(64)];
                    let ss = _mm256_set1_ps(v6.es_scale * inv);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_s)));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_s, 1)));
                    _mm256_storeu_ps(tp.add(48), _mm256_mul_ps(lo, ss));
                    _mm256_storeu_ps(tp.add(56), _mm256_mul_ps(hi, ss));
                    let cv = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                        _mm256_mul_ps(ecs_sc_v, _mm256_set1_ps(inv)),
                    );
                    _mm256_storeu_ps(tp.add(8), cv);
                    _mm256_storeu_ps(cl_p.add(8), cv);
                } else {
                    _mm256_storeu_ps(tp.add(8), z_ps);
                    _mm256_storeu_ps(tp.add(48), z_ps);
                    _mm256_storeu_ps(tp.add(56), z_ps);
                    _mm256_storeu_ps(cl_p.add(8), z_ps);
                }

                let (sb_st, cb_cnt) = *doc.hb_spans.get_unchecked(i);
                if cb_cnt > 0 {
                    let mut acc_b = _mm256_setzero_si256();
                    let mut acc_c = _mm_setzero_si128();
                    let s = sb_st as usize;
                    let e = (s + cb_cnt as usize).min(doc.hb_buckets.len());
                    for &idx in doc.hb_buckets.get_unchecked(s..e) {
                        let iu = (idx & MASK_B_V6) as usize;
                        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(eb_ptr.add(iu << 4) as *const __m128i));
                        acc_b = _mm256_add_epi16(acc_b, vb);
                        let vc = _mm_cvtepi8_epi16(_mm_loadl_epi64(ecb_ptr.add(iu << 3) as *const __m128i));
                        acc_c = _mm_add_epi16(acc_c, vc);
                    }
                    let inv = INV_SQRT_LUT[(cb_cnt as usize).min(64)];
                    let sb = _mm256_set1_ps(v6.eb_scale * inv);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_b)));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_b, 1)));
                    _mm256_storeu_ps(tp.add(64), _mm256_mul_ps(lo, sb));
                    _mm256_storeu_ps(tp.add(72), _mm256_mul_ps(hi, sb));
                    let cv = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc_c)),
                        _mm256_mul_ps(ecb_sc_v, _mm256_set1_ps(inv)),
                    );
                    _mm256_storeu_ps(tp.add(16), cv);
                    _mm256_storeu_ps(cl_p.add(16), cv);
                } else {
                    _mm256_storeu_ps(tp.add(16), z_ps);
                    _mm256_storeu_ps(tp.add(64), z_ps);
                    _mm256_storeu_ps(tp.add(72), z_ps);
                    _mm256_storeu_ps(cl_p.add(16), z_ps);
                }

                let pi = (*doc.line_path_idx.get_unchecked(i) as usize).min(path_embs.len() - 1);
                let pc = path_cats.get_unchecked(pi);
                let pcv = _mm256_loadu_ps(pc.as_ptr());
                _mm256_storeu_ps(tp.add(24), pcv);
                _mm256_storeu_ps(cl_p.add(24), pcv);
                let pe = path_embs.get_unchecked(pi).as_ptr();
                _mm256_storeu_ps(tp.add(80), _mm256_loadu_ps(pe));
                _mm256_storeu_ps(tp.add(88), _mm256_loadu_ps(pe.add(8)));

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k < DENSE_DIM_V6 {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(k)), _mm256_loadu_ps(w_wide_p.add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(k + 8)), _mm256_loadu_ps(w_wide_p.add(k + 8)), acc1);
                    k += 16;
                }
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(tp), _mm256_loadu_ps(w_wide_p.add(128)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(8)), _mm256_loadu_ps(w_wide_p.add(136)), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(16)), _mm256_loadu_ps(w_wide_p.add(144)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(24)), _mm256_loadu_ps(w_wide_p.add(152)), acc1);
                let mut m = 0usize;
                while m < EMB_TOTAL_DIM_V6 {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(32 + m)), _mm256_loadu_ps(w_eskip_p.add(m)), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.add(32 + m + 8)), _mm256_loadu_ps(w_eskip_p.add(m + 8)), acc1);
                    m += 16;
                }
                *z_wide.get_unchecked_mut(i) = b_fast + hsum256_ps(_mm256_add_ps(acc0, acc1));
                quantize_x_u8_128_96_into_avx2_inline!(
                    doc.dense.get_unchecked(i),
                    &tail,
                    x_u8_all.get_unchecked_mut(i)
                );
            }

            let w_fout_p = (v6.w_fast_out.as_ptr() as *const f32).add(route * SEQ_DIM_V6);
            let fo0 = _mm256_loadu_ps(w_fout_p);
            let fo1 = _mm256_loadu_ps(w_fout_p.add(8));
            let fo2 = _mm256_loadu_ps(w_fout_p.add(16));
            let fo3 = _mm256_loadu_ps(w_fout_p.add(24));
            let fo4 = _mm256_loadu_ps(w_fout_p.add(32));
            let fo5 = _mm256_loadu_ps(w_fout_p.add(40));

            let mut i = 0usize;
            while i < n {
                let cur = (n - i).min(V6_GEMM_TILE);
                dense_u8_i8_224_tile_avx2::<USE_RELU2, H_FAST_V6>(
                    v6.w1_fast_q.as_ptr(),
                    v6.alpha1_fast.as_ptr() as *const f32,
                    v6.b1_fast_sc.as_ptr() as *const f32,
                    &x_u8_all[i..i + cur],
                    &mut hf_tile[..cur],
                    0,
                    H_FAST_V6,
                );
                proj_u8_i8_48x32_tile_avx2(
                    v6.wp_fast_q.as_ptr(),
                    v6.sp_fast.as_ptr() as *const f32,
                    v6.bp_fast.as_ptr() as *const f32,
                    &hf_tile[..cur],
                    &mut u_all[i..i + cur],
                );
                for b in 0..cur {
                    let up = u_all.get_unchecked(i + b).as_ptr();
                    let mut acc = _mm256_mul_ps(_mm256_loadu_ps(up), fo0);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(8)), fo1, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(16)), fo2, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(24)), fo3, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(32)), fo4, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(40)), fo5, acc);
                    *z_fast.get_unchecked_mut(i + b) = *z_wide.get_unchecked(i + b) + hsum256_ps(acc);
                }
                i += cur;
            }

            let expert = route_doc_moe_v6_avx2(v6, u_all, route);
            let slot = route * NUM_EXPERTS_V6 + expert;

            let lo = v6.tau_lo[route];
            let hi = v6.tau_hi[route];
            for t in 0..n {
                let zf = *z_fast.get_unchecked(t);
                let is_ew = doc.dense.get_unchecked(t)[26] > 0.5 || doc.dense.get_unchecked(t)[27] > 0.5;
                if (zf >= lo && zf <= hi) || (is_ew && zf <= hi) {
                    active_idx.push(t);
                }
            }
            if !active_idx.is_empty() {
                let exp_p = v6.experts.as_ptr().add(slot * EXPERT_SLOT_BYTES_V6);
                let w1_he_p = exp_p;
                let a1_he_p = exp_p.add(28_672) as *const f32;
                let b1_he_p = exp_p.add(29_184) as *const f32;
                let wp_he_p = exp_p.add(29_696);
                let sp_he_p = exp_p.add(41_984) as *const f32;
                let bp_he_p = exp_p.add(42_176) as *const f32;

                let m_act = active_idx.len();
                let mut a = 0usize;
                while a < m_act {
                    let cur = (m_act - a).min(V6_GEMM_TILE);
                    for t in 0..cur {
                        let ti = *active_idx.get_unchecked(a + t);
                        *x_tile.get_unchecked_mut(t) = *x_u8_all.get_unchecked(ti);
                    }
                    dense_u8_i8_224_tile_avx2::<USE_RELU2, H_HEAVY_TOTAL_V6>(
                        v6.w1_hs_q.as_ptr(),
                        v6.alpha1_hs.as_ptr() as *const f32,
                        v6.b1_hs_sc.as_ptr() as *const f32,
                        &x_tile[..cur],
                        &mut hb_tile[..cur],
                        0,
                        H_HEAVY_SHARED_V6,
                    );
                    dense_u8_i8_224_tile_avx2::<USE_RELU2, H_HEAVY_TOTAL_V6>(
                        w1_he_p,
                        a1_he_p,
                        b1_he_p,
                        &x_tile[..cur],
                        &mut hb_tile[..cur],
                        H_HEAVY_SHARED_V6,
                        H_HEAVY_EXP_V6,
                    );
                    proj_u8_i8_48x256_tile_add_avx2(
                        wp_he_p,
                        sp_he_p,
                        bp_he_p,
                        &hb_tile[..cur],
                        &active_idx[a..a + cur],
                        u_all,
                    );
                    a += cur;
                }
            }

            let mut z_mk: Vec<f32> = Vec::with_capacity(n);
            #[allow(clippy::uninit_vec)]
            z_mk.set_len(n);
            run_seq_vision_v6_avx2_into(v6, u_all, z_fast, route, c1, c2, s_out, seq_all, z_nn, &mut z_mk);

            let trees_valid = v6.ensure_slot_trees_validated(slot);
            let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
            let top4_mean = compute_top4_mean(z_nn);
            let p2_cnt = (v6.tree_p2_active_cnt[slot] as usize).min(N_OBLIV_P2_CAP_V6);
            let p2_scale = v6.tree_p2_leaf_scale[slot];
            let need_p2 = trees_valid && p2_cnt > 0 && p2_scale != 0.0;
            let cache_p1_tiles = need_p2 && n <= V6_SOA_CACHE_MAX_LINES;
            let p1_cached = if trees_valid {
                apply_obliv6_v6_p1_avx2_into(
                    v6,
                    &doc.dense,
                    catlex_all,
                    z_fast,
                    z_nn,
                    seq_all,
                    slot,
                    doc_mean,
                    top4_mean,
                    f_soa_tiles,
                    cache_p1_tiles,
                    z1,
                )
            } else {
                z1.copy_from_slice(z_nn);
                false
            };

            if need_p2 || keep_diag {
                compute_stage2_ctx_24_doc_v6_into(z1, doc, s2_sc, s2_ctx);
            }
            let mut z_final: Vec<f32> = Vec::with_capacity(n);
            #[allow(clippy::uninit_vec)]
            z_final.set_len(n);
            if need_p2 {
                apply_obliv6_v6_p2_avx2_into(
                    v6,
                    &doc.dense,
                    catlex_all,
                    z_fast,
                    z_nn,
                    seq_all,
                    z1,
                    s2_ctx,
                    slot,
                    doc_mean,
                    top4_mean,
                    f_soa_tiles,
                    p1_cached,
                    &mut z_final,
                );
            } else {
                z_final.copy_from_slice(z1);
            }

            let res = if keep_diag {
                Parm6Diag {
                    route,
                    expert,
                    z_fast: z_fast.clone(),
                    z_nn: z_nn.clone(),
                    z1: z1.clone(),
                    s2_ctx: s2_ctx.clone(),
                    z_final,
                    z_mk,
                }
            } else {
                Parm6Diag {
                    route,
                    expert,
                    z_fast: Vec::new(),
                    z_nn: Vec::new(),
                    z1: Vec::new(),
                    s2_ctx: Vec::new(),
                    z_final,
                    z_mk,
                }
            };
            sc.maybe_trim();
            res
        })
    }
}

struct Parm6Diag {
    route: usize,
    expert: usize,
    #[allow(dead_code)]
    z_fast: Vec<f32>,
    #[allow(dead_code)]
    z_nn: Vec<f32>,
    #[allow(dead_code)]
    z1: Vec<f32>,
    #[allow(dead_code)]
    s2_ctx: Vec<[f32; 24]>,
    z_final: Vec<f32>,
    z_mk: Vec<f32>,
}

impl Parm6Diag {
    fn empty(n: usize, route: usize) -> Self {
        Self {
            route,
            expert: 0,
            z_fast: vec![0.0; n],
            z_nn: vec![0.0; n],
            z1: vec![0.0; n],
            s2_ctx: vec![[0.0; 24]; n],
            z_final: vec![0.0; n],
            z_mk: vec![0.0; n],
        }
    }
}

#[inline(always)]
fn route_doc_moe_from_gfast(v6: &ParmV6Slices, g_fast: &[f32; SEQ_DIM_V6 * 3], route: usize) -> usize {
    let wr_base = route * NUM_EXPERTS_V6 * (SEQ_DIM_V6 * 3);
    let br_base = route * NUM_EXPERTS_V6;
    let mut best_e = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for e in 0..NUM_EXPERTS_V6 {
        let mut acc = read_le_f32(v6.b_router, br_base + e);
        let row = wr_base + e * (SEQ_DIM_V6 * 3);
        for k in 0..(SEQ_DIM_V6 * 3) {
            acc = g_fast[k].mul_add(read_le_f32(v6.w_router, row + k), acc);
        }
        if acc > best_v {
            best_v = acc;
            best_e = e;
        }
    }
    best_e
}

fn route_doc_moe_v6(v6: &ParmV6Slices, u_base: &[[f32; SEQ_DIM_V6]], route: usize) -> usize {
    let n = u_base.len();
    if n == 0 {
        return 0;
    }
    let mut sum = [0.0f32; SEQ_DIM_V6];
    let mut mx = [f32::NEG_INFINITY; SEQ_DIM_V6];
    let mut sq = [0.0f32; SEQ_DIM_V6];
    for u in u_base {
        for k in 0..SEQ_DIM_V6 {
            let v = u[k];
            sum[k] += v;
            if v > mx[k] {
                mx[k] = v;
            }
            sq[k] = v.mul_add(v, sq[k]);
        }
    }
    let inv_n = 1.0f32 / (n as f32);
    let mut g_fast = [0.0f32; SEQ_DIM_V6 * 3];
    for k in 0..SEQ_DIM_V6 {
        g_fast[k] = sum[k] * inv_n;
        g_fast[SEQ_DIM_V6 + k] = mx[k];
        g_fast[2 * SEQ_DIM_V6 + k] = (sq[k].mul_add(inv_n, 1e-6)).sqrt();
    }
    route_doc_moe_from_gfast(v6, &g_fast, route)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn route_doc_moe_v6_avx2(v6: &ParmV6Slices, u_base: &[[f32; SEQ_DIM_V6]], route: usize) -> usize {
    use std::arch::x86_64::*;
    let n = u_base.len();
    if n == 0 {
        return 0;
    }
    let zero = _mm256_setzero_ps();
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut sum = [zero; 6];
    let mut mx = [ninf; 6];
    let mut sq = [zero; 6];
    for u in u_base {
        let up = u.as_ptr();
        for c in 0..6usize {
            let v = _mm256_loadu_ps(up.add(c * 8));
            sum[c] = _mm256_add_ps(sum[c], v);
            mx[c] = _mm256_max_ps(mx[c], v);
            sq[c] = _mm256_fmadd_ps(v, v, sq[c]);
        }
    }
    let inv_nv = _mm256_set1_ps(1.0f32 / (n as f32));
    let eps = _mm256_set1_ps(1e-6f32);
    let mut g_fast = [0.0f32; SEQ_DIM_V6 * 3];
    let gp = g_fast.as_mut_ptr();
    for c in 0..6usize {
        _mm256_storeu_ps(gp.add(c * 8), _mm256_mul_ps(sum[c], inv_nv));
        _mm256_storeu_ps(gp.add(SEQ_DIM_V6 + c * 8), mx[c]);
        _mm256_storeu_ps(
            gp.add(2 * SEQ_DIM_V6 + c * 8),
            _mm256_sqrt_ps(_mm256_fmadd_ps(sq[c], inv_nv, eps)),
        );
    }
    route_doc_moe_from_gfast(v6, &g_fast, route)
}

fn conv1d_dw_48_scalar(
    inp: &[[f32; SEQ_DIM_V6]],
    kern: &[u8],
    bias: &[u8],
    dil: isize,
    out: &mut [[f32; SEQ_DIM_V6]],
) {
    let n = inp.len();
    let shifts = [-2 * dil, -dil, 0, dil, 2 * dil];
    let mut b_arr = [0.0f32; SEQ_DIM_V6];
    for k in 0..SEQ_DIM_V6 {
        b_arr[k] = read_le_f32(bias, k);
    }
    let mut k_arr = [[0.0f32; SEQ_DIM_V6]; 5];
    for m in 0..5 {
        for k in 0..SEQ_DIM_V6 {
            k_arr[m][k] = read_le_f32(kern, m * SEQ_DIM_V6 + k);
        }
    }
    for t in 0..n {
        let mut acc = b_arr;
        for (m, &sh) in shifts.iter().enumerate() {
            let si = t as isize + sh;
            if si >= 0 && (si as usize) < n {
                let src = &inp[si as usize];
                let km = &k_arr[m];
                for k in 0..SEQ_DIM_V6 {
                    acc[k] = src[k].mul_add(km[k], acc[k]);
                }
            }
        }
        for k in 0..SEQ_DIM_V6 {
            out[t][k] = acc[k].max(0.0);
        }
    }
}

#[inline(always)]
fn fill_tree_feat176_line(
    out: &mut [f32],
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    t: usize,
    doc_mean: f32,
    top4_mean: f32,
) {
    let n = z_nn.len();
    out[0..DENSE_DIM_V6].copy_from_slice(&dense[t]);
    out[128..160].copy_from_slice(&catlex[t]);
    out[160] = z_fast[t];
    let zt = z_nn[t];
    out[161] = zt;
    let zm2 = if t >= 2 { z_nn[t - 2] } else { doc_mean };
    let zm1 = if t >= 1 { z_nn[t - 1] } else { doc_mean };
    let zp1 = if t + 1 < n { z_nn[t + 1] } else { doc_mean };
    let zp2 = if t + 2 < n { z_nn[t + 2] } else { doc_mean };
    out[162] = zm2;
    out[163] = zm1;
    out[164] = zp1;
    out[165] = zp2;
    let wmax = zm2.max(zm1).max(zt).max(zp1).max(zp2);
    let wmean = 0.2f32 * (zm2 + zm1 + zt + zp1 + zp2);
    out[166] = wmax;
    out[167] = wmean;
    out[168] = zt - wmean;
    out[169] = zt - doc_mean;
    out[170] = zt - top4_mean;
    out[171] = seq_all[t][1];
    out[172] = seq_all[t][2];
    out[173] = seq_all[t][3];
    out[174] = seq_all[t][4];
    out[175] = seq_all[t][5];
}

fn apply_obliv6_v6_p1_scalar(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    slot: usize,
) -> Vec<f32> {
    let n = dense.len();
    let mut out = z_nn.to_vec();
    let cnt = (v6.tree_p1_active_cnt[slot] as usize).min(N_OBLIV_P1_CAP_V6);
    let scale = v6.tree_p1_leaf_scale[slot];
    if cnt == 0 || scale == 0.0 || n == 0 {
        return out;
    }
    let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
    let top4_mean = compute_top4_mean(z_nn);
    let slot_base = slot * TREE_SLOT_BYTES_V6;
    let hdrs = &v6.tree_slots[slot_base..slot_base + TREE_PASS_HDR_BYTES_V6];
    let leaves = &v6.tree_slots[slot_base + TREE_PASS_HDR_BYTES_V6..slot_base + TREE_PASS_BYTES_V6];

    let mut f176 = [0.0f32; N_TREE_FEATS_P1_V6];
    for t in 0..n {
        fill_tree_feat176_line(&mut f176, dense, catlex, z_fast, z_nn, seq_all, t, doc_mean, top4_mean);
        let mut acc_i32 = 0i32;
        for tree in 0..cnt {
            let hp = &hdrs[tree * 32..(tree + 1) * 32];
            let mut idx = 0usize;
            for d in 0..6 {
                let fi = hp[d] as usize;
                let thr = read_le_f32(&hp[8..32], d);
                if f176[fi] > thr {
                    idx |= 1 << d;
                }
            }
            let lp = &leaves[tree * 128..(tree + 1) * 128];
            let val_i16 = i16::from_le_bytes([lp[idx], lp[64 + idx]]);
            acc_i32 += val_i16 as i32;
        }
        out[t] += (acc_i32 as f32) * scale;
    }
    out
}

fn apply_obliv6_v6_p2_scalar(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    z1: &[f32],
    s2_ctx: &[[f32; 24]],
    slot: usize,
) -> Vec<f32> {
    let n = dense.len();
    let mut out = z1.to_vec();
    let cnt = (v6.tree_p2_active_cnt[slot] as usize).min(N_OBLIV_P2_CAP_V6);
    let scale = v6.tree_p2_leaf_scale[slot];
    if cnt == 0 || scale == 0.0 || n == 0 {
        return out;
    }
    let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
    let top4_mean = compute_top4_mean(z_nn);
    let p2_base = slot * TREE_SLOT_BYTES_V6 + TREE_PASS_BYTES_V6;
    let hdrs = &v6.tree_slots[p2_base..p2_base + TREE_PASS_HDR_BYTES_V6];
    let leaves = &v6.tree_slots[p2_base + TREE_PASS_HDR_BYTES_V6..p2_base + TREE_PASS_BYTES_V6];

    let mut f200 = [0.0f32; N_TREE_FEATS_P2_V6];
    for t in 0..n {
        fill_tree_feat176_line(
            &mut f200[..N_TREE_FEATS_P1_V6],
            dense,
            catlex,
            z_fast,
            z_nn,
            seq_all,
            t,
            doc_mean,
            top4_mean,
        );
        f200[N_TREE_FEATS_P1_V6..N_TREE_FEATS_P2_V6].copy_from_slice(&s2_ctx[t]);
        let mut acc_i32 = 0i32;
        for tree in 0..cnt {
            let hp = &hdrs[tree * 32..(tree + 1) * 32];
            let mut idx = 0usize;
            for d in 0..6 {
                let fi = hp[d] as usize;
                let thr = read_le_f32(&hp[8..32], d);
                if f200[fi] > thr {
                    idx |= 1 << d;
                }
            }
            let lp = &leaves[tree * 128..(tree + 1) * 128];
            let val_i16 = i16::from_le_bytes([lp[idx], lp[64 + idx]]);
            acc_i32 += val_i16 as i32;
        }
        out[t] += (acc_i32 as f32) * scale;
    }
    out
}

#[derive(Default)]
struct S2CtxScratch {
    p1: Vec<f32>,
    is_empty: Vec<bool>,
    line_bins: Vec<u8>,
    ps: Vec<f64>,
    hot_seeds: Vec<bool>,
    dist: Vec<i32>,
    prox_hot: Vec<f32>,
    blk_max: Vec<f32>,
    tpl_max: Vec<f32>,
    s2_hop2: Vec<f64>,
    anchor_w: Vec<f64>,
    s2_hop2_norm: Vec<f32>,
}

fn compute_stage2_ctx_24_doc_v6_into(
    z1: &[f32],
    doc: &DocFeaturesV6,
    sc: &mut S2CtxScratch,
    out: &mut Vec<[f32; 24]>,
) {
    let n = z1.len();
    out.resize(n, [0.0f32; 24]);
    if n == 0 {
        return;
    }

    sc.p1.resize(n, 0.0f32);
    sc.is_empty.resize(n, false);
    sc.line_bins.resize(n, 0u8);
    sc.ps.resize(n + 1, 0.0f64);
    sc.ps[0] = 0.0f64;

    let mut nb = 0usize;
    let mut max_p1 = 0.0f32;
    let mut sum_p1 = 0.0f64;
    let mut tot_nb_bytes = 0.0f64;
    let mut bin_cnt = [0i32; 64];
    let mut bin_mass = [0.0f64; 64];
    let mut bin_bytes = [0.0f64; 64];
    let mut peak_idx = 0usize;
    let mut best_p = -1.0f32;
    let mut max_blk = -1i32;
    let mut max_tpl = 0usize;

    for t in 0..n {
        let emp = doc.dense[t][60] > 0.5;
        sc.is_empty[t] = emp;
        let p = if !emp {
            let zc = (z1[t] as f64).clamp(-20.0, 20.0);
            let pv = (1.0f64 / (1.0f64 + (-zc).exp())) as f32;
            if pv > max_p1 {
                max_p1 = pv;
            }
            sum_p1 += pv as f64;
            let lb = doc.line_bytes[t] as f64;
            tot_nb_bytes += lb;
            nb += 1;
            let b = ((pv * 63.0f32) as usize).min(63);
            sc.line_bins[t] = b as u8;
            bin_cnt[b] += 1;
            bin_mass[b] += pv as f64;
            bin_bytes[b] += lb;
            pv
        } else {
            sc.line_bins[t] = 0u8;
            0.0f32
        };
        sc.p1[t] = p;
        sc.ps[t + 1] = sc.ps[t] + (p as f64);
        if p > best_p {
            best_p = p;
            peak_idx = t;
        }
        let bi = doc.blk_id[t];
        if bi > max_blk {
            max_blk = bi;
        }
        let ts = doc.tpl_slot[t] as usize;
        if ts > max_tpl {
            max_tpl = ts;
        }
    }

    let m = nb.max(1);
    let mut cnt_above = [0i32; 64];
    let mut mass_above = [0.0f64; 64];
    let mut bytes_above = [0.0f64; 64];
    let mut c_acc = 0i32;
    let mut m_acc = 0.0f64;
    let mut by_acc = 0.0f64;
    let p90_target = (0.10f64 * (m as f64)).ceil() as i32;
    let mut p90_bin_val = 0.0f64;
    let mut found_p90 = false;
    for b in (0..64).rev() {
        cnt_above[b] = c_acc;
        mass_above[b] = m_acc;
        bytes_above[b] = by_acc;
        c_acc += bin_cnt[b];
        m_acc += bin_mass[b];
        by_acc += bin_bytes[b];
        if !found_p90 && c_acc >= p90_target {
            p90_bin_val = (b as f64) / 63.0f64;
            found_p90 = true;
        }
    }

    let mean_p1 = if nb > 0 { sum_p1 / (nb as f64) } else { 0.0 };
    let inv_s = if sum_p1 > 1e-12 { 1.0f64 / sum_p1 } else { 0.0 };
    let hot_thr = 0.25f64.max(0.40 * (max_p1 as f64));

    sc.hot_seeds.resize(n, false);
    if max_blk >= 0 {
        let blen = (max_blk as usize) + 1;
        sc.blk_max.clear();
        sc.blk_max.resize(blen, 0.0f32);
    } else {
        sc.blk_max.clear();
    }
    sc.tpl_max.clear();
    sc.tpl_max.resize(max_tpl + 1, 0.0f32);

    let do_hop2 = max_p1 > 0.0 && !doc.p2_sub_df.is_empty() && doc.p2_sub_off.len() == n + 1;
    let anchor_k = (n / 25).clamp(3, 8);
    let mut top_idx = [0usize; 8];
    let mut top_len = 0usize;

    let mut var_sum = 0.0f64;
    let mut ent = 0.0f64;
    let has_blk = !sc.blk_max.is_empty();
    for t in 0..n {
        let pt_f32 = sc.p1[t];
        let pt_f64 = pt_f32 as f64;
        let emp = sc.is_empty[t];
        if !emp {
            let d = pt_f64 - mean_p1;
            var_sum += d * d;
            sc.hot_seeds[t] = pt_f64 >= hot_thr;
        } else {
            sc.hot_seeds[t] = false;
        }
        if inv_s > 0.0 && pt_f32 > 0.0 {
            let q = pt_f64 * inv_s;
            ent -= q * q.ln();
        }
        if has_blk {
            let bi = doc.blk_id[t];
            if bi >= 0 && pt_f32 > sc.blk_max[bi as usize] {
                sc.blk_max[bi as usize] = pt_f32;
            }
        }
        let ts = doc.tpl_slot[t] as usize;
        if pt_f32 > sc.tpl_max[ts] {
            sc.tpl_max[ts] = pt_f32;
        }
        if do_hop2 && (top_len < anchor_k || pt_f32 > sc.p1[top_idx[top_len - 1]]) {
            let mut pos = top_len.min(anchor_k - 1);
            if top_len < anchor_k {
                top_len += 1;
            }
            while pos > 0 && pt_f32 > sc.p1[top_idx[pos - 1]] {
                top_idx[pos] = top_idx[pos - 1];
                pos -= 1;
            }
            top_idx[pos] = t;
        }
    }

    let std_p1 = if nb > 0 { (var_sum / (nb as f64)).sqrt() } else { 0.0 };
    if inv_s > 0.0 {
        ent /= (nb.max(2) as f64).ln();
    }

    nearest_inv_dist_v6_into(&sc.hot_seeds, &mut sc.dist, &mut sc.prox_hot);

    sc.s2_hop2_norm.clear();
    sc.s2_hop2_norm.resize(n, 0.0f32);
    if do_hop2 {
        let max_hop_df = 3usize.max(n / 10);
        let nf = (n.max(1)) as f64;
        sc.anchor_w.clear();
        sc.anchor_w.resize(doc.p2_sub_df.len(), 0.0f64);
        let mut any_w = false;
        let thr_a = 0.15f64 * (max_p1 as f64);
        for &ai in &top_idx[..top_len] {
            let pa = sc.p1[ai] as f64;
            if pa < thr_a {
                break;
            }
            let st_s = doc.p2_sub_off[ai] as usize;
            let en_s = doc.p2_sub_off[ai + 1] as usize;
            for &sl_u32 in &doc.p2_sub_ids[st_s..en_s] {
                let sl = sl_u32 as usize;
                if doc.p2_sub_skip[sl] == 0 {
                    let df_u = doc.p2_sub_df[sl] as usize;
                    if df_u >= 2 && df_u <= max_hop_df {
                        let df_f = df_u as f64;
                        let idf_u = (1.0f64 + (nf - df_f + 0.5) / (df_f + 0.5)).ln();
                        let w_val = pa * idf_u;
                        if w_val > sc.anchor_w[sl] {
                            sc.anchor_w[sl] = w_val;
                            any_w = true;
                        }
                    }
                }
            }
        }
        if any_w {
            sc.s2_hop2.clear();
            sc.s2_hop2.resize(n, 0.0f64);
            let mut s2_hop2_max = 0.0f64;
            for t in 0..n {
                if sc.is_empty[t] {
                    continue;
                }
                let st_s = doc.p2_sub_off[t] as usize;
                let en_s = doc.p2_sub_off[t + 1] as usize;
                let mut acc_h = 0.0f64;
                for &sl_u32 in &doc.p2_sub_ids[st_s..en_s] {
                    acc_h += sc.anchor_w[sl_u32 as usize];
                }
                sc.s2_hop2[t] = acc_h;
                if acc_h > s2_hop2_max {
                    s2_hop2_max = acc_h;
                }
            }
            if s2_hop2_max > 0.0 {
                for t in 0..n {
                    sc.s2_hop2_norm[t] = (sc.s2_hop2[t] / s2_hop2_max) as f32;
                }
            }
        }
    }

    let inv_m = 1.0f64 / (m as f64);
    let inv_max_p1 = 1.0f64 / ((max_p1 as f64) + 1e-6);
    let inv_sum_p1 = 1.0f64 / (sum_p1 + 1e-6);
    let inv_bytes = 1.0f64 / (tot_nb_bytes + 1.0);
    let inv_p90 = 1.0f64 / (p90_bin_val + 1e-4);

    let p1 = &sc.p1;
    let is_empty = &sc.is_empty;
    let line_bins = &sc.line_bins;
    let ps = &sc.ps;
    let prox_hot = &sc.prox_hot;
    let blk_max = &sc.blk_max;
    let tpl_max = &sc.tpl_max;
    let s2_hop2_norm = &sc.s2_hop2_norm;

    for t in 0..n {
        let pt = p1[t] as f64;
        let b = line_bins[t] as usize;
        let prev1 = if t >= 1 { p1[t - 1] as f64 } else { 0.0 };
        let next1 = if t + 1 < n { p1[t + 1] as f64 } else { 0.0 };

        let lo3 = t.saturating_sub(3);
        let hi3 = (t + 4).min(n);
        let mut nb3_mx = 0.0f32;
        let mut h2_nb3 = 0.0f32;
        for j in lo3..hi3 {
            if j != t {
                if p1[j] > nb3_mx {
                    nb3_mx = p1[j];
                }
                if s2_hop2_norm[j] > h2_nb3 {
                    h2_nb3 = s2_hop2_norm[j];
                }
            }
        }
        let lo7 = t.saturating_sub(7);
        let hi7 = (t + 8).min(n);
        let mut nb7_mx = nb3_mx;
        for j in lo7..lo3 {
            if p1[j] > nb7_mx {
                nb7_mx = p1[j];
            }
        }
        for j in hi3..hi7 {
            if p1[j] > nb7_mx {
                nb7_mx = p1[j];
            }
        }
        let cnt7 = (hi7 - lo7).saturating_sub(1);
        let nb7_mn = if cnt7 > 0 {
            ((ps[hi7] - ps[lo7] - pt) / (cnt7 as f64)) as f32
        } else {
            0.0
        };
        let lo15 = t.saturating_sub(15);
        let hi15 = (t + 16).min(n);
        let cnt15 = (hi15 - lo15).saturating_sub(1);
        let nb15_mn = if cnt15 > 0 {
            ((ps[hi15] - ps[lo15] - pt) / (cnt15 as f64)) as f32
        } else {
            0.0
        };

        let dist_pk = if t >= peak_idx { t - peak_idx } else { peak_idx - t };
        let bi = doc.blk_id[t];
        let ed = doc.enclosing_decl_idx[t];

        let row = &mut out[t];
        row[0] = z1[t];
        row[1] = p1[t];
        row[2] = (pt * inv_max_p1) as f32;
        row[3] = ((pt - mean_p1) / (std_p1 + 0.01)).clamp(-4.0, 4.0) as f32;
        row[4] = (1.0 - (cnt_above[b] as f64) * inv_m) as f32;
        row[5] = (mass_above[b] * inv_sum_p1) as f32;
        row[6] = (bytes_above[b] * inv_bytes) as f32;
        row[7] = (pt * inv_sum_p1) as f32;
        row[8] = ent as f32;
        row[9] = (pt * inv_p90).min(4.0) as f32;
        row[10] = prev1 as f32;
        row[11] = next1 as f32;
        row[12] = (pt - 0.5 * (prev1 + next1)) as f32;
        row[13] = nb3_mx;
        row[14] = nb7_mx;
        row[15] = nb7_mn;
        row[16] = nb15_mn;
        row[17] = (1.0f64 / (1.0f64 + (dist_pk as f64))) as f32;
        row[18] = prox_hot[t];
        row[19] = if !is_empty[t] && bi >= 0 && (bi as usize) < blk_max.len() {
            blk_max[bi as usize]
        } else {
            0.0
        };
        row[20] = if ed >= 0 && (ed as usize) < n {
            p1[ed as usize]
        } else {
            0.0
        };
        row[21] = (pt / ((tpl_max[doc.tpl_slot[t] as usize] as f64) + 1e-6)) as f32;
        row[22] = s2_hop2_norm[t];
        row[23] = h2_nb3;
    }
}

fn compute_stage2_ctx_24_doc_v6(z1: &[f32], doc: &DocFeaturesV6) -> Vec<[f32; 24]> {
    let mut sc = S2CtxScratch::default();
    let mut out = Vec::with_capacity(z1.len());
    compute_stage2_ctx_24_doc_v6_into(z1, doc, &mut sc, &mut out);
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const V6_GEMM_TILE: usize = 32;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const V6_SOA_CACHE_MAX_LINES: usize = 2048;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSoA200([[f32; 32]; N_TREE_FEATS_P2_V6]);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Parm6Scratch {
    x_u8_all: Vec<[u8; IN_DIM_V6]>,
    catlex_all: Vec<[f32; CATLEX_DIM_V6]>,
    z_wide: Vec<f32>,
    u_all: Vec<[f32; SEQ_DIM_V6]>,
    z_fast: Vec<f32>,
    active_idx: Vec<usize>,
    c1: Vec<[f32; SEQ_DIM_V6]>,
    c2: Vec<[f32; SEQ_DIM_V6]>,
    s_out: Vec<[f32; SEQ_DIM_V6]>,
    seq_all: Vec<[f32; SEQ_OUT_V6]>,
    z_nn: Vec<f32>,
    z1: Vec<f32>,
    path_embs: Vec<[f32; EP_DIM_V6]>,
    path_cats: Vec<[f32; NUM_ROUTES_V6]>,
    x_tile: Box<[[u8; IN_DIM_V6]; V6_GEMM_TILE]>,
    hf_tile: Box<[[u8; H_FAST_V6]; V6_GEMM_TILE]>,
    hb_tile: Box<[[u8; H_HEAVY_TOTAL_V6]; V6_GEMM_TILE]>,
    f_soa_tiles: Vec<AlignedSoA200>,
    s2_ctx: Vec<[f32; 24]>,
    s2_sc: S2CtxScratch,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Default for Parm6Scratch {
    fn default() -> Self {
        Self {
            x_u8_all: Vec::new(),
            catlex_all: Vec::new(),
            z_wide: Vec::new(),
            u_all: Vec::new(),
            z_fast: Vec::new(),
            active_idx: Vec::new(),
            c1: Vec::new(),
            c2: Vec::new(),
            s_out: Vec::new(),
            seq_all: Vec::new(),
            z_nn: Vec::new(),
            z1: Vec::new(),
            path_embs: Vec::new(),
            path_cats: Vec::new(),
            x_tile: Box::new([[0u8; IN_DIM_V6]; V6_GEMM_TILE]),
            hf_tile: Box::new([[0u8; H_FAST_V6]; V6_GEMM_TILE]),
            hb_tile: Box::new([[0u8; H_HEAVY_TOTAL_V6]; V6_GEMM_TILE]),
            f_soa_tiles: Vec::new(),
            s2_ctx: Vec::new(),
            s2_sc: S2CtxScratch::default(),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Parm6Scratch {
    #[inline]
    unsafe fn ensure_len<T: Copy>(v: &mut Vec<T>, n: usize) {
        if v.capacity() < n {
            v.reserve(n - v.len());
        }
        v.set_len(n);
    }

    #[inline]
    unsafe fn prepare(&mut self, n: usize, n_paths: usize) {
        Self::ensure_len(&mut self.x_u8_all, n);
        Self::ensure_len(&mut self.catlex_all, n);
        Self::ensure_len(&mut self.z_wide, n);
        Self::ensure_len(&mut self.u_all, n);
        Self::ensure_len(&mut self.z_fast, n);
        self.active_idx.clear();
        if self.active_idx.capacity() < n {
            self.active_idx.reserve(n);
        }
        Self::ensure_len(&mut self.c1, n);
        Self::ensure_len(&mut self.c2, n);
        Self::ensure_len(&mut self.s_out, n);
        Self::ensure_len(&mut self.seq_all, n);
        Self::ensure_len(&mut self.z_nn, n);
        Self::ensure_len(&mut self.z1, n);
        self.path_embs.clear();
        self.path_embs.resize(n_paths, [0.0f32; EP_DIM_V6]);
        self.path_cats.clear();
        self.path_cats.resize(n_paths, [0.0f32; NUM_ROUTES_V6]);
        let need_tiles = if n <= V6_SOA_CACHE_MAX_LINES {
            (n + 31) >> 5
        } else {
            1
        }
        .max(1);
        if self.f_soa_tiles.len() < need_tiles {
            self.f_soa_tiles
                .resize(need_tiles, AlignedSoA200([[0.0f32; 32]; N_TREE_FEATS_P2_V6]));
        }
    }

    #[inline]
    fn maybe_trim(&mut self) {
        if self.u_all.capacity() > 8192 {
            *self = Self::default();
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
thread_local! {
    static V6_SCRATCH: std::cell::RefCell<Parm6Scratch> = std::cell::RefCell::new(Parm6Scratch::default());
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! hsum4_fast_avx2 {
    ($d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
        let s01 = _mm256_add_epi32(_mm256_unpacklo_epi32($d0, $d1), _mm256_unpackhi_epi32($d0, $d1));
        let s23 = _mm256_add_epi32(_mm256_unpacklo_epi32($d2, $d3), _mm256_unpackhi_epi32($d2, $d3));
        let s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
        _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1))
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! hsum4_2lines_avx2 {
    ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $b0:expr, $b1:expr, $b2:expr, $b3:expr) => {{
        let sa01 = _mm256_add_epi32(_mm256_unpacklo_epi32($a0, $a1), _mm256_unpackhi_epi32($a0, $a1));
        let sa23 = _mm256_add_epi32(_mm256_unpacklo_epi32($a2, $a3), _mm256_unpackhi_epi32($a2, $a3));
        let sa = _mm256_add_epi32(_mm256_unpacklo_epi64(sa01, sa23), _mm256_unpackhi_epi64(sa01, sa23));
        let sb01 = _mm256_add_epi32(_mm256_unpacklo_epi32($b0, $b1), _mm256_unpackhi_epi32($b0, $b1));
        let sb23 = _mm256_add_epi32(_mm256_unpacklo_epi32($b2, $b3), _mm256_unpackhi_epi32($b2, $b3));
        let sb = _mm256_add_epi32(_mm256_unpacklo_epi64(sb01, sb23), _mm256_unpackhi_epi64(sb01, sb23));
        let lo = _mm256_permute2x128_si256(sa, sb, 0x20);
        let hi = _mm256_permute2x128_si256(sa, sb, 0x31);
        _mm256_add_epi32(lo, hi)
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_u8_i8_224_tile_avx2<const USE_RELU2: bool, const H_STRIDE: usize>(
    w_q: *const u8,
    alpha: *const f32,
    b_scaled: *const f32,
    x_tile: &[[u8; IN_DIM_V6]],
    h_tile: &mut [[u8; H_STRIDE]],
    out_off: usize,
    out_dim: usize,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let zero_f256 = _mm256_setzero_ps();
    let max_pre256 = _mm256_set1_ps(if USE_RELU2 { RELU2_MAX_PRE } else { 128.0f32 });
    let cur = x_tile.len();
    let k_end = std::hint::black_box(IN_DIM_V6);

    let mut j = 0usize;
    while j + 3 < out_dim {
        let wp0 = w_q.add(j * IN_DIM_V6);
        let wp1 = w_q.add((j + 1) * IN_DIM_V6);
        let wp2 = w_q.add((j + 2) * IN_DIM_V6);
        let wp3 = w_q.add((j + 3) * IN_DIM_V6);
        let dst_col = out_off + j;
        let av128 = _mm_loadu_ps(alpha.add(j));
        let bv128 = _mm_loadu_ps(b_scaled.add(j));
        let av256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(av128)));
        let bv256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(bv128)));

        let mut t = 0usize;
        while t + 2 <= cur {
            let x0p = x_tile.get_unchecked(t).as_ptr();
            let x1p = x_tile.get_unchecked(t + 1).as_ptr();

            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut b0 = _mm256_setzero_si256();
            let mut b1 = _mm256_setzero_si256();
            let mut b2 = _mm256_setzero_si256();
            let mut b3 = _mm256_setzero_si256();

            let mut off = 0usize;
            while off < k_end {
                let x0 = _mm256_loadu_si256(x0p.add(off) as *const __m256i);
                let x1 = _mm256_loadu_si256(x1p.add(off) as *const __m256i);

                let w0 = _mm256_loadu_si256(wp0.add(off) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones));
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0), ones));

                let w1 = _mm256_loadu_si256(wp1.add(off) as *const __m256i);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1), ones));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1), ones));

                let w2 = _mm256_loadu_si256(wp2.add(off) as *const __m256i);
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w2), ones));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w2), ones));

                let w3 = _mm256_loadu_si256(wp3.add(off) as *const __m256i);
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w3), ones));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w3), ones));

                off += 32;
            }

            let dots01 = hsum4_2lines_avx2!(a0, a1, a2, a3, b0, b1, b2, b3);
            let pre = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots01), av256, bv256);
            let mut act = _mm256_min_ps(_mm256_max_ps(pre, zero_f256), max_pre256);
            if USE_RELU2 {
                act = _mm256_mul_ps(act, act);
            }
            let q = _mm256_cvtps_epi32(act);
            let p16 = _mm256_packs_epi32(q, q);
            let p8 = _mm256_packus_epi16(p16, p16);
            let p_lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(p8)) as u32;
            let p_hi = _mm_cvtsi128_si32(_mm256_extracti128_si256(p8, 1)) as u32;
            std::ptr::write_unaligned(
                h_tile.get_unchecked_mut(t).as_mut_ptr().add(dst_col) as *mut u32,
                p_lo,
            );
            std::ptr::write_unaligned(
                h_tile.get_unchecked_mut(t + 1).as_mut_ptr().add(dst_col) as *mut u32,
                p_hi,
            );
            t += 2;
        }

        if t < cur {
            let x0p = x_tile.get_unchecked(t).as_ptr();
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < k_end {
                let x0 = _mm256_loadu_si256(x0p.add(off) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp0.add(off) as *const __m256i)), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp1.add(off) as *const __m256i)), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp2.add(off) as *const __m256i)), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp3.add(off) as *const __m256i)), ones));
                off += 32;
            }
            let dots = hsum4_fast_avx2!(a0, a1, a2, a3);
            let pre = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), av128, bv128);
            let mut act = _mm_min_ps(
                _mm_max_ps(pre, _mm256_castps256_ps128(zero_f256)),
                _mm256_castps256_ps128(max_pre256),
            );
            if USE_RELU2 {
                act = _mm_mul_ps(act, act);
            }
            let q = _mm_cvtps_epi32(act);
            let p16 = _mm_packs_epi32(q, q);
            let p8 = _mm_packus_epi16(p16, p16);
            let packed = _mm_cvtsi128_si32(p8) as u32;
            std::ptr::write_unaligned(
                h_tile.get_unchecked_mut(t).as_mut_ptr().add(dst_col) as *mut u32,
                packed,
            );
        }

        j += 4;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn proj_u8_i8_48x32_tile_avx2(
    wp_q: *const u8,
    sp: *const f32,
    bp: *const f32,
    h_tile: &[[u8; H_FAST_V6]],
    u_out: &mut [[f32; SEQ_DIM_V6]],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let cur = h_tile.len();

    let mut r = 0usize;
    while r < SEQ_DIM_V6 {
        let w0 = _mm256_loadu_si256(wp_q.add(r << 5) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp_q.add((r + 1) << 5) as *const __m256i);
        let w2 = _mm256_loadu_si256(wp_q.add((r + 2) << 5) as *const __m256i);
        let w3 = _mm256_loadu_si256(wp_q.add((r + 3) << 5) as *const __m256i);
        let sv128 = _mm_loadu_ps(sp.add(r));
        let bv128 = _mm_loadu_ps(bp.add(r));
        let sv256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(sv128)));
        let bv256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(bv128)));

        let mut t = 0usize;
        while t + 2 <= cur {
            let h0 = _mm256_loadu_si256(h_tile.get_unchecked(t).as_ptr() as *const __m256i);
            let a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w0), ones);
            let a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w1), ones);
            let a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w2), ones);
            let a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w3), ones);

            let h1 = _mm256_loadu_si256(h_tile.get_unchecked(t + 1).as_ptr() as *const __m256i);
            let b0 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1, w0), ones);
            let b1 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1, w1), ones);
            let b2 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1, w2), ones);
            let b3 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1, w3), ones);

            let dots01 = hsum4_2lines_avx2!(a0, a1, a2, a3, b0, b1, b2, b3);
            let v01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots01), sv256, bv256);
            _mm_storeu_ps(u_out.get_unchecked_mut(t).as_mut_ptr().add(r), _mm256_castps256_ps128(v01));
            _mm_storeu_ps(u_out.get_unchecked_mut(t + 1).as_mut_ptr().add(r), _mm256_extractf128_ps(v01, 1));
            t += 2;
        }
        if t < cur {
            let h0 = _mm256_loadu_si256(h_tile.get_unchecked(t).as_ptr() as *const __m256i);
            let a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w0), ones);
            let a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w1), ones);
            let a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w2), ones);
            let a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, w3), ones);
            let v0 = _mm_fmadd_ps(_mm_cvtepi32_ps(hsum4_fast_avx2!(a0, a1, a2, a3)), sv128, bv128);
            _mm_storeu_ps(u_out.get_unchecked_mut(t).as_mut_ptr().add(r), v0);
        }

        r += 4;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn proj_u8_i8_48x256_tile_add_avx2(
    wp_q: *const u8,
    sp: *const f32,
    bp: *const f32,
    h_tile: &[[u8; H_HEAVY_TOTAL_V6]],
    active_slice: &[usize],
    u_all: &mut [[f32; SEQ_DIM_V6]],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let cur = active_slice.len();
    let k_end = std::hint::black_box(H_HEAVY_TOTAL_V6);

    let mut r = 0usize;
    while r < SEQ_DIM_V6 {
        let wp0 = wp_q.add(r << 8);
        let wp1 = wp_q.add((r + 1) << 8);
        let wp2 = wp_q.add((r + 2) << 8);
        let wp3 = wp_q.add((r + 3) << 8);
        let sv128 = _mm_loadu_ps(sp.add(r));
        let bv128 = _mm_loadu_ps(bp.add(r));
        let sv256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(sv128)));
        let bv256 = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_castps_si128(bv128)));

        let mut t = 0usize;
        while t + 2 <= cur {
            let h0p = h_tile.get_unchecked(t).as_ptr();
            let h1p = h_tile.get_unchecked(t + 1).as_ptr();

            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut b0 = _mm256_setzero_si256();
            let mut b1 = _mm256_setzero_si256();
            let mut b2 = _mm256_setzero_si256();
            let mut b3 = _mm256_setzero_si256();

            let mut off = 0usize;
            while off < k_end {
                let x0 = _mm256_loadu_si256(h0p.add(off) as *const __m256i);
                let x1 = _mm256_loadu_si256(h1p.add(off) as *const __m256i);

                let w0 = _mm256_loadu_si256(wp0.add(off) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones));
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0), ones));

                let w1 = _mm256_loadu_si256(wp1.add(off) as *const __m256i);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1), ones));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1), ones));

                let w2 = _mm256_loadu_si256(wp2.add(off) as *const __m256i);
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w2), ones));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w2), ones));

                let w3 = _mm256_loadu_si256(wp3.add(off) as *const __m256i);
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w3), ones));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w3), ones));

                off += 32;
            }

            let dots01 = hsum4_2lines_avx2!(a0, a1, a2, a3, b0, b1, b2, b3);
            let v01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots01), sv256, bv256);
            let up0 = u_all.get_unchecked_mut(*active_slice.get_unchecked(t)).as_mut_ptr().add(r);
            _mm_storeu_ps(up0, _mm_add_ps(_mm_loadu_ps(up0), _mm256_castps256_ps128(v01)));
            let up1 = u_all.get_unchecked_mut(*active_slice.get_unchecked(t + 1)).as_mut_ptr().add(r);
            _mm_storeu_ps(up1, _mm_add_ps(_mm_loadu_ps(up1), _mm256_extractf128_ps(v01, 1)));
            t += 2;
        }

        if t < cur {
            let h0p = h_tile.get_unchecked(t).as_ptr();
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < k_end {
                let x0 = _mm256_loadu_si256(h0p.add(off) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp0.add(off) as *const __m256i)), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp1.add(off) as *const __m256i)), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp2.add(off) as *const __m256i)), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256(wp3.add(off) as *const __m256i)), ones));
                off += 32;
            }
            let val = _mm_fmadd_ps(_mm_cvtepi32_ps(hsum4_fast_avx2!(a0, a1, a2, a3)), sv128, bv128);
            let up0 = u_all.get_unchecked_mut(*active_slice.get_unchecked(t)).as_mut_ptr().add(r);
            _mm_storeu_ps(up0, _mm_add_ps(_mm_loadu_ps(up0), val));
        }

        r += 4;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv1d_dw_48_avx2(
    inp: &[[f32; SEQ_DIM_V6]],
    kern_p: *const f32,
    bias_p: *const f32,
    dil: usize,
    out: &mut [[f32; SEQ_DIM_V6]],
) {
    use std::arch::x86_64::*;
    let n = inp.len();
    let zero = _mm256_setzero_ps();
    let b0 = _mm256_loadu_ps(bias_p);
    let b1 = _mm256_loadu_ps(bias_p.add(8));
    let b2 = _mm256_loadu_ps(bias_p.add(16));
    let b3 = _mm256_loadu_ps(bias_p.add(24));
    let b4 = _mm256_loadu_ps(bias_p.add(32));
    let b5 = _mm256_loadu_ps(bias_p.add(40));

    let pad = 2 * dil;
    let shifts = [-(pad as isize), -(dil as isize), 0, dil as isize, pad as isize];

    let pre_end = pad.min(n);
    for t in 0..pre_end {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (b0, b1, b2, b3, b4, b5);
        for (m, &sh) in shifts.iter().enumerate() {
            let si = t as isize + sh;
            if si >= 0 && (si as usize) < n {
                let up = inp.get_unchecked(si as usize).as_ptr();
                let kp = kern_p.add(m * SEQ_DIM_V6);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(up), _mm256_loadu_ps(kp), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(8)), _mm256_loadu_ps(kp.add(8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(16)), _mm256_loadu_ps(kp.add(16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(24)), _mm256_loadu_ps(kp.add(24)), a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(32)), _mm256_loadu_ps(kp.add(32)), a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(40)), _mm256_loadu_ps(kp.add(40)), a5);
            }
        }
        let op = out.get_unchecked_mut(t).as_mut_ptr();
        _mm256_storeu_ps(op, _mm256_max_ps(a0, zero));
        _mm256_storeu_ps(op.add(8), _mm256_max_ps(a1, zero));
        _mm256_storeu_ps(op.add(16), _mm256_max_ps(a2, zero));
        _mm256_storeu_ps(op.add(24), _mm256_max_ps(a3, zero));
        _mm256_storeu_ps(op.add(32), _mm256_max_ps(a4, zero));
        _mm256_storeu_ps(op.add(40), _mm256_max_ps(a5, zero));
    }

    let mid_end = n.saturating_sub(pad);
    if pre_end < mid_end {
        let k0p = kern_p;
        let k1p = kern_p.add(SEQ_DIM_V6);
        let k2p = kern_p.add(2 * SEQ_DIM_V6);
        let k3p = kern_p.add(3 * SEQ_DIM_V6);
        let k4p = kern_p.add(4 * SEQ_DIM_V6);
        for t in pre_end..mid_end {
            let p0 = inp.get_unchecked(t - pad).as_ptr();
            let p1 = inp.get_unchecked(t - dil).as_ptr();
            let p2 = inp.get_unchecked(t).as_ptr();
            let p3 = inp.get_unchecked(t + dil).as_ptr();
            let p4 = inp.get_unchecked(t + pad).as_ptr();
            let op = out.get_unchecked_mut(t).as_mut_ptr();

            macro_rules! tap_lane {
                ($off:expr, $bv:expr) => {{
                    let mut a = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add($off)), _mm256_loadu_ps(k0p.add($off)), $bv);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add($off)), _mm256_loadu_ps(k1p.add($off)), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add($off)), _mm256_loadu_ps(k2p.add($off)), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add($off)), _mm256_loadu_ps(k3p.add($off)), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(p4.add($off)), _mm256_loadu_ps(k4p.add($off)), a);
                    _mm256_storeu_ps(op.add($off), _mm256_max_ps(a, zero));
                }};
            }
            tap_lane!(0, b0);
            tap_lane!(8, b1);
            tap_lane!(16, b2);
            tap_lane!(24, b3);
            tap_lane!(32, b4);
            tap_lane!(40, b5);
        }
    }

    for t in pre_end.max(mid_end)..n {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (b0, b1, b2, b3, b4, b5);
        for (m, &sh) in shifts.iter().enumerate() {
            let si = t as isize + sh;
            if si >= 0 && (si as usize) < n {
                let up = inp.get_unchecked(si as usize).as_ptr();
                let kp = kern_p.add(m * SEQ_DIM_V6);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(up), _mm256_loadu_ps(kp), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(8)), _mm256_loadu_ps(kp.add(8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(16)), _mm256_loadu_ps(kp.add(16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(24)), _mm256_loadu_ps(kp.add(24)), a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(32)), _mm256_loadu_ps(kp.add(32)), a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(40)), _mm256_loadu_ps(kp.add(40)), a5);
            }
        }
        let op = out.get_unchecked_mut(t).as_mut_ptr();
        _mm256_storeu_ps(op, _mm256_max_ps(a0, zero));
        _mm256_storeu_ps(op.add(8), _mm256_max_ps(a1, zero));
        _mm256_storeu_ps(op.add(16), _mm256_max_ps(a2, zero));
        _mm256_storeu_ps(op.add(24), _mm256_max_ps(a3, zero));
        _mm256_storeu_ps(op.add(32), _mm256_max_ps(a4, zero));
        _mm256_storeu_ps(op.add(40), _mm256_max_ps(a5, zero));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_seq_vision_v6_avx2_into(
    v6: &ParmV6Slices,
    u_all: &[[f32; SEQ_DIM_V6]],
    z_fast: &[f32],
    route: usize,
    c1: &mut [[f32; SEQ_DIM_V6]],
    c2: &mut [[f32; SEQ_DIM_V6]],
    s_out: &mut [[f32; SEQ_DIM_V6]],
    seq_all: &mut [[f32; SEQ_OUT_V6]],
    z_nn: &mut [f32],
    z_mk: &mut [f32],
) {
    use std::arch::x86_64::*;

    let n = u_all.len();
    let zero = _mm256_setzero_ps();
    let sr_p = v6.seq_routes.as_ptr().add(route * SEQ_ROUTE_BYTES_V6);

    conv1d_dw_48_avx2(u_all, sr_p as *const f32, sr_p.add(960) as *const f32, 1, c1);
    conv1d_dw_48_avx2(c1, sr_p.add(1_152) as *const f32, sr_p.add(2_112) as *const f32, 2, c2);
    conv1d_dw_48_avx2(c2, sr_p.add(2_304) as *const f32, sr_p.add(3_264) as *const f32, 4, c1);

    let ssm_p = sr_p.add(3_456) as *const f32;
    let af_p = ssm_p;
    let bf_p = ssm_p.add(SEQ_DIM_V6);
    let ab_p = ssm_p.add(2 * SEQ_DIM_V6);
    let bb_p = ssm_p.add(3 * SEQ_DIM_V6);
    let mf_p = ssm_p.add(4 * SEQ_DIM_V6);
    let mb_p = ssm_p.add(5 * SEQ_DIM_V6);

    let mut g_sum = [0.0f32; SEQ_DIM_V6];
    let mut g_max = [f32::NEG_INFINITY; SEQ_DIM_V6];
    let mut g_sq = [0.0f32; SEQ_DIM_V6];
    let gsum_p = g_sum.as_mut_ptr();
    let gmax_p = g_max.as_mut_ptr();
    let gsq_p = g_sq.as_mut_ptr();

    {
        let (af0, af1, af2) = (_mm256_loadu_ps(af_p), _mm256_loadu_ps(af_p.add(8)), _mm256_loadu_ps(af_p.add(16)));
        let (bf0, bf1, bf2) = (_mm256_loadu_ps(bf_p), _mm256_loadu_ps(bf_p.add(8)), _mm256_loadu_ps(bf_p.add(16)));
        let (mf0, mf1, mf2) = (_mm256_loadu_ps(mf_p), _mm256_loadu_ps(mf_p.add(8)), _mm256_loadu_ps(mf_p.add(16)));
        let (mut h0, mut h1, mut h2) = (zero, zero, zero);
        for t in 0..n {
            let up = u_all.get_unchecked(t).as_ptr();
            let sp = s_out.get_unchecked_mut(t).as_mut_ptr();
            let u0 = _mm256_loadu_ps(up);
            let u1 = _mm256_loadu_ps(up.add(8));
            let u2 = _mm256_loadu_ps(up.add(16));
            _mm256_storeu_ps(gsum_p, _mm256_add_ps(_mm256_loadu_ps(gsum_p), u0));
            _mm256_storeu_ps(gmax_p, _mm256_max_ps(_mm256_loadu_ps(gmax_p), u0));
            _mm256_storeu_ps(gsq_p, _mm256_fmadd_ps(u0, u0, _mm256_loadu_ps(gsq_p)));
            _mm256_storeu_ps(gsum_p.add(8), _mm256_add_ps(_mm256_loadu_ps(gsum_p.add(8)), u1));
            _mm256_storeu_ps(gmax_p.add(8), _mm256_max_ps(_mm256_loadu_ps(gmax_p.add(8)), u1));
            _mm256_storeu_ps(gsq_p.add(8), _mm256_fmadd_ps(u1, u1, _mm256_loadu_ps(gsq_p.add(8))));
            _mm256_storeu_ps(gsum_p.add(16), _mm256_add_ps(_mm256_loadu_ps(gsum_p.add(16)), u2));
            _mm256_storeu_ps(gmax_p.add(16), _mm256_max_ps(_mm256_loadu_ps(gmax_p.add(16)), u2));
            _mm256_storeu_ps(gsq_p.add(16), _mm256_fmadd_ps(u2, u2, _mm256_loadu_ps(gsq_p.add(16))));
            h0 = _mm256_fmadd_ps(h0, af0, _mm256_mul_ps(u0, bf0));
            h1 = _mm256_fmadd_ps(h1, af1, _mm256_mul_ps(u1, bf1));
            h2 = _mm256_fmadd_ps(h2, af2, _mm256_mul_ps(u2, bf2));
            _mm256_storeu_ps(sp, _mm256_mul_ps(h0, mf0));
            _mm256_storeu_ps(sp.add(8), _mm256_mul_ps(h1, mf1));
            _mm256_storeu_ps(sp.add(16), _mm256_mul_ps(h2, mf2));
        }
    }

    {
        let (af3, af4, af5) = (_mm256_loadu_ps(af_p.add(24)), _mm256_loadu_ps(af_p.add(32)), _mm256_loadu_ps(af_p.add(40)));
        let (bf3, bf4, bf5) = (_mm256_loadu_ps(bf_p.add(24)), _mm256_loadu_ps(bf_p.add(32)), _mm256_loadu_ps(bf_p.add(40)));
        let (mf3, mf4, mf5) = (_mm256_loadu_ps(mf_p.add(24)), _mm256_loadu_ps(mf_p.add(32)), _mm256_loadu_ps(mf_p.add(40)));
        let (mut h3, mut h4, mut h5) = (zero, zero, zero);
        for t in 0..n {
            let up = u_all.get_unchecked(t).as_ptr();
            let sp = s_out.get_unchecked_mut(t).as_mut_ptr();
            let u3 = _mm256_loadu_ps(up.add(24));
            let u4 = _mm256_loadu_ps(up.add(32));
            let u5 = _mm256_loadu_ps(up.add(40));
            _mm256_storeu_ps(gsum_p.add(24), _mm256_add_ps(_mm256_loadu_ps(gsum_p.add(24)), u3));
            _mm256_storeu_ps(gmax_p.add(24), _mm256_max_ps(_mm256_loadu_ps(gmax_p.add(24)), u3));
            _mm256_storeu_ps(gsq_p.add(24), _mm256_fmadd_ps(u3, u3, _mm256_loadu_ps(gsq_p.add(24))));
            _mm256_storeu_ps(gsum_p.add(32), _mm256_add_ps(_mm256_loadu_ps(gsum_p.add(32)), u4));
            _mm256_storeu_ps(gmax_p.add(32), _mm256_max_ps(_mm256_loadu_ps(gmax_p.add(32)), u4));
            _mm256_storeu_ps(gsq_p.add(32), _mm256_fmadd_ps(u4, u4, _mm256_loadu_ps(gsq_p.add(32))));
            _mm256_storeu_ps(gsum_p.add(40), _mm256_add_ps(_mm256_loadu_ps(gsum_p.add(40)), u5));
            _mm256_storeu_ps(gmax_p.add(40), _mm256_max_ps(_mm256_loadu_ps(gmax_p.add(40)), u5));
            _mm256_storeu_ps(gsq_p.add(40), _mm256_fmadd_ps(u5, u5, _mm256_loadu_ps(gsq_p.add(40))));
            h3 = _mm256_fmadd_ps(h3, af3, _mm256_mul_ps(u3, bf3));
            h4 = _mm256_max_ps(_mm256_mul_ps(h4, af4), _mm256_mul_ps(u4, bf4));
            h5 = _mm256_max_ps(_mm256_mul_ps(h5, af5), _mm256_mul_ps(u5, bf5));
            _mm256_storeu_ps(sp.add(24), _mm256_mul_ps(h3, mf3));
            _mm256_storeu_ps(sp.add(32), _mm256_mul_ps(h4, mf4));
            _mm256_storeu_ps(sp.add(40), _mm256_mul_ps(h5, mf5));
        }
    }

    {
        let (ab0, ab1, ab2) = (_mm256_loadu_ps(ab_p), _mm256_loadu_ps(ab_p.add(8)), _mm256_loadu_ps(ab_p.add(16)));
        let (bb0, bb1, bb2) = (_mm256_loadu_ps(bb_p), _mm256_loadu_ps(bb_p.add(8)), _mm256_loadu_ps(bb_p.add(16)));
        let (mb0, mb1, mb2) = (_mm256_loadu_ps(mb_p), _mm256_loadu_ps(mb_p.add(8)), _mm256_loadu_ps(mb_p.add(16)));
        let (mut b0, mut b1, mut b2) = (zero, zero, zero);
        for t in (0..n).rev() {
            let up = u_all.get_unchecked(t).as_ptr();
            let sp = s_out.get_unchecked_mut(t).as_mut_ptr();
            b0 = _mm256_fmadd_ps(b0, ab0, _mm256_mul_ps(_mm256_loadu_ps(up), bb0));
            b1 = _mm256_fmadd_ps(b1, ab1, _mm256_mul_ps(_mm256_loadu_ps(up.add(8)), bb1));
            b2 = _mm256_fmadd_ps(b2, ab2, _mm256_mul_ps(_mm256_loadu_ps(up.add(16)), bb2));
            _mm256_storeu_ps(sp, _mm256_fmadd_ps(b0, mb0, _mm256_loadu_ps(sp)));
            _mm256_storeu_ps(sp.add(8), _mm256_fmadd_ps(b1, mb1, _mm256_loadu_ps(sp.add(8))));
            _mm256_storeu_ps(sp.add(16), _mm256_fmadd_ps(b2, mb2, _mm256_loadu_ps(sp.add(16))));
        }
    }

    {
        let (ab3, ab4, ab5) = (_mm256_loadu_ps(ab_p.add(24)), _mm256_loadu_ps(ab_p.add(32)), _mm256_loadu_ps(ab_p.add(40)));
        let (bb3, bb4, bb5) = (_mm256_loadu_ps(bb_p.add(24)), _mm256_loadu_ps(bb_p.add(32)), _mm256_loadu_ps(bb_p.add(40)));
        let (mb3, mb4, mb5) = (_mm256_loadu_ps(mb_p.add(24)), _mm256_loadu_ps(mb_p.add(32)), _mm256_loadu_ps(mb_p.add(40)));
        let (mut b3, mut b4, mut b5) = (zero, zero, zero);
        for t in (0..n).rev() {
            let up = u_all.get_unchecked(t).as_ptr();
            let sp = s_out.get_unchecked_mut(t).as_mut_ptr();
            b3 = _mm256_fmadd_ps(b3, ab3, _mm256_mul_ps(_mm256_loadu_ps(up.add(24)), bb3));
            b4 = _mm256_max_ps(_mm256_mul_ps(b4, ab4), _mm256_mul_ps(_mm256_loadu_ps(up.add(32)), bb4));
            b5 = _mm256_max_ps(_mm256_mul_ps(b5, ab5), _mm256_mul_ps(_mm256_loadu_ps(up.add(40)), bb5));
            _mm256_storeu_ps(sp.add(24), _mm256_fmadd_ps(b3, mb3, _mm256_loadu_ps(sp.add(24))));
            _mm256_storeu_ps(sp.add(32), _mm256_fmadd_ps(b4, mb4, _mm256_loadu_ps(sp.add(32))));
            _mm256_storeu_ps(sp.add(40), _mm256_fmadd_ps(b5, mb5, _mm256_loadu_ps(sp.add(40))));
        }
    }

    let inv_nv = _mm256_set1_ps(1.0f32 / (n as f32));
    let eps = _mm256_set1_ps(1e-6f32);
    let mut g_doc = [0.0f32; SEQ_DIM_V6 * 3];
    let gp = g_doc.as_mut_ptr();
    for c in 0..6usize {
        let off = c * 8;
        _mm256_storeu_ps(gp.add(off), _mm256_mul_ps(_mm256_loadu_ps(gsum_p.add(off)), inv_nv));
        _mm256_storeu_ps(gp.add(SEQ_DIM_V6 + off), _mm256_loadu_ps(gmax_p.add(off)));
        _mm256_storeu_ps(
            gp.add(2 * SEQ_DIM_V6 + off),
            _mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_loadu_ps(gsq_p.add(off)), inv_nv, eps)),
        );
    }

    let fw1_p = sr_p.add(4_608) as *const f32;
    let fb1_p = sr_p.add(23_040) as *const f32;
    let fw2_p = sr_p.add(23_168) as *const f32;
    let fb2_p = sr_p.add(35_456) as *const f32;

    let mut h_film = [0.0f32; FILM_BOT_V6];
    for r in 0..FILM_BOT_V6 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let row = fw1_p.add(r * (SEQ_DIM_V6 * 3));
        let mut k = 0usize;
        while k < SEQ_DIM_V6 * 3 {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(gp.add(k)), _mm256_loadu_ps(row.add(k)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(gp.add(k + 8)), _mm256_loadu_ps(row.add(k + 8)), acc1);
            k += 16;
        }
        h_film[r] = (*fb1_p.add(r) + hsum256_ps(_mm256_add_ps(acc0, acc1))).max(0.0);
    }

    let hf0 = _mm256_loadu_ps(h_film.as_ptr());
    let hf1 = _mm256_loadu_ps(h_film.as_ptr().add(8));
    let hf2 = _mm256_loadu_ps(h_film.as_ptr().add(16));
    let hf3 = _mm256_loadu_ps(h_film.as_ptr().add(24));
    let mut gamma = [0.0f32; SEQ_DIM_V6];
    let mut beta = [0.0f32; SEQ_DIM_V6];
    for r in 0..SEQ_DIM_V6 {
        let rg = fw2_p.add(r * FILM_BOT_V6);
        let rb = fw2_p.add((SEQ_DIM_V6 + r) * FILM_BOT_V6);
        let ag = _mm256_fmadd_ps(
            hf3,
            _mm256_loadu_ps(rg.add(24)),
            _mm256_fmadd_ps(
                hf2,
                _mm256_loadu_ps(rg.add(16)),
                _mm256_fmadd_ps(hf1, _mm256_loadu_ps(rg.add(8)), _mm256_mul_ps(hf0, _mm256_loadu_ps(rg))),
            ),
        );
        let ab = _mm256_fmadd_ps(
            hf3,
            _mm256_loadu_ps(rb.add(24)),
            _mm256_fmadd_ps(
                hf2,
                _mm256_loadu_ps(rb.add(16)),
                _mm256_fmadd_ps(hf1, _mm256_loadu_ps(rb.add(8)), _mm256_mul_ps(hf0, _mm256_loadu_ps(rb))),
            ),
        );
        gamma[r] = 1.0 + (*fb2_p.add(r) + hsum256_ps(ag)).clamp(-0.9, 2.0);
        beta[r] = *fb2_p.add(SEQ_DIM_V6 + r) + hsum256_ps(ab);
    }

    let gm_p = gamma.as_ptr();
    let bt_p = beta.as_ptr();
    let sw_p = sr_p.add(35_840) as *const f32;
    let sb_p = sr_p.add(36_992) as *const f32;

    for t in 0..n {
        let up = u_all.get_unchecked(t).as_ptr();
        let cp = c1.get_unchecked(t).as_ptr();
        let sp = s_out.get_unchecked(t).as_ptr();

        macro_rules! film_y {
            ($off:expr) => {{
                let s = _mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(up.add($off)), _mm256_loadu_ps(cp.add($off))),
                    _mm256_loadu_ps(sp.add($off)),
                );
                _mm256_max_ps(
                    _mm256_fmadd_ps(_mm256_loadu_ps(gm_p.add($off)), s, _mm256_loadu_ps(bt_p.add($off))),
                    zero,
                )
            }};
        }
        let y0 = film_y!(0);
        let y1 = film_y!(8);
        let y2 = film_y!(16);
        let y3 = film_y!(24);
        let y4 = film_y!(32);
        let y5 = film_y!(40);

        let mut outs = [0.0f32; SEQ_OUT_V6];
        for o in 0..SEQ_OUT_V6 {
            let wo = sw_p.add(o * SEQ_DIM_V6);
            let mut acc0 = _mm256_mul_ps(y0, _mm256_loadu_ps(wo));
            let mut acc1 = _mm256_mul_ps(y1, _mm256_loadu_ps(wo.add(8)));
            acc0 = _mm256_fmadd_ps(y2, _mm256_loadu_ps(wo.add(16)), acc0);
            acc1 = _mm256_fmadd_ps(y3, _mm256_loadu_ps(wo.add(24)), acc1);
            acc0 = _mm256_fmadd_ps(y4, _mm256_loadu_ps(wo.add(32)), acc0);
            acc1 = _mm256_fmadd_ps(y5, _mm256_loadu_ps(wo.add(40)), acc1);
            outs[o] = *sb_p.add(o) + hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
        *seq_all.get_unchecked_mut(t) = outs;
        *z_nn.get_unchecked_mut(t) = *z_fast.get_unchecked(t) + outs[0];
        *z_mk.get_unchecked_mut(t) = outs[1];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn eval_obliv6_tile_32_avx2<const F: usize>(
    f_soa: &[[f32; 32]; F],
    hdr_p_base: *const u8,
    leaf_p_base: *const u8,
    cnt: usize,
    leaf_scale: f32,
    z_tree32: &mut [f32; 32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn lookup64_bytes(tbl64: *const u8, idx: __m256i, m_b4: __m256i, m_b5: __m256i) -> __m256i {
        let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64 as *const __m128i));
        let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(16) as *const __m128i));
        let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(32) as *const __m128i));
        let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tbl64.add(48) as *const __m128i));
        let r01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, idx), _mm256_shuffle_epi8(t1, idx), m_b4);
        let r23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t2, idx), _mm256_shuffle_epi8(t3, idx), m_b4);
        _mm256_blendv_epi8(r01, r23, m_b5)
    }

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let zero_i = _mm256_setzero_si256();

    let mut hdr_p = hdr_p_base;
    let mut leaf_p = leaf_p_base;
    for _ in 0..cnt {
        let thr_p = hdr_p.add(8) as *const f32;

        let mut idx32 = zero_i;
        for d in (0..6usize).rev() {
            let fi = *hdr_p.add(d) as usize;
            let fp = f_soa.get_unchecked(fi).as_ptr();
            let tv = _mm256_broadcast_ss(&*thr_p.add(d));
            let c0 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp), tv, _CMP_GT_OQ));
            let c1 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(8)), tv, _CMP_GT_OQ));
            let c2 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(16)), tv, _CMP_GT_OQ));
            let c3 = _mm256_castps_si256(_mm256_cmp_ps(_mm256_load_ps(fp.add(24)), tv, _CMP_GT_OQ));
            let p01 = _mm256_packs_epi32(c0, c1);
            let p23 = _mm256_packs_epi32(c2, c3);
            let mask_u8 = _mm256_packs_epi16(p01, p23);
            idx32 = _mm256_sub_epi8(_mm256_add_epi8(idx32, idx32), mask_u8);
        }
        let m_b4 = _mm256_slli_epi16(idx32, 3);
        let m_b5 = _mm256_slli_epi16(idx32, 2);
        let lo32 = lookup64_bytes(leaf_p, idx32, m_b4, m_b5);
        let hi32 = lookup64_bytes(leaf_p.add(64), idx32, m_b4, m_b5);

        let lo_l = _mm256_castsi256_si128(lo32);
        let hi_l = _mm256_castsi256_si128(hi32);
        let lo_h = _mm256_extracti128_si256(lo32, 1);
        let hi_h = _mm256_extracti128_si256(hi32, 1);
        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm_unpacklo_epi8(lo_l, hi_l)));
        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm_unpackhi_epi8(lo_l, hi_l)));
        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm_unpacklo_epi8(lo_h, hi_h)));
        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm_unpackhi_epi8(lo_h, hi_h)));

        hdr_p = hdr_p.add(32);
        leaf_p = leaf_p.add(128);
    }

    let sv = _mm256_set1_ps(leaf_scale);
    let zp = z_tree32.as_mut_ptr();
    let v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), sv);
    let v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), sv);
    let v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc2), sv);
    let v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc3), sv);
    _mm_storeu_ps(zp, _mm256_castps256_ps128(v0));
    _mm_storeu_ps(zp.add(4), _mm256_castps256_ps128(v2));
    _mm_storeu_ps(zp.add(8), _mm256_extractf128_ps(v0, 1));
    _mm_storeu_ps(zp.add(12), _mm256_extractf128_ps(v2, 1));
    _mm_storeu_ps(zp.add(16), _mm256_castps256_ps128(v1));
    _mm_storeu_ps(zp.add(20), _mm256_castps256_ps128(v3));
    _mm_storeu_ps(zp.add(24), _mm256_extractf128_ps(v1, 1));
    _mm_storeu_ps(zp.add(28), _mm256_extractf128_ps(v3, 1));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn transpose_8x8_store<const F: usize>(
    r0: *const f32, r1: *const f32, r2: *const f32, r3: *const f32,
    r4: *const f32, r5: *const f32, r6: *const f32, r7: *const f32,
    f_soa: &mut [[f32; 32]; F],
    f_off: usize,
    lane_off: usize,
) {
    use std::arch::x86_64::*;
    let a0 = _mm256_loadu_ps(r0);
    let a1 = _mm256_loadu_ps(r1);
    let a2 = _mm256_loadu_ps(r2);
    let a3 = _mm256_loadu_ps(r3);
    let a4 = _mm256_loadu_ps(r4);
    let a5 = _mm256_loadu_ps(r5);
    let a6 = _mm256_loadu_ps(r6);
    let a7 = _mm256_loadu_ps(r7);

    let t0 = _mm256_unpacklo_ps(a0, a1);
    let t1 = _mm256_unpackhi_ps(a0, a1);
    let t2 = _mm256_unpacklo_ps(a2, a3);
    let t3 = _mm256_unpackhi_ps(a2, a3);
    let t4 = _mm256_unpacklo_ps(a4, a5);
    let t5 = _mm256_unpackhi_ps(a4, a5);
    let t6 = _mm256_unpacklo_ps(a6, a7);
    let t7 = _mm256_unpackhi_ps(a6, a7);

    let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    _mm256_store_ps(f_soa.get_unchecked_mut(f_off).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 1).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 2).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 3).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 4).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 5).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 6).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(f_soa.get_unchecked_mut(f_off + 7).as_mut_ptr().add(lane_off), _mm256_permute2f128_ps(s3, s7, 0x31));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn fill_soa_tile176<const F: usize>(
    f_soa: &mut [[f32; 32]; F],
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    base: usize,
    cur: usize,
    doc_mean: f32,
    top4_mean: f32,
) {
    let n = dense.len();
    let full8 = cur & !7usize;
    let mut g = 0usize;
    while g < full8 {
        let t = base + g;
        let mut f = 0usize;
        while f < DENSE_DIM_V6 {
            transpose_8x8_store(
                dense.get_unchecked(t).as_ptr().add(f),
                dense.get_unchecked(t + 1).as_ptr().add(f),
                dense.get_unchecked(t + 2).as_ptr().add(f),
                dense.get_unchecked(t + 3).as_ptr().add(f),
                dense.get_unchecked(t + 4).as_ptr().add(f),
                dense.get_unchecked(t + 5).as_ptr().add(f),
                dense.get_unchecked(t + 6).as_ptr().add(f),
                dense.get_unchecked(t + 7).as_ptr().add(f),
                f_soa,
                f,
                g,
            );
            f += 8;
        }
        let mut cf = 0usize;
        while cf < CATLEX_DIM_V6 {
            transpose_8x8_store(
                catlex.get_unchecked(t).as_ptr().add(cf),
                catlex.get_unchecked(t + 1).as_ptr().add(cf),
                catlex.get_unchecked(t + 2).as_ptr().add(cf),
                catlex.get_unchecked(t + 3).as_ptr().add(cf),
                catlex.get_unchecked(t + 4).as_ptr().add(cf),
                catlex.get_unchecked(t + 5).as_ptr().add(cf),
                catlex.get_unchecked(t + 6).as_ptr().add(cf),
                catlex.get_unchecked(t + 7).as_ptr().add(cf),
                f_soa,
                DENSE_DIM_V6 + cf,
                g,
            );
            cf += 8;
        }
        g += 8;
    }
    for lane in full8..cur {
        let t = base + lane;
        let dp = dense.get_unchecked(t).as_ptr();
        for f in 0..DENSE_DIM_V6 {
            *f_soa.get_unchecked_mut(f).get_unchecked_mut(lane) = *dp.add(f);
        }
        let cp = catlex.get_unchecked(t).as_ptr();
        for f in 0..CATLEX_DIM_V6 {
            *f_soa.get_unchecked_mut(DENSE_DIM_V6 + f).get_unchecked_mut(lane) = *cp.add(f);
        }
    }
    for lane in 0..cur {
        let t = base + lane;
        let zf = *z_fast.get_unchecked(t);
        let zt = *z_nn.get_unchecked(t);
        let sa = seq_all.get_unchecked(t);
        let zm2 = if t >= 2 { *z_nn.get_unchecked(t - 2) } else { doc_mean };
        let zm1 = if t >= 1 { *z_nn.get_unchecked(t - 1) } else { doc_mean };
        let zp1 = if t + 1 < n { *z_nn.get_unchecked(t + 1) } else { doc_mean };
        let zp2 = if t + 2 < n { *z_nn.get_unchecked(t + 2) } else { doc_mean };
        let wmax = zm2.max(zm1).max(zt).max(zp1).max(zp2);
        let wmean = 0.2f32 * (zm2 + zm1 + zt + zp1 + zp2);
        *f_soa.get_unchecked_mut(160).get_unchecked_mut(lane) = zf;
        *f_soa.get_unchecked_mut(161).get_unchecked_mut(lane) = zt;
        *f_soa.get_unchecked_mut(162).get_unchecked_mut(lane) = zm2;
        *f_soa.get_unchecked_mut(163).get_unchecked_mut(lane) = zm1;
        *f_soa.get_unchecked_mut(164).get_unchecked_mut(lane) = zp1;
        *f_soa.get_unchecked_mut(165).get_unchecked_mut(lane) = zp2;
        *f_soa.get_unchecked_mut(166).get_unchecked_mut(lane) = wmax;
        *f_soa.get_unchecked_mut(167).get_unchecked_mut(lane) = wmean;
        *f_soa.get_unchecked_mut(168).get_unchecked_mut(lane) = zt - wmean;
        *f_soa.get_unchecked_mut(169).get_unchecked_mut(lane) = zt - doc_mean;
        *f_soa.get_unchecked_mut(170).get_unchecked_mut(lane) = zt - top4_mean;
        *f_soa.get_unchecked_mut(171).get_unchecked_mut(lane) = sa[1];
        *f_soa.get_unchecked_mut(172).get_unchecked_mut(lane) = sa[2];
        *f_soa.get_unchecked_mut(173).get_unchecked_mut(lane) = sa[3];
        *f_soa.get_unchecked_mut(174).get_unchecked_mut(lane) = sa[4];
        *f_soa.get_unchecked_mut(175).get_unchecked_mut(lane) = sa[5];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn apply_obliv6_v6_p1_avx2_into(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    slot: usize,
    doc_mean: f32,
    top4_mean: f32,
    f_soa_tiles: &mut [AlignedSoA200],
    cache_tiles: bool,
    out: &mut [f32],
) -> bool {
    let n = dense.len();
    out.copy_from_slice(z_nn);
    let cnt = (v6.tree_p1_active_cnt[slot] as usize).min(N_OBLIV_P1_CAP_V6);
    let leaf_scale = v6.tree_p1_leaf_scale[slot];
    if cnt == 0 || leaf_scale == 0.0 || n == 0 {
        return false;
    }

    let slot_p = v6.tree_slots.as_ptr().add(slot * TREE_SLOT_BYTES_V6);
    let hdr_p_base = slot_p;
    let leaf_p_base = slot_p.add(TREE_PASS_HDR_BYTES_V6);

    let mut z_tree32 = [0.0f32; 32];
    let mut base = 0usize;
    let mut tile_i = 0usize;
    while base < n {
        let cur = (n - base).min(32);
        let tile = f_soa_tiles.get_unchecked_mut(if cache_tiles { tile_i } else { 0 });
        fill_soa_tile176(&mut tile.0, dense, catlex, z_fast, z_nn, seq_all, base, cur, doc_mean, top4_mean);
        eval_obliv6_tile_32_avx2(&tile.0, hdr_p_base, leaf_p_base, cnt, leaf_scale, &mut z_tree32);
        for lane in 0..cur {
            *out.get_unchecked_mut(base + lane) += z_tree32[lane];
        }
        base += 32;
        tile_i += 1;
    }
    cache_tiles
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
unsafe fn apply_obliv6_v6_p1_avx2(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    slot: usize,
) -> Vec<f32> {
    let n = dense.len();
    let mut out = vec![0.0f32; n];
    if n == 0 {
        return out;
    }
    let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
    let top4_mean = compute_top4_mean(z_nn);
    let mut tile = [AlignedSoA200([[0.0f32; 32]; N_TREE_FEATS_P2_V6])];
    apply_obliv6_v6_p1_avx2_into(
        v6, dense, catlex, z_fast, z_nn, seq_all, slot, doc_mean, top4_mean, &mut tile, false, &mut out,
    );
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn apply_obliv6_v6_p2_avx2_into(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    z1: &[f32],
    s2_ctx: &[[f32; 24]],
    slot: usize,
    doc_mean: f32,
    top4_mean: f32,
    f_soa_tiles: &mut [AlignedSoA200],
    reuse_p1_tiles: bool,
    out: &mut [f32],
) {
    let n = dense.len();
    out.copy_from_slice(z1);
    let cnt = (v6.tree_p2_active_cnt[slot] as usize).min(N_OBLIV_P2_CAP_V6);
    let leaf_scale = v6.tree_p2_leaf_scale[slot];
    if cnt == 0 || leaf_scale == 0.0 || n == 0 {
        return;
    }

    let p2_p = v6.tree_slots.as_ptr().add(slot * TREE_SLOT_BYTES_V6 + TREE_PASS_BYTES_V6);
    let hdr_p_base = p2_p;
    let leaf_p_base = p2_p.add(TREE_PASS_HDR_BYTES_V6);

    let mut z_tree32 = [0.0f32; 32];
    let mut base = 0usize;
    let mut tile_i = 0usize;
    while base < n {
        let cur = (n - base).min(32);
        let tile = f_soa_tiles.get_unchecked_mut(if reuse_p1_tiles { tile_i } else { 0 });
        if !reuse_p1_tiles {
            fill_soa_tile176(&mut tile.0, dense, catlex, z_fast, z_nn, seq_all, base, cur, doc_mean, top4_mean);
        }
        let full8 = cur & !7usize;
        let mut g = 0usize;
        while g < full8 {
            let t = base + g;
            let mut sf = 0usize;
            while sf < 24 {
                transpose_8x8_store(
                    s2_ctx.get_unchecked(t).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 1).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 2).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 3).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 4).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 5).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 6).as_ptr().add(sf),
                    s2_ctx.get_unchecked(t + 7).as_ptr().add(sf),
                    &mut tile.0,
                    N_TREE_FEATS_P1_V6 + sf,
                    g,
                );
                sf += 8;
            }
            g += 8;
        }
        for lane in full8..cur {
            let sp = s2_ctx.get_unchecked(base + lane).as_ptr();
            for f in 0..24usize {
                *tile.0.get_unchecked_mut(N_TREE_FEATS_P1_V6 + f).get_unchecked_mut(lane) = *sp.add(f);
            }
        }
        eval_obliv6_tile_32_avx2(&tile.0, hdr_p_base, leaf_p_base, cnt, leaf_scale, &mut z_tree32);
        for lane in 0..cur {
            *out.get_unchecked_mut(base + lane) += z_tree32[lane];
        }
        base += 32;
        tile_i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
unsafe fn apply_obliv6_v6_p2_avx2(
    v6: &ParmV6Slices,
    dense: &[[f32; DENSE_DIM_V6]],
    catlex: &[[f32; CATLEX_DIM_V6]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; SEQ_OUT_V6]],
    z1: &[f32],
    s2_ctx: &[[f32; 24]],
    slot: usize,
) -> Vec<f32> {
    let n = dense.len();
    let mut out = vec![0.0f32; n];
    if n == 0 {
        return out;
    }
    let doc_mean = z_nn.iter().copied().sum::<f32>() / (n as f32);
    let top4_mean = compute_top4_mean(z_nn);
    let mut tile = [AlignedSoA200([[0.0f32; 32]; N_TREE_FEATS_P2_V6])];
    apply_obliv6_v6_p2_avx2_into(
        v6, dense, catlex, z_fast, z_nn, seq_all, z1, s2_ctx, slot, doc_mean, top4_mean, &mut tile, false, &mut out,
    );
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_u8_i8_160_4lines_avx2(
    w_q: *const u8,
    alpha: *const f32,
    b_scaled: *const f32,
    x4: &[&[u8; IN_DIM_V5]; 4],
    h4_out: &mut [[u8; H_FAST_V5]; 4],
    out_dim: usize,
    use_relu2: bool,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let zero_f = _mm_setzero_ps();
    let max_pre = _mm_set1_ps(if use_relu2 { RELU2_MAX_PRE } else { 128.0f32 });

    for j in 0..out_dim {
        let wp = w_q.add(j * IN_DIM_V5);
        let mut d0 = _mm256_setzero_si256();
        let mut d1 = _mm256_setzero_si256();
        let mut d2 = _mm256_setzero_si256();
        let mut d3 = _mm256_setzero_si256();
        for c in 0..5usize {
            let off = c << 5;
            let wv = _mm256_loadu_si256(wp.add(off) as *const __m256i);
            let x0 = _mm256_loadu_si256(x4[0].as_ptr().add(off) as *const __m256i);
            let x1 = _mm256_loadu_si256(x4[1].as_ptr().add(off) as *const __m256i);
            let x2 = _mm256_loadu_si256(x4[2].as_ptr().add(off) as *const __m256i);
            let x3 = _mm256_loadu_si256(x4[3].as_ptr().add(off) as *const __m256i);
            d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, wv), ones));
            d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, wv), ones));
            d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, wv), ones));
            d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, wv), ones));
        }
        let h01 = _mm256_hadd_epi32(d0, d1);
        let h23 = _mm256_hadd_epi32(d2, d3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let dots_i32 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        let pre = _mm_fmadd_ps(_mm_cvtepi32_ps(dots_i32), _mm_set1_ps(*alpha.add(j)), _mm_set1_ps(*b_scaled.add(j)));
        let mut act = _mm_min_ps(_mm_max_ps(pre, zero_f), max_pre);
        if use_relu2 {
            act = _mm_mul_ps(act, act);
        }
        let q = _mm_cvtps_epi32(act);
        h4_out[0][j] = _mm_cvtsi128_si32(q) as u8;
        h4_out[1][j] = _mm_extract_epi32(q, 1) as u8;
        h4_out[2][j] = _mm_extract_epi32(q, 2) as u8;
        h4_out[3][j] = _mm_extract_epi32(q, 3) as u8;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_u8_i8_160_heavy_4lines_avx2(
    w_q: *const u8,
    alpha: *const f32,
    b_scaled: *const f32,
    x4: &[&[u8; IN_DIM_V5]; 4],
    h4_out: &mut [[u8; H_HEAVY_TOTAL_V5]; 4],
    out_off: usize,
    out_dim: usize,
    use_relu2: bool,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let zero_f = _mm_setzero_ps();
    let max_pre = _mm_set1_ps(if use_relu2 { RELU2_MAX_PRE } else { 128.0f32 });

    for j in 0..out_dim {
        let wp = w_q.add(j * IN_DIM_V5);
        let mut d0 = _mm256_setzero_si256();
        let mut d1 = _mm256_setzero_si256();
        let mut d2 = _mm256_setzero_si256();
        let mut d3 = _mm256_setzero_si256();
        for c in 0..5usize {
            let off = c << 5;
            let wv = _mm256_loadu_si256(wp.add(off) as *const __m256i);
            let x0 = _mm256_loadu_si256(x4[0].as_ptr().add(off) as *const __m256i);
            let x1 = _mm256_loadu_si256(x4[1].as_ptr().add(off) as *const __m256i);
            let x2 = _mm256_loadu_si256(x4[2].as_ptr().add(off) as *const __m256i);
            let x3 = _mm256_loadu_si256(x4[3].as_ptr().add(off) as *const __m256i);
            d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, wv), ones));
            d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, wv), ones));
            d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, wv), ones));
            d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, wv), ones));
        }
        let h01 = _mm256_hadd_epi32(d0, d1);
        let h23 = _mm256_hadd_epi32(d2, d3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let dots_i32 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        let pre = _mm_fmadd_ps(_mm_cvtepi32_ps(dots_i32), _mm_set1_ps(*alpha.add(j)), _mm_set1_ps(*b_scaled.add(j)));
        let mut act = _mm_min_ps(_mm_max_ps(pre, zero_f), max_pre);
        if use_relu2 {
            act = _mm_mul_ps(act, act);
        }
        let q = _mm_cvtps_epi32(act);
        h4_out[0][out_off + j] = _mm_cvtsi128_si32(q) as u8;
        h4_out[1][out_off + j] = _mm_extract_epi32(q, 1) as u8;
        h4_out[2][out_off + j] = _mm_extract_epi32(q, 2) as u8;
        h4_out[3][out_off + j] = _mm_extract_epi32(q, 3) as u8;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn proj_u8_i8_32x32_4lines_avx2(
    wp_q: *const u8,
    sp: *const f32,
    bp: *const f32,
    h4: &[[u8; 32]; 4],
    u4_out: &mut [[f32; 32]],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let h0 = _mm256_loadu_si256(h4[0].as_ptr() as *const __m256i);
    let h1 = _mm256_loadu_si256(h4[1].as_ptr() as *const __m256i);
    let h2 = _mm256_loadu_si256(h4[2].as_ptr() as *const __m256i);
    let h3 = _mm256_loadu_si256(h4[3].as_ptr() as *const __m256i);

    for r in 0..32usize {
        let wv = _mm256_loadu_si256(wp_q.add(r << 5) as *const __m256i);
        let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, wv), ones);
        let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1, wv), ones);
        let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(h2, wv), ones);
        let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(h3, wv), ones);
        let h01 = _mm256_hadd_epi32(d0, d1);
        let h23 = _mm256_hadd_epi32(d2, d3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let dots_i32 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        let val = _mm_fmadd_ps(_mm_cvtepi32_ps(dots_i32), _mm_set1_ps(*sp.add(r)), _mm_set1_ps(*bp.add(r)));
        u4_out[0][r] = _mm_cvtss_f32(val);
        u4_out[1][r] = f32::from_bits(_mm_extract_ps(val, 1) as u32);
        u4_out[2][r] = f32::from_bits(_mm_extract_ps(val, 2) as u32);
        u4_out[3][r] = f32::from_bits(_mm_extract_ps(val, 3) as u32);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn proj_u8_i8_32x256_4lines_avx2(
    wp_q: *const u8,
    sp: *const f32,
    bp: *const f32,
    h4: &[[u8; H_HEAVY_TOTAL_V5]; 4],
    du4_out: &mut [[f32; 32]; 4],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    for r in 0..32usize {
        let wp = wp_q.add(r << 8);
        let mut d0 = _mm256_setzero_si256();
        let mut d1 = _mm256_setzero_si256();
        let mut d2 = _mm256_setzero_si256();
        let mut d3 = _mm256_setzero_si256();
        for c in 0..8usize {
            let off = c << 5;
            let wv = _mm256_loadu_si256(wp.add(off) as *const __m256i);
            let x0 = _mm256_loadu_si256(h4[0].as_ptr().add(off) as *const __m256i);
            let x1 = _mm256_loadu_si256(h4[1].as_ptr().add(off) as *const __m256i);
            let x2 = _mm256_loadu_si256(h4[2].as_ptr().add(off) as *const __m256i);
            let x3 = _mm256_loadu_si256(h4[3].as_ptr().add(off) as *const __m256i);
            d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, wv), ones));
            d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, wv), ones));
            d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, wv), ones));
            d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, wv), ones));
        }
        let h01 = _mm256_hadd_epi32(d0, d1);
        let h23 = _mm256_hadd_epi32(d2, d3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let dots_i32 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        let val = _mm_fmadd_ps(_mm_cvtepi32_ps(dots_i32), _mm_set1_ps(*sp.add(r)), _mm_set1_ps(*bp.add(r)));
        du4_out[0][r] = _mm_cvtss_f32(val);
        du4_out[1][r] = f32::from_bits(_mm_extract_ps(val, 1) as u32);
        du4_out[2][r] = f32::from_bits(_mm_extract_ps(val, 2) as u32);
        du4_out[3][r] = f32::from_bits(_mm_extract_ps(val, 3) as u32);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_seq_vision_avx2(
    v5: &ParmV5Slices,
    u_all: &[[f32; 32]],
    z_fast: &[f32],
    cid: usize,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    use std::arch::x86_64::*;

    let n = u_all.len();
    let zero = _mm256_setzero_ps();

    #[inline(always)]
    unsafe fn ld4(p: *const f32) -> (__m256, __m256, __m256, __m256) {
        (
            _mm256_loadu_ps(p),
            _mm256_loadu_ps(p.add(8)),
            _mm256_loadu_ps(p.add(16)),
            _mm256_loadu_ps(p.add(24)),
        )
    }
    #[inline(always)]
    unsafe fn st4(p: *mut f32, a: __m256, b: __m256, c: __m256, d: __m256) {
        _mm256_storeu_ps(p, a);
        _mm256_storeu_ps(p.add(8), b);
        _mm256_storeu_ps(p.add(16), c);
        _mm256_storeu_ps(p.add(24), d);
    }

    let c1k_p = (v5.conv1_k.as_ptr() as *const f32).add(cid * 5 * 32);
    let c1b_p = (v5.conv1_b.as_ptr() as *const f32).add(cid * 32);
    let (b1_0, b1_1, b1_2, b1_3) = ld4(c1b_p);
    let mut c1 = vec![[0.0f32; 32]; n];
    const S1: [isize; 5] = [-2, -1, 0, 1, 2];
    for t in 0..n {
        let (mut a0, mut a1, mut a2, mut a3) = (b1_0, b1_1, b1_2, b1_3);
        for (m, &sh) in S1.iter().enumerate() {
            let si = t as isize + sh;
            if si >= 0 && (si as usize) < n {
                let (u0, u1, u2, u3) = ld4(u_all.get_unchecked(si as usize).as_ptr());
                let (k0, k1, k2, k3) = ld4(c1k_p.add(m * 32));
                a0 = _mm256_fmadd_ps(u0, k0, a0);
                a1 = _mm256_fmadd_ps(u1, k1, a1);
                a2 = _mm256_fmadd_ps(u2, k2, a2);
                a3 = _mm256_fmadd_ps(u3, k3, a3);
            }
        }
        st4(
            c1.get_unchecked_mut(t).as_mut_ptr(),
            _mm256_max_ps(a0, zero),
            _mm256_max_ps(a1, zero),
            _mm256_max_ps(a2, zero),
            _mm256_max_ps(a3, zero),
        );
    }

    let c2k_p = (v5.conv2_k.as_ptr() as *const f32).add(cid * 5 * 32);
    let c2b_p = (v5.conv2_b.as_ptr() as *const f32).add(cid * 32);
    let (b2_0, b2_1, b2_2, b2_3) = ld4(c2b_p);
    let mut c2 = vec![[0.0f32; 32]; n];
    const S2: [isize; 5] = [-4, -2, 0, 2, 4];
    for t in 0..n {
        let (mut a0, mut a1, mut a2, mut a3) = (b2_0, b2_1, b2_2, b2_3);
        for (m, &sh) in S2.iter().enumerate() {
            let si = t as isize + sh;
            if si >= 0 && (si as usize) < n {
                let (u0, u1, u2, u3) = ld4(c1.get_unchecked(si as usize).as_ptr());
                let (k0, k1, k2, k3) = ld4(c2k_p.add(m * 32));
                a0 = _mm256_fmadd_ps(u0, k0, a0);
                a1 = _mm256_fmadd_ps(u1, k1, a1);
                a2 = _mm256_fmadd_ps(u2, k2, a2);
                a3 = _mm256_fmadd_ps(u3, k3, a3);
            }
        }
        st4(
            c2.get_unchecked_mut(t).as_mut_ptr(),
            _mm256_max_ps(a0, zero),
            _mm256_max_ps(a1, zero),
            _mm256_max_ps(a2, zero),
            _mm256_max_ps(a3, zero),
        );
    }

    let ssm_p = (v5.ssm_params.as_ptr() as *const f32).add(cid * 6 * 32);
    let (af0, af1, af2, af3) = ld4(ssm_p);
    let (bf0, bf1, bf2, bf3) = ld4(ssm_p.add(32));
    let (ab0, ab1, ab2, ab3) = ld4(ssm_p.add(64));
    let (bb0, bb1, bb2, bb3) = ld4(ssm_p.add(96));
    let (mf0, mf1, mf2, mf3) = ld4(ssm_p.add(128));
    let (mb0, mb1, mb2, mb3) = ld4(ssm_p.add(160));

    let mut s_out = vec![[0.0f32; 32]; n];
    let (mut h0, mut h1, mut h2, mut h3) = (zero, zero, zero, zero);
    let (mut sum0, mut sum1, mut sum2, mut sum3) = (zero, zero, zero, zero);
    let (mut sq0, mut sq1, mut sq2, mut sq3) = (zero, zero, zero, zero);
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let (mut mx0, mut mx1, mut mx2, mut mx3) = (ninf, ninf, ninf, ninf);

    for t in 0..n {
        let (u0, u1, u2, u3) = ld4(u_all.get_unchecked(t).as_ptr());
        sum0 = _mm256_add_ps(sum0, u0);
        sum1 = _mm256_add_ps(sum1, u1);
        sum2 = _mm256_add_ps(sum2, u2);
        sum3 = _mm256_add_ps(sum3, u3);
        mx0 = _mm256_max_ps(mx0, u0);
        mx1 = _mm256_max_ps(mx1, u1);
        mx2 = _mm256_max_ps(mx2, u2);
        mx3 = _mm256_max_ps(mx3, u3);
        sq0 = _mm256_fmadd_ps(u0, u0, sq0);
        sq1 = _mm256_fmadd_ps(u1, u1, sq1);
        sq2 = _mm256_fmadd_ps(u2, u2, sq2);
        sq3 = _mm256_fmadd_ps(u3, u3, sq3);

        h0 = _mm256_fmadd_ps(h0, af0, _mm256_mul_ps(u0, bf0));
        h1 = _mm256_fmadd_ps(h1, af1, _mm256_mul_ps(u1, bf1));
        h2 = _mm256_fmadd_ps(h2, af2, _mm256_mul_ps(u2, bf2));
        h3 = _mm256_max_ps(_mm256_mul_ps(h3, af3), _mm256_mul_ps(u3, bf3));
        st4(
            s_out.get_unchecked_mut(t).as_mut_ptr(),
            _mm256_mul_ps(h0, mf0),
            _mm256_mul_ps(h1, mf1),
            _mm256_mul_ps(h2, mf2),
            _mm256_mul_ps(h3, mf3),
        );
    }

    let (mut b0, mut b1, mut b2, mut b3) = (zero, zero, zero, zero);
    for t in (0..n).rev() {
        let (u0, u1, u2, u3) = ld4(u_all.get_unchecked(t).as_ptr());
        let (sf0, sf1, sf2, sf3) = ld4(s_out.get_unchecked(t).as_ptr());
        b0 = _mm256_fmadd_ps(b0, ab0, _mm256_mul_ps(u0, bb0));
        b1 = _mm256_fmadd_ps(b1, ab1, _mm256_mul_ps(u1, bb1));
        b2 = _mm256_fmadd_ps(b2, ab2, _mm256_mul_ps(u2, bb2));
        b3 = _mm256_max_ps(_mm256_mul_ps(b3, ab3), _mm256_mul_ps(u3, bb3));
        st4(
            s_out.get_unchecked_mut(t).as_mut_ptr(),
            _mm256_fmadd_ps(b0, mb0, sf0),
            _mm256_fmadd_ps(b1, mb1, sf1),
            _mm256_fmadd_ps(b2, mb2, sf2),
            _mm256_fmadd_ps(b3, mb3, sf3),
        );
    }

    let inv_nv = _mm256_set1_ps(1.0f32 / (n as f32));
    let eps = _mm256_set1_ps(1e-6f32);
    let mut g_doc = [0.0f32; 96];
    st4(
        g_doc.as_mut_ptr(),
        _mm256_mul_ps(sum0, inv_nv),
        _mm256_mul_ps(sum1, inv_nv),
        _mm256_mul_ps(sum2, inv_nv),
        _mm256_mul_ps(sum3, inv_nv),
    );
    st4(g_doc.as_mut_ptr().add(32), mx0, mx1, mx2, mx3);
    st4(
        g_doc.as_mut_ptr().add(64),
        _mm256_sqrt_ps(_mm256_fmadd_ps(sq0, inv_nv, eps)),
        _mm256_sqrt_ps(_mm256_fmadd_ps(sq1, inv_nv, eps)),
        _mm256_sqrt_ps(_mm256_fmadd_ps(sq2, inv_nv, eps)),
        _mm256_sqrt_ps(_mm256_fmadd_ps(sq3, inv_nv, eps)),
    );

    let fw_p = (v5.film_w.as_ptr() as *const f32).add(cid * 64 * 96);
    let fb_p = (v5.film_b.as_ptr() as *const f32).add(cid * 64);
    let mut gamma = [0.0f32; 32];
    let mut beta = [0.0f32; 32];
    let gp = g_doc.as_ptr();
    for r in 0..32usize {
        let mut ag = _mm256_setzero_ps();
        let mut ab = _mm256_setzero_ps();
        let rg = fw_p.add(r * 96);
        let rb = fw_p.add((32 + r) * 96);
        let mut k = 0usize;
        while k < 96 {
            let gv = _mm256_loadu_ps(gp.add(k));
            ag = _mm256_fmadd_ps(gv, _mm256_loadu_ps(rg.add(k)), ag);
            ab = _mm256_fmadd_ps(gv, _mm256_loadu_ps(rb.add(k)), ab);
            k += 8;
        }
        gamma[r] = 1.0 + (*fb_p.add(r) + hsum256_ps(ag)).clamp(-0.9, 2.0);
        beta[r] = *fb_p.add(32 + r) + hsum256_ps(ab);
    }

    let (gm0, gm1, gm2, gm3) = ld4(gamma.as_ptr());
    let (bt0, bt1, bt2, bt3) = ld4(beta.as_ptr());
    let sw_p = (v5.seq_head_w.as_ptr() as *const f32).add(cid * 4 * 32);
    let sb_p = (v5.seq_head_b.as_ptr() as *const f32).add(cid * 4);
    let (w0_0, w0_1, w0_2, w0_3) = ld4(sw_p);
    let (w1_0, w1_1, w1_2, w1_3) = ld4(sw_p.add(32));
    let (w2_0, w2_1, w2_2, w2_3) = ld4(sw_p.add(64));
    let (w3_0, w3_1, w3_2, w3_3) = ld4(sw_p.add(96));
    let sb0 = *sb_p;
    let sb1 = *sb_p.add(1);
    let sb2 = *sb_p.add(2);
    let sb3 = *sb_p.add(3);

    let mut seq_all = vec![[0.0f32; 4]; n];
    let mut z_nn = vec![0.0f32; n];
    for t in 0..n {
        let (u0, u1, u2, u3) = ld4(u_all.get_unchecked(t).as_ptr());
        let (d0, d1, d2, d3) = ld4(c2.get_unchecked(t).as_ptr());
        let (s0, s1, s2, s3) = ld4(s_out.get_unchecked(t).as_ptr());
        let y0 = _mm256_max_ps(_mm256_fmadd_ps(gm0, _mm256_add_ps(_mm256_add_ps(u0, d0), s0), bt0), zero);
        let y1 = _mm256_max_ps(_mm256_fmadd_ps(gm1, _mm256_add_ps(_mm256_add_ps(u1, d1), s1), bt1), zero);
        let y2 = _mm256_max_ps(_mm256_fmadd_ps(gm2, _mm256_add_ps(_mm256_add_ps(u2, d2), s2), bt2), zero);
        let y3 = _mm256_max_ps(_mm256_fmadd_ps(gm3, _mm256_add_ps(_mm256_add_ps(u3, d3), s3), bt3), zero);

        let o0 = sb0 + hsum256_ps(_mm256_fmadd_ps(y3, w0_3, _mm256_fmadd_ps(y2, w0_2, _mm256_fmadd_ps(y1, w0_1, _mm256_mul_ps(y0, w0_0)))));
        let o1 = sb1 + hsum256_ps(_mm256_fmadd_ps(y3, w1_3, _mm256_fmadd_ps(y2, w1_2, _mm256_fmadd_ps(y1, w1_1, _mm256_mul_ps(y0, w1_0)))));
        let o2 = sb2 + hsum256_ps(_mm256_fmadd_ps(y3, w2_3, _mm256_fmadd_ps(y2, w2_2, _mm256_fmadd_ps(y1, w2_1, _mm256_mul_ps(y0, w2_0)))));
        let o3 = sb3 + hsum256_ps(_mm256_fmadd_ps(y3, w3_3, _mm256_fmadd_ps(y2, w3_2, _mm256_fmadd_ps(y1, w3_1, _mm256_mul_ps(y0, w3_0)))));

        *seq_all.get_unchecked_mut(t) = [o0, o1, o2, o3];
        *z_nn.get_unchecked_mut(t) = *z_fast.get_unchecked(t) + o0;
    }

    (z_nn, seq_all)
}

#[inline(always)]
fn compute_top4_mean(z_nn: &[f32]) -> f32 {
    let n = z_nn.len();
    if n == 0 {
        return 0.0;
    }
    let mut top = [f32::NEG_INFINITY; 4];
    for &v in z_nn {
        if v > top[3] {
            top[3] = v;
            let mut k = 3;
            while k > 0 && top[k] > top[k - 1] {
                top.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    let cnt = n.min(4);
    let mut s = 0.0f32;
    for k in 0..cnt {
        s += top[k];
    }
    s / (cnt as f32)
}

#[inline(always)]
fn fill_tree_feat128_line(
    out: &mut [f32; N_TREE_FEATS_V5],
    dense: &[[f32; DENSE_DIM_V5]],
    catlex: &[[f32; CATLEX_DIM_V5]],
    z_fast: &[f32],
    z_nn: &[f32],
    seq_all: &[[f32; 4]],
    t: usize,
    doc_mean: f32,
    doc_std: f32,
    top4_mean: f32,
) {
    let n = z_nn.len();
    out[0..96].copy_from_slice(&dense[t]);
    out[96..112].copy_from_slice(&catlex[t]);
    out[112] = z_fast[t];
    let zt = z_nn[t];
    out[113] = zt;
    let zm2 = if t >= 2 { z_nn[t - 2] } else { doc_mean };
    let zm1 = if t >= 1 { z_nn[t - 1] } else { doc_mean };
    let zp1 = if t + 1 < n { z_nn[t + 1] } else { doc_mean };
    let zp2 = if t + 2 < n { z_nn[t + 2] } else { doc_mean };
    out[114] = zm2;
    out[115] = zm1;
    out[116] = zp1;
    out[117] = zp2;
    let wmax = zm2.max(zm1).max(zt).max(zp1).max(zp2);
    let wmean = 0.2 * (zm2 + zm1 + zt + zp1 + zp2);
    out[118] = wmax;
    out[119] = wmean;
    out[120] = zt - wmean;
    out[121] = doc_mean;
    out[122] = zt - doc_mean;
    out[123] = zt - top4_mean;
    out[124] = doc_std;
    out[125] = seq_all[t][1];
    out[126] = seq_all[t][2];
    out[127] = seq_all[t][3];
}

#[inline(always)]
pub(crate) fn for_each_tier_a_hash<F: FnMut(usize)>(
    line: &str,
    mask: usize,
    max_emits: usize,
    mut cb: F,
) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut emits = 0usize;
    let mut tok_count = 0usize;
    let mut prev_h: Option<u64> = None;
    let mut lower_buf = [0u8; 32];

    while i < n && tok_count < 24 && emits < max_emits {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &bytes[start..i];
            let ln = raw.len();
            let all_digits = raw.iter().all(|b| b.is_ascii_digit());
            if all_digits {
                let h = FNV_NUM;
                tok_count += 1;
                cb((h as usize) & mask);
                emits += 1;
                if let Some(ph) = prev_h {
                    if emits < max_emits {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        cb((bh as usize) & mask);
                        emits += 1;
                    }
                }
                prev_h = Some(h);
            } else if (2..=32).contains(&ln) {
                let mut has_us = false;
                let mut has_upper = false;
                for (k, &b) in raw.iter().enumerate() {
                    if b == b'_' {
                        has_us = true;
                    } else if b.is_ascii_uppercase() {
                        has_upper = true;
                    }
                    lower_buf[k] = TO_LOWER_LUT[b as usize];
                }
                let low = &lower_buf[..ln];
                let h = fnv1a64(low);
                tok_count += 1;
                cb((h as usize) & mask);
                emits += 1;
                if let Some(ph) = prev_h {
                    if emits < max_emits {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        cb((bh as usize) & mask);
                        emits += 1;
                    }
                }
                prev_h = Some(h);

                if (has_us || has_upper) && emits < max_emits {
                    let mut sub_start = 0usize;
                    let mut sub_emits = 0usize;
                    for k in 0..=ln {
                        if emits >= max_emits || sub_emits >= 3 {
                            break;
                        }
                        let is_boundary = k == ln
                            || raw[k] == b'_'
                            || (k > sub_start
                                && raw[k].is_ascii_uppercase()
                                && raw[k - 1].is_ascii_lowercase());
                        if is_boundary {
                            let slen = k - sub_start;
                            if slen >= 2 && slen < ln {
                                cb((fnv1a64_cont(FNV_S, &low[sub_start..k]) as usize) & mask);
                                emits += 1;
                                sub_emits += 1;
                            }
                            sub_start = if k < ln && raw[k] == b'_' { k + 1 } else { k };
                        }
                    }
                }

                if ln >= 5 {
                    if emits < max_emits {
                        cb((fnv1a64_cont(FNV_P, &low[..4]) as usize) & mask);
                        emits += 1;
                    }
                    if emits < max_emits {
                        cb((fnv1a64_cont(FNV_X, &low[ln - 4..ln]) as usize) & mask);
                        emits += 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

#[inline(always)]
pub(crate) fn for_each_tier_b_hash<F: FnMut(usize)>(
    code_trimmed: &str,
    mask: usize,
    max_emits: usize,
    mut cb: F,
) {
    let bytes = code_trimmed.as_bytes();
    let scan_n = bytes.len().min(160);
    let mut low = [0u8; 160];
    for k in 0..scan_n {
        low[k] = TO_LOWER_LUT[bytes[k] as usize];
    }

    let mut emits = 0usize;
    let tri_limit = scan_n.saturating_sub(2).min(12);
    for k in 0..tri_limit {
        if emits >= max_emits {
            break;
        }
        let tri = &low[k..k + 3];
        if tri != b"   " {
            cb((fnv1a64_cont(FNV_3, tri) as usize) & mask);
            emits += 1;
        }
    }

    let mut op_emits = 0usize;
    let mut i = 0usize;
    while i < scan_n && op_emits < 12 && emits < max_emits {
        let c = low[i];
        if c.is_ascii_alphanumeric() || c == b'_' || c <= 32 {
            i += 1;
        } else {
            let s = i;
            i += 1;
            while i < scan_n && (i - s) < 3 {
                let cc = low[i];
                if cc.is_ascii_alphanumeric() || cc == b'_' || cc <= 32 {
                    break;
                }
                i += 1;
            }
            cb((fnv1a64_cont(FNV_O, &low[s..i]) as usize) & mask);
            op_emits += 1;
            emits += 1;
        }
    }
}

#[inline(always)]
fn emit_v5_line_hashes(
    ha_line: &str,
    code_trimmed: &str,
    ha_out: &mut Vec<u16>,
    hb_out: &mut Vec<u16>,
) -> (u8, u8) {
    let bytes = ha_line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut emits_a = 0usize;
    let mut emits_b = 0usize;
    let mut tok_count = 0usize;
    let mut bi_count = 0usize;
    let mut prev_h: Option<u64> = None;
    let mut lower_buf = [0u8; 32];

    while i < n && tok_count < 24 && (emits_a < MAX_EMITS_A_V5 || bi_count < 10) {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &bytes[start..i];
            let ln = raw.len();
            if raw.iter().all(|b| b.is_ascii_digit()) {
                let h = FNV_NUM;
                tok_count += 1;
                if emits_a < MAX_EMITS_A_V5 {
                    ha_out.push((h as u16) & 0xFFFF);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V5 {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        hb_out.push((bh as u16) & 0xFFFF);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);
            } else if (2..=32).contains(&ln) {
                let mut has_us = false;
                let mut has_upper = false;
                for (k, &b) in raw.iter().enumerate() {
                    if b == b'_' {
                        has_us = true;
                    } else if b.is_ascii_uppercase() {
                        has_upper = true;
                    }
                    lower_buf[k] = TO_LOWER_LUT[b as usize];
                }
                let low = &lower_buf[..ln];
                let h = fnv1a64(low);
                tok_count += 1;
                if emits_a < MAX_EMITS_A_V5 {
                    ha_out.push((h as u16) & 0xFFFF);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V5 {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        hb_out.push((bh as u16) & 0xFFFF);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);

                if (has_us || has_upper) && emits_a < MAX_EMITS_A_V5 {
                    let mut sub_start = 0usize;
                    let mut sub_emits = 0usize;
                    for k in 0..=ln {
                        if emits_a >= MAX_EMITS_A_V5 || sub_emits >= 3 {
                            break;
                        }
                        let is_boundary = k == ln
                            || raw[k] == b'_'
                            || (k > sub_start
                                && raw[k].is_ascii_uppercase()
                                && raw[k - 1].is_ascii_lowercase());
                        if is_boundary {
                            let slen = k - sub_start;
                            if slen >= 2 && slen < ln {
                                ha_out.push((fnv1a64_cont(FNV_S, &low[sub_start..k]) as u16) & 0xFFFF);
                                emits_a += 1;
                                sub_emits += 1;
                            }
                            sub_start = if k < ln && raw[k] == b'_' { k + 1 } else { k };
                        }
                    }
                }
                if ln >= 5 {
                    if emits_a < MAX_EMITS_A_V5 {
                        ha_out.push((fnv1a64_cont(FNV_P, &low[..4]) as u16) & 0xFFFF);
                        emits_a += 1;
                    }
                    if emits_a < MAX_EMITS_A_V5 {
                        ha_out.push((fnv1a64_cont(FNV_X, &low[ln - 4..ln]) as u16) & 0xFFFF);
                        emits_a += 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    let tb = code_trimmed.as_bytes();
    let scan_n = tb.len().min(160);
    let mut low_t = [0u8; 160];
    for k in 0..scan_n {
        low_t[k] = TO_LOWER_LUT[tb[k] as usize];
    }
    let tri_limit = scan_n.saturating_sub(2).min(10);
    for k in 0..tri_limit {
        if emits_b >= MAX_EMITS_B_V5 {
            break;
        }
        let tri = &low_t[k..k + 3];
        if tri != b"   " {
            hb_out.push((fnv1a64_cont(FNV_3, tri) as u16) & 0xFFFF);
            emits_b += 1;
        }
    }
    let mut op_emits = 0usize;
    let mut j = 0usize;
    while j < scan_n && op_emits < 8 && emits_b < MAX_EMITS_B_V5 {
        let c = low_t[j];
        if c.is_ascii_alphanumeric() || c == b'_' || c <= 32 {
            j += 1;
        } else {
            let s = j;
            j += 1;
            while j < scan_n && (j - s) < 3 {
                let cc = low_t[j];
                if cc.is_ascii_alphanumeric() || cc == b'_' || cc <= 32 {
                    break;
                }
                j += 1;
            }
            hb_out.push((fnv1a64_cont(FNV_O, &low_t[s..j]) as u16) & 0xFFFF);
            op_emits += 1;
            emits_b += 1;
        }
    }
    (emits_a as u8, emits_b as u8)
}

fn emit_v5_path_hashes(path: &str, out: &mut Vec<u16>) -> u8 {
    if path.is_empty() || path == "<file>" {
        return 0;
    }
    let norm = normalize_file_key(path).to_ascii_lowercase();
    if norm.is_empty() {
        return 0;
    }
    let segs: Vec<&str> = norm.split('/').filter(|s| s.len() >= 2).collect();
    let start = segs.len().saturating_sub(6);
    let mut cnt = 0usize;
    for &seg in &segs[start..] {
        if cnt >= MAX_EMITS_PATH_V5 {
            break;
        }
        let bs = seg.as_bytes();
        let bl = bs.len().min(32);
        out.push((fnv1a64_cont(FNV_PSEG, &bs[..bl]) as u16) & 0x7FFF);
        cnt += 1;
        if let Some((stem, ext)) = seg.rsplit_once('.') {
            if stem.len() >= 2 && cnt < MAX_EMITS_PATH_V5 {
                let sb = stem.as_bytes();
                let sl = sb.len().min(32);
                out.push((fnv1a64_cont(FNV_PSEG, &sb[..sl]) as u16) & 0x7FFF);
                cnt += 1;
            }
            if (1..=10).contains(&ext.len()) && cnt < MAX_EMITS_PATH_V5 {
                out.push((fnv1a64_cont(FNV_PEXT, ext.as_bytes()) as u16) & 0x7FFF);
                cnt += 1;
            }
        }
    }
    cnt as u8
}

fn build_standalone_v5_doc(
    ha_lines: &[&str],
    trim_lines: &[&str],
    feats: &[[f32; DENSE_DIM_V4]],
) -> DocFeaturesV5 {
    let n = feats.len();
    let mut dense = vec![[0.0f32; DENSE_DIM_V5]; n];
    let mut ha_buckets = Vec::with_capacity(n * 16);
    let mut ha_spans = Vec::with_capacity(n);
    let mut hb_buckets = Vec::with_capacity(n * 16);
    let mut hb_spans = Vec::with_capacity(n);
    for i in 0..n {
        dense[i][..DENSE_DIM_V4].copy_from_slice(&feats[i]);
        let sa = ha_buckets.len() as u32;
        let sb = hb_buckets.len() as u32;
        let (ca, cb) = emit_v5_line_hashes(ha_lines[i], trim_lines[i], &mut ha_buckets, &mut hb_buckets);
        ha_spans.push((sa, ca));
        hb_spans.push((sb, cb));
    }
    DocFeaturesV5 {
        dense,
        focus_hits: Vec::new(),
        ha_buckets,
        ha_spans,
        hb_buckets,
        hb_spans,
        path_buckets: Vec::new(),
        path_spans: vec![(0, 0)],
        line_path_idx: vec![0; n],
    }
}

#[derive(Clone, Copy)]
struct FnvStream(u64);

impl FnvStream {
    #[inline(always)]
    fn new() -> Self {
        Self(FNV_OFFSET)
    }
    #[inline(always)]
    fn push(&mut self, b: u8) {
        self.0 ^= b as u64;
        self.0 = self.0.wrapping_mul(FNV_PRIME);
    }
    #[inline(always)]
    fn push_slice(&mut self, bs: &[u8]) {
        for &b in bs {
            self.push(b);
        }
    }
}

const fn build_tpl_digit_cont_lut() -> [bool; 256] {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = b.is_ascii_hexdigit()
            || matches!(b, b'.' | b':' | b'-' | b'/' | b'T' | b'Z' | b'+');
        i += 1;
    }
    t
}
static TPL_DIGIT_CONT_LUT: [bool; 256] = build_tpl_digit_cont_lut();

#[inline(always)]
fn line_template_hash_stream(b: &[u8], mut h: FnvStream) -> u64 {
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        let c = b[i];
        if c.is_ascii_digit() {
            i += 1;
            while i < n && TPL_DIGIT_CONT_LUT[b[i] as usize] {
                i += 1;
            }
            h.push(b'#');
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            i += 1;
            while i < n && WORD_BYTE_LUT[b[i] as usize] {
                i += 1;
            }
            let tok = &b[s..i];
            if tok.len() >= 12 && tok.iter().all(|x| x.is_ascii_hexdigit()) {
                h.push(b'*');
            } else {
                h.push_slice(tok);
            }
        } else if c == b' ' || c == b'\t' {
            i += 1;
            while i < n && (b[i] == b' ' || b[i] == b'\t') {
                i += 1;
            }
            h.push(b' ');
        } else {
            if c < 0x80 {
                h.push(c);
            } else {
                h.push(0xC0 | (c >> 6));
                h.push(0x80 | (c & 0x3F));
            }
            i += 1;
        }
    }
    h.0
}

#[inline(always)]
fn line_template_hash_v4(line: &str) -> u64 {
    let b = line.as_bytes();
    let n = b.len().min(200);
    line_template_hash_stream(&b[..n], FnvStream::new())
}

#[inline(always)]
fn line_template_hash_dual_after_arrow(line: &str, code_start: usize) -> (u64, u64) {
    let lb = line.as_bytes();
    let mut h6 = FnvStream(line_template_hash_stream(&lb[..code_start], FnvStream::new()));
    let mut h4 = FnvStream::new();
    let b = &lb[code_start..];
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        let c = b[i];
        if c.is_ascii_digit() {
            i += 1;
            while i < n && TPL_DIGIT_CONT_LUT[b[i] as usize] {
                i += 1;
            }
            h4.push(b'#');
            h6.push(b'#');
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            i += 1;
            while i < n && WORD_BYTE_LUT[b[i] as usize] {
                i += 1;
            }
            let tok = &b[s..i];
            if tok.len() >= 12 && tok.iter().all(|x| x.is_ascii_hexdigit()) {
                h4.push(b'*');
                h6.push(b'*');
            } else {
                h4.push_slice(tok);
                h6.push_slice(tok);
            }
        } else if c == b' ' || c == b'\t' {
            i += 1;
            while i < n && (b[i] == b' ' || b[i] == b'\t') {
                i += 1;
            }
            h4.push(b' ');
            h6.push(b' ');
        } else {
            if c < 0x80 {
                h4.push(c);
                h6.push(c);
            } else {
                let b0 = 0xC0 | (c >> 6);
                let b1 = 0x80 | (c & 0x3F);
                h4.push(b0);
                h4.push(b1);
                h6.push(b0);
                h6.push(b1);
            }
            i += 1;
        }
    }
    (h4.0, h6.0)
}

#[derive(Clone, Copy)]
struct UniTokSlot {
    slot: u32,
    len: u8,
    flags: u8,
}

#[inline(always)]
fn emit_v5_hashes_and_unigrams(
    code: &str,
    code_trimmed: &str,
    ha_out: &mut Vec<u16>,
    hb_out: &mut Vec<u16>,
    tok_map: &mut FlatSlotMap,
    tok_df: &mut Vec<u32>,
    tok_is_ns: &mut Vec<u8>,
    seen_gen: &mut Vec<u32>,
    gen_id: u32,
    uni_out: &mut [UniTokSlot; 24],
) -> (u8, u8, usize, u8) {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut emits_a = 0usize;
    let mut emits_b = 0usize;
    let mut tok_count = 0usize;
    let mut bi_count = 0usize;
    let mut max_ident_len = 0u8;
    let mut prev_h: Option<u64> = None;
    let mut lower_buf = [0u8; 32];

    while i < n && tok_count < 24 {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &bytes[start..i];
            let ln = raw.len();
            if raw.iter().all(|b| b.is_ascii_digit()) {
                let h = FNV_NUM;
                let (slot, is_new) = tok_map.get_or_insert(h);
                if is_new {
                    tok_df.push(0);
                    tok_is_ns.push(0);
                    seen_gen.push(0);
                }
                if seen_gen[slot as usize] != gen_id {
                    seen_gen[slot as usize] = gen_id;
                    tok_df[slot as usize] += 1;
                }
                uni_out[tok_count] = UniTokSlot {
                    slot,
                    len: ln.min(255) as u8,
                    flags: 1,
                };
                tok_count += 1;

                if emits_a < MAX_EMITS_A_V5 {
                    ha_out.push((h as u16) & 0xFFFF);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V5 {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        hb_out.push((bh as u16) & 0xFFFF);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);
            } else if (2..=32).contains(&ln) {
                let mut has_us = false;
                let mut has_upper = false;
                for (k, &b) in raw.iter().enumerate() {
                    if b == b'_' {
                        has_us = true;
                    } else if b.is_ascii_uppercase() {
                        has_upper = true;
                    }
                    lower_buf[k] = TO_LOWER_LUT[b as usize];
                }
                let low = &lower_buf[..ln];
                let h = fnv1a64(low);
                let (slot, is_new) = tok_map.get_or_insert(h);
                let is_ns = if is_new {
                    tok_df.push(0);
                    seen_gen.push(0);
                    let ns = match std::str::from_utf8(low) {
                        Ok(sw) => !is_hard_stopword(sw),
                        Err(_) => true,
                    };
                    let b_ns = if ns { 1u8 } else { 0u8 };
                    tok_is_ns.push(b_ns);
                    b_ns
                } else {
                    tok_is_ns[slot as usize]
                };
                if seen_gen[slot as usize] != gen_id {
                    seen_gen[slot as usize] = gen_id;
                    tok_df[slot as usize] += 1;
                }
                if is_ns != 0 && (ln as u8) > max_ident_len {
                    max_ident_len = ln as u8;
                }
                uni_out[tok_count] = UniTokSlot {
                    slot,
                    len: ln as u8,
                    flags: if is_ns != 0 { 2 } else { 0 },
                };
                tok_count += 1;

                if emits_a < MAX_EMITS_A_V5 {
                    ha_out.push((h as u16) & 0xFFFF);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V5 {
                        let bh = ph.wrapping_mul(0x9e3779b97f4a7c15) ^ h;
                        hb_out.push((bh as u16) & 0xFFFF);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);

                if (has_us || has_upper) && emits_a < MAX_EMITS_A_V5 {
                    let mut sub_start = 0usize;
                    let mut sub_emits = 0usize;
                    for k in 0..=ln {
                        if emits_a >= MAX_EMITS_A_V5 || sub_emits >= 3 {
                            break;
                        }
                        let is_boundary = k == ln
                            || raw[k] == b'_'
                            || (k > sub_start
                                && raw[k].is_ascii_uppercase()
                                && raw[k - 1].is_ascii_lowercase());
                        if is_boundary {
                            let slen = k - sub_start;
                            if slen >= 2 && slen < ln {
                                ha_out.push((fnv1a64_cont(FNV_S, &low[sub_start..k]) as u16) & 0xFFFF);
                                emits_a += 1;
                                sub_emits += 1;
                            }
                            sub_start = if k < ln && raw[k] == b'_' { k + 1 } else { k };
                        }
                    }
                }
                if ln >= 5 {
                    if emits_a < MAX_EMITS_A_V5 {
                        ha_out.push((fnv1a64_cont(FNV_P, &low[..4]) as u16) & 0xFFFF);
                        emits_a += 1;
                    }
                    if emits_a < MAX_EMITS_A_V5 {
                        ha_out.push((fnv1a64_cont(FNV_X, &low[ln - 4..ln]) as u16) & 0xFFFF);
                        emits_a += 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    let tb = code_trimmed.as_bytes();
    let scan_n = tb.len().min(160);
    let mut low_t = [0u8; 160];
    for k in 0..scan_n {
        low_t[k] = TO_LOWER_LUT[tb[k] as usize];
    }
    let tri_limit = scan_n.saturating_sub(2).min(10);
    for k in 0..tri_limit {
        if emits_b >= MAX_EMITS_B_V5 {
            break;
        }
        let tri = &low_t[k..k + 3];
        if tri != b"   " {
            hb_out.push((fnv1a64_cont(FNV_3, tri) as u16) & 0xFFFF);
            emits_b += 1;
        }
    }
    let mut op_emits = 0usize;
    let mut j = 0usize;
    while j < scan_n && op_emits < 8 && emits_b < MAX_EMITS_B_V5 {
        let c = low_t[j];
        if c.is_ascii_alphanumeric() || c == b'_' || c <= 32 {
            j += 1;
        } else {
            let s = j;
            j += 1;
            while j < scan_n && (j - s) < 3 {
                let cc = low_t[j];
                if cc.is_ascii_alphanumeric() || cc == b'_' || cc <= 32 {
                    break;
                }
                j += 1;
            }
            hb_out.push((fnv1a64_cont(FNV_O, &low_t[s..j]) as u16) & 0xFFFF);
            op_emits += 1;
            emits_b += 1;
        }
    }
    (emits_a as u8, emits_b as u8, tok_count, max_ident_len)
}

#[inline(always)]
fn collect_unigram_slots(
    line: &str,
    tok_map: &mut FlatSlotMap,
    tok_df: &mut Vec<u32>,
    tok_is_ns: &mut Vec<u8>,
    seen_gen: &mut Vec<u32>,
    gen_id: u32,
    out: &mut [UniTokSlot; 24],
) -> (usize, u8) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut cnt = 0usize;
    let mut max_ident_len = 0u8;
    let mut lower_buf = [0u8; 32];
    while i < n && cnt < 24 {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            let s = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &bytes[s..i];
            let ln = raw.len();
            if raw.iter().all(|b| b.is_ascii_digit()) {
                let (slot, is_new) = tok_map.get_or_insert(FNV_NUM);
                if is_new {
                    tok_df.push(0);
                    tok_is_ns.push(0);
                    seen_gen.push(0);
                }
                if seen_gen[slot as usize] != gen_id {
                    seen_gen[slot as usize] = gen_id;
                    tok_df[slot as usize] += 1;
                }
                out[cnt] = UniTokSlot {
                    slot,
                    len: ln.min(255) as u8,
                    flags: 1,
                };
                cnt += 1;
            } else if (2..=32).contains(&ln) {
                for (k, &b) in raw.iter().enumerate() {
                    lower_buf[k] = TO_LOWER_LUT[b as usize];
                }
                let low = &lower_buf[..ln];
                let h = fnv1a64(low);
                let (slot, is_new) = tok_map.get_or_insert(h);
                let is_ns = if is_new {
                    tok_df.push(0);
                    seen_gen.push(0);
                    let ns = match std::str::from_utf8(low) {
                        Ok(sw) => !is_hard_stopword(sw),
                        Err(_) => true,
                    };
                    let b_ns = if ns { 1u8 } else { 0u8 };
                    tok_is_ns.push(b_ns);
                    b_ns
                } else {
                    tok_is_ns[slot as usize]
                };
                if is_ns != 0 && (ln as u8) > max_ident_len {
                    max_ident_len = ln as u8;
                }
                if seen_gen[slot as usize] != gen_id {
                    seen_gen[slot as usize] = gen_id;
                    tok_df[slot as usize] += 1;
                }
                out[cnt] = UniTokSlot {
                    slot,
                    len: ln as u8,
                    flags: if is_ns != 0 { 2 } else { 0 },
                };
                cnt += 1;
            }
        } else {
            i += 1;
        }
    }
    (cnt, max_ident_len)
}

fn bidir_decay_4_into(seeds: &[[f32; 4]], decays: [f32; 4], out: &mut Vec<[f32; 4]>) {
    let n = seeds.len();
    out.resize(n, [0.0f32; 4]);
    let mut p = [0.0f32; 4];
    for i in 0..n {
        let s = seeds[i];
        for k in 0..4 {
            p[k] = s[k].max(p[k] * decays[k]);
            out[i][k] = p[k];
        }
    }
    p = [0.0f32; 4];
    for i in (0..n).rev() {
        let s = seeds[i];
        for k in 0..4 {
            p[k] = s[k].max(p[k] * decays[k]);
            if p[k] > out[i][k] {
                out[i][k] = p[k];
            }
        }
    }
}

fn bidir_decay_4(seeds: &[[f32; 4]], decays: [f32; 4]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(seeds.len());
    bidir_decay_4_into(seeds, decays, &mut out);
    out
}

pub fn extract_doc_features_v5(
    lines: &[&str],
    doc_focus: &DocFocus,
    qctx_focus: Option<&DocFocus>,
    category_id: u8,
    obs_path: Option<&str>,
) -> DocFeaturesV5 {
    let n = lines.len();
    if n == 0 {
        return DocFeaturesV5 {
            dense: Vec::new(),
            focus_hits: Vec::new(),
            ha_buckets: Vec::new(),
            ha_spans: Vec::new(),
            hb_buckets: Vec::new(),
            hb_spans: Vec::new(),
            path_buckets: Vec::new(),
            path_spans: Vec::new(),
            line_path_idx: Vec::new(),
        };
    }

    let cid = (category_id as usize).min(5);
    let allow_bare_colon = if cid == 0 { detect_colon_numbered(lines) } else { false };
    let same_focus = qctx_focus.map_or(false, |qf| std::ptr::eq(doc_focus, qf));

    let mut out = vec![[0.0f32; DENSE_DIM_V5]; n];
    let mut focus_hits = vec![LineFocusHit::default(); n];
    let mut qctx_unfilt = vec![0.0f32; n];
    let mut indents = vec![0usize; n];
    let mut lens = vec![0usize; n];
    let mut trimmed_lines: Vec<&str> = Vec::with_capacity(n);

    let mut lflags = vec![0u16; n];
    const F_DECL: u16 = 1 << 0;
    const F_COMM: u16 = 1 << 1;
    const F_BLANK: u16 = 1 << 2;
    const F_ERR: u16 = 1 << 3;
    const F_WARN: u16 = 1 << 4;
    const F_SUM: u16 = 1 << 5;
    const F_PASS: u16 = 1 << 6;
    const F_VEND: u16 = 1 << 7;
    const F_TDOC: u16 = 1 << 8;
    const F_CTRL: u16 = 1 << 9;
    const F_DHDR: u16 = 1 << 10;
    const F_DCHG: u16 = 1 << 11;
    const F_DCTX: u16 = 1 << 12;
    const F_RARE: u16 = 1 << 13;
    const F_EMPTY: u16 = 1 << 14;
    const F_DECL5: u16 = 1 << 15;

    let mut tpl_map = FlatSlotMap::with_expected(n.min(2048));
    let mut tpl_counts: Vec<(u32, u32)> = Vec::with_capacity(n.min(2048));
    let mut tpl_slot = vec![0u32; n];

    let obs_p_str = obs_path.unwrap_or("");
    let obs_p_score = match (qctx_focus, obs_path) {
        (Some(qf), Some(op)) if !op.is_empty() => qf.score_path(op),
        _ => 0.0,
    };
    let obs_path_is_test = obs_path.map_or(false, is_test_or_doc_path_v4);
    let obs_path_is_fixture = has_fixture_sub(obs_p_str);

    let mut line_pf_scores = vec![0.0f32; n];
    let mut parsed_fidx: Vec<u32> = Vec::with_capacity(n);
    let mut parsed_ln = vec![0u32; n];
    let mut file_idx: FastU64Map<u32> = FastU64Map::with_capacity_and_hasher(n.min(128), Default::default());

    let mut file_meta: Vec<(u32, f32, f32, &str, u64, u16)> = Vec::new();
    let mut last_fhash_td: (u64, bool) = (0, false);

    let mut path_buckets = Vec::with_capacity(64);
    let mut path_spans: Vec<(u32, u8)> = Vec::with_capacity(16);
    let obs_pcnt = emit_v5_path_hashes(obs_p_str, &mut path_buckets);
    path_spans.push((0, obs_pcnt));
    let mut line_path_idx = vec![0u16; n];
    let mut bare_path_map: FastU64Map<u16> = FastU64Map::default();

    let mut tok_map = FlatSlotMap::with_expected(n.min(2048));
    let mut tok_df: Vec<u32> = Vec::with_capacity(n.min(2048));
    let mut tok_is_ns: Vec<u8> = Vec::with_capacity(n.min(2048));
    let mut seen_gen: Vec<u32> = Vec::with_capacity(n.min(2048));
    let mut total_toks = 0usize;
    let mut flat_unis: Vec<UniTokSlot> = Vec::with_capacity(n * 8);
    let mut uni_spans: Vec<(u32, u8)> = Vec::with_capacity(n);
    let mut uni_tmp = [UniTokSlot { slot: 0, len: 0, flags: 0 }; 24];

    let mut ha_buckets = Vec::with_capacity(n * 16);
    let mut ha_spans: Vec<(u32, u8)> = Vec::with_capacity(n);
    let mut hb_buckets = Vec::with_capacity(n * 16);
    let mut hb_spans: Vec<(u32, u8)> = Vec::with_capacity(n);

    let mut in_diff = false;
    let mut in_ml_str = false;
    let mut any_raw_pos = false;
    let mut qctx_hit_lines = 0usize;
    let mut path_hit_lines = 0usize;
    let mut blank_lines = 0usize;
    let mut comment_lines = 0usize;
    let mut err_seed_lines = 0usize;
    let mut n_path_only = 0usize;
    let mut n_single_grep = 0usize;

    for (i, &line) in lines.iter().enumerate() {
        let pf = if line.as_bytes().contains(&b':') { parse_grep_line_v5_with_ln(line) } else { None };
        let gctx = if pf.is_none() && line.as_bytes().contains(&b'-') { parse_grep_ctx_v5(line) } else { None };
        let code = match cid {
            0 => {
                let (ln_num, c) = strip_line_prefix_ex(line, allow_bare_colon);
                if let Some(lnv) = ln_num {
                    parsed_ln[i] = lnv as u32;
                }
                c
            }
            1 => pf.map_or(line, |(_, _, c)| c),
            _ => line,
        };
        let t = code.trim();
        trimmed_lines.push(t);
        let ft = line.trim();
        let ha_line = if cid == 0 { code } else { line };

        let ha_st = ha_buckets.len() as u32;
        let hb_st = hb_buckets.len() as u32;
        let (ca, cb, cnt, max_il) = if ha_line.as_ptr() == code.as_ptr() && ha_line.len() == code.len() {
            emit_v5_hashes_and_unigrams(
                code,
                t,
                &mut ha_buckets,
                &mut hb_buckets,
                &mut tok_map,
                &mut tok_df,
                &mut tok_is_ns,
                &mut seen_gen,
                (i + 1) as u32,
                &mut uni_tmp,
            )
        } else {
            let (ca, cb) = emit_v5_line_hashes(ha_line, t, &mut ha_buckets, &mut hb_buckets);
            let (cnt, max_il) = collect_unigram_slots(
                code,
                &mut tok_map,
                &mut tok_df,
                &mut tok_is_ns,
                &mut seen_gen,
                (i + 1) as u32,
                &mut uni_tmp,
            );
            (ca, cb, cnt, max_il)
        };
        ha_spans.push((ha_st, ca));
        hb_spans.push((hb_st, cb));
        out[i][68] = ((max_il as f32) / 24.0).min(2.0);
        total_toks += cnt;
        let ustart = flat_unis.len() as u32;
        flat_unis.extend_from_slice(&uni_tmp[..cnt]);
        uni_spans.push((ustart, cnt as u8));

        let tlen = if t.is_ascii() { t.len() } else { t.chars().count() };
        lens[i] = tlen;
        indents[i] = code.bytes().take_while(|&b| b == b' ' || b == b'\t').count();

        let th = line_template_hash_v4(code);
        let (tslot, tnew) = tpl_map.get_or_insert(th);
        if tnew {
            tpl_counts.push((1, 0));
        } else {
            tpl_counts[tslot as usize].0 += 1;
        }
        tpl_slot[i] = tslot;

        let h = doc_focus.score_text(line);
        let mut fl = 0u16;
        if h.score > 0.0 {
            any_raw_pos = true;
        }
        if h.has_rare_exact_t3 || h.score >= 4.5 {
            fl |= F_RARE;
        }
        focus_hits[i] = h;

        let q_raw_hits;
        if same_focus {
            qctx_unfilt[i] = h.unfilt_score;
            q_raw_hits = h.raw_hits;
        } else if let Some(qf) = qctx_focus {
            let qh = qf.score_text(line);
            qctx_unfilt[i] = qh.unfilt_score;
            q_raw_hits = qh.raw_hits;
        } else {
            q_raw_hits = 0;
        }
        if q_raw_hits > 0 {
            qctx_hit_lines += 1;
        }

        let mut line_path_for_fix: &str = obs_p_str;
        let fidx = if let Some((fp, ln_g, _)) = pf {
            parsed_ln[i] = ln_g;
            let fh = fnv1a64(fp.as_bytes());
            let idx = match file_idx.get(&fh) {
                Some(&idx) => idx,
                None => {
                    let (psc, pidx) = if fp == "<file>" {
                        (obs_p_score, 0u16)
                    } else {
                        let p = qctx_focus.map_or(0.0, |qf| qf.score_path(fp));
                        let pi = path_spans.len() as u16;
                        let pst = path_buckets.len() as u32;
                        let pcnt = emit_v5_path_hashes(fp, &mut path_buckets);
                        path_spans.push((pst, pcnt));
                        (p, pi)
                    };
                    let idx = file_meta.len() as u32;
                    file_meta.push((0, 0.0, psc, fp, fh, pidx));
                    file_idx.insert(fh, idx);
                    idx
                }
            };
            let entry = &mut file_meta[idx as usize];
            entry.0 += 1;
            if qctx_unfilt[i] > entry.1 {
                entry.1 = qctx_unfilt[i];
            }
            line_pf_scores[i] = entry.2;
            line_path_idx[i] = entry.5;
            if fp == "<file>" {
                n_single_grep += 1;
            } else {
                line_path_for_fix = fp;
            }
            idx
        } else if let Some((fp_c, ln_c)) = gctx {
            out[i][92] = 1.0;
            if !fp_c.is_empty() {
                parsed_ln[i] = ln_c;
                let fh = fnv1a64(fp_c.as_bytes());
                let idx = match file_idx.get(&fh) {
                    Some(&idx) => idx,
                    None => {
                        let p = qctx_focus.map_or(0.0, |qf| qf.score_path(fp_c));
                        let pi = path_spans.len() as u16;
                        let pst = path_buckets.len() as u32;
                        let pcnt = emit_v5_path_hashes(fp_c, &mut path_buckets);
                        path_spans.push((pst, pcnt));
                        let idx = file_meta.len() as u32;
                        file_meta.push((0, 0.0, p, fp_c, fh, pi));
                        file_idx.insert(fh, idx);
                        idx
                    }
                };
                let entry = &mut file_meta[idx as usize];
                entry.0 += 1;
                if qctx_unfilt[i] > entry.1 {
                    entry.1 = qctx_unfilt[i];
                }
                line_pf_scores[i] = entry.2;
                line_path_idx[i] = entry.5;
                line_path_for_fix = fp_c;
                idx
            } else {
                line_pf_scores[i] = obs_p_score;
                u32::MAX
            }
        } else {
            line_pf_scores[i] = obs_p_score;
            if is_bare_file_path_line(ft) {
                n_path_only += 1;
                line_path_for_fix = ft;
                let fh = fnv1a64(ft.as_bytes());
                let pi = *bare_path_map.entry(fh).or_insert_with(|| {
                    let pi = path_spans.len() as u16;
                    let pst = path_buckets.len() as u32;
                    let pcnt = emit_v5_path_hashes(ft, &mut path_buckets);
                    path_spans.push((pst, pcnt));
                    pi
                });
                line_path_idx[i] = pi;
            }
            u32::MAX
        };
        if line_pf_scores[i] > 0.0 {
            path_hit_lines += 1;
        }
        parsed_fidx.push(fidx);

        out[i][56] = ((h.score.max(0.0) + 1.0).ln() * 0.5).min(2.0);
        out[i][57] = ((qctx_unfilt[i].max(0.0) + 1.0).ln() * 0.5).min(2.0);
        out[i][58] = (((h.unfilt_score - qctx_unfilt[i]).max(0.0) + 1.0).ln() * 0.5).min(2.0);
        out[i][59] = ((line_pf_scores[i].max(0.0) + 1.0).ln() * 0.5).min(2.0);

        let d4 = is_decl_prefix(t);
        if d4 {
            fl |= F_DECL;
        }
        if is_decl_v5(t, d4) {
            fl |= F_DECL5;
            out[i][62] = 1.0;
        }
        let comm = t.starts_with('#')
            || t.starts_with("//")
            || t.starts_with("/*")
            || t.starts_with('*')
            || t.starts_with("\"\"\"")
            || t.starts_with("'''");
        if comm {
            fl |= F_COMM;
            comment_lines += 1;
        }
        let empty = t.is_empty();
        if empty {
            fl |= F_EMPTY | F_BLANK;
            out[i][60] = 1.0;
            blank_lines += 1;
        } else {
            let has_alnum = t.bytes().any(|b| b.is_ascii_alphanumeric());
            if !has_alnum {
                fl |= F_BLANK;
                blank_lines += 1;
                if t.bytes().any(|b| matches!(b, b'}' | b']' | b')' | b' ' | b';' | b',')) {
                    out[i][61] = 1.0;
                }
            }
        }

        let mut lower_stack = [0u8; 256];
        let mut lower_heap = String::new();
        let low_str: &str = if ft.is_ascii() && ft.len() <= 256 {
            let fb = ft.as_bytes();
            for k in 0..fb.len() {
                lower_stack[k] = TO_LOWER_LUT[fb[k] as usize];
            }

            unsafe { std::str::from_utf8_unchecked(&lower_stack[..fb.len()]) }
        } else {
            lower_heap.clear();
            if ft.is_ascii() {
                lower_heap.push_str(ft);
                lower_heap.make_ascii_lowercase();
            } else {
                for ch in ft.chars() {
                    lower_heap.push(ch.to_ascii_lowercase());
                }
            }
            &lower_heap
        };
        let sigs = scan_v5_all_sigs(low_str, ft);
        if sigs.err {
            fl |= F_ERR;
        }
        if sigs.warn {
            fl |= F_WARN;
        }
        if sigs.sum {
            fl |= F_SUM;
        }
        if sigs.err || sigs.warn {
            err_seed_lines += 1;
        }
        if sigs.pass_noise {
            fl |= F_PASS;
        }
        if sigs.vendor {
            fl |= F_VEND;
        }
        if sigs.ctrl {
            fl |= F_CTRL;
        }
        if sigs.boiler_help {
            out[i][64] = 1.0;
        }
        if sigs.fixture || (line_path_for_fix.as_ptr() == obs_p_str.as_ptr() && obs_path_is_fixture) || (line_path_for_fix.as_ptr() != obs_p_str.as_ptr() && has_fixture_sub(line_path_for_fix)) {
            out[i][94] = 1.0;
        }
        if sigs.has_colon && has_path_lineno(ft, low_str) {
            out[i][65] = 1.0;
        } else if sigs.has_line_num {
            out[i][65] = 1.0;
        }
        if t.as_bytes().contains(&b'(') && (t.as_bytes().contains(&b')') || t.ends_with('(') || t.as_bytes().contains(&b',')) {
            out[i][66] = 1.0;
        }
        if sigs.has_quote {
            let mut tri_cnt = count_sub_bytes(t.as_bytes(), b"\"\"\"") + count_sub_bytes(t.as_bytes(), b"'''");
            if t.contains("r#\"") {
                tri_cnt += 1;
            }
            if t.contains("\"#") {
                tri_cnt += 1;
            }
            if (tri_cnt & 1) == 1 {
                in_ml_str = !in_ml_str;
                out[i][67] = 1.0;
            } else if in_ml_str {
                out[i][67] = 1.0;
            }
        } else if in_ml_str {
            out[i][67] = 1.0;
        }
        if ft.starts_with("-rw")
            || ft.starts_with("drw")
            || ft.starts_with("lrw")
            || ft.starts_with("-r-")
            || ft.starts_with("dr-")
            || ft.starts_with("total ")
        {
            out[i][93] = 1.0;
        }

        let td = if let Some((fpath, _, _)) = pf {
            let fh = file_meta[fidx as usize].4;
            if fh == last_fhash_td.0 && fh != 0 {
                last_fhash_td.1
            } else {
                let v = if line.starts_with(fpath)
                    && low_str.len() >= fpath.len()
                    && low_str.is_char_boundary(fpath.len())
                {
                    is_test_or_doc_path_lower(&low_str[..fpath.len()])
                } else {
                    is_test_or_doc_path_v4(fpath)
                };
                last_fhash_td = (fh, v);
                v
            }
        } else {
            obs_path_is_test || sigs.test_doc
        };
        if td {
            fl |= F_TDOC;
        }

        let is_dh = ft.starts_with("diff --git")
            || ft.starts_with("--- ")
            || ft.starts_with("+++ ")
            || ft.starts_with("@@");
        let is_dc = (line.starts_with('+') || line.starts_with('-'))
            && !ft.starts_with("---")
            && !ft.starts_with("+++");
        if is_dh {
            fl |= F_DHDR;
        }
        if is_dc {
            fl |= F_DCHG;
        }
        if ft.starts_with("diff --git ") || ft.starts_with("@@") {
            in_diff = true;
        } else if in_diff
            && !(line.starts_with(' ')
                || line.starts_with('+')
                || line.starts_with('-')
                || is_dh
                || ft.starts_with("index ")
                || ft.starts_with("new file")
                || ft.starts_with("deleted file")
                || ft.starts_with("rename ")
                || ft.is_empty())
        {
            in_diff = false;
        }
        if in_diff {
            if line.starts_with(' ') {
                fl |= F_DCTX;
            }
            if is_dc {
                out[i][63] = 1.0;
            }
        }
        lflags[i] = fl;
    }

    let mut file_focus_rank = vec![0.0f32; file_meta.len()];
    if !file_meta.is_empty() {
        let mut ranked: Vec<(f32, u32, &str, u64)> = Vec::with_capacity(file_meta.len());
        for (idx, &(cnt, max_q, pf_sc, fp, _, _)) in file_meta.iter().enumerate() {
            ranked.push((max_q + pf_sc, cnt, fp, idx as u64));
        }
        crate::session::heapsort_by(&mut ranked, |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(b.2))
        });
        for (rk, &(_, _, _, idx)) in ranked.iter().enumerate() {
            file_focus_rank[idx as usize] = 1.0 / (rk as f32 + 1.0);
        }
    }

    let log_n1 = ((n as f32) + 1.0).ln();
    let inv_log_n1 = if log_n1 > 1e-6 { 1.0 / log_n1 } else { 1.0 / 1e-6 };
    let max_hop_df = 3u32.max(((0.15f64 * n as f64) as usize) as u32);
    let mut idf_lut = [0.0f32; 64];
    if log_n1 > 0.0 {
        let nf1 = (n as f32) + 1.0;
        for df in 0..64 {
            idf_lut[df] = (nf1 / (df as f32 + 1.0)).ln() * inv_log_n1;
        }
    }
    let idf_of = |df: u32| -> f32 {
        if (df as usize) < 64 {
            idf_lut[df as usize]
        } else {
            (((n as f32) + 1.0) / (df as f32 + 1.0)).ln() * inv_log_n1
        }
    };

    let mut hop1_by_slot = vec![0.0f32; tok_df.len()];
    let mut has_hop1 = false;
    for i in 0..n {
        let seed_val = if any_raw_pos { focus_hits[i].score } else { qctx_unfilt[i] };
        if seed_val > 0.0 {
            let (us, uc) = uni_spans[i];
            for u in &flat_unis[us as usize..us as usize + uc as usize] {
                if (u.flags & 1) == 0 && (u.flags & 2) != 0 {
                    let df = tok_df[u.slot as usize];
                    if df >= 2 && df <= max_hop_df {
                        let idf_h = idf_of(df);
                        let ent = &mut hop1_by_slot[u.slot as usize];
                        if idf_h > *ent {
                            *ent = idf_h;
                            has_hop1 = true;
                        }
                    }
                }
            }
        }
    }

    let mut hop1_sc = vec![0.0f32; n];
    if has_hop1 {
        let mut cur_gen = (n as u32) + 10;
        for i in 0..n {
            let (us, uc) = uni_spans[i];
            if uc == 0 {
                continue;
            }
            cur_gen += 1;
            let mut s_h = 0.0f32;
            for u in &flat_unis[us as usize..us as usize + uc as usize] {
                if (u.flags & 1) == 0 {
                    let sl = u.slot as usize;
                    let w = hop1_by_slot[sl];
                    if w > 0.0 && seen_gen[sl] != cur_gen {
                        seen_gen[sl] = cur_gen;
                        s_h += w;
                    }
                }
            }
            hop1_sc[i] = s_h;
        }
    }

    let decay_f = (-0.35f32).exp();
    let decay_e = (-0.25f32).exp();
    let mut decay_seeds = vec![[0.0f32; 4]; n];
    for i in 0..n {
        let fl = lflags[i];
        decay_seeds[i] = [
            if (fl & F_RARE) != 0 || focus_hits[i].score >= 2.5 { 1.0 } else { 0.0 },
            if (fl & (F_ERR | F_WARN)) != 0 { 1.0 } else { 0.0 },
            if hop1_sc[i] >= 0.8 { 1.0 } else { 0.0 },
            if (fl & F_SUM) != 0 { 1.0 } else { 0.0 },
        ];
    }
    let prox4 = bidir_decay_4(&decay_seeds, [decay_f, decay_e, decay_f, decay_e]);

    let inv_n = 1.0 / (n as f32);
    let doc_len_log = (log_n1 / 8.0).min(1.5);
    let doc_qctx_hit_rate = (qctx_hit_lines as f32) * inv_n;
    let doc_path_hit_rate = (path_hit_lines as f32) * inv_n;
    let doc_blank_ratio = (blank_lines as f32) * inv_n;
    let doc_comm_ratio = (comment_lines as f32) * inv_n;
    let doc_err_ratio = (err_seed_lines as f32) * inv_n;
    let doc_uniq_tok_ratio = (tok_df.len() as f32) / (total_toks.max(1) as f32);
    let doc_uniq_tpl_ratio = (tpl_counts.len() as f32) * inv_n;
    let qctx_rich_cnt = qctx_focus.map_or(0, |qf| qf.richness_count());
    let qctx_richness = (((1.0 + qctx_rich_cnt as f32).ln()) / 4.0).min(1.5);
    let doc_ctx_rate = if cid == 1 {
        doc_path_hit_rate
    } else if cid >= 2 {
        doc_err_ratio
    } else {
        doc_comm_ratio
    };

    let mut file_ranks = vec![0u32; file_meta.len()];
    let mut last_decl: isize = -1;
    let mut cur_gen = (n as u32) * 2 + 20;

    for i in 0..n {
        let fl = lflags[i];
        if (fl & F_DECL) != 0 {
            last_decl = i as isize;
        }
        let decl_p = if last_decl >= 0 {
            (1.0 - (i as isize - last_decl) as f32 / 7.0).max(0.0)
        } else {
            0.0
        };
        let t = trimmed_lines[i];
        let ln = lens[i];
        let f = &mut out[i];

        let ent = &mut tpl_counts[tpl_slot[i] as usize];
        ent.1 += 1;
        let (tc_total, occ) = (ent.0, ent.1);

        f[0] = (focus_hits[i].score / 4.0).min(2.0);
        f[1] = if i < 5 || i + 8 >= n { 1.0 } else { 0.0 };
        f[2] = doc_uniq_tok_ratio;
        f[3] = if (fl & F_DECL) != 0 { 1.0 } else { 0.0 };
        f[4] = if (fl & F_BLANK) != 0 { 1.0 } else { 0.0 };
        f[5] = if (fl & F_COMM) != 0 { 1.0 } else { 0.0 };
        f[6] = if (fl & F_PASS) != 0 { 1.0 } else { 0.0 };
        f[7] = (ln as f32 / 120.0).min(2.0);
        f[8] = ((tc_total as f32) * inv_n).min(1.0);
        f[9] = doc_uniq_tpl_ratio;
        f[10] = doc_blank_ratio;
        f[11] = if (fl & F_VEND) != 0 { 1.0 } else { 0.0 };
        f[12] = (indents[i] as f32 / 16.0).min(1.5);
        f[13] = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
        if ln > 0 {
            let mut digits = 0usize;
            let mut uppers = 0usize;
            let mut has_call_assign = false;
            let tb = t.as_bytes();
            let mut prev_b = 0u8;
            for &b in tb {
                if b.is_ascii_digit() {
                    digits += 1;
                } else if b.is_ascii_uppercase() {
                    uppers += 1;
                } else if b == b'(' || b == b'=' || (b == b'>' && prev_b == b'-') {
                    has_call_assign = true;
                }
                prev_b = b;
            }
            f[14] = digits as f32 / ln as f32;
            f[15] = uppers as f32 / ln as f32;
            f[16] = if has_call_assign { 1.0 } else { 0.0 };
        }
        f[17] = if t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("use ")
            || t.starts_with("#include")
            || t.starts_with("require(")
        {
            1.0
        } else {
            0.0
        };
        f[18 + cid] = 1.0;

        let (us, uc) = uni_spans[i];
        let cnt = uc as usize;
        let mut mean_idf = 0.0f32;
        let mut max_idf = 0.0f32;
        let mut code_sum_idf = 0.0f32;
        let mut sum_ident_len = 0usize;
        if cnt > 0 && log_n1 > 0.0 {
            cur_gen += 1;
            let mut sum_idf_all = 0.0f32;
            for u in &flat_unis[us as usize..us as usize + cnt] {
                let sl = u.slot as usize;
                let idf = idf_of(tok_df[sl]);
                sum_idf_all += idf;
                if idf > max_idf {
                    max_idf = idf;
                }
                if (u.flags & 1) == 0 {
                    sum_ident_len += u.len as usize;
                }
                if seen_gen[sl] != cur_gen {
                    seen_gen[sl] = cur_gen;
                    code_sum_idf += idf;
                }
            }
            mean_idf = sum_idf_all / (cnt as f32);
        }

        let mut f_cnt_log = 0.0f32;
        let mut f_rank_inv = 0.0f32;
        let mut f_rk = 0.0f32;
        let fidx = parsed_fidx[i];
        let has_pf = if fidx != u32::MAX {
            let fi = fidx as usize;
            let f_cnt = file_meta[fi].0 as f32;
            file_ranks[fi] += 1;
            f_cnt_log = ((f_cnt + 1.0).ln() / 5.0).min(1.5);
            f_rank_inv = 1.0 / (file_ranks[fi] as f32);
            f_rk = file_focus_rank[fi];
            f[83] = f_cnt * inv_n;
            true
        } else {
            false
        };

        f[24] = (qctx_unfilt[i] / 4.0).min(2.0);
        f[25] = prox4[i][0];
        f[26] = if (fl & F_ERR) != 0 { 1.0 } else { 0.0 };
        f[27] = if (fl & F_WARN) != 0 { 1.0 } else { 0.0 };
        f[28] = if (fl & F_SUM) != 0 { 1.0 } else { 0.0 };
        f[29] = prox4[i][1];
        f[30] = decl_p;
        f[31] = if i > 0 {
            ((indents[i] as f32 - indents[i - 1] as f32) / 8.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        f[32] = (focus_hits[i].unfilt_score / 4.0).min(2.0);
        f[33] = if i > 0 && lens[i - 1] == 0 { 1.0 } else { 0.0 };
        f[34] = if i + 1 < n && lens[i + 1] == 0 { 1.0 } else { 0.0 };
        f[35] = mean_idf;
        f[36] = max_idf;
        f[37] = if occ == 1 { 1.0 } else if occ == 2 { 0.5 } else { 0.0 };
        f[38] = doc_len_log;
        f[39] = if (fl & F_TDOC) != 0 { 1.0 } else { 0.0 };
        f[40] = if (fl & F_DHDR) != 0 { 1.0 } else { 0.0 };
        f[41] = if (fl & F_DCHG) != 0 { 1.0 } else { 0.0 };
        f[42] = if (fl & F_DCTX) != 0 { 1.0 } else { 0.0 };
        f[43] = if (fl & F_DCHG) == 0
            && ((i > 0 && (lflags[i - 1] & F_DCHG) != 0) || (i + 1 < n && (lflags[i + 1] & F_DCHG) != 0))
        {
            1.0
        } else {
            0.0
        };
        f[44] = if (fl & F_CTRL) != 0 { 1.0 } else { 0.0 };
        f[45] = f_cnt_log;
        f[46] = f_rank_inv;
        let prev_ln = if i > 0 { lens[i - 1] } else { 0 };
        let next_ln = if i + 1 < n { lens[i + 1] } else { 0 };
        f[47] = ((prev_ln + next_ln) as f32 / 240.0).min(2.0);
        f[48] = if (fl & F_COMM) == 0 { (code_sum_idf / 6.0).min(2.0) } else { 0.0 };
        f[49] = (sum_ident_len as f32 / 60.0).min(2.0);
        f[50] = (line_pf_scores[i] / 4.0).min(2.0);
        f[51] = (hop1_sc[i] / 2.5).min(2.0);
        f[52] = doc_qctx_hit_rate;
        f[53] = doc_ctx_rate;
        f[54] = if has_pf { f_rk } else { prox4[i][2] };
        f[55] = qctx_richness;
        f[95] = prox4[i][3];
    }

    let mut sig_foc = vec![0.0f32; n];
    let mut cs = vec![0.0f64; n + 1];
    let (mut sum_f, mut sum_pf, mut sum_idf, mut sum_len) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let sf = out[i][56] + out[i][57] + 0.5 * out[i][58];
        sig_foc[i] = sf;
        cs[i + 1] = cs[i] + (sf as f64);
        sum_f += sf as f64;
        sum_pf += out[i][59] as f64;
        sum_idf += out[i][48] as f64;
        sum_len += lens[i] as f64;
    }
    let nf64 = n as f64;
    let (mf, mpf, midf, mlen) = (sum_f / nf64, sum_pf / nf64, sum_idf / nf64, sum_len / nf64);
    let (mut vf, mut vpf, mut vidf, mut vlen) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let df = sig_foc[i] as f64 - mf;
        let dp = out[i][59] as f64 - mpf;
        let di = out[i][48] as f64 - midf;
        let dl = lens[i] as f64 - mlen;
        vf += df * df;
        vpf += dp * dp;
        vidf += di * di;
        vlen += dl * dl;
    }
    let (sf_sd, spf_sd, sidf_sd, slen_sd) = (
        (vf / nf64).sqrt() as f32 + 1e-5,
        (vpf / nf64).sqrt() as f32 + 1e-5,
        (vidf / nf64).sqrt() as f32 + 1e-5,
        (vlen / nf64).sqrt() as f32 + 1e-5,
    );

    let subtype = ((n_path_only as f32) - (n_single_grep as f32)) * inv_n;
    for i in 0..n {
        if i > 0 {
            out[i][69] = sig_foc[i - 1];
            out[i][71] = out[i - 1][48];
        }
        if i + 1 < n {
            out[i][70] = sig_foc[i + 1];
            out[i][72] = out[i + 1][48];
            out[i][91] = ((indents[i + 1] as f32 - indents[i] as f32) / 8.0).clamp(-1.0, 1.0);
        }
        if i > 0 && i + 1 < n {
            out[i][78] = sig_foc[i - 1].min(sig_foc[i + 1]);
        }
        let lo3 = i.saturating_sub(3);
        let hi3 = (i + 4).min(n);
        out[i][73] = ((cs[hi3] - cs[lo3]) / ((hi3 - lo3) as f64)) as f32;
        let lo8 = i.saturating_sub(8);
        let hi8 = (i + 9).min(n);
        out[i][74] = ((cs[hi8] - cs[lo8]) / ((hi8 - lo8) as f64)) as f32;

        let mut r3m = 0.0f32;
        for j in lo3..hi3 {
            if sig_foc[j] > r3m {
                r3m = sig_foc[j];
            }
        }
        out[i][75] = r3m;

        out[i][79] = ((sig_foc[i] - mf as f32) / sf_sd).clamp(-3.0, 3.0) / 3.0;
        out[i][80] = ((out[i][59] - mpf as f32) / spf_sd).clamp(-3.0, 3.0) / 3.0;
        out[i][81] = ((out[i][48] - midf as f32) / sidf_sd).clamp(-3.0, 3.0) / 3.0;
        out[i][82] = ((lens[i] as f32 - mlen as f32) / slen_sd).clamp(-3.0, 3.0) / 3.0;

        if parsed_ln[i] > 0 {
            out[i][84] = (((parsed_ln[i] as f32) + 1.0).ln() / 10.0).min(1.5);
        }
        if i > 0 && parsed_fidx[i] != u32::MAX && parsed_fidx[i] == parsed_fidx[i - 1] {
            out[i][86] = 1.0;
            if parsed_ln[i] > 0 && parsed_ln[i] == parsed_ln[i - 1] + 1 {
                out[i][85] = 1.0;
            }
        }
        out[i][87] = subtype;
    }

    let mut bi = 0usize;
    while bi < n {
        if (lflags[bi] & F_EMPTY) != 0 {
            bi += 1;
            continue;
        }
        let mut bj = bi;
        let mut bmax = 0.0f32;
        let mut bsum = 0.0f32;
        while bj < n && (lflags[bj] & F_EMPTY) == 0 {
            let v = sig_foc[bj];
            if v > bmax {
                bmax = v;
            }
            bsum += v;
            bj += 1;
        }
        let blen = bj - bi;
        let bmean = bsum / (blen as f32);
        let blen_norm = (((blen as f32) + 1.0).ln() / 4.0).min(1.5);
        for k in bi..bj {
            out[k][76] = bmax;
            out[k][88] = blen_norm;
            out[k][89] = bmean;
        }
        bi = bj;
    }

    let mut stack: [(usize, f32, usize); 16] = [(0, 0.0, 0); 16];
    let mut sp = 0usize;
    for i in 0..n {
        let fl = lflags[i];
        if (fl & F_EMPTY) != 0 {
            if sp > 0 {
                let (_, dfoc, didx) = stack[sp - 1];
                out[i][77] = dfoc;
                out[i][90] = (-0.15f32 * ((i - didx) as f32)).exp();
            }
            continue;
        }
        let ind = indents[i];
        while sp > 0 && stack[sp - 1].0 >= ind {
            sp -= 1;
        }
        if (fl & F_DECL5) != 0 {
            if sp == 16 {
                stack.copy_within(1..16, 0);
                sp = 15;
            }
            stack[sp] = (ind, sig_foc[i], i);
            sp += 1;
            out[i][77] = sig_foc[i];
            out[i][90] = 1.0;
        } else if sp > 0 {
            let (_, dfoc, didx) = stack[sp - 1];
            out[i][77] = dfoc;
            out[i][90] = (-0.15f32 * ((i - didx) as f32)).exp();
        }
    }

    DocFeaturesV5 {
        dense: out,
        focus_hits,
        ha_buckets,
        ha_spans,
        hb_buckets,
        hb_spans,
        path_buckets,
        path_spans,
        line_path_idx,
    }
}

#[allow(dead_code)]
pub fn extract_doc_dense_features_v4(
    lines: &[&str],
    doc_focus: &DocFocus,
    qctx_focus: Option<&DocFocus>,
    category_id: u8,
    obs_path: Option<&str>,
) -> Vec<[f32; DENSE_DIM_V4]> {
    extract_doc_dense_features_v4_with_hits(lines, doc_focus, qctx_focus, category_id, obs_path).0
}

pub fn extract_doc_dense_features_v4_with_hits(
    lines: &[&str],
    doc_focus: &DocFocus,
    qctx_focus: Option<&DocFocus>,
    category_id: u8,
    obs_path: Option<&str>,
) -> (Vec<[f32; DENSE_DIM_V4]>, Vec<LineFocusHit>) {
    let mut doc = extract_doc_features_v5(lines, doc_focus, qctx_focus, category_id, obs_path);
    let n = doc.dense.len();
    let mut f56 = vec![[0.0f32; DENSE_DIM_V4]; n];
    for i in 0..n {
        f56[i].copy_from_slice(&doc.dense[i][..DENSE_DIM_V4]);
    }
    let hits = std::mem::take(&mut doc.focus_hits);
    let ptr = f56.as_ptr() as usize;
    let fp = f56_fingerprint(&f56);
    let cid = category_id.min(5);
    LAST_V5_DOC.with(|cell| {
        *cell.borrow_mut() = Some(CachedV5Doc {
            ptr,
            len: n,
            cid,
            fp,
            doc,
        });
    });
    (f56, hits)
}

pub fn category_str_to_id_v6(category: &str) -> u8 {
    match category.to_ascii_lowercase().as_str() {
        "file_read" | "file_read_code" => 0,
        "search" => 1,
        "test" => 2,
        "build" => 3,
        "git" => 4,
        "cmd_other" => 5,
        "prose_doc" | "prose_docs" => 6,
        "structured" | "structured_doc" | "structured_data" => 7,
        _ => 5,
    }
}

#[inline(always)]
pub fn dispatch_route_v6(raw_cid: u8, doc_shape: u8) -> usize {
    match raw_cid {
        1 | 2 | 3 | 4 | 6 | 7 => raw_cid as usize,
        _ => {
            if doc_shape == 4 {
                6
            } else if doc_shape == 3 {
                7
            } else {
                (raw_cid as usize).min(5)
            }
        }
    }
}

const fn build_word_byte_lut() -> [bool; 256] {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = b.is_ascii_alphanumeric() || b == b'_';
        i += 1;
    }
    t
}
static WORD_BYTE_LUT: [bool; 256] = build_word_byte_lut();

#[inline(always)]
fn is_word_byte_v6(c: u8) -> bool {
    WORD_BYTE_LUT[c as usize]
}

#[inline(always)]
fn is_qctx_tool_garbage(low: &str) -> bool {
    matches!(
        low,
        "toolcallid"
            | "tool_call_id"
            | "tooluseid"
            | "tool_use_id"
            | "fileoutputthresholdbytes"
            | "hasoutputredirect"
            | "timeout_behavior_background"
            | "timeoutbehavior"
            | "caseinsensitive"
            | "case_insensitive"
            | "multiline"
            | "file_path"
            | "filepath"
            | "output_mode"
            | "outputmode"
            | "head_limit"
            | "headlimit"
            | "subagent_type"
            | "run_in_background"
            | "dangerouslydisable"
            | "working_directory"
            | "workdir"
            | "cwd"
            | "stdout"
            | "stderr"
            | "exit_code"
            | "exitcode"
            | "returncode"
            | "max_output_tokens"
            | "max_lines"
            | "start_line"
            | "end_line"
            | "line_number"
            | "old_string"
            | "new_string"
            | "replace_all"
            | "content"
            | "pattern"
            | "glob"
            | "include"
            | "exclude"
            | "before_context"
            | "after_context"
            | "context_lines"
            | "command_timeout"
            | "timeout_ms"
            | "timeout_seconds"
            | "is_error"
            | "tool_result"
            | "tool_use"
            | "input_schema"
            | "parameters"
            | "required"
            | "properties"
            | "additionalproperties"
            | "assistant"
            | "user"
            | "system"
            | "function_call"
            | "arguments"
            | "call_id"
            | "true"
            | "false"
            | "null"
            | "none"
            | "undefined"
            | "object"
            | "string"
            | "number"
            | "boolean"
            | "array"
    )
}

#[inline(always)]
fn is_tool_id_str(low: &str) -> bool {
    let rest = if let Some(r) = low.strip_prefix("tool_") {
        r
    } else if let Some(r) = low.strip_prefix("call_") {
        r
    } else if let Some(r) = low.strip_prefix("toolu_") {
        r
    } else if let Some(r) = low.strip_prefix("msg_") {
        r
    } else if let Some(r) = low.strip_prefix("req_") {
        r
    } else if let Some(r) = low.strip_prefix("chatcmpl_") {
        r
    } else {
        return false;
    };
    rest.len() >= 4
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[inline(always)]
fn is_hex_long_str(s: &str) -> bool {
    s.len() >= 12 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[inline(always)]
fn is_bm25_stopword_bytes(low: &[u8]) -> bool {
    match low.len() {
        1 => low == b"a",
        2 => matches!(
            low,
            b"an" | b"as" | b"at" | b"be" | b"by" | b"in" | b"is" | b"it" | b"of" | b"on" | b"or" | b"to"
        ),
        3 => matches!(
            low,
            b"and" | b"are" | b"for" | b"how" | b"the" | b"was" | b"who" | b"why" | b"not" | b"all"
        ),
        4 => matches!(low, b"from" | b"that" | b"this" | b"what" | b"when" | b"with"),
        5 => matches!(low, b"where" | b"which"),
        _ => false,
    }
}

#[inline(always)]
fn is_vague_filler_bytes(low: &[u8]) -> bool {
    matches!(
        low,
        b"error"
            | b"errors"
            | b"warning"
            | b"warnings"
            | b"info"
            | b"debug"
            | b"trace"
            | b"fatal"
            | b"todo"
            | b"fixme"
            | b"note"
            | b"true"
            | b"false"
            | b"null"
            | b"none"
            | b"http"
            | b"https"
            | b"json"
            | b"yaml"
            | b"html"
            | b"utf8"
            | b"ascii"
            | b"index"
            | b"value"
            | b"values"
    )
}

pub fn clean_qctx_list_v6(qctx: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(qctx.len());
    let mut seen: FastU64Map<()> = FastU64Map::default();
    for &tok in qctx {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let low = t.to_ascii_lowercase();
        if is_qctx_tool_garbage(&low) || is_tool_id_str(&low) || is_hex_long_str(t) {
            continue;
        }
        let h = fnv1a64(low.as_bytes());
        if seen.insert(h, ()).is_none() {
            out.push(t.to_string());
        }
    }
    out
}

#[inline(always)]
fn for_each_split_ident_v6<F: FnMut(&[u8])>(raw: &[u8], mut cb: F) {
    let l = raw.len();
    let mut start = 0usize;
    let mut stack_buf = [0u8; 64];
    for k in 0..=l {
        let is_end = k == l;
        let is_us = !is_end && raw[k] == b'_';
        let mut split_here = is_end || is_us;
        if !split_here && k > start {
            let prev = raw[k - 1];
            let cur = raw[k];
            if prev.is_ascii_lowercase() && cur.is_ascii_uppercase() {
                split_here = true;
            } else if prev.is_ascii_uppercase()
                && cur.is_ascii_uppercase()
                && (k + 1 < l)
                && raw[k + 1].is_ascii_lowercase()
            {
                split_here = true;
            } else if (prev.is_ascii_digit() != cur.is_ascii_digit()) && prev != b'_' {
                split_here = true;
            }
        }
        if split_here {
            let slen = k - start;
            if slen >= 2 {
                if slen <= 64 {
                    for j in 0..slen {
                        stack_buf[j] = TO_LOWER_LUT[raw[start + j] as usize];
                    }
                    let seg = &stack_buf[..slen];
                    if !is_bm25_stopword_bytes(seg) {
                        cb(seg);
                    }
                } else {
                    let seg: Vec<u8> = raw[start..k].iter().map(|&b| TO_LOWER_LUT[b as usize]).collect();
                    if !is_bm25_stopword_bytes(&seg) {
                        cb(&seg);
                    }
                }
            }
            start = if is_us { k + 1 } else { k };
        }
    }
}

#[inline(always)]
fn is_exact_case_symbol_v6(raw: &[u8]) -> bool {
    let ln = raw.len();
    if ln < 5 {
        return false;
    }
    let has_lower = raw.iter().any(|b| b.is_ascii_lowercase());
    let has_upper_after0 = raw[1..].iter().any(|b| b.is_ascii_uppercase());
    if has_lower && has_upper_after0 {
        return true;
    }
    if ln >= 6 && raw.contains(&b'_') {
        return true;
    }
    if raw.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_') {
        let n_alpha = raw.iter().filter(|b| b.is_ascii_uppercase()).count();
        if n_alpha >= 2 {
            let mut buf = [0u8; 64];
            if ln <= 64 {
                for j in 0..ln {
                    buf[j] = TO_LOWER_LUT[raw[j] as usize];
                }
                let low = &buf[..ln];
                if !is_bm25_stopword_bytes(low) && !is_vague_filler_bytes(low) {
                    return true;
                }
            } else {
                let low: Vec<u8> = raw.iter().map(|&b| TO_LOWER_LUT[b as usize]).collect();
                if !is_bm25_stopword_bytes(&low) && !is_vague_filler_bytes(&low) {
                    return true;
                }
            }
        }
    }
    false
}

fn extract_basenames_and_path_dirs_v6(text: &str, b_out: &mut Vec<u64>, d_out: &mut Vec<u64>) {
    let tb = text.as_bytes();
    let mut has_bslash = false;
    let mut has_sep_or_dot = false;
    for &b in tb {
        if b == b'\\' {
            has_bslash = true;
            has_sep_or_dot = true;
        } else if b == b'/' || b == b'.' {
            has_sep_or_dot = true;
        }
    }
    if !has_sep_or_dot {
        return;
    }
    let norm_owned;
    let norm: &str = if has_bslash {
        norm_owned = text.replace('\\', "/");
        &norm_owned
    } else {
        text
    };
    let mut low_stack = [0u8; 256];
    let mut low_heap = String::new();
    let mut pair_stack = [0u8; 256];
    let mut pair_heap = String::new();
    for chunk in norm.split(|ch: char| {
        ch.is_whitespace()
            || matches!(
                ch,
                ',' | ';' | '\'' | '"' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '|' | '`'
            )
    }) {
        if chunk.is_empty() || !chunk.as_bytes().iter().any(|&b| b == b'/' || b == b'.') {
            continue;
        }
        let mut c = chunk.trim_matches(|ch| matches!(ch, ':' | '@' | '#' | '?' | '!'));
        if c.is_empty() {
            continue;
        }
        if let Some((left, right)) = c.split_once(':') {
            if right.chars().next().map_or(false, |ch| ch.is_numeric()) {
                c = left;
            }
        }
        let cb = c.as_bytes();
        let low: &str = if cb.len() <= 256 {
            for k in 0..cb.len() {
                low_stack[k] = TO_LOWER_LUT[cb[k] as usize];
            }
            unsafe { std::str::from_utf8_unchecked(&low_stack[..cb.len()]) }
        } else {
            low_heap.clear();
            low_heap.push_str(c);
            low_heap.make_ascii_lowercase();
            &low_heap
        };
        let last_seg: &str;
        if low.as_bytes().contains(&b'/') {
            let mut prev_seg: Option<&str> = None;
            let mut last = "";
            for s in low.split('/') {
                let slen = if s.is_ascii() { s.len() } else { s.chars().count() };
                if slen >= 2 {
                    if let Some(prev) = prev_seg {
                        let plen_bytes = prev.len() + 1 + s.len();
                        if prev.is_ascii() && s.is_ascii() && plen_bytes <= 256 {
                            if plen_bytes >= 5 {
                                pair_stack[..prev.len()].copy_from_slice(prev.as_bytes());
                                pair_stack[prev.len()] = b'/';
                                pair_stack[prev.len() + 1..plen_bytes].copy_from_slice(s.as_bytes());
                                d_out.push(fnv1a64(&pair_stack[..plen_bytes]));
                            }
                        } else {
                            pair_heap.clear();
                            pair_heap.push_str(prev);
                            pair_heap.push('/');
                            pair_heap.push_str(s);
                            let plen = if pair_heap.is_ascii() {
                                pair_heap.len()
                            } else {
                                pair_heap.chars().count()
                            };
                            if plen >= 5 {
                                d_out.push(fnv1a64(pair_heap.as_bytes()));
                            }
                        }
                    }
                    prev_seg = Some(s);
                    last = s;
                }
            }
            last_seg = last;
        } else {
            last_seg = low;
        }
        let ls_len = if last_seg.is_ascii() {
            last_seg.len()
        } else {
            last_seg.chars().count()
        };
        if ls_len >= 4 {
            if let Some((stem, ext)) = last_seg.rsplit_once('.') {
                if !stem.is_empty()
                    && (1..=5).contains(&ext.len())
                    && ext.is_ascii()
                    && ext.bytes().all(|b| b.is_ascii_alphanumeric())
                {
                    b_out.push(fnv1a64(last_seg.as_bytes()));
                }
            }
        }
    }
}

impl QuerySignalBagV6 {

    pub fn from_query_strs(full_q: &[&str]) -> Self {
        let mut bag = Self::default();
        let mut low_buf = [0u8; 48];
        let mut bh = Vec::with_capacity(8);
        let mut dh = Vec::with_capacity(8);
        for &q_str in full_q {
            if q_str.is_empty() {
                continue;
            }
            let qb = q_str.as_bytes();
            let qn = qb.len();
            let mut i = 0usize;
            while i < qn {
                if is_word_byte_v6(qb[i]) {
                    let s = i;
                    i += 1;
                    while i < qn && is_word_byte_v6(qb[i]) {
                        i += 1;
                    }
                    let raw = &qb[s..i];
                    let ln = raw.len();
                    if (2..=48).contains(&ln) {
                        for k in 0..ln {
                            low_buf[k] = TO_LOWER_LUT[raw[k] as usize];
                        }
                        let low = &low_buf[..ln];
                        if let Ok(low_s) = std::str::from_utf8(low) {
                            if is_qctx_tool_garbage(low_s) {
                                continue;
                            }
                        }
                        let h = fnv1a64(low);
                        if !is_bm25_stopword_bytes(low) {
                            if bag.bm25_q.len() < 64 {
                                bag.bm25_q.insert(h, ());
                            }
                            if bag.sub_q.len() < 96 {
                                bag.sub_q.insert(h, ());
                            }
                        }
                        for_each_split_ident_v6(raw, |sp| {
                            if bag.sub_q.len() < 96 {
                                bag.sub_q.insert(fnv1a64(sp), ());
                            }
                        });
                        if bag.exact_q.len() < 32 && is_exact_case_symbol_v6(raw) {
                            bag.exact_q.insert(fnv1a64(raw), ());
                        }
                    }
                } else {
                    i += 1;
                }
            }
            bh.clear();
            dh.clear();
            extract_basenames_and_path_dirs_v6(q_str, &mut bh, &mut dh);
            for &h in &bh {
                if bag.base_q.len() < 16 {
                    bag.base_q.insert(h, ());
                }
            }
            for &h in &dh {
                if bag.pdir_q.len() < 16 {
                    bag.pdir_q.insert(h, ());
                }
            }
        }
        bag
    }

    pub fn from_doc_focus(focus: &DocFocus, lines: &[&str]) -> Self {
        let mut bag = Self::default();
        if focus.is_empty() {
            return bag;
        }
        let mut low_buf = [0u8; 48];
        for &line in lines {
            if bag.bm25_q.len() >= 64 && bag.sub_q.len() >= 96 && bag.exact_q.len() >= 32 {
                break;
            }
            let offs = focus.find_match_byte_offsets(line, 16);
            if offs.is_empty() {
                continue;
            }
            let lb = line.as_bytes();
            for (s, e) in offs {
                if e > lb.len() || s >= e {
                    continue;
                }
                let raw = &lb[s..e];
                let ln = raw.len();
                if (2..=48).contains(&ln) {
                    for k in 0..ln {
                        low_buf[k] = TO_LOWER_LUT[raw[k] as usize];
                    }
                    let low = &low_buf[..ln];
                    if let Ok(low_s) = std::str::from_utf8(low) {
                        if is_qctx_tool_garbage(low_s) {
                            continue;
                        }
                    }
                    let h = fnv1a64(low);
                    if !is_bm25_stopword_bytes(low) {
                        if bag.bm25_q.len() < 64 {
                            bag.bm25_q.insert(h, ());
                        }
                        if bag.sub_q.len() < 96 {
                            bag.sub_q.insert(h, ());
                        }
                    }
                    for_each_split_ident_v6(raw, |sp| {
                        if bag.sub_q.len() < 96 {
                            bag.sub_q.insert(fnv1a64(sp), ());
                        }
                    });
                    if bag.exact_q.len() < 32 && is_exact_case_symbol_v6(raw) {
                        bag.exact_q.insert(fnv1a64(raw), ());
                    }
                }
            }
        }
        bag
    }
}

#[inline(always)]
fn detect_gutter_v6(line: &str, pf_is_some: bool, gctx_is_some: bool) -> (bool, bool) {
    let b = line.as_bytes();
    let n = b.len();
    let mut pos = 0usize;
    while pos < n && (b[pos] == b' ' || b[pos] == b'\t') {
        pos += 1;
    }
    let dstart = pos;
    while pos < n && b[pos].is_ascii_digit() {
        pos += 1;
    }
    let dlen = pos - dstart;
    let mut is_claude = false;
    let mut is_grep = pf_is_some || gctx_is_some;
    if (1..=7).contains(&dlen) && pos < n {
        if pos + 3 <= n && b[pos] == 0xE2 && b[pos + 1] == 0x86 && b[pos + 2] == 0x92 {
            is_claude = true;
        } else if b[pos] == b':' {
            let is_hms = dlen == 2
                && pos + 4 <= n
                && b[pos + 1].is_ascii_digit()
                && b[pos + 2].is_ascii_digit()
                && b[pos + 3] == b':';
            if !is_hms {
                is_grep = true;
            }
        } else if b[pos] == b'\t' || b[pos] == b'|' {
            is_grep = true;
        }
    }
    (is_claude, is_grep)
}

#[inline(always)]
fn is_ts_log_line_v6(ft: &str, low: &str) -> bool {
    let b = ft.as_bytes();
    if b.len() < 8 {
        return false;
    }
    let s = if b[0] == b'[' { &b[1..] } else { b };
    if !s.is_empty() && s[0].is_ascii_digit() {

        if s.len() >= 10
            && s[1].is_ascii_digit()
            && s[2].is_ascii_digit()
            && s[3].is_ascii_digit()
            && (s[4] == b'-' || s[4] == b'/')
            && s[5].is_ascii_digit()
            && s[6].is_ascii_digit()
            && (s[7] == b'-' || s[7] == b'/')
            && s[8].is_ascii_digit()
            && s[9].is_ascii_digit()
        {
            return true;
        }

        if s.len() >= 8
            && s[1].is_ascii_digit()
            && s[2] == b':'
            && s[3].is_ascii_digit()
            && s[4].is_ascii_digit()
            && s[5] == b':'
            && s[6].is_ascii_digit()
            && s[7].is_ascii_digit()
        {
            return true;
        }
        return false;
    }

    let lb = low.as_bytes();
    if lb.len() >= 15 && lb[3] == b' ' {
        let m4 = &lb[..4];
        if matches!(
            m4,
            b"jan "
                | b"feb "
                | b"mar "
                | b"apr "
                | b"may "
                | b"jun "
                | b"jul "
                | b"aug "
                | b"sep "
                | b"oct "
                | b"nov "
                | b"dec "
        ) {
            if low.is_ascii() {
                if lb[6..16.min(lb.len())].contains(&b':') {
                    return true;
                }
            } else if low.chars().skip(6).take(10).any(|c| c == ':') {
                return true;
            }
        }
    }
    false
}

#[inline(always)]
fn is_structured_line_v6(t: &str) -> bool {
    let b = t.as_bytes();
    let n = b.len();
    if n == 0 {
        return false;
    }
    let b0 = b[0];
    if n <= 2 && matches!(t, "{" | "}" | "[" | "]" | "}," | "],") {
        return true;
    }

    if b0 == b'"' {
        let mut chars = t[1..].chars();
        let mut clen = 0usize;
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '"' {
                closed = clen >= 1;
                break;
            }
            if ch == '\n' || clen >= 64 {
                break;
            }
            clen += 1;
        }
        if closed {
            for ch in chars {
                if ch == ':' {
                    return true;
                }
                if !ch.is_whitespace() {
                    break;
                }
            }
        }
    }

    if b0.is_ascii_alphabetic() || b0 == b'_' {
        let mut k = 1usize;
        let lim = n.min(42);
        while k < lim && (b[k].is_ascii_alphanumeric() || matches!(b[k], b'_' | b'.' | b'-')) {
            k += 1;
        }
        if k < n && b[k] == b':' {
            let excluded = t.starts_with("if:")
                || t.starts_with("else:")
                || t.starts_with("try:")
                || t.starts_with("finally:")
                || t.starts_with("default:")
                || t.starts_with("case:")
                || t.starts_with("http:")
                || t.starts_with("https:");
            if !excluded {
                return true;
            }
        }
    }

    let last_b = b[n - 1];
    if last_b != b';' && last_b != b'{' {
        let mut commas = 0usize;
        for &c in b {
            if c == b',' {
                commas += 1;
                if commas >= 2 {
                    break;
                }
            }
        }
        if commas >= 2 {
            let has_lparen_20 = if t.is_ascii() {
                b[..n.min(20)].contains(&b'(')
            } else {
                t.chars().take(20).any(|c| c == '(')
            };
            if !has_lparen_20 {
                return true;
            }
        }
    }

    if b0 == b'<' && b.contains(&b'>') {
        let mut chs = t.chars();
        let _ = chs.next();
        if let Some(c1) = chs.next() {
            if chs.next().is_some() && (c1.is_alphabetic() || c1 == '/') {
                return true;
            }
        }
    }
    false
}

#[inline(always)]
fn is_ctrl_guard_line_v6(t: &str) -> bool {
    let b = t.as_bytes();
    if b.len() < 3 {
        return false;
    }
    let c0 = TO_LOWER_LUT[b[0] as usize];
    if !matches!(c0, b'i' | b'e' | b'f' | b'w' | b's' | b'c' | b't' | b'm' | b'g' | b'd') {
        return false;
    }
    let n = b.len().min(10);
    let mut low = [0u8; 10];
    low[0] = c0;
    for i in 1..n {
        low[i] = TO_LOWER_LUT[b[i] as usize];
    }
    let s = &low[..n];
    match c0 {
        b'i' => s.starts_with(b"if ") || s.starts_with(b"if("),
        b'e' => {
            s.starts_with(b"else ")
                || s.starts_with(b"else:")
                || s.starts_with(b"else{")
                || s.starts_with(b"elif ")
                || s.starts_with(b"elif(")
                || s.starts_with(b"except ")
                || s.starts_with(b"except:")
        }
        b'f' => {
            s.starts_with(b"for ")
                || s.starts_with(b"for(")
                || s.starts_with(b"finally:")
                || s.starts_with(b"finally ")
                || s.starts_with(b"finally{")
        }
        b'w' => s.starts_with(b"while ") || s.starts_with(b"while(") || s.starts_with(b"with "),
        b's' => s.starts_with(b"switch ") || s.starts_with(b"switch("),
        b'c' => s.starts_with(b"case ") || s.starts_with(b"catch ") || s.starts_with(b"catch("),
        b't' => s.starts_with(b"try:") || s.starts_with(b"try ") || s.starts_with(b"try{"),
        b'm' => s.starts_with(b"match "),
        b'g' => s.starts_with(b"guard "),
        b'd' => s.starts_with(b"defer "),
        _ => false,
    }
}

#[inline(always)]
fn has_waste_path_sub(low: &str) -> bool {
    low.contains("__pycache__")
        || low.contains(".egg-info")
        || low.contains("yarn.lock")
        || low.contains("pnpm-lock.yaml")
        || low.contains(".ds_store")
}

const fn build_waste_char_class_lut() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = if b.is_ascii_digit() {
            1
        } else if b >= b'a' && b <= b'f' {
            2
        } else if b >= b'A' && b <= b'F' {
            4
        } else if b >= b'g' && b <= b'z' {
            8
        } else if b >= b'G' && b <= b'Z' {
            16
        } else if b == b'/' {
            32
        } else if b == b'+' || b == b'=' {
            64
        } else {
            0
        };
        i += 1;
    }
    t
}
static WASTE_CHAR_CLASS: [u8; 256] = build_waste_char_class_lut();

#[inline(always)]
fn is_waste_blob_only_v6(ft: &str) -> bool {
    let b = ft.as_bytes();
    let n = b.len();
    if n < 32 {
        return false;
    }
    let check_b64 = n >= 48;
    let mut hex_len = 0usize;
    let mut hex_mask = 0u8;
    let mut b64_len = 0usize;
    let mut b64_mask = 0u8;
    let mut b64_slashes = 0usize;
    let mut i = 0usize;
    while i < n {
        let cls = WASTE_CHAR_CLASS[b[i] as usize];
        if (cls & 0x07) != 0 {
            hex_len += 1;
            hex_mask |= cls;
        } else {
            if hex_len >= 32 && (hex_mask & 1) != 0 && (hex_mask & 6) != 0 {
                return true;
            }
            hex_len = 0;
            hex_mask = 0;
        }
        if check_b64 {
            if cls != 0 {
                b64_len += 1;
                b64_mask |= cls;
                if cls == 32 {
                    b64_slashes += 1;
                }
            } else {
                if b64_len >= 48
                    && b64_slashes <= 2
                    && (((b64_mask & 1) != 0 && (b64_mask & 0x0A) != 0 && (b64_mask & 0x14) != 0)
                        || b[i - 1] == b'=')
                {
                    return true;
                }
                b64_len = 0;
                b64_mask = 0;
                b64_slashes = 0;
            }
        }
        i += 1;
    }
    if hex_len >= 32 && (hex_mask & 1) != 0 && (hex_mask & 6) != 0 {
        return true;
    }
    if check_b64
        && b64_len >= 48
        && b64_slashes <= 2
        && (((b64_mask & 1) != 0 && (b64_mask & 0x0A) != 0 && (b64_mask & 0x14) != 0)
            || b[n - 1] == b'=')
    {
        return true;
    }
    false
}

fn nearest_inv_dist_v6_into(seeds: &[bool], dist: &mut Vec<i32>, out: &mut Vec<f32>) {
    let n = seeds.len();
    out.clear();
    out.resize(n, 0.0f32);
    dist.clear();
    dist.resize(n, 1_000_000_000i32);
    let mut any_seed = false;
    let mut last = -1_000_000_000i32;
    for i in 0..n {
        if seeds[i] {
            last = i as i32;
            any_seed = true;
        }
        if last >= 0 {
            dist[i] = (i as i32) - last;
        }
    }
    if !any_seed {
        return;
    }
    let mut nxt = 1_000_000_000i32;
    for i in (0..n).rev() {
        if seeds[i] {
            nxt = i as i32;
        }
        if nxt < 1_000_000_000 {
            let d = nxt - (i as i32);
            if d < dist[i] {
                dist[i] = d;
            }
        }
    }
    for i in 0..n {
        out[i] = (1.0f64 / (1.0f64 + (dist[i] as f64))) as f32;
    }
}

fn emit_v6_line_hashes(
    ha_line: &str,
    code_trimmed: &str,
    ha_out: &mut Vec<u32>,
    hs_out: &mut Vec<u32>,
    hb_out: &mut Vec<u32>,
) -> (u8, u8, u8) {
    let b = ha_line.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut emits_a = 0usize;
    let mut emits_s = 0usize;
    let mut emits_b = 0usize;
    let mut tok_count = 0usize;
    let mut sub_count = 0usize;
    let mut bi_count = 0usize;
    let mut prev_h: Option<u64> = None;
    let mut lower_buf = [0u8; 32];

    while i < n && tok_count < 24 && (emits_a < MAX_EMITS_A_V6 || sub_count < 12 || bi_count < 10) {
        if is_word_byte_v6(b[i]) {
            let s = i;
            i += 1;
            while i < n && is_word_byte_v6(b[i]) {
                i += 1;
            }
            let raw = &b[s..i];
            let ln = raw.len();
            if raw.iter().all(|x| x.is_ascii_digit()) {
                let h = FNV_NUM;
                tok_count += 1;
                if emits_a < MAX_EMITS_A_V6 {
                    ha_out.push((h as u32) & MASK_A_V6);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V6 {
                        let bh = ph.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
                        hb_out.push((bh as u32) & MASK_B_V6);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);
            } else if (2..=32).contains(&ln) {
                for k in 0..ln {
                    lower_buf[k] = TO_LOWER_LUT[raw[k] as usize];
                }
                let low = &lower_buf[..ln];
                let h = fnv1a64(low);
                tok_count += 1;
                if emits_a < MAX_EMITS_A_V6 {
                    ha_out.push((h as u32) & MASK_A_V6);
                    emits_a += 1;
                }
                if let Some(ph) = prev_h {
                    if bi_count < 10 && emits_b < MAX_EMITS_B_V6 {
                        let bh = ph.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
                        hb_out.push((bh as u32) & MASK_B_V6);
                        bi_count += 1;
                        emits_b += 1;
                    }
                }
                prev_h = Some(h);
                if sub_count < 12 && emits_s < MAX_EMITS_S_V6 {
                    for_each_split_ident_v6(raw, |sp| {
                        if sp.len() < ln && sub_count < 12 && emits_s < MAX_EMITS_S_V6 {
                            hs_out.push((fnv1a64_cont(FNV_S, sp) as u32) & MASK_S_V6);
                            sub_count += 1;
                            emits_s += 1;
                        }
                    });
                }
                if ln >= 5 {
                    if emits_a < MAX_EMITS_A_V6 {
                        ha_out.push((fnv1a64_cont(FNV_P, &low[..4]) as u32) & MASK_A_V6);
                        emits_a += 1;
                    }
                    if emits_a < MAX_EMITS_A_V6 {
                        ha_out.push((fnv1a64_cont(FNV_X, &low[ln - 4..ln]) as u32) & MASK_A_V6);
                        emits_a += 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    let tb = code_trimmed.as_bytes();
    let tn = tb.len().min(160);
    let mut low_t = [0u8; 160];
    for k in 0..tn {
        low_t[k] = TO_LOWER_LUT[tb[k] as usize];
    }
    let mut tri_emits = 0usize;
    for k in 0..tn.saturating_sub(2) {
        if tri_emits >= 12 || emits_s >= MAX_EMITS_S_V6 {
            break;
        }
        let tri = &low_t[k..k + 3];
        if tri != b"   " {
            hs_out.push((fnv1a64_cont(FNV_3, tri) as u32) & MASK_S_V6);
            tri_emits += 1;
            emits_s += 1;
        }
    }
    let mut op_emits = 0usize;
    let mut j = 0usize;
    while j < tn && op_emits < 8 && emits_b < MAX_EMITS_B_V6 {
        let c = low_t[j];
        if is_word_byte_v6(c) || c <= 32 {
            j += 1;
        } else {
            let s = j;
            j += 1;
            while j < tn && (j - s) < 3 {
                let cc = low_t[j];
                if is_word_byte_v6(cc) || cc <= 32 {
                    break;
                }
                j += 1;
            }
            hb_out.push((fnv1a64_cont(FNV_O, &low_t[s..j]) as u32) & MASK_B_V6);
            op_emits += 1;
            emits_b += 1;
        }
    }
    (emits_a as u8, emits_s as u8, emits_b as u8)
}

fn emit_v6_path_hashes(path: &str, cmd: &str, out: &mut Vec<u16>) -> u8 {
    let mut cnt = 0usize;
    if !path.is_empty() && path != "<file>" {
        let norm = normalize_file_key(path).to_ascii_lowercase();
        if !norm.is_empty() {
            let segs: Vec<&str> = norm.split('/').filter(|s| s.len() >= 2).collect();
            let start = segs.len().saturating_sub(6);
            for &seg in &segs[start..] {
                if cnt >= MAX_EMITS_PATH_V6 {
                    break;
                }
                let bs = seg.as_bytes();
                let bl = bs.len().min(32);
                out.push((fnv1a64_cont(FNV_PSEG, &bs[..bl]) as u16) & (MASK_PATH_V6 as u16));
                cnt += 1;
                if let Some((stem, ext)) = seg.rsplit_once('.') {
                    if stem.len() >= 2 && cnt < MAX_EMITS_PATH_V6 {
                        let sb = stem.as_bytes();
                        let sl = sb.len().min(32);
                        out.push((fnv1a64_cont(FNV_PSEG, &sb[..sl]) as u16) & (MASK_PATH_V6 as u16));
                        cnt += 1;
                    }
                    if (1..=10).contains(&ext.len()) && cnt < MAX_EMITS_PATH_V6 {
                        out.push((fnv1a64_cont(FNV_PEXT, ext.as_bytes()) as u16) & (MASK_PATH_V6 as u16));
                        cnt += 1;
                    }
                }
            }
        }
    }
    if !cmd.is_empty() && cnt < MAX_EMITS_PATH_V6 {
        let cb = cmd.as_bytes();
        let cn = cb.len().min(256);
        let mut i = 0usize;
        let mut cmd_emits = 0usize;
        let mut low_buf = [0u8; 24];
        while i < cn && cmd_emits < 6 && cnt < MAX_EMITS_PATH_V6 {
            if is_word_byte_v6(cb[i]) {
                let s = i;
                i += 1;
                while i < cn && is_word_byte_v6(cb[i]) {
                    i += 1;
                }
                let ln = i - s;
                if (2..=24).contains(&ln) {
                    for k in 0..ln {
                        low_buf[k] = TO_LOWER_LUT[cb[s + k] as usize];
                    }
                    out.push((fnv1a64_cont(FNV_CMD, &low_buf[..ln]) as u16) & (MASK_PATH_V6 as u16));
                    cmd_emits += 1;
                    cnt += 1;
                }
            } else {
                i += 1;
            }
        }
    }
    cnt as u8
}

struct Feat128Scratch {
    qctx_unfilt: Vec<f32>,
    indents: Vec<usize>,
    lens: Vec<usize>,
    lflags: Vec<u16>,
    is_err_or_warn_or_pl: Vec<bool>,
    is_real_diff: Vec<bool>,
    tpl_map: FlatSlotMap,
    tpl_counts: Vec<(u32, u32)>,
    tpl_slot_v4: Vec<u32>,
    v6_tpl_map: FlatSlotMap,
    v6_tpl_counts: Vec<u32>,
    v6_tpl_occ: Vec<u32>,
    line_pf_scores: Vec<f32>,
    line_pf_scores_v4: Vec<f32>,
    line_is_pf: Vec<bool>,
    parsed_fidx: Vec<u32>,
    parsed_ln: Vec<u32>,
    file_idx: FastU64Map<u32>,
    bare_path_map: FastU64Map<u16>,
    tok_map: FlatSlotMap,
    tok_df: Vec<u32>,
    tok_is_ns: Vec<u8>,
    seen_gen: Vec<u32>,
    flat_unis: Vec<UniTokSlot>,
    uni_spans: Vec<(u32, u8)>,
    whole_map: FlatSlotMap,
    whole_df: Vec<u32>,
    whole_in_q: Vec<u8>,
    whole_line_gen: Vec<u32>,
    whole_line_pos: Vec<u32>,
    flat_whole: Vec<(u32, u16)>,
    whole_off: Vec<u32>,
    line_whole_dl: Vec<f64>,
    sub_map: FlatSlotMap,
    sub_is_digits: Vec<u8>,
    sub_in_q: Vec<u8>,
    sub_line_gen: Vec<u32>,
    sub_line_pos: Vec<u32>,
    flat_sub: Vec<(u32, u16)>,
    line_sub_dl: Vec<f64>,
    hop1_by_slot: Vec<f32>,
    hop1_sc: Vec<f32>,
    decay_seeds: Vec<[f32; 4]>,
    prox4: Vec<[f32; 4]>,
    file_focus_rank: Vec<f32>,
    file_ranks: Vec<u32>,
    sig_foc: Vec<f32>,
    cs: Vec<f64>,
    bm25: Vec<f64>,
    sub_bm25: Vec<f64>,
    bm_comb: Vec<f64>,
    hop2_sum: Vec<f64>,
    top3_seeds: Vec<bool>,
    anchor_w: Vec<f64>,
    prox_dist: Vec<i32>,
    prox_top: Vec<f32>,
    prox_err: Vec<f32>,
    prox_diff: Vec<f32>,
    blk_max_bm: Vec<f32>,
    run_lens: Vec<u32>,
    bh_tmp: Vec<u64>,
    dh_tmp: Vec<u64>,
    lower_heap: String,
}

impl Default for Feat128Scratch {
    fn default() -> Self {
        Self {
            qctx_unfilt: Vec::new(),
            indents: Vec::new(),
            lens: Vec::new(),
            lflags: Vec::new(),
            is_err_or_warn_or_pl: Vec::new(),
            is_real_diff: Vec::new(),
            tpl_map: FlatSlotMap::new_empty(),
            tpl_counts: Vec::new(),
            tpl_slot_v4: Vec::new(),
            v6_tpl_map: FlatSlotMap::new_empty(),
            v6_tpl_counts: Vec::new(),
            v6_tpl_occ: Vec::new(),
            line_pf_scores: Vec::new(),
            line_pf_scores_v4: Vec::new(),
            line_is_pf: Vec::new(),
            parsed_fidx: Vec::new(),
            parsed_ln: Vec::new(),
            file_idx: FastU64Map::default(),
            bare_path_map: FastU64Map::default(),
            tok_map: FlatSlotMap::new_empty(),
            tok_df: Vec::new(),
            tok_is_ns: Vec::new(),
            seen_gen: Vec::new(),
            flat_unis: Vec::new(),
            uni_spans: Vec::new(),
            whole_map: FlatSlotMap::new_empty(),
            whole_df: Vec::new(),
            whole_in_q: Vec::new(),
            whole_line_gen: Vec::new(),
            whole_line_pos: Vec::new(),
            flat_whole: Vec::new(),
            whole_off: Vec::new(),
            line_whole_dl: Vec::new(),
            sub_map: FlatSlotMap::new_empty(),
            sub_is_digits: Vec::new(),
            sub_in_q: Vec::new(),
            sub_line_gen: Vec::new(),
            sub_line_pos: Vec::new(),
            flat_sub: Vec::new(),
            line_sub_dl: Vec::new(),
            hop1_by_slot: Vec::new(),
            hop1_sc: Vec::new(),
            decay_seeds: Vec::new(),
            prox4: Vec::new(),
            file_focus_rank: Vec::new(),
            file_ranks: Vec::new(),
            sig_foc: Vec::new(),
            cs: Vec::new(),
            bm25: Vec::new(),
            sub_bm25: Vec::new(),
            bm_comb: Vec::new(),
            hop2_sum: Vec::new(),
            top3_seeds: Vec::new(),
            anchor_w: Vec::new(),
            prox_dist: Vec::new(),
            prox_top: Vec::new(),
            prox_err: Vec::new(),
            prox_diff: Vec::new(),
            blk_max_bm: Vec::new(),
            run_lens: Vec::new(),
            bh_tmp: Vec::new(),
            dh_tmp: Vec::new(),
            lower_heap: String::new(),
        }
    }
}

impl Feat128Scratch {
    #[inline]
    fn maybe_trim(&mut self) {
        if self.lflags.capacity() > 8192 {
            *self = Self::default();
            return;
        }
        self.tpl_map.maybe_shrink(16384);
        self.v6_tpl_map.maybe_shrink(16384);
        self.tok_map.maybe_shrink(16384);
        self.whole_map.maybe_shrink(16384);
        self.sub_map.maybe_shrink(32768);
    }
}

thread_local! {
    static V6_FEAT128_SCRATCH: RefCell<Feat128Scratch> = RefCell::new(Feat128Scratch::default());
}

pub fn extract_doc_features_v6(
    lines: &[&str],
    doc_focus: &DocFocus,
    qctx_focus: Option<&DocFocus>,
    category_id: u8,
    obs_path: Option<&str>,
    command: Option<&str>,
    qctx_raw: &[&str],
) -> DocFeaturesV6 {
    extract_doc_features_v6_with_hits(
        lines,
        doc_focus,
        qctx_focus,
        category_id,
        obs_path,
        command,
        qctx_raw,
        None,
    )
}

#[allow(dead_code)]
pub fn extract_doc_features_v6_with_hits(
    lines: &[&str],
    doc_focus: &DocFocus,
    qctx_focus: Option<&DocFocus>,
    category_id: u8,
    obs_path: Option<&str>,
    command: Option<&str>,
    qctx_raw: &[&str],
    precomputed_hits: Option<&[LineFocusHit]>,
) -> DocFeaturesV6 {
    let n = lines.len();
    let raw_cid = category_id.min(7);
    let v4_cid = if raw_cid < 6 { raw_cid } else { 0 };
    if n == 0 {
        return DocFeaturesV6 {
            dense: Vec::new(),
            focus_hits: Vec::new(),
            route_id: dispatch_route_v6(raw_cid, 0),
            doc_shape: 0,
            ha_buckets: Vec::new(),
            ha_spans: Vec::new(),
            hs_buckets: Vec::new(),
            hs_spans: Vec::new(),
            hb_buckets: Vec::new(),
            hb_spans: Vec::new(),
            path_buckets: Vec::new(),
            path_spans: Vec::new(),
            line_path_idx: Vec::new(),
            tpl_slot: Vec::new(),
            blk_id: Vec::new(),
            enclosing_decl_idx: Vec::new(),
            line_bytes: Vec::new(),
            p2_sub_ids: Vec::new(),
            p2_sub_off: vec![0],
            p2_sub_df: Vec::new(),
            p2_sub_skip: Vec::new(),
        };
    }

    let obs_p_str = obs_path.unwrap_or("");
    let cmd_str = command.unwrap_or("");

    let qctx_clean = clean_qctx_list_v6(qctx_raw);
    let mut full_q_refs: Vec<&str> = Vec::with_capacity(qctx_clean.len() + 2);
    for q in &qctx_clean {
        full_q_refs.push(q.as_str());
    }
    if !cmd_str.is_empty() {
        full_q_refs.push(cmd_str);
    }
    if !obs_p_str.is_empty() && v4_cid != 0 {
        full_q_refs.push(obs_p_str);
    }
    let qsig = if !full_q_refs.is_empty() {
        QuerySignalBagV6::from_query_strs(&full_q_refs)
    } else if qctx_raw.is_empty() && !doc_focus.is_empty() {
        QuerySignalBagV6::from_doc_focus(doc_focus, lines)
    } else {
        QuerySignalBagV6::default()
    };

    let cid = v4_cid as usize;
    let allow_bare_colon = if cid == 0 { detect_colon_numbered(lines) } else { false };
    let same_focus = qctx_focus.map_or(false, |qf| std::ptr::eq(doc_focus, qf));
    let doc_focus_empty = doc_focus.is_empty();
    let qctx_focus_nonempty = qctx_focus.map_or(false, |qf| !qf.is_empty());
    let use_pre_hits = precomputed_hits.filter(|h| h.len() == n);

    let obs_p_score = match (qctx_focus, obs_path) {
        (Some(qf), Some(op)) if !op.is_empty() => qf.score_path(op),
        _ => 0.0,
    };
    let obs_path_is_test = obs_path.map_or(false, is_test_or_doc_path_v4);
    let obs_path_is_fixture = has_fixture_sub(obs_p_str);
    let obs_path_low = obs_p_str.to_ascii_lowercase();
    let obs_path_is_waste = has_waste_path_sub(&obs_path_low);

    let has_bm25_q = !qsig.bm25_q.is_empty();
    let has_sub_q = !qsig.sub_q.is_empty();
    let has_base_or_pdir = !qsig.base_q.is_empty() || !qsig.pdir_q.is_empty();
    let has_exact_q = !qsig.exact_q.is_empty();

    V6_FEAT128_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let Feat128Scratch {
            qctx_unfilt,
            indents,
            lens,
            lflags,
            is_err_or_warn_or_pl,
            is_real_diff,
            tpl_map,
            tpl_counts,
            tpl_slot_v4,
            v6_tpl_map,
            v6_tpl_counts,
            v6_tpl_occ,
            line_pf_scores,
            line_pf_scores_v4,
            line_is_pf,
            parsed_fidx,
            parsed_ln,
            file_idx,
            bare_path_map,
            tok_map,
            tok_df,
            tok_is_ns,
            seen_gen,
            flat_unis,
            uni_spans,
            whole_map,
            whole_df,
            whole_in_q,
            whole_line_gen,
            whole_line_pos,
            flat_whole,
            whole_off,
            line_whole_dl,
            sub_map,
            sub_is_digits,
            sub_in_q,
            sub_line_gen,
            sub_line_pos,
            flat_sub,
            line_sub_dl,
            hop1_by_slot,
            hop1_sc,
            decay_seeds,
            prox4,
            file_focus_rank,
            file_ranks,
            sig_foc,
            cs,
            bm25,
            sub_bm25,
            bm_comb,
            hop2_sum,
            top3_seeds,
            anchor_w,
            prox_dist,
            prox_top,
            prox_err,
            prox_diff,
            blk_max_bm,
            run_lens,
            bh_tmp,
            dh_tmp,
            lower_heap,
        } = &mut *sc;

        let mut out = vec![[0.0f32; DENSE_DIM_V6]; n];
        let mut focus_hits = vec![LineFocusHit::default(); n];
        let mut line_bytes = vec![0u32; n];
        let mut v6_tpl_slot = vec![0u32; n];

        qctx_unfilt.clear();
        qctx_unfilt.resize(n, 0.0f32);
        indents.resize(n, 0);
        lens.resize(n, 0);
        lflags.resize(n, 0);
        is_err_or_warn_or_pl.resize(n, false);
        is_real_diff.clear();
        is_real_diff.resize(n, false);

        const F_DECL: u16 = 1 << 0;
        const F_COMM: u16 = 1 << 1;
        const F_BLANK: u16 = 1 << 2;
        const F_ERR: u16 = 1 << 3;
        const F_WARN: u16 = 1 << 4;
        const F_SUM: u16 = 1 << 5;
        const F_PASS: u16 = 1 << 6;
        const F_VEND: u16 = 1 << 7;
        const F_TDOC: u16 = 1 << 8;
        const F_CTRL: u16 = 1 << 9;
        const F_DHDR: u16 = 1 << 10;
        const F_DCHG: u16 = 1 << 11;
        const F_DCTX: u16 = 1 << 12;
        const F_RARE: u16 = 1 << 13;
        const F_EMPTY: u16 = 1 << 14;
        const F_DECL5: u16 = 1 << 15;

        tpl_map.reset(n.min(2048));
        tpl_counts.clear();
        tpl_slot_v4.resize(n, 0);

        v6_tpl_map.reset(n.min(2048));
        v6_tpl_counts.clear();
        v6_tpl_occ.resize(n, 0);

        line_pf_scores.resize(n, 0.0f32);
        line_pf_scores_v4.resize(n, 0.0f32);
        line_is_pf.clear();
        line_is_pf.resize(n, false);
        parsed_fidx.clear();
        if parsed_fidx.capacity() < n {
            parsed_fidx.reserve(n);
        }
        parsed_ln.clear();
        parsed_ln.resize(n, 0);
        file_idx.clear();

        let mut file_meta: Vec<(u32, u32, f32, f32, &str, u64, u16, u8)> = Vec::new();
        let mut last_fhash_td: (u64, bool) = (0, false);

        let mut path_buckets = Vec::with_capacity(64);
        let mut path_spans: Vec<(u32, u8)> = Vec::with_capacity(16);
        let obs_pcnt = emit_v6_path_hashes(obs_p_str, cmd_str, &mut path_buckets);
        path_spans.push((0, obs_pcnt));
        let mut line_path_idx = vec![0u16; n];
        bare_path_map.clear();

        tok_map.reset(n.min(2048));
        tok_df.clear();
        tok_is_ns.clear();
        seen_gen.clear();
        let mut total_toks = 0usize;
        flat_unis.clear();
        uni_spans.clear();
        if uni_spans.capacity() < n {
            uni_spans.reserve(n);
        }
        let mut uni_tmp = [UniTokSlot { slot: 0, len: 0, flags: 0 }; 24];

        let mut ha_buckets: Vec<u32> = Vec::with_capacity(n * 16);
        let mut ha_spans: Vec<(u32, u8)> = Vec::with_capacity(n);
        let mut hs_buckets: Vec<u32> = Vec::with_capacity(n * 16);
        let mut hs_spans: Vec<(u32, u8)> = Vec::with_capacity(n);
        let mut hb_buckets: Vec<u32> = Vec::with_capacity(n * 12);
        let mut hb_spans: Vec<(u32, u8)> = Vec::with_capacity(n);

        let mut in_diff = false;
        let mut in_ml_str = false;
        let mut any_raw_pos = false;
        let mut qctx_hit_lines = 0usize;
        let mut path_hit_lines = 0usize;
        let mut blank_lines = 0usize;
        let mut comment_lines = 0usize;
        let mut err_seed_lines = 0usize;
        let mut n_path_only = 0usize;
        let mut n_single_grep = 0usize;

        let mut n_diff_shape = 0usize;
        let mut n_ts_shape = 0usize;
        let mut n_log_shape = 0usize;
        let mut n_struct_shape = 0usize;
        let mut n_code_shape = 0usize;
        let mut n_prose_shape = 0usize;

        if has_bm25_q {
            whole_map.reset(n.min(2048));
            whole_df.clear();
            whole_in_q.clear();
            whole_line_gen.clear();
            whole_line_pos.clear();
            flat_whole.clear();
            whole_off.clear();
            whole_off.push(0);
            line_whole_dl.resize(n, 0.0f64);
        }

        sub_map.reset(n.min(4096));
        let mut sub_df: Vec<u32> = Vec::with_capacity(n.min(4096));
        sub_is_digits.clear();
        sub_in_q.clear();
        sub_line_gen.clear();
        sub_line_pos.clear();
        flat_sub.clear();
        let mut sub_off: Vec<u32> = Vec::with_capacity(n + 1);
        sub_off.push(0);
        line_sub_dl.resize(n, 0.0f64);

        let mut exact_seen: [u64; 16] = [0; 16];
        let mut bm_low_buf = [0u8; 48];
        let (obs_has_base_hit, obs_has_pdir_hit) = if has_base_or_pdir && !obs_p_str.is_empty() {
            bh_tmp.clear();
            dh_tmp.clear();
            extract_basenames_and_path_dirs_v6(obs_p_str, bh_tmp, dh_tmp);
            (
                !qsig.base_q.is_empty() && bh_tmp.iter().any(|h| qsig.base_q.contains_key(h)),
                !qsig.pdir_q.is_empty() && dh_tmp.iter().any(|h| qsig.pdir_q.contains_key(h)),
            )
        } else {
            (false, false)
        };

        let mut lower_stack = [0u8; 256];
        let mut low_t_buf = [0u8; 160];

        for (i, &line) in lines.iter().enumerate() {
            let lb = line.as_bytes();
            let lbn = lb.len();
            line_bytes[i] = lbn as u32;

            let pf = parse_grep_line_v5_with_ln(line);
            let gctx = if pf.is_none() { parse_grep_ctx_v5(line) } else { None };
            let code = match cid {
                0 => {
                    let (ln_num, c) = strip_line_prefix_ex(line, allow_bare_colon);
                    if let Some(lnv) = ln_num {
                        parsed_ln[i] = lnv as u32;
                    }
                    c
                }
                1 => pf.map_or(line, |(_, _, c)| c),
                _ => line,
            };
            let t = code.trim();
            let ft = line.trim();

            let cb = code.as_bytes();
            let code_start = if cb.as_ptr() as usize >= lb.as_ptr() as usize
                && (cb.as_ptr() as usize) + cb.len() <= (lb.as_ptr() as usize) + lbn
            {
                (cb.as_ptr() as usize) - (lb.as_ptr() as usize)
            } else {
                0
            };
            let code_end = code_start + cb.len();
            let code_eq_line = code_start == 0 && cb.len() == lbn;

            let fb = ft.as_bytes();
            let low_str: &str = if fb.len() <= 256 {
                for k in 0..fb.len() {
                    lower_stack[k] = TO_LOWER_LUT[fb[k] as usize];
                }
                unsafe { std::str::from_utf8_unchecked(&lower_stack[..fb.len()]) }
            } else {
                lower_heap.clear();
                lower_heap.push_str(ft);
                lower_heap.make_ascii_lowercase();
                lower_heap.as_str()
            };

            let gen = (i + 1) as u32;
            let ha_st = ha_buckets.len() as u32;
            let hs_st = hs_buckets.len() as u32;
            let hb_st = hb_buckets.len() as u32;
            let mut emits_a = 0usize;
            let mut emits_s = 0usize;
            let mut emits_b = 0usize;
            let mut tok_count_ha = 0usize;
            let mut sub_count = 0usize;
            let mut bi_count = 0usize;
            let mut prev_h: Option<u64> = None;

            let mut uni_cnt = 0usize;
            let mut max_il = 0u8;

            let mut w_cnt = 0usize;
            let mut s_cnt = 0usize;
            let mut exact_cnt = 0usize;

            let mut bi = 0usize;
            while bi < lbn {
                if is_word_byte_v6(lb[bi]) {
                    let st = bi;
                    bi += 1;
                    while bi < lbn && is_word_byte_v6(lb[bi]) {
                        bi += 1;
                    }
                    let raw = &lb[st..bi];
                    let ln = raw.len();
                    let in_code = st >= code_start && bi <= code_end;
                    let in_ha = cid != 0 || in_code;

                    if has_exact_q && ln >= 5 {
                        let eh = fnv1a64(raw);
                        if qsig.exact_q.contains_key(&eh) {
                            if !exact_seen[..exact_cnt.min(16)].contains(&eh) {
                                if exact_cnt < 16 {
                                    exact_seen[exact_cnt] = eh;
                                }
                                exact_cnt += 1;
                            }
                        }
                    }

                    if ln <= 48 {
                        let mut all_digits = true;
                        let mut has_digit = false;
                        let mut has_us = false;
                        let mut has_upper_after0 = false;
                        for k in 0..ln {
                            let c = raw[k];
                            if c.is_ascii_digit() {
                                has_digit = true;
                                bm_low_buf[k] = c;
                            } else {
                                all_digits = false;
                                if c == b'_' {
                                    has_us = true;
                                    bm_low_buf[k] = b'_';
                                } else {
                                    if k > 0 && c.is_ascii_uppercase() {
                                        has_upper_after0 = true;
                                    }
                                    bm_low_buf[k] = TO_LOWER_LUT[c as usize];
                                }
                            }
                        }

                        if all_digits {
                            if in_ha
                                && tok_count_ha < 24
                                && (emits_a < MAX_EMITS_A_V6 || sub_count < 12 || bi_count < 10)
                            {
                                let h = FNV_NUM;
                                tok_count_ha += 1;
                                if emits_a < MAX_EMITS_A_V6 {
                                    ha_buckets.push((h as u32) & MASK_A_V6);
                                    emits_a += 1;
                                }
                                if let Some(ph) = prev_h {
                                    if bi_count < 10 && emits_b < MAX_EMITS_B_V6 {
                                        let bh = ph.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
                                        hb_buckets.push((bh as u32) & MASK_B_V6);
                                        bi_count += 1;
                                        emits_b += 1;
                                    }
                                }
                                prev_h = Some(h);
                            }
                            if in_code && uni_cnt < 24 {
                                let (slot, is_new) = tok_map.get_or_insert(FNV_NUM);
                                if is_new {
                                    tok_df.push(0);
                                    tok_is_ns.push(0);
                                    seen_gen.push(0);
                                }
                                if seen_gen[slot as usize] != gen {
                                    seen_gen[slot as usize] = gen;
                                    tok_df[slot as usize] += 1;
                                }
                                uni_tmp[uni_cnt] = UniTokSlot {
                                    slot,
                                    len: ln as u8,
                                    flags: 1,
                                };
                                uni_cnt += 1;
                            }
                            if ln >= 2 {
                                let h = fnv1a64(&bm_low_buf[..ln]);
                                if has_bm25_q && w_cnt < 48 {
                                    w_cnt += 1;
                                    let (wsl, is_new) = whole_map.get_or_insert(h);
                                    let wu = wsl as usize;
                                    if is_new {
                                        whole_df.push(0);
                                        whole_in_q.push(if qsig.bm25_q.contains_key(&h) { 1 } else { 0 });
                                        whole_line_gen.push(0);
                                        whole_line_pos.push(0);
                                    }
                                    if whole_line_gen[wu] != gen {
                                        whole_line_gen[wu] = gen;
                                        whole_line_pos[wu] = flat_whole.len() as u32;
                                        whole_df[wu] += 1;
                                        flat_whole.push((wsl, 1));
                                    } else {
                                        flat_whole[whole_line_pos[wu] as usize].1 += 1;
                                    }
                                }
                                if s_cnt < 64 {
                                    s_cnt += 1;
                                    let (ssl, is_new) = sub_map.get_or_insert(h);
                                    let su = ssl as usize;
                                    if is_new {
                                        sub_df.push(0);
                                        sub_is_digits.push(1);
                                        sub_in_q.push(if qsig.sub_q.contains_key(&h) { 1 } else { 0 });
                                        sub_line_gen.push(0);
                                        sub_line_pos.push(0);
                                    }
                                    if sub_line_gen[su] != gen {
                                        sub_line_gen[su] = gen;
                                        sub_line_pos[su] = flat_sub.len() as u32;
                                        sub_df[su] += 1;
                                        flat_sub.push((ssl, 1));
                                    } else {
                                        flat_sub[sub_line_pos[su] as usize].1 += 1;
                                    }

                                    if s_cnt < 64 {
                                        s_cnt += 1;
                                        flat_sub[sub_line_pos[su] as usize].1 += 1;
                                    }
                                }
                            }
                        } else if ln >= 2 {
                            let low = &bm_low_buf[..ln];
                            let h = fnv1a64(low);
                            let may_split = has_us || has_upper_after0 || has_digit;

                            let want_ha_word = in_ha
                                && ln <= 32
                                && tok_count_ha < 24
                                && (emits_a < MAX_EMITS_A_V6 || sub_count < 12 || bi_count < 10);
                            if want_ha_word {
                                tok_count_ha += 1;
                                if emits_a < MAX_EMITS_A_V6 {
                                    ha_buckets.push((h as u32) & MASK_A_V6);
                                    emits_a += 1;
                                }
                                if let Some(ph) = prev_h {
                                    if bi_count < 10 && emits_b < MAX_EMITS_B_V6 {
                                        let bh = ph.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
                                        hb_buckets.push((bh as u32) & MASK_B_V6);
                                        bi_count += 1;
                                        emits_b += 1;
                                    }
                                }
                                prev_h = Some(h);
                                if ln >= 5 {
                                    if emits_a < MAX_EMITS_A_V6 {
                                        ha_buckets.push((fnv1a64_cont(FNV_P, &low[..4]) as u32) & MASK_A_V6);
                                        emits_a += 1;
                                    }
                                    if emits_a < MAX_EMITS_A_V6 {
                                        ha_buckets.push((fnv1a64_cont(FNV_X, &low[ln - 4..ln]) as u32) & MASK_A_V6);
                                        emits_a += 1;
                                    }
                                }
                            }

                            if in_code && ln <= 32 && uni_cnt < 24 {
                                let (slot, is_new) = tok_map.get_or_insert(h);
                                let is_ns = if is_new {
                                    tok_df.push(0);
                                    seen_gen.push(0);
                                    let ns = match std::str::from_utf8(low) {
                                        Ok(sw) => !is_hard_stopword(sw),
                                        Err(_) => true,
                                    };
                                    let b_ns = if ns { 1u8 } else { 0u8 };
                                    tok_is_ns.push(b_ns);
                                    b_ns
                                } else {
                                    tok_is_ns[slot as usize]
                                };
                                if is_ns != 0 && (ln as u8) > max_il {
                                    max_il = ln as u8;
                                }
                                if seen_gen[slot as usize] != gen {
                                    seen_gen[slot as usize] = gen;
                                    tok_df[slot as usize] += 1;
                                }
                                uni_tmp[uni_cnt] = UniTokSlot {
                                    slot,
                                    len: ln as u8,
                                    flags: if is_ns != 0 { 2 } else { 0 },
                                };
                                uni_cnt += 1;
                            }

                            let is_stop = is_bm25_stopword_bytes(low);
                            let mut whole_su = usize::MAX;
                            if !is_stop {
                                if has_bm25_q && w_cnt < 48 {
                                    w_cnt += 1;
                                    let (wsl, is_new) = whole_map.get_or_insert(h);
                                    let wu = wsl as usize;
                                    if is_new {
                                        whole_df.push(0);
                                        whole_in_q.push(if qsig.bm25_q.contains_key(&h) { 1 } else { 0 });
                                        whole_line_gen.push(0);
                                        whole_line_pos.push(0);
                                    }
                                    if whole_line_gen[wu] != gen {
                                        whole_line_gen[wu] = gen;
                                        whole_line_pos[wu] = flat_whole.len() as u32;
                                        whole_df[wu] += 1;
                                        flat_whole.push((wsl, 1));
                                    } else {
                                        flat_whole[whole_line_pos[wu] as usize].1 += 1;
                                    }
                                }
                                if s_cnt < 64 {
                                    s_cnt += 1;
                                    let (ssl, is_new) = sub_map.get_or_insert(h);
                                    let su = ssl as usize;
                                    if is_new {
                                        sub_df.push(0);
                                        sub_is_digits.push(0);
                                        sub_in_q.push(if qsig.sub_q.contains_key(&h) { 1 } else { 0 });
                                        sub_line_gen.push(0);
                                        sub_line_pos.push(0);
                                    }
                                    if sub_line_gen[su] != gen {
                                        sub_line_gen[su] = gen;
                                        sub_line_pos[su] = flat_sub.len() as u32;
                                        sub_df[su] += 1;
                                        flat_sub.push((ssl, 1));
                                    } else {
                                        flat_sub[sub_line_pos[su] as usize].1 += 1;
                                    }
                                    whole_su = su;
                                }
                            }

                            let want_hs = want_ha_word && sub_count < 12 && emits_s < MAX_EMITS_S_V6;
                            if !may_split {
                                if !is_stop && s_cnt < 64 && whole_su != usize::MAX {
                                    s_cnt += 1;
                                    flat_sub[sub_line_pos[whole_su] as usize].1 += 1;
                                }
                            } else if want_hs || s_cnt < 64 {
                                for_each_split_ident_v6(raw, |sp| {
                                    if want_hs && sp.len() < ln && sub_count < 12 && emits_s < MAX_EMITS_S_V6 {
                                        hs_buckets.push((fnv1a64_cont(FNV_S, sp) as u32) & MASK_S_V6);
                                        sub_count += 1;
                                        emits_s += 1;
                                    }
                                    if s_cnt < 64 {
                                        s_cnt += 1;
                                        let sh = fnv1a64(sp);
                                        let (ssl, is_new) = sub_map.get_or_insert(sh);
                                        let su = ssl as usize;
                                        if is_new {
                                            sub_df.push(0);
                                            sub_is_digits.push(if sp.iter().all(|x| x.is_ascii_digit()) { 1 } else { 0 });
                                            sub_in_q.push(if qsig.sub_q.contains_key(&sh) { 1 } else { 0 });
                                            sub_line_gen.push(0);
                                            sub_line_pos.push(0);
                                        }
                                        if sub_line_gen[su] != gen {
                                            sub_line_gen[su] = gen;
                                            sub_line_pos[su] = flat_sub.len() as u32;
                                            sub_df[su] += 1;
                                            flat_sub.push((ssl, 1));
                                        } else {
                                            flat_sub[sub_line_pos[su] as usize].1 += 1;
                                        }
                                    }
                                });
                            }
                        }
                    } else if raw.iter().all(|x| x.is_ascii_digit()) {

                        if in_ha
                            && tok_count_ha < 24
                            && (emits_a < MAX_EMITS_A_V6 || sub_count < 12 || bi_count < 10)
                        {
                            let h = FNV_NUM;
                            tok_count_ha += 1;
                            if emits_a < MAX_EMITS_A_V6 {
                                ha_buckets.push((h as u32) & MASK_A_V6);
                                emits_a += 1;
                            }
                            if let Some(ph) = prev_h {
                                if bi_count < 10 && emits_b < MAX_EMITS_B_V6 {
                                    let bh = ph.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
                                    hb_buckets.push((bh as u32) & MASK_B_V6);
                                    bi_count += 1;
                                    emits_b += 1;
                                }
                            }
                            prev_h = Some(h);
                        }
                        if in_code && uni_cnt < 24 {
                            let (slot, is_new) = tok_map.get_or_insert(FNV_NUM);
                            if is_new {
                                tok_df.push(0);
                                tok_is_ns.push(0);
                                seen_gen.push(0);
                            }
                            if seen_gen[slot as usize] != gen {
                                seen_gen[slot as usize] = gen;
                                tok_df[slot as usize] += 1;
                            }
                            uni_tmp[uni_cnt] = UniTokSlot {
                                slot,
                                len: ln.min(255) as u8,
                                flags: 1,
                            };
                            uni_cnt += 1;
                        }
                    }
                } else {
                    bi += 1;
                }
            }

            let low_t: &[u8] = if t.as_ptr() == ft.as_ptr() && t.len() == ft.len() {
                let lb_s = low_str.as_bytes();
                &lb_s[..lb_s.len().min(160)]
            } else {
                let tb = t.as_bytes();
                let tn = tb.len().min(160);
                for k in 0..tn {
                    low_t_buf[k] = TO_LOWER_LUT[tb[k] as usize];
                }
                &low_t_buf[..tn]
            };
            let tn = low_t.len();
            let mut tri_emits = 0usize;
            for k in 0..tn.saturating_sub(2) {
                if tri_emits >= 12 || emits_s >= MAX_EMITS_S_V6 {
                    break;
                }
                let tri = &low_t[k..k + 3];
                if tri != b"   " {
                    hs_buckets.push((fnv1a64_cont(FNV_3, tri) as u32) & MASK_S_V6);
                    tri_emits += 1;
                    emits_s += 1;
                }
            }
            let mut op_emits = 0usize;
            let mut oj = 0usize;
            while oj < tn && op_emits < 8 && emits_b < MAX_EMITS_B_V6 {
                let c = low_t[oj];
                if is_word_byte_v6(c) || c <= 32 {
                    oj += 1;
                } else {
                    let s = oj;
                    oj += 1;
                    while oj < tn && (oj - s) < 3 {
                        let cc = low_t[oj];
                        if is_word_byte_v6(cc) || cc <= 32 {
                            break;
                        }
                        oj += 1;
                    }
                    hb_buckets.push((fnv1a64_cont(FNV_O, &low_t[s..oj]) as u32) & MASK_B_V6);
                    op_emits += 1;
                    emits_b += 1;
                }
            }
            ha_spans.push((ha_st, emits_a as u8));
            hs_spans.push((hs_st, emits_s as u8));
            hb_spans.push((hb_st, emits_b as u8));

            out[i][68] = ((max_il as f32) / 24.0).min(2.0);
            total_toks += uni_cnt;
            let ustart = flat_unis.len() as u32;
            flat_unis.extend_from_slice(&uni_tmp[..uni_cnt]);
            uni_spans.push((ustart, uni_cnt as u8));

            if has_bm25_q {
                line_whole_dl[i] = w_cnt as f64;
                whole_off.push(flat_whole.len() as u32);
            }
            line_sub_dl[i] = s_cnt as f64;
            sub_off.push(flat_sub.len() as u32);
            if exact_cnt > 0 {
                out[i][102] = ((exact_cnt as f32) * 0.5).min(2.0);
            }

            let tlen = if t.is_ascii() { t.len() } else { t.chars().count() };
            lens[i] = tlen;
            indents[i] = code.bytes().take_while(|&b| b == b' ' || b == b'\t').count();

            if tlen > 0 {
                let mut digits = 0usize;
                let mut uppers = 0usize;
                let mut has_call_assign = false;
                let tb = t.as_bytes();
                let mut prev_b = 0u8;
                for &b in tb {
                    if b.is_ascii_digit() {
                        digits += 1;
                    } else if b.is_ascii_uppercase() {
                        uppers += 1;
                    } else if b == b'(' || b == b'=' || (b == b'>' && prev_b == b'-') {
                        has_call_assign = true;
                    }
                    prev_b = b;
                }
                out[i][14] = digits as f32 / tlen as f32;
                out[i][15] = uppers as f32 / tlen as f32;
                out[i][16] = if has_call_assign { 1.0 } else { 0.0 };
            }

            let (th_v4, th_v6) = if code_eq_line {
                let h = line_template_hash_v4(code);
                (h, h)
            } else if code_start >= 3
                && lbn <= 200
                && lb[code_start - 3] == 0xE2
                && lb[code_start - 2] == 0x86
                && lb[code_start - 1] == 0x92
            {
                line_template_hash_dual_after_arrow(line, code_start)
            } else {
                (line_template_hash_v4(code), line_template_hash_v4(line))
            };
            let (tslot4, tnew4) = tpl_map.get_or_insert(th_v4);
            if tnew4 {
                tpl_counts.push((1, 0));
            } else {
                tpl_counts[tslot4 as usize].0 += 1;
            }
            tpl_slot_v4[i] = tslot4;

            let (tslot6, tnew6) = v6_tpl_map.get_or_insert(th_v6);
            if tnew6 {
                v6_tpl_counts.push(1);
                v6_tpl_occ[i] = 1;
            } else {
                v6_tpl_counts[tslot6 as usize] += 1;
                v6_tpl_occ[i] = v6_tpl_counts[tslot6 as usize];
            }
            v6_tpl_slot[i] = tslot6;

            let h = if let Some(pre) = use_pre_hits {
                pre[i]
            } else if doc_focus_empty {
                LineFocusHit::default()
            } else {
                doc_focus.score_text(line)
            };
            let mut fl = 0u16;
            if h.score > 0.0 {
                any_raw_pos = true;
            }
            if h.has_rare_exact_t3 || h.score >= 4.5 {
                fl |= F_RARE;
            }
            focus_hits[i] = h;

            let q_raw_hits;
            if same_focus {
                qctx_unfilt[i] = h.unfilt_score;
                q_raw_hits = h.raw_hits;
            } else if qctx_focus_nonempty {
                let qh = qctx_focus.unwrap().score_text(line);
                qctx_unfilt[i] = qh.unfilt_score;
                q_raw_hits = qh.raw_hits;
            } else {
                q_raw_hits = 0;
            }
            if q_raw_hits > 0 {
                qctx_hit_lines += 1;
            }

            let mut line_path_for_fix: &str = obs_p_str;
            let mut lp_is_fixture = obs_path_is_fixture;
            let mut lp_is_waste = obs_path_is_waste;
            let fidx = if let Some((fp, ln_g, _)) = pf {
                parsed_ln[i] = ln_g;
                line_is_pf[i] = true;
                let fh = fnv1a64(fp.as_bytes());
                let idx = match file_idx.get(&fh) {
                    Some(&idx) => idx,
                    None => {
                        let (psc, pidx, pflags) = if fp == "<file>" {
                            let pf_b = (if obs_path_is_fixture { 1 } else { 0 })
                                | (if obs_path_is_waste { 2 } else { 0 });
                            (obs_p_score, 0u16, pf_b)
                        } else {
                            let p = qctx_focus.map_or(0.0, |qf| qf.score_path(fp));
                            let pi = path_spans.len() as u16;
                            let pst = path_buckets.len() as u32;
                            let pcnt = emit_v6_path_hashes(fp, cmd_str, &mut path_buckets);
                            path_spans.push((pst, pcnt));
                            let fp_low = fp.to_ascii_lowercase();
                            let pf_b = (if fp_low.len() >= 8
                                && (fp_low.contains("fixtures/")
                                    || fp_low.contains("testdata/")
                                    || fp_low.contains("__fixtures__/")
                                    || fp_low.contains("/fixture/"))
                            {
                                1
                            } else {
                                0
                            }) | (if has_waste_path_sub(&fp_low) { 2 } else { 0 });
                            (p, pi, pf_b)
                        };
                        let idx = file_meta.len() as u32;
                        file_meta.push((0, 0, 0.0, psc, fp, fh, pidx, pflags));
                        file_idx.insert(fh, idx);
                        idx
                    }
                };
                let entry = &mut file_meta[idx as usize];
                entry.0 += 1;
                entry.1 += 1;
                if qctx_unfilt[i] > entry.2 {
                    entry.2 = qctx_unfilt[i];
                }
                line_pf_scores[i] = entry.3;
                line_pf_scores_v4[i] = entry.3;
                line_path_idx[i] = entry.6;
                if fp == "<file>" {
                    n_single_grep += 1;
                } else {
                    line_path_for_fix = fp;
                    lp_is_fixture = (entry.7 & 1) != 0;
                    lp_is_waste = (entry.7 & 2) != 0;
                }
                idx
            } else if let Some((fp_c, ln_c)) = gctx {
                out[i][92] = 1.0;
                line_pf_scores_v4[i] = obs_p_score;
                if !fp_c.is_empty() {
                    parsed_ln[i] = ln_c;
                    let fh = fnv1a64(fp_c.as_bytes());
                    let idx = match file_idx.get(&fh) {
                        Some(&idx) => idx,
                        None => {
                            let p = qctx_focus.map_or(0.0, |qf| qf.score_path(fp_c));
                            let pi = path_spans.len() as u16;
                            let pst = path_buckets.len() as u32;
                            let pcnt = emit_v6_path_hashes(fp_c, cmd_str, &mut path_buckets);
                            path_spans.push((pst, pcnt));
                            let fp_low = fp_c.to_ascii_lowercase();
                            let pf_b = (if fp_low.len() >= 8
                                && (fp_low.contains("fixtures/")
                                    || fp_low.contains("testdata/")
                                    || fp_low.contains("__fixtures__/")
                                    || fp_low.contains("/fixture/"))
                            {
                                1
                            } else {
                                0
                            }) | (if has_waste_path_sub(&fp_low) { 2 } else { 0 });
                            let idx = file_meta.len() as u32;
                            file_meta.push((0, 0, 0.0, p, fp_c, fh, pi, pf_b));
                            file_idx.insert(fh, idx);
                            idx
                        }
                    };
                    let entry = &mut file_meta[idx as usize];
                    entry.0 += 1;
                    line_pf_scores[i] = entry.3;
                    line_path_idx[i] = entry.6;
                    line_path_for_fix = fp_c;
                    lp_is_fixture = (entry.7 & 1) != 0;
                    lp_is_waste = (entry.7 & 2) != 0;
                    idx
                } else {
                    line_pf_scores[i] = obs_p_score;
                    u32::MAX
                }
            } else {
                line_pf_scores[i] = obs_p_score;
                line_pf_scores_v4[i] = obs_p_score;
                if is_bare_file_path_line(ft) {
                    n_path_only += 1;
                    line_path_for_fix = ft;

                    lp_is_fixture = false;
                    lp_is_waste = false;
                    let fh = fnv1a64(ft.as_bytes());
                    let pi = *bare_path_map.entry(fh).or_insert_with(|| {
                        let pi = path_spans.len() as u16;
                        let pst = path_buckets.len() as u32;
                        let pcnt = emit_v6_path_hashes(ft, cmd_str, &mut path_buckets);
                        path_spans.push((pst, pcnt));
                        pi
                    });
                    line_path_idx[i] = pi;
                }
                u32::MAX
            };
            if line_pf_scores_v4[i] > 0.0 {
                path_hit_lines += 1;
            }
            parsed_fidx.push(fidx);

            out[i][56] = ((h.score.max(0.0) + 1.0).ln() * 0.5).min(2.0);
            out[i][57] = ((qctx_unfilt[i].max(0.0) + 1.0).ln() * 0.5).min(2.0);
            out[i][58] = (((h.unfilt_score - qctx_unfilt[i]).max(0.0) + 1.0).ln() * 0.5).min(2.0);
            out[i][59] = ((line_pf_scores[i].max(0.0) + 1.0).ln() * 0.5).min(2.0);

            let d4 = is_decl_prefix(t);
            if d4 {
                fl |= F_DECL;
            }
            let d5 = is_decl_v5(t, d4);
            if d5 {
                fl |= F_DECL5;
                out[i][62] = 1.0;
            }
            let comm = t.starts_with('#')
                || t.starts_with("//")
                || t.starts_with("/*")
                || t.starts_with('*')
                || t.starts_with("\"\"\"")
                || t.starts_with("'''");
            if comm {
                fl |= F_COMM;
                comment_lines += 1;
            }
            let empty = t.is_empty();
            if empty {
                fl |= F_EMPTY | F_BLANK;
                out[i][60] = 1.0;
                blank_lines += 1;
            } else {
                let has_alnum = t.bytes().any(|b| b.is_ascii_alphanumeric());
                if !has_alnum {
                    fl |= F_BLANK;
                    blank_lines += 1;
                    if t.bytes().any(|b| matches!(b, b'}' | b']' | b')' | b' ' | b';' | b',')) {
                        out[i][61] = 1.0;
                    }
                }
            }

            let sigs = scan_v5_all_sigs(low_str, ft);
            if sigs.err {
                fl |= F_ERR;
            }
            if sigs.warn {
                fl |= F_WARN;
            }
            if sigs.sum {
                fl |= F_SUM;
            }
            if sigs.err || sigs.warn {
                err_seed_lines += 1;
            }
            if sigs.pass_noise {
                fl |= F_PASS;
            }
            if sigs.vendor {
                fl |= F_VEND;
            }
            if sigs.ctrl {
                fl |= F_CTRL;
            }
            if sigs.boiler_help {
                out[i][64] = 1.0;
            }
            if sigs.fixture || lp_is_fixture {
                out[i][94] = 1.0;
            }
            if (sigs.has_colon && has_path_lineno(ft, low_str)) || sigs.has_line_num {
                out[i][65] = 1.0;
            }
            if t.as_bytes().contains(&b'(') && (t.as_bytes().contains(&b')') || t.ends_with('(') || t.as_bytes().contains(&b',')) {
                out[i][66] = 1.0;
            }
            if sigs.has_quote {
                let mut tri_cnt = count_sub_bytes(t.as_bytes(), b"\"\"\"") + count_sub_bytes(t.as_bytes(), b"'''");
                if t.contains("r#\"") {
                    tri_cnt += 1;
                }
                if t.contains("\"#") {
                    tri_cnt += 1;
                }
                if (tri_cnt & 1) == 1 {
                    in_ml_str = !in_ml_str;
                    out[i][67] = 1.0;
                } else if in_ml_str {
                    out[i][67] = 1.0;
                }
            } else if in_ml_str {
                out[i][67] = 1.0;
            }
            if ft.starts_with("-rw")
                || ft.starts_with("drw")
                || ft.starts_with("lrw")
                || ft.starts_with("-r-")
                || ft.starts_with("dr-")
                || ft.starts_with("total ")
            {
                out[i][93] = 1.0;
            }

            let td = if let Some((fpath, _, _)) = pf {
                let fh = file_meta[fidx as usize].5;
                if fh == last_fhash_td.0 && fh != 0 {
                    last_fhash_td.1
                } else {
                    let v = if line.starts_with(fpath)
                        && low_str.len() >= fpath.len()
                        && low_str.is_char_boundary(fpath.len())
                    {
                        is_test_or_doc_path_lower(&low_str[..fpath.len()])
                    } else {
                        is_test_or_doc_path_v4(fpath)
                    };
                    last_fhash_td = (fh, v);
                    v
                }
            } else {
                obs_path_is_test || sigs.test_doc
            };
            if td {
                fl |= F_TDOC;
            }

            let is_dh = ft.starts_with("diff --git")
                || ft.starts_with("--- ")
                || ft.starts_with("+++ ")
                || ft.starts_with("@@");
            let is_dc = (line.starts_with('+') || line.starts_with('-'))
                && !ft.starts_with("---")
                && !ft.starts_with("+++");
            if is_dh {
                fl |= F_DHDR;
            }
            if is_dc {
                fl |= F_DCHG;
            }
            if ft.starts_with("diff --git ") || ft.starts_with("@@") {
                in_diff = true;
            } else if in_diff
                && !(line.starts_with(' ')
                    || line.starts_with('+')
                    || line.starts_with('-')
                    || is_dh
                    || ft.starts_with("index ")
                    || ft.starts_with("new file")
                    || ft.starts_with("deleted file")
                    || ft.starts_with("rename ")
                    || ft.is_empty())
            {
                in_diff = false;
            }
            if in_diff {
                if line.starts_with(' ') {
                    fl |= F_DCTX;
                }
                if is_dc {
                    out[i][63] = 1.0;
                    is_real_diff[i] = true;
                }
            }
            lflags[i] = fl;

            let (has_cl_g, has_gr_g) = detect_gutter_v6(line, pf.is_some(), gctx.is_some());
            if has_cl_g {
                out[i][110] = 1.0;
            }
            if has_gr_g {
                out[i][111] = 1.0;
            }
            let is_st = is_structured_line_v6(t);
            let is_cg = is_ctrl_guard_line_v6(t);
            let is_wb = lp_is_waste || sigs.waste_path || is_waste_blob_only_v6(ft);
            if is_st {
                out[i][117] = 1.0;
            }
            if is_cg {
                out[i][118] = 1.0;
            }
            if is_wb {
                out[i][119] = 1.0;
            }

            is_err_or_warn_or_pl[i] = sigs.err || sigs.warn || out[i][65] > 0.5;

            let is_imp = t.starts_with("import ")
                || t.starts_with("from ")
                || t.starts_with("use ")
                || t.starts_with("#include")
                || t.starts_with("require(");
            if is_imp {
                out[i][17] = 1.0;
            }
            if !empty {
                let is_ts = is_ts_log_line_v6(ft, low_str);
                let is_diff_l = is_dh || is_real_diff[i];
                let is_code_l = d5
                    || is_imp
                    || is_cg
                    || out[i][61] > 0.5
                    || out[i][66] > 0.5
                    || t.as_bytes().iter().any(|&b| matches!(b, b'{' | b'}' | b';'));
                if is_diff_l {
                    n_diff_shape += 1;
                }
                if is_ts {
                    n_ts_shape += 1;
                }
                if is_ts || sigs.err || sigs.warn || sigs.pass_noise {
                    n_log_shape += 1;
                }
                if is_st {
                    n_struct_shape += 1;
                }
                if is_code_l {
                    n_code_shape += 1;
                }
                if !is_code_l && !is_diff_l && !is_st && !is_ts {
                    let words = t.split_whitespace().count();
                    let non_ws = t.chars().filter(|c| !c.is_whitespace()).count();
                    let alpha_b = t.bytes().filter(|b| b.is_ascii_alphabetic()).count();
                    if (words >= 4 && alpha_b * 100 >= non_ws.max(1) * 55)
                        || t.starts_with("# ")
                        || t.starts_with("## ")
                        || t.starts_with("### ")
                        || t.starts_with("> ")
                    {
                        n_prose_shape += 1;
                    }
                }
            }

            if has_base_or_pdir {
                let same_obs = line_path_for_fix.as_ptr() == obs_p_str.as_ptr();
                let mut b_hit = same_obs && obs_has_base_hit;
                let mut d_hit = same_obs && obs_has_pdir_hit;
                let need_b = !qsig.base_q.is_empty() && !b_hit;
                let need_d = !qsig.pdir_q.is_empty() && !d_hit;
                if need_b || need_d {
                    bh_tmp.clear();
                    dh_tmp.clear();
                    extract_basenames_and_path_dirs_v6(line, bh_tmp, dh_tmp);
                    if !line_path_for_fix.is_empty() && !same_obs {
                        extract_basenames_and_path_dirs_v6(line_path_for_fix, bh_tmp, dh_tmp);
                    }
                    if need_b && bh_tmp.iter().any(|h| qsig.base_q.contains_key(h)) {
                        b_hit = true;
                    }
                    if need_d && dh_tmp.iter().any(|h| qsig.pdir_q.contains_key(h)) {
                        d_hit = true;
                    }
                }
                if b_hit {
                    out[i][103] = 1.0;
                }
                if d_hit {
                    out[i][104] = 1.0;
                }
            }
        }

        file_focus_rank.clear();
        file_focus_rank.resize(file_meta.len(), 0.0f32);
        if !file_meta.is_empty() {
            let mut ranked: Vec<(f32, u32, &str, u64)> = Vec::with_capacity(file_meta.len());
            for (idx, &(_, pf_cnt, pf_max_q, pf_sc, fp, _, _, _)) in file_meta.iter().enumerate() {
                if pf_cnt > 0 {
                    ranked.push((pf_max_q + pf_sc, pf_cnt, fp, idx as u64));
                }
            }
            crate::session::heapsort_by(&mut ranked, |a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(b.2))
            });
            for (rk, &(_, _, _, idx)) in ranked.iter().enumerate() {
                file_focus_rank[idx as usize] = 1.0 / (rk as f32 + 1.0);
            }
        }

        let log_n1 = ((n as f32) + 1.0).ln();
        let inv_log_n1 = if log_n1 > 1e-6 { 1.0 / log_n1 } else { 1.0 / 1e-6 };
        let max_hop_df_v4 = 3u32.max(((0.15f64 * n as f64) as usize) as u32);
        let mut idf_lut = [0.0f32; 64];
        if log_n1 > 0.0 {
            let nf1 = (n as f32) + 1.0;
            for df in 0..64 {
                idf_lut[df] = (nf1 / (df as f32 + 1.0)).ln() * inv_log_n1;
            }
        }
        let idf_of = |df: u32| -> f32 {
            if (df as usize) < 64 {
                idf_lut[df as usize]
            } else {
                (((n as f32) + 1.0) / (df as f32 + 1.0)).ln() * inv_log_n1
            }
        };

        hop1_by_slot.clear();
        hop1_by_slot.resize(tok_df.len(), 0.0f32);
        let mut has_hop1 = false;
        for i in 0..n {
            let seed_val = if any_raw_pos { focus_hits[i].score } else { qctx_unfilt[i] };
            if seed_val > 0.0 {
                let (us, uc) = uni_spans[i];
                for u in &flat_unis[us as usize..us as usize + uc as usize] {
                    if (u.flags & 1) == 0 && (u.flags & 2) != 0 {
                        let df = tok_df[u.slot as usize];
                        if df >= 2 && df <= max_hop_df_v4 {
                            let idf_h = idf_of(df);
                            let ent = &mut hop1_by_slot[u.slot as usize];
                            if idf_h > *ent {
                                *ent = idf_h;
                                has_hop1 = true;
                            }
                        }
                    }
                }
            }
        }

        hop1_sc.clear();
        hop1_sc.resize(n, 0.0f32);
        if has_hop1 {
            let mut cur_gen = (n as u32) + 10;
            for i in 0..n {
                let (us, uc) = uni_spans[i];
                if uc == 0 {
                    continue;
                }
                cur_gen += 1;
                let mut s_h = 0.0f32;
                for u in &flat_unis[us as usize..us as usize + uc as usize] {
                    if (u.flags & 1) == 0 {
                        let sl = u.slot as usize;
                        let w = hop1_by_slot[sl];
                        if w > 0.0 && seen_gen[sl] != cur_gen {
                            seen_gen[sl] = cur_gen;
                            s_h += w;
                        }
                    }
                }
                hop1_sc[i] = s_h;
            }
        }

        let decay_f = (-0.35f32).exp();
        let decay_e = (-0.25f32).exp();
        decay_seeds.resize(n, [0.0f32; 4]);
        for i in 0..n {
            let fl = lflags[i];
            decay_seeds[i] = [
                if (fl & F_RARE) != 0 || focus_hits[i].score >= 2.5 { 1.0 } else { 0.0 },
                if (fl & (F_ERR | F_WARN)) != 0 { 1.0 } else { 0.0 },
                if hop1_sc[i] >= 0.8 { 1.0 } else { 0.0 },
                if (fl & F_SUM) != 0 { 1.0 } else { 0.0 },
            ];
        }
        bidir_decay_4_into(&decay_seeds[..n], [decay_f, decay_e, decay_f, decay_e], prox4);

        let inv_n = 1.0 / (n as f32);
        let doc_len_log = (log_n1 / 8.0).min(1.5);
        let doc_qctx_hit_rate = (qctx_hit_lines as f32) * inv_n;
        let doc_path_hit_rate = (path_hit_lines as f32) * inv_n;
        let doc_blank_ratio = (blank_lines as f32) * inv_n;
        let doc_comm_ratio = (comment_lines as f32) * inv_n;
        let doc_err_ratio = (err_seed_lines as f32) * inv_n;
        let doc_uniq_tok_ratio = (tok_df.len() as f32) / (total_toks.max(1) as f32);
        let doc_uniq_tpl_ratio = (tpl_counts.len() as f32) * inv_n;
        let qctx_rich_cnt = qctx_focus.map_or(0, |qf| qf.richness_count());
        let qctx_richness = (((1.0 + qctx_rich_cnt as f32).ln()) / 4.0).min(1.5);
        let doc_ctx_rate = if cid == 1 {
            doc_path_hit_rate
        } else if cid >= 2 {
            doc_err_ratio
        } else {
            doc_comm_ratio
        };

        file_ranks.clear();
        file_ranks.resize(file_meta.len(), 0);
        let mut last_decl: isize = -1;
        let mut cur_gen = (n as u32) * 2 + 20;

        for i in 0..n {
            let fl = lflags[i];
            if (fl & F_DECL) != 0 {
                last_decl = i as isize;
            }
            let decl_p = if last_decl >= 0 {
                (1.0 - (i as isize - last_decl) as f32 / 7.0).max(0.0)
            } else {
                0.0
            };
            let ln = lens[i];
            let f = &mut out[i];

            let ent = &mut tpl_counts[tpl_slot_v4[i] as usize];
            ent.1 += 1;
            let (tc_total, occ) = (ent.0, ent.1);

            f[0] = (focus_hits[i].score / 4.0).min(2.0);
            f[1] = if i < 5 || i + 8 >= n { 1.0 } else { 0.0 };
            f[2] = doc_uniq_tok_ratio;
            f[3] = if (fl & F_DECL) != 0 { 1.0 } else { 0.0 };
            f[4] = if (fl & F_BLANK) != 0 { 1.0 } else { 0.0 };
            f[5] = if (fl & F_COMM) != 0 { 1.0 } else { 0.0 };
            f[6] = if (fl & F_PASS) != 0 { 1.0 } else { 0.0 };
            f[7] = (ln as f32 / 120.0).min(2.0);
            f[8] = ((tc_total as f32) * inv_n).min(1.0);
            f[9] = doc_uniq_tpl_ratio;
            f[10] = doc_blank_ratio;
            f[11] = if (fl & F_VEND) != 0 { 1.0 } else { 0.0 };
            f[12] = (indents[i] as f32 / 16.0).min(1.5);
            f[13] = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
            f[18 + cid] = 1.0;

            let (us, uc) = uni_spans[i];
            let cnt = uc as usize;
            let mut mean_idf = 0.0f32;
            let mut max_idf = 0.0f32;
            let mut code_sum_idf = 0.0f32;
            let mut sum_ident_len = 0usize;
            if cnt > 0 && log_n1 > 0.0 {
                cur_gen += 1;
                let mut sum_idf_all = 0.0f32;
                for u in &flat_unis[us as usize..us as usize + cnt] {
                    let sl = u.slot as usize;
                    let idf = idf_of(tok_df[sl]);
                    sum_idf_all += idf;
                    if idf > max_idf {
                        max_idf = idf;
                    }
                    if (u.flags & 1) == 0 {
                        sum_ident_len += u.len as usize;
                    }
                    if seen_gen[sl] != cur_gen {
                        seen_gen[sl] = cur_gen;
                        code_sum_idf += idf;
                    }
                }
                mean_idf = sum_idf_all / (cnt as f32);
            }

            let mut f_cnt_log = 0.0f32;
            let mut f_rank_inv = 0.0f32;
            let mut f_rk = 0.0f32;
            let fidx = parsed_fidx[i];
            if fidx != u32::MAX {
                f[83] = (file_meta[fidx as usize].0 as f32) * inv_n;
            }
            let has_pf = if line_is_pf[i] && fidx != u32::MAX {
                let fi = fidx as usize;
                let f_cnt = file_meta[fi].1 as f32;
                file_ranks[fi] += 1;
                f_cnt_log = ((f_cnt + 1.0).ln() / 5.0).min(1.5);
                f_rank_inv = 1.0 / (file_ranks[fi] as f32);
                f_rk = file_focus_rank[fi];
                true
            } else {
                false
            };

            f[24] = (qctx_unfilt[i] / 4.0).min(2.0);
            f[25] = prox4[i][0];
            f[26] = if (fl & F_ERR) != 0 { 1.0 } else { 0.0 };
            f[27] = if (fl & F_WARN) != 0 { 1.0 } else { 0.0 };
            f[28] = if (fl & F_SUM) != 0 { 1.0 } else { 0.0 };
            f[29] = prox4[i][1];
            f[30] = decl_p;
            f[31] = if i > 0 {
                ((indents[i] as f32 - indents[i - 1] as f32) / 8.0).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            f[32] = (focus_hits[i].unfilt_score / 4.0).min(2.0);
            f[33] = if i > 0 && lens[i - 1] == 0 { 1.0 } else { 0.0 };
            f[34] = if i + 1 < n && lens[i + 1] == 0 { 1.0 } else { 0.0 };
            f[35] = mean_idf;
            f[36] = max_idf;
            f[37] = if occ == 1 { 1.0 } else if occ == 2 { 0.5 } else { 0.0 };
            f[38] = doc_len_log;
            f[39] = if (fl & F_TDOC) != 0 { 1.0 } else { 0.0 };
            f[40] = if (fl & F_DHDR) != 0 { 1.0 } else { 0.0 };
            f[41] = if (fl & F_DCHG) != 0 { 1.0 } else { 0.0 };
            f[42] = if (fl & F_DCTX) != 0 { 1.0 } else { 0.0 };
            f[43] = if (fl & F_DCHG) == 0
                && ((i > 0 && (lflags[i - 1] & F_DCHG) != 0) || (i + 1 < n && (lflags[i + 1] & F_DCHG) != 0))
            {
                1.0
            } else {
                0.0
            };
            f[44] = if (fl & F_CTRL) != 0 { 1.0 } else { 0.0 };
            f[45] = f_cnt_log;
            f[46] = f_rank_inv;
            let prev_ln = if i > 0 { lens[i - 1] } else { 0 };
            let next_ln = if i + 1 < n { lens[i + 1] } else { 0 };
            f[47] = ((prev_ln + next_ln) as f32 / 240.0).min(2.0);
            f[48] = if (fl & F_COMM) == 0 { (code_sum_idf / 6.0).min(2.0) } else { 0.0 };
            f[49] = (sum_ident_len as f32 / 60.0).min(2.0);
            f[50] = (line_pf_scores_v4[i] / 4.0).min(2.0);
            f[51] = (hop1_sc[i] / 2.5).min(2.0);
            f[52] = doc_qctx_hit_rate;
            f[53] = doc_ctx_rate;
            f[54] = if has_pf { f_rk } else { prox4[i][2] };
            f[55] = qctx_richness;
            f[95] = prox4[i][3];
        }

        sig_foc.resize(n, 0.0f32);
        cs.resize(n + 1, 0.0f64);
        cs[0] = 0.0f64;
        let (mut sum_f, mut sum_pf, mut sum_idf, mut sum_len) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let sf = out[i][56] + out[i][57] + 0.5 * out[i][58];
            sig_foc[i] = sf;
            cs[i + 1] = cs[i] + (sf as f64);
            sum_f += sf as f64;
            sum_pf += out[i][59] as f64;
            sum_idf += out[i][48] as f64;
            sum_len += lens[i] as f64;
        }
        let nf64 = n as f64;
        let (mf, mpf, midf, mlen) = (sum_f / nf64, sum_pf / nf64, sum_idf / nf64, sum_len / nf64);
        let (mut vf, mut vpf, mut vidf, mut vlen) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let df = sig_foc[i] as f64 - mf;
            let dp = out[i][59] as f64 - mpf;
            let di = out[i][48] as f64 - midf;
            let dl = lens[i] as f64 - mlen;
            vf += df * df;
            vpf += dp * dp;
            vidf += di * di;
            vlen += dl * dl;
        }
        let (sf_sd, spf_sd, sidf_sd, slen_sd) = (
            (vf / nf64).sqrt() as f32 + 1e-5,
            (vpf / nf64).sqrt() as f32 + 1e-5,
            (vidf / nf64).sqrt() as f32 + 1e-5,
            (vlen / nf64).sqrt() as f32 + 1e-5,
        );

        let subtype = ((n_path_only as f32) - (n_single_grep as f32)) * inv_n;
        for i in 0..n {
            if i > 0 {
                out[i][69] = sig_foc[i - 1];
                out[i][71] = out[i - 1][48];
            }
            if i + 1 < n {
                out[i][70] = sig_foc[i + 1];
                out[i][72] = out[i + 1][48];
                out[i][91] = ((indents[i + 1] as f32 - indents[i] as f32) / 8.0).clamp(-1.0, 1.0);
            }
            if i > 0 && i + 1 < n {
                out[i][78] = sig_foc[i - 1].min(sig_foc[i + 1]);
            }
            let lo3 = i.saturating_sub(3);
            let hi3 = (i + 4).min(n);
            out[i][73] = ((cs[hi3] - cs[lo3]) / ((hi3 - lo3) as f64)) as f32;
            let lo8 = i.saturating_sub(8);
            let hi8 = (i + 9).min(n);
            out[i][74] = ((cs[hi8] - cs[lo8]) / ((hi8 - lo8) as f64)) as f32;
            let mut r3m = 0.0f32;
            for j in lo3..hi3 {
                if sig_foc[j] > r3m {
                    r3m = sig_foc[j];
                }
            }
            out[i][75] = r3m;
            out[i][79] = ((sig_foc[i] - mf as f32) / sf_sd).clamp(-3.0, 3.0) / 3.0;
            out[i][80] = ((out[i][59] - mpf as f32) / spf_sd).clamp(-3.0, 3.0) / 3.0;
            out[i][81] = ((out[i][48] - midf as f32) / sidf_sd).clamp(-3.0, 3.0) / 3.0;
            out[i][82] = ((lens[i] as f32 - mlen as f32) / slen_sd).clamp(-3.0, 3.0) / 3.0;
            if parsed_ln[i] > 0 {
                out[i][84] = (((parsed_ln[i] as f32) + 1.0).ln() / 10.0).min(1.5);
            }
            if i > 0 && parsed_fidx[i] != u32::MAX && parsed_fidx[i] == parsed_fidx[i - 1] {
                out[i][86] = 1.0;
                if parsed_ln[i] > 0 && parsed_ln[i] == parsed_ln[i - 1] + 1 {
                    out[i][85] = 1.0;
                }
            }
            out[i][87] = subtype;
        }

        let mut blk_id = vec![-1i32; n];
        let mut cur_blk = 0i32;
        let mut bi = 0usize;
        while bi < n {
            if (lflags[bi] & F_EMPTY) != 0 {
                bi += 1;
                continue;
            }
            let mut bj = bi;
            let mut bmax = 0.0f32;
            let mut bsum = 0.0f32;
            while bj < n && (lflags[bj] & F_EMPTY) == 0 {
                let v = sig_foc[bj];
                if v > bmax {
                    bmax = v;
                }
                bsum += v;
                blk_id[bj] = cur_blk;
                bj += 1;
            }
            let blen = bj - bi;
            let bmean = bsum / (blen as f32);
            let blen_norm = (((blen as f32) + 1.0).ln() / 4.0).min(1.5);
            for k in bi..bj {
                out[k][76] = bmax;
                out[k][88] = blen_norm;
                out[k][89] = bmean;
            }
            cur_blk += 1;
            bi = bj;
        }

        let mut enclosing_decl_idx = vec![-1i32; n];
        let mut stack: [(usize, f32, usize); 16] = [(0, 0.0, 0); 16];
        let mut sp = 0usize;
        for i in 0..n {
            let fl = lflags[i];
            if (fl & F_EMPTY) != 0 {
                if sp > 0 {
                    let (_, dfoc, didx) = stack[sp - 1];
                    out[i][77] = dfoc;
                    out[i][90] = (-0.15f32 * ((i - didx) as f32)).exp();
                    enclosing_decl_idx[i] = didx as i32;
                }
                continue;
            }
            let ind = indents[i];
            while sp > 0 && stack[sp - 1].0 >= ind {
                sp -= 1;
            }
            if (fl & F_DECL5) != 0 {
                if sp == 16 {
                    stack.copy_within(1..16, 0);
                    sp = 15;
                }
                stack[sp] = (ind, sig_foc[i], i);
                sp += 1;
                out[i][77] = sig_foc[i];
                out[i][90] = 1.0;
                enclosing_decl_idx[i] = i as i32;
            } else if sp > 0 {
                let (_, dfoc, didx) = stack[sp - 1];
                out[i][77] = dfoc;
                out[i][90] = (-0.15f32 * ((i - didx) as f32)).exp();
                enclosing_decl_idx[i] = didx as i32;
            }
        }

        let k1 = 1.5f64;
        let b_bm = 0.75f64;
        let avgdl_w = if has_bm25_q {
            (line_whole_dl[..n].iter().sum::<f64>() / nf64).max(1.0)
        } else {
            1.0
        };
        let avgdl_s = if has_sub_q {
            (line_sub_dl[..n].iter().sum::<f64>() / nf64).max(1.0)
        } else {
            1.0
        };

        bm25.clear();
        bm25.resize(n, 0.0f64);
        sub_bm25.clear();
        sub_bm25.resize(n, 0.0f64);

        if has_bm25_q || has_sub_q {
            for i in 0..n {
                if has_bm25_q {
                    let ws = whole_off[i] as usize;
                    let we = whole_off[i + 1] as usize;
                    if ws < we {
                        let norm_w = k1 * (1.0 - b_bm + b_bm * (line_whole_dl[i] / avgdl_w));
                        let mut acc = 0.0f64;
                        for &(wsl, tf) in &flat_whole[ws..we] {
                            let wu = wsl as usize;
                            if whole_in_q[wu] != 0 {
                                let df = whole_df[wu] as f64;
                                let idf = (1.0 + (nf64 - df + 0.5) / (df + 0.5)).ln();
                                let tff = tf as f64;
                                acc += idf * (tff * (k1 + 1.0)) / (tff + norm_w);
                            }
                        }
                        bm25[i] = acc;
                    }
                }
                if has_sub_q {
                    let ss = sub_off[i] as usize;
                    let se = sub_off[i + 1] as usize;
                    if ss < se {
                        let norm_s = k1 * (1.0 - b_bm + b_bm * (line_sub_dl[i] / avgdl_s));
                        let mut acc_s = 0.0f64;
                        let mut sw_max = 0.0f64;
                        let mut sw_sum = 0.0f64;
                        for &(ssl, tf) in &flat_sub[ss..se] {
                            let su = ssl as usize;
                            if sub_in_q[su] != 0 {
                                let df = sub_df[su] as f64;
                                let idf = (1.0 + (nf64 - df + 0.5) / (df + 0.5)).ln();
                                let tff = tf as f64;
                                acc_s += idf * (tff * (k1 + 1.0)) / (tff + norm_s);
                                let inv_df = 1.0 / df.max(1.0);
                                if inv_df > sw_max {
                                    sw_max = inv_df;
                                }
                                sw_sum += inv_df;
                            }
                        }
                        sub_bm25[i] = acc_s;
                        out[i][105] = sw_max as f32;
                        out[i][106] = (sw_sum.min(3.0) / 3.0) as f32;
                    }
                }
            }
        }

        let mut ne_cnt = 0usize;
        let mut bm_sum = 0.0f64;
        let mut sub_sum = 0.0f64;
        let mut bm_max = 0.0f64;
        let mut sub_max = 0.0f64;
        for i in 0..n {
            if bm25[i] > bm_max {
                bm_max = bm25[i];
            }
            if sub_bm25[i] > sub_max {
                sub_max = sub_bm25[i];
            }
            if (lflags[i] & F_EMPTY) == 0 {
                ne_cnt += 1;
                bm_sum += bm25[i];
                sub_sum += sub_bm25[i];
            }
        }
        let (bm_mean, bm_std, sub_mean, sub_std) = if ne_cnt > 0 && (bm_max > 0.0 || sub_max > 0.0) {
            let nef = ne_cnt as f64;
            let bmm = bm_sum / nef;
            let sbm = sub_sum / nef;
            let mut bmv = 0.0f64;
            let mut sbv = 0.0f64;
            for i in 0..n {
                if (lflags[i] & F_EMPTY) == 0 {
                    let db = bm25[i] - bmm;
                    let ds = sub_bm25[i] - sbm;
                    bmv += db * db;
                    sbv += ds * ds;
                }
            }
            (bmm, (bmv / nef).sqrt(), sbm, (sbv / nef).sqrt())
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        if bm_max > 0.0 || sub_max > 0.0 {
            for i in 0..n {
                out[i][96] = ((bm25[i].ln_1p() * 0.5).min(2.0)) as f32;
                out[i][97] = (((bm25[i] - bm_mean) / (bm_std + 1e-4)).clamp(-3.0, 3.0) / 3.0) as f32;
                if bm_max > 0.0 {
                    out[i][98] = (bm25[i] / bm_max) as f32;
                }
                out[i][99] = ((sub_bm25[i].ln_1p() * 0.5).min(2.0)) as f32;
                out[i][100] = (((sub_bm25[i] - sub_mean) / (sub_std + 1e-4)).clamp(-3.0, 3.0) / 3.0) as f32;
                if sub_max > 0.0 {
                    out[i][101] = (sub_bm25[i] / sub_max) as f32;
                }
            }
        }

        bm_comb.resize(n, 0.0f64);
        let mut bm_comb_max = 0.0f64;
        if bm_max > 0.0 || sub_max > 0.0 {
            for i in 0..n {
                let v = bm25[i] + 0.75 * sub_bm25[i];
                bm_comb[i] = v;
                if v > bm_comb_max {
                    bm_comb_max = v;
                }
            }
        }
        hop2_sum.clear();
        hop2_sum.resize(n, 0.0f64);
        top3_seeds.clear();
        top3_seeds.resize(n, false);
        if bm_comb_max > 0.0 {
            let anchor_k = (n / 25).clamp(3, 8);
            let mut top_idx = [0usize; 8];
            let mut top_len = 0usize;
            for idx in 0..n {
                let v = bm_comb[idx];
                if top_len < anchor_k || v > bm_comb[top_idx[top_len - 1]] {
                    let mut pos = top_len.min(anchor_k - 1);
                    if top_len < anchor_k {
                        top_len += 1;
                    }
                    while pos > 0 && v > bm_comb[top_idx[pos - 1]] {
                        top_idx[pos] = top_idx[pos - 1];
                        pos -= 1;
                    }
                    top_idx[pos] = idx;
                }
            }
            for &idx in &top_idx[..top_len.min(3)] {
                if bm_comb[idx] > 0.0 {
                    top3_seeds[idx] = true;
                }
            }
            let max_hop_df = 3usize.max(n / 10);
            anchor_w.clear();
            anchor_w.resize(sub_df.len(), 0.0f64);
            let mut any_w = false;
            let thr_a = 0.20 * bm_comb_max;
            for &ai in &top_idx[..top_len] {
                if bm_comb[ai] < thr_a {
                    break;
                }
                let rel = bm_comb[ai] / bm_comb_max;
                let ss = sub_off[ai] as usize;
                let se = sub_off[ai + 1] as usize;
                for &(ssl, _) in &flat_sub[ss..se] {
                    let su = ssl as usize;
                    if sub_in_q[su] == 0 && sub_is_digits[su] == 0 {
                        let df_u = sub_df[su] as usize;
                        if df_u >= 2 && df_u <= max_hop_df {
                            let df_f = df_u as f64;
                            let idf_u = (1.0 + (nf64 - df_f + 0.5) / (df_f + 0.5)).ln();
                            let w_val = rel * idf_u;
                            if w_val > anchor_w[su] {
                                anchor_w[su] = w_val;
                                any_w = true;
                            }
                        }
                    }
                }
            }
            if any_w {
                let mut hop2_max = 0.0f64;
                for i in 0..n {
                    if (lflags[i] & F_EMPTY) != 0 {
                        continue;
                    }
                    let ss = sub_off[i] as usize;
                    let se = sub_off[i + 1] as usize;
                    let mut acc_h = 0.0f64;
                    for &(ssl, _) in &flat_sub[ss..se] {
                        acc_h += anchor_w[ssl as usize];
                    }
                    hop2_sum[i] = acc_h;
                    if acc_h > hop2_max {
                        hop2_max = acc_h;
                    }
                }
                if hop2_max > 0.0 {
                    for i in 0..n {
                        out[i][107] = ((hop2_sum[i].ln_1p() * 0.5).min(2.0)) as f32;
                        out[i][108] = (hop2_sum[i] / hop2_max) as f32;
                    }
                    if n > 1 {
                        for i in 0..n {
                            let lo = i.saturating_sub(3);
                            let hi = (i + 4).min(n);
                            let mut mx = 0.0f32;
                            for j in lo..hi {
                                if j != i && out[j][108] > mx {
                                    mx = out[j][108];
                                }
                            }
                            out[i][109] = mx;
                        }
                    }
                }
            }
        }

        let nb = ne_cnt.max(1);
        let doc_shape: u8 = if (n_diff_shape >= 2 && n_diff_shape * 100 >= nb * 12) || (v4_cid == 4 && n_diff_shape >= 1) {
            1
        } else if n_struct_shape >= 3 && n_struct_shape * 100 >= nb * 45 && n_code_shape * 100 < nb * 25 {
            3
        } else if n_ts_shape * 100 >= nb * 20 || (n_log_shape * 100 >= nb * 30 && n_code_shape * 100 < nb * 25) {
            2
        } else if n_code_shape * 100 >= nb * 18 || (n_code_shape >= n_prose_shape && n_code_shape >= 2) {
            0
        } else {
            4
        };
        let route_id = dispatch_route_v6(raw_cid, doc_shape);

        nearest_inv_dist_v6_into(&top3_seeds[..n], prox_dist, prox_top);
        nearest_inv_dist_v6_into(&is_err_or_warn_or_pl[..n], prox_dist, prox_err);
        nearest_inv_dist_v6_into(&is_real_diff[..n], prox_dist, prox_diff);
        if cur_blk > 0 {
            blk_max_bm.clear();
            blk_max_bm.resize(cur_blk as usize, 0.0f32);
            for i in 0..n {
                let b = blk_id[i];
                if b >= 0 {
                    let v = out[i][98].max(out[i][101]);
                    if v > blk_max_bm[b as usize] {
                        blk_max_bm[b as usize] = v;
                    }
                }
            }
            for i in 0..n {
                let b = blk_id[i];
                if b >= 0 {
                    out[i][121] = blk_max_bm[b as usize];
                }
            }
        }

        let total_doc_bytes = (line_bytes.iter().map(|&x| x as u64).sum::<u64>()).max(1) as f64;
        run_lens.resize(n, 1);
        let mut ri = 0usize;
        while ri < n {
            let mut rj = ri + 1;
            let ts = v6_tpl_slot[ri];
            while rj < n && v6_tpl_slot[rj] == ts {
                rj += 1;
            }
            let rl = (rj - ri) as u32;
            for k in ri..rj {
                run_lens[k] = rl;
            }
            ri = rj;
        }
        let shape_idx = 112 + (doc_shape as usize);
        for i in 0..n {
            out[i][shape_idx] = 1.0;
            out[i][120] = prox_top[i];
            out[i][122] = prox_err[i];
            out[i][123] = prox_diff[i];
            out[i][124] = (((100.0 * ((line_bytes[i] as f64) + 1.0) / total_doc_bytes).ln_1p() / 2.5).min(2.0)) as f32;
            let tc = v6_tpl_counts[v6_tpl_slot[i] as usize].max(1);
            out[i][125] = (1.0f64 / (tc as f64)) as f32;
            if (lflags[i] & F_EMPTY) == 0 && v6_tpl_occ[i] == tc {
                out[i][126] = 1.0;
            }
            out[i][127] = (((run_lens[i] as f64).ln_1p() / 4.0).min(1.5)) as f32;
        }

        let p2_sub_ids: Vec<u32> = flat_sub.iter().map(|&(sl, _)| sl).collect();
        let p2_sub_skip: Vec<u8> = sub_in_q
            .iter()
            .zip(sub_is_digits.iter())
            .map(|(&a, &b)| if a != 0 || b != 0 { 1u8 } else { 0u8 })
            .collect();

        sc.maybe_trim();

        DocFeaturesV6 {
            dense: out,
            focus_hits,
            route_id,
            doc_shape,
            ha_buckets,
            ha_spans,
            hs_buckets,
            hs_spans,
            hb_buckets,
            hb_spans,
            path_buckets,
            path_spans,
            line_path_idx,
            tpl_slot: v6_tpl_slot,
            blk_id,
            enclosing_decl_idx,
            line_bytes,
            p2_sub_ids,
            p2_sub_off: sub_off,
            p2_sub_df: sub_df,
            p2_sub_skip,
        }
    })
}

fn build_standalone_v6_doc(
    ha_lines: &[&str],
    trim_lines: &[&str],
    feats: &[[f32; DENSE_DIM_V4]],
    category_id: u8,
) -> DocFeaturesV6 {
    let n = feats.len();
    let raw_cid = category_id.min(7);
    let mut dense = vec![[0.0f32; DENSE_DIM_V6]; n];
    let mut ha_buckets = Vec::with_capacity(n * 16);
    let mut ha_spans = Vec::with_capacity(n);
    let mut hs_buckets = Vec::with_capacity(n * 16);
    let mut hs_spans = Vec::with_capacity(n);
    let mut hb_buckets = Vec::with_capacity(n * 12);
    let mut hb_spans = Vec::with_capacity(n);
    let mut line_bytes = Vec::with_capacity(n);

    let ptr = feats.as_ptr() as usize;
    let fp = f56_fingerprint(feats);
    let cid5 = category_id.min(5);
    let mut copied_v5 = false;
    LAST_V5_DOC.with(|cell| {
        if let Some(ref entry) = *cell.borrow() {
            if entry.ptr == ptr && entry.len == n && entry.cid == cid5 && entry.fp == fp {
                for i in 0..n {
                    dense[i][..DENSE_DIM_V5].copy_from_slice(&entry.doc.dense[i]);
                }
                copied_v5 = true;
            }
        }
    });
    if !copied_v5 {
        for i in 0..n {
            dense[i][..DENSE_DIM_V4].copy_from_slice(&feats[i]);
        }
    }

    for i in 0..n {
        let sa = ha_buckets.len() as u32;
        let ss = hs_buckets.len() as u32;
        let sb = hb_buckets.len() as u32;
        let (ca, cs_c, cb) = emit_v6_line_hashes(
            ha_lines[i],
            trim_lines[i],
            &mut ha_buckets,
            &mut hs_buckets,
            &mut hb_buckets,
        );
        ha_spans.push((sa, ca));
        hs_spans.push((ss, cs_c));
        hb_spans.push((sb, cb));
        line_bytes.push(ha_lines[i].len() as u32);
    }

    DocFeaturesV6 {
        dense,
        focus_hits: Vec::new(),
        route_id: dispatch_route_v6(raw_cid, 0),
        doc_shape: 0,
        ha_buckets,
        ha_spans,
        hs_buckets,
        hs_spans,
        hb_buckets,
        hb_spans,
        path_buckets: Vec::new(),
        path_spans: vec![(0, 0)],
        line_path_idx: vec![0; n],
        tpl_slot: vec![0; n],
        blk_id: vec![-1; n],
        enclosing_decl_idx: vec![-1; n],
        line_bytes,
        p2_sub_ids: Vec::new(),
        p2_sub_off: vec![0; n + 1],
        p2_sub_df: Vec::new(),
        p2_sub_skip: Vec::new(),
    }
}

pub(crate) fn parse_grep_line_v4(line: &str) -> Option<(&str, &str)> {
    parse_grep_line_v5_with_ln(line).map(|(fp, _, rest)| (fp, rest))
}

#[inline(always)]
fn parse_grep_line_v5_with_ln(line: &str) -> Option<(&str, u32, &str)> {
    let b = line.as_bytes();
    let n = b.len();
    if n < 2 || b[0] == b' ' {
        return None;
    }
    let lim = n.min(241);
    let mut c1 = 0usize;
    let mut found = false;
    while c1 < lim {
        let ch = b[c1];
        if ch == b':' {
            found = true;
            break;
        }
        if ch == b' ' {
            return None;
        }
        c1 += 1;
    }
    if !found || c1 == 0 {
        return None;
    }
    let left = &line[..c1];
    let rest = &line[c1 + 1..];
    if c1 <= 7 && left.bytes().all(|x| x.is_ascii_digit()) {
        return Some(("<file>", left.parse::<u32>().unwrap_or(0), rest));
    }
    if let Some(c2) = rest.find(':') {
        if c2 > 0 && c2 <= 8 && rest[..c2].bytes().all(|x| x.is_ascii_digit()) {
            return Some((left, rest[..c2].parse::<u32>().unwrap_or(0), &rest[c2 + 1..]));
        }
    }
    if left.contains('/') || left.contains('.') {
        return Some((left, 0, rest));
    }
    None
}

#[inline(always)]
fn parse_grep_ctx_v5(line: &str) -> Option<(&str, u32)> {
    let b = line.as_bytes();
    let n = b.len();
    if n < 2 || b[0] == b' ' {
        return None;
    }
    if line == "--" {
        return Some(("", 0));
    }
    let limit = n.min(240);
    let mut i = 1usize;
    let mut has_path_char = b[0] == b'/' || b[0] == b'.';
    while i < limit {
        let ch = b[i];
        if ch == b' ' {
            return None;
        }
        if ch == b'-' {
            let mut j = i + 1;
            while j < n && (j - i - 1) < 8 && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j < n && b[j] == b'-' && has_path_char {
                let left = &line[..i];
                let ln = line[i + 1..j].parse::<u32>().unwrap_or(0);
                return Some((left, ln));
            }
        } else if ch == b'/' || ch == b'.' {
            has_path_char = true;
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn is_bare_file_path_line(ft: &str) -> bool {
    if ft.is_empty() || ft.len() > 220 || ft.bytes().any(|b| matches!(b, b' ' | b'\t' | b':')) {
        return false;
    }
    if ft.contains('/') {
        return true;
    }
    if let Some((_, ext)) = ft.rsplit_once('.') {
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "py" | "rs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "go" | "java"
                | "c" | "h" | "cpp" | "hpp" | "json" | "yaml" | "yml" | "toml" | "md"
                | "rst" | "lock" | "log" | "txt" | "sh" | "sql" | "csv" | "xml"
                | "svelte" | "vue"
        )
    } else {
        false
    }
}

#[inline(always)]
fn count_sub_bytes(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || hay.len() < needle.len() {
        return 0;
    }
    let mut cnt = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            cnt += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    cnt
}

#[inline(always)]
fn has_fixture_sub(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 8 {
        return false;
    }
    let low = s.to_ascii_lowercase();
    low.contains("fixtures/")
        || low.contains("testdata/")
        || low.contains("__fixtures__/")
        || low.contains("/fixture/")
}

#[inline(always)]
fn has_path_lineno(ft: &str, low: &str) -> bool {
    if ft.contains("--> ") && ft.contains(':') {
        return true;
    }
    if let Some(idx) = low.find("line ") {
        if low.as_bytes().get(idx + 5).map_or(false, |b| b.is_ascii_digit()) {
            return true;
        }
    }
    let b = ft.as_bytes();
    let n = b.len();
    let mut i = 2usize;
    while i + 1 < n {
        if b[i] == b':' && b[i + 1].is_ascii_digit() {
            let start = i.saturating_sub(6);
            for k in (start..i).rev() {
                if b[k] == b'.' {
                    let elen = i - k - 1;
                    if (1..=5).contains(&elen) && b[k + 1..i].iter().all(|c| c.is_ascii_alphabetic()) {
                        return true;
                    }
                    break;
                }
            }
        }
        i += 1;
    }
    false
}

fn is_test_or_doc_path_lower(low: &str) -> bool {
    low.starts_with("test/")
        || low.starts_with("tests/")
        || low.starts_with("docs/")
        || low.starts_with("doc/")
        || low.contains("/test/")
        || low.contains("/tests/")
        || low.contains("/__tests__/")
        || low.contains("_test.")
        || low.contains(".test.")
        || low.contains(".spec.")
        || low.ends_with(".md")
        || low.ends_with(".rst")
        || low.ends_with(".txt")
}

fn is_test_or_doc_path_v4(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    is_test_or_doc_path_lower(&low)
}

struct V5LineSigs {
    err: bool,
    warn: bool,
    sum: bool,
    pass_noise: bool,
    vendor: bool,
    ctrl: bool,
    boiler_help: bool,
    fixture: bool,
    test_doc: bool,
    has_colon: bool,
    has_line_num: bool,
    has_quote: bool,
    waste_path: bool,
}

#[inline(always)]
fn scan_v5_all_sigs(low: &str, orig_t: &str) -> V5LineSigs {
    let b = low.as_bytes();
    let ob = orig_t.as_bytes();
    let n = b.len();
    let mut err = low == "fail";
    let mut warn = false;
    let mut sum = false;
    let mut pass_noise = low.ends_with("... ok")
        || low.starts_with("compiling ")
        || low.starts_with("downloading ")
        || low.starts_with("collecting ")
        || low.starts_with("fresh ")
        || low.starts_with("using cached ")
        || low.starts_with("requirement already satisfied")
        || low.starts_with("✓")
        || low.starts_with("✔")
        || low.starts_with("pass ")
        || low.starts_with("pass\t")
        || low.starts_with("--- pass")
        || low.starts_with("ok  \t");
    let mut vendor = false;
    let mut ctrl = false;
    let mut boiler_help = false;
    let mut fixture = false;
    let mut test_doc = low.starts_with("test/")
        || low.starts_with("tests/")
        || low.starts_with("docs/")
        || low.starts_with("doc/")
        || low.ends_with(".md")
        || low.ends_with(".rst")
        || low.ends_with(".txt");
    let mut has_colon = false;
    let mut has_line_num = false;
    let mut has_quote = false;
    let mut waste_path = false;
    let same_len = ob.len() == n;
    let mut i = 0usize;
    while i < n {
        let r = &b[i..];
        match b[i] {
            b':' => {
                has_colon = true;
            }
            b'"' | b'\'' => {
                has_quote = true;
            }
            b'l' => {
                if !has_line_num && r.len() >= 6 && r.starts_with(b"line ") && r[5].is_ascii_digit() {
                    has_line_num = true;
                }
            }
            b'e' => {
                if !err
                    && (r.starts_with(b"error")
                        || r.starts_with(b"exception")
                        || r.starts_with(b"err[")
                        || r.starts_with(b"e   "))
                {
                    err = true;
                }
                if !ctrl && r.starts_with(b"expect(") {
                    ctrl = true;
                }
                if !ctrl && same_len && ob[i] == b'E' && ob[i..].starts_with(b"Err(") {
                    ctrl = true;
                }
                if !boiler_help && r.starts_with(b"extracting:") {
                    boiler_help = true;
                }
            }
            b'o' => {
                if !ctrl && same_len && ob[i] == b'O' && ob[i..].starts_with(b"Ok(") {
                    ctrl = true;
                }
            }
            b'f' => {
                if !err
                    && (r.starts_with(b"failed")
                        || r.starts_with(b"failure")
                        || r.starts_with(b"fatal")
                        || r.starts_with(b"fail\t")
                        || r.starts_with(b"fail "))
                {
                    err = true;
                }
                if !sum && r.starts_with(b"finished in") {
                    sum = true;
                }
                if !boiler_help && r.starts_with(b"for more information") {
                    boiler_help = true;
                }
                if !fixture && r.starts_with(b"fixtures/") {
                    fixture = true;
                }
            }
            b'-' => {
                if !err && r.starts_with(b"--- fail") {
                    err = true;
                }
            }
            0xE2 => {
                if !err && r.starts_with("✗".as_bytes()) {
                    err = true;
                }
            }
            0xC3 => {
                if !err && r.starts_with("× ".as_bytes()) {
                    err = true;
                }
            }
            b't' => {
                if !err
                    && (r.starts_with(b"traceback")
                        || r.starts_with(b"timeout")
                        || r.starts_with(b"timed out"))
                {
                    err = true;
                }
                if !sum
                    && (r.starts_with(b"total ")
                        || r.starts_with(b"test result:")
                        || r.starts_with(b"tests run:"))
                {
                    sum = true;
                }
                if !ctrl && r.starts_with(b"throw ") {
                    ctrl = true;
                }
                if !boiler_help
                    && (r.starts_with(b"tracemalloc") || r.starts_with(b"to see a list of scripts"))
                {
                    boiler_help = true;
                }
                if !fixture && r.starts_with(b"testdata/") {
                    fixture = true;
                }
            }
            b'p' => {
                if !err && r.starts_with(b"panic") {
                    err = true;
                }
                if !ctrl && r.starts_with(b"panic!(") {
                    ctrl = true;
                }
                if !pass_noise && r.starts_with(b"passed") {
                    pass_noise = true;
                }
                if !vendor && r.starts_with(b"package-lock.json") {
                    vendor = true;
                }
                if !waste_path && r.starts_with(b"pnpm-lock.yaml") {
                    waste_path = true;
                }
            }
            b'c' => {
                if !err && (r.starts_with(b"critical") || r.starts_with(b"cannot ")) {
                    err = true;
                }
                if !warn && r.starts_with(b"caution") {
                    warn = true;
                }
                if !vendor && r.starts_with(b"cargo.lock") {
                    vendor = true;
                }
                if !ctrl && r.starts_with(b"continue") {
                    ctrl = true;
                }
            }
            b's' => {
                if !err && r.starts_with(b"segfault") {
                    err = true;
                }
                if !sum && r.starts_with(b"summary") {
                    sum = true;
                }
            }
            b'a' => {
                if !err && r.starts_with(b"assertion") {
                    err = true;
                }
                if !ctrl && r.starts_with(b"assert") {
                    ctrl = true;
                }
            }
            b'd' => {
                if !err && r.starts_with(b"denied") {
                    err = true;
                }
                if !warn && r.starts_with(b"deprecated") {
                    warn = true;
                }
            }
            b'r' => {
                if !err && r.starts_with(b"refused") {
                    err = true;
                }
                if !warn && r.starts_with(b"retry") {
                    warn = true;
                }
                if !sum && r.starts_with(b"results:") {
                    sum = true;
                }
                if !ctrl
                    && (r.starts_with(b"return ")
                        || r.starts_with(b"return;")
                        || r.starts_with(b"raise "))
                {
                    ctrl = true;
                }
                if !boiler_help
                    && (r.starts_with(b"re-run maven") || r.starts_with(b"rust_backtrace"))
                {
                    boiler_help = true;
                }
            }
            b'n' => {
                if !err && r.starts_with(b"not found") {
                    err = true;
                }
                if !vendor && r.starts_with(b"node_modules/") {
                    vendor = true;
                }
            }
            b'u' => {
                if !err && r.starts_with(b"unable to") {
                    err = true;
                }
            }
            b'w' => {
                if !warn && r.starts_with(b"warn") {
                    warn = true;
                }
            }
            b'y' => {
                if !ctrl && r.starts_with(b"yield ") {
                    ctrl = true;
                }
                if !waste_path && r.starts_with(b"yarn.lock") {
                    waste_path = true;
                }
            }
            b'i' => {
                if !boiler_help && r.starts_with(b"inflating:") {
                    boiler_help = true;
                }
            }
            b'h' => {
                if !boiler_help && r.starts_with(b"have detailed explanations") {
                    boiler_help = true;
                }
            }
            b'[' => {
                if !boiler_help && r.starts_with(b"[help 1]") {
                    boiler_help = true;
                }
            }
            b'0' => {
                if !boiler_help && (r.starts_with(b"0 failed") || r.starts_with(b"0 errors")) {
                    boiler_help = true;
                }
            }
            b'_' => {
                if !fixture && r.starts_with(b"__fixtures__/") {
                    fixture = true;
                }
                if !test_doc && r.starts_with(b"_test.") {
                    test_doc = true;
                }
                if !waste_path && r.starts_with(b"__pycache__") {
                    waste_path = true;
                }
            }
            b'/' => {
                if !vendor && (r.starts_with(b"/target/") || r.starts_with(b"/dist/")) {
                    vendor = true;
                }
                if !fixture && r.starts_with(b"/fixture/") {
                    fixture = true;
                }
                if !test_doc
                    && (r.starts_with(b"/test/")
                        || r.starts_with(b"/tests/")
                        || r.starts_with(b"/__tests__/"))
                {
                    test_doc = true;
                }
            }
            b'.' => {
                if !vendor && r.starts_with(b".min.js") {
                    vendor = true;
                }
                if !test_doc && (r.starts_with(b".test.") || r.starts_with(b".spec.")) {
                    test_doc = true;
                }
                if !waste_path && (r.starts_with(b".egg-info") || r.starts_with(b".ds_store")) {
                    waste_path = true;
                }
            }
            b' ' => {
                if !sum && (r.starts_with(b" passed") || r.starts_with(b" failed")) {
                    sum = true;
                }
            }
            b'b' => {
                if !sum && (r.starts_with(b"build success") || r.starts_with(b"build failure")) {
                    sum = true;
                }
                if !ctrl && r.starts_with(b"break") {
                    ctrl = true;
                }
            }
            b'#' => {
                if !sum
                    && (r.starts_with(b"# pass")
                        || r.starts_with(b"# fail")
                        || r.starts_with(b"# tests"))
                {
                    sum = true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if !same_len && !ctrl && (orig_t.contains("Err(") || orig_t.contains("Ok(")) {
        ctrl = true;
    }
    V5LineSigs {
        err,
        warn,
        sum,
        pass_noise,
        vendor,
        ctrl,
        boiler_help,
        fixture,
        test_doc,
        has_colon,
        has_line_num,
        has_quote,
        waste_path,
    }
}

#[inline(always)]
fn is_decl_prefix(t: &str) -> bool {
    let b = t.as_bytes();
    if b.len() < 3 {
        return false;
    }
    match b[0] {
        b'd' => t.starts_with("def "),
        b'a' => t.starts_with("async def ") || t.starts_with("async fn "),
        b'c' => t.starts_with("class "),
        b'f' => t.starts_with("fn ") || t.starts_with("func ") || t.starts_with("function "),
        b'p' => {
            t.starts_with("pub fn ")
                || t.starts_with("pub async fn ")
                || t.starts_with("pub(crate) fn ")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
                || t.starts_with("pub trait ")
        }
        b's' => t.starts_with("struct "),
        b'e' => {
            t.starts_with("enum ")
                || t.starts_with("export function ")
                || t.starts_with("export default ")
                || t.starts_with("export class ")
                || t.starts_with("export interface ")
                || t.starts_with("export type ")
                || t.starts_with("export const ")
        }
        b't' => t.starts_with("trait ") || t.starts_with("type "),
        b'i' => t.starts_with("impl ") || t.starts_with("impl<") || t.starts_with("interface "),
        _ => false,
    }
}

#[inline(always)]
fn is_decl_v5(t: &str, is_d4: bool) -> bool {
    if is_d4 {
        return true;
    }
    if t.is_empty() {
        return false;
    }
    if t.starts_with('@')
        || t.starts_with("#[")
        || t.starts_with("describe(")
        || t.starts_with("it(")
        || t.starts_with("test(")
        || t.starts_with("macro_rules!")
        || t.starts_with("pub(super) ")
        || t.starts_with("const fn ")
        || t.starts_with("unsafe fn ")
    {
        return true;
    }
    if t.starts_with("public ")
        || t.starts_with("private ")
        || t.starts_with("protected ")
        || t.starts_with("static ")
        || t.starts_with("final ")
        || t.starts_with("abstract ")
        || t.starts_with("synchronized ")
    {
        return t.contains('(')
            || t.contains('{')
            || t.contains("class ")
            || t.contains("interface ")
            || t.contains("enum ")
            || t.contains("record ");
    }
    if (t.starts_with("const ") || t.starts_with("let ") || t.starts_with("export const ")) && t.contains("=>") {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::Session;

    fn run_golden_case(
        name: &str,
        cid: u8,
        obs_path: Option<&str>,
        qctx: &[&str],
        command: Option<&str>,
        lines: &[&str],
        target_idx: usize,
        exp_f: &[f32; DENSE_DIM_V4],
        exp_ha: &[usize],
        exp_hb: &[usize],
        exp_xu8: &[u8; IN_DIM_V4],
        exp_logit: f32,
        exp_prob: f32,
    ) -> f32 {
        let model = SalienceModel::load_embedded();
        assert!(model.loaded, "Embedded model must load");
        if model.version != 4 {
            return 0.0;
        }
        assert_eq!(model.h1_dim, 96);
        assert_eq!(model.n_obliv_trees, 32);

        let mut qctx_sess = Session::load(&format!("parm_v4_qctx_{}", name));
        for &q in qctx {
            qctx_sess.boost_focus_from_text(q, 1.0);
        }
        let mut full_sess = Session::load(&format!("parm_v4_full_{}", name));
        for &q in qctx {
            full_sess.boost_focus_from_text(q, 1.0);
        }
        if let Some(cmd) = command {
            full_sess.boost_focus_from_text(cmd, 1.0);
        }
        if let Some(op) = obs_path {
            if cid != 0 {
                full_sess.boost_focus_from_text(op, 1.0);
            }
        }

        let doc_focus = full_sess.build_doc_focus(lines);
        let qctx_focus = qctx_sess.build_doc_focus(lines);
        let feats = extract_doc_dense_features_v4(lines, &doc_focus, Some(&qctx_focus), cid, obs_path);
        let dvec = &feats[target_idx];
        for k in 0..DENSE_DIM_V4 {
            let diff = (dvec[k] - exp_f[k]).abs();
            assert!(diff < 1e-4, "[{}] f[{}] mismatch: rust={} expected={} diff={}", name, k, dvec[k], exp_f[k], diff);
        }

        let allow_bare = if cid == 0 { detect_colon_numbered(lines) } else { false };
        let raw_line = lines[target_idx];
        let (ha_line, code_line) = match cid {
            0 => {
                let c = strip_line_prefix_ex(raw_line, allow_bare).1;
                (c, c)
            }
            1 => {
                let c = parse_grep_line_v4(raw_line).map_or(raw_line, |(_, c)| c);
                (raw_line, c)
            }
            _ => (raw_line, raw_line),
        };
        let mut ha_idxs = Vec::new();
        for_each_tier_a_hash(ha_line, model.hb_a_mask, MAX_EMITS_A, |idx| ha_idxs.push(idx));
        assert_eq!(ha_idxs, exp_ha, "[{}] ha_idxs mismatch", name);

        let mut hb_idxs = Vec::new();
        for_each_tier_b_hash(code_line.trim(), model.hb_b_mask, MAX_EMITS_B, |idx| hb_idxs.push(idx));
        assert_eq!(hb_idxs, exp_hb, "[{}] hb_idxs mismatch", name);

        let xu8 = model.build_quantized_input(ha_line, code_line.trim(), dvec);
        assert_eq!(&xu8, exp_xu8, "[{}] xu8 mismatch", name);

        let z_dispatch = model.score_logit_from_xu8(dvec, &xu8, cid);
        let z_scalar = model.score_logit_from_xu8_scalar(dvec, &xu8, cid);
        assert!((z_dispatch - z_scalar).abs() < 1e-6);
        let logit_diff = (z_dispatch - exp_logit).abs();
        assert!(logit_diff < 1e-4, "[{}] logit mismatch: rust={} exp={}", name, z_dispatch, exp_logit);

        let prob = model.score_line_v4_parts(ha_line, code_line.trim(), dvec, cid);
        assert!((prob - exp_prob).abs() < 1e-5);
        logit_diff
    }

    #[test]
    fn golden_parity_case_1_file_read_numbered_decl() {
        let exp_f: [f32; DENSE_DIM_V4] = [
            1.936611, 1.0, 0.851852, 1.0, 0.0, 0.0, 0.0, 0.666667, 0.111111, 1.0, 0.333333, 0.0,
            0.0, 0.375, 0.025, 0.05, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.640273, 0.69897, 1.0, 0.287823, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.1375, 0.960409, 0.966667, 1.805782, 0.418303, 0.444444,
            0.111111, 1.0, 0.575646,
        ];
        let exp_ha = [
            13860, 5365, 13313, 13855, 4614, 7166, 7035, 12870, 3434, 5145, 8338, 4791, 4282, 5789,
            15262, 15158, 1973, 13721, 11697, 9970, 19, 14532, 4382, 14542, 11523, 15080, 8956,
            10298, 7035, 15662, 15645, 4350,
        ];
        let exp_hb = [
            5087, 2029, 8052, 7036, 7172, 7098, 5283, 4295, 609, 6186, 1415, 7932, 5182, 2336,
            3714, 4511, 4279, 7411, 2336, 1974, 885,
        ];
        let exp_xu8: [u8; IN_DIM_V4] = [
            94, 64, 59, 64, 32, 32, 32, 53, 36, 64, 43, 32, 32, 44, 33, 34, 64, 32, 64, 32, 32, 32,
            32, 32, 96, 64, 64, 32, 32, 64, 64, 32, 96, 64, 32, 52, 54, 64, 41, 32, 32, 32, 32, 32,
            32, 32, 32, 36, 63, 63, 90, 45, 46, 36, 64, 50, 28, 36, 36, 28, 29, 35, 35, 29,
        ];
        run_golden_case(
            "file_read_numbered_decl",
            0,
            Some("src/server/idle_timeout.rs"),
            &["IdleTimeoutHandler", "handle_timeout", "src/server/idle_timeout.rs"],
            None,
            &[
                "10\t// Idle timeout module",
                "11\tuse std::time::Duration;",
                "12\t",
                "13\tpub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {",
                "14\t    if self.elapsed > self.max_idle {",
                "15\t        return Err(IdleTimeoutError::Expired(conn_id));",
                "16\t    }",
                "17\t    Ok(())",
                "18\t}",
            ],
            3,
            &exp_f,
            &exp_ha,
            &exp_hb,
            &exp_xu8,
            1.942182,
            0.874592,
        );
    }

    #[test]
    fn golden_parity_case_2_search_grep_def_hit() {
        let exp_f: [f32; DENSE_DIM_V4] = [
            0.589696, 1.0, 0.882353, 1.0, 0.0, 0.0, 0.0, 0.666667, 0.333333, 1.0, 0.0, 0.0, 0.0625,
            0.5, 0.025, 0.05, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.015234, 1.0, 1.0, 0.0, 0.0,
            1.0, 1.0, 0.0, 0.311719, 0.0, 0.0, 0.444444, 0.5, 1.0, 0.173287, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.219722, 0.5, 0.320833, 0.666667, 0.966667, 1.780439, 0.0, 1.0, 1.0, 1.0,
            0.51986,
        ];
        let exp_ha = [
            8649, 7890, 16303, 3151, 2968, 7999, 8197, 10298, 7035, 15645, 3434, 15890, 10809,
            14149, 14399, 13860, 653, 5365, 13313, 13855, 4614, 7166, 7035, 12870, 3434, 5145,
            8338, 4791, 4282, 5789, 15262, 15158,
        ];
        let exp_hb = [
            5087, 2029, 8052, 7036, 7172, 7098, 5283, 4295, 609, 6186, 1415, 7932, 5182, 2336,
            3714, 4511, 4279, 7411, 2336, 1974, 885,
        ];
        let exp_xu8: [u8; IN_DIM_V4] = [
            51, 64, 60, 64, 32, 32, 32, 53, 43, 64, 32, 32, 34, 48, 33, 34, 64, 32, 32, 64, 32, 32,
            32, 32, 32, 64, 64, 32, 32, 64, 64, 32, 42, 32, 32, 46, 48, 64, 38, 32, 32, 32, 32, 32,
            32, 39, 48, 42, 53, 63, 89, 32, 64, 64, 64, 49, 31, 32, 32, 31, 29, 35, 35, 29,
        ];
        run_golden_case(
            "search_grep_def_hit",
            1,
            None,
            &["IdleTimeoutHandler", "src/server/idle_timeout.rs"],
            Some("rg -n handle_timeout src/"),
            &[
                "src/server/idle_timeout.rs:12: // handle_timeout comment",
                "src/server/idle_timeout.rs:42: pub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {",
                "tests/idle_test.rs:88: assert_eq!(handler.handle_timeout(1).is_ok(), true);",
            ],
            1,
            &exp_f,
            &exp_ha,
            &exp_hb,
            &exp_xu8,
            0.522578,
            0.627750,
        );
    }

    #[test]
    fn golden_parity_case_3_test_pytest_failure() {
        let exp_f: [f32; DENSE_DIM_V4] = [
            0.0, 1.0, 0.681818, 0.0, 0.0, 0.0, 0.0, 0.291667, 0.25, 1.0, 0.0, 0.0, 0.0, 0.666667,
            0.114286, 0.085714, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.496585, 1.0, 0.0,
            0.0, 1.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.284662, 0.569323, 1.0, 0.20118, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.258333, 0.189774, 0.333333, 0.0, 0.0, 0.5, 0.5, 0.0,
            0.486478,
        ];
        let exp_ha = [6367, 1892, 15662, 5575, 4350, 6747, 5136, 5575, 11981, 14149, 2610, 14149, 1004];
        let exp_hb = [6799, 1259, 5528, 4673, 3337, 2810, 2545, 4101, 7096, 6062, 604, 3714, 7002];
        let exp_xu8: [u8; IN_DIM_V4] = [
            32, 64, 54, 32, 32, 32, 32, 41, 40, 64, 32, 32, 32, 53, 36, 35, 64, 32, 32, 32, 64, 32,
            32, 32, 32, 48, 64, 32, 32, 64, 32, 16, 32, 32, 32, 41, 50, 64, 38, 32, 32, 32, 32, 32,
            64, 32, 32, 40, 38, 43, 32, 32, 48, 48, 32, 48, 37, 26, 26, 38, 27, 37, 37, 27,
        ];
        run_golden_case(
            "test_pytest_failure",
            2,
            None,
            &["test_arrearage_calc", "tests/billing/test_arrearage.py"],
            Some("pytest tests/billing/test_arrearage.py"),
            &[
                "tests/billing/test_arrearage.py:19: def test_arrearage_calc():",
                "    result = compute_arrearage(100, 25)",
                "E   AssertionError: assert 75 == 80",
                "1 failed, 0 passed in 0.14s",
            ],
            2,
            &exp_f,
            &exp_ha,
            &exp_hb,
            &exp_xu8,
            1.697309,
            0.845183,
        );
    }

    #[test]
    fn golden_parity_case_4_git_diff_change() {
        let exp_f: [f32; DENSE_DIM_V4] = [
            0.017051, 1.0, 0.703704, 0.0, 0.0, 0.0, 0.0, 0.341667, 0.2, 1.0, 0.0, 0.0, 0.0, 0.75,
            0.0, 0.097561, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.017051, 0.349938, 1.0, 0.0,
            0.0, 1.0, 0.0, -0.25, 0.017051, 0.0, 0.0, 0.556574, 0.613147, 1.0, 0.22397, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.208333, 0.371049, 0.5, 0.0, 0.0, 0.6, 0.2, 0.0,
            0.402359,
        ];
        let exp_ha = [
            15910, 11311, 11569, 5733, 6562, 5048, 12387, 7179, 7904, 2699, 13459, 11622, 2879,
            2461, 15912, 7907,
        ];
        let exp_hb = [
            6006, 7710, 1816, 4317, 7255, 3775, 3370, 3809, 1928, 6912, 1622, 5751, 5381, 3206,
            7002, 885,
        ];
        let exp_xu8: [u8; IN_DIM_V4] = [
            33, 64, 55, 32, 32, 32, 32, 43, 38, 64, 32, 32, 32, 56, 32, 35, 64, 32, 32, 32, 32, 32,
            64, 32, 33, 43, 64, 32, 32, 64, 32, 24, 33, 32, 32, 50, 52, 64, 39, 32, 32, 64, 32, 32,
            32, 32, 32, 39, 44, 48, 32, 32, 51, 38, 32, 45, 30, 34, 34, 30, 32, 32, 32, 33,
        ];
        run_golden_case(
            "git_diff_change",
            4,
            None,
            &["backup_controller.go", "BackupStatus"],
            Some("git diff internal/controller/backup_controller.go"),
            &[
                "diff --git a/internal/controller/backup_controller.go b/internal/controller/backup_controller.go",
                "@@ -104,7 +104,7 @@ func (r *BackupReconciler) Reconcile() {",
                " \tstatus := r.fetchStatus()",
                "+ \tif status.Phase == BackupPhaseFailed {",
                " \t\treturn ctrl.Result{}, nil",
            ],
            3,
            &exp_f,
            &exp_ha,
            &exp_hb,
            &exp_xu8,
            2.884239,
            0.947062,
        );
    }

    #[test]
    fn golden_parity_case_5_build_compiler_error() {
        let exp_f: [f32; DENSE_DIM_V4] = [
            0.0, 1.0, 0.625, 0.0, 0.0, 0.0, 0.0, 0.25, 0.2, 1.0, 0.0, 0.0, 0.0, 0.25, 0.133333,
            0.033333, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
            -0.375, 0.0, 0.0, 0.0, 0.556574, 0.613147, 1.0, 0.22397, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.266667, 0.371049, 0.416667, 0.0, 0.0, 0.0, 0.4, 0.0, 0.44794,
        ];
        let exp_ha = [
            3377, 14743, 4350, 4073, 7916, 14417, 12442, 7688, 13333, 15813, 7517, 13242, 9490,
            7127, 15190,
        ];
        let exp_hb = [
            3415, 2017, 3667, 6762, 4542, 5724, 6178, 2979, 705, 2999, 183, 189, 3349, 5819,
        ];
        let exp_xu8: [u8; IN_DIM_V4] = [
            32, 64, 52, 32, 32, 32, 32, 40, 38, 64, 32, 32, 32, 40, 36, 33, 32, 32, 32, 32, 32, 64,
            32, 32, 32, 32, 64, 32, 32, 64, 32, 20, 32, 32, 32, 50, 52, 64, 39, 32, 32, 32, 32, 32,
            32, 32, 32, 41, 44, 45, 32, 32, 32, 45, 32, 46, 33, 32, 31, 33, 21, 43, 42, 21,
        ];
        run_golden_case(
            "build_compiler_error",
            3,
            None,
            &["src/session.rs", "DocFocus"],
            Some("cargo check --release"),
            &[
                "   Compiling pare v4.0.0 (/root/root/pare)",
                "error[E0308]: mismatched types",
                "  --> src/session.rs:241:18",
                "   |         score += w * 3.0;",
                "error: could not compile `pare` (bin \"pare\") due to 1 previous error",
            ],
            1,
            &exp_f,
            &exp_ha,
            &exp_hb,
            &exp_xu8,
            0.836215,
            0.697667,
        );
    }

    #[test]
    fn avx2_vs_scalar_full_parity_across_all_categories() {
        let model = SalienceModel::load_embedded();
        assert!(model.loaded);
        if model.version == 4 {
            for cid in 0..6u8 {
                let mut feats = [0.0f32; DENSE_DIM_V4];
                for k in 0..DENSE_DIM_V4 {
                    feats[k] = (((cid as usize * 17 + k * 31) % 200) as f32 / 100.0) - 0.5;
                }
                feats[18 + cid as usize] = 1.0;
                let sample = "src/server/idle_timeout.rs:42: pub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {";
                let xu8 = model.build_quantized_input(sample, sample.trim(), &feats);
                let z_avx = model.score_logit_from_xu8(&feats, &xu8, cid);
                let z_sca = model.score_logit_from_xu8_scalar(&feats, &xu8, cid);
                assert!((z_avx - z_sca).abs() < 1e-6);
            }
        }

        let mut x160 = [0.0f32; IN_DIM_V5];
        for k in 0..IN_DIM_V5 {
            x160[k] = -1.25 + (k as f32) * (4.5 / 160.0);
        }
        x160[0] = -1.0;
        x160[1] = -1.0 + 0.5 / 32.0;
        x160[2] = -1.0 + 1.5 / 32.0;
        x160[3] = -1.0 + 2.5 / 32.0;
        x160[4] = 3.0 - 0.5 / 32.0;
        let q_sca = quantize_x_u8_160_scalar(&x160);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let q_avx = unsafe { quantize_x_u8_160_avx2(&x160) };
            assert_eq!(q_avx, q_sca, "160-dim AVX2 vs scalar quantize_x_u8 must be 0 ULP identical!");
        }
        for k in 0..IN_DIM_V5 {
            let ref_q = ((x160[k].clamp(-1.0, 3.0) + 1.0) * 32.0).round_ties_even().clamp(0.0, 128.0) as u8;
            assert_eq!(q_sca[k], ref_q);
        }
    }

    #[test]
    fn test_v5_titan_417mb_avx2_parity_and_microbench() {

        let mut payload: Vec<u8> = Vec::with_capacity(EXPECTED_BIN_BYTES_V5 - HEADER_BYTES_V5);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        fn next_u64(r: &mut u64) -> u64 {
            *r ^= *r << 13;
            *r ^= *r >> 7;
            *r ^= *r << 17;
            *r
        }
        fn push_i8(buf: &mut Vec<u8>, r: &mut u64, n: usize) {
            for _ in 0..n {
                buf.push(((next_u64(r) % 255) as i32 - 127) as i8 as u8);
            }
        }
        fn push_f32(buf: &mut Vec<u8>, r: &mut u64, n: usize, scale: f32) {
            for _ in 0..n {
                let u = ((next_u64(r) & 0xFFFF) as f32 / 32768.0) - 1.0;
                buf.extend_from_slice(&(u * scale).to_le_bytes());
            }
        }

        push_i8(&mut payload, &mut rng, H_FAST_V5 * IN_DIM_V5);
        push_f32(&mut payload, &mut rng, H_FAST_V5, 0.002);
        push_f32(&mut payload, &mut rng, H_FAST_V5, 0.5);
        push_i8(&mut payload, &mut rng, SEQ_DIM_V5 * H_FAST_V5);
        push_f32(&mut payload, &mut rng, SEQ_DIM_V5, 0.002);
        push_f32(&mut payload, &mut rng, SEQ_DIM_V5, 0.1);
        push_f32(&mut payload, &mut rng, 6 * SEQ_DIM_V5, 0.05);
        push_f32(&mut payload, &mut rng, 6 * WIDE_DIM_V5, 0.03);
        push_f32(&mut payload, &mut rng, 6 * EMB_SKIP_DIM_V5, 0.03);
        push_f32(&mut payload, &mut rng, 6, 0.1);
        payload.extend_from_slice(&[0u8; 40]);
        assert_eq!(payload.len(), 11_328);

        push_i8(&mut payload, &mut rng, H_HEAVY_SHARED_V5 * IN_DIM_V5);
        push_f32(&mut payload, &mut rng, H_HEAVY_SHARED_V5, 0.002);
        push_f32(&mut payload, &mut rng, H_HEAVY_SHARED_V5, 0.5);
        push_i8(&mut payload, &mut rng, 6 * H_HEAVY_CAT_V5 * IN_DIM_V5);
        push_f32(&mut payload, &mut rng, 6 * H_HEAVY_CAT_V5, 0.002);
        push_f32(&mut payload, &mut rng, 6 * H_HEAVY_CAT_V5, 0.5);
        push_i8(&mut payload, &mut rng, 6 * SEQ_DIM_V5 * H_HEAVY_TOTAL_V5);
        push_f32(&mut payload, &mut rng, 6 * SEQ_DIM_V5, 0.002);
        push_f32(&mut payload, &mut rng, 6 * SEQ_DIM_V5, 0.1);
        assert_eq!(payload.len(), 11_328 + 201_216);

        push_f32(&mut payload, &mut rng, 6 * 5 * SEQ_DIM_V5, 0.15);
        push_f32(&mut payload, &mut rng, 6 * SEQ_DIM_V5, 0.05);
        push_f32(&mut payload, &mut rng, 6 * 5 * SEQ_DIM_V5, 0.15);
        push_f32(&mut payload, &mut rng, 6 * SEQ_DIM_V5, 0.05);

        for _ in 0..6 {
            for p_idx in 0..6 {
                for _ in 0..32 {
                    let u = (next_u64(&mut rng) & 0xFFFF) as f32 / 65536.0;
                    let v = if p_idx == 0 || p_idx == 2 { 0.1 + 0.8 * u } else { (u - 0.5) * 0.3 };
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        push_f32(&mut payload, &mut rng, 6 * 64 * 96, 0.03);
        push_f32(&mut payload, &mut rng, 6 * 64, 0.05);
        push_f32(&mut payload, &mut rng, 6 * 4 * SEQ_DIM_V5, 0.05);
        push_f32(&mut payload, &mut rng, 6 * 4, 0.05);
        payload.extend_from_slice(&[0u8; 32]);
        assert_eq!(payload.len(), 11_328 + 201_216 + 166_016);

        for _ in 0..(6 * N_OBLIV_CAT_V5) {
            for _ in 0..6 {
                payload.push((next_u64(&mut rng) % (N_TREE_FEATS_V5 as u64)) as u8);
            }
            payload.extend_from_slice(&[0u8, 0u8]);
            push_f32(&mut payload, &mut rng, 6, 0.6);
        }
        for _ in 0..(6 * N_OBLIV_CAT_V5) {
            let mut lo = [0u8; 64];
            let mut hi = [0u8; 64];
            for k in 0..64 {
                let v = ((next_u64(&mut rng) % 40000) as i32 - 20000) as i16;
                let bs = v.to_le_bytes();
                lo[k] = bs[0];
                hi[k] = bs[1];
            }
            payload.extend_from_slice(&lo);
            payload.extend_from_slice(&hi);
        }
        assert_eq!(payload.len(), 11_328 + 201_216 + 166_016 + 122_880);

        push_i8(&mut payload, &mut rng, 65536 * EA_DIM_V5);
        push_i8(&mut payload, &mut rng, 65536 * EB_DIM_V5);
        push_i8(&mut payload, &mut rng, 65536 * 8);
        push_i8(&mut payload, &mut rng, 65536 * 8);
        push_i8(&mut payload, &mut rng, 32768 * EP_DIM_V5);

        let cksum = fnv32_bytes(&payload);
        let mut blob = Vec::with_capacity(EXPECTED_BIN_BYTES_V5);
        blob.extend_from_slice(b"PARM");
        for u in [
            5u32, 0x7Fu32, DENSE_DIM_V5 as u32, IN_DIM_V5 as u32, SEQ_DIM_V5 as u32, H_FAST_V5 as u32,
            H_HEAVY_SHARED_V5 as u32, H_HEAVY_CAT_V5 as u32, 65536, EA_DIM_V5 as u32, 65536, EB_DIM_V5 as u32,
            65536, 65536, 32768, EP_DIM_V5 as u32, 0, N_OBLIV_CAT_V5 as u32, N_TREE_FEATS_V5 as u32,
        ] {
            blob.extend_from_slice(&u.to_le_bytes());
        }
        for f in [0.20f32, 0.0025, 0.0025, 0.0025, 0.03125, 0.03125, 0.0] {
            blob.extend_from_slice(&f.to_le_bytes());
        }
        let max_emits_packed: u32 = (MAX_EMITS_A_V5 as u32) | ((MAX_EMITS_B_V5 as u32) << 8) | ((MAX_EMITS_PATH_V5 as u32) << 16);
        blob.extend_from_slice(&max_emits_packed.to_le_bytes());
        for _ in 0..16 {
            blob.extend_from_slice(&0.003f32.to_le_bytes());
        }

        for _ in 0..6 {
            blob.extend_from_slice(&(-0.15f32).to_le_bytes());
        }
        for _ in 0..6 {
            blob.extend_from_slice(&0.25f32.to_le_bytes());
        }
        for _ in 0..6 {
            blob.extend_from_slice(&(0.000015f32).to_le_bytes());
        }
        blob.extend_from_slice(&cksum.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(blob.len(), HEADER_BYTES_V5);
        blob.extend_from_slice(&payload);
        assert_eq!(blob.len(), EXPECTED_BIN_BYTES_V5);

        let static_ref: &'static [u8] = Box::leak(blob.into_boxed_slice());
        let model = SalienceModel::parse_static_bytes(static_ref).expect("valid 4.172 MB PARM v5-Titan");
        assert_eq!(model.version, 5);

        let base_lines = [
            "10\t// Idle timeout module for server connections",
            "11\tuse std::time::Duration;",
            "12\t",
            "13\tpub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {",
            "14\t    if self.elapsed > self.max_idle {",
            "15\t        return Err(IdleTimeoutError::Expired(conn_id));",
            "16\t    }",
            "17\t    Ok(())",
            "18\t}",
            "19\tfn helper_check(val: usize) -> bool { val > 0 }",
        ];
        let mut sess = Session::load("v5_titan_417_bench");
        sess.boost_focus_from_text("IdleTimeoutHandler handle_timeout src/server/idle_timeout.rs", 1.0);
        let doc40: Vec<&str> = (0..40).map(|i| base_lines[i % base_lines.len()]).collect();
        let df40 = sess.build_doc_focus(&doc40);

        for cid in 0..6u8 {
            let doc_f = extract_doc_features_v5(&doc40, &df40, Some(&df40), cid, Some("src/server/idle_timeout.rs"));
            let z_avx = model.score_doc_v5_logits_from_doc(&doc_f, cid);
            let z_sca = model.score_doc_v5_logits_scalar(&doc_f, cid);
            let max_d = z_avx.iter().zip(z_sca.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 5e-5, "PARM v5-Titan AVX2 vs Scalar diff {} >= 5e-5 for cid={}", max_d, cid);
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let v5 = model.v5.as_deref().unwrap();
            let doc_f = extract_doc_features_v5(&doc40, &df40, Some(&df40), 0, Some("src/server/idle_timeout.rs"));
            let catlex0 = vec![[0.1f32; CATLEX_DIM_V5]; doc40.len()];
            let zf0: Vec<f32> = (0..doc40.len()).map(|i| (i as f32) * 0.05 - 1.0).collect();
            let zn0: Vec<f32> = (0..doc40.len()).map(|i| (i as f32) * 0.07 - 1.3).collect();
            let sa0 = vec![[0.1, -0.2, 0.3, -0.4]; doc40.len()];
            let ot_avx = unsafe { model.apply_obliv6_v5_avx2(v5, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, 0) };
            let ot_sca = model.apply_obliv6_v5_scalar(v5, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, 0);
            assert_eq!(ot_avx, ot_sca, "OblivTree6 vpshufb i16 AVX2 vs Scalar MUST be 0-ULP bit-exact!");
        }

        let doc1k: Vec<&str> = (0..1000).map(|i| base_lines[i % base_lines.len()]).collect();
        let df1k = sess.build_doc_focus(&doc1k);
        let iters = if cfg!(debug_assertions) { 1 } else { 100 };

        let t_ext = std::time::Instant::now();
        let mut doc_f1k = extract_doc_features_v5(&doc1k, &df1k, Some(&df1k), 0, Some("src/server/idle_timeout.rs"));
        for _ in 1..iters {
            doc_f1k = extract_doc_features_v5(&doc1k, &df1k, Some(&df1k), 0, Some("src/server/idle_timeout.rs"));
        }
        let dt_feat_ms = (t_ext.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

        let t_inf = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            let zs = model.score_doc_v5_logits_from_doc(&doc_f1k, 0);
            acc += zs[0] + zs[999];
        }
        let dt_inf_ms = (t_inf.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

        let f56 = extract_doc_dense_features_v4(&doc40, &df40, Some(&df40), 0, Some("src/server/idle_timeout.rs"));
        let probs_cached = model.score_doc_v5_raw(&doc40, &f56, 0);
        let doc40_direct = extract_doc_features_v5(&doc40, &df40, Some(&df40), 0, Some("src/server/idle_timeout.rs"));
        let probs_direct = model.score_doc_v5(&doc40_direct, 0);
        let max_cache_d = probs_cached.iter().zip(probs_direct.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_cache_d < 1e-6, "thread_local cache handoff must be exact!");

        assert!(acc.is_finite());
        println!(
            "PARM v5-Titan (4.172 MB) 1K lines: feat96+buckets={:.4} ms | model_infer={:.4} ms | END_TO_END={:.4} ms",
            dt_feat_ms,
            dt_inf_ms,
            dt_feat_ms + dt_inf_ms
        );
    }

    #[test]
    fn test_v5_titan_golden_parity_all_6_categories() {
        let model = SalienceModel::load_embedded();
        if model.version != 5 { return; }
        struct GoldenCase {
            cid: u8,
            name: &'static str,
            ha_lines: &'static [&'static str],
            trim_lines: &'static [&'static str],
            line_paths: &'static [&'static str],
            f96: &'static [[f32; DENSE_DIM_V5]],
            py_logits: &'static [f32],
        }
        let cases: &[GoldenCase] = &[
            GoldenCase {
                cid: 0, name: "file_read",
                ha_lines: &["", "        # If _member_run_response is not available (e.g., API flow where it's lost during", "        # JSON serialization), try to find the member's run from run_response.member_responses.", "        # This requires store_member_responses=True on the team.", "        if member_run_output is None:", "            member_run_id = reqs[0].member_run_id if reqs else None", "            if member_run_id and run_response.member_responses:"],
                trim_lines: &["", "# If _member_run_response is not available (e.g., API flow where it's lost during", "# JSON serialization), try to find the member's run from run_response.member_responses.", "# This requires store_member_responses=True on the team.", "if member_run_output is None:", "member_run_id = reqs[0].member_run_id if reqs else None", "if member_run_id and run_response.member_responses:"],
                line_paths: &["libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py", "libs/agno/agno/team/_run.py"],
                f96: &[[0.0f32, 1.0f32, 0.275695f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.180905f32, 0.613065f32, 0.211055f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.001294f32, 0.0f32, 0.0f32, 0.0f32, 5e-06f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.3375f32, 0.0f32, 0.0f32, 2.0f32, 0.0f32, 0.256281f32, 0.075377f32, 0.704688f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, -0.341518f32, -0.421631f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 3e-06f32], [0.0f32, 1.0f32, 0.275695f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.675f32, 0.005025f32, 0.613065f32, 0.211055f32, 0.0f32, 0.5f32, 0.005051f32, 0.0f32, 0.049383f32, 1.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.001836f32, 0.0f32, 0.0f32, 0.0f32, 6e-06f32, 0.0f32, 1.0f32, 0.0f32, 1.0f32, 0.0f32, 0.733854f32, 0.869176f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.3625f32, 0.0f32, 1.0f32, 2.0f32, 0.677445f32, 0.256281f32, 0.075377f32, 1.0f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.833333f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, -0.341518f32, 0.533572f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 4e-06f32], [0.0f32, 1.0f32, 0.275695f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.725f32, 0.005025f32, 0.613065f32, 0.211055f32, 0.0f32, 0.5f32, 0.010101f32, 0.0f32, 0.045977f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.002606f32, 0.0f32, 0.0f32, 0.0f32, 8e-06f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.656545f32, 0.869176f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.570833f32, 0.0f32, 1.16667f32, 2.0f32, 0.412269f32, 0.256281f32, 0.075377f32, 1.0f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.666667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, -0.341518f32, 0.604328f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 5e-06f32], [0.0f32, 1.0f32, 0.275695f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.466667f32, 0.005025f32, 0.613065f32, 0.211055f32, 0.0f32, 0.5f32, 0.015152f32, 0.0f32, 0.035714f32, 1.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.003698f32, 0.0f32, 0.0f32, 0.0f32, 1e-05f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.701823f32, 0.869176f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.483333f32, 0.0f32, 0.783333f32, 2.0f32, 0.200763f32, 0.256281f32, 0.075377f32, 0.704688f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.916667f32, 0.0f32, 0.0f32, 0.0f32, 0.292602f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, -0.341518f32, 0.238756f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 6e-06f32], [0.0f32, 1.0f32, 0.275695f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.241667f32, 0.01005f32, 0.613065f32, 0.211055f32, 0.0f32, 0.5f32, 0.020202f32, 0.0f32, 0.034483f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.005248f32, 0.0f32, 0.0f32, 0.0f32, 1.3e-05f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.438903f32, 0.515894f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.4625f32, 0.292602f32, 0.416667f32, 2.0f32, 0.551067f32, 0.256281f32, 0.075377f32, 1.0f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.708333f32, 0.0f32, 0.0f32, 0.0f32, 0.505711f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, -0.042632f32, -0.079645f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.5f32, 0.0f32, 0.0f32, 0.0f32, 8e-06f32], [0.0f32, 0.0f32, 0.275695f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.020101f32, 0.613065f32, 0.211055f32, 0.0f32, 0.75f32, 0.025253f32, 0.018182f32, 0.018182f32, 1.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.007447f32, 0.0f32, 0.0f32, 0.0f32, 1.7e-05f32, 0.0f32, 0.5f32, 0.0f32, 0.0f32, 0.0f32, 0.507299f32, 0.661825f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.333333f32, 0.505711f32, 0.733333f32, 2.0f32, 0.344709f32, 0.256281f32, 0.075377f32, 1.0f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.541667f32, 0.0f32, 0.0f32, 0.292602f32, 0.437499f32, 0.0f32, 0.03276f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, 0.175052f32, 0.226964f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1e-05f32], [0.0f32, 0.0f32, 0.275695f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.425f32, 0.01005f32, 0.613065f32, 0.211055f32, 0.0f32, 0.75f32, 0.030303f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.010567f32, 0.0f32, 0.0f32, 0.0f32, 2.1e-05f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.524998f32, 0.661825f32, 1.0f32, 0.66229f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.395833f32, 0.437499f32, 0.766667f32, 2.0f32, 0.340133f32, 0.256281f32, 0.075377f32, 1.0f32, 0.982956f32, 0.0f32, 0.0f32, 0.0f32, 1.54914f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.666667f32, 0.0f32, 0.0f32, 0.505711f32, 0.436631f32, 0.0f32, 0.076796f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.149284f32, -0.007762f32, 0.105375f32, 0.179793f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.599474f32, 0.0f32, 0.0f32, 0.5f32, 0.0f32, 0.0f32, 0.0f32, 1.3e-05f32]],
                py_logits: &[-3.062289f32, -0.2007169f32, 0.2723643f32, -0.3375287f32, -1.057036f32, -0.4535871f32, -0.2771757f32],
            },
            GoldenCase {
                cid: 1, name: "search",
                ha_lines: &["./language-server/src/tests/action.rs:297:         find_position_of(\"257\").to_selection()", "./language-server/src/tests/action.rs:310:         find_position_of(\"size\").to_selection()", "./language-server/src/tests/action.rs:326:         find_position_of(\"Wobble\").to_selection()", "./language-server/src/tests/action.rs:342:         find_position_of(\"Wobble\").to_selection()", "./language-server/src/tests/action.rs:358:         find_position_of(\"Wobble\").to_selection()", "./language-server/src/tests/action.rs:378:         find_position_of(\"Wobble\").to_selection()", "./language-server/src/tests/action.rs:398:         find_position_of(\"Wobble\").to_selection()"],
                trim_lines: &["find_position_of(\"257\").to_selection()", "find_position_of(\"size\").to_selection()", "find_position_of(\"Wobble\").to_selection()", "find_position_of(\"Wobble\").to_selection()", "find_position_of(\"Wobble\").to_selection()", "find_position_of(\"Wobble\").to_selection()", "find_position_of(\"Wobble\").to_selection()"],
                line_paths: &["./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs", "./language-server/src/tests/action.rs"],
                f96: &[[0.0f32, 1.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.316667f32, 0.066667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.0f32, 0.078947f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.25f32, 0.75f32, 1.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 1.0f32, 0.1625f32, 0.125f32, 0.466667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.0f32, 0.931827f32, 0.0f32, 0.125f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.0f32, 0.003927f32, 0.003927f32, 0.849623f32, -1.0f32, 1.0f32, 0.569709f32, 0.0f32, 0.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.325f32, 0.066667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.071429f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.25f32, 0.75f32, 1.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.5f32, 0.329167f32, 0.125f32, 0.533333f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.125f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, 0.849623f32, -0.639131f32, 1.0f32, 0.573979f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.341667f32, 0.866667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.142857f32, 0.0f32, 0.02439f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.016054f32, 0.048161f32, 1.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.333333f32, 0.333333f32, 0.008027f32, 0.566667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.125f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, -0.130711f32, 0.127826f32, 1.0f32, 0.578996f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.341667f32, 0.866667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.214286f32, 0.0f32, 0.02439f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.016054f32, 0.048161f32, 0.5f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.25f32, 0.341667f32, 0.008027f32, 0.566667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.008027f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, -0.130711f32, 0.127826f32, 1.0f32, 0.583773f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.341667f32, 0.866667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.285714f32, 0.0f32, 0.02439f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.016054f32, 0.048161f32, 0.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.2f32, 0.341667f32, 0.008027f32, 0.566667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.008027f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, -0.130711f32, 0.127826f32, 1.0f32, 0.588332f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 0.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.341667f32, 0.866667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.357143f32, 0.0f32, 0.02439f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.016054f32, 0.048161f32, 0.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.166667f32, 0.341667f32, 0.008027f32, 0.566667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.008027f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, -0.130711f32, 0.127826f32, 1.0f32, 0.593754f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 0.0f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.341667f32, 0.866667f32, 0.2f32, 0.0f32, 0.0f32, 0.5625f32, 0.428571f32, 0.0f32, 0.02439f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.847852f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.13672f32, 0.0f32, 0.0f32, 0.016054f32, 0.048161f32, 0.0f32, 0.346574f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.554518f32, 0.142857f32, 0.341667f32, 0.008027f32, 0.566667f32, 1.775f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 1.08918f32, 0.0f32, 0.739825f32, 0.384004f32, 1.04593f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.666667f32, 0.931827f32, 0.931827f32, 0.008027f32, 0.008027f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.931827f32, 0.0f32, 0.931827f32, 0.003927f32, 0.003927f32, -0.130711f32, 0.127826f32, 1.0f32, 0.598896f32, 0.0f32, 1.0f32, 0.0f32, 0.693147f32, 0.931827f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32]],
                py_logits: &[-0.7078136f32, -0.5968859f32, -0.8480359f32, -0.8792538f32, -0.9345013f32, -1.013832f32, -0.9956005f32],
            },
            GoldenCase {
                cid: 2, name: "test",
                ha_lines: &["", " RUN  v4.1.6 /promptfoo", "      Running tests with seed \"1784393181218\"", "", " \u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when promptIdx is negative 22ms", " \u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when result is missing required fields 4ms", " \u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when results is not an array 2ms"],
                trim_lines: &["", "RUN  v4.1.6 /promptfoo", "Running tests with seed \"1784393181218\"", "", "\u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when promptIdx is negative 22ms", "\u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when result is missing required fields 4ms", "\u{2713} test/server/routes/eval.validation.test.ts > Eval Routes - Zod Validation > POST /api/eval/:id/results > should return 400 when results is not an array 2ms"],
                line_paths: &["", "", "", "", "", "", ""],
                f96: &[[0.0f32, 1.0f32, 0.131098f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.111111f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.704688f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.451365f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.091667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.777778f32, 0.0f32, 0.042852f32, 0.95716f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.96785f32, 0.0f32, 0.410722f32, 0.491962f32, 0.524184f32, 1.96785f32, 0.0f32, 0.0f32, 0.0f32, -0.402671f32, 0.0f32, -0.643208f32, -0.634429f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.000431f32], [1.53183f32, 1.0f32, 0.131098f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.183333f32, 0.027778f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0625f32, 0.028571f32, 0.136364f32, 0.136364f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.54583f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.125f32, 1.54583f32, 1.0f32, 0.0f32, 0.500907f32, 0.808041f32, 1.0f32, 0.451365f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.1625f32, 0.410722f32, 0.233333f32, 0.0f32, 0.0f32, 0.777778f32, 0.0f32, 0.06081f32, 0.95716f32, 0.981968f32, 0.985881f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.375f32, 0.0f32, 0.0f32, 0.0f32, 0.481409f32, 0.492585f32, 0.616098f32, 1.96785f32, 1.96785f32, 0.0f32, 0.0f32, 0.912178f32, 0.0f32, -0.200631f32, -0.516424f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.274653f32, 0.983924f32, 0.0f32, 0.625f32, 0.0f32, 0.0f32, 0.0f32, 0.000553f32], [0.0f32, 1.0f32, 0.131098f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.325f32, 0.027778f32, 0.916667f32, 0.111111f32, 0.0f32, 0.375f32, 0.057143f32, 0.333333f32, 0.025641f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.704688f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.625f32, 0.0f32, 0.0f32, 1.0f32, 0.577691f32, 0.808041f32, 1.0f32, 0.451365f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.091667f32, 0.481409f32, 0.333333f32, 0.0f32, 0.0f32, 0.777778f32, 0.0f32, 0.086294f32, 0.95716f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.291667f32, 1.96785f32, 0.0f32, 0.410722f32, 0.0f32, 0.493001f32, 0.605096f32, 1.96785f32, 1.96785f32, 0.0f32, 0.0f32, -0.402671f32, 0.0f32, -0.124461f32, -0.425237f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.274653f32, 0.983924f32, 0.0f32, -0.75f32, 0.0f32, 0.0f32, 0.0f32, 0.00071f32], [0.0f32, 1.0f32, 0.131098f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.111111f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0f32, 0.085714f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.496585f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.75f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.451365f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.8125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.777778f32, 0.0f32, 0.122456f32, 0.95716f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.495079f32, 0.481409f32, 0.789401f32, 0.5325f32, 0.595928f32, 1.96785f32, 0.0f32, 0.0f32, 0.0f32, -0.402671f32, 0.0f32, -0.643208f32, -0.634429f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.000912f32], [0.0f32, 1.0f32, 0.131098f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.3f32, 0.027778f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0625f32, 0.114286f32, 0.032051f32, 0.057692f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.422915f32, 0.349938f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.125f32, 0.422915f32, 1.0f32, 0.0f32, 0.215109f32, 0.808041f32, 1.0f32, 0.451365f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.695833f32, 0.789401f32, 1.96667f32, 0.0f32, 0.246433f32, 0.777778f32, 0.0f32, 0.173774f32, 0.95716f32, 0.0f32, 0.495079f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.416667f32, 0.0f32, 0.495079f32, 0.0f32, 0.747108f32, 0.603226f32, 0.588171f32, 1.96785f32, 1.44332f32, 0.0f32, 0.0f32, -0.071876f32, 0.0f32, 0.207418f32, 0.202338f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.823959f32, 0.683067f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.001171f32], [0.0f32, 0.0f32, 0.131098f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.39167f32, 0.027778f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0625f32, 0.142857f32, 0.023952f32, 0.047904f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.422915f32, 0.246597f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.422915f32, 0.0f32, 0.0f32, 0.204536f32, 0.808041f32, 1.0f32, 0.451365f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.30417f32, 0.747108f32, 1.96667f32, 0.0f32, 0.246433f32, 0.777778f32, 0.0f32, 0.246597f32, 0.95716f32, 0.0f32, 0.495079f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.416667f32, 0.495079f32, 0.769496f32, 0.789401f32, 0.612435f32, 0.39283f32, 0.601122f32, 0.769496f32, 1.44332f32, 0.0f32, 0.495079f32, -0.071876f32, 0.0f32, 0.161845f32, 0.261341f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.823959f32, 0.683067f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.001503f32], [0.117764f32, 0.0f32, 0.131098f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.30833f32, 0.027778f32, 0.916667f32, 0.111111f32, 0.0f32, 0.0625f32, 0.171429f32, 0.025478f32, 0.050955f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.541929f32, 0.173774f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.541929f32, 0.0f32, 0.0f32, 0.196538f32, 0.808041f32, 1.0f32, 0.451365f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.35417f32, 0.612435f32, 1.81667f32, 0.0f32, 0.246433f32, 0.777778f32, 0.0f32, 0.349938f32, 0.95716f32, 0.192991f32, 0.576505f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.416667f32, 0.495079f32, 0.495079f32, 0.747108f32, 0.675801f32, 0.599019f32, 0.607868f32, 1.44332f32, 1.44332f32, 0.0f32, 0.495079f32, 0.11148f32, 0.0f32, 0.016726f32, 0.207702f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.823959f32, 0.683067f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.00193f32]],
                py_logits: &[-4.915848f32, -2.599328f32, -2.606812f32, -5.28019f32, -4.466814f32, -4.883723f32, -4.850338f32],
            },
            GoldenCase {
                cid: 3, name: "build",
                ha_lines: &["google.golang.org/protobuf/encoding/protowire: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "vendor/golang.org/x/text/unicode/bidi: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "github.com/emicklei/go-restful/v3/log: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/text/unicode/bidi: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "vendor/golang.org/x/text/secure/bidirule: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/net/internal/timeseries: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/text/secure/bidirule: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable"],
                trim_lines: &["google.golang.org/protobuf/encoding/protowire: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "vendor/golang.org/x/text/unicode/bidi: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "github.com/emicklei/go-restful/v3/log: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/text/unicode/bidi: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "vendor/golang.org/x/text/secure/bidirule: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/net/internal/timeseries: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable", "golang.org/x/text/secure/bidirule: /usr/local/go/pkg/tool/linux_amd64/vet: fork/exec /usr/local/go/pkg/tool/linux_amd64/vet: resource temporarily unavailable"],
                line_paths: &["google.golang.org/protobuf/encoding/protowire", "vendor/golang.org/x/text/unicode/bidi", "github.com/emicklei/go-restful/v3/log", "golang.org/x/text/unicode/bidi", "vendor/golang.org/x/text/secure/bidirule", "golang.org/x/net/internal/timeseries", "golang.org/x/text/secure/bidirule"],
                f96: &[[0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.40833f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.023669f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.086294f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.16189f32, 0.684535f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 0.670833f32, 0.593954f32, 2.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.2f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.0f32, 0.042963f32, 0.0f32, 0.432183f32, 0.042963f32, 0.174132f32, 0.042963f32, 1.09232f32, 0.0f32, 0.0f32, -0.125985f32, 0.0f32, 0.26385f32, 0.18012f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.34167f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.142857f32, 0.024845f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.122456f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.121447f32, 0.5f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 1.375f32, 0.432183f32, 1.98333f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.142857f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 0.042963f32, 0.593954f32, 0.764943f32, 0.042963f32, 0.174132f32, 0.042963f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, -0.100151f32, 0.126503f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.34167f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.285714f32, 0.031056f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.173774f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.206871f32, 0.684535f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 1.3125f32, 0.764943f32, 1.81667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 0.042963f32, 0.432183f32, 0.410361f32, 0.042963f32, 0.174132f32, 0.042963f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, 0.648593f32, 0.126503f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28333f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.428571f32, 0.025974f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.246597f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.115992f32, 0.5f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 1.35417f32, 0.410361f32, 2.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.25f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 0.042963f32, 0.764943f32, 0.432183f32, 0.042963f32, 0.174132f32, 0.042963f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, -0.149252f32, 0.079588f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.36667f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.571429f32, 0.02439f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.349938f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.121447f32, 0.5f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 1.30833f32, 0.432183f32, 2.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.166667f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 0.042963f32, 0.410361f32, 0.541376f32, 0.19287f32, 0.174132f32, 1.09232f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, -0.100151f32, 0.146609f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.33333f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.714286f32, 0.025f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.496585f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.148745f32, 0.684535f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 1.3375f32, 0.541376f32, 2.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 0.042963f32, 0.432183f32, 0.410361f32, 0.217855f32, 0.174132f32, 1.09232f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, 0.145545f32, 0.119801f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.204678f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.30833f32, 0.125f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.857143f32, 0.025478f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.704688f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.046875f32, 0.0f32, 0.0f32, 0.115992f32, 0.5f32, 1.0f32, 0.274653f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.138629f32, 1.0f32, 0.7125f32, 0.410361f32, 2.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.333333f32, 0.962537f32, 0.0f32, 0.0f32, 0.085925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.458333f32, 0.042963f32, 1.09232f32, 0.541376f32, 0.228178f32, 0.252833f32, 0.174132f32, 1.09232f32, 1.09232f32, 0.0f32, 0.042963f32, -0.125985f32, 0.0f32, -0.149252f32, 0.099694f32, 0.125f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.549306f32, 0.174132f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32]],
                py_logits: &[-3.453056f32, -4.188541f32, -3.212433f32, -3.965448f32, -3.851478f32, -3.396653f32, -3.753743f32],
            },
            GoldenCase {
                cid: 4, name: "git",
                ha_lines: &[" api/v1/backup_funcs.go      | 43 +++++++++++++++++-----------", " api/v1/backup_funcs_test.go | 70 ++++++++++++++++++++++++++++++++++++++++++++-", " 2 files changed, 95 insertions(+), 18 deletions(-)", " M api/v1/backup_funcs.go", " M api/v1/backup_funcs_test.go", "   135\t\t\tbackup.Status.Phase == BackupPhaseCompleted", "   136\t}"],
                trim_lines: &["api/v1/backup_funcs.go      | 43 +++++++++++++++++-----------", "api/v1/backup_funcs_test.go | 70 ++++++++++++++++++++++++++++++++++++++++++++-", "2 files changed, 95 insertions(+), 18 deletions(-)", "M api/v1/backup_funcs.go", "M api/v1/backup_funcs_test.go", "135\t\t\tbackup.Status.Phase == BackupPhaseCompleted", "136\t}"],
                line_paths: &["", "", "", "", "", "", ""],
                f96: &[[2.0f32, 1.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.508333f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.0625f32, 0.0f32, 0.04918f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 2.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 2.0f32, 0.0f32, 0.0f32, 0.570426f32, 0.786813f32, 1.0f32, 0.644161f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.325f32, 0.475355f32, 0.316667f32, 0.0f32, 0.864875f32, 0.476744f32, 0.0f32, 1.0f32, 0.946047f32, 1.49955f32, 1.49962f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.0f32, 2.99917f32, 0.0f32, 0.475355f32, 2.24938f32, 1.69569f32, 2.99917f32, 2.99917f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.154952f32, 0.304584f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [2.0f32, 1.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.65f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.0625f32, 0.005848f32, 0.038462f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 2.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 2.0f32, 0.0f32, 0.0f32, 0.570426f32, 0.786813f32, 1.0f32, 0.644161f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.4625f32, 0.475355f32, 0.4f32, 0.0f32, 0.864875f32, 0.476744f32, 0.0f32, 1.0f32, 0.946047f32, 1.49955f32, 1.49962f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.708333f32, 2.99917f32, 0.0f32, 0.475355f32, 0.577372f32, 2.39934f32, 1.65836f32, 2.99917f32, 2.99917f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.154952f32, 0.506306f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.416667f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.0625f32, 0.011696f32, 0.1f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.704688f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.495535f32, 0.865494f32, 1.0f32, 0.644161f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.425f32, 0.577372f32, 0.516667f32, 0.0f32, 0.0f32, 0.476744f32, 0.0f32, 0.704688f32, 0.946047f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.416667f32, 2.99917f32, 2.99917f32, 0.475355f32, 0.474979f32, 2.31831f32, 1.52451f32, 2.99917f32, 2.99917f32, 0.0f32, 2.99917f32, -0.182127f32, 0.0f32, 0.249676f32, 0.174058f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [2.0f32, 1.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.2f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.0625f32, 0.017544f32, 0.041667f32, 0.041667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 2.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 2.0f32, 0.0f32, 0.0f32, 0.712469f32, 0.786813f32, 1.0f32, 0.644161f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.329167f32, 0.474979f32, 0.316667f32, 0.0f32, 0.864875f32, 0.476744f32, 0.0f32, 1.0f32, 0.946047f32, 1.49955f32, 1.49962f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.0f32, 2.99917f32, 0.577372f32, 0.474979f32, 1.98712f32, 1.53806f32, 2.99917f32, 2.99917f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.154603f32, -0.134458f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [2.0f32, 1.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.241667f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.0625f32, 0.023392f32, 0.034483f32, 0.034483f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 2.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 2.0f32, 0.0f32, 0.0f32, 0.712469f32, 0.786813f32, 1.0f32, 0.644161f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.304167f32, 0.474979f32, 0.4f32, 0.0f32, 0.864875f32, 0.476744f32, 0.0f32, 1.0f32, 0.946047f32, 1.49955f32, 1.49962f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.708333f32, 2.99917f32, 1.91317f32, 0.474979f32, 0.373892f32, 1.55867f32, 1.43406f32, 2.99917f32, 2.99917f32, 0.0f32, 1.91317f32, 1.0f32, 0.0f32, 0.154603f32, -0.075128f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [1.44336f32, 0.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.408333f32, 0.005814f32, 0.494186f32, 0.0f32, 0.0f32, 0.1875f32, 0.02924f32, 0.061224f32, 0.102041f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 1.4439f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.25f32, 1.4439f32, 0.0f32, 0.0f32, 0.44867f32, 0.865494f32, 1.0f32, 0.644161f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.141667f32, 0.373892f32, 0.616667f32, 0.0f32, 0.207121f32, 0.476744f32, 0.0f32, 0.704688f32, 0.946047f32, 0.956504f32, 0.956663f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.833333f32, 2.99917f32, 0.0f32, 0.474979f32, 0.000376f32, 1.32326f32, 1.33163f32, 2.99917f32, 2.99917f32, 0.0f32, 0.0f32, 0.675262f32, 0.0f32, 0.060742f32, 0.162192f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 0.0f32, 0.185676f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.041667f32, 0.104651f32, 0.494186f32, 0.0f32, 0.0f32, 0.1875f32, 0.035088f32, 0.6f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.704688f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.002256f32, 0.002256f32, 1.0f32, 0.644161f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.216667f32, 0.000376f32, 0.0f32, 0.0f32, 0.0f32, 0.476744f32, 0.0f32, 0.496585f32, 0.946047f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.91317f32, 0.0f32, 0.373892f32, 0.000376f32, 1.51218f32, 1.24285f32, 2.99917f32, 2.99917f32, 0.0f32, 0.0f32, -0.182127f32, 0.0f32, -0.286073f32, -0.359913f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.28832f32, 0.406396f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32]],
                py_logits: &[1.992638f32, 1.816654f32, -2.595564f32, 0.9365312f32, 1.287837f32, 0.3079631f32, -2.422616f32],
            },
            GoldenCase {
                cid: 5, name: "cmd_other",
                ha_lines: &["V().has('none').count() = 0", "V().has('name').count() = 5", "V().out('none').count() = 1", "V().out('none').out().count() = 1", "V().out('none').out().count().is(0).count() = 0", "V().where(out('none').out().count().is(0)).count() = 4", "V().where(or(out('none').out().count().is(0), has('none'))).count() = 0"],
                trim_lines: &["V().has('none').count() = 0", "V().has('name').count() = 5", "V().out('none').count() = 1", "V().out('none').out().count() = 1", "V().out('none').out().count().is(0).count() = 0", "V().where(out('none').out().count().is(0)).count() = 4", "V().where(or(out('none').out().count().is(0), has('none'))).count() = 0"],
                line_paths: &["", "", "", "", "", "", ""],
                f96: &[[0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.225f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.037037f32, 0.037037f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.099387f32, 0.333333f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.1125f32, 0.066258f32, 0.2f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.0f32, 0.166667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.205729f32, -0.291563f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.225f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.166667f32, 0.037037f32, 0.037037f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.25f32, 0.666667f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.225f32, 0.166667f32, 0.2f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.066258f32, 0.03376f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.131741f32, -0.291563f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.225f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.333333f32, 0.037037f32, 0.037037f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.05064f32, 0.138346f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.25f32, 0.03376f32, 0.2f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.166667f32, 0.03376f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.314953f32, -0.291563f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.275f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.5f32, 0.030303f32, 0.030303f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.068181f32, 0.138346f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.308333f32, 0.03376f32, 0.25f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.03376f32, 0.089316f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.314953f32, -0.165319f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.391667f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.666667f32, 0.042553f32, 0.021277f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.08428f32, 0.333333f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.3625f32, 0.089316f32, 0.366667f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.03376f32, 0.167929f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -0.128233f32, 0.12925f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.45f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.833333f32, 0.037037f32, 0.018519f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.127324f32, 0.471679f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.491667f32, 0.167929f32, 0.45f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.089316f32, 0.334596f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.135983f32, 0.276534f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32], [0.0f32, 1.0f32, 0.195652f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.591667f32, 0.142857f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.028169f32, 0.014085f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.184178f32, 0.666667f32, 1.0f32, 0.25993f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.225f32, 0.334596f32, 0.6f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.05853f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.208333f32, 0.0f32, 0.0f32, 0.167929f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.696143f32, 0.634225f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.51986f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32]],
                py_logits: &[-2.901535f32, -2.468805f32, -3.159139f32, -3.04105f32, -2.773962f32, -1.612739f32, -0.9617786f32],
            },
        ];
        let mut worst_py = 0.0f32;
        let mut worst_avx = 0.0f32;
        for tc in cases {
            let n = tc.f96.len();
            let mut ha_buckets = Vec::new();
            let mut ha_spans = Vec::with_capacity(n);
            let mut hb_buckets = Vec::new();
            let mut hb_spans = Vec::with_capacity(n);
            let mut path_buckets = Vec::new();
            let mut path_spans = Vec::with_capacity(n);
            let mut line_path_idx = Vec::with_capacity(n);
            for i in 0..n {
                let hs = ha_buckets.len() as u32;
                let bs = hb_buckets.len() as u32;
                let (ca, cb) = emit_v5_line_hashes(tc.ha_lines[i], tc.trim_lines[i], &mut ha_buckets, &mut hb_buckets);
                ha_spans.push((hs, ca));
                hb_spans.push((bs, cb));
                let ps = path_buckets.len() as u32;
                let cp = emit_v5_path_hashes(tc.line_paths[i], &mut path_buckets);
                path_spans.push((ps, cp));
                line_path_idx.push(i as u16);
            }
            let doc = DocFeaturesV5 {
                dense: tc.f96.to_vec(),
                focus_hits: vec![LineFocusHit::default(); n],
                ha_buckets, ha_spans, hb_buckets, hb_spans,
                path_buckets, path_spans, line_path_idx,
            };
            let z_avx = model.score_doc_v5_logits_from_doc(&doc, tc.cid);
            let z_sca = model.score_doc_v5_logits_scalar(&doc, tc.cid);
            let mut max_py = 0.0f32;
            let mut max_avx = 0.0f32;
            for i in 0..n {
                max_py = max_py.max((z_avx[i] - tc.py_logits[i]).abs());
                max_avx = max_avx.max((z_avx[i] - z_sca[i]).abs());
            }
            worst_py = worst_py.max(max_py);
            worst_avx = worst_avx.max(max_avx);
            println!("PARM v5-Titan Golden [cid={} {:9}]: max|Rust-Py|={:.2e} max|AVX2-Scalar|={:.2e}", tc.cid, tc.name, max_py, max_avx);
            assert!(max_py < 1e-4, "Golden parity FAIL cid={} ({}): max|Rust-Py|={} >= 1e-4", tc.cid, tc.name, max_py);
            assert!(max_avx < 1e-5, "AVX2-Scalar parity FAIL cid={} ({}): max|AVX2-Scalar|={} >= 1e-5", tc.cid, tc.name, max_avx);
        }
        println!("ALL 6 PARM v5-Titan GOLDEN PARITY VECTORS PASSED! worst|Rust-Py|={:.2e} worst|AVX2-Scalar|={:.2e}", worst_py, worst_avx);
    }

    #[test]
    fn test_embedded_model_fnv32_checksum_valid() {
        let m = SalienceModel::parse_static_bytes(EMBEDDED_MODEL)
            .expect("embedded PARM model failed full FNV-32 checksum verification");
        assert!(m.loaded && (m.version == 5 || m.version == 6));
    }

    fn synth_parm6_blob(tau_lo_val: f32, tau_hi_val: f32) -> (Vec<u8>, u32) {
        let mut payload: Vec<u8> = Vec::with_capacity(EXPECTED_BIN_BYTES_V6 - HEADER_BYTES_V6);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        fn next_u64(r: &mut u64) -> u64 {
            *r ^= *r << 13;
            *r ^= *r >> 7;
            *r ^= *r << 17;
            *r
        }
        fn push_i8(buf: &mut Vec<u8>, r: &mut u64, n: usize) {
            for _ in 0..n {
                buf.push(((next_u64(r) % 255) as i32 - 127) as i8 as u8);
            }
        }
        fn push_f32(buf: &mut Vec<u8>, r: &mut u64, n: usize, scale: f64) {
            for _ in 0..n {
                let u = ((next_u64(r) & 0xFFFF) as f64 / 32768.0) - 1.0;
                buf.extend_from_slice(&((u * scale) as f32).to_le_bytes());
            }
        }

        push_i8(&mut payload, &mut rng, H_FAST_V6 * IN_DIM_V6);
        push_f32(&mut payload, &mut rng, H_FAST_V6, 0.002);
        push_f32(&mut payload, &mut rng, H_FAST_V6, 0.5);
        push_i8(&mut payload, &mut rng, SEQ_DIM_V6 * H_FAST_V6);
        push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.002);
        push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.1);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6 * SEQ_DIM_V6, 0.05);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6 * WIDE_DIM_V6, 0.03);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6 * EMB_TOTAL_DIM_V6, 0.03);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6 * NUM_EXPERTS_V6 * (SEQ_DIM_V6 * 3), 0.05);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6 * NUM_EXPERTS_V6, 0.1);
        push_f32(&mut payload, &mut rng, NUM_ROUTES_V6, 0.1);
        payload.extend_from_slice(&[0u8; 32]);
        assert_eq!(payload.len(), 36_672);

        push_i8(&mut payload, &mut rng, H_HEAVY_SHARED_V6 * IN_DIM_V6);
        push_f32(&mut payload, &mut rng, H_HEAVY_SHARED_V6, 0.002);
        push_f32(&mut payload, &mut rng, H_HEAVY_SHARED_V6, 0.5);
        for _ in 0..NUM_SLOTS_V6 {
            let s0 = payload.len();
            push_i8(&mut payload, &mut rng, H_HEAVY_EXP_V6 * IN_DIM_V6);
            push_f32(&mut payload, &mut rng, H_HEAVY_EXP_V6, 0.002);
            push_f32(&mut payload, &mut rng, H_HEAVY_EXP_V6, 0.5);
            push_i8(&mut payload, &mut rng, SEQ_DIM_V6 * H_HEAVY_TOTAL_V6);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.002);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.1);
            assert_eq!(payload.len() - s0, EXPERT_SLOT_BYTES_V6);
        }
        assert_eq!(payload.len(), 36_672 + 1_385_472);

        for _ in 0..NUM_ROUTES_V6 {
            let r0 = payload.len();
            push_f32(&mut payload, &mut rng, 5 * SEQ_DIM_V6, 0.12);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.04);
            push_f32(&mut payload, &mut rng, 5 * SEQ_DIM_V6, 0.12);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.04);
            push_f32(&mut payload, &mut rng, 5 * SEQ_DIM_V6, 0.12);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6, 0.04);
            for p_idx in 0..6 {
                for _ in 0..SEQ_DIM_V6 {
                    let u = (next_u64(&mut rng) & 0xFFFF) as f64 / 65536.0;
                    let v = (if p_idx == 0 || p_idx == 2 { 0.1 + 0.8 * u } else { (u - 0.5) * 0.3 }) as f32;
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
            push_f32(&mut payload, &mut rng, FILM_BOT_V6 * (SEQ_DIM_V6 * 3), 0.03);
            push_f32(&mut payload, &mut rng, FILM_BOT_V6, 0.05);
            push_f32(&mut payload, &mut rng, (SEQ_DIM_V6 * 2) * FILM_BOT_V6, 0.04);
            push_f32(&mut payload, &mut rng, SEQ_DIM_V6 * 2, 0.05);
            push_f32(&mut payload, &mut rng, SEQ_OUT_V6 * SEQ_DIM_V6, 0.05);
            push_f32(&mut payload, &mut rng, SEQ_OUT_V6, 0.05);
            payload.extend_from_slice(&[0u8; 40]);
            assert_eq!(payload.len() - r0, SEQ_ROUTE_BYTES_V6);
        }
        assert_eq!(payload.len(), 36_672 + 1_385_472 + 296_448);

        for _ in 0..NUM_SLOTS_V6 {
            let sl0 = payload.len();
            let mut p1_hdr = Vec::with_capacity(TREE_PASS_HDR_BYTES_V6);
            let mut p1_leaf = Vec::with_capacity(TREE_PASS_LEAF_BYTES_V6);
            for _ in 0..N_OBLIV_P1_CAP_V6 {
                for _ in 0..6 {
                    p1_hdr.push((next_u64(&mut rng) % (N_TREE_FEATS_P1_V6 as u64)) as u8);
                }
                p1_hdr.extend_from_slice(&[0u8, 0u8]);
                push_f32(&mut p1_hdr, &mut rng, 6, 0.6);
                let mut lo = [0u8; 64];
                let mut hi = [0u8; 64];
                for k in 0..64 {
                    let v = ((next_u64(&mut rng) % 40000) as i32 - 20000) as i16;
                    let bs = v.to_le_bytes();
                    lo[k] = bs[0];
                    hi[k] = bs[1];
                }
                p1_leaf.extend_from_slice(&lo);
                p1_leaf.extend_from_slice(&hi);
            }
            let mut p2_hdr = Vec::with_capacity(TREE_PASS_HDR_BYTES_V6);
            let mut p2_leaf = Vec::with_capacity(TREE_PASS_LEAF_BYTES_V6);
            for _ in 0..N_OBLIV_P2_CAP_V6 {
                for _ in 0..6 {
                    p2_hdr.push((next_u64(&mut rng) % (N_TREE_FEATS_P2_V6 as u64)) as u8);
                }
                p2_hdr.extend_from_slice(&[0u8, 0u8]);
                push_f32(&mut p2_hdr, &mut rng, 6, 0.6);
                let mut lo = [0u8; 64];
                let mut hi = [0u8; 64];
                for k in 0..64 {
                    let v = ((next_u64(&mut rng) % 40000) as i32 - 20000) as i16;
                    let bs = v.to_le_bytes();
                    lo[k] = bs[0];
                    hi[k] = bs[1];
                }
                p2_leaf.extend_from_slice(&lo);
                p2_leaf.extend_from_slice(&hi);
            }
            payload.extend_from_slice(&p1_hdr);
            payload.extend_from_slice(&p1_leaf);
            payload.extend_from_slice(&p2_hdr);
            payload.extend_from_slice(&p2_leaf);
            assert_eq!(payload.len() - sl0, TREE_SLOT_BYTES_V6);
        }
        assert_eq!(payload.len(), 36_672 + 1_385_472 + 296_448 + 1_966_080);

        fn push_emb(buf: &mut Vec<u8>, n: usize, salt: i64) {
            for idx in 0..n {
                let v = (((idx as i64) * 37 + salt) % 255 - 127) as i8;
                buf.push(v as u8);
            }
        }
        push_emb(&mut payload, HB_A_V6 * EA_DIM_V6, 1);
        push_emb(&mut payload, HB_S_V6 * ES_DIM_V6, 2);
        push_emb(&mut payload, HB_B_V6 * EB_DIM_V6, 3);
        push_emb(&mut payload, HB_A_V6 * NUM_ROUTES_V6, 4);
        push_emb(&mut payload, HB_S_V6 * NUM_ROUTES_V6, 5);
        push_emb(&mut payload, HB_B_V6 * NUM_ROUTES_V6, 6);
        push_emb(&mut payload, HB_PATH_V6 * EP_DIM_V6, 7);
        push_emb(&mut payload, HB_PATH_V6 * NUM_ROUTES_V6, 8);
        assert_eq!(payload.len(), EXPECTED_BIN_BYTES_V6 - HEADER_BYTES_V6);

        let cksum = fnv32_bytes(&payload);
        let emb_dims_packed: u32 = (EA_DIM_V6 as u32)
            | ((ES_DIM_V6 as u32) << 8)
            | ((EB_DIM_V6 as u32) << 16)
            | ((EP_DIM_V6 as u32) << 24);
        let max_emits_packed: u32 = (MAX_EMITS_A_V6 as u32)
            | ((MAX_EMITS_S_V6 as u32) << 8)
            | ((MAX_EMITS_B_V6 as u32) << 16)
            | ((MAX_EMITS_PATH_V6 as u32) << 24);
        let tree_feats_packed: u32 = (N_TREE_FEATS_P1_V6 as u32) | ((N_TREE_FEATS_P2_V6 as u32) << 16);

        let mut blob = Vec::with_capacity(EXPECTED_BIN_BYTES_V6);
        blob.extend_from_slice(b"PARM");
        for u in [
            6u32, 0xFFu32,
            DENSE_DIM_V6 as u32, IN_DIM_V6 as u32, SEQ_DIM_V6 as u32,
            H_FAST_V6 as u32, H_HEAVY_SHARED_V6 as u32, H_HEAVY_EXP_V6 as u32,
            NUM_ROUTES_V6 as u32, NUM_EXPERTS_V6 as u32, FILM_BOT_V6 as u32,
            SEQ_OUT_V6 as u32,
            HB_A_V6 as u32, HB_S_V6 as u32, HB_B_V6 as u32,
            HB_A_V6 as u32, HB_S_V6 as u32, HB_B_V6 as u32,
            HB_PATH_V6 as u32, HB_PATH_V6 as u32,
            emb_dims_packed, max_emits_packed,
            N_OBLIV_P1_CAP_V6 as u32, N_OBLIV_P2_CAP_V6 as u32, tree_feats_packed, cksum,
        ] {
            blob.extend_from_slice(&u.to_le_bytes());
        }
        for f in [0.20f32, 0.0025, 0.0025, 0.0025, 0.0025, 0.03125, 0.03125, 0.0] {
            blob.extend_from_slice(&f.to_le_bytes());
        }
        for _ in 0..32 {
            blob.extend_from_slice(&0.003f32.to_le_bytes());
        }
        for _ in 0..8 {
            blob.extend_from_slice(&tau_lo_val.to_le_bytes());
        }
        for _ in 0..8 {
            blob.extend_from_slice(&tau_hi_val.to_le_bytes());
        }
        for _ in 0..32 {
            blob.extend_from_slice(&0.000012f32.to_le_bytes());
        }
        for _ in 0..32 {
            blob.extend_from_slice(&0.000010f32.to_le_bytes());
        }
        for _ in 0..32 {
            blob.extend_from_slice(&(N_OBLIV_P1_CAP_V6 as u16).to_le_bytes());
        }
        for _ in 0..32 {
            blob.extend_from_slice(&(N_OBLIV_P2_CAP_V6 as u16).to_le_bytes());
        }
        blob.extend_from_slice(&[0u8; 52]);
        assert_eq!(blob.len(), HEADER_BYTES_V6);
        blob.extend_from_slice(&payload);
        assert_eq!(blob.len(), EXPECTED_BIN_BYTES_V6);
        (blob, cksum)
    }

    #[test]
    fn test_v6_blackwell_python_exact_parity() {
        let (blob, cksum) = synth_parm6_blob(-2.0, 4.0);
        assert_eq!(cksum, 0x734188d7, "Synthetic 17.05 MB PARM6 payload FNV-32 must match Python bit-for-bit!");
        let static_ref: &'static [u8] = Box::leak(blob.into_boxed_slice());

        let model = SalienceModel::parse_static_bytes(static_ref).expect("valid 17.05 MB PARM6");
        let model_lazy = SalienceModel::parse_static_bytes_inner(static_ref, false).expect("valid lazy PARM6");
        assert!(model.is_v6() && model_lazy.is_v6());
        assert_eq!(model.version, 6);

        struct PyCase {
            name: &'static str,
            category: &'static str,
            obs_path: Option<&'static str>,
            command: Option<&'static str>,
            qctx: &'static [&'static str],
            lines: &'static [&'static str],
            exp_route: usize,
            exp_shape: u8,
            exp_expert: usize,
            exp_f128_mid: [f32; DENSE_DIM_V6],
            exp_ha_mid: &'static [u32],
            exp_hs_mid: &'static [u32],
            exp_hb_mid: &'static [u32],
            exp_hp_mid: &'static [u16],
            exp_z_fast: &'static [f32],
            exp_z_nn: &'static [f32],
            exp_z1: &'static [f32],
            exp_s2_mid: [f32; 24],
            exp_z_final: &'static [f32],
        }

        let cases = [
            PyCase {
                name: "go_gutter_code",
                category: "file_read",
                obs_path: Some("src/ledger/client.go"),
                command: None,
                qctx: &["LedgerClient", "retry_limit", "toolCallId", "src/ledger/client.go", "call_abcd1234"],
                lines: &[
                    "     1→package ledger",
                    "     2→import \"time\"",
                    "     3→// LedgerClient manages settlement timeouts",
                    "     4→type LedgerClient struct {",
                    "     5→    idleTimeout time.Duration",
                    "     6→    retryLimit int",
                    "     7→}",
                    "     8→func (c *LedgerClient) SetIdleTimeout(d time.Duration) error {",
                    "     9→    if d <= 0 {",
                    "    10→        return ErrInvalidTimeout",
                    "    11→    }",
                    "    12→    c.idleTimeout = d",
                    "    13→    return nil",
                    "    14→}",
                    "    15→func (c *LedgerClient) RetryLimit() int { return c.retryLimit }",
                    "    16→// end of ledger client",
                ],
                exp_route: 0,
                exp_shape: 0,
                exp_expert: 0,
                exp_f128_mid: [0f32, 1f32, 0.641025662f32, 0f32, 0f32, 0f32, 0f32, 0.0916666687f32, 0.0625f32, 0.9375f32, 0.1875f32, 0f32, 0.25f32, 0.533333361f32, 0.0909090936f32, 0f32, 1f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.704688072f32, 0f32, 0f32, 0f32, 0.778800786f32, 0.857142866f32, 0.5f32, 0f32, 0f32, 0f32, 0.755349457f32, 0.755349457f32, 1f32, 0.354151666f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.358333319f32, 0.251783162f32, 0.0333333351f32, 1.39163697f32, 0f32, 0.4375f32, 0.125f32, 0.122456431f32, 0.519860387f32, 0f32, 0f32, 0f32, 0.940994143f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.0833333358f32, 1.90893877f32, 0f32, 0.612968862f32, 0.211008057f32, 0.323777735f32, 0.523247063f32, 1.90893877f32, 1.97069287f32, 1.90893877f32, 0f32, -0.214149371f32, 0f32, 0.111176074f32, -0.192000553f32, 0f32, 0.23025851f32, 0f32, 0f32, 0f32, 0.708303332f32, 0.523247063f32, 0.860707998f32, 0.5f32, 0f32, 0f32, 0f32, 0f32, 0f32, -0.20485045f32, 0f32, 0f32, -0.261524647f32, 0f32, 0f32, 1f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0.522947907f32, 1f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0.166666672f32, 1f32, 0.5f32, 0f32, 0.701137602f32, 1f32, 1f32, 0.173286796f32],
                exp_ha_mid: &[15910, 46917],
                exp_hs_mid: &[28893, 37486, 112860, 65584, 81859, 113513, 103479, 50152, 76345],
                exp_hb_mid: &[79451, 50487, 90997],
                exp_hp_mid: &[4152, 22363, 15659, 4873, 28634],
                exp_z_fast: &[1.78938198f32, 1.05240202f32, 1.8511982f32, 0.319426537f32, 1.78270888f32, 3.82985759f32, 1.74769533f32, 2.9325242f32, 0.803278029f32, 1.15002012f32, 0.882409811f32, 0.150257438f32, 0.377873927f32, 1.17114937f32, 2.26119637f32, 2.10875058f32],
                exp_z_nn: &[39.8350449f32, 40.6181602f32, 36.2266235f32, 27.4890671f32, 39.7348328f32, 47.1598091f32, 40.0786285f32, 32.4888268f32, 38.7547989f32, 39.2484741f32, 39.9930649f32, 34.4081383f32, 37.6243172f32, 43.0910378f32, 34.2790108f32, 36.7741356f32],
                exp_z1: &[38.0628128f32, 38.8953819f32, 35.1372528f32, 24.6294556f32, 36.3178558f32, 45.6753845f32, 37.8307762f32, 29.7574711f32, 35.4136391f32, 37.5447731f32, 38.8299637f32, 31.1624737f32, 37.0424118f32, 40.4081497f32, 31.3807831f32, 36.7494621f32],
                exp_s2_mid: [35.4136391f32, 1f32, 0.999998987f32, 0f32, 1f32, 0f32, 0f32, 0.0624999963f32, 1f32, 0.999899983f32, 1f32, 1f32, 0f32, 1f32, 1f32, 1f32, 1f32, 0.111111112f32, 1f32, 1f32, 1f32, 0.999998987f32, 0f32, 1f32],
                exp_z_final: &[39.2231636f32, 40.4594231f32, 37.8856812f32, 26.8779755f32, 37.4019775f32, 48.2061539f32, 37.2054977f32, 32.5378609f32, 35.6268501f32, 38.0566025f32, 39.1840248f32, 31.6359844f32, 36.6739922f32, 40.6008682f32, 33.4769211f32, 35.4998817f32],
            },
            PyCase {
                name: "grep_search",
                category: "search",
                obs_path: None,
                command: Some("rg -n handle_timeout src/"),
                qctx: &["IdleTimeoutHandler", "src/server/idle_timeout.rs", "handle_timeout"],
                lines: &[
                    "src/server/idle_timeout.rs:12: // IdleTimeoutHandler comment",
                    "src/server/idle_timeout.rs-13- use std::time::Duration;",
                    "src/server/idle_timeout.rs:14: pub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {",
                    "--",
                    "tests/idle_test.rs:88: assert_eq!(handler.handle_timeout(1).is_ok(), true);",
                ],
                exp_route: 1,
                exp_shape: 0,
                exp_expert: 2,
                exp_f128_mid: [1.99906f32, 1f32, 0.9230769f32, 1f32, 0f32, 0f32, 0f32, 0.6666667f32, 0.2f32, 1f32, 0.2f32, 0f32, 0.0625f32, 0.5f32, 0.025f32, 0.05f32, 1f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 1.009782f32, 1f32, 1f32, 0f32, 0f32, 1f32, 1f32, 0.125f32, 1.99906f32, 0f32, 0f32, 0.5880034f32, 0.6131472f32, 1f32, 0.2239699f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0.2197225f32, 0.5f32, 0.2375f32, 0.882005f32, 0.9666666f32, 1.787302f32, 0.1547411f32, 0.8f32, 0.6f32, 1f32, 0.5756463f32, 1.098403f32, 0.8086165f32, 0.8004117f32, 1.04896f32, 0f32, 0f32, 1f32, 0f32, 0f32, 1f32, 1f32, 0f32, 0.6666667f32, 0.1440033f32, 0f32, 0.882005f32, 0f32, 1.344401f32, 1.344401f32, 2.331498f32, 2.331498f32, 2.307226f32, 0f32, 0.3059019f32, 0.2721568f32, 0.3546217f32, 0.460628f32, 0.6f32, 0.270805f32, 1f32, 1f32, 0f32, 0.4479399f32, 1.344401f32, 1f32, -0.125f32, 0f32, 0f32, 0f32, 0f32, 0.5571929f32, 0.1098182f32, 0.5934994f32, 0.7971771f32, 0.1168194f32, 0.6891175f32, 1f32, 1f32, 1f32, 0.5f32, 0.9166667f32, 0f32, 0f32, 0f32, 0f32, 1f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 1f32, 1f32, 0f32, 1.454652f32, 1f32, 1f32, 0.1732868f32],
                exp_ha_mid: &[205257, 122578, 232527, 19352, 188223, 195869, 36202, 228882, 46917, 112164, 120053, 243231, 12870, 36202, 136217, 234167, 22173, 161177, 224689, 91890, 227524, 211150, 109827, 47848],
                exp_hs_mid: &[10298, 56187, 23550, 56187, 113462, 83893, 83370, 10298, 56187, 64814, 127967, 100333, 65396, 39804, 31748, 97210, 70819, 102599, 107105, 120874, 116103, 40700],
                exp_hb_mid: &[65455, 8197, 109113, 47167, 115341, 46081, 37382, 57490, 20666, 129950, 111678, 108832, 118402, 111007, 94391, 40179, 108832, 116662],
                exp_hp_mid: &[4152, 6717, 7493, 12596, 29291, 31622, 23951, 25625],
                exp_z_fast: &[3.85983253f32, 5.45906162f32, 6.44632244f32, 8.03177643f32, 9.2734127f32],
                exp_z_nn: &[7.68230438f32, -4.00214291f32, -4.83466434f32, -1.40613174f32, -3.50040817f32],
                exp_z1: &[9.43196487f32, -4.14583111f32, -0.822620392f32, -1.14048767f32, -0.596348047f32],
                exp_s2_mid: [-0.822620392f32, 0.3052077f32, 0.305231839f32, -0.231106311f32, 0.600000024f32, 0.706471801f32, 0.444078952f32, 0.159117922f32, 0.773415923f32, 0.310098886f32, 0.0155835813f32, 0.242230833f32, 0.176300496f32, 0.999919891f32, 0.999919891f32, 0.403228492f32, 0.403228492f32, 0.333333343f32, 0.333333343f32, 0.999919891f32, 0.3052077f32, 0.999996722f32, 0f32, 0f32],
                exp_z_final: &[12.1390247f32, -1.84948111f32, 2.34094954f32, 1.35459232f32, 2.53936195f32],
            },
            PyCase {
                name: "log_and_waste",
                category: "cmd_other",
                obs_path: None,
                command: Some("kubectl logs deploy/ledger-api"),
                qctx: &["ERROR", "connection refused", "ledger-api"],
                lines: &[
                    "2026-11-30T09:00:01Z INFO healthcheck ok",
                    "2026-11-30T09:00:02Z INFO healthcheck ok",
                    "2026-11-30T09:00:03Z ERROR dial tcp 10.0.0.8:5432: connection refused",
                    "  at src/ledger/client.go:42",
                    "blob=9f8e7d6c5b4a3210fedcba9876543210abcd",
                    "summary: 1 failed, 2 passed",
                ],
                exp_route: 5,
                exp_shape: 2,
                exp_expert: 2,
                exp_f128_mid: [0.7278045f32, 1f32, 0.5116279f32, 0f32, 0f32, 0f32, 0f32, 0.2166667f32, 0.1666667f32, 0.8333333f32, 0f32, 0f32, 0.125f32, 0.6f32, 0.07692308f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0.7278045f32, 1f32, 0f32, 0f32, 0f32, 0.7788008f32, 0f32, 0.25f32, 0.7278045f32, 0f32, 0f32, 0.549697f32, 0.6437928f32, 1f32, 0.2432388f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.4583333f32, 0.549697f32, 0.3166667f32, 0f32, 0f32, 0.3333333f32, 0.3333333f32, 0f32, 0.3465736f32, 0.6819245f32, 0.6819245f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0.25f32, 1.920217f32, 0f32, 0.7049267f32, 0.1072988f32, 0.5473443f32, 0.5473443f32, 1.920217f32, 1.920217f32, 0f32, 0f32, 0.3442733f32, 0f32, 0.2491945f32, -0.3409875f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.4864775f32, 0.5473443f32, 0f32, -0.25f32, 0f32, 0f32, 0f32, 0.6065307f32, 0.4969322f32, 0.2290768f32, 0.5164729f32, 0.6131101f32, 0.1925541f32, 0.4620273f32, 0f32, 0f32, 0f32, 1f32, 0.3333333f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 1f32, 1f32, 0f32, 1.020924f32, 1f32, 1f32, 0.1732868f32],
                exp_ha_mid: &[108904, 205257, 48492, 130581, 52941, 193502, 261586, 16583, 222987, 46917],
                exp_hs_mid: &[75799, 104189, 35673, 81278, 80648, 87682, 35210, 52445, 19818, 86612, 65966, 58800],
                exp_hb_mid: &[25665, 105489, 76290, 60989, 28834, 110137, 110137, 109702, 118402],
                exp_hp_mid: &[10073, 28214, 26638, 18300, 31927],
                exp_z_fast: &[-3.40221977f32, -2.14266109f32, -0.232301801f32, -1.47757888f32, -3.25756359f32, -2.73356009f32],
                exp_z_nn: &[11.8460913f32, 12.0012789f32, 22.283392f32, -4.07326412f32, 11.3555136f32, 0.165193796f32],
                exp_z1: &[12.4557037f32, 12.7640705f32, 23.8549232f32, -3.00959611f32, 10.0890818f32, -0.605278254f32],
                exp_s2_mid: [-3.00959611f32, 0.0469942316f32, 0.0469941832f32, -1.72752309f32, 0.166666672f32, 0.989319444f32, 0.882113814f32, 0.010680303f32, 0.891766548f32, 0.0469895341f32, 1f32, 0.999958456f32, -0.952984989f32, 1f32, 1f32, 0.870617747f32, 0.870617747f32, 0.5f32, 0.5f32, 1f32, 0f32, 0.999978721f32, 0f32, 1f32],
                exp_z_final: &[13.2631941f32, 13.2029209f32, 25.8487129f32, -5.60640621f32, 10.877862f32, -0.324338257f32],
            },
            PyCase {
                name: "prose_markdown",
                category: "file_read",
                obs_path: Some("docs/architecture.md"),
                command: None,
                qctx: &["quorum", "snapshot", "raft_election"],
                lines: &[
                    "# Consensus Architecture Overview",
                    "",
                    "The cluster maintains linearizable state across regional zones using Raft.",
                    "Every write request must reach a strict quorum before returning success.",
                    "Periodic snapshot compaction keeps the write-ahead log bounded in size.",
                    "Leader failover triggers raft_election within two heartbeat intervals.",
                ],
                exp_route: 6,
                exp_shape: 4,
                exp_expert: 0,
                exp_f128_mid: [0.7278045f32, 1f32, 0.952381f32, 0f32, 0f32, 0f32, 0f32, 0.6f32, 0.1666667f32, 1f32, 0.1666667f32, 0f32, 0f32, 0.6f32, 0f32, 0.01388889f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.7278045f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.7278045f32, 0f32, 0f32, 0.622956f32, 0.6437928f32, 1f32, 0.2432388f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.6041667f32, 1.03826f32, 1f32, 0f32, 0.17417f32, 0.6666667f32, 0.1666667f32, 0f32, 0.4479399f32, 0.6819245f32, 0.6819245f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.375f32, 0.1688187f32, 1.363849f32, 1.03826f32, 1.110831f32, 0.8191648f32, 0.8191648f32, 2.018472f32, 2.018472f32, 0f32, 0.1688187f32, 0.2282389f32, 0f32, 0.2512707f32, 0.2241524f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.4023595f32, 1.228747f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.403235f32, 0.2320433f32, 0.8885449f32, 0.5299385f32, 0.0355878f32, 0.5189399f32, 0f32, 0f32, 0f32, 1f32, 0.3333333f32, 0.2643974f32, 1f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 1f32, 1f32, 0f32, 0f32, 1.268084f32, 1f32, 1f32, 0.1732868f32],
                exp_ha_mid: &[117092, 137647, 107803, 44796, 31747, 184597, 216754, 230016, 66990, 190376, 178264, 123410, 174254, 26356, 97421, 231125, 165808, 83180, 16180, 242366, 109997, 224885, 100729, 71193],
                exp_hs_mid: &[68322, 14861, 82290, 6383, 29514, 81533, 55532, 129731, 102240, 15001, 61317, 57697],
                exp_hb_mid: &[89032, 74782, 84786, 55440, 121292, 9652, 119758, 14575, 45373, 109702],
                exp_hp_mid: &[11941, 16096, 18197, 245],
                exp_z_fast: &[-8.7644043f32, -8.38977242f32, -8.31650257f32, -8.93383503f32, -6.48183155f32, -7.94941282f32],
                exp_z_nn: &[-12.9462509f32, -12.9492645f32, -12.4748926f32, -13.2107773f32, -10.3917351f32, -10.5520086f32],
                exp_z1: &[-11.9644232f32, -12.5888681f32, -12.0092449f32, -14.0781498f32, -8.46209908f32, -9.62101269f32],
                exp_s2_mid: [-14.0781498f32, 7.69018698e-07f32, 0.00362260477f32, -0.00569385896f32, 1f32, 0f32, 0f32, 0.00263522542f32, 0.465697467f32, 0.00769018708f32, 6.08763412e-06f32, 0.000211283361f32, -0.000107916479f32, 0.000211283361f32, 0.000211283361f32, 5.80107444e-05f32, 5.80107444e-05f32, 0.5f32, 0f32, 0.000211283361f32, 0f32, 0.434714854f32, 1f32, 1f32],
                exp_z_final: &[-15.7550631f32, -14.936058f32, -14.7969046f32, -16.2168598f32, -10.7456894f32, -10.8608627f32],
            },
            PyCase {
                name: "structured_yaml",
                category: "file_read",
                obs_path: Some("deploy/service.yaml"),
                command: None,
                qctx: &["replicas", "ledger-api", "port"],
                lines: &[
                    "apiVersion: apps/v1",
                    "kind: Deployment",
                    "metadata:",
                    "  name: ledger-api",
                    "spec:",
                    "  replicas: 3",
                    "  port: 8080",
                ],
                exp_route: 7,
                exp_shape: 3,
                exp_expert: 0,
                exp_f128_mid: [0.7896406f32, 1f32, 0.9285714f32, 0f32, 0f32, 0f32, 0f32, 0.1333333f32, 0.1428571f32, 1f32, 0f32, 0f32, 0.125f32, 0.5f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.7896406f32, 1f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.25f32, 0.7896406f32, 0f32, 0f32, 0.6666667f32, 0.6666667f32, 1f32, 0.2599302f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.05833333f32, 0.3333333f32, 0.2166667f32, 0f32, 0f32, 0.2857143f32, 0f32, 0f32, 0.2746531f32, 0.7125847f32, 0.7125847f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.25f32, 0f32, 0f32, 0.1111111f32, 0.1111111f32, 0.4071913f32, 0.4071913f32, 1.425169f32, 1.425169f32, 0f32, 0f32, 0.527038f32, 0f32, 0.4706167f32, 0.273517f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0.5198604f32, 0.4071913f32, 0f32, -0.25f32, 0f32, 0f32, 0f32, 0f32, 0.6434981f32, 0.5282359f32, 1f32, 0.73895f32, 0.5000194f32, 1f32, 0f32, 0f32, 0f32, 1f32, 0.5f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 1f32, 0f32, 1f32, 0f32, 0f32, 1f32, 1f32, 0f32, 0f32, 1.230042f32, 1f32, 1f32, 0.1732868f32],
                exp_ha_mid: &[203654, 48492, 130581, 52941, 175623],
                exp_hs_mid: &[97932, 93781, 119836, 113397, 64906, 114939, 52445, 19818, 86612, 65966, 59670, 102152],
                exp_hb_mid: &[38034, 96219, 118402, 109267],
                exp_hp_mid: &[26089, 16470, 18641, 8459],
                exp_z_fast: &[1.94412458f32, 3.21674037f32, 1.35842109f32, 1.33657146f32, 2.91857743f32, 2.35463643f32, 3.76254129f32],
                exp_z_nn: &[-34.1616669f32, -35.5349045f32, -35.3835297f32, -33.0214767f32, -30.4929409f32, -32.0744057f32, -28.8493137f32],
                exp_z1: &[-34.2353096f32, -36.0963478f32, -35.6669922f32, -32.251545f32, -29.9333096f32, -31.6545506f32, -28.6271458f32],
                exp_s2_mid: [-32.251545f32, 2.06115369e-09f32, 0.00205691415f32, 0f32, 1f32, 0f32, 0f32, 0.00203183829f32, 1f32, 2.06115365e-05f32, 2.06115369e-09f32, 2.06115369e-09f32, 0f32, 2.06115369e-09f32, 2.06115369e-09f32, 2.06115369e-09f32, 2.06115369e-09f32, 0.25f32, 0f32, 2.06115369e-09f32, 0f32, 0.00205691415f32, 0f32, 0f32],
                exp_z_final: &[-34.3571014f32, -36.5707588f32, -36.1129417f32, -33.7552261f32, -30.2146893f32, -32.6852913f32, -30.3144455f32],
            },
        ];

        for tc in &cases {
            let raw_cid = category_str_to_id_v6(tc.category);
            let v4_cid = if raw_cid < 6 { raw_cid } else { 0 };
            let qclean = clean_qctx_list_v6(tc.qctx);
            let mut qctx_sess = Session::load(&format!("parm6_qctx_{}", tc.name));
            for q in &qclean {
                qctx_sess.boost_focus_from_text(q, 1.0);
            }
            let mut full_sess = Session::load(&format!("parm6_full_{}", tc.name));
            for q in &qclean {
                full_sess.boost_focus_from_text(q, 1.0);
            }
            if let Some(cmd) = tc.command {
                full_sess.boost_focus_from_text(cmd, 1.0);
            }
            if let Some(op) = tc.obs_path {
                if v4_cid != 0 {
                    full_sess.boost_focus_from_text(op, 1.0);
                }
            }
            let doc_focus = full_sess.build_doc_focus(tc.lines);
            let qctx_focus = qctx_sess.build_doc_focus(tc.lines);

            let doc = extract_doc_features_v6(
                tc.lines,
                &doc_focus,
                Some(&qctx_focus),
                raw_cid,
                tc.obs_path,
                tc.command,
                tc.qctx,
            );
            assert_eq!(doc.route_id, tc.exp_route, "[{}] route_id mismatch", tc.name);
            assert_eq!(doc.doc_shape, tc.exp_shape, "[{}] doc_shape mismatch", tc.name);

            let mid = tc.lines.len() / 2;
            let mut max_f_diff = 0.0f32;
            for k in 0..DENSE_DIM_V6 {
                let d = (doc.dense[mid][k] - tc.exp_f128_mid[k]).abs();
                assert!(
                    d < 1e-5,
                    "[{}] feat128[{}] mismatch: rust={} py={} diff={}",
                    tc.name, k, doc.dense[mid][k], tc.exp_f128_mid[k], d
                );
                max_f_diff = max_f_diff.max(d);
            }

            let (ha_st, ha_cnt) = doc.ha_spans[mid];
            let (hs_st, hs_cnt) = doc.hs_spans[mid];
            let (hb_st, hb_cnt) = doc.hb_spans[mid];
            let (hp_st, hp_cnt) = doc.path_spans[doc.line_path_idx[mid] as usize];
            assert_eq!(&doc.ha_buckets[ha_st as usize..ha_st as usize + ha_cnt as usize], tc.exp_ha_mid, "[{}] ha_mid", tc.name);
            assert_eq!(&doc.hs_buckets[hs_st as usize..hs_st as usize + hs_cnt as usize], tc.exp_hs_mid, "[{}] hs_mid", tc.name);
            assert_eq!(&doc.hb_buckets[hb_st as usize..hb_st as usize + hb_cnt as usize], tc.exp_hb_mid, "[{}] hb_mid", tc.name);
            assert_eq!(&doc.path_buckets[hp_st as usize..hp_st as usize + hp_cnt as usize], tc.exp_hp_mid, "[{}] hp_mid", tc.name);

            let d_sca = model.score_doc_v6_diag_scalar(&doc);
            let d_avx = {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                        unsafe { model.score_doc_v6_diag_avx2_fma(&doc, true) }
                    } else {
                        model.score_doc_v6_diag_scalar(&doc)
                    }
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    model.score_doc_v6_diag_scalar(&doc)
                }
            };
            assert_eq!(d_sca.route, tc.exp_route, "[{}] scalar route", tc.name);
            assert_eq!(d_avx.route, tc.exp_route, "[{}] avx2 route", tc.name);
            assert_eq!(d_sca.expert, tc.exp_expert, "[{}] scalar expert", tc.name);
            assert_eq!(d_avx.expert, tc.exp_expert, "[{}] avx2 expert", tc.name);

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let df_fast = max_diff(&d_avx.z_fast, tc.exp_z_fast);
            let df_nn = max_diff(&d_avx.z_nn, tc.exp_z_nn);
            let df_z1 = max_diff(&d_avx.z1, tc.exp_z1);
            let df_s2 = max_diff(&d_avx.s2_ctx[mid], &tc.exp_s2_mid);
            let df_fin_py = max_diff(&d_avx.z_final, tc.exp_z_final);
            let df_fin_sca_py = max_diff(&d_sca.z_final, tc.exp_z_final);
            let df_avx_sca = max_diff(&d_avx.z_final, &d_sca.z_final);
            let df_mk_avx_sca = max_diff(&d_avx.z_mk, &d_sca.z_mk);

            println!(
                "PARM6 Python Parity [{:15} r={} e={}]: feat128={:.2e} z_fast={:.2e} z_nn={:.2e} z1={:.2e} s2={:.2e} z_fin_py={:.2e} avx_sca={:.2e} mk={:.2e}",
                tc.name, d_avx.route, d_avx.expert, max_f_diff, df_fast, df_nn, df_z1, df_s2, df_fin_py, df_avx_sca, df_mk_avx_sca
            );
            let max_abs_z = tc.exp_z_final.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
            assert!(df_fast < 1e-5, "[{}] z_fast diff {} >= 1e-5", tc.name, df_fast);
            assert!(df_nn < 1e-5, "[{}] z_nn diff {} >= 1e-5", tc.name, df_nn);
            assert!(df_z1 < 1e-5, "[{}] z1 diff {} >= 1e-5", tc.name, df_z1);
            assert!(df_s2 < 1e-5, "[{}] s2_ctx diff {} >= 1e-5", tc.name, df_s2);
            assert!(df_fin_py < 1e-5, "[{}] z_final(avx-py) diff {} >= 1e-5", tc.name, df_fin_py);
            assert!(df_fin_sca_py < 1e-5, "[{}] z_final(sca-py) diff {} >= 1e-5", tc.name, df_fin_sca_py);
            assert!(df_avx_sca / max_abs_z < 1e-6, "[{}] z_final(avx-sca) rel diff {} >= 1e-6", tc.name, df_avx_sca / max_abs_z);
            assert!(df_mk_avx_sca < 1e-5, "[{}] z_mk(avx-sca) diff {} >= 1e-5", tc.name, df_mk_avx_sca);

            let (zl, mkl, rl, el) = model_lazy.score_doc_v6_dual_logits(&doc);
            assert_eq!(rl, d_avx.route);
            assert_eq!(el, d_avx.expert);
            assert_eq!(zl, d_avx.z_final);
            assert_eq!(mkl, d_avx.z_mk);
        }
    }

    #[test]
    fn test_v6_blackwell_17mb_avx2_parity_and_microbench() {

        let mut x224 = [0.0f32; IN_DIM_V6];
        for k in 0..IN_DIM_V6 {
            x224[k] = -1.25 + (k as f32) * (4.5 / (IN_DIM_V6 as f32));
        }
        x224[0] = -1.0;
        x224[1] = -1.0 + 0.5 / 32.0;
        x224[2] = -1.0 + 1.5 / 32.0;
        x224[3] = -1.0 + 2.5 / 32.0;
        x224[4] = 3.0 - 0.5 / 32.0;
        let q_sca = quantize_x_u8_224_scalar(&x224);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let q_avx = unsafe { quantize_x_u8_224_avx2(&x224) };
            assert_eq!(q_avx, q_sca, "224-dim AVX2 vs scalar quantize_x_u8 must be 0 ULP identical!");
        }

        let (blob, _) = synth_parm6_blob(-0.15, 0.25);
        let static_ref: &'static [u8] = Box::leak(blob.into_boxed_slice());
        let model = SalienceModel::parse_static_bytes(static_ref).expect("valid 17.05 MB PARM6");
        assert!(model.is_v6());

        let base_lines = [
            "     1→// Idle timeout module for server connections",
            "     2→use std::time::Duration;",
            "     3→",
            "     4→pub fn handle_timeout(&mut self, conn_id: u64) -> Result<(), IdleTimeoutError> {",
            "     5→    if self.elapsed > self.max_idle {",
            "     6→        return Err(IdleTimeoutError::Expired(conn_id));",
            "     7→    }",
            "     8→    Ok(())",
            "     9→}",
            "    10→fn helper_check(val: usize) -> bool { val > 0 }",
        ];
        let mut sess = Session::load("v6_blackwell_17mb_bench");
        sess.boost_focus_from_text("IdleTimeoutHandler handle_timeout src/server/idle_timeout.rs", 1.0);
        let doc40: Vec<&str> = (0..40).map(|i| base_lines[i % base_lines.len()]).collect();
        let df40 = sess.build_doc_focus(&doc40);

        for route in 0..NUM_ROUTES_V6 {
            let mut doc_f = extract_doc_features_v6(
                &doc40,
                &df40,
                Some(&df40),
                route as u8,
                Some("src/server/idle_timeout.rs"),
                None,
                &["IdleTimeoutHandler", "handle_timeout", "src/server/idle_timeout.rs"],
            );
            doc_f.route_id = route;
            let (z_avx, mk_avx, r_avx, e_avx) = model.score_doc_v6_dual_logits(&doc_f);
            let (z_sca, mk_sca, r_sca, e_sca) = model.score_doc_v6_dual_logits_scalar(&doc_f);
            assert_eq!(r_avx, r_sca);
            assert_eq!(e_avx, e_sca, "Doc-MoE expert mismatch on route {}", route);
            let max_z = z_avx.iter().zip(z_sca.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_abs_z = z_sca.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
            let max_mk = mk_avx.iter().zip(mk_sca.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_abs_mk = mk_sca.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
            println!(
                "  route={} exp={} max|z_avx-z_sca|={:.2e} (rel={:.2e}, max|z|={:.2}) max|mk|={:.2e} (rel={:.2e}, max|mk|={:.2})",
                route, e_avx, max_z, max_z / max_abs_z, max_abs_z, max_mk, max_mk / max_abs_mk, max_abs_mk
            );
            assert!(max_z / max_abs_z < 1e-5, "PARM6 AVX2 vs Scalar rel z_sal diff {} >= 1e-5 on route {}", max_z / max_abs_z, route);
            assert!(max_mk / max_abs_mk < 1e-5, "PARM6 AVX2 vs Scalar rel z_mk diff {} >= 1e-5 on route {}", max_mk / max_abs_mk, route);
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let v6 = model.v6.as_deref().unwrap();
            let doc_f = extract_doc_features_v6(&doc40, &df40, Some(&df40), 0, Some("src/server/idle_timeout.rs"), None, &[]);
            let catlex0 = vec![[0.1f32; CATLEX_DIM_V6]; doc40.len()];
            let zf0: Vec<f32> = (0..doc40.len()).map(|i| (i as f32) * 0.05 - 1.0).collect();
            let zn0: Vec<f32> = (0..doc40.len()).map(|i| (i as f32) * 0.07 - 1.3).collect();
            let sa0 = vec![[0.1, -0.2, 0.3, -0.4, 0.05, -0.15]; doc40.len()];
            let p1_avx = unsafe { apply_obliv6_v6_p1_avx2(v6, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, 0) };
            let p1_sca = apply_obliv6_v6_p1_scalar(v6, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, 0);
            assert_eq!(p1_avx, p1_sca, "PARM6 Pass-1 OblivTree6 vpshufb AVX2 vs Scalar MUST be 0-ULP exact!");

            let s2 = compute_stage2_ctx_24_doc_v6(&p1_avx, &doc_f);
            let p2_avx = unsafe { apply_obliv6_v6_p2_avx2(v6, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, &p1_avx, &s2, 0) };
            let p2_sca = apply_obliv6_v6_p2_scalar(v6, &doc_f.dense, &catlex0, &zf0, &zn0, &sa0, &p1_sca, &s2, 0);
            assert_eq!(p2_avx, p2_sca, "PARM6 Pass-2 OblivTree6 vpshufb AVX2 vs Scalar MUST be 0-ULP exact!");
        }

        let emb_model = SalienceModel::load_embedded();
        let dp_emb = emb_model.predict_doc_dual(&doc40, "file_read", &df40);
        assert_eq!(dp_emb.sal.len(), doc40.len());
        assert_eq!(dp_emb.mk.len(), doc40.len());
        if !emb_model.is_v6() {
            assert_eq!(dp_emb.sal, dp_emb.mk, "On V5, DualPred.mk must equal DualPred.sal!");
        }
        let dp_v6 = model.predict_doc_dual(&doc40, "file_read", &df40);
        assert_eq!(dp_v6.sal.len(), doc40.len());
        assert_eq!(dp_v6.mk.len(), doc40.len());
        assert_eq!(dp_v6.route, 0);
        assert_ne!(dp_v6.sal, dp_v6.mk, "On V6, DualPred.mk must reflect the independent z_mk head!");
        assert_eq!(model.predict_doc(&doc40, "file_read", &df40), dp_v6.sal);

        let doc1k: Vec<&str> = (0..1000).map(|i| base_lines[i % base_lines.len()]).collect();
        let df1k = sess.build_doc_focus(&doc1k);
        let qctx_arr = ["IdleTimeoutHandler", "handle_timeout", "src/server/idle_timeout.rs"];
        let iters = if cfg!(debug_assertions) { 1 } else { 100 };

        let t_ext = std::time::Instant::now();
        let mut doc_f1k = extract_doc_features_v6(&doc1k, &df1k, Some(&df1k), 0, Some("src/server/idle_timeout.rs"), None, &qctx_arr);
        for _ in 1..iters {
            doc_f1k = extract_doc_features_v6(&doc1k, &df1k, Some(&df1k), 0, Some("src/server/idle_timeout.rs"), None, &qctx_arr);
        }
        let dt_feat_ms = (t_ext.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

        let diag1k = model.score_doc_v6_diag_scalar(&doc_f1k);
        let mut zf_sorted = diag1k.z_fast.clone();
        zf_sorted.sort_by(|a, b| a.total_cmp(b));
        let cal_lo = zf_sorted[(zf_sorted.len() * 35) / 100];
        let cal_hi = zf_sorted[(zf_sorted.len() * 60) / 100];
        let active_pct = (diag1k.z_fast.iter().filter(|&&z| z > cal_lo && z < cal_hi).count() as f64) * 100.0 / (doc1k.len() as f64);
        let (bench_blob, _) = synth_parm6_blob(cal_lo, cal_hi);
        let bench_ref: &'static [u8] = Box::leak(bench_blob.into_boxed_slice());
        let bench_model = SalienceModel::parse_static_bytes_inner(bench_ref, false).expect("valid bench PARM6");

        for _ in 0..3 {
            let _ = bench_model.score_doc_v6_dual_logits(&doc_f1k);
        }
        let t_inf = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            let (zs, mks, _, _) = bench_model.score_doc_v6_dual_logits(&doc_f1k);
            acc += zs[0] + zs[999] + mks[0];
        }
        let dt_inf_ms = (t_inf.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
        assert!(acc.is_finite());
        println!(
            "PARM v6-Blackwell (17.055 MB, {:.1}% Stage-2 Heavy) 1K lines: feat128+4tier={:.4} ms | model_infer={:.4} ms | END_TO_END={:.4} ms",
            active_pct,
            dt_feat_ms,
            dt_inf_ms,
            dt_feat_ms + dt_inf_ms
        );
        #[cfg(not(debug_assertions))]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            assert!(
                dt_inf_ms <= 0.75,
                "PARM6 1K-line AVX2 inference {:.4} ms exceeded 0.75 ms budget!",
                dt_inf_ms
            );
        }
    }

    fn run_v6_blackwell_external_golden_json_parity() {
        let golden_path = match std::env::var("PARE_PARM6_GOLDEN_JSON") {
            Ok(v) if !v.trim().is_empty() => v,
            _ => return,
        };
        let raw_json = std::fs::read_to_string(&golden_path)
            .unwrap_or_else(|e| panic!("Failed to read PARE_PARM6_GOLDEN_JSON ({}): {}", golden_path, e));
        let root = crate::json::parse(&raw_json)
            .unwrap_or_else(|e| panic!("Failed to parse PARE_PARM6_GOLDEN_JSON ({}): {}", golden_path, e));

        let json_f32 = |v: &crate::json::Json| -> Option<f32> {
            match v {
                crate::json::Json::Num(s) => s.parse::<f32>().ok(),
                _ => None,
            }
        };
        let json_f32_vec = |v: &crate::json::Json| -> Vec<f32> {
            v.as_arr()
                .expect("expected JSON float array")
                .iter()
                .map(|x| json_f32(x).expect("expected finite JSON number"))
                .collect()
        };
        let json_str_vec = |v: &crate::json::Json| -> Vec<String> {
            match v {
                crate::json::Json::Arr(items) => items
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect(),
                crate::json::Json::Str(s) if !s.is_empty() => vec![s.clone()],
                _ => Vec::new(),
            }
        };

        let load_parm6_file = |p: &str| -> (SalienceModel, u32) {
            let bytes = std::fs::read(p)
                .unwrap_or_else(|e| panic!("Failed to read PARM6 binary ({}): {}", p, e));
            assert_eq!(
                bytes.len(),
                EXPECTED_BIN_BYTES_V6,
                "PARM6 binary ({}) size {} != {}",
                p,
                bytes.len(),
                EXPECTED_BIN_BYTES_V6
            );
            let cksum = fnv32_bytes(&bytes[HEADER_BYTES_V6..]);
            let static_ref: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            let m = SalienceModel::parse_static_bytes(static_ref)
                .unwrap_or_else(|| panic!("Failed to parse PARM6 binary ({})", p));
            assert!(m.is_v6(), "Loaded binary ({}) is not PARM6 (version={})", p, m.version);
            (m, cksum)
        };

        let (model, model_fnv, model_src) = match std::env::var("PARE_PARM6_BIN") {
            Ok(p) if !p.trim().is_empty() => {
                let (m, c) = load_parm6_file(&p);
                (m, c, p)
            }
            _ => {
                let emb = SalienceModel::load_embedded();
                if emb.is_v6() {
                    let c = fnv32_bytes(&EMBEDDED_MODEL_ALIGNED.0[HEADER_BYTES_V6..]);
                    (emb, c, "embedded".to_string())
                } else if let Ok(disk_head) = std::fs::read("model/salience.bin") {
                    if disk_head.len() == EXPECTED_BIN_BYTES_V6 && &disk_head[0..8] == b"PARM\x06\x00\x00\x00" {
                        let (m, c) = load_parm6_file("model/salience.bin");
                        (m, c, "model/salience.bin".to_string())
                    } else if let Some(bp) = root.get("binary_path").and_then(|v| v.as_str()) {
                        let (m, c) = load_parm6_file(bp);
                        (m, c, bp.to_string())
                    } else {
                        panic!("No PARM6 binary found (embedded is v{}, set PARE_PARM6_BIN or install PARM6 to model/salience.bin)", emb.version);
                    }
                } else if let Some(bp) = root.get("binary_path").and_then(|v| v.as_str()) {
                    let (m, c) = load_parm6_file(bp);
                    (m, c, bp.to_string())
                } else {
                    panic!("No PARM6 binary found (embedded is v{}, set PARE_PARM6_BIN)", emb.version);
                }
            }
        };

        if let Some(exp_fnv) = root.get("payload_fnv32").and_then(|v| v.as_str()) {
            let got_fnv = format!("0x{:08x}", model_fnv);
            assert_eq!(
                got_fnv.to_ascii_lowercase(),
                exp_fnv.to_ascii_lowercase(),
                "PARM6 binary ({}) FNV-32 mismatch vs golden JSON ({}): got {} expected {}",
                model_src,
                golden_path,
                got_fnv,
                exp_fnv
            );
        }

        let cases = root
            .get("golden_cases")
            .and_then(|v| v.as_arr())
            .expect("Golden JSON missing 'golden_cases' array");
        assert!(!cases.is_empty(), "Golden JSON 'golden_cases' array is empty");

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let mut worst_avx_py = 0.0f32;
        let mut worst_sca_py = 0.0f32;
        let mut worst_avx_sca = 0.0f32;
        let mut worst_prob_py = 0.0f32;
        let mut worst_feat = 0.0f32;
        let pid = std::process::id();

        for (idx, tc) in cases.iter().enumerate() {
            let exp_route = tc
                .get("route_id")
                .and_then(|v| v.as_i64())
                .expect("golden case missing route_id") as usize;
            let route_name = tc
                .get("route_name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let raw_cid = tc
                .get("raw_cid")
                .and_then(|v| v.as_i64())
                .map(|x| x as u8)
                .unwrap_or(exp_route as u8);
            let exp_shape = tc.get("doc_shape").and_then(|v| v.as_i64()).map(|x| x as u8);
            let exp_expert = tc.get("expert_id").and_then(|v| v.as_i64()).map(|x| x as usize);
            let exp_slot = tc.get("slot_id").and_then(|v| v.as_i64()).map(|x| x as usize);
            let obs_path = tc
                .get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let command = tc
                .get("command")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let qctx_owned = tc
                .get("query_context")
                .map(&json_str_vec)
                .unwrap_or_default();
            let qctx_refs: Vec<&str> = qctx_owned.iter().map(|s| s.as_str()).collect();
            let lines_owned = tc
                .get("lines")
                .map(&json_str_vec)
                .expect("golden case missing lines");
            assert!(!lines_owned.is_empty(), "[route {} {}] empty lines", exp_route, route_name);
            let line_refs: Vec<&str> = lines_owned.iter().map(|s| s.as_str()).collect();

            let py_z_final = json_f32_vec(
                tc.get("z_final").expect("golden case missing z_final"),
            );
            let py_prob = tc.get("prob").map(&json_f32_vec);
            let n_vec = tc
                .get("n_vectors")
                .and_then(|v| v.as_i64())
                .map(|x| x as usize)
                .unwrap_or(py_z_final.len());
            let k = n_vec.min(py_z_final.len()).min(line_refs.len());
            assert!(k > 0, "[route {} {}] n_vectors == 0", exp_route, route_name);

            let category = match raw_cid {
                0 => "file_read",
                1 => "search",
                2 => "test",
                3 => "build",
                4 => "git",
                5 => "cmd_other",
                6 => "prose_doc",
                7 => "structured",
                _ => "cmd_other",
            };
            let v4_cid = if raw_cid < 6 { raw_cid } else { 0 };
            let qclean = clean_qctx_list_v6(&qctx_refs);

            let qctx_focus_opt = if !qclean.is_empty() {
                let mut qsess = Session::load(&format!("parm6_ext_qctx_{}_{}", pid, idx));
                for q in &qclean {
                    qsess.boost_focus_from_text(q, 1.0);
                }
                Some(qsess.build_doc_focus(&line_refs))
            } else {
                None
            };
            let mut full_sess = Session::load(&format!("parm6_ext_full_{}_{}", pid, idx));
            for q in &qclean {
                full_sess.boost_focus_from_text(q, 1.0);
            }
            if let Some(cmd) = command {
                full_sess.boost_focus_from_text(cmd, 1.0);
            }
            if let Some(op) = obs_path {
                if v4_cid != 0 {
                    full_sess.boost_focus_from_text(op, 1.0);
                }
            }
            let doc_focus = full_sess.build_doc_focus(&line_refs);

            let dp = model.predict_doc_dual_with_context(
                &line_refs,
                category,
                &doc_focus,
                qctx_focus_opt.as_ref(),
                obs_path,
                command,
                &qctx_refs,
            );
            assert_eq!(
                dp.route, exp_route,
                "[route {} {}] predict_doc_dual_with_context route mismatch",
                exp_route, route_name
            );
            assert_eq!(dp.sal.len(), line_refs.len());
            assert_eq!(dp.mk.len(), line_refs.len());

            let doc = extract_doc_features_v6(
                &line_refs,
                &doc_focus,
                qctx_focus_opt.as_ref(),
                raw_cid,
                obs_path,
                command,
                &qctx_refs,
            );
            assert_eq!(doc.route_id, exp_route, "[route {} {}] doc.route_id mismatch", exp_route, route_name);
            if let Some(es) = exp_shape {
                assert_eq!(doc.doc_shape, es, "[route {} {}] doc_shape mismatch", exp_route, route_name);
            }

            let mut df_feat = 0.0f32;
            let mut df_feat_loc = (0usize, 0usize, 0.0f32, 0.0f32);
            if let Some(py_f128_arr) = tc.get("feat128").and_then(|v| v.as_arr()) {
                for row_i in 0..k.min(py_f128_arr.len()) {
                    let py_row = json_f32_vec(&py_f128_arr[row_i]);
                    assert_eq!(py_row.len(), DENSE_DIM_V6);
                    for col_j in 0..DENSE_DIM_V6 {
                        let d = (doc.dense[row_i][col_j] - py_row[col_j]).abs();
                        if d > df_feat {
                            df_feat = d;
                            df_feat_loc = (row_i, col_j, doc.dense[row_i][col_j], py_row[col_j]);
                        }
                    }
                }
            }

            let (z_avx, mk_avx, r_avx, e_avx) = model.score_doc_v6_dual_logits(&doc);
            let (z_sca, mk_sca, r_sca, e_sca) = model.score_doc_v6_dual_logits_scalar(&doc);
            assert_eq!(r_avx, exp_route, "[route {} {}] AVX2 route mismatch", exp_route, route_name);
            assert_eq!(r_sca, exp_route, "[route {} {}] Scalar route mismatch", exp_route, route_name);
            assert_eq!(e_avx, e_sca, "[route {} {}] AVX2 vs Scalar expert mismatch", exp_route, route_name);
            if let Some(ee) = exp_expert {
                assert_eq!(e_avx, ee, "[route {} {}] expert_id mismatch", exp_route, route_name);
            }
            if let Some(esl) = exp_slot {
                assert_eq!(
                    r_avx * NUM_EXPERTS_V6 + e_avx,
                    esl,
                    "[route {} {}] slot_id mismatch",
                    exp_route,
                    route_name
                );
            }

            let df_avx_py = max_diff(&z_avx[..k], &py_z_final[..k]);
            let df_sca_py = max_diff(&z_sca[..k], &py_z_final[..k]);
            let df_avx_sca = max_diff(&z_avx[..k], &z_sca[..k]);
            let df_mk_avx_sca = max_diff(&mk_avx[..k], &mk_sca[..k]);
            let df_prob_py = py_prob
                .as_ref()
                .map(|pp| max_diff(&dp.sal[..k], &pp[..k]))
                .unwrap_or(0.0);

            let expected_sal: Vec<f32> = z_avx[..k]
                .iter()
                .map(|&z| sigmoid(z.clamp(-20.0, 20.0)))
                .collect();
            let df_api_sal = max_diff(&dp.sal[..k], &expected_sal);

            worst_avx_py = worst_avx_py.max(df_avx_py);
            worst_sca_py = worst_sca_py.max(df_sca_py);
            worst_avx_sca = worst_avx_sca.max(df_avx_sca);
            worst_prob_py = worst_prob_py.max(df_prob_py);
            worst_feat = worst_feat.max(df_feat);

            println!(
                "PARM6 External Golden [route={} {:10} exp={} n={}]: feat128={:.2e} | avx-py={:.2e} | sca-py={:.2e} | avx-sca={:.2e} | mk(avx-sca)={:.2e} | prob-py={:.2e}",
                exp_route, route_name, e_avx, k, df_feat, df_avx_py, df_sca_py, df_avx_sca, df_mk_avx_sca, df_prob_py
            );

            assert!(
                df_feat < 1e-5,
                "[route {} {}] feat128 diff {} >= 1e-5 at row={} col={} (rust={} py={})",
                exp_route, route_name, df_feat, df_feat_loc.0, df_feat_loc.1, df_feat_loc.2, df_feat_loc.3
            );
            assert!(df_avx_py < 1e-5, "[route {} {}] z_final(avx-py) diff {} >= 1e-5", exp_route, route_name, df_avx_py);
            assert!(df_sca_py < 1e-5, "[route {} {}] z_final(sca-py) diff {} >= 1e-5", exp_route, route_name, df_sca_py);
            assert!(df_avx_sca < 1e-5, "[route {} {}] z_final(avx-sca) diff {} >= 1e-5", exp_route, route_name, df_avx_sca);
            assert!(df_mk_avx_sca < 1e-5, "[route {} {}] z_mk(avx-sca) diff {} >= 1e-5", exp_route, route_name, df_mk_avx_sca);
            assert!(df_prob_py < 1e-5, "[route {} {}] prob(api-py) diff {} >= 1e-5", exp_route, route_name, df_prob_py);
            assert!(df_api_sal < 1e-6, "[route {} {}] predict_doc_dual_with_context sal mismatch {}", exp_route, route_name, df_api_sal);
        }

        println!(
            "PARM6 External Golden SUMMARY ({} routes, bin={}): max|feat128|={:.2e} max|avx-py|={:.2e} max|sca-py|={:.2e} max|avx-sca|={:.2e} max|prob-py|={:.2e}",
            cases.len(), model_src, worst_feat, worst_avx_py, worst_sca_py, worst_avx_sca, worst_prob_py
        );
    }

    #[test]
    fn test_v6_blackwell_external_golden_json_parity() {
        run_v6_blackwell_external_golden_json_parity();
    }

    #[test]
    fn test_parm6_golden_json_parity() {
        run_v6_blackwell_external_golden_json_parity();
    }
}
