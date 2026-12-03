//! High-speed single-diploid PedigreeDPTable solver and traceback matching `src/pedigreedptable.cpp`
//! and `src/pedigreecolumncostcomputer.cpp` bit-for-bit.
//!
//! Key algorithmic properties:
//! - Preserves exact Binary Reflected Gray Code (`src/graycodes.cpp`) tie-breaking via the exact
//!   subsequence Gray-order theorem: for any fixed surviving-read state `fwd_idx`, the dropped-read
//!   configurations visited in `GrayCodes(n_col)` order are `d(r) = (r ^ (r >> 1)) ^ s_between(fwd_idx)`.
//! - Pull-based forward projection with zero random scatter, compact backtrace storage (0 bytes for
//!   `n_end == 0`, 1 bit/state for `n_end == 1`, 1 byte/state for `2 <= n_end <= 8`), and bounded
//!   epoch checkpointing (<= 32 MiB backtrace budget per segment).
//! - Portable scalar kernels with optional ARM64 NEON acceleration (disabled cleanly under
//!   `--features disable-neon`).
//! - Deterministic Rayon parallelism across independent connected components (`bwd_width == 0`).

use rayon::prelude::*;

use crate::bam_io::build_rayon_pool;

#[cfg(all(target_arch = "aarch64", not(feature = "disable-neon")))]
use core::arch::aarch64::*;

/// Result of single-diploid MEC DP solving (matching `lib.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleDiploidDpResult {
    pub hap0_alleles: Vec<u8>,
    pub hap1_alleles: Vec<u8>,
    pub qualities: Vec<u32>,
    pub optimal_cost: u64,
    pub optimal_partitioning: Vec<u8>,
}

const ENTRY_REF: u8 = 0;
const ENTRY_ALT: u8 = 1;
const ENTRY_BLANK: u8 = 2;
const ENTRY_EQUAL_SCORES: u8 = 3;

const DEFAULT_EPOCH_BUDGET_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug)]
struct ColSpec {
    genotype: u8,
    read_ids: Vec<u32>,
    /// 0 = BLANK, 1 = REF, 2 = ALT
    kinds: Vec<u8>,
    phreds: Vec<u32>,
    total_ref: u32,
    total_alt: u32,
    bwd_width: usize,
    surv_pos: Vec<u8>,
    drop_pos: Vec<u8>,
    /// For each dropped bit `k`, bitmask over `fwd_idx` bits strictly between `drop_pos[k]` and `drop_pos[k+1]`.
    between_masks: Vec<u32>,
    /// `fwd_bit[r] = Some(s)` if bit `r` survives at forward bit `s`, else `None`.
    fwd_bit: Vec<i8>,
}

impl ColSpec {
    #[inline]
    fn n_col(&self) -> usize {
        self.read_ids.len()
    }

    #[inline]
    fn n_surv(&self) -> usize {
        self.surv_pos.len()
    }

    #[inline]
    fn n_end(&self) -> usize {
        self.drop_pos.len()
    }

    #[inline]
    fn reconstruct_gray_idx(&self, fwd_idx: u32, dropped_bits: u32) -> u32 {
        let mut g = 0u32;
        for (s, &pos) in self.surv_pos.iter().enumerate() {
            if ((fwd_idx >> s) & 1) != 0 {
                g |= 1u32 << pos;
            }
        }
        for (k, &pos) in self.drop_pos.iter().enumerate() {
            if ((dropped_bits >> k) & 1) != 0 {
                g |= 1u32 << pos;
            }
        }
        g
    }
}

#[derive(Clone, Debug)]
enum BacktraceCol {
    /// `n_end == 0`: `gray_idx == fwd_idx`, zero bytes needed.
    Identity,
    /// `n_end == 1`: 1 bit per `fwd_idx` packed into bytes (`bit = dropped_bit_0`).
    Bits1(Vec<u8>),
    /// `2 <= n_end <= 8`: 1 byte per `fwd_idx` storing the `n_end` dropped bits.
    Bytes(Vec<u8>),
    /// `n_end > 8`: full `gray_idx` per `fwd_idx`.
    FullU32(Vec<u32>),
}

impl BacktraceCol {
    #[inline]
    fn byte_len(&self) -> usize {
        match self {
            BacktraceCol::Identity => 0,
            BacktraceCol::Bits1(v) => v.len(),
            BacktraceCol::Bytes(v) => v.len(),
            BacktraceCol::FullU32(v) => v.len() * 4,
        }
    }

    #[inline]
    fn decode_gray_idx(&self, col: &ColSpec, fwd_idx: u32) -> u32 {
        match self {
            BacktraceCol::Identity => fwd_idx,
            BacktraceCol::Bits1(bits) => {
                let idx = fwd_idx as usize;
                let d = ((bits[idx >> 3] >> (idx & 7)) & 1) as u32;
                col.reconstruct_gray_idx(fwd_idx, d)
            }
            BacktraceCol::Bytes(bytes) => {
                let d = bytes[fwd_idx as usize] as u32;
                col.reconstruct_gray_idx(fwd_idx, d)
            }
            BacktraceCol::FullU32(vals) => vals[fwd_idx as usize],
        }
    }
}

/// Build per-column specs matching `src/columniterator.cpp` and `src/columnindexingscheme.cpp`.
fn build_columns(
    n_cols: usize,
    genotypes: &[u8],
    read_offsets: &[u32],
    read_var_indices: &[u32],
    read_alleles: &[u8],
    read_qualities: &[u32],
) -> Result<Vec<ColSpec>, String> {
    let n_reads = read_offsets.len() - 1;

    // Validate read ordering and variant sorting per read (exact ColumnIterator preconditions)
    let mut read_first = vec![0usize; n_reads];
    let mut read_last = vec![0usize; n_reads];
    let mut read_non_empty = vec![false; n_reads];
    let mut prev_first: i64 = -1;

    for r in 0..n_reads {
        let s = read_offsets[r] as usize;
        let e = read_offsets[r + 1] as usize;
        if s > e || e > read_var_indices.len() {
            return Err(format!("Invalid read_offsets slice [{s}..{e}) for read {r}"));
        }
        if s == e {
            continue;
        }
        read_non_empty[r] = true;
        let first = read_var_indices[s] as usize;
        if first >= n_cols {
            return Err(format!(
                "Variant index {first} out of range for n_cols={n_cols}"
            ));
        }
        if (first as i64) < prev_first {
            return Err("ColumnIterator: reads in ReadSet are not sorted.".to_string());
        }
        prev_first = first as i64;
        let mut prev_v = first;
        for &vi in &read_var_indices[(s + 1)..e] {
            let v = vi as usize;
            if v >= n_cols {
                return Err(format!(
                    "Variant index {v} out of range for n_cols={n_cols}"
                ));
            }
            if v <= prev_v {
                return Err(
                    "ColumnIterator: encountered read with unsorted or duplicate variants."
                        .to_string(),
                );
            }
            prev_v = v;
        }
        read_first[r] = first;
        read_last[r] = prev_v;
    }

    let mut cols = Vec::with_capacity(n_cols);
    // (read_id, cur_entry_idx)
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut next_read = 0usize;

    for col in 0..n_cols {
        let gt = genotypes[col];
        if gt > 2 {
            return Err("Error: Mendelian conflict".to_string());
        }

        // Remove reads whose last_col < col, preserving exact active read order
        active.retain(|&(rid, _)| read_last[rid] >= col);
        for &mut (rid, ref mut entry_idx) in &mut active {
            let end_off = read_offsets[rid + 1] as usize;
            while *entry_idx < end_off && (read_var_indices[*entry_idx] as usize) < col {
                *entry_idx += 1;
            }
        }

        let bwd_width = active.len();

        while next_read < n_reads {
            if !read_non_empty[next_read] {
                next_read += 1;
                continue;
            }
            if read_first[next_read] == col {
                active.push((next_read, read_offsets[next_read] as usize));
                next_read += 1;
            } else {
                break;
            }
        }

        let n_col = active.len();
        if n_col > 30 {
            return Err(format!(
                "Coverage {n_col} at column {col} exceeds single-diploid DP limit (30)"
            ));
        }

        let mut read_ids = Vec::with_capacity(n_col);
        let mut kinds = Vec::with_capacity(n_col);
        let mut phreds = Vec::with_capacity(n_col);
        let mut total_ref = 0u32;
        let mut total_alt = 0u32;
        let mut surv_pos = Vec::with_capacity(n_col);
        let mut drop_pos = Vec::new();
        let mut fwd_bit = vec![-1i8; n_col];

        for (slot, &(rid, entry_idx)) in active.iter().enumerate() {
            read_ids.push(rid as u32);
            let end_off = read_offsets[rid + 1] as usize;
            if entry_idx < end_off && (read_var_indices[entry_idx] as usize) == col {
                let allele = read_alleles[entry_idx];
                let phred = read_qualities[entry_idx];
                match allele {
                    ENTRY_REF => {
                        kinds.push(1);
                        phreds.push(phred);
                        total_ref = total_ref.saturating_add(phred);
                    }
                    ENTRY_ALT => {
                        kinds.push(2);
                        phreds.push(phred);
                        total_alt = total_alt.saturating_add(phred);
                    }
                    ENTRY_BLANK => {
                        kinds.push(0);
                        phreds.push(0);
                    }
                    _ => {
                        return Err(format!(
                            "Invalid allele {allele} for single-diploid DP at column {col}"
                        ));
                    }
                }
            } else {
                kinds.push(0);
                phreds.push(0);
            }

            if col + 1 < n_cols && read_last[rid] >= col + 1 {
                fwd_bit[slot] = surv_pos.len() as i8;
                surv_pos.push(slot as u8);
            } else {
                drop_pos.push(slot as u8);
            }
        }

        // Precompute `between_masks[k]` for the exact subsequence Gray-order theorem:
        // surviving bits `s` whose original bit position `surv_pos[s]` lies strictly in
        // `(drop_pos[k], drop_pos[k+1])` (where `drop_pos[n_end] = n_col`).
        let n_end = drop_pos.len();
        let mut between_masks = vec![0u32; n_end];
        for k in 0..n_end {
            let lo_pos = drop_pos[k];
            let hi_pos = if k + 1 < n_end {
                drop_pos[k + 1]
            } else {
                n_col as u8
            };
            let mut mask = 0u32;
            for (s, &spos) in surv_pos.iter().enumerate() {
                if spos > lo_pos && spos < hi_pos {
                    mask |= 1u32 << s;
                }
            }
            between_masks[k] = mask;
        }

        cols.push(ColSpec {
            genotype: gt,
            read_ids,
            kinds,
            phreds,
            total_ref,
            total_alt,
            bwd_width,
            surv_pos,
            drop_pos,
            between_masks,
            fwd_bit,
        });
    }

    Ok(cols)
}

#[inline]
fn col_cost_from_diff(gt: u8, total_ref: u32, total_alt: u32, diff: i32) -> u32 {
    match gt {
        0 => total_alt,
        2 => total_ref,
        _ => {
            let c01 = (total_ref as i32 - diff) as u32;
            let c10 = (total_alt as i32 + diff) as u32;
            c01.min(c10)
        }
    }
}

#[inline]
fn build_weights_i32(col: &ColSpec) -> Option<[i32; 32]> {
    if (col.total_ref as u64) + (col.total_alt as u64) >= (i32::MAX / 2) as u64 {
        return None;
    }
    let mut w = [0i32; 32];
    for r in 0..col.n_col() {
        w[r] = match col.kinds[r] {
            1 => -(col.phreds[r] as i32),
            2 => col.phreds[r] as i32,
            _ => 0,
        };
    }
    Some(w)
}

/// Exact Gray-code traversal for a single column (used for segment-final column,
/// overflow-guard fallback, and `n_end > 8`).
fn compute_column_gray_exact(
    col: &ColSpec,
    prev_proj: Option<&[u32]>,
    cur_proj: &mut Vec<u32>,
) -> (Option<BacktraceCol>, u32, u32) {
    let n_col = col.n_col();
    let n_surv = col.n_surv();
    let total_states = 1usize << n_col;
    let bwd_mask: u32 = if col.bwd_width >= 32 {
        u32::MAX
    } else {
        (1u32 << col.bwd_width) - 1
    };

    let mut c0_ref = col.total_ref;
    let mut c0_alt = col.total_alt;
    let mut fwd_idx = 0u32;
    let mut gray_idx = 0u32;

    if n_surv == 0 {
        let mut best_val = u32::MAX;
        let mut best_idx = 0u32;
        for t in 0..total_states {
            if t > 0 {
                let bit = t.trailing_zeros() as usize;
                gray_idx ^= 1u32 << bit;
                let now_in_p0 = ((gray_idx >> bit) & 1) == 0;
                let phred = col.phreds[bit];
                match col.kinds[bit] {
                    1 => {
                        c0_ref = if now_in_p0 {
                            c0_ref + phred
                        } else {
                            c0_ref - phred
                        };
                    }
                    2 => {
                        c0_alt = if now_in_p0 {
                            c0_alt + phred
                        } else {
                            c0_alt - phred
                        };
                    }
                    _ => {}
                }
            }
            let c1_ref = col.total_ref - c0_ref;
            let c1_alt = col.total_alt - c0_alt;
            let best_cost = match col.genotype {
                0 => col.total_alt,
                2 => col.total_ref,
                _ => (c0_ref + c1_alt).min(c0_alt + c1_ref),
            };
            let val = match prev_proj {
                Some(prev) => prev[(gray_idx & bwd_mask) as usize].saturating_add(best_cost),
                None => best_cost,
            };
            if val < best_val {
                best_val = val;
                best_idx = gray_idx;
            }
        }
        cur_proj.clear();
        return (None, best_val, best_idx);
    }

    let n_fwd = 1usize << n_surv;
    cur_proj.clear();
    cur_proj.resize(n_fwd, u32::MAX);
    let mut full_bt = vec![0u32; n_fwd];

    for t in 0..total_states {
        if t > 0 {
            let bit = t.trailing_zeros() as usize;
            gray_idx ^= 1u32 << bit;
            let now_in_p0 = ((gray_idx >> bit) & 1) == 0;
            let phred = col.phreds[bit];
            match col.kinds[bit] {
                1 => {
                    c0_ref = if now_in_p0 {
                        c0_ref + phred
                    } else {
                        c0_ref - phred
                    };
                }
                2 => {
                    c0_alt = if now_in_p0 {
                        c0_alt + phred
                    } else {
                        c0_alt - phred
                    };
                }
                _ => {}
            }
            let fb = col.fwd_bit[bit];
            if fb >= 0 {
                fwd_idx ^= 1u32 << (fb as u32);
            }
        }
        let c1_ref = col.total_ref - c0_ref;
        let c1_alt = col.total_alt - c0_alt;
        let best_cost = match col.genotype {
            0 => col.total_alt,
            2 => col.total_ref,
            _ => (c0_ref + c1_alt).min(c0_alt + c1_ref),
        };
        let val = match prev_proj {
            Some(prev) => prev[(gray_idx & bwd_mask) as usize].saturating_add(best_cost),
            None => best_cost,
        };
        let fi = fwd_idx as usize;
        if val < cur_proj[fi] {
            cur_proj[fi] = val;
            full_bt[fi] = gray_idx;
        }
    }

    (Some(BacktraceCol::FullU32(full_bt)), 0, 0)
}

/// Fast path 1: `n_end == 0` (`fwd_idx == gray_idx`, zero ties, zero backtrace bytes).
fn compute_column_n_end_0(
    col: &ColSpec,
    w: &[i32; 32],
    prev_proj: Option<&[u32]>,
    cur_proj: &mut Vec<u32>,
) {
    let n_col = col.n_col();
    let n_states = 1usize << n_col;
    cur_proj.resize(n_states, 0);

    let bwd_mask = if col.bwd_width >= 32 {
        usize::MAX
    } else {
        (1usize << col.bwd_width) - 1
    };
    let diff_0 = (col.total_ref as i32) - (col.total_alt as i32);
    let gt = col.genotype;
    let total_ref = col.total_ref;
    let total_alt = col.total_alt;

    let lo_bits = n_col.min(8);
    let lo_len = 1usize << lo_bits;
    let mut diff_lo = [0i32; 256];
    for b in 0..lo_bits {
        let step = 1usize << b;
        let wb = w[b];
        for i in 0..step {
            diff_lo[i + step] = diff_lo[i] + wb;
        }
    }

    let hi_bits = n_col - lo_bits;
    let hi_len = 1usize << hi_bits;

    for hi in 0..hi_len {
        let mut base_diff = diff_0;
        let mut rem = hi;
        let mut bit = lo_bits;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            bit += tz;
            base_diff += w[bit];
            rem >>= tz + 1;
            bit += 1;
        }

        let base_g = hi << lo_bits;
        let out_slice = &mut cur_proj[base_g..base_g + lo_len];

        #[cfg(all(target_arch = "aarch64", not(feature = "disable-neon")))]
        {
            if gt == 1 && lo_len >= 4 {
                unsafe {
                    let v_base = vdupq_n_s32(base_diff);
                    let v_tref = vdupq_n_s32(total_ref as i32);
                    let v_talt = vdupq_n_s32(total_alt as i32);
                    let dptr = diff_lo.as_ptr();
                    let optr = out_slice.as_mut_ptr();

                    match prev_proj {
                        None => {
                            let mut lo = 0usize;
                            while lo < lo_len {
                                let vd = vaddq_s32(v_base, vld1q_s32(dptr.add(lo)));
                                let vc01 = vsubq_s32(v_tref, vd);
                                let vc10 = vaddq_s32(v_talt, vd);
                                let vbest = vreinterpretq_u32_s32(vminq_s32(vc01, vc10));
                                vst1q_u32(optr.add(lo), vbest);
                                lo += 4;
                            }
                        }
                        Some(prev) if col.bwd_width >= 2 => {
                            let pptr = prev.as_ptr();
                            let mut lo = 0usize;
                            while lo < lo_len {
                                let vd = vaddq_s32(v_base, vld1q_s32(dptr.add(lo)));
                                let vc01 = vsubq_s32(v_tref, vd);
                                let vc10 = vaddq_s32(v_talt, vd);
                                let vbest = vreinterpretq_u32_s32(vminq_s32(vc01, vc10));
                                let p_idx = (base_g + lo) & bwd_mask;
                                let vprev = vld1q_u32(pptr.add(p_idx));
                                vst1q_u32(optr.add(lo), vqaddq_u32(vbest, vprev));
                                lo += 4;
                            }
                        }
                        Some(prev) if col.bwd_width == 1 => {
                            let p_arr = [prev[0], prev[1], prev[0], prev[1]];
                            let vprev = vld1q_u32(p_arr.as_ptr());
                            let mut lo = 0usize;
                            while lo < lo_len {
                                let vd = vaddq_s32(v_base, vld1q_s32(dptr.add(lo)));
                                let vc01 = vsubq_s32(v_tref, vd);
                                let vc10 = vaddq_s32(v_talt, vd);
                                let vbest = vreinterpretq_u32_s32(vminq_s32(vc01, vc10));
                                vst1q_u32(optr.add(lo), vqaddq_u32(vbest, vprev));
                                lo += 4;
                            }
                        }
                        Some(prev) => {
                            let vprev = vdupq_n_u32(prev[0]);
                            let mut lo = 0usize;
                            while lo < lo_len {
                                let vd = vaddq_s32(v_base, vld1q_s32(dptr.add(lo)));
                                let vc01 = vsubq_s32(v_tref, vd);
                                let vc10 = vaddq_s32(v_talt, vd);
                                let vbest = vreinterpretq_u32_s32(vminq_s32(vc01, vc10));
                                vst1q_u32(optr.add(lo), vqaddq_u32(vbest, vprev));
                                lo += 4;
                            }
                        }
                    }
                }
                continue;
            }
        }

        // Portable scalar loop (exact same arithmetic)
        match prev_proj {
            None => {
                for lo in 0..lo_len {
                    out_slice[lo] =
                        col_cost_from_diff(gt, total_ref, total_alt, base_diff + diff_lo[lo]);
                }
            }
            Some(prev) => {
                for lo in 0..lo_len {
                    let best =
                        col_cost_from_diff(gt, total_ref, total_alt, base_diff + diff_lo[lo]);
                    let p_idx = (base_g + lo) & bwd_mask;
                    out_slice[lo] = prev[p_idx].saturating_add(best);
                }
            }
        }
    }
}

/// Fast path 2: `n_end == 1` (1 dropped bit at `b0`, 1-bit packed backtrace, exact Gray tie-breaking).
fn compute_column_n_end_1(
    col: &ColSpec,
    w: &[i32; 32],
    prev_proj: Option<&[u32]>,
    cur_proj: &mut Vec<u32>,
) -> BacktraceCol {
    let n_surv = col.n_surv();
    let n_states = 1usize << n_surv;
    cur_proj.resize(n_states, 0);
    let mut bits1 = vec![0u8; n_states.div_ceil(8)];

    let b0 = col.drop_pos[0] as usize;
    let bwd_mask = if col.bwd_width >= 32 {
        usize::MAX
    } else {
        (1usize << col.bwd_width) - 1
    };
    let drop_bwd_bit = (1usize << b0) & bwd_mask;
    let drop_w = w[b0];
    let diff_0 = (col.total_ref as i32) - (col.total_alt as i32);
    let gt = col.genotype;
    let total_ref = col.total_ref;
    let total_alt = col.total_alt;

    let lo_bits = n_surv.min(8);
    let lo_len = 1usize << lo_bits;
    let mut diff_lo = [0i32; 256];
    let mut bwd_lo = [0usize; 256];
    let mut par_lo = [0u8; 256];
    for s in 0..lo_bits {
        let step = 1usize << s;
        let spos = col.surv_pos[s] as usize;
        let ws = w[spos];
        let bbit = (1usize << spos) & bwd_mask;
        let pflip = u8::from(s >= b0);
        for i in 0..step {
            diff_lo[i + step] = diff_lo[i] + ws;
            bwd_lo[i + step] = bwd_lo[i] | bbit;
            par_lo[i + step] = par_lo[i] ^ pflip;
        }
    }

    let hi_bits = n_surv - lo_bits;
    let hi_len = 1usize << hi_bits;

    for hi in 0..hi_len {
        let mut base_diff = diff_0;
        let mut base_bwd = 0usize;
        let mut par_hi = 0u8;
        let mut rem = hi;
        let mut s = lo_bits;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            s += tz;
            let spos = col.surv_pos[s] as usize;
            base_diff += w[spos];
            base_bwd |= (1usize << spos) & bwd_mask;
            if s >= b0 {
                par_hi ^= 1;
            }
            rem >>= tz + 1;
            s += 1;
        }

        let base_f = hi << lo_bits;
        let out_slice = &mut cur_proj[base_f..base_f + lo_len];

        #[cfg(all(target_arch = "aarch64", not(feature = "disable-neon")))]
        {
            // Fast 4-wide NEON for the two most common layouts:
            // (A) `b0 >= 2 && bwd_width >= 2` (contiguous 4-lane loads for both g0 and g1)
            // (B) `b0 == 0 && bwd_width >= 3` (`vld2q_u32` hardware de-interleave of g0/g1!)
            if gt == 1 && lo_len >= 8 {
                if let Some(prev) = prev_proj {
                    if b0 >= 2 && col.bwd_width >= 2 {
                        unsafe {
                            let v_base0 = vdupq_n_s32(base_diff);
                            let v_base1 = vdupq_n_s32(base_diff + drop_w);
                            let v_tref = vdupq_n_s32(total_ref as i32);
                            let v_talt = vdupq_n_s32(total_alt as i32);
                            let bit_weights: [u32; 4] = [1, 2, 4, 8];
                            let v_bw = vld1q_u32(bit_weights.as_ptr());
                            let dptr = diff_lo.as_ptr();
                            let optr = out_slice.as_mut_ptr();
                            let pptr = prev.as_ptr();

                            let mut lo = 0usize;
                            while lo < lo_len {
                                let mut byte_bits = 0u8;
                                for half in 0..2 {
                                    let idx = lo + half * 4;
                                    let vd_lo = vld1q_s32(dptr.add(idx));
                                    let vd0 = vaddq_s32(v_base0, vd_lo);
                                    let vd1 = vaddq_s32(v_base1, vd_lo);
                                    let vb0 = vreinterpretq_u32_s32(vminq_s32(
                                        vsubq_s32(v_tref, vd0),
                                        vaddq_s32(v_talt, vd0),
                                    ));
                                    let vb1 = vreinterpretq_u32_s32(vminq_s32(
                                        vsubq_s32(v_tref, vd1),
                                        vaddq_s32(v_talt, vd1),
                                    ));
                                    let bwd0 = base_bwd | bwd_lo[idx];
                                    let bwd1 = bwd0 | drop_bwd_bit;
                                    let v0 = vqaddq_u32(vb0, vld1q_u32(pptr.add(bwd0)));
                                    let v1 = vqaddq_u32(vb1, vld1q_u32(pptr.add(bwd1)));
                                    // Because b0 >= 2, par_lo[idx..idx+4] is constant across all 4 lanes!
                                    let par = par_hi ^ par_lo[idx];
                                    let take1 = if par == 0 {
                                        vcltq_u32(v1, v0)
                                    } else {
                                        vcleq_u32(v1, v0)
                                    };
                                    vst1q_u32(optr.add(idx), vminq_u32(v0, v1));
                                    let nib = vaddvq_u32(vandq_u32(take1, v_bw)) as u8;
                                    byte_bits |= nib << (half * 4);
                                }
                                bits1[(base_f + lo) >> 3] = byte_bits;
                                lo += 8;
                            }
                        }
                        continue;
                    } else if b0 == 0 && col.bwd_width >= 3 {
                        unsafe {
                            let v_base0 = vdupq_n_s32(base_diff);
                            let v_base1 = vdupq_n_s32(base_diff + drop_w);
                            let v_tref = vdupq_n_s32(total_ref as i32);
                            let v_talt = vdupq_n_s32(total_alt as i32);
                            let bit_weights: [u32; 4] = [1, 2, 4, 8];
                            let v_bw = vld1q_u32(bit_weights.as_ptr());
                            let par_pat_0: [u32; 4] = [0, u32::MAX, u32::MAX, 0];
                            let par_pat_1: [u32; 4] = [u32::MAX, 0, 0, u32::MAX];
                            let v_p0 = vld1q_u32(par_pat_0.as_ptr());
                            let v_p1 = vld1q_u32(par_pat_1.as_ptr());
                            let dptr = diff_lo.as_ptr();
                            let optr = out_slice.as_mut_ptr();
                            let pptr = prev.as_ptr();

                            let mut lo = 0usize;
                            while lo < lo_len {
                                let mut byte_bits = 0u8;
                                for half in 0..2 {
                                    let idx = lo + half * 4;
                                    let vd_lo = vld1q_s32(dptr.add(idx));
                                    let vd0 = vaddq_s32(v_base0, vd_lo);
                                    let vd1 = vaddq_s32(v_base1, vd_lo);
                                    let vb0 = vreinterpretq_u32_s32(vminq_s32(
                                        vsubq_s32(v_tref, vd0),
                                        vaddq_s32(v_talt, vd0),
                                    ));
                                    let vb1 = vreinterpretq_u32_s32(vminq_s32(
                                        vsubq_s32(v_tref, vd1),
                                        vaddq_s32(v_talt, vd1),
                                    ));
                                    let bwd0 = base_bwd | bwd_lo[idx];
                                    let pair = vld2q_u32(pptr.add(bwd0));
                                    let v0 = vqaddq_u32(vb0, pair.0);
                                    let v1 = vqaddq_u32(vb1, pair.1);
                                    let par_base = par_hi ^ par_lo[idx];
                                    let v_par = if par_base == 0 { v_p0 } else { v_p1 };
                                    let take1 = vorrq_u32(
                                        vcltq_u32(v1, v0),
                                        vandq_u32(vceqq_u32(v1, v0), v_par),
                                    );
                                    vst1q_u32(optr.add(idx), vminq_u32(v0, v1));
                                    let nib = vaddvq_u32(vandq_u32(take1, v_bw)) as u8;
                                    byte_bits |= nib << (half * 4);
                                }
                                bits1[(base_f + lo) >> 3] = byte_bits;
                                lo += 8;
                            }
                        }
                        continue;
                    }
                }
            }
        }

        // Exact portable scalar loop
        for lo in 0..lo_len {
            let d0 = base_diff + diff_lo[lo];
            let d1 = d0 + drop_w;
            let c0 = col_cost_from_diff(gt, total_ref, total_alt, d0);
            let c1 = col_cost_from_diff(gt, total_ref, total_alt, d1);
            let (v0, v1) = match prev_proj {
                None => (c0, c1),
                Some(prev) => {
                    let bwd0 = base_bwd | bwd_lo[lo];
                    let bwd1 = bwd0 | drop_bwd_bit;
                    (
                        prev[bwd0].saturating_add(c0),
                        prev[bwd1].saturating_add(c1),
                    )
                }
            };
            let par = par_hi ^ par_lo[lo];
            let take1 = if par == 0 { v1 < v0 } else { v1 <= v0 };
            if take1 {
                out_slice[lo] = v1;
                let idx = base_f + lo;
                bits1[idx >> 3] |= 1u8 << (idx & 7);
            } else {
                out_slice[lo] = v0;
            }
        }
    }

    BacktraceCol::Bits1(bits1)
}

/// Fast path 3: `2 <= n_end <= 8` using the exact subsequence Gray-order theorem:
/// for fixed `fwd_idx`, `d(r) = (r ^ (r >> 1)) ^ s_between(fwd_idx)`.
fn compute_column_n_end_small(
    col: &ColSpec,
    w: &[i32; 32],
    prev_proj: Option<&[u32]>,
    cur_proj: &mut Vec<u32>,
) -> BacktraceCol {
    let n_surv = col.n_surv();
    let n_end = col.n_end();
    let n_states = 1usize << n_surv;
    let n_drop_states = 1usize << n_end;
    cur_proj.resize(n_states, 0);
    let mut bt = vec![0u8; n_states];

    let bwd_mask = if col.bwd_width >= 32 {
        usize::MAX
    } else {
        (1usize << col.bwd_width) - 1
    };
    let diff_0 = (col.total_ref as i32) - (col.total_alt as i32);
    let gt = col.genotype;
    let total_ref = col.total_ref;
    let total_alt = col.total_alt;

    // Precompute dropped-pattern delta tables (<= 256 entries)
    let mut drop_diff = [0i32; 256];
    let mut drop_bwd = [0usize; 256];
    for k in 0..n_end {
        let step = 1usize << k;
        let dpos = col.drop_pos[k] as usize;
        let wk = w[dpos];
        let bbit = (1usize << dpos) & bwd_mask;
        for i in 0..step {
            drop_diff[i + step] = drop_diff[i] + wk;
            drop_bwd[i + step] = drop_bwd[i] | bbit;
        }
    }

    // Precompute Gray codes for 0..n_drop_states
    let mut drop_gray = [0u8; 256];
    for r in 0..n_drop_states {
        drop_gray[r] = (r ^ (r >> 1)) as u8;
    }

    // Precompute surviving bit `s` contribution to `s_between` mask (`n_end` bits)
    let mut surv_sbet = [0u8; 32];
    for s in 0..n_surv {
        let mut m = 0u8;
        for (k, &bmask) in col.between_masks.iter().enumerate() {
            if ((bmask >> s) & 1) != 0 {
                m |= 1u8 << k;
            }
        }
        surv_sbet[s] = m;
    }

    let lo_bits = n_surv.min(8);
    let lo_len = 1usize << lo_bits;
    let mut diff_lo = [0i32; 256];
    let mut bwd_lo = [0usize; 256];
    let mut sbet_lo = [0u8; 256];
    for s in 0..lo_bits {
        let step = 1usize << s;
        let spos = col.surv_pos[s] as usize;
        let ws = w[spos];
        let bbit = (1usize << spos) & bwd_mask;
        let sm = surv_sbet[s];
        for i in 0..step {
            diff_lo[i + step] = diff_lo[i] + ws;
            bwd_lo[i + step] = bwd_lo[i] | bbit;
            sbet_lo[i + step] = sbet_lo[i] ^ sm;
        }
    }

    let hi_bits = n_surv - lo_bits;
    let hi_len = 1usize << hi_bits;

    for hi in 0..hi_len {
        let mut base_diff = diff_0;
        let mut base_bwd = 0usize;
        let mut sbet_hi = 0u8;
        let mut rem = hi;
        let mut s = lo_bits;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            s += tz;
            let spos = col.surv_pos[s] as usize;
            base_diff += w[spos];
            base_bwd |= (1usize << spos) & bwd_mask;
            sbet_hi ^= surv_sbet[s];
            rem >>= tz + 1;
            s += 1;
        }

        let base_f = hi << lo_bits;
        for lo in 0..lo_len {
            let d_base = base_diff + diff_lo[lo];
            let b_base = base_bwd | bwd_lo[lo];
            let sbet = sbet_hi ^ sbet_lo[lo];

            let mut best_val = u32::MAX;
            let mut best_d = 0u8;

            match prev_proj {
                None => {
                    for &gr in &drop_gray[..n_drop_states] {
                        let d = gr ^ sbet;
                        let du = d as usize;
                        let val =
                            col_cost_from_diff(gt, total_ref, total_alt, d_base + drop_diff[du]);
                        if val < best_val {
                            best_val = val;
                            best_d = d;
                        }
                    }
                }
                Some(prev) => {
                    for &gr in &drop_gray[..n_drop_states] {
                        let d = gr ^ sbet;
                        let du = d as usize;
                        let c =
                            col_cost_from_diff(gt, total_ref, total_alt, d_base + drop_diff[du]);
                        let val = prev[b_base | drop_bwd[du]].saturating_add(c);
                        if val < best_val {
                            best_val = val;
                            best_d = d;
                        }
                    }
                }
            }

            cur_proj[base_f + lo] = best_val;
            bt[base_f + lo] = best_d;
        }
    }

    BacktraceCol::Bytes(bt)
}

/// Dispatch one column computation, writing `cur_proj` and returning optional backtrace
/// (or `(None, optimal_score, optimal_index)` when `n_surv == 0`).
fn compute_column_fast(
    col: &ColSpec,
    prev_proj: Option<&[u32]>,
    cur_proj: &mut Vec<u32>,
) -> (Option<BacktraceCol>, u32, u32) {
    if col.n_surv() == 0 {
        return compute_column_gray_exact(col, prev_proj, cur_proj);
    }
    let Some(w) = build_weights_i32(col) else {
        return compute_column_gray_exact(col, prev_proj, cur_proj);
    };
    match col.n_end() {
        0 => {
            compute_column_n_end_0(col, &w, prev_proj, cur_proj);
            (Some(BacktraceCol::Identity), 0, 0)
        }
        1 => {
            let bt = compute_column_n_end_1(col, &w, prev_proj, cur_proj);
            (Some(bt), 0, 0)
        }
        2..=8 => {
            let bt = compute_column_n_end_small(col, &w, prev_proj, cur_proj);
            (Some(bt), 0, 0)
        }
        _ => compute_column_gray_exact(col, prev_proj, cur_proj),
    }
}

/// Solve one independent connected segment `cols[0..len]` where `cols[0].bwd_width == 0`
/// and `cols[len - 1].n_surv() == 0`. Uses bounded epoch checkpointing (`budget_bytes`).
fn solve_segment(cols: &[ColSpec], budget_bytes: usize) -> (u32, Vec<u32>) {
    let seg_len = cols.len();
    debug_assert!(seg_len > 0);
    debug_assert_eq!(cols[0].bwd_width, 0);
    debug_assert_eq!(cols[seg_len - 1].n_surv(), 0);

    let mut prev_proj: Vec<u32> = Vec::new();
    let mut cur_proj: Vec<u32> = Vec::new();

    // Checkpoints: `(col_idx, prev_proj_entering_col_idx)`.
    // Epoch `0` starts at col 0 with empty `prev_proj`.
    let mut checkpoints: Vec<(usize, Vec<u32>)> = vec![(0, Vec::new())];
    let mut epoch_bts: Vec<BacktraceCol> = Vec::new();
    let mut epoch_start = 0usize;
    let mut epoch_bytes = 0usize;

    let mut seg_opt_score = 0u32;
    let mut seg_opt_index = 0u32;

    for c in 0..seg_len {
        let prev_ref = if c == 0 {
            None
        } else {
            Some(prev_proj.as_slice())
        };
        let (bt_opt, opt_score, opt_idx) = compute_column_fast(&cols[c], prev_ref, &mut cur_proj);

        if c + 1 == seg_len {
            seg_opt_score = opt_score;
            seg_opt_index = opt_idx;
        } else {
            let bt = bt_opt.expect("non-final column must produce backtrace");
            let bsz = bt.byte_len();
            if c > epoch_start && epoch_bytes.saturating_add(bsz) > budget_bytes {
                // Start a new epoch at `c`, discarding earlier backtraces to stay within memory cap
                checkpoints.push((c, prev_proj.clone()));
                epoch_bts.clear();
                epoch_start = c;
                epoch_bytes = 0;
            }
            epoch_bytes += bsz;
            epoch_bts.push(bt);
            std::mem::swap(&mut prev_proj, &mut cur_proj);
        }
    }

    // Backtrace through epochs from last to first
    let mut index_path = vec![0u32; seg_len];
    index_path[seg_len - 1] = seg_opt_index;

    let mut cur_idx = seg_opt_index;
    let mut cur_epoch_start = epoch_start;
    let mut cur_bts = epoch_bts;
    let mut ckpt_cursor = checkpoints.len() - 1;

    for i in (1..seg_len).rev() {
        let prev_col = i - 1;
        if prev_col < cur_epoch_start {
            // Recompute the preceding epoch `[new_start .. cur_epoch_start)` once
            ckpt_cursor -= 1;
            let (new_start, init_prev) = checkpoints[ckpt_cursor].clone();
            let mut rp_prev = init_prev;
            let mut rp_cur = Vec::new();
            cur_bts.clear();
            for c in new_start..cur_epoch_start {
                let pr = if c == 0 {
                    None
                } else {
                    Some(rp_prev.as_slice())
                };
                let (bt_opt, _, _) = compute_column_fast(&cols[c], pr, &mut rp_cur);
                cur_bts.push(bt_opt.expect("recomputed column must produce backtrace"));
                std::mem::swap(&mut rp_prev, &mut rp_cur);
            }
            cur_epoch_start = new_start;
        }

        let bwd_mask = if cols[i].bwd_width >= 32 {
            u32::MAX
        } else {
            (1u32 << cols[i].bwd_width) - 1
        };
        let bwd_idx = cur_idx & bwd_mask;
        cur_idx = cur_bts[prev_col - cur_epoch_start].decode_gray_idx(&cols[prev_col], bwd_idx);
        index_path[prev_col] = cur_idx;
    }

    (seg_opt_score, index_path)
}

/// Reconstruct `(hap0_allele, hap1_allele, quality)` at column `col` for `gray_idx`,
/// matching `src/pedigreecolumncostcomputer.cpp:get_alleles()` bit-for-bit.
#[inline]
fn decode_column_alleles(col: &ColSpec, gray_idx: u32) -> (u8, u8, u32) {
    let mut cost_p0 = [0u32; 2]; // [cost_if_p0_is_0, cost_if_p0_is_1]
    let mut cost_p1 = [0u32; 2]; // [cost_if_p1_is_0, cost_if_p1_is_1]
    for r in 0..col.n_col() {
        let in_p0 = ((gray_idx >> r) & 1) == 0;
        let phred = col.phreds[r];
        match col.kinds[r] {
            1 => {
                // REF_ALLELE: penalizes assigning allele 1 to this partition
                if in_p0 {
                    cost_p0[1] += phred;
                } else {
                    cost_p1[1] += phred;
                }
            }
            2 => {
                // ALT_ALLELE: penalizes assigning allele 0 to this partition
                if in_p0 {
                    cost_p0[0] += phred;
                } else {
                    cost_p1[0] += phred;
                }
            }
            _ => {}
        }
    }

    // Compatible `(a0, a1)` assignments in exact C++ `a_idx = 0..4` order (`p0=0, p1=1`)
    let mut best_cost = u32::MAX;
    let mut hap0 = ENTRY_REF;
    let mut hap1 = ENTRY_REF;
    let mut best_for_allele = [[u32::MAX; 2]; 2];

    for a_idx in 0u8..4 {
        let a0 = (a_idx & 1) as usize;
        let a1 = ((a_idx >> 1) & 1) as usize;
        let compatible = match col.genotype {
            0 => a0 == 0 && a1 == 0,
            1 => a0 != a1,
            2 => a0 == 1 && a1 == 1,
            _ => false,
        };
        if !compatible {
            continue;
        }
        let cost = cost_p0[a0] + cost_p1[a1];
        if cost <= best_cost {
            best_cost = cost;
            hap0 = if a0 == 0 { ENTRY_REF } else { ENTRY_ALT };
            hap1 = if a1 == 0 { ENTRY_REF } else { ENTRY_ALT };
        }
        if cost < best_for_allele[0][a0] {
            best_for_allele[0][a0] = cost;
        }
        if cost < best_for_allele[1][a1] {
            best_for_allele[1][a1] = cost;
        }
    }

    // Exact C++ `pedigreecolumncostcomputer.cpp` lines 161-171:
    // quality = abs((int)best[h][0] - (int)best[h][1]), overwritten by h=1
    let mut final_quality = 0u32;
    for h in 0..2 {
        let b0 = best_for_allele[h][0] as i32;
        let b1 = best_for_allele[h][1] as i32;
        let q = b0.wrapping_sub(b1).unsigned_abs();
        final_quality = q;
        if q == 0 {
            if h == 0 {
                hap0 = ENTRY_EQUAL_SCORES;
            } else {
                hap1 = ENTRY_EQUAL_SCORES;
            }
        }
    }

    (hap0, hap1, final_quality)
}

fn solve_single_diploid_dp_with_budget(
    positions: &[u32],
    genotypes: &[u8],
    recombination_costs: &[u32],
    read_offsets: &[u32],
    read_var_indices: &[u32],
    read_alleles: &[u8],
    read_qualities: &[u32],
    threads: usize,
    budget_bytes: usize,
) -> Result<SingleDiploidDpResult, String> {
    let n_cols = positions.len();
    if genotypes.len() != n_cols {
        return Err(format!(
            "genotypes length ({}) != positions length ({n_cols})",
            genotypes.len()
        ));
    }
    if !recombination_costs.is_empty() && recombination_costs.len() != n_cols {
        return Err(format!(
            "recombination_costs length ({}) != positions length ({n_cols})",
            recombination_costs.len()
        ));
    }
    if read_offsets.is_empty() {
        return Err("read_offsets must have length n_reads + 1".to_string());
    }
    if read_var_indices.len() != read_alleles.len()
        || read_var_indices.len() != read_qualities.len()
    {
        return Err(
            "read_var_indices, read_alleles, and read_qualities must have equal length".to_string(),
        );
    }

    let n_reads = read_offsets.len() - 1;
    if n_cols == 0 {
        return Ok(SingleDiploidDpResult {
            hap0_alleles: Vec::new(),
            hap1_alleles: Vec::new(),
            qualities: Vec::new(),
            optimal_cost: 0,
            optimal_partitioning: vec![1u8; n_reads],
        });
    }

    let cols = build_columns(
        n_cols,
        genotypes,
        read_offsets,
        read_var_indices,
        read_alleles,
        read_qualities,
    )?;

    // Split into independent connected segments whenever `bwd_width == 0`
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut seg_start = 0usize;
    for c in 1..n_cols {
        if cols[c].bwd_width == 0 {
            segments.push((seg_start, c));
            seg_start = c;
        }
    }
    segments.push((seg_start, n_cols));

    let seg_results: Vec<(u32, Vec<u32>)> = if segments.len() > 1 {
        let pool = build_rayon_pool(threads).map_err(|e| e.to_string())?;
        if let Some(p) = pool {
            p.install(|| {
                segments
                    .par_iter()
                    .map(|&(s, e)| solve_segment(&cols[s..e], budget_bytes))
                    .collect()
            })
        } else {
            segments
                .iter()
                .map(|&(s, e)| solve_segment(&cols[s..e], budget_bytes))
                .collect()
        }
    } else {
        let (s, e) = segments[0];
        vec![solve_segment(&cols[s..e], budget_bytes)]
    };

    let mut optimal_cost = 0u64;
    let mut hap0_alleles = Vec::with_capacity(n_cols);
    let mut hap1_alleles = Vec::with_capacity(n_cols);
    let mut qualities = Vec::with_capacity(n_cols);
    // Match `core.pyx` line 414: `[0 if x else 1 for x in p[0]]`, where C++ starts `false` (-> 1)
    // and sets `true` (-> 0) if read is in partition 0 (`bit == 0`).
    let mut optimal_partitioning = vec![1u8; n_reads];

    for ((s, e), (seg_score, seg_path)) in segments.into_iter().zip(seg_results) {
        optimal_cost += seg_score as u64;
        for (local_i, &gray_idx) in seg_path.iter().enumerate() {
            let col = &cols[s + local_i];
            let (h0, h1, q) = decode_column_alleles(col, gray_idx);
            hap0_alleles.push(h0);
            hap1_alleles.push(h1);
            qualities.push(q);
            for (slot, &rid) in col.read_ids.iter().enumerate() {
                if ((gray_idx >> slot) & 1) == 0 {
                    optimal_partitioning[rid as usize] = 0;
                }
            }
        }
        debug_assert_eq!(s + seg_path.len(), e);
    }

    Ok(SingleDiploidDpResult {
        hap0_alleles,
        hap1_alleles,
        qualities,
        optimal_cost,
        optimal_partitioning,
    })
}

/// Public entry point called by `crates/shibahap-core/src/lib.rs`.
#[allow(clippy::too_many_arguments)]
pub fn solve_single_diploid_dp(
    positions: &[u32],
    genotypes: &[u8],
    recombination_costs: &[u32],
    read_offsets: &[u32],
    read_var_indices: &[u32],
    read_alleles: &[u8],
    read_qualities: &[u32],
    threads: usize,
) -> Result<SingleDiploidDpResult, String> {
    solve_single_diploid_dp_with_budget(
        positions,
        genotypes,
        recombination_costs,
        read_offsets,
        read_var_indices,
        read_alleles,
        read_qualities,
        threads,
        DEFAULT_EPOCH_BUDGET_BYTES,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verbatim reference implementation mirroring `src/graycodes.cpp` + `src/pedigreedptable.cpp`
    /// single-diploid loop line-for-line for exhaustive differential verification.
    fn solve_reference_cpp_verbatim(
        positions: &[u32],
        genotypes: &[u8],
        read_offsets: &[u32],
        read_var_indices: &[u32],
        read_alleles: &[u8],
        read_qualities: &[u32],
    ) -> SingleDiploidDpResult {
        let n_cols = positions.len();
        let n_reads = read_offsets.len() - 1;
        if n_cols == 0 {
            return SingleDiploidDpResult {
                hap0_alleles: Vec::new(),
                hap1_alleles: Vec::new(),
                qualities: Vec::new(),
                optimal_cost: 0,
                optimal_partitioning: vec![1u8; n_reads],
            };
        }
        let cols = build_columns(
            n_cols,
            genotypes,
            read_offsets,
            read_var_indices,
            read_alleles,
            read_qualities,
        )
        .unwrap();

        let mut proj_tables: Vec<Option<Vec<u32>>> = vec![None; n_cols];
        let mut idx_bt_tables: Vec<Option<Vec<u32>>> = vec![None; n_cols];
        let mut opt_score = u32::MAX;
        let mut opt_idx = 0u32;

        for c in 0..n_cols {
            let col = &cols[c];
            let n_col = col.n_col();
            let bwd_mask = if col.bwd_width >= 32 {
                u32::MAX
            } else {
                (1u32 << col.bwd_width) - 1
            };

            let mut cur_proj = if c + 1 < n_cols {
                Some(vec![u32::MAX; 1usize << n_col])
            } else {
                None
            };
            let mut idx_bt = if c + 1 < n_cols {
                Some(vec![u32::MAX; 1usize << n_col])
            } else {
                None
            };

            // Verbatim GrayCodes(n_col) state machine from `src/graycodes.cpp`
            let mut gc_s: u32 = !0u32;
            let mut gc_c: u32 = 0;
            let mut gc_i: i32 = -1;
            let mut gc_changed: i32 = -1;

            let mut c0_ref = col.total_ref;
            let mut c0_alt = col.total_alt;
            let mut fwd_idx = 0u32;

            while gc_i < (n_col as i32) {
                let gray_idx = gc_c;
                let bit_changed = gc_changed;
                gc_i = 0;
                while gc_i < (n_col as i32) {
                    let mask = 1u32 << (gc_i as u32);
                    if ((gc_c & mask) ^ (gc_s & mask)) != 0 {
                        gc_c ^= mask;
                        gc_changed = gc_i;
                        break;
                    }
                    gc_s ^= mask;
                    gc_i += 1;
                }

                if bit_changed >= 0 {
                    let b = bit_changed as usize;
                    let now_in_p0 = ((gray_idx >> b) & 1) == 0;
                    let phred = col.phreds[b];
                    if col.kinds[b] == 1 {
                        c0_ref = if now_in_p0 {
                            c0_ref + phred
                        } else {
                            c0_ref - phred
                        };
                    } else if col.kinds[b] == 2 {
                        c0_alt = if now_in_p0 {
                            c0_alt + phred
                        } else {
                            c0_alt - phred
                        };
                    }
                    if col.fwd_bit[b] >= 0 {
                        fwd_idx ^= 1u32 << (col.fwd_bit[b] as u32);
                    }
                }

                let c1_ref = col.total_ref - c0_ref;
                let c1_alt = col.total_alt - c0_alt;
                let best_cost = match col.genotype {
                    0 => col.total_alt,
                    2 => col.total_ref,
                    _ => (c0_ref + c1_alt).min(c0_alt + c1_ref),
                };
                let val = if c > 0 {
                    let prev_c = proj_tables[c - 1].as_ref().unwrap()[(gray_idx & bwd_mask) as usize];
                    if prev_c < u32::MAX {
                        best_cost + prev_c
                    } else {
                        u32::MAX
                    }
                } else {
                    best_cost
                };

                if c + 1 == n_cols {
                    if val < opt_score {
                        opt_score = val;
                        opt_idx = gray_idx;
                    }
                } else {
                    let cp = cur_proj.as_mut().unwrap();
                    let bt = idx_bt.as_mut().unwrap();
                    let fi = fwd_idx as usize;
                    if val < cp[fi] {
                        cp[fi] = val;
                        bt[fi] = gray_idx;
                    }
                }
            }

            proj_tables[c] = cur_proj;
            idx_bt_tables[c] = idx_bt;
        }

        let mut index_path = vec![0u32; n_cols];
        index_path[n_cols - 1] = opt_idx;
        let mut cur = opt_idx;
        for i in (1..n_cols).rev() {
            let bwd_mask = if cols[i].bwd_width >= 32 {
                u32::MAX
            } else {
                (1u32 << cols[i].bwd_width) - 1
            };
            cur = idx_bt_tables[i - 1].as_ref().unwrap()[(cur & bwd_mask) as usize];
            index_path[i - 1] = cur;
        }

        let mut hap0_alleles = Vec::with_capacity(n_cols);
        let mut hap1_alleles = Vec::with_capacity(n_cols);
        let mut qualities = Vec::with_capacity(n_cols);
        let mut partitioning = vec![1u8; n_reads];
        for (c, &g) in index_path.iter().enumerate() {
            let (h0, h1, q) = decode_column_alleles(&cols[c], g);
            hap0_alleles.push(h0);
            hap1_alleles.push(h1);
            qualities.push(q);
            for (slot, &rid) in cols[c].read_ids.iter().enumerate() {
                if ((g >> slot) & 1) == 0 {
                    partitioning[rid as usize] = 0;
                }
            }
        }

        SingleDiploidDpResult {
            hap0_alleles,
            hap1_alleles,
            qualities,
            optimal_cost: opt_score as u64,
            optimal_partitioning: partitioning,
        }
    }

    #[test]
    fn test_gray_subsequence_theorem_exhaustive() {
        for n_col in 1..=8usize {
            // Build exact Gray rank table for 0..(1 << n_col)
            let mut rank = vec![0usize; 1 << n_col];
            for t in 0..(1usize << n_col) {
                rank[t ^ (t >> 1)] = t;
            }
            for drop_mask in 1u32..(1u32 << n_col) {
                let mut surv_pos = Vec::new();
                let mut drop_pos = Vec::new();
                for b in 0..n_col {
                    if ((drop_mask >> b) & 1) != 0 {
                        drop_pos.push(b as u8);
                    } else {
                        surv_pos.push(b as u8);
                    }
                }
                let n_surv = surv_pos.len();
                let n_end = drop_pos.len();
                let mut between_masks = vec![0u32; n_end];
                for k in 0..n_end {
                    let lo_pos = drop_pos[k];
                    let hi_pos = if k + 1 < n_end {
                        drop_pos[k + 1]
                    } else {
                        n_col as u8
                    };
                    for (s, &spos) in surv_pos.iter().enumerate() {
                        if spos > lo_pos && spos < hi_pos {
                            between_masks[k] |= 1u32 << s;
                        }
                    }
                }

                for fwd_idx in 0u32..(1u32 << n_surv) {
                    let mut sbet = 0u32;
                    for (k, &bm) in between_masks.iter().enumerate() {
                        if (fwd_idx & bm).count_ones() & 1 != 0 {
                            sbet |= 1u32 << k;
                        }
                    }
                    let mut prev_rank: Option<usize> = None;
                    for r in 0u32..(1u32 << n_end) {
                        let d = (r ^ (r >> 1)) ^ sbet;
                        let mut g = 0usize;
                        for (s, &p) in surv_pos.iter().enumerate() {
                            if ((fwd_idx >> s) & 1) != 0 {
                                g |= 1usize << p;
                            }
                        }
                        for (k, &p) in drop_pos.iter().enumerate() {
                            if ((d >> k) & 1) != 0 {
                                g |= 1usize << p;
                            }
                        }
                        let rk = rank[g];
                        if let Some(pr) = prev_rank {
                            assert!(
                                rk > pr,
                                "Gray order violated for n_col={n_col} drop_mask={drop_mask:#b} fwd_idx={fwd_idx:#b}"
                            );
                        }
                        prev_rank = Some(rk);
                    }
                }
            }
        }
    }

    #[test]
    fn test_dp_bit_exact_vs_cpp_reference_including_ties_and_epochs() {
        let mut seed = 0xfeed_face_cafe_babeu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 120 randomized instances covering:
        // - heavy tie-breaking (uniform qual = 1 or 30)
        // - variable qualities
        // - BLANK gaps inside reads
        // - homozygous (0, 2) + heterozygous (1) genotypes
        // - n_end = 0, 1 (b0=0, b0=1, b0>=2), 2..=8, and >8
        // - disconnected components (bwd_width == 0)
        // - forced multi-epoch checkpoint recomputation (tiny budget = 64 bytes)
        for trial in 0..120usize {
            let n_cols = 4 + (next_u64() % 28) as usize;
            let positions: Vec<u32> = (0..n_cols).map(|i| (i as u32) * 100 + 10).collect();
            let genotypes: Vec<u8> = (0..n_cols)
                .map(|_| {
                    if trial % 4 == 0 {
                        (next_u64() % 3) as u8
                    } else {
                        1u8
                    }
                })
                .collect();
            let recomb = vec![1u32; n_cols];

            // Generate reads with bounded per-column coverage <= 11 for fast verbatim reference
            let mut cov = vec![0usize; n_cols];
            let mut raw_reads: Vec<(usize, Vec<(u32, u8, u32)>)> = Vec::new();
            let n_attempts = 15 + (next_u64() % 30) as usize;
            let break_col = if trial % 3 == 0 {
                Some(n_cols / 2)
            } else {
                None
            };

            for _ in 0..n_attempts {
                let start = (next_u64() as usize) % n_cols;
                let max_span = (n_cols - start).min(9);
                let mut end = start + (next_u64() as usize) % max_span;
                if let Some(bc) = break_col {
                    if start < bc && end >= bc {
                        end = bc - 1;
                    }
                }
                if cov[start..=end].iter().any(|&c| c >= 10) {
                    continue;
                }
                let mut vars = Vec::new();
                for c in start..=end {
                    // Always include start and end; sometimes skip middle (BLANK)
                    if c == start || c == end || (next_u64() % 4) != 0 {
                        let allele = (next_u64() & 1) as u8;
                        let qual = if trial % 2 == 0 {
                            30u32
                        } else {
                            1 + (next_u64() % 40) as u32
                        };
                        vars.push((c as u32, allele, qual));
                    }
                }
                if !vars.is_empty() {
                    for x in &mut cov[start..=end] {
                        *x += 1;
                    }
                    raw_reads.push((start, vars));
                }
            }
            raw_reads.sort_by_key(|(s, _)| *s);

            let mut read_offsets = vec![0u32];
            let mut read_var_indices = Vec::new();
            let mut read_alleles = Vec::new();
            let mut read_qualities = Vec::new();
            for (_, vars) in raw_reads {
                for (vi, a, q) in vars {
                    read_var_indices.push(vi);
                    read_alleles.push(a);
                    read_qualities.push(q);
                }
                read_offsets.push(read_var_indices.len() as u32);
            }

            let expected = solve_reference_cpp_verbatim(
                &positions,
                &genotypes,
                &read_offsets,
                &read_var_indices,
                &read_alleles,
                &read_qualities,
            );
            let got_full = solve_single_diploid_dp(
                &positions,
                &genotypes,
                &recomb,
                &read_offsets,
                &read_var_indices,
                &read_alleles,
                &read_qualities,
                2,
            )
            .unwrap();
            assert_eq!(got_full, expected, "DP mismatch on trial {trial}");

            // Also verify multi-epoch checkpointing produces bit-identical results
            let got_tiny_budget = solve_single_diploid_dp_with_budget(
                &positions,
                &genotypes,
                &recomb,
                &read_offsets,
                &read_var_indices,
                &read_alleles,
                &read_qualities,
                1,
                64,
            )
            .unwrap();
            assert_eq!(
                got_tiny_budget, expected,
                "Epoch-checkpoint DP mismatch on trial {trial}"
            );
        }
    }

    #[test]
    fn test_dp_empty_and_single_column() {
        let res = solve_single_diploid_dp(&[], &[], &[], &[0, 0], &[], &[], &[], 1).unwrap();
        assert_eq!(res.optimal_cost, 0);
        assert!(res.hap0_alleles.is_empty());
        assert_eq!(res.optimal_partitioning, vec![1]);

        // Classic `test_phase_trivial`: read 0 = "11", read 1 = "_01" (3 cols)
        let positions = [10u32, 20, 30];
        let genotypes = [1u8, 1, 1];
        let recomb = [1u32, 1, 1];
        let offsets = [0u32, 2, 4];
        let v_idx = [0u32, 1, 1, 2];
        let alleles = [1u8, 1, 0, 1];
        let quals = [1u32, 1, 1, 1];
        let expected =
            solve_reference_cpp_verbatim(&positions, &genotypes, &offsets, &v_idx, &alleles, &quals);
        let got = solve_single_diploid_dp(
            &positions, &genotypes, &recomb, &offsets, &v_idx, &alleles, &quals, 1,
        )
        .unwrap();
        assert_eq!(got, expected);
        assert_eq!(got.optimal_cost, 0);
    }

    #[test]
    fn test_dp_neon_high_coverage_b0_cases() {
        // Specifically exercises NEON paths with `n_surv >= 8` (lo_len >= 8) and
        // `n_end == 0`, `n_end == 1 (b0 == 0)`, `n_end == 1 (b0 == 1)`, `n_end == 1 (b0 >= 2)`.
        let n_cols = 6usize;
        let positions: Vec<u32> = (0..n_cols).map(|i| (i as u32) * 50).collect();
        let genotypes = vec![1u8; n_cols];
        let recomb = vec![1u32; n_cols];

        let mut offsets = vec![0u32];
        let mut v_idx = Vec::new();
        let mut alleles = Vec::new();
        let mut quals = Vec::new();

        // 10 reads starting at col 0 with staggered ends:
        // read 0 ends at col 1 -> at col 1, b0 = 0, n_surv = 9 (>= 8!)
        // read 1 ends at col 3 -> at col 3, b0 = 0
        // read 5 ends at col 2 -> at col 2, b0 = 4 (>= 2!), n_surv = 8 (>= 8!)
        // others run to col 5 (so col 0 has n_end == 0, n_col == 10!)
        let ends = [1usize, 3, 5, 5, 5, 2, 5, 5, 5, 5];
        for (r, &e) in ends.iter().enumerate() {
            for c in 0..=e {
                v_idx.push(c as u32);
                alleles.push(((r + c) & 1) as u8);
                quals.push(30);
            }
            offsets.push(v_idx.len() as u32);
        }

        let expected =
            solve_reference_cpp_verbatim(&positions, &genotypes, &offsets, &v_idx, &alleles, &quals);
        let got = solve_single_diploid_dp(
            &positions, &genotypes, &recomb, &offsets, &v_idx, &alleles, &quals, 1,
        )
        .unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn test_dp_planted_5000_cols_15x() {
        let n_cols = 5000usize;
        let positions: Vec<u32> = (0..n_cols).map(|i| (i as u32) * 1000).collect();
        let genotypes = vec![1u8; n_cols];
        let recomb = vec![1u32; n_cols];
        let mut seed = 0x2026_1129_dead_beefu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let truth_h0: Vec<u8> = (0..n_cols).map(|_| (next_u64() & 1) as u8).collect();

        // Construct reads covering 15 consecutive variants each, exactly 15x coverage everywhere
        let mut offsets = vec![0u32];
        let mut v_idx = Vec::new();
        let mut alleles = Vec::new();
        let mut quals = Vec::new();
        for start in 0..n_cols {
            let end = (start + 14).min(n_cols - 1);
            if end <= start {
                break;
            }
            let hap = (start & 1) as u8;
            for c in start..=end {
                let mut a = truth_h0[c] ^ hap;
                if (next_u64() % 100) == 0 {
                    a ^= 1; // 1% sequencing error
                }
                v_idx.push(c as u32);
                alleles.push(a);
                quals.push(30);
            }
            offsets.push(v_idx.len() as u32);
        }

        let t0 = std::time::Instant::now();
        let res = solve_single_diploid_dp(
            &positions, &genotypes, &recomb, &offsets, &v_idx, &alleles, &quals, 1,
        )
        .unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "DP 5000-col 15x single-component: {:.2} ms, optimal_cost={}",
            elapsed_ms, res.optimal_cost
        );
        // Must recover exact truth (up to global hap0/hap1 flip)
        let match_same = (0..n_cols).all(|i| res.hap0_alleles[i] == truth_h0[i]);
        let match_flip = (0..n_cols).all(|i| res.hap0_alleles[i] == (truth_h0[i] ^ 1));
        assert!(match_same || match_flip, "Failed to recover planted haplotypes");
    }
}
