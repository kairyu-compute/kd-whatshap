//! Pure-Rust WhatsHap/ShibaHap ReadSetReader allele detection and windowed FASTA `.fai`/`.gzi` reader.
//!
//! Produces bit-identical per-read variant alleles and base qualities to `shibahap/variants.py`
//! and `shibahap/_variants.pyx`, including exact left/right overhang padding, read-end boundary
//! truncation, biallelic and multiallelic tie-breaking, and Myers 64-bit Levenshtein distance.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::bam_io::{
    build_rayon_pool, load_bam_index, parse_ps_i32, read_bam_header, BamIoError, BamRecordView,
    BgzfStream, RawRecordBatch, BAM_READER_BUF_BYTES,
};

#[derive(Debug, Clone)]
pub enum RealignError {
    Io(String),
    Value(String),
}

impl fmt::Display for RealignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RealignError::Io(s) => write!(f, "{s}"),
            RealignError::Value(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for RealignError {}

impl From<BamIoError> for RealignError {
    fn from(err: BamIoError) -> Self {
        match err {
            BamIoError::Io(s) => RealignError::Io(s),
            BamIoError::Format(s) | BamIoError::NotIndexed(s) | BamIoError::ContigNotFound(s) => {
                RealignError::Value(s)
            }
        }
    }
}

/// Variant specification for realignment (matching `lib.rs`).
#[derive(Debug, Clone)]
pub struct VariantSpec {
    pub pos: u32,
    pub ref_allele: Vec<u8>,
    pub alts: Vec<Vec<u8>>,
}

/// Trait implemented by `VariantSpec` (and `PhasedVariantSpec` in `haplotag.rs`) so both
/// phasing and haplotagging share the exact zero-copy realignment engine.
pub trait VariantAlleles: Sync {
    fn pos(&self) -> u32;
    fn ref_allele(&self) -> &[u8];
    fn alt_alleles(&self) -> &[Vec<u8>];
}

impl VariantAlleles for VariantSpec {
    #[inline]
    fn pos(&self) -> u32 {
        self.pos
    }

    #[inline]
    fn ref_allele(&self) -> &[u8] {
        &self.ref_allele
    }

    #[inline]
    fn alt_alleles(&self) -> &[Vec<u8>] {
        &self.alts
    }
}

/// Columnar extracted per-alignment read observations (matching `lib.rs`).
#[derive(Debug, Default)]
pub struct ExtractedReads {
    pub qnames: Vec<String>,
    pub mapqs: Vec<u8>,
    pub ref_starts: Vec<i32>,
    pub ref_ends: Vec<i32>,
    pub flags: Vec<u8>,
    pub bx_tags: Vec<String>,
    pub hp_tags: Vec<i32>,
    pub ps_tags: Vec<i32>,
    pub obs_offsets: Vec<u32>,
    pub obs_var_indices: Vec<u32>,
    pub obs_alleles: Vec<u8>,
    pub obs_qualities: Vec<u16>,
    pub n_supplementary: usize,
}

#[derive(Debug, Clone, Copy)]
struct FaiEntry {
    length: usize,
    offset: u64,
    line_bases: u64,
    line_width: u64,
}

#[derive(Debug, Clone)]
struct GziIndex {
    entries: Vec<(u64, u64)>, // (compressed_offset, uncompressed_offset)
}

enum FastaBackend {
    Plain(Mutex<File>),
    Bgzf { file: Mutex<File>, gzi: GziIndex },
}

/// Windowed `.fai` (and optional `.gzi` BGZF) FASTA reader.
/// Always converts bases to ASCII uppercase, matching `pyfaidx.Fasta(..., sequence_always_upper=True)`.
pub struct FastaReader {
    entries: HashMap<String, FaiEntry>,
    backend: FastaBackend,
}

impl FastaReader {
    pub fn open(fasta_path: &str) -> Result<Self, RealignError> {
        let fai_path = format!("{fasta_path}.fai");
        if !Path::new(&fai_path).exists() {
            return Err(RealignError::Io(format!(
                "FASTA index '{fai_path}' not found"
            )));
        }
        let fai_text = std::fs::read_to_string(&fai_path)
            .map_err(|e| RealignError::Io(format!("Failed to read FAI '{fai_path}': {e}")))?;

        let mut entries = HashMap::new();
        for line in fai_text.lines() {
            let line = line.trim_end_matches(&['\r', '\n'][..]);
            if line.is_empty() {
                continue;
            }
            let mut cols = line.split('\t');
            let name = cols
                .next()
                .ok_or_else(|| RealignError::Value(format!("Malformed FAI line: {line}")))?;
            let length: usize = cols
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| RealignError::Value(format!("Invalid FAI length in: {line}")))?;
            let offset: u64 = cols
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| RealignError::Value(format!("Invalid FAI offset in: {line}")))?;
            let line_bases: u64 = cols
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| RealignError::Value(format!("Invalid FAI linebases in: {line}")))?;
            let line_width: u64 = cols
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| RealignError::Value(format!("Invalid FAI linewidth in: {line}")))?;
            if line_bases == 0 || line_width < line_bases {
                return Err(RealignError::Value(format!(
                    "Invalid FAI geometry for '{name}': line_bases={line_bases}, line_width={line_width}"
                )));
            }
            entries.insert(
                name.to_string(),
                FaiEntry {
                    length,
                    offset,
                    line_bases,
                    line_width,
                },
            );
        }

        let mut file = File::open(fasta_path)
            .map_err(|e| RealignError::Io(format!("Failed to open FASTA '{fasta_path}': {e}")))?;
        let mut magic = [0u8; 2];
        let n_read = file
            .read(&mut magic)
            .map_err(|e| RealignError::Io(format!("Failed to probe FASTA '{fasta_path}': {e}")))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| RealignError::Io(format!("Failed to rewind FASTA '{fasta_path}': {e}")))?;

        let backend = if n_read == 2 && magic == [0x1f, 0x8b] {
            let gzi_path = format!("{fasta_path}.gzi");
            if !Path::new(&gzi_path).exists() {
                return Err(RealignError::Io(format!(
                    "BGZF FASTA '{fasta_path}' requires index '{gzi_path}'"
                )));
            }
            let gzi = parse_gzi(&gzi_path)?;
            FastaBackend::Bgzf {
                file: Mutex::new(file),
                gzi,
            }
        } else {
            FastaBackend::Plain(Mutex::new(file))
        };

        Ok(Self { entries, backend })
    }

    pub fn contig_len(&self, chrom: &str) -> Option<usize> {
        self.entries.get(chrom).map(|e| e.length)
    }

    /// Read 0-based half-open slice `[start, end)` of `chrom` into `out` (uppercased, newlines stripped).
    pub fn read_window(
        &self,
        chrom: &str,
        start: usize,
        end: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), RealignError> {
        let entry = self.entries.get(chrom).ok_or_else(|| {
            RealignError::Value(format!("Contig '{chrom}' not found in reference FASTA"))
        })?;
        out.clear();
        let s = start.min(entry.length);
        let e = end.min(entry.length);
        if s >= e {
            return Ok(());
        }
        let need_bases = e - s;
        let start_line = (s as u64) / entry.line_bases;
        let start_col = (s as u64) % entry.line_bases;
        let last_base = (e as u64) - 1;
        let end_line = last_base / entry.line_bases;
        let end_col = last_base % entry.line_bases;

        let byte_start = entry.offset + start_line * entry.line_width + start_col;
        let byte_end = entry.offset + end_line * entry.line_width + end_col + 1;
        let raw_len = (byte_end - byte_start) as usize;

        let mut raw = vec![0u8; raw_len];
        match &self.backend {
            FastaBackend::Plain(f_mtx) => {
                let mut f = f_mtx
                    .lock()
                    .map_err(|_| RealignError::Io("FASTA file mutex poisoned".to_string()))?;
                f.seek(SeekFrom::Start(byte_start))
                    .map_err(|err| RealignError::Io(format!("FASTA seek failed: {err}")))?;
                f.read_exact(&mut raw)
                    .map_err(|err| RealignError::Io(format!("FASTA read failed: {err}")))?;
            }
            FastaBackend::Bgzf { file, gzi } => {
                let mut f = file
                    .lock()
                    .map_err(|_| RealignError::Io("BGZF FASTA mutex poisoned".to_string()))?;
                read_bgzf_uncompressed_range(&mut *f, gzi, byte_start, &mut raw)?;
            }
        }

        out.reserve(need_bases);
        if entry.line_width == entry.line_bases {
            for &b in &raw {
                out.push(b.to_ascii_uppercase());
            }
        } else {
            for &b in &raw {
                if b != b'\n' && b != b'\r' {
                    out.push(b.to_ascii_uppercase());
                }
            }
        }
        if out.len() != need_bases {
            return Err(RealignError::Io(format!(
                "FASTA window length mismatch on '{chrom}' [{s}..{e}): got {} expected {need_bases}",
                out.len()
            )));
        }
        Ok(())
    }
}

fn parse_gzi(path: &str) -> Result<GziIndex, RealignError> {
    let bytes = std::fs::read(path)
        .map_err(|e| RealignError::Io(format!("Failed to read GZI '{path}': {e}")))?;
    if bytes.len() < 8 {
        return Err(RealignError::Value(format!("Truncated GZI '{path}'")));
    }
    let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if bytes.len() < 8 + n * 16 {
        return Err(RealignError::Value(format!(
            "Truncated GZI entries in '{path}'"
        )));
    }
    let mut entries = Vec::with_capacity(n + 1);
    entries.push((0u64, 0u64));
    for i in 0..n {
        let base = 8 + i * 16;
        let coff = u64::from_le_bytes(bytes[base..base + 8].try_into().unwrap());
        let uoff = u64::from_le_bytes(bytes[base + 8..base + 16].try_into().unwrap());
        entries.push((coff, uoff));
    }
    Ok(GziIndex { entries })
}

fn read_bgzf_uncompressed_range(
    file: &mut File,
    gzi: &GziIndex,
    u_start: u64,
    dst: &mut [u8],
) -> Result<(), RealignError> {
    let idx = gzi
        .entries
        .partition_point(|&(_, uoff)| uoff <= u_start)
        .saturating_sub(1);
    let (coff, block_uoff) = gzi.entries[idx];
    let skip = (u_start - block_uoff) as usize;

    let mut stream = BgzfStream::new(file, coff, 0, None, 1, None)?;
    if skip > 0 {
        let mut discard = vec![0u8; skip.min(65_536)];
        let mut left = skip;
        while left > 0 {
            let step = left.min(discard.len());
            if !stream.read_exact_bytes(&mut discard[..step], true)? {
                return Err(RealignError::Io(
                    "Unexpected EOF while seeking BGZF FASTA".to_string(),
                ));
            }
            left -= step;
        }
    }
    if !stream.read_exact_bytes(dst, true)? {
        return Err(RealignError::Io(
            "Unexpected EOF while reading BGZF FASTA window".to_string(),
        ));
    }
    Ok(())
}

/// Sliding bounded-memory reference window cache for coordinate-sorted contig processing.
/// Keeps peak memory around 2 to 4 MiB even on 250 Mb chromosomes.
pub struct ContigWindowCache<'a> {
    fasta: &'a FastaReader,
    chrom: String,
    contig_len: usize,
    chunk_size: usize,
    win_start: usize,
    data: Vec<u8>,
}

impl<'a> ContigWindowCache<'a> {
    pub fn new(fasta: &'a FastaReader, chrom: &str, chunk_size: usize) -> Result<Self, RealignError> {
        let contig_len = fasta.contig_len(chrom).ok_or_else(|| {
            RealignError::Value(format!("Contig '{chrom}' not found in reference FASTA"))
        })?;
        Ok(Self {
            fasta,
            chrom: chrom.to_string(),
            contig_len,
            chunk_size: chunk_size.max(256 * 1024),
            win_start: 0,
            data: Vec::new(),
        })
    }

    #[inline]
    pub fn contig_len(&self) -> usize {
        self.contig_len
    }

    #[inline]
    pub fn window(&self) -> (&[u8], usize) {
        (&self.data, self.win_start)
    }

    /// Ensure `[req_start, req_end)` (clamped to `contig_len`) is resident in `self.data`,
    /// reusing overlapping prefix bytes if possible.
    pub fn ensure_window(&mut self, req_start: usize, req_end: usize) -> Result<(), RealignError> {
        let s = req_start.min(self.contig_len);
        let e = req_end.min(self.contig_len);
        if s >= e {
            return Ok(());
        }
        let cur_end = self.win_start + self.data.len();
        if !self.data.is_empty() && s >= self.win_start && e <= cur_end {
            return Ok(());
        }
        let new_end = e.max(s.saturating_add(self.chunk_size)).min(self.contig_len);
        // Reuse suffix of existing buffer if it overlaps `[s, cur_end)`
        if !self.data.is_empty() && s >= self.win_start && s < cur_end && new_end > cur_end {
            let keep_off = s - self.win_start;
            let keep_len = cur_end - s;
            let data_len = self.data.len();
            self.data.copy_within(keep_off..data_len, 0);
            self.data.truncate(keep_len);
            let mut tail = Vec::new();
            self.fasta
                .read_window(&self.chrom, cur_end, new_end, &mut tail)?;
            self.data.extend_from_slice(&tail);
            self.win_start = s;
            return Ok(());
        }
        self.win_start = s;
        self.fasta
            .read_window(&self.chrom, s, new_end, &mut self.data)?;
        Ok(())
    }
}

/// Reusable per-thread scratch workspace for zero-allocation realignment.
pub struct RealignScratch {
    pub cigar: Vec<u32>,
    query_buf: Vec<u8>,
    alt_buf: Vec<u8>,
    ref_fallback_buf: Vec<u8>,
    dp_buf: Vec<u32>,
    dist_buf: Vec<(usize, u32)>,
    peq: [u64; 256],
}

impl Default for RealignScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl RealignScratch {
    pub fn new() -> Self {
        Self {
            cigar: Vec::with_capacity(4096),
            query_buf: Vec::with_capacity(256),
            alt_buf: Vec::with_capacity(256),
            ref_fallback_buf: Vec::with_capacity(256),
            dp_buf: Vec::with_capacity(256),
            dist_buf: Vec::with_capacity(8),
            peq: [0u64; 256],
        }
    }
}

/// Exact Levenshtein edit distance (unit cost for substitution, insertion, deletion),
/// matching `shibahap/align.pyx:edit_distance(s, t, maxdiff=-1)` bit-for-bit.
/// Uses prefix/suffix trimming + Myers 64-bit bit-parallel kernel for trimmed lengths <= 64,
/// and exact single-row DP for longer sequences.
#[inline]
pub fn edit_distance_exact(mut s: &[u8], mut t: &[u8], scratch: &mut RealignScratch) -> u32 {
    // Strip common prefix
    let mut prefix = 0usize;
    let min_len = s.len().min(t.len());
    while prefix < min_len && s[prefix] == t[prefix] {
        prefix += 1;
    }
    s = &s[prefix..];
    t = &t[prefix..];

    // Strip common suffix
    let mut sl = s.len();
    let mut tl = t.len();
    while sl > 0 && tl > 0 && s[sl - 1] == t[tl - 1] {
        sl -= 1;
        tl -= 1;
    }
    s = &s[..sl];
    t = &t[..tl];

    if sl == 0 {
        return tl as u32;
    }
    if tl == 0 {
        return sl as u32;
    }
    if sl == 1 && tl == 1 {
        // Common prefix was stripped, so s[0] != t[0]
        return 1;
    }

    // Ensure shorter string is pattern `p` for Myers 64-bit
    let (p, text) = if sl <= tl { (s, t) } else { (t, s) };
    let m = p.len();
    if m <= 64 {
        return edit_distance_myers64(p, text, &mut scratch.peq);
    }
    edit_distance_dp(p, text, &mut scratch.dp_buf)
}

#[inline]
fn edit_distance_myers64(p: &[u8], t: &[u8], peq: &mut [u64; 256]) -> u32 {
    let m = p.len();
    for (i, &b) in p.iter().enumerate() {
        peq[b as usize] |= 1u64 << i;
    }
    let mut pv: u64 = !0u64;
    let mut mv: u64 = 0u64;
    let mut score: u32 = m as u32;
    let mask: u64 = 1u64 << (m - 1);

    for &ch in t {
        let eq = peq[ch as usize];
        let xv = eq | mv;
        let xh = ((eq & pv).wrapping_add(pv) ^ pv) | eq;
        let mut ph = mv | !(xh | pv);
        let mut mh = pv & xh;
        if (ph & mask) != 0 {
            score += 1;
        } else if (mh & mask) != 0 {
            score -= 1;
        }
        ph = (ph << 1) | 1;
        mh <<= 1;
        pv = mh | !(xv | ph);
        mv = ph & xv;
    }

    for &b in p {
        peq[b as usize] = 0;
    }
    score
}

fn edit_distance_dp(s: &[u8], t: &[u8], costs: &mut Vec<u32>) -> u32 {
    let m = s.len();
    let n = t.len();
    costs.resize(m + 1, 0);
    for (i, c) in costs.iter_mut().enumerate().take(m + 1) {
        *c = i as u32;
    }
    for j in 1..=n {
        let tj = t[j - 1];
        let mut prev = costs[0];
        costs[0] += 1;
        for i in 1..=m {
            let cur = costs[i];
            let sub = prev + u32::from(s[i - 1] != tj);
            let del = cur + 1;
            let ins = costs[i - 1] + 1;
            let best = sub.min(del).min(ins);
            prev = cur;
            costs[i] = best;
        }
    }
    costs[m]
}

/// Exact port of `shibahap/_variants.pyx:_cigar_window_bounds`.
/// Returns `(left_ref, left_query, right_ref, right_query)`.
#[inline]
pub fn cigar_window_bounds(
    cigar: &[u32],
    idx: usize,
    consumed: usize,
    left_ref_target: usize,
    right_ref_target: usize,
) -> Result<(usize, usize, usize, usize), RealignError> {
    let n = cigar.len();
    let mid_word = cigar[idx];
    let mid_op = mid_word & 0x0F;
    let mid_len = (mid_word >> 4) as usize;
    debug_assert!(consumed <= mid_len);

    let mut left_ref = 0usize;
    let mut left_query = 0usize;
    let mut left_done = false;

    if consumed > 0 {
        match mid_op {
            0 | 7 | 8 => {
                left_ref += consumed;
                left_query += consumed;
                if left_ref >= left_ref_target {
                    left_query = left_query + left_ref_target - left_ref;
                    left_ref = left_ref_target;
                    left_done = true;
                }
            }
            2 => {
                left_ref += consumed;
                if left_ref >= left_ref_target {
                    left_ref = left_ref_target;
                    left_done = true;
                }
            }
            1 => {
                left_query += consumed;
            }
            4 | 5 | 6 => {}
            3 => {
                left_ref = left_ref_target;
                left_done = true;
            }
            _ => {
                return Err(RealignError::Value(format!(
                    "Unsupported CIGAR operator: {mid_op}"
                )));
            }
        }
    }

    if !left_done {
        for j in (0..idx).rev() {
            let w = cigar[j];
            let op = w & 0x0F;
            let len = (w >> 4) as usize;
            match op {
                0 | 7 | 8 => {
                    left_ref += len;
                    left_query += len;
                    if left_ref >= left_ref_target {
                        left_query = left_query + left_ref_target - left_ref;
                        left_ref = left_ref_target;
                        break;
                    }
                }
                2 => {
                    left_ref += len;
                    if left_ref >= left_ref_target {
                        left_ref = left_ref_target;
                        break;
                    }
                }
                1 => {
                    left_query += len;
                }
                4 | 5 | 6 => {}
                3 => {
                    left_ref = left_ref_target;
                    break;
                }
                _ => {
                    return Err(RealignError::Value(format!(
                        "Unsupported CIGAR operator: {op}"
                    )));
                }
            }
        }
    }

    let mut right_ref = 0usize;
    let mut right_query = 0usize;
    let rem = mid_len - consumed;

    if rem > 0 {
        match mid_op {
            0 | 7 | 8 => {
                right_ref += rem;
                right_query += rem;
                if right_ref >= right_ref_target {
                    right_query = right_query + right_ref_target - right_ref;
                    right_ref = right_ref_target;
                    return Ok((left_ref, left_query, right_ref, right_query));
                }
            }
            2 => {
                right_ref += rem;
                if right_ref >= right_ref_target {
                    right_ref = right_ref_target;
                    return Ok((left_ref, left_query, right_ref, right_query));
                }
            }
            1 => {
                right_query += rem;
            }
            4 | 5 | 6 => {}
            3 => {
                right_ref = right_ref_target;
                return Ok((left_ref, left_query, right_ref, right_query));
            }
            _ => {
                return Err(RealignError::Value(format!(
                    "Unsupported CIGAR operator: {mid_op}"
                )));
            }
        }
    }

    for &w in &cigar[(idx + 1)..n] {
        let op = w & 0x0F;
        let len = (w >> 4) as usize;
        match op {
            0 | 7 | 8 => {
                right_ref += len;
                right_query += len;
                if right_ref >= right_ref_target {
                    right_query = right_query + right_ref_target - right_ref;
                    right_ref = right_ref_target;
                    break;
                }
            }
            2 => {
                right_ref += len;
                if right_ref >= right_ref_target {
                    right_ref = right_ref_target;
                    break;
                }
            }
            1 => {
                right_query += len;
            }
            4 | 5 | 6 => {}
            3 => {
                right_ref = right_ref_target;
                break;
            }
            _ => {
                return Err(RealignError::Value(format!(
                    "Unsupported CIGAR operator: {op}"
                )));
            }
        }
    }

    Ok((left_ref, left_query, right_ref, right_query))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn realign_one_variant<V: VariantAlleles>(
    variant: &V,
    record: &BamRecordView<'_>,
    cigar: &[u32],
    cigar_idx: usize,
    consumed: usize,
    query_pos: usize,
    ref_window: &[u8],
    ref_window_start: usize,
    contig_len: usize,
    fallback_fasta: Option<(&FastaReader, &str)>,
    overhang: usize,
    scratch: &mut RealignScratch,
) -> Result<Option<(u8, u16)>, RealignError> {
    let alts = variant.alt_alleles();
    if alts.is_empty() || alts.iter().any(|a| a.first() == Some(&b'<')) {
        return Ok(None);
    }

    let ref_len = variant.ref_allele().len();
    let (left_ref_bases, left_query_bases, right_ref_bases, right_query_bases) =
        cigar_window_bounds(cigar, cigar_idx, consumed, overhang, ref_len + overhang)?;

    let pos = variant.pos() as usize;
    if pos < left_ref_bases {
        return Err(RealignError::Value(format!(
            "Variant position {pos} < left_ref_bases {left_ref_bases}"
        )));
    }
    let ref_start = pos - left_ref_bases;
    let ref_end = pos + right_ref_bases;
    if ref_end > contig_len {
        return Err(RealignError::Value(format!(
            "Realign reference end {ref_end} > contig_len {contig_len}"
        )));
    }

    let q_start = query_pos.saturating_sub(left_query_bases);
    let q_end = query_pos.saturating_add(right_query_bases).min(record.l_seq);
    scratch.query_buf.clear();
    record.decode_seq_slice(q_start, q_end, &mut scratch.query_buf);

    let win_end = ref_window_start + ref_window.len();
    let padded_ref_is_fallback = ref_start < ref_window_start || ref_end > win_end;
    if padded_ref_is_fallback {
        let Some((fasta, chrom)) = fallback_fasta else {
            return Err(RealignError::Value(format!(
                "Reference window [{ref_window_start}..{win_end}) does not cover [{ref_start}..{ref_end})"
            )));
        };
        fasta.read_window(chrom, ref_start, ref_end, &mut scratch.ref_fallback_buf)?;
    }

    // Slice views without borrowing scratch mutably across edit_distance_exact
    let left_len = left_ref_bases;
    let right_off_in_padded = (ref_len + left_len).min(ref_end - ref_start);

    // Take temporary local copies only if fallback was used; otherwise slice `ref_window` directly
    let ref_slice_from_window: Option<&[u8]> = if !padded_ref_is_fallback {
        Some(&ref_window[ref_start - ref_window_start..ref_end - ref_window_start])
    } else {
        None
    };

    if alts.len() == 1 {
        let alt0 = &alts[0];
        let (d_ref, d_alt) = if let Some(padded_ref) = ref_slice_from_window {
            let left_pad = &padded_ref[..left_len];
            let right_pad = &padded_ref[right_off_in_padded..];
            scratch.alt_buf.clear();
            scratch
                .alt_buf
                .reserve(left_pad.len() + alt0.len() + right_pad.len());
            scratch.alt_buf.extend_from_slice(left_pad);
            scratch.alt_buf.extend_from_slice(alt0);
            scratch.alt_buf.extend_from_slice(right_pad);

            // Fast exact equality check (handles padded_ref == padded_alt boundary ties!)
            if scratch.query_buf.as_slice() == padded_ref {
                if scratch.query_buf.as_slice() == scratch.alt_buf.as_slice() {
                    return Ok(None);
                }
                return Ok(Some((0, 30)));
            }
            if scratch.query_buf.as_slice() == scratch.alt_buf.as_slice() {
                return Ok(Some((1, 30)));
            }

            let q_ptr = scratch.query_buf.as_ptr();
            let q_len = scratch.query_buf.len();
            let a_ptr = scratch.alt_buf.as_ptr();
            let a_len = scratch.alt_buf.len();
            // SAFETY: query_buf and alt_buf are not mutated inside edit_distance_exact
            // (which only mutates scratch.peq and scratch.dp_buf).
            let q_slice = unsafe { std::slice::from_raw_parts(q_ptr, q_len) };
            let a_slice = unsafe { std::slice::from_raw_parts(a_ptr, a_len) };
            let dr = edit_distance_exact(q_slice, padded_ref, scratch);
            let da = edit_distance_exact(q_slice, a_slice, scratch);
            (dr, da)
        } else {
            let pr_ptr = scratch.ref_fallback_buf.as_ptr();
            let pr_len = scratch.ref_fallback_buf.len();
            let padded_ref = unsafe { std::slice::from_raw_parts(pr_ptr, pr_len) };
            let left_pad = &padded_ref[..left_len];
            let right_pad = &padded_ref[right_off_in_padded..];
            scratch.alt_buf.clear();
            scratch.alt_buf.extend_from_slice(left_pad);
            scratch.alt_buf.extend_from_slice(alt0);
            scratch.alt_buf.extend_from_slice(right_pad);

            let q_ptr = scratch.query_buf.as_ptr();
            let q_len = scratch.query_buf.len();
            let a_ptr = scratch.alt_buf.as_ptr();
            let a_len = scratch.alt_buf.len();
            let q_slice = unsafe { std::slice::from_raw_parts(q_ptr, q_len) };
            let a_slice = unsafe { std::slice::from_raw_parts(a_ptr, a_len) };

            if q_slice == padded_ref {
                if q_slice == a_slice {
                    return Ok(None);
                }
                return Ok(Some((0, 30)));
            }
            if q_slice == a_slice {
                return Ok(Some((1, 30)));
            }
            let dr = edit_distance_exact(q_slice, padded_ref, scratch);
            let da = edit_distance_exact(q_slice, a_slice, scratch);
            (dr, da)
        };

        if d_ref < d_alt {
            return Ok(Some((0, 30)));
        } else if d_alt < d_ref {
            return Ok(Some((1, 30)));
        } else {
            return Ok(None);
        }
    }

    // Multiallelic path: compute distance to REF (allele 0) and every ALT (allele 1..=k)
    scratch.dist_buf.clear();
    let padded_ref: &[u8] = if let Some(s) = ref_slice_from_window {
        s
    } else {
        let pr_ptr = scratch.ref_fallback_buf.as_ptr();
        let pr_len = scratch.ref_fallback_buf.len();
        unsafe { std::slice::from_raw_parts(pr_ptr, pr_len) }
    };
    let left_pad = &padded_ref[..left_len];
    let right_pad = &padded_ref[right_off_in_padded..];

    let q_ptr = scratch.query_buf.as_ptr();
    let q_len = scratch.query_buf.len();
    let q_slice = unsafe { std::slice::from_raw_parts(q_ptr, q_len) };

    let d_ref = edit_distance_exact(q_slice, padded_ref, scratch);
    scratch.dist_buf.push((0, d_ref));

    for (alt_idx, alt) in alts.iter().enumerate() {
        scratch.alt_buf.clear();
        scratch.alt_buf.extend_from_slice(left_pad);
        scratch.alt_buf.extend_from_slice(alt);
        scratch.alt_buf.extend_from_slice(right_pad);
        let a_ptr = scratch.alt_buf.as_ptr();
        let a_len = scratch.alt_buf.len();
        let a_slice = unsafe { std::slice::from_raw_parts(a_ptr, a_len) };
        let d_alt = edit_distance_exact(q_slice, a_slice, scratch);
        scratch.dist_buf.push((alt_idx + 1, d_alt));
    }

    scratch.dist_buf.sort_by_key(|&(_, d)| d);
    if scratch.dist_buf.len() == 1 || scratch.dist_buf[0].1 < scratch.dist_buf[1].1 {
        let best_allele = scratch.dist_buf[0].0;
        if best_allele <= alts.len() && best_allele <= u8::MAX as usize {
            return Ok(Some((best_allele as u8, 30)));
        }
    }
    Ok(None)
}

/// Thread-safe exact port of `ReadSetReader.detect_alleles_by_alignment` for one BAM record.
///
/// Appends `(variant_idx, allele_idx, quality)` tuples to `out` (after clearing `out`).
/// Cleanly consumable by both `extract_read_alleles_bam` and `haplotag.rs`.
#[allow(clippy::too_many_arguments)]
pub fn detect_alleles_for_record<V: VariantAlleles>(
    record: &BamRecordView<'_>,
    cigar: &[u32],
    variants: &[V],
    ref_window: &[u8],
    ref_window_start: usize,
    contig_len: usize,
    fallback_fasta: Option<(&FastaReader, &str)>,
    overhang: usize,
    scratch: &mut RealignScratch,
    out: &mut Vec<(usize, u8, u16)>,
) -> Result<(), RealignError> {
    out.clear();
    if cigar.is_empty() || variants.is_empty() || record.pos < 0 {
        return Ok(());
    }

    let mut ref_pos = record.pos as usize;
    let mut query_pos = 0usize;
    let n = variants.len();
    let mut j = variants.partition_point(|v| (v.pos() as usize) < ref_pos);
    if j >= n {
        return Ok(());
    }

    for (cigar_idx, &w) in cigar.iter().enumerate() {
        if j >= n {
            break;
        }
        let op = w & 0x0F;
        let len = (w >> 4) as usize;

        match op {
            0 | 7 | 8 => {
                // M, =, X
                let op_end = ref_pos + len;
                while j < n && (variants[j].pos() as usize) < op_end {
                    let vpos = variants[j].pos() as usize;
                    debug_assert!(vpos >= ref_pos);
                    let consumed = vpos - ref_pos;
                    let qpos = query_pos + consumed;
                    if let Some((allele, qual)) = realign_one_variant(
                        &variants[j],
                        record,
                        cigar,
                        cigar_idx,
                        consumed,
                        qpos,
                        ref_window,
                        ref_window_start,
                        contig_len,
                        fallback_fasta,
                        overhang,
                        scratch,
                    )? {
                        out.push((j, allele, qual));
                    }
                    j += 1;
                }
                query_pos += len;
                ref_pos = op_end;
            }
            1 => {
                // I
                if j < n && (variants[j].pos() as usize) == ref_pos {
                    if let Some((allele, qual)) = realign_one_variant(
                        &variants[j],
                        record,
                        cigar,
                        cigar_idx,
                        0,
                        query_pos,
                        ref_window,
                        ref_window_start,
                        contig_len,
                        fallback_fasta,
                        overhang,
                        scratch,
                    )? {
                        out.push((j, allele, qual));
                    }
                    j += 1;
                }
                query_pos += len;
            }
            2 => {
                // D
                let op_end = ref_pos + len;
                while j < n && (variants[j].pos() as usize) < op_end {
                    let vpos = variants[j].pos() as usize;
                    debug_assert!(vpos >= ref_pos);
                    let consumed = vpos - ref_pos;
                    if let Some((allele, qual)) = realign_one_variant(
                        &variants[j],
                        record,
                        cigar,
                        cigar_idx,
                        consumed,
                        query_pos,
                        ref_window,
                        ref_window_start,
                        contig_len,
                        fallback_fasta,
                        overhang,
                        scratch,
                    )? {
                        out.push((j, allele, qual));
                    }
                    j += 1;
                }
                ref_pos = op_end;
            }
            3 => {
                // N: skip variants in reference skip without yielding
                let op_end = ref_pos + len;
                while j < n && (variants[j].pos() as usize) < op_end {
                    j += 1;
                }
                ref_pos = op_end;
            }
            4 => {
                // S
                query_pos += len;
            }
            5 | 6 => {
                // H or P
            }
            _ => {
                return Err(RealignError::Value(format!(
                    "Unsupported CIGAR operation: {op}"
                )));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `--no-reference` CIGAR-based allele detection (exact port of `_variants.pyx`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct NormVariant {
    orig_idx: usize,
    pos: usize,
    ref_allele: Vec<u8>,
    alts: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Copy)]
struct AlleleProg {
    progress: i32,
    length: i32,
    quality: i32,
    matched: usize,
    match_target: usize,
    inserted: usize,
    insert_target: usize,
    deleted: usize,
    delete_target: usize,
}

#[derive(Debug, Clone)]
struct VarProg {
    norm_idx: usize,
    orig_idx: usize,
    query_start: usize,
    alleles: Vec<AlleleProg>,
}

fn normalize_variant(orig_idx: usize, v: &VariantSpec) -> NormVariant {
    let mut pos = v.pos as usize;
    let mut ref_a = v.ref_allele.clone();
    let mut alts = v.alts.clone();

    while !ref_a.is_empty()
        && alts.iter().all(|a| !a.is_empty())
        && alts.iter().all(|a| a.last() == ref_a.last())
    {
        ref_a.pop();
        for a in &mut alts {
            a.pop();
        }
    }
    while !ref_a.is_empty()
        && alts.iter().all(|a| !a.is_empty())
        && alts.iter().all(|a| a.first() == ref_a.first())
    {
        ref_a.remove(0);
        for a in &mut alts {
            a.remove(0);
        }
        pos += 1;
    }
    NormVariant {
        orig_idx,
        pos,
        ref_allele: ref_a,
        alts,
    }
}

fn prepare_no_ref_variants(variants: &[VariantSpec]) -> (Vec<NormVariant>, Vec<VarProg>) {
    let norm: Vec<NormVariant> = variants
        .iter()
        .enumerate()
        .map(|(i, v)| normalize_variant(i, v))
        .collect();

    let mut conflicting = HashSet::new();
    let mut seen_pos = HashSet::new();
    let mut j = 0usize;
    while j < norm.len() {
        let v = &norm[j];
        if !seen_pos.insert(v.pos) {
            conflicting.insert(j);
            j += 1;
            continue;
        }
        let ref_len = v.ref_allele.len() as isize;
        let max_del = v
            .alts
            .iter()
            .map(|a| ref_len - (a.len() as isize))
            .max()
            .unwrap_or(0);
        if max_del > 0 {
            let deletion_end = v.pos + v.ref_allele.len();
            if j + 1 < norm.len() && norm[j + 1].pos < deletion_end {
                conflicting.insert(j);
                while j + 1 < norm.len() && norm[j + 1].pos < deletion_end {
                    j += 1;
                    conflicting.insert(j);
                }
            }
        }
        j += 1;
    }

    let mut progs = Vec::new();
    for (idx, nv) in norm.iter().enumerate() {
        if conflicting.contains(&idx) {
            continue;
        }
        let ref_len = nv.ref_allele.len();
        let mut alleles = Vec::with_capacity(1 + nv.alts.len());
        alleles.push(AlleleProg {
            progress: 0,
            length: ref_len as i32,
            quality: 0,
            matched: 0,
            match_target: ref_len,
            inserted: 0,
            insert_target: 0,
            deleted: 0,
            delete_target: 0,
        });
        for alt in &nv.alts {
            let alt_len = alt.len();
            let mt = ref_len.min(alt_len);
            let it = alt_len.saturating_sub(ref_len);
            let dt = ref_len.saturating_sub(alt_len);
            alleles.push(AlleleProg {
                progress: 0,
                length: (mt + it + dt) as i32,
                quality: 0,
                matched: 0,
                match_target: mt,
                inserted: 0,
                insert_target: it,
                deleted: 0,
                delete_target: dt,
            });
        }
        progs.push(VarProg {
            norm_idx: idx,
            orig_idx: nv.orig_idx,
            query_start: 0,
            alleles,
        });
    }
    (norm, progs)
}

fn detect_alleles_no_ref(
    record: &BamRecordView<'_>,
    cigar: &[u32],
    norm: &[NormVariant],
    progs_template: &[VarProg],
    out: &mut Vec<(usize, u8, u16)>,
) -> Result<(), RealignError> {
    use std::collections::VecDeque;

    out.clear();
    if cigar.is_empty() || progs_template.is_empty() || record.pos < 0 {
        return Ok(());
    }

    let mut ref_pos = record.pos as usize;
    let mut query_pos = 0usize;
    let n = progs_template.len();
    let mut j = progs_template.partition_point(|vp| norm[vp.norm_idx].pos < ref_pos);
    let has_qual = record.has_qual();
    let qual_slice = record.qual();

    let mut vqueue: VecDeque<VarProg> = VecDeque::new();

    for &w in cigar {
        let op = w & 0x0F;
        let len = (w >> 4) as usize;

        while j < n && norm[progs_template[j].norm_idx].pos < ref_pos {
            j += 1;
        }
        if op == 3 {
            ref_pos += len;
            continue;
        } else if op == 4 {
            query_pos += len;
            continue;
        } else if op == 5 || op == 6 {
            continue;
        }

        let ref_end_scan = ref_pos + len;
        while j < n {
            let nv = &norm[progs_template[j].norm_idx];
            if nv.pos >= ref_end_scan {
                break;
            }
            let ref_len = nv.ref_allele.len();
            if op == 1 && ref_len > 0 {
                break;
            }
            if op == 2 && ref_len == 0 {
                j += 1;
                continue;
            }
            let qstart = if op != 2 {
                query_pos + nv.pos - ref_pos
            } else {
                query_pos
            };
            let mut vp = progs_template[j].clone();
            vp.query_start = qstart;
            vqueue.push_back(vp);
            j += 1;
        }

        let (next_ref_pos, next_query_pos) = match op {
            0 | 7 | 8 => {
                for entry in &mut vqueue {
                    let nv = &norm[entry.norm_idx];
                    let op_start = entry.query_start.saturating_sub(query_pos);
                    for (ai, a) in entry.alleles.iter_mut().enumerate() {
                        if a.progress < 0 {
                            continue;
                        }
                        let mut ops_consumed = op_start;
                        let allele_seq: &[u8] = if ai == 0 {
                            &nv.ref_allele
                        } else {
                            &nv.alts[ai - 1]
                        };
                        // Match `_variants.pyx` line 236 exact indexing semantics
                        let qidx = entry.query_start + a.matched + a.inserted;
                        while a.matched < a.match_target && ops_consumed < len {
                            if qidx >= record.l_seq {
                                break;
                            }
                            let qbase = record.seq_base(qidx);
                            let vbase = allele_seq[a.matched + a.inserted];
                            if qbase == vbase {
                                ops_consumed += 1;
                                if has_qual {
                                    a.quality += qual_slice[qidx] as i32;
                                } else {
                                    a.quality += 30;
                                }
                                a.matched += 1;
                                a.progress += 1;
                            } else {
                                break;
                            }
                        }
                        if ops_consumed < len && a.progress < a.length {
                            a.progress = -1;
                        }
                    }
                }
                (ref_pos + len, query_pos + len)
            }
            1 => {
                for entry in &mut vqueue {
                    let nv = &norm[entry.norm_idx];
                    for (ai, a) in entry.alleles.iter_mut().enumerate() {
                        if a.progress < 0 {
                            continue;
                        }
                        let mut ops_consumed = 0usize;
                        let allele_seq: &[u8] = if ai == 0 {
                            &nv.ref_allele
                        } else {
                            &nv.alts[ai - 1]
                        };
                        while a.inserted < a.insert_target && ops_consumed < len {
                            ops_consumed += 1;
                            let qidx = entry.query_start + a.matched + a.inserted;
                            if qidx >= record.l_seq {
                                break;
                            }
                            let qbase = record.seq_base(qidx);
                            let vbase = allele_seq[a.matched + a.inserted];
                            if qbase == vbase {
                                a.inserted += 1;
                                a.progress += 1;
                                a.quality += 30;
                            } else {
                                break;
                            }
                        }
                        if ops_consumed < len && a.progress > 0 && a.progress < a.length {
                            a.progress = -1;
                        }
                    }
                }
                (ref_pos, query_pos + len)
            }
            2 => {
                for entry in &mut vqueue {
                    for a in &mut entry.alleles {
                        if a.progress < 0 {
                            continue;
                        }
                        let mut ops_consumed = 0usize;
                        while a.deleted < a.delete_target && ops_consumed < len {
                            ops_consumed += 1;
                            a.deleted += 1;
                            a.progress += 1;
                            a.quality += 30;
                        }
                        if ops_consumed < len && a.progress < a.length {
                            a.progress = -1;
                        }
                    }
                }
                (ref_pos + len, query_pos)
            }
            _ => {
                return Err(RealignError::Value(format!(
                    "Unsupported CIGAR operation: {op}"
                )));
            }
        };

        ref_pos = next_ref_pos;
        query_pos = next_query_pos;

        while let Some(entry) = vqueue.pop_front() {
            let mut has_pending = false;
            let mut best_idx: Option<usize> = None;
            let mut best_len: i32 = -1;
            for (ai, a) in entry.alleles.iter().enumerate() {
                if a.progress >= 0 && a.progress < a.length {
                    has_pending = true;
                } else if a.progress == a.length && a.length > best_len {
                    best_len = a.length;
                    best_idx = Some(ai);
                }
            }
            if has_pending {
                vqueue.push_front(entry);
                break;
            }
            if let Some(ai) = best_idx {
                let a = &entry.alleles[ai];
                let q = if a.length > 0 { a.quality / a.length } else { 30 };
                out.push((entry.orig_idx, ai as u8, q.max(0) as u16));
            }
        }
    }

    for entry in vqueue {
        let mut has_pending = false;
        let mut best_idx: Option<usize> = None;
        let mut best_len: i32 = -1;
        for (ai, a) in entry.alleles.iter().enumerate() {
            if a.progress >= 0 && a.progress < a.length {
                has_pending = true;
            } else if a.progress == a.length && a.length > best_len {
                best_len = a.length;
                best_idx = Some(ai);
            }
        }
        if !has_pending {
            if let Some(ai) = best_idx {
                let a = &entry.alleles[ai];
                let q = if a.length > 0 { a.quality / a.length } else { 30 };
                out.push((entry.orig_idx, ai as u8, q.max(0) as u16));
            }
        }
    }

    Ok(())
}

struct PerRecordExtracted {
    qname: String,
    mapq: u8,
    ref_start: i32,
    ref_end: i32,
    flags: u8,
    bx_tag: String,
    hp_tag: i32,
    ps_tag: i32,
    obs: Vec<(u32, u8, u16)>,
}

/// Parallel BAM + FASTA allele extraction matching `ReadSetReader._alignments_to_reads`.
///
/// Preserves exact BAM record iteration order and emits only alignments with `>= 1` detected
/// variant. Supports both `--reference` (realignment) and empty `fasta_path` (`--no-reference`).
#[allow(clippy::too_many_arguments)]
pub fn extract_read_alleles_bam(
    bam_path: &str,
    fasta_path: &str,
    chromosome: &str,
    regions: Option<&[(u32, Option<u32>)]>,
    allowed_rgs: Option<&[String]>,
    variants: &[VariantSpec],
    mapq_threshold: u8,
    overhang: u32,
    include_duplicates: bool,
    use_supplementary: bool,
    threads: usize,
) -> Result<ExtractedReads, RealignError> {
    let raw_file = File::open(bam_path)
        .map_err(|e| RealignError::Io(format!("Failed to open BAM '{bam_path}': {e}")))?;
    let mut file = BufReader::with_capacity(BAM_READER_BUF_BYTES, raw_file);
    let header = read_bam_header(&mut file)?;
    let target_tid = header
        .tid_of(chromosome)
        .ok_or_else(|| RealignError::Value(format!("Contig '{chromosome}' not found in BAM")))?;
    let contig_len_bam = header.contig_len(target_tid as usize).unwrap_or(0);
    let bam_index = load_bam_index(bam_path)?;

    let mut out = ExtractedReads::default();
    out.obs_offsets.push(0);

    if variants.is_empty() {
        return Ok(out);
    }

    let use_ref = !fasta_path.is_empty();
    let fasta_opt = if use_ref {
        Some(FastaReader::open(fasta_path)?)
    } else {
        None
    };
    let mut win_cache = match fasta_opt.as_ref() {
        Some(fr) => Some(ContigWindowCache::new(fr, chromosome, 2 * 1024 * 1024)?),
        None => None,
    };
    let no_ref_data = if !use_ref {
        Some(prepare_no_ref_variants(variants))
    } else {
        None
    };

    let rg_set: Option<HashSet<Vec<u8>>> =
        allowed_rgs.map(|rgs| rgs.iter().map(|s| s.as_bytes().to_vec()).collect());
    if let Some(ref rgs) = rg_set {
        if rgs.is_empty() {
            return Ok(out);
        }
    }

    let pool = build_rayon_pool(threads)?;
    let overhang_usize = overhang as usize;
    let max_ref_allele_len = variants
        .iter()
        .map(|v| v.ref_allele.len())
        .max()
        .unwrap_or(1);

    let default_regions = [(0u32, None)];
    let region_list = regions.unwrap_or(&default_regions);

    let mut batch = RawRecordBatch::new();
    let mut batch_results: Vec<Option<PerRecordExtracted>> = Vec::new();
    const MAX_BATCH_RECORDS: usize = 512;
    const MAX_BATCH_BYTES: usize = 4 * 1024 * 1024;
    const MAX_WINDOW_SPAN: usize = 8 * 1024 * 1024;

    for &(reg_start, reg_end_opt) in region_list {
        let chunks = bam_index.query_chunks(
            target_tid as usize,
            reg_start,
            reg_end_opt,
            contig_len_bam,
        )?;
        let reg_start_i32 = reg_start as i32;
        let reg_end_i32 = reg_end_opt.map(|e| e as i32);

        'chunks: for (s_coff, s_uoff, e_vpos) in chunks {
            let mut stream = BgzfStream::new(
                &mut file,
                s_coff,
                s_uoff,
                Some(e_vpos),
                threads,
                pool.as_ref(),
            )?;

            loop {
                let n_read = stream.read_records_batch(
                    e_vpos,
                    MAX_BATCH_RECORDS,
                    MAX_BATCH_BYTES,
                    &mut batch,
                )?;
                if n_read == 0 {
                    break;
                }

                // Determine valid slice of batch up to contig/region boundary
                let mut valid_n = n_read;
                let mut hit_past_region = false;
                let mut min_pos = usize::MAX;
                let mut max_end_est = 0usize;

                for idx in 0..n_read {
                    let raw = batch.get(idx);
                    if raw.len() < 32 {
                        continue;
                    }
                    let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    if tid < target_tid {
                        if tid < 0 {
                            valid_n = idx;
                            hit_past_region = true;
                            break;
                        }
                        continue;
                    }
                    if tid > target_tid {
                        valid_n = idx;
                        hit_past_region = true;
                        break;
                    }
                    let pos = i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                    if let Some(re) = reg_end_i32 {
                        if pos >= re {
                            valid_n = idx;
                            hit_past_region = true;
                            break;
                        }
                    }
                    if pos >= 0 {
                        let p = pos as usize;
                        if p < min_pos {
                            min_pos = p;
                        }
                        let l_seq =
                            i32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]).max(0)
                                as usize;
                        let est = p.saturating_add(l_seq).saturating_add(l_seq / 4).saturating_add(4096);
                        if est > max_end_est {
                            max_end_est = est;
                        }
                    }
                }

                if valid_n == 0 {
                    if hit_past_region {
                        break 'chunks;
                    }
                    continue;
                }

                // Pre-load bounded sliding reference window once for the entire batch
                if let Some(ref mut wc) = win_cache {
                    if min_pos != usize::MAX {
                        let req_s = min_pos.saturating_sub(overhang_usize);
                        let req_e = max_end_est
                            .saturating_add(max_ref_allele_len)
                            .saturating_add(overhang_usize)
                            .min(req_s.saturating_add(MAX_WINDOW_SPAN));
                        wc.ensure_window(req_s, req_e)?;
                    }
                }

                let (ref_win_slice, ref_win_start, contig_len_ref) = match win_cache.as_ref() {
                    Some(wc) => {
                        let (w, ws) = wc.window();
                        (w, ws, wc.contig_len())
                    }
                    None => (&[][..], 0usize, 0usize),
                };
                let fallback_fasta = fasta_opt.as_ref().map(|f| (f, chromosome));
                let no_ref_ref = no_ref_data.as_ref();
                let rg_set_ref = rg_set.as_ref();
                let batch_ref = &batch;

                let process_one = |idx: usize,
                                   scratch: &mut RealignScratch,
                                   obs_tmp: &mut Vec<(usize, u8, u16)>|
                 -> Result<Option<PerRecordExtracted>, RealignError> {
                    let raw = batch_ref.get(idx);
                    let view = BamRecordView::parse(raw)?;
                    if view.tid != target_tid {
                        return Ok(None);
                    }
                    if view.is_unmapped()
                        || view.is_secondary()
                        || (!use_supplementary && view.is_supplementary())
                        || (!include_duplicates && view.is_duplicate())
                        || view.mapq < mapq_threshold
                    {
                        return Ok(None);
                    }

                    let need_cg = view.needs_cg_cigar();
                    let aux = view.parse_aux(need_cg);

                    if let Some(allowed) = rg_set_ref {
                        match aux.rg {
                            Some(rg) if allowed.contains(rg) => {}
                            _ => return Ok(None),
                        }
                    }

                    view.decode_cigar_with_aux(&aux, &mut scratch.cigar);
                    if scratch.cigar.is_empty() {
                        return Ok(None);
                    }
                    let ref_end = view.reference_end_from_cigar(&scratch.cigar);
                    if reg_start_i32 > 0 && ref_end <= reg_start_i32 {
                        return Ok(None);
                    }
                    if let Some(re) = reg_end_i32 {
                        if view.pos >= re {
                            return Ok(None);
                        }
                    }

                    // Validate PS tag even if read ends up covering 0 variants (matches Python)
                    let ps_tag = parse_ps_i32(&aux.ps, view.qname_bytes())
                        .map_err(RealignError::Value)?;

                    let cigar_ptr = scratch.cigar.as_ptr();
                    let cigar_len = scratch.cigar.len();
                    // SAFETY: scratch.cigar is not modified by detect_alleles_*
                    let cigar_slice = unsafe { std::slice::from_raw_parts(cigar_ptr, cigar_len) };

                    if use_ref {
                        detect_alleles_for_record(
                            &view,
                            cigar_slice,
                            variants,
                            ref_win_slice,
                            ref_win_start,
                            contig_len_ref,
                            fallback_fasta,
                            overhang_usize,
                            scratch,
                            obs_tmp,
                        )?;
                    } else if let Some((norm, progs)) = no_ref_ref {
                        detect_alleles_no_ref(&view, cigar_slice, norm, progs, obs_tmp)?;
                    }

                    if obs_tmp.is_empty() {
                        return Ok(None);
                    }

                    let qname = String::from_utf8_lossy(view.qname_bytes()).into_owned();
                    let bx_tag = match aux.bx {
                        Some(b) => String::from_utf8_lossy(b).into_owned(),
                        None => String::new(),
                    };
                    let hp_tag = aux.hp.map(|v| v as i32).unwrap_or(-1);
                    let mut flags = 0u8;
                    if view.is_supplementary() {
                        flags |= 0x01;
                    }
                    if view.is_reverse() {
                        flags |= 0x02;
                    }
                    let obs: Vec<(u32, u8, u16)> = obs_tmp
                        .iter()
                        .map(|&(vi, a, q)| (vi as u32, a, q))
                        .collect();

                    Ok(Some(PerRecordExtracted {
                        qname,
                        mapq: view.mapq,
                        ref_start: view.pos,
                        ref_end,
                        flags,
                        bx_tag,
                        hp_tag,
                        ps_tag,
                        obs,
                    }))
                };

                batch_results.clear();
                if let Some(ref p) = pool {
                    if valid_n >= 16 {
                        let res: Result<Vec<Option<PerRecordExtracted>>, RealignError> = p
                            .install(|| {
                                (0..valid_n)
                                    .into_par_iter()
                                    .map_init(
                                        || (RealignScratch::new(), Vec::with_capacity(32)),
                                        |(scratch, obs_tmp), idx| {
                                            process_one(idx, scratch, obs_tmp)
                                        },
                                    )
                                    .collect()
                            });
                        batch_results = res?;
                    } else {
                        let mut scratch = RealignScratch::new();
                        let mut obs_tmp = Vec::with_capacity(32);
                        for idx in 0..valid_n {
                            batch_results.push(process_one(idx, &mut scratch, &mut obs_tmp)?);
                        }
                    }
                } else {
                    let mut scratch = RealignScratch::new();
                    let mut obs_tmp = Vec::with_capacity(32);
                    for idx in 0..valid_n {
                        batch_results.push(process_one(idx, &mut scratch, &mut obs_tmp)?);
                    }
                }

                // Append in exact BAM record order
                for item in batch_results.drain(..).flatten() {
                    if (item.flags & 0x01) != 0 {
                        out.n_supplementary += 1;
                    }
                    out.qnames.push(item.qname);
                    out.mapqs.push(item.mapq);
                    out.ref_starts.push(item.ref_start);
                    out.ref_ends.push(item.ref_end);
                    out.flags.push(item.flags);
                    out.bx_tags.push(item.bx_tag);
                    out.hp_tags.push(item.hp_tag);
                    out.ps_tags.push(item.ps_tag);
                    for (vi, a, q) in item.obs {
                        out.obs_var_indices.push(vi);
                        out.obs_alleles.push(a);
                        out.obs_qualities.push(q);
                    }
                    out.obs_offsets.push(out.obs_var_indices.len() as u32);
                }

                if hit_past_region {
                    break 'chunks;
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bam_io::NT16_LUT;

    fn pack_seq(seq: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; seq.len().div_ceil(2)];
        for (i, &b) in seq.iter().enumerate() {
            let code = NT16_LUT.iter().position(|&x| x == b).unwrap_or(15) as u8;
            if (i & 1) == 0 {
                out[i >> 1] |= code << 4;
            } else {
                out[i >> 1] |= code;
            }
        }
        out
    }

    fn make_record(pos: i32, cigar: &[u32], seq: &[u8], qual: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(&pos.to_le_bytes());
        body.push(2u8); // qname "r\0"
        body.push(60u8);
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&(cigar.len() as u16).to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&(seq.len() as i32).to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(b"r\0");
        for &c in cigar {
            body.extend_from_slice(&c.to_le_bytes());
        }
        body.extend_from_slice(&pack_seq(seq));
        body.extend_from_slice(qual);
        body
    }

    #[test]
    fn test_edit_distance_myers_matches_dp() {
        let mut scratch = RealignScratch::new();
        let mut dp_buf = Vec::new();
        let alphabet = b"ACGTN";
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let fixed_pairs: &[(&[u8], &[u8])] = &[
            (b"", b""),
            (b"", b"A"),
            (b"A", b"A"),
            (b"A", b"C"),
            (b"AB", b"BA"),
            (b"ANANAS", b"BANANA"),
            (b"SISSI", b"MISSISSIPPI"),
            (
                b"TGAGACACGCAACATGGGAAAGGCAAGGCACACAGGGGATAGG",
                b"AATTTATTTTATTGTGATTTTTTGGAGGTTTGGAAGCCACTAAGCTATACTGAGACACGCAACAGGGGAAAGGCAAGGCACA",
            ),
        ];
        for &(a, b) in fixed_pairs {
            let fast = edit_distance_exact(a, b, &mut scratch);
            let ref_d = edit_distance_dp(a, b, &mut dp_buf);
            assert_eq!(fast, ref_d, "mismatch on fixed pair");
        }

        for _ in 0..2000 {
            let la = (next_u64() % 80) as usize;
            let lb = (next_u64() % 80) as usize;
            let a: Vec<u8> = (0..la).map(|_| alphabet[(next_u64() % 5) as usize]).collect();
            let b: Vec<u8> = (0..lb).map(|_| alphabet[(next_u64() % 5) as usize]).collect();
            let fast = edit_distance_exact(&a, &b, &mut scratch);
            let ref_d = edit_distance_dp(&a, &b, &mut dp_buf);
            assert_eq!(fast, ref_d, "mismatch on len {la} vs {lb}");
        }
    }

    #[test]
    fn test_realign_snv_indel_and_read_end_truncation() {
        // Reference: 60 bp
        let ref_seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        // Variants:
        // 0: SNV at pos 15 (T -> G)
        // 1: DEL at pos 30 (GT -> G) right at read end (read covers pos 5..31, so right_ref_bases=1 < ref_len=2!)
        // 2: Multiallelic SNV at pos 20 (A -> C, G)
        let variants = vec![
            VariantSpec {
                pos: 15,
                ref_allele: b"T".to_vec(),
                alts: vec![b"G".to_vec()],
            },
            VariantSpec {
                pos: 20,
                ref_allele: b"A".to_vec(),
                alts: vec![b"C".to_vec(), b"G".to_vec()],
            },
            VariantSpec {
                pos: 30,
                ref_allele: b"GT".to_vec(),
                alts: vec![b"G".to_vec()],
            },
        ];

        // Read with 3S soft clip, 26M covering ref [5..31), with G at pos 15 (ALT) and G at pos 20 (ALT 2),
        // and ending at pos 30 so padded_ref and padded_alt at pos 30 both truncate to left_pad + "G" (tie -> None!).
        let mut q = b"NNN".to_vec();
        q.extend_from_slice(&ref_seq[5..31]);
        q[3 + (15 - 5)] = b'G';
        q[3 + (20 - 5)] = b'G';
        let cigar = [(3u32 << 4) | 4, (26u32 << 4) | 0];
        let qual = vec![30u8; q.len()];
        let raw = make_record(5, &cigar, &q, &qual);
        let view = BamRecordView::parse(&raw).unwrap();

        let mut scratch = RealignScratch::new();
        let mut out = Vec::new();
        detect_alleles_for_record(
            &view,
            &cigar,
            &variants,
            ref_seq,
            0,
            ref_seq.len(),
            None,
            10,
            &mut scratch,
            &mut out,
        )
        .unwrap();

        // Variant 0 -> allele 1 (qual 30); Variant 1 -> allele 2 (qual 30); Variant 2 -> tie (omitted!)
        assert_eq!(out, vec![(0, 1, 30), (1, 2, 30)]);
    }

    #[test]
    fn test_realign_deletion_cigar_and_tie_breaking() {
        let ref_seq = b"ACGTACGTACGTAAAAGGGGTTTTCCCCACGTACGTACGTACGTACGTACGT";
        // Variant at pos 12: AAAA -> A (3 bp deletion)
        let variants = vec![VariantSpec {
            pos: 12,
            ref_allele: b"AAAA".to_vec(),
            alts: vec![b"A".to_vec()],
        }];
        // Read carrying the deletion: ref[0..13] + ref[16..35]
        let mut q = Vec::new();
        q.extend_from_slice(&ref_seq[0..13]);
        q.extend_from_slice(&ref_seq[16..35]);
        let cigar = [(13u32 << 4) | 0, (3u32 << 4) | 2, (19u32 << 4) | 0];
        let qual = vec![30u8; q.len()];
        let raw = make_record(0, &cigar, &q, &qual);
        let view = BamRecordView::parse(&raw).unwrap();

        let mut scratch = RealignScratch::new();
        let mut out = Vec::new();
        detect_alleles_for_record(
            &view,
            &cigar,
            &variants,
            ref_seq,
            0,
            ref_seq.len(),
            None,
            10,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, vec![(0, 1, 30)]);

        // Tie test: SNV A -> C, query has T (dist 1 to both A and C -> None)
        let v_tie = vec![VariantSpec {
            pos: 12,
            ref_allele: b"A".to_vec(),
            alts: vec![b"C".to_vec()],
        }];
        let mut q_tie = ref_seq[0..30].to_vec();
        q_tie[12] = b'T';
        let c_tie = [(30u32 << 4) | 0];
        let raw_tie = make_record(0, &c_tie, &q_tie, &vec![30u8; 30]);
        let view_tie = BamRecordView::parse(&raw_tie).unwrap();
        detect_alleles_for_record(
            &view_tie,
            &c_tie,
            &v_tie,
            ref_seq,
            0,
            ref_seq.len(),
            None,
            10,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn test_real_bam_biallelic_and_multiallelic_fixtures() {
        let data_dir = format!("{}/../../tests/data", env!("CARGO_MANIFEST_DIR"));
        let fasta = format!("{data_dir}/alleledetection.fasta");

        // Variants from tests/data/alleledetection.biallelic.vcf (0-based positions)
        let bi_variants = vec![
            VariantSpec { pos: 102, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 105, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 108, ref_allele: b"A".to_vec(), alts: vec![b"AC".to_vec()] },
            VariantSpec { pos: 111, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 112, ref_allele: b"A".to_vec(), alts: vec![b"AC".to_vec()] },
            VariantSpec { pos: 113, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 114, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 117, ref_allele: b"A".to_vec(), alts: vec![b"ACCC".to_vec()] },
            VariantSpec { pos: 121, ref_allele: b"AC".to_vec(), alts: vec![b"A".to_vec()] },
            VariantSpec { pos: 123, ref_allele: b"AA".to_vec(), alts: vec![b"A".to_vec()] },
            VariantSpec { pos: 124, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 126, ref_allele: b"AC".to_vec(), alts: vec![b"A".to_vec()] },
            VariantSpec { pos: 128, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec()] },
            VariantSpec { pos: 202, ref_allele: b"A".to_vec(), alts: vec![b"CA".to_vec()] },
            VariantSpec { pos: 205, ref_allele: b"A".to_vec(), alts: vec![b"CC".to_vec()] },
            VariantSpec { pos: 208, ref_allele: b"AAA".to_vec(), alts: vec![b"CCC".to_vec()] },
        ];

        // Test alleledetection.biallelic.05.bam WITH reference (exact match to test_allele_dection_05)
        let bam05 = format!("{data_dir}/alleledetection.biallelic.05.bam");
        let extracted = extract_read_alleles_bam(
            &bam05, &fasta, "chrA", None, None, &bi_variants, 20, 10, false, false, 2,
        )
        .unwrap();
        let mut by_name: HashMap<String, Vec<(u32, u8)>> = HashMap::new();
        for i in 0..extracted.qnames.len() {
            let s = extracted.obs_offsets[i] as usize;
            let e = extracted.obs_offsets[i + 1] as usize;
            let pairs: Vec<(u32, u8)> = (s..e)
                .map(|k| (bi_variants[extracted.obs_var_indices[k] as usize].pos, extracted.obs_alleles[k]))
                .collect();
            by_name.insert(extracted.qnames[i].clone(), pairs);
        }
        assert_eq!(by_name["Read41"], vec![(202, 0), (205, 0)]);
        assert_eq!(by_name["Read42"], vec![(202, 1), (205, 0)]);
        assert_eq!(by_name["Read43"], vec![(202, 0), (205, 1)]);
        assert_eq!(by_name["Read44"], vec![(202, 0), (205, 0)]);
        assert_eq!(by_name["Read45"], vec![(202, 0), (205, 1)]);
        assert_eq!(by_name["Read46"], vec![(202, 0)]);
        assert_eq!(by_name["Read47"], vec![(208, 0)]);
        assert_eq!(by_name["Read48"], vec![(208, 0)]);
        assert_eq!(by_name["Read49"], vec![(208, 0)]);
        assert_eq!(by_name["Read50"], vec![(208, 1)]);

        // Also test alleledetection.biallelic.05.bam WITHOUT reference (`fasta_path = ""`)
        let extracted_noref = extract_read_alleles_bam(
            &bam05, "", "chrA", None, None, &bi_variants, 20, 10, false, false, 1,
        )
        .unwrap();
        let mut by_name_nr: HashMap<String, Vec<(u32, u8)>> = HashMap::new();
        for i in 0..extracted_noref.qnames.len() {
            let s = extracted_noref.obs_offsets[i] as usize;
            let e = extracted_noref.obs_offsets[i + 1] as usize;
            let pairs: Vec<(u32, u8)> = (s..e)
                .map(|k| (bi_variants[extracted_noref.obs_var_indices[k] as usize].pos, extracted_noref.obs_alleles[k]))
                .collect();
            by_name_nr.insert(extracted_noref.qnames[i].clone(), pairs);
        }
        assert!(!by_name_nr.contains_key("Read48"));
        assert!(!by_name_nr.contains_key("Read49"));
        assert_eq!(by_name_nr["Read50"], vec![(208, 1)]);

        // Test multiallelic fixture WITH reference (exact match to test_allele_dection_multi_02)
        let multi_variants = vec![
            VariantSpec { pos: 102, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec(), b"G".to_vec()] },
            VariantSpec { pos: 106, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec(), b"G".to_vec(), b"T".to_vec()] },
            VariantSpec { pos: 111, ref_allele: b"A".to_vec(), alts: vec![b"C".to_vec(), b"AC".to_vec()] },
            VariantSpec { pos: 115, ref_allele: b"A".to_vec(), alts: vec![b"AC".to_vec(), b"AAAC".to_vec()] },
        ];
        let bam_multi = format!("{data_dir}/alleledetection.multiallelic.01.bam");
        let extracted_m = extract_read_alleles_bam(
            &bam_multi, &fasta, "chrB", None, None, &multi_variants, 20, 10, false, false, 2,
        )
        .unwrap();
        let mut by_name_m: HashMap<String, Vec<(u32, u8)>> = HashMap::new();
        for i in 0..extracted_m.qnames.len() {
            let s = extracted_m.obs_offsets[i] as usize;
            let e = extracted_m.obs_offsets[i + 1] as usize;
            let pairs: Vec<(u32, u8)> = (s..e)
                .map(|k| (multi_variants[extracted_m.obs_var_indices[k] as usize].pos, extracted_m.obs_alleles[k]))
                .collect();
            by_name_m.insert(extracted_m.qnames[i].clone(), pairs);
        }
        assert_eq!(by_name_m["Read61"], vec![(102, 0), (106, 0)]);
        assert_eq!(by_name_m["Read62"], vec![(102, 1), (106, 0)]);
        assert_eq!(by_name_m["Read63"], vec![(102, 1), (106, 2)]);
        assert_eq!(by_name_m["Read64"], vec![(102, 2), (106, 3)]);
    }
}
