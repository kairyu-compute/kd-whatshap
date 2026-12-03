//! Pure-Rust BGZF + BAI/CSI indexed BAM I/O, parallel libdeflater block decompression,
//! BGZF block compression, zero-copy BAM record views, and optional ARM64 NEON sequence decoding.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;

use libdeflater::{CompressionLvl, Compressor, Crc, Decompressor};
use rayon::prelude::*;

#[cfg(all(target_arch = "aarch64", not(feature = "disable-neon")))]
use core::arch::aarch64::*;

pub const BAM_FPAIRED: u16 = 0x0001;
pub const BAM_FUNMAP: u16 = 0x0004;
pub const BAM_FREVERSE: u16 = 0x0010;
pub const BAM_FSECONDARY: u16 = 0x0100;
pub const BAM_FDUP: u16 = 0x0400;
pub const BAM_FSUPPLEMENTARY: u16 = 0x0800;

pub const NT16_LUT: [u8; 16] = *b"=ACMGRSVTWYHKDBN";

pub const MAX_BGZF_UNCOMPRESSED: usize = 65_536;
pub const BGZF_BLOCK_TARGET: usize = 65_280;
pub const BAM_READER_BUF_BYTES: usize = 4 * 1024 * 1024;
const CHUNK_COALESCE_GAP_BYTES: u64 = 262_144;

/// Standard 28-byte empty BGZF EOF marker required at the end of BAM files.
pub const BGZF_EOF_MARKER: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02,
    0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[derive(Debug, Clone)]
pub enum BamIoError {
    Io(String),
    Format(String),
    NotIndexed(String),
    ContigNotFound(String),
}

impl fmt::Display for BamIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BamIoError::Io(s) => write!(f, "{s}"),
            BamIoError::Format(s) => write!(f, "{s}"),
            BamIoError::NotIndexed(s) => write!(f, "{s}"),
            BamIoError::ContigNotFound(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for BamIoError {}

/// Build an optional scoped Rayon thread pool.
/// - `threads == 1`: returns `Ok(None)` so execution stays strictly single-threaded.
/// - `threads == 0`: uses `available_parallelism().clamp(1, 8)`.
/// - `threads >= 2`: builds a pool with exact `threads` workers.
pub fn build_rayon_pool(threads: usize) -> Result<Option<rayon::ThreadPool>, BamIoError> {
    let n = if threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 8)
    } else {
        threads
    };
    if n <= 1 {
        return Ok(None);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map_err(|e| BamIoError::Io(format!("Failed to create thread pool ({n}): {e}")))?;
    Ok(Some(pool))
}

/// Parsed BAM header including raw SAM text, binary reference dictionary, `@RG` sample mapping,
/// coordinate-sort status, and the virtual offset of the first alignment record.
#[derive(Debug, Clone)]
pub struct BamHeader {
    pub header_text: Vec<u8>,
    pub refs: Vec<(String, u32)>,
    pub is_coordinate_sorted: bool,
    pub sample_to_rgs: HashMap<String, HashSet<Vec<u8>>>,
    pub first_record_vpos: Option<u64>,
}

impl BamHeader {
    pub fn tid_of(&self, chrom: &str) -> Option<i32> {
        self.refs
            .iter()
            .position(|(name, _)| name == chrom)
            .map(|i| i as i32)
    }

    pub fn contig_len(&self, tid: usize) -> Option<u32> {
        self.refs.get(tid).map(|(_, len)| *len)
    }

    pub fn existing_pg_ids(&self) -> HashSet<String> {
        let mut ids = HashSet::new();
        for line in self.header_text.split(|&b| b == b'\n') {
            let line = strip_cr(line);
            if !line.starts_with(b"@PG\t") {
                continue;
            }
            for field in line[4..].split(|&b| b == b'\t') {
                if let Some(id) = field.strip_prefix(b"ID:") {
                    ids.insert(String::from_utf8_lossy(id).into_owned());
                    break;
                }
            }
        }
        ids
    }
}

#[inline]
fn strip_cr(line: &[u8]) -> &[u8] {
    if line.ends_with(b"\r") {
        &line[..line.len() - 1]
    } else {
        line
    }
}

fn parse_sam_header_metadata(
    header_text: &[u8],
) -> (bool, HashMap<String, HashSet<Vec<u8>>>) {
    let mut is_coordinate_sorted = false;
    let mut sample_to_rgs: HashMap<String, HashSet<Vec<u8>>> = HashMap::new();

    for raw_line in header_text.split(|&b| b == b'\n') {
        let line = strip_cr(raw_line);
        if line.starts_with(b"@HD\t") {
            for field in line[4..].split(|&b| b == b'\t') {
                if field == b"SO:coordinate" {
                    is_coordinate_sorted = true;
                }
            }
        } else if line.starts_with(b"@RG\t") {
            let mut rg_id: Option<&[u8]> = None;
            let mut rg_sm: Option<&[u8]> = None;
            for field in line[4..].split(|&b| b == b'\t') {
                if let Some(v) = field.strip_prefix(b"ID:") {
                    rg_id = Some(v);
                } else if let Some(v) = field.strip_prefix(b"SM:") {
                    rg_sm = Some(v);
                }
            }
            if let (Some(id), Some(sm)) = (rg_id, rg_sm) {
                let sm_str = String::from_utf8_lossy(sm).into_owned();
                sample_to_rgs.entry(sm_str).or_default().insert(id.to_vec());
            }
        }
    }

    (is_coordinate_sorted, sample_to_rgs)
}

/// Encode uncompressed BAM header bytes (`BAM\x01`, `l_text`, SAM header text, `n_ref`, refs).
pub fn encode_bam_header_bytes(header_text: &[u8], refs: &[(String, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + header_text.len() + refs.len() * 24);
    out.extend_from_slice(b"BAM\x01");
    out.extend_from_slice(&(header_text.len() as u32).to_le_bytes());
    out.extend_from_slice(header_text);
    out.extend_from_slice(&(refs.len() as u32).to_le_bytes());
    for (name, len) in refs {
        let nb = name.as_bytes();
        out.extend_from_slice(&((nb.len() + 1) as u32).to_le_bytes());
        out.extend_from_slice(nb);
        out.push(0);
        out.extend_from_slice(&len.to_le_bytes());
    }
    out
}

/// Compress uncompressed bytes into one or more valid BGZF blocks (each <= 65,280 raw bytes)
/// and append them to `out`.
pub fn compress_bgzf_bytes(
    comp: &mut Compressor,
    raw: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), BamIoError> {
    if raw.is_empty() {
        out.extend_from_slice(&BGZF_EOF_MARKER);
        return Ok(());
    }
    let mut scratch = Vec::new();
    for chunk in raw.chunks(BGZF_BLOCK_TARGET) {
        compress_single_bgzf_block(comp, chunk, &mut scratch, out)?;
    }
    Ok(())
}

/// Compress a single BGZF block (`raw.len() <= BGZF_BLOCK_TARGET`) and append it to `out`.
pub fn compress_single_bgzf_block(
    comp: &mut Compressor,
    raw: &[u8],
    deflate_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), BamIoError> {
    if raw.len() > BGZF_BLOCK_TARGET {
        return Err(BamIoError::Format(format!(
            "BGZF input block too large: {} > {}",
            raw.len(),
            BGZF_BLOCK_TARGET
        )));
    }
    if raw.is_empty() {
        out.extend_from_slice(&BGZF_EOF_MARKER);
        return Ok(());
    }

    let max_bound = comp.deflate_compress_bound(raw.len()).max(64);
    if deflate_scratch.len() < max_bound {
        deflate_scratch.resize(max_bound, 0);
    }
    let cdata_len = comp
        .deflate_compress(raw, deflate_scratch.as_mut_slice())
        .map_err(|e| BamIoError::Io(format!("BGZF deflate error: {e:?}")))?;

    let bsize = 18usize + cdata_len + 8usize;
    if bsize > MAX_BGZF_UNCOMPRESSED {
        return Err(BamIoError::Format(format!(
            "BGZF compressed block exceeds 65536 bytes: {bsize}"
        )));
    }

    let mut crc = Crc::new();
    crc.update(raw);
    let crc32 = crc.sum();
    let isize_val = raw.len() as u32;
    let bsize_m1 = (bsize - 1) as u16;

    let hdr: [u8; 18] = [
        0x1f,
        0x8b,
        0x08,
        0x04,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0xff,
        0x06,
        0x00,
        b'B',
        b'C',
        0x02,
        0x00,
        (bsize_m1 & 0xFF) as u8,
        (bsize_m1 >> 8) as u8,
    ];
    out.reserve(bsize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&deflate_scratch[..cdata_len]);
    out.extend_from_slice(&crc32.to_le_bytes());
    out.extend_from_slice(&isize_val.to_le_bytes());
    Ok(())
}

/// Create a `libdeflater::Compressor` at the requested level (default 4..=6 balanced for BGZF).
pub fn new_bgzf_compressor(level: i32) -> Compressor {
    let lvl = CompressionLvl::new(level).unwrap_or_else(|_| CompressionLvl::default());
    Compressor::new(lvl)
}

/// Per-reference bin entry for native BAI/CSI index.
#[derive(Debug, Clone)]
struct IndexRef {
    bins: HashMap<u32, (u64, Vec<(u64, u64)>)>,
    linear: Vec<u64>,
}

/// Loaded BAI or CSI index for random-access BAM contig/region queries (zero external crates).
#[derive(Debug, Clone)]
pub struct BamIndex {
    min_shift: u32,
    depth: u32,
    is_csi: bool,
    refs: Vec<IndexRef>,
}

impl BamIndex {
    /// Return whether the index has at least one mapped chunk on `tid`.
    pub fn has_contig_chunks(&self, tid: usize) -> bool {
        let Some(r) = self.refs.get(tid) else {
            return false;
        };
        let pseudo = Self::pseudo_bin_id(self.depth);
        r.bins
            .iter()
            .any(|(&bin_id, (_, chunks))| bin_id != pseudo && !chunks.is_empty())
    }

    #[inline]
    fn pseudo_bin_id(depth: u32) -> u32 {
        (((1u64 << (3 * (depth + 1))) - 1) / 7) as u32 + 1
    }

    /// Query coalesced `(start_coff, start_uoff, end_vpos)` chunks overlapping `[start_0based, end_0based)`.
    /// If `end_0based` is `None`, queries the entire contig starting from `start_0based`.
    pub fn query_chunks(
        &self,
        tid: usize,
        start_0based: u32,
        end_0based: Option<u32>,
        contig_len: u32,
    ) -> Result<Vec<(u64, u16, u64)>, BamIoError> {
        let Some(ref_idx) = self.refs.get(tid) else {
            return Ok(Vec::new());
        };
        let pseudo = Self::pseudo_bin_id(self.depth);

        if start_0based == 0 && end_0based.is_none() {
            let mut raw = Vec::new();
            for (&bin_id, (_, chunks)) in &ref_idx.bins {
                if bin_id != pseudo {
                    raw.extend_from_slice(chunks);
                }
            }
            return Ok(coalesce_chunks(raw));
        }

        let shift = self.min_shift.saturating_add(3 * self.depth);
        let max_coord: u32 = if shift >= 32 {
            u32::MAX
        } else {
            (1u64 << shift) as u32
        };
        let stop = end_0based
            .unwrap_or(contig_len)
            .min(contig_len)
            .min(max_coord);
        if stop == 0 || start_0based >= stop {
            return Ok(Vec::new());
        }
        let beg = start_0based as u64;
        let end = (stop as u64) - 1;

        let min_off = if self.is_csi {
            // Find loffset from deepest bin containing `beg`, walking up if absent.
            let mut off = 0u64;
            for l in (0..=self.depth).rev() {
                let t = ((1u64 << (3 * l)) - 1) / 7;
                let s = self.min_shift + 3 * (self.depth - l);
                let b = (t + (beg >> s)) as u32;
                if let Some(&(loff, _)) = ref_idx.bins.get(&b) {
                    if loff > 0 {
                        off = loff;
                        break;
                    }
                }
            }
            off
        } else {
            let lin_idx = (beg >> self.min_shift) as usize;
            if lin_idx < ref_idx.linear.len() {
                ref_idx.linear[lin_idx]
            } else {
                0
            }
        };

        let mut raw = Vec::new();
        for l in 0..=self.depth {
            let t = ((1u64 << (3 * l)) - 1) / 7;
            let s = self.min_shift + 3 * (self.depth - l);
            let b_start = (t + (beg >> s)) as u32;
            let b_end = (t + (end >> s)) as u32;
            for b in b_start..=b_end {
                if let Some((_, chunks)) = ref_idx.bins.get(&b) {
                    for &(cbeg, cend) in chunks {
                        if min_off == 0 || cend > min_off {
                            raw.push((cbeg, cend));
                        }
                    }
                }
            }
        }
        Ok(coalesce_chunks(raw))
    }

    pub fn contig_chunks(
        &self,
        tid: usize,
        contig_len: u32,
    ) -> Result<Vec<(u64, u16, u64)>, BamIoError> {
        self.query_chunks(tid, 0, None, contig_len)
    }
}

fn read_u32_le(data: &[u8], p: &mut usize) -> Result<u32, BamIoError> {
    if *p + 4 > data.len() {
        return Err(BamIoError::Format("Truncated index file (u32)".to_string()));
    }
    let v = u32::from_le_bytes([data[*p], data[*p + 1], data[*p + 2], data[*p + 3]]);
    *p += 4;
    Ok(v)
}

fn read_u64_le(data: &[u8], p: &mut usize) -> Result<u64, BamIoError> {
    if *p + 8 > data.len() {
        return Err(BamIoError::Format("Truncated index file (u64)".to_string()));
    }
    let v = u64::from_le_bytes([
        data[*p],
        data[*p + 1],
        data[*p + 2],
        data[*p + 3],
        data[*p + 4],
        data[*p + 5],
        data[*p + 6],
        data[*p + 7],
    ]);
    *p += 8;
    Ok(v)
}

fn parse_bai_bytes(data: &[u8]) -> Result<BamIndex, BamIoError> {
    if data.len() < 8 || &data[0..4] != b"BAI\x01" {
        return Err(BamIoError::Format(
            "Invalid BAI magic (expected BAI\\x01)".to_string(),
        ));
    }
    let mut p = 4usize;
    let n_ref = read_u32_le(data, &mut p)? as usize;
    let mut refs = Vec::with_capacity(n_ref);
    for _ in 0..n_ref {
        let n_bin = read_u32_le(data, &mut p)? as usize;
        let mut bins = HashMap::with_capacity(n_bin);
        for _ in 0..n_bin {
            let bin_id = read_u32_le(data, &mut p)?;
            let n_chunk = read_u32_le(data, &mut p)? as usize;
            let mut chunks = Vec::with_capacity(n_chunk);
            for _ in 0..n_chunk {
                let beg = read_u64_le(data, &mut p)?;
                let end = read_u64_le(data, &mut p)?;
                chunks.push((beg, end));
            }
            bins.insert(bin_id, (0u64, chunks));
        }
        let n_intv = read_u32_le(data, &mut p)? as usize;
        let mut linear = Vec::with_capacity(n_intv);
        for _ in 0..n_intv {
            linear.push(read_u64_le(data, &mut p)?);
        }
        refs.push(IndexRef { bins, linear });
    }
    Ok(BamIndex {
        min_shift: 14,
        depth: 5,
        is_csi: false,
        refs,
    })
}

fn parse_csi_bytes(raw_file_bytes: &[u8]) -> Result<BamIndex, BamIoError> {
    let data = if raw_file_bytes.len() >= 4 && &raw_file_bytes[0..4] == b"CSI\x01" {
        raw_file_bytes.to_vec()
    } else {
        // CSI files are BGZF-compressed
        let mut cursor = std::io::Cursor::new(raw_file_bytes);
        let mut stream = BgzfStream::new(&mut cursor, 0, 0, None, 1, None)?;
        let mut inflated = Vec::new();
        let mut buf = [0u8; 32 * 1024];
        loop {
            if !stream.advance_to_data(true)? {
                break;
            }
            let src = &stream.blocks[stream.blk_idx].data[stream.uoff..];
            let take = src.len().min(buf.len());
            buf[..take].copy_from_slice(&src[..take]);
            stream.uoff += take;
            inflated.extend_from_slice(&buf[..take]);
        }
        inflated
    };

    if data.len() < 20 || &data[0..4] != b"CSI\x01" {
        return Err(BamIoError::Format(
            "Invalid CSI magic (expected CSI\\x01)".to_string(),
        ));
    }
    let mut p = 4usize;
    let min_shift = read_u32_le(&data, &mut p)?;
    let depth = read_u32_le(&data, &mut p)?;
    let l_aux = read_u32_le(&data, &mut p)? as usize;
    if p + l_aux > data.len() {
        return Err(BamIoError::Format("Truncated CSI aux header".to_string()));
    }
    p += l_aux;
    let n_ref = read_u32_le(&data, &mut p)? as usize;
    let mut refs = Vec::with_capacity(n_ref);
    for _ in 0..n_ref {
        let n_bin = read_u32_le(&data, &mut p)? as usize;
        let mut bins = HashMap::with_capacity(n_bin);
        for _ in 0..n_bin {
            let bin_id = read_u32_le(&data, &mut p)?;
            let loffset = read_u64_le(&data, &mut p)?;
            let n_chunk = read_u32_le(&data, &mut p)? as usize;
            let mut chunks = Vec::with_capacity(n_chunk);
            for _ in 0..n_chunk {
                let beg = read_u64_le(&data, &mut p)?;
                let end = read_u64_le(&data, &mut p)?;
                chunks.push((beg, end));
            }
            bins.insert(bin_id, (loffset, chunks));
        }
        refs.push(IndexRef {
            bins,
            linear: Vec::new(),
        });
    }
    Ok(BamIndex {
        min_shift,
        depth,
        is_csi: true,
        refs,
    })
}

pub fn load_bam_index(bam_path: &str) -> Result<BamIndex, BamIoError> {
    let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(4);
    candidates.push((PathBuf::from(format!("{bam_path}.bai")), true));
    if let Some(stem) = bam_path.strip_suffix(".bam") {
        candidates.push((PathBuf::from(format!("{stem}.bai")), true));
    }
    candidates.push((PathBuf::from(format!("{bam_path}.csi")), false));
    if let Some(stem) = bam_path.strip_suffix(".bam") {
        candidates.push((PathBuf::from(format!("{stem}.csi")), false));
    }

    for (path, is_bai) in candidates {
        if path.exists() {
            let bytes = std::fs::read(&path)
                .map_err(|e| BamIoError::Io(format!("Failed to read index {:?}: {e}", path)))?;
            if is_bai {
                return parse_bai_bytes(&bytes);
            } else {
                return parse_csi_bytes(&bytes);
            }
        }
    }

    Err(BamIoError::NotIndexed(format!(
        "No .bai or .csi index found for BAM '{bam_path}'"
    )))
}

fn coalesce_chunks(mut chunks: Vec<(u64, u64)>) -> Vec<(u64, u16, u64)> {
    if chunks.is_empty() {
        return Vec::new();
    }
    chunks.sort_unstable_by_key(|&(s, _)| s);
    let mut out: Vec<(u64, u16, u64)> = Vec::with_capacity(chunks.len());
    for (s_vpos, e_vpos) in chunks {
        if e_vpos <= s_vpos {
            continue;
        }
        let s_coff = s_vpos >> 16;
        let s_uoff = (s_vpos & 0xFFFF) as u16;
        if let Some(last) = out.last_mut() {
            let last_end_coff = last.2 >> 16;
            if s_vpos <= last.2 || s_coff <= last_end_coff.saturating_add(CHUNK_COALESCE_GAP_BYTES)
            {
                if e_vpos > last.2 {
                    last.2 = e_vpos;
                }
                continue;
            }
        }
        out.push((s_coff, s_uoff, e_vpos));
    }
    out
}

struct RawBgzfBlock {
    coff: u64,
    comp_start: usize,
    comp_end: usize,
    isize_hint: usize,
}

fn read_exact_or_eof<R: Read>(file: &mut R, buf: &mut [u8]) -> Result<usize, BamIoError> {
    let mut total = 0usize;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => return Ok(total),
            Ok(k) => total += k,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(BamIoError::Io(format!("I/O read error: {e}"))),
        }
    }
    Ok(total)
}

fn read_raw_bgzf_block<R: Read>(
    file: &mut R,
    file_pos: &mut u64,
    comp_buf: &mut Vec<u8>,
) -> Result<Option<RawBgzfBlock>, BamIoError> {
    let coff = *file_pos;
    let mut hdr = [0u8; 18];
    let n = read_exact_or_eof(file, &mut hdr)?;
    if n == 0 {
        return Ok(None);
    }
    if n < 18 {
        return Err(BamIoError::Format(format!(
            "Truncated BGZF block header at offset {coff}"
        )));
    }
    if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 || (hdr[3] & 0x04) == 0 {
        return Err(BamIoError::Format(format!(
            "Invalid BGZF magic at offset {coff}: {:02x} {:02x} {:02x} {:02x}",
            hdr[0], hdr[1], hdr[2], hdr[3]
        )));
    }
    let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
    let comp_start = comp_buf.len();
    comp_buf.extend_from_slice(&hdr);

    let bsize: usize;
    let already_read: usize;
    if xlen == 6 && hdr[12] == b'B' && hdr[13] == b'C' && hdr[14] == 2 && hdr[15] == 0 {
        bsize = (u16::from_le_bytes([hdr[16], hdr[17]]) as usize) + 1;
        already_read = 18;
    } else {
        let extra_end = 12 + xlen;
        if extra_end > 18 {
            let need = extra_end - 18;
            let cur = comp_buf.len();
            comp_buf.resize(cur + need, 0);
            file.read_exact(&mut comp_buf[cur..cur + need])
                .map_err(|e| BamIoError::Io(format!("Failed to read BGZF extra header: {e}")))?;
            already_read = extra_end;
        } else {
            already_read = 18;
        }
        let mut found_bsize = None;
        let mut p = 12usize;
        let extra_slice = &comp_buf[comp_start..comp_start + extra_end];
        while p + 4 <= extra_end {
            let si1 = extra_slice[p];
            let si2 = extra_slice[p + 1];
            let slen = u16::from_le_bytes([extra_slice[p + 2], extra_slice[p + 3]]) as usize;
            if si1 == b'B' && si2 == b'C' && slen == 2 && p + 6 <= extra_end {
                found_bsize =
                    Some((u16::from_le_bytes([extra_slice[p + 4], extra_slice[p + 5]]) as usize) + 1);
                break;
            }
            p += 4 + slen;
        }
        bsize = found_bsize.ok_or_else(|| {
            BamIoError::Format(format!("Missing BGZF BC subfield at offset {coff}"))
        })?;
    }

    if bsize < already_read || bsize < 26 {
        return Err(BamIoError::Format(format!(
            "Invalid BGZF BSIZE {bsize} at offset {coff}"
        )));
    }
    let rem = bsize - already_read;
    let cur = comp_buf.len();
    comp_buf.resize(cur + rem, 0);
    file.read_exact(&mut comp_buf[cur..cur + rem]).map_err(|e| {
        BamIoError::Io(format!(
            "Failed to read BGZF block payload at offset {coff}: {e}"
        ))
    })?;

    let comp_end = comp_start + bsize;
    let isize_hint = u32::from_le_bytes([
        comp_buf[comp_end - 4],
        comp_buf[comp_end - 3],
        comp_buf[comp_end - 2],
        comp_buf[comp_end - 1],
    ]) as usize;

    *file_pos += bsize as u64;
    Ok(Some(RawBgzfBlock {
        coff,
        comp_start,
        comp_end,
        isize_hint,
    }))
}

fn decompress_one_block(
    decomp: &mut Decompressor,
    comp: &[u8],
    isize_hint: usize,
    out: &mut Vec<u8>,
) -> Result<(), BamIoError> {
    if isize_hint == 0 {
        let mut dummy = [0u8; 8];
        let actual = decomp
            .gzip_decompress(comp, &mut dummy)
            .map_err(|e| BamIoError::Format(format!("BGZF inflate error: {e:?}")))?;
        out.clear();
        if actual > 0 {
            out.extend_from_slice(&dummy[..actual]);
        }
        return Ok(());
    }
    let cap = isize_hint.max(MAX_BGZF_UNCOMPRESSED);
    out.resize(cap, 0);
    let actual = decomp
        .gzip_decompress(comp, out.as_mut_slice())
        .map_err(|e| BamIoError::Format(format!("BGZF inflate error: {e:?}")))?;
    out.truncate(actual);
    Ok(())
}

struct DecompBlock {
    coff: u64,
    data: Vec<u8>,
}

/// Contiguous batch of raw BAM record bodies (excluding the 4-byte `block_size` prefix).
#[derive(Debug, Default)]
pub struct RawRecordBatch {
    pub data: Vec<u8>,
    pub offsets: Vec<usize>,
}

impl RawRecordBatch {
    pub fn new() -> Self {
        Self {
            data: Vec::with_capacity(2 * 1024 * 1024),
            offsets: vec![0],
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.data.clear();
        self.offsets.clear();
        self.offsets.push(0);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> &[u8] {
        &self.data[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    pub fn push_slice(&mut self, body: &[u8]) {
        self.data.extend_from_slice(body);
        self.offsets.push(self.data.len());
    }
}

/// Parallel `libdeflater` + `rayon` BGZF stream over any seekable byte reader.
pub struct BgzfStream<'a, R: Read + Seek> {
    file: &'a mut R,
    file_pos: u64,
    end_coff: u64,
    end_uoff: u16,
    bounded: bool,
    batch_size: usize,
    pool: Option<&'a rayon::ThreadPool>,
    single_decomp: Decompressor,
    comp_buf: Vec<u8>,
    raw_meta: Vec<RawBgzfBlock>,
    blocks: Vec<DecompBlock>,
    blk_idx: usize,
    uoff: usize,
    eof: bool,
}

impl<'a, R: Read + Seek> BgzfStream<'a, R> {
    pub fn new(
        file: &'a mut R,
        start_coff: u64,
        start_uoff: u16,
        end_vpos: Option<u64>,
        bgzf_threads: usize,
        pool: Option<&'a rayon::ThreadPool>,
    ) -> Result<Self, BamIoError> {
        file.seek(SeekFrom::Start(start_coff))
            .map_err(|e| BamIoError::Io(format!("BAM seek to {start_coff} failed: {e}")))?;
        let (bounded, end_coff, end_uoff) = match end_vpos {
            Some(ev) => (true, ev >> 16, (ev & 0xFFFF) as u16),
            None => (false, u64::MAX, 0),
        };
        let eff_threads = match pool {
            Some(p) => {
                if bgzf_threads == 0 {
                    p.current_num_threads()
                } else {
                    bgzf_threads
                }
            }
            None => 1,
        };
        let batch_size = if eff_threads > 1 && pool.is_some() {
            (eff_threads * 16).clamp(16, 128)
        } else {
            1
        };
        let mut s = Self {
            file,
            file_pos: start_coff,
            end_coff,
            end_uoff,
            bounded,
            batch_size,
            pool,
            single_decomp: Decompressor::new(),
            comp_buf: Vec::with_capacity(batch_size * 32 * 1024),
            raw_meta: Vec::with_capacity(batch_size),
            blocks: Vec::with_capacity(batch_size),
            blk_idx: 0,
            uoff: 0,
            eof: false,
        };
        if start_uoff > 0 {
            s.fetch_batch(true)?;
            if s.blocks.is_empty() || (start_uoff as usize) > s.blocks[0].data.len() {
                return Err(BamIoError::Format(format!(
                    "Invalid BAM virtual offset ({start_coff}, {start_uoff})"
                )));
            }
            s.uoff = start_uoff as usize;
        }
        Ok(s)
    }

    pub fn new_at_vpos(
        file: &'a mut R,
        start_vpos: u64,
        end_vpos: Option<u64>,
        bgzf_threads: usize,
        pool: Option<&'a rayon::ThreadPool>,
    ) -> Result<Self, BamIoError> {
        let start_coff = start_vpos >> 16;
        let start_uoff = (start_vpos & 0xFFFF) as u16;
        Self::new(file, start_coff, start_uoff, end_vpos, bgzf_threads, pool)
    }

    fn fetch_batch(&mut self, allow_past_end: bool) -> Result<(), BamIoError> {
        self.comp_buf.clear();
        self.raw_meta.clear();
        self.blk_idx = 0;
        self.uoff = 0;

        let target_n = if allow_past_end && self.bounded && self.file_pos > self.end_coff {
            1usize
        } else {
            self.batch_size
        };

        while self.raw_meta.len() < target_n {
            if !allow_past_end && self.bounded {
                if self.file_pos > self.end_coff
                    || (self.file_pos == self.end_coff && self.end_uoff == 0)
                {
                    break;
                }
            }
            match read_raw_bgzf_block(self.file, &mut self.file_pos, &mut self.comp_buf)? {
                Some(meta) => {
                    let is_empty_eof = meta.isize_hint == 0;
                    self.raw_meta.push(meta);
                    if is_empty_eof {
                        if self.raw_meta.len() == 1 {
                            continue;
                        }
                        break;
                    }
                }
                None => {
                    self.eof = true;
                    break;
                }
            }
        }

        let n_blocks = self.raw_meta.len();
        if n_blocks == 0 {
            self.blocks.clear();
            return Ok(());
        }

        while self.blocks.len() < n_blocks {
            self.blocks.push(DecompBlock {
                coff: 0,
                data: Vec::with_capacity(MAX_BGZF_UNCOMPRESSED),
            });
        }
        self.blocks.truncate(n_blocks);

        if n_blocks == 1 || self.pool.is_none() {
            for (i, meta) in self.raw_meta.iter().enumerate() {
                let comp = &self.comp_buf[meta.comp_start..meta.comp_end];
                self.blocks[i].coff = meta.coff;
                decompress_one_block(
                    &mut self.single_decomp,
                    comp,
                    meta.isize_hint,
                    &mut self.blocks[i].data,
                )?;
            }
        } else {
            let pool = self.pool.unwrap();
            let comp_buf = &self.comp_buf;
            let raw_meta = &self.raw_meta;
            let blocks = &mut self.blocks;
            let res: Result<(), BamIoError> = pool.install(|| {
                blocks
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each_init(Decompressor::new, |decomp, (i, blk)| {
                        let meta = &raw_meta[i];
                        blk.coff = meta.coff;
                        decompress_one_block(
                            decomp,
                            &comp_buf[meta.comp_start..meta.comp_end],
                            meta.isize_hint,
                            &mut blk.data,
                        )
                    })
            });
            res?;
        }
        Ok(())
    }

    #[inline]
    fn advance_to_data(&mut self, allow_past_end: bool) -> Result<bool, BamIoError> {
        loop {
            while self.blk_idx < self.blocks.len()
                && self.uoff >= self.blocks[self.blk_idx].data.len()
            {
                self.blk_idx += 1;
                self.uoff = 0;
            }
            if self.blk_idx < self.blocks.len() {
                return Ok(true);
            }
            if self.eof {
                return Ok(false);
            }
            self.fetch_batch(allow_past_end)?;
            if self.blocks.is_empty() {
                return Ok(false);
            }
        }
    }

    #[inline]
    pub fn current_vpos(&mut self) -> Result<Option<u64>, BamIoError> {
        if !self.advance_to_data(false)? {
            return Ok(None);
        }
        let blk = &self.blocks[self.blk_idx];
        Ok(Some((blk.coff << 16) | (self.uoff as u64)))
    }

    #[inline]
    pub fn read_exact_bytes(
        &mut self,
        dst: &mut [u8],
        allow_past_end: bool,
    ) -> Result<bool, BamIoError> {
        let mut filled = 0usize;
        while filled < dst.len() {
            if !self.advance_to_data(allow_past_end)? {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(BamIoError::Format(
                    "Unexpected EOF inside BAM record".to_string(),
                ));
            }
            let src = &self.blocks[self.blk_idx].data[self.uoff..];
            let take = src.len().min(dst.len() - filled);
            dst[filled..filled + take].copy_from_slice(&src[..take]);
            self.uoff += take;
            filled += take;
        }
        Ok(true)
    }

    /// Read next BAM record body (without 4-byte `block_size`) into `rec_buf`.
    #[inline]
    pub fn read_record_into(
        &mut self,
        end_vpos: u64,
        rec_buf: &mut Vec<u8>,
    ) -> Result<bool, BamIoError> {
        let Some(vpos) = self.current_vpos()? else {
            return Ok(false);
        };
        if vpos >= end_vpos {
            return Ok(false);
        }

        let blk_data = &self.blocks[self.blk_idx].data;
        let rem = blk_data.len() - self.uoff;
        if rem >= 4 {
            let bsz = u32::from_le_bytes([
                blk_data[self.uoff],
                blk_data[self.uoff + 1],
                blk_data[self.uoff + 2],
                blk_data[self.uoff + 3],
            ]) as usize;
            if rem >= 4 + bsz {
                rec_buf.clear();
                rec_buf.extend_from_slice(&blk_data[self.uoff + 4..self.uoff + 4 + bsz]);
                self.uoff += 4 + bsz;
                return Ok(true);
            }
        }

        let mut sz_bytes = [0u8; 4];
        if !self.read_exact_bytes(&mut sz_bytes, true)? {
            return Ok(false);
        }
        let bsz = u32::from_le_bytes(sz_bytes) as usize;
        rec_buf.resize(bsz, 0);
        if !self.read_exact_bytes(rec_buf.as_mut_slice(), true)? {
            return Err(BamIoError::Format(
                "Truncated BAM record body".to_string(),
            ));
        }
        Ok(true)
    }

    /// Read next BAM record body into `rec_buf` with no end virtual offset bound.
    #[inline]
    pub fn read_record_unbounded(&mut self, rec_buf: &mut Vec<u8>) -> Result<bool, BamIoError> {
        self.read_record_into(u64::MAX, rec_buf)
    }

    /// Fill `batch` with up to `max_records` (or `max_bytes`) raw BAM record bodies up to `end_vpos`.
    /// Clears `batch` first and returns the number of records read.
    pub fn read_records_batch(
        &mut self,
        end_vpos: u64,
        max_records: usize,
        max_bytes: usize,
        batch: &mut RawRecordBatch,
    ) -> Result<usize, BamIoError> {
        batch.clear();
        let mut count = 0usize;
        while count < max_records && (count == 0 || batch.data.len() < max_bytes) {
            let Some(vpos) = self.current_vpos()? else {
                break;
            };
            if vpos >= end_vpos {
                break;
            }
            let blk_data = &self.blocks[self.blk_idx].data;
            let rem = blk_data.len() - self.uoff;
            if rem >= 4 {
                let bsz = u32::from_le_bytes([
                    blk_data[self.uoff],
                    blk_data[self.uoff + 1],
                    blk_data[self.uoff + 2],
                    blk_data[self.uoff + 3],
                ]) as usize;
                if rem >= 4 + bsz {
                    batch.push_slice(&blk_data[self.uoff + 4..self.uoff + 4 + bsz]);
                    self.uoff += 4 + bsz;
                    count += 1;
                    continue;
                }
            }

            let mut sz_bytes = [0u8; 4];
            if !self.read_exact_bytes(&mut sz_bytes, true)? {
                break;
            }
            let bsz = u32::from_le_bytes(sz_bytes) as usize;
            let start = batch.data.len();
            batch.data.resize(start + bsz, 0);
            if !self.read_exact_bytes(&mut batch.data[start..start + bsz], true)? {
                return Err(BamIoError::Format(
                    "Truncated BAM record body".to_string(),
                ));
            }
            batch.offsets.push(start + bsz);
            count += 1;
        }
        Ok(count)
    }
}

/// Read and parse a BAM header from a seekable reader starting at offset 0.
pub fn read_bam_header<R: Read + Seek>(file: &mut R) -> Result<BamHeader, BamIoError> {
    let mut stream = BgzfStream::new(file, 0, 0, None, 1, None)?;
    let mut magic = [0u8; 4];
    if !stream.read_exact_bytes(&mut magic, true)? || &magic != b"BAM\x01" {
        return Err(BamIoError::Format(
            "Input file is not a valid BAM file (missing BAM\\x01 magic)".to_string(),
        ));
    }
    let mut u32_buf = [0u8; 4];
    if !stream.read_exact_bytes(&mut u32_buf, true)? {
        return Err(BamIoError::Format(
            "Truncated BAM header l_text".to_string(),
        ));
    }
    let l_text = u32::from_le_bytes(u32_buf) as usize;
    let mut header_text = vec![0u8; l_text];
    if l_text > 0 && !stream.read_exact_bytes(&mut header_text, true)? {
        return Err(BamIoError::Format("Truncated BAM header text".to_string()));
    }
    while header_text.last() == Some(&0) {
        header_text.pop();
    }

    if !stream.read_exact_bytes(&mut u32_buf, true)? {
        return Err(BamIoError::Format("Truncated BAM header n_ref".to_string()));
    }
    let n_ref = u32::from_le_bytes(u32_buf) as usize;
    let mut refs = Vec::with_capacity(n_ref);
    let mut name_buf = Vec::new();
    for _ in 0..n_ref {
        if !stream.read_exact_bytes(&mut u32_buf, true)? {
            return Err(BamIoError::Format(
                "Truncated BAM reference l_name".to_string(),
            ));
        }
        let l_name = u32::from_le_bytes(u32_buf) as usize;
        name_buf.resize(l_name, 0);
        if !stream.read_exact_bytes(&mut name_buf, true)? {
            return Err(BamIoError::Format(
                "Truncated BAM reference name".to_string(),
            ));
        }
        let clean = match memchr::memchr(0, &name_buf) {
            Some(pos) => &name_buf[..pos],
            None => &name_buf[..],
        };
        let name = String::from_utf8_lossy(clean).into_owned();
        if !stream.read_exact_bytes(&mut u32_buf, true)? {
            return Err(BamIoError::Format(
                "Truncated BAM reference l_ref".to_string(),
            ));
        }
        let l_ref = u32::from_le_bytes(u32_buf);
        refs.push((name, l_ref));
    }

    let first_record_vpos = stream.current_vpos()?;
    let (is_coordinate_sorted, sample_to_rgs) = parse_sam_header_metadata(&header_text);

    Ok(BamHeader {
        header_text,
        refs,
        is_coordinate_sorted,
        sample_to_rgs,
        first_record_vpos,
    })
}

pub fn read_bam_header_from_path(path: &str) -> Result<BamHeader, BamIoError> {
    let f = File::open(path)
        .map_err(|e| BamIoError::Io(format!("Failed to open BAM '{path}': {e}")))?;
    let mut reader = BufReader::with_capacity(64 * 1024, f);
    read_bam_header(&mut reader)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsValue<'a> {
    Int(i64),
    Str(&'a [u8]),
    Other,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AuxTagsView<'a> {
    pub rg: Option<&'a [u8]>,
    pub bx: Option<&'a [u8]>,
    pub hp: Option<i64>,
    pub ps: Option<PsValue<'a>>,
    pub pc: Option<i64>,
    pub cg: Option<&'a [u8]>,
}

/// One raw auxiliary tag span inside `aux_bytes`, enabling zero-copy tag filtering/splicing.
#[derive(Clone, Copy, Debug)]
pub struct AuxTagSpan<'a> {
    pub tag: [u8; 2],
    pub val_type: u8,
    pub start: usize,
    pub end: usize,
    pub val_bytes: &'a [u8],
}

pub struct AuxTagIter<'a> {
    aux: &'a [u8],
    pos: usize,
}

impl<'a> AuxTagIter<'a> {
    #[inline]
    pub fn new(aux: &'a [u8]) -> Self {
        Self { aux, pos: 0 }
    }
}

impl<'a> Iterator for AuxTagIter<'a> {
    type Item = AuxTagSpan<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let n = self.aux.len();
        let start = self.pos;
        if start + 3 > n {
            self.pos = n;
            return None;
        }
        let tag = [self.aux[start], self.aux[start + 1]];
        let val_type = self.aux[start + 2];
        let val_start = start + 3;
        let end = match val_type {
            b'A' | b'c' | b'C' => {
                if val_start + 1 > n {
                    self.pos = n;
                    return None;
                }
                val_start + 1
            }
            b's' | b'S' => {
                if val_start + 2 > n {
                    self.pos = n;
                    return None;
                }
                val_start + 2
            }
            b'i' | b'I' | b'f' => {
                if val_start + 4 > n {
                    self.pos = n;
                    return None;
                }
                val_start + 4
            }
            b'd' => {
                if val_start + 8 > n {
                    self.pos = n;
                    return None;
                }
                val_start + 8
            }
            b'Z' | b'H' => match memchr::memchr(0, &self.aux[val_start..]) {
                Some(off) => val_start + off + 1,
                None => n,
            },
            b'B' => {
                if val_start + 5 > n {
                    self.pos = n;
                    return None;
                }
                let subtype = self.aux[val_start];
                let count = u32::from_le_bytes([
                    self.aux[val_start + 1],
                    self.aux[val_start + 2],
                    self.aux[val_start + 3],
                    self.aux[val_start + 4],
                ]) as usize;
                let elem_sz = match subtype {
                    b'c' | b'C' => 1usize,
                    b's' | b'S' => 2usize,
                    b'i' | b'I' | b'f' => 4usize,
                    _ => {
                        self.pos = n;
                        return None;
                    }
                };
                let byte_len = count.saturating_mul(elem_sz);
                let total_end = val_start + 5 + byte_len;
                if total_end > n {
                    self.pos = n;
                    return None;
                }
                total_end
            }
            _ => {
                self.pos = n;
                return None;
            }
        };
        self.pos = end;
        Some(AuxTagSpan {
            tag,
            val_type,
            start,
            end,
            val_bytes: &self.aux[val_start..end],
        })
    }
}

#[inline]
pub fn parse_aux_tags<'a>(aux: &'a [u8], need_cg: bool) -> AuxTagsView<'a> {
    let mut out = AuxTagsView::default();
    for span in AuxTagIter::new(aux) {
        let t = span.tag;
        let vt = span.val_type;
        let vb = span.val_bytes;
        let is_rg = t == *b"RG";
        let is_bx = t == *b"BX";
        let is_hp = t == *b"HP";
        let is_ps = t == *b"PS";
        let is_pc = t == *b"PC";
        let is_cg = need_cg && t == *b"CG";
        if !(is_rg || is_bx || is_hp || is_ps || is_pc || is_cg) {
            continue;
        }
        match vt {
            b'c' => {
                let v = (vb[0] as i8) as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b'C' => {
                let v = vb[0] as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b's' => {
                let v = i16::from_le_bytes([vb[0], vb[1]]) as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b'S' => {
                let v = u16::from_le_bytes([vb[0], vb[1]]) as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b'i' => {
                let v = i32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]) as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b'I' => {
                let v = u32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]) as i64;
                if is_hp {
                    out.hp = Some(v);
                } else if is_ps {
                    out.ps = Some(PsValue::Int(v));
                } else if is_pc {
                    out.pc = Some(v);
                }
            }
            b'Z' => {
                let s = if vb.ends_with(&[0]) {
                    &vb[..vb.len() - 1]
                } else {
                    vb
                };
                if is_rg {
                    out.rg = Some(s);
                } else if is_bx {
                    out.bx = Some(s);
                } else if is_ps {
                    out.ps = Some(PsValue::Str(s));
                }
            }
            b'B' => {
                if is_cg && vb.len() >= 5 && vb[0] == b'I' {
                    out.cg = Some(&vb[5..]);
                }
            }
            _ => {
                if is_ps {
                    out.ps = Some(PsValue::Other);
                }
            }
        }
    }
    out
}

/// Convert parsed `PS` aux tag into `i32` matching `ReadSetReader._alignments_to_reads`.
/// Missing PS returns `-1`. Non-integer string PS returns an error.
pub fn parse_ps_i32(ps: &Option<PsValue<'_>>, qname: &[u8]) -> Result<i32, String> {
    match ps {
        None => Ok(-1),
        Some(PsValue::Int(v)) => Ok(*v as i32),
        Some(PsValue::Str(s)) => {
            let txt = std::str::from_utf8(s).map_err(|_| {
                format!(
                    "Invalid PS tag value ({:?}) in read {}. PS must be an integer.",
                    s,
                    String::from_utf8_lossy(qname)
                )
            })?;
            txt.trim().parse::<i32>().map_err(|_| {
                format!(
                    "Invalid PS tag value ({txt}) in read {}. PS must be an integer.",
                    String::from_utf8_lossy(qname)
                )
            })
        }
        Some(PsValue::Other) => Err(format!(
            "Invalid PS tag value in read {}. PS must be an integer.",
            String::from_utf8_lossy(qname)
        )),
    }
}

/// Zero-copy view over a single raw BAM record body (excluding 4-byte `block_size`).
#[derive(Clone, Copy, Debug)]
pub struct BamRecordView<'a> {
    pub raw: &'a [u8],
    pub tid: i32,
    pub pos: i32,
    pub mapq: u8,
    pub flag: u16,
    pub l_seq: usize,
    qname_end: usize,
    cigar_start: usize,
    cigar_end: usize,
    seq_start: usize,
    seq_end: usize,
    qual_end: usize,
}

impl<'a> BamRecordView<'a> {
    #[inline]
    pub fn parse(raw: &'a [u8]) -> Result<Self, BamIoError> {
        if raw.len() < 32 {
            return Err(BamIoError::Format(format!(
                "Truncated BAM record: {} bytes (< 32)",
                raw.len()
            )));
        }
        let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let pos = i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let l_read_name = raw[8] as usize;
        let mapq = raw[9];
        let n_cigar_raw = u16::from_le_bytes([raw[12], raw[13]]) as usize;
        let flag = u16::from_le_bytes([raw[14], raw[15]]);
        let l_seq_i32 = i32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        if l_seq_i32 < 0 {
            return Err(BamIoError::Format(format!(
                "Negative BAM l_seq: {l_seq_i32}"
            )));
        }
        let l_seq = l_seq_i32 as usize;

        let qname_end = 32usize.saturating_add(l_read_name);
        let cigar_start = qname_end;
        let cigar_end = cigar_start.saturating_add(n_cigar_raw.saturating_mul(4));
        let seq_bytes_len = l_seq.div_ceil(2);
        let seq_start = cigar_end;
        let seq_end = seq_start.saturating_add(seq_bytes_len);
        let qual_end = seq_end.saturating_add(l_seq);
        if qual_end > raw.len() {
            return Err(BamIoError::Format(format!(
                "BAM record body shorter than fixed fields ({} < {qual_end})",
                raw.len()
            )));
        }

        Ok(Self {
            raw,
            tid,
            pos,
            mapq,
            flag,
            l_seq,
            qname_end,
            cigar_start,
            cigar_end,
            seq_start,
            seq_end,
            qual_end,
        })
    }

    #[inline]
    pub fn is_paired(&self) -> bool {
        (self.flag & BAM_FPAIRED) != 0
    }

    #[inline]
    pub fn is_unmapped(&self) -> bool {
        (self.flag & BAM_FUNMAP) != 0
    }

    #[inline]
    pub fn is_reverse(&self) -> bool {
        (self.flag & BAM_FREVERSE) != 0
    }

    #[inline]
    pub fn is_secondary(&self) -> bool {
        (self.flag & BAM_FSECONDARY) != 0
    }

    #[inline]
    pub fn is_duplicate(&self) -> bool {
        (self.flag & BAM_FDUP) != 0
    }

    #[inline]
    pub fn is_supplementary(&self) -> bool {
        (self.flag & BAM_FSUPPLEMENTARY) != 0
    }

    #[inline]
    pub fn is_primary(&self) -> bool {
        (self.flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) == 0
    }

    #[inline]
    pub fn qname_bytes(&self) -> &'a [u8] {
        let raw_q = &self.raw[32..self.qname_end];
        match memchr::memchr(0, raw_q) {
            Some(z) => &raw_q[..z],
            None => raw_q,
        }
    }

    #[inline]
    pub fn n_cigar_raw(&self) -> usize {
        (self.cigar_end - self.cigar_start) / 4
    }

    #[inline]
    pub fn cigar_raw_bytes(&self) -> &'a [u8] {
        &self.raw[self.cigar_start..self.cigar_end]
    }

    #[inline]
    pub fn seq_packed(&self) -> &'a [u8] {
        &self.raw[self.seq_start..self.seq_end]
    }

    #[inline]
    pub fn qual(&self) -> &'a [u8] {
        &self.raw[self.seq_end..self.qual_end]
    }

    #[inline]
    pub fn has_qual(&self) -> bool {
        self.l_seq > 0 && self.raw[self.seq_end] != 0xFF
    }

    #[inline]
    pub fn aux_offset(&self) -> usize {
        self.qual_end
    }

    #[inline]
    pub fn aux_bytes(&self) -> &'a [u8] {
        &self.raw[self.qual_end..]
    }

    /// Detect SAMv1 long-CIGAR placeholder (`<l_seq>S<rlen>N`) indicating real CIGAR is in `CG:B,I`.
    #[inline]
    pub fn needs_cg_cigar(&self) -> bool {
        if self.n_cigar_raw() != 2 || self.l_seq == 0 {
            return false;
        }
        let cb = self.cigar_raw_bytes();
        let c0 = u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]);
        let c1 = u32::from_le_bytes([cb[4], cb[5], cb[6], cb[7]]);
        (c0 & 0x0F) == 4 && (c0 >> 4) == (self.l_seq as u32) && (c1 & 0x0F) == 3
    }

    #[inline]
    pub fn parse_aux(&self, need_cg: bool) -> AuxTagsView<'a> {
        parse_aux_tags(self.aux_bytes(), need_cg)
    }

    #[inline]
    pub fn rg_tag(&self) -> Option<&'a [u8]> {
        for span in AuxTagIter::new(self.aux_bytes()) {
            if span.tag == *b"RG" && span.val_type == b'Z' {
                let vb = span.val_bytes;
                return Some(if vb.ends_with(&[0]) {
                    &vb[..vb.len() - 1]
                } else {
                    vb
                });
            }
        }
        None
    }

    #[inline]
    pub fn has_bx_tag(&self) -> bool {
        for span in AuxTagIter::new(self.aux_bytes()) {
            if span.tag == *b"BX" {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn decode_cigar_with_aux(&self, aux: &AuxTagsView<'a>, out: &mut Vec<u32>) {
        if let Some(cg_bytes) = aux.cg {
            decode_cigar_u32(cg_bytes, out);
        } else {
            decode_cigar_u32(self.cigar_raw_bytes(), out);
        }
    }

    #[inline]
    pub fn decode_cigar(&self, out: &mut Vec<u32>) {
        if self.needs_cg_cigar() {
            let aux = self.parse_aux(true);
            self.decode_cigar_with_aux(&aux, out);
        } else {
            decode_cigar_u32(self.cigar_raw_bytes(), out);
        }
    }

    /// Reference end coordinate matching htslib `bam_endpos`.
    /// For mapped records with CIGAR ops consuming `rlen` reference bases, returns `pos + max(1, rlen)`.
    #[inline]
    pub fn reference_end_from_cigar(&self, cigar: &[u32]) -> i32 {
        if self.is_unmapped() {
            return self.pos;
        }
        let rlen = cigar_ref_len(cigar);
        self.pos.saturating_add(rlen.max(1))
    }

    #[inline]
    pub fn seq_base(&self, query_idx: usize) -> u8 {
        seq_base_at(self.seq_packed(), query_idx)
    }

    #[inline]
    pub fn decode_seq_slice(&self, start: usize, end: usize, dst: &mut Vec<u8>) {
        decode_seq_slice_append(self.seq_packed(), start, end, dst);
    }
}

#[inline]
pub fn decode_cigar_u32(bytes: &[u8], out: &mut Vec<u32>) {
    out.clear();
    let n = bytes.len() / 4;
    out.reserve(n);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
}

/// Reference span consumed by CIGAR operations (M=0, D=2, N=3, ==7, X=8).
#[inline]
pub fn cigar_ref_len(cigar: &[u32]) -> i32 {
    let mut rlen = 0i32;
    for &w in cigar {
        let op = w & 0x0F;
        if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
            rlen = rlen.saturating_add((w >> 4) as i32);
        }
    }
    rlen
}

/// Read a single ASCII base from 4-bit packed BAM sequence at 0-based `query_idx`.
#[inline]
pub fn seq_base_at(packed: &[u8], query_idx: usize) -> u8 {
    let nib = (packed[query_idx >> 1] >> (((!query_idx) & 1) << 2)) & 0x0F;
    NT16_LUT[nib as usize]
}

/// Decode 4-bit packed BAM sequence slice `[start, end)` into `dst` (appending `end - start` bytes).
/// Uses ARM64 NEON table lookup (`vqtbl1q_u8`) when available and `disable-neon` is off, with
/// exact scalar fallback.
#[inline]
pub fn decode_seq_slice_append(packed: &[u8], start: usize, end: usize, dst: &mut Vec<u8>) {
    if end <= start {
        return;
    }
    let slen = end - start;
    let base_len = dst.len();
    dst.resize(base_len + slen, 0);
    let out = &mut dst[base_len..];

    let mut k = start;
    let mut out_i = 0usize;

    #[cfg(all(target_arch = "aarch64", not(feature = "disable-neon")))]
    {
        if slen >= 32 {
            if (k & 1) != 0 {
                out[out_i] = NT16_LUT[(packed[k >> 1] & 0x0F) as usize];
                out_i += 1;
                k += 1;
            }
            unsafe {
                let lut = vld1q_u8(NT16_LUT.as_ptr());
                let mask_lo = vdupq_n_u8(0x0F);
                let p_ptr = packed.as_ptr();
                let o_ptr = out.as_mut_ptr();
                while k + 32 <= end {
                    let bytes = vld1q_u8(p_ptr.add(k >> 1));
                    let hi = vshrq_n_u8(bytes, 4);
                    let lo = vandq_u8(bytes, mask_lo);
                    let inter0 = vzip1q_u8(hi, lo);
                    let inter1 = vzip2q_u8(hi, lo);
                    vst1q_u8(o_ptr.add(out_i), vqtbl1q_u8(lut, inter0));
                    vst1q_u8(o_ptr.add(out_i + 16), vqtbl1q_u8(lut, inter1));
                    k += 32;
                    out_i += 32;
                }
            }
        }
    }

    while k < end {
        let nib = (packed[k >> 1] >> (((!k) & 1) << 2)) & 0x0F;
        out[out_i] = NT16_LUT[nib as usize];
        out_i += 1;
        k += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn pack_seq(seq: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; seq.len().div_ceil(2)];
        for (i, &b) in seq.iter().enumerate() {
            let code = NT16_LUT
                .iter()
                .position(|&x| x == b)
                .unwrap_or(15) as u8;
            if (i & 1) == 0 {
                out[i >> 1] |= code << 4;
            } else {
                out[i >> 1] |= code;
            }
        }
        out
    }

    fn make_raw_bam_record(
        tid: i32,
        pos: i32,
        mapq: u8,
        flag: u16,
        qname: &[u8],
        cigar: &[u32],
        seq: &[u8],
        qual: &[u8],
        aux: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&tid.to_le_bytes());
        body.extend_from_slice(&pos.to_le_bytes());
        body.push((qname.len() + 1) as u8);
        body.push(mapq);
        body.extend_from_slice(&0u16.to_le_bytes()); // bin
        body.extend_from_slice(&(cigar.len() as u16).to_le_bytes());
        body.extend_from_slice(&flag.to_le_bytes());
        body.extend_from_slice(&(seq.len() as i32).to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(qname);
        body.push(0);
        for &c in cigar {
            body.extend_from_slice(&c.to_le_bytes());
        }
        body.extend_from_slice(&pack_seq(seq));
        body.extend_from_slice(qual);
        body.extend_from_slice(aux);
        body
    }

    #[test]
    fn test_seq_decode_neon_and_scalar_parity() {
        let seq = b"=ACMGRSVTWYHKDBNACGTACGTACGTACGTACGTACGTACGTACGTACGTNNNNACGT";
        let packed = pack_seq(seq);
        for start in 0..seq.len() {
            for end in start..=seq.len() {
                let mut got = Vec::new();
                decode_seq_slice_append(&packed, start, end, &mut got);
                assert_eq!(&got[..], &seq[start..end], "mismatch for {start}..{end}");
            }
        }
        for (i, &expected) in seq.iter().enumerate() {
            assert_eq!(seq_base_at(&packed, i), expected);
        }
    }

    #[test]
    fn test_bgzf_roundtrip_and_bam_stream() {
        let header_text = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:10000\n@RG\tID:rg1\tSM:SAMPLE1\n@PG\tID:minimap2\tPN:minimap2\n";
        let refs = vec![("chr1".to_string(), 10000u32)];
        let mut raw_bam = encode_bam_header_bytes(header_text, &refs);

        let mut aux = Vec::new();
        aux.extend_from_slice(b"RGZrg1\0");
        aux.extend_from_slice(b"BXZBARCODE1-1\0");
        aux.extend_from_slice(b"HPi");
        aux.extend_from_slice(&2i32.to_le_bytes());
        aux.extend_from_slice(b"PSZ12345\0");

        let seq = b"ACGTACGTAC";
        let qual = vec![30u8; seq.len()];
        let rec1 = make_raw_bam_record(0, 100, 60, 0, b"read_1", &[10 << 4], seq, &qual, &aux);
        let rec2 = make_raw_bam_record(0, 200, 55, BAM_FREVERSE, b"read_2", &[10 << 4], seq, &qual, b"RGZrg1\0");

        raw_bam.extend_from_slice(&(rec1.len() as u32).to_le_bytes());
        raw_bam.extend_from_slice(&rec1);
        raw_bam.extend_from_slice(&(rec2.len() as u32).to_le_bytes());
        raw_bam.extend_from_slice(&rec2);

        let mut bgzf_bytes = Vec::new();
        let mut comp = new_bgzf_compressor(4);
        compress_bgzf_bytes(&mut comp, &raw_bam, &mut bgzf_bytes).unwrap();
        bgzf_bytes.extend_from_slice(&BGZF_EOF_MARKER);

        let mut cursor = Cursor::new(bgzf_bytes);
        let hdr = read_bam_header(&mut cursor).unwrap();
        assert!(hdr.is_coordinate_sorted);
        assert_eq!(hdr.refs, refs);
        assert!(hdr.sample_to_rgs["SAMPLE1"].contains(b"rg1".as_slice()));
        assert!(hdr.existing_pg_ids().contains("minimap2"));
        let first_vpos = hdr.first_record_vpos.expect("expected records");

        let pool = build_rayon_pool(2).unwrap();
        let mut stream =
            BgzfStream::new_at_vpos(&mut cursor, first_vpos, None, 2, pool.as_ref()).unwrap();
        let mut batch = RawRecordBatch::new();
        let n = stream
            .read_records_batch(u64::MAX, 16, 1024 * 1024, &mut batch)
            .unwrap();
        assert_eq!(n, 2);

        let r1 = BamRecordView::parse(batch.get(0)).unwrap();
        assert_eq!(r1.qname_bytes(), b"read_1");
        assert_eq!(r1.pos, 100);
        assert_eq!(r1.mapq, 60);
        assert!(r1.is_primary());
        let aux1 = r1.parse_aux(false);
        assert_eq!(aux1.rg, Some(b"rg1".as_slice()));
        assert_eq!(aux1.bx, Some(b"BARCODE1-1".as_slice()));
        assert_eq!(aux1.hp, Some(2));
        assert_eq!(parse_ps_i32(&aux1.ps, r1.qname_bytes()).unwrap(), 12345);

        let r2 = BamRecordView::parse(batch.get(1)).unwrap();
        assert_eq!(r2.qname_bytes(), b"read_2");
        assert!(r2.is_reverse());
        assert_eq!(r2.rg_tag(), Some(b"rg1".as_slice()));
        assert!(!r2.has_bx_tag());
    }

    #[test]
    fn test_long_cigar_cg_tag() {
        let seq = b"ACGTACGTAC";
        let qual = vec![30u8; seq.len()];
        let placeholder = [(seq.len() as u32) << 4 | 4, (10u32 << 4) | 3];
        let real_cigar = [(5u32 << 4) | 7, (5u32 << 4) | 8];
        let mut aux = Vec::new();
        aux.extend_from_slice(b"CGBI");
        aux.extend_from_slice(&(real_cigar.len() as u32).to_le_bytes());
        for &c in &real_cigar {
            aux.extend_from_slice(&c.to_le_bytes());
        }
        let raw = make_raw_bam_record(0, 50, 60, 0, b"long_read", &placeholder, seq, &qual, &aux);
        let view = BamRecordView::parse(&raw).unwrap();
        assert!(view.needs_cg_cigar());
        let mut decoded = Vec::new();
        view.decode_cigar(&mut decoded);
        assert_eq!(decoded, real_cigar);
        assert_eq!(view.reference_end_from_cigar(&decoded), 60);
    }

    #[test]
    fn test_parse_real_bai_and_synthetic_csi() {
        let bai_bam = format!(
            "{}/../../tests/data/alleledetection.biallelic.05.bam",
            env!("CARGO_MANIFEST_DIR")
        );
        let idx = load_bam_index(&bai_bam).unwrap();
        assert!(idx.has_contig_chunks(0));
        let chunks = idx.contig_chunks(0, 500).unwrap();
        assert!(!chunks.is_empty());
        let reg_chunks = idx.query_chunks(0, 200, Some(220), 500).unwrap();
        assert!(!reg_chunks.is_empty());

        // Synthetic BGZF-compressed CSI v1 index roundtrip
        let mut raw_csi = Vec::new();
        raw_csi.extend_from_slice(b"CSI\x01");
        raw_csi.extend_from_slice(&14u32.to_le_bytes()); // min_shift
        raw_csi.extend_from_slice(&5u32.to_le_bytes()); // depth
        raw_csi.extend_from_slice(&0u32.to_le_bytes()); // l_aux
        raw_csi.extend_from_slice(&1u32.to_le_bytes()); // n_ref
        raw_csi.extend_from_slice(&1u32.to_le_bytes()); // n_bin
        raw_csi.extend_from_slice(&4681u32.to_le_bytes()); // bin_id covering [0..16384)
        raw_csi.extend_from_slice(&(100u64 << 16).to_le_bytes()); // loffset
        raw_csi.extend_from_slice(&1u32.to_le_bytes()); // n_chunk
        raw_csi.extend_from_slice(&(100u64 << 16).to_le_bytes());
        raw_csi.extend_from_slice(&(200u64 << 16).to_le_bytes());

        let mut bgzf_csi = Vec::new();
        let mut comp = new_bgzf_compressor(4);
        compress_bgzf_bytes(&mut comp, &raw_csi, &mut bgzf_csi).unwrap();
        bgzf_csi.extend_from_slice(&BGZF_EOF_MARKER);

        let csi_idx = parse_csi_bytes(&bgzf_csi).unwrap();
        assert!(csi_idx.has_contig_chunks(0));
        let q = csi_idx.query_chunks(0, 100, Some(500), 10000).unwrap();
        assert_eq!(q, vec![(100, 0, 200u64 << 16)]);
    }
}
