//! Single-pass streaming BAM haplotagger and parallel BGZF BAM writer.
//!
//! Designed for single-sample diploid coordinate-sorted BAM inputs with a
//! FASTA reference and `--tag-supplementary=skip`. Probes up to 256 records
//! per contig before creating any output file, returning a clean fallback
//! sentinel if paired reads, linked-read BX tags, duplicate primary QNAMEs,
//! or unsupported inputs are encountered.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use libdeflater::{CompressionLvl, Compressor, Crc};
use rayon::prelude::*;

use crate::bam_io::{
    build_rayon_pool, encode_bam_header_bytes, load_bam_index, read_bam_header, BamHeader,
    BamIndex, BamIoError, BamRecordView, BgzfStream, RawRecordBatch, BAM_READER_BUF_BYTES,
    BGZF_BLOCK_TARGET, BGZF_EOF_MARKER,
};
use crate::realign::{
    detect_alleles_for_record, ContigWindowCache, FastaReader, RealignScratch, VariantAlleles,
};

/// Maximum uncompressed payload per BGZF block (htslib BGZF_BLOCK_SIZE = 0xff00).
/// Guarantees that even incompressible data fits within the 16-bit BSIZE field.
pub const BGZF_MAX_UNCOMPRESSED: usize = BGZF_BLOCK_TARGET;

/// Number of records probed per contig before committing to streaming output.
pub const PROBE_RECORD_LIMIT: usize = 256;

/// Sliding reference window chunk size (4 MiB keeps peak RAM bounded on 250 Mb chromosomes).
const REF_WINDOW_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Upper bound on a single sliding reference window request (8 MiB).
const REF_WINDOW_MAX_SPAN: usize = 8 * 1024 * 1024;
/// Extra trailing margin added to batch max_pos to cover long read spans without fallback reads.
const REF_WINDOW_TRAIL_PAD: usize = 128 * 1024;

/// One phased heterozygous diploid variant on a contig.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasedVariantSpec {
    pub pos: u32,
    pub ref_allele: Vec<u8>,
    pub alts: Vec<Vec<u8>>,
    pub phase_set: i32,
    pub hap0_allele: u8,
    pub hap1_allele: u8,
}

impl VariantAlleles for PhasedVariantSpec {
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

/// Active contig specification passed from the CLI.
///
/// Contigs present in this slice are written to the output BAM even when
/// `variants` is empty (stripping pre-existing HP/PC/PS tags). Contigs absent
/// from this slice are skipped (matching `--skip-missing-contigs`).
#[derive(Clone, Debug)]
pub struct ContigHaplotagSpec {
    pub chrom: String,
    pub variants: Vec<PhasedVariantSpec>,
}

/// Summary counters matching `shibahap/cli/haplotag.py`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HaplotagStats {
    pub n_alignments: u64,
    pub n_tagged: u64,
    pub n_multiple_phase_sets: u64,
}

/// Result of attempting the single-pass Rust haplotagger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HaplotagOutcome {
    Completed(HaplotagStats),
    Fallback(String),
}

/// Haplotype assignment for a single alignment record: `(hp, pc, ps)`.
/// `hp` is 1 or 2, `pc` is `first_score - second_score > 0`, `ps` is phase set ID.
pub type TagAssignment = (u8, u32, i32);

/// Score a read's detected variant alleles against phased diploid variants.
///
/// Matches `shibahap/cli/haplotag.py` (`prepare_haplotag_information` and
/// `_try_single_pass_haplotag_contig`) bit-for-bit, including exact
/// insertion-order tie-breaking when multiple phase sets have equal max score.
///
/// Returns `(assignment, spanned_multiple_phase_sets)`.
pub fn score_read_haplotypes(
    observations: &[(usize, u8, u16)],
    variants: &[PhasedVariantSpec],
) -> (Option<TagAssignment>, bool) {
    // Small linear table preserves first-encountered phase set order
    // (identical to Python 3.7+ dict insertion order) with zero hashing cost.
    let mut costs: Vec<(i32, [u64; 2])> = Vec::with_capacity(2);
    for &(var_idx, allele, qual) in observations {
        if allele > 1 {
            continue;
        }
        let v = &variants[var_idx];
        let ps = v.phase_set;
        let entry = match costs.iter_mut().find(|e| e.0 == ps) {
            Some(e) => e,
            None => {
                costs.push((ps, [0, 0]));
                costs.last_mut().expect("just pushed")
            }
        };
        if allele == v.hap0_allele {
            entry.1[0] += qual as u64;
        }
        if allele == v.hap1_allele {
            entry.1[1] += qual as u64;
        }
    }

    if costs.is_empty() {
        return (None, false);
    }

    let multiple_phase_sets = costs.len() > 1;
    let mut best_idx = 0usize;
    let mut best_max = costs[0].1[0].max(costs[0].1[1]);
    for (idx, &(_, sc)) in costs.iter().enumerate().skip(1) {
        let m = sc[0].max(sc[1]);
        // Strictly greater preserves first-inserted tie-breaking.
        if m > best_max {
            best_max = m;
            best_idx = idx;
        }
    }

    let (ps_id, [s0, s1]) = costs[best_idx];
    let (hp, quality) = if s0 >= s1 {
        (1u8, s0 - s1)
    } else {
        (2u8, s1 - s0)
    };
    if quality == 0 {
        (None, multiple_phase_sets)
    } else {
        let pc = quality.min(u32::MAX as u64) as u32;
        (Some((hp, pc, ps_id)), multiple_phase_sets)
    }
}

/// Inject `@PG\tID:shibahap...` into SAM header text, deduplicating existing
/// `shibahap` / `shibahap.N` IDs identically to `open_output_alignment_file`.
pub fn inject_shibahap_pg_header(
    raw_header_text: &[u8],
    pg_version: &str,
    pg_command_line: &str,
    pg_vcf_md5: &str,
) -> Vec<u8> {
    let trimmed = match raw_header_text.iter().rposition(|&b| b != 0) {
        Some(last) => &raw_header_text[..=last],
        None => &[],
    };

    let mut lines: Vec<&[u8]> = Vec::new();
    let mut existing_ids: HashSet<String> = HashSet::new();
    let mut last_pg_idx: Option<usize> = None;
    let mut first_co_idx: Option<usize> = None;

    for raw_line in trimmed.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        let idx = lines.len();
        if line.starts_with(b"@PG\t") {
            last_pg_idx = Some(idx);
            for field in line[4..].split(|&b| b == b'\t') {
                if let Some(id_bytes) = field.strip_prefix(b"ID:") {
                    if id_bytes.starts_with(b"shibahap") {
                        existing_ids.insert(String::from_utf8_lossy(id_bytes).into_owned());
                    }
                    break;
                }
            }
        } else if first_co_idx.is_none() && line.starts_with(b"@CO\t") {
            first_co_idx = Some(idx);
        }
        lines.push(line);
    }

    let mut pg_id = String::from("shibahap");
    let mut nr = 1usize;
    while existing_ids.contains(&pg_id) {
        pg_id = format!("shibahap.{nr}");
        nr += 1;
    }

    let clean_cl: String = pg_command_line
        .chars()
        .map(|c| match c {
            '\t' | '\r' | '\n' => ' ',
            other => other,
        })
        .collect();
    let pg_line = format!(
        "@PG\tID:{pg_id}\tPN:shibahap\tVN:{pg_version}\tCL:{clean_cl}\tm5:{pg_vcf_md5}"
    );

    let insert_at = if let Some(k) = last_pg_idx {
        k + 1
    } else if let Some(c) = first_co_idx {
        c
    } else {
        lines.len()
    };

    let mut out = Vec::with_capacity(trimmed.len() + pg_line.len() + 2);
    for (i, line) in lines.iter().enumerate() {
        if i == insert_at {
            out.extend_from_slice(pg_line.as_bytes());
            out.push(b'\n');
        }
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    if insert_at == lines.len() {
        out.extend_from_slice(pg_line.as_bytes());
        out.push(b'\n');
    }
    out
}

/// Return the end byte offset of the BAM auxiliary tag starting at `start`.
#[inline]
pub fn next_aux_field_end(aux: &[u8], start: usize) -> Result<usize, String> {
    let n = aux.len();
    if start + 3 > n {
        return Err("Truncated BAM aux tag header".to_string());
    }
    let vt = aux[start + 2];
    let p = start + 3;
    match vt {
        b'A' | b'c' | b'C' => {
            if p + 1 > n {
                return Err("Truncated BAM 1-byte aux value".to_string());
            }
            Ok(p + 1)
        }
        b's' | b'S' => {
            if p + 2 > n {
                return Err("Truncated BAM 2-byte aux value".to_string());
            }
            Ok(p + 2)
        }
        b'i' | b'I' | b'f' => {
            if p + 4 > n {
                return Err("Truncated BAM 4-byte aux value".to_string());
            }
            Ok(p + 4)
        }
        b'd' => {
            if p + 8 > n {
                return Err("Truncated BAM 8-byte aux value".to_string());
            }
            Ok(p + 8)
        }
        b'Z' | b'H' => {
            let off = memchr::memchr(0, &aux[p..])
                .ok_or_else(|| "Unterminated BAM Z/H aux string".to_string())?;
            Ok(p + off + 1)
        }
        b'B' => {
            if p + 5 > n {
                return Err("Truncated BAM B-array aux header".to_string());
            }
            let subtype = aux[p];
            let count =
                u32::from_le_bytes([aux[p + 1], aux[p + 2], aux[p + 3], aux[p + 4]]) as usize;
            let elem_sz = match subtype {
                b'c' | b'C' => 1usize,
                b's' | b'S' => 2usize,
                b'i' | b'I' | b'f' => 4usize,
                _ => return Err(format!("Unknown BAM B-array subtype: 0x{subtype:02x}")),
            };
            let byte_len = count
                .checked_mul(elem_sz)
                .ok_or_else(|| "BAM B-array length overflow".to_string())?;
            let end = p
                .checked_add(5)
                .and_then(|v| v.checked_add(byte_len))
                .ok_or_else(|| "BAM B-array offset overflow".to_string())?;
            if end > n {
                return Err("Truncated BAM B-array payload".to_string());
            }
            Ok(end)
        }
        _ => Err(format!("Unknown BAM aux value type: 0x{vt:02x}")),
    }
}

/// Append a BAM integer aux tag using the exact compact integer subtype rules
/// used by htslib/pysam (`C`, `S`, `I`, `c`, `s`, `i`).
#[inline]
pub fn append_bam_int_tag(out: &mut Vec<u8>, tag: [u8; 2], value: i64) {
    out.extend_from_slice(&tag);
    if value >= 0 {
        if value <= u8::MAX as i64 {
            out.push(b'C');
            out.push(value as u8);
        } else if value <= u16::MAX as i64 {
            out.push(b'S');
            out.extend_from_slice(&(value as u16).to_le_bytes());
        } else if value <= u32::MAX as i64 {
            out.push(b'I');
            out.extend_from_slice(&(value as u32).to_le_bytes());
        } else {
            out.push(b'i');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }
    } else if value >= i8::MIN as i64 {
        out.push(b'c');
        out.push((value as i8) as u8);
    } else if value >= i16::MIN as i64 {
        out.push(b's');
        out.extend_from_slice(&(value as i16).to_le_bytes());
    } else {
        out.push(b'i');
        out.extend_from_slice(&(value as i32).to_le_bytes());
    }
}

/// Compute the byte offset where auxiliary tags begin inside a raw BAM record
/// body (excluding the 4-byte `block_size` prefix).
#[inline]
pub fn bam_record_aux_offset(body: &[u8]) -> Result<usize, String> {
    if body.len() < 32 {
        return Err("Truncated BAM record fixed header (< 32 bytes)".to_string());
    }
    let l_read_name = body[8] as usize;
    let n_cigar_op = u16::from_le_bytes([body[12], body[13]]) as usize;
    let l_seq = u32::from_le_bytes([body[16], body[17], body[18], body[19]]) as usize;
    let seq_bytes = (l_seq + 1) / 2;
    let aux_off = 32usize
        .checked_add(l_read_name)
        .and_then(|v| v.checked_add(n_cigar_op * 4))
        .and_then(|v| v.checked_add(seq_bytes))
        .and_then(|v| v.checked_add(l_seq))
        .ok_or_else(|| "BAM record layout offset overflow".to_string())?;
    if aux_off > body.len() {
        return Err("BAM record body shorter than fixed+variable core fields".to_string());
    }
    Ok(aux_off)
}

/// Write a raw BAM record (including its 4-byte little-endian `block_size`)
/// verbatim into `out` without touching any tags (used for `tid == -1`
/// unplaced unmapped records).
#[inline]
pub fn write_raw_bam_record_verbatim(body: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let bsz = u32::try_from(body.len())
        .map_err(|_| "BAM record exceeds u32::MAX bytes".to_string())?;
    out.reserve(4 + body.len());
    out.extend_from_slice(&bsz.to_le_bytes());
    out.extend_from_slice(body);
    Ok(())
}

/// Zero-copy raw BAM tag splicing: strips any pre-existing `HP`, `PC`, `PS`
/// aux tags, appends new `HP`, `PC`, `PS` integer tags when `assignment` is
/// `Some`, leaves QNAME/FLAG/CIGAR/SEQ/QUAL and all other aux tags untouched,
/// and writes the record prefixed with its updated 4-byte `block_size`.
pub fn splice_bam_record_with_tags(
    body: &[u8],
    assignment: Option<TagAssignment>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let aux_off = bam_record_aux_offset(body)?;
    splice_bam_record_with_aux_offset(body, aux_off, assignment, out)
}

#[inline]
fn splice_bam_record_with_aux_offset(
    body: &[u8],
    aux_off: usize,
    assignment: Option<TagAssignment>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let aux = &body[aux_off..];

    let record_start = out.len();
    out.reserve(4 + body.len() + 24);
    out.extend_from_slice(&[0u8; 4]);

    let mut p = 0usize;
    let mut stripped_any = false;
    let mut copy_from = 0usize;

    while p < aux.len() {
        let end = next_aux_field_end(aux, p)?;
        let t0 = aux[p];
        let t1 = aux[p + 1];
        let is_target = (t0 == b'H' && t1 == b'P')
            || (t0 == b'P' && t1 == b'C')
            || (t0 == b'P' && t1 == b'S');
        if is_target {
            if !stripped_any {
                out.extend_from_slice(&body[..aux_off + p]);
                stripped_any = true;
            } else if p > copy_from {
                out.extend_from_slice(&aux[copy_from..p]);
            }
            copy_from = end;
        }
        p = end;
    }

    if !stripped_any {
        out.extend_from_slice(body);
    } else if copy_from < aux.len() {
        out.extend_from_slice(&aux[copy_from..]);
    }

    if let Some((hp, pc, ps)) = assignment {
        append_bam_int_tag(out, *b"HP", hp as i64);
        append_bam_int_tag(out, *b"PC", pc as i64);
        append_bam_int_tag(out, *b"PS", ps as i64);
    }

    let new_body_len = out.len() - record_start - 4;
    let bsz = u32::try_from(new_body_len)
        .map_err(|_| "Spliced BAM record exceeds u32::MAX bytes".to_string())?;
    out[record_start..record_start + 4].copy_from_slice(&bsz.to_le_bytes());
    Ok(())
}

/// Compress a single slice (`<= BGZF_MAX_UNCOMPRESSED` bytes) into a complete
/// RFC 1952 + BGZF `BC` block written into `out` (cleared first).
pub fn compress_bgzf_block_into(
    comp: &mut Compressor,
    raw: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if raw.len() > BGZF_MAX_UNCOMPRESSED {
        return Err(format!(
            "BGZF block payload {} exceeds maximum {}",
            raw.len(),
            BGZF_MAX_UNCOMPRESSED
        ));
    }
    let max_deflate = comp.deflate_compress_bound(raw.len());
    out.clear();
    out.resize(18 + max_deflate + 8, 0);

    let deflate_len = comp
        .deflate_compress(raw, &mut out[18..18 + max_deflate])
        .map_err(|e| format!("libdeflater deflate_compress failed: {e:?}"))?;

    let total_size = 18 + deflate_len + 8;
    if total_size > 65_536 {
        return Err(format!(
            "Compressed BGZF block size {total_size} exceeds 65536 bytes"
        ));
    }
    let bsize = (total_size - 1) as u16;

    out[0] = 0x1f;
    out[1] = 0x8b;
    out[2] = 0x08;
    out[3] = 0x04;
    out[4] = 0x00;
    out[5] = 0x00;
    out[6] = 0x00;
    out[7] = 0x00;
    out[8] = 0x00;
    out[9] = 0xff;
    out[10..12].copy_from_slice(&6u16.to_le_bytes());
    out[12] = b'B';
    out[13] = b'C';
    out[14..16].copy_from_slice(&2u16.to_le_bytes());
    out[16..18].copy_from_slice(&bsize.to_le_bytes());

    let mut crc = Crc::new();
    crc.update(raw);
    let crc32 = crc.sum();
    let isize_val = raw.len() as u32;

    let trailer_off = 18 + deflate_len;
    out[trailer_off..trailer_off + 4].copy_from_slice(&crc32.to_le_bytes());
    out[trailer_off + 4..trailer_off + 8].copy_from_slice(&isize_val.to_le_bytes());
    out.truncate(total_size);
    Ok(())
}

/// Parallel BGZF writer using `rayon` + `libdeflater` with exact block ordering
/// and standard 28-byte EOF termination.
pub struct ParallelBgzfWriter {
    writer: BufWriter<File>,
    pending: Vec<u8>,
    level: CompressionLvl,
    flush_threshold: usize,
    single_comp: Compressor,
    single_out: Vec<u8>,
}

impl ParallelBgzfWriter {
    pub fn create<P: AsRef<Path>>(path: P, threads: usize) -> Result<Self, String> {
        let file = File::create(path.as_ref()).map_err(|e| {
            format!(
                "Error while initializing alignment output file at path: {}\n{}",
                path.as_ref().display(),
                e
            )
        })?;
        // Level 4 in libdeflater achieves comparable or better compression ratio
        // than default zlib level 6 while running significantly faster.
        let level = CompressionLvl::new(4).unwrap_or_default();
        let batch_blocks = (threads.max(1) * 8).clamp(8, 128);
        let flush_threshold = batch_blocks * BGZF_MAX_UNCOMPRESSED;
        Ok(Self {
            writer: BufWriter::with_capacity(1024 * 1024, file),
            pending: Vec::with_capacity(flush_threshold + BGZF_MAX_UNCOMPRESSED),
            level,
            flush_threshold,
            single_comp: Compressor::new(level),
            single_out: Vec::with_capacity(65_536),
        })
    }

    /// Write the BAM header in its own BGZF block(s) so alignment records begin
    /// at uncompressed offset 0 of the next BGZF block.
    pub fn write_header_bytes(&mut self, header_bytes: &[u8]) -> Result<(), String> {
        for chunk in header_bytes.chunks(BGZF_MAX_UNCOMPRESSED) {
            compress_bgzf_block_into(&mut self.single_comp, chunk, &mut self.single_out)?;
            self.writer
                .write_all(&self.single_out)
                .map_err(|e| format!("Failed writing BGZF header block: {e}"))?;
        }
        Ok(())
    }

    /// Append uncompressed BAM alignment bytes and flush batches in parallel
    /// whenever the threshold is reached.
    pub fn write_raw_bytes(
        &mut self,
        data: &[u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), String> {
        self.pending.extend_from_slice(data);
        if self.pending.len() >= self.flush_threshold {
            self.flush_full_blocks(pool)?;
        }
        Ok(())
    }

    /// Compress and write all complete `BGZF_MAX_UNCOMPRESSED` blocks currently
    /// buffered, keeping any partial trailing block for the next batch.
    pub fn flush_full_blocks(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), String> {
        let n_full = self.pending.len() / BGZF_MAX_UNCOMPRESSED;
        if n_full == 0 {
            return Ok(());
        }
        let full_len = n_full * BGZF_MAX_UNCOMPRESSED;

        if n_full == 1 || pool.is_none() {
            for chunk in self.pending[..full_len].chunks_exact(BGZF_MAX_UNCOMPRESSED) {
                compress_bgzf_block_into(&mut self.single_comp, chunk, &mut self.single_out)?;
                self.writer
                    .write_all(&self.single_out)
                    .map_err(|e| format!("Failed writing BGZF block: {e}"))?;
            }
        } else {
            let level = self.level;
            let chunks: Vec<&[u8]> = self.pending[..full_len]
                .chunks_exact(BGZF_MAX_UNCOMPRESSED)
                .collect();
            let compressed: Vec<Vec<u8>> = pool
                .expect("checked is_some")
                .install(|| {
                    chunks
                        .par_iter()
                        .map_init(
                            || Compressor::new(level),
                            |comp, chunk| {
                                let mut blk = Vec::with_capacity(65_536);
                                compress_bgzf_block_into(comp, chunk, &mut blk)?;
                                Ok::<Vec<u8>, String>(blk)
                            },
                        )
                        .collect::<Result<Vec<Vec<u8>>, String>>()
                })?;
            for blk in &compressed {
                self.writer
                    .write_all(blk)
                    .map_err(|e| format!("Failed writing parallel BGZF block: {e}"))?;
            }
        }

        let rem = self.pending.len() - full_len;
        if rem > 0 {
            self.pending.copy_within(full_len.., 0);
        }
        self.pending.truncate(rem);
        Ok(())
    }

    /// Flush all remaining buffered bytes, append the 28-byte BGZF EOF marker,
    /// and flush the underlying file handle.
    pub fn finish(mut self, pool: Option<&rayon::ThreadPool>) -> Result<(), String> {
        self.flush_full_blocks(pool)?;
        if !self.pending.is_empty() {
            compress_bgzf_block_into(&mut self.single_comp, &self.pending, &mut self.single_out)?;
            self.writer
                .write_all(&self.single_out)
                .map_err(|e| format!("Failed writing final BGZF block: {e}"))?;
            self.pending.clear();
        }
        self.writer
            .write_all(&BGZF_EOF_MARKER)
            .map_err(|e| format!("Failed writing BGZF EOF marker: {e}"))?;
        self.writer
            .flush()
            .map_err(|e| format!("Failed flushing output BAM file: {e}"))?;
        Ok(())
    }
}

/// Optional haplotag list TSV writer supporting plain text and `.gz` outputs.
pub struct HaplotagListWriter {
    writer: BufWriter<File>,
    gzip: bool,
    pending: Vec<u8>,
    comp: Compressor,
    comp_out: Vec<u8>,
}

impl HaplotagListWriter {
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let gzip = path_ref
            .to_str()
            .map(|s| s.ends_with(".gz"))
            .unwrap_or(false);
        let file = File::create(path_ref).map_err(|e| {
            format!(
                "Error while initializing haplotag list output at path: {}\n{}",
                path_ref.display(),
                e
            )
        })?;
        let level = CompressionLvl::new(4).unwrap_or_default();
        let mut this = Self {
            writer: BufWriter::with_capacity(256 * 1024, file),
            gzip,
            pending: Vec::with_capacity(BGZF_MAX_UNCOMPRESSED + 4096),
            comp: Compressor::new(level),
            comp_out: Vec::with_capacity(65_536),
        };
        this.write_bytes(b"#readname\thaplotype\tphaseset\tchromosome\n")?;
        Ok(this)
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.gzip {
            return self
                .writer
                .write_all(bytes)
                .map_err(|e| format!("Failed writing haplotag list: {e}"));
        }
        self.pending.extend_from_slice(bytes);
        while self.pending.len() >= BGZF_MAX_UNCOMPRESSED {
            self.flush_gzip_chunk(BGZF_MAX_UNCOMPRESSED)?;
        }
        Ok(())
    }

    fn flush_gzip_chunk(&mut self, n: usize) -> Result<(), String> {
        let slice = &self.pending[..n];
        let bound = self.comp.gzip_compress_bound(slice.len());
        self.comp_out.resize(bound, 0);
        let written = self
            .comp
            .gzip_compress(slice, &mut self.comp_out)
            .map_err(|e| format!("Failed compressing haplotag list gzip member: {e:?}"))?;
        self.writer
            .write_all(&self.comp_out[..written])
            .map_err(|e| format!("Failed writing gzipped haplotag list: {e}"))?;
        let rem = self.pending.len() - n;
        if rem > 0 {
            self.pending.copy_within(n.., 0);
        }
        self.pending.truncate(rem);
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.gzip && !self.pending.is_empty() {
            let n = self.pending.len();
            self.flush_gzip_chunk(n)?;
        }
        self.writer
            .flush()
            .map_err(|e| format!("Failed flushing haplotag list: {e}"))?;
        Ok(())
    }
}

/// Format a single haplotag-list TSV row into `out`.
#[inline]
pub fn append_haplotag_list_row(
    out: &mut Vec<u8>,
    qname: &[u8],
    assignment: Option<TagAssignment>,
    chrom: &[u8],
) {
    out.extend_from_slice(qname);
    match assignment {
        Some((hp, _pc, ps)) => {
            if hp == 1 {
                out.extend_from_slice(b"\tH1\t");
            } else {
                out.extend_from_slice(b"\tH2\t");
            }
            let mut ps_buf = [0u8; 16];
            let ps_str = format_i32_ascii(ps, &mut ps_buf);
            out.extend_from_slice(ps_str);
            out.push(b'\t');
        }
        None => {
            out.extend_from_slice(b"\tnone\tnone\t");
        }
    }
    out.extend_from_slice(chrom);
    out.push(b'\n');
}

#[inline]
fn format_i32_ascii(val: i32, buf: &mut [u8; 16]) -> &[u8] {
    let mut n = val as i64;
    let neg = n < 0;
    if neg {
        n = -n;
    }
    let mut i = buf.len();
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    if neg {
        i -= 1;
        buf[i] = b'-';
    }
    &buf[i..]
}

/// Probe up to `PROBE_RECORD_LIMIT` records per active contig before opening
/// any output file. Returns `Ok(Some(reason))` if a fallback trigger fires,
/// or `Ok(None)` if the BAM is eligible for single-pass streaming.
fn probe_bam_before_commit(
    reader: &mut BufReader<File>,
    header: &BamHeader,
    index_opt: Option<&BamIndex>,
    active_tids: &[(i32, usize)],
    tid_to_spec: &[Option<usize>],
    ignore_linked_read: bool,
) -> Result<Option<String>, String> {
    let mut rec_buf = Vec::with_capacity(65_536);

    if let Some(index) = index_opt {
        for &(tid, _spec_idx) in active_tids {
            let contig_len = header.contig_len(tid as usize).unwrap_or(0);
            let chunks = index
                .contig_chunks(tid as usize, contig_len)
                .map_err(|e| e.to_string())?;
            if chunks.is_empty() {
                continue;
            }
            let mut probed = 0usize;
            let mut prev_pos: i32 = -1;
            let mut seen_qnames: HashSet<Vec<u8>> = HashSet::with_capacity(PROBE_RECORD_LIMIT);

            'contig_probe: for &(start_coff, start_uoff, end_vpos) in &chunks {
                let mut stream =
                    BgzfStream::new(reader, start_coff, start_uoff, Some(end_vpos), 1, None)
                        .map_err(|e| e.to_string())?;
                while probed < PROBE_RECORD_LIMIT {
                    if !stream
                        .read_record_into(end_vpos, &mut rec_buf)
                        .map_err(|e| e.to_string())?
                    {
                        break;
                    }
                    let view = BamRecordView::parse(&rec_buf).map_err(|e| e.to_string())?;
                    if view.tid != tid {
                        if view.tid < 0 || view.tid > tid {
                            break 'contig_probe;
                        }
                        continue;
                    }
                    if let Some(reason) = check_probe_record(
                        &view,
                        ignore_linked_read,
                        &mut prev_pos,
                        &mut seen_qnames,
                    ) {
                        return Ok(Some(reason));
                    }
                    probed += 1;
                }
                if probed >= PROBE_RECORD_LIMIT {
                    break;
                }
            }
        }
        return Ok(None);
    }

    // Sequential fallback probe (used when no .bai/.csi index exists, e.g. unit tests).
    let Some(first_vpos) = header.first_record_vpos else {
        return Ok(None);
    };
    let mut stream =
        BgzfStream::new_at_vpos(reader, first_vpos, None, 1, None).map_err(|e| e.to_string())?;
    let mut cur_tid: i32 = -2;
    let mut prev_pos: i32 = -1;
    let mut seen_unplaced = false;
    let mut total_probed = 0usize;
    let mut seen_qnames: HashSet<Vec<u8>> = HashSet::with_capacity(PROBE_RECORD_LIMIT);

    while total_probed < PROBE_RECORD_LIMIT {
        if !stream
            .read_record_unbounded(&mut rec_buf)
            .map_err(|e| e.to_string())?
        {
            break;
        }
        let view = BamRecordView::parse(&rec_buf).map_err(|e| e.to_string())?;
        if view.tid < 0 {
            seen_unplaced = true;
            continue;
        }
        if seen_unplaced {
            return Ok(Some(
                "mapped record encountered after unplaced unmapped records".to_string(),
            ));
        }
        if cur_tid >= 0 && view.tid < cur_tid {
            return Ok(Some("BAM contigs are not coordinate-sorted".to_string()));
        }
        if view.tid != cur_tid {
            cur_tid = view.tid;
            prev_pos = -1;
            seen_qnames.clear();
        }
        let tid_idx = view.tid as usize;
        if tid_idx >= tid_to_spec.len() || tid_to_spec[tid_idx].is_none() {
            continue;
        }
        if let Some(reason) =
            check_probe_record(&view, ignore_linked_read, &mut prev_pos, &mut seen_qnames)
        {
            return Ok(Some(reason));
        }
        total_probed += 1;
    }

    Ok(None)
}

#[inline]
fn check_probe_record(
    view: &BamRecordView<'_>,
    ignore_linked_read: bool,
    prev_pos: &mut i32,
    seen_qnames: &mut HashSet<Vec<u8>>,
) -> Option<String> {
    if view.is_paired() {
        return Some("paired reads detected in 256-read probe".to_string());
    }
    if !ignore_linked_read && view.has_bx_tag() {
        return Some("BX linked-read tag detected in 256-read probe".to_string());
    }
    if view.pos >= 0 {
        if *prev_pos >= 0 && view.pos < *prev_pos {
            return Some("unsorted coordinates detected in 256-read probe".to_string());
        }
        *prev_pos = view.pos;
    }
    if view.is_primary() {
        let qname = view.qname_bytes();
        if seen_qnames.contains(qname) {
            return Some("duplicate primary QNAME detected in 256-read probe".to_string());
        }
        seen_qnames.insert(qname.to_vec());
    }
    None
}

struct ChunkOutput {
    bam_bytes: Vec<u8>,
    list_bytes: Vec<u8>,
    n_alignments: u64,
    n_tagged: u64,
    n_multiple_phase_sets: u64,
}

#[allow(clippy::too_many_arguments)]
fn score_and_splice_record(
    raw: &[u8],
    spec: &ContigHaplotagSpec,
    chrom_bytes: &[u8],
    allowed_rgs_set: Option<&HashSet<&[u8]>>,
    mapq_threshold: u8,
    overhang: usize,
    ref_window: &[u8],
    ref_window_start: usize,
    contig_len: usize,
    fasta: &FastaReader,
    want_list: bool,
    scratch: &mut RealignScratch,
    cigar_buf: &mut Vec<u32>,
    obs_buf: &mut Vec<(usize, u8, u16)>,
    out_bam: &mut Vec<u8>,
    out_list: &mut Vec<u8>,
    n_alignments: &mut u64,
    n_tagged: &mut u64,
    n_multiple_phase_sets: &mut u64,
) -> Result<(), String> {
    let view = BamRecordView::parse(raw).map_err(|e| e.to_string())?;
    *n_alignments += 1;

    let mut assignment: Option<TagAssignment> = None;
    if view.is_primary()
        && view.mapq >= mapq_threshold
        && view.l_seq > 0
        && !spec.variants.is_empty()
    {
        let in_sample = match allowed_rgs_set {
            None => true,
            Some(allowed) => view.rg_tag().map(|rg| allowed.contains(rg)).unwrap_or(false),
        };
        if in_sample {
            view.decode_cigar(cigar_buf);
            detect_alleles_for_record(
                &view,
                cigar_buf,
                &spec.variants,
                ref_window,
                ref_window_start,
                contig_len,
                Some((fasta, &spec.chrom)),
                overhang,
                scratch,
                obs_buf,
            )
            .map_err(|e| e.to_string())?;

            let (tag_opt, mult_ps) = score_read_haplotypes(obs_buf, &spec.variants);
            if mult_ps {
                *n_multiple_phase_sets += 1;
            }
            if tag_opt.is_some() {
                *n_tagged += 1;
            }
            assignment = tag_opt;
        }
    }

    splice_bam_record_with_aux_offset(raw, view.aux_offset(), assignment, out_bam)?;

    if want_list && !view.is_secondary() && !view.is_supplementary() {
        append_haplotag_list_row(out_list, view.qname_bytes(), assignment, chrom_bytes);
    }
    Ok(())
}

/// Runtime state shared across batches during a single-pass streaming run.
struct StreamRunState<'a> {
    contigs: &'a [ContigHaplotagSpec],
    tid_to_spec: &'a [Option<usize>],
    include_unmapped: bool,
    allowed_rgs_set: Option<&'a HashSet<&'a [u8]>>,
    mapq_threshold: u8,
    overhang: usize,
    fasta: &'a FastaReader,
    pool: Option<&'a rayon::ThreadPool>,
    eff_threads: usize,
    bgzf_writer: &'a mut ParallelBgzfWriter,
    list_writer: &'a mut Option<HaplotagListWriter>,
    stats: HaplotagStats,
    active_cache_tid: i32,
    window_cache: Option<ContigWindowCache<'a>>,
    seq_scratch: RealignScratch,
    seq_cigar: Vec<u32>,
    seq_obs: Vec<(usize, u8, u16)>,
    seq_bam_buf: Vec<u8>,
    seq_list_buf: Vec<u8>,
}

impl<'a> StreamRunState<'a> {
    fn process_batch(
        &mut self,
        batch: &RawRecordBatch,
        only_tid: Option<i32>,
    ) -> Result<(), String> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }

        // Split the batch into contiguous runs sharing the same `tid`.
        let mut run_start = 0usize;
        while run_start < n {
            let first_rec = batch.get(run_start);
            if first_rec.len() < 4 {
                return Err("Truncated BAM record (< 4 bytes)".to_string());
            }
            let tid = i32::from_le_bytes([
                first_rec[0],
                first_rec[1],
                first_rec[2],
                first_rec[3],
            ]);
            let mut run_end = run_start + 1;
            while run_end < n {
                let rec = batch.get(run_end);
                if rec.len() < 4 {
                    return Err("Truncated BAM record (< 4 bytes)".to_string());
                }
                let next_tid = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                if next_tid != tid {
                    break;
                }
                run_end += 1;
            }

            if let Some(target_tid) = only_tid {
                if tid != target_tid {
                    run_start = run_end;
                    continue;
                }
            }

            self.process_tid_run(batch, tid, run_start, run_end)?;
            run_start = run_end;
        }
        Ok(())
    }

    fn process_tid_run(
        &mut self,
        batch: &RawRecordBatch,
        tid: i32,
        run_start: usize,
        run_end: usize,
    ) -> Result<(), String> {
        // Unplaced unmapped records (tid == -1 / contig "*"): copied verbatim
        // without stripping tags, without incrementing n_alignments, and without
        // writing to haplotag_list (matching shibahap/cli/haplotag.py).
        if tid < 0 {
            if !self.include_unmapped {
                return Ok(());
            }
            self.seq_bam_buf.clear();
            for idx in run_start..run_end {
                write_raw_bam_record_verbatim(batch.get(idx), &mut self.seq_bam_buf)?;
            }
            self.bgzf_writer
                .write_raw_bytes(&self.seq_bam_buf, self.pool)?;
            return Ok(());
        }

        let tid_idx = tid as usize;
        let Some(Some(spec_idx)) = self.tid_to_spec.get(tid_idx).copied() else {
            // Contig skipped (--skip-missing-contigs or excluded by --regions).
            return Ok(());
        };
        let spec = &self.contigs[spec_idx];
        let chrom_bytes = spec.chrom.as_bytes();
        let want_list = self.list_writer.is_some();

        // Fast path when contig has no phased heterozygous variants: strip HP/PC/PS only.
        if spec.variants.is_empty() {
            self.seq_bam_buf.clear();
            self.seq_list_buf.clear();
            for idx in run_start..run_end {
                let raw = batch.get(idx);
                let view = BamRecordView::parse(raw).map_err(|e| e.to_string())?;
                self.stats.n_alignments += 1;
                splice_bam_record_with_aux_offset(raw, view.aux_offset(), None, &mut self.seq_bam_buf)?;
                if want_list && !view.is_secondary() && !view.is_supplementary() {
                    append_haplotag_list_row(
                        &mut self.seq_list_buf,
                        view.qname_bytes(),
                        None,
                        chrom_bytes,
                    );
                }
            }
            self.bgzf_writer
                .write_raw_bytes(&self.seq_bam_buf, self.pool)?;
            if let Some(lw) = self.list_writer.as_mut() {
                lw.write_bytes(&self.seq_list_buf)?;
            }
            return Ok(());
        }

        // Ensure sliding FASTA reference window cache for this contig.
        if self.active_cache_tid != tid || self.window_cache.is_none() {
            let cache = ContigWindowCache::new(self.fasta, &spec.chrom, REF_WINDOW_CHUNK_BYTES)
                .map_err(|e| e.to_string())?;
            self.window_cache = Some(cache);
            self.active_cache_tid = tid;
        }

        // Scan run for min/max start coordinates of eligible primary mapped reads.
        let mut min_pos = usize::MAX;
        let mut max_pos = 0usize;
        for idx in run_start..run_end {
            let raw = batch.get(idx);
            if raw.len() < 32 {
                continue;
            }
            let mapq = raw[9];
            let flag = u16::from_le_bytes([raw[14], raw[15]]);
            if (flag & (0x0004 | 0x0100 | 0x0800)) == 0 && mapq >= self.mapq_threshold {
                let pos = i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                if pos >= 0 {
                    let p = pos as usize;
                    if p < min_pos {
                        min_pos = p;
                    }
                    if p > max_pos {
                        max_pos = p;
                    }
                }
            }
        }

        let cache = self.window_cache.as_mut().expect("just initialized");
        let contig_len = cache.contig_len();
        if min_pos != usize::MAX {
            let last_var_pos = spec
                .variants
                .last()
                .map(|v| v.pos as usize)
                .unwrap_or(0);
            if min_pos <= last_var_pos {
                let req_start = min_pos.saturating_sub(self.overhang + 64);
                let req_end = max_pos
                    .saturating_add(REF_WINDOW_TRAIL_PAD)
                    .min(req_start.saturating_add(REF_WINDOW_MAX_SPAN))
                    .min(contig_len);
                cache
                    .ensure_window(req_start, req_end)
                    .map_err(|e| e.to_string())?;
            }
        }
        let (ref_window, ref_window_start) = cache.window();

        let run_len = run_end - run_start;
        if self.pool.is_none() || run_len < 64 {
            self.seq_bam_buf.clear();
            self.seq_list_buf.clear();
            let mut n_aln = 0u64;
            let mut n_tag = 0u64;
            let mut n_mult = 0u64;
            for idx in run_start..run_end {
                score_and_splice_record(
                    batch.get(idx),
                    spec,
                    chrom_bytes,
                    self.allowed_rgs_set,
                    self.mapq_threshold,
                    self.overhang,
                    ref_window,
                    ref_window_start,
                    contig_len,
                    self.fasta,
                    want_list,
                    &mut self.seq_scratch,
                    &mut self.seq_cigar,
                    &mut self.seq_obs,
                    &mut self.seq_bam_buf,
                    &mut self.seq_list_buf,
                    &mut n_aln,
                    &mut n_tag,
                    &mut n_mult,
                )?;
            }
            self.stats.n_alignments += n_aln;
            self.stats.n_tagged += n_tag;
            self.stats.n_multiple_phase_sets += n_mult;
            self.bgzf_writer
                .write_raw_bytes(&self.seq_bam_buf, self.pool)?;
            if let Some(lw) = self.list_writer.as_mut() {
                lw.write_bytes(&self.seq_list_buf)?;
            }
            return Ok(());
        }

        // Parallel scoring + raw BAM tag splicing across ordered sub-chunks via rayon.
        let n_chunks = (self.eff_threads * 4).min(run_len);
        let chunk_sz = (run_len + n_chunks - 1) / n_chunks;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_chunks);
        let mut s = run_start;
        while s < run_end {
            let e = (s + chunk_sz).min(run_end);
            ranges.push((s, e));
            s = e;
        }

        let allowed_rgs_set = self.allowed_rgs_set;
        let mapq_threshold = self.mapq_threshold;
        let overhang = self.overhang;
        let fasta = self.fasta;
        let pool = self.pool.expect("checked is_some");

        let chunk_outputs: Vec<ChunkOutput> = pool.install(|| {
            ranges
                .par_iter()
                .map_init(
                    || {
                        (
                            RealignScratch::new(),
                            Vec::<u32>::with_capacity(4096),
                            Vec::<(usize, u8, u16)>::with_capacity(64),
                        )
                    },
                    |(scratch, cigar_buf, obs_buf), &(cs, ce)| {
                        let est_bam_bytes = batch.offsets[ce]
                            .saturating_sub(batch.offsets[cs])
                            .saturating_add((ce - cs) * 24);
                        let mut bam_bytes = Vec::with_capacity(est_bam_bytes);
                        let mut list_bytes = if want_list {
                            Vec::with_capacity((ce - cs) * 48)
                        } else {
                            Vec::new()
                        };
                        let mut n_alignments = 0u64;
                        let mut n_tagged = 0u64;
                        let mut n_multiple_phase_sets = 0u64;

                        for idx in cs..ce {
                            score_and_splice_record(
                                batch.get(idx),
                                spec,
                                chrom_bytes,
                                allowed_rgs_set,
                                mapq_threshold,
                                overhang,
                                ref_window,
                                ref_window_start,
                                contig_len,
                                fasta,
                                want_list,
                                scratch,
                                cigar_buf,
                                obs_buf,
                                &mut bam_bytes,
                                &mut list_bytes,
                                &mut n_alignments,
                                &mut n_tagged,
                                &mut n_multiple_phase_sets,
                            )?;
                        }
                        Ok::<ChunkOutput, String>(ChunkOutput {
                            bam_bytes,
                            list_bytes,
                            n_alignments,
                            n_tagged,
                            n_multiple_phase_sets,
                        })
                    },
                )
                .collect::<Result<Vec<ChunkOutput>, String>>()
        })?;

        for co in &chunk_outputs {
            self.stats.n_alignments += co.n_alignments;
            self.stats.n_tagged += co.n_tagged;
            self.stats.n_multiple_phase_sets += co.n_multiple_phase_sets;
            self.bgzf_writer.write_raw_bytes(&co.bam_bytes, Some(pool))?;
            if let Some(lw) = self.list_writer.as_mut() {
                lw.write_bytes(&co.list_bytes)?;
            }
        }
        Ok(())
    }
}

/// Single-pass Rust haplotagging entry point wired to `lib.rs`.
///
/// Streams single-sample diploid coordinate-sorted BAM inputs with a FASTA
/// reference (`--tag-supplementary=skip`), scores primary alignments against
/// phased heterozygous variants in parallel chunks while preserving exact
/// record order, splices `HP`/`PC`/`PS` aux tags directly onto raw BAM bytes,
/// and writes a standard parallel-compressed BGZF BAM (plus optional
/// haplotag-list TSV/gzip).
///
/// Returns `Ok(HaplotagOutcome::Fallback(reason))` BEFORE creating or writing
/// any output file if input/output formats are unsupported or if the 256-read
/// per-contig probe encounters paired reads, BX linked-read tags, unsorted
/// coordinates, or duplicate primary QNAMEs.
#[allow(clippy::too_many_arguments)]
pub fn haplotag_bam_single_pass(
    bam_path: &str,
    output_bam_path: &str,
    fasta_path: &str,
    contigs: &[ContigHaplotagSpec],
    include_unmapped: bool,
    allowed_rgs: Option<&[String]>,
    ignore_linked_read: bool,
    mapq_threshold: u8,
    overhang: u32,
    haplotag_list_path: Option<&str>,
    pg_version: &str,
    pg_command_line: &str,
    pg_vcf_md5: &str,
    threads: usize,
) -> Result<HaplotagOutcome, String> {
    // 1. Validate output format eligibility before opening any output file.
    if output_bam_path.is_empty()
        || output_bam_path == "-"
        || output_bam_path.to_ascii_lowercase().ends_with(".cram")
    {
        return Ok(HaplotagOutcome::Fallback(
            "output format requires Python/pysam writer".to_string(),
        ));
    }
    if let Some(lp) = haplotag_list_path {
        let lower = lp.to_ascii_lowercase();
        if lower.ends_with(".bz2") || lower.ends_with(".xz") {
            return Ok(HaplotagOutcome::Fallback(
                "haplotag list compression requires xopen fallback".to_string(),
            ));
        }
    }

    // 2. Open input BAM and parse header (non-BAM/CRAM returns clean Fallback).
    let in_file = File::open(bam_path)
        .map_err(|e| format!("Error while loading alignment file {bam_path}: {e}"))?;
    let mut reader = BufReader::with_capacity(BAM_READER_BUF_BYTES, in_file);
    let header = match read_bam_header(&mut reader) {
        Ok(h) => h,
        Err(BamIoError::Format(reason)) => {
            return Ok(HaplotagOutcome::Fallback(format!(
                "input is not a standard BAM file: {reason}"
            )));
        }
        Err(err) => return Err(err.to_string()),
    };

    if !header.is_coordinate_sorted {
        return Ok(HaplotagOutcome::Fallback(
            "input BAM header is not SO:coordinate".to_string(),
        ));
    }

    // 3. Map active contigs to BAM tids and verify monotonic header order.
    let mut tid_to_spec: Vec<Option<usize>> = vec![None; header.refs.len()];
    let mut active_tids: Vec<(i32, usize)> = Vec::with_capacity(contigs.len());
    let mut prev_tid: i32 = -1;
    for (spec_idx, spec) in contigs.iter().enumerate() {
        let Some(tid) = header.tid_of(&spec.chrom) else {
            return Ok(HaplotagOutcome::Fallback(format!(
                "contig '{}' not found in BAM header",
                spec.chrom
            )));
        };
        if tid <= prev_tid {
            return Ok(HaplotagOutcome::Fallback(
                "requested contigs are not in strictly increasing BAM header order".to_string(),
            ));
        }
        // Ensure variants are sorted by position for partition_point.
        for w in spec.variants.windows(2) {
            if w[1].pos < w[0].pos {
                return Ok(HaplotagOutcome::Fallback(format!(
                    "variants on contig '{}' are not sorted by position",
                    spec.chrom
                )));
            }
        }
        prev_tid = tid;
        tid_to_spec[tid as usize] = Some(spec_idx);
        active_tids.push((tid, spec_idx));
    }

    // 4. Open reference FASTA and validate active contigs with variants exist.
    let fasta = match FastaReader::open(fasta_path) {
        Ok(f) => f,
        Err(err) => {
            return Ok(HaplotagOutcome::Fallback(format!(
                "FASTA reference unavailable for Rust fast path: {err}"
            )));
        }
    };
    for spec in contigs {
        if !spec.variants.is_empty() && fasta.contig_len(&spec.chrom).is_none() {
            return Ok(HaplotagOutcome::Fallback(format!(
                "contig '{}' missing from reference FASTA",
                spec.chrom
            )));
        }
    }

    // 5. Load optional BAI/CSI index and run the 256-read-per-contig probe BEFORE
    //    creating or touching output_bam_path or haplotag_list_path.
    let index_opt = load_bam_index(bam_path).ok();
    if let Some(reason) = probe_bam_before_commit(
        &mut reader,
        &header,
        index_opt.as_ref(),
        &active_tids,
        &tid_to_spec,
        ignore_linked_read,
    )? {
        return Ok(HaplotagOutcome::Fallback(reason));
    }

    // 6. Probe passed: build thread pool, open output BAM + optional list, write header.
    let pool = build_rayon_pool(threads).map_err(|e| e.to_string())?;
    let eff_threads = pool.as_ref().map(|p| p.current_num_threads()).unwrap_or(1);

    let updated_header_text =
        inject_shibahap_pg_header(&header.header_text, pg_version, pg_command_line, pg_vcf_md5);
    let bam_header_bytes = encode_bam_header_bytes(&updated_header_text, &header.refs);

    let mut bgzf_writer = ParallelBgzfWriter::create(output_bam_path, eff_threads)?;
    bgzf_writer.write_header_bytes(&bam_header_bytes)?;

    let mut list_writer = match haplotag_list_path {
        Some(lp) => Some(HaplotagListWriter::create(lp)?),
        None => None,
    };

    let allowed_rgs_set: Option<HashSet<&[u8]>> =
        allowed_rgs.map(|rgs| rgs.iter().map(|s| s.as_bytes()).collect());

    // 7. Stream and process alignments in bounded-memory parallel batches.
    let max_batch_records = 4096usize;
    let max_batch_bytes = (eff_threads * 1024 * 1024).clamp(1024 * 1024, 8 * 1024 * 1024);
    let mut batch = RawRecordBatch::new();

    let mut state = StreamRunState {
        contigs,
        tid_to_spec: &tid_to_spec,
        include_unmapped,
        allowed_rgs_set: allowed_rgs_set.as_ref(),
        mapq_threshold,
        overhang: overhang as usize,
        fasta: &fasta,
        pool: pool.as_ref(),
        eff_threads,
        bgzf_writer: &mut bgzf_writer,
        list_writer: &mut list_writer,
        stats: HaplotagStats::default(),
        active_cache_tid: -2,
        window_cache: None,
        seq_scratch: RealignScratch::new(),
        seq_cigar: Vec::with_capacity(4096),
        seq_obs: Vec::with_capacity(64),
        seq_bam_buf: Vec::with_capacity(max_batch_bytes + 65_536),
        seq_list_buf: Vec::with_capacity(65_536),
    };

    let use_indexed_subset =
        !include_unmapped && index_opt.is_some() && active_tids.len() < header.refs.len();

    if use_indexed_subset {
        let index = index_opt.as_ref().expect("checked is_some");
        for &(tid, _spec_idx) in &active_tids {
            let contig_len = header.contig_len(tid as usize).unwrap_or(0);
            let chunks = index
                .contig_chunks(tid as usize, contig_len)
                .map_err(|e| e.to_string())?;
            for &(start_coff, start_uoff, end_vpos) in &chunks {
                let mut stream = BgzfStream::new(
                    &mut reader,
                    start_coff,
                    start_uoff,
                    Some(end_vpos),
                    eff_threads,
                    pool.as_ref(),
                )
                .map_err(|e| e.to_string())?;
                loop {
                    let count = stream
                        .read_records_batch(end_vpos, max_batch_records, max_batch_bytes, &mut batch)
                        .map_err(|e| e.to_string())?;
                    if count == 0 {
                        break;
                    }
                    state.process_batch(&batch, Some(tid))?;
                }
            }
        }
    } else if let Some(first_vpos) = header.first_record_vpos {
        let mut stream = BgzfStream::new_at_vpos(
            &mut reader,
            first_vpos,
            None,
            eff_threads,
            pool.as_ref(),
        )
        .map_err(|e| e.to_string())?;
        loop {
            let count = stream
                .read_records_batch(u64::MAX, max_batch_records, max_batch_bytes, &mut batch)
                .map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            state.process_batch(&batch, None)?;
        }
    }

    let final_stats = state.stats;
    drop(state);

    bgzf_writer.finish(pool.as_ref())?;
    if let Some(lw) = list_writer {
        lw.finish()?;
    }

    Ok(HaplotagOutcome::Completed(final_stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bam_io::{
        read_bam_header_from_path, BAM_FDUP, BAM_FPAIRED, BAM_FSECONDARY, BAM_FSUPPLEMENTARY,
        BAM_FUNMAP,
    };
    use libdeflater::Decompressor;
    use std::io::Read;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "shibahap_haplotag_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn base_to_bam4(b: u8) -> u8 {
        match b {
            b'A' | b'a' => 1,
            b'C' | b'c' => 2,
            b'G' | b'g' => 4,
            b'T' | b't' => 8,
            _ => 15,
        }
    }

    fn make_raw_bam_body(
        tid: i32,
        pos: i32,
        mapq: u8,
        flag: u16,
        qname: &[u8],
        cigar: &[u32],
        seq_ascii: &[u8],
        aux: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        let l_read_name = (qname.len() + 1) as u8;
        let n_cigar_op = cigar.len() as u16;
        let l_seq = seq_ascii.len() as u32;
        body.extend_from_slice(&tid.to_le_bytes());
        body.extend_from_slice(&pos.to_le_bytes());
        body.push(l_read_name);
        body.push(mapq);
        body.extend_from_slice(&4680u16.to_le_bytes());
        body.extend_from_slice(&n_cigar_op.to_le_bytes());
        body.extend_from_slice(&flag.to_le_bytes());
        body.extend_from_slice(&l_seq.to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&(-1i32).to_le_bytes());
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(qname);
        body.push(0u8);
        for &c in cigar {
            body.extend_from_slice(&c.to_le_bytes());
        }
        let mut i = 0usize;
        while i < seq_ascii.len() {
            let hi = base_to_bam4(seq_ascii[i]);
            let lo = if i + 1 < seq_ascii.len() {
                base_to_bam4(seq_ascii[i + 1])
            } else {
                0
            };
            body.push((hi << 4) | lo);
            i += 2;
        }
        body.extend(std::iter::repeat(30u8).take(seq_ascii.len()));
        body.extend_from_slice(aux);
        body
    }

    fn write_test_bam(
        path: &Path,
        header_text: &[u8],
        refs: &[(String, u32)],
        records: &[Vec<u8>],
    ) {
        let header_bytes = encode_bam_header_bytes(header_text, refs);
        let mut writer = ParallelBgzfWriter::create(path, 1).unwrap();
        writer.write_header_bytes(&header_bytes).unwrap();
        let mut raw = Vec::new();
        for rec in records {
            write_raw_bam_record_verbatim(rec, &mut raw).unwrap();
        }
        writer.write_raw_bytes(&raw, None).unwrap();
        writer.finish(None).unwrap();
    }

    fn write_test_fasta(dir: &Path, contigs: &[(&str, &[u8])]) -> PathBuf {
        let fa_path = dir.join("ref.fa");
        let fai_path = dir.join("ref.fa.fai");
        let mut fa = Vec::new();
        let mut fai = String::new();
        for &(name, seq) in contigs {
            fa.push(b'>');
            fa.extend_from_slice(name.as_bytes());
            fa.push(b'\n');
            let offset = fa.len();
            let line_bases = 60usize;
            for chunk in seq.chunks(line_bases) {
                fa.extend_from_slice(chunk);
                fa.push(b'\n');
            }
            fai.push_str(&format!(
                "{name}\t{}\t{offset}\t{line_bases}\t{}\n",
                seq.len(),
                line_bases + 1
            ));
        }
        std::fs::write(&fa_path, &fa).unwrap();
        std::fs::write(&fai_path, &fai).unwrap();
        fa_path
    }

    fn read_all_bam_records(path: &Path) -> Vec<Vec<u8>> {
        let f = File::open(path).unwrap();
        let mut reader = BufReader::new(f);
        let hdr = read_bam_header(&mut reader).unwrap();
        let mut out = Vec::new();
        if let Some(vpos) = hdr.first_record_vpos {
            let mut stream = BgzfStream::new_at_vpos(&mut reader, vpos, None, 1, None).unwrap();
            let mut rec = Vec::new();
            while stream.read_record_unbounded(&mut rec).unwrap() {
                out.push(rec.clone());
            }
        }
        out
    }

    fn collect_aux_tags(body: &[u8]) -> Vec<([u8; 2], u8, Vec<u8>)> {
        let aux_off = bam_record_aux_offset(body).unwrap();
        let aux = &body[aux_off..];
        let mut p = 0usize;
        let mut out = Vec::new();
        while p < aux.len() {
            let end = next_aux_field_end(aux, p).unwrap();
            out.push(([aux[p], aux[p + 1]], aux[p + 2], aux[p + 3..end].to_vec()));
            p = end;
        }
        out
    }

    #[test]
    fn test_splice_strips_existing_hp_pc_ps_and_preserves_other_tags() {
        let mut aux = Vec::new();
        aux.extend_from_slice(b"RGZsample1\0");
        append_bam_int_tag(&mut aux, *b"HP", 2);
        append_bam_int_tag(&mut aux, *b"PC", 15);
        aux.extend_from_slice(b"PSZold_ps\0");
        append_bam_int_tag(&mut aux, *b"NM", 3);
        aux.extend_from_slice(b"CGBI");
        aux.extend_from_slice(&1u32.to_le_bytes());
        aux.extend_from_slice(&16u32.to_le_bytes());

        let body = make_raw_bam_body(0, 100, 60, 0, b"read1", &[10 << 4], b"ACGTACGTAC", &aux);
        let core_len = bam_record_aux_offset(&body).unwrap();

        let mut out = Vec::new();
        splice_bam_record_with_tags(&body, Some((1, 90, 16_849_384)), &mut out).unwrap();
        let bsz = u32::from_le_bytes(out[0..4].try_into().unwrap()) as usize;
        assert_eq!(bsz, out.len() - 4);
        let new_body = &out[4..];
        assert_eq!(&new_body[..core_len], &body[..core_len]);

        let tags = collect_aux_tags(new_body);
        let names: Vec<[u8; 2]> = tags.iter().map(|t| t.0).collect();
        assert_eq!(names, vec![*b"RG", *b"NM", *b"CG", *b"HP", *b"PC", *b"PS"]);
        assert_eq!(tags[3], (*b"HP", b'C', vec![1u8]));
        assert_eq!(tags[4], (*b"PC", b'C', vec![90u8]));
        assert_eq!(
            tags[5],
            (*b"PS", b'I', 16_849_384u32.to_le_bytes().to_vec())
        );

        // Strip only (untagged read)
        out.clear();
        splice_bam_record_with_tags(&body, None, &mut out).unwrap();
        let bsz2 = u32::from_le_bytes(out[0..4].try_into().unwrap()) as usize;
        assert_eq!(bsz2, out.len() - 4);
        let tags2 = collect_aux_tags(&out[4..]);
        let names2: Vec<[u8; 2]> = tags2.iter().map(|t| t.0).collect();
        assert_eq!(names2, vec![*b"RG", *b"NM", *b"CG"]);

        // Fast path: record with zero aux tags
        let bare = make_raw_bam_body(0, 100, 60, 0, b"bare", &[10 << 4], b"ACGTACGTAC", &[]);
        out.clear();
        splice_bam_record_with_tags(&bare, Some((2, 300, 500)), &mut out).unwrap();
        let tags3 = collect_aux_tags(&out[4..]);
        assert_eq!(tags3[0], (*b"HP", b'C', vec![2u8]));
        assert_eq!(tags3[1], (*b"PC", b'S', 300u16.to_le_bytes().to_vec()));
        assert_eq!(tags3[2], (*b"PS", b'S', 500u16.to_le_bytes().to_vec()));
    }

    #[test]
    fn test_pg_header_injection_and_dedup() {
        let h0 = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n@CO\tcomment\n";
        let h1 = inject_shibahap_pg_header(h0, "0.2.0rc1", "shibahap haplotag", "deadbeef");
        let s1 = std::str::from_utf8(&h1).unwrap();
        assert!(s1.contains(
            "@PG\tID:shibahap\tPN:shibahap\tVN:0.2.0rc1\tCL:shibahap haplotag\tm5:deadbeef\n"
        ));
        assert!(s1.find("@PG\t").unwrap() < s1.find("@CO\t").unwrap());

        let h2 = inject_shibahap_pg_header(&h1, "0.2.0rc1", "shibahap haplotag2", "cafebabe");
        let s2 = std::str::from_utf8(&h2).unwrap();
        assert!(s2.contains("@PG\tID:shibahap\t"));
        assert!(s2.contains(
            "@PG\tID:shibahap.1\tPN:shibahap\tVN:0.2.0rc1\tCL:shibahap haplotag2\tm5:cafebabe\n"
        ));

        let h3 = inject_shibahap_pg_header(&h2, "0.2.0rc1", "shibahap haplotag3", "01234567");
        let s3 = std::str::from_utf8(&h3).unwrap();
        assert!(s3.contains("@PG\tID:shibahap.2\t"));
    }

    #[test]
    fn test_score_read_haplotypes_exact_tie_breaking() {
        let variants = vec![
            PhasedVariantSpec {
                pos: 100,
                ref_allele: b"A".to_vec(),
                alts: vec![b"C".to_vec()],
                phase_set: 100,
                hap0_allele: 0,
                hap1_allele: 1,
            },
            PhasedVariantSpec {
                pos: 200,
                ref_allele: b"G".to_vec(),
                alts: vec![b"T".to_vec()],
                phase_set: 100,
                hap0_allele: 1,
                hap1_allele: 0,
            },
            PhasedVariantSpec {
                pos: 300,
                ref_allele: b"C".to_vec(),
                alts: vec![b"A".to_vec()],
                phase_set: 300,
                hap0_allele: 0,
                hap1_allele: 1,
            },
        ];

        let (tag, mult) = score_read_haplotypes(&[(0, 0, 30), (1, 1, 30)], &variants);
        assert_eq!(tag, Some((1, 60, 100)));
        assert!(!mult);

        let (tag, mult) = score_read_haplotypes(&[(0, 0, 30), (1, 0, 30)], &variants);
        assert_eq!(tag, None);
        assert!(!mult);

        // First-encountered phase set (100) wins exact max-score tie (30 vs 30).
        let (tag, mult) = score_read_haplotypes(&[(0, 0, 30), (2, 1, 30)], &variants);
        assert_eq!(tag, Some((1, 30, 100)));
        assert!(mult);

        // Multiple phase sets with quality == 0 still counts as multiple_phase_sets.
        let (tag, mult) = score_read_haplotypes(&[(0, 0, 30), (1, 0, 30), (2, 1, 30)], &variants);
        assert_eq!(tag, None);
        assert!(mult);
    }

    #[test]
    fn test_parallel_bgzf_writer_roundtrip_and_eof_marker() {
        let dir = make_temp_dir("bgzf_rt");
        let path = dir.join("out.bam");

        let header_bytes = encode_bam_header_bytes(
            b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n",
            &[("chr1".to_string(), 1000)],
        );

        let mut payload = Vec::with_capacity(220_000);
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..220_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            payload.push((x & 0xff) as u8);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut writer = ParallelBgzfWriter::create(&path, 4).unwrap();
        writer.write_header_bytes(&header_bytes).unwrap();
        writer.write_raw_bytes(&payload, Some(&pool)).unwrap();
        writer.finish(Some(&pool)).unwrap();

        let mut file_bytes = Vec::new();
        File::open(&path)
            .unwrap()
            .read_to_end(&mut file_bytes)
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(file_bytes.len() >= 28);
        assert_eq!(&file_bytes[file_bytes.len() - 28..], &BGZF_EOF_MARKER);

        let mut decomp = Decompressor::new();
        let mut off = 0usize;
        let mut recovered = Vec::new();
        let mut n_blocks = 0usize;
        while off < file_bytes.len() {
            assert!(off + 18 <= file_bytes.len());
            assert_eq!(&file_bytes[off..off + 4], &[0x1f, 0x8b, 0x08, 0x04]);
            assert_eq!(&file_bytes[off + 12..off + 16], &[b'B', b'C', 2, 0]);
            let bsize =
                (u16::from_le_bytes([file_bytes[off + 16], file_bytes[off + 17]]) as usize) + 1;
            let blk = &file_bytes[off..off + bsize];
            let isize_val =
                u32::from_le_bytes(blk[bsize - 4..bsize].try_into().unwrap()) as usize;
            let mut dst = vec![0u8; isize_val.max(8)];
            let got = decomp.gzip_decompress(blk, &mut dst).unwrap();
            assert_eq!(got, isize_val);
            recovered.extend_from_slice(&dst[..got]);
            off += bsize;
            n_blocks += 1;
        }
        assert!(n_blocks >= 5);
        assert_eq!(&recovered[..header_bytes.len()], &header_bytes[..]);
        assert_eq!(&recovered[header_bytes.len()..], &payload[..]);
    }

    #[test]
    fn test_probe_fallback_triggers_without_creating_output() {
        let dir = make_temp_dir("probe_fb");
        let ref_seq = b"ACGT".repeat(100); // 400 bp
        let fa_path = write_test_fasta(&dir, &[("chr1", &ref_seq)]);
        let refs = vec![("chr1".to_string(), ref_seq.len() as u32)];
        let hdr_coord = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:400\n";
        let hdr_unsorted = b"@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:400\n";
        let contigs = vec![ContigHaplotagSpec {
            chrom: "chr1".to_string(),
            variants: vec![PhasedVariantSpec {
                pos: 50,
                ref_allele: vec![ref_seq[50]],
                alts: vec![vec![if ref_seq[50] == b'A' { b'C' } else { b'A' }]],
                phase_set: 50,
                hap0_allele: 0,
                hap1_allele: 1,
            }],
        }];
        let cigar = [40u32 << 4];

        // 1) Paired read triggers fallback before output file creation
        let bam_paired = dir.join("paired.bam");
        let out_paired = dir.join("paired.out.bam");
        let list_paired = dir.join("paired.out.tsv");
        write_test_bam(
            &bam_paired,
            hdr_coord,
            &refs,
            &[make_raw_bam_body(
                0,
                30,
                60,
                BAM_FPAIRED,
                b"r1",
                &cigar,
                &ref_seq[30..70],
                &[],
            )],
        );
        let res = haplotag_bam_single_pass(
            bam_paired.to_str().unwrap(),
            out_paired.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            Some(list_paired.to_str().unwrap()),
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res, HaplotagOutcome::Fallback(_)));
        assert!(!out_paired.exists());
        assert!(!list_paired.exists());

        // 2) BX tag triggers fallback when ignore_linked_read == false,
        //    and succeeds when ignore_linked_read == true.
        let bam_bx = dir.join("bx.bam");
        let out_bx = dir.join("bx.out.bam");
        write_test_bam(
            &bam_bx,
            hdr_coord,
            &refs,
            &[make_raw_bam_body(
                0,
                30,
                60,
                0,
                b"r_bx",
                &cigar,
                &ref_seq[30..70],
                b"BXZACGT-1\0",
            )],
        );
        let res_bx = haplotag_bam_single_pass(
            bam_bx.to_str().unwrap(),
            out_bx.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_bx, HaplotagOutcome::Fallback(_)));
        assert!(!out_bx.exists());

        let res_bx_ignored = haplotag_bam_single_pass(
            bam_bx.to_str().unwrap(),
            out_bx.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            true,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_bx_ignored, HaplotagOutcome::Completed(_)));
        assert!(out_bx.exists());

        // 3) Duplicate primary QNAME triggers fallback, whereas primary + supplementary
        //    with the same QNAME does NOT trigger fallback.
        let bam_dup_qname = dir.join("dup_qname.bam");
        let out_dup_qname = dir.join("dup_qname.out.bam");
        write_test_bam(
            &bam_dup_qname,
            hdr_coord,
            &refs,
            &[
                make_raw_bam_body(0, 30, 60, 0, b"same_q", &cigar, &ref_seq[30..70], &[]),
                make_raw_bam_body(0, 35, 60, 0, b"same_q", &cigar, &ref_seq[35..75], &[]),
            ],
        );
        let res_dup = haplotag_bam_single_pass(
            bam_dup_qname.to_str().unwrap(),
            out_dup_qname.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_dup, HaplotagOutcome::Fallback(_)));
        assert!(!out_dup_qname.exists());

        let bam_prim_supp = dir.join("prim_supp.bam");
        let out_prim_supp = dir.join("prim_supp.out.bam");
        write_test_bam(
            &bam_prim_supp,
            hdr_coord,
            &refs,
            &[
                make_raw_bam_body(0, 30, 60, 0, b"same_q", &cigar, &ref_seq[30..70], &[]),
                make_raw_bam_body(
                    0,
                    35,
                    60,
                    BAM_FSUPPLEMENTARY,
                    b"same_q",
                    &cigar,
                    &ref_seq[35..75],
                    &[],
                ),
            ],
        );
        let res_ps = haplotag_bam_single_pass(
            bam_prim_supp.to_str().unwrap(),
            out_prim_supp.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_ps, HaplotagOutcome::Completed(_)));

        // 4) Unsorted BAM header triggers fallback before output creation
        let bam_unsorted = dir.join("unsorted.bam");
        let out_unsorted = dir.join("unsorted.out.bam");
        write_test_bam(
            &bam_unsorted,
            hdr_unsorted,
            &refs,
            &[make_raw_bam_body(
                0,
                30,
                60,
                0,
                b"r1",
                &cigar,
                &ref_seq[30..70],
                &[],
            )],
        );
        let res_u = haplotag_bam_single_pass(
            bam_unsorted.to_str().unwrap(),
            out_unsorted.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_u, HaplotagOutcome::Fallback(_)));
        assert!(!out_unsorted.exists());

        // 5) Non-BAM (CRAM magic) input triggers clean Fallback (not Err)
        let fake_cram = dir.join("input.cram");
        let out_cram_in = dir.join("cram_in.out.bam");
        std::fs::write(&fake_cram, b"CRAM\x03\x00fake_cram_payload_bytes_here").unwrap();
        let res_cram = haplotag_bam_single_pass(
            fake_cram.to_str().unwrap(),
            out_cram_in.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_cram, HaplotagOutcome::Fallback(_)));
        assert!(!out_cram_in.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_end_to_end_haplotag_single_pass_exact_hp_pc_ps_parity() {
        let dir = make_temp_dir("e2e_parity");

        // Build deterministic 600 bp chr1, 200 bp chr2 (skipped), 200 bp chr3 (no variants).
        let bases = [b'A', b'C', b'G', b'T'];
        let mut chr1 = Vec::with_capacity(600);
        let mut x: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..600 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            chr1.push(bases[(x as usize) & 3]);
        }
        let chr2 = b"ACGT".repeat(50);
        let chr3 = b"TGCA".repeat(50);
        let fa_path = write_test_fasta(&dir, &[("chr1", &chr1), ("chr2", &chr2), ("chr3", &chr3)]);

        // Variants on chr1:
        // v0: SNV at pos 100 (PS=100, 0|1)
        // v1: SNV at pos 140 (PS=100, 1|0)
        // v2: 2bp INS at pos 180 (PS=100, 0|1)
        // v3: SNV at pos 300 (PS=300, 0|1)
        let alt_snv = |b: u8| match b {
            b'A' => b'C',
            b'C' => b'G',
            b'G' => b'T',
            _ => b'A',
        };
        let v0_alt = alt_snv(chr1[100]);
        let v1_alt = alt_snv(chr1[140]);
        let v2_ins = [b'T', b'G'];
        let v3_alt = alt_snv(chr1[300]);

        let variants_chr1 = vec![
            PhasedVariantSpec {
                pos: 100,
                ref_allele: vec![chr1[100]],
                alts: vec![vec![v0_alt]],
                phase_set: 100,
                hap0_allele: 0,
                hap1_allele: 1,
            },
            PhasedVariantSpec {
                pos: 140,
                ref_allele: vec![chr1[140]],
                alts: vec![vec![v1_alt]],
                phase_set: 100,
                hap0_allele: 1,
                hap1_allele: 0,
            },
            PhasedVariantSpec {
                pos: 180,
                ref_allele: vec![chr1[180]],
                alts: vec![vec![chr1[180], v2_ins[0], v2_ins[1]]],
                phase_set: 100,
                hap0_allele: 0,
                hap1_allele: 1,
            },
            PhasedVariantSpec {
                pos: 300,
                ref_allele: vec![chr1[300]],
                alts: vec![vec![v3_alt]],
                phase_set: 300,
                hap0_allele: 0,
                hap1_allele: 1,
            },
        ];

        // Helper to build a read spanning [50..250) on chr1 with chosen alleles for v0,v1,v2
        let build_read_50_250 = |a0: u8, a1: u8, a2: u8| -> (Vec<u8>, Vec<u32>) {
            let mut seq = Vec::new();
            let mut cigar = Vec::new();
            let mut m_run = 0u32;
            for p in 50..250 {
                let b = if p == 100 && a0 == 1 {
                    v0_alt
                } else if p == 140 && a1 == 1 {
                    v1_alt
                } else {
                    chr1[p]
                };
                seq.push(b);
                m_run += 1;
                if p == 180 && a2 == 1 {
                    cigar.push(m_run << 4);
                    m_run = 0;
                    seq.extend_from_slice(&v2_ins);
                    cigar.push((2u32 << 4) | 1); // 2I
                }
            }
            if m_run > 0 {
                cigar.push(m_run << 4);
            }
            (seq, cigar)
        };

        let rg_s1 = b"RGZrg1\0";
        let rg_other = b"RGZrg2\0";
        let mut rg_s1_old_hp = rg_s1.to_vec();
        append_bam_int_tag(&mut rg_s1_old_hp, *b"HP", 2);
        append_bam_int_tag(&mut rg_s1_old_hp, *b"PC", 12);
        append_bam_int_tag(&mut rg_s1_old_hp, *b"PS", 999);

        // H1 read: v0=0, v1=1, v2=0 -> H1 score 90, H2 score 0 -> HP=1, PC=90, PS=100
        let (h1_seq, h1_cig) = build_read_50_250(0, 1, 0);
        // H2 read: v0=1, v1=0, v2=1 -> H1 score 0, H2 score 90 -> HP=2, PC=90, PS=100
        let (h2_seq, h2_cig) = build_read_50_250(1, 0, 1);
        // Tie read covering v0=0 (H1 +30), v1=0 (H2 +30) over [70..160) -> tie, untagged
        let tie_seq = chr1[70..160].to_vec();
        let tie_cig = vec![90u32 << 4];
        // Multi-PS read covering v0=0 (PS100 H1 +30), v1=1 (PS100 H1 +30), v3=1 (PS300 H2 +30)
        // over [80..340): PS 100 max=60 > PS 300 max=30 -> HP=1, PC=60, PS=100, mult_ps=true
        let mut mps_seq = chr1[80..340].to_vec();
        mps_seq[140 - 80] = v1_alt;
        mps_seq[300 - 80] = v3_alt;
        let mps_cig = vec![260u32 << 4];

        let mut records = Vec::new();
        // 0: H1 primary (replaces stale HP/PC/PS)
        records.push(make_raw_bam_body(0, 50, 60, 0, b"r_h1", &h1_cig, &h1_seq, &rg_s1_old_hp));
        // 1: H2 primary with BAM_FDUP set (MUST still be tagged!)
        records.push(make_raw_bam_body(0, 50, 60, BAM_FDUP, b"r_h2_dup", &h2_cig, &h2_seq, rg_s1));
        // 2: Low MAPQ (10 < 20) with stale HP -> stripped
        records.push(make_raw_bam_body(0, 50, 10, 0, b"r_lowq", &h1_cig, &h1_seq, &rg_s1_old_hp));
        // 3: Wrong RG -> stripped
        records.push(make_raw_bam_body(0, 50, 60, 0, b"r_other_rg", &h1_cig, &h1_seq, rg_other));
        // 4: Secondary alignment -> stripped & omitted from haplotag_list
        records.push(make_raw_bam_body(
            0,
            50,
            60,
            BAM_FSECONDARY,
            b"r_sec",
            &h1_cig,
            &h1_seq,
            &rg_s1_old_hp,
        ));
        // 5: Supplementary alignment -> stripped & omitted from haplotag_list
        records.push(make_raw_bam_body(
            0,
            50,
            60,
            BAM_FSUPPLEMENTARY,
            b"r_h1",
            &h1_cig,
            &h1_seq,
            &rg_s1_old_hp,
        ));
        // 6..106: 100 clean H1 reads at pos=50 (keeps BAM strictly coordinate-sorted
        // and exercises rayon parallel chunking >= 64 records!)
        for k in 0..100usize {
            let qn = format!("r_bulk_{k:03}");
            records.push(make_raw_bam_body(
                0,
                50,
                60,
                0,
                qn.as_bytes(),
                &h1_cig,
                &h1_seq,
                rg_s1,
            ));
        }
        // 106: Placed unmapped read on chr1 -> stripped, counted, in haplotag_list
        records.push(make_raw_bam_body(
            0,
            60,
            0,
            BAM_FUNMAP,
            b"r_placed_unmap",
            &[],
            b"ACGTACGT",
            &rg_s1_old_hp,
        ));
        // 107: Ambiguous tie read -> stripped
        records.push(make_raw_bam_body(0, 70, 60, 0, b"r_tie", &tie_cig, &tie_seq, &rg_s1_old_hp));
        // 108: Multi-PS read covering v0=0 (PS100 H1 +30), v1=1 (PS100 H1 +30),
        // v2=0 (PS100 H1 +30), and v3=1 (PS300 H2 +30) -> HP=1, PC=90, PS=100, mult_ps=1
        records.push(make_raw_bam_body(0, 80, 60, 0, b"r_multips", &mps_cig, &mps_seq, rg_s1));
        // Contig chr2 (tid=1): omitted from contigs -> MUST be skipped
        records.push(make_raw_bam_body(
            1,
            10,
            60,
            0,
            b"r_skip_chr2",
            &[40u32 << 4],
            &chr2[10..50],
            rg_s1,
        ));
        // Contig chr3 (tid=2): included with empty variants -> stripped, counted, in list
        records.push(make_raw_bam_body(
            2,
            10,
            60,
            0,
            b"r_chr3_novar",
            &[40u32 << 4],
            &chr3[10..50],
            &rg_s1_old_hp,
        ));
        // Unplaced unmapped (tid=-1): copied VERBATIM (preserving existing HP tag!),
        // NOT counted in n_alignments, NOT in haplotag_list!
        records.push(make_raw_bam_body(
            -1,
            -1,
            0,
            BAM_FUNMAP,
            b"r_unplaced_star",
            &[],
            b"ACGTACGT",
            &rg_s1_old_hp,
        ));

        let in_bam = dir.join("input.bam");
        let header_text = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:600\n@SQ\tSN:chr2\tLN:200\n@SQ\tSN:chr3\tLN:200\n@RG\tID:rg1\tSM:sample1\n@RG\tID:rg2\tSM:sample2\n";
        let refs = vec![
            ("chr1".to_string(), 600),
            ("chr2".to_string(), 200),
            ("chr3".to_string(), 200),
        ];
        write_test_bam(&in_bam, header_text, &refs, &records);

        let contigs = vec![
            ContigHaplotagSpec {
                chrom: "chr1".to_string(),
                variants: variants_chr1,
            },
            ContigHaplotagSpec {
                chrom: "chr3".to_string(),
                variants: Vec::new(),
            },
        ];
        let allowed_rgs = vec!["rg1".to_string()];

        // Run single-threaded (threads=1, plain TSV list) and multi-threaded (threads=4, .gz list)
        let out_bam_t1 = dir.join("out_t1.bam");
        let out_list_t1 = dir.join("list_t1.tsv");
        let out_bam_t4 = dir.join("out_t4.bam");
        let out_list_t4 = dir.join("list_t4.tsv.gz");

        let res_t1 = haplotag_bam_single_pass(
            in_bam.to_str().unwrap(),
            out_bam_t1.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            Some(&allowed_rgs),
            false,
            20,
            10,
            Some(out_list_t1.to_str().unwrap()),
            "0.2.0rc1",
            "shibahap haplotag -t 1",
            "abcdef0123456789",
            1,
        )
        .unwrap();

        let res_t4 = haplotag_bam_single_pass(
            in_bam.to_str().unwrap(),
            out_bam_t4.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            Some(&allowed_rgs),
            false,
            20,
            10,
            Some(out_list_t4.to_str().unwrap()),
            "0.2.0rc1",
            "shibahap haplotag -t 4",
            "abcdef0123456789",
            4,
        )
        .unwrap();

        // Expected counts:
        // chr1: 9 named + 100 bulk = 109; chr2: skipped; chr3: 1; unplaced: not counted -> 110
        // Tagged: r_h1 (1) + r_h2_dup (1) + r_multips (1) + 100 bulk = 103
        // Multi-PS: r_multips = 1
        let expected_stats = HaplotagStats {
            n_alignments: 110,
            n_tagged: 103,
            n_multiple_phase_sets: 1,
        };
        assert_eq!(res_t1, HaplotagOutcome::Completed(expected_stats));
        assert_eq!(res_t4, HaplotagOutcome::Completed(expected_stats));

        // Verify @PG header injection
        let out_hdr = read_bam_header_from_path(out_bam_t1.to_str().unwrap()).unwrap();
        let out_hdr_str = std::str::from_utf8(&out_hdr.header_text).unwrap();
        assert!(out_hdr_str.contains(
            "@PG\tID:shibahap\tPN:shibahap\tVN:0.2.0rc1\tCL:shibahap haplotag -t 1\tm5:abcdef0123456789\n"
        ));

        // Verify BGZF EOF marker on both t1 and t4 outputs
        for p in [&out_bam_t1, &out_bam_t4] {
            let bytes = std::fs::read(p).unwrap();
            assert_eq!(&bytes[bytes.len() - 28..], &BGZF_EOF_MARKER);
        }

        // Verify t1 and t4 produce identical raw BAM records in identical order
        let recs_t1 = read_all_bam_records(&out_bam_t1);
        let recs_t4 = read_all_bam_records(&out_bam_t4);
        assert_eq!(recs_t1.len(), 111); // 110 active + 1 unplaced unmapped
        assert_eq!(recs_t1, recs_t4);

        // Verify exact HP/PC/PS tags per named record
        let get_hp_pc_ps = |raw: &[u8]| -> (Option<i64>, Option<i64>, Option<i64>) {
            let v = BamRecordView::parse(raw).unwrap();
            let aux = v.parse_aux(false);
            let ps_int = match aux.ps {
                Some(crate::bam_io::PsValue::Int(i)) => Some(i),
                _ => None,
            };
            (aux.hp, aux.pc, ps_int)
        };
        assert_eq!(get_hp_pc_ps(&recs_t1[0]), (Some(1), Some(90), Some(100))); // r_h1
        assert_eq!(get_hp_pc_ps(&recs_t1[1]), (Some(2), Some(90), Some(100))); // r_h2_dup
        assert_eq!(get_hp_pc_ps(&recs_t1[2]), (None, None, None)); // r_lowq
        assert_eq!(get_hp_pc_ps(&recs_t1[3]), (None, None, None)); // r_other_rg
        assert_eq!(get_hp_pc_ps(&recs_t1[4]), (None, None, None)); // r_sec
        assert_eq!(get_hp_pc_ps(&recs_t1[5]), (None, None, None)); // r_h1 supp
        assert_eq!(get_hp_pc_ps(&recs_t1[6]), (Some(1), Some(90), Some(100))); // r_bulk_000
        assert_eq!(get_hp_pc_ps(&recs_t1[105]), (Some(1), Some(90), Some(100))); // r_bulk_099
        assert_eq!(get_hp_pc_ps(&recs_t1[106]), (None, None, None)); // r_placed_unmap
        assert_eq!(get_hp_pc_ps(&recs_t1[107]), (None, None, None)); // r_tie
        assert_eq!(get_hp_pc_ps(&recs_t1[108]), (Some(1), Some(90), Some(100))); // r_multips
        assert_eq!(get_hp_pc_ps(&recs_t1[109]), (None, None, None)); // r_chr3_novar
        // Unplaced unmapped copied verbatim (keeps pre-existing HP=2, PC=12, PS=999!)
        assert_eq!(get_hp_pc_ps(&recs_t1[110]), (Some(2), Some(12), Some(999)));

        // Verify plain TSV and gzipped TSV haplotag lists are byte-for-byte identical
        let list_t1_text = std::fs::read_to_string(&out_list_t1).unwrap();
        let list_t4_gz = std::fs::read(&out_list_t4).unwrap();
        let mut decomp = Decompressor::new();
        let mut list_t4_raw = vec![0u8; list_t1_text.len() + 1024];
        let got = decomp.gzip_decompress(&list_t4_gz, &mut list_t4_raw).unwrap();
        list_t4_raw.truncate(got);
        assert_eq!(list_t1_text.as_bytes(), list_t4_raw.as_slice());

        let lines: Vec<&str> = list_t1_text.lines().collect();
        // Header + 110 active records - 2 (r_sec, r_h1 supp) = 109 lines
        assert_eq!(lines.len(), 109);
        assert_eq!(lines[0], "#readname\thaplotype\tphaseset\tchromosome");
        assert_eq!(lines[1], "r_h1\tH1\t100\tchr1");
        assert_eq!(lines[2], "r_h2_dup\tH2\t100\tchr1");
        assert_eq!(lines[3], "r_lowq\tnone\tnone\tchr1");
        assert_eq!(lines[4], "r_other_rg\tnone\tnone\tchr1");
        assert_eq!(lines[5], "r_bulk_000\tH1\t100\tchr1");
        assert_eq!(lines[104], "r_bulk_099\tH1\t100\tchr1");
        assert_eq!(lines[105], "r_placed_unmap\tnone\tnone\tchr1");
        assert_eq!(lines[106], "r_tie\tnone\tnone\tchr1");
        assert_eq!(lines[107], "r_multips\tH1\t100\tchr1");
        assert_eq!(lines[108], "r_chr3_novar\tnone\tnone\tchr3");

        // Verify include_unmapped=false drops tid == -1 unplaced unmapped records.
        let out_bam_nou = dir.join("out_no_unmapped.bam");
        let res_nou = haplotag_bam_single_pass(
            in_bam.to_str().unwrap(),
            out_bam_nou.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            false,
            Some(&allowed_rgs),
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag --regions",
            "abcdef0123456789",
            2,
        )
        .unwrap();
        assert_eq!(res_nou, HaplotagOutcome::Completed(expected_stats));
        let recs_nou = read_all_bam_records(&out_bam_nou);
        assert_eq!(recs_nou.len(), 110);
        assert_eq!(&recs_nou[..], &recs_t1[..110]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_probe_256_record_boundary_and_unsorted_coords() {
        let dir = make_temp_dir("probe_256");
        let ref_seq = b"ACGT".repeat(200); // 800 bp
        let fa_path = write_test_fasta(&dir, &[("chr1", &ref_seq)]);
        let refs = vec![("chr1".to_string(), ref_seq.len() as u32)];
        let hdr = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:800\n";
        let contigs = vec![ContigHaplotagSpec {
            chrom: "chr1".to_string(),
            variants: vec![PhasedVariantSpec {
                pos: 200,
                ref_allele: vec![ref_seq[200]],
                alts: vec![vec![if ref_seq[200] == b'A' { b'C' } else { b'A' }]],
                phase_set: 200,
                hap0_allele: 0,
                hap1_allele: 1,
            }],
        }];
        let cigar = [40u32 << 4];

        // 1) Unsorted coordinates inside an SO:coordinate BAM trigger fallback before output creation.
        let bam_bad_pos = dir.join("bad_pos.bam");
        let out_bad_pos = dir.join("bad_pos.out.bam");
        write_test_bam(
            &bam_bad_pos,
            hdr,
            &refs,
            &[
                make_raw_bam_body(0, 100, 60, 0, b"r1", &cigar, &ref_seq[100..140], &[]),
                make_raw_bam_body(0, 90, 60, 0, b"r2", &cigar, &ref_seq[90..130], &[]),
            ],
        );
        let res_bp = haplotag_bam_single_pass(
            bam_bad_pos.to_str().unwrap(),
            out_bad_pos.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            1,
        )
        .unwrap();
        assert!(matches!(res_bp, HaplotagOutcome::Fallback(_)));
        assert!(!out_bad_pos.exists());

        // 2) Record #256 (0-based index 255) carries a paired flag -> caught by 256-read probe!
        let mut recs_256 = Vec::with_capacity(260);
        for i in 0..260usize {
            let pos = (i as i32) + 10;
            let flag = if i == 255 { BAM_FPAIRED } else { 0 };
            let qn = format!("r_{i:04}");
            recs_256.push(make_raw_bam_body(
                0,
                pos,
                60,
                flag,
                qn.as_bytes(),
                &cigar,
                &ref_seq[pos as usize..(pos as usize) + 40],
                &[],
            ));
        }
        let bam_256 = dir.join("probe256.bam");
        let out_256 = dir.join("probe256.out.bam");
        write_test_bam(&bam_256, hdr, &refs, &recs_256);
        let res_256 = haplotag_bam_single_pass(
            bam_256.to_str().unwrap(),
            out_256.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            2,
        )
        .unwrap();
        assert!(matches!(res_256, HaplotagOutcome::Fallback(_)));
        assert!(!out_256.exists());

        // 3) 300 clean records commit and complete cleanly across parallel threads.
        let mut recs_300 = Vec::with_capacity(300);
        for i in 0..300usize {
            let pos = (i as i32) + 10;
            let qn = format!("r_{i:04}");
            recs_300.push(make_raw_bam_body(
                0,
                pos,
                60,
                0,
                qn.as_bytes(),
                &cigar,
                &ref_seq[pos as usize..(pos as usize) + 40],
                &[],
            ));
        }
        let bam_300 = dir.join("clean300.bam");
        let out_300 = dir.join("clean300.out.bam");
        write_test_bam(&bam_300, hdr, &refs, &recs_300);
        let res_300 = haplotag_bam_single_pass(
            bam_300.to_str().unwrap(),
            out_300.to_str().unwrap(),
            fa_path.to_str().unwrap(),
            &contigs,
            true,
            None,
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "0000",
            4,
        )
        .unwrap();
        assert!(matches!(
            res_300,
            HaplotagOutcome::Completed(HaplotagStats {
                n_alignments: 300,
                ..
            })
        ));
        assert_eq!(read_all_bam_records(&out_300).len(), 300);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pacbio_real_fixture_exact_whatshap_parity() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root");
        let pacbio_dir = repo_root.join("tests/data/pacbio");
        let bam_path = pacbio_dir.join("pacbio.bam");
        let fasta_path = pacbio_dir.join("reference.fasta");
        let vcf_gz_path = pacbio_dir.join("phased.vcf.gz");
        if !bam_path.exists() || !fasta_path.exists() || !vcf_gz_path.exists() {
            return;
        }

        // Inflate all BGZF blocks from phased.vcf.gz using libdeflater and parse phased het variants.
        let vcf_gz_bytes = std::fs::read(&vcf_gz_path).unwrap();
        let mut decomp = Decompressor::new();
        let mut vcf_plain = Vec::new();
        let mut off = 0usize;
        while off < vcf_gz_bytes.len() {
            let bsize = (u16::from_le_bytes([
                vcf_gz_bytes[off + 16],
                vcf_gz_bytes[off + 17],
            ]) as usize)
                + 1;
            let blk = &vcf_gz_bytes[off..off + bsize];
            let isize_val =
                u32::from_le_bytes(blk[bsize - 4..bsize].try_into().unwrap()) as usize;
            if isize_val > 0 {
                let mut dst = vec![0u8; isize_val];
                let got = decomp.gzip_decompress(blk, &mut dst).unwrap();
                vcf_plain.extend_from_slice(&dst[..got]);
            }
            off += bsize;
        }

        let mut variants = Vec::new();
        for line in std::str::from_utf8(&vcf_plain).unwrap().lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            let pos0: u32 = cols[1].parse::<u32>().unwrap() - 1;
            let ref_a = cols[3].as_bytes().to_vec();
            let alts: Vec<Vec<u8>> = cols[4].split(',').map(|s| s.as_bytes().to_vec()).collect();
            let fmt: Vec<&str> = cols[8].split(':').collect();
            let smp: Vec<&str> = cols[9].split(':').collect();
            let gt_idx = fmt.iter().position(|&k| k == "GT").unwrap();
            let ps_idx = fmt.iter().position(|&k| k == "PS");
            let gt = smp[gt_idx];
            if !gt.contains('|') {
                continue;
            }
            let parts: Vec<&str> = gt.split('|').collect();
            if parts.len() != 2 {
                continue;
            }
            let h0: u8 = parts[0].parse().unwrap();
            let h1: u8 = parts[1].parse().unwrap();
            if h0 == h1 {
                continue;
            }
            let ps: i32 = match ps_idx {
                Some(i) if i < smp.len() && smp[i] != "." => smp[i].parse().unwrap(),
                _ => continue,
            };
            variants.push(PhasedVariantSpec {
                pos: pos0,
                ref_allele: ref_a,
                alts,
                phase_set: ps,
                hap0_allele: h0,
                hap1_allele: h1,
            });
        }

        let contigs = vec![ContigHaplotagSpec {
            chrom: "ref".to_string(),
            variants,
        }];
        let allowed_rgs = vec!["1".to_string()];

        let dir = make_temp_dir("pacbio_parity");
        let out_bam = dir.join("pacbio.haplotagged.bam");
        let res = haplotag_bam_single_pass(
            bam_path.to_str().unwrap(),
            out_bam.to_str().unwrap(),
            fasta_path.to_str().unwrap(),
            &contigs,
            true,
            Some(&allowed_rgs),
            false,
            20,
            10,
            None,
            "0.2.0rc1",
            "shibahap haplotag",
            "00000000000000000000000000000000",
            4,
        )
        .unwrap();

        // Exact stock WhatsHap v2.8 counts and per-read (HP, PC, PS) on tests/data/pacbio/pacbio.bam
        assert_eq!(
            res,
            HaplotagOutcome::Completed(HaplotagStats {
                n_alignments: 25,
                n_tagged: 25,
                n_multiple_phase_sets: 0,
            })
        );

        let expected: [(Option<i64>, Option<i64>, Option<i64>); 26] = [
            (Some(1), Some(1410), Some(10854)),
            (Some(1), Some(1110), Some(10854)),
            (Some(2), Some(480), Some(10854)),
            (Some(2), Some(420), Some(10854)),
            (Some(1), Some(1020), Some(10854)),
            (Some(2), Some(600), Some(10854)),
            (Some(2), Some(1320), Some(10854)),
            (Some(1), Some(1320), Some(10854)),
            (Some(1), Some(1260), Some(10854)),
            (Some(1), Some(120), Some(10854)),
            (Some(1), Some(660), Some(10854)),
            (Some(2), Some(360), Some(10854)),
            (Some(1), Some(540), Some(10854)),
            (Some(1), Some(180), Some(10854)),
            (Some(1), Some(240), Some(10854)),
            (Some(2), Some(480), Some(10854)),
            (Some(2), Some(600), Some(10854)),
            (Some(1), Some(540), Some(10854)),
            (Some(2), Some(540), Some(10854)),
            (Some(2), Some(270), Some(10854)),
            (Some(1), Some(150), Some(10854)),
            (Some(1), Some(90), Some(10854)),
            (Some(1), Some(390), Some(10854)),
            (Some(2), Some(300), Some(10854)),
            (Some(1), Some(120), Some(10854)),
            (None, None, None), // unmapped_read (tid == -1)
        ];

        let out_recs = read_all_bam_records(&out_bam);
        assert_eq!(out_recs.len(), expected.len());
        for (i, (raw, &exp)) in out_recs.iter().zip(expected.iter()).enumerate() {
            let v = BamRecordView::parse(raw).unwrap();
            let aux = v.parse_aux(false);
            let ps_int = match aux.ps {
                Some(crate::bam_io::PsValue::Int(val)) => Some(val),
                _ => None,
            };
            assert_eq!(
                (aux.hp, aux.pc, ps_int),
                exp,
                "PacBio read {i} ({}) tag mismatch",
                String::from_utf8_lossy(v.qname_bytes())
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
