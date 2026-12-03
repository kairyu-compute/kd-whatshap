//! PyO3 `cp311-abi3` Rust acceleration core for ShibaHap 0.2.0rc1.

pub mod bam_io;
pub mod dp;
pub mod haplotag;
pub mod realign;

#[cfg(feature = "extension-module")]
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;
#[cfg(feature = "extension-module")]
use pyo3::types::PyDict;

#[cfg(feature = "extension-module")]
use crate::dp::{solve_single_diploid_dp, SingleDiploidDpResult};
#[cfg(feature = "extension-module")]
use crate::haplotag::{
    haplotag_bam_single_pass, ContigHaplotagSpec, HaplotagOutcome, PhasedVariantSpec,
};
#[cfg(feature = "extension-module")]
use crate::realign::{extract_read_alleles_bam, ExtractedReads, RealignError, VariantSpec};

#[inline]
pub const fn have_neon_native() -> bool {
    cfg!(all(target_arch = "aarch64", not(feature = "disable-neon")))
}

#[inline]
pub const fn cpu_target_native() -> &'static str {
    match option_env!("SHIBAHAP_RUST_CPU_TARGET") {
        Some(target) => target,
        None => "portable",
    }
}

#[cfg(feature = "extension-module")]
type ExtractedReadMetaTuple = (
    Vec<String>,
    Vec<u8>,
    Vec<i32>,
    Vec<i32>,
    Vec<u8>,
    Vec<String>,
    Vec<i32>,
    Vec<i32>,
);

#[cfg(feature = "extension-module")]
type ExtractedReadObsTuple = (Vec<u32>, Vec<u32>, Vec<u8>, Vec<u16>, usize);

#[cfg(feature = "extension-module")]
type ExtractedReadsTuple = (ExtractedReadMetaTuple, ExtractedReadObsTuple);

#[cfg(feature = "extension-module")]
type ContigVariantsInput = (
    String,
    Vec<u32>,
    Vec<String>,
    Vec<Vec<String>>,
    Vec<i32>,
    Vec<u8>,
    Vec<u8>,
);

#[cfg(feature = "extension-module")]
#[pyfunction]
fn have_neon() -> bool {
    have_neon_native()
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn cpu_target() -> &'static str {
    cpu_target_native()
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn backend_metadata<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("engine", "rust-abi3")?;
    d.set_item("abi", "cp311-abi3")?;
    d.set_item("neon", have_neon_native())?;
    d.set_item("cpu_target", cpu_target_native())?;
    d.set_item("crate_version", env!("CARGO_PKG_VERSION"))?;
    Ok(d)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_read_alleles_bam_native(
    py: Python<'_>,
    bam_path: String,
    fasta_path: String,
    chromosome: String,
    regions: Option<Vec<(u32, Option<u32>)>>,
    allowed_rgs: Option<Vec<String>>,
    variant_positions: Vec<u32>,
    variant_refs: Vec<String>,
    variant_alts: Vec<Vec<String>>,
    mapq_threshold: u8,
    overhang: u32,
    include_duplicates: bool,
    use_supplementary: bool,
    threads: usize,
) -> PyResult<ExtractedReadsTuple> {
    if variant_positions.len() != variant_refs.len()
        || variant_positions.len() != variant_alts.len()
    {
        return Err(PyValueError::new_err(
            "variant_positions, variant_refs, and variant_alts must have equal length",
        ));
    }
    let variants: Vec<VariantSpec> = variant_positions
        .into_iter()
        .zip(variant_refs)
        .zip(variant_alts)
        .map(|((pos, ref_allele), alts)| VariantSpec {
            pos,
            ref_allele: ref_allele.into_bytes(),
            alts: alts.into_iter().map(String::into_bytes).collect(),
        })
        .collect();

    let res: Result<ExtractedReads, RealignError> = py.detach(|| {
        extract_read_alleles_bam(
            &bam_path,
            &fasta_path,
            &chromosome,
            regions.as_deref(),
            allowed_rgs.as_deref(),
            &variants,
            mapq_threshold,
            overhang,
            include_duplicates,
            use_supplementary,
            threads,
        )
    });

    match res {
        Ok(out) => Ok((
            (
                out.qnames,
                out.mapqs,
                out.ref_starts,
                out.ref_ends,
                out.flags,
                out.bx_tags,
                out.hp_tags,
                out.ps_tags,
            ),
            (
                out.obs_offsets,
                out.obs_var_indices,
                out.obs_alleles,
                out.obs_qualities,
                out.n_supplementary,
            ),
        )),
        Err(RealignError::Io(msg)) => Err(PyOSError::new_err(msg)),
        Err(RealignError::Value(msg)) => Err(PyValueError::new_err(msg)),
    }
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_single_diploid_dp_native(
    py: Python<'_>,
    positions: Vec<u32>,
    genotypes: Vec<u8>,
    recombination_costs: Vec<u32>,
    read_offsets: Vec<u32>,
    read_var_indices: Vec<u32>,
    read_alleles: Vec<u8>,
    read_qualities: Vec<u32>,
    threads: usize,
) -> PyResult<(Vec<u8>, Vec<u8>, Vec<u32>, u64, Vec<u8>)> {
    let res: Result<SingleDiploidDpResult, String> = py.detach(|| {
        solve_single_diploid_dp(
            &positions,
            &genotypes,
            &recombination_costs,
            &read_offsets,
            &read_var_indices,
            &read_alleles,
            &read_qualities,
            threads,
        )
    });
    match res {
        Ok(out) => Ok((
            out.hap0_alleles,
            out.hap1_alleles,
            out.qualities,
            out.optimal_cost,
            out.optimal_partitioning,
        )),
        Err(msg) => Err(PyValueError::new_err(msg)),
    }
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn haplotag_bam_single_pass_native(
    py: Python<'_>,
    bam_path: String,
    output_bam_path: String,
    fasta_path: String,
    contig_variants: Vec<ContigVariantsInput>,
    include_unmapped: bool,
    allowed_rgs: Option<Vec<String>>,
    ignore_linked_read: bool,
    mapq_threshold: u8,
    overhang: u32,
    haplotag_list_path: Option<String>,
    pg_version: String,
    pg_command_line: String,
    pg_vcf_md5: String,
    threads: usize,
) -> PyResult<(bool, u64, u64, u64, String)> {
    let mut contigs = Vec::with_capacity(contig_variants.len());
    for (chrom, positions, refs, alts, phase_sets, hap0, hap1) in contig_variants {
        let n = positions.len();
        if refs.len() != n
            || alts.len() != n
            || phase_sets.len() != n
            || hap0.len() != n
            || hap1.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "mismatched variant array lengths for contig {chrom}"
            )));
        }
        let mut variants = Vec::with_capacity(n);
        for (((((pos, ref_allele), alt_list), phase_set), hap0_allele), hap1_allele) in positions
            .into_iter()
            .zip(refs)
            .zip(alts)
            .zip(phase_sets)
            .zip(hap0)
            .zip(hap1)
        {
            variants.push(PhasedVariantSpec {
                pos,
                ref_allele: ref_allele.into_bytes(),
                alts: alt_list.into_iter().map(String::into_bytes).collect(),
                phase_set,
                hap0_allele,
                hap1_allele,
            });
        }
        contigs.push(ContigHaplotagSpec { chrom, variants });
    }

    let res = py.detach(|| {
        haplotag_bam_single_pass(
            &bam_path,
            &output_bam_path,
            &fasta_path,
            &contigs,
            include_unmapped,
            allowed_rgs.as_deref(),
            ignore_linked_read,
            mapq_threshold,
            overhang,
            haplotag_list_path.as_deref(),
            &pg_version,
            &pg_command_line,
            &pg_vcf_md5,
            threads,
        )
    });

    match res {
        Ok(HaplotagOutcome::Completed(stats)) => Ok((
            true,
            stats.n_alignments,
            stats.n_tagged,
            stats.n_multiple_phase_sets,
            String::new(),
        )),
        Ok(HaplotagOutcome::Fallback(reason)) => Ok((false, 0, 0, 0, reason)),
        Err(msg) => Err(PyRuntimeError::new_err(msg)),
    }
}

#[cfg(feature = "extension-module")]
#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(have_neon, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_target, m)?)?;
    m.add_function(wrap_pyfunction!(backend_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(extract_read_alleles_bam_native, m)?)?;
    m.add_function(wrap_pyfunction!(solve_single_diploid_dp_native, m)?)?;
    m.add_function(wrap_pyfunction!(haplotag_bam_single_pass_native, m)?)?;
    Ok(())
}
