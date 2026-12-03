#!/usr/bin/env python3
"""Cross-platform differential parity CI script: ShibaHap vs stock WhatsHap v2.8."""

from __future__ import annotations

import argparse
import gzip
import random
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import pysam

BASES = ("A", "C", "G", "T")
CIGAR_INS = 1
CIGAR_DEL = 2
CIGAR_EQ = 7
CIGAR_DIFF = 8


def append_cigar(ops: List[Tuple[int, int]], op: int, length: int) -> None:
    if length <= 0:
        return
    if ops and ops[-1][0] == op:
        ops[-1] = (op, ops[-1][1] + length)
    else:
        ops.append((op, length))


def other_base(b: str, rng: random.Random) -> str:
    choices = [x for x in BASES if x != b]
    return choices[rng.randrange(3)]


def generate_fixture(out_dir: Path, seed: int = 20261129) -> dict[str, Path]:
    rng = random.Random(seed)
    contig = "chr1"
    contig_len = 500_000
    n_variants = 500
    n_reads = 800
    read_len_ref = 15_000

    ref_list = [BASES[rng.randrange(4)] for _ in range(contig_len)]
    ref_seq = "".join(ref_list)
    fasta_path = out_dir / "ref.fa"
    with open(fasta_path, "w", encoding="utf-8") as fh:
        fh.write(f">{contig}\n")
        for i in range(0, contig_len, 80):
            fh.write(ref_seq[i : i + 80] + "\n")
    pysam.faidx(str(fasta_path))

    step = (contig_len - 10_000) // n_variants
    variants = []
    h1_edits = {}
    h2_edits = {}

    for idx in range(n_variants):
        pos0 = 5_000 + idx * step + rng.randrange(max(1, step - 150))
        r_anchor = ref_list[pos0]
        if rng.random() < 0.85:
            ref_a, alt_a = r_anchor, other_base(r_anchor, rng)
            kind, span_del = "SNV", 0
        else:
            indel_len = rng.randint(1, 3)
            if rng.random() < 0.5:
                ins_seq = "".join(BASES[rng.randrange(4)] for _ in range(indel_len))
                ref_a, alt_a, kind, span_del = r_anchor, r_anchor + ins_seq, "INS", 0
            else:
                del_seq = "".join(ref_list[pos0 + 1 : pos0 + 1 + indel_len])
                ref_a, alt_a, kind, span_del = r_anchor + del_seq, r_anchor, "DEL", indel_len
        h1_alt = rng.randrange(2)
        h2_alt = 1 - h1_alt
        variants.append((pos0, kind, ref_a, alt_a, h1_alt, h2_alt, span_del))
        if h1_alt:
            h1_edits[pos0] = (kind, ref_a, alt_a, span_del)
        if h2_alt:
            h2_edits[pos0] = (kind, ref_a, alt_a, span_del)

    vcf_raw = out_dir / "input.vcf"
    vcf_raw.write_text(
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID={contig},length={contig_len}>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\n"
        + "".join(
            f"{contig}\t{pos0 + 1}\tvar_{i:04d}\t{ref_a}\t{alt_a}\t60\tPASS\t.\tGT\t0/1\n"
            for i, (pos0, _, ref_a, alt_a, _, _, _) in enumerate(variants)
        ),
        encoding="utf-8",
    )
    vcf_gz = out_dir / "input.vcf.gz"
    pysam.tabix_compress(str(vcf_raw), str(vcf_gz), force=True)
    pysam.tabix_index(str(vcf_gz), preset="vcf", force=True)
    vcf_raw.unlink()

    unsorted_bam = out_dir / "reads.unsorted.bam"
    sorted_bam = out_dir / "reads.bam"
    header = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [{"SN": contig, "LN": contig_len}]}
    with pysam.AlignmentFile(unsorted_bam, "wb", header=header) as out_bam:
        for r_idx in range(n_reads):
            hap = 1 if (r_idx % 2 == 0) else 2
            edits = h1_edits if hap == 1 else h2_edits
            start = rng.randrange(500, contig_len - read_len_ref - 500)
            end = start + read_len_ref
            q_chars: List[str] = []
            q_quals: List[int] = []
            cigar: List[Tuple[int, int]] = []
            p = start
            while p < end:
                edit = edits.get(p)
                if edit is not None:
                    kind, ref_a, alt_a, span_del = edit
                    if kind == "SNV":
                        q_chars.append(alt_a)
                        q_quals.append(30)
                        append_cigar(cigar, CIGAR_DIFF, 1)
                        p += 1
                    elif kind == "INS":
                        q_chars.append(alt_a[0])
                        q_quals.append(30)
                        append_cigar(cigar, CIGAR_EQ, 1)
                        for b in alt_a[1:]:
                            q_chars.append(b)
                            q_quals.append(30)
                        append_cigar(cigar, CIGAR_INS, len(alt_a) - 1)
                        p += 1
                    else:
                        if p + 1 + span_del <= end:
                            q_chars.append(ref_a[0])
                            q_quals.append(30)
                            append_cigar(cigar, CIGAR_EQ, 1)
                            append_cigar(cigar, CIGAR_DEL, span_del)
                            p += 1 + span_del
                        else:
                            q_chars.append(ref_list[p])
                            q_quals.append(30)
                            append_cigar(cigar, CIGAR_EQ, 1)
                            p += 1
                    continue
                if rng.random() < 0.004:
                    q_chars.append(other_base(ref_list[p], rng))
                    q_quals.append(15)
                    append_cigar(cigar, CIGAR_DIFF, 1)
                else:
                    q_chars.append(ref_list[p])
                    q_quals.append(30)
                    append_cigar(cigar, CIGAR_EQ, 1)
                p += 1
            seg = pysam.AlignedSegment()
            seg.query_name = f"read_{r_idx:04d}_H{hap}"
            seg.flag = 0 if (r_idx % 4 < 2) else 16
            seg.reference_id = 0
            seg.reference_start = start
            seg.mapping_quality = 60
            seg.cigar = cigar
            seg.query_sequence = "".join(q_chars)
            seg.query_qualities = pysam.qualitystring_to_array("".join(chr(q + 33) for q in q_quals))
            seg.set_tag("RG", "synth1")
            out_bam.write(seg)

    pysam.sort("-o", str(sorted_bam), str(unsorted_bam))
    unsorted_bam.unlink()
    pysam.index(str(sorted_bam))
    return {"fasta": fasta_path, "vcf": vcf_gz, "bam": sorted_bam}


def compare_vcfs(a: Path, b: Path) -> int:
    def lines(path: Path) -> list[str]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            return [ln.rstrip("\n") for ln in fh if not ln.startswith("#")]

    la, lb = lines(a), lines(b)
    assert len(la) == len(lb) == 500, f"Unexpected VCF record count: {len(la)} vs {len(lb)}"
    diffs = sum(1 for x, y in zip(la, lb) if x != y)
    assert diffs == 0, f"VCF parity failure: {diffs} diffs"
    return len(la)


def compare_bams(a: Path, b: Path) -> int:
    count = 0
    with pysam.AlignmentFile(str(a), "rb") as fa, pysam.AlignmentFile(str(b), "rb") as fb:
        it_a = iter(fa.fetch(until_eof=True))
        it_b = iter(fb.fetch(until_eof=True))
        while True:
            ra = next(it_a, None)
            rb = next(it_b, None)
            if ra is None and rb is None:
                break
            assert ra is not None and rb is not None, f"Record count mismatch at {count}"
            count += 1
            assert (
                ra.query_name,
                ra.flag,
                ra.reference_id,
                ra.reference_start,
                ra.mapping_quality,
                ra.cigarstring,
                ra.query_sequence,
                sorted(ra.get_tags()),
            ) == (
                rb.query_name,
                rb.flag,
                rb.reference_id,
                rb.reference_start,
                rb.mapping_quality,
                rb.cigarstring,
                rb.query_sequence,
                sorted(rb.get_tags()),
            ), f"BAM mismatch on record {count} ({ra.query_name})"
    assert count == 800, f"Expected 800 BAM records, got {count}"
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shibahap", default="shibahap")
    parser.add_argument("--whatshap", default="whatshap")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fx = generate_fixture(work)
        s_vcf = work / "shibahap.vcf.gz"
        w_vcf = work / "whatshap.vcf.gz"
        s_snv = work / "shibahap.snv.vcf.gz"
        w_snv = work / "whatshap.snv.vcf.gz"
        s_bam = work / "shibahap.bam"
        w_bam = work / "whatshap.bam"

        for tool, out in ((args.whatshap, w_vcf), (args.shibahap, s_vcf)):
            subprocess.run(
                [tool, "phase", "--ignore-read-groups", "--reference", str(fx["fasta"]), "-o", str(out), str(fx["vcf"]), str(fx["bam"])],
                check=True,
                capture_output=True,
                text=True,
            )
        n_var = compare_vcfs(w_vcf, s_vcf)

        for tool, out in ((args.whatshap, w_snv), (args.shibahap, s_snv)):
            subprocess.run(
                [tool, "phase", "--ignore-read-groups", "--only-snvs", "--reference", str(fx["fasta"]), "-o", str(out), str(fx["vcf"]), str(fx["bam"])],
                check=True,
                capture_output=True,
                text=True,
            )
        n_snv = compare_vcfs(w_snv, s_snv)

        pysam.tabix_index(str(w_vcf), preset="vcf", force=True)
        for tool, out in ((args.whatshap, w_bam), (args.shibahap, s_bam)):
            subprocess.run(
                [tool, "haplotag", "--ignore-read-groups", "--reference", str(fx["fasta"]), "--output-threads", "2", "-o", str(out), str(w_vcf), str(fx["bam"])],
                check=True,
                capture_output=True,
                text=True,
            )
        n_bam = compare_bams(w_bam, s_bam)
        print(
            f"ShibaHap differential parity PASS: {n_var} phase VCF records, "
            f"{n_snv} --only-snvs VCF records, {n_bam} haplotag BAM records, 0 diffs."
        )


if __name__ == "__main__":
    main()
