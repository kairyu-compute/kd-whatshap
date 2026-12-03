"""Identity, side-by-side isolation, extension linkage, Rust ABI, and parity checks for ShibaHap."""

from __future__ import annotations

import gzip
import importlib
import importlib.metadata
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import pysam

from shibahap._version import UPSTREAM_COMMIT, UPSTREAM_VERSION, __version__
from shibahap.variants import ChunkedReference


def test_shibahap_version_banner_and_metadata(tmp_path: Path) -> None:
    assert __version__ == "0.2.0rc1"
    assert UPSTREAM_VERSION == "2.8"
    assert len(UPSTREAM_COMMIT) == 40
    res = subprocess.run(
        [sys.executable, "-m", "shibahap", "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout.strip()
    assert "ShibaHap 0.2.0rc1" in out
    assert "WhatsHap 2.8" in out
    cli_bin = Path(sys.executable).parent / "shibahap"
    res_cli = subprocess.run([str(cli_bin), "--version"], capture_output=True, text=True, check=True)
    assert res_cli.stdout.strip() == out


def test_side_by_side_distribution_isolation() -> None:
    dist = importlib.metadata.distribution("shibahap")
    files = [str(f).replace("\\", "/") for f in (dist.files or [])]
    assert files, "Expected installed file manifest for shibahap"
    assert any(f.startswith("shibahap/") or "shibahap/" in f for f in files)
    assert not any(
        f.startswith("whatshap/") or f.endswith("/whatshap") for f in files
    ), f"Namespace collision detected: {files[:10]}"


def test_compiled_extensions_import_and_lack_libhts() -> None:
    ext_names = [
        "shibahap._rust_core",
        "shibahap.core",
        "shibahap.polyphase.solver",
        "shibahap.readselect",
        "shibahap.priorityqueue",
        "shibahap.align",
        "shibahap._variants",
    ]
    sys_name = platform.system()
    for mod_name in ext_names:
        mod = importlib.import_module(mod_name)
        ext_path = Path(mod.__file__)
        assert ext_path.exists(), f"Missing binary module {ext_path}"
        if sys_name == "Darwin":
            out = subprocess.run(
                ["otool", "-L", str(ext_path)], capture_output=True, text=True, check=True
            ).stdout
        elif sys_name == "Linux":
            out = subprocess.run(
                ["ldd", str(ext_path)], capture_output=True, text=True, check=True
            ).stdout
        else:
            out = ""
        assert "libhts" not in out, f"Unexpected libhts dynamic link in {ext_path}: {out}"


def test_rust_core_metadata_and_abi() -> None:
    rust_core = importlib.import_module("shibahap._rust_core")
    meta = rust_core.backend_metadata()
    assert meta["engine"] == "rust-abi3"
    assert meta["abi"] == "cp311-abi3"
    assert meta["crate_version"] == "0.2.0-rc.1"
    assert isinstance(meta["neon"], bool)
    assert meta["neon"] == rust_core.have_neon()
    assert isinstance(meta["cpu_target"], str) and meta["cpu_target"]
    assert meta["cpu_target"] == rust_core.cpu_target()
    ext_name = Path(rust_core.__file__).name
    if platform.system() in ("Darwin", "Linux"):
        assert "abi3" in ext_name, f"Expected abi3 wheel extension name, got {ext_name}"


def test_chunked_reference_matches_full_string_across_boundaries() -> None:
    rng = random.Random(42)
    chunk_size = 64
    seq = "".join("ACGT"[rng.randrange(4)] for _ in range(250))

    class FakeRecord:
        def __len__(self) -> int:
            return len(seq)

        def __getitem__(self, item):
            return seq[item]

    cref = ChunkedReference(FakeRecord(), chunk_size=chunk_size)
    assert len(cref) == len(seq)
    for _ in range(200):
        a = rng.randint(-10, len(seq) + 5)
        b = rng.randint(-10, len(seq) + 5)
        assert cref[a:b] == seq[a:b]
    for idx in (0, 63, 64, 65, 127, 128, -1, -65):
        assert cref[idx] == seq[idx]
    assert cref[10:180:3] == seq[10:180:3]
    assert cref[100:50] == ""


def test_rust_vs_force_python_phase_and_haplotag_parity(tmp_path: Path) -> None:
    rng = random.Random(20260201)
    bases = ("A", "C", "G", "T")
    contig = "chr1"
    contig_len = 60_000
    n_variants = 40
    n_reads = 60
    read_span = 8_000

    ref_list = [bases[rng.randrange(4)] for _ in range(contig_len)]
    ref_seq = "".join(ref_list)
    fasta = tmp_path / "ref.fa"
    with open(fasta, "w", encoding="utf-8") as fh:
        fh.write(f">{contig}\n")
        for i in range(0, contig_len, 80):
            fh.write(ref_seq[i : i + 80] + "\n")
    pysam.faidx(str(fasta))

    h1_edits: dict[int, tuple[str, str]] = {}
    h2_edits: dict[int, tuple[str, str]] = {}
    vcf_in = tmp_path / "variants.vcf"
    step = (contig_len - 4_000) // n_variants
    with open(vcf_in, "w", encoding="utf-8") as vfh:
        vfh.write("##fileformat=VCFv4.2\n")
        vfh.write(f"##contig=<ID={contig},length={contig_len}>\n")
        vfh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        vfh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\n")
        for idx in range(n_variants):
            pos0 = 2_000 + idx * step + rng.randrange(max(1, step - 100))
            anchor = ref_list[pos0]
            if idx % 5 == 0:
                ref_a = "".join(ref_list[pos0 : pos0 + 3])
                alt_a = anchor
            elif idx % 5 == 1:
                ref_a = anchor
                alt_a = anchor + "AT"
            else:
                ref_a = anchor
                alt_a = [b for b in bases if b != anchor][rng.randrange(3)]
            if rng.random() < 0.5:
                h1_edits[pos0] = (ref_a, alt_a)
            else:
                h2_edits[pos0] = (ref_a, alt_a)
            vfh.write(f"{contig}\t{pos0 + 1}\t.\t{ref_a}\t{alt_a}\t60\tPASS\t.\tGT\t0/1\n")

    raw_bam = tmp_path / "unsorted.bam"
    bam = tmp_path / "reads.bam"
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": contig, "LN": contig_len}],
        "RG": [{"ID": "rg1", "SM": "SAMPLE1"}],
    }
    with pysam.AlignmentFile(str(raw_bam), "wb", header=header) as out_bam:
        for r_idx in range(n_reads):
            hap = 1 if (r_idx % 2 == 0) else 2
            edits = h1_edits if hap == 1 else h2_edits
            start = rng.randrange(500, contig_len - read_span - 500)
            end = start + read_span
            q_chars: list[str] = []
            q_quals: list[int] = []
            cigar: list[tuple[int, int]] = []

            def add_op(op: int, length: int) -> None:
                if length <= 0:
                    return
                if cigar and cigar[-1][0] == op:
                    cigar[-1] = (op, cigar[-1][1] + length)
                else:
                    cigar.append((op, length))

            p = start
            while p < end:
                if p in edits and p + len(edits[p][0]) <= end:
                    ref_a, alt_a = edits[p]
                    if len(ref_a) == 1 and len(alt_a) == 1:
                        q_chars.append(alt_a)
                        q_quals.append(30)
                        add_op(8, 1)
                        p += 1
                    elif len(alt_a) > len(ref_a):
                        ins_len = len(alt_a) - len(ref_a)
                        q_chars.extend(alt_a)
                        q_quals.extend([30] * len(alt_a))
                        add_op(7, 1)
                        add_op(1, ins_len)
                        p += 1
                    else:
                        del_len = len(ref_a) - len(alt_a)
                        q_chars.append(alt_a)
                        q_quals.append(30)
                        add_op(7, 1)
                        add_op(2, del_len)
                        p += len(ref_a)
                    continue
                q_chars.append(ref_list[p])
                q_quals.append(30)
                add_op(7, 1)
                p += 1

            seg = pysam.AlignedSegment()
            seg.query_name = f"read_{r_idx:04d}_H{hap}"
            seg.flag = 0 if (r_idx % 4 < 2) else 16
            seg.reference_id = 0
            seg.reference_start = start
            seg.mapping_quality = 60
            seg.cigar = cigar
            seg.query_sequence = "".join(q_chars)
            seg.query_qualities = pysam.qualitystring_to_array(
                "".join(chr(q + 33) for q in q_quals)
            )
            seg.set_tag("RG", "rg1")
            out_bam.write(seg)

    pysam.sort("-o", str(bam), str(raw_bam))
    raw_bam.unlink()
    pysam.index(str(bam))

    rust_vcf = tmp_path / "rust.vcf.gz"
    py_vcf = tmp_path / "py.vcf.gz"
    rust_bam = tmp_path / "rust.haplotag.bam"
    py_bam = tmp_path / "py.haplotag.bam"
    rust_list = tmp_path / "rust.list.tsv"
    py_list = tmp_path / "py.list.tsv"

    env_rust = os.environ.copy()
    env_rust.pop("SHIBAHAP_FORCE_PYTHON", None)
    env_py = os.environ.copy()
    env_py["SHIBAHAP_FORCE_PYTHON"] = "1"

    for out_vcf, env in ((rust_vcf, env_rust), (py_vcf, env_py)):
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "shibahap",
                "phase",
                "--reference",
                str(fasta),
                "-o",
                str(out_vcf),
                str(vcf_in),
                str(bam),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"shibahap phase failed:\n{res.stderr}"

    def vcf_records(path: Path) -> list[str]:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return [ln.rstrip("\n") for ln in fh if not ln.startswith("#")]

    rust_recs = vcf_records(rust_vcf)
    py_recs = vcf_records(py_vcf)
    assert len(rust_recs) == n_variants
    assert rust_recs == py_recs

    pysam.tabix_index(str(rust_vcf), preset="vcf", force=True)

    for out_bam, out_list, env in (
        (rust_bam, rust_list, env_rust),
        (py_bam, py_list, env_py),
    ):
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "shibahap",
                "haplotag",
                "--reference",
                str(fasta),
                "--output-threads",
                "2",
                "--output-haplotag-list",
                str(out_list),
                "-o",
                str(out_bam),
                str(rust_vcf),
                str(bam),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"shibahap haplotag failed:\n{res.stderr}"

    with (
        pysam.AlignmentFile(str(rust_bam), "rb") as fa,
        pysam.AlignmentFile(str(py_bam), "rb") as fb,
    ):
        pg_ids = [pg["ID"] for pg in fa.header.to_dict().get("PG", [])]
        assert "shibahap" in pg_ids
        recs_a = list(fa.fetch(until_eof=True))
        recs_b = list(fb.fetch(until_eof=True))
        assert len(recs_a) == len(recs_b) == n_reads
        n_tagged = 0
        for ra, rb in zip(recs_a, recs_b):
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
            )
            if ra.has_tag("HP"):
                n_tagged += 1
        assert n_tagged > 0

    assert rust_list.read_text(encoding="utf-8") == py_list.read_text(encoding="utf-8")
