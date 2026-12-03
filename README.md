# ShibaHap (`0.2.0rc1`)

**Rust-accelerated, memory- and speed-optimized, cross-platform derivative of WhatsHap `v2.8` (Kairyu Bio / Kairyu Compute).**

Status: **Open-source release candidate (`0.2.0rc1`).**

ShibaHap installs cleanly side-by-side with upstream `whatshap==2.8` under its own package (`shibahap`) and CLI entrypoint (`shibahap`). It preserves identical VCF phasing calls and BAM/CRAM haplotype tags (`HP`, `PC`, `PS`), with `@PG ID:shibahap` as the sole intentional BAM header difference.

## Key improvements in 0.2.0rc1

1. **PyO3 `cp311-abi3` Rust data plane (`shibahap._rust_core`, `crates/shibahap-core`)**: Implements native parallel `libdeflater` + `rayon` BGZF BAM streaming and zero-copy BAM parsing (`bam_io.rs`), exact Myers 64-bit realignment and windowed `.fai`/`.gzi` FASTA access (`realign.rs`), Gray-code single-diploid MEC DP with ARM64 NEON kernels and exact scalar fallback (`dp.rs`), and single-pass raw-record haplotagging with parallel BGZF BAM output (`haplotag.rs`).
2. **Automatic fallback and `SHIBAHAP_FORCE_PYTHON=1` escape hatch**: Retains all six C++/Cython extensions (`shibahap.core`, `shibahap.polyphase.solver`, `shibahap.readselect`, `shibahap.priorityqueue`, `shibahap.align`, `shibahap._variants`) and automatically falls back to the 0.1.0rc1 C++/Cython/pysam paths for CRAM inputs, multi-sample pedigrees, `--distrust-genotypes`, paired-end reads, `BX` linked-read tags, duplicate primary QNAMEs, `--tag-supplementary != skip`, or whenever `SHIBAHAP_FORCE_PYTHON=1` is set.
3. **Zero `libhts` linkage and permissive crate tree**: Neither `shibahap._rust_core` nor any ShibaHap Cython extension links `libhts`. All 26 external Cargo crates carry permissive licenses (MIT, Apache-2.0, Unlicense, or Unicode-3.0; see `THIRD_PARTY_NOTICES.md`).
4. **Native macOS `arm64`, Linux `aarch64`, and Linux `x86_64` wheels**: Keeps the `pulp >= 2, < 4` constraint for `polyphase` compatibility and builds cleanly with `setuptools-rust` and `Cython` across Python 3.11, 3.12, and 3.13.

## Upstream attribution and governance

ShibaHap is an upstream-first derivative of **WhatsHap `v2.8`** (`https://github.com/whatshap/whatshap`, commit `f07423a7ba0c7609e7d4d5c73fb5e4e240057830`, MIT License, `Copyright (c) 2014 Tobias Marschall, Marcel Martin, Murray Patterson, Alexander Schönhuth and WhatsHap contributors`). Kairyu Compute is an independent open-source engineering initiative.
