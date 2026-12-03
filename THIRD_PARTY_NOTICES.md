# Third-Party Notices

ShibaHap (`0.2.0rc1`) is derived from **WhatsHap `v2.8`** (`https://github.com/whatshap/whatshap`, commit `f07423a7ba0c7609e7d4d5c73fb5e4e240057830`), licensed under the MIT License (`Copyright (c) 2014 Tobias Marschall, Marcel Martin, Murray Patterson, Alexander Schönhuth and WhatsHap contributors`). See `LICENSE` for the full license text.

## Python runtime dependencies

- `pysam` (`>=0.18.0`): MIT License
- `pyfaidx` (`>=0.5.5.2`): BSD-3-Clause License
- `networkx`: BSD-3-Clause License
- `biopython` (`>=1.73`): Biopython License Agreement
- `scipy`: BSD-3-Clause License
- `xopen` (`>=1.2.0`): MIT License
- `pulp` (`>=2, <4`): MIT License

## Rust (`shibahap._rust_core`) Cargo crate inventory (`Cargo.lock`)

All 26 external Cargo dependencies linked or used at build time for `crates/shibahap-core` carry permissive licenses (MIT, Apache-2.0, Unlicense, or Unicode-3.0). `libdeflate-sys` vendors the upstream `libdeflate` C library (MIT License). `shibahap._rust_core` has zero `libhts` linkage.

- `cc` (`1.12.0`): MIT OR Apache-2.0
- `crossbeam-deque` (`0.8.8`): MIT OR Apache-2.0
- `crossbeam-epoch` (`0.9.21`): MIT OR Apache-2.0
- `crossbeam-utils` (`0.8.23`): MIT OR Apache-2.0
- `either` (`1.19.0`): MIT OR Apache-2.0
- `find-msvc-tools` (`0.1.16`): MIT OR Apache-2.0
- `heck` (`0.5.0`): MIT OR Apache-2.0
- `libc` (`0.2.191`): MIT OR Apache-2.0
- `libdeflate-sys` (`1.26.1`): Apache-2.0 (vendored `libdeflate` C library: MIT)
- `libdeflater` (`1.26.1`): Apache-2.0
- `memchr` (`2.8.3`): Unlicense OR MIT
- `once_cell` (`1.21.4`): MIT OR Apache-2.0
- `portable-atomic` (`1.15.0`): Apache-2.0 OR MIT
- `proc-macro2` (`1.0.107`): MIT OR Apache-2.0
- `pyo3` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-build-config` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-ffi` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-macros` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-macros-backend` (`0.30.1`): MIT OR Apache-2.0
- `quote` (`1.0.47`): MIT OR Apache-2.0
- `rayon` (`1.12.0`): MIT OR Apache-2.0
- `rayon-core` (`1.13.0`): MIT OR Apache-2.0
- `shlex` (`2.0.1`): MIT OR Apache-2.0
- `syn` (`3.0.10`): MIT OR Apache-2.0
- `target-lexicon` (`0.13.6`): Apache-2.0 WITH LLVM-exception
- `unicode-ident` (`1.0.27`): (MIT OR Apache-2.0) AND Unicode-3.0

Additional modifications developed by Kairyu Compute contributors (`0.2.0rc1`) are licensed under the MIT License (see `LICENSE`).
