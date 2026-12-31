# Publication candidate and dependency notices

This independent source-only release is licensed under the [MIT License](LICENSE). It contains only the reviewed source snapshot and selected synthetic examples and benchmark evidence.

The engine uses external Python dependencies installed separately, not vendored copies:
- [NumPy](https://github.com/numpy/numpy) — BSD-style license
- [SciPy](https://github.com/scipy/scipy) — BSD-style license
- [threadpoolctl](https://github.com/joblib/threadpoolctl) — BSD-3-Clause
- [meshio](https://github.com/nschloe/meshio/blob/main/LICENSE.txt) — MIT (optional mesh I/O)
- [psutil](https://github.com/giampaolo/psutil) — BSD-3-Clause (optional watchdog)
- [pytest](https://github.com/pytest-dev/pytest) — MIT (test only)

Other legacy optional Python extras are installed separately; no third-party binaries, commercial solver content, trained network weights, private user identities, or proprietary data are bundled here. Earlier research was conceptually inspired by published MeshGraphNets work (Pfaff et al., ICLR 2021, https://openreview.net/forum?id=roNqYL0_XP). This project is not affiliated with any commercial solver.
