# Cold engineering workflow benchmark

**Scope:** three newly generated ordinary synthetic tapered elastic coupons, not production meshes or a qualification benchmark. The existing verified v0.7 claims remain unchanged. Identical MSH input bytes, SI material/load data, 13 equilibrium states, fixed numerical tolerances, independent physical checking, native NPZ and verified VTU export/readback. Fresh process per method and repeat; three repetitions, alternating order. Linux cloud, Python 3.12, two numeric threads. Baseline is the existing strong consistent Newton with fresh CSC COLAMD factorization and quadratic continuation, not a commercial solver. No LLM is required at runtime.

- 384 DOF: median full cold wall 0.783 s (classical) vs 0.888 s (adaptive), **0.88×**. Overhead dominates.
- 2,592 DOF: 2.978 s vs 1.959 s, **1.52×**.
- 6,912 DOF: 11.339 s vs 5.659 s, **2.00×**. The adaptive solver itself used 2.689 s vs 8.414 s, but import/geometry verification and export remain visible in the end-to-end result.

Each of 18 trajectories passed its physics verification and an independent comparison with the first verified classical solution for that identical mesh. The three observations per method are descriptive, not a confidence interval. Full stage breakdown, exact digests and raw per-trial check metrics: [manifest](assets/engineering_pipeline_v08/manifest.json), [trials](assets/engineering_pipeline_v08/trials.json), [summary](assets/engineering_pipeline_v08/summary.json).

Reproduce using the engineering I/O extra:
```bash
python -m pip install ".[io]"
python scripts/benchmark_engineering_pipeline.py --out pipeline-benchmark --repeats 3
```

The benchmark worker performs the complete import/solve/check/export/readback in a single cold Python process, so the public same-input in-memory validation cache can avoid duplicate geometry scans. It is not a chain of three separate CLI interpreter launches. Each generated source and result is hashed. This is a new v0.8 engineering workflow result, not retroactively included in the v0.7 held-out benchmark.
