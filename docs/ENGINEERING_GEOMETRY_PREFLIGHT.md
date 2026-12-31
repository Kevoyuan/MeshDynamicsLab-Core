# Cold mesh geometry preflight optimization

On the frozen 50,901-free-DOF development mesh the original strict validation was profiled at 15.22 s under cProfile; 14.45 s (95%) belonged to geometric conformity, not the FEM solve. Profile measurements are diagnostic and not used as timed comparisons.

**Rejected screen:** a conservative L-infinity AABB broadphase retained all original narrowphase gates and identical mesh reports, but median full validation time changed by −0.97% and −4.75% (slower) at 19,992 and 50,901 DOF. It reduced peak RSS, but is not the selected path. [A/B trials](assets/geometry_preflight_v09/aabb-trials.json).

**Selected variant:** retain exactly the original spherical spatial query and candidate-defining tolerance. Batch the nonincident vertex barycentric screen (original matrix coefficients) and avoid allocating one NumPy array per neighbor list. The vectorized screen discards only definitely exterior pairs with a conservative IEEE-754 rounding envelope; possible, borderline, nonfinite or excessively dense cases go back to the original per-tetra predicate. Actual intersection tolerances, edge/face narrowphase, topology/material/boundary checks and all solver equations remain unchanged. The public preflight uses batching for meshes with at least one full 2,048-tet chunk; smaller meshes retain the original implementation. The process-local verified-input cache is still bound to complete physical content and now uses a new policy ID.

Three interleaved cold processes per mode on each of two existing large development meshes:
- 19,992 DOF: 5.036 → 3.986 s median strict preflight, **20.85%** reduction; peak RSS 266.2 → 271.8 MiB.
- 50,901 DOF: 14.369 → 11.307 s median strict preflight, **21.31%** reduction; peak RSS 394.6 → 388.1 MiB.
- All 12 full geometry quality reports were identical. After candidate freeze, 12/12 fresh synthetic rotated/permuted specimens across tapered, stepped, warped, and unstructured Delaunay families also had identical full reports. Edge-face crossing (without a penetrating vertex), wrapped/overlapping mesh, near-barycentric-threshold cases, and conservative query coverage under large translations are tested.

Raw [timings](assets/geometry_preflight_v09/batched-trials.json), [summary](assets/geometry_preflight_v09/batched-summary.json), [fresh differential](assets/geometry_preflight_v09/fresh-differential.json). Reproduction scripts `scripts/benchmark_geometry_preflight.py` and `scripts/check_geometry_variant.py`; the two synthetic DEV inputs in fixtures/geometry-dev retain their exact original SHA-256; the private historical archive is not included. No claims about arbitrary industrial meshes, contact, or full-pipeline speedup are made from these geometry-only times.

The historic research validator defaults to sphere. The v0.7 tag and evidence archive remain immutable and are not overwritten.

Final public-API rerun on the hash-matched 50,901-DOF development problem: all 13 equilibrium states independently passed the complete frozen reference comparison using the original strict geometry checker. 49 nonlinear iterations (unchanged); max relative displacement error 1.001765e-9, reaction error 7.177323e-10. [Exact verification and digests](assets/geometry_preflight_v09/verified-50k-recheck.json). This one-shot rerun is a numerical regression check, not an additional speed benchmark.
