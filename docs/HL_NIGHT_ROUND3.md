# Explainable HL night round 3 — compact topology + exact quality stream
The failed standalone streaming round motivated removal of the earlier high-water memory floor. Face-major row r encodes owner r % T and outward local face r // T, so compact group reconstruction avoids dominant duplicate oriented and owner arrays. Shared-face parity is checked in bounded blocks; exterior ordering, dual pairs, canonical rows and diagnostic strings remain exact. Quality statistics stream local expressions but retain all edge lengths and radius ratios, exact global median/percentile, and original extrema. No tolerance changes. Vertex streaming on/off is explicitly controlled.

Five new meshes, 7 modes including actual public cold preflight selector, 3 repetitions = **105/105 exact full quality reports**, all 5 generated successfully, no timed-out comparator; 215 tests passed, 9 GPU skipped. The cumulative three overnight rounds include 240 raw holdout trial records, 15 different synthetic meshes.

All new combined modes pass the original absolute baseline gate, but none pass the stricter incremental gate against the already accepted round1 face-reuse mode. The stream-quality combination reduces median RSS **14.44%** relative to face reuse, median time regresses 4.60%, and two targets regress >5% (13,725 DOF -6.5%, 31,311 DOF -6.4%). Keep round1 face reuse as the accepted research mode. On 323,640 DOF / 605,520 tetrahedra, directly compare:
- Current public cold validation 65.788s /1254.24 MiB.
- Native BVH incumbent 21.988s /1170.96 MiB.
- Selected round1 face reuse **16.954s /566.13 MiB** (3.88x public, 54.86% RSS reduction).
- Rejected new combined candidate 16.318s /476.69 MiB (4.03x public and 62.0% RSS reduction on this large case, but not accepted across sizes).
Same-mesh selected path vs current public: median 4.26x on ≥10k DOF, all exact. Scope Linux CPU geometry-only, not complete FEM solve, not commercial verification. No source or default change published.

## Further hypothesis
The combined path has a size-dependent memory benefit but overhead on smaller meshes. A prospective, explicitly scoped resource routing experiment could use stage1 path for smaller jobs and test the combined candidate only at sufficiently many quality blocks. This would require new independent large/medium meshes, not changing or reinterpreting failed round3 gates.
