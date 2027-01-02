# Explainable HL night round 4 — resource-aware selection

The all-size compact+streaming candidate failed strict incremental time gates in round3 even though it lowered memory. The earlier conclusion remains unchanged. A new prospective **size-scoped** hypothesis chooses the original accepted face-reuse path for meshes smaller than 32 quality blocks (262,144 tetrahedra), otherwise the exact compact/quality/vertex-stream candidate. The threshold is based on block amortization, not mesh IDs or an optimized universal cutoff. The function `choose_geometry_research_mode(n_tets)` is deterministic and auditable; `native_resource_route` is research-only.

## Independent result
Five new meshes, four modes, three repetitions: 60/60 exact full reports, no failures or timeouts; 224 tests passed, 9 GPU skipped. The original global gate against native_batched passes (median 31.22% time and 55.44% peak RSS reduction across >=10k DOF). The new additional size-scoped gate passes:
- Three large meshes (328,320 / 327,888 / 439,116 tetrahedra): median incremental peak RSS reduction **29.33%** versus already accepted face reuse; median time changes +0.073% (essentially flat).
- Each large target time change within 5%: +0.073%, +2.142%, -3.862%; peak RSS reductions 29.33%, 30.05%, 17.10%.
- Medium 19,230 DOF selected exact prior accepted branch; measured +2.28% runtime, -0.27% peak RSS; original global gate passes. Small path also selected prior accepted branch.
- 238,050 DOF: native incumbent 14.050s /842.21 MiB; routed 9.743s /356.29 MiB; accepted reuse 10.135s /429.78 MiB.

Result is eligible for human review for this **scope**, not a universal proof or automatic promotion. The original all-size streaming increment remains rejected. No public defaults or README changed. Tested Linux CPU geometry validation only, not full FEM/GPU solving, not commercial/industrial certification. Earlier 3.88x public cold precheck speedup on 323,640 DOF was measured independently on round3 accepted face reuse (different cohort); do not multiply speedup ratios across cohorts.
