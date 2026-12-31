# Engineering quality hardening (v0.8 preview)

This is a private engineering preview, not a new qualified numerical algorithm. The frozen v0.7 tag and its reproduction archive are deliberately unchanged. No historical equation, numerical acceptance gate or benchmark score is changed.

## Public contract

- Both API solve and verify enforce the complete strict mesh validator. The checker still independently evaluates every requested equilibrium state. A successful strict preflight can be reused only for the exact SHA-256 fingerprint of all immutable physical inputs, associated with the current validation policy. The process-local cache is bounded to eight successful fingerprints; it is not persisted or caller-supplied. Changing any input requires revalidation. A fresh process still pays the full geometry validation cost.
- The engineering API accepts canonical fixed numerical settings only; resource values must be finite and positive, and thread count an integer. The in-process API does not claim hard process isolation or independent per-call BLAS thread control.
- The native CLI solution schema is `meshdynamics.solution.v1`. Required fields include exact float64 displacement/reaction arrays, the original exact float64 load schedule, scalar Unicode schema/method/binding/digest, scalar bool convergence/timeout/memory flags, and nonnegative scalar int64 iteration count. Verification reads the same input snapshot it hashes and checks the solution bytes it parses. No lossy casts, missing metadata, unbound files, or prior unversioned preview artifacts are accepted.
- The API writer allows explicitly labelled unbound exports for inspection, but native CLI verify rejects them. A digest supplied to the API writer is caller provenance, not a digital signature or claim that a particular solver authored the result. Verification independently checks the numerical result.
- Failed independent checks do not publish a native solution file. Guarded execution stages outputs privately and publishes only after successful child exit, digest readback and independent verification; output files are never overwritten.
- Reported requested method, initial/final route, actual linear regime, first attempt, and measured injected kernel calls are distinct. Legacy selector method names are aliases, not actual-regime guarantees.
- Unchanged soft solver/routing limits remain available. Optional `--hard-timeout-s` is a child lifetime watchdog, and `--hard-rss-cap-mib` uses sampled RSS and available final high-water RSS with the optional `guard` dependency. The RSS cap is sampled, not an OS allocation quota; no production sandbox or hard memory guarantee is claimed.

## Acceptance

The regression suite uses deterministic ordinary synthetic coupon inputs, including the reproduced overlapping mesh, malformed native files, out-of-range settings, cache content changes, and actual killed/accepted isolated CLI runs. Source-only core tests avoid torch. The historical optional full-suite platform calibration divergence remains separately reported; do not treat it as a new solver failure or weaken its locked criterion.

Performance reporting must distinguish cold preflight, solver, independent verification and export. The cache removes duplicate geometric validation in the same process, but will not speed up the first preflight. Existing v0.7 performance measurements are not v0.8 performance claims.

### Recheck on 2026-12-31 (Linux cloud, Python 3.12.16; two numeric threads)

- 69/69 source-only core and engineering tests passed, including 25 new adversarial/quality tests; Ruff critical syntax/undefined-name checks passed. Installed wheel CLI example/guarded solve/independent verify passed (384 DOF, 13 load states; actual RSS sampled at 60.98 MiB). A 0.01 s wall deadline and 1 MiB sampled RSS cap both failed closed without publishing a solution.
- Two existing **development** cases, not a new held-out benchmark: latest repaired public solve, fresh independent reference checks, every input/reference digest matched the frozen v0.6 development manifest. Both 13-state trajectories passed all numerical gates. See [raw outcome and digests](assets/engineering_quality_v08/dev-reference-recheck.json).
- 19,992 DOF: 50 nonlinear iterations, max relative displacement error 7.57e-10; preflight 6.164 s, exact-content cache lookup 1.18 ms, solve including preflight 21.084 s, independent verify 1.592 s.
- 50,901 DOF: 49 nonlinear iterations, max relative displacement error 1.00e-9; preflight 12.639 s, exact-content cache lookup 2.54 ms, solve including preflight 50.216 s, independent verify 3.837 s.
- Both cases used multilevel PCG; measured fused assembly and CSC gather counts were respectively 50/50 and 49/49 (zero element-loop fallback). These one-shot diagnostics show avoidance of repeated geometric checks, not a statistically qualified performance comparison. Cold preflight still costs seconds.

CI additionally runs the source-only checks on Windows and Linux when the quality branch is submitted. The older v0.2 cross-environment calibration remains unresolved and is not included in this engineering-only pass count.
