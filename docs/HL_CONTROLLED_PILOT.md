# Explainable HL controlled-loop experiment — research only

## Question
Can a structured hypothesis, explicit invariant, mechanism control, and frozen evaluation prevent unverified algorithm changes from being accepted? This pilot is **not** a matched full coding-agent evaluation and does not establish that the protocol improves model capability.

## Stage 1: actual paired model proposals
Same gpt-6-luna model, low reasoning, two text-only generation calls per arm (plan then candidate), same input problem and independent evaluator. Actual token counts differ (plain 34,441 input / 631 output; XHL 34,820 input / 945 output). An attempted tool-enabled Astra run failed at Windows sandbox initialization; it produced no candidate and is excluded from the matched comparison, with usage retained. Both generated programs used structured sort; both matched exact signed-int64 row semantics in 20/20 trials. Plain median time saved -14.41%; XHL +6.63%; both rejected at the fixed 20% gate. XHL delivered more structured explanation, but not a mechanism-disabled ablation. No statistically meaningful model/protocol superiority follows from a single task pair.

## Stage 2: evidence-driven revision
Inspecting NumPy 2.3.5 source revealed that axis-wise unique already packs rows into structured records. Reimplementing the same mechanism did not address the real bottleneck. A separate cloud-authored revision used signed-column lexicographic sorting, with the last key primary, then adjacent comparison; no arithmetic packing, overflow, tolerance change, or input mutation. Structured-sort control and lexsort differ only in sort implementation; fresh data, fixed seed specification and frozen candidate, independent checker. The second round matched exact results 20/20 each; lexsort median time saved 60.44%, control -18.42%. The primitive gate passes; this is not a third matched-model arm.

## Stage 3: real geometry precheck
Research-only `native_lexsort` uses that primitive at three topology calls for edge, face and tetrahedron rows. No change to solver, native BVH, narrow-phase geometry predicates, or default path. Five new meshes and three interleaved fresh-process runs per path; all 30 complete quality reports identical. At >=10k DOF, median strict validation time reduction 23.04%; largest case 127,776 DOF 9.21 to 7.09 seconds. The preregistered no-peak-RSS-increase gate **fails** (two targets increase by 0.19 and 0.27 MiB, respectively); the size is small but the gate is strict. Reject promotion; keep incumbent. Do not reinterpret noise or weaken the threshold after seeing results. Full code suite 183 passed, 9 GPU skipped, Linux CPU geometry-only. The experiment is not a full FEM solve or GPU comparison.

## Audit
From the base commit checkout, apply overlay, build the opt-in native research candidate, then run:
```bash
meshdynamics hl compare --bundle /path/to/experiment
python /path/to/experiment/integration/audit.py
```
The second script expects the exact checkout as the sibling directory project/ (or adjust only the path resolver). Both audits check raw evidence, hashes and gates; they do not prove mathematical arguments or cryptographically attest to creation chronology. No automatic merge or default promotion. The explanation is auditable code and technical evidence, not LLM-generated prose alone.
