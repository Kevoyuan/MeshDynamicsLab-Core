# Ordinary synthetic elastic coupon

This is a deterministic tapered tetrahedral coupon in **millimetres**, generated from the repository's synthetic geometry builder. No industrial geometry, commercial solver, or company data is used. Physical surfaces named `clamp` and `load` identify whole-node clamping and a uniform dead traction. The force vector below is the total force in newtons, not pressure.

```bash
python -m pip install ".[io,guard]"
meshdynamics fem import-msh --mesh examples/coupon-mm.msh --out problem.npz --length-unit mm --clamp clamp --load load --force-n 0 0 -25 --young-pa 220000 --poisson 0.3
meshdynamics fem solve --problem problem.npz --out-dir run --hard-timeout-s 120 --hard-rss-cap-mib 1024
meshdynamics fem export-vtu --problem problem.npz --solution run/solution.npz --out result.vtu
```

Open `result.vtu` in ParaView. Use **Warp By Vector** with `displacement_m` and factor 1 to see the physical deformed mesh. Colour by `von_mises_Pa` or `cauchy_stress_Pa`. Geometry is the reference configuration in metres. Stress and Jacobian are cell data (constant per P1 tetrahedron), not smoothed nodal values. `--state 0` exports the unloaded configuration; default is the final load multiplier.

Supported native mesh formats: Gmsh MSH 2.2 ASCII/binary and 4.1 (ASCII fixture tested). Only first-order tetrahedra, triangular boundary faces, optional first-order line/vertex element tags. Whole-node clamping, a single uniform isotropic material, fixed load pattern, static hyperelasticity. Unsupported element types or invalid overlapping surfaces are rejected. The independent physical verification remains mandatory before export.
