# Native geometry preflight — opt-in engineering preview

The default remains the portable, strict Python/NumPy geometry path. To try the
independently evaluated native route from a source checkout, install in editable
mode, then build with a C++17 GCC-compatible compiler:

```sh
python -m pip install -e ".[test]"
python scripts/build_native_aabb_research.py
meshdynamics fem solve --problem problem.npz --out-dir run --geometry native
meshdynamics fem verify --problem problem.npz --solution run/solution.npz --geometry native
meshdynamics fem export-vtu --problem problem.npz --solution run/solution.npz --out result.vtu --geometry native
```

The same `--geometry native` flag is supported by `fem import-msh` and guarded
solve. Python clients may pass `geometry="native"` to `solve_problem`,
`verify_solution`, `read_gmsh_problem` and `write_vtu`. No implicit compilation,
downloads or portable fallback is performed. Under 2,048 tetrahedra the original
sphere path is retained; otherwise native uses the previously verified scoped
resource route. Failure to load/build the native library fails closed for jobs
that need it; select portable explicitly instead. The successful preflight cache
is isolated by actual geometry mode as well as immutable problem inputs.
Reports disclose the requested and actual preflight route. Native binaries are
not shipped in the platform-independent wheel, nor committed.

Windows: use a 64-bit MinGW-w64 GCC toolchain (e.g. MSYS2 UCRT64), ensure g++ is
on PATH; Linux: GCC; macOS: clang++ or g++. Compiler/runtime compatibility
must be tested separately for each platform. The research-only alternate layout
modes are not exposed through the public engineering interface. No equations,
solver tolerances, output checker or independent verification was changed.
Native geometry speed is not an end-to-end FEM speed claim.

Windows validation of the C++ source also used the official portable Zig 0.15.2
Clang C++ driver, with no system compiler installation. Equivalent build:

```powershell
zig c++ -target x86_64-windows-gnu -O3 -std=c++17 -fno-fast-math -ffp-contract=off -shared src/meshdynamics/general_mesh_research/native/aabb.cpp -o src/meshdynamics/general_mesh_research/_native_aabb.dll
```

The Windows native integration snapshot passed 285 tests (9 GPU skips),
and the complete 12-run matched CLI workflow. The later XHL plan/feedback-only
tests were executed on Linux, which passed 287 tests (9 GPU skips). A new
two-platform native CI job is prepared; GitHub CI has not yet been executed for
this unpushed release candidate.
