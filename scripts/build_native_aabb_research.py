"""Explicit research-only build. No JIT, download or default backend change."""
import os,platform,subprocess
from pathlib import Path
src=Path(__file__).resolve().parents[1]/"src/meshdynamics/general_mesh_research/native/aabb.cpp"
system=platform.system()
if system not in ("Linux","Darwin","Windows"):
    raise SystemExit("Unsupported native research build platform")
suffix={"Linux":".so","Darwin":".dylib","Windows":".dll"}[system]
out=src.parent.parent/("_native_aabb"+suffix)
flags=["-O3","-std=c++17","-fno-fast-math","-ffp-contract=off"]
if system=="Darwin":flags+=["-dynamiclib","-fPIC"]
elif system=="Linux":flags+=["-shared","-fPIC","-fvisibility=hidden"]
# Windows MinGW POSIX builds also link winpthread; a fully static compiler
# runtime avoids an unresolved libwinpthread-1.dll at ctypes LoadLibrary.
else:flags+=["-shared","-static","-static-libgcc","-static-libstdc++"]
subprocess.run([os.environ.get("CXX","g++"),*flags,str(src),"-o",str(out)],check=True)
print(out)
