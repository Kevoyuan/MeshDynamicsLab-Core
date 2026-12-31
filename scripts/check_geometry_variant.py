"""Fresh deterministic geometry differential qualification, after candidate freeze."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from meshdynamics.general_mesh_research.contract import MeshContractError, validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import (
    build_tapered_coupon, build_stepped_offset_coupon, build_warped_jittered_coupon,
    build_unstructured_delaunay_specimen,
)

BUILDERS=(("tapered",build_tapered_coupon),("stepped",build_stepped_offset_coupon),
          ("warped",build_warped_jittered_coupon),("delaunay",build_unstructured_delaunay_specimen))
SEEDS=(2027010101,2027010102,2027010103)

def check(out):
    rows=[]
    with threadpool_limits(limits=2):
        for family,builder in BUILDERS:
            for seed in SEEDS:
                rng=np.random.default_rng(seed)
                kwargs={"length_m":float(rng.uniform(.8,1.3)), "peak_force_n":5.,
                        "euler_deg":tuple(rng.uniform(-25,25,3)), "translation_m":tuple(rng.uniform(-.2,.2,3)),
                        "permute_seed":seed}
                if family=="delaunay":kwargs.update(h_target_m=.07,seed=seed,lloyd_iters=6)
                else:kwargs["mesh_dims"]=(12,5,5)
                if family=="warped":kwargs["jitter_seed"]=seed
                row={"family":family,"seed":seed,"params":kwargs}
                try:
                    p,_=builder(**kwargs)
                except (MeshContractError,ValueError) as exc:
                    row.update(status="generator_rejected",reason=str(exc));rows.append(row);continue
                h=hashlib.sha256()
                for a in (p.coordinates_m,p.tetra_cells,p.clamped_nodes,p.nodal_peak_forces_n,np.array(p.load_schedule),
                          np.array([p.youngs_modulus_pa,p.poissons_ratio])):
                    h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
                row["physical_input_sha256"]=h.hexdigest()
                row["dof"]=3*int(np.count_nonzero(~p.clamped_nodes))
                old=validate_explicit_mesh_problem(p,geometry_broadphase="sphere")
                new=validate_explicit_mesh_problem(p,geometry_broadphase="sphere_batched")
                row["status"]="passed" if old.to_dict()==new.to_dict() else "mismatch"
                rows.append(row)
                print(family,seed,row["status"],row["dof"],flush=True)
    out.write_text(json.dumps(rows,indent=2))
    if any(r["status"]=="mismatch" for r in rows) or sum(r["status"]=="passed" for r in rows)<9:
        return 2
    return 0
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",required=True,type=Path)
    import sys
    sys.exit(check(ap.parse_args().out))
