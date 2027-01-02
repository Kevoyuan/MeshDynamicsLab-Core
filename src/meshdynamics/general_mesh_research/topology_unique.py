"""Third, feedback-driven candidate written by the cloud orchestrator.
Not an output of either Luna comparison arm.
"""
import numpy as np

def canonical_unique(rows: np.ndarray) -> np.ndarray:
    """Unique signed-int64 rows, sorted lexicographically, without mutation."""
    n,width = rows.shape
    if n == 0:
        return rows.copy()
    # lexsort uses the last key as primary, so reverse the column order.
    order = np.lexsort(tuple(rows[:,j] for j in range(width-1,-1,-1)))
    ordered = rows[order]
    keep = np.empty(n,dtype=bool)
    keep[0] = True
    keep[1:] = np.any(ordered[1:] != ordered[:-1],axis=1)
    return ordered[keep]
