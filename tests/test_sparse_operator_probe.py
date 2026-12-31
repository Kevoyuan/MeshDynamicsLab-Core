"""Numerical slot refresh checks on fully populated and padded nodal blocks."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.sparse import csc_matrix
import pytest

spec = importlib.util.spec_from_file_location("profile_sparse_operators",
    Path(__file__).parents[1]/"scripts/profile_sparse_operators.py")
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)

@pytest.mark.parametrize("kind", ["csr","bsr3"])
def test_symbolic_refresh_preserves_values_and_pad(kind):
    source = csc_matrix(np.eye(6,dtype=np.float64)+np.diag(np.ones(5),1))
    cache = sp.SymbolicNumericRefresh(source,kind)
    source.data[:] = -np.arange(1,source.nnz+1,dtype=float)
    expected=sp.convert(source,kind)
    actual=cache.refresh(source)
    assert np.array_equal(actual.data,expected.data)
    assert np.array_equal(actual.toarray(),source.toarray())
    dense=source.toarray()
    dense[5,0]=1.
    changed=csc_matrix(dense)
    with pytest.raises(ValueError,match="structure changed"):
        cache.refresh(changed)
