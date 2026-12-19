"""Frozen weighted-connectivity stress test; no empirical anatomy is implied."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'D3_structural_sensitivity'
PERM = np.asarray(json.loads((ROOT / 'PERMUTATION.json').read_text()), dtype=int)

def transform(matrix, variant):
    if variant == 'baseline':
        return matrix
    if variant != 'connectivity_mix50':
        raise ValueError(variant)
    assert matrix.shape == (76, 76)
    assert len(np.unique(PERM)) == 76
    changed = 0.5 * matrix + 0.5 * matrix[np.ix_(PERM, PERM)]
    np.testing.assert_allclose(changed, changed.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.diag(changed), 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(changed.sum(), matrix.sum(), atol=1e-10, rtol=1e-12)
    assert np.all(changed >= 0) and np.isfinite(changed).all()
    assert np.linalg.norm(changed - matrix) > 0
    return changed

def diagnostics(matrix):
    changed = transform(matrix, 'connectivity_mix50')
    ix = np.triu_indices(76, 1)
    return {
        'relative_frobenius_change': float(np.linalg.norm(changed-matrix)/np.linalg.norm(matrix)),
        'edge_pearson_correlation': float(np.corrcoef(matrix[ix], changed[ix])[0,1]),
        'original_total_weight': float(matrix.sum()),
        'perturbed_total_weight': float(changed.sum()),
        'original_max_edge': float(matrix.max()),
        'perturbed_max_edge': float(changed.max()),
        'regional_strength_max_abs_change': float(np.max(np.abs(changed.sum(1)-matrix.sum(1)))),
        'original_spectral_radius': float(np.max(np.abs(np.linalg.eigvalsh(matrix)))),
        'perturbed_spectral_radius': float(np.max(np.abs(np.linalg.eigvalsh(changed)))),
        'invariants_passed': True,
    }
