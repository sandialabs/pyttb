"""Optional numba kernels for the sparse multiplicative-update CP-APR solver.

The numpy implementation of :func:`pyttb.cp_apr.tt_cp_apr_mu` forms several
``nnz x rank`` temporaries per update (``Pi``, the model values at the
nonzeros, the weighted columns), which dominates memory for large sparse
tensors. The kernels here make a single pass over the nonzeros with
``O(rank)`` scratch, so the only per-nonzero storage is the tensor itself.
They compute the same quantities as :func:`pyttb.cp_apr.calculate_phi` and
:func:`pyttb.cp_apr.tt_loglikelihood`, up to floating-point summation order.

Install with ``pip install pyttb[numba]``.
"""

# Copyright 2025 National Technology & Engineering Solutions of Sandia,
# LLC (NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the
# U.S. Government retains certain rights in this software.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyttb as ttb

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False


if HAVE_NUMBA:

    @njit(cache=True)
    def _phi_kernel(subs, vals, n, B, F, offsets, eps, out):  # noqa: PLR0913
        # out[i_n, :] = sum over nonzeros of x / max(m, eps) * prod_{j != n} F_j[i_j]
        # where m = sum_k B[i_n, k] * prod_{j != n} F_j[i_j, k].
        nnz, N = subs.shape
        K = B.shape[1]
        out[:, :] = 0.0
        t = np.empty(K)
        for z in range(nnz):
            for k in range(K):
                t[k] = 1.0
            for j in range(N):
                if j != n:
                    row = offsets[j] + subs[z, j]
                    for k in range(K):
                        t[k] *= F[row, k]
            p = subs[z, n]
            v = 0.0
            for k in range(K):
                v += B[p, k] * t[k]
            w = vals[z] / max(v, eps)
            for k in range(K):
                out[p, k] += w * t[k]

    @njit(cache=True)
    def _sum_xlogm_kernel(subs, vals, F, offsets):
        # sum over nonzeros of x * log(sum_k prod_j F_j[i_j, k])
        nnz, N = subs.shape
        K = F.shape[1]
        t = np.empty(K)
        s = 0.0
        for z in range(nnz):
            for k in range(K):
                t[k] = 1.0
            for j in range(N):
                row = offsets[j] + subs[z, j]
                for k in range(K):
                    t[k] *= F[row, k]
            v = 0.0
            for k in range(K):
                v += t[k]
            s += vals[z] * np.log(v)
        return s


def _stack(factor_matrices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack factor matrices row-wise; return the stack and each mode's row offset."""
    sizes = [f.shape[0] for f in factor_matrices]
    offsets = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    return np.ascontiguousarray(np.vstack(factor_matrices), dtype=float), offsets


class SparseMUKernels:
    """Per-tensor state for the numba MU path (flattened values, contiguous subs)."""

    def __init__(self, data: ttb.sptensor):
        if not HAVE_NUMBA:
            raise ImportError(
                "backend='numba' requires numba; install it with "
                "`pip install pyttb[numba]`"
            )
        self.subs = np.ascontiguousarray(data.subs, dtype=np.int64)
        self.vals = np.ascontiguousarray(data.vals.ravel(), dtype=float)
        self.shape = data.shape

    def phi(
        self, factor_matrices: list[np.ndarray], n: int, epsilon: float
    ) -> np.ndarray:
        """Compute :func:`pyttb.cp_apr.calculate_phi` for the sptensor."""
        F, offsets = _stack(factor_matrices)
        B = np.ascontiguousarray(factor_matrices[n], dtype=float)
        out = np.empty((self.shape[n], B.shape[1]))
        _phi_kernel(self.subs, self.vals, n, B, F, offsets, epsilon, out)
        return out

    def loglikelihood(self, model: ttb.ktensor) -> float:
        """Compute :func:`pyttb.cp_apr.tt_loglikelihood` for the sptensor.

        Like that function, normalizes ``model`` in place (weights into mode 0).
        """
        model.normalize(weight_factor=0, normtype=1)
        F, offsets = _stack(model.factor_matrices)
        s = _sum_xlogm_kernel(self.subs, self.vals, F, offsets)
        return float(s - np.sum(model.factor_matrices[0]))
