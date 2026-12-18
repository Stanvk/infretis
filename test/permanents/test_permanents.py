import numpy as np
import pytest

from infretis.classes.repex import REPEX_state

W_MATRIX1 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]
)
P_MATRIX1 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
    ]
)

W_MATRIX2 = np.array(
    [
        [3.519e03, 3.437e03, 3.324e03, 3.263e03, 3.226e03, 3.214e03],
        [1.470e02, 0.000e00, 0.000e00, 0.000e00, 0.000e00, 0.000e00],
        [1.470e02, 1.470e02, 0.000e00, 0.000e00, 0.000e00, 0.000e00],
        [1.540e02, 8.500e01, 3.400e01, 1.800e01, 4.000e00, 1.000e00],
        [1.090e02, 9.200e01, 7.000e01, 4.500e01, 2.600e01, 1.100e01],
        [1.390e02, 1.120e02, 6.900e01, 2.900e01, 9.000e00, 1.000e00],
    ]
)
P_MATRIX2 = np.array(
    [
        [0.0, 0.0, 0.03325386, 0.06703179, 0.21515415, 0.68456019],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.37105625, 0.40273855, 0.1679537, 0.0582515],
        [0.0, 0.0, 0.15654483, 0.20783939, 0.40917538, 0.2264404],
        [0.0, 0.0, 0.43914505, 0.32239027, 0.20771676, 0.03074791],
    ]
)

W_MATRIX3 = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 14, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 450, 352, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 1518, 854, 67, 57, 37, 3, 0, 0, 0, 0, 0, 0],
[0, 1, 1345, 821, 15, 8, 2, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 1128, 983, 23, 11, 3, 0, 0, 0, 0, 0, 0, 0],
[0, 1, 725, 324, 44, 42, 33, 21, 2, 0, 0, 0, 0, 0],
[0, 1, 1129, 970, 762, 717, 635, 368, 54, 1, 0, 0, 0, 0],
[0, 1, 58, 37, 24, 24, 19, 17, 12, 7, 1, 0, 0, 0],
[0, 1, 127, 113, 90, 89, 79, 49, 39, 31, 15, 3, 0, 0],
[0, 1, 2452, 1898, 704, 702, 700, 700, 23904, 21818, 18418, 6382, 2322, 988],
[0, 1, 2452, 1898, 704, 702, 700, 700, 23904, 21818, 18418, 6382, 2322, 988],
[0, 1, 444, 444, 372, 350, 322, 258, 192, 108, 90, 202, 190, 164]], dtype=np.float64)

PERMANENT1 = 4.0
PERMANENT2 = 10508395762604.0
# I guess this should really be positive but.. maybe in the future with better permanent algos
PERMANENT3 = -4.456605869717995727e+25


def test_matrix1():
    """Test ..."""
    state = REPEX_state(
        {
            "current": {"size": 1, "cstep": 0},
            "runner": {"workers": 1},
            "simulation": {"seed": 0, "steps":10,
                           "zeroswap": 0.5, "pick_scheme": 0},
        }
    )
    p_matrix = state.permanent_prob(W_MATRIX1)
    permanent = state.fast_glynn_perm(W_MATRIX1)
    assert pytest.approx(p_matrix) == P_MATRIX1
    assert permanent == PERMANENT1


def test_matrix2():
    """Test ..."""
    state = REPEX_state(
        {
            "current": {"size": 1, "cstep": 0},
            "runner": {"workers": 1},
            "simulation": {"seed": 0, "steps":10,
                           "zeroswap": 0.5, "pick_scheme": 0},
        }
    )
    p_matrix = state.permanent_prob(W_MATRIX2)
    permanent = state.fast_glynn_perm(W_MATRIX2)
    assert pytest.approx(p_matrix) == P_MATRIX2
    assert permanent == PERMANENT2


def _exact_p_matrix(w_matrix):
    """Exact P matrix of an integer-valued W matrix (rational arithmetic)."""
    from fractions import Fraction

    def perm(mat):
        partial = {0: 1}
        for row in mat:
            new = {}
            for used, val in partial.items():
                for col, w in enumerate(row):
                    if w and not used >> col & 1:
                        key = used | 1 << col
                        new[key] = new.get(key, 0) + val * w
            partial = new
        return partial.get((1 << len(mat)) - 1, 0)

    w_int = w_matrix.astype(int).tolist()
    n = len(w_int)
    total = perm(w_int)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if w_int[i][j]:
                minor = [[w_int[r][c] for c in range(n) if c != j]
                         for r in range(n) if r != i]
                out[i, j] = float(Fraction(w_int[i][j] * perm(minor), total))
    return out


def test_matrix3(caplog):
    """Glynn's formula gives negative entries in the P matrix for this
    W matrix (and even a negative permanent). permanent_prob must not.

    """
    import logging
    state = REPEX_state(
        {
            "current": {"size": 1, "cstep": 0},
            "runner": {"workers": 1},
            "simulation": {"seed": 0, "steps":10,
                           "zeroswap": 0.5, "pick_scheme": 0},
        },
        minus=True
    )
    locks = np.zeros(W_MATRIX3.shape[0])
    with caplog.at_level(logging.INFO):
        p_matrix1 = state.inf_retis(W_MATRIX3, locks)

    p_matrix2 = state.permanent_prob(W_MATRIX3)
    assert np.sum(np.abs(p_matrix1-p_matrix2)) < 10**(-5)
    assert np.sum(p_matrix1<0) == 0
    assert np.sum(p_matrix2<0) == 0
    assert "errors in the P-matrix," not in caplog.text
    exact = _exact_p_matrix(W_MATRIX3)
    assert np.allclose(p_matrix2.astype(float), exact, rtol=1e-12, atol=1e-15)

    # Glynn's formula suffers catastrophic cancellation on this matrix
    permanent = state.fast_glynn_perm(W_MATRIX3)
    assert pytest.approx(permanent) == PERMANENT3


# W block from a wire-fencing oxDNA run where Glynn-based permanent_prob
# lost ~5 digits (row sums off by ~1e-5) and tripped the assert in inf_retis
W_MATRIX4 = np.array([
    [2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1866, 1818, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1165, 1142, 17, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    [2240, 2210, 1113, 22, 1, 0, 0, 0, 0, 0, 0, 0],
    [8124, 8058, 1807, 1620, 1603, 24, 1, 0, 0, 0, 0, 0],
    [1887, 1875, 1192, 37, 13, 6, 1, 0, 0, 0, 0, 0],
    [3380, 3366, 2038, 1137, 1106, 55, 26, 10, 3, 1, 0, 0],
    [1829, 1821, 1819, 200, 120, 81, 41, 14, 5, 1, 0, 0],
    [937, 932, 921, 130, 94, 78, 51, 17, 3, 1, 0, 0],
    [4873, 4851, 3754, 2946, 2781, 2638, 2597, 107, 34, 12, 3, 0],
    [13599, 13576, 13560, 12973, 12877, 11322, 11145, 8780, 8749, 6474,
     6222, 648],
    [11521, 11488, 6431, 4744, 4653, 4630, 4602, 2918, 2831, 1323, 1094,
     57],
], dtype=np.float64)


def test_matrix4_ill_conditioned():
    """permanent_prob stays exact for wide-ranging wire-fencing weights."""
    state = REPEX_state(
        {
            "current": {"size": 1, "cstep": 0},
            "runner": {"workers": 1},
            "simulation": {"seed": 0, "steps":10,
                           "zeroswap": 0.5, "pick_scheme": 0},
        }
    )
    p_matrix = state.permanent_prob(W_MATRIX4)
    assert np.sum(p_matrix < 0) == 0
    assert np.allclose(np.sum(p_matrix, axis=1), 1, rtol=0, atol=1e-14)
    assert np.allclose(np.sum(p_matrix, axis=0), 1, rtol=0, atol=1e-14)
    exact = _exact_p_matrix(W_MATRIX4)
    assert np.allclose(p_matrix.astype(float), exact, rtol=1e-12, atol=1e-15)

    # full inf_retis path (this block is passed to permanent_prob)
    locks = np.zeros(W_MATRIX4.shape[0])
    p_full = state.inf_retis(W_MATRIX4, locks)
    assert np.allclose(p_full.astype(float), exact, rtol=1e-12, atol=1e-15)

