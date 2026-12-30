"""A-Search+: A-Search with tile refitting and port-aware unrolling.

Dimensions are ordered (N, S, M) for Y(N x M) = X(N x S) * W(S x M). Operands are 8 bits wide, so sizes are
in bytes. `asearch` calls the original six-case code (TGOS_6case_GEMM.py); `asearch_plus` adds two steps:

1. Tile refitting: clip or snap one tile to the matrix and give the released GBF capacity to the other tile.
2. Port-aware unrolling: unroll the streamed dimension (UD2) just enough for the GBF port.
"""
import os
import sys
from math import sqrt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TGOS_6case_GEMM import opt_single  # noqa: E402

N, S, M = 0, 1, 2

# case: (partially accumulated/kept array PA, dims of its tiles (B1, B2), (PUD, UD1, UD2))
CASES = {
    '1.1': ('Y', (N, M), (M, N, S)), '1.2': ('Y', (N, M), (N, M, S)),
    '2.1': ('X', (N, S), (S, N, M)), '2.2': ('X', (N, S), (N, S, M)),
    '3.1': ('W', (S, M), (S, M, N)), '3.2': ('W', (S, M), (M, S, N)),
}
CASE_OF_LEVEL = {'[6, 3, 4]': '1.1', '[6, 4, 3]': '1.2', '[3, 6, 4]': '2.1',
                 '[4, 6, 3]': '2.2', '[3, 4, 6]': '3.1', '[4, 3, 6]': '3.2'}
ARRAYS = {'Y': (N, M), 'X': (N, S), 'W': (S, M)}

# accelerator: (GBF bytes, LBF bytes, number of PEs)
ACCELERATORS = {
    'A1': (32 << 20, 2 << 20, 32 << 10),
    'A2': (6 << 20, 512 << 10, 8 << 10),
    'A3': (1 << 20, 256 << 10, 128 << 10),
}
# GBF port width, bytes per cycle (an assumption of the evaluation, see README)
GBF_PORT = {'A1': 1024, 'A2': 512, 'A3': 2048}

WORKLOADS = {  # (N, S, M)
    'M1': (16384, 1024, 128), 'M2': (16384, 8192, 1024), 'M3': (16384, 4608, 4096),
    'M4': (16384, 4608, 36864), 'M5': (16384, 29568, 8192),
    'M6': (16, 1024, 128), 'M7': (16, 8192, 1024), 'M8': (16, 4608, 4096),
    'M9': (16, 4608, 36864), 'M10': (16, 29568, 8192),
}


def ceil_div(a, b):
    return -(-a // b)


def _a_coefficients(case, D):
    v = D[N] * D[S] * D[M]
    return {'Y': (v, v), 'X': (v, 2 * v), 'W': (2 * v, v)}[CASES[case][0]]


def _b_coefficients(case, U):
    """GBF usage = b1*B1 + b2*B2 + b3*B1*B2 + b4 with b3 = 1."""
    _, dims, (pud, ud1, ud2) = CASES[case]
    b = [0, 0]
    b[dims.index(pud)] = U[ud2]
    return b[0], b[1], 1, U[ud1] * U[ud2]


def gbf_usage(case, B, U):
    d1, d2 = CASES[case][1]
    b1, b2, b3, b4 = _b_coefficients(case, U)
    return b1 * B[d1] + b2 * B[d2] + b3 * B[d1] * B[d2] + b4


def dram_traffic(case, D, B, exact=False):
    """DRAM traffic in bytes; Y counts twice. Partial boundary tiles are padded unless exact=True."""
    n = [ceil_div(D[i], B[i]) for i in range(3)]
    size = list(D) if exact else [n[i] * B[i] for i in range(3)]
    total = 0
    for array, (i, j) in ARRAYS.items():
        repeats = 1 if array == CASES[case][0] else n[3 - i - j]
        total += (2 if array == 'Y' else 1) * size[i] * size[j] * repeats
    return total


def _schedule(case, D, B, U):
    return dict(case=case, B=tuple(B), U=tuple(U), traffic=dram_traffic(case, D, B),
                traffic_exact=dram_traffic(case, D, B, exact=True), gbf=gbf_usage(case, B, U))


def asearch(D, acc):
    """Original A-Search. acc = (GBF bytes, LBF bytes, PEs)."""
    r = opt_single(D[M], D[N], D[S], acc[0], acc[2])[3]
    B = (r['Bn_unroll'], r['Bs_unroll'], r['Bm_unroll'])
    return _schedule(CASE_OF_LEVEL[r['Buffer level']], D, B, (r['Un'], r['Us'], r['Um']))


def _solve_tiles(case, D, U, gbf):
    """Closed-form tiles; a tile clipped to its matrix dimension enlarges the other one."""
    a1, a2 = _a_coefficients(case, D)
    b1, b2, b3, b4 = _b_coefficients(case, U)
    d1, d2 = CASES[case][1]
    k = gbf * b3 + b1 * b2 - b3 * b4
    q = gbf - b4
    if q <= 0:
        return None
    B1 = int(q / (b1 + sqrt(k * a2 / a1)))
    B2 = int(q / (b2 + sqrt(k * a1 / a2)))
    if B1 >= D[d1]:
        B1 = D[d1]
        B2 = int((q - b1 * B1) / (b2 + b3 * B1))
    elif B2 >= D[d2]:
        B2 = D[d2]
        B1 = int((q - b2 * B2) / (b1 + b3 * B2))
    return max(1, min(B1, D[d1])), max(1, min(B2, D[d2]))


def port_unrolling(pa, n_pe, port):
    """Smallest power-of-two unrolling of UD2 for which the GBF port can feed the PE array."""
    words = 2 if pa == 'Y' else 1
    u = 1
    while u < words * n_pe / port:
        u *= 2
    return u


def _unroll(case, D, B, n_pe, port):
    pa, _, (pud, ud1, ud2) = CASES[case]
    U = [1, 1, 1]
    U[ud2] = min(port_unrolling(pa, n_pe, port), D[ud2])
    U[pud] = min(B[pud], n_pe // U[ud2])
    U[ud1] = max(1, min(B[ud1], n_pe // U[ud2] // U[pud]))
    U[ud2] = max(U[ud2], min(n_pe // (U[pud] * U[ud1]), D[ud2]))
    return U


def _port_aware_case(case, D, acc, port):
    gbf, _, n_pe = acc
    pa, (d1, d2), (pud, ud1, ud2) = CASES[case]
    U = [1, 1, 1]
    U[ud2] = min(port_unrolling(pa, n_pe, port), D[ud2])
    tiles = _solve_tiles(case, D, U, gbf)
    if tiles is None:
        return None
    B = [1, 1, 1]
    B[d1], B[d2] = tiles
    U = _unroll(case, D, B, n_pe, port)
    B[ud2] = U[ud2]
    tiles = _solve_tiles(case, D, U, gbf)
    if tiles is None:
        return None
    B[d1], B[d2] = tiles
    U[pud] = min(U[pud], B[pud])
    U[ud1] = min(U[ud1], B[ud1])
    return _schedule(case, D, B, U)


def _refit_tiles(r, D, gbf):
    """Snap one tile to an integer number of outer iterations and give the remaining GBF to the other."""
    case = r['case']
    (d1, d2), (pud, ud1, _) = CASES[case][1:]
    b1, b2, b3, b4 = _b_coefficients(case, r['U'])
    best = r
    for da, ba, db, bb in ((d1, b1, d2, b2), (d2, b2, d1, b1)):
        n = ceil_div(D[da], r['B'][da])
        for k in (n - 1, n, n + 1):
            if k < 1:
                continue
            A = ceil_div(D[da], k)
            free = gbf - b4 - ba * A
            other = min(int(free // (bb + b3 * A)), D[db]) if free > 0 else 0
            if other < 1:
                continue
            B = list(r['B'])
            B[da], B[db] = A, other
            U = list(r['U'])
            for d in (pud, ud1):
                U[d] = min(U[d], B[d])
            q = _schedule(case, D, B, U)
            if q['gbf'] <= gbf and (q['traffic_exact'], q['gbf']) < (best['traffic_exact'], best['gbf']):
                best = q
    return best


def _reunroll(r, D, acc, port):
    """Redistribute the PEs over the refitted tiles; keep the old unrolling if the result does not fit."""
    case, B = r['case'], list(r['B'])
    ud2 = CASES[case][2][2]
    U = _unroll(case, D, B, acc[2], port)
    B[ud2] = U[ud2]
    return _schedule(case, D, B, U) if gbf_usage(case, B, U) <= acc[0] else r


def asearch_plus(D, acc, port):
    """A-Search+. acc = (GBF bytes, LBF bytes, PEs), port = GBF port width in bytes per cycle."""
    candidates = []
    for case in CASES:
        r = _port_aware_case(case, D, acc, port)
        if r is not None:
            candidates.append(_reunroll(_refit_tiles(r, D, acc[0]), D, acc, port))
    return min(candidates, key=lambda r: (r['traffic_exact'], r['gbf']))
