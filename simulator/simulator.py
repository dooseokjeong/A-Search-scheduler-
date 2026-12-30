"""Python interface to the execution simulator: schedules, latency, energy and the latency lower bound."""
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'asearch'))
from asearch_plus import (ACCELERATORS, ARRAYS, CASES, GBF_PORT, M, N, S,  # noqa: E402
                          asearch, asearch_plus, port_unrolling)

DRAM_CONFIG = {'A1': 'lpddr4.ini', 'A2': 'lpddr4.ini', 'A3': 'hbm2.ini'}
PEAK_DRAM = {'A1': 19.28, 'A2': 19.28, 'A3': 256}  # bytes per ns
# Energy: pJ per byte for the buffers, pJ per 8-bit MAC (45 nm, Horowitz, ISSCC 2014). DRAM is from DRAMsim3.
E_GBF, E_LBF, E_MAC = 12.5, 2.5, 0.3
SCHEDULERS = ('blocked', 'asearch', 'asearch_plus')


def _loop_order(case):
    """Outer loops, innermost first."""
    _, (d1, d2), (_, _, ud2) = CASES[case]
    return ud2, d1, d2


def _blocked(D, acc, port):
    """Fixed blocked GEMM: the GBF is split equally among the arrays, with port-aware unrolling."""
    b = int(math.sqrt(acc[0] / 3))
    B, order = tuple(min(b, d) for d in D), (S, N, M)
    n_pe, k = acc[2], order[0]
    pa = next(x for x in ARRAYS if k not in ARRAYS[x])
    U = [1, 1, 1]
    U[k] = min(port_unrolling(pa, n_pe, port), B[k])
    i, j = sorted((d for d in range(3) if d != k), key=lambda d: -B[d])
    U[i] = min(B[i], n_pe // U[k])
    U[j] = max(1, min(B[j], n_pe // (U[k] * U[i])))
    U[k] = max(U[k], min(B[k], n_pe // (U[i] * U[j])))
    return B, tuple(U), order


def schedule(name, D, a):
    """Tiles, unrolling and outer loop order of a scheduler for the GEMM D = (N, S, M) on accelerator a."""
    if name == 'blocked':
        return _blocked(D, ACCELERATORS[a], GBF_PORT[a])
    r = asearch(D, ACCELERATORS[a]) if name == 'asearch' else asearch_plus(D, ACCELERATORS[a], GBF_PORT[a])
    return r['B'], r['U'], _loop_order(r['case'])


def simulate(jobs, workers=os.cpu_count(), kmax=100_000_000):
    """jobs: {key: (scheduler, D, accelerator)}. Returns {key: result} with latency in ns and energy in pJ."""
    binary = os.path.join(HERE, 'build', 'sim')
    if not os.path.exists(binary):
        raise SystemExit('Simulator not built. Run simulator/build.sh first.')

    def run(item):
        key, (name, D, a) = item
        B, U, order = schedule(name, D, a)
        gbf, lbf, _ = ACCELERATORS[a]
        cfg = os.path.join('cfg', DRAM_CONFIG[a])
        line = ' '.join(map(str, ('job', cfg, gbf, lbf, GBF_PORT[a], *D, *B, *U, *order, kmax)))
        p = subprocess.run([binary], input=line + '\n', capture_output=True, text=True, cwd=HERE)
        out = p.stdout.split()
        if len(out) != 8:
            raise RuntimeError(f'simulator failed for {key}: {p.stderr}')
        ns, _, dram_pj, dram, gbf_bytes, macs, _ = map(float, out[1:])
        lbf_bytes = macs * (1 / U[M] + 1 / U[N] + 2 / U[S])
        energy = dram_pj + gbf_bytes * E_GBF + lbf_bytes * E_LBF + macs * E_MAC
        return key, dict(latency_ns=ns, energy_pj=energy, dram_bytes=dram, macs=macs, B=B, U=U)

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(run, jobs.items()))


def lower_bound_ns(D, a):
    """max(compute time with all PEs busy, minimum DRAM traffic at the peak DRAM bandwidth)."""
    gbf, _, n_pe = ACCELERATORS[a]
    out = subprocess.check_output([os.path.join(HERE, 'build', 'exhaustive'), *map(str, D), str(gbf)])
    return max(math.prod(D) / n_pe, int(out.split()[0]) / PEAK_DRAM[a])
