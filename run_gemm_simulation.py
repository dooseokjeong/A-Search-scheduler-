"""Simulated latency and energy of M1-M10 on the three accelerators, written to gemm_simulation.csv."""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'simulator'))
from simulator import SCHEDULERS, lower_bound_ns, simulate  # noqa: E402
from asearch_plus import ACCELERATORS, WORKLOADS  # noqa: E402

results = simulate({(w, a, s): (s, D, a) for w, D in WORKLOADS.items() for a in ACCELERATORS for s in SCHEDULERS})
with open(os.path.join(HERE, 'gemm_simulation.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['workload', 'accelerator', 'scheduler', 'latency_ns', 'latency_over_lower_bound', 'energy_pj_per_mac'])
    for (w, a, s), r in results.items():
        x = r['latency_ns'] / lower_bound_ns(WORKLOADS[w], a)
        e = r['energy_pj'] / r['macs']
        out.writerow([w, a, s, r['latency_ns'], round(x, 3), round(e, 3)])
        print(f'{w:4}{a:3} {s:13} {x:8.2f} x lower bound {e:8.2f} pJ/MAC')
