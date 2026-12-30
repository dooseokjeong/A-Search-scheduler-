"""Print the A-Search and A-Search+ schedules of M1-M10, or of one GEMM: run_schedule.py [N S M]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'asearch'))
from asearch_plus import ACCELERATORS, GBF_PORT, WORKLOADS, asearch, asearch_plus  # noqa: E402

if len(sys.argv) not in (1, 4):
    sys.exit(__doc__)
workloads = {'GEMM': tuple(map(int, sys.argv[1:]))} if len(sys.argv) == 4 else WORKLOADS
print(f"{'':5}{'acc':4}{'scheduler':10} {'case':5}{'tiles N/S/M':>18}{'unrolling N/S/M':>18}{'GBF KB':>11}{'DRAM MB':>12}")
for w, D in workloads.items():
    for a, acc in ACCELERATORS.items():
        for name, r in (('A-Search', asearch(D, acc)), ('A-Search+', asearch_plus(D, acc, GBF_PORT[a]))):
            print(f"{w:5}{a:4}{name:10} {r['case']:5}{'/'.join(map(str, r['B'])):>18}{'/'.join(map(str, r['U'])):>18}"
                  f"{r['gbf'] / 1024:11.2f}{r['traffic'] / 2**20:12.2f}")
