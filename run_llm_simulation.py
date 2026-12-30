"""End-to-end LLM inference time (batch 16, 1024 input and 3072 output tokens), written to llm_simulation.csv.

Attention GEMMs are per sequence and per query head. Decode attention is simulated at four KV-cache lengths and
interpolated. Vector operations run at 256, 128 and 1024 elements per cycle on accelerators 1, 2 and 3.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'simulator'))
from simulator import SCHEDULERS, simulate  # noqa: E402
from asearch_plus import ACCELERATORS  # noqa: E402

# layers, hidden size, query heads, KV heads, head dimension, FFN size
MODELS = {'Gemma2-27B': (46, 4608, 32, 16, 128, 36864), 'Llama3.1-70B': (80, 8192, 64, 8, 128, 28672),
          'Qwen2.5-72B': (80, 8192, 64, 8, 128, 29568)}
VECTOR_WIDTH = {'A1': 256, 'A2': 128, 'A3': 1024}
BATCH, PROMPT, TOTAL = 16, 1024, 4096
LENGTHS = [1024, 2048, 3072, 4095]


def gemms(model, phase, L):
    """[(N, S, M), calls] of one layer."""
    _, d, h, kv, dh, ff = MODELS[model]
    n = PROMPT if phase == 'prefill' else 1  # tokens per sequence
    N = BATCH * n
    return [((N, d, h * dh), 1), ((N, d, kv * dh), 2), ((N, h * dh, d), 1),  # Q, K and V, output projection
            ((N, d, ff), 2), ((N, ff, d), 1),                                # FFN gate and up, down
            ((n, dh, L), h * BATCH), ((n, L, dh), h * BATCH)]                # attention scores, context


def vector_ops(model, phase, L):
    """RMSNorm, residual additions, activation and gating, rotary embedding, softmax."""
    _, d, h, kv, dh, ff = MODELS[model]
    N = BATCH * (PROMPT if phase == 'prefill' else 1)
    return N * (6 * d + 2 * ff + 3 * (h + kv) * dh) + 3 * N * h * L


def interpolate_sum(values):
    """Sum over all decode steps of the piecewise-linear function through (LENGTHS, values)."""
    total = 0
    for L in range(PROMPT, TOTAL):
        i = max(k for k in range(len(LENGTHS) - 1) if LENGTHS[k] <= L)
        t = (L - LENGTHS[i]) / (LENGTHS[i + 1] - LENGTHS[i])
        total += values[i] * (1 - t) + values[i + 1] * t
    return total


points = [('prefill', PROMPT)] + [('decode', L) for L in LENGTHS]
jobs = {(s, D, a): (s, D, a) for m in MODELS for a in ACCELERATORS for s in SCHEDULERS
        for phase, L in points for D, _ in gemms(m, phase, L)}
print(f'Simulating {len(jobs)} GEMMs ...', flush=True)
results = simulate(jobs, kmax=60_000_000)

with open(os.path.join(HERE, 'llm_simulation.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['model', 'accelerator', 'scheduler', 'prefill_s', 'decode_s'])
    for m in MODELS:
        for a in ACCELERATORS:
            for s in SCHEDULERS:
                t = [MODELS[m][0] * 1e-9 * (sum(c * results[s, D, a]['latency_ns'] for D, c in gemms(m, phase, L))
                                            + vector_ops(m, phase, L) / VECTOR_WIDTH[a]) for phase, L in points]
                prefill, decode = t[0], interpolate_sum(t[1:])
                out.writerow([m, a, s, round(prefill, 3), round(decode, 1)])
                print(f'{m:13}{a:3} {s:13} prefill {prefill:8.1f} s   decode {decode:8.0f} s')
