# A-Search

Fast analytical scheduling of GEMM loop nests for LLM accelerators. This repository contains

- **A-Search**, which derives loop order, tiling and unrolling in closed form from six cases per GEMM,
- **A-Search+**, an optional extension with tile refitting and port-aware unrolling,
- a tile-level **accelerator simulator** coupled to [DRAMsim3](https://github.com/umd-memsys/DRAMsim3), which gives the latency and energy of a schedule.

A GEMM is Y(N×M) = X(N×S) · W(S×M) with 8-bit operands.

| Path | Content |
|---|---|
| `asearch/TGOS_6case_GEMM.py` | A-Search for one GEMM (`opt_single`). TGOS is the former name of A-Search. |
| `asearch/TGOS_LLM.py` | DRAM traffic and search time of A-Search for Gemma2-27B, Llama3.1-70B and Qwen2.5-72B |
| `asearch/asearch_plus.py` | A-Search+, accelerator parameters and the workloads M1–M10 |
| `simulator/sim.cpp` | Simulator |
| `simulator/simulator.py` | Python interface: schedules, energy model, blocked-GEMM baseline |
| `simulator/exhaustive.cpp` | Minimum DRAM traffic over all integer tiles, used for the latency lower bound |
| `simulator/cfg/` | DRAMsim3 configurations (LPDDR4-2400, HBM2), adapted from those shipped with DRAMsim3 (MIT license) |

## Schedules

Python 3 and pandas are required (`pip install -r requirements.txt`).

```bash
python run_schedule.py                    # M1-M10 on the three accelerators
python run_schedule.py 16384 8192 1024    # one GEMM: N S M
python asearch/TGOS_LLM.py                # LLM workloads, accelerator 3
```

From Python, with `asearch/` on the path:

```python
from asearch_plus import ACCELERATORS, GBF_PORT, asearch, asearch_plus
asearch((16384, 8192, 1024), ACCELERATORS['A1'])
asearch_plus((16384, 8192, 1024), ACCELERATORS['A1'], GBF_PORT['A1'])
```

## Simulation

Linux with git, CMake and g++ is required. The build script downloads a fixed version of DRAMsim3.

```bash
simulator/build.sh
python run_gemm_simulation.py    # latency and energy of M1-M10
python run_llm_simulation.py     # end-to-end LLM inference time
```

| | GBF | LBF | PEs | GBF port | DRAM |
|---|---|---|---|---|---|
| Accelerator 1 | 32 MB | 2 MB | 32 K | 1024 B/cycle | LPDDR4-2400, 19.3 GB/s |
| Accelerator 2 | 6 MB | 512 KB | 8 K | 512 B/cycle | LPDDR4-2400, 19.3 GB/s |
| Accelerator 3 | 1 MB | 256 KB | 128 K | 2048 B/cycle | HBM2, 256 GB/s |

The clock is 1 GHz. The GBF port widths and the DRAM types are assumptions.

The simulator prefetches upcoming tiles while the PEs compute, stalls the PEs when the GBF port is saturated, and adds the reduction latency of an adder tree when a new tile of the partially accumulated array starts. DRAMsim3 models the DRAM at cycle level. Large GEMMs are simulated for representative tiles and extrapolated. Contention in the on-chip network is not modeled. Energy uses 12.5 pJ/B for the GBF, 2.5 pJ/B for the LBF and 0.3 pJ per MAC, plus the DRAM energy from DRAMsim3.

## License

MIT, see [LICENSE](LICENSE).
