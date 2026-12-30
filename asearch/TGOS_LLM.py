import os
import time

import pandas as pd

from TGOS_6case_GEMM import opt_single

# ==============================================================================
# LLM Inference GEMM Workload Dictionary (Full Version)
# Format: [M, N, S]
# Settings: Batch Size(B)=16, Prompt Length(s_p)=1024, Max Context(L)=4096
# Decode Iterations: 4096 - 1024 = 3072 steps
# Attention (QK_score, SV_context): K/V differ per sequence, so each of the 16 sequences
# is a separate GEMM (N = 1024 in prefill, N = 1 in decode) and calls = heads * layers * 16.
# ==============================================================================

llm_workloads = {
    "Gemma2-27B": {
        # "metadata": {
        #     "layers": 46, "hidden_size": 4608, "ffn_size": 36864,
        #     "heads_q": 32, "heads_kv": 16, "head_dim": 128
        # },
        "prefill": {
            # N = B(16) * s_p(1024) = 16384
            "Q_gen":       {"shape": [4096, 16384, 4608],  "calls": 46},
            "K_gen":       {"shape": [2048, 16384, 4608],  "calls": 46},
            "V_gen":       {"shape": [2048, 16384, 4608],  "calls": 46},
            "O_proj":      {"shape": [4608, 16384, 4096],  "calls": 46},
            "QK_score":    {"shape": [1024, 1024, 128],   "calls": 23552}, # 32 heads * 46 layers
            "SV_context":  {"shape": [128, 1024, 1024],   "calls": 23552},
            "FFN_gate":    {"shape": [36864, 16384, 4608], "calls": 46},
            "FFN_up":      {"shape": [36864, 16384, 4608], "calls": 46},
            "FFN_down":    {"shape": [4608, 16384, 36864], "calls": 46}
        },
        "decode": {
            # N = B(16) * 1 = 16, L_curr = 1024 to 4096
            "Q_gen":       {"shape": [4096, 16, 4608],     "calls": 46},
            "K_gen":       {"shape": [2048, 16, 4608],     "calls": 46},
            "V_gen":       {"shape": [2048, 16, 4608],     "calls": 46},
            "O_proj":      {"shape": [4608, 16, 4096],     "calls": 46},
            "QK_score":    {"shape": ["L_curr", 1, 128],  "calls": 23552},
            "SV_context":  {"shape": [128, 1, "L_curr"],  "calls": 23552},
            "FFN_gate":    {"shape": [36864, 16, 4608],    "calls": 46},
            "FFN_up":      {"shape": [36864, 16, 4608],    "calls": 46},
            "FFN_down":    {"shape": [4608, 16, 36864],    "calls": 46}
        }
    },
    "Llama3.1-70B": {
        # "metadata": {
        #     "layers": 80, "hidden_size": 8192, "ffn_size": 28672,
        #     "heads_q": 64, "heads_kv": 8, "head_dim": 128
        # },
        "prefill": {
            "Q_gen":       {"shape": [8192, 16384, 8192],  "calls": 80},
            "K_gen":       {"shape": [1024, 16384, 8192],  "calls": 80}, # 8 heads * 128
            "V_gen":       {"shape": [1024, 16384, 8192],  "calls": 80},
            "O_proj":      {"shape": [8192, 16384, 8192],  "calls": 80},
            "QK_score":    {"shape": [1024, 1024, 128],   "calls": 81920}, # 64 heads * 80 layers
            "SV_context":  {"shape": [128, 1024, 1024],   "calls": 81920},
            "FFN_gate":    {"shape": [28672, 16384, 8192], "calls": 80},
            "FFN_up":      {"shape": [28672, 16384, 8192], "calls": 80},
            "FFN_down":    {"shape": [8192, 16384, 28672], "calls": 80}
        },
        "decode": {
            "Q_gen":       {"shape": [8192, 16, 8192],     "calls": 80},
            "K_gen":       {"shape": [1024, 16, 8192],     "calls": 80},
            "V_gen":       {"shape": [1024, 16, 8192],     "calls": 80},
            "O_proj":      {"shape": [8192, 16, 8192],     "calls": 80},
            "QK_score":    {"shape": ["L_curr", 1, 128],  "calls": 81920},
            "SV_context":  {"shape": [128, 1, "L_curr"],  "calls": 81920},
            "FFN_gate":    {"shape": [28672, 16, 8192],    "calls": 80},
            "FFN_up":      {"shape": [28672, 16, 8192],    "calls": 80},
            "FFN_down":    {"shape": [8192, 16, 28672],    "calls": 80}
        }
    },
    "Qwen2.5-72B": {
        # "metadata": {
        #     "layers": 80, "hidden_size": 8192, "ffn_size": 29568,
        #     "heads_q": 64, "heads_kv": 8, "head_dim": 128
        # },
        "prefill": {
            "Q_gen":       {"shape": [8192, 16384, 8192],  "calls": 80},
            "K_gen":       {"shape": [1024, 16384, 8192],  "calls": 80},
            "V_gen":       {"shape": [1024, 16384, 8192],  "calls": 80},
            "O_proj":      {"shape": [8192, 16384, 8192],  "calls": 80},
            "QK_score":    {"shape": [1024, 1024, 128],   "calls": 81920},
            "SV_context":  {"shape": [128, 1024, 1024],   "calls": 81920},
            "FFN_gate":    {"shape": [29568, 16384, 8192], "calls": 80},
            "FFN_up":      {"shape": [29568, 16384, 8192], "calls": 80},
            "FFN_down":    {"shape": [8192, 16384, 29568], "calls": 80}
        },
        "decode": {
            "Q_gen":       {"shape": [8192, 16, 8192],     "calls": 80},
            "K_gen":       {"shape": [1024, 16, 8192],     "calls": 80},
            "V_gen":       {"shape": [1024, 16, 8192],     "calls": 80},
            "O_proj":      {"shape": [8192, 16, 8192],     "calls": 80},
            "QK_score":    {"shape": ["L_curr", 1, 128],  "calls": 81920},
            "SV_context":  {"shape": [128, 1, "L_curr"],  "calls": 81920},
            "FFN_gate":    {"shape": [29568, 16, 8192],    "calls": 80},
            "FFN_up":      {"shape": [29568, 16, 8192],    "calls": 80},
            "FFN_down":    {"shape": [8192, 16, 29568],    "calls": 80}
        }
    }
}


# ====================================================
# LLM Simulation (DRAM traffic only, optimal-of-6-cases)
# ====================================================
def run_llm_simulation(llm_workloads, GB_memory, Npe):
    final_results = []
    decode_steps = 3072  # 4096 - 1024

    total_dse_search_time = 0.0  # 전체 opt_single(DSE) 호출 시간 합 (참고용, 로그 출력에만 사용)

    for model_name, phases in llm_workloads.items():
        print(f"Processing Model: {model_name}...")
        for phase_name, layers in phases.items():
            for layer_name, info in layers.items():
                shape = info["shape"]  # [M, N, S]
                calls = info["calls"]
                shape_nsm = [shape[1], shape[2], shape[0]]  # -> [N, S, M]

                layer_dse_time = 0.0  # 이 layer의 DSE(opt_single) 호출에만 소요된 시간

                if phase_name == "decode" and "L_curr" in shape:
                    # attention(QK_score/SV_context)만 step마다 dimension이 바뀌므로
                    # step마다 DSE를 다시 수행해야 함 -> decode_steps번 호출 시간의 합
                    total_dram = 0

                    for l_curr in range(1024, 4096):
                        current_shape = [l_curr if x == "L_curr" else x for x in shape]
                        M, N, S = current_shape

                        dse_t0 = time.time()
                        _, _, _, optimal_result_unroll = opt_single(M, N, S, GB_memory, Npe)
                        layer_dse_time += time.time() - dse_t0

                        total_dram += optimal_result_unroll["DRAM traffic_unroll"]

                    total_dram *= calls

                elif phase_name == "decode":
                    # dimension이 고정된 decode layer는 DSE를 1번만 수행하고,
                    # 실제로는 decode_steps번 반복 실행되므로 traffic만 그만큼 곱해줌
                    M, N, S = shape

                    dse_t0 = time.time()
                    _, _, _, optimal_result_unroll = opt_single(M, N, S, GB_memory, Npe)
                    layer_dse_time += time.time() - dse_t0

                    total_dram = optimal_result_unroll["DRAM traffic_unroll"] * decode_steps * calls

                else:
                    # Prefill은 layer당 shape가 고정이므로 DSE 1번, 반복 없음
                    M, N, S = shape

                    dse_t0 = time.time()
                    _, _, _, optimal_result_unroll = opt_single(M, N, S, GB_memory, Npe)
                    layer_dse_time += time.time() - dse_t0

                    total_dram = optimal_result_unroll["DRAM traffic_unroll"] * calls

                total_dse_search_time += layer_dse_time

                final_results.append({
                    "Model": model_name,
                    "Phase": phase_name,
                    "Layer": layer_name,
                    "Shape": shape_nsm,
                    "DRAM_Traffic": total_dram,
                    "DSE_Search_Time_sec": round(layer_dse_time, 6),
                })

    # CSV 저장
    df = pd.DataFrame(final_results)
    save_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = os.path.join(save_dir, "TGOS_LLM_result.csv")
    df.to_csv(file_name, index=False)
    print(f"Simulation complete (total DSE search time {total_dse_search_time:.2f}s). Results saved to {file_name}")
    return df


# ====================================================
# Execution
# ====================================================
if __name__ == "__main__":
    # 시스템 사양 설정 (예시 값)
    GB_MEMORY_SIZE = 1 * 1024 * 1024
    N_PE = 128 * 1024

    result_df = run_llm_simulation(llm_workloads, GB_MEMORY_SIZE, N_PE)
    print("simulation finish & save csv file")
