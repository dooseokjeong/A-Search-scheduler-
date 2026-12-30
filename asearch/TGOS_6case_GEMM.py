import os
import pickle

import pandas as pd
from math import ceil, sqrt, floor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TGOS_DATA_DIR = os.path.join(SCRIPT_DIR, 'TGOS_data')

# ====================================================
# Network Configuration
# ====================================================

# X(N x S)
# W(S x M)
# O(N x M)

# ====================================================
# Constants
# ====================================================
# GB_memory = 1*1024*1024        # BIG(A1) : 32, SMALL(A2) : 6, PEAK-TOPS(A3) : 1
# LB_memoery = 1
# Npe = 64*1024                   # BIG : 32, SMALL : 8, PEAK-TOPS : 128

n0 = 2

# max_throughput_en = 0   # 1 for true. 0 for false.

# ====================================================
# Configurations
# ====================================================
def make_config_map_from_NSM(N, S, M, Us, Un, Um):
    config_map = {
        0: {
            0: lambda: [S*N*M, S*N*M, n0*N*M, 0, Us, 1, Un*Us],
            1: lambda: [S*N*M, S*N*M, n0*N*M, Us, 0, 1, Us*Um]
        },
        1: {
            0: lambda: [S*N*M, n0*S*N*M, N*S, 0, Um, 1, Un*Um],
            1: lambda: [S*N*M, n0*S*N*M, N*S, Um, 0, 1, Us*Um]
        },
        2: {
            0: lambda: [n0*S*N*M, S*N*M, M*S, Un, 0, 1, Un*Um],
            1: lambda: [n0*S*N*M, S*N*M, M*S, 0, Un, 1, Un*Us]
        }
    }
    return config_map

loop_info = {
    0: {
        0: ("[6, 3, 4]"),
        1: ("[6, 4, 3]")
    },
    1: {
        0: ("[3, 6, 4]"),
        1: ("[4, 6, 3]")
    },
    2: {
        0: ("[3, 4, 6]"),
        1: ("[4, 3, 6]")
    }
}


# ====================================================
# Utility Functions
# ====================================================
def calculate_optimal_points(a1, a2, a3, b1, b2, b3, b4, GB_memory):
    common = GB_memory*b3 + b1*b2 - b3*b4
    x1 = (GB_memory - b4) / (b1 + sqrt(common*a2/a1))
    x2 = (GB_memory - b4) / (b2 + sqrt(common*a1/a2))
    return floor(x1), floor(x2)    

def out_of_boundary_check(bn, bm, bs, N, M, S):
    bn = min(bn, N)
    bm = min(bm, M)
    bs = min(bs, S)
    return bn, bm, bs

def memory_capacity(b1, b2, b3, b4, x1, x2):
    return b1*x1 + b2*x2 + b3*x1*x2 + b4

def unroll_parameter(max_throughput_en, Bpuc, Buc1, Buc2, Npe):         # {Bpuc, Buc1, Buc2} = {Bs, Bn, Bm}   (unordered parameter)
    Upuc_result = min(Bpuc, Npe)
    flag = 0
    if max_throughput_en == 0:
        Uuc1_result = 1
        Uuc2_result = 1
    else:   # max_throughput_en == 1
        if floor(Npe/Upuc_result) >= 2:
            Uuc1_result = min(Buc1, floor(Npe/Upuc_result))
            flag = 1
            if floor(Npe/Upuc_result/Uuc1_result) >= 2:
                # Uuc2_result = min(Buc2, floor(Npe/Upuc_result/Uuc1_result))
                Uuc2_result = floor(Npe/Upuc_result/Uuc1_result)
                flag = 2
            else:
                Uuc2_result = 1
        else:
            Uuc1_result = 1
            Uuc2_result = 1
    return flag, Upuc_result, Uuc1_result, Uuc2_result    # for cases, order different ; Un, Um, Us = max_throughput_case()


def pe_occupancy(unroll_level, Npe, upuc, uuc1, uuc2, bpuc, buc1, buc2, puc, uc1, uc2):      # PUC, UC1, UC2 = {N, M, S} unordered parameter
    if unroll_level == 0:   
        unit_task = puc
        unit_block = bpuc
        unit_pe = upuc
    elif unroll_level == 1:
        unit_task = puc*uc1
        unit_block = bpuc*buc1
        unit_pe = upuc*uuc1
    elif unroll_level == 2:
        unit_task = puc*uc1*uc2
        unit_block = bpuc*buc1*buc2
        unit_pe = upuc*uuc1*uuc2
    
    pe_util_block = (unit_pe*floor(unit_block/unit_pe)+unit_block%unit_pe)/ceil(unit_block/unit_pe)/unit_pe*100
    N_block = floor(unit_task/unit_block)
    block_redun = unit_task%unit_block
    if block_redun == 0:
        pe_util_block_redun = 0
        N_iter = N_block
    else:
        pe_util_block_redun = (unit_pe*floor(block_redun/unit_pe)+block_redun%unit_pe)/ceil(block_redun/unit_pe)/unit_pe*100
        N_iter = N_block + 1
    
    pe_occ = (pe_util_block*N_block + pe_util_block_redun)/N_iter*(unit_pe/Npe)
    
    return pe_occ

# ====================================================
# DRAM traffic & Buffer usage(capacity) calculation with non maximum throughput strategy (just compare 6 cases) 
# ====================================================
def opt_single(M, N, S, GB_memory, Npe):
    results_base = []
    results_unroll = []
    
    for outer_idx in range(3):
        for inner_idx in range(2):
            # -------------------------------------
            # 1) Baseline (before unroll, Us=Un=Um=1)
            # -------------------------------------
            config_map_base = make_config_map_from_NSM(N, S, M, 1, 1, 1)
            a1_b, a2_b, a3_b, b1_b, b2_b, b3_b, b4_b = config_map_base[outer_idx][inner_idx]()
            
            if outer_idx == 0:
                temp_Bn_b, temp_Bm_b = calculate_optimal_points(a1_b, a2_b, a3_b, b1_b, b2_b, b3_b, b4_b, GB_memory)
                temp_Bs_b = 1
                Bn_b, Bm_b, Bs_b = out_of_boundary_check(temp_Bn_b, temp_Bm_b, temp_Bs_b, N, M, S)
                
                if inner_idx == 0:  # mm-nn-ss-sss-{}
                    # Bpuc = Bm_b
                    # Buc1 = Bn_b
                    # Buc2 = Bs_b
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bm_b, Bn_b, Bs_b, Npe)
                    Um_b = Upuc_b
                    Un_b = Uuc1_b
                    Us_b = min(S, Uuc2_b)
                    
                    DRAM_traffic_b = n0*Bn_b*Bm_b*ceil(N/Bn_b)*ceil(M/Bm_b) + Un_b*Us_b*ceil(Bn_b/Un_b)*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b) + Bm_b*Us_b*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b)
                    Ope_b = pe_occupancy(0, Npe, Um_b, Un_b, Us_b, Bm_b, Bn_b, Bs_b, M, N, S)
                    
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bm_b, Bn_b, Bs_b, Npe)
                    temp_Um_u = Upuc_u
                    temp_Un_u = Uuc1_u
                    temp_Us_u = min(S, Uuc2_u)
                    
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bn_u, temp_Bm_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bs_u = temp_Us_u
                    
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
                    
                    DRAM_traffic_u = n0*Bn_u*Bm_u*ceil(N/Bn_u)*ceil(M/Bm_u) + Un_u*Us_u*ceil(Bn_u/Un_u)*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u) + Bm_u*Us_u*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Um_u, Un_u, Us_u, Bm_u, Bn_u, Bs_u, M, N, S)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bn_u, Bm_u)
                    
                elif inner_idx == 1:
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bn_b, Bm_b, Bs_b, Npe)
                    Un_b = Upuc_b
                    Um_b = Uuc1_b
                    Us_b = min(S, Uuc2_b)
           
                    DRAM_traffic_b = n0*Bn_b*Bm_b*ceil(N/Bn_b)*ceil(M/Bm_b) + Us_b*Bn_b*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b) + Um_b*Us_b*ceil(Bm_b/Um_b)*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b)
                    Ope_b = pe_occupancy(0, Npe, Un_b, Um_b, Us_b, Bn_b, Bm_b, Bs_b, N, M, S)
                    
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bn_b, Bm_b, Bs_b, Npe)
                    temp_Un_u = Upuc_u
                    temp_Um_u = Uuc1_u
                    temp_Us_u = min(S, Uuc2_u)
                    
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bn_u, temp_Bm_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bs_u = temp_Us_u
                    
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
                    
                    DRAM_traffic_u = n0*Bn_u*Bm_u*ceil(N/Bn_u)*ceil(M/Bm_u) + Us_u*Bn_u*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u) + Um_u*Us_u*ceil(Bm_u/Um_u)*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Un_u, Um_u, Us_u, Bn_u, Bm_u, Bs_u, N, M, S)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bn_u, Bm_u)
                    
           
            elif outer_idx == 1:
                temp_Bn_b, temp_Bs_b = calculate_optimal_points(a1_b, a2_b, a3_b, b1_b, b2_b, b3_b, b4_b, GB_memory)
                temp_Bm_b = 1
                Bn_b, Bm_b, Bs_b = out_of_boundary_check(temp_Bn_b, temp_Bm_b, temp_Bs_b, N, M, S)
                
                if inner_idx == 0:  
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bs_b, Bn_b, Bm_b, Npe)
                    Us_b = Upuc_b
                    Un_b = Uuc1_b
                    Um_b = min(M, Uuc2_b)
           
                    DRAM_traffic_b = n0*Um_b*Un_b*ceil(Bn_b/Un_b)*ceil(Bm_b/Um_b)*ceil(M/Bm_b)*ceil(S/Bs_b)*ceil(N/Bn_b) + Bs_b*Bn_b*ceil(S/Bs_b)*ceil(N/Bn_b) + Um_b*Bs_b*ceil(Bm_b/Um_b)*ceil(M/Bm_b)*ceil(S/Bs_b)*ceil(N/Bn_b)
                    Ope_b = pe_occupancy(0, Npe, Us_b, Un_b, Um_b, Bs_b, Bn_b, Bm_b, S, N, M)
           
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bs_b, Bn_b, Bm_b, Npe)
                    temp_Us_u = Upuc_u
                    temp_Un_u = Uuc1_u
                    temp_Um_u = min(M, Uuc2_u)
           
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bn_u, temp_Bs_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bm_u = temp_Um_u
           
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
                    
                    DRAM_traffic_u = n0*Um_u*Un_u*ceil(Bn_u/Un_u)*ceil(Bm_u/Um_u)*ceil(M/Bm_u)*ceil(S/Bs_u)*ceil(N/Bn_u) + Bs_u*Bn_u*ceil(S/Bs_u)*ceil(N/Bn_u) + Um_u*Bs_u*ceil(Bm_u/Um_u)*ceil(M/Bm_u)*ceil(S/Bs_u)*ceil(N/Bn_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Us_u, Un_u, Um_u, Bs_u, Bn_u, Bm_u, S, N, M)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bn_u, Bs_u)
                    
                elif inner_idx == 1:
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bn_b, Bs_b, Bm_b, Npe)
                    Un_b = Upuc_b
                    Us_b = Uuc1_b
                    Um_b = min(M, Uuc2_b)
                    
                    DRAM_traffic_b = n0*Um_b*Bn_b*ceil(Bm_b/Um_b)*ceil(M/Bm_b)*ceil(S/Bs_b)*ceil(N/Bn_b) + Bn_b*Bs_b*ceil(S/Bs_b)*ceil(N/Bn_b) + Um_b*Us_b*ceil(Bs_b/Us_b)*ceil(Bm_b/Um_b)*ceil(M/Bm_b)*ceil(S/Bs_b)*ceil(N/Bn_b)
                    Ope_b = pe_occupancy(0, Npe, Un_b, Us_b, Um_b, Bn_b, Bs_b, Bm_b, N, S, M)
            
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bn_b, Bs_b, Bm_b, Npe)
                    temp_Un_u = Upuc_u
                    temp_Us_u = Uuc1_u
                    temp_Um_u = min(M, Uuc2_u)
           
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bn_u, temp_Bs_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bm_u = temp_Um_u
           
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
            
                    DRAM_traffic_u = n0*Um_u*Bn_u*ceil(Bm_u/Um_u)*ceil(M/Bm_u)*ceil(S/Bs_u)*ceil(N/Bn_u) + Bn_u*Bs_u*ceil(S/Bs_u)*ceil(N/Bn_u) + Um_u*Us_u*ceil(Bs_u/Us_u)*ceil(Bm_u/Um_u)*ceil(M/Bm_u)*ceil(S/Bs_u)*ceil(N/Bn_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Un_u, Us_u, Um_u, Bn_u, Bs_u, Bm_u, N, S, M)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bn_u, Bs_u)
            
            
            elif outer_idx == 2:
                temp_Bs_b, temp_Bm_b = calculate_optimal_points(a1_b, a2_b, a3_b, b1_b, b2_b, b3_b, b4_b, GB_memory)
                temp_Bn_b = 1
                Bn_b, Bm_b, Bs_b = out_of_boundary_check(temp_Bn_b, temp_Bm_b, temp_Bs_b, N, M, S)
                
                if inner_idx == 0:
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bs_b, Bm_b, Bn_b, Npe)
                    Us_b = Upuc_b
                    Um_b = Uuc1_b
                    Un_b = min(N, Uuc2_b)
                    
                    DRAM_traffic_b = n0*Um_b*Un_b*ceil(Bm_b/Um_b)*ceil(Bn_b/Un_b)*ceil(N/Bn_b)*ceil(S/Bs_b)*ceil(M/Bm_b) + Un_b*Bs_b*ceil(Bn_b/Un_b)*ceil(N/Bn_b)*ceil(S/Bs_b)*ceil(M/Bm_b) + Bs_b*Bm_b*ceil(S/Bs_b)*ceil(M/Bm_b)
                    Ope_b = pe_occupancy(0, Npe, Us_b, Um_b, Un_b, Bs_b, Bm_b, Bn_b, S, M, N)
                
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bs_b, Bm_b, Bn_b, Npe)
                    temp_Us_u = Upuc_u
                    temp_Um_u = Uuc1_u
                    temp_Un_u = min(N, Uuc2_u)
           
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bs_u, temp_Bm_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bn_u = temp_Un_u
           
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
                
                    DRAM_traffic_u = n0*Um_u*Un_u*ceil(Bm_u/Um_u)*ceil(Bn_u/Un_u)*ceil(N/Bn_u)*ceil(S/Bs_u)*ceil(M/Bm_u) + Un_u*Bs_u*ceil(Bn_u/Un_u)*ceil(N/Bn_u)*ceil(S/Bs_u)*ceil(M/Bm_u) + Bs_u*Bm_u*ceil(S/Bs_u)*ceil(M/Bm_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Us_u, Um_u, Un_u, Bs_u, Bm_u, Bn_u, S, M, N)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bs_u, Bm_u)
                    
                elif inner_idx == 1:
                    _, Upuc_b, Uuc1_b, Uuc2_b = unroll_parameter(0, Bm_b, Bs_b, Bn_b, Npe)
                    Um_b = Upuc_b
                    Us_b = Uuc1_b
                    Un_b = min(N, Uuc2_b)
                    
                    DRAM_traffic_b = n0*Un_b*Bm_b*ceil(Bn_b/Un_b)*ceil(N/Bn_b)*ceil(S/Bs_b)*ceil(M/Bm_b) + Un_b*Us_b*ceil(Bs_b/Us_b)*ceil(Bn_b/Un_b)*ceil(N/Bn_b)*ceil(S/Bs_b)*ceil(M/Bm_b) + Bm_b*Bs_b*ceil(S/Bs_b)*ceil(M/Bm_b)
                    Ope_b = pe_occupancy(0, Npe, Um_b, Us_b, Un_b, Bm_b, Bs_b, Bn_b, M, S, N)
                    
                    unroll_flag, Upuc_u, Uuc1_u, Uuc2_u = unroll_parameter(1, Bm_b, Bs_b, Bn_b, Npe)
                    temp_Um_u = Upuc_u
                    temp_Us_u = Uuc1_u
                    temp_Un_u = min(N, Uuc2_u)
           
                    config_map_unroll = make_config_map_from_NSM(N, S, M, temp_Us_u, temp_Un_u, temp_Um_u)
                    a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u = config_map_unroll[outer_idx][inner_idx]()
                    
                    temp_Bs_u, temp_Bm_u = calculate_optimal_points(a1_u, a2_u, a3_u, b1_u, b2_u, b3_u, b4_u, GB_memory)
                    temp_Bn_u = temp_Un_u
           
                    Bn_u, Bm_u, Bs_u = out_of_boundary_check(temp_Bn_u, temp_Bm_u, temp_Bs_u, N, M, S)
                    Un_u, Um_u, Us_u = out_of_boundary_check(temp_Un_u, temp_Um_u, temp_Us_u, Bn_u, Bm_u, Bs_u)
                    
                    DRAM_traffic_u = n0*Un_u*Bm_u*ceil(Bn_u/Un_u)*ceil(N/Bn_u)*ceil(S/Bs_u)*ceil(M/Bm_u) + Un_u*Us_u*ceil(Bs_u/Us_u)*ceil(Bn_u/Un_u)*ceil(N/Bn_u)*ceil(S/Bs_u)*ceil(M/Bm_u) + Bm_u*Bs_u*ceil(S/Bs_u)*ceil(M/Bm_u)
                    Ope_u = pe_occupancy(unroll_flag, Npe, Um_u, Us_u, Un_u, Bm_u, Bs_u, Bn_u, M, S, N)
                    GBF_usage_u = memory_capacity(b1_u, b2_u, b3_u, b4_u, Bs_u, Bm_u)
                
                
            Buffer_traffic_b = n0*Um_b*Un_b*ceil(Bm_b/Um_b)*ceil(Bn_b/Un_b)*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b) + \
                                    Un_b*Us_b*ceil(Bm_b/Um_b)*ceil(Bn_b/Un_b)*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b) + Um_b*Us_b*ceil(Bm_b/Um_b)*ceil(Bn_b/Un_b)*ceil(Bs_b/Us_b)*ceil(S/Bs_b)*ceil(M/Bm_b)*ceil(N/Bn_b)
            
            Buffer_traffic_u = n0*Um_u*Un_u*ceil(Bm_u/Um_u)*ceil(Bn_u/Un_u)*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u) + \
                                    Un_u*Us_u*ceil(Bm_u/Um_u)*ceil(Bn_u/Un_u)*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u) + Um_u*Us_u*ceil(Bm_u/Um_u)*ceil(Bn_u/Un_u)*ceil(Bs_u/Us_u)*ceil(S/Bs_u)*ceil(M/Bm_u)*ceil(N/Bn_u)
            
            GBF_util_u = round(GBF_usage_u/GB_memory*100, 2)    
            buf_level = loop_info[outer_idx][inner_idx]
            
            results_base.append({
                "M": M,
                "N": N,
                "S": S,
                "Buffer level": buf_level,
                "Bm_base": int(Bm_b),
                "Bn_base": int(Bn_b),
                "Bs_base": int(Bs_b),
                "Ope_base" : round(Ope_b, 1),
                # "GBF usage_base": f"{int(Memory_capacity_b)} ({Memory_util_b:.1f})",
                "DRAM traffic_base": DRAM_traffic_b,
                "Buffer traffic_base": Buffer_traffic_b,
                "Um": int(Um_b),
                "Un": int(Un_b),
                "Us": int(Us_b),
                "a1": int(a1_b),
                "a2": int(a2_b),
                "a3": int(a3_b),
                "b1": int(b1_b),
                "b2": int(b2_b),
                "b3": int(b3_b),
                "b4": int(b4_b)
                # "Buffer traffic_base": Buffer_traffic_b
            })
            
            results_unroll.append({
                "Unroll_flag": unroll_flag,
                "Bm_unroll": int(Bm_u),
                "Bn_unroll": int(Bn_u),
                "Bs_unroll": int(Bs_u),
                "Buffer level": buf_level,
                "Um": int(Um_u),
                "Un": int(Un_u),
                "Us": int(Us_u),
                "Ope_unroll": round(Ope_u, 1),
                "GBF usage_unroll": f"{int(GBF_usage_u)} ({GBF_util_u:.2f})",
                "GBF usage_unroll_raw": int(GBF_usage_u),
                "DRAM traffic_unroll": DRAM_traffic_u,
                "Buffer traffic_unroll": Buffer_traffic_u,
                "a1": int(a1_u),
                "a2": int(a2_u),
                "a3": int(a3_u),
                "b1": int(b1_u),
                "b2": int(b2_u),
                "b3": int(b3_u),
                "b4": int(b4_u)
                # "Buffer traffic_unroll": Buffer_traffic_u
            })
            
    optimal_result_base = min(results_base, key=lambda x: x["DRAM traffic_base"])
    optimal_result_unroll = min(results_unroll, key=lambda x: x["DRAM traffic_unroll"])
    
    return results_base, results_unroll, optimal_result_base, optimal_result_unroll

# ====================================================
# Multi-Dimension Execution (10 cases x 6 strategies) for Plot Overlay
# ====================================================
def compute_tgos_points(dimensions, GB_memory, Npe):
    """각 (N,S,M) 차원에 대해 6가지 loop 전략(unroll)의 (GBF usage, DRAM traffic)을 계산해서
    {(N, S, M): [ {Buffer_level, GBF_usage, DRAM_traffic}, ... x6 ]} 형태로 반환한다."""
    all_points = {}
    for _, N, S, M in dimensions:
        _, res_unroll, _, _ = opt_single(M, N, S, GB_memory, Npe)
        points = [
            {
                "Buffer_level": r["Buffer level"],
                "GBF_usage": r["GBF usage_unroll_raw"],
                "DRAM_traffic": r["DRAM traffic_unroll"],
            }
            for r in res_unroll
        ]
        all_points[(N, S, M)] = points
    return all_points


def main_all_dimensions():
    """10개 dimension에 대해 TGOS 6-case 결과를 계산하고 pkl로 저장한다."""
    ################ Matrix size selection (N, S, M) ####################
    # plot_Exhaustive_GEMM1.py / plot_Exhaustive_GEMM2.py 와 동일한 10개 조합
    dimensions = [
        ("M1", 16384, 1024, 128),
        ("M2", 16384, 8192, 1024),
        ("M3", 16384, 4608, 4096),
        ("M4", 16384, 4608, 36864),
        ("M5", 16384, 29568, 8192),
        ("M6", 16, 1024, 128),
        ("M7", 16, 8192, 1024),
        ("M8", 16, 4608, 4096),
        ("M9", 16, 4608, 36864),
        ("M10", 16, 29568, 8192),
    ]
    ################ Matrix size selection (N, S, M) ####################

    GB_memory = 32 * 1024 * 1024
    Npe = 32 * 1024

    print(f"### TGOS 6-case GEMM: computing (GBF usage, DRAM traffic) for {len(dimensions)} dimensions ###")
    print(f"Hardware: GB_memory={GB_memory}, Npe={Npe}")
    print("-" * 50)

    os.makedirs(TGOS_DATA_DIR, exist_ok=True)
    all_points = compute_tgos_points(dimensions, GB_memory, Npe)

    for name, N, S, M in dimensions:
        points = all_points[(N, S, M)]
        save_path = os.path.join(TGOS_DATA_DIR, f'results_TGOS_{N}_{S}_{M}.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(points, f)

        print(f"[{name}] (N={N}, S={S}, M={M}) -> {save_path}")
        for p in points:
            print(f"    Buffer level {p['Buffer_level']}: GBF usage = {p['GBF_usage']}, DRAM traffic = {p['DRAM_traffic']}")

    print("-" * 50)
    print("완료: 모든 dimension의 TGOS 6-case 결과가 TGOS_data/ 에 저장되었습니다.")


def main_single_dimension():
    """주어진 1개 dimension(N, S, M)에 대한 TGOS 6-case 결과를 print만 한다 (pkl 저장 없음)."""
    ################ Matrix size selection (single N, S, M) ####################
    name, N, S, M = "M1", 16384,4608,36864
    ################ Matrix size selection (single N, S, M) ####################

    GB_memory = 32 * 1024 * 1024
    Npe = 1

    print(f"### TGOS 6-case GEMM: single dimension result ###")
    print(f"[{name}] (N={N}, S={S}, M={M}), GB_memory={GB_memory}, Npe={Npe}")
    print("-" * 50)

    results_base, results_unroll, optimal_result_base, optimal_result_unroll = opt_single(M, N, S, GB_memory, Npe)

    for rb, ru in zip(results_base, results_unroll):
        print(f"Buffer level {rb['Buffer level']}:")
        print(f"  [base]   Bn={rb['Bn_base']}, Bm={rb['Bm_base']}, Bs={rb['Bs_base']}, "
              f"Ope={rb['Ope_base']}, DRAM traffic={rb['DRAM traffic_base']/1024/1024}, Buffer traffic={rb['Buffer traffic_base']}")
        print(f"  [unroll] Bn={ru['Bn_unroll']}, Bm={ru['Bm_unroll']}, Bs={ru['Bs_unroll']}, "
              f"  Un={ru['Un']}, Um={ru['Um']}, Us={ru['Us']}, "
              f"Ope={ru['Ope_unroll']}, GBF usage={ru['GBF usage_unroll']}, "
              f"DRAM traffic={ru['DRAM traffic_unroll']}, Buffer traffic={ru['Buffer traffic_unroll']}")

    print("-" * 50)
    print(f"[Optimal - base]   Buffer level {optimal_result_base['Buffer level']}, "
          f"DRAM traffic={optimal_result_base['DRAM traffic_base']}")
    print(f"[Optimal - unroll] Buffer level {optimal_result_unroll['Buffer level']}, "
          f"DRAM traffic={optimal_result_unroll['DRAM traffic_unroll']}")


if __name__ == "__main__":
    main_all_dimensions()
    # main_single_dimension()

