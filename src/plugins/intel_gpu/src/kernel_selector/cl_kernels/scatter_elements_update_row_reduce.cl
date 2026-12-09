// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/scatter_elements_update_common.cl"

// Destination-driven scatter reduction (SUM, MEAN, MIN, MAX): each work-group handles a tile of
// columns for one destination row, collecting contributing source rows in ascending order in local
// memory without atomics. Preconditions are checked by ScatterElementsUpdateKernelRowReduce::Fits.

KERNEL(scatter_elements_update_row_reduce)(OPTIONAL_SHAPE_INFO_ARG
                   const __global INPUT0_TYPE* data,
                   const __global INPUT1_TYPE* indices,
                   const __global INPUT2_TYPE* updates,
                   __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
                   , FUSED_OPS_DECLS
#endif
)
{
    const uint dest = get_global_id(1);
    const uint col_group = get_group_id(0);
    const uint lid = get_local_id(0);
    const uint lws = get_local_size(0);

    __local int src_rows[ROW_REDUCE_SRC_ROWS];
    __local uint lmem_offsets[ROW_REDUCE_LWS];
    __local uint src_count;

    // Partition source rows into contiguous per-thread stripes so the collected list is strictly
    // ascending (deterministic accumulation order) without atomics.
    const uint chunk = ((uint)ROW_REDUCE_SRC_ROWS + lws - 1u) / lws;
    const uint r_begin = min(lid * chunk, (uint)ROW_REDUCE_SRC_ROWS);
    const uint r_end = min(r_begin + chunk, (uint)ROW_REDUCE_SRC_ROWS);

    uint local_count = 0;
    for (uint r = r_begin; r < r_end; ++r) {
        int index = (int)indices[INPUT1_GET_INDEX(r, 0, 0, 0)];
        if (index < 0) {
            index += ROW_REDUCE_AXIS_SIZE;
        }
        if ((uint)index == dest) {
            ++local_count;
        }
    }
    lmem_offsets[lid] = local_count;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        uint total = 0;
        for (uint i = 0; i < lws; ++i) {
            const uint c = lmem_offsets[i];
            lmem_offsets[i] = total;
            total += c;
        }
        src_count = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (local_count > 0) {
        uint pos = lmem_offsets[lid];
        for (uint r = r_begin; r < r_end; ++r) {
            int index = (int)indices[INPUT1_GET_INDEX(r, 0, 0, 0)];
            if (index < 0) {
                index += ROW_REDUCE_AXIS_SIZE;
            }
            if ((uint)index == dest) {
                src_rows[pos++] = (int)r;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n_src = src_count;
    const uint col_begin = col_group * (uint)ROW_REDUCE_COLS_PER_WG;
    const uint col_end = min(col_begin + (uint)ROW_REDUCE_COLS_PER_WG, (uint)ROW_REDUCE_COLS);

    for (uint c = col_begin + lid; c < col_end; c += lws) {
        const uint out_idx = OUTPUT_GET_INDEX(dest, c, 0, 0);
        const uint in_idx = INPUT0_GET_INDEX(dest, c, 0, 0);
#if REDUCE_MODE == SUM_MODE || REDUCE_MODE == MEAN_MODE
        INPUT0_TYPE val;
        if (n_src == 0) {
            val = data[in_idx];
        } else {
            float acc = USE_INIT_VAL ? convert_float((half)data[in_idx]) : 0.0f;
            for (uint k = 0; k < n_src; ++k) {
                const uint r = (uint)src_rows[k];
                acc += convert_float((half)updates[INPUT2_GET_INDEX(r, c, 0, 0)]);
            }
#if REDUCE_MODE == MEAN_MODE
            acc /= (float)(n_src + (uint)USE_INIT_VAL);
#endif
            val = TO_INPUT0_TYPE(acc);
        }
#elif REDUCE_MODE == MIN_MODE || REDUCE_MODE == MAX_MODE
        INPUT0_TYPE val;
        uint start_k = 0;
        if (USE_INIT_VAL || n_src == 0) {
            val = data[in_idx];
        } else {
            val = updates[INPUT2_GET_INDEX((uint)src_rows[0], c, 0, 0)];
            start_k = 1;
        }
        for (uint k = start_k; k < n_src; ++k) {
            const uint r = (uint)src_rows[k];
            const INPUT0_TYPE upd = updates[INPUT2_GET_INDEX(r, c, 0, 0)];
#if REDUCE_MODE == MIN_MODE
            val = MIN(val, upd);
#else
            val = MAX(val, upd);
#endif
        }
#else
#error "Unsupported REDUCE_MODE in scatter_elements_update_row_reduce"
#endif
#if HAS_FUSED_OPS
        FUSED_OPS;
        output[out_idx] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
#else
        output[out_idx] = ACTIVATION(val, ACTIVATION_PARAMS);
#endif
    }
}

#undef SUM_MODE
#undef PROD_MODE
#undef MIN_MODE
#undef MAX_MODE
#undef MEAN_MODE
