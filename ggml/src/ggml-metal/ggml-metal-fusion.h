// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a ggml_metal_fusion entry in
// the table in ggml-metal-fusion.cpp. both the graph optimizer (ggml_metal_fusion_max)
// and the op encoders (ggml_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "ggml-impl.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_device_props;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define GGML_METAL_FUSION_MAX 48

typedef enum ggml_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    GGML_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    GGML_METAL_FUSION_FULL,
} ggml_metal_fusion_mode;

// identifier of each fusion pattern so the op encoders know which kernel to use
typedef enum ggml_metal_fusion_id {
    GGML_METAL_FUSION_NONE = 0,
    GGML_METAL_FUSION_NORM_MUL,     // NORM/RMS_NORM + MUL
    GGML_METAL_FUSION_NORM_MUL_ADD, // NORM/RMS_NORM + MUL + ADD
    GGML_METAL_FUSION_NORM_SCALE,   // NORM/RMS_NORM + SCALE
    GGML_METAL_FUSION_ADD_CHAIN,    // ADD x N (N in [2, 7])
    GGML_METAL_FUSION_SNAKE,        // MUL + SIN + SQR + MUL + ADD
    GGML_METAL_FUSION_GDN_CACHE,    // GATED_DELTA_NET + CPY (write snapshots into the recurrent cache)
    GGML_METAL_FUSION_TOPK_MOE,     // SOFT_MAX + ARGSORT + GET_ROWS + norm/scale (MoE routing)
    GGML_METAL_FUSION_MOE_REDUCE,   // MUL + expert VIEWs + ADD chain (MoE output reduction)
    GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, // MOE_REDUCE + CONCAT + CPY + SSM_CONV + ADD (n_tokens=1)
    GGML_METAL_FUSION_SSM_CONV_SILU, // SSM_CONV + UNARY (silu)
    GGML_METAL_FUSION_MUL_MAT_ADD,  // MUL_MAT + ADD (residual added in the few-row MMA store)
    GGML_METAL_FUSION_CONV_STATE,       // CONCAT + CPY + SSM_CONV (short conv over [state, input] and the state store)
    GGML_METAL_FUSION_CONV_STATE_ADD,   // CONCAT + CPY + SSM_CONV + ADD (short conv + state store + residual add)
    GGML_METAL_FUSION_CONV_STATE_DYN,   // CONCAT + CPY + SSM_CONV + CONT + (MUL + ADD) x nc + ADD + SCALE (dynamic taps + residual + scale)
    GGML_METAL_FUSION_CONV_STATE_KV,     // CONV_STATE + (L2_NORM|RMS_NORM) + SET_ROWS (K/V conv + norm + KV cache store)
    GGML_METAL_FUSION_CONV_STATE_DYN_KV, // CONV_STATE_DYN + (L2_NORM|RMS_NORM) + SET_ROWS (dynamic K/V conv + norm + KV cache store)
    GGML_METAL_FUSION_SIGMOID_MUL,      // UNARY(SIGMOID) + MUL (gated attention output)
    GGML_METAL_FUSION_MUL_L2_NORM,      // MUL + L2_NORM (scaled L2 clip)
    GGML_METAL_FUSION_MUL_L2_NORM_MUL,  // MUL + L2_NORM + MUL (scaled L2 clip + post scale, e.g. tau)
    GGML_METAL_FUSION_MUL_MAT_Q8_0_MULTI,       // MUL_MAT(Q8_0, F32) x N (N in [2, 5]) sharing src1
    GGML_METAL_FUSION_MUL_MAT_Q8_0_CONV_STATE,     // MUL_MAT(Q8_0, F32) + CONCAT + CPY + SSM_CONV (n_tokens=1)
    GGML_METAL_FUSION_MUL_MAT_Q8_0_CONV_STATE_ADD, // MUL_MAT(Q8_0, F32) + CONCAT + CPY + SSM_CONV + ADD (n_tokens=1)
    GGML_METAL_FUSION_MUL_MAT_FA_IBIAS,         // MUL_MAT(F32[16, n_bins], F32[16, n_head]) + FLASH_ATTN_EXT (inline ibias)
    GGML_METAL_FUSION_FA_SIGMOID_MUL,           // FLASH_ATTN_EXT(fa_vec) + UNARY(SIGMOID) + MUL (gated attention output)
    GGML_METAL_FUSION_MUL_MAT_FA_IBIAS_SIGMOID_MUL, // MUL_MAT(ibias) + FLASH_ATTN_EXT(fa_vec) + UNARY(SIGMOID) + MUL
    GGML_METAL_FUSION_MUL_MAT_LOOP_GATE,        // MUL_MAT + LOOP_GATE (channel-parallel ctrl_fg + loop_gate)
    GGML_METAL_FUSION_CONCAT_MUL_MAT,           // CONCAT(a, b, dim=0) + MUL_MAT(W, cat) (2-input ctrl_down)
    GGML_METAL_FUSION_REPEAT_CONCAT_MUL_MAT,    // REPEAT(a) + CONCAT(rep, b, dim=0) + MUL_MAT(W, cat) (broadcast 2-input ctrl_down)
    GGML_METAL_FUSION_DEPTH_MIX_RMS_NORM,       // DEPTH_MIX + RMS_NORM (dual-output depth_mix + rms_norm)
    GGML_METAL_FUSION_DEPTH_MIX_RMS_NORM_MUL,   // DEPTH_MIX + RMS_NORM + MUL (dual-output depth_mix + rms_norm * weight)
    GGML_METAL_FUSION_GET_ROWS_SITU,            // GET_ROWS(scale, ids) + GLU(SITU)
    GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE,          // GET_ROWS(scale, ids) + MUL(weights, scale) + MOE_REDUCE
    GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, // GET_ROWS(scale, ids) + MUL(weights, scale) + MOE_REDUCE_CONV_ADD
} ggml_metal_fusion_id;

struct ggml_metal_fusion; // defined in ggml-metal-fusion.cpp

typedef struct ggml_metal_fusion ggml_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
ggml_metal_fusion_id ggml_metal_fusion_get_id(const struct ggml_metal_fusion * fusion);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct ggml_tensor *, struct ggml_tensor *),
        struct ggml_cgraph * gf);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct ggml_metal_fusion_info; // defined in ggml-metal-fusion.cpp

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug);
void ggml_metal_fusion_info_free(struct ggml_metal_fusion_info * finfo);

bool ggml_metal_fusion_info_enabled(const struct ggml_metal_fusion_info * finfo);
bool ggml_metal_fusion_info_stats  (const struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_debug  (const struct ggml_metal_fusion_info * finfo);

int          ggml_metal_fusion_info_n_fusions(const struct ggml_metal_fusion_info * finfo);
const char * ggml_metal_fusion_info_label    (const struct ggml_metal_fusion_info * finfo, int idx);
uint64_t     ggml_metal_fusion_info_count    (const struct ggml_metal_fusion_info * finfo, int idx);

void ggml_metal_fusion_info_count_fusion(struct ggml_metal_fusion_info * finfo, const struct ggml_metal_fusion * fusion);
void ggml_metal_fusion_info_set_enabled (struct ggml_metal_fusion_info * finfo, bool enabled);

void ggml_metal_fusion_info_stats_init (      struct ggml_metal_fusion_info * finfo);
void ggml_metal_fusion_info_stats_reset(      struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_stats_get  (const struct ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_metal_fusion_info_labels_init(      struct ggml_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const ggml_metal_fusion * ggml_metal_fusion_next(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);

#ifdef __cplusplus
}
#endif
