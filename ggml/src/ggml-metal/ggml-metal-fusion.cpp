#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba == nullptr || bb == nullptr) {
        return false;
    }

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    GGML_ASSERT(fusion->ops.size() >= 2);

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

static int32_t ggml_metal_fusion_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    if (!ggml_bitset_get(gf->visited_hash_set.used, pos)) {
        return 0;
    }
    return gf->use_counts[pos];
}

// CONCAT + CPY + SSM_CONV (+ optional ADD, or dynamic per-head taps + residual + scale):
// x = [past, input^T] along the window, the cpy stores the last nc - 1 columns of x into the
// recurrent state, the conv reads x. the fused kernel elides x writes when x has no external users.
static bool ggml_metal_fusion_check_conv_state(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * cat  = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * past = cat->src[0];
    const ggml_tensor * inp  = cat->src[1];
    const ggml_tensor * w    = conv->src[1];
    if (past->type != GGML_TYPE_F32 || inp->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cat->ne[3] != 1) {
        return false;
    }
    const int64_t nc   = w->ne[0];
    const int64_t n_ch = cat->ne[1];
    const int64_t n_s  = cat->ne[2];
    if (conv->src[0] != cat || conv->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            nc < 2 || nc > 8 || past->ne[0] != nc - 1 || w->ne[1] != n_ch) {
        return false;
    }
    const int64_t n_t = inp->ne[0];

    // the cpy stores the last nc - 1 columns of x
    const ggml_tensor * last = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];
    if ((cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || last->view_src != cat || last->view_offs != (size_t) n_t*sizeof(float) ||
            last->ne[0] != nc - 1 || last->ne[1] != n_ch || last->ne[2] != n_s || last->ne[3] != 1 ||
            last->nb[1] != cat->nb[1] || last->nb[2] != cat->nb[2]) {
        return false;
    }
    if (cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != (nc - 1)*n_ch ||
            cell->ne[1] != n_s || cell->ne[2] != 1 || cell->ne[3] != 1) {
        return false;
    }

    auto is_sole_view_of = [&](const ggml_tensor * s, const ggml_tensor * base) -> bool {
        if (s == base) {
            return true;
        }
        return s->view_src == base && s->view_offs == 0 && ggml_is_contiguous(s) &&
            ggml_nelements(s) == ggml_nelements(base) &&
            !(s->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_metal_fusion_use_count(gf, s) == 1;
    };

    auto is_sole_view_chain_of = [&](const ggml_tensor * s, const ggml_tensor * base) -> bool {
        const ggml_tensor * cur = s;
        while (cur && cur != base) {
            if ((cur->op != GGML_OP_VIEW && cur->op != GGML_OP_RESHAPE) ||
                cur->view_offs != 0 || !ggml_is_contiguous(cur) ||
                ggml_nelements(cur) != ggml_nelements(base) ||
                (cur->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_metal_fusion_use_count(gf, cur) != 1) {
                return false;
            }
            cur = cur->view_src;
        }
        return cur == base;
    };

    if (fusion->id == GGML_METAL_FUSION_CONV_STATE_ADD) {
        const ggml_tensor * add = nodes[3];
        if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, conv) != 1) {
            return false;
        }
        if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
                add->ne[0] != n_ch || add->ne[1] != n_t*n_s || add->ne[2] != 1 || add->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * res = nullptr;
        if (is_sole_view_of(add->src[0], conv)) {
            res = add->src[1];
        } else if (is_sole_view_of(add->src[1], conv)) {
            res = add->src[0];
        } else {
            return false;
        }
        if (res->type != GGML_TYPE_F32 || !ggml_are_same_shape(res, add) || res->nb[0] != sizeof(float)) {
            return false;
        }
        return true;
    }

    const bool is_dyn = fusion->id == GGML_METAL_FUSION_CONV_STATE_DYN ||
                        fusion->id == GGML_METAL_FUSION_CONV_STATE_DYN_KV;
    const bool is_kv  = fusion->id == GGML_METAL_FUSION_CONV_STATE_KV ||
                        fusion->id == GGML_METAL_FUSION_CONV_STATE_DYN_KV;

    int64_t dyn_n_heads = 0;
    const ggml_tensor * conv_out = conv;
    int base_ops = 3;

    if (is_dyn) {
        const int n_ops = (int) fusion->ops.size();
        if (n_ops != (is_kv ? 8 : 6) + 2*nc) {
            return false;
        }
        if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, conv) != 1) {
            return false;
        }

        // xt = cont(transpose(x))
        const ggml_tensor * xt = nodes[3];
        if ((xt->flags & GGML_TENSOR_FLAG_OUTPUT) || xt->type != GGML_TYPE_F32 ||
                ggml_metal_fusion_use_count(gf, xt) != nc ||
                xt->ne[0] != n_ch || xt->ne[1] != nc - 1 + n_t || xt->ne[2] != n_s || xt->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * xt_src = xt->src[0];
        if (!xt_src || xt_src->op != GGML_OP_TRANSPOSE || xt_src->view_src != cat || xt_src->view_offs != 0 ||
                ggml_metal_fusion_use_count(gf, xt_src) != 1) {
            return false;
        }

        const ggml_tensor * dyn_src  = nullptr;
        size_t              dyn_offs = 0;
        uint64_t            dyn_nb1  = 0;
        uint64_t            dyn_nb2  = 0;
        int64_t             n_heads  = 0;
        for (int64_t lag = 0; lag < nc; ++lag) {
            const ggml_tensor * mul = nodes[4 + 2*lag];
            const ggml_tensor * add = nodes[5 + 2*lag];
            if ((mul->flags & GGML_TENSOR_FLAG_OUTPUT) || mul->type != GGML_TYPE_F32 ||
                    ggml_metal_fusion_use_count(gf, mul) != 1 ||
                (add->flags & GGML_TENSOR_FLAG_OUTPUT) || add->type != GGML_TYPE_F32 ||
                    ggml_metal_fusion_use_count(gf, add) != 1) {
                return false;
            }

            const ggml_tensor * win = mul->src[0]->view_src == xt ? mul->src[0] : mul->src[1];
            const ggml_tensor * tap = win == mul->src[0] ? mul->src[1] : mul->src[0];
            if (win->view_src != xt || win->ne[2] != n_t || win->ne[3] != n_s ||
                    win->ne[0] <= 0 || win->ne[1] <= 0 || win->ne[0]*win->ne[1] != n_ch ||
                    win->nb[0] != sizeof(float) || win->nb[1] != (size_t) win->ne[0]*xt->nb[0] ||
                    win->nb[2] != xt->nb[1] || win->nb[3] != xt->nb[2] ||
                    win->view_offs != (size_t) (nc - 1 - lag)*xt->nb[1]) {
                return false;
            }
            if (tap->type != GGML_TYPE_F32 || tap->ne[0] != 1 || tap->ne[1] != win->ne[1] ||
                    tap->ne[2] != n_t || tap->ne[3] != n_s || !tap->view_src || tap->nb[0] != sizeof(float)) {
                return false;
            }
            if (lag == 0) {
                dyn_src  = tap->view_src;
                dyn_offs = tap->view_offs;
                dyn_nb1  = tap->nb[1];
                dyn_nb2  = tap->nb[2];
                n_heads  = win->ne[1];
                if (dyn_nb1 < (size_t) nc*sizeof(float) || tap->nb[3] != (size_t) n_t*dyn_nb2) {
                    return false;
                }
            } else if (tap->view_src != dyn_src || win->ne[1] != n_heads ||
                    tap->view_offs != dyn_offs + (size_t) lag*sizeof(float) ||
                    tap->nb[1] != dyn_nb1 || tap->nb[2] != dyn_nb2 || tap->nb[3] != (size_t) n_t*dyn_nb2) {
                return false;
            }

            const ggml_tensor * prev = lag == 0 ? conv : nodes[5 + 2*(lag - 1)];
            const bool match_01 = is_sole_view_of(add->src[0], prev) && is_sole_view_of(add->src[1], mul);
            const bool match_10 = is_sole_view_of(add->src[1], prev) && is_sole_view_of(add->src[0], mul);
            if (!match_01 && !match_10) {
                return false;
            }
        }

        // residual add: add(cur, out) where inp == transpose(reshape_3d(cur))
        const ggml_tensor * add_res  = nodes[4 + 2*nc];
        const ggml_tensor * prev_add = nodes[3 + 2*nc];
        if ((add_res->flags & GGML_TENSOR_FLAG_OUTPUT) || add_res->type != GGML_TYPE_F32 ||
                ggml_metal_fusion_use_count(gf, add_res) != 1 ||
                inp->op != GGML_OP_TRANSPOSE || !inp->view_src) {
            return false;
        }
        const ggml_tensor * cur = nullptr;
        if (add_res->src[0] == prev_add) {
            cur = add_res->src[1];
        } else if (add_res->src[1] == prev_add) {
            cur = add_res->src[0];
        } else {
            return false;
        }
        const bool same_cur =
            (cur == inp->view_src && inp->view_offs == 0) ||
            (cur->view_src && cur->view_src == inp->view_src && cur->view_offs == inp->view_offs);
        if (!same_cur || cur->ne[0] != n_ch || cur->ne[1] != n_t*n_s || cur->ne[2] != 1 || cur->ne[3] != 1 ||
                cur->nb[0] != sizeof(float)) {
            return false;
        }

        // final scale: scale(add_res, s) with bias == 0
        const ggml_tensor * sc = nodes[5 + 2*nc];
        if (sc->src[0] != add_res || sc->src[1] != nullptr || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
                sc->ne[0] != n_ch || sc->ne[1] != n_t*n_s || sc->ne[2] != 1 || sc->ne[3] != 1 ||
                ggml_get_op_params_f32(sc, 1) != 0.0f) {
            return false;
        }

        dyn_n_heads = n_heads;
        conv_out    = sc;
        base_ops    = (int) (6 + 2*nc);
    }

    if (is_kv) {
        if ((conv_out->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, conv_out) != 1) {
            return false;
        }

        const ggml_tensor * norm = nodes[base_ops];
        const ggml_tensor * sr   = nodes[base_ops + 1];

        if ((norm->op != GGML_OP_L2_NORM && norm->op != GGML_OP_RMS_NORM) || sr->op != GGML_OP_SET_ROWS) {
            return false;
        }

        // norm output is elided, so it must have no other consumers and not be a graph output
        if ((norm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, norm) != 1 ||
                norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm)) {
            return false;
        }

        if (!is_sole_view_chain_of(norm->src[0], conv_out)) {
            return false;
        }

        const int64_t hd = norm->ne[0];
        const int64_t nh = norm->ne[1];
        if (hd <= 0 || hd > 1024 || nh <= 0 || hd*nh != n_ch || norm->ne[2] != n_t*n_s || norm->ne[3] != 1) {
            return false;
        }
        if (is_dyn && nh != dyn_n_heads) {
            return false;
        }

        // set_rows reads norm (via a flat 2D view [n_ch, n_t*n_s]) and writes into F16/F32 KV cache
        const ggml_tensor * sr_src  = sr->src[0];
        const ggml_tensor * sr_idxs = sr->src[1];
        if (!sr_src || !sr_idxs || !is_sole_view_chain_of(sr_src, norm)) {
            return false;
        }
        if (sr_src->ne[0] != n_ch || sr_src->ne[1] != n_t*n_s || sr_src->ne[2] != 1 || sr_src->ne[3] != 1) {
            return false;
        }
        if ((sr_idxs->type != GGML_TYPE_I64 && sr_idxs->type != GGML_TYPE_I32) ||
                sr_idxs->ne[0] != n_t*n_s || sr_idxs->ne[1] != 1 || sr_idxs->ne[2] != 1 || sr_idxs->ne[3] != 1) {
            return false;
        }
        if ((sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) ||
                sr->ne[0] != n_ch || sr->ne[2] != 1 || sr->ne[3] != 1 ||
                sr->nb[0] != ggml_type_size(sr->type)) {
            return false;
        }
        if (mode == GGML_METAL_FUSION_FULL && (sr->data == nullptr || sr_idxs->data == nullptr)) {
            return false;
        }

        return true;
    }

    return true;
}

// UNARY(SIGMOID) + MUL: dst = other * sigmoid(gate)
static bool ggml_metal_fusion_check_sigmoid_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * unary = nodes[0];
    const ggml_tensor * mul   = nodes[1];

    if (ggml_get_unary_op(unary) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    if (mul->src[0] == unary && mul->src[1] == unary) {
        return false;
    }

    const ggml_tensor * gate  = unary->src[0];
    const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

    if (gate->type != GGML_TYPE_F32 || unary->type != GGML_TYPE_F32 ||
        other->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(other, unary)) {
        return false;
    }

    return ggml_is_contiguous(gate) && ggml_is_contiguous(other) && ggml_is_contiguous(mul);
}

// MUL + L2_NORM (+ optional MUL): dst = l2_norm(x * w, eps) (* p)
static bool ggml_metal_fusion_check_mul_l2_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * mul0 = nodes[0];
    const ggml_tensor * l2   = nodes[1];

    if (mul0->type != GGML_TYPE_F32 || l2->type != GGML_TYPE_F32 || l2->src[0] != mul0) {
        return false;
    }

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * w = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul0, x)) {
        return false;
    }

    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(w) || !ggml_is_contiguous_rows(l2) || w->ne[0] != x->ne[0]) {
        return false;
    }

    if (fusion->id == GGML_METAL_FUSION_MUL_L2_NORM_MUL) {
        const ggml_tensor * mul1 = nodes[2];
        if (mul1->src[0] == l2 && mul1->src[1] == l2) {
            return false;
        }
        const ggml_tensor * p = (mul1->src[0] == l2) ? mul1->src[1] : mul1->src[0];
        if (mul1->type != GGML_TYPE_F32 || p->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(mul1)) {
            return false;
        }
        if (p->ne[0] != 1 && (p->ne[0] != x->ne[0] || !ggml_is_contiguous_rows(p))) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_scale_prefix(
        const ggml_cgraph         * gf,
        const ggml_tensor * const * nodes,
        const ggml_tensor         * expected_mul_w,
        int64_t                     n_expert_used,
        int64_t                     n_tokens,
        const ggml_tensor        ** out_scale_table,
        const ggml_tensor        ** out_ids,
        const ggml_tensor        ** out_weights) {
    const ggml_tensor * gr    = nodes[0];
    const ggml_tensor * mul_w = nodes[1];

    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, gr) != 1) {
        return false;
    }

    if (mul_w != expected_mul_w || mul_w->op != GGML_OP_MUL || mul_w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mul_w) || (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_metal_fusion_use_count(gf, mul_w) != 1) {
        return false;
    }

    const ggml_tensor * scale_table = gr->src[0];
    const ggml_tensor * ids         = gr->src[1];
    if (!scale_table || !ids ||
        scale_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale_table) ||
        scale_table->ne[0] != 1 || scale_table->ne[2] != n_tokens || scale_table->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[0] != n_expert_used || ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * weights = nullptr;
    if (mul_w->src[0] == gr) {
        weights = mul_w->src[1];
    } else if (mul_w->src[1] == gr) {
        weights = mul_w->src[0];
    } else {
        return false;
    }

    if (!weights || weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) ||
        !ggml_are_same_shape(weights, mul_w) || !ggml_are_same_shape(gr, mul_w)) {
        return false;
    }

    *out_scale_table = scale_table;
    *out_ids         = ids;
    *out_weights     = weights;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const bool has_scale = fusion->id == GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE;
    const int  prefix    = has_scale ? 2 : 0;

    std::vector<ggml_op> base_ops_all(fusion->ops_all.begin() + prefix, fusion->ops_all.end());
    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx + prefix], base_ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() - prefix != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx + prefix] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    const ggml_tensor * scale_table = nullptr;
    const ggml_tensor * ids         = nullptr;
    const ggml_tensor * weights     = match.weights;
    if (has_scale) {
        if (!ggml_metal_fusion_check_moe_scale_prefix(
                gf, nodes, match.weights, match.experts->ne[1], match.experts->ne[2],
                &scale_table, &ids, &weights)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, weights)) {
            return false;
        }

        if (has_scale) {
            if (!scale_table->data || !ids->data ||
                ggml_metal_fusion_overlap(match.dst, scale_table) ||
                ggml_metal_fusion_overlap(match.dst, ids)) {
                return false;
            }
        }
    }

    return true;
}

static std::vector<ggml_op> ggml_metal_make_ops_moe_reduce_conv_add(int k) {
    std::vector<ggml_op> ops;
    ops.push_back(GGML_OP_MUL);
    for (int i = 0; i < k; ++i) {
        ops.push_back(GGML_OP_VIEW);
    }
    for (int i = 1; i < k; ++i) {
        ops.push_back(GGML_OP_ADD);
    }
    ops.push_back(GGML_OP_CONCAT);
    ops.push_back(GGML_OP_CPY);
    ops.push_back(GGML_OP_SSM_CONV);
    ops.push_back(GGML_OP_ADD);
    return ops;
}

static std::vector<ggml_op> ggml_metal_make_ops_get_rows_mul_moe_reduce(int k, bool conv_add) {
    std::vector<ggml_op> ops;
    ops.push_back(GGML_OP_GET_ROWS);
    ops.push_back(GGML_OP_MUL);
    ops.push_back(GGML_OP_MUL);
    for (int i = 0; i < k; ++i) {
        ops.push_back(GGML_OP_VIEW);
    }
    for (int i = 1; i < k; ++i) {
        ops.push_back(GGML_OP_ADD);
    }
    if (conv_add) {
        ops.push_back(GGML_OP_CONCAT);
        ops.push_back(GGML_OP_CPY);
        ops.push_back(GGML_OP_SSM_CONV);
        ops.push_back(GGML_OP_ADD);
    }
    return ops;
}

static bool ggml_metal_fusion_check_moe_reduce_conv_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const bool has_scale     = fusion->id == GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD;
    const int  prefix        = has_scale ? 2 : 0;
    const int base_raw_count = (int) fusion->ops_all.size() - prefix - 4;
    const int base_ops_count = (int) fusion->ops.size() - prefix - 4;
    if (base_raw_count < 4 || base_ops_count < 2) {
        return false;
    }

    std::vector<ggml_op> base_ops_all(fusion->ops_all.begin() + prefix, fusion->ops_all.begin() + prefix + base_raw_count);
    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx + prefix], base_ops_all, &match)) {
        return false;
    }

    if (base_ops_count != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx + prefix] + match.node_count - 1;
    if (node_idxs[idx + prefix + base_ops_count - 1] != raw_end) {
        return false;
    }

    // decode-only (n_tokens == 1)
    if (match.experts->ne[2] != 1) {
        return false;
    }

    const ggml_tensor * scale_table = nullptr;
    const ggml_tensor * ids         = nullptr;
    const ggml_tensor * weights     = match.weights;
    if (has_scale) {
        if (!ggml_metal_fusion_check_moe_scale_prefix(
                gf, nodes, match.weights, match.experts->ne[1], match.experts->ne[2],
                &scale_table, &ids, &weights)) {
            return false;
        }
    }

    const int64_t n_embd = match.experts->ne[0];
    const ggml_tensor * moe_out = match.dst;

    if ((moe_out->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, moe_out) != 1) {
        return false;
    }

    const ggml_tensor * cat  = nodes[prefix + base_ops_count + 0];
    const ggml_tensor * cpy  = nodes[prefix + base_ops_count + 1];
    const ggml_tensor * conv = nodes[prefix + base_ops_count + 2];
    const ggml_tensor * add  = nodes[prefix + base_ops_count + 3];

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const ggml_tensor * conv_past = cat->src[0];
    const ggml_tensor * inp       = cat->src[1];
    const ggml_tensor * conv_w    = conv->src[1];

    if (!conv_past || !inp || !conv_w ||
        conv_past->type != GGML_TYPE_F32 || inp->type != GGML_TYPE_F32 ||
        conv_past->nb[0] != sizeof(float) || cat->ne[3] != 1) {
        return false;
    }

    // inp must be a sole view chain (reshape/transpose) of moe_out with shape [1, n_embd, 1, 1]
    if (inp->ne[0] != 1 || inp->ne[1] != n_embd || inp->ne[2] != 1 || inp->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * v = inp;
    while (v && v != moe_out) {
        if (v->view_offs != 0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, v) != 1) {
            return false;
        }
        v = v->view_src;
    }
    if (v != moe_out) {
        return false;
    }

    const int64_t nc = conv_w->ne[0];
    if (conv->src[0] != cat || conv->type != GGML_TYPE_F32 || conv_w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_w) || nc < 2 || nc > 8 ||
        conv_past->ne[0] != nc - 1 || conv_past->ne[1] != n_embd || conv_past->ne[2] != 1 ||
        conv_w->ne[1] != n_embd || cat->ne[1] != n_embd || cat->ne[2] != 1) {
        return false;
    }

    if (ggml_metal_fusion_use_count(gf, cat) != 2) {
        return false;
    }

    const ggml_tensor * last      = cpy->src[0];
    const ggml_tensor * conv_cell = cpy->src[1];
    if (!last || !conv_cell || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        last->view_src != cat || last->view_offs != sizeof(float) ||
        last->ne[0] != nc - 1 || last->ne[1] != n_embd || last->ne[2] != 1 || last->ne[3] != 1 ||
        last->nb[1] != cat->nb[1] || last->nb[2] != cat->nb[2] ||
        ggml_metal_fusion_use_count(gf, last) != 1) {
        return false;
    }

    if (conv_cell->type != GGML_TYPE_F32 || conv_cell->nb[0] != sizeof(float) ||
        conv_cell->ne[0] != (nc - 1) * n_embd || conv_cell->ne[1] != 1 ||
        conv_cell->ne[2] != 1 || conv_cell->ne[3] != 1) {
        return false;
    }

    if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, conv) != 1) {
        return false;
    }

    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        add->ne[0] != n_embd || add->ne[1] != 1 || add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }

    auto is_sole_view_of = [&](const ggml_tensor * s, const ggml_tensor * base) -> bool {
        if (s == base) {
            return true;
        }
        return s->view_src == base && s->view_offs == 0 && ggml_is_contiguous(s) &&
            ggml_nelements(s) == ggml_nelements(base) &&
            !(s->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_metal_fusion_use_count(gf, s) == 1;
    };

    const ggml_tensor * conv_res = nullptr;
    if (is_sole_view_of(add->src[0], conv)) {
        conv_res = add->src[1];
    } else if (is_sole_view_of(add->src[1], conv)) {
        conv_res = add->src[0];
    } else {
        return false;
    }

    if (!conv_res || conv_res->type != GGML_TYPE_F32 || !ggml_are_same_shape(conv_res, add) || conv_res->nb[0] != sizeof(float)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !weights->data || !conv_past->data || !conv_w->data || !conv_cell->data || !conv_res->data || !add->data) {
            return false;
        }

        if (ggml_metal_fusion_overlap(add, match.experts) ||
            ggml_metal_fusion_overlap(add, weights)       ||
            ggml_metal_fusion_overlap(add, conv_past)     ||
            ggml_metal_fusion_overlap(add, conv_w)        ||
            ggml_metal_fusion_overlap(add, conv_cell)) {
            return false;
        }

        if (has_scale) {
            if (!scale_table->data || !ids->data ||
                ggml_metal_fusion_overlap(add, scale_table) ||
                ggml_metal_fusion_overlap(add, ids)) {
                return false;
            }
        }
    }

    return true;
}

// GET_ROWS(scale_table, topk_ids) + GLU(SITU): inline per-expert scale lookup into kernel_situ_f32
static bool ggml_metal_fusion_check_get_rows_situ(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gr  = nodes[0];
    const ggml_tensor * glu = nodes[1];

    if (gr->op != GGML_OP_GET_ROWS || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SITU) {
        return false;
    }

    if (gr->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        glu->src[0]->type != GGML_TYPE_F32 || (glu->src[1] && glu->src[1]->type != GGML_TYPE_F32)) {
        return false;
    }

    if (glu->src[2] != gr) {
        return false;
    }

    if ((gr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, gr) != 1) {
        return false;
    }

    const ggml_tensor * scale_table = gr->src[0];
    const ggml_tensor * ids         = gr->src[1];
    if (!scale_table || !ids ||
        scale_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale_table) ||
        scale_table->ne[0] != 1 || scale_table->ne[2] != ids->ne[1] || scale_table->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }

    const int64_t nrows = ggml_nrows(glu->src[0]);
    if (ids->ne[0] <= 0 || ids->ne[0] * ids->ne[1] != nrows || ggml_nelements(gr) != nrows) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!scale_table->data || !ids->data || !glu->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(glu, scale_table) || ggml_metal_fusion_overlap(glu, ids)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// MUL_MAT(Q8_0, F32) x N (N in [2, 5]) sharing the same contiguous 1-column F32 src1:
// dispatches a single multi-pointer Q8_0 mat-vec grid across all N matrices with zero extra RAM.
static bool ggml_metal_fusion_check_mul_mat_q8_0_multi(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops >= 2 && n_ops <= GGML_METAL_MUL_MV_MULTI_MAX);

    const ggml_tensor * src1 = nodes[0]->src[1];
    if (src1 == nullptr || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }

    if (src1->ne[0] <= 0 || src1->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
        return false;
    }

    for (int j = 0; j < n_ops; ++j) {
        const ggml_tensor * node = nodes[j];
        if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
            return false;
        }

        if (node->src[1] != src1) {
            return false;
        }

        const ggml_tensor * src0 = node->src[0];
        if (src0 == nullptr || src0->type != GGML_TYPE_Q8_0) {
            return false;
        }

        if (src0->ne[0] != src1->ne[0] || src0->ne[1] <= 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
            return false;
        }

        if (ggml_is_transposed(src0) || src0->nb[0] != ggml_type_size(GGML_TYPE_Q8_0)) {
            return false;
        }

        if (ggml_get_src_scale(node, 0) != nullptr) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (src1->data == nullptr) {
        return false;
    }

    for (int j = 0; j < n_ops; ++j) {
        if (nodes[j]->data == nullptr || nodes[j]->src[0]->data == nullptr) {
            return false;
        }

        if (ggml_metal_fusion_overlap(nodes[j], src1)) {
            return false;
        }

        for (int k = 0; k < n_ops; ++k) {
            if (ggml_metal_fusion_overlap(nodes[j], nodes[k]->src[0])) {
                return false;
            }
        }

        for (int k = j + 1; k < n_ops; ++k) {
            if (ggml_metal_fusion_overlap(nodes[j], nodes[k])) {
                return false;
            }
        }
    }

    return true;
}

// MUL_MAT(Q8_0, F32) + CONCAT + CPY + SSM_CONV (+ optional ADD) for n_tokens == 1:
// folds the short-conv state update and optional residual add into the Q8_0 mat-vec epilogue.
static bool ggml_metal_fusion_check_mul_mat_q8_0_conv_state(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const bool has_add = fusion->id == GGML_METAL_FUSION_MUL_MAT_Q8_0_CONV_STATE_ADD;

    const ggml_tensor * mm   = nodes[0];
    const ggml_tensor * cat  = nodes[1];
    const ggml_tensor * cpy  = nodes[2];
    const ggml_tensor * conv = nodes[3];
    const ggml_tensor * add  = has_add ? nodes[4] : nullptr;

    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
        (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_metal_fusion_use_count(gf, mm) != 1 ||
        ggml_get_src_scale(mm, 0) != nullptr ||
        ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1 ||
        src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 ||
        src0->ne[0] <= 0 || (src0->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0)) != 0 || src0->ne[1] <= 0 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[0] != src0->ne[0] || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(mm)) {
        return false;
    }

    const int64_t n_ch = src0->ne[1];

    if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 ||
        ggml_get_op_params_i32(cat, 0) != 0 ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_metal_fusion_use_count(gf, cat) != 2) {
        return false;
    }

    const ggml_tensor * past = cat->src[0];
    const ggml_tensor * inp  = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (!past || !inp || !w ||
        past->type != GGML_TYPE_F32 || inp->type != GGML_TYPE_F32 ||
        past->nb[0] != sizeof(float) || cat->ne[3] != 1) {
        return false;
    }

    // inp must be a sole view chain (reshape/transpose) of mm with shape [1, n_ch, 1, 1]
    if (inp->ne[0] != 1 || inp->ne[1] != n_ch || inp->ne[2] != 1 || inp->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * v = inp;
    while (v && v != mm) {
        if (v->view_offs != 0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, v) != 1) {
            return false;
        }
        v = v->view_src;
    }
    if (v != mm) {
        return false;
    }

    const int64_t nc = w->ne[0];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cat || conv->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        nc < 2 || nc > 8 ||
        past->ne[0] != nc - 1 || past->ne[1] != n_ch || past->ne[2] != 1 || past->ne[3] != 1 ||
        w->ne[1] != n_ch || w->ne[2] != 1 || w->ne[3] != 1 ||
        cat->ne[1] != n_ch || cat->ne[2] != 1) {
        return false;
    }

    const ggml_tensor * last = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];
    if (cpy->op != GGML_OP_CPY || !last || !cell || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        last->view_src != cat || last->view_offs != sizeof(float) ||
        last->ne[0] != nc - 1 || last->ne[1] != n_ch || last->ne[2] != 1 || last->ne[3] != 1 ||
        last->nb[1] != cat->nb[1] || last->nb[2] != cat->nb[2] ||
        ggml_metal_fusion_use_count(gf, last) != 1) {
        return false;
    }

    if (cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        cell->ne[0] != (nc - 1) * n_ch || cell->ne[1] != 1 ||
        cell->ne[2] != 1 || cell->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * res = nullptr;
    const ggml_tensor * dst = conv;

    if (has_add) {
        if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, conv) != 1) {
            return false;
        }
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            add->ne[0] != n_ch || add->ne[1] != 1 || add->ne[2] != 1 || add->ne[3] != 1) {
            return false;
        }

        auto is_sole_view_of = [&](const ggml_tensor * s, const ggml_tensor * base) -> bool {
            if (s == base) {
                return true;
            }
            return s->view_src == base && s->view_offs == 0 && ggml_is_contiguous(s) &&
                ggml_nelements(s) == ggml_nelements(base) &&
                !(s->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_metal_fusion_use_count(gf, s) == 1;
        };

        if (is_sole_view_of(add->src[0], conv)) {
            res = add->src[1];
        } else if (is_sole_view_of(add->src[1], conv)) {
            res = add->src[0];
        } else {
            return false;
        }

        if (!res || res->type != GGML_TYPE_F32 || !ggml_are_same_shape(res, add) || res->nb[0] != sizeof(float)) {
            return false;
        }
        dst = add;
    } else {
        if (!ggml_is_contiguous(conv)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!src0->data || !src1->data || !past->data || !w->data || !cell->data || !dst->data || (has_add && !res->data)) {
            return false;
        }

        if (ggml_metal_fusion_overlap(dst, src0) ||
            ggml_metal_fusion_overlap(dst, src1) ||
            ggml_metal_fusion_overlap(dst, past) ||
            ggml_metal_fusion_overlap(dst, w)    ||
            ggml_metal_fusion_overlap(dst, cell)) {
            return false;
        }

        if (has_add && dst->data != res->data && ggml_metal_fusion_overlap(dst, res)) {
            return false;
        }

        if (ggml_metal_fusion_overlap(cell, src0) ||
            ggml_metal_fusion_overlap(cell, src1) ||
            ggml_metal_fusion_overlap(cell, w)    ||
            (has_add && ggml_metal_fusion_overlap(cell, res))) {
            return false;
        }

        const bool state_inplace = cell->data == past->data && past->nb[1] == (size_t) (nc - 1) * sizeof(float);
        if (!state_inplace && ggml_metal_fusion_overlap(cell, past)) {
            return false;
        }
    }

    return true;
}

// MUL_MAT(F32[16, n_bins], F32[16, n_head, 1]) + FLASH_ATTN_EXT(fa_vec, n_q == 1),
// optionally followed by UNARY(SIGMOID) + MUL (or FLASH_ATTN_EXT(fa_vec) + UNARY(SIGMOID) + MUL):
// computes inline 16-dim indexed-bias projection and/or gated attention output epilogue in fa_vec.
static bool ggml_metal_fusion_check_mul_mat_fa_ibias(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const bool has_ibias_mm = fusion->id == GGML_METAL_FUSION_MUL_MAT_FA_IBIAS ||
                              fusion->id == GGML_METAL_FUSION_MUL_MAT_FA_IBIAS_SIGMOID_MUL;
    const bool has_gate     = fusion->id == GGML_METAL_FUSION_FA_SIGMOID_MUL ||
                              fusion->id == GGML_METAL_FUSION_MUL_MAT_FA_IBIAS_SIGMOID_MUL;

    const ggml_tensor * mm = has_ibias_mm ? nodes[0] : nullptr;
    const ggml_tensor * fa = nodes[has_ibias_mm ? 1 : 0];

    if (fa->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }

    const ggml_tensor * q = fa->src[0];
    const ggml_tensor * v = fa->src[2];
    if (q == nullptr || v == nullptr || q->ne[0] % 32 != 0 || v->ne[0] % 32 != 0) {
        return false;
    }

    const ggml_tensor * rel_table = nullptr;
    const ggml_tensor * r_cur     = nullptr;

    if (has_ibias_mm) {
        if (mm->op != GGML_OP_MUL_MAT) {
            return false;
        }

        if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, mm) != 1) {
            return false;
        }

        if (!ggml_flash_attn_ext_has_indexed_bias(fa) || fa->src[6] != mm) {
            return false;
        }

        if (ggml_get_src_scale(mm, 0) != nullptr) {
            return false;
        }

        if (q->ne[1] != 1 || q->ne[3] != 1) {
            return false;
        }

        rel_table = mm->src[0];
        r_cur     = mm->src[1];
        if (rel_table == nullptr || r_cur == nullptr) {
            return false;
        }

        if (rel_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(rel_table) ||
            rel_table->ne[0] != 16 || rel_table->ne[2] != 1 || rel_table->ne[3] != 1) {
            return false;
        }

        if (r_cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(r_cur) ||
            r_cur->ne[0] != 16 || r_cur->ne[1] != q->ne[2] || r_cur->ne[2] != 1 || r_cur->ne[3] != 1) {
            return false;
        }
    }

    const ggml_tensor * gate = nullptr;
    const ggml_tensor * dst  = fa;

    if (has_gate) {
        // must take the fa_vec path (matches ggml_metal_op_flash_attn_ext_use_vec)
        if (q->ne[1] >= 20 || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa)) {
            return false;
        }

        const ggml_tensor * un  = nodes[has_ibias_mm ? 2 : 1];
        const ggml_tensor * mul = nodes[has_ibias_mm ? 3 : 2];

        if (un->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL || ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }

        if ((fa->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, fa) != 1 ||
            (un->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_metal_fusion_use_count(gf, un) != 1) {
            return false;
        }

        if (mul->src[0] == un && mul->src[1] == un) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == un) ? mul->src[1] : mul->src[0];
        gate = un->src[0];
        if (other == nullptr || gate == nullptr) {
            return false;
        }

        // verify other is fa or a zero-offset contiguous sole-use view/reshape chain of fa
        const ggml_tensor * cur = other;
        while (cur && cur != fa) {
            if ((cur->op != GGML_OP_VIEW && cur->op != GGML_OP_RESHAPE) ||
                cur->view_offs != 0 || !ggml_is_contiguous(cur) ||
                ggml_nelements(cur) != ggml_nelements(fa) ||
                (cur->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_metal_fusion_use_count(gf, cur) != 1) {
                return false;
            }
            cur = cur->view_src;
        }
        if (cur != fa) {
            return false;
        }

        if (gate->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(mul)) {
            return false;
        }

        if (!ggml_are_same_shape(other, un) || !ggml_are_same_shape(gate, un) || !ggml_are_same_shape(mul, un) ||
            ggml_nelements(gate) != ggml_nelements(fa)) {
            return false;
        }

        dst = mul;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (dst->data == nullptr || fa->data == nullptr) {
        return false;
    }

    if (has_ibias_mm) {
        if (rel_table->data == nullptr || r_cur->data == nullptr) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst, rel_table) || ggml_metal_fusion_overlap(dst, r_cur)) {
            return false;
        }
    }

    if (has_gate) {
        if (gate->data == nullptr || ggml_metal_fusion_overlap(dst, gate)) {
            return false;
        }
    }

    return true;
}

// MUL_MAT(ctrl_fg, gate) + LOOP_GATE (nonorm): channel-parallel fused matvec + tanh-gated update
static bool ggml_metal_fusion_check_mul_mat_loop_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * mm = nodes[0];
    const ggml_tensor * lg = nodes[1];

    if (mm->op != GGML_OP_MUL_MAT || lg->op != GGML_OP_LOOP_GATE) {
        return false;
    }

    if (lg->src[0] != mm || lg->src[3] != nullptr) {
        return false;
    }

    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_get_src_scale(mm, 0) != nullptr ||
        ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    int out_idx = node_idxs[idx + 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    const ggml_tensor * W = mm->src[0];
    const ggml_tensor * G = mm->src[1];
    const ggml_tensor * x = lg->src[1];
    const ggml_tensor * m = lg->src[2];

    if (W->type != GGML_TYPE_F32 || G->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 || lg->type != GGML_TYPE_F32) {
        return false;
    }

    if (W->ne[3] != 1 || G->ne[3] != 1 || lg->ne[3] != 1) {
        return false;
    }

    const int64_t R = W->ne[0];
    const int64_t E = lg->ne[0];
    if (R <= 0 || R > 256 || (R % 4) != 0 || G->ne[0] != R || W->ne[1] != 2*E) {
        return false;
    }

    if (G->ne[1] != lg->ne[1] || G->ne[2] != lg->ne[2] || W->ne[2] <= 0 || (lg->ne[2] % W->ne[2]) != 0) {
        return false;
    }

    if (W->nb[0] != sizeof(float) || G->nb[0] != sizeof(float) ||
        x->nb[0] != sizeof(float) || m->nb[0] != sizeof(float) || lg->nb[0] != sizeof(float)) {
        return false;
    }

    if ((W->nb[1] % 16) != 0 || (W->nb[2] % 16) != 0 ||
        (G->nb[1] % 16) != 0 || (G->nb[2] % 16) != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL && lg->ne[1] > 4) {
        return false;
    }

    return true;
}

// (optional REPEAT) + CONCAT(a, b, dim=0) + MUL_MAT(W, cat): 2-input matvec (ctrl_down)
static bool ggml_metal_fusion_check_concat_mul_mat(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const bool has_rep = fusion->id == GGML_METAL_FUSION_REPEAT_CONCAT_MUL_MAT;
    const int  n_ops   = has_rep ? 3 : 2;

    const ggml_tensor * rep = has_rep ? nodes[0] : nullptr;
    const ggml_tensor * cat = nodes[has_rep ? 1 : 0];
    const ggml_tensor * mm  = nodes[has_rep ? 2 : 1];

    if (cat->op != GGML_OP_CONCAT || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (has_rep && rep->op != GGML_OP_REPEAT) {
        return false;
    }

    if (ggml_get_op_params_i32(cat, 0) != 0 || mm->src[1] != cat) {
        return false;
    }
    if (has_rep && cat->src[0] != rep) {
        return false;
    }

    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    const ggml_tensor * W = mm->src[0];
    const ggml_tensor * a = has_rep ? rep->src[0] : cat->src[0];
    const ggml_tensor * b = cat->src[1];

    if (W->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        cat->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }

    if (W->ne[3] != 1 || a->ne[3] != 1 || b->ne[3] != 1 || mm->ne[3] != 1) {
        return false;
    }

    if (has_rep) {
        if (a->ne[0] != rep->ne[0] || a->ne[1] != rep->ne[1] || a->ne[2] != 1 || rep->ne[3] != 1) {
            return false;
        }
    }

    const int64_t Ea = a->ne[0];
    const int64_t Eb = b->ne[0];
    if (Ea <= 0 || Eb <= 0 || (Ea % 4) != 0 || (Eb % 4) != 0 || Ea + Eb != W->ne[0]) {
        return false;
    }

    if (W->ne[1] <= 0 || W->ne[1] > 512 || W->ne[2] <= 0 || (mm->ne[2] % W->ne[2]) != 0) {
        return false;
    }

    if (W->nb[0] != sizeof(float) || a->nb[0] != sizeof(float) ||
        b->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) {
        return false;
    }

    if ((W->nb[1] % 16) != 0 || (W->nb[2] % 16) != 0 ||
        (a->nb[1] % 16) != 0 || (a->nb[2] % 16) != 0 ||
        (b->nb[1] % 16) != 0 || (b->nb[2] % 16) != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL && mm->ne[1] > 4) {
        return false;
    }

    return true;
}

// DEPTH_MIX + RMS_NORM (+ optional MUL): dual-output depth_mix writing dst and rms_norm(dst) (* mul_w)
static bool ggml_metal_fusion_check_depth_mix_rms_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const bool has_mul = fusion->id == GGML_METAL_FUSION_DEPTH_MIX_RMS_NORM_MUL;

    const ggml_tensor * dm  = nodes[0];
    const ggml_tensor * rn  = nodes[1];
    const ggml_tensor * mul = has_mul ? nodes[2] : nullptr;

    if (dm->op != GGML_OP_DEPTH_MIX || rn->op != GGML_OP_RMS_NORM) {
        return false;
    }

    if (dm->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || !ggml_is_contiguous(rn)) {
        return false;
    }

    if (dm->ne[3] != 1 || rn->ne[3] != 1 || dm->ne[0] != rn->ne[0]) {
        return false;
    }

    // verify rn->src[0] is dm or a zero-offset view/reshape/permute chain of dm
    const ggml_tensor * src = rn->src[0];
    const ggml_tensor * cur = src;
    while (cur && cur != dm) {
        if ((cur->op != GGML_OP_VIEW && cur->op != GGML_OP_RESHAPE && cur->op != GGML_OP_PERMUTE) ||
            cur->view_offs != 0) {
            return false;
        }
        cur = cur->view_src;
    }
    if (cur != dm) {
        return false;
    }

    const int64_t E   = dm->ne[0];
    const int64_t n_q = dm->ne[1];
    const int64_t T   = dm->ne[2];

    const bool match_direct  = ggml_is_contiguous(src) && src->ne[0] == E && src->ne[1] == n_q && src->ne[2] == T;
    const bool match_flat    = n_q == 1 && ggml_is_contiguous(src) && src->ne[0] == E && src->ne[1] == T && src->ne[2] == 1;
    const bool match_permute = T == 1 && src->ne[0] == E && src->ne[1] == 1 && src->ne[2] == n_q &&
                               src->nb[0] == sizeof(float) && src->nb[2] == dm->nb[1];
    const bool match_q0      = has_mul && n_q > 1 && src->ne[0] == E && src->ne[1] == T && src->ne[2] == 1 &&
                               src->nb[0] == sizeof(float) && (T == 1 || src->nb[1] == dm->nb[2]);
    if (!match_direct && !match_flat && !match_permute && !match_q0) {
        return false;
    }

    const ggml_tensor * mul_w = nullptr;
    if (has_mul) {
        if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
            return false;
        }
        if (mul->src[0] != rn && mul->src[1] != rn) {
            return false;
        }
        mul_w = mul->src[0] == rn ? mul->src[1] : mul->src[0];
        if (!mul_w || mul_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_w) ||
            mul_w->ne[0] != E || mul_w->ne[1] != 1 || mul_w->ne[2] != 1 || mul_w->ne[3] != 1 ||
            !ggml_are_same_shape(rn, mul)) {
            return false;
        }
    } else {
        // do not steal RMS_NORM from a trailing RMS_NORM+MUL (build_norm on non-looped layers)
        for (int j = node_idxs[idx + 1] + 1; j < gf->n_nodes; ++j) {
            const ggml_tensor * next = gf->nodes[j];
            if (ggml_op_is_empty(next->op)) {
                continue;
            }
            if (next->op == GGML_OP_MUL && (next->src[0] == rn || next->src[1] == rn)) {
                return false;
            }
            break;
        }
    }

    const ggml_tensor * out_norm = has_mul ? mul : rn;
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(dm, out_norm)) {
            return false;
        }
        if (has_mul && ggml_metal_fusion_overlap(out_norm, mul_w)) {
            return false;
        }
    }

    return true;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_conv_state       = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV };
static const std::vector<ggml_op> ops_conv_state_add   = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD };
static const std::vector<ggml_op> ops_conv_state_kv_l2  = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_L2_NORM,  GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_conv_state_kv_rms = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RMS_NORM, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_conv_state_dyn_2 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE,
};
static const std::vector<ggml_op> ops_conv_state_dyn_3 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE,
};
static const std::vector<ggml_op> ops_conv_state_dyn_4 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_l2_2 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_L2_NORM, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_l2_3 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_L2_NORM, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_l2_4 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_L2_NORM, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_rms_2 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_rms_3 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_conv_state_dyn_kv_rms_4 = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SET_ROWS,
};

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add           = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_2             = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_3             = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_4             = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_5             = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_conv_state     = { GGML_OP_MUL_MAT, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV };
static const std::vector<ggml_op> ops_mul_mat_conv_state_add = { GGML_OP_MUL_MAT, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_fa            = { GGML_OP_MUL_MAT, GGML_OP_FLASH_ATTN_EXT };
static const std::vector<ggml_op> ops_fa_sigmoid_mul        = { GGML_OP_FLASH_ATTN_EXT, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_mat_fa_sigmoid_mul = { GGML_OP_MUL_MAT, GGML_OP_FLASH_ATTN_EXT, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_mat_loop_gate     = { GGML_OP_MUL_MAT, GGML_OP_LOOP_GATE };
static const std::vector<ggml_op> ops_concat_mul_mat        = { GGML_OP_CONCAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_repeat_concat_mul_mat = { GGML_OP_REPEAT, GGML_OP_CONCAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_depth_mix_rms_norm     = { GGML_OP_DEPTH_MIX, GGML_OP_RMS_NORM };
static const std::vector<ggml_op> ops_depth_mix_rms_norm_mul = { GGML_OP_DEPTH_MIX, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_get_rows_situ          = { GGML_OP_GET_ROWS, GGML_OP_GLU };
static const std::vector<ggml_op> ops_sigmoid_mul           = { GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_l2_norm     = { GGML_OP_MUL, GGML_OP_L2_NORM };
static const std::vector<ggml_op> ops_mul_l2_norm_mul = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_MUL };

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(2), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(3), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(4), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(5), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(6), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(7), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_moe_reduce_conv_add(8), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },

    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(2, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(3, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(4, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(5, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(6, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(7, false), {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE, ggml_metal_make_ops_get_rows_mul_moe_reduce(8, false), {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(2, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(3, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(4, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(5, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(6, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(7, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },
    { GGML_METAL_FUSION_GET_ROWS_MUL_MOE_REDUCE_CONV_ADD, ggml_metal_make_ops_get_rows_mul_moe_reduce(8, true), {}, true, ggml_metal_fusion_check_moe_reduce_conv_add },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_CONV_STATE,        ops_conv_state,               {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_ADD,    ops_conv_state_add,           {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_KV,     ops_conv_state_kv_l2,         {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_KV,     ops_conv_state_kv_rms,        {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN,    ops_conv_state_dyn_2,         {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN,    ops_conv_state_dyn_3,         {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN,    ops_conv_state_dyn_4,         {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_l2_2,   {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_l2_3,   {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_l2_4,   {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_rms_2,  {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_rms_3,  {}, true,  ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE_DYN_KV, ops_conv_state_dyn_kv_rms_4,  {}, true,  ggml_metal_fusion_check_conv_state },

    { GGML_METAL_FUSION_SIGMOID_MUL,      ops_sigmoid_mul,      {}, false, ggml_metal_fusion_check_sigmoid_mul },
    { GGML_METAL_FUSION_MUL_L2_NORM,           ops_mul_l2_norm,           {},           false, ggml_metal_fusion_check_mul_l2_norm },
    { GGML_METAL_FUSION_MUL_L2_NORM_MUL,       ops_mul_l2_norm_mul,       {},           false, ggml_metal_fusion_check_mul_l2_norm },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_MULTI,    ops_mul_mat_2,             {0},          true,  ggml_metal_fusion_check_mul_mat_q8_0_multi },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_MULTI,    ops_mul_mat_3,             {0, 1},       true,  ggml_metal_fusion_check_mul_mat_q8_0_multi },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_MULTI,    ops_mul_mat_4,             {0, 1, 2},    true,  ggml_metal_fusion_check_mul_mat_q8_0_multi },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_MULTI,    ops_mul_mat_5,             {0, 1, 2, 3}, true,  ggml_metal_fusion_check_mul_mat_q8_0_multi },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_CONV_STATE,      ops_mul_mat_conv_state,     {},           true,  ggml_metal_fusion_check_mul_mat_q8_0_conv_state },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_CONV_STATE_ADD,  ops_mul_mat_conv_state_add, {},           true,  ggml_metal_fusion_check_mul_mat_q8_0_conv_state },
    { GGML_METAL_FUSION_MUL_MAT_FA_IBIAS,             ops_mul_mat_fa,             {},           true,  ggml_metal_fusion_check_mul_mat_fa_ibias },
    { GGML_METAL_FUSION_FA_SIGMOID_MUL,               ops_fa_sigmoid_mul,         {},           true,  ggml_metal_fusion_check_mul_mat_fa_ibias },
    { GGML_METAL_FUSION_MUL_MAT_FA_IBIAS_SIGMOID_MUL, ops_mul_mat_fa_sigmoid_mul, {},           true,  ggml_metal_fusion_check_mul_mat_fa_ibias },
    { GGML_METAL_FUSION_MUL_MAT_LOOP_GATE,     ops_mul_mat_loop_gate,     {},           true,  ggml_metal_fusion_check_mul_mat_loop_gate },
    { GGML_METAL_FUSION_CONCAT_MUL_MAT,        ops_concat_mul_mat,        {},           true,  ggml_metal_fusion_check_concat_mul_mat },
    { GGML_METAL_FUSION_REPEAT_CONCAT_MUL_MAT, ops_repeat_concat_mul_mat, {},           true,  ggml_metal_fusion_check_concat_mul_mat },
    { GGML_METAL_FUSION_DEPTH_MIX_RMS_NORM,     ops_depth_mix_rms_norm,     {0},          true,  ggml_metal_fusion_check_depth_mix_rms_norm },
    { GGML_METAL_FUSION_DEPTH_MIX_RMS_NORM_MUL, ops_depth_mix_rms_norm_mul, {0},          true,  ggml_metal_fusion_check_depth_mix_rms_norm },
    { GGML_METAL_FUSION_GET_ROWS_SITU,          ops_get_rows_situ,          {},           true,  ggml_metal_fusion_check_get_rows_situ },
};

// ---- alloc deps -----------------------------------------------------------

static int ggml_metal_fusion_match_non_empty_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx >= gf->n_nodes || ggml_op_is_empty(gf->nodes[node_idx]->op)) {
        return 0;
    }

    int cur = node_idx;
    for (size_t i = 0; i < ops.size(); ++i) {
        while (cur < gf->n_nodes && ggml_op_is_empty(gf->nodes[cur]->op)) {
            ++cur;
        }
        if (cur >= gf->n_nodes || gf->nodes[cur]->op != ops[i]) {
            return 0;
        }
        ++cur;
    }

    return cur - node_idx;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        int node_idx,
        int raw_span) {
    const int last_node = node_idx + raw_span - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < raw_span; ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            const int span = ggml_metal_fusion_match_non_empty_pattern(gf, i, fusion.ops);
            if (span > best_raw && span <= GGML_METAL_FUSION_MAX) {
                best_raw = span;
            }
        }

        if (best_raw > 0) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, i, best_raw);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        // stop before exceeding the raw span limit so the last fusion is not split by clamping
        if (!fusion || total + len > GGML_METAL_FUSION_MAX || idxs[i_f + len - 1] - idx + 1 > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
