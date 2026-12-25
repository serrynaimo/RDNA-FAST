#include "mmv-q8-group.cuh"
#include "few-nvfp4.cuh"
#include "fusion.cuh"

#include "hc-mix.cuh"
#include "idx-relu-sum.cuh"
#include "mmb.cuh"
#include "moe-wmma.cuh"
#include "mm-smallk.cuh"
#include "gdn-conv.cuh"
#include "ple-conv.cuh"
#include "norm-gated.cuh"
#include "expand.cuh"
#include <array>
#include "hc-cn.cuh"
#include "hc-up-pre.cuh"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/qsa.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/kv-rot-store.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/wmma-gemm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvdq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/elem-fuse.cuh"
#include "ggml-cuda/situ.cuh"
#include "ggml-cuda/depth-mix.cuh"
#include "ggml-cuda/conv-chain.cuh"
#include "ggml-cuda/inkling2.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/expert-handoff.cuh"
#include "ggml-cuda/upload-engine.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }

    return use_mul_mat_vec_f;
}

// [TAG_MMVQ_FUSE_VERIFY] on RDNA3.0 and RDNA4 the speculative verify batches (2..8 columns) take the MUL_MAT + ADD fusion, a
// kernel less per residual. Only where the plain dispatch would run the matvec too. Not RDNA3.5: its unrolled Q8_0 kernel has
// no fused form. GGML_HIP_MMVQ_FUSE_VERIFY=0: off.
// gate + up + GLU is opt-in, GGML_HIP_MMVQ_FUSE_VERIFY_GLU=1: bit-identical, but on an RX 7900 XT at 4-5 columns the one kernel
// took 2.2x the time of the two matvecs it replaces (2026-11-02, IQ4_XS). Not measured on RDNA4.
static bool ggml_cuda_mmvq_fuses_columns(const ggml_tensor * tensor, const int cc) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] {
        const char * v = getenv("GGML_HIP_MMVQ_FUSE_VERIFY");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled && (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && tensor->op == GGML_OP_MUL_MAT &&
           ggml_cuda_should_use_mmvq(tensor->src[0]->type, cc, tensor->src[1]->ne[1]) &&
           !ggml_cuda_should_use_mmq_few(tensor->src[0], tensor->src[1], nullptr, cc); // few-row MMQ takes these in ggml_cuda_mul_mat
#else
    GGML_UNUSED_VARS(tensor, cc);
    return false;
#endif
}

static bool ggml_cuda_mmvq_fuse_verify_glu() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_HIP_MMVQ_FUSE_VERIFY_GLU");
        return v != nullptr && atoi(v) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const bool all_columns = false) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_nvfp4_is_tiled(src0)) { // [TAG_NVFP4_TILES]
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1 && !(all_columns && ggml_cuda_mmvq_fuses_columns(tensor, cc))) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// [TAG_NVFP4_SCALE_FUSION] the checks of ggml_cuda_mul_mat before it picks a kernel for a dense NVFP4 matrix
static bool ggml_cuda_fuses_nvfp4_scale(const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;
    return src0->type == GGML_TYPE_NVFP4 && mm->src[1]->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && !bad_padding_clear &&
           ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    // ROCmFPX: on HIP this fusion measured 3-7% slower MTP verify decode on gfx1151 (Qwen3.8-Flash-Next,
    // 2026-10-11) than the fork's own MoE merge path, so it is opt-in there: GGML_CUDA_SHARED_EXPERT_FUSION=1
    static const bool shared_expert_fusion = [] {
        const char * v = getenv("GGML_CUDA_SHARED_EXPERT_FUSION");
#ifdef GGML_USE_HIP
        return v != nullptr && atoi(v) != 0;
#else
        return v == nullptr || atoi(v) != 0;
#endif
    }();
    if (!shared_expert_fusion) {
        return false;
    }
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    // [TAG_X_SCALE_ROCMFP4] NVFP4 and the ROCmFP4 quants made from it
    if ((!ggml_cuda_type_has_x_scale(mm_node->src[0]->type) && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((!ggml_cuda_type_has_x_scale(mm_node->src[0]->type) && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA: the fused write-back relies on the MMA accumulator layout (rows r and r + 8 of a C tile in one thread).
    // [TAG_MMQ_FUSION_RDNA3] RDNA3.0 pairs the same rows: its int C tile holds row 2*l + lane/16 in accumulator l, so
    // accumulators l and l + 4 are rows r and r + 8 and the write-back runs unchanged. MoE experts only: dense FFN
    // prompts of these types take the WMMA GEMM path on this card (TAG_WMMA_GEMM_STOCK), which the fused MMQ kernel
    // would bypass. RDNA4 (row 8*(lane/16) + l) and CDNA lay the C tile out differently; RDNA3.5 is untested.
    // Opt-in on RDNA3.0: it is correct but slower here. RX 7900 XT 2026-10-29, Qwen3-30B-A3B IQ4_XS, prompt t/s fused vs
    // unfused: pp512 2881 vs 3365 and pp4096 2604 vs 2996 at -ub 512, pp4096 4170 vs 4255 at -ub 2048; decode unchanged.
    // The unfused kernels already read each activation tile once per 64 output rows, so fusing only saves the round
    // trip of the gate/up outputs (~2% of a prompt here), less than its tiling costs.
    // ROCMFPX_MMQ_FUSION: unset = NVIDIA Turing+ only (vanilla), 1 = also RDNA3.0 MoE experts, 0 = off everywhere.
    static const int mode = getenv("ROCMFPX_MMQ_FUSION") ? std::atoi(getenv("ROCMFPX_MMQ_FUSION")) : -1;
    if (mode == 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return turing_mma_available(cc) || (mode == 1 && GGML_CUDA_CC_IS_RDNA3_0(cc) && up->op == GGML_OP_MUL_MAT_ID);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (ggml_cuda_nvfp4_is_tiled(up->src[0]) || ggml_cuda_nvfp4_is_tiled(gate->src[0])) { // [TAG_NVFP4_TILES]
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, x_up->ne[1], ncols, nchannels, device);
}

// The fused HC combine+norm kernel only runs for prefill-sized batches (at decode widths it lowered MTP draft
// acceptance, see the dispatch below). graph_optimize marks tensors BF16-only on the assumption that the fused
// kernel will run, so the dispatch and every such mark must share this one predicate.
// GGML_CUDA_HC_COMBINE_MIN_ROWS overrides the threshold (0 = always fuse).
static int64_t ggml_cuda_hc_combine_min_rows() {
    static const int64_t min_rows = [] {
        const char * v = getenv("GGML_CUDA_HC_COMBINE_MIN_ROWS");
        return v ? (int64_t) atoll(v) : (int64_t) 512;
    }();
    return min_rows;
}

static bool ggml_cuda_hc_combine_rows_ok(const ggml_cuda_hc_combine_norm_args & args) {
    return ggml_nrows(args.out_xn) >= ggml_cuda_hc_combine_min_rows();
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if ((gdn->op != GGML_OP_GATED_DELTA_NET && gdn->op != GGML_OP_GATED_DELTA_NET_REPLAY) || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    // newest n_written slots are written; the replay op keeps 2 (final state, replay base)
    const int64_t       n_written = std::min<int64_t>(n_tokens, gdn->op == GGML_OP_GATED_DELTA_NET_REPLAY ? 2 : K);

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.scale           = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

struct ggml_cuda_topk_moe_match {
    ggml_cuda_topk_moe_args args;
    const ggml_tensor * logits = nullptr;
    const ggml_tensor * bias = nullptr;
    const ggml_tensor * denom = nullptr;   // the CLAMP or SCALE (bias) of the weight sum
    const ggml_tensor * scale = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * ids = nullptr;
    int node_count = 0;
    int out_nodes[2] = {};
};

static bool ggml_cuda_match_topk_moe(const ggml_cgraph * graph, int i, ggml_cuda_topk_moe_match & match) {
    const ggml_tensor * node = graph->nodes[i];
    if (node->op != GGML_OP_UNARY && node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_ARGSORT) {
        return false;
    }
    if (!ggml_cuda_topk_moe_fusion(graph, i, match.args)) {
        return false;
    }

    std::vector<ggml_op> ops;
    const ggml_tensor * gating = node;
    match.logits = node->src[0];
    if (!match.args.delayed_softmax) {
        if (match.args.sigmoid) {
            ops.insert(ops.end(), { GGML_OP_UNARY });
        } else if (match.args.sqrt_softplus) {
            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
        } else {
            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
        }
        const int i_probs = i + (int) ops.size() - 1;
        if (match.args.prob_bias) {
            match.bias = graph->nodes[i_probs + 2]->src[1];
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            match.out_nodes[0] = i_probs + 4;
        } else {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            match.out_nodes[0] = i_probs + 3;
        }
        match.ids = graph->nodes[match.out_nodes[0]];
        if (match.args.norm) {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, match.args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                    GGML_OP_DIV, GGML_OP_RESHAPE });
            match.denom = graph->nodes[i + ops.size() - 3];
        }
        if (match.args.scale) {
            ops.insert(ops.end(), { GGML_OP_SCALE });
            match.scale = graph->nodes[i + ops.size() - 1];
        }
        match.out_nodes[1] = i + ops.size() - 1;
        match.weights = graph->nodes[match.out_nodes[1]];
    } else if (!match.args.norm && !match.args.prob_bias) {
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
        match.weights = graph->nodes[i + 5];
        match.ids = graph->nodes[i + 1];
        gating = graph->nodes[i + 4];
        match.out_nodes[0] = i + 1;
        match.out_nodes[1] = i + 5;
    } else {
        return false;
    }
    match.node_count = ops.size();
    return ggml_can_fuse_subgraph(graph, i, ops.size(), ops.data(), match.out_nodes, 2) &&
           ggml_cuda_should_use_topk_moe(gating, match.weights, match.logits, match.ids);
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

struct ggml_cuda_get_rows_mean4_match {
    const ggml_tensor * src = nullptr;
    const ggml_tensor * ids = nullptr;
    ggml_tensor * dst = nullptr;
    int node_count = 14;
};

static bool ggml_cuda_match_get_rows_mean4(
        const ggml_cgraph * graph, int i, ggml_cuda_get_rows_mean4_match & match) {
    if (i < 0 || i + match.node_count > graph->n_nodes || graph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_SCALE }, { i + 13 })) {
        return false;
    }
    const ggml_tensor * rows = graph->nodes[i];
    const ggml_tensor * src = rows->src[0];
    const ggml_tensor * ids = rows->src[1];
    const ggml_tensor * members = graph->nodes[i+1];
    ggml_tensor * dst = graph->nodes[i+13];
    if ((src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32) || ids->type != GGML_TYPE_I32 ||
            src->ne[0] != 128 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->nb[0] != ggml_type_size(src->type) || src->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->ne[0] <= 0 || ids->ne[0] % 4 != 0 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] != src->ne[2] || ids->ne[1] > 65535 || ids->ne[0]/4 > INT32_MAX) {
        return false;
    }
    if (members->src[0] != rows || members->ne[0] != 128 || members->ne[1] != 4 ||
            members->ne[2] != ids->ne[0]/4 || members->ne[3] != ids->ne[1] ||
            !ggml_is_contiguous(members)) {
        return false;
    }
    for (int n = 0; n < match.node_count; ++n) {
        if (graph->nodes[i+n]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int offsets[4] = { 2, 4, 7, 10 };
    const ggml_tensor * sum = nullptr;
    for (int n = 0; n < 4; ++n) {
        const ggml_tensor * view = graph->nodes[i+offsets[n]];
        const ggml_tensor * copy = graph->nodes[i+offsets[n]+1];
        if (view->src[0] != members || view->ne[0] != 128 || view->ne[1] != members->ne[2] ||
                view->ne[2] != members->ne[3] || view->ne[3] != 1 || view->nb[0] != sizeof(float) ||
                view->nb[1] != members->nb[2] || view->nb[2] != members->nb[3] ||
                view->view_offs != members->view_offs + n*members->nb[1] ||
                copy->src[0] != view || !ggml_are_same_shape(copy, view) || !ggml_is_contiguous(copy)) {
            return false;
        }
        if (n == 0) {
            sum = copy;
        } else {
            const ggml_tensor * add = graph->nodes[i+offsets[n]+2];
            if (add->src[0] != sum || add->src[1] != copy || !ggml_are_same_shape(add, copy)) {
                return false;
            }
            sum = add;
        }
    }
    if (dst->src[0] != sum || !ggml_are_same_shape(dst, sum) || !ggml_is_contiguous(dst) ||
            ggml_get_op_params_f32(dst, 0) != 0.25f || ggml_get_op_params_f32(dst, 1) != 0.0f) {
        return false;
    }
    match.src = src;
    match.ids = ids;
    match.dst = dst;
    return true;
}

static bool ggml_cuda_mean4_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t av = (uintptr_t) a->data;
    const uintptr_t bv = (uintptr_t) b->data;
    return av <= bv ? bv-av < ggml_nbytes(a) : av-bv < ggml_nbytes(b);
}

#include "match.inc"

// same fusion as below for graphs that build the combine with the dsv4_hc_post op:
// SCALE -> SIGMOID -> SCALE (stream weights), DSV4_HC_POST (identity comb), RMS_NORM, [RESHAPE], MUL(gamma)
static int ggml_cuda_match_hc_post_norm(
        const ggml_cgraph * graph, int i, int j, int warp_size, ggml_cuda_hc_combine_norm_args & args) {
    const ggml_tensor * scale1 = graph->nodes[i];
    const ggml_tensor * sigmoid = graph->nodes[i + 1];
    const ggml_tensor * scale2 = graph->nodes[i + 2];
    ggml_tensor * post = graph->nodes[j];
    const ggml_tensor * rms = graph->nodes[j + 1];
    if (post->src[2] != scale2 || post->src[3] != nullptr || rms->op != GGML_OP_RMS_NORM || rms->src[0] != post) {
        return 0;
    }
    int end = j + 2;
    const ggml_tensor * norm = rms;
    if (graph->nodes[end]->op == GGML_OP_RESHAPE) {
        norm = graph->nodes[end++];
        if (norm->src[0] != rms || norm->view_src != rms || end >= graph->n_nodes) {
            return 0;
        }
    }
    ggml_tensor * mulg = graph->nodes[end];
    if (mulg->op != GGML_OP_MUL || (mulg->src[0] != norm && mulg->src[1] != norm)) {
        return 0;
    }
    const ggml_tensor * inject = scale1->src[0];
    const ggml_tensor * block = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * gamma = mulg->src[0] == norm ? mulg->src[1] : mulg->src[0];
    const int64_t width = post->ne[0], hc = post->ne[1], tokens = post->ne[2];
    for (const ggml_tensor * tensor : {scale1, sigmoid, scale2, inject, block, residual,
            (const ggml_tensor *) post, rms, norm, (const ggml_tensor *) mulg, gamma}) {
        if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
            return 0;
        }
    }
    if (post->ne[3] != 1 || tokens < 1 || tokens > 65535 ||
            !ggml_are_same_shape(scale1, inject) || !ggml_are_same_shape(scale2, inject) ||
            ggml_nelements(inject) != hc * tokens || ggml_nrows(inject) != tokens ||
            ggml_nelements(block) != width * tokens || block->ne[0] != width ||
            !ggml_are_same_shape(residual, post) || !ggml_are_same_shape(rms, post) ||
            !ggml_are_same_shape(mulg, norm) || ggml_nelements(gamma) != width * hc || gamma == norm) {
        return 0;
    }
    if (norm == rms) {
        if (gamma->ne[0] != width || gamma->ne[1] != hc) {
            return 0;
        }
    } else if (norm->ne[0] != width * hc || norm->ne[1] != tokens || norm->ne[2] != 1 || norm->ne[3] != 1 ||
            gamma->ne[0] != width * hc) {
        return 0;
    }
    args.inject = inject;
    args.residual = residual;
    args.block_out = block;
    args.gamma = gamma;
    args.out_res = post;
    args.out_xn = mulg;
    args.s1 = ggml_get_op_params_f32(scale1, 0);
    args.b1 = ggml_get_op_params_f32(scale1, 1);
    args.s2 = ggml_get_op_params_f32(scale2, 0);
    args.b2 = ggml_get_op_params_f32(scale2, 1);
    args.eps = ggml_get_op_params_f32(rms, 0);
    if (!ggml_cuda_hc_combine_norm_supported(args, warp_size)) {
        return 0;
    }
    int indices[16], count = 0;
    ggml_op ops[16];
    for (int k = i; k <= end; ++k) {
        const ggml_tensor * tensor = graph->nodes[k];
        if (k > i + 2 && k < j) {
            if (tensor != block) {
                return 0;
            }
            continue;
        }
        indices[count] = k;
        ops[count++] = tensor->op;
    }
    const int outputs[] = {j, end};
    return ggml_can_fuse_subgraph_ext(graph, indices, count, ops, outputs, 2) ? end - i : 0;
}

static int ggml_cuda_match_hc_combine_norm(
        const ggml_cgraph * graph, int i, int warp_size, ggml_cuda_hc_combine_norm_args & args) {
    const ggml_tensor * scale1 = graph->nodes[i];
    if (scale1->op != GGML_OP_SCALE || i + 8 >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sigmoid = graph->nodes[i + 1];
    const ggml_tensor * scale2 = graph->nodes[i + 2];
    if (sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
            sigmoid->src[0] != scale1 || scale2->op != GGML_OP_SCALE || scale2->src[0] != sigmoid) {
        return 0;
    }
    int j = i + 3;
    while (j < graph->n_nodes && j < i + 7 && graph->nodes[j]->op == GGML_OP_RESHAPE) {
        ++j;
    }
    if (j + 4 >= graph->n_nodes) {
        return 0;
    }
    if (graph->nodes[j]->op == GGML_OP_DSV4_HC_POST) {
        return ggml_cuda_match_hc_post_norm(graph, i, j, warp_size, args);
    }
    const ggml_tensor * repeat = graph->nodes[j];
    const ggml_tensor * mul = graph->nodes[j + 1];
    ggml_tensor * add = graph->nodes[j + 2];
    const ggml_tensor * rms = graph->nodes[j + 3];
    if (repeat->op != GGML_OP_REPEAT || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
            rms->op != GGML_OP_RMS_NORM || rms->src[0] != add) {
        return 0;
    }
    int end = j + 4;
    const ggml_tensor * norm = rms;
    if (graph->nodes[end]->op == GGML_OP_RESHAPE) {
        norm = graph->nodes[end++];
        if (norm->src[0] != rms || norm->view_src != rms || end >= graph->n_nodes) {
            return 0;
        }
    }
    ggml_tensor * mulg = graph->nodes[end];
    if (mulg->op != GGML_OP_MUL || (mulg->src[0] != norm && mulg->src[1] != norm)) {
        return 0;
    }
    const ggml_tensor * inject = scale1->src[0];
    const ggml_tensor * block = repeat->src[0];
    const ggml_tensor * weights = mul->src[0] == repeat ? mul->src[1] : mul->src[0];
    const ggml_tensor * residual = add->src[0] == mul ? add->src[1] : add->src[0];
    const ggml_tensor * gamma = mulg->src[0] == norm ? mulg->src[1] : mulg->src[0];
    const int64_t width = add->ne[0], hc = add->ne[1], tokens = add->ne[2];
    for (const ggml_tensor * tensor : {scale1, sigmoid, scale2, inject, block, weights,
            repeat, mul, (const ggml_tensor *) add, residual, rms, norm, (const ggml_tensor *) mulg, gamma}) {
        if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
            return 0;
        }
    }
    if (add->ne[3] != 1 || tokens < 1 || tokens > 65535 ||
            !ggml_are_same_shape(scale1, inject) || !ggml_are_same_shape(scale2, inject) ||
            ggml_nelements(inject) != hc * tokens || ggml_nrows(inject) != tokens ||
            !(weights == scale2 || (weights->op == GGML_OP_RESHAPE && weights->src[0] == scale2 &&
                weights->view_src == scale2)) ||
            weights->ne[0] != 1 || weights->ne[1] != hc || weights->ne[2] != tokens || weights->ne[3] != 1 ||
            block->ne[0] != width || block->ne[1] != 1 || block->ne[2] != tokens || block->ne[3] != 1 ||
            (mul->src[0] != repeat && mul->src[1] != repeat) || weights == repeat ||
            (add->src[0] != mul && add->src[1] != mul) || residual == mul || gamma == norm ||
            !ggml_are_same_shape(repeat, add) || !ggml_are_same_shape(mul, add) ||
            !ggml_are_same_shape(residual, add) || !ggml_are_same_shape(rms, add) ||
            !ggml_are_same_shape(mulg, norm) || ggml_nelements(norm) != ggml_nelements(add) ||
            ggml_nelements(gamma) != width * hc) {
        return 0;
    }
    if (norm == rms) {
        if (gamma->ne[0] != width || gamma->ne[1] != hc) {
            return 0;
        }
    } else if (norm->ne[0] != width * hc || norm->ne[1] != tokens || norm->ne[2] != 1 || norm->ne[3] != 1 ||
            gamma->ne[0] != width * hc) {
        return 0;
    }
    args.inject = inject;
    args.residual = residual;
    args.block_out = block;
    args.gamma = gamma;
    args.out_res = add;
    args.out_xn = mulg;
    args.s1 = ggml_get_op_params_f32(scale1, 0);
    args.b1 = ggml_get_op_params_f32(scale1, 1);
    args.s2 = ggml_get_op_params_f32(scale2, 0);
    args.b2 = ggml_get_op_params_f32(scale2, 1);
    args.eps = ggml_get_op_params_f32(rms, 0);
    if (!ggml_cuda_hc_combine_norm_supported(args, warp_size)) {
        return 0;
    }
    int indices[16], count = 0;
    ggml_op ops[16];
    for (int k = i; k <= end; ++k) {
        const ggml_tensor * tensor = graph->nodes[k];
        if (k > i + 2 && k < j && tensor != weights) {
            if (tensor != block) {
                return 0;
            }
            continue;
        }
        indices[count] = k;
        ops[count++] = tensor->op;
    }
    const int outputs[] = {j + 2, end};
    return ggml_can_fuse_subgraph_ext(graph, indices, count, ops, outputs, 2) ? end - i : 0;
}

static bool ggml_cuda_hc_combine_norm_alias_ok(const ggml_cuda_hc_combine_norm_args & args) {
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t av = (uintptr_t) a->data, bv = (uintptr_t) b->data;
        return av <= bv ? bv - av < ggml_nbytes(a) : av - bv < ggml_nbytes(b);
    };
    for (const ggml_tensor * output : {args.out_res, args.out_xn}) {
        for (const ggml_tensor * input : {args.block_out, args.inject, args.gamma}) {
            if (overlap(output, input)) {
                return false;
            }
        }
        if (overlap(output, args.residual) && output->data != args.residual->data) {
            return false;
        }
    }
    // the normalized stream must never share memory with the residual it is computed from: the kernel reads
    // every hc stream of a token while it writes xn, so only out_res may update the residual in place
    if (overlap(args.out_xn, args.residual)) {
        return false;
    }
    return !overlap(args.out_res, args.out_xn);
}

#include "hc-match.inc"

// [TAG_INKLING_FUSIONS] (unslothai/llama.cpp #402, MIT) the number of nodes after node i taken by a fused SiTU gate,
// 0 if the nodes at i do not form one
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const ggml_op ops[10] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_VIEW,  GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL };
    const int n = 10;
    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * t = cgraph->nodes[i + k];
        if (t->op != ops[k] || t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    ggml_tensor ** nd = cgraph->nodes + i;
    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH) {
        return 0;
    }
    const ggml_tensor * g = nd[0]->src[0];
    const ggml_tensor * u = nd[5];
    // a = nd[2], sigmoid(g) = nd[3], sigmoid(g)*a = nd[4], b = nd[8], out = nd[9]
    if (nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != g ||
        nd[4]->src[0] != nd[2] || nd[4]->src[1] != nd[3] || nd[6]->src[0] != u || nd[7]->src[0] != nd[6] ||
        nd[8]->src[0] != nd[7] || nd[9]->src[0] != nd[4] || nd[9]->src[1] != nd[8]) {
        return 0;
    }
    // g and u: same-shape row views of one tensor, rows contiguous, the rows evenly strided
    if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || !ggml_are_same_shape(g, u) || !ggml_are_same_shape(g, nd[9]) ||
        g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) || g->nb[1] != u->nb[1] ||
        g->nb[2] != g->nb[1]*g->ne[1] || u->nb[2] != u->nb[1]*u->ne[1] || g->ne[3] != 1 || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    float scales[8];
    memcpy(scales + 0, nd[0]->op_params, 2*sizeof(float));
    memcpy(scales + 2, nd[2]->op_params, 2*sizeof(float));
    memcpy(scales + 4, nd[6]->op_params, 2*sizeof(float));
    memcpy(scales + 6, nd[8]->op_params, 2*sizeof(float));

    // the u view reads the gate_up product outside the chain, so it is checked here and left out of the subgraph test
    if (ggml_node_get_use_count(cgraph, i + 5) != 1) {
        return 0;
    }
    const int idxs[9]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops9[9] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int out_idx = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops9, &out_idx, 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out_idx, 1)) {
        return 0;
    }
    ggml_cuda_op_situ_fused(*cuda_ctx, g, u, scales, nd[9]);
    return n - 1;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post): the same gate when the graph already scaled the weights (qwen4exp merged down/inject)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// indexer head reduction: RELU, VIEW(h=0), CONT, then (VIEW(h), ADD) for the remaining heads
static int ggml_cuda_match_idx_relu_sum(const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (!ggml_cuda_idx_relu_sum_enabled() || i + 4 >= g->n_nodes) return 0;
    const ggml_tensor * relu = g->nodes[i];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) return 0;
    if (relu->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu)) return 0;
    const ggml_tensor * src = relu->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_are_same_shape(src, relu)) return 0;
    const int64_t nb = relu->ne[0], H = relu->ne[1], nt = relu->ne[2], ns = relu->ne[3];
    if (H < 2 || H > 32 || nb < 64 || nt * ns < 64) return 0;
    auto is_slice = [&](const ggml_tensor * v, int64_t h) {
        return v->op == GGML_OP_VIEW && v->view_src == relu && v->type == GGML_TYPE_F32 &&
               v->ne[0] == nb && v->ne[1] == nt && v->ne[2] == ns && v->ne[3] == 1 &&
               v->nb[0] == sizeof(float) && v->nb[1] == relu->nb[2] && v->nb[2] == relu->nb[3] &&
               v->view_offs == (size_t) h * relu->nb[1];
    };
    const ggml_tensor * cont = g->nodes[i + 2];
    if (!is_slice(g->nodes[i + 1], 0) || cont->op != GGML_OP_CONT || cont->src[0] != g->nodes[i + 1]) return 0;
    const ggml_tensor * prev = cont;
    int k = i + 3;
    for (int64_t h = 1; h < H; ++h) {
        if (k + 1 >= g->n_nodes) return 0;
        const ggml_tensor * v = g->nodes[k]; const ggml_tensor * add = g->nodes[k + 1];
        if (!is_slice(v, h) || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) return 0;
        if (add->src[0] != prev || add->src[1] != v || !ggml_are_same_shape(add, cont) || !ggml_is_contiguous(add)) return 0;
        prev = add; k += 2;
    }
    const int count = k - i;
    if (count > 32) return 0;
    int indices[32]; ggml_op ops[32];
    for (int j = 0; j < count; ++j) { indices[j] = i + j; ops[j] = g->nodes[i + j]->op; }
    const int output = i + count - 1;
    if (!ggml_can_fuse_subgraph_ext(g, indices, count, ops, &output, 1)) return 0;
    if (src->data && prev->data) {
        const uintptr_t av = (uintptr_t) src->data, bv = (uintptr_t) prev->data;
        const bool overlap = av <= bv ? bv - av < ggml_nbytes(src) : av - bv < ggml_nbytes(prev);
        if (overlap) { return 0; }
    }
    a.score = src; a.dst = (ggml_tensor *) prev; a.heads = (int) H;
    return count;
}

// fused op chains of the Inkling 2 graph (upstream #33060: inkling2.cuh, ggml_cuda_op_l2_clip)
// [RDNA-FAST] the L2 clip and the loop controller, matched on our graph (TAG_INKLING_FOLDS) as well as on vanilla's

static bool ggml_cuda_inkling_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const ggml_tensor * ab = a->view_src ? a->view_src : a;
    const ggml_tensor * bb = b->view_src ? b->view_src : b;
    const char * a1 = a0 + (ab->buffer ? ggml_backend_buft_get_alloc_size(ab->buffer->buft, a) : ggml_nbytes(a));
    const char * b1 = b0 + (bb->buffer ? ggml_backend_buft_get_alloc_size(bb->buffer->buft, b) : ggml_nbytes(b));
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_inkling_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM [-> SCALE] [-> MUL by a per-channel/sample factor]
// [RDNA-FAST] the SCALE is optional: our clips end in the L2_NORM (norm_floor, the scale joins the weights after it), Q and
// R of the full-attention layers then multiply by tau; upstream's form (vanilla graph, its test) has the SCALE
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_inkling_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_s : { true, false }) {
        for (const bool has_f : { true, false }) {
            ggml_op ops[4];
            int     n = 0;
            if (has_w) {
                ops[n++] = GGML_OP_MUL;
            }
            const int l2_at = n;
            ops[n++] = GGML_OP_L2_NORM;
            if (has_s) {
                ops[n++] = GGML_OP_SCALE;
            }
            if (has_f) {
                ops[n++] = GGML_OP_MUL;
            }
            // a lone L2_NORM is not a fusion
            if (n < 2 || !ggml_can_fuse(cgraph, i, ops, n)) {
                continue;
            }

            const ggml_tensor * l2  = cgraph->nodes[i + l2_at];
            const ggml_tensor * sc  = has_s ? cgraph->nodes[i + l2_at + 1] : nullptr;
            const ggml_tensor * pre = has_s ? sc : l2;
            ggml_tensor *       dst = cgraph->nodes[i + n - 1];
            const ggml_tensor * f   = nullptr;

            if (l2->type != GGML_TYPE_F32 || (has_w && l2->src[0] != node) || (sc && (sc->type != GGML_TYPE_F32 || sc->src[0] != l2)) ||
                !ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32) {
                continue;
            }
            if (has_f) {
                f = dst->src[1];
                if (dst->src[0] != pre || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 ||
                    !ggml_cuda_inkling_bcast_to(f, dst, 2)) {
                    continue;
                }
            }

            // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
            const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
            if ((!x_in_place && ggml_cuda_inkling_overlap(x, dst)) || (w && ggml_cuda_inkling_overlap(w, dst)) ||
                (f && ggml_cuda_inkling_overlap(f, dst))) {
                continue;
            }

            ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
            return n - 1;
        }
    }

    return 0;
}

// [RDNA-FAST] [TAG_KV_ROT_STORE] the inputs of a Hadamard-rotated KV cache, one kernel (kv-rot-store.cuh):
//   [MUL(x, w) ->] L2_NORM [-> MUL(., f)] | RMS_NORM, then RESHAPE -> MUL_MAT(rot, GGML_HINT_SRC0_IS_HADAMARD), then
//   for K and V RESHAPE -> [views] -> VIEW -> SET_ROWS (the store into the cache), for Q the F32 product
// the graph puts each store right after its rotation (build_attn with k_rot/v_rot)
static int ggml_cuda_try_fuse_kv_rot_store(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n_nodes = cgraph->n_nodes;
    auto node_at = [&](int j) -> ggml_tensor * {
        return j < n_nodes ? cgraph->nodes[j] : nullptr;
    };
    auto computed = [](const ggml_tensor * t) {
        return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    };
    // a result the fused kernel does not write: used by the next node of the chain only
    auto used_once = [&](int j) {
        return ggml_node_get_use_count(cgraph, j) == 1 && !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT);
    };

    if (ggml_cuda_info().devices[cuda_ctx->device].warp_size != WARP_SIZE) {
        return 0;
    }

    ggml_tensor *       node = cgraph->nodes[i];
    const ggml_tensor * w    = nullptr;
    const ggml_tensor * f    = nullptr;
    int                 j    = i;
    if (node->op == GGML_OP_MUL) {
        w = node->src[1];
        j++;
    }
    ggml_tensor * nrm = node_at(j);
    if (!nrm || (nrm->op != GGML_OP_L2_NORM && nrm->op != GGML_OP_RMS_NORM) || !computed(nrm) ||
        (w && (nrm->op != GGML_OP_L2_NORM || nrm->src[0] != node || !computed(node) || !used_once(i)))) {
        return 0;
    }
    const bool          rms = nrm->op == GGML_OP_RMS_NORM;
    const ggml_tensor * x   = w ? node->src[0] : nrm->src[0];

    int           k    = j + 1;
    ggml_tensor * last = nrm;
    if (!rms) {
        ggml_tensor * m = node_at(k);
        if (m && m->op == GGML_OP_MUL && m->src[0] == nrm && computed(m)) {
            f    = m->src[1];
            last = m;
            k++;
        }
    }
    for (int q = j; q < k; ++q) {
        if (!used_once(q)) {
            return 0;
        }
    }

    ggml_tensor * rs_in = node_at(k);
    if (!rs_in || rs_in->op != GGML_OP_RESHAPE || rs_in->src[0] != last || !used_once(k)) {
        return 0;
    }
    const int     mm_idx = k + 1;
    ggml_tensor * mm     = node_at(mm_idx);
    if (!mm || mm->op != GGML_OP_MUL_MAT || mm->src[1] != rs_in || !computed(mm) || !ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return 0;
    }

    const int64_t D     = x->ne[0];
    const int     n_rot = (int) mm->src[0]->ne[0];
    if (!ggml_cuda_kv_rot_store_supported((int) D, n_rot, GGML_TYPE_F32) || rs_in->ne[0] != n_rot || mm->src[0]->ne[1] != n_rot) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 ||
        x->nb[3] % sizeof(float) != 0 || nrm->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, nrm) || !ggml_is_contiguous(last)) {
        return 0;
    }
    if (w && (node->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
              w->ne[0] != D || !ggml_cuda_inkling_bcast_to(w, x, 1))) {
        return 0;
    }
    if (f && (last->type != GGML_TYPE_F32 || !ggml_are_same_shape(last, nrm) || f->type != GGML_TYPE_F32 || f->ne[0] != 1 ||
              f->ne[1] != 1 || !ggml_cuda_inkling_bcast_to(f, nrm, 2))) {
        return 0;
    }
    // the separate RMS norm of a 128-value row is the vector kernel of 32 threads only for aligned rows
    if (rms && (!ggml_cuda_is_aligned(x, 16) || (uintptr_t) nrm->data % 16 != 0)) {
        return 0;
    }

    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    ggml_cuda_kv_rot_store_params p = {};
    p.x         = (const float *) x->data;
    p.xs1       = x->nb[1]/sizeof(float);
    p.xs2       = x->nb[2]/sizeof(float);
    p.xs3       = x->nb[3]/sizeof(float);
    p.D         = (int) D;
    p.H         = (int) x->ne[1];
    p.T         = (int) x->ne[2];
    p.S         = (int) x->ne[3];
    p.rms       = rms;
    p.eps       = ggml_get_op_params_f32(nrm, 0);
    p.w         = w ? (const float *) w->data : nullptr;
    p.ws1       = w ? bcast_stride(w, 1) : 0;
    p.ws2       = w ? bcast_stride(w, 2) : 0;
    p.ws3       = w ? bcast_stride(w, 3) : 0;
    p.f         = f ? (const float *) f->data : nullptr;
    p.fs2       = f ? bcast_stride(f, 2) : 0;
    p.fs3       = f ? bcast_stride(f, 3) : 0;
    p.n_rot     = n_rot;
    p.rot_scale = 1 / sqrtf(n_rot);  // as ggml_cuda_op_fwht_impl
    const int64_t n_rows = (int64_t) p.H*p.T*p.S;

    // K and V: RESHAPE of the product, its 2D view [D*H, T] (other views may come between), SET_ROWS into the cache
    ggml_tensor * rs_out = node_at(mm_idx + 1);
    if (rs_out && rs_out->op == GGML_OP_RESHAPE && rs_out->src[0] == mm && p.S == 1 && used_once(mm_idx) &&
        used_once(mm_idx + 1)) {
        int vw_idx = -1;
        int q      = mm_idx + 2;
        for (; q < n_nodes && q <= mm_idx + 4; ++q) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (t->op == GGML_OP_SET_ROWS || (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE)) {
                break;
            }
            if (t->src[0] == rs_out) {
                vw_idx = q;
            }
        }
        ggml_tensor * sr = node_at(q);
        // SET_ROWS: src[0] the rows, src[1] their ids, src[2] the cache (sr is a view of it)
        if (vw_idx >= 0 && sr && sr->op == GGML_OP_SET_ROWS && computed(sr) && sr->src[0] == cgraph->nodes[vw_idx] && used_once(vw_idx)) {
            const ggml_tensor * vw  = cgraph->nodes[vw_idx];
            const ggml_tensor * idx = sr->src[1];
            if (ggml_cuda_kv_rot_store_supported((int) D, n_rot, sr->type) && sr->type != GGML_TYPE_F32 &&
                vw->type == GGML_TYPE_F32 && vw->data == mm->data && vw->ne[0] == D*p.H && vw->ne[1] == p.T && vw->ne[2] == 1 &&
                vw->ne[3] == 1 && vw->nb[1] == (size_t) (D*p.H)*sizeof(float) && sr->ne[0] == vw->ne[0] &&
                (idx->type == GGML_TYPE_I32 || idx->type == GGML_TYPE_I64) && idx->ne[0] == p.T && idx->ne[1] == 1 &&
                idx->ne[2] == 1 && idx->ne[3] == 1 && !ggml_cuda_inkling_overlap(sr, x) && (!w || !ggml_cuda_inkling_overlap(sr, w)) &&
                (!f || !ggml_cuda_inkling_overlap(sr, f)) && !ggml_cuda_inkling_overlap(sr, idx)) {
                p.dst_type = sr->type;
                p.dst      = sr->data;
                p.dst_nb1  = sr->nb[1];
                p.idx      = idx->data;
                p.idx_type = idx->type;
                p.idx_s0   = idx->nb[0]/ggml_type_size(idx->type);
                p.overlap  = false;
                ggml_cuda_op_kv_rot_store(*cuda_ctx, p);
                return q - i;
            }
        }
    }

    // Q (or a store the kernel does not take): the rotated rows into the product
    p.dst_type = GGML_TYPE_F32;
    p.dst      = mm->data;
    p.overlap  = ggml_cuda_inkling_overlap(mm, x) || (w && ggml_cuda_inkling_overlap(mm, w)) || (f && ggml_cuda_inkling_overlap(mm, f));
    if (p.overlap && n_rows > GGML_CUDA_KV_ROT_STORE_MAX_ROWS) {
        return 0;
    }
    ggml_cuda_op_kv_rot_store(*cuda_ctx, p);
    return mm_idx - i;
}

// [RDNA-FAST] [TAG_ROT_GATE] the rotation back of a rotated V cache's attention output and the sigmoid gate after it:
//   MUL_MAT(rot, GGML_HINT_SRC0_IS_HADAMARD) -> RESHAPE -> UNARY SIGMOID (of the gate) -> MUL, one kernel (kv-rot-store.cuh)
static int ggml_cuda_try_fuse_rot_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 3 >= cgraph->n_nodes || ggml_cuda_info().devices[cuda_ctx->device].warp_size != WARP_SIZE) {
        return 0;
    }
    auto used_once = [&](int j) {
        return ggml_node_get_use_count(cgraph, j) == 1 && !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    auto computed = [](const ggml_tensor * t) {
        return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    };

    ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor * rs  = cgraph->nodes[i + 1];
    ggml_tensor * sg  = cgraph->nodes[i + 2];
    ggml_tensor * mul = cgraph->nodes[i + 3];
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(mm) || mm->src[1]->type != GGML_TYPE_F32 ||
        !ggml_cuda_rot_gate_supported((int) mm->src[0]->ne[0]) || mm->src[0]->ne[1] != mm->src[0]->ne[0]) {
        return 0;
    }
    if (rs->op != GGML_OP_RESHAPE || rs->src[0] != mm || !used_once(i) || !used_once(i + 1)) {
        return 0;
    }
    if (sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || !computed(sg) || !used_once(i + 2) ||
        mul->op != GGML_OP_MUL || !computed(mul) || !((mul->src[0] == sg && mul->src[1] == rs) || (mul->src[0] == rs && mul->src[1] == sg))) {
        return 0;
    }

    const ggml_tensor * x    = mm->src[1];
    const ggml_tensor * gate = sg->src[0];
    const int           n_rot = (int) mm->src[0]->ne[0];
    const int64_t       nc    = mul->ne[0];
    const int64_t       T     = ggml_nrows(mul);
    if (gate->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rs->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(gate, mul) || !ggml_are_same_shape(rs, mul) || !ggml_is_contiguous_1(gate) ||
        gate->nb[0] != sizeof(float) || !ggml_is_contiguous_1(mul) || mul->nb[0] != sizeof(float) || !ggml_is_contiguous(rs) ||
        mul->ne[2] != 1 || mul->ne[3] != 1 || (nc*T) % n_rot != 0 || ggml_nelements(x) != nc*T) {
        return 0;
    }
    // each warp reads its row of x before it writes the same places of dst, each thread reads the gate value of the place
    // it writes: dst may be x or the gate (the SIGMOID and the MUL in place), not overlap them otherwise
    const bool x_in_place    = x->data == mul->data && ggml_is_contiguous(mul);
    const bool gate_in_place = gate->data == mul->data && gate->nb[1] == mul->nb[1];
    if ((!x_in_place && ggml_cuda_inkling_overlap(x, mul)) || (!gate_in_place && ggml_cuda_inkling_overlap(gate, mul))) {
        return 0;
    }

    ggml_cuda_op_rot_gate(*cuda_ctx, (const float *) x->data, (const float *) gate->data, (float *) mul->data, n_rot, nc, T,
        gate->nb[1]/sizeof(float), mul->nb[1]/sizeof(float));
    return 3;
}

static bool ggml_cuda_inkling_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_NONE;
}

// a [n, T] float tensor with contiguous rows, its row stride in elements
static bool ggml_cuda_loop_ctrl_rows(const ggml_tensor * t, int64_t n, int64_t T, int64_t & s1) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[0] != n || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 ||
        t->nb[1] % sizeof(float) != 0) {
        return false;
    }
    s1 = t->nb[1]/sizeof(float);
    return true;
}

// loop controller of Inkling 2, from the CONCAT of the gate inputs to the final ADD:
//   ours:    CONCAT(norm(cur), norm(msg), dim 0) -> MUL_MAT(down) -> MUL_MAT(gain|forget stacked) -> VIEW -> TANH -> MUL(cur)
//            -> SUB(cur), VIEW -> TANH -> MUL(msg) -> ADD; the norms are shared nodes before it (TAG_INKLING_FOLDS)
//   vanilla: CONCAT(cur, msg, dim 1) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur)
//            -> SUB(cur), MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD (also ours with separate gain and forget weights)
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int     n_nodes = cgraph->n_nodes;
    ggml_tensor * cc      = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || !ggml_is_contiguous(cc)) {
        return 0;
    }
    const int dim = ggml_get_op_params_i32(cc, 0);
    if (dim != 0 && dim != 1) {
        return 0;
    }

    int j = i + 1;
    auto next_op = [&]() -> ggml_tensor * {
        while (j < n_nodes && ggml_cuda_inkling_is_view(cgraph->nodes[j])) {
            ++j;
        }
        return j < n_nodes ? cgraph->nodes[j++] : nullptr;
    };

    ggml_cuda_loop_ctrl_args p = {};

    // the gate input: [a; b] of [n, T] each
    const ggml_tensor * a = cc->src[0];
    const ggml_tensor * b = cc->src[1];
    const ggml_tensor * gate_in = cc;
    if (dim == 1) {
        // vanilla: the rows of cur and msg as [n, 1, T], normalized together
        if (a->op != GGML_OP_RESHAPE || b->op != GGML_OP_RESHAPE || a->ne[1] != 1 || b->ne[1] != 1) {
            return 0;
        }
        a = a->src[0];
        b = b->src[0];
        ggml_tensor * nrm = next_op();
        if (!nrm || nrm->op != GGML_OP_RMS_NORM || nrm->src[0] != cc) {
            return 0;
        }
        p.norm = true;
        p.eps  = ggml_get_op_params_f32(nrm, 0);
        gate_in = nrm;
    }
    const int64_t n = a->ne[0];
    const int64_t T = a->ne[1];
    if (n < 1 || T < 1 || T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_cuda_loop_ctrl_rows(a, n, T, p.a_s1) ||
        !ggml_cuda_loop_ctrl_rows(b, n, T, p.b_s1)) {
        return 0;
    }

    // the down projection of the (normalized) gate input
    ggml_tensor * down = next_op();
    if (!down || down->op != GGML_OP_MUL_MAT || down->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * wd = down->src[0];
    {
        const ggml_tensor * in = down->src[1];
        while (in && in->op == GGML_OP_RESHAPE) {
            in = in->src[0];
        }
        if (in != gate_in) {
            return 0;
        }
    }
    const int64_t rank = wd->ne[1];
    if (wd->type != GGML_TYPE_F32 || !ggml_is_contiguous(wd) || wd->ne[0] != 2*n || wd->ne[2] != 1 || wd->ne[3] != 1 ||
        down->ne[0] != rank || down->ne[1] != T || rank < 1) {
        return 0;
    }

    // forget (and with the stacked weight gain) projection, then cur - tanh(forget)*cur
    ggml_tensor * mm1 = next_op();
    if (!mm1 || mm1->op != GGML_OP_MUL_MAT || mm1->src[1] != down || mm1->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * w1      = mm1->src[0];
    const bool          stacked = w1->ne[1] == 2*n;
    if (w1->type != GGML_TYPE_F32 || !ggml_is_contiguous(w1) || w1->ne[0] != rank || (w1->ne[1] != n && !stacked) ||
        w1->ne[2] != 1 || w1->ne[3] != 1) {
        return 0;
    }

    // the row of the projection a TANH reads: 0 (rows [0, n) of the weight) or n with the stacked weight
    auto tanh_rows = [&](const ggml_tensor * th, const ggml_tensor * mm, const ggml_tensor * w, const float *& wp) -> bool {
        if (th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * v = th->src[0];
        size_t off = 0;
        if (v != mm) {
            if (!stacked || v->op != GGML_OP_VIEW || v->view_src != mm || v->ne[0] != n || v->ne[1] != T || v->nb[1] != mm->nb[1]) {
                return false;
            }
            off = v->view_offs;
            if (off != 0 && off != (size_t) n*sizeof(float)) {
                return false;
            }
        } else if (stacked) {
            return false;
        }
        wp = (const float *) ((const char *) w->data + (off/sizeof(float))*w->nb[1]);
        return true;
    };

    ggml_tensor * th_f = next_op();
    if (!th_f || !tanh_rows(th_f, mm1, w1, p.wf)) {
        return 0;
    }
    ggml_tensor * mul_f = next_op();
    ggml_tensor * sub   = next_op();
    if (!mul_f || !sub || mul_f->op != GGML_OP_MUL || mul_f->src[0] != th_f || sub->op != GGML_OP_SUB ||
        sub->src[0] != mul_f->src[1] || sub->src[1] != mul_f) {
        return 0;
    }
    const ggml_tensor * cur = sub->src[0];

    // gain: the other half of the stacked product, or its own projection
    const ggml_tensor * mm2 = mm1;
    const ggml_tensor * w2  = w1;
    ggml_tensor * th_g = next_op();
    if (th_g && !stacked) {
        if (th_g->op != GGML_OP_MUL_MAT || th_g->src[1] != down || th_g->type != GGML_TYPE_F32) {
            return 0;
        }
        mm2 = th_g;
        w2  = th_g->src[0];
        if (w2->type != GGML_TYPE_F32 || !ggml_is_contiguous(w2) || w2->ne[0] != rank || w2->ne[1] != n || w2->ne[2] != 1 || w2->ne[3] != 1) {
            return 0;
        }
        th_g = next_op();
    }
    if (!th_g || !tanh_rows(th_g, mm2, w2, p.wg) || (stacked && th_g->src[0]->view_offs == th_f->src[0]->view_offs)) {
        return 0;
    }
    ggml_tensor * mul_g = next_op();
    ggml_tensor * dst   = next_op();
    if (!mul_g || !dst || mul_g->op != GGML_OP_MUL || mul_g->src[0] != th_g || dst->op != GGML_OP_ADD ||
        dst->src[0] != sub || dst->src[1] != mul_g || dst->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * msg = mul_g->src[1];
    const int end = j - 1;

    if (!ggml_cuda_loop_ctrl_rows(cur, n, T, p.cur_s1) || !ggml_cuda_loop_ctrl_rows(msg, n, T, p.msg_s1) ||
        !ggml_cuda_loop_ctrl_rows(dst, n, T, p.dst_s1)) {
        return 0;
    }

    // every node of the chain but the output is used inside it only
    for (int k = i; k < end; ++k) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if (nd->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int uses = 0;
        for (int l = k + 1; l <= end; ++l) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[l]->src[s] == nd;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, k)) {
            return 0;
        }
    }

    // the second kernel reads cur and msg at (t, i) right before it writes dst there, so dst may be either exactly; the
    // first kernel reads a and b before the second runs
    const std::pair<const ggml_tensor *, int64_t> reads[] = { { cur, p.cur_s1 }, { msg, p.msg_s1 } };
    for (const auto & [src, s1] : reads) {
        if (ggml_cuda_inkling_overlap(src, dst) && !(src->data == dst->data && s1 == p.dst_s1)) {
            return 0;
        }
    }

    p.a     = (const float *) a->data;
    p.b     = (const float *) b->data;
    p.cur   = (const float *) cur->data;
    p.msg   = (const float *) msg->data;
    p.wd    = (const float *) wd->data;
    p.wd_s1 = wd->nb[1]/sizeof(float);
    p.wg_s1 = w2->nb[1]/sizeof(float);
    p.wf_s1 = w1->nb[1]/sizeof(float);
    p.dst   = (float *) dst->data;
    p.n     = (int) n;
    p.rank  = (int) rank;
    p.T     = (int) T;

    ggml_cuda_op_loop_ctrl(*cuda_ctx, p);
    return end - i;
}

// [TAG_GDN_PROLOGUE] upstream #33868 (its prologue half, on our kernel): the inputs of a gated delta net with a single
// gate, computed by its kernel instead of five launches (the RMS_NORM + SCALE of q and of k, ADD(alpha, dt) -> SOFTPLUS
// -> MUL(a) -> RESHAPE of the gate, SIGMOID of beta). graph_optimize gathers the chain right in front of the op (see
// ggml_cuda_gather_gdn_prologue); the nodes keep the order the graph gave them
struct ggml_cuda_gdn_prologue_chain {
    ggml_tensor * nodes[9]; // RMS_NORM q, SCALE q, RMS_NORM k, SCALE k, ADD, SOFTPLUS, MUL, RESHAPE, SIGMOID
};

static bool ggml_cuda_gdn_prologue_chain_of(const ggml_tensor * gdn, ggml_cuda_gdn_prologue_chain & c) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET && gdn->op != GGML_OP_GATED_DELTA_NET_REPLAY) {
        return false;
    }
    ggml_tensor * q = gdn->src[0];
    ggml_tensor * k = gdn->src[1];
    ggml_tensor * g = gdn->src[3];
    ggml_tensor * b = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        q == k || g->op != GGML_OP_RESHAPE || g->src[0]->op != GGML_OP_MUL ||
        b->op != GGML_OP_UNARY || ggml_get_unary_op(b) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    ggml_tensor * mul = g->src[0];
    ggml_tensor * sp  = mul->src[0];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0]->op != GGML_OP_ADD) {
        return false;
    }
    c = { { q->src[0], q, k->src[0], k, sp->src[0], sp, mul, g, b } };
    return true;
}

// the chain at nodes i .. i + 8 and its gated delta net at i + 9; with the cache store of the states when it follows
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    constexpr int n = 10;
    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * gdn = cgraph->nodes[i + n - 1];
    ggml_cuda_gdn_prologue_chain c;
    if (!ggml_cuda_gdn_prologue_chain_of(gdn, c)) {
        return 0;
    }

    int     idxs[n];
    ggml_op ops[n];
    for (int j = 0; j < n - 1; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + j];
        if (std::find(std::begin(c.nodes), std::end(c.nodes), t) == std::end(c.nodes)) {
            return 0;
        }
        idxs[j] = i + j;
        ops[j]  = t->op;
    }
    idxs[n - 1] = i + n - 1;
    ops[n - 1]  = gdn->op;
    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &out, 1)) {
        return 0;
    }

    ggml_tensor ** nd = c.nodes;
    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];
    const ggml_tensor * v     = gdn->src[2];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (const ggml_tensor * t : c.nodes) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // a warp of 32 lanes norms a row of 128 values from float4 loads
    if (S_v != 128 || q->ne[0] != S_v || !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        (uintptr_t) q->data % 16 != 0 || (uintptr_t) k->data % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta: one value per v head, alpha read with the strides of beta; dt and a per v head
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    if (!ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1] / sizeof(float);
    pro.sq2      = q->nb[2] / sizeof(float);
    pro.sq3      = q->nb[3] / sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1] / sizeof(float);
    pro.sb2      = beta->nb[2] / sizeof(float);
    pro.sb3      = beta->nb[3] / sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, skip > 0 ? &cache : nullptr, pro);
    return n - 1 + skip;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order; false (nothing moved)
// when a node that stays in between reads a moved one (upstream #33868)
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, const int end) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// [TAG_GDN_PROLOGUE] the chain of ggml_cuda_try_fuse_gdn_prologue right in front of the gdn at gdn_idx, and what the
// kernel reads in place of the chain kept allocated until the gdn. Structure only: the same node order for every ubatch
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, const int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_gdn_prologue_chain c;
    if (!ggml_cuda_gdn_prologue_chain_of(cgraph->nodes[gdn_idx], c)) {
        return;
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : c.nodes) {
        int idx = -1;
        for (int j = gdn_idx - 1; j >= 0 && j >= gdn_idx - 256 && idx < 0; --j) {
            if (cgraph->nodes[j] == t) {
                idx = j;
            }
        }
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }
    std::sort(moved.begin(), moved.end());
    if (!ggml_cuda_gather_nodes(cgraph, moved, gdn_idx)) {
        return;
    }
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    for (ggml_tensor * t : { c.nodes[0]->src[0], c.nodes[2]->src[0], c.nodes[4]->src[0], c.nodes[8]->src[0] }) {
        params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, gdn);
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_inkling_overlap(x, pre) && !ggml_cuda_inkling_overlap(scale_in, pre) && !ggml_cuda_inkling_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_inkling_overlap(x, dst)) || ggml_cuda_inkling_overlap(scale_in, dst) ||
        ggml_cuda_inkling_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// [TAG_HC_Q8P] Qwen4's hyper-connection mix at decode: the down-inject product with its SCALE and the SILU of the lo
// view, and the up product with the gated stream mean (DSV4_HC_PRE); views and reshapes between them are no-ops
static int ggml_cuda_try_fuse_hc_q8p(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    ggml_tensor * mm = cgraph->nodes[i];
    const auto next_op = [cgraph](int j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        return j;
    };
    if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE) {
        ggml_tensor * sc = cgraph->nodes[i + 1];
        const int j = next_op(i + 2);
        if (j < cgraph->n_nodes && j <= i + 6 && ggml_node_has_n_uses(cgraph, i, 1) &&
                ggml_cuda_hc_down_silu_ok(cc, mm, sc, cgraph->nodes[j])) {
            const int outs[] = { i + 1, j };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, outs, 2)) {
                ggml_cuda_hc_down_silu(*cuda_ctx, mm, sc, cgraph->nodes[j]);
                return j - i;
            }
        }
    }
    {
        const int j = next_op(i + 1);
        if (j < cgraph->n_nodes && j <= i + 4 && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_cuda_hc_up_pre_ok(cc, mm, cgraph->nodes[j])) {
            // the gate view (a reshape of the product) is used by the stream mean alone: the product is never written
            const ggml_tensor * g = cgraph->nodes[j]->src[1];
            bool ok = g == mm;
            for (int k = i + 1; k < j && !ok; ++k) {
                ok = cgraph->nodes[k] == g && ggml_node_get_use_count(cgraph, k) == 1 && !(g->flags & GGML_TENSOR_FLAG_OUTPUT);
            }
            const int outs[] = { j };
            if (ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, outs, 1)) {
                ggml_cuda_hc_up_pre(*cuda_ctx, mm, cgraph->nodes[j]);
                return j - i;
            }
        }
    }
    return 0;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // ROCmFPX: bisection aid, GGML_CUDA_FUSE_MASK=<bits> keeps only the selected fusion groups
    static const unsigned fuse_mask0 = [] {
        const char * v = getenv("GGML_CUDA_FUSE_MASK0");
        return v ? (unsigned) strtoul(v, nullptr, 0) : 0xffffffffu;
    }();
    static const unsigned fuse_mask = [] {
        const char * v = getenv("GGML_CUDA_FUSE_MASK");
        return v ? (unsigned) strtoul(v, nullptr, 0) : 0xffffffffu;
    }();

    ggml_tensor * node = cgraph->nodes[i];

    if (ggml_cuda_depth_mix_shadow_poll(cuda_ctx, cgraph, i)) {
        // a depth mix chain under GGML_CUDA_DEPTH_MIX_SHADOW: its nodes run as separate ops, the CONCAT form still gets
        // a shadow kernel of its own (the norm form registered the chain at its RMS_NORM)
        if (node->op == GGML_OP_CONCAT) {
            ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i,
                [](const ggml_cgraph * g, int idx, int cnt, const int * outs, int n_outs) {
                    return ggml_cuda_check_fusion_memory_ranges(g, idx, cnt, outs, n_outs);
                });
        }
        return 0;
    }

    // [TAG_GDN_PROLOGUE] the q/k norms, gate and beta of a gated delta net in its kernel (first: other fusions take
    // the chain's RMS_NORM, SCALE, UNARY and MUL nodes)
    if ((fuse_mask & (1u << 3)) && i + 9 < cgraph->n_nodes &&
            (cgraph->nodes[i + 9]->op == GGML_OP_GATED_DELTA_NET || cgraph->nodes[i + 9]->op == GGML_OP_GATED_DELTA_NET_REPLAY)) {
        const int n_fused = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }

    // [TAG_INKLING_FUSIONS] upstream #33060: Inkling 2's loop controller (decode, up to 8 tokens: the down, gain and
    // forget products, the tanhs and the mix in two kernels) and its L2 clips (weight, norm, tau in one kernel)
    if (node->op == GGML_OP_CONCAT) {
        const int n_fused = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    // [TAG_KV_ROT_STORE] the norm, Hadamard rotation and cache store of Q, K and V with a rotated cache
    if (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM || node->op == GGML_OP_RMS_NORM) {
        const int n_fused = ggml_cuda_try_fuse_kv_rot_store(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    // [TAG_HC_Q8P] (GGML_CUDA_FUSE_MASK bit 7)
    if ((fuse_mask & (1u << 7)) && node->op == GGML_OP_MUL_MAT) {
        const int n_fused = ggml_cuda_try_fuse_hc_q8p(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    // [TAG_ROT_GATE] the rotation back of the attention output and its sigmoid gate
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_fused = ggml_cuda_try_fuse_rot_gate(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM) {
        const int n_fused = ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }

    // [TAG_INKLING_FUSIONS] from unslothai/llama.cpp #402 and #412 (MIT): Inkling 2's SiTU gate, the tanh-mul-sub/add
    // of its loop controllers and its normalized router weights, each one kernel rounding like the separate ones
    if (node->op == GGML_OP_SCALE) {
        const int n_fused = ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (node->op == GGML_OP_UNARY) {
        ggml_cuda_tanh_mul_addsub_match match;
        // the elementwise kernel may run in place: the matcher checks the overlaps
        const int n = ggml_cuda_match_tanh_mul_addsub(cgraph, i, match);
        if (n > 0) {
            ggml_cuda_op_tanh_mul_addsub(*cuda_ctx, match);
            return n - 1;
        }
    }
    // [TAG_INKLING_FUSIONS] the depth mix with its RMS_NORM: RMS_NORM, [views of it,] then the chain below, one kernel
    if (node->op == GGML_OP_RMS_NORM) {
        int j = i + 1;
        while (j < cgraph->n_nodes && j <= i + 2 && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW) &&
                cgraph->nodes[j]->view_src == node) {
            j++;
        }
        if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CONCAT) {
            const int n_fused = ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, j,
                [](const ggml_cgraph * g, int idx, int cnt, const int * outs, int n_outs) {
                    return ggml_cuda_check_fusion_memory_ranges(g, idx, cnt, outs, n_outs);
                }, i);
            if (n_fused > 0) {
                return n_fused;
            }
            if (ggml_cuda_depth_mix_shadow_poll(cuda_ctx, cgraph, i)) {
                return 0; // the shadow check took the chain: the RMS_NORM runs as its own op
            }
        }
    }
    // (unslothai/llama.cpp #414, MIT) the depth mix after an RMS_NORM: CONCAT, CONCAT, [REPEAT,] MUL_MAT, SOFT_MAX, [MUL_MAT]
    if (node->op == GGML_OP_CONCAT) {
        const int n_fused = ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i,
            [](const ggml_cgraph * g, int idx, int cnt, const int * outs, int n_outs) {
                return ggml_cuda_check_fusion_memory_ranges(g, idx, cnt, outs, n_outs);
            });
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (node->op == GGML_OP_SUM_ROWS) {
        ggml_cuda_row_norm_div_match match;
        const int n = ggml_cuda_match_row_norm_div(cgraph, i, match);
        if (n > 0) {
            ggml_cuda_op_row_norm_div(*cuda_ctx, match);
            return n - 1;
        }
    }
    // [TAG_INKLING_CONV_CHAIN] Inkling's short convolution with its state store and dynamic taps
    if (node->op == GGML_OP_CONCAT) {
        const int n_fused = ggml_cuda_try_fuse_conv_chain(*cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
    }

    if (fuse_mask & (1u << 0)) {
    if ((fuse_mask0 & (1u << 0)) && (node->op == GGML_OP_CONCAT || node->op == GGML_OP_CONT)) {
        ggml_cuda_ple_conv_match pm;
        if (node->op == GGML_OP_CONCAT && ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) { ggml_cuda_ple_conv_write_tail(*cuda_ctx, pm); return 1; }
        if (node->op == GGML_OP_CONT && ggml_cuda_ple_conv_match_at_tap(cgraph, i, pm)) { ggml_cuda_ple_conv_direct(*cuda_ctx, pm); return pm.silu_idx - i; }
    }
    if ((fuse_mask0 & (1u << 1)) && (node->op == GGML_OP_RMS_NORM)) {
        ggml_cuda_norm_gated_match nm;
        int sk = ggml_cuda_norm_gated_match_at(cgraph, i, nm);
        if (sk > 0) {
            if (nm.pre >= 0) { if (!ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[nm.pre])) { GGML_ABORT("norm-gated: gate MUL_MAT dispatch failed"); } }
            ggml_cuda_op_norm_gated(*cuda_ctx, nm); return sk;
        }
        sk = ggml_cuda_norm_rows_match_at(cgraph, i, nm);
        if (sk > 0) { ggml_cuda_op_norm_gated(*cuda_ctx, nm); return sk; }
    }
    if ((fuse_mask0 & (1u << 2)) && (node->op == GGML_OP_CONCAT || node->op == GGML_OP_SSM_CONV)) {
        ggml_cuda_gdn_conv_match gm;
        if (node->op == GGML_OP_CONCAT) {
            const bool fold = ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm) &&
                              cuda_ctx->stream_context().concurrent_events.empty() && ggml_cuda_gdn_conv_buffers_ok(cgraph, gm);
            ggml_cuda_gdn_conv_set_folded(fold ? node : nullptr);
            if (fold) {
                return 1;   // nothing to run: the conv reads the two sources of the concat
            }
        }
        if (node->op == GGML_OP_SSM_CONV && ggml_cuda_gdn_conv_is_folded(node) && ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
            ggml_cuda_gdn_conv_direct(*cuda_ctx, gm);
            return 1;
        }
    }

#if defined(GGML_USE_HIP)
    if ((fuse_mask0 & (1u << 3)) && (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q8_0 && ggml_node_has_n_uses(cgraph, i, 1) &&
            GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        // HC gate projection whose only consumer is the gated stream mix: one kernel, gate never stored
        static const bool hc_up_pre = [] {
            const char * v = getenv("GGML_CUDA_HC_UP_PRE");
            return v == nullptr || atoi(v) != 0;
        }();
        int k = i + 1;
        while (hc_up_pre && k < cgraph->n_nodes && k < i + 4 &&
                (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_VIEW)) {
            ++k;
        }
        if (hc_up_pre && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_DSV4_HC_PRE) {
            ggml_tensor * pre = cgraph->nodes[k];
            const ggml_tensor * g = pre->src[1];
            const bool reads_gate = g == node || (g && g->view_src == node);
            bool between_ok = true;
            for (int m = i + 1; m < k; ++m) {
                const ggml_tensor * t = cgraph->nodes[m];
                // only views of the gate itself or of other tensors (no compute) may sit in between
                if (t->view_src == node && t != g) { between_ok = false; }
            }
            // only where the unfused gate GEMM would run on MMQ: the kernel reproduces MMQ's int8 arithmetic
            const int64_t ntok = ggml_nrows(node->src[1]);
            const bool mmq_path = ntok > MMVQ_MAX_BATCH_SIZE &&
                ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, ggml_cuda_info().devices[cuda_ctx->device].cc, ntok, 0) &&
                !ggml_cuda_mmb_supported_mm(node->src[0], node->src[1], node);
            if (reads_gate && between_ok && mmq_path && ggml_cuda_hc_up_pre_supported(node->src[0], node->src[1], node, pre)) {
                ggml_cuda_hc_up_pre(*cuda_ctx, node->src[0], node->src[1], pre);
                return k - i;
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    if ((fuse_mask0 & (1u << 4)) && (node->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_gatemix() && i + 1 < cgraph->n_nodes && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        // HC gate GEMM [320 -> 10240] whose only consumer is the fused stream mix: run GEMM + sigmoid + mix in one kernel
        const ggml_tensor * w = node->src[0], * lo = node->src[1];
        if (ggml_is_quantized(w->type) && ggml_node_has_n_uses(cgraph, i, 1) && ggml_cuda_mmb_supported_mm(w, lo, node)) {
            ggml_cuda_hc_mix_args ma;
            const int count = ggml_cuda_hc_mix_closed(cgraph, i + 1, ma);
            if (count > 0 && ma.gate == node && ggml_cuda_hc_gate_mix(*cuda_ctx, w, lo, ma.xn, ma.dst, ma.hc, ma.scale, ma.bias)) return count;
        }
    }

    if ((fuse_mask0 & (1u << 5)) && (node->op == GGML_OP_UNARY && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        ggml_cuda_idx_relu_sum_args args;
        const int count = ggml_cuda_match_idx_relu_sum(cgraph, i, args);
        if (count > 0) { ggml_cuda_op_idx_relu_sum(*cuda_ctx, args); return count - 1; }
    }

    if ((fuse_mask0 & (1u << 6)) && (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        ggml_cuda_hc_mix_args args;
        const int count=ggml_cuda_hc_mix_closed(cgraph,i,args);
        if (count>0) {
            ggml_cuda_op_hc_mix_reduce(*cuda_ctx,args);
            return count-1;
        }
    }

    if ((fuse_mask0 & (1u << 7)) && (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        ggml_cuda_qsa_expand_args args;
        const int skip = ggml_cuda_match_qsa_expand(cgraph,i,args);
        if (skip) {
            const bool alias_ok = ggml_cuda_qsa_expand_alias_ok(args);
            if (alias_ok) {
                ggml_cuda_op_qsa_expand(*cuda_ctx,args);
                return skip;
            }
        }
    }

    if ((fuse_mask0 & (1u << 8)) && (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        ggml_cuda_hc_combine_norm_args args;
        const int skip = ggml_cuda_match_hc_combine_norm(
            cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].warp_size, args);
        // ROCmFPX 2026-10-12: at decode/verify widths this fused kernel lowered MTP draft acceptance (3.33 vs 3.53
        // mean accepted length) and decode speed (53.5 vs 56.8 t/s) on Qwen3.8-Flash-Next after the upstream merge,
        // while prefill (>= 512 rows, where its BF16/Q8 side copies pay off) stayed bit-identical. Keep it for
        // prefill-sized batches only (ggml_cuda_hc_combine_rows_ok, shared with the BF16-only marks in graph_optimize).
        const bool rows_ok = skip > 0 && ggml_cuda_hc_combine_rows_ok(args);
        if (skip > 0 && rows_ok && !ggml_cuda_hc_combine_norm_alias_ok(args) && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, args.out_xn)) {
            GGML_ABORT("hc_combine_norm: output %s is marked BF16-only but the fused kernel was refused (buffer aliasing)", args.out_xn->name);
        }
        if (skip > 0 && rows_ok && ggml_cuda_hc_combine_norm_alias_ok(args)) {
            args.out_xn_bf16 = ggml_cuda_mmb_cache_reserve(*cuda_ctx, args.out_xn, (size_t) ggml_nelements(args.out_xn));
            args.store_xn_f32 = !(args.out_xn_bf16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, args.out_xn));
            if (ggml_cuda_mmb_res16()) {   // 16-bit residual stream, in place over each tensor's own buffer
                const ggml_tensor * rin  = args.residual->view_src ? args.residual->view_src : args.residual;
                const ggml_tensor * rout = args.out_res->view_src  ? args.out_res->view_src  : args.out_res;
                const bool in16  = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rin)  && args.residual->view_offs == 0;
                const bool out16 = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rout) && args.out_res->view_offs == 0;
                if (args.out_res->data == args.residual->data && in16 != out16) {
                    GGML_ABORT("hc_combine_norm: in-place residual with mismatched BF16 marks (%s); the graph_optimize "
                               "allocation dependency should have separated them", args.out_res->name);
                }
                const ggml_tensor * rblk = args.block_out->view_src ? args.block_out->view_src : args.block_out;
                args.blk_in_bf16 = (ggml_cuda_mmb_blk16() && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rblk) && args.block_out->view_offs == 0)
                                 ? (const uint16_t *) args.block_out->data : nullptr;
                args.res_in_bf16  = in16  ? (const uint16_t *) args.residual->data : nullptr;
                args.res_out_bf16 = out16 ? (uint16_t *) args.out_res->data : nullptr;
            }
            {   // let a following MMQ projection of xn read a quantized copy written by the fused kernel
                const int64_t K = args.out_xn->ne[0] * args.out_xn->ne[1], T = ggml_nelements(args.out_xn) / K;
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (args.out_res->ne[0] % 512 == 0 && K % QK8_1_MMQ == 0 && T > MMVQ_MAX_BATCH_SIZE) {
                    for (int n = i + skip + 1; n < cgraph->n_nodes; ++n) {
                        const ggml_tensor * mm = cgraph->nodes[n];
                        if (mm->op != GGML_OP_MUL_MAT || !mm->src[1] || mm->src[1]->data != args.out_xn->data) {
                            continue;
                        }
                        if (mm->src[0]->type == GGML_TYPE_Q8_0 && mm->src[1]->ne[0] == K && ggml_nrows(mm->src[1]) == T &&
                                !ggml_cuda_mmb_supported_mm(mm->src[0], mm->src[1], mm) && ggml_cuda_should_use_mmq(mm->src[0]->type, cc, T, 0)) {
                            args.out_xn_q8 = ggml_cuda_q8_mmq_cache_reserve(*cuda_ctx, args.out_xn,
                                (size_t) (T * K / QK8_1_MMQ + 256) * sizeof(block_q8_1_mmq));
                        }
                        break;
                    }
                }
            }
            ggml_cuda_op_hc_combine_norm(*cuda_ctx, args);
            return skip;
        }
    }

    if ((fuse_mask0 & (1u << 9)) && (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        ggml_cuda_get_rows_mean4_match match;
        if (ggml_cuda_match_get_rows_mean4(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1) &&
                    !ggml_cuda_mean4_ranges_overlap(match.src, match.dst) &&
                    !ggml_cuda_mean4_ranges_overlap(match.ids, match.dst)) {
                ggml_cuda_op_get_rows_mean4(*cuda_ctx, match.src, match.ids, match.dst);
                return match.node_count - 1;
            }
        }
    }
    }

    if (fuse_mask & (1u << 1)) {
    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }
    }

    if (fuse_mask & (1u << 2)) {
    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            int count = match.node_count;
            const ggml_tensor * merge = nullptr;
            {   // shared-expert merge: ADD(reduction, ffn_shexp_gated) right after, with the reduction used only there
                const int nadd = i + match.node_count;
                if (ggml_cuda_mmb_blk16() && nadd < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + match.node_count - 1, 1)) {
                    const ggml_tensor * add = cgraph->nodes[nadd];
                    if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                            ggml_are_same_shape(add, match.dst) && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add)) {
                        const ggml_tensor * o = add->src[0] == match.dst ? add->src[1] : (add->src[1] == match.dst ? add->src[0] : nullptr);
                        if (o && o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_are_same_shape(o, match.dst)) {
                            merge = o; match.dst = const_cast<ggml_tensor *>(add); count = match.node_count + 1;
                        }
                    }
                }
            }
            const int output_idx = i + count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, merge);
                return count - 1;
            }
        }
    }
    }

    if (fuse_mask & (1u << 3)) {
    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET || node->op == GGML_OP_GATED_DELTA_NET_REPLAY) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }
    }

    if (fuse_mask & (1u << 4)) {
    ggml_cuda_topk_moe_match topk;
    if (ggml_cuda_match_topk_moe(cgraph, i, topk) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, topk.node_count, topk.out_nodes, 2, true)) {
        ggml_cuda_op_topk_moe(*cuda_ctx, topk.logits, topk.weights, topk.ids, topk.denom, topk.scale, topk.bias, topk.args);
        return topk.node_count - 1;
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }
    }

    if (fuse_mask & (1u << 5)) {
    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }
    }

    if (fuse_mask & (1u << 6)) {
    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (!ggml_cuda_type_has_x_scale(mm_node->src[0]->type) || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (!ggml_cuda_type_has_x_scale(mm_node->src[0]->type) || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            // [TAG_Q8_GLU] Q8_0 gate and up on the F32 activations (RDNA3.0, 1-2 columns)
            if (op == GGML_OP_MUL_MAT &&
                    ggml_cuda_mul_mat_q8_f32_glu_ok(ggml_cuda_info().devices[cuda_ctx->device].cc, up, gate, glu)) {
                ggml_cuda_mul_mat_q8_f32_glu(*cuda_ctx, up, gate, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmb_supported_glu(gate->src[0], up->src[0], src1, ids, glu)) {
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, /*all_columns =*/ ggml_cuda_mmvq_fuse_verify_glu())) {
                const bool dq_default = GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc);
                if (ggml_cuda_dq_mmv_enabled(dq_default) && ids == nullptr
                        && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU
                        && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K
                            || (src0->type == GGML_TYPE_Q6_K && ggml_cuda_dq_q6k_enabled(dq_default)))
                        && gate->src[0]->type == src0->type && ggml_are_same_shape(src0, gate->src[0])
                        && src1->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32
                        && src1->ne[1] == 1 && src0->ne[0] % QK_K == 0
                        && ggml_is_contiguous(src0) && ggml_is_contiguous(gate->src[0])
                        && ggml_is_contiguous(src1) && ggml_is_contiguous(glu)
                        && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1) {
                    ggml_cuda_mul_mat_vec_dq_glu(*cuda_ctx, src0, gate->src[0], src1, glu);
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            // ROCmFPX [TAG_MOE_WMMA_SCALE] prompt-sized experts on the WMMA grouped GEMM take the per-expert scale in their
            // epilogue (the same choice as ggml_cuda_mul_mat_id: the few-row MMQ first)
            if (op == GGML_OP_MUL_MAT_ID && !with_bias) {
                const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                if (!ggml_cuda_should_use_mmq_few(src0, src1, ids, cc) && ggml_cuda_moe_wmma_supported(src0, src1, ids, out_node, cc)) {
                    ggml_cuda_mul_mat_id_moe_wmma(*cuda_ctx, src0, src1, ids, out_node, scale);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            // ROCmFPX [TAG_NVFP4_SCALE_FUSION] the few-column kernel (draft checks) and the WMMA GEMM (prompts) apply the weight
            // scale of a dense NVFP4 matrix themselves; the same choice as in ggml_cuda_mul_mat
            if (op == GGML_OP_MUL_MAT && !with_bias && ggml_cuda_fuses_nvfp4_scale(mm_node)) {
                if (ggml_cuda_nvfp4_is_tiled(src0)) { // [TAG_NVFP4_TILES]
                    ggml_cuda_mul_mat_nvfp4_tiled(*cuda_ctx, src0, src1, out_node, scale);
                    return 1;
                }
                const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                if (ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc)) {
                    ggml_cuda_mul_mat_q_few(*cuda_ctx, src0, src1, nullptr, out_node, scale);
                    return 1;
                }
                if (!ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_mmb_supported_mm(src0, src1, mm_node) &&
                        ggml_cuda_should_use_wmma_gemm(src0, src1, out_node, cc)) {
                    ggml_cuda_mul_mat_wmma_gemm(*cuda_ctx, src0, src1, out_node, scale);
                    return 1;
                }
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // ROCmFPX [TAG_REL_TABLE_SUB] a small-K F32 product minus one value per row of src1 (Inkling's relative-bias table
    // minus the per-query sink logit). The model computes the sink first, so the sink's RESHAPE sits between the two:
    // that view of a tensor outside the subgraph cannot be part of it, the check covers the product and the SUB, and the
    // RESHAPE (no work in this backend) is stepped over with them.
    for (const bool with_reshape : { true, false }) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i]->src[0]->type != GGML_TYPE_F32) {
            break;
        }
        const int     n_ops  = with_reshape ? 3 : 2;
        const int     idxs[] = { i, i + n_ops - 1 };
        const ggml_op ops[]  = { GGML_OP_MUL_MAT, GGML_OP_SUB };
        const int     outs[] = { i + n_ops - 1 };
        if (i + n_ops > cgraph->n_nodes || (with_reshape && cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE) ||
                !ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, outs, 1)) {
            continue;
        }
        ggml_tensor * mm  = cgraph->nodes[i];
        ggml_tensor * sub = cgraph->nodes[i + n_ops - 1];
        if (sub->src[0] != mm || (with_reshape && sub->src[1] != cgraph->nodes[i + 1])) {
            continue;
        }
        if (ggml_cuda_mul_mat_f32_smallk_sub(*cuda_ctx, mm->src[0], mm->src[1], sub->src[1], sub)) {
            return n_ops - 1;
        }
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        // the kernel reads a bias at the destination's column stride
        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, /*all_columns =*/ ggml_are_same_stride(bias_tensor, bias_node))) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }
    }

    // ROCmFPX [TAG_Q8_GROUP] after every other fusion (a product with a fused GLU or bias keeps that): a run of small
    // Q8_0 products, put next to each other by graph_optimize, in one launch
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_fused = ggml_cuda_try_q8_group(*cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused;
        }
        // [TAG_F32_PAIR] an F32 product and the small one graph_optimize put behind it (the router and the shared-expert gate)
        if (ggml_cuda_try_f32_pair(*cuda_ctx, cgraph, i)) {
            return 1;
        }
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
    // TODO: consolidate fusion paths in graph_optimize and graph_compute
    ggml_cuda_set_device(cuda_ctx->device);
    // [TAG_GDN_PROLOGUE] first, so the passes below see the final order
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    // [RDNA-FAST] [TAG_MMID_SCALE_DEP] an expert product with its per-expert scale (MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS,
    // MUL) runs as one kernel that writes the MUL: the product's activations and ids stay allocated until the MUL is, or
    // the MUL may take the place of the activations the kernel still reads (freed after the product) and the fusion falls
    // back to four launches (Inkling's down products: about half of the layers). RX 7900 XT, Inkling 2 Mini NVFP4
    // (2026-12-03, window d11): one-token decode 82.8 -> 83.5 t/s, the same answers
    for (int i = 0; i + 4 < cgraph->n_nodes; ++i) {
        ggml_tensor * mm = cgraph->nodes[i];
        if (mm->op != GGML_OP_MUL_MAT_ID || cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 2]->op != GGML_OP_REPEAT ||
            cgraph->nodes[i + 3]->op != GGML_OP_GET_ROWS || cgraph->nodes[i + 4]->op != GGML_OP_MUL ||
            !ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[i + 4], mm)) {
            continue;
        }
        for (ggml_tensor * src : { mm->src[1], mm->src[2] }) {
            params->add_alloc_dep(params->user_data, src->view_src ? src->view_src : src, cgraph->nodes[i + 4]);
        }
        i += 4;
    }
{   // HC16 step 2: mark HC normalized-stream (xn) and gate tensors whose consumers all read the BF16 copies
    static const int hc16 = 2;
    if (hc16 >= 2 && !ggml_cuda_mmb_hc_float_weights(*cuda_ctx) && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_hc_combine_norm_args ca;
            const int skip = ggml_cuda_match_hc_combine_norm(cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].warp_size, ca);
            if (skip <= 0) continue;   // structure only: data pointers are not assigned yet inside graph_optimize (alias check would always fail)
            const ggml_tensor * xn = ca.out_xn;
            if (!ggml_cuda_hc_combine_rows_ok(ca)) continue;   // the mark is only honoured when the fused kernel runs
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, xn)) continue;
                ++nread;
                if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                    ggml_cuda_mmb_supported_mm(t->src[0], t->src[1], t)) continue;
                if (t->op == GGML_OP_MUL && n >= 1) { ggml_cuda_hc_mix_args ma; if (ggml_cuda_hc_mix_closed(cgraph, n - 1, ma) > 0 && (ma.xn == t->src[0] || ma.xn == t->src[1]) && (ma.xn == xn || ma.xn->view_src == xn) &&
                    ma.gate && ma.gate->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_supported_mm(ma.gate->src[0], ma.gate->src[1], ma.gate)) continue; }
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                ok = false;
            }
            if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, xn);
        }
        if (ggml_cuda_mmb_blk16()) {   // block_out (attention out-proj / MoE merge) is read only by the fused combine
            const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            std::vector<const ggml_tensor *> blks;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_hc_combine_norm_args ca;
                if (ggml_cuda_match_hc_combine_norm(cgraph, i, ws, ca) > 0 && ggml_cuda_hc_combine_rows_ok(ca))
                    blks.push_back(ca.block_out->view_src ? ca.block_out->view_src : ca.block_out);
            }
            for (const ggml_tensor * b : blks) {
                if (ggml_nrows(b) < 512 || b->ne[0] % 8 != 0) continue;
                // only mark when the producer is one that honours a BF16 mark
                bool producer_ok = false;
                if (b->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_supported_mm(b->src[0], b->src[1], b)) producer_ok = true;
                if (!producer_ok) {
                    for (int k = 0; k < cgraph->n_nodes && !producer_ok; ++k) {
                        ggml_cuda_moe_weighted_reduction_match mm;
                        if (cgraph->nodes[k]->op != GGML_OP_MUL) continue;
                        if (!ggml_cuda_match_moe_weighted_reduction(cgraph, k, mm)) continue;
                        if (mm.dst == b) producer_ok = true;                                  // reduction writes it
                        else if (k + mm.node_count < cgraph->n_nodes &&
                                 cgraph->nodes[k + mm.node_count] == b && b->op == GGML_OP_ADD &&
                                 ggml_node_has_n_uses(cgraph, k + mm.node_count - 1, 1) &&
                                 (b->src[0] == mm.dst || b->src[1] == mm.dst)) producer_ok = true;
                    }
                }
                if (!producer_ok) { continue; }
                int bi = -1;
                for (int k = 0; k < cgraph->n_nodes; ++k) if (cgraph->nodes[k] == b) { bi = k; break; }
                if (bi < 0) continue;
                bool ok = true; int nread = 0;
                for (int n = bi + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (!reads(t, b)) continue;
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_REPEAT) continue;
                    if (t->op == GGML_OP_MUL || t->op == GGML_OP_ADD) continue;
                    ok = false;
                }
                if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, b);
            }
        }

        if (ggml_cuda_mmb_res16()) {   // residual stream: the only readers are the fused norm and the next combine
            const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> comb;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_hc_combine_norm_args ca;
                if (ggml_cuda_match_hc_combine_norm(cgraph, i, ws, ca) > 0 && ggml_cuda_hc_combine_rows_ok(ca)) comb.emplace_back(ca.residual, ca.out_res);
            }
            for (const auto & c : comb) {
                const ggml_tensor * r = c.second;
                if (ggml_nrows(r) < 512) continue;
                int ri = -1;
                for (int k = 0; k < cgraph->n_nodes; ++k) if (cgraph->nodes[k] == r) { ri = k; break; }
                if (ri < 0) continue;
                bool ok = true; int nread = 0;
                for (int n = ri + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (!reads(t, r)) continue;
                    ++nread;
                    if (t->op == GGML_OP_RMS_NORM) continue;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    bool next_combine = false;
                    for (const auto & d : comb) {
                        const ggml_tensor * dr = d.first->view_src ? d.first->view_src : d.first;
                        if (dr == r && d.second == t) { next_combine = true; break; }
                    }
                    if (next_combine) continue;
                    ok = false;
                }
                if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, r);
            }
        }

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_hc_mix_args ma;
            if (ggml_cuda_hc_mix_closed(cgraph, i, ma) <= 0 || !ma.dst) continue;
            const ggml_tensor * d = ma.dst;
            if (ggml_nrows(d) < 512) continue;
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, d)) continue;
                ++nread;
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                    ggml_cuda_mmb_supported_mm(t->src[0], t->src[1], t)) continue;
                ok = false;
            }
            if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
        }

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            if (t->op != GGML_OP_MUL_MAT || t->src[0]->ne[0] != 320 || t->src[0]->ne[1] != 10240 || !ggml_cuda_mmb_supported_mm(t->src[0], t->src[1], t)) continue;
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * u = cgraph->nodes[n];
                if (!reads(u, t)) continue;
                ++nread;
                if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID) { ggml_cuda_hc_mix_args ma; if (ggml_cuda_hc_mix_closed(cgraph, n, ma) > 0 && ma.gate == t) continue; }
                ok = false;
            }
            if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, t);
        }
    }
}

if (ggml_cuda_mmb_down16()) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) continue;
        const ggml_tensor * ex = match.experts;
        int xi = -1;
        for (int k = 0; k < i; ++k) { if (cgraph->nodes[k] == ex) { xi = k; break; } }
        if (xi < 0 || ex->op != GGML_OP_MUL_MAT_ID || ex->type != GGML_TYPE_F32) continue;
        if (!ggml_cuda_mmb_supported_mmid(ex->src[0], ex->src[1], ex->src[2], const_cast<ggml_tensor *>(ex))) continue;
        // Other formats retain F32 expert outputs for the weighted reduction.
        if (ex->src[0]->type != GGML_TYPE_IQ4_NL) continue;
        if (!ggml_node_has_n_uses(cgraph, xi, 1)) continue;
        if (ex->ne[0] % 8 != 0 || ggml_nrows(ex) < 512) continue;
        ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, ex);
    }
}

{
    auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * glu = cgraph->nodes[i];
        if (glu->op != GGML_OP_GLU || !glu->src[0] || !glu->src[1] || glu->src[0]->op != GGML_OP_MUL_MAT_ID) continue;
        if (!ggml_cuda_mmb_supported_glu(glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu)) continue;
        for (const auto * input : {glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2]}) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(input), const_cast<ggml_tensor *>(glu));
        }
        bool ok = true; int nread = 0;
        for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
            const ggml_tensor * t = cgraph->nodes[n];
            if (!reads(t, glu)) continue;
            ++nread;
            if (t->op == GGML_OP_MUL_MAT_ID && t->src[1] == glu && ggml_cuda_mmb_supported_mmid(t->src[0], t->src[1], t->src[2], t)) continue;
            ok = false;
        }
        if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, glu);
    }
}

if (ggml_cuda_mmb_res16()) {   // 16-bit residual stream: force producer and consumer onto different buffers
    const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_hc_combine_norm_args ca;
        if (ggml_cuda_match_hc_combine_norm(cgraph, i, ws, ca) <= 0) continue;
        ggml_tensor * rr = const_cast<ggml_tensor *>(ca.residual->view_src ? ca.residual->view_src : ca.residual);
        params->add_alloc_dep(params->user_data, rr, ca.out_res);
        params->add_alloc_dep(params->user_data, rr, ca.out_xn);
    }
}

{
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_UNARY) continue;
        ggml_cuda_idx_relu_sum_args ia;
        if (ggml_cuda_match_idx_relu_sum(cgraph, i, ia) > 0 && ia.score && ia.dst) {
            ggml_tensor * root = ia.score->view_src ? ia.score->view_src : const_cast<ggml_tensor *>(ia.score);
            params->add_alloc_dep(params->user_data, root, ia.dst);
        }
    }
}

{
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) continue;
        ggml_cuda_norm_gated_match nm;
        const int sk = ggml_cuda_norm_gated_match_at(cgraph, i, nm);
        if (sk > 0 && nm.pre >= 0) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(nm.x), nm.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(nm.w), nm.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(nm.z->view_src ? nm.z->view_src : nm.z), nm.dst);
        }
    }
}


    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                for (const ggml_tensor * mm : { gate, up }) {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (mm->src[j]) {
                            params->add_alloc_dep(params->user_data, mm->src[j], glu);
                        }
                    }
                }
                i += 2;
                continue;
            }
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            ggml_cuda_hc_mix_args args;
            const int count=ggml_cuda_hc_mix_closed(cgraph,i,args);
            if (count>0) {
                params->add_alloc_dep(params->user_data,const_cast<ggml_tensor *>(args.xn),args.dst);
                params->add_alloc_dep(params->user_data,const_cast<ggml_tensor *>(args.gate),args.dst);
                if (args.gate->op == GGML_OP_MUL_MAT && ggml_is_quantized(args.gate->src[0]->type) && ggml_cuda_mmb_supported_mm(args.gate->src[0], args.gate->src[1], args.gate)) {
                    params->add_alloc_dep(params->user_data, args.gate->src[0], args.dst);
                    params->add_alloc_dep(params->user_data, args.gate->src[1], args.dst);
                }
                i+=count-1;
                continue;
            }
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            ggml_cuda_qsa_expand_args args;
            const int skip = ggml_cuda_match_qsa_expand(cgraph,i,args);
            if (skip) {
                for (const auto * input : {args.blocks,args.scores,args.cells,args.tail,
                        (const ggml_tensor *)args.cast_blocks,(const ggml_tensor *)args.cast_cells,(const ggml_tensor *)args.expanded}) {
                    params->add_alloc_dep(params->user_data,const_cast<ggml_tensor *>(input),args.output);
                }
                i += skip;
                continue;
            }
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            ggml_cuda_hc_combine_norm_args args;
            const int skip = ggml_cuda_match_hc_combine_norm(
                cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].warp_size, args);
            if (skip > 0) {
                // keep xn off the residual's buffer in every mode (see ggml_cuda_hc_combine_norm_alias_ok)
                ggml_tensor * rr = const_cast<ggml_tensor *>(args.residual->view_src ? args.residual->view_src : args.residual);
                params->add_alloc_dep(params->user_data, rr, args.out_xn);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(args.block_out), args.out_xn);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(args.inject), args.out_xn);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(args.block_out), args.out_res);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(args.inject), args.out_res);
                params->add_alloc_dep(params->user_data, args.out_res, args.out_xn);
                i += skip;
                continue;
            }
        }

        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            ggml_cuda_get_rows_mean4_match pool;
            if (ggml_cuda_match_get_rows_mean4(cgraph, i, pool)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.src), pool.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.ids), pool.dst);
                i += pool.node_count - 1;
                continue;
            }
        }
        ggml_cuda_topk_moe_match topk;
        if (ggml_cuda_match_topk_moe(cgraph, i, topk)) {
            // graph_optimize must register the same alloc deps for every ubatch size: only the > TOPK_MOE_ROWS_PER_BLOCK
            // kernel needs logits kept alive, but gating the dep on the row count made a 1-token graph and a 16-token graph
            // allocate differently, so the scheduler re-reserved on every switch between them (test-recurrent-state-rollback
            // aborts under GGML_SCHED_DEBUG_REALLOC=1 on qwen35moe). The dep only keeps a [n_expert, n_tokens] f32 tensor
            // alive a little longer.
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(topk.logits), topk.ids);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(topk.logits), topk.weights);
            if (topk.bias != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(topk.bias), topk.ids);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(topk.bias), topk.weights);
            }
            i += topk.node_count - 1;
            continue;
        }
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT) {
            ggml_cuda_ple_conv_match pm;
            if (ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pm.x), pm.out);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pm.state), pm.out);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pm.w), pm.out);
                continue;
            }
            ggml_cuda_gdn_conv_match gm;
            if (ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
                // the kernel reads them at the SSM_CONV and writes the SILU output
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(gm.x), gm.conv_out);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(gm.state), gm.conv_out);
            }
            continue;
        }
        if (cgraph->nodes[i]->op != GGML_OP_MUL) {
            continue;
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            continue;
        }

        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
        if (match.expert_scale != nullptr) {
            params->add_alloc_dep(
                params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
        }
        i += match.node_count - 1;
    }
}
