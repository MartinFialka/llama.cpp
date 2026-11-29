#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

template <typename T, bool POST_MUL>
kernel void kernel_mul_l2_norm_impl(
        constant ggml_metal_kargs_mul_l2_norm & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    device const T * x = (device const T *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const T * w = (device const T *) (src1 + (i03%args.ne13)*args.nb13 + (i02%args.ne12)*args.nb12 + (i01%args.ne11)*args.nb11);
    device       T * y = (device       T *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;
    T v0 = T(0.0f);
    if (args.ne00 <= ntg.x) {
        if (tpitg.x < args.ne00) {
            v0 = x[tpitg.x] * w[tpitg.x];
            sumf = dot(v0, v0);
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            const T v = x[i00] * w[i00];
            sumf += dot(v, v);
        }
    }
    sumf = simd_sum(sumf);

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shmem_f32[tiisg] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            shmem_f32[sgitg] = sumf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sumf = simd_sum(shmem_f32[tiisg]);
    }

    float scale = 1.0f / max(sqrt(sumf), args.eps);
    device const T * p = nullptr;
    if (POST_MUL) {
        device const char * p_row = src2 + (i03%args.ne23)*args.nb23 + (i02%args.ne22)*args.nb22 + (i01%args.ne21)*args.nb21;
        if (args.ne20 == 1) {
            scale *= *((device const float *) p_row);
        } else {
            p = (device const T *) p_row;
        }
    }

    if (args.ne00 <= ntg.x) {
        if (tpitg.x < args.ne00) {
            y[tpitg.x] = (POST_MUL && args.ne20 != 1) ? (v0 * scale) * p[tpitg.x] : v0 * scale;
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            const T v = (x[i00] * w[i00]) * scale;
            y[i00] = (POST_MUL && args.ne20 != 1) ? v * p[i00] : v;
        }
    }
}

typedef decltype(kernel_mul_l2_norm_impl<float, false>) kernel_mul_l2_norm_t;

template [[host_name("kernel_mul_l2_norm_f32")]]       kernel kernel_mul_l2_norm_t kernel_mul_l2_norm_impl<float,  false>;
template [[host_name("kernel_mul_l2_norm_f32_4")]]     kernel kernel_mul_l2_norm_t kernel_mul_l2_norm_impl<float4, false>;
template [[host_name("kernel_mul_l2_norm_mul_f32")]]   kernel kernel_mul_l2_norm_t kernel_mul_l2_norm_impl<float,  true>;
template [[host_name("kernel_mul_l2_norm_mul_f32_4")]] kernel kernel_mul_l2_norm_t kernel_mul_l2_norm_impl<float4, true>;

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}

// attention over depth, one threadgroup of 8 simdgroups per token: the squares of cur and the dots of every row with every
// query in one pass, then the softmax per query and the mix in a second pass. rows: [states..., rms_norm(cur)]
constant short FC_depth_mix_nq    [[function_constant(FC_DEPTH_MIX + 0)]];
constant short FC_depth_mix_nb    [[function_constant(FC_DEPTH_MIX + 1)]];
constant bool  FC_depth_mix_norm  [[function_constant(FC_DEPTH_MIX + 2)]];
constant bool  FC_depth_mix_mul_w [[function_constant(FC_DEPTH_MIX + 3)]];

#define DM_NQ   FC_depth_mix_nq
#define DM_NB   FC_depth_mix_nb
#define DM_NACC (1 + DM_NQ*(DM_NB + 1))

kernel void kernel_depth_mix_f32(
        constant ggml_metal_kargs_depth_mix & args,
        device const char * cur,
        device const char * query,
        device const char * states,
        device       char * dst,
        device       char * dst_norm,
        device const char * mul_w,
        threadgroup float * shmem [[threadgroup(0)]],
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const int n4 = args.ne0/4;

    device const float4 * x = (device const float4 *) (cur + tgpig*args.nb_cur);
    device const char   * s = states + tgpig*args.nbs2;

    // acc[0]: |x|^2, acc[1 + q]: <x, q>, acc[1 + DM_NQ*(1 + b) + q]: <states_b, q>
    float acc[1 + 4*9];
    for (short k = 0; k < DM_NACC; ++k) {
        acc[k] = 0.0f;
    }

    for (int i = tpitg; i < n4; i += ntg) {
        float4 qv[4];
        for (short q = 0; q < DM_NQ; ++q) {
            qv[q] = ((device const float4 *) (query + q*args.nb_q))[i];
        }
        const float4 xv = x[i];
        acc[0] += dot(xv, xv);
        for (short q = 0; q < DM_NQ; ++q) {
            acc[1 + q] += dot(xv, qv[q]);
        }
        for (short b = 0; b < DM_NB; ++b) {
            const float4 sv = ((device const float4 *) (s + b*args.nbs1))[i];
            for (short q = 0; q < DM_NQ; ++q) {
                acc[1 + DM_NQ*(1 + b) + q] += dot(sv, qv[q]);
            }
        }
    }

    for (short k = 0; k < DM_NACC; ++k) {
        acc[k] = simd_sum(acc[k]);
    }
    if (tiisg == 0) {
        for (short k = 0; k < DM_NACC; ++k) {
            shmem[sgitg*DM_NACC + k] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short n_sg = (ntg + 31)/32;
    if (tpitg < DM_NACC) {
        float v = 0.0f;
        for (short g = 0; g < n_sg; ++g) {
            v += shmem[g*DM_NACC + tpitg];
        }
        shmem[8*DM_NACC + tpitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short k = 0; k < DM_NACC; ++k) {
        acc[k] = shmem[8*DM_NACC + k];
    }

    const float r = 1.0f/sqrt(acc[0]/args.ne0 + args.eps);

    // softmax weights per query: p[q][b] for the states, p[q][DM_NB] for cur
    float p[4][9];
    for (short q = 0; q < DM_NQ; ++q) {
        const float sc = acc[1 + q]*r*args.scale;
        float m = sc;
        for (short b = 0; b < DM_NB; ++b) {
            m = max(m, acc[1 + DM_NQ*(1 + b) + q]*args.scale);
        }
        float sum = exp(sc - m);
        p[q][DM_NB] = sum;
        for (short b = 0; b < DM_NB; ++b) {
            p[q][b] = exp(acc[1 + DM_NQ*(1 + b) + q]*args.scale - m);
            sum += p[q][b];
        }
        const float inv = 1.0f/sum;
        for (short b = 0; b <= DM_NB; ++b) {
            p[q][b] *= inv;
        }
    }

    float sum_sq[4];
    if (FC_depth_mix_norm) {
        for (short q = 0; q < DM_NQ; ++q) {
            sum_sq[q] = 0.0f;
        }
    }

    for (int i = tpitg; i < n4; i += ntg) {
        const float4 xn = x[i]*r;
        float4 sv[8];
        for (short b = 0; b < DM_NB; ++b) {
            sv[b] = ((device const float4 *) (s + b*args.nbs1))[i];
        }
        for (short q = 0; q < DM_NQ; ++q) {
            float4 o = p[q][DM_NB]*xn;
            for (short b = 0; b < DM_NB; ++b) {
                o += p[q][b]*sv[b];
            }
            ((device float4 *) (dst + q*args.nb1 + tgpig*args.nb2))[i] = o;
            if (FC_depth_mix_norm) {
                sum_sq[q] += dot(o, o);
            }
        }
    }

    if (FC_depth_mix_norm) {
        for (short q = 0; q < DM_NQ; ++q) {
            sum_sq[q] = simd_sum(sum_sq[q]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (short q = 0; q < DM_NQ; ++q) {
                shmem[sgitg*DM_NQ + q] = sum_sq[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tpitg < DM_NQ) {
            float v = 0.0f;
            for (short g = 0; g < n_sg; ++g) {
                v += shmem[g*DM_NQ + tpitg];
            }
            shmem[8*DM_NQ + tpitg] = 1.0f/sqrt(v/args.ne0 + args.eps_norm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rn[4];
        for (short q = 0; q < DM_NQ; ++q) {
            rn[q] = shmem[8*DM_NQ + q];
        }

        for (int i = tpitg; i < n4; i += ntg) {
            const float4 mw = FC_depth_mix_mul_w ? ((device const float4 *) mul_w)[i] : float4(1.0f);
            for (short q = 0; q < args.n_q_norm; ++q) {
                const float4 o  = ((device const float4 *) (dst + q*args.nb1 + tgpig*args.nb2))[i];
                const float4 yn = o*rn[q];
                ((device float4 *) (dst_norm + q*args.nbn1 + tgpig*args.nbn2))[i] = FC_depth_mix_mul_w ? yn*mw : yn;
            }
        }
    }
}

// gated loop update, normalized (GGML_OP_LOOP_GATE): one threadgroup per row, y recomputed for the store
kernel void kernel_loop_gate_f32(
        constant ggml_metal_kargs_loop_gate & args,
        device const char * fg,
        device const char * x,
        device const char * m,
        device const char * w,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint2  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort2  ntg2[[threads_per_threadgroup]]) {
    const ushort ntg = ntg2.x;
    const int t  = tgpig.x;
    const int b  = tgpig.y;
    const int n4 = args.E/4;

    device const float4 * f  = (device const float4 *) (fg + t*args.nbf1 + b*args.nbf2);
    device const float4 * g  = f + n4;
    device const float4 * xr = (device const float4 *) (x  + t*args.nbx1 + (args.bx ? 0 : b)*args.nbx2);
    device const float4 * mr = (device const float4 *) (m  + t*args.nbm1 + b*args.nbm2);
    device const float4 * wr = (device const float4 *) (w) + (args.bw ? 0 : b)*n4;
    device       float4 * y  = (device       float4 *) (dst + t*args.nb1 + b*args.nb2);

    if (sgitg == 0) {
        shmem[tiisg] = 0.0f;
    }

    float sumf = 0.0f;
    for (int i = tpitg; i < n4; i += ntg) {
        const float4 xv = xr[i];
        const float4 v  = (xv - precise::tanh(f[i])*xv) + precise::tanh(g[i])*mr[i];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem[tiisg]);

    const float scale = 1.0f/sqrt(sumf/args.E + args.eps);

    for (int i = tpitg; i < n4; i += ntg) {
        const float4 xv = xr[i];
        const float4 v  = (xv - precise::tanh(f[i])*xv) + precise::tanh(g[i])*mr[i];
        y[i] = (v*scale)*wr[i];
    }
}

// GGML_OP_LOOP_GATE without the norm: one float4 per thread
kernel void kernel_loop_gate_nonorm_f32(
        constant ggml_metal_kargs_loop_gate & args,
        device const char * fg,
        device const char * x,
        device const char * m,
        device const char * w,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i  = tgpig.x*ntg.x + tpitg.x;
    const int t  = tgpig.y;
    const int b  = tgpig.z;
    const int n4 = args.E/4;
    if (i >= n4) {
        return;
    }

    device const float4 * f  = (device const float4 *) (fg + t*args.nbf1 + b*args.nbf2);
    device const float4 * xr = (device const float4 *) (x  + t*args.nbx1 + (args.bx ? 0 : b)*args.nbx2);
    device const float4 * mr = (device const float4 *) (m  + t*args.nbm1 + b*args.nbm2);
    device       float4 * y  = (device       float4 *) (dst + t*args.nb1 + b*args.nb2);

    const float4 xv = xr[i];
    y[i] = (xv - precise::tanh(f[i])*xv) + precise::tanh(f[i + n4])*mr[i];
}

// fused MUL_MAT(ctrl_fg, gate) + LOOP_GATE (nonorm): channel-parallel, 8 threads per channel
kernel void kernel_ctrl_fg_loop_gate_f32(
        constant ggml_metal_kargs_ctrl_fg_loop_gate & args,
        device const char * W,
        device const char * gate,
        device const char * x,
        device const char * m,
        device       char * dst,
        threadgroup float4 * s_gate [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]]) {
    const ushort ntg = ntg3.x;
    const int t  = tgpig.y;
    const int b  = tgpig.z;
    const int bw = b / args.r2;
    const int r4 = args.R / 4;

    device const float4 * gv = (device const float4 *) (gate + t*args.nbg1 + b*args.nbg2);
    for (int k = tpitg; k < r4; k += ntg) {
        s_gate[k] = gv[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort lane     = tiisg & 7;
    const ushort ch_in_sg = tiisg >> 3;
    const int c = (int) tgpig.x*16 + (int) sgitg*4 + (int) ch_in_sg;
    if (c >= args.E) {
        return;
    }

    device const char   * wb = W + bw*args.nbw2;
    device const float4 * wf = (device const float4 *) (wb + c*args.nbw1);
    device const float4 * wg = (device const float4 *) (wb + (c + args.E)*args.nbw1);

    float sf = 0.0f;
    float sg = 0.0f;
    for (int k = lane; k < r4; k += 8) {
        const float4 g4 = s_gate[k];
        sf += dot(wf[k], g4);
        sg += dot(wg[k], g4);
    }

    sf += simd_shuffle_xor(sf, 4);
    sf += simd_shuffle_xor(sf, 2);
    sf += simd_shuffle_xor(sf, 1);

    sg += simd_shuffle_xor(sg, 4);
    sg += simd_shuffle_xor(sg, 2);
    sg += simd_shuffle_xor(sg, 1);

    if (lane == 0) {
        const float xv = ((device const float *) (x + t*args.nbx1 + (args.bx ? 0 : b)*args.nbx2))[c];
        const float mv = ((device const float *) (m + t*args.nbm1 + b*args.nbm2))[c];
        ((device float *) (dst + t*args.nb1 + b*args.nb2))[c] = (xv - precise::tanh(sf)*xv) + precise::tanh(sg)*mv;
    }
}

// fused (optional REPEAT) + CONCAT(a, b, dim=0) + MUL_MAT(W, cat): one threadgroup per output row
kernel void kernel_concat_mul_mv_f32(
        constant ggml_metal_kargs_concat_mul_mv & args,
        device const char * W,
        device const char * a,
        device const char * b,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg3[[threads_per_threadgroup]]) {
    const ushort ntg = ntg3.x;
    const int r  = tgpig.x;
    const int t  = tgpig.y;
    const int bi = tgpig.z;
    const int bw = bi / args.r2;

    const int ea4 = args.Ea / 4;
    const int eb4 = args.Eb / 4;

    device const float4 * wr = (device const float4 *) (W + bw*args.nbw2 + r*args.nbw1);
    device const float4 * ar = (device const float4 *) (a + t*args.nba1 + (args.ba ? 0 : bi)*args.nba2);
    device const float4 * br = (device const float4 *) (b + t*args.nbb1 + bi*args.nbb2);

    float sumf = 0.0f;
    for (int i = tpitg; i < ea4; i += ntg) {
        sumf += dot(wr[i], ar[i]);
    }
    for (int i = tpitg; i < eb4; i += ntg) {
        sumf += dot(wr[ea4 + i], br[i]);
    }

    sumf = simd_sum(sumf);

    if (sgitg == 0) {
        shmem[tiisg] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        sumf = simd_sum(shmem[tiisg]);
        if (tiisg == 0) {
            ((device float *) (dst + t*args.nb1 + bi*args.nb2))[r] = sumf;
        }
    }
}
