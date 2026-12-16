// Channel-Pinned 14-Symbol Batched LDS-GEMM VAMP & MMSE Kernels (N <= 64).
//
// Key throughput breakthrough for OFDM MIMO slots:
//   - ONE workgroup per channel loads V (N x N, <= 16 KB) into on-chip LDS ONCE
//     and processes tiles of 7 OFDM symbols simultaneously (2 tiles = 14-symbol 5G slot).
//   - Every read of V[i, k] from LDS is reused across 7 scalar register accumulators
//     (acc0..acc6 -> 7x arithmetic intensity, ZERO global VRAM reads during VAMP,
//     ZERO dynamic-indexed local arrays!).
//   - Unlocks hundreds of Mbps to 1+ Gbps decoded throughput on AMD RDNA 4 / Vulkan.

struct SlotParams {
    m: u32,
    n: u32,
    num_channels: u32,
    syms_per_channel: u32,
    constellation_id: u32, // 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM, 4=256QAM
    max_iters: u32,
    sigma_w2: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: SlotParams;
@group(0) @binding(1) var<storage, read> v_mats: array<f32>;        // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> lam_vecs: array<f32>;      // [num_ch, n]
@group(0) @binding(3) var<storage, read> b_vecs: array<f32>;        // [num_ch * syms_per_ch, n]
@group(0) @binding(4) var<storage, read_write> out_bits: array<u32>; // [total_bits]
@group(0) @binding(5) var<storage, read_write> out_llrs: array<f32>; // [total_bits]

// ~27.3 KB total LDS (stride 65 on s_v eliminates all 32-way LDS bank conflicts!)
var<workgroup> s_v: array<f32, 4160>;      // 64 * 65 = 16.6 KB: channel eigenbasis V pinned in LDS!
var<workgroup> s_lam: array<f32, 64>;      // 256 B
var<workgroup> s_bproj: array<f32, 448>;   // 7 * 64 = 1.75 KB
var<workgroup> s_r2: array<f32, 448>;      // 7 * 64 = 1.75 KB
var<workgroup> s_r1: array<f32, 448>;      // 7 * 64 = 1.75 KB
var<workgroup> s_best_r1: array<f32, 448>; // 7 * 64 = 1.75 KB: best-objective decoupled iterate
var<workgroup> s_buf: array<f32, 448>;     // 7 * 64 = 1.75 KB (reused for tmp / x1 / x_hard)
var<workgroup> s_red: array<f32, 448>;     // 7 * 64 = 1.75 KB (parallel reductions for all 7 syms)

var<workgroup> s_g1: array<f32, 7>;
var<workgroup> s_g2: array<f32, 7>;
var<workgroup> s_b2: array<f32, 7>;
var<workgroup> s_best_g1: array<f32, 7>;
var<workgroup> s_best_q: array<f32, 7>;
var<workgroup> s_imp: array<u32, 7>;
var<workgroup> s_done: array<u32, 7>;
var<workgroup> s_all_done: u32;
var<workgroup> s_cond: f32;

fn pam_size(cid: u32) -> u32 {
    if (cid <= 1u) { return 2u; }
    if (cid == 2u) { return 4u; }
    if (cid == 3u) { return 8u; }
    return 16u;
}

fn bits_per_real(cid: u32) -> u32 {
    if (cid <= 1u) { return 1u; }
    if (cid == 2u) { return 2u; }
    if (cid == 3u) { return 3u; }
    return 4u;
}

fn pam_sym(cid: u32, idx: u32) -> f32 {
    if (cid <= 1u) { return select(1.0, -1.0, idx == 0u); }
    if (cid == 2u) { return (-3.0 + 2.0 * f32(idx)) * 0.4472135955; }
    if (cid == 3u) { return (-7.0 + 2.0 * f32(idx)) * 0.2182178902; }
    return (-15.0 + 2.0 * f32(idx)) * 0.1084652289;
}

fn pam_dmin2(cid: u32) -> f32 {
    if (cid <= 1u) { return 4.0; }
    if (cid == 2u) { return 0.8; }
    if (cid == 3u) { return 0.19047619; }
    return 0.04705882;
}

fn gray_code(cid: u32, idx: u32) -> u32 {
    if (cid <= 1u) { return idx; }
    return idx ^ (idx >> 1u);
}

// Single-pass shifted PAM posterior mean & variance (2x fewer exp() calls, zero cancellation!)
fn denoise_pam(cid: u32, pam: u32, r1v: f32, g1: f32) -> vec3<f32> {
    var max_lp = -1e30;
    var best_a = 0u;
    let half_g = -0.5 * g1;
    for (var a: u32 = 0u; a < pam; a = a + 1u) {
        let diff = r1v - pam_sym(cid, a);
        let val = half_g * diff * diff;
        if (val > max_lp) {
            max_lp = val;
            best_a = a;
        }
    }
    let sym_best = pam_sym(cid, best_a);
    var w_sum = 0.0;
    var u1_sum = 0.0;
    var u2_sum = 0.0;
    for (var a: u32 = 0u; a < pam; a = a + 1u) {
        let sym_a = pam_sym(cid, a);
        let diff = r1v - sym_a;
        let wa = exp(fma(half_g, diff * diff, -max_lp));
        let u = sym_a - sym_best;
        w_sum = w_sum + wa;
        u1_sum = fma(wa, u, u1_sum);
        u2_sum = fma(wa, u * u, u2_sum);
    }
    let inv_w = 1.0 / max(w_sum, 1e-30);
    let d_mean = u1_sum * inv_w;
    let mean = sym_best + d_mean;
    let v_loc = max(u2_sum * inv_w - d_mean * d_mean, 0.0);
    return vec3<f32>(mean, v_loc, f32(best_a));
}

fn write_sym_llrs(
    out_base: u32,
    j: u32,
    cid: u32,
    pam: u32,
    bpr: u32,
    r1v: f32,
    prec: f32,
) {
    // Hard decision from r1v
    var best_idx = 0u;
    var best_d = 1e30;
    for (var a: u32 = 0u; a < pam; a = a + 1u) {
        let d = abs(r1v - pam_sym(cid, a));
        if (d < best_d) {
            best_d = d;
            best_idx = a;
        }
    }
    let g_hard = gray_code(cid, best_idx);
    for (var b: u32 = 0u; b < bpr; b = b + 1u) {
        let shift = bpr - 1u - b;
        out_bits[out_base + j * bpr + b] = (g_hard >> shift) & 1u;
        var m1 = -1e30;
        var m0 = -1e30;
        for (var a: u32 = 0u; a < pam; a = a + 1u) {
            let diff = r1v - pam_sym(cid, a);
            let val = -0.5 * prec * diff * diff;
            if (((gray_code(cid, a) >> shift) & 1u) == 1u) { m1 = max(m1, val); }
            else { m0 = max(m0, val); }
        }
        if (abs(m1 - m0) > 22.5) {
            out_llrs[out_base + j * bpr + b] = clamp(m1 - m0, -20.0, 20.0);
        } else {
            var s1 = 0.0;
            var s0 = 0.0;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = r1v - pam_sym(cid, a);
                let val = -0.5 * prec * diff * diff;
                if (((gray_code(cid, a) >> shift) & 1u) == 1u) { s1 = s1 + exp(val - m1); }
                else { s0 = s0 + exp(val - m0); }
            }
            out_llrs[out_base + j * bpr + b] = clamp(
                (m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))),
                -20.0,
                20.0,
            );
        }
    }
}

@compute @workgroup_size(64)
fn slot_vamp_detect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let spc = params.syms_per_channel;
    let valid_ch = ch < params.num_channels;
    let v_base = ch * n * n;
    let lam_base = ch * n;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;
    let total_v = n * n;

    // 1. Load V (N x N) and lam (N) into LDS ONCE for the entire OFDM slot!
    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total_v) { break; }
            let r = idx / n;
            let c = idx - r * n;
            s_v[r * 65u + c] = v_mats[v_base + idx];
            idx = idx + 64u;
        }
        if (tid < n) {
            s_lam[tid] = max(lam_vecs[lam_base + tid], 0.0);
        }
    }
    workgroupBarrier();

    // Compute condition number on thread 0
    if (tid == 0u) {
        var lmax = 0.0;
        var lmin = 1e30;
        if (valid_ch) {
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                lmax = max(lmax, s_lam[k]);
                lmin = min(lmin, s_lam[k]);
            }
        }
        s_cond = sqrt(lmax / max(lmin, 1e-6));
    }
    workgroupBarrier();

    let damp = select(0.80, select(0.65, 0.50, s_cond > 30.0), s_cond > 15.0);
    let dmin2 = pam_dmin2(cid);
    let avg_var_floor = 0.01 * dmin2;
    var g_jj = 1.0;
    if (valid_ch && tid < n) {
        var diag_val = 0.0;
        let row_off = tid * 65u;
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            let vjk = s_v[row_off + k];
            diag_val = fma(vjk * vjk, s_lam[k], diag_val);
        }
        g_jj = max(diag_val, 1e-6);
    }
    let oracle_prec_j = gamma_w * g_jj;
    let num_tiles = (spc + 6u) / 7u;

    // 2. Process all OFDM symbols in tiles of 7 (7x register reuse of V!)
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let s0_idx = tile * 7u;
        let tile_cnt = min(7u, spc - s0_idx);

        // Load B tile (tile_cnt x N) into s_buf temporarily, then compute B_proj = V^T @ B
        if (valid_ch && tid < n) {
            for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                let sym = ch * spc + s0_idx + s;
                let bv = select(0.0, b_vecs[sym * n + tid], s < tile_cnt);
                s_buf[s * 64u + tid] = bv;
                s_r2[s * 64u + tid] = 0.0;
                s_r1[s * 64u + tid] = 0.0;
                s_best_r1[s * 64u + tid] = 0.0;
            }
        }
        if (tid < 7u) {
            s_g1[tid] = 1.0;
            s_g2[tid] = 1.0;
            s_best_g1[tid] = 1.0;
            s_best_q[tid] = 1e30;
            s_imp[tid] = 0u;
            s_done[tid] = select(1u, 0u, tid < tile_cnt);
        }
        if (tid == 0u) {
            s_all_done = select(1u, 0u, valid_ch);
        }
        workgroupBarrier();

        // B_proj[s, k] = sum_r V[r, k] * B[s, r]  (7 scalar accumulators -> 7x reuse of V!)
        if (valid_ch && tid < n) {
            var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
            var a4 = 0.0; var a5 = 0.0; var a6 = 0.0;
            for (var r: u32 = 0u; r < n; r = r + 1u) {
                let vrk = s_v[r * 65u + tid];
                a0 = fma(vrk, s_buf[0u * 64u + r], a0);
                a1 = fma(vrk, s_buf[1u * 64u + r], a1);
                a2 = fma(vrk, s_buf[2u * 64u + r], a2);
                a3 = fma(vrk, s_buf[3u * 64u + r], a3);
                a4 = fma(vrk, s_buf[4u * 64u + r], a4);
                a5 = fma(vrk, s_buf[5u * 64u + r], a5);
                a6 = fma(vrk, s_buf[6u * 64u + r], a6);
            }
            s_bproj[0u * 64u + tid] = a0;
            s_bproj[1u * 64u + tid] = a1;
            s_bproj[2u * 64u + tid] = a2;
            s_bproj[3u * 64u + tid] = a3;
            s_bproj[4u * 64u + tid] = a4;
            s_bproj[5u * 64u + tid] = a5;
            s_bproj[6u * 64u + tid] = a6;
        }
        workgroupBarrier();

        // Fused 7-symbol GEMM-VAMP loop (ZERO global memory reads!)
        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
            let tile_active = s_all_done == 0u;
            // Step A1: p2 = V^T @ r2 (7x register reuse of s_v), compute tmp & beta2 contributions
            if (tile_active && tid < n) {
                var p0 = 0.0; var p1 = 0.0; var p2 = 0.0; var p3 = 0.0;
                var p4 = 0.0; var p5 = 0.0; var p6 = 0.0;
                for (var r: u32 = 0u; r < n; r = r + 1u) {
                    let vrk = s_v[r * 65u + tid];
                    p0 = fma(vrk, s_r2[0u * 64u + r], p0);
                    p1 = fma(vrk, s_r2[1u * 64u + r], p1);
                    p2 = fma(vrk, s_r2[2u * 64u + r], p2);
                    p3 = fma(vrk, s_r2[3u * 64u + r], p3);
                    p4 = fma(vrk, s_r2[4u * 64u + r], p4);
                    p5 = fma(vrk, s_r2[5u * 64u + r], p5);
                    p6 = fma(vrk, s_r2[6u * 64u + r], p6);
                }
                let lv = s_lam[tid];
                let gwl = gamma_w * lv;

                let d0 = gwl + s_g2[0]; s_buf[0u * 64u + tid] = gamma_w * (s_bproj[0u * 64u + tid] - lv * p0) / d0; s_red[0u * 64u + tid] = gwl / d0;
                let d1 = gwl + s_g2[1]; s_buf[1u * 64u + tid] = gamma_w * (s_bproj[1u * 64u + tid] - lv * p1) / d1; s_red[1u * 64u + tid] = gwl / d1;
                let d2 = gwl + s_g2[2]; s_buf[2u * 64u + tid] = gamma_w * (s_bproj[2u * 64u + tid] - lv * p2) / d2; s_red[2u * 64u + tid] = gwl / d2;
                let d3 = gwl + s_g2[3]; s_buf[3u * 64u + tid] = gamma_w * (s_bproj[3u * 64u + tid] - lv * p3) / d3; s_red[3u * 64u + tid] = gwl / d3;
                let d4 = gwl + s_g2[4]; s_buf[4u * 64u + tid] = gamma_w * (s_bproj[4u * 64u + tid] - lv * p4) / d4; s_red[4u * 64u + tid] = gwl / d4;
                let d5 = gwl + s_g2[5]; s_buf[5u * 64u + tid] = gamma_w * (s_bproj[5u * 64u + tid] - lv * p5) / d5; s_red[5u * 64u + tid] = gwl / d5;
                let d6 = gwl + s_g2[6]; s_buf[6u * 64u + tid] = gamma_w * (s_bproj[6u * 64u + tid] - lv * p6) / d6; s_red[6u * 64u + tid] = gwl / d6;
            } else {
                for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                    s_red[s * 64u + tid] = 0.0;
                }
            }
            workgroupBarrier();

            // 2-barrier 8-way chunked reduction for all 7 symbols (saves 5 barriers/iter!)
            if (tid < 56u) {
                let sym_i = tid >> 3u;
                let ch_i = tid & 7u;
                let base = sym_i * 64u + ch_i * 8u;
                let ps = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                    + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                s_red[sym_i * 64u + ch_i] = ps;
            }
            workgroupBarrier();

            if (tile_active && tid < 7u) {
                if (s_done[tid] == 0u) {
                    let base = tid * 64u;
                    let tot = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                        + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                    let b2 = clamp(tot / f32(n), 1e-6, 1.0 - 1e-6);
                    s_b2[tid] = b2;
                    let g1_raw = clamp(s_g2[tid] * b2 / (1.0 - b2), 1e-5, 1e6);
                    s_g1[tid] = select(g1_raw, damp * g1_raw + (1.0 - damp) * s_g1[tid], it > 0u);
                }
            }
            workgroupBarrier();

            // Step A2: q = V @ tmp (7x reuse of s_v in registers!)
            var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;
            var q4 = 0.0; var q5 = 0.0; var q6 = 0.0;
            if (tile_active && tid < n) {
                let row_off = tid * 65u;
                for (var k: u32 = 0u; k < n; k = k + 1u) {
                    let vjk = s_v[row_off + k];
                    q0 = fma(vjk, s_buf[0u * 64u + k], q0);
                    q1 = fma(vjk, s_buf[1u * 64u + k], q1);
                    q2 = fma(vjk, s_buf[2u * 64u + k], q2);
                    q3 = fma(vjk, s_buf[3u * 64u + k], q3);
                    q4 = fma(vjk, s_buf[4u * 64u + k], q4);
                    q5 = fma(vjk, s_buf[5u * 64u + k], q5);
                    q6 = fma(vjk, s_buf[6u * 64u + k], q6);
                }
            }
            // CRITICAL BARRIER: ensure every thread finishes reading s_buf before Step B writes x1 into s_buf!
            workgroupBarrier();

            // Step B: r1 -> PAM denoiser (keep hard PAM symbols in registers h0..h6 for eigen-ML check)
            var h0 = 0.0; var h1 = 0.0; var h2 = 0.0; var h3 = 0.0;
            var h4 = 0.0; var h5 = 0.0; var h6 = 0.0;
            if (tile_active && tid < n) {
                if (s_done[0] == 0u) {
                    let r1_raw = s_r2[0u * 64u + tid] + q0 / s_b2[0];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[0u * 64u + tid], it > 0u);
                    s_r1[0u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[0]);
                    s_buf[0u * 64u + tid] = dn.x;
                    s_red[0u * 64u + tid] = dn.y;
                    h0 = pam_sym(cid, u32(dn.z));
                } else { s_red[0u * 64u + tid] = 0.0; }

                if (s_done[1] == 0u) {
                    let r1_raw = s_r2[1u * 64u + tid] + q1 / s_b2[1];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[1u * 64u + tid], it > 0u);
                    s_r1[1u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[1]);
                    s_buf[1u * 64u + tid] = dn.x;
                    s_red[1u * 64u + tid] = dn.y;
                    h1 = pam_sym(cid, u32(dn.z));
                } else { s_red[1u * 64u + tid] = 0.0; }

                if (s_done[2] == 0u) {
                    let r1_raw = s_r2[2u * 64u + tid] + q2 / s_b2[2];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[2u * 64u + tid], it > 0u);
                    s_r1[2u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[2]);
                    s_buf[2u * 64u + tid] = dn.x;
                    s_red[2u * 64u + tid] = dn.y;
                    h2 = pam_sym(cid, u32(dn.z));
                } else { s_red[2u * 64u + tid] = 0.0; }

                if (s_done[3] == 0u) {
                    let r1_raw = s_r2[3u * 64u + tid] + q3 / s_b2[3];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[3u * 64u + tid], it > 0u);
                    s_r1[3u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[3]);
                    s_buf[3u * 64u + tid] = dn.x;
                    s_red[3u * 64u + tid] = dn.y;
                    h3 = pam_sym(cid, u32(dn.z));
                } else { s_red[3u * 64u + tid] = 0.0; }

                if (s_done[4] == 0u) {
                    let r1_raw = s_r2[4u * 64u + tid] + q4 / s_b2[4];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[4u * 64u + tid], it > 0u);
                    s_r1[4u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[4]);
                    s_buf[4u * 64u + tid] = dn.x;
                    s_red[4u * 64u + tid] = dn.y;
                    h4 = pam_sym(cid, u32(dn.z));
                } else { s_red[4u * 64u + tid] = 0.0; }

                if (s_done[5] == 0u) {
                    let r1_raw = s_r2[5u * 64u + tid] + q5 / s_b2[5];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[5u * 64u + tid], it > 0u);
                    s_r1[5u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[5]);
                    s_buf[5u * 64u + tid] = dn.x;
                    s_red[5u * 64u + tid] = dn.y;
                    h5 = pam_sym(cid, u32(dn.z));
                } else { s_red[5u * 64u + tid] = 0.0; }

                if (s_done[6] == 0u) {
                    let r1_raw = s_r2[6u * 64u + tid] + q6 / s_b2[6];
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[6u * 64u + tid], it > 0u);
                    s_r1[6u * 64u + tid] = r1v;
                    let dn = denoise_pam(cid, pam, r1v, s_g1[6]);
                    s_buf[6u * 64u + tid] = dn.x;
                    s_red[6u * 64u + tid] = dn.y;
                    h6 = pam_sym(cid, u32(dn.z));
                } else { s_red[6u * 64u + tid] = 0.0; }
            } else {
                for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                    s_red[s * 64u + tid] = 0.0;
                }
            }
            workgroupBarrier();

            if (tid < 56u) {
                let sym_i = tid >> 3u;
                let ch_i = tid & 7u;
                let base = sym_i * 64u + ch_i * 8u;
                let ps = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                    + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                s_red[sym_i * 64u + ch_i] = ps;
            }
            workgroupBarrier();

            if (tile_active && tid < 7u) {
                if (s_done[tid] == 0u) {
                    let base = tid * 64u;
                    let tot = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                        + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                    let raw_avg_var = tot / f32(n);
                    let avg_var = max(raw_avg_var, avg_var_floor);
                    let a1 = clamp(s_g1[tid] * avg_var, 1e-4, 1.0 - 1e-4);
                    s_b2[tid] = a1; // temporarily store alpha1 in s_b2
                    let g2_raw = clamp(s_g1[tid] * (1.0 - a1) / a1, 1e-5, 1e5);
                    s_g2[tid] = select(g2_raw, damp * g2_raw + (1.0 - damp) * s_g2[tid], it > 0u);
                    if (it >= 3u && raw_avg_var < 1e-5) {
                        s_done[tid] = 2u;
                    }
                }
            }
            workgroupBarrier();

            // Compute per-symbol ||x1 - x2||^2 in s_red to detect convergence cleanly
            if (tile_active && tid < n) {
                let d0 = s_buf[0u * 64u + tid] - (s_r2[0u * 64u + tid] + q0);
                let d1 = s_buf[1u * 64u + tid] - (s_r2[1u * 64u + tid] + q1);
                let d2 = s_buf[2u * 64u + tid] - (s_r2[2u * 64u + tid] + q2);
                let d3 = s_buf[3u * 64u + tid] - (s_r2[3u * 64u + tid] + q3);
                let d4 = s_buf[4u * 64u + tid] - (s_r2[4u * 64u + tid] + q4);
                let d5 = s_buf[5u * 64u + tid] - (s_r2[5u * 64u + tid] + q5);
                let d6 = s_buf[6u * 64u + tid] - (s_r2[6u * 64u + tid] + q6);
                s_red[0u * 64u + tid] = d0 * d0;
                s_red[1u * 64u + tid] = d1 * d1;
                s_red[2u * 64u + tid] = d2 * d2;
                s_red[3u * 64u + tid] = d3 * d3;
                s_red[4u * 64u + tid] = d4 * d4;
                s_red[5u * 64u + tid] = d5 * d5;
                s_red[6u * 64u + tid] = d6 * d6;

                for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                    if (s_done[s] == 0u) {
                        let a1 = s_b2[s];
                        let base = s * 64u + tid;
                        let r2_raw = (s_buf[base] - a1 * s_r1[base]) / (1.0 - a1);
                        s_r2[base] = select(r2_raw, damp * r2_raw + (1.0 - damp) * s_r2[base], it > 0u);
                    }
                }
            } else {
                for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                    s_red[s * 64u + tid] = 0.0;
                }
            }
            workgroupBarrier();

            if (tid < 56u) {
                let sym_i = tid >> 3u;
                let ch_i = tid & 7u;
                let base = sym_i * 64u + ch_i * 8u;
                let ps = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                    + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                s_red[sym_i * 64u + ch_i] = ps;
            }
            workgroupBarrier();
            if (tile_active && tid < 7u && it >= 2u && s_done[tid] == 0u) {
                let base = tid * 64u;
                let tot = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                    + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                if (tot < 1e-5 * f32(n)) {
                    s_done[tid] = 2u;
                }
            }
            workgroupBarrier();

            // Zero-VRAM-read eigenbasis ML objective guard:
            //   Q(x_hard) = sum_k (lam[k] * u[k]^2 - 2 * b_proj[k] * u[k]),  u = V^T @ x_hard
            // Tracks the best iterate per symbol so finite-size VAMP oscillations never corrupt output!
            let any_just_done = (s_done[0] == 2u) || (s_done[1] == 2u) || (s_done[2] == 2u)
                || (s_done[3] == 2u) || (s_done[4] == 2u) || (s_done[5] == 2u) || (s_done[6] == 2u);
            let eval_obj = (it <= 4u) || ((it & 1u) == 0u) || (it + 1u == params.max_iters) || any_just_done;
            if (eval_obj) {
                if (tile_active && tid < n) {
                    s_buf[0u * 64u + tid] = h0;
                    s_buf[1u * 64u + tid] = h1;
                    s_buf[2u * 64u + tid] = h2;
                    s_buf[3u * 64u + tid] = h3;
                    s_buf[4u * 64u + tid] = h4;
                    s_buf[5u * 64u + tid] = h5;
                    s_buf[6u * 64u + tid] = h6;
                }
                workgroupBarrier();

                if (tile_active && tid < n) {
                    var u0 = 0.0; var u1 = 0.0; var u2 = 0.0; var u3 = 0.0;
                    var u4 = 0.0; var u5 = 0.0; var u6 = 0.0;
                    for (var r: u32 = 0u; r < n; r = r + 1u) {
                        let vrk = s_v[r * 65u + tid];
                        u0 = fma(vrk, s_buf[0u * 64u + r], u0);
                        u1 = fma(vrk, s_buf[1u * 64u + r], u1);
                        u2 = fma(vrk, s_buf[2u * 64u + r], u2);
                        u3 = fma(vrk, s_buf[3u * 64u + r], u3);
                        u4 = fma(vrk, s_buf[4u * 64u + r], u4);
                        u5 = fma(vrk, s_buf[5u * 64u + r], u5);
                        u6 = fma(vrk, s_buf[6u * 64u + r], u6);
                    }
                    let lv = s_lam[tid];
                    s_red[0u * 64u + tid] = u0 * fma(lv, u0, -2.0 * s_bproj[0u * 64u + tid]);
                    s_red[1u * 64u + tid] = u1 * fma(lv, u1, -2.0 * s_bproj[1u * 64u + tid]);
                    s_red[2u * 64u + tid] = u2 * fma(lv, u2, -2.0 * s_bproj[2u * 64u + tid]);
                    s_red[3u * 64u + tid] = u3 * fma(lv, u3, -2.0 * s_bproj[3u * 64u + tid]);
                    s_red[4u * 64u + tid] = u4 * fma(lv, u4, -2.0 * s_bproj[4u * 64u + tid]);
                    s_red[5u * 64u + tid] = u5 * fma(lv, u5, -2.0 * s_bproj[5u * 64u + tid]);
                    s_red[6u * 64u + tid] = u6 * fma(lv, u6, -2.0 * s_bproj[6u * 64u + tid]);
                } else {
                    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                        s_red[s * 64u + tid] = 0.0;
                    }
                }
                workgroupBarrier();

                if (tid < 56u) {
                    let sym_i = tid >> 3u;
                    let ch_i = tid & 7u;
                    let base = sym_i * 64u + ch_i * 8u;
                    let ps = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                        + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                    s_red[sym_i * 64u + ch_i] = ps;
                }
                workgroupBarrier();

                if (tid < 7u) {
                    let base = tid * 64u;
                    let q_val = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u]
                        + s_red[base + 4u] + s_red[base + 5u] + s_red[base + 6u] + s_red[base + 7u];
                    if (tid < tile_cnt && (it == 0u || (s_done[tid] != 1u && q_val < s_best_q[tid]))) {
                        s_best_q[tid] = q_val;
                        s_best_g1[tid] = s_g1[tid];
                        s_imp[tid] = 1u;
                    } else {
                        s_imp[tid] = 0u;
                    }
                }
                workgroupBarrier();

                if (valid_ch && tid < n) {
                    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                        if (s_imp[s] == 1u) {
                            let base = s * 64u + tid;
                            s_best_r1[base] = s_r1[base];
                        }
                    }
                }
                workgroupBarrier();
            }

            if (tile_active && tid < 7u && s_done[tid] == 2u) {
                s_done[tid] = 1u;
            }
            workgroupBarrier();

            if (tile_active && tid == 0u) {
                if ((s_done[0] & s_done[1] & s_done[2] & s_done[3] & s_done[4] & s_done[5] & s_done[6]) == 1u) {
                    s_all_done = 1u;
                }
            }
            if (workgroupUniformLoad(&s_all_done) != 0u) {
                break;
            }
        }

        // Write hard bits & calibrated VAMP soft LLRs from the best-objective iterate per symbol
        if (valid_ch && tid < n) {
            for (var s: u32 = 0u; s < tile_cnt; s = s + 1u) {
                let sym = ch * spc + s0_idx + s;
                let out_base = sym * n * bpr;
                let prec_j = min(s_best_g1[s], oracle_prec_j);
                write_sym_llrs(out_base, tid, cid, pam, bpr, s_best_r1[s * 64u + tid], prec_j);
            }
        }
        workgroupBarrier();
    }
}

// Channel-Pinned 14-Symbol Batched LDS-GEMM MMSE Baseline (N <= 64)
@compute @workgroup_size(64)
fn slot_mmse_detect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let spc = params.syms_per_channel;
    let valid_ch = ch < params.num_channels;
    let v_base = ch * n * n;
    let lam_base = ch * n;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let total_v = n * n;

    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total_v) { break; }
            let r = idx / n;
            let c = idx - r * n;
            s_v[r * 65u + c] = v_mats[v_base + idx];
            idx = idx + 64u;
        }
        if (tid < n) {
            s_lam[tid] = 1.0 / (max(lam_vecs[lam_base + tid], 0.0) + sigma_w2);
        }
    }
    workgroupBarrier();

    // Compute per-stream diag(G_inv) once per channel!
    var mu_j = 0.5;
    var eff_prec_j = 1.0;
    if (valid_ch && tid < n) {
        var d_inv = 0.0;
        let row_off = tid * 65u;
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            let vjk = s_v[row_off + k];
            d_inv = fma(vjk * vjk, s_lam[k], d_inv);
        }
        mu_j = clamp(1.0 - sigma_w2 * d_inv, 1e-6, 1.0 - 1e-6);
        eff_prec_j = min(mu_j / (1.0 - mu_j), 1e7);
    }

    let num_tiles = (spc + 6u) / 7u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let s0_idx = tile * 7u;
        let tile_cnt = min(7u, spc - s0_idx);

        if (valid_ch && tid < n) {
            for (var s: u32 = 0u; s < 7u; s = s + 1u) {
                let sym = ch * spc + s0_idx + s;
                s_buf[s * 64u + tid] = select(0.0, b_vecs[sym * n + tid], s < tile_cnt);
            }
        }
        workgroupBarrier();

        // b_proj_inv = diag(inv_d) * V^T * B
        if (valid_ch && tid < n) {
            var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
            var a4 = 0.0; var a5 = 0.0; var a6 = 0.0;
            for (var r: u32 = 0u; r < n; r = r + 1u) {
                let vrk = s_v[r * 65u + tid];
                a0 = fma(vrk, s_buf[0u * 64u + r], a0);
                a1 = fma(vrk, s_buf[1u * 64u + r], a1);
                a2 = fma(vrk, s_buf[2u * 64u + r], a2);
                a3 = fma(vrk, s_buf[3u * 64u + r], a3);
                a4 = fma(vrk, s_buf[4u * 64u + r], a4);
                a5 = fma(vrk, s_buf[5u * 64u + r], a5);
                a6 = fma(vrk, s_buf[6u * 64u + r], a6);
            }
            let inv_d = s_lam[tid];
            s_bproj[0u * 64u + tid] = a0 * inv_d;
            s_bproj[1u * 64u + tid] = a1 * inv_d;
            s_bproj[2u * 64u + tid] = a2 * inv_d;
            s_bproj[3u * 64u + tid] = a3 * inv_d;
            s_bproj[4u * 64u + tid] = a4 * inv_d;
            s_bproj[5u * 64u + tid] = a5 * inv_d;
            s_bproj[6u * 64u + tid] = a6 * inv_d;
        }
        workgroupBarrier();

        if (valid_ch && tid < n) {
            var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;
            var q4 = 0.0; var q5 = 0.0; var q6 = 0.0;
            let row_off = tid * 65u;
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                let vjk = s_v[row_off + k];
                q0 = fma(vjk, s_bproj[0u * 64u + k], q0);
                q1 = fma(vjk, s_bproj[1u * 64u + k], q1);
                q2 = fma(vjk, s_bproj[2u * 64u + k], q2);
                q3 = fma(vjk, s_bproj[3u * 64u + k], q3);
                q4 = fma(vjk, s_bproj[4u * 64u + k], q4);
                q5 = fma(vjk, s_bproj[5u * 64u + k], q5);
                q6 = fma(vjk, s_bproj[6u * 64u + k], q6);
            }
            let inv_mu = 1.0 / mu_j;
            let base_sym = ch * spc + s0_idx;
            if (0u < tile_cnt) { write_sym_llrs((base_sym + 0u) * n * bpr, tid, cid, pam, bpr, q0 * inv_mu, eff_prec_j); }
            if (1u < tile_cnt) { write_sym_llrs((base_sym + 1u) * n * bpr, tid, cid, pam, bpr, q1 * inv_mu, eff_prec_j); }
            if (2u < tile_cnt) { write_sym_llrs((base_sym + 2u) * n * bpr, tid, cid, pam, bpr, q2 * inv_mu, eff_prec_j); }
            if (3u < tile_cnt) { write_sym_llrs((base_sym + 3u) * n * bpr, tid, cid, pam, bpr, q3 * inv_mu, eff_prec_j); }
            if (4u < tile_cnt) { write_sym_llrs((base_sym + 4u) * n * bpr, tid, cid, pam, bpr, q4 * inv_mu, eff_prec_j); }
            if (5u < tile_cnt) { write_sym_llrs((base_sym + 5u) * n * bpr, tid, cid, pam, bpr, q5 * inv_mu, eff_prec_j); }
            if (6u < tile_cnt) { write_sym_llrs((base_sym + 6u) * n * bpr, tid, cid, pam, bpr, q6 * inv_mu, eff_prec_j); }
        }
        workgroupBarrier();
    }
}
