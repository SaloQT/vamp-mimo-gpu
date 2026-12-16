// Matrix-Free Batched GPU Preconditioned CG-VAMP + Bounded Local-ML + Soft-LLR Kernel.
//
// Zero O(N^3) eigendecomposition! Scales cleanly up to N = 256 (128x128 complex MIMO)
// and supports BPSK, QPSK, 16-QAM, 64-QAM, and 256-QAM:
//   1. Cancellation-free Lanczos continued-fraction Onsager trace beta2(gamma2)
//   2. Warm-started Jacobi-Preconditioned Conjugate Gradient LMMSE solve on G = A^T A
//   3. Exact discrete PAM denoiser + zero-loss hard_changed residual tracking
//   4. Bounded 1-coord CD + pairwise 2-flip + 2^K subcube local-ML + calibrated Soft-LLRs
//
// Also includes `mmse_cg_detect` for apples-to-apples matrix-free GPU MMSE at N up to 256.

struct DetectParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32, // 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM, 4=256QAM
    subcube_k: u32,        // 0..10
    sigma_w2: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: DetectParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> lanczos_in: array<f32>;     // [num_ch * 160]
@group(0) @binding(3) var<storage, read> b_vecs: array<f32>;         // [num_sym, n]
@group(0) @binding(4) var<storage, read> y_norms: array<f32>;        // [num_sym]
@group(0) @binding(5) var<storage, read_write> out_bits: array<u32>; // [num_sym * n * bpr]
@group(0) @binding(6) var<storage, read_write> out_llrs: array<f32>; // [num_sym * n * bpr]

const NUM_PROBES: u32 = 8u;
const K_STEPS: u32 = 14u;

// ~22 KB total LDS (supports N up to 256 = 128x128 complex MIMO inside WebGPU 32 KB limit!)
var<workgroup> s_bvec: array<f32, 256>;
var<workgroup> s_diag_g: array<f32, 256>;
var<workgroup> s_r1: array<f32, 256>;
var<workgroup> s_r2: array<f32, 256>;
var<workgroup> s_x1: array<f32, 256>;
var<workgroup> s_x2: array<f32, 256>;
var<workgroup> s_hard: array<f32, 256>;
var<workgroup> s_best_hard: array<f32, 256>;
var<workgroup> s_best_r1: array<f32, 256>;
var<workgroup> s_grad: array<f32, 256>;
var<workgroup> s_alt_sym: array<f32, 256>;
var<workgroup> s_alt_delta: array<f32, 256>;

// PCG scratch (reuses s_grad/s_alt_sym/s_alt_delta during VAMP phase, zero extra LDS!)
// s_cg_r -> s_grad, s_cg_p -> s_alt_sym, s_cg_z -> s_alt_delta, s_cg_ap -> s_hard (temp during CG)
var<workgroup> s_lanczos: array<f32, 224>;

var<workgroup> s_red_f: array<f32, 64>;
var<workgroup> s_red_f2: array<f32, 64>;
var<workgroup> s_red_u: array<u32, 64>;
var<workgroup> s_red_sym: array<f32, 64>;

var<workgroup> s_top_idx: array<u32, 16>;
var<workgroup> s_used: array<u32, 8>;
var<workgroup> s_sub_d: array<f32, 10>;
var<workgroup> s_sub_base_idx: array<u32, 10>;
var<workgroup> s_sub_alt_idx: array<u32, 10>;
var<workgroup> s_sub_g: array<f32, 10>;
var<workgroup> s_sub_gram: array<f32, 100>;
var<workgroup> s_sub_costs: array<f32, 1024>;

var<workgroup> s_gamma1: f32;
var<workgroup> s_gamma2: f32;
var<workgroup> s_best_gamma1: f32;
var<workgroup> s_best_res: f32;
var<workgroup> s_beta2: f32;
var<workgroup> s_cond_hi: u32;
var<workgroup> s_flag: u32;
var<workgroup> s_cg_done: u32;
var<workgroup> s_cg_rz: f32;
var<workgroup> s_cg_rhs_norm2: f32;
var<workgroup> s_cg_alpha: f32;
var<workgroup> s_cg_beta: f32;
var<workgroup> s_best_j: u32;
var<workgroup> s_best_step: f32;
var<workgroup> s_best_mask: u32;
var<workgroup> s_min_sub_cost: f32;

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
    if (cid <= 1u) {
        return select(1.0, -1.0, idx == 0u);
    }
    if (cid == 2u) {
        let lvl = -3.0 + 2.0 * f32(idx);
        return lvl * 0.4472135955;
    }
    if (cid == 3u) {
        let lvl = -7.0 + 2.0 * f32(idx);
        return lvl * 0.2182178902;
    }
    let lvl = -15.0 + 2.0 * f32(idx);
    return lvl * 0.1084652289;
}

fn gray_code(cid: u32, idx: u32) -> u32 {
    if (cid <= 1u) { return idx; }
    return idx ^ (idx >> 1u);
}

fn nearest_pam_idx(cid: u32, val: f32) -> u32 {
    let pam = pam_size(cid);
    var best = 0u;
    var best_d = abs(val - pam_sym(cid, 0u));
    for (var a: u32 = 1u; a < pam; a = a + 1u) {
        let d = abs(val - pam_sym(cid, a));
        if (d < best_d) {
            best_d = d;
            best = a;
        }
    }
    return best;
}

// Cancellation-free Lanczos continued-fraction evaluation of:
//   beta2(g2) = (1/n) * tr(gamma_w G (gamma_w G + g2 I)^-1)
fn eval_lanczos_beta2(gamma_w: f32, g2: f32) -> f32 {
    var sum_b2 = 0.0;
    for (var p: u32 = 0u; p < NUM_PROBES; p = p + 1u) {
        let off = p * 28u;
        var s_hat = gamma_w * s_lanczos[off + (K_STEPS - 1u)];
        for (var rk: u32 = 0u; rk < (K_STEPS - 1u); rk = rk + 1u) {
            let k = (K_STEPS - 2u) - rk;
            let b_off = gamma_w * s_lanczos[off + K_STEPS + k];
            let denom = max(g2 + s_hat, 1e-12);
            s_hat = max(gamma_w * s_lanczos[off + k] - (b_off * b_off) / denom, 0.0);
        }
        sum_b2 = sum_b2 + s_hat / max(g2 + s_hat, 1e-12);
    }
    return clamp(sum_b2 / f32(NUM_PROBES), 1e-6, 1.0 - 1e-6);
}

@compute @workgroup_size(64)
fn cg_vamp_ml_detect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    let tid = lid.x;
    let m = params.m;
    let n = params.n;
    let valid = sym < params.num_symbols;
    let ch = select(0u, sym / params.syms_per_channel, valid);
    let g_base = ch * n * n;
    let b_base = sym * n;
    let l_base = ch * 224u;
    let y_norm_sq = select(0.0, y_norms[sym], valid);
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;

    // ---------------------------------------------------------------------
    // 0. Load diag(G), b_vec, and 160-float Lanczos summary into LDS
    // ---------------------------------------------------------------------
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            s_bvec[j] = b_vecs[b_base + j];
            s_diag_g[j] = g_mats[g_base + j * n + j];
            j = j + 64u;
        }
        var lidx = tid;
        loop {
            if (lidx >= 224u) { break; }
            s_lanczos[lidx] = lanczos_in[l_base + lidx];
            lidx = lidx + 64u;
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        // Estimate spectral spread via beta2 at low probe shift (captures ill-conditioning)
        let b2_probe = select(0.5, eval_lanczos_beta2(gamma_w, 1.0), valid);
        // Heuristic: strongly correlated matrices have smaller beta2 relative to mean(diag_G)
        var mean_dg = 0.0;
        if (valid) {
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                mean_dg = mean_dg + s_diag_g[j];
            }
            mean_dg = mean_dg / f32(max(n, 1u));
        }
        let iid_ref = (gamma_w * mean_dg) / (gamma_w * mean_dg + 1.0);
        // High spread if true beta2 lags single-eigenvalue Jensen bound significantly
        s_cond_hi = select(0u, 1u, (iid_ref - b2_probe) > 0.06);
        s_best_res = 1e30;
        s_best_gamma1 = 1.0;
    }
    workgroupBarrier();

    // ---------------------------------------------------------------------
    // 1. Matrix-Free PCG-VAMP (pass 0 = main, pass 1 = gated heavily-damped restart)
    // ---------------------------------------------------------------------
    for (var pass_id: u32 = 0u; pass_id < 2u; pass_id = pass_id + 1u) {
        if (tid == 0u) {
            let need_restart = s_best_res > 1.25 * f32(m) * sigma_w2;
            let run_pass = (pass_id == 0u) || need_restart;
            s_flag = select(1u, 0u, run_pass && valid);
            s_gamma1 = 1.0;
            s_gamma2 = 1.0;
        }
        if (valid) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                s_r2[j] = 0.0;
                s_r1[j] = 0.0;
                s_x2[j] = 0.0;
                j = j + 64u;
            }
        }
        workgroupBarrier();

        let damp = select(0.45, select(0.80, 0.65, s_cond_hi == 1u), pass_id == 0u);
        let max_it: u32 = select(32u, 28u, pass_id == 0u);

        for (var it: u32 = 0u; it < max_it; it = it + 1u) {
            let is_active = s_flag == 0u;

            // Step A0: Exact cancellation-free Lanczos trace beta2(g2) in registers
            if (is_active && tid == 0u) {
                let g2 = s_gamma2;
                let b2 = eval_lanczos_beta2(gamma_w, g2);
                s_beta2 = b2;
                let a2 = 1.0 - b2;
                let g1_raw = clamp(g2 * b2 / max(a2, 1e-6), 1e-5, 1e6);
                if (it > 0u) {
                    s_gamma1 = damp * g1_raw + (1.0 - damp) * s_gamma1;
                } else {
                    s_gamma1 = g1_raw;
                }
                s_cg_done = 0u;
            } else if (!is_active && tid == 0u) {
                s_cg_done = 1u;
            }
            workgroupBarrier();

            // Step A1: Warm-started Jacobi-Preconditioned CG for:
            //   (gamma_w * G + g2 * I) x2 = gamma_w * b + g2 * r2
            // Scratch mapping: s_grad = r_cg, s_alt_delta = z_cg, s_alt_sym = p_cg, s_hard = A*p_cg
            var loc_rhs2 = 0.0;
            var loc_rz = 0.0;
            if (is_active) {
                let g2 = s_gamma2;
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    let rhs_j = fma(gamma_w, s_bvec[j], g2 * s_r2[j]);
                    loc_rhs2 = fma(rhs_j, rhs_j, loc_rhs2);
                    var gx = 0.0;
                    let row_off = g_base + j * n;
                    for (var c: u32 = 0u; c < n; c = c + 1u) {
                        gx = fma(g_mats[row_off + c], s_x2[c], gx);
                    }
                    let ax = fma(gamma_w, gx, g2 * s_x2[j]);
                    let rj = rhs_j - ax;
                    let minv = 1.0 / max(fma(gamma_w, s_diag_g[j], g2), 1e-12);
                    let zj = minv * rj;
                    s_grad[j] = rj;
                    s_alt_delta[j] = zj;
                    s_alt_sym[j] = zj;
                    loc_rz = fma(rj, zj, loc_rz);
                    j = j + 64u;
                }
            }
            s_red_f[tid] = loc_rz;
            s_red_f2[tid] = loc_rhs2;
            workgroupBarrier();

            var stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                    s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (tid == 0u) {
                s_cg_rz = s_red_f[0];
                s_cg_rhs_norm2 = max(s_red_f2[0], 1e-12);
                if (s_cg_rz <= 1e-12) {
                    s_cg_done = 1u;
                }
            }
            workgroupBarrier();

            // Bounded PCG iterations (40 on cold start it==0, 28 on warm-started it>0; early-exits at 1e-8!)
            let cg_max: u32 = select(28u, 40u, it == 0u);
            for (var cg_it: u32 = 0u; cg_it < cg_max; cg_it = cg_it + 1u) {
                let cg_act = s_cg_done == 0u;
                var loc_pap = 0.0;
                if (cg_act) {
                    let g2 = s_gamma2;
                    var j = tid;
                    loop {
                        if (j >= n) { break; }
                        var gp = 0.0;
                        let row_off = g_base + j * n;
                        for (var c: u32 = 0u; c < n; c = c + 1u) {
                            gp = fma(g_mats[row_off + c], s_alt_sym[c], gp);
                        }
                        let ap = fma(gamma_w, gp, g2 * s_alt_sym[j]);
                        s_hard[j] = ap;
                        loc_pap = fma(s_alt_sym[j], ap, loc_pap);
                        j = j + 64u;
                    }
                }
                s_red_f[tid] = loc_pap;
                workgroupBarrier();

                stride = 32u;
                loop {
                    if (stride == 0u) { break; }
                    if (tid < stride) {
                        s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                    }
                    workgroupBarrier();
                    stride = stride >> 1u;
                }

                if (cg_act && tid == 0u) {
                    let pap = s_red_f[0];
                    if (pap <= 1e-14) {
                        s_cg_done = 1u;
                        s_cg_alpha = 0.0;
                    } else {
                        s_cg_alpha = s_cg_rz / pap;
                    }
                }
                workgroupBarrier();

                var loc_rz_new = 0.0;
                var loc_r2_norm = 0.0;
                if (s_cg_done == 0u) {
                    let a_cg = s_cg_alpha;
                    let g2 = s_gamma2;
                    var j = tid;
                    loop {
                        if (j >= n) { break; }
                        s_x2[j] = fma(a_cg, s_alt_sym[j], s_x2[j]);
                        let r_new = s_grad[j] - a_cg * s_hard[j];
                        s_grad[j] = r_new;
                        let minv = 1.0 / max(fma(gamma_w, s_diag_g[j], g2), 1e-12);
                        let z_new = minv * r_new;
                        s_alt_delta[j] = z_new;
                        loc_rz_new = fma(r_new, z_new, loc_rz_new);
                        loc_r2_norm = fma(r_new, r_new, loc_r2_norm);
                        j = j + 64u;
                    }
                }
                s_red_f[tid] = loc_rz_new;
                s_red_f2[tid] = loc_r2_norm;
                workgroupBarrier();

                stride = 32u;
                loop {
                    if (stride == 0u) { break; }
                    if (tid < stride) {
                        s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                        s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
                    }
                    workgroupBarrier();
                    stride = stride >> 1u;
                }

                if (s_cg_done == 0u && tid == 0u) {
                    let rz_new = s_red_f[0];
                    let r2_n = s_red_f2[0];
                    if (r2_n <= 1e-8 * s_cg_rhs_norm2 || rz_new <= 1e-14) {
                        s_cg_done = 1u;
                        s_cg_beta = 0.0;
                    } else {
                        s_cg_beta = rz_new / max(s_cg_rz, 1e-14);
                        s_cg_rz = rz_new;
                    }
                }
                workgroupBarrier();

                if (s_cg_done == 0u) {
                    let b_cg = s_cg_beta;
                    var j = tid;
                    loop {
                        if (j >= n) { break; }
                        s_alt_sym[j] = fma(b_cg, s_alt_sym[j], s_alt_delta[j]);
                        j = j + 64u;
                    }
                }
                workgroupBarrier();
            }

            // Step B: r1 = r2 + (x2 - r2) / beta2 -> exact discrete PAM MMSE denoiser
            var loc_var = 0.0;
            if (is_active) {
                let g1 = s_gamma1;
                let inv_beta2 = 1.0 / s_beta2;
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    let r1_raw = s_r2[j] + (s_x2[j] - s_r2[j]) * inv_beta2;
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[j], it > 0u);
                    s_r1[j] = r1v;

                    var max_lp = -1e30;
                    var best_a = 0u;
                    for (var a: u32 = 0u; a < pam; a = a + 1u) {
                        let diff = r1v - pam_sym(cid, a);
                        let val = -0.5 * g1 * diff * diff;
                        if (val > max_lp) {
                            max_lp = val;
                            best_a = a;
                        }
                    }
                    var w_sum = 0.0;
                    var mean_num = 0.0;
                    for (var a: u32 = 0u; a < pam; a = a + 1u) {
                        let sym_a = pam_sym(cid, a);
                        let diff = r1v - sym_a;
                        let wa = exp(-0.5 * g1 * diff * diff - max_lp);
                        w_sum = w_sum + wa;
                        mean_num = fma(wa, sym_a, mean_num);
                    }
                    let inv_w = 1.0 / max(w_sum, 1e-30);
                    let mean = mean_num * inv_w;
                    var v_loc = 0.0;
                    for (var a: u32 = 0u; a < pam; a = a + 1u) {
                        let sym_a = pam_sym(cid, a);
                        let diff = r1v - sym_a;
                        let wa = exp(-0.5 * g1 * diff * diff - max_lp);
                        let d = sym_a - mean;
                        v_loc = fma(wa * inv_w, d * d, v_loc);
                    }
                    s_x1[j] = mean;
                    s_hard[j] = pam_sym(cid, best_a);
                    loc_var = loc_var + v_loc;
                    j = j + 64u;
                }
            }
            s_red_f[tid] = loc_var;
            workgroupBarrier();

            stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }

            let alpha1 = clamp(s_gamma1 * (s_red_f[0] / f32(n)), 1e-5, 1.0 - 1e-5);
            workgroupBarrier();
            if (is_active && tid == 0u) {
                let g2_raw = clamp(s_gamma1 * (1.0 - alpha1) / alpha1, 1e-5, 1e6);
                if (it > 0u) {
                    s_gamma2 = damp * g2_raw + (1.0 - damp) * s_gamma2;
                } else {
                    s_gamma2 = g2_raw;
                }
            }
            var loc_diff = 0.0;
            var loc_norm = 0.0;
            if (is_active) {
                let inv_1ma1 = 1.0 / (1.0 - alpha1);
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    let r2_raw = (s_x1[j] - alpha1 * s_r1[j]) * inv_1ma1;
                    s_r2[j] = select(r2_raw, damp * r2_raw + (1.0 - damp) * s_r2[j], it > 0u);
                    let dx = s_x1[j] - s_x2[j];
                    loc_diff = fma(dx, dx, loc_diff);
                    loc_norm = fma(s_x1[j], s_x1[j], loc_norm);
                    j = j + 64u;
                }
            }
            s_red_f[tid] = loc_diff;
            s_red_f2[tid] = loc_norm;
            workgroupBarrier();

            stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                    s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }

            let rel_err = sqrt(s_red_f[0] / max(s_red_f2[0], 1e-12));
            workgroupBarrier();
            let converged = is_active && (it >= 3u) && (rel_err < 1e-4);

            // Zero-loss skip if s_hard == s_best_hard
            var loc_hard_diff = 0u;
            if (is_active) {
                if (s_best_res > 1e29) {
                    loc_hard_diff = 1u;
                } else {
                    var j = tid;
                    loop {
                        if (j >= n) { break; }
                        if (abs(s_hard[j] - s_best_hard[j]) > 1e-4) {
                            loc_hard_diff = 1u;
                        }
                        j = j + 64u;
                    }
                }
            }
            s_red_u[tid] = loc_hard_diff;
            workgroupBarrier();
            stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red_u[tid] = s_red_u[tid] | s_red_u[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            let check_res = is_active && (s_red_u[0] != 0u);
            workgroupBarrier();

            var loc_quad = 0.0;
            if (check_res) {
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    var gdot = 0.0;
                    let row_off = g_base + j * n;
                    for (var c: u32 = 0u; c < n; c = c + 1u) {
                        gdot = fma(g_mats[row_off + c], s_hard[c], gdot);
                    }
                    loc_quad = fma(s_hard[j], gdot - 2.0 * s_bvec[j], loc_quad);
                    j = j + 64u;
                }
            }
            s_red_f2[tid] = loc_quad;
            workgroupBarrier();

            stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }

            let cur_res = max(y_norm_sq + s_red_f2[0], 0.0);
            let improved = check_res && (cur_res < s_best_res);
            if (improved) {
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    s_best_hard[j] = s_hard[j];
                    s_best_r1[j] = s_r1[j];
                    j = j + 64u;
                }
            }
            workgroupBarrier();
            if (tid == 0u) {
                if (improved) {
                    s_best_res = cur_res;
                    s_best_gamma1 = s_gamma1;
                }
                if (converged) {
                    s_flag = 1u;
                }
            }
            workgroupBarrier();
        }
    }

    // ---------------------------------------------------------------------
    // 2. Bounded Local-ML Polish (1-coord CD -> pairwise 2-flip -> 2^K subcube)
    // ---------------------------------------------------------------------
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            var dot = -s_bvec[j];
            let row_off = g_base + j * n;
            for (var c: u32 = 0u; c < n; c = c + 1u) {
                dot = fma(g_mats[row_off + c], s_best_hard[c], dot);
            }
            s_grad[j] = dot;
            j = j + 64u;
        }
    }
    if (tid == 0u) {
        s_flag = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var step_i: u32 = 0u; step_i < 32u; step_i = step_i + 1u) {
        let is_active = s_flag == 0u;
        var loc_best_d = 0.0;
        var loc_best_j = 0u;
        var loc_best_sym = 0.0;
        if (is_active) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                let xj = s_best_hard[j];
                let gj = s_grad[j];
                let dgg = s_diag_g[j];
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let sym_a = pam_sym(cid, a);
                    let d = sym_a - xj;
                    if (abs(d) > 1e-5) {
                        let delta = fma(2.0 * d, gj, d * d * dgg);
                        if (delta < loc_best_d) {
                            loc_best_d = delta;
                            loc_best_j = j;
                            loc_best_sym = sym_a;
                        }
                    }
                }
                j = j + 64u;
            }
        }
        s_red_f[tid] = loc_best_d;
        s_red_u[tid] = loc_best_j;
        s_red_sym[tid] = loc_best_sym;
        workgroupBarrier();

        var stride = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride && s_red_f[tid + stride] < s_red_f[tid]) {
                s_red_f[tid] = s_red_f[tid + stride];
                s_red_u[tid] = s_red_u[tid + stride];
                s_red_sym[tid] = s_red_sym[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (is_active && tid == 0u) {
            if (s_red_f[0] < -1e-6) {
                let bj = s_red_u[0];
                s_best_j = bj;
                s_best_step = s_red_sym[0] - s_best_hard[bj];
                s_best_hard[bj] = s_red_sym[0];
            } else {
                s_flag = 1u;
            }
        }
        workgroupBarrier();

        if (s_flag == 0u) {
            let bj = s_best_j;
            let st = s_best_step;
            var r = tid;
            loop {
                if (r >= n) { break; }
                s_grad[r] = fma(st, g_mats[g_base + r * n + bj], s_grad[r]);
                r = r + 64u;
            }
        }
        workgroupBarrier();
    }

    // Pairwise 2-flip polish on top_m = min(16, n) uncertain coordinates
    if (tid == 0u) {
        s_flag = select(1u, 0u, valid);
    }
    workgroupBarrier();

    let top_m = min(16u, n);
    let num_pairs = (top_m * (top_m - 1u)) >> 1u;
    for (var pr: u32 = 0u; pr < 4u; pr = pr + 1u) {
        let is_active = s_flag == 0u;
        if (is_active) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                let xj = s_best_hard[j];
                let gj = s_grad[j];
                let dgg = s_diag_g[j];
                var best_d = 1e30;
                var best_s = xj;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let sym_a = pam_sym(cid, a);
                    let d = sym_a - xj;
                    if (abs(d) > 1e-5) {
                        let delta = fma(2.0 * d, gj, d * d * dgg);
                        if (delta < best_d) {
                            best_d = delta;
                            best_s = sym_a;
                        }
                    }
                }
                s_alt_sym[j] = best_s;
                s_alt_delta[j] = best_d;
                j = j + 64u;
            }
        }
        workgroupBarrier();

        if (is_active && tid == 0u) {
            for (var w_i: u32 = 0u; w_i < 8u; w_i = w_i + 1u) { s_used[w_i] = 0u; }
            for (var t: u32 = 0u; t < top_m; t = t + 1u) {
                var bj = 0u;
                var bd = 1e30;
                for (var j: u32 = 0u; j < n; j = j + 1u) {
                    let w_idx = j >> 5u;
                    let bit = 1u << (j & 31u);
                    if ((s_used[w_idx] & bit) == 0u && s_alt_delta[j] < bd) {
                        bd = s_alt_delta[j];
                        bj = j;
                    }
                }
                s_top_idx[t] = bj;
                s_used[bj >> 5u] = s_used[bj >> 5u] | (1u << (bj & 31u));
            }
        }
        workgroupBarrier();

        var loc_pd = 0.0;
        var loc_pair_packed = 0u;
        if (is_active) {
            var p_idx = tid;
            loop {
                if (p_idx >= num_pairs) { break; }
                var a = 0u;
                var rem = p_idx;
                loop {
                    let row_len = top_m - 1u - a;
                    if (rem < row_len) { break; }
                    rem = rem - row_len;
                    a = a + 1u;
                }
                let b = a + 1u + rem;
                let ii = s_top_idx[a];
                let jj = s_top_idx[b];
                let di = s_alt_sym[ii] - s_best_hard[ii];
                let dj = s_alt_sym[jj] - s_best_hard[jj];
                let pd = s_alt_delta[ii] + s_alt_delta[jj] + 2.0 * di * dj * g_mats[g_base + ii * n + jj];
                if (pd < loc_pd) {
                    loc_pd = pd;
                    loc_pair_packed = (ii << 16u) | jj;
                }
                p_idx = p_idx + 64u;
            }
        }
        s_red_f[tid] = loc_pd;
        s_red_u[tid] = loc_pair_packed;
        workgroupBarrier();

        var stride = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride && s_red_f[tid + stride] < s_red_f[tid]) {
                s_red_f[tid] = s_red_f[tid + stride];
                s_red_u[tid] = s_red_u[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (is_active && tid == 0u) {
            if (s_red_f[0] < -1e-6) {
                let ii = s_red_u[0] >> 16u;
                let jj = s_red_u[0] & 65535u;
                s_best_j = s_red_u[0];
                s_best_step = s_alt_sym[ii] - s_best_hard[ii];
                s_min_sub_cost = s_alt_sym[jj] - s_best_hard[jj];
                s_best_hard[ii] = s_alt_sym[ii];
                s_best_hard[jj] = s_alt_sym[jj];
            } else {
                s_flag = 1u;
            }
        }
        workgroupBarrier();

        if (s_flag == 0u) {
            let ii = s_best_j >> 16u;
            let jj = s_best_j & 65535u;
            let di = s_best_step;
            let dj = s_min_sub_cost;
            var r = tid;
            loop {
                if (r >= n) { break; }
                s_grad[r] = fma(di, g_mats[g_base + r * n + ii], fma(dj, g_mats[g_base + r * n + jj], s_grad[r]));
                r = r + 64u;
            }
        }
        workgroupBarrier();
    }

    // Exact 2^K Subcube Local-ML Search (K <= 10)
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            let xj = s_best_hard[j];
            let gj = s_grad[j];
            let dgg = s_diag_g[j];
            var best_d = 1e30;
            var best_s = xj;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let sym_a = pam_sym(cid, a);
                let d = sym_a - xj;
                if (abs(d) > 1e-5) {
                    let delta = fma(2.0 * d, gj, d * d * dgg);
                    if (delta < best_d) {
                        best_d = delta;
                        best_s = sym_a;
                    }
                }
            }
            s_alt_sym[j] = best_s;
            s_alt_delta[j] = best_d;
            j = j + 64u;
        }
    }
    workgroupBarrier();

    let sub_k = min(params.subcube_k, min(n, 10u));
    let num_cands = 1u << sub_k;
    if (valid && tid == 0u && sub_k > 0u) {
        for (var w_i: u32 = 0u; w_i < 8u; w_i = w_i + 1u) { s_used[w_i] = 0u; }
        for (var t: u32 = 0u; t < sub_k; t = t + 1u) {
            var bj = 0u;
            var bd = 1e30;
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                let w_idx = j >> 5u;
                let bit = 1u << (j & 31u);
                if ((s_used[w_idx] & bit) == 0u && s_alt_delta[j] < bd) {
                    bd = s_alt_delta[j];
                    bj = j;
                }
            }
            s_top_idx[t] = bj;
            s_sub_d[t] = s_alt_sym[bj] - s_best_hard[bj];
            s_sub_g[t] = s_grad[bj];
            s_sub_base_idx[t] = nearest_pam_idx(cid, s_best_hard[bj]);
            s_sub_alt_idx[t] = nearest_pam_idx(cid, s_alt_sym[bj]);
            s_used[bj >> 5u] = s_used[bj >> 5u] | (1u << (bj & 31u));
        }
        for (var a: u32 = 0u; a < sub_k; a = a + 1u) {
            let ia = s_top_idx[a];
            for (var b: u32 = 0u; b < sub_k; b = b + 1u) {
                let ib = s_top_idx[b];
                s_sub_gram[a * sub_k + b] = g_mats[g_base + ia * n + ib];
            }
        }
    }
    workgroupBarrier();

    var loc_min_c = 1e30;
    var loc_min_mask = 0u;
    if (valid && sub_k > 0u) {
        var mask = tid;
        loop {
            if (mask >= num_cands) { break; }
            var c = 0.0;
            for (var a: u32 = 0u; a < sub_k; a = a + 1u) {
                if (((mask >> a) & 1u) == 0u) { continue; }
                let da = s_sub_d[a];
                c = fma(2.0 * da, s_sub_g[a], fma(da * da, s_sub_gram[a * sub_k + a], c));
                for (var b: u32 = a + 1u; b < sub_k; b = b + 1u) {
                    if (((mask >> b) & 1u) != 0u) {
                        c = fma(2.0 * da * s_sub_d[b], s_sub_gram[a * sub_k + b], c);
                    }
                }
            }
            s_sub_costs[mask] = c;
            if (c < loc_min_c) {
                loc_min_c = c;
                loc_min_mask = mask;
            }
            mask = mask + 64u;
        }
    }
    s_red_f[tid] = loc_min_c;
    s_red_u[tid] = loc_min_mask;
    workgroupBarrier();

    var stride_s = 32u;
    loop {
        if (stride_s == 0u) { break; }
        if (tid < stride_s && s_red_f[tid + stride_s] < s_red_f[tid]) {
            s_red_f[tid] = s_red_f[tid + stride_s];
            s_red_u[tid] = s_red_u[tid + stride_s];
        }
        workgroupBarrier();
        stride_s = stride_s >> 1u;
    }

    if (valid && tid == 0u && sub_k > 0u) {
        s_min_sub_cost = s_red_f[0];
        s_best_mask = s_red_u[0];
        if (s_min_sub_cost < -1e-6) {
            for (var a: u32 = 0u; a < sub_k; a = a + 1u) {
                if (((s_best_mask >> a) & 1u) != 0u) {
                    let j = s_top_idx[a];
                    s_best_hard[j] = pam_sym(cid, s_sub_alt_idx[a]);
                }
            }
        }
    }
    workgroupBarrier();

    // ---------------------------------------------------------------------
    // 3. Final Residual + Calibrated Soft LLRs (VAMP + gated subcube list LSE)
    // ---------------------------------------------------------------------
    var loc_final_quad = 0.0;
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            var gdot = 0.0;
            let row_off = g_base + j * n;
            for (var c: u32 = 0u; c < n; c = c + 1u) {
                gdot = fma(g_mats[row_off + c], s_best_hard[c], gdot);
            }
            loc_final_quad = fma(s_best_hard[j], gdot - 2.0 * s_bvec[j], loc_final_quad);
            j = j + 64u;
        }
    }
    s_red_f[tid] = loc_final_quad;
    workgroupBarrier();

    stride_s = 32u;
    loop {
        if (stride_s == 0u) { break; }
        if (tid < stride_s) {
            s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride_s];
        }
        workgroupBarrier();
        stride_s = stride_s >> 1u;
    }

    let res_final = max(y_norm_sq + s_red_f[0], 0.0);
    let noise_ratio = res_final / max(f32(m) * sigma_w2, 1e-12);
    let refine_llr = valid && (sub_k > 0u) && (noise_ratio <= 1.25) && (s_cond_hi == 0u);
    let sigma_eff2 = max(sigma_w2, res_final / f32(max(m, 1u)));

    if (valid) {
        let out_base = sym * n * bpr;
        let bg1 = s_best_gamma1;
        var j = tid;
        loop {
            if (j >= n) { break; }
            let hard_idx = nearest_pam_idx(cid, s_best_hard[j]);
            let g_hard = gray_code(cid, hard_idx);
            let r1v = s_best_r1[j];

            for (var b: u32 = 0u; b < bpr; b = b + 1u) {
                let shift = bpr - 1u - b;
                out_bits[out_base + j * bpr + b] = (g_hard >> shift) & 1u;

                var m1 = -1e30;
                var m0 = -1e30;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = r1v - pam_sym(cid, a);
                    let val = -0.5 * bg1 * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) {
                        m1 = max(m1, val);
                    } else {
                        m0 = max(m0, val);
                    }
                }
                var s1 = 0.0;
                var s0 = 0.0;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = r1v - pam_sym(cid, a);
                    let val = -0.5 * bg1 * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) {
                        s1 = s1 + exp(val - m1);
                    } else {
                        s0 = s0 + exp(val - m0);
                    }
                }
                let llr_v = clamp((m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))), -20.0, 20.0);
                out_llrs[out_base + j * bpr + b] = llr_v;
            }
            j = j + 64u;
        }
    }
    workgroupBarrier();

    let total_sub_bits = sub_k * bpr;
    if (refine_llr && tid < total_sub_bits) {
        let loc = tid / bpr;
        let b = tid - loc * bpr;
        let shift = bpr - 1u - b;
        let bit_base = (gray_code(cid, s_sub_base_idx[loc]) >> shift) & 1u;
        let bit_alt = (gray_code(cid, s_sub_alt_idx[loc]) >> shift) & 1u;
        if (bit_base != bit_alt) {
            let inv_2s = 0.5 / max(sigma_eff2, 1e-12);
            let min_c = s_min_sub_cost;
            var m1 = -1e30;
            var m0 = -1e30;
            for (var mask: u32 = 0u; mask < num_cands; mask = mask + 1u) {
                let lw = -(s_sub_costs[mask] - min_c) * inv_2s;
                let bv = select(bit_base, bit_alt, ((mask >> loc) & 1u) == 1u);
                if (bv == 1u) { m1 = max(m1, lw); } else { m0 = max(m0, lw); }
            }
            var s1 = 0.0;
            var s0 = 0.0;
            for (var mask: u32 = 0u; mask < num_cands; mask = mask + 1u) {
                let lw = -(s_sub_costs[mask] - min_c) * inv_2s;
                let bv = select(bit_base, bit_alt, ((mask >> loc) & 1u) == 1u);
                if (bv == 1u) {
                    s1 = s1 + exp(lw - m1);
                } else {
                    s0 = s0 + exp(lw - m0);
                }
            }
            let llr_list = clamp((m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))), -20.0, 20.0);
            let j = s_top_idx[loc];
            let pos = sym * n * bpr + j * bpr + b;
            out_llrs[pos] = clamp(0.5 * llr_list + 0.5 * out_llrs[pos], -20.0, 20.0);
        }
    }
}

// Matrix-free PCG Linear MMSE baseline (supports N up to 256, zero eigendecomposition)
@compute @workgroup_size(64)
fn mmse_cg_detect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let valid = sym < params.num_symbols;
    let ch = select(0u, sym / params.syms_per_channel, valid);
    let g_base = ch * n * n;
    let b_base = sym * n;
    let l_base = ch * 224u;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;

    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            s_bvec[j] = b_vecs[b_base + j];
            s_diag_g[j] = g_mats[g_base + j * n + j];
            s_x2[j] = 0.0;
            let rhs_j = s_bvec[j];
            let minv = 1.0 / max(s_diag_g[j] + sigma_w2, 1e-12);
            let zj = minv * rhs_j;
            s_grad[j] = rhs_j;
            s_alt_delta[j] = zj;
            s_alt_sym[j] = zj;
            j = j + 64u;
        }
        var lidx = tid;
        loop {
            if (lidx >= 224u) { break; }
            s_lanczos[lidx] = lanczos_in[l_base + lidx];
            lidx = lidx + 64u;
        }
    }
    workgroupBarrier();

    var loc_rz = 0.0;
    var loc_rhs2 = 0.0;
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            loc_rz = fma(s_grad[j], s_alt_delta[j], loc_rz);
            loc_rhs2 = fma(s_bvec[j], s_bvec[j], loc_rhs2);
            j = j + 64u;
        }
    }
    s_red_f[tid] = loc_rz;
    s_red_f2[tid] = loc_rhs2;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
            s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        s_cg_rz = s_red_f[0];
        s_cg_rhs_norm2 = max(s_red_f2[0], 1e-12);
        s_cg_done = select(1u, 0u, valid && (s_cg_rz > 1e-12));
        s_beta2 = select(0.5, eval_lanczos_beta2(gamma_w, 1.0), valid);
    }
    workgroupBarrier();

    // Solve (G + sigma_w2 I) x_eq = b via PCG (24 capped iterations)
    for (var cg_it: u32 = 0u; cg_it < 24u; cg_it = cg_it + 1u) {
        let cg_act = s_cg_done == 0u;
        var loc_pap = 0.0;
        if (cg_act) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                var gp = 0.0;
                let row_off = g_base + j * n;
                for (var c: u32 = 0u; c < n; c = c + 1u) {
                    gp = fma(g_mats[row_off + c], s_alt_sym[c], gp);
                }
                let ap = gp + sigma_w2 * s_alt_sym[j];
                s_hard[j] = ap;
                loc_pap = fma(s_alt_sym[j], ap, loc_pap);
                j = j + 64u;
            }
        }
        s_red_f[tid] = loc_pap;
        workgroupBarrier();
        stride = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) { s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride]; }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (cg_act && tid == 0u) {
            let pap = s_red_f[0];
            if (pap <= 1e-14) { s_cg_done = 1u; s_cg_alpha = 0.0; }
            else { s_cg_alpha = s_cg_rz / pap; }
        }
        workgroupBarrier();

        var loc_rz_new = 0.0;
        var loc_r2_n = 0.0;
        if (s_cg_done == 0u) {
            let a_cg = s_cg_alpha;
            var j = tid;
            loop {
                if (j >= n) { break; }
                s_x2[j] = fma(a_cg, s_alt_sym[j], s_x2[j]);
                let r_new = s_grad[j] - a_cg * s_hard[j];
                s_grad[j] = r_new;
                let minv = 1.0 / max(s_diag_g[j] + sigma_w2, 1e-12);
                let z_new = minv * r_new;
                s_alt_delta[j] = z_new;
                loc_rz_new = fma(r_new, z_new, loc_rz_new);
                loc_r2_n = fma(r_new, r_new, loc_r2_n);
                j = j + 64u;
            }
        }
        s_red_f[tid] = loc_rz_new;
        s_red_f2[tid] = loc_r2_n;
        workgroupBarrier();
        stride = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) {
                s_red_f[tid] = s_red_f[tid] + s_red_f[tid + stride];
                s_red_f2[tid] = s_red_f2[tid] + s_red_f2[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (s_cg_done == 0u && tid == 0u) {
            let rz_new = s_red_f[0];
            if (s_red_f2[0] <= 1e-7 * s_cg_rhs_norm2 || rz_new <= 1e-14) {
                s_cg_done = 1u;
                s_cg_beta = 0.0;
            } else {
                s_cg_beta = rz_new / max(s_cg_rz, 1e-14);
                s_cg_rz = rz_new;
            }
        }
        workgroupBarrier();
        if (s_cg_done == 0u) {
            let b_cg = s_cg_beta;
            var j = tid;
            loop {
                if (j >= n) { break; }
                s_alt_sym[j] = fma(b_cg, s_alt_sym[j], s_alt_delta[j]);
                j = j + 64u;
            }
        }
        workgroupBarrier();
    }

    if (valid) {
        let out_base = sym * n * bpr;
        let mu = clamp(s_beta2, 1e-6, 1.0 - 1e-6);
        let eff_prec = min(mu / (1.0 - mu), 1e7);
        var j = tid;
        loop {
            if (j >= n) { break; }
            let z = s_x2[j] / mu;
            let hard_idx = nearest_pam_idx(cid, z);
            let g_hard = gray_code(cid, hard_idx);
            for (var b: u32 = 0u; b < bpr; b = b + 1u) {
                let shift = bpr - 1u - b;
                out_bits[out_base + j * bpr + b] = (g_hard >> shift) & 1u;
                var m1 = -1e30;
                var m0 = -1e30;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = z - pam_sym(cid, a);
                    let val = -0.5 * eff_prec * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) { m1 = max(m1, val); }
                    else { m0 = max(m0, val); }
                }
                var s1 = 0.0;
                var s0 = 0.0;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = z - pam_sym(cid, a);
                    let val = -0.5 * eff_prec * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) { s1 = s1 + exp(val - m1); }
                    else { s0 = s0 + exp(val - m0); }
                }
                out_llrs[out_base + j * bpr + b] = clamp(
                    (m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))),
                    -20.0,
                    20.0,
                );
            }
            j = j + 64u;
        }
    }
}
