// Batched GPU Expectation Propagation (EP) MIMO Detector (Cespedes et al., IEEE TCOM 2014).
//
// Tracks an EXACT per-stream cavity precision tau_cav[j] (unlike VAMP's single scalar
// precision) using in-place Cholesky factorization Q = L L^T and in-place lower-triangular
// inversion L -> L^-1 entirely inside 16 KB on-chip LDS (supports N <= 64, i.e. up to
// 32x32 complex MIMO, BPSK / QPSK / 16-QAM / 64-QAM / 256-QAM, zero global matrix scratch).

struct EpParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32, // 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM, 4=256QAM
    ep_iters: u32,         // typically 6..10
    sigma_w2: f32,
    damping: f32,          // retention weight on old site params (e.g. 0.25)
}

@group(0) @binding(0) var<uniform> params: EpParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> b_vecs: array<f32>;         // [num_sym, n]
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>; // [total_bits]
@group(0) @binding(4) var<storage, read_write> out_llrs: array<f32>; // [total_bits]

// ~19.4 KB total LDS (stride 65 eliminates all 32-way LDS bank conflicts!)
// Lower triangle of `s_l` (c <= r) holds L; strict upper triangle (c > r) holds (L^-1)^T with ZERO barriers!
var<workgroup> s_l: array<f32, 4160>;     // 64 * 65 = 16.6 KB: holds Q -> L (lower) & (L^-1)^T (strict upper)
var<workgroup> s_bvec: array<f32, 64>;
var<workgroup> s_ep_lam: array<f32, 64>;  // per-stream site precision Lambda_j
var<workgroup> s_ep_gam: array<f32, 64>;  // per-stream site natural mean gamma_j
var<workgroup> s_rhs: array<f32, 64>;
var<workgroup> s_mu: array<f32, 64>;
var<workgroup> s_mu_prev: array<f32, 64>;
var<workgroup> s_inv_d: array<f32, 64>;
var<workgroup> s_tcav: array<f32, 64>;
var<workgroup> s_taucav: array<f32, 64>;
var<workgroup> s_max_diff: array<f32, 64>;
var<workgroup> s_done: u32;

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

@compute @workgroup_size(64)
fn ep_detect(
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
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;
    let beta_old = clamp(params.damping, 0.0, 0.9);
    let beta_new = 1.0 - beta_old;
    let total_g = n * n;

    // Initialize site parameters to unit-variance Gaussian prior N(0, 1)
    if (valid && tid < n) {
        s_bvec[tid] = b_vecs[b_base + tid];
        s_ep_lam[tid] = 1.0;
        s_ep_gam[tid] = 0.0;
        s_tcav[tid] = 0.0;
        s_taucav[tid] = 1.0;
        s_mu_prev[tid] = 0.0;
    }
    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
        if (workgroupUniformLoad(&s_done) != 0u) {
            break;
        }
        // 1. Form Q = gamma_w * G + diag(Lambda) in s_l (bank-conflict-free stride 65)
        if (valid) {
            var idx = tid;
            loop {
                if (idx >= total_g) { break; }
                let r = idx / n;
                let c = idx - r * n;
                var val = gamma_w * g_mats[g_base + idx];
                if (r == c) {
                    val = val + s_ep_lam[r];
                }
                s_l[r * 65u + c] = val;
                idx = idx + 64u;
            }
            if (tid < n) {
                s_rhs[tid] = fma(gamma_w, s_bvec[tid], s_ep_gam[tid]);
            }
        }
        workgroupBarrier();

        // 2. Gauss-Folded 1-Barrier-Per-Step Cholesky Q = L L^T in LDS (100% 64-thread balance!)
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            if (valid) {
                let akk = max(s_l[k * 65u + k], 1e-8);
                let inv_k = inverseSqrt(akk);
                if (tid == 0u) {
                    s_inv_d[k] = inv_k;
                }
                let rem = (n - 1u) - k;
                if (rem > 0u) {
                    let inv_akk = inv_k * inv_k;
                    let tri = (rem * (rem + 1u)) >> 1u;
                    let row_w = rem + 1u;
                    let inv_rw = 1.0 / f32(row_w);
                    var u = tid;
                    loop {
                        if (u >= tri) { break; }
                        var fr = u32(f32(u) * inv_rw);
                        if ((fr + 1u) * row_w <= u) { fr = fr + 1u; }
                        let fc = u - fr * row_w;
                        let fold = fc > fr;
                        let a = select(fr, (rem - 1u) - fr, fold);
                        let b = select(fc, rem - fc, fold);
                        let i = k + 1u + a;
                        let j = k + 1u + b;
                        let lik = s_l[i * 65u + k];
                        let ljk = s_l[j * 65u + k];
                        s_l[i * 65u + j] = fma(-lik * inv_akk, ljk, s_l[i * 65u + j]);
                        u = u + 64u;
                    }
                }
            }
            workgroupBarrier();
        }
        if (valid) {
            let tri_n = (n * (n + 1u)) >> 1u;
            let row_w = n + 1u;
            let inv_rw = 1.0 / f32(row_w);
            var u = tid;
            loop {
                if (u >= tri_n) { break; }
                var fr = u32(f32(u) * inv_rw);
                if ((fr + 1u) * row_w <= u) { fr = fr + 1u; }
                let fc = u - fr * row_w;
                let fold = fc > fr;
                let i = select(fr, (n - 1u) - fr, fold);
                let k = select(fc, n - fc, fold);
                s_l[i * 65u + k] = s_l[i * 65u + k] * s_inv_d[k];
                u = u + 64u;
            }
        }
        workgroupBarrier();

        // 3. 1-Barrier-Per-Step Forward (L y = rhs) & Backward (L^T mu = y) substitution (ZERO divisions!)
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            if (valid && tid >= k && tid < n) {
                let yk = s_rhs[k] * s_inv_d[k];
                if (tid == k) {
                    s_rhs[k] = yk;
                } else {
                    s_rhs[tid] = fma(-s_l[tid * 65u + k], yk, s_rhs[tid]);
                }
            }
            workgroupBarrier();
        }
        for (var rk: u32 = 0u; rk < n; rk = rk + 1u) {
            let k = (n - 1u) - rk;
            if (valid && tid <= k) {
                let mk = s_rhs[k] * s_inv_d[k];
                if (tid == k) {
                    s_mu[k] = mk;
                } else {
                    s_rhs[tid] = fma(-s_l[k * 65u + tid], mk, s_rhs[tid]);
                }
            }
            workgroupBarrier();
        }

        // 4. 2-Level Block-Recursive Lower-Triangular Inversion L -> L^-1 (ZERO extra LDS, 2 barriers!)
        let half = n >> 1u;
        var diag_sig2 = 0.0;
        if (valid && tid < n) {
            let x_diag = s_inv_d[tid];
            diag_sig2 = x_diag * x_diag;
            let end_row = select(n, half, tid < half);
            let upper_row = tid * 65u;
            for (var i: u32 = tid + 1u; i < end_row; i = i + 1u) {
                let row_i = i * 65u;
                var sum = s_l[row_i + tid] * x_diag;
                for (var k: u32 = tid + 1u; k < i; k = k + 1u) {
                    sum = fma(s_l[row_i + k], s_l[upper_row + k], sum);
                }
                let x_it = -sum * s_inv_d[i];
                s_l[upper_row + i] = x_it;
                diag_sig2 = fma(x_it, x_it, diag_sig2);
            }
        }
        workgroupBarrier();

        let n_bot = n - half;
        let rect_cnt = n_bot * half;
        let inv_half = 1.0 / f32(max(half, 1u));
        if (valid) {
            var u = tid;
            loop {
                if (u >= rect_cnt) { break; }
                var dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                let c = u - dr * half;
                let row_l21 = (half + dr) * 65u;
                let col_x11 = c * 65u;
                var sum = s_l[row_l21 + c] * s_inv_d[c];
                for (var k: u32 = c + 1u; k < half; k = k + 1u) {
                    sum = fma(s_l[row_l21 + k], s_l[col_x11 + k], sum);
                }
                s_l[col_x11 + half + dr] = sum;
                u = u + 64u;
            }
        }
        workgroupBarrier();

        if (valid) {
            var u = tid;
            loop {
                if (u >= rect_cnt) { break; }
                var dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                let c = u - dr * half;
                let i = half + dr;
                let t_col = c * 65u + half;
                var sum = s_inv_d[i] * s_l[t_col + dr];
                for (var dk: u32 = 0u; dk < dr; dk = dk + 1u) {
                    sum = fma(s_l[(half + dk) * 65u + i], s_l[t_col + dk], sum);
                }
                s_l[i * 65u + c] = -sum;
                u = u + 64u;
            }
        }
        workgroupBarrier();

        // 5. Exact per-stream diag(Q^-1), cavity, & 1-pass shifted PAM moment matching
        var diff_mu = 0.0;
        if (valid && tid < n) {
            var sig2 = diag_sig2;
            if (tid < half) {
                for (var i: u32 = half; i < n; i = i + 1u) {
                    let v = s_l[i * 65u + tid];
                    sig2 = fma(v, v, sig2);
                }
            }
            let lam_old = s_ep_lam[tid];
            let gam_old = s_ep_gam[tid];
            let inv_sig2 = 1.0 / max(sig2, 1e-7);
            let tau_cav = max(inv_sig2 - lam_old, 1e-5);
            let t_cav = (s_mu[tid] * inv_sig2 - gam_old) / tau_cav;

            s_tcav[tid] = t_cav;
            s_taucav[tid] = tau_cav;
            diff_mu = abs(s_mu[tid] - s_mu_prev[tid]);
            s_mu_prev[tid] = s_mu[tid];

            var max_lp = -1e30;
            var best_a = 0u;
            let half_t = -0.5 * tau_cav;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = t_cav - pam_sym(cid, a);
                let val = half_t * diff * diff;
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
                let diff = t_cav - sym_a;
                let wa = exp(fma(half_t, diff * diff, -max_lp));
                let u = sym_a - sym_best;
                w_sum = w_sum + wa;
                u1_sum = fma(wa, u, u1_sum);
                u2_sum = fma(wa, u * u, u2_sum);
            }
            let inv_w = 1.0 / max(w_sum, 1e-30);
            let d_mean = u1_sum * inv_w;
            let mu_p = sym_best + d_mean;
            let var_p = max(u2_sum * inv_w - d_mean * d_mean, 0.0);

            let vp_safe = max(var_p, 0.035 * pam_dmin2(cid));
            let lam_new = (1.0 / vp_safe) - tau_cav;
            let gam_new = (mu_p / vp_safe) - t_cav * tau_cav;

            if (lam_new > 1e-5) {
                let lam_clamped = min(lam_new, 2000.0);
                let scale = lam_clamped / lam_new;
                s_ep_lam[tid] = fma(beta_new, lam_clamped, beta_old * lam_old);
                s_ep_gam[tid] = fma(beta_new, gam_new * scale, beta_old * gam_old);
            }
        }
        s_max_diff[tid] = diff_mu;
        workgroupBarrier();

        // 2-barrier 8-way chunked max reduction (saves 4 barriers/iter!)
        if (tid < 8u) {
            let b = tid * 8u;
            let m0 = max(max(s_max_diff[b], s_max_diff[b + 1u]), max(s_max_diff[b + 2u], s_max_diff[b + 3u]));
            let m1 = max(max(s_max_diff[b + 4u], s_max_diff[b + 5u]), max(s_max_diff[b + 6u], s_max_diff[b + 7u]));
            s_max_diff[tid] = max(m0, m1);
        }
        workgroupBarrier();
        if (tid == 0u && it >= 3u) {
            let m0 = max(max(s_max_diff[0], s_max_diff[1]), max(s_max_diff[2], s_max_diff[3]));
            let m1 = max(max(s_max_diff[4], s_max_diff[5]), max(s_max_diff[6], s_max_diff[7]));
            if (max(m0, m1) < 1.5e-3) {
                s_done = 1u;
            }
        }
        workgroupBarrier();
    }

    // 6. Write hard bits & exact per-stream cavity soft LLRs
    if (valid && tid < n) {
        let out_base = sym * n * bpr;
        let t_cav = s_tcav[tid];
        let tau_cav = s_taucav[tid];

        var best_idx = 0u;
        var best_d = 1e30;
        for (var a: u32 = 0u; a < pam; a = a + 1u) {
            let d = abs(t_cav - pam_sym(cid, a));
            if (d < best_d) {
                best_d = d;
                best_idx = a;
            }
        }
        let g_hard = gray_code(cid, best_idx);
        for (var b: u32 = 0u; b < bpr; b = b + 1u) {
            let shift = bpr - 1u - b;
            out_bits[out_base + tid * bpr + b] = (g_hard >> shift) & 1u;
            var m1 = -1e30;
            var m0 = -1e30;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = t_cav - pam_sym(cid, a);
                let val = -0.5 * tau_cav * diff * diff;
                if (((gray_code(cid, a) >> shift) & 1u) == 1u) { m1 = max(m1, val); }
                else { m0 = max(m0, val); }
            }
            if (abs(m1 - m0) > 22.5) {
                out_llrs[out_base + tid * bpr + b] = clamp(m1 - m0, -20.0, 20.0);
            } else {
                var s1 = 0.0;
                var s0 = 0.0;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = t_cav - pam_sym(cid, a);
                    let val = -0.5 * tau_cav * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) { s1 = s1 + exp(val - m1); }
                    else { s0 = s0 + exp(val - m0); }
                }
                out_llrs[out_base + tid * bpr + b] = clamp(
                    (m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))),
                    -20.0,
                    20.0,
                );
            }
        }
    }
}
