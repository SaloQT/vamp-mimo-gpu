// Wave32-Native Bank-Conflict-Free LDS Cholesky Expectation Propagation (N <= 32).
//
// Key speedups over `ep_gpu.wgsl` (64-thread):
//   - `@workgroup_size(32)`: 1 single AMD RDNA Wave32 / NVIDIA Warp (zero cross-wave barrier stalls).
//   - Pins `gamma_w * G` ONCE into LDS (`s_g`, stride 33 -> ZERO global VRAM reads during EP iters!).
//   - Stride-33 padded `s_l[1056]` (4.2 KB) eliminates all 32-way LDS bank conflicts during Cholesky & inv!
//   - Total LDS ~9.5 KB -> up to 6 concurrent workgroups per RDNA 4 CU!
//   - Single-pass shifted PAM posterior mean & variance (2x fewer exp() calls) + uniform early exit.

struct EpParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32,
    ep_iters: u32,
    sigma_w2: f32,
    damping: f32,
}

@group(0) @binding(0) var<uniform> params: EpParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> b_vecs: array<f32>;         // [num_sym, n]
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>; // [total_bits]
@group(0) @binding(4) var<storage, read_write> out_llrs: array<f32>; // [total_bits]

// ~9.6 KB total LDS (stride 33 eliminates all 32-way LDS bank conflicts!)
var<workgroup> s_g: array<f32, 1056>;      // 4.2 KB: cached gamma_w * G
var<workgroup> s_l: array<f32, 1056>;      // 4.2 KB: in-place Q -> L -> L^-1
var<workgroup> s_bvec: array<f32, 32>;
var<workgroup> s_ep_lam: array<f32, 32>;
var<workgroup> s_ep_gam: array<f32, 32>;
var<workgroup> s_rhs: array<f32, 32>;
var<workgroup> s_mu: array<f32, 32>;
var<workgroup> s_mu_prev: array<f32, 32>;
var<workgroup> s_row_tmp: array<f32, 32>;
var<workgroup> s_tcav: array<f32, 32>;
var<workgroup> s_taucav: array<f32, 32>;
var<workgroup> s_inv_diag: f32;
var<workgroup> s_max_diff: array<f32, 32>;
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

@compute @workgroup_size(32)
fn ep_detect_fast32(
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
    let vp_floor = 0.035 * pam_dmin2(cid);

    // Load gamma_w * G ONCE into bank-conflict-free LDS (zero VRAM reads during iterations!)
    if (valid) {
        var idx = tid;
        loop {
            if (idx >= total_g) { break; }
            let r = idx / n;
            let c = idx - r * n;
            s_g[r * 33u + c] = gamma_w * g_mats[g_base + idx];
            idx = idx + 32u;
        }
        if (tid < n) {
            s_bvec[tid] = gamma_w * b_vecs[b_base + tid];
            s_ep_lam[tid] = 1.0;
            s_ep_gam[tid] = 0.0;
            s_tcav[tid] = 0.0;
            s_taucav[tid] = 1.0;
            s_mu_prev[tid] = 0.0;
        }
    }
    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
        if (workgroupUniformLoad(&s_done) != 0u) {
            break;
        }

        // 1. Copy lower triangle of cached gamma_w * G + diag(Lambda) into s_l (pure LDS!)
        if (valid && tid < n) {
            let row_off = tid * 33u;
            for (var c: u32 = 0u; c <= tid; c = c + 1u) {
                s_l[row_off + c] = s_g[row_off + c];
            }
            s_l[row_off + tid] = s_l[row_off + tid] + s_ep_lam[tid];
            s_rhs[tid] = s_bvec[tid] + s_ep_gam[tid];
        }
        workgroupBarrier();

        // 2. Parallel In-Place Cholesky Q = L L^T in bank-conflict-free LDS
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            if (valid && tid == 0u) {
                let lkk = sqrt(max(s_l[k * 33u + k], 1e-8));
                s_l[k * 33u + k] = lkk;
                s_inv_diag = 1.0 / lkk;
            }
            workgroupBarrier();

            if (valid && tid > k && tid < n) {
                s_l[tid * 33u + k] = s_l[tid * 33u + k] * s_inv_diag;
            }
            workgroupBarrier();

            if (valid && tid > k && tid < n) {
                let row_i = tid * 33u;
                let lik = s_l[row_i + k];
                for (var j: u32 = k + 1u; j <= tid; j = j + 1u) {
                    s_l[row_i + j] = fma(-lik, s_l[j * 33u + k], s_l[row_i + j]);
                }
            }
            workgroupBarrier();
        }

        // 3. Forward substitution L y = rhs, then backward substitution L^T mu = y
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            if (valid && tid == 0u) {
                s_rhs[k] = s_rhs[k] / s_l[k * 33u + k];
            }
            workgroupBarrier();
            if (valid && tid > k && tid < n) {
                s_rhs[tid] = fma(-s_l[tid * 33u + k], s_rhs[k], s_rhs[tid]);
            }
            workgroupBarrier();
        }
        for (var rk: u32 = 0u; rk < n; rk = rk + 1u) {
            let k = (n - 1u) - rk;
            if (valid && tid == 0u) {
                s_mu[k] = s_rhs[k] / s_l[k * 33u + k];
            }
            workgroupBarrier();
            if (valid && tid < k) {
                s_rhs[tid] = fma(-s_l[k * 33u + tid], s_mu[k], s_rhs[tid]);
            }
            workgroupBarrier();
        }

        // 4. In-Place Lower-Triangular Inversion L -> L^-1
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            if (valid && tid < i) {
                var sum = 0.0;
                let row_i = i * 33u;
                for (var k: u32 = tid; k < i; k = k + 1u) {
                    sum = fma(s_l[row_i + k], s_l[k * 33u + tid], sum);
                }
                s_row_tmp[tid] = -sum / s_l[row_i + i];
            }
            workgroupBarrier();

            if (valid && tid < i) {
                s_l[i * 33u + tid] = s_row_tmp[tid];
            }
            if (valid && tid == i) {
                s_l[i * 33u + i] = 1.0 / s_l[i * 33u + i];
            }
            workgroupBarrier();
        }

        // 5. Per-stream diag(Q^-1), cavity, & 1-pass shifted PAM moment matching
        var diff_mu = 0.0;
        if (valid && tid < n) {
            var sig2 = 0.0;
            for (var i: u32 = tid; i < n; i = i + 1u) {
                let v = s_l[i * 33u + tid];
                sig2 = fma(v, v, sig2);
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

            // Single-pass shifted PAM mean & variance (2x fewer exp() calls!)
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

            let vp_safe = max(var_p, vp_floor);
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

        var stride = 16u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) {
                s_max_diff[tid] = max(s_max_diff[tid], s_max_diff[tid + stride]);
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (tid == 0u && it >= 3u && s_max_diff[0] < 1.5e-3) {
            s_done = 1u;
        }
        workgroupBarrier();
    }

    // 6. Write hard bits & calibrated per-stream cavity soft LLRs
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
        let half_t = -0.5 * tau_cav;
        for (var b: u32 = 0u; b < bpr; b = b + 1u) {
            let shift = bpr - 1u - b;
            out_bits[out_base + tid * bpr + b] = (g_hard >> shift) & 1u;
            var m1 = -1e30;
            var m0 = -1e30;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = t_cav - pam_sym(cid, a);
                let val = half_t * diff * diff;
                if (((gray_code(cid, a) >> shift) & 1u) == 1u) { m1 = max(m1, val); }
                else { m0 = max(m0, val); }
            }
            var s1 = 0.0;
            var s0 = 0.0;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = t_cav - pam_sym(cid, a);
                let val = half_t * diff * diff;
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
