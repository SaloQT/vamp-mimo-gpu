// Wave32-Native Bank-Conflict-Free LDS Cholesky Expectation Propagation (N <= 32).
//
// Min-maxed single-Wave32 (`@workgroup_size(32)`, 9.6 KB LDS -> 6 WGs/CU on AMD RDNA 4):
//   - Pins `gamma_w * G` ONCE into stride-33 bank-conflict-free LDS (`ZERO` VRAM reads during iters!).
//   - Gauss-folded 1-barrier-per-step Cholesky (`inverseSqrt` delayed scaling): balances every lower-triangle
//     Schur update 100% evenly across all 32 lanes (2x fewer FMAs/thread, 3x fewer barriers, zero divisions!).
//   - 1-barrier-per-step Forward & Backward substitution with zero divisions (`s_inv_d`).
//   - 2-Level Block-Recursive `L^-1` using the unused strict upper triangle & top-right block of `s_l`
//     (zero extra LDS, 2x fewer FMAs/thread, only 2 barriers vs 64!).
//   - Single-pass shifted PAM posterior mean & variance + single-barrier convergence check + fast LLR clamp.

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
var<workgroup> s_l: array<f32, 1056>;      // 4.2 KB: Q -> L (lower) & block-recursive L^-1 (in-place!)
var<workgroup> s_bvec: array<f32, 32>;
var<workgroup> s_ep_lam: array<f32, 32>;
var<workgroup> s_ep_gam: array<f32, 32>;
var<workgroup> s_rhs: array<f32, 32>;
var<workgroup> s_mu: array<f32, 32>;
var<workgroup> s_mu_prev: array<f32, 32>;
var<workgroup> s_inv_d: array<f32, 32>;
var<workgroup> s_tcav: array<f32, 32>;
var<workgroup> s_taucav: array<f32, 32>;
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
    let half = n >> 1u;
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

        // 1. Copy lower triangle of cached gamma_w * G + diag(Lambda) into s_l
        if (valid && tid < n) {
            let row_off = tid * 33u;
            for (var c: u32 = 0u; c <= tid; c = c + 1u) {
                s_l[row_off + c] = s_g[row_off + c];
            }
            s_l[row_off + tid] = s_l[row_off + tid] + s_ep_lam[tid];
            s_rhs[tid] = s_bvec[tid] + s_ep_gam[tid];
        }
        workgroupBarrier();

        // 2. Gauss-Folded 1-Barrier-Per-Step Cholesky Q = L L^T (100% Wave32 load balance!)
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            if (valid) {
                let akk = max(s_l[k * 33u + k], 1e-8);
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
                        let lik = s_l[i * 33u + k];
                        let ljk = s_l[j * 33u + k];
                        s_l[i * 33u + j] = fma(-lik * inv_akk, ljk, s_l[i * 33u + j]);
                        u = u + 32u;
                    }
                }
            }
            workgroupBarrier();
        }

        // Finalize lower-triangular L = A_col * inv_d[k] in 1 balanced pass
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
                s_l[i * 33u + k] = s_l[i * 33u + k] * s_inv_d[k];
                u = u + 32u;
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
                    s_rhs[tid] = fma(-s_l[tid * 33u + k], yk, s_rhs[tid]);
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
                    s_rhs[tid] = fma(-s_l[k * 33u + tid], mk, s_rhs[tid]);
                }
            }
            workgroupBarrier();
        }

        // 4. 2-Level Block-Recursive Lower-Triangular Inversion L -> L^-1 (ZERO extra LDS, 2 barriers!)
        //    Step 4a: Invert BOTH half x half diagonal blocks L_11 (tid < half) & L_22 (tid >= half)
        //             simultaneously into the strict upper triangles of [0..half, 0..half] and [half..n, half..n].
        var diag_sig2 = 0.0;
        if (valid && tid < n) {
            let x_diag = s_inv_d[tid];
            diag_sig2 = x_diag * x_diag;
            let end_row = select(n, half, tid < half);
            let upper_row = tid * 33u;
            for (var i: u32 = tid + 1u; i < end_row; i = i + 1u) {
                let row_i = i * 33u;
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

        //    Step 4b: Compute T = L_21 * L_11^-1 into unused top-right block [0..half, half..n] (stored as T^T)!
        let n_bot = n - half;
        let rect_cnt = n_bot * half;
        let inv_half = 1.0 / f32(max(half, 1u));
        if (valid) {
            var u = tid;
            loop {
                if (u >= rect_cnt) { break; }
                var dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                let c = u - dr * half;   // 0 .. half - 1
                let row_l21 = (half + dr) * 33u;
                let col_x11 = c * 33u;
                var sum = s_l[row_l21 + c] * s_inv_d[c];
                for (var k: u32 = c + 1u; k < half; k = k + 1u) {
                    sum = fma(s_l[row_l21 + k], s_l[col_x11 + k], sum);
                }
                // Store T[dr, c] at s_l[c * 33 + (half + dr)] (strictly inside unused top-right block!)
                s_l[col_x11 + half + dr] = sum;
                u = u + 32u;
            }
        }
        workgroupBarrier();

        //    Step 4c: Compute X_21 = -L_22^-1 * T directly into bottom-left block [half..n, 0..half]!
        if (valid) {
            var u = tid;
            loop {
                if (u >= rect_cnt) { break; }
                var dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                let c = u - dr * half;   // 0 .. half - 1
                let i = half + dr;
                let t_col = c * 33u + half;
                var sum = s_inv_d[i] * s_l[t_col + dr];
                for (var dk: u32 = 0u; dk < dr; dk = dk + 1u) {
                    // X_22[i, half + dk] is stored in strict upper triangle at s_l[(half + dk) * 33 + i]
                    sum = fma(s_l[(half + dk) * 33u + i], s_l[t_col + dk], sum);
                }
                s_l[i * 33u + c] = -sum;
                u = u + 32u;
            }
        }
        workgroupBarrier();

        // 5. Per-stream diag(Q^-1), cavity, & 1-pass shifted PAM moment matching
        var diff_mu = 0.0;
        if (valid && tid < n) {
            var sig2 = diag_sig2;
            if (tid < half) {
                for (var i: u32 = half; i < n; i = i + 1u) {
                    let v = s_l[i * 33u + tid];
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

        if (tid == 0u && it >= 3u) {
            var md = 0.0;
            for (var i: u32 = 0u; i < n; i = i + 1u) {
                md = max(md, s_max_diff[i]);
            }
            if (md < 1.5e-3) {
                s_done = 1u;
            }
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
            if (abs(m1 - m0) > 22.5) {
                out_llrs[out_base + tid * bpr + b] = clamp(m1 - m0, -20.0, 20.0);
            } else {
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
}
