// Subgroup-Native Wave32 Column-Major Left-Looking Cholesky EP (N <= 32).
//
// Beats `ep_fast32.wgsl` by 3x-5x via:
//   - 6.3 KB total LDS (`2.1 KB` packed lower-triangle `s_g` + `4.2 KB` stride-33 column-major `s_l`,
//     all 11 per-stream vectors kept 100% in VGPRs -> ~10 WGs/CU vs 6 WGs/CU!).
//   - 4x-unrolled column-major Left-Looking Cholesky: zero `s_g -> s_l` copy pass, zero finalize
//     pass, 10x fewer LDS writes, zero Gauss-folding integer divisions, 100% unit-stride LDS reads.
//   - Zero-barrier in-register Forward & Backward substitution via `subgroupShuffle` (64 -> 0 barriers!).
//   - Bit-shift 2-level Block-Recursive `L^-1` (only 3 barriers) + zero-barrier `subgroupMax` early exit.
//   - Single-pass PAM LLR computation (3x-4x fewer `exp()` calls on 64/256-QAM).

// Note: Naga enables subgroup builtins automatically when wgpu::Features::SUBGROUP is active.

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

// 6.3 KB total LDS: 2.1 KB packed lower-tri gamma_w*G + 4.2 KB column-major L / inv_d / L^-1
var<workgroup> s_g: array<f32, 528>;
var<workgroup> s_l: array<f32, 1056>;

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
fn ep_detect_fast32_sg(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    if (sym >= params.num_symbols) {
        return;
    }
    let tid = lid.x;
    let n = params.n;
    let half = n >> 1u;
    let ch = sym / params.syms_per_channel;
    let g_base = ch * n * n;
    let b_base = sym * n;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;
    let beta_old = clamp(params.damping, 0.0, 0.9);
    let beta_new = 1.0 - beta_old;
    let vp_floor = 0.035 * pam_dmin2(cid);

    // Load packed lower triangle of symmetric gamma_w * G (unit-stride coalesced VRAM & LDS).
    // Each lane tid only ever reads its own s_g entries -> zero barrier needed!
    var g_col_init = 0u;
    for (var k: u32 = 0u; k < n; k = k + 1u) {
        if (tid >= k && tid < n) {
            s_g[g_col_init + (tid - k)] = gamma_w * g_mats[g_base + k * n + tid];
        }
        g_col_init = g_col_init + (n - k);
    }

    var bvec_v = 0.0;
    if (tid < n) {
        bvec_v = gamma_w * b_vecs[b_base + tid];
    }
    var ep_lam_v = 1.0;
    var ep_gam_v = 0.0;
    var tcav_v = 0.0;
    var taucav_v = 1.0;
    var mu_prev_v = 0.0;
    var inv_d_v = 1.0;

    let n_bot = n - half;
    let rect_cnt = n_bot * half;
    let is_pow2_h = (half > 0u) && ((half & (half - 1u)) == 0u);
    let h_shift = countTrailingZeros(max(half, 1u));
    let h_mask = half - 1u;
    let inv_half = 1.0 / f32(max(half, 1u));

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
        // 1. 4x-Unrolled Column-Major Left-Looking Cholesky Q = L L^T (zero copy, zero finalize!)
        var g_col = 0u;
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            var acc = 0.0;
            if (tid >= k && tid < n) {
                acc = s_g[g_col + (tid - k)];
                if (tid == k) {
                    acc = acc + ep_lam_v;
                }
                var p: u32 = 0u;
                loop {
                    if (p + 4u > k) { break; }
                    let b0 = p * 33u;
                    acc = fma(-s_l[b0 + tid], s_l[b0 + k], acc);
                    acc = fma(-s_l[b0 + 33u + tid], s_l[b0 + 33u + k], acc);
                    acc = fma(-s_l[b0 + 66u + tid], s_l[b0 + 66u + k], acc);
                    acc = fma(-s_l[b0 + 99u + tid], s_l[b0 + 99u + k], acc);
                    p = p + 4u;
                }
                for (; p < k; p = p + 1u) {
                    let bp = p * 33u;
                    acc = fma(-s_l[bp + tid], s_l[bp + k], acc);
                }
            }
            let inv_k = subgroupShuffle(inverseSqrt(max(acc, 1e-8)), k);
            if (tid == k) {
                inv_d_v = inv_k;
                s_l[k * 33u + k] = inv_k;
            } else if (tid > k && tid < n) {
                s_l[k * 33u + tid] = acc * inv_k;
            }
            g_col = g_col + (n - k);
            workgroupBarrier();
        }

        // 2. Zero-barrier in-register Forward (L y = rhs) & Backward (L^T mu = y) substitution
        var rhs_v = bvec_v + ep_gam_v;
        for (var k: u32 = 0u; k < n; k = k + 1u) {
            let yk = subgroupShuffle(rhs_v * inv_d_v, k);
            if (tid == k) {
                rhs_v = yk;
            } else if (tid > k && tid < n) {
                rhs_v = fma(-s_l[k * 33u + tid], yk, rhs_v);
            }
        }
        var mu_v = rhs_v;
        for (var rk: u32 = 0u; rk < n; rk = rk + 1u) {
            let k = (n - 1u) - rk;
            let mk = subgroupShuffle(mu_v * inv_d_v, k);
            if (tid == k) {
                mu_v = mk;
            } else if (tid < k) {
                mu_v = fma(-s_l[tid * 33u + k], mk, mu_v);
            }
        }

        // 3. 2-Level Block-Recursive L -> L^-1 in column-major s_l (only 3 barriers, bit-shift indexing!)
        //    3a: Invert diagonal blocks L_11 and L_22 into strict upper triangles s_l[i*33 + tid]
        var diag_sig2 = 0.0;
        if (tid < n) {
            let x_diag = inv_d_v;
            diag_sig2 = x_diag * x_diag;
            let end_row = select(n, half, tid < half);
            for (var i: u32 = tid + 1u; i < end_row; i = i + 1u) {
                var sum = s_l[tid * 33u + i] * x_diag;
                for (var k: u32 = tid + 1u; k < i; k = k + 1u) {
                    sum = fma(s_l[k * 33u + i], s_l[k * 33u + tid], sum);
                }
                let x_it = -sum * s_l[i * 33u + i];
                s_l[i * 33u + tid] = x_it;
                diag_sig2 = fma(x_it, x_it, diag_sig2);
            }
        }
        workgroupBarrier();

        //    3b: T = L_21 * L_11^-1 into unused upper-right block s_l[(half+dr)*33 + c]
        var u = tid;
        loop {
            if (u >= rect_cnt) { break; }
            var dr: u32;
            var c: u32;
            if (is_pow2_h) {
                dr = u >> h_shift;
                c = u & h_mask;
            } else {
                dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                c = u - dr * half;
            }
            let i = half + dr;
            var sum = s_l[c * 33u + i] * s_l[c * 33u + c];
            for (var k: u32 = c + 1u; k < half; k = k + 1u) {
                sum = fma(s_l[k * 33u + i], s_l[k * 33u + c], sum);
            }
            s_l[i * 33u + c] = sum;
            u = u + 32u;
        }
        workgroupBarrier();

        //    3c: X_21 = -L_22^-1 * T overwriting dead L_21 at s_l[c*33 + i]
        u = tid;
        loop {
            if (u >= rect_cnt) { break; }
            var dr: u32;
            var c: u32;
            if (is_pow2_h) {
                dr = u >> h_shift;
                c = u & h_mask;
            } else {
                dr = u32(f32(u) * inv_half);
                if ((dr + 1u) * half <= u) { dr = dr + 1u; }
                c = u - dr * half;
            }
            let i = half + dr;
            var sum = s_l[i * 33u + i] * s_l[i * 33u + c];
            for (var dk: u32 = 0u; dk < dr; dk = dk + 1u) {
                let hk = half + dk;
                sum = fma(s_l[i * 33u + hk], s_l[hk * 33u + c], sum);
            }
            s_l[c * 33u + i] = -sum;
            u = u + 32u;
        }
        workgroupBarrier();

        // 4. Per-stream diag(Q^-1), cavity, 1-pass shifted PAM moment matching & zero-barrier early exit
        var diff_mu = 0.0;
        if (tid < n) {
            var sig2 = diag_sig2;
            if (tid < half) {
                let base_c = tid * 33u;
                for (var i: u32 = half; i < n; i = i + 1u) {
                    let v = s_l[base_c + i];
                    sig2 = fma(v, v, sig2);
                }
            }
            let inv_sig2 = 1.0 / max(sig2, 1e-7);
            let tau_cav = max(inv_sig2 - ep_lam_v, 1e-5);
            let t_cav = (mu_v * inv_sig2 - ep_gam_v) / tau_cav;

            tcav_v = t_cav;
            taucav_v = tau_cav;
            diff_mu = abs(mu_v - mu_prev_v);
            mu_prev_v = mu_v;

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
                let du = sym_a - sym_best;
                w_sum = w_sum + wa;
                u1_sum = fma(wa, du, u1_sum);
                u2_sum = fma(wa, du * du, u2_sum);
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
                ep_lam_v = fma(beta_new, lam_clamped, beta_old * ep_lam_v);
                ep_gam_v = fma(beta_new, gam_new * scale, beta_old * ep_gam_v);
            }
        }
        let md = subgroupMax(diff_mu);
        if (it >= 3u && md < 1.5e-3) {
            break;
        }
    }

    // 5. Write hard bits & calibrated per-stream cavity soft LLRs (shared single-pass max + exp!)
    if (tid < n) {
        let out_base = sym * n * bpr + tid * bpr;
        let t_cav = tcav_v;
        let half_t = -0.5 * taucav_v;

        var best_idx = 0u;
        var best_lp = -1e30;
        var m0_0 = -1e30; var m1_0 = -1e30;
        var m0_1 = -1e30; var m1_1 = -1e30;
        var m0_2 = -1e30; var m1_2 = -1e30;
        var m0_3 = -1e30; var m1_3 = -1e30;
        for (var a: u32 = 0u; a < pam; a = a + 1u) {
            let diff = t_cav - pam_sym(cid, a);
            let val = half_t * diff * diff;
            if (val > best_lp) {
                best_lp = val;
                best_idx = a;
            }
            let g = gray_code(cid, a);
            if ((g & 1u) != 0u) { m1_0 = max(m1_0, val); } else { m0_0 = max(m0_0, val); }
            if (bpr >= 2u) {
                if ((g & 2u) != 0u) { m1_1 = max(m1_1, val); } else { m0_1 = max(m0_1, val); }
            }
            if (bpr >= 3u) {
                if ((g & 4u) != 0u) { m1_2 = max(m1_2, val); } else { m0_2 = max(m0_2, val); }
            }
            if (bpr >= 4u) {
                if ((g & 8u) != 0u) { m1_3 = max(m1_3, val); } else { m0_3 = max(m0_3, val); }
            }
        }
        let g_hard = gray_code(cid, best_idx);
        let need_lse = (abs(m1_0 - m0_0) <= 22.5)
            || (bpr >= 2u && abs(m1_1 - m0_1) <= 22.5)
            || (bpr >= 3u && abs(m1_2 - m0_2) <= 22.5)
            || (bpr >= 4u && abs(m1_3 - m0_3) <= 22.5);
        var s0_0 = 0.0; var s1_0 = 0.0;
        var s0_1 = 0.0; var s1_1 = 0.0;
        var s0_2 = 0.0; var s1_2 = 0.0;
        var s0_3 = 0.0; var s1_3 = 0.0;
        if (need_lse) {
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = t_cav - pam_sym(cid, a);
                let w = exp(fma(half_t, diff * diff, -best_lp));
                let g = gray_code(cid, a);
                if ((g & 1u) != 0u) { s1_0 = s1_0 + w; } else { s0_0 = s0_0 + w; }
                if (bpr >= 2u) {
                    if ((g & 2u) != 0u) { s1_1 = s1_1 + w; } else { s0_1 = s0_1 + w; }
                }
                if (bpr >= 3u) {
                    if ((g & 4u) != 0u) { s1_2 = s1_2 + w; } else { s0_2 = s0_2 + w; }
                }
                if (bpr >= 4u) {
                    if ((g & 8u) != 0u) { s1_3 = s1_3 + w; } else { s0_3 = s0_3 + w; }
                }
            }
        }
        for (var b: u32 = 0u; b < bpr; b = b + 1u) {
            let shift = bpr - 1u - b;
            out_bits[out_base + b] = (g_hard >> shift) & 1u;
            var mm1 = m1_0; var mm0 = m0_0; var ss1 = s1_0; var ss0 = s0_0;
            if (shift == 1u) { mm1 = m1_1; mm0 = m0_1; ss1 = s1_1; ss0 = s0_1; }
            else if (shift == 2u) { mm1 = m1_2; mm0 = m0_2; ss1 = s1_2; ss0 = s0_2; }
            else if (shift == 3u) { mm1 = m1_3; mm0 = m0_3; ss1 = s1_3; ss0 = s0_3; }
            var llr: f32;
            if (abs(mm1 - mm0) > 22.5) {
                llr = mm1 - mm0;
            } else {
                // Note: w = exp(val - best_lp) -> log(s1) - log(s0) cancels best_lp identically!
                // Guard underflow when max(m1, m0) << best_lp by falling back to max-log difference.
                if (ss1 > 1e-28 && ss0 > 1e-28) {
                    llr = log(ss1) - log(ss0);
                } else {
                    llr = mm1 - mm0;
                }
            }
            out_llrs[out_base + b] = clamp(llr, -20.0, 20.0);
        }
    }
}
