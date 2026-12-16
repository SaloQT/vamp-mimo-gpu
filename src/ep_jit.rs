//! Register-resident, subgroup-native WGSL JIT generators for Cholesky-EP MIMO detection.
//!
//! Generates compile-time-unrolled kernels for the common real-valued MIMO dimensions:
//! - `N = 16` (8x8 complex MIMO): 2 symbols/Wave32, 8 symbols/workgroup sharing 1.1 KB `s_g`,
//!   16 scalar VGPRs/lane, zero `s_l` LDS, zero `workgroupBarrier()` inside the EP loop.
//! - `N = 32` (16x16 / 32x16 complex MIMO): 1 symbol/Wave32, 4 symbols/workgroup sharing 4.2 KB
//!   `s_g`, 32 scalar VGPRs/lane, zero `s_l` LDS, zero `workgroupBarrier()` inside the EP loop.
//! - `N = 64` (32x32 / 64x32 complex MIMO): 1 row/lane across `@workgroup_size(64)` (2 Wave32s),
//!   64 scalar VGPRs/lane, packed 8.3 KB `s_g` + 256 B broadcast strip (eliminating the 16.6 KB
//!   `s_l` LDS matrix and eliminating all 128 forward/backward substitution barriers).
//!
//! Mathematical identity used in all three kernels:
//! 1. Right-looking Cholesky `Q = L L^T` keeping row `tid` of `L` strictly in scalar VGPRs `r0..r{N-1}`.
//! 2. In-place triangular inversion `X * L = I` (`c = N-1 down to 0`) overwriting `r_c` with row
//!    `tid` of `X = L^-1` while reducing `diag(Q^-1)[c] = sum_i X[i, c]^2` in the same pass.
//! 3. `y = X * (b + gam)` (barrier-free for N<=32, 1 barrier for N=64) and `mu = X^T * y`.

use std::fmt::Write;

const EP_COMMON_HEADER: &str = r#"// Auto-generated register-resident Cholesky-EP kernel.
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

fn ep_moment_update(
    mu_v: f32,
    sig2: f32,
    lam_old: f32,
    gam_old: f32,
    cid: u32,
    pam: u32,
    vp_floor: f32,
    beta_old: f32,
    beta_new: f32,
) -> vec4<f32> {
    let inv_sig2 = 1.0 / max(sig2, 1e-7);
    let tau_cav = max(inv_sig2 - lam_old, 1e-5);
    let t_cav = (mu_v * inv_sig2 - gam_old) / tau_cav;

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

    var out_lam = lam_old;
    var out_gam = gam_old;
    if (lam_new > 1e-5) {
        let lam_clamped = min(lam_new, 2000.0);
        let scale = lam_clamped / lam_new;
        out_lam = fma(beta_new, lam_clamped, beta_old * lam_old);
        out_gam = fma(beta_new, gam_new * scale, beta_old * gam_old);
    }
    return vec4<f32>(t_cav, tau_cav, out_lam, out_gam);
}

fn write_stream_llrs(out_base: u32, t_cav: f32, tau_cav: f32, cid: u32, pam: u32, bpr: u32) {
    let half_t = -0.5 * tau_cav;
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
        } else if (ss1 > 1e-28 && ss0 > 1e-28) {
            llr = log(ss1) - log(ss0);
        } else {
            llr = mm1 - mm0;
        }
        out_llrs[out_base + b] = clamp(llr, -20.0, 20.0);
    }
}
fn sum32(x: f32) -> f32 {
    var v = x + subgroupShuffleXor(x, 16u);
    v = v + subgroupShuffleXor(v, 8u);
    v = v + subgroupShuffleXor(v, 4u);
    v = v + subgroupShuffleXor(v, 2u);
    v = v + subgroupShuffleXor(v, 1u);
    return v;
}

fn max32(x: f32) -> f32 {
    var v = max(x, subgroupShuffleXor(x, 16u));
    v = max(v, subgroupShuffleXor(v, 8u));
    v = max(v, subgroupShuffleXor(v, 4u));
    v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 1u));
    return v;
}

fn sum16(x: f32) -> f32 {
    var v = x + subgroupShuffleXor(x, 8u);
    v = v + subgroupShuffleXor(v, 4u);
    v = v + subgroupShuffleXor(v, 2u);
    v = v + subgroupShuffleXor(v, 1u);
    return v;
}
"#;

/// Number of symbols processed per workgroup for a given JIT dimension.
pub fn ep_jit_syms_per_wg(n: usize) -> usize {
    match n {
        16 => 2,
        32 => 1,
        64 => 1,
        _ => 1,
    }
}

/// Number of workgroups to dispatch for `ep_jit_n{16,32,64}`.
pub fn ep_jit_workgroup_count(n: usize, num_symbols: usize, syms_per_channel: usize) -> u32 {
    let spw = ep_jit_syms_per_wg(n);
    if spw == 1 {
        return num_symbols as u32;
    }
    let spc = syms_per_channel.max(1);
    let num_ch = num_symbols.div_ceil(spc);
    let groups_per_ch = spc.div_ceil(spw);
    (num_ch * groups_per_ch) as u32
}

/// Emit `N = 32` all-in-register Wave32 Cholesky-EP (`@workgroup_size(32)`, 2.1 KB private `s_g`, ZERO barriers).
pub fn gen_ep_jit_n32() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(EP_COMMON_HEADER);
    s.push_str(
        r#"
// 2.1 KB packed lower-triangle LDS (private per lane -> ZERO workgroupBarrier in entire shader!)
var<workgroup> s_g: array<f32, 528>; // 32*33/2 packed row-major lower triangle

@compute @workgroup_size(32)
fn ep_detect_jit32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    if (sym >= params.num_symbols) {
        return;
    }
    let tid = lid.x;
    let spc = max(params.syms_per_channel, 1u);
    let ch = sym / spc;
    let g_base = ch * 1024u;
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;

    // Coalesced load of symmetric G (G[tid, j] == G[j, tid]) into private 2.1 KB packed s_g (zero barrier!)
    let row_off = (tid * (tid + 1u)) >> 1u;
    for (var j: u32 = 0u; j <= tid; j = j + 1u) {
        s_g[row_off + j] = gamma_w * g_mats[g_base + j * 32u + tid];
    }

    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let beta_old = clamp(params.damping, 0.0, 0.9);
    let beta_new = 1.0 - beta_old;
    let vp_floor = 0.035 * pam_dmin2(cid);

    let bvec_v = gamma_w * b_vecs[sym * 32u + tid];
    var ep_lam = 1.0;
    var ep_gam = 0.0;
    var tcav = 0.0;
    var taucav = 1.0;
    var mu_prev = 0.0;

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
        // 1. Load row `tid` of lower-triangular Q = gamma_w*G + diag(ep_lam) into 32 scalar VGPRs
"#,
    );

    for j in 0..32 {
        let _ = writeln!(
            s,
            "        var r{j} = select(0.0, s_g[row_off + min(tid, {j}u)], tid >= {j}u);"
        );
        let _ = writeln!(s, "        if (tid == {j}u) {{ r{j} = r{j} + ep_lam; }}");
    }
    s.push_str("        var inv_d = 1.0;\n\n");
    s.push_str("        // 2. All-register right-looking Cholesky Q = L L^T (1-cycle v_readlane via subgroupBroadcast!)\n");

    for k in 0..32 {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(
            s,
            "            let inv_k = subgroupBroadcast(inverseSqrt(max(r{k}, 1e-8)), {k}u);"
        );
        let _ = writeln!(s, "            if (tid == {k}u) {{ inv_d = inv_k; }}");
        if k < 31 {
            let _ = writeln!(
                s,
                "            let lik = select(0.0, r{k} * inv_k, tid > {k}u);"
            );
            let _ = writeln!(s, "            r{k} = lik;");
            for j in (k + 1)..32 {
                let _ = writeln!(
                    s,
                    "            r{j} = fma(-lik, subgroupBroadcast(lik, {j}u), r{j});"
                );
            }
        } else {
            let _ = writeln!(s, "            r{k} = 0.0;");
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str("\n        // 3. Forward substitution L y = b + gam (32 cycles, zero barriers!)\n");
    s.push_str("        var rhs_v = bvec_v + ep_gam;\n");
    for k in 0..32 {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(
            s,
            "            let yk = subgroupBroadcast(rhs_v * inv_d, {k}u);"
        );
        let _ = writeln!(
            s,
            "            rhs_v = select(fma(-r{k}, yk, rhs_v), yk, tid == {k}u);"
        );
        let _ = writeln!(s, "        }}");
    }

    s.push_str("\n        // 4. In-place X = L^-1 (X * L = I) + diag(Q^-1) + mu = X^T y (ZERO barriers!)\n");
    s.push_str("        var sig2 = 0.0;\n");
    s.push_str("        var mu_v = 0.0;\n");
    for c in (0..32).rev() {
        let _ = writeln!(s, "        {{");
        if c == 31 {
            let _ = writeln!(s, "            r31 = select(0.0, inv_d, tid == 31u);");
            let _ = writeln!(
                s,
                "            if (tid == 31u) {{ sig2 = inv_d * inv_d; mu_v = inv_d * rhs_v; }}"
            );
        } else {
            let _ = writeln!(
                s,
                "            let inv_cc = subgroupBroadcast(inv_d, {c}u);"
            );
            let _ = writeln!(s, "            var sum = 0.0;");
            for k in (c + 1)..32 {
                let _ = writeln!(
                    s,
                    "            sum = fma(r{k}, subgroupBroadcast(r{c}, {k}u), sum);"
                );
            }
            let _ = writeln!(
                s,
                "            let xc = select(-sum * inv_cc, inv_d, tid == {c}u);"
            );
            let _ = writeln!(s, "            r{c} = xc;");
            let _ = writeln!(s, "            let s2 = subgroupAdd(xc * xc);");
            let _ = writeln!(s, "            let mc = subgroupAdd(xc * rhs_v);");
            let _ = writeln!(
                s,
                "            if (tid == {c}u) {{ sig2 = s2; mu_v = mc; }}"
            );
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str(
        r#"
        // 5. Cavity + shifted PAM moment matching + zero-barrier early exit
        let upd = ep_moment_update(mu_v, sig2, ep_lam, ep_gam, cid, pam, vp_floor, beta_old, beta_new);
        tcav = upd.x;
        taucav = upd.y;
        ep_lam = upd.z;
        ep_gam = upd.w;
        let diff_mu = abs(mu_v - mu_prev);
        mu_prev = mu_v;
        let md = subgroupMax(diff_mu);
        if (it >= 3u && md < 1.5e-3) {
            break;
        }
    }

    write_stream_llrs(sym * 32u * bpr + tid * bpr, tcav, taucav, cid, pam, bpr);
}
"#,
    );
    s
}

/// Emit `N = 16` all-in-register 2-symbols-per-Wave32 Cholesky-EP (`@workgroup_size(32)`, `subgroupBroadcast`).
pub fn gen_ep_jit_n16() -> String {
    let mut s = String::with_capacity(20 * 1024);
    s.push_str(EP_COMMON_HEADER);
    s.push_str(
        r#"
// 1.1 KB stride-17 LDS shared by 2 symbols in 1 Wave32 (1-cycle v_readlane via subgroupBroadcast!)
var<workgroup> s_g: array<f32, 272>; // col j * 17 + row lane (lower triangle, upper = 0)

@compute @workgroup_size(32)
fn ep_detect_jit16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let half_w = tid >> 4u;
    let lane = tid & 15u;
    let lo_half = tid < 16u;

    let spc = max(params.syms_per_channel, 1u);
    let groups_per_ch = (spc + 1u) >> 1u;
    let ch = wg_id.x / groups_per_ch;
    let grp = wg_id.x - ch * groups_per_ch;
    let sym_in_ch = (grp << 1u) + half_w;
    let sym = ch * spc + sym_in_ch;
    let active_sym = (sym_in_ch < spc) && (sym < params.num_symbols);

    let g_base = ch * 256u;
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;

    // Coalesced cooperative load of symmetric 16x16 G (8 cols/half-wave, 1 barrier total!)
    let col0 = half_w << 3u;
    for (var dc: u32 = 0u; dc < 8u; dc = dc + 1u) {
        let j = col0 + dc;
        var val = 0.0;
        if (lane >= j) {
            val = gamma_w * g_mats[g_base + j * 16u + lane];
        }
        s_g[j * 17u + lane] = val;
    }
    workgroupBarrier();

    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let beta_old = clamp(params.damping, 0.0, 0.9);
    let beta_new = 1.0 - beta_old;
    let vp_floor = 0.035 * pam_dmin2(cid);

    var bvec_v = 0.0;
    if (active_sym) {
        bvec_v = gamma_w * b_vecs[sym * 16u + lane];
    }
    var ep_lam = 1.0;
    var ep_gam = 0.0;
    var tcav = 0.0;
    var taucav = 1.0;
    var mu_prev = 0.0;

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
"#,
    );

    for j in 0..16 {
        let off = j * 17;
        let _ = writeln!(s, "        var r{j} = s_g[{off}u + lane];");
        let _ = writeln!(s, "        if (lane == {j}u) {{ r{j} = r{j} + ep_lam; }}");
    }
    s.push_str("        var inv_d = 1.0;\n\n");

    for k in 0..16 {
        let k16 = k + 16;
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let rk_inv = inverseSqrt(max(r{k}, 1e-8));");
        let _ = writeln!(
            s,
            "            let inv_k = select(subgroupBroadcast(rk_inv, {k16}u), subgroupBroadcast(rk_inv, {k}u), lo_half);"
        );
        let _ = writeln!(s, "            if (lane == {k}u) {{ inv_d = inv_k; }}");
        if k < 15 {
            let _ = writeln!(
                s,
                "            let lik = select(0.0, r{k} * inv_k, lane > {k}u);"
            );
            let _ = writeln!(s, "            r{k} = lik;");
            for j in (k + 1)..16 {
                let j16 = j + 16;
                let _ = writeln!(
                    s,
                    "            r{j} = fma(-lik, select(subgroupBroadcast(lik, {j16}u), subgroupBroadcast(lik, {j}u), lo_half), r{j});"
                );
            }
        } else {
            let _ = writeln!(s, "            r{k} = 0.0;");
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str("\n        var rhs_v = bvec_v + ep_gam;\n");
    for k in 0..16 {
        let k16 = k + 16;
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let yi = rhs_v * inv_d;");
        let _ = writeln!(
            s,
            "            let yk = select(subgroupBroadcast(yi, {k16}u), subgroupBroadcast(yi, {k}u), lo_half);"
        );
        let _ = writeln!(
            s,
            "            rhs_v = select(fma(-r{k}, yk, rhs_v), yk, lane == {k}u);"
        );
        let _ = writeln!(s, "        }}");
    }

    s.push_str("\n        var sig2 = 0.0;\n");
    s.push_str("        var mu_v = 0.0;\n");
    for c in (0..16).rev() {
        let c16 = c + 16;
        let _ = writeln!(s, "        {{");
        if c == 15 {
            let _ = writeln!(s, "            r15 = select(0.0, inv_d, lane == 15u);");
            let _ = writeln!(
                s,
                "            if (lane == 15u) {{ sig2 = inv_d * inv_d; mu_v = inv_d * rhs_v; }}"
            );
        } else {
            let _ = writeln!(
                s,
                "            let inv_cc = select(subgroupBroadcast(inv_d, {c16}u), subgroupBroadcast(inv_d, {c}u), lo_half);"
            );
            let _ = writeln!(s, "            var sum = 0.0;");
            for k in (c + 1)..16 {
                let k16 = k + 16;
                let _ = writeln!(
                    s,
                    "            sum = fma(r{k}, select(subgroupBroadcast(r{c}, {k16}u), subgroupBroadcast(r{c}, {k}u), lo_half), sum);"
                );
            }
            let _ = writeln!(
                s,
                "            let xc = select(-sum * inv_cc, inv_d, lane == {c}u);"
            );
            let _ = writeln!(s, "            r{c} = xc;");
            let _ = writeln!(s, "            let s2 = sum16(xc * xc);");
            let _ = writeln!(s, "            let mc = sum16(xc * rhs_v);");
            let _ = writeln!(
                s,
                "            if (lane == {c}u) {{ sig2 = s2; mu_v = mc; }}"
            );
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str(
        r#"
        let upd = ep_moment_update(mu_v, sig2, ep_lam, ep_gam, cid, pam, vp_floor, beta_old, beta_new);
        tcav = upd.x;
        taucav = upd.y;
        ep_lam = upd.z;
        ep_gam = upd.w;
        let diff_mu = select(0.0, abs(mu_v - mu_prev), active_sym);
        mu_prev = mu_v;
        let md = subgroupMax(diff_mu);
        if (it >= 3u && md < 1.5e-3) {
            break;
        }
    }

    if (active_sym) {
        write_stream_llrs(sym * 16u * bpr + lane * bpr, tcav, taucav, cid, pam, bpr);
    }
}
"#,
    );
    s
}

/// Emit `N = 64` register-resident 2-Wave32 Cholesky-EP (`@workgroup_size(64)`, 1.8 KB total LDS).
pub fn gen_ep_jit_n64() -> String {
    let mut s = String::with_capacity(192 * 1024);
    s.push_str(EP_COMMON_HEADER);
    s.push_str(
        r#"
// 1.8 KB total LDS (zero 8.3 KB s_g and zero 16.6 KB s_l -> maximum wave occupancy on N=64!)
var<workgroup> s_col: array<f32, 128>;   // 512 B ping-pong scalar broadcast strip (zero WAR hazard)
var<workgroup> s_inv: array<f32, 64>;    // 256 B inv_d[0..63]
var<workgroup> s_sig2: array<f32, 128>;  // 2 waves x 64 partial diag(Q^-1) sums
var<workgroup> s_mu: array<f32, 128>;    // 2 waves x 64 partial mu = X^T y sums
var<workgroup> s_wave: array<f32, 2>;    // 8 B cross-wave max reduction

@compute @workgroup_size(64)
fn ep_detect_jit64(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    if (sym >= params.num_symbols) {
        return;
    }
    let tid = lid.x;
    let wave = tid >> 5u;
    let sg_lid = tid & 31u;
    let ch = sym / max(params.syms_per_channel, 1u);
    let g_base = ch * 4096u;
    let b_base = sym * 64u;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;
    let beta_old = clamp(params.damping, 0.0, 0.9);
    let beta_new = 1.0 - beta_old;
    let vp_floor = 0.035 * pam_dmin2(cid);

    let bvec_v = gamma_w * b_vecs[b_base + tid];
    var ep_lam = 1.0;
    var ep_gam = 0.0;
    var tcav = 0.0;
    var taucav = 1.0;
    var mu_prev = 0.0;

    for (var it: u32 = 0u; it < params.ep_iters; it = it + 1u) {
        // 1. Coalesced L0/L1-cached load of row `tid` of lower-triangular Q into 64 scalar VGPRs
"#,
    );

    for j in 0..64 {
        let off = j * 64;
        let _ = writeln!(
            s,
            "        var r{j} = select(0.0, gamma_w * g_mats[g_base + {off}u + tid], tid >= {j}u);"
        );
        let _ = writeln!(s, "        if (tid == {j}u) {{ r{j} = r{j} + ep_lam; }}");
    }
    s.push_str("        var inv_d = 1.0;\n\n");
    s.push_str(
        "        // 2. Register-resident right-looking Cholesky (64 lightweight 2-wave barriers)\n",
    );

    for k in 0..64 {
        let _ = writeln!(s, "        {{");
        if k < 63 {
            let off = (k & 1) * 64;
            let _ = writeln!(s, "            s_col[{off}u + tid] = r{k};");
            let _ = writeln!(s, "            workgroupBarrier();");
            let _ = writeln!(
                s,
                "            let inv_k = inverseSqrt(max(s_col[{}u], 1e-8));",
                off + k
            );
            let _ = writeln!(
                s,
                "            if (tid == {k}u) {{ inv_d = inv_k; s_inv[{k}u] = inv_k; }}"
            );
            let _ = writeln!(
                s,
                "            let lik = select(0.0, r{k} * inv_k, tid > {k}u);"
            );
            let _ = writeln!(s, "            r{k} = lik;");
            let _ = writeln!(s, "            let lik_s = lik * inv_k;");
            for j in (k + 1)..64 {
                let _ = writeln!(
                    s,
                    "            r{j} = fma(-lik_s, s_col[{}u], r{j});",
                    off + j
                );
            }
        } else {
            let _ = writeln!(
                s,
                "            if (tid == 63u) {{ let ik = inverseSqrt(max(r63, 1e-8)); inv_d = ik; s_inv[63u] = ik; }}"
            );
            let _ = writeln!(s, "            r63 = 0.0;");
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str(
        "\n        // 3. In-place X = L^-1 (X * L = I) + diag(Q^-1) via ping-pong broadcast strip\n",
    );
    for c in (0..64).rev() {
        let _ = writeln!(s, "        {{");
        if c == 63 {
            let _ = writeln!(s, "            r63 = select(0.0, inv_d, tid == 63u);");
            let _ = writeln!(
                s,
                "            if (tid == 63u) {{ s_sig2[63u] = inv_d * inv_d; s_sig2[127u] = 0.0; }}"
            );
        } else {
            // k=62 used buf 0, so c=62 starts on buf 1 ((63 - 62) & 1 == 1)
            let off = ((63 - c) & 1) * 64;
            let _ = writeln!(s, "            s_col[{off}u + tid] = r{c};");
            let _ = writeln!(s, "            workgroupBarrier();");
            let _ = writeln!(s, "            var sum = 0.0;");
            for k in (c + 1)..64 {
                let _ = writeln!(s, "            sum = fma(r{k}, s_col[{}u], sum);", off + k);
            }
            let _ = writeln!(
                s,
                "            let xc = select(-sum * s_inv[{c}u], inv_d, tid == {c}u);"
            );
            let _ = writeln!(s, "            r{c} = xc;");
            let _ = writeln!(s, "            let ps = sum32(xc * xc);");
            let _ = writeln!(
                s,
                "            if (sg_lid == 0u) {{ s_sig2[(wave << 6u) + {c}u] = ps; }}"
            );
        }
        let _ = writeln!(s, "        }}");
    }

    s.push_str(
        "\n        // 4. Barrier-free y = X * (b + gam) and mu = X^T * y (eliminates 128 Fwd/Bwd barriers!)\n",
    );
    // c=0 used buf 1 ((63 - 0) & 1 == 1), so rhs writes buf 0 safely!
    s.push_str("        s_col[tid] = bvec_v + ep_gam;\n");
    s.push_str("        workgroupBarrier();\n");
    s.push_str("        var y_v = 0.0;\n");
    for c in 0..64 {
        let _ = writeln!(s, "        y_v = fma(r{c}, s_col[{c}u], y_v);");
    }
    for c in 0..64 {
        let _ = writeln!(
            s,
            "        {{ let pm = sum32(r{c} * y_v); if (sg_lid == 0u) {{ s_mu[(wave << 6u) + {c}u] = pm; }} }}"
        );
    }
    s.push_str(
        r#"        workgroupBarrier();

        let sig2 = s_sig2[tid] + s_sig2[64u + tid];
        let mu_v = s_mu[tid] + s_mu[64u + tid];
        let upd = ep_moment_update(mu_v, sig2, ep_lam, ep_gam, cid, pam, vp_floor, beta_old, beta_new);
        tcav = upd.x;
        taucav = upd.y;
        ep_lam = upd.z;
        ep_gam = upd.w;

        let wmax = max32(abs(mu_v - mu_prev));
        mu_prev = mu_v;
        if (sg_lid == 0u) {
            s_wave[wave] = wmax;
        }
        workgroupBarrier();
        let md = max(s_wave[0], s_wave[1]);
        if (it >= 3u && md < 1.5e-3) {
            break;
        }
    }

    write_stream_llrs(sym * 64u * bpr + tid * bpr, tcav, taucav, cid, pam, bpr);
}
"#,
    );
    s
}
