// Fused Clean-Room GPU VAMP + Bounded Local-ML Polish + Calibrated Soft-LLR Kernel.
//
// Pipeline per MIMO symbol vector (one 64-thread workgroup per symbol, N <= 128):
//   1. Eigen-form VAMP with condition-number-aware damping + automatic damped restart
//   2. Parallel greedy 1-coordinate discrete descent (O(N^2) capped)
//   3. Parallel pairwise 2-flip check on top-16 uncertain coordinates (120 pairs)
//   4. Parallel 2^K (up to 1024-candidate) subcube local-ML search
//   5. Noise-floor-gated, temperature-calibrated Hybrid Soft-LLR output (BPSK/QPSK/16QAM/64QAM)

struct DetectParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32, // 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM
    subcube_k: u32,        // 0..10
    sigma_w2: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: DetectParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> v_mats: array<f32>;         // [num_ch, n, n]
@group(0) @binding(3) var<storage, read> lam_vecs: array<f32>;       // [num_ch, n]
@group(0) @binding(4) var<storage, read> b_vecs: array<f32>;         // [num_sym, n]
@group(0) @binding(5) var<storage, read> y_norms: array<f32>;        // [num_sym]
@group(0) @binding(6) var<storage, read_write> out_bits: array<u32>; // [num_sym * n * bpr]
@group(0) @binding(7) var<storage, read_write> out_llrs: array<f32>; // [num_sym * n * bpr]

// ~15 KB total workgroup shared memory (fits 4 concurrent workgroups/CU on RDNA 4)
var<workgroup> s_lam: array<f32, 128>;
var<workgroup> s_bvec: array<f32, 128>;
var<workgroup> s_bproj: array<f32, 128>;
var<workgroup> s_diag_g: array<f32, 128>;

var<workgroup> s_r1: array<f32, 128>;
var<workgroup> s_r2: array<f32, 128>;
var<workgroup> s_x1: array<f32, 128>;
var<workgroup> s_x2: array<f32, 128>;
var<workgroup> s_p2: array<f32, 128>;
var<workgroup> s_tmp: array<f32, 128>;
var<workgroup> s_hard: array<f32, 128>;

var<workgroup> s_best_hard: array<f32, 128>;
var<workgroup> s_best_r1: array<f32, 128>;
var<workgroup> s_grad: array<f32, 128>;
var<workgroup> s_alt_sym: array<f32, 128>;
var<workgroup> s_alt_delta: array<f32, 128>;

var<workgroup> s_red_f: array<f32, 64>;
var<workgroup> s_red_f2: array<f32, 64>;
var<workgroup> s_red_u: array<u32, 64>;
var<workgroup> s_red_sym: array<f32, 64>;

var<workgroup> s_top_idx: array<u32, 16>;
var<workgroup> s_sub_d: array<f32, 10>;
var<workgroup> s_sub_base_idx: array<u32, 10>;
var<workgroup> s_sub_alt_idx: array<u32, 10>;
var<workgroup> s_sub_g: array<f32, 10>;
var<workgroup> s_sub_gram: array<f32, 100>;
var<workgroup> s_sub_costs: array<f32, 1024>;

// Shared scalars updated by thread 0 between barriers
var<workgroup> s_gamma1: f32;
var<workgroup> s_gamma2: f32;
var<workgroup> s_best_gamma1: f32;
var<workgroup> s_best_res: f32;
var<workgroup> s_cond: f32;
var<workgroup> s_flag: u32;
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

@compute @workgroup_size(64)
fn vamp_ml_detect(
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
    let v_base = ch * n * n;
    let lam_base = ch * n;
    let b_base = sym * n;
    let y_norm_sq = select(0.0, y_norms[sym], valid);
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);
    let gamma_w = 1.0 / sigma_w2;

    // ---------------------------------------------------------------------
    // 0. Load per-channel lam, diag(G), per-symbol b_vec; compute cond & b_proj
    // ---------------------------------------------------------------------
    var loc_lmax = 0.0;
    var loc_lmin = 1e30;
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            let lv = max(lam_vecs[lam_base + j], 0.0);
            s_lam[j] = lv;
            s_bvec[j] = b_vecs[b_base + j];
            s_diag_g[j] = g_mats[g_base + j * n + j];
            loc_lmax = max(loc_lmax, lv);
            loc_lmin = min(loc_lmin, lv);
            j = j + 64u;
        }
    }
    s_red_f[tid] = loc_lmax;
    s_red_f2[tid] = loc_lmin;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            s_red_f[tid] = max(s_red_f[tid], s_red_f[tid + stride]);
            s_red_f2[tid] = min(s_red_f2[tid], s_red_f2[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        s_cond = sqrt(s_red_f[0] / max(s_red_f2[0], 1e-6));
        s_best_res = 1e30;
        s_best_gamma1 = 1.0;
    }

    // b_proj = V^T b_vec
    if (valid) {
        var k = tid;
        loop {
            if (k >= n) { break; }
            var dot = 0.0;
            for (var r: u32 = 0u; r < n; r = r + 1u) {
                dot = fma(v_mats[v_base + r * n + k], s_bvec[r], dot);
            }
            s_bproj[k] = dot;
            k = k + 64u;
        }
    }
    workgroupBarrier();

    // ---------------------------------------------------------------------
    // 1. SVD/Eigen-form VAMP (pass 0 = main, pass 1 = gated heavily-damped restart)
    // ---------------------------------------------------------------------
    for (var pass_id: u32 = 0u; pass_id < 2u; pass_id = pass_id + 1u) {
        if (tid == 0u) {
            let need_restart = s_best_res > 1.25 * f32(m) * sigma_w2;
            let run_pass = (pass_id == 0u) || need_restart;
            s_flag = select(1u, 0u, run_pass && valid); // 0 = active, 1 = skip/done
            s_gamma1 = 1.0;
            s_gamma2 = 1.0;
        }
        if (valid) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                s_r2[j] = 0.0;
                s_r1[j] = 0.0;
                j = j + 64u;
            }
        }
        workgroupBarrier();

        let damp = select(0.45, select(0.80, 0.65, s_cond > 15.0), pass_id == 0u);
        let max_it: u32 = select(32u, 28u, pass_id == 0u);

        for (var it: u32 = 0u; it < max_it; it = it + 1u) {
            let is_active = s_flag == 0u;

            // Step A1: p2 = V^T r2, tmp[k] = gamma_w*(b_proj[k] - lam[k]*p2[k]) / d
            // Compute beta2 = 1 - alpha2 = mean(gamma_w * lam / d) directly to avoid
            // catastrophic f32 cancellation in (1 - alpha2) when gamma2 is large!
            var loc_beta2 = 0.0;
            if (is_active) {
                let g2 = s_gamma2;
                var k = tid;
                loop {
                    if (k >= n) { break; }
                    var dot = 0.0;
                    for (var r: u32 = 0u; r < n; r = r + 1u) {
                        dot = fma(v_mats[v_base + r * n + k], s_r2[r], dot);
                    }
                    s_p2[k] = dot;
                    let lv = s_lam[k];
                    let gwl = gamma_w * lv;
                    let d = gwl + g2;
                    s_tmp[k] = gamma_w * (s_bproj[k] - lv * dot) / d;
                    loc_beta2 = loc_beta2 + (gwl / d);
                    k = k + 64u;
                }
            }
            s_red_f[tid] = loc_beta2;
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

            let beta2 = clamp(s_red_f[0] / f32(n), 1e-6, 1.0 - 1e-6);
            let alpha2 = 1.0 - beta2;
            if (is_active && tid == 0u) {
                let g1_raw = clamp(s_gamma2 * beta2 / alpha2, 1e-5, 1e6);
                if (it > 0u) {
                    s_gamma1 = damp * g1_raw + (1.0 - damp) * s_gamma1;
                } else {
                    s_gamma1 = g1_raw;
                }
            }
            workgroupBarrier();

            // Step A2 + Step B: x2_hat = r2 + V*tmp -> r1 -> exact discrete MMSE denoiser
            var loc_var = 0.0;
            if (is_active) {
                let g1 = s_gamma1;
                let inv_beta2 = 1.0 / beta2;
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    var dot = 0.0;
                    let row_off = v_base + j * n;
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        dot = fma(v_mats[row_off + k], s_tmp[k], dot);
                    }
                    let x2v = s_r2[j] + dot;
                    s_x2[j] = x2v;
                    let r1_raw = s_r2[j] + dot * inv_beta2;
                    let r1v = select(r1_raw, damp * r1_raw + (1.0 - damp) * s_r1[j], it > 0u);
                    s_r1[j] = r1v;

                    // Exact discrete MMSE denoiser over PAM alphabet (pure registers, zero local arrays)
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

            // Reduce sum(var) and check convergence first; evaluate expensive G*hard only
            // on every 4th iteration, final iteration, or upon convergence!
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
            // Zero-loss skip: if s_hard == s_best_hard (and we already have a best_res),
            // then ||y - A s_hard||^2 == s_best_res exactly, so skip the G * s_hard matvec!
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
                    for (var k: u32 = 0u; k < n; k = k + 1u) {
                        gdot = fma(g_mats[row_off + k], s_hard[k], gdot);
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
    // 2. Bounded Local-ML Polish:
    //    2a. Compute exact gradient g = G x_best - b_vec
    // ---------------------------------------------------------------------
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            var dot = -s_bvec[j];
            let row_off = g_base + j * n;
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                dot = fma(g_mats[row_off + k], s_best_hard[k], dot);
            }
            s_grad[j] = dot;
            j = j + 64u;
        }
    }
    if (tid == 0u) {
        s_flag = select(1u, 0u, valid);
    }
    workgroupBarrier();

    //    2b. Greedy 1-coordinate discrete descent (capped at 48 single steps)
    for (var step_i: u32 = 0u; step_i < 48u; step_i = step_i + 1u) {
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

        stride = 32u;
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

    //    2c. Pairwise 2-flip polish among top M = min(16, n) uncertain coordinates
    if (tid == 0u) {
        s_flag = select(1u, 0u, valid);
    }
    workgroupBarrier();

    let top_m = min(16u, n);
    let num_pairs = (top_m * (top_m - 1u)) >> 1u;
    for (var pr: u32 = 0u; pr < 4u; pr = pr + 1u) {
        let is_active = s_flag == 0u;
        // Compute 1-coord margins in parallel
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

        // Thread 0 picks top_m smallest margins (O(16*N) in shared memory)
        if (is_active && tid == 0u) {
            var used: array<u32, 4>; // 128-bit bitmask
            used[0] = 0u; used[1] = 0u; used[2] = 0u; used[3] = 0u;
            for (var t: u32 = 0u; t < top_m; t = t + 1u) {
                var bj = 0u;
                var bd = 1e30;
                for (var j: u32 = 0u; j < n; j = j + 1u) {
                    let w_idx = j >> 5u;
                    let bit = 1u << (j & 31u);
                    if ((used[w_idx] & bit) == 0u && s_alt_delta[j] < bd) {
                        bd = s_alt_delta[j];
                        bj = j;
                    }
                }
                s_top_idx[t] = bj;
                used[bj >> 5u] = used[bj >> 5u] | (1u << (bj & 31u));
            }
        }
        workgroupBarrier();

        // Evaluate all pairs (a < b < top_m) in parallel across 64 threads
        var loc_pd = 0.0;
        var loc_pair_packed = 0u;
        if (is_active) {
            var p_idx = tid;
            loop {
                if (p_idx >= num_pairs) { break; }
                // Decode linear index p_idx into (a, b) with 0 <= a < b < top_m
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
                    loc_pair_packed = (ii << 8u) | jj;
                }
                p_idx = p_idx + 64u;
            }
        }
        s_red_f[tid] = loc_pd;
        s_red_u[tid] = loc_pair_packed;
        workgroupBarrier();

        stride = 32u;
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
                let ii = s_red_u[0] >> 8u;
                let jj = s_red_u[0] & 255u;
                s_best_j = s_red_u[0];
                s_best_step = s_alt_sym[ii] - s_best_hard[ii];
                s_min_sub_cost = s_alt_sym[jj] - s_best_hard[jj]; // reuse scalar for dj
                s_best_hard[ii] = s_alt_sym[ii];
                s_best_hard[jj] = s_alt_sym[jj];
            } else {
                s_flag = 1u;
            }
        }
        workgroupBarrier();

        if (s_flag == 0u) {
            let ii = s_best_j >> 8u;
            let jj = s_best_j & 255u;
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

    //    2d. Exact 2^K Subcube Local-ML Search (K <= 10 -> up to 1024 candidates in parallel!)
    // Refresh margins after pairwise polish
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
        var used: array<u32, 4>;
        used[0] = 0u; used[1] = 0u; used[2] = 0u; used[3] = 0u;
        for (var t: u32 = 0u; t < sub_k; t = t + 1u) {
            var bj = 0u;
            var bd = 1e30;
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                let w_idx = j >> 5u;
                let bit = 1u << (j & 31u);
                if ((used[w_idx] & bit) == 0u && s_alt_delta[j] < bd) {
                    bd = s_alt_delta[j];
                    bj = j;
                }
            }
            s_top_idx[t] = bj;
            s_sub_d[t] = s_alt_sym[bj] - s_best_hard[bj];
            s_sub_g[t] = s_grad[bj];
            s_sub_base_idx[t] = nearest_pam_idx(cid, s_best_hard[bj]);
            s_sub_alt_idx[t] = nearest_pam_idx(cid, s_alt_sym[bj]);
            used[bj >> 5u] = used[bj >> 5u] | (1u << (bj & 31u));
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

    // Parallel evaluation of all 2^K subcube candidates across 64 threads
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

    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride && s_red_f[tid + stride] < s_red_f[tid]) {
            s_red_f[tid] = s_red_f[tid + stride];
            s_red_u[tid] = s_red_u[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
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
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                gdot = fma(g_mats[row_off + k], s_best_hard[k], gdot);
            }
            loc_final_quad = fma(s_best_hard[j], gdot - 2.0 * s_bvec[j], loc_final_quad);
            j = j + 64u;
        }
    }
    s_red_f[tid] = loc_final_quad;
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

    let res_final = max(y_norm_sq + s_red_f[0], 0.0);
    let noise_ratio = res_final / max(f32(m) * sigma_w2, 1e-12);
    let refine_llr = valid && (sub_k > 0u) && (noise_ratio <= 1.25) && (s_cond <= 40.0);
    let sigma_eff2 = max(sigma_w2, res_final / f32(max(m, 1u)));

    // Write hard bits and base calibrated VAMP LLRs for every coordinate j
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

    // Gated subcube list Log-Sum-Exp LLR refinement (each thread handles one (loc, b) pair!)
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
