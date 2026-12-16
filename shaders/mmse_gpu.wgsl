// Batched GPU Linear MMSE Detector + Calibrated Post-SINR Soft LLRs.
// Uses precomputed eigenbasis (V, lam) of G = A^T A and b = A^T y.

struct DetectParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32, // 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM
    subcube_k: u32,
    sigma_w2: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: DetectParams;
@group(0) @binding(1) var<storage, read> v_mats: array<f32>;        // [num_ch, n, n]
@group(0) @binding(2) var<storage, read> lam_vecs: array<f32>;      // [num_ch, n]
@group(0) @binding(3) var<storage, read> b_vecs: array<f32>;        // [num_sym, n]
@group(0) @binding(4) var<storage, read_write> out_bits: array<u32>; // [num_sym * n * bpr]
@group(0) @binding(5) var<storage, read_write> out_llrs: array<f32>; // [num_sym * n * bpr]

var<workgroup> s_bvec: array<f32, 128>;
var<workgroup> s_bproj_inv: array<f32, 128>;
var<workgroup> s_inv_d: array<f32, 128>;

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
        // (-3, -1, +1, +3) / sqrt(5)
        let lvl = -3.0 + 2.0 * f32(idx);
        return lvl * 0.4472135955;
    }
    if (cid == 3u) {
        // (-7, -5, -3, -1, +1, +3, +5, +7) / sqrt(21)
        let lvl = -7.0 + 2.0 * f32(idx);
        return lvl * 0.2182178902;
    }
    // (-15, -13, ..., +13, +15) / sqrt(85)
    let lvl = -15.0 + 2.0 * f32(idx);
    return lvl * 0.1084652289;
}

fn gray_code(cid: u32, idx: u32) -> u32 {
    if (cid <= 1u) { return idx; }
    return idx ^ (idx >> 1u);
}

@compute @workgroup_size(64)
fn mmse_detect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let valid = sym < params.num_symbols;
    let ch = select(0u, sym / params.syms_per_channel, valid);
    let v_base = ch * n * n;
    let lam_base = ch * n;
    let b_base = sym * n;
    let cid = params.constellation_id;
    let pam = pam_size(cid);
    let bpr = bits_per_real(cid);
    let sigma_w2 = max(params.sigma_w2, 1e-12);

    // Load b_vec into shared memory
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            s_bvec[j] = b_vecs[b_base + j];
            j = j + 64u;
        }
    }
    workgroupBarrier();

    // Project b_proj = V^T b and scale by 1 / (lam + sigma_w2)
    if (valid) {
        var k = tid;
        loop {
            if (k >= n) { break; }
            var dot = 0.0;
            for (var r: u32 = 0u; r < n; r = r + 1u) {
                dot = fma(v_mats[v_base + r * n + k], s_bvec[r], dot);
            }
            let inv_d = 1.0 / (lam_vecs[lam_base + k] + sigma_w2);
            s_inv_d[k] = inv_d;
            s_bproj_inv[k] = dot * inv_d;
            k = k + 64u;
        }
    }
    workgroupBarrier();

    // Reconstruct x_eq[j], diag(G_inv)[j], hard bits, and exact post-SINR LLRs
    if (valid) {
        let out_base = sym * n * bpr;
        var j = tid;
        loop {
            if (j >= n) { break; }
            var x_eq = 0.0;
            var d_inv = 0.0;
            let row_off = v_base + j * n;
            for (var k: u32 = 0u; k < n; k = k + 1u) {
                let vjk = v_mats[row_off + k];
                x_eq = fma(vjk, s_bproj_inv[k], x_eq);
                d_inv = fma(vjk * vjk, s_inv_d[k], d_inv);
            }
            let mu = clamp(1.0 - sigma_w2 * d_inv, 1e-6, 1.0 - 1e-6);
            let z = x_eq / mu;
            let eff_prec = min(mu / (1.0 - mu), 1e7);

            // Nearest hard symbol (no dynamic-indexed local array!)
            var best_idx = 0u;
            var best_dist = 1e30;
            for (var a: u32 = 0u; a < pam; a = a + 1u) {
                let diff = z - pam_sym(cid, a);
                let d2 = diff * diff;
                if (d2 < best_dist) {
                    best_dist = d2;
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
                    let diff = z - pam_sym(cid, a);
                    let val = -0.5 * eff_prec * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) {
                        m1 = max(m1, val);
                    } else {
                        m0 = max(m0, val);
                    }
                }
                var s1 = 0.0;
                var s0 = 0.0;
                for (var a: u32 = 0u; a < pam; a = a + 1u) {
                    let diff = z - pam_sym(cid, a);
                    let val = -0.5 * eff_prec * diff * diff;
                    if (((gray_code(cid, a) >> shift) & 1u) == 1u) {
                        s1 = s1 + exp(val - m1);
                    } else {
                        s0 = s0 + exp(val - m0);
                    }
                }
                let llr = clamp((m1 + log(max(s1, 1e-30))) - (m0 + log(max(s0, 1e-30))), -20.0, 20.0);
                out_llrs[out_base + j * bpr + b] = llr;
            }
            j = j + 64u;
        }
    }
}
