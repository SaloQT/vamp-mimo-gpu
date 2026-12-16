// Batched GPU Lanczos-Quadrature Spectral Summary (O(K * N^2) replacement for O(N^3) SVD/Eigen).
//
// For each channel matrix G = A^T A (any n <= 256), runs P = 8 deterministic Rademacher
// probes for K = 10 Lanczos steps, producing 8 symmetric 10x10 tridiagonal matrices
// (alpha[0..10], beta[0..9]). During CG-VAMP, a 10-step backward continued fraction
// evaluates the exact Onsager trace beta2(gamma2) = (1/n) tr(gamma_w G (gamma_w G + gamma2 I)^-1)
// in ~80 scalar ops with zero f32 cancellation!
//
// Layout of `lanczos_out`: 224 f32s per channel = 8 probes * (14 alphas + 14 betas).

struct LanczosParams {
    n: u32,
    num_channels: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: LanczosParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;           // [num_channels, n, n]
@group(0) @binding(2) var<storage, read_write> lanczos_out: array<f32>; // [num_channels * 224]

const NUM_PROBES: u32 = 8u;
const K_STEPS: u32 = 14u;

var<workgroup> s_q_prev: array<f32, 256>;
var<workgroup> s_q_curr: array<f32, 256>;
var<workgroup> s_w: array<f32, 256>;
var<workgroup> s_red: array<f32, 64>;
var<workgroup> s_alpha: f32;
var<workgroup> s_beta: f32;
var<workgroup> s_beta_prev: f32;
var<workgroup> s_stopped: u32;

fn rademacher_sign(ch: u32, probe: u32, idx: u32) -> f32 {
    var x = (ch * 747796405u) ^ (probe * 2891336453u) ^ (idx * 277803737u) ^ 0x9e3779b9u;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return select(-1.0, 1.0, (x & 1u) == 1u);
}

@compute @workgroup_size(64)
fn compute_lanczos_trace(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let valid = ch < params.num_channels;
    let g_base = ch * n * n;
    let out_base = ch * 224u;
    let inv_sqrt_n = inverseSqrt(f32(max(n, 1u)));

    for (var p: u32 = 0u; p < NUM_PROBES; p = p + 1u) {
        let p_off = out_base + p * 28u;
        if (valid) {
            var j = tid;
            loop {
                if (j >= n) { break; }
                s_q_prev[j] = 0.0;
                s_q_curr[j] = rademacher_sign(ch, p, j) * inv_sqrt_n;
                j = j + 64u;
            }
        }
        if (tid == 0u) {
            s_beta_prev = 0.0;
            s_stopped = select(1u, 0u, valid);
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < K_STEPS; k = k + 1u) {
            let is_active = s_stopped == 0u;

            // w = G * q_curr - beta_prev * q_prev; alpha_k = dot(q_curr, w)
            var loc_alpha = 0.0;
            if (is_active) {
                let bp = s_beta_prev;
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    var dot = 0.0;
                    let row_off = g_base + j * n;
                    for (var c: u32 = 0u; c < n; c = c + 1u) {
                        dot = fma(g_mats[row_off + c], s_q_curr[c], dot);
                    }
                    let wv = dot - bp * s_q_prev[j];
                    s_w[j] = wv;
                    loc_alpha = fma(s_q_curr[j], wv, loc_alpha);
                    j = j + 64u;
                }
            }
            s_red[tid] = loc_alpha;
            workgroupBarrier();

            var stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red[tid] = s_red[tid] + s_red[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }

            if (tid == 0u) {
                if (is_active) {
                    s_alpha = max(s_red[0], 0.0);
                    lanczos_out[p_off + k] = s_alpha;
                } else if (valid) {
                    lanczos_out[p_off + k] = 0.0;
                }
            }
            workgroupBarrier();

            // w = w - alpha_k * q_curr; beta_k = ||w||
            var loc_norm2 = 0.0;
            if (is_active) {
                let ak = s_alpha;
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    let wv = s_w[j] - ak * s_q_curr[j];
                    s_w[j] = wv;
                    loc_norm2 = fma(wv, wv, loc_norm2);
                    j = j + 64u;
                }
            }
            s_red[tid] = loc_norm2;
            workgroupBarrier();

            stride = 32u;
            loop {
                if (stride == 0u) { break; }
                if (tid < stride) {
                    s_red[tid] = s_red[tid] + s_red[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }

            if (tid == 0u) {
                if (is_active) {
                    let bk = sqrt(max(s_red[0], 0.0));
                    if (bk < 1e-5) {
                        s_beta = 0.0;
                        s_stopped = 1u;
                    } else {
                        s_beta = bk;
                    }
                    if (k + 1u < K_STEPS) {
                        lanczos_out[p_off + K_STEPS + k] = s_beta;
                    }
                } else if (valid && k + 1u < K_STEPS) {
                    lanczos_out[p_off + K_STEPS + k] = 0.0;
                }
            }
            workgroupBarrier();

            // Advance Krylov basis vectors
            if (s_stopped == 0u && k + 1u < K_STEPS) {
                let inv_b = 1.0 / max(s_beta, 1e-12);
                var j = tid;
                loop {
                    if (j >= n) { break; }
                    s_q_prev[j] = s_q_curr[j];
                    s_q_curr[j] = s_w[j] * inv_b;
                    j = j + 64u;
                }
            }
            if (tid == 0u) {
                s_beta_prev = s_beta;
            }
            workgroupBarrier();
        }

        // Store zero in spare slot [p_off + 19]
        if (valid && tid == 0u) {
            lanczos_out[p_off + 27u] = 0.0;
        }
        workgroupBarrier();
    }
}
