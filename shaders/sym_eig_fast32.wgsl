// Ultra-fast All-LDS Symmetric Cyclic Jacobi Eigensolver for even N <= 32 (8x8 & 16x16 complex MIMO).
//
// Keeps BOTH working matrix A (4 KB) AND V^T (4 KB) 100% in on-chip LDS with ZERO global
// VRAM traffic during all Jacobi sweeps, uses closed-form circle-method pairing (zero ring
// array, zero rotation barrier), and cooperates across 64 threads (4 threads per pair at N=32).

struct EigParams {
    n: u32,
    num_channels: u32,
    max_sweeps: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: EigParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_channels, n, n]
@group(0) @binding(2) var<storage, read_write> v_mats: array<f32>;   // [num_channels, n, n]
@group(0) @binding(3) var<storage, read_write> lam_vecs: array<f32>; // [num_channels, n]

// Bank-conflict-free stride 33 (32 * 33 = 1056 floats = 4.2 KB each -> 0 bank conflicts on row & col access!)
var<workgroup> s_a: array<f32, 1056>;
var<workgroup> s_vt: array<f32, 1056>;
var<workgroup> s_p: array<u32, 16>;
var<workgroup> s_q: array<u32, 16>;
var<workgroup> s_c: array<f32, 16>;
var<workgroup> s_s: array<f32, 16>;
var<workgroup> s_rot: array<u32, 16>;
var<workgroup> s_max_off: array<f32, 64>;
var<workgroup> s_done: u32;

@compute @workgroup_size(64)
fn jacobi_eigen_fast32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let half_n = n >> 1u;
    let valid_ch = ch < params.num_channels;
    let mat_base = ch * n * n;
    let vec_base = ch * n;
    let total = n * n;

    // 1. Load G -> s_a (LDS), init V^T = I in s_vt (LDS)
    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            s_a[r * 33u + c] = g_mats[mat_base + idx];
            s_vt[r * 33u + c] = select(0.0, 1.0, r == c);
            idx = idx + 64u;
        }
    }
    if (tid == 0u) {
        s_done = 0u;
    }
    workgroupBarrier();

    // 2. Closed-form circle-method parallel sweeps entirely in LDS
    let m_mod = max(n - 1u, 1u);
    let num_rounds = select(0u, n - 1u, n > 1u);
    // Threads per pair: at N=32 (half_n=16), 4 threads cooperate on each pair's 32 columns!
    // At N=16 (half_n=8), 8 threads cooperate on each pair's 16 columns!
    let tpp = max(64u / max(half_n, 1u), 1u);
    let my_pair = tid / tpp;
    let my_lane = tid - my_pair * tpp;

    for (var sweep: u32 = 0u; sweep < params.max_sweeps; sweep = sweep + 1u) {
        var sweep_max_off = 0.0;

        for (var round: u32 = 0u; round < num_rounds; round = round + 1u) {
            let is_active = valid_ch && (s_done == 0u);

            // Closed-form disjoint pair (p, q) computed by tid < half_n
            if (tid < half_n) {
                var p = 0u;
                var q = 1u + round;
                if (tid > 0u) {
                    p = 1u + ((round + tid) % m_mod);
                    q = 1u + ((round + m_mod - tid) % m_mod);
                }
                s_p[tid] = p;
                s_q[tid] = q;

                if (is_active) {
                    let apq = s_a[p * 33u + q];
                    let abs_apq = abs(apq);
                    sweep_max_off = max(sweep_max_off, abs_apq);
                    if (abs_apq > 1e-6) {
                        let app = s_a[p * 33u + p];
                        let aqq = s_a[q * 33u + q];
                        let tau = (aqq - app) / (2.0 * apq);
                        let t = select(
                            -1.0 / (-tau + sqrt(1.0 + tau * tau)),
                            1.0 / (tau + sqrt(1.0 + tau * tau)),
                            tau >= 0.0,
                        );
                        let c = inverseSqrt(1.0 + t * t);
                        s_c[tid] = c;
                        s_s[tid] = t * c;
                        s_rot[tid] = 1u;
                    } else {
                        s_rot[tid] = 0u;
                    }
                } else {
                    s_rot[tid] = 0u;
                }
            }
            workgroupBarrier();

            // Left multiply in LDS: A <- J^T A and V^T <- J^T V^T (all 64 threads cooperate!)
            if (is_active && my_pair < half_n && s_rot[my_pair] == 1u) {
                let p = s_p[my_pair];
                let q = s_q[my_pair];
                let c = s_c[my_pair];
                let s = s_s[my_pair];
                let lp = p * 33u;
                let lq = q * 33u;
                var col = my_lane;
                loop {
                    if (col >= n) { break; }
                    let apk = s_a[lp + col];
                    let aqk = s_a[lq + col];
                    s_a[lp + col] = c * apk - s * aqk;
                    s_a[lq + col] = s * apk + c * aqk;

                    let vpk = s_vt[lp + col];
                    let vqk = s_vt[lq + col];
                    s_vt[lp + col] = c * vpk - s * vqk;
                    s_vt[lq + col] = s * vpk + c * vqk;
                    col = col + tpp;
                }
            }
            workgroupBarrier();

            // Right multiply in LDS: A <- A * J (all 64 threads cooperate!)
            if (is_active && my_pair < half_n && s_rot[my_pair] == 1u) {
                let p = s_p[my_pair];
                let q = s_q[my_pair];
                let c = s_c[my_pair];
                let s = s_s[my_pair];
                var row = my_lane;
                loop {
                    if (row >= n) { break; }
                    let off = row * 33u;
                    let arp = s_a[off + p];
                    let arq = s_a[off + q];
                    s_a[off + p] = c * arp - s * arq;
                    s_a[off + q] = s * arp + c * arq;
                    row = row + tpp;
                }
            }
            workgroupBarrier();

            if (is_active && tid < half_n && s_rot[tid] == 1u) {
                let p = s_p[tid];
                let q = s_q[tid];
                s_a[p * 33u + q] = 0.0;
                s_a[q * 33u + p] = 0.0;
            }
            workgroupBarrier();
        }

        s_max_off[tid] = sweep_max_off;
        workgroupBarrier();
        var stride = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) {
                s_max_off[tid] = max(s_max_off[tid], s_max_off[tid + stride]);
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (tid == 0u && s_max_off[0] < 1e-5) {
            s_done = 1u;
        }
        if (workgroupUniformLoad(&s_done) != 0u) {
            break;
        }
    }

    // 3. Single coalesced write of eigenvalues and transposed V (from s_vt) to VRAM
    if (valid_ch) {
        if (tid < n) {
            lam_vecs[vec_base + tid] = max(s_a[tid * 33u + tid], 0.0);
        }
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            v_mats[mat_base + r * n + c] = s_vt[c * 33u + r];
            idx = idx + 64u;
        }
    }
}
