// Ultra-fast All-LDS Packed-Symmetric 2x2-Block Cyclic Jacobi Eigensolver (even N <= 64).
//
// Fits BOTH packed symmetric matrix A (2080 floats = 8.3 KB) AND V^T (4096 floats = 16 KB)
// 100% inside WebGPU's 32 KB on-chip LDS (~25.4 KB total) with ZERO global VRAM traffic
// during all Jacobi sweeps!
//
// Disjoint 2x2 off-diagonal blocks B'_{u,v} = J_u^T * B_{u,v} * J_v allow all 128 threads
// to update the entire symmetric triangle AND V^T in parallel with only 2 barriers/round.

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

// ~25.4 KB total LDS (< 32 KB limit for all N <= 64!)
var<workgroup> s_a: array<f32, 2080>;    // 8.3 KB: packed upper triangle idx(a,b) = b*(b+1)/2 + a (a <= b)
var<workgroup> s_vt: array<f32, 4096>;   // 16.0 KB: V^T row-major
var<workgroup> s_p: array<u32, 32>;
var<workgroup> s_q: array<u32, 32>;
var<workgroup> s_c: array<f32, 32>;
var<workgroup> s_s: array<f32, 32>;
var<workgroup> s_rot: array<u32, 32>;
var<workgroup> s_max_off: array<f32, 128>;
var<workgroup> s_done: u32;

fn sym_idx(i: u32, j: u32) -> u32 {
    let lo = min(i, j);
    let hi = max(i, j);
    return ((hi * (hi + 1u)) >> 1u) + lo;
}

@compute @workgroup_size(128)
fn jacobi_eigen_lds(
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
    let tri_total = (n * (n + 1u)) >> 1u;

    // 1. Load upper triangle of G -> s_a (LDS), init V^T = I in s_vt (LDS)
    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            s_vt[idx] = select(0.0, 1.0, r == c);
            if (r <= c) {
                s_a[((c * (c + 1u)) >> 1u) + r] = g_mats[mat_base + idx];
            }
            idx = idx + 128u;
        }
    }
    if (tid == 0u) {
        s_done = 0u;
    }
    workgroupBarrier();

    // 2. Closed-form circle-method parallel 2x2-block sweeps entirely in LDS
    let m_mod = max(n - 1u, 1u);
    let num_rounds = select(0u, n - 1u, n > 1u);
    let num_blocks = (half_n * (half_n - 1u)) >> 1u;
    let tpp = max(128u / max(half_n, 1u), 1u);
    let my_pair = tid / tpp;
    let my_lane = tid - my_pair * tpp;
    let _tri_unused = tri_total;

    for (var sweep: u32 = 0u; sweep < params.max_sweeps; sweep = sweep + 1u) {
        var sweep_max_off = 0.0;

        for (var round: u32 = 0u; round < num_rounds; round = round + 1u) {
            let is_active = valid_ch && (s_done == 0u);

            // Compute disjoint pairs (p, q) and Jacobi angles (c, s)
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
                    let apq = s_a[sym_idx(p, q)];
                    let abs_apq = abs(apq);
                    sweep_max_off = max(sweep_max_off, abs_apq);
                    if (abs_apq > 1e-6) {
                        let app = s_a[sym_idx(p, p)];
                        let aqq = s_a[sym_idx(q, q)];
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
                        s_c[tid] = 1.0;
                        s_s[tid] = 0.0;
                        s_rot[tid] = 0u;
                    }
                } else {
                    s_c[tid] = 1.0;
                    s_s[tid] = 0.0;
                    s_rot[tid] = 0u;
                }
            }
            workgroupBarrier();

            // Simultaneous disjoint update of:
            //   (a) all half_n*(half_n-1)/2 off-diagonal 2x2 blocks B'_{u,v} = J_u^T B_{u,v} J_v
            //   (b) all half_n diagonal 2x2 blocks
            //   (c) all rows of V^T <- J^T V^T in LDS!
            if (is_active) {
                var b = tid;
                loop {
                    if (b >= num_blocks) { break; }
                    // O(1) inverse triangular index: b = v*(v-1)/2 + u, 0 <= u < v < half_n
                    var v = u32(floor(0.5 * (1.0 + sqrt(1.0 + 8.0 * f32(b)))));
                    if (((v * (v - 1u)) >> 1u) > b) { v = v - 1u; }
                    if ((((v + 1u) * v) >> 1u) <= b) { v = v + 1u; }
                    let u = b - ((v * (v - 1u)) >> 1u);

                    if ((s_rot[u] | s_rot[v]) != 0u) {
                        let p1 = s_p[u];
                        let q1 = s_q[u];
                        let p2 = s_p[v];
                        let q2 = s_q[v];
                        let c1 = s_c[u];
                        let s1 = s_s[u];
                        let c2 = s_c[v];
                        let s2 = s_s[v];

                        let i00 = sym_idx(p1, p2);
                        let i01 = sym_idx(p1, q2);
                        let i10 = sym_idx(q1, p2);
                        let i11 = sym_idx(q1, q2);

                        let a00 = s_a[i00];
                        let a01 = s_a[i01];
                        let a10 = s_a[i10];
                        let a11 = s_a[i11];

                        // T = J_u^T * A_block
                        let t00 = fma(c1, a00, -s1 * a10);
                        let t01 = fma(c1, a01, -s1 * a11);
                        let t10 = fma(s1, a00, c1 * a10);
                        let t11 = fma(s1, a01, c1 * a11);

                        // B' = T * J_v
                        s_a[i00] = fma(c2, t00, -s2 * t01);
                        s_a[i01] = fma(s2, t00, c2 * t01);
                        s_a[i10] = fma(c2, t10, -s2 * t11);
                        s_a[i11] = fma(s2, t10, c2 * t11);
                    }
                    b = b + 128u;
                }

                // Diagonal 2x2 blocks (disjoint from all off-diagonal blocks!)
                if (tid < half_n && s_rot[tid] == 1u) {
                    let p = s_p[tid];
                    let q = s_q[tid];
                    let c = s_c[tid];
                    let s = s_s[tid];
                    let ipp = sym_idx(p, p);
                    let iqq = sym_idx(q, q);
                    let ipq = sym_idx(p, q);
                    let app = s_a[ipp];
                    let aqq = s_a[iqq];
                    let apq = s_a[ipq];

                    let tpp = fma(c, app, -s * apq);
                    let tpq = fma(c, apq, -s * aqq);
                    let tqp = fma(s, app, c * apq);
                    let tqq = fma(s, apq, c * aqq);

                    s_a[ipp] = fma(c, tpp, -s * tpq);
                    s_a[iqq] = fma(s, tqp, c * tqq);
                    s_a[ipq] = 0.0;
                }

                // Update V^T <- J^T V^T in LDS (tpp=4 threads/pair at N=64!)
                if (my_pair < half_n && s_rot[my_pair] == 1u) {
                    let p = s_p[my_pair];
                    let q = s_q[my_pair];
                    let c = s_c[my_pair];
                    let s = s_s[my_pair];
                    let lp = p * n;
                    let lq = q * n;
                    var col = my_lane;
                    loop {
                        if (col >= n) { break; }
                        let vpk = s_vt[lp + col];
                        let vqk = s_vt[lq + col];
                        s_vt[lp + col] = fma(c, vpk, -s * vqk);
                        s_vt[lq + col] = fma(s, vpk, c * vqk);
                        col = col + tpp;
                    }
                }
            }
            workgroupBarrier();
        }

        // Sweep convergence check across all 128 threads
        s_max_off[tid] = sweep_max_off;
        workgroupBarrier();
        var stride = 64u;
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

    // 3. Single coalesced write of eigenvalues and V (transposed from s_vt) to VRAM
    if (valid_ch) {
        if (tid < n) {
            lam_vecs[vec_base + tid] = max(s_a[sym_idx(tid, tid)], 0.0);
        }
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            v_mats[mat_base + r * n + c] = s_vt[c * n + r];
            idx = idx + 128u;
        }
    }
}
