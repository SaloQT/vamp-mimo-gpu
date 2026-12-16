// Batched GPU Symmetric Cyclic Jacobi Eigensolver (global-memory path for 64 < n <= 128).
// Minimal LDS footprint (< 2 KB) for high occupancy on large matrices.

struct EigParams {
    n: u32,
    num_channels: u32,
    max_sweeps: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: EigParams;
@group(0) @binding(1) var<storage, read> g_mats: array<f32>;         // [num_channels, n, n]
@group(0) @binding(2) var<storage, read_write> a_work: array<f32>;   // [num_channels, n, n] scratch
@group(0) @binding(3) var<storage, read_write> v_mats: array<f32>;   // [num_channels, n, n] output
@group(0) @binding(4) var<storage, read_write> lam_vecs: array<f32>; // [num_channels, n] output

var<workgroup> s_ring: array<u32, 128>;
var<workgroup> s_p: array<u32, 64>;
var<workgroup> s_q: array<u32, 64>;
var<workgroup> s_c: array<f32, 64>;
var<workgroup> s_s: array<f32, 64>;
var<workgroup> s_rot: array<u32, 64>;
var<workgroup> s_max_off: array<f32, 64>;
var<workgroup> s_done: u32;

@compute @workgroup_size(64)
fn jacobi_eigen(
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

    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            a_work[mat_base + idx] = g_mats[mat_base + idx];
            v_mats[mat_base + idx] = select(0.0, 1.0, r == c);
            idx = idx + 64u;
        }
    }
    var k = tid;
    loop {
        if (k >= n) { break; }
        s_ring[k] = k;
        k = k + 64u;
    }
    if (tid == 0u) {
        s_done = 0u;
    }
    workgroupBarrier();

    let num_rounds = select(0u, n - 1u, n > 1u);
    for (var sweep: u32 = 0u; sweep < params.max_sweeps; sweep = sweep + 1u) {
        var sweep_max_off = 0.0;

        for (var round: u32 = 0u; round < num_rounds; round = round + 1u) {
            let is_active = valid_ch && (s_done == 0u);
            if (tid < half_n) {
                let p = s_ring[tid];
                let q = s_ring[n - 1u - tid];
                s_p[tid] = p;
                s_q[tid] = q;

                if (is_active) {
                    let apq = a_work[mat_base + p * n + q];
                    let abs_apq = abs(apq);
                    sweep_max_off = max(sweep_max_off, abs_apq);
                    if (abs_apq > 1e-6) {
                        let app = a_work[mat_base + p * n + p];
                        let aqq = a_work[mat_base + q * n + q];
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

            // Coalesced row rotations on A and V^T
            if (is_active && tid < half_n && s_rot[tid] == 1u) {
                let p = s_p[tid];
                let q = s_q[tid];
                let c = s_c[tid];
                let s = s_s[tid];
                let row_p = mat_base + p * n;
                let row_q = mat_base + q * n;
                for (var col: u32 = 0u; col < n; col = col + 1u) {
                    let apk = a_work[row_p + col];
                    let aqk = a_work[row_q + col];
                    a_work[row_p + col] = c * apk - s * aqk;
                    a_work[row_q + col] = s * apk + c * aqk;

                    let vpk = v_mats[row_p + col];
                    let vqk = v_mats[row_q + col];
                    v_mats[row_p + col] = c * vpk - s * vqk;
                    v_mats[row_q + col] = s * vpk + c * vqk;
                }
            }
            workgroupBarrier();

            if (is_active && tid < half_n && s_rot[tid] == 1u) {
                let p = s_p[tid];
                let q = s_q[tid];
                let c = s_c[tid];
                let s = s_s[tid];
                for (var row: u32 = 0u; row < n; row = row + 1u) {
                    let off = mat_base + row * n;
                    let arp = a_work[off + p];
                    let arq = a_work[off + q];
                    a_work[off + p] = c * arp - s * arq;
                    a_work[off + q] = s * arp + c * arq;
                }
                a_work[mat_base + p * n + q] = 0.0;
                a_work[mat_base + q * n + p] = 0.0;
            }
            workgroupBarrier();

            if (is_active && tid == 0u && n > 2u) {
                let last = s_ring[n - 1u];
                for (var idx_r: u32 = n - 1u; idx_r >= 2u; idx_r = idx_r - 1u) {
                    s_ring[idx_r] = s_ring[idx_r - 1u];
                }
                s_ring[1] = last;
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
        workgroupBarrier();
    }

    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= n) { break; }
            lam_vecs[vec_base + idx] = max(a_work[mat_base + idx * n + idx], 0.0);
            idx = idx + 64u;
        }
    }
    workgroupBarrier();
    if (valid_ch) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            let r = idx / n;
            let c = idx - r * n;
            if (r < c) {
                let a_val = v_mats[mat_base + r * n + c];
                let b_val = v_mats[mat_base + c * n + r];
                v_mats[mat_base + r * n + c] = b_val;
                v_mats[mat_base + c * n + r] = a_val;
            }
            idx = idx + 64u;
        }
    }
}
