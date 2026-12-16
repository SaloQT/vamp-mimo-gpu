// Compute G = A^T A (per channel) and b = A^T y, y_norm_sq = ||y||^2 (per symbol).
// Supports arbitrary rectangular m x n channels (m >= 1, even n <= 128).

struct GramParams {
    m: u32,
    n: u32,
    num_channels: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: GramParams;
@group(0) @binding(1) var<storage, read> a_mats: array<f32>;      // [num_channels, m, n]
@group(0) @binding(2) var<storage, read> y_vecs: array<f32>;      // [num_symbols, m]
@group(0) @binding(3) var<storage, read_write> g_mats: array<f32>; // [num_channels, n, n]
@group(0) @binding(4) var<storage, read_write> b_vecs: array<f32>; // [num_symbols, n]
@group(0) @binding(5) var<storage, read_write> y_norms: array<f32>; // [num_symbols]

var<workgroup> wg_red: array<f32, 64>;

@compute @workgroup_size(64)
fn compute_gram(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    if (ch >= params.num_channels) {
        return;
    }
    let m = params.m;
    let n = params.n;
    let a_base = ch * m * n;
    let g_base = ch * n * n;
    let total = n * n;

    // Each thread computes strided entries (i, j) of G = A^T A
    var idx = lid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let i = idx / n;
        let j = idx - i * n;
        var sum = 0.0;
        for (var r: u32 = 0u; r < m; r = r + 1u) {
            sum = fma(a_mats[a_base + r * n + i], a_mats[a_base + r * n + j], sum);
        }
        g_mats[g_base + idx] = sum;
        idx = idx + 64u;
    }
}

@compute @workgroup_size(64)
fn compute_rhs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sym = wg_id.x;
    let tid = lid.x;
    let m = params.m;
    let n = params.n;
    let valid = sym < params.num_symbols;
    let ch = select(0u, sym / params.syms_per_channel, valid);
    let a_base = ch * m * n;
    let y_base = sym * m;
    let b_base = sym * n;

    // 1. b_vec[j] = sum_r A[r, j] * y[r]
    if (valid) {
        var j = tid;
        loop {
            if (j >= n) {
                break;
            }
            var sum = 0.0;
            for (var r: u32 = 0u; r < m; r = r + 1u) {
                sum = fma(a_mats[a_base + r * n + j], y_vecs[y_base + r], sum);
            }
            b_vecs[b_base + j] = sum;
            j = j + 64u;
        }
    }

    // 2. Parallel reduction for y_norm_sq = ||y||^2
    var local_sq = 0.0;
    if (valid) {
        var r = tid;
        loop {
            if (r >= m) {
                break;
            }
            let yv = y_vecs[y_base + r];
            local_sq = fma(yv, yv, local_sq);
            r = r + 64u;
        }
    }
    wg_red[tid] = local_sq;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (valid && tid == 0u) {
        y_norms[sym] = wg_red[0];
    }
}
