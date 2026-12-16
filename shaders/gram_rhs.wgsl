// Compute symmetric G = A^T A (per channel) and b = A^T y, y_norm_sq = ||y||^2.
// Includes `compute_rhs_slot` which reuses each read of A[r, j] across 7 OFDM symbols
// in registers (7x less VRAM bandwidth for batched 14-symbol slots).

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
@group(0) @binding(1) var<storage, read> a_mats: array<f32>;        // [num_channels, m, n]
@group(0) @binding(2) var<storage, read> y_vecs: array<f32>;        // [num_symbols, m]
@group(0) @binding(3) var<storage, read_write> g_mats: array<f32>;  // [num_channels, n, n]
@group(0) @binding(4) var<storage, read_write> b_vecs: array<f32>;  // [num_symbols, n]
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
    // Exploit symmetry: compute only upper triangle (n*(n+1)/2 entries) and mirror!
    // Zero-barrier L0-cached sweep keeps 100% CU occupancy with zero barrier overhead.
    let tri_total = (n * (n + 1u)) >> 1u;

    var idx = lid.x;
    loop {
        if (idx >= tri_total) {
            break;
        }
        var i = 0u;
        var rem = idx;
        loop {
            let row_len = n - i;
            if (rem < row_len) { break; }
            rem = rem - row_len;
            i = i + 1u;
        }
        let j = i + rem;
        var sum = 0.0;
        for (var r: u32 = 0u; r < m; r = r + 1u) {
            let off = a_base + r * n;
            sum = fma(a_mats[off + i], a_mats[off + j], sum);
        }
        g_mats[g_base + i * n + j] = sum;
        g_mats[g_base + j * n + i] = sum;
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

    if (valid) {
        var j = tid;
        loop {
            if (j >= n) { break; }
            var sum = 0.0;
            for (var r: u32 = 0u; r < m; r = r + 1u) {
                sum = fma(a_mats[a_base + r * n + j], y_vecs[y_base + r], sum);
            }
            b_vecs[b_base + j] = sum;
            j = j + 64u;
        }
    }

    var local_sq = 0.0;
    if (valid) {
        var r = tid;
        loop {
            if (r >= m) { break; }
            let yv = y_vecs[y_base + r];
            local_sq = fma(yv, yv, local_sq);
            r = r + 64u;
        }
    }
    wg_red[tid] = local_sq;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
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

// Channel-batched RHS: one workgroup per channel computes B = A^T @ Y in tiles of 7 symbols
// (reuses each element of A 7x in scalar registers, zero extra memory passes).
@compute @workgroup_size(64)
fn compute_rhs_slot(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ch = wg_id.x;
    if (ch >= params.num_channels) {
        return;
    }
    let tid = lid.x;
    let m = params.m;
    let n = params.n;
    let spc = params.syms_per_channel;
    let a_base = ch * m * n;
    let num_tiles = (spc + 6u) / 7u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let s0 = tile * 7u;
        let cnt = min(7u, spc - s0);
        let sym0 = ch * spc + s0;

        var j = tid;
        loop {
            if (j >= n) { break; }
            var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
            var a4 = 0.0; var a5 = 0.0; var a6 = 0.0;
            if (cnt == 7u) {
                for (var r: u32 = 0u; r < m; r = r + 1u) {
                    let av = a_mats[a_base + r * n + j];
                    a0 = fma(av, y_vecs[(sym0 + 0u) * m + r], a0);
                    a1 = fma(av, y_vecs[(sym0 + 1u) * m + r], a1);
                    a2 = fma(av, y_vecs[(sym0 + 2u) * m + r], a2);
                    a3 = fma(av, y_vecs[(sym0 + 3u) * m + r], a3);
                    a4 = fma(av, y_vecs[(sym0 + 4u) * m + r], a4);
                    a5 = fma(av, y_vecs[(sym0 + 5u) * m + r], a5);
                    a6 = fma(av, y_vecs[(sym0 + 6u) * m + r], a6);
                }
                b_vecs[(sym0 + 0u) * n + j] = a0;
                b_vecs[(sym0 + 1u) * n + j] = a1;
                b_vecs[(sym0 + 2u) * n + j] = a2;
                b_vecs[(sym0 + 3u) * n + j] = a3;
                b_vecs[(sym0 + 4u) * n + j] = a4;
                b_vecs[(sym0 + 5u) * n + j] = a5;
                b_vecs[(sym0 + 6u) * n + j] = a6;
            } else {
                for (var r: u32 = 0u; r < m; r = r + 1u) {
                    let av = a_mats[a_base + r * n + j];
                    if (0u < cnt) { a0 = fma(av, y_vecs[(sym0 + 0u) * m + r], a0); }
                    if (1u < cnt) { a1 = fma(av, y_vecs[(sym0 + 1u) * m + r], a1); }
                    if (2u < cnt) { a2 = fma(av, y_vecs[(sym0 + 2u) * m + r], a2); }
                    if (3u < cnt) { a3 = fma(av, y_vecs[(sym0 + 3u) * m + r], a3); }
                    if (4u < cnt) { a4 = fma(av, y_vecs[(sym0 + 4u) * m + r], a4); }
                    if (5u < cnt) { a5 = fma(av, y_vecs[(sym0 + 5u) * m + r], a5); }
                    if (6u < cnt) { a6 = fma(av, y_vecs[(sym0 + 6u) * m + r], a6); }
                }
                if (0u < cnt) { b_vecs[(sym0 + 0u) * n + j] = a0; }
                if (1u < cnt) { b_vecs[(sym0 + 1u) * n + j] = a1; }
                if (2u < cnt) { b_vecs[(sym0 + 2u) * n + j] = a2; }
                if (3u < cnt) { b_vecs[(sym0 + 3u) * n + j] = a3; }
                if (4u < cnt) { b_vecs[(sym0 + 4u) * n + j] = a4; }
                if (5u < cnt) { b_vecs[(sym0 + 5u) * n + j] = a5; }
                if (6u < cnt) { b_vecs[(sym0 + 6u) * n + j] = a6; }
            }
            j = j + 64u;
        }
    }
}
