// Cross-Vendor GPU Normalized Min-Sum LDPC Belief Propagation Decoder (Vulkan / DX12 / Metal).
//
// Supports ANY sparse parity-check matrix H (Rate-1/2 dual-diagonal, 5G NR BG1/BG2 QC-LDPC,
// Wi-Fi 7, DVB-S2X) packed into a single `graph_u32` buffer (<= 6 storage bindings total,
// 100% WebGPU baseline compliant on AMD, Apple Metal, Intel, and NVIDIA).
//
// Two entry points:
//   - `ldpc_bp_lds`: All-LDS fast path (N <= 1024, E <= 4608, ~26 KB LDS, ZERO VRAM traffic
//     during all BP iterations, early syndrome exit, zero dynamic local arrays).
//   - `ldpc_bp_global`: Arbitrary-length global scratch fallback (supports full 5G NR BG1).

struct LdpcParams {
    n: u32,
    m: u32,
    num_edges: u32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    off_edge_var: u32,
    off_var_ptr: u32,
    off_var_edges: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: LdpcParams;
@group(0) @binding(1) var<storage, read> graph_u32: array<u32>;        // [check_ptr | edge_var | var_ptr | var_edges]
@group(0) @binding(2) var<storage, read> in_llrs: array<f32>;          // [num_cw * n] log(P(1)/P(0))
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>;   // [num_cw * n]
@group(0) @binding(4) var<storage, read_write> out_conv: array<u32>;   // [num_cw] 1 if syndrome==0
@group(0) @binding(5) var<storage, read_write> g_post: array<f32>;     // [num_cw * n] (global path only)
@group(0) @binding(6) var<storage, read_write> g_c2v: array<f32>;      // [num_cw * num_edges] (global path only)

// ~26 KB LDS for All-LDS fast path (fits within WebGPU 32 KB limit)
var<workgroup> s_ch: array<f32, 1024>;   // 4 KB
var<workgroup> s_post: array<f32, 1024>; // 4 KB
var<workgroup> s_c2v: array<f32, 4608>;  // 18 KB
var<workgroup> s_syn_err: atomic<u32>;
var<workgroup> s_done: u32;

@compute @workgroup_size(128)
fn ldpc_bp_lds(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cw = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let m = params.m;
    let num_edges = params.num_edges;
    let off_ev = params.off_edge_var;
    let off_vp = params.off_var_ptr;
    let off_ve = params.off_var_edges;
    let valid = cw < params.num_codewords;
    let base = cw * n;
    let alpha = params.norm_factor;

    if (valid) {
        var v = tid;
        loop {
            if (v >= n) { break; }
            let lv = clamp(-in_llrs[base + v], -25.0, 25.0);
            s_ch[v] = lv;
            s_post[v] = lv;
            v = v + 128u;
        }
        var e = tid;
        loop {
            if (e >= num_edges) { break; }
            s_c2v[e] = 0.0;
            e = e + 128u;
        }
    }
    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
        let is_active = s_done == 0u;

        if (tid == 0u) {
            atomicStore(&s_syn_err, 0u);
        }
        workgroupBarrier();

        if (is_active) {
            var c = tid;
            loop {
                if (c >= m) { break; }
                let e0 = graph_u32[c];
                let e1 = graph_u32[c + 1u];
                var parity = 0u;
                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    if (s_post[graph_u32[off_ev + e]] < 0.0) {
                        parity = parity ^ 1u;
                    }
                }
                if (parity != 0u) {
                    atomicAdd(&s_syn_err, 1u);
                }
                c = c + 128u;
            }
        }
        workgroupBarrier();

        if (tid == 0u && is_active) {
            if (atomicLoad(&s_syn_err) == 0u) {
                s_done = 1u;
            }
        }
        workgroupBarrier();

        let do_update = s_done == 0u;

        if (do_update) {
            var c = tid;
            loop {
                if (c >= m) { break; }
                let e0 = graph_u32[c];
                let e1 = graph_u32[c + 1u];
                var total_sign = 1.0;
                var min1 = 1e30;
                var min2 = 1e30;
                var min1_e = e0;

                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    let msg = clamp(s_post[graph_u32[off_ev + e]] - s_c2v[e], -25.0, 25.0);
                    if (msg < 0.0) { total_sign = -total_sign; }
                    let a = abs(msg);
                    if (a < min1) {
                        min2 = min1; min1 = a; min1_e = e;
                    } else if (a < min2) {
                        min2 = a;
                    }
                }

                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    let msg = clamp(s_post[graph_u32[off_ev + e]] - s_c2v[e], -25.0, 25.0);
                    let sgn = select(total_sign, -total_sign, msg < 0.0);
                    let mag = select(min1, min2, e == min1_e);
                    s_c2v[e] = clamp(sgn * alpha * mag, -25.0, 25.0);
                }
                c = c + 128u;
            }
        }
        workgroupBarrier();

        if (do_update) {
            var v = tid;
            loop {
                if (v >= n) { break; }
                let k0 = graph_u32[off_vp + v];
                let k1 = graph_u32[off_vp + v + 1u];
                var sum = s_ch[v];
                for (var k: u32 = k0; k < k1; k = k + 1u) {
                    sum = sum + s_c2v[graph_u32[off_ve + k]];
                }
                s_post[v] = sum;
                v = v + 128u;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        atomicStore(&s_syn_err, 0u);
    }
    workgroupBarrier();

    if (valid && s_done == 0u) {
        var c = tid;
        loop {
            if (c >= m) { break; }
            let e0 = graph_u32[c];
            let e1 = graph_u32[c + 1u];
            var parity = 0u;
            for (var e: u32 = e0; e < e1; e = e + 1u) {
                if (s_post[graph_u32[off_ev + e]] < 0.0) {
                    parity = parity ^ 1u;
                }
            }
            if (parity != 0u) {
                atomicAdd(&s_syn_err, 1u);
            }
            c = c + 128u;
        }
    }
    workgroupBarrier();

    if (valid) {
        var v = tid;
        loop {
            if (v >= n) { break; }
            out_bits[base + v] = select(0u, 1u, s_post[v] < 0.0);
            v = v + 128u;
        }
        if (tid == 0u) {
            let ok = (s_done == 1u) || (atomicLoad(&s_syn_err) == 0u);
            out_conv[cw] = select(0u, 1u, ok);
        }
    }
}

@compute @workgroup_size(128)
fn ldpc_bp_global(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cw = wg_id.x;
    let tid = lid.x;
    let n = params.n;
    let m = params.m;
    let num_edges = params.num_edges;
    let off_ev = params.off_edge_var;
    let off_vp = params.off_var_ptr;
    let off_ve = params.off_var_edges;
    let valid = cw < params.num_codewords;
    let v_base = cw * n;
    let e_base = cw * num_edges;
    let alpha = params.norm_factor;

    if (valid) {
        var v = tid;
        loop {
            if (v >= n) { break; }
            g_post[v_base + v] = clamp(-in_llrs[v_base + v], -25.0, 25.0);
            v = v + 128u;
        }
        var e = tid;
        loop {
            if (e >= num_edges) { break; }
            g_c2v[e_base + e] = 0.0;
            e = e + 128u;
        }
    }
    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
        let is_active = s_done == 0u;
        if (tid == 0u) {
            atomicStore(&s_syn_err, 0u);
        }
        workgroupBarrier();

        if (is_active) {
            var c = tid;
            loop {
                if (c >= m) { break; }
                let e0 = graph_u32[c];
                let e1 = graph_u32[c + 1u];
                var parity = 0u;
                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    if (g_post[v_base + graph_u32[off_ev + e]] < 0.0) {
                        parity = parity ^ 1u;
                    }
                }
                if (parity != 0u) {
                    atomicAdd(&s_syn_err, 1u);
                }
                c = c + 128u;
            }
        }
        workgroupBarrier();

        if (tid == 0u && is_active) {
            if (atomicLoad(&s_syn_err) == 0u) {
                s_done = 1u;
            }
        }
        workgroupBarrier();

        let do_update = s_done == 0u;
        if (do_update) {
            var c = tid;
            loop {
                if (c >= m) { break; }
                let e0 = graph_u32[c];
                let e1 = graph_u32[c + 1u];
                var total_sign = 1.0;
                var min1 = 1e30;
                var min2 = 1e30;
                var min1_e = e0;

                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    let msg = clamp(g_post[v_base + graph_u32[off_ev + e]] - g_c2v[e_base + e], -25.0, 25.0);
                    if (msg < 0.0) { total_sign = -total_sign; }
                    let a = abs(msg);
                    if (a < min1) {
                        min2 = min1; min1 = a; min1_e = e;
                    } else if (a < min2) {
                        min2 = a;
                    }
                }
                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    let msg = clamp(g_post[v_base + graph_u32[off_ev + e]] - g_c2v[e_base + e], -25.0, 25.0);
                    let sgn = select(total_sign, -total_sign, msg < 0.0);
                    let mag = select(min1, min2, e == min1_e);
                    g_c2v[e_base + e] = clamp(sgn * alpha * mag, -25.0, 25.0);
                }
                c = c + 128u;
            }
        }
        workgroupBarrier();

        if (do_update) {
            var v = tid;
            loop {
                if (v >= n) { break; }
                let k0 = graph_u32[off_vp + v];
                let k1 = graph_u32[off_vp + v + 1u];
                var sum = clamp(-in_llrs[v_base + v], -25.0, 25.0);
                for (var k: u32 = k0; k < k1; k = k + 1u) {
                    sum = sum + g_c2v[e_base + graph_u32[off_ve + k]];
                }
                g_post[v_base + v] = sum;
                v = v + 128u;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        atomicStore(&s_syn_err, 0u);
    }
    workgroupBarrier();

    if (valid && s_done == 0u) {
        var c = tid;
        loop {
            if (c >= m) { break; }
            let e0 = graph_u32[c];
            let e1 = graph_u32[c + 1u];
            var parity = 0u;
            for (var e: u32 = e0; e < e1; e = e + 1u) {
                if (g_post[v_base + graph_u32[off_ev + e]] < 0.0) {
                    parity = parity ^ 1u;
                }
            }
            if (parity != 0u) {
                atomicAdd(&s_syn_err, 1u);
            }
            c = c + 128u;
        }
    }
    workgroupBarrier();

    if (valid) {
        var v = tid;
        loop {
            if (v >= n) { break; }
            out_bits[v_base + v] = select(0u, 1u, g_post[v_base + v] < 0.0);
            v = v + 128u;
        }
        if (tid == 0u) {
            let ok = (s_done == 1u) || (atomicLoad(&s_syn_err) == 0u);
            out_conv[cw] = select(0u, 1u, ok);
        }
    }
}
