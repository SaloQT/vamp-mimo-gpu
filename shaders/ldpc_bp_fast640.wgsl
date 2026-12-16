// High-Occupancy Compact All-LDS Normalized Min-Sum LDPC BP Decoder (N <= 640, E <= 2560).
//
// Uses only ~15.4 KB LDS and @workgroup_size(64) (2x higher CU occupancy than the N<=1024
// kernel on RDNA 4 / Apple Metal), uniform `workgroupUniformLoad` early exit, and single-pass
// `sign_mask: u32` check-node updates. Covers N=256/384/512 and 3GPP 5G NR BG2 K=240 (300x600)!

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
@group(0) @binding(1) var<storage, read> graph_u32: array<u32>;
@group(0) @binding(2) var<storage, read> in_llrs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_conv: array<u32>;

// ~15.4 KB total LDS -> up to 4 concurrent workgroups per 64 KB RDNA 4 CU!
var<workgroup> s_ch: array<f32, 640>;    // 2.56 KB
var<workgroup> s_post: array<f32, 640>;  // 2.56 KB
var<workgroup> s_c2v: array<f32, 2560>;  // 10.24 KB
var<workgroup> s_syn_err: atomic<u32>;
var<workgroup> s_done: u32;

@compute @workgroup_size(64)
fn ldpc_bp_fast640(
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
            v = v + 64u;
        }
        var e = tid;
        loop {
            if (e >= num_edges) { break; }
            s_c2v[e] = 0.0;
            e = e + 64u;
        }
    }
    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
    }
    workgroupBarrier();

    for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
        if (tid == 0u) {
            atomicStore(&s_syn_err, 0u);
        }
        workgroupBarrier();

        // Fused Syndrome + Check-Node pass (33% fewer LDS reads & 2 fewer barriers per iteration!)
        if (valid) {
            var c = tid;
            loop {
                if (c >= m) { break; }
                let e0 = graph_u32[c];
                let e1 = graph_u32[c + 1u];
                let deg = e1 - e0;
                var parity = 0u;
                var total_sign = 1.0;
                var min1 = 1e30;
                var min2 = 1e30;
                var min1_e = e0;
                var sign_mask = 0u;

                for (var e: u32 = e0; e < e1; e = e + 1u) {
                    let pv = s_post[graph_u32[off_ev + e]];
                    if (pv < 0.0) {
                        parity = parity ^ 1u;
                    }
                    let msg = clamp(pv - s_c2v[e], -25.0, 25.0);
                    let neg = msg < 0.0;
                    if (neg) {
                        total_sign = -total_sign;
                        let bit_i = e - e0;
                        if (bit_i < 32u) {
                            sign_mask = sign_mask | (1u << bit_i);
                        }
                    }
                    let a = abs(msg);
                    if (a < min1) {
                        min2 = min1; min1 = a; min1_e = e;
                    } else if (a < min2) {
                        min2 = a;
                    }
                }
                if (parity != 0u) {
                    atomicAdd(&s_syn_err, 1u);
                }

                let scaled1 = clamp(alpha * min1, 0.0, 25.0);
                let scaled2 = clamp(alpha * min2, 0.0, 25.0);
                if (deg <= 32u) {
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let neg = ((sign_mask >> (e - e0)) & 1u) != 0u;
                        let sgn = select(total_sign, -total_sign, neg);
                        let mag = select(scaled1, scaled2, e == min1_e);
                        s_c2v[e] = sgn * mag;
                    }
                } else {
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let msg = clamp(s_post[graph_u32[off_ev + e]] - s_c2v[e], -25.0, 25.0);
                        let sgn = select(total_sign, -total_sign, msg < 0.0);
                        let mag = select(scaled1, scaled2, e == min1_e);
                        s_c2v[e] = sgn * mag;
                    }
                }
                c = c + 64u;
            }
        }
        workgroupBarrier();

        if (tid == 0u && valid) {
            if (atomicLoad(&s_syn_err) == 0u) {
                s_done = 1u;
            }
        }
        if (workgroupUniformLoad(&s_done) != 0u) {
            break;
        }

        if (valid) {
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
                v = v + 64u;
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
            c = c + 64u;
        }
    }
    workgroupBarrier();

    if (valid) {
        let words_per_cw = (n + 31u) >> 5u;
        let out_base = cw * words_per_cw;
        var w = tid;
        loop {
            if (w >= words_per_cw) { break; }
            let v0 = w << 5u;
            var word = 0u;
            for (var b: u32 = 0u; b < 32u; b = b + 1u) {
                let v = v0 + b;
                if (v < n && s_post[v] < 0.0) {
                    word = word | (1u << b);
                }
            }
            out_bits[out_base + w] = word;
            w = w + 64u;
        }
        if (tid == 0u) {
            let ok = (s_done == 1u) || (atomicLoad(&s_syn_err) == 0u);
            out_conv[cw] = select(0u, 1u, ok);
        }
    }
}
