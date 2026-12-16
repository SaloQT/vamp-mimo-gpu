// Lean Native `f16` Single-Codeword Layered 5G NR QC-LDPC Decoder for max-size BG1 (`Z = 288..384`, K <= 8,448).
//
// Keeps all 26 core columns x 384 lifting elements (`9,984` `f16` values) in just `19.5 KB` LDS
// (3 WGs/CU on AMD RDNA 4, strictly inside the 32 KB Vulkan/Metal/WebGPU limit!), with zero
// edge-cache VGPR bloat and 4-byte (`u32`) compressed C2V on all extension rows `r_b >= 4`.

enable f16;

const WG_SIZE: u32 = 192u;
const POST_CAP: u32 = 9984u;

struct NrQcParams {
    z: u32,
    k: u32,
    k_ldpc: u32,
    n_tx: u32,
    n_core: u32,
    m_b: u32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    llr_scale: f32,
    input_mode: u32,
    words_per_cw: u32,
    off_col_ptr: u32,
    off_col_edges: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: NrQcParams;
@group(0) @binding(1) var<storage, read> proto_u32: array<u32>;
@group(0) @binding(2) var<storage, read> in_llrs: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_conv: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_c2v: array<u32>; // [num_cw * (4 + m_b) * z]

var<workgroup> s_post: array<f16, POST_CAP>; // 19.5 KB LDS for up to BG1 Z=384 (K=8448)!
var<workgroup> s_flags: atomic<u32>;         // bit0: err, bit1: flip
var<workgroup> s_done: u32;
var<workgroup> s_need_ver: u32;

fn load_llr_scalar(cw: u32, offset: u32, valid: bool) -> f16 {
    if (!valid) {
        return 0.0h;
    }
    let idx = cw * params.n_tx + offset;
    if (params.input_mode == 0u) {
        return f16(clamp(-bitcast<f32>(in_llrs[idx]), -25.0, 25.0));
    }
    let word = in_llrs[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    let sbyte = extractBits(bitcast<i32>(word), shift, 8u);
    return f16(clamp(-f32(sbyte) * params.llr_scale, -25.0, 25.0));
}

fn unpack_ext_u32_f16(w: u32, j: u32) -> f16 {
    let m1i = (w >> 10u) & 0xFu;
    let qmag = select((w >> 15u) & 0xFFu, (w >> 23u) & 0xFFu, j == m1i);
    let mag = f16(qmag) * 0.125h;
    let out_neg = ((w >> 14u) ^ (w >> j)) & 1u;
    return select(mag, -mag, out_neg != 0u);
}

@compute @workgroup_size(WG_SIZE)
fn ldpc_qc_layered_f16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cw = wg_id.x;
    let tid = lid.x;
    let valid = cw < params.num_codewords;

    let z = params.z;
    let k = params.k;
    let k_ldpc = params.k_ldpc;
    let has_filler = k < k_ldpc;
    let n_core = params.n_core;
    let m_b = params.m_b;
    let off_edges = m_b + 1u;
    let p2z = 2u * z;
    let sys_tx = k - p2z;
    let n_par_tx = params.n_tx - sys_tx;
    let alpha_h = f16(params.norm_factor);
    let alpha_q8 = params.norm_factor * 8.0;
    let c2v_cw_base = cw * (4u + m_b) * z;
    let total_core = n_core * z;
    let total_checks = m_b * z;

    var pos = tid;
    loop {
        if (pos >= total_core) { break; }
        var lv = 0.0h;
        if (pos < p2z) {
            lv = 0.0h;
        } else if (pos < k) {
            lv = load_llr_scalar(cw, pos - p2z, valid);
        } else if (pos < k_ldpc) {
            lv = 64.0h;
        } else {
            let par_idx = pos - k_ldpc;
            if (par_idx < n_par_tx) {
                lv = load_llr_scalar(cw, sys_tx + par_idx, valid);
            }
        }
        s_post[pos] = lv;
        pos = pos + WG_SIZE;
    }

    if (tid == 0u) {
        s_done = select(1u, 0u, valid);
        atomicStore(&s_flags, 0u);
    }
    workgroupBarrier();

    if (workgroupUniformLoad(&s_done) == 0u) {
        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
            if (tid == 0u) {
                atomicStore(&s_flags, 0u);
            }
            workgroupBarrier();

            var local_err = 0u;
            var local_flip = 0u;
            let not_first = it > 0u;

            // Core rows r_b = 0..3 (deg <= 19, 8-byte SOA-coalesced f16 C2V)
            let core_rows = min(4u, m_b);
            for (var r_b: u32 = 0u; r_b < core_rows; r_b = r_b + 1u) {
                let e0 = proto_u32[r_b];
                let e1 = proto_u32[r_b + 1u];
                let row_w0 = c2v_cw_base + (r_b * 2u) * z;
                let row_w1 = row_w0 + z;

                var t = tid;
                loop {
                    if (t >= z) { break; }
                    var om0 = 0.0h; var om1 = 0.0h; var ow1 = 0u; var om1i = 0u; var otneg = 0u;
                    if (not_first) {
                        let f = unpack2x16float(g_c2v[row_w0 + t]);
                        om0 = f16(f.x);
                        om1 = f16(f.y);
                        ow1 = g_c2v[row_w1 + t];
                        om1i = (ow1 >> 19u) & 0x1Fu;
                        otneg = (ow1 >> 24u) & 1u;
                    }

                    var min1 = 1024.0h; var min2 = 1024.0h; var m1i = 0u; var smask = 0u; var tneg = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        var v = 64.0h;
                        if (!(has_filler && col_global >= k && col_global < k_ldpc)) {
                            let pv = s_post[col_global];
                            if (not_first) {
                                let mag = select(om0, om1, j == om1i);
                                let oc = select(mag, -mag, ((otneg ^ (ow1 >> j)) & 1u) != 0u);
                                v = clamp(pv - oc, -25.0h, 25.0h);
                            } else {
                                v = clamp(pv, -25.0h, 25.0h);
                            }
                        }
                        let neg = u32(v < 0.0h);
                        tneg = tneg ^ neg;
                        smask = smask | (neg << j);
                        let a = abs(v);
                        if (a < min1) {
                            min2 = min1; min1 = a; m1i = j;
                        } else if (a < min2) {
                            min2 = a;
                        }
                    }

                    let sc1 = clamp(alpha_h * min1, 0.0h, 25.0h);
                    let sc2 = clamp(alpha_h * min2, 0.0h, 25.0h);
                    g_c2v[row_w0 + t] = pack2x16float(vec2<f32>(f32(sc1), f32(sc2)));
                    g_c2v[row_w1 + t] = (smask & 0x7FFFFu) | ((m1i & 0x1Fu) << 19u) | (tneg << 24u);

                    var rpar = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        if (has_filler && col_global >= k && col_global < k_ldpc) {
                            continue;
                        }
                        let pv = s_post[col_global];
                        var oc = 0.0h;
                        if (not_first) {
                            let omag = select(om0, om1, j == om1i);
                            oc = select(omag, -omag, ((otneg ^ (ow1 >> j)) & 1u) != 0u);
                        }
                        let nmag = select(sc1, sc2, j == m1i);
                        let nc = select(nmag, -nmag, ((tneg ^ (smask >> j)) & 1u) != 0u);

                        let po = clamp(pv + (nc - oc), -1024.0h, 1024.0h);
                        let ho = u32(pv < 0.0h);
                        let hn = u32(po < 0.0h);
                        local_flip = local_flip | (ho ^ hn);
                        rpar = rpar ^ hn;
                        s_post[col_global] = po;
                    }
                    local_err = local_err | rpar;
                    t = t + WG_SIZE;
                }
                workgroupBarrier();
            }

            // Extension rows r_b = 4..m_b-1 (deg <= 10, lean 2-pass, 4-byte u32 C2V, low VGPRs!)
            for (var r_b: u32 = 4u; r_b < m_b; r_b = r_b + 1u) {
                let e0 = proto_u32[r_b];
                let e1 = proto_u32[r_b + 1u];
                let deg_core = e1 - e0;
                let row_c2v = c2v_cw_base + (4u + r_b) * z;

                var t = tid;
                loop {
                    if (t >= z) { break; }
                    var ow = 0u; var om0 = 0.0h; var om1 = 0.0h; var om1i = 0u; var otneg = 0u;
                    if (not_first) {
                        ow = g_c2v[row_c2v + t];
                        om0 = f16((ow >> 15u) & 0xFFu) * 0.125h;
                        om1 = f16((ow >> 23u) & 0xFFu) * 0.125h;
                        om1i = (ow >> 10u) & 0xFu;
                        otneg = (ow >> 14u) & 1u;
                    }

                    var min1 = 1024.0h; var min2 = 1024.0h; var m1i = 0u; var smask = 0u; var tneg = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        var v = 64.0h;
                        if (!(has_filler && col_global >= k && col_global < k_ldpc)) {
                            let pv = s_post[col_global];
                            if (not_first) {
                                let mag = select(om0, om1, j == om1i);
                                let oc = select(mag, -mag, ((otneg ^ (ow >> j)) & 1u) != 0u);
                                v = clamp(pv - oc, -25.0h, 25.0h);
                            } else {
                                v = clamp(pv, -25.0h, 25.0h);
                            }
                        }
                        let neg = u32(v < 0.0h);
                        tneg = tneg ^ neg;
                        smask = smask | (neg << j);
                        let a = abs(v);
                        if (a < min1) {
                            min2 = min1; min1 = a; m1i = j;
                        } else if (a < min2) {
                            min2 = a;
                        }
                    }

                    let par_idx = r_b * z + t;
                    let l_ext = select(0.0h, load_llr_scalar(cw, sys_tx + par_idx, valid), par_idx < n_par_tx);
                    let eneg = u32(l_ext < 0.0h);
                    tneg = tneg ^ eneg;
                    smask = smask | (eneg << deg_core);
                    let ae = abs(l_ext);
                    if (ae < min1) {
                        min2 = min1; min1 = ae; m1i = deg_core;
                    } else if (ae < min2) {
                        min2 = ae;
                    }

                    let q1 = u32(clamp(f32(min1) * alpha_q8 + 0.5, 0.0, 200.0));
                    let q2 = u32(clamp(f32(min2) * alpha_q8 + 0.5, 0.0, 200.0));
                    g_c2v[row_c2v + t] = (smask & 0x3FFu) | ((m1i & 0xFu) << 10u) | (tneg << 14u) | (q1 << 15u) | (q2 << 23u);
                    let sc1 = f16(q1) * 0.125h;
                    let sc2 = f16(q2) * 0.125h;

                    var rpar = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        if (has_filler && col_global >= k && col_global < k_ldpc) {
                            continue;
                        }
                        let pv = s_post[col_global];
                        var oc = 0.0h;
                        if (not_first) {
                            let omag = select(om0, om1, j == om1i);
                            oc = select(omag, -omag, ((otneg ^ (ow >> j)) & 1u) != 0u);
                        }
                        let nmag = select(sc1, sc2, j == m1i);
                        let nc = select(nmag, -nmag, ((tneg ^ (smask >> j)) & 1u) != 0u);

                        let po = clamp(pv + (nc - oc), -1024.0h, 1024.0h);
                        let ho = u32(pv < 0.0h);
                        let hn = u32(po < 0.0h);
                        local_flip = local_flip | (ho ^ hn);
                        rpar = rpar ^ hn;
                        s_post[col_global] = po;
                    }

                    let emag = select(sc1, sc2, deg_core == m1i);
                    let enc = select(emag, -emag, ((tneg ^ (smask >> deg_core)) & 1u) != 0u);
                    rpar = rpar ^ u32((l_ext + enc) < 0.0h);
                    local_err = local_err | rpar;
                    t = t + WG_SIZE;
                }
                workgroupBarrier();
            }

            let fmask = local_err | (local_flip << 1u);
            if (fmask != 0u) {
                atomicOr(&s_flags, fmask);
            }
            workgroupBarrier();

            if (tid == 0u) {
                let fl = atomicLoad(&s_flags);
                var nv = 0u;
                if ((fl & 3u) == 0u) {
                    s_done = 1u;
                } else if ((fl & 1u) == 0u) {
                    nv = 1u;
                }
                s_need_ver = nv;
                atomicStore(&s_flags, 0u);
            }
            let nv = workgroupUniformLoad(&s_need_ver);

            if (nv != 0u) {
                var syn = 0u;
                var chk = tid;
                loop {
                    if (chk >= total_checks) { break; }
                    let r_b = chk / z;
                    let t = chk - r_b * z;
                    let e0 = proto_u32[r_b];
                    let e1 = proto_u32[r_b + 1u];
                    let deg_core = e1 - e0;
                    var par = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        par = par ^ u32(s_post[col_b * z + idx] < 0.0h);
                    }
                    if (r_b >= 4u) {
                        let par_idx = r_b * z + t;
                        let ext = select(0.0h, load_llr_scalar(cw, sys_tx + par_idx, valid), par_idx < n_par_tx);
                        let cw_u32 = g_c2v[c2v_cw_base + (4u + r_b) * z + t];
                        let nc = unpack_ext_u32_f16(cw_u32, deg_core);
                        par = par ^ u32((ext + nc) < 0.0h);
                    }
                    syn = syn | par;
                    chk = chk + WG_SIZE;
                }
                if (syn != 0u) {
                    atomicOr(&s_flags, 1u);
                }
                workgroupBarrier();

                if (tid == 0u && atomicLoad(&s_flags) == 0u) {
                    s_done = 1u;
                }
            }
            if (workgroupUniformLoad(&s_done) != 0u) {
                break;
            }
        }
    }

    if (valid) {
        let wpc = params.words_per_cw;
        let base = cw * wpc;
        var w = tid;
        loop {
            if (w >= wpc) { break; }
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, k);
            var word = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {
                if (s_post[v] < 0.0h) {
                    word = word | (1u << (v - bit0));
                }
            }
            out_bits[base + w] = word;
            w = w + WG_SIZE;
        }
        if (tid == 0u) {
            out_conv[cw] = s_done;
        }
    }
}
