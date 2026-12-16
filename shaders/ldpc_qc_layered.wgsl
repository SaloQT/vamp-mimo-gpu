// Cross-Vendor Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC Decoder (BG1 & BG2).
//
// Exploits the exact 3GPP TS 38.212 Raptor-like quasi-cyclic structure:
//   - Only the core columns (26 for BG1, 14 for BG2) live in on-chip LDS (`s_post`).
//   - Degree-1 extension parity columns (r_b >= 4) stream directly with 100% coalesced reads.
//   - Packs 2 codewords per workgroup into `u32` via hardware `pack2x16float`/`unpack2x16float`
//     (zero extensions, 100% standard WebGPU/Vulkan/Metal/DX12, SIMD-in-a-register `vec2<f32>`).
//   - Stores compressed check-to-variable messages in a single 128-bit `vec4<u32>` per `(r_b, t)`
//     (full IEEE f16 min1/min2 + 19-bit sign mask + 5-bit min1_idx + parity bit for 2 codewords).
//   - Horizontal row-layered Normalized Min-Sum converges in ~2x fewer iterations than flooded BP.
//   - Accepts compact rate-matched `n_tx` LLRs directly (zero host 2*Z / filler expansion) in
//     either `f32` (`input_mode == 0`) or 4x-packed `i8` (`input_mode == 1`) format.
//   - Zero dynamic-indexed function-local arrays (AMD RDNA 4 SPIR-V safe).

const WG_SIZE: u32 = 192u;
const POST_CAP: u32 = 6656u;

struct NrQcParams {
    z: u32,
    k: u32,
    k_ldpc: u32,
    n_tx: u32,
    n_core: u32,       // 26 (BG1) or 14 (BG2)
    m_b: u32,          // Active base-graph parity rows (4..46 BG1, 4..42 BG2)
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    llr_scale: f32,    // Used when input_mode == 1 (i8 -> f32 scale)
    input_mode: u32,   // 0 = f32 LLRs, 1 = packed i8 LLRs (4 per u32)
    words_per_cw: u32, // ceil(k / 32)
    off_col_ptr: u32,
    off_col_edges: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: NrQcParams;
@group(0) @binding(1) var<storage, read> proto_u32: array<u32>;      // [row_ptr[0..=m_b] | packed (col_b | sh<<8)]
@group(0) @binding(2) var<storage, read> in_llrs: array<u32>;        // f32 bitcast or 4x i8 packed
@group(0) @binding(3) var<storage, read_write> out_bits: array<u32>; // [num_cw * words_per_cw] packed info bits
@group(0) @binding(4) var<storage, read_write> out_conv: array<u32>; // [num_cw] 1 if syndrome == 0
@group(0) @binding(5) var<storage, read_write> g_c2v: array<vec4<u32>>; // [num_pairs * m_b * z]

// Double-codeword packed f16 core posterior LLRs in LDS (`s_post[col_b * z + t]`)
var<workgroup> s_post: array<u32, POST_CAP>;
var<workgroup> s_flags: atomic<u32>; // bit0: err0, bit1: flip0, bit2: err1, bit3: flip1
var<workgroup> s_done0: u32;
var<workgroup> s_done1: u32;
var<workgroup> s_both_done: u32;
var<workgroup> s_need_ver: u32;

fn load_llr_scalar(cw: u32, offset: u32, valid: bool) -> f32 {
    if (!valid) {
        return 0.0;
    }
    let idx = cw * params.n_tx + offset;
    if (params.input_mode == 0u) {
        return clamp(-bitcast<f32>(in_llrs[idx]), -25.0, 25.0);
    }
    let word = in_llrs[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    let sbyte = extractBits(bitcast<i32>(word), shift, 8u);
    return clamp(-f32(sbyte) * params.llr_scale, -25.0, 25.0);
}

fn load_ext_llr(cw0: u32, cw1: u32, valid0: bool, valid1: bool, sys_tx: u32, n_par_tx: u32, par_idx: u32) -> vec2<f32> {
    if (par_idx >= n_par_tx) {
        return vec2<f32>(0.0, 0.0);
    }
    let off = sys_tx + par_idx;
    return vec2<f32>(
        load_llr_scalar(cw0, off, valid0),
        load_llr_scalar(cw1, off, valid1),
    );
}

fn unpack_c2v_edge(w0: u32, w1: u32, j: u32) -> f32 {
    let mags = unpack2x16float(w0);
    let min1_idx = (w1 >> 19u) & 0x1Fu;
    let tot_neg = (w1 >> 24u) & 1u;
    let edge_neg = (w1 >> j) & 1u;
    let out_neg = tot_neg ^ edge_neg;
    let mag = select(mags.x, mags.y, j == min1_idx);
    return select(mag, -mag, out_neg != 0u);
}

@compute @workgroup_size(WG_SIZE)
fn ldpc_qc_layered(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pair_id = wg_id.x;
    let tid = lid.x;
    let cw0 = pair_id * 2u;
    let cw1 = cw0 + 1u;
    let valid0 = cw0 < params.num_codewords;
    let valid1 = cw1 < params.num_codewords;

    let z = params.z;
    let k = params.k;
    let k_ldpc = params.k_ldpc;
    let n_core = params.n_core;
    let m_b = params.m_b;
    let off_edges = m_b + 1u;
    let p2z = 2u * z;
    let sys_tx = k - p2z;
    let n_par_tx = params.n_tx - sys_tx;
    let alpha = params.norm_factor;
    let c2v_pair_base = pair_id * m_b * z;
    let total_core = n_core * z;

    // 1. Load compact rate-matched channel LLRs directly into All-LDS core `s_post`
    //    (0..2Z -> 0.0 punctured, 2Z..k -> sys_tx, k..k_ldpc -> +64.0 filler, k_ldpc..n_core*Z -> core parity)
    var pos = tid;
    loop {
        if (pos >= total_core) { break; }
        var l0 = 0.0;
        var l1 = 0.0;
        if (pos < p2z) {
            l0 = 0.0;
            l1 = 0.0;
        } else if (pos < k) {
            let off = pos - p2z;
            l0 = load_llr_scalar(cw0, off, valid0);
            l1 = load_llr_scalar(cw1, off, valid1);
        } else if (pos < k_ldpc) {
            l0 = 64.0;
            l1 = 64.0;
        } else {
            let par_idx = pos - k_ldpc;
            if (par_idx < n_par_tx) {
                let off = sys_tx + par_idx;
                l0 = load_llr_scalar(cw0, off, valid0);
                l1 = load_llr_scalar(cw1, off, valid1);
            }
        }
        s_post[pos] = pack2x16float(vec2<f32>(l0, l1));
        pos = pos + WG_SIZE;
    }

    if (tid == 0u) {
        s_done0 = select(1u, 0u, valid0);
        s_done1 = select(1u, 0u, valid1);
        s_both_done = select(0u, 1u, !valid0 && !valid1);
        atomicStore(&s_flags, 0u);
    }
    workgroupBarrier();

    // 2. Fast 0-iteration parallel syndrome check (instant exit on error-free codewords!)
    let total_checks = m_b * z;
    if (s_both_done == 0u) {
        var syn0 = 0u;
        var syn1 = 0u;
        var chk = tid;
        loop {
            if (chk >= total_checks) { break; }
            let r_b = chk / z;
            let t = chk - r_b * z;
            let e0 = proto_u32[r_b];
            let e1 = proto_u32[r_b + 1u];
            var p0 = 0u;
            var p1 = 0u;
            for (var e: u32 = e0; e < e1; e = e + 1u) {
                let edge = proto_u32[off_edges + e];
                let col_b = edge & 0xFFu;
                let sh = edge >> 8u;
                let sum_ts = t + sh;
                let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                let pv = unpack2x16float(s_post[col_b * z + idx]);
                p0 = p0 ^ u32(pv.x < 0.0);
                p1 = p1 ^ u32(pv.y < 0.0);
            }
            if (r_b >= 4u) {
                let ext = load_ext_llr(cw0, cw1, valid0, valid1, sys_tx, n_par_tx, r_b * z + t);
                p0 = p0 ^ u32(ext.x < 0.0);
                p1 = p1 ^ u32(ext.y < 0.0);
            }
            syn0 = syn0 | p0;
            syn1 = syn1 | p1;
            chk = chk + WG_SIZE;
        }
        let fmask = syn0 | (syn1 << 2u);
        if (fmask != 0u) {
            atomicOr(&s_flags, fmask);
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        let fl = atomicLoad(&s_flags);
        if (valid0 && (fl & 1u) == 0u) { s_done0 = 1u; }
        if (valid1 && (fl & 4u) == 0u) { s_done1 = 1u; }
        s_both_done = select(0u, 1u, s_done0 != 0u && s_done1 != 0u);
    }
    if (workgroupUniformLoad(&s_both_done) != 0u) {
        // Jump straight to packed bit writeback (handled below)
    } else {
        // 3. Horizontal Row-Layered Normalized Min-Sum BP iterations
        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
            if (tid == 0u) {
                atomicStore(&s_flags, 0u);
            }
            workgroupBarrier();

            let d0 = s_done0 != 0u;
            let d1 = s_done1 != 0u;
            var local_err0 = 0u;
            var local_flip0 = 0u;
            var local_err1 = 0u;
            var local_flip1 = 0u;

            for (var r_b: u32 = 0u; r_b < m_b; r_b = r_b + 1u) {
                let e0 = proto_u32[r_b];
                let e1 = proto_u32[r_b + 1u];
                let deg_core = e1 - e0;
                let has_ext = r_b >= 4u;
                let row_c2v_base = c2v_pair_base + r_b * z;

                var t = tid;
                loop {
                    if (t >= z) { break; }
                    let c2v_idx = row_c2v_base + t;
                    let old_pack = select(vec4<u32>(0u), g_c2v[c2v_idx], it > 0u);
                    let old_mags0 = unpack2x16float(old_pack.x);
                    let old_m1i0 = (old_pack.y >> 19u) & 0x1Fu;
                    let old_tneg0 = (old_pack.y >> 24u) & 1u;
                    let old_mags1 = unpack2x16float(old_pack.z);
                    let old_m1i1 = (old_pack.w >> 19u) & 0x1Fu;
                    let old_tneg1 = (old_pack.w >> 24u) & 1u;

                    // Pass 1: compute extrinsic v2c = post - old_c2v and track min1, min2, signs
                    var min1_0 = 1e30; var min2_0 = 1e30; var m1i_0 = 0u; var smask_0 = 0u; var tneg_0 = 0u;
                    var min1_1 = 1e30; var min2_1 = 1e30; var m1i_1 = 0u; var smask_1 = 0u; var tneg_1 = 0u;

                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        var v0 = 64.0;
                        var v1 = 64.0;
                        if (!(col_global >= k && col_global < k_ldpc)) {
                            let pv = unpack2x16float(s_post[col_global]);
                            let en0 = (old_pack.y >> j) & 1u;
                            let mag0 = select(old_mags0.x, old_mags0.y, j == old_m1i0);
                            let oc0 = select(mag0, -mag0, (old_tneg0 ^ en0) != 0u);
                            v0 = clamp(pv.x - oc0, -25.0, 25.0);

                            let en1 = (old_pack.w >> j) & 1u;
                            let mag1 = select(old_mags1.x, old_mags1.y, j == old_m1i1);
                            let oc1 = select(mag1, -mag1, (old_tneg1 ^ en1) != 0u);
                            v1 = clamp(pv.y - oc1, -25.0, 25.0);
                        }

                        if (!d0) {
                            let neg0 = u32(v0 < 0.0);
                            tneg_0 = tneg_0 ^ neg0;
                            smask_0 = smask_0 | (neg0 << j);
                            let a0 = abs(v0);
                            if (a0 < min1_0) {
                                min2_0 = min1_0; min1_0 = a0; m1i_0 = j;
                            } else if (a0 < min2_0) {
                                min2_0 = a0;
                            }
                        }
                        if (!d1) {
                            let neg1 = u32(v1 < 0.0);
                            tneg_1 = tneg_1 ^ neg1;
                            smask_1 = smask_1 | (neg1 << j);
                            let a1 = abs(v1);
                            if (a1 < min1_1) {
                                min2_1 = min1_1; min1_1 = a1; m1i_1 = j;
                            } else if (a1 < min2_1) {
                                min2_1 = a1;
                            }
                        }
                    }

                    // Implicit degree-1 extension parity column (c_ext = K_b + r_b, shift = 0)
                    var l_ext = vec2<f32>(0.0, 0.0);
                    if (has_ext) {
                        l_ext = load_ext_llr(cw0, cw1, valid0, valid1, sys_tx, n_par_tx, r_b * z + t);
                        if (!d0) {
                            let neg0 = u32(l_ext.x < 0.0);
                            tneg_0 = tneg_0 ^ neg0;
                            smask_0 = smask_0 | (neg0 << deg_core);
                            let a0 = abs(l_ext.x);
                            if (a0 < min1_0) {
                                min2_0 = min1_0; min1_0 = a0; m1i_0 = deg_core;
                            } else if (a0 < min2_0) {
                                min2_0 = a0;
                            }
                        }
                        if (!d1) {
                            let neg1 = u32(l_ext.y < 0.0);
                            tneg_1 = tneg_1 ^ neg1;
                            smask_1 = smask_1 | (neg1 << deg_core);
                            let a1 = abs(l_ext.y);
                            if (a1 < min1_1) {
                                min2_1 = min1_1; min1_1 = a1; m1i_1 = deg_core;
                            } else if (a1 < min2_1) {
                                min2_1 = a1;
                            }
                        }
                    }

                    let sc1_0 = clamp(alpha * min1_0, 0.0, 25.0);
                    let sc2_0 = clamp(alpha * min2_0, 0.0, 25.0);
                    let nw0_0 = select(pack2x16float(vec2<f32>(sc1_0, sc2_0)), old_pack.x, d0);
                    let nw1_0 = select((smask_0 & 0x7FFFFu) | ((m1i_0 & 0x1Fu) << 19u) | (tneg_0 << 24u), old_pack.y, d0);

                    let sc1_1 = clamp(alpha * min1_1, 0.0, 25.0);
                    let sc2_1 = clamp(alpha * min2_1, 0.0, 25.0);
                    let nw0_1 = select(pack2x16float(vec2<f32>(sc1_1, sc2_1)), old_pack.z, d1);
                    let nw1_1 = select((smask_1 & 0x7FFFFu) | ((m1i_1 & 0x1Fu) << 19u) | (tneg_1 << 24u), old_pack.w, d1);

                    g_c2v[c2v_idx] = vec4<u32>(nw0_0, nw1_0, nw0_1, nw1_1);

                    // Pass 2: immediately update core `s_post` in LDS with delta = new_c2v - old_c2v
                    var rpar0 = 0u;
                    var rpar1 = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let j = e - e0;
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let col_global = col_b * z + idx;

                        if (col_global >= k && col_global < k_ldpc) {
                            continue;
                        }
                        let pv = unpack2x16float(s_post[col_global]);
                        var p0_out = pv.x;
                        var p1_out = pv.y;

                        if (!d0) {
                            let oen0 = (old_pack.y >> j) & 1u;
                            let omag0 = select(old_mags0.x, old_mags0.y, j == old_m1i0);
                            let oc0 = select(omag0, -omag0, (old_tneg0 ^ oen0) != 0u);

                            let nen0 = (smask_0 >> j) & 1u;
                            let nmag0 = select(sc1_0, sc2_0, j == m1i_0);
                            let nc0 = select(nmag0, -nmag0, (tneg_0 ^ nen0) != 0u);

                            p0_out = clamp(pv.x + (nc0 - oc0), -1024.0, 1024.0);
                            let h_old0 = u32(pv.x < 0.0);
                            let h_new0 = u32(p0_out < 0.0);
                            local_flip0 = local_flip0 | (h_old0 ^ h_new0);
                            rpar0 = rpar0 ^ h_new0;
                        }
                        if (!d1) {
                            let oen1 = (old_pack.w >> j) & 1u;
                            let omag1 = select(old_mags1.x, old_mags1.y, j == old_m1i1);
                            let oc1 = select(omag1, -omag1, (old_tneg1 ^ oen1) != 0u);

                            let nen1 = (smask_1 >> j) & 1u;
                            let nmag1 = select(sc1_1, sc2_1, j == m1i_1);
                            let nc1 = select(nmag1, -nmag1, (tneg_1 ^ nen1) != 0u);

                            p1_out = clamp(pv.y + (nc1 - oc1), -1024.0, 1024.0);
                            let h_old1 = u32(pv.y < 0.0);
                            let h_new1 = u32(p1_out < 0.0);
                            local_flip1 = local_flip1 | (h_old1 ^ h_new1);
                            rpar1 = rpar1 ^ h_new1;
                        }
                        s_post[col_global] = pack2x16float(vec2<f32>(p0_out, p1_out));
                    }

                    if (has_ext) {
                        if (!d0) {
                            let nen0 = (smask_0 >> deg_core) & 1u;
                            let nmag0 = select(sc1_0, sc2_0, deg_core == m1i_0);
                            let nc0 = select(nmag0, -nmag0, (tneg_0 ^ nen0) != 0u);
                            rpar0 = rpar0 ^ u32((l_ext.x + nc0) < 0.0);
                        }
                        if (!d1) {
                            let nen1 = (smask_1 >> deg_core) & 1u;
                            let nmag1 = select(sc1_1, sc2_1, deg_core == m1i_1);
                            let nc1 = select(nmag1, -nmag1, (tneg_1 ^ nen1) != 0u);
                            rpar1 = rpar1 ^ u32((l_ext.y + nc1) < 0.0);
                        }
                    }
                    local_err0 = local_err0 | rpar0;
                    local_err1 = local_err1 | rpar1;

                    t = t + WG_SIZE;
                }
                workgroupBarrier();
            }

            let fmask = local_err0 | (local_flip0 << 1u) | (local_err1 << 2u) | (local_flip1 << 3u);
            if (fmask != 0u) {
                atomicOr(&s_flags, fmask);
            }
            workgroupBarrier();

            // Decide if immediate exit OR 1-barrier exact parallel syndrome verification is needed
            if (tid == 0u) {
                let fl = atomicLoad(&s_flags);
                var nv = 0u;
                if (!d0) {
                    if ((fl & 3u) == 0u) {
                        s_done0 = 1u;
                    } else if ((fl & 1u) == 0u) {
                        nv = nv | 1u;
                    }
                }
                if (!d1) {
                    if ((fl & 12u) == 0u) {
                        s_done1 = 1u;
                    } else if ((fl & 4u) == 0u) {
                        nv = nv | 2u;
                    }
                }
                s_need_ver = nv;
                s_both_done = select(0u, 1u, s_done0 != 0u && s_done1 != 0u);
                atomicStore(&s_flags, 0u);
            }
            let nv = workgroupUniformLoad(&s_need_ver);

            if (nv != 0u) {
                let need_ver0 = (nv & 1u) != 0u;
                let need_ver1 = (nv & 2u) != 0u;
                var syn0 = 0u;
                var syn1 = 0u;
                var chk = tid;
                loop {
                    if (chk >= total_checks) { break; }
                    let r_b = chk / z;
                    let t = chk - r_b * z;
                    let e0 = proto_u32[r_b];
                    let e1 = proto_u32[r_b + 1u];
                    let deg_core = e1 - e0;
                    var p0 = 0u;
                    var p1 = 0u;
                    for (var e: u32 = e0; e < e1; e = e + 1u) {
                        let edge = proto_u32[off_edges + e];
                        let col_b = edge & 0xFFu;
                        let sh = edge >> 8u;
                        let sum_ts = t + sh;
                        let idx = select(sum_ts, sum_ts - z, sum_ts >= z);
                        let pv = unpack2x16float(s_post[col_b * z + idx]);
                        p0 = p0 ^ u32(pv.x < 0.0);
                        p1 = p1 ^ u32(pv.y < 0.0);
                    }
                    if (r_b >= 4u) {
                        let ext = load_ext_llr(cw0, cw1, valid0, valid1, sys_tx, n_par_tx, r_b * z + t);
                        let cpack = g_c2v[c2v_pair_base + chk];
                        if (need_ver0) {
                            let nc0 = unpack_c2v_edge(cpack.x, cpack.y, deg_core);
                            p0 = p0 ^ u32((ext.x + nc0) < 0.0);
                        }
                        if (need_ver1) {
                            let nc1 = unpack_c2v_edge(cpack.z, cpack.w, deg_core);
                            p1 = p1 ^ u32((ext.y + nc1) < 0.0);
                        }
                    }
                    if (need_ver0) { syn0 = syn0 | p0; }
                    if (need_ver1) { syn1 = syn1 | p1; }
                    chk = chk + WG_SIZE;
                }
                let vmask = syn0 | (syn1 << 2u);
                if (vmask != 0u) {
                    atomicOr(&s_flags, vmask);
                }
                workgroupBarrier();

                if (tid == 0u) {
                    let vfl = atomicLoad(&s_flags);
                    if (need_ver0 && ((vfl & 1u) == 0u)) { s_done0 = 1u; }
                    if (need_ver1 && ((vfl & 4u) == 0u)) { s_done1 = 1u; }
                    s_both_done = select(0u, 1u, s_done0 != 0u && s_done1 != 0u);
                }
            }
            if (workgroupUniformLoad(&s_both_done) != 0u) {
                break;
            }
        }
    }

    // 4. Write 32-bit packed info bits (`0..k`) and convergence flags to global memory
    let wpc = params.words_per_cw;
    if (valid0) {
        let base0 = cw0 * wpc;
        var w = tid;
        loop {
            if (w >= wpc) { break; }
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, k);
            var word = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {
                let pv = unpack2x16float(s_post[v]);
                if (pv.x < 0.0) {
                    word = word | (1u << (v - bit0));
                }
            }
            out_bits[base0 + w] = word;
            w = w + WG_SIZE;
        }
        if (tid == 0u) {
            out_conv[cw0] = s_done0;
        }
    }
    if (valid1) {
        let base1 = cw1 * wpc;
        var w = tid;
        loop {
            if (w >= wpc) { break; }
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, k);
            var word = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {
                let pv = unpack2x16float(s_post[v]);
                if (pv.y < 0.0) {
                    word = word | (1u << (v - bit0));
                }
            }
            out_bits[base1 + w] = word;
            w = w + WG_SIZE;
        }
        if (tid == 0u) {
            out_conv[cw1] = s_done1;
        }
    }
}
