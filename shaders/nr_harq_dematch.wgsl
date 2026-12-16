// 3GPP TS 38.212 Sec 5.4.2.2 Bit De-Interleaving + Sec 5.4.2.1 Circular-Buffer Rate Dematching
// + Persistent VRAM HARQ Soft Combining (RV0-RV3 + LBRM + Chase repetition) + i8 LDPC Packing.
//
// Lock-free pull-based gather: each thread owns 4 consecutive compact non-filler positions
// `u_pos = 4*w .. 4*w+3` of one code block `cb`, updates 2 packed `i16` words in persistent
// `harq_i16_packed`, and writes 1 packed `i8` word directly into `out_ldpc_i8_packed` (zero
// atomics, zero extra copies, zero CPU pre-processing).

struct HarqDematchParams {
    num_cbs: u32,
    first_r_e2: u32,
    e1: u32,
    e2: u32,
    q_m: u32,
    eff_len: u32,         // N_cb - F (active non-filler circular buffer size)
    u_k0: u32,            // Compact non-filler ordinal of RV starting offset k_0
    clear_harq: u32,      // 1 = new TB (zero previous HARQ buffer), 0 = soft-combine with previous round
    harq_stride_u32: u32, // u32 words per CB in harq_i16_packed (= ceil(eff_len / 2))
    n_tx_ldpc_u32: u32,   // u32 words per CB in out_ldpc_i8_packed (= n_tx_ldpc / 4)
    harq_cb_base: u32,    // base CB index in persistent HARQ VRAM pool (for harq_pid)
    total_words_per_cb: u32, // max(ceil(eff_len / 4), n_tx_ldpc_u32)
    sign_scale: f32,      // scale * sign converting input i16 LLR to Sionna i8 (-1.0 for OAI, +1.0 for Sionna)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: HarqDematchParams;
@group(0) @binding(1) var<storage, read> in_f_i16_packed: array<u32>;      // 2 x i16 per u32
@group(0) @binding(2) var<storage, read_write> harq_i16_packed: array<u32>; // 2 x i16 per u32
@group(0) @binding(3) var<storage, read_write> out_ldpc_i8_packed: array<u32>; // 4 x i8 per u32

fn load_in_i16(idx: u32) -> i32 {
    let w = in_f_i16_packed[idx >> 1u];
    let shift = (idx & 1u) << 4u;
    return extractBits(bitcast<i32>(w), shift, 16u);
}

fn load_harq_i16(word_idx: u32, lane: u32) -> i32 {
    let w = harq_i16_packed[word_idx];
    let shift = lane << 4u;
    return extractBits(bitcast<i32>(w), shift, 16u);
}

fn combine_one(
    u_pos: u32,
    cb_f_off: u32,
    e_len: u32,
    e_qm: u32,
    q_m: u32,
    eff_len: u32,
    u_k0: u32,
    prev_val: i32,
) -> i32 {
    if (u_pos >= eff_len) {
        return 0;
    }
    var acc = prev_val;
    var k_e = u_pos + eff_len - u_k0;
    if (k_e >= eff_len) {
        k_e = k_e - eff_len;
    }
    loop {
        if (k_e >= e_len) {
            break;
        }
        var f_idx = k_e;
        if (q_m > 1u) {
            let row = k_e / e_qm;
            let col = k_e - row * e_qm;
            f_idx = col * q_m + row;
        }
        acc = acc + load_in_i16(cb_f_off + f_idx);
        k_e = k_e + eff_len;
    }
    return clamp(acc, -32767, 32767);
}

fn quant_i8(val_i16: i32, sign_scale: f32) -> u32 {
    let q = i32(round(clamp(f32(val_i16) * sign_scale, -127.0, 127.0)));
    return bitcast<u32>(q) & 0xffu;
}

@compute @workgroup_size(128)
fn nr_harq_dematch_combine(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cb = wg_id.y;
    if (cb >= params.num_cbs) {
        return;
    }
    let w = wg_id.x * 128u + lid.x;
    if (w >= params.total_words_per_cb) {
        return;
    }

    let is_e1 = cb < params.first_r_e2;
    let e_len = select(params.e2, params.e1, is_e1);
    let cb_f_off = select(
        params.first_r_e2 * params.e1 + (cb - params.first_r_e2) * params.e2,
        cb * params.e1,
        is_e1,
    );
    let q_m = max(params.q_m, 1u);
    let e_qm = e_len / q_m;
    let eff_len = params.eff_len;
    let u_k0 = params.u_k0;
    let clear = params.clear_harq != 0u;
    let sc = params.sign_scale;

    let harq_base = (params.harq_cb_base + cb) * params.harq_stride_u32;
    let hw0 = w * 2u;
    let hw1 = hw0 + 1u;

    var p0 = 0; var p1 = 0; var p2 = 0; var p3 = 0;
    if (!clear) {
        if (hw0 < params.harq_stride_u32) {
            let word0 = harq_i16_packed[harq_base + hw0];
            p0 = extractBits(bitcast<i32>(word0), 0u, 16u);
            p1 = extractBits(bitcast<i32>(word0), 16u, 16u);
        }
        if (hw1 < params.harq_stride_u32) {
            let word1 = harq_i16_packed[harq_base + hw1];
            p2 = extractBits(bitcast<i32>(word1), 0u, 16u);
            p3 = extractBits(bitcast<i32>(word1), 16u, 16u);
        }
    }

    let u0 = w * 4u;
    let v0 = combine_one(u0, cb_f_off, e_len, e_qm, q_m, eff_len, u_k0, p0);
    let v1 = combine_one(u0 + 1u, cb_f_off, e_len, e_qm, q_m, eff_len, u_k0, p1);
    let v2 = combine_one(u0 + 2u, cb_f_off, e_len, e_qm, q_m, eff_len, u_k0, p2);
    let v3 = combine_one(u0 + 3u, cb_f_off, e_len, e_qm, q_m, eff_len, u_k0, p3);

    if (hw0 < params.harq_stride_u32) {
        let pack0 = (bitcast<u32>(v0) & 0xffffu) | ((bitcast<u32>(v1) & 0xffffu) << 16u);
        harq_i16_packed[harq_base + hw0] = pack0;
    }
    if (hw1 < params.harq_stride_u32) {
        let pack1 = (bitcast<u32>(v2) & 0xffffu) | ((bitcast<u32>(v3) & 0xffffu) << 16u);
        harq_i16_packed[harq_base + hw1] = pack1;
    }

    if (w < params.n_tx_ldpc_u32) {
        let qpack = quant_i8(v0, sc)
            | (quant_i8(v1, sc) << 8u)
            | (quant_i8(v2, sc) << 16u)
            | (quant_i8(v3, sc) << 24u);
        out_ldpc_i8_packed[cb * params.n_tx_ldpc_u32 + w] = qpack;
    }
}
