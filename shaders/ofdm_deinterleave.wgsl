// Wideband OFDM frequency-deinterleaver on GPU: gathers MIMO soft LLRs from
// maximally spaced subcarriers `sc = grp + chunk * (n_sc / sc_per_cw)` into
// contiguous LDPC codeword LLR buffers with ZERO host round-trip.

struct DeinterleaveParams {
    num_slots: u32,
    n_sc: u32,
    syms_per_slot: u32,
    bits_per_sym: u32,
    sc_per_cw: u32,
    total_bits: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> d_params: DeinterleaveParams;
@group(0) @binding(1) var<storage, read> mimo_llrs_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> cw_llrs_out: array<f32>;

@compute @workgroup_size(128)
fn deinterleave_ofdm_llrs(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    if (idx >= d_params.total_bits) {
        return;
    }
    let bps = d_params.bits_per_sym;
    let spc = d_params.sc_per_cw;
    let n_code = spc * bps;
    let cws_per_slot_sym = d_params.n_sc / spc;
    let cws_per_slot = cws_per_slot_sym * d_params.syms_per_slot;

    let cw = idx / n_code;
    let rem = idx - cw * n_code;
    let chunk = rem / bps;
    let bit_in_sym = rem - chunk * bps;

    let slot = cw / cws_per_slot;
    let rem_slot = cw - slot * cws_per_slot;
    let t = rem_slot / cws_per_slot_sym;
    let grp = rem_slot - t * cws_per_slot_sym;

    let sc = grp + chunk * cws_per_slot_sym;
    let ch = slot * d_params.n_sc + sc;
    let src = (ch * d_params.syms_per_slot + t) * bps + bit_in_sym;
    cw_llrs_out[idx] = mimo_llrs_in[src];
}
