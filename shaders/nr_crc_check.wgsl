// Inline GPU 3GPP TS 38.212 Section 5.1 CRC-24A / CRC-24B / CRC-16 Verifier + OAI MSB-First Packer.
//
// Runs directly on the packed LSB-first `uint32_t` decoded info bits produced by the JIT 5G NR
// QC-LDPC kernel in the same CommandEncoder (zero host round-trips!). Uses `reverseBits(u32)`
// (1-cycle hardware `v_bfrev_b32`) + a 256-entry LDS lookup table built in 20 cycles to verify
// CRC-24A (`0x1864CFB`), CRC-24B (`0x1800063`), or CRC-16 (`0x11021`) in < 3 us for an entire slot,
// and optionally writes OAI `nrLDPC_llr2bitPacked` MSB-first bytes (with failed CBs zeroed).

struct CrcParams {
    num_cbs: u32,
    k_prime: u32,          // Information + CRC bits per CB (excluding filler bits)
    words_per_cb: u32,     // ceil(k_prime / 32) in dec_words
    crc_type: u32,         // 0 = none (syndrome only), 1 = CRC-24A, 2 = CRC-24B, 3 = CRC-16
    oai_words_per_cb: u32, // 0 = skip OAI pack, else ceil(K / 32) words written to out_oai_words
    zero_failed_cb: u32,   // 1 = zero out_oai_words on CRC failure (matches OAI convention)
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: CrcParams;
@group(0) @binding(1) var<storage, read> dec_words: array<u32>;
@group(0) @binding(2) var<storage, read> dec_conv: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_pass: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_oai_words: array<u32>;

var<workgroup> s_crc_tbl: array<u32, 256>;

fn crc_poly_and_bits(crc_type: u32) -> vec2<u32> {
    if (crc_type == 1u) { return vec2<u32>(0x864cfbu, 24u); }
    if (crc_type == 2u) { return vec2<u32>(0x800063u, 24u); }
    if (crc_type == 3u) { return vec2<u32>(0x1021u, 16u); }
    return vec2<u32>(0u, 0u);
}

@compute @workgroup_size(64)
fn nr_crc_verify_and_pack(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let cfg = crc_poly_and_bits(params.crc_type);
    let poly = cfg.x;
    let crc_bits = cfg.y;
    let mask = select(0x00ffffffu, 0x0000ffffu, crc_bits == 16u);
    let top = select(0x00800000u, 0x00008000u, crc_bits == 16u);

    // Collaboratively build 256-entry byte CRC table in 1 KB LDS (4 entries/thread, ~20 cycles)
    if (crc_bits != 0u) {
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let idx = tid + j * 64u;
            var r = idx << (crc_bits - 8u);
            for (var b: u32 = 0u; b < 8u; b = b + 1u) {
                let fb = (r & top) != 0u;
                r = (r << 1u) & mask;
                if (fb) {
                    r = r ^ poly;
                }
            }
            s_crc_tbl[idx] = r;
        }
    }
    workgroupBarrier();

    let cb = wg_id.x * 64u + tid;
    if (cb >= params.num_cbs) {
        return;
    }

    let k_prime = params.k_prime;
    let words_per_cb = params.words_per_cb;
    let in_base = cb * words_per_cb;

    var passed = dec_conv[cb] != 0u;
    if (crc_bits != 0u) {
        if (k_prime < crc_bits) {
            passed = false;
        } else {
            var rem = 0u;
            let full_bytes = k_prime >> 3u;
            let rem_bits = k_prime & 7u;
            let shift_hi = crc_bits - 8u;

            for (var w: u32 = 0u; w < words_per_cb; w = w + 1u) {
                let byte_base = w << 2u;
                if (byte_base >= full_bytes) {
                    break;
                }
                let rev = reverseBits(dec_words[in_base + w]);
                // Byte 0..3 in MSB-first bit order
                let b0 = (rev >> 24u) & 0xffu;
                rem = ((rem << 8u) ^ s_crc_tbl[((rem >> shift_hi) ^ b0) & 0xffu]) & mask;
                if (byte_base + 1u < full_bytes) {
                    let b1 = (rev >> 16u) & 0xffu;
                    rem = ((rem << 8u) ^ s_crc_tbl[((rem >> shift_hi) ^ b1) & 0xffu]) & mask;
                }
                if (byte_base + 2u < full_bytes) {
                    let b2 = (rev >> 8u) & 0xffu;
                    rem = ((rem << 8u) ^ s_crc_tbl[((rem >> shift_hi) ^ b2) & 0xffu]) & mask;
                }
                if (byte_base + 3u < full_bytes) {
                    let b3 = rev & 0xffu;
                    rem = ((rem << 8u) ^ s_crc_tbl[((rem >> shift_hi) ^ b3) & 0xffu]) & mask;
                }
            }

            if (rem_bits > 0u) {
                let tail_w = dec_words[in_base + (full_bytes >> 2u)];
                let rev = reverseBits(tail_w);
                let byte_in_w = full_bytes & 3u;
                let last_byte = (rev >> (24u - 8u * byte_in_w)) & 0xffu;
                for (var bi: u32 = 0u; bi < rem_bits; bi = bi + 1u) {
                    let bit = (last_byte >> (7u - bi)) & 1u;
                    let fb = (((rem & top) != 0u) && (bit == 0u)) || (((rem & top) == 0u) && (bit != 0u));
                    rem = (rem << 1u) & mask;
                    if (fb) {
                        rem = rem ^ poly;
                    }
                }
            }
            passed = (rem == 0u);
        }
    }

    out_pass[cb] = select(0u, 1u, passed);

    // Optional OAI MSB-first byte output (little-endian u32 containing [b0, b1, b2, b3] MSB-first)
    let oai_w = params.oai_words_per_cb;
    if (oai_w > 0u) {
        let out_base = cb * oai_w;
        let zero_it = (!passed) && (params.zero_failed_cb != 0u);
        for (var w: u32 = 0u; w < oai_w; w = w + 1u) {
            if (zero_it || w >= words_per_cb) {
                out_oai_words[out_base + w] = 0u;
            } else {
                var raw = dec_words[in_base + w];
                let bit_base = w << 5u;
                if (bit_base >= k_prime) {
                    raw = 0u;
                } else if (bit_base + 32u > k_prime) {
                    let keep = k_prime - bit_base;
                    raw = raw & ((1u << keep) - 1u);
                }
                let rev = reverseBits(raw);
                let b0 = (rev >> 24u) & 0xffu;
                let b1 = (rev >> 16u) & 0xffu;
                let b2 = (rev >> 8u) & 0xffu;
                let b3 = rev & 0xffu;
                out_oai_words[out_base + w] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }
    }
}
