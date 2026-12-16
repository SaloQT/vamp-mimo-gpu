//! Standards-compliant 3GPP TS 38.212 v17 CRC-24A/B/16, Bit Interleaving (Sec 5.4.2.2),
//! and Circular-Buffer LDPC Rate Matching / HARQ Soft Combining (Sec 5.4.2.1, RV0-RV3 + LBRM).
//!
//! Provides exact CPU references (TX + RX) and geometry helpers shared by the GPU shaders
//! (`shaders/nr_harq_dematch.wgsl`, `shaders/nr_crc_check.wgsl`) and the C ABI / OAI plugin.

use crate::nr_ldpc::NrBaseGraph;

/// 3GPP TS 38.212 Section 5.1 CRC polynomial selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum NrCrcKind {
    /// Disable CRC verification (rely on LDPC parity-check syndrome only).
    None = 0,
    /// 3GPP TS 38.212 Sec 5.1 CRC-24A (`0x1864CFB`), used for single-CB TB (`C == 1, A > 3824`).
    Crc24A = 1,
    /// 3GPP TS 38.212 Sec 5.1 CRC-24B (`0x1800063`), used for multi-CB segment CRC (`C > 1`).
    Crc24B = 2,
    /// 3GPP TS 38.212 Sec 5.1 CRC-16 (`0x11021`), used for small single-CB TB (`C == 1, A <= 3824`).
    Crc16 = 3,
}

impl NrCrcKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Crc24A),
            2 => Some(Self::Crc24B),
            3 => Some(Self::Crc16),
            _ => None,
        }
    }

    pub fn bit_len(self) -> usize {
        match self {
            Self::None => 0,
            Self::Crc24A | Self::Crc24B => 24,
            Self::Crc16 => 16,
        }
    }

    /// Generator polynomial (without the implicit leading `D^L` bit).
    pub fn poly_low(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Crc24A => 0x0086_4CFB,
            Self::Crc24B => 0x0080_0063,
            Self::Crc16 => 0x1021,
        }
    }

    /// Standard 3GPP TS 38.212 Sec 5.2.2 CRC type for a TB with `num_cbs` (`C`) and `tbs_a` (`A`).
    pub fn for_tb(num_cbs: usize, tbs_a: usize) -> Self {
        if num_cbs > 1 {
            Self::Crc24B
        } else if tbs_a > 3824 {
            Self::Crc24A
        } else {
            Self::Crc16
        }
    }
}

/// Compute 3GPP TS 38.212 Section 5.1 CRC remainder over unpacked bits (`0` or `1`, bit 0 first).
pub fn crc_compute_bits(bits: &[u8], kind: NrCrcKind) -> u32 {
    let l = kind.bit_len();
    if l == 0 {
        return 0;
    }
    let poly = kind.poly_low();
    let mask = (1u32 << l) - 1;
    let top = 1u32 << (l - 1);
    let mut rem = 0u32;
    for &b in bits {
        let fb = (((rem & top) != 0) as u32) ^ ((b & 1) as u32);
        rem = (rem << 1) & mask;
        if fb != 0 {
            rem ^= poly;
        }
    }
    rem
}

/// Append 3GPP TS 38.212 CRC parity bits (MSB-first) to `info_bits`.
pub fn crc_append_bits(info_bits: &[u8], kind: NrCrcKind) -> Vec<u8> {
    let l = kind.bit_len();
    let rem = crc_compute_bits(info_bits, kind);
    let mut out = Vec::with_capacity(info_bits.len() + l);
    out.extend_from_slice(info_bits);
    for shift in (0..l).rev() {
        out.push(((rem >> shift) & 1) as u8);
    }
    out
}

/// Verify that `bits` (info bits + appended MSB-first CRC bits) has zero 3GPP CRC remainder.
pub fn crc_check_bits(bits: &[u8], kind: NrCrcKind) -> bool {
    if kind == NrCrcKind::None {
        return true;
    }
    if bits.len() < kind.bit_len() {
        return false;
    }
    crc_compute_bits(bits, kind) == 0
}

/// Verify 3GPP CRC directly on LSB-first packed `u32` words (bit `i` = `(words[i>>5] >> (i&31)) & 1`).
pub fn crc_check_packed_lsb32(words: &[u32], k_prime: usize, kind: NrCrcKind) -> bool {
    let l = kind.bit_len();
    if l == 0 {
        return true;
    }
    if k_prime < l || words.len() * 32 < k_prime {
        return false;
    }
    let poly = kind.poly_low();
    let mask = (1u32 << l) - 1;
    let top = 1u32 << (l - 1);
    let mut rem = 0u32;
    for i in 0..k_prime {
        let b = (words[i >> 5] >> (i & 31)) & 1;
        let fb = (((rem & top) != 0) as u32) ^ b;
        rem = (rem << 1) & mask;
        if fb != 0 {
            rem ^= poly;
        }
    }
    rem == 0
}

/// Verify 3GPP CRC directly on OAI MSB-first packed bytes (bit `i` = `(bytes[i>>3] >> (7-(i&7))) & 1`).
pub fn crc_check_packed_msb8(bytes: &[u8], k_prime: usize, kind: NrCrcKind) -> bool {
    let l = kind.bit_len();
    if l == 0 {
        return true;
    }
    if k_prime < l || bytes.len() * 8 < k_prime {
        return false;
    }
    let poly = kind.poly_low();
    let mask = (1u32 << l) - 1;
    let top = 1u32 << (l - 1);
    let mut rem = 0u32;
    for i in 0..k_prime {
        let b = ((bytes[i >> 3] >> (7 - (i & 7))) & 1) as u32;
        let fb = (((rem & top) != 0) as u32) ^ b;
        rem = (rem << 1) & mask;
        if fb != 0 {
            rem ^= poly;
        }
    }
    rem == 0
}

/// 3GPP TS 38.212 Section 5.4.2.1 circular-buffer soft-buffer geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NrHarqGeometry {
    pub bg: NrBaseGraph,
    pub z: usize,
    /// Full mother code size excluding the `2*Z` punctured systematic bits (`66*Z` or `50*Z`).
    pub n_mother: usize,
    /// Circular buffer length after LBRM (`N_cb <= N_mother`).
    pub n_cb: usize,
    /// Starting bit offset `k_0` in the circular buffer `[0, N_cb)` for redundancy version `rv_idx`.
    pub k0: usize,
    /// Full code-block systematic size `K = K_b * Z` (`22*Z` for BG1, `10*Z` for BG2).
    pub k_full: usize,
    /// Information + CRC bits `K' = K - F` (before filler padding).
    pub k_prime: usize,
    /// Number of zero-filler bits `F = K - K'`.
    pub f_len: usize,
    /// Start of filler gap in circular buffer (`F_offset = K' - 2*Z`).
    pub f_offset: usize,
    /// Effective number of non-filler positions in circular buffer (`eff_len = N_cb - F`).
    pub eff_len: usize,
    /// Compact non-filler ordinal corresponding to `k_0` (`u_k0 in 0..eff_len`).
    pub u_k0: usize,
}

impl NrHarqGeometry {
    /// Compute exact 3GPP TS 38.212 Table 5.4.2.1-2 circular-buffer geometry.
    ///
    /// `tbs_lbrm` is in bits (`0` disables LBRM so `N_cb = N_mother`).
    pub fn try_new(
        bg: NrBaseGraph,
        z: usize,
        k_prime: usize,
        num_cbs: usize,
        rv_idx: u8,
        tbs_lbrm: usize,
    ) -> Option<Self> {
        let (k_b_info, n_mult, k0_idx_tbl): (usize, usize, [usize; 4]) = match bg {
            NrBaseGraph::Bg1 => (22, 66, [0, 17, 33, 56]),
            NrBaseGraph::Bg2 => (10, 50, [0, 13, 25, 43]),
            NrBaseGraph::Auto => return None,
        };
        if z < 2 || num_cbs == 0 {
            return None;
        }
        let k_full = k_b_info * z;
        if k_prime <= 2 * z || k_prime > k_full {
            return None;
        }
        let f_len = k_full - k_prime;
        let f_offset = k_prime - 2 * z;
        let n_mother = n_mult * z;
        let n_ref = if tbs_lbrm > 0 {
            (3 * tbs_lbrm) / (2 * num_cbs)
        } else {
            n_mother
        };
        let n_cb = n_ref.min(n_mother);
        if f_offset + f_len >= n_cb {
            return None;
        }
        let k0 = ((k0_idx_tbl[(rv_idx & 3) as usize] * n_cb) / n_mother) * z;
        let eff_len = n_cb - f_len;
        let u_k0 = if k0 <= f_offset {
            k0
        } else if k0 >= f_offset + f_len {
            k0 - f_len
        } else {
            f_offset
        };
        Some(Self {
            bg,
            z,
            n_mother,
            n_cb,
            k0,
            k_full,
            k_prime,
            f_len,
            f_offset,
            eff_len,
            u_k0,
        })
    }
}

/// Exact 3GPP TS 38.212 Sec 5.4.2.1 + 5.4.2.2 TX rate matching (circular-buffer bit selection
/// skipping `[F_offset, F_offset + F)` + bit interleaving with modulation order `q_m`).
///
/// `cw_full` is the full encoded LDPC codeword `[0 .. 2*Z + N_mother)` from `NrLdpcCode::encode_full`.
pub fn nr_rate_match_tx(cw_full: &[u8], geo: NrHarqGeometry, q_m: usize, e_len: usize) -> Vec<u8> {
    assert!(q_m >= 1 && e_len.is_multiple_of(q_m));
    assert!(cw_full.len() >= 2 * geo.z + geo.n_cb);
    let d = &cw_full[2 * geo.z..2 * geo.z + geo.n_cb];

    // Sec 5.4.2.1: Bit selection from circular buffer d[0..N_cb), skipping filler [f_offset, f_offset+f_len)
    let mut e = vec![0u8; e_len];
    let mut k = 0usize;
    let mut j = 0usize;
    while k < e_len {
        let pos = (geo.k0 + j) % geo.n_cb;
        if pos < geo.f_offset || pos >= geo.f_offset + geo.f_len {
            e[k] = d[pos];
            k += 1;
        }
        j += 1;
    }

    // Sec 5.4.2.2: Bit interleaving f[i * Q_m + row] = e[row * (E / Q_m) + i]
    if q_m == 1 {
        return e;
    }
    let e_qm = e_len / q_m;
    let mut f = vec![0u8; e_len];
    for i in 0..e_qm {
        for row in 0..q_m {
            f[i * q_m + row] = e[row * e_qm + i];
        }
    }
    f
}

/// Exact CPU reference for 3GPP TS 38.212 Sec 5.4.2.2 bit de-interleaving + Sec 5.4.2.1
/// circular-buffer rate dematching + HARQ soft combining into compact non-filler buffer
/// `harq_compact[0..geo.eff_len]` (`i16` saturated accumulation).
pub fn nr_rate_dematch_combine_cpu(
    in_f_llrs: &[i16],
    geo: NrHarqGeometry,
    q_m: usize,
    clear_harq: bool,
    harq_compact: &mut [i16],
) {
    let e_len = in_f_llrs.len();
    assert!(q_m >= 1 && e_len.is_multiple_of(q_m));
    assert!(harq_compact.len() >= geo.eff_len);

    if clear_harq {
        harq_compact[..geo.eff_len].fill(0);
    }

    let e_qm = e_len / q_m;
    for (u_pos, slot) in harq_compact[..geo.eff_len].iter_mut().enumerate() {
        let mut acc = *slot as i32;
        let mut k_e = (u_pos + geo.eff_len - geo.u_k0) % geo.eff_len;
        while k_e < e_len {
            let f_idx = if q_m == 1 {
                k_e
            } else {
                let row = k_e / e_qm;
                let col = k_e - row * e_qm;
                col * q_m + row
            };
            acc += in_f_llrs[f_idx] as i32;
            k_e += geo.eff_len;
        }
        *slot = acc.clamp(-32767, 32767) as i16;
    }
}

/// Convert LSB-first packed `u32` words to OAI MSB-first packed bytes (`K >> 3` bytes,
/// with bits `>= k_prime` zeroed).
pub fn pack_lsb32_to_oai_msb8(words: &[u32], k_prime: usize, out_bytes: &mut [u8]) {
    out_bytes.fill(0);
    let n_bytes = out_bytes.len();
    for (w_idx, &w) in words.iter().enumerate() {
        let rev = w.reverse_bits();
        let base_byte = w_idx * 4;
        for b in 0..4 {
            let bi = base_byte + b;
            if bi >= n_bytes {
                break;
            }
            let mut byte = ((rev >> (24 - 8 * b)) & 0xff) as u8;
            let bit_start = bi * 8;
            if bit_start >= k_prime {
                byte = 0;
            } else if bit_start + 8 > k_prime {
                let keep = k_prime - bit_start;
                byte &= !((1u8 << (8 - keep)) - 1);
            }
            out_bytes[bi] = byte;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nr_ldpc::NrLdpcCode;

    #[test]
    fn crc24a_crc24b_crc16_roundtrip_and_single_bit_flip_detection() {
        let mut info = vec![0u8; 320];
        for (i, b) in info.iter_mut().enumerate() {
            *b = ((i * 37 + 13) % 2) as u8;
        }
        for kind in [NrCrcKind::Crc24A, NrCrcKind::Crc24B, NrCrcKind::Crc16] {
            let mut with_crc = crc_append_bits(&info, kind);
            assert!(crc_check_bits(&with_crc, kind), "valid {:?} failed", kind);

            // Pack into LSB-first u32 and OAI MSB-first u8 and verify both helpers agree
            let n_words = with_crc.len().div_ceil(32);
            let mut words = vec![0u32; n_words];
            for (i, &b) in with_crc.iter().enumerate() {
                if b != 0 {
                    words[i >> 5] |= 1u32 << (i & 31);
                }
            }
            assert!(crc_check_packed_lsb32(&words, with_crc.len(), kind));

            let mut msb_bytes = vec![0u8; with_crc.len().div_ceil(8)];
            pack_lsb32_to_oai_msb8(&words, with_crc.len(), &mut msb_bytes);
            assert!(crc_check_packed_msb8(&msb_bytes, with_crc.len(), kind));

            // Flip 1 bit in payload and 1 bit in CRC -> must detect both
            with_crc[42] ^= 1;
            assert!(!crc_check_bits(&with_crc, kind));
            with_crc[42] ^= 1;
            let last = with_crc.len() - 1;
            with_crc[last] ^= 1;
            assert!(!crc_check_bits(&with_crc, kind));
        }
    }

    #[test]
    fn harq_rv0_to_rv3_and_lbrm_match_tx_bit_selection_exactly() {
        // Test BG1 full mother code with filler bits (K'=4096, Z=192, K=4224, F=128) across RV0..RV3, Qm=6, LBRM
        let code = NrLdpcCode::new(4096, 66 * 192 - 128, NrBaseGraph::Bg1);
        let info: Vec<u8> = (0..4096).map(|i| ((i * 17 + 5) & 1) as u8).collect();
        let cw_full = code.encode_full(&info);

        for &tbs_lbrm in &[0usize, 14_000usize] {
            for rv in 0u8..4 {
                let geo = NrHarqGeometry::try_new(NrBaseGraph::Bg1, code.z, 4096, 2, rv, tbs_lbrm)
                    .unwrap();
                // Test both E < eff_len and Chase repetition E > eff_len
                for &e_len in &[6000usize, geo.eff_len + 1200 - ((geo.eff_len + 1200) % 6)] {
                    let f_bits = nr_rate_match_tx(&cw_full, geo, 6, e_len);
                    // Map bit 0 -> -10, bit 1 -> +10 (Sionna LLR convention)
                    let f_llrs: Vec<i16> = f_bits
                        .iter()
                        .map(|&b| if b == 1 { 10 } else { -10 })
                        .collect();
                    let mut harq = vec![0i16; geo.eff_len];
                    nr_rate_dematch_combine_cpu(&f_llrs, geo, 6, true, &mut harq);

                    // Verify every non-zero combined LLR sign matches the true circular-buffer bit!
                    for (u_pos, &val) in harq.iter().enumerate() {
                        if val != 0 {
                            let pos = if u_pos < geo.f_offset {
                                u_pos
                            } else {
                                u_pos + geo.f_len
                            };
                            let true_bit = cw_full[2 * geo.z + pos];
                            let dec_bit = u8::from(val > 0);
                            assert_eq!(
                                dec_bit, true_bit,
                                "mismatch at u_pos={u_pos}, rv={rv}, e_len={e_len}, lbrm={tbs_lbrm}"
                            );
                        }
                    }
                }
            }
        }
    }
}
