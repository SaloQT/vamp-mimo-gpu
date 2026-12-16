//! Gray-coded real-dimension constellations (BPSK, QPSK, 16-QAM, 64-QAM),
//! deterministic xoshiro256++ RNG, correlated/Kronecker complex MIMO channel
//! generation, and Generalized Mutual Information (GMI) evaluation.

use clap::ValueEnum;

/// Supported MIMO modulation schemes.
///
/// Complex QPSK, 16-QAM, and 64-QAM decompose into independent real PAM
/// dimensions of size 2, 4, and 8 respectively, normalized to unit real variance
/// (`E[a^2] = 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Constellation {
    Bpsk,
    Qpsk,
    Qam16,
    Qam64,
    Qam256,
}

impl Constellation {
    /// Shader-side integer tag matching WGSL kernels.
    pub const fn gpu_id(self) -> u32 {
        match self {
            Self::Bpsk => 0,
            Self::Qpsk => 1,
            Self::Qam16 => 2,
            Self::Qam64 => 3,
            Self::Qam256 => 4,
        }
    }

    pub const fn is_complex(self) -> bool {
        !matches!(self, Self::Bpsk)
    }

    /// Number of real PAM levels per real dimension (2, 4, 8, or 16).
    pub const fn pam_size(self) -> usize {
        match self {
            Self::Bpsk | Self::Qpsk => 2,
            Self::Qam16 => 4,
            Self::Qam64 => 8,
            Self::Qam256 => 16,
        }
    }

    /// Bits carried per real dimension (1, 2, 3, or 4).
    pub const fn bits_per_real(self) -> usize {
        match self {
            Self::Bpsk | Self::Qpsk => 1,
            Self::Qam16 => 2,
            Self::Qam64 => 3,
            Self::Qam256 => 4,
        }
    }

    /// Real PAM symbol values normalized to unit variance `E[a^2] = 1`.
    pub fn pam_symbols(self) -> &'static [f64] {
        // 2-PAM: {-1, +1} -> E[a^2] = 1
        static PAM2: [f64; 2] = [-1.0, 1.0];
        // 4-PAM: {-3, -1, +1, +3} / sqrt(5) -> E[a^2] = 1
        static PAM4: [f64; 4] = [
            -1.341_640_786_499_873_8,
            -0.447_213_595_499_957_9,
            0.447_213_595_499_957_9,
            1.341_640_786_499_873_8,
        ];
        // 8-PAM: {-7, -5, -3, -1, +1, +3, +5, +7} / sqrt(21) -> E[a^2] = 1
        static PAM8: [f64; 8] = [
            -1.527_525_231_651_946_8,
            -1.091_089_451_179_961_8,
            -0.654_653_670_707_977_1,
            -0.218_217_890_235_992_36,
            0.218_217_890_235_992_36,
            0.654_653_670_707_977_1,
            1.091_089_451_179_961_8,
            1.527_525_231_651_946_8,
        ];
        // 16-PAM: {-15, -13, ..., +13, +15} / sqrt(85) -> E[a^2] = 1
        // 1 / sqrt(85) = 0.10846522890932808
        static PAM16: [f64; 16] = [
            -1.626_978_433_639_921_2,
            -1.410_047_975_821_265,
            -1.193_117_518_002_609,
            -0.976_187_060_183_952_8,
            -0.759_256_602_365_296_6,
            -0.542_326_144_546_640_4,
            -0.325_395_686_727_984_25,
            -0.108_465_228_909_328_08,
            0.108_465_228_909_328_08,
            0.325_395_686_727_984_25,
            0.542_326_144_546_640_4,
            0.759_256_602_365_296_6,
            0.976_187_060_183_952_8,
            1.193_117_518_002_609,
            1.410_047_975_821_265,
            1.626_978_433_639_921_2,
        ];
        match self {
            Self::Bpsk | Self::Qpsk => &PAM2,
            Self::Qam16 => &PAM4,
            Self::Qam64 => &PAM8,
            Self::Qam256 => &PAM16,
        }
    }

    /// Gray-coded bit label for PAM index `idx` (0..pam_size), stored in the
    /// lowest `bits_per_real` bits (bit 0 = MSB of the Gray label).
    #[inline]
    pub const fn gray_code(self, idx: usize) -> u8 {
        let g = (idx ^ (idx >> 1)) as u8;
        match self {
            Self::Bpsk | Self::Qpsk => idx as u8,
            Self::Qam16 | Self::Qam64 | Self::Qam256 => g,
        }
    }

    /// Map a slice of bits (length divisible by `bits_per_real`) to PAM symbols.
    pub fn bits_to_symbols(self, bits: &[u8]) -> Vec<f64> {
        let bpr = self.bits_per_real();
        assert_eq!(bits.len() % bpr, 0);
        let syms = self.pam_symbols();
        let mut lut = [0usize; 16];
        for (idx, _) in syms.iter().enumerate() {
            lut[self.gray_code(idx) as usize] = idx;
        }
        let mut out = Vec::with_capacity(bits.len() / bpr);
        for chunk in bits.chunks_exact(bpr) {
            let mut g = 0usize;
            for &b in chunk {
                g = (g << 1) | ((b & 1) as usize);
            }
            out.push(syms[lut[g]]);
        }
        out
    }

    /// Map PAM index `idx` to its `bits_per_real` bits (MSB first).
    pub fn idx_to_bits(self, idx: usize, dst: &mut Vec<u8>) {
        let bpr = self.bits_per_real();
        let g = self.gray_code(idx);
        for k in 0..bpr {
            let shift = bpr - 1 - k;
            dst.push((g >> shift) & 1);
        }
    }

    /// Nearest PAM index for scalar value `val`.
    pub fn nearest_idx(self, val: f64) -> usize {
        let syms = self.pam_symbols();
        let mut best = 0;
        let mut best_d = (val - syms[0]).abs();
        for (i, &s) in syms.iter().enumerate().skip(1) {
            let d = (val - s).abs();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        best
    }
}

/// Fast deterministic xoshiro256++ PRNG (no external dependencies).
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut splitmix = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn uniform01(&mut self) -> f64 {
        // (0, 1) open interval so ln() is always finite
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    #[inline]
    pub fn bit(&mut self) -> u8 {
        (self.next_u64() & 1) as u8
    }
}

/// Lower Cholesky factor `L` (row-major `n x n`) of Toeplitz exponential
/// correlation matrix `C[i, j] = r^|i - j|`.
pub fn exp_corr_cholesky(n: usize, r: f64) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    if r <= 0.0 {
        for i in 0..n {
            l[i * n + i] = 1.0;
        }
        return l;
    }
    for i in 0..n {
        for j in 0..=i {
            let cij = r.powi((i - j) as i32);
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = (cij - sum).max(1e-12).sqrt();
            } else {
                l[i * n + j] = (cij - sum) / l[j * n + j];
            }
        }
    }
    l
}

/// Generate a real-equivalent channel matrix `A` (`m_real x n_real`) and real
/// noise variance `sigma_w2` for either real BPSK or complex QPSK/16-QAM/64-QAM.
///
/// For complex `m_rx x n_tx` MIMO with `H_c ~ CN(0, 1)` (optionally TX/RX
/// exponentially correlated), `E[|x_c|^2] = 1`, `w_c ~ CN(0, 1)`:
///   `y_c = sqrt(snr_lin / n_tx) * H_c * x_c + w_c`
/// Real-equivalent form with unit-variance real PAM `x_real` (`2 * n_tx` dims):
///   `y_real = A * x_real + w_real`, `w_real ~ N(0, 0.5 * I)`, `sigma_w2 = 0.5`,
///   `A = sqrt(snr_lin / (2 * n_tx)) * [[Hr, -Hi], [Hi, Hr]]`.
pub fn generate_channel(
    rng: &mut Rng,
    m_rx: usize,
    n_tx: usize,
    constellation: Constellation,
    snr_db: f64,
    r_tx: f64,
    r_rx: f64,
) -> (Vec<f64>, usize, usize, f64) {
    let snr_lin = 10.0_f64.powf(snr_db / 10.0);
    let l_tx = exp_corr_cholesky(n_tx, r_tx);
    let l_rx = exp_corr_cholesky(m_rx, r_rx);

    if !constellation.is_complex() {
        // Real m_rx x n_tx channel: y = sqrt(snr / n_tx) H x + w, w ~ N(0, I)
        let mut h = vec![0.0_f64; m_rx * n_tx];
        for v in &mut h {
            *v = rng.normal();
        }
        let h = apply_tx_rx_corr_real(&h, m_rx, n_tx, &l_tx, &l_rx, r_tx > 0.0, r_rx > 0.0);
        let scale = (snr_lin / n_tx as f64).sqrt();
        let a = h.into_iter().map(|v| v * scale).collect();
        return (a, m_rx, n_tx, 1.0);
    }

    // Complex m_rx x n_tx channel
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut hr = vec![0.0_f64; m_rx * n_tx];
    let mut hi = vec![0.0_f64; m_rx * n_tx];
    for i in 0..(m_rx * n_tx) {
        hr[i] = rng.normal() * inv_sqrt2;
        hi[i] = rng.normal() * inv_sqrt2;
    }
    let hr = apply_tx_rx_corr_real(&hr, m_rx, n_tx, &l_tx, &l_rx, r_tx > 0.0, r_rx > 0.0);
    let hi = apply_tx_rx_corr_real(&hi, m_rx, n_tx, &l_tx, &l_rx, r_tx > 0.0, r_rx > 0.0);

    let m_real = 2 * m_rx;
    let n_real = 2 * n_tx;
    let scale = (snr_lin / (2.0 * n_tx as f64)).sqrt();
    let mut a = vec![0.0_f64; m_real * n_real];
    for r in 0..m_rx {
        for c in 0..n_tx {
            let re = hr[r * n_tx + c] * scale;
            let im = hi[r * n_tx + c] * scale;
            a[r * n_real + c] = re;
            a[r * n_real + (n_tx + c)] = -im;
            a[(m_rx + r) * n_real + c] = im;
            a[(m_rx + r) * n_real + (n_tx + c)] = re;
        }
    }
    (a, m_real, n_real, 0.5)
}

fn apply_tx_rx_corr_real(
    h: &[f64],
    m: usize,
    n: usize,
    l_tx: &[f64],
    l_rx: &[f64],
    do_tx: bool,
    do_rx: bool,
) -> Vec<f64> {
    let mut cur = h.to_vec();
    if do_tx {
        // cur = cur * L_tx^T
        let mut next = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0.0;
                for k in 0..=c {
                    s += cur[r * n + k] * l_tx[c * n + k];
                }
                next[r * n + c] = s;
            }
        }
        cur = next;
    }
    if do_rx {
        // cur = L_rx * cur
        let mut next = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0.0;
                for k in 0..=r {
                    s += l_rx[r * m + k] * cur[k * n + c];
                }
                next[r * n + c] = s;
            }
        }
        cur = next;
    }
    cur
}

/// Generate a full-rank dual-polarized (+45/-45 deg) multi-cluster geometric MIMO
/// channel (`num_clusters` angular clusters, `10` sub-rays/cluster, cross-polarization
/// power ratio `XPR = 7 dB`, normalized to unit average entry power `E[|H_ij|^2] = 1`).
///
/// Using orthogonal dual-polarized antenna pairs doubles the physical spatial rank
/// relative to a single-polarized 1D ULA and avoids artificial rank-deficiency floors
/// on heavily loaded arrays (e.g. 16x16, 32x32, 64x32).
pub fn generate_dualpol_cluster_channel(
    rng: &mut Rng,
    m_rx: usize,
    n_tx: usize,
    constellation: Constellation,
    snr_db: f64,
    num_clusters: usize,
    angular_spread_deg: f64,
) -> (Vec<f64>, usize, usize, f64) {
    assert!(
        constellation.is_complex(),
        "Dual-pol clustered channel requires complex modulation"
    );
    let snr_lin = 10.0_f64.powf(snr_db / 10.0);
    let rays_per_cluster = 12usize;
    let spread_rad = angular_spread_deg.to_radians();
    // Cross-polarization power ratio XPR = 7 dB -> cross-pol amplitude = 10^(-7/20)
    let xpr_amp = 10.0_f64.powf(-7.0 / 20.0);

    // Mildly decaying cluster power profile
    let mut c_pow = Vec::with_capacity(num_clusters);
    let mut pow_sum = 0.0;
    for cl in 0..num_clusters {
        let p = (-0.10 * cl as f64).exp();
        c_pow.push(p);
        pow_sum += p;
    }

    let mut hr = vec![0.0_f64; m_rx * n_tx];
    let mut hi = vec![0.0_f64; m_rx * n_tx];
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    for (cl_idx, &cp) in c_pow.iter().enumerate() {
        let cluster_gain = (cp / (pow_sum * rays_per_cluster as f64)).sqrt();
        // Stratified sector angles + jitter so clusters span the sector cleanly
        let base_aoa =
            ((cl_idx as f64 + rng.uniform01()) / num_clusters as f64 - 0.5) * std::f64::consts::PI;
        let base_aod = (rng.uniform01() - 0.5) * std::f64::consts::PI;

        for _ray in 0..rays_per_cluster {
            let aoa = base_aoa + spread_rad * rng.normal();
            let aod = base_aod + spread_rad * rng.normal();
            // 2x2 polarization scattering matrix [[vv, vh], [hv, hh]]
            let p_vv_r = rng.normal() * inv_s2 * cluster_gain;
            let p_vv_i = rng.normal() * inv_s2 * cluster_gain;
            let p_hh_r = rng.normal() * inv_s2 * cluster_gain;
            let p_hh_i = rng.normal() * inv_s2 * cluster_gain;
            let p_vh_r = rng.normal() * inv_s2 * cluster_gain * xpr_amp;
            let p_vh_i = rng.normal() * inv_s2 * cluster_gain * xpr_amp;
            let p_hv_r = rng.normal() * inv_s2 * cluster_gain * xpr_amp;
            let p_hv_i = rng.normal() * inv_s2 * cluster_gain * xpr_amp;

            let sin_aoa = aoa.sin();
            let sin_aod = aod.sin();
            for r in 0..m_rx {
                let r_pos = (r / 2) as f64;
                let r_pol = r & 1;
                let pr = std::f64::consts::PI * r_pos * sin_aoa;
                for c in 0..n_tx {
                    let c_pos = (c / 2) as f64;
                    let c_pol = c & 1;
                    let ph = pr - std::f64::consts::PI * c_pos * sin_aod;
                    let (sp, cp_val) = ph.sin_cos();
                    let (ar, ai) = match (r_pol, c_pol) {
                        (0, 0) => (p_vv_r, p_vv_i),
                        (0, 1) => (p_vh_r, p_vh_i),
                        (1, 0) => (p_hv_r, p_hv_i),
                        _ => (p_hh_r, p_hh_i),
                    };
                    hr[r * n_tx + c] += ar * cp_val - ai * sp;
                    hi[r * n_tx + c] += ar * sp + ai * cp_val;
                }
            }
        }
    }

    // Normalize Frobenius power so E[|H_ij|^2] == 1
    let mut frob2 = 0.0;
    for i in 0..(m_rx * n_tx) {
        frob2 += hr[i] * hr[i] + hi[i] * hi[i];
    }
    let norm = ((m_rx * n_tx) as f64 / frob2.max(1e-12)).sqrt();

    let m_real = 2 * m_rx;
    let n_real = 2 * n_tx;
    let scale = (snr_lin / (2.0 * n_tx as f64)).sqrt() * norm;
    let mut a = vec![0.0_f64; m_real * n_real];
    for r in 0..m_rx {
        for c in 0..n_tx {
            let re = hr[r * n_tx + c] * scale;
            let im = hi[r * n_tx + c] * scale;
            a[r * n_real + c] = re;
            a[r * n_real + (n_tx + c)] = -im;
            a[(m_rx + r) * n_real + c] = im;
            a[(m_rx + r) * n_real + (n_tx + c)] = re;
        }
    }
    (a, m_real, n_real, 0.5)
}

/// Generalized Mutual Information (achievable BICM rate in bits per transmitted bit).
/// `llrs` uses convention `log(P(bit=1) / P(bit=0))`.
pub fn compute_gmi(true_bits: &[u8], llrs: &[f32]) -> f64 {
    assert_eq!(true_bits.len(), llrs.len());
    let inv_ln2 = std::f64::consts::LOG2_E;
    let mut loss_sum = 0.0_f64;
    for (&b, &l) in true_bits.iter().zip(llrs.iter()) {
        let s = if b == 1 { 1.0_f64 } else { -1.0_f64 };
        let x = -s * (l as f64);
        // Numerically stable log(1 + exp(x))
        let l1p = if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        };
        loss_sum += l1p * inv_ln2;
    }
    1.0 - (loss_sum / true_bits.len() as f64)
}
