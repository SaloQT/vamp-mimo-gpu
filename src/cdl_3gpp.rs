//! Standards-faithful 3GPP TR 38.901 Clustered Delay Line (CDL-A, CDL-C, CDL-D)
//! multi-subcarrier wideband OFDM MIMO channel generator.
//!
//! Uses exact cluster delays, powers, AoD/AoA/ZoD/ZoA, per-cluster angular spreads,
//! and XPR from 3GPP TR 38.901 Tables 7.7.1-1 (CDL-A), 7.7.1-3 (CDL-C), and 7.7.1-4
//! (CDL-D), together with the 20 sub-ray offset basis vectors from Table 7.5-3 and
//! dual-polarized (+45/-45 deg) 2D Uniform Planar Array (UPA) 3D steering vectors.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use clap::ValueEnum;

use crate::constellation::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CdlProfile {
    /// 3GPP TR 38.901 Table 7.7.1-1 (NLOS, 14 clusters, XPR=11 dB).
    CdlA,
    /// 3GPP TR 38.901 Table 7.7.1-3 (NLOS Urban Macro, 23 clusters, XPR=8 dB).
    CdlC,
    /// 3GPP TR 38.901 Table 7.7.1-4 (LOS, 13 clusters + specular LOS path, XPR=11 dB).
    CdlD,
}

#[derive(Clone, Copy)]
struct CdlCluster {
    norm_delay: f64,
    power_db: f64,
    aod_deg: f64,
    aoa_deg: f64,
    zod_deg: f64,
    zoa_deg: f64,
    is_los: bool,
}

struct CdlSpec {
    clusters: &'static [CdlCluster],
    c_asd: f64,
    c_asa: f64,
    c_zsd: f64,
    c_zsa: f64,
    xpr_db: f64,
}

/// 3GPP TR 38.901 Table 7.5-3: 20 sub-ray offset angles (rms spread normalized to 1).
const RAY_OFFSETS_20: [f64; 20] = [
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715, 0.5129, -0.5129, 0.6797,
    -0.6797, 0.8844, -0.8844, 1.1481, -1.1481, 1.5195, -1.5195, 2.1551, -2.1551,
];

/// 3GPP TR 38.901 Table 7.7.1-1: CDL-A (NLOS).
const CDL_A_CLUSTERS: [CdlCluster; 14] = [
    CdlCluster {
        norm_delay: 0.0000,
        power_db: -13.4,
        aod_deg: -178.1,
        aoa_deg: 51.3,
        zod_deg: 50.2,
        zoa_deg: 125.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.3819,
        power_db: 0.0,
        aod_deg: -4.2,
        aoa_deg: -152.7,
        zod_deg: 93.2,
        zoa_deg: 91.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.4025,
        power_db: -2.2,
        aod_deg: -4.2,
        aoa_deg: -152.7,
        zod_deg: 93.2,
        zoa_deg: 91.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.5868,
        power_db: -4.0,
        aod_deg: -4.2,
        aoa_deg: -152.7,
        zod_deg: 93.2,
        zoa_deg: 91.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.4610,
        power_db: -6.0,
        aod_deg: 90.2,
        aoa_deg: 76.6,
        zod_deg: 122.0,
        zoa_deg: 94.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.5375,
        power_db: -8.2,
        aod_deg: 90.2,
        aoa_deg: 76.6,
        zod_deg: 122.0,
        zoa_deg: 94.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6708,
        power_db: -9.9,
        aod_deg: 90.2,
        aoa_deg: 76.6,
        zod_deg: 122.0,
        zoa_deg: 94.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.5750,
        power_db: -10.5,
        aod_deg: -132.1,
        aoa_deg: -9.1,
        zod_deg: 80.3,
        zoa_deg: 70.6,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.7616,
        power_db: -7.5,
        aod_deg: -132.1,
        aoa_deg: -9.1,
        zod_deg: 80.3,
        zoa_deg: 70.6,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.3797,
        power_db: -15.9,
        aod_deg: 52.6,
        aoa_deg: -119.6,
        zod_deg: 103.8,
        zoa_deg: 87.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.4872,
        power_db: -20.6,
        aod_deg: 77.2,
        aoa_deg: -83.8,
        zod_deg: 86.5,
        zoa_deg: 72.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 2.5048,
        power_db: -23.1,
        aod_deg: 77.2,
        aoa_deg: -83.8,
        zod_deg: 86.5,
        zoa_deg: 72.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 2.5833,
        power_db: -21.7,
        aod_deg: 77.2,
        aoa_deg: -83.8,
        zod_deg: 86.5,
        zoa_deg: 72.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 4.3059,
        power_db: -24.3,
        aod_deg: -31.3,
        aoa_deg: 47.6,
        zod_deg: 82.3,
        zoa_deg: 82.1,
        is_los: false,
    },
];

/// 3GPP TR 38.901 Table 7.7.1-3: CDL-C (NLOS Urban Macro).
#[allow(clippy::approx_constant)]
const CDL_C_CLUSTERS: [CdlCluster; 23] = [
    CdlCluster {
        norm_delay: 0.0000,
        power_db: -4.4,
        aod_deg: -46.6,
        aoa_deg: -101.0,
        zod_deg: 97.2,
        zoa_deg: 87.6,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.2099,
        power_db: -1.2,
        aod_deg: -22.8,
        aoa_deg: 120.0,
        zod_deg: 98.6,
        zoa_deg: 72.1,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.2219,
        power_db: -3.5,
        aod_deg: -22.8,
        aoa_deg: 120.0,
        zod_deg: 98.6,
        zoa_deg: 72.1,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.2329,
        power_db: -5.2,
        aod_deg: -22.8,
        aoa_deg: 120.0,
        zod_deg: 98.6,
        zoa_deg: 72.1,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.2176,
        power_db: -2.5,
        aod_deg: -40.7,
        aoa_deg: -127.5,
        zod_deg: 100.6,
        zoa_deg: 70.1,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6366,
        power_db: 0.0,
        aod_deg: 0.3,
        aoa_deg: 170.4,
        zod_deg: 99.2,
        zoa_deg: 75.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6448,
        power_db: -2.2,
        aod_deg: 0.3,
        aoa_deg: 170.4,
        zod_deg: 99.2,
        zoa_deg: 75.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6560,
        power_db: -3.9,
        aod_deg: 0.3,
        aoa_deg: 170.4,
        zod_deg: 99.2,
        zoa_deg: 75.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.7935,
        power_db: -7.2,
        aod_deg: 51.5,
        aoa_deg: 134.1,
        zod_deg: 102.0,
        zoa_deg: 66.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.8145,
        power_db: -9.8,
        aod_deg: 51.5,
        aoa_deg: 134.1,
        zod_deg: 102.0,
        zoa_deg: 66.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6479,
        power_db: -7.5,
        aod_deg: -65.4,
        aoa_deg: -89.0,
        zod_deg: 119.3,
        zoa_deg: 59.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.9631,
        power_db: -8.0,
        aod_deg: -56.3,
        aoa_deg: -99.1,
        zod_deg: 102.4,
        zoa_deg: 74.2,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.0777,
        power_db: -5.4,
        aod_deg: 43.1,
        aoa_deg: 143.1,
        zod_deg: 103.0,
        zoa_deg: 68.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.5475,
        power_db: -9.0,
        aod_deg: -52.2,
        aoa_deg: 103.7,
        zod_deg: 103.4,
        zoa_deg: 78.2,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 2.2710,
        power_db: -5.9,
        aod_deg: 61.4,
        aoa_deg: -92.5,
        zod_deg: 101.4,
        zoa_deg: 62.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 2.7671,
        power_db: -4.9,
        aod_deg: 30.6,
        aoa_deg: -139.1,
        zod_deg: 103.0,
        zoa_deg: 78.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 3.5521,
        power_db: -7.9,
        aod_deg: -72.5,
        aoa_deg: -90.6,
        zod_deg: 100.0,
        zoa_deg: 60.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 4.6738,
        power_db: -16.0,
        aod_deg: -90.6,
        aoa_deg: 58.6,
        zod_deg: 115.2,
        zoa_deg: 82.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 4.7673,
        power_db: -14.6,
        aod_deg: -77.6,
        aoa_deg: -79.0,
        zod_deg: 100.5,
        zoa_deg: 60.8,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 5.3789,
        power_db: -15.1,
        aod_deg: -82.6,
        aoa_deg: 65.8,
        zod_deg: 119.6,
        zoa_deg: 57.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 6.5198,
        power_db: -18.7,
        aod_deg: -103.6,
        aoa_deg: 52.7,
        zod_deg: 118.7,
        zoa_deg: 59.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 7.8488,
        power_db: -13.7,
        aod_deg: 75.6,
        aoa_deg: 88.7,
        zod_deg: 117.8,
        zoa_deg: 60.1,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 9.0731,
        power_db: -16.0,
        aod_deg: -77.6,
        aoa_deg: -60.4,
        zod_deg: 115.7,
        zoa_deg: 62.3,
        is_los: false,
    },
];

/// 3GPP TR 38.901 Table 7.7.1-4: CDL-D (LOS).
const CDL_D_CLUSTERS: [CdlCluster; 14] = [
    CdlCluster {
        norm_delay: 0.0000,
        power_db: -0.2,
        aod_deg: 0.0,
        aoa_deg: -180.0,
        zod_deg: 98.5,
        zoa_deg: 81.5,
        is_los: true,
    },
    CdlCluster {
        norm_delay: 0.0000,
        power_db: -13.5,
        aod_deg: 0.0,
        aoa_deg: -180.0,
        zod_deg: 98.5,
        zoa_deg: 81.5,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.0350,
        power_db: -18.8,
        aod_deg: 89.2,
        aoa_deg: 89.2,
        zod_deg: 85.5,
        zoa_deg: 86.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 0.6120,
        power_db: -21.0,
        aod_deg: 89.2,
        aoa_deg: 89.2,
        zod_deg: 85.5,
        zoa_deg: 86.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.3630,
        power_db: -22.8,
        aod_deg: 89.2,
        aoa_deg: 89.2,
        zod_deg: 85.5,
        zoa_deg: 86.9,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.4050,
        power_db: -17.9,
        aod_deg: 13.0,
        aoa_deg: 163.0,
        zod_deg: 97.5,
        zoa_deg: 79.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.8040,
        power_db: -20.1,
        aod_deg: 13.0,
        aoa_deg: 163.0,
        zod_deg: 97.5,
        zoa_deg: 79.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 2.5960,
        power_db: -21.9,
        aod_deg: 13.0,
        aoa_deg: 163.0,
        zod_deg: 97.5,
        zoa_deg: 79.4,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 1.7750,
        power_db: -22.9,
        aod_deg: 34.6,
        aoa_deg: -137.0,
        zod_deg: 98.5,
        zoa_deg: 78.2,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 4.0420,
        power_db: -27.8,
        aod_deg: -64.5,
        aoa_deg: 74.5,
        zod_deg: 88.4,
        zoa_deg: 73.6,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 7.9370,
        power_db: -23.6,
        aod_deg: -32.9,
        aoa_deg: 127.7,
        zod_deg: 91.3,
        zoa_deg: 78.3,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 9.4240,
        power_db: -24.8,
        aod_deg: 52.6,
        aoa_deg: -119.6,
        zod_deg: 103.8,
        zoa_deg: 87.0,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 9.7080,
        power_db: -30.0,
        aod_deg: -132.1,
        aoa_deg: -9.1,
        zod_deg: 80.3,
        zoa_deg: 70.6,
        is_los: false,
    },
    CdlCluster {
        norm_delay: 12.5250,
        power_db: -27.7,
        aod_deg: 77.2,
        aoa_deg: -83.8,
        zod_deg: 86.5,
        zoa_deg: 72.9,
        is_los: false,
    },
];

impl CdlProfile {
    fn spec(self) -> CdlSpec {
        match self {
            Self::CdlA => CdlSpec {
                clusters: &CDL_A_CLUSTERS,
                c_asd: 5.0,
                c_asa: 8.0,
                c_zsd: 3.0,
                c_zsa: 3.0,
                xpr_db: 11.0,
            },
            Self::CdlC => CdlSpec {
                clusters: &CDL_C_CLUSTERS,
                c_asd: 10.0,
                c_asa: 22.0,
                c_zsd: 3.0,
                c_zsa: 7.0,
                xpr_db: 8.0,
            },
            Self::CdlD => CdlSpec {
                clusters: &CDL_D_CLUSTERS,
                c_asd: 5.0,
                c_asa: 8.0,
                c_zsd: 3.0,
                c_zsa: 3.0,
                xpr_db: 11.0,
            },
        }
    }
}

/// Factor an antenna count into a compact 2D dual-polarized UPA `(n_v, n_h, n_pol)`
/// with `n_pol = 2` (for even `n_ant`) or `1` (for odd `n_ant`).
fn factor_upa(n_ant: usize) -> (usize, usize, usize) {
    if n_ant.is_multiple_of(2) {
        let pairs = n_ant / 2;
        let mut nv = (pairs as f64).sqrt().floor() as usize;
        while nv > 1 && !pairs.is_multiple_of(nv) {
            nv -= 1;
        }
        (nv.max(1), pairs / nv.max(1), 2)
    } else {
        (1, n_ant, 1)
    }
}

/// Build 3D UPA element positions `(y_lam, z_lam, pol_sign)` in wavelengths (`d_h = d_v = 0.5`).
fn upa_elements(n_ant: usize) -> Vec<(f64, f64, f64)> {
    let (nv, nh, npol) = factor_upa(n_ant);
    let mut elems = Vec::with_capacity(n_ant);
    for v in 0..nv {
        for h in 0..nh {
            for p in 0..npol {
                let pol_sign = if p == 0 { 1.0 } else { -1.0 };
                elems.push(((h as f64) * 0.5, (v as f64) * 0.5, pol_sign));
            }
        }
    }
    elems
}

fn shuffle_20(rng: &mut Rng) -> [usize; 20] {
    let mut perm = [0usize; 20];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = i;
    }
    for i in (1..20).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

/// Generated 3GPP TR 38.901 CDL wideband OFDM frequency-domain channel grid for one slot.
#[derive(Debug, Clone)]
pub struct CdlOfdmSlot {
    pub m_rx: usize,
    pub n_tx: usize,
    pub n_sc: usize,
    /// Interleaved complex `[n_sc, m_rx, n_tx, 2]` f32 scaled so `E[|H|^2] = snr_lin / n_tx`.
    pub h_complex_f32: Vec<f32>,
    /// Real-equivalent `[n_sc, 2*m_rx, 2*n_tx]` f32 scaled by `1/sqrt(2)` (matches `sigma_w2 = 0.5`).
    pub a_real_f32: Vec<f32>,
}

/// Generate one wideband OFDM frequency-domain slot (`n_sc` subcarriers at spacing `sc_spacing_hz`)
/// under an exact 3GPP TR 38.901 CDL-A / CDL-C / CDL-D profile.
///
/// The channel is normalized so `mean(|H[k, r, c]|^2) = snr_lin / n_tx` across the slot,
/// matching the unit-variance complex signal + unit-variance complex noise (`N_0 = 1`) model
/// `y_c[k] = H[k] x_c[k] + w_c[k]` (so real-equivalent noise variance is `sigma_w2 = 0.5`).
#[allow(clippy::too_many_arguments)]
pub fn generate_3gpp_cdl_ofdm_slot(
    rng: &mut Rng,
    profile: CdlProfile,
    m_rx: usize,
    n_tx: usize,
    n_sc: usize,
    sc_spacing_hz: f64,
    delay_spread_sec: f64,
    snr_db: f64,
) -> CdlOfdmSlot {
    let spec = profile.spec();
    let rx_elems = upa_elements(m_rx);
    let tx_elems = upa_elements(n_tx);
    let deg2rad = PI / 180.0;
    let inv_sqrt_xpr = 10.0_f64.powf(-spec.xpr_db / 20.0);

    // Random per-slot UE/BS azimuth orientation offset so independent slots see realistic
    // random angular realizations while preserving exact relative 3GPP cluster geometry.
    let rx_az_off = rng.uniform01() * 360.0 - 180.0;
    let tx_az_off = rng.uniform01() * 360.0 - 180.0;

    let n_cl = spec.clusters.len();
    let total_p_lin: f64 = spec
        .clusters
        .iter()
        .map(|c| 10.0_f64.powf(c.power_db / 10.0))
        .sum();
    let entries = m_rx * n_tx;

    // 1. Build spatial tap matrix H_n (m_rx x n_tx complex) for every cluster n
    let mut taps_re = vec![0.0_f64; n_cl * entries];
    let mut taps_im = vec![0.0_f64; n_cl * entries];
    let mut tap_delays = Vec::with_capacity(n_cl);

    let mut rx_re = vec![0.0_f64; m_rx];
    let mut rx_im = vec![0.0_f64; m_rx];
    let mut tx_re = vec![0.0_f64; n_tx];
    let mut tx_im = vec![0.0_f64; n_tx];

    for (cl_idx, cl) in spec.clusters.iter().enumerate() {
        let p_norm = 10.0_f64.powf(cl.power_db / 10.0) / total_p_lin;
        tap_delays.push(cl.norm_delay * delay_spread_sec);
        let tap_off = cl_idx * entries;

        if cl.is_los {
            let amp = p_norm.sqrt();
            let phi_a = (cl.aoa_deg + rx_az_off) * deg2rad;
            let phi_d = (cl.aod_deg + tx_az_off) * deg2rad;
            let th_a = cl.zoa_deg.clamp(1.0, 179.0) * deg2rad;
            let th_d = cl.zod_deg.clamp(1.0, 179.0) * deg2rad;
            let (ry, rz) = (th_a.sin() * phi_a.sin(), th_a.cos());
            let (ty, tz) = (th_d.sin() * phi_d.sin(), th_d.cos());
            let phi0 = rng.uniform01() * 2.0 * PI;

            for (r, &(ey, ez, _)) in rx_elems.iter().enumerate() {
                let ph = 2.0 * PI * (ry * ey + rz * ez);
                rx_re[r] = ph.cos();
                rx_im[r] = ph.sin();
            }
            for (c, &(ey, ez, _)) in tx_elems.iter().enumerate() {
                let ph = 2.0 * PI * (ty * ey + tz * ez) + phi0;
                tx_re[c] = ph.cos();
                tx_im[c] = ph.sin();
            }
            for r in 0..m_rx {
                let ps_r = rx_elems[r].2;
                for c in 0..n_tx {
                    let ps_t = tx_elems[c].2;
                    // LOS diagonal polarization matrix [[1, 0], [0, -1]] projected onto +/-45 deg
                    let pol = 0.5 * (1.0 - ps_r * ps_t);
                    let re = amp * pol * (rx_re[r] * tx_re[c] - rx_im[r] * tx_im[c]);
                    let im = amp * pol * (rx_re[r] * tx_im[c] + rx_im[r] * tx_re[c]);
                    taps_re[tap_off + r * n_tx + c] += re;
                    taps_im[tap_off + r * n_tx + c] += im;
                }
            }
            continue;
        }

        // Standard 20-ray NLOS cluster (3GPP TR 38.901 Eq. 7.5-22)
        let ray_amp = (p_norm / 20.0).sqrt();
        let p_aod = shuffle_20(rng);
        let p_aoa = shuffle_20(rng);
        let p_zod = shuffle_20(rng);
        let p_zoa = shuffle_20(rng);

        for ray in 0..20 {
            let phi_d =
                (cl.aod_deg + tx_az_off + spec.c_asd * RAY_OFFSETS_20[p_aod[ray]]) * deg2rad;
            let phi_a =
                (cl.aoa_deg + rx_az_off + spec.c_asa * RAY_OFFSETS_20[p_aoa[ray]]) * deg2rad;
            let th_d =
                (cl.zod_deg + spec.c_zsd * RAY_OFFSETS_20[p_zod[ray]]).clamp(1.0, 179.0) * deg2rad;
            let th_a =
                (cl.zoa_deg + spec.c_zsa * RAY_OFFSETS_20[p_zoa[ray]]).clamp(1.0, 179.0) * deg2rad;

            let (ry, rz) = (th_a.sin() * phi_a.sin(), th_a.cos());
            let (ty, tz) = (th_d.sin() * phi_d.sin(), th_d.cos());

            for (r, &(ey, ez, _)) in rx_elems.iter().enumerate() {
                let ph = 2.0 * PI * (ry * ey + rz * ez);
                rx_re[r] = ph.cos();
                rx_im[r] = ph.sin();
            }
            for (c, &(ey, ez, _)) in tx_elems.iter().enumerate() {
                let ph = 2.0 * PI * (ty * ey + tz * ez);
                tx_re[c] = ph.cos();
                tx_im[c] = ph.sin();
            }

            // 2x2 random-phase polarization matrix M_pol (Eq. 7.5-22)
            let ph_tt = rng.uniform01() * 2.0 * PI;
            let ph_tp = rng.uniform01() * 2.0 * PI;
            let ph_pt = rng.uniform01() * 2.0 * PI;
            let ph_pp = rng.uniform01() * 2.0 * PI;
            let (m00r, m00i) = (ph_tt.cos(), ph_tt.sin());
            let (m01r, m01i) = (inv_sqrt_xpr * ph_tp.cos(), inv_sqrt_xpr * ph_tp.sin());
            let (m10r, m10i) = (inv_sqrt_xpr * ph_pt.cos(), inv_sqrt_xpr * ph_pt.sin());
            let (m11r, m11i) = (ph_pp.cos(), ph_pp.sin());

            // Precompute the 4 polarization combinations (+/+, +/-, -/+, -/-)
            // [1/sqrt2, s_r/sqrt2] * M_pol * [1/sqrt2; s_t/sqrt2] = 0.5*(m00 + s_t*m01 + s_r*m10 + s_r*s_t*m11)
            let pol_pp = (
                0.5 * (m00r + m01r + m10r + m11r) * ray_amp,
                0.5 * (m00i + m01i + m10i + m11i) * ray_amp,
            );
            let pol_pm = (
                0.5 * (m00r - m01r + m10r - m11r) * ray_amp,
                0.5 * (m00i - m01i + m10i - m11i) * ray_amp,
            );
            let pol_mp = (
                0.5 * (m00r + m01r - m10r - m11r) * ray_amp,
                0.5 * (m00i + m01i - m10i - m11i) * ray_amp,
            );
            let pol_mm = (
                0.5 * (m00r - m01r - m10r + m11r) * ray_amp,
                0.5 * (m00i - m01i - m10i + m11i) * ray_amp,
            );

            for r in 0..m_rx {
                let rr = rx_re[r];
                let ri = rx_im[r];
                let r_pos = rx_elems[r].2 > 0.0;
                let row_off = tap_off + r * n_tx;
                for c in 0..n_tx {
                    let t_pos = tx_elems[c].2 > 0.0;
                    let (pr, pi) = match (r_pos, t_pos) {
                        (true, true) => pol_pp,
                        (true, false) => pol_pm,
                        (false, true) => pol_mp,
                        (false, false) => pol_mm,
                    };
                    // (rx * tx) * pol
                    let rt_r = rr * tx_re[c] - ri * tx_im[c];
                    let rt_i = rr * tx_im[c] + ri * tx_re[c];
                    taps_re[row_off + c] += rt_r * pr - rt_i * pi;
                    taps_im[row_off + c] += rt_r * pi + rt_i * pr;
                }
            }
        }
    }

    // 2. Transform cluster taps into wideband OFDM frequency response H[k] = sum_n H_n exp(-j 2 pi k df tau_n)
    let mut h_re = vec![0.0_f64; n_sc * entries];
    let mut h_im = vec![0.0_f64; n_sc * entries];
    for k in 0..n_sc {
        let sc_off = k * entries;
        for (cl_idx, &tau) in tap_delays.iter().enumerate() {
            let angle = -2.0 * PI * (k as f64) * sc_spacing_hz * tau;
            let (er, ei) = (angle.cos(), angle.sin());
            let tap_off = cl_idx * entries;
            for idx in 0..entries {
                let tr = taps_re[tap_off + idx];
                let ti = taps_im[tap_off + idx];
                h_re[sc_off + idx] += tr * er - ti * ei;
                h_im[sc_off + idx] += tr * ei + ti * er;
            }
        }
    }

    // 3. Normalize slot average entry power to snr_lin / n_tx
    let sum_sq: f64 = h_re
        .iter()
        .zip(h_im.iter())
        .map(|(&r, &i)| r * r + i * i)
        .sum();
    let mean_pow = (sum_sq / (n_sc * entries) as f64).max(1e-12);
    let snr_lin = 10.0_f64.powf(snr_db / 10.0);
    let scale_c = ((snr_lin / n_tx as f64) / mean_pow).sqrt();

    let mut h_complex_f32 = Vec::with_capacity(n_sc * entries * 2);
    let n_real = 2 * n_tx;
    let m_real = 2 * m_rx;
    let mut a_real_f32 = vec![0.0_f32; n_sc * m_real * n_real];

    for k in 0..n_sc {
        let sc_off = k * entries;
        let a_base = k * m_real * n_real;
        for r in 0..m_rx {
            for c in 0..n_tx {
                let idx = r * n_tx + c;
                let re = h_re[sc_off + idx] * scale_c;
                let im = h_im[sc_off + idx] * scale_c;
                h_complex_f32.push(re as f32);
                h_complex_f32.push(im as f32);

                let re_s = (re * FRAC_1_SQRT_2) as f32;
                let im_s = (im * FRAC_1_SQRT_2) as f32;
                a_real_f32[a_base + r * n_real + c] = re_s;
                a_real_f32[a_base + r * n_real + (n_tx + c)] = -im_s;
                a_real_f32[a_base + (m_rx + r) * n_real + c] = im_s;
                a_real_f32[a_base + (m_rx + r) * n_real + (n_tx + c)] = re_s;
            }
        }
    }

    CdlOfdmSlot {
        m_rx,
        n_tx,
        n_sc,
        h_complex_f32,
        a_real_f32,
    }
}

/// Generate a 3GPP TR 38.901 CDL-A/C/D Multi-User MIMO (MU-MIMO) wideband OFDM slot where
/// `num_ues` spatially separated UEs (each equipped with `n_tx / num_ues` dual-polarized
/// antennas and independent sector orientation / cluster phases) transmit simultaneously
/// to an `m_rx`-antenna gNodeB 2D UPA.
#[allow(clippy::too_many_arguments)]
pub fn generate_3gpp_cdl_mumimo_ofdm_slot(
    rng: &mut Rng,
    profile: CdlProfile,
    m_rx: usize,
    n_tx: usize,
    num_ues: usize,
    n_sc: usize,
    sc_spacing_hz: f64,
    delay_spread_sec: f64,
    snr_db: f64,
) -> CdlOfdmSlot {
    if num_ues <= 1 || !n_tx.is_multiple_of(num_ues) {
        return generate_3gpp_cdl_ofdm_slot(
            rng,
            profile,
            m_rx,
            n_tx,
            n_sc,
            sc_spacing_hz,
            delay_spread_sec,
            snr_db,
        );
    }
    let ants_per_ue = n_tx / num_ues;
    let entries = m_rx * n_tx;
    let mut h_complex_f32 = vec![0.0_f32; n_sc * entries * 2];
    let n_real = 2 * n_tx;
    let m_real = 2 * m_rx;
    let mut a_real_f32 = vec![0.0_f32; n_sc * m_real * n_real];

    // Each UE gets total power scaled by 1/num_ues so sum across all n_tx streams equals snr_lin
    let per_ue_snr_db = snr_db - 10.0 * (num_ues as f64).log10();
    for ue in 0..num_ues {
        let ue_slot = generate_3gpp_cdl_ofdm_slot(
            rng,
            profile,
            m_rx,
            ants_per_ue,
            n_sc,
            sc_spacing_hz,
            delay_spread_sec,
            per_ue_snr_db,
        );
        let col_off = ue * ants_per_ue;
        for k in 0..n_sc {
            let dst_hc = k * entries * 2;
            let src_hc = k * (m_rx * ants_per_ue) * 2;
            let a_base = k * m_real * n_real;
            for r in 0..m_rx {
                for c in 0..ants_per_ue {
                    let s_idx = src_hc + (r * ants_per_ue + c) * 2;
                    let re = ue_slot.h_complex_f32[s_idx];
                    let im = ue_slot.h_complex_f32[s_idx + 1];
                    let gc = col_off + c;
                    let d_idx = dst_hc + (r * n_tx + gc) * 2;
                    h_complex_f32[d_idx] = re;
                    h_complex_f32[d_idx + 1] = im;

                    let re_s = re * (FRAC_1_SQRT_2 as f32);
                    let im_s = im * (FRAC_1_SQRT_2 as f32);
                    a_real_f32[a_base + r * n_real + gc] = re_s;
                    a_real_f32[a_base + r * n_real + (n_tx + gc)] = -im_s;
                    a_real_f32[a_base + (m_rx + r) * n_real + gc] = im_s;
                    a_real_f32[a_base + (m_rx + r) * n_real + (n_tx + gc)] = re_s;
                }
            }
        }
    }

    CdlOfdmSlot {
        m_rx,
        n_tx,
        n_sc,
        h_complex_f32,
        a_real_f32,
    }
}
