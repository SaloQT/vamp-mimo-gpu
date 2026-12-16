//! 5G NR OFDM DMRS pilot generation, frequency-domain Wiener/LMMSE interpolation
//! weights, linear-LS interpolation weights, and exact `f64` CPU channel estimation reference.

use std::f64::consts::PI;

/// Generate an orthogonal `n_tx x l_pilots` DFT DMRS pilot matrix (`l_pilots >= n_tx`),
/// stored as interleaved complex `[re, im]` f32 pairs, satisfying `P @ P^H = E_p * I`,
/// where `E_p = l_pilots * pilot_power` (each pilot entry has power `pilot_power`,
/// so total TX power per pilot symbol across `n_tx` antennas is `n_tx * pilot_power`).
///
/// For unit average per-stream TX power `1.0` (matching `E[|x_c|^2] = 1` per stream),
/// use `pilot_power = 1.0`, giving `P @ P^H = l_pilots * I`.
pub fn generate_dft_pilots(n_tx: usize, l_pilots: usize, pilot_power: f64) -> (Vec<f32>, f64) {
    assert!(
        l_pilots >= n_tx,
        "orthogonal pilots require l_pilots >= n_tx"
    );
    let amp = pilot_power.sqrt();
    let mut p_f32 = Vec::with_capacity(n_tx * l_pilots * 2);
    for c in 0..n_tx {
        for t in 0..l_pilots {
            let phase = -2.0 * PI * (c as f64) * (t as f64) / (l_pilots as f64);
            p_f32.push((amp * phase.cos()) as f32);
            p_f32.push((amp * phase.sin()) as f32);
        }
    }
    let pilot_energy = (l_pilots as f64) * pilot_power;
    (p_f32, pilot_energy)
}

/// Build frequency-domain Wiener/LMMSE interpolation matrix `W` of shape `[n_sc, n_pilots]`
/// (interleaved complex `[re, im]` f32 pairs):
///   `W = R_{H, H_p} * (R_{H_p, H_p} + ls_noise_var * I)^{-1}`
///
/// Uses the exponential power-delay-profile frequency correlation model:
///   `R(df_k) = 1 / (1 + j * 2 * pi * df_k * tau_rms)`
/// where `tau_rms` is the RMS delay spread in seconds and `sc_spacing_hz` is the OFDM
/// subcarrier spacing (e.g., `30_000.0` Hz for 5G NR mu=1).
/// `ls_noise_var = noise_var_complex / (pilot_energy * avg_ch_power)` is the normalized
/// LS estimation noise variance per pilot observation.
pub fn build_wiener_freq_matrix(
    n_sc: usize,
    pilot_indices: &[usize],
    sc_spacing_hz: f64,
    tau_rms_sec: f64,
    ls_noise_var: f64,
) -> Vec<f32> {
    let np = pilot_indices.len();
    assert!(np > 0 && n_sc > 0);

    // Complex frequency correlation R(k1 - k2) = 1 / (1 + j * 2*pi*(k1-k2)*df*tau_rms)
    let corr = |k1: usize, k2: usize| -> (f64, f64) {
        let dk = (k1 as f64) - (k2 as f64);
        let x = 2.0 * PI * dk * sc_spacing_hz * tau_rms_sec;
        let denom = 1.0 + x * x;
        (1.0 / denom, -x / denom)
    };

    // Assemble Hermitian positive-definite A = R_{pp} + ls_noise_var * I as real 2*np x 2*np
    let d2 = 2 * np;
    let mut a_mat = vec![0.0_f64; d2 * d2];
    let reg = ls_noise_var.max(1e-9);
    for i in 0..np {
        for j in 0..np {
            let (re, im) = corr(pilot_indices[i], pilot_indices[j]);
            let r_diag = if i == j { re + reg } else { re };
            let i_diag = if i == j { 0.0 } else { im };
            // [[Re, -Im], [Im, Re]]
            a_mat[i * d2 + j] = r_diag;
            a_mat[i * d2 + (np + j)] = -i_diag;
            a_mat[(np + i) * d2 + j] = i_diag;
            a_mat[(np + i) * d2 + (np + j)] = r_diag;
        }
    }

    // Cholesky factorization A = L L^T (d2 x d2)
    let mut l_mat = vec![0.0_f64; d2 * d2];
    for i in 0..d2 {
        for j in 0..=i {
            let mut sum = a_mat[i * d2 + j];
            for k in 0..j {
                sum -= l_mat[i * d2 + k] * l_mat[j * d2 + k];
            }
            if i == j {
                l_mat[i * d2 + j] = sum.max(1e-12).sqrt();
            } else {
                l_mat[i * d2 + j] = sum / l_mat[j * d2 + j];
            }
        }
    }

    // Solve A * x = r_k^H for each subcarrier k (since W[k, :] = r_k * A^{-1} = (A^{-1} r_k^H)^H)
    let mut w_out = Vec::with_capacity(n_sc * np * 2);
    let mut rhs = vec![0.0_f64; d2];
    let mut y = vec![0.0_f64; d2];
    let mut x = vec![0.0_f64; d2];
    for k in 0..n_sc {
        // r_k^H has entries conj(corr(k, pilot_indices[p]))
        for p in 0..np {
            let (re, im) = corr(k, pilot_indices[p]);
            rhs[p] = re;
            rhs[np + p] = -im;
        }
        // Forward solve L y = rhs
        for i in 0..d2 {
            let mut s = rhs[i];
            for j in 0..i {
                s -= l_mat[i * d2 + j] * y[j];
            }
            y[i] = s / l_mat[i * d2 + i];
        }
        // Backward solve L^T x = y
        for ri in 0..d2 {
            let i = d2 - 1 - ri;
            let mut s = y[i];
            for j in (i + 1)..d2 {
                s -= l_mat[j * d2 + i] * x[j];
            }
            x[i] = s / l_mat[i * d2 + i];
        }
        // W[k, p] = conj(x_p) = (x[p], -x[np + p])
        for p in 0..np {
            w_out.push(x[p] as f32);
            w_out.push((-x[np + p]) as f32);
        }
    }
    w_out
}

/// Build piecewise-linear LS frequency interpolation matrix `W_lin` of shape `[n_sc, n_pilots]`
/// (pure real weights stored as interleaved complex `[re, 0.0]` f32 pairs).
pub fn build_linear_ls_freq_matrix(n_sc: usize, pilot_indices: &[usize]) -> Vec<f32> {
    let np = pilot_indices.len();
    assert!(np > 0 && n_sc > 0);
    let mut w_out = vec![0.0_f32; n_sc * np * 2];
    for k in 0..n_sc {
        if np == 1 || k <= pilot_indices[0] {
            w_out[k * np * 2] = 1.0;
        } else if k >= pilot_indices[np - 1] {
            w_out[(k * np + (np - 1)) * 2] = 1.0;
        } else {
            // Find bracketing pilot interval [pilot_indices[p], pilot_indices[p+1]]
            let mut p = 0usize;
            while p + 1 < np && pilot_indices[p + 1] < k {
                p += 1;
            }
            let k0 = pilot_indices[p] as f64;
            let k1 = pilot_indices[p + 1] as f64;
            let t = ((k as f64) - k0) / (k1 - k0).max(1.0);
            w_out[(k * np + p) * 2] = (1.0 - t) as f32;
            w_out[(k * np + p + 1) * 2] = t as f32;
        }
    }
    w_out
}

/// Exact `f64` CPU reference for OFDM DMRS LS + Frequency-Domain Wiener/Linear Interpolation.
/// Returns `(h_est_c, a_est_real)` matching `shaders/ofdm_chest_gpu.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn estimate_ofdm_channel_cpu(
    y_pilots: &[f32],
    pilot_mat: &[f32],
    w_freq: &[f32],
    m_rx: usize,
    n_tx: usize,
    l_pilots: usize,
    n_pilots: usize,
    n_sc: usize,
    num_slots: usize,
    inv_pilot_energy: f64,
    real_scale: f64,
) -> (Vec<f32>, Vec<f32>) {
    let entries = m_rx * n_tx;
    let mut h_ls = vec![0.0_f64; num_slots * n_pilots * entries * 2];

    for slot in 0..num_slots {
        for p in 0..n_pilots {
            let sp = slot * n_pilots + p;
            let y_base = sp * m_rx * l_pilots * 2;
            let h_base = sp * entries * 2;
            for r in 0..m_rx {
                for c in 0..n_tx {
                    let mut re = 0.0_f64;
                    let mut im = 0.0_f64;
                    for t in 0..l_pilots {
                        let yr = y_pilots[y_base + (r * l_pilots + t) * 2] as f64;
                        let yi = y_pilots[y_base + (r * l_pilots + t) * 2 + 1] as f64;
                        let pr = pilot_mat[(c * l_pilots + t) * 2] as f64;
                        let pi = pilot_mat[(c * l_pilots + t) * 2 + 1] as f64;
                        re += yr * pr + yi * pi;
                        im += yi * pr - yr * pi;
                    }
                    let idx = r * n_tx + c;
                    h_ls[h_base + idx * 2] = re * inv_pilot_energy;
                    h_ls[h_base + idx * 2 + 1] = im * inv_pilot_energy;
                }
            }
        }
    }

    let mut h_est_c = vec![0.0_f32; num_slots * n_sc * entries * 2];
    let n_real = 2 * n_tx;
    let m_real = 2 * m_rx;
    let mut a_est_real = vec![0.0_f32; num_slots * n_sc * m_real * n_real];

    for slot in 0..num_slots {
        let slot_ls_base = slot * n_pilots * entries * 2;
        for k in 0..n_sc {
            let sk = slot * n_sc + k;
            let hc_base = sk * entries * 2;
            let a_base = sk * m_real * n_real;
            for r in 0..m_rx {
                for c in 0..n_tx {
                    let idx = r * n_tx + c;
                    let mut re = 0.0_f64;
                    let mut im = 0.0_f64;
                    for p in 0..n_pilots {
                        let wr = w_freq[(k * n_pilots + p) * 2] as f64;
                        let wi = w_freq[(k * n_pilots + p) * 2 + 1] as f64;
                        let off = slot_ls_base + (p * entries + idx) * 2;
                        let hr = h_ls[off];
                        let hi = h_ls[off + 1];
                        re += wr * hr - wi * hi;
                        im += wr * hi + wi * hr;
                    }
                    h_est_c[hc_base + idx * 2] = re as f32;
                    h_est_c[hc_base + idx * 2 + 1] = im as f32;

                    let re_s = (re * real_scale) as f32;
                    let im_s = (im * real_scale) as f32;
                    a_est_real[a_base + r * n_real + c] = re_s;
                    a_est_real[a_base + r * n_real + (n_tx + c)] = -im_s;
                    a_est_real[a_base + (m_rx + r) * n_real + c] = im_s;
                    a_est_real[a_base + (m_rx + r) * n_real + (n_tx + c)] = re_s;
                }
            }
        }
    }

    (h_est_c, a_est_real)
}
