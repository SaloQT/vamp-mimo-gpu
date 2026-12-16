//! Exact CPU f64 reference implementation of the eigen-form VAMP + bounded
//! local-ML + calibrated soft-LLR MIMO detector and linear MMSE baseline.
//!
//! Uses only symmetric eigendecomposition `G = A^T A = V diag(lam) V^T` and
//! `b = A^T y`, matching the GPU WGSL pipeline 1-to-1 so `cargo test` can
//! cross-check every GPU kernel directly against f64 CPU math.

use crate::constellation::Constellation;

/// Result of detecting one real-equivalent MIMO vector.
#[derive(Debug, Clone)]
pub struct CpuDetectResult {
    pub symbols: Vec<f64>,
    pub bits: Vec<u8>,
    pub llrs: Vec<f32>,
    pub residual_sq: f64,
}

/// Precomputed symmetric Gram eigenbasis for `A` (`m x n`):
/// `G = A^T A = V diag(lam) V^T`, where `V` is stored row-major (`n x n`)
/// with eigenvector `k` in column `k` (`V[row * n + k]`).
#[derive(Debug, Clone)]
pub struct EigenChannel {
    pub m: usize,
    pub n: usize,
    pub g: Vec<f64>,
    pub diag_g: Vec<f64>,
    pub v: Vec<f64>,
    pub lam: Vec<f64>,
}

/// Compute `G = A^T A` (row-major `n x n`) and its symmetric eigendecomposition
/// via Cyclic Jacobi rotations (100% deterministic, zero external BLAS crates).
pub fn precompute_eigen_channel(a: &[f64], m: usize, n: usize) -> EigenChannel {
    assert_eq!(a.len(), m * n);
    let mut g = vec![0.0_f64; n * n];
    for r in 0..m {
        let row = &a[r * n..(r + 1) * n];
        for i in 0..n {
            let ai = row[i];
            for j in i..n {
                g[i * n + j] += ai * row[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            g[i * n + j] = g[j * n + i];
        }
    }
    let diag_g: Vec<f64> = (0..n).map(|i| g[i * n + i]).collect();
    let (v, lam) = symmetric_jacobi_eigen(&g, n, 12);
    EigenChannel {
        m,
        n,
        g,
        diag_g,
        v,
        lam,
    }
}

/// Cyclic Jacobi eigensolver for symmetric `n x n` matrix `g`.
/// Returns `(V, lam)` where `G = V diag(lam) V^T` and `lam[k] >= 0` is sorted
/// descending. Column `k` of `V` is eigenvector `k`.
pub fn symmetric_jacobi_eigen(g: &[f64], n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = g.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Update diagonal and zero (p, q)
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                // Update remaining entries of rows/cols p and q
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
                // Accumulate eigenvectors V = V * J(p, q, c, s)
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-11 {
            break;
        }
    }

    // Sort eigenvalues descending
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut lam = vec![0.0_f64; n];
    let mut v_sorted = vec![0.0_f64; n * n];
    for (new_k, &old_k) in order.iter().enumerate() {
        lam[new_k] = a[old_k * n + old_k].max(0.0);
        for r in 0..n {
            v_sorted[r * n + new_k] = v[r * n + old_k];
        }
    }
    (v_sorted, lam)
}

fn logsumexp_slice(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = vals.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

fn bit_llrs_from_symbol_logp(
    logp: &[f64],
    n: usize,
    constellation: Constellation,
    clip: f64,
) -> Vec<f32> {
    let pam = constellation.pam_size();
    let bpr = constellation.bits_per_real();
    let mut out = Vec::with_capacity(n * bpr);
    let mut l1_buf = [0.0_f64; 16];
    let mut l0_buf = [0.0_f64; 16];
    for j in 0..n {
        let lp = &logp[j * pam..(j + 1) * pam];
        for b in 0..bpr {
            let shift = bpr - 1 - b;
            let mut n1 = 0usize;
            let mut n0 = 0usize;
            for (s, &val) in lp.iter().enumerate() {
                if ((constellation.gray_code(s) >> shift) & 1) == 1 {
                    l1_buf[n1] = val;
                    n1 += 1;
                } else {
                    l0_buf[n0] = val;
                    n0 += 1;
                }
            }
            let llr = (logsumexp_slice(&l1_buf[..n1]) - logsumexp_slice(&l0_buf[..n0]))
                .clamp(-clip, clip);
            out.push(llr as f32);
        }
    }
    out
}

/// Linear MMSE receiver with exact post-equalization SINR soft LLRs using `(V, lam, b)`.
pub fn detect_mmse_cpu(
    ch: &EigenChannel,
    b_vec: &[f64],
    y_norm_sq: f64,
    sigma_w2: f64,
    constellation: Constellation,
) -> CpuDetectResult {
    let n = ch.n;
    let syms = constellation.pam_symbols();
    let pam = syms.len();

    // x_eq = (G + sigma_w2 I)^-1 b = V diag(1 / (lam + sigma_w2)) V^T b
    let mut b_proj = vec![0.0_f64; n];
    for k in 0..n {
        let mut s = 0.0;
        for r in 0..n {
            s += ch.v[r * n + k] * b_vec[r];
        }
        b_proj[k] = s;
    }

    let inv_d: Vec<f64> = ch.lam.iter().map(|&l| 1.0 / (l + sigma_w2)).collect();
    let mut x_eq = vec![0.0_f64; n];
    let mut diag_ginv = vec![0.0_f64; n];
    for r in 0..n {
        let mut sx = 0.0;
        let mut sd = 0.0;
        for k in 0..n {
            let vrk = ch.v[r * n + k];
            sx += vrk * (b_proj[k] * inv_d[k]);
            sd += vrk * vrk * inv_d[k];
        }
        x_eq[r] = sx;
        diag_ginv[r] = sd;
    }

    let mut logp = vec![0.0_f64; n * pam];
    let mut hard_syms = Vec::with_capacity(n);
    let mut bits = Vec::with_capacity(n * constellation.bits_per_real());
    for j in 0..n {
        let mu = (1.0 - sigma_w2 * diag_ginv[j]).clamp(1e-6, 1.0 - 1e-7);
        let z = x_eq[j] / mu;
        let eff_prec = (mu / (1.0 - mu)).min(1e9);
        for (a, &sym) in syms.iter().enumerate() {
            let diff = z - sym;
            logp[j * pam + a] = -0.5 * eff_prec * diff * diff;
        }
        let idx = constellation.nearest_idx(z);
        hard_syms.push(syms[idx]);
        constellation.idx_to_bits(idx, &mut bits);
    }

    let llrs = bit_llrs_from_symbol_logp(&logp, n, constellation, 20.0);
    let res_sq = quad_residual(&ch.g, b_vec, y_norm_sq, &hard_syms);
    CpuDetectResult {
        symbols: hard_syms,
        bits,
        llrs,
        residual_sq: res_sq,
    }
}

fn quad_residual(g: &[f64], b_vec: &[f64], y_norm_sq: f64, x: &[f64]) -> f64 {
    let n = x.len();
    let mut xgx = 0.0;
    let mut bx = 0.0;
    for i in 0..n {
        let mut row_dot = 0.0;
        for j in 0..n {
            row_dot += g[i * n + j] * x[j];
        }
        xgx += x[i] * row_dot;
        bx += b_vec[i] * x[i];
    }
    (y_norm_sq + xgx - 2.0 * bx).max(0.0)
}

/// Eigen-form VAMP + bounded coordinate descent + pairwise 2-flip + 2^K subcube
/// local-ML + calibrated soft LLRs (exact CPU reference).
pub fn detect_vamp_ml_cpu(
    ch: &EigenChannel,
    b_vec: &[f64],
    y_norm_sq: f64,
    sigma_w2: f64,
    constellation: Constellation,
    subcube_k: usize,
) -> CpuDetectResult {
    let n = ch.n;
    let syms = constellation.pam_symbols();
    let pam = syms.len();
    let gamma_w = 1.0 / sigma_w2.max(1e-12);

    // Pre-project b_proj = V^T b once
    let mut b_proj = vec![0.0_f64; n];
    for k in 0..n {
        let mut s = 0.0;
        for r in 0..n {
            s += ch.v[r * n + k] * b_vec[r];
        }
        b_proj[k] = s;
    }

    let cond = if n > 0 {
        (ch.lam[0].max(0.0) / ch.lam[n - 1].max(1e-12)).sqrt()
    } else {
        1.0
    };
    let eff_damp = if cond > 15.0 { 0.65 } else { 0.80 };
    let eff_iters = if cond > 15.0 { 35 } else { 25 };

    let run_vamp = |max_iters: usize, damp: f64| {
        let mut r2 = vec![0.0_f64; n];
        let mut gamma2 = 1.0_f64;
        let mut r1 = vec![0.0_f64; n];
        let mut gamma1 = 1.0_f64;
        let mut has_r1 = false;

        let mut p2 = vec![0.0_f64; n];
        let mut tmp = vec![0.0_f64; n];
        let mut x2_hat = vec![0.0_f64; n];
        let mut x1_hat = vec![0.0_f64; n];
        let mut logp = vec![0.0_f64; n * pam];
        let mut hard = vec![0.0_f64; n];

        let mut best_hard = vec![0.0_f64; n];
        let mut best_logp = vec![0.0_f64; n * pam];
        let mut best_res = f64::INFINITY;

        for it in 0..max_iters {
            // Step A: LMMSE in eigenbasis
            for k in 0..n {
                let mut s = 0.0;
                for r in 0..n {
                    s += ch.v[r * n + k] * r2[r];
                }
                p2[k] = s;
            }
            let mut sum_div = 0.0;
            for k in 0..n {
                let d = gamma_w * ch.lam[k] + gamma2;
                tmp[k] = gamma_w * (b_proj[k] - ch.lam[k] * p2[k]) / d;
                sum_div += gamma2 / d;
            }
            let alpha2 = (sum_div / n as f64).clamp(1e-6, 1.0 - 1e-6);

            for r in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    s += ch.v[r * n + k] * tmp[k];
                }
                x2_hat[r] = r2[r] + s;
            }

            let gamma1_raw = (gamma2 * (1.0 - alpha2) / alpha2).clamp(1e-6, 1e8);
            if has_r1 && damp < 1.0 {
                gamma1 = damp * gamma1_raw + (1.0 - damp) * gamma1;
                for j in 0..n {
                    let r1_raw = (x2_hat[j] - alpha2 * r2[j]) / (1.0 - alpha2);
                    r1[j] = damp * r1_raw + (1.0 - damp) * r1[j];
                }
            } else {
                gamma1 = gamma1_raw;
                for j in 0..n {
                    r1[j] = (x2_hat[j] - alpha2 * r2[j]) / (1.0 - alpha2);
                }
                has_r1 = true;
            }

            // Step B: Discrete MMSE denoiser
            let mut sum_var = 0.0;
            for j in 0..n {
                let mut max_lp = f64::NEG_INFINITY;
                let mut lp_local = [0.0_f64; 16];
                for (a, &sym) in syms.iter().enumerate() {
                    let diff = r1[j] - sym;
                    let val = -0.5 * gamma1 * diff * diff;
                    lp_local[a] = val;
                    if val > max_lp {
                        max_lp = val;
                    }
                }
                let mut w_sum = 0.0;
                let mut best_a = 0usize;
                let mut best_w = -1.0;
                let mut w_local = [0.0_f64; 16];
                for a in 0..pam {
                    let shifted = lp_local[a] - max_lp;
                    logp[j * pam + a] = shifted;
                    let w = shifted.exp();
                    w_local[a] = w;
                    w_sum += w;
                    if w > best_w {
                        best_w = w;
                        best_a = a;
                    }
                }
                let inv_w = 1.0 / w_sum;
                let mut mean = 0.0;
                for (a, &sym) in syms.iter().enumerate() {
                    mean += (w_local[a] * inv_w) * sym;
                }
                let mut var = 0.0;
                for (a, &sym) in syms.iter().enumerate() {
                    let diff = sym - mean;
                    var += (w_local[a] * inv_w) * diff * diff;
                }
                x1_hat[j] = mean;
                hard[j] = syms[best_a];
                sum_var += var;
            }

            let res_sq = quad_residual(&ch.g, b_vec, y_norm_sq, &hard);
            if res_sq < best_res {
                best_res = res_sq;
                best_hard.copy_from_slice(&hard);
                best_logp.copy_from_slice(&logp);
            }

            let alpha1 = (gamma1 * (sum_var / n as f64)).clamp(1e-6, 1.0 - 1e-6);
            let gamma2_raw = (gamma1 * (1.0 - alpha1) / alpha1).clamp(1e-6, 1e8);
            let mut diff_sq = 0.0;
            let mut norm_sq = 0.0;
            for j in 0..n {
                let d = x1_hat[j] - x2_hat[j];
                diff_sq += d * d;
                norm_sq += x1_hat[j] * x1_hat[j];
            }
            if it > 0 && damp < 1.0 {
                gamma2 = damp * gamma2_raw + (1.0 - damp) * gamma2;
                for j in 0..n {
                    let r2_raw = (x1_hat[j] - alpha1 * r1[j]) / (1.0 - alpha1);
                    r2[j] = damp * r2_raw + (1.0 - damp) * r2[j];
                }
            } else {
                gamma2 = gamma2_raw;
                for j in 0..n {
                    r2[j] = (x1_hat[j] - alpha1 * r1[j]) / (1.0 - alpha1);
                }
            }
            if it >= 3 && (diff_sq / norm_sq.max(1e-18)).sqrt() < 1e-4 {
                break;
            }
        }
        (best_hard, best_logp, best_res)
    };

    let (mut x_cur, mut vamp_logp, mut res_cur) = run_vamp(eff_iters, eff_damp);
    if res_cur > 1.25 * (ch.m as f64) * sigma_w2 {
        let (x_b, lp_b, res_b) = run_vamp(40, 0.45);
        if res_b < res_cur {
            x_cur = x_b;
            vamp_logp = lp_b;
            res_cur = res_b;
        }
    }
    let _ = res_cur;

    // 2. Bounded discrete local-ML polish: 1-coord descent -> pairwise 2-flip -> 2^K subcube
    let mut grad = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = -b_vec[i];
        for j in 0..n {
            s += ch.g[i * n + j] * x_cur[j];
        }
        grad[i] = s;
    }

    coord_descent(&ch.g, &ch.diag_g, &mut x_cur, &mut grad, syms, 4 * n);
    pairwise_polish(&ch.g, &ch.diag_g, &mut x_cur, &mut grad, syms, 16, 4);

    let (idx_sub, alt_sub, costs_sub) =
        subcube_polish(&ch.g, &ch.diag_g, &mut x_cur, &mut grad, syms, subcube_k);
    coord_descent(&ch.g, &ch.diag_g, &mut x_cur, &mut grad, syms, n);

    let res_final = quad_residual(&ch.g, b_vec, y_norm_sq, &x_cur);

    // 3. Calibrated soft LLRs (VAMP + noise-floor-gated subcube list refinement)
    let mut llrs = bit_llrs_from_symbol_logp(&vamp_logp, n, constellation, 20.0);
    let noise_ratio = res_final / ((ch.m as f64) * sigma_w2).max(1e-12);
    if noise_ratio <= 1.25 && cond <= 40.0 && !idx_sub.is_empty() {
        let sigma_eff2 = sigma_w2.max(res_final / ch.m.max(1) as f64);
        let min_c = costs_sub.iter().copied().fold(f64::INFINITY, f64::min);
        let bpr = constellation.bits_per_real();
        let k = idx_sub.len();
        let num_cands = 1usize << k;

        let base_idx: Vec<usize> = idx_sub
            .iter()
            .map(|&j| constellation.nearest_idx(x_cur[j]))
            .collect();
        let alt_idx: Vec<usize> = alt_sub
            .iter()
            .map(|&s| constellation.nearest_idx(s))
            .collect();

        for loc in 0..k {
            let j = idx_sub[loc];
            for b in 0..bpr {
                let shift = bpr - 1 - b;
                let bit_base = (constellation.gray_code(base_idx[loc]) >> shift) & 1;
                let bit_alt = (constellation.gray_code(alt_idx[loc]) >> shift) & 1;
                if bit_base == bit_alt {
                    continue;
                }
                let mut m1 = f64::NEG_INFINITY;
                let mut m0 = f64::NEG_INFINITY;
                let mut w_all = vec![0.0_f64; num_cands];
                for mask in 0..num_cands {
                    let lw = -(costs_sub[mask] - min_c) / (2.0 * sigma_eff2);
                    w_all[mask] = lw;
                    let bit_val = if ((mask >> loc) & 1) == 1 {
                        bit_alt
                    } else {
                        bit_base
                    };
                    if bit_val == 1 {
                        m1 = m1.max(lw);
                    } else {
                        m0 = m0.max(lw);
                    }
                }
                let mut s1 = 0.0;
                let mut s0 = 0.0;
                for (mask, &lw) in w_all.iter().enumerate() {
                    let bit_val = if ((mask >> loc) & 1) == 1 {
                        bit_alt
                    } else {
                        bit_base
                    };
                    if bit_val == 1 {
                        s1 += (lw - m1).exp();
                    } else {
                        s0 += (lw - m0).exp();
                    }
                }
                let llr_list = ((m1 + s1.ln()) - (m0 + s0.ln())).clamp(-20.0, 20.0) as f32;
                let pos = j * bpr + b;
                llrs[pos] = (0.5 * llr_list + 0.5 * llrs[pos]).clamp(-20.0, 20.0);
            }
        }
    }

    let mut bits = Vec::with_capacity(n * constellation.bits_per_real());
    for &s in &x_cur {
        let idx = constellation.nearest_idx(s);
        constellation.idx_to_bits(idx, &mut bits);
    }

    CpuDetectResult {
        symbols: x_cur,
        bits,
        llrs,
        residual_sq: res_final,
    }
}

/// Exact f64 CPU reference for Expectation Propagation (Cespedes et al., IEEE TCOM 2014).
pub fn detect_ep_cpu(
    ch: &EigenChannel,
    b_vec: &[f64],
    y_norm_sq: f64,
    sigma_w2: f64,
    constellation: Constellation,
    ep_iters: usize,
    damping: f64,
) -> CpuDetectResult {
    let n = ch.n;
    let syms = constellation.pam_symbols();
    let pam = syms.len();
    let gamma_w = 1.0 / sigma_w2.max(1e-12);
    let beta_old = damping.clamp(0.0, 0.9);
    let beta_new = 1.0 - beta_old;

    let mut ep_lam = vec![1.0_f64; n];
    let mut ep_gam = vec![0.0_f64; n];
    let mut tcav = vec![0.0_f64; n];
    let mut taucav = vec![1.0_f64; n];

    let mut l_mat = vec![0.0_f64; n * n];
    let mut rhs = vec![0.0_f64; n];
    let mut mu = vec![0.0_f64; n];

    for _it in 0..ep_iters {
        // 1. Q = gamma_w * G + diag(ep_lam)
        for r in 0..n {
            for c in 0..n {
                let mut v = gamma_w * ch.g[r * n + c];
                if r == c {
                    v += ep_lam[r];
                }
                l_mat[r * n + c] = v;
            }
            rhs[r] = gamma_w * b_vec[r] + ep_gam[r];
        }

        // 2. Cholesky Q = L L^T
        for k in 0..n {
            let lkk = l_mat[k * n + k].max(1e-12).sqrt();
            l_mat[k * n + k] = lkk;
            let inv_lkk = 1.0 / lkk;
            for i in (k + 1)..n {
                l_mat[i * n + k] *= inv_lkk;
            }
            for i in (k + 1)..n {
                let lik = l_mat[i * n + k];
                for j in (k + 1)..=i {
                    l_mat[i * n + j] -= lik * l_mat[j * n + k];
                }
            }
        }

        // 3. Forward & backward solve
        for k in 0..n {
            rhs[k] /= l_mat[k * n + k];
            let yk = rhs[k];
            for i in (k + 1)..n {
                rhs[i] -= l_mat[i * n + k] * yk;
            }
        }
        for rk in 0..n {
            let k = n - 1 - rk;
            mu[k] = rhs[k] / l_mat[k * n + k];
            let mk = mu[k];
            for i in 0..k {
                rhs[i] -= l_mat[k * n + i] * mk;
            }
        }

        // 4. In-place L -> L^-1
        let mut row_tmp = vec![0.0_f64; n];
        for i in 0..n {
            let lii = l_mat[i * n + i];
            for j in 0..i {
                let mut s = 0.0;
                for k in j..i {
                    s += l_mat[i * n + k] * l_mat[k * n + j];
                }
                row_tmp[j] = -s / lii;
            }
            l_mat[i * n..(i * n + i)].copy_from_slice(&row_tmp[..i]);
            l_mat[i * n + i] = 1.0 / lii;
        }

        // 5. Per-stream cavity + discrete PAM moment matching
        for j in 0..n {
            let mut sig2 = 0.0;
            for i in j..n {
                let v = l_mat[i * n + j];
                sig2 += v * v;
            }
            let inv_sig2 = 1.0 / sig2.max(1e-7);
            let tau_c = (inv_sig2 - ep_lam[j]).max(1e-5);
            let t_c = (mu[j] * inv_sig2 - ep_gam[j]) / tau_c;
            tcav[j] = t_c;
            taucav[j] = tau_c;

            let mut max_lp = f64::NEG_INFINITY;
            for &sym in syms {
                let d = t_c - sym;
                max_lp = max_lp.max(-0.5 * tau_c * d * d);
            }
            let mut w_sum = 0.0;
            let mut mean_num = 0.0;
            for &sym in syms {
                let d = t_c - sym;
                let w = (-0.5 * tau_c * d * d - max_lp).exp();
                w_sum += w;
                mean_num += w * sym;
            }
            let inv_w = 1.0 / w_sum.max(1e-30);
            let mu_p = mean_num * inv_w;
            let mut var_p = 0.0;
            for &sym in syms {
                let d = t_c - sym;
                let w = (-0.5 * tau_c * d * d - max_lp).exp();
                let dm = sym - mu_p;
                var_p += (w * inv_w) * dm * dm;
            }
            let dmin2 = match constellation {
                Constellation::Bpsk | Constellation::Qpsk => 4.0,
                Constellation::Qam16 => 0.8,
                Constellation::Qam64 => 4.0 / 21.0,
                Constellation::Qam256 => 4.0 / 85.0,
            };
            let vp_safe = var_p.max(0.035 * dmin2);
            let lam_new = (1.0 / vp_safe) - tau_c;
            let gam_new = (mu_p / vp_safe) - t_c * tau_c;
            if lam_new > 1e-5 {
                let lc = lam_new.min(2000.0);
                let scale = lc / lam_new;
                ep_lam[j] = beta_new * lc + beta_old * ep_lam[j];
                ep_gam[j] = beta_new * (gam_new * scale) + beta_old * ep_gam[j];
            }
        }
    }

    let mut logp = vec![0.0_f64; n * pam];
    let mut hard_syms = Vec::with_capacity(n);
    let mut bits = Vec::with_capacity(n * constellation.bits_per_real());
    for j in 0..n {
        for (a, &sym) in syms.iter().enumerate() {
            let d = tcav[j] - sym;
            logp[j * pam + a] = -0.5 * taucav[j] * d * d;
        }
        let idx = constellation.nearest_idx(tcav[j]);
        hard_syms.push(syms[idx]);
        constellation.idx_to_bits(idx, &mut bits);
    }
    let llrs = bit_llrs_from_symbol_logp(&logp, n, constellation, 20.0);
    let res_sq = quad_residual(&ch.g, b_vec, y_norm_sq, &hard_syms);
    CpuDetectResult {
        symbols: hard_syms,
        bits,
        llrs,
        residual_sq: res_sq,
    }
}

fn coord_descent(
    g: &[f64],
    diag_g: &[f64],
    x: &mut [f64],
    grad: &mut [f64],
    syms: &[f64],
    max_steps: usize,
) {
    let n = x.len();
    for _ in 0..max_steps {
        let mut best_j = 0usize;
        let mut best_s = x[0];
        let mut best_delta = 0.0_f64;
        for j in 0..n {
            for &sym in syms {
                let d = sym - x[j];
                if d.abs() < 1e-12 {
                    continue;
                }
                let delta = 2.0 * d * grad[j] + d * d * diag_g[j];
                if delta < best_delta {
                    best_delta = delta;
                    best_j = j;
                    best_s = sym;
                }
            }
        }
        if best_delta >= -1e-10 {
            break;
        }
        let step = best_s - x[best_j];
        x[best_j] = best_s;
        for r in 0..n {
            grad[r] += step * g[r * n + best_j];
        }
    }
}

fn coord_margins(diag_g: &[f64], x: &[f64], grad: &[f64], syms: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut alt_sym = vec![0.0_f64; n];
    let mut alt_delta = vec![f64::INFINITY; n];
    for j in 0..n {
        for &sym in syms {
            let d = sym - x[j];
            if d.abs() < 1e-12 {
                continue;
            }
            let delta = 2.0 * d * grad[j] + d * d * diag_g[j];
            if delta < alt_delta[j] {
                alt_delta[j] = delta;
                alt_sym[j] = sym;
            }
        }
    }
    (alt_sym, alt_delta)
}

fn pairwise_polish(
    g: &[f64],
    diag_g: &[f64],
    x: &mut [f64],
    grad: &mut [f64],
    syms: &[f64],
    top_m: usize,
    max_rounds: usize,
) {
    let n = x.len();
    let m = top_m.min(n);
    if m < 2 {
        return;
    }
    for _ in 0..max_rounds {
        let (alt_sym, alt_delta) = coord_margins(diag_g, x, grad, syms);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            alt_delta[a]
                .partial_cmp(&alt_delta[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let idx = &order[..m];
        let mut best_pair = (0usize, 0usize);
        let mut best_delta = 0.0_f64;
        for a in 0..m {
            let i = idx[a];
            let di = alt_sym[i] - x[i];
            for &j in &idx[(a + 1)..m] {
                let dj = alt_sym[j] - x[j];
                let pd = alt_delta[i] + alt_delta[j] + 2.0 * di * dj * g[i * n + j];
                if pd < best_delta {
                    best_delta = pd;
                    best_pair = (i, j);
                }
            }
        }
        if best_delta >= -1e-10 {
            break;
        }
        let (i, j) = best_pair;
        let di = alt_sym[i] - x[i];
        let dj = alt_sym[j] - x[j];
        x[i] = alt_sym[i];
        x[j] = alt_sym[j];
        for r in 0..n {
            grad[r] += di * g[r * n + i] + dj * g[r * n + j];
        }
        coord_descent(g, diag_g, x, grad, syms, 2 * n);
    }
}

fn subcube_polish(
    g: &[f64],
    diag_g: &[f64],
    x: &mut [f64],
    grad: &mut [f64],
    syms: &[f64],
    k_max: usize,
) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let k = k_max.min(n).min(10);
    if k == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let (alt_sym, alt_delta) = coord_margins(diag_g, x, grad, syms);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        alt_delta[a]
            .partial_cmp(&alt_delta[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let idx: Vec<usize> = order[..k].to_vec();
    let d_sub: Vec<f64> = idx.iter().map(|&j| alt_sym[j] - x[j]).collect();
    let alt_sub: Vec<f64> = idx.iter().map(|&j| alt_sym[j]).collect();
    let g_sub: Vec<f64> = idx.iter().map(|&j| grad[j]).collect();
    let mut gram_sub = vec![0.0_f64; k * k];
    for a in 0..k {
        for b in 0..k {
            gram_sub[a * k + b] = g[idx[a] * n + idx[b]];
        }
    }

    let num_cands = 1usize << k;
    let mut costs = vec![0.0_f64; num_cands];
    let mut best_mask = 0usize;
    let mut best_cost = 0.0_f64;
    for (mask, slot) in costs.iter_mut().enumerate() {
        let mut c = 0.0;
        for a in 0..k {
            if ((mask >> a) & 1) == 0 {
                continue;
            }
            let da = d_sub[a];
            c += 2.0 * da * g_sub[a] + da * da * gram_sub[a * k + a];
            for b in (a + 1)..k {
                if ((mask >> b) & 1) != 0 {
                    c += 2.0 * da * d_sub[b] * gram_sub[a * k + b];
                }
            }
        }
        *slot = c;
        if c < best_cost {
            best_cost = c;
            best_mask = mask;
        }
    }

    let mut alt_out = alt_sub;
    if best_cost < -1e-10 {
        for a in 0..k {
            if ((best_mask >> a) & 1) != 0 {
                let j = idx[a];
                let old_sym = x[j];
                let step = d_sub[a];
                x[j] = alt_out[a];
                alt_out[a] = old_sym;
                for r in 0..n {
                    grad[r] += step * g[r * n + j];
                }
            }
        }
        // Re-index costs by XOR with best_mask so mask 0 corresponds to the new x_cur
        let mut reindexed = vec![0.0_f64; num_cands];
        for mask in 0..num_cands {
            reindexed[mask] = costs[mask ^ best_mask] - best_cost;
        }
        costs = reindexed;
    }

    (idx, alt_out, costs)
}
