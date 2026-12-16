//! Real end-to-end GPU vs CPU accuracy, eigenbasis, constellation, and LDPC tests.

use std::process::Command;

use vamp_mimo_gpu::bit_error_rate;
use vamp_mimo_gpu::constellation::{
    Constellation, Rng, compute_gmi, generate_channel, generate_dualpol_cluster_channel,
};
use vamp_mimo_gpu::cpu_ref::{
    detect_ep_cpu, detect_mmse_cpu, detect_vamp_ml_cpu, precompute_eigen_channel,
};
use vamp_mimo_gpu::gpu::{GpuMimoEngine, SolverBackend};
use vamp_mimo_gpu::ldpc::LdpcCode;

#[test]
fn cli_info_reports_gpu() {
    let out = Command::new(env!("CARGO_BIN_EXE_vamp-mimo"))
        .arg("info")
        .output()
        .expect("run vamp-mimo info");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("GPU Adapter"), "stdout: {stdout}");
    assert!(stdout.contains("Backend"), "stdout: {stdout}");
}

#[test]
fn gpu_jacobi_eigendecomposition_reconstructs_rectangular_correlated_gram() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(101);
    // Verify all 3 Jacobi paths: All-LDS fast32 (n=32), LDS (n=48), and global (n=80)
    for (num_ch, m_rx, n_tx) in [
        (4usize, 24usize, 16usize),
        (3usize, 24usize, 24usize),
        (2usize, 40usize, 40usize),
    ] {
        let m_real = 2 * m_rx;
        let n_real = 2 * n_tx;

        let mut a_all = Vec::with_capacity(num_ch * m_real * n_real);
        let mut cpu_chs = Vec::with_capacity(num_ch);
        for _ in 0..num_ch {
            let (a_f64, _, _, _) =
                generate_channel(&mut rng, m_rx, n_tx, Constellation::Qam16, 16.0, 0.7, 0.5);
            cpu_chs.push(precompute_eigen_channel(&a_f64, m_real, n_real));
            a_all.extend(a_f64.iter().map(|&v| v as f32));
        }

        let (g_gpu, v_gpu, lam_gpu) = engine
            .debug_eigen_batch(&a_all, m_real, n_real, num_ch, 10)
            .expect("gpu eigen");

        for c in 0..num_ch {
            let g_c = &g_gpu[c * n_real * n_real..(c + 1) * n_real * n_real];
            let v_c = &v_gpu[c * n_real * n_real..(c + 1) * n_real * n_real];
            let lam_c = &lam_gpu[c * n_real..(c + 1) * n_real];

            // 1. Check G = V diag(lam) V^T reconstruction error
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for i in 0..n_real {
                for j in 0..n_real {
                    let mut recon = 0.0_f64;
                    for k in 0..n_real {
                        recon += (v_c[i * n_real + k] as f64)
                            * (lam_c[k] as f64)
                            * (v_c[j * n_real + k] as f64);
                    }
                    let truth = cpu_chs[c].g[i * n_real + j];
                    let d = recon - truth;
                    err_sq += d * d;
                    ref_sq += truth * truth;
                    let dg = (g_c[i * n_real + j] as f64) - truth;
                    assert!(dg.abs() < 1e-3, "Gram mismatch at ch {c} ({i},{j}): {dg}");
                }
            }
            let rel_err = (err_sq / ref_sq).sqrt();
            assert!(
                rel_err < 1e-4,
                "Eigen reconstruction rel error too large on n={n_real} ch {c}: {rel_err}"
            );

            // 2. Check V^T V == I orthogonality
            let mut max_orth_err = 0.0_f64;
            for i in 0..n_real {
                for j in 0..n_real {
                    let mut dot = 0.0_f64;
                    for r in 0..n_real {
                        dot += (v_c[r * n_real + i] as f64) * (v_c[r * n_real + j] as f64);
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    max_orth_err = max_orth_err.max((dot - target).abs());
                }
            }
            assert!(
                max_orth_err < 1e-4,
                "Eigenvector orthogonality error too large on n={n_real} ch {c}: {max_orth_err}"
            );
        }
    }
}

#[test]
fn gpu_mmse_and_vamp_match_cpu_across_constellations_and_beat_mmse() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(2026);

    let cases = [
        (Constellation::Bpsk, 32usize, 32usize, 10.0, 0.5),
        (Constellation::Qpsk, 16usize, 16usize, 9.0, 0.6),
        (Constellation::Qam16, 16usize, 16usize, 18.0, 0.5),
        (Constellation::Qam64, 16usize, 12usize, 22.0, 0.5), // rectangular 32 x 24
    ];

    for (constellation, m_rx, n_tx, snr_db, corr) in cases {
        let num_ch = 8usize;
        let syms_per_ch = 4usize;
        let m_real = if constellation.is_complex() {
            2 * m_rx
        } else {
            m_rx
        };
        let n_real = if constellation.is_complex() {
            2 * n_tx
        } else {
            n_tx
        };
        let bpr = constellation.bits_per_real();

        let mut a_mats = Vec::new();
        let mut y_vecs = Vec::new();
        let mut true_bits = Vec::new();
        let mut cpu_mmse_llrs = Vec::new();
        let mut cpu_vamp_bits = Vec::new();
        let mut cpu_vamp_llrs = Vec::new();
        let mut sw2_f32 = 1.0_f32;

        for _ in 0..num_ch {
            let (a_f64, _, _, sw2) =
                generate_channel(&mut rng, m_rx, n_tx, constellation, snr_db, corr, 0.0);
            sw2_f32 = sw2 as f32;
            let ch_cpu = precompute_eigen_channel(&a_f64, m_real, n_real);
            a_mats.extend(a_f64.iter().map(|&v| v as f32));
            let noise_std = sw2.sqrt();

            for _ in 0..syms_per_ch {
                let mut sb = Vec::with_capacity(n_real * bpr);
                for _ in 0..(n_real * bpr) {
                    sb.push(rng.bit());
                }
                let x = constellation.bits_to_symbols(&sb);
                true_bits.extend_from_slice(&sb);

                let mut y_f64 = vec![0.0_f64; m_real];
                for r in 0..m_real {
                    let mut acc = 0.0;
                    for c in 0..n_real {
                        acc += a_f64[r * n_real + c] * x[c];
                    }
                    y_f64[r] = acc + noise_std * rng.normal();
                    y_vecs.push(y_f64[r] as f32);
                }

                let mut b_vec = vec![0.0_f64; n_real];
                for c in 0..n_real {
                    let mut s = 0.0;
                    for r in 0..m_real {
                        s += a_f64[r * n_real + c] * y_f64[r];
                    }
                    b_vec[c] = s;
                }
                let y_norm_sq: f64 = y_f64.iter().map(|&v| v * v).sum();

                let m_res = detect_mmse_cpu(&ch_cpu, &b_vec, y_norm_sq, sw2, constellation);
                let v_res = detect_vamp_ml_cpu(&ch_cpu, &b_vec, y_norm_sq, sw2, constellation, 8);
                cpu_mmse_llrs.extend_from_slice(&m_res.llrs);
                cpu_vamp_bits.extend_from_slice(&v_res.bits);
                cpu_vamp_llrs.extend_from_slice(&v_res.llrs);
            }
        }

        let (gpu_mmse, gpu_vamp) = engine
            .run_batch_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                sw2_f32,
                constellation,
                8,
                false,
            )
            .expect("gpu batch detect");

        // GPU MMSE LLRs must closely match CPU f64 MMSE LLRs
        let max_mmse_llr_diff = gpu_mmse
            .llrs
            .iter()
            .zip(cpu_mmse_llrs.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_mmse_llr_diff < 0.05,
            "{constellation:?} GPU vs CPU MMSE LLR max diff too large: {max_mmse_llr_diff}"
        );

        let gpu_mmse_gmi = compute_gmi(&true_bits, &gpu_mmse.llrs);
        let gpu_vamp_gmi = compute_gmi(&true_bits, &gpu_vamp.llrs);
        let cpu_vamp_gmi = compute_gmi(&true_bits, &cpu_vamp_llrs);
        let gpu_vamp_ber = bit_error_rate(&true_bits, &gpu_vamp.bits);
        let cpu_vamp_ber = bit_error_rate(&true_bits, &cpu_vamp_bits);
        let gpu_mmse_ber = bit_error_rate(&true_bits, &gpu_mmse.bits);

        // GPU VAMP+ML must closely track CPU f64 VAMP+ML on both GMI and BER
        assert!(
            (gpu_vamp_gmi - cpu_vamp_gmi).abs() < 0.03,
            "{constellation:?} GPU GMI ({gpu_vamp_gmi:.4}) vs CPU GMI ({cpu_vamp_gmi:.4}); GPU BER ({gpu_vamp_ber:.4}) vs CPU BER ({cpu_vamp_ber:.4})"
        );
        assert!(
            (gpu_vamp_ber - cpu_vamp_ber).abs() < 0.015,
            "{constellation:?} GPU BER ({gpu_vamp_ber:.4}) diverged from CPU BER ({cpu_vamp_ber:.4})"
        );
        // And GPU VAMP+ML must strictly beat GPU MMSE on both GMI and BER
        assert!(
            gpu_vamp_gmi > gpu_mmse_gmi,
            "{constellation:?} expected VAMP+ML GMI ({gpu_vamp_gmi:.4}) > MMSE GMI ({gpu_mmse_gmi:.4})"
        );
        assert!(
            gpu_vamp_ber < gpu_mmse_ber,
            "{constellation:?} expected VAMP+ML BER ({gpu_vamp_ber:.4}) < MMSE BER ({gpu_mmse_ber:.4})"
        );
    }
}

#[test]
fn ldpc_encode_and_soft_decode_recovers_noisy_codeword() {
    let code = LdpcCode::rate_half(256, 0x1234_5678);
    let mut rng = Rng::new(77);
    let info: Vec<u8> = (0..256).map(|_| rng.bit()).collect();
    let cw = code.encode(&info);
    assert!(code.syndrome_ok(&cw));

    // Transmit over BPSK AWGN at Es/N0 = 3 dB (raw BER ~ 8%)
    let snr_lin = 10.0_f64.powf(3.0 / 10.0);
    let noise_std = (1.0 / (2.0 * snr_lin)).sqrt();
    let llrs: Vec<f32> = cw
        .iter()
        .map(|&b| {
            let x = if b == 1 { 1.0 } else { -1.0 };
            let y = x + noise_std * rng.normal();
            (2.0 * y / (noise_std * noise_std)) as f32
        })
        .collect();

    let (decoded, converged) = code.decode_min_sum(&llrs, 35, 0.75);
    assert!(converged, "LDPC failed to converge at 3 dB BPSK");
    assert_eq!(&decoded[..256], &info[..]);
}

#[test]
fn gpu_cg_vamp_matches_eigen_vamp_and_handles_256qam_cdl_and_n256() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(9070);

    // 1. Compare CG-VAMP directly against Eigen-VAMP on 256-QAM 3GPP CDL + 16-QAM correlated
    for (label, constellation, m_rx, n_tx, snr_db, cdl) in [
        (
            "32x32 16QAM corr",
            Constellation::Qam16,
            32,
            32,
            18.0,
            false,
        ),
        (
            "32x16 256QAM DualPol",
            Constellation::Qam256,
            32,
            16,
            26.0,
            true,
        ),
    ] {
        let num_ch = 8usize;
        let syms_per_ch = 4usize;
        let m_real = 2 * m_rx;
        let n_real = 2 * n_tx;
        let bpr = constellation.bits_per_real();

        let mut a_mats = Vec::new();
        let mut y_vecs = Vec::new();
        let mut true_bits = Vec::new();
        for _ in 0..num_ch {
            let (a_f64, _, _, sw2) = if cdl {
                generate_dualpol_cluster_channel(
                    &mut rng,
                    m_rx,
                    n_tx,
                    constellation,
                    snr_db,
                    20,
                    12.0,
                )
            } else {
                generate_channel(&mut rng, m_rx, n_tx, constellation, snr_db, 0.6, 0.0)
            };
            a_mats.extend(a_f64.iter().map(|&v| v as f32));
            let noise_std = sw2.sqrt();
            for _ in 0..syms_per_ch {
                let sb: Vec<u8> = (0..(n_real * bpr)).map(|_| rng.bit()).collect();
                let x = constellation.bits_to_symbols(&sb);
                true_bits.extend_from_slice(&sb);
                for r in 0..m_real {
                    let mut acc = 0.0;
                    for c in 0..n_real {
                        acc += a_f64[r * n_real + c] * x[c];
                    }
                    y_vecs.push((acc + noise_std * rng.normal()) as f32);
                }
            }
        }

        let (eig_mmse, eig_vamp) = engine
            .run_batch_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                0.5,
                constellation,
                8,
                false,
            )
            .expect("eigen run");
        let (cg_mmse, cg_vamp) = engine
            .run_batch_cg_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                0.5,
                constellation,
                8,
                false,
            )
            .expect("cg run");

        let eig_gmi = compute_gmi(&true_bits, &eig_vamp.llrs);
        let cg_gmi = compute_gmi(&true_bits, &cg_vamp.llrs);
        let mmse_gmi = compute_gmi(&true_bits, &eig_mmse.llrs);
        let cg_mmse_gmi = compute_gmi(&true_bits, &cg_mmse.llrs);
        assert!(
            (cg_gmi - eig_gmi).abs() < 0.04,
            "{label}: CG-VAMP GMI ({cg_gmi:.4}) vs Eigen-VAMP GMI ({eig_gmi:.4})"
        );
        assert!(
            cg_gmi > mmse_gmi && cg_gmi > cg_mmse_gmi,
            "{label}: CG-VAMP GMI ({cg_gmi:.4}) must beat MMSE ({mmse_gmi:.4} / {cg_mmse_gmi:.4})"
        );
    }

    // 2. Verify matrix-free CG-VAMP scales to 128x128 complex MIMO (N = 256 real dims!)
    let (num_ch, syms_per_ch, m_rx, n_tx) = (4usize, 4usize, 128usize, 128usize);
    let (m_real, n_real) = (2 * m_rx, 2 * n_tx);
    let mut a_mats = Vec::with_capacity(num_ch * m_real * n_real);
    let mut y_vecs = Vec::with_capacity(num_ch * syms_per_ch * m_real);
    let mut true_bits = Vec::with_capacity(num_ch * syms_per_ch * n_real);
    for _ in 0..num_ch {
        let (a_f64, _, _, sw2) =
            generate_channel(&mut rng, m_rx, n_tx, Constellation::Qpsk, 9.0, 0.0, 0.0);
        a_mats.extend(a_f64.iter().map(|&v| v as f32));
        let noise_std = sw2.sqrt();
        for _ in 0..syms_per_ch {
            let sb: Vec<u8> = (0..n_real).map(|_| rng.bit()).collect();
            let x = Constellation::Qpsk.bits_to_symbols(&sb);
            true_bits.extend_from_slice(&sb);
            for r in 0..m_real {
                let mut acc = 0.0;
                for c in 0..n_real {
                    acc += a_f64[r * n_real + c] * x[c];
                }
                y_vecs.push((acc + noise_std * rng.normal()) as f32);
            }
        }
    }
    let (cg_mmse, cg_vamp) = engine
        .run_batch_cg_both(
            &a_mats,
            &y_vecs,
            m_real,
            n_real,
            num_ch,
            syms_per_ch,
            0.5,
            Constellation::Qpsk,
            8,
            false,
        )
        .expect("128x128 cg run");
    let mmse_ber = bit_error_rate(&true_bits, &cg_mmse.bits);
    let vamp_ber = bit_error_rate(&true_bits, &cg_vamp.bits);
    assert!(
        vamp_ber < 0.02 && vamp_ber < mmse_ber * 0.25,
        "128x128 QPSK CG-VAMP BER ({vamp_ber:.4}) should crush MMSE ({mmse_ber:.4})"
    );
}

#[test]
fn gpu_slot_vamp_and_ep_match_cpu_and_beat_mmse() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(7777);

    for (label, constellation, m_rx, n_tx, snr_db, corr, dualpol) in [
        (
            "16x16 QPSK corr",
            Constellation::Qpsk,
            16,
            16,
            9.0,
            0.7,
            false,
        ),
        (
            "16x16 16QAM corr",
            Constellation::Qam16,
            16,
            16,
            18.0,
            0.7,
            false,
        ),
        (
            "16x12 64QAM corr",
            Constellation::Qam64,
            16,
            12,
            22.0,
            0.5,
            false,
        ),
        (
            "32x16 256QAM DualPol",
            Constellation::Qam256,
            32,
            16,
            27.0,
            0.0,
            true,
        ),
    ] {
        let num_ch = 4usize;
        let syms_per_ch = 14usize;
        let m_real = 2 * m_rx;
        let n_real = 2 * n_tx;
        let bpr = constellation.bits_per_real();
        let bits_per_sym = n_real * bpr;

        let mut a_mats = Vec::with_capacity(num_ch * m_real * n_real);
        let mut y_vecs = Vec::with_capacity(num_ch * syms_per_ch * m_real);
        let mut true_bits = Vec::with_capacity(num_ch * syms_per_ch * bits_per_sym);
        let mut cpu_mmse_llrs = Vec::with_capacity(num_ch * syms_per_ch * bits_per_sym);
        let mut cpu_ep_bits = Vec::with_capacity(num_ch * syms_per_ch * bits_per_sym);
        let mut cpu_ep_llrs = Vec::with_capacity(num_ch * syms_per_ch * bits_per_sym);
        let mut sw2_f32 = 0.5_f32;

        for _ in 0..num_ch {
            let (a_f64, _, _, sw2) = if dualpol {
                generate_dualpol_cluster_channel(
                    &mut rng,
                    m_rx,
                    n_tx,
                    constellation,
                    snr_db,
                    20,
                    12.0,
                )
            } else {
                generate_channel(&mut rng, m_rx, n_tx, constellation, snr_db, corr, 0.0)
            };
            sw2_f32 = sw2 as f32;
            let noise_std = sw2.sqrt();
            let ch_cpu = precompute_eigen_channel(&a_f64, m_real, n_real);
            a_mats.extend(a_f64.iter().map(|&v| v as f32));

            for _ in 0..syms_per_ch {
                let sb: Vec<u8> = (0..bits_per_sym).map(|_| rng.bit()).collect();
                let x = constellation.bits_to_symbols(&sb);
                true_bits.extend_from_slice(&sb);

                let mut y_f64 = vec![0.0_f64; m_real];
                for r in 0..m_real {
                    let mut acc = 0.0;
                    for c in 0..n_real {
                        acc += a_f64[r * n_real + c] * x[c];
                    }
                    y_f64[r] = acc + noise_std * rng.normal();
                    y_vecs.push(y_f64[r] as f32);
                }

                let mut b_vec = vec![0.0_f64; n_real];
                for r in 0..m_real {
                    let yr = y_f64[r];
                    for c in 0..n_real {
                        b_vec[c] += a_f64[r * n_real + c] * yr;
                    }
                }
                let y_norm_sq: f64 = y_f64.iter().map(|&v| v * v).sum();

                let ref_m = detect_mmse_cpu(&ch_cpu, &b_vec, y_norm_sq, sw2, constellation);
                cpu_mmse_llrs.extend_from_slice(&ref_m.llrs);

                let ref_ep =
                    detect_ep_cpu(&ch_cpu, &b_vec, y_norm_sq, sw2, constellation, 10, 0.75);
                cpu_ep_bits.extend_from_slice(&ref_ep.bits);
                cpu_ep_llrs.extend_from_slice(&ref_ep.llrs);
            }
        }

        let c4 = engine
            .run_compare4_batch(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                sw2_f32,
                constellation,
                24,
                8,
                10,
                0.75,
                false,
            )
            .expect("compare4");

        // 1. Slot-MMSE must match CPU f64 MMSE closely
        let mmse_max_diff = c4
            .mmse
            .llrs
            .iter()
            .zip(cpu_mmse_llrs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            mmse_max_diff < 5e-2,
            "{label}: Slot-MMSE GPU vs CPU LLR max diff too large: {mmse_max_diff}"
        );

        // 2. Cholesky-EP GPU must match CPU f64 EP closely
        let ep_gpu_gmi = compute_gmi(&true_bits, &c4.ep.llrs);
        let ep_cpu_gmi = compute_gmi(&true_bits, &cpu_ep_llrs);
        let ep_bit_diff = bit_error_rate(&cpu_ep_bits, &c4.ep.bits);
        assert!(
            (ep_gpu_gmi - ep_cpu_gmi).abs() < 0.01 && ep_bit_diff < 0.005,
            "{label}: GPU EP (GMI={ep_gpu_gmi:.4}) diverged from CPU EP (GMI={ep_cpu_gmi:.4}, bit_diff={ep_bit_diff:.4})"
        );

        // 3. Both Slot-VAMP and EP must beat MMSE in GMI
        let mmse_gmi = compute_gmi(&true_bits, &c4.mmse.llrs);
        let sv_gmi = compute_gmi(&true_bits, &c4.slot_vamp.llrs);
        assert!(
            sv_gmi > mmse_gmi && ep_gpu_gmi > mmse_gmi,
            "{label}: Slot-VAMP ({sv_gmi:.4}) and EP ({ep_gpu_gmi:.4}) must beat MMSE ({mmse_gmi:.4})"
        );

        // 4. Verify single-detector FFI paths match compare4 bit-for-bit
        let sv_single = engine
            .detect_batch(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                sw2_f32,
                constellation,
                0,
                SolverBackend::SlotVamp,
            )
            .expect("detect_batch slot-vamp");
        assert_eq!(
            sv_single.bits, c4.slot_vamp.bits,
            "{label}: SlotVamp single vs compare4 bits"
        );

        let ep_single = engine
            .detect_batch(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_ch,
                syms_per_ch,
                sw2_f32,
                constellation,
                0,
                SolverBackend::Ep,
            )
            .expect("detect_batch ep");
        assert_eq!(
            ep_single.bits, c4.ep.bits,
            "{label}: Ep single vs compare4 bits"
        );
    }
}
