//! Real end-to-end GPU vs CPU accuracy, eigenbasis, constellation, and LDPC tests.

use std::process::Command;

use vamp_mimo_gpu::bit_error_rate;
use vamp_mimo_gpu::cdl_3gpp::{
    CdlProfile, generate_3gpp_cdl_mumimo_ofdm_slot, generate_3gpp_cdl_ofdm_slot,
};
use vamp_mimo_gpu::chest::{
    build_linear_ls_freq_matrix, build_wiener_freq_matrix, estimate_ofdm_channel_cpu,
    generate_dft_pilots,
};
use vamp_mimo_gpu::constellation::{
    Constellation, Rng, compute_gmi, generate_channel, generate_dualpol_cluster_channel,
};
use vamp_mimo_gpu::cpu_ref::{
    detect_ep_cpu, detect_mmse_cpu, detect_vamp_ml_cpu, precompute_eigen_channel,
};
use vamp_mimo_gpu::gpu::{GpuMimoEngine, PhyDetectorKind, PhySlotConfig, SolverBackend};
use vamp_mimo_gpu::ldpc::LdpcCode;
use vamp_mimo_gpu::nr_ldpc::{NrBaseGraph, NrLdpcCode};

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

#[test]
fn gpu_ldpc_bp_matches_cpu_bit_for_bit_on_lds_and_global_paths() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(4242);

    // Cover both All-LDS fast path (N=512 <= 1024) and Global 5G-BG path (N=1200 > 1024)
    for (k_info, num_cw, tag) in [
        (256usize, 64usize, "All-LDS"),
        (600usize, 32usize, "Global"),
    ] {
        let code = LdpcCode::rate_half(k_info, 0x51A0_CAFE);
        let graph = code.to_csr_csc();
        let n_code = code.n;

        let snr_lin = 10.0_f64.powf(3.2 / 10.0);
        let noise_std = (1.0 / (2.0 * snr_lin)).sqrt();

        let mut all_cw = Vec::with_capacity(num_cw * n_code);
        let mut all_llrs = Vec::with_capacity(num_cw * n_code);
        let mut cpu_bits = Vec::with_capacity(num_cw * n_code);
        let mut cpu_conv = Vec::with_capacity(num_cw);

        for _ in 0..num_cw {
            let info: Vec<u8> = (0..k_info).map(|_| rng.bit()).collect();
            let cw = code.encode(&info);
            assert!(code.syndrome_ok(&cw));
            let mut cw_llrs = Vec::with_capacity(n_code);
            for &b in &cw {
                let x = if b == 1 { 1.0 } else { -1.0 };
                let y = x + noise_std * rng.normal();
                cw_llrs.push((2.0 * y / (noise_std * noise_std)) as f32);
            }
            let (dec, ok) = code.decode_min_sum(&cw_llrs, 25, 0.75);
            all_cw.extend_from_slice(&cw);
            all_llrs.extend_from_slice(&cw_llrs);
            cpu_bits.extend_from_slice(&dec);
            cpu_conv.push(ok);
        }

        let gpu = engine
            .decode_ldpc_batch(&graph, &all_llrs, num_cw, 25, 0.75, false)
            .expect("gpu ldpc decode");

        assert_eq!(
            gpu.converged, cpu_conv,
            "{tag} LDPC convergence mismatch between GPU and CPU"
        );
        assert_eq!(
            gpu.bits, cpu_bits,
            "{tag} LDPC decoded bits mismatch between GPU and CPU"
        );
        let failed = (0..num_cw)
            .filter(|&i| {
                gpu.bits[i * n_code..(i + 1) * n_code] != all_cw[i * n_code..(i + 1) * n_code]
            })
            .count();
        assert!(
            failed * 50 <= num_cw,
            "{tag} LDPC BLER unexpectedly high: {failed}/{num_cw}"
        );
    }
}

#[test]
fn gpu_ofdm_chest_matches_cpu_and_lmmse_beats_ls_on_3gpp_cdl() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(38901);

    let m_rx = 16usize;
    let n_tx = 8usize;
    let n_sc = 64usize;
    let sc_spacing_hz = 30_000.0;
    let tau_rms_sec = 300e-9;
    let snr_db = 16.0;
    let snr_lin = 10.0_f64.powf(snr_db / 10.0);

    // 1. Verify all 3 official 3GPP TR 38.901 profiles normalize power & exhibit frequency selectivity
    for profile in [CdlProfile::CdlA, CdlProfile::CdlC, CdlProfile::CdlD] {
        let slot = generate_3gpp_cdl_ofdm_slot(
            &mut rng,
            profile,
            m_rx,
            n_tx,
            n_sc,
            sc_spacing_hz,
            tau_rms_sec,
            snr_db,
        );
        let mean_pow: f64 = slot
            .h_complex_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0] as f64).powi(2) + (c[1] as f64).powi(2))
            .sum::<f64>()
            / (n_sc * m_rx * n_tx) as f64;
        let expected_pow = snr_lin / n_tx as f64;
        assert!(
            ((mean_pow - expected_pow) / expected_pow).abs() < 1e-3,
            "{profile:?} power normalization mismatch: {mean_pow} vs {expected_pow}"
        );
        // Subcarrier 0 vs Subcarrier 32 must differ (frequency-selective wideband channel)
        let stride = m_rx * n_tx * 2;
        let diff_sq: f64 = slot.h_complex_f32[..stride]
            .iter()
            .zip(slot.h_complex_f32[32 * stride..33 * stride].iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        assert!(
            diff_sq > 0.1 * expected_pow * (m_rx * n_tx) as f64,
            "{profile:?} lacks expected frequency selectivity across 960 kHz"
        );
    }

    // 2. Verify GPU DMRS LS + Wiener/LMMSE vs CPU reference & Wiener gain over Linear LS on CDL-C
    let num_slots = 4usize;
    let pilot_indices: Vec<usize> = (0..n_sc).step_by(2).collect();
    let n_pilots = pilot_indices.len();
    let l_pilots = n_tx;
    let pilot_power = 2.0;
    let (pilot_mat, pilot_energy) = generate_dft_pilots(n_tx, l_pilots, pilot_power);
    let inv_pe = 1.0 / pilot_energy;
    let real_scale = std::f64::consts::FRAC_1_SQRT_2;

    let ls_noise_var = 1.0 / (pilot_energy * (snr_lin / n_tx as f64));
    let w_wiener = build_wiener_freq_matrix(
        n_sc,
        &pilot_indices,
        sc_spacing_hz,
        tau_rms_sec,
        ls_noise_var,
    );
    let w_lin = build_linear_ls_freq_matrix(n_sc, &pilot_indices);

    let mut h_true = Vec::with_capacity(num_slots * n_sc * m_rx * n_tx * 2);
    let mut y_pilots = Vec::with_capacity(num_slots * n_pilots * m_rx * l_pilots * 2);
    let noise_std = (0.5_f64).sqrt();

    for _ in 0..num_slots {
        let slot = generate_3gpp_cdl_mumimo_ofdm_slot(
            &mut rng,
            CdlProfile::CdlC,
            m_rx,
            n_tx,
            4,
            n_sc,
            sc_spacing_hz,
            tau_rms_sec,
            snr_db,
        );
        for &pk in &pilot_indices {
            let h_base = pk * m_rx * n_tx * 2;
            for r in 0..m_rx {
                for t in 0..l_pilots {
                    let mut re = 0.0_f64;
                    let mut im = 0.0_f64;
                    for c in 0..n_tx {
                        let hi = h_base + (r * n_tx + c) * 2;
                        let pi = (c * l_pilots + t) * 2;
                        let hr = slot.h_complex_f32[hi] as f64;
                        let him = slot.h_complex_f32[hi + 1] as f64;
                        let pr = pilot_mat[pi] as f64;
                        let pim = pilot_mat[pi + 1] as f64;
                        re += hr * pr - him * pim;
                        im += hr * pim + him * pr;
                    }
                    y_pilots.push((re + noise_std * rng.normal()) as f32);
                    y_pilots.push((im + noise_std * rng.normal()) as f32);
                }
            }
        }
        h_true.extend_from_slice(&slot.h_complex_f32);
    }

    let gpu_lmmse = engine
        .estimate_ofdm_channel_batch(
            &y_pilots,
            &pilot_mat,
            &w_wiener,
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            num_slots,
            inv_pe as f32,
            real_scale as f32,
            false,
        )
        .expect("gpu lmmse chest");
    let gpu_ls = engine
        .estimate_ofdm_channel_batch(
            &y_pilots,
            &pilot_mat,
            &w_lin,
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            num_slots,
            inv_pe as f32,
            real_scale as f32,
            false,
        )
        .expect("gpu ls chest");

    let (cpu_h, cpu_a) = estimate_ofdm_channel_cpu(
        &y_pilots, &pilot_mat, &w_wiener, m_rx, n_tx, l_pilots, n_pilots, n_sc, num_slots, inv_pe,
        real_scale,
    );

    let max_h_diff = gpu_lmmse
        .h_est_c
        .iter()
        .zip(cpu_h.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_a_diff = gpu_lmmse
        .a_est_real
        .iter()
        .zip(cpu_a.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_h_diff < 1e-4 && max_a_diff < 1e-4,
        "GPU vs CPU ChEst diff too large: h={max_h_diff}, a={max_a_diff}"
    );

    let true_pow: f64 = h_true.iter().map(|&v| (v as f64).powi(2)).sum();
    let err_lmmse: f64 = gpu_lmmse
        .h_est_c
        .iter()
        .zip(h_true.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    let err_ls: f64 = gpu_ls
        .h_est_c
        .iter()
        .zip(h_true.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    let nmse_lmmse_db = 10.0 * (err_lmmse / true_pow).log10();
    let nmse_ls_db = 10.0 * (err_ls / true_pow).log10();
    assert!(
        nmse_lmmse_db < nmse_ls_db - 2.0,
        "Wiener-LMMSE ({nmse_lmmse_db:.2} dB) should beat Linear-LS ({nmse_ls_db:.2} dB) by > 2 dB"
    );
}

#[test]
fn gpu_fused_phy_slot_rx_recovers_3gpp_cdl_c_mumimo_packets() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(5050);

    let m_rx = 32usize;
    let n_tx = 16usize;
    let num_ues = 8usize;
    let n_sc = 64usize;
    let syms_per_slot = 6usize;
    let num_slots = 4usize;
    let sc_per_cw = 4usize;
    let constellation = Constellation::Qam64;
    let bpr = constellation.bits_per_real();
    let m_real = 2 * m_rx;
    let n_real = 2 * n_tx;
    let bits_per_sym = n_real * bpr;
    let n_code = sc_per_cw * bits_per_sym;
    let k_info = n_code / 2;
    let ldpc = LdpcCode::rate_half(k_info, 0x51A0_CAFE);
    let graph = ldpc.to_csr_csc();

    let snr_db = 18.0;
    let snr_lin = 10.0_f64.powf(snr_db / 10.0);
    let sc_spacing_hz = 30_000.0;
    let tau_rms_sec = 300e-9;
    let pilot_indices: Vec<usize> = (0..n_sc).step_by(2).collect();
    let n_pilots = pilot_indices.len();
    let l_pilots = n_tx;
    let (pilot_mat, pilot_energy) = generate_dft_pilots(n_tx, l_pilots, 2.0);
    let inv_pe = (1.0 / pilot_energy) as f32;
    let ls_noise_var = 1.0 / (pilot_energy * (snr_lin / n_tx as f64));
    let w_wiener = build_wiener_freq_matrix(
        n_sc,
        &pilot_indices,
        sc_spacing_hz,
        tau_rms_sec,
        ls_noise_var,
    );
    let w_lin = build_linear_ls_freq_matrix(n_sc, &pilot_indices);

    let cws_per_slot_sym = n_sc / sc_per_cw;
    let total_cws = num_slots * syms_per_slot * cws_per_slot_sym;
    let mut tx_cw_bits = Vec::with_capacity(total_cws * n_code);
    let mut y_pilots = Vec::with_capacity(num_slots * n_pilots * m_rx * l_pilots * 2);
    let mut y_data_real = Vec::with_capacity(num_slots * n_sc * syms_per_slot * m_real);
    let noise_std = (0.5_f64).sqrt();

    for _slot in 0..num_slots {
        let cdl = generate_3gpp_cdl_mumimo_ofdm_slot(
            &mut rng,
            CdlProfile::CdlC,
            m_rx,
            n_tx,
            num_ues,
            n_sc,
            sc_spacing_hz,
            tau_rms_sec,
            snr_db,
        );
        for &pk in &pilot_indices {
            let h_base = pk * m_rx * n_tx * 2;
            for r in 0..m_rx {
                for t in 0..l_pilots {
                    let mut re = 0.0_f64;
                    let mut im = 0.0_f64;
                    for c in 0..n_tx {
                        let hi = h_base + (r * n_tx + c) * 2;
                        let pi = (c * l_pilots + t) * 2;
                        let hr = cdl.h_complex_f32[hi] as f64;
                        let him = cdl.h_complex_f32[hi + 1] as f64;
                        let pr = pilot_mat[pi] as f64;
                        let pim = pilot_mat[pi + 1] as f64;
                        re += hr * pr - him * pim;
                        im += hr * pim + him * pr;
                    }
                    y_pilots.push((re + noise_std * rng.normal()) as f32);
                    y_pilots.push((im + noise_std * rng.normal()) as f32);
                }
            }
        }
        let mut grid_bits = vec![0u8; n_sc * syms_per_slot * bits_per_sym];
        for t in 0..syms_per_slot {
            for grp in 0..cws_per_slot_sym {
                let info: Vec<u8> = (0..k_info).map(|_| rng.bit()).collect();
                let cw = ldpc.encode(&info);
                tx_cw_bits.extend_from_slice(&cw);
                for chunk in 0..sc_per_cw {
                    let sc = grp + chunk * cws_per_slot_sym;
                    let dst = (sc * syms_per_slot + t) * bits_per_sym;
                    grid_bits[dst..dst + bits_per_sym]
                        .copy_from_slice(&cw[chunk * bits_per_sym..(chunk + 1) * bits_per_sym]);
                }
            }
        }
        for sc in 0..n_sc {
            let a_sc = &cdl.a_real_f32[sc * m_real * n_real..(sc + 1) * m_real * n_real];
            for t in 0..syms_per_slot {
                let off = (sc * syms_per_slot + t) * bits_per_sym;
                let x = constellation.bits_to_symbols(&grid_bits[off..off + bits_per_sym]);
                for r in 0..m_real {
                    let mut acc = 0.0_f64;
                    for c in 0..n_real {
                        acc += (a_sc[r * n_real + c] as f64) * x[c];
                    }
                    y_data_real.push((acc + noise_std * rng.normal()) as f32);
                }
            }
        }
    }

    let make_cfg = |det: PhyDetectorKind| PhySlotConfig {
        m_rx,
        n_tx,
        l_pilots,
        n_pilots,
        n_sc,
        syms_per_slot,
        num_slots,
        sc_per_cw,
        inv_pilot_energy: inv_pe,
        real_scale: std::f32::consts::FRAC_1_SQRT_2,
        sigma_w2: 0.5,
        constellation,
        detector: det,
        ldpc_iters: 25,
        ldpc_norm: 0.75,
        warmup: false,
    };

    let bler_of = |decoded: &[u8]| -> f64 {
        let errs = (0..total_cws)
            .filter(|&i| {
                decoded[i * n_code..(i + 1) * n_code] != tx_cw_bits[i * n_code..(i + 1) * n_code]
            })
            .count();
        errs as f64 / total_cws as f64
    };

    let ls_vamp = engine
        .run_phy_slot_rx(
            &y_pilots,
            &pilot_mat,
            &w_lin,
            &y_data_real,
            &graph,
            &make_cfg(PhyDetectorKind::SlotVamp),
            None,
        )
        .expect("ls + vamp");
    let lmmse_mmse = engine
        .run_phy_slot_rx(
            &y_pilots,
            &pilot_mat,
            &w_wiener,
            &y_data_real,
            &graph,
            &make_cfg(PhyDetectorKind::SlotMmse),
            None,
        )
        .expect("lmmse + mmse");
    let lmmse_vamp = engine
        .run_phy_slot_rx(
            &y_pilots,
            &pilot_mat,
            &w_wiener,
            &y_data_real,
            &graph,
            &make_cfg(PhyDetectorKind::SlotVamp),
            None,
        )
        .expect("lmmse + vamp");
    let lmmse_ep = engine
        .run_phy_slot_rx(
            &y_pilots,
            &pilot_mat,
            &w_wiener,
            &y_data_real,
            &graph,
            &make_cfg(PhyDetectorKind::Ep),
            None,
        )
        .expect("lmmse + ep");

    let b_ls_vamp = bler_of(&ls_vamp.decoded_bits);
    let b_lmmse_mmse = bler_of(&lmmse_mmse.decoded_bits);
    let b_lmmse_vamp = bler_of(&lmmse_vamp.decoded_bits);
    let b_lmmse_ep = bler_of(&lmmse_ep.decoded_bits);

    assert!(
        b_lmmse_vamp < b_ls_vamp,
        "Wiener-LMMSE+VAMP ({b_lmmse_vamp:.3}) must beat LS+VAMP ({b_ls_vamp:.3})"
    );
    assert!(
        b_lmmse_vamp < b_lmmse_mmse && b_lmmse_ep < b_lmmse_mmse,
        "Slot-VAMP ({b_lmmse_vamp:.3}) and EP ({b_lmmse_ep:.3}) must beat Slot-MMSE ({b_lmmse_mmse:.3})"
    );
    assert!(
        b_lmmse_ep < 0.25,
        "LMMSE+EP BLER on 32x16 64-QAM CDL-C @ 18 dB unexpectedly high: {b_lmmse_ep:.3}"
    );
}

#[test]
fn gpu_3gpp_ts38212_5g_nr_bg1_and_bg2_ldpc_matches_cpu_and_recovers_punctured_bits() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(38212);

    // Covers official 3GPP TS 38.212 BG2 (All-LDS & Global) AND BG1 (Global, Z=192)
    // including exact 2*Z systematic puncturing & zero-filler shortening!
    for (k, n_tx, bg_expected, num_cw, ebno_db, tag) in [
        (
            240usize,
            480usize,
            NrBaseGraph::Bg2,
            32usize,
            3.2,
            "5G NR BG2 K=240 All-LDS",
        ),
        (
            640usize,
            1280usize,
            NrBaseGraph::Bg2,
            16usize,
            2.8,
            "5G NR BG2 K=640 Global",
        ),
        (
            1920usize,
            2560usize,
            NrBaseGraph::Bg1,
            8usize,
            4.2,
            "5G NR BG1 K=1920 R=3/4 Global",
        ),
        (
            4096usize,
            8192usize,
            NrBaseGraph::Bg1,
            4usize,
            2.5,
            "5G NR BG1 K=4096 R=1/2 Global",
        ),
    ] {
        let nr = NrLdpcCode::new(k, n_tx, NrBaseGraph::Auto);
        assert_eq!(nr.bg, bg_expected, "{tag}: unexpected base graph selection");

        let rate = k as f64 / n_tx as f64;
        let ebno_lin = 10.0_f64.powf(ebno_db / 10.0);
        let sigma2 = 1.0 / (2.0 * rate * ebno_lin);
        let noise_std = sigma2.sqrt();

        let mut all_info = Vec::with_capacity(num_cw * k);
        let mut all_graph_llrs = Vec::with_capacity(num_cw * nr.n_graph);
        let mut cpu_bits = Vec::with_capacity(num_cw * nr.n_graph);
        let mut cpu_conv = Vec::with_capacity(num_cw);

        for _ in 0..num_cw {
            let info: Vec<u8> = (0..k).map(|_| rng.bit()).collect();
            let full_cw = nr.encode_full(&info);
            assert!(
                nr.syndrome_ok(&full_cw),
                "{tag}: TS 38.212 encoded full codeword failed H*c=0 check!"
            );
            let tx_cw = nr.encode_tx(&info);
            assert_eq!(tx_cw.len(), n_tx);

            let tx_llrs: Vec<f32> = tx_cw
                .iter()
                .map(|&b| {
                    let x = if b == 1 { 1.0 } else { -1.0 };
                    let y = x + noise_std * rng.normal();
                    (2.0 * y / sigma2) as f32
                })
                .collect();
            let graph_llrs = nr.expand_tx_llrs(&tx_llrs);
            let (dec_cpu, ok_cpu) = nr.decode_min_sum_cpu(&graph_llrs, 25, 0.75);

            all_info.extend_from_slice(&info);
            all_graph_llrs.extend_from_slice(&graph_llrs);
            cpu_bits.extend_from_slice(&dec_cpu);
            cpu_conv.push(ok_cpu);
        }

        let gpu = engine
            .decode_ldpc_batch(&nr.graph, &all_graph_llrs, num_cw, 25, 0.75, false)
            .expect("gpu 5G NR LDPC decode");

        assert_eq!(
            gpu.converged, cpu_conv,
            "{tag}: GPU vs CPU convergence mismatch on 3GPP TS 38.212 LDPC"
        );
        assert_eq!(
            gpu.bits, cpu_bits,
            "{tag}: GPU vs CPU decoded bits mismatch on 3GPP TS 38.212 LDPC"
        );

        let failed = (0..num_cw)
            .filter(|&i| {
                gpu.bits[i * nr.n_graph..i * nr.n_graph + k] != all_info[i * k..(i + 1) * k]
            })
            .count();
        assert_eq!(
            failed, 0,
            "{tag}: expected 0 block errors recovering K={k} bits (incl. 2Z={} punctured), got {failed}/{num_cw}",
            nr.punctured_prefix
        );
    }
}

#[test]
fn gpu_native_layered_qc_nr_ldpc_recovers_bg1_bg2_f32_and_i8_up_to_z384() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(9070_38212);

    // Covers all pipeline tiers (Z32, Z96, Z192, Z384_f16), both f32 and i8 inputs,
    // exact 2*Z puncturing, zero-filler shortening, AND odd batch counts (tail lane safety).
    for (k, n_tx, num_cw, ebno_db, tag) in [
        (240usize, 480usize, 15usize, 3.2, "QC BG2 Z=30 odd"),
        (640, 1280, 11, 2.8, "QC BG2 Z=72 odd"),
        (1920, 2560, 9, 4.2, "QC BG1 Z=88 R=3/4 odd"),
        (4096, 8192, 7, 2.5, "QC BG1 Z=192 R=1/2 odd"),
        (8448, 25344, 5, 2.0, "QC BG1 Z=384 R=1/3 full-46"),
        (8448, 16896, 5, 2.5, "QC BG1 Z=384 R=1/2 max"),
        (8448, 9504, 5, 5.5, "QC BG1 Z=384 R=8/9 peak"),
    ] {
        if k > 5632 && !engine.info.has_shader_f16 {
            continue;
        }
        let nr = NrLdpcCode::new(k, n_tx, NrBaseGraph::Auto);
        let proto = nr.qc_proto();

        let rate = k as f64 / n_tx as f64;
        let sigma2 = 1.0 / (2.0 * rate * 10.0_f64.powf(ebno_db / 10.0));
        let noise_std = sigma2.sqrt();

        let mut all_info = Vec::with_capacity(num_cw * k);
        let mut all_tx_f32 = Vec::with_capacity(num_cw * n_tx);
        let mut all_tx_i8 = Vec::with_capacity(num_cw * n_tx);
        for _ in 0..num_cw {
            let info: Vec<u8> = (0..k).map(|_| rng.bit()).collect();
            let tx = nr.encode_tx(&info);
            for &b in &tx {
                let x = if b == 1 { 1.0 } else { -1.0 };
                let y = x + noise_std * rng.normal();
                let l = (2.0 * y / sigma2) as f32;
                all_tx_f32.push(l);
                all_tx_i8.push((l * 4.0).round().clamp(-127.0, 127.0) as i8);
            }
            all_info.extend_from_slice(&info);
        }

        let res_f32 = engine
            .decode_nr_ldpc_f32(&proto, &all_tx_f32, num_cw, 12, 0.75, false)
            .expect("qc f32 decode");
        assert_eq!(
            res_f32.bits, all_info,
            "{tag}: native QC f32 decoder failed to recover all info bits"
        );
        assert!(
            res_f32.converged.iter().all(|&c| c),
            "{tag}: native QC f32 decoder expected all codewords converged"
        );

        let res_i8 = engine
            .decode_nr_ldpc_i8(&proto, &all_tx_i8, 0.25, num_cw, 12, 0.75, false)
            .expect("qc i8 decode");
        assert_eq!(
            res_i8.bits, all_info,
            "{tag}: native QC i8 decoder failed to recover all info bits"
        );
        assert!(
            res_i8.converged.iter().all(|&c| c),
            "{tag}: native QC i8 decoder expected all codewords converged"
        );

        let res_pk = engine
            .decode_nr_ldpc_i8_packed(&proto, &all_tx_i8, 0.25, num_cw, 12, 0.75, false)
            .expect("qc i8 packed decode");
        assert_eq!(res_pk.words_per_cw, k.div_ceil(32));
        for cw in 0..num_cw {
            for b in 0..k {
                let got = ((res_pk.packed_bits[cw * res_pk.words_per_cw + (b / 32)] >> (b % 32))
                    & 1) as u8;
                assert_eq!(
                    got,
                    all_info[cw * k + b],
                    "{tag}: packed bit mismatch at cw={cw}, bit={b}"
                );
            }
        }
    }
}

#[test]
fn gpu_slot_fastpath_handles_batch_growth_mode_switch_and_buffer_resize() {
    let engine = GpuMimoEngine::new().expect("init GPU");
    if !engine.info.has_shader_f16 {
        return;
    }
    let mut rng = Rng::new(0x5107_9070_2026);
    let k = 8448usize;
    let n_tx = 25344usize;
    let nr = NrLdpcCode::new(k, n_tx, NrBaseGraph::Auto);
    let proto = nr.qc_proto();

    // 65 CBs = 1.65 MB of i8 LLRs: crosses pre-mapped slice growth (1 -> 32),
    // Pk1Par2 -> Pk2 mode switch (> 64), and initial 1 MB slot_llr_buf reallocation,
    // then shrinks back to 1 CB on the same cached engine.
    let max_cw = 65usize;
    let ebno_db = 2.0_f64;
    let rate = k as f64 / n_tx as f64;
    let sigma2 = 1.0 / (2.0 * rate * 10.0_f64.powf(ebno_db / 10.0));
    let noise_std = sigma2.sqrt();

    let mut all_info = Vec::with_capacity(max_cw * k);
    let mut all_tx_i8 = Vec::with_capacity(max_cw * n_tx);
    for _ in 0..max_cw {
        let info: Vec<u8> = (0..k).map(|_| rng.bit()).collect();
        let tx = nr.encode_tx(&info);
        for &b in &tx {
            let x = if b == 1 { 1.0 } else { -1.0 };
            let y = x + noise_std * rng.normal();
            let l = (2.0 * y / sigma2) as f32;
            all_tx_i8.push((l * 4.0).round().clamp(-127.0, 127.0) as i8);
        }
        all_info.extend_from_slice(&info);
    }

    // Also exercise Pk1Par2Vec2 (Z=384, M_b=24 R=1/2) and split-core direct_syn (R=8/9) on
    // the exact same cached engine before switching back to R=1/3.
    for (k_case, n_case, ebno_case, num_cw) in [
        (8448usize, 9504usize, 5.5_f64, 4usize),
        (8448usize, 16896usize, 2.5_f64, 8usize),
    ] {
        let c_nr = NrLdpcCode::new(k_case, n_case, NrBaseGraph::Auto);
        let c_proto = c_nr.qc_proto();
        let c_rate = k_case as f64 / n_case as f64;
        let c_s2 = 1.0 / (2.0 * c_rate * 10.0_f64.powf(ebno_case / 10.0));
        let c_std = c_s2.sqrt();
        let mut c_info = Vec::with_capacity(num_cw * k_case);
        let mut c_i8 = Vec::with_capacity(num_cw * n_case);
        for _ in 0..num_cw {
            let info: Vec<u8> = (0..k_case).map(|_| rng.bit()).collect();
            let tx = c_nr.encode_tx(&info);
            for &b in &tx {
                let x = if b == 1 { 1.0 } else { -1.0 };
                let l = (2.0 * (x + c_std * rng.normal()) / c_s2) as f32;
                c_i8.push((l * 4.0).round().clamp(-127.0, 127.0) as i8);
            }
            c_info.extend_from_slice(&info);
        }
        let res = engine
            .decode_nr_ldpc_i8_packed(&c_proto, &c_i8, 0.25, num_cw, 12, 0.75, false)
            .expect("slot fastpath decode");
        assert!(res.converged.iter().all(|&c| c));
        for cw in 0..num_cw {
            for b in 0..k_case {
                let got =
                    ((res.packed_bits[cw * res.words_per_cw + (b / 32)] >> (b % 32)) & 1) as u8;
                assert_eq!(got, c_info[cw * k_case + b]);
            }
        }
    }

    for num_cw in [1usize, 32, 65, 1] {
        let res = engine
            .decode_nr_ldpc_i8_packed(
                &proto,
                &all_tx_i8[..num_cw * n_tx],
                0.25,
                num_cw,
                12,
                0.75,
                false,
            )
            .expect("slot fastpath decode");
        assert_eq!(res.converged.len(), num_cw);
        assert!(
            res.converged.iter().all(|&c| c),
            "num_cw={num_cw}: expected all codewords converged"
        );
        for cw in 0..num_cw {
            for b in 0..k {
                let got =
                    ((res.packed_bits[cw * res.words_per_cw + (b / 32)] >> (b % 32)) & 1) as u8;
                assert_eq!(
                    got,
                    all_info[cw * k + b],
                    "num_cw={num_cw}: bit mismatch at cw={cw}, bit={b}"
                );
            }
        }
    }
}

#[test]
fn gpu_nr_ldpc_harq_rv0_to_rv3_and_inline_crc24_oai_layout() {
    use vamp_mimo_gpu::gpu::NrHarqSlotConfig;
    use vamp_mimo_gpu::nr_harq::{
        NrCrcKind, NrHarqGeometry, crc_append_bits, crc_check_packed_msb8, nr_rate_match_tx,
    };

    let engine = GpuMimoEngine::new().expect("init GPU");
    let mut rng = Rng::new(0x4A12_C24B);

    // 1) Incremental Redundancy (IR-HARQ) recovery: RV0 fails under heavy noise -> RV2 soft-combines
    //    in persistent VRAM HARQ buffer -> 8/8 CBs pass inline GPU CRC-24B with OAI MSB-first bytes!
    let k_prime = 4096usize; // K_full = 22 * 192 = 4224, F = 128 filler bits
    let z = 192usize;
    let num_cbs = 8usize;
    let first_r_e2 = 5usize;
    let e1 = 4800usize; // R_eff ~ 0.85 on RV0 alone (high rate -> fails at low SNR)
    let e2 = 4812usize; // heterogeneous E2 (both divisible by Q_m = 6)
    let q_m = 6usize;
    let mother_code = NrLdpcCode::new(k_prime, 66 * z - (22 * z - k_prime), NrBaseGraph::Bg1);
    assert_eq!(mother_code.z, z);

    let mut true_payloads = Vec::with_capacity(num_cbs);
    let mut full_cws = Vec::with_capacity(num_cbs);
    for _ in 0..num_cbs {
        let raw: Vec<u8> = (0..k_prime - 24).map(|_| rng.bit()).collect();
        let with_crc = crc_append_bits(&raw, NrCrcKind::Crc24B);
        assert_eq!(with_crc.len(), k_prime);
        let cw = mother_code.encode_full(&with_crc);
        true_payloads.push(with_crc);
        full_cws.push(cw);
    }

    // Generate BPSK-AWGN channel soft LLRs in OAI sign convention (positive = bit 0, negative = bit 1)
    let make_oai_llrs = |rv_idx: u8, sigma: f64, rng: &mut Rng| -> Vec<i16> {
        let geo =
            NrHarqGeometry::try_new(NrBaseGraph::Bg1, z, k_prime, num_cbs, rv_idx, 0).unwrap();
        let mut out = Vec::with_capacity(first_r_e2 * e1 + (num_cbs - first_r_e2) * e2);
        let inv_s2 = 2.0 / (sigma * sigma);
        for (cb, cw) in full_cws.iter().enumerate() {
            let e_len = if cb < first_r_e2 { e1 } else { e2 };
            let f_bits = nr_rate_match_tx(cw, geo, q_m, e_len);
            for &b in &f_bits {
                // OAI convention: bit 0 -> +1.0, bit 1 -> -1.0 -> positive LLR means bit 0
                let x = if b == 0 { 1.0 } else { -1.0 };
                let y = x + sigma * rng.normal();
                let llr = (inv_s2 * y * 4.0).round().clamp(-127.0, 127.0) as i16;
                out.push(llr);
            }
        }
        out
    };

    // Round 0 (RV0, sigma = 0.85 -> R=0.85 cannot decode at ~1.4 dB Es/N0)
    let rv0_llrs = make_oai_llrs(0, 0.85, &mut rng);
    let cfg_r0 = NrHarqSlotConfig {
        bg: NrBaseGraph::Bg1,
        z,
        k_prime,
        num_cbs,
        first_r_e2,
        e1,
        e2,
        q_m,
        rv_idx: 0,
        tbs_lbrm: 0,
        harq_pid: 7,
        clear_harq: true,
        sign_scale: -1.0, // OAI positive=0 -> Sionna positive=1
        llr_scale: 0.25,
        max_iters: 12,
        norm_factor: 0.75,
        crc_kind: NrCrcKind::Crc24B,
        oai_msb_bytes: true,
        zero_failed_cb: true,
    };
    let r0 = engine
        .decode_nr_ldpc_harq_slot(&rv0_llrs, &cfg_r0)
        .expect("HARQ round 0 decode");
    let r0_pass = r0.crc_pass.iter().filter(|&&p| p).count();
    assert!(
        r0_pass < num_cbs,
        "RV0 at high rate + heavy noise should fail at least some CBs (got {r0_pass}/{num_cbs})"
    );
    // Verify failed CBs are strictly zeroed when zero_failed_cb=true
    for cb in 0..num_cbs {
        if !r0.crc_pass[cb] {
            let slice = &r0.oai_bytes[cb * r0.oai_bytes_per_cb..(cb + 1) * r0.oai_bytes_per_cb];
            assert!(
                slice.iter().all(|&b| b == 0),
                "Failed CB {cb} should be zeroed in OAI output"
            );
        }
    }

    // Round 1 (RV2 incremental redundancy, SAME harq_pid=7, clear_harq=false -> R_eff ~ 0.43!)
    let rv2_llrs = make_oai_llrs(2, 0.85, &mut rng);
    let mut cfg_r1 = cfg_r0.clone();
    cfg_r1.rv_idx = 2;
    cfg_r1.clear_harq = false;
    let r1 = engine
        .decode_nr_ldpc_harq_slot(&rv2_llrs, &cfg_r1)
        .expect("HARQ round 1 RV2 combine decode");
    assert!(
        r1.crc_pass.iter().all(|&p| p),
        "RV0 + RV2 IR-HARQ combining should recover 8/8 CBs via GPU CRC-24B (got {:?})",
        r1.crc_pass
    );
    for (cb, expected_bits) in true_payloads.iter().enumerate() {
        let cb_bytes = &r1.oai_bytes[cb * r1.oai_bytes_per_cb..(cb + 1) * r1.oai_bytes_per_cb];
        assert!(
            crc_check_packed_msb8(cb_bytes, k_prime, NrCrcKind::Crc24B),
            "OAI MSB-first bytes failed CPU CRC-24B on CB {cb}"
        );
        for (i, &exp) in expected_bits.iter().enumerate() {
            let got = (cb_bytes[i >> 3] >> (7 - (i & 7))) & 1;
            assert_eq!(got, exp, "OAI MSB-first bit mismatch at cb={cb}, bit={i}");
        }
    }

    // 2) Verify BG2 + LBRM + Chase repetition (E > N_cb) + RV1/RV3 + CRC-24A & CRC-16
    //    AND verify GPU CRC rejects a codeword whose payload lacks a valid CRC!
    let k_bg2 = 640usize; // Z=72, K_full=720, F=80
    let z_bg2 = 72usize;
    let bg2_mother = NrLdpcCode::new(k_bg2, 50 * z_bg2 - (10 * z_bg2 - k_bg2), NrBaseGraph::Bg2);
    assert_eq!(bg2_mother.z, z_bg2);

    for (crc_kind, rv_idx, tbs_lbrm, e_chase) in [
        (NrCrcKind::Crc24A, 1u8, 2200usize, 3600usize),
        (NrCrcKind::Crc16, 3u8, 0usize, 4000usize),
    ] {
        let c_bits = crc_kind.bit_len();
        let payload: Vec<u8> = (0..k_bg2 - c_bits).map(|_| rng.bit()).collect();
        let valid_k = crc_append_bits(&payload, crc_kind);
        let mut bad_k = valid_k.clone();
        bad_k[17] ^= 1; // valid LDPC codeword, invalid CRC!

        let cw_good = bg2_mother.encode_full(&valid_k);
        let cw_bad = bg2_mother.encode_full(&bad_k);
        let geo =
            NrHarqGeometry::try_new(NrBaseGraph::Bg2, z_bg2, k_bg2, 2, rv_idx, tbs_lbrm).unwrap();
        let f_good = nr_rate_match_tx(&cw_good, geo, 4, e_chase);
        let f_bad = nr_rate_match_tx(&cw_bad, geo, 4, e_chase);

        // Sionna convention (+1.0 sign_scale): bit 1 -> +20, bit 0 -> -20
        let mut in_llrs = Vec::with_capacity(2 * e_chase);
        for &b in f_good.iter().chain(f_bad.iter()) {
            in_llrs.push(if b == 1 { 20 } else { -20 });
        }
        let cfg_bg2 = NrHarqSlotConfig {
            bg: NrBaseGraph::Bg2,
            z: z_bg2,
            k_prime: k_bg2,
            num_cbs: 2,
            first_r_e2: 2,
            e1: e_chase,
            e2: e_chase,
            q_m: 4,
            rv_idx,
            tbs_lbrm,
            harq_pid: 12,
            clear_harq: true,
            sign_scale: 1.0,
            llr_scale: 0.25,
            max_iters: 12,
            norm_factor: 0.75,
            crc_kind,
            oai_msb_bytes: false,
            zero_failed_cb: false,
        };
        let res = engine
            .decode_nr_ldpc_harq_slot(&in_llrs, &cfg_bg2)
            .expect("BG2 HARQ + CRC decode");
        assert_eq!(
            res.crc_pass,
            vec![true, false],
            "Expected CB 0 to pass and CB 1 (1-bit bad CRC) to fail for {:?}",
            crc_kind
        );
        for (i, &exp) in valid_k.iter().enumerate() {
            let got = ((res.packed_bits_lsb32[i >> 5] >> (i & 31)) & 1) as u8;
            assert_eq!(got, exp, "BG2 LSB32 bit mismatch at i={i}");
        }
    }
}
