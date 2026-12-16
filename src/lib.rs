//! Clean-room GPU-accelerated VAMP + bounded local-ML + soft-LLR MIMO detector.

pub mod constellation;
pub mod cpu_ref;
pub mod ffi;
pub mod gpu;
pub mod ldpc;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::constellation::{
    Constellation, Rng, compute_gmi, generate_3gpp_cdl_channel, generate_channel,
};
use crate::gpu::{GpuMimoEngine, SolverBackend};
use crate::ldpc::LdpcCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ChannelModel {
    /// Exponential Toeplitz antenna correlation (`r^|i-j|`).
    Toeplitz,
    /// 3GPP TR 38.901 CDL-style clustered ULA multipath fading.
    Cdl,
}

#[derive(Debug, Parser)]
#[command(
    name = "vamp-mimo-gpu",
    about = "Cross-vendor GPU MIMO detector (Lanczos-PCG-VAMP & Eigen-VAMP + local-ML + soft LLRs)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print detected GPU adapter, backend, and compute limits.
    Info,
    /// Run batched GPU throughput, BER, and soft-LLR GMI benchmarks.
    Bench {
        /// GPU solver backend (`cg-vamp` = matrix-free Lanczos+PCG up to 128x128, `eigen-vamp` = Jacobi).
        #[arg(long, value_enum, default_value_t = SolverBackend::CgVamp)]
        backend: SolverBackend,
        /// Number of independent MIMO channels per scenario (each carries 14 OFDM symbols).
        #[arg(long, default_value_t = 256)]
        channels: usize,
        /// OFDM symbols sharing each channel coherence block (5G NR standard = 14).
        #[arg(long, default_value_t = 14)]
        syms_per_ch: usize,
        /// Subcube local-ML search dimension K (2^K candidates, 0..=10).
        #[arg(long, default_value_t = 8)]
        subcube_k: u32,
    },
    /// Run end-to-end Rate-1/2 LDPC coded packet-error (BLER) waterfall on GPU.
    Coded {
        /// GPU solver backend.
        #[arg(long, value_enum, default_value_t = SolverBackend::CgVamp)]
        backend: SolverBackend,
        /// Channel model (`toeplitz` or 3GPP `cdl`).
        #[arg(long, value_enum, default_value_t = ChannelModel::Toeplitz)]
        channel_model: ChannelModel,
        /// Modulation (qpsk, qam16, qam64, qam256, bpsk).
        #[arg(long, value_enum, default_value_t = Constellation::Qam16)]
        modulation: Constellation,
        /// Receive antennas (complex, or real for BPSK).
        #[arg(long, default_value_t = 32)]
        m_rx: usize,
        /// Transmit antennas (complex, or real for BPSK).
        #[arg(long, default_value_t = 32)]
        n_tx: usize,
        /// TX antenna correlation r (for toeplitz).
        #[arg(long, default_value_t = 0.6)]
        corr: f64,
        /// Number of multipath clusters (used when `--channel-model cdl`).
        #[arg(long, default_value_t = 16)]
        clusters: usize,
        /// Number of coded LDPC packets per SNR point.
        #[arg(long, default_value_t = 256)]
        packets: usize,
    },
}

pub fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Info => {
            let engine = GpuMimoEngine::new()?;
            println!("GPU Adapter : {}", engine.info.name);
            println!("Backend     : {}", engine.info.backend);
            println!("Device Type : {}", engine.info.device_type);
            println!(
                "Limits      : max_storage={} MB, max_workgroup_shared={} KB",
                engine.info.max_storage_binding_mb, engine.info.max_workgroup_storage_kb
            );
            Ok(())
        }
        Commands::Bench {
            backend,
            channels,
            syms_per_ch,
            subcube_k,
        } => run_bench(backend, channels, syms_per_ch, subcube_k),
        Commands::Coded {
            backend,
            channel_model,
            modulation,
            m_rx,
            n_tx,
            corr,
            clusters,
            packets,
        } => run_coded_waterfall(
            backend,
            channel_model,
            modulation,
            m_rx,
            n_tx,
            corr,
            clusters,
            packets,
        ),
    }
}

struct BenchCase {
    label: &'static str,
    m_rx: usize,
    n_tx: usize,
    constellation: Constellation,
    snr_db: f64,
    r_tx: f64,
    r_rx: f64,
    cdl_clusters: Option<usize>,
}

fn simulate_batch(
    rng: &mut Rng,
    case: &BenchCase,
    num_channels: usize,
    syms_per_ch: usize,
) -> (Vec<f32>, Vec<f32>, Vec<u8>, usize, usize, f32) {
    let m_rx = case.m_rx;
    let n_tx = case.n_tx;
    let constellation = case.constellation;
    let snr_db = case.snr_db;
    let r_tx = case.r_tx;
    let r_rx = case.r_rx;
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
    let num_symbols = num_channels * syms_per_ch;
    let bpr = constellation.bits_per_real();

    let mut a_mats = Vec::with_capacity(num_channels * m_real * n_real);
    let mut y_vecs = Vec::with_capacity(num_symbols * m_real);
    let mut true_bits = Vec::with_capacity(num_symbols * n_real * bpr);
    let mut sigma_w2_f64 = 1.0;

    for _ch in 0..num_channels {
        let (a_f64, mr, nr, sw2) = if let Some(cl) = case.cdl_clusters {
            generate_3gpp_cdl_channel(rng, m_rx, n_tx, constellation, snr_db, cl, 12.0)
        } else {
            generate_channel(rng, m_rx, n_tx, constellation, snr_db, r_tx, r_rx)
        };
        debug_assert_eq!(mr, m_real);
        debug_assert_eq!(nr, n_real);
        sigma_w2_f64 = sw2;
        let noise_std = sw2.sqrt();
        a_mats.extend(a_f64.iter().map(|&v| v as f32));

        for _sym in 0..syms_per_ch {
            let mut sym_bits = Vec::with_capacity(n_real * bpr);
            for _ in 0..(n_real * bpr) {
                sym_bits.push(rng.bit());
            }
            let x_f64 = constellation.bits_to_symbols(&sym_bits);
            true_bits.extend_from_slice(&sym_bits);

            for r in 0..m_real {
                let mut acc = 0.0;
                let row = &a_f64[r * n_real..(r + 1) * n_real];
                for c in 0..n_real {
                    acc += row[c] * x_f64[c];
                }
                y_vecs.push((acc + noise_std * rng.normal()) as f32);
            }
        }
    }

    (
        a_mats,
        y_vecs,
        true_bits,
        m_real,
        n_real,
        sigma_w2_f64 as f32,
    )
}

fn run_bench(
    backend: SolverBackend,
    channels: usize,
    syms_per_ch: usize,
    subcube_k: u32,
) -> Result<()> {
    let engine = GpuMimoEngine::new()?;
    let num_symbols = channels * syms_per_ch;
    println!(
        "GPU: {} ({} / {}) | Solver: {:?}",
        engine.info.name, engine.info.backend, engine.info.device_type, backend
    );
    println!(
        "Batch: {} channels x {} OFDM symbols = {} MIMO vectors/dispatch (subcube K={})",
        channels, syms_per_ch, num_symbols, subcube_k
    );
    println!();
    println!(
        "{:<32} | {:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>8}",
        "Scenario",
        "SNR",
        "MMSE BER",
        "V+ML BER",
        "MMSE GMI",
        "V+ML GMI",
        "Pre ms",
        "Det ms",
        "us/vec",
        "Mbps"
    );
    println!("{}", "-".repeat(124));

    let cases = [
        BenchCase {
            label: "16x16 QPSK   ideal",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 QPSK   ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 QPSK   corr r=0.7",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "64x64 QPSK   ideal",
            m_rx: 64,
            n_tx: 64,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "64x64 QPSK   corr r=0.7",
            m_rx: 64,
            n_tx: 64,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "128x128 QPSK ideal [N=256]",
            m_rx: 128,
            n_tx: 128,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 16QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 16QAM  corr r=0.6",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.6,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 16QAM  3GPP CDL (16cl)",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: Some(16),
        },
        BenchCase {
            label: "64x32 16QAM  3GPP CDL (12cl)",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 14.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: Some(12),
        },
        BenchCase {
            label: "128x64 16QAM rect [N=128]",
            m_rx: 128,
            n_tx: 64,
            constellation: Constellation::Qam16,
            snr_db: 14.0,
            r_tx: 0.6,
            r_rx: 0.5,
            cdl_clusters: None,
        },
        BenchCase {
            label: "32x32 64QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "64x32 64QAM  3GPP CDL (16cl)",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam64,
            snr_db: 20.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: Some(16),
        },
        BenchCase {
            label: "64x32 256QAM ideal",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 26.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: None,
        },
        BenchCase {
            label: "64x32 256QAM corr r=0.6",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.6,
            r_rx: 0.5,
            cdl_clusters: None,
        },
        BenchCase {
            label: "64x32 256QAM 3GPP CDL (16cl)",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cdl_clusters: Some(16),
        },
    ];

    let mut rng = Rng::new(2026_1216);
    for case in &cases {
        let n_real_est = if case.constellation.is_complex() {
            2 * case.n_tx
        } else {
            case.n_tx
        };
        if backend == SolverBackend::EigenVamp && n_real_est > 128 {
            continue;
        }
        let ch_count = if case.n_tx >= 128 {
            channels.min(64)
        } else if case.n_tx >= 64 {
            channels.min(128)
        } else {
            channels
        };
        let n_syms = ch_count * syms_per_ch;
        let (a_mats, y_vecs, true_bits, m_real, n_real, sw2) =
            simulate_batch(&mut rng, case, ch_count, syms_per_ch);

        let (mmse, vamp) = match backend {
            SolverBackend::CgVamp => engine.run_batch_cg_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                ch_count,
                syms_per_ch,
                sw2,
                case.constellation,
                subcube_k,
                true,
            )?,
            SolverBackend::EigenVamp => engine.run_batch_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                ch_count,
                syms_per_ch,
                sw2,
                case.constellation,
                subcube_k,
                true,
            )?,
        };

        let mmse_ber = bit_error_rate(&true_bits, &mmse.bits);
        let vamp_ber = bit_error_rate(&true_bits, &vamp.bits);
        let mmse_gmi = compute_gmi(&true_bits, &mmse.llrs);
        let vamp_gmi = compute_gmi(&true_bits, &vamp.llrs);

        let pre_ms = vamp.precompute_time.as_secs_f64() * 1e3;
        let det_ms = vamp.detect_time.as_secs_f64() * 1e3;
        let total_sec = (vamp.precompute_time + vamp.detect_time).as_secs_f64();
        let us_per_vec = (total_sec * 1e6) / n_syms as f64;
        let mbps = (true_bits.len() as f64 / 1e6) / total_sec;

        println!(
            "{:<32} | {:>4.0}dB | {:>7.3}% | {:>7.3}% | {:>8.4} | {:>8.4} | {:>7.2} | {:>8.2} | {:>8.2} | {:>8.1}",
            case.label,
            case.snr_db,
            mmse_ber * 100.0,
            vamp_ber * 100.0,
            mmse_gmi,
            vamp_gmi,
            pre_ms,
            det_ms,
            us_per_vec,
            mbps
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_coded_waterfall(
    backend: SolverBackend,
    channel_model: ChannelModel,
    constellation: Constellation,
    m_rx: usize,
    n_tx: usize,
    corr: f64,
    clusters: usize,
    packets: usize,
) -> Result<()> {
    let engine = GpuMimoEngine::new()?;
    let n_real = if constellation.is_complex() {
        2 * n_tx
    } else {
        n_tx
    };
    let m_real = if constellation.is_complex() {
        2 * m_rx
    } else {
        m_rx
    };
    let bits_per_sym = n_real * constellation.bits_per_real();
    let syms_per_pkt = 4usize;
    let n_code = bits_per_sym * syms_per_pkt;
    let k_info = n_code / 2;
    let ldpc = LdpcCode::rate_half(k_info, 0x51A0_CAFE);

    println!(
        "End-to-End Rate-1/2 LDPC Coded BLER Waterfall on {} ({} / {:?})",
        engine.info.name, engine.info.backend, backend
    );
    println!(
        "Channel: {}x{} {:?} ({:?}, corr={:.2}, clusters={}), LDPC (N={}, K={}), {} pkts/SNR",
        m_rx, n_tx, constellation, channel_model, corr, clusters, n_code, k_info, packets
    );
    println!();
    println!(
        "{:>7} | {:>10} | {:>10} | {:>11} | {:>11} | {:>9} | {:>9}",
        "SNR dB", "MMSE Raw%", "V+ML Raw%", "MMSE BLER", "V+ML BLER", "MMSE GMI", "V+ML GMI"
    );
    println!("{}", "-".repeat(86));

    let snr_list: &[f64] = match constellation {
        Constellation::Bpsk | Constellation::Qpsk => &[4.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        Constellation::Qam16 => &[10.0, 12.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
        Constellation::Qam64 => &[16.0, 18.0, 20.0, 22.0, 24.0, 26.0],
        Constellation::Qam256 => &[20.0, 22.0, 24.0, 26.0, 27.0, 28.0, 30.0],
    };

    let mut rng = Rng::new(0xC0DE_2026);
    for &snr_db in snr_list {
        let mut a_mats = Vec::with_capacity(packets * m_real * n_real);
        let mut y_vecs = Vec::with_capacity(packets * syms_per_pkt * m_real);
        let mut all_codewords = Vec::with_capacity(packets * n_code);
        let mut sw2_f32 = 0.5_f32;

        for _p in 0..packets {
            let (a_f64, _, _, sw2) = match channel_model {
                ChannelModel::Toeplitz => {
                    generate_channel(&mut rng, m_rx, n_tx, constellation, snr_db, corr, 0.0)
                }
                ChannelModel::Cdl => generate_3gpp_cdl_channel(
                    &mut rng,
                    m_rx,
                    n_tx,
                    constellation,
                    snr_db,
                    clusters,
                    12.0,
                ),
            };
            sw2_f32 = sw2 as f32;
            let noise_std = sw2.sqrt();
            a_mats.extend(a_f64.iter().map(|&v| v as f32));

            let mut info = Vec::with_capacity(k_info);
            for _ in 0..k_info {
                info.push(rng.bit());
            }
            let cw = ldpc.encode(&info);
            all_codewords.extend_from_slice(&cw);

            for s in 0..syms_per_pkt {
                let sym_bits = &cw[s * bits_per_sym..(s + 1) * bits_per_sym];
                let x_f64 = constellation.bits_to_symbols(sym_bits);
                for r in 0..m_real {
                    let mut acc = 0.0;
                    let row = &a_f64[r * n_real..(r + 1) * n_real];
                    for c in 0..n_real {
                        acc += row[c] * x_f64[c];
                    }
                    y_vecs.push((acc + noise_std * rng.normal()) as f32);
                }
            }
        }

        let (mmse, vamp) = match backend {
            SolverBackend::CgVamp => engine.run_batch_cg_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                packets,
                syms_per_pkt,
                sw2_f32,
                constellation,
                8,
                false,
            )?,
            SolverBackend::EigenVamp => engine.run_batch_both(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                packets,
                syms_per_pkt,
                sw2_f32,
                constellation,
                8,
                false,
            )?,
        };

        let mut mmse_pkt_err = 0usize;
        let mut vamp_pkt_err = 0usize;
        for p in 0..packets {
            let cw_true = &all_codewords[p * n_code..(p + 1) * n_code];
            let llr_m = &mmse.llrs[p * n_code..(p + 1) * n_code];
            let llr_v = &vamp.llrs[p * n_code..(p + 1) * n_code];

            let (dec_m, _) = ldpc.decode_min_sum(llr_m, 30, 0.75);
            if dec_m[..k_info] != cw_true[..k_info] {
                mmse_pkt_err += 1;
            }
            let (dec_v, _) = ldpc.decode_min_sum(llr_v, 30, 0.75);
            if dec_v[..k_info] != cw_true[..k_info] {
                vamp_pkt_err += 1;
            }
        }

        println!(
            "{:>6.1}dB | {:>9.3}% | {:>9.3}% | {:>10.2}% | {:>10.2}% | {:>9.4} | {:>9.4}",
            snr_db,
            bit_error_rate(&all_codewords, &mmse.bits) * 100.0,
            bit_error_rate(&all_codewords, &vamp.bits) * 100.0,
            100.0 * mmse_pkt_err as f64 / packets as f64,
            100.0 * vamp_pkt_err as f64 / packets as f64,
            compute_gmi(&all_codewords, &mmse.llrs),
            compute_gmi(&all_codewords, &vamp.llrs),
        );
    }

    Ok(())
}

pub fn bit_error_rate(truth: &[u8], est: &[u8]) -> f64 {
    assert_eq!(truth.len(), est.len());
    let errs = truth
        .iter()
        .zip(est.iter())
        .filter(|&(a, b)| a != b)
        .count();
    errs as f64 / truth.len() as f64
}
