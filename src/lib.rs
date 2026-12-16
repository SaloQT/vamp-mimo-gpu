//! Clean-room cross-vendor GPU MIMO detector engine (MMSE, Slot-VAMP, VAMP+Local-ML,
//! Lanczos-PCG-VAMP, and Cholesky Expectation Propagation).

pub mod constellation;
pub mod cpu_ref;
pub mod ffi;
pub mod gpu;
pub mod ldpc;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::constellation::{
    Constellation, Rng, compute_gmi, generate_channel, generate_dualpol_cluster_channel,
};
use crate::gpu::{GpuMimoEngine, SolverBackend};
use crate::ldpc::LdpcCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ChannelModel {
    /// Exponential Kronecker/Toeplitz antenna correlation (`r^|i-j|`).
    Toeplitz,
    /// Dual-polarized (+45/-45 deg, XPR=7 dB) multi-cluster geometric MIMO fading.
    DualPolCluster,
}

#[derive(Debug, Parser)]
#[command(
    name = "vamp-mimo",
    about = "Cross-vendor GPU MIMO detector benchmark & engine (Slot-VAMP, EP, CG-VAMP, MMSE)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print detected GPU adapter, backend, and compute limits.
    Info,
    /// Run apples-to-apples 4-way GPU comparison (Slot-MMSE vs Slot-VAMP vs VAMP+ML vs EP).
    Compare {
        /// Number of independent MIMO channels per scenario (each carries 14 OFDM symbols).
        #[arg(long, default_value_t = 1024)]
        channels: usize,
        /// OFDM symbols sharing each channel coherence block (5G NR standard = 14).
        #[arg(long, default_value_t = 14)]
        syms_per_ch: usize,
        /// Subcube local-ML search dimension K (2^K candidates, 0..=10) for VAMP+ML ablation.
        #[arg(long, default_value_t = 8)]
        subcube_k: u32,
        /// VAMP iterations for Slot-VAMP.
        #[arg(long, default_value_t = 24)]
        vamp_iters: u32,
        /// EP iterations for Cholesky-EP.
        #[arg(long, default_value_t = 10)]
        ep_iters: u32,
    },
    /// Run batched GPU throughput, BER, and soft-LLR GMI benchmarks for a single backend.
    Bench {
        /// GPU solver backend (`slot-vamp`, `ep`, `cg-vamp`, `eigen-vamp`).
        #[arg(long, value_enum, default_value_t = SolverBackend::SlotVamp)]
        backend: SolverBackend,
        /// Number of independent MIMO channels per scenario (each carries 14 OFDM symbols).
        #[arg(long, default_value_t = 1024)]
        channels: usize,
        /// OFDM symbols sharing each channel coherence block (5G NR standard = 14).
        #[arg(long, default_value_t = 14)]
        syms_per_ch: usize,
        /// Subcube local-ML search dimension K (2^K candidates, 0..=10).
        #[arg(long, default_value_t = 8)]
        subcube_k: u32,
    },
    /// Run end-to-end Rate-1/2 LDPC coded BLER waterfall with 4-subband OFDM frequency diversity.
    Coded {
        /// GPU solver backend (`slot-vamp` runs full 4-way MMSE/VAMP/VAMP+ML/EP when n_real<=64).
        #[arg(long, value_enum, default_value_t = SolverBackend::SlotVamp)]
        backend: SolverBackend,
        /// Channel model (`toeplitz` or `dual-pol-cluster`).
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
        /// Number of angular clusters (used when `--channel-model dual-pol-cluster`).
        #[arg(long, default_value_t = 20)]
        clusters: usize,
        /// Minimum number of coded LDPC packets per SNR point (rounded up to multiple of 14).
        #[arg(long, default_value_t = 1024)]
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
        Commands::Compare {
            channels,
            syms_per_ch,
            subcube_k,
            vamp_iters,
            ep_iters,
        } => run_compare(channels, syms_per_ch, subcube_k, vamp_iters, ep_iters),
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
    cluster_count: Option<usize>,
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
        let (a_f64, mr, nr, sw2) = if let Some(cl) = case.cluster_count {
            generate_dualpol_cluster_channel(rng, m_rx, n_tx, constellation, snr_db, cl, 12.0)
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

fn throughput_mbps(num_bits: usize, elapsed_sec: f64) -> f64 {
    (num_bits as f64 / 1e6) / elapsed_sec.max(1e-9)
}

fn run_compare(
    channels: usize,
    syms_per_ch: usize,
    subcube_k: u32,
    vamp_iters: u32,
    ep_iters: u32,
) -> Result<()> {
    let engine = GpuMimoEngine::new()?;
    let ch_capped = channels.min(65_535 / syms_per_ch.max(1));
    println!(
        "GPU: {} ({} / {}) | 4-Way Comparison: Slot-MMSE vs Slot-VAMP vs VAMP+ML(K={}) vs Cholesky-EP",
        engine.info.name, engine.info.backend, engine.info.device_type, subcube_k
    );
    println!(
        "Batch: up to {} channels x {} OFDM symbols = {} MIMO vectors/dispatch (VAMP iters={}, EP iters={})",
        ch_capped,
        syms_per_ch,
        ch_capped * syms_per_ch,
        vamp_iters,
        ep_iters
    );
    println!();
    println!(
        "{:<28} | {:>4} | {:>15} | {:>15} | {:>15} | {:>15} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Scenario",
        "SNR",
        "MMSE BER/GMI",
        "VAMP BER/GMI",
        "V+ML BER/GMI",
        "EP   BER/GMI",
        "MMSE Mb",
        "VAMP Mb",
        "V+ML Mb",
        "EP   Mb"
    );
    println!("{}", "-".repeat(154));

    let cases = [
        BenchCase {
            label: "8x8   16QAM  ideal",
            m_rx: 8,
            n_tx: 8,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "8x8   64QAM  corr r=0.6",
            m_rx: 8,
            n_tx: 8,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.6,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 QPSK   corr r=0.7",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 16QAM  ideal",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 16QAM  corr r=0.7",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 64QAM  ideal",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x16 256QAM ideal",
            m_rx: 32,
            n_tx: 16,
            constellation: Constellation::Qam256,
            snr_db: 26.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x16 256QAM DualPol(20cl)",
            m_rx: 32,
            n_tx: 16,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: Some(20),
        },
        BenchCase {
            label: "32x32 QPSK   corr r=0.7",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 16QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 16QAM  corr r=0.6",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.6,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 16QAM  DualPol(20cl)",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: Some(20),
        },
        BenchCase {
            label: "32x32 64QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "64x32 256QAM corr r=0.6",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.6,
            r_rx: 0.5,
            cluster_count: None,
        },
        BenchCase {
            label: "64x32 256QAM DualPol(20cl)",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: Some(20),
        },
    ];

    let mut rng = Rng::new(2026_1216);
    for case in &cases {
        let ch_count = if case.n_tx >= 32 {
            ch_capped.min(1024)
        } else {
            ch_capped.min(2048)
        };
        let (a_mats, y_vecs, true_bits, m_real, n_real, sw2) =
            simulate_batch(&mut rng, case, ch_count, syms_per_ch);

        let res = engine.run_compare4_batch(
            &a_mats,
            &y_vecs,
            m_real,
            n_real,
            ch_count,
            syms_per_ch,
            sw2,
            case.constellation,
            vamp_iters,
            subcube_k,
            ep_iters,
            0.75,
            true,
        )?;

        let n_bits = true_bits.len();
        let mmse_ber = bit_error_rate(&true_bits, &res.mmse.bits) * 100.0;
        let vamp_ber = bit_error_rate(&true_bits, &res.slot_vamp.bits) * 100.0;
        let vml_ber = bit_error_rate(&true_bits, &res.vamp_ml.bits) * 100.0;
        let ep_ber = bit_error_rate(&true_bits, &res.ep.bits) * 100.0;

        let mmse_gmi = compute_gmi(&true_bits, &res.mmse.llrs);
        let vamp_gmi = compute_gmi(&true_bits, &res.slot_vamp.llrs);
        let vml_gmi = compute_gmi(&true_bits, &res.vamp_ml.llrs);
        let ep_gmi = compute_gmi(&true_bits, &res.ep.llrs);

        let mmse_mb = throughput_mbps(
            n_bits,
            (res.mmse.precompute_time + res.mmse.detect_time).as_secs_f64(),
        );
        let vamp_mb = throughput_mbps(
            n_bits,
            (res.slot_vamp.precompute_time + res.slot_vamp.detect_time).as_secs_f64(),
        );
        let vml_mb = throughput_mbps(
            n_bits,
            (res.vamp_ml.precompute_time + res.vamp_ml.detect_time).as_secs_f64(),
        );
        let ep_mb = throughput_mbps(
            n_bits,
            (res.ep.precompute_time + res.ep.detect_time).as_secs_f64(),
        );

        println!(
            "{:<28} | {:>3.0}d | {:>6.2}%/{:>7.4} | {:>6.2}%/{:>7.4} | {:>6.2}%/{:>7.4} | {:>6.2}%/{:>7.4} | {:>8.1} | {:>8.1} | {:>8.1} | {:>8.1}",
            case.label,
            case.snr_db,
            mmse_ber,
            mmse_gmi,
            vamp_ber,
            vamp_gmi,
            vml_ber,
            vml_gmi,
            ep_ber,
            ep_gmi,
            mmse_mb,
            vamp_mb,
            vml_mb,
            ep_mb,
        );
    }

    println!();
    println!(
        "Detailed timing breakdown (Precompute ms / Detect ms) for last scenario or run `bench` per backend."
    );
    Ok(())
}

fn run_bench(
    backend: SolverBackend,
    channels: usize,
    syms_per_ch: usize,
    subcube_k: u32,
) -> Result<()> {
    let engine = GpuMimoEngine::new()?;
    let ch_capped = channels.min(65_535 / syms_per_ch.max(1));
    let num_symbols = ch_capped * syms_per_ch;
    println!(
        "GPU: {} ({} / {}) | Solver: {:?}",
        engine.info.name, engine.info.backend, engine.info.device_type, backend
    );
    println!(
        "Batch: {} channels x {} OFDM symbols = {} MIMO vectors/dispatch (subcube K={})",
        ch_capped, syms_per_ch, num_symbols, subcube_k
    );
    println!();
    println!(
        "{:<30} | {:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>9}",
        "Scenario",
        "SNR",
        "MMSE BER",
        "Det  BER",
        "MMSE GMI",
        "Det  GMI",
        "Pre ms",
        "Det ms",
        "us/vec",
        "Mbps"
    );
    println!("{}", "-".repeat(124));

    let cases = [
        BenchCase {
            label: "8x8   16QAM  ideal",
            m_rx: 8,
            n_tx: 8,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 QPSK   ideal",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 16QAM  corr r=0.7",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "16x16 64QAM  ideal",
            m_rx: 16,
            n_tx: 16,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x16 256QAM DualPol(20cl)",
            m_rx: 32,
            n_tx: 16,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: Some(20),
        },
        BenchCase {
            label: "32x32 QPSK   corr r=0.7",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 16QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 16QAM  corr r=0.6",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam16,
            snr_db: 18.0,
            r_tx: 0.6,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "32x32 64QAM  ideal",
            m_rx: 32,
            n_tx: 32,
            constellation: Constellation::Qam64,
            snr_db: 24.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "64x32 256QAM DualPol(20cl)",
            m_rx: 64,
            n_tx: 32,
            constellation: Constellation::Qam256,
            snr_db: 27.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: Some(20),
        },
        BenchCase {
            label: "64x64 QPSK   ideal",
            m_rx: 64,
            n_tx: 64,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "64x64 QPSK   corr r=0.7",
            m_rx: 64,
            n_tx: 64,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.7,
            r_rx: 0.0,
            cluster_count: None,
        },
        BenchCase {
            label: "128x64 16QAM rect [N=128]",
            m_rx: 128,
            n_tx: 64,
            constellation: Constellation::Qam16,
            snr_db: 14.0,
            r_tx: 0.6,
            r_rx: 0.5,
            cluster_count: None,
        },
        BenchCase {
            label: "128x128 QPSK ideal [N=256]",
            m_rx: 128,
            n_tx: 128,
            constellation: Constellation::Qpsk,
            snr_db: 9.0,
            r_tx: 0.0,
            r_rx: 0.0,
            cluster_count: None,
        },
    ];

    let mut rng = Rng::new(2026_1216);
    for case in &cases {
        let n_real_est = if case.constellation.is_complex() {
            2 * case.n_tx
        } else {
            case.n_tx
        };
        let max_n = match backend {
            SolverBackend::SlotVamp | SolverBackend::Ep => 64,
            SolverBackend::EigenVamp => 128,
            SolverBackend::CgVamp => 256,
        };
        if n_real_est > max_n {
            continue;
        }
        let ch_count = if case.n_tx >= 128 {
            ch_capped.min(64)
        } else if case.n_tx >= 64 {
            ch_capped.min(256)
        } else if case.n_tx >= 32 {
            ch_capped.min(1024)
        } else {
            ch_capped
        };
        let n_syms = ch_count * syms_per_ch;
        let (a_mats, y_vecs, true_bits, m_real, n_real, sw2) =
            simulate_batch(&mut rng, case, ch_count, syms_per_ch);

        let (mmse, det) = match backend {
            SolverBackend::SlotVamp => {
                let c4 = engine.run_compare4_batch(
                    &a_mats,
                    &y_vecs,
                    m_real,
                    n_real,
                    ch_count,
                    syms_per_ch,
                    sw2,
                    case.constellation,
                    24,
                    0,
                    1,
                    0.25,
                    true,
                )?;
                (c4.mmse, c4.slot_vamp)
            }
            SolverBackend::Ep => {
                let c4 = engine.run_compare4_batch(
                    &a_mats,
                    &y_vecs,
                    m_real,
                    n_real,
                    ch_count,
                    syms_per_ch,
                    sw2,
                    case.constellation,
                    1,
                    0,
                    10,
                    0.75,
                    true,
                )?;
                (c4.mmse, c4.ep)
            }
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
        let det_ber = bit_error_rate(&true_bits, &det.bits);
        let mmse_gmi = compute_gmi(&true_bits, &mmse.llrs);
        let det_gmi = compute_gmi(&true_bits, &det.llrs);

        let pre_ms = det.precompute_time.as_secs_f64() * 1e3;
        let det_ms = det.detect_time.as_secs_f64() * 1e3;
        let total_sec = (det.precompute_time + det.detect_time).as_secs_f64();
        let us_per_vec = (total_sec * 1e6) / n_syms as f64;
        let mbps = throughput_mbps(true_bits.len(), total_sec);

        println!(
            "{:<30} | {:>4.0}dB | {:>7.3}% | {:>7.3}% | {:>8.4} | {:>8.4} | {:>7.2} | {:>8.2} | {:>8.2} | {:>9.1}",
            case.label,
            case.snr_db,
            mmse_ber * 100.0,
            det_ber * 100.0,
            mmse_gmi,
            det_gmi,
            pre_ms,
            det_ms,
            us_per_vec,
            mbps
        );
    }
    Ok(())
}

/// Reassemble codeword LLRs & bits for packet `p = slot * 14 + t` whose 4 chunks
/// were interleaved across 4 independent OFDM frequency sub-bands `sb = 0..4`.
fn reassemble_ofdm_packets(
    raw_bits: &[u8],
    raw_llrs: &[f32],
    num_slots: usize,
    num_subbands: usize,
    syms_per_slot: usize,
    bits_per_sym: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total_packets = num_slots * syms_per_slot;
    let n_code = num_subbands * bits_per_sym;
    let mut pkt_bits = Vec::with_capacity(total_packets * n_code);
    let mut pkt_llrs = Vec::with_capacity(total_packets * n_code);
    for slot in 0..num_slots {
        for t in 0..syms_per_slot {
            for sb in 0..num_subbands {
                let sym = (slot * num_subbands + sb) * syms_per_slot + t;
                let off = sym * bits_per_sym;
                pkt_bits.extend_from_slice(&raw_bits[off..(off + bits_per_sym)]);
                pkt_llrs.extend_from_slice(&raw_llrs[off..(off + bits_per_sym)]);
            }
        }
    }
    (pkt_bits, pkt_llrs)
}

fn eval_ldpc_bler(
    ldpc: &LdpcCode,
    all_codewords: &[u8],
    pkt_llrs: &[f32],
    actual_packets: usize,
    n_code: usize,
    k_info: usize,
) -> f64 {
    let mut pkt_err = 0usize;
    for p in 0..actual_packets {
        let cw_true = &all_codewords[p * n_code..(p + 1) * n_code];
        let llr_p = &pkt_llrs[p * n_code..(p + 1) * n_code];
        let (dec, _) = ldpc.decode_min_sum(llr_p, 30, 0.75);
        if dec[..k_info] != cw_true[..k_info] {
            pkt_err += 1;
        }
    }
    100.0 * pkt_err as f64 / actual_packets as f64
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
    let num_subbands = 4usize;
    let syms_per_slot = 14usize;
    let num_slots = packets.div_ceil(syms_per_slot);
    let actual_packets = num_slots * syms_per_slot;
    let num_channels = num_slots * num_subbands;
    let n_code = bits_per_sym * num_subbands;
    let k_info = n_code / 2;
    let ldpc = LdpcCode::rate_half(k_info, 0x51A0_CAFE);

    let do_4way = matches!(backend, SolverBackend::SlotVamp | SolverBackend::Ep)
        && n_real <= 64
        && n_real.is_multiple_of(2);

    println!(
        "End-to-End Rate-1/2 LDPC Coded BLER Waterfall (4-Subband Frequency-Diverse OFDM) on {} ({})",
        engine.info.name, engine.info.backend
    );
    println!(
        "Channel: {}x{} {:?} ({:?}, corr={:.2}, clusters={}), LDPC (N={}, K={}), {} pkts/SNR ({} slots x 4 sub-bands x 14 syms)",
        m_rx,
        n_tx,
        constellation,
        channel_model,
        corr,
        clusters,
        n_code,
        k_info,
        actual_packets,
        num_slots
    );
    println!();
    if do_4way {
        println!(
            "{:>7} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8} | {:>8} | {:>8}",
            "SNR dB",
            "MMSE BLER",
            "VAMP BLER",
            "V+ML BLER",
            "EP   BLER",
            "MMSE GMI",
            "VAMP GMI",
            "V+ML GMI",
            "EP   GMI"
        );
        println!("{}", "-".repeat(104));
    } else {
        println!(
            "{:>7} | {:>10} | {:>10} | {:>11} | {:>11} | {:>9} | {:>9}",
            "SNR dB", "MMSE Raw%", "Det  Raw%", "MMSE BLER", "Det  BLER", "MMSE GMI", "Det  GMI"
        );
        println!("{}", "-".repeat(86));
    }

    let snr_list: &[f64] = match constellation {
        Constellation::Bpsk | Constellation::Qpsk => &[3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        Constellation::Qam16 => &[10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0],
        Constellation::Qam64 => &[16.0, 18.0, 19.0, 20.0, 21.0, 22.0, 24.0, 26.0],
        Constellation::Qam256 => &[20.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 30.0],
    };

    let mut rng = Rng::new(0xC0DE_2026);
    for &snr_db in snr_list {
        let mut a_mats = Vec::with_capacity(num_channels * m_real * n_real);
        let mut y_vecs = Vec::with_capacity(num_channels * syms_per_slot * m_real);
        let mut all_codewords = Vec::with_capacity(actual_packets * n_code);
        let mut sw2_f32 = 0.5_f32;

        for _slot in 0..num_slots {
            // Generate 4 independent OFDM frequency sub-band channels for this slot
            let mut sb_channels = Vec::with_capacity(num_subbands);
            for _sb in 0..num_subbands {
                let (a_f64, _, _, sw2) = match channel_model {
                    ChannelModel::Toeplitz => {
                        generate_channel(&mut rng, m_rx, n_tx, constellation, snr_db, corr, 0.0)
                    }
                    ChannelModel::DualPolCluster => generate_dualpol_cluster_channel(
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
                a_mats.extend(a_f64.iter().map(|&v| v as f32));
                sb_channels.push((a_f64, sw2.sqrt()));
            }

            // Encode 14 LDPC packets for this slot
            let mut slot_cws = Vec::with_capacity(syms_per_slot);
            for _t in 0..syms_per_slot {
                let mut info = Vec::with_capacity(k_info);
                for _ in 0..k_info {
                    info.push(rng.bit());
                }
                let cw = ldpc.encode(&info);
                all_codewords.extend_from_slice(&cw);
                slot_cws.push(cw);
            }

            // Transmit chunk `sb` of each packet across sub-band `sb` over all 14 symbols
            for (sb, (a_f64, noise_std)) in sb_channels.iter().enumerate() {
                for cw in &slot_cws {
                    let sym_bits = &cw[sb * bits_per_sym..(sb + 1) * bits_per_sym];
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
        }

        if do_4way {
            let c4 = engine.run_compare4_batch(
                &a_mats,
                &y_vecs,
                m_real,
                n_real,
                num_channels,
                syms_per_slot,
                sw2_f32,
                constellation,
                24,
                8,
                10,
                0.75,
                false,
            )?;

            let (_, mmse_llrs) = reassemble_ofdm_packets(
                &c4.mmse.bits,
                &c4.mmse.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );
            let (_, vamp_llrs) = reassemble_ofdm_packets(
                &c4.slot_vamp.bits,
                &c4.slot_vamp.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );
            let (_, vml_llrs) = reassemble_ofdm_packets(
                &c4.vamp_ml.bits,
                &c4.vamp_ml.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );
            let (_, ep_llrs) = reassemble_ofdm_packets(
                &c4.ep.bits,
                &c4.ep.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );

            let mmse_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &mmse_llrs,
                actual_packets,
                n_code,
                k_info,
            );
            let vamp_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &vamp_llrs,
                actual_packets,
                n_code,
                k_info,
            );
            let vml_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &vml_llrs,
                actual_packets,
                n_code,
                k_info,
            );
            let ep_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &ep_llrs,
                actual_packets,
                n_code,
                k_info,
            );

            println!(
                "{:>6.1}dB | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4}",
                snr_db,
                mmse_bler,
                vamp_bler,
                vml_bler,
                ep_bler,
                compute_gmi(&all_codewords, &mmse_llrs),
                compute_gmi(&all_codewords, &vamp_llrs),
                compute_gmi(&all_codewords, &vml_llrs),
                compute_gmi(&all_codewords, &ep_llrs),
            );
        } else {
            let (mmse, det) = match backend {
                SolverBackend::CgVamp => engine.run_batch_cg_both(
                    &a_mats,
                    &y_vecs,
                    m_real,
                    n_real,
                    num_channels,
                    syms_per_slot,
                    sw2_f32,
                    constellation,
                    8,
                    false,
                )?,
                _ => engine.run_batch_both(
                    &a_mats,
                    &y_vecs,
                    m_real,
                    n_real,
                    num_channels,
                    syms_per_slot,
                    sw2_f32,
                    constellation,
                    8,
                    false,
                )?,
            };

            let (mmse_bits, mmse_llrs) = reassemble_ofdm_packets(
                &mmse.bits,
                &mmse.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );
            let (det_bits, det_llrs) = reassemble_ofdm_packets(
                &det.bits,
                &det.llrs,
                num_slots,
                num_subbands,
                syms_per_slot,
                bits_per_sym,
            );

            let mmse_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &mmse_llrs,
                actual_packets,
                n_code,
                k_info,
            );
            let det_bler = eval_ldpc_bler(
                &ldpc,
                &all_codewords,
                &det_llrs,
                actual_packets,
                n_code,
                k_info,
            );

            println!(
                "{:>6.1}dB | {:>9.3}% | {:>9.3}% | {:>10.2}% | {:>10.2}% | {:>9.4} | {:>9.4}",
                snr_db,
                bit_error_rate(&all_codewords, &mmse_bits) * 100.0,
                bit_error_rate(&all_codewords, &det_bits) * 100.0,
                mmse_bler,
                det_bler,
                compute_gmi(&all_codewords, &mmse_llrs),
                compute_gmi(&all_codewords, &det_llrs),
            );
        }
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
