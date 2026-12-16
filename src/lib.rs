//! Clean-room cross-vendor GPU MIMO detector engine (MMSE, Slot-VAMP, VAMP+Local-ML,
//! Lanczos-PCG-VAMP, and Cholesky Expectation Propagation).

pub mod cdl_3gpp;
pub mod chest;
pub mod constellation;
pub mod cpu_ref;
pub mod ep_jit;
pub mod ffi;
pub mod gpu;
pub mod ldpc;
pub mod nr_harq;
pub mod nr_ldpc;
pub mod nr_ldpc_jit;
mod nr_ldpc_jit_vec2;
mod nr_ldpc_tables;

use std::f64::consts::FRAC_1_SQRT_2;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::cdl_3gpp::{CdlProfile, generate_3gpp_cdl_mumimo_ofdm_slot};
use crate::chest::{build_linear_ls_freq_matrix, build_wiener_freq_matrix, generate_dft_pilots};
use crate::constellation::{
    Constellation, Rng, compute_gmi, generate_channel, generate_dualpol_cluster_channel,
};
use crate::gpu::{GpuMimoEngine, PhyDetectorKind, PhySlotConfig, SolverBackend};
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
    /// Run fused end-to-end GPU 5G NR PHY pipeline (3GPP TR 38.901 CDL -> DMRS ChEst -> MIMO -> GPU LDPC).
    Phy {
        /// 3GPP TR 38.901 CDL profile (`cdl-a`, `cdl-c`, `cdl-d`).
        #[arg(long, value_enum, default_value_t = CdlProfile::CdlC)]
        profile: CdlProfile,
        /// Modulation (qpsk, qam16, qam64, qam256).
        #[arg(long, value_enum, default_value_t = Constellation::Qam16)]
        modulation: Constellation,
        /// Receive antennas (complex, dual-pol 2D UPA).
        #[arg(long, default_value_t = 16)]
        m_rx: usize,
        /// Transmit antennas (complex, dual-pol 2D UPA).
        #[arg(long, default_value_t = 16)]
        n_tx: usize,
        /// Number of spatially separated UEs in MU-MIMO (e.g. 8 UEs x 2 dual-pol ants = 16 layers; 1 = SU-MIMO).
        #[arg(long, default_value_t = 8)]
        ues: usize,
        /// OFDM subcarriers per slot (must be divisible by 4, e.g. 48 or 64).
        #[arg(long, default_value_t = 64)]
        subcarriers: usize,
        /// Data OFDM symbols per slot (e.g. 12 data + 2 DMRS = 14-symbol 5G NR slot).
        #[arg(long, default_value_t = 12)]
        syms_per_slot: usize,
        /// Number of independent OFDM slots to batch on GPU.
        #[arg(long, default_value_t = 16)]
        slots: usize,
        /// RMS delay spread in nanoseconds (3GPP UMa nominal = 300 ns).
        #[arg(long, default_value_t = 300.0)]
        delay_spread_ns: f64,
        /// SNR in dB.
        #[arg(long, default_value_t = 18.0)]
        snr_db: f64,
        /// Run SNR waterfall sweep instead of single-SNR timing/speedup report.
        #[arg(long, default_value_t = false)]
        sweep: bool,
        /// Optional sweep start SNR in dB.
        #[arg(long)]
        snr_min: Option<f64>,
        /// Optional sweep end SNR in dB.
        #[arg(long)]
        snr_max: Option<f64>,
        /// Optional sweep step in dB.
        #[arg(long, default_value_t = 2.0)]
        snr_step: f64,
    },
    /// Benchmark native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC (BG1 & BG2, f32 & i8).
    Ldpc {
        /// Batch size multiplier for high-occupancy throughput sweep (default 1 = 1024..8192 pkts).
        #[arg(long, default_value_t = 1)]
        scale: usize,
        /// Max layered BP iterations (default 12; layered converges ~2x faster than flooded BP).
        #[arg(long, default_value_t = 12)]
        iters: u32,
        /// Normalized Min-Sum alpha scaling factor.
        #[arg(long, default_value_t = 0.75)]
        norm: f32,
        /// Run real-time single-slot (1..32 code blocks) microsecond latency sweep (OAI ldpctest workload).
        #[arg(long, default_value_t = false)]
        slot_latency: bool,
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
                "Limits      : max_storage={} MB, max_workgroup_shared={} KB, max_wg_x={}, shader_f16={}, subgroups={}, timestamps={}, mappable_primary={}",
                engine.info.max_storage_binding_mb,
                engine.info.max_workgroup_storage_kb,
                engine.info.max_workgroup_size_x,
                engine.info.has_shader_f16,
                engine.info.has_subgroups,
                engine.info.has_timestamp_query,
                engine.info.has_mappable_primary_buffers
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
        Commands::Phy {
            profile,
            modulation,
            m_rx,
            n_tx,
            ues,
            subcarriers,
            syms_per_slot,
            slots,
            delay_spread_ns,
            snr_db,
            sweep,
            snr_min,
            snr_max,
            snr_step,
        } => run_phy_cdl_e2e(
            profile,
            modulation,
            m_rx,
            n_tx,
            ues,
            subcarriers,
            syms_per_slot,
            slots,
            delay_spread_ns,
            snr_db,
            sweep,
            snr_min,
            snr_max,
            snr_step,
        ),
        Commands::Ldpc {
            scale,
            iters,
            norm,
            slot_latency,
        } => {
            if slot_latency {
                run_nr_ldpc_slot_latency_bench(iters, norm)
            } else {
                run_nr_ldpc_bench(scale, iters, norm)
            }
        }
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

fn compute_nmse_db(h_true: &[f32], h_est: &[f32]) -> f64 {
    assert_eq!(h_true.len(), h_est.len());
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&t, &e) in h_true.iter().zip(h_est.iter()) {
        let d = (e as f64) - (t as f64);
        err_sq += d * d;
        ref_sq += (t as f64) * (t as f64);
    }
    10.0 * (err_sq / ref_sq.max(1e-18)).log10()
}

fn coded_bler_pct(
    truth: &[u8],
    decoded: &[u8],
    num_cw: usize,
    n_code: usize,
    k_info: usize,
) -> f64 {
    let mut errs = 0usize;
    for cw in 0..num_cw {
        let off = cw * n_code;
        if decoded[off..(off + k_info)] != truth[off..(off + k_info)] {
            errs += 1;
        }
    }
    100.0 * (errs as f64) / (num_cw as f64)
}

#[allow(clippy::too_many_arguments)]
fn run_phy_cdl_e2e(
    profile: CdlProfile,
    constellation: Constellation,
    m_rx: usize,
    n_tx: usize,
    num_ues: usize,
    n_sc: usize,
    syms_per_slot: usize,
    num_slots: usize,
    delay_spread_ns: f64,
    snr_db: f64,
    sweep: bool,
    snr_min: Option<f64>,
    snr_max: Option<f64>,
    snr_step: f64,
) -> Result<()> {
    let engine = GpuMimoEngine::new()?;
    let sc_spacing_hz = 30_000.0_f64; // 5G NR numerology mu=1 (30 kHz)
    let tau_rms_sec = delay_spread_ns * 1e-9;
    let sc_per_cw = 4usize;
    anyhow::ensure!(
        n_sc.is_multiple_of(sc_per_cw) && n_sc >= 8,
        "subcarriers ({n_sc}) must be >= 8 and divisible by 4"
    );
    let m_real = 2 * m_rx;
    let n_real = 2 * n_tx;
    let bpr = constellation.bits_per_real();
    let bits_per_sym = n_real * bpr;
    let n_code = sc_per_cw * bits_per_sym;
    let k_info = n_code / 2;
    let ldpc = LdpcCode::rate_half(k_info, 0x51A0_CAFE);
    let graph = ldpc.to_csr_csc();

    let pilot_indices: Vec<usize> = (0..n_sc).step_by(2).collect();
    let n_pilots = pilot_indices.len();
    let l_pilots = n_tx;
    let pilot_power = 2.0_f64; // Standard 5G NR +3 dB DMRS boost
    let (pilot_mat, pilot_energy) = generate_dft_pilots(n_tx, l_pilots, pilot_power);
    let inv_pilot_energy = (1.0 / pilot_energy) as f32;
    let w_lin = build_linear_ls_freq_matrix(n_sc, &pilot_indices);

    let cws_per_slot_sym = n_sc / sc_per_cw;
    let cws_per_slot = cws_per_slot_sym * syms_per_slot;
    let total_cws = num_slots * cws_per_slot;
    let total_coded_bits = total_cws * n_code;
    let total_info_bits = total_cws * k_info;

    println!(
        "Fused GPU 5G NR PHY Receiver (ChEst -> MIMO -> GPU LDPC) on {} ({})",
        engine.info.name, engine.info.backend
    );
    println!(
        "3GPP TR 38.901 {:?} MU-MIMO ({} UEs) | {}x{} {:?} | {} sc @ 30 kHz (DS={:.0} ns, comb-2 DMRS) | {} slots x {} data syms = {} LDPC pkts (N={}, K={})",
        profile,
        num_ues,
        m_rx,
        n_tx,
        constellation,
        n_sc,
        delay_spread_ns,
        num_slots,
        syms_per_slot,
        total_cws,
        n_code,
        k_info
    );
    println!();

    let snr_list: Vec<f64> = if sweep {
        if let (Some(lo), Some(hi)) = (snr_min, snr_max) {
            let step = snr_step.max(0.25);
            let mut v = Vec::new();
            let mut x = lo;
            while x <= hi + 1e-6 {
                v.push(x);
                x += step;
            }
            v
        } else {
            match constellation {
                Constellation::Qpsk | Constellation::Bpsk => vec![4.0, 6.0, 8.0, 10.0, 12.0],
                Constellation::Qam16 => vec![12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
                Constellation::Qam64 => vec![14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
                Constellation::Qam256 => vec![24.0, 26.0, 28.0, 30.0, 32.0],
            }
        }
    } else {
        vec![snr_db]
    };

    if sweep {
        println!(
            "{:>6} | {:>8} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
            "SNR dB",
            "LMMSE dB",
            "Perf-MMSE",
            "Perf-VAMP",
            "LMMSE-MMSE",
            "LMMSE-VAMP",
            "LMMSE-EP",
            "LS-VAMP"
        );
        println!("{}", "-".repeat(94));
    }

    let mut rng = Rng::new(0x3890_1001);
    for &cur_snr in &snr_list {
        let snr_lin = 10.0_f64.powf(cur_snr / 10.0);
        // Normalized LS noise variance = N_0 / (E_p * E[|H|^2]) = n_tx / (E_p * snr_lin)
        let ls_noise_var = (n_tx as f64) / (pilot_energy * snr_lin);
        let w_wiener = build_wiener_freq_matrix(
            n_sc,
            &pilot_indices,
            sc_spacing_hz,
            tau_rms_sec,
            ls_noise_var,
        );

        let entries = m_rx * n_tx;
        let mut h_true_all = Vec::with_capacity(num_slots * n_sc * entries * 2);
        let mut a_true_all = Vec::with_capacity(num_slots * n_sc * m_real * n_real);
        let mut y_pilots_all = Vec::with_capacity(num_slots * n_pilots * m_rx * l_pilots * 2);
        let mut y_data_all = Vec::with_capacity(num_slots * n_sc * syms_per_slot * m_real);
        let mut true_cws_all = Vec::with_capacity(total_coded_bits);

        let noise_std_c = FRAC_1_SQRT_2; // complex w ~ CN(0, 1) => Re, Im ~ N(0, 0.5)
        for _slot in 0..num_slots {
            let slot_ch = generate_3gpp_cdl_mumimo_ofdm_slot(
                &mut rng,
                profile,
                m_rx,
                n_tx,
                num_ues,
                n_sc,
                sc_spacing_hz,
                tau_rms_sec,
                cur_snr,
            );
            h_true_all.extend_from_slice(&slot_ch.h_complex_f32);
            a_true_all.extend_from_slice(&slot_ch.a_real_f32);

            // Simulate noisy DMRS pilots Y_p = H[k_p] @ P + W_p
            for &kp in &pilot_indices {
                let h_base = kp * entries * 2;
                for r in 0..m_rx {
                    for t in 0..l_pilots {
                        let mut re = 0.0_f64;
                        let mut im = 0.0_f64;
                        for c in 0..n_tx {
                            let hr = slot_ch.h_complex_f32[h_base + (r * n_tx + c) * 2] as f64;
                            let hi = slot_ch.h_complex_f32[h_base + (r * n_tx + c) * 2 + 1] as f64;
                            let pr = pilot_mat[(c * l_pilots + t) * 2] as f64;
                            let pi = pilot_mat[(c * l_pilots + t) * 2 + 1] as f64;
                            re += hr * pr - hi * pi;
                            im += hr * pi + hi * pr;
                        }
                        y_pilots_all.push((re + noise_std_c * rng.normal()) as f32);
                        y_pilots_all.push((im + noise_std_c * rng.normal()) as f32);
                    }
                }
            }

            // Encode all LDPC codewords for this slot in deinterleaver order: [t][grp]
            let mut slot_cws = Vec::with_capacity(cws_per_slot);
            for _ in 0..cws_per_slot {
                let info: Vec<u8> = (0..k_info).map(|_| rng.bit()).collect();
                let cw = ldpc.encode(&info);
                true_cws_all.extend_from_slice(&cw);
                slot_cws.push(cw);
            }

            // Transmit frequency-interleaved OFDM data symbols
            for sc in 0..n_sc {
                let chunk = sc / cws_per_slot_sym;
                let grp = sc % cws_per_slot_sym;
                let a_off = sc * m_real * n_real;
                for t in 0..syms_per_slot {
                    let cw = &slot_cws[t * cws_per_slot_sym + grp];
                    let sym_bits = &cw[chunk * bits_per_sym..(chunk + 1) * bits_per_sym];
                    let x_f64 = constellation.bits_to_symbols(sym_bits);
                    for r in 0..m_real {
                        let mut acc = 0.0_f64;
                        let row = &slot_ch.a_real_f32[a_off + r * n_real..a_off + (r + 1) * n_real];
                        for c in 0..n_real {
                            acc += (row[c] as f64) * x_f64[c];
                        }
                        y_data_all.push((acc + noise_std_c * rng.normal()) as f32);
                    }
                }
            }
        }

        let mk_cfg = |detector: PhyDetectorKind, sigma_w2: f32, warmup: bool| PhySlotConfig {
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            syms_per_slot,
            num_slots,
            sc_per_cw,
            inv_pilot_energy,
            real_scale: FRAC_1_SQRT_2 as f32,
            sigma_w2,
            constellation,
            detector,
            ldpc_iters: 30,
            ldpc_norm: 0.75,
            warmup,
        };

        // Measure exact LMMSE and LS channel NMSE to calibrate effective noise variance sigma_eff2
        let chest_lmmse = engine.estimate_ofdm_channel_batch(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            num_slots,
            inv_pilot_energy,
            FRAC_1_SQRT_2 as f32,
            false,
        )?;
        let nmse_lmmse_db = compute_nmse_db(&h_true_all, &chest_lmmse.h_est_c);
        let nmse_lmmse_lin = 10.0_f64.powf(nmse_lmmse_db / 10.0);
        let sigma_eff_lmmse = (0.5 * (1.0 + nmse_lmmse_lin * snr_lin)) as f32;

        let chest_ls = engine.estimate_ofdm_channel_batch(
            &y_pilots_all,
            &pilot_mat,
            &w_lin,
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            num_slots,
            inv_pilot_energy,
            FRAC_1_SQRT_2 as f32,
            false,
        )?;
        let nmse_ls_db = compute_nmse_db(&h_true_all, &chest_ls.h_est_c);
        let nmse_ls_lin = 10.0_f64.powf(nmse_ls_db / 10.0);
        let sigma_eff_ls = (0.5 * (1.0 + nmse_ls_lin * snr_lin)) as f32;

        let do_warm = !sweep;
        let perf_mmse = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::SlotMmse, 0.5, do_warm),
            Some(&a_true_all),
        )?;
        let perf_vamp = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::SlotVamp, 0.5, do_warm),
            Some(&a_true_all),
        )?;
        let lmmse_mmse = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::SlotMmse, sigma_eff_lmmse, do_warm),
            None,
        )?;
        let lmmse_vamp = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::SlotVamp, sigma_eff_lmmse, do_warm),
            None,
        )?;
        let lmmse_ep = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_wiener,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::Ep, sigma_eff_lmmse, do_warm),
            None,
        )?;
        let ls_vamp = engine.run_phy_slot_rx(
            &y_pilots_all,
            &pilot_mat,
            &w_lin,
            &y_data_all,
            &graph,
            &mk_cfg(PhyDetectorKind::SlotVamp, sigma_eff_ls, do_warm),
            None,
        )?;

        if sweep {
            println!(
                "{:>5.1}dB | {:>7.2}dB | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}%",
                cur_snr,
                nmse_lmmse_db,
                coded_bler_pct(
                    &true_cws_all,
                    &perf_mmse.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
                coded_bler_pct(
                    &true_cws_all,
                    &perf_vamp.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
                coded_bler_pct(
                    &true_cws_all,
                    &lmmse_mmse.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
                coded_bler_pct(
                    &true_cws_all,
                    &lmmse_vamp.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
                coded_bler_pct(
                    &true_cws_all,
                    &lmmse_ep.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
                coded_bler_pct(
                    &true_cws_all,
                    &ls_vamp.decoded_bits,
                    total_cws,
                    n_code,
                    k_info
                ),
            );
        } else {
            println!(
                "DMRS Channel Estimation NMSE @ {:.1} dB:  LS-Linear = {:.2} dB  |  Wiener-LMMSE = {:.2} dB  (gain = {:.2} dB)",
                cur_snr,
                nmse_ls_db,
                nmse_lmmse_db,
                nmse_ls_db - nmse_lmmse_db
            );
            println!();
            println!(
                "{:<26} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>10} | {:>10}",
                "End-to-End PHY Pipeline",
                "BLER %",
                "GMI",
                "ChEst ms",
                "MIMO ms",
                "LDPC ms",
                "Total ms",
                "Coded Mb/s",
                "Info Mb/s"
            );
            println!("{}", "-".repeat(118));
            for (name, res) in [
                ("Perfect CSI + Slot-MMSE", &perf_mmse),
                ("Perfect CSI + Slot-VAMP", &perf_vamp),
                ("GPU LS      + Slot-VAMP", &ls_vamp),
                ("GPU LMMSE   + Slot-MMSE", &lmmse_mmse),
                ("GPU LMMSE   + Slot-VAMP", &lmmse_vamp),
                ("GPU LMMSE   + Cholesky-EP", &lmmse_ep),
            ] {
                let bler =
                    coded_bler_pct(&true_cws_all, &res.decoded_bits, total_cws, n_code, k_info);
                let gmi = compute_gmi(&true_cws_all, &res.cw_llrs);
                let c_ms = res.chest_time.as_secs_f64() * 1e3;
                let m_ms = res.mimo_time.as_secs_f64() * 1e3;
                let l_ms = res.ldpc_time.as_secs_f64() * 1e3;
                let tot_s = (res.chest_time + res.mimo_time + res.ldpc_time).as_secs_f64();
                let coded_mbps = throughput_mbps(total_coded_bits, tot_s);
                let info_mbps = throughput_mbps(total_info_bits, tot_s);
                println!(
                    "{:<26} | {:>7.2}% | {:>8.4} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>10.1} | {:>10.1}",
                    name,
                    bler,
                    gmi,
                    c_ms,
                    m_ms,
                    l_ms,
                    tot_s * 1e3,
                    coded_mbps,
                    info_mbps
                );
            }

            // Benchmark BOTH 1-core AND real all-core parallel Rust CPU across all `num_slots`!
            let cpu_slots = 1usize;
            let t_cpu_ch = Instant::now();
            let (_, a_cpu_1) = crate::chest::estimate_ofdm_channel_cpu(
                &y_pilots_all[..cpu_slots * n_pilots * m_rx * l_pilots * 2],
                &pilot_mat,
                &w_wiener,
                m_rx,
                n_tx,
                l_pilots,
                n_pilots,
                n_sc,
                cpu_slots,
                inv_pilot_energy as f64,
                FRAC_1_SQRT_2,
            );
            let cpu1_chest_ms = t_cpu_ch.elapsed().as_secs_f64() * 1e3 * (num_slots as f64);

            let t_cpu_mimo = Instant::now();
            for sc in 0..n_sc {
                let a_slice: Vec<f64> = a_cpu_1[sc * m_real * n_real..(sc + 1) * m_real * n_real]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let ch = crate::cpu_ref::precompute_eigen_channel(&a_slice, m_real, n_real);
                for t in 0..syms_per_slot {
                    let y_off = (sc * syms_per_slot + t) * m_real;
                    let y_s: Vec<f64> = y_data_all[y_off..y_off + m_real]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let mut b = vec![0.0_f64; n_real];
                    for r in 0..m_real {
                        for c in 0..n_real {
                            b[c] += a_slice[r * n_real + c] * y_s[r];
                        }
                    }
                    let ynorm: f64 = y_s.iter().map(|&v| v * v).sum();
                    let _ = crate::cpu_ref::detect_vamp_ml_cpu(
                        &ch,
                        &b,
                        ynorm,
                        sigma_eff_lmmse as f64,
                        constellation,
                        0,
                    );
                }
            }
            let cpu1_mimo_ms = t_cpu_mimo.elapsed().as_secs_f64() * 1e3 * (num_slots as f64);

            let t_cpu_ldpc = Instant::now();
            for cw in 0..cws_per_slot {
                let _ = ldpc.decode_min_sum(
                    &lmmse_vamp.cw_llrs[cw * n_code..(cw + 1) * n_code],
                    30,
                    0.75,
                );
            }
            let cpu1_ldpc_ms = t_cpu_ldpc.elapsed().as_secs_f64() * 1e3 * (num_slots as f64);
            let cpu1_tot_ms = cpu1_chest_ms + cpu1_mimo_ms + cpu1_ldpc_ms;

            // Real all-core parallel Rust CPU across ALL hardware threads (no extrapolation!)
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(num_slots.max(1));
            let yp_per_slot = n_pilots * m_rx * l_pilots * 2;
            let a_per_slot = n_sc * m_real * n_real;
            let y_per_slot = n_sc * syms_per_slot * m_real;
            let t_par_ch = Instant::now();
            let mut a_all_cpu = vec![0.0_f32; num_slots * a_per_slot];
            let chunk_slots = num_slots.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (tid, a_chunk) in a_all_cpu.chunks_mut(chunk_slots * a_per_slot).enumerate() {
                    let s0 = tid * chunk_slots;
                    let cnt = a_chunk.len() / a_per_slot;
                    if cnt == 0 {
                        continue;
                    }
                    let yp_slice = &y_pilots_all[s0 * yp_per_slot..(s0 + cnt) * yp_per_slot];
                    let pm = &pilot_mat;
                    let ww = &w_wiener;
                    s.spawn(move || {
                        let (_, a_part) = crate::chest::estimate_ofdm_channel_cpu(
                            yp_slice,
                            pm,
                            ww,
                            m_rx,
                            n_tx,
                            l_pilots,
                            n_pilots,
                            n_sc,
                            cnt,
                            inv_pilot_energy as f64,
                            FRAC_1_SQRT_2,
                        );
                        a_chunk.copy_from_slice(&a_part);
                    });
                }
            });
            let cpum_chest_ms = t_par_ch.elapsed().as_secs_f64() * 1e3;

            let t_par_mimo = Instant::now();
            let total_ch = num_slots * n_sc;
            let par_threads_full = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let ch_per_thr = total_ch.div_ceil(par_threads_full);
            std::thread::scope(|s| {
                for tid in 0..par_threads_full {
                    let c0 = tid * ch_per_thr;
                    let c1 = (c0 + ch_per_thr).min(total_ch);
                    if c0 >= c1 {
                        continue;
                    }
                    let a_ref = &a_all_cpu;
                    let y_ref = &y_data_all;
                    s.spawn(move || {
                        let mut b = vec![0.0_f64; n_real];
                        let mut a_f64 = vec![0.0_f64; m_real * n_real];
                        let mut y_f64 = vec![0.0_f64; m_real];
                        for ch_idx in c0..c1 {
                            let a_src =
                                &a_ref[ch_idx * m_real * n_real..(ch_idx + 1) * m_real * n_real];
                            for (d, &v) in a_f64.iter_mut().zip(a_src.iter()) {
                                *d = v as f64;
                            }
                            let ch =
                                crate::cpu_ref::precompute_eigen_channel(&a_f64, m_real, n_real);
                            for t in 0..syms_per_slot {
                                let y_off = (ch_idx * syms_per_slot + t) * m_real;
                                for (d, &v) in
                                    y_f64.iter_mut().zip(y_ref[y_off..y_off + m_real].iter())
                                {
                                    *d = v as f64;
                                }
                                b.fill(0.0);
                                for r in 0..m_real {
                                    let yr = y_f64[r];
                                    for c in 0..n_real {
                                        b[c] += a_f64[r * n_real + c] * yr;
                                    }
                                }
                                let ynorm: f64 = y_f64.iter().map(|&v| v * v).sum();
                                let _ = crate::cpu_ref::detect_vamp_ml_cpu(
                                    &ch,
                                    &b,
                                    ynorm,
                                    sigma_eff_lmmse as f64,
                                    constellation,
                                    0,
                                );
                            }
                        }
                    });
                }
            });
            let cpum_mimo_ms = t_par_mimo.elapsed().as_secs_f64() * 1e3;

            let t_par_ldpc = Instant::now();
            let cw_per_thr = total_cws.div_ceil(par_threads_full);
            std::thread::scope(|s| {
                for tid in 0..par_threads_full {
                    let w0 = tid * cw_per_thr;
                    let w1 = (w0 + cw_per_thr).min(total_cws);
                    if w0 >= w1 {
                        continue;
                    }
                    let llrs_ref = &lmmse_vamp.cw_llrs;
                    let ldpc_ref = &ldpc;
                    s.spawn(move || {
                        for cw in w0..w1 {
                            let _ = ldpc_ref.decode_min_sum(
                                &llrs_ref[cw * n_code..(cw + 1) * n_code],
                                30,
                                0.75,
                            );
                        }
                    });
                }
            });
            let cpum_ldpc_ms = t_par_ldpc.elapsed().as_secs_f64() * 1e3;
            let cpum_tot_ms = cpum_chest_ms + cpum_mimo_ms + cpum_ldpc_ms;
            let _ = y_per_slot;

            let gpu_tot_ms = (lmmse_vamp.chest_time + lmmse_vamp.mimo_time + lmmse_vamp.ldpc_time)
                .as_secs_f64()
                * 1e3;
            println!();
            println!(
                "1-Core Rust CPU baseline (extrapolated {} slots): ChEst={:.1} ms, MIMO={:.1} ms, LDPC={:.1} ms, Total={:.1} ms -> GPU {:.1}x",
                num_slots,
                cpu1_chest_ms,
                cpu1_mimo_ms,
                cpu1_ldpc_ms,
                cpu1_tot_ms,
                cpu1_tot_ms / gpu_tot_ms.max(1e-6),
            );
            println!(
                "All-Core ({} threads) Rust CPU (full {} slots):  ChEst={:.1} ms, MIMO={:.1} ms, LDPC={:.1} ms, Total={:.1} ms -> GPU {:.1}x (ChEst {:.1}x, MIMO {:.1}x, LDPC {:.1}x)",
                par_threads_full,
                num_slots,
                cpum_chest_ms,
                cpum_mimo_ms,
                cpum_ldpc_ms,
                cpum_tot_ms,
                cpum_tot_ms / gpu_tot_ms.max(1e-6),
                cpum_chest_ms / (lmmse_vamp.chest_time.as_secs_f64() * 1e3).max(1e-6),
                cpum_mimo_ms / (lmmse_vamp.mimo_time.as_secs_f64() * 1e3).max(1e-6),
                cpum_ldpc_ms / (lmmse_vamp.ldpc_time.as_secs_f64() * 1e3).max(1e-6),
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

fn run_nr_ldpc_bench(scale: usize, max_iters: u32, norm_factor: f32) -> Result<()> {
    use crate::nr_ldpc::{NrBaseGraph, NrLdpcCode};

    let engine = GpuMimoEngine::new()?;
    let scale = scale.max(1);
    println!(
        "========================================================================================================================================="
    );
    println!(
        "NATIVE 3GPP TS 38.212 5G NR LAYERED QC-LDPC BENCHMARK | {} ({}, f16={}, sg={}, ts={})",
        engine.info.name,
        engine.info.backend,
        engine.info.has_shader_f16,
        engine.info.has_subgroups,
        engine.info.has_timestamp_query
    );
    println!(
        "Layered Normalized Min-Sum: max_iters={max_iters}, alpha={norm_factor:.2}, scale={scale}x"
    );
    println!(
        "========================================================================================================================================="
    );
    println!(
        "{:<28} {:>4} {:>6} {:>5} | {:>9} {:>8} {:>8} {:>6} | {:>9} {:>8} {:>8} {:>6} | {:>9}",
        "5G NR Code (TS 38.212)",
        "Z",
        "Pkts",
        "EbN0",
        "f32 Kern",
        "Info",
        "Coded",
        "BLER",
        "i8 Kern",
        "Info",
        "Coded",
        "BLER",
        "i8 WallC"
    );
    println!(
        "{:-<28}-{:->4}-{:->6}-{:->5}-+-{:-<9}-{:->8}-{:->8}-{:->6}-+-{:-<9}-{:->8}-{:->8}-{:->6}-+-{:->9}",
        "", "", "", "", "", "", "", "", "", "", "", "", ""
    );

    let cases = [
        (
            "BG2 K=240,  N=480,  R=1/2",
            240usize,
            480usize,
            8192usize,
            3.0f64,
        ),
        ("BG2 K=640,  N=1280, R=1/2", 640, 1280, 4096, 2.5),
        ("BG1 K=1920, N=2560, R=3/4", 1920, 2560, 4096, 3.8),
        ("BG1 K=4096, N=8192, R=1/2", 4096, 8192, 2048, 2.0),
        ("BG1 K=8448, N=25344,R=1/3", 8448, 25344, 1024, 1.5),
        ("BG1 K=8448, N=16896,R=1/2", 8448, 16896, 1024, 2.0),
        ("BG1 K=8448, N=9504, R=8/9", 8448, 9504, 2048, 5.2),
    ];

    let mut rng = Rng::new(0x5A10_9070_CAFE_2026);
    for (label, k, n_tx, base_cw, ebno_db) in cases {
        let num_cw = (base_cw * scale).min(65_534);
        let code = NrLdpcCode::new(k, n_tx, NrBaseGraph::Auto);
        let proto = code.qc_proto();

        let n_unique = 32usize.min(num_cw);
        let mut uniq_info = Vec::with_capacity(n_unique);
        let mut uniq_tx = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            let info: Vec<u8> = (0..k).map(|_| (rng.next_u64() & 1) as u8).collect();
            let tx = code.encode_tx(&info);
            uniq_info.push(info);
            uniq_tx.push(tx);
        }

        let rate = k as f64 / n_tx as f64;
        let sigma2 = 1.0 / (2.0 * rate * 10.0_f64.powf(ebno_db / 10.0));
        let sigma = sigma2.sqrt();
        let inv_llr_scale = 4.0_f32;
        let llr_scale = 1.0 / inv_llr_scale;

        let mut llrs_f32 = vec![0.0_f32; num_cw * n_tx];
        let mut llrs_i8 = vec![0_i8; num_cw * n_tx];
        for cw in 0..num_cw {
            let tx = &uniq_tx[cw % n_unique];
            let base = cw * n_tx;
            for i in 0..n_tx {
                let x = if tx[i] != 0 { 1.0 } else { -1.0 };
                let y = x + sigma * rng.normal();
                let l = (2.0 * y / sigma2) as f32;
                llrs_f32[base + i] = l;
                llrs_i8[base + i] = (l * inv_llr_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        let res_f32 =
            engine.decode_nr_ldpc_f32(&proto, &llrs_f32, num_cw, max_iters, norm_factor, true)?;
        let res_i8 = engine.decode_nr_ldpc_i8(
            &proto,
            &llrs_i8,
            llr_scale,
            num_cw,
            max_iters,
            norm_factor,
            true,
        )?;

        let eval_bler = |bits: &[u8]| -> f64 {
            let mut errs = 0usize;
            for cw in 0..num_cw {
                if &bits[cw * k..(cw + 1) * k] != uniq_info[cw % n_unique].as_slice() {
                    errs += 1;
                }
            }
            (errs as f64 / num_cw as f64) * 100.0
        };

        let bler_f32 = eval_bler(&res_f32.bits);
        let bler_i8 = eval_bler(&res_i8.bits);
        let f32_t = res_f32.gpu_kernel_time.unwrap_or(res_f32.compute_time);
        let i8_t = res_i8.gpu_kernel_time.unwrap_or(res_i8.compute_time);
        let f32_ms = f32_t.as_secs_f64() * 1e3;
        let i8_ms = i8_t.as_secs_f64() * 1e3;
        let info_gbits = (num_cw * k) as f64 / 1e9;
        let coded_gbits = (num_cw * n_tx) as f64 / 1e9;
        let f32_info = info_gbits / f32_t.as_secs_f64();
        let f32_coded = coded_gbits / f32_t.as_secs_f64();
        let i8_info = info_gbits / i8_t.as_secs_f64();
        let i8_coded = coded_gbits / i8_t.as_secs_f64();

        // Single-call end-to-end wall time (PCIe H2D + GPU + D2H, packed bits, zero CPU unpack)
        let _ = engine.decode_nr_ldpc_i8_packed(
            &proto,
            &llrs_i8,
            llr_scale,
            num_cw,
            max_iters,
            norm_factor,
            false,
        )?;
        let mut wall_s = [0.0f64; 5];
        for slot in &mut wall_s {
            let t0 = std::time::Instant::now();
            let _ = engine.decode_nr_ldpc_i8_packed(
                &proto,
                &llrs_i8,
                llr_scale,
                num_cw,
                max_iters,
                norm_factor,
                false,
            )?;
            *slot = t0.elapsed().as_secs_f64();
        }
        wall_s.sort_by(|a, b| a.total_cmp(b));
        let i8_wall_coded = coded_gbits / wall_s[2];

        println!(
            "{:<28} {:>4} {:>6} {:>4.1}d | {:>6.2} ms {:>5.2} Gb {:>5.2} Gb {:>5.2}% | {:>6.2} ms {:>5.2} Gb {:>5.2} Gb {:>5.2}% | {:>6.2} Gb",
            label,
            code.z,
            num_cw,
            ebno_db,
            f32_ms,
            f32_info,
            f32_coded,
            bler_f32,
            i8_ms,
            i8_info,
            i8_coded,
            bler_i8,
            i8_wall_coded,
        );
    }
    Ok(())
}

fn run_nr_ldpc_slot_latency_bench(max_iters: u32, norm_factor: f32) -> Result<()> {
    use crate::nr_ldpc::{NrBaseGraph, NrLdpcCode};

    let engine = GpuMimoEngine::new()?;
    println!(
        "====================================================================================================================="
    );
    println!(
        "5G NR REAL-TIME SINGLE-SLOT QC-LDPC LATENCY (1..32 CBs) | {} ({}, f16={}, sg={}, ts={}, map_pri={})",
        engine.info.name,
        engine.info.backend,
        engine.info.has_shader_f16,
        engine.info.has_subgroups,
        engine.info.has_timestamp_query,
        engine.info.has_mappable_primary_buffers
    );
    println!(
        "Packed int8 C ABI path (H2D + GPU decode + D2H packed words, zero CPU unpack) | max_iters={max_iters}, alpha={norm_factor:.2}"
    );
    println!(
        "====================================================================================================================="
    );
    println!(
        "{:<26} {:>4} {:>4} {:>5} | {:>10} | {:>10} {:>10} {:>10} | {:>8} {:>6}",
        "5G NR Code (TS 38.212)",
        "Z",
        "CBs",
        "EbN0",
        "GPU Kern",
        "Wall p50",
        "Wall p95",
        "Wall p99",
        "WallC",
        "BLER"
    );
    println!(
        "{:-<26}-{:->4}-{:->4}-{:->5}-+-{:->10}-+-{:->10}-{:->10}-{:->10}-+-{:->8}-{:->6}",
        "", "", "", "", "", "", "", "", "", ""
    );

    let cases: [(&str, usize, usize, f64, &[usize]); 5] = [
        ("BG2 K=640,  N=1280, R=1/2", 640, 1280, 2.5, &[1, 8, 32]),
        ("BG1 K=4096, N=8192, R=1/2", 4096, 8192, 2.0, &[1, 8, 32]),
        (
            "BG1 K=8448, N=9504, R=8/9",
            8448,
            9504,
            5.2,
            &[1, 4, 8, 16, 32],
        ),
        (
            "BG1 K=8448, N=16896,R=1/2",
            8448,
            16896,
            2.0,
            &[1, 4, 8, 16, 32],
        ),
        (
            "BG1 K=8448, N=25344,R=1/3",
            8448,
            25344,
            1.5,
            &[1, 4, 8, 16, 32],
        ),
    ];

    let mut rng = Rng::new(0x5A10_0A10_5107_2026);
    for (label, k, n_tx, ebno_db, cb_list) in cases {
        let code = NrLdpcCode::new(k, n_tx, NrBaseGraph::Auto);
        let proto = code.qc_proto();
        let max_cbs = *cb_list.iter().max().unwrap_or(&32);

        let mut uniq_info = Vec::with_capacity(max_cbs);
        let mut uniq_tx = Vec::with_capacity(max_cbs);
        for _ in 0..max_cbs {
            let info: Vec<u8> = (0..k).map(|_| (rng.next_u64() & 1) as u8).collect();
            let tx = code.encode_tx(&info);
            uniq_info.push(info);
            uniq_tx.push(tx);
        }

        let rate = k as f64 / n_tx as f64;
        let sigma2 = 1.0 / (2.0 * rate * 10.0_f64.powf(ebno_db / 10.0));
        let sigma = sigma2.sqrt();
        let inv_llr_scale = 4.0_f32;
        let llr_scale = 1.0 / inv_llr_scale;

        let mut all_llrs_i8 = vec![0_i8; max_cbs * n_tx];
        for (cw, tx) in uniq_tx.iter().enumerate().take(max_cbs) {
            let base = cw * n_tx;
            for i in 0..n_tx {
                let x = if tx[i] != 0 { 1.0 } else { -1.0 };
                let y = x + sigma * rng.normal();
                let l = (2.0 * y / sigma2) as f32;
                all_llrs_i8[base + i] = (l * inv_llr_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        for &num_cw in cb_list {
            let llrs_slice = &all_llrs_i8[..num_cw * n_tx];
            // Warm up un-timed real-time slot path (compiles JIT pipeline + boosts GPU clock)
            let mut last_slot_res = None;
            for _ in 0..5 {
                last_slot_res = Some(engine.decode_nr_ldpc_i8_packed(
                    &proto,
                    llrs_slice,
                    llr_scale,
                    num_cw,
                    max_iters,
                    norm_factor,
                    false,
                )?);
            }
            let res_slot = last_slot_res.expect("warmup produced result");

            // Verify bit-exact packed output from the actual low-latency slot path
            let words_per_cw = res_slot.words_per_cw;
            let mut errs = 0usize;
            for cw in 0..num_cw {
                let info = &uniq_info[cw];
                let mut ok = true;
                for (b_idx, &exp) in info.iter().enumerate() {
                    let word = res_slot.packed_bits[cw * words_per_cw + (b_idx / 32)];
                    let got = ((word >> (b_idx % 32)) & 1) as u8;
                    if got != exp {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    errs += 1;
                }
            }
            let bler_pct = (errs as f64 / num_cw as f64) * 100.0;

            // Measure 50 consecutive single-slot real-time calls (end-to-end host wall)
            let n_runs = 50usize;
            let mut wall_us = Vec::with_capacity(n_runs);
            for _ in 0..n_runs {
                let t0 = std::time::Instant::now();
                let _ = engine.decode_nr_ldpc_i8_packed(
                    &proto,
                    llrs_slice,
                    llr_scale,
                    num_cw,
                    max_iters,
                    norm_factor,
                    false,
                )?;
                wall_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            wall_us.sort_by(|a, b| a.total_cmp(b));
            let p50 = wall_us[n_runs / 2];
            let p95 = wall_us[(n_runs * 95) / 100];
            let p99 = wall_us[(n_runs * 99) / 100];
            let wall_coded_gbps = ((num_cw * n_tx) as f64) / (p50 * 1e3);

            // Measure pure GPU kernel latency with hardware TIMESTAMP_QUERY at steady-state clock
            let res_ts = engine.decode_nr_ldpc_i8_packed(
                &proto,
                llrs_slice,
                llr_scale,
                num_cw,
                max_iters,
                norm_factor,
                true,
            )?;
            let gpu_us = res_ts
                .gpu_kernel_time
                .unwrap_or(res_ts.compute_time)
                .as_secs_f64()
                * 1e6;

            println!(
                "{:<26} {:>4} {:>4} {:>4.1}d | {:>7.1} us | {:>7.1} us {:>7.1} us {:>7.1} us | {:>5.2} Gb {:>5.2}%",
                label, code.z, num_cw, ebno_db, gpu_us, p50, p95, p99, wall_coded_gbps, bler_pct,
            );
        }
    }
    Ok(())
}
