//! JIT compile-time specialized 3GPP TS 38.212 5G NR Layered QC-LDPC WGSL shader generator (v4).
//!
//! Min-maxed for AMD RDNA 4 (Vulkan), Apple Silicon (Metal), NVIDIA (Vulkan), & DX12:
//! - Compile-time unrolled 3GPP BG1 / BG2 protograph (zero `proto_u32` loads, zero edge loops).
//! - Pure-filler columns omitted; shift-0-only parity columns promoted to thread-local VGPRs.
//! - Zero `g_c2v` global VRAM traffic: all C2V states live in hardware VGPRs.
//! - Zero `in_llrs` reads inside the iteration loop (`l_ext` cached in VGPRs, including 4x-`i8`
//!   packed `u32` VGPRs for `Pk2` at `M_b > 26`).
//! - 1-shift dual-codeword sign packing in `Pk2`: `neff_lo |= sg >> j` packs BOTH codewords' signs
//!   into bits `15-j` and `31-j` of ONE `u32`, and `(oeff_lo << j) & 0x80008000u` unpacks BOTH in
//!   2 instructions (eliminates 8 scalar bit-twiddling ops per edge!).
//! - Zero-`f32` packed `vec2<f16>` C2V quantization (`v_pk_fma_f16` + `v_pk_min_f16`).
//! - Unrolled zero-`oc` Iteration 0 for high-rate codes (`M_b <= 12`) + punctured-first `[1,0,2,3]`
//!   core ordering for BG1 high-rate (`M_b <= 9`), enabling single-iteration exit at high SNR!
//! - Direct 1-stage exact syndrome (`M_b <= 12`) + skip-iter-0/1 `po_par` filter (`M_b > 12`).
//! - Hardware `subgroupOr` early-exit + `subgroupBallot` zero-loop 32-bit output bit packing.

use std::fmt::Write as _;

use crate::nr_ldpc::{NrBaseGraph, NrQcProto};
use crate::nr_ldpc_jit_vec2::emit_pk1_par2_vec2_wgsl;

/// Specialization packing width for JIT 5G NR QC-LDPC kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NrQcJitMode {
    /// Single codeword per workgroup using native `f16` (100% all-LDS up to BG1 Z=384).
    Pk1,
    /// Single codeword per workgroup with 2x parallel row lanes (`2 * Z` threads/WG) for minimum
    /// single-slot latency on deep codes, halving VGPRs and splitting degree-19 core rows.
    Pk1Par2,
    /// Single codeword per workgroup with `vec2<f16>` adjacent-lifting packing (`Z` threads/WG,
    /// half the waves of `Pk1Par2`) + split-core + 1-shift `bitcast<u32>` signs.
    Pk1Par2Vec2,
    /// Two codewords per workgroup in lockstep native `vec2<f16>` SIMD + 1-shift `bitcast<u32>` signs.
    Pk2,
}

/// Cache key uniquely identifying a compiled JIT 5G NR QC-LDPC pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NrQcJitKey {
    pub bg: NrBaseGraph,
    pub k: usize,
    pub n_tx: usize,
    pub z: usize,
    pub mode: NrQcJitMode,
    pub is_i8: bool,
    pub use_subgroups: bool,
}

/// Metadata returned alongside generated WGSL source.
#[derive(Debug, Clone)]
pub struct NrQcJitProgram {
    pub wgsl: String,
    pub entry_point: &'static str,
    pub wg_size: u32,
    pub cw_per_wg: u32,
    pub n_spill_cols: usize,
    pub num_barrier_layers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColLoc {
    PureFiller,
    LocalReg,
    Lds(usize),
    Spill(usize),
}

/// Generate a compile-time specialized 5G NR Layered QC-LDPC WGSL shader for `proto`.
pub fn generate_nr_qc_wgsl(
    proto: &NrQcProto,
    mode: NrQcJitMode,
    is_i8: bool,
    use_subgroups: bool,
    max_wg_shared_bytes: usize,
) -> NrQcJitProgram {
    let z = proto.z;
    let k = proto.k;
    let k_ldpc = proto.k_ldpc;
    let k_b = proto.k_b_info;
    let n_core = proto.n_core;
    let m_b = proto.m_b_used;
    let sys_tx = k - 2 * z;
    let n_par_tx = proto.n_tx - sys_tx;
    let half_wg = match mode {
        NrQcJitMode::Pk1Par2Vec2 => (z / 2).next_multiple_of(32) as u32,
        NrQcJitMode::Pk1 | NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk2 => z.next_multiple_of(32) as u32,
    };
    let wg_size = match mode {
        NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2 => half_wg * 2,
        NrQcJitMode::Pk1 | NrQcJitMode::Pk2 => half_wg,
    };
    let exact_wg = match mode {
        NrQcJitMode::Pk1Par2Vec2 => (half_wg as usize) == z / 2,
        _ => (half_wg as usize) == z,
    };
    let cw_per_wg: u32 = match mode {
        NrQcJitMode::Pk1 | NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2 => 1,
        NrQcJitMode::Pk2 => 2,
    };

    let off_edges = m_b + 1;
    let mut rows: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m_b);
    let mut col_deg = vec![0usize; n_core];
    let mut col_all_shift0 = vec![true; n_core];
    for r in 0..m_b {
        let e0 = proto.proto_u32[r] as usize;
        let e1 = proto.proto_u32[r + 1] as usize;
        let mut r_edges = Vec::with_capacity(e1 - e0);
        for e in e0..e1 {
            let packed = proto.proto_u32[off_edges + e];
            let cb = (packed & 0xFF) as usize;
            let sh = (packed >> 8) as usize;
            let is_pure_filler = cb * z >= k && (cb + 1) * z <= k_ldpc;
            if is_pure_filler {
                continue;
            }
            col_deg[cb] += 1;
            if sh != 0 {
                col_all_shift0[cb] = false;
            }
            r_edges.push((cb, sh));
        }
        rows.push(r_edges);
    }

    let elem_bytes = match mode {
        NrQcJitMode::Pk1 | NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2 => 2usize,
        NrQcJitMode::Pk2 => 4usize,
    };
    let split_core = matches!(mode, NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2)
        && m_b >= 4
        && z >= 16
        && rows[..4].iter().all(|e| e.len() >= 8)
        && (n_core * z * 2 + 2 * z * 4 + 512) <= max_wg_shared_bytes;
    let extra_lds_bytes = if split_core { 2 * z * 4 } else { 0 };
    let usable_lds_bytes = max_wg_shared_bytes.saturating_sub(512 + extra_lds_bytes);
    let max_lds_cols = usable_lds_bytes / (z * elem_bytes);

    let mut col_loc = vec![ColLoc::PureFiller; n_core];
    let mut active_cols: Vec<usize> = Vec::new();
    for cb in 0..n_core {
        let is_pure_filler = cb * z >= k && (cb + 1) * z <= k_ldpc;
        if is_pure_filler {
            col_loc[cb] = ColLoc::PureFiller;
        } else if !matches!(mode, NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2)
            && cb >= k_b
            && col_deg[cb] > 0
            && col_all_shift0[cb]
        {
            col_loc[cb] = ColLoc::LocalReg;
        } else {
            active_cols.push(cb);
        }
    }

    let mut n_lds_cols = 0usize;
    let mut n_spill_cols = 0usize;
    if active_cols.len() <= max_lds_cols {
        for cb in active_cols {
            col_loc[cb] = ColLoc::Lds(n_lds_cols);
            n_lds_cols += 1;
        }
    } else {
        let mut by_heat = active_cols.clone();
        by_heat.sort_by(|&a, &b| {
            col_deg[b]
                .cmp(&col_deg[a])
                .then_with(|| (a < k_b).cmp(&(b < k_b)).reverse())
                .then_with(|| a.cmp(&b))
        });
        let mut in_lds = vec![false; n_core];
        for &cb in by_heat.iter().take(max_lds_cols) {
            in_lds[cb] = true;
        }
        for cb in active_cols {
            if in_lds[cb] {
                col_loc[cb] = ColLoc::Lds(n_lds_cols);
                n_lds_cols += 1;
            } else {
                col_loc[cb] = ColLoc::Spill(n_spill_cols);
                n_spill_cols += 1;
            }
        }
    }

    // Core row ordering + greedy graph coloring of extension rows 4..m_b:
    // - For high-rate BG1 (`m_b <= 9`), running row 1 ([0] only) before row 0 ([0,1]) immediately
    //   recovers both punctured systematic columns on iteration 0 so clean blocks exit in 1 iter.
    // - For deeper BG1 (`m_b >= 11`) and BG2 (`m_b >= 10`) codes, running single-punctured
    //   low-degree extension rows FIRST (sorted by degree ascending, colored into column-disjoint
    //   pairs), then remaining extension rows, then core rows `[1, 2, 0, 3]` (BG1) / `[0..4]` (BG2)
    //   recovers punctured columns 0 & 1 with strong low-degree messages before high-degree core
    //   rows execute, cutting convergence by ~1.0 - 1.3 iterations with zero extra barriers.
    let core_rows = m_b.min(4);
    let mut layers: Vec<Vec<usize>> = Vec::new();
    let color_rows = |order: Vec<usize>, out: &mut Vec<Vec<usize>>| {
        let mut ext_layers: Vec<(u32, Vec<usize>)> = Vec::new();
        for r in order {
            let mut mask = 0u32;
            for &(cb, _) in &rows[r] {
                mask |= 1u32 << cb;
            }
            if let Some(layer) = ext_layers.iter_mut().find(|(m, _)| (*m & mask) == 0) {
                layer.0 |= mask;
                layer.1.push(r);
            } else {
                ext_layers.push((mask, vec![r]));
            }
        }
        for (_, grp) in ext_layers {
            out.push(grp);
        }
    };

    let use_sp_first =
        (proto.bg == NrBaseGraph::Bg1 && m_b >= 11) || (proto.bg == NrBaseGraph::Bg2 && m_b >= 10);

    if use_sp_first {
        let mut sp_rows: Vec<usize> = Vec::new();
        let mut dp_rows: Vec<usize> = Vec::new();
        for (r, row) in rows.iter().enumerate().take(m_b).skip(core_rows) {
            let has0 = row.iter().any(|&(cb, _)| cb == 0);
            let has1 = row.iter().any(|&(cb, _)| cb == 1);
            if has0 ^ has1 {
                sp_rows.push(r);
            } else {
                dp_rows.push(r);
            }
        }
        let sort_key = |&r: &usize| {
            let touches_spill = n_spill_cols > 0
                && rows[r]
                    .iter()
                    .any(|&(cb, _)| matches!(col_loc[cb], ColLoc::Spill(_)));
            (!touches_spill, rows[r].len(), r)
        };
        sp_rows.sort_by_key(sort_key);
        dp_rows.sort_by_key(sort_key);
        color_rows(sp_rows, &mut layers);
        color_rows(dp_rows, &mut layers);
        if proto.bg == NrBaseGraph::Bg1 && core_rows == 4 {
            layers.push(vec![3]);
            layers.push(vec![1]);
            layers.push(vec![2]);
            layers.push(vec![0]);
        } else {
            for r in 0..core_rows {
                layers.push(vec![r]);
            }
        }
    } else {
        if proto.bg == NrBaseGraph::Bg1 && (4..=9).contains(&m_b) {
            layers.push(vec![1]);
            layers.push(vec![0]);
            layers.push(vec![2]);
            layers.push(vec![3]);
        } else {
            for r in 0..core_rows {
                layers.push(vec![r]);
            }
        }
        let mut ext_order: Vec<usize> = (core_rows..m_b).collect();
        if n_spill_cols > 0 {
            ext_order.sort_by_key(|&r| {
                let touches = rows[r]
                    .iter()
                    .any(|&(cb, _)| matches!(col_loc[cb], ColLoc::Spill(_)));
                (!touches, r)
            });
        }
        color_rows(ext_order, &mut layers);
    }

    let layer_touches_spill: Vec<bool> = layers
        .iter()
        .map(|grp| {
            grp.iter().any(|&r| {
                rows[r]
                    .iter()
                    .any(|&(cb, _)| matches!(col_loc[cb], ColLoc::Spill(_)))
            })
        })
        .collect();

    let compress_ext = match mode {
        NrQcJitMode::Pk1 => m_b > 26,
        NrQcJitMode::Pk1Par2 | NrQcJitMode::Pk1Par2Vec2 => false, // balanced across 2 lanes -> <= 21 ext rows per lane
        NrQcJitMode::Pk2 => m_b > 24,
    };
    let direct_syn = m_b <= 12;
    // In 3GPP TS 38.212 BG1/BG2, H = [[H_core, 0], [H_ext, I]]: the degree-1 extension parity
    // columns impose no independent constraint on the systematic bits beyond H_core * x_core = 0.
    // Under sp-first scheduling core rows run last, so checking only H_core (4*Z >= 64 independent
    // parity checks) avoids stale ext_h rejections and eliminates 1.0 - 1.25 wasted iterations
    // plus all extension-row hext/syndrome ALU & VGPRs with zero BLER change.
    let core_only_syn = use_sp_first && z >= 16 && core_rows == 4;
    let num_barrier_layers = layers.len();

    let wgsl = match mode {
        NrQcJitMode::Pk1 => emit_pk1_wgsl(
            proto,
            &rows,
            &col_loc,
            n_lds_cols,
            n_spill_cols,
            &layers,
            &layer_touches_spill,
            wg_size,
            exact_wg,
            is_i8,
            use_subgroups,
            compress_ext,
            direct_syn,
            core_only_syn,
            sys_tx,
            n_par_tx,
        ),
        NrQcJitMode::Pk1Par2 => emit_pk1_par2_wgsl(
            proto,
            &rows,
            &col_loc,
            n_lds_cols,
            n_spill_cols,
            &layers,
            &layer_touches_spill,
            half_wg,
            exact_wg,
            is_i8,
            use_subgroups,
            compress_ext,
            direct_syn,
            core_only_syn,
            split_core,
            sys_tx,
            n_par_tx,
        ),
        NrQcJitMode::Pk1Par2Vec2 => emit_pk1_par2_vec2_wgsl(
            proto,
            &rows,
            &col_loc,
            n_lds_cols,
            n_spill_cols,
            &layers,
            &layer_touches_spill,
            half_wg,
            exact_wg,
            is_i8,
            use_subgroups,
            compress_ext,
            direct_syn,
            core_only_syn,
            split_core,
            sys_tx,
            n_par_tx,
        ),
        NrQcJitMode::Pk2 => emit_pk2_wgsl(
            proto,
            &rows,
            &col_loc,
            n_lds_cols,
            n_spill_cols,
            &layers,
            &layer_touches_spill,
            wg_size,
            exact_wg,
            is_i8,
            use_subgroups,
            compress_ext,
            direct_syn,
            core_only_syn,
            sys_tx,
            n_par_tx,
        ),
    };

    NrQcJitProgram {
        wgsl,
        entry_point: match mode {
            NrQcJitMode::Pk1 => "ldpc_qc_jit_pk1",
            NrQcJitMode::Pk1Par2 => "ldpc_qc_jit_pk1_par2",
            NrQcJitMode::Pk1Par2Vec2 => "ldpc_qc_jit_pk1_par2_v2",
            NrQcJitMode::Pk2 => "ldpc_qc_jit_pk2",
        },
        wg_size,
        cw_per_wg,
        n_spill_cols,
        num_barrier_layers,
    }
}

pub(crate) fn emit_header(s: &mut String, is_i8: bool, n_tx: usize) {
    writeln!(
        s,
        r#"enable f16;

struct NrQcParams {{
    z: u32,
    k: u32,
    k_ldpc: u32,
    n_tx: u32,
    n_core: u32,
    m_b: u32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    llr_scale: f32,
    input_mode: u32,
    words_per_cw: u32,
    off_col_ptr: u32,
    off_col_edges: u32,
    _pad0: u32,
    _pad1: u32,
}}

@group(0) @binding(0) var<uniform> params: NrQcParams;
@group(0) @binding(1) var<storage, read> in_llrs: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_conv: array<u32>;
"#
    )
    .unwrap();

    if is_i8 {
        writeln!(
            s,
            r#"fn load_llr_s(cw: u32, off: u32, neg_sc: f16) -> f16 {{
    let idx = cw * {n_tx}u + off;
    let w = in_llrs[idx >> 2u];
    let sb = extractBits(bitcast<i32>(w), (idx & 3u) * 8u, 8u);
    return clamp(f16(sb) * neg_sc, -25.0h, 25.0h) + 0.0h;
}}
fn load_i8_raw(cw: u32, off: u32) -> u32 {{
    let idx = cw * {n_tx}u + off;
    return (in_llrs[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}}"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"fn load_llr_s(cw: u32, off: u32, _neg_sc: f16) -> f16 {{
    let idx = cw * {n_tx}u + off;
    return clamp(-f16(bitcast<f32>(in_llrs[idx])), -25.0h, 25.0h) + 0.0h;
}}"#
        )
        .unwrap();
    }
}

pub(crate) fn partial_filler_cut(cb: usize, z: usize, k: usize, k_ldpc: usize) -> Option<usize> {
    if cb * z < k && (cb + 1) * z > k && cb * z < k_ldpc {
        Some(k - cb * z)
    } else {
        None
    }
}

fn emit_idx_expr(sh: usize, z: usize) -> String {
    if sh == 0 {
        "t".to_string()
    } else {
        format!("select(t + {sh}u, t - {}u, t >= {}u)", z - sh, z - sh)
    }
}

fn fast_load_expr_s(cw_expr: &str, base_off: usize, is_i8: bool, fast_i8: bool) -> String {
    if is_i8 && fast_i8 && base_off.is_multiple_of(4) {
        let w_off = base_off / 4;
        format!(
            "clamp(f16(extractBits(bitcast<i32>(in_llrs[base_w_{cw_expr} + {w_off}u]), byte_sh, 8u)) * neg_sc, -25.0h, 25.0h) + 0.0h"
        )
    } else {
        format!("load_llr_s({cw_expr}, {base_off}u + t, neg_sc)")
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_pk1_wgsl(
    proto: &NrQcProto,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    n_lds_cols: usize,
    n_spill_cols: usize,
    layers: &[Vec<usize>],
    layer_touches_spill: &[bool],
    wg_size: u32,
    exact_wg: bool,
    is_i8: bool,
    use_subgroups: bool,
    compress_ext: bool,
    direct_syn: bool,
    core_only_syn: bool,
    sys_tx: usize,
    n_par_tx: usize,
) -> String {
    let z = proto.z;
    let k = proto.k;
    let k_ldpc = proto.k_ldpc;
    let k_b = proto.k_b_info;
    let n_core = proto.n_core;
    let m_b = proto.m_b_used;
    let lds_cap = (n_lds_cols * z).max(1);
    let words_per_cw = k.div_ceil(32);
    let fast_i8 = is_i8 && proto.n_tx.is_multiple_of(4) && z.is_multiple_of(4);
    let use_ballot_out = use_subgroups
        && n_spill_cols == 0
        && exact_wg
        && z.is_multiple_of(64)
        && k.is_multiple_of(z);
    let unroll_it0 = direct_syn;

    let mut s = String::with_capacity(16 * 1024);
    emit_header(&mut s, is_i8, proto.n_tx);
    if n_spill_cols > 0 {
        writeln!(
            s,
            "@group(0) @binding(4) var<storage, read_write> g_spill: array<f16>;"
        )
        .unwrap();
    }
    let sg_builtins = if use_subgroups {
        if use_ballot_out {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,"
        } else {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,"
        }
    } else {
        ""
    };
    writeln!(
        s,
        r#"
var<workgroup> s_post: array<f16, {lds_cap}u>;
var<workgroup> s_flags: atomic<u32>;
var<workgroup> s_ctrl: u32;

@compute @workgroup_size({wg_size}u)
fn ldpc_qc_jit_pk1(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let cw = wg_id.x;
    let t = lid.x;
    let valid = cw < params.num_codewords;
    let is_act = valid{act_guard};
    let alpha_h = f16(params.norm_factor);
    let cap_h = min(alpha_h * 25.0h, 25.0h);
    let neg_sc = f16(-params.llr_scale);
"#,
        act_guard = if exact_wg {
            "".to_string()
        } else {
            format!(" && t < {z}u")
        },
    )
    .unwrap();

    if fast_i8 {
        writeln!(
            s,
            "    let base_w_cw = cw * {}u + (t >> 2u);\n    let byte_sh = (t & 3u) * 8u;",
            proto.n_tx / 4
        )
        .unwrap();
    }
    if compress_ext {
        writeln!(s, "    let alpha_q8_h = f16(params.norm_factor * 8.0);").unwrap();
    }
    if n_spill_cols > 0 {
        writeln!(s, "    let spill_base = cw * {}u;", n_spill_cols * z).unwrap();
    }

    for (cb, &loc) in col_loc.iter().enumerate() {
        if loc == ColLoc::LocalReg {
            writeln!(s, "    var reg_c{cb}: f16 = 0.0h;").unwrap();
        }
    }

    let core_rows = m_b.min(4);
    for r in 0..core_rows {
        writeln!(s, "    var c_m_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
        writeln!(s, "    var c_s_{r}: u32 = 0u;").unwrap();
    }
    let ext_count = m_b.saturating_sub(4);
    let ext_pairs = ext_count.div_ceil(2);
    if compress_ext {
        for slot in 0..ext_count {
            writeln!(s, "    var c_w_e{slot}: u32 = 0u;").unwrap();
        }
    } else {
        for slot in 0..ext_count {
            writeln!(s, "    var c_m_e{slot} = vec2<f16>(0.0h, 0.0h);").unwrap();
        }
        for p in 0..ext_pairs {
            writeln!(s, "    var c_sp_{p}: u32 = 0u;").unwrap();
        }
    }
    for p in 0..ext_pairs {
        writeln!(s, "    var lext_p{p} = vec2<f16>(0.0h, 0.0h);").unwrap();
    }

    // 1. Load initial channel LLRs.
    writeln!(s, "    if (is_act) {{").unwrap();
    for (cb, &loc) in col_loc.iter().enumerate().take(n_core) {
        if loc == ColLoc::PureFiller {
            continue;
        }
        let val_expr = if cb < 2 {
            "0.0h".to_string()
        } else if cb < k_b {
            let base_off = (cb - 2) * z;
            let ld = fast_load_expr_s("cw", base_off, is_i8, fast_i8);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                format!("select(64.0h, {ld}, t < {cut}u)")
            } else {
                ld
            }
        } else {
            let par_off = (cb - k_b) * z;
            if par_off + z <= n_par_tx {
                fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8)
            } else if par_off >= n_par_tx {
                "0.0h".to_string()
            } else {
                let lim = n_par_tx - par_off;
                let ld = fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8);
                format!("select(0.0h, {ld}, t < {lim}u)")
            }
        };
        match loc {
            ColLoc::PureFiller => {}
            ColLoc::LocalReg => writeln!(s, "        reg_c{cb} = {val_expr};").unwrap(),
            ColLoc::Lds(slot) => {
                writeln!(s, "        s_post[{}u + t] = {val_expr};", slot * z).unwrap()
            }
            ColLoc::Spill(slot) => writeln!(
                s,
                "        g_spill[spill_base + {}u + t] = {val_expr};",
                slot * z
            )
            .unwrap(),
        }
    }
    for p in 0..ext_pairs {
        let r0 = 4 + 2 * p;
        let r1 = r0 + 1;
        let expr0 = ext_llr_expr_pk1(r0, z, sys_tx, n_par_tx, is_i8, fast_i8);
        let expr1 = if r1 < m_b {
            ext_llr_expr_pk1(r1, z, sys_tx, n_par_tx, is_i8, fast_i8)
        } else {
            "0.0h".to_string()
        };
        writeln!(s, "        lext_p{p} = vec2<f16>({expr0}, {expr1});").unwrap();
    }
    writeln!(s, "    }}").unwrap();

    writeln!(
        s,
        r#"    if (t == 0u) {{
        atomicStore(&s_flags, 0u);
        s_ctrl = select(1u, 0u, valid && params.max_iters > 0u);
    }}"#
    )
    .unwrap();
    if n_spill_cols > 0 {
        writeln!(s, "    storageBarrier();").unwrap();
    }
    writeln!(
        s,
        r#"    var converged = 0u;
    if (workgroupUniformLoad(&s_ctrl) == 0u) {{"#
    )
    .unwrap();

    // Unrolled zero-`oc` Iteration 0 for high-rate codes (`M_b <= 12`).
    let syn_rows_direct: &[Vec<(usize, usize)>] = if core_only_syn { &rows[..4] } else { rows };
    let syn_rows_verify: &[Vec<(usize, usize)>] = if core_only_syn {
        if proto.bg == NrBaseGraph::Bg1 {
            &rows[1..4]
        } else {
            &rows[..3]
        }
    } else {
        rows
    };
    if unroll_it0 {
        if !core_only_syn {
            writeln!(s, "        var ext_h_lo = 0u;\n        var ext_h_hi = 0u;").unwrap();
        }
        for (li, grp) in layers.iter().enumerate() {
            writeln!(s, "        if (is_act) {{").unwrap();
            for &r in grp {
                emit_row_pk1(
                    &mut s,
                    r,
                    r.saturating_sub(4),
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    r >= 4 && compress_ext,
                    true,
                    false,
                    !core_only_syn,
                    true,
                );
            }
            writeln!(s, "        }}").unwrap();
            if layer_touches_spill[li] {
                writeln!(s, "        storageBarrier();").unwrap();
            }
            writeln!(s, "        workgroupBarrier();").unwrap();
        }
        emit_direct_syn_check_pk1(
            &mut s,
            syn_rows_direct,
            col_loc,
            z,
            k,
            k_ldpc,
            use_subgroups,
            "        ",
        );
        writeln!(
            s,
            r#"        if (workgroupUniformLoad(&s_ctrl) != 0u) {{
            converged = 1u;
        }} else {{
        for (var it: u32 = 1u; it < params.max_iters; it = it + 1u) {{"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {{"
        )
        .unwrap();
    }

    if !core_only_syn {
        writeln!(
            s,
            "            var ext_h_lo = 0u;\n            var ext_h_hi = 0u;"
        )
        .unwrap();
    }
    if !direct_syn {
        writeln!(s, "            var local_err = 0u;").unwrap();
    }

    for (li, grp) in layers.iter().enumerate() {
        let is_last_layer = li + 1 == layers.len();
        let track_err = !direct_syn && (!core_only_syn || is_last_layer);
        writeln!(s, "            if (is_act) {{").unwrap();
        for &r in grp {
            emit_row_pk1(
                &mut s,
                r,
                r.saturating_sub(4),
                &rows[r],
                col_loc,
                z,
                k,
                k_ldpc,
                r >= 4 && compress_ext,
                unroll_it0,
                track_err,
                !core_only_syn,
                false,
            );
        }
        writeln!(s, "            }}").unwrap();

        if !is_last_layer || direct_syn {
            if layer_touches_spill[li] {
                writeln!(s, "            storageBarrier();").unwrap();
            }
            writeln!(s, "            workgroupBarrier();").unwrap();
        }
    }

    if direct_syn {
        emit_direct_syn_check_pk1(
            &mut s,
            syn_rows_direct,
            col_loc,
            z,
            k,
            k_ldpc,
            use_subgroups,
            "            ",
        );
        writeln!(
            s,
            r#"            if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                converged = 1u;
                break;
            }}"#
        )
        .unwrap();
    } else {
        writeln!(s, "            if (it >= 1u || params.max_iters <= 1u) {{").unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                let wf = subgroupOr(local_err);
                if (sg_lid == 0u && wf != 0u) {{
                    atomicOr(&s_flags, 1u);
                }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                if (local_err != 0u) {{
                    atomicOr(&s_flags, 1u);
                }}"#
            )
            .unwrap();
        }
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(
            s,
            r#"                workgroupBarrier();
                if (t == 0u) {{
                    let fl = atomicLoad(&s_flags);
                    atomicStore(&s_flags, 0u);
                    s_ctrl = select(0u, 1u, fl == 0u);
                }}
                if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                    var syn = 0u;
                    if (is_act) {{"#
        )
        .unwrap();
        emit_inline_syn_pk1(
            &mut s,
            syn_rows_verify,
            col_loc,
            z,
            k,
            k_ldpc,
            "                        ",
        );
        writeln!(s, "                    }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                    let ws = subgroupOr(syn);
                    if (sg_lid == 0u && ws != 0u) {{
                        atomicOr(&s_flags, 1u);
                    }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                    if (syn != 0u) {{
                        atomicOr(&s_flags, 1u);
                    }}"#
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"                    workgroupBarrier();
                    if (t == 0u) {{
                        let sf = atomicLoad(&s_flags);
                        atomicStore(&s_flags, 0u);
                        s_ctrl = select(0u, 1u, sf == 0u);
                    }}
                    if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                        converged = 1u;
                        break;
                    }}
                }}
            }} else {{"#
        )
        .unwrap();
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(s, "                workgroupBarrier();\n            }}").unwrap();
    }

    writeln!(s, "        }}").unwrap();
    if unroll_it0 {
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();

    // 4. Write 32-bit packed output bits.
    if use_ballot_out {
        let sys_cols = k / z;
        let words_per_col = z / 32;
        writeln!(
            s,
            r#"    let base = cw * {words_per_cw}u;
    let w_lane = t >> 5u;
    for (var cb: u32 = 0u; cb < {sys_cols}u; cb = cb + 1u) {{
        let b = subgroupBallot(s_post[cb * {z}u + t] < 0.0h);
        if (valid && sg_lid == 0u) {{
            let w = cb * {words_per_col}u + w_lane;
            out_bits[base + w] = b.x;
            if (sg_size == 64u) {{
                out_bits[base + w + 1u] = b.y;
            }}
        }}
    }}
    if (valid && t == 0u) {{
        out_conv[cw] = converged;
    }}
}}"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"    if (valid) {{
        let base = cw * {words_per_cw}u;
        var w = t;
        loop {{
            if (w >= {words_per_cw}u) {{ break; }}
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, {k}u);
            var word = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {{"#
        )
        .unwrap();
        if n_spill_cols == 0 {
            writeln!(
                s,
                r#"                if (s_post[v] < 0.0h) {{
                    word = word | (1u << (v - bit0));
                }}"#
            )
            .unwrap();
        } else {
            emit_sys_bit_check_pk1(&mut s, col_loc, k_b, z);
        }
        writeln!(
            s,
            r#"            }}
            out_bits[base + w] = word;
            w = w + {wg_size}u;
        }}
        if (t == 0u) {{
            out_conv[cw] = converged;
        }}
    }}
}}"#
        )
        .unwrap();
    }

    s
}

#[allow(clippy::too_many_arguments)]
fn emit_pk1_par2_wgsl(
    proto: &NrQcProto,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    n_lds_cols: usize,
    n_spill_cols: usize,
    layers: &[Vec<usize>],
    layer_touches_spill: &[bool],
    half_wg: u32,
    exact_wg: bool,
    is_i8: bool,
    use_subgroups: bool,
    compress_ext: bool,
    direct_syn: bool,
    core_only_syn: bool,
    split_core: bool,
    sys_tx: usize,
    n_par_tx: usize,
) -> String {
    let z = proto.z;
    let k = proto.k;
    let k_ldpc = proto.k_ldpc;
    let k_b = proto.k_b_info;
    let n_core = proto.n_core;
    let m_b = proto.m_b_used;
    let wg_size = half_wg * 2;
    let lds_cap = (n_lds_cols * z).max(1);
    let words_per_cw = k.div_ceil(32);
    let fast_i8 = is_i8 && proto.n_tx.is_multiple_of(4) && z.is_multiple_of(4);
    let use_ballot_out = use_subgroups
        && n_spill_cols == 0
        && exact_wg
        && z.is_multiple_of(64)
        && k.is_multiple_of(z);
    let unroll_it0 = direct_syn;

    // Assign every row statically to lane 0 or lane 1 so paired column-disjoint rows run
    // simultaneously in parallel AND singleton extension rows are load-balanced across both
    // halves (keeping <= 21 extension VGPR slots per half even for BG1 M_b = 46!).
    let mut owner = vec![0usize; m_b];
    let mut slot_of = vec![0usize; m_b];
    let mut ext_rows_by_half: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut all_rows_by_half: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for grp in layers {
        if grp.len() == 1 {
            let r = grp[0];
            let h = if r < 4 || ext_rows_by_half[0].len() <= ext_rows_by_half[1].len() {
                0
            } else {
                1
            };
            owner[r] = h;
            if r >= 4 {
                slot_of[r] = ext_rows_by_half[h].len();
                ext_rows_by_half[h].push(r);
            }
            all_rows_by_half[h].push(r);
        } else {
            for (pos, &r) in grp.iter().enumerate() {
                let h = if r < 4 { 0 } else { pos & 1 };
                owner[r] = h;
                if r >= 4 {
                    slot_of[r] = ext_rows_by_half[h].len();
                    ext_rows_by_half[h].push(r);
                }
                all_rows_by_half[h].push(r);
            }
        }
    }
    let max_ext_slots = ext_rows_by_half[0].len().max(ext_rows_by_half[1].len());
    let ext_pairs = max_ext_slots.div_ceil(2);

    let mut s = String::with_capacity(16 * 1024);
    emit_header(&mut s, is_i8, proto.n_tx);
    if n_spill_cols > 0 {
        writeln!(
            s,
            "@group(0) @binding(4) var<storage, read_write> g_spill: array<f16>;"
        )
        .unwrap();
    }
    let sg_builtins = if use_subgroups {
        if use_ballot_out {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,"
        } else {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,"
        }
    } else {
        ""
    };
    writeln!(
        s,
        r#"
var<workgroup> s_post: array<f16, {lds_cap}u>;{split_cr_decl}
var<workgroup> s_flags: atomic<u32>;
var<workgroup> s_ctrl: u32;

@compute @workgroup_size({wg_size}u)
fn ldpc_qc_jit_pk1_par2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let cw = wg_id.x;
    let half = u32(lid.x >= {half_wg}u);
    let t = lid.x - half * {half_wg}u;
    let valid = cw < params.num_codewords;
    let is_act = valid{act_guard};
    let alpha_h = f16(params.norm_factor);
    let cap_h = min(alpha_h * 25.0h, 25.0h);
    let neg_sc = f16(-params.llr_scale);
"#,
        split_cr_decl = if split_core {
            format!("\nvar<workgroup> s_cr: array<u32, {}u>;", 2 * z)
        } else {
            String::new()
        },
        act_guard = if exact_wg {
            "".to_string()
        } else {
            format!(" && t < {z}u")
        },
    )
    .unwrap();

    if fast_i8 {
        writeln!(
            s,
            "    let base_w_cw = cw * {}u + (t >> 2u);\n    let byte_sh = (t & 3u) * 8u;",
            proto.n_tx / 4
        )
        .unwrap();
    }
    if compress_ext {
        writeln!(s, "    let alpha_q8_h = f16(params.norm_factor * 8.0);").unwrap();
    }
    if n_spill_cols > 0 {
        writeln!(s, "    let spill_base = cw * {}u;", n_spill_cols * z).unwrap();
    }

    let core_rows = m_b.min(4);
    for r in 0..core_rows {
        writeln!(s, "    var c_m_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
        if !split_core {
            writeln!(s, "    var c_s_{r}: u32 = 0u;").unwrap();
        }
    }
    if split_core {
        writeln!(s, "    var c_sc_0: u32 = 0u;\n    var c_sc_1: u32 = 0u;").unwrap();
    }
    if compress_ext {
        for slot in 0..max_ext_slots {
            writeln!(s, "    var c_w_e{slot}: u32 = 0u;").unwrap();
        }
    } else {
        for slot in 0..max_ext_slots {
            writeln!(s, "    var c_m_e{slot} = vec2<f16>(0.0h, 0.0h);").unwrap();
        }
        for p in 0..ext_pairs {
            writeln!(s, "    var c_sp_{p}: u32 = 0u;").unwrap();
        }
    }
    for p in 0..ext_pairs {
        writeln!(s, "    var lext_p{p} = vec2<f16>(0.0h, 0.0h);").unwrap();
    }

    // 1. 2x-parallel initial channel LLR load (half 0 loads even active cols & its own ext rows;
    //    half 1 loads odd active cols & its own ext rows).
    let active_load_cols: Vec<usize> = (0..n_core)
        .filter(|&cb| col_loc[cb] != ColLoc::PureFiller)
        .collect();
    writeln!(s, "    if (is_act) {{").unwrap();
    for (h, h_ext) in ext_rows_by_half.iter().enumerate() {
        if h == 0 {
            writeln!(s, "        if (half == 0u) {{").unwrap();
        } else {
            writeln!(s, "        }} else {{").unwrap();
        }
        for (idx_a, &cb) in active_load_cols.iter().enumerate() {
            if (idx_a & 1) != h {
                continue;
            }
            let val_expr = if cb < 2 {
                "0.0h".to_string()
            } else if cb < k_b {
                let base_off = (cb - 2) * z;
                let ld = fast_load_expr_s("cw", base_off, is_i8, fast_i8);
                if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                    format!("select(64.0h, {ld}, t < {cut}u)")
                } else {
                    ld
                }
            } else {
                let par_off = (cb - k_b) * z;
                if par_off + z <= n_par_tx {
                    fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8)
                } else if par_off >= n_par_tx {
                    "0.0h".to_string()
                } else {
                    let lim = n_par_tx - par_off;
                    let ld = fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8);
                    format!("select(0.0h, {ld}, t < {lim}u)")
                }
            };
            match col_loc[cb] {
                ColLoc::PureFiller | ColLoc::LocalReg => {}
                ColLoc::Lds(slot) => {
                    writeln!(s, "            s_post[{}u + t] = {val_expr};", slot * z).unwrap();
                }
                ColLoc::Spill(slot) => {
                    writeln!(
                        s,
                        "            g_spill[spill_base + {}u + t] = {val_expr};",
                        slot * z
                    )
                    .unwrap();
                }
            }
        }
        let h_pairs = h_ext.len().div_ceil(2);
        for p in 0..h_pairs {
            let r0 = h_ext[2 * p];
            let expr0 = ext_llr_expr_pk1(r0, z, sys_tx, n_par_tx, is_i8, fast_i8);
            let expr1 = if 2 * p + 1 < h_ext.len() {
                ext_llr_expr_pk1(h_ext[2 * p + 1], z, sys_tx, n_par_tx, is_i8, fast_i8)
            } else {
                "0.0h".to_string()
            };
            writeln!(s, "            lext_p{p} = vec2<f16>({expr0}, {expr1});").unwrap();
        }
    }
    writeln!(s, "        }}\n    }}").unwrap();

    writeln!(
        s,
        r#"    if (lid.x == 0u) {{
        atomicStore(&s_flags, 0u);
        s_ctrl = select(1u, 0u, valid && params.max_iters > 0u);
    }}"#
    )
    .unwrap();
    if n_spill_cols > 0 {
        writeln!(s, "    storageBarrier();").unwrap();
    }
    writeln!(
        s,
        r#"    var converged = 0u;
    if (workgroupUniformLoad(&s_ctrl) == 0u) {{"#
    )
    .unwrap();

    // For split_core + core_only_syn, skip the 2-step local_err path and directly check the
    // 4 core rows (2 per half) after the final layer's existing barrier -> fewer barriers and
    // zero po_par computation!
    let direct_core_split = split_core && core_only_syn && !direct_syn;

    let emit_layer_par2 = |s: &mut String,
                           grp: &[usize],
                           is_it0: bool,
                           unroll_flag: bool,
                           track_err: bool,
                           ind: &str| {
        if split_core && grp.len() == 1 && grp[0] < 4 {
            emit_split_core_row_pk1_par2(
                s,
                grp[0],
                &rows[grp[0]],
                col_loc,
                z,
                k,
                k_ldpc,
                unroll_flag,
                is_it0,
                ind,
            );
            return;
        }
        let mut h0_rows = Vec::new();
        let mut h1_rows = Vec::new();
        for &r in grp {
            if owner[r] == 0 {
                h0_rows.push(r);
            } else {
                h1_rows.push(r);
            }
        }
        if !h0_rows.is_empty() && !h1_rows.is_empty() {
            writeln!(s, "{ind}if (is_act) {{").unwrap();
            writeln!(s, "{ind}    if (half == 0u) {{").unwrap();
            for r in h0_rows {
                emit_row_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    r >= 4 && compress_ext,
                    unroll_flag,
                    track_err,
                    !core_only_syn,
                    is_it0,
                );
            }
            writeln!(s, "{ind}    }} else {{").unwrap();
            for r in h1_rows {
                emit_row_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    r >= 4 && compress_ext,
                    unroll_flag,
                    track_err,
                    !core_only_syn,
                    is_it0,
                );
            }
            writeln!(s, "{ind}    }}\n{ind}}}").unwrap();
        } else if !h0_rows.is_empty() {
            writeln!(s, "{ind}if (is_act && half == 0u) {{").unwrap();
            for r in h0_rows {
                emit_row_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    r >= 4 && compress_ext,
                    unroll_flag,
                    track_err,
                    !core_only_syn,
                    is_it0,
                );
            }
            writeln!(s, "{ind}}}").unwrap();
        } else {
            writeln!(s, "{ind}if (is_act && half == 1u) {{").unwrap();
            for r in h1_rows {
                emit_row_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    r >= 4 && compress_ext,
                    unroll_flag,
                    track_err,
                    !core_only_syn,
                    is_it0,
                );
            }
            writeln!(s, "{ind}}}").unwrap();
        }
    };

    let emit_syn_par2 = |s: &mut String, ind: &str| {
        if core_only_syn {
            let (h0_core, h1_core): (&[usize], &[usize]) = if direct_syn || direct_core_split {
                (&[0, 1], &[2, 3])
            } else if proto.bg == NrBaseGraph::Bg1 {
                (&[1, 2], &[3])
            } else {
                (&[0, 1], &[2])
            };
            writeln!(s, "{ind}if (half == 0u) {{").unwrap();
            for &r in h0_core {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    0,
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
            writeln!(s, "{ind}}} else {{").unwrap();
            for &r in h1_core {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    0,
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
            writeln!(s, "{ind}}}").unwrap();
            return;
        }
        writeln!(s, "{ind}if (half == 0u) {{").unwrap();
        if split_core {
            for (r, row) in rows.iter().enumerate().take(2) {
                emit_single_row_syn_pk1(s, r, 0, row, col_loc, z, k, k_ldpc, &format!("{ind}    "));
            }
            for &r in &ext_rows_by_half[0] {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
        } else {
            for &r in &all_rows_by_half[0] {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
        }
        writeln!(s, "{ind}}} else {{").unwrap();
        if split_core {
            for (r, row) in rows.iter().enumerate().take(4).skip(2) {
                emit_single_row_syn_pk1(s, r, 0, row, col_loc, z, k, k_ldpc, &format!("{ind}    "));
            }
            for &r in &ext_rows_by_half[1] {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
        } else {
            for &r in &all_rows_by_half[1] {
                emit_single_row_syn_pk1(
                    s,
                    r,
                    slot_of[r],
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    &format!("{ind}    "),
                );
            }
        }
        writeln!(s, "{ind}}}").unwrap();
    };

    if unroll_it0 {
        if !core_only_syn {
            writeln!(s, "        var ext_h_lo = 0u;\n        var ext_h_hi = 0u;").unwrap();
        }
        for (li, grp) in layers.iter().enumerate() {
            emit_layer_par2(&mut s, grp, true, true, false, "        ");
            if layer_touches_spill[li] {
                writeln!(s, "        storageBarrier();").unwrap();
            }
            writeln!(s, "        workgroupBarrier();").unwrap();
        }
        writeln!(s, "        var syn = 0u;\n        if (is_act) {{").unwrap();
        emit_syn_par2(&mut s, "            ");
        writeln!(s, "        }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "        let ws = subgroupOr(syn);\n        if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(s, "        if (syn != 0u) {{ atomicOr(&s_flags, 1u); }}").unwrap();
        }
        writeln!(
            s,
            r#"        workgroupBarrier();
        if (lid.x == 0u) {{
            let sf = atomicLoad(&s_flags);
            atomicStore(&s_flags, 0u);
            s_ctrl = select(0u, 1u, sf == 0u);
        }}
        if (workgroupUniformLoad(&s_ctrl) != 0u) {{
            converged = 1u;
        }} else {{
        for (var it: u32 = 1u; it < params.max_iters; it = it + 1u) {{"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {{"
        )
        .unwrap();
    }

    if !core_only_syn {
        writeln!(
            s,
            "            var ext_h_lo = 0u;\n            var ext_h_hi = 0u;"
        )
        .unwrap();
    }
    if !direct_syn && !direct_core_split {
        writeln!(s, "            var local_err = 0u;").unwrap();
    }

    for (li, grp) in layers.iter().enumerate() {
        let is_last_layer = li + 1 == layers.len();
        let track_err = !direct_syn && !direct_core_split && (!core_only_syn || is_last_layer);
        emit_layer_par2(&mut s, grp, false, unroll_it0, track_err, "            ");
        if !is_last_layer || direct_syn || direct_core_split {
            if layer_touches_spill[li] {
                writeln!(s, "            storageBarrier();").unwrap();
            }
            writeln!(s, "            workgroupBarrier();").unwrap();
        }
    }

    if direct_syn {
        writeln!(s, "            var syn = 0u;\n            if (is_act) {{").unwrap();
        emit_syn_par2(&mut s, "                ");
        writeln!(s, "            }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "            let ws = subgroupOr(syn);\n            if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "            if (syn != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"            workgroupBarrier();
            if (lid.x == 0u) {{
                let sf = atomicLoad(&s_flags);
                atomicStore(&s_flags, 0u);
                s_ctrl = select(0u, 1u, sf == 0u);
            }}
            if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                converged = 1u;
                break;
            }}"#
        )
        .unwrap();
    } else if direct_core_split {
        writeln!(s, "            if (it >= 1u || params.max_iters <= 1u) {{").unwrap();
        writeln!(
            s,
            "                var syn = 0u;\n                if (is_act) {{"
        )
        .unwrap();
        emit_syn_par2(&mut s, "                    ");
        writeln!(s, "                }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "                let ws = subgroupOr(syn);\n                if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "                if (syn != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"                workgroupBarrier();
                if (lid.x == 0u) {{
                    let sf = atomicLoad(&s_flags);
                    atomicStore(&s_flags, 0u);
                    s_ctrl = select(0u, 1u, sf == 0u);
                }}
                if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                    converged = 1u;
                    break;
                }}
            }}"#
        )
        .unwrap();
    } else {
        writeln!(s, "            if (it >= 1u || params.max_iters <= 1u) {{").unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                let wf = subgroupOr(local_err);
                if (sg_lid == 0u && wf != 0u) {{
                    atomicOr(&s_flags, 1u);
                }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                if (local_err != 0u) {{
                    atomicOr(&s_flags, 1u);
                }}"#
            )
            .unwrap();
        }
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(
            s,
            r#"                workgroupBarrier();
                if (lid.x == 0u) {{
                    let fl = atomicLoad(&s_flags);
                    atomicStore(&s_flags, 0u);
                    s_ctrl = select(0u, 1u, fl == 0u);
                }}
                if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                    var syn = 0u;
                    if (is_act) {{"#
        )
        .unwrap();
        emit_syn_par2(&mut s, "                        ");
        writeln!(s, "                    }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                    let ws = subgroupOr(syn);
                    if (sg_lid == 0u && ws != 0u) {{
                        atomicOr(&s_flags, 1u);
                    }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                    if (syn != 0u) {{
                        atomicOr(&s_flags, 1u);
                    }}"#
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"                    workgroupBarrier();
                    if (lid.x == 0u) {{
                        let sf = atomicLoad(&s_flags);
                        atomicStore(&s_flags, 0u);
                        s_ctrl = select(0u, 1u, sf == 0u);
                    }}
                    if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                        converged = 1u;
                        break;
                    }}
                }}
            }} else {{"#
        )
        .unwrap();
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(s, "                workgroupBarrier();\n            }}").unwrap();
    }

    writeln!(s, "        }}").unwrap();
    if unroll_it0 {
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();

    // 4. 2x-parallel 32-bit packed output bit writing.
    if use_ballot_out {
        let sys_cols = k / z;
        let mid_col = sys_cols / 2;
        let words_per_col = z / 32;
        writeln!(
            s,
            r#"    let base = cw * {words_per_cw}u;
    let w_lane = t >> 5u;
    if (half == 0u) {{
        for (var cb: u32 = 0u; cb < {mid_col}u; cb = cb + 1u) {{
            let b = subgroupBallot(s_post[cb * {z}u + t] < 0.0h);
            if (valid && sg_lid == 0u) {{
                let w = cb * {words_per_col}u + w_lane;
                out_bits[base + w] = b.x;
                if (sg_size == 64u) {{
                    out_bits[base + w + 1u] = b.y;
                }}
            }}
        }}
    }} else {{
        for (var cb: u32 = {mid_col}u; cb < {sys_cols}u; cb = cb + 1u) {{
            let b = subgroupBallot(s_post[cb * {z}u + t] < 0.0h);
            if (valid && sg_lid == 0u) {{
                let w = cb * {words_per_col}u + w_lane;
                out_bits[base + w] = b.x;
                if (sg_size == 64u) {{
                    out_bits[base + w + 1u] = b.y;
                }}
            }}
        }}
    }}
    if (valid && lid.x == 0u) {{
        out_conv[cw] = converged;
    }}
}}"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"    if (valid) {{
        let base = cw * {words_per_cw}u;
        var w = lid.x;
        loop {{
            if (w >= {words_per_cw}u) {{ break; }}
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, {k}u);
            var word = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {{"#
        )
        .unwrap();
        if n_spill_cols == 0 {
            writeln!(
                s,
                r#"                if (s_post[v] < 0.0h) {{
                    word = word | (1u << (v - bit0));
                }}"#
            )
            .unwrap();
        } else {
            emit_sys_bit_check_pk1(&mut s, col_loc, k_b, z);
        }
        writeln!(
            s,
            r#"            }}
            out_bits[base + w] = word;
            w = w + {wg_size}u;
        }}
        if (lid.x == 0u) {{
            out_conv[cw] = converged;
        }}
    }}
}}"#
        )
        .unwrap();
    }

    s
}

#[allow(clippy::too_many_arguments)]
fn emit_split_core_row_pk1_par2(
    s: &mut String,
    r: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    _unroll_it0: bool,
    is_it0: bool,
    ind: &str,
) {
    let deg = edges.len();
    let mid = deg.div_ceil(2);
    let h_edges: [&[(usize, usize)]; 2] = [&edges[..mid], &edges[mid..]];
    let p = r / 2;
    let sc_sh = (r & 1) * 16;
    let keep_mask = if (r & 1) == 0 {
        "0xFFFF0000u"
    } else {
        "0x0000FFFFu"
    };

    writeln!(
        s,
        "{ind}{{ // split core row {r} (deg={deg}, split={mid}+{})",
        deg - mid
    )
    .unwrap();
    for j in 0..mid {
        writeln!(s, "{ind}    var v{j}: f16 = 64.0h;").unwrap();
    }
    writeln!(
        s,
        "{ind}    var min1 = 1024.0h;\n{ind}    var min2 = 1024.0h;\n{ind}    var smask = 0u;\n{ind}    var tneg_h = 0u;"
    )
    .unwrap();

    writeln!(s, "{ind}    if (is_act) {{").unwrap();
    if !is_it0 {
        writeln!(
            s,
            "{ind}        let om1 = c_m_{r}.x;\n{ind}        let om2 = c_m_{r}.y;\n{ind}        let oeff = c_sc_{p} >> {sc_sh}u;\n{ind}        let om1i = (oeff >> 10u) & 0xFu;"
        )
        .unwrap();
    }
    for (hi, sub_edges) in h_edges.iter().enumerate() {
        if hi == 0 {
            writeln!(s, "{ind}        if (half == 0u) {{").unwrap();
        } else {
            writeln!(s, "{ind}        }} else {{").unwrap();
        }
        for (j, &(cb, sh)) in sub_edges.iter().enumerate() {
            let mask = 1u32 << j;
            let idx = emit_idx_expr(sh, z);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                let rd = read_post_expr_pk1(cb, col_loc[cb], z, "idx_p");
                if is_it0 {
                    writeln!(
                        s,
                        "{ind}            {{ let idx_p = {idx}; let vj = select(64.0h, {rd}, idx_p < {cut}u); v{j} = vj; smask = smask | select(0u, {mask}u, vj < 0.0h); let aj = abs(vj);"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "{ind}            {{ let idx_p = {idx}; var vj = 64.0h; if (idx_p < {cut}u) {{ let omag = select(om1, om2, om1i == {j}u); let oc = select(omag, -omag, (oeff & {mask}u) != 0u); vj = {rd} - oc; }} v{j} = vj; smask = smask | select(0u, {mask}u, vj < 0.0h); let aj = abs(vj);"
                    )
                    .unwrap();
                }
            } else {
                let rd = read_post_expr_pk1(cb, col_loc[cb], z, &idx);
                if is_it0 {
                    writeln!(
                        s,
                        "{ind}            {{ let vj = {rd}; v{j} = vj; smask = smask | select(0u, {mask}u, vj < 0.0h); let aj = abs(vj);"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "{ind}            {{ let omag = select(om1, om2, om1i == {j}u); let oc = select(omag, -omag, (oeff & {mask}u) != 0u); let vj = {rd} - oc; v{j} = vj; smask = smask | select(0u, {mask}u, vj < 0.0h); let aj = abs(vj);"
                    )
                    .unwrap();
                }
            }
            if j == 0 {
                writeln!(s, "{ind}              min1 = aj; }}").unwrap();
            } else if j == 1 {
                writeln!(
                    s,
                    "{ind}              min2 = max(aj, min1); min1 = min(min1, aj); }}"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "{ind}              min2 = min(min2, max(aj, min1)); min1 = min(min1, aj); }}"
                )
                .unwrap();
            }
        }
    }
    writeln!(
        s,
        "{ind}        }}\n{ind}        tneg_h = countOneBits(smask) & 1u;\n{ind}        s_cr[half * {z}u + t] = bitcast<u32>(vec2<f16>(min1, min2)) | (tneg_h << 15u);\n{ind}    }}\n{ind}    workgroupBarrier();\n{ind}    if (is_act) {{\n{ind}        let o_raw = s_cr[(1u - half) * {z}u + t];\n{ind}        let otneg = (o_raw >> 15u) & 1u;\n{ind}        let om = bitcast<vec2<f16>>(o_raw & 0xFFFF7FFFu);\n{ind}        let g_min1 = min(min1, om.x);\n{ind}        let g_min2 = min(max(min1, om.x), min(min2, om.y));\n{ind}        let tneg = tneg_h ^ otneg;\n{ind}        let eff = select(smask, ~smask, tneg != 0u) & 0x3FFu;\n{ind}        let sc1 = min(alpha_h * g_min1, cap_h);\n{ind}        let sc2 = min(alpha_h * g_min2, cap_h);\n{ind}        c_m_{r} = vec2<f16>(sc1, sc2);\n{ind}        var m1i = 15u;"
    )
    .unwrap();
    for (hi, sub_edges) in h_edges.iter().enumerate() {
        if hi == 0 {
            writeln!(s, "{ind}        if (half == 0u) {{").unwrap();
        } else {
            writeln!(s, "{ind}        }} else {{").unwrap();
        }
        for (j, &(cb, sh)) in sub_edges.iter().enumerate() {
            let mask = 1u32 << j;
            let idx = emit_idx_expr(sh, z);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                let wr = write_post_stmt_pk1(cb, col_loc[cb], z, "idx_w", "po");
                writeln!(
                    s,
                    "{ind}            {{ let idx_w = {idx}; if (idx_w < {cut}u) {{ let vj = v{j}; let is_m1 = abs(vj) == g_min1; m1i = select(m1i, {j}u, is_m1); let nmag = select(sc1, sc2, is_m1); let nc = select(nmag, -nmag, (eff & {mask}u) != 0u); let po = vj + nc; {wr} }} }}"
                )
                .unwrap();
            } else {
                let wr = write_post_stmt_pk1(cb, col_loc[cb], z, &idx, "po");
                writeln!(
                    s,
                    "{ind}            {{ let vj = v{j}; let is_m1 = abs(vj) == g_min1; m1i = select(m1i, {j}u, is_m1); let nmag = select(sc1, sc2, is_m1); let nc = select(nmag, -nmag, (eff & {mask}u) != 0u); let po = vj + nc; {wr} }}"
                )
                .unwrap();
            }
        }
    }
    writeln!(
        s,
        "{ind}        }}\n{ind}        c_sc_{p} = (c_sc_{p} & {keep_mask}) | ((eff | ((m1i & 0xFu) << 10u)) << {sc_sh}u);\n{ind}    }}\n{ind}}}"
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn emit_single_row_syn_pk1(
    s: &mut String,
    r: usize,
    ext_slot: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    indent: &str,
) {
    write!(s, "{indent}{{ var sp = ").unwrap();
    if r >= 4 {
        if ext_slot < 32 {
            write!(s, "((ext_h_lo >> {ext_slot}u) & 1u)").unwrap();
        } else {
            write!(s, "((ext_h_hi >> {}u) & 1u)", ext_slot - 32).unwrap();
        }
    } else {
        write!(s, "0u").unwrap();
    }
    writeln!(s, ";").unwrap();
    for &(cb, sh) in edges {
        let idx = emit_idx_expr(sh, z);
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let rd = read_post_expr_pk1(cb, col_loc[cb], z, "idx_s");
            writeln!(
                s,
                "{indent}  {{ let idx_s = {idx}; if (idx_s < {cut}u) {{ sp = sp ^ u32({rd} < 0.0h); }} }}"
            )
            .unwrap();
        } else {
            let rd = read_post_expr_pk1(cb, col_loc[cb], z, &idx);
            writeln!(s, "{indent}  sp = sp ^ u32({rd} < 0.0h);").unwrap();
        }
    }
    writeln!(s, "{indent}  syn = syn | sp; }}").unwrap();
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_syn_check_pk1(
    s: &mut String,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    use_subgroups: bool,
    ind: &str,
) {
    writeln!(s, "{ind}var syn = 0u;\n{ind}if (is_act) {{").unwrap();
    let inner = format!("{ind}    ");
    emit_inline_syn_pk1(s, rows, col_loc, z, k, k_ldpc, &inner);
    writeln!(s, "{ind}}}").unwrap();
    if use_subgroups {
        writeln!(
            s,
            "{ind}let ws = subgroupOr(syn);\n{ind}if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
        )
        .unwrap();
    } else {
        writeln!(s, "{ind}if (syn != 0u) {{ atomicOr(&s_flags, 1u); }}").unwrap();
    }
    writeln!(
        s,
        "{ind}workgroupBarrier();\n{ind}if (t == 0u) {{\n{ind}    let sf = atomicLoad(&s_flags);\n{ind}    atomicStore(&s_flags, 0u);\n{ind}    s_ctrl = select(0u, 1u, sf == 0u);\n{ind}}}"
    )
    .unwrap();
}

fn emit_inline_syn_pk1(
    s: &mut String,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    indent: &str,
) {
    for (r, edges) in rows.iter().enumerate() {
        write!(s, "{indent}{{ var sp = ").unwrap();
        if r >= 4 {
            let eb = r - 4;
            if eb < 32 {
                write!(s, "((ext_h_lo >> {eb}u) & 1u)").unwrap();
            } else {
                write!(s, "((ext_h_hi >> {}u) & 1u)", eb - 32).unwrap();
            }
        } else {
            write!(s, "0u").unwrap();
        }
        writeln!(s, ";").unwrap();
        for &(cb, sh) in edges {
            let idx = emit_idx_expr(sh, z);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                let rd = read_post_expr_pk1(cb, col_loc[cb], z, "idx_s");
                writeln!(
                    s,
                    "{indent}  {{ let idx_s = {idx}; if (idx_s < {cut}u) {{ sp = sp ^ u32({rd} < 0.0h); }} }}"
                )
                .unwrap();
            } else {
                let rd = read_post_expr_pk1(cb, col_loc[cb], z, &idx);
                writeln!(s, "{indent}  sp = sp ^ u32({rd} < 0.0h);").unwrap();
            }
        }
        writeln!(s, "{indent}  syn = syn | sp; }}").unwrap();
    }
}

fn ext_llr_expr_pk1(
    r: usize,
    z: usize,
    sys_tx: usize,
    n_par_tx: usize,
    is_i8: bool,
    fast_i8: bool,
) -> String {
    let par_off = r * z;
    if par_off + z <= n_par_tx {
        fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8)
    } else if par_off >= n_par_tx {
        "0.0h".to_string()
    } else {
        let lim = n_par_tx - par_off;
        let ld = fast_load_expr_s("cw", sys_tx + par_off, is_i8, fast_i8);
        format!("select(0.0h, {ld}, t < {lim}u)")
    }
}

fn read_post_expr_pk1(cb: usize, loc: ColLoc, z: usize, idx_expr: &str) -> String {
    match loc {
        ColLoc::PureFiller => "64.0h".to_string(),
        ColLoc::LocalReg => format!("reg_c{cb}"),
        ColLoc::Lds(slot) => format!("s_post[{}u + {idx_expr}]", slot * z),
        ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + {idx_expr}]", slot * z),
    }
}

fn write_post_stmt_pk1(cb: usize, loc: ColLoc, z: usize, idx_expr: &str, val: &str) -> String {
    match loc {
        ColLoc::PureFiller => String::new(),
        ColLoc::LocalReg => format!("reg_c{cb} = {val};"),
        ColLoc::Lds(slot) => format!("s_post[{}u + {idx_expr}] = {val};", slot * z),
        ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + {idx_expr}] = {val};", slot * z),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_row_pk1(
    s: &mut String,
    r: usize,
    ext_slot: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    compressed: bool,
    _unroll_it0: bool,
    track_err: bool,
    need_ext_h: bool,
    is_it0: bool,
) {
    let deg = edges.len();
    writeln!(s, "                {{ // row {r} (deg={deg})").unwrap();
    if !is_it0 {
        if compressed {
            writeln!(
                s,
                r#"                    let ow = c_w_e{ext_slot};
                    let om1 = f16((ow >> 14u) & 0xFFu) * 0.125h;
                    let om2 = f16((ow >> 22u) & 0xFFu) * 0.125h;
                    let om1i = (ow >> 10u) & 0xFu;
                    let oeff = ow;"#
            )
            .unwrap();
        } else if r < 4 {
            writeln!(
                s,
                r#"                    let om1 = c_m_{r}.x;
                    let om2 = c_m_{r}.y;
                    let om1i = (c_s_{r} >> 19u) & 0x1Fu;
                    let oeff = c_s_{r};"#
            )
            .unwrap();
        } else {
            let p = ext_slot / 2;
            let shift = if ext_slot.is_multiple_of(2) {
                0u32
            } else {
                16u32
            };
            writeln!(
                s,
                r#"                    let om1 = c_m_e{ext_slot}.x;
                    let om2 = c_m_e{ext_slot}.y;
                    let oeff = c_sp_{p} >> {shift}u;
                    let om1i = (oeff >> 10u) & 0xFu;"#
            )
            .unwrap();
        }
    }

    for j in 0..deg {
        writeln!(s, "                    var v{j}: f16 = 64.0h;").unwrap();
    }
    writeln!(
        s,
        r#"                    var min1 = 1024.0h;
                    var min2 = 1024.0h;
                    var smask = 0u;"#
    )
    .unwrap();

    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let mask = 1u32 << j;
        let idx = emit_idx_expr(sh, z);
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let rd = read_post_expr_pk1(cb, col_loc[cb], z, "idx_p");
            if is_it0 {
                writeln!(
                    s,
                    r#"                    {{
                        let idx_p = {idx};
                        let vj = select(64.0h, {rd}, idx_p < {cut}u);
                        v{j} = vj;
                        smask = smask | select(0u, {mask}u, vj < 0.0h);
                        let aj = abs(vj);"#
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    r#"                    {{
                        let idx_p = {idx};
                        var vj = 64.0h;
                        if (idx_p < {cut}u) {{
                            let omag = select(om1, om2, om1i == {j}u);
                            let oc = select(omag, -omag, (oeff & {mask}u) != 0u);
                            vj = {rd} - oc;
                        }}
                        v{j} = vj;
                        smask = smask | select(0u, {mask}u, vj < 0.0h);
                        let aj = abs(vj);"#
                )
                .unwrap();
            }
        } else {
            let rd = read_post_expr_pk1(cb, col_loc[cb], z, &idx);
            if is_it0 {
                writeln!(
                    s,
                    r#"                    {{
                        let vj = {rd};
                        v{j} = vj;
                        smask = smask | select(0u, {mask}u, vj < 0.0h);
                        let aj = abs(vj);"#
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    r#"                    {{
                        let omag = select(om1, om2, om1i == {j}u);
                        let oc = select(omag, -omag, (oeff & {mask}u) != 0u);
                        let vj = {rd} - oc;
                        v{j} = vj;
                        smask = smask | select(0u, {mask}u, vj < 0.0h);
                        let aj = abs(vj);"#
                )
                .unwrap();
            }
        }
        if j == 0 {
            writeln!(s, "                        min1 = aj;").unwrap();
        } else if j == 1 {
            writeln!(
                s,
                r#"                        min2 = max(aj, min1);
                        min1 = min(min1, aj);"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                        min2 = min(min2, max(aj, min1));
                        min1 = min(min1, aj);"#
            )
            .unwrap();
        }
        writeln!(s, "                    }}").unwrap();
    }

    if r >= 4 {
        let p = ext_slot / 2;
        let comp = if ext_slot.is_multiple_of(2) { "x" } else { "y" };
        let mask_e = 1u32 << deg;
        writeln!(
            s,
            r#"                    let le = lext_p{p}.{comp};
                    smask = smask | select(0u, {mask_e}u, le < 0.0h);
                    let ae = abs(le);
                    min2 = min(min2, max(ae, min1));
                    min1 = min(min1, ae);"#
        )
        .unwrap();
    }

    writeln!(
        s,
        r#"                    let tneg = countOneBits(smask) & 1u;
                    let eff = select(smask, ~smask, tneg != 0u) & {}u;"#,
        if r < 4 { "0x7FFFF" } else { "0x3FF" }
    )
    .unwrap();

    if compressed {
        writeln!(
            s,
            r#"                    let q1 = u32(min(min1 * alpha_q8_h + 0.5h, 200.0h));
                    let q2 = u32(min(min2 * alpha_q8_h + 0.5h, 200.0h));
                    let sc1 = f16(q1) * 0.125h;
                    let sc2 = f16(q2) * 0.125h;"#
        )
        .unwrap();
    } else if r < 4 {
        writeln!(
            s,
            r#"                    let sc1 = min(alpha_h * min1, cap_h);
                    let sc2 = min(alpha_h * min2, cap_h);
                    c_m_{r} = vec2<f16>(sc1, sc2);"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"                    let sc1 = min(alpha_h * min1, cap_h);
                    let sc2 = min(alpha_h * min2, cap_h);
                    c_m_e{ext_slot} = vec2<f16>(sc1, sc2);"#
        )
        .unwrap();
    }

    writeln!(s, "                    var m1i = {}u;", deg).unwrap();
    if track_err {
        writeln!(s, "                    var po_par = 0u;").unwrap();
    }
    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let mask = 1u32 << j;
        let idx = emit_idx_expr(sh, z);
        let par_line = if track_err {
            "\n                        po_par = po_par ^ u32(po < 0.0h);"
        } else {
            ""
        };
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let wr = write_post_stmt_pk1(cb, col_loc[cb], z, "idx_w", "po");
            writeln!(
                s,
                r#"                    {{
                        let idx_w = {idx};
                        if (idx_w < {cut}u) {{
                            let vj = v{j};
                            let is_m1 = abs(vj) == min1;
                            m1i = select(m1i, {j}u, is_m1);
                            let nmag = select(sc1, sc2, is_m1);
                            let nc = select(nmag, -nmag, (eff & {mask}u) != 0u);
                            let po = vj + nc;
                            {wr}{par_line}
                        }}
                    }}"#
            )
            .unwrap();
        } else {
            let wr = write_post_stmt_pk1(cb, col_loc[cb], z, &idx, "po");
            writeln!(
                s,
                r#"                    {{
                        let vj = v{j};
                        let is_m1 = abs(vj) == min1;
                        m1i = select(m1i, {j}u, is_m1);
                        let nmag = select(sc1, sc2, is_m1);
                        let nc = select(nmag, -nmag, (eff & {mask}u) != 0u);
                        let po = vj + nc;
                        {wr}{par_line}
                    }}"#
            )
            .unwrap();
        }
    }

    if r >= 4 {
        let mask_e = 1u32 << deg;
        let eb = ext_slot;
        if need_ext_h || track_err {
            writeln!(
                s,
                r#"                    let is_me = ae == min1;
                    m1i = select(m1i, {deg}u, is_me);
                    let emag = select(sc1, sc2, is_me);
                    let enc = select(emag, -emag, (eff & {mask_e}u) != 0u);
                    let hext = u32((le + enc) < 0.0h);"#
            )
            .unwrap();
            if track_err {
                writeln!(
                    s,
                    "                    local_err = local_err | (po_par ^ hext);"
                )
                .unwrap();
            }
            if need_ext_h {
                if eb < 32 {
                    writeln!(
                        s,
                        "                    ext_h_lo = ext_h_lo | (hext << {eb}u);"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "                    ext_h_hi = ext_h_hi | (hext << {}u);",
                        eb - 32
                    )
                    .unwrap();
                }
            }
        } else {
            writeln!(
                s,
                "                    m1i = select(m1i, {deg}u, ae == min1);"
            )
            .unwrap();
        }
    } else if track_err {
        writeln!(s, "                    local_err = local_err | po_par;").unwrap();
    }

    if compressed {
        writeln!(
            s,
            "                    c_w_e{ext_slot} = eff | ((m1i & 0xFu) << 10u) | (q1 << 14u) | (q2 << 22u);"
        )
        .unwrap();
    } else if r < 4 {
        writeln!(
            s,
            "                    c_s_{r} = eff | ((m1i & 0x1Fu) << 19u);"
        )
        .unwrap();
    } else {
        let p = ext_slot / 2;
        if ext_slot.is_multiple_of(2) {
            writeln!(
                s,
                "                    c_sp_{p} = (c_sp_{p} & 0xFFFF0000u) | (eff | ((m1i & 0xFu) << 10u));"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "                    c_sp_{p} = (c_sp_{p} & 0x0000FFFFu) | ((eff | ((m1i & 0xFu) << 10u)) << 16u);"
            )
            .unwrap();
        }
    }
    writeln!(s, "                }}").unwrap();
}

pub(crate) fn emit_sys_bit_check_pk1(s: &mut String, col_loc: &[ColLoc], k_b: usize, z: usize) {
    writeln!(s, "                let col_b = v / {z}u;").unwrap();
    writeln!(s, "                let idx_v = v - col_b * {z}u;").unwrap();
    writeln!(s, "                var val = 0.0h;").unwrap();
    writeln!(s, "                switch (col_b) {{").unwrap();
    for (cb, &loc) in col_loc.iter().enumerate().take(k_b) {
        match loc {
            ColLoc::Lds(slot) => {
                writeln!(
                    s,
                    "                    case {cb}u: {{ val = s_post[{}u + idx_v]; }}",
                    slot * z
                )
                .unwrap();
            }
            ColLoc::Spill(slot) => {
                writeln!(
                    s,
                    "                    case {cb}u: {{ val = g_spill[spill_base + {}u + idx_v]; }}",
                    slot * z
                )
                .unwrap();
            }
            _ => {}
        }
    }
    writeln!(s, "                    default: {{}}").unwrap();
    writeln!(s, "                }}").unwrap();
    writeln!(
        s,
        "                if (val < 0.0h) {{ word = word | (1u << (v - bit0)); }}"
    )
    .unwrap();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pk2LextMode {
    FullF16,
    Packed4xI8,
    DirectLoad,
}

#[allow(clippy::too_many_arguments)]
fn emit_pk2_wgsl(
    proto: &NrQcProto,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    n_lds_cols: usize,
    n_spill_cols: usize,
    layers: &[Vec<usize>],
    layer_touches_spill: &[bool],
    wg_size: u32,
    exact_wg: bool,
    is_i8: bool,
    use_subgroups: bool,
    compress_ext: bool,
    direct_syn: bool,
    core_only_syn: bool,
    sys_tx: usize,
    n_par_tx: usize,
) -> String {
    let z = proto.z;
    let k = proto.k;
    let k_ldpc = proto.k_ldpc;
    let k_b = proto.k_b_info;
    let n_core = proto.n_core;
    let m_b = proto.m_b_used;
    let lds_cap = (n_lds_cols * z).max(1);
    let words_per_cw = k.div_ceil(32);
    let fast_i8 = is_i8 && proto.n_tx.is_multiple_of(4) && z.is_multiple_of(4);
    let use_ballot_out = use_subgroups
        && n_spill_cols == 0
        && exact_wg
        && z.is_multiple_of(64)
        && k.is_multiple_of(z);
    let unroll_it0 = direct_syn;
    let lext_mode = if m_b <= 26 {
        Pk2LextMode::FullF16
    } else if is_i8 {
        Pk2LextMode::Packed4xI8
    } else {
        Pk2LextMode::DirectLoad
    };

    let mut s = String::with_capacity(24 * 1024);
    emit_header(&mut s, is_i8, proto.n_tx);
    if n_spill_cols > 0 {
        writeln!(
            s,
            "@group(0) @binding(4) var<storage, read_write> g_spill: array<vec2<f16>>;"
        )
        .unwrap();
    }
    let sg_builtins = if use_subgroups {
        if use_ballot_out {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,\n    @builtin(subgroup_size) sg_size: u32,"
        } else {
            "\n    @builtin(subgroup_invocation_id) sg_lid: u32,"
        }
    } else {
        ""
    };
    writeln!(
        s,
        r#"
fn load_llr_p(cw0: u32, cw1: u32, v0: bool, v1: bool, off: u32, neg_sc: f16) -> vec2<f16> {{
    return vec2<f16>(
        select(0.0h, load_llr_s(cw0, off, neg_sc), v0),
        select(0.0h, load_llr_s(cw1, off, neg_sc), v1),
    );
}}

var<workgroup> s_post: array<vec2<f16>, {lds_cap}u>;
var<workgroup> s_flags: atomic<u32>;
var<workgroup> s_done0: u32;
var<workgroup> s_done1: u32;
var<workgroup> s_ctrl: u32;

@compute @workgroup_size({wg_size}u)
fn ldpc_qc_jit_pk2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let pair_id = wg_id.x;
    let t = lid.x;
    let cw0 = pair_id * 2u;
    let cw1 = cw0 + 1u;
    let valid0 = cw0 < params.num_codewords;
    let valid1 = cw1 < params.num_codewords;
    let any_valid = valid0 || valid1;
    let is_act = any_valid{act_guard};
    let zero2 = vec2<f16>(0.0h, 0.0h);
    let alpha_h = f16(params.norm_factor);
    let cap_h = vec2<f16>(min(alpha_h * 25.0h, 25.0h));
    let neg_sc = f16(-params.llr_scale);
"#,
        act_guard = if exact_wg {
            "".to_string()
        } else {
            format!(" && t < {z}u")
        },
    )
    .unwrap();

    if fast_i8 {
        writeln!(
            s,
            "    let base_w_cw0 = cw0 * {}u + (t >> 2u);\n    let base_w_cw1 = cw1 * {}u + (t >> 2u);\n    let byte_sh = (t & 3u) * 8u;",
            proto.n_tx / 4,
            proto.n_tx / 4
        )
        .unwrap();
    }
    if compress_ext {
        writeln!(
            s,
            "    let alpha_q8_h = vec2<f16>(f16(params.norm_factor * 8.0));\n    let half2 = vec2<f16>(0.5h);\n    let cap_q8_h = vec2<f16>(200.0h);"
        )
        .unwrap();
    }
    if n_spill_cols > 0 {
        writeln!(s, "    let spill_base = pair_id * {}u;", n_spill_cols * z).unwrap();
    }

    for (cb, &loc) in col_loc.iter().enumerate() {
        if loc == ColLoc::LocalReg {
            writeln!(s, "    var reg_c{cb} = vec2<f16>(0.0h, 0.0h);").unwrap();
        }
    }

    // Core rows: c_m1, c_m2, c_slo (edges 0..15 1-shift packed), c_shi (edges 16..18 + 5-bit m1i x2)
    let core_rows = m_b.min(4);
    for r in 0..core_rows {
        writeln!(s, "    var c_m1_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
        writeln!(s, "    var c_m2_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
        writeln!(s, "    var c_slo_{r}: u32 = 0u;").unwrap();
        writeln!(s, "    var c_shi_{r}: u32 = 0u;").unwrap();
    }
    // Ext rows: 1-shift packed signs (bits 7..15 & 23..31) + 4-bit m1i (bits 0..3 & 16..19) in ONE u32!
    for r in core_rows..m_b {
        if compress_ext {
            writeln!(s, "    var c_q_{r}: u32 = 0u;").unwrap();
            writeln!(s, "    var c_s_{r}: u32 = 0u;").unwrap();
        } else {
            writeln!(s, "    var c_m1_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
            writeln!(s, "    var c_m2_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
            writeln!(s, "    var c_s_{r}: u32 = 0u;").unwrap();
        }
    }

    let ext_count = m_b.saturating_sub(4);
    let ext_pairs = ext_count.div_ceil(2);
    match lext_mode {
        Pk2LextMode::FullF16 => {
            for r in core_rows..m_b {
                writeln!(s, "    var lext_{r} = vec2<f16>(0.0h, 0.0h);").unwrap();
            }
        }
        Pk2LextMode::Packed4xI8 => {
            for p in 0..ext_pairs {
                writeln!(s, "    var lext_i8_{p}: u32 = 0u;").unwrap();
            }
        }
        Pk2LextMode::DirectLoad => {}
    }

    // 1. Load initial channel LLRs.
    writeln!(s, "    if (is_act) {{").unwrap();
    for (cb, &loc) in col_loc.iter().enumerate().take(n_core) {
        if loc == ColLoc::PureFiller {
            continue;
        }
        let val_expr = if cb < 2 {
            "zero2".to_string()
        } else if cb < k_b {
            let base_off = (cb - 2) * z;
            let ld = fast_load_expr_p(base_off, is_i8, fast_i8);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                format!("select(vec2<f16>(64.0h, 64.0h), {ld}, t < {cut}u)")
            } else {
                ld
            }
        } else {
            let par_off = (cb - k_b) * z;
            if par_off + z <= n_par_tx {
                fast_load_expr_p(sys_tx + par_off, is_i8, fast_i8)
            } else if par_off >= n_par_tx {
                "zero2".to_string()
            } else {
                let lim = n_par_tx - par_off;
                let ld = fast_load_expr_p(sys_tx + par_off, is_i8, fast_i8);
                format!("select(zero2, {ld}, t < {lim}u)")
            }
        };
        match loc {
            ColLoc::PureFiller => {}
            ColLoc::LocalReg => writeln!(s, "        reg_c{cb} = {val_expr};").unwrap(),
            ColLoc::Lds(slot) => {
                writeln!(s, "        s_post[{}u + t] = {val_expr};", slot * z).unwrap()
            }
            ColLoc::Spill(slot) => writeln!(
                s,
                "        g_spill[spill_base + {}u + t] = {val_expr};",
                slot * z
            )
            .unwrap(),
        }
    }
    match lext_mode {
        Pk2LextMode::FullF16 => {
            for r in core_rows..m_b {
                let expr = ext_llr_expr_pk2(r, z, sys_tx, n_par_tx, is_i8, fast_i8);
                writeln!(s, "        lext_{r} = {expr};").unwrap();
            }
        }
        Pk2LextMode::Packed4xI8 => {
            for p in 0..ext_pairs {
                let r0 = 4 + 2 * p;
                let r1 = r0 + 1;
                let b0 = ext_raw_i8_pair(r0, z, sys_tx, n_par_tx, fast_i8);
                let b1 = if r1 < m_b {
                    ext_raw_i8_pair(r1, z, sys_tx, n_par_tx, fast_i8)
                } else {
                    "0u".to_string()
                };
                writeln!(s, "        lext_i8_{p} = ({b0}) | (({b1}) << 16u);").unwrap();
            }
        }
        Pk2LextMode::DirectLoad => {}
    }
    writeln!(s, "    }}").unwrap();

    writeln!(
        s,
        r#"    if (t == 0u) {{
        atomicStore(&s_flags, 0u);
        s_done0 = select(1u, 0u, valid0);
        s_done1 = select(1u, 0u, valid1);
        s_ctrl = select(1u, 0u, any_valid && params.max_iters > 0u);
    }}"#
    )
    .unwrap();
    if n_spill_cols > 0 {
        writeln!(s, "    storageBarrier();").unwrap();
    }
    writeln!(s, "    if (workgroupUniformLoad(&s_ctrl) == 0u) {{").unwrap();

    // Unrolled zero-`oc` Iteration 0 for high-rate codes (`M_b <= 12`).
    let syn_rows_direct: &[Vec<(usize, usize)>] = if core_only_syn { &rows[..4] } else { rows };
    let syn_rows_verify: &[Vec<(usize, usize)>] = if core_only_syn {
        if proto.bg == NrBaseGraph::Bg1 {
            &rows[1..4]
        } else {
            &rows[..3]
        }
    } else {
        rows
    };
    if unroll_it0 {
        writeln!(
            s,
            r#"        {{
            let d0 = s_done0 != 0u;
            let d1 = s_done1 != 0u;
            let done_v = vec2<bool>(d0, d1);"#
        )
        .unwrap();
        if !core_only_syn {
            writeln!(
                s,
                r#"            var ext_h0_lo = 0u;
            var ext_h0_hi = 0u;
            var ext_h1_lo = 0u;
            var ext_h1_hi = 0u;"#
            )
            .unwrap();
        }
        for (li, grp) in layers.iter().enumerate() {
            writeln!(s, "            if (is_act) {{").unwrap();
            for &r in grp {
                emit_row_pk2(
                    &mut s,
                    r,
                    &rows[r],
                    col_loc,
                    z,
                    k,
                    k_ldpc,
                    sys_tx,
                    n_par_tx,
                    r >= 4 && compress_ext,
                    lext_mode,
                    false,
                    !core_only_syn,
                    true,
                    is_i8,
                    fast_i8,
                );
            }
            writeln!(s, "            }}").unwrap();
            if layer_touches_spill[li] {
                writeln!(s, "            storageBarrier();").unwrap();
            }
            writeln!(s, "            workgroupBarrier();").unwrap();
        }
        emit_direct_syn_check_pk2(
            &mut s,
            syn_rows_direct,
            col_loc,
            z,
            k,
            k_ldpc,
            use_subgroups,
            "            ",
        );
        writeln!(
            s,
            r#"        }}
        if (workgroupUniformLoad(&s_ctrl) == 0u) {{
        for (var it: u32 = 1u; it < params.max_iters; it = it + 1u) {{"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {{"
        )
        .unwrap();
    }

    writeln!(
        s,
        r#"            let d0 = s_done0 != 0u;
            let d1 = s_done1 != 0u;
            let done_v = vec2<bool>(d0, d1);
            let skip_old = {skip_expr};"#,
        skip_expr = if unroll_it0 {
            "done_v"
        } else {
            "select(done_v, vec2<bool>(true, true), it == 0u)"
        }
    )
    .unwrap();
    if !core_only_syn {
        writeln!(
            s,
            r#"            var ext_h0_lo = 0u;
            var ext_h0_hi = 0u;
            var ext_h1_lo = 0u;
            var ext_h1_hi = 0u;"#
        )
        .unwrap();
    }
    if !direct_syn {
        writeln!(s, "            var local_err_bits = 0u;").unwrap();
    }

    for (li, grp) in layers.iter().enumerate() {
        let is_last_layer = li + 1 == layers.len();
        let track_err = !direct_syn && (!core_only_syn || is_last_layer);
        writeln!(s, "            if (is_act) {{").unwrap();
        for &r in grp {
            emit_row_pk2(
                &mut s,
                r,
                &rows[r],
                col_loc,
                z,
                k,
                k_ldpc,
                sys_tx,
                n_par_tx,
                r >= 4 && compress_ext,
                lext_mode,
                track_err,
                !core_only_syn,
                false,
                is_i8,
                fast_i8,
            );
        }
        writeln!(s, "            }}").unwrap();

        if !is_last_layer || direct_syn {
            if layer_touches_spill[li] {
                writeln!(s, "            storageBarrier();").unwrap();
            }
            writeln!(s, "            workgroupBarrier();").unwrap();
        }
    }

    if direct_syn {
        emit_direct_syn_check_pk2(
            &mut s,
            syn_rows_direct,
            col_loc,
            z,
            k,
            k_ldpc,
            use_subgroups,
            "            ",
        );
        writeln!(
            s,
            "            if (workgroupUniformLoad(&s_ctrl) != 0u) {{ break; }}"
        )
        .unwrap();
    } else {
        writeln!(s, "            if (it >= 1u || params.max_iters <= 1u) {{").unwrap();
        writeln!(
            s,
            "                let fmask = select((local_err_bits >> 15u) & 1u, 0u, d0) | select((local_err_bits >> 30u) & 2u, 0u, d1);"
        )
        .unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                let wf = subgroupOr(fmask);
                if (sg_lid == 0u && wf != 0u) {{
                    atomicOr(&s_flags, wf);
                }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                if (fmask != 0u) {{
                    atomicOr(&s_flags, fmask);
                }}"#
            )
            .unwrap();
        }
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(
            s,
            r#"                workgroupBarrier();
                if (t == 0u) {{
                    let fl = atomicLoad(&s_flags);
                    atomicStore(&s_flags, 0u);
                    var nv = 0u;
                    if (!d0 && ((fl & 1u) == 0u)) {{ nv = nv | 1u; }}
                    if (!d1 && ((fl & 2u) == 0u)) {{ nv = nv | 2u; }}
                    s_ctrl = nv;
                }}
                let nv = workgroupUniformLoad(&s_ctrl);
                if (nv != 0u) {{
                    let need_ver0 = (nv & 1u) != 0u;
                    let need_ver1 = (nv & 2u) != 0u;
                    var syn_bits = 0u;
                    if (is_act) {{"#
        )
        .unwrap();
        emit_inline_syn_pk2(
            &mut s,
            syn_rows_verify,
            col_loc,
            z,
            k,
            k_ldpc,
            "                        ",
        );
        writeln!(
            s,
            r#"                    }}
                    let vmask = select(0u, (syn_bits >> 15u) & 1u, need_ver0) | select(0u, (syn_bits >> 30u) & 2u, need_ver1);"#
        )
        .unwrap();
        if use_subgroups {
            writeln!(
                s,
                r#"                    let wv = subgroupOr(vmask);
                    if (sg_lid == 0u && wv != 0u) {{
                        atomicOr(&s_flags, wv);
                    }}"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                    if (vmask != 0u) {{
                        atomicOr(&s_flags, vmask);
                    }}"#
            )
            .unwrap();
        }
        writeln!(
            s,
            r#"                    workgroupBarrier();
                    if (t == 0u) {{
                        let vf = atomicLoad(&s_flags);
                        atomicStore(&s_flags, 0u);
                        if (need_ver0 && ((vf & 1u) == 0u)) {{ s_done0 = 1u; }}
                        if (need_ver1 && ((vf & 2u) == 0u)) {{ s_done1 = 1u; }}
                        s_ctrl = select(0u, 1u, s_done0 != 0u && s_done1 != 0u);
                    }}
                    if (workgroupUniformLoad(&s_ctrl) != 0u) {{
                        break;
                    }}
                }}
            }} else {{"#
        )
        .unwrap();
        if *layer_touches_spill.last().unwrap_or(&false) {
            writeln!(s, "                storageBarrier();").unwrap();
        }
        writeln!(s, "                workgroupBarrier();\n            }}").unwrap();
    }

    writeln!(s, "        }}").unwrap();
    if unroll_it0 {
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();

    // 4. Write 32-bit packed output bits.
    if use_ballot_out {
        let sys_cols = k / z;
        let words_per_col = z / 32;
        writeln!(
            s,
            r#"    let base0 = cw0 * {words_per_cw}u;
    let base1 = cw1 * {words_per_cw}u;
    let w_lane = t >> 5u;
    for (var cb: u32 = 0u; cb < {sys_cols}u; cb = cb + 1u) {{
        let pvb = bitcast<u32>(s_post[cb * {z}u + t]);
        let b0 = subgroupBallot((pvb & 0x8000u) != 0u);
        let b1 = subgroupBallot((pvb & 0x80000000u) != 0u);
        if (sg_lid == 0u) {{
            let w = cb * {words_per_col}u + w_lane;
            if (valid0) {{
                out_bits[base0 + w] = b0.x;
                if (sg_size == 64u) {{ out_bits[base0 + w + 1u] = b0.y; }}
            }}
            if (valid1) {{
                out_bits[base1 + w] = b1.x;
                if (sg_size == 64u) {{ out_bits[base1 + w + 1u] = b1.y; }}
            }}
        }}
    }}
    if (t == 0u) {{
        if (valid0) {{ out_conv[cw0] = s_done0; }}
        if (valid1) {{ out_conv[cw1] = s_done1; }}
    }}
}}"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"    if (any_valid) {{
        let base0 = cw0 * {words_per_cw}u;
        let base1 = cw1 * {words_per_cw}u;
        var w = t;
        loop {{
            if (w >= {words_per_cw}u) {{ break; }}
            let bit0 = w * 32u;
            let bit_end = min(bit0 + 32u, {k}u);
            var word0 = 0u;
            var word1 = 0u;
            for (var v: u32 = bit0; v < bit_end; v = v + 1u) {{"#
        )
        .unwrap();
        if n_spill_cols == 0 {
            writeln!(
                s,
                r#"                let pvb = bitcast<u32>(s_post[v]);
                let sh = v - bit0;
                word0 = word0 | (((pvb >> 15u) & 1u) << sh);
                word1 = word1 | ((pvb >> 31u) << sh);"#
            )
            .unwrap();
        } else {
            emit_sys_bit_check_pk2(&mut s, col_loc, k_b, z);
        }
        writeln!(
            s,
            r#"            }}
            if (valid0) {{ out_bits[base0 + w] = word0; }}
            if (valid1) {{ out_bits[base1 + w] = word1; }}
            w = w + {wg_size}u;
        }}
        if (t == 0u) {{
            if (valid0) {{ out_conv[cw0] = s_done0; }}
            if (valid1) {{ out_conv[cw1] = s_done1; }}
        }}
    }}
}}"#
        )
        .unwrap();
    }

    s
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_syn_check_pk2(
    s: &mut String,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    use_subgroups: bool,
    ind: &str,
) {
    writeln!(s, "{ind}var syn_bits = 0u;\n{ind}if (is_act) {{").unwrap();
    let inner = format!("{ind}    ");
    emit_inline_syn_pk2(s, rows, col_loc, z, k, k_ldpc, &inner);
    writeln!(
        s,
        "{ind}}}\n{ind}let vmask = select((syn_bits >> 15u) & 1u, 0u, d0) | select((syn_bits >> 30u) & 2u, 0u, d1);"
    )
    .unwrap();
    if use_subgroups {
        writeln!(
            s,
            "{ind}let wv = subgroupOr(vmask);\n{ind}if (sg_lid == 0u && wv != 0u) {{ atomicOr(&s_flags, wv); }}"
        )
        .unwrap();
    } else {
        writeln!(s, "{ind}if (vmask != 0u) {{ atomicOr(&s_flags, vmask); }}").unwrap();
    }
    writeln!(
        s,
        "{ind}workgroupBarrier();\n{ind}if (t == 0u) {{\n{ind}    let vf = atomicLoad(&s_flags);\n{ind}    atomicStore(&s_flags, 0u);\n{ind}    if (!d0 && ((vf & 1u) == 0u)) {{ s_done0 = 1u; }}\n{ind}    if (!d1 && ((vf & 2u) == 0u)) {{ s_done1 = 1u; }}\n{ind}    s_ctrl = select(0u, 1u, s_done0 != 0u && s_done1 != 0u);\n{ind}}}"
    )
    .unwrap();
}

fn emit_inline_syn_pk2(
    s: &mut String,
    rows: &[Vec<(usize, usize)>],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    indent: &str,
) {
    for (r, edges) in rows.iter().enumerate() {
        write!(s, "{indent}{{ var sp = ").unwrap();
        if r >= 4 {
            let eb = r - 4;
            if eb < 32 {
                write!(
                    s,
                    "(((ext_h0_lo >> {eb}u) & 1u) << 15u) | (((ext_h1_lo >> {eb}u) & 1u) << 31u)"
                )
                .unwrap();
            } else {
                let sft = eb - 32;
                write!(
                    s,
                    "(((ext_h0_hi >> {sft}u) & 1u) << 15u) | (((ext_h1_hi >> {sft}u) & 1u) << 31u)"
                )
                .unwrap();
            }
        } else {
            write!(s, "0u").unwrap();
        }
        writeln!(s, ";").unwrap();
        for &(cb, sh) in edges {
            let idx = emit_idx_expr(sh, z);
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                let rd = read_post_expr_pk2(cb, col_loc[cb], z, "idx_s");
                writeln!(
                    s,
                    "{indent}  {{ let idx_s = {idx}; if (idx_s < {cut}u) {{ sp = sp ^ bitcast<u32>({rd}); }} }}"
                )
                .unwrap();
            } else {
                let rd = read_post_expr_pk2(cb, col_loc[cb], z, &idx);
                writeln!(s, "{indent}  sp = sp ^ bitcast<u32>({rd});").unwrap();
            }
        }
        writeln!(s, "{indent}  syn_bits = syn_bits | (sp & 0x80008000u); }}").unwrap();
    }
}

fn fast_load_expr_p(base_off: usize, is_i8: bool, fast_i8: bool) -> String {
    if is_i8 && fast_i8 && base_off.is_multiple_of(4) {
        let w_off = base_off / 4;
        format!(
            "vec2<f16>(select(0.0h, clamp(f16(extractBits(bitcast<i32>(in_llrs[base_w_cw0 + {w_off}u]), byte_sh, 8u)) * neg_sc, -25.0h, 25.0h) + 0.0h, valid0), select(0.0h, clamp(f16(extractBits(bitcast<i32>(in_llrs[base_w_cw1 + {w_off}u]), byte_sh, 8u)) * neg_sc, -25.0h, 25.0h) + 0.0h, valid1))"
        )
    } else {
        format!("load_llr_p(cw0, cw1, valid0, valid1, {base_off}u + t, neg_sc)")
    }
}

fn ext_llr_expr_pk2(
    r: usize,
    z: usize,
    sys_tx: usize,
    n_par_tx: usize,
    is_i8: bool,
    fast_i8: bool,
) -> String {
    let par_off = r * z;
    if par_off + z <= n_par_tx {
        fast_load_expr_p(sys_tx + par_off, is_i8, fast_i8)
    } else if par_off >= n_par_tx {
        "zero2".to_string()
    } else {
        let lim = n_par_tx - par_off;
        let ld = fast_load_expr_p(sys_tx + par_off, is_i8, fast_i8);
        format!("select(zero2, {ld}, t < {lim}u)")
    }
}

fn ext_raw_i8_pair(r: usize, z: usize, sys_tx: usize, n_par_tx: usize, fast_i8: bool) -> String {
    let par_off = r * z;
    if par_off >= n_par_tx {
        return "0u".to_string();
    }
    let off = sys_tx + par_off;
    let raw = if fast_i8 && off.is_multiple_of(4) {
        let w_off = off / 4;
        format!(
            "(select(0u, (in_llrs[base_w_cw0 + {w_off}u] >> byte_sh) & 0xFFu, valid0) | (select(0u, (in_llrs[base_w_cw1 + {w_off}u] >> byte_sh) & 0xFFu, valid1) << 8u))"
        )
    } else {
        format!(
            "(select(0u, load_i8_raw(cw0, {off}u + t), valid0) | (select(0u, load_i8_raw(cw1, {off}u + t), valid1) << 8u))"
        )
    };
    if par_off + z <= n_par_tx {
        raw
    } else {
        let lim = n_par_tx - par_off;
        format!("select(0u, {raw}, t < {lim}u)")
    }
}

fn read_post_expr_pk2(cb: usize, loc: ColLoc, z: usize, idx_expr: &str) -> String {
    match loc {
        ColLoc::PureFiller => "vec2<f16>(64.0h, 64.0h)".to_string(),
        ColLoc::LocalReg => format!("reg_c{cb}"),
        ColLoc::Lds(slot) => format!("s_post[{}u + {idx_expr}]", slot * z),
        ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + {idx_expr}]", slot * z),
    }
}

fn write_post_stmt_pk2(cb: usize, loc: ColLoc, z: usize, idx_expr: &str, val: &str) -> String {
    match loc {
        ColLoc::PureFiller => String::new(),
        ColLoc::LocalReg => format!("reg_c{cb} = {val};"),
        ColLoc::Lds(slot) => format!("s_post[{}u + {idx_expr}] = {val};", slot * z),
        ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + {idx_expr}] = {val};", slot * z),
    }
}

/// 1-shift unpack expression for edge `j` from dual-codeword packed `oeff_lo`/`oeff_hi`.
pub(crate) fn unpack_sign_1shift(r: usize, j: usize) -> String {
    if r < 4 && j >= 16 {
        let k = j - 16;
        if k == 0 {
            "(oeff_hi & 0x80008000u)".to_string()
        } else {
            format!("((oeff_hi << {k}u) & 0x80008000u)")
        }
    } else if j == 0 {
        "(oeff_lo & 0x80008000u)".to_string()
    } else {
        format!("((oeff_lo << {j}u) & 0x80008000u)")
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_row_pk2(
    s: &mut String,
    r: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    sys_tx: usize,
    n_par_tx: usize,
    compressed: bool,
    lext_mode: Pk2LextMode,
    track_err: bool,
    need_ext_h: bool,
    is_it0: bool,
    is_i8: bool,
    fast_i8: bool,
) {
    let deg = edges.len();
    writeln!(s, "                {{ // row {r} (deg={deg})").unwrap();
    if !is_it0 {
        if compressed {
            writeln!(
                s,
                r#"                    let oq = c_q_{r};
                    let raw_om1 = vec2<f16>(f16(oq & 0xFFu), f16((oq >> 8u) & 0xFFu)) * 0.125h;
                    let raw_om2 = vec2<f16>(f16((oq >> 16u) & 0xFFu), f16(oq >> 24u)) * 0.125h;
                    let om1 = select(raw_om1, zero2, skip_old);
                    let om2 = select(raw_om2, zero2, skip_old);
                    let oeff_lo = c_s_{r};
                    let om1i = vec2<u32>(oeff_lo & 0xFu, (oeff_lo >> 16u) & 0xFu);"#
            )
            .unwrap();
        } else if r < 4 {
            writeln!(
                s,
                r#"                    let om1 = select(c_m1_{r}, zero2, skip_old);
                    let om2 = select(c_m2_{r}, zero2, skip_old);
                    let oeff_lo = c_slo_{r};
                    let oeff_hi = c_shi_{r};
                    let om1i = vec2<u32>(oeff_hi & 0x1Fu, (oeff_hi >> 16u) & 0x1Fu);"#
            )
            .unwrap();
        } else {
            writeln!(
                s,
                r#"                    let om1 = select(c_m1_{r}, zero2, skip_old);
                    let om2 = select(c_m2_{r}, zero2, skip_old);
                    let oeff_lo = c_s_{r};
                    let om1i = vec2<u32>(oeff_lo & 0xFu, (oeff_lo >> 16u) & 0xFu);"#
            )
            .unwrap();
        }
    }

    writeln!(
        s,
        r#"                    var min1 = vec2<f16>(1024.0h, 1024.0h);
                    var min2 = vec2<f16>(1024.0h, 1024.0h);
                    var tneg_bits = 0u;"#
    )
    .unwrap();

    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let idx = emit_idx_expr(sh, z);
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let rd = read_post_expr_pk2(cb, col_loc[cb], z, "idx_p");
            if is_it0 {
                writeln!(
                    s,
                    r#"                    var v{j} = vec2<f16>(64.0h, 64.0h);
                    {{
                        let idx_p = {idx};
                        if (idx_p < {cut}u) {{ v{j} = {rd}; }}
                        tneg_bits = tneg_bits ^ bitcast<u32>(v{j});
                        let aj = abs(v{j});"#
                )
                .unwrap();
            } else {
                let sg_unp = unpack_sign_1shift(r, j);
                writeln!(
                    s,
                    r#"                    var v{j} = vec2<f16>(64.0h, 64.0h);
                    {{
                        let idx_p = {idx};
                        if (idx_p < {cut}u) {{
                            let omag = select(om1, om2, om1i == vec2<u32>({j}u));
                            let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {sg_unp});
                            v{j} = {rd} - oc;
                        }}
                        tneg_bits = tneg_bits ^ bitcast<u32>(v{j});
                        let aj = abs(v{j});"#
                )
                .unwrap();
            }
        } else {
            let rd = read_post_expr_pk2(cb, col_loc[cb], z, &idx);
            if is_it0 {
                writeln!(
                    s,
                    r#"                    let v{j} = {rd};
                    {{
                        tneg_bits = tneg_bits ^ bitcast<u32>(v{j});
                        let aj = abs(v{j});"#
                )
                .unwrap();
            } else {
                let sg_unp = unpack_sign_1shift(r, j);
                writeln!(
                    s,
                    r#"                    var v{j} = zero2;
                    {{
                        let omag = select(om1, om2, om1i == vec2<u32>({j}u));
                        let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {sg_unp});
                        v{j} = {rd} - oc;
                        tneg_bits = tneg_bits ^ bitcast<u32>(v{j});
                        let aj = abs(v{j});"#
                )
                .unwrap();
            }
        }
        if j == 0 {
            writeln!(s, "                        min1 = aj;").unwrap();
        } else {
            writeln!(
                s,
                r#"                        min2 = min(min2, max(aj, min1));
                        min1 = min(min1, aj);"#
            )
            .unwrap();
        }
        writeln!(s, "                    }}").unwrap();
    }

    if r >= 4 {
        match lext_mode {
            Pk2LextMode::FullF16 => {
                writeln!(s, "                    let le = lext_{r};").unwrap();
            }
            Pk2LextMode::Packed4xI8 => {
                let p = (r - 4) / 2;
                let sh0 = if (r - 4).is_multiple_of(2) {
                    0u32
                } else {
                    16u32
                };
                let sh1 = sh0 + 8;
                writeln!(
                    s,
                    "                    let le = clamp(vec2<f16>(f16(extractBits(bitcast<i32>(lext_i8_{p}), {sh0}u, 8u)), f16(extractBits(bitcast<i32>(lext_i8_{p}), {sh1}u, 8u))) * neg_sc, vec2<f16>(-25.0h), vec2<f16>(25.0h)) + zero2;"
                )
                .unwrap();
            }
            Pk2LextMode::DirectLoad => {
                let lexpr = ext_llr_expr_pk2(r, z, sys_tx, n_par_tx, is_i8, fast_i8);
                writeln!(s, "                    let le = {lexpr};").unwrap();
            }
        }
        writeln!(
            s,
            r#"                    tneg_bits = tneg_bits ^ bitcast<u32>(le);
                    let ae = abs(le);
                    min2 = min(min2, max(ae, min1));
                    min1 = min(min1, ae);"#
        )
        .unwrap();
    }

    if compressed {
        // Pure packed vec2<f16> quantization (zero f32 conversion!)
        writeln!(
            s,
            r#"                    let qs1 = min(min1 * alpha_q8_h + half2, cap_q8_h);
                    let qs2 = min(min2 * alpha_q8_h + half2, cap_q8_h);
                    let q1_0 = u32(qs1.x);
                    let q1_1 = u32(qs1.y);
                    let q2_0 = u32(qs2.x);
                    let q2_1 = u32(qs2.y);
                    c_q_{r} = q1_0 | (q1_1 << 8u) | (q2_0 << 16u) | (q2_1 << 24u);
                    let sc1 = vec2<f16>(f16(q1_0), f16(q1_1)) * 0.125h;
                    let sc2 = vec2<f16>(f16(q2_0), f16(q2_1)) * 0.125h;"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            r#"                    let sc1 = min(alpha_h * min1, cap_h);
                    let sc2 = min(alpha_h * min2, cap_h);
                    c_m1_{r} = sc1;
                    c_m2_{r} = sc2;"#
        )
        .unwrap();
    }

    writeln!(
        s,
        r#"                    let um1 = select(sc1, zero2, done_v);
                    let um2 = select(sc2, zero2, done_v);
                    var m1i = vec2<u32>({deg}u, {deg}u);
                    var neff_lo = 0u;"#
    )
    .unwrap();
    if r < 4 {
        writeln!(s, "                    var neff_hi = 0u;").unwrap();
    }
    if track_err {
        writeln!(s, "                    var po_par_bits = 0u;").unwrap();
    }

    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let idx = emit_idx_expr(sh, z);
        let save_stmt = if r < 4 && j >= 16 {
            let k = j - 16;
            if k == 0 {
                "neff_hi = neff_hi | sg;".to_string()
            } else {
                format!("neff_hi = neff_hi | (sg >> {k}u);")
            }
        } else if j == 0 {
            "neff_lo = neff_lo | sg;".to_string()
        } else {
            format!("neff_lo = neff_lo | (sg >> {j}u);")
        };
        let par_line = if track_err {
            "\n                            po_par_bits = po_par_bits ^ bitcast<u32>(po);"
        } else {
            ""
        };
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let wr = write_post_stmt_pk2(cb, col_loc[cb], z, "idx_w", "po");
            writeln!(
                s,
                r#"                    {{
                        let idx_w = {idx};
                        if (idx_w < {cut}u) {{
                            let is_m1 = abs(v{j}) == min1;
                            m1i = select(m1i, vec2<u32>({j}u), is_m1);
                            let nmag = select(um1, um2, is_m1);
                            let sg = (tneg_bits ^ bitcast<u32>(v{j})) & 0x80008000u;
                            {save_stmt}
                            let nc = bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg);
                            let po = v{j} + nc;
                            {wr}{par_line}
                        }}
                    }}"#
            )
            .unwrap();
        } else {
            let wr = write_post_stmt_pk2(cb, col_loc[cb], z, &idx, "po");
            writeln!(
                s,
                r#"                    {{
                        let is_m1 = abs(v{j}) == min1;
                        m1i = select(m1i, vec2<u32>({j}u), is_m1);
                        let nmag = select(um1, um2, is_m1);
                        let sg = (tneg_bits ^ bitcast<u32>(v{j})) & 0x80008000u;
                        {save_stmt}
                        let nc = bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg);
                        let po = v{j} + nc;
                        {wr}{par_line}
                    }}"#
            )
            .unwrap();
        }
    }

    if r >= 4 {
        let eb = r - 4;
        if need_ext_h || track_err {
            writeln!(
                s,
                r#"                    let is_me = ae == min1;
                    m1i = select(m1i, vec2<u32>({deg}u), is_me);
                    let emag = select(um1, um2, is_me);
                    let esg = (tneg_bits ^ bitcast<u32>(le)) & 0x80008000u;
                    let enc = bitcast<vec2<f16>>(bitcast<u32>(emag) ^ esg);
                    let pe_bits = bitcast<u32>(le + enc);"#
            )
            .unwrap();
            if track_err {
                writeln!(
                    s,
                    "                    local_err_bits = local_err_bits | ((po_par_bits ^ pe_bits) & 0x80008000u);"
                )
                .unwrap();
            }
            if need_ext_h {
                if eb < 32 {
                    writeln!(
                        s,
                        r#"                    ext_h0_lo = ext_h0_lo | (((pe_bits >> 15u) & 1u) << {eb}u);
                    ext_h1_lo = ext_h1_lo | ((pe_bits >> 31u) << {eb}u);"#
                    )
                    .unwrap();
                } else {
                    let sft = eb - 32;
                    writeln!(
                        s,
                        r#"                    ext_h0_hi = ext_h0_hi | (((pe_bits >> 15u) & 1u) << {sft}u);
                    ext_h1_hi = ext_h1_hi | ((pe_bits >> 31u) << {sft}u);"#
                    )
                    .unwrap();
                }
            }
        } else {
            writeln!(
                s,
                "                    m1i = select(m1i, vec2<u32>({deg}u), ae == min1);"
            )
            .unwrap();
        }
    } else if track_err {
        writeln!(
            s,
            "                    local_err_bits = local_err_bits | (po_par_bits & 0x80008000u);"
        )
        .unwrap();
    }

    if r < 4 {
        writeln!(
            s,
            r#"                    c_slo_{r} = neff_lo;
                    c_shi_{r} = neff_hi | (m1i.x & 0x1Fu) | ((m1i.y & 0x1Fu) << 16u);"#
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "                    c_s_{r} = neff_lo | (m1i.x & 0xFu) | ((m1i.y & 0xFu) << 16u);"
        )
        .unwrap();
    }
    writeln!(s, "                }}").unwrap();
}

fn emit_sys_bit_check_pk2(s: &mut String, col_loc: &[ColLoc], k_b: usize, z: usize) {
    writeln!(s, "                let col_b = v / {z}u;").unwrap();
    writeln!(s, "                let idx_v = v - col_b * {z}u;").unwrap();
    writeln!(s, "                var pv = zero2;").unwrap();
    writeln!(s, "                switch (col_b) {{").unwrap();
    for (cb, &loc) in col_loc.iter().enumerate().take(k_b) {
        match loc {
            ColLoc::Lds(slot) => {
                writeln!(
                    s,
                    "                    case {cb}u: {{ pv = s_post[{}u + idx_v]; }}",
                    slot * z
                )
                .unwrap();
            }
            ColLoc::Spill(slot) => {
                writeln!(
                    s,
                    "                    case {cb}u: {{ pv = g_spill[spill_base + {}u + idx_v]; }}",
                    slot * z
                )
                .unwrap();
            }
            _ => {}
        }
    }
    writeln!(s, "                    default: {{}}").unwrap();
    writeln!(s, "                }}").unwrap();
    writeln!(
        s,
        r#"                let pvb = bitcast<u32>(pv);
                let sh = v - bit0;
                word0 = word0 | (((pvb >> 15u) & 1u) << sh);
                word1 = word1 | ((pvb >> 31u) << sh);"#
    )
    .unwrap();
}
