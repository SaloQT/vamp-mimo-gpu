//! Dual-row + `vec2<f16>` lifting-packed JIT 5G NR QC-LDPC WGSL generator (`Pk1Par2Vec2`).
//!
//! Processes 1 codeword per workgroup with `Z / 2` threads per half (`2 * (Z/2) = Z` threads total,
//! half the waves of scalar `Pk1Par2`), packing adjacent lifting indices `(2*t, 2*t+1)` into
//! hardware `vec2<f16>` SIMD with 1-shift `bitcast<u32>` signs, split-core degree-19 row
//! parallelism across both halves, chromatic-optimal single-punctured-first scheduling, and
//! zero-stale core-4 early exit.

use std::fmt::Write as _;

use crate::nr_ldpc::NrQcProto;
use crate::nr_ldpc_jit::{
    ColLoc, emit_header, emit_sys_bit_check_pk1, partial_filler_cut, unpack_sign_1shift,
};

fn emit_idx_pair_v2(sh: usize, z: usize) -> (String, String, bool) {
    if sh == 0 {
        ("t2".to_string(), "(t2 + 1u)".to_string(), false)
    } else if sh.is_multiple_of(2) {
        let thr = z - sh;
        (
            format!("select(t2 + {sh}u, t2 - {thr}u, t2 >= {thr}u)"),
            "(idx0 + 1u)".to_string(),
            true,
        )
    } else {
        let thr = z - sh;
        (
            format!("select(t2 + {sh}u, t2 - {thr}u, t2 >= {thr}u)"),
            format!("select(idx0 + 1u, 0u, idx0 == {}u)", z - 1),
            true,
        )
    }
}

fn read_post_pair_v2(cb: usize, loc: ColLoc, z: usize, i0: &str, i1: &str) -> String {
    match loc {
        ColLoc::PureFiller => "vec2<f16>(64.0h, 64.0h)".to_string(),
        ColLoc::LocalReg => format!("reg_c{cb}"),
        ColLoc::Lds(slot) => {
            let b = slot * z;
            format!("vec2<f16>(s_post[{b}u + {i0}], s_post[{b}u + {i1}])")
        }
        ColLoc::Spill(slot) => {
            let b = slot * z;
            format!(
                "vec2<f16>(g_spill[spill_base + {b}u + {i0}], g_spill[spill_base + {b}u + {i1}])"
            )
        }
    }
}

fn write_post_pair_v2(cb: usize, loc: ColLoc, z: usize, i0: &str, i1: &str, val: &str) -> String {
    match loc {
        ColLoc::PureFiller => String::new(),
        ColLoc::LocalReg => format!("reg_c{cb} = {val};"),
        ColLoc::Lds(slot) => {
            let b = slot * z;
            format!("s_post[{b}u + {i0}] = {val}.x; s_post[{b}u + {i1}] = {val}.y;")
        }
        ColLoc::Spill(slot) => {
            let b = slot * z;
            format!(
                "g_spill[spill_base + {b}u + {i0}] = {val}.x; g_spill[spill_base + {b}u + {i1}] = {val}.y;"
            )
        }
    }
}

fn fast_load_pair_v2(byte_off: usize, fast_i8: bool) -> String {
    if fast_i8 {
        format!(
            "load_i8_pair(in_llrs[base_w_cw + {}u] >> sh16, neg_sc)",
            byte_off / 4
        )
    } else {
        format!(
            "vec2<f16>(load_llr_s(cw, {byte_off}u + t2, neg_sc), load_llr_s(cw, {byte_off}u + t2 + 1u, neg_sc))"
        )
    }
}

fn ext_llr_pair_v2(r: usize, z: usize, sys_tx: usize, n_par_tx: usize, fast_i8: bool) -> String {
    let par_off = r * z;
    if par_off + z <= n_par_tx {
        fast_load_pair_v2(sys_tx + par_off, fast_i8)
    } else if par_off >= n_par_tx {
        "vec2<f16>(0.0h, 0.0h)".to_string()
    } else {
        let lim = n_par_tx - par_off;
        let off = sys_tx + par_off;
        format!(
            "vec2<f16>(select(0.0h, load_llr_s(cw, {off}u + min(t2, {}u), neg_sc), t2 < {lim}u), select(0.0h, load_llr_s(cw, {off}u + min(t2 + 1u, {}u), neg_sc), t2 + 1u < {lim}u))",
            lim.saturating_sub(1),
            lim.saturating_sub(1)
        )
    }
}

fn ext_raw_u16_v2(r: usize, z: usize, sys_tx: usize, n_par_tx: usize) -> String {
    let par_off = r * z;
    if par_off + z <= n_par_tx {
        format!(
            "((in_llrs[base_w_cw + {}u] >> sh16) & 0xFFFFu)",
            (sys_tx + par_off) / 4
        )
    } else {
        "0u".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pk1_par2_vec2_wgsl(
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
    let z2 = z / 2;
    let k = proto.k;
    let k_ldpc = proto.k_ldpc;
    let k_b = proto.k_b_info;
    let n_core = proto.n_core;
    let m_b = proto.m_b_used;
    let wg_size = half_wg * 2;
    let lds_cap = (n_lds_cols * z).max(1);
    let words_per_cw = k.div_ceil(32);
    let fast_i8 =
        is_i8 && proto.n_tx.is_multiple_of(4) && z.is_multiple_of(4) && sys_tx.is_multiple_of(4);
    let unroll_it0 = direct_syn;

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
    let pack_lext_i8 = false;
    let lext_u32_slots = max_ext_slots.div_ceil(2);

    let mut s = String::with_capacity(20 * 1024);
    emit_header(&mut s, is_i8, proto.n_tx);
    if n_spill_cols > 0 {
        writeln!(
            s,
            "@group(0) @binding(4) var<storage, read_write> g_spill: array<f16>;"
        )
        .unwrap();
    }
    if fast_i8 {
        writeln!(
            s,
            r#"
fn load_i8_pair(raw: u32, neg_sc: f16) -> vec2<f16> {{
    let v = vec2<f16>(
        f16(extractBits(bitcast<i32>(raw), 0u, 8u)),
        f16(extractBits(bitcast<i32>(raw), 8u, 8u)),
    ) * neg_sc;
    return clamp(v, vec2<f16>(-25.0h), vec2<f16>(25.0h)) + vec2<f16>(0.0h);
}}"#
        )
        .unwrap();
    }
    let sg_builtins = if use_subgroups {
        "\n    @builtin(subgroup_invocation_id) sg_lid: u32,"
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
fn ldpc_qc_jit_pk1_par2_v2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let cw = wg_id.x;
    let half = u32(lid.x >= {half_wg}u);
    let t = lid.x - half * {half_wg}u;
    let t2 = t << 1u;
    let valid = cw < params.num_codewords;
    let is_act = valid{act_guard};
    let alpha_h = vec2<f16>(f16(params.norm_factor));
    let cap_h = min(alpha_h * 25.0h, vec2<f16>(25.0h));
    let neg_sc = f16(-params.llr_scale);
    let zero2 = vec2<f16>(0.0h, 0.0h);
"#,
        split_cr_decl = if split_core {
            format!("\nvar<workgroup> s_cr: array<vec2<u32>, {}u>;", 2 * z2)
        } else {
            String::new()
        },
        act_guard = if exact_wg {
            "".to_string()
        } else {
            format!(" && t < {z2}u")
        },
    )
    .unwrap();

    if fast_i8 {
        writeln!(
            s,
            "    let base_w_cw = cw * {}u + (t >> 1u);\n    let sh16 = (t & 1u) * 16u;",
            proto.n_tx / 4
        )
        .unwrap();
    }
    if compress_ext {
        writeln!(
            s,
            "    let alpha_q8_h = vec2<f16>(f16(params.norm_factor * 8.0));\n    let half2 = vec2<f16>(0.5h, 0.5h);\n    let cap_q8_h = vec2<f16>(200.0h, 200.0h);"
        )
        .unwrap();
    }
    if n_spill_cols > 0 {
        writeln!(s, "    let spill_base = cw * {}u;", n_spill_cols * z).unwrap();
    }

    let core_rows = m_b.min(4);
    for r in 0..core_rows {
        writeln!(
            s,
            "    var c_m1_{r} = zero2;\n    var c_m2_{r} = zero2;\n    var c_s_{r}: u32 = 0u;"
        )
        .unwrap();
        if !split_core {
            writeln!(s, "    var c_sh_{r}: u32 = 0u;").unwrap();
        }
    }
    if compress_ext {
        for slot in 0..max_ext_slots {
            writeln!(
                s,
                "    var c_q_e{slot}: u32 = 0u;\n    var c_s_e{slot}: u32 = 0u;"
            )
            .unwrap();
        }
    } else {
        for slot in 0..max_ext_slots {
            writeln!(
                s,
                "    var c_m1_e{slot} = zero2;\n    var c_m2_e{slot} = zero2;\n    var c_s_e{slot}: u32 = 0u;"
            )
            .unwrap();
        }
    }
    if pack_lext_i8 {
        for p in 0..lext_u32_slots {
            writeln!(s, "    var lext_q{p}: u32 = 0u;").unwrap();
        }
    } else {
        for slot in 0..max_ext_slots {
            writeln!(s, "    var lext_e{slot} = zero2;").unwrap();
        }
    }

    // 1. 2x-parallel initial channel LLR load (1 word load per pair of i8 bytes!)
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
                "zero2".to_string()
            } else if cb < k_b {
                let base_off = (cb - 2) * z;
                let ld = fast_load_pair_v2(base_off, fast_i8);
                if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                    format!(
                        "select(vec2<f16>(64.0h, 64.0h), {ld}, vec2<bool>(t2 < {cut}u, t2 + 1u < {cut}u))"
                    )
                } else {
                    ld
                }
            } else {
                let par_off = (cb - k_b) * z;
                if par_off + z <= n_par_tx {
                    fast_load_pair_v2(sys_tx + par_off, fast_i8)
                } else if par_off >= n_par_tx {
                    "zero2".to_string()
                } else {
                    let lim = n_par_tx - par_off;
                    let off = sys_tx + par_off;
                    format!(
                        "vec2<f16>(select(0.0h, load_llr_s(cw, {off}u + min(t2, {}u), neg_sc), t2 < {lim}u), select(0.0h, load_llr_s(cw, {off}u + min(t2 + 1u, {}u), neg_sc), t2 + 1u < {lim}u))",
                        lim.saturating_sub(1),
                        lim.saturating_sub(1)
                    )
                }
            };
            match col_loc[cb] {
                ColLoc::PureFiller | ColLoc::LocalReg => {}
                ColLoc::Lds(slot) => {
                    let b = slot * z;
                    writeln!(
                        s,
                        "            {{ let v = {val_expr}; s_post[{b}u + t2] = v.x; s_post[{b}u + t2 + 1u] = v.y; }}"
                    )
                    .unwrap();
                }
                ColLoc::Spill(slot) => {
                    let b = slot * z;
                    writeln!(
                        s,
                        "            {{ let v = {val_expr}; g_spill[spill_base + {b}u + t2] = v.x; g_spill[spill_base + {b}u + t2 + 1u] = v.y; }}"
                    )
                    .unwrap();
                }
            }
        }
        if pack_lext_i8 {
            let h_pairs = h_ext.len().div_ceil(2);
            for p in 0..h_pairs {
                let r0 = h_ext[2 * p];
                let e0 = ext_raw_u16_v2(r0, z, sys_tx, n_par_tx);
                if 2 * p + 1 < h_ext.len() {
                    let r1 = h_ext[2 * p + 1];
                    let e1 = ext_raw_u16_v2(r1, z, sys_tx, n_par_tx);
                    writeln!(s, "            lext_q{p} = {e0} | ({e1} << 16u);").unwrap();
                } else {
                    writeln!(s, "            lext_q{p} = {e0};").unwrap();
                }
            }
        } else {
            for (slot, &r) in h_ext.iter().enumerate() {
                let expr = ext_llr_pair_v2(r, z, sys_tx, n_par_tx, fast_i8);
                writeln!(s, "            lext_e{slot} = {expr};").unwrap();
            }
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

    let direct_core_split = split_core && core_only_syn && !direct_syn;

    let emit_layer_v2 = |s: &mut String, grp: &[usize], is_it0: bool, ind: &str| {
        if split_core && grp.len() == 1 && grp[0] < 4 {
            emit_split_core_v2(
                s,
                grp[0],
                &rows[grp[0]],
                col_loc,
                z,
                z2,
                k,
                k_ldpc,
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
        let emit_one = |s: &mut String, r: usize, inner: &str| {
            emit_ext_row_v2(
                s,
                r,
                slot_of[r],
                &rows[r],
                col_loc,
                z,
                k,
                k_ldpc,
                r >= 4 && compress_ext,
                pack_lext_i8,
                !core_only_syn,
                is_it0,
                inner,
            );
        };
        if !h0_rows.is_empty() && !h1_rows.is_empty() {
            writeln!(s, "{ind}if (is_act) {{").unwrap();
            writeln!(s, "{ind}    if (half == 0u) {{").unwrap();
            let inner = format!("{ind}        ");
            for r in h0_rows {
                emit_one(s, r, &inner);
            }
            writeln!(s, "{ind}    }} else {{").unwrap();
            for r in h1_rows {
                emit_one(s, r, &inner);
            }
            writeln!(s, "{ind}    }}\n{ind}}}").unwrap();
        } else if !h0_rows.is_empty() {
            writeln!(s, "{ind}if (is_act && half == 0u) {{").unwrap();
            let inner = format!("{ind}    ");
            for r in h0_rows {
                emit_one(s, r, &inner);
            }
            writeln!(s, "{ind}}}").unwrap();
        } else {
            writeln!(s, "{ind}if (is_act && half == 1u) {{").unwrap();
            let inner = format!("{ind}    ");
            for r in h1_rows {
                emit_one(s, r, &inner);
            }
            writeln!(s, "{ind}}}").unwrap();
        }
    };

    let emit_syn_v2 = |s: &mut String, ind: &str| {
        let emit_row_s = |s: &mut String, r: usize, slot: usize, inner: &str| {
            write!(s, "{inner}{{ var sp = ").unwrap();
            if r >= 4 {
                if slot < 32 {
                    write!(
                        s,
                        "(((ext_h0_lo >> {slot}u) & 1u) << 15u) | (((ext_h1_lo >> {slot}u) & 1u) << 31u)"
                    )
                    .unwrap();
                } else {
                    let sft = slot - 32;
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
            for &(cb, sh) in &rows[r] {
                let (i0_e, i1_e, need_i0) = emit_idx_pair_v2(sh, z);
                if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                    let rd = read_post_pair_v2(cb, col_loc[cb], z, "idx0", "i1");
                    writeln!(
                        s,
                        "{inner}  {{ let idx0 = {i0_e}; let i1 = {i1_e}; let v = select(vec2<f16>(64.0h), {rd}, vec2<bool>(idx0 < {cut}u, i1 < {cut}u)); sp = sp ^ bitcast<u32>(v); }}"
                    )
                    .unwrap();
                } else if need_i0 {
                    let rd = read_post_pair_v2(cb, col_loc[cb], z, "idx0", &i1_e);
                    writeln!(
                        s,
                        "{inner}  {{ let idx0 = {i0_e}; sp = sp ^ bitcast<u32>({rd}); }}"
                    )
                    .unwrap();
                } else {
                    let rd = read_post_pair_v2(cb, col_loc[cb], z, &i0_e, &i1_e);
                    writeln!(s, "{inner}  sp = sp ^ bitcast<u32>({rd});").unwrap();
                }
            }
            writeln!(s, "{inner}  syn_bits = syn_bits | (sp & 0x80008000u); }}").unwrap();
        };
        let inner = format!("{ind}    ");
        writeln!(s, "{ind}if (half == 0u) {{").unwrap();
        if core_only_syn {
            for r in 0..2usize {
                emit_row_s(s, r, 0, &inner);
            }
        } else if split_core {
            for r in 0..2usize {
                emit_row_s(s, r, 0, &inner);
            }
            for &r in &ext_rows_by_half[0] {
                emit_row_s(s, r, slot_of[r], &inner);
            }
        } else {
            for &r in &all_rows_by_half[0] {
                emit_row_s(s, r, slot_of[r], &inner);
            }
        }
        writeln!(s, "{ind}}} else {{").unwrap();
        if core_only_syn {
            for r in 2..4usize {
                emit_row_s(s, r, 0, &inner);
            }
        } else if split_core {
            for r in 2..4usize {
                emit_row_s(s, r, 0, &inner);
            }
            for &r in &ext_rows_by_half[1] {
                emit_row_s(s, r, slot_of[r], &inner);
            }
        } else {
            for &r in &all_rows_by_half[1] {
                emit_row_s(s, r, slot_of[r], &inner);
            }
        }
        writeln!(s, "{ind}}}").unwrap();
    };

    if unroll_it0 {
        if !core_only_syn {
            writeln!(
                s,
                "        var ext_h0_lo = 0u;\n        var ext_h0_hi = 0u;\n        var ext_h1_lo = 0u;\n        var ext_h1_hi = 0u;"
            )
            .unwrap();
        }
        for (li, grp) in layers.iter().enumerate() {
            emit_layer_v2(&mut s, grp, true, "        ");
            if layer_touches_spill[li] {
                writeln!(s, "        storageBarrier();").unwrap();
            }
            writeln!(s, "        workgroupBarrier();").unwrap();
        }
        writeln!(s, "        var syn_bits = 0u;\n        if (is_act) {{").unwrap();
        emit_syn_v2(&mut s, "            ");
        writeln!(s, "        }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "        let ws = subgroupOr(syn_bits);\n        if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "        if (syn_bits != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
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
            "            var ext_h0_lo = 0u;\n            var ext_h0_hi = 0u;\n            var ext_h1_lo = 0u;\n            var ext_h1_hi = 0u;"
        )
        .unwrap();
    }

    for (li, grp) in layers.iter().enumerate() {
        emit_layer_v2(&mut s, grp, false, "            ");
        if layer_touches_spill[li] {
            writeln!(s, "            storageBarrier();").unwrap();
        }
        writeln!(s, "            workgroupBarrier();").unwrap();
    }

    if direct_syn {
        writeln!(
            s,
            "            var syn_bits = 0u;\n            if (is_act) {{"
        )
        .unwrap();
        emit_syn_v2(&mut s, "                ");
        writeln!(s, "            }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "            let ws = subgroupOr(syn_bits);\n            if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "            if (syn_bits != 0u) {{ atomicOr(&s_flags, 1u); }}"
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
    } else {
        let _ = direct_core_split;
        writeln!(s, "            if (it >= 1u || params.max_iters <= 1u) {{").unwrap();
        writeln!(
            s,
            "                var syn_bits = 0u;\n                if (is_act) {{"
        )
        .unwrap();
        emit_syn_v2(&mut s, "                    ");
        writeln!(s, "                }}").unwrap();
        if use_subgroups {
            writeln!(
                s,
                "                let ws = subgroupOr(syn_bits);\n                if (sg_lid == 0u && ws != 0u) {{ atomicOr(&s_flags, 1u); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "                if (syn_bits != 0u) {{ atomicOr(&s_flags, 1u); }}"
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
    }

    writeln!(s, "        }}").unwrap();
    if unroll_it0 {
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();

    // 4. Coalesced 32-bit packed output writing (1 word per thread in 1 pass when words_per_cw <= wg_size).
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
            "                if (s_post[v] < 0.0h) {{ word = word | (1u << (v - bit0)); }}"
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

    s
}

#[allow(clippy::too_many_arguments)]
fn emit_split_core_v2(
    s: &mut String,
    r: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    z2: usize,
    k: usize,
    k_ldpc: usize,
    is_it0: bool,
    ind: &str,
) {
    let deg = edges.len();
    let mid = deg.div_ceil(2);
    let h_edges: [&[(usize, usize)]; 2] = [&edges[..mid], &edges[mid..]];

    writeln!(
        s,
        "{ind}{{ // split core v2 row {r} (deg={deg}, split={mid}+{})",
        deg - mid
    )
    .unwrap();
    for j in 0..mid {
        writeln!(s, "{ind}    var v{j} = vec2<f16>(64.0h, 64.0h);").unwrap();
    }
    writeln!(
        s,
        "{ind}    var min1 = vec2<f16>(1024.0h, 1024.0h);\n{ind}    var min2 = vec2<f16>(1024.0h, 1024.0h);\n{ind}    var tneg_bits = 0u;"
    )
    .unwrap();

    writeln!(s, "{ind}    if (is_act) {{").unwrap();
    if !is_it0 {
        writeln!(
            s,
            "{ind}        let om1 = c_m1_{r};\n{ind}        let om2 = c_m2_{r};\n{ind}        let oeff_lo = c_s_{r};\n{ind}        let om1i = vec2<u32>(oeff_lo & 0xFu, (oeff_lo >> 16u) & 0xFu);"
        )
        .unwrap();
    }
    for (hi, sub) in h_edges.iter().enumerate() {
        if hi == 0 {
            writeln!(s, "{ind}        if (half == 0u) {{").unwrap();
        } else {
            writeln!(s, "{ind}        }} else {{").unwrap();
        }
        for (j, &(cb, sh)) in sub.iter().enumerate() {
            let (i0_e, i1_e, need_i0) = emit_idx_pair_v2(sh, z);
            let rd = if need_i0 {
                read_post_pair_v2(cb, col_loc[cb], z, "idx0", &i1_e)
            } else {
                read_post_pair_v2(cb, col_loc[cb], z, &i0_e, &i1_e)
            };
            let idx_decl = if need_i0 {
                format!("let idx0 = {i0_e}; ")
            } else {
                String::new()
            };
            let cut_opt = partial_filler_cut(cb, z, k, k_ldpc);
            if is_it0 {
                if let Some(cut) = cut_opt {
                    let i0_v = if need_i0 { "idx0" } else { &i0_e };
                    writeln!(
                        s,
                        "{ind}            {{ {idx_decl}let i1 = {i1_e}; let vj = select(vec2<f16>(64.0h), {rd}, vec2<bool>({i0_v} < {cut}u, i1 < {cut}u)); v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "{ind}            {{ {idx_decl}let vj = {rd}; v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                    )
                    .unwrap();
                }
            } else {
                let osg = unpack_sign_1shift(4, j);
                if let Some(cut) = cut_opt {
                    let i0_v = if need_i0 { "idx0" } else { &i0_e };
                    writeln!(
                        s,
                        "{ind}            {{ {idx_decl}let i1 = {i1_e}; let omag = select(om1, om2, om1i == vec2<u32>({j}u)); let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {osg}); let vj = select(vec2<f16>(64.0h), {rd} - oc, vec2<bool>({i0_v} < {cut}u, i1 < {cut}u)); v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        s,
                        "{ind}            {{ {idx_decl}let omag = select(om1, om2, om1i == vec2<u32>({j}u)); let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {osg}); let vj = {rd} - oc; v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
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
        "{ind}        }}\n{ind}        s_cr[half * {z2}u + t] = vec2<u32>(bitcast<u32>(min1) | (tneg_bits & 0x80008000u), bitcast<u32>(min2));\n{ind}    }}\n{ind}    workgroupBarrier();\n{ind}    if (is_act) {{\n{ind}        let o_raw = s_cr[(1u - half) * {z2}u + t];\n{ind}        let om1_o = bitcast<vec2<f16>>(o_raw.x & 0x7FFF7FFFu);\n{ind}        let om2_o = bitcast<vec2<f16>>(o_raw.y);\n{ind}        let g_min1 = min(min1, om1_o);\n{ind}        let g_min2 = min(max(min1, om1_o), min(min2, om2_o));\n{ind}        let g_tneg = (tneg_bits ^ o_raw.x) & 0x80008000u;\n{ind}        let sc1 = min(alpha_h * g_min1, cap_h);\n{ind}        let sc2 = min(alpha_h * g_min2, cap_h);\n{ind}        c_m1_{r} = sc1;\n{ind}        c_m2_{r} = sc2;\n{ind}        var m1i = vec2<u32>(15u, 15u);\n{ind}        var neff_lo = 0u;"
    )
    .unwrap();

    for (hi, sub) in h_edges.iter().enumerate() {
        if hi == 0 {
            writeln!(s, "{ind}        if (half == 0u) {{").unwrap();
        } else {
            writeln!(s, "{ind}        }} else {{").unwrap();
        }
        for (j, &(cb, sh)) in sub.iter().enumerate() {
            let (i0_e, i1_e, need_i0) = emit_idx_pair_v2(sh, z);
            let save_stmt = if j == 0 {
                "neff_lo = neff_lo | sg;".to_string()
            } else {
                format!("neff_lo = neff_lo | (sg >> {j}u);")
            };
            let idx_decl = if need_i0 {
                format!("let idx0 = {i0_e}; ")
            } else {
                String::new()
            };
            if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
                let i0_v = if need_i0 { "idx0" } else { &i0_e };
                let b_expr = match col_loc[cb] {
                    ColLoc::Lds(slot) => format!("s_post[{}u + ", slot * z),
                    ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + ", slot * z),
                    _ => String::new(),
                };
                writeln!(
                    s,
                    "{ind}            {{ {idx_decl}let i1 = {i1_e}; let is_m1 = abs(v{j}) == g_min1; m1i = select(m1i, vec2<u32>({j}u), is_m1); let nmag = select(sc1, sc2, is_m1); let sg = (g_tneg ^ bitcast<u32>(v{j})) & 0x80008000u; {save_stmt} let po = v{j} + bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg); if ({i0_v} < {cut}u) {{ {b_expr}{i0_v}] = po.x; }} if (i1 < {cut}u) {{ {b_expr}i1] = po.y; }} }}"
                )
                .unwrap();
            } else {
                let wr = if need_i0 {
                    write_post_pair_v2(cb, col_loc[cb], z, "idx0", &i1_e, "po")
                } else {
                    write_post_pair_v2(cb, col_loc[cb], z, &i0_e, &i1_e, "po")
                };
                writeln!(
                    s,
                    "{ind}            {{ {idx_decl}let is_m1 = abs(v{j}) == g_min1; m1i = select(m1i, vec2<u32>({j}u), is_m1); let nmag = select(sc1, sc2, is_m1); let sg = (g_tneg ^ bitcast<u32>(v{j})) & 0x80008000u; {save_stmt} let po = v{j} + bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg); {wr} }}"
                )
                .unwrap();
            }
        }
    }
    writeln!(
        s,
        "{ind}        }}\n{ind}        c_s_{r} = neff_lo | (m1i.x & 0xFu) | ((m1i.y & 0xFu) << 16u);\n{ind}    }}\n{ind}}}"
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn emit_ext_row_v2(
    s: &mut String,
    r: usize,
    ext_slot: usize,
    edges: &[(usize, usize)],
    col_loc: &[ColLoc],
    z: usize,
    k: usize,
    k_ldpc: usize,
    compressed: bool,
    pack_lext_i8: bool,
    need_ext_h: bool,
    is_it0: bool,
    ind: &str,
) {
    let deg = edges.len();
    writeln!(s, "{ind}{{ // v2 row {r} (deg={deg})").unwrap();
    if !is_it0 {
        if compressed {
            writeln!(
                s,
                "{ind}    let oq = c_q_e{ext_slot};\n{ind}    let om1 = vec2<f16>(f16(oq & 0xFFu), f16((oq >> 8u) & 0xFFu)) * 0.125h;\n{ind}    let om2 = vec2<f16>(f16((oq >> 16u) & 0xFFu), f16(oq >> 24u)) * 0.125h;\n{ind}    let oeff_lo = c_s_e{ext_slot};\n{ind}    let om1i = vec2<u32>(oeff_lo & 0xFu, (oeff_lo >> 16u) & 0xFu);"
            )
            .unwrap();
        } else if r < 4 {
            writeln!(
                s,
                "{ind}    let om1 = c_m1_{r};\n{ind}    let om2 = c_m2_{r};\n{ind}    let oeff_lo = c_s_{r};\n{ind}    let oeff_hi = c_sh_{r};\n{ind}    let om1i = vec2<u32>(oeff_hi & 0x1Fu, (oeff_hi >> 16u) & 0x1Fu);"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "{ind}    let om1 = c_m1_e{ext_slot};\n{ind}    let om2 = c_m2_e{ext_slot};\n{ind}    let oeff_lo = c_s_e{ext_slot};\n{ind}    let om1i = vec2<u32>(oeff_lo & 0xFu, (oeff_lo >> 16u) & 0xFu);"
            )
            .unwrap();
        }
    }
    writeln!(
        s,
        "{ind}    var min1 = vec2<f16>(1024.0h, 1024.0h);\n{ind}    var min2 = vec2<f16>(1024.0h, 1024.0h);\n{ind}    var tneg_bits = 0u;"
    )
    .unwrap();

    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let (i0_e, i1_e, need_i0) = emit_idx_pair_v2(sh, z);
        let rd = if need_i0 {
            read_post_pair_v2(cb, col_loc[cb], z, "idx0", &i1_e)
        } else {
            read_post_pair_v2(cb, col_loc[cb], z, &i0_e, &i1_e)
        };
        let idx_decl = if need_i0 {
            format!("let idx0 = {i0_e}; ")
        } else {
            String::new()
        };
        let cut_opt = partial_filler_cut(cb, z, k, k_ldpc);
        if is_it0 {
            if let Some(cut) = cut_opt {
                let i0_v = if need_i0 { "idx0" } else { &i0_e };
                writeln!(
                    s,
                    "{ind}    var v{j} = vec2<f16>(64.0h);\n{ind}    {{ {idx_decl}let i1 = {i1_e}; let vj = select(vec2<f16>(64.0h), {rd}, vec2<bool>({i0_v} < {cut}u, i1 < {cut}u)); v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "{ind}    var v{j} = zero2;\n{ind}    {{ {idx_decl}let vj = {rd}; v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                )
                .unwrap();
            }
        } else {
            let osg = unpack_sign_1shift(r, j);
            if let Some(cut) = cut_opt {
                let i0_v = if need_i0 { "idx0" } else { &i0_e };
                writeln!(
                    s,
                    "{ind}    var v{j} = vec2<f16>(64.0h);\n{ind}    {{ {idx_decl}let i1 = {i1_e}; let omag = select(om1, om2, om1i == vec2<u32>({j}u)); let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {osg}); let vj = select(vec2<f16>(64.0h), {rd} - oc, vec2<bool>({i0_v} < {cut}u, i1 < {cut}u)); v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "{ind}    var v{j} = zero2;\n{ind}    {{ {idx_decl}let omag = select(om1, om2, om1i == vec2<u32>({j}u)); let oc = bitcast<vec2<f16>>(bitcast<u32>(omag) ^ {osg}); let vj = {rd} - oc; v{j} = vj; tneg_bits = tneg_bits ^ bitcast<u32>(vj); let aj = abs(vj);"
                )
                .unwrap();
            }
        }
        if j == 0 {
            writeln!(s, "{ind}      min1 = aj; }}").unwrap();
        } else if j == 1 {
            writeln!(
                s,
                "{ind}      min2 = max(aj, min1); min1 = min(min1, aj); }}"
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "{ind}      min2 = min(min2, max(aj, min1)); min1 = min(min1, aj); }}"
            )
            .unwrap();
        }
    }

    if r >= 4 {
        if pack_lext_i8 {
            let p = ext_slot / 2;
            let sh = (ext_slot & 1) * 16;
            writeln!(
                s,
                "{ind}    let le = load_i8_pair(lext_q{p} >> {sh}u, neg_sc);"
            )
            .unwrap();
        } else {
            writeln!(s, "{ind}    let le = lext_e{ext_slot};").unwrap();
        }
        writeln!(
            s,
            "{ind}    tneg_bits = tneg_bits ^ bitcast<u32>(le);\n{ind}    let ae = abs(le);\n{ind}    min2 = min(min2, max(ae, min1));\n{ind}    min1 = min(min1, ae);"
        )
        .unwrap();
    }

    if compressed {
        writeln!(
            s,
            "{ind}    let qs1 = min(min1 * alpha_q8_h + half2, cap_q8_h);\n{ind}    let qs2 = min(min2 * alpha_q8_h + half2, cap_q8_h);\n{ind}    let q1_0 = u32(qs1.x); let q1_1 = u32(qs1.y);\n{ind}    let q2_0 = u32(qs2.x); let q2_1 = u32(qs2.y);\n{ind}    c_q_e{ext_slot} = q1_0 | (q1_1 << 8u) | (q2_0 << 16u) | (q2_1 << 24u);\n{ind}    let sc1 = vec2<f16>(f16(q1_0), f16(q1_1)) * 0.125h;\n{ind}    let sc2 = vec2<f16>(f16(q2_0), f16(q2_1)) * 0.125h;"
        )
        .unwrap();
    } else if r < 4 {
        writeln!(
            s,
            "{ind}    let sc1 = min(alpha_h * min1, cap_h);\n{ind}    let sc2 = min(alpha_h * min2, cap_h);\n{ind}    c_m1_{r} = sc1;\n{ind}    c_m2_{r} = sc2;"
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "{ind}    let sc1 = min(alpha_h * min1, cap_h);\n{ind}    let sc2 = min(alpha_h * min2, cap_h);\n{ind}    c_m1_e{ext_slot} = sc1;\n{ind}    c_m2_e{ext_slot} = sc2;"
        )
        .unwrap();
    }

    writeln!(
        s,
        "{ind}    var m1i = vec2<u32>({deg}u, {deg}u);\n{ind}    var neff_lo = 0u;"
    )
    .unwrap();
    if r < 4 {
        writeln!(s, "{ind}    var neff_hi = 0u;").unwrap();
    }
    for (j, &(cb, sh)) in edges.iter().enumerate() {
        let (i0_e, i1_e, need_i0) = emit_idx_pair_v2(sh, z);
        let save_stmt = if r < 4 && j >= 16 {
            let k_s = j - 16;
            if k_s == 0 {
                "neff_hi = neff_hi | sg;".to_string()
            } else {
                format!("neff_hi = neff_hi | (sg >> {k_s}u);")
            }
        } else if j == 0 {
            "neff_lo = neff_lo | sg;".to_string()
        } else {
            format!("neff_lo = neff_lo | (sg >> {j}u);")
        };
        let idx_decl = if need_i0 {
            format!("let idx0 = {i0_e}; ")
        } else {
            String::new()
        };
        if let Some(cut) = partial_filler_cut(cb, z, k, k_ldpc) {
            let i0_v = if need_i0 { "idx0" } else { &i0_e };
            let b_expr = match col_loc[cb] {
                ColLoc::Lds(slot) => format!("s_post[{}u + ", slot * z),
                ColLoc::Spill(slot) => format!("g_spill[spill_base + {}u + ", slot * z),
                _ => String::new(),
            };
            writeln!(
                s,
                "{ind}    {{ {idx_decl}let i1 = {i1_e}; let is_m1 = abs(v{j}) == min1; m1i = select(m1i, vec2<u32>({j}u), is_m1); let nmag = select(sc1, sc2, is_m1); let sg = (tneg_bits ^ bitcast<u32>(v{j})) & 0x80008000u; {save_stmt} let po = v{j} + bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg); if ({i0_v} < {cut}u) {{ {b_expr}{i0_v}] = po.x; }} if (i1 < {cut}u) {{ {b_expr}i1] = po.y; }} }}"
            )
            .unwrap();
        } else {
            let wr = if need_i0 {
                write_post_pair_v2(cb, col_loc[cb], z, "idx0", &i1_e, "po")
            } else {
                write_post_pair_v2(cb, col_loc[cb], z, &i0_e, &i1_e, "po")
            };
            writeln!(
                s,
                "{ind}    {{ {idx_decl}let is_m1 = abs(v{j}) == min1; m1i = select(m1i, vec2<u32>({j}u), is_m1); let nmag = select(sc1, sc2, is_m1); let sg = (tneg_bits ^ bitcast<u32>(v{j})) & 0x80008000u; {save_stmt} let po = v{j} + bitcast<vec2<f16>>(bitcast<u32>(nmag) ^ sg); {wr} }}"
            )
            .unwrap();
        }
    }

    if r >= 4 {
        if need_ext_h {
            writeln!(
                s,
                "{ind}    let is_me = ae == min1;\n{ind}    m1i = select(m1i, vec2<u32>({deg}u), is_me);\n{ind}    let emag = select(sc1, sc2, is_me);\n{ind}    let esg = (tneg_bits ^ bitcast<u32>(le)) & 0x80008000u;\n{ind}    let pe_bits = bitcast<u32>(le + bitcast<vec2<f16>>(bitcast<u32>(emag) ^ esg));"
            )
            .unwrap();
            if ext_slot < 32 {
                writeln!(
                    s,
                    "{ind}    ext_h0_lo = ext_h0_lo | (((pe_bits >> 15u) & 1u) << {ext_slot}u);\n{ind}    ext_h1_lo = ext_h1_lo | ((pe_bits >> 31u) << {ext_slot}u);"
                )
                .unwrap();
            } else {
                let sft = ext_slot - 32;
                writeln!(
                    s,
                    "{ind}    ext_h0_hi = ext_h0_hi | (((pe_bits >> 15u) & 1u) << {sft}u);\n{ind}    ext_h1_hi = ext_h1_hi | ((pe_bits >> 31u) << {sft}u);"
                )
                .unwrap();
            }
        } else {
            writeln!(
                s,
                "{ind}    m1i = select(m1i, vec2<u32>({deg}u), ae == min1);"
            )
            .unwrap();
        }
        writeln!(
            s,
            "{ind}    c_s_e{ext_slot} = neff_lo | (m1i.x & 0xFu) | ((m1i.y & 0xFu) << 16u);"
        )
        .unwrap();
    } else {
        writeln!(
            s,
            "{ind}    c_s_{r} = neff_lo;\n{ind}    c_sh_{r} = neff_hi | (m1i.x & 0x1Fu) | ((m1i.y & 0x1Fu) << 16u);"
        )
        .unwrap();
    }
    writeln!(s, "{ind}}}").unwrap();
}
