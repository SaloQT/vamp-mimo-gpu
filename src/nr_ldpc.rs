//! Standards-compliant 3GPP TS 38.212 v17 5G NR Quasi-Cyclic LDPC (BG1 & BG2).
//!
//! Implements:
//! - Exact TS 38.212 Section 5.2.2 Base Graph (`BG1` / `BG2`), `K_b`, lifting size `Z_c`,
//!   and set index `i_LS` selection across all 51 standard lifting sizes (`Z_c = 2..384`).
//! - Exact linear-time dual-diagonal QC-LDPC encoding (`H * c = 0 mod 2`) matching
//!   3GPP TS 38.212 Tables 5.3.2-2 (BG1) & 5.3.2-3 (BG2) and NVIDIA Sionna `LDPC5GEncoder`.
//! - Exact `2 * Z_c` systematic bit puncturing, zero-filler shortening (`[k..k_ldpc]`),
//!   and pruned sparse CSR/CSC Tanner graph export for `GpuMimoEngine::decode_ldpc_batch`.

use crate::ldpc::LdpcGraphCsr;
use crate::nr_ldpc_tables::{BG1_EDGES, BG2_EDGES, LIFTING_SETS};

type ProtoEdge = (u8, u8, [u16; 8]);

/// 3GPP TS 38.212 LDPC Base Graph selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NrBaseGraph {
    Auto,
    Bg1,
    Bg2,
}

/// Compact 3GPP TS 38.212 Quasi-Cyclic protograph descriptor for native layered GPU LDPC decoding.
///
/// Packs only the core base-graph edges (`col_b < k_b_info + 4`) into `proto_u32`:
/// `[row_ptr[0..=m_b_used] | (col_b | (shift << 8)) ...]`. Extension rows `r_b >= 4` carry their
/// implicit degree-1 identity parity column `c_ext = k_b_info + r_b` (shift `0`).
#[derive(Debug, Clone)]
pub struct NrQcProto {
    pub bg: NrBaseGraph,
    pub k: usize,
    pub n_tx: usize,
    pub z: usize,
    pub i_ls: usize,
    pub k_b_info: usize,
    pub k_ldpc: usize,
    pub n_core: usize,
    pub m_b_used: usize,
    /// Packed row+col protograph:
    /// `[row_ptr[0..=m_b] | row_edges (col_b | sh<<8) | col_ptr[0..=n_core] | col_edges (r_b | j<<8 | inv_sh<<16)]`
    pub proto_u32: Vec<u32>,
    pub off_col_ptr: u32,
    pub off_col_edges: u32,
}

impl NrQcProto {
    /// Fallible 3GPP TS 38.212 QC protograph constructor (panic-free for FFI / Python callers).
    pub fn try_new(k: usize, n_tx: usize, bg_choice: NrBaseGraph) -> Option<Self> {
        if k == 0 || n_tx < k || k > 8448 {
            return None;
        }
        let rate = k as f64 / n_tx as f64;
        let bg = match bg_choice {
            NrBaseGraph::Auto => {
                if k <= 292 || (k <= 3824 && rate <= 0.67) || rate <= 0.25 {
                    NrBaseGraph::Bg2
                } else {
                    NrBaseGraph::Bg1
                }
            }
            other => other,
        };
        let k_b_sel = match bg {
            NrBaseGraph::Bg1 => 22,
            NrBaseGraph::Bg2 => {
                if k > 640 {
                    10
                } else if k > 560 {
                    9
                } else if k > 192 {
                    8
                } else {
                    6
                }
            }
            NrBaseGraph::Auto => unreachable!(),
        };
        let mut best_z = usize::MAX;
        for set in LIFTING_SETS {
            for &z in set {
                if k_b_sel * z >= k && z < best_z {
                    best_z = z;
                }
            }
        }
        if best_z == usize::MAX || k <= 2 * best_z {
            return None;
        }
        Some(Self::new(k, n_tx, bg))
    }

    /// Construct a 3GPP TS 38.212 QC protograph with an explicit `(bg, z)` pair (e.g. from OAI).
    pub fn try_new_with_z(bg: NrBaseGraph, z: usize, k: usize, n_tx: usize) -> Option<Self> {
        let (k_b_info, m_b_max, edges): (usize, usize, &[ProtoEdge]) = match bg {
            NrBaseGraph::Bg1 => (22, 46, BG1_EDGES),
            NrBaseGraph::Bg2 => (10, 42, BG2_EDGES),
            NrBaseGraph::Auto => return Self::try_new(k, n_tx, bg),
        };
        let i_ls = LIFTING_SETS.iter().position(|set| set.contains(&z))?;
        let k_ldpc = k_b_info * z;
        let punctured_prefix = 2 * z;
        if k <= punctured_prefix || k > k_ldpc || n_tx < k {
            return None;
        }
        Some(Self::build_with_params(
            bg, z, i_ls, k_b_info, m_b_max, edges, k, n_tx,
        ))
    }

    /// Construct a compact 3GPP TS 38.212 QC protograph without building the lifted CSR graph.
    pub fn new(k: usize, n_tx: usize, bg_choice: NrBaseGraph) -> Self {
        assert!(k > 0 && n_tx >= k, "Require 0 < k <= n_tx");
        let rate = k as f64 / n_tx as f64;
        let bg = match bg_choice {
            NrBaseGraph::Auto => {
                if k <= 292 || (k <= 3824 && rate <= 0.67) || rate <= 0.25 {
                    NrBaseGraph::Bg2
                } else {
                    NrBaseGraph::Bg1
                }
            }
            other => other,
        };

        let (k_b_sel, k_b_info, m_b_max, edges): (usize, usize, usize, &[ProtoEdge]) = match bg {
            NrBaseGraph::Bg1 => (22, 22, 46, BG1_EDGES),
            NrBaseGraph::Bg2 => {
                let kb = if k > 640 {
                    10
                } else if k > 560 {
                    9
                } else if k > 192 {
                    8
                } else {
                    6
                };
                (kb, 10, 42, BG2_EDGES)
            }
            NrBaseGraph::Auto => unreachable!(),
        };

        let mut best_z = usize::MAX;
        let mut best_ils = 0usize;
        for (ils, set) in LIFTING_SETS.iter().enumerate() {
            for &z in *set {
                if k_b_sel * z >= k && z < best_z {
                    best_z = z;
                    best_ils = ils;
                }
            }
        }
        assert!(
            best_z != usize::MAX,
            "Information block length k={k} exceeds max 5G NR codeblock size"
        );
        Self::build_with_params(bg, best_z, best_ils, k_b_info, m_b_max, edges, k, n_tx)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_params(
        bg: NrBaseGraph,
        z: usize,
        i_ls: usize,
        k_b_info: usize,
        m_b_max: usize,
        edges: &[ProtoEdge],
        k: usize,
        n_tx: usize,
    ) -> Self {
        let k_ldpc = k_b_info * z;
        let punctured_prefix = 2 * z;
        assert!(
            k > punctured_prefix,
            "k={k} must exceed 2*Z={} (use larger k or explicit BG)",
            punctured_prefix
        );

        let sys_tx = k - punctured_prefix;
        let n_par_tx = n_tx - sys_tx;
        let m_b_used = n_par_tx.div_ceil(z).clamp(4, m_b_max);
        let n_core = k_b_info + 4;

        let mut row_edges: Vec<Vec<(u8, u16)>> = vec![Vec::new(); m_b_used];
        let mut ext_seen = vec![false; m_b_used];
        for &(rb, cb, ref shifts) in edges {
            let r_blk = rb as usize;
            let c_blk = cb as usize;
            if r_blk >= m_b_used || c_blk >= k_b_info + m_b_used {
                continue;
            }
            let sh = ((shifts[i_ls] as usize) % z) as u16;
            if c_blk < n_core {
                row_edges[r_blk].push((cb, sh));
            } else {
                assert!(
                    r_blk >= 4 && c_blk == k_b_info + r_blk && sh == 0,
                    "Unexpected non-core 3GPP edge (r={r_blk}, c={c_blk}, sh={sh})"
                );
                ext_seen[r_blk] = true;
            }
        }
        for (r_blk, &seen) in ext_seen.iter().enumerate().skip(4) {
            assert!(seen, "Missing extension diagonal edge at row {r_blk}");
        }

        let mut proto_u32 = Vec::with_capacity(m_b_used + 1 + n_core + 1 + 640);
        proto_u32.resize(m_b_used + 1, 0u32);
        let mut col_edges: Vec<Vec<u32>> = vec![Vec::new(); n_core];
        let mut edge_count = 0u32;
        for (r_blk, edges_r) in row_edges.iter_mut().enumerate() {
            assert!(
                r_blk < 4 || edges_r.len() <= 9,
                "Extension row {r_blk} core degree {} exceeds 9",
                edges_r.len()
            );
            edges_r.sort_unstable_by_key(|&(c, _)| c);
            proto_u32[r_blk] = edge_count;
            for (j_in_row, &(cb, sh)) in edges_r.iter().enumerate() {
                proto_u32.push((cb as u32) | ((sh as u32) << 8));
                let inv_sh = if sh == 0 {
                    0u32
                } else {
                    (z - sh as usize) as u32
                };
                col_edges[cb as usize]
                    .push((r_blk as u32) | ((j_in_row as u32) << 8) | (inv_sh << 16));
                edge_count += 1;
            }
        }
        proto_u32[m_b_used] = edge_count;

        let off_col_ptr = proto_u32.len() as u32;
        let off_col_edges = off_col_ptr + (n_core as u32) + 1;
        proto_u32.resize(off_col_edges as usize, 0u32);
        let mut col_e_cnt = 0u32;
        for (cb, celist) in col_edges.iter().enumerate() {
            proto_u32[off_col_ptr as usize + cb] = col_e_cnt;
            proto_u32.extend_from_slice(celist);
            col_e_cnt += celist.len() as u32;
        }
        proto_u32[off_col_ptr as usize + n_core] = col_e_cnt;

        Self {
            bg,
            k,
            n_tx,
            z,
            i_ls,
            k_b_info,
            k_ldpc,
            n_core,
            m_b_used,
            proto_u32,
            off_col_ptr,
            off_col_edges,
        }
    }

    /// Cache key uniquely identifying this base-graph + lifting + active-row configuration.
    pub fn cache_key(&self) -> (u8, usize, usize, usize, usize) {
        let bg_id = match self.bg {
            NrBaseGraph::Bg1 => 1,
            NrBaseGraph::Bg2 => 2,
            NrBaseGraph::Auto => 0,
        };
        (bg_id, self.k, self.n_tx, self.z, self.m_b_used)
    }
}

/// Complete 3GPP TS 38.212 5G NR QC-LDPC code instance (encoder + pruned GPU/CPU decoder graph).
#[derive(Debug, Clone)]
pub struct NrLdpcCode {
    pub bg: NrBaseGraph,
    pub k: usize,
    pub n_tx: usize,
    pub z: usize,
    pub i_ls: usize,
    pub k_b_info: usize,
    pub k_ldpc: usize,
    pub n_graph: usize,
    pub m_graph: usize,
    pub punctured_prefix: usize,
    /// Pruned sparse CSR/CSC graph of shape `[m_graph x n_graph]` ready for GPU BP decoding.
    pub graph: LdpcGraphCsr,
    /// Per-check-row neighbor list for CPU min-sum reference decoding.
    check_vars: Vec<Vec<usize>>,
}

/// Circularly shift-mul: `(I(s) * x)[r] = x[(r + s) % z]` (3GPP TS 38.212 right-shifted identity).
#[inline]
fn xor_circ_mul(dst: &mut [u8], src: &[u8], shift: usize) {
    let z = dst.len();
    let s = shift % z;
    for r in 0..z {
        dst[r] ^= src[(r + s) % z];
    }
}

/// Inverse of `I(s)`: `(I(s)^(-1) * y)[c] = y[(c + z - s) % z]`.
#[inline]
fn circ_inv(src: &[u8], shift: usize) -> Vec<u8> {
    let z = src.len();
    let s = shift % z;
    let mut out = vec![0u8; z];
    for c in 0..z {
        out[c] = src[(c + z - s) % z];
    }
    out
}

impl NrLdpcCode {
    /// Construct a 3GPP TS 38.212 5G NR LDPC code for `(k, n_tx)` information/transmitted bits.
    pub fn new(k: usize, n_tx: usize, bg_choice: NrBaseGraph) -> Self {
        assert!(k > 0 && n_tx >= k, "Require 0 < k <= n_tx");
        let rate = k as f64 / n_tx as f64;
        let bg = match bg_choice {
            NrBaseGraph::Auto => {
                if k <= 292 || (k <= 3824 && rate <= 0.67) || rate <= 0.25 {
                    NrBaseGraph::Bg2
                } else {
                    NrBaseGraph::Bg1
                }
            }
            other => other,
        };

        let (k_b_sel, k_b_info, m_b_max, edges): (usize, usize, usize, &[ProtoEdge]) = match bg {
            NrBaseGraph::Bg1 => (22, 22, 46, BG1_EDGES),
            NrBaseGraph::Bg2 => {
                let kb = if k > 640 {
                    10
                } else if k > 560 {
                    9
                } else if k > 192 {
                    8
                } else {
                    6
                };
                (kb, 10, 42, BG2_EDGES)
            }
            NrBaseGraph::Auto => unreachable!(),
        };

        // TS 38.212 Table 5.3.2-1: smallest Z_c such that k_b_sel * Z_c >= k
        let mut best_z = usize::MAX;
        let mut best_ils = 0usize;
        for (ils, set) in LIFTING_SETS.iter().enumerate() {
            for &z in *set {
                if k_b_sel * z >= k && z < best_z {
                    best_z = z;
                    best_ils = ils;
                }
            }
        }
        assert!(
            best_z != usize::MAX,
            "Information block length k={k} exceeds max 5G NR codeblock size"
        );
        let z = best_z;
        let i_ls = best_ils;
        let k_ldpc = k_b_info * z;
        let punctured_prefix = 2 * z;
        assert!(
            k > punctured_prefix,
            "k={k} must exceed 2*Z={} (use larger k or explicit BG)",
            punctured_prefix
        );

        let sys_tx = k - punctured_prefix;
        let n_par_tx = n_tx - sys_tx;
        // Minimum 4 core parity blocks + enough extension parity blocks to cover `n_par_tx`
        let m_b_used = n_par_tx.div_ceil(z).clamp(4, m_b_max);
        let m_graph = m_b_used * z;
        let n_graph = (k_b_info + m_b_used) * z;

        // Build pruned sparse parity-check matrix (CSR + CSC) over active rows 0..m_b_used
        let mut check_vars: Vec<Vec<usize>> = vec![Vec::new(); m_graph];
        for &(rb, cb, ref shifts) in edges {
            let r_blk = rb as usize;
            let c_blk = cb as usize;
            if r_blk >= m_b_used || c_blk >= k_b_info + m_b_used {
                continue;
            }
            let sh = (shifts[i_ls] as usize) % z;
            for t in 0..z {
                let row = r_blk * z + t;
                let col = c_blk * z + ((t + sh) % z);
                check_vars[row].push(col);
            }
        }
        for row_v in &mut check_vars {
            row_v.sort_unstable();
        }

        let mut check_ptr = Vec::with_capacity(m_graph + 1);
        let mut edge_var = Vec::new();
        let mut var_edge_lists: Vec<Vec<u32>> = vec![Vec::new(); n_graph];
        check_ptr.push(0u32);
        for vars in &check_vars {
            for &v in vars {
                let eid = edge_var.len() as u32;
                edge_var.push(v as u32);
                var_edge_lists[v].push(eid);
            }
            check_ptr.push(edge_var.len() as u32);
        }

        let mut var_ptr = Vec::with_capacity(n_graph + 1);
        let mut var_edges = Vec::with_capacity(edge_var.len());
        var_ptr.push(0u32);
        for elist in &var_edge_lists {
            var_edges.extend_from_slice(elist);
            var_ptr.push(var_edges.len() as u32);
        }

        let graph = LdpcGraphCsr {
            n: n_graph,
            m: m_graph,
            num_edges: edge_var.len(),
            check_ptr,
            edge_var,
            var_ptr,
            var_edges,
        };

        Self {
            bg,
            k,
            n_tx,
            z,
            i_ls,
            k_b_info,
            k_ldpc,
            n_graph,
            m_graph,
            punctured_prefix,
            graph,
            check_vars,
        }
    }

    /// Encode `info_bits` (`len == k`) into the full internal codeword (`len == n_graph`),
    /// satisfying `H * c = 0 mod 2` across all active check rows.
    pub fn encode_full(&self, info_bits: &[u8]) -> Vec<u8> {
        assert_eq!(info_bits.len(), self.k);
        let z = self.z;
        let kb = self.k_b_info;
        let m_b_used = self.m_graph / z;
        let edges = match self.bg {
            NrBaseGraph::Bg1 => BG1_EDGES,
            NrBaseGraph::Bg2 => BG2_EDGES,
            NrBaseGraph::Auto => unreachable!(),
        };

        let mut cw = vec![0u8; self.n_graph];
        cw[..self.k].copy_from_slice(info_bits);
        // Filler bits cw[k..k_ldpc] remain 0

        // 1. Compute lambda[0..4] = A * s (mod 2)
        let mut lam = vec![vec![0u8; z]; 4];
        let mut s_end = 0usize;
        let mut s_mid = 0usize;
        let mid_row = match self.bg {
            NrBaseGraph::Bg1 => 1usize,
            NrBaseGraph::Bg2 => 2usize,
            NrBaseGraph::Auto => unreachable!(),
        };

        for &(rb, cb, ref shifts) in edges {
            let r_blk = rb as usize;
            let c_blk = cb as usize;
            if r_blk >= 4 {
                continue;
            }
            let sh = (shifts[self.i_ls] as usize) % z;
            if c_blk < kb {
                xor_circ_mul(&mut lam[r_blk], &cw[c_blk * z..(c_blk + 1) * z], sh);
            } else if c_blk == kb {
                if r_blk == 0 {
                    s_end = sh;
                } else if r_blk == mid_row {
                    s_mid = sh;
                }
            }
        }

        // 2. Solve 4x4 dual-diagonal core:
        //    p0 = I(s_mid)^(-1) * (lam[0] ^ lam[1] ^ lam[2] ^ lam[3])
        let mut lam_sum = vec![0u8; z];
        for t in 0..z {
            lam_sum[t] = lam[0][t] ^ lam[1][t] ^ lam[2][t] ^ lam[3][t];
        }
        let p0 = circ_inv(&lam_sum, s_mid);
        let mut p1 = lam[0].clone();
        xor_circ_mul(&mut p1, &p0, s_end);

        let mut p2 = vec![0u8; z];
        let mut p3 = vec![0u8; z];
        match self.bg {
            NrBaseGraph::Bg1 => {
                // Row 1: lam[1] + I(s_mid)*p0 + p1 + p2 = 0
                for t in 0..z {
                    p2[t] = lam[1][t] ^ p1[t];
                }
                xor_circ_mul(&mut p2, &p0, s_mid);
                // Row 2: lam[2] + p2 + p3 = 0
                for t in 0..z {
                    p3[t] = lam[2][t] ^ p2[t];
                }
            }
            NrBaseGraph::Bg2 => {
                // Row 1: lam[1] + p1 + p2 = 0
                for t in 0..z {
                    p2[t] = lam[1][t] ^ p1[t];
                }
                // Row 2: lam[2] + I(s_mid)*p0 + p2 + p3 = 0
                for t in 0..z {
                    p3[t] = lam[2][t] ^ p2[t];
                }
                xor_circ_mul(&mut p3, &p0, s_mid);
            }
            NrBaseGraph::Auto => unreachable!(),
        }

        cw[kb * z..(kb + 1) * z].copy_from_slice(&p0);
        cw[(kb + 1) * z..(kb + 2) * z].copy_from_slice(&p1);
        cw[(kb + 2) * z..(kb + 3) * z].copy_from_slice(&p2);
        cw[(kb + 3) * z..(kb + 4) * z].copy_from_slice(&p3);

        // 3. Extension parity rows 4..m_b_used (pure identity diagonal => direct XOR)
        for &(rb, cb, ref shifts) in edges {
            let r_blk = rb as usize;
            let c_blk = cb as usize;
            if r_blk < 4 || r_blk >= m_b_used || c_blk >= kb + 4 {
                continue;
            }
            let sh = (shifts[self.i_ls] as usize) % z;
            let src_start = c_blk * z;
            let dst_start = (kb + r_blk) * z;
            let src_copy: Vec<u8> = cw[src_start..src_start + z].to_vec();
            xor_circ_mul(&mut cw[dst_start..dst_start + z], &src_copy, sh);
        }

        cw
    }

    /// Return the compact Quasi-Cyclic protograph descriptor for native layered GPU decoding.
    pub fn qc_proto(&self) -> NrQcProto {
        NrQcProto::new(self.k, self.n_tx, self.bg)
    }

    /// Encode `info_bits` (`len == k`) into the exact 3GPP TS 38.212 transmitted codeword
    /// (`len == n_tx`): skips the first `2 * Z` punctured systematic bits and zero-filler bits.
    pub fn encode_tx(&self, info_bits: &[u8]) -> Vec<u8> {
        let full = self.encode_full(info_bits);
        let sys_tx = self.k - self.punctured_prefix;
        let n_par_tx = self.n_tx - sys_tx;
        let mut out = Vec::with_capacity(self.n_tx);
        out.extend_from_slice(&full[self.punctured_prefix..self.k]);
        out.extend_from_slice(&full[self.k_ldpc..self.k_ldpc + n_par_tx]);
        out
    }

    /// Map transmitted channel LLRs (`len == n_tx`, `log(P(b=1)/P(b=0))`) into full graph LLRs
    /// (`len == n_graph`) with `0.0` at punctured `0..2Z` and `-20.0` at shortened filler bits.
    pub fn expand_tx_llrs(&self, tx_llrs: &[f32]) -> Vec<f32> {
        assert_eq!(tx_llrs.len(), self.n_tx);
        let mut out = vec![0.0_f32; self.n_graph];
        let sys_tx = self.k - self.punctured_prefix;
        out[self.punctured_prefix..self.k].copy_from_slice(&tx_llrs[..sys_tx]);
        for v in &mut out[self.k..self.k_ldpc] {
            *v = -20.0; // Known zero-filler bits
        }
        let n_par_tx = self.n_tx - sys_tx;
        let fit = n_par_tx.min(self.n_graph - self.k_ldpc);
        out[self.k_ldpc..self.k_ldpc + fit].copy_from_slice(&tx_llrs[sys_tx..sys_tx + fit]);
        out
    }

    /// Verify parity-check syndrome `H * full_cw == 0 mod 2`.
    pub fn syndrome_ok(&self, full_cw: &[u8]) -> bool {
        if full_cw.len() != self.n_graph {
            return false;
        }
        self.check_vars
            .iter()
            .all(|vars| vars.iter().fold(0u8, |acc, &v| acc ^ full_cw[v]) == 0)
    }

    /// Exact CPU reference Normalized Min-Sum LDPC BP decoder over `graph` (`LLR = log(P(b=1)/P(b=0))`).
    pub fn decode_min_sum_cpu(
        &self,
        graph_llrs: &[f32],
        max_iters: usize,
        norm_factor: f32,
    ) -> (Vec<u8>, bool) {
        assert_eq!(graph_llrs.len(), self.n_graph);
        let mut c2v: Vec<Vec<f32>> = self
            .check_vars
            .iter()
            .map(|vars| vec![0.0_f32; vars.len()])
            .collect();
        let mut post: Vec<f32> = graph_llrs.to_vec();
        let mut hard: Vec<u8> = post.iter().map(|&l| u8::from(l > 0.0)).collect();
        if self.syndrome_ok(&hard) {
            return (hard, true);
        }

        for _ in 0..max_iters {
            for (c, vars) in self.check_vars.iter().enumerate() {
                let deg = vars.len();
                let mut prod_sign = 1i32;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut min1_idx = 0usize;
                let mut signs = [1i32; 32];
                for (k, &v) in vars.iter().enumerate() {
                    let v2c = (post[v] - c2v[c][k]).clamp(-30.0, 30.0);
                    let s = if v2c > 0.0 { -1 } else { 1 };
                    signs[k] = s;
                    prod_sign *= s;
                    let mag = v2c.abs();
                    if mag < min1 {
                        min2 = min1;
                        min1 = mag;
                        min1_idx = k;
                    } else if mag < min2 {
                        min2 = mag;
                    }
                }
                for k in 0..deg {
                    let s_out = -(prod_sign * signs[k]) as f32;
                    let mag = if k == min1_idx { min2 } else { min1 };
                    c2v[c][k] = (norm_factor * s_out * mag).clamp(-30.0, 30.0);
                }
            }

            post.copy_from_slice(graph_llrs);
            for (c, vars) in self.check_vars.iter().enumerate() {
                for (k, &v) in vars.iter().enumerate() {
                    post[v] += c2v[c][k];
                }
            }
            for (h, &p) in hard.iter_mut().zip(post.iter()) {
                *h = u8::from(p > 0.0);
            }
            if self.syndrome_ok(&hard) {
                return (hard, true);
            }
        }
        (hard, false)
    }
}
