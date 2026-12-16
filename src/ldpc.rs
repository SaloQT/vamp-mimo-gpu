//! Clean-room Rate-1/2 systematic dual-diagonal LDPC encoder and Normalized
//! Min-Sum Belief Propagation decoder for real end-to-end coded BLER testing.
//!
//! Structure: `H = [H_info | H_parity]` of size `M x 2M` (`K = M`, `N = 2M`),
//! where `H_info` is a 4-cycle-free sparse regular-column-weight-3 matrix and
//! `H_parity` is lower bidiagonal (so systematic encoding is exact `O(M)` XOR).

use crate::constellation::Rng;

#[derive(Debug, Clone)]
pub struct LdpcCode {
    pub k: usize,
    pub n: usize,
    pub m: usize,
    /// For each check node `c in 0..m`, list of connected variable nodes `v in 0..n`.
    pub check_vars: Vec<Vec<usize>>,
    /// For each variable node `v in 0..n`, list of `(check_idx, local_pos_in_check)`.
    pub var_checks: Vec<Vec<(usize, usize)>>,
    /// Sparse rows of `H_info` (indices in `0..k`) for fast systematic encoding.
    info_rows: Vec<Vec<usize>>,
}

/// Sparse CSR (check -> edges) + CSC (var -> edges) graph representation ready for GPU upload.
#[derive(Debug, Clone)]
pub struct LdpcGraphCsr {
    pub n: usize,
    pub m: usize,
    pub num_edges: usize,
    pub check_ptr: Vec<u32>,
    pub edge_var: Vec<u32>,
    pub var_ptr: Vec<u32>,
    pub var_edges: Vec<u32>,
}

impl LdpcGraphCsr {
    /// Pack `[check_ptr | edge_var | var_ptr | var_edges]` into one contiguous `Vec<u32>`
    /// and return `(packed, off_edge_var, off_var_ptr, off_var_edges)`.
    pub fn pack_u32(&self) -> (Vec<u32>, u32, u32, u32) {
        let off_ev = self.check_ptr.len() as u32;
        let off_vp = off_ev + self.edge_var.len() as u32;
        let off_ve = off_vp + self.var_ptr.len() as u32;
        let mut buf = Vec::with_capacity(
            self.check_ptr.len() + self.edge_var.len() + self.var_ptr.len() + self.var_edges.len(),
        );
        buf.extend_from_slice(&self.check_ptr);
        buf.extend_from_slice(&self.edge_var);
        buf.extend_from_slice(&self.var_ptr);
        buf.extend_from_slice(&self.var_edges);
        (buf, off_ev, off_vp, off_ve)
    }
}

impl LdpcCode {
    /// Export the parity-check Tanner graph in CSR + CSC format for GPU BP decoding.
    pub fn to_csr_csc(&self) -> LdpcGraphCsr {
        let mut check_ptr = Vec::with_capacity(self.m + 1);
        let mut edge_var = Vec::new();
        let mut var_edge_lists: Vec<Vec<u32>> = vec![Vec::new(); self.n];

        check_ptr.push(0u32);
        for vars in &self.check_vars {
            for &v in vars {
                let edge_id = edge_var.len() as u32;
                edge_var.push(v as u32);
                var_edge_lists[v].push(edge_id);
            }
            check_ptr.push(edge_var.len() as u32);
        }

        let mut var_ptr = Vec::with_capacity(self.n + 1);
        let mut var_edges = Vec::with_capacity(edge_var.len());
        var_ptr.push(0u32);
        for edges in &var_edge_lists {
            var_edges.extend_from_slice(edges);
            var_ptr.push(var_edges.len() as u32);
        }

        LdpcGraphCsr {
            n: self.n,
            m: self.m,
            num_edges: edge_var.len(),
            check_ptr,
            edge_var,
            var_ptr,
            var_edges,
        }
    }

    /// Construct a deterministic Rate-1/2 systematic LDPC code of block length
    /// `n = 2 * k` (`k` info bits, `k` parity bits), avoiding 4-cycles in `H_info`.
    pub fn rate_half(k: usize, seed: u64) -> Self {
        let m = k;
        let n = 2 * k;
        let mut rng = Rng::new(seed);

        let mut info_rows: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut row_deg = vec![0usize; m];

        // Build column-weight-3 H_info greedily picking lowest-degree rows while
        // avoiding 4-cycles (sharing >= 2 rows with any previous column).
        let col_weight = 3usize.min(m);
        for v in 0..k {
            let mut chosen = Vec::with_capacity(col_weight);
            for _ in 0..col_weight {
                // Sample a small tournament of low-degree candidate rows
                let mut best_r = None;
                let mut best_score = usize::MAX;
                for _ in 0..24 {
                    let r = (rng.next_u64() as usize) % m;
                    if chosen.contains(&r) {
                        continue;
                    }
                    // Count 4-cycles introduced if we add row `r` alongside `chosen`
                    let mut cycles = 0usize;
                    for &prev_r in &chosen {
                        for &other_v in &info_rows[r] {
                            if col_rows[other_v].contains(&prev_r) {
                                cycles += 1;
                            }
                        }
                    }
                    let score = cycles * 1000 + row_deg[r];
                    if score < best_score {
                        best_score = score;
                        best_r = Some(r);
                    }
                }
                let r = best_r.unwrap_or_else(|| {
                    (0..m)
                        .filter(|cand| !chosen.contains(cand))
                        .min_by_key(|&cand| row_deg[cand])
                        .expect("m >= col_weight")
                });
                chosen.push(r);
                info_rows[r].push(v);
                col_rows[v].push(r);
                row_deg[r] += 1;
            }
        }

        // Assemble full H = [H_info | H_parity], where H_parity is lower bidiagonal:
        // check c connects to parity var (k + c), and if c > 0 also to (k + c - 1).
        let mut check_vars = Vec::with_capacity(m);
        let mut var_checks = vec![Vec::new(); n];
        for (c, info_row) in info_rows.iter().enumerate() {
            let mut vars = info_row.clone();
            if c > 0 {
                vars.push(k + c - 1);
            }
            vars.push(k + c);
            vars.sort_unstable();
            for (pos, &v) in vars.iter().enumerate() {
                var_checks[v].push((c, pos));
            }
            check_vars.push(vars);
        }

        Self {
            k,
            n,
            m,
            check_vars,
            var_checks,
            info_rows,
        }
    }

    /// Systematic encoding: returns codeword of length `2 * k` where `[0..k]` is `info`.
    pub fn encode(&self, info: &[u8]) -> Vec<u8> {
        assert_eq!(info.len(), self.k);
        let mut cw = Vec::with_capacity(self.n);
        cw.extend_from_slice(info);
        let mut acc = 0u8;
        for row in &self.info_rows {
            let mut s = 0u8;
            for &v in row {
                s ^= info[v] & 1;
            }
            acc ^= s;
            cw.push(acc);
        }
        cw
    }

    /// Check if `bits` (length `n`) satisfies all parity checks `H * bits = 0 (mod 2)`.
    pub fn syndrome_ok(&self, bits: &[u8]) -> bool {
        for vars in &self.check_vars {
            let mut parity = 0u8;
            for &v in vars {
                parity ^= bits[v] & 1;
            }
            if parity != 0 {
                return false;
            }
        }
        true
    }

    /// Normalized Min-Sum Belief Propagation decoder.
    ///
    /// Convention: `llrs[v] = log(P(bit_v = 1) / P(bit_v = 0))` (so `llr >= 0 => bit = 1`).
    /// Returns `(decoded_codeword, converged)`.
    pub fn decode_min_sum(
        &self,
        llrs: &[f32],
        max_iters: usize,
        norm_factor: f32,
    ) -> (Vec<u8>, bool) {
        assert_eq!(llrs.len(), self.n);
        // Convert to standard BP sign convention where positive means bit = 0
        // so sign multiplication matches XOR parity naturally.
        let ch_llr: Vec<f32> = llrs.iter().map(|&l| (-l).clamp(-25.0, 25.0)).collect();

        // c2v[c][pos]: message from check c to its pos-th variable
        let mut c2v: Vec<Vec<f32>> = self
            .check_vars
            .iter()
            .map(|vars| vec![0.0_f32; vars.len()])
            .collect();
        let mut post = ch_llr.clone();
        let mut hard = vec![0u8; self.n];

        for _iter in 0..max_iters {
            // Hard decision check for early exit
            for (v, &p) in post.iter().enumerate() {
                hard[v] = u8::from(p < 0.0);
            }
            if self.syndrome_ok(&hard) {
                return (hard, true);
            }

            // Check-node update (Normalized Min-Sum)
            for (c, vars) in self.check_vars.iter().enumerate() {
                let deg = vars.len();
                let mut total_sign = 1.0_f32;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut min1_pos = 0usize;

                let mut v2c_buf = [0.0_f32; 32];
                for pos in 0..deg {
                    let v = vars[pos];
                    let msg = (post[v] - c2v[c][pos]).clamp(-25.0, 25.0);
                    v2c_buf[pos] = msg;
                    if msg < 0.0 {
                        total_sign = -total_sign;
                    }
                    let a = msg.abs();
                    if a < min1 {
                        min2 = min1;
                        min1 = a;
                        min1_pos = pos;
                    } else if a < min2 {
                        min2 = a;
                    }
                }

                for pos in 0..deg {
                    let sgn = if v2c_buf[pos] < 0.0 {
                        -total_sign
                    } else {
                        total_sign
                    };
                    let mag = if pos == min1_pos { min2 } else { min1 };
                    c2v[c][pos] = (sgn * norm_factor * mag).clamp(-25.0, 25.0);
                }
            }

            // Variable-node posterior update
            for v in 0..self.n {
                let mut sum = ch_llr[v];
                for &(c, pos) in &self.var_checks[v] {
                    sum += c2v[c][pos];
                }
                post[v] = sum;
            }
        }

        for (v, &p) in post.iter().enumerate() {
            hard[v] = u8::from(p < 0.0);
        }
        let ok = self.syndrome_ok(&hard);
        (hard, ok)
    }
}
