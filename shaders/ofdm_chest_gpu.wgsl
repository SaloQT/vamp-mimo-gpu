// Cross-Vendor GPU 5G NR OFDM DMRS Pilot-Aided Channel Estimator (LS + Wiener LMMSE).
//
// Stage 1 (`ofdm_chest_ls`):
//   H_ls[slot, p] = (Y_p[slot, p] @ P^H) * inv_pilot_energy
//   where Y_p is [M_rx, L_p] complex and P is [N_tx, L_p] orthogonal DMRS pilot matrix.
//
// Stage 2 (`ofdm_chest_interp`):
//   H_est[slot, k] = sum_{p=0}^{n_pilots-1} W_freq[k, p] * H_ls[slot, p]
//   Applies complex frequency-domain Wiener/LMMSE (or linear LS) interpolation across all
//   N_sc OFDM subcarriers, outputting BOTH complex H_est and real-equivalent A_est ready
//   for direct GPU-resident MIMO detection (zero CPU round-trip!).

struct ChestParams {
    m_rx: u32,
    n_tx: u32,
    l_pilots: u32,     // number of orthogonal pilot symbols (>= n_tx)
    n_pilots: u32,     // number of pilot subcarriers per slot
    n_sc: u32,         // total OFDM subcarriers per slot
    num_slots: u32,
    inv_pilot_energy: f32, // 1.0 / E_p where P @ P^H = E_p * I
    real_scale: f32,       // 1/sqrt(2) to convert H_c -> real-equivalent A for unit-var PAM
}

@group(0) @binding(0) var<uniform> params: ChestParams;
@group(0) @binding(1) var<storage, read> y_pilots: array<f32>;        // [num_slots, n_pilots, m_rx, l_pilots, 2]
@group(0) @binding(2) var<storage, read> pilot_mat: array<f32>;       // [n_tx, l_pilots, 2] complex P
@group(0) @binding(3) var<storage, read> w_freq: array<f32>;          // [n_sc, n_pilots, 2] complex Wiener/interp weights
@group(0) @binding(4) var<storage, read_write> h_ls: array<f32>;      // [num_slots, n_pilots, m_rx, n_tx, 2]
@group(0) @binding(5) var<storage, read_write> h_est_c: array<f32>;   // [num_slots, n_sc, m_rx, n_tx, 2]
@group(0) @binding(6) var<storage, read_write> a_est_real: array<f32>;// [num_slots * n_sc, 2*m_rx, 2*n_tx]

// Stage 1: Orthogonal DMRS Least-Squares estimation at every (slot, pilot_subcarrier)
// Dispatch: (num_slots * n_pilots, 1, 1)
@compute @workgroup_size(64)
fn ofdm_chest_ls(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sp = wg_id.x;
    let total_sp = params.num_slots * params.n_pilots;
    if (sp >= total_sp) {
        return;
    }
    let m_rx = params.m_rx;
    let n_tx = params.n_tx;
    let lp = params.l_pilots;
    let inv_ep = params.inv_pilot_energy;
    let total_entries = m_rx * n_tx;

    let y_base = sp * m_rx * lp * 2u;
    let h_base = sp * total_entries * 2u;

    var idx = lid.x;
    loop {
        if (idx >= total_entries) { break; }
        let r = idx / n_tx;
        let c = idx - r * n_tx;

        // Complex dot product: sum_t Y[r, t] * conj(P[c, t])
        var sum_re = 0.0;
        var sum_im = 0.0;
        let y_row = y_base + r * lp * 2u;
        let p_row = c * lp * 2u;
        for (var t: u32 = 0u; t < lp; t = t + 1u) {
            let yr = y_pilots[y_row + t * 2u];
            let yi = y_pilots[y_row + t * 2u + 1u];
            let pr = pilot_mat[p_row + t * 2u];
            let pi = pilot_mat[p_row + t * 2u + 1u];
            // (yr + j yi) * (pr - j pi) = (yr*pr + yi*pi) + j (yi*pr - yr*pi)
            sum_re = fma(yr, pr, fma(yi, pi, sum_re));
            sum_im = fma(yi, pr, fma(-yr, pi, sum_im));
        }

        h_ls[h_base + idx * 2u] = sum_re * inv_ep;
        h_ls[h_base + idx * 2u + 1u] = sum_im * inv_ep;
        idx = idx + 64u;
    }
}

// Stage 2: Frequency-Domain Wiener / LMMSE Interpolation + Real-Equivalent Packing
// Dispatch: (num_slots * n_sc, 1, 1)
@compute @workgroup_size(64)
fn ofdm_chest_interp(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sk = wg_id.x;
    let n_sc = params.n_sc;
    let total_sk = params.num_slots * n_sc;
    if (sk >= total_sk) {
        return;
    }
    let slot = sk / n_sc;
    let k = sk - slot * n_sc;
    let m_rx = params.m_rx;
    let n_tx = params.n_tx;
    let n_pilots = params.n_pilots;
    let total_entries = m_rx * n_tx;
    let rscale = params.real_scale;

    let slot_ls_base = slot * n_pilots * total_entries * 2u;
    let w_row = k * n_pilots * 2u;
    let hc_base = sk * total_entries * 2u;
    let n_real = 2u * n_tx;
    let a_base = sk * (2u * m_rx) * n_real;

    var idx = lid.x;
    loop {
        if (idx >= total_entries) { break; }
        let r = idx / n_tx;
        let c = idx - r * n_tx;

        // Complex interpolation: sum_p W[k, p] * H_ls[slot, p, r, c]
        var sum_re = 0.0;
        var sum_im = 0.0;
        for (var p: u32 = 0u; p < n_pilots; p = p + 1u) {
            let wr = w_freq[w_row + p * 2u];
            let wi = w_freq[w_row + p * 2u + 1u];
            let off = slot_ls_base + (p * total_entries + idx) * 2u;
            let hr = h_ls[off];
            let hi = h_ls[off + 1u];
            // (wr + j wi) * (hr + j hi) = (wr*hr - wi*hi) + j (wr*hi + wi*hr)
            sum_re = fma(wr, hr, fma(-wi, hi, sum_re));
            sum_im = fma(wr, hi, fma(wi, hr, sum_im));
        }

        h_est_c[hc_base + idx * 2u] = sum_re;
        h_est_c[hc_base + idx * 2u + 1u] = sum_im;

        // Pack real-equivalent A = rscale * [[Hr, -Hi], [Hi, Hr]] directly in VRAM!
        let re_s = sum_re * rscale;
        let im_s = sum_im * rscale;
        a_est_real[a_base + r * n_real + c] = re_s;
        a_est_real[a_base + r * n_real + (n_tx + c)] = -im_s;
        a_est_real[a_base + (m_rx + r) * n_real + c] = im_s;
        a_est_real[a_base + (m_rx + r) * n_real + (n_tx + c)] = re_s;

        idx = idx + 64u;
    }
}
