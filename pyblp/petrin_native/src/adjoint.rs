// Modified for four-draw batches preserving the summation order. See ../NOTICE.txt.
//! One linear combination of utility, log cost and CEX moments.
//! Inference uses the full Jacobian in market::eval.
use super::{curvature, flat, linear, mm, Market, State, K};
impl State {
    pub fn survey(&self, m: &Market) -> [f64; 20] {
        let n = m.shares.len();
        let mut v = [0.; 20];
        // Class and income denominators are fixed on the inverted path.
        for (s, x) in m.shares.iter().zip(&m.x) {
            for r in 0..8 {
                v[10 + r] += s * x[9 + r % 4];
            }
        }
        for (a, p) in m.agents.iter().zip(self.p.chunks_exact(n)) {
            let mut inside = 0.;
            for (pattern, ids) in &m.vehicle_groups {
                let mass = a.w * ids.iter().map(|&j| p[j]).sum::<f64>();
                inside += mass;
                for r in 0..8 {
                    v[r] += mass * pattern[r % 4] * a.z[r / 4];
                }
            }
            for r in 8..10 {
                v[r] += inside * a.z[r - 6];
                v[10 + r] += a.w * a.z[r - 6];
            }
        }
        v
    }
    /// lambda is the cost adjoint. The second solve removes the mean utility
    /// adjustment implicit in matching every observed share.
    pub fn score(
        &self,
        m: &Market,
        d: &[f64],
        c: &[f64],
        survey: &[f64; 10],
    ) -> Result<[f64; K], String> {
        let n = m.shares.len();
        let na = m.agents.len();
        assert_eq!((d.len(), c.len()), (n, n));
        let mut lambda = vec![0.; n];
        for (f, mat) in m.firms.iter().zip(&self.matrices) {
            let mut b: Vec<_> = f.iter().map(|&j| [c[j] / self.costs[j]]).collect();
            linear(mat.clone(), &mut b, false)?;
            for (&j, v) in f.iter().zip(b) {
                lambda[j] = v[0];
            }
        }
        let eta = &self.markup;
        let mut g = [0.; K];
        let mut z = vec![0.; na * n];
        let mut rhs: Vec<_> = d.iter().map(|&x| [x]).collect();
        // Four independent draws per batch keep the order of every sum.
        // Price slopes, markups and the conditioned survey payoffs share
        // the same probability tile. Only z stays live for the final GEMM.
        const LANES: usize = 4;
        let mut p = vec![[0.; LANES]; n];
        let mut score = vec![[0.; LANES]; n];
        let product: Vec<_> = eta.iter().zip(&lambda).map(|(e, l)| e * l).collect();
        if na % LANES != 0 {
            return Err("The fixed Petrin panel requires complete batches of four draws".into());
        }
        for base in (0..na).step_by(LANES) {
            for (j, dst) in p.iter_mut().enumerate() {
                *dst = std::array::from_fn(|i| self.p[(base + i) * n + j]);
            }
            let mut direct = [0.; LANES];
            for firm in &m.firms {
                let mut ep = [0.; LANES];
                let mut lp = [0.; LANES];
                let mut elp = [0.; LANES];
                for &j in firm {
                    for i in 0..LANES {
                        ep[i] += eta[j] * p[j][i];
                        lp[i] += lambda[j] * p[j][i];
                        elp[i] += product[j] * p[j][i];
                    }
                }
                for i in 0..LANES {
                    direct[i] += elp[i] - ep[i] * lp[i];
                }
                for &j in firm {
                    for i in 0..LANES {
                        score[j][i] = self.slopes[base + i] *
                            (lambda[j] * (eta[j] - ep[i]) - lp[i] * eta[j]);
                    }
                }
            }
            for i in 0..LANES {
                let a = &m.agents[base + i];
                for k in 6..9 {
                    g[k] += a.w * direct[i] * a.a[k];
                }
            }
            for (pattern, ids) in &m.vehicle_groups {
                let reward: [f64; LANES] = std::array::from_fn(|i| {
                    let a = &m.agents[base + i];
                    let mut r = survey[8] * a.z[2] + survey[9] * a.z[3];
                    for j in 0..4 {
                        r += pattern[j] * (survey[j] * a.z[0] + survey[4 + j] * a.z[1]);
                    }
                    r
                });
                for &j in ids {
                    for i in 0..LANES {
                        score[j][i] += reward[i];
                    }
                }
            }
            let mut avg = [0.; LANES];
            for j in 0..n {
                for i in 0..LANES {
                    avg[i] += score[j][i] * p[j][i];
                }
            }
            for j in 0..n {
                for i in 0..LANES {
                    let v = m.agents[base + i].w * p[j][i] * (score[j][i] - avg[i]);
                    z[(base + i) * n + j] = v;
                    rhs[j][0] += v;
                }
            }
        }
        linear(curvature(m, &self.p), &mut rhs, true)?;
        for base in (0..na).step_by(LANES) {
            let mut avg = [0.; LANES];
            for j in 0..n {
                for i in 0..LANES {
                    avg[i] += rhs[j][0] * self.p[(base + i) * n + j];
                }
            }
            for i in 0..LANES {
                let start = (base + i) * n;
                let row = &mut z[start..start + n];
                let probs = &self.p[start..start + n];
                let w = m.agents[base + i].w;
                for j in 0..n {
                    row[j] -= w * probs[j] * (rhs[j][0] - avg[i]);
                }
            }
        }
        let zx = mm(&z, flat(&m.x), na, K, n, false, false);
        for (a, row) in m.agents.iter().zip(zx.chunks_exact(K)) {
            for k in 0..K {
                g[k] += row[k] * a.a[k];
            }
        }
        Ok(g)
    }
}
