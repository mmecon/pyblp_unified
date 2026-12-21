//! Native kernels for the static Petrin tutorial. Compile this file as a cdylib.
//! Arrays are contiguous, double precision and product-major. The wrapper checks
//! shapes and keeps all inputs, outputs and the LP64 BLAS handle alive.
//! Keep strict IEEE arithmetic. Only use fused operations at the same sites as
//! SciPy's sparse product or NumPy's inner loop on the validated build.

use std::ffi::c_int;
use std::slice::{from_raw_parts as read, from_raw_parts_mut as write};

#[no_mangle]
pub extern "C" fn petrin_abi() -> u32 {
    1
}

const ROW: c_int = 101;
const N: c_int = 111;
const T: c_int = 112;

#[repr(C)]
pub struct Blas {
    gemv: unsafe extern "C" fn(c_int, c_int, c_int, c_int, f64, *const f64, c_int,
                                 *const f64, c_int, f64, *mut f64, c_int),
    gemm: unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_int, f64,
                                 *const f64, c_int, *const f64, c_int, f64, *mut f64, c_int),
    dot: unsafe extern "C" fn(c_int, *const f64, c_int, *const f64, c_int) -> f64,
}

impl Blas {
    fn mv(&self, a: &[f64], x: &[f64], y: &mut [f64], transpose: bool) {
        let (m, n) = if transpose { (x.len(), y.len()) } else { (y.len(), x.len()) };
        assert_eq!(a.len(), m * n);
        unsafe {
            (self.gemv)(ROW, if transpose { T } else { N }, m as _, n as _, 1.,
                        a.as_ptr(), n as _, x.as_ptr(), 1, 0., y.as_mut_ptr(), 1);
        }
    }

    fn cross(&self, a: &[f64], b: &[f64], n: usize, c: &mut [f64]) {
        let m = a.len() / n;
        assert_eq!(a.len(), m * n);
        assert_eq!(b.len(), m * n);
        assert_eq!(c.len(), m * m);
        unsafe {
            (self.gemm)(ROW, N, T, m as _, m as _, n as _, 1., a.as_ptr(), n as _,
                        b.as_ptr(), n as _, 0., c.as_mut_ptr(), m as _);
        }
    }

    fn squared_norm(&self, x: &[f64]) -> f64 {
        unsafe { (self.dot)(x.len() as _, x.as_ptr(), 1, x.as_ptr(), 1) }
    }
}

/// Safe linear, scheme 3, infinity-norm SQUAREM. A zero return asks
/// Python to replay its original contraction from the untouched start.
unsafe fn petrin_delta(
    blas: &Blas, j: usize, n: usize, em: *const f64, maximum: *const f64,
    weights: *const f64, log_s: *const f64, result: *mut f64,
    atol: f64, limit: usize, lower: f64, upper: f64,
) -> usize {
    let (em, maximum) = (read(em, j * n), read(maximum, n));
    let (weights, log_s) = (read(weights, n), read(log_s, j));
    let x = write(result, j);
    let mut exp_x = vec![0.; j];
    let mut z = vec![0.; n];
    let mut shares = vec![0.; j];
    let mut start = vec![0.; j];
    let mut r = vec![0.; j];
    let mut v = vec![0.; j];
    let mut max_step: f64 = 1.;
    for count in 1..limit {
        let phase = (count - 1) % 3;
        if phase == 0 {
            start.copy_from_slice(x);
        } else if phase == 2 {
            let ratio = (blas.squared_norm(&r) / blas.squared_norm(&v)).sqrt();
            if ratio.is_nan() {
                return 0;
            }
            let alpha = -ratio.clamp(1., max_step);
            if -alpha == max_step {
                max_step *= 4.;
            }
            // NumPy's scalar ** operator calls pow for a floating point base.
            let square = alpha.powf(std::hint::black_box(2.));
            for a in 0..j {
                x[a] = start[a] - 2. * alpha * r[a] + square * v[a];
            }
        }
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        if hi - lo >= 300. || !hi.is_finite() {
            return 0;
        }
        for a in 0..j {
            exp_x[a] = (x[a] - hi).exp();
        }
        blas.mv(em, &exp_x, &mut z, true);
        for i in 0..n {
            z[i] = weights[i] / ((-(hi + maximum[i])).exp() + z[i]);
        }
        blas.mv(em, &z, &mut shares, false);
        let mut norm: f64 = 0.;
        for a in 0..j {
            let s = exp_x[a] * shares[a];
            if !(s > 0. && s >= lower && s <= upper) {
                return 0;
            }
            let next = x[a] + log_s[a] - s.ln();
            let diff = next - x[a];
            if !diff.is_finite() {
                return 0;
            }
            x[a] = next;
            norm = norm.max(diff.abs());
            if phase == 0 {
                r[a] = diff;
            } else if phase == 1 {
                v[a] = diff - r[a];
            }
        }
        if norm < atol {
            return count;
        }
    }
    0
}

/// Build the transpose of the price Jacobian in Fortran order. Ownership
/// zeroes the cross-firm blocks. Pack firms into multiples of four rows
/// to keep the same OpenBLAS reduction kernel, even for one-product firms.
unsafe fn petrin_markup(
    blas: &Blas, j: usize, n: usize, firms: usize, prob: *const f64, slopes: *const f64,
    weights: *const f64, index: *const i32, offsets: *const i32, matrix: *mut f64,
) {
    let (p, slopes) = (read(prob, j * n), read(slopes, n));
    let w = read(weights, n);
    let (index, offsets) = (read(index, j), read(offsets, firms + 1));
    let out = write(matrix, j * j);
    let mut d = vec![0.; j * n];
    for (dst, row) in d.chunks_exact_mut(n).zip(p.chunks_exact(n)) {
        for i in 0..n {
            dst[i] = row[i] * slopes[i];
        }
    }
    let mut diagonal = vec![0.; j];
    blas.mv(&d, w, &mut diagonal, false);

    let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
    for pair in offsets.windows(2) {
        let rows = &index[pair[0] as usize..pair[1] as usize];
        let size = (rows.len() + 3) & !3;
        a.resize(size * n, 0.);
        b.resize(size * n, 0.);
        c.resize(size * size, 0.);
        for (k, &row) in rows.iter().enumerate() {
            let base = row as usize * n;
            a[k * n..(k + 1) * n].copy_from_slice(&p[base..base + n]);
            let src = &d[base..base + n];
            let dst = &mut b[k * n..(k + 1) * n];
            for i in 0..n {
                dst[i] = w[i] * src[i];
            }
        }
        blas.cross(&a, &b, n, &mut c);
        for (k, &row) in rows.iter().enumerate() {
            for (l, &col) in rows.iter().enumerate() {
                out[row as usize * j + col as usize] = c[k * size + l];
            }
        }
    }
    for k in 0..j {
        out[k * j + k] -= diagonal[k];
    }
}

/// Fold the supply and survey directions into the softmax pullback.
/// Reuse the temporary Q * P buffer for the weighted share Jacobian.
#[no_mangle]
pub unsafe extern "C" fn petrin_scores(
    blas: &Blas, j: usize, n: usize, firms: usize, prob: *const f64, slopes: *const f64,
    weights: *const f64, group: *const usize, eta: *const f64, lam: *const f64,
    income: *const f64, survey: *mut f64, slope_score: *mut f64, cross: *mut f64,
) {
    let (p, slopes, w) = (read(prob, j * n), read(slopes, n), read(weights, n));
    let (group, eta, lam) = (read(group, j), read(eta, j), read(lam, j));
    let income = read(income, n);
    let score = write(survey, j * n);
    let mut e = vec![0.; firms * n];
    let mut l = vec![0.; firms * n];
    for a in 0..j {
        let f = group[a] * n;
        let pe = &mut e[f..f + n];
        let pl = &mut l[f..f + n];
        let row = &p[a * n..(a + 1) * n];
        for i in 0..n {
            pe[i] = eta[a].mul_add(row[i], pe[i]);
            pl[i] = lam[a].mul_add(row[i], pl[i]);
        }
    }

    let mut tmp = vec![0.; j * n];
    let mut mean = vec![0.; n];
    for a in 0..j {
        let f = group[a] * n;
        let pe = &e[f..f + n];
        let pl = &l[f..f + n];
        let range = a * n..(a + 1) * n;
        let row = &p[range.clone()];
        let s = &mut score[range.clone()];
        let qp = &mut tmp[range];
        for i in 0..n {
            let q = pe[i] - eta[a];
            qp[i] = q * row[i];
            let supply = (lam[a] * q + eta[a] * pl[i]) * slopes[i];
            s[i] = supply + s[i] + income[i];
            mean[i] = row[i].mul_add(s[i], mean[i]);
        }
    }
    let slope = write(slope_score, n);
    blas.mv(&tmp, lam, slope, true);
    for i in 0..n {
        slope[i] *= w[i];
    }
    for a in 0..j {
        let range = a * n..(a + 1) * n;
        let row = &p[range.clone()];
        let s = &mut score[range.clone()];
        let wp = &mut tmp[range];
        for i in 0..n {
            s[i] = row[i] * (s[i] - mean[i]);
            wp[i] = w[i] * row[i];
        }
    }
    blas.cross(p, &tmp, n, write(cross, j * j));
}

#[no_mangle]
pub unsafe extern "C" fn petrin_correct(
    blas: &Blas, j: usize, n: usize, prob: *const f64, adjoint: *const f64, score: *mut f64,
) {
    let (p, z, s) = (read(prob, j * n), read(adjoint, j), write(score, j * n));
    let mut mean = vec![0.; n];
    blas.mv(p, z, &mut mean, true);
    for a in 0..j {
        let range = a * n..(a + 1) * n;
        let row = &p[range.clone()];
        let out = &mut s[range];
        for i in 0..n {
            out[i] -= row[i] * (z[a] - mean[i]);
        }
    }
}

/// A single market trial. The same allocation holds the factored utilities
/// during inversion and the full safe softmax afterward. Recompute that
/// softmax from delta + mu to preserve the reference rounding.
#[no_mangle]
pub unsafe extern "C" fn petrin_forward(
    blas: &Blas, j: usize, n: usize, firms: usize, mu: *const f64, slopes: *const f64,
    weights: *const f64, index: *const i32, offsets: *const i32, log_s: *const f64,
    x: *mut f64, prob: *mut f64, matrix: *mut f64, atol: f64, limit: usize, lower: f64, upper: f64,
) -> usize {
    let mu = read(mu, j * n);
    let mut maximum = vec![f64::NEG_INFINITY; n];
    for row in mu.chunks_exact(n) {
        for i in 0..n {
            maximum[i] = maximum[i].max(row[i]);
        }
    }
    {
        let p = write(prob, j * n);
        for (src, dst) in mu.chunks_exact(n).zip(p.chunks_exact_mut(n)) {
            for i in 0..n {
                dst[i] = (src[i] - maximum[i]).exp();
            }
        }
    }
    let count = petrin_delta(blas, j, n, prob, maximum.as_ptr(), weights, log_s, x, atol, limit, lower, upper);
    if count == 0 {
        return 0;
    }
    {
        let delta = read(x, j);
        let p = write(prob, j * n);
        maximum.fill(0.);
        for (a, (src, dst)) in mu.chunks_exact(n).zip(p.chunks_exact_mut(n)).enumerate() {
            for i in 0..n {
                dst[i] = delta[a] + src[i];
                maximum[i] = maximum[i].max(dst[i]);
            }
        }
        let mut den = vec![0.; n];
        for row in p.chunks_exact_mut(n) {
            for i in 0..n {
                row[i] = (row[i] - maximum[i]).exp();
                den[i] += row[i];
            }
        }
        for i in 0..n {
            den[i] += (-maximum[i]).exp();
        }
        for row in p.chunks_exact_mut(n) {
            for i in 0..n {
                row[i] /= den[i];
            }
        }
    }
    petrin_markup(blas, j, n, firms, prob, slopes, weights, index, offsets, matrix);
    count
}
