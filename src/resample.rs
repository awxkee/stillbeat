/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::err::{StillbeatError, checked_len, try_collect, try_vec};
use crate::mla::fmla;
use crate::sample::StillSample;
use pxfm::{f_i0, f_sincpi};

/// How a timestamped stream is brought onto the uniform output grid.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Resampling {
    /// Linear interpolation between the two neighboring samples. No anti-aliasing.
    Linear,
    /// Natural cubic spline over the timestamps. No anti-aliasing.
    Cubic,
    /// Cubic spline onto the stream's own nominal uniform grid, then a Kaiser-windowed sinc kernel
    /// evaluated at the output times. Band-limits to 0.45 × min(input, output) rate, so it is the
    /// one to use when the stream is faster than the output (IMU at 100 Hz, output at 30 Hz).
    Sinc {
        /// Zero crossings of the sinc kept on each side of the center.
        zero_crossings: usize,
        /// Kaiser window shape; 8.6 gives about 90 dB of stop-band attenuation.
        beta: f64,
    },
}

impl Default for Resampling {
    fn default() -> Self {
        Resampling::Sinc {
            zero_crossings: 8,
            beta: 8.6,
        }
    }
}

/// Share of the Nyquist band kept by the sinc kernel.
const ROLLOFF: f64 = 0.9;

/// Linear interpolation of interleaved `x` sampled at increasing `t`, at `n_out` query times
/// produced by `query` in increasing order. Queries outside the span take the edge value.
pub(crate) fn interp_linear<T: StillSample>(
    t: &[f64],
    x: &[T],
    channels: usize,
    n_out: usize,
    query: impl Fn(usize) -> f64,
) -> Result<Vec<T>, StillbeatError> {
    let mut out = try_vec![T::zero(); checked_len(n_out, channels)?];
    let last = t.len() - 1;
    let mut k = 0usize;
    for (j, dst) in out.chunks_exact_mut(channels).enumerate() {
        let q = query(j);
        while k < last && t[k + 1] <= q {
            k += 1;
        }
        if q <= t[0] || k == last {
            let src = if q <= t[0] { 0 } else { last };
            dst.copy_from_slice(&x[src * channels..(src + 1) * channels]);
            continue;
        }
        let w = (q - t[k]) / (t[k + 1] - t[k]);
        for (c, dst) in dst.iter_mut().enumerate() {
            let a: f64 = x[k * channels + c].as_();
            let b: f64 = x[(k + 1) * channels + c].as_();
            *dst = T::from_f64(fmla(b - a, w, a));
        }
    }
    Ok(out)
}

/// Second derivatives of the natural cubic spline through one channel (Thomas algorithm).
fn spline_moments(t: &[f64], y: &[f64], moments: &mut [f64], scratch: &mut [f64]) {
    let n = t.len();
    moments[0] = 0.0;
    moments[n - 1] = 0.0;
    scratch[0] = 0.0;
    if n < 3 {
        return;
    }
    let h = |k: usize| t[k + 1] - t[k];
    let delta = |k: usize| (y[k + 1] - y[k]) / (t[k + 1] - t[k]);
    // Forward sweep: `scratch` holds the modified super-diagonal, `moments` the right side.
    scratch[0] = 0.0;
    for k in 1..n - 1 {
        let diag = fmla(-h(k - 1), scratch[k - 1], 2.0 * (h(k - 1) + h(k)));
        scratch[k] = h(k) / diag;
        moments[k] = fmla(-h(k - 1), moments[k - 1], 6.0 * (delta(k) - delta(k - 1))) / diag;
    }
    for k in (1..n - 1).rev() {
        moments[k] = fmla(-scratch[k], moments[k + 1], moments[k]);
    }
}

/// Natural cubic spline interpolation, same contract as [`interp_linear`].
///
/// An interval longer than `max_gap` is a hole: the spline ends on one side of it and starts
/// again on the other, and the hole itself is bridged with a straight line. A cubic carried
/// across a hole would turn the slope of the noise at its edges into a swing as long as the
/// hole.
pub(crate) fn interp_spline<T: StillSample>(
    t: &[f64],
    x: &[T],
    channels: usize,
    n_out: usize,
    max_gap: f64,
    query: impl Fn(usize) -> f64,
) -> Result<Vec<T>, StillbeatError> {
    let n = t.len();
    let mut out = try_vec![T::zero(); checked_len(n_out, channels)?];
    let mut y = try_vec![0f64; n];
    let mut moments = try_vec![0f64; n];
    let mut scratch = try_vec![0f64; n];
    let last = n - 1;
    for c in 0..channels {
        for (dst, src) in y.iter_mut().zip(x.iter().skip(c).step_by(channels)) {
            *dst = src.as_();
        }
        // One natural spline per stretch without holes. Its second derivative is zero at both
        // ends, which makes the formula below a straight line inside a hole.
        let mut from = 0usize;
        for k in 0..n {
            if k == last || t[k + 1] - t[k] > max_gap {
                spline_moments(
                    &t[from..=k],
                    &y[from..=k],
                    &mut moments[from..=k],
                    &mut scratch[from..=k],
                );
                from = k + 1;
            }
        }
        let mut k = 0usize;
        for j in 0..n_out {
            let q = query(j);
            while k < last && t[k + 1] <= q {
                k += 1;
            }
            let v = if q <= t[0] {
                y[0]
            } else if k == last {
                y[last]
            } else {
                let h = t[k + 1] - t[k];
                let b = (q - t[k]) / h;
                let a = 1.0 - b;
                // a·y[k] + b·y[k+1] + ((a³ − a)·M[k] + (b³ − b)·M[k+1])·h²/6
                let curvature = fmla(
                    fmla(a * a, a, -a),
                    moments[k],
                    fmla(b * b, b, -b) * moments[k + 1],
                );
                fmla(curvature, h * h / 6.0, fmla(a, y[k], b * y[k + 1]))
            };
            out[j * channels + c] = T::from_f64(v);
        }
    }
    Ok(out)
}

/// Band-limited rate conversion of a uniformly sampled interleaved signal.
///
/// `x` starts at time `in_start` with rate `in_rate`; the output starts at `out_start` with rate
/// `out_rate` and has `out_len` rows. The kernel is truncated and renormalised at the edges, so
/// the DC gain is exactly one everywhere.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sinc_resample<T: StillSample>(
    x: &[T],
    channels: usize,
    in_rate: f64,
    in_start: f64,
    out_rate: f64,
    out_start: f64,
    out_len: usize,
    zero_crossings: usize,
    beta: f64,
) -> Result<Vec<T>, StillbeatError> {
    let n_in = x.len() / channels;
    let mut out = try_vec![T::zero(); checked_len(out_len, channels)?];
    let rho = ROLLOFF * (out_rate / in_rate).min(1.0);
    let half = zero_crossings as f64 / rho;
    let inv_i0 = 1.0 / f_i0(beta);
    let mut weights = try_vec![0f64; 2 * half.ceil() as usize + 2];
    let mut acc = try_vec![0f64; channels];
    for (j, dst) in out.chunks_exact_mut(channels).enumerate() {
        let pos = (out_start + j as f64 / out_rate - in_start) * in_rate;
        let k0 = (pos - half).ceil().max(0.0) as usize;
        let k1 = (pos + half).floor().min((n_in - 1) as f64).max(0.0) as usize;
        if k0 > k1 {
            // Query beyond the span: nearest edge.
            let src = if pos < 0.0 { 0 } else { n_in - 1 };
            dst.copy_from_slice(&x[src * channels..(src + 1) * channels]);
            continue;
        }
        let mut sum = 0f64;
        for (w, k) in weights.iter_mut().zip(k0..=k1) {
            let dx = pos - k as f64;
            let r = dx / half;
            let window = f_i0(beta * (1.0 - r * r).max(0.0).sqrt()) * inv_i0;
            *w = f_sincpi(rho * dx) * window;
            sum += *w;
        }
        acc.iter_mut().for_each(|a| *a = 0.0);
        for (w, row) in weights
            .iter()
            .zip(x[k0 * channels..(k1 + 1) * channels].chunks_exact(channels))
        {
            for (a, v) in acc.iter_mut().zip(row.iter()) {
                *a = fmla(*w, v.as_(), *a);
            }
        }
        let norm = 1.0 / sum;
        for (dst, a) in dst.iter_mut().zip(acc.iter()) {
            *dst = T::from_f64(a * norm);
        }
    }
    Ok(out)
}

/// Nominal sampling interval of a jittered stream with possible holes: the mean of the intervals
/// that are not holes (longer than 1.5 × the median interval). The median alone is biased when
/// the jitter is not symmetric; the plain mean is biased by dropped samples.
pub(crate) fn nominal_interval(t: &[f64]) -> Result<f64, StillbeatError> {
    let mut dt = try_collect(t.windows(2).map(|w| w[1] - w[0]))?;
    let mid = dt.len() / 2;
    dt.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let limit = 1.5 * dt[mid];
    let (sum, count) = dt
        .iter()
        .filter(|&&d| d <= limit)
        .fold((0f64, 0usize), |(s, c), d| (s + d, c + 1));
    Ok(sum / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(t: f64, f: f64) -> f64 {
        (2.0 * std::f64::consts::PI * f * t).sin()
    }

    #[test]
    fn spline_reproduces_a_line_and_tracks_a_tone() {
        let t = [0.0, 0.7, 1.1, 2.0, 3.5];
        let line: Vec<f64> = t.iter().map(|&v| 2.0 * v - 1.0).collect();
        let out = interp_spline(&t, &line, 1, 36, f64::INFINITY, |j| j as f64 * 0.1).unwrap();
        for (j, v) in out.iter().enumerate() {
            assert!((v - (2.0 * j as f64 * 0.1 - 1.0)).abs() < 1e-12);
        }
        // 3 Hz sampled near 30 Hz with jitter: well under 1 % away from the ends.
        let t: Vec<f64> = (0..300)
            .map(|i| i as f64 / 30.0 + 0.003 * ((i * 7 % 5) as f64 - 2.0))
            .collect();
        let x: Vec<f64> = t.iter().map(|&t| tone(t, 3.0)).collect();
        let out = interp_spline(&t, &x, 1, 280, f64::INFINITY, |j| 0.3 + j as f64 / 30.5).unwrap();
        for (j, v) in out.iter().enumerate() {
            let expected = tone(0.3 + j as f64 / 30.5, 3.0);
            assert!((v - expected).abs() < 5e-3, "{j}: {v} vs {expected}");
        }
    }

    #[test]
    fn spline_bridges_a_hole_with_a_straight_line() {
        // Noise on a level of 1, sampled at 100 Hz, with one second missing.
        let mut rng = crate::synthetic::Rng::new(9);
        let t: Vec<f64> = (0..400)
            .filter(|i| !(150..250).contains(i))
            .map(|i| i as f64 * 0.01)
            .collect();
        let x: Vec<f64> = t.iter().map(|_| 1.0 + 0.01 * rng.normal()).collect();
        let query = |j: usize| j as f64 * 0.01;
        let largest = |out: &[f64]| {
            out[150..250]
                .iter()
                .map(|v| (v - 1.0).abs())
                .fold(0f64, f64::max)
        };
        let bridged = interp_spline(&t, &x, 1, 400, 0.25, query).unwrap();
        // Inside the hole: on the line between its two edge samples.
        assert!(largest(&bridged) < 0.05, "{}", largest(&bridged));
        let (a, b) = (bridged[149], bridged[250]);
        for (i, v) in bridged[150..250].iter().enumerate() {
            let expected = a + (b - a) * (i + 1) as f64 / 101.0;
            assert!((v - expected).abs() < 1e-9);
        }
        // Outside it the samples are reproduced.
        assert!((bridged[100] - x[100]).abs() < 1e-12);
        // The same spline carried across the hole swings far away from the data.
        let carried = interp_spline(&t, &x, 1, 400, f64::INFINITY, query).unwrap();
        assert!(
            largest(&carried) > 5.0 * largest(&bridged).max(0.02),
            "{}",
            largest(&carried)
        );
    }

    #[test]
    fn sinc_resamples_a_tone_from_100_to_30_hz() {
        let (fi, fo) = (100.0, 30.0);
        let x: Vec<f64> = (0..1000).map(|i| tone(i as f64 / fi, 2.3)).collect();
        let n_out = 280;
        let y = sinc_resample(&x, 1, fi, 0.0, fo, 0.137, n_out, 8, 8.6).unwrap();
        // Away from the truncated edges the error is at the stop-band level.
        for (j, v) in y.iter().enumerate().skip(15).take(n_out - 30) {
            let expected = tone(0.137 + j as f64 / fo, 2.3);
            assert!((v - expected).abs() < 1e-4, "{j}: {v} vs {expected}");
        }
    }

    #[test]
    fn sinc_removes_content_above_the_output_nyquist() {
        let (fi, fo) = (100.0, 30.0);
        // 22 Hz would alias to 8 Hz at 30 Hz.
        let x: Vec<f64> = (0..2000).map(|i| tone(i as f64 / fi, 22.0)).collect();
        let y = sinc_resample(&x, 1, fi, 0.0, fo, 0.0, 580, 8, 8.6).unwrap();
        let peak = y[20..560].iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!(peak < 1e-3, "alias leak {peak}");
    }

    #[test]
    fn sinc_keeps_dc_at_the_edges() {
        let x = vec![3.5f32; 64];
        let y = sinc_resample(&x, 1, 100.0, 0.0, 30.0, 0.0, 19, 8, 8.6).unwrap();
        assert!(y.iter().all(|v| (v - 3.5).abs() < 1e-5));
    }
}
