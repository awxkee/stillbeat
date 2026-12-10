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
use crate::err::{StillbeatError, checked_len, invalid, try_collect, try_vec, try_with_capacity};
use crate::frame::ReferenceFrame;
use crate::mla::{dot_product, fmla, sum_of_squares};
use crate::resample::{Resampling, interp_linear, interp_spline, nominal_interval, sinc_resample};
use crate::sample::{StillSample, check_finite};
use std::marker::PhantomData;

/// What a reference stream measures. Decides which noise floor applies to it.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ReferenceKind {
    Accelerometer,
    Gyroscope,
    Other,
}

/// Samples with one timestamp per row, in seconds on a clock shared by all streams.
///
/// `samples` is interleaved: `samples[n * channels + c]`. Timestamps must be strictly increasing
/// but need not be uniform.
#[derive(Debug, Copy, Clone)]
pub struct TimedStream<'a, T> {
    pub timestamps: &'a [f64],
    pub samples: &'a [T],
    pub channels: usize,
    pub kind: ReferenceKind,
}

impl<'a, T> TimedStream<'a, T> {
    pub fn new(
        timestamps: &'a [f64],
        samples: &'a [T],
        channels: usize,
        kind: ReferenceKind,
    ) -> Self {
        Self {
            timestamps,
            samples,
            channels,
            kind,
        }
    }

    /// A single-channel PPG stream.
    pub fn ppg(timestamps: &'a [f64], samples: &'a [T]) -> Self {
        Self::new(timestamps, samples, 1, ReferenceKind::Other)
    }

    /// A three-axis accelerometer stream, `xyz` interleaved.
    pub fn accelerometer(timestamps: &'a [f64], xyz: &'a [T]) -> Self {
        Self::new(timestamps, xyz, 3, ReferenceKind::Accelerometer)
    }

    /// A three-axis gyroscope stream, `xyz` interleaved.
    pub fn gyroscope(timestamps: &'a [f64], xyz: &'a [T]) -> Self {
        Self::new(timestamps, xyz, 3, ReferenceKind::Gyroscope)
    }
}

/// Timestamps of `len` uniformly spaced samples, for streams that carry none.
pub fn uniform_timestamps(len: usize, rate: f64, start: f64) -> Vec<f64> {
    (0..len).map(|i| start + i as f64 / rate).collect()
}

/// Options of [`Aligner`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct AlignOptions {
    /// Rate of the common output grid, Hz.
    pub output_rate: f64,
    /// Interpolation used for every stream.
    pub resampling: Resampling,
    /// A sampling interval longer than this many seconds is a hole: it is reported as a gap and
    /// bridged with a straight line instead of the spline.
    pub max_gap: f64,
    /// Seconds added to every reference timestamp, to undo a known lag between the camera and
    /// the IMU pipelines. See [`estimate_lag_f32`](crate::estimate_lag_f32).
    pub reference_offset: f64,
    /// Append the Euclidean norm of every multi-axis reference stream as one more channel.
    pub append_magnitude: bool,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            output_rate: 30.0,
            resampling: Resampling::default(),
            max_gap: 0.25,
            reference_offset: 0.0,
            append_magnitude: false,
        }
    }
}

/// A hole in a stream that interpolation had to bridge.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Gap {
    /// 0 is the PPG stream, `i + 1` is `references[i]`.
    pub stream: usize,
    /// Timestamp of the last sample before the hole, on the stream's own clock.
    pub start: f64,
    /// Timestamp of the first sample after the hole.
    pub end: f64,
}

/// Streams on one uniform grid.
#[derive(Debug, Clone)]
pub struct Aligned<T: Clone + 'static> {
    /// Rate of the grid, Hz.
    pub rate: f64,
    /// Time of the first row, on the input clock.
    pub start: f64,
    pub ppg: Vec<T>,
    /// All reference streams side by side, in the order given; zero channels when none was given.
    pub reference: ReferenceFrame<'static, T>,
    /// Kind of every reference channel.
    pub kinds: Vec<ReferenceKind>,
    /// Nominal input rate of every stream (PPG first), holes excluded.
    pub input_rates: Vec<f64>,
    pub gaps: Vec<Gap>,
}

/// Brings a PPG stream and its reference streams onto one uniform grid.
pub trait Aligner<T: Clone + 'static>: Send + Sync {
    /// Resamples every stream over the time span they all cover.
    ///
    /// `references` may be empty; the result then has a zero-channel reference.
    fn align(
        &self,
        ppg: &TimedStream<'_, T>,
        references: &[TimedStream<'_, T>],
    ) -> Result<Aligned<T>, StillbeatError>;

    fn options(&self) -> &AlignOptions;
}

pub(crate) struct DefaultAligner<T> {
    options: AlignOptions,
    _phantom: PhantomData<T>,
}

impl<T> DefaultAligner<T> {
    pub(crate) fn new(options: AlignOptions) -> Result<Self, StillbeatError> {
        if !(options.output_rate.is_finite() && options.output_rate > 0.0) {
            return Err(invalid("output_rate", "must be positive and finite"));
        }
        if !options.reference_offset.is_finite() {
            return Err(invalid("reference_offset", "must be finite"));
        }
        if !(options.max_gap > 0.0) {
            return Err(invalid("max_gap", "must be positive"));
        }
        if let Resampling::Sinc {
            zero_crossings,
            beta,
        } = options.resampling
        {
            if zero_crossings == 0 {
                return Err(invalid("zero_crossings", "must be at least 1"));
            }
            if !(beta.is_finite() && beta >= 0.0) {
                return Err(invalid("beta", "must be non-negative and finite"));
            }
        }
        Ok(Self {
            options,
            _phantom: PhantomData,
        })
    }
}

fn validate_stream<T: StillSample>(
    stream: &TimedStream<'_, T>,
    index: usize,
) -> Result<(), StillbeatError> {
    if stream.channels == 0 {
        return Err(StillbeatError::ZeroChannels);
    }
    let rows = stream.samples.len() / stream.channels;
    if !stream.samples.len().is_multiple_of(stream.channels) || rows != stream.timestamps.len() {
        return Err(StillbeatError::TimestampsMismatch {
            timestamps: stream.timestamps.len(),
            rows,
        });
    }
    if rows < 2 {
        return Err(StillbeatError::SignalTooShort {
            len: rows,
            required: 2,
        });
    }
    if let Some(i) = stream.timestamps.iter().position(|t| !t.is_finite()) {
        return Err(StillbeatError::NonFinite {
            what: "timestamps",
            index: i,
        });
    }
    if let Some(i) = stream.timestamps.windows(2).position(|w| w[1] <= w[0]) {
        return Err(StillbeatError::NonMonotonicTimestamps {
            stream: index,
            index: i + 1,
        });
    }
    check_finite(stream.samples, "samples")
}

/// The stream with its Euclidean norm appended as one more channel.
fn with_magnitude<T: StillSample>(
    samples: &[T],
    channels: usize,
) -> Result<Vec<T>, StillbeatError> {
    let mut out = try_with_capacity(checked_len(samples.len() / channels, channels + 1)?)?;
    for row in samples.chunks_exact(channels) {
        out.extend_from_slice(row);
        out.push(row.iter().map(|&v| v * v).sum::<T>().sqrt());
    }
    Ok(out)
}

impl<T: StillSample> DefaultAligner<T> {
    /// One stream on the output grid. `offset` is added to the stream's timestamps.
    fn resample(
        &self,
        timestamps: &[f64],
        samples: &[T],
        channels: usize,
        offset: f64,
        start: f64,
        len: usize,
    ) -> Result<Vec<T>, StillbeatError> {
        let rate = self.options.output_rate;
        let query = |j: usize| start + j as f64 / rate - offset;
        match self.options.resampling {
            Resampling::Linear => interp_linear(timestamps, samples, channels, len, query),
            Resampling::Cubic => interp_spline(
                timestamps,
                samples,
                channels,
                len,
                self.options.max_gap,
                query,
            ),
            Resampling::Sinc {
                zero_crossings,
                beta,
            } => {
                let first = timestamps[0];
                let last = timestamps[timestamps.len() - 1];
                let in_rate = 1.0 / nominal_interval(timestamps)?;
                let n_in = ((last - first) * in_rate + 1e-9).floor() as usize + 1;
                let gap = self.options.max_gap;
                let regular = interp_spline(timestamps, samples, channels, n_in, gap, |i| {
                    first + i as f64 / in_rate
                })?;
                sinc_resample(
                    &regular,
                    channels,
                    in_rate,
                    first + offset,
                    rate,
                    start,
                    len,
                    zero_crossings,
                    beta,
                )
            }
        }
    }
}

impl<T: StillSample> Aligner<T> for DefaultAligner<T> {
    fn align(
        &self,
        ppg: &TimedStream<'_, T>,
        references: &[TimedStream<'_, T>],
    ) -> Result<Aligned<T>, StillbeatError> {
        validate_stream(ppg, 0)?;
        if ppg.channels != 1 {
            return Err(StillbeatError::ChannelsMismatch {
                expected: 1,
                got: ppg.channels,
            });
        }
        for (i, r) in references.iter().enumerate() {
            validate_stream(r, i + 1)?;
        }

        let offset = self.options.reference_offset;
        let mut start = ppg.timestamps[0];
        let mut end = ppg.timestamps[ppg.timestamps.len() - 1];
        for r in references {
            start = start.max(r.timestamps[0] + offset);
            end = end.min(r.timestamps[r.timestamps.len() - 1] + offset);
        }
        if !(end > start) {
            return Err(StillbeatError::NoOverlap);
        }
        let rate = self.options.output_rate;
        // `as usize` saturates; the allocation below then fails instead of wrapping.
        let len = (((end - start) * rate + 1e-9).floor() as usize).saturating_add(1);
        if len < 2 {
            return Err(StillbeatError::NoOverlap);
        }

        let mut gaps = Vec::new();
        let mut input_rates = Vec::with_capacity(references.len() + 1);
        let mut note = |index: usize, t: &[f64]| -> Result<(), StillbeatError> {
            input_rates.push(1.0 / nominal_interval(t)?);
            for w in t.windows(2) {
                if w[1] - w[0] > self.options.max_gap {
                    gaps.push(Gap {
                        stream: index,
                        start: w[0],
                        end: w[1],
                    });
                }
            }
            Ok(())
        };
        note(0, ppg.timestamps)?;
        for (i, r) in references.iter().enumerate() {
            note(i + 1, r.timestamps)?;
        }

        let ppg_out = self.resample(ppg.timestamps, ppg.samples, 1, 0.0, start, len)?;

        let mut kinds = Vec::new();
        let mut columns: Vec<(Vec<T>, usize)> = Vec::with_capacity(references.len());
        for r in references {
            let magnitude = self.options.append_magnitude && r.channels > 1;
            let channels = r.channels + magnitude as usize;
            let resampled = if magnitude {
                let augmented = with_magnitude(r.samples, r.channels)?;
                self.resample(r.timestamps, &augmented, channels, offset, start, len)?
            } else {
                self.resample(r.timestamps, r.samples, channels, offset, start, len)?
            };
            kinds.extend(std::iter::repeat_n(r.kind, channels));
            columns.push((resampled, channels));
        }

        let total = kinds.len();
        let mut data = try_vec![T::zero(); checked_len(len, total)?];
        if total > 0 {
            let mut at = 0usize;
            for (resampled, channels) in columns.iter() {
                for (dst, src) in data
                    .chunks_exact_mut(total)
                    .zip(resampled.chunks_exact(*channels))
                {
                    dst[at..at + channels].copy_from_slice(src);
                }
                at += channels;
            }
        }

        Ok(Aligned {
            rate,
            start,
            ppg: ppg_out,
            reference: ReferenceFrame::owned(data, total),
            kinds,
            input_rates,
            gaps,
        })
    }

    fn options(&self) -> &AlignOptions {
        &self.options
    }
}

/// Result of [`estimate_lag_f32`](crate::estimate_lag_f32).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LagEstimate {
    /// Samples by which the reference leads the primary: the primary at `n` looks most like the
    /// reference at `n - lag`. Add `lag / rate` seconds to
    /// [`AlignOptions::reference_offset`] to remove it.
    pub lag: f64,
    /// Mean squared correlation over the channels at that lag, 0 to 1. Without motion in the
    /// record this stays near `1 / effective sample count` and the lag is meaningless.
    pub score: f64,
}

/// Lag that maximises the mean squared normalised cross-correlation between `primary` and the
/// reference channels, searched over `-max_lag..=max_lag` samples with parabolic refinement.
pub(crate) fn estimate_lag_impl<T: StillSample>(
    primary: &[T],
    reference: &ReferenceFrame<'_, T>,
    max_lag: usize,
) -> Result<LagEstimate, StillbeatError> {
    reference.validate()?;
    let n = primary.len();
    if reference.rows() != n {
        return Err(StillbeatError::ReferenceLengthMismatch {
            expected: n,
            got: reference.rows(),
        });
    }
    // Saturating: a huge `max_lag` must fail here, not wrap into a small requirement.
    let required = max_lag.saturating_mul(4).saturating_add(8);
    if n < required {
        return Err(StillbeatError::SignalTooShort { len: n, required });
    }
    check_finite(primary, "primary")?;
    check_finite(&reference.data, "reference")?;

    let channels = reference.channels;
    let d: Vec<f64> = try_collect(primary.iter().map(|v| v.as_()))?;
    let d_energy: f64 = d.iter().map(|v| v * v).sum();
    let mut scores = try_vec![0f64; 2 * max_lag + 1];
    let mut u = try_vec![0f64; n];
    for c in 0..channels {
        for (dst, src) in u
            .iter_mut()
            .zip(reference.data.iter().skip(c).step_by(channels))
        {
            *dst = src.as_();
        }
        let u_energy = sum_of_squares(&u);
        let norm = d_energy * u_energy;
        if !(norm > 0.0) {
            continue;
        }
        for (i, score) in scores.iter_mut().enumerate() {
            let lag = i as isize - max_lag as isize;
            // Σ d[n] · u[n − lag] over the rows where both exist.
            let (d_from, u_from) = if lag >= 0 {
                (lag as usize, 0usize)
            } else {
                (0usize, (-lag) as usize)
            };
            let count = n - lag.unsigned_abs();
            let dot = dot_product(&d[d_from..d_from + count], &u[u_from..u_from + count]);
            *score = fmla(dot, dot / norm, *score);
        }
    }
    let (best, &peak) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let mut lag = best as f64 - max_lag as f64;
    if best > 0 && best + 1 < scores.len() {
        let (a, b, c) = (scores[best - 1], peak, scores[best + 1]);
        let denom = fmla(-2.0, b, a + c);
        if denom < 0.0 {
            lag = fmla(0.5, (a - c) / denom, lag);
        }
    }
    Ok(LagEstimate {
        lag,
        score: peak / channels as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_streams() {
        let aligner = DefaultAligner::<f64>::new(AlignOptions::default()).unwrap();
        let t = [0.0, 0.1, 0.1, 0.3];
        let x = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            aligner.align(&TimedStream::ppg(&t, &x), &[]).unwrap_err(),
            StillbeatError::NonMonotonicTimestamps {
                stream: 0,
                index: 2
            }
        );
        let t = [0.0, 0.1, 0.2, 0.3];
        let x = [1.0, f64::NAN, 3.0, 4.0];
        assert_eq!(
            aligner.align(&TimedStream::ppg(&t, &x), &[]).unwrap_err(),
            StillbeatError::NonFinite {
                what: "samples",
                index: 1
            }
        );
        let far = [10.0, 10.1, 10.2];
        let xyz = [0.0; 9];
        let x = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            aligner
                .align(
                    &TimedStream::ppg(&t, &x),
                    &[TimedStream::accelerometer(&far, &xyz)]
                )
                .unwrap_err(),
            StillbeatError::NoOverlap
        );
    }

    #[test]
    fn aligns_jittered_streams_and_reports_gaps() {
        let tone = |t: f64, f: f64| (2.0 * std::f64::consts::PI * f * t).sin();
        // PPG near 30 fps with jitter and one dropped stretch.
        let mut pt = Vec::new();
        let mut t = 100.0;
        for i in 0..600 {
            pt.push(t);
            t += 1.0 / 30.0 + 0.002 * ((i * 7 % 5) as f64 - 2.0) / 2.0;
            if i == 300 {
                t += 0.3;
            }
        }
        let px: Vec<f64> = pt.iter().map(|&t| tone(t, 1.2)).collect();
        // IMU near 100 Hz on the same clock, starting later.
        let at: Vec<f64> = (0..2500)
            .map(|i| 100.5 + i as f64 / 99.3 + 0.0004 * ((i * 3 % 7) as f64 - 3.0))
            .collect();
        let ax: Vec<f64> = at
            .iter()
            .flat_map(|&t| [tone(t, 2.0), tone(t, 3.1), 1.0])
            .collect();

        let aligner = DefaultAligner::<f64>::new(AlignOptions {
            append_magnitude: true,
            ..Default::default()
        })
        .unwrap();
        let aligned = aligner
            .align(
                &TimedStream::ppg(&pt, &px),
                &[TimedStream::accelerometer(&at, &ax)],
            )
            .unwrap();
        assert_eq!(aligned.reference.channels, 4);
        assert_eq!(aligned.reference.rows(), aligned.ppg.len());
        assert_eq!(aligned.start, at[0]);
        assert_eq!(aligned.gaps.len(), 1);
        assert_eq!(aligned.gaps[0].stream, 0);
        assert!((aligned.input_rates[1] - 99.3).abs() < 0.5);

        for n in 20..aligned.ppg.len() - 20 {
            let t = aligned.start + n as f64 / aligned.rate;
            let row = aligned.reference.row(n);
            assert!((row[0] - tone(t, 2.0)).abs() < 2e-3, "accel x at {n}");
            assert!((row[1] - tone(t, 3.1)).abs() < 3e-3, "accel y at {n}");
            assert!((row[2] - 1.0).abs() < 1e-9);
            // Away from the dropped stretch the PPG is recovered too. The spline ends at the
            // hole, so the last few samples before and after it are less exact.
            if !(t > 109.6 && t < 111.1) {
                assert!((aligned.ppg[n] - tone(t, 1.2)).abs() < 2e-3, "ppg at {n}");
            }
        }
    }

    #[test]
    fn finds_a_known_lag() {
        let n = 900;
        let noise = |i: usize, k: u64| {
            let mut z = (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15 ^ k);
            z ^= z >> 31;
            z = z.wrapping_mul(0xBF58476D1CE4E5B9);
            z ^= z >> 29;
            (z >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        // Smooth two-channel reference.
        let raw: Vec<[f64; 2]> = (0..n + 40).map(|i| [noise(i, 1), noise(i, 2)]).collect();
        let smooth = |i: usize, c: usize| (0..6).map(|k| raw[i + k][c]).sum::<f64>();
        let reference: Vec<f64> = (0..n)
            .flat_map(|i| [smooth(i + 10, 0), smooth(i + 10, 1)])
            .collect();
        // The primary sees the reference 4 samples late.
        let primary: Vec<f64> = (0..n)
            .map(|i| 0.8 * smooth(i + 6, 0) - 0.5 * smooth(i + 6, 1) + 0.3 * noise(i, 3))
            .collect();
        let frame = ReferenceFrame::borrowed(&reference, 2);
        let estimate = estimate_lag_impl(&primary, &frame, 15).unwrap();
        assert!((estimate.lag - 4.0).abs() < 0.3, "{estimate:?}");
        assert!(estimate.score > 0.2);
    }
}
