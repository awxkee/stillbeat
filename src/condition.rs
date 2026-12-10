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
use crate::align::{Aligned, ReferenceKind};
use crate::err::{StillbeatError, checked_len, invalid, try_collect, try_vec, try_with_capacity};
use crate::frame::ReferenceFrame;
use crate::mla::fmla;
use crate::sample::{StillSample, check_finite};
use impiir::ButterworthFilter;
use std::marker::PhantomData;

/// Options of [`Conditioner`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ConditionOptions {
    /// Pass band applied to the PPG and to every reference channel, Hz. The same zero-phase
    /// filter on both sides keeps the linear relation between them intact, and removes gravity.
    /// The default upper edge of 8 Hz keeps the second and third pulse harmonics, which the
    /// cepstral estimator needs.
    pub band: (f64, f64),
    /// Butterworth order of the band-pass prototype (applied forward and backward).
    pub order: usize,
    /// Band-limited accelerometer RMS below which the phone counts as still, in the unit of the
    /// accelerometer stream (default assumes g).
    pub accel_floor: f64,
    /// Same for the gyroscope, in the unit of the gyroscope stream (default assumes rad/s).
    pub gyro_floor: f64,
    /// Same for [`ReferenceKind::Other`] channels. Zero means the channel is only scaled to unit
    /// RMS and never opens the gate.
    pub other_floor: f64,
    /// Length of the sliding window over which reference RMS is measured, seconds.
    pub activity_window: f64,
    /// The gate stays open this many seconds before and after motion.
    pub gate_hangover: f64,
    /// Length of the linear ramp at each gate edge, seconds.
    pub gate_ramp: f64,
}

impl Default for ConditionOptions {
    fn default() -> Self {
        Self {
            band: (0.5, 8.0),
            order: 2,
            accel_floor: 0.01,
            gyro_floor: 0.02,
            other_floor: 0.0,
            activity_window: 0.5,
            gate_hangover: 0.5,
            gate_ramp: 0.25,
        }
    }
}

/// Band-limited, scaled signals ready for a canceller.
#[derive(Debug, Clone)]
pub struct Conditioned<T: Clone + 'static> {
    /// Rate of the grid, Hz.
    pub rate: f64,
    /// Band-passed PPG divided by `ppg_scale`.
    pub ppg: Vec<T>,
    /// Robust standard deviation (1.4826 × MAD) of the band-passed PPG. Motion bursts barely move
    /// it, so after division the clean pulse has a variance near one.
    pub ppg_scale: T,
    /// Band-passed reference, every channel divided by its entry in `scales`.
    pub reference: ReferenceFrame<'static, T>,
    /// `max(channel RMS, channel floor)` of every reference channel.
    pub scales: Vec<T>,
    /// Per sample: the largest sliding-window RMS over the reference channels, in units of the
    /// channel's floor. One or more means motion. All zero when no channel has a floor.
    pub activity: Vec<T>,
    /// Per sample, 0 to 1: where the canceller should act. All one when no channel has a floor.
    pub gate: Vec<T>,
}

/// Band-limits and scales aligned signals, and derives the motion gate from the reference.
pub trait Conditioner<T: Clone + 'static>: Send + Sync {
    fn condition(&self, aligned: &Aligned<T>) -> Result<Conditioned<T>, StillbeatError>;

    /// The conditioner's zero-phase band-pass on its own.
    fn bandpass(&self, x: &[T]) -> Result<Vec<T>, StillbeatError>;

    /// Sample rate the conditioner was made for, Hz.
    fn rate(&self) -> f64;

    fn options(&self) -> &ConditionOptions;
}

pub(crate) struct DefaultConditioner<T> {
    options: ConditionOptions,
    rate: f64,
    sos: Vec<[f64; 6]>,
    _phantom: PhantomData<T>,
}

impl<T> DefaultConditioner<T> {
    pub(crate) fn new(rate: f64, options: ConditionOptions) -> Result<Self, StillbeatError> {
        if !(rate.is_finite() && rate > 0.0) {
            return Err(invalid("rate", "must be positive and finite"));
        }
        let (low, high) = options.band;
        if !(low > 0.0 && high > low && high < rate / 2.0) {
            return Err(invalid(
                "band",
                format!("need 0 < low < high < {} Hz, got {low}..{high}", rate / 2.0),
            ));
        }
        if options.order == 0 {
            return Err(invalid("order", "must be at least 1"));
        }
        for (name, v) in [
            ("accel_floor", options.accel_floor),
            ("gyro_floor", options.gyro_floor),
            ("other_floor", options.other_floor),
            ("gate_hangover", options.gate_hangover),
            ("gate_ramp", options.gate_ramp),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(invalid(name, "must be non-negative and finite"));
            }
        }
        if !(options.activity_window.is_finite() && options.activity_window > 0.0) {
            return Err(invalid("activity_window", "must be positive and finite"));
        }
        let sos = ButterworthFilter::new(options.order)
            .bandpass(low, high)
            .sample_rate(rate)
            .sos()
            .map_err(|e| StillbeatError::Filter(e.to_string()))?
            .iter()
            .map(|s| [s.b[0], s.b[1], s.b[2], s.a[0], s.a[1], s.a[2]])
            .collect();
        Ok(Self {
            options,
            rate,
            sos,
            _phantom: PhantomData,
        })
    }

    fn floor_of(&self, kind: ReferenceKind) -> f64 {
        match kind {
            ReferenceKind::Accelerometer => self.options.accel_floor,
            ReferenceKind::Gyroscope => self.options.gyro_floor,
            ReferenceKind::Other => self.options.other_floor,
        }
    }
}

/// Median of a scratch buffer.
pub(crate) fn median_in_place(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let upper = v[mid];
    if v.len().is_multiple_of(2) {
        let lower = v[..mid].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lower + upper)
    } else {
        upper
    }
}

/// `Σ x[i]²` of samples of either precision, accumulated in `f64`.
fn sum_of_squares_of<T: StillSample>(x: &[T]) -> f64 {
    x.iter().fold(0f64, |acc, v| {
        let v: f64 = v.as_();
        fmla(v, v, acc)
    })
}

/// 1.4826 × median absolute deviation; falls back to the RMS, then to one.
pub(crate) fn robust_scale<T: StillSample>(x: &[T]) -> Result<f64, StillbeatError> {
    let mut v: Vec<f64> = try_collect(x.iter().map(|v| v.as_()))?;
    let med = median_in_place(&mut v);
    v.iter_mut().for_each(|v| *v = (*v - med).abs());
    let mad = 1.4826 * median_in_place(&mut v);
    if mad > 0.0 && mad.is_finite() {
        return Ok(mad);
    }
    let rms = (sum_of_squares_of(x) / x.len().max(1) as f64).sqrt();
    Ok(if rms > 0.0 && rms.is_finite() {
        rms
    } else {
        1.0
    })
}

/// Centered sliding mean of `x` over `window` samples (odd), shrinking at the edges.
pub(crate) fn sliding_mean(x: &[f64], window: usize) -> Result<Vec<f64>, StillbeatError> {
    let n = x.len();
    let half = window / 2;
    let mut prefix = try_with_capacity(n + 1)?;
    prefix.push(0f64);
    let mut acc = 0f64;
    for v in x {
        acc += v;
        prefix.push(acc);
    }
    try_collect((0..n).map(|i| {
        let from = i.saturating_sub(half);
        let to = (i + half + 1).min(n);
        (prefix[to] - prefix[from]) / (to - from) as f64
    }))
}

/// Gate from the activity: open where activity ≥ 1, widened by `hang` samples on both sides,
/// with edges smoothed over `ramp` samples.
pub(crate) fn gate_from_activity(
    activity: &[f64],
    hang: usize,
    ramp: usize,
) -> Result<Vec<f64>, StillbeatError> {
    let n = activity.len();
    let mut open = try_vec![0f64; n];
    let mut i = 0usize;
    while i < n {
        if activity[i] >= 1.0 {
            let from = i.saturating_sub(hang);
            let mut to = i;
            while to < n && activity[to] >= 1.0 {
                to += 1;
            }
            let end = to.saturating_add(hang).min(n);
            open[from..end].iter_mut().for_each(|v| *v = 1.0);
            i = to;
        } else {
            i += 1;
        }
    }
    if ramp > 1 {
        sliding_mean(&open, ramp | 1)
    } else {
        Ok(open)
    }
}

impl<T: StillSample> Conditioner<T> for DefaultConditioner<T> {
    fn condition(&self, aligned: &Aligned<T>) -> Result<Conditioned<T>, StillbeatError> {
        if (aligned.rate - self.rate).abs() > 1e-9 * self.rate {
            return Err(invalid(
                "rate",
                format!(
                    "conditioner was made for {} Hz, the signals are at {} Hz",
                    self.rate, aligned.rate
                ),
            ));
        }
        let n = aligned.ppg.len();
        let channels = aligned.reference.channels;
        if channels > 0 {
            aligned.reference.validate()?;
            if aligned.reference.rows() != n {
                return Err(StillbeatError::ReferenceLengthMismatch {
                    expected: n,
                    got: aligned.reference.rows(),
                });
            }
            if aligned.kinds.len() != channels {
                return Err(StillbeatError::ChannelsMismatch {
                    expected: channels,
                    got: aligned.kinds.len(),
                });
            }
        }

        let mut ppg = self.bandpass(&aligned.ppg)?;
        let ppg_scale = robust_scale(&ppg)?;
        let inv = T::from_f64(1.0 / ppg_scale);
        ppg.iter_mut().for_each(|v| *v *= inv);

        let window = ((self.options.activity_window * self.rate).round() as usize).max(1) | 1;
        let mut data = try_vec![T::zero(); checked_len(n, channels)?];
        let mut scales = Vec::with_capacity(channels);
        let mut activity = try_vec![0f64; n];
        let mut any_floor = false;
        let mut squared = try_vec![0f64; n];
        for c in 0..channels {
            let filtered = self.bandpass(&aligned.reference.try_channel(c)?)?;
            for (dst, v) in squared.iter_mut().zip(filtered.iter()) {
                let v: f64 = v.as_();
                *dst = v * v;
            }
            let rms = (sum_of_squares_of(&filtered) / n as f64).sqrt();
            let floor = self.floor_of(aligned.kinds[c]);
            let mut scale = rms.max(floor);
            if !(scale > 0.0 && scale.is_finite()) {
                scale = 1.0;
            }
            if floor > 0.0 {
                any_floor = true;
                for (a, ms) in activity.iter_mut().zip(sliding_mean(&squared, window)?) {
                    *a = a.max(ms.max(0.0).sqrt() / floor);
                }
            }
            let inv = T::from_f64(1.0 / scale);
            for (dst, &v) in data
                .iter_mut()
                .skip(c)
                .step_by(channels)
                .zip(filtered.iter())
            {
                *dst = v * inv;
            }
            scales.push(T::from_f64(scale));
        }

        let gate = if any_floor {
            gate_from_activity(
                &activity,
                (self.options.gate_hangover * self.rate).round() as usize,
                (self.options.gate_ramp * self.rate).round() as usize,
            )?
        } else {
            try_vec![1f64; n]
        };

        Ok(Conditioned {
            rate: self.rate,
            ppg,
            ppg_scale: T::from_f64(ppg_scale),
            reference: ReferenceFrame::owned(data, channels),
            scales,
            activity: try_collect(activity.into_iter().map(T::from_f64))?,
            gate: try_collect(gate.into_iter().map(T::from_f64))?,
        })
    }

    fn bandpass(&self, x: &[T]) -> Result<Vec<T>, StillbeatError> {
        if x.is_empty() {
            return Err(StillbeatError::EmptySignal);
        }
        check_finite(x, "signal")?;
        T::sos_filtfilt(&self.sos, x)
    }

    fn rate(&self) -> f64 {
        self.rate
    }

    fn options(&self) -> &ConditionOptions {
        &self.options
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_opens_around_motion_only() {
        let mut activity = vec![0.2f64; 300];
        activity[100..160].iter_mut().for_each(|v| *v = 3.0);
        let gate = gate_from_activity(&activity, 15, 8).unwrap();
        assert_eq!(gate[50], 0.0);
        assert_eq!(gate[130], 1.0);
        assert_eq!(gate[90], 1.0);
        assert_eq!(gate[170], 1.0);
        assert_eq!(gate[200], 0.0);
        assert!(gate.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn still_reference_is_not_blown_up_to_unit_scale() {
        let n = 900;
        let rate = 30.0;
        let tone = |i: usize, f: f64| (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin();
        let ppg: Vec<f64> = (0..n).map(|i| 120.0 + 2.0 * tone(i, 1.2)).collect();
        // 1 mg of wobble: below the 10 mg floor.
        let accel: Vec<f64> = (0..n)
            .flat_map(|i| [0.001 * tone(i, 2.0), 0.0, 1.0])
            .collect();
        let aligned = Aligned {
            rate,
            start: 0.0,
            ppg,
            reference: ReferenceFrame::owned(accel, 3),
            kinds: vec![ReferenceKind::Accelerometer; 3],
            input_rates: vec![rate, rate],
            gaps: vec![],
        };
        let conditioner =
            DefaultConditioner::<f64>::new(rate, ConditionOptions::default()).unwrap();
        let out = conditioner.condition(&aligned).unwrap();
        assert!(out.gate.iter().all(|&g| g == 0.0));
        assert!(out.activity.iter().all(|&a| a < 0.2));
        // Scaled by the floor, not by its own tiny RMS.
        let peak = out
            .reference
            .channel(0)
            .iter()
            .fold(0f64, |m, v| m.max(v.abs()));
        assert!(peak < 0.15, "{peak}");
        // Gravity is gone.
        assert!(out.reference.channel(2).iter().all(|v| v.abs() < 1e-6));
        // The pulse has unit robust scale.
        assert!((robust_scale(&out.ppg).unwrap() - 1.0).abs() < 1e-9);
    }
}
