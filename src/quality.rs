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
use crate::condition::median_in_place;
use crate::err::{StillbeatError, invalid, try_collect, try_with_capacity};
use crate::hr::HrTrack;
use crate::mla::fmla;
use crate::sample::{StillSample, check_finite};
use std::marker::PhantomData;

/// Options of [`MotionReporter`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ReportOptions {
    /// Periodicity (0 to 1) below which a second counts as corrupted. For a pulse plus
    /// uncorrelated noise the periodicity is close to `pulse power / total power`, so the
    /// default of 0.5 puts the line at a signal-to-noise ratio of 0 dB.
    pub min_quality: f64,
    /// Shortest span over which periodicity is measured, seconds. The span is never shorter
    /// than three beats.
    pub quality_window: f64,
    /// The beat period is searched within this share of the tracked one.
    pub period_tolerance: f64,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            min_quality: 0.5,
            quality_window: 4.0,
            period_tolerance: 0.1,
        }
    }
}

/// What became of one second of the recording.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum SecondState {
    /// Usable before and after cancellation.
    Clean,
    /// Corrupted before cancellation, usable after it. Only a second the canceller changed can
    /// be in this state.
    Recovered,
    /// Not usable after cancellation.
    Corrupted,
}

/// One second of the recording.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SecondQuality {
    /// Start, seconds from the first sample.
    pub start: f64,
    /// Length, seconds; one except possibly for the last entry.
    pub duration: f64,
    /// Median reference activity inside the second, in units of the stillness floor; one or
    /// more means the phone moved for at least half of it. Zero when there was no reference.
    pub motion: f64,
    /// Share of the second's power that the canceller removed, 0 to 1.
    pub removed: f64,
    /// Periodicity at the tracked beat period before cancellation, 0 to 1.
    pub quality_before: f64,
    /// Periodicity at the tracked beat period after cancellation, 0 to 1.
    pub quality_after: f64,
    pub state: SecondState,
}

impl SecondQuality {
    /// The reference says the phone moved during this second.
    pub fn moving(&self) -> bool {
        self.motion >= 1.0
    }
}

/// Per-second motion quality of a recording.
#[derive(Debug, Clone, PartialEq)]
pub struct MotionReport {
    pub seconds: Vec<SecondQuality>,
    /// Seconds during which the reference says the phone moved.
    pub motion_seconds: f64,
    /// Seconds that were not usable before cancellation. A second the canceller made worse is
    /// not in here but is in `corrupted_seconds`, so the three do not have to add up.
    pub corrupted_before_seconds: f64,
    /// Seconds that were not usable before cancellation and are usable after it.
    pub recovered_seconds: f64,
    /// Seconds that are not usable after cancellation.
    pub corrupted_seconds: f64,
    /// Seconds that were usable all along.
    pub clean_seconds: f64,
    /// Share of the whole recording's power that the canceler removed, 0 to 1.
    pub removed: f64,
}

impl MotionReport {
    /// Share of the corrupted time that cancellation brought back, 0 to 1; `None` when nothing
    /// was corrupted to begin with.
    pub fn recovered_share(&self) -> Option<f64> {
        (self.corrupted_before_seconds > 0.0)
            .then_some(self.recovered_seconds / self.corrupted_before_seconds)
    }
}

/// Says, second by second, whether a recording was disturbed and whether cancellation brought
/// it back.
///
/// The measure of "usable" is periodicity: the normalized autocorrelation of the signal at the
/// tracked beat period, over a few beats around the second. It is computed on the signal before
/// and after cancellation with the same period, the one tracked on the cleaned signal.
///
/// A periodic artifact that survives cancellation and that the tracker has locked onto looks
/// usable to this measure; nothing computed from the PPG alone can tell that case apart.
pub trait MotionReporter<T>: Send + Sync {
    /// `before` and `after` are the band-limited PPG before and after cancellation on the same
    /// grid, `activity` is [`Conditioned::activity`](crate::Conditioned::activity) or empty when
    /// there was no reference, `track` is the heart rate tracked on `after`.
    fn report(
        &self,
        before: &[T],
        after: &[T],
        activity: &[T],
        track: &HrTrack,
    ) -> Result<MotionReport, StillbeatError>;

    /// Sample rate the reporter was made for, Hz.
    fn rate(&self) -> f64;

    fn options(&self) -> &ReportOptions;
}

pub(crate) struct DefaultReporter<T> {
    options: ReportOptions,
    rate: f64,
    _phantom: PhantomData<T>,
}

impl<T> DefaultReporter<T> {
    pub(crate) fn new(rate: f64, options: ReportOptions) -> Result<Self, StillbeatError> {
        if !(rate.is_finite() && rate > 0.0) {
            return Err(invalid("rate", "must be positive and finite"));
        }
        if !(options.min_quality > 0.0 && options.min_quality < 1.0) {
            return Err(invalid("min_quality", "must be inside 0..1"));
        }
        if !(options.quality_window.is_finite() && options.quality_window > 0.0) {
            return Err(invalid("quality_window", "must be positive and finite"));
        }
        if !(options.period_tolerance >= 0.0 && options.period_tolerance < 0.5) {
            return Err(invalid("period_tolerance", "must be inside 0..0.5"));
        }
        Ok(Self {
            options,
            rate,
            _phantom: PhantomData,
        })
    }
}

/// A second from which less than this share of the power was removed counts as untouched.
const UNTOUCHED: f64 = 0.01;

/// Largest normalized autocorrelation of `x[from..to]` at a lag within `tolerance` of `period`
/// samples, clamped to 0..=1. Zero when the span holds fewer than two periods.
pub(crate) fn periodicity(x: &[f64], from: usize, to: usize, period: f64, tolerance: f64) -> f64 {
    let span = &x[from..to];
    let len = span.len();
    if !(period.is_finite() && period >= 2.0) || len < 4 {
        return 0.0;
    }
    let mean = span.iter().sum::<f64>() / len as f64;
    let low = ((period * (1.0 - tolerance)).ceil() as usize).max(1);
    let high = ((period * (1.0 + tolerance)).floor() as usize).max(low);
    let mut best = 0f64;
    for lag in low..=high {
        if len < 2 * lag {
            break;
        }
        let (mut cross, mut head, mut tail) = (0f64, 0f64, 0f64);
        for (a, b) in span[..len - lag].iter().zip(span[lag..].iter()) {
            let (a, b) = (a - mean, b - mean);
            cross = fmla(a, b, cross);
            head = fmla(a, a, head);
            tail = fmla(b, b, tail);
        }
        let norm = (head * tail).sqrt();
        if norm > 0.0 {
            best = best.max(cross / norm);
        }
    }
    best.clamp(0.0, 1.0)
}

impl<T: StillSample> MotionReporter<T> for DefaultReporter<T> {
    fn report(
        &self,
        before: &[T],
        after: &[T],
        activity: &[T],
        track: &HrTrack,
    ) -> Result<MotionReport, StillbeatError> {
        let n = before.len();
        if n == 0 {
            return Err(StillbeatError::EmptySignal);
        }
        if after.len() != n {
            return Err(StillbeatError::ReferenceLengthMismatch {
                expected: n,
                got: after.len(),
            });
        }
        if !activity.is_empty() && activity.len() != n {
            return Err(StillbeatError::GateLengthMismatch {
                expected: n,
                got: activity.len(),
            });
        }
        check_finite(before, "before")?;
        check_finite(after, "after")?;
        check_finite(activity, "activity")?;

        let rate = self.rate;
        let o = &self.options;
        let before: Vec<f64> = try_collect(before.iter().map(|v| v.as_()))?;
        let after: Vec<f64> = try_collect(after.iter().map(|v| v.as_()))?;

        let length = n as f64 / rate;
        let count = ((length + 0.5).floor() as usize).max(1);
        let mut seconds = try_with_capacity(count)?;
        let (mut removed_total, mut kept_total) = (0f64, 0f64);
        let mut corrupted_before = 0f64;
        for k in 0..count {
            let from = ((k as f64 * rate).round() as usize).min(n - 1);
            let to = if k + 1 == count {
                n
            } else {
                (((k + 1) as f64 * rate).round() as usize).clamp(from + 1, n)
            };
            let motion = if activity.is_empty() {
                0.0
            } else {
                let mut inside: Vec<f64> = activity[from..to].iter().map(|v| v.as_()).collect();
                median_in_place(&mut inside)
            };
            let (mut gone, mut kept) = (0f64, 0f64);
            for (b, a) in before[from..to].iter().zip(&after[from..to]) {
                gone = fmla(b - a, b - a, gone);
                kept = fmla(*a, *a, kept);
            }
            removed_total += gone;
            kept_total += kept;
            let removed = if gone + kept > 0.0 {
                gone / (gone + kept)
            } else {
                0.0
            };

            let centre = 0.5 * (from + to - 1) as f64;
            let (quality_before, quality_after) = match track.bpm_at(centre / rate) {
                Some(bpm) if bpm > 0.0 => {
                    let period = rate * 60.0 / bpm;
                    let span = (o.quality_window * rate).max(3.0 * period).ceil() as usize;
                    let span = span.min(n);
                    // Centred on the second, slid inwards at the ends of the recording.
                    let start =
                        ((centre - 0.5 * span as f64).round().max(0.0) as usize).min(n - span);
                    (
                        periodicity(&before, start, start + span, period, o.period_tolerance),
                        periodicity(&after, start, start + span, period, o.period_tolerance),
                    )
                }
                _ => (0.0, 0.0),
            };
            // Where the canceller did nothing the signal is the same before and after; a
            // difference in periodicity then comes from the neighboring seconds inside the
            // span it is measured over.
            let untouched = removed < UNTOUCHED;
            let usable_after = quality_after >= o.min_quality;
            let usable_before = if untouched {
                usable_after
            } else {
                quality_before >= o.min_quality
            };
            let state = if !usable_after {
                SecondState::Corrupted
            } else if !usable_before {
                SecondState::Recovered
            } else {
                SecondState::Clean
            };
            if !usable_before {
                corrupted_before += (to - from) as f64 / rate;
            }
            seconds.push(SecondQuality {
                start: from as f64 / rate,
                duration: (to - from) as f64 / rate,
                motion,
                removed,
                quality_before,
                quality_after,
                state,
            });
        }

        let total = |pick: &dyn Fn(&SecondQuality) -> bool| -> f64 {
            // An empty sum is -0.0.
            seconds
                .iter()
                .filter(|s| pick(s))
                .map(|s| s.duration)
                .sum::<f64>()
                + 0.0
        };
        Ok(MotionReport {
            motion_seconds: total(&|s| s.moving()),
            corrupted_before_seconds: corrupted_before,
            recovered_seconds: total(&|s| s.state == SecondState::Recovered),
            corrupted_seconds: total(&|s| s.state == SecondState::Corrupted),
            clean_seconds: total(&|s| s.state == SecondState::Clean),
            removed: if removed_total + kept_total > 0.0 {
                removed_total / (removed_total + kept_total)
            } else {
                0.0
            },
            seconds,
        })
    }

    fn rate(&self) -> f64 {
        self.rate
    }

    fn options(&self) -> &ReportOptions {
        &self.options
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pxfm::f_sin;

    fn tone(len: usize, period: f64) -> Vec<f64> {
        (0..len)
            .map(|n| f_sin(2.0 * std::f64::consts::PI * n as f64 / period))
            .collect()
    }

    #[test]
    fn periodicity_is_one_for_a_tone_and_low_off_period() {
        let x = tone(240, 25.0);
        assert!(periodicity(&x, 0, 240, 25.0, 0.1) > 0.99);
        // Half a period off, the copies are in antiphase.
        assert!(periodicity(&x, 0, 240, 37.5, 0.02) < 0.05);
        // Too short to hold two periods.
        assert_eq!(periodicity(&x, 0, 40, 25.0, 0.1), 0.0);
        assert_eq!(periodicity(&x, 0, 240, f64::NAN, 0.1), 0.0);
    }

    #[test]
    fn periodicity_follows_the_noise_share() {
        let mut rng = crate::synthetic::Rng::new(5);
        let x: Vec<f64> = tone(600, 25.0)
            .iter()
            .map(|v| v + rng.normal() * std::f64::consts::FRAC_1_SQRT_2)
            .collect();
        // Tone power 0.5, noise power 0.5.
        let r = periodicity(&x, 0, 600, 25.0, 0.0);
        assert!((r - 0.5).abs() < 0.1, "{r}");
    }
}
