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
use crate::align::{
    AlignOptions, Aligned, Aligner, DefaultAligner, Gap, LagEstimate, TimedStream,
    estimate_lag_impl,
};
use crate::canceller::{
    AdaptiveCanceller, Canceller, CancellerOptions, KalmanOptions, NlmsOptions, RlsOptions, Warmup,
};
use crate::condition::{ConditionOptions, Conditioned, Conditioner, DefaultConditioner};
use crate::err::{StillbeatError, invalid, try_collect, try_to_vec, try_vec};
use crate::frame::ReferenceFrame;
use crate::hr::{DefaultTracker, HrTrack, HrTracker, TrackerOptions};
use crate::mla::fmla;
use crate::quality::{DefaultReporter, MotionReport, MotionReporter, ReportOptions};
use crate::sample::StillSample;

/// Which adaptive algorithm a [`MotionPipeline`] cancels with.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum CancellerKind {
    Nlms(NlmsOptions),
    Rls(RlsOptions),
    Kalman(KalmanOptions),
}

impl Default for CancellerKind {
    fn default() -> Self {
        CancellerKind::Rls(RlsOptions::default())
    }
}

/// Options of [`MotionPipeline`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PipelineOptions {
    pub align: AlignOptions,
    pub condition: ConditionOptions,
    pub canceller: CancellerKind,
    /// Filter taps per reference channel.
    pub taps: usize,
    /// Taps that look ahead; see [`CancellerOptions::lead`].
    pub lead: usize,
    pub warmup: Warmup,
    /// Cancel and adapt only around motion (the conditioner's gate). Without it the canceller
    /// runs over the whole recording, which lets it fit the reference to the pulse itself while
    /// the phone is still.
    pub gated: bool,
    /// Largest clock offset between camera and IMU that is searched for, seconds. Zero skips
    /// the search.
    pub max_lag: f64,
    /// The offset found is applied only when its correlation score reaches this value and the
    /// lag is outside what the filter taps cover anyway.
    pub min_lag_score: f64,
    /// Independent values per second in the band-limited signals, Hz. Band-limited signals do
    /// not carry one per sample; about ten per second is what the synthetic recordings give in
    /// the default pass band, whatever the output rate.
    ///
    /// A fit of `N` weights to `M` gated samples removes about
    /// `c = N × output_rate / (M × independent_rate)` of whatever is in the PPG, pulse included,
    /// whether the reference explains it or not. Cancellation is therefore kept only when it
    /// pays for that: when it lowered the gated power by more than `2c / (1 + c)`. Below it (a
    /// short burst, motion that barely shows in the PPG, or a canceller that did not converge)
    /// the signal is passed through untouched. Zero switches the check off.
    pub independent_rate: f64,
    pub tracker: TrackerOptions,
    pub report: ReportOptions,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            align: AlignOptions::default(),
            condition: ConditionOptions::default(),
            canceller: CancellerKind::default(),
            taps: 6,
            lead: 1,
            warmup: Warmup::Backward,
            gated: true,
            max_lag: 0.5,
            min_lag_score: 0.03,
            independent_rate: 10.0,
            tracker: TrackerOptions::default(),
            report: ReportOptions::default(),
        }
    }
}

/// Everything a [`MotionPipeline`] run produces. All signals are on one grid of `rate` Hz that
/// starts at `start`.
#[derive(Debug, Clone)]
pub struct PipelineOutput<T> {
    /// Rate of the grid, Hz.
    pub rate: f64,
    /// Time of the first sample, on the input clock.
    pub start: f64,
    /// The PPG on the grid before band-limiting, baseline included. `resampled − artifact` is
    /// the recording with the motion taken out and everything else left in, for consumers that
    /// need what is below or above the pass band (breathing, for one).
    pub resampled: Vec<T>,
    /// Band-limited PPG before cancellation, in the unit of the input.
    pub filtered: Vec<T>,
    /// Band-limited PPG after cancellation, in the unit of the input.
    pub cleaned: Vec<T>,
    /// What was removed: `filtered − cleaned`.
    pub artifact: Vec<T>,
    /// See [`Conditioned::activity`]. Empty when there was no reference.
    pub activity: Vec<T>,
    /// Where the canceler was allowed to act, 0 to 1: around motion, and never inside a hole of
    /// the PPG stream (see `gaps`). Empty when there was no reference. When
    /// `taps` is zero nothing was cancelled there after all.
    pub gate: Vec<T>,
    /// Clock offset found between PPG and reference, when it was searched for.
    pub lag: Option<LagEstimate>,
    /// Seconds that were added to the reference timestamps in the end.
    pub reference_offset: f64,
    /// Heart rate tracked on `cleaned`.
    pub track: HrTrack,
    pub report: MotionReport,
    /// Holes in the input streams that interpolation bridged.
    pub gaps: Vec<Gap>,
    /// Nominal input rate of every stream, PPG first.
    pub input_rates: Vec<f64>,
    /// Taps per channel the canceler ran with: [`PipelineOptions::taps`], or zero when nothing
    /// was cancelled (no reference, no motion, or cancellation would have cost more pulse than
    /// it removed artifact; see [`PipelineOptions::independent_rate`]).
    pub taps: usize,
    /// Samples on which the canceler's weights were updated.
    pub adapted: usize,
    /// Times the canceler had to re-initialize its covariance (should be zero). Counted also
    /// when the run was discarded and the signal passed through.
    pub resets: usize,
}

/// The whole chain for one recording: align, condition, cancel, track, report.
///
/// With no reference streams it still band-limits, tracks and reports; nothing is cancelled and
/// no second can be reported as recovered.
pub trait MotionPipeline<T: Clone + 'static>: Send + Sync {
    /// `ppg` is the single-channel camera signal with one timestamp per frame; `references` are
    /// the IMU streams, each with its own timestamps on the same clock.
    fn execute(
        &self,
        ppg: &TimedStream<'_, T>,
        references: &[TimedStream<'_, T>],
    ) -> Result<PipelineOutput<T>, StillbeatError>;

    fn options(&self) -> &PipelineOptions;
}

/// Aligned and conditioned streams, the lag that was found, and the reference offset in use.
type Prepared<T> = (Aligned<T>, Conditioned<T>, Option<LagEstimate>, f64);

pub(crate) struct DefaultPipeline<T> {
    options: PipelineOptions,
    aligner: DefaultAligner<T>,
    conditioner: DefaultConditioner<T>,
    tracker: DefaultTracker<T>,
    reporter: DefaultReporter<T>,
}

impl<T: StillSample> DefaultPipeline<T> {
    pub(crate) fn new(options: PipelineOptions) -> Result<Self, StillbeatError> {
        let rate = options.align.output_rate;
        if !(options.max_lag.is_finite() && options.max_lag >= 0.0) {
            return Err(invalid("max_lag", "must be non-negative and finite"));
        }
        if !(options.min_lag_score.is_finite() && options.min_lag_score >= 0.0) {
            return Err(invalid("min_lag_score", "must be non-negative and finite"));
        }
        if !(options.independent_rate.is_finite() && options.independent_rate >= 0.0) {
            return Err(invalid(
                "independent_rate",
                "must be non-negative and finite",
            ));
        }
        let pipeline = Self {
            options,
            aligner: DefaultAligner::new(options.align)?,
            conditioner: DefaultConditioner::new(rate, options.condition)?,
            tracker: DefaultTracker::new(rate, options.tracker)?,
            reporter: DefaultReporter::new(rate, options.report)?,
        };
        // Fails now rather than at the first recording.
        pipeline.make_canceller(1, options.taps, options.lead)?;
        Ok(pipeline)
    }

    fn make_canceller(
        &self,
        channels: usize,
        taps: usize,
        lead: usize,
    ) -> Result<AdaptiveCanceller<T>, StillbeatError> {
        let shape = CancellerOptions {
            channels,
            taps,
            lead,
            warmup: self.options.warmup,
        };
        match self.options.canceller {
            CancellerKind::Nlms(o) => AdaptiveCanceller::nlms(shape, o),
            CancellerKind::Rls(o) => AdaptiveCanceller::rls(shape, o),
            CancellerKind::Kalman(o) => AdaptiveCanceller::kalman(shape, o),
        }
    }

    /// Aligned and conditioned streams, re-aligned once when the clocks are further apart than
    /// the filter taps reach.
    fn prepare(
        &self,
        ppg: &TimedStream<'_, T>,
        references: &[TimedStream<'_, T>],
    ) -> Result<Prepared<T>, StillbeatError> {
        let o = &self.options;
        let rate = o.align.output_rate;
        let aligned = self.aligner.align(ppg, references)?;
        let conditioned = self.conditioner.condition(&aligned)?;
        let offset = o.align.reference_offset;
        let max_lag = (o.max_lag * rate).round() as usize;
        // Saturating: `max_lag` is only bounded by being finite.
        let lag_span = max_lag.saturating_mul(4).saturating_add(8);
        let n = conditioned.ppg.len();
        if conditioned.reference.channels == 0 || max_lag == 0 || n < lag_span {
            return Ok((aligned, conditioned, None, offset));
        }
        let lag = if o.gated {
            // Only where the phone moved. While it is still, the one thing a hand-held IMU and
            // the PPG share is the heartbeat, which is periodic and correlates at many lags.
            let channels = conditioned.reference.channels;
            let half = T::from_f64(0.5);
            let moving = conditioned.gate.iter().filter(|g| **g >= half).count();
            if moving < lag_span.max((2.0 * rate) as usize) {
                return Ok((aligned, conditioned, None, offset));
            }
            let masked_ppg: Vec<T> = try_collect(
                conditioned
                    .ppg
                    .iter()
                    .zip(conditioned.gate.iter())
                    .map(|(&v, &g)| v * g),
            )?;
            let mut masked_reference = try_to_vec(&conditioned.reference.data)?;
            for (row, &g) in masked_reference
                .chunks_exact_mut(channels)
                .zip(conditioned.gate.iter())
            {
                row.iter_mut().for_each(|v| *v *= g);
            }
            estimate_lag_impl(
                &masked_ppg,
                &ReferenceFrame::owned(masked_reference, channels),
                max_lag,
            )?
        } else {
            // An ungated run cancels everywhere, so the offset is searched for everywhere.
            estimate_lag_impl(&conditioned.ppg, &conditioned.reference, max_lag)?
        };
        // Lags the taps cover, with one tap to spare at each end.
        let covered = (1.0 - o.lead as f64)..=(o.taps as f64 - 2.0 - o.lead as f64);
        // A score of zero means nothing was correlated at all.
        if !(lag.score > 0.0) || lag.score < o.min_lag_score || covered.contains(&lag.lag) {
            return Ok((aligned, conditioned, Some(lag), offset));
        }
        let offset = offset + lag.lag / rate;
        let aligner = DefaultAligner::<T>::new(AlignOptions {
            reference_offset: offset,
            ..o.align
        })?;
        let aligned = aligner.align(ppg, references)?;
        let conditioned = self.conditioner.condition(&aligned)?;
        Ok((aligned, conditioned, Some(lag), offset))
    }
}

impl<T: StillSample> MotionPipeline<T> for DefaultPipeline<T> {
    fn execute(
        &self,
        ppg: &TimedStream<'_, T>,
        references: &[TimedStream<'_, T>],
    ) -> Result<PipelineOutput<T>, StillbeatError> {
        let (aligned, conditioned, lag, reference_offset) = self.prepare(ppg, references)?;
        let n = conditioned.ppg.len();
        if n < self.tracker.window_len() {
            return Err(StillbeatError::SignalTooShort {
                len: n,
                required: self.tracker.window_len(),
            });
        }
        let channels = conditioned.reference.channels;
        let scale = conditioned.ppg_scale;

        let o = &self.options;
        let (cleaned, gate, taps, adapted, resets) = if channels == 0 {
            (try_to_vec(&conditioned.ppg)?, Vec::new(), 0, 0, 0)
        } else {
            let mut gate = if o.gated {
                try_to_vec(&conditioned.gate)?
            } else {
                try_vec![T::one(); n]
            };
            // A hole in the PPG (finger lifted, camera paused) is bridged with a straight
            // line: there is no pulse and no artifact in it, only the reference keeps moving.
            // Cancelling there would write the reference into the output, and adapting there
            // would pull the weights towards zero.
            for hole in aligned.gaps.iter().filter(|g| g.stream == 0) {
                let at = |t: f64| ((t - aligned.start) * aligned.rate).max(0.0);
                let from = (at(hole.start).ceil() as usize).min(n);
                let to = (at(hole.end).floor() as usize).saturating_add(1).min(n);
                if from < to {
                    gate[from..to].iter_mut().for_each(|g| *g = T::zero());
                }
            }
            let half = T::from_f64(0.5);
            let open = gate.iter().filter(|g| **g >= half).count();
            let taps = o.taps;
            let mut result = (try_to_vec(&conditioned.ppg)?, gate, 0, 0, 0);
            if open > 0 {
                let canceller = self.make_canceller(channels, taps, o.lead)?;
                let out =
                    canceller.execute_gated(&conditioned.ppg, &conditioned.reference, &result.1)?;
                // Did the gated power go down by more than the fit costs? The power of what
                // was subtracted would not do: a canceller that has not converged subtracts a
                // lot and removes little.
                let (mut left, mut total) = (0f64, 0f64);
                for ((&e, &d), &g) in out
                    .cleaned
                    .iter()
                    .zip(conditioned.ppg.iter())
                    .zip(result.1.iter())
                {
                    if g >= half {
                        let (e, d): (f64, f64) = (e.as_(), d.as_());
                        left = fmla(e, e, left);
                        total = fmla(d, d, total);
                    }
                }
                let cost = (channels * taps) as f64 * o.align.output_rate
                    / (open as f64 * o.independent_rate);
                let pays =
                    cost < 1.0 && total > 0.0 && 1.0 - left / total > 2.0 * cost / (1.0 + cost);
                if o.independent_rate == 0.0 || pays {
                    result = (out.cleaned, result.1, taps, out.adapted, out.resets);
                } else {
                    result.4 = out.resets;
                }
            }
            result
        };

        let track = self.tracker.track(&cleaned)?;
        let activity = if channels == 0 {
            Vec::new()
        } else {
            conditioned.activity
        };
        let report = self
            .reporter
            .report(&conditioned.ppg, &cleaned, &activity, &track)?;

        let filtered: Vec<T> = try_collect(conditioned.ppg.iter().map(|&v| v * scale))?;
        let cleaned: Vec<T> = try_collect(cleaned.iter().map(|&v| v * scale))?;
        let artifact = try_collect(filtered.iter().zip(cleaned.iter()).map(|(&f, &c)| f - c))?;
        Ok(PipelineOutput {
            rate: aligned.rate,
            start: aligned.start,
            resampled: aligned.ppg,
            filtered,
            cleaned,
            artifact,
            activity,
            gate,
            lag,
            reference_offset,
            track,
            report,
            gaps: aligned.gaps,
            input_rates: aligned.input_rates,
            taps,
            adapted,
            resets,
        })
    }

    fn options(&self) -> &PipelineOptions {
        &self.options
    }
}
