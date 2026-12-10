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
use crate::err::{StillbeatError, invalid, try_to_vec, try_vec, try_with_capacity};
use crate::hr::{
    CepstralEstimator, EstimatorCore, HrBand, HrEstimate, HrMethod, PeakEstimator, RidgeEstimator,
    SpectralEstimator, to_f64_window,
};
use crate::mla::fmla;
use crate::sample::StillSample;
use std::marker::PhantomData;

/// Which estimators feed the fusion.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct HrMethods {
    pub peaks: bool,
    pub spectral: bool,
    pub cepstral: bool,
    pub ridge: bool,
}

impl Default for HrMethods {
    fn default() -> Self {
        Self {
            peaks: true,
            spectral: true,
            cepstral: true,
            ridge: true,
        }
    }
}

/// Options of [`HrTracker`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct TrackerOptions {
    /// Analysis window, seconds.
    pub window: f64,
    /// Step between windows, seconds.
    pub hop: f64,
    pub band: HrBand,
    pub methods: HrMethods,
    /// Standard deviation of an estimate with confidence 1, bpm. An estimate with confidence `c`
    /// is given the standard deviation `sigma / c²`: half the confidence, a quarter of the say.
    pub sigma: f64,
    /// Estimates below this confidence are ignored.
    pub min_confidence: f64,
    /// How fast the heart rate may change: spectral density of its acceleration, bpm / s^1.5.
    pub agility: f64,
    /// Share of the rate of change that survives one second (0 to 1). Below one, a trend fades
    /// instead of running away while the estimators are silent.
    pub trend_retention: f64,
    /// An estimate further than this many standard deviations from the prediction is rejected.
    pub gate: f64,
    /// After this many steps in a row where more than half of the estimators agreed with each
    /// other (within 10 %) on a rate that does not fit the track, the track restarts from them,
    /// whatever the remaining estimators say. Any other step ends the run, one without a usable
    /// estimate included. "The estimators" are the enabled methods in [`HrTracker::track`], and
    /// the methods that have at least one estimate in [`HrTracker::fuse`].
    pub reacquire_after: usize,
    /// Run a backward (Rauch–Tung–Striebel) pass, so every step also uses what came after it.
    pub smooth: bool,
}

impl Default for TrackerOptions {
    fn default() -> Self {
        Self {
            window: 8.0,
            hop: 1.0,
            band: HrBand::default(),
            methods: HrMethods::default(),
            sigma: 2.0,
            min_confidence: 0.15,
            agility: 1.0,
            trend_retention: 0.7,
            gate: 3.0,
            reacquire_after: 3,
            smooth: true,
        }
    }
}

/// Fused heart rate over a recording.
#[derive(Debug, Clone, PartialEq)]
pub struct HrTrack {
    /// center of every window, seconds from the first sample.
    pub times: Vec<f64>,
    /// Fused heart rate, bpm. NaN where the track had not started yet and nothing could be
    /// filled in (only when no window of the whole recording gave a usable estimate).
    pub bpm: Vec<f64>,
    /// Standard deviation of the fused rate, bpm.
    pub sigma: Vec<f64>,
    /// How many estimators were accepted at each step.
    pub accepted: Vec<u8>,
    /// Raw estimates per step, indexed by [`HrMethod::index`].
    pub estimates: Vec<[Option<HrEstimate>; 4]>,
}

impl HrTrack {
    /// Heart rate at `time` seconds from the first sample, linearly interpolated between window
    /// centers and held constant outside them. `None` when the track is empty or undefined there.
    pub fn bpm_at(&self, time: f64) -> Option<f64> {
        let n = self.times.len();
        if n == 0 {
            return None;
        }
        let k = self.times.partition_point(|&t| t <= time);
        let v = if k == 0 {
            self.bpm[0]
        } else if k == n {
            self.bpm[n - 1]
        } else {
            let w = (time - self.times[k - 1]) / (self.times[k] - self.times[k - 1]);
            self.bpm[k - 1] + (self.bpm[k] - self.bpm[k - 1]) * w
        };
        v.is_finite().then_some(v)
    }

    /// Inverse-variance weighted mean of the track, bpm.
    pub fn mean_bpm(&self) -> Option<f64> {
        let (mut sum, mut weight) = (0f64, 0f64);
        for (b, s) in self.bpm.iter().zip(&self.sigma) {
            if b.is_finite() && *s > 0.0 {
                sum += b / (s * s);
                weight += 1.0 / (s * s);
            }
        }
        (weight > 0.0).then_some(sum / weight)
    }
}

/// Heart-rate tracker: per-window estimates from several methods, fused by a Kalman filter.
///
/// State `[rate, rate of change]`; every estimate is a scalar measurement of the rate whose
/// variance comes from its confidence. Estimates far from the prediction are rejected, which is
/// what keeps one estimator locking onto a motion cadence or a harmonic from dragging the track.
pub trait HrTracker<T>: Send + Sync {
    /// Tracks the heart rate over a band-limited pulse signal sampled at the plan's rate.
    fn track(&self, signal: &[T]) -> Result<HrTrack, StillbeatError>;

    /// The raw estimates of one window, indexed by [`HrMethod::index`]; disabled methods are
    /// `None`.
    fn estimate(&self, window: &[T]) -> Result<[Option<HrEstimate>; 4], StillbeatError>;

    /// Fuses estimates made elsewhere. `times[i]` is the center of window `i` in seconds and
    /// must be increasing.
    fn fuse(
        &self,
        times: &[f64],
        estimates: &[[Option<HrEstimate>; 4]],
    ) -> Result<HrTrack, StillbeatError>;

    /// Samples per window.
    fn window_len(&self) -> usize;

    /// Samples between windows.
    fn hop_len(&self) -> usize;

    fn options(&self) -> &TrackerOptions;
}

pub(crate) struct DefaultTracker<T> {
    options: TrackerOptions,
    rate: f64,
    window_len: usize,
    hop_len: usize,
    estimators: [Option<Box<dyn EstimatorCore>>; 4],
    /// Estimators that must agree against the track before [`HrTracker::track`] restarts it:
    /// more than half of the enabled ones.
    quorum: usize,
    _phantom: PhantomData<T>,
}

impl<T> DefaultTracker<T> {
    pub(crate) fn new(rate: f64, options: TrackerOptions) -> Result<Self, StillbeatError> {
        if !(rate.is_finite() && rate > 0.0) {
            return Err(invalid("rate", "must be positive and finite"));
        }
        for (name, v) in [
            ("window", options.window),
            ("hop", options.hop),
            ("sigma", options.sigma),
            ("gate", options.gate),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(invalid(name, "must be positive and finite"));
            }
        }
        if !(options.agility.is_finite() && options.agility >= 0.0) {
            return Err(invalid("agility", "must be non-negative and finite"));
        }
        if !(0.0..=1.0).contains(&options.trend_retention) {
            return Err(invalid("trend_retention", "must be inside 0..=1"));
        }
        if !(0.0..1.0).contains(&options.min_confidence) {
            return Err(invalid("min_confidence", "must be inside 0..1"));
        }
        let m = options.methods;
        if !(m.peaks || m.spectral || m.cepstral || m.ridge) {
            return Err(invalid("methods", "at least one estimator must be enabled"));
        }
        let window_len = (options.window * rate).round() as usize;
        let hop_len = ((options.hop * rate).round() as usize).max(1);
        let band = options.band;
        let estimators: [Option<Box<dyn EstimatorCore>>; 4] = [
            m.peaks
                .then(|| PeakEstimator::new(rate, window_len, band))
                .transpose()?
                .map(|e| Box::new(e) as Box<dyn EstimatorCore>),
            m.spectral
                .then(|| SpectralEstimator::new(rate, window_len, band))
                .transpose()?
                .map(|e| Box::new(e) as Box<dyn EstimatorCore>),
            m.cepstral
                .then(|| CepstralEstimator::new(rate, window_len, band))
                .transpose()?
                .map(|e| Box::new(e) as Box<dyn EstimatorCore>),
            m.ridge
                .then(|| RidgeEstimator::new(rate, window_len, band))
                .transpose()?
                .map(|e| Box::new(e) as Box<dyn EstimatorCore>),
        ];
        debug_assert_eq!(HrMethod::ALL.len(), estimators.len());
        Ok(Self {
            options,
            rate,
            window_len,
            hop_len,
            quorum: estimators.iter().flatten().count() / 2 + 1,
            estimators,
            _phantom: PhantomData,
        })
    }

    fn estimate_f64(&self, window: &[f64]) -> Result<[Option<HrEstimate>; 4], StillbeatError> {
        let mut out = [None; 4];
        for (dst, estimator) in out.iter_mut().zip(self.estimators.iter()) {
            if let Some(estimator) = estimator {
                *dst = estimator.run(window)?;
            }
        }
        Ok(out)
    }
}

/// One step of the filter, kept for the backward pass.
#[derive(Clone, Copy)]
struct Step {
    /// Predicted state and covariance `[p00, p01, p11]` before the measurements.
    predicted: ([f64; 2], [f64; 3]),
    /// After the measurements.
    filtered: ([f64; 2], [f64; 3]),
    /// Transition that led here: `[1, f01; 0, f11]`.
    transition: (f64, f64),
    /// The track (re)started at this step; nothing before it is linked to it.
    start: bool,
}

/// Confidence-weighted median of the usable estimates.
fn weighted_median(usable: &[(f64, f64)]) -> f64 {
    let mut sorted = usable.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * sorted.iter().map(|e| e.1).sum::<f64>();
    let mut acc = 0f64;
    for (bpm, weight) in sorted.iter() {
        acc += weight;
        if acc >= half {
            return *bpm;
        }
    }
    sorted[sorted.len() - 1].0
}

/// Variance of the rate when a track starts, bpm².
const START_VARIANCE: f64 = 100.0;
/// Variance of the rate of change when a track starts, (bpm/s)².
const START_TREND_VARIANCE: f64 = 1.0;

impl<T> DefaultTracker<T> {
    fn fuse_impl(
        &self,
        times: &[f64],
        estimates: &[[Option<HrEstimate>; 4]],
        quorum: usize,
    ) -> Result<HrTrack, StillbeatError> {
        if times.len() != estimates.len() {
            return Err(StillbeatError::TimestampsMismatch {
                timestamps: times.len(),
                rows: estimates.len(),
            });
        }
        if let Some(i) = times.windows(2).position(|w| !(w[1] > w[0])) {
            return Err(StillbeatError::NonMonotonicTimestamps {
                stream: 0,
                index: i + 1,
            });
        }
        let o = &self.options;
        let n = times.len();
        let mut steps: Vec<Option<Step>> = try_vec![None; n];
        let mut accepted = try_vec![0u8; n];
        let mut state: Option<([f64; 2], [f64; 3])> = None;
        let mut rejected_in_a_row = 0usize;

        for i in 0..n {
            let mut usable: Vec<(f64, f64)> = estimates[i]
                .iter()
                .flatten()
                .filter(|e| {
                    e.bpm.is_finite()
                        && e.confidence.is_finite()
                        && e.confidence >= o.min_confidence
                        && o.band.contains(e.bpm)
                })
                .map(|e| (e.bpm, e.confidence.min(1.0)))
                .collect();
            usable.sort_by(|a, b| b.1.total_cmp(&a.1));

            let start_from = |usable: &[(f64, f64)]| {
                (
                    [weighted_median(usable), 0.0],
                    [START_VARIANCE, 0.0, START_TREND_VARIANCE],
                )
            };
            let mut start = false;
            let (mut x, mut p, transition) = match state {
                None => {
                    if usable.is_empty() {
                        continue;
                    }
                    start = true;
                    let (x, p) = start_from(&usable);
                    (x, p, (0.0, 1.0))
                }
                Some((x, p)) => {
                    let dt = times[i] - times[i - 1];
                    let keep = o.trend_retention.powf(dt);
                    let q = o.agility * o.agility;
                    // x ← F x,  P ← F P Fᵀ + Q,  F = [1 dt; 0 keep]
                    let x = [fmla(dt, x[1], x[0]), keep * x[1]];
                    let p00 = fmla(
                        2.0 * dt,
                        p[1],
                        fmla(dt * dt, p[2], fmla(q * dt * dt, dt / 3.0, p[0])),
                    );
                    let p01 = fmla(keep, fmla(dt, p[2], p[1]), q * dt * dt / 2.0);
                    let p11 = fmla(keep * keep, p[2], q * dt);
                    (x, [p00, p01, p11], (dt, keep))
                }
            };
            let mut predicted = (x, p);

            // Variance of an estimate with this confidence, bpm².
            let variance = |confidence: f64| {
                let deviation = o.sigma / (confidence * confidence);
                deviation * deviation
            };
            // The gate: within `gate` standard deviations of the track, the estimate's own
            // uncertainty included.
            let fits = |x: &[f64; 2], p: &[f64; 3], bpm: f64, confidence: f64| {
                let innovation = bpm - x[0];
                innovation * innovation <= o.gate * o.gate * (p[0] + variance(confidence))
            };
            let update = |x: &mut [f64; 2], p: &mut [f64; 3], usable: &[(f64, f64)]| -> u8 {
                let mut count = 0u8;
                for &(bpm, confidence) in usable {
                    if !fits(x, p, bpm, confidence) {
                        continue;
                    }
                    let r = variance(confidence);
                    let innovation = bpm - x[0];
                    let s = p[0] + r;
                    let (k0, k1) = (p[0] / s, p[1] / s);
                    x[0] = fmla(k0, innovation, x[0]);
                    x[1] = fmla(k1, innovation, x[1]);
                    // Joseph form for a scalar measurement of the first state.
                    let p00 = fmla((1.0 - k0) * (1.0 - k0), p[0], k0 * k0 * r);
                    let p01 = fmla(1.0 - k0, fmla(-k1, p[0], p[1]), k0 * k1 * r);
                    let p11 = fmla(-2.0 * k1, p[1], fmla(k1 * k1, p[0] + r, p[2]));
                    *p = [p00, p01, p11];
                    count += 1;
                }
                count
            };
            // Most of the estimators agree with each other and the best of them does not fit
            // the track: if that lasts a few steps, the track is the one that is wrong. Two are
            // not enough out of four: the spectral and the ridge estimator fail together, on
            // the same harmonic of the same shake. Whether something else was accepted does not
            // count here. A vague estimate passes the gate from far away, because its own
            // variance widens it, and a single estimator can stay on the old rate (the ridge on
            // twice the pulse); either would otherwise hold a wrong track for as long as it
            // keeps turning up.
            let outvoted = !start && !usable.is_empty() && {
                let median = weighted_median(&usable);
                // `usable` is ordered by confidence, so the first one that agrees is the best.
                let mut agreeing = usable
                    .iter()
                    .filter(|e| (e.0 - median).abs() <= 0.1 * median);
                let best = agreeing.next();
                agreeing.count() + 1 >= quorum
                    && best.is_some_and(|&(bpm, c)| !fits(&x, &p, bpm, c))
            };
            let mut count = update(&mut x, &mut p, &usable);

            // A step with nothing to go by ends the run too.
            rejected_in_a_row = if outvoted { rejected_in_a_row + 1 } else { 0 };
            if rejected_in_a_row >= o.reacquire_after.max(1) {
                start = true;
                (x, p) = start_from(&usable);
                predicted = (x, p);
                count = update(&mut x, &mut p, &usable);
                rejected_in_a_row = 0;
            }

            x[0] = x[0].clamp(o.band.min_bpm, o.band.max_bpm);
            accepted[i] = count;
            state = Some((x, p));
            steps[i] = Some(Step {
                predicted,
                filtered: (x, p),
                transition,
                start,
            });
        }

        let mut bpm = try_vec![f64::NAN; n];
        let mut sigma = try_vec![f64::NAN; n];
        let mut smoothed: Option<([f64; 2], [f64; 3])> = None;
        for i in (0..n).rev() {
            let Some(step) = steps[i] else {
                continue;
            };
            let (mut x, mut p) = step.filtered;
            if o.smooth
                && let (Some((xs, ps)), Some(next)) =
                    (smoothed, steps.get(i + 1).copied().flatten())
                && !next.start
            {
                let (dt, keep) = next.transition;
                let (xp, pp) = next.predicted;
                // C = P Fᵀ P⁻¹(predicted next)
                let pf = [
                    [p[0] + dt * p[1], keep * p[1]],
                    [fmla(dt, p[2], p[1]), keep * p[2]],
                ];
                let det = fmla(pp[0], pp[2], -(pp[1] * pp[1]));
                if det > 0.0 {
                    let inv = [[pp[2] / det, -pp[1] / det], [-pp[1] / det, pp[0] / det]];
                    let c = [
                        [
                            fmla(pf[0][0], inv[0][0], pf[0][1] * inv[1][0]),
                            fmla(pf[0][0], inv[0][1], pf[0][1] * inv[1][1]),
                        ],
                        [
                            fmla(pf[1][0], inv[0][0], pf[1][1] * inv[1][0]),
                            fmla(pf[1][0], inv[0][1], pf[1][1] * inv[1][1]),
                        ],
                    ];
                    let dx = [xs[0] - xp[0], xs[1] - xp[1]];
                    x = [
                        fmla(c[0][0], dx[0], fmla(c[0][1], dx[1], x[0])),
                        fmla(c[1][0], dx[0], fmla(c[1][1], dx[1], x[1])),
                    ];
                    let d = [ps[0] - pp[0], ps[1] - pp[1], ps[2] - pp[2]];
                    // P + C D Cᵀ
                    let cd = [
                        [
                            fmla(c[0][0], d[0], c[0][1] * d[1]),
                            fmla(c[0][0], d[1], c[0][1] * d[2]),
                        ],
                        [
                            fmla(c[1][0], d[0], c[1][1] * d[1]),
                            fmla(c[1][0], d[1], c[1][1] * d[2]),
                        ],
                    ];
                    p = [
                        fmla(cd[0][0], c[0][0], fmla(cd[0][1], c[0][1], p[0])),
                        fmla(cd[0][0], c[1][0], fmla(cd[0][1], c[1][1], p[1])),
                        fmla(cd[1][0], c[1][0], fmla(cd[1][1], c[1][1], p[2])),
                    ];
                }
            }
            smoothed = Some((x, p));
            bpm[i] = x[0].clamp(o.band.min_bpm, o.band.max_bpm);
            sigma[i] = p[0].max(0.0).sqrt();
        }
        // Windows before the track started take its first value, with the start uncertainty.
        if let Some(first) = bpm.iter().position(|v| v.is_finite()) {
            for i in 0..first {
                bpm[i] = bpm[first];
                sigma[i] = START_VARIANCE.sqrt();
            }
        }

        Ok(HrTrack {
            times: try_to_vec(times)?,
            bpm,
            sigma,
            accepted,
            estimates: try_to_vec(estimates)?,
        })
    }
}

impl<T: StillSample> HrTracker<T> for DefaultTracker<T> {
    fn track(&self, signal: &[T]) -> Result<HrTrack, StillbeatError> {
        if signal.len() < self.window_len {
            return Err(StillbeatError::SignalTooShort {
                len: signal.len(),
                required: self.window_len,
            });
        }
        let count = (signal.len() - self.window_len) / self.hop_len + 1;
        let mut times = try_with_capacity(count)?;
        let mut estimates = try_with_capacity(count)?;
        for k in 0..count {
            let from = k * self.hop_len;
            let window = to_f64_window(&signal[from..from + self.window_len], self.window_len)?;
            estimates.push(self.estimate_f64(&window)?);
            times.push((from as f64 + 0.5 * (self.window_len - 1) as f64) / self.rate);
        }
        self.fuse_impl(&times, &estimates, self.quorum)
    }

    fn estimate(&self, window: &[T]) -> Result<[Option<HrEstimate>; 4], StillbeatError> {
        let window = to_f64_window(window, self.window_len)?;
        self.estimate_f64(&window)
    }

    fn fuse(
        &self,
        times: &[f64],
        estimates: &[[Option<HrEstimate>; 4]],
    ) -> Result<HrTrack, StillbeatError> {
        // The estimates come from outside, possibly for other methods than this plan runs:
        // the quorum is more than half of the methods that take part.
        let filled = (0..4)
            .filter(|&m| estimates.iter().any(|e| e[m].is_some()))
            .count();
        self.fuse_impl(times, estimates, filled / 2 + 1)
    }

    fn window_len(&self) -> usize {
        self.window_len
    }

    fn hop_len(&self) -> usize {
        self.hop_len
    }

    fn options(&self) -> &TrackerOptions {
        &self.options
    }
}
