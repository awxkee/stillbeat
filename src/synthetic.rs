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
//! Synthetic finger-on-camera recordings with a known answer.
//!
//! A [`Scenario`] describes a pulse with a slowly varying heart rate, bursts of hand motion seen
//! by a six-axis IMU, and how that motion leaks into the PPG. [`Scenario::generate`] renders it
//! the way a phone would deliver it: camera frames near 30 fps with jitter and dropped frames,
//! accelerometer and gyroscope near 100 Hz on their own timestamps, everything on one clock.
//! The clean pulse and the heart rate are kept, so cancellation and tracking can be scored.
//!
//! Everything is deterministic for a given seed and uses correctly rounded math, so the numbers
//! are the same on every platform.
//!
//! This is a test signal, not a physiological model: real coupling between hand motion and a
//! fingertip on a lens is not known to be linear, and no claim about real recordings follows
//! from results on these signals.

use crate::align::{AlignOptions, Aligner, DefaultAligner, TimedStream};
use crate::condition::{Conditioner, DefaultConditioner};
use crate::err::StillbeatError;
use crate::hr::{DefaultTracker, HrTrack, HrTracker};
use crate::mla::{fmla, sum_of_squares};
use crate::pipeline::{DefaultPipeline, MotionPipeline, PipelineOptions, PipelineOutput};
use pxfm::{f_cos, f_exp, f_log, f_log10, f_sin};
use std::f64::consts::PI;

/// SplitMix64 with a Box–Muller normal generator.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [low, high).
    pub fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    /// Standard normal.
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u = 1.0 - self.uniform();
        let v = self.uniform();
        let radius = (-2.0 * f_log(u)).sqrt();
        self.spare = Some(radius * f_sin(2.0 * PI * v));
        radius * f_cos(2.0 * PI * v)
    }
}

/// A stretch of hand motion.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Burst {
    /// Seconds from the start of the recording.
    pub start: f64,
    pub end: f64,
    /// 1 is a firm shake: about 80 mg and 0.3 rad/s RMS.
    pub strength: f64,
}

/// Description of a synthetic recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    pub seed: u64,
    /// Length of the recording, seconds.
    pub duration: f64,
    /// True camera frame rate, Hz.
    pub frame_rate: f64,
    /// Standard deviation of the frame timestamp jitter, seconds.
    pub frame_jitter: f64,
    /// Single frames removed at random.
    pub dropped_frames: usize,
    /// True IMU rate, Hz.
    pub imu_rate: f64,
    /// Standard deviation of the IMU timestamp jitter, seconds.
    pub imu_jitter: f64,
    /// Mean heart rate, bpm.
    pub heart_rate: f64,
    /// Amplitude of the slow heart-rate variation, bpm.
    pub heart_rate_swing: f64,
    /// White sensor noise in the PPG, relative to the pulse RMS.
    pub sensor_noise: f64,
    pub bursts: Vec<Burst>,
    /// Artifact RMS inside a burst of strength 1, relative to the pulse RMS.
    pub artifact_gain: f64,
    /// Frequency of a periodic shake mixed into the motion, Hz. Put it on the heart rate to make
    /// the worst case for a spectral estimator.
    pub cadence: Option<f64>,
    /// Seconds by which the camera pipeline lags the IMU.
    pub camera_delay: f64,
    /// Share of the artifact (0 to 1) that is a quadratic function of the motion and therefore
    /// invisible to a linear canceler.
    pub nonlinearity: f64,
    /// Amplitude of a heartbeat-locked vibration in the accelerometer, in g; the gyroscope gets
    /// twice the number in rad/s. Models a hand-held phone picking up the pulse.
    pub cardiac_leak: f64,
    /// Relative change of the motion-to-PPG coupling over the recording.
    pub coupling_drift: f64,
    /// Clock value of the first camera frame, seconds (a device uptime).
    pub clock_start: f64,
}

impl Default for Scenario {
    fn default() -> Self {
        Self::linear()
    }
}

impl Scenario {
    /// Three bursts of motion coupled linearly into the PPG, the coupling changing by 10 %
    /// over the recording.
    pub fn linear() -> Self {
        Self {
            seed: 0x5711_BEA7,
            duration: 60.0,
            frame_rate: 29.97,
            frame_jitter: 0.0015,
            dropped_frames: 3,
            imu_rate: 99.4,
            imu_jitter: 0.0004,
            heart_rate: 72.0,
            heart_rate_swing: 6.0,
            sensor_noise: 0.05,
            bursts: vec![
                Burst {
                    start: 8.0,
                    end: 16.0,
                    strength: 1.0,
                },
                Burst {
                    start: 26.0,
                    end: 31.0,
                    strength: 1.5,
                },
                Burst {
                    start: 40.0,
                    end: 52.0,
                    strength: 0.8,
                },
            ],
            artifact_gain: 3.0,
            cadence: None,
            camera_delay: 0.04,
            nonlinearity: 0.0,
            cardiac_leak: 0.0,
            coupling_drift: 0.1,
            clock_start: 48_211.37,
        }
    }

    /// The linear scenario with a coupling that changes by 30 % within seconds, faster than a
    /// canceller with a useful memory can follow.
    pub fn drifting() -> Self {
        Self {
            seed: 0xD21F_7005,
            coupling_drift: 0.3,
            ..Self::linear()
        }
    }

    /// The same scenario rendered from another seed: other noise, other coupling.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The linear scenario with a periodic shake close to the heart rate.
    pub fn cadence() -> Self {
        Self {
            seed: 0xCADE_0001,
            cadence: Some(1.3),
            ..Self::linear()
        }
    }

    /// 40 % of the artifact is quadratic in the motion.
    pub fn nonlinear() -> Self {
        Self {
            seed: 0x0BAD_C0DE,
            nonlinearity: 0.4,
            ..Self::linear()
        }
    }

    /// The linear scenario, with 2 mg of heartbeat in the accelerometer.
    pub fn cardiac_leak() -> Self {
        Self {
            seed: 0x1EA4_0002,
            cardiac_leak: 0.002,
            ..Self::linear()
        }
    }

    /// No motion at all, but the heartbeat is in the IMU.
    pub fn still() -> Self {
        Self {
            seed: 0x5711_0003,
            bursts: vec![],
            cardiac_leak: 0.002,
            ..Self::linear()
        }
    }

    /// Fast pulse with one long burst.
    pub fn fast_pulse() -> Self {
        Self {
            seed: 0xFA57_0004,
            heart_rate: 118.0,
            heart_rate_swing: 10.0,
            bursts: vec![Burst {
                start: 15.0,
                end: 40.0,
                strength: 1.2,
            }],
            ..Self::linear()
        }
    }
}

/// A rendered [`Scenario`].
#[derive(Debug, Clone)]
pub struct Recording {
    /// Camera frame timestamps, seconds.
    pub ppg_t: Vec<f64>,
    /// Mean red-channel value per frame: baseline, pulse, artifact and noise.
    pub ppg: Vec<f64>,
    /// The pulse alone at the frame timestamps.
    pub clean: Vec<f64>,
    /// The artifact alone at the frame timestamps.
    pub artifact: Vec<f64>,
    pub accel_t: Vec<f64>,
    /// Accelerometer, `xyz` interleaved, in g, gravity included.
    pub accel: Vec<f64>,
    pub gyro_t: Vec<f64>,
    /// Gyroscope, `xyz` interleaved, in rad/s.
    pub gyro: Vec<f64>,
    scenario: Scenario,
    hr_phase: [f64; 2],
}

const HR_PERIODS: [f64; 2] = [45.0, 11.0];
const HR_SHARES: [f64; 2] = [1.0, 0.3];
/// Harmonic amplitudes and phase lags of the pulse shape.
const PULSE: [(f64, f64); 4] = [(1.0, 0.0), (0.45, 0.9), (0.18, 1.7), (0.07, 2.4)];
/// Rate of the internal "physical" grid, Hz.
const FINE_RATE: f64 = 400.0;
/// Margin of the fine grid before and after the recording, seconds.
const MARGIN: f64 = 1.0;
/// Length of the motion-to-PPG impulse responses, seconds.
const COUPLING_SPAN: f64 = 0.2;

impl Recording {
    /// The scenario this was rendered from.
    pub fn scenario(&self) -> &Scenario {
        &self.scenario
    }

    /// True heart rate at clock time `t`, bpm.
    pub fn heart_rate_at(&self, t: f64) -> f64 {
        heart_rate(
            &self.scenario,
            &self.hr_phase,
            t - self.scenario.clock_start,
        )
    }

    /// Whether clock time `t` is inside a burst.
    pub fn in_motion(&self, t: f64) -> bool {
        let rel = t - self.scenario.clock_start;
        self.scenario
            .bursts
            .iter()
            .any(|b| rel >= b.start && rel <= b.end)
    }
}

/// How a pipeline run on a [`Recording`] compares with the known answer.
#[derive(Debug, Clone)]
pub struct Evaluation {
    pub output: PipelineOutput<f64>,
    /// Signal-to-noise ratio of the band-limited PPG against the true pulse over the whole
    /// recording, dB, before cancellation.
    pub snr_before: f64,
    /// The same after cancellation.
    pub snr_after: f64,
    /// Signal-to-noise ratio inside the motion bursts only, dB; NaN when there are none.
    pub motion_snr_before: f64,
    pub motion_snr_after: f64,
    /// Mean absolute error of the tracked heart rate, bpm, tracked on the PPG before
    /// cancellation.
    pub hr_error_before: f64,
    /// The same for the track on the cleaned PPG.
    pub hr_error_after: f64,
    /// Heart-rate error over the windows centerd inside a burst; NaN when there are none.
    pub motion_hr_error_before: f64,
    pub motion_hr_error_after: f64,
    /// Seconds of the aligned recording that are inside a burst.
    pub true_motion_seconds: f64,
}

impl Recording {
    /// The recording as the streams a pipeline takes: PPG, accelerometer, gyroscope.
    pub fn streams(&self) -> (TimedStream<'_, f64>, [TimedStream<'_, f64>; 2]) {
        (
            TimedStream::ppg(&self.ppg_t, &self.ppg),
            [
                TimedStream::accelerometer(&self.accel_t, &self.accel),
                TimedStream::gyroscope(&self.gyro_t, &self.gyro),
            ],
        )
    }

    /// Runs the pipeline on the recording and scores it against the true pulse and heart rate.
    pub fn evaluate(&self, options: PipelineOptions) -> Result<Evaluation, StillbeatError> {
        let (ppg, references) = self.streams();
        let output = DefaultPipeline::<f64>::new(options)?.execute(&ppg, &references)?;
        let rate = output.rate;
        let n = output.cleaned.len();

        // The true pulse through the same resampling and the same band-pass.
        let aligner = DefaultAligner::<f64>::new(AlignOptions {
            reference_offset: output.reference_offset,
            ..options.align
        })?;
        let truth = aligner.align(&TimedStream::ppg(&self.ppg_t, &self.clean), &references)?;
        let truth =
            DefaultConditioner::<f64>::new(rate, options.condition)?.bandpass(&truth.ppg)?;
        debug_assert_eq!(truth.len(), n);

        let moving: Vec<bool> = (0..n)
            .map(|i| self.in_motion(output.start + i as f64 / rate))
            .collect();
        // The band-pass rings at both ends of every signal; leave a second out.
        let skip = (rate as usize).min(n / 4);
        let snr = |x: &[f64], pick: &dyn Fn(usize) -> bool| -> f64 {
            let (mut signal, mut noise) = (0f64, 0f64);
            for i in (skip..n - skip).filter(|&i| pick(i)) {
                signal = fmla(truth[i], truth[i], signal);
                noise = fmla(x[i] - truth[i], x[i] - truth[i], noise);
            }
            if signal > 0.0 && noise > 0.0 {
                10.0 * f_log10(signal / noise)
            } else {
                f64::NAN
            }
        };

        let tracker = DefaultTracker::<f64>::new(rate, options.tracker)?;
        let before = tracker.track(&output.filtered)?;
        let half = 0.5 * options.tracker.window;
        let hr_error = |track: &HrTrack, pick: &dyn Fn(f64) -> bool| -> f64 {
            let (mut sum, mut count) = (0f64, 0usize);
            for (&t, &bpm) in track.times.iter().zip(&track.bpm) {
                let center = output.start + t;
                if !pick(center) {
                    continue;
                }
                // The true rate averaged over the window the estimate was made from.
                let steps = 16;
                let expected = (0..=steps)
                    .map(|k| {
                        self.heart_rate_at(center - half + 2.0 * half * k as f64 / steps as f64)
                    })
                    .sum::<f64>()
                    / (steps + 1) as f64;
                sum += if bpm.is_finite() {
                    (bpm - expected).abs()
                } else {
                    expected
                };
                count += 1;
            }
            if count > 0 {
                sum / count as f64
            } else {
                f64::NAN
            }
        };

        Ok(Evaluation {
            snr_before: snr(&output.filtered, &|_| true),
            snr_after: snr(&output.cleaned, &|_| true),
            motion_snr_before: snr(&output.filtered, &|i| moving[i]),
            motion_snr_after: snr(&output.cleaned, &|i| moving[i]),
            hr_error_before: hr_error(&before, &|_| true),
            hr_error_after: hr_error(&output.track, &|_| true),
            motion_hr_error_before: hr_error(&before, &|t| self.in_motion(t)),
            motion_hr_error_after: hr_error(&output.track, &|t| self.in_motion(t)),
            true_motion_seconds: moving.iter().filter(|m| **m).count() as f64 / rate,
            output,
        })
    }
}

fn heart_rate(s: &Scenario, phase: &[f64; 2], rel: f64) -> f64 {
    let mut hr = s.heart_rate;
    for k in 0..2 {
        hr = fmla(
            s.heart_rate_swing * HR_SHARES[k],
            f_sin(2.0 * PI * rel / HR_PERIODS[k] + phase[k]),
            hr,
        );
    }
    hr
}

/// Cardiac phase at `rel` seconds: 2π × the integral of the heart rate in Hz.
fn cardiac_phase(s: &Scenario, phase: &[f64; 2], rel: f64) -> f64 {
    let mut beats = s.heart_rate * rel / 60.0;
    for k in 0..2 {
        let w = 2.0 * PI / HR_PERIODS[k];
        beats = fmla(
            s.heart_rate_swing * HR_SHARES[k] / 60.0,
            (f_cos(phase[k]) - f_cos(fmla(w, rel, phase[k]))) / w,
            beats,
        );
    }
    2.0 * PI * beats
}

fn pulse_shape(phase: f64) -> f64 {
    PULSE.iter().enumerate().fold(0f64, |acc, (k, &(a, lag))| {
        fmla(a, f_cos((k + 1) as f64 * phase - lag), acc)
    })
}

/// RMS of the unit pulse shape.
fn pulse_rms() -> f64 {
    (PULSE.iter().fold(0f64, |acc, &(a, _)| fmla(a, a, acc)) / 2.0).sqrt()
}

/// Linear interpolation on the fine grid, which starts at `-MARGIN` seconds.
fn sample_fine(fine: &[f64], rel: f64) -> f64 {
    let pos = ((rel + MARGIN) * FINE_RATE).clamp(0.0, (fine.len() - 1) as f64);
    let k = (pos.floor() as usize).min(fine.len() - 2);
    let w = pos - k as f64;
    fmla(fine[k + 1] - fine[k], w, fine[k])
}

/// White noise shaped to roughly 0.5–4 Hz on the fine grid, unit RMS.
fn band_noise(rng: &mut Rng, len: usize) -> Vec<f64> {
    let low = 1.0 - f_exp(-2.0 * PI * 4.0 / FINE_RATE);
    let high = 1.0 - f_exp(-2.0 * PI * 0.5 / FINE_RATE);
    let (mut a, mut b, mut slow) = (0f64, 0f64, 0f64);
    let warm = (4.0 * FINE_RATE) as usize;
    let mut out = Vec::with_capacity(len);
    for i in 0..len + warm {
        let white = rng.normal();
        a = fmla(low, white - a, a);
        b = fmla(low, a - b, b);
        slow = fmla(high, b - slow, slow);
        if i >= warm {
            out.push(b - slow);
        }
    }
    let rms = (sum_of_squares(&out) / len as f64).sqrt();
    out.iter_mut().for_each(|v| *v /= rms);
    out
}

/// Burst envelope on the fine grid, with 0.3 s raised-cosine edges.
fn envelope(s: &Scenario, len: usize) -> Vec<f64> {
    const EDGE: f64 = 0.3;
    (0..len)
        .map(|i| {
            let rel = i as f64 / FINE_RATE - MARGIN;
            s.bursts
                .iter()
                .map(|b| {
                    let inside = (rel - b.start).min(b.end - rel);
                    if inside <= 0.0 {
                        0.0
                    } else if inside >= EDGE {
                        b.strength
                    } else {
                        b.strength * 0.5 * (1.0 - f_cos(PI * inside / EDGE))
                    }
                })
                .fold(0f64, f64::max)
        })
        .collect()
}

/// RMS of `x / mask` well inside the bursts (the edges, where the envelope is small and the
/// impulse-response tails are not, would dominate otherwise).
fn rms_where(x: &[f64], mask: &[f64]) -> f64 {
    let (sum, count) = x
        .iter()
        .zip(mask.iter())
        .filter(|(_, m)| **m >= 0.5)
        .fold((0f64, 0usize), |(s, c), (v, m)| {
            (fmla(v / m, v / m, s), c + 1)
        });
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt()
    }
}

impl Scenario {
    /// Renders the scenario.
    pub fn generate(&self) -> Recording {
        let mut rng = Rng::new(self.seed);
        let hr_phase = [rng.range(0.0, 2.0 * PI), rng.range(0.0, 2.0 * PI)];
        let fine_len = ((self.duration + 2.0 * MARGIN) * FINE_RATE) as usize + 2;
        let env = envelope(self, fine_len);

        // Six motion channels from four latent sources, so the channels are correlated the way
        // rotation and acceleration of one rigid phone are.
        let sources: Vec<Vec<f64>> = (0..4).map(|_| band_noise(&mut rng, fine_len)).collect();
        let cadence_phase: Vec<f64> = (0..6).map(|_| rng.range(0.0, 2.0 * PI)).collect();
        let mut motion: Vec<Vec<f64>> = Vec::with_capacity(6);
        for &phase in cadence_phase.iter() {
            let mix: Vec<f64> = (0..4).map(|_| rng.range(-1.0, 1.0)).collect();
            let own = band_noise(&mut rng, fine_len);
            let cadence_share = rng.range(0.6, 1.2);
            let mut channel: Vec<f64> = (0..fine_len)
                .map(|i| {
                    let mut v = 0.3 * own[i];
                    for (m, src) in mix.iter().zip(sources.iter()) {
                        v = fmla(*m, src[i], v);
                    }
                    v
                })
                .collect();
            let rms = (sum_of_squares(&channel) / fine_len as f64).sqrt();
            for (i, v) in channel.iter_mut().enumerate() {
                *v /= rms;
                if let Some(f) = self.cadence {
                    let rel = i as f64 / FINE_RATE - MARGIN;
                    *v = fmla(
                        cadence_share * 2f64.sqrt(),
                        f_sin(2.0 * PI * f * rel + phase),
                        0.6 * *v,
                    );
                }
                *v *= env[i];
            }
            motion.push(channel);
        }

        // Linear coupling: one smooth 0.2 s impulse response per channel with a drifting gain.
        let taps = (COUPLING_SPAN * FINE_RATE) as usize;
        let mut linear = vec![0f64; fine_len];
        for channel in motion.iter() {
            let gain = rng.range(0.4, 1.0) * if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
            let decay = rng.range(0.02, 0.05);
            let ring = rng.range(1.0, 6.0);
            let drift_period = rng.range(15.0, 40.0);
            let drift_phase = rng.range(0.0, 2.0 * PI);
            let kernel: Vec<f64> = (0..taps)
                .map(|k| {
                    let tau = k as f64 / FINE_RATE;
                    (tau / decay) * f_exp(1.0 - tau / decay) * f_cos(2.0 * PI * ring * tau)
                })
                .collect();
            let norm = 1.0 / kernel.iter().map(|v| v.abs()).sum::<f64>();
            for i in taps..fine_len {
                let rel = i as f64 / FINE_RATE - MARGIN;
                let mut acc = 0f64;
                for (k, h) in kernel.iter().enumerate() {
                    acc = fmla(*h, channel[i - k], acc);
                }
                let drift = fmla(
                    self.coupling_drift,
                    f_sin(2.0 * PI * rel / drift_period + drift_phase),
                    1.0,
                );
                linear[i] = fmla(gain * drift * norm, acc, linear[i]);
            }
        }

        // Quadratic coupling: what a pressure change that depends on |motion| would add.
        let mut quadratic: Vec<f64> = (0..fine_len)
            .map(|i| {
                fmla(
                    motion[0][i],
                    motion[3][i],
                    0.5 * motion[1][i] * motion[1][i],
                )
            })
            .collect();
        let smooth = 1.0 - f_exp(-2.0 * PI * 3.0 / FINE_RATE);
        let mut state = 0f64;
        for (i, v) in quadratic.iter_mut().enumerate() {
            state = fmla(smooth, *v - state, state);
            // Take out the slow part so the term stays in the pulse band.
            *v = fmla(-0.5 * env[i], env[i], state);
        }

        let pulse_level = pulse_rms();
        let scale_to = |x: &mut [f64], share: f64| {
            let rms = rms_where(x, &env);
            if rms > 0.0 {
                let k = share * self.artifact_gain * pulse_level / rms;
                x.iter_mut().for_each(|v| *v *= k);
            }
        };
        scale_to(&mut linear, 1.0 - self.nonlinearity);
        scale_to(&mut quadratic, self.nonlinearity);
        // rms_where divides by the envelope, so a burst of strength s carries s × the gain.
        let artifact_fine: Vec<f64> = linear
            .iter()
            .zip(quadratic.iter())
            .map(|(a, b)| a + b)
            .collect();

        // Camera frames.
        let frames = (self.duration * self.frame_rate) as usize;
        let mut drop: Vec<usize> = (0..self.dropped_frames)
            .map(|_| 10 + (rng.uniform() * (frames - 20) as f64) as usize)
            .collect();
        drop.sort_unstable();
        let (mut ppg_t, mut ppg, mut clean, mut artifact) = (vec![], vec![], vec![], vec![]);
        let breath_phase = rng.range(0.0, 2.0 * PI);
        for k in 0..frames {
            let jitter = (self.frame_jitter * rng.normal())
                .clamp(-0.3 / self.frame_rate, 0.3 / self.frame_rate);
            let noise = self.sensor_noise * pulse_level * rng.normal();
            if drop.binary_search(&k).is_ok() {
                continue;
            }
            let rel = k as f64 / self.frame_rate + jitter;
            let breath = f_sin(2.0 * PI * 0.25 * rel + breath_phase);
            let beat = fmla(0.1, breath, 1.0) * pulse_shape(cardiac_phase(self, &hr_phase, rel));
            let moved = sample_fine(&artifact_fine, rel - self.camera_delay);
            let baseline = fmla(0.5, breath, fmla(2.0, f_sin(2.0 * PI * rel / 50.0), 180.0));
            ppg_t.push(self.clock_start + rel);
            ppg.push(baseline + beat + moved + noise);
            clean.push(beat);
            artifact.push(moved);
        }

        // IMU: accelerometer and gyroscope on their own timestamps.
        let gravity = [0.10, -0.22, -0.97];
        let leak_axis = [0.5, 0.3, 0.8];
        let mut imu = |channels: std::ops::Range<usize>, offset: f64, gyro: bool| {
            let count = ((self.duration + 0.6) * self.imu_rate) as usize;
            let mut t = Vec::with_capacity(count);
            let mut x = Vec::with_capacity(count * 3);
            for k in 0..count {
                let jitter = (self.imu_jitter * rng.normal())
                    .clamp(-0.3 / self.imu_rate, 0.3 / self.imu_rate);
                let rel = offset + k as f64 / self.imu_rate + jitter;
                t.push(self.clock_start + rel);
                let beat = pulse_shape(cardiac_phase(self, &hr_phase, rel) - 0.6);
                for (axis, c) in channels.clone().enumerate() {
                    let moved = sample_fine(&motion[c], rel);
                    x.push(if gyro {
                        0.3 * moved
                            + 2.0 * self.cardiac_leak * leak_axis[axis] * beat
                            + 0.001 * rng.normal()
                    } else {
                        gravity[axis]
                            + 0.08 * moved
                            + self.cardiac_leak * leak_axis[axis] * beat
                            + 0.0005 * rng.normal()
                    });
                }
            }
            (t, x)
        };
        let (accel_t, accel) = imu(0..3, -0.35, false);
        let (gyro_t, gyro) = imu(3..6, -0.347, true);

        Recording {
            ppg_t,
            ppg,
            clean,
            artifact,
            accel_t,
            accel,
            gyro_t,
            gyro,
            scenario: self.clone(),
            hr_phase,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendering_is_deterministic_and_well_formed() {
        let a = Scenario::linear().generate();
        let b = Scenario::linear().generate();
        assert_eq!(a.ppg, b.ppg);
        assert_eq!(a.accel, b.accel);
        assert!(a.ppg_t.windows(2).all(|w| w[1] > w[0]));
        assert!(a.accel_t.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(a.accel.len(), 3 * a.accel_t.len());
        assert_eq!(a.gyro.len(), 3 * a.gyro_t.len());
        assert_eq!(a.ppg.len(), (60.0 * 29.97) as usize - 3);
        // Heart rate stays in the configured range.
        for &t in a.ppg_t.iter() {
            let hr = a.heart_rate_at(t);
            assert!((72.0 - 8.0..=72.0 + 8.0).contains(&hr));
        }
    }

    #[test]
    fn artifact_has_the_requested_level_inside_bursts_only() {
        let r = Scenario::linear().generate();
        let level = pulse_rms();
        let rms = |from: f64, to: f64| {
            let v: Vec<f64> = r
                .ppg_t
                .iter()
                .zip(r.artifact.iter())
                .filter(|(t, _)| {
                    let rel = **t - r.scenario().clock_start;
                    rel >= from && rel < to
                })
                .map(|(_, v)| *v)
                .collect();
            (v.iter().map(|v| v * v).sum::<f64>() / v.len() as f64).sqrt()
        };
        assert!(rms(0.0, 7.0) < 1e-9);
        assert!(rms(18.0, 25.0) < 1e-9);
        let inside = rms(9.0, 15.0) / level;
        assert!((1.5..=4.5).contains(&inside), "{inside}");
    }

    #[test]
    fn cardiac_phase_integrates_the_heart_rate() {
        let s = Scenario::linear();
        let phase = [0.4, 1.3];
        let dt = 1e-3;
        let mut beats = 0f64;
        for i in 0..30_000 {
            beats += heart_rate(&s, &phase, (i as f64 + 0.5) * dt) / 60.0 * dt;
        }
        let exact = cardiac_phase(&s, &phase, 30.0) / (2.0 * PI);
        assert!((beats - exact).abs() < 1e-6, "{beats} vs {exact}");
    }
}
