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
use crate::err::{StillbeatError, checked_len, try_collect, try_vec, try_with_capacity};
use crate::hr::{EstimatorCore, HrBand, HrEstimate, HrMethod, parabolic_offset, validate_window};
use crate::mla::fmla;
use pxfm::{f_exp, f_log};
use scalet::{CwtExecutor, CwtPadding, CwtScalesOptions, CwtWavelet, MorletWavelet, Scalet};
use std::sync::Arc;

/// Voices per octave of the transform.
const VOICES: usize = 24;
/// Cost, in nats of energy, of the ridge moving by one scale row between two samples.
const JUMP_COST: f64 = 2.0;
/// Largest move of the ridge between two samples, in scale rows.
const MAX_JUMP: usize = 2;
/// Share of the window dropped at each end, where the wavelets run off the data.
const EDGE: f64 = 0.125;
/// Share of band energy within an eighth of an octave of the ridge for a clean pulse.
const CLEAN_SHARE: f64 = 0.6;

/// Heart rate from the ridge of a Morlet continuous wavelet transform.
///
/// 1. Transform of the window extended with zeros to twice its length, L1-normalised, 24 voices
///    per octave; only the scales of the heart-rate band are computed.
/// 2. The ridge is the path through time that maximises the summed log energy minus a penalty
///    on moving between rows (dynamic programming), so it follows one component instead of
///    hopping to whatever is loudest at each instant.
/// 3. The rate is the energy-weighted mean log frequency along the central three quarters of
///    the ridge, each point refined across scale with a parabola.
///
/// Confidence is `concentration × steadiness`: the share of band energy within an eighth of an
/// octave of the ridge (rescaled so that noise maps to 0 and a clean pulse to 1), times
/// `1 − σ(log f) / 0.08` along the ridge.
pub(crate) struct RidgeEstimator {
    window_len: usize,
    band: HrBand,
    plan: Arc<dyn CwtExecutor<f64> + Send + Sync>,
    /// Natural log of the center frequency of every row, Hz, highest first.
    log_frequency: Vec<f64>,
}

impl RidgeEstimator {
    pub(crate) fn new(rate: f64, window_len: usize, band: HrBand) -> Result<Self, StillbeatError> {
        validate_window(rate, window_len)?;
        band.validate(rate)?;
        let wavelet_error = |e: scalet::ScaletError| StillbeatError::Wavelet(e.to_string());
        let wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync> = Arc::new(MorletWavelet::default());
        // One row per voice from the top of the band down to the first row at or just below its
        // bottom, so the transform computes nothing outside the band.
        let scales = Scalet::band_scales_f64(
            wavelet.clone(),
            rate,
            band.min_bpm / 60.0,
            band.max_bpm / 60.0,
            VOICES,
        )
        .map_err(wavelet_error)?;
        if scales.len() < 8 {
            return Err(StillbeatError::Wavelet(format!(
                "only {} wavelet scales fall inside {}–{} bpm",
                scales.len(),
                band.min_bpm,
                band.max_bpm
            )));
        }
        let plan = Scalet::make_cwt_with_scales_f64(
            wavelet,
            window_len,
            &scales,
            CwtScalesOptions {
                l1_norm: true,
                full_cache: true,
                // Without padding the transform is circular: a window rarely holds a whole
                // number of beats, and the jump where its end meets its start smears every row.
                // On synthetic pulses zeros cut the error of the estimate about five times;
                // mirroring the window helps less, because a mirrored pulse changes phase.
                padding: CwtPadding::Zero,
            },
        )
        .map_err(wavelet_error)?;
        let frequencies = plan.frequencies(rate).map_err(wavelet_error)?;
        Ok(Self {
            window_len,
            band,
            plan,
            log_frequency: frequencies.iter().map(|&f| f_log(f)).collect(),
        })
    }
}

impl EstimatorCore for RidgeEstimator {
    fn run(&self, window: &[f64]) -> Result<Option<HrEstimate>, StillbeatError> {
        if window.iter().all(|&v| v == 0.0) {
            return Ok(None);
        }
        let frame = self
            .plan
            .execute(window)
            .map_err(|e| StillbeatError::Wavelet(e.to_string()))?;
        let (width, rows) = (frame.width, frame.height);
        // energy[row × width + t]
        let energy: Vec<f64> = try_collect(
            frame
                .data
                .borrow()
                .iter()
                .map(|c| fmla(c.re, c.re, c.im * c.im)),
        )?;
        let peak = energy.iter().cloned().fold(0f64, f64::max);
        if !(peak > 0.0) {
            return Ok(None);
        }
        let floor = peak * 1e-12;

        // Best path ending at each row, one time step at a time.
        let mut score = try_vec![0f64; rows];
        let mut next = try_vec![0f64; rows];
        let mut from = try_vec![0u16; checked_len(rows, width)?];
        for (r, s) in score.iter_mut().enumerate() {
            *s = f_log(energy[r * width] + floor);
        }
        for t in 1..width {
            for r in 0..rows {
                let lo = r.saturating_sub(MAX_JUMP);
                let hi = (r + MAX_JUMP).min(rows - 1);
                let (mut best, mut best_row) = (f64::NEG_INFINITY, r);
                for (p, &s) in score.iter().enumerate().take(hi + 1).skip(lo) {
                    let jump = p.abs_diff(r) as f64;
                    let v = fmla(-JUMP_COST * jump, jump, s);
                    if v > best {
                        best = v;
                        best_row = p;
                    }
                }
                next[r] = best + f_log(energy[r * width + t] + floor);
                from[r * width + t] = best_row as u16;
            }
            std::mem::swap(&mut score, &mut next);
        }
        let mut row = score
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(r, _)| r)
            .unwrap();
        let mut ridge = try_vec![0usize; width];
        for t in (0..width).rev() {
            ridge[t] = row;
            row = from[row * width + t] as usize;
        }

        let skip = (EDGE * width as f64) as usize;
        let near = (VOICES / 8).max(1);
        let (mut weight, mut mean, mut share) = (0f64, 0f64, 0f64);
        let mut points = try_with_capacity(width - 2 * skip)?;
        for (t, &r) in ridge.iter().enumerate().take(width - skip).skip(skip) {
            let at = |row: usize| energy[row * width + t];
            let offset = if r > 0 && r + 1 < rows {
                parabolic_offset(at(r - 1), at(r), at(r + 1))
            } else {
                0.0
            };
            // Rows are evenly spaced in log frequency.
            let step = if r + 1 < rows {
                self.log_frequency[r + 1] - self.log_frequency[r]
            } else {
                self.log_frequency[r] - self.log_frequency[r - 1]
            };
            let log_f = fmla(offset, step, self.log_frequency[r]);
            let e = at(r);
            weight += e;
            mean = fmla(e, log_f, mean);
            points.push(log_f);

            let column: f64 = (0..rows).map(at).sum();
            let local: f64 = (r.saturating_sub(near)..=(r + near).min(rows - 1))
                .map(at)
                .sum();
            share += local / column.max(floor);
        }
        if !(weight > 0.0) || points.is_empty() {
            return Ok(None);
        }
        mean /= weight;
        share /= points.len() as f64;
        let plain = points.iter().sum::<f64>() / points.len() as f64;
        let wander = (points
            .iter()
            .fold(0f64, |acc, v| fmla(v - plain, v - plain, acc))
            / points.len() as f64)
            .sqrt();
        let bpm = 60.0 * f_exp(mean);
        if !self.band.contains(bpm) {
            return Ok(None);
        }
        // Flat noise puts (2·near + 1) / rows of the energy next to any row.
        let chance = (2 * near + 1) as f64 / rows as f64;
        let concentration = ((share - chance) / (CLEAN_SHARE - chance)).clamp(0.0, 1.0);
        let steadiness = (1.0 - wander / 0.08).clamp(0.0, 1.0);
        Ok(Some(HrEstimate {
            bpm,
            confidence: concentration * steadiness,
        }))
    }

    fn window_len(&self) -> usize {
        self.window_len
    }

    fn method(&self) -> HrMethod {
        HrMethod::Ridge
    }
}
