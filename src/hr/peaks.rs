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
use crate::err::StillbeatError;
use crate::hr::{EstimatorCore, HrBand, HrEstimate, HrMethod, parabolic_offset, validate_window};
use crate::mla::{fmla, sum_of_squares};
use spikefit::{FindPeaksOptions, find_peaks};

/// Heart rate from the intervals between pulse peaks.
///
/// 1. Binomial smoothing (5 taps) to take out what is left above the pulse harmonics.
/// 2. Peaks at least one shortest-period apart, at least 0.3 σ high and 0.5 σ prominent, each
///    refined to a fraction of a sample with a parabola.
/// 3. Intervals outside the band, or more than 20 % from the median interval, are dropped.
/// 4. Rate from the mean of the rest. Confidence is `(1 − scatter / 0.2) × coverage`, where
///    `scatter` is the robust relative spread (1.4826 × MAD / median) of all the intervals and
///    coverage is the share of the window the kept ones span. An irregular rhythm therefore
///    reports low confidence even when the peaks are right.
pub(crate) struct PeakEstimator {
    rate: f64,
    window_len: usize,
    band: HrBand,
    distance: usize,
}

impl PeakEstimator {
    pub(crate) fn new(rate: f64, window_len: usize, band: HrBand) -> Result<Self, StillbeatError> {
        validate_window(rate, window_len)?;
        band.validate(rate)?;
        Ok(Self {
            rate,
            window_len,
            band,
            distance: ((rate * 60.0 / band.max_bpm).floor() as usize).max(1),
        })
    }
}

fn smooth(x: &[f64]) -> Vec<f64> {
    const KERNEL: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let n = x.len() as isize;
    (0..n)
        .map(|i| {
            KERNEL.iter().enumerate().fold(0f64, |acc, (k, &w)| {
                fmla(w, x[(i + k as isize - 2).clamp(0, n - 1) as usize], acc)
            })
        })
        .collect()
}

impl EstimatorCore for PeakEstimator {
    fn run(&self, window: &[f64]) -> Result<Option<HrEstimate>, StillbeatError> {
        let x = smooth(window);
        let sigma = (sum_of_squares(&x) / x.len() as f64).sqrt();
        if !(sigma > 0.0) {
            return Ok(None);
        }
        let peaks = find_peaks(
            FindPeaksOptions::new(&x)
                .distance(self.distance)
                .height(0.3 * sigma)
                .prominence(0.5 * sigma),
        )
        .map_err(|e| StillbeatError::Peaks(e.to_string()))?;
        if peaks.len() < 3 {
            return Ok(None);
        }
        let positions: Vec<f64> = peaks
            .iter()
            .map(|&p| {
                if p == 0 || p + 1 >= x.len() {
                    p as f64
                } else {
                    p as f64 + parabolic_offset(x[p - 1], x[p], x[p + 1])
                }
            })
            .collect();
        let (shortest, longest) = (60.0 / self.band.max_bpm, 60.0 / self.band.min_bpm);
        let mut intervals: Vec<f64> = positions
            .windows(2)
            .map(|w| (w[1] - w[0]) / self.rate)
            .filter(|d| (shortest..=longest).contains(d))
            .collect();
        if intervals.len() < 2 {
            return Ok(None);
        }
        let median = median_in_place(&mut intervals.clone());
        // Spread of all the intervals, before the outliers go: trimming to ±20 % would make any
        // sequence look regular.
        let mut deviations: Vec<f64> = intervals.iter().map(|d| (d - median).abs()).collect();
        let scatter = 1.4826 * median_in_place(&mut deviations) / median;
        intervals.retain(|d| (d - median).abs() <= 0.2 * median);
        if intervals.len() < 2 {
            return Ok(None);
        }
        let total: f64 = intervals.iter().sum();
        let mean = total / intervals.len() as f64;
        let regularity = (1.0 - scatter / 0.2).clamp(0.0, 1.0);
        let duration = self.window_len as f64 / self.rate;
        let coverage = (total / (duration - mean).max(mean)).clamp(0.0, 1.0);
        let bpm = 60.0 / mean;
        if !self.band.contains(bpm) {
            return Ok(None);
        }
        Ok(Some(HrEstimate {
            bpm,
            confidence: regularity * coverage,
        }))
    }

    fn window_len(&self) -> usize {
        self.window_len
    }

    fn method(&self) -> HrMethod {
        HrMethod::Peaks
    }
}
