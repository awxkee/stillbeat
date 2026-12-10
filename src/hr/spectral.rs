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
use crate::err::StillbeatError;
use crate::hr::{EstimatorCore, HrBand, HrEstimate, HrMethod, parabolic_offset, validate_window};
use spectral_density::{DetrendingMethod, ScalingMethod, Welch, WelchWindow, welch_f64};

/// Heart rate from the strongest line of the power spectrum.
///
/// One Hann-windowed periodogram of the whole window (Welch with a single segment), zero-padded
/// to at least eight times the window, peak refined with a parabola. Confidence is the share of
/// the power between the lowest allowed rate and twice the highest that sits within one main
/// lobe of the peak or of its second harmonic, rescaled so that what flat noise would give
/// maps to 0.
pub(crate) struct SpectralEstimator {
    rate: f64,
    window_len: usize,
    band: HrBand,
    nfft: usize,
}

impl SpectralEstimator {
    pub(crate) fn new(rate: f64, window_len: usize, band: HrBand) -> Result<Self, StillbeatError> {
        validate_window(rate, window_len)?;
        band.validate(rate)?;
        Ok(Self {
            rate,
            window_len,
            band,
            nfft: (window_len * 8).next_power_of_two().max(1024),
        })
    }
}

impl EstimatorCore for SpectralEstimator {
    fn run(&self, window: &[f64]) -> Result<Option<HrEstimate>, StillbeatError> {
        if window.iter().all(|&v| v == 0.0) {
            return Ok(None);
        }
        let spectrum = welch_f64(
            &Welch::new(window)
                .fs(self.rate)
                .window(WelchWindow::HannPeriodic)
                .nperseg(self.window_len)
                .noverlap(0)
                .nfft(self.nfft)
                .detrend(DetrendingMethod::Constant)
                .scaling(ScalingMethod::Density),
        )
        .map_err(|e| StillbeatError::Spectral(e.to_string()))?;
        let psd = &spectrum.psd;
        let bin = self.rate / self.nfft as f64;
        let last = psd.len() - 1;
        let low = ((self.band.min_bpm / 60.0 / bin).ceil() as usize).clamp(1, last - 1);
        let high = ((self.band.max_bpm / 60.0 / bin).floor() as usize).clamp(low, last - 1);
        let (peak, &power) = psd[low..=high]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, p)| (i + low, p))
            .unwrap();
        if !(power > 0.0) {
            return Ok(None);
        }
        let offset = parabolic_offset(psd[peak - 1], psd[peak], psd[peak + 1]);
        let frequency = (peak as f64 + offset) * bin;

        // Main lobe of the Hann window: ±2 / T; ±1.5 / T holds nearly all of its power.
        let lobe = (1.5 * self.nfft as f64 / self.window_len as f64).ceil() as usize;
        let total_to = ((2.0 * self.band.max_bpm / 60.0 / bin) as usize + lobe).min(last);
        let total: f64 = psd[low.saturating_sub(lobe).max(1)..=total_to].iter().sum();
        let around = |center: usize| -> f64 {
            if center > total_to {
                return 0.0;
            }
            let from = center.saturating_sub(lobe).max(1);
            let to = (center + lobe).min(total_to);
            psd[from..=to].iter().sum()
        };
        let harmonic = (2.0 * (peak as f64 + offset)).round() as usize;
        let share = (around(peak) + around(harmonic)) / total;
        // Flat noise puts two lobes' worth of the band next to any line and its harmonic, and
        // picking the largest line roughly doubles that.
        let band_bins = (total_to - low.saturating_sub(lobe).max(1) + 1) as f64;
        let chance = (2.0 * 2.0 * (2 * lobe + 1) as f64 / band_bins).min(0.9);
        let confidence = ((share - chance) / (1.0 - chance)).clamp(0.0, 1.0);
        Ok(Some(HrEstimate {
            bpm: 60.0 * frequency,
            confidence,
        }))
    }

    fn window_len(&self) -> usize {
        self.window_len
    }

    fn method(&self) -> HrMethod {
        HrMethod::Spectral
    }
}
