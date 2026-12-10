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
use crate::err::{StillbeatError, checked_len, try_vec};
use crate::hr::{EstimatorCore, HrBand, HrEstimate, HrMethod, parabolic_offset, validate_window};
use crate::mla::sum_of_squares;
use pxfm::f_cospi;
use quefrency::{Cepstrum, make_cepstrum_f64};

/// Heart rate from the real cepstrum.
///
/// A pulse is a harmonic series, so the log spectrum is periodic in frequency with period equal
/// to the heart rate, and its inverse transform peaks at the beat period. The window is tapered
/// (Hann), zero-padded four times and transformed; the largest value at a quefrency inside the
/// band gives the period, refined with a parabola.
///
/// It needs at least the second harmonic above the noise, so it wants a signal that still has
/// its content up to about 8 Hz, and it gets weaker as the heart rate rises (fewer harmonics
/// under the band edge, coarser quefrency steps). Confidence is how far the peak stands above
/// the median of the search range, in robust standard deviations, mapped from 3…9 to 0…1.
pub(crate) struct CepstralEstimator {
    rate: f64,
    window_len: usize,
    band: HrBand,
    nfft: usize,
    taper: Vec<f64>,
    plan: Cepstrum<f64>,
}

impl CepstralEstimator {
    pub(crate) fn new(rate: f64, window_len: usize, band: HrBand) -> Result<Self, StillbeatError> {
        validate_window(rate, window_len)?;
        band.validate(rate)?;
        let nfft = checked_len(window_len, 4)?
            .checked_next_power_of_two()
            .ok_or(StillbeatError::Allocation(usize::MAX))?;
        let plan =
            make_cepstrum_f64(nfft, true).map_err(|e| StillbeatError::Cepstrum(e.to_string()))?;
        let taper = (0..window_len)
            .map(|i| 0.5 - 0.5 * f_cospi(2.0 * i as f64 / window_len as f64))
            .collect();
        Ok(Self {
            rate,
            window_len,
            band,
            nfft,
            taper,
            plan,
        })
    }
}

impl EstimatorCore for CepstralEstimator {
    fn run(&self, window: &[f64]) -> Result<Option<HrEstimate>, StillbeatError> {
        let sigma = (sum_of_squares(window) / window.len() as f64).sqrt();
        if !(sigma > 0.0) {
            return Ok(None);
        }
        // Unit variance, so the fixed floor inside the log sits at the same relative level
        // whatever the gain of the camera.
        let mut padded = try_vec![0f64; self.nfft];
        for ((dst, v), w) in padded.iter_mut().zip(window).zip(&self.taper) {
            *dst = v * w / sigma;
        }
        let mut cepstrum = try_vec![0f64; self.nfft];
        self.plan
            .execute_into(&padded, &mut cepstrum)
            .map_err(|e| StillbeatError::Cepstrum(e.to_string()))?;

        let low = ((self.rate * 60.0 / self.band.max_bpm).ceil() as usize).max(2);
        let high = ((self.rate * 60.0 / self.band.min_bpm).floor() as usize).min(self.nfft / 2 - 2);
        if high <= low + 2 {
            return Ok(None);
        }
        let range = &cepstrum[low..=high];
        let (peak, &value) = range
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, v)| (i + low, v))
            .unwrap();
        let mut scratch = range.to_vec();
        let median = median_in_place(&mut scratch);
        scratch.iter_mut().for_each(|v| *v = (*v - median).abs());
        let spread = 1.4826 * median_in_place(&mut scratch);
        if !(spread > 0.0) {
            return Ok(None);
        }
        let score = (value - median) / spread;
        let offset = parabolic_offset(cepstrum[peak - 1], cepstrum[peak], cepstrum[peak + 1]);
        let bpm = 60.0 * self.rate / (peak as f64 + offset);
        if !self.band.contains(bpm) {
            return Ok(None);
        }
        Ok(Some(HrEstimate {
            bpm,
            confidence: ((score - 3.0) / 6.0).clamp(0.0, 1.0),
        }))
    }

    fn window_len(&self) -> usize {
        self.window_len
    }

    fn method(&self) -> HrMethod {
        HrMethod::Cepstral
    }
}
