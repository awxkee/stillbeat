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
mod cepstral;
mod peaks;
mod ridge;
mod spectral;
mod tracker;

use crate::err::{StillbeatError, invalid, try_collect};
use crate::mla::fmla;
use crate::sample::StillSample;
pub(crate) use cepstral::CepstralEstimator;
pub(crate) use peaks::PeakEstimator;
pub(crate) use ridge::RidgeEstimator;
pub(crate) use spectral::SpectralEstimator;
use std::marker::PhantomData;
pub(crate) use tracker::DefaultTracker;
pub use tracker::{HrMethods, HrTrack, HrTracker, TrackerOptions};

/// One heart-rate estimate from one window.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct HrEstimate {
    /// Beats per minute.
    pub bpm: f64,
    /// 0 (worthless) to 1 (as good as this estimator gets). The fusion turns it into a
    /// measurement variance; it is not a probability.
    pub confidence: f64,
}

/// How an estimate was obtained.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum HrMethod {
    /// Intervals between pulse peaks.
    Peaks,
    /// Strongest line of the power spectrum.
    Spectral,
    /// Strongest quefrency of the real cepstrum.
    Cepstral,
    /// Ridge of the Morlet wavelet transform.
    Ridge,
}

impl HrMethod {
    /// All methods, in the order used by every per-method array in this crate.
    pub const ALL: [HrMethod; 4] = [
        HrMethod::Peaks,
        HrMethod::Spectral,
        HrMethod::Cepstral,
        HrMethod::Ridge,
    ];

    /// Position in [`HrMethod::ALL`].
    pub fn index(self) -> usize {
        match self {
            HrMethod::Peaks => 0,
            HrMethod::Spectral => 1,
            HrMethod::Cepstral => 2,
            HrMethod::Ridge => 3,
        }
    }
}

/// Heart rates an estimator is allowed to report.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct HrBand {
    pub min_bpm: f64,
    pub max_bpm: f64,
}

impl Default for HrBand {
    fn default() -> Self {
        Self {
            min_bpm: 40.0,
            max_bpm: 210.0,
        }
    }
}

impl HrBand {
    pub(crate) fn validate(&self, rate: f64) -> Result<(), StillbeatError> {
        if !(self.min_bpm > 0.0 && self.max_bpm > self.min_bpm && self.max_bpm.is_finite()) {
            return Err(invalid("band", "need 0 < min_bpm < max_bpm"));
        }
        if self.max_bpm / 60.0 >= rate / 2.0 {
            return Err(invalid(
                "band",
                format!(
                    "max_bpm {} is not below the Nyquist rate of {} Hz sampling",
                    self.max_bpm, rate
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn contains(&self, bpm: f64) -> bool {
        bpm >= self.min_bpm && bpm <= self.max_bpm
    }
}

/// Heart rate from one fixed-length window of a band-limited pulse signal.
///
/// The plan is immutable and can be shared between threads. Estimators compute in `f64`
/// whatever the sample type.
pub trait HrEstimator<T>: Send + Sync {
    /// `Ok(None)` when the window carries nothing this method can use (flat signal, no peaks).
    fn estimate(&self, window: &[T]) -> Result<Option<HrEstimate>, StillbeatError>;

    /// Samples per window.
    fn window_len(&self) -> usize;

    fn method(&self) -> HrMethod;
}

/// An estimator working on `f64`.
pub(crate) trait EstimatorCore: Send + Sync {
    fn run(&self, window: &[f64]) -> Result<Option<HrEstimate>, StillbeatError>;
    fn window_len(&self) -> usize;
    fn method(&self) -> HrMethod;
}

pub(crate) struct Typed<C, T> {
    pub(crate) core: C,
    pub(crate) _phantom: PhantomData<T>,
}

impl<C, T> Typed<C, T> {
    pub(crate) fn new(core: C) -> Self {
        Self {
            core,
            _phantom: PhantomData,
        }
    }
}

impl<C: EstimatorCore, T: StillSample> HrEstimator<T> for Typed<C, T> {
    fn estimate(&self, window: &[T]) -> Result<Option<HrEstimate>, StillbeatError> {
        let window = to_f64_window(window, self.core.window_len())?;
        self.core.run(&window)
    }

    fn window_len(&self) -> usize {
        self.core.window_len()
    }

    fn method(&self) -> HrMethod {
        self.core.method()
    }
}

/// The window in `f64` with its mean removed, after checking length and finiteness.
pub(crate) fn to_f64_window<T: StillSample>(
    window: &[T],
    expected: usize,
) -> Result<Vec<f64>, StillbeatError> {
    if window.len() < expected {
        return Err(StillbeatError::SignalTooShort {
            len: window.len(),
            required: expected,
        });
    }
    if window.len() > expected {
        return Err(invalid(
            "window",
            format!(
                "the estimator was made for windows of {expected} samples, got {}",
                window.len()
            ),
        ));
    }
    crate::sample::check_finite(window, "window")?;
    let mut out: Vec<f64> = try_collect(window.iter().map(|v| v.as_()))?;
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    out.iter_mut().for_each(|v| *v -= mean);
    Ok(out)
}

pub(crate) fn validate_window(rate: f64, window_len: usize) -> Result<(), StillbeatError> {
    if !(rate.is_finite() && rate > 0.0) {
        return Err(invalid("rate", "must be positive and finite"));
    }
    // Below two seconds no estimator has two beats to work with at any rate worth reporting.
    // Slow rates need more: two beats at 40 bpm take three seconds.
    let required = (2.0 * rate).ceil() as usize;
    if window_len < required {
        return Err(StillbeatError::SignalTooShort {
            len: window_len,
            required,
        });
    }
    Ok(())
}

/// Offset of the vertex of the parabola through three equally spaced values, in samples from
/// the middle one, clamped to half a sample.
#[inline]
pub(crate) fn parabolic_offset(a: f64, b: f64, c: f64) -> f64 {
    let denom = fmla(-2.0, b, a + c);
    if denom < 0.0 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}
