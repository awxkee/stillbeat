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
use crate::canceller::dot;
use crate::err::{StillbeatError, invalid};
use crate::mla::fmla;
use crate::sample::StillSample;

/// Options of the normalized least-mean-squares canceler.
///
/// `w ← (1 − μ·leak)·w + μ·e·x / (ε + xᵀx)`
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct NlmsOptions {
    /// Step size `μ`, in (0, 2). Smaller is slower and steadier.
    pub step: f64,
    /// Regularisation relative to the regressor size: `ε = regularization × channels × taps`.
    /// With unit-scale reference channels this keeps the step bounded while the phone is still.
    pub regularization: f64,
    /// Weight leakage per unit step, 0 to switch it off.
    pub leak: f64,
}

impl Default for NlmsOptions {
    fn default() -> Self {
        Self {
            step: 0.05,
            regularization: 1e-2,
            leak: 0.0,
        }
    }
}

impl NlmsOptions {
    pub(crate) fn validate(&self) -> Result<(), StillbeatError> {
        if !(self.step > 0.0 && self.step < 2.0) {
            return Err(invalid("step", "must be inside (0, 2)"));
        }
        if !(self.regularization > 0.0 && self.regularization.is_finite()) {
            return Err(invalid("regularization", "must be positive and finite"));
        }
        if !(self.leak >= 0.0 && self.leak * self.step < 1.0) {
            return Err(invalid("leak", "must be non-negative with leak × step < 1"));
        }
        Ok(())
    }
}

pub(crate) struct NlmsParams<T> {
    step: T,
    epsilon: T,
    keep: T,
}

impl<T: StillSample> NlmsParams<T> {
    pub(crate) fn new(options: &NlmsOptions, size: usize) -> Self {
        Self {
            step: T::from_f64(options.step),
            epsilon: T::from_f64(options.regularization * size as f64),
            keep: T::from_f64(1.0 - options.step * options.leak),
        }
    }

    #[inline]
    pub(crate) fn update(&self, weights: &mut [T], x: &[T], error: T) {
        let gain = self.step * error / (self.epsilon + dot(x, x));
        if self.keep == T::one() {
            for (w, &x) in weights.iter_mut().zip(x.iter()) {
                *w = fmla(gain, x, *w);
            }
        } else {
            for (w, &x) in weights.iter_mut().zip(x.iter()) {
                *w = fmla(gain, x, *w * self.keep);
            }
        }
    }
}
