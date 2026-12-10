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
use crate::canceller::{dot, sym_mul, sym_rank_one_downdate};
use crate::err::{StillbeatError, checked_len, invalid, try_vec};
use crate::mla::fmla;
use crate::sample::StillSample;

/// Options of the Kalman canceller.
///
/// The filter weights are the state and follow a random walk; the primary sample is the
/// measurement:
///
/// ```text
/// w[n] = w[n−1] + q[n]          q ~ N(0, process_noise · I)
/// d[n] = x[n]ᵀ w[n] + r[n]      r ~ N(0, R)
/// ```
///
/// `r` is everything in the primary that the reference cannot explain, which is the pulse itself
/// plus sensor noise. With the primary scaled to unit robust variance (as
/// [`Conditioner`](crate::Conditioner) does) `R` is near one.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct KalmanOptions {
    /// Variance added to every weight per sample. Larger follows a changing coupling faster and
    /// passes more of the pulse into the weights.
    pub process_noise: f64,
    /// Measurement variance `R`, or its starting value when `noise_window` is not zero.
    pub measurement_noise: f64,
    /// Samples over which `R` is re-estimated from the a posteriori residual
    /// (`R ← (1 − 1/window)·R + (ε² + xᵀP⁺x)/window`). Zero keeps `R` fixed.
    pub noise_window: usize,
    /// Lower bound of the estimated `R`.
    pub noise_floor: f64,
    /// Starting variance of every weight. It is in units of the primary's power over the
    /// reference's: for signals that were not scaled to unit power, scale it accordingly.
    pub initial_variance: f64,
    /// Ceiling on the mean variance of the weights, which without excitation grows by
    /// `process_noise` every step. The ceiling in force is the larger of this and
    /// `initial_variance`.
    pub max_variance: f64,
}

impl Default for KalmanOptions {
    fn default() -> Self {
        Self {
            process_noise: 2e-6,
            measurement_noise: 1.0,
            noise_window: 0,
            noise_floor: 1e-3,
            initial_variance: 0.1,
            max_variance: 100.0,
        }
    }
}

impl KalmanOptions {
    pub(crate) fn validate(&self) -> Result<(), StillbeatError> {
        if !(self.process_noise >= 0.0 && self.process_noise.is_finite()) {
            return Err(invalid("process_noise", "must be non-negative and finite"));
        }
        if !(self.measurement_noise > 0.0 && self.measurement_noise.is_finite()) {
            return Err(invalid("measurement_noise", "must be positive and finite"));
        }
        if !(self.noise_floor > 0.0 && self.noise_floor.is_finite()) {
            return Err(invalid("noise_floor", "must be positive and finite"));
        }
        if !(self.initial_variance > 0.0 && self.initial_variance.is_finite()) {
            return Err(invalid("initial_variance", "must be positive and finite"));
        }
        if !(self.max_variance > 0.0 && self.max_variance.is_finite()) {
            return Err(invalid("max_variance", "must be positive and finite"));
        }
        Ok(())
    }
}

pub(crate) struct KalmanParams<T> {
    q: T,
    r0: T,
    r_floor: T,
    r_alpha: T,
    initial: T,
    trace_max: T,
}

pub(crate) struct KalmanState<T> {
    /// Weight covariance, `size × size`, kept exactly symmetric.
    p: Vec<T>,
    /// `P x` of the current step.
    pi: Vec<T>,
    r: T,
}

impl<T: StillSample> KalmanParams<T> {
    pub(crate) fn new(options: &KalmanOptions, size: usize) -> Self {
        Self {
            q: T::from_f64(options.process_noise),
            r0: T::from_f64(options.measurement_noise),
            r_floor: T::from_f64(options.noise_floor),
            r_alpha: if options.noise_window == 0 {
                T::zero()
            } else {
                T::from_f64(1.0 / options.noise_window as f64)
            },
            initial: T::from_f64(options.initial_variance),
            trace_max: T::from_f64(
                size as f64 * options.max_variance.max(options.initial_variance),
            ),
        }
    }

    pub(crate) fn make_state(&self, size: usize) -> Result<KalmanState<T>, StillbeatError> {
        let mut state = KalmanState {
            p: try_vec![T::zero(); checked_len(size, size)?],
            pi: try_vec![T::zero(); size],
            r: self.r0,
        };
        self.reset(&mut state);
        Ok(state)
    }

    pub(crate) fn reset(&self, state: &mut KalmanState<T>) {
        let size = state.pi.len();
        state.p.iter_mut().for_each(|v| *v = T::zero());
        for i in 0..size {
            state.p[i * size + i] = self.initial;
        }
    }

    /// One predict + update with the a priori `error`. Returns `true` when the covariance had to
    /// be reset.
    ///
    /// ```text
    /// P ← P + qI
    /// π = P x        S = xᵀπ + R
    /// w ← w + π e / S
    /// P ← P − π πᵀ / S
    /// ```
    ///
    /// The covariance update is the Joseph form evaluated at the optimal gain, which collapses
    /// to a symmetric rank-one downdate; it is computed on the upper triangle and mirrored. `q`
    /// on the diagonal every step keeps `P` positive definite, and without excitation `P` grows
    /// linearly (not exponentially, as in RLS) up to the trace cap.
    #[inline]
    pub(crate) fn update(
        &self,
        state: &mut KalmanState<T>,
        weights: &mut [T],
        x: &[T],
        error: T,
    ) -> bool {
        let size = x.len();
        if self.q > T::zero() {
            for i in 0..size {
                state.p[i * size + i] += self.q;
            }
        }
        sym_mul(&state.p, x, &mut state.pi);
        let explained = dot(x, &state.pi);
        let s = explained + state.r;
        if !(s.is_finite() && s > T::zero()) {
            self.reset(state);
            return true;
        }
        let inv_s = T::one() / s;
        let gain = error * inv_s;
        for (w, &pi) in weights.iter_mut().zip(state.pi.iter()) {
            *w = fmla(gain, pi, *w);
        }
        let trace = sym_rank_one_downdate(&mut state.p, &state.pi, inv_s, T::one());
        if !(trace.is_finite() && trace > T::zero()) {
            self.reset(state);
            return true;
        }
        if trace > self.trace_max {
            let shrink = self.trace_max / trace;
            state.p.iter_mut().for_each(|v| *v *= shrink);
        }
        if self.r_alpha > T::zero() {
            // A posteriori residual ε = e·R/S and xᵀP⁺x = xᵀπ·R/S.
            let ratio = state.r * inv_s;
            let residual = error * ratio;
            let innovation = fmla(residual, residual, explained * ratio);
            state.r = fmla(self.r_alpha, innovation - state.r, state.r).max(self.r_floor);
        }
        false
    }
}
