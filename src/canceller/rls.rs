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

/// Options of the recursive least-squares canceller with exponential forgetting.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct RlsOptions {
    /// Forgetting factor `λ`, in [0.9, 1). The memory is about `1 / (1 − λ)` samples; use
    /// [`RlsOptions::with_memory`] to set it in seconds.
    pub forgetting: f64,
    /// Regularisation `δ`: the inverse correlation matrix starts at `I / δ`. It acts like `δ`
    /// earlier samples of unit-power reference with nothing to cancel. Much below one, the
    /// first samples of a run set the weights outright and the output is worse than the input
    /// until enough samples have been seen. It is in units of the reference's power: for a
    /// reference that was not scaled to unit power (the conditioner does that), scale `δ` by
    /// that power.
    pub delta: f64,
    /// Ceiling on the mean diagonal of the inverse correlation matrix, which without
    /// excitation grows by `1 / λ` every step. The ceiling in force is the larger of this and
    /// `1 / δ`. It has to stay well above `1 / (memory × reference power)`, where the matrix
    /// settles while the reference is active, or it holds the adaptation back for good.
    pub max_variance: f64,
}

impl Default for RlsOptions {
    fn default() -> Self {
        // About 20 s at 30 Hz. The error the adaptation itself adds is about
        // `weights / (2 × memory in samples)` of the pulse power, so a memory much shorter than
        // ten samples per weight costs more than a drifting coupling does.
        Self {
            forgetting: 1.0 - 1.0 / 600.0,
            delta: 10.0,
            max_variance: 100.0,
        }
    }
}

impl RlsOptions {
    /// Forgetting factor for a memory of `seconds` at `rate` Hz: `λ = 1 − 1 / (rate × seconds)`,
    /// clamped to [0.9, 1 − 1e-6].
    pub fn with_memory(rate: f64, seconds: f64) -> Self {
        Self {
            forgetting: (1.0 - 1.0 / (rate * seconds)).clamp(0.9, 1.0 - 1e-6),
            ..Default::default()
        }
    }

    pub(crate) fn validate(&self) -> Result<(), StillbeatError> {
        if !(self.forgetting >= 0.9 && self.forgetting < 1.0) {
            return Err(invalid("forgetting", "must be inside [0.9, 1)"));
        }
        if !(self.delta > 0.0 && self.delta.is_finite()) {
            return Err(invalid("delta", "must be positive and finite"));
        }
        if !(self.max_variance > 0.0 && self.max_variance.is_finite()) {
            return Err(invalid("max_variance", "must be positive and finite"));
        }
        Ok(())
    }
}

pub(crate) struct RlsParams<T> {
    lambda: T,
    inv_lambda: T,
    initial: T,
    trace_max: T,
}

pub(crate) struct RlsState<T> {
    /// Inverse correlation matrix, `size × size`, kept exactly symmetric.
    p: Vec<T>,
    /// `P x` of the current step.
    pi: Vec<T>,
}

impl<T: StillSample> RlsParams<T> {
    pub(crate) fn new(options: &RlsOptions, size: usize) -> Self {
        Self {
            lambda: T::from_f64(options.forgetting),
            inv_lambda: T::from_f64(1.0 / options.forgetting),
            initial: T::from_f64(1.0 / options.delta),
            trace_max: T::from_f64(size as f64 * options.max_variance.max(1.0 / options.delta)),
        }
    }

    pub(crate) fn make_state(&self, size: usize) -> Result<RlsState<T>, StillbeatError> {
        let mut state = RlsState {
            p: try_vec![T::zero(); checked_len(size, size)?],
            pi: try_vec![T::zero(); size],
        };
        self.reset(&mut state);
        Ok(state)
    }

    pub(crate) fn reset(&self, state: &mut RlsState<T>) {
        let size = state.pi.len();
        state.p.iter_mut().for_each(|v| *v = T::zero());
        for i in 0..size {
            state.p[i * size + i] = self.initial;
        }
    }

    /// One update with the a priori `error`. Returns `true` when the covariance had to be reset.
    ///
    /// ```text
    /// π = P x        γ = λ + xᵀπ
    /// w ← w + π e / γ
    /// P ← (P − π πᵀ / γ) / λ        upper triangle computed, lower mirrored
    /// ```
    ///
    /// The conventional recursion loses the symmetry of `P` to round-off and then diverges;
    /// writing the rank-one term as `π πᵀ / γ` and mirroring keeps `P` symmetric exactly. With
    /// little excitation `P` grows by `1 / λ` every step, so its trace is capped.
    #[inline]
    pub(crate) fn update(
        &self,
        state: &mut RlsState<T>,
        weights: &mut [T],
        x: &[T],
        error: T,
    ) -> bool {
        let size = x.len();
        sym_mul(&state.p, x, &mut state.pi);
        let gamma = self.lambda + dot(x, &state.pi);
        if !(gamma.is_finite() && gamma > T::zero()) {
            self.reset(state);
            return true;
        }
        let inv_gamma = T::one() / gamma;
        let gain = error * inv_gamma;
        for (w, &pi) in weights.iter_mut().zip(state.pi.iter()) {
            *w = fmla(gain, pi, *w);
        }
        let trace = sym_rank_one_downdate(&mut state.p, &state.pi, inv_gamma, self.inv_lambda);
        if !(trace.is_finite() && trace > T::zero()) {
            self.reset(state);
            return true;
        }
        if trace > self.trace_max {
            let shrink = self.trace_max / trace;
            state.p.iter_mut().for_each(|v| *v *= shrink);
        }
        debug_assert_eq!(state.p.len(), size * size);
        false
    }
}
