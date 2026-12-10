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
mod kalman;
mod nlms;
mod rls;

use crate::err::{StillbeatError, try_vec};
use crate::frame::ReferenceFrame;
use crate::mla::fmla;
use crate::sample::{StillSample, check_finite};
pub use kalman::KalmanOptions;
use kalman::{KalmanParams, KalmanState};
pub use nlms::NlmsOptions;
use nlms::NlmsParams;
pub use rls::RlsOptions;
use rls::{RlsParams, RlsState};
use std::collections::VecDeque;

/// How a batch run prepares its weights before producing output.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum Warmup {
    /// Start from zero weights, as a streaming run does.
    #[default]
    None,
    /// First adapt over the record from its end to its start, discard that output, then run
    /// forward. The forward pass begins with weights that already fit the start of the record,
    /// so a short recording does not spend its first seconds converging.
    Backward,
}

/// Shape of the adaptive filter shared by every canceller.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct CancellerOptions {
    /// Reference channels.
    pub channels: usize,
    /// Filter taps per channel.
    pub taps: usize,
    /// Taps that look ahead of the primary sample (`0..taps`). The primary at `n` is explained
    /// by reference rows `n + lead` down to `n + lead − taps + 1`, so a reference that lags the
    /// primary by up to `lead` samples is still covered. Streaming output is delayed by `lead`.
    pub lead: usize,
    /// Batch warm-up, ignored by streaming.
    pub warmup: Warmup,
}

impl Default for CancellerOptions {
    fn default() -> Self {
        Self {
            channels: 6,
            // The shape the pipeline uses: 36 weights. Every weight costs pulse power, see
            // the notes on misadjustment in the README.
            taps: 6,
            lead: 1,
            warmup: Warmup::None,
        }
    }
}

/// Output of a batch run.
#[derive(Debug, Clone, PartialEq)]
pub struct Cancelled<T> {
    /// Primary with the artifact estimate removed.
    pub cleaned: Vec<T>,
    /// What was removed: `gate × wᵀx`, computed before the weights were updated with the sample.
    /// After a backward warm-up the weights have nevertheless met every sample once already,
    /// so this is an in-sample fit: of `M` adapting samples and `N` weights, about `N / M` of
    /// whatever is in the primary is removed whether the reference explains it or not.
    pub artifact: Vec<T>,
    /// Final weights, `[channel × taps + tap]`.
    pub weights: Vec<T>,
    /// Samples on which the weights were updated in the forward pass.
    pub adapted: usize,
    /// Times the covariance, or the weights with it, had to be re-initialised (should be zero).
    pub resets: usize,
}

/// Output for one primary sample.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct CancellerStep<T> {
    pub cleaned: T,
    pub artifact: T,
}

/// An adaptive noise canceller with a multi-channel reference.
///
/// The plan is immutable and can be shared between threads; a batch run keeps its state
/// internally, a streaming run keeps it in a [`CancellerState`].
///
/// Step sizes and regularization defaults assume a primary and reference channels of order-one
/// scale, which is what [`Conditioner`](crate::Conditioner) produces.
pub trait Canceller<T: Clone + 'static>: Send + Sync {
    /// Cancels over a whole record with the gate fully open.
    fn execute(
        &self,
        primary: &[T],
        reference: &ReferenceFrame<'_, T>,
    ) -> Result<Cancelled<T>, StillbeatError>;

    /// Cancels over a whole record. `gate[n]` in 0..=1 scales what is removed from `primary[n]`;
    /// the weights adapt only where it is at least 0.5.
    fn execute_gated(
        &self,
        primary: &[T],
        reference: &ReferenceFrame<'_, T>,
        gate: &[T],
    ) -> Result<Cancelled<T>, StillbeatError>;

    /// Fresh state for streaming. Fails only when its buffers cannot be allocated.
    fn make_state(&self) -> Result<CancellerState<T>, StillbeatError>;

    /// Feeds one primary sample with its reference row. Returns the output for the primary
    /// sample given `lead` calls earlier, or `None` during the first `lead` calls.
    fn process(
        &self,
        state: &mut CancellerState<T>,
        primary: T,
        reference: &[T],
        gate: T,
    ) -> Result<Option<CancellerStep<T>>, StillbeatError>;

    /// Outputs for the last `lead` primary samples, with the missing future reference taken as
    /// zero. The state can keep being used afterwards, but those zero rows are now part of the
    /// delay line: for the next `taps` samples the prediction is made from them.
    fn finish(&self, state: &mut CancellerState<T>) -> Vec<CancellerStep<T>>;

    fn options(&self) -> &CancellerOptions;

    /// Number of weights, `channels × taps`.
    fn size(&self) -> usize;
}

#[inline(always)]
pub(crate) fn dot<T: StillSample>(a: &[T], b: &[T]) -> T {
    let mut acc = T::zero();
    for (&a, &b) in a.iter().zip(b.iter()) {
        acc = fmla(a, b, acc);
    }
    acc
}

/// `out = P x` for a `size × size` matrix stored row-major.
#[inline(always)]
pub(crate) fn sym_mul<T: StillSample>(p: &[T], x: &[T], out: &mut [T]) {
    for (dst, row) in out.iter_mut().zip(p.chunks_exact(x.len())) {
        *dst = dot(row, x);
    }
}

/// `P ← (P − π πᵀ · inv) · post` on the upper triangle, mirrored to the lower. Returns the trace.
#[inline(always)]
pub(crate) fn sym_rank_one_downdate<T: StillSample>(p: &mut [T], pi: &[T], inv: T, post: T) -> T {
    let size = pi.len();
    let mut trace = T::zero();
    for i in 0..size {
        let scaled = -(pi[i] * inv);
        for j in i..size {
            let v = fmla(scaled, pi[j], p[i * size + j]) * post;
            p[i * size + j] = v;
            p[j * size + i] = v;
        }
        trace += p[i * size + i];
    }
    trace
}

pub(crate) enum Algorithm<T> {
    Nlms(NlmsParams<T>),
    Rls(RlsParams<T>),
    Kalman(KalmanParams<T>),
}

enum AlgorithmState<T> {
    Nlms,
    Rls(RlsState<T>),
    Kalman(KalmanState<T>),
}

struct Core<T> {
    weights: Vec<T>,
    algorithm: AlgorithmState<T>,
    adapted: usize,
    resets: usize,
}

/// Streaming state of a [`Canceller`]: weights, covariance and delay lines.
pub struct CancellerState<T> {
    core: Core<T>,
    /// Regressor, `[channel × taps + tap]`, tap 0 is the newest reference row.
    line: Vec<T>,
    /// Primary samples (with their gate) waiting for `lead` more reference rows.
    pending: VecDeque<(T, T)>,
    seen: usize,
}

impl<T: Copy> CancellerState<T> {
    /// Current weights, `[channel × taps + tap]`.
    pub fn weights(&self) -> &[T] {
        &self.core.weights
    }

    /// Samples on which the weights were updated so far.
    pub fn adapted(&self) -> usize {
        self.core.adapted
    }

    /// Times the covariance had to be re-initialised.
    pub fn resets(&self) -> usize {
        self.core.resets
    }
}

pub(crate) struct AdaptiveCanceller<T> {
    options: CancellerOptions,
    size: usize,
    algorithm: Algorithm<T>,
}

pub(crate) fn validate_shape(options: &CancellerOptions) -> Result<usize, StillbeatError> {
    if options.channels == 0 {
        return Err(StillbeatError::ZeroChannels);
    }
    if options.taps == 0 {
        return Err(StillbeatError::ZeroTaps);
    }
    if options.lead >= options.taps {
        return Err(StillbeatError::LeadOutOfRange {
            lead: options.lead,
            taps: options.taps,
        });
    }
    options
        .channels
        .checked_mul(options.taps)
        .filter(|&m| m.checked_mul(m).is_some())
        .ok_or(StillbeatError::Allocation(usize::MAX))
}

impl<T: StillSample> AdaptiveCanceller<T> {
    pub(crate) fn nlms(
        options: CancellerOptions,
        nlms: NlmsOptions,
    ) -> Result<Self, StillbeatError> {
        let size = validate_shape(&options)?;
        nlms.validate()?;
        Ok(Self {
            options,
            size,
            algorithm: Algorithm::Nlms(NlmsParams::new(&nlms, size)),
        })
    }

    pub(crate) fn rls(options: CancellerOptions, rls: RlsOptions) -> Result<Self, StillbeatError> {
        let size = validate_shape(&options)?;
        rls.validate()?;
        Ok(Self {
            options,
            size,
            algorithm: Algorithm::Rls(RlsParams::new(&rls, size)),
        })
    }

    pub(crate) fn kalman(
        options: CancellerOptions,
        kalman: KalmanOptions,
    ) -> Result<Self, StillbeatError> {
        let size = validate_shape(&options)?;
        kalman.validate()?;
        Ok(Self {
            options,
            size,
            algorithm: Algorithm::Kalman(KalmanParams::new(&kalman, size)),
        })
    }

    fn make_core(&self) -> Result<Core<T>, StillbeatError> {
        Ok(Core {
            weights: try_vec![T::zero(); self.size],
            algorithm: match &self.algorithm {
                Algorithm::Nlms(_) => AlgorithmState::Nlms,
                Algorithm::Rls(p) => AlgorithmState::Rls(p.make_state(self.size)?),
                Algorithm::Kalman(p) => AlgorithmState::Kalman(p.make_state(self.size)?),
            },
            adapted: 0,
            resets: 0,
        })
    }

    /// One sample: predict the artifact with the weights as they are, then let them adapt.
    #[inline]
    fn step(&self, core: &mut Core<T>, x: &[T], primary: T, gate: T) -> CancellerStep<T> {
        let mut predicted = dot(&core.weights, x);
        if !predicted.is_finite() {
            // The weights are beyond repair: start over and pass this sample through.
            core.weights.iter_mut().for_each(|w| *w = T::zero());
            match (&self.algorithm, &mut core.algorithm) {
                (Algorithm::Rls(p), AlgorithmState::Rls(s)) => p.reset(s),
                (Algorithm::Kalman(p), AlgorithmState::Kalman(s)) => p.reset(s),
                _ => {}
            }
            core.resets += 1;
            predicted = T::zero();
        }
        if gate >= T::from_f64(0.5) {
            let error = primary - predicted;
            let reset = match (&self.algorithm, &mut core.algorithm) {
                (Algorithm::Nlms(p), AlgorithmState::Nlms) => {
                    p.update(&mut core.weights, x, error);
                    false
                }
                (Algorithm::Rls(p), AlgorithmState::Rls(s)) => {
                    p.update(s, &mut core.weights, x, error)
                }
                (Algorithm::Kalman(p), AlgorithmState::Kalman(s)) => {
                    p.update(s, &mut core.weights, x, error)
                }
                _ => unreachable!("state was made by this plan"),
            };
            core.adapted += 1;
            core.resets += reset as usize;
        }
        let artifact = gate * predicted;
        CancellerStep {
            cleaned: primary - artifact,
            artifact,
        }
    }

    /// Regressor of primary sample `n`: reference rows `n + lead − tap`, zero outside the record.
    #[inline]
    fn fill_regressor(&self, reference: &[T], rows: usize, n: usize, x: &mut [T]) {
        let (channels, taps) = (self.options.channels, self.options.taps);
        let newest = n + self.options.lead;
        for (tap, row) in (0..taps).zip((0..=newest).rev()) {
            if row < rows {
                let src = &reference[row * channels..(row + 1) * channels];
                for (c, &v) in src.iter().enumerate() {
                    x[c * taps + tap] = v;
                }
            } else {
                for c in 0..channels {
                    x[c * taps + tap] = T::zero();
                }
            }
        }
        // Rows before the start of the record.
        for tap in (newest + 1).min(taps)..taps {
            for c in 0..channels {
                x[c * taps + tap] = T::zero();
            }
        }
    }

    fn run(
        &self,
        primary: &[T],
        reference: &ReferenceFrame<'_, T>,
        gate: Option<&[T]>,
    ) -> Result<Cancelled<T>, StillbeatError> {
        let n = primary.len();
        if n == 0 {
            return Err(StillbeatError::EmptySignal);
        }
        reference.validate()?;
        if reference.channels != self.options.channels {
            return Err(StillbeatError::ChannelsMismatch {
                expected: self.options.channels,
                got: reference.channels,
            });
        }
        if reference.rows() != n {
            return Err(StillbeatError::ReferenceLengthMismatch {
                expected: n,
                got: reference.rows(),
            });
        }
        check_finite(primary, "primary")?;
        check_finite(&reference.data, "reference")?;
        if let Some(gate) = gate {
            if gate.len() != n {
                return Err(StillbeatError::GateLengthMismatch {
                    expected: n,
                    got: gate.len(),
                });
            }
            check_finite(gate, "gate")?;
        }
        let gate_at = |i: usize| match gate {
            Some(g) => g[i].max(T::zero()).min(T::one()),
            None => T::one(),
        };

        let mut core = self.make_core()?;
        let mut x = try_vec![T::zero(); self.size];
        if self.options.warmup == Warmup::Backward {
            for i in (0..n).rev() {
                self.fill_regressor(&reference.data, n, i, &mut x);
                self.step(&mut core, &x, primary[i], gate_at(i));
            }
            core.adapted = 0;
        }
        let mut cleaned = try_vec![T::zero(); n];
        let mut artifact = try_vec![T::zero(); n];
        for i in 0..n {
            self.fill_regressor(&reference.data, n, i, &mut x);
            let out = self.step(&mut core, &x, primary[i], gate_at(i));
            cleaned[i] = out.cleaned;
            artifact[i] = out.artifact;
        }
        Ok(Cancelled {
            cleaned,
            artifact,
            weights: core.weights,
            adapted: core.adapted,
            resets: core.resets,
        })
    }

    fn push_row(&self, line: &mut [T], row: impl Fn(usize) -> T) {
        let taps = self.options.taps;
        for (c, block) in line.chunks_exact_mut(taps).enumerate() {
            block.copy_within(0..taps - 1, 1);
            block[0] = row(c);
        }
    }
}

impl<T: StillSample> Canceller<T> for AdaptiveCanceller<T> {
    fn execute(
        &self,
        primary: &[T],
        reference: &ReferenceFrame<'_, T>,
    ) -> Result<Cancelled<T>, StillbeatError> {
        self.run(primary, reference, None)
    }

    fn execute_gated(
        &self,
        primary: &[T],
        reference: &ReferenceFrame<'_, T>,
        gate: &[T],
    ) -> Result<Cancelled<T>, StillbeatError> {
        self.run(primary, reference, Some(gate))
    }

    fn make_state(&self) -> Result<CancellerState<T>, StillbeatError> {
        Ok(CancellerState {
            core: self.make_core()?,
            line: try_vec![T::zero(); self.size],
            pending: VecDeque::with_capacity(self.options.lead + 1),
            seen: 0,
        })
    }

    fn process(
        &self,
        state: &mut CancellerState<T>,
        primary: T,
        reference: &[T],
        gate: T,
    ) -> Result<Option<CancellerStep<T>>, StillbeatError> {
        if reference.len() != self.options.channels {
            return Err(StillbeatError::ChannelsMismatch {
                expected: self.options.channels,
                got: reference.len(),
            });
        }
        if state.line.len() != self.size {
            return Err(StillbeatError::InvalidParameter {
                param: "state",
                detail: "state was made by a canceller of a different shape".to_string(),
            });
        }
        let index = state.seen;
        if !primary.is_finite() {
            return Err(StillbeatError::NonFinite {
                what: "primary",
                index,
            });
        }
        if !gate.is_finite() {
            return Err(StillbeatError::NonFinite {
                what: "gate",
                index,
            });
        }
        if reference.iter().any(|v| !v.is_finite()) {
            return Err(StillbeatError::NonFinite {
                what: "reference",
                index,
            });
        }
        state.seen += 1;
        self.push_row(&mut state.line, |c| reference[c]);
        state
            .pending
            .push_back((primary, gate.max(T::zero()).min(T::one())));
        if state.pending.len() <= self.options.lead {
            return Ok(None);
        }
        let (primary, gate) = state.pending.pop_front().unwrap();
        Ok(Some(self.step(&mut state.core, &state.line, primary, gate)))
    }

    fn finish(&self, state: &mut CancellerState<T>) -> Vec<CancellerStep<T>> {
        let mut out = Vec::with_capacity(state.pending.len());
        while let Some((primary, gate)) = state.pending.pop_front() {
            self.push_row(&mut state.line, |_| T::zero());
            out.push(self.step(&mut state.core, &state.line, primary, gate));
        }
        out
    }

    fn options(&self) -> &CancellerOptions {
        &self.options
    }

    fn size(&self) -> usize {
        self.size
    }
}
