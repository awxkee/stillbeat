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
//! Motion-artifact cancellation for camera PPG with the phone's IMU as a noise reference, fused
//! heart-rate tracking, and a per-second motion-quality report.
//!
//! The pieces, in the order a recording goes through them:
//!
//! 1. [`Aligner`] puts the PPG and the accelerometer / gyroscope streams, each with its own
//!    timestamps and rate, on one uniform grid.
//! 2. [`Conditioner`] band-limits and scales them and derives a motion gate from the reference.
//! 3. A [`Canceller`] (NLMS, RLS or Kalman) removes what the reference explains.
//! 4. An [`HrTracker`] fuses peak, spectral, cepstral and wavelet-ridge heart-rate estimates.
//! 5. A [`MotionReporter`] says which seconds had motion and which of them were recovered.
//!
//! [`MotionPipeline`] runs all five.
#![allow(clippy::too_many_arguments)]
// `!(x > 0.0)` is written that way on purpose throughout: it is also true for NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod align;
mod canceller;
mod condition;
mod err;
mod frame;
mod hr;
mod mla;
mod pipeline;
mod quality;
mod resample;
mod sample;
pub mod synthetic;

pub use align::{
    AlignOptions, Aligned, Aligner, Gap, LagEstimate, ReferenceKind, TimedStream,
    uniform_timestamps,
};
pub use canceller::{
    Cancelled, Canceller, CancellerOptions, CancellerState, CancellerStep, KalmanOptions,
    NlmsOptions, RlsOptions, Warmup,
};
pub use condition::{ConditionOptions, Conditioned, Conditioner};
pub use err::StillbeatError;
pub use frame::ReferenceFrame;
pub use hr::{
    HrBand, HrEstimate, HrEstimator, HrMethod, HrMethods, HrTrack, HrTracker, TrackerOptions,
};
pub use pipeline::{CancellerKind, MotionPipeline, PipelineOptions, PipelineOutput};
pub use quality::{MotionReport, MotionReporter, ReportOptions, SecondQuality, SecondState};
pub use resample::Resampling;
pub use sample::StillSample;

use align::DefaultAligner;
use canceller::AdaptiveCanceller;
use condition::DefaultConditioner;
use hr::{
    CepstralEstimator, DefaultTracker, PeakEstimator, RidgeEstimator, SpectralEstimator, Typed,
};
use pipeline::DefaultPipeline;
use quality::DefaultReporter;
use std::sync::Arc;

/// Entry point: factory functions for every plan in the crate.
pub struct Stillbeat {}

impl Stillbeat {
    /// Aligner for `f32` samples.
    pub fn make_aligner_f32(
        options: AlignOptions,
    ) -> Result<Arc<dyn Aligner<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultAligner::<f32>::new(options)?))
    }

    /// Aligner for `f64` samples.
    pub fn make_aligner_f64(
        options: AlignOptions,
    ) -> Result<Arc<dyn Aligner<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultAligner::<f64>::new(options)?))
    }

    /// Conditioner for `f32` signals sampled at `rate` Hz.
    pub fn make_conditioner_f32(
        rate: f64,
        options: ConditionOptions,
    ) -> Result<Arc<dyn Conditioner<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultConditioner::<f32>::new(rate, options)?))
    }

    /// Conditioner for `f64` signals sampled at `rate` Hz.
    pub fn make_conditioner_f64(
        rate: f64,
        options: ConditionOptions,
    ) -> Result<Arc<dyn Conditioner<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultConditioner::<f64>::new(rate, options)?))
    }

    /// Normalised LMS canceller, `f32`.
    pub fn make_nlms_f32(
        options: CancellerOptions,
        nlms: NlmsOptions,
    ) -> Result<Arc<dyn Canceller<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f32>::nlms(options, nlms)?))
    }

    /// Normalised LMS canceller, `f64`.
    pub fn make_nlms_f64(
        options: CancellerOptions,
        nlms: NlmsOptions,
    ) -> Result<Arc<dyn Canceller<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f64>::nlms(options, nlms)?))
    }

    /// Recursive least-squares canceller, `f32`.
    pub fn make_rls_f32(
        options: CancellerOptions,
        rls: RlsOptions,
    ) -> Result<Arc<dyn Canceller<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f32>::rls(options, rls)?))
    }

    /// Recursive least-squares canceller, `f64`.
    pub fn make_rls_f64(
        options: CancellerOptions,
        rls: RlsOptions,
    ) -> Result<Arc<dyn Canceller<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f64>::rls(options, rls)?))
    }

    /// Kalman canceller, `f32`.
    pub fn make_kalman_f32(
        options: CancellerOptions,
        kalman: KalmanOptions,
    ) -> Result<Arc<dyn Canceller<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f32>::kalman(options, kalman)?))
    }

    /// Kalman canceller, `f64`.
    pub fn make_kalman_f64(
        options: CancellerOptions,
        kalman: KalmanOptions,
    ) -> Result<Arc<dyn Canceller<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(AdaptiveCanceller::<f64>::kalman(options, kalman)?))
    }

    /// Heart-rate tracker for `f32` signals sampled at `rate` Hz.
    pub fn make_hr_tracker_f32(
        rate: f64,
        options: TrackerOptions,
    ) -> Result<Arc<dyn HrTracker<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultTracker::<f32>::new(rate, options)?))
    }

    /// Heart-rate tracker for `f64` signals sampled at `rate` Hz.
    pub fn make_hr_tracker_f64(
        rate: f64,
        options: TrackerOptions,
    ) -> Result<Arc<dyn HrTracker<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultTracker::<f64>::new(rate, options)?))
    }

    /// Motion-quality reporter for `f32` signals sampled at `rate` Hz.
    pub fn make_motion_reporter_f32(
        rate: f64,
        options: ReportOptions,
    ) -> Result<Arc<dyn MotionReporter<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultReporter::<f32>::new(rate, options)?))
    }

    /// Motion-quality reporter for `f64` signals sampled at `rate` Hz.
    pub fn make_motion_reporter_f64(
        rate: f64,
        options: ReportOptions,
    ) -> Result<Arc<dyn MotionReporter<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultReporter::<f64>::new(rate, options)?))
    }

    /// The whole chain (align, condition, cancel, track, report) for `f32` samples.
    pub fn make_pipeline_f32(
        options: PipelineOptions,
    ) -> Result<Arc<dyn MotionPipeline<f32> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultPipeline::<f32>::new(options)?))
    }

    /// The whole chain (align, condition, cancel, track, report) for `f64` samples.
    pub fn make_pipeline_f64(
        options: PipelineOptions,
    ) -> Result<Arc<dyn MotionPipeline<f64> + Send + Sync>, StillbeatError> {
        Ok(Arc::new(DefaultPipeline::<f64>::new(options)?))
    }

    /// A single heart-rate estimator for windows of `window_len` `f32` samples at `rate` Hz.
    pub fn make_hr_estimator_f32(
        method: HrMethod,
        rate: f64,
        window_len: usize,
        band: HrBand,
    ) -> Result<Arc<dyn HrEstimator<f32> + Send + Sync>, StillbeatError> {
        make_estimator(method, rate, window_len, band)
    }

    /// A single heart-rate estimator for windows of `window_len` `f64` samples at `rate` Hz.
    pub fn make_hr_estimator_f64(
        method: HrMethod,
        rate: f64,
        window_len: usize,
        band: HrBand,
    ) -> Result<Arc<dyn HrEstimator<f64> + Send + Sync>, StillbeatError> {
        make_estimator(method, rate, window_len, band)
    }
}

fn make_estimator<T: StillSample>(
    method: HrMethod,
    rate: f64,
    window_len: usize,
    band: HrBand,
) -> Result<Arc<dyn HrEstimator<T> + Send + Sync>, StillbeatError> {
    Ok(match method {
        HrMethod::Peaks => Arc::new(Typed::<_, T>::new(PeakEstimator::new(
            rate, window_len, band,
        )?)),
        HrMethod::Spectral => Arc::new(Typed::<_, T>::new(SpectralEstimator::new(
            rate, window_len, band,
        )?)),
        HrMethod::Cepstral => Arc::new(Typed::<_, T>::new(CepstralEstimator::new(
            rate, window_len, band,
        )?)),
        HrMethod::Ridge => Arc::new(Typed::<_, T>::new(RidgeEstimator::new(
            rate, window_len, band,
        )?)),
    })
}

/// Lag between a primary signal and its reference, both on the same grid; see [`LagEstimate`].
///
/// Run it on conditioned signals: the raw PPG baseline and gravity would dominate otherwise.
pub fn estimate_lag_f32(
    primary: &[f32],
    reference: &ReferenceFrame<'_, f32>,
    max_lag: usize,
) -> Result<LagEstimate, StillbeatError> {
    align::estimate_lag_impl(primary, reference, max_lag)
}

/// `f64` version of [`estimate_lag_f32`].
pub fn estimate_lag_f64(
    primary: &[f64],
    reference: &ReferenceFrame<'_, f64>,
    max_lag: usize,
) -> Result<LagEstimate, StillbeatError> {
    align::estimate_lag_impl(primary, reference, max_lag)
}
