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
use std::error::Error;
use std::fmt::{Display, Formatter};

/// Everything that can go wrong in this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum StillbeatError {
    /// An input signal has no samples.
    EmptySignal,
    /// A reference must have at least one channel.
    ZeroChannels,
    /// A canceller needs at least one tap per channel.
    ZeroTaps,
    /// `lead` must be smaller than `taps`.
    LeadOutOfRange { lead: usize, taps: usize },
    /// The reference does not have one row per primary sample.
    ReferenceLengthMismatch { expected: usize, got: usize },
    /// The reference buffer length is not a multiple of its channel count.
    ReferenceShape { len: usize, channels: usize },
    /// The reference has a different channel count than the plan was made for.
    ChannelsMismatch { expected: usize, got: usize },
    /// The gate does not have one value per primary sample.
    GateLengthMismatch { expected: usize, got: usize },
    /// A stream does not have one timestamp per sample row.
    TimestampsMismatch { timestamps: usize, rows: usize },
    /// Timestamps must be strictly increasing; `index` is the first offender.
    NonMonotonicTimestamps { stream: usize, index: usize },
    /// A NaN or infinite value in `what` at `index`.
    NonFinite { what: &'static str, index: usize },
    /// The streams share no common time span.
    NoOverlap,
    /// The signal is too short for the operation.
    SignalTooShort { len: usize, required: usize },
    /// A parameter is outside its valid range.
    InvalidParameter { param: &'static str, detail: String },
    /// Filter design or zero-phase filtering failed.
    Filter(String),
    /// Spectral estimation failed.
    Spectral(String),
    /// Cepstrum computation failed.
    Cepstrum(String),
    /// Wavelet transform failed.
    Wavelet(String),
    /// Peak search failed.
    Peaks(String),
    /// Failed to allocate a buffer of the given number of elements.
    Allocation(usize),
}

impl Display for StillbeatError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            StillbeatError::EmptySignal => f.write_str("input signal is empty"),
            StillbeatError::ZeroChannels => f.write_str("reference must have at least one channel"),
            StillbeatError::ZeroTaps => f.write_str("canceller must have at least one tap"),
            StillbeatError::LeadOutOfRange { lead, taps } => f.write_fmt(format_args!(
                "lead must be smaller than taps, got lead {lead} with {taps} taps"
            )),
            StillbeatError::ReferenceLengthMismatch { expected, got } => f.write_fmt(format_args!(
                "reference must have {expected} rows to match the primary signal, but it has {got}"
            )),
            StillbeatError::ReferenceShape { len, channels } => f.write_fmt(format_args!(
                "reference buffer of {len} values is not a multiple of {channels} channels"
            )),
            StillbeatError::ChannelsMismatch { expected, got } => f.write_fmt(format_args!(
                "expected a reference with {expected} channels, but it has {got}"
            )),
            StillbeatError::GateLengthMismatch { expected, got } => f.write_fmt(format_args!(
                "gate must have {expected} values to match the primary signal, but it has {got}"
            )),
            StillbeatError::TimestampsMismatch { timestamps, rows } => f.write_fmt(format_args!(
                "stream has {timestamps} timestamps for {rows} sample rows"
            )),
            StillbeatError::NonMonotonicTimestamps { stream, index } => f.write_fmt(format_args!(
                "timestamps of stream {stream} must be strictly increasing, violated at index {index}"
            )),
            StillbeatError::NonFinite { what, index } => {
                f.write_fmt(format_args!("{what} has a non-finite value at index {index}"))
            }
            StillbeatError::NoOverlap => f.write_str("streams do not overlap in time"),
            StillbeatError::SignalTooShort { len, required } => f.write_fmt(format_args!(
                "signal has {len} samples, at least {required} are required"
            )),
            StillbeatError::InvalidParameter { param, detail } => {
                f.write_fmt(format_args!("invalid value for parameter `{param}`: {detail}"))
            }
            StillbeatError::Filter(s) => f.write_fmt(format_args!("filtering failed: {s}")),
            StillbeatError::Spectral(s) => {
                f.write_fmt(format_args!("spectral estimation failed: {s}"))
            }
            StillbeatError::Cepstrum(s) => f.write_fmt(format_args!("cepstrum failed: {s}")),
            StillbeatError::Wavelet(s) => {
                f.write_fmt(format_args!("wavelet transform failed: {s}"))
            }
            StillbeatError::Peaks(s) => f.write_fmt(format_args!("peak search failed: {s}")),
            StillbeatError::Allocation(size) => {
                f.write_fmt(format_args!("failed to allocate buffer with size {size}"))
            }
        }
    }
}

impl Error for StillbeatError {}

macro_rules! try_vec {
    () => {
        Vec::new()
    };
    ($elem:expr; $n:expr) => {{
        // Evaluated once, outside the closure, so `$n` may itself use `?`.
        let n: usize = $n;
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| crate::err::StillbeatError::Allocation(n))?;
        v.resize(n, $elem);
        v
    }};
}

pub(crate) use try_vec;

/// `a × b` elements, or [`StillbeatError::Allocation`] when the count does not fit in `usize`.
/// Use it for every buffer size that is a product, so an overflow cannot wrap into a buffer that
/// is too small.
pub(crate) fn checked_len(a: usize, b: usize) -> Result<usize, StillbeatError> {
    a.checked_mul(b)
        .ok_or(StillbeatError::Allocation(usize::MAX))
}

/// An empty vector with room for `n` elements, reserved fallibly.
pub(crate) fn try_with_capacity<T>(n: usize) -> Result<Vec<T>, StillbeatError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| StillbeatError::Allocation(n))?;
    Ok(v)
}

/// Collects an exact-size iterator into a vector whose memory is reserved fallibly.
pub(crate) fn try_collect<I: ExactSizeIterator>(iter: I) -> Result<Vec<I::Item>, StillbeatError> {
    let mut v = try_with_capacity(iter.len())?;
    v.extend(iter);
    Ok(v)
}

/// A copy of `x` in memory reserved fallibly.
pub(crate) fn try_to_vec<T: Clone>(x: &[T]) -> Result<Vec<T>, StillbeatError> {
    let mut v = try_with_capacity(x.len())?;
    v.extend_from_slice(x);
    Ok(v)
}

pub(crate) fn invalid(param: &'static str, detail: impl Into<String>) -> StillbeatError {
    StillbeatError::InvalidParameter {
        param,
        detail: detail.into(),
    }
}
