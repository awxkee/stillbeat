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
use filtfilt::{FilterPadding, SosFilter};
use num_traits::{AsPrimitive, Float, MulAdd};
use std::fmt::{Debug, Display};
use std::iter::Sum;
use std::ops::{AddAssign, DivAssign, MulAssign, SubAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sample types the crate works with: `f32` and `f64`.
///
/// Cancellers run in the sample's own precision; resampling, filter design and the heart-rate
/// estimators compute in `f64` and convert at the ends. Timestamps are always `f64`:
/// a device uptime in seconds does not fit `f32` with millisecond resolution.
pub trait StillSample:
    Float
    + Default
    + Debug
    + Display
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + MulAdd<Self, Output = Self>
    + AsPrimitive<f64>
    + Sum
    + Send
    + Sync
    + 'static
    + sealed::Sealed
{
    #[doc(hidden)]
    fn from_f64(v: f64) -> Self;

    #[doc(hidden)]
    fn sos_filtfilt(sos: &[[f64; 6]], x: &[Self]) -> Result<Vec<Self>, StillbeatError>;
}

fn map_filter_error(e: impl Display) -> StillbeatError {
    StillbeatError::Filter(e.to_string())
}

impl StillSample for f32 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    fn sos_filtfilt(sos: &[[f64; 6]], x: &[Self]) -> Result<Vec<Self>, StillbeatError> {
        let sections: Vec<SosFilter<f32>> = sos
            .iter()
            .map(|s| {
                SosFilter::new(
                    [s[0] as f32, s[1] as f32, s[2] as f32],
                    [s[3] as f32, s[4] as f32, s[5] as f32],
                )
            })
            .collect();
        filtfilt::sosfiltfilt_f32(&sections, x, FilterPadding::Odd).map_err(map_filter_error)
    }
}

impl StillSample for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    fn sos_filtfilt(sos: &[[f64; 6]], x: &[Self]) -> Result<Vec<Self>, StillbeatError> {
        let sections: Vec<SosFilter<f64>> = sos.iter().map(|&s| SosFilter::from(s)).collect();
        filtfilt::sosfiltfilt(&sections, x, FilterPadding::Odd).map_err(map_filter_error)
    }
}

/// Index of the first non-finite value, as a typed error.
pub(crate) fn check_finite<T: StillSample>(
    x: &[T],
    what: &'static str,
) -> Result<(), StillbeatError> {
    match x.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(StillbeatError::NonFinite { what, index }),
        None => Ok(()),
    }
}
