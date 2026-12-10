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
use crate::err::{StillbeatError, try_collect};
use std::borrow::Cow;

/// A multi-channel reference signal, one row per sample.
///
/// Storage is interleaved: channel `c` of sample `n` is `data[n * channels + c]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceFrame<'a, T: Clone> {
    pub data: Cow<'a, [T]>,
    pub channels: usize,
}

impl<'a, T: Clone> ReferenceFrame<'a, T> {
    /// Borrows an interleaved buffer.
    pub fn borrowed(data: &'a [T], channels: usize) -> Self {
        Self {
            data: Cow::Borrowed(data),
            channels,
        }
    }

    /// Takes ownership of an interleaved buffer.
    pub fn owned(data: Vec<T>, channels: usize) -> ReferenceFrame<'static, T> {
        ReferenceFrame {
            data: Cow::Owned(data),
            channels,
        }
    }

    /// Number of sample rows.
    pub fn rows(&self) -> usize {
        self.data.len().checked_div(self.channels).unwrap_or(0)
    }

    /// One sample row.
    pub fn row(&self, n: usize) -> &[T] {
        &self.data[n * self.channels..(n + 1) * self.channels]
    }

    /// Checks that the buffer is a whole number of rows.
    pub fn validate(&self) -> Result<(), StillbeatError> {
        if self.channels == 0 {
            return Err(StillbeatError::ZeroChannels);
        }
        if !self.data.len().is_multiple_of(self.channels) {
            return Err(StillbeatError::ReferenceShape {
                len: self.data.len(),
                channels: self.channels,
            });
        }
        Ok(())
    }

    /// Copies one channel out.
    pub fn channel(&self, c: usize) -> Vec<T>
    where
        T: Copy,
    {
        self.data
            .iter()
            .skip(c)
            .step_by(self.channels)
            .copied()
            .collect()
    }

    /// [`channel`](Self::channel), in memory reserved fallibly.
    pub(crate) fn try_channel(&self, c: usize) -> Result<Vec<T>, StillbeatError>
    where
        T: Copy,
    {
        try_collect(self.data.iter().skip(c).step_by(self.channels).copied())
    }
}
