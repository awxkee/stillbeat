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
//! The usage shown in the README, on a synthetic recording.
//!
//! `cargo run --release --example pipeline`
use stillbeat::synthetic::Scenario;
use stillbeat::{
    AlignOptions, CancellerOptions, ConditionOptions, PipelineOptions, RlsOptions, SecondState,
    Stillbeat, StillbeatError, TimedStream, TrackerOptions, Warmup,
};

fn main() -> Result<(), StillbeatError> {
    // Stand-ins for what the phone delivers: one timestamp per camera frame and per IMU sample,
    // all in seconds on the same clock.
    let recording = Scenario::linear().generate();
    let (frame_times, accel_times, gyro_times) =
        (&recording.ppg_t, &recording.accel_t, &recording.gyro_t);
    let red_means: Vec<f32> = recording.ppg.iter().map(|v| *v as f32).collect();
    let accel_xyz: Vec<f32> = recording.accel.iter().map(|v| *v as f32).collect();
    let gyro_xyz: Vec<f32> = recording.gyro.iter().map(|v| *v as f32).collect();

    // The whole chain.
    let pipeline = Stillbeat::make_pipeline_f32(PipelineOptions::default())?;
    let out = pipeline.execute(
        &TimedStream::ppg(frame_times, &red_means),
        &[
            TimedStream::accelerometer(accel_times, &accel_xyz), // g, xyz interleaved
            TimedStream::gyroscope(gyro_times, &gyro_xyz),       // rad/s, xyz interleaved
        ],
    )?;
    println!(
        "{} samples at {} Hz, heart rate {:.1} bpm",
        out.cleaned.len(),
        out.rate,
        out.track.mean_bpm().unwrap_or(f64::NAN)
    );
    println!(
        "moved {:.0} s, unusable before {:.0} s, recovered {:.0} s, still unusable {:.0} s",
        out.report.motion_seconds,
        out.report.corrupted_before_seconds,
        out.report.recovered_seconds,
        out.report.corrupted_seconds
    );
    let line: String = out
        .report
        .seconds
        .iter()
        .map(|s| match s.state {
            SecondState::Clean => '.',
            SecondState::Recovered => 'r',
            SecondState::Corrupted => 'X',
        })
        .collect();
    println!("{line}");

    // The same thing piece by piece.
    let aligner = Stillbeat::make_aligner_f32(AlignOptions::default())?;
    let aligned = aligner.align(
        &TimedStream::ppg(frame_times, &red_means),
        &[
            TimedStream::accelerometer(accel_times, &accel_xyz),
            TimedStream::gyroscope(gyro_times, &gyro_xyz),
        ],
    )?;
    let conditioner = Stillbeat::make_conditioner_f32(aligned.rate, ConditionOptions::default())?;
    let conditioned = conditioner.condition(&aligned)?;
    let canceller = Stillbeat::make_rls_f32(
        CancellerOptions {
            channels: conditioned.reference.channels,
            taps: 6,
            lead: 1,
            warmup: Warmup::Backward,
        },
        RlsOptions::with_memory(aligned.rate, 20.0),
    )?;
    let cancelled =
        canceller.execute_gated(&conditioned.ppg, &conditioned.reference, &conditioned.gate)?;
    let tracker = Stillbeat::make_hr_tracker_f32(aligned.rate, TrackerOptions::default())?;
    let track = tracker.track(&cancelled.cleaned)?;
    println!(
        "piece by piece: {:.1} bpm",
        track.mean_bpm().unwrap_or(f64::NAN)
    );

    // Sample by sample, as the frames arrive. The output trails the input by `lead` samples.
    let mut state = canceller.make_state()?;
    let mut streamed = Vec::with_capacity(conditioned.ppg.len());
    for (n, &sample) in conditioned.ppg.iter().enumerate() {
        let row = conditioned.reference.row(n);
        if let Some(step) = canceller.process(&mut state, sample, row, conditioned.gate[n])? {
            streamed.push(step.cleaned);
        }
    }
    streamed.extend(canceller.finish(&mut state).iter().map(|s| s.cleaned));
    println!("streamed {} samples", streamed.len());
    Ok(())
}
