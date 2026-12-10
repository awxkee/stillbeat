# stillbeat

Motion-artifact cancellation for camera PPG (a fingertip on a phone camera), with the phone's
own accelerometer and gyroscope as the noise reference, a heart-rate tracker that fuses several
estimators, and a per-second report of what motion did to the recording and how much of it was
recovered.

## Usage

Every stream comes with one timestamp per sample, in seconds, all on the same clock. The camera
runs near 30 fps with jitter and dropped frames, the IMU at 50–100 Hz; the library puts them on
one grid itself.

```rust
use stillbeat::{PipelineOptions, Stillbeat, TimedStream};

let pipeline = Stillbeat::make_pipeline_f32(PipelineOptions::default())?;
let out = pipeline.execute(
    &TimedStream::ppg(&frame_times, &red_means),
    &[
        TimedStream::accelerometer(&accel_times, &accel_xyz), // g, xyz interleaved
        TimedStream::gyroscope(&gyro_times, &gyro_xyz),       // rad/s, xyz interleaved
    ],
)?;

out.cleaned;                    // PPG, 0.5–8 Hz, motion removed, uniform 30 Hz
out.track.mean_bpm();           // fused heart rate; out.track.bpm is the rate over time
out.report.motion_seconds;      // the phone moved
out.report.recovered_seconds;   // unusable before cancellation, usable after
out.report.corrupted_seconds;   // still unusable
out.report.seconds;             // the same, second by second
```

Without IMU streams (`&[]`) the pipeline still resamples, band-limits, tracks the heart rate
and reports unusable seconds; it cancels nothing.

The pieces are available on their own, each as a plan made once and executed many times:

```rust
use stillbeat::{
    AlignOptions, CancelerOptions, ConditionOptions, RlsOptions, Stillbeat, TrackerOptions,
    Warmup,
};

let aligner = Stillbeat::make_aligner_f32(AlignOptions::default())?;
let aligned = aligner.align(&ppg, &[accel, gyro])?;

let conditioner = Stillbeat::make_conditioner_f32(aligned.rate, ConditionOptions::default())?;
let conditioned = conditioner.condition(&aligned)?;

let canceller = Stillbeat::make_rls_f32(
    CancelerOptions {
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
```

Cancellers also run sample by sample (`make_state`, `process`, `finish`), with the output
trailing the input by `lead` samples. [examples/pipeline.rs](examples/pipeline.rs) has all three
forms in one runnable file.

More detail: [docs/DESIGN.md](docs/DESIGN.md). How this would reach an app:
[docs/INTEGRATION.md](docs/INTEGRATION.md).

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.
