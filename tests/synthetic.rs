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
//! End-to-end checks on synthetic recordings with a known pulse and heart rate.
use stillbeat::synthetic::{Burst, Evaluation, Recording, Scenario};
use stillbeat::{
    CancellerKind, KalmanOptions, NlmsOptions, PipelineOptions, RlsOptions, SecondState, Stillbeat,
    StillbeatError, TimedStream,
};

const SEEDS: u64 = 3;

fn recordings(scenario: &Scenario) -> Vec<Recording> {
    (0..SEEDS)
        .map(|k| scenario.clone().with_seed(scenario.seed + k).generate())
        .collect()
}

fn with(canceller: CancellerKind) -> PipelineOptions {
    PipelineOptions {
        canceller,
        ..PipelineOptions::default()
    }
}

fn rls() -> PipelineOptions {
    with(CancellerKind::Rls(RlsOptions::default()))
}

fn kalman() -> PipelineOptions {
    with(CancellerKind::Kalman(KalmanOptions::default()))
}

fn nlms() -> PipelineOptions {
    with(CancellerKind::Nlms(NlmsOptions::default()))
}

/// Mean scores over the renderings of a scenario.
struct Scores {
    snr_gain: f64,
    motion_snr_before: f64,
    motion_snr_after: f64,
    hr_before: f64,
    hr_after: f64,
    motion_hr_before: f64,
    motion_hr_after: f64,
    corrupted_before: f64,
    recovered: f64,
    corrupted: f64,
}

fn score(scenario: &Scenario, options: PipelineOptions) -> Scores {
    let runs: Vec<Evaluation> = recordings(scenario)
        .iter()
        .map(|r| r.evaluate(options).unwrap())
        .collect();
    let mean = |f: &dyn Fn(&Evaluation) -> f64| runs.iter().map(f).sum::<f64>() / runs.len() as f64;
    for run in &runs {
        assert_eq!(run.output.resets, 0);
        assert!(run.output.cleaned.iter().all(|v| v.is_finite()));
    }
    Scores {
        snr_gain: mean(&|e| e.snr_after - e.snr_before),
        motion_snr_before: mean(&|e| e.motion_snr_before),
        motion_snr_after: mean(&|e| e.motion_snr_after),
        hr_before: mean(&|e| e.hr_error_before),
        hr_after: mean(&|e| e.hr_error_after),
        motion_hr_before: mean(&|e| e.motion_hr_error_before),
        motion_hr_after: mean(&|e| e.motion_hr_error_after),
        corrupted_before: mean(&|e| e.output.report.corrupted_before_seconds),
        recovered: mean(&|e| e.output.report.recovered_seconds),
        corrupted: mean(&|e| e.output.report.corrupted_seconds),
    }
}

#[test]
fn linear_coupling_is_cancelled() {
    for (name, options, least_gain) in [
        ("rls", rls(), 12.0),
        ("kalman", kalman(), 12.0),
        ("nlms", nlms(), 6.0),
    ] {
        let s = score(&Scenario::linear(), options);
        let gain = s.motion_snr_after - s.motion_snr_before;
        println!(
            "{name}: motion SNR {:.1} → {:.1} dB, HR error {:.2} → {:.2} bpm, bad {:.1} s, recovered {:.1} s, left {:.1} s",
            s.motion_snr_before,
            s.motion_snr_after,
            s.hr_before,
            s.hr_after,
            s.corrupted_before,
            s.recovered,
            s.corrupted
        );
        assert!(
            s.motion_snr_before < -7.0,
            "{name}: the scenario is not hard enough"
        );
        assert!(gain > least_gain, "{name}: in-motion SNR gain {gain:.1} dB");
        assert!(
            s.snr_gain > least_gain - 1.0,
            "{name}: overall gain {:.1} dB",
            s.snr_gain
        );
        assert!(s.hr_after < 0.8, "{name}: HR error {:.2} bpm", s.hr_after);
        assert!(s.hr_after <= s.hr_before + 0.1, "{name}: HR error went up");
        if name != "nlms" {
            assert!(
                s.corrupted_before > 20.0,
                "{name}: {:.1} s",
                s.corrupted_before
            );
            assert!(
                s.recovered > 0.85 * s.corrupted_before,
                "{name}: recovered {:.1} of {:.1} s",
                s.recovered,
                s.corrupted_before
            );
        }
    }
}

#[test]
fn a_shake_near_the_heart_rate_no_longer_pulls_the_track() {
    for (name, options) in [("rls", rls()), ("kalman", kalman())] {
        let s = score(&Scenario::cadence(), options);
        println!(
            "{name}: HR error in motion {:.2} → {:.2} bpm, SNR {:.1} → {:.1} dB",
            s.motion_hr_before, s.motion_hr_after, s.motion_snr_before, s.motion_snr_after
        );
        assert!(
            s.motion_hr_before > 2.0,
            "{name}: the scenario is not hard enough"
        );
        assert!(
            s.motion_hr_after < 1.2,
            "{name}: {:.2} bpm",
            s.motion_hr_after
        );
        assert!(s.motion_snr_after - s.motion_snr_before > 9.0);
    }
}

#[test]
fn a_fast_pulse_is_found_under_a_long_burst() {
    for (name, options) in [("rls", rls()), ("kalman", kalman())] {
        let s = score(&Scenario::fast_pulse(), options);
        println!(
            "{name}: HR error in motion {:.2} → {:.2} bpm",
            s.motion_hr_before, s.motion_hr_after
        );
        assert!(
            s.motion_hr_before > 3.0,
            "{name}: the scenario is not hard enough"
        );
        assert!(
            s.motion_hr_after < 1.2,
            "{name}: {:.2} bpm",
            s.motion_hr_after
        );
    }
}

#[test]
fn drift_and_nonlinearity_limit_the_gain_without_breaking_anything() {
    let linear = score(&Scenario::linear(), rls());
    let linear_gain = linear.motion_snr_after - linear.motion_snr_before;
    for (name, scenario, least) in [
        ("drifting", Scenario::drifting(), 8.0),
        ("nonlinear", Scenario::nonlinear(), 3.0),
    ] {
        for (method, options) in [("rls", rls()), ("kalman", kalman())] {
            let s = score(&scenario, options);
            let gain = s.motion_snr_after - s.motion_snr_before;
            println!(
                "{name} / {method}: gain {gain:.1} dB, left bad {:.1} s",
                s.corrupted
            );
            assert!(gain > least, "{name} / {method}: gain {gain:.1} dB");
            assert!(
                gain < linear_gain,
                "{name} / {method}: should be harder than linear"
            );
            assert!(s.hr_after <= s.hr_before + 0.1);
        }
    }
    // What a linear canceller cannot remove is reported as still corrupted, not as recovered.
    let s = score(&Scenario::nonlinear(), rls());
    assert!(s.corrupted > 5.0, "{:.1} s", s.corrupted);
}

#[test]
fn heartbeat_in_the_imu_does_not_cost_the_pulse() {
    // During motion: the leak is small next to the motion, cancellation works as before.
    let s = score(&Scenario::cardiac_leak(), rls());
    assert!(s.motion_snr_after - s.motion_snr_before > 12.0);
    assert!(s.hr_after < 0.8);

    // Without motion the gate never opens and the signal passes untouched.
    for recording in recordings(&Scenario::still()) {
        let e = recording.evaluate(rls()).unwrap();
        assert_eq!(e.output.adapted, 0);
        assert!(e.output.artifact.iter().all(|v| *v == 0.0));
        assert!((e.snr_after - e.snr_before).abs() < 1e-9);
        let report = &e.output.report;
        assert_eq!(report.motion_seconds, 0.0);
        assert_eq!(report.corrupted_seconds, 0.0);
        assert_eq!(report.recovered_seconds, 0.0);
        assert_eq!(report.recovered_share(), None);
        assert!(report.seconds.iter().all(|s| s.state == SecondState::Clean));

        // With the gate off the canceller is free to explain the pulse with its own echo in
        // the accelerometer, and takes part of it away.
        let ungated = recording
            .evaluate(PipelineOptions {
                gated: false,
                ..rls()
            })
            .unwrap();
        println!(
            "still, heartbeat in the IMU: SNR {:.1} dB gated, {:.1} dB ungated",
            e.snr_after, ungated.snr_after
        );
        assert!(ungated.snr_after < e.snr_after - 3.0);
    }
}

#[test]
fn the_report_marks_the_seconds_that_moved() {
    for recording in recordings(&Scenario::linear()) {
        let e = recording.evaluate(rls()).unwrap();
        let report = &e.output.report;
        assert!(
            // The band-pass rings for about half a second past every edge of a burst.
            report.motion_seconds >= e.true_motion_seconds
                && report.motion_seconds <= e.true_motion_seconds + 5.0,
            "reported {:.1} s of motion, true {:.1} s",
            report.motion_seconds,
            e.true_motion_seconds
        );
        let total: f64 = report.seconds.iter().map(|s| s.duration).sum();
        assert!((total - e.output.cleaned.len() as f64 / e.output.rate).abs() < 1e-9);
        assert!(
            (report.clean_seconds + report.recovered_seconds + report.corrupted_seconds - total)
                .abs()
                < 1e-9
        );
        for second in &report.seconds {
            let from = e.output.start + second.start;
            let near_motion =
                (-10..=20).any(|k| recording.in_motion(from + second.duration * k as f64 / 10.0));
            let fully_inside =
                (0..=10).all(|k| recording.in_motion(from + second.duration * k as f64 / 10.0));
            if second.moving() {
                assert!(
                    near_motion,
                    "second at {:.0} s flagged without motion",
                    second.start
                );
            }
            if fully_inside {
                assert!(
                    second.moving(),
                    "second at {:.0} s inside a burst not flagged",
                    second.start
                );
                assert!(second.removed > 0.5, "removed {:.2}", second.removed);
            }
            if !near_motion {
                assert_eq!(
                    second.state,
                    SecondState::Clean,
                    "second at {:.0} s",
                    second.start
                );
                // The gate reaches a little past the motion and closes with a ramp.
                assert!(second.removed < 0.01, "removed {:.4}", second.removed);
            }
            assert!((0.0..=1.0).contains(&second.quality_before));
            assert!((0.0..=1.0).contains(&second.quality_after));
        }
        assert!(report.recovered_share().unwrap() > 0.8);
        assert!(report.removed > 0.5);
    }
}

#[test]
fn without_a_reference_nothing_is_cancelled_and_nothing_is_recovered() {
    let recording = Scenario::linear().generate();
    let pipeline = Stillbeat::make_pipeline_f64(PipelineOptions::default()).unwrap();
    let out = pipeline
        .execute(&TimedStream::ppg(&recording.ppg_t, &recording.ppg), &[])
        .unwrap();
    assert_eq!(out.filtered, out.cleaned);
    assert!(out.gate.is_empty() && out.activity.is_empty());
    assert_eq!(out.lag, None);
    assert_eq!(out.adapted, 0);
    assert_eq!(out.report.recovered_seconds, 0.0);
    assert_eq!(out.report.motion_seconds, 0.0);
    // The motion is still seen, from the PPG alone.
    assert!(
        out.report.corrupted_seconds > 15.0,
        "{:.1} s",
        out.report.corrupted_seconds
    );
    // The dropped frames were bridged and reported.
    assert_eq!(out.gaps.len(), 0);
    assert!((out.input_rates[0] - 29.97).abs() < 0.05);
}

#[test]
fn a_clock_offset_beyond_the_taps_is_found_and_removed() {
    let recording = Scenario::linear().generate();
    let reference = recording.evaluate(rls()).unwrap();
    assert_eq!(reference.output.reference_offset, 0.0);

    // The IMU clock runs 0.4 s ahead of the camera clock.
    let accel_t: Vec<f64> = recording.accel_t.iter().map(|t| t + 0.4).collect();
    let gyro_t: Vec<f64> = recording.gyro_t.iter().map(|t| t + 0.4).collect();
    let shifted = [
        TimedStream::accelerometer(&accel_t, &recording.accel),
        TimedStream::gyroscope(&gyro_t, &recording.gyro),
    ];
    let ppg = TimedStream::ppg(&recording.ppg_t, &recording.ppg);
    let out = Stillbeat::make_pipeline_f64(rls())
        .unwrap()
        .execute(&ppg, &shifted)
        .unwrap();
    let lag = out.lag.unwrap();
    println!(
        "lag {:.2} samples, score {:.3}, offset applied {:.3} s",
        lag.lag, lag.score, out.reference_offset
    );
    assert!(lag.score > 0.03);
    assert!(
        (out.reference_offset + 0.4).abs() < 0.1,
        "offset applied {:.3} s",
        out.reference_offset
    );
    // As much is removed as with the clocks in step.
    let power = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let ratio = power(&out.cleaned) / power(&reference.output.cleaned);
    assert!(
        (0.8..1.25).contains(&ratio),
        "residual power ratio {ratio:.2}"
    );
    assert!(out.report.recovered_seconds > 0.85 * reference.output.report.recovered_seconds);

    // With the search switched off the same recording is not recovered.
    let blind = Stillbeat::make_pipeline_f64(PipelineOptions {
        max_lag: 0.0,
        ..rls()
    })
    .unwrap()
    .execute(&ppg, &shifted)
    .unwrap();
    assert_eq!(blind.lag, None);
    assert!(power(&blind.cleaned) > 2.0 * power(&out.cleaned));
}

#[test]
fn a_burst_too_short_to_learn_from_is_passed_through() {
    // One second of motion: 36 weights fitted to some thirty samples would take the pulse out
    // together with the artifact. The pipeline leaves the stretch alone and reports it.
    let scenario = Scenario {
        bursts: vec![Burst {
            start: 20.0,
            end: 21.0,
            strength: 1.0,
        }],
        ..Scenario::linear()
    };
    for recording in recordings(&scenario) {
        let e = recording.evaluate(rls()).unwrap();
        assert_eq!(e.output.taps, 0);
        assert_eq!(e.output.adapted, 0);
        assert_eq!(e.output.cleaned, e.output.filtered);
        assert_eq!(e.output.report.removed, 0.0);
        assert_eq!(e.output.report.recovered_seconds, 0.0);
        assert!(e.output.report.motion_seconds >= 1.0);
        // With the check off the same burst is "cancelled" down to nothing.
        let forced = recording
            .evaluate(PipelineOptions {
                independent_rate: 0.0,
                ..rls()
            })
            .unwrap();
        assert_eq!(forced.output.taps, 6);
        assert!(forced.output.adapted > 0);
    }
    // A weak burst, where NLMS subtracts a lot and removes nothing: passed through as well.
    let weak = Scenario {
        bursts: vec![Burst {
            start: 20.0,
            end: 24.0,
            strength: 0.3,
        }],
        ..Scenario::linear()
    };
    for recording in recordings(&weak) {
        let e = recording.evaluate(nlms()).unwrap();
        assert_eq!(e.output.taps, 0, "NLMS kept a cancellation that cannot pay");
        assert_eq!(e.output.cleaned, e.output.filtered);
    }
    // A long burst is still cancelled.
    for recording in recordings(&Scenario::linear()) {
        assert_eq!(recording.evaluate(rls()).unwrap().output.taps, 6);
    }
}

#[test]
fn a_hole_in_the_imu_stream_is_not_taken_for_motion() {
    let recording = Scenario::still().generate();
    // The accelerometer and the gyroscope both stop delivering for a second.
    let cut = |t: &[f64], x: &[f64]| {
        let keep: Vec<usize> = (0..t.len())
            .filter(|&i| !(t[i] > t[0] + 20.0 && t[i] < t[0] + 21.0))
            .collect();
        let times: Vec<f64> = keep.iter().map(|&i| t[i]).collect();
        let samples: Vec<f64> = keep
            .iter()
            .flat_map(|&i| x[3 * i..3 * i + 3].to_vec())
            .collect();
        (times, samples)
    };
    let (accel_t, accel) = cut(&recording.accel_t, &recording.accel);
    let (gyro_t, gyro) = cut(&recording.gyro_t, &recording.gyro);
    let pipeline = Stillbeat::make_pipeline_f64(rls()).unwrap();
    let out = pipeline
        .execute(
            &TimedStream::ppg(&recording.ppg_t, &recording.ppg),
            &[
                TimedStream::accelerometer(&accel_t, &accel),
                TimedStream::gyroscope(&gyro_t, &gyro),
            ],
        )
        .unwrap();
    assert_eq!(out.gaps.len(), 2);
    assert!(out.gaps.iter().all(|g| g.stream > 0));
    assert_eq!(out.adapted, 0);
    assert_eq!(out.report.motion_seconds, 0.0);
    assert!(out.gate.iter().all(|&g| g == 0.0));
}

#[test]
fn a_hole_in_the_ppg_is_left_alone() {
    let recording = Scenario::linear().generate();
    // The finger leaves the lens for three seconds in the middle of the second burst: the
    // camera delivers nothing while the phone keeps moving.
    let t0 = recording.ppg_t[0];
    let (hole_start, hole_end) = (t0 + 27.0, t0 + 30.0);
    let keep: Vec<usize> = (0..recording.ppg_t.len())
        .filter(|&i| !(recording.ppg_t[i] > hole_start && recording.ppg_t[i] < hole_end))
        .collect();
    let times: Vec<f64> = keep.iter().map(|&i| recording.ppg_t[i]).collect();
    let samples: Vec<f64> = keep.iter().map(|&i| recording.ppg[i]).collect();
    let pipeline = Stillbeat::make_pipeline_f64(rls()).unwrap();
    let out = pipeline
        .execute(
            &TimedStream::ppg(&times, &samples),
            &[
                TimedStream::accelerometer(&recording.accel_t, &recording.accel),
                TimedStream::gyroscope(&recording.gyro_t, &recording.gyro),
            ],
        )
        .unwrap();
    let holes: Vec<_> = out.gaps.iter().filter(|g| g.stream == 0).collect();
    assert_eq!(holes.len(), 1);
    assert!(out.taps > 0, "the rest of the recording is still cancelled");
    let inside = |i: usize| {
        let t = out.start + i as f64 / out.rate;
        t >= holes[0].start && t <= holes[0].end
    };
    let mut seen = 0;
    for i in (0..out.cleaned.len()).filter(|&i| inside(i)) {
        seen += 1;
        assert_eq!(out.gate[i], 0.0, "sample {i}");
        assert_eq!(out.artifact[i], 0.0, "sample {i}");
    }
    assert!(seen >= 80, "{seen}");
    // Outside the hole the gate still opens around the motion.
    assert!((0..out.gate.len()).any(|i| !inside(i) && out.gate[i] == 1.0));
}

#[test]
fn f32_pipeline_agrees_with_f64() {
    let recording = Scenario::linear().generate();
    let (ppg, references) = recording.streams();
    let double = Stillbeat::make_pipeline_f64(rls())
        .unwrap()
        .execute(&ppg, &references)
        .unwrap();

    let ppg32: Vec<f32> = recording.ppg.iter().map(|v| *v as f32).collect();
    let accel32: Vec<f32> = recording.accel.iter().map(|v| *v as f32).collect();
    let gyro32: Vec<f32> = recording.gyro.iter().map(|v| *v as f32).collect();
    let single = Stillbeat::make_pipeline_f32(rls())
        .unwrap()
        .execute(
            &TimedStream::ppg(&recording.ppg_t, &ppg32),
            &[
                TimedStream::accelerometer(&recording.accel_t, &accel32),
                TimedStream::gyroscope(&recording.gyro_t, &gyro32),
            ],
        )
        .unwrap();
    assert_eq!(single.cleaned.len(), double.cleaned.len());
    assert_eq!(single.resets, 0);
    let (mut diff, mut power) = (0f64, 0f64);
    for (a, b) in single.cleaned.iter().zip(&double.cleaned) {
        diff += (*a as f64 - b) * (*a as f64 - b);
        power += b * b;
    }
    let relative = (diff / power).sqrt();
    println!("f32 against f64: relative difference {relative:.2e}");
    assert!(relative < 0.02, "relative difference {relative:.3}");
    for (a, b) in single.track.bpm.iter().zip(&double.track.bpm) {
        assert!((a - b).abs() < 0.5, "{a} against {b}");
    }
    assert!((single.report.recovered_seconds - double.report.recovered_seconds).abs() <= 2.0);
}

#[test]
fn bad_input_is_a_typed_error() {
    let recording = Scenario::linear().generate();
    let pipeline = Stillbeat::make_pipeline_f64(PipelineOptions::default()).unwrap();
    // Five seconds cannot hold one eight-second analysis window.
    let short = 150;
    assert!(matches!(
        pipeline.execute(
            &TimedStream::ppg(&recording.ppg_t[..short], &recording.ppg[..short]),
            &[]
        ),
        Err(StillbeatError::SignalTooShort { .. })
    ));
    // Streams that never overlap.
    let late: Vec<f64> = recording.accel_t.iter().map(|t| t + 1e4).collect();
    assert!(matches!(
        pipeline.execute(
            &TimedStream::ppg(&recording.ppg_t, &recording.ppg),
            &[TimedStream::accelerometer(&late, &recording.accel)]
        ),
        Err(StillbeatError::NoOverlap)
    ));
    for options in [
        PipelineOptions {
            taps: 0,
            ..PipelineOptions::default()
        },
        PipelineOptions {
            lead: 6,
            ..PipelineOptions::default()
        },
        PipelineOptions {
            max_lag: -1.0,
            ..PipelineOptions::default()
        },
        with(CancellerKind::Rls(RlsOptions {
            forgetting: 1.5,
            ..RlsOptions::default()
        })),
    ] {
        assert!(Stillbeat::make_pipeline_f64(options).is_err());
    }
}
