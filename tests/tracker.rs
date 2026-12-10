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
#![allow(clippy::needless_range_loop)]
use stillbeat::synthetic::{Rng, Scenario};
use stillbeat::{
    AlignOptions, ConditionOptions, HrBand, HrEstimate, HrMethod, HrMethods, Stillbeat,
    StillbeatError, TimedStream, TrackerOptions,
};

const RATE: f64 = 30.0;

/// A motion-free pulse around `heart_rate` on a 30 Hz grid, band-limited the way the pipeline
/// does it, with the true heart rate at every sample.
fn clean_pulse(heart_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let recording = Scenario {
        bursts: vec![],
        heart_rate,
        cardiac_leak: 0.0,
        ..Scenario::linear()
    }
    .generate();
    let aligner = Stillbeat::make_aligner_f64(AlignOptions::default()).unwrap();
    let aligned = aligner
        .align(&TimedStream::ppg(&recording.ppg_t, &recording.ppg), &[])
        .unwrap();
    let conditioner = Stillbeat::make_conditioner_f64(RATE, ConditionOptions::default()).unwrap();
    let pulse = conditioner.bandpass(&aligned.ppg).unwrap();
    let truth = (0..pulse.len())
        .map(|n| recording.heart_rate_at(aligned.start + n as f64 / RATE))
        .collect();
    (pulse, truth)
}

fn band_limited_noise(seed: u64, len: usize) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let noise: Vec<f64> = (0..len).map(|_| rng.normal()).collect();
    Stillbeat::make_conditioner_f64(RATE, ConditionOptions::default())
        .unwrap()
        .bandpass(&noise)
        .unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The same estimate from every method.
fn all(bpm: f64, confidence: f64) -> [Option<HrEstimate>; 4] {
    [Some(HrEstimate { bpm, confidence }); 4]
}

#[test]
fn every_estimator_reads_a_clean_pulse() {
    let window_len = (8.0 * RATE) as usize;
    for heart_rate in [72.0, 118.0] {
        let (pulse, truth) = clean_pulse(heart_rate);
        for method in HrMethod::ALL {
            let estimator =
                Stillbeat::make_hr_estimator_f64(method, RATE, window_len, HrBand::default())
                    .unwrap();
            assert_eq!(estimator.method(), method);
            assert_eq!(estimator.window_len(), window_len);
            let (mut errors, mut confidences) = (Vec::new(), Vec::new());
            for from in (0..pulse.len() - window_len).step_by(RATE as usize) {
                let estimate = estimator
                    .estimate(&pulse[from..from + window_len])
                    .unwrap()
                    .unwrap_or_else(|| panic!("{method:?} gave nothing at {heart_rate} bpm"));
                let expected = mean(&truth[from..from + window_len]);
                errors.push((estimate.bpm - expected).abs());
                confidences.push(estimate.confidence);
            }
            let error = median(errors);
            let confidence = median(confidences);
            assert!(
                error < 2.5,
                "{method:?} at {heart_rate} bpm: median error {error:.2} bpm"
            );
            // The cepstrum needs harmonics above the noise and is the weakest of the four.
            let least = if method == HrMethod::Cepstral {
                0.3
            } else {
                0.6
            };
            assert!(
                confidence > least,
                "{method:?} at {heart_rate} bpm: median confidence {confidence:.2}"
            );
        }
    }
}

#[test]
fn noise_gets_no_confidence() {
    let window_len = (8.0 * RATE) as usize;
    let noise = band_limited_noise(1, 3600);
    for method in HrMethod::ALL {
        let estimator =
            Stillbeat::make_hr_estimator_f64(method, RATE, window_len, HrBand::default()).unwrap();
        let confidences: Vec<f64> = (0..noise.len() - window_len)
            .step_by(RATE as usize)
            .map(|from| {
                estimator
                    .estimate(&noise[from..from + window_len])
                    .unwrap()
                    .map_or(0.0, |e| e.confidence)
            })
            .collect();
        let confidence = median(confidences.clone());
        assert!(
            confidence < 0.15,
            "{method:?} on noise: median confidence {confidence:.2}"
        );
        let high = confidences.iter().filter(|c| **c > 0.5).count();
        assert!(
            high * 20 <= confidences.len(),
            "{method:?} on noise: {high} of {} windows above 0.5",
            confidences.len()
        );
    }

    // The fused track says so too: it never becomes sure of anything.
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    let track = tracker.track(&noise).unwrap();
    let sigma = median(track.sigma.clone());
    assert!(sigma > 3.0, "sigma on noise {sigma:.2} bpm");
}

#[test]
fn fused_track_follows_the_truth() {
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    for heart_rate in [50.0, 72.0, 118.0, 160.0] {
        let (pulse, truth) = clean_pulse(heart_rate);
        let track = tracker.track(&pulse).unwrap();
        assert_eq!(
            track.times.len(),
            (pulse.len() - tracker.window_len()) / tracker.hop_len() + 1
        );
        let errors: Vec<f64> = track
            .times
            .iter()
            .zip(&track.bpm)
            .map(|(t, bpm)| {
                let center = (t * RATE).round() as usize;
                let half = tracker.window_len() / 2;
                (bpm - mean(&truth[center - half..center + half])).abs()
            })
            .collect();
        let error = mean(&errors);
        assert!(error < 1.0, "{heart_rate} bpm: mean error {error:.2} bpm");
        let sigma = median(track.sigma.clone());
        assert!(sigma < 1.5, "{heart_rate} bpm: sigma {sigma:.2} bpm");
        let overall = track.mean_bpm().unwrap();
        assert!(
            (overall - mean(&truth)).abs() < 1.5,
            "{heart_rate} bpm: mean of the track {overall:.1}, truth {:.1}",
            mean(&truth)
        );
    }
}

#[test]
fn f32_agrees_with_f64() {
    let (pulse, _) = clean_pulse(84.0);
    let single: Vec<f32> = pulse.iter().map(|v| *v as f32).collect();
    let a = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default())
        .unwrap()
        .track(&pulse)
        .unwrap();
    let b = Stillbeat::make_hr_tracker_f32(RATE, TrackerOptions::default())
        .unwrap()
        .track(&single)
        .unwrap();
    assert_eq!(a.times, b.times);
    for (x, y) in a.bpm.iter().zip(&b.bpm) {
        assert!((x - y).abs() < 0.05, "{x} against {y}");
    }
}

#[test]
fn an_estimator_on_a_harmonic_is_outvoted() {
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    let times: Vec<f64> = (0..30).map(|i| i as f64).collect();
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..30)
        .map(|i| {
            let mut row = all(70.0 + 0.3 * (i as f64 * 0.7).sin(), 0.8);
            // The spectral estimator sits on the second harmonic, sure of itself, from step 5.
            if i >= 5 {
                row[HrMethod::Spectral.index()] = Some(HrEstimate {
                    bpm: 140.0,
                    confidence: 0.95,
                });
            }
            row
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    for i in 0..30 {
        assert!(
            (track.bpm[i] - 70.0).abs() < 1.0,
            "step {i}: {:.1} bpm",
            track.bpm[i]
        );
        assert_eq!(track.accepted[i], if i >= 5 { 3 } else { 4 }, "step {i}");
    }
}

#[test]
fn the_track_restarts_when_every_estimator_moves_away_together() {
    let options = TrackerOptions::default();
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, options).unwrap();
    let times: Vec<f64> = (0..30).map(|i| i as f64).collect();
    // A wrong start (say, a cadence) for 12 s, then all four agree on 112 bpm.
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..30)
        .map(|i| all(if i < 12 { 70.0 } else { 112.0 }, 0.8))
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    assert!((track.bpm[8] - 70.0).abs() < 1.0, "{:.1}", track.bpm[8]);
    // Rejected while the track waits to see whether the jump lasts...
    assert_eq!(track.accepted[12], 0);
    assert_eq!(track.accepted[12 + options.reacquire_after - 1], 4);
    // ...and then it is on the new rate, not half-way.
    for i in 12 + options.reacquire_after..30 {
        assert!(
            (track.bpm[i] - 112.0).abs() < 1.0,
            "step {i}: {:.1} bpm",
            track.bpm[i]
        );
    }
}

#[test]
fn a_silent_step_ends_the_run_of_rejections() {
    let options = TrackerOptions::default();
    assert_eq!(options.reacquire_after, 3);
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, options).unwrap();
    let times: Vec<f64> = (0..30).map(|i| i as f64).collect();
    // 70 bpm, two steps at 112, one step with nothing, then 112 for good.
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..30)
        .map(|i| match i {
            0..12 => all(70.0, 0.8),
            14 => [None; 4],
            _ => all(112.0, 0.8),
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    // The two steps before the silence do not count towards the three in a row.
    assert_eq!(track.accepted[15], 0);
    assert_eq!(track.accepted[16], 0);
    assert_eq!(track.accepted[17], 4);
}

#[test]
fn a_vague_estimate_that_passes_the_gate_does_not_keep_a_wrong_track() {
    let options = TrackerOptions::default();
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, options).unwrap();
    let times: Vec<f64> = (0..40).map(|i| i as f64).collect();
    // The track starts on twice the pulse. Then three estimators settle on the pulse, and the
    // fourth stays vague: so vague that the gate lets it in from 80 bpm away.
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..40)
        .map(|i| {
            if i < 12 {
                all(180.0, 0.7)
            } else {
                let mut row = all(90.0, 0.7);
                row[0] = Some(HrEstimate {
                    bpm: 100.0,
                    confidence: 0.2,
                });
                row
            }
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    for i in 12 + options.reacquire_after..40 {
        assert!(
            (track.bpm[i] - 90.0).abs() < 2.0,
            "step {i}: {:.1} bpm",
            track.bpm[i]
        );
    }
}

#[test]
fn one_estimator_left_on_the_old_rate_does_not_keep_the_track_there() {
    let options = TrackerOptions::default();
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, options).unwrap();
    let times: Vec<f64> = (0..40).map(|i| i as f64).collect();
    // Twice the pulse at first; then three estimators find the pulse and the ridge estimator
    // stays on the harmonic.
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..40)
        .map(|i| {
            if i < 12 {
                all(180.0, 0.7)
            } else {
                let mut row = all(90.0, 0.7);
                row[HrMethod::Ridge.index()] = Some(HrEstimate {
                    bpm: 181.0,
                    confidence: 0.5,
                });
                row
            }
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    for i in 12 + options.reacquire_after..40 {
        assert!(
            (track.bpm[i] - 90.0).abs() < 2.0,
            "step {i}: {:.1} bpm",
            track.bpm[i]
        );
    }
}

#[test]
fn fusing_two_methods_with_a_plan_of_four_can_still_restart() {
    let options = TrackerOptions::default();
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, options).unwrap();
    let times: Vec<f64> = (0..30).map(|i| i as f64).collect();
    // Only two of the four slots carry estimates; both jump from 70 to 112 bpm.
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..30)
        .map(|i| {
            let mut row = all(if i < 12 { 70.0 } else { 112.0 }, 0.8);
            row[0] = None;
            row[2] = None;
            row
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    for i in 12 + options.reacquire_after..30 {
        assert!(
            (track.bpm[i] - 112.0).abs() < 1.0,
            "step {i}: {:.1} bpm",
            track.bpm[i]
        );
    }
}

#[test]
fn the_track_holds_through_silence_and_says_it_is_less_sure() {
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    let times: Vec<f64> = (0..40).map(|i| i as f64).collect();
    let estimates: Vec<[Option<HrEstimate>; 4]> = (0..40)
        .map(|i| {
            if (15..25).contains(&i) {
                // Low-confidence junk and nothing else.
                let mut row = [None; 4];
                row[1] = Some(HrEstimate {
                    bpm: 150.0,
                    confidence: 0.05,
                });
                row
            } else {
                all(64.0 + 0.2 * i as f64, 0.9)
            }
        })
        .collect();
    let track = tracker.fuse(&times, &estimates).unwrap();
    for i in 0..40 {
        let expected = 64.0 + 0.2 * i as f64;
        assert!(
            (track.bpm[i] - expected).abs() < 1.5,
            "step {i}: {:.1} bpm, expected {expected:.1}",
            track.bpm[i]
        );
    }
    assert!(track.sigma[20] > 2.0 * track.sigma[5]);
    assert_eq!(track.accepted[20], 0);
    assert_eq!(track.bpm_at(-3.0), Some(track.bpm[0]));
    assert_eq!(track.bpm_at(100.0), Some(track.bpm[39]));
    let between = track.bpm_at(4.5).unwrap();
    assert!((between - 0.5 * (track.bpm[4] + track.bpm[5])).abs() < 1e-9);
}

#[test]
fn nothing_usable_gives_an_undefined_track() {
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    let times = [0.0, 1.0, 2.0];
    let track = tracker.fuse(&times, &[[None; 4]; 3]).unwrap();
    assert!(track.bpm.iter().all(|v| v.is_nan()));
    assert_eq!(track.mean_bpm(), None);
    assert_eq!(track.bpm_at(1.0), None);
}

#[test]
fn single_estimator_tracker_works() {
    let (pulse, truth) = clean_pulse(96.0);
    let tracker = Stillbeat::make_hr_tracker_f64(
        RATE,
        TrackerOptions {
            methods: HrMethods {
                peaks: false,
                spectral: true,
                cepstral: false,
                ridge: false,
            },
            ..TrackerOptions::default()
        },
    )
    .unwrap();
    let track = tracker.track(&pulse).unwrap();
    assert!((track.mean_bpm().unwrap() - mean(&truth)).abs() < 1.5);
    assert!(
        track
            .estimates
            .iter()
            .all(|e| e[0].is_none() && e[1].is_some())
    );
}

#[test]
fn bad_input_is_a_typed_error() {
    let tracker = Stillbeat::make_hr_tracker_f64(RATE, TrackerOptions::default()).unwrap();
    assert!(matches!(
        tracker.track(&[0.0; 100]),
        Err(StillbeatError::SignalTooShort {
            len: 100,
            required: 240
        })
    ));
    let mut bad = vec![0.1; 300];
    bad[17] = f64::NAN;
    assert!(matches!(
        tracker.track(&bad),
        Err(StillbeatError::NonFinite { .. })
    ));
    assert!(matches!(
        tracker.fuse(&[0.0, 1.0], &[[None; 4]; 3]),
        Err(StillbeatError::TimestampsMismatch { .. })
    ));
    assert!(matches!(
        tracker.fuse(&[0.0, 0.0], &[[None; 4]; 2]),
        Err(StillbeatError::NonMonotonicTimestamps { .. })
    ));
    for options in [
        TrackerOptions {
            window: 0.0,
            ..TrackerOptions::default()
        },
        TrackerOptions {
            methods: HrMethods {
                peaks: false,
                spectral: false,
                cepstral: false,
                ridge: false,
            },
            ..TrackerOptions::default()
        },
        TrackerOptions {
            band: HrBand {
                min_bpm: 90.0,
                max_bpm: 60.0,
            },
            ..TrackerOptions::default()
        },
    ] {
        assert!(matches!(
            Stillbeat::make_hr_tracker_f64(RATE, options),
            Err(StillbeatError::InvalidParameter { .. })
        ));
    }
    // A window that cannot hold two beats of the slowest rate.
    assert!(
        Stillbeat::make_hr_estimator_f64(HrMethod::Peaks, RATE, 20, HrBand::default()).is_err()
    );
}
