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
use std::sync::Arc;
use stillbeat::synthetic::Rng;
use stillbeat::{
    Canceller, CancellerOptions, KalmanOptions, NlmsOptions, ReferenceFrame, RlsOptions, Stillbeat,
    StillbeatError, Warmup,
};

const CHANNELS: usize = 3;
const TAPS: usize = 6;
const LEAD: usize = 2;

fn shape() -> CancellerOptions {
    CancellerOptions {
        channels: CHANNELS,
        taps: TAPS,
        lead: LEAD,
        warmup: Warmup::None,
    }
}

fn all_f64(
    options: CancellerOptions,
) -> Vec<(&'static str, Arc<dyn Canceller<f64> + Send + Sync>)> {
    vec![
        (
            "nlms",
            Stillbeat::make_nlms_f64(options, NlmsOptions::default()).unwrap(),
        ),
        (
            "rls",
            Stillbeat::make_rls_f64(options, RlsOptions::default()).unwrap(),
        ),
        (
            "kalman",
            Stillbeat::make_kalman_f64(options, KalmanOptions::default()).unwrap(),
        ),
    ]
}

/// A reference, a known FIR per channel (with taps on both sides of the primary sample), the
/// artifact it makes and a "pulse" the reference knows nothing about.
struct Problem {
    reference: Vec<f64>,
    weights: Vec<f64>,
    artifact: Vec<f64>,
    pulse: Vec<f64>,
}

fn problem(n: usize, seed: u64) -> Problem {
    let mut rng = Rng::new(seed);
    // Coloured reference: first-order low-pass of white noise, mildly correlated channels.
    let mut reference = vec![0f64; n * CHANNELS];
    let mut state = [0f64; CHANNELS];
    for row in reference.as_chunks_mut::<CHANNELS>().0 {
        let common = rng.normal();
        for (c, v) in row.iter_mut().enumerate() {
            state[c] += 0.4 * (rng.normal() + 0.5 * common - state[c]);
            *v = 2.0 * state[c];
        }
    }
    let weights: Vec<f64> = (0..CHANNELS * TAPS).map(|_| rng.range(-1.0, 1.0)).collect();
    let artifact: Vec<f64> = (0..n)
        .map(|i| {
            let mut acc = 0.0;
            for c in 0..CHANNELS {
                for tap in 0..TAPS {
                    let row = i as isize + LEAD as isize - tap as isize;
                    if row >= 0 && (row as usize) < n {
                        acc += weights[c * TAPS + tap] * reference[row as usize * CHANNELS + c];
                    }
                }
            }
            acc
        })
        .collect();
    let pulse: Vec<f64> = (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * 1.2 * i as f64 / 30.0).sin() + 0.02 * rng.normal())
        .collect();
    Problem {
        reference,
        weights,
        artifact,
        pulse,
    }
}

fn snr_db(truth: &[f64], estimate: &[f64]) -> f64 {
    let signal: f64 = truth.iter().map(|v| v * v).sum();
    let noise: f64 = truth
        .iter()
        .zip(estimate)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    10.0 * (signal / noise).log10()
}

#[test]
fn every_canceller_recovers_the_pulse() {
    let n = 3000;
    let p = problem(n, 7);
    let primary: Vec<f64> = p
        .pulse
        .iter()
        .zip(&p.artifact)
        .map(|(s, m)| s + m)
        .collect();
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    let before = snr_db(&p.pulse[1000..], &primary[1000..]);
    assert!(
        before < -3.0,
        "the artifact should dominate, got {before} dB"
    );
    for (name, canceller) in all_f64(shape()) {
        let out = canceller.execute(&primary, &frame).unwrap();
        let after = snr_db(&p.pulse[1000..], &out.cleaned[1000..]);
        // The pulse itself jitters the weights. For RLS the excess error is about
        // size / (2 × memory) of the pulse power: 18 / 240 here, an 11 dB ceiling. NLMS is
        // further limited by slow modes of a coloured, correlated reference.
        let needed = if name == "nlms" { 4.0 } else { 8.0 };
        println!("{name}: {before:.1} dB -> {after:.1} dB");
        assert!(after > needed, "{name}: {before:.1} dB -> {after:.1} dB");
        assert_eq!(out.resets, 0, "{name}");
        assert_eq!(out.adapted, n, "{name}");
        // cleaned + artifact is the primary, exactly.
        for i in 0..n {
            assert!((out.cleaned[i] + out.artifact[i] - primary[i]).abs() < 1e-12);
        }
    }
}

#[test]
fn rls_identifies_the_weights_without_a_pulse() {
    let n = 1500;
    let p = problem(n, 11);
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    let rls = Stillbeat::make_rls_f64(
        shape(),
        RlsOptions {
            forgetting: 0.999,
            delta: 1e-3,
            ..Default::default()
        },
    )
    .unwrap();
    let out = rls.execute(&p.artifact, &frame).unwrap();
    for (got, want) in out.weights.iter().zip(&p.weights) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
    let residual = out.cleaned[500..].iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(residual < 1e-3, "{residual}");
}

#[test]
fn rls_with_default_options_converges_on_a_small_reference() {
    // A reference in physical units (0.05 RMS, an accelerometer in g) and an artifact to match.
    // The matrix has to grow to about 1 / (memory x 0.0025) per weight; a ceiling tied to the
    // starting value would hold it far below that.
    let n = 6000;
    let p = problem(n, 17);
    let reference: Vec<f64> = p.reference.iter().map(|v| v * 0.05).collect();
    let frame = ReferenceFrame::borrowed(&reference, CHANNELS);
    let rls = Stillbeat::make_rls_f64(shape(), RlsOptions::default()).unwrap();
    let out = rls.execute(&p.artifact, &frame).unwrap();
    assert_eq!(out.resets, 0);
    let power = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let left = power(&out.cleaned[n - 1000..]) / power(&p.artifact[n - 1000..]);
    assert!(left < 1e-3, "{left}");
    // The same run with the ceiling at the starting value, as it used to be, falls short.
    let capped = Stillbeat::make_rls_f64(
        shape(),
        RlsOptions {
            max_variance: 0.1,
            ..Default::default()
        },
    )
    .unwrap()
    .execute(&p.artifact, &frame)
    .unwrap();
    let capped = power(&capped.cleaned[n - 1000..]) / power(&p.artifact[n - 1000..]);
    assert!(capped > 10.0 * left.max(1e-6), "{capped} vs {left}");
}

#[test]
fn backward_warmup_removes_the_convergence_transient() {
    let n = 1200;
    let p = problem(n, 13);
    let primary: Vec<f64> = p
        .pulse
        .iter()
        .zip(&p.artifact)
        .map(|(s, m)| s + m)
        .collect();
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    for (name, cold) in all_f64(shape()) {
        let warm = all_f64(CancellerOptions {
            warmup: Warmup::Backward,
            ..shape()
        })
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap()
        .1;
        let cold = snr_db(
            &p.pulse[..60],
            &cold.execute(&primary, &frame).unwrap().cleaned[..60],
        );
        let warm = snr_db(
            &p.pulse[..60],
            &warm.execute(&primary, &frame).unwrap().cleaned[..60],
        );
        assert!(
            warm > cold + 3.0,
            "{name}: cold {cold:.1} dB, warm {warm:.1} dB"
        );
    }
}

#[test]
fn streaming_matches_batch() {
    let n = 700;
    let p = problem(n, 17);
    let primary: Vec<f64> = p
        .pulse
        .iter()
        .zip(&p.artifact)
        .map(|(s, m)| s + m)
        .collect();
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    let mut rng = Rng::new(3);
    let gate: Vec<f64> = (0..n)
        .map(|i| {
            if (i / 90) % 3 == 2 {
                rng.range(0.0, 0.4)
            } else {
                1.0
            }
        })
        .collect();
    for (name, canceller) in all_f64(shape()) {
        let batch = canceller.execute_gated(&primary, &frame, &gate).unwrap();
        let mut state = canceller.make_state().unwrap();
        let mut cleaned = Vec::with_capacity(n);
        for i in 0..n {
            let step = canceller
                .process(&mut state, primary[i], frame.row(i), gate[i])
                .unwrap();
            assert_eq!(step.is_none(), i < LEAD, "{name}");
            cleaned.extend(step.map(|s| s.cleaned));
        }
        cleaned.extend(canceller.finish(&mut state).iter().map(|s| s.cleaned));
        assert_eq!(cleaned.len(), n);
        for i in 0..n {
            assert!(
                (cleaned[i] - batch.cleaned[i]).abs() < 1e-9,
                "{name} at {i}: {} vs {}",
                cleaned[i],
                batch.cleaned[i]
            );
        }
        assert_eq!(state.adapted(), batch.adapted, "{name}");
        for (a, b) in state.weights().iter().zip(&batch.weights) {
            assert!((a - b).abs() < 1e-9, "{name}");
        }
    }
}

#[test]
fn closed_gate_passes_the_primary_and_freezes_the_weights() {
    let n = 600;
    let p = problem(n, 19);
    let primary: Vec<f64> = p
        .pulse
        .iter()
        .zip(&p.artifact)
        .map(|(s, m)| s + m)
        .collect();
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    let gate: Vec<f64> = (0..n).map(|i| if i < 300 { 1.0 } else { 0.0 }).collect();
    for (name, canceller) in all_f64(shape()) {
        let out = canceller.execute_gated(&primary, &frame, &gate).unwrap();
        assert_eq!(out.adapted, 300, "{name}");
        assert_eq!(&out.cleaned[300..], &primary[300..], "{name}");
    }
}

#[test]
fn f32_agrees_with_f64() {
    let n = 1500;
    let p = problem(n, 23);
    let primary: Vec<f64> = p
        .pulse
        .iter()
        .zip(&p.artifact)
        .map(|(s, m)| s + m)
        .collect();
    let primary32: Vec<f32> = primary.iter().map(|&v| v as f32).collect();
    let reference32: Vec<f32> = p.reference.iter().map(|&v| v as f32).collect();
    let frame = ReferenceFrame::borrowed(&p.reference, CHANNELS);
    let frame32 = ReferenceFrame::borrowed(&reference32, CHANNELS);
    let singles: Vec<(&str, Arc<dyn Canceller<f32> + Send + Sync>)> = vec![
        (
            "nlms",
            Stillbeat::make_nlms_f32(shape(), NlmsOptions::default()).unwrap(),
        ),
        (
            "rls",
            Stillbeat::make_rls_f32(shape(), RlsOptions::default()).unwrap(),
        ),
        (
            "kalman",
            Stillbeat::make_kalman_f32(shape(), KalmanOptions::default()).unwrap(),
        ),
    ];
    for ((name, double), (_, single)) in all_f64(shape()).into_iter().zip(singles) {
        let a = double.execute(&primary, &frame).unwrap();
        let b = single.execute(&primary32, &frame32).unwrap();
        assert_eq!(b.resets, 0, "{name}");
        let worst = a
            .cleaned
            .iter()
            .zip(&b.cleaned)
            .fold(0f64, |m, (x, y)| m.max((x - *y as f64).abs()));
        assert!(worst < 2e-2, "{name}: f32 and f64 differ by {worst}");
    }
}

/// Minutes of data in which motion comes and goes. Conventional RLS in f32 loses the symmetry
/// of its matrix and blows up, or winds up while the reference is silent; this must not.
#[test]
fn long_run_with_silent_reference_stays_bounded() {
    let n = 120_000;
    let mut rng = Rng::new(29);
    let mut reference = vec![0f32; n * CHANNELS];
    let mut state = [0f64; CHANNELS];
    for (i, row) in reference
        .as_chunks_mut::<CHANNELS>()
        .0
        .iter_mut()
        .enumerate()
    {
        // 20 s of motion, 40 s of a silent reference (sensor noise only), repeating.
        let moving = (i / 600) % 3 == 0;
        for (c, v) in row.iter_mut().enumerate() {
            state[c] += 0.4 * (rng.normal() - state[c]);
            *v = if moving {
                2.0 * state[c] as f32
            } else {
                1e-4 * rng.normal() as f32
            };
        }
    }
    let primary: Vec<f32> = (0..n)
        .map(|i| {
            let pulse = (2.0 * std::f64::consts::PI * 1.2 * i as f64 / 30.0).sin();
            let row = &reference[i * CHANNELS..(i + 1) * CHANNELS];
            (pulse + 0.8 * row[0] as f64 - 0.5 * row[2] as f64) as f32
        })
        .collect();
    let frame = ReferenceFrame::borrowed(&reference, CHANNELS);
    let options = CancellerOptions { lead: 0, ..shape() };
    let plans: Vec<(&str, Arc<dyn Canceller<f32> + Send + Sync>)> = vec![
        (
            "nlms",
            Stillbeat::make_nlms_f32(options, NlmsOptions::default()).unwrap(),
        ),
        (
            "rls",
            Stillbeat::make_rls_f32(
                options,
                RlsOptions {
                    forgetting: 0.98,
                    delta: 1e-2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ),
        (
            "kalman",
            Stillbeat::make_kalman_f32(options, KalmanOptions::default()).unwrap(),
        ),
    ];
    for (name, canceller) in plans {
        let out = canceller.execute(&primary, &frame).unwrap();
        assert_eq!(out.resets, 0, "{name}");
        assert!(out.cleaned.iter().all(|v| v.is_finite()), "{name}");
        assert!(
            out.weights.iter().all(|w| w.is_finite() && w.abs() < 50.0),
            "{name}: {:?}",
            out.weights
        );
        // The last motion stretch is still cancelled: residual close to the unit pulse.
        let from = n - 1800 + 300;
        let tail = &out.cleaned[from..n - 1200];
        let rms =
            (tail.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / tail.len() as f64).sqrt();
        assert!((0.5..1.0).contains(&rms), "{name}: residual RMS {rms}");
        // Silence in the reference leaves the pulse alone.
        // (Skipping the rows whose regressor still holds the end of the motion.)
        let quiet = &out.cleaned[n - 600 + TAPS..];
        let quiet_truth = &primary[n - 600 + TAPS..];
        let worst = quiet
            .iter()
            .zip(quiet_truth)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 0.05, "{name}: {worst}");
    }
}

#[test]
fn bad_input_is_a_typed_error() {
    let rls = Stillbeat::make_rls_f64(shape(), RlsOptions::default()).unwrap();
    let primary = vec![0.0; 10];
    let reference = vec![0.0; 10 * CHANNELS];
    assert_eq!(
        rls.execute(
            &primary,
            &ReferenceFrame::borrowed(&reference[..27], CHANNELS)
        )
        .unwrap_err(),
        StillbeatError::ReferenceLengthMismatch {
            expected: 10,
            got: 9
        }
    );
    assert_eq!(
        rls.execute(&primary, &ReferenceFrame::borrowed(&reference[..20], 2))
            .unwrap_err(),
        StillbeatError::ChannelsMismatch {
            expected: CHANNELS,
            got: 2
        }
    );
    let mut bad = primary.clone();
    bad[4] = f64::NAN;
    assert_eq!(
        rls.execute(&bad, &ReferenceFrame::borrowed(&reference, CHANNELS))
            .unwrap_err(),
        StillbeatError::NonFinite {
            what: "primary",
            index: 4
        }
    );
    assert_eq!(
        rls.execute_gated(
            &primary,
            &ReferenceFrame::borrowed(&reference, CHANNELS),
            &[1.0; 3]
        )
        .unwrap_err(),
        StillbeatError::GateLengthMismatch {
            expected: 10,
            got: 3
        }
    );
    assert_eq!(
        Stillbeat::make_rls_f64(
            CancellerOptions {
                lead: TAPS,
                ..shape()
            },
            RlsOptions::default()
        )
        .err(),
        Some(StillbeatError::LeadOutOfRange {
            lead: TAPS,
            taps: TAPS
        })
    );
    assert!(
        Stillbeat::make_rls_f64(
            shape(),
            RlsOptions {
                forgetting: 1.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Stillbeat::make_nlms_f64(
            shape(),
            NlmsOptions {
                step: 2.5,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Stillbeat::make_kalman_f64(
            shape(),
            KalmanOptions {
                measurement_noise: 0.0,
                ..Default::default()
            }
        )
        .is_err()
    );
}

/// A canceller too large for memory says so instead of aborting the process.
#[test]
fn an_oversized_covariance_is_an_allocation_error() {
    // 6·10⁶ weights fit (48 MB); their covariance, 3.6·10¹³ entries (290 TB), does not.
    let options = CancellerOptions {
        channels: CHANNELS,
        taps: 2_000_000,
        lead: 0,
        warmup: Warmup::None,
    };
    let primary = vec![0.5f64; 16];
    let reference = vec![0.1f64; 16 * CHANNELS];
    let frame = ReferenceFrame::borrowed(&reference, CHANNELS);
    let cancellers = [
        (
            "rls",
            Stillbeat::make_rls_f64(options, RlsOptions::default()).unwrap(),
        ),
        (
            "kalman",
            Stillbeat::make_kalman_f64(options, KalmanOptions::default()).unwrap(),
        ),
    ];
    for (name, canceller) in cancellers {
        assert!(
            matches!(
                canceller.execute(&primary, &frame),
                Err(StillbeatError::Allocation(_))
            ),
            "{name}: execute"
        );
        assert!(
            matches!(canceller.make_state(), Err(StillbeatError::Allocation(_))),
            "{name}: make_state"
        );
    }
}
