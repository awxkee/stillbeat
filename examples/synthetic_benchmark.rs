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
//! Runs every canceller over the synthetic scenarios and prints how the signal-to-noise ratio
//! and the heart-rate error change, averaged over several renderings of each scenario.
//!
//! `cargo run --release --example synthetic_benchmark`
use stillbeat::synthetic::{Evaluation, Scenario};
use stillbeat::{CancellerKind, KalmanOptions, NlmsOptions, PipelineOptions, RlsOptions};

const SEEDS: u64 = 8;

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values
        .filter(|v| v.is_finite())
        .fold((0f64, 0usize), |(s, c), v| (s + v, c + 1));
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

fn main() {
    let scenarios = [
        ("linear", Scenario::linear()),
        ("drifting", Scenario::drifting()),
        ("cadence", Scenario::cadence()),
        ("nonlinear", Scenario::nonlinear()),
        ("cardiac leak", Scenario::cardiac_leak()),
        ("fast pulse", Scenario::fast_pulse()),
        ("still", Scenario::still()),
    ];
    let cancellers = [
        ("NLMS", CancellerKind::Nlms(NlmsOptions::default())),
        ("RLS", CancellerKind::Rls(RlsOptions::default())),
        ("Kalman", CancellerKind::Kalman(KalmanOptions::default())),
    ];
    println!("Mean over {SEEDS} renderings of each scenario. SNR in dB against the true pulse,");
    println!("heart-rate error in bpm (mean absolute), times in seconds of a 60 s recording.");
    println!();
    println!(
        "| {:<12} | {:<6} | {:>13} | {:>13} | {:>11} | {:>11} | {:>6} | {:>7} | {:>9} | {:>8} |",
        "scenario",
        "method",
        "SNR",
        "SNR in motion",
        "HR error",
        "in motion",
        "motion",
        "bad",
        "recovered",
        "left bad"
    );
    println!(
        "|{:-<14}|{:-<8}|{:->15}|{:->15}|{:->13}|{:->13}|{:->8}|{:->9}|{:->11}|{:->10}|",
        "", "", "", "", "", "", "", "", "", ""
    );
    for (name, scenario) in scenarios.iter() {
        let recordings: Vec<_> = (0..SEEDS)
            .map(|k| scenario.clone().with_seed(scenario.seed + k).generate())
            .collect();
        for (method, canceller) in cancellers.iter() {
            let runs: Vec<Evaluation> = recordings
                .iter()
                .map(|r| {
                    r.evaluate(PipelineOptions {
                        canceller: *canceller,
                        ..PipelineOptions::default()
                    })
                    .unwrap()
                })
                .collect();
            let m = |f: &dyn Fn(&Evaluation) -> f64| mean(runs.iter().map(f));
            // Not a number where a scenario has no motion to measure in.
            let m = |f: &dyn Fn(&Evaluation) -> f64| {
                let v = m(f);
                if v.is_finite() {
                    format!("{v:.1}")
                } else {
                    "–".to_string()
                }
            };
            println!(
                "| {:<12} | {:<6} | {:>5} → {:>5} | {:>5} → {:>5} | {:>4} → {:>4} | {:>4} → {:>4} | {:>6} | {:>7} | {:>9} | {:>8} |",
                name,
                method,
                m(&|e| e.snr_before),
                m(&|e| e.snr_after),
                m(&|e| e.motion_snr_before),
                m(&|e| e.motion_snr_after),
                m(&|e| e.hr_error_before),
                m(&|e| e.hr_error_after),
                m(&|e| e.motion_hr_error_before),
                m(&|e| e.motion_hr_error_after),
                m(&|e| e.output.report.motion_seconds),
                m(&|e| e.output.report.corrupted_before_seconds),
                m(&|e| e.output.report.recovered_seconds),
                m(&|e| e.output.report.corrupted_seconds),
            );
        }
    }
}
