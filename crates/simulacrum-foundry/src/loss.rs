//! Deterministic Perceptual Audio Distance Stack:
//! - Log-Frequency ERB / Constant-Q Filterbank Envelope Loss (48 perceptual bands, 35 Hz..16 kHz)
//! - Multi-Resolution STFT Log-Magnitude + Spectral Convergence Loss (`256`, `1024`, `2048` Hann windows)
//! - Fine Temporal RMS Trajectory + Stereo Width (`Side/Mid`) Loss

use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::oracle::StereoBuffer;

pub const NUM_ERB_BANDS: usize = 48;

/// Objective multi-metric evaluation report between a target render and a cloned render.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PerceptualMetrics {
    /// Combined optimization objective (lower is better; `0.0` = identical).
    pub total_loss: f32,
    /// Multi-resolution log-spectral distance in dB (lower is better; < 3.5 dB is a strong timbre match).
    pub multi_res_stft_db: f32,
    /// ERB/Gammatone perceptual band envelope distance in dB (lower is better).
    pub erb_envelope_db: f32,
    /// Cosine similarity of time-averaged ERB spectral timbre profile (`0.0..=1.0`, higher is better).
    pub timbre_cosine_sim: f32,
    /// Temporal amplitude envelope Pearson correlation (`-1.0..=1.0`, higher is better).
    pub envelope_correlation: f32,
    /// Difference in stereo Side/Mid ratio.
    pub stereo_width_error: f32,
}

#[derive(Clone)]
struct ScaleAnalyzer {
    win_size: usize,
    hop_size: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    /// Sparse triangular band weights mapping FFT bins -> `NUM_ERB_BANDS`.
    band_bins: Vec<Vec<(usize, f32)>>,
}

impl ScaleAnalyzer {
    fn new(
        planner: &mut FftPlanner<f32>,
        sample_rate: f32,
        win_size: usize,
        hop_size: usize,
    ) -> Self {
        let fft = planner.plan_fft_forward(win_size);
        let window: Vec<f32> = (0..win_size)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / win_size as f32).cos()))
            .collect();

        // Log/ERB-spaced center frequencies from 35 Hz to min(16000, 0.45*sr)
        let f_min = 35.0f32;
        let f_max = (sample_rate * 0.44).min(16_000.0);
        let erb_scale = |f: f32| 21.4 * (1.0 + 0.00437 * f).log10();
        let inv_erb = |e: f32| (10.0f32.powf(e / 21.4) - 1.0) / 0.00437;

        let e_min = erb_scale(f_min);
        let e_max = erb_scale(f_max);
        let mut edges = Vec::with_capacity(NUM_ERB_BANDS + 2);
        for i in 0..(NUM_ERB_BANDS + 2) {
            let frac = i as f32 / (NUM_ERB_BANDS + 1) as f32;
            edges.push(inv_erb(e_min + frac * (e_max - e_min)));
        }

        let nyq_bins = win_size / 2 + 1;
        let bin_hz = sample_rate / win_size as f32;
        let mut band_bins = Vec::with_capacity(NUM_ERB_BANDS);

        for b in 0..NUM_ERB_BANDS {
            let f_lo = edges[b];
            let f_mid = edges[b + 1];
            let f_hi = edges[b + 2];
            let mut weights = Vec::new();
            let mut w_sum = 0.0f32;

            for bin in 1..nyq_bins {
                let f = bin as f32 * bin_hz;
                let w = if f >= f_lo && f <= f_mid {
                    (f - f_lo) / (f_mid - f_lo).max(1.0)
                } else if f > f_mid && f <= f_hi {
                    (f_hi - f) / (f_hi - f_mid).max(1.0)
                } else {
                    0.0
                };
                if w > 1e-3 {
                    weights.push((bin, w));
                    w_sum += w;
                }
            }
            if weights.is_empty() {
                let nearest = ((f_mid / bin_hz).round() as usize).clamp(1, nyq_bins - 1);
                weights.push((nearest, 1.0));
                w_sum = 1.0;
            }
            for (_, w) in &mut weights {
                *w /= w_sum;
            }
            band_bins.push(weights);
        }

        Self {
            win_size,
            hop_size,
            fft,
            window,
            band_bins,
        }
    }

    /// Computes `[frame][band]` log-ERB energies (in dB) and mean log-bin spectrum.
    fn extract(&self, mono: &[f32]) -> (Vec<[f32; NUM_ERB_BANDS]>, Vec<f32>) {
        let nyq_bins = self.win_size / 2 + 1;
        let num_frames = if mono.len() <= self.win_size {
            1
        } else {
            (mono.len() - self.win_size) / self.hop_size + 1
        };

        let mut buf = vec![Complex::new(0.0f32, 0.0f32); self.win_size];
        let mut erb_frames = Vec::with_capacity(num_frames);
        let mut mean_bin_mag = vec![0.0f32; nyq_bins];
        let norm = 2.0 / (self.win_size as f32);

        for f_idx in 0..num_frames {
            let start = f_idx * self.hop_size;
            for i in 0..self.win_size {
                let s = mono.get(start + i).copied().unwrap_or(0.0);
                buf[i] = Complex::new(s * self.window[i], 0.0);
            }
            self.fft.process(&mut buf);

            let mut mags = vec![0.0f32; nyq_bins];
            for bin in 0..nyq_bins {
                let m = buf[bin].norm() * norm;
                mags[bin] = m;
                mean_bin_mag[bin] += m;
            }

            let mut band_db = [0.0f32; NUM_ERB_BANDS];
            for (b, bins) in self.band_bins.iter().enumerate() {
                let mut e = 0.0f32;
                for &(bin, w) in bins {
                    e += mags[bin] * w;
                }
                // Floor at -72 dB so silent bins don't dominate gradients/CMA-ES
                band_db[b] = 20.0 * (e + 2.5e-4).log10();
            }
            erb_frames.push(band_db);
        }

        let inv_f = 1.0 / (num_frames as f32);
        for m in &mut mean_bin_mag {
            *m *= inv_f;
        }
        (erb_frames, mean_bin_mag)
    }
}

/// Thread-safe reusable perceptual analyzer.
#[derive(Clone)]
pub struct PerceptualAnalyzer {
    scales: Vec<ScaleAnalyzer>,
    env_hop: usize,
}

/// Precomputed perceptual features of a target audio buffer for fast inner-loop comparison.
#[derive(Clone)]
pub struct PrecomputedTarget {
    scale_erb: Vec<Vec<[f32; NUM_ERB_BANDS]>>,
    scale_mean_bins: Vec<Vec<f32>>,
    mean_erb_linear: [f32; NUM_ERB_BANDS],
    rms_env: Vec<f32>,
    stereo_ratio: f32,
    overall_rms: f32,
}

impl PrecomputedTarget {
    pub fn mean_erb_at(&self, band: usize) -> f32 {
        self.mean_erb_linear.get(band).copied().unwrap_or(0.0)
    }
}

impl PerceptualAnalyzer {
    pub fn new(sample_rate: f32) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let scales = vec![
            ScaleAnalyzer::new(&mut planner, sample_rate, 256, 128),
            ScaleAnalyzer::new(&mut planner, sample_rate, 1024, 384),
            ScaleAnalyzer::new(&mut planner, sample_rate, 2048, 768),
        ];
        let env_hop = ((0.010 * sample_rate) as usize).max(64);
        Self { scales, env_hop }
    }

    fn compute_rms_env(&self, mono: &[f32]) -> Vec<f32> {
        mono.chunks(self.env_hop)
            .map(|c| {
                let e: f32 = c.iter().map(|x| x * x).sum();
                (e / c.len().max(1) as f32).sqrt()
            })
            .collect()
    }

    pub fn prepare_target(&self, buf: &StereoBuffer) -> PrecomputedTarget {
        let mono = buf.mono();
        let mut scale_erb = Vec::with_capacity(self.scales.len());
        let mut scale_mean_bins = Vec::with_capacity(self.scales.len());

        for sc in &self.scales {
            let (erb, bins) = sc.extract(&mono);
            scale_erb.push(erb);
            scale_mean_bins.push(bins);
        }

        // Mean linear ERB profile from mid-resolution scale (1024)
        let mut mean_erb_linear = [0.0f32; NUM_ERB_BANDS];
        if let Some(mid) = scale_erb.get(1) {
            for frame in mid {
                for b in 0..NUM_ERB_BANDS {
                    mean_erb_linear[b] += 10.0f32.powf(frame[b] / 20.0);
                }
            }
            let inv = 1.0 / (mid.len().max(1) as f32);
            for v in &mut mean_erb_linear {
                *v *= inv;
            }
        }

        PrecomputedTarget {
            scale_erb,
            scale_mean_bins,
            mean_erb_linear,
            rms_env: self.compute_rms_env(&mono),
            stereo_ratio: buf.stereo_side_mid_ratio(),
            overall_rms: buf.rms(),
        }
    }

    pub fn compare(
        &self,
        target: &PrecomputedTarget,
        candidate: &StereoBuffer,
    ) -> PerceptualMetrics {
        let cand_feat = self.prepare_target(candidate);

        let mut erb_db_sum = 0.0f32;
        let mut erb_count = 0usize;
        let mut stft_db_sum = 0.0f32;
        let mut stft_count = 0usize;

        for s_idx in 0..self.scales.len() {
            let t_frames = &target.scale_erb[s_idx];
            let c_frames = &cand_feat.scale_erb[s_idx];
            let nf = t_frames.len().min(c_frames.len());
            for f in 0..nf {
                for b in 0..NUM_ERB_BANDS {
                    // Perceptual ear weighting: slightly emphasize fundamental & midrange (80 Hz..6 kHz)
                    let weight = if (4..40).contains(&b) { 1.15 } else { 0.75 };
                    erb_db_sum += (t_frames[f][b] - c_frames[f][b]).abs() * weight;
                    erb_count += 1;
                }
            }

            let t_bins = &target.scale_mean_bins[s_idx];
            let c_bins = &cand_feat.scale_mean_bins[s_idx];
            let nb = t_bins.len().min(c_bins.len());
            for bin in 1..nb {
                let t_db = 20.0 * (t_bins[bin] + 2.5e-4).log10();
                let c_db = 20.0 * (c_bins[bin] + 2.5e-4).log10();
                stft_db_sum += (t_db - c_db).abs();
                stft_count += 1;
            }
        }

        let erb_envelope_db = erb_db_sum / (erb_count.max(1) as f32);
        let multi_res_stft_db = stft_db_sum / (stft_count.max(1) as f32);

        // Cosine similarity of mean ERB spectral profile
        let mut dot = 0.0f32;
        let mut nt = 0.0f32;
        let mut nc = 0.0f32;
        for b in 0..NUM_ERB_BANDS {
            let tv = target.mean_erb_linear[b];
            let cv = cand_feat.mean_erb_linear[b];
            dot += tv * cv;
            nt += tv * tv;
            nc += cv * cv;
        }
        let timbre_cosine_sim = if nt > 1e-12 && nc > 1e-12 {
            (dot / (nt.sqrt() * nc.sqrt())).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Temporal envelope correlation + log-RMS L1
        let n_env = target.rms_env.len().min(cand_feat.rms_env.len()).max(1);
        let t_mean: f32 = target.rms_env[..n_env].iter().sum::<f32>() / n_env as f32;
        let c_mean: f32 = cand_feat.rms_env[..n_env].iter().sum::<f32>() / n_env as f32;
        let mut cov = 0.0f32;
        let mut vt = 0.0f32;
        let mut vc = 0.0f32;
        let mut env_db_err = 0.0f32;
        for i in 0..n_env {
            let dt = target.rms_env[i] - t_mean;
            let dc = cand_feat.rms_env[i] - c_mean;
            cov += dt * dc;
            vt += dt * dt;
            vc += dc * dc;
            let t_db = 20.0 * (target.rms_env[i] + 3e-4).log10();
            let c_db = 20.0 * (cand_feat.rms_env[i] + 3e-4).log10();
            env_db_err += (t_db - c_db).abs();
        }
        env_db_err /= n_env as f32;
        let envelope_correlation = if vt > 1e-10 && vc > 1e-10 {
            (cov / (vt.sqrt() * vc.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let stereo_width_error = (target.stereo_ratio - cand_feat.stereo_ratio).abs();
        let loudness_db_err = (20.0 * (target.overall_rms + 1e-4).log10()
            - 20.0 * (cand_feat.overall_rms + 1e-4).log10())
        .abs();

        let total_loss = erb_envelope_db * 0.50
            + multi_res_stft_db * 0.25
            + env_db_err * 0.25
            + (1.0 - timbre_cosine_sim) * 8.0
            + (1.0 - envelope_correlation.max(0.0)) * 4.0
            + stereo_width_error * 5.0
            + loudness_db_err * 0.35;

        PerceptualMetrics {
            total_loss,
            multi_res_stft_db,
            erb_envelope_db,
            timbre_cosine_sim,
            envelope_correlation,
            stereo_width_error,
        }
    }
}
