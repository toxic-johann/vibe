use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;

const SAMPLE_RATE: f32 = 16000.0;
const FRAME_LEN: usize = 400; // 25ms at 16kHz
const FRAME_SHIFT: usize = 160; // 10ms at 16kHz
const FFT_SIZE: usize = 512;
const NUM_BINS: usize = FFT_SIZE / 2 + 1;
pub const NUM_MELS: usize = 80;
const LOW_FREQ: f32 = 20.0;
const HIGH_FREQ: f32 = 7600.0; // Nyquist (8000) - 400, Kaldi default
const PREEMPH: f32 = 0.97;

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Precomputed 80-dim Kaldi-compatible Fbank extractor (16kHz mono).
pub struct FbankExtractor {
    window: Vec<f32>,
    mel_filters: Vec<(usize, Vec<f32>)>,
}

impl FbankExtractor {
    pub fn new() -> Self {
        // Povey window: pow(0.5 - 0.5 * cos(2*pi*n/(N-1)), 0.85)
        let window: Vec<f32> = (0..FRAME_LEN)
            .map(|n| {
                let a = 2.0 * PI * (n as f32) / ((FRAME_LEN - 1) as f32);
                (0.5 - 0.5 * a.cos()).powf(0.85)
            })
            .collect();

        // Kaldi triangular Mel filterbank
        let mel_low = hz_to_mel(LOW_FREQ);
        let mel_high = hz_to_mel(HIGH_FREQ);
        let mel_delta = (mel_high - mel_low) / ((NUM_MELS + 1) as f32);
        let fft_bin_width = SAMPLE_RATE / (FFT_SIZE as f32);

        let mut mel_filters = Vec::with_capacity(NUM_MELS);
        for m in 0..NUM_MELS {
            let left_mel = mel_low + (m as f32) * mel_delta;
            let center_mel = mel_low + ((m + 1) as f32) * mel_delta;
            let right_mel = mel_low + ((m + 2) as f32) * mel_delta;

            let mut start_bin = None;
            let mut weights = Vec::new();
            for bin in 0..NUM_BINS {
                let freq = (bin as f32) * fft_bin_width;
                let mel = hz_to_mel(freq);
                let up = (mel - left_mel) / (center_mel - left_mel);
                let down = (right_mel - mel) / (right_mel - center_mel);
                let w = up.min(down).max(0.0);
                if w > 0.0 {
                    if start_bin.is_none() {
                        start_bin = Some(bin);
                    }
                    weights.push(w);
                } else if start_bin.is_some() {
                    break;
                }
            }
            mel_filters.push((start_bin.unwrap_or(0), weights));
        }

        Self {
            window,
            mel_filters,
        }
    }

    /// Extract `[num_frames, 80]` log-mel Fbank features with global-mean CMVN.
    pub fn extract(&self, samples: &[f32]) -> Option<(usize, Vec<f32>)> {
        if samples.len() < FRAME_LEN {
            return None;
        }
        let num_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let mut feats = vec![0.0f32; num_frames * NUM_MELS];
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];
        let mut power = vec![0.0f32; NUM_BINS];
        let mut frame = vec![0.0f32; FRAME_LEN];

        for f in 0..num_frames {
            let offset = f * FRAME_SHIFT;
            let slice = &samples[offset..offset + FRAME_LEN];

            // Remove DC offset (Kaldi default)
            let mean: f32 = slice.iter().sum::<f32>() / (FRAME_LEN as f32);
            for i in 0..FRAME_LEN {
                frame[i] = slice[i] - mean;
            }

            // Pre-emphasis (in-place from back to front)
            for i in (1..FRAME_LEN).rev() {
                frame[i] -= PREEMPH * frame[i - 1];
            }
            frame[0] *= 1.0 - PREEMPH;

            // Apply Povey window & zero-pad to FFT_SIZE
            for i in 0..FRAME_LEN {
                buf[i] = Complex::new(frame[i] * self.window[i], 0.0);
            }
            for i in FRAME_LEN..FFT_SIZE {
                buf[i] = Complex::new(0.0, 0.0);
            }

            fft.process(&mut buf);

            for bin in 0..NUM_BINS {
                let c = buf[bin];
                power[bin] = c.re * c.re + c.im * c.im;
            }

            let out_row = &mut feats[f * NUM_MELS..(f + 1) * NUM_MELS];
            for (m, (start_bin, weights)) in self.mel_filters.iter().enumerate() {
                let mut energy = 0.0f32;
                for (k, &w) in weights.iter().enumerate() {
                    energy += power[*start_bin + k] * w;
                }
                out_row[m] = energy.max(1e-10).ln();
            }
        }

        // Global-mean CMVN along time axis (required by 3D-Speaker CAM++ metadata)
        let mut col_mean = [0.0f64; NUM_MELS];
        for f in 0..num_frames {
            let row = &feats[f * NUM_MELS..(f + 1) * NUM_MELS];
            for m in 0..NUM_MELS {
                col_mean[m] += row[m] as f64;
            }
        }
        let inv_t = 1.0 / (num_frames as f64);
        for m in 0..NUM_MELS {
            col_mean[m] *= inv_t;
        }
        for f in 0..num_frames {
            let row = &mut feats[f * NUM_MELS..(f + 1) * NUM_MELS];
            for m in 0..NUM_MELS {
                row[m] -= col_mean[m] as f32;
            }
        }

        Some((num_frames, feats))
    }
}
