pub mod fbank;
pub mod store;

use eyre::{eyre, Result};
use fbank::{FbankExtractor, NUM_MELS};
use std::collections::BTreeMap;
use std::path::Path;
use store::{MatchResult, VoiceprintDb};
use tract_onnx::prelude::*;

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

const TARGET_FRAMES: usize = 400; // 4.0s at 10ms frame shift (exact multiple of CAM++ seg_len=100)
const MIN_CHUNK_SEC: f64 = 1.8;
const TARGET_CHUNK_SEC: f64 = 8.0;
const MAX_CHUNKS: usize = 14;
const SAMPLE_RATE: f64 = 16000.0;

#[derive(Debug, Clone, Copy)]
pub struct SpeakerSpan {
    pub speaker: i32,
    /// Start time in seconds.
    pub start: f64,
    /// Stop time in seconds.
    pub stop: f64,
}

#[derive(Debug, Clone)]
pub struct ExtractedEmbedding {
    pub embedding: Vec<f32>,
    pub chunks: usize,
    pub duration_sec: f32,
}

pub struct VoiceprintExtractor {
    fbank: FbankExtractor,
    model: RunnableModel,
}

impl VoiceprintExtractor {
    pub fn load(model_path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(model_path)
            .map_err(|e| eyre!("{e:#}"))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, TARGET_FRAMES, NUM_MELS)),
            )
            .map_err(|e| eyre!("{e:#}"))?
            .into_optimized()
            .map_err(|e| eyre!("{e:#}"))?
            .into_runnable()
            .map_err(|e| eyre!("{e:#}"))?;
        Ok(Self {
            fbank: FbankExtractor::new(),
            model,
        })
    }

    /// Extract L2-normalized 192-dim speaker embedding from 16kHz mono float32 samples in [-1, 1].
    pub fn extract_embedding(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let (num_frames, mut feats) = self
            .fbank
            .extract(samples)
            .ok_or_else(|| eyre!("Audio chunk too short for Fbank extraction"))?;

        if num_frames > TARGET_FRAMES {
            feats.truncate(TARGET_FRAMES * NUM_MELS);
        } else if num_frames < TARGET_FRAMES {
            let orig_len = num_frames * NUM_MELS;
            let mut padded = Vec::with_capacity(TARGET_FRAMES * NUM_MELS);
            while padded.len() < TARGET_FRAMES * NUM_MELS {
                let remain = TARGET_FRAMES * NUM_MELS - padded.len();
                let take = remain.min(orig_len);
                padded.extend_from_slice(&feats[..take]);
            }
            feats = padded;
        }

        let input: Tensor =
            tract_ndarray::Array3::from_shape_vec((1, TARGET_FRAMES, NUM_MELS), feats)?
                .into_tensor();

        let outputs = self.model.run(tvec!(input.into())).map_err(|e| eyre!("{e:#}"))?;
        let emb_view = outputs[0].to_array_view::<f32>().map_err(|e| eyre!("{e:#}"))?;
        let mut emb: Vec<f32> = emb_view.iter().copied().collect();
        l2_normalize(&mut emb);
        Ok(emb)
    }

    /// Compute an averaged, L2-normalized speaker embedding across the cleanest turns of `speaker_ids`.
    pub fn extract_for_speakers(
        &self,
        audio_16k_mono: &[f32],
        raw_spans: &[SpeakerSpan],
        speaker_ids: &[i32],
    ) -> Result<Option<ExtractedEmbedding>> {
        let turns = merge_turns(raw_spans, 0.8);
        let spans = select_chunks(&turns, speaker_ids);
        if spans.is_empty() {
            return Ok(None);
        }
        let mut embs = Vec::with_capacity(spans.len());
        let mut total_sec = 0.0f64;
        for (start, stop) in spans {
            let i0 = ((start * SAMPLE_RATE) as usize).min(audio_16k_mono.len());
            let i1 = ((stop * SAMPLE_RATE) as usize).min(audio_16k_mono.len());
            if i1 <= i0 + 8000 {
                continue;
            }
            embs.push(self.extract_embedding(&audio_16k_mono[i0..i1])?);
            total_sec += (i1 - i0) as f64 / SAMPLE_RATE;
        }
        if embs.is_empty() {
            return Ok(None);
        }
        let dim = embs[0].len();
        let mut mean = vec![0.0f32; dim];
        for e in &embs {
            for i in 0..dim {
                mean[i] += e[i];
            }
        }
        l2_normalize(&mut mean);
        Ok(Some(ExtractedEmbedding {
            embedding: mean,
            chunks: embs.len(),
            duration_sec: (total_sec * 10.0).round() as f32 / 10.0,
        }))
    }

    /// Identify all speakers present in `raw_spans` against `db`.
    pub fn identify_all(
        &self,
        audio_16k_mono: &[f32],
        raw_spans: &[SpeakerSpan],
        db: &VoiceprintDb,
        threshold: f32,
    ) -> Result<BTreeMap<i32, MatchResult>> {
        let mut speakers: Vec<i32> = raw_spans.iter().map(|s| s.speaker).collect();
        speakers.sort_unstable();
        speakers.dedup();

        let mut matches = BTreeMap::new();
        if db.speakers.is_empty() {
            return Ok(matches);
        }
        for spk in speakers {
            if let Some(extracted) = self.extract_for_speakers(audio_16k_mono, raw_spans, &[spk])? {
                if let Some(m) = db.best_match(&extracted.embedding, threshold) {
                    matches.insert(spk, m);
                }
            }
        }
        Ok(matches)
    }
}

pub fn merge_turns(raw_spans: &[SpeakerSpan], max_gap_sec: f64) -> Vec<SpeakerSpan> {
    let mut turns: Vec<SpeakerSpan> = Vec::new();
    for s in raw_spans {
        if s.stop <= s.start {
            continue;
        }
        if let Some(last) = turns.last_mut() {
            if last.speaker == s.speaker && (s.start - last.stop) <= max_gap_sec {
                last.stop = last.stop.max(s.stop);
                continue;
            }
        }
        turns.push(*s);
    }
    turns
}

fn select_chunks(turns: &[SpeakerSpan], speaker_ids: &[i32]) -> Vec<(f64, f64)> {
    let mut spans = Vec::new();
    for t in turns.iter().filter(|t| speaker_ids.contains(&t.speaker)) {
        if t.stop - t.start < MIN_CHUNK_SEC {
            continue;
        }
        let mut cur = t.start;
        while cur < t.stop {
            let end = (cur + TARGET_CHUNK_SEC).min(t.stop);
            if end - cur >= MIN_CHUNK_SEC {
                spans.push((cur, end));
            }
            cur = end;
        }
    }
    spans.sort_by(|a, b| (b.1 - b.0).partial_cmp(&(a.1 - a.0)).unwrap_or(std::cmp::Ordering::Equal));
    spans.truncate(MAX_CHUNKS);
    spans
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn pick_preview_span(raw_spans: &[SpeakerSpan], speaker_ids: &[i32], max_sec: f64) -> Option<(f64, f64)> {
    let turns = merge_turns(raw_spans, 0.8);
    let spans = select_chunks(&turns, speaker_ids);
    let (start, stop) = spans.into_iter().next()?;
    Some((start, (start + max_sec).min(stop)))
}

pub fn save_wav_16k_mono(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        writer.write_sample((clamped * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn load_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 {
        return Err(eyre!("Expected 16kHz WAV, got {}Hz", spec.sample_rate));
    }
    let ch = spec.channels as usize;
    let raw: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| (v as f32) / 32768.0))
        .collect::<std::result::Result<_, _>>()?;
    if ch == 1 {
        Ok(raw)
    } else {
        Ok(raw
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_consecutive_same_speaker_turns() {
        let raw = vec![
            SpeakerSpan { speaker: 0, start: 0.0, stop: 1.5 },
            SpeakerSpan { speaker: 0, start: 2.0, stop: 4.0 },
            SpeakerSpan { speaker: 1, start: 4.1, stop: 6.0 },
        ];
        let merged = merge_turns(&raw, 0.8);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].stop, 4.0);
        assert_eq!(merged[1].speaker, 1);
    }
}
