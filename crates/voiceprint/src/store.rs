use crate::l2_normalize;
use eyre::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_THRESHOLD: f32 = 0.52;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceprintSample {
    pub source: String,
    #[serde(rename = "speakerIds")]
    pub speaker_ids: Vec<i32>,
    pub chunks: usize,
    #[serde(rename = "durationSec")]
    pub duration_sec: f32,
    #[serde(rename = "enrolledAt")]
    pub enrolled_at: String,
    #[serde(rename = "clipPath", default, skip_serializing_if = "Option::is_none")]
    pub clip_path: Option<String>,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeakerEntry {
    pub samples: Vec<VoiceprintSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceprintDb {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub speakers: BTreeMap<String, SpeakerEntry>,
}

fn default_version() -> u32 {
    1
}

impl Default for VoiceprintDb {
    fn default() -> Self {
        Self {
            version: 1,
            speakers: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceprintSampleSummary {
    pub source: String,
    pub speaker_ids: Vec<i32>,
    pub chunks: usize,
    pub duration_sec: f32,
    pub enrolled_at: String,
    pub has_clip: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceprintSummary {
    pub name: String,
    pub sample_count: usize,
    pub total_duration_sec: f32,
    pub sources: Vec<String>,
    pub samples: Vec<VoiceprintSampleSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MatchResult {
    pub name: String,
    pub score: f32,
}

impl VoiceprintDb {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(&tmp, data)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Enroll or update a speaker sample from a given recording source.
    /// Re-enrolling the same person from the same source replaces that source's sample.
    pub fn enroll(&mut self, name: &str, sample: VoiceprintSample) -> usize {
        let trimmed = name.trim();
        let entry = self.speakers.entry(trimmed.to_string()).or_default();
        entry.samples.retain(|s| s.source != sample.source);
        entry.samples.push(sample);
        entry.samples.len()
    }

    pub fn remove(&mut self, name: &str) -> bool {
        self.speakers.remove(name.trim()).is_some()
    }

    /// Remove a single sample by source. Removes the speaker entry if no samples remain.
    pub fn remove_sample(&mut self, name: &str, source: &str) -> bool {
        let key = name.trim();
        let Some(entry) = self.speakers.get_mut(key) else {
            return false;
        };
        let before = entry.samples.len();
        entry.samples.retain(|s| s.source != source);
        let removed = entry.samples.len() != before;
        if entry.samples.is_empty() {
            self.speakers.remove(key);
        }
        removed
    }

    /// Rename a speaker. If `new_name` already exists, merges samples into it.
    pub fn rename(&mut self, old_name: &str, new_name: &str) -> bool {
        let old_key = old_name.trim();
        let new_key = new_name.trim();
        if old_key.is_empty() || new_key.is_empty() || old_key == new_key {
            return false;
        }
        let Some(old_entry) = self.speakers.remove(old_key) else {
            return false;
        };
        let target = self.speakers.entry(new_key.to_string()).or_default();
        for sample in old_entry.samples {
            if !target.samples.iter().any(|s| s.source == sample.source) {
                target.samples.push(sample);
            }
        }
        true
    }

    pub fn list_summaries(&self) -> Vec<VoiceprintSummary> {
        self.speakers
            .iter()
            .map(|(name, entry)| VoiceprintSummary {
                name: name.clone(),
                sample_count: entry.samples.len(),
                total_duration_sec: entry.samples.iter().map(|s| s.duration_sec).sum(),
                sources: entry.samples.iter().map(|s| s.source.clone()).collect(),
                samples: entry
                    .samples
                    .iter()
                    .map(|s| VoiceprintSampleSummary {
                        source: s.source.clone(),
                        speaker_ids: s.speaker_ids.clone(),
                        chunks: s.chunks,
                        duration_sec: s.duration_sec,
                        enrolled_at: s.enrolled_at.clone(),
                        has_clip: s.clip_path.as_deref().is_some_and(|p| Path::new(p).is_file()),
                    })
                    .collect(),
            })
            .collect()
    }

    pub fn centroids(&self) -> Vec<(String, Vec<f32>)> {
        let mut out = Vec::new();
        for (name, entry) in &self.speakers {
            if entry.samples.is_empty() {
                continue;
            }
            let dim = entry.samples[0].embedding.len();
            if dim == 0 {
                continue;
            }
            let mut c = vec![0.0f32; dim];
            for s in &entry.samples {
                if s.embedding.len() == dim {
                    for i in 0..dim {
                        c[i] += s.embedding[i];
                    }
                }
            }
            l2_normalize(&mut c);
            out.push((name.clone(), c));
        }
        out
    }

    pub fn best_match(&self, embedding: &[f32], threshold: f32) -> Option<MatchResult> {
        let centroids = self.centroids();
        let mut best: Option<MatchResult> = None;
        for (name, c) in centroids {
            if c.len() != embedding.len() {
                continue;
            }
            let score = crate::cosine_similarity(embedding, &c);
            if score >= threshold && best.as_ref().is_none_or(|b| score > b.score) {
                best = Some(MatchResult { name, score });
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(source: &str, emb: Vec<f32>) -> VoiceprintSample {
        VoiceprintSample {
            source: source.to_string(),
            speaker_ids: vec![0],
            chunks: 4,
            duration_sec: 30.0,
            enrolled_at: "2026-12-18T00:00:00Z".to_string(),
            clip_path: None,
            embedding: emb,
        }
    }

    #[test]
    fn enroll_deduplicates_same_source_and_matches_centroid() {
        let mut db = VoiceprintDb::default();
        assert_eq!(db.enroll("Heng", sample("m1", vec![1.0, 0.0])), 1);
        assert_eq!(db.enroll("Heng", sample("m1", vec![0.9, 0.1])), 1);
        assert_eq!(db.enroll("Heng", sample("m2", vec![0.95, 0.05])), 2);
        assert_eq!(db.enroll("Aryan", sample("m1", vec![0.0, 1.0])), 1);

        let mut query = vec![0.92, 0.08];
        l2_normalize(&mut query);
        let m = db.best_match(&query, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(m.name, "Heng");
        assert!(m.score > 0.99);

        assert!(db.remove("Aryan"));
        assert!(!db.remove("Nobody"));
        assert_eq!(db.list_summaries().len(), 1);
    }
}
