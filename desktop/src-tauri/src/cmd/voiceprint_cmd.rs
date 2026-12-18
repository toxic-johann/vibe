use crate::cmd::app::get_models_folder;
use crate::cmd::CommandError;
use crate::ffmpeg::find_ffmpeg_path;
use crate::transcript::Segment;
use base64::Engine;
use eyre::{eyre, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager, State};
use voiceprint::store::{MatchResult, VoiceprintDb, VoiceprintSample, VoiceprintSummary, DEFAULT_THRESHOLD};
use voiceprint::{load_wav_16k_mono, pick_preview_span, save_wav_16k_mono, SpeakerSpan, VoiceprintExtractor};

pub const VOICEPRINT_MODEL_FILENAME: &str = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";
const VOICEPRINT_DB_FILENAME: &str = "voiceprints.json";
const VOICEPRINT_CLIPS_DIR: &str = "voiceprint_clips";
const PREVIEW_CLIP_MAX_SEC: f64 = 4.5;

#[derive(Default)]
pub struct VoiceprintState {
    extractor: Mutex<Option<(PathBuf, Arc<VoiceprintExtractor>)>>,
}

impl VoiceprintState {
    fn get_or_load(&self, model_path: &Path) -> Result<Arc<VoiceprintExtractor>> {
        let mut guard = self.extractor.lock().map_err(|_| eyre!("Voiceprint mutex poisoned"))?;
        if let Some((cached_path, ext)) = guard.as_ref() {
            if cached_path == model_path {
                return Ok(Arc::clone(ext));
            }
        }
        let ext = Arc::new(VoiceprintExtractor::load(model_path)?);
        *guard = Some((model_path.to_path_buf(), Arc::clone(&ext)));
        Ok(ext)
    }
}

fn db_path(app: &AppHandle) -> Result<PathBuf> {
    Ok(app.path().app_data_dir()?.join(VOICEPRINT_DB_FILENAME))
}

fn clips_dir(app: &AppHandle) -> Result<PathBuf> {
    Ok(app.path().app_data_dir()?.join(VOICEPRINT_CLIPS_DIR))
}

fn model_path(app: &AppHandle) -> Result<PathBuf> {
    let models_dir = get_models_folder(app.clone()).map_err(|e| eyre!("{e}"))?;
    Ok(models_dir.join(VOICEPRINT_MODEL_FILENAME))
}

fn decode_audio_16k_mono(audio_path: &Path) -> Result<Vec<f32>> {
    if audio_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        if let Ok(samples) = load_wav_16k_mono(audio_path) {
            return Ok(samples);
        }
    }

    let ffmpeg = find_ffmpeg_path().ok_or_else(|| eyre!("ffmpeg not found to decode {}", audio_path.display()))?;
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-i"])
        .arg(audio_path)
        .args([
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ])
        .output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(eyre!("ffmpeg decode failed: {}", stderr.trim()));
    }
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();
    Ok(samples)
}

fn segments_to_spans(segments: &[Segment]) -> Vec<SpeakerSpan> {
    segments
        .iter()
        .filter_map(|seg| {
            seg.speaker.map(|speaker| SpeakerSpan {
                speaker,
                start: seg.start as f64 / 100.0,
                stop: seg.stop as f64 / 100.0,
            })
        })
        .collect()
}

fn save_preview_clip(clips_root: &Path, samples: &[f32], spans: &[SpeakerSpan], speaker_ids: &[i32]) -> Option<String> {
    let (start, stop) = pick_preview_span(spans, speaker_ids, PREVIEW_CLIP_MAX_SEC)?;
    let i0 = ((start * 16000.0) as usize).min(samples.len());
    let i1 = ((stop * 16000.0) as usize).min(samples.len());
    if i1 <= i0 + 4000 {
        return None;
    }
    let clip_file = clips_root.join(format!("{}.wav", uuid::Uuid::new_v4()));
    save_wav_16k_mono(&clip_file, &samples[i0..i1]).ok()?;
    Some(clip_file.to_string_lossy().to_string())
}

fn find_recording_audio(dir: &Path) -> Option<PathBuf> {
    for ext in ["wav", "m4a", "mp3", "flac", "ogg", "aac", "mp4"] {
        let p = dir.join(format!("audio.{ext}"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn encode_wav_data_url(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:audio/wav;base64,{b64}"))
}

#[tauri::command]
pub fn voiceprint_model_ready(app: AppHandle) -> Result<bool, CommandError> {
    let path = model_path(&app)?;
    Ok(path.is_file() && std::fs::metadata(&path).is_ok_and(|m| m.len() > 1_000_000))
}

#[tauri::command]
pub fn voiceprint_list(app: AppHandle) -> Result<Vec<VoiceprintSummary>, CommandError> {
    let db = VoiceprintDb::load(&db_path(&app)?)?;
    Ok(db.list_summaries())
}

#[tauri::command]
pub fn voiceprint_remove(app: AppHandle, name: String) -> Result<bool, CommandError> {
    let path = db_path(&app)?;
    let mut db = VoiceprintDb::load(&path)?;
    if let Some(entry) = db.speakers.get(name.trim()) {
        for s in &entry.samples {
            if let Some(clip) = &s.clip_path {
                let _ = std::fs::remove_file(clip);
            }
        }
    }
    let removed = db.remove(&name);
    if removed {
        db.save(&path)?;
    }
    Ok(removed)
}

#[tauri::command]
pub fn voiceprint_remove_sample(app: AppHandle, name: String, source: String) -> Result<bool, CommandError> {
    let path = db_path(&app)?;
    let mut db = VoiceprintDb::load(&path)?;
    if let Some(entry) = db.speakers.get(name.trim()) {
        for s in entry.samples.iter().filter(|s| s.source == source) {
            if let Some(clip) = &s.clip_path {
                let _ = std::fs::remove_file(clip);
            }
        }
    }
    let removed = db.remove_sample(&name, &source);
    if removed {
        db.save(&path)?;
    }
    Ok(removed)
}

#[tauri::command]
pub fn voiceprint_rename(app: AppHandle, old_name: String, new_name: String) -> Result<bool, CommandError> {
    let path = db_path(&app)?;
    let mut db = VoiceprintDb::load(&path)?;
    let renamed = db.rename(&old_name, &new_name);
    if renamed {
        db.save(&path)?;
    }
    Ok(renamed)
}

#[tauri::command]
pub async fn voiceprint_get_sample_audio(
    app: AppHandle,
    name: String,
    source: String,
    projects_dir: Option<String>,
) -> Result<Option<String>, CommandError> {
    let db_file = db_path(&app)?;
    let clips_root = clips_dir(&app)?;
    let default_projects = app.path().document_dir().ok().map(|d| d.join("Vibe"));

    let data_url = tokio::task::spawn_blocking(move || -> Result<Option<String>> {
        let mut db = VoiceprintDb::load(&db_file)?;
        let Some(entry) = db.speakers.get_mut(name.trim()) else {
            return Ok(None);
        };
        let Some(sample) = entry.samples.iter_mut().find(|s| s.source == source) else {
            return Ok(None);
        };

        // 1. Return existing cached preview clip if present
        if let Some(clip) = &sample.clip_path {
            let clip_path = Path::new(clip);
            if clip_path.is_file() {
                return Ok(Some(encode_wav_data_url(clip_path)?));
            }
        }

        // 2. Fallback for legacy samples: extract a 4.5s preview clip from the original Vibe folder
        let candidate_roots: Vec<PathBuf> = [projects_dir.map(PathBuf::from), default_projects]
            .into_iter()
            .flatten()
            .collect();

        for root in candidate_roots {
            let rec_dir = root.join(&sample.source);
            let transcript_path = rec_dir.join("transcript.vibe.json");
            let Some(audio_path) = find_recording_audio(&rec_dir) else {
                continue;
            };
            if !transcript_path.is_file() {
                continue;
            }
            let raw = std::fs::read_to_string(&transcript_path)?;
            let parsed: serde_json::Value = serde_json::from_str(&raw)?;
            let segments: Vec<Segment> = parsed
                .get("segments")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let spans = segments_to_spans(&segments);
            let audio = decode_audio_16k_mono(&audio_path)?;
            if let Some(clip_path_str) = save_preview_clip(&clips_root, &audio, &spans, &sample.speaker_ids) {
                let url = encode_wav_data_url(Path::new(&clip_path_str))?;
                sample.clip_path = Some(clip_path_str);
                let _ = db.save(&db_file);
                return Ok(Some(url));
            }
        }

        Ok(None)
    })
    .await
    .map_err(|e| eyre!("Voiceprint clip task failed: {e}"))??;

    Ok(data_url)
}

#[tauri::command]
pub async fn voiceprint_enroll(
    app: AppHandle,
    state: State<'_, VoiceprintState>,
    audio_path: String,
    segments: Vec<Segment>,
    speaker: i32,
    name: String,
    source: String,
) -> Result<usize, CommandError> {
    let trimmed = name.trim().to_string();
    if trimmed.is_empty() {
        return Err(eyre!("Speaker name cannot be empty").into());
    }
    let m_path = model_path(&app)?;
    if !m_path.is_file() {
        return Err(eyre!("Voiceprint model not downloaded: {}", m_path.display()).into());
    }
    let db_file = db_path(&app)?;
    let clips_root = clips_dir(&app)?;
    let extractor = state.get_or_load(&m_path)?;
    let audio = PathBuf::from(audio_path);
    let spans = segments_to_spans(&segments);

    let total_samples = tokio::task::spawn_blocking(move || -> Result<usize> {
        let samples = decode_audio_16k_mono(&audio)?;
        let extracted = extractor
            .extract_for_speakers(&samples, &spans, &[speaker])?
            .ok_or_else(|| eyre!("Not enough clean speech for Speaker {} to enroll", speaker))?;
        let clip_path = save_preview_clip(&clips_root, &samples, &spans, &[speaker]);
        let mut db = VoiceprintDb::load(&db_file)?;
        let count = db.enroll(
            &trimmed,
            VoiceprintSample {
                source,
                speaker_ids: vec![speaker],
                chunks: extracted.chunks,
                duration_sec: extracted.duration_sec,
                enrolled_at: chrono::Utc::now().to_rfc3339(),
                clip_path,
                embedding: extracted.embedding,
            },
        );
        db.save(&db_file)?;
        Ok(count)
    })
    .await
    .map_err(|e| eyre!("Voiceprint enroll task failed: {e}"))??;

    Ok(total_samples)
}

#[tauri::command]
pub async fn voiceprint_identify(
    app: AppHandle,
    state: State<'_, VoiceprintState>,
    audio_path: String,
    segments: Vec<Segment>,
    threshold: Option<f32>,
) -> Result<BTreeMap<i32, MatchResult>, CommandError> {
    let m_path = model_path(&app)?;
    if !m_path.is_file() {
        return Ok(BTreeMap::new());
    }
    let db_file = db_path(&app)?;
    let db = VoiceprintDb::load(&db_file)?;
    if db.speakers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let extractor = state.get_or_load(&m_path)?;
    let audio = PathBuf::from(audio_path);
    let spans = segments_to_spans(&segments);
    let thresh = threshold.unwrap_or(DEFAULT_THRESHOLD);

    let matches = tokio::task::spawn_blocking(move || -> Result<BTreeMap<i32, MatchResult>> {
        let samples = decode_audio_16k_mono(&audio)?;
        extractor.identify_all(&samples, &spans, &db, thresh)
    })
    .await
    .map_err(|e| eyre!("Voiceprint identify task failed: {e}"))??;

    Ok(matches)
}
