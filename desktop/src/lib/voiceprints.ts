import { invoke } from '@tauri-apps/api/core'
import { join } from '@tauri-apps/api/path'
import { ask } from '@tauri-apps/plugin-dialog'
import type { Segment, SpeakerNames } from '~/lib/transcript'

export const VOICEPRINT_MODEL_FILENAME = '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
export const VOICEPRINT_MODEL_URL =
	'https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
export const VOICEPRINT_HIGH_THRESHOLD = 0.52
export const VOICEPRINT_SUGGEST_THRESHOLD = 0.38
export const VOICEPRINTS_CHANGED_EVENT = 'vibe:voiceprints-changed'

export function notifyVoiceprintsChanged() {
	window.dispatchEvent(new CustomEvent(VOICEPRINTS_CHANGED_EVENT))
}

export interface VoiceprintSampleSummary {
	source: string
	speakerIds: number[]
	chunks: number
	durationSec: number
	enrolledAt: string
	hasClip: boolean
}

export interface VoiceprintSummary {
	name: string
	sampleCount: number
	totalDurationSec: number
	sources: string[]
	samples: VoiceprintSampleSummary[]
}

export interface VoiceprintMatch {
	name: string
	score: number
}

export async function isVoiceprintModelReady(): Promise<boolean> {
	return invoke<boolean>('voiceprint_model_ready')
}

export async function ensureVoiceprintModel(): Promise<boolean> {
	if (await isVoiceprintModelReady()) return true
	const confirmed = await ask(
		'Download the local speaker voiceprint model (~28 MB) to remember and automatically identify speakers across recordings?',
		{ title: 'Speaker Voiceprints', kind: 'info' },
	)
	if (!confirmed) return false
	const modelsFolder = await invoke<string>('get_models_folder')
	const modelPath = await join(modelsFolder, VOICEPRINT_MODEL_FILENAME)
	await invoke('download_model', { url: VOICEPRINT_MODEL_URL, path: modelPath })
	return true
}

export async function listVoiceprints(): Promise<VoiceprintSummary[]> {
	return invoke<VoiceprintSummary[]>('voiceprint_list')
}

export async function removeVoiceprint(name: string): Promise<boolean> {
	const removed = await invoke<boolean>('voiceprint_remove', { name })
	if (removed) notifyVoiceprintsChanged()
	return removed
}

export async function removeVoiceprintSample(name: string, source: string): Promise<boolean> {
	const removed = await invoke<boolean>('voiceprint_remove_sample', { name, source })
	if (removed) notifyVoiceprintsChanged()
	return removed
}

export async function renameVoiceprint(oldName: string, newName: string): Promise<boolean> {
	const renamed = await invoke<boolean>('voiceprint_rename', { oldName, newName })
	if (renamed) notifyVoiceprintsChanged()
	return renamed
}

export async function getVoiceprintSampleAudio(name: string, source: string, projectsDir?: string | null): Promise<string | null> {
	return invoke<string | null>('voiceprint_get_sample_audio', {
		name,
		source,
		projectsDir: projectsDir ?? undefined,
	})
}

export async function enrollVoiceprint(params: {
	audioPath: string
	segments: Segment[]
	speaker: number
	name: string
	source: string
}): Promise<number> {
	const count = await invoke<number>('voiceprint_enroll', params)
	notifyVoiceprintsChanged()
	return count
}

export async function identifySpeakersDetailed(
	audioPath: string,
	segments: Segment[],
	threshold: number = VOICEPRINT_SUGGEST_THRESHOLD,
): Promise<Record<number, VoiceprintMatch>> {
	const hasSpeakers = segments.some((s) => s.speaker != null)
	if (!hasSpeakers) return {}
	const raw = await invoke<Record<string, VoiceprintMatch>>('voiceprint_identify', {
		audioPath,
		segments,
		threshold,
	})
	const out: Record<number, VoiceprintMatch> = {}
	for (const [spk, match] of Object.entries(raw)) {
		out[Number(spk)] = match
	}
	return out
}

export async function identifySpeakers(audioPath: string, segments: Segment[], threshold?: number): Promise<SpeakerNames> {
	const matches = await identifySpeakersDetailed(audioPath, segments, threshold ?? VOICEPRINT_HIGH_THRESHOLD)
	const names: SpeakerNames = {}
	for (const [spk, match] of Object.entries(matches)) {
		names[Number(spk)] = match.name
	}
	return names
}
