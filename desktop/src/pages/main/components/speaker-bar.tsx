import { Check, Loader2, Sparkles, Users, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { m } from '~/paraglide/messages.js'
import { Button } from '~/components/ui/button'
import { speakerName, type Segment, type SpeakerNames } from '~/lib/transcript'
import {
	ensureVoiceprintModel,
	identifySpeakersDetailed,
	VOICEPRINT_HIGH_THRESHOLD,
	VOICEPRINT_SUGGEST_THRESHOLD,
	type VoiceprintMatch,
} from '~/lib/voiceprints'
import { SpeakerLabel } from './speaker-label'

interface SpeakerSuggestion {
	speaker: number
	match: VoiceprintMatch
}

interface SpeakerBarProps {
	jobId: string
	audioPath?: string
	segments: Segment[]
	speakers: number[]
	speakerNames?: SpeakerNames
	knownVoiceprints: string[]
	editable: boolean
	onRenameSpeaker: (speaker: number, name: string) => void
	onEnrollVoiceprint?: (speaker: number, name: string) => void
}

/**
 * Prominent header strip under the transcript title showing every detected speaker,
 * an "Identify speakers" button backed by the local voiceprint library, and
 * medium-confidence suggestions that users can confirm in one click.
 */
export function SpeakerBar({
	jobId,
	audioPath,
	segments,
	speakers,
	speakerNames,
	knownVoiceprints,
	editable,
	onRenameSpeaker,
	onEnrollVoiceprint,
}: SpeakerBarProps) {
	const [identifying, setIdentifying] = useState(false)
	const [suggestions, setSuggestions] = useState<SpeakerSuggestion[]>([])

	// Reset suggestions when switching to another transcript
	useEffect(() => {
		setSuggestions([])
		setIdentifying(false)
	}, [jobId])

	if (!editable || speakers.length === 0) return null

	const prefix = m.speakerPrefix()
	const canIdentify = Boolean(audioPath && knownVoiceprints.length > 0)

	async function handleIdentify() {
		if (!audioPath) return
		setIdentifying(true)
		try {
			const ready = await ensureVoiceprintModel()
			if (!ready) return
			const detailed = await identifySpeakersDetailed(audioPath, segments, VOICEPRINT_SUGGEST_THRESHOLD)

			let autoApplied = 0
			const nextSuggestions: SpeakerSuggestion[] = []
			for (const spk of speakers) {
				const match = detailed[spk]
				if (!match) continue
				const existing = speakerNames?.[spk]?.trim()
				if (match.score >= VOICEPRINT_HIGH_THRESHOLD) {
					if (!existing) {
						onRenameSpeaker(spk, match.name)
						autoApplied += 1
					}
				} else if (!existing) {
					nextSuggestions.push({ speaker: spk, match })
				}
			}

			setSuggestions(nextSuggestions)
			if (autoApplied > 0 && nextSuggestions.length > 0) {
				toast.success(`Identified ${autoApplied} speaker(s), plus ${nextSuggestions.length} suggestion(s)`)
			} else if (autoApplied > 0) {
				toast.success(`Identified ${autoApplied} speaker(s) from voiceprints`)
			} else if (nextSuggestions.length > 0) {
				toast.info(`Found ${nextSuggestions.length} possible speaker match(es)`)
			} else {
				toast.info('No new voiceprint matches found')
			}
		} catch (error) {
			console.error('speaker identification failed:', error)
			toast.error('Failed to identify speakers')
		} finally {
			setIdentifying(false)
		}
	}

	function confirmSuggestion(item: SpeakerSuggestion) {
		onRenameSpeaker(item.speaker, item.match.name)
		onEnrollVoiceprint?.(item.speaker, item.match.name)
		setSuggestions((prev) => prev.filter((s) => s.speaker !== item.speaker))
	}

	function dismissSuggestion(speaker: number) {
		setSuggestions((prev) => prev.filter((s) => s.speaker !== speaker))
	}

	return (
		<div className="mb-6 space-y-2.5">
			<div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border/60 bg-muted/30 px-3.5 py-2">
				<div className="flex flex-wrap items-center gap-x-2 gap-y-1">
					<Users className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
					{speakers.map((spk) => (
						<span key={spk} className="inline-flex items-center rounded-md bg-background/80 px-2 py-0.5 ring-1 ring-border/60">
							<SpeakerLabel
								speaker={spk}
								speakers={speakers}
								speakerNames={speakerNames}
								knownVoiceprints={knownVoiceprints}
								editable={editable}
								onRename={onRenameSpeaker}
								onEnrollVoiceprint={onEnrollVoiceprint}
								onAssign={() => {}}
							/>
						</span>
					))}
				</div>

				{canIdentify && (
					<Button
						type="button"
						variant="outline"
						size="sm"
						disabled={identifying}
						onClick={() => void handleIdentify()}
						className="h-7 gap-1.5 rounded-lg px-2.5 text-[12px]">
						{identifying ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5 text-primary" />}
						<span>{identifying ? 'Identifying…' : 'Identify speakers'}</span>
					</Button>
				)}
			</div>

			{suggestions.length > 0 && (
				<div className="space-y-1.5 rounded-xl border border-primary/25 bg-primary/[0.04] px-3.5 py-2.5">
					{suggestions.map((item) => (
						<div key={item.speaker} className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
							<span className="text-foreground">
								Suggested:{' '}
								<strong className="font-semibold">{speakerName(item.speaker, prefix, speakerNames)}</strong> →{' '}
								<strong className="font-semibold text-primary">{item.match.name}</strong>{' '}
								<span className="text-muted-foreground">({Math.round(item.match.score * 100)}%)</span>
							</span>
							<div className="flex items-center gap-1.5">
								<Button
									type="button"
									size="sm"
									variant="default"
									onClick={() => confirmSuggestion(item)}
									className="h-6 gap-1 rounded-md px-2 text-[11px]">
									<Check className="h-3 w-3" />
									Confirm &amp; remember
								</Button>
								<Button
									type="button"
									size="sm"
									variant="ghost"
									onClick={() => dismissSuggestion(item.speaker)}
									className="h-6 rounded-md px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
									aria-label="Dismiss suggestion">
									<X className="h-3.5 w-3.5" />
								</Button>
							</div>
						</div>
					))}
				</div>
			)}
		</div>
	)
}
