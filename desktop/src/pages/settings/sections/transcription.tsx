import * as dialog from '@tauri-apps/plugin-dialog'
import { Check, ChevronDown, ChevronRight, Loader2, Pencil, Play, Square, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { m } from '~/paraglide/messages.js'
import { describeAutoExport } from './auto-export'
import LanguageInput from '~/components/language-input'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Switch } from '~/components/ui/switch'
import { deleteAllTranscripts, listTranscripts, notifyTranscriptsChanged, TRANSCRIPTS_CHANGED_EVENT } from '~/lib/transcripts-store'
import {
	getVoiceprintSampleAudio,
	listVoiceprints,
	removeVoiceprint,
	removeVoiceprintSample,
	renameVoiceprint,
	VOICEPRINTS_CHANGED_EVENT,
	type VoiceprintSummary,
} from '~/lib/voiceprints'
import { ActionRow, SettingsGroup, SettingsRow, type SettingsViewModel } from './shared'

function VoiceprintsGroup({ projectsPath }: { projectsPath: string | null }) {
	const [items, setItems] = useState<VoiceprintSummary[]>([])
	const [busyKey, setBusyKey] = useState<string | null>(null)
	const [expanded, setExpanded] = useState<Record<string, boolean>>({})
	const [editingName, setEditingName] = useState<string | null>(null)
	const [draftName, setDraftName] = useState('')
	const [playingKey, setPlayingKey] = useState<string | null>(null)
	const [loadingAudioKey, setLoadingAudioKey] = useState<string | null>(null)
	const audioRef = useRef<HTMLAudioElement | null>(null)

	const stopPlayback = useCallback(() => {
		if (audioRef.current) {
			audioRef.current.pause()
			audioRef.current = null
		}
		setPlayingKey(null)
	}, [])

	useEffect(() => stopPlayback, [stopPlayback])

	const refresh = useCallback(() => {
		void listVoiceprints()
			.then(setItems)
			.catch(() => setItems([]))
	}, [])

	useEffect(() => {
		refresh()
		window.addEventListener(VOICEPRINTS_CHANGED_EVENT, refresh)
		return () => window.removeEventListener(VOICEPRINTS_CHANGED_EVENT, refresh)
	}, [refresh])

	async function handlePlay(name: string, source: string) {
		const key = `${name}::${source}`
		if (playingKey === key) {
			stopPlayback()
			return
		}
		stopPlayback()
		setLoadingAudioKey(key)
		try {
			const dataUrl = await getVoiceprintSampleAudio(name, source, projectsPath)
			if (!dataUrl) {
				toast.info('Audio clip unavailable for this sample')
				return
			}
			const audio = new Audio(dataUrl)
			audioRef.current = audio
			setPlayingKey(key)
			audio.onended = () => {
				if (audioRef.current === audio) {
					audioRef.current = null
					setPlayingKey(null)
				}
			}
			audio.onerror = () => {
				if (audioRef.current === audio) {
					audioRef.current = null
					setPlayingKey(null)
				}
				toast.error('Failed to play audio sample')
			}
			await audio.play()
		} catch (error) {
			console.error('voiceprint preview failed:', error)
			toast.error('Failed to load audio sample')
		} finally {
			setLoadingAudioKey(null)
		}
	}

	async function commitRename(oldName: string) {
		const trimmed = draftName.trim()
		setEditingName(null)
		if (!trimmed || trimmed === oldName) return
		setBusyKey(oldName)
		try {
			const merged = items.some((item) => item.name === trimmed)
			const ok = await renameVoiceprint(oldName, trimmed)
			if (ok) {
				toast.success(merged ? `Merged "${oldName}" into "${trimmed}"` : `Renamed "${oldName}" to "${trimmed}"`)
				refresh()
			}
		} finally {
			setBusyKey(null)
		}
	}

	async function handleRemove(name: string) {
		const confirmed = await dialog.ask(`Remove saved voiceprint for "${name}"?`, {
			title: 'Remove voiceprint',
			kind: 'warning',
		})
		if (!confirmed) return
		stopPlayback()
		setBusyKey(name)
		try {
			const removed = await removeVoiceprint(name)
			if (removed) {
				toast.success(`Removed voiceprint for ${name}`)
				refresh()
			}
		} finally {
			setBusyKey(null)
		}
	}

	async function handleRemoveSample(name: string, source: string) {
		const confirmed = await dialog.ask(`Remove sample "${source}" from "${name}"?`, {
			title: 'Remove sample',
			kind: 'warning',
		})
		if (!confirmed) return
		stopPlayback()
		const key = `${name}::${source}`
		setBusyKey(key)
		try {
			const removed = await removeVoiceprintSample(name, source)
			if (removed) {
				toast.success(`Removed sample from ${name}`)
				refresh()
			}
		} finally {
			setBusyKey(null)
		}
	}

	return (
		<SettingsGroup
			title={`Speaker voiceprints (${items.length})`}
			description="Stored locally on this device to recognize known speakers across meetings.">
			{items.length === 0 ? (
				<SettingsRow
					label={<span className="text-muted-foreground">No voiceprints saved yet</span>}
					description='Click any speaker label in a transcript and check "Remember voiceprint" to enroll them.'
				/>
			) : (
				items.map((entry) => {
					const isExpanded = Boolean(expanded[entry.name])
					const isEditing = editingName === entry.name
					const firstSample = entry.samples[0]
					const rowPlayKey = firstSample ? `${entry.name}::${firstSample.source}` : null

					return (
						<div key={entry.name} className="divide-y divide-border/50">
							<SettingsRow
								label={
									isEditing ? (
										<form
											className="flex items-center gap-1.5"
											onSubmit={(e) => {
												e.preventDefault()
												void commitRename(entry.name)
											}}>
											<Input
												autoFocus
												value={draftName}
												onChange={(e) => setDraftName(e.target.value.slice(0, 64))}
												onKeyDown={(e) => {
													if (e.key === 'Escape') setEditingName(null)
												}}
												className="h-7 w-44 text-sm"
											/>
											<Button type="submit" variant="ghost" size="sm" className="h-7 w-7 p-0" aria-label="Save name">
												<Check className="h-3.5 w-3.5 text-primary" />
											</Button>
											<Button
												type="button"
												variant="ghost"
												size="sm"
												className="h-7 w-7 p-0"
												onClick={() => setEditingName(null)}
												aria-label="Cancel rename">
												<X className="h-3.5 w-3.5" />
											</Button>
										</form>
									) : (
										<button
											type="button"
											onClick={() => setExpanded((prev) => ({ ...prev, [entry.name]: !prev[entry.name] }))}
											className="inline-flex cursor-pointer items-center gap-1.5 text-left font-medium hover:text-primary">
											{isExpanded ? (
												<ChevronDown className="h-3.5 w-3.5 text-muted-foreground" />
											) : (
												<ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />
											)}
											<span>{entry.name}</span>
										</button>
									)
								}
								description={`${entry.sampleCount} sample${entry.sampleCount === 1 ? '' : 's'} · ${Math.round(entry.totalDurationSec)}s`}>
								<div className="flex items-center gap-1">
									{firstSample && rowPlayKey && (
										<Button
											type="button"
											variant="ghost"
											size="sm"
											disabled={loadingAudioKey === rowPlayKey}
											onClick={() => void handlePlay(entry.name, firstSample.source)}
											className="h-8 w-8 p-0 text-muted-foreground hover:text-foreground"
											title="Listen to sample"
											aria-label={`Play sample for ${entry.name}`}>
											{loadingAudioKey === rowPlayKey ? (
												<Loader2 className="h-3.5 w-3.5 animate-spin" />
											) : playingKey === rowPlayKey ? (
												<Square className="h-3.5 w-3.5 fill-current text-primary" />
											) : (
												<Play className="h-3.5 w-3.5 fill-current" />
											)}
										</Button>
									)}
									<Button
										type="button"
										variant="ghost"
										size="sm"
										disabled={busyKey === entry.name}
										onClick={() => {
											setEditingName(entry.name)
											setDraftName(entry.name)
										}}
										className="h-8 w-8 p-0 text-muted-foreground hover:text-foreground"
										title="Rename or merge"
										aria-label={`Rename ${entry.name}`}>
										<Pencil className="h-3.5 w-3.5" />
									</Button>
									<Button
										type="button"
										variant="ghost"
										size="sm"
										disabled={busyKey === entry.name}
										onClick={() => void handleRemove(entry.name)}
										className="h-8 w-8 p-0 text-muted-foreground hover:text-destructive"
										title="Delete voiceprint"
										aria-label={`Remove ${entry.name}`}>
										<Trash2 className="h-3.5 w-3.5" />
									</Button>
								</div>
							</SettingsRow>

							{isExpanded && entry.samples.length > 0 && (
								<div className="space-y-1 bg-muted/25 px-4 py-2.5">
									{entry.samples.map((s) => {
										const key = `${entry.name}::${s.source}`
										return (
											<div key={s.source} className="flex items-center justify-between gap-2 rounded-lg px-2 py-1 text-xs hover:bg-muted/50">
												<div className="min-w-0 flex-1">
													<p className="truncate font-medium text-foreground" title={s.source}>
														{s.source}
													</p>
													<p className="text-[11px] text-muted-foreground">
														{Math.round(s.durationSec)}s · {s.chunks} chunks
													</p>
												</div>
												<div className="flex shrink-0 items-center gap-1">
													<Button
														type="button"
														variant="ghost"
														size="sm"
														disabled={loadingAudioKey === key}
														onClick={() => void handlePlay(entry.name, s.source)}
														className="h-7 gap-1 rounded-md px-2 text-[11px] text-muted-foreground hover:text-foreground">
														{loadingAudioKey === key ? (
															<Loader2 className="h-3 w-3 animate-spin" />
														) : playingKey === key ? (
															<Square className="h-3 w-3 fill-current text-primary" />
														) : (
															<Play className="h-3 w-3 fill-current" />
														)}
														<span>{playingKey === key ? 'Stop' : 'Listen'}</span>
													</Button>
													<Button
														type="button"
														variant="ghost"
														size="sm"
														disabled={busyKey === key}
														onClick={() => void handleRemoveSample(entry.name, s.source)}
														className="h-7 w-7 p-0 text-muted-foreground hover:text-destructive"
														title="Remove sample"
														aria-label={`Remove sample ${s.source}`}>
														<X className="h-3.5 w-3.5" />
													</Button>
												</div>
											</div>
										)
									})}
								</div>
							)}
						</div>
					)
				})
			)}
		</SettingsGroup>
	)
}

/** Bulk cleanup for the projects folder: one row, one confirmation, everything Vibe saved goes. */
function DeleteAllProjectsRow({ projectsPath }: { projectsPath: string | null }) {
	const [count, setCount] = useState<number | null>(null)
	const [deleting, setDeleting] = useState(false)

	const refresh = useCallback(() => {
		void listTranscripts(projectsPath).then((entries) => setCount(entries.length))
	}, [projectsPath])

	useEffect(() => {
		refresh()
		// Saves and single-row deletes happen in the main window; both announce themselves.
		window.addEventListener(TRANSCRIPTS_CHANGED_EVENT, refresh)
		return () => window.removeEventListener(TRANSCRIPTS_CHANGED_EVENT, refresh)
	}, [refresh])

	async function deleteAll() {
		if (!count) return
		const confirmed = await dialog.ask(m.deleteAllProjectsBody({ count: String(count) }), { title: m.deleteAllProjects(), kind: 'warning' })
		if (!confirmed) return
		setDeleting(true)
		try {
			const { deleted, failed } = await deleteAllTranscripts(projectsPath)
			// The sidebar in the main window is listening — it drops the rows as soon as this fires.
			notifyTranscriptsChanged()
			refresh()
			toast.success(m.deleteAllProjectsDone({ count: String(deleted) }))
			if (failed) toast.error(m.deleteAllProjectsFailed({ count: String(failed) }))
		} finally {
			setDeleting(false)
		}
	}

	return (
		<ActionRow
			label={m.deleteAllProjects()}
			description={count ? m.deleteAllProjectsInfo({ count: String(count) }) : m.noProjectsYet()}
			icon={<Trash2 className="h-4 w-4" />}
			onClick={() => void deleteAll()}
			disabled={deleting || !count}
			destructive
			activateOnClick
		/>
	)
}

export function TranscriptionSection({ vm, onOpenAutoExport }: { vm: SettingsViewModel; onOpenAutoExport: () => void }) {
	const projectsPath = vm.preference.projectsPath ?? vm.defaultProjectsPath
	const autoExport = vm.preference.autoExport

	return (
		<div className="space-y-6">
			<SettingsGroup>
				{/* LanguageInput lives outside this page; reflow it into a settings row. */}
				<div className="[&>div]:flex [&>div]:min-h-[52px] [&>div]:items-center [&>div]:justify-between [&>div]:gap-4 [&>div]:space-y-0 [&>div]:px-4 [&>div]:py-2.5 [&_label]:text-sm [&_label]:font-normal [&_button]:h-9 [&_button]:w-52 [&_button]:rounded-lg">
					<LanguageInput />
				</div>
				<SettingsRow label={m.autoExport()} description={autoExport.enabled ? describeAutoExport(autoExport) : m.autoExportInfo()}>
					<div className="flex items-center gap-3">
						<Button variant="outline" size="sm" className="rounded-lg" onClick={onOpenAutoExport}>
							{m.autoExportChange()}
						</Button>
						<Switch checked={autoExport.enabled} onCheckedChange={(enabled) => vm.preference.setAutoExport({ ...autoExport, enabled })} />
					</div>
				</SettingsRow>
				<SettingsRow label={m.playSoundOnFinish()}>
					<Switch checked={vm.preference.soundOnFinish} onCheckedChange={vm.preference.setSoundOnFinish} />
				</SettingsRow>
				<SettingsRow label={m.focusWindowOnFinish()}>
					<Switch checked={vm.preference.focusOnFinish} onCheckedChange={vm.preference.setFocusOnFinish} />
				</SettingsRow>
			</SettingsGroup>

			<SettingsGroup title={m.projectsFolder()}>
				<SettingsRow
					label={
						<span title={projectsPath} className="block truncate font-mono text-xs text-muted-foreground">
							{projectsPath}
						</span>
					}>
					{vm.preference.projectsPath && (
						<Button variant="ghost" size="sm" onMouseDown={vm.resetProjectsPath}>
							{m.resetToDefault()}
						</Button>
					)}
					<Button variant="outline" size="sm" onMouseDown={vm.changeProjectsPath}>
						{m.changeProjectsFolder()}
					</Button>
				</SettingsRow>
				<DeleteAllProjectsRow projectsPath={vm.preference.projectsPath} />
			</SettingsGroup>

			<VoiceprintsGroup projectsPath={projectsPath} />
		</div>
	)
}
