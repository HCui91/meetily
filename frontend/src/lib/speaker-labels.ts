import { useSyncExternalStore } from 'react';
import { invoke } from '@tauri-apps/api/core';

export const SPEAKER_LABEL_PROVIDER = 'cohere';
const STORAGE_KEY = 'autoSpeakerLabels';

/** Label speakers by itself after each recording. On unless the user turned it off. */
export function loadAutoSpeakerLabels(): boolean {
  return typeof window === 'undefined' || localStorage.getItem(STORAGE_KEY) !== 'false';
}

export function saveAutoSpeakerLabels(enabled: boolean): void {
  localStorage.setItem(STORAGE_KEY, String(enabled));
}

/** "Speaker 1: text", or the plain text when the speaker is unknown. */
export function withSpeaker({ speaker, text }: { speaker?: string; text: string }): string {
  return speaker ? `${speaker}: ${text}` : text;
}

// Meetings whose speakers are being labelled in the background.
const pending = new Set<string>();
const listeners = new Set<() => void>();

function setPending(meetingId: string, isPending: boolean): void {
  if (isPending) pending.add(meetingId);
  else pending.delete(meetingId);
  listeners.forEach((listener) => listener());
}

export function isLabellingSpeakers(meetingId: string): boolean {
  return pending.has(meetingId);
}

export function finishSpeakerLabels(meetingId: string): void {
  setPending(meetingId, false);
}

export function useIsLabellingSpeakers(meetingId: string | null): boolean {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => meetingId !== null && pending.has(meetingId),
    () => false,
  );
}

/**
 * Transcribe a new recording again with speaker labels, if the user's settings ask
 * for it. Returns once the job has started. SpeakerLabelsListener reports the end.
 */
export async function startSpeakerLabels(
  meetingId: string,
  meetingFolderPath: string | null,
  language: string,
): Promise<boolean> {
  if (!meetingFolderPath || !loadAutoSpeakerLabels()) return false;

  const config = await invoke<{ provider: string; model: string } | null>('api_get_transcript_config');
  if (config?.provider !== SPEAKER_LABEL_PROVIDER) return false;

  setPending(meetingId, true);
  try {
    await invoke('start_retranscription_command', {
      meetingId,
      meetingFolderPath,
      language: language.startsWith('auto') ? null : language,
      model: config.model,
      provider: config.provider,
    });
    return true;
  } catch (error) {
    setPending(meetingId, false);
    throw error;
  }
}
