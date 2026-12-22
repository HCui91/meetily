import { afterAll, beforeEach, describe, expect, mock, test } from 'bun:test';

// Bun shares module mocks between test files.
const originalCore = { ...await import('@tauri-apps/api/core') };
const originalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
afterAll(() => {
  mock.module('@tauri-apps/api/core', () => originalCore);
  for (const [name, value] of [['localStorage', originalStorage], ['window', originalWindow]] as const) {
    if (value) Object.defineProperty(globalThis, name, value);
    else Reflect.deleteProperty(globalThis, name);
  }
});

const calls: { command: string; args: unknown }[] = [];
let provider = 'cohere';
let startFails = false;

mock.module('@tauri-apps/api/core', () => ({
  invoke: async (command: string, args: unknown) => {
    calls.push({ command, args });
    if (command === 'api_get_transcript_config') return { provider, model: 'nano' };
    if (command === 'start_retranscription_command' && startFails) throw new Error('busy');
    return null;
  },
}));

const store = new Map<string, string>();
Object.assign(globalThis, {
  window: globalThis.window ?? globalThis,
  localStorage: {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => void store.set(key, value),
  },
});

const labels = await import('../../src/lib/speaker-labels');
const started = () => calls.filter(({ command }) => command === 'start_retranscription_command');

describe('speaker labels', () => {
  beforeEach(() => {
    calls.length = 0;
    provider = 'cohere';
    startFails = false;
    store.clear();
    labels.finishSpeakerLabels('m1');
  });

  test('puts the speaker in front of the text', () => {
    expect(labels.withSpeaker({ speaker: 'You', text: 'hi' })).toBe('You: hi');
    expect(labels.withSpeaker({ text: 'hi' })).toBe('hi');
  });

  test('starts by default and stays pending until it is finished', async () => {
    expect(await labels.startSpeakerLabels('m1', '/rec', 'auto-translate')).toBeTrue();
    expect(started()[0].args).toEqual({
      meetingId: 'm1', meetingFolderPath: '/rec', language: null, model: 'nano', provider: 'cohere',
    });
    expect(labels.isLabellingSpeakers('m1')).toBeTrue();
    labels.finishSpeakerLabels('m1');
    expect(labels.isLabellingSpeakers('m1')).toBeFalse();
  });

  test('does nothing when turned off, without audio, or with another model', async () => {
    labels.saveAutoSpeakerLabels(false);
    expect(await labels.startSpeakerLabels('m1', '/rec', 'en')).toBeFalse();
    labels.saveAutoSpeakerLabels(true);
    expect(await labels.startSpeakerLabels('m1', null, 'en')).toBeFalse();
    provider = 'parakeet';
    expect(await labels.startSpeakerLabels('m1', '/rec', 'en')).toBeFalse();
    expect(started()).toHaveLength(0);
  });

  test('is not pending when the job could not start', async () => {
    startFails = true;
    await expect(labels.startSpeakerLabels('m1', '/rec', 'en')).rejects.toThrow('busy');
    expect(labels.isLabellingSpeakers('m1')).toBeFalse();
  });
});
