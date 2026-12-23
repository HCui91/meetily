import { describe, expect, test } from 'bun:test';

import { modelOptionLabel } from '../../src/hooks/useTranscriptionModels';

describe('transcription model menu labels', () => {
  test('local models show their size', () => {
    expect(modelOptionLabel({
      provider: 'parakeet',
      name: 'parakeet-tdt-0.6b-v3-int8',
      displayName: '⚡ Parakeet: parakeet-tdt-0.6b-v3-int8',
      size_mb: 670.4,
    })).toBe('⚡ Parakeet: parakeet-tdt-0.6b-v3-int8 (670 MB)');
  });

  test('the OpenAI-compatible server has no size', () => {
    expect(modelOptionLabel({
      provider: 'openaiCompatible',
      name: 'qwen3-asr-1.7b',
      displayName: '🌐 OpenAI-compatible server: qwen3-asr-1.7b',
      size_mb: 0,
    })).toBe('🌐 OpenAI-compatible server: qwen3-asr-1.7b');
  });
});
