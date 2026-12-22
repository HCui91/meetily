// Models that the Rust module local_asr runs.

export const LOCAL_ASR_PROVIDERS = ['cohere', 'qwen'] as const;
export type LocalAsrProvider = (typeof LOCAL_ASR_PROVIDERS)[number];

export function isLocalAsrProvider(provider: string | undefined): provider is LocalAsrProvider {
  return LOCAL_ASR_PROVIDERS.some((known) => known === provider);
}

interface ModelDisplay {
  title: string;
  description: string;
}

const MODEL_DISPLAY: Record<string, ModelDisplay> = {
  'cohere-transcribe-2.0-nano-int8': {
    title: 'Cohere Transcribe Nano',
    description: 'Fast, with few errors in our tests on English meetings. 14 languages.',
  },
  'qwen3-asr-0.6b': {
    title: 'Qwen3-ASR 0.6B',
    description: '30 languages, and it can detect which one you speak. Takes 2.5 GB on disk.',
  },
  'qwen3-asr-1.7b': {
    title: 'Qwen3-ASR 1.7B',
    description: 'The same 30 languages with fewer errors, but slower. Takes 6.4 GB on disk.',
  },
};

export function getLocalAsrModelDisplay(modelName: string): ModelDisplay {
  return MODEL_DISPLAY[modelName] ?? { title: modelName, description: '' };
}

interface Language {
  code: string;
  name: string;
}

// Keep in step with COHERE_LANGUAGES in local_asr/engine.rs. The Qwen list comes from
// the qwen-asr crate, except that the app uses the code "tl" for Filipino.
const LANGUAGES: Record<LocalAsrProvider, Language[]> = {
  cohere: [
    { code: 'auto', name: 'Automatic (English)' },
    { code: 'en', name: 'English' },
    { code: 'ar', name: 'Arabic' },
    { code: 'zh', name: 'Chinese' },
    { code: 'nl', name: 'Dutch' },
    { code: 'fr', name: 'French' },
    { code: 'de', name: 'German' },
    { code: 'el', name: 'Greek' },
    { code: 'it', name: 'Italian' },
    { code: 'ja', name: 'Japanese' },
    { code: 'ko', name: 'Korean' },
    { code: 'pl', name: 'Polish' },
    { code: 'pt', name: 'Portuguese' },
    { code: 'es', name: 'Spanish' },
    { code: 'vi', name: 'Vietnamese' },
  ],
  qwen: [
    { code: 'auto', name: 'Auto Detect (Original Language)' },
    { code: 'en', name: 'English' },
    { code: 'ar', name: 'Arabic' },
    { code: 'yue', name: 'Cantonese' },
    { code: 'zh', name: 'Chinese' },
    { code: 'cs', name: 'Czech' },
    { code: 'da', name: 'Danish' },
    { code: 'nl', name: 'Dutch' },
    { code: 'tl', name: 'Filipino' },
    { code: 'fi', name: 'Finnish' },
    { code: 'fr', name: 'French' },
    { code: 'de', name: 'German' },
    { code: 'el', name: 'Greek' },
    { code: 'hi', name: 'Hindi' },
    { code: 'hu', name: 'Hungarian' },
    { code: 'id', name: 'Indonesian' },
    { code: 'it', name: 'Italian' },
    { code: 'ja', name: 'Japanese' },
    { code: 'ko', name: 'Korean' },
    { code: 'mk', name: 'Macedonian' },
    { code: 'ms', name: 'Malay' },
    { code: 'fa', name: 'Persian' },
    { code: 'pl', name: 'Polish' },
    { code: 'pt', name: 'Portuguese' },
    { code: 'ro', name: 'Romanian' },
    { code: 'ru', name: 'Russian' },
    { code: 'es', name: 'Spanish' },
    { code: 'sv', name: 'Swedish' },
    { code: 'th', name: 'Thai' },
    { code: 'tr', name: 'Turkish' },
    { code: 'vi', name: 'Vietnamese' },
  ],
};

/** The languages to offer for a provider, or `null` when another engine runs it. */
export function getLocalAsrLanguages(provider: string | undefined): Language[] | null {
  return isLocalAsrProvider(provider) ? LANGUAGES[provider] : null;
}
