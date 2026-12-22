//! Loads a model and runs it. Calls block, so run them on a blocking thread.

use super::files::{self, ModelSpec};
#[cfg(target_os = "macos")]
use super::{qwen::{self, QwenModel}, QWEN};
use super::COHERE;
use anyhow::{anyhow, Result};
use parakeet_rs::{CohereASR, ExecutionConfig, TranscriptMode};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

/// The model detects the language itself.
pub(super) const AUTO: &str = "auto";
const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// The language to give a provider's models for a saved preference, or `None` when
/// they do not support it.
pub fn model_language(provider: &str, preference: Option<&str>) -> Option<&'static str> {
    let preference = match preference {
        None | Some("" | "auto" | "auto-translate") => AUTO,
        // The app uses the Tagalog code, Qwen the Filipino one.
        Some("tl") => "fil",
        Some(code) => code,
    };
    match (provider, preference) {
        // Cohere Transcribe has no language detection.
        (COHERE, AUTO) => Some("en"),
        (COHERE, code) => COHERE_LANGUAGES.iter().copied().find(|language| *language == code),
        #[cfg(target_os = "macos")]
        (QWEN, AUTO) => Some(AUTO),
        #[cfg(target_os = "macos")]
        (QWEN, code) => qwen::language_code(code),
        _ => None,
    }
}

enum Model {
    Cohere(CohereASR),
    #[cfg(target_os = "macos")]
    Qwen(QwenModel),
}

impl Model {
    fn load(spec: &ModelSpec, dir: PathBuf) -> Result<Self> {
        match spec.provider {
            COHERE => {
                let environment = crate::onnx_env::environment()?.clone();
                let config = ExecutionConfig::new().with_environment(environment);
                Ok(Self::Cohere(CohereASR::from_pretrained(dir, Some(config))?))
            }
            #[cfg(target_os = "macos")]
            QWEN => Ok(Self::Qwen(QwenModel::load(&dir)?)),
            other => Err(anyhow!("unknown provider '{other}'")),
        }
    }

    fn transcribe(&mut self, audio: &[f32], language: &str) -> Result<String> {
        match self {
            Self::Cohere(model) => Ok(model
                .transcribe(audio, Some(language), TranscriptMode::Verbatim, None)?
                .text),
            #[cfg(target_os = "macos")]
            Self::Qwen(model) => model.transcribe(audio, language),
        }
    }
}

struct Loaded {
    name: &'static str,
    model: Model,
}

/// Holds at most one loaded model.
pub struct LocalAsrEngine {
    models_dir: PathBuf,
    loaded: Mutex<Option<Loaded>>,
}

impl LocalAsrEngine {
    pub fn new(models_dir: PathBuf) -> Self {
        Self { models_dir, loaded: Mutex::new(None) }
    }

    pub fn dir(&self, spec: &ModelSpec) -> PathBuf {
        self.models_dir.join(spec.dir)
    }

    /// A panic inside a model must not disable transcription for good.
    fn loaded(&self) -> MutexGuard<'_, Option<Loaded>> {
        self.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Load the named model. Another loaded model is dropped first to free its memory.
    pub fn load(&self, name: &str) -> Result<()> {
        let spec = files::find(name).ok_or_else(|| anyhow!("Unknown model '{name}'"))?;
        let mut loaded = self.loaded();
        if loaded.as_ref().is_some_and(|current| current.name == spec.name) {
            return Ok(());
        }
        if !files::all_present(&self.dir(spec), spec.files) {
            return Err(anyhow!(
                "The model '{name}' is not downloaded. Download it in the transcription settings."
            ));
        }
        *loaded = None;
        let model = Model::load(spec, self.dir(spec))
            .map_err(|error| anyhow!("Failed to load '{name}': {error}"))?;
        *loaded = Some(Loaded { name: spec.name, model });
        log::info!("Loaded {name}");
        Ok(())
    }

    pub fn unload(&self) {
        if let Some(loaded) = self.loaded().take() {
            log::info!("Unloaded {}", loaded.name);
        }
    }

    /// Waits for a running transcription to finish.
    pub fn loaded_model(&self) -> Option<&'static str> {
        self.loaded().as_ref().map(|loaded| loaded.name)
    }

    /// `audio` is 16 kHz mono, at most 35 seconds. `language` comes from `model_language`.
    pub fn transcribe(&self, audio: &[f32], language: &str) -> Result<String> {
        let mut loaded = self.loaded();
        let loaded = loaded.as_mut().ok_or_else(|| anyhow!("No model is loaded"))?;
        loaded
            .model
            .transcribe(audio, language)
            .map_err(|error| anyhow!("{} failed: {error}", loaded.name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cohere_uses_english_when_automatic() {
        assert_eq!(model_language(COHERE, None), Some("en"));
        assert_eq!(model_language(COHERE, Some("auto")), Some("en"));
        assert_eq!(model_language(COHERE, Some("de")), Some("de"));
        assert_eq!(model_language(COHERE, Some("sv")), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qwen_detects_the_language_when_automatic() {
        assert_eq!(model_language(QWEN, None), Some("auto"));
        assert_eq!(model_language(QWEN, Some("auto-translate")), Some("auto"));
        assert_eq!(model_language(QWEN, Some("yue")), Some("yue"));
        assert_eq!(model_language(QWEN, Some("tl")), Some("fil"));
        assert_eq!(model_language(QWEN, Some("cy")), None);
    }
}
