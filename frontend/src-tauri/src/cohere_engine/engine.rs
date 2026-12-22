//! Loads the models and runs them. Calls block, so run them on a blocking thread.

use super::files;
use super::speakers::{SpeakerSpan, Word};
use anyhow::{anyhow, Result};
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer, StreamingProfile};
use parakeet_rs::{CohereASR, ExecutionConfig, TimestampMode, TranscriptMode};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

const SAMPLE_RATE: f64 = 16_000.0;
/// Audio handed to the diarizer between two progress reports.
const DIARIZATION_STEP_SAMPLES: usize = 60 * 16_000;
/// Languages the model was trained on.
const LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// The model language for a saved preference. The automatic settings mean English,
/// because detection is unreliable on short pieces of accented speech.
pub fn model_language(preference: Option<&str>) -> Option<&'static str> {
    match preference {
        None | Some("" | "auto" | "auto-translate") => Some("en"),
        Some(code) => LANGUAGES.iter().copied().find(|language| *language == code),
    }
}

/// Text placed between words.
pub fn word_separator(language: &str) -> &'static str {
    if matches!(language, "ja" | "zh") { "" } else { " " }
}

fn execution_config() -> Result<ExecutionConfig> {
    Ok(ExecutionConfig::new().with_environment(crate::onnx_env::environment()?.clone()))
}

pub struct CohereEngine {
    root: PathBuf,
    asr: Arc<Mutex<Option<CohereASR>>>,
}

impl CohereEngine {
    pub fn new(root: PathBuf) -> Self {
        Self { root, asr: Arc::new(Mutex::new(None)) }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A panic inside the model must not disable transcription for good.
    fn asr(&self) -> MutexGuard<'_, Option<CohereASR>> {
        self.asr.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn load(&self) -> Result<()> {
        let mut asr = self.asr();
        if asr.is_none() {
            if !files::all_present(&self.root, files::FILES) {
                return Err(anyhow!(
                    "The Cohere Transcribe model is not downloaded. Download it in the transcription settings."
                ));
            }
            let model = CohereASR::from_pretrained(files::asr_dir(&self.root), Some(execution_config()?))
                .map_err(|error| anyhow!("Failed to load Cohere Transcribe: {error}"))?;
            *asr = Some(model);
            log::info!("Loaded {}", files::MODEL_NAME);
        }
        Ok(())
    }

    pub fn unload(&self) {
        if self.asr().take().is_some() {
            log::info!("Unloaded {}", files::MODEL_NAME);
        }
    }

    /// Waits for a running transcription to finish.
    pub fn is_loaded(&self) -> bool {
        self.asr().is_some()
    }

    /// Text only, for live transcription. `audio` is 16 kHz mono.
    pub fn transcribe(&self, audio: &[f32], language: &str) -> Result<String> {
        let mut asr = self.asr();
        let model = asr.as_mut().ok_or_else(|| anyhow!("No transcription model is loaded"))?;
        let result = model
            .transcribe(audio, Some(language), TranscriptMode::Verbatim, None)
            .map_err(|error| anyhow!("Cohere Transcribe failed: {error}"))?;
        Ok(result.text)
    }

    /// Words with times. `start` is where `audio` begins in the recording, in seconds.
    pub fn transcribe_words(
        &self,
        audio: &[f32],
        language: &str,
        start: f64,
        segment: usize,
    ) -> Result<Vec<Word>> {
        let mut asr = self.asr();
        let model = asr.as_mut().ok_or_else(|| anyhow!("No transcription model is loaded"))?;
        let result = model
            .transcribe(audio, Some(language), TranscriptMode::Verbatim, Some(TimestampMode::Words))
            .map_err(|error| anyhow!("Cohere Transcribe failed: {error}"))?;
        // Text without word times still belongs in the transcript.
        if result.tokens.is_empty() && !result.text.trim().is_empty() {
            return Ok(vec![Word {
                text: result.text.trim().to_string(),
                start,
                end: start + audio.len() as f64 / SAMPLE_RATE,
                segment,
            }]);
        }
        Ok(result
            .tokens
            .into_iter()
            .map(|token| Word {
                text: token.text.trim().to_string(),
                start: start + token.start as f64,
                end: start + token.end as f64,
                segment,
            })
            .filter(|word| !word.text.is_empty())
            .collect())
    }

    /// Load the speaker model. It is used once per file, so the caller drops it.
    pub fn diarizer(&self) -> Result<Diarizer> {
        let mut model = Sortformer::with_config(
            files::diarization_file(&self.root),
            Some(execution_config()?),
            DiarizationConfig::default(),
        )
        .map_err(|error| anyhow!("Failed to load the speaker model: {error}"))?;
        model
            .set_profile(StreamingProfile::offline())
            .map_err(|error| anyhow!("Failed to set up the speaker model: {error}"))?;
        Ok(Diarizer(model))
    }
}

pub struct Diarizer(Sortformer);

impl Diarizer {
    /// Who spoke when. `on_progress` gets the share done and returns false to cancel.
    /// Returns `None` when cancelled.
    pub fn run(
        &mut self,
        audio: &[f32],
        mut on_progress: impl FnMut(f32) -> bool,
    ) -> Result<Option<Vec<SpeakerSpan>>> {
        self.0.reset_state();
        let mut segments = Vec::new();
        let mut fed = 0;
        for step in audio.chunks(DIARIZATION_STEP_SAMPLES) {
            if !on_progress(fed as f32 / audio.len() as f32) {
                return Ok(None);
            }
            segments.extend(self.0.feed(step).map_err(|e| anyhow!("Speaker detection failed: {e}"))?);
            fed += step.len();
        }
        segments.extend(self.0.flush().map_err(|e| anyhow!("Speaker detection failed: {e}"))?);
        Ok(Some(
            segments
                .into_iter()
                .map(|segment| SpeakerSpan {
                    start: segment.start as f64 / SAMPLE_RATE,
                    end: segment.end as f64 / SAMPLE_RATE,
                    speaker: segment.speaker_id,
                })
                .collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_language_is_english_and_unknown_is_rejected() {
        assert_eq!(model_language(None), Some("en"));
        assert_eq!(model_language(Some("auto")), Some("en"));
        assert_eq!(model_language(Some("de")), Some("de"));
        assert_eq!(model_language(Some("sv")), None);
    }
}
