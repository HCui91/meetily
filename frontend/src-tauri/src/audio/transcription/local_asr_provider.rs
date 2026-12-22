// audio/transcription/local_asr_provider.rs
//
// Live transcription with the models in local_asr.

use super::provider::{TranscriptResult, TranscriptionError, TranscriptionProvider};
use crate::local_asr::engine::{model_language, LocalAsrEngine};
use async_trait::async_trait;
use std::sync::Arc;

pub struct LocalAsrProvider {
    provider: &'static str,
    engine: Arc<LocalAsrEngine>,
}

impl LocalAsrProvider {
    pub fn new(provider: &'static str, engine: Arc<LocalAsrEngine>) -> Self {
        Self { provider, engine }
    }
}

#[async_trait]
impl TranscriptionProvider for LocalAsrProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let language = model_language(self.provider, language.as_deref())
            .ok_or_else(|| TranscriptionError::UnsupportedLanguage(language.unwrap_or_default()))?;
        let engine = self.engine.clone();
        let text = tokio::task::spawn_blocking(move || engine.transcribe(&audio, language))
            .await
            .map_err(|error| TranscriptionError::EngineFailed(error.to_string()))?
            .map_err(|error| TranscriptionError::EngineFailed(error.to_string()))?;
        Ok(TranscriptResult { text, confidence: None, is_partial: false })
    }

    async fn is_model_loaded(&self) -> bool {
        self.get_current_model().await.is_some()
    }

    async fn get_current_model(&self) -> Option<String> {
        let engine = self.engine.clone();
        tokio::task::spawn_blocking(move || engine.loaded_model()).await.ok().flatten().map(str::to_string)
    }

    fn provider_name(&self) -> &'static str {
        self.provider
    }
}
