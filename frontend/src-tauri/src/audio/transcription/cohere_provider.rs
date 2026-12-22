// audio/transcription/cohere_provider.rs
//
// Live transcription with Cohere Transcribe.

use super::provider::{TranscriptResult, TranscriptionError, TranscriptionProvider};
use crate::cohere_engine::engine::{model_language, CohereEngine};
use async_trait::async_trait;
use std::sync::Arc;

pub struct CohereProvider {
    engine: Arc<CohereEngine>,
}

impl CohereProvider {
    pub fn new(engine: Arc<CohereEngine>) -> Self {
        Self { engine }
    }
}

#[async_trait]
impl TranscriptionProvider for CohereProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let language = model_language(language.as_deref())
            .ok_or_else(|| TranscriptionError::UnsupportedLanguage(language.unwrap_or_default()))?;
        let engine = self.engine.clone();
        let text = tokio::task::spawn_blocking(move || engine.transcribe(&audio, language))
            .await
            .map_err(|error| TranscriptionError::EngineFailed(error.to_string()))?
            .map_err(|error| TranscriptionError::EngineFailed(error.to_string()))?;
        Ok(TranscriptResult { text, confidence: None, is_partial: false })
    }

    async fn is_model_loaded(&self) -> bool {
        let engine = self.engine.clone();
        tokio::task::spawn_blocking(move || engine.is_loaded()).await.unwrap_or(false)
    }

    async fn get_current_model(&self) -> Option<String> {
        self.is_model_loaded()
            .await
            .then(|| crate::cohere_engine::files::MODEL_NAME.to_string())
    }

    fn provider_name(&self) -> &'static str {
        "Cohere Transcribe"
    }
}
