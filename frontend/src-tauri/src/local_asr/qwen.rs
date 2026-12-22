//! Qwen3-ASR through the qwen-asr crate, which reads the original model files.
//! On first load the crate writes a smaller copy of the weights next to them.

use super::engine::AUTO;
use anyhow::{anyhow, Result};
use qwen_asr::config::{language_to_iso639, SUPPORTED_LANGUAGES};
use qwen_asr::context::QwenCtx;
use std::path::Path;

pub struct QwenModel(Box<QwenCtx>);

/// The crate's code for a language, or `None` when the model does not support it.
pub fn language_code(code: &str) -> Option<&'static str> {
    SUPPORTED_LANGUAGES
        .iter()
        .filter_map(|name| language_to_iso639(name))
        .find(|supported| *supported == code)
}

impl QwenModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let dir = dir.to_str().ok_or_else(|| anyhow!("the model path is not valid text"))?;
        let mut context = QwenCtx::load(dir).ok_or_else(|| anyhow!("the model files are not readable"))?;
        // The app splits the audio itself.
        context.segment_sec = 0.0;
        Ok(Self(Box::new(context)))
    }

    pub fn transcribe(&mut self, audio: &[f32], language: &str) -> Result<String> {
        let detect = language == AUTO;
        // An empty name clears the language of the previous call.
        let name = if detect {
            ""
        } else {
            SUPPORTED_LANGUAGES
                .iter()
                .copied()
                .find(|name| language_to_iso639(name) == Some(language))
                .ok_or_else(|| anyhow!("unknown language '{language}'"))?
        };
        self.0
            .set_force_language(name)
            .map_err(|_| anyhow!("unknown language '{language}'"))?;
        self.0.want_language_detection = detect;
        qwen_asr::transcribe::transcribe_audio(&mut self.0, audio)
            .ok_or_else(|| anyhow!("the model returned no result"))
    }
}
