//! Local transcription on the CPU with models that are neither Whisper nor Parakeet:
//! Cohere Transcribe (through ONNX Runtime) and Qwen3-ASR (through the qwen-asr crate).
//!
//! - `qwen`: Qwen3-ASR, on macOS only
//! - `files`: the pinned model files and their download
//! - `engine`: languages, loading and transcription
//! - `commands`: Tauri commands
//!
//! To add a model of a known provider, add it to `files::MODELS`.

pub mod commands;
pub mod engine;
pub mod files;
#[cfg(target_os = "macos")]
mod qwen;

/// Provider names in the saved transcript settings.
pub const COHERE: &str = "cohere";
pub const QWEN: &str = "qwen";

/// The provider constant for a saved provider name, or `None` when another engine runs it.
pub fn provider(name: &str) -> Option<&'static str> {
    [COHERE, QWEN].into_iter().find(|provider| *provider == name)
}
