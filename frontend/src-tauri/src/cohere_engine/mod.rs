//! Local transcription with Cohere Transcribe 2.0 Nano, and speaker labels with
//! NVIDIA Nemotron-3-Diarization. Both run on the CPU through ONNX Runtime.
//!
//! - `files`: the pinned model files and their download
//! - `engine`: loading, transcription with word times, diarization
//! - `speakers`: joins words and speaker spans into labelled turns
//! - `commands`: Tauri commands

pub mod commands;
pub mod engine;
pub mod files;
pub mod speakers;

/// Provider name in the saved transcript settings.
pub const PROVIDER: &str = "cohere";
