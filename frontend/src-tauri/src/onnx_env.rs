//! The one ONNX Runtime environment of this process.
//!
//! ort allows a single environment per process, so speech detection, Parakeet,
//! Cohere Transcribe and diarization all take it from here.

use anyhow::{anyhow, Result};
use ort::environment::Environment;
use std::sync::OnceLock;

static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Windows only: create the environment from the bundled DLL at startup.
#[cfg(target_os = "windows")]
pub(crate) fn init_from_library(path: &std::path::Path) -> Result<(), String> {
    ENVIRONMENT
        .get_or_init(|| {
            std::panic::catch_unwind(|| {
                ort::init_from(path)
                    .map_err(|error| error.to_string())?
                    .with_telemetry(false)
                    .build()
                    .map_err(|error| error.to_string())
            })
            .unwrap_or_else(|_| Err("ONNX Runtime initialization panicked".to_string()))
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

/// The shared environment. Created on first use, except on Windows, where
/// startup has to load the bundled DLL first.
pub(crate) fn environment() -> Result<&'static Environment> {
    crate::ensure_onnx_runtime_available()?;
    ENVIRONMENT
        .get_or_init(|| {
            ort::init()
                .with_telemetry(false)
                .build()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| anyhow!("ONNX Runtime unavailable: {error}"))
}
