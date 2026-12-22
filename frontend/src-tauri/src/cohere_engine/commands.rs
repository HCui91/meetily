use super::engine::{model_language, CohereEngine};
use super::files::{self, Outcome};
use serde::Serialize;
use std::sync::{Arc, Mutex, OnceLock};
use tauri::{command, AppHandle, Emitter, Manager, Runtime};
use tokio_util::sync::CancellationToken;

static ENGINE: OnceLock<Arc<CohereEngine>> = OnceLock::new();
static DOWNLOAD: Mutex<Option<Download>> = Mutex::new(None);

struct Download {
    cancel: CancellationToken,
    percent: u8,
}

/// Clears the running download, also when the command is dropped.
struct DownloadGuard;

impl Drop for DownloadGuard {
    fn drop(&mut self) {
        *download_state() = None;
    }
}

fn download_state() -> std::sync::MutexGuard<'static, Option<Download>> {
    DOWNLOAD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Same JSON shape as the Whisper and Parakeet model lists.
#[derive(Debug, Clone, Serialize)]
pub enum ModelStatus {
    Available,
    Missing,
    Downloading { progress: u8 },
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub size_mb: u32,
    pub status: ModelStatus,
}

/// Call once at startup, before any other function here.
pub fn set_models_directory<R: Runtime>(app: &AppHandle<R>) {
    match app.path().app_data_dir() {
        Ok(dir) => {
            let _ = ENGINE.set(Arc::new(CohereEngine::new(dir.join("models").join("cohere"))));
        }
        Err(error) => log::error!("No app data folder for the Cohere models: {error}"),
    }
}

pub fn engine() -> Result<Arc<CohereEngine>, String> {
    ENGINE.get().cloned().ok_or_else(|| "Cohere Transcribe is not initialized".to_string())
}

/// Load the model before a recording starts.
pub async fn prepare_for_recording() -> Result<(), String> {
    let preference = crate::get_language_preference_internal();
    if model_language(preference.as_deref()).is_none() {
        return Err(format!(
            "Cohere Transcribe does not support the language '{}'. Choose another language or model.",
            preference.unwrap_or_default()
        ));
    }
    let engine = engine()?;
    tokio::task::spawn_blocking(move || engine.load())
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())
}

pub async fn unload() {
    if let Ok(engine) = engine() {
        let _ = tokio::task::spawn_blocking(move || engine.unload()).await;
    }
}

fn is_downloaded() -> Result<bool, String> {
    Ok(files::all_present(engine()?.root(), files::FILES))
}

#[command]
pub async fn cohere_init() -> Result<(), String> {
    engine().map(|_| ())
}

#[command]
pub async fn cohere_get_available_models() -> Result<Vec<ModelInfo>, String> {
    let downloading = download_state().as_ref().map(|download| download.percent);
    let status = match downloading {
        Some(progress) => ModelStatus::Downloading { progress },
        None if is_downloaded()? => ModelStatus::Available,
        None => ModelStatus::Missing,
    };
    Ok(vec![ModelInfo {
        name: files::MODEL_NAME.to_string(),
        size_mb: (files::total_bytes(files::FILES) / 1_000_000) as u32,
        status,
    }])
}

#[command]
pub async fn cohere_has_available_models() -> Result<bool, String> {
    is_downloaded()
}

#[command]
pub async fn cohere_download_model<R: Runtime>(app: AppHandle<R>) -> Result<(), String> {
    let engine = engine()?;
    let cancel = CancellationToken::new();
    {
        let mut state = download_state();
        if state.is_some() {
            return Err("The model is already downloading".to_string());
        }
        *state = Some(Download { cancel: cancel.clone(), percent: 0 });
    }
    let guard = DownloadGuard;

    let result = files::download(engine.root(), &cancel, |progress| {
        let percent = (progress.downloaded * 100 / progress.total.max(1)) as u8;
        if let Some(download) = download_state().as_mut() {
            download.percent = percent;
        }
        let _ = app.emit(
            "cohere-model-download-progress",
            serde_json::json!({
                "modelName": files::MODEL_NAME,
                "progress": percent,
                "downloaded_mb": progress.downloaded as f64 / 1e6,
                "total_mb": progress.total as f64 / 1e6,
                "speed_mbps": progress.bytes_per_second / 1e6,
                "status": "downloading"
            }),
        );
    })
    .await;
    // Listeners ask for the status again, so the download must count as ended first.
    drop(guard);

    match result {
        Ok(Outcome::Complete) => {
            log::info!("Downloaded {}", files::MODEL_NAME);
            let _ = app.emit(
                "cohere-model-download-complete",
                serde_json::json!({ "modelName": files::MODEL_NAME }),
            );
            crate::tray::update_tray_menu(&app);
            Ok(())
        }
        Ok(Outcome::Cancelled) => {
            let _ = app.emit(
                "cohere-model-download-progress",
                serde_json::json!({
                    "modelName": files::MODEL_NAME,
                    "progress": 0,
                    "status": "cancelled"
                }),
            );
            Ok(())
        }
        Err(error) => {
            log::error!("Cohere model download failed: {error:#}");
            let _ = app.emit(
                "cohere-model-download-error",
                serde_json::json!({ "modelName": files::MODEL_NAME, "error": error.to_string() }),
            );
            Err(error.to_string())
        }
    }
}

#[command]
pub async fn cohere_cancel_download() -> Result<(), String> {
    if let Some(download) = download_state().as_ref() {
        download.cancel.cancel();
    }
    Ok(())
}

/// Remove the downloaded files, including partial ones.
#[command]
pub async fn cohere_delete_model() -> Result<(), String> {
    if download_state().is_some() {
        return Err("Cancel the download first".to_string());
    }
    if crate::audio::recording_commands::is_recording().await {
        return Err("Stop the recording first".to_string());
    }
    unload().await;
    let root = engine()?.root().to_path_buf();
    if root.exists() {
        tokio::fs::remove_dir_all(&root)
            .await
            .map_err(|error| format!("Failed to delete the model: {error}"))?;
    }
    Ok(())
}
