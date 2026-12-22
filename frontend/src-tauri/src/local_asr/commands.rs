use super::engine::{model_language, LocalAsrEngine};
use super::files::{self, ModelSpec, Outcome};
use serde::Serialize;
use std::sync::{Arc, Mutex, OnceLock};
use tauri::{command, AppHandle, Emitter, Manager, Runtime};
use tokio_util::sync::CancellationToken;

static ENGINE: OnceLock<Arc<LocalAsrEngine>> = OnceLock::new();
static DOWNLOAD: Mutex<Option<Download>> = Mutex::new(None);

/// One download runs at a time.
struct Download {
    model: &'static str,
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
            let _ = ENGINE.set(Arc::new(LocalAsrEngine::new(dir.join("models"))));
        }
        Err(error) => log::error!("No app data folder for the transcription models: {error}"),
    }
}

pub fn engine() -> Result<Arc<LocalAsrEngine>, String> {
    ENGINE.get().cloned().ok_or_else(|| "The transcription models are not initialized".to_string())
}

/// The model language, or an error the user can act on.
pub fn supported_language(provider: &str, preference: Option<&str>) -> Result<&'static str, String> {
    model_language(provider, preference).ok_or_else(|| {
        format!(
            "This model does not support the language '{}'. Choose another language or model.",
            preference.unwrap_or_default()
        )
    })
}

/// Load the model before a recording starts.
pub async fn prepare_for_recording(provider: &str, model: String) -> Result<(), String> {
    supported_language(provider, crate::get_language_preference_internal().as_deref())?;
    load(model).await
}

pub async fn load(model: String) -> Result<(), String> {
    let engine = engine()?;
    tokio::task::spawn_blocking(move || engine.load(&model))
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())
}

pub async fn unload() {
    if let Ok(engine) = engine() {
        let _ = tokio::task::spawn_blocking(move || engine.unload()).await;
    }
}

/// Transcribe one piece of speech with the loaded model.
pub async fn transcribe(audio: Vec<f32>, language: &'static str) -> Result<String, String> {
    let engine = engine()?;
    tokio::task::spawn_blocking(move || engine.transcribe(&audio, language))
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())
}

fn find_model(name: &str) -> Result<&'static ModelSpec, String> {
    files::find(name).ok_or_else(|| format!("Unknown model '{name}'"))
}

#[command]
pub async fn local_asr_init() -> Result<(), String> {
    engine().map(|_| ())
}

#[command]
pub async fn local_asr_get_available_models(provider: String) -> Result<Vec<ModelInfo>, String> {
    let engine = engine()?;
    let downloading = download_state().as_ref().map(|download| (download.model, download.percent));
    Ok(files::MODELS
        .iter()
        .filter(|model| model.provider == provider)
        .map(|model| ModelInfo {
            name: model.name.to_string(),
            size_mb: (files::total_bytes(model.files) / 1_000_000) as u32,
            status: match downloading {
                Some((name, progress)) if name == model.name => ModelStatus::Downloading { progress },
                _ if files::all_present(&engine.dir(model), model.files) => ModelStatus::Available,
                _ => ModelStatus::Missing,
            },
        })
        .collect())
}

#[command]
pub async fn local_asr_has_available_models(provider: String) -> Result<bool, String> {
    let engine = engine()?;
    Ok(files::MODELS
        .iter()
        .any(|model| model.provider == provider && files::all_present(&engine.dir(model), model.files)))
}

#[command]
pub async fn local_asr_download_model<R: Runtime>(
    app: AppHandle<R>,
    model_name: String,
) -> Result<(), String> {
    let model = find_model(&model_name)?;
    let engine = engine()?;
    let cancel = CancellationToken::new();
    {
        let mut state = download_state();
        if state.is_some() {
            return Err("Another model is downloading. Wait for it or cancel it.".to_string());
        }
        *state = Some(Download { model: model.name, cancel: cancel.clone(), percent: 0 });
    }
    let guard = DownloadGuard;

    let result = files::download(&engine.dir(model), model, &cancel, |progress| {
        let percent = (progress.downloaded * 100 / progress.total.max(1)) as u8;
        if let Some(download) = download_state().as_mut() {
            download.percent = percent;
        }
        let _ = app.emit(
            "local-asr-model-download-progress",
            serde_json::json!({
                "modelName": model.name,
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
            log::info!("Downloaded {}", model.name);
            let _ = app.emit(
                "local-asr-model-download-complete",
                serde_json::json!({ "modelName": model.name }),
            );
            crate::tray::update_tray_menu(&app);
            Ok(())
        }
        Ok(Outcome::Cancelled) => {
            let _ = app.emit(
                "local-asr-model-download-progress",
                serde_json::json!({
                    "modelName": model.name,
                    "progress": 0,
                    "status": "cancelled"
                }),
            );
            Ok(())
        }
        Err(error) => {
            log::error!("Model download failed: {error:#}");
            let _ = app.emit(
                "local-asr-model-download-error",
                serde_json::json!({ "modelName": model.name, "error": error.to_string() }),
            );
            Err(error.to_string())
        }
    }
}

#[command]
pub async fn local_asr_cancel_download() -> Result<(), String> {
    if let Some(download) = download_state().as_ref() {
        download.cancel.cancel();
    }
    Ok(())
}

/// Remove the downloaded files of one model, including partial ones.
#[command]
pub async fn local_asr_delete_model(model_name: String) -> Result<(), String> {
    let model = find_model(&model_name)?;
    if download_state().is_some() {
        return Err("Cancel the download first".to_string());
    }
    if crate::audio::recording_commands::is_recording().await {
        return Err("Stop the recording first".to_string());
    }
    unload().await;
    let dir = engine()?.dir(model);
    if dir.exists() {
        tokio::fs::remove_dir_all(&dir)
            .await
            .map_err(|error| format!("Failed to delete the model: {error}"))?;
    }
    Ok(())
}
