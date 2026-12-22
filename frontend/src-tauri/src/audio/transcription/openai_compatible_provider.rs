// audio/transcription/openai_compatible_provider.rs
//
// Remote transcription through an OpenAI-compatible `/audio/transcriptions`
// endpoint (for example a LAN llama-swap, vLLM or speaches server).
//
// Audio is sent as 16 kHz mono 16-bit PCM WAV, since some servers accept
// nothing else. Settings live in a Tauri store file rather than the database,
// so this build never adds a migration that other builds would not know.

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Runtime};
use tauri_plugin_store::StoreExt;

pub const PROVIDER_ID: &str = "openaiCompatible";

const STORE_FILE: &str = "openai_stt_config.json";
const STORE_KEY: &str = "config";
const SAMPLE_RATE: u32 = 16_000;
/// 0.1 s at 16 kHz, matching the worker's minimum.
const MIN_SAMPLES: usize = 1_600;
/// Long enough for a server to swap the model into memory on first use.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OpenAICompatibleSttConfig {
    /// Base URL such as `http://host:9090/v1`. A full
    /// `.../audio/transcriptions` URL is also accepted.
    pub endpoint: String,
    #[serde(default)]
    pub api_key: Option<String>,
    pub model: String,
}

impl OpenAICompatibleSttConfig {
    /// Trim fields and check that the config is usable.
    pub fn normalized(self) -> Result<Self, String> {
        let endpoint = self.endpoint.trim().trim_end_matches('/').to_string();
        let model = self.model.trim().to_string();
        let api_key = self
            .api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());

        if endpoint.is_empty() {
            return Err("Enter the server URL, for example http://192.168.1.10:9090/v1".into());
        }
        if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
            return Err("The server URL must start with http:// or https://".into());
        }
        if model.is_empty() {
            return Err("Enter the model name".into());
        }

        Ok(Self { endpoint, api_key, model })
    }

    /// Base URL without a trailing `/audio/transcriptions`.
    pub fn api_base(&self) -> &str {
        let base = self.endpoint.trim_end_matches('/');
        base.strip_suffix("/audio/transcriptions").unwrap_or(base)
    }

    pub fn transcriptions_url(&self) -> String {
        format!("{}/audio/transcriptions", self.api_base())
    }

    pub fn models_url(&self) -> String {
        format!("{}/models", self.api_base())
    }
}

// ============================================================================
// CONFIG PERSISTENCE
// ============================================================================

pub fn load_config<R: Runtime>(
    app: &AppHandle<R>,
) -> Result<Option<OpenAICompatibleSttConfig>, String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Failed to open STT settings store: {}", e))?;

    match store.get(STORE_KEY) {
        Some(value) => serde_json::from_value(value)
            .map(Some)
            .map_err(|e| format!("Saved STT settings are invalid: {}", e)),
        None => Ok(None),
    }
}

pub fn save_config<R: Runtime>(
    app: &AppHandle<R>,
    config: &OpenAICompatibleSttConfig,
) -> Result<(), String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Failed to open STT settings store: {}", e))?;
    let value = serde_json::to_value(config).map_err(|e| e.to_string())?;
    store.set(STORE_KEY, value);
    store
        .save()
        .map_err(|e| format!("Failed to write STT settings: {}", e))
}

/// Load the saved config and check it, with a user-facing error if missing.
pub fn load_ready_config<R: Runtime>(
    app: &AppHandle<R>,
) -> Result<OpenAICompatibleSttConfig, String> {
    load_config(app)?
        .ok_or_else(|| {
            "The OpenAI-compatible transcription server is not set up. Open Settings > Transcription to add it.".to_string()
        })?
        .normalized()
}

/// Build the provider from saved settings and check that the server answers.
/// Used before recording and before retranscribe/import batch jobs.
pub async fn ready_provider<R: Runtime>(
    app: &AppHandle<R>,
) -> Result<OpenAICompatibleProvider, String> {
    let provider = OpenAICompatibleProvider::new(load_ready_config(app)?)?;
    provider.check_reachable().await?;
    Ok(provider)
}

// ============================================================================
// WAV ENCODING
// ============================================================================

/// Encode mono f32 samples as a 16-bit PCM WAV file in memory.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);

    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());

    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }

    wav
}

/// Map the app's language preference to an OpenAI `language` field.
fn language_field(language: Option<&str>) -> Option<&str> {
    match language.map(str::trim) {
        None | Some("") | Some("auto") | Some("auto-translate") => None,
        Some(code) => Some(code),
    }
}

#[derive(Deserialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Deserialize)]
struct ModelList {
    data: Vec<ListedModel>,
}

#[derive(Deserialize)]
struct ListedModel {
    id: String,
    /// Not in the OpenAI API. oMLX sends it, with "audio_stt" for speech models.
    #[serde(default)]
    model_type: Option<String>,
}

/// Model names from a `/models` reply. Only speech models if the server marks them.
fn parse_model_list(body: &str) -> Result<Vec<String>, String> {
    let list: ModelList = serde_json::from_str(body)
        .map_err(|_| "The server did not return a model list.".to_string())?;
    let is_speech = |model: &ListedModel| model.model_type.as_deref() == Some("audio_stt");
    let marks_speech = list.data.iter().any(is_speech);
    let mut names: Vec<String> = list
        .data
        .into_iter()
        .filter(|model| !marks_speech || is_speech(model))
        .map(|model| model.id)
        .collect();
    names.sort();
    Ok(names)
}

/// Read the transcript from a JSON body, or accept a plain-text body.
fn parse_transcription_body(body: &str) -> Result<String, String> {
    if let Ok(parsed) = serde_json::from_str::<TranscriptionResponse>(body) {
        return Ok(parsed.text);
    }
    if serde_json::from_str::<serde_json::Value>(body).is_ok() {
        return Err(format!(
            "Server reply has no \"text\" field: {}",
            crate::utils::log_snippet(body, 200)
        ));
    }
    Ok(body.trim().to_string())
}

// ============================================================================
// PROVIDER
// ============================================================================

pub struct OpenAICompatibleProvider {
    client: reqwest::Client,
    config: OpenAICompatibleSttConfig,
}

impl OpenAICompatibleProvider {
    pub fn new(config: OpenAICompatibleSttConfig) -> Result<Self, String> {
        let config = config.normalized()?;
        let client = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .map_err(|e| format!("Failed to create HTTP client: {}", e))?;
        Ok(Self { client, config })
    }

    pub fn config(&self) -> &OpenAICompatibleSttConfig {
        &self.config
    }

    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.config.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    /// Ask for `/models`. Fails if the server is unreachable or rejects the key.
    async fn get_models(&self) -> Result<reqwest::Response, String> {
        let origin = crate::utils::url_origin_for_log(&self.config.endpoint);
        let request = self
            .client
            .get(self.config.models_url())
            .timeout(Duration::from_secs(5));
        let response = self.authorize(request).send().await.map_err(|e| {
            warn!("STT server check failed; endpoint_origin={}, error={}", origin, e);
            format!(
                "Cannot reach the transcription server at {}. Check that it is running and that this computer is on the same network.",
                origin
            )
        })?;

        match response.status().as_u16() {
            401 | 403 => Err(format!(
                "The transcription server at {} rejected the API key.",
                origin
            )),
            _ => Ok(response),
        }
    }

    /// Quick check before recording: the server answers and accepts the key.
    /// Servers without `/models` still pass, since they answered.
    pub async fn check_reachable(&self) -> Result<(), String> {
        self.get_models().await.map(|_| ())
    }

    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let body = self
            .get_models()
            .await?
            .text()
            .await
            .map_err(|e| format!("Failed to read the model list: {}", e))?;
        parse_model_list(&body)
    }

    /// Send one WAV request. Returns (retryable, message) on failure.
    async fn send_once(
        &self,
        wav: &[u8],
        language: Option<&str>,
    ) -> Result<String, (bool, String)> {
        let file = reqwest::multipart::Part::bytes(wav.to_vec())
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| (false, e.to_string()))?;
        let mut form = reqwest::multipart::Form::new()
            .part("file", file)
            .text("model", self.config.model.clone())
            .text("response_format", "json");
        if let Some(code) = language {
            form = form.text("language", code.to_string());
        }

        let request = self
            .client
            .post(self.config.transcriptions_url())
            .multipart(form);
        let response = self
            .authorize(request)
            .send()
            .await
            .map_err(|e| (true, format!("request failed: {}", e)))?;

        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| (true, format!("failed to read reply: {}", e)))?;

        if status.is_success() {
            return parse_transcription_body(&body).map_err(|e| (false, e));
        }

        let retryable = status.is_server_error() || status.as_u16() == 429;
        Err((
            retryable,
            format!("HTTP {}: {}", status.as_u16(), crate::utils::log_snippet(&body, 300)),
        ))
    }

    /// Transcribe 16 kHz mono samples, retrying network and server errors.
    pub async fn transcribe_samples(
        &self,
        audio: &[f32],
        language: Option<&str>,
    ) -> Result<String, String> {
        let wav = encode_wav_pcm16(audio, SAMPLE_RATE);
        let language = language_field(language);
        let mut last_error = String::new();

        for attempt in 1..=MAX_ATTEMPTS {
            let started = Instant::now();
            match self.send_once(&wav, language).await {
                Ok(text) => {
                    perf_debug!(
                        "OpenAI-compatible STT: {:.1}s audio in {} ms (attempt {})",
                        audio.len() as f64 / SAMPLE_RATE as f64,
                        started.elapsed().as_millis(),
                        attempt
                    );
                    return Ok(text);
                }
                Err((retryable, message)) => {
                    last_error = message;
                    if !retryable || attempt == MAX_ATTEMPTS {
                        break;
                    }
                    warn!(
                        "OpenAI-compatible STT attempt {}/{} failed, retrying: {}",
                        attempt, MAX_ATTEMPTS, last_error
                    );
                    tokio::time::sleep(Duration::from_millis(1000 * 2u64.pow(attempt - 1))).await;
                }
            }
        }

        Err(last_error)
    }
}

#[async_trait]
impl TranscriptionProvider for OpenAICompatibleProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        if audio.len() < MIN_SAMPLES {
            return Err(TranscriptionError::AudioTooShort {
                samples: audio.len(),
                minimum: MIN_SAMPLES,
            });
        }

        let text = self
            .transcribe_samples(&audio, language.as_deref())
            .await
            .map_err(TranscriptionError::EngineFailed)?;

        Ok(TranscriptResult {
            text: text.trim().to_string(),
            confidence: None,
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        // The model lives on the server; there is nothing to load locally.
        true
    }

    async fn get_current_model(&self) -> Option<String> {
        Some(self.config.model.clone())
    }

    fn provider_name(&self) -> &'static str {
        "OpenAI-compatible"
    }
}

// ============================================================================
// TAURI COMMANDS
// ============================================================================

#[tauri::command]
pub async fn openai_stt_get_config<R: Runtime>(
    app: AppHandle<R>,
) -> Result<Option<OpenAICompatibleSttConfig>, String> {
    load_config(&app)
}

#[tauri::command]
pub async fn openai_stt_save_config<R: Runtime>(
    app: AppHandle<R>,
    config: OpenAICompatibleSttConfig,
) -> Result<OpenAICompatibleSttConfig, String> {
    let config = config.normalized()?;
    save_config(&app, &config)?;
    info!(
        "OpenAI-compatible STT config saved; endpoint_origin={}, model={}",
        crate::utils::url_origin_for_log(&config.endpoint),
        config.model
    );
    Ok(config)
}

/// Models the server offers, for the settings form. The user has not chosen one yet.
#[tauri::command]
pub async fn openai_stt_list_models(
    endpoint: String,
    api_key: Option<String>,
) -> Result<Vec<String>, String> {
    let config = OpenAICompatibleSttConfig {
        endpoint,
        api_key,
        model: "not chosen".to_string(),
    };
    OpenAICompatibleProvider::new(config)?.list_models().await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SttTestResult {
    pub latency_ms: u64,
    pub text: String,
}

/// Send one second of silence to check the URL, key, model and WAV support.
#[tauri::command]
pub async fn openai_stt_test_connection(
    config: OpenAICompatibleSttConfig,
) -> Result<SttTestResult, String> {
    let provider = OpenAICompatibleProvider::new(config)?;
    info!(
        "OpenAI-compatible STT test; endpoint_origin={}, model={}",
        crate::utils::url_origin_for_log(&provider.config().endpoint),
        provider.config().model
    );

    let silence = vec![0.0f32; SAMPLE_RATE as usize];
    let started = Instant::now();
    let text = provider.transcribe_samples(&silence, None).await?;

    Ok(SttTestResult {
        latency_ms: started.elapsed().as_millis() as u64,
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(endpoint: &str) -> OpenAICompatibleSttConfig {
        OpenAICompatibleSttConfig {
            endpoint: endpoint.to_string(),
            api_key: Some("  ".to_string()),
            model: " qwen3-asr ".to_string(),
        }
        .normalized()
        .unwrap()
    }

    #[test]
    fn builds_urls_from_base_or_full_endpoint() {
        let base = config("http://host:9090/v1/");
        assert_eq!(base.transcriptions_url(), "http://host:9090/v1/audio/transcriptions");
        assert_eq!(base.models_url(), "http://host:9090/v1/models");

        let full = config("http://host:9090/v1/audio/transcriptions");
        assert_eq!(full.transcriptions_url(), "http://host:9090/v1/audio/transcriptions");
        assert_eq!(full.models_url(), "http://host:9090/v1/models");
    }

    #[test]
    fn normalizes_fields() {
        let c = config("http://host:9090/v1");
        assert_eq!(c.model, "qwen3-asr");
        assert_eq!(c.api_key, None);
    }

    #[test]
    fn rejects_bad_config() {
        let bad_scheme = OpenAICompatibleSttConfig {
            endpoint: "host:9090/v1".into(),
            api_key: None,
            model: "m".into(),
        };
        assert!(bad_scheme.normalized().is_err());

        let no_model = OpenAICompatibleSttConfig {
            endpoint: "http://host/v1".into(),
            api_key: None,
            model: " ".into(),
        };
        assert!(no_model.normalized().is_err());
    }

    #[test]
    fn wav_header_and_samples() {
        let wav = encode_wav_pcm16(&[0.0, 1.0, -1.0, 2.0], 16_000);
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 8);
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 8);
        let samples: Vec<i16> = wav[44..]
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(samples, vec![0, i16::MAX, -i16::MAX, i16::MAX]);
    }

    #[test]
    fn maps_language_preference() {
        assert_eq!(language_field(None), None);
        assert_eq!(language_field(Some("auto")), None);
        assert_eq!(language_field(Some("auto-translate")), None);
        assert_eq!(language_field(Some("zh")), Some("zh"));
    }

    #[test]
    fn lists_only_speech_models_when_the_server_marks_them() {
        let marked = r#"{"data":[{"id":"b","model_type":"audio_stt"},{"id":"chat","model_type":"vlm"},{"id":"a","model_type":"audio_stt"}]}"#;
        assert_eq!(parse_model_list(marked).unwrap(), ["a", "b"]);
        let plain = r#"{"object":"list","data":[{"id":"whisper-1"},{"id":"chat"}]}"#;
        assert_eq!(parse_model_list(plain).unwrap(), ["chat", "whisper-1"]);
        assert!(parse_model_list("<html>").is_err());
    }

    #[test]
    fn parses_json_and_plain_replies() {
        assert_eq!(
            parse_transcription_body(r#"{"text":"hello","timing":{"wall_ms":1}}"#).unwrap(),
            "hello"
        );
        assert_eq!(parse_transcription_body(" hello \n").unwrap(), "hello");
        assert!(parse_transcription_body(r#"{"error":"x"}"#).is_err());
    }
}
