//! The model files. Each one is pinned by revision, size and SHA-256.

use super::COHERE;
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

/// No data for this long counts as a failed download.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);

pub struct ModelFile {
    /// Path below both the source URL and the model folder.
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

pub struct ModelSpec {
    pub provider: &'static str,
    /// Saved as the model name in the transcript settings.
    pub name: &'static str,
    /// Folder of the model below the app's model folder.
    pub dir: &'static str,
    pub source_url: &'static str,
    pub files: &'static [ModelFile],
}

#[rustfmt::skip]
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        provider: COHERE,
        name: "cohere-transcribe-2.0-nano-int8",
        dir: "cohere/cohere-transcribe-2.0-nano",
        source_url: "https://huggingface.co/altunenes/parakeet-rs/resolve/6dc29320cd91b7f89552bd27cf2042faebc65f70/cohere-transcribe-2.0-nano",
        files: &[
            ModelFile { path: "tokenizer.json", bytes: 1_816_684, sha256: "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5" },
            ModelFile { path: "decoder_model_merged_quantized.onnx", bytes: 391_513, sha256: "6dc858824f42bb568564b9f235d0bdcccd6eb1ba86de68be03847599a7e26737" },
            ModelFile { path: "decoder_model_merged_quantized.onnx.data", bytes: 142_659_584, sha256: "41ef98c07d8549598ab5c7cf16699a4673d45f1f0071f8ad0a59cbbb9d1fdab8" },
            ModelFile { path: "encoder_model_quantized.onnx", bytes: 3_800_514, sha256: "818eae6e5d52019a98c537c68150d796d3b5a725307c52e7a9f2e988a317b654" },
            ModelFile { path: "encoder_model_quantized.onnx.data", bytes: 527_570_944, sha256: "b2e99e5d39c41d1d6868a8d7cab7f7533538eb72f05e5fd7fe86d12ec02a6272" },
        ],
    },
    #[cfg(target_os = "macos")]
    ModelSpec {
        provider: super::QWEN,
        name: "qwen3-asr-0.6b",
        dir: "qwen/qwen3-asr-0.6b",
        source_url: "https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        files: &[
            ModelFile { path: "vocab.json", bytes: 2_776_833, sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910" },
            ModelFile { path: "merges.txt", bytes: 1_671_853, sha256: "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5" },
            ModelFile { path: "model.safetensors", bytes: 1_876_091_704, sha256: "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea" },
        ],
    },
    #[cfg(target_os = "macos")]
    ModelSpec {
        provider: super::QWEN,
        name: "qwen3-asr-1.7b",
        dir: "qwen/qwen3-asr-1.7b",
        source_url: "https://huggingface.co/Qwen/Qwen3-ASR-1.7B/resolve/7278e1e70fe206f11671096ffdd38061171dd6e5",
        files: &[
            ModelFile { path: "vocab.json", bytes: 2_776_833, sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910" },
            ModelFile { path: "merges.txt", bytes: 1_671_853, sha256: "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5" },
            ModelFile { path: "model-00002-of-00002.safetensors", bytes: 478_200_688, sha256: "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc" },
            ModelFile { path: "model-00001-of-00002.safetensors", bytes: 4_220_320_824, sha256: "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6" },
        ],
    },
];

pub fn find(name: &str) -> Option<&'static ModelSpec> {
    MODELS.iter().find(|model| model.name == name)
}

pub fn total_bytes(files: &[ModelFile]) -> u64 {
    files.iter().map(|file| file.bytes).sum()
}

/// All files are there with the right size. The hash is checked once, on download.
pub fn all_present(dir: &Path, files: &[ModelFile]) -> bool {
    files.iter().all(|file| has_size(&dir.join(file.path), file.bytes))
}

fn has_size(path: &Path, bytes: u64) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() == bytes)
}

#[derive(Debug, Clone, Copy)]
pub struct Progress {
    pub downloaded: u64,
    pub total: u64,
    pub bytes_per_second: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Complete,
    Cancelled,
}

/// Download what is missing into `dir`. Partial files stay on disk, so a later call resumes.
pub async fn download(
    dir: &Path,
    model: &ModelSpec,
    cancel: &CancellationToken,
    on_progress: impl FnMut(Progress),
) -> Result<Outcome> {
    download_from(model.source_url, model.files, dir, cancel, on_progress).await
}

async fn download_from(
    base_url: &str,
    files: &[ModelFile],
    dir: &Path,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(Progress),
) -> Result<Outcome> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()?;
    let total = total_bytes(files);
    let mut done = 0u64;
    let started = Instant::now();
    let mut received = 0u64;
    let mut last_report: Option<Instant> = None;

    for file in files {
        let target = dir.join(file.path);
        if has_size(&target, file.bytes) {
            done += file.bytes;
            continue;
        }
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let partial = PathBuf::from(format!("{}.part", target.display()));
        let mut have = tokio::fs::metadata(&partial).await.map_or(0, |meta| meta.len());
        if have > file.bytes {
            have = 0;
        }

        if have < file.bytes {
            let mut request = client.get(format!("{base_url}/{}", file.path));
            if have > 0 {
                request = request.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let response = tokio::select! {
                _ = cancel.cancelled() => return Ok(Outcome::Cancelled),
                response = request.send() => response?.error_for_status()?,
            };
            // A server that ignores the range sends the whole file again.
            if have > 0 && response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                have = 0;
            }
            let mut out = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(have > 0)
                .truncate(have == 0)
                .open(&partial)
                .await?;
            let mut stream = response.bytes_stream();
            loop {
                let chunk = tokio::select! {
                    _ = cancel.cancelled() => {
                        out.flush().await?;
                        return Ok(Outcome::Cancelled);
                    }
                    chunk = tokio::time::timeout(STALL_TIMEOUT, stream.next()) => {
                        chunk.map_err(|_| anyhow!("The download stalled. Try again to resume it."))?
                    }
                };
                let Some(chunk) = chunk else { break };
                let chunk = chunk?;
                have += chunk.len() as u64;
                if have > file.bytes {
                    drop(out);
                    let _ = tokio::fs::remove_file(&partial).await;
                    return Err(anyhow!("{} is larger than expected", file.path));
                }
                out.write_all(&chunk).await?;
                received += chunk.len() as u64;
                if last_report.map_or(true, |at| at.elapsed() >= Duration::from_millis(500)) {
                    last_report = Some(Instant::now());
                    on_progress(Progress {
                        downloaded: done + have,
                        total,
                        bytes_per_second: received as f64
                            / started.elapsed().as_secs_f64().max(0.001),
                    });
                }
            }
            out.flush().await?;
        }

        if have != file.bytes {
            return Err(anyhow!("The download of {} ended early. Try again to resume it.", file.path));
        }
        if sha256_of(&partial).await? != file.sha256 {
            tokio::fs::remove_file(&partial).await?;
            return Err(anyhow!("{} failed its checksum and was removed", file.path));
        }
        tokio::fs::rename(&partial, &target)
            .await
            .with_context(|| format!("Failed to store {}", file.path))?;
        done += file.bytes;
    }
    on_progress(Progress { downloaded: total, total, bytes_per_second: 0.0 });
    Ok(Outcome::Complete)
}

async fn sha256_of(path: &Path) -> Result<String> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).await?;
        if read == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    const BODY: &[u8] = b"hello world";
    const SHA: &str = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    /// Serves BODY, honouring `Range: bytes=N-`. Returns the base URL.
    async fn serve() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut buffer = vec![0u8; 4096];
                let read = socket.read(&mut buffer).await.unwrap();
                let request = String::from_utf8_lossy(&buffer[..read]).to_lowercase();
                let from = request
                    .split("range: bytes=")
                    .nth(1)
                    .and_then(|rest| rest.split('-').next())
                    .and_then(|n| n.parse::<usize>().ok());
                let (status, body) = match from {
                    Some(from) => ("206 Partial Content", &BODY[from..]),
                    None => ("200 OK", BODY),
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.write_all(body).await.unwrap();
            }
        });
        format!("http://{address}")
    }

    fn spec(sha256: &'static str) -> [ModelFile; 1] {
        [ModelFile { path: "a/file.bin", bytes: BODY.len() as u64, sha256 }]
    }

    #[test]
    fn model_names_and_folders_are_unique() {
        for (index, model) in MODELS.iter().enumerate() {
            assert!(crate::local_asr::provider(model.provider).is_some());
            assert!(MODELS[index + 1..].iter().all(|other| other.name != model.name && other.dir != model.dir));
        }
    }

    #[tokio::test]
    async fn downloads_then_reports_present() {
        let dir = tempfile::tempdir().unwrap();
        let files = spec(SHA);
        assert!(!all_present(dir.path(), &files));
        let mut last = 0;
        let outcome = download_from(&serve().await, &files, dir.path(), &CancellationToken::new(), |p| {
            last = p.downloaded
        })
        .await
        .unwrap();
        assert_eq!(outcome, Outcome::Complete);
        assert_eq!(last, BODY.len() as u64);
        assert!(all_present(dir.path(), &files));
    }

    #[tokio::test]
    async fn resumes_a_partial_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a")).unwrap();
        std::fs::write(dir.path().join("a/file.bin.part"), &BODY[..5]).unwrap();
        download_from(&serve().await, &spec(SHA), dir.path(), &CancellationToken::new(), |_| {})
            .await
            .unwrap();
        assert_eq!(std::fs::read(dir.path().join("a/file.bin")).unwrap(), BODY);
    }

    #[tokio::test]
    async fn rejects_a_wrong_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let files = spec("0000");
        let result =
            download_from(&serve().await, &files, dir.path(), &CancellationToken::new(), |_| {}).await;
        assert!(result.is_err());
        assert!(!all_present(dir.path(), &files));
        assert!(!dir.path().join("a/file.bin.part").exists());
    }

    #[tokio::test]
    async fn cancelling_stops_the_download() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let files = spec(SHA);
        // The request may win the race once; the file must never be half published.
        let outcome = download_from(&serve().await, &files, dir.path(), &cancel, |_| {}).await.unwrap();
        assert_eq!(outcome == Outcome::Complete, all_present(dir.path(), &files));
    }
}
