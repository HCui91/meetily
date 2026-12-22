use super::constants::RECORDING_OPUS_BITRATE;
use super::ffmpeg::find_ffmpeg_path; // Correct path to encode module
use super::AudioDevice;
use once_cell::sync::Lazy;
use std::io::Write;
use std::sync::Arc;
use std::{
    path::PathBuf,
    process::{Command, Stdio},
};
use log::{debug, error, info, warn};

/// Whether the ffmpeg build has libopus. ffmpeg's built-in `opus` encoder
/// is the fallback; it needs `-strict -2` and sounds a little worse.
static HAS_LIBOPUS: Lazy<bool> = Lazy::new(|| {
    let Some(ffmpeg_path) = find_ffmpeg_path() else {
        return false;
    };
    let mut command = Command::new(ffmpeg_path);
    command.args(["-hide_banner", "-encoders"]);
    hide_console_window(&mut command);

    let found = command
        .output()
        .map(|out| encoders_list_has_libopus(&String::from_utf8_lossy(&out.stdout)))
        .unwrap_or(false);
    if found {
        info!("Recording encoder: libopus");
    } else {
        warn!("ffmpeg has no libopus; using its built-in Opus encoder");
    }
    found
});

fn encoders_list_has_libopus(list: &str) -> bool {
    list.lines()
        .any(|line| line.split_whitespace().nth(1) == Some("libopus"))
}

/// Hide console window on Windows to prevent CMD popup during recording
fn hide_console_window(_command: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        _command.creation_flags(CREATE_NO_WINDOW);
    }
}

/// ffmpeg output options for an Ogg Opus recording.
fn opus_output_args(has_libopus: bool) -> Vec<&'static str> {
    let mut args = if has_libopus {
        vec!["-c:a", "libopus"]
    } else {
        vec!["-c:a", "opus", "-strict", "-2"]
    };
    // Opus runs at 48 kHz; resample here in case the input rate differs.
    args.extend(["-b:a", RECORDING_OPUS_BITRATE, "-ar", "48000", "-f", "ogg"]);
    args
}

pub struct AudioInput {
    pub data: Arc<Vec<f32>>,
    pub sample_rate: u32,
    pub channels: u16,
    pub device: Arc<AudioDevice>,
}

pub fn encode_single_audio(
    data: &[u8],
    sample_rate: u32,
    channels: u16,
    output_path: &PathBuf,
) -> anyhow::Result<()> {
    debug!("Starting FFmpeg process for {} bytes of audio data", data.len());

    if data.is_empty() {
        return Err(anyhow::anyhow!("No audio data provided for encoding"));
    }

    let ffmpeg_path = find_ffmpeg_path().ok_or_else(|| {
        anyhow::anyhow!("FFmpeg not found. Please install FFmpeg to save recordings.")
    })?;

    debug!("Using FFmpeg at: {:?}", ffmpeg_path);

    let sample_rate = sample_rate.to_string();
    let channels = channels.to_string();
    let mut command = Command::new(ffmpeg_path);
    command
        .args([
            "-f",
            "f32le",
            "-ar",
            &sample_rate,
            "-ac",
            &channels,
            "-i",
            "pipe:0",
        ])
        .args(opus_output_args(*HAS_LIBOPUS))
        .arg(output_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console_window(&mut command);

    debug!("FFmpeg command: {:?}", command);

    #[allow(clippy::zombie_processes)]
    let mut ffmpeg = command.spawn().expect("Failed to spawn FFmpeg process");
    debug!("FFmpeg process spawned");
    let mut stdin = ffmpeg.stdin.take().expect("Failed to open stdin");

    stdin.write_all(data)?;

    debug!("Dropping stdin");
    drop(stdin);
    debug!("Waiting for FFmpeg process to exit");
    let output = ffmpeg.wait_with_output().unwrap();
    let status = output.status;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    debug!("FFmpeg process exited with status: {}", status);
    debug!("FFmpeg stdout: {}", stdout);
    debug!("FFmpeg stderr: {}", stderr);

    if !status.success() {
        error!("FFmpeg process failed with status: {}", status);
        error!("FFmpeg stderr: {}", stderr);
        return Err(anyhow::anyhow!(
            "FFmpeg process failed with status: {}",
            status
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_libopus_in_encoder_list() {
        let list = " A....D aac                  AAC (Advanced Audio Coding)\n A..X.D opus                 Opus\n A....D libopus              libopus Opus (codec opus)\n";
        assert!(encoders_list_has_libopus(list));
        assert!(!encoders_list_has_libopus(" A..X.D opus                 Opus\n"));
    }

    #[test]
    fn opus_args_pick_encoder() {
        let lib = opus_output_args(true);
        assert_eq!(&lib[..2], &["-c:a", "libopus"]);
        assert!(!lib.contains(&"-strict"));

        let native = opus_output_args(false);
        assert_eq!(&native[..4], &["-c:a", "opus", "-strict", "-2"]);
        assert_eq!(native.last(), Some(&"ogg"));
    }
}
