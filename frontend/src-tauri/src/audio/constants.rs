/// Supported audio file extensions for import and retranscription.
///
/// Includes native Symphonia formats (MP4, M4A, WAV, MP3, FLAC, OGG, AAC)
/// and FFmpeg-backed formats (Opus, MKV, WebM, WMA).
pub const AUDIO_EXTENSIONS: &[&str] = &[
    "mp4", "m4a", "wav", "mp3", "flac", "ogg", "opus", "aac", "mkv", "webm", "wma"
];

/// Extension of new meeting recordings and their checkpoints (Ogg Opus).
pub const RECORDING_EXTENSION: &str = "opus";

/// File name of the merged recording inside a meeting folder.
pub const RECORDING_FILE_NAME: &str = "audio.opus";

/// Opus bitrate for mono meeting audio (about 14 MB per hour).
pub const RECORDING_OPUS_BITRATE: &str = "32k";
