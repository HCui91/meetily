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

/// Channels in a meeting recording: left = microphone, right = system.
/// Keeping the two apart lets later steps tell "you" from remote speakers.
pub const RECORDING_CHANNELS: u16 = 2;

/// Opus bitrate for the stereo recording (about 25 MB per hour). Tested
/// with two different voices: no audible bleed between channels.
pub const RECORDING_OPUS_BITRATE: &str = "48k";
