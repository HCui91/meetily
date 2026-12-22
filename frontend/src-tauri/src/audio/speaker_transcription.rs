//! Transcribes a whole file with Cohere Transcribe and labels the speakers.
//! Retranscription and import share it.

use super::common::split_segment_at_silence;
use super::decoder::DecodedAudio;
use super::vad::get_speech_chunks_with_progress;
use crate::cohere_engine::engine::{word_separator, CohereEngine};
use crate::cohere_engine::speakers::{build_turns, Track, TrackKind, Turn, Word};
use anyhow::Result;

/// Bridges natural pauses, as in the other batch paths.
const VAD_REDEMPTION_TIME_MS: u32 = 2000;
/// The model takes at most 35 s at once.
const MAX_SEGMENT_SAMPLES: usize = 25 * 16_000;
/// Anything shorter than 100 ms holds no word.
const MIN_SEGMENT_SAMPLES: usize = 1600;

/// 16 kHz mono audio of one track.
pub struct TrackAudio {
    pub kind: TrackKind,
    pub samples: Vec<f32>,
}

/// Split decoded audio into the tracks to transcribe. Recordings made by this app
/// hold the microphone on the left and the system audio on the right. Any other
/// file is mixed to mono.
pub fn split_tracks(decoded: DecodedAudio, is_own_recording: bool) -> Vec<TrackAudio> {
    if !is_own_recording || decoded.channels != 2 {
        return vec![TrackAudio { kind: TrackKind::Other, samples: decoded.to_whisper_format() }];
    }
    [TrackKind::Microphone, TrackKind::Other]
        .into_iter()
        .enumerate()
        .map(|(channel, kind)| {
            let track = DecodedAudio {
                samples: decoded.samples.iter().skip(channel).step_by(2).copied().collect(),
                sample_rate: decoded.sample_rate,
                channels: 1,
                duration_seconds: decoded.duration_seconds,
            };
            TrackAudio { kind, samples: track.to_whisper_format() }
        })
        .collect()
}

/// Labelled turns in time order, or `None` when cancelled. Blocks, so call it on a
/// blocking thread. `on_progress` gets the percentage done and returns false to cancel.
pub fn transcribe_with_speakers(
    engine: &CohereEngine,
    tracks: Vec<TrackAudio>,
    language: &str,
    mut on_progress: impl FnMut(u32, &str) -> bool,
) -> Result<Option<Vec<Turn>>> {
    if !on_progress(0, "Detecting speech...") {
        return Ok(None);
    }
    let mut speech = Vec::with_capacity(tracks.len());
    for track in &tracks {
        let mut cancelled = false;
        let found = get_speech_chunks_with_progress(&track.samples, VAD_REDEMPTION_TIME_MS, |_, _| {
            cancelled = !on_progress(0, "Detecting speech...");
            !cancelled
        });
        if cancelled {
            return Ok(None);
        }
        let segments: Vec<_> = found?
            .iter()
            .flat_map(|segment| split_segment_at_silence(segment, MAX_SEGMENT_SAMPLES))
            .filter(|segment| segment.samples.len() >= MIN_SEGMENT_SAMPLES)
            .collect();
        speech.push(segments);
    }

    let total: usize = speech.iter().map(Vec::len).sum();
    if total == 0 {
        return Ok(Some(Vec::new()));
    }
    if !on_progress(5, "Loading the transcription model...") {
        return Ok(None);
    }
    engine.load()?;

    let mut done = 0;
    let mut words: Vec<Vec<Word>> = Vec::with_capacity(speech.len());
    for segments in speech {
        let mut track_words = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            let percent = 5 + (done * 45 / total) as u32;
            if !on_progress(percent, &format!("Transcribing part {} of {}...", done + 1, total)) {
                return Ok(None);
            }
            track_words.extend(engine.transcribe_words(
                &segment.samples,
                language,
                segment.start_timestamp_ms / 1000.0,
                index,
            )?);
            done += 1;
        }
        words.push(track_words);
    }

    if !on_progress(50, "Finding out who spoke...") {
        return Ok(None);
    }
    let mut diarizer = engine.diarizer()?;
    let share = 50.0 / tracks.len() as f32;
    let mut labelled = Vec::with_capacity(tracks.len());
    for (index, (track, words)) in tracks.into_iter().zip(words).enumerate() {
        let spans = if words.is_empty() {
            Vec::new()
        } else {
            let spans = diarizer.run(&track.samples, |part| {
                let percent = 50.0 + share * (index as f32 + part);
                on_progress(percent as u32, "Finding out who spoke...")
            })?;
            match spans {
                Some(spans) => spans,
                None => return Ok(None),
            }
        };
        labelled.push(Track { kind: track.kind, words, spans });
    }
    Ok(Some(build_turns(labelled, word_separator(language))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo() -> DecodedAudio {
        DecodedAudio {
            samples: [0.5, -0.25].repeat(16_000),
            sample_rate: 16_000,
            channels: 2,
            duration_seconds: 1.0,
        }
    }

    #[test]
    fn own_recordings_keep_microphone_and_system_apart() {
        let tracks = split_tracks(stereo(), true);
        assert_eq!(tracks.len(), 2);
        assert_eq!((tracks[0].kind, tracks[0].samples[100]), (TrackKind::Microphone, 0.5));
        assert_eq!((tracks[1].kind, tracks[1].samples[100]), (TrackKind::Other, -0.25));
        assert_eq!(tracks[0].samples.len(), 16_000);
    }

    #[test]
    fn other_stereo_files_are_mixed() {
        let tracks = split_tracks(stereo(), false);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].samples.len(), 16_000);
    }
}
