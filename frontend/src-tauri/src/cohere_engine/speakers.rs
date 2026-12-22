//! Joins what was said (words with times) with who spoke (speaker spans).
//! All times are seconds from the start of the recording.

use std::collections::HashMap;

/// A word further than this from every speaker span keeps the previous speaker.
const NEAREST_SPEAKER_SECS: f64 = 1.0;
/// The same word on both tracks within this time counts as echo.
const ECHO_WINDOW_SECS: f64 = 0.6;
/// Share of echoed words that makes a microphone voice a remote person.
const ECHO_SHARE: f64 = 0.4;
/// Share of the microphone words one voice needs to be the user alone.
const SOLE_SPEAKER_SHARE: f64 = 0.9;

pub const USER_LABEL: &str = "You";

#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Index of the speech segment the word came from. Turns never cross segments.
    pub segment: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerSpan {
    pub start: f64,
    pub end: f64,
    pub speaker: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackKind {
    /// The user's side of a recording made by this app.
    Microphone,
    /// The other side of such a recording, or any mono file.
    Other,
}

pub struct Track {
    pub kind: TrackKind,
    pub words: Vec<Word>,
    pub spans: Vec<SpeakerSpan>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub speaker: Option<String>,
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Give each word the speaker whose span overlaps it most. On a tie the previous
/// speaker keeps the word. A word outside all spans goes to the nearest one.
fn assign_speakers(words: &[Word], spans: &[SpeakerSpan]) -> Vec<Option<usize>> {
    let mut previous = None;
    words
        .iter()
        .map(|word| {
            let mut best: Option<(f64, usize)> = None;
            let mut nearest: Option<(f64, usize)> = None;
            for span in spans {
                let overlap = word.end.min(span.end) - word.start.max(span.start);
                if overlap > 0.0 {
                    let better = best.map_or(true, |(most, _)| {
                        overlap > most + 1e-6
                            || (overlap > most - 1e-6 && Some(span.speaker) == previous)
                    });
                    if better {
                        best = Some((overlap, span.speaker));
                    }
                } else if nearest.map_or(true, |(gap, _)| -overlap < gap) {
                    nearest = Some((-overlap, span.speaker));
                }
            }
            let speaker = best
                .or(nearest.filter(|(gap, _)| *gap <= NEAREST_SPEAKER_SECS))
                .map(|(_, speaker)| speaker)
                .or(previous);
            previous = speaker;
            speaker
        })
        .collect()
}

fn normalized(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Loudspeakers feed the remote voices back into the microphone. Drop microphone
/// voices that mostly repeat what the system track says at the same time, then any
/// repeated phrase that was given to another voice.
fn remove_echo(
    words: Vec<Word>,
    speakers: Vec<Option<usize>>,
    system: &[Word],
) -> (Vec<Word>, Vec<Option<usize>>) {
    let system: Vec<(f64, String)> =
        system.iter().map(|word| (word.start, normalized(&word.text))).collect();
    let echoed: Vec<bool> = words
        .iter()
        .map(|word| {
            let text = normalized(&word.text);
            let from = system.partition_point(|(start, _)| *start < word.start - ECHO_WINDOW_SECS);
            system[from..]
                .iter()
                .take_while(|(start, _)| *start <= word.start + ECHO_WINDOW_SECS)
                .any(|(_, other)| *other == text)
        })
        .collect();

    let mut counts = HashMap::<Option<usize>, (usize, usize)>::new();
    for (speaker, echoed) in speakers.iter().zip(&echoed) {
        let count = counts.entry(*speaker).or_default();
        count.0 += *echoed as usize;
        count.1 += 1;
    }
    let is_remote = |speaker: &Option<usize>| {
        let (echoed, all) = counts[speaker];
        echoed as f64 >= ECHO_SHARE * all as f64
    };
    // One shared word is chance, two in a row are echo.
    let in_phrase = |i: usize| {
        echoed[i] && ((i > 0 && echoed[i - 1]) || echoed.get(i + 1).copied().unwrap_or(false))
    };
    words
        .into_iter()
        .zip(speakers.iter().copied())
        .enumerate()
        .filter(|(i, (_, speaker))| !is_remote(speaker) && !in_phrase(*i))
        .map(|(_, kept)| kept)
        .unzip()
}

/// One voice speaks nearly all the words.
fn has_sole_speaker(speakers: &[Option<usize>]) -> bool {
    let mut counts = HashMap::<Option<usize>, usize>::new();
    for speaker in speakers {
        *counts.entry(*speaker).or_default() += 1;
    }
    let most = counts.values().copied().max().unwrap_or(0);
    most as f64 >= SOLE_SPEAKER_SHARE * speakers.len() as f64
}

/// Labelled turns in time order. `separator` joins words ("" for Chinese and Japanese).
pub fn build_turns(tracks: Vec<Track>, separator: &str) -> Vec<Turn> {
    let mut system: Vec<Word> = tracks
        .iter()
        .filter(|track| track.kind == TrackKind::Other)
        .flat_map(|track| track.words.iter().cloned())
        .collect();
    system.sort_by(|a, b| a.start.total_cmp(&b.start));

    // (track, speaker id) identifies a voice until the labels are known.
    let mut turns: Vec<(Turn, Option<(usize, usize)>)> = Vec::new();
    for (index, track) in tracks.into_iter().enumerate() {
        let mut words = track.words;
        let mut speakers = assign_speakers(&words, &track.spans);
        if track.kind == TrackKind::Microphone {
            (words, speakers) = remove_echo(words, speakers, &system);
        }
        let is_user = track.kind == TrackKind::Microphone && has_sole_speaker(&speakers);
        let mut previous: Option<(usize, Option<usize>)> = None;
        for (word, speaker) in words.iter().zip(speakers) {
            let speaker = if is_user { None } else { speaker };
            let key = (word.segment, speaker);
            match turns.last_mut() {
                Some((turn, _)) if previous == Some(key) => {
                    turn.text.push_str(separator);
                    turn.text.push_str(&word.text);
                    turn.end = turn.end.max(word.end);
                }
                _ => turns.push((
                    Turn {
                        speaker: is_user.then(|| USER_LABEL.to_string()),
                        text: word.text.clone(),
                        start: word.start,
                        end: word.end,
                    },
                    speaker.map(|speaker| (index, speaker)),
                )),
            }
            previous = Some(key);
        }
    }

    turns.sort_by(|(a, _), (b, _)| a.start.total_cmp(&b.start));
    let mut voices: Vec<(usize, usize)> = Vec::new();
    turns
        .into_iter()
        .map(|(mut turn, voice)| {
            if let Some(voice) = voice {
                let number = voices.iter().position(|v| *v == voice).unwrap_or_else(|| {
                    voices.push(voice);
                    voices.len() - 1
                });
                turn.speaker = Some(format!("Speaker {}", number + 1));
            }
            turn
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(segment: usize, start: f64, text: &str) -> Vec<Word> {
        text.split(' ')
            .enumerate()
            .map(|(i, text)| Word {
                text: text.to_string(),
                start: start + i as f64 * 0.5,
                end: start + i as f64 * 0.5 + 0.4,
                segment,
            })
            .collect()
    }

    fn span(start: f64, end: f64, speaker: usize) -> SpeakerSpan {
        SpeakerSpan { start, end, speaker }
    }

    fn labelled(turns: &[Turn]) -> Vec<(Option<&str>, &str)> {
        turns.iter().map(|t| (t.speaker.as_deref(), t.text.as_str())).collect()
    }

    #[test]
    fn splits_a_segment_where_the_speaker_changes() {
        let turns = build_turns(
            vec![Track {
                kind: TrackKind::Other,
                words: words(0, 0.0, "I agree but why"),
                spans: vec![span(0.0, 0.95, 5), span(0.95, 3.0, 2)],
            }],
            " ",
        );
        assert_eq!(labelled(&turns), [(Some("Speaker 1"), "I agree"), (Some("Speaker 2"), "but why")]);
        assert_eq!((turns[1].start, turns[1].end), (1.0, 1.9));
    }

    #[test]
    fn overlapping_speech_stays_with_the_previous_speaker() {
        let speakers = assign_speakers(
            &words(0, 0.0, "one two three"),
            &[span(0.0, 2.0, 1), span(0.5, 2.0, 0)],
        );
        assert_eq!(speakers, [Some(1); 3]);
    }

    #[test]
    fn words_outside_spans_use_the_nearest_then_the_previous_speaker() {
        let mut spoken = words(0, 1.2, "near");
        spoken.extend(words(0, 60.0, "far"));
        assert_eq!(assign_speakers(&spoken, &[span(0.0, 1.0, 3)]), [Some(3), Some(3)]);
        assert_eq!(assign_speakers(&spoken, &[]), [None, None]);
    }

    #[test]
    fn a_single_microphone_voice_is_the_user() {
        let turns = build_turns(
            vec![
                Track {
                    kind: TrackKind::Microphone,
                    words: words(0, 5.0, "hello there"),
                    spans: vec![span(5.0, 6.0, 0)],
                },
                Track {
                    kind: TrackKind::Other,
                    words: words(0, 0.0, "good morning"),
                    spans: vec![span(0.0, 1.0, 0)],
                },
            ],
            " ",
        );
        assert_eq!(
            labelled(&turns),
            [(Some("Speaker 1"), "good morning"), (Some("You"), "hello there")]
        );
    }

    #[test]
    fn several_microphone_voices_are_numbered() {
        let turns = build_turns(
            vec![Track {
                kind: TrackKind::Microphone,
                words: words(0, 0.0, "a b c d"),
                spans: vec![span(0.0, 0.95, 0), span(0.95, 2.0, 1)],
            }],
            " ",
        );
        assert_eq!(labelled(&turns), [(Some("Speaker 1"), "a b"), (Some("Speaker 2"), "c d")]);
    }

    #[test]
    fn echo_is_dropped_but_the_users_reply_stays() {
        // Both are in one speech segment, and the echo has a misheard word.
        let mut microphone = words(0, 0.1, "shall he start now");
        microphone.extend(words(0, 4.0, "yes we start"));
        let turns = build_turns(
            vec![
                Track {
                    kind: TrackKind::Microphone,
                    words: microphone,
                    spans: vec![span(0.0, 2.0, 0), span(4.0, 6.0, 1)],
                },
                Track {
                    kind: TrackKind::Other,
                    words: words(0, 0.0, "Shall we start now?"),
                    spans: vec![span(0.0, 2.0, 0)],
                },
            ],
            " ",
        );
        assert_eq!(
            labelled(&turns),
            [(Some("Speaker 1"), "Shall we start now?"), (Some("You"), "yes we start")]
        );
    }

    #[test]
    fn nothing_said_gives_no_turns() {
        let track = Track { kind: TrackKind::Microphone, words: vec![], spans: vec![] };
        assert!(build_turns(vec![track], " ").is_empty());
    }
}
