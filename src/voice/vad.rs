//! Voice Activity Detection (VAD) utterance segmenter backed by `earshot`.
//!
//! Buffers incoming 16 kHz mono `f32` samples across arbitrary chunk boundaries,
//! maintains a pre-roll window so initial consonants are preserved, applies
//! silence hangover, filters out short non-speech bursts (clicks/coughs) based
//! on actual voiced duration, caps maximum utterance length, and supports clean
//! flushing on stop/disconnect.

use crate::config::VoiceSettings;
use crate::voice::resample::TARGET_SAMPLE_RATE;
use earshot::Detector;
use std::collections::VecDeque;

/// Earshot requires 256 samples per frame (16 ms @ 16 kHz).
pub const VAD_FRAME_SAMPLES: usize = 256;
/// ~160 ms of audio kept before speech onset.
pub const PRE_ROLL_FRAMES: usize = 10;
/// ~512 ms of silence ends an active utterance.
pub const SILENCE_HANGOVER_FRAMES: usize = 32;
/// Ignore voiced bursts shorter than 0.3 s (4,800 samples @ 16 kHz).
pub const MIN_UTTERANCE_SAMPLES: usize = 4_800;
/// Cap a single utterance at 30 s so memory stays bounded and long speech flushes.
pub const MAX_UTTERANCE_SAMPLES: usize = 30 * TARGET_SAMPLE_RATE as usize;
/// Earshot probability threshold above which a frame is considered voiced.
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.5;

/// Tunable parameters for [`VadSegmenter`].
#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    pub threshold: f32,
    pub pre_roll_frames: usize,
    pub silence_hangover_frames: usize,
    pub min_utterance_samples: usize,
    pub max_utterance_samples: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_VAD_THRESHOLD,
            pre_roll_frames: PRE_ROLL_FRAMES,
            silence_hangover_frames: SILENCE_HANGOVER_FRAMES,
            min_utterance_samples: MIN_UTTERANCE_SAMPLES,
            max_utterance_samples: MAX_UTTERANCE_SAMPLES,
        }
    }
}

impl From<&VoiceSettings> for VadConfig {
    fn from(settings: &VoiceSettings) -> Self {
        Self {
            threshold: settings.resolved_vad_threshold(),
            silence_hangover_frames: settings.resolved_silence_hangover_frames(),
            ..Self::default()
        }
    }
}

/// Events emitted by [`VadSegmenter`] as audio frames are processed.
#[derive(Debug, Clone, PartialEq)]
pub enum VadAction {
    /// Transitioned from idle into active speech.
    SpeechStarted,
    /// Speech ended below `min_utterance_samples` of voiced audio (e.g. click/cough).
    SpeechCancelled,
    /// A complete utterance (including pre-roll and hangover) ready for STT.
    Utterance(Vec<f32>),
}

#[cfg(test)]
type TestVoicePredicate = Box<dyn FnMut(&[f32; VAD_FRAME_SAMPLES]) -> bool + Send>;

/// Frame-by-frame VAD utterance segmenter.
pub struct VadSegmenter {
    /// Heap-allocated because `earshot::Detector` is large on the stack.
    detector: Box<Detector>,
    config: VadConfig,
    pending: Vec<f32>,
    pre_roll: VecDeque<[f32; VAD_FRAME_SAMPLES]>,
    utterance: Vec<f32>,
    voiced_samples: usize,
    speaking: bool,
    silence_frames: usize,
    #[cfg(test)]
    test_predicate: Option<TestVoicePredicate>,
}

impl VadSegmenter {
    pub fn new() -> Self {
        Self::with_config(VadConfig::default())
    }

    pub fn with_config(config: VadConfig) -> Self {
        Self {
            detector: Detector::default_boxed(),
            pre_roll: VecDeque::with_capacity(config.pre_roll_frames),
            config,
            pending: Vec::new(),
            utterance: Vec::new(),
            voiced_samples: 0,
            speaking: false,
            silence_frames: 0,
            #[cfg(test)]
            test_predicate: None,
        }
    }

    /// Creates a segmenter driven by a deterministic voice predicate (unit tests only).
    #[cfg(test)]
    pub(crate) fn with_test_predicate<F>(config: VadConfig, predicate: F) -> Self
    where
        F: FnMut(&[f32; VAD_FRAME_SAMPLES]) -> bool + Send + 'static,
    {
        let mut seg = Self::with_config(config);
        seg.test_predicate = Some(Box::new(predicate));
        seg
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// Feeds a chunk of 16 kHz mono `f32` samples through Earshot VAD.
    pub fn push_samples(&mut self, chunk: &[f32]) -> Vec<VadAction> {
        let mut actions = Vec::new();
        self.pending.extend_from_slice(chunk);

        while self.pending.len() >= VAD_FRAME_SAMPLES {
            let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
            for (dst, src) in frame
                .iter_mut()
                .zip(self.pending.drain(..VAD_FRAME_SAMPLES))
            {
                *dst = src;
            }
            let is_voice = self.classify_frame(&frame);
            self.step_frame(&frame, is_voice, &mut actions);
        }

        actions
    }

    fn classify_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) -> bool {
        #[cfg(test)]
        if let Some(ref mut pred) = self.test_predicate {
            return pred(frame);
        }
        self.detector.predict_f32(frame) > self.config.threshold
    }

    /// Feeds samples using a caller-supplied voice predicate (used in unit tests).
    #[cfg(test)]
    pub fn push_samples_with<F>(&mut self, chunk: &[f32], mut is_voice_frame: F) -> Vec<VadAction>
    where
        F: FnMut(&[f32; VAD_FRAME_SAMPLES]) -> bool,
    {
        let mut actions = Vec::new();
        self.pending.extend_from_slice(chunk);

        while self.pending.len() >= VAD_FRAME_SAMPLES {
            let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
            for (dst, src) in frame
                .iter_mut()
                .zip(self.pending.drain(..VAD_FRAME_SAMPLES))
            {
                *dst = src;
            }
            let is_voice = is_voice_frame(&frame);
            self.step_frame(&frame, is_voice, &mut actions);
        }

        actions
    }

    fn step_frame(
        &mut self,
        frame: &[f32; VAD_FRAME_SAMPLES],
        is_voice: bool,
        actions: &mut Vec<VadAction>,
    ) {
        if is_voice {
            if !self.speaking {
                self.speaking = true;
                self.voiced_samples = 0;
                for prev in &self.pre_roll {
                    self.utterance.extend_from_slice(prev);
                }
                self.pre_roll.clear();
                actions.push(VadAction::SpeechStarted);
            }
            self.silence_frames = 0;
            self.voiced_samples += VAD_FRAME_SAMPLES;
            self.utterance.extend_from_slice(frame);

            if self.utterance.len() >= self.config.max_utterance_samples {
                self.speaking = false;
                self.silence_frames = 0;
                self.voiced_samples = 0;
                actions.push(VadAction::Utterance(std::mem::take(&mut self.utterance)));
            }
        } else if self.speaking {
            self.utterance.extend_from_slice(frame);
            self.silence_frames += 1;

            if self.silence_frames >= self.config.silence_hangover_frames
                || self.utterance.len() >= self.config.max_utterance_samples
            {
                self.speaking = false;
                self.silence_frames = 0;
                let voiced = self.voiced_samples;
                self.voiced_samples = 0;

                if voiced >= self.config.min_utterance_samples {
                    actions.push(VadAction::Utterance(std::mem::take(&mut self.utterance)));
                } else {
                    self.utterance.clear();
                    actions.push(VadAction::SpeechCancelled);
                }
            }
        } else if self.config.pre_roll_frames > 0 {
            if self.pre_roll.len() == self.config.pre_roll_frames {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(*frame);
        }
    }

    /// Flushes any in-progress utterance (only if it met `min_utterance_samples` of voiced audio).
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        self.speaking = false;
        self.silence_frames = 0;
        let voiced = self.voiced_samples;
        self.voiced_samples = 0;
        self.pre_roll.clear();
        self.pending.clear();

        if voiced >= self.config.min_utterance_samples {
            Some(std::mem::take(&mut self.utterance))
        } else {
            self.utterance.clear();
            None
        }
    }

    /// Resets detector and buffering state cleanly for a new stream.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.pending.clear();
        self.pre_roll.clear();
        self.utterance.clear();
        self.voiced_samples = 0;
        self.speaking = false;
        self.silence_frames = 0;
    }
}

impl Default for VadSegmenter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn emits_speech_started_and_utterance_without_duplicating_first_frame() {
        let mut seg = VadSegmenter::new();

        // 2 silent frames into pre-roll.
        let silent = vec![0.0f32; VAD_FRAME_SAMPLES * 2];
        assert!(seg.push_samples_with(&silent, |_| false).is_empty());

        // 20 voiced frames (20 * 256 = 5,120 >= 4,800).
        let voiced = vec![0.5f32; VAD_FRAME_SAMPLES * 20];
        let actions = seg.push_samples_with(&voiced, |_| true);
        assert_eq!(actions, vec![VadAction::SpeechStarted]);
        assert!(seg.is_speaking());

        // Silence hangover completes utterance.
        let hangover = vec![0.0f32; VAD_FRAME_SAMPLES * SILENCE_HANGOVER_FRAMES];
        let actions = seg.push_samples_with(&hangover, |_| false);
        assert_eq!(actions.len(), 1);
        match &actions[0] {
            VadAction::Utterance(samples) => {
                // Exactly 2 pre-roll + 20 voiced + 32 hangover (no duplicate first frame).
                assert_eq!(
                    samples.len(),
                    VAD_FRAME_SAMPLES * (2 + 20 + SILENCE_HANGOVER_FRAMES)
                );
            }
            other => panic!("expected Utterance, got {other:?}"),
        }
        assert!(!seg.is_speaking());
    }

    #[test]
    fn cancels_short_burst_even_with_full_preroll_and_hangover() {
        let mut seg = VadSegmenter::new();

        // Fill full pre-roll (10 frames = 2,560 samples).
        let silent = vec![0.0f32; VAD_FRAME_SAMPLES * PRE_ROLL_FRAMES];
        assert!(seg.push_samples_with(&silent, |_| false).is_empty());

        // Short 3-frame click (768 voiced samples < 4,800).
        let click = vec![0.5f32; VAD_FRAME_SAMPLES * 3];
        assert_eq!(
            seg.push_samples_with(&click, |_| true),
            vec![VadAction::SpeechStarted]
        );

        // Hangover (32 frames = 8,192 samples): total samples = 11,520 > 4,800,
        // but voiced_samples = 768 < 4,800 -> MUST cancel!
        let hangover = vec![0.0f32; VAD_FRAME_SAMPLES * SILENCE_HANGOVER_FRAMES];
        assert_eq!(
            seg.push_samples_with(&hangover, |_| false),
            vec![VadAction::SpeechCancelled]
        );
        assert!(!seg.is_speaking());
    }

    #[test]
    fn preserves_remainder_samples_across_unaligned_chunks() {
        let mut seg = VadSegmenter::new();

        // Push 100 samples at a time (not divisible by 256): 60 chunks = 6,000 samples = 23 full frames.
        let mut started = false;
        for _ in 0..60 {
            let chunk = vec![0.5f32; 100];
            for action in seg.push_samples_with(&chunk, |_| true) {
                if action == VadAction::SpeechStarted {
                    started = true;
                }
            }
        }
        assert!(started);
        assert!(seg.is_speaking());

        let flushed = seg.flush().expect("expected flushed utterance");
        // 6000 / 256 = 23 full frames = 5888 samples preserved (zero dropped between chunks).
        assert_eq!(flushed.len(), 23 * VAD_FRAME_SAMPLES);
    }

    #[test]
    fn flush_discards_short_in_progress_speech() {
        let mut seg = VadSegmenter::new();
        let short = vec![0.5f32; VAD_FRAME_SAMPLES * 2];
        let _ = seg.push_samples_with(&short, |_| true);
        assert!(seg.flush().is_none());
        assert!(!seg.is_speaking());
    }

    #[test]
    fn respects_custom_hangover_from_voice_settings() {
        let settings = VoiceSettings {
            silence_ms: 160, // 10 frames
            vad_threshold: 0.65,
            ..VoiceSettings::default()
        };
        let cfg = VadConfig::from(&settings);
        assert_eq!(cfg.silence_hangover_frames, 10);
        assert!((cfg.threshold - 0.65).abs() < 1e-6);

        let mut seg = VadSegmenter::with_config(cfg);
        let voiced = vec![0.5f32; VAD_FRAME_SAMPLES * 20];
        let _ = seg.push_samples_with(&voiced, |_| true);

        let silence = vec![0.0f32; VAD_FRAME_SAMPLES * 10];
        let actions = seg.push_samples_with(&silence, |_| false);
        assert!(matches!(actions.as_slice(), [VadAction::Utterance(_)]));
    }
}
