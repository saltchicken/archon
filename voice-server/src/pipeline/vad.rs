/// Voice Activity Detection segmenter using `earshot`.
///
/// Buffers incoming 16 kHz mono f32 samples, detects speech segments via VAD,
/// and emits complete utterances ready for transcription.

use earshot::Detector;

// ─── Tuning constants (tuned for 16 kHz) ─────────────────────────────────────
const TARGET_SAMPLE_RATE: usize = 16_000;
const VAD_FRAME_SAMPLES: usize = 256; // ~16 ms per frame
const PRE_ROLL_FRAMES: usize = 10; // keep ~160 ms of pre-roll
const SILENCE_HANGOVER_FRAMES: usize = 32; // ~512 ms hangover before cutting
const MIN_UTTERANCE_SAMPLES: usize = 4_800; // 0.3 s minimum
const MAX_UTTERANCE_SAMPLES: usize = 480_000; // 30 s cap

/// State of the VAD segmenter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Idle,
    Speaking,
}

/// Segments a continuous audio stream into utterances using VAD.
pub struct VadSegmenter {
    detector: Detector,
    state: VadState,
    /// Ring buffer of recent frames for pre-roll.
    pre_roll: Vec<Vec<f32>>,
    /// Accumulated speech samples for the current utterance.
    current: Vec<f32>,
    /// Frames of silence seen since last voiced frame.
    silence_frames: usize,
}

impl VadSegmenter {
    pub fn new() -> Self {
        let detector = Detector::new(TARGET_SAMPLE_RATE as u32);
        Self {
            detector,
            state: VadState::Idle,
            pre_roll: Vec::with_capacity(PRE_ROLL_FRAMES),
            current: Vec::new(),
            silence_frames: 0,
        }
    }

    /// Push a chunk of 16 kHz mono f32 samples. Returns any completed utterances.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut completed = Vec::new();

        // Process in VAD frames
        let mut offset = 0;
        while offset + VAD_FRAME_SAMPLES <= samples.len() {
            let frame = &samples[offset..offset + VAD_FRAME_SAMPLES];
            offset += VAD_FRAME_SAMPLES;

            let is_speech = self.detector.process(frame);

            match self.state {
                VadState::Idle => {
                    // Maintain pre-roll buffer
                    self.pre_roll.push(frame.to_vec());
                    if self.pre_roll.len() > PRE_ROLL_FRAMES {
                        self.pre_roll.remove(0);
                    }

                    if is_speech {
                        self.state = VadState::Speaking;
                        // Seed current utterance with pre-roll + this frame
                        for p in &self.pre_roll {
                            self.current.extend_from_slice(p);
                        }
                        self.current.extend_from_slice(frame);
                        self.silence_frames = 0;
                    }
                }
                VadState::Speaking => {
                    self.current.extend_from_slice(frame);

                    if is_speech {
                        self.silence_frames = 0;
                    } else {
                        self.silence_frames += 1;
                    }

                    // Check for utterance completion
                    let min_len = MIN_UTTERANCE_SAMPLES;
                    let max_len = MAX_UTTERANCE_SAMPLES;

                    let should_end = (self.silence_frames >= SILENCE_HANGOVER_FRAMES
                        && self.current.len() >= min_len)
                        || self.current.len() >= max_len;

                    if should_end {
                        if self.current.len() >= min_len {
                            completed.push(std::mem::take(&mut self.current));
                        } else {
                            // Too short — discard
                            self.current.clear();
                        }
                        self.state = VadState::Idle;
                        self.silence_frames = 0;
                        self.pre_roll.clear();
                    }
                }
            }
        }

        completed
    }

    /// Flush any pending utterance (e.g. on stream end).
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if self.current.len() >= MIN_UTTERANCE_SAMPLES {
            let seg = std::mem::take(&mut self.current);
            self.state = VadState::Idle;
            self.silence_frames = 0;
            Some(seg)
        } else {
            self.current.clear();
            None
        }
    }

    pub fn state(&self) -> VadState {
        self.state
    }
}

impl Default for VadSegmenter {
    fn default() -> Self {
        Self::new()
    }
}
