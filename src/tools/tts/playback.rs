//! Dedicated-thread `rodio` playback engine for streaming ZONOS3 float32 PCM.
//!
//! `rodio::MixerDeviceSink` is `!Send`, whereas Archon's `AsyncTool::execute`
//! requires a `Send` future. Running `MixerDeviceSink` + `Arc<Player>` on a
//! dedicated OS thread fed via a bounded `tokio::sync::mpsc` channel keeps the
//! async HTTP consumer completely `Send` and non-blocking, while allowing
//! instant playback interruption from `tts stop`, replacing `speak` calls, or
//! `/jobs` background-task cancellation.

use super::client::GenerateStream;
use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use rodio::{DeviceSinkBuilder, Player, buffer::SamplesBuffer, nz};
use std::{
    num::NonZero,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
use tokio::sync::{mpsc, oneshot};

pub(super) const SAMPLE_BYTES: usize = 4;
const PLAYBACK_CHANNEL_CAPACITY: usize = 64;
/// Trailing silence appended before `Sink::sleep_until_end` so PipeWire/ALSA
/// flushes the final hardware/daemon buffer before `OutputStream` is dropped.
const TAIL_DRAIN_SILENCE_MS: u64 = 300;

static NEXT_PLAYBACK_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_PLAYBACK: Mutex<Option<ActivePlaybackHandle>> = Mutex::new(None);

/// Thread-safe handle to cancel a running playback session immediately.
#[derive(Clone)]
pub(super) struct ActivePlaybackHandle {
    id: u64,
    cancelled: Arc<AtomicBool>,
    sink: Arc<Player>,
}

impl ActivePlaybackHandle {
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.sink.stop();
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Immediately silence and cancel any currently playing TTS stream.
/// Returns `true` if an active playback session was stopped.
pub(super) fn stop_active_playback() -> bool {
    let prev = ACTIVE_PLAYBACK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(handle) = prev {
        handle.cancel();
        true
    } else {
        false
    }
}

/// Returns `true` while a TTS playback stream is currently active (not cancelled).
/// Used by voice capture to suppress acoustic echo in continuous listening mode.
pub(crate) fn is_playback_active() -> bool {
    ACTIVE_PLAYBACK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|h| !h.is_cancelled())
}

fn register_active_playback(handle: ActivePlaybackHandle) {
    let prev = {
        let mut guard = ACTIVE_PLAYBACK.lock().unwrap_or_else(|e| e.into_inner());
        guard.replace(handle)
    };
    if let Some(old) = prev {
        old.cancel();
    }
}

fn clear_active_playback_if_matches(id: u64) {
    let mut guard = ACTIVE_PLAYBACK.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|h| h.id == id) {
        *guard = None;
    }
}

/// Stateful decoder that aligns arbitrary byte chunks to 4-byte little-endian
/// `f32` samples and buffers up to `prebuffer_samples` before starting output.
pub(super) struct PcmStreamDecoder {
    leftover: Vec<u8>,
    prebuffer_samples: usize,
    pending: Vec<f32>,
    playback_started: bool,
    total_samples: u64,
}

impl PcmStreamDecoder {
    pub(super) fn new(sample_rate: u32, channels: u16, prebuffer_secs: f64) -> Self {
        let clamped_secs = if prebuffer_secs.is_finite() {
            prebuffer_secs.max(0.0)
        } else {
            0.0
        };
        let prebuffer_samples =
            (clamped_secs * f64::from(sample_rate) * f64::from(channels.max(1))) as usize;
        Self {
            leftover: Vec::with_capacity(SAMPLE_BYTES - 1),
            prebuffer_samples,
            pending: Vec::new(),
            playback_started: prebuffer_samples == 0,
            total_samples: 0,
        }
    }

    /// Feed a chunk of raw little-endian float32 PCM bytes. Returns a sample
    /// batch ready to append to the audio sink once prebuffering is satisfied.
    pub(super) fn push_bytes(&mut self, chunk: &[u8]) -> Option<Vec<f32>> {
        if chunk.is_empty() {
            return None;
        }
        let mut buf = std::mem::take(&mut self.leftover);
        buf.extend_from_slice(chunk);
        let (frames, remainder) = buf.as_chunks::<SAMPLE_BYTES>();
        let samples: Vec<f32> = frames.iter().copied().map(f32::from_le_bytes).collect();
        self.leftover = remainder.to_vec();

        if samples.is_empty() {
            return None;
        }

        self.total_samples += samples.len() as u64;

        if self.playback_started {
            Some(samples)
        } else {
            self.pending.extend(samples);
            if self.pending.len() >= self.prebuffer_samples {
                self.playback_started = true;
                Some(std::mem::take(&mut self.pending))
            } else {
                None
            }
        }
    }

    /// Flush any prebuffered samples when the stream ends before the prebuffer
    /// threshold was reached, returning `(remaining_samples, dropped_trailing_bytes)`.
    pub(super) fn finish(&mut self) -> (Option<Vec<f32>>, usize) {
        let flushed = if !self.playback_started && !self.pending.is_empty() {
            self.playback_started = true;
            Some(std::mem::take(&mut self.pending))
        } else {
            None
        };
        let dropped = self.leftover.len();
        self.leftover.clear();
        (flushed, dropped)
    }

    pub(super) fn total_samples(&self) -> u64 {
        self.total_samples
    }
}

/// Statistics produced after a streaming TTS playback completes (or stops).
#[derive(Debug, Clone)]
pub(super) struct PlaybackStats {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_secs: f64,
    pub wall_secs: f64,
    pub ttfa_ms: Option<f64>,
    pub dropped_bytes: usize,
    pub stopped_early: bool,
    pub seed: Option<String>,
    pub resolved_voice: Option<(String, String)>,
}

/// Owned handle to a dedicated OS playback thread.
pub(super) struct PlaybackSession {
    id: u64,
    tx: Option<mpsc::Sender<Vec<f32>>>,
    done_rx: Option<oneshot::Receiver<()>>,
    handle: ActivePlaybackHandle,
}

impl PlaybackSession {
    /// Open the default audio output device on a dedicated OS thread, replace
    /// any currently playing TTS stream, and return a `Send` session handle.
    pub(super) fn start(sample_rate: u32, channels: u16) -> Result<Self> {
        let id = NEXT_PLAYBACK_ID.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_thread = Arc::clone(&cancelled);

        let (tx, mut rx) = mpsc::channel::<Vec<f32>>(PLAYBACK_CHANNEL_CAPACITY);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<Arc<Player>, String>>(1);
        let (done_tx, done_rx) = oneshot::channel::<()>();

        std::thread::Builder::new()
            .name(format!("archon-tts-{id}"))
            .spawn(move || {
                let mut audio_stream = match DeviceSinkBuilder::open_default_sink() {
                    Ok(stream) => stream,
                    Err(err) => {
                        let _ =
                            init_tx.send(Err(format!("No audio output device available: {err}")));
                        return;
                    }
                };
                // Suppress rodio's drop warning (never write raw messages during TUI sessions).
                audio_stream.log_on_drop(false);
                let sink = Arc::new(Player::connect_new(audio_stream.mixer()));
                if init_tx.send(Ok(Arc::clone(&sink))).is_err() {
                    return;
                }

                let mut played_any = false;
                // rodio 0.22+ requires NonZero channel count / sample rate.
                let channel_count = NonZero::new(channels.max(1)).unwrap_or(nz!(1));
                let rate = NonZero::new(sample_rate.max(1)).unwrap_or(nz!(1));
                while let Some(samples) = rx.blocking_recv() {
                    if cancelled_thread.load(Ordering::Acquire) {
                        break;
                    }
                    if !samples.is_empty() {
                        played_any = true;
                        sink.append(SamplesBuffer::new(channel_count, rate, samples));
                    }
                }

                if !cancelled_thread.load(Ordering::Acquire) {
                    if played_any {
                        let pad_frames = (u64::from(sample_rate) * TAIL_DRAIN_SILENCE_MS) / 1000;
                        let pad_samples =
                            usize::try_from(pad_frames * u64::from(channels.max(1))).unwrap_or(0);
                        if pad_samples > 0 {
                            sink.append(SamplesBuffer::new(
                                channel_count,
                                rate,
                                vec![0.0_f32; pad_samples],
                            ));
                        }
                    }
                    sink.sleep_until_end();
                } else {
                    sink.stop();
                }

                // Keep `audio_stream` alive until playback finishes or stops.
                drop(sink);
                drop(audio_stream);
                clear_active_playback_if_matches(id);
                let _ = done_tx.send(());
            })
            .context("Failed to spawn TTS audio playback thread")?;

        let sink = init_rx
            .recv()
            .map_err(|_| anyhow!("TTS audio playback thread exited before initializing"))?
            .map_err(|msg| anyhow!(msg))?;

        let handle = ActivePlaybackHandle {
            id,
            cancelled,
            sink,
        };
        register_active_playback(handle.clone());

        Ok(Self {
            id,
            tx: Some(tx),
            done_rx: Some(done_rx),
            handle,
        })
    }

    pub(super) fn cancel_handle(&self) -> ActivePlaybackHandle {
        self.handle.clone()
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.handle.is_cancelled()
    }

    pub(super) async fn send_samples(&self, samples: Vec<f32>) -> bool {
        if self.is_cancelled() {
            return false;
        }
        match &self.tx {
            Some(tx) => tx.send(samples).await.is_ok(),
            None => false,
        }
    }

    /// Signal EOF to the playback thread and wait until all queued samples have
    /// finished playing (or playback is cancelled).
    pub(super) async fn finish_and_wait(mut self) {
        // Close sender so the playback thread exits its recv loop and drains `sink`.
        self.tx.take();
        if let Some(done_rx) = self.done_rx.take() {
            let _ = done_rx.await;
        }
        clear_active_playback_if_matches(self.id);
    }
}

impl Drop for PlaybackSession {
    fn drop(&mut self) {
        // If dropped before `finish_and_wait` (e.g. task aborted), stop audio
        // immediately instead of letting the background thread hang.
        if self.done_rx.is_some() {
            self.handle.cancel();
            self.tx.take();
            clear_active_playback_if_matches(self.id);
        }
    }
}

/// Stream float32 PCM chunks from an open ZONOS3 `/v2/generate` response into
/// `playback`, waiting for audio drain unless stopped early.
pub(super) async fn stream_to_playback(
    gen_stream: GenerateStream,
    playback: PlaybackSession,
    prebuffer_secs: f64,
    t0: Instant,
) -> Result<PlaybackStats> {
    let GenerateStream {
        response,
        sample_rate,
        channels,
        seed,
        resolved_voice,
    } = gen_stream;

    let mut decoder = PcmStreamDecoder::new(sample_rate, channels, prebuffer_secs);
    let mut byte_stream = response.bytes_stream();
    let mut ttfa_ms: Option<f64> = None;
    let mut stopped_early = false;

    while let Some(chunk_res) = byte_stream.next().await {
        if playback.is_cancelled() {
            stopped_early = true;
            break;
        }
        let chunk = chunk_res.context("Failed to read ZONOS3 audio response stream")?;
        if let Some(samples) = decoder.push_bytes(&chunk) {
            if ttfa_ms.is_none() {
                ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
            }
            if !playback.send_samples(samples).await {
                stopped_early = true;
                break;
            }
        }
    }

    let (remaining, dropped_bytes) = decoder.finish();
    if !stopped_early && !playback.is_cancelled() {
        if let Some(samples) = remaining {
            if ttfa_ms.is_none() {
                ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
            }
            if !playback.send_samples(samples).await {
                stopped_early = true;
            }
        }
    } else {
        stopped_early = true;
    }

    let was_cancelled_before_drain = playback.is_cancelled();
    let cancel_check = playback.cancel_handle();
    playback.finish_and_wait().await;
    if was_cancelled_before_drain || cancel_check.is_cancelled() {
        stopped_early = true;
    }

    let total_samples = decoder.total_samples();
    let denom = f64::from(sample_rate.max(1)) * f64::from(channels.max(1));
    let duration_secs = total_samples as f64 / denom;

    Ok(PlaybackStats {
        sample_rate,
        channels,
        duration_secs,
        wall_secs: t0.elapsed().as_secs_f64(),
        ttfa_ms,
        dropped_bytes,
        stopped_early,
        seed,
        resolved_voice,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn decoder_handles_unaligned_chunks_and_trailing_bytes() {
        let mut dec = PcmStreamDecoder::new(44_100, 1, 0.0);
        let raw: Vec<u8> = [0.25_f32, -0.5_f32, 1.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .chain([0xAA, 0xBB])
            .collect();

        let mut emitted = Vec::new();
        // Feed 1 byte, 2 bytes, 3 bytes, then the rest to exercise every remainder size.
        for slice in [&raw[0..1], &raw[1..3], &raw[3..6], &raw[6..]] {
            if let Some(batch) = dec.push_bytes(slice) {
                emitted.extend(batch);
            }
        }
        let (flushed, dropped) = dec.finish();
        assert!(flushed.is_none());
        assert_eq!(dropped, 2);
        assert_eq!(emitted, vec![0.25_f32, -0.5_f32, 1.0_f32]);
        assert_eq!(dec.total_samples(), 3);
    }

    #[test]
    fn decoder_prebuffers_and_flushes_short_streams() {
        // 100 Hz mono with 0.05s prebuffer -> 5 samples threshold.
        let mut dec = PcmStreamDecoder::new(100, 1, 0.05);
        let three: Vec<u8> = [1.0_f32, 2.0, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert!(dec.push_bytes(&three).is_none());

        // Stream ends early -> finish() flushes buffered samples.
        let (flushed, dropped) = dec.finish();
        assert_eq!(flushed, Some(vec![1.0_f32, 2.0, 3.0]));
        assert_eq!(dropped, 0);
        assert_eq!(dec.total_samples(), 3);

        // Now test reaching the prebuffer threshold mid-stream.
        let mut dec2 = PcmStreamDecoder::new(100, 1, 0.05);
        assert!(dec2.push_bytes(&three).is_none());
        let two: Vec<u8> = [4.0_f32, 5.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            dec2.push_bytes(&two),
            Some(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0])
        );
        // Subsequent chunks emit immediately without further buffering.
        let one: Vec<u8> = 6.0_f32.to_le_bytes().to_vec();
        assert_eq!(dec2.push_bytes(&one), Some(vec![6.0_f32]));
        assert_eq!(dec2.finish(), (None, 0));
    }
}
