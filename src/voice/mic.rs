//! Local microphone capture via `cpal` on a dedicated OS thread.
//!
//! `cpal::Stream` is `!Send` on several platforms, so [`MicCapture`] owns the
//! stream on a dedicated background thread and exposes a `Send`-safe async
//! receiver of 16 kHz mono `f32` chunks. Dropping [`MicCapture`] signals the
//! thread to drop the stream immediately so the OS microphone handle is
//! released cleanly.

use crate::voice::resample::to_16k_mono;
use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, I24, SampleFormat, SizedSample, StreamConfig, SupportedStreamConfig};
use std::sync::mpsc as std_mpsc;
use std::thread::{self, JoinHandle};
use tokio::sync::mpsc;

/// Bounded channel capacity (~64 callback blocks) so the audio callback stays
/// non-blocking and memory stays bounded even if downstream transcription lags.
const AUDIO_CHANNEL_CAPACITY: usize = 64;

/// Active capture session from the default input microphone.
///
/// Audio is downmixed and resampled to 16 kHz mono `f32` directly in the
/// `cpal` callback and delivered asynchronously via an [`mpsc::Receiver`].
/// Dropping [`MicCapture`] immediately stops and releases the audio device.
pub struct MicCapture {
    rx: mpsc::Receiver<Vec<f32>>,
    stop_tx: Option<std_mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
    device_description: String,
}

impl MicCapture {
    /// Checks whether a default input microphone is available and returns a
    /// human-readable summary of its name and default audio format without
    /// starting capture.
    pub fn check_default_device() -> Result<String> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No default input microphone found")?;
        let config = device
            .default_input_config()
            .context("Failed to query default microphone input config")?;
        let name = device
            .description()
            .map(|desc| desc.name().to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());
        Ok(format!(
            "{name} ({}, {} ch, {} Hz)",
            config.sample_format(),
            config.channels(),
            config.sample_rate()
        ))
    }

    /// Opens the default input device on a dedicated audio thread and begins
    /// streaming 16 kHz mono `f32` chunks.
    pub fn start() -> Result<Self> {
        let (audio_tx, audio_rx) = mpsc::channel::<Vec<f32>>(AUDIO_CHANNEL_CAPACITY);
        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<String>>(1);
        let (stop_tx, stop_rx) = std_mpsc::channel::<()>();

        let worker = thread::Builder::new()
            .name("archon-voice-mic".into())
            .spawn(move || {
                match open_default_input_stream(audio_tx) {
                    Ok((stream, desc)) => {
                        let _ = ready_tx.send(Ok(desc));
                        // Park until MicCapture is dropped (or stop_tx sends).
                        let _ = stop_rx.recv();
                        drop(stream);
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
            })
            .context("Failed to spawn microphone capture thread")?;

        let device_description = match ready_rx.recv() {
            Ok(Ok(desc)) => desc,
            Ok(Err(err)) => {
                let _ = worker.join();
                return Err(err);
            }
            Err(_) => {
                let _ = worker.join();
                bail!("Microphone capture thread exited unexpectedly during startup");
            }
        };

        Ok(Self {
            rx: audio_rx,
            stop_tx: Some(stop_tx),
            worker: Some(worker),
            device_description,
        })
    }

    /// Human-readable description of the active input device and format.
    pub fn device_description(&self) -> &str {
        &self.device_description
    }

    /// Receives the next chunk of 16 kHz mono `f32` audio samples.
    pub async fn recv(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }
}

impl Drop for MicCapture {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn open_default_input_stream(audio_tx: mpsc::Sender<Vec<f32>>) -> Result<(cpal::Stream, String)> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("No default input microphone found")?;

    let config = device
        .default_input_config()
        .context("Failed to query default microphone input config")?;

    let device_name = device
        .description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    let desc = format!(
        "{device_name} ({}, {} ch, {} Hz)",
        config.sample_format(),
        config.channels(),
        config.sample_rate()
    );
    tracing::info!("Using microphone: {desc}");

    let stream = build_input_stream_for_config(&device, config, audio_tx)?;
    stream.play().context("Failed to start microphone stream")?;
    Ok((stream, desc))
}

fn build_typed_input_stream<T>(
    device: &cpal::Device,
    stream_config: &StreamConfig,
    channels: usize,
    sample_rate: u32,
    audio_tx: mpsc::Sender<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device
        .build_input_stream(
            *stream_config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                let resampled = to_16k_mono(data, channels, sample_rate);
                if !resampled.is_empty() {
                    // Non-blocking send: drop chunk if consumer falls far behind
                    // rather than stalling the real-time audio thread.
                    let _ = audio_tx.try_send(resampled);
                }
            },
            |err| {
                tracing::error!("Microphone stream error: {err}");
            },
            None,
        )
        .context("Failed to build microphone input stream")?;

    Ok(stream)
}

fn build_input_stream_for_config(
    device: &cpal::Device,
    config: SupportedStreamConfig,
    audio_tx: mpsc::Sender<Vec<f32>>,
) -> Result<cpal::Stream> {
    let channels = usize::from(config.channels());
    let sample_rate = config.sample_rate();
    let sample_format = config.sample_format();
    let stream_config: StreamConfig = config.into();

    match sample_format {
        SampleFormat::F32 => {
            build_typed_input_stream::<f32>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I16 => {
            build_typed_input_stream::<i16>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I24 => {
            build_typed_input_stream::<I24>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::U16 => {
            build_typed_input_stream::<u16>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I32 => {
            build_typed_input_stream::<i32>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::U32 => {
            build_typed_input_stream::<u32>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I64 => {
            build_typed_input_stream::<i64>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::U64 => {
            build_typed_input_stream::<u64>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I8 => {
            build_typed_input_stream::<i8>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::U8 => {
            build_typed_input_stream::<u8>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::F64 => {
            build_typed_input_stream::<f64>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        other => bail!("Unsupported microphone sample format: {other}"),
    }
}
