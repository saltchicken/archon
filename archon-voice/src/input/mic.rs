//! Local microphone capture via `cpal`, supporting all standard hardware sample formats.

use crate::pipeline::resample::to_16k_mono;
use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig, SupportedStreamConfig};
use tokio::sync::mpsc;

/// Bounded channel capacity (~64 callback blocks) so the audio callback stays
/// non-blocking and memory stays bounded even if inference lags behind.
const AUDIO_CHANNEL_CAPACITY: usize = 64;

/// Active capture session from the default input microphone.
///
/// Audio is downmixed and resampled to 16 kHz mono `f32` directly in the
/// `cpal` callback and delivered asynchronously via an [`mpsc::Receiver`].
/// Dropping [`MicCapture`] immediately stops and releases the audio device.
pub struct MicCapture {
    _stream: cpal::Stream,
    rx: mpsc::Receiver<Vec<f32>>,
}

impl MicCapture {
    /// Opens the default input device and begins streaming 16 kHz mono `f32` chunks.
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No default input microphone found")?;

        let config = device
            .default_input_config()
            .context("Failed to query default microphone input config")?;

        let device_name = device.name().unwrap_or_else(|_| "<unknown>".into());
        tracing::info!(
            "Using microphone: {} ({}, {} ch, {} Hz)",
            device_name,
            config.sample_format(),
            config.channels(),
            config.sample_rate().0
        );

        let (tx, rx) = mpsc::channel::<Vec<f32>>(AUDIO_CHANNEL_CAPACITY);
        let stream = build_input_stream_for_config(&device, config, tx)?;
        stream.play().context("Failed to start microphone stream")?;

        Ok(Self {
            _stream: stream,
            rx,
        })
    }

    /// Receives the next chunk of 16 kHz mono `f32` audio samples.
    pub async fn recv(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }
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
            stream_config,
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
    let sample_rate = config.sample_rate().0;
    let sample_format = config.sample_format();
    let stream_config: StreamConfig = config.into();

    match sample_format {
        SampleFormat::F32 => {
            build_typed_input_stream::<f32>(device, &stream_config, channels, sample_rate, audio_tx)
        }
        SampleFormat::I16 => {
            build_typed_input_stream::<i16>(device, &stream_config, channels, sample_rate, audio_tx)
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
