/// Local microphone capture via `cpal`.

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::sync::{Arc, Mutex};

/// Captures audio from the default input device.
pub struct MicCapture {
    stream: cpal::Stream,
    buffer: Arc<Mutex<Vec<f32>>>,
    sample_rate: u32,
    channels: u32,
}

impl MicCapture {
    /// Open the default input device and start capturing.
    pub fn new() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No input audio device found")?;

        let config = device.default_input_config().context("Failed to get input config")?;
        let sample_rate = config.sample_rate.0;
        let channels = config.channels;

        tracing::info!(
            "Using mic: {} ({}, {} ch, {} Hz)",
            device.name()?,
            config.sample_format,
            channels,
            sample_rate
        );

        let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
        let buf_clone = buffer.clone();

        // cpal requires a sync callback; we push into a shared buffer.
        let stream_config = StreamConfig {
            channels,
            sample_rate: cpal::SampleRate(sample_rate),
            buffer_size: cpal::BufferSize::Default,
        };

        let stream = device.build_input_stream(
            &stream_config,
            move |data: &[f32], _ctx| {
                let mut buf = buf_clone.lock().unwrap();
                buf.extend_from_slice(data);
            },
            |err| tracing::error!("Mic stream error: {}", err),
            None,
        )
        .context("Failed to build input stream")?;

        stream.play()?;

        Ok(Self {
            stream,
            buffer,
            sample_rate,
            channels,
        })
    }

    /// Read a block of captured samples (non-blocking drain).
    pub async fn read_block(&mut self) -> Result<Vec<f32>> {
        // Yield to let the cpal callback fill the buffer
        tokio::time::sleep(std::time::Duration::from_millis(16)).await;

        let mut buf = self.buffer.lock().unwrap();
        if buf.is_empty() {
            return Ok(Vec::new());
        }
        let out = std::mem::take(&mut *buf);
        Ok(out)
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }
}

impl Drop for MicCapture {
    fn drop(&mut self) {
        let _ = self.stream.try_stop();
    }
}
