//! In-memory WAV encoding (16-bit PCM mono) and WAV file decoding to 16 kHz mono `f32`.

use crate::voice::resample::to_16k_mono;
use anyhow::{Context, Result, bail};
use std::io::Cursor;
use std::path::Path;

/// Encodes mono `f32` samples (expected in `-1.0..=1.0`) into a 16-bit signed
/// PCM WAV byte buffer at `sample_rate` Hz.
///
/// Out-of-range values are clamped to `[-1.0, 1.0]` and non-finite values are
/// treated as `0.0`.
pub fn encode_pcm16_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        bail!("Invalid WAV sample rate: 0");
    }

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer =
            hound::WavWriter::new(&mut cursor, spec).context("Failed to initialize WAV writer")?;
        for &s in samples {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let pcm = (clamped * f32::from(i16::MAX)).round() as i16;
            writer
                .write_sample(pcm)
                .context("Failed to write WAV PCM sample")?;
        }
        writer.finalize().context("Failed to finalize WAV buffer")?;
    }

    Ok(cursor.into_inner())
}

/// Decodes a WAV file (integer or IEEE float PCM, any sample rate / channel count)
/// into 16 kHz mono `f32` samples.
pub fn decode_wav_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed to open WAV file '{}'", path.display()))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    let sample_rate = spec.sample_rate;

    if channels == 0 || sample_rate == 0 {
        bail!(
            "Invalid WAV header in '{}': channels={channels}, sample_rate={sample_rate}",
            path.display()
        );
    }

    let float_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("Failed reading float samples from '{}'", path.display()))?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                bail!("Unsupported WAV bit depth: {bits}");
            }
            let max_val = (1u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("Failed reading int samples from '{}'", path.display()))?
        }
    };

    Ok(to_16k_mono(&float_samples, channels, sample_rate))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::voice::resample::TARGET_SAMPLE_RATE;

    #[test]
    fn encode_pcm16_wav_round_trips_and_clamps() {
        let input = [
            -2.0f32,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            2.0,
            f32::NAN,
            f32::INFINITY,
        ];
        let bytes = encode_pcm16_wav(&input, TARGET_SAMPLE_RATE).unwrap();
        assert!(bytes.starts_with(b"RIFF"));
        assert_eq!(&bytes[8..12], b"WAVE");

        let mut reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, TARGET_SAMPLE_RATE);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);

        let decoded: Vec<i16> = reader.samples::<i16>().map(|r| r.unwrap()).collect();
        assert_eq!(decoded.len(), input.len());
        assert_eq!(decoded[0], -i16::MAX);
        assert_eq!(decoded[1], -i16::MAX);
        assert!((decoded[2] + i16::MAX / 2).abs() <= 1);
        assert_eq!(decoded[3], 0);
        assert!((decoded[4] - i16::MAX / 2).abs() <= 1);
        assert_eq!(decoded[5], i16::MAX);
        assert_eq!(decoded[6], i16::MAX);
        assert_eq!(decoded[7], 0);
        assert_eq!(decoded[8], 0);
    }

    #[test]
    fn encode_pcm16_wav_rejects_zero_sample_rate() {
        assert!(encode_pcm16_wav(&[0.0], 0).is_err());
    }

    #[test]
    fn decode_wav_resamples_48k_stereo_i16_to_16k_mono() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("sample.wav");

        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        // 480 frames @ 48 kHz = 10 ms -> 160 samples @ 16 kHz.
        // L = +0.5, R = +0.5 -> mono ~ +0.5.
        let half = i16::MAX / 2;
        for _ in 0..480 {
            writer.write_sample(half).unwrap();
            writer.write_sample(half).unwrap();
        }
        writer.finalize().unwrap();

        let mono = decode_wav_to_16k_mono(&wav_path).unwrap();
        assert_eq!(mono.len(), 160);
        for s in mono {
            assert!((s - 0.5).abs() < 1e-3, "got {s}");
        }
    }
}
