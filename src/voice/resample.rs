//! Linear resampler and channel downmixer to 16 kHz mono `f32`.

use cpal::{FromSample, Sample};

/// Target sample rate expected by both Earshot VAD and Whisper/Speaches.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Converts interleaved multi-channel PCM samples at `src_rate` Hz to 16 kHz mono `f32`.
pub fn to_16k_mono<T>(samples: &[T], channels: usize, src_rate: u32) -> Vec<f32>
where
    T: Sample,
    f32: FromSample<T>,
{
    if samples.is_empty() || channels == 0 || src_rate == 0 {
        return Vec::new();
    }

    let mono: Vec<f32> = samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32)
        .collect();

    resample_mono_f32(&mono, src_rate)
}

/// Linearly resamples mono `f32` audio from `src_rate` Hz to [`TARGET_SAMPLE_RATE`] (16 kHz).
pub fn resample_mono_f32(mono: &[f32], src_rate: u32) -> Vec<f32> {
    if mono.is_empty() || src_rate == 0 {
        return Vec::new();
    }
    if src_rate == TARGET_SAMPLE_RATE {
        return mono.to_vec();
    }

    let ratio = f64::from(src_rate) / f64::from(TARGET_SAMPLE_RATE);
    let out_len = (mono.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = mono[idx];
            let b = *mono.get(idx + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_at_16k_mono() {
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.001).sin()).collect();
        let out = to_16k_mono(&samples, 1, 16_000);
        assert_eq!(out, samples);
    }

    #[test]
    fn downsample_48k_stereo_to_16k_mono() {
        let mut stereo = Vec::new();
        for _ in 0..30 {
            stereo.push(0.25f32);
            stereo.push(0.75f32);
        }
        let out = to_16k_mono(&stereo, 2, 48_000);
        assert_eq!(out.len(), 10);
        for v in out {
            assert!((v - 0.5).abs() < 1e-5, "got {v}");
        }
    }

    #[test]
    fn converts_i16_and_u16_samples() {
        let i16_in = [i16::MAX / 2, i16::MAX / 2];
        let out_i16 = to_16k_mono(&i16_in, 1, 16_000);
        assert_eq!(out_i16.len(), 2);
        assert!((out_i16[0] - 0.5).abs() < 1e-3, "got {}", out_i16[0]);

        let u16_in = [u16::MAX / 2 + 1, u16::MAX / 2 + 1];
        let out_u16 = to_16k_mono(&u16_in, 1, 16_000);
        assert_eq!(out_u16.len(), 2);
        assert!(out_u16[0].abs() < 1e-3, "got {}", out_u16[0]);
    }

    #[test]
    fn handles_empty_or_zero_params() {
        assert!(to_16k_mono::<f32>(&[], 2, 44_100).is_empty());
        assert!(to_16k_mono(&[1.0f32, 2.0], 0, 16_000).is_empty());
        assert!(to_16k_mono(&[1.0f32, 2.0], 1, 0).is_empty());
    }
}
