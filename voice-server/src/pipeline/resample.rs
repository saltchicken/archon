/// Resample arbitrary PCM audio to 16 kHz mono f32.
///
/// Uses linear interpolation for simplicity and low latency.

/// Convert interleaved multi-channel audio at `src_rate` to 16 kHz mono f32.
///
/// # Type parameters
/// - `T`: source sample type (must implement `Into<f32>`)
///
/// # Arguments
/// - `samples`: interleaved PCM samples (channel0, channel1, ..., channel0, channel1, ...)
/// - `src_rate`: source sample rate in Hz
/// - `channels`: number of channels in the source
pub fn to_16k_mono<T>(samples: &[T], src_rate: u32, channels: u32) -> Vec<f32>
where
    T: Into<f32>,
{
    const TARGET_RATE: f64 = 16_000.0;

    if samples.is_empty() || src_rate == 0 || channels == 0 {
        return Vec::new();
    }

    // Step 1: Downmix to mono
    let ch = channels as usize;
    let frames = samples.len() / ch;
    let mono: Vec<f32> = (0..frames)
        .map(|i| {
            let sum: f32 = (0..ch)
                .map(|c| samples[i * ch + c].into())
                .sum::<f32>();
            sum / ch as f32
        })
        .collect();

    // Step 2: Resample to 16 kHz using linear interpolation
    let ratio = TARGET_RATE / src_rate as f64;
    let out_len = ((mono.len() as f64) * ratio) as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let idx = src_pos as usize;
        let frac = (src_pos - idx as f64) as f32;

        let s0 = mono.get(idx).copied().unwrap_or(0.0);
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_at_16k() {
        // 16 kHz input should produce ~same length output
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.001).sin()).collect();
        let out = to_16k_mono(&samples, 16000, 1);
        assert!((out.len() as f64 - 1600.0).abs() < 5.0);
    }

    #[test]
    fn test_downsample_48k_to_16k() {
        let samples: Vec<f32> = vec![0.5f32; 4800]; // 300 ms at 48 kHz
        let out = to_16k_mono(&samples, 48000, 1);
        // Expect ~1600 samples (300 ms at 16 kHz)
        assert!((out.len() as f64 - 1600.0).abs() < 10.0);
        // Values should be preserved (constant signal)
        for &v in &out {
            assert!((v - 0.5).abs() < 0.01);
        }
    }

    #[test]
    fn test_stereo_to_mono() {
        // Stereo: L=1.0, R=0.0 → mono should be 0.5
        let samples: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let out = to_16k_mono(&samples, 16000, 2);
        for &v in &out {
            assert!((v - 0.5).abs() < 0.01);
        }
    }

    #[test]
    fn test_empty_input() {
        let out = to_16k_mono(&[], 44100, 2);
        assert!(out.is_empty());
    }
}
