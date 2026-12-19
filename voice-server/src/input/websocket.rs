//! WebSocket binary PCM audio decoding utilities.
//!
//! Clients send binary WebSocket frames containing little-endian `f32` mono PCM
//! samples (at 16 kHz by default, or at a session-configured sample rate via
//! `{"type":"config","sample_rate":...}`).

/// Decodes a binary WebSocket frame into little-endian `f32` samples.
///
/// Any trailing bytes fewer than 4 are ignored.
pub fn frame_to_samples(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_f32_frame() {
        let bytes: Vec<u8> = [0.5f32, -0.25f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let samples = frame_to_samples(&bytes);
        assert_eq!(samples, vec![0.5, -0.25]);
    }

    #[test]
    fn parse_truncated_frame_ignores_remainder() {
        let mut bytes: Vec<u8> = 0.25f32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0u8, 0u8]);
        let samples = frame_to_samples(&bytes);
        assert_eq!(samples.len(), 1);
        assert!((samples[0] - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn parse_empty_frame() {
        assert!(frame_to_samples(&[]).is_empty());
    }
}
