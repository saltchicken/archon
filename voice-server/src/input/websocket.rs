/// WebSocket audio input utilities — receives PCM f32 mono frames from a webapp client.
///
/// The client sends binary WebSocket frames containing raw f32 samples (little-endian).
/// Each frame is an arbitrary chunk of audio; the server accumulates and
/// feeds it through the VAD pipeline.

/// Parse a binary WebSocket frame into f32 samples (little-endian).
pub fn frame_to_samples(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_f32_frame() {
        let bytes: Vec<u8> = vec![0.5f32].to_vec().iter().flat_map(|v| v.to_le_bytes()).collect();
        let samples = frame_to_samples(&bytes);
        assert_eq!(samples, vec![0.5]);
    }

    #[test]
    fn parse_truncated_frame_ignores_remainder() {
        // 6 bytes = 1 valid f32 + 2 leftover bytes (ignored)
        let bytes: Vec<u8> = [0.25f32].to_vec().iter().flat_map(|v| v.to_le_bytes()).chain([0u8, 0u8]).collect();
        let samples = frame_to_samples(&bytes);
        assert_eq!(samples.len(), 1);
        assert!((samples[0] - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn parse_empty_frame() {
        assert!(frame_to_samples(&[]).is_empty());
    }
}
