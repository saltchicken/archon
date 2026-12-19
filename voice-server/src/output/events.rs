/// Event types sent to WebSocket clients as JSON text frames.
///
/// Wire format:
/// - Status:    `{"type":"status","state":"listening"}`
/// - Transcript: `{"type":"transcript","text":"hello world"}`

use serde::Serialize;

/// Server status event → `{"type":"status","state":"..."}`
#[derive(Debug, Serialize)]
pub struct StatusEvent {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub state: &'static str,
}

impl StatusEvent {
    pub fn listening() -> Self {
        Self {
            event_type: "status",
            state: "listening",
        }
    }

    pub fn processing() -> Self {
        Self {
            event_type: "status",
            state: "processing",
        }
    }
}

/// Transcript result event → `{"type":"transcript","text":"..."}`
#[derive(Debug, Serialize)]
pub struct TranscriptEvent {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub text: String,
}

impl TranscriptEvent {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            event_type: "transcript",
            text: text.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_listening_serializes_correctly() {
        let json = serde_json::to_string(&StatusEvent::listening()).unwrap();
        assert_eq!(json, r#"{"type":"status","state":"listening"}"#);
    }

    #[test]
    fn transcript_serializes_correctly() {
        let json = serde_json::to_string(&TranscriptEvent::new("hello")).unwrap();
        assert_eq!(json, r#"{"type":"transcript","text":"hello"}"#);
    }
}
