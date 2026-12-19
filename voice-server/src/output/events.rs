//! Structured JSON event and command types for the WebSocket protocol.
//!
//! Server -> Client (`ServerEvent`):
//! - `{"type":"status","state":"listening"|"speaking"|"transcribing"}`
//! - `{"type":"transcript","text":"...","injected":false}`
//! - `{"type":"error","message":"..."}`
//!
//! Client -> Server (`ClientCommand`):
//! - `{"type":"config","sample_rate":48000,"inject":true,"submit":false,"skill":"feature","language":"en","one_shot":false}`
//! - `{"type":"flush"}`
//! - `{"type":"reset"}`

use serde::{Deserialize, Serialize};

/// High-level pipeline state broadcast to WebSocket clients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerState {
    Listening,
    Speaking,
    Transcribing,
}

/// Structured event sent from `voice-server` to a WebSocket client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Status {
        state: ServerState,
    },
    Transcript {
        text: String,
        injected: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        skill: Option<String>,
    },
    Error {
        message: String,
    },
}

impl ServerEvent {
    pub fn status(state: ServerState) -> Self {
        Self::Status { state }
    }

    pub fn transcript(text: impl Into<String>, injected: bool, skill: Option<String>) -> Self {
        Self::Transcript {
            text: text.into(),
            injected,
            skill,
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self::Error {
            message: message.into(),
        }
    }
}

/// Control command sent from a WebSocket client (as a JSON text frame).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientCommand {
    /// Update per-connection session parameters (audio sample rate, Archon IPC
    /// forwarding, skill prefix, language, or one-shot mode).
    Config {
        #[serde(default)]
        sample_rate: Option<u32>,
        #[serde(default)]
        inject: Option<bool>,
        #[serde(default)]
        submit: Option<bool>,
        /// Empty string clears an active skill override.
        #[serde(default)]
        skill: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        one_shot: Option<bool>,
    },
    /// Flush any in-progress speech utterance immediately (e.g. push-to-talk release).
    Flush,
    /// Reset VAD buffers and detector state without reconnecting.
    Reset,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn server_events_serialize_cleanly() {
        assert_eq!(
            serde_json::to_string(&ServerEvent::status(ServerState::Listening)).unwrap(),
            r#"{"type":"status","state":"listening"}"#
        );
        assert_eq!(
            serde_json::to_string(&ServerEvent::status(ServerState::Speaking)).unwrap(),
            r#"{"type":"status","state":"speaking"}"#
        );
        assert_eq!(
            serde_json::to_string(&ServerEvent::transcript("hello", false, None)).unwrap(),
            r#"{"type":"transcript","text":"hello","injected":false}"#
        );
        assert_eq!(
            serde_json::to_string(&ServerEvent::transcript(
                "fix tests",
                true,
                Some("feature".into())
            ))
            .unwrap(),
            r#"{"type":"transcript","text":"fix tests","injected":true,"skill":"feature"}"#
        );
        assert_eq!(
            serde_json::to_string(&ServerEvent::error("ipc failed")).unwrap(),
            r#"{"type":"error","message":"ipc failed"}"#
        );
    }

    #[test]
    fn client_commands_deserialize_cleanly() {
        let cfg: ClientCommand = serde_json::from_str(
            r#"{"type":"config","sample_rate":48000,"inject":true,"skill":"refactor"}"#,
        )
        .unwrap();
        assert_eq!(
            cfg,
            ClientCommand::Config {
                sample_rate: Some(48_000),
                inject: Some(true),
                submit: None,
                skill: Some("refactor".into()),
                language: None,
                one_shot: None,
            }
        );

        assert_eq!(
            serde_json::from_str::<ClientCommand>(r#"{"type":"flush"}"#).unwrap(),
            ClientCommand::Flush
        );
        assert_eq!(
            serde_json::from_str::<ClientCommand>(r#"{"type":"reset"}"#).unwrap(),
            ClientCommand::Reset
        );
    }
}
