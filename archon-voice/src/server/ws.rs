//! WebSocket endpoint for full-duplex streaming audio in / events out.
//!
//! Architecture:
//! - Audio frames (`Message::Binary`) and JSON control commands (`Message::Text`)
//!   are received continuously without ever blocking on Whisper inference.
//! - Completed VAD utterances are forwarded over a bounded channel to a per-socket
//!   transcription task so incoming audio, pings, and `Flush`/`Reset` commands
//!   stay responsive even during slow inference.

use crate::config::format_with_skill;
use crate::input::websocket::frame_to_samples;
use crate::output::archon_ipc::send_to_archon;
use crate::output::events::{ClientCommand, ServerEvent, ServerState};
use crate::pipeline::resample::{TARGET_SAMPLE_RATE, resample_mono_f32};
use crate::pipeline::vad::{VadAction, VadSegmenter};
use crate::server::AppState;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::mpsc;

/// Maximum queued utterances per WebSocket client before backpressure drops new ones.
const UTTERANCE_QUEUE_CAPACITY: usize = 4;

/// Per-connection mutable dictation settings (initialized from server defaults).
#[derive(Debug, Clone)]
struct SessionSettings {
    sample_rate: u32,
    inject: bool,
    submit: bool,
    skill: Option<String>,
    language: Option<String>,
    one_shot: bool,
}

impl SessionSettings {
    fn from_state(state: &AppState) -> Self {
        Self {
            sample_rate: TARGET_SAMPLE_RATE,
            inject: state.config.inject,
            submit: state.config.submit,
            skill: state.config.skill.clone(),
            language: None,
            one_shot: false,
        }
    }

    fn apply_config(
        &mut self,
        sample_rate: Option<u32>,
        inject: Option<bool>,
        submit: Option<bool>,
        skill: Option<String>,
        language: Option<String>,
        one_shot: Option<bool>,
    ) -> Result<(), String> {
        if let Some(rate) = sample_rate {
            if !(8_000..=192_000).contains(&rate) {
                return Err(format!(
                    "Invalid sample_rate {rate} (expected 8000..=192000)"
                ));
            }
            self.sample_rate = rate;
        }
        if let Some(v) = inject {
            self.inject = v;
        }
        if let Some(v) = submit {
            self.submit = v;
        }
        if let Some(s) = skill {
            let trimmed = s.trim();
            self.skill = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(l) = language {
            let trimmed = l.trim();
            self.language = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(v) = one_shot {
            self.one_shot = v;
        }
        Ok(())
    }
}

/// Work item dispatched from the VAD loop to the per-connection transcription worker.
struct TranscribeJob {
    samples: Vec<f32>,
    settings: SessionSettings,
}

pub async fn websocket_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (event_tx, mut event_rx) = mpsc::channel::<ServerEvent>(32);
    let (job_tx, mut job_rx) = mpsc::channel::<TranscribeJob>(UTTERANCE_QUEUE_CAPACITY);

    let is_speaking = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let done_one_shot = Arc::new(AtomicBool::new(false));

    // Task 1: WebSocket writer — serializes all outgoing ServerEvents.
    let writer_task = tokio::spawn(async move {
        while let Some(event) = event_rx.recv().await {
            let Ok(payload) = serde_json::to_string(&event) else {
                continue;
            };
            if ws_tx.send(Message::text(payload)).await.is_err() {
                break;
            }
        }
    });

    // Task 2: Transcription worker — keeps Whisper inference off the WS read loop.
    let worker_state = state.clone();
    let worker_event_tx = event_tx.clone();
    let worker_speaking = Arc::clone(&is_speaking);
    let worker_in_flight = Arc::clone(&in_flight);
    let worker_one_shot_done = Arc::clone(&done_one_shot);

    let worker_task = tokio::spawn(async move {
        while let Some(job) = job_rx.recv().await {
            let mut finished_one_shot = false;
            match worker_state
                .stt
                .transcribe(job.samples, job.settings.language.clone())
                .await
            {
                Ok(raw_text) => {
                    let text = raw_text.trim().to_string();
                    if !text.is_empty() {
                        let mut injected = false;
                        if job.settings.inject {
                            let formatted = format_with_skill(&text, job.settings.skill.as_deref());
                            match send_to_archon(
                                &worker_state.config.archon_host,
                                worker_state.config.archon_port,
                                &formatted,
                                job.settings.submit,
                            )
                            .await
                            {
                                Ok(_) => injected = true,
                                Err(e) => {
                                    tracing::warn!("Archon IPC injection failed: {e}");
                                    let _ = worker_event_tx
                                        .send(ServerEvent::error(format!(
                                            "Archon IPC injection failed: {e}"
                                        )))
                                        .await;
                                }
                            }
                        }

                        let _ = worker_event_tx
                            .send(ServerEvent::transcript(
                                text,
                                injected,
                                job.settings.skill.clone(),
                            ))
                            .await;

                        if job.settings.one_shot {
                            finished_one_shot = true;
                            worker_one_shot_done.store(true, Ordering::SeqCst);
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Transcription error: {e}");
                    let _ = worker_event_tx
                        .send(ServerEvent::error(format!("Transcription error: {e}")))
                        .await;
                }
            }

            let remaining = worker_in_flight.fetch_sub(1, Ordering::SeqCst) - 1;
            if finished_one_shot {
                break;
            }
            if remaining == 0 && !worker_speaking.load(Ordering::SeqCst) {
                let _ = worker_event_tx
                    .send(ServerEvent::status(ServerState::Listening))
                    .await;
            }
        }
    });

    // Main loop: read audio & control frames from the client and run VAD.
    let mut vad = VadSegmenter::new();
    let mut session = SessionSettings::from_state(&state);
    let _ = event_tx
        .send(ServerEvent::status(ServerState::Listening))
        .await;

    while let Some(Ok(msg)) = ws_rx.next().await {
        if done_one_shot.load(Ordering::SeqCst) {
            break;
        }
        match msg {
            Message::Binary(data) => {
                let raw = frame_to_samples(&data);
                if raw.is_empty() {
                    continue;
                }
                let samples = resample_mono_f32(&raw, session.sample_rate);
                let actions = vad.push_samples(&samples);
                is_speaking.store(vad.is_speaking(), Ordering::SeqCst);

                for action in actions {
                    match action {
                        VadAction::SpeechStarted => {
                            let _ = event_tx
                                .send(ServerEvent::status(ServerState::Speaking))
                                .await;
                        }
                        VadAction::SpeechCancelled => {
                            if in_flight.load(Ordering::SeqCst) == 0 && !vad.is_speaking() {
                                let _ = event_tx
                                    .send(ServerEvent::status(ServerState::Listening))
                                    .await;
                            }
                        }
                        VadAction::Utterance(utterance) => {
                            dispatch_utterance(
                                utterance,
                                &session,
                                &job_tx,
                                &event_tx,
                                &in_flight,
                                vad.is_speaking(),
                            )
                            .await;
                        }
                    }
                }
            }
            Message::Text(text) => match serde_json::from_str::<ClientCommand>(text.as_str()) {
                Ok(ClientCommand::Config {
                    sample_rate,
                    inject,
                    submit,
                    skill,
                    language,
                    one_shot,
                }) => {
                    if let Err(err) =
                        session.apply_config(sample_rate, inject, submit, skill, language, one_shot)
                    {
                        let _ = event_tx.send(ServerEvent::error(err)).await;
                    }
                }
                Ok(ClientCommand::Flush) => {
                    is_speaking.store(false, Ordering::SeqCst);
                    if let Some(utterance) = vad.flush() {
                        dispatch_utterance(
                            utterance, &session, &job_tx, &event_tx, &in_flight, false,
                        )
                        .await;
                    } else if in_flight.load(Ordering::SeqCst) == 0 {
                        let _ = event_tx
                            .send(ServerEvent::status(ServerState::Listening))
                            .await;
                    }
                }
                Ok(ClientCommand::Reset) => {
                    vad.reset();
                    is_speaking.store(false, Ordering::SeqCst);
                    if in_flight.load(Ordering::SeqCst) == 0 {
                        let _ = event_tx
                            .send(ServerEvent::status(ServerState::Listening))
                            .await;
                    }
                }
                Err(e) => {
                    let _ = event_tx
                        .send(ServerEvent::error(format!("Invalid command JSON: {e}")))
                        .await;
                }
            },
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => {
                // Axum/tungstenite handles Ping -> Pong automatically.
            }
        }
    }

    // Drop job sender so the worker drains any already-queued utterance and exits,
    // then drop event sender so the writer exits cleanly.
    drop(job_tx);
    let _ = worker_task.await;
    drop(event_tx);
    let _ = writer_task.await;

    tracing::info!("WebSocket client disconnected");
}

async fn dispatch_utterance(
    samples: Vec<f32>,
    session: &SessionSettings,
    job_tx: &mpsc::Sender<TranscribeJob>,
    event_tx: &mpsc::Sender<ServerEvent>,
    in_flight: &Arc<AtomicUsize>,
    still_speaking: bool,
) {
    in_flight.fetch_add(1, Ordering::SeqCst);
    match job_tx.try_send(TranscribeJob {
        samples,
        settings: session.clone(),
    }) {
        Ok(()) => {
            let _ = event_tx
                .send(ServerEvent::status(ServerState::Transcribing))
                .await;
        }
        Err(mpsc::error::TrySendError::Full(_)) => {
            let remaining = in_flight.fetch_sub(1, Ordering::SeqCst) - 1;
            let _ = event_tx
                .send(ServerEvent::error(
                    "Transcription queue full; dropping utterance.",
                ))
                .await;
            if remaining == 0 && !still_speaking {
                let _ = event_tx
                    .send(ServerEvent::status(ServerState::Listening))
                    .await;
            }
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }
}
