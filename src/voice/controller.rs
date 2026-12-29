//! Async voice capture controller tying together [`MicCapture`],
//! [`VadSegmenter`], and [`SpeachesClient`] with clean lifecycle management,
//! one-shot / continuous modes, manual end-of-utterance flush, and optional
//! TTS echo suppression.

use crate::config::{Config, VoiceMode};
use crate::voice::{
    MicCapture, SpeachesClient, VadAction, VadConfig, VadSegmenter, format_with_skill,
};
use anyhow::Result;
use std::sync::Arc;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinHandle;

/// High-level lifecycle state of an in-process voice capture session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VoiceState {
    #[default]
    Off,
    Connecting,
    Listening,
    Speaking,
    Transcribing,
}

impl VoiceState {
    /// Short human-readable label for status displays and config panels.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Connecting => "CONNECTING",
            Self::Listening => "LISTENING",
            Self::Speaking => "SPEAKING",
            Self::Transcribing => "TRANSCRIBING",
        }
    }
}

/// Events emitted from a running voice capture session to the TUI (or CLI).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceEvent {
    StateChanged(VoiceState),
    Transcript { text: String, submit: bool },
    Info(String),
    Error(String),
}

/// Runtime options for a voice capture session (allowing per-session overrides
/// on top of `[voice]` config defaults).
#[derive(Debug, Clone)]
pub struct VoiceSessionOptions {
    pub mode: VoiceMode,
    pub submit: bool,
    pub language: Option<String>,
    pub skill: Option<String>,
    pub mute_during_tts: bool,
}

impl VoiceSessionOptions {
    pub fn from_config(config: &Config) -> Self {
        Self {
            mode: config.voice.mode,
            submit: config.voice.submit,
            language: config.voice.resolved_language().map(str::to_string),
            skill: config.voice.resolved_skill().map(str::to_string),
            mute_during_tts: true,
        }
    }
}

#[derive(Debug)]
enum VoiceControl {
    Flush,
    Stop,
}

/// Handle to an active background voice capture session.
///
/// Dropping [`VoiceHandle`] signals the session to stop and release the
/// microphone immediately.
pub struct VoiceHandle {
    control_tx: mpsc::UnboundedSender<VoiceControl>,
    task: JoinHandle<()>,
}

impl VoiceHandle {
    /// Spawns a new voice capture session backed by the default input
    /// microphone and the configured `speaches` server.
    pub fn spawn(
        config: Config,
        opts: VoiceSessionOptions,
        event_tx: mpsc::UnboundedSender<VoiceEvent>,
    ) -> Self {
        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(async move {
            run_session(config, opts, control_rx, event_tx).await;
        });
        Self { control_tx, task }
    }

    /// Flushes any in-progress speech utterance immediately so the user does
    /// not have to wait for the VAD silence hangover.
    pub fn flush(&self) {
        let _ = self.control_tx.send(VoiceControl::Flush);
    }

    /// Signals the session to stop and release the microphone cleanly.
    pub fn stop(&self) {
        let _ = self.control_tx.send(VoiceControl::Stop);
    }
}

impl Drop for VoiceHandle {
    fn drop(&mut self) {
        let _ = self.control_tx.send(VoiceControl::Stop);
        self.task.abort();
    }
}

async fn run_session(
    config: Config,
    opts: VoiceSessionOptions,
    mut control_rx: mpsc::UnboundedReceiver<VoiceControl>,
    event_tx: mpsc::UnboundedSender<VoiceEvent>,
) {
    let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Connecting));

    let client =
        match SpeachesClient::from_config(&config, None, None, opts.language.as_deref()).await {
            Ok(c) => c,
            Err(e) => {
                let _ = event_tx.send(VoiceEvent::Error(format!("{e:#}")));
                let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
                return;
            }
        };

    // Fail fast if speaches is down before opening the microphone.
    let health = tokio::select! {
        res = client.health_check() => res,
        ctrl = control_rx.recv() => {
            if matches!(ctrl, Some(VoiceControl::Stop) | None) {
                let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
                return;
            }
            client.health_check().await
        }
    };
    if let Err(e) = health {
        let _ = event_tx.send(VoiceEvent::Error(format!("{e:#}")));
        let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
        return;
    }

    let mic = match tokio::task::spawn_blocking(MicCapture::start).await {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => {
            let _ = event_tx.send(VoiceEvent::Error(format!("{e:#}")));
            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
            return;
        }
        Err(e) => {
            let _ = event_tx.send(VoiceEvent::Error(format!("Mic startup task panicked: {e}")));
            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
            return;
        }
    };

    let vad = VadSegmenter::with_config(VadConfig::from(&config.voice));
    let mute_during_tts = opts.mute_during_tts;

    run_pipeline(mic, vad, client, opts, control_rx, event_tx, move || {
        mute_during_tts && crate::tools::is_tts_playback_active()
    })
    .await;
}

/// Abstract audio chunk source so the voice pipeline can be unit-tested
/// deterministically without real microphone hardware.
pub(crate) trait AudioSource: Send {
    fn recv_chunk(&mut self) -> impl std::future::Future<Output = Option<Vec<f32>>> + Send;
}

impl AudioSource for MicCapture {
    fn recv_chunk(&mut self) -> impl std::future::Future<Output = Option<Vec<f32>>> + Send {
        self.recv()
    }
}

async fn run_pipeline<A, F>(
    mut audio: A,
    mut vad: VadSegmenter,
    client: SpeachesClient,
    opts: VoiceSessionOptions,
    mut control_rx: mpsc::UnboundedReceiver<VoiceControl>,
    event_tx: mpsc::UnboundedSender<VoiceEvent>,
    is_muted: F,
) where
    A: AudioSource,
    F: Fn() -> bool + Send + 'static,
{
    let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));

    match opts.mode {
        VoiceMode::Oneshot => {
            let utterance =
                capture_one_utterance(&mut audio, &mut vad, &mut control_rx, &event_tx, &is_muted)
                    .await;

            // Release the microphone hardware BEFORE waiting on HTTP STT.
            drop(audio);

            if let Some(samples) = utterance {
                let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Transcribing));
                let result = tokio::select! {
                    res = transcribe_and_format(&client, &samples, &opts) => Some(res),
                    ctrl = control_rx.recv() => {
                        match ctrl {
                            Some(VoiceControl::Stop) | None => None,
                            Some(VoiceControl::Flush) => {
                                Some(transcribe_and_format(&client, &samples, &opts).await)
                            }
                        }
                    }
                };
                if let Some(res) = result {
                    emit_transcription_result(res, opts.submit, &event_tx);
                }
            }

            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
        }
        VoiceMode::Continuous => {
            let gate = Arc::new(Semaphore::new(1));
            let mut tts_was_muted = false;

            loop {
                tokio::select! {
                    ctrl = control_rx.recv() => {
                        match ctrl {
                            Some(VoiceControl::Stop) | None => break,
                            Some(VoiceControl::Flush) => {
                                if let Some(samples) = vad.flush() {
                                    spawn_continuous_transcribe(
                                        client.clone(),
                                        samples,
                                        opts.clone(),
                                        Arc::clone(&gate),
                                        event_tx.clone(),
                                    );
                                } else {
                                    let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
                                }
                            }
                        }
                    }
                    maybe_chunk = audio.recv_chunk() => {
                        let Some(chunk) = maybe_chunk else {
                            break;
                        };
                        if is_muted() {
                            if !tts_was_muted {
                                vad.reset();
                                tts_was_muted = true;
                                let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
                            }
                            continue;
                        }
                        tts_was_muted = false;

                        for action in vad.push_samples(&chunk) {
                            match action {
                                VadAction::SpeechStarted => {
                                    let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Speaking));
                                }
                                VadAction::SpeechCancelled => {
                                    let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
                                }
                                VadAction::Utterance(samples) => {
                                    spawn_continuous_transcribe(
                                        client.clone(),
                                        samples,
                                        opts.clone(),
                                        Arc::clone(&gate),
                                        event_tx.clone(),
                                    );
                                }
                            }
                        }
                    }
                }
            }

            drop(audio);
            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Off));
        }
    }
}

async fn capture_one_utterance<A, F>(
    audio: &mut A,
    vad: &mut VadSegmenter,
    control_rx: &mut mpsc::UnboundedReceiver<VoiceControl>,
    event_tx: &mpsc::UnboundedSender<VoiceEvent>,
    is_muted: &F,
) -> Option<Vec<f32>>
where
    A: AudioSource,
    F: Fn() -> bool,
{
    let mut tts_was_muted = false;
    loop {
        tokio::select! {
            ctrl = control_rx.recv() => {
                match ctrl {
                    Some(VoiceControl::Stop) | None => return None,
                    Some(VoiceControl::Flush) => {
                        return vad.flush();
                    }
                }
            }
            maybe_chunk = audio.recv_chunk() => {
                let chunk = maybe_chunk?;
                if is_muted() {
                    if !tts_was_muted {
                        vad.reset();
                        tts_was_muted = true;
                        let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
                    }
                    continue;
                }
                tts_was_muted = false;

                for action in vad.push_samples(&chunk) {
                    match action {
                        VadAction::SpeechStarted => {
                            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Speaking));
                        }
                        VadAction::SpeechCancelled => {
                            let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
                        }
                        VadAction::Utterance(samples) => {
                            return Some(samples);
                        }
                    }
                }
            }
        }
    }
}

fn spawn_continuous_transcribe(
    client: SpeachesClient,
    samples: Vec<f32>,
    opts: VoiceSessionOptions,
    gate: Arc<Semaphore>,
    event_tx: mpsc::UnboundedSender<VoiceEvent>,
) {
    tokio::spawn(async move {
        let Ok(_permit) = gate.acquire().await else {
            return;
        };
        let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Transcribing));
        let res = transcribe_and_format(&client, &samples, &opts).await;
        emit_transcription_result(res, opts.submit, &event_tx);
        let _ = event_tx.send(VoiceEvent::StateChanged(VoiceState::Listening));
    });
}

async fn transcribe_and_format(
    client: &SpeachesClient,
    samples: &[f32],
    opts: &VoiceSessionOptions,
) -> Result<String> {
    let raw = client
        .transcribe_pcm(samples, opts.language.as_deref())
        .await?;
    Ok(format_with_skill(&raw, opts.skill.as_deref()))
}

fn emit_transcription_result(
    res: Result<String>,
    submit: bool,
    event_tx: &mpsc::UnboundedSender<VoiceEvent>,
) {
    match res {
        Ok(text) if !text.trim().is_empty() => {
            let _ = event_tx.send(VoiceEvent::Transcript { text, submit });
        }
        Ok(_) => {
            tracing::debug!("Voice STT returned empty transcript");
        }
        Err(e) => {
            let _ = event_tx.send(VoiceEvent::Error(format!("{e:#}")));
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::VoiceSettings;
    use crate::voice::vad::{SILENCE_HANGOVER_FRAMES, VAD_FRAME_SAMPLES};
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::post;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    struct ChannelAudioSource {
        rx: mpsc::Receiver<Vec<f32>>,
    }

    impl AudioSource for ChannelAudioSource {
        async fn recv_chunk(&mut self) -> Option<Vec<f32>> {
            self.rx.recv().await
        }
    }

    async fn spawn_stt_mock(replies: Vec<&'static str>) -> String {
        let idx = Arc::new(AtomicUsize::new(0));
        let replies = Arc::new(replies);
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move || {
                let idx = Arc::clone(&idx);
                let replies = Arc::clone(&replies);
                async move {
                    let i = idx.fetch_add(1, Ordering::SeqCst);
                    let text = replies.get(i).copied().unwrap_or("");
                    (StatusCode::OK, format!(r#"{{"text":"{text}"}}"#))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    fn energy_vad() -> VadSegmenter {
        VadSegmenter::with_test_predicate(VadConfig::default(), |frame| {
            frame.iter().any(|s| s.abs() > 0.1)
        })
    }

    fn speech_like_chunk(frames: usize) -> Vec<f32> {
        vec![0.5f32; frames * VAD_FRAME_SAMPLES]
    }

    #[tokio::test]
    async fn oneshot_pipeline_captures_utterance_and_formats_skill() {
        let url = spawn_stt_mock(vec!["run cargo test"]).await;
        let settings = VoiceSettings {
            server_url: url,
            allow_private: true,
            ..VoiceSettings::default()
        };
        let client = SpeachesClient::connect(&settings).await.unwrap();

        let (audio_tx, audio_rx) = mpsc::channel(32);
        let (_ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

        let vad = energy_vad();
        let opts = VoiceSessionOptions {
            mode: VoiceMode::Oneshot,
            submit: true,
            language: Some("en".into()),
            skill: Some("feature".into()),
            mute_during_tts: false,
        };

        let task = tokio::spawn(run_pipeline(
            ChannelAudioSource { rx: audio_rx },
            vad,
            client,
            opts,
            ctrl_rx,
            ev_tx,
            || false,
        ));

        audio_tx.send(speech_like_chunk(25)).await.unwrap();
        audio_tx
            .send(vec![0.0; VAD_FRAME_SAMPLES * (SILENCE_HANGOVER_FRAMES + 2)])
            .await
            .unwrap();

        task.await.unwrap();

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }

        assert_eq!(
            events.first(),
            Some(&VoiceEvent::StateChanged(VoiceState::Listening))
        );
        assert!(events.contains(&VoiceEvent::StateChanged(VoiceState::Speaking)));
        assert!(events.contains(&VoiceEvent::StateChanged(VoiceState::Transcribing)));
        assert!(events.contains(&VoiceEvent::Transcript {
            text: "@feature run cargo test".into(),
            submit: true,
        }));
        assert_eq!(
            events.last(),
            Some(&VoiceEvent::StateChanged(VoiceState::Off))
        );
    }

    #[tokio::test]
    async fn oneshot_flush_triggers_immediate_transcription() {
        let url = spawn_stt_mock(vec!["flushed early"]).await;
        let settings = VoiceSettings {
            server_url: url,
            allow_private: true,
            ..VoiceSettings::default()
        };
        let client = SpeachesClient::connect(&settings).await.unwrap();

        let (audio_tx, audio_rx) = mpsc::channel(32);
        let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

        let vad = energy_vad();
        let opts = VoiceSessionOptions {
            mode: VoiceMode::Oneshot,
            submit: false,
            language: Some("en".into()),
            skill: None,
            mute_during_tts: false,
        };

        let task = tokio::spawn(run_pipeline(
            ChannelAudioSource { rx: audio_rx },
            vad,
            client,
            opts,
            ctrl_rx,
            ev_tx,
            || false,
        ));

        // Send voiced speech with NO trailing silence, wait for Speaking, then Flush.
        audio_tx.send(speech_like_chunk(25)).await.unwrap();
        while let Some(ev) = ev_rx.recv().await {
            if ev == VoiceEvent::StateChanged(VoiceState::Speaking) {
                ctrl_tx.send(VoiceControl::Flush).unwrap();
                break;
            }
        }

        let mut got_transcript = None;
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                VoiceEvent::Transcript { text, submit } => {
                    got_transcript = Some((text, submit));
                }
                VoiceEvent::StateChanged(VoiceState::Off) => break,
                _ => {}
            }
        }
        task.await.unwrap();
        assert_eq!(got_transcript, Some(("flushed early".into(), false)));
    }

    #[tokio::test]
    async fn tts_mute_guard_ignores_audio_while_playing() {
        let url = spawn_stt_mock(vec!["should not happen"]).await;
        let settings = VoiceSettings {
            server_url: url,
            allow_private: true,
            ..VoiceSettings::default()
        };
        let client = SpeachesClient::connect(&settings).await.unwrap();

        let (audio_tx, audio_rx) = mpsc::channel(32);
        let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

        let muted = Arc::new(AtomicBool::new(true));
        let muted_flag = Arc::clone(&muted);

        let vad = energy_vad();
        let opts = VoiceSessionOptions {
            mode: VoiceMode::Continuous,
            submit: false,
            language: Some("en".into()),
            skill: None,
            mute_during_tts: true,
        };

        let task = tokio::spawn(run_pipeline(
            ChannelAudioSource { rx: audio_rx },
            vad,
            client,
            opts,
            ctrl_rx,
            ev_tx,
            move || muted_flag.load(Ordering::Acquire),
        ));

        audio_tx.send(speech_like_chunk(30)).await.unwrap();
        audio_tx
            .send(vec![0.0; VAD_FRAME_SAMPLES * (SILENCE_HANGOVER_FRAMES + 2)])
            .await
            .unwrap();
        // Give pipeline a moment to drain the muted chunks, then stop.
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        ctrl_tx.send(VoiceControl::Stop).unwrap();
        task.await.unwrap();

        while let Ok(ev) = ev_rx.try_recv() {
            assert!(
                !matches!(ev, VoiceEvent::Transcript { .. }),
                "unexpected transcript while muted: {ev:?}"
            );
            assert!(
                ev != VoiceEvent::StateChanged(VoiceState::Speaking),
                "should not enter Speaking while muted"
            );
        }
    }
}
