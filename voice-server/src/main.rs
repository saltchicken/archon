mod config;
mod input;
mod output;
mod pipeline;
mod server;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "voice-server", version, about = "Standalone voice-to-text server for Archon")]
struct Cli {
    /// Port to listen on (WebSocket + HTTP)
    #[arg(short, long, default_value_t = 8765)]
    port: u16,

    /// Bind address
    #[arg(short, long, default_value = "127.0.0.1")]
    host: String,

    /// Path to Whisper model file (.bin)
    #[arg(long)]
    model: Option<PathBuf>,

    /// Target language (e.g. "en", "de")
    #[arg(short, long, default_value = "en")]
    language: String,

    /// Use GPU acceleration if available
    #[arg(long)]
    gpu: bool,

    /// Mode of operation
    #[command(subcommand)]
    mode: Option<Mode>,

    /// Archon IPC host for text injection
    #[arg(long, default_value = "127.0.0.1")]
    archon_host: String,

    /// Archon IPC port for text injection
    #[arg(long, default_value_t = 47810)]
    archon_port: u16,

    /// Auto-submit injected text to Archon
    #[arg(long)]
    submit: bool,

    /// Log level
    #[arg(short, long, default_value = "info")]
    log: String,
}

#[derive(Subcommand)]
enum Mode {
    /// Run as WebSocket + HTTP server (default)
    Server,
    /// Capture from local microphone and inject into Archon
    Mic,
    /// Transcribe an audio file and print/inject result
    File {
        /// Path to audio file (WAV, FLAC, etc.)
        path: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| cli.log.clone().into()),
        )
        .init();

    let config = config::ServerConfig {
        host: cli.host,
        port: cli.port,
        model_path: cli.model,
        language: cli.language,
        gpu: cli.gpu,
        archon_host: cli.archon_host,
        archon_port: cli.archon_port,
        submit: cli.submit,
    };

    let mode = cli.mode.unwrap_or(Mode::Server);

    match mode {
        Mode::Server => run_server(config).await,
        Mode::Mic => run_mic_mode(config).await,
        Mode::File { path } => run_file_mode(config, path).await,
    }
}

async fn run_server(cfg: config::ServerConfig) -> Result<()> {
    tracing::info!("Starting voice-server on {}:{}", cfg.host, cfg.port);

    // Load Whisper engine
    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;
    tracing::info!("Whisper engine ready");

    // Build the Axum app
    let state = server::AppState {
        stt: std::sync::Arc::new(tokio::sync::Mutex::new(stt)),
        config: cfg.clone(),
    };

    let app = server::build_app(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    tracing::info!("Listening on ws://{} (WebSocket) and http://{} (HTTP)", addr, addr);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

async fn run_mic_mode(cfg: config::ServerConfig) -> Result<()> {
    tracing::info!("Starting mic capture mode → Archon at {}:{}", cfg.archon_host, cfg.archon_port);

    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;
    let mut vad = pipeline::vad::VadSegmenter::new();
    let mut mic = input::mic::MicCapture::new()?;

    tracing::info!("Listening on microphone. Press Ctrl+C to stop.");

    loop {
        let samples = mic.read_block().await?;
        let mono_16k = pipeline::resample::to_16k_mono(&samples, mic.sample_rate(), mic.channels());

        let segments = vad.push_samples(&mono_16k);
        for segment in segments {
            tracing::info!("Transcribing {} samples...", segment.len());
            let text = stt.transcribe(&segment).await?;
            if !text.trim().is_empty() {
                tracing::info!("Transcript: {}", text.trim());
                output::archon_ipc::send_to_archon(
                    &cfg.archon_host,
                    cfg.archon_port,
                    &text,
                    cfg.submit,
                )
                .await?;
            }
        }
    }
}

async fn run_file_mode(cfg: config::ServerConfig, path: PathBuf) -> Result<()> {
    tracing::info!("Transcribing file: {}", path.display());

    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;

    // Read audio file (supports WAV natively; other formats via whisper.cpp built-in decoder)
    let text = stt.transcribe_file(&path).await?;
    println!("{}", text.trim());

    if cfg.submit {
        output::archon_ipc::send_to_archon(
            &cfg.archon_host,
            cfg.archon_port,
            &text,
            true,
        )
        .await?;
        tracing::info!("Injected into Archon");
    }

    Ok(())
}
