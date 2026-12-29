//! CLI handlers for `archon voice <mic | file | check>`.

use crate::cli::VoiceCommand;
use crate::config::{Config, VoiceMode};
use crate::voice::{MicCapture, SpeachesClient, VadConfig, VadSegmenter, format_with_skill};
use anyhow::{Result, bail};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Dispatches `archon voice <subcommand>`.
pub async fn handle_command(cmd: VoiceCommand, config: &Config) -> Result<()> {
    match cmd {
        VoiceCommand::Check { url } => run_check(config, url.as_deref()).await,
        VoiceCommand::File {
            path,
            url,
            model,
            lang,
            inject,
            submit,
            skill,
            host,
            port,
        } => {
            validate_inject_flags(inject, submit, skill.as_deref())?;
            let ipc_host = host.as_deref().unwrap_or(&config.ipc.host);
            let ipc_port = port.unwrap_or(config.ipc.port);

            if inject {
                check_archon_ipc_reachable(ipc_host, ipc_port).await?;
            }

            let client = SpeachesClient::from_config(
                config,
                url.as_deref(),
                model.as_deref(),
                lang.as_deref(),
            )
            .await?;
            client.health_check().await?;

            let raw = client.transcribe_file(&path, lang.as_deref()).await?;
            let formatted = format_with_skill(&raw, skill.as_deref());
            if formatted.is_empty() {
                return Ok(());
            }

            println!("{formatted}");
            if inject {
                crate::ipc::send_to_archon(&formatted, submit, ipc_host, ipc_port).await?;
            }
            Ok(())
        }
        VoiceCommand::Mic {
            keep_listening,
            url,
            model,
            lang,
            inject,
            submit,
            skill,
            host,
            port,
        } => {
            validate_inject_flags(inject, submit, skill.as_deref())?;
            let ipc_host = host.as_deref().unwrap_or(&config.ipc.host).to_string();
            let ipc_port = port.unwrap_or(config.ipc.port);

            if inject {
                check_archon_ipc_reachable(&ipc_host, ipc_port).await?;
            }

            let client = SpeachesClient::from_config(
                config,
                url.as_deref(),
                model.as_deref(),
                lang.as_deref(),
            )
            .await?;
            client.health_check().await?;

            let mut mic = tokio::task::spawn_blocking(MicCapture::start)
                .await
                .map_err(|e| anyhow::anyhow!("Mic startup task panicked: {e}"))??;
            let mut vad = VadSegmenter::with_config(VadConfig::from(&config.voice));
            let mode = if keep_listening {
                VoiceMode::Continuous
            } else {
                VoiceMode::Oneshot
            };

            eprintln!(
                "Listening on {} (speaches: {}, model: {}, mode: {}) — press Ctrl+C to stop",
                mic.device_description(),
                client.base_url(),
                client.model(),
                if keep_listening { "loop" } else { "oneshot" },
            );

            let gate = Arc::new(Semaphore::new(1));
            let ctrl_c = tokio::signal::ctrl_c();
            tokio::pin!(ctrl_c);

            loop {
                tokio::select! {
                    _ = &mut ctrl_c => {
                        if let Some(samples) = vad.flush() {
                            drop(mic);
                            transcribe_and_emit(
                                &client,
                                &samples,
                                lang.as_deref(),
                                skill.as_deref(),
                                inject,
                                submit,
                                &ipc_host,
                                ipc_port,
                            )
                            .await?;
                        }
                        break;
                    }
                    maybe_chunk = mic.recv() => {
                        let Some(chunk) = maybe_chunk else {
                            break;
                        };
                        for action in vad.push_samples(&chunk) {
                            match action {
                                crate::voice::VadAction::SpeechStarted => {
                                    eprintln!("[speaking...]");
                                }
                                crate::voice::VadAction::SpeechCancelled => {}
                                crate::voice::VadAction::Utterance(samples) => {
                                    if mode == VoiceMode::Oneshot {
                                        drop(mic);
                                        transcribe_and_emit(
                                            &client,
                                            &samples,
                                            lang.as_deref(),
                                            skill.as_deref(),
                                            inject,
                                            submit,
                                            &ipc_host,
                                            ipc_port,
                                        )
                                        .await?;
                                        return Ok(());
                                    }

                                    let client = client.clone();
                                    let lang = lang.clone();
                                    let skill = skill.clone();
                                    let ipc_host = ipc_host.clone();
                                    let gate = Arc::clone(&gate);
                                    tokio::spawn(async move {
                                        let Ok(_permit) = gate.acquire().await else {
                                            return;
                                        };
                                        if let Err(e) = transcribe_and_emit(
                                            &client,
                                            &samples,
                                            lang.as_deref(),
                                            skill.as_deref(),
                                            inject,
                                            submit,
                                            &ipc_host,
                                            ipc_port,
                                        )
                                        .await
                                        {
                                            eprintln!("error: {e:#}");
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }

            Ok(())
        }
    }
}

async fn run_check(config: &Config, url_override: Option<&str>) -> Result<()> {
    let mut ok = true;

    match tokio::task::spawn_blocking(MicCapture::check_default_device).await {
        Ok(Ok(desc)) => println!("Mic:      OK — {desc}"),
        Ok(Err(e)) => {
            println!("Mic:      ERROR — {e}");
            ok = false;
        }
        Err(e) => {
            println!("Mic:      ERROR — check task panicked: {e}");
            ok = false;
        }
    }

    match SpeachesClient::from_config(config, url_override, None, None).await {
        Ok(client) => {
            println!("Server:   {}", client.base_url());
            println!("Model:    {}", client.model());
            match client.health_check().await {
                Ok(()) => {
                    println!("Health:   OK");
                    match client.list_models().await {
                        Ok(models) if !models.is_empty() => {
                            let loaded = models.iter().any(|m| m == client.model());
                            println!(
                                "Models:   {} installed (configured model {}: {})",
                                models.len(),
                                if loaded { "present" } else { "NOT installed" },
                                client.model()
                            );
                            for m in &models {
                                let marker = if m == client.model() { "*" } else { "-" };
                                println!("          {marker} {m}");
                            }
                            if !loaded {
                                ok = false;
                            }
                        }
                        Ok(_) => println!("Models:   (none installed)"),
                        Err(e) => println!("Models:   could not list ({e})"),
                    }
                }
                Err(e) => {
                    println!("Health:   ERROR — {e}");
                    ok = false;
                }
            }
        }
        Err(e) => {
            println!("Server:   ERROR — {e}");
            ok = false;
        }
    }

    if !ok {
        bail!("Voice environment check failed");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn transcribe_and_emit(
    client: &SpeachesClient,
    samples: &[f32],
    lang: Option<&str>,
    skill: Option<&str>,
    inject: bool,
    submit: bool,
    ipc_host: &str,
    ipc_port: u16,
) -> Result<()> {
    let raw = client.transcribe_pcm(samples, lang).await?;
    let formatted = format_with_skill(&raw, skill);
    if formatted.is_empty() {
        return Ok(());
    }
    println!("{formatted}");
    if inject {
        crate::ipc::send_to_archon(&formatted, submit, ipc_host, ipc_port).await?;
    }
    Ok(())
}

fn validate_inject_flags(inject: bool, submit: bool, skill: Option<&str>) -> Result<()> {
    if let Some(s) = skill
        && s.trim().is_empty()
    {
        bail!("--skill cannot be empty");
    }
    if submit && !inject {
        bail!("--submit requires --inject");
    }
    if skill.is_some() && !inject {
        bail!("--skill requires --inject");
    }
    Ok(())
}

async fn check_archon_ipc_reachable(host: &str, port: u16) -> Result<()> {
    if crate::ipc::probe_running(host, port).await.is_some() {
        return Ok(());
    }
    let addr = crate::ipc::format_host_port(host, port);
    bail!(
        "No running Archon instance found at '{addr}'.\n\
         Start Archon with `--listen` (or set `ipc.enabled = true`) first."
    );
}
