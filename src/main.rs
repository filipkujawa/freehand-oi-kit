use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use oi_kit_agent::events::AgentEvent;
use oi_kit_provider_types::conversation::message::MessageContent;
use rmcp::model::Role;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use freehand_oi_kit::{FreehandConfig, FreehandHarness};

#[derive(Parser, Debug)]
#[command(
    name = "freehand-oi-kit",
    about = "FreeHand agent harness built on oi-kit"
)]
struct Cli {
    /// Headless prompt to run (exits when done). If omitted, starts an interactive REPL.
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// Provider: openai, openai-chat, anthropic, google, databricks
    #[arg(long, env = "FREEHAND_PROVIDER", default_value = "openai")]
    provider: String,

    /// Model name
    #[arg(long, env = "FREEHAND_MODEL", default_value = "gpt-6-astra")]
    model: String,

    /// Custom API base URL (e.g. LiteLLM gateway or Ollama)
    #[arg(long, env = "FREEHAND_API_BASE")]
    api_base: Option<String>,

    /// Environment variable holding the API key
    #[arg(long)]
    api_key_env: Option<String>,

    /// Working directory for bash commands
    #[arg(short = 'w', long)]
    workdir: Option<PathBuf>,

    /// Session directory holding prompt.md, transcript.json, .state/, and log/
    #[arg(
        short = 's',
        long,
        env = "FREEHAND_SESSION",
        default_value = ".freehand-session"
    )]
    session: PathBuf,

    /// Default per-command bash timeout in seconds
    #[arg(long, default_value_t = 120)]
    bash_timeout_s: u64,

    /// Maximum turns per user prompt
    #[arg(long, default_value_t = 1000)]
    max_turns: u32,

    /// Stop if session cost exceeds this USD limit
    #[arg(long)]
    max_cost_usd: Option<f64>,

    /// Context window size (shown in the meter and used for optional compaction)
    #[arg(long)]
    context_window: Option<usize>,

    /// Enable automatic context compaction (off by default, matching FreeHand)
    #[arg(long, default_value_t = false)]
    auto_compact: bool,

    /// Disable the per-turn status line meter
    #[arg(long, default_value_t = false)]
    no_status_line: bool,

    /// Reasoning effort: low, medium, high, max
    #[arg(long, default_value = "high")]
    reasoning_effort: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let workdir = match cli.workdir {
        Some(dir) => dir,
        None => std::env::current_dir()?,
    };

    let config = FreehandConfig {
        provider: cli.provider,
        model: cli.model,
        api_base: cli.api_base,
        api_key_env: cli.api_key_env,
        workdir,
        session_dir: cli.session,
        bash_timeout_s: cli.bash_timeout_s,
        status_line: !cli.no_status_line,
        max_turns: cli.max_turns,
        max_cost_usd: cli.max_cost_usd,
        context_window: cli.context_window,
        auto_compact: cli.auto_compact,
        reasoning_effort: (!cli.reasoning_effort.is_empty()).then_some(cli.reasoning_effort),
        ..Default::default()
    };

    let harness = FreehandHarness::open(config)?;

    if let Some(prompt) = cli.prompt {
        run_one_turn(&harness, prompt, true).await?;
        return Ok(());
    }

    eprintln!(
        "freehand-oi-kit | provider={} model={} session={}",
        harness.config.provider,
        harness.config.model,
        harness.config.session_dir.display()
    );
    eprintln!("Commands: /status, /context, /clear, !cmd, Ctrl-C to interrupt, Ctrl-D to exit.");

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        eprint!("\n> ");
        io::stderr().flush()?;
        let Some(line) = lines.next_line().await? else {
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/clear" {
            harness.store.reset_conversation()?;
            eprintln!("[session cleared]");
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        run_one_turn(&harness, input.to_string(), false).await?;
    }

    Ok(())
}

async fn run_one_turn(harness: &FreehandHarness, prompt: String, headless: bool) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();

    let sig_cancel = cancel.clone();
    let ctrl_c = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            sig_cancel.cancel();
        }
    });

    let render = tokio::spawn(async move {
        let mut out = io::stdout();
        let mut err = io::stderr();
        let mut printed_text = false;
        while let Some(event) = rx.recv().await {
            if let AgentEvent::Message(msg) = event {
                if !msg.is_user_visible() {
                    continue;
                }
                for block in &msg.content {
                    match block {
                        MessageContent::Text(t) if msg.role == Role::Assistant => {
                            let _ = write!(out, "{}", t.text);
                            let _ = out.flush();
                            printed_text = true;
                        }
                        MessageContent::ToolRequest(req) => {
                            if printed_text {
                                let _ = writeln!(out);
                                printed_text = false;
                            }
                            if let Ok(call) = &req.tool_call {
                                let args = call
                                    .arguments
                                    .as_ref()
                                    .map(|a| serde_json::Value::Object(a.clone()).to_string())
                                    .unwrap_or_default();
                                let _ = writeln!(err, "$ {} {}", call.name, args);
                            }
                        }
                        MessageContent::ToolResponse(resp) => {
                            let preview = match &resp.tool_result {
                                Ok(res) => res
                                    .content
                                    .iter()
                                    .filter_map(|c| c.as_text().map(|t| t.text.as_str()))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                Err(e) => format!("error: {e}"),
                            };
                            let summary: String = preview.chars().take(400).collect();
                            let _ = writeln!(err, "  -> {}", summary.replace('\n', "\n     "));
                        }
                        MessageContent::Error(e) => {
                            let _ = writeln!(err, "[error] {}", e.message);
                        }
                        _ => {}
                    }
                }
            }
        }
        if printed_text {
            let _ = writeln!(out);
        }
    });

    let session = harness.submit(prompt, tx, cancel).await?;
    ctrl_c.abort();
    let _ = render.await;

    if !headless {
        eprintln!("{}", session.meta.format_status_line());
    }
    Ok(())
}
