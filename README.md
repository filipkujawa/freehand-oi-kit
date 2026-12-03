# freehand-oi-kit

A standalone rebuild of Microsoft Research's [FreeHand](https://github.com/microsoft/FreeHand) agent harness built on the published [`oi-kit`](https://github.com/aaif-goose/goose) crates (`oi-kit-agent`, `oi-kit-providers`, `oi-kit-provider-types`, and `oi-kit-context-management`).

This demo shows how an opinionated coding agent harness with a minimal prompt, a single `bash` tool, and a model-editable transcript can be assembled from `oi-kit`'s composable unrolled agent loop instead of writing provider adapters, streaming codecs, and retry/cancellation plumbing from scratch.

## Features

- Minimal ~200-word descriptive runtime prompt (`prompt.md` in the session directory) with `{transcript_path}` and `{image_part}` substitution.
- Single `bash` tool (`BashToolProvider`) with per-call `timeout_s`, process-group kill on timeout or Ctrl-C, full stdout/stderr logs in `log/outputs/`, middle truncation, and `FREEHAND_SESSION` in the environment.
- Model- and user-editable `transcript.json`: the model can remove, shorten, reorganize, or insert image blocks (`{"type": "image", "data": "<base64>", "mimeType": "image/png"}`) via `bash`.
- Mid-turn edit adoption that preserves the current turn's in-memory tool call and tool response tail.
- Automatic revert to `.state/transcript.last_good.json` if the provider rejects an edited transcript, returning the error text so the model can recover.
- Per-turn status line meter (`[harness] turn N | context ... | total in ... (cached ...) out ... | $... | ... min elapsed`) appended after tool turns without mutating earlier prompt cache prefixes.
- Automatic continuation when a response stops at the output token limit (`ContinueOnIncompleteOperation`).
- Optional automatic compaction (`--auto-compact`, off by default to match FreeHand) and optional cost guard (`--max-cost-usd`).
- Built-in `/status`, `/context`, `/compact` (when `--auto-compact` is enabled), `/clear`, and `!cmd` bang commands.
- Multi-provider support via `oi-kit-providers`: `openai` (Responses API with `prompt_cache_key`), `openai-chat`, `openai-compatible`, `anthropic`, `google`, and `databricks`.

## Quickstart

Run the offline integration test suite (uses a scripted mock `Provider`, no API key required):

```bash
cargo test
```

Run interactively:

```bash
# OpenAI (Responses API)
OPENAI_API_KEY=... cargo run -- --provider openai --model gpt-6-astra

# Anthropic
ANTHROPIC_API_KEY=... cargo run -- --provider anthropic --model claude-opus-5-5

# Google Gemini
GOOGLE_API_KEY=... cargo run -- --provider google --model gemini-4-neon

# Local or OpenAI-compatible gateway (Ollama, LiteLLM, vLLM)
cargo run -- --provider openai-chat --api-base http://localhost:11434/v1 --model qwen3.8-max
```

Run a one-shot headless task:

```bash
OPENAI_API_KEY=... cargo run -- -s .freehand-session -p "inspect this repo and summarize it"
```

Pass `--help` to see all flags (`--workdir`, `--session`, `--bash-timeout-s`, `--max-turns`, `--max-cost-usd`, `--context-window`, `--auto-compact`, `--no-status-line`, `--reasoning-effort`).

## Architecture

The harness wires 10 built-in `oi-kit-agent` operations and 5 small FreeHand-specific operations (`src/ops.rs`) into one `oi-kit-agent::StateMachine` in `src/harness.rs`:

1. `SlashCommandOperation` (`oi-kit-agent`)
2. `BangCommandOperation` (`oi-kit-agent`)
3. `TranscriptSyncOperation` (FreeHand - detects and adopts `transcript.json` edits while keeping the current-turn tail)
4. `CompactionOperation` (`oi-kit-agent`, included only with `--auto-compact`)
5. `TranscriptRevertOperation` (FreeHand - restores `.state/transcript.last_good.json` when the API rejects an edited transcript)
6. `ExitOnErrorOperation` (`oi-kit-agent`)
7. `EmptyResponseOperation` (`oi-kit-agent`)
8. `ContinueOnIncompleteOperation` (FreeHand - continues when `output_token_limit_reached`)
9. `CostLimitOperation` (FreeHand - included only with `--max-cost-usd`)
10. `ToolOperation` + `BashToolProvider` (`oi-kit-agent` + FreeHand `bash` tool)
11. `UnhandledToolCallsOperation` (`oi-kit-agent`)
12. `MeterOperation` (FreeHand - appends the status line, flushes `transcript.json`, exposes `/status` and `/context`)
13. `MaxTurnsOperation` (`oi-kit-agent`)
14. `SteerOperation` (`oi-kit-agent`)
15. `InferenceRunner` + `FreehandPromptPreparer` (`oi-kit-agent`)

## Session Layout

Each session directory (`-s`, default `.freehand-session`) contains:

```text
.freehand-session/
├── prompt.md                      # Editable ~200-word runtime prompt
├── transcript.json                # Canonical conversation editable by the model or user
├── .state/
│   ├── meta.json                  # Turn, token, cost, SHA-256, and edit/revert counters
│   └── transcript.last_good.json  # Last accepted transcript snapshot for automatic revert
└── log/
    └── outputs/
        └── t001_c1.txt            # Un-truncated bash stdout/stderr logs
```

## Comparison vs `microsoft/FreeHand`

Comparing FreeHand's core runtime (`src/freehand/runtime/`) against this `oi-kit` rebuild:

| Subsystem | FreeHand (Python) | `freehand-oi-kit` (Rust) | Reduction |
|---|---:|---:|---:|
| Providers, streaming, SSE, caching, format translation | 1,725 lines (1,503 SLOC) | 177 lines (166 SLOC) | -90% |
| Context compaction | ~355 lines (`compaction.py` + `agent.py`) | ~20 lines (config + estimator) | -94% |
| Core runtime (`agent.py` + `providers.py` + `compaction.py` vs `src/*.rs` minus `main.rs`) | 3,849 lines (3,383 SLOC) | 1,738 lines (1,574 SLOC) | -55% |
| Full `runtime/` vs full `src/` (including CLI) | 4,960 lines (4,341 SLOC) | 1,961 lines (1,755 SLOC) | -60% |

Scope notes:

- FreeHand also ships a terminal UI, web UI, Electron wrapper, HTTP/daemon control plane, ChatGPT OAuth/Copilot auth, and WebSocket mid-stream steering, which are intentionally outside this demo.
- `freehand-oi-kit` stores `transcript.json` in `oi-kit`'s canonical `Conversation` JSON format rather than provider-native wire JSON, so switching providers mid-session requires no N-by-N transcript translators.
- Harness notices are stored as `agent_only()` user messages because `oi-kit-provider-types` exposes `User` and `Assistant` roles.

## Credits and License

Inspired by Microsoft Research's [FreeHand](https://github.com/microsoft/FreeHand) (MIT License) and built on the [goose / `oi-kit`](https://github.com/aaif-goose/goose) crates (Apache-2.0).

This repository is licensed under the [Apache License 2.0](LICENSE).
