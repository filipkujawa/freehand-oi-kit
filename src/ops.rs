use std::fs;

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::command::{Command, CommandCall};
use oi_kit_agent::inference::{InferenceRequestPreparer, PreparedInferenceRequest};
use oi_kit_agent::operation::{
    Emitter, InferenceInput, Operation, OperationResult, applied, messages_since_kickoff,
    not_applicable, trailing_error, yielded_with,
};
use oi_kit_agent::tool_call_state::pending_tool_requests;
use oi_kit_provider_types::conversation::{
    Conversation,
    message::{Message, MessageErrorKind},
};
use rmcp::model::Role;

use crate::session::{
    FreehandEffect, FreehandSession, load_last_good, parse_transcript_bytes, sha256_hex,
};

const MAX_INCOMPLETE_CONTINUATIONS: usize = 5;

pub struct FreehandPromptPreparer;

#[async_trait]
impl InferenceRequestPreparer<FreehandSession> for FreehandPromptPreparer {
    async fn prepare(
        &self,
        session: &FreehandSession,
        _conversation: &Conversation,
        input: InferenceInput,
    ) -> Result<PreparedInferenceRequest> {
        let mut sections = vec![session.rendered_prompt()?];
        for (_, part) in input.prompt_parts {
            if !part.trim().is_empty() {
                sections.push(part);
            }
        }
        Ok(PreparedInferenceRequest {
            system_prompt: sections.join("\n\n"),
            tools: input.tools,
            additional_messages: Vec::new(),
        })
    }
}

/// Adopts edits to `transcript.json`, preserving this turn's in-memory tail after `saved_len`
/// so active tool call/response pairs stay intact.
pub struct TranscriptSyncOperation;

#[async_trait]
impl Operation<FreehandSession, FreehandEffect> for TranscriptSyncOperation {
    fn name(&self) -> &'static str {
        "transcript_sync"
    }

    async fn run(
        &self,
        session: &FreehandSession,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<FreehandEffect>> {
        if let Ok(turn) = messages_since_kickoff(conversation)
            && pending_tool_requests(turn).next().is_some()
        {
            return not_applicable();
        }

        let path = session.transcript_path();
        let Ok(raw) = fs::read(&path) else {
            return not_applicable();
        };
        let disk_sha = sha256_hex(&raw);
        if disk_sha == session.meta.transcript_sha {
            return not_applicable();
        }

        match parse_transcript_bytes(&raw) {
            Ok(mut edited_items) => {
                let saved_len = session.meta.saved_len.min(conversation.len());
                let tail: Vec<Message> = conversation.messages()[saved_len..].to_vec();
                let tail_len = tail.len();
                let items_after = edited_items.len();
                edited_items.extend(tail);

                let kept = if tail_len > 0 {
                    format!("; the {tail_len} item(s) of the current turn were appended after them")
                } else {
                    String::new()
                };
                let notice = format!(
                    "[harness] loaded your edited transcript.json ({saved_len} -> {items_after} items{kept})."
                );
                let mut note_msg = Message::user().with_text(notice).agent_only();
                self.set_message_meta(&mut note_msg, "adopted", serde_json::json!(true));
                edited_items.push(note_msg);

                let summary = format!(
                    "transcript edited: {saved_len} -> {items_after} items ({} -> {} bytes)",
                    session.meta.saved_bytes,
                    raw.len()
                );
                emit.message(
                    Message::assistant()
                        .with_text(format!("[{summary}]"))
                        .user_only(),
                );

                applied([FreehandEffect::AdoptTranscriptEdit {
                    conversation: Conversation::new_unvalidated(edited_items),
                    items_before: saved_len,
                    items_after,
                    bytes_before: session.meta.saved_bytes,
                    bytes_after: raw.len(),
                }])
            }
            Err(err) => {
                let note = Message::user()
                    .with_text(format!(
                        "[harness] transcript.json was edited but could not be loaded ({err}); the previous transcript is used."
                    ))
                    .agent_only();
                applied([FreehandEffect::RecordBadTranscriptEdit { disk_sha, note }])
            }
        }
    }
}

pub struct TranscriptRevertOperation;

#[async_trait]
impl Operation<FreehandSession, FreehandEffect> for TranscriptRevertOperation {
    fn name(&self) -> &'static str {
        "transcript_revert"
    }

    async fn run(
        &self,
        session: &FreehandSession,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<FreehandEffect>> {
        if !session.meta.edited_pending
            || trailing_error(conversation) != Some(MessageErrorKind::Other)
        {
            return not_applicable();
        }

        let Ok(mut restored) = load_last_good(&session.last_good_path()) else {
            return not_applicable();
        };
        let err_text = conversation
            .last()
            .and_then(|m| {
                m.error().map(|e| e.message.clone()).or_else(|| {
                    let text = m.as_concat_text();
                    (!text.is_empty()).then_some(text)
                })
            })
            .unwrap_or_else(|| "provider rejected the request".to_string());
        let short_err: String = err_text.chars().take(1500).collect();

        restored.push(
            Message::user()
                .with_text(format!(
                    "[harness] the API rejected your edited transcript; the last accepted transcript was restored. Error: {short_err}"
                ))
                .agent_only(),
        );
        emit.message(
            Message::assistant()
                .with_text("[transcript edit rejected by API; restored last good transcript]")
                .user_only(),
        );

        applied([FreehandEffect::RevertTranscript {
            conversation: Conversation::new_unvalidated(restored),
        }])
    }
}

pub struct ContinueOnIncompleteOperation;

#[async_trait]
impl Operation<FreehandSession, FreehandEffect> for ContinueOnIncompleteOperation {
    fn name(&self) -> &'static str {
        "continue_on_incomplete"
    }

    async fn run(
        &self,
        _session: &FreehandSession,
        conversation: &Conversation,
        _emit: &Emitter,
    ) -> Result<OperationResult<FreehandEffect>> {
        let messages = messages_since_kickoff(conversation)?;
        let Some(last) = messages.last() else {
            return not_applicable();
        };
        if last.role != Role::Assistant
            || !last.metadata.output_token_limit_reached
            || pending_tool_requests(messages).next().is_some()
        {
            return not_applicable();
        }

        let continuations = messages
            .iter()
            .filter(|m| self.message_meta(m, "continued").is_some())
            .count();
        if continuations >= MAX_INCOMPLETE_CONTINUATIONS {
            return not_applicable();
        }

        let mut note = Message::user()
            .with_text("[harness] the model response was cut off by the output token limit; continue where you left off.")
            .agent_only();
        self.set_message_meta(&mut note, "continued", serde_json::json!(true));
        applied([FreehandEffect::from(note)])
    }
}

pub struct MeterOperation {
    enabled: bool,
}

impl MeterOperation {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }
}

#[async_trait]
impl Operation<FreehandSession, FreehandEffect> for MeterOperation {
    fn name(&self) -> &'static str {
        "meter"
    }

    async fn commands(
        &self,
        _session: &FreehandSession,
    ) -> Result<Vec<Command<'_, FreehandSession, FreehandEffect>>> {
        let status_cmd = Command::new(
            "status",
            "Show session turn, token, cost, and edit stats",
            |call: CommandCall<'_, '_, FreehandSession>| {
                Box::pin(async move {
                    let m = &call.session.meta;
                    let text = format!(
                        "{}\ntranscript: {} ({} items, {} edits, {} reverts)",
                        m.format_status_line(),
                        call.session.transcript_path().display(),
                        call.conversation.len(),
                        m.transcript_edits,
                        m.transcript_reverts,
                    );
                    let msg = call.emit.message(Message::assistant().with_text(text));
                    yielded_with([FreehandEffect::from(msg)])
                })
            },
        );

        let context_cmd = Command::new(
            "context",
            "Show editable transcript.json location and size",
            |call: CommandCall<'_, '_, FreehandSession>| {
                Box::pin(async move {
                    let text = format!(
                        "transcript: {}\nitems: {}\nbytes: {}\nedits: {}",
                        call.session.transcript_path().display(),
                        call.conversation.len(),
                        call.session.meta.saved_bytes,
                        call.session.meta.transcript_edits,
                    );
                    let msg = call.emit.message(Message::assistant().with_text(text));
                    yielded_with([FreehandEffect::from(msg)])
                })
            },
        );

        Ok(vec![status_cmd, context_cmd])
    }

    async fn run(
        &self,
        session: &FreehandSession,
        conversation: &Conversation,
        _emit: &Emitter,
    ) -> Result<OperationResult<FreehandEffect>> {
        let messages = messages_since_kickoff(conversation)?;
        if pending_tool_requests(messages).next().is_some() {
            return not_applicable();
        }
        let Some(last_assistant_idx) = messages
            .iter()
            .rposition(|m| m.role == Role::Assistant && m.error_kind().is_none())
        else {
            return not_applicable();
        };

        let after_assistant = &messages[last_assistant_idx + 1..];
        if after_assistant.is_empty() {
            return not_applicable();
        }
        if after_assistant
            .iter()
            .any(|m| self.message_meta(m, "stamped").is_some())
        {
            return not_applicable();
        }

        if !self.enabled {
            // Still flush transcript.json at turn boundary even when status_line is disabled.
            let mut marker = Message::user().with_text("").with_visibility(false, false);
            self.set_message_meta(&mut marker, "stamped", serde_json::json!(true));
            return applied([
                FreehandEffect::from(marker),
                FreehandEffect::FlushTranscript,
            ]);
        }

        let mut note = Message::user()
            .with_text(session.meta.format_status_line())
            .agent_only();
        self.set_message_meta(&mut note, "stamped", serde_json::json!(true));
        applied([FreehandEffect::from(note), FreehandEffect::FlushTranscript])
    }
}

pub struct CostLimitOperation {
    max_cost_usd: f64,
}

impl CostLimitOperation {
    pub fn new(max_cost_usd: f64) -> Self {
        Self { max_cost_usd }
    }
}

#[async_trait]
impl Operation<FreehandSession, FreehandEffect> for CostLimitOperation {
    fn name(&self) -> &'static str {
        "cost_limit"
    }

    async fn run(
        &self,
        session: &FreehandSession,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<FreehandEffect>> {
        if !session.meta.cost_known || session.meta.cost_usd < self.max_cost_usd {
            return not_applicable();
        }
        if conversation.last().and_then(Message::error_kind)
            == Some(MessageErrorKind::ResourceExhausted)
        {
            return yielded_with([]);
        }
        let msg = emit.message(Message::assistant().with_error(
            MessageErrorKind::ResourceExhausted,
            format!(
                "Stopped: cost budget ${:.2} reached (spent ${:.2}).",
                self.max_cost_usd, session.meta.cost_usd
            ),
        ));
        yielded_with([FreehandEffect::from(msg)])
    }
}
