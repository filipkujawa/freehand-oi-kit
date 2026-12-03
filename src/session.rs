use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use oi_kit_agent::compaction::CompactionEffect;
use oi_kit_agent::events::AgentEvent;
use oi_kit_agent::inference::InferenceEffect;
use oi_kit_agent::machine::{EffectHandler, MachineSession, SessionLoader};
use oi_kit_agent::operation::{ConversationEffect, Emitter, MachineEffect};
use oi_kit_provider_types::conversation::{
    Conversation,
    message::{Message, MessageContent, MessageMetadata},
    token_usage::ProviderUsage,
};
use oi_kit_provider_types::thinking::ThinkingEffort;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{DEFAULT_PROMPT, FreehandConfig, IMAGE_PART_HINT, pricing_for};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
    pub model: String,
    pub turn: u64,
    pub started_at_unix: f64,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub last_context_tokens: u64,
    pub context_window: Option<usize>,
    pub bash_calls: u64,
    pub transcript_edits: u64,
    pub transcript_reverts: u64,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub edited_pending: bool,
}

impl SessionMeta {
    pub fn new(config: &FreehandConfig) -> Self {
        Self {
            session_id: uuid::Uuid::new_v4().simple().to_string(),
            model: config.model.clone(),
            turn: 0,
            started_at_unix: unix_now(),
            model_calls: 0,
            input_tokens: 0,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            cost_known: pricing_for(&config.model).is_some(),
            last_context_tokens: 0,
            context_window: config.context_window,
            bash_calls: 0,
            transcript_edits: 0,
            transcript_reverts: 0,
            transcript_sha: String::new(),
            saved_len: 0,
            saved_bytes: 0,
            edited_pending: false,
        }
    }

    pub fn format_status_line(&self) -> String {
        let elapsed_min = (unix_now() - self.started_at_unix).max(0.0) / 60.0;
        let window = self
            .context_window
            .map(|w| format!(" / {}", format_int(w as u64)))
            .unwrap_or_default();
        let cost = if self.cost_known {
            format!(" | ${:.2}", self.cost_usd)
        } else {
            String::new()
        };
        format!(
            "[harness] turn {} | context {}{} tokens | total in {} (cached {}) out {}{} | {:.1} min elapsed",
            self.turn,
            format_int(self.last_context_tokens),
            window,
            format_int(self.input_tokens),
            format_int(self.cached_tokens),
            format_int(self.output_tokens),
            cost,
            elapsed_min,
        )
    }

    pub fn record_usage(&mut self, usage: &ProviderUsage) {
        let inp = usage.usage.input_tokens.unwrap_or(0).max(0) as u64;
        let cached = usage.usage.cache_read_input_tokens.unwrap_or(0).max(0) as u64;
        let write = usage.usage.cache_write_input_tokens.unwrap_or(0).max(0) as u64;
        let out = usage.usage.output_tokens.unwrap_or(0).max(0) as u64;
        let total_context = inp.saturating_add(cached).saturating_add(write);

        self.turn += 1;
        self.model_calls += 1;
        self.input_tokens += total_context;
        self.cached_tokens += cached;
        self.cache_write_tokens += write;
        self.output_tokens += out;
        self.last_context_tokens = total_context;

        if let Some(rates) = pricing_for(&self.model) {
            self.cost_usd += rates.cost_usd(total_context, cached, write, out);
        } else {
            self.cost_known = false;
        }
    }
}

#[derive(Clone)]
pub struct FreehandSession {
    pub id: String,
    pub root: PathBuf,
    pub workdir: PathBuf,
    pub conversation: Conversation,
    pub meta: SessionMeta,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub thinking_effort: Option<ThinkingEffort>,
    pub bash_counter: Arc<Mutex<u64>>,
}

impl FreehandSession {
    pub fn transcript_path(&self) -> PathBuf {
        self.root.join("transcript.json")
    }

    pub fn last_good_path(&self) -> PathBuf {
        self.root.join(".state").join("transcript.last_good.json")
    }

    pub fn meta_path(&self) -> PathBuf {
        self.root.join(".state").join("meta.json")
    }

    pub fn prompt_path(&self) -> PathBuf {
        self.root.join("prompt.md")
    }

    pub fn outputs_dir(&self) -> PathBuf {
        self.root.join("log").join("outputs")
    }

    pub fn next_output_path(&self) -> PathBuf {
        let mut count = self.bash_counter.lock().unwrap();
        *count += 1;
        self.outputs_dir()
            .join(format!("t{:03}_c{}.txt", self.meta.turn, *count))
    }

    pub fn rendered_prompt(&self) -> Result<String> {
        let raw = fs::read_to_string(self.prompt_path())
            .with_context(|| format!("failed to read {}", self.prompt_path().display()))?;
        Ok(raw
            .replace(
                "{transcript_path}",
                &self.transcript_path().display().to_string(),
            )
            .replace("{image_part}", IMAGE_PART_HINT))
    }
}

impl MachineSession for FreehandSession {
    fn id(&self) -> &str {
        &self.id
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }

    fn thinking_effort(&self) -> Option<ThinkingEffort> {
        self.thinking_effort
    }

    fn reported_context_tokens(&self) -> Option<i64> {
        (self.meta.last_context_tokens > 0).then_some(self.meta.last_context_tokens as i64)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct TranscriptEnvelope {
    items: Vec<Message>,
}

pub enum FreehandEffect {
    Conversation(ConversationEffect),
    Usage(ProviderUsage),
    FlushTranscript,
    AdoptTranscriptEdit {
        conversation: Conversation,
        items_before: usize,
        items_after: usize,
        bytes_before: usize,
        bytes_after: usize,
    },
    RecordBadTranscriptEdit {
        disk_sha: String,
        note: Message,
    },
    RevertTranscript {
        conversation: Conversation,
    },
}

impl From<Message> for FreehandEffect {
    fn from(message: Message) -> Self {
        Self::Conversation(ConversationEffect::AppendMessage(message))
    }
}

impl From<ConversationEffect> for FreehandEffect {
    fn from(effect: ConversationEffect) -> Self {
        Self::Conversation(effect)
    }
}

impl InferenceEffect for FreehandEffect {
    fn record_usage(usage: ProviderUsage) -> Self {
        Self::Usage(usage)
    }
}

impl CompactionEffect for FreehandEffect {}

impl MachineEffect for FreehandEffect {
    fn ensure_message_ids(&mut self) {
        match self {
            Self::Conversation(effect) => effect.ensure_message_ids(),
            Self::AdoptTranscriptEdit { conversation, .. }
            | Self::RevertTranscript { conversation } => {
                for message in conversation.messages_mut() {
                    if message.id.is_none() {
                        message.id = Some(format!("msg_{}", uuid::Uuid::new_v4()));
                    }
                }
            }
            Self::RecordBadTranscriptEdit { note, .. } => {
                if note.id.is_none() {
                    note.id = Some(format!("msg_{}", uuid::Uuid::new_v4()));
                }
            }
            Self::Usage(_) | Self::FlushTranscript => {}
        }
    }
}

pub struct FileSessionStore {
    session: Mutex<FreehandSession>,
}

impl FileSessionStore {
    pub fn open_or_create(config: &FreehandConfig) -> Result<Self> {
        let root = &config.session_dir;
        fs::create_dir_all(root.join(".state"))?;
        fs::create_dir_all(root.join("log").join("outputs"))?;

        let prompt_path = root.join("prompt.md");
        if !prompt_path.exists() {
            fs::write(&prompt_path, DEFAULT_PROMPT)?;
        }

        let meta_path = root.join(".state").join("meta.json");
        let transcript_path = root.join("transcript.json");
        let (mut meta, conversation) = if meta_path.exists() && transcript_path.exists() {
            let meta: SessionMeta = serde_json::from_slice(&fs::read(&meta_path)?)?;
            let raw = fs::read(&transcript_path)?;
            let items = parse_transcript_bytes(&raw).or_else(|_| {
                let good = fs::read(root.join(".state").join("transcript.last_good.json"))?;
                parse_transcript_bytes(&good)
            })?;
            (meta, Conversation::new_unvalidated(items))
        } else {
            (SessionMeta::new(config), Conversation::empty())
        };

        meta.model = config.model.clone();
        meta.context_window = config.context_window;
        if pricing_for(&config.model).is_some() {
            meta.cost_known = true;
        }

        let thinking_effort = config
            .reasoning_effort
            .as_deref()
            .and_then(|s| s.parse::<ThinkingEffort>().ok());

        let mut session = FreehandSession {
            id: meta.session_id.clone(),
            root: root.clone(),
            workdir: config.workdir.clone(),
            conversation,
            meta,
            bash_timeout_s: config.bash_timeout_s,
            tool_output_max_chars: config.tool_output_max_chars,
            thinking_effort,
            bash_counter: Arc::new(Mutex::new(0)),
        };

        if !transcript_path.exists() {
            write_transcript(&mut session, true)?;
            write_meta(&session)?;
        }

        Ok(Self {
            session: Mutex::new(session),
        })
    }

    pub fn session_id(&self) -> String {
        self.session.lock().unwrap().id.clone()
    }

    pub fn snapshot(&self) -> FreehandSession {
        self.session.lock().unwrap().clone()
    }

    pub fn push_user_message(&self, message: Message) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        session
            .conversation
            .push(message.with_generated_id_if_missing());
        // Preserve any external edit the user made to transcript.json before submitting.
        if disk_transcript_sha(&session.transcript_path()).as_deref()
            == Some(session.meta.transcript_sha.as_str())
            || session.meta.transcript_sha.is_empty()
        {
            let good = !session.meta.edited_pending;
            write_transcript(&mut session, good)?;
        }
        write_meta(&session)?;
        Ok(())
    }

    pub fn flush_turn_end(&self, append_status_line: bool) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        let last_is_ok_assistant = session.conversation.last().is_some_and(|msg| {
            msg.role == rmcp::model::Role::Assistant && msg.error_kind().is_none()
        });
        if append_status_line && last_is_ok_assistant {
            let mut note = Message::user()
                .with_text(session.meta.format_status_line())
                .agent_only()
                .with_generated_id_if_missing();
            note.metadata
                .set_operation_note("meter", "stamped", serde_json::json!(true));
            session.conversation.push(note);
        }
        let good = !session.meta.edited_pending;
        write_transcript(&mut session, good)?;
        write_meta(&session)?;
        Ok(())
    }

    pub fn reset_conversation(&self) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        session.conversation = Conversation::empty();
        session.meta.edited_pending = false;
        write_transcript(&mut session, true)?;
        write_meta(&session)?;
        Ok(())
    }
}

#[async_trait]
impl SessionLoader<FreehandSession> for FileSessionStore {
    async fn load(&self, id: &str) -> Result<FreehandSession> {
        let session = self.session.lock().unwrap();
        if session.id != id {
            return Err(anyhow!("unknown session: {id}"));
        }
        Ok(session.clone())
    }
}

#[async_trait]
impl EffectHandler<FreehandSession, FreehandEffect> for FileSessionStore {
    async fn apply_effects(
        &self,
        _session: &FreehandSession,
        effects: &mut [FreehandEffect],
        emit: &Emitter,
    ) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        let mut usage_events = Vec::new();
        let mut flush = false;
        let mut replaced_by_compaction = false;

        for effect in effects {
            match effect {
                FreehandEffect::Usage(usage) => {
                    session.meta.record_usage(usage);
                    usage_events.push(AgentEvent::Usage(usage.clone()));
                }
                FreehandEffect::Conversation(conv_effect) => {
                    if let ConversationEffect::AppendMessage(msg) = conv_effect
                        && msg.role == rmcp::model::Role::Assistant
                        && msg.error_kind().is_none()
                    {
                        // The API accepted the conversation we sent.
                        session.meta.edited_pending = false;
                    }
                    if matches!(conv_effect, ConversationEffect::ReplaceConversation(_)) {
                        replaced_by_compaction = true;
                    }
                    apply_conversation_effect(&mut session.conversation, conv_effect)?;
                }
                FreehandEffect::FlushTranscript => {
                    flush = true;
                }
                FreehandEffect::AdoptTranscriptEdit { conversation, .. } => {
                    // Snapshot the last accepted conversation before replacing it so an API 400 can revert.
                    if !session.meta.edited_pending {
                        write_last_good(&session.last_good_path(), &session.conversation)?;
                    }
                    session.conversation = conversation.clone();
                    session.meta.edited_pending = true;
                    session.meta.transcript_edits += 1;
                    write_transcript(&mut session, false)?;
                }
                FreehandEffect::RecordBadTranscriptEdit { disk_sha, note } => {
                    session.meta.transcript_sha = disk_sha.clone();
                    session.conversation.push(note.clone());
                }
                FreehandEffect::RevertTranscript { conversation } => {
                    session.conversation = conversation.clone();
                    session.meta.edited_pending = false;
                    session.meta.transcript_reverts += 1;
                    write_transcript(&mut session, true)?;
                }
            }
        }

        if replaced_by_compaction || flush {
            let good = !session.meta.edited_pending;
            write_transcript(&mut session, good)?;
        }
        write_meta(&session)?;
        drop(session);

        for event in usage_events {
            emit.emit(event);
        }
        Ok(())
    }
}

pub fn disk_transcript_sha(path: &Path) -> Option<String> {
    fs::read(path).ok().map(|bytes| sha256_hex(&bytes))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

pub fn parse_transcript_bytes(raw: &[u8]) -> Result<Vec<Message>> {
    let value: serde_json::Value =
        serde_json::from_slice(raw).context("transcript.json is not valid JSON")?;
    let items = match value {
        serde_json::Value::Object(mut obj) => obj
            .remove("items")
            .ok_or_else(|| anyhow!(r#"expected {{"items": [...]}} or [...]"#))?,
        serde_json::Value::Array(arr) => serde_json::Value::Array(arr),
        _ => return Err(anyhow!(r#"expected {{"items": [...]}} or [...]"#)),
    };
    let arr = items
        .as_array()
        .ok_or_else(|| anyhow!("transcript items must be a JSON array"))?;

    let now_ts = chrono::Utc::now().timestamp();
    let default_meta = serde_json::to_value(MessageMetadata::default())?;
    let mut normalized = Vec::with_capacity(arr.len());
    for item in arr {
        let mut obj = item
            .as_object()
            .ok_or_else(|| anyhow!("each transcript item must be a JSON object"))?
            .clone();
        obj.entry("created")
            .or_insert_with(|| serde_json::json!(now_ts));
        obj.entry("metadata")
            .or_insert_with(|| default_meta.clone());
        let msg: Message = serde_json::from_value(serde_json::Value::Object(obj))
            .context("invalid message item in transcript.json")?;
        normalized.push(msg);
    }
    Ok(normalized)
}

pub fn load_last_good(path: &Path) -> Result<Vec<Message>> {
    let raw = fs::read(path).with_context(|| format!("missing {}", path.display()))?;
    parse_transcript_bytes(&raw)
}

fn write_transcript(session: &mut FreehandSession, update_last_good: bool) -> Result<()> {
    let envelope = TranscriptEnvelope {
        items: session.conversation.messages().clone(),
    };
    let raw = serialize_pretty(&envelope)?;
    atomic_write(&session.transcript_path(), &raw)?;
    session.meta.transcript_sha = sha256_hex(&raw);
    session.meta.saved_len = session.conversation.len();
    session.meta.saved_bytes = raw.len();
    if update_last_good {
        atomic_write(&session.last_good_path(), &raw)?;
    }
    Ok(())
}

fn write_last_good(path: &Path, conversation: &Conversation) -> Result<()> {
    let envelope = TranscriptEnvelope {
        items: conversation.messages().clone(),
    };
    let raw = serialize_pretty(&envelope)?;
    atomic_write(path, &raw)
}

fn write_meta(session: &FreehandSession) -> Result<()> {
    let raw = serialize_pretty(&session.meta)?;
    atomic_write(&session.meta_path(), &raw)
}

fn serialize_pretty<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut raw = serde_json::to_vec_pretty(value)?;
    raw.push(b'\n');
    Ok(raw)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn apply_conversation_effect(
    conversation: &mut Conversation,
    effect: &ConversationEffect,
) -> Result<()> {
    match effect {
        ConversationEffect::AppendMessage(message) => conversation.push(message.clone()),
        ConversationEffect::ReplaceConversation(replacement) => *conversation = replacement.clone(),
        ConversationEffect::PatchToolRequestMeta {
            tool_call_id,
            patch,
        } => {
            let request = conversation
                .messages_mut()
                .iter_mut()
                .rev()
                .flat_map(|m| m.content.iter_mut().rev())
                .find_map(|c| match c {
                    MessageContent::ToolRequest(r) if r.id == *tool_call_id => Some(r),
                    _ => None,
                })
                .context("tool request to patch was not found")?;
            let meta = request
                .tool_meta
                .get_or_insert_with(|| serde_json::json!({}));
            meta.as_object_mut()
                .context("tool metadata must be an object")?
                .extend(
                    patch
                        .as_object()
                        .context("tool metadata patch must be an object")?
                        .clone(),
                );
        }
        ConversationEffect::SetMessageOperationNote {
            message_id,
            operation,
            key,
            value,
        } => {
            let msg = conversation
                .messages_mut()
                .iter_mut()
                .rev()
                .find(|m| m.id.as_ref() == Some(message_id))
                .context("message to annotate was not found")?;
            msg.metadata
                .set_operation_note(operation, key, value.clone());
        }
        ConversationEffect::SetMessageVisibility {
            message_id,
            user_visible,
            agent_visible,
        } => {
            let msg = conversation
                .messages_mut()
                .iter_mut()
                .rev()
                .find(|m| m.id.as_ref() == Some(message_id))
                .context("message to update was not found")?;
            msg.metadata.user_visible = *user_visible;
            msg.metadata.agent_visible = *agent_visible;
        }
    }
    Ok(())
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn format_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
