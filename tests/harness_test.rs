use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::stream;
use oi_kit_provider_types::base::{MessageStream, Provider};
use oi_kit_provider_types::conversation::{
    message::{Message, MessageContent},
    token_usage::{ProviderUsage, Usage},
};
use oi_kit_provider_types::errors::ProviderError;
use oi_kit_provider_types::model::ModelConfig;
use rmcp::model::{CallToolRequestParams, Role, Tool};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use freehand_oi_kit::{FileSessionStore, FreehandConfig, FreehandHarness};

#[derive(Clone)]
struct CapturedRequest {
    system: String,
    messages: Vec<Message>,
    tool_names: Vec<String>,
}

enum ScriptedReply {
    Ok(Box<Message>, Usage),
    Err(ProviderError),
}

impl ScriptedReply {
    fn ok(msg: Message, usage: Usage) -> Self {
        Self::Ok(Box::new(msg), usage)
    }
}

struct MockProvider {
    replies: Mutex<VecDeque<ScriptedReply>>,
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
}

impl MockProvider {
    fn new(replies: Vec<ScriptedReply>) -> (Arc<Self>, Arc<Mutex<Vec<CapturedRequest>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(Self {
            replies: Mutex::new(VecDeque::from(replies)),
            captured: captured.clone(),
        });
        (provider, captured)
    }
}

#[async_trait]
impl Provider for MockProvider {
    fn get_name(&self) -> &str {
        "mock"
    }

    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        self.captured.lock().unwrap().push(CapturedRequest {
            system: system.to_string(),
            messages: messages.to_vec(),
            tool_names: tools.iter().map(|t| t.name.to_string()).collect(),
        });

        let next = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("mock provider ran out of scripted replies");

        match next {
            ScriptedReply::Ok(msg, usage) => {
                let p_usage = ProviderUsage::new(model_config.model_name.clone(), usage);
                Ok(Box::pin(stream::iter(vec![Ok((
                    Some(*msg),
                    Some(p_usage),
                ))])))
            }
            ScriptedReply::Err(err) => Err(err),
        }
    }
}

fn bash_call(id: &str, command: &str, timeout_s: Option<u64>) -> Message {
    let mut args = serde_json::Map::new();
    args.insert("command".to_string(), json!(command));
    args.insert("description".to_string(), json!("run test command"));
    if let Some(t) = timeout_s {
        args.insert("timeout_s".to_string(), json!(t));
    }
    Message::assistant().with_tool_request(
        id,
        Ok(CallToolRequestParams::new("bash").with_arguments(args)),
    )
}

fn sample_usage(input: i64, cached: i64, output: i64) -> Usage {
    Usage {
        input_tokens: Some(input),
        output_tokens: Some(output),
        total_tokens: Some(input + cached + output),
        cache_read_input_tokens: Some(cached),
        cache_write_input_tokens: None,
    }
}

fn make_harness(
    tmp: &TempDir,
    provider: Arc<dyn Provider>,
    tweak: impl FnOnce(&mut FreehandConfig),
) -> FreehandHarness {
    let mut cfg = FreehandConfig {
        provider: "mock".to_string(),
        model: "gpt-6-astra".to_string(),
        workdir: tmp.path().join("work"),
        session_dir: tmp.path().join("session"),
        context_window: Some(200_000),
        ..Default::default()
    };
    tweak(&mut cfg);
    let store = Arc::new(FileSessionStore::open_or_create(&cfg).unwrap());
    let mc = ModelConfig::new(&cfg.model);
    FreehandHarness::with_provider(cfg, store, provider, mc)
}

#[tokio::test]
async fn minimal_prompt_single_bash_tool_and_meter() {
    let tmp = TempDir::new().unwrap();
    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(
            bash_call("c1", "echo hello-freehand", None),
            sample_usage(1000, 0, 50),
        ),
        ScriptedReply::ok(
            Message::assistant().with_text("Done: hello-freehand"),
            sample_usage(200, 1000, 40),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    let session = harness
        .submit("Say hello via bash", tx, CancellationToken::new())
        .await
        .unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].tool_names, vec!["bash"]);
    assert!(reqs[0].system.contains("Tool: bash."));
    assert!(
        reqs[0]
            .system
            .contains(&session.transcript_path().display().to_string())
    );

    let second_text: String = reqs[1]
        .messages
        .iter()
        .map(|m| m.as_concat_text())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(second_text.contains("[harness] turn 1 | context 1,000 / 200,000 tokens"));

    assert_eq!(session.meta.turn, 2);
    assert_eq!(session.meta.cached_tokens, 1000);
    assert!(session.meta.cost_usd > 0.0);
}

#[tokio::test]
async fn bash_timeout_and_middle_truncation() {
    let tmp = TempDir::new().unwrap();
    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(
            bash_call("c1", "sleep 5", Some(1)),
            sample_usage(500, 0, 20),
        ),
        ScriptedReply::ok(
            bash_call("c2", "python3 -c 'print(\"A\" * 500)'", None),
            sample_usage(600, 0, 20),
        ),
        ScriptedReply::ok(
            Message::assistant().with_text("Finished"),
            sample_usage(700, 0, 20),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |cfg| {
        cfg.tool_output_max_chars = 100;
    });
    let (tx, _rx) = mpsc::unbounded_channel();

    harness
        .submit("Test timeout and truncation", tx, CancellationToken::new())
        .await
        .unwrap();

    let reqs = captured.lock().unwrap();
    let tool1 = reqs[1]
        .messages
        .iter()
        .find_map(|m| {
            m.content.iter().find_map(|c| match c {
                MessageContent::ToolResponse(r) if r.id == "c1" => {
                    Some(format!("{:?}", r.tool_result))
                }
                _ => None,
            })
        })
        .unwrap();
    assert!(tool1.contains("[killed after 1s timeout]"), "got: {tool1}");

    let tool2 = reqs[2]
        .messages
        .iter()
        .find_map(|m| {
            m.content.iter().find_map(|c| match c {
                MessageContent::ToolResponse(r) if r.id == "c2" => {
                    Some(format!("{:?}", r.tool_result))
                }
                _ => None,
            })
        })
        .unwrap();
    assert!(
        tool2.contains("chars truncated; full output:"),
        "got: {tool2}"
    );
}

#[tokio::test]
async fn model_edits_own_transcript_mid_turn_and_keeps_tail() {
    let tmp = TempDir::new().unwrap();
    let prune_cmd = r#"python3 -c '
import json, os
p = os.path.join(os.environ["FREEHAND_SESSION"], "transcript.json")
data = json.load(open(p))
# Keep only the original task message and drop the noisy earlier turn
data["items"] = data["items"][:1]
json.dump(data, open(p, "w"), indent=2)
print("pruned")
'"#;

    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(
            bash_call("c1", "echo NOISY_MARKER_12345", None),
            sample_usage(1000, 0, 30),
        ),
        ScriptedReply::ok(bash_call("c2", prune_cmd, None), sample_usage(2000, 0, 30)),
        ScriptedReply::ok(
            Message::assistant().with_text("Pruned context cleanly"),
            sample_usage(500, 0, 20),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    let session = harness
        .submit("Do noisy work then prune", tx, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(session.meta.transcript_edits, 1);
    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 3);

    let turn3_json = serde_json::to_string(&reqs[2].messages).unwrap();
    assert!(!turn3_json.contains("NOISY_MARKER_12345"));
    assert!(turn3_json.contains("pruned"));
    assert!(turn3_json.contains("loaded your edited transcript.json"));
}

#[tokio::test]
async fn model_adds_image_block_to_transcript_to_view_it() {
    let tmp = TempDir::new().unwrap();
    let add_img_cmd = r#"python3 -c '
import json, os
p = os.path.join(os.environ["FREEHAND_SESSION"], "transcript.json")
data = json.load(open(p))
data["items"].append({
    "role": "user",
    "content": [{"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}]
})
json.dump(data, open(p, "w"), indent=2)
'"#;

    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(bash_call("c1", add_img_cmd, None), sample_usage(500, 0, 20)),
        ScriptedReply::ok(
            Message::assistant().with_text("I see the PNG image"),
            sample_usage(1500, 0, 20),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    harness
        .submit("Inspect an image", tx, CancellationToken::new())
        .await
        .unwrap();

    let reqs = captured.lock().unwrap();
    let saw_image = reqs[1].messages.iter().any(|m| {
        m.content.iter().any(|c| match c {
            MessageContent::Image(img) => {
                img.mime_type == "image/png" && img.data == "iVBORw0KGgo="
            }
            _ => false,
        })
    });
    assert!(saw_image, "expected image block in turn 2 request");
}

#[tokio::test]
async fn reverts_to_last_good_when_api_rejects_edited_transcript() {
    let tmp = TempDir::new().unwrap();
    let bad_edit_cmd = r#"python3 -c '
import json, os
p = os.path.join(os.environ["FREEHAND_SESSION"], "transcript.json")
json.dump({"items": [{"role": "user", "content": [{"type": "text", "text": "BROKEN_EDIT"}]}]}, open(p, "w"))
'"#;

    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(
            bash_call("c1", bad_edit_cmd, None),
            sample_usage(500, 0, 20),
        ),
        ScriptedReply::Err(ProviderError::RequestFailed(
            "HTTP 400: invalid transcript".to_string(),
        )),
        ScriptedReply::ok(
            Message::assistant().with_text("Recovered after revert"),
            sample_usage(600, 0, 20),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    let session = harness
        .submit("Try a broken edit", tx, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(session.meta.transcript_edits, 1);
    assert_eq!(session.meta.transcript_reverts, 1);
    assert!(!session.meta.edited_pending);

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert!(
        reqs[1]
            .messages
            .iter()
            .any(|m| m.role == Role::User && m.as_concat_text() == "BROKEN_EDIT")
    );
    assert!(
        !reqs[2]
            .messages
            .iter()
            .any(|m| m.role == Role::User && m.as_concat_text() == "BROKEN_EDIT")
    );
    assert!(
        reqs[2]
            .messages
            .iter()
            .any(|m| m.role == Role::User && m.as_concat_text() == "Try a broken edit")
    );
    let recovered_json = serde_json::to_string(&reqs[2].messages).unwrap();
    assert!(recovered_json.contains("the API rejected your edited transcript"));
    assert!(recovered_json.contains("HTTP 400: invalid transcript"));
}

#[tokio::test]
async fn invalid_json_transcript_edit_does_not_crash() {
    let tmp = TempDir::new().unwrap();
    let corrupt_cmd = r#"printf '{not valid json' > "$FREEHAND_SESSION/transcript.json""#;

    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(bash_call("c1", corrupt_cmd, None), sample_usage(500, 0, 20)),
        ScriptedReply::ok(
            Message::assistant().with_text("Handled parse failure"),
            sample_usage(550, 0, 20),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    let session = harness
        .submit("Corrupt transcript", tx, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(session.meta.transcript_edits, 0);
    let reqs = captured.lock().unwrap();
    let turn2_json = serde_json::to_string(&reqs[1].messages).unwrap();
    assert!(turn2_json.contains("transcript.json was edited but could not be loaded"));
}

#[tokio::test]
async fn continues_when_output_token_limit_reached() {
    let tmp = TempDir::new().unwrap();
    let mut partial = Message::assistant().with_text("Part 1...");
    partial.metadata.output_token_limit_reached = true;

    let (provider, captured) = MockProvider::new(vec![
        ScriptedReply::ok(partial, sample_usage(500, 0, 4096)),
        ScriptedReply::ok(
            Message::assistant().with_text("Part 2 complete."),
            sample_usage(900, 0, 100),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |_| {});
    let (tx, _rx) = mpsc::unbounded_channel();

    harness
        .submit("Write something long", tx, CancellationToken::new())
        .await
        .unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let turn2_json = serde_json::to_string(&reqs[1].messages).unwrap();
    assert!(turn2_json.contains("cut off by the output token limit"));
}

#[tokio::test]
async fn bang_and_slash_commands_bypass_model() {
    let tmp = TempDir::new().unwrap();
    let (provider, captured) = MockProvider::new(vec![]);
    let harness = make_harness(&tmp, provider, |_| {});

    let (tx1, _rx1) = mpsc::unbounded_channel();
    let session = harness
        .submit("!echo bang-direct-output", tx1, CancellationToken::new())
        .await
        .unwrap();
    let conv_json = serde_json::to_string(session.conversation.messages()).unwrap();
    assert!(conv_json.contains("bang-direct-output"));

    let (tx2, _rx2) = mpsc::unbounded_channel();
    let session = harness
        .submit("/status", tx2, CancellationToken::new())
        .await
        .unwrap();
    let conv_json = serde_json::to_string(session.conversation.messages()).unwrap();
    assert!(conv_json.contains("transcript:"));

    assert_eq!(captured.lock().unwrap().len(), 0);
}

#[tokio::test]
async fn stops_at_max_cost_usd() {
    let tmp = TempDir::new().unwrap();
    let (provider, captured) = MockProvider::new(vec![
        // 100k input tokens on gpt-6-astra ($10/M) = $1.00 > $0.50 cap
        ScriptedReply::ok(
            bash_call("c1", "echo expensive", None),
            sample_usage(100_000, 0, 1000),
        ),
    ]);
    let harness = make_harness(&tmp, provider, |cfg| {
        cfg.max_cost_usd = Some(0.50);
    });
    let (tx, _rx) = mpsc::unbounded_channel();

    let session = harness
        .submit("Spend over budget", tx, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(captured.lock().unwrap().len(), 1);
    let last_err = session
        .conversation
        .last()
        .unwrap()
        .error()
        .expect("expected ResourceExhausted error message");
    assert!(
        last_err.message.contains("cost budget"),
        "got: {}",
        last_err.message
    );
}
