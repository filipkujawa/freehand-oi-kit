use std::sync::Arc;

use anyhow::Result;
use oi_kit_agent::bang_command::BangCommandOperation;
use oi_kit_agent::compaction::CompactionOperation;
use oi_kit_agent::empty_response::EmptyResponseOperation;
use oi_kit_agent::events::AgentEvent;
use oi_kit_agent::exit_on_error::ExitOnErrorOperation;
use oi_kit_agent::inference::InferenceRunner;
use oi_kit_agent::machine::{StateMachine, Step};
use oi_kit_agent::max_turns::MaxTurnsOperation;
use oi_kit_agent::operation::{Emitter, Operation};
use oi_kit_agent::slash_command::SlashCommandOperation;
use oi_kit_agent::steer::{SteerOperation, SteerQueue};
use oi_kit_agent::tool::ToolOperation;
use oi_kit_agent::unhandled_tool_calls::UnhandledToolCallsOperation;
use oi_kit_context_management::ProviderModel;
use oi_kit_provider_types::base::Provider;
use oi_kit_provider_types::conversation::message::Message;
use oi_kit_provider_types::model::ModelConfig;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::bash::BashToolProvider;
use crate::config::FreehandConfig;
use crate::ops::{
    ContinueOnIncompleteOperation, CostLimitOperation, FreehandPromptPreparer, MeterOperation,
    TranscriptRevertOperation, TranscriptSyncOperation,
};
use crate::providers::{CharTokenEstimator, build_model_config, build_provider};
use crate::session::{FileSessionStore, FreehandEffect, FreehandSession};

const DEFAULT_COMPACTION_CONTEXT_LIMIT: usize = 200_000;

pub struct FreehandHarness {
    pub config: FreehandConfig,
    pub store: Arc<FileSessionStore>,
    pub provider: Arc<dyn Provider>,
    pub model_config: ModelConfig,
    pub steer_queue: SteerQueue,
}

impl FreehandHarness {
    pub fn open(config: FreehandConfig) -> Result<Self> {
        let store = Arc::new(FileSessionStore::open_or_create(&config)?);
        let provider = build_provider(&config, store.session_id())?;
        let model_config = build_model_config(&config);
        Ok(Self::with_provider(config, store, provider, model_config))
    }

    pub fn with_provider(
        config: FreehandConfig,
        store: Arc<FileSessionStore>,
        provider: Arc<dyn Provider>,
        model_config: ModelConfig,
    ) -> Self {
        Self {
            config,
            store,
            provider,
            model_config,
            steer_queue: SteerQueue::default(),
        }
    }

    pub fn build_machine(
        &self,
        cancel: CancellationToken,
    ) -> StateMachine<'_, FreehandSession, FreehandEffect> {
        let meter = Arc::new(MeterOperation::new(self.config.status_line));
        let mut command_sources: Vec<Arc<dyn Operation<FreehandSession, FreehandEffect>>> =
            vec![meter.clone()];

        let compaction = self.config.auto_compact.then(|| {
            let model = Arc::new(ProviderModel::new(
                self.provider.clone(),
                self.model_config.clone(),
            ));
            let context_limit = self
                .config
                .context_window
                .unwrap_or(DEFAULT_COMPACTION_CONTEXT_LIMIT);
            let op = Arc::new(
                CompactionOperation::new(
                    model,
                    Arc::new(CharTokenEstimator),
                    context_limit,
                    self.config.compact_threshold,
                )
                .with_compact_command(),
            );
            command_sources.push(op.clone());
            op
        });

        let tools = Arc::new(ToolOperation::new().with_provider(Arc::new(BashToolProvider)));
        let inference = Arc::new(
            InferenceRunner::new(self.provider.clone(), self.model_config.clone())
                .with_request_preparer(Arc::new(FreehandPromptPreparer)),
        );

        let mut steps: Vec<Step<'_, FreehandSession, FreehandEffect>> = Vec::new();
        steps.push(Step::Operation(Arc::new(SlashCommandOperation::new(
            command_sources,
        ))));
        steps.push(Step::Operation(Arc::new(BangCommandOperation::new(
            "bash", "command",
        ))));
        steps.push(Step::Operation(Arc::new(TranscriptSyncOperation)));
        if let Some(compaction) = compaction {
            steps.push(Step::Operation(compaction));
        }
        steps.push(Step::Operation(Arc::new(TranscriptRevertOperation)));
        steps.push(Step::Operation(Arc::new(ExitOnErrorOperation)));
        steps.push(Step::Operation(Arc::new(EmptyResponseOperation)));
        steps.push(Step::Operation(Arc::new(ContinueOnIncompleteOperation)));
        if let Some(max_cost_usd) = self.config.max_cost_usd {
            steps.push(Step::Operation(Arc::new(CostLimitOperation::new(
                max_cost_usd,
            ))));
        }
        steps.push(Step::Operation(tools));
        steps.push(Step::Operation(Arc::new(UnhandledToolCallsOperation)));
        steps.push(Step::Operation(meter));
        steps.push(Step::Operation(Arc::new(MaxTurnsOperation::new(
            self.config.max_turns,
        ))));
        steps.push(Step::Operation(Arc::new(SteerOperation::new(
            self.steer_queue.clone(),
        ))));
        steps.push(Step::Inference(inference));

        StateMachine::new(steps, cancel)
    }

    pub async fn submit(
        &self,
        prompt: impl Into<String>,
        tx: mpsc::UnboundedSender<AgentEvent>,
        cancel: CancellationToken,
    ) -> Result<FreehandSession> {
        self.store
            .push_user_message(Message::user().with_text(prompt.into()))?;
        let machine = self.build_machine(cancel.clone());
        let emit = Emitter::new(tx, cancel);
        let session_id = self.store.session_id();
        machine.run(self.store.as_ref(), &session_id, &emit).await?;
        self.store.flush_turn_end(self.config.status_line)?;
        Ok(self.store.snapshot())
    }
}
