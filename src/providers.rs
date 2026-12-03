use std::sync::Arc;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use oi_kit_context_management::TokenEstimator;
use oi_kit_provider_types::base::Provider;
use oi_kit_provider_types::conversation::message::Message;
use oi_kit_provider_types::model::ModelConfig;
use oi_kit_providers::anthropic::{ANTHROPIC_API_VERSION, AnthropicProviderBuilder};
use oi_kit_providers::api_client::{ApiClient, AuthMethod};
use oi_kit_providers::databricks::DatabricksProvider;
use oi_kit_providers::databricks_auth::DatabricksAuth;
use oi_kit_providers::formats::anthropic::AnthropicFormatOptions;
use oi_kit_providers::google::GoogleProvider;
use oi_kit_providers::openai::{
    OPEN_AI_DEFAULT_BASE_PATH, OPEN_AI_VERSIONLESS_BASE_PATH, OpenAiProviderBuilder,
    parse_openai_base_url,
};

use crate::config::FreehandConfig;

pub fn build_provider(config: &FreehandConfig, session_id: String) -> Result<Arc<dyn Provider>> {
    match config.provider.to_ascii_lowercase().as_str() {
        "openai" | "openai-responses" | "openai-chat" | "openai-compatible" => {
            let env_var = config.api_key_env.as_deref().unwrap_or("OPENAI_API_KEY");
            let key = std::env::var(env_var).unwrap_or_default();
            let raw_base = config
                .api_base
                .as_deref()
                .unwrap_or("https://api.openai.com");
            let (mut host, query_params, has_v1) = parse_openai_base_url(raw_base)?;
            let is_direct_openai = is_direct_openai_host(raw_base);
            let provider_kind = config.provider.to_ascii_lowercase();
            let base_path = match provider_kind.as_str() {
                "openai-chat" => {
                    // Fold /v1 into host so the versionless base_path forces Chat Completions
                    // instead of deferring to model-based Responses API routing.
                    if has_v1 {
                        host = format!("{host}/v1");
                    }
                    OPEN_AI_VERSIONLESS_BASE_PATH.to_string()
                }
                "openai-responses" => {
                    if has_v1 {
                        "v1/responses".to_string()
                    } else {
                        "responses".to_string()
                    }
                }
                _ if has_v1 => OPEN_AI_DEFAULT_BASE_PATH.to_string(),
                _ => OPEN_AI_VERSIONLESS_BASE_PATH.to_string(),
            };

            let auth = if key.is_empty() {
                AuthMethod::NoAuth
            } else {
                AuthMethod::BearerToken(key)
            };
            let mut api_client = ApiClient::new_with_tls(host, auth, Some(Default::default()))?;
            if !query_params.is_empty() {
                api_client = api_client.with_query(query_params);
            }
            let sid = session_id;
            let native_openai = is_direct_openai && provider_kind != "openai-chat";
            let provider = OpenAiProviderBuilder::new(api_client)
                .base_path(base_path)
                .native_openai(native_openai)
                .preserve_thinking_context(!native_openai)
                .session_id_provider(Arc::new(move || Some(sid.clone())))
                .build();
            Ok(Arc::new(provider))
        }
        "anthropic" => {
            let env_var = config.api_key_env.as_deref().unwrap_or("ANTHROPIC_API_KEY");
            let key = std::env::var(env_var)
                .map_err(|_| anyhow!("missing Anthropic API key in ${env_var}"))?;
            let host = config
                .api_base
                .clone()
                .unwrap_or_else(|| "https://api.anthropic.com".to_string());
            let api_client = ApiClient::new_with_tls(
                host,
                AuthMethod::ApiKey {
                    header_name: "x-api-key".to_string(),
                    key,
                },
                Some(Default::default()),
            )?
            .with_header("anthropic-version", ANTHROPIC_API_VERSION)?;
            let provider = AnthropicProviderBuilder::new(api_client)
                .format_options(AnthropicFormatOptions::native())
                .build();
            Ok(Arc::new(provider))
        }
        "google" | "gemini" => {
            let env_var = config.api_key_env.as_deref().unwrap_or("GOOGLE_API_KEY");
            let key = std::env::var(env_var)
                .map_err(|_| anyhow!("missing Google API key in ${env_var}"))?;
            let host = config
                .api_base
                .clone()
                .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());
            let provider = GoogleProvider::new(host, key, Some(Default::default()), None, None)?;
            Ok(Arc::new(provider))
        }
        "databricks" => {
            let host = config
                .api_base
                .clone()
                .or_else(|| std::env::var("DATABRICKS_HOST").ok())
                .ok_or_else(|| anyhow!("missing DATABRICKS_HOST or --api-base"))?;
            let env_var = config.api_key_env.as_deref().unwrap_or("DATABRICKS_TOKEN");
            let token = std::env::var(env_var)
                .map_err(|_| anyhow!("missing Databricks token in ${env_var}"))?;
            let retry_config = DatabricksProvider::load_retry_config(|k| std::env::var(k).ok());
            let provider = DatabricksProvider::new(
                host,
                DatabricksAuth::token(token),
                retry_config,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )?;
            Ok(Arc::new(provider))
        }
        other => Err(anyhow!(
            "unsupported provider '{other}' (expected: openai, openai-chat, anthropic, google, databricks)"
        )),
    }
}

pub fn build_model_config(config: &FreehandConfig) -> ModelConfig {
    let mut mc = ModelConfig::new(&config.model);
    if let Some(max_tokens) = config.max_tokens {
        mc = mc.with_max_tokens(Some(max_tokens));
    }
    if let Some(limit) = config.context_window {
        mc = mc.with_context_limit(Some(limit));
    }
    mc
}

fn is_direct_openai_host(raw_url: &str) -> bool {
    let host = raw_url
        .split("://")
        .nth(1)
        .unwrap_or(raw_url)
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    host == "api.openai.com" || host.ends_with(".api.openai.com")
}

pub struct CharTokenEstimator;

#[async_trait]
impl TokenEstimator for CharTokenEstimator {
    async fn count_chat_tokens(&self, system: &str, messages: &[Message]) -> usize {
        let mut chars = system.len();
        for msg in messages {
            chars += serde_json::to_string(msg).map(|s| s.len()).unwrap_or(0);
        }
        chars / 4
    }

    async fn count_text_tokens(&self, text: &str) -> usize {
        text.len() / 4
    }
}
