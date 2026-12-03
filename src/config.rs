use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub const DEFAULT_PROMPT: &str = "\
You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage. We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.

Tool: bash.

Your editable context is stored in {transcript_path}. The framework writes it after every turn. You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what gets sent next. Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work. To view an image, add {image_part} to a user message in {transcript_path}; you will see it on the next turn.

After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where.
";

pub const IMAGE_PART_HINT: &str =
    r#"{"type": "image", "data": "<base64>", "mimeType": "image/png"}"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreehandConfig {
    pub provider: String,
    pub model: String,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub workdir: PathBuf,
    pub session_dir: PathBuf,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub status_line: bool,
    pub max_turns: u32,
    pub max_cost_usd: Option<f64>,
    pub context_window: Option<usize>,
    pub auto_compact: bool,
    pub compact_threshold: f64,
    pub reasoning_effort: Option<String>,
    pub max_tokens: Option<i32>,
}

impl Default for FreehandConfig {
    fn default() -> Self {
        Self {
            provider: "openai".to_string(),
            model: "gpt-6-astra".to_string(),
            api_base: None,
            api_key_env: None,
            workdir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            session_dir: PathBuf::from(".freehand-session"),
            bash_timeout_s: 120,
            tool_output_max_chars: 40_000,
            status_line: true,
            max_turns: 1000,
            max_cost_usd: None,
            context_window: None,
            auto_compact: false,
            compact_threshold: 0.85,
            reasoning_effort: Some("high".to_string()),
            max_tokens: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TokenRates {
    pub input: f64,
    pub cached_input: f64,
    pub cache_write: f64,
    pub output: f64,
    pub long_above: Option<u64>,
    pub long: Option<(f64, f64, f64, f64)>,
}

impl TokenRates {
    const fn per_million(input: f64, cached_input: f64, cache_write: f64, output: f64) -> Self {
        Self {
            input: input / 1e6,
            cached_input: cached_input / 1e6,
            cache_write: cache_write / 1e6,
            output: output / 1e6,
            long_above: None,
            long: None,
        }
    }

    const fn with_long(
        mut self,
        above: u64,
        input: f64,
        cached: f64,
        write: f64,
        output: f64,
    ) -> Self {
        self.long_above = Some(above);
        self.long = Some((input / 1e6, cached / 1e6, write / 1e6, output / 1e6));
        self
    }

    pub fn cost_usd(
        self,
        input_tokens: u64,
        cached_tokens: u64,
        cache_write_tokens: u64,
        output_tokens: u64,
    ) -> f64 {
        let (inp_r, cached_r, write_r, out_r) = match (self.long_above, self.long) {
            (Some(above), Some(long)) if input_tokens > above => long,
            _ => (self.input, self.cached_input, self.cache_write, self.output),
        };
        let plain = input_tokens.saturating_sub(cached_tokens + cache_write_tokens);
        plain as f64 * inp_r
            + cached_tokens as f64 * cached_r
            + cache_write_tokens as f64 * write_r
            + output_tokens as f64 * out_r
    }
}

pub fn normalize_model_name(model: &str) -> String {
    let name = model.split('@').next().unwrap_or(model);
    let slug = name.rsplit('/').next().unwrap_or(name);
    let slug = slug.split(':').next().unwrap_or(slug);
    let low = slug.to_ascii_lowercase();
    for fam in [
        "claude-",
        "gemini-",
        "deepseek-",
        "kimi-",
        "qwen",
        "glm-",
        "gpt-",
    ] {
        if let Some(pos) = low.find(fam) {
            return low[pos..].to_string();
        }
    }
    low
}

pub fn pricing_for(model: &str) -> Option<TokenRates> {
    let m = normalize_model_name(model);
    match m.as_str() {
        "gpt-6.2-astra" => Some(
            TokenRates::per_million(8.0, 0.40, 10.0, 40.0)
                .with_long(272_000, 16.0, 0.80, 20.0, 60.0),
        ),
        "gpt-6.2-sol" | "gpt-6.1-sol" => Some(
            TokenRates::per_million(2.0, 0.10, 2.50, 10.0).with_long(272_000, 4.0, 0.20, 5.0, 15.0),
        ),
        "gpt-6.1-terra" => Some(
            TokenRates::per_million(1.0, 0.05, 1.25, 5.0).with_long(272_000, 2.0, 0.10, 2.50, 7.50),
        ),
        "gpt-6-astra" => Some(
            TokenRates::per_million(10.0, 1.0, 12.50, 50.0)
                .with_long(272_000, 20.0, 2.0, 25.0, 75.0),
        ),
        "gpt-6-sol" => Some(
            TokenRates::per_million(2.0, 0.20, 2.50, 10.0).with_long(272_000, 4.0, 0.40, 5.0, 15.0),
        ),
        "gpt-5.6-sol" => Some(
            TokenRates::per_million(4.0, 0.40, 5.0, 20.0).with_long(272_000, 8.0, 0.80, 10.0, 30.0),
        ),
        "gpt-5.6-terra" => Some(
            TokenRates::per_million(2.0, 0.20, 2.50, 12.0).with_long(272_000, 4.0, 0.40, 5.0, 18.0),
        ),
        "claude-fable-5-2" => Some(TokenRates::per_million(8.0, 0.20, 10.0, 40.0)),
        "claude-fable-5-1" => Some(TokenRates::per_million(10.0, 0.25, 12.50, 50.0)),
        "claude-fable-5" => Some(TokenRates::per_million(10.0, 1.0, 12.50, 50.0)),
        "claude-opus-5-5" => Some(TokenRates::per_million(4.0, 0.20, 5.0, 20.0)),
        "claude-opus-5" | "claude-opus-4-8" | "claude-opus-4-7" | "claude-opus-4-6"
        | "claude-opus-4-5" => Some(TokenRates::per_million(5.0, 0.50, 6.25, 25.0)),
        "claude-sonnet-5-5" | "claude-sonnet-5" => {
            Some(TokenRates::per_million(2.0, 0.20, 2.50, 10.0))
        }
        "claude-sonnet-4-6" | "claude-sonnet-4-5" => {
            Some(TokenRates::per_million(3.0, 0.30, 3.75, 15.0))
        }
        "gemini-4-neon" => Some(TokenRates::per_million(3.0, 0.15, 3.0, 15.0)),
        "gemini-4-carbon" | "gemini-4-argon" => Some(TokenRates::per_million(2.0, 0.10, 2.0, 10.0)),
        "gemini-4-hydrogen" => Some(TokenRates::per_million(1.50, 0.075, 1.50, 7.50)),
        "gemini-2.5-pro" => Some(
            TokenRates::per_million(1.25, 0.125, 1.25, 10.0)
                .with_long(200_000, 2.50, 0.25, 2.50, 15.0),
        ),
        "deepseek-v4-pro" => Some(TokenRates::per_million(0.66, 0.022, 0.66, 1.98)),
        "deepseek-v4.1-flash" | "deepseek-v4-flash" => {
            Some(TokenRates::per_million(0.15, 0.003, 0.15, 0.60))
        }
        _ => None,
    }
}
