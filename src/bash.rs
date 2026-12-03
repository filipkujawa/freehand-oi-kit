use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::operation::Emitter;
use oi_kit_agent::tool::ToolProvider;
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ErrorData, Tool};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::process::Command;

use crate::session::FreehandSession;

const MIN_TIMEOUT_S: u64 = 1;
const MAX_TIMEOUT_S: u64 = 86_400;
const MAX_READ_BYTES: u64 = 4_000_000;

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct BashParams {
    pub command: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub timeout_s: Option<u64>,
}

pub struct BashToolProvider;

impl BashToolProvider {
    fn tool_definition() -> Tool {
        let schema = serde_json::to_value(schemars::schema_for!(BashParams))
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        Tool::new(
            "bash",
            "Run a bash command (bash -lc) in the session workdir. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds. For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later.",
            Arc::new(schema),
        )
    }
}

#[async_trait]
impl ToolProvider<FreehandSession> for BashToolProvider {
    async fn tools(&self, _session: &FreehandSession) -> Result<Vec<Tool>> {
        Ok(vec![Self::tool_definition()])
    }

    async fn call(
        &self,
        session: &FreehandSession,
        _request_id: &str,
        call: CallToolRequestParams,
        emit: &Emitter,
    ) -> Result<CallToolResult, ErrorData> {
        if call.name != "bash" {
            return Err(ErrorData::invalid_params(
                format!("unknown tool {}", call.name),
                None,
            ));
        }

        let params: BashParams = serde_json::from_value(serde_json::Value::Object(
            call.arguments.unwrap_or_default(),
        ))
        .map_err(|e| ErrorData::invalid_params(format!("invalid bash arguments: {e}"), None))?;

        let timeout_s = params.timeout_s.unwrap_or(session.bash_timeout_s);
        if !(MIN_TIMEOUT_S..=MAX_TIMEOUT_S).contains(&timeout_s) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "bash: timeout_s must be between {MIN_TIMEOUT_S} and {MAX_TIMEOUT_S} seconds, got {timeout_s}; the command was not run"
            ))]));
        }

        fs::create_dir_all(&session.workdir)
            .map_err(|e| ErrorData::internal_error(format!("workdir error: {e}"), None))?;
        let outfile = session.next_output_path();
        if let Some(parent) = outfile.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| ErrorData::internal_error(format!("output dir error: {e}"), None))?;
        }

        let mut header_file = File::create(&outfile)
            .map_err(|e| ErrorData::internal_error(format!("create output log: {e}"), None))?;
        writeln!(header_file, "$ {}", params.command)
            .map_err(|e| ErrorData::internal_error(format!("write output log: {e}"), None))?;
        header_file
            .flush()
            .map_err(|e| ErrorData::internal_error(format!("flush output log: {e}"), None))?;

        let stdout_file = header_file
            .try_clone()
            .map_err(|e| ErrorData::internal_error(format!("clone log fd: {e}"), None))?;
        let stderr_file = header_file;

        let mut cmd = Command::new("bash");
        cmd.arg("-lc")
            .arg(&params.command)
            .current_dir(&session.workdir)
            .env("FREEHAND_SESSION", &session.root)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file));

        #[cfg(unix)]
        cmd.process_group(0);

        let started = Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| ErrorData::internal_error(format!("spawn bash: {e}"), None))?;
        let pid = child.id();

        let (exit_code, killed) = tokio::select! {
            biased;
            _ = emit.cancelled() => {
                kill_process_group(pid, &mut child).await;
                return Ok(CallToolResult::error(vec![ContentBlock::text(
                    "[interrupted by the user before this finished]",
                )]));
            }
            res = tokio::time::timeout(Duration::from_secs(timeout_s), child.wait()) => match res {
                Ok(Ok(status)) => (status.code().unwrap_or(-1), false),
                Ok(Err(e)) => return Err(ErrorData::internal_error(format!("wait bash: {e}"), None)),
                Err(_) => {
                    kill_process_group(pid, &mut child).await;
                    (-1, true)
                }
            }
        };
        let dur_s = started.elapsed().as_secs_f64();

        let raw = read_bounded(&outfile, MAX_READ_BYTES)
            .map_err(|e| ErrorData::internal_error(format!("read output log: {e}"), None))?;
        let prefix = format!("$ {}\n", params.command);
        let body = raw.strip_prefix(&prefix).unwrap_or(&raw);
        let shown = truncate_middle(body, session.tool_output_max_chars, &outfile);
        let tail = if killed {
            format!("[killed after {timeout_s}s timeout]")
        } else {
            format!("[exit {exit_code}, {dur_s:.1}s]")
        };

        let output = if shown.trim().is_empty() {
            tail
        } else {
            format!("{}\n{tail}", shown.trim_end_matches('\n'))
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(output)]))
    }
}

async fn kill_process_group(pid: Option<u32>, child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(pid) = pid {
        let _ = Command::new("kill")
            .args(["-9", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn read_bounded(path: &Path, limit: u64) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    if size <= limit {
        let mut buf = Vec::with_capacity(size as usize);
        file.read_to_end(&mut buf)?;
        return Ok(String::from_utf8_lossy(&buf).into_owned());
    }
    let half = (limit / 2) as usize;
    let mut head = vec![0u8; half];
    file.read_exact(&mut head)?;
    file.seek(SeekFrom::End(-(half as i64)))?;
    let mut tail = vec![0u8; half];
    file.read_exact(&mut tail)?;

    let omitted = size.saturating_sub(limit);
    let mut combined = String::from_utf8_lossy(&head).into_owned();
    combined.push_str(&format!(
        "\n...[{omitted} bytes omitted here; full output: {}]...\n",
        path.display()
    ));
    combined.push_str(&String::from_utf8_lossy(&tail));
    Ok(combined)
}

pub fn truncate_middle(text: &str, limit: usize, full_path: &Path) -> String {
    if limit == 0 || text.chars().count() <= limit {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let head = limit / 2;
    let tail = limit - head;
    let removed = chars.len() - head - tail;
    let prefix: String = chars[..head].iter().collect();
    let suffix: String = chars[chars.len() - tail..].iter().collect();
    format!(
        "{prefix}\n...[{removed} chars truncated; full output: {}]...\n{suffix}",
        full_path.display()
    )
}
