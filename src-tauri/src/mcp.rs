use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tokio::time::{timeout, Duration};

use crate::db::McpServerConfig;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub server_id: String,
    pub server_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerStatus {
    pub id: String,
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub enabled: bool,
    pub connected: bool,
    pub tool_count: usize,
    pub tools: Vec<McpToolInfo>,
    pub last_error: Option<String>,
}

struct McpConnection {
    #[allow(dead_code)]
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: AtomicU64,
    server_name: String,
    tools: Vec<McpToolInfo>,
}

impl McpConnection {
    async fn spawn(cfg: &McpServerConfig) -> Result<Self, String> {
        #[cfg(target_os = "windows")]
        let mut cmd = {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            // On Windows, commands like `npx` / `uvx` are often `.cmd` shims, so running via `cmd /C`
            // ensures PATH resolution works seamlessly without popping a console window.
            let mut c = Command::new("cmd");
            c.arg("/C").arg(&cfg.command).args(&cfg.args);
            c.creation_flags(CREATE_NO_WINDOW);
            c
        };

        #[cfg(not(target_os = "windows"))]
        let mut cmd = {
            let mut c = Command::new(&cfg.command);
            c.args(&cfg.args);
            c
        };

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Không thể khởi chạy MCP server '{}' ({}): {e}",
                cfg.name, cfg.command
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("Không lấy được stdin cho MCP server '{}'", cfg.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("Không lấy được stdout cho MCP server '{}'", cfg.name))?;

        let mut conn = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: AtomicU64::new(1),
            server_name: cfg.name.clone(),
            tools: Vec::new(),
        };

        // 1. JSON-RPC initialize handshake
        let _init_res = conn
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "ai-local-studio",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
                Duration::from_secs(30),
            )
            .await?;

        // 2. notifications/initialized
        conn.notify("notifications/initialized", json!({})).await?;

        // 3. Discover tools
        let tools_res = conn
            .request("tools/list", json!({}), Duration::from_secs(20))
            .await?;
        let mut discovered = Vec::new();
        if let Some(arr) = tools_res.get("tools").and_then(|t| t.as_array()) {
            for item in arr {
                let Some(name) = item.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                let description = item
                    .get("description")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let input_schema = item
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                discovered.push(McpToolInfo {
                    server_id: cfg.id.clone(),
                    server_name: cfg.name.clone(),
                    name: name.to_string(),
                    description,
                    input_schema,
                });
            }
        }
        conn.tools = discovered;

        Ok(conn)
    }

    async fn write_json_line(&mut self, value: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(value).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("Lỗi ghi MCP stdin ({}): {e}", self.server_name))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| format!("Lỗi flush MCP stdin ({}): {e}", self.server_name))?;
        Ok(())
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        self.write_json_line(&payload).await
    }

    async fn request(
        &mut self,
        method: &str,
        params: Value,
        max_wait: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.write_json_line(&payload).await?;

        let fut = async {
            let mut line = String::new();
            loop {
                line.clear();
                let n = self
                    .stdout
                    .read_line(&mut line)
                    .await
                    .map_err(|e| format!("Lỗi đọc MCP stdout ({}): {e}", self.server_name))?;
                if n == 0 {
                    return Err(format!(
                        "MCP server '{}' đã đóng kết nối đột ngột.",
                        self.server_name
                    ));
                }
                let trimmed = line.trim();
                if trimmed.is_empty() || !trimmed.starts_with('{') {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                // Skip server notifications (messages without matching id)
                let Some(resp_id) = msg.get("id").and_then(|v| v.as_u64()) else {
                    continue;
                };
                if resp_id != id {
                    continue;
                }
                if let Some(err) = msg.get("error") {
                    let err_msg = err
                        .get("message")
                        .and_then(|m| m.as_str())
                        .unwrap_or("Lỗi MCP không xác định");
                    return Err(format!("MCP '{}' trả lỗi: {err_msg}", self.server_name));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
        };

        timeout(max_wait, fut).await.map_err(|_| {
            format!(
                "MCP server '{}' phản hồi quá thời gian ({}s) cho lệnh '{method}'.",
                self.server_name,
                max_wait.as_secs()
            )
        })?
    }

    async fn call_tool(&mut self, tool_name: &str, arguments: Value) -> Result<String, String> {
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": tool_name,
                    "arguments": arguments
                }),
                Duration::from_secs(45),
            )
            .await?;

        Ok(extract_mcp_tool_text(&res))
    }
}

pub fn extract_mcp_tool_text(res: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(arr) = res.get("content").and_then(|c| c.as_array()) {
        for item in arr {
            if let Some(txt) = item.get("text").and_then(|t| t.as_str()) {
                if !txt.trim().is_empty() {
                    parts.push(txt.trim().to_string());
                }
            }
        }
    }
    let mut combined = if parts.is_empty() {
        serde_json::to_string(res).unwrap_or_default()
    } else {
        parts.join("\n")
    };
    if combined.chars().count() > 1600 {
        combined = format!("{}...", combined.chars().take(1600).collect::<String>());
    }
    if combined.is_empty() {
        "(MCP tool hoàn tất, không có nội dung trả về)".to_string()
    } else {
        combined
    }
}

#[derive(Default)]
pub struct McpManager {
    connections: Arc<Mutex<HashMap<String, McpConnection>>>,
    last_errors: Arc<Mutex<HashMap<String, String>>>,
}

impl McpManager {
    pub async fn connect_server(&self, cfg: &McpServerConfig) -> Result<Vec<McpToolInfo>, String> {
        // Drop any existing connection first
        self.disconnect_server(&cfg.id).await;
        match McpConnection::spawn(cfg).await {
            Ok(conn) => {
                let tools = conn.tools.clone();
                self.connections.lock().await.insert(cfg.id.clone(), conn);
                self.last_errors.lock().await.remove(&cfg.id);
                Ok(tools)
            }
            Err(err) => {
                self.last_errors
                    .lock()
                    .await
                    .insert(cfg.id.clone(), err.clone());
                Err(err)
            }
        }
    }

    pub async fn disconnect_server(&self, server_id: &str) {
        self.connections.lock().await.remove(server_id);
    }

    pub async fn list_all_tools(&self) -> Vec<McpToolInfo> {
        let conns = self.connections.lock().await;
        let mut out = Vec::new();
        for conn in conns.values() {
            out.extend(conn.tools.clone());
        }
        out
    }

    pub async fn statuses(&self, configs: &[McpServerConfig]) -> Vec<McpServerStatus> {
        let conns = self.connections.lock().await;
        let errs = self.last_errors.lock().await;
        configs
            .iter()
            .map(|cfg| {
                if let Some(conn) = conns.get(&cfg.id) {
                    McpServerStatus {
                        id: cfg.id.clone(),
                        name: cfg.name.clone(),
                        command: cfg.command.clone(),
                        args: cfg.args.clone(),
                        enabled: cfg.enabled,
                        connected: true,
                        tool_count: conn.tools.len(),
                        tools: conn.tools.clone(),
                        last_error: None,
                    }
                } else {
                    McpServerStatus {
                        id: cfg.id.clone(),
                        name: cfg.name.clone(),
                        command: cfg.command.clone(),
                        args: cfg.args.clone(),
                        enabled: cfg.enabled,
                        connected: false,
                        tool_count: 0,
                        tools: Vec::new(),
                        last_error: errs.get(&cfg.id).cloned(),
                    }
                }
            })
            .collect()
    }

    /// Call a tool by server name (or server_id) and tool name.
    /// If server_hint is omitted, searches all connected servers for a matching tool name.
    pub async fn call_tool(
        &self,
        server_hint: Option<&str>,
        tool_name: &str,
        arguments: Value,
    ) -> Result<String, String> {
        let mut conns = self.connections.lock().await;
        let target_key = if let Some(hint) = server_hint.filter(|s| !s.trim().is_empty()) {
            let hint_low = hint.trim().to_ascii_lowercase();
            conns
                .iter()
                .find(|(id, c)| {
                    id.eq_ignore_ascii_case(&hint_low)
                        || c.server_name.to_ascii_lowercase() == hint_low
                })
                .map(|(k, _)| k.clone())
        } else {
            conns
                .iter()
                .find(|(_, c)| c.tools.iter().any(|t| t.name == tool_name))
                .map(|(k, _)| k.clone())
        };

        let key = target_key.ok_or_else(|| {
            format!("Không tìm thấy MCP server đang kết nối có công cụ '{tool_name}'. Hãy kết nối MCP trong Cài đặt.")
        })?;

        let conn = conns
            .get_mut(&key)
            .ok_or_else(|| "Kết nối MCP không tồn tại.".to_string())?;
        conn.call_tool(tool_name, arguments).await
    }
}

pub fn format_mcp_tools_for_prompt(tools: &[McpToolInfo]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut lines = Vec::new();
    for t in tools.iter().take(28) {
        let short_desc: String = t.description.chars().take(120).collect();
        let props = t
            .input_schema
            .get("properties")
            .and_then(|p| p.as_object())
            .map(|m| m.keys().cloned().collect::<Vec<_>>().join(", "))
            .unwrap_or_default();
        lines.push(format!(
            "- [server=\"{}\"] {}({}) : {}",
            t.server_name, t.name, props, short_desc
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_mcp_tool_text_and_prompt_format() {
        let val = json!({
            "content": [
                {"type": "text", "text": "Giá vàng SJC hôm nay: 90 triệu"},
                {"type": "text", "text": "Cập nhật 09:00"}
            ]
        });
        let text = extract_mcp_tool_text(&val);
        assert!(text.contains("Giá vàng SJC"));
        assert!(text.contains("09:00"));

        let tools = vec![McpToolInfo {
            server_id: "s1".into(),
            server_name: "playwright".into(),
            name: "browser_navigate".into(),
            description: "Navigate to a URL".into(),
            input_schema: json!({"type": "object", "properties": {"url": {"type": "string"}}}),
        }];
        let prompt = format_mcp_tools_for_prompt(&tools);
        assert!(prompt.contains("playwright"));
        assert!(prompt.contains("browser_navigate(url)"));
    }
}
