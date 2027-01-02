pub mod asr;
pub mod db;
pub mod docs;
pub mod gpu;
pub mod llm;
pub mod mcp;
pub mod pc_agent;
pub mod updater;

use db::{
    AgentPlaybook, AppSettings, Assistant, AttachedDoc, ChatMessage, Conversation, Database,
    Folder, McpServerConfig,
};
use docs::{build_document_context, parse_document_file};
use gpu::{get_vram_stats, unload_all_ollama_models, GpuVramStats};
use llm::{check_ollama_status, stream_chat_completion, LlmInputMessage, OllamaStatus};
use mcp::{McpManager, McpServerStatus, McpToolInfo};
use pc_agent::{
    build_playbook_draft_from_history, capture_target, chat_with_pc_agent, describe_action,
    execute_planned_action, list_monitors as get_monitors, list_windows as get_windows,
    norm_to_percent, norm_to_screen, request_next_agent_action, AgentRuntime, AgentStepEvent,
    AgentUserDecision, CapturedScreen, MonitorInfo, WindowInfo,
};
use updater::{
    check_for_updates, detect_current_install_mode, download_and_verify_update,
    launch_self_update_installer, UpdateCheckResult, UpdateProgressEvent, APP_VERSION,
};

use serde::Serialize;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Serialize)]
struct AppInfo {
    version: String,
    install_mode: String,
}

pub struct AppState {
    models_dir: PathBuf,
    pub db: Arc<Database>,
    pub chat_cancel: Arc<AtomicBool>,
    pub agent: Arc<AgentRuntime>,
    pub mcp: Arc<McpManager>,
}

#[derive(Debug, Clone, Serialize)]
struct ChatDeltaPayload {
    conversation_id: String,
    delta: String,
}

#[derive(Debug, Clone, Serialize)]
struct ChatDonePayload {
    conversation_id: String,
    message: ChatMessage,
    cancelled: bool,
}

#[derive(Debug, Clone, Serialize)]
struct AgentStatusPayload {
    status: String,
    step: u32,
    max_steps: u32,
    message: String,
}

// ---------------- Settings & Ollama ----------------

#[tauri::command]
fn get_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    state.db.get_settings()
}

#[tauri::command]
fn save_settings(state: State<'_, AppState>, settings: AppSettings) -> Result<(), String> {
    state.db.save_settings(&settings)
}

#[tauri::command]
async fn check_ollama(
    state: State<'_, AppState>,
    base_url: Option<String>,
) -> Result<OllamaStatus, String> {
    let url = match base_url {
        Some(u) if !u.trim().is_empty() => u,
        _ => state.db.get_settings()?.ollama_base_url,
    };
    Ok(check_ollama_status(&url).await)
}

// ---------------- Folders ----------------

#[tauri::command]
fn list_folders(state: State<'_, AppState>) -> Result<Vec<Folder>, String> {
    state.db.list_folders()
}

#[tauri::command]
fn create_folder(state: State<'_, AppState>, name: String) -> Result<Folder, String> {
    state.db.create_folder(&name)
}

#[tauri::command]
fn delete_folder(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.db.delete_folder(&id)
}

// ---------------- Assistants ----------------

#[tauri::command]
fn list_assistants(state: State<'_, AppState>) -> Result<Vec<Assistant>, String> {
    state.db.list_assistants()
}

#[tauri::command]
fn save_assistant(
    state: State<'_, AppState>,
    id: Option<String>,
    name: String,
    icon: String,
    description: String,
    system_prompt: String,
    temperature: Option<f32>,
) -> Result<Assistant, String> {
    state
        .db
        .upsert_assistant(id, name, icon, description, system_prompt, temperature)
}

#[tauri::command]
fn delete_assistant(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.db.delete_assistant(&id)
}

// ---------------- Conversations & Messages ----------------

#[tauri::command]
fn list_conversations(state: State<'_, AppState>) -> Result<Vec<Conversation>, String> {
    state.db.list_conversations()
}

#[tauri::command]
fn create_conversation(
    state: State<'_, AppState>,
    title: Option<String>,
    folder_id: Option<String>,
    assistant_id: Option<String>,
    model: Option<String>,
) -> Result<Conversation, String> {
    state
        .db
        .create_conversation(title, folder_id, assistant_id, model)
}

#[tauri::command]
fn update_conversation(
    state: State<'_, AppState>,
    id: String,
    title: Option<String>,
    folder_id: Option<Option<String>>,
    assistant_id: Option<Option<String>>,
    model: Option<Option<String>>,
) -> Result<(), String> {
    state
        .db
        .update_conversation(&id, title, folder_id, assistant_id, model)
}

#[tauri::command]
fn delete_conversation(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.db.delete_conversation(&id)
}

#[tauri::command]
fn list_messages(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Vec<ChatMessage>, String> {
    state.db.list_messages(&conversation_id)
}

#[tauri::command]
fn clear_messages(state: State<'_, AppState>, conversation_id: String) -> Result<(), String> {
    state.db.clear_messages(&conversation_id)
}

#[tauri::command]
fn stop_chat_stream(state: State<'_, AppState>) -> Result<(), String> {
    state.chat_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn send_chat_message(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    content: String,
    images: Vec<String>,
    model: Option<String>,
    assistant_id: Option<String>,
) -> Result<ChatMessage, String> {
    if content.trim().is_empty() && images.is_empty() {
        return Err("Hãy nhập câu hỏi hoặc đính kèm ảnh trước khi gửi.".to_string());
    }

    let settings = state.db.get_settings()?;
    let conv = state
        .db
        .get_conversation(&conversation_id)?
        .ok_or_else(|| "Không tìm thấy cuộc trò chuyện.".to_string())?;

    let effective_model = model
        .filter(|m| !m.trim().is_empty())
        .or_else(|| conv.model.clone())
        .unwrap_or_else(|| settings.default_model.clone());

    let effective_assistant_id = assistant_id.or_else(|| conv.assistant_id.clone());
    let assistant = match effective_assistant_id.as_deref() {
        Some(aid) => state.db.get_assistant(aid)?,
        None => None,
    };

    let attached_docs = state.db.list_conversation_docs_with_chunks(&conversation_id)?;
    let doc_names: Vec<String> = attached_docs
        .iter()
        .map(|d| d.meta.file_name.clone())
        .collect();

    // Auto-title conversation on first user message
    let existing_msgs = state.db.list_messages(&conversation_id)?;
    if existing_msgs.is_empty() && conv.title == "Cuộc trò chuyện mới" {
        let preview: String = content.trim().chars().take(48).collect();
        let new_title = if preview.is_empty() {
            "Phân tích hình ảnh".to_string()
        } else {
            preview
        };
        let _ = state
            .db
            .update_conversation(&conversation_id, Some(new_title), None, None, None);
    }

    // Save user message first
    let _user_msg = state.db.add_message(
        &conversation_id,
        "user",
        content.trim(),
        &images,
        &doc_names,
    )?;

    // Build LLM messages (system prompt + doc context + recent history)
    let mut llm_messages: Vec<LlmInputMessage> = Vec::new();
    let mut sys_parts = Vec::new();
    if let Some(ref a) = assistant {
        if !a.system_prompt.trim().is_empty() {
            sys_parts.push(a.system_prompt.clone());
        }
    } else {
        sys_parts.push(
            "Bạn là trợ lý AI nội bộ thông minh, trả lời rõ ràng và chính xác bằng tiếng Việt."
                .to_string(),
        );
    }

    if let Some(doc_ctx) =
        build_document_context(&attached_docs, &content, settings.max_doc_chunks)
    {
        sys_parts.push(doc_ctx);
    }

    llm_messages.push(LlmInputMessage {
        role: "system".to_string(),
        text: sys_parts.join("\n\n"),
        images: vec![],
    });

    // Keep last 16 messages to stay fast on RTX 3060 12GB VRAM
    let all_msgs = state.db.list_messages(&conversation_id)?;
    let start_idx = all_msgs.len().saturating_sub(16);
    for m in &all_msgs[start_idx..] {
        llm_messages.push(LlmInputMessage {
            role: m.role.clone(),
            text: m.content.clone(),
            images: m.images.clone(),
        });
    }

    let temperature = assistant
        .and_then(|a| a.temperature)
        .unwrap_or(settings.temperature);

    state.chat_cancel.store(false, Ordering::SeqCst);
    let cancel_flag = Arc::clone(&state.chat_cancel);
    let app_clone = app.clone();
    let conv_id_clone = conversation_id.clone();

    let reply_text = stream_chat_completion(
        &settings.ollama_base_url,
        &effective_model,
        &llm_messages,
        temperature,
        settings.request_timeout_secs,
        Arc::clone(&cancel_flag),
        move |delta| {
            let _ = app_clone.emit(
                "chat-delta",
                ChatDeltaPayload {
                    conversation_id: conv_id_clone.clone(),
                    delta: delta.to_string(),
                },
            );
        },
    )
    .await?;

    let cancelled = cancel_flag.load(Ordering::SeqCst);
    let final_text = if reply_text.trim().is_empty() && cancelled {
        "(Đã dừng phản hồi)".to_string()
    } else {
        reply_text
    };

    let assistant_msg = state
        .db
        .add_message(&conversation_id, "assistant", &final_text, &[], &[])?;

    let _ = app.emit(
        "chat-done",
        ChatDonePayload {
            conversation_id,
            message: assistant_msg.clone(),
            cancelled,
        },
    );

    Ok(assistant_msg)
}

// ---------------- Documents ----------------

#[tauri::command]
fn attach_document_path(
    state: State<'_, AppState>,
    conversation_id: String,
    path: String,
) -> Result<AttachedDoc, String> {
    let settings = state.db.get_settings()?;
    let pb = PathBuf::from(&path);
    let parsed = parse_document_file(&pb, settings.chunk_size_chars)?;
    state.db.add_conversation_doc(
        &conversation_id,
        &parsed.file_name,
        &path,
        &parsed.file_type,
        parsed.text.chars().count(),
        &parsed.chunks,
    )
}

#[tauri::command]
fn list_conversation_docs(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Vec<AttachedDoc>, String> {
    state.db.list_conversation_docs(&conversation_id)
}

#[tauri::command]
fn delete_conversation_doc(state: State<'_, AppState>, doc_id: String) -> Result<(), String> {
    state.db.delete_conversation_doc(&doc_id)
}

// ---------------- PC GUI Agent ----------------

#[tauri::command]
fn list_monitors() -> Result<Vec<MonitorInfo>, String> {
    get_monitors()
}

#[tauri::command]
fn list_windows() -> Result<Vec<WindowInfo>, String> {
    get_windows()
}

#[tauri::command]
async fn capture_screen_preview(
    state: State<'_, AppState>,
    monitor_index: usize,
    window_id: Option<u32>,
    enable_uia: Option<bool>,
) -> Result<CapturedScreen, String> {
    let settings = state.db.get_settings()?;
    let max_w = settings.agent_max_image_width;
    let uia = enable_uia.unwrap_or(false);
    tokio::task::spawn_blocking(move || capture_target(monitor_index, window_id, max_w, uia))
        .await
        .map_err(|e| format!("Lỗi luồng chụp màn hình: {e}"))?
}

// ---------------- Playbooks (Saved Workflows) ----------------

#[tauri::command]
fn list_agent_playbooks(state: State<'_, AppState>) -> Result<Vec<AgentPlaybook>, String> {
    state.db.list_agent_playbooks()
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn save_agent_playbook(
    state: State<'_, AppState>,
    id: Option<String>,
    name: String,
    goal: String,
    instructions: String,
    allow_shell: bool,
    mode: String,
    auto_minimize: bool,
) -> Result<AgentPlaybook, String> {
    state.db.save_agent_playbook(
        id,
        &name,
        &goal,
        &instructions,
        allow_shell,
        &mode,
        auto_minimize,
    )
}

#[tauri::command]
fn delete_agent_playbook(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.db.delete_agent_playbook(&id)
}

#[tauri::command]
async fn get_agent_playbook_draft(state: State<'_, AppState>) -> Result<String, String> {
    let hist = state.agent.snapshot_session_history().await;
    Ok(build_playbook_draft_from_history(&hist))
}

// ---------------- MCP Client Servers ----------------

#[tauri::command]
async fn list_mcp_servers(state: State<'_, AppState>) -> Result<Vec<McpServerStatus>, String> {
    let configs = state.db.list_mcp_servers()?;
    Ok(state.mcp.statuses(&configs).await)
}

#[tauri::command]
async fn save_mcp_server(
    state: State<'_, AppState>,
    id: Option<String>,
    name: String,
    command: String,
    args: Vec<String>,
    enabled: bool,
) -> Result<McpServerConfig, String> {
    state.db.save_mcp_server(id, &name, &command, &args, enabled)
}

#[tauri::command]
async fn delete_mcp_server(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.mcp.disconnect_server(&id).await;
    state.db.delete_mcp_server(&id)
}

#[tauri::command]
async fn connect_mcp_server(
    state: State<'_, AppState>,
    id: String,
) -> Result<Vec<McpToolInfo>, String> {
    let configs = state.db.list_mcp_servers()?;
    let cfg = configs
        .into_iter()
        .find(|c| c.id == id)
        .ok_or_else(|| "Không tìm thấy cấu hình MCP server.".to_string())?;
    state.mcp.connect_server(&cfg).await
}

#[tauri::command]
async fn disconnect_mcp_server(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.mcp.disconnect_server(&id).await;
    Ok(())
}

#[tauri::command]
async fn list_mcp_tools(state: State<'_, AppState>) -> Result<Vec<McpToolInfo>, String> {
    Ok(state.mcp.list_all_tools().await)
}

#[tauri::command]
async fn approve_agent_step(state: State<'_, AppState>, decision: String) -> Result<(), String> {
    let parsed = match decision.as_str() {
        "approve" => AgentUserDecision::Approve,
        "skip" => AgentUserDecision::Skip,
        _ => AgentUserDecision::Stop,
    };
    state.agent.resolve_decision(parsed).await
}

#[tauri::command]
async fn guide_pc_agent(state: State<'_, AppState>, message: String) -> Result<String, String> {
    let trimmed = message.trim().to_string();
    if trimmed.is_empty() {
        return Err("Hãy nhập nội dung hướng dẫn cho PC Agent.".to_string());
    }
    let applied_immediately = state.agent.push_guidance(trimmed.clone()).await;
    if applied_immediately {
        Ok("immediate".to_string())
    } else if state.agent.running.load(Ordering::SeqCst) {
        Ok("queued".to_string())
    } else {
        state
            .agent
            .append_session_history(format!("[CHỈ DẪN TỪ NGƯỜI DÙNG]: {trimmed}"))
            .await;
        Ok("saved".to_string())
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn chat_pc_agent(
    state: State<'_, AppState>,
    message: String,
    model: Option<String>,
    monitor_index: usize,
    window_id: Option<u32>,
    include_screen: Option<bool>,
    allow_shell: Option<bool>,
) -> Result<String, String> {
    let trimmed = message.trim().to_string();
    if trimmed.is_empty() {
        return Err("Hãy nhập nội dung trao đổi với PC Agent.".to_string());
    }

    let settings = state.db.get_settings()?;
    let effective_model = model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| settings.default_model.clone());
    let effective_allow_shell = allow_shell.unwrap_or(settings.agent_allow_shell);
    let max_img_w = settings.agent_max_image_width;

    let screen = if include_screen.unwrap_or(false) {
        let cap = tokio::task::spawn_blocking(move || {
            capture_target(monitor_index, window_id, max_img_w, false)
        })
        .await
        .map_err(|e| format!("Lỗi tác vụ chụp màn hình: {e}"))??;
        Some(cap)
    } else {
        None
    };

    let history = state.agent.snapshot_session_history().await;
    let reply = chat_with_pc_agent(
        &settings.ollama_base_url,
        &effective_model,
        settings.request_timeout_secs,
        &trimmed,
        &history,
        screen.as_ref(),
        effective_allow_shell,
    )
    .await?;

    state
        .agent
        .append_session_history(format!("[TRAO ĐỔI - NGƯỜI DÙNG]: {trimmed}"))
        .await;
    let compact_reply = if reply.chars().count() > 400 {
        format!("{}...", reply.chars().take(400).collect::<String>())
    } else {
        reply.clone()
    };
    state
        .agent
        .append_session_history(format!("[TRAO ĐỔI - AGENT]: {compact_reply}"))
        .await;

    Ok(reply)
}

#[tauri::command]
async fn clear_pc_agent_session(state: State<'_, AppState>) -> Result<(), String> {
    state.agent.clear_session().await;
    Ok(())
}

#[tauri::command]
async fn stop_pc_agent(state: State<'_, AppState>) -> Result<(), String> {
    state.agent.emergency_stop().await;
    Ok(())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn start_pc_agent(
    app: AppHandle,
    state: State<'_, AppState>,
    goal: String,
    mode: String, // "confirm" | "auto"
    model: Option<String>,
    monitor_index: usize,
    window_id: Option<u32>,
    enable_uia: Option<bool>,
    allow_shell: Option<bool>,
    max_steps: Option<u32>,
    step_delay_ms: Option<u64>,
    auto_minimize: Option<bool>,
    keep_history: Option<bool>,
    playbook_instructions: Option<String>,
) -> Result<(), String> {
    let goal = goal.trim().to_string();
    if goal.is_empty() {
        return Err("Hãy nhập mục tiêu bạn muốn AI thực hiện trên máy tính.".to_string());
    }

    if state
        .agent
        .running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("PC Agent đang chạy rồi. Hãy bấm Dừng khẩn cấp trước khi chạy tác vụ mới.".to_string());
    }

    state.agent.stop_flag.store(false, Ordering::SeqCst);

    let settings = state.db.get_settings()?;
    let effective_model = model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| settings.default_model.clone());
    let effective_max_steps = max_steps.unwrap_or(settings.agent_max_steps).clamp(1, 50);
    let effective_delay = step_delay_ms
        .unwrap_or(settings.agent_step_delay_ms)
        .clamp(200, 10_000);
    let effective_allow_shell = allow_shell.unwrap_or(settings.agent_allow_shell);
    let effective_enable_uia = enable_uia.unwrap_or(true);
    let is_confirm_mode = mode != "auto";
    let should_auto_minimize = !is_confirm_mode && auto_minimize.unwrap_or(false);
    let should_keep_history = keep_history.unwrap_or(true);
    let base_url = settings.ollama_base_url.clone();
    let timeout_secs = settings.request_timeout_secs;
    let max_img_w = settings.agent_max_image_width;

    let agent = Arc::clone(&state.agent);
    let mcp = Arc::clone(&state.mcp);

    tokio::spawn(async move {
        let mut history: Vec<String> = if should_keep_history {
            agent.snapshot_session_history().await
        } else {
            Vec::new()
        };
        history.push(format!("[MỤC TIÊU MỚI]: {goal}"));

        let emit_status = |status: &str, step: u32, message: String| {
            let _ = app.emit(
                "agent-status",
                AgentStatusPayload {
                    status: status.to_string(),
                    step,
                    max_steps: effective_max_steps,
                    message,
                },
            );
        };

        let mut did_auto_minimize = false;
        if should_auto_minimize {
            if let Some(win) = app.get_webview_window("main") {
                if win.minimize().is_ok() {
                    did_auto_minimize = true;
                    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                }
            }
        }

        for step in 1..=effective_max_steps {
            if agent.stop_flag.load(Ordering::SeqCst) {
                emit_status("stopped", step, "Đã kích hoạt Dừng khẩn cấp.".to_string());
                break;
            }

            // Inject any queued guidance sent by user while agent was busy
            let queued_notes = agent.drain_guidance().await;
            for note in queued_notes {
                history.push(format!("[CHỈ DẪN TỪ NGƯỜI DÙNG]: {note}"));
                let _ = app.emit(
                    "agent-step-logged",
                    AgentStepEvent {
                        step,
                        status: "guided".into(),
                        thought: note.clone(),
                        action_label: "Chỉ dẫn bổ sung từ bạn".into(),
                        planned: None,
                        screen_x: None,
                        screen_y: None,
                        x_pct: None,
                        y_pct: None,
                        screenshot_b64: None,
                        detail: "Đã đưa hướng dẫn mới vào ngữ cảnh cho bước tiếp theo.".into(),
                    },
                );
            }

            emit_status("capturing", step, format!("Bước {step}: Đang chụp màn hình & quét UIA..."));

            let cap_res = tokio::task::spawn_blocking(move || {
                capture_target(monitor_index, window_id, max_img_w, effective_enable_uia)
            })
            .await
            .map_err(|e| format!("Lỗi tác vụ chụp màn hình: {e}"))
            .and_then(|r| r);

            let screen = match cap_res {
                Ok(s) => s,
                Err(err) => {
                    let _ = app.emit(
                        "agent-step-logged",
                        AgentStepEvent {
                            step,
                            status: "error".into(),
                            thought: String::new(),
                            action_label: "Lỗi chụp màn hình".into(),
                            planned: None,
                            screen_x: None,
                            screen_y: None,
                            x_pct: None,
                            y_pct: None,
                            screenshot_b64: None,
                            detail: err.clone(),
                        },
                    );
                    emit_status("error", step, err);
                    break;
                }
            };

            if agent.stop_flag.load(Ordering::SeqCst) {
                emit_status("stopped", step, "Đã dừng bởi người dùng.".to_string());
                break;
            }

            emit_status(
                "thinking",
                step,
                format!("Bước {step}: {effective_model} đang quan sát màn hình..."),
            );

            let mcp_tools = mcp.list_all_tools().await;
            let plan_res = request_next_agent_action(
                &base_url,
                &effective_model,
                timeout_secs,
                &goal,
                step,
                effective_max_steps,
                &history,
                &screen,
                effective_allow_shell,
                &mcp_tools,
                playbook_instructions.as_deref(),
            )
            .await;

            let planned = match plan_res {
                Ok(p) => p,
                Err(err) => {
                    let _ = app.emit(
                        "agent-step-logged",
                        AgentStepEvent {
                            step,
                            status: "error".into(),
                            thought: String::new(),
                            action_label: "Lỗi suy luận model".into(),
                            planned: None,
                            screen_x: None,
                            screen_y: None,
                            x_pct: None,
                            y_pct: None,
                            screenshot_b64: Some(screen.jpeg_base64.clone()),
                            detail: err.clone(),
                        },
                    );
                    emit_status("error", step, err);
                    break;
                }
            };

            if agent.stop_flag.load(Ordering::SeqCst) {
                emit_status("stopped", step, "Đã dừng bởi người dùng.".to_string());
                break;
            }

            let (screen_x, screen_y, x_pct, y_pct) = if planned.action == "click_element" {
                if let Some(el) = planned
                    .element_id
                    .and_then(|eid| screen.ui_elements.iter().find(|e| e.id == eid))
                {
                    let xp = (((el.center_x - screen.origin_x) as f64)
                        / (screen.orig_width.max(1) as f64)
                        * 100.0)
                        .clamp(0.0, 100.0);
                    let yp = (((el.center_y - screen.origin_y) as f64)
                        / (screen.orig_height.max(1) as f64)
                        * 100.0)
                        .clamp(0.0, 100.0);
                    (
                        Some(el.center_x),
                        Some(el.center_y),
                        Some((xp * 100.0).round() / 100.0),
                        Some((yp * 100.0).round() / 100.0),
                    )
                } else {
                    (None, None, None, None)
                }
            } else {
                (
                    planned
                        .x
                        .map(|v| norm_to_screen(v, screen.origin_x, screen.orig_width)),
                    planned
                        .y
                        .map(|v| norm_to_screen(v, screen.origin_y, screen.orig_height)),
                    planned.x.map(norm_to_percent),
                    planned.y.map(norm_to_percent),
                )
            };
            let action_label = describe_action(&planned);

            // Terminal actions
            if planned.action == "done" || planned.action == "fail" {
                let status = if planned.action == "done" { "done" } else { "error" };
                let summary = planned
                    .summary
                    .clone()
                    .unwrap_or_else(|| planned.thought.clone());
                history.push(format!("Bước {step}: [{status}] {summary}"));
                let _ = app.emit(
                    "agent-step-logged",
                    AgentStepEvent {
                        step,
                        status: status.into(),
                        thought: planned.thought.clone(),
                        action_label,
                        planned: Some(planned),
                        screen_x,
                        screen_y,
                        x_pct,
                        y_pct,
                        screenshot_b64: Some(screen.jpeg_base64),
                        detail: summary.clone(),
                    },
                );
                emit_status(status, step, summary);
                break;
            }

            // Confirm step-by-step mode (Human-in-the-loop)
            if is_confirm_mode {
                let (tx, rx) = oneshot::channel();
                {
                    let mut guard = agent.pending_tx.lock().await;
                    *guard = Some(tx);
                }

                emit_status(
                    "awaiting_approval",
                    step,
                    format!("Bước {step}: Chờ bạn xác nhận hoặc nhắn chỉnh hướng — {action_label}"),
                );

                let _ = app.emit(
                    "agent-pending-action",
                    AgentStepEvent {
                        step,
                        status: "pending".into(),
                        thought: planned.thought.clone(),
                        action_label: action_label.clone(),
                        planned: Some(planned.clone()),
                        screen_x,
                        screen_y,
                        x_pct,
                        y_pct,
                        screenshot_b64: Some(screen.jpeg_base64.clone()),
                        detail: "Bấm Chấp nhận, Bỏ qua, hoặc nhắn hướng dẫn chỉnh sửa cho AI.".into(),
                    },
                );

                let decision = rx.await.unwrap_or(AgentUserDecision::Stop);
                match decision {
                    AgentUserDecision::Stop => {
                        let _ = app.emit(
                            "agent-step-logged",
                            AgentStepEvent {
                                step,
                                status: "stopped".into(),
                                thought: planned.thought.clone(),
                                action_label,
                                planned: Some(planned),
                                screen_x,
                                screen_y,
                                x_pct,
                                y_pct,
                                screenshot_b64: Some(screen.jpeg_base64),
                                detail: "Người dùng đã từ chối và dừng tác vụ.".into(),
                            },
                        );
                        emit_status("stopped", step, "Đã dừng theo yêu cầu của bạn.".to_string());
                        break;
                    }
                    AgentUserDecision::Skip => {
                        history.push(format!("Bước {step}: [BỎ QUA BỞI NGƯỜI DÙNG] {action_label}"));
                        let _ = app.emit(
                            "agent-step-logged",
                            AgentStepEvent {
                                step,
                                status: "skipped".into(),
                                thought: planned.thought.clone(),
                                action_label,
                                planned: Some(planned),
                                screen_x,
                                screen_y,
                                x_pct,
                                y_pct,
                                screenshot_b64: Some(screen.jpeg_base64),
                                detail: "Đã bỏ qua bước này, AI sẽ chụp lại màn hình.".into(),
                            },
                        );
                        continue;
                    }
                    AgentUserDecision::Guide(note) => {
                        history.push(format!(
                            "Bước {step}: [NGƯỜI DÙNG CHỈNH HƯỚNG] Không làm '{action_label}'. Chỉ dẫn mới: {note}"
                        ));
                        let _ = app.emit(
                            "agent-step-logged",
                            AgentStepEvent {
                                step,
                                status: "guided".into(),
                                thought: note,
                                action_label: format!("Chỉnh hướng thay cho: {action_label}"),
                                planned: None,
                                screen_x: None,
                                screen_y: None,
                                x_pct: None,
                                y_pct: None,
                                screenshot_b64: Some(screen.jpeg_base64),
                                detail: "AI đang tính lại thao tác theo hướng dẫn của bạn...".into(),
                            },
                        );
                        continue;
                    }
                    AgentUserDecision::Approve => {}
                }
            }

            if agent.stop_flag.load(Ordering::SeqCst) {
                emit_status("stopped", step, "Đã kích hoạt Dừng khẩn cấp.".to_string());
                break;
            }

            emit_status("executing", step, format!("Bước {step}: Đang thực thi — {action_label}"));

            let exec_res = if planned.action == "mcp_tool" {
                let tool_name = planned.tool.as_deref().unwrap_or("").trim().to_string();
                if tool_name.is_empty() {
                    Err("Thiếu tên tool cho hành động mcp_tool.".to_string())
                } else {
                    let args = planned
                        .arguments
                        .clone()
                        .unwrap_or_else(|| Value::Object(Default::default()));
                    mcp.call_tool(planned.server.as_deref(), &tool_name, args)
                        .await
                }
            } else {
                let planned_exec = planned.clone();
                let screen_exec = screen.clone();
                tokio::task::spawn_blocking(move || {
                    execute_planned_action(&planned_exec, &screen_exec, effective_allow_shell)
                })
                .await
                .map_err(|e| format!("Lỗi luồng thực thi: {e}"))
                .and_then(|r| r)
            };

            match exec_res {
                Ok(detail) => {
                    history.push(format!("Bước {step}: {action_label} => THÀNH CÔNG ({detail})"));
                    let _ = app.emit(
                        "agent-step-logged",
                        AgentStepEvent {
                            step,
                            status: "executed".into(),
                            thought: planned.thought.clone(),
                            action_label,
                            planned: Some(planned),
                            screen_x,
                            screen_y,
                            x_pct,
                            y_pct,
                            screenshot_b64: Some(screen.jpeg_base64),
                            detail,
                        },
                    );
                }
                Err(err) => {
                    history.push(format!("Bước {step}: {action_label} => LỖI ({err})"));
                    let _ = app.emit(
                        "agent-step-logged",
                        AgentStepEvent {
                            step,
                            status: "error".into(),
                            thought: planned.thought.clone(),
                            action_label,
                            planned: Some(planned),
                            screen_x,
                            screen_y,
                            x_pct,
                            y_pct,
                            screenshot_b64: Some(screen.jpeg_base64),
                            detail: err.clone(),
                        },
                    );
                }
            }

            if step == effective_max_steps {
                emit_status(
                    "done",
                    step,
                    format!("Đã đạt giới hạn tối đa {effective_max_steps} bước."),
                );
                break;
            }

            // Interruptible wait between steps
            let mut waited = 0u64;
            while waited < effective_delay {
                if agent.stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                let slice = (effective_delay - waited).min(100);
                tokio::time::sleep(std::time::Duration::from_millis(slice)).await;
                waited += slice;
            }
        }

        agent.replace_session_history(history).await;
        agent.running.store(false, Ordering::SeqCst);
        let mut guard = agent.pending_tx.lock().await;
        *guard = None;

        if did_auto_minimize {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }
    });

    Ok(())
}

// ---------------- Auto-Updater ----------------

#[tauri::command]
fn get_app_info() -> AppInfo {
    AppInfo {
        version: APP_VERSION.to_string(),
        install_mode: detect_current_install_mode().to_string(),
    }
}

#[tauri::command]
async fn check_app_updates() -> Result<UpdateCheckResult, String> {
    check_for_updates().await
}

#[tauri::command]
async fn download_and_install_update(
    app: AppHandle,
    download_url: String,
    asset_name: String,
    expected_sha256: Option<String>,
    install_mode: String,
) -> Result<(), String> {
    let app_for_progress = app.clone();
    let downloaded_path = download_and_verify_update(
        &download_url,
        &asset_name,
        expected_sha256.as_deref(),
        move |progress| {
            let _ = app_for_progress.emit("update-progress", progress);
        },
    )
    .await?;

    let _ = app.emit(
        "update-progress",
        UpdateProgressEvent {
            stage: "installing".into(),
            downloaded: 0,
            total: 0,
            percent: 100.0,
            message: "Đang áp dụng bản cập nhật và tự khởi động lại ứng dụng...".into(),
        },
    );

    launch_self_update_installer(&downloaded_path, &install_mode)?;

    // Give the UI a brief moment to render the restarting status before closing
    tokio::time::sleep(std::time::Duration::from_millis(450)).await;
    app.exit(0);
    Ok(())
}

// ---------------- GPU VRAM & Custom Titlebar ----------------

#[tauri::command]
async fn get_gpu_vram(state: State<'_, AppState>) -> Result<GpuVramStats, String> {
    let base_url = state
        .db
        .get_settings()
        .map(|s| s.ollama_base_url)
        .unwrap_or_else(|_| "http://127.0.0.1:11434/v1".to_string());
    Ok(get_vram_stats(&base_url).await)
}

#[tauri::command]
async fn unload_ollama_vram(state: State<'_, AppState>) -> Result<usize, String> {
    let base_url = state
        .db
        .get_settings()
        .map(|s| s.ollama_base_url)
        .unwrap_or_else(|_| "http://127.0.0.1:11434/v1".to_string());
    unload_all_ollama_models(&base_url).await
}

#[tauri::command]
fn window_control(app: AppHandle, action: String) -> Result<bool, String> {
    let win = app
        .get_webview_window("main")
        .ok_or_else(|| "Không tìm thấy cửa sổ chính".to_string())?;
    match action.as_str() {
        "minimize" => {
            win.minimize().map_err(|e| e.to_string())?;
            Ok(false)
        }
        "toggle_maximize" => {
            let is_max = win.is_maximized().unwrap_or(false);
            if is_max {
                win.unmaximize().map_err(|e| e.to_string())?;
                Ok(false)
            } else {
                win.maximize().map_err(|e| e.to_string())?;
                Ok(true)
            }
        }
        "close" => {
            win.close().map_err(|e| e.to_string())?;
            Ok(false)
        }
        "start_dragging" => {
            win.start_dragging().map_err(|e| e.to_string())?;
            Ok(false)
        }
        _ => Err(format!("Hành động cửa sổ không hợp lệ: {action}")),
    }
}

// ---------------- Speech-to-text (Whisper) ----------------

#[tauri::command]
fn get_asr_status(
    state: State<'_, AppState>,
    model: Option<String>,
) -> Result<asr::AsrStatus, String> {
    let model = match model {
        Some(m) if !m.trim().is_empty() => m,
        _ => state.db.get_settings()?.asr_model,
    };
    Ok(asr::status(&state.models_dir, &model))
}

#[tauri::command]
async fn download_asr_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model: String,
) -> Result<asr::AsrStatus, String> {
    let dir = state.models_dir.clone();
    asr::download_model(&dir, &model, |done, total| {
        let _ = app.emit(
            "asr-download-progress",
            serde_json::json!({ "downloaded": done, "total": total }),
        );
    })
    .await
}

async fn run_transcription(
    state: &State<'_, AppState>,
    data: Vec<u8>,
    ext: Option<String>,
) -> Result<String, String> {
    let s = state.db.get_settings()?;
    let model_file = asr::model_path(&state.models_dir, &s.asr_model);
    let lang = s.asr_language.clone();
    tokio::task::spawn_blocking(move || {
        let samples = asr::decode_to_16k_mono(data, ext.as_deref())?;
        asr::transcribe_samples(&model_file, &samples, &lang)
    })
    .await
    .map_err(|e| format!("Tác vụ nhận dạng bị lỗi: {e}"))?
}

#[tauri::command]
async fn transcribe_audio_base64(
    state: State<'_, AppState>,
    data_base64: String,
    ext: Option<String>,
) -> Result<String, String> {
    use base64::Engine;
    let raw = data_base64
        .split_once(',')
        .map(|(_, b)| b.to_string())
        .unwrap_or(data_base64);
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(raw.trim())
        .map_err(|e| format!("Dữ liệu âm thanh không hợp lệ: {e}"))?;
    run_transcription(&state, bytes, ext).await
}

#[tauri::command]
async fn transcribe_audio_file(
    state: State<'_, AppState>,
    path: String,
) -> Result<String, String> {
    let ext = std::path::Path::new(&path)
        .extension()
        .map(|e| e.to_string_lossy().to_string());
    let bytes = std::fs::read(&path).map_err(|e| format!("Không đọc được tệp: {e}"))?;
    run_transcription(&state, bytes, ext).await
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let app_data = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from("."));
            let db_path = app_data.join("ai_local_studio.db");
            let db = Database::open(&db_path)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

            app.manage(AppState {
                models_dir: app_data.join("models"),
                db: Arc::new(db),
                chat_cancel: Arc::new(AtomicBool::new(false)),
                agent: Arc::new(AgentRuntime::default()),
                mcp: Arc::new(McpManager::default()),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            check_ollama,
            list_folders,
            create_folder,
            delete_folder,
            list_assistants,
            save_assistant,
            delete_assistant,
            list_conversations,
            create_conversation,
            update_conversation,
            delete_conversation,
            list_messages,
            clear_messages,
            send_chat_message,
            stop_chat_stream,
            attach_document_path,
            list_conversation_docs,
            delete_conversation_doc,
            list_monitors,
            list_windows,
            capture_screen_preview,
            list_agent_playbooks,
            save_agent_playbook,
            delete_agent_playbook,
            get_agent_playbook_draft,
            list_mcp_servers,
            save_mcp_server,
            delete_mcp_server,
            connect_mcp_server,
            disconnect_mcp_server,
            list_mcp_tools,
            start_pc_agent,
            approve_agent_step,
            guide_pc_agent,
            chat_pc_agent,
            clear_pc_agent_session,
            stop_pc_agent,
            get_app_info,
            check_app_updates,
            download_and_install_update,
            get_gpu_vram,
            unload_ollama_vram,
            window_control,
            get_asr_status,
            download_asr_model,
            transcribe_audio_base64,
            transcribe_audio_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running AI Local Studio");
}
