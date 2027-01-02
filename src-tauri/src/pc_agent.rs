use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Cursor;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{oneshot, Mutex};
use xcap::Monitor;

use crate::llm::{complete_non_streaming, LlmInputMessage};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorInfo {
    pub index: usize,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
    pub is_primary: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapturedScreen {
    pub monitor_index: usize,
    pub orig_width: u32,
    pub orig_height: u32,
    pub origin_x: i32,
    pub origin_y: i32,
    pub scaled_width: u32,
    pub scaled_height: u32,
    pub jpeg_base64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedAction {
    pub thought: String,
    pub action: String, // click | double_click | right_click | move | drag | type | hotkey | scroll | shell | wait | done | fail
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub to_x: Option<f64>,
    pub to_y: Option<f64>,
    pub text: Option<String>,
    pub press_enter: Option<bool>,
    pub keys: Option<Vec<String>>,
    pub delta_y: Option<i32>,
    pub command: Option<String>,
    pub ms: Option<u64>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepEvent {
    pub step: u32,
    pub status: String, // "pending" | "executed" | "skipped" | "done" | "error" | "stopped"
    pub thought: String,
    pub action_label: String,
    pub planned: Option<PlannedAction>,
    pub screen_x: Option<i32>,
    pub screen_y: Option<i32>,
    pub x_pct: Option<f64>,
    pub y_pct: Option<f64>,
    pub screenshot_b64: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentUserDecision {
    Approve,
    Skip,
    Guide(String),
    Stop,
}

pub struct AgentRuntime {
    pub running: Arc<AtomicBool>,
    pub stop_flag: Arc<AtomicBool>,
    pub pending_tx: Arc<Mutex<Option<oneshot::Sender<AgentUserDecision>>>>,
    pub pending_guidance: Arc<Mutex<Vec<String>>>,
    pub session_history: Arc<Mutex<Vec<String>>>,
}

impl Default for AgentRuntime {
    fn default() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            pending_tx: Arc::new(Mutex::new(None)),
            pending_guidance: Arc::new(Mutex::new(Vec::new())),
            session_history: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl AgentRuntime {
    pub async fn emergency_stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let mut guard = self.pending_tx.lock().await;
        if let Some(tx) = guard.take() {
            let _ = tx.send(AgentUserDecision::Stop);
        }
    }

    pub async fn resolve_decision(&self, decision: AgentUserDecision) -> Result<(), String> {
        if decision == AgentUserDecision::Stop {
            self.stop_flag.store(true, Ordering::SeqCst);
        }
        let mut guard = self.pending_tx.lock().await;
        if let Some(tx) = guard.take() {
            tx.send(decision)
                .map_err(|_| "Bước chờ xác nhận đã kết thúc".to_string())
        } else {
            Err("Hiện không có bước nào đang chờ xác nhận".to_string())
        }
    }

    /// Inject user guidance mid-run. If awaiting approval, wakes it immediately with Guide(note);
    /// otherwise queues it for the next step. Returns true if applied immediately.
    pub async fn push_guidance(&self, note: String) -> bool {
        let trimmed = note.trim().to_string();
        if trimmed.is_empty() {
            return false;
        }
        let mut guard = self.pending_tx.lock().await;
        if let Some(tx) = guard.take() {
            let _ = tx.send(AgentUserDecision::Guide(trimmed));
            return true;
        }
        drop(guard);
        let mut q = self.pending_guidance.lock().await;
        q.push(trimmed);
        false
    }

    pub async fn drain_guidance(&self) -> Vec<String> {
        let mut q = self.pending_guidance.lock().await;
        std::mem::take(&mut *q)
    }

    pub async fn append_session_history(&self, entry: String) {
        let mut hist = self.session_history.lock().await;
        hist.push(entry);
        if hist.len() > 30 {
            let excess = hist.len() - 30;
            hist.drain(0..excess);
        }
    }

    pub async fn snapshot_session_history(&self) -> Vec<String> {
        self.session_history.lock().await.clone()
    }

    pub async fn replace_session_history(&self, mut entries: Vec<String>) {
        if entries.len() > 30 {
            let excess = entries.len() - 30;
            entries.drain(0..excess);
        }
        let mut hist = self.session_history.lock().await;
        *hist = entries;
    }

    pub async fn clear_session(&self) {
        self.session_history.lock().await.clear();
        self.pending_guidance.lock().await.clear();
    }
}

pub fn list_monitors() -> Result<Vec<MonitorInfo>, String> {
    let monitors = Monitor::all().map_err(|e| format!("Không thể lấy danh sách màn hình: {e}"))?;
    let mut result = Vec::new();
    for (idx, m) in monitors.into_iter().enumerate() {
        let name = m.name().unwrap_or_else(|_| format!("Màn hình {}", idx + 1));
        let width = m.width().unwrap_or(1920);
        let height = m.height().unwrap_or(1080);
        let x = m.x().unwrap_or(0);
        let y = m.y().unwrap_or(0);
        let is_primary = m.is_primary().unwrap_or(idx == 0);
        result.push(MonitorInfo {
            index: idx,
            name,
            width,
            height,
            x,
            y,
            is_primary,
        });
    }
    Ok(result)
}

pub fn capture_monitor(monitor_index: usize, max_width: u32) -> Result<CapturedScreen, String> {
    let monitors = Monitor::all().map_err(|e| format!("Không thể truy cập màn hình: {e}"))?;
    if monitors.is_empty() {
        return Err("Không phát hiện màn hình nào để chụp".to_string());
    }
    let idx = monitor_index.min(monitors.len() - 1);
    let monitor = &monitors[idx];

    let orig_width = monitor.width().unwrap_or(1920);
    let orig_height = monitor.height().unwrap_or(1080);
    let origin_x = monitor.x().unwrap_or(0);
    let origin_y = monitor.y().unwrap_or(0);

    let rgba = monitor
        .capture_image()
        .map_err(|e| format!("Lỗi chụp màn hình #{idx}: {e}"))?;

    let dyn_img = DynamicImage::ImageRgba8(rgba);
    let limit = max_width.clamp(640, 1920);
    let resized = if dyn_img.width() > limit {
        let new_h = ((dyn_img.height() as f64) * (limit as f64) / (dyn_img.width() as f64))
            .round()
            .max(1.0) as u32;
        dyn_img.resize_exact(limit, new_h, FilterType::Triangle)
    } else {
        dyn_img
    };

    let scaled_width = resized.width();
    let scaled_height = resized.height();
    let rgb = resized.to_rgb8();

    let mut jpeg_bytes = Vec::new();
    {
        let mut cursor = Cursor::new(&mut jpeg_bytes);
        let mut encoder = JpegEncoder::new_with_quality(&mut cursor, 78);
        encoder
            .encode(
                rgb.as_raw(),
                scaled_width,
                scaled_height,
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|e| format!("Lỗi nén JPEG ảnh màn hình: {e}"))?;
    }

    Ok(CapturedScreen {
        monitor_index: idx,
        orig_width,
        orig_height,
        origin_x,
        origin_y,
        scaled_width,
        scaled_height,
        jpeg_base64: BASE64.encode(&jpeg_bytes),
    })
}

/// Map normalized Qwen3-VL coordinate [0..1000] to actual screen pixel coordinate.
pub fn norm_to_screen(norm: f64, origin: i32, span: u32) -> i32 {
    let clamped = norm.clamp(0.0, 1000.0);
    origin + ((clamped / 1000.0) * (span.max(1) as f64)).round() as i32
}

pub fn norm_to_percent(norm: f64) -> f64 {
    (norm.clamp(0.0, 1000.0) / 10.0 * 100.0).round() / 100.0
}

pub fn describe_action(plan: &PlannedAction) -> String {
    match plan.action.as_str() {
        "click" => format!(
            "Click chuột trái tại ({:.0}, {:.0})",
            plan.x.unwrap_or(0.0),
            plan.y.unwrap_or(0.0)
        ),
        "double_click" => format!(
            "Double-click tại ({:.0}, {:.0})",
            plan.x.unwrap_or(0.0),
            plan.y.unwrap_or(0.0)
        ),
        "right_click" => format!(
            "Click chuột phải tại ({:.0}, {:.0})",
            plan.x.unwrap_or(0.0),
            plan.y.unwrap_or(0.0)
        ),
        "move" => format!(
            "Di chuyển chuột tới ({:.0}, {:.0})",
            plan.x.unwrap_or(0.0),
            plan.y.unwrap_or(0.0)
        ),
        "drag" => format!(
            "Kéo thả từ ({:.0}, {:.0}) tới ({:.0}, {:.0})",
            plan.x.unwrap_or(0.0),
            plan.y.unwrap_or(0.0),
            plan.to_x.unwrap_or(0.0),
            plan.to_y.unwrap_or(0.0)
        ),
        "type" => format!(
            "Gõ văn bản: \"{}\"{}",
            plan.text.as_deref().unwrap_or(""),
            if plan.press_enter.unwrap_or(false) {
                " + Enter"
            } else {
                ""
            }
        ),
        "hotkey" => format!(
            "Tổ hợp phím: {}",
            plan.keys
                .as_ref()
                .map(|k| k.join(" + "))
                .unwrap_or_default()
        ),
        "scroll" => format!("Cuộn chuột delta_y = {}", plan.delta_y.unwrap_or(3)),
        "shell" => format!("Chạy lệnh Shell: {}", plan.command.as_deref().unwrap_or("")),
        "wait" => format!("Chờ {} ms", plan.ms.unwrap_or(1000)),
        "done" => format!(
            "Hoàn thành: {}",
            plan.summary.as_deref().unwrap_or("Đã xong tác vụ")
        ),
        "fail" => format!(
            "Không thể tiếp tục: {}",
            plan.summary.as_deref().unwrap_or("Bị chặn")
        ),
        other => format!("Hành động: {other}"),
    }
}

/// Extract a PlannedAction JSON from raw Qwen3-VL model output (handles <think> tags, markdown code blocks, coordinate arrays).
pub fn parse_planned_action(raw: &str) -> Result<PlannedAction, String> {
    // Strip optional <think>...</think> blocks
    let cleaned = if let Some(end_idx) = raw.rfind("</think>") {
        &raw[end_idx + "</think>".len()..]
    } else {
        raw
    };

    let json_str = extract_json_object(cleaned)
        .ok_or_else(|| format!("Model không trả về JSON hợp lệ. Phản hồi: {}", cleaned.trim()))?;

    let v: Value = serde_json::from_str(&json_str)
        .map_err(|e| format!("Lỗi phân tích JSON hành động: {e}\nNội dung: {json_str}"))?;

    let raw_action = v
        .get("action")
        .and_then(|a| a.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let action = match raw_action.as_str() {
        "left_click" | "click" => "click".to_string(),
        "double_click" | "dblclick" => "double_click".to_string(),
        "right_click" => "right_click".to_string(),
        "move" | "hover" | "mouse_move" => "move".to_string(),
        "drag" | "left_click_drag" => "drag".to_string(),
        "type" | "type_text" | "write" => "type".to_string(),
        "hotkey" | "key" | "press" => "hotkey".to_string(),
        "scroll" => "scroll".to_string(),
        "shell" | "cmd" | "powershell" => "shell".to_string(),
        "wait" | "sleep" => "wait".to_string(),
        "done" | "finish" | "finished" => "done".to_string(),
        "fail" | "error" | "abort" => "fail".to_string(),
        "" => return Err("JSON thiếu trường 'action'".to_string()),
        other => other.to_string(),
    };

    // Support both { "x": 500, "y": 300 } and { "coordinate": [500, 300] }
    let mut x = v.get("x").and_then(|n| n.as_f64());
    let mut y = v.get("y").and_then(|n| n.as_f64());
    if (x.is_none() || y.is_none()) && v.get("coordinate").is_some() {
        if let Some(arr) = v.get("coordinate").and_then(|c| c.as_array()) {
            if arr.len() >= 2 {
                x = arr[0].as_f64();
                y = arr[1].as_f64();
            }
        }
    }

    let to_x = v.get("to_x").and_then(|n| n.as_f64());
    let to_y = v.get("to_y").and_then(|n| n.as_f64());

    // Support keys as array ["ctrl", "c"] or string "ctrl+c"
    let keys = if let Some(arr) = v.get("keys").and_then(|k| k.as_array()) {
        Some(
            arr.iter()
                .filter_map(|item| item.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect(),
        )
    } else if let Some(s) = v
        .get("keys")
        .or_else(|| v.get("hotkey"))
        .or_else(|| v.get("key"))
        .and_then(|k| k.as_str())
    {
        let parts: Vec<String> = s
            .split('+')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            None
        } else {
            Some(parts)
        }
    } else {
        None
    };

    Ok(PlannedAction {
        thought: v
            .get("thought")
            .or_else(|| v.get("reason"))
            .and_then(|t| t.as_str())
            .unwrap_or("Đang phân tích màn hình...")
            .to_string(),
        action,
        x,
        y,
        to_x,
        to_y,
        text: v.get("text").and_then(|t| t.as_str()).map(|s| s.to_string()),
        press_enter: v.get("press_enter").and_then(|b| b.as_bool()),
        keys,
        delta_y: v
            .get("delta_y")
            .or_else(|| v.get("delta"))
            .and_then(|n| n.as_i64())
            .map(|n| n as i32),
        command: v
            .get("command")
            .and_then(|c| c.as_str())
            .map(|s| s.to_string()),
        ms: v.get("ms").and_then(|n| n.as_u64()),
        summary: v
            .get("summary")
            .or_else(|| v.get("message"))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string()),
    })
}

fn extract_json_object(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let start = input.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;

    for i in start..bytes.len() {
        let ch = bytes[i] as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(input[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

fn map_key_name(raw: &str) -> Option<Key> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ctrl" | "control" => Some(Key::Control),
        "alt" | "option" => Some(Key::Alt),
        "shift" => Some(Key::Shift),
        "win" | "meta" | "super" | "cmd" | "command" => Some(Key::Meta),
        "enter" | "return" => Some(Key::Return),
        "tab" => Some(Key::Tab),
        "esc" | "escape" => Some(Key::Escape),
        "backspace" | "bksp" => Some(Key::Backspace),
        "delete" | "del" => Some(Key::Delete),
        "space" => Some(Key::Space),
        "up" | "arrowup" => Some(Key::UpArrow),
        "down" | "arrowdown" => Some(Key::DownArrow),
        "left" | "arrowleft" => Some(Key::LeftArrow),
        "right" | "arrowright" => Some(Key::RightArrow),
        "home" => Some(Key::Home),
        "end" => Some(Key::End),
        "pageup" | "pgup" => Some(Key::PageUp),
        "pagedown" | "pgdn" => Some(Key::PageDown),
        "f1" => Some(Key::F1),
        "f2" => Some(Key::F2),
        "f3" => Some(Key::F3),
        "f4" => Some(Key::F4),
        "f5" => Some(Key::F5),
        "f6" => Some(Key::F6),
        "f7" => Some(Key::F7),
        "f8" => Some(Key::F8),
        "f9" => Some(Key::F9),
        "f10" => Some(Key::F10),
        "f11" => Some(Key::F11),
        "f12" => Some(Key::F12),
        other => {
            let mut chars = other.chars();
            let first = chars.next()?;
            if chars.next().is_none() {
                Some(Key::Unicode(first))
            } else {
                None
            }
        }
    }
}

pub fn execute_planned_action(
    plan: &PlannedAction,
    screen: &CapturedScreen,
    allow_shell: bool,
) -> Result<String, String> {
    if plan.action == "wait" {
        let ms = plan.ms.unwrap_or(1000).min(10_000);
        std::thread::sleep(std::time::Duration::from_millis(ms));
        return Ok(format!("Đã chờ {ms} ms"));
    }

    if plan.action == "shell" {
        if !allow_shell {
            return Err(
                "Hành động chạy lệnh Shell đang bị tắt trong Cài đặt an toàn (Hãy bật 'Cho phép chạy lệnh Shell' nếu bạn muốn dùng)."
                    .to_string(),
            );
        }
        let cmd_str = plan
            .command
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Thiếu nội dung lệnh Shell".to_string())?;

        #[cfg(target_os = "windows")]
        let output = Command::new("powershell")
            .args(["-NoProfile", "-Command", cmd_str])
            .output()
            .map_err(|e| format!("Lỗi chạy PowerShell: {e}"))?;

        #[cfg(not(target_os = "windows"))]
        let output = Command::new("sh")
            .args(["-c", cmd_str])
            .output()
            .map_err(|e| format!("Lỗi chạy shell: {e}"))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let mut combined = format!("{stdout}{stderr}").trim().to_string();
        if combined.chars().count() > 600 {
            combined = format!("{}...", combined.chars().take(600).collect::<String>());
        }
        return Ok(format!(
            "Shell exit={}: {}",
            output.status.code().unwrap_or(-1),
            if combined.is_empty() {
                "(không có output)"
            } else {
                &combined
            }
        ));
    }

    let mut enigo = Enigo::new(&Settings::default())
        .map_err(|e| format!("Không thể khởi tạo điều khiển chuột/bàn phím (enigo): {e}"))?;

    match plan.action.as_str() {
        "click" | "double_click" | "right_click" | "move" => {
            let nx = plan.x.ok_or("Thiếu tọa độ x")?;
            let ny = plan.y.ok_or("Thiếu tọa độ y")?;
            let sx = norm_to_screen(nx, screen.origin_x, screen.orig_width);
            let sy = norm_to_screen(ny, screen.origin_y, screen.orig_height);

            enigo
                .move_mouse(sx, sy, Coordinate::Abs)
                .map_err(|e| format!("Lỗi di chuyển chuột: {e}"))?;
            std::thread::sleep(std::time::Duration::from_millis(60));

            match plan.action.as_str() {
                "click" => {
                    enigo
                        .button(Button::Left, Direction::Click)
                        .map_err(|e| format!("Lỗi click chuột trái: {e}"))?;
                    Ok(format!("Đã click chuột trái tại ({sx}, {sy})"))
                }
                "double_click" => {
                    enigo
                        .button(Button::Left, Direction::Click)
                        .map_err(|e| format!("Lỗi double-click: {e}"))?;
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    enigo
                        .button(Button::Left, Direction::Click)
                        .map_err(|e| format!("Lỗi double-click: {e}"))?;
                    Ok(format!("Đã double-click tại ({sx}, {sy})"))
                }
                "right_click" => {
                    enigo
                        .button(Button::Right, Direction::Click)
                        .map_err(|e| format!("Lỗi click chuột phải: {e}"))?;
                    Ok(format!("Đã click chuột phải tại ({sx}, {sy})"))
                }
                _ => Ok(format!("Đã di chuyển chuột tới ({sx}, {sy})")),
            }
        }
        "drag" => {
            let sx = norm_to_screen(plan.x.ok_or("Thiếu x")?, screen.origin_x, screen.orig_width);
            let sy = norm_to_screen(plan.y.ok_or("Thiếu y")?, screen.origin_y, screen.orig_height);
            let tx = norm_to_screen(
                plan.to_x.ok_or("Thiếu to_x")?,
                screen.origin_x,
                screen.orig_width,
            );
            let ty = norm_to_screen(
                plan.to_y.ok_or("Thiếu to_y")?,
                screen.origin_y,
                screen.orig_height,
            );

            enigo
                .move_mouse(sx, sy, Coordinate::Abs)
                .map_err(|e| format!("Lỗi drag move: {e}"))?;
            std::thread::sleep(std::time::Duration::from_millis(50));
            enigo
                .button(Button::Left, Direction::Press)
                .map_err(|e| format!("Lỗi drag press: {e}"))?;
            std::thread::sleep(std::time::Duration::from_millis(80));
            enigo
                .move_mouse(tx, ty, Coordinate::Abs)
                .map_err(|e| format!("Lỗi drag to: {e}"))?;
            std::thread::sleep(std::time::Duration::from_millis(80));
            enigo
                .button(Button::Left, Direction::Release)
                .map_err(|e| format!("Lỗi drag release: {e}"))?;
            Ok(format!("Đã kéo thả từ ({sx},{sy}) tới ({tx},{ty})"))
        }
        "type" => {
            let text = plan.text.as_deref().unwrap_or("");
            if !text.is_empty() {
                enigo
                    .text(text)
                    .map_err(|e| format!("Lỗi gõ văn bản: {e}"))?;
            }
            if plan.press_enter.unwrap_or(false) {
                std::thread::sleep(std::time::Duration::from_millis(60));
                enigo
                    .key(Key::Return, Direction::Click)
                    .map_err(|e| format!("Lỗi nhấn Enter: {e}"))?;
            }
            Ok(format!("Đã gõ \"{text}\""))
        }
        "hotkey" => {
            let key_names = plan
                .keys
                .as_ref()
                .filter(|k| !k.is_empty())
                .ok_or("Thiếu danh sách phím cho hotkey")?;

            let mut mapped = Vec::new();
            for name in key_names {
                let k = map_key_name(name)
                    .ok_or_else(|| format!("Không nhận diện được phím: '{name}'"))?;
                mapped.push(k);
            }

            if mapped.len() == 1 {
                enigo
                    .key(mapped[0], Direction::Click)
                    .map_err(|e| format!("Lỗi nhấn phím: {e}"))?;
            } else {
                for &k in &mapped[..mapped.len() - 1] {
                    enigo
                        .key(k, Direction::Press)
                        .map_err(|e| format!("Lỗi giữ phím modifier: {e}"))?;
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
                enigo
                    .key(*mapped.last().unwrap(), Direction::Click)
                    .map_err(|e| format!("Lỗi nhấn phím chính: {e}"))?;
                std::thread::sleep(std::time::Duration::from_millis(40));
                for &k in mapped[..mapped.len() - 1].iter().rev() {
                    let _ = enigo.key(k, Direction::Release);
                }
            }
            Ok(format!("Đã bấm tổ hợp phím {}", key_names.join(" + ")))
        }
        "scroll" => {
            if let (Some(nx), Some(ny)) = (plan.x, plan.y) {
                let sx = norm_to_screen(nx, screen.origin_x, screen.orig_width);
                let sy = norm_to_screen(ny, screen.origin_y, screen.orig_height);
                let _ = enigo.move_mouse(sx, sy, Coordinate::Abs);
            }
            let dy = plan.delta_y.unwrap_or(3).clamp(-20, 20);
            enigo
                .scroll(dy, Axis::Vertical)
                .map_err(|e| format!("Lỗi cuộn chuột: {e}"))?;
            Ok(format!("Đã cuộn chuột {dy}"))
        }
        "done" | "fail" => Ok(plan.summary.clone().unwrap_or_default()),
        other => Err(format!("Hành động chưa được hỗ trợ: {other}")),
    }
}

pub async fn request_next_agent_action(
    base_url: &str,
    model: &str,
    timeout_secs: u64,
    goal: &str,
    step: u32,
    max_steps: u32,
    history: &[String],
    screen: &CapturedScreen,
    allow_shell: bool,
) -> Result<PlannedAction, String> {
    let os_name = std::env::consts::OS;
    let shell_clause = if allow_shell {
        r#"- {"thought":"...","action":"shell","command":"lệnh PowerShell/bash"}"#
    } else {
        "(KHÔNG dùng action 'shell' vì người dùng đang tắt quyền Shell)"
    };

    let system_prompt = format!(
        r#"Bạn là PC GUI Agent (kết hợp UI-TARS / OpenClaw) điều khiển máy tính hệ điều hành {os_name}.
Quan sát ảnh chụp màn hình hiện tại và chọn ĐÚNG 1 hành động tiếp theo để hoàn thành mục tiêu của người dùng.

QUY TẮC TỌA ĐỘ & CHỈ DẪN:
- Tất cả tọa độ x, y PHẢI dùng hệ quy chuẩn chuẩn hóa từ 0 đến 1000 (0,0 là góc trên trái; 1000,1000 là góc dưới phải của ảnh màn hình).
- Phải nhắm chính xác vào tâm nút bấm / ô nhập liệu nhìn thấy trong ảnh.
- ƯU TIÊN TUYỆT ĐỐI mọi dòng `[CHỈ DẪN TỪ NGƯỜI DÙNG]`, `[NGƯỜI DÙNG CHỈNH HƯỚNG]`, hoặc kế hoạch đã thống nhất trong lịch sử. Nếu người dùng bảo không làm một thao tác hoặc chỉ rõ vị trí/cách làm khác, PHẢI làm theo ngay.

CHỈ TRẢ VỀ ĐÚNG 1 ĐỐI TƯỢNG JSON DUY NHẤT (không bọc text thừa), chọn 1 trong các mẫu sau:
- {{"thought":"Lý do ngắn gọn bằng tiếng Việt","action":"click","x":500,"y":300}}
- {{"thought":"...","action":"double_click","x":500,"y":300}}
- {{"thought":"...","action":"right_click","x":500,"y":300}}
- {{"thought":"...","action":"drag","x":200,"y":200,"to_x":600,"to_y":400}}
- {{"thought":"...","action":"type","text":"nội dung cần gõ","press_enter":true}}
- {{"thought":"...","action":"hotkey","keys":["ctrl","l"]}}
- {{"thought":"...","action":"scroll","x":500,"y":500,"delta_y":5}}
- {{"thought":"...","action":"wait","ms":1200}}
{shell_clause}
- {{"thought":"Đã hoàn thành mục tiêu","action":"done","summary":"Tóm tắt kết quả ngắn gọn"}}
- {{"thought":"Không thể thực hiện vì...","action":"fail","summary":"Lý do cụ thể"}}"#
    );

    let history_block = if history.is_empty() {
        "Chưa thực hiện bước nào.".to_string()
    } else {
        history.join("\n")
    };

    let user_text = format!(
        "MỤC TIÊU: {goal}\nBƯỚC HIỆN TẠI: {step}/{max_steps}\nĐỘ PHÂN GIẢI MÀN HÌNH THỰC: {}x{}\nLỊCH SỬ CÁC BƯỚC & HƯỚNG DẪN:\n{history_block}\n\nHãy nhìn ảnh màn hình hiện tại và trả về JSON cho hành động tiếp theo.",
        screen.orig_width, screen.orig_height
    );

    let messages = vec![
        LlmInputMessage {
            role: "system".to_string(),
            text: system_prompt,
            images: vec![],
        },
        LlmInputMessage {
            role: "user".to_string(),
            text: user_text,
            images: vec![format!("data:image/jpeg;base64,{}", screen.jpeg_base64)],
        },
    ];

    let raw = complete_non_streaming(base_url, model, &messages, 0.1, timeout_secs).await?;
    parse_planned_action(&raw)
}

/// Interactive planning/discussion chat with the PC Agent before or between task runs.
pub async fn chat_with_pc_agent(
    base_url: &str,
    model: &str,
    timeout_secs: u64,
    user_message: &str,
    history: &[String],
    screen: Option<&CapturedScreen>,
    allow_shell: bool,
) -> Result<String, String> {
    let os_name = std::env::consts::OS;
    let shell_note = if allow_shell {
        "ĐANG BẬT (có thể dùng lệnh PowerShell/CMD khi chạy)"
    } else {
        "Đang tắt (chỉ dùng chuột/bàn phím; nếu cần PowerShell hãy nhắc người dùng bật 'Cho phép Shell')"
    };

    let system_prompt = format!(
        r#"Bạn là trợ lý lập kế hoạch và điều phối cho PC GUI Agent trên hệ điều hành {os_name}.
Người dùng đang trao đổi trực tiếp với bạn để giao việc cụ thể, thống nhất cách làm, hoặc hỏi về màn hình hiện tại TRƯỚC hoặc GIỮA các lần chạy Agent.

Khả năng hiện có của PC Agent:
- Chuột: click, double-click, click phải, di chuyển, kéo thả, cuộn trang.
- Bàn phím: gõ văn bản, tổ hợp phím (Win+R, Ctrl+L, Ctrl+C, Alt+Tab...).
- Chờ tải trang/app (wait).
- Quyền Shell: {shell_note}.

Hướng dẫn trả lời:
- Trả lời ngắn gọn, rõ ràng bằng tiếng Việt.
- Nếu người dùng nêu một công việc cụ thể, hãy:
  1. Tóm tắt nhanh kế hoạch từng bước (3–6 bước ngắn gọn) mà Agent sẽ thực hiện.
  2. Hỏi lại tối đa 1–2 câu nếu thiếu thông tin quan trọng (ví dụ tên file, đường dẫn, trang web cụ thể).
  3. Gợi ý người dùng bấm "▶ Chạy PC Agent" khi đã đồng ý kế hoạch.
- KHÔNG trả về JSON hành động ở chế độ trò chuyện này."#
    );

    let history_block = if history.is_empty() {
        "Chưa có lịch sử phiên này.".to_string()
    } else {
        history.join("\n")
    };

    let mut user_text = format!(
        "NGỮ CẢNH PHIÊN LÀM VIỆC HIỆN TẠI:\n{history_block}\n\nTIN NHẮN CỦA NGƯỜI DÙNG:\n{user_message}"
    );
    let mut images = Vec::new();
    if let Some(s) = screen {
        user_text.push_str(&format!(
            "\n\n(Đính kèm ảnh chụp màn hình hiện tại {}x{} để bạn quan sát trực tiếp.)",
            s.orig_width, s.orig_height
        ));
        images.push(format!("data:image/jpeg;base64,{}", s.jpeg_base64));
    }

    let messages = vec![
        LlmInputMessage {
            role: "system".to_string(),
            text: system_prompt,
            images: vec![],
        },
        LlmInputMessage {
            role: "user".to_string(),
            text: user_text,
            images,
        },
    ];

    let raw = complete_non_streaming(base_url, model, &messages, 0.3, timeout_secs).await?;
    let cleaned = if let Some(end_idx) = raw.rfind("</think>") {
        raw[end_idx + "</think>".len()..].trim().to_string()
    } else {
        raw.trim().to_string()
    };
    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_to_screen_mapping() {
        // 1920x1080 primary monitor at (0, 0)
        assert_eq!(norm_to_screen(500.0, 0, 1920), 960);
        assert_eq!(norm_to_screen(500.0, 0, 1080), 540);
        assert_eq!(norm_to_screen(0.0, 0, 1920), 0);
        assert_eq!(norm_to_screen(1000.0, 0, 1920), 1920);
        // Secondary monitor offset at x = 1920
        assert_eq!(norm_to_screen(250.0, 1920, 1920), 2400);
        // Out of bounds clamped cleanly
        assert_eq!(norm_to_screen(1400.0, 0, 1920), 1920);
        assert_eq!(norm_to_screen(-50.0, 0, 1920), 0);
    }

    #[test]
    fn test_parse_action_with_think_and_fence() {
        let raw = r#"<think>Tôi thấy nút Tìm kiếm ở giữa trên.</think>
```json
{
  "thought": "Bấm vào thanh địa chỉ trình duyệt",
  "action": "left_click",
  "coordinate": [482, 68]
}
```"#;
        let parsed = parse_planned_action(raw).expect("parse planned action");
        assert_eq!(parsed.action, "click");
        assert_eq!(parsed.x, Some(482.0));
        assert_eq!(parsed.y, Some(68.0));
        assert!(parsed.thought.contains("thanh địa chỉ"));
    }

    #[test]
    fn test_parse_hotkey_string_alias() {
        let raw = r#"{"thought":"Mở hộp thoại Run","action":"hotkey","keys":"win+r"}"#;
        let parsed = parse_planned_action(raw).expect("parse hotkey");
        assert_eq!(parsed.action, "hotkey");
        assert_eq!(parsed.keys, Some(vec!["win".to_string(), "r".to_string()]));
    }

    #[tokio::test]
    async fn test_emergency_stop_wakes_pending_approval() {
        let runtime = AgentRuntime::default();
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = runtime.pending_tx.lock().await;
            *guard = Some(tx);
        }
        runtime.emergency_stop().await;
        assert!(runtime.stop_flag.load(Ordering::SeqCst));
        let decision = rx.await.expect("receiver should wake with Stop");
        assert_eq!(decision, AgentUserDecision::Stop);
    }

    #[tokio::test]
    async fn test_push_guidance_wakes_pending_and_queues_otherwise() {
        let runtime = AgentRuntime::default();
        // When not awaiting approval, guidance is queued
        let immediate = runtime
            .push_guidance("Cuộn xuống thêm 1 chút".to_string())
            .await;
        assert!(!immediate);
        let drained = runtime.drain_guidance().await;
        assert_eq!(drained, vec!["Cuộn xuống thêm 1 chút".to_string()]);

        // When awaiting approval, guidance immediately wakes receiver
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = runtime.pending_tx.lock().await;
            *guard = Some(tx);
        }
        let immediate2 = runtime
            .push_guidance("Bấm vào nút góc trên phải".to_string())
            .await;
        assert!(immediate2);
        let decision = rx.await.expect("receiver should wake with Guide");
        assert_eq!(
            decision,
            AgentUserDecision::Guide("Bấm vào nút góc trên phải".to_string())
        );
    }
}
