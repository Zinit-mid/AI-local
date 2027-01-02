use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Cursor;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{oneshot, Mutex};
use xcap::{Monitor, Window};

use crate::llm::{complete_non_streaming, LlmInputMessage};
use crate::mcp::{format_mcp_tools_for_prompt, McpToolInfo};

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
pub struct WindowInfo {
    pub id: u32,
    pub pid: u32,
    pub app_name: String,
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiElement {
    pub id: usize,
    pub name: String,
    pub control_type: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub center_x: i32,
    pub center_y: i32,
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
    #[serde(default)]
    pub target_window_title: Option<String>,
    #[serde(default)]
    pub ui_elements: Vec<UiElement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedAction {
    pub thought: String,
    pub action: String, // click | click_element | double_click | right_click | move | drag | type | hotkey | scroll | shell | mcp_tool | wait | done | fail
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub to_x: Option<f64>,
    pub to_y: Option<f64>,
    pub element_id: Option<usize>,
    pub text: Option<String>,
    pub press_enter: Option<bool>,
    pub keys: Option<Vec<String>>,
    pub delta_y: Option<i32>,
    pub command: Option<String>,
    pub server: Option<String>,
    pub tool: Option<String>,
    pub arguments: Option<Value>,
    pub ms: Option<u64>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepEvent {
    pub step: u32,
    pub status: String, // "pending" | "executed" | "skipped" | "guided" | "done" | "error" | "stopped"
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

pub fn build_playbook_draft_from_history(history: &[String]) -> String {
    let mut lines = Vec::new();
    for entry in history {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains("=> THÀNH CÔNG")
            || trimmed.starts_with("[CHỈ DẪN TỪ NGƯỜI DÙNG]")
            || trimmed.contains("[NGƯỜI DÙNG CHỈNH HƯỚNG]")
            || trimmed.starts_with("[TRAO ĐỔI - NGƯỜI DÙNG]")
        {
            lines.push(format!("- {trimmed}"));
        }
    }
    lines.join("\n")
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

pub fn list_windows() -> Result<Vec<WindowInfo>, String> {
    let windows = Window::all().map_err(|e| format!("Không thể lấy danh sách cửa sổ: {e}"))?;
    let mut result = Vec::new();
    for w in windows {
        if w.is_minimized().unwrap_or(false) {
            continue;
        }
        let title = w.title().unwrap_or_default().trim().to_string();
        if title.is_empty() || title.contains("AI Local Studio") {
            continue;
        }
        let width = w.width().unwrap_or(0);
        let height = w.height().unwrap_or(0);
        if width < 140 || height < 90 {
            continue;
        }
        let app_name = w.app_name().unwrap_or_default();
        result.push(WindowInfo {
            id: w.id().unwrap_or(0),
            pid: w.pid().unwrap_or(0),
            app_name,
            title,
            width,
            height,
            x: w.x().unwrap_or(0),
            y: w.y().unwrap_or(0),
        });
        if result.len() >= 30 {
            break;
        }
    }
    Ok(result)
}

#[cfg(target_os = "windows")]
pub fn collect_ui_elements(
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    target_pid: Option<u32>,
) -> Vec<UiElement> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x08000000;

    let pid_clause = if let Some(pid) = target_pid {
        format!(
            "$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, [int]{pid}); $root = [System.Windows.Automation.AutomationElement]::RootElement.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond);"
        )
    } else {
        "$root = [System.Windows.Automation.AutomationElement]::FocusedElement; while ($root -ne $null) { $p = [System.Windows.Automation.TreeWalker]::ControlViewWalker.GetParent($root); if ($p -eq $null -or $p.Equals([System.Windows.Automation.AutomationElement]::RootElement)) { break }; $root = $p }".to_string()
    };

    let ps_script = format!(
        r#"
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
{pid_clause}
if ($root -eq $null) {{ Write-Output '[]'; exit 0 }}
$minX = {origin_x}; $minY = {origin_y}; $maxX = {max_x}; $maxY = {max_y}
$allowed = @('Button','Edit','MenuItem','TabItem','Hyperlink','CheckBox','RadioButton','ComboBox','ListItem','TreeItem','SplitButton')
$all = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
$out = @()
$idx = 1
for ($i = 0; $i -lt $all.Count -and $out.Count -lt 42; $i++) {{
  $el = $all.Item($i)
  if ($el.Current.IsOffscreen -or -not $el.Current.IsEnabled) {{ continue }}
  $ct = $el.Current.ControlType.ProgrammaticName -replace '^ControlType\.',''
  if ($allowed -notcontains $ct) {{ continue }}
  $r = $el.Current.BoundingRectangle
  if ([double]::IsInfinity($r.X) -or [double]::IsNaN($r.X) -or $r.Width -lt 10 -or $r.Height -lt 10) {{ continue }}
  $cx = [int][Math]::Round($r.X + $r.Width / 2)
  $cy = [int][Math]::Round($r.Y + $r.Height / 2)
  if ($cx -lt $minX -or $cx -gt $maxX -or $cy -lt $minY -or $cy -gt $maxY) {{ continue }}
  $nm = ($el.Current.Name -replace '\s+',' ').Trim()
  if ($nm.Length -gt 48) {{ $nm = $nm.Substring(0, 48) }}
  $out += [PSCustomObject]@{{
    id = $idx
    name = $nm
    control_type = $ct
    x = [int][Math]::Round($r.X)
    y = [int][Math]::Round($r.Y)
    width = [int][Math]::Round($r.Width)
    height = [int][Math]::Round($r.Height)
    center_x = $cx
    center_y = $cy
  }}
  $idx++
}}
if ($out.Count -eq 0) {{ Write-Output '[]' }} else {{ $out | ConvertTo-Json -Compress -AsArray }}
"#,
        pid_clause = pid_clause,
        origin_x = origin_x,
        origin_y = origin_y,
        max_x = origin_x + width as i32,
        max_y = origin_y + height as i32
    );

    let Ok(output) = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    else {
        return Vec::new();
    };

    if !output.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    serde_json::from_str::<Vec<UiElement>>(trimmed).unwrap_or_default()
}

#[cfg(not(target_os = "windows"))]
pub fn collect_ui_elements(
    _origin_x: i32,
    _origin_y: i32,
    _width: u32,
    _height: u32,
    _target_pid: Option<u32>,
) -> Vec<UiElement> {
    Vec::new()
}

/// Tiny 3x5 bitmap font for digits 0-9 used to draw Set-of-Mark (SoM) badges without external font crates.
fn digit_glyph_3x5(d: u8) -> [u8; 5] {
    match d {
        0 => [0b111, 0b101, 0b101, 0b101, 0b111],
        1 => [0b010, 0b110, 0b010, 0b010, 0b111],
        2 => [0b111, 0b001, 0b111, 0b100, 0b111],
        3 => [0b111, 0b001, 0b111, 0b001, 0b111],
        4 => [0b101, 0b101, 0b111, 0b001, 0b001],
        5 => [0b111, 0b100, 0b111, 0b001, 0b111],
        6 => [0b111, 0b100, 0b111, 0b101, 0b111],
        7 => [0b111, 0b001, 0b001, 0b010, 0b010],
        8 => [0b111, 0b101, 0b111, 0b101, 0b111],
        9 => [0b111, 0b101, 0b111, 0b001, 0b111],
        _ => [0; 5],
    }
}

pub fn draw_som_overlay(
    img: &mut RgbImage,
    origin_x: i32,
    origin_y: i32,
    orig_width: u32,
    orig_height: u32,
    elements: &[UiElement],
) {
    let sw = img.width() as f64;
    let sh = img.height() as f64;
    let ow = orig_width.max(1) as f64;
    let oh = orig_height.max(1) as f64;
    let border_col = Rgb([239, 68, 68]);
    let badge_bg = Rgb([220, 38, 38]);
    let text_col = Rgb([255, 255, 255]);

    for el in elements {
        let rx0 = (((el.x - origin_x) as f64) / ow * sw).round() as i32;
        let ry0 = (((el.y - origin_y) as f64) / oh * sh).round() as i32;
        let rx1 = (((el.x + el.width - origin_x) as f64) / ow * sw).round() as i32;
        let ry1 = (((el.y + el.height - origin_y) as f64) / oh * sh).round() as i32;

        let x0 = rx0.clamp(0, img.width().saturating_sub(1) as i32) as u32;
        let y0 = ry0.clamp(0, img.height().saturating_sub(1) as i32) as u32;
        let x1 = rx1.clamp(0, img.width().saturating_sub(1) as i32) as u32;
        let y1 = ry1.clamp(0, img.height().saturating_sub(1) as i32) as u32;

        // Draw 1px box outline
        for x in x0..=x1 {
            img.put_pixel(x, y0, border_col);
            img.put_pixel(x, y1, border_col);
        }
        for y in y0..=y1 {
            img.put_pixel(x0, y, border_col);
            img.put_pixel(x1, y, border_col);
        }

        // Draw numbered badge at top-left (scaled 2x for readability)
        let label = el.id.to_string();
        let digits: Vec<u8> = label.bytes().map(|b| b.saturating_sub(b'0')).collect();
        let scale = 2u32;
        let pad = 2u32;
        let badge_w = pad * 2 + (digits.len() as u32) * (3 * scale + 2) - 2;
        let badge_h = pad * 2 + 5 * scale;
        let bx = x0.min(img.width().saturating_sub(badge_w + 1));
        let by = y0.min(img.height().saturating_sub(badge_h + 1));

        for dy in 0..badge_h {
            for dx in 0..badge_w {
                if bx + dx < img.width() && by + dy < img.height() {
                    img.put_pixel(bx + dx, by + dy, badge_bg);
                }
            }
        }
        for (di, &d) in digits.iter().enumerate() {
            let glyph = digit_glyph_3x5(d);
            let gx_base = bx + pad + (di as u32) * (3 * scale + 2);
            let gy_base = by + pad;
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col_idx in 0..3u32 {
                    if (bits & (1 << (2 - col_idx))) != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                let px = gx_base + col_idx * scale + sx;
                                let py = gy_base + (row_idx as u32) * scale + sy;
                                if px < img.width() && py < img.height() {
                                    img.put_pixel(px, py, text_col);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn capture_monitor(monitor_index: usize, max_width: u32) -> Result<CapturedScreen, String> {
    capture_target(monitor_index, None, max_width, false)
}

pub fn capture_target(
    monitor_index: usize,
    window_id: Option<u32>,
    max_width: u32,
    enable_uia: bool,
) -> Result<CapturedScreen, String> {
    let (rgba, orig_width, orig_height, origin_x, origin_y, idx, target_window_title, target_pid) =
        if let Some(wid) = window_id {
            let windows = Window::all().map_err(|e| format!("Không thể truy cập cửa sổ: {e}"))?;
            let win = windows
                .into_iter()
                .find(|w| w.id().unwrap_or(0) == wid)
                .ok_or_else(|| {
                    "Cửa sổ mục tiêu đã đóng hoặc không còn tồn tại. Hãy làm mới danh sách cửa sổ."
                        .to_string()
                })?;
            let ow = win.width().unwrap_or(1280);
            let oh = win.height().unwrap_or(720);
            let ox = win.x().unwrap_or(0);
            let oy = win.y().unwrap_or(0);
            let title = win.title().unwrap_or_else(|_| format!("Window #{wid}"));
            let pid = win.pid().ok();
            let img = win
                .capture_image()
                .map_err(|e| format!("Lỗi chụp cửa sổ '{title}': {e}"))?;
            (img, ow, oh, ox, oy, monitor_index, Some(title), pid)
        } else {
            let monitors =
                Monitor::all().map_err(|e| format!("Không thể truy cập màn hình: {e}"))?;
            if monitors.is_empty() {
                return Err("Không phát hiện màn hình nào để chụp".to_string());
            }
            let idx = monitor_index.min(monitors.len() - 1);
            let monitor = &monitors[idx];
            let ow = monitor.width().unwrap_or(1920);
            let oh = monitor.height().unwrap_or(1080);
            let ox = monitor.x().unwrap_or(0);
            let oy = monitor.y().unwrap_or(0);
            let img = monitor
                .capture_image()
                .map_err(|e| format!("Lỗi chụp màn hình #{idx}: {e}"))?;
            (img, ow, oh, ox, oy, idx, None, None)
        };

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
    let mut rgb = resized.to_rgb8();

    let ui_elements = if enable_uia {
        let els = collect_ui_elements(origin_x, origin_y, orig_width, orig_height, target_pid);
        if !els.is_empty() {
            draw_som_overlay(&mut rgb, origin_x, origin_y, orig_width, orig_height, &els);
        }
        els
    } else {
        Vec::new()
    };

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
        target_window_title,
        ui_elements,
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
        "click_element" => format!(
            "Click chính xác phần tử UIA #[{}]",
            plan.element_id.unwrap_or(0)
        ),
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
        "mcp_tool" => format!(
            "Gọi MCP [{}]: {}",
            plan.server.as_deref().unwrap_or("auto"),
            plan.tool.as_deref().unwrap_or("")
        ),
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
        "click_element" | "click_el" | "click_id" | "element" => "click_element".to_string(),
        "left_click" | "click" => "click".to_string(),
        "double_click" | "dblclick" => "double_click".to_string(),
        "right_click" => "right_click".to_string(),
        "move" | "hover" | "mouse_move" => "move".to_string(),
        "drag" | "left_click_drag" => "drag".to_string(),
        "type" | "type_text" | "write" => "type".to_string(),
        "hotkey" | "key" | "press" => "hotkey".to_string(),
        "scroll" => "scroll".to_string(),
        "shell" | "cmd" | "powershell" => "shell".to_string(),
        "mcp" | "mcp_tool" | "call_tool" | "tool" => "mcp_tool".to_string(),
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

    let element_id = v
        .get("element_id")
        .or_else(|| v.get("id"))
        .and_then(|n| n.as_u64())
        .map(|n| n as usize);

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
        element_id,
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
        server: v
            .get("server")
            .and_then(|s| s.as_str())
            .map(|s| s.to_string()),
        tool: v
            .get("tool")
            .or_else(|| v.get("tool_name"))
            .and_then(|t| t.as_str())
            .map(|s| s.to_string()),
        arguments: v.get("arguments").or_else(|| v.get("args")).cloned(),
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
        "click_element" => {
            let eid = plan.element_id.ok_or("Thiếu element_id cho click_element")?;
            let el = screen
                .ui_elements
                .iter()
                .find(|e| e.id == eid)
                .ok_or_else(|| format!("Không tìm thấy phần tử UIA #[{eid}] trên màn hình hiện tại"))?;
            enigo
                .move_mouse(el.center_x, el.center_y, Coordinate::Abs)
                .map_err(|e| format!("Lỗi di chuyển chuột tới phần tử #[{eid}]: {e}"))?;
            std::thread::sleep(std::time::Duration::from_millis(60));
            enigo
                .button(Button::Left, Direction::Click)
                .map_err(|e| format!("Lỗi click phần tử #[{eid}]: {e}"))?;
            Ok(format!(
                "Đã click chính xác phần tử #[{eid}] {} \"{}\" tại ({}, {})",
                el.control_type, el.name, el.center_x, el.center_y
            ))
        }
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

#[allow(clippy::too_many_arguments)]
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
    mcp_tools: &[McpToolInfo],
    playbook_instructions: Option<&str>,
) -> Result<PlannedAction, String> {
    let os_name = std::env::consts::OS;
    let shell_clause = if allow_shell {
        r#"- {"thought":"...","action":"shell","command":"lệnh PowerShell/bash"}"#
    } else {
        "(KHÔNG dùng action 'shell' vì người dùng đang tắt quyền Shell)"
    };

    let uia_clause = if !screen.ui_elements.is_empty() {
        r#"- {"thought":"...","action":"click_element","element_id":3}  (ƯU TIÊN DÙNG khi nút có gắn số đỏ trên ảnh — chính xác 100%)"#
    } else {
        ""
    };

    let mcp_block = format_mcp_tools_for_prompt(mcp_tools);
    let mcp_clause = if !mcp_block.is_empty() {
        format!(
            r#"- {{"thought":"...","action":"mcp_tool","server":"tên_server","tool":"tên_tool","arguments":{{...}}}}

CÔNG CỤ MCP ĐANG KẾT NỐI (ưu tiên dùng khi thao tác web/file thay vì click tay):
{mcp_block}"#
        )
    } else {
        String::new()
    };

    let system_prompt = format!(
        r#"Bạn là PC GUI Agent (kết hợp UI-TARS / OpenClaw / Windows UIA / MCP) điều khiển máy tính hệ điều hành {os_name}.
Quan sát ảnh chụp màn hình hiện tại và chọn ĐÚNG 1 hành động tiếp theo để hoàn thành mục tiêu của người dùng.

QUY TẮC TỌA ĐỘ & CHỈ DẪN:
- Nếu ảnh có gắn nhãn số đỏ (Windows UIA Set-of-Mark) và nút bạn cần bấm có trong danh sách PHẦN TỬ UIA bên dưới, HÃY ƯU TIÊN dùng `"action":"click_element","element_id":<số>` để bấm chính xác 100%.
- Nếu không có nhãn số phù hợp, dùng tọa độ chuẩn hóa x, y từ 0 đến 1000 (0,0 là góc trên trái; 1000,1000 là góc dưới phải của ảnh).
- ƯU TIÊN TUYỆT ĐỐI mọi dòng `[QUY TRÌNH MẪU ĐÃ DẠY]`, `[CHỈ DẪN TỪ NGƯỜI DÙNG]`, `[NGƯỜI DÙNG CHỈNH HƯỚNG]` trong ngữ cảnh.

CHỈ TRẢ VỀ ĐÚNG 1 ĐỐI TƯỢNG JSON DUY NHẤT (không bọc text thừa), chọn 1 trong các mẫu sau:
{uia_clause}
- {{"thought":"Lý do ngắn gọn bằng tiếng Việt","action":"click","x":500,"y":300}}
- {{"thought":"...","action":"double_click","x":500,"y":300}}
- {{"thought":"...","action":"right_click","x":500,"y":300}}
- {{"thought":"...","action":"drag","x":200,"y":200,"to_x":600,"to_y":400}}
- {{"thought":"...","action":"type","text":"nội dung cần gõ","press_enter":true}}
- {{"thought":"...","action":"hotkey","keys":["ctrl","l"]}}
- {{"thought":"...","action":"scroll","x":500,"y":500,"delta_y":5}}
- {{"thought":"...","action":"wait","ms":1200}}
{shell_clause}
{mcp_clause}
- {{"thought":"Đã hoàn thành mục tiêu","action":"done","summary":"Tóm tắt kết quả ngắn gọn"}}
- {{"thought":"Không thể thực hiện vì...","action":"fail","summary":"Lý do cụ thể"}}"#
    );

    let history_block = if history.is_empty() {
        "Chưa thực hiện bước nào.".to_string()
    } else {
        history.join("\n")
    };

    let playbook_section = playbook_instructions
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("\n[QUY TRÌNH MẪU ĐÃ DẠY — HÃY BÁM SÁT CÁC BƯỚC NÀY]:\n{s}\n"))
        .unwrap_or_default();

    let uia_section = if screen.ui_elements.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = screen
            .ui_elements
            .iter()
            .map(|e| format!("[{}] {} \"{}\"", e.id, e.control_type, e.name))
            .collect();
        format!(
            "\nDANH SÁCH PHẦN TỬ UIA ĐƯỢC ĐÁNH SỐ ĐỎ TRÊN ẢNH:\n{}\n",
            lines.join("\n")
        )
    };

    let target_label = screen
        .target_window_title
        .as_deref()
        .map(|t| format!("CỬA SỔ MỤC TIÊU: {t} ({}x{})", screen.orig_width, screen.orig_height))
        .unwrap_or_else(|| format!("MÀN HÌNH THỰC: {}x{}", screen.orig_width, screen.orig_height));

    let user_text = format!(
        "MỤC TIÊU: {goal}\nBƯỚC HIỆN TẠI: {step}/{max_steps}\n{target_label}{playbook_section}{uia_section}\nLỊCH SỬ CÁC BƯỚC & HƯỚNG DẪN:\n{history_block}\n\nHãy nhìn ảnh màn hình hiện tại và trả về JSON cho hành động tiếp theo."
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
- Chuột & UIA Set-of-Mark: click chính xác theo phần tử Windows hoặc tọa độ, double-click, click phải, kéo thả, cuộn trang.
- Bàn phím: gõ văn bản, tổ hợp phím (Win+R, Ctrl+L, Ctrl+C, Alt+Tab...).
- Chờ tải trang/app (wait).
- Quyền Shell: {shell_note}.
- Có thể gọi các MCP Tools (Playwright, Filesystem...) nếu người dùng đã kết nối trong Cài đặt.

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
        assert_eq!(norm_to_screen(500.0, 0, 1920), 960);
        assert_eq!(norm_to_screen(500.0, 0, 1080), 540);
        assert_eq!(norm_to_screen(0.0, 0, 1920), 0);
        assert_eq!(norm_to_screen(1000.0, 0, 1920), 1920);
        assert_eq!(norm_to_screen(250.0, 1920, 1920), 2400);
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
    fn test_parse_click_element_and_mcp_tool() {
        let raw_el = r#"{"thought":"Bấm nút Lưu số 4","action":"click_element","element_id":4}"#;
        let el_plan = parse_planned_action(raw_el).expect("parse click_element");
        assert_eq!(el_plan.action, "click_element");
        assert_eq!(el_plan.element_id, Some(4));

        let raw_mcp = r#"{"thought":"Mở trang web qua Playwright","action":"mcp_tool","server":"playwright","tool":"browser_navigate","arguments":{"url":"https://example.com"}}"#;
        let mcp_plan = parse_planned_action(raw_mcp).expect("parse mcp_tool");
        assert_eq!(mcp_plan.action, "mcp_tool");
        assert_eq!(mcp_plan.server.as_deref(), Some("playwright"));
        assert_eq!(mcp_plan.tool.as_deref(), Some("browser_navigate"));
        assert!(mcp_plan.arguments.is_some());
    }

    #[test]
    fn test_playbook_draft_and_som_overlay() {
        let hist = vec![
            "[MỤC TIÊU MỚI]: Xuất báo cáo".to_string(),
            "Bước 1: Click => LỖI (bấm trượt)".to_string(),
            "[NGƯỜI DÙNG CHỈNH HƯỚNG] Bấm nút góc trên phải".to_string(),
            "Bước 2: Click chính xác phần tử UIA #[3] => THÀNH CÔNG (ok)".to_string(),
        ];
        let draft = build_playbook_draft_from_history(&hist);
        assert!(draft.contains("CHỈNH HƯỚNG"));
        assert!(draft.contains("THÀNH CÔNG"));
        assert!(!draft.contains("bấm trượt"));

        let mut img = RgbImage::new(200, 120);
        let els = vec![UiElement {
            id: 12,
            name: "Lưu".into(),
            control_type: "Button".into(),
            x: 20,
            y: 20,
            width: 60,
            height: 24,
            center_x: 50,
            center_y: 32,
        }];
        draw_som_overlay(&mut img, 0, 0, 200, 120, &els);
        // Verify red border pixel was drawn at top-left of element
        assert_eq!(*img.get_pixel(20, 20), Rgb([220, 38, 38]));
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
        let immediate = runtime
            .push_guidance("Cuộn xuống thêm 1 chút".to_string())
            .await;
        assert!(!immediate);
        let drained = runtime.drain_guidance().await;
        assert_eq!(drained, vec!["Cuộn xuống thêm 1 chút".to_string()]);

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
