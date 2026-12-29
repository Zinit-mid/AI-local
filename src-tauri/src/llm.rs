use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub size_gb: f64,
    pub parameter_size: String,
    pub quantization: String,
    pub is_vision: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaStatus {
    pub connected: bool,
    pub base_url: String,
    pub models: Vec<ModelInfo>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LlmInputMessage {
    pub role: String,
    pub text: String,
    pub images: Vec<String>, // data:image/...;base64,... or raw base64
}

pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        "http://127.0.0.1:11434/v1".to_string()
    } else if trimmed.ends_with("/v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

pub fn derive_ollama_root(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/v1") {
        root.to_string()
    } else if trimmed.is_empty() {
        "http://127.0.0.1:11434".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn looks_like_vision_model(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("-vl")
        || lower.contains("vl:")
        || lower.contains("vision")
        || lower.contains("llava")
        || lower.contains("minicpm-v")
        || lower.contains("pixtral")
        || lower.contains("internvl")
        || lower.contains("gemma3")
        || lower.contains("ui-tars")
        || lower.contains("omni")
}

pub fn ensure_data_url(img: &str) -> String {
    let trimmed = img.trim();
    if trimmed.starts_with("data:image/") {
        trimmed.to_string()
    } else {
        format!("data:image/jpeg;base64,{trimmed}")
    }
}

pub fn build_openai_messages(messages: &[LlmInputMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            if m.images.is_empty() {
                json!({
                    "role": m.role,
                    "content": m.text
                })
            } else {
                let mut parts = Vec::new();
                if !m.text.trim().is_empty() {
                    parts.push(json!({
                        "type": "text",
                        "text": m.text
                    }));
                }
                for img in &m.images {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {
                            "url": ensure_data_url(img)
                        }
                    }));
                }
                json!({
                    "role": m.role,
                    "content": parts
                })
            }
        })
        .collect()
}

pub async fn check_ollama_status(base_url: &str) -> OllamaStatus {
    let normalized = normalize_base_url(base_url);
    let root = derive_ollama_root(&normalized);

    let client = match Client::builder().timeout(Duration::from_secs(6)).build() {
        Ok(c) => c,
        Err(e) => {
            return OllamaStatus {
                connected: false,
                base_url: normalized,
                models: vec![],
                error: Some(format!("Lỗi khởi tạo HTTP client: {e}")),
            };
        }
    };

    // 1. Try native Ollama /api/tags first (gives size, quantization, parameter size)
    let tags_url = format!("{root}/api/tags");
    if let Ok(resp) = client.get(&tags_url).send().await {
        if resp.status().is_success() {
            if let Ok(body) = resp.json::<Value>().await {
                let mut models = Vec::new();
                if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
                    for item in arr {
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let size_bytes = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                        let size_gb = (size_bytes as f64) / 1_073_741_824.0;
                        let details = item.get("details");
                        let parameter_size = details
                            .and_then(|d| d.get("parameter_size"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let quantization = details
                            .and_then(|d| d.get("quantization_level"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let is_vision = looks_like_vision_model(&name);
                        models.push(ModelInfo {
                            name,
                            size_gb: (size_gb * 100.0).round() / 100.0,
                            parameter_size,
                            quantization,
                            is_vision,
                        });
                    }
                }
                return OllamaStatus {
                    connected: true,
                    base_url: normalized,
                    models,
                    error: None,
                };
            }
        }
    }

    // 2. Fallback to OpenAI-compatible /v1/models (works with LM Studio, llama.cpp, vLLM, etc.)
    let models_url = format!("{normalized}/models");
    match client.get(&models_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let mut models = Vec::new();
            if let Ok(body) = resp.json::<Value>().await {
                if let Some(arr) = body.get("data").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                            models.push(ModelInfo {
                                name: id.to_string(),
                                size_gb: 0.0,
                                parameter_size: String::new(),
                                quantization: String::new(),
                                is_vision: looks_like_vision_model(id),
                            });
                        }
                    }
                }
            }
            OllamaStatus {
                connected: true,
                base_url: normalized,
                models,
                error: None,
            }
        }
        Ok(resp) => OllamaStatus {
            connected: false,
            base_url: normalized,
            models: vec![],
            error: Some(format!("Server trả về mã lỗi HTTP {}", resp.status())),
        },
        Err(e) => OllamaStatus {
            connected: false,
            base_url: normalized,
            models: vec![],
            error: Some(format!(
                "Không kết nối được tới Ollama ({root}). Hãy chắc chắn Ollama đang chạy. Chi tiết: {e}"
            )),
        },
    }
}

pub fn parse_sse_delta(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if !trimmed.starts_with("data:") {
        return None;
    }
    let payload = trimmed.trim_start_matches("data:").trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let v: Value = serde_json::from_str(payload).ok()?;
    let delta = v.get("choices")?.get(0)?.get("delta")?;
    if let Some(content) = delta.get("content").and_then(|c| c.as_str()) {
        if !content.is_empty() {
            return Some(content.to_string());
        }
    }
    None
}

pub async fn stream_chat_completion<F>(
    base_url: &str,
    model: &str,
    messages: &[LlmInputMessage],
    temperature: f32,
    timeout_secs: u64,
    cancel_flag: Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let normalized = normalize_base_url(base_url);
    let url = format!("{normalized}/chat/completions");

    let client = Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(30)))
        .build()
        .map_err(|e| format!("Lỗi HTTP client: {e}"))?;

    let payload = json!({
        "model": model,
        "messages": build_openai_messages(messages),
        "temperature": temperature,
        "stream": true
    });

    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            format!(
                "Không thể gửi yêu cầu tới Ollama ({url}). Kiểm tra Ollama đang chạy và model '{model}' đã tải chưa. ({e})"
            )
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Ollama báo lỗi HTTP {status}: {err_body}"));
    }

    let mut full_text = String::new();
    let mut buffer = String::new();
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }
        let chunk = chunk_res.map_err(|e| format!("Lỗi khi nhận luồng dữ liệu từ Ollama: {e}"))?;
        let text = String::from_utf8_lossy(&chunk);
        buffer.push_str(&text);

        while let Some(newline_idx) = buffer.find('\n') {
            let line = buffer[..newline_idx].to_string();
            buffer.drain(..=newline_idx);

            if let Some(delta) = parse_sse_delta(&line) {
                full_text.push_str(&delta);
                on_delta(&delta);
            }
        }
    }

    if !buffer.trim().is_empty() {
        if let Some(delta) = parse_sse_delta(&buffer) {
            full_text.push_str(&delta);
            on_delta(&delta);
        }
    }

    Ok(full_text)
}

pub async fn complete_non_streaming(
    base_url: &str,
    model: &str,
    messages: &[LlmInputMessage],
    temperature: f32,
    timeout_secs: u64,
) -> Result<String, String> {
    let normalized = normalize_base_url(base_url);
    let url = format!("{normalized}/chat/completions");

    let client = Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(30)))
        .build()
        .map_err(|e| format!("Lỗi HTTP client: {e}"))?;

    let payload = json!({
        "model": model,
        "messages": build_openai_messages(messages),
        "temperature": temperature,
        "stream": false
    });

    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("Không thể kết nối tới Ollama ({url}): {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Ollama báo lỗi HTTP {status}: {err_body}"));
    }

    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("Không đọc được JSON phản hồi từ Ollama: {e}"))?;

    let content = body
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Phản hồi từ model không có trường message.content".to_string())?;

    Ok(content.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_normalization_and_vision_detection() {
        assert_eq!(
            normalize_base_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:11434/v1/"),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            derive_ollama_root("http://127.0.0.1:11434/v1"),
            "http://127.0.0.1:11434"
        );
        assert!(looks_like_vision_model("qwen3-vl:8b-instruct"));
        assert!(!looks_like_vision_model("qwen2.5-coder:7b"));
    }

    #[test]
    fn test_sse_delta_parsing() {
        let line = r#"data: {"id":"1","choices":[{"delta":{"content":"Xin chào"}}]}"#;
        assert_eq!(parse_sse_delta(line), Some("Xin chào".to_string()));
        assert_eq!(parse_sse_delta("data: [DONE]"), None);
        assert_eq!(parse_sse_delta(": keepalive"), None);
    }

    #[test]
    fn test_multimodal_payload() {
        let msgs = vec![LlmInputMessage {
            role: "user".into(),
            text: "Đọc hóa đơn này".into(),
            images: vec!["AAA=".into()],
        }];
        let built = build_openai_messages(&msgs);
        let content = built[0].get("content").unwrap().as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(
            content[1]["image_url"]["url"].as_str().unwrap(),
            "data:image/jpeg;base64,AAA="
        );
    }
}
