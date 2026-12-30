use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::process::Command;
use std::time::Duration;

use crate::llm::derive_ollama_root;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedOllamaModel {
    pub name: String,
    pub vram_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuVramStats {
    pub available: bool,
    pub gpu_name: String,
    pub used_mb: u64,
    pub total_mb: u64,
    pub used_gb: f64,
    pub total_gb: f64,
    pub percent: f64,
    pub gpu_util: Option<u32>,
    pub temp_c: Option<u32>,
    pub ollama_vram_mb: u64,
    pub loaded_models: Vec<LoadedOllamaModel>,
    pub source: String, // "nvidia-smi" | "ollama-ps" | "none"
}

#[derive(Debug, Clone, PartialEq)]
pub struct NvidiaSmiReading {
    pub gpu_name: String,
    pub used_mb: u64,
    pub total_mb: u64,
    pub gpu_util: Option<u32>,
    pub temp_c: Option<u32>,
}

/// Parse one CSV line from:
/// `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits`
pub fn parse_nvidia_smi_csv(stdout: &str) -> Option<NvidiaSmiReading> {
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let gpu_name = parts[0].to_string();
        let used_mb = parts[1].parse::<f64>().ok()?.round().max(0.0) as u64;
        let total_mb = parts[2].parse::<f64>().ok()?.round().max(1.0) as u64;
        let gpu_util = parts.get(3).and_then(|s| s.parse::<u32>().ok());
        let temp_c = parts.get(4).and_then(|s| s.parse::<u32>().ok());
        return Some(NvidiaSmiReading {
            gpu_name,
            used_mb,
            total_mb,
            gpu_util,
            temp_c,
        });
    }
    None
}

pub fn shorten_gpu_name(name: &str) -> String {
    let cleaned = name
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .replace("AMD Radeon ", "")
        .trim()
        .to_string();
    if cleaned.is_empty() {
        "GPU".to_string()
    } else {
        cleaned
    }
}

fn run_nvidia_smi_cmd(bin: &str) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn query_nvidia_smi() -> Option<NvidiaSmiReading> {
    if let Some(out) = run_nvidia_smi_cmd("nvidia-smi") {
        if let Some(parsed) = parse_nvidia_smi_csv(&out) {
            return Some(parsed);
        }
    }

    #[cfg(target_os = "windows")]
    {
        for fallback in [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ] {
            if let Some(out) = run_nvidia_smi_cmd(fallback) {
                if let Some(parsed) = parse_nvidia_smi_csv(&out) {
                    return Some(parsed);
                }
            }
        }
    }

    None
}

pub fn parse_ollama_ps_json(body: &Value) -> Vec<LoadedOllamaModel> {
    let mut list = Vec::new();
    if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
        for item in arr {
            let name = item
                .get("name")
                .or_else(|| item.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name.is_empty() {
                continue;
            }
            let size_vram = item.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(0);
            let vram_mb = (size_vram as f64 / 1_048_576.0).round() as u64;
            list.push(LoadedOllamaModel { name, vram_mb });
        }
    }
    list
}

async fn query_ollama_loaded_models(base_url: &str) -> Vec<LoadedOllamaModel> {
    let root = derive_ollama_root(base_url);
    let url = format!("{root}/api/ps");
    let client = match Client::builder().timeout(Duration::from_secs(2)).build() {
        Ok(c) => c,
        Err(_) => return vec![],
    };
    let resp = match client.get(&url).send().await {
        Ok(r) if r.status().is_success() => r,
        _ => return vec![],
    };
    match resp.json::<Value>().await {
        Ok(body) => parse_ollama_ps_json(&body),
        Err(_) => vec![],
    }
}

pub async fn get_vram_stats(ollama_base_url: &str) -> GpuVramStats {
    let smi_task = tokio::task::spawn_blocking(query_nvidia_smi);
    let ps_task = query_ollama_loaded_models(ollama_base_url);

    let (smi_res, loaded_models) = tokio::join!(smi_task, ps_task);
    let smi = smi_res.ok().flatten();
    let ollama_vram_mb: u64 = loaded_models.iter().map(|m| m.vram_mb).sum();

    if let Some(reading) = smi {
        let used_gb = ((reading.used_mb as f64 / 1024.0) * 10.0).round() / 10.0;
        let total_gb = ((reading.total_mb as f64 / 1024.0) * 10.0).round() / 10.0;
        let pct = ((reading.used_mb as f64 / reading.total_mb.max(1) as f64) * 100.0).clamp(0.0, 100.0);
        return GpuVramStats {
            available: true,
            gpu_name: shorten_gpu_name(&reading.gpu_name),
            used_mb: reading.used_mb,
            total_mb: reading.total_mb,
            used_gb,
            total_gb,
            percent: (pct * 10.0).round() / 10.0,
            gpu_util: reading.gpu_util,
            temp_c: reading.temp_c,
            ollama_vram_mb,
            loaded_models,
            source: "nvidia-smi".to_string(),
        };
    }

    if ollama_vram_mb > 0 {
        let used_gb = ((ollama_vram_mb as f64 / 1024.0) * 10.0).round() / 10.0;
        return GpuVramStats {
            available: true,
            gpu_name: "Ollama VRAM".to_string(),
            used_mb: ollama_vram_mb,
            total_mb: 0,
            used_gb,
            total_gb: 0.0,
            percent: 0.0,
            gpu_util: None,
            temp_c: None,
            ollama_vram_mb,
            loaded_models,
            source: "ollama-ps".to_string(),
        };
    }

    GpuVramStats {
        available: false,
        gpu_name: "GPU".to_string(),
        used_mb: 0,
        total_mb: 0,
        used_gb: 0.0,
        total_gb: 0.0,
        percent: 0.0,
        gpu_util: None,
        temp_c: None,
        ollama_vram_mb: 0,
        loaded_models,
        source: "none".to_string(),
    }
}

/// Immediately unload all models currently resident in Ollama VRAM (`keep_alive: 0`).
pub async fn unload_all_ollama_models(ollama_base_url: &str) -> Result<usize, String> {
    let loaded = query_ollama_loaded_models(ollama_base_url).await;
    if loaded.is_empty() {
        return Ok(0);
    }
    let root = derive_ollama_root(ollama_base_url);
    let url = format!("{root}/api/generate");
    let client = Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| format!("Lỗi HTTP client: {e}"))?;

    let mut unloaded = 0usize;
    for model in loaded {
        let res = client
            .post(&url)
            .json(&json!({
                "model": model.name,
                "keep_alive": 0
            }))
            .send()
            .await;
        if let Ok(r) = res {
            if r.status().is_success() {
                unloaded += 1;
            }
        }
    }
    Ok(unloaded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_nvidia_smi_csv() {
        let sample = "NVIDIA GeForce RTX 3060, 6542, 12288, 18, 49\n";
        let reading = parse_nvidia_smi_csv(sample).expect("parse smi output");
        assert_eq!(reading.gpu_name, "NVIDIA GeForce RTX 3060");
        assert_eq!(reading.used_mb, 6542);
        assert_eq!(reading.total_mb, 12288);
        assert_eq!(reading.gpu_util, Some(18));
        assert_eq!(reading.temp_c, Some(49));
        assert_eq!(shorten_gpu_name(&reading.gpu_name), "RTX 3060");
    }

    #[test]
    fn test_parse_ollama_ps_json() {
        let body = json!({
            "models": [
                { "name": "qwen3-vl:8b-instruct", "size_vram": 6815744000_u64 }
            ]
        });
        let loaded = parse_ollama_ps_json(&body);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "qwen3-vl:8b-instruct");
        assert_eq!(loaded[0].vram_mb, 6500);
    }
}
