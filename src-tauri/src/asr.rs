//! Offline speech-to-text (Whisper via whisper.cpp) so AI Local Studio can "hear".
//! Audio is decoded with Symphonia (mp3/wav/flac/ogg/aac/mp4/mkv/webm), downmixed to
//! mono and resampled to 16 kHz, then transcribed on CPU (no VRAM contention with Ollama).

use futures_util::StreamExt;
use serde::Serialize;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub const TARGET_RATE: u32 = 16_000;

#[derive(Debug, Clone, Serialize)]
pub struct AsrStatus {
    pub model: String,
    pub installed: bool,
    pub size_mb: u64,
    pub path: String,
}

pub fn normalize_model(name: &str) -> &'static str {
    match name.trim().to_lowercase().as_str() {
        "tiny" => "tiny",
        "base" => "base",
        "medium" => "medium",
        _ => "small",
    }
}

pub fn model_path(models_dir: &Path, model: &str) -> PathBuf {
    models_dir.join(format!("ggml-{}.bin", normalize_model(model)))
}

pub fn model_url(model: &str) -> String {
    format!(
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{}.bin",
        normalize_model(model)
    )
}

pub fn status(models_dir: &Path, model: &str) -> AsrStatus {
    let p = model_path(models_dir, model);
    let meta = std::fs::metadata(&p).ok();
    AsrStatus {
        model: normalize_model(model).to_string(),
        installed: meta.as_ref().map(|m| m.len() > 10_000_000).unwrap_or(false),
        size_mb: meta.map(|m| m.len() / 1_048_576).unwrap_or(0),
        path: p.to_string_lossy().to_string(),
    }
}

/// Download the GGML model with progress callback `(downloaded, total)`.
pub async fn download_model<F: Fn(u64, u64)>(
    models_dir: &Path,
    model: &str,
    on_progress: F,
) -> Result<AsrStatus, String> {
    std::fs::create_dir_all(models_dir).map_err(|e| format!("Không tạo được thư mục model: {e}"))?;
    let dest = model_path(models_dir, model);
    let tmp = dest.with_extension("bin.part");
    let client = reqwest::Client::builder()
        .user_agent("AI-Local-Studio")
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(model_url(model))
        .send()
        .await
        .map_err(|e| format!("Không tải được model Whisper: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Tải model Whisper thất bại: HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = tokio::fs::File::create(&tmp).await.map_err(|e| e.to_string())?;
    let mut stream = resp.bytes_stream();
    let mut done = 0u64;
    let mut last_emit = 0u64;
    use tokio::io::AsyncWriteExt;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("Lỗi mạng khi tải model: {e}"))?;
        file.write_all(&chunk).await.map_err(|e| e.to_string())?;
        done += chunk.len() as u64;
        if done - last_emit > 1_000_000 {
            last_emit = done;
            on_progress(done, total);
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    if total > 0 && done != total {
        let _ = std::fs::remove_file(&tmp);
        return Err("Tải model bị gián đoạn, hãy thử lại.".into());
    }
    std::fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
    on_progress(done, total.max(done));
    Ok(status(models_dir, model))
}

/// Decode any supported container/codec into 16 kHz mono f32 samples.
pub fn decode_to_16k_mono(data: Vec<u8>, ext_hint: Option<&str>) -> Result<Vec<f32>, String> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(data)), Default::default());
    let mut hint = Hint::new();
    if let Some(e) = ext_hint {
        hint.with_extension(e.trim_start_matches('.'));
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("Định dạng âm thanh không được hỗ trợ: {e}"))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.sample_rate.is_some())
        .ok_or("Không tìm thấy luồng âm thanh trong tệp")?;
    let track_id = track.id;
    let rate = track.codec_params.sample_rate.unwrap_or(TARGET_RATE);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Không giải mã được âm thanh: {e}"))?;

    let mut mono: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(_)) | Err(SymError::ResetRequired) => break,
            Err(e) => return Err(format!("Lỗi đọc âm thanh: {e}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let ch = buf.spec().channels.count().max(1);
                let mut sb = SampleBuffer::<f32>::new(buf.capacity() as u64, *buf.spec());
                sb.copy_interleaved_ref(buf);
                for frame in sb.samples().chunks(ch) {
                    mono.push(frame.iter().sum::<f32>() / ch as f32);
                }
            }
            Err(SymError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }
    if mono.is_empty() {
        return Err("Tệp âm thanh trống hoặc không đọc được.".into());
    }
    Ok(resample_linear(&mono, rate, TARGET_RATE))
}

pub fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let out_len = (input.len() as f64 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input[idx];
        let b = *input.get(idx + 1).unwrap_or(&a);
        out.push(a + (b - a) * frac);
    }
    out
}

/// Blocking transcription (call from `spawn_blocking`).
pub fn transcribe_samples(
    model_file: &Path,
    samples: &[f32],
    language: &str,
) -> Result<String, String> {
    if !model_file.exists() {
        return Err("Chưa tải model Whisper. Vào Cài đặt → Nghe (Whisper) để tải.".into());
    }
    if samples.len() < (TARGET_RATE as usize) / 4 {
        return Err("Đoạn âm thanh quá ngắn.".into());
    }
    let mut cparams = WhisperContextParameters::default();
    cparams.use_gpu(false);
    let ctx = WhisperContext::new_with_params(&model_file.to_string_lossy(), cparams)
        .map_err(|e| format!("Không nạp được model Whisper: {e}"))?;
    let mut state = ctx.create_state().map_err(|e| e.to_string())?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    let lang = language.trim().to_lowercase();
    if lang.is_empty() || lang == "auto" {
        params.set_language(None);
        params.set_detect_language(true);
    } else {
        params.set_language(Some(lang.as_str()));
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 8) as i32;
    params.set_n_threads(threads);
    params.set_translate(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_special(false);
    params.set_print_timestamps(false);

    state
        .full(params, samples)
        .map_err(|e| format!("Whisper lỗi khi nhận dạng: {e}"))?;
    let n = state.full_n_segments().map_err(|e| e.to_string())?;
    let mut out = String::new();
    for i in 0..n {
        let seg = state.full_get_segment_text(i).map_err(|e| e.to_string())?;
        out.push_str(seg.trim());
        out.push(' ');
    }
    Ok(out.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav_bytes(rate: u32, secs: f32) -> Vec<u8> {
        let n = (rate as f32 * secs) as usize;
        let mut pcm = Vec::new();
        for i in 0..n {
            let v = ((i as f32 * 440.0 * 2.0 * std::f32::consts::PI / rate as f32).sin() * 8000.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&rate.to_le_bytes());
        w.extend_from_slice(&(rate * 2).to_le_bytes());
        w.extend_from_slice(&2u16.to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        w.extend_from_slice(&pcm);
        w
    }

    #[test]
    fn decodes_and_resamples_wav() {
        let out = decode_to_16k_mono(wav_bytes(44_100, 1.0), Some("wav")).unwrap();
        assert!((out.len() as i64 - 16_000).abs() < 50, "len={}", out.len());
        assert!(out.iter().any(|v| v.abs() > 0.1));
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode_to_16k_mono(vec![1, 2, 3, 4, 5, 6, 7, 8], None).is_err());
    }

    #[test]
    fn model_names_normalize() {
        assert_eq!(normalize_model("MEDIUM"), "medium");
        assert_eq!(normalize_model("weird"), "small");
        assert!(model_url("base").ends_with("ggml-base.bin"));
    }

    #[test]
    fn missing_model_is_reported() {
        let r = transcribe_samples(Path::new("/nope.bin"), &vec![0.0; 16000], "vi");
        assert!(r.unwrap_err().contains("model"));
    }
}
