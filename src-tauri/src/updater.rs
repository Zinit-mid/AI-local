use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const REPO_OWNER: &str = "Zinit-mid";
pub const REPO_NAME: &str = "AI-local";

const MANIFEST_LATEST_URL: &str =
    "https://github.com/Zinit-mid/AI-local/releases/latest/download/update-manifest.json";
const GITHUB_API_LATEST_URL: &str =
    "https://api.github.com/repos/Zinit-mid/AI-local/releases/latest";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseAssetInfo {
    pub name: String,
    pub url: String,
    pub sha256: Option<String>,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateManifest {
    pub version: String,
    pub tag: String,
    pub published_at: Option<String>,
    pub notes: String,
    pub setup: Option<ReleaseAssetInfo>,
    pub portable: Option<ReleaseAssetInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub install_mode: String, // "nsis" | "portable" | "non-windows"
    pub notes: String,
    pub release_url: String,
    pub download_url: Option<String>,
    pub expected_sha256: Option<String>,
    pub asset_name: Option<String>,
    pub asset_size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateProgressEvent {
    pub stage: String, // "downloading" | "verifying" | "installing" | "error"
    pub downloaded: u64,
    pub total: u64,
    pub percent: f64,
    pub message: String,
}

/// Parse a SemVer string like "v0.3.1" or "0.3.1-beta" into (major, minor, patch).
pub fn parse_semver(raw: &str) -> (u64, u64, u64) {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let main_part = trimmed.split(['-', '+']).next().unwrap_or("");
    let mut parts = main_part.split('.');
    let major = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let patch = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (major, minor, patch)
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    parse_semver(latest) > parse_semver(current)
}

/// Detect whether the currently running Windows binary is an NSIS installation (has uninstall.exe alongside it)
/// or a standalone portable .exe.
pub fn detect_install_mode_for_path(exe_path: &Path) -> &'static str {
    if cfg!(not(target_os = "windows")) {
        return "non-windows";
    }
    if let Some(parent) = exe_path.parent() {
        if parent.join("uninstall.exe").exists() {
            return "nsis";
        }
    }
    "portable"
}

pub fn detect_current_install_mode() -> &'static str {
    match std::env::current_exe() {
        Ok(p) => detect_install_mode_for_path(&p),
        Err(_) => {
            if cfg!(target_os = "windows") {
                "portable"
            } else {
                "non-windows"
            }
        }
    }
}

fn build_http_client(timeout_secs: u64) -> Result<Client, String> {
    Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(format!("AI-Local-Studio/{APP_VERSION}"))
        .build()
        .map_err(|e| format!("Lỗi khởi tạo HTTP client: {e}"))
}

async fn fetch_latest_manifest() -> Result<UpdateManifest, String> {
    let client = build_http_client(15)?;

    // 1. Primary source: update-manifest.json attached to latest GitHub Release (no API rate limits)
    if let Ok(resp) = client.get(MANIFEST_LATEST_URL).send().await {
        if resp.status().is_success() {
            if let Ok(manifest) = resp.json::<UpdateManifest>().await {
                if !manifest.version.trim().is_empty() {
                    return Ok(manifest);
                }
            }
        }
    }

    // 2. Fallback: GitHub Releases API (works even for releases without update-manifest.json)
    let resp = client
        .get(GITHUB_API_LATEST_URL)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Không thể kết nối GitHub để kiểm tra cập nhật: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "GitHub trả về lỗi HTTP {} khi kiểm tra phiên bản mới.",
            resp.status()
        ));
    }

    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("Lỗi đọc JSON từ GitHub Releases: {e}"))?;

    let tag = body
        .get("tag_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let version = tag.trim_start_matches(['v', 'V']).to_string();
    let notes = body
        .get("body")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let published_at = body
        .get("published_at")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let mut setup: Option<ReleaseAssetInfo> = None;
    let mut portable: Option<ReleaseAssetInfo> = None;

    if let Some(assets) = body.get("assets").and_then(|v| v.as_array()) {
        for a in assets {
            let name = a.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let url = a
                .get("browser_download_url")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let size = a.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let digest = a
                .get("digest")
                .and_then(|v| v.as_str())
                .map(|s| s.trim_start_matches("sha256:").to_string());

            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".exe") && lower.contains("setup") {
                setup = Some(ReleaseAssetInfo {
                    name: name.to_string(),
                    url: url.to_string(),
                    sha256: digest,
                    size,
                });
            } else if lower.ends_with(".exe") && lower.contains("portable") {
                portable = Some(ReleaseAssetInfo {
                    name: name.to_string(),
                    url: url.to_string(),
                    sha256: digest,
                    size,
                });
            }
        }
    }

    Ok(UpdateManifest {
        version,
        tag,
        published_at,
        notes,
        setup,
        portable,
    })
}

pub fn pick_asset_for_mode<'a>(
    manifest: &'a UpdateManifest,
    install_mode: &str,
) -> Option<&'a ReleaseAssetInfo> {
    if install_mode == "nsis" {
        manifest.setup.as_ref().or(manifest.portable.as_ref())
    } else {
        manifest.portable.as_ref().or(manifest.setup.as_ref())
    }
}

pub async fn check_for_updates() -> Result<UpdateCheckResult, String> {
    let manifest = fetch_latest_manifest().await?;
    let install_mode = detect_current_install_mode();
    let chosen = pick_asset_for_mode(&manifest, install_mode).cloned();
    let update_available = is_newer_version(APP_VERSION, &manifest.version);

    let release_url = format!(
        "https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/tag/{}",
        if manifest.tag.is_empty() {
            format!("v{}", manifest.version)
        } else {
            manifest.tag.clone()
        }
    );

    Ok(UpdateCheckResult {
        current_version: APP_VERSION.to_string(),
        latest_version: manifest.version,
        update_available,
        install_mode: install_mode.to_string(),
        notes: manifest.notes,
        release_url,
        download_url: chosen.as_ref().map(|a| a.url.clone()),
        expected_sha256: chosen.as_ref().and_then(|a| a.sha256.clone()),
        asset_name: chosen.as_ref().map(|a| a.name.clone()),
        asset_size: chosen.as_ref().map(|a| a.size).unwrap_or(0),
    })
}

pub fn format_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Download the update binary to a temp directory while streaming progress & computing SHA-256.
pub async fn download_and_verify_update<F>(
    download_url: &str,
    asset_name: &str,
    expected_sha256: Option<&str>,
    mut on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(UpdateProgressEvent),
{
    let client = build_http_client(300)?;

    on_progress(UpdateProgressEvent {
        stage: "downloading".into(),
        downloaded: 0,
        total: 0,
        percent: 0.0,
        message: format!("Đang kết nối tải {asset_name}..."),
    });

    let resp = client
        .get(download_url)
        .send()
        .await
        .map_err(|e| format!("Không thể tải bản cập nhật: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("Tải bản cập nhật thất bại (HTTP {})", resp.status()));
    }

    let total = resp.content_length().unwrap_or(0);
    let update_dir = std::env::temp_dir().join("ai-local-studio-updater");
    std::fs::create_dir_all(&update_dir)
        .map_err(|e| format!("Không thể tạo thư mục tạm cho bản cập nhật: {e}"))?;

    let safe_name = Path::new(asset_name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ai-local-studio-update.exe");
    let target_path = update_dir.join(safe_name);

    let mut file = tokio::fs::File::create(&target_path)
        .await
        .map_err(|e| format!("Không thể tạo tệp tải về: {e}"))?;

    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_reported_pct: i32 = -1;
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("Lỗi mạng khi đang tải bản cập nhật: {e}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Lỗi ghi tệp cập nhật xuống ổ đĩa: {e}"))?;
        hasher.update(&chunk);
        downloaded += chunk.len() as u64;

        let pct = if total > 0 {
            ((downloaded as f64 / total as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        let pct_int = pct as i32;
        if pct_int != last_reported_pct || downloaded == total {
            last_reported_pct = pct_int;
            on_progress(UpdateProgressEvent {
                stage: "downloading".into(),
                downloaded,
                total,
                percent: (pct * 10.0).round() / 10.0,
                message: if total > 0 {
                    format!(
                        "Đang tải {:.1}% ({:.1} / {:.1} MB)...",
                        pct,
                        downloaded as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0
                    )
                } else {
                    format!("Đang tải {:.1} MB...", downloaded as f64 / 1_048_576.0)
                },
            });
        }
    }

    file.flush()
        .await
        .map_err(|e| format!("Lỗi hoàn tất ghi tệp: {e}"))?;
    drop(file);

    on_progress(UpdateProgressEvent {
        stage: "verifying".into(),
        downloaded,
        total,
        percent: 100.0,
        message: "Đang kiểm tra mã toàn vẹn SHA-256...".into(),
    });

    let actual_sha = format_hex(&hasher.finalize());
    if let Some(expected) = expected_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let clean_expected = expected.trim_start_matches("sha256:").to_ascii_lowercase();
        if actual_sha != clean_expected {
            let _ = std::fs::remove_file(&target_path);
            return Err(format!(
                "Mã SHA-256 không khớp (file tải bị lỗi). Mong đợi {clean_expected}, nhận được {actual_sha}."
            ));
        }
    }

    Ok(target_path)
}

/// Escape a path for embedding inside a PowerShell single-quoted string literal (`'...'`).
fn ps_escape(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "''")
}

/// Build the Windows PowerShell script that waits for the current app PID to exit,
/// installs (NSIS silent `/S`) or replaces (Portable `.exe` with `.bak` rollback + retry), and relaunches.
pub fn build_windows_updater_script(
    pid: u32,
    downloaded_exe: &Path,
    current_exe: &Path,
    is_nsis_setup: bool,
) -> String {
    let src = ps_escape(downloaded_exe);
    let dst = ps_escape(current_exe);

    if is_nsis_setup {
        format!(
            "$ErrorActionPreference = 'SilentlyContinue'\r\n\
             $src = '{src}'\r\n\
             $dst = '{dst}'\r\n\
             Wait-Process -Id {pid} -Timeout 30 -ErrorAction SilentlyContinue\r\n\
             Start-Sleep -Milliseconds 700\r\n\
             Start-Process -FilePath $src -ArgumentList '/S' -Wait\r\n\
             Remove-Item -LiteralPath $src -Force -ErrorAction SilentlyContinue\r\n\
             if (Test-Path -LiteralPath $dst) {{ Start-Process -FilePath $dst }}\r\n\
             Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue\r\n"
        )
    } else {
        format!(
            "$ErrorActionPreference = 'Stop'\r\n\
             $src = '{src}'\r\n\
             $dst = '{dst}'\r\n\
             Wait-Process -Id {pid} -Timeout 30 -ErrorAction SilentlyContinue\r\n\
             Start-Sleep -Milliseconds 700\r\n\
             $ok = $false\r\n\
             for ($i = 0; $i -lt 10; $i++) {{\r\n\
               try {{\r\n\
                 if (Test-Path -LiteralPath $dst) {{ Move-Item -LiteralPath $dst -Destination \"$dst.bak\" -Force }}\r\n\
                 Copy-Item -LiteralPath $src -Destination $dst -Force\r\n\
                 $ok = $true\r\n\
                 break\r\n\
               }} catch {{\r\n\
                 if ((Test-Path -LiteralPath \"$dst.bak\") -and (-not (Test-Path -LiteralPath $dst))) {{\r\n\
                   Move-Item -LiteralPath \"$dst.bak\" -Destination $dst -Force -ErrorAction SilentlyContinue\r\n\
                 }}\r\n\
                 Start-Sleep -Milliseconds 500\r\n\
               }}\r\n\
             }}\r\n\
             if ($ok) {{\r\n\
               Remove-Item -LiteralPath \"$dst.bak\" -Force -ErrorAction SilentlyContinue\r\n\
               Remove-Item -LiteralPath $src -Force -ErrorAction SilentlyContinue\r\n\
               Start-Process -FilePath $dst\r\n\
             }}\r\n\
             Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue\r\n"
        )
    }
}

#[cfg(target_os = "windows")]
pub fn launch_self_update_installer(downloaded_exe: &Path, install_mode: &str) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    // Use CREATE_NO_WINDOW alone (combining with DETACHED_PROCESS is invalid in Win32
    // and can cause Windows 11 Terminal to pop up).
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let current_exe = std::env::current_exe()
        .map_err(|e| format!("Không xác định được đường dẫn ứng dụng hiện tại: {e}"))?;
    let pid = std::process::id();
    let is_nsis = install_mode == "nsis"
        || downloaded_exe
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.to_ascii_lowercase().contains("setup"))
            .unwrap_or(false);

    let script_content = build_windows_updater_script(pid, downloaded_exe, &current_exe, is_nsis);
    let script_path = std::env::temp_dir()
        .join("ai-local-studio-updater")
        .join(format!("apply-update-{pid}.ps1"));
    std::fs::write(&script_path, script_content)
        .map_err(|e| format!("Không thể ghi script cập nhật: {e}"))?;

    Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            &script_path.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("Không thể khởi chạy trình cập nhật tự động: {e}"))?;

    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn launch_self_update_installer(_downloaded_exe: &Path, _install_mode: &str) -> Result<(), String> {
    Err("Tự động cài đặt .exe chỉ hỗ trợ trên Windows. Hãy tải bản cập nhật từ trang GitHub Releases.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison() {
        assert_eq!(parse_semver("v0.2.0"), (0, 2, 0));
        assert_eq!(parse_semver("0.10.2-rc1"), (0, 10, 2));
        assert!(is_newer_version("0.2.0", "0.3.0"));
        assert!(is_newer_version("0.2.0", "v0.2.1"));
        assert!(is_newer_version("0.9.9", "1.0.0"));
        assert!(!is_newer_version("0.3.0", "0.3.0"));
        assert!(!is_newer_version("0.3.0", "0.2.9"));
    }

    #[test]
    fn test_pick_asset_by_mode() {
        let manifest = UpdateManifest {
            version: "0.4.0".into(),
            tag: "v0.4.0".into(),
            published_at: None,
            notes: "Changelog".into(),
            setup: Some(ReleaseAssetInfo {
                name: "AI-Local-Studio-v0.4.0-setup.exe".into(),
                url: "https://example.com/setup.exe".into(),
                sha256: Some("abc".into()),
                size: 3_000_000,
            }),
            portable: Some(ReleaseAssetInfo {
                name: "AI-Local-Studio-v0.4.0-portable.exe".into(),
                url: "https://example.com/portable.exe".into(),
                sha256: Some("def".into()),
                size: 7_500_000,
            }),
        };
        assert_eq!(
            pick_asset_for_mode(&manifest, "nsis").unwrap().name,
            "AI-Local-Studio-v0.4.0-setup.exe"
        );
        assert_eq!(
            pick_asset_for_mode(&manifest, "portable").unwrap().name,
            "AI-Local-Studio-v0.4.0-portable.exe"
        );
    }

    #[test]
    fn test_windows_updater_script_variants() {
        let nsis_script = build_windows_updater_script(
            4242,
            Path::new(r"C:\Temp\setup.exe"),
            Path::new(r"C:\Users\Me\AppData\Local\AI Local Studio\ai-local-studio.exe"),
            true,
        );
        assert!(nsis_script.contains("Wait-Process -Id 4242"));
        assert!(nsis_script.contains("Start-Process -FilePath $src -ArgumentList '/S' -Wait"));
        assert!(nsis_script.contains("Start-Process -FilePath $dst"));

        let portable_script = build_windows_updater_script(
            5151,
            Path::new(r"C:\Temp\portable.exe"),
            Path::new(r"C:\Desktop\AI-Local-Studio.exe"),
            false,
        );
        assert!(portable_script.contains("Wait-Process -Id 5151"));
        assert!(portable_script.contains("Move-Item -LiteralPath $dst -Destination \"$dst.bak\" -Force"));
        assert!(portable_script.contains("Copy-Item -LiteralPath $src -Destination $dst -Force"));
    }
}
