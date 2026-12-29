// Tauri v2 global IPC bridge (enabled via app.withGlobalTauri = true)

function getTauri() {
  if (!window.__TAURI__) {
    throw new Error("Ứng dụng cần chạy bên trong AI Local Studio (Tauri Desktop).");
  }
  return window.__TAURI__;
}

export async function invoke(cmd, args = {}) {
  const { core } = getTauri();
  return core.invoke(cmd, args);
}

export async function listen(eventName, handler) {
  const { event } = getTauri();
  return event.listen(eventName, handler);
}

export async function pickDocumentFiles() {
  const tauri = getTauri();
  const dialog = tauri.dialog;
  if (!dialog || !dialog.open) {
    throw new Error("Plugin hộp thoại tệp chưa sẵn sàng.");
  }
  const selected = await dialog.open({
    multiple: true,
    title: "Chọn tài liệu đính kèm (PDF, Word, Excel, TXT, Code)",
    filters: [
      {
        name: "Tài liệu & Code",
        extensions: [
          "pdf", "docx", "xlsx", "xls", "ods", "csv",
          "txt", "md", "json", "xml", "html", "srt", "vtt",
          "rs", "js", "ts", "py", "java", "go", "cpp", "c", "h", "sql", "yaml", "yml", "toml", "log"
        ]
      },
      { name: "Tất cả tệp", extensions: ["*"] }
    ]
  });
  if (!selected) return [];
  return Array.isArray(selected) ? selected : [selected];
}

export function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.25s ease";
    setTimeout(() => el.remove(), 260);
  }, 3600);
}
