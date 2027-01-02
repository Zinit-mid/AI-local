import { invoke, listen, pickDocumentFiles, showToast } from "./js/api.js";
import { renderMarkdown, bindCopyButtons } from "./js/markdown.js";

const state = {
  settings: null,
  ollama: { connected: false, models: [] },
  folders: [],
  assistants: [],
  conversations: [],
  activeFolderId: "all",
  activeConvId: null,
  messages: [],
  attachedDocs: [],
  pendingImages: [], // data URLs
  isStreaming: false,
  streamingText: "",
  // PC Agent
  monitors: [],
  windows: [],
  playbooks: [],
  mcpServers: [],
  mcpToolCount: 0,
  agentMode: "confirm",
  agentRunning: false,
  agentChatBusy: false,
  agentFeed: [], // chronological mix of { type: 'chat' | 'step', ... }
  // Auto-Updater
  appInfo: { version: "0.4.3", install_mode: "portable" },
  pendingUpdate: null,
  isUpdating: false,
  vramTimer: null,
};

// ==================== DOM SHORTCUTS ====================
const $ = (id) => document.getElementById(id);

// ==================== BOOTSTRAP ====================
async function init() {
  bindTitlebarEvents();
  bindNavigation();
  bindChatEvents();
  bindAgentEvents();
  bindMcpEvents();
  bindAssistantEvents();
  bindSettingsEvents();
  bindUpdateEvents();
  bindGlobalShortcuts();

  try {
    state.settings = await invoke("get_settings");
    state.agentMode = state.settings.agent_mode || "confirm";
    applySettingsToUI();
  } catch (err) {
    showToast("Lỗi tải cài đặt: " + err, "error");
  }

  await Promise.all([
    loadAppInfo(),
    loadFolders(),
    loadAssistants(),
    loadConversations(),
    refreshOllama(false),
    loadMonitors(),
    loadWindows(),
    loadAgentPlaybooks(),
    loadMcpServers(),
  ]);

  startVramMonitor();

  if (state.conversations.length === 0) {
    await createNewConversation();
  } else {
    await selectConversation(state.conversations[0].id);
  }

  await setupTauriEventListeners();

  // Background auto-check for updates on startup
  if (state.settings?.auto_check_updates !== false) {
    checkForAppUpdates(false);
  }
}

async function setupTauriEventListeners() {
  await listen("chat-delta", (event) => {
    const { conversation_id, delta } = event.payload;
    if (conversation_id !== state.activeConvId) return;
    state.streamingText += delta;
    updateStreamingBubble(state.streamingText);
  });

  await listen("chat-done", async (event) => {
    const { conversation_id } = event.payload;
    setStreamingUI(false);
    if (conversation_id === state.activeConvId) {
      await loadMessages(conversation_id);
      await loadConversations();
    }
  });

  await listen("agent-status", (event) => {
    const { status, step, max_steps, message } = event.payload;
    const banner = $("agent-status-banner");
    banner.className = `agent-status-banner status-${status}`;
    $("agent-status-text").textContent = message;
    $("agent-step-counter").textContent = `Bước ${step}/${max_steps}`;

    const isDone = ["done", "error", "stopped", "idle"].includes(status);
    setAgentRunningUI(!isDone);
    if (isDone) {
      $("agent-approval-card").classList.add("hidden");
    }
  });

  await listen("agent-pending-action", (event) => {
    const stepEvt = event.payload;
    showPendingApproval(stepEvt);
  });

  await listen("agent-step-logged", (event) => {
    const stepEvt = event.payload;
    $("agent-approval-card").classList.add("hidden");
    state.agentFeed.push({ type: "step", stepEvt });
    renderAgentLogs();
    if (stepEvt.screenshot_b64) {
      displayAgentScreenshot(stepEvt.screenshot_b64, stepEvt.x_pct, stepEvt.y_pct, stepEvt.screen_x, stepEvt.screen_y);
    }
  });

  await listen("update-progress", (event) => {
    renderUpdateProgress(event.payload);
  });
}

// ==================== NAVIGATION & GLOBAL KEYS ====================
function bindNavigation() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      switchView(target);
    });
  });

  $("ollama-pill-rail").addEventListener("click", () => refreshOllama(true));

  $("lightbox").addEventListener("click", () => {
    $("lightbox").classList.add("hidden");
  });
}

function switchView(viewName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
}

function bindGlobalShortcuts() {
  window.addEventListener("keydown", async (e) => {
    if (e.key === "Escape") {
      if (!$("lightbox").classList.contains("hidden")) {
        $("lightbox").classList.add("hidden");
        return;
      }
      if (state.agentRunning) {
        e.preventDefault();
        await triggerEmergencyStop();
      }
    }
  });
}

// ==================== OLLAMA CONNECTION & MODELS ====================
async function refreshOllama(notify = false) {
  const url = state.settings?.ollama_base_url || "http://127.0.0.1:11434/v1";
  try {
    const res = await invoke("check_ollama", { baseUrl: url });
    state.ollama = res;
    updateOllamaStatusUI(res);
    populateModelSelects();
    renderSettingsModelsTable();
    if (notify) {
      if (res.connected) {
        showToast(`Đã kết nối Ollama (${res.models.length} model)`, "success");
      } else {
        showToast(res.error || "Không kết nối được Ollama", "error");
      }
    }
  } catch (err) {
    showToast("Lỗi kiểm tra Ollama: " + err, "error");
  }
}

function updateOllamaStatusUI(res) {
  const badge = $("ollama-badge");
  const rail = $("ollama-pill-rail");
  const settingsBox = $("settings-ollama-status");

  if (res.connected) {
    badge.className = "badge badge-online";
    badge.textContent = `● Ollama Online (${res.models.length} model)`;
    rail.className = "status-dot-btn online";
    rail.title = `Ollama đang chạy tại ${res.base_url}`;
    settingsBox.textContent = `✅ Đã kết nối thành công tới ${res.base_url} — tìm thấy ${res.models.length} model.`;
    settingsBox.style.borderColor = "var(--success)";
  } else {
    badge.className = "badge badge-offline";
    badge.textContent = "● Ollama Offline";
    rail.className = "status-dot-btn offline";
    rail.title = res.error || "Không kết nối được Ollama";
    settingsBox.textContent = `❌ ${res.error || "Không kết nối được tới Ollama."}`;
    settingsBox.style.borderColor = "var(--danger)";
  }
}

function populateModelSelects() {
  const defaultModel = state.settings?.default_model || "qwen3-vl:8b-instruct";
  const models = [...(state.ollama.models || [])];
  if (!models.some((m) => m.name === defaultModel)) {
    models.unshift({
      name: defaultModel,
      size_gb: 0,
      parameter_size: "",
      quantization: "",
      is_vision: defaultModel.toLowerCase().includes("vl"),
    });
  }

  for (const selectId of ["chat-model-select", "agent-model-select"]) {
    const sel = $(selectId);
    const prev = sel.value;
    sel.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.name;
      const visionTag = m.is_vision ? "👁️ " : "";
      const sizeTag = m.size_gb > 0 ? ` (${m.size_gb} GB)` : "";
      opt.textContent = `${visionTag}${m.name}${sizeTag}`;
      sel.appendChild(opt);
    }
    if (prev && models.some((m) => m.name === prev)) {
      sel.value = prev;
    } else if (selectId === "agent-model-select") {
      const vision = models.find((m) => m.is_vision);
      sel.value = vision ? vision.name : defaultModel;
    } else {
      sel.value = defaultModel;
    }
  }
}

// ==================== FOLDERS & CONVERSATIONS ====================
async function loadFolders() {
  state.folders = await invoke("list_folders");
  renderFolderPills();
}

function renderFolderPills() {
  const wrap = $("folder-pills");
  wrap.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.className = `folder-pill ${state.activeFolderId === "all" ? "active" : ""}`;
  allBtn.textContent = "Tất cả";
  allBtn.onclick = () => {
    state.activeFolderId = "all";
    renderFolderPills();
    renderConversations();
  };
  wrap.appendChild(allBtn);

  for (const f of state.folders) {
    const btn = document.createElement("button");
    btn.className = `folder-pill ${state.activeFolderId === f.id ? "active" : ""}`;
    btn.textContent = f.name;
    btn.onclick = () => {
      state.activeFolderId = f.id;
      renderFolderPills();
      renderConversations();
    };
    wrap.appendChild(btn);
  }
}

async function loadConversations() {
  state.conversations = await invoke("list_conversations");
  renderConversations();
}

function renderConversations() {
  const list = $("conv-list");
  const keyword = ($("conv-search").value || "").trim().toLowerCase();
  list.innerHTML = "";

  const filtered = state.conversations.filter((c) => {
    if (state.activeFolderId !== "all" && c.folder_id !== state.activeFolderId) return false;
    if (keyword && !c.title.toLowerCase().includes(keyword)) return false;
    return true;
  });

  if (filtered.length === 0) {
    list.innerHTML = `<div class="muted-hint" style="padding:12px;text-align:center;">Chưa có cuộc trò chuyện nào.</div>`;
    return;
  }

  for (const c of filtered) {
    const row = document.createElement("div");
    row.className = `conv-item ${c.id === state.activeConvId ? "active" : ""}`;
    row.onclick = () => selectConversation(c.id);

    const asst = state.assistants.find((a) => a.id === c.assistant_id);
    const info = document.createElement("div");
    info.className = "conv-item-info";
    info.innerHTML = `
      <div class="conv-item-title">${asst ? asst.icon + " " : "💬 "}${escapeHtmlSimple(c.title)}</div>
      <div class="conv-item-meta">${escapeHtmlSimple(c.model || state.settings?.default_model || "")}</div>
    `;

    const delBtn = document.createElement("button");
    delBtn.className = "conv-del-btn";
    delBtn.textContent = "✕";
    delBtn.title = "Xóa cuộc trò chuyện";
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      await invoke("delete_conversation", { id: c.id });
      await loadConversations();
      if (state.activeConvId === c.id) {
        if (state.conversations.length > 0) {
          await selectConversation(state.conversations[0].id);
        } else {
          await createNewConversation();
        }
      }
    };

    row.appendChild(info);
    row.appendChild(delBtn);
    list.appendChild(row);
  }
}

async function createNewConversation(assistantId = null) {
  const folderId = state.activeFolderId === "all" ? null : state.activeFolderId;
  const model = $("chat-model-select").value || state.settings?.default_model || null;
  const conv = await invoke("create_conversation", {
    title: null,
    folderId,
    assistantId: assistantId || "general",
    model,
  });
  await loadConversations();
  await selectConversation(conv.id);
}

async function selectConversation(convId) {
  state.activeConvId = convId;
  const conv = state.conversations.find((c) => c.id === convId);
  if (conv) {
    $("chat-title-input").value = conv.title;
    if (conv.assistant_id && $("chat-assistant-select").querySelector(`option[value="${conv.assistant_id}"]`)) {
      $("chat-assistant-select").value = conv.assistant_id;
    }
    if (conv.model && $("chat-model-select").querySelector(`option[value="${conv.model}"]`)) {
      $("chat-model-select").value = conv.model;
    }
  }
  renderConversations();
  await Promise.all([loadMessages(convId), loadAttachedDocs(convId)]);
}

// ==================== CHAT & DOCUMENTS ====================
function bindChatEvents() {
  $("btn-new-chat").addEventListener("click", () => createNewConversation());
  $("conv-search").addEventListener("input", renderConversations);

  $("btn-add-folder").addEventListener("click", async () => {
    const name = window.prompt("Nhập tên thư mục mới:");
    if (!name || !name.trim()) return;
    try {
      await invoke("create_folder", { name: name.trim() });
      await loadFolders();
      showToast(`Đã tạo thư mục "${name.trim()}"`, "success");
    } catch (err) {
      showToast(String(err), "error");
    }
  });

  $("chat-title-input").addEventListener("change", async () => {
    if (!state.activeConvId) return;
    const title = $("chat-title-input").value.trim() || "Cuộc trò chuyện mới";
    await invoke("update_conversation", {
      id: state.activeConvId,
      title,
      folderId: null,
      assistantId: null,
      model: null,
    });
    await loadConversations();
  });

  $("chat-assistant-select").addEventListener("change", async () => {
    if (!state.activeConvId) return;
    await invoke("update_conversation", {
      id: state.activeConvId,
      title: null,
      folderId: null,
      assistantId: $("chat-assistant-select").value,
      model: null,
    });
    await loadConversations();
  });

  $("chat-model-select").addEventListener("change", async () => {
    if (!state.activeConvId) return;
    await invoke("update_conversation", {
      id: state.activeConvId,
      title: null,
      folderId: null,
      assistantId: null,
      model: $("chat-model-select").value,
    });
    await loadConversations();
  });

  $("btn-refresh-models").addEventListener("click", () => refreshOllama(true));

  $("btn-clear-chat").addEventListener("click", async () => {
    if (!state.activeConvId) return;
    if (!window.confirm("Xóa toàn bộ tin nhắn trong cuộc trò chuyện này?")) return;
    await invoke("clear_messages", { conversationId: state.activeConvId });
    await loadMessages(state.activeConvId);
  });

  $("btn-attach-doc").addEventListener("click", handleAttachDocs);
  $("btn-attach-doc-2").addEventListener("click", handleAttachDocs);

  initVoice();

  $("btn-attach-image").addEventListener("click", () => $("hidden-image-input").click());
  $("hidden-image-input").addEventListener("change", async (e) => {
    for (const file of e.target.files || []) {
      await addImageFile(file);
    }
    e.target.value = "";
  });

  // Paste images directly with Ctrl+V
  $("chat-input").addEventListener("paste", async (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault();
        const file = item.getAsFile();
        if (file) await addImageFile(file);
      }
    }
  });

  // Drag & drop images into chat area
  const chatMain = document.querySelector(".chat-main");
  chatMain.addEventListener("dragover", (e) => e.preventDefault());
  chatMain.addEventListener("drop", async (e) => {
    e.preventDefault();
    for (const file of e.dataTransfer?.files || []) {
      if (file.type.startsWith("image/")) {
        await addImageFile(file);
      }
    }
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendChat();
    }
  });

  $("btn-send-chat").addEventListener("click", handleSendChat);
  $("btn-stop-chat").addEventListener("click", async () => {
    await invoke("stop_chat_stream");
  });
}

async function addImageFile(file) {
  try {
    const dataUrl = await resizeImageFileToJpeg(file, 1400);
    state.pendingImages.push(dataUrl);
    renderPendingImages();
  } catch (err) {
    showToast("Không đọc được ảnh: " + err, "error");
  }
}

function resizeImageFileToJpeg(file, maxWidth) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reject;
    reader.onload = () => {
      const img = new Image();
      img.onerror = reject;
      img.onload = () => {
        let w = img.width;
        let h = img.height;
        if (w > maxWidth) {
          h = Math.round((h * maxWidth) / w);
          w = maxWidth;
        }
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        resolve(canvas.toDataURL("image/jpeg", 0.85));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

function renderPendingImages() {
  const wrap = $("pending-images");
  wrap.innerHTML = "";
  state.pendingImages.forEach((src, idx) => {
    const div = document.createElement("div");
    div.className = "pending-img-item";
    div.innerHTML = `<img src="${src}" /><button type="button" title="Gỡ ảnh">×</button>`;
    div.querySelector("button").onclick = () => {
      state.pendingImages.splice(idx, 1);
      renderPendingImages();
    };
    wrap.appendChild(div);
  });
}

async function handleAttachDocs() {
  if (!state.activeConvId) return;
  try {
    const paths = await pickDocumentFiles();
    if (!paths.length) return;
    for (const path of paths) {
      const doc = await invoke("attach_document_path", {
        conversationId: state.activeConvId,
        path,
      });
      showToast(`Đã đọc "${doc.file_name}" (${doc.char_count.toLocaleString()} ký tự, ${doc.chunk_count} đoạn)`, "success");
    }
    await loadAttachedDocs(state.activeConvId);
  } catch (err) {
    showToast(String(err), "error");
  }
}

async function loadAttachedDocs(convId) {
  state.attachedDocs = await invoke("list_conversation_docs", { conversationId: convId });
  const wrap = $("attached-docs-list");
  wrap.innerHTML = "";
  if (state.attachedDocs.length === 0) {
    wrap.innerHTML = `<span class="muted-hint">Chưa có tài liệu (hỗ trợ PDF, DOCX, XLSX, CSV, TXT, Code)</span>`;
    return;
  }
  for (const d of state.attachedDocs) {
    const chip = document.createElement("span");
    chip.className = "doc-chip";
    const sizeK = d.char_count >= 1000 ? (d.char_count / 1000).toFixed(1) + "k" : String(d.char_count);
    chip.innerHTML = `📄 ${escapeHtmlSimple(d.file_name)} <span class="muted-hint">(${sizeK} kt)</span> <button title="Gỡ tài liệu">×</button>`;
    chip.querySelector("button").onclick = async () => {
      await invoke("delete_conversation_doc", { docId: d.id });
      await loadAttachedDocs(convId);
    };
    wrap.appendChild(chip);
  }
}

async function loadMessages(convId) {
  state.messages = await invoke("list_messages", { conversationId: convId });
  renderMessages();
}

function renderMessages() {
  const feed = $("chat-messages");
  feed.innerHTML = "";

  if (state.messages.length === 0 && !state.isStreaming) {
    feed.innerHTML = `
      <div class="welcome-screen">
        <h1>AI Local Studio</h1>
        <p class="muted-hint">Không gian làm việc Local AI hoàn toàn riêng tư trên máy bạn — kết hợp sức mạnh <b>Cherry Studio</b> (Chat &amp; Tài liệu) và <b>PC GUI Agent</b> (OpenClaw / UI-TARS).</p>
        <div class="welcome-cards">
          <div class="starter-card" data-prompt="Tóm tắt các ý chính và những điểm cần lưu ý nhất trong tài liệu tôi vừa đính kèm.">
            <strong>📄 Phân tích PDF / Word / Excel</strong>
            <span>Đính kèm hợp đồng, báo cáo, bảng tính rồi hỏi đáp trực tiếp</span>
          </div>
          <div class="starter-card" data-prompt="Dịch đoạn văn bản sau sang tiếng Việt tự nhiên, giữ đúng ngữ cảnh:\n\n">
            <strong>🌐 Dịch thuật tự nhiên</strong>
            <span>Dịch Anh / Trung / Nhật / Hàn sang tiếng Việt không giới hạn API</span>
          </div>
          <div class="starter-card" data-prompt="Hãy đọc toàn bộ chữ và số liệu trong ảnh này, trình bày gọn gàng dạng bảng.">
            <strong>👁️ Đọc ảnh &amp; OCR (Ctrl+V)</strong>
            <span>Dán ảnh chụp màn hình hoặc hóa đơn để Qwen3-VL đọc ngay</span>
          </div>
          <div class="starter-card" data-view-jump="agent">
            <strong>🖥️ Chuyển sang PC GUI Agent</strong>
            <span>Cho Qwen3-VL nhìn màn hình và tự thao tác PC (có hỏi từng bước)</span>
          </div>
        </div>
      </div>
    `;
    feed.querySelectorAll(".starter-card").forEach((card) => {
      card.onclick = () => {
        if (card.dataset.viewJump) {
          switchView(card.dataset.viewJump);
        } else if (card.dataset.prompt) {
          $("chat-input").value = card.dataset.prompt;
          $("chat-input").focus();
        }
      };
    });
    return;
  }

  for (const m of state.messages) {
    feed.appendChild(createMessageNode(m.role, m.content, m.images || [], m.doc_names || []));
  }
  bindCopyButtons(feed);
  feed.scrollTop = feed.scrollHeight;
}

function createMessageNode(role, content, images = [], docNames = [], isStreaming = false) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  if (isStreaming) row.id = "streaming-msg-row";

  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.textContent = role === "user" ? "🧑" : "🤖";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (docNames.length > 0) {
    const tags = document.createElement("div");
    tags.className = "msg-doc-tags";
    for (const dn of docNames) {
      const sp = document.createElement("span");
      sp.className = "msg-doc-tag";
      sp.textContent = "📄 " + dn;
      tags.appendChild(sp);
    }
    bubble.appendChild(tags);
  }

  if (images.length > 0) {
    const imgs = document.createElement("div");
    imgs.className = "msg-images";
    for (const src of images) {
      const img = document.createElement("img");
      img.src = src;
      img.onclick = () => {
        $("lightbox-img").src = src;
        $("lightbox").classList.remove("hidden");
      };
      imgs.appendChild(img);
    }
    bubble.appendChild(imgs);
  }

  const md = document.createElement("div");
  md.className = "md-content";
  md.innerHTML = isStreaming && !content ? "<span class='muted-hint'>Đang suy nghĩ...</span>" : renderMarkdown(content);
  bubble.appendChild(md);

  row.appendChild(avatar);
  row.appendChild(bubble);
  return row;
}

function updateStreamingBubble(text) {
  let row = $("streaming-msg-row");
  const feed = $("chat-messages");
  if (!row) {
    row = createMessageNode("assistant", text, [], [], true);
    feed.appendChild(row);
  } else {
    const md = row.querySelector(".md-content");
    md.innerHTML = renderMarkdown(text);
    bindCopyButtons(md);
  }
  feed.scrollTop = feed.scrollHeight;
}

function setStreamingUI(streaming) {
  state.isStreaming = streaming;
  $("btn-send-chat").classList.toggle("hidden", streaming);
  $("btn-stop-chat").classList.toggle("hidden", !streaming);
  $("chat-input").disabled = streaming;
}

async function handleSendChat() {
  if (state.isStreaming || !state.activeConvId) return;
  const input = $("chat-input");
  const text = input.value.trim();
  const images = [...state.pendingImages];
  if (!text && images.length === 0) return;

  input.value = "";
  state.pendingImages = [];
  renderPendingImages();

  // Optimistically show user message + streaming placeholder
  const docNames = state.attachedDocs.map((d) => d.file_name);
  if (state.messages.length === 0) {
    $("chat-messages").innerHTML = "";
  }
  const feed = $("chat-messages");
  feed.appendChild(createMessageNode("user", text, images, docNames));
  state.streamingText = "";
  setStreamingUI(true);
  feed.appendChild(createMessageNode("assistant", "", [], [], true));
  feed.scrollTop = feed.scrollHeight;

  try {
    await invoke("send_chat_message", {
      conversationId: state.activeConvId,
      content: text,
      images,
      model: $("chat-model-select").value || null,
      assistantId: $("chat-assistant-select").value || null,
    });
  } catch (err) {
    setStreamingUI(false);
    showToast(String(err), "error");
    await loadMessages(state.activeConvId);
  }
}

// ==================== PC GUI AGENT ====================
async function loadMonitors() {
  try {
    state.monitors = await invoke("list_monitors");
    const sel = $("agent-monitor-select");
    sel.innerHTML = "";
    state.monitors.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = String(m.index);
      opt.textContent = `${m.is_primary ? "⭐ " : ""}#${m.index + 1} ${m.name} (${m.width}×${m.height})`;
      sel.appendChild(opt);
    });
  } catch (err) {
    const sel = $("agent-monitor-select");
    sel.innerHTML = `<option value="0">Màn hình chính (#1)</option>`;
  }
}

async function loadWindows() {
  const sel = $("agent-window-select");
  if (!sel) return;
  const prev = sel.value;
  try {
    state.windows = await invoke("list_windows");
    sel.innerHTML = `<option value="">🖥️ Toàn màn hình</option>`;
    for (const w of state.windows) {
      const opt = document.createElement("option");
      opt.value = String(w.id);
      const label = w.title.length > 42 ? w.title.slice(0, 42) + "…" : w.title;
      opt.textContent = `🪟 ${label} (${w.width}×${w.height})`;
      sel.appendChild(opt);
    }
    if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  } catch (err) {
    sel.innerHTML = `<option value="">🖥️ Toàn màn hình</option>`;
  }
}

function getSelectedWindowId() {
  const val = $("agent-window-select")?.value;
  if (!val) return null;
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? n : null;
}

function updateAgentCapabilityBadges() {
  const shellPill = $("cap-shell-pill");
  const shellCb = $("agent-allow-shell");
  if (shellPill && shellCb) {
    if (shellCb.checked) {
      shellPill.textContent = "💻 PowerShell: ĐANG BẬT";
      shellPill.classList.remove("cap-off");
      shellPill.classList.add("cap-warn");
    } else {
      shellPill.textContent = "🔒 PowerShell: Tắt";
      shellPill.classList.remove("cap-warn");
      shellPill.classList.add("cap-off");
    }
  }

  const uiaPill = $("cap-uia-pill");
  const uiaCb = $("agent-enable-uia");
  if (uiaPill && uiaCb) {
    if (uiaCb.checked) {
      uiaPill.textContent = "🎯 UIA: BẬT";
      uiaPill.classList.remove("cap-off");
      uiaPill.classList.add("cap-on");
    } else {
      uiaPill.textContent = "🎯 UIA: Tắt";
      uiaPill.classList.remove("cap-on");
      uiaPill.classList.add("cap-off");
    }
  }

  const mcpPill = $("cap-mcp-pill");
  if (mcpPill) {
    const count = state.mcpToolCount || 0;
    mcpPill.textContent = `🔌 MCP: ${count} tools`;
    mcpPill.classList.toggle("cap-on", count > 0);
    mcpPill.classList.toggle("cap-off", count === 0);
  }
}

function updateAgentChatModeUI() {
  const pill = $("agent-chat-status-pill");
  const input = $("agent-chat-input");
  const sendBtn = $("btn-agent-chat-send");
  if (!pill || !input || !sendBtn) return;

  if (state.agentRunning) {
    pill.textContent = "Chế độ: Chỉnh hướng trực tiếp (đang chạy)";
    pill.classList.add("mode-steer");
    input.placeholder = "Nhắn hướng dẫn sửa ngay cho Agent (vd: Bấm nhầm rồi, cuộn xuống tìm nút Lưu ở góc dưới phải)...";
    sendBtn.textContent = "Chỉnh hướng";
  } else {
    pill.textContent = "Chế độ: Thảo luận & Lập kế hoạch";
    pill.classList.remove("mode-steer");
    input.placeholder = "Chat bàn cách làm với Agent (vd: Tôi muốn xuất báo cáo từ web X sang Excel, nên làm từng bước thế nào?)...";
    sendBtn.textContent = "Gửi";
  }
}

function bindAgentEvents() {
  $("mode-confirm-btn").addEventListener("click", () => setAgentMode("confirm"));
  $("mode-auto-btn").addEventListener("click", () => setAgentMode("auto"));

  // Grouped preset tabs (including Saved Playbooks)
  document.querySelectorAll(".preset-tab[data-preset-cat]").forEach((tab) => {
    tab.addEventListener("click", () => {
      const cat = tab.dataset.presetCat;
      document.querySelectorAll(".preset-tab[data-preset-cat]").forEach((t) => {
        t.classList.toggle("active", t === tab);
      });
      const isPlaybooks = cat === "playbooks";
      $("agent-playbooks-strip").classList.toggle("hidden", !isPlaybooks);
      $("agent-preset-chips").classList.toggle("hidden", isPlaybooks);
      if (!isPlaybooks) {
        document.querySelectorAll("#agent-preset-chips .chip-btn").forEach((chip) => {
          chip.classList.toggle("hidden", chip.dataset.cat !== cat);
        });
      }
    });
  });

  // Preset chips
  document.querySelectorAll(".chip-btn[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("agent-goal-input").value = btn.dataset.preset;
      $("agent-goal-input").focus();
      if (btn.dataset.requireShell === "true" && !$("agent-allow-shell").checked) {
        $("agent-allow-shell").checked = true;
        updateAgentCapabilityBadges();
        showToast("Đã tự động bật 'Cho phép Shell' cho tác vụ PowerShell này.", "info");
      }
    });
  });

  // Sync Shell / UIA / MCP capability pills
  $("agent-allow-shell").addEventListener("change", updateAgentCapabilityBadges);
  $("cap-shell-pill")?.addEventListener("click", () => {
    $("agent-allow-shell").checked = !$("agent-allow-shell").checked;
    updateAgentCapabilityBadges();
  });

  $("agent-enable-uia")?.addEventListener("change", updateAgentCapabilityBadges);
  $("cap-uia-pill")?.addEventListener("click", () => {
    const cb = $("agent-enable-uia");
    if (cb) {
      cb.checked = !cb.checked;
      updateAgentCapabilityBadges();
    }
  });

  $("cap-mcp-pill")?.addEventListener("click", () => {
    switchView("settings");
    setTimeout(() => {
      $("settings-mcp-card")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 60);
  });

  $("btn-refresh-windows")?.addEventListener("click", async () => {
    await loadWindows();
    showToast(`Đã quét ${state.windows.length} cửa sổ đang mở.`, "info");
  });

  updateAgentCapabilityBadges();
  updateAgentChatModeUI();

  // Enter to run in task box (Shift+Enter for newline)
  $("agent-goal-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!state.agentRunning) {
        startPcAgentTask();
      }
    }
  });

  $("btn-test-capture").addEventListener("click", async () => {
    try {
      const idx = Number($("agent-monitor-select").value || 0);
      const windowId = getSelectedWindowId();
      const enableUia = Boolean($("agent-enable-uia")?.checked);
      const cap = await invoke("capture_screen_preview", {
        monitorIndex: idx,
        windowId,
        enableUia,
      });
      displayAgentScreenshot(cap.jpeg_base64, null, null, null, null);
      const uiaCount = cap.ui_elements ? cap.ui_elements.length : 0;
      const targetDesc = cap.target_window_title
        ? `cửa sổ "${cap.target_window_title}"`
        : `màn hình #${cap.monitor_index + 1}`;
      showToast(
        `Đã chụp ${targetDesc} (${cap.orig_width}×${cap.orig_height})${uiaCount > 0 ? ` · UIA tìm thấy ${uiaCount} nút` : ""}`,
        "success"
      );
    } catch (err) {
      showToast(String(err), "error");
    }
  });

  $("btn-agent-start").addEventListener("click", () => startPcAgentTask());
  $("btn-agent-stop").addEventListener("click", triggerEmergencyStop);

  $("btn-approve-step").addEventListener("click", () => sendAgentDecision("approve"));
  $("btn-skip-step").addEventListener("click", () => sendAgentDecision("skip"));
  $("btn-reject-stop").addEventListener("click", () => sendAgentDecision("stop"));

  // Inline guidance inside Approval Card
  const sendApprovalGuide = async () => {
    const inp = $("approval-guide-input");
    const msg = inp.value.trim();
    if (!msg) return;
    inp.value = "";
    await sendAgentGuidance(msg);
  };
  $("btn-approval-guide").addEventListener("click", sendApprovalGuide);
  $("approval-guide-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      sendApprovalGuide();
    }
  });

  // Interactive Chat & Guidance Composer on right panel
  $("btn-agent-chat-send").addEventListener("click", sendAgentChatOrGuidance);
  $("agent-chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendAgentChatOrGuidance();
    }
  });

  // Playbook modal events
  $("btn-open-save-playbook")?.addEventListener("click", () => openPlaybookModal(null));
  $("btn-close-playbook-modal")?.addEventListener("click", closePlaybookModal);
  $("btn-cancel-playbook")?.addEventListener("click", closePlaybookModal);
  $("btn-save-playbook")?.addEventListener("click", savePlaybookFromModal);
  $("playbook-modal")?.addEventListener("click", (e) => {
    if (e.target === $("playbook-modal")) closePlaybookModal();
  });

  // Reset session button
  $("btn-clear-agent-log").addEventListener("click", async () => {
    state.agentFeed = [];
    renderAgentLogs();
    try {
      await invoke("clear_pc_agent_session");
      showToast("Đã tạo phiên PC Agent mới (xóa ngữ cảnh cũ).", "info");
    } catch (err) {
      showToast(String(err), "error");
    }
  });
}

// ==================== PLAYBOOKS (SAVED WORKFLOWS) ====================
async function loadAgentPlaybooks() {
  try {
    state.playbooks = await invoke("list_agent_playbooks");
    renderAgentPlaybooks();
  } catch (err) {
    console.error("loadAgentPlaybooks error:", err);
  }
}

function renderAgentPlaybooks() {
  const strip = $("agent-playbooks-strip");
  const badge = $("playbook-count-badge");
  if (!strip) return;
  if (badge) badge.textContent = String(state.playbooks.length);

  if (state.playbooks.length === 0) {
    strip.innerHTML = `<span class="muted-hint" style="font-size:12px;">Chưa có quy trình nào. Sau khi dạy Agent làm xong 1 việc, bấm <b>💾 Lưu quy trình</b> để lần sau bấm 1 nút chạy lại!</span>`;
    return;
  }

  strip.innerHTML = "";
  for (const pb of state.playbooks) {
    const chip = document.createElement("div");
    chip.className = "playbook-chip";
    chip.title = `${pb.goal}${pb.instructions ? "\n\nHướng dẫn đã lưu:\n" + pb.instructions : ""}`;
    chip.innerHTML = `
      <span class="playbook-chip-name">⭐ ${escapeHtmlSimple(pb.name)}</span>
      <button type="button" class="playbook-chip-btn run-btn" title="Chạy ngay quy trình này">▶ Chạy</button>
      <button type="button" class="playbook-chip-btn edit-btn" title="Sửa quy trình">✏️</button>
      <button type="button" class="playbook-chip-btn del-btn" title="Xóa quy trình">✕</button>
    `;
    chip.querySelector(".playbook-chip-name").onclick = () => {
      $("agent-goal-input").value = pb.goal;
      $("agent-allow-shell").checked = Boolean(pb.allow_shell);
      if ($("agent-auto-minimize")) $("agent-auto-minimize").checked = Boolean(pb.auto_minimize);
      setAgentMode(pb.mode || "confirm");
      updateAgentCapabilityBadges();
      $("agent-goal-input").focus();
      showToast(`Đã nạp quy trình "${pb.name}" vào ô giao việc.`, "info");
    };
    chip.querySelector(".run-btn").onclick = () => runAgentPlaybook(pb);
    chip.querySelector(".edit-btn").onclick = () => openPlaybookModal(pb);
    chip.querySelector(".del-btn").onclick = () => deleteAgentPlaybook(pb);
    strip.appendChild(chip);
  }
}

async function openPlaybookModal(existingPb = null) {
  const modal = $("playbook-modal");
  if (!modal) return;
  if (existingPb) {
    $("playbook-modal-title").textContent = "✏️ Chỉnh sửa Quy trình mẫu";
    $("pb-id").value = existingPb.id;
    $("pb-name").value = existingPb.name;
    $("pb-goal").value = existingPb.goal;
    $("pb-instructions").value = existingPb.instructions || "";
    $("pb-mode").value = existingPb.mode || "confirm";
    $("pb-allow-shell").checked = Boolean(existingPb.allow_shell);
    $("pb-auto-minimize").checked = Boolean(existingPb.auto_minimize);
  } else {
    $("playbook-modal-title").textContent = "💾 Lưu thành Quy trình mẫu (Playbook)";
    $("pb-id").value = "";
    const curGoal = $("agent-goal-input").value.trim();
    $("pb-name").value = curGoal ? curGoal.slice(0, 40) : "";
    $("pb-goal").value = curGoal;
    $("pb-mode").value = state.agentMode || "confirm";
    $("pb-allow-shell").checked = Boolean($("agent-allow-shell").checked);
    $("pb-auto-minimize").checked = Boolean($("agent-auto-minimize")?.checked);
    try {
      const draft = await invoke("get_agent_playbook_draft");
      $("pb-instructions").value = draft || "";
    } catch {
      $("pb-instructions").value = "";
    }
  }
  modal.classList.remove("hidden");
  $("pb-name").focus();
}

function closePlaybookModal() {
  $("playbook-modal")?.classList.add("hidden");
}

async function savePlaybookFromModal() {
  const id = $("pb-id").value.trim() || null;
  const name = $("pb-name").value.trim();
  const goal = $("pb-goal").value.trim();
  const instructions = $("pb-instructions").value.trim();
  const mode = $("pb-mode").value || "confirm";
  const allowShell = Boolean($("pb-allow-shell").checked);
  const autoMinimize = Boolean($("pb-auto-minimize").checked);

  if (!name || !goal) {
    showToast("Hãy nhập đầy đủ Tên quy trình và Mục tiêu công việc.", "error");
    return;
  }
  try {
    await invoke("save_agent_playbook", {
      id,
      name,
      goal,
      instructions,
      allowShell,
      mode,
      autoMinimize,
    });
    closePlaybookModal();
    await loadAgentPlaybooks();
    showToast(`💾 Đã lưu quy trình "${name}"! Lần sau chỉ cần bấm ▶ Chạy.`, "success");
  } catch (err) {
    showToast(String(err), "error");
  }
}

async function deleteAgentPlaybook(pb) {
  if (!confirm(`Xóa quy trình "${pb.name}"?`)) return;
  try {
    await invoke("delete_agent_playbook", { id: pb.id });
    await loadAgentPlaybooks();
    showToast(`Đã xóa quy trình "${pb.name}".`, "info");
  } catch (err) {
    showToast(String(err), "error");
  }
}

async function runAgentPlaybook(pb) {
  if (state.agentRunning) {
    showToast("PC Agent đang chạy tác vụ khác. Hãy dừng trước khi chạy quy trình mới.", "error");
    return;
  }
  $("agent-goal-input").value = pb.goal;
  $("agent-allow-shell").checked = Boolean(pb.allow_shell);
  if ($("agent-auto-minimize")) $("agent-auto-minimize").checked = Boolean(pb.auto_minimize);
  setAgentMode(pb.mode || "confirm");
  updateAgentCapabilityBadges();
  await startPcAgentTask(pb.instructions || null, pb.name);
}

// ==================== MCP SERVERS (SETTINGS) ====================
function bindMcpEvents() {
  document.querySelectorAll(".mcp-preset-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const name = btn.dataset.mcpName;
      const command = btn.dataset.mcpCmd;
      const args = (btn.dataset.mcpArgs || "").split(/\s+/).filter(Boolean);
      try {
        await invoke("save_mcp_server", {
          id: null,
          name,
          command,
          args,
          enabled: true,
        });
        await loadMcpServers();
        showToast(`Đã thêm MCP server "${name}". Bấm "🔌 Kết nối" để kích hoạt!`, "success");
      } catch (err) {
        showToast(String(err), "error");
      }
    });
  });

  $("btn-add-mcp-server")?.addEventListener("click", async () => {
    const name = $("mcp-input-name").value.trim();
    const command = $("mcp-input-cmd").value.trim();
    const argsRaw = $("mcp-input-args").value.trim();
    if (!name || !command) {
      showToast("Hãy nhập Tên và Lệnh chạy MCP server.", "error");
      return;
    }
    const args = argsRaw ? argsRaw.split(/\s+/).filter(Boolean) : [];
    try {
      await invoke("save_mcp_server", { id: null, name, command, args, enabled: true });
      $("mcp-input-name").value = "";
      $("mcp-input-cmd").value = "";
      $("mcp-input-args").value = "";
      await loadMcpServers();
      showToast(`Đã lưu MCP server "${name}".`, "success");
    } catch (err) {
      showToast(String(err), "error");
    }
  });
}

async function loadMcpServers() {
  try {
    state.mcpServers = await invoke("list_mcp_servers");
    state.mcpToolCount = state.mcpServers.reduce((acc, s) => acc + (s.connected ? s.tool_count : 0), 0);
    renderMcpServers();
    updateAgentCapabilityBadges();
  } catch (err) {
    console.error("loadMcpServers error:", err);
  }
}

function renderMcpServers() {
  const list = $("mcp-servers-list");
  const totalBadge = $("mcp-total-tools-badge");
  if (totalBadge) {
    totalBadge.textContent = `${state.mcpToolCount} tools đang kết nối`;
  }
  if (!list) return;

  if (state.mcpServers.length === 0) {
    list.innerHTML = `<div class="muted-hint">Chưa có MCP server nào. Bấm nút Thêm nhanh phía trên (vd: Playwright MCP) để bắt đầu.</div>`;
    return;
  }

  list.innerHTML = "";
  for (const s of state.mcpServers) {
    const row = document.createElement("div");
    row.className = "mcp-server-row";
    const statusBadge = s.connected
      ? `<span class="badge" style="background:rgba(16,185,129,0.2);color:#6ee7b7;">🟢 Đã kết nối · ${s.tool_count} tools</span>`
      : `<span class="badge">⚪ Chưa kết nối</span>`;
    const errHtml = s.last_error
      ? `<div class="mcp-server-err">⚠️ ${escapeHtmlSimple(s.last_error)}</div>`
      : "";
    row.innerHTML = `
      <div class="mcp-server-info">
        <div class="mcp-server-title">
          <span>🔌 ${escapeHtmlSimple(s.name)}</span>
          ${statusBadge}
        </div>
        <div class="mcp-server-cmd">${escapeHtmlSimple(s.command)} ${escapeHtmlSimple((s.args || []).join(" "))}</div>
        ${errHtml}
      </div>
      <div class="mcp-server-actions">
        <button type="button" class="btn ${s.connected ? "btn-secondary" : "btn-primary"} btn-sm mcp-toggle-btn">
          ${s.connected ? "⏹ Ngắt" : "🔌 Kết nối"}
        </button>
        <button type="button" class="btn btn-ghost btn-sm mcp-del-btn" title="Xóa MCP server">🗑️</button>
      </div>
    `;
    const toggleBtn = row.querySelector(".mcp-toggle-btn");
    toggleBtn.onclick = async () => {
      toggleBtn.disabled = true;
      try {
        if (s.connected) {
          await invoke("disconnect_mcp_server", { id: s.id });
          showToast(`Đã ngắt kết nối MCP "${s.name}".`, "info");
        } else {
          toggleBtn.textContent = "⏳ Đang kết nối...";
          const tools = await invoke("connect_mcp_server", { id: s.id });
          showToast(`✅ Đã kết nối MCP "${s.name}" (${tools.length} tools sẵn sàng)!`, "success");
        }
      } catch (err) {
        showToast(String(err), "error");
      } finally {
        await loadMcpServers();
      }
    };
    row.querySelector(".mcp-del-btn").onclick = async () => {
      if (!confirm(`Xóa MCP server "${s.name}"?`)) return;
      try {
        await invoke("delete_mcp_server", { id: s.id });
        await loadMcpServers();
      } catch (err) {
        showToast(String(err), "error");
      }
    };
    list.appendChild(row);
  }
}

async function startPcAgentTask(playbookInstructions = null, playbookName = null) {
  const goal = $("agent-goal-input").value.trim();
  if (!goal) {
    showToast("Hãy nhập mục tiêu bạn muốn PC Agent thực hiện.", "error");
    $("agent-goal-input").focus();
    return;
  }

  const autoMinimize = Boolean($("agent-auto-minimize")?.checked);
  const enableUia = Boolean($("agent-enable-uia")?.checked);
  const windowId = getSelectedWindowId();

  state.agentFeed.push({
    type: "chat",
    role: "user",
    meta: playbookName ? `⭐ Chạy Quy trình: ${playbookName}` : "🎯 Giao việc cho PC Agent",
    text: goal,
  });
  renderAgentLogs();
  setAgentRunningUI(true);

  if (state.agentMode === "auto" && autoMinimize) {
    showToast("Đang thu nhỏ cửa sổ để AI quan sát màn hình... (sẽ tự mở lại khi xong)", "info");
  }

  try {
    await invoke("start_pc_agent", {
      goal,
      mode: state.agentMode,
      model: $("agent-model-select").value || null,
      monitorIndex: Number($("agent-monitor-select").value || 0),
      windowId,
      enableUia,
      allowShell: $("agent-allow-shell").checked,
      maxSteps: Number($("agent-max-steps").value || 15),
      stepDelayMs: Number($("agent-delay-ms").value || 900),
      autoMinimize,
      keepHistory: true,
      playbookInstructions: playbookInstructions || null,
    });
  } catch (err) {
    setAgentRunningUI(false);
    showToast(String(err), "error");
  }
}

async function sendAgentGuidance(msg) {
  try {
    const mode = await invoke("guide_pc_agent", { message: msg });
    if (mode === "immediate") {
      $("agent-approval-card").classList.add("hidden");
      showToast("💬 Đã gửi chỉnh hướng — AI đang tính lại bước hiện tại!", "success");
    } else if (mode === "queued") {
      state.agentFeed.push({
        type: "chat",
        role: "guide",
        meta: "💬 Chỉ dẫn gửi giữa chừng (chờ bước tiếp theo)",
        text: msg,
      });
      renderAgentLogs();
      showToast("💬 Đã đưa chỉ dẫn vào hàng đợi cho bước tiếp theo.", "info");
    } else {
      state.agentFeed.push({
        type: "chat",
        role: "guide",
        meta: "💬 Ghi chú hướng dẫn cho lần chạy tới",
        text: msg,
      });
      renderAgentLogs();
      showToast("Đã lưu hướng dẫn vào ngữ cảnh phiên hiện tại.", "info");
    }
  } catch (err) {
    showToast(String(err), "error");
  }
}

async function sendAgentChatOrGuidance() {
  const input = $("agent-chat-input");
  const msg = input.value.trim();
  if (!msg) return;

  if (state.agentRunning) {
    input.value = "";
    await sendAgentGuidance(msg);
    return;
  }

  if (state.agentChatBusy) return;
  state.agentChatBusy = true;
  input.value = "";
  const sendBtn = $("btn-agent-chat-send");
  sendBtn.disabled = true;

  const includeScreen = Boolean($("agent-chat-include-screen")?.checked);
  state.agentFeed.push({
    type: "chat",
    role: "user",
    meta: includeScreen ? "👤 Bạn (kèm ảnh màn hình)" : "👤 Bạn",
    text: msg,
  });
  const pendingIdx = state.agentFeed.length;
  state.agentFeed.push({
    type: "chat",
    role: "assistant",
    meta: "🤖 PC Agent đang suy nghĩ...",
    text: "Đang phân tích yêu cầu và lập kế hoạch...",
    pending: true,
  });
  renderAgentLogs();

  try {
    const reply = await invoke("chat_pc_agent", {
      message: msg,
      model: $("agent-model-select").value || null,
      monitorIndex: Number($("agent-monitor-select").value || 0),
      windowId: getSelectedWindowId(),
      includeScreen,
      allowShell: $("agent-allow-shell").checked,
    });
    state.agentFeed[pendingIdx] = {
      type: "chat",
      role: "assistant",
      meta: "🤖 PC Agent (Tư vấn & Kế hoạch)",
      text: reply,
      markdown: true,
    };
    if (!$("agent-goal-input").value.trim()) {
      $("agent-goal-input").value = msg;
    }
  } catch (err) {
    state.agentFeed[pendingIdx] = {
      type: "chat",
      role: "assistant",
      meta: "❌ Lỗi trao đổi với PC Agent",
      text: String(err),
    };
    showToast(String(err), "error");
  } finally {
    state.agentChatBusy = false;
    sendBtn.disabled = false;
    renderAgentLogs();
  }
}

function setAgentMode(mode) {
  state.agentMode = mode;
  $("mode-confirm-btn").classList.toggle("active", mode === "confirm");
  $("mode-auto-btn").classList.toggle("active", mode === "auto");
}

function setAgentRunningUI(running) {
  state.agentRunning = running;
  $("btn-agent-start").disabled = running;
  $("btn-agent-stop").disabled = !running;
  updateAgentChatModeUI();
}

async function triggerEmergencyStop() {
  try {
    await invoke("stop_pc_agent");
    $("agent-approval-card").classList.add("hidden");
    showToast("🛑 Đã gửi lệnh DỪNG KHẨN CẤP tới PC Agent!", "error");
  } catch (err) {
    showToast(String(err), "error");
  }
}

async function sendAgentDecision(decision) {
  try {
    await invoke("approve_agent_step", { decision });
    $("agent-approval-card").classList.add("hidden");
  } catch (err) {
    showToast(String(err), "error");
  }
}

function showPendingApproval(stepEvt) {
  const card = $("agent-approval-card");
  card.classList.remove("hidden");
  $("approval-action").textContent = `Bước ${stepEvt.step}: ${stepEvt.action_label}`;
  $("approval-thought").textContent = `💭 Lý do AI: ${stepEvt.thought}`;
  $("approval-coords").textContent =
    stepEvt.screen_x != null && stepEvt.screen_y != null
      ? `Tọa độ màn hình: (${stepEvt.screen_x}, ${stepEvt.screen_y})`
      : "";
  const guideInp = $("approval-guide-input");
  if (guideInp) guideInp.value = "";

  if (stepEvt.screenshot_b64) {
    displayAgentScreenshot(stepEvt.screenshot_b64, stepEvt.x_pct, stepEvt.y_pct, stepEvt.screen_x, stepEvt.screen_y);
  }
}

function displayAgentScreenshot(b64, xPct, yPct, screenX, screenY) {
  $("screen-placeholder").classList.add("hidden");
  const wrap = $("screen-canvas-wrap");
  wrap.classList.remove("hidden");
  $("agent-screen-img").src = `data:image/jpeg;base64,${b64}`;

  const ch = $("agent-crosshair");
  if (xPct != null && yPct != null) {
    ch.classList.remove("hidden");
    ch.style.left = `${xPct}%`;
    ch.style.top = `${yPct}%`;
    $("crosshair-label").textContent =
      screenX != null && screenY != null ? `(${screenX}, ${screenY})` : `${xPct}%, ${yPct}%`;
  } else {
    ch.classList.add("hidden");
  }
}

function renderAgentLogs() {
  const list = $("agent-log-list");
  list.innerHTML = "";
  if (state.agentFeed.length === 0) {
    list.innerHTML = `<div class="muted-hint empty-log">Bạn có thể <b>chat bàn kế hoạch</b> với Agent ở ô bên dưới trước khi chạy, hoặc nhập thẳng công việc vào khung <b>🎯 Giao việc cho PC Agent</b>. Dạy xong 1 quy trình, bấm <b>💾 Lưu quy trình</b> để lần sau chạy lại chỉ bằng 1 click!</div>`;
    return;
  }

  const statusMap = {
    executed: "✅ Đã chạy",
    skipped: "⏭️ Bỏ qua",
    guided: "💬 Đã chỉnh hướng",
    done: "🎉 Hoàn thành",
    error: "❌ Lỗi",
    stopped: "🛑 Đã dừng",
    pending: "⏳ Chờ duyệt",
  };

  for (const entry of state.agentFeed) {
    if (entry.type === "chat") {
      const bubble = document.createElement("div");
      bubble.className = `agent-chat-bubble role-${entry.role}`;
      const bodyHtml = entry.markdown
        ? `<div class="md-body">${renderMarkdown(entry.text)}</div>`
        : `<div>${escapeHtmlSimple(entry.text)}</div>`;
      bubble.innerHTML = `
        <div class="agent-chat-bubble-meta">${escapeHtmlSimple(entry.meta || "")}</div>
        ${bodyHtml}
      `;
      list.appendChild(bubble);
      if (entry.markdown) {
        bindCopyButtons(bubble);
      }
      continue;
    }

    const item = entry.stepEvt;
    const card = document.createElement("div");
    card.className = `step-card${item.status === "guided" ? " status-guided" : ""}`;
    card.innerHTML = `
      <div class="step-card-head">
        <strong>Bước #${item.step}</strong>
        <span class="badge">${statusMap[item.status] || item.status}</span>
      </div>
      <div class="step-card-action">${escapeHtmlSimple(item.action_label)}</div>
      <div class="step-card-thought">${escapeHtmlSimple(item.thought)}</div>
      <div class="step-card-detail">${escapeHtmlSimple(item.detail)}</div>
    `;
    card.onclick = () => {
      if (item.screenshot_b64) {
        displayAgentScreenshot(item.screenshot_b64, item.x_pct, item.y_pct, item.screen_x, item.screen_y);
      }
    };
    list.appendChild(card);
  }

  list.scrollTop = list.scrollHeight;
}

// ==================== ASSISTANTS ====================
async function loadAssistants() {
  state.assistants = await invoke("list_assistants");
  renderAssistantSelect();
  renderAssistantsGrid();
}

function renderAssistantSelect() {
  const sel = $("chat-assistant-select");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const a of state.assistants) {
    const opt = document.createElement("option");
    opt.value = a.id;
    opt.textContent = `${a.icon} ${a.name}`;
    sel.appendChild(opt);
  }
  if (prev && state.assistants.some((a) => a.id === prev)) {
    sel.value = prev;
  }
}

function renderAssistantsGrid() {
  const grid = $("assistants-grid");
  grid.innerHTML = "";
  for (const a of state.assistants) {
    const card = document.createElement("div");
    card.className = "assistant-card";
    card.innerHTML = `
      <div class="assistant-card-head">
        <div class="assistant-icon">${escapeHtmlSimple(a.icon)}</div>
        <div>
          <strong>${escapeHtmlSimple(a.name)}</strong>
          <div class="muted-hint">${a.temperature != null ? `Temp: ${a.temperature}` : "Temp mặc định"}</div>
        </div>
      </div>
      <div class="muted-hint">${escapeHtmlSimple(a.description)}</div>
      <div class="assistant-card-actions">
        <button class="btn btn-primary btn-sm btn-use">💬 Dùng ngay</button>
        <button class="btn btn-secondary btn-sm btn-edit">✏️ Sửa</button>
        <button class="btn btn-ghost btn-sm btn-del">🗑️</button>
      </div>
    `;

    card.querySelector(".btn-use").onclick = async () => {
      await createNewConversation(a.id);
      switchView("chat");
    };
    card.querySelector(".btn-edit").onclick = () => openAssistantEditor(a);
    card.querySelector(".btn-del").onclick = async () => {
      if (!window.confirm(`Xóa trợ lý "${a.name}"?`)) return;
      await invoke("delete_assistant", { id: a.id });
      await loadAssistants();
    };
    grid.appendChild(card);
  }
}

function openAssistantEditor(a = null) {
  $("assistant-editor").classList.remove("hidden");
  $("assistant-editor-title").textContent = a ? `Chỉnh sửa trợ lý: ${a.name}` : "Tạo trợ lý mới";
  $("asst-id").value = a?.id || "";
  $("asst-icon").value = a?.icon || "🤖";
  $("asst-name").value = a?.name || "";
  $("asst-desc").value = a?.description || "";
  $("asst-temp").value = a?.temperature != null ? String(a.temperature) : "";
  $("asst-prompt").value = a?.system_prompt || "";
  $("assistant-editor").scrollIntoView({ behavior: "smooth" });
}

function bindAssistantEvents() {
  $("btn-new-assistant").addEventListener("click", () => openAssistantEditor(null));
  $("btn-cancel-assistant").addEventListener("click", () => $("assistant-editor").classList.add("hidden"));

  $("btn-save-assistant").addEventListener("click", async () => {
    const tempStr = $("asst-temp").value.trim();
    const temperature = tempStr === "" ? null : Number(tempStr);
    try {
      await invoke("save_assistant", {
        id: $("asst-id").value || null,
        name: $("asst-name").value,
        icon: $("asst-icon").value,
        description: $("asst-desc").value,
        systemPrompt: $("asst-prompt").value,
        temperature,
      });
      $("assistant-editor").classList.add("hidden");
      await loadAssistants();
      showToast("Đã lưu trợ lý thành công!", "success");
    } catch (err) {
      showToast(String(err), "error");
    }
  });
}

// ==================== SETTINGS ====================
function applySettingsToUI() {
  const s = state.settings;
  if (!s) return;
  $("set-ollama-url").value = s.ollama_base_url;
  $("set-default-model").value = s.default_model;
  $("set-temperature").value = String(s.temperature);
  $("set-timeout").value = String(s.request_timeout_secs);
  $("set-max-chunks").value = String(s.max_doc_chunks);
  $("set-chunk-size").value = String(s.chunk_size_chars);
  $("set-agent-mode").value = s.agent_mode;
  $("set-agent-max-steps").value = String(s.agent_max_steps);
  $("set-agent-delay").value = String(s.agent_step_delay_ms);
  $("set-agent-img-width").value = String(s.agent_max_image_width);
  $("set-agent-allow-shell").checked = Boolean(s.agent_allow_shell);
  $("set-auto-check-updates").checked = s.auto_check_updates !== false;
  $("set-auto-install-updates").checked = Boolean(s.auto_install_updates);
  $("set-asr-model").value = s.asr_model || "small";
  $("set-asr-language").value = s.asr_language || "vi";

  // Sync PC Agent view controls
  setAgentMode(s.agent_mode);
  $("agent-max-steps").value = String(s.agent_max_steps);
  $("agent-delay-ms").value = String(s.agent_step_delay_ms);
  $("agent-allow-shell").checked = Boolean(s.agent_allow_shell);
  updateAgentCapabilityBadges();
}

function renderSettingsModelsTable() {
  const tbody = $("settings-models-tbody");
  tbody.innerHTML = "";
  const models = state.ollama.models || [];
  if (models.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted-hint">Không tìm thấy model nào trong Ollama. Hãy chạy <code>ollama pull qwen3-vl:8b-instruct</code>.</td></tr>`;
    return;
  }
  for (const m of models) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${escapeHtmlSimple(m.name)}</code></td>
      <td>${m.is_vision ? '<span class="badge badge-cyan">👁️ Vision + PC Agent</span>' : '<span class="badge">💬 Text</span>'}</td>
      <td>${escapeHtmlSimple([m.parameter_size, m.quantization].filter(Boolean).join(" · ") || "—")}</td>
      <td>${m.size_gb > 0 ? m.size_gb + " GB" : "—"}</td>
      <td><button class="btn btn-secondary btn-sm">Đặt mặc định</button></td>
    `;
    tr.querySelector("button").onclick = () => {
      $("set-default-model").value = m.name;
      showToast(`Đã chọn "${m.name}" — nhớ bấm Lưu cài đặt`, "info");
    };
    tbody.appendChild(tr);
  }
}

function bindSettingsEvents() {
  $("btn-test-ollama").addEventListener("click", async () => {
    state.settings.ollama_base_url = $("set-ollama-url").value.trim() || "http://127.0.0.1:11434/v1";
    await refreshOllama(true);
  });

  $("btn-save-settings").addEventListener("click", async () => {
    const updated = {
      ollama_base_url: $("set-ollama-url").value.trim() || "http://127.0.0.1:11434/v1",
      default_model: $("set-default-model").value.trim() || "qwen3-vl:8b-instruct",
      temperature: Number($("set-temperature").value || 0.3),
      request_timeout_secs: Number($("set-timeout").value || 180),
      max_doc_chunks: Number($("set-max-chunks").value || 6),
      chunk_size_chars: Number($("set-chunk-size").value || 1600),
      agent_mode: $("set-agent-mode").value || "confirm",
      agent_max_steps: Number($("set-agent-max-steps").value || 15),
      agent_step_delay_ms: Number($("set-agent-delay").value || 900),
      agent_allow_shell: $("set-agent-allow-shell").checked,
      agent_max_image_width: Number($("set-agent-img-width").value || 1280),
      auto_check_updates: $("set-auto-check-updates").checked,
      auto_install_updates: $("set-auto-install-updates").checked,
      asr_model: $("set-asr-model").value || "small",
      asr_language: $("set-asr-language").value || "vi",
    };
    try {
      await invoke("save_settings", { settings: updated });
      state.settings = updated;
      applySettingsToUI();
      await refreshOllama(false);
      showToast("Đã lưu cài đặt thành công!", "success");
    } catch (err) {
      showToast("Lỗi lưu cài đặt: " + err, "error");
    }
  });
}

// ==================== AUTO-UPDATER ====================
async function loadAppInfo() {
  try {
    const info = await invoke("get_app_info");
    state.appInfo = info;
    $("app-version-badge").textContent = `v${info.version}`;
    if ($("titlebar-version")) {
      $("titlebar-version").textContent = `v${info.version}`;
    }
    const modeLabel =
      info.install_mode === "nsis"
        ? "Bộ cài Windows (NSIS)"
        : info.install_mode === "portable"
        ? "Bản chạy ngay (Portable)"
        : "Desktop";
    $("app-install-mode-badge").textContent = modeLabel;
  } catch {
    // Ignore on non-Tauri preview
  }
}

// ==================== TOP TITLEBAR & LIVE GPU VRAM ====================
function bindTitlebarEvents() {
  const dragEl = $("titlebar-drag");
  if (dragEl) {
    dragEl.addEventListener("mousedown", (e) => {
      if (e.buttons === 1 && e.detail === 1) {
        invoke("window_control", { action: "start_dragging" }).catch(() => {});
      }
    });
    dragEl.addEventListener("dblclick", () => {
      invoke("window_control", { action: "toggle_maximize" }).catch(() => {});
    });
  }

  $("btn-win-min")?.addEventListener("click", () => {
    invoke("window_control", { action: "minimize" }).catch(() => {});
  });
  $("btn-win-max")?.addEventListener("click", async () => {
    try {
      const maximized = await invoke("window_control", { action: "toggle_maximize" });
      $("btn-win-max").textContent = maximized ? "❐" : "▢";
    } catch {}
  });
  $("btn-win-close")?.addEventListener("click", () => {
    invoke("window_control", { action: "close" }).catch(() => {});
  });

  $("btn-unload-vram")?.addEventListener("click", async () => {
    const btn = $("btn-unload-vram");
    btn.disabled = true;
    const prev = btn.textContent;
    btn.textContent = "Đang xả...";
    try {
      const count = await invoke("unload_ollama_vram");
      if (count > 0) {
        showToast(`🧹 Đã xả ${count} model khỏi VRAM (sẵn sàng chơi game!)`, "success");
      } else {
        showToast("Hiện không có model Ollama nào đang chiếm VRAM.", "info");
      }
      await refreshGpuVram();
    } catch (err) {
      showToast("Lỗi xả VRAM: " + err, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = prev;
    }
  });
}

function startVramMonitor() {
  if (state.vramTimer) clearInterval(state.vramTimer);
  void refreshGpuVram();
  state.vramTimer = setInterval(() => {
    if (!document.hidden) void refreshGpuVram();
  }, 3000);
}

async function refreshGpuVram() {
  try {
    const stats = await invoke("get_gpu_vram");
    renderVramStats(stats);
  } catch {
    // Ignore silently if unavailable
  }
}

function renderVramStats(s) {
  const pill = $("vram-pill");
  const gpuNameEl = $("vram-gpu-name");
  const textEl = $("vram-text");
  const fillEl = $("vram-bar-fill");
  const pctEl = $("vram-pct");
  const unloadBtn = $("btn-unload-vram");
  if (!pill) return;

  const hasLoadedModels = Array.isArray(s.loaded_models) && s.loaded_models.length > 0;
  unloadBtn?.classList.toggle("hidden", !hasLoadedModels);

  if (!s.available) {
    gpuNameEl.textContent = "GPU";
    textEl.textContent = "VRAM: N/A";
    fillEl.style.width = "0%";
    fillEl.className = "vram-bar-fill";
    pctEl.textContent = "--%";
    pill.title = "Không phát hiện nvidia-smi hoặc model Ollama đang chạy trên GPU.";
    return;
  }

  gpuNameEl.textContent = s.gpu_name || "GPU";

  if (s.total_mb > 0) {
    const usedGb = Number(s.used_gb || 0).toFixed(1);
    const totalGb = Number(s.total_gb || 0).toFixed(1);
    const pct = Math.max(0, Math.min(100, Number(s.percent || 0)));
    textEl.textContent = `VRAM ${usedGb} / ${totalGb} GB`;
    pctEl.textContent = `${Math.round(pct)}%`;
    fillEl.style.width = `${pct}%`;
    fillEl.className = `vram-bar-fill${pct >= 88 ? " crit" : pct >= 70 ? " warn" : ""}`;

    const lines = [
      `GPU: ${s.gpu_name}`,
      `VRAM: ${s.used_mb} / ${s.total_mb} MB (${usedGb} / ${totalGb} GB · ${pct.toFixed(1)}%)`,
    ];
    if (s.gpu_util != null) lines.push(`Tải GPU: ${s.gpu_util}%`);
    if (s.temp_c != null) lines.push(`Nhiệt độ: ${s.temp_c}°C`);
    if (hasLoadedModels) {
      const mList = s.loaded_models
        .map((m) => `${m.name} (${(m.vram_mb / 1024).toFixed(1)} GB)`)
        .join(", ");
      lines.push(`Ollama đang nạp: ${mList}`);
    } else {
      lines.push("Ollama: Chưa nạp model nào lên VRAM");
    }
    pill.title = lines.join("\n");
  } else {
    const usedGb = Number(s.used_gb || 0).toFixed(1);
    textEl.textContent = `Ollama VRAM: ${usedGb} GB`;
    pctEl.textContent = "";
    fillEl.style.width = "100%";
    fillEl.className = "vram-bar-fill";
    pill.title = `Ollama đang dùng ${s.used_mb} MB VRAM`;
  }
}

function bindUpdateEvents() {
  $("btn-check-updates").addEventListener("click", () => checkForAppUpdates(true));
  $("btn-banner-install-update").addEventListener("click", () => triggerInstallUpdate());
  $("btn-settings-install-update").addEventListener("click", () => triggerInstallUpdate());
  $("btn-banner-dismiss-update").addEventListener("click", () => {
    $("update-banner").classList.add("hidden");
  });
}

async function checkForAppUpdates(manual = false) {
  const statusEl = $("settings-update-status");
  if (manual) {
    statusEl.textContent = "⏳ Đang kiểm tra bản mới trên GitHub Releases...";
    statusEl.style.borderColor = "var(--accent)";
  }

  try {
    const res = await invoke("check_app_updates");
    if (res.update_available && res.download_url) {
      state.pendingUpdate = res;
      const sizeMb = res.asset_size > 0 ? ` (${(res.asset_size / 1048576).toFixed(1)} MB)` : "";
      const summary = `Có phiên bản mới v${res.latest_version}${sizeMb} (hiện tại v${res.current_version}). Bấm cập nhật để tự tải & khởi động lại!`;
      $("update-banner-text").textContent = summary;
      $("update-banner").classList.remove("hidden");

      statusEl.textContent = `🚀 ${summary}`;
      statusEl.style.borderColor = "var(--success)";
      $("btn-settings-install-update").classList.remove("hidden");

      if (manual) {
        showToast(`Đã tìm thấy phiên bản mới v${res.latest_version}!`, "success");
      }

      // Hands-free auto-install when user enabled it
      if (!manual && state.settings?.auto_install_updates) {
        showToast(`Đang tự động cập nhật lên v${res.latest_version}...`, "info");
        await triggerInstallUpdate();
      }
    } else {
      state.pendingUpdate = null;
      $("btn-settings-install-update").classList.add("hidden");
      statusEl.textContent = `✅ Bạn đang dùng phiên bản mới nhất (v${res.current_version}).`;
      statusEl.style.borderColor = "var(--success)";
      if (manual) {
        showToast(`Bạn đang ở bản mới nhất (v${res.current_version})`, "success");
      }
    }
  } catch (err) {
    if (manual) {
      statusEl.textContent = `❌ ${err}`;
      statusEl.style.borderColor = "var(--danger)";
      showToast(String(err), "error");
    }
  }
}

function renderUpdateProgress(p) {
  const pct = Math.max(0, Math.min(100, Number(p.percent || 0)));
  $("update-progress-wrap").classList.remove("hidden");
  $("update-progress-fill").style.width = `${pct}%`;
  $("update-progress-label").textContent = `${Math.round(pct)}%`;
  $("update-banner-text").textContent = p.message || "Đang tải bản cập nhật...";

  $("settings-update-progress").classList.remove("hidden");
  $("settings-update-progress-fill").style.width = `${pct}%`;
  $("settings-update-progress-label").textContent = `${Math.round(pct)}%`;
  $("settings-update-status").textContent = p.message || "Đang tải bản cập nhật...";
}

async function triggerInstallUpdate() {
  if (state.isUpdating || !state.pendingUpdate || !state.pendingUpdate.download_url) return;
  state.isUpdating = true;
  $("btn-banner-install-update").disabled = true;
  $("btn-settings-install-update").disabled = true;
  $("btn-check-updates").disabled = true;
  $("update-banner").classList.remove("hidden");

  try {
    await invoke("download_and_install_update", {
      downloadUrl: state.pendingUpdate.download_url,
      assetName: state.pendingUpdate.asset_name || `AI-Local-Studio-v${state.pendingUpdate.latest_version}.exe`,
      expectedSha256: state.pendingUpdate.expected_sha256 || null,
      installMode: state.pendingUpdate.install_mode || "portable",
    });
  } catch (err) {
    state.isUpdating = false;
    $("btn-banner-install-update").disabled = false;
    $("btn-settings-install-update").disabled = false;
    $("btn-check-updates").disabled = false;
    $("settings-update-status").textContent = `❌ Lỗi cập nhật: ${err}`;
    $("settings-update-status").style.borderColor = "var(--danger)";
    showToast("Lỗi cập nhật: " + err, "error");
  }
}

function escapeHtmlSimple(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

window.addEventListener("DOMContentLoaded", init);

// ---------------- Voice: mic + audio files -> text (Whisper) ----------------

const voice = { recording: null };

function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function encodeWav16k(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buffer);
  const w = (o, str) => { for (let i = 0; i < str.length; i++) v.setUint8(o + i, str.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE");
  w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

async function blobToWav16k(blob) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  ctx.close();
  const frames = Math.ceil(decoded.duration * 16000);
  const offline = new OfflineAudioContext(1, frames, 16000);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const rendered = await offline.startRendering();
  return encodeWav16k(rendered.getChannelData(0));
}

function insertTranscript(text) {
  const input = $("chat-input");
  input.value = (input.value ? input.value.trimEnd() + "\n" : "") + text;
  input.focus();
  input.dispatchEvent(new Event("input"));
}

async function ensureAsrReady() {
  const st = await invoke("get_asr_status");
  if (!st.installed) {
    showToast("Chưa có model Whisper. Vào Cài đặt → Nghe giọng nói để tải (một lần).", "error");
    return false;
  }
  return true;
}

async function toggleMic() {
  const btn = $("btn-mic");
  if (voice.recording) {
    voice.recording.stop();
    return;
  }
  try {
    if (!(await ensureAsrReady())) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream);
    const chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      voice.recording = null;
      btn.classList.remove("recording");
      btn.textContent = "🎤 Nói";
      btn.disabled = true;
      showToast("Đang chuyển giọng nói thành chữ...", "info");
      try {
        const wav = await blobToWav16k(new Blob(chunks, { type: rec.mimeType }));
        const text = await invoke("transcribe_audio_base64", { dataBase64: arrayBufferToBase64(wav), ext: "wav" });
        if (text) insertTranscript(text); else showToast("Không nghe thấy gì, hãy thử nói rõ hơn.", "error");
      } catch (err) {
        showToast("Lỗi nhận dạng giọng nói: " + err, "error");
      } finally {
        btn.disabled = false;
      }
    };
    rec.start();
    voice.recording = rec;
    btn.classList.add("recording");
    btn.textContent = "⏹ Dừng ghi";
  } catch (err) {
    showToast("Không mở được micro: " + (err.message || err), "error");
  }
}

async function transcribeAudioFile(file) {
  if (!(await ensureAsrReady())) return;
  const btn = $("btn-transcribe-file");
  btn.disabled = true;
  showToast(`Đang nghe "${file.name}" (file dài sẽ mất thời gian)...`, "info");
  try {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    const text = await invoke("transcribe_audio_base64", { dataBase64: arrayBufferToBase64(await file.arrayBuffer()), ext });
    if (text) insertTranscript(`[Nội dung âm thanh "${file.name}"]\n${text}`);
    else showToast("Không nhận ra lời nói trong tệp.", "error");
  } catch (err) {
    showToast("Lỗi nhận dạng: " + err, "error");
  } finally {
    btn.disabled = false;
  }
}

async function refreshAsrStatus() {
  try {
    const st = await invoke("get_asr_status", { model: $("set-asr-model").value });
    $("asr-status-box").textContent = st.installed
      ? `✅ Model "${st.model}" đã sẵn sàng (${st.size_mb} MB).`
      : `⚠️ Chưa tải model "${st.model}". Bấm "Tải model Whisper" (chỉ cần một lần). Nhớ bấm Lưu cài đặt để dùng model này.`;
    $("btn-asr-download").textContent = st.installed ? "🔁 Tải lại model" : "⬇️ Tải model Whisper";
  } catch (e) {
    $("asr-status-box").textContent = "Không đọc được trạng thái Whisper: " + e;
  }
}

function initVoice() {
  $("btn-mic").addEventListener("click", toggleMic);
  $("btn-transcribe-file").addEventListener("click", () => $("hidden-audio-input").click());
  $("hidden-audio-input").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (f) await transcribeAudioFile(f);
  });
  $("btn-asr-download").addEventListener("click", async () => {
    const model = $("set-asr-model").value;
    $("asr-progress-wrap").classList.remove("hidden");
    $("btn-asr-download").disabled = true;
    try {
      await invoke("download_asr_model", { model });
      showToast("Đã tải xong model Whisper!", "success");
    } catch (err) {
      showToast("Lỗi tải model: " + err, "error");
    } finally {
      $("btn-asr-download").disabled = false;
      $("asr-progress-wrap").classList.add("hidden");
      await refreshAsrStatus();
    }
  });
  $("set-asr-model").addEventListener("change", async () => {
    await refreshAsrStatus();
  });
  listen("asr-download-progress", (event) => {
    const { downloaded, total } = event.payload;
    const pct = total ? Math.min(100, Math.round((downloaded / total) * 100)) : 0;
    $("asr-progress-fill").style.width = pct + "%";
    $("asr-progress-label").textContent = total
      ? `${pct}% (${Math.round(downloaded / 1048576)}/${Math.round(total / 1048576)} MB)`
      : `${Math.round(downloaded / 1048576)} MB`;
  });
  refreshAsrStatus();
}
