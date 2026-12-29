// Safe, lightweight Markdown renderer with code copy buttons and collapsible <think> blocks

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInline(escaped) {
  // Inline code
  let s = escaped.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Italic
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return s;
}

function renderMarkdownBlock(raw) {
  const codeBlocks = [];
  let text = raw.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const safeCode = escapeHtml(code.replace(/\n$/, ""));
    const safeLang = escapeHtml(lang || "code");
    codeBlocks.push(
      `<pre data-lang="${safeLang}"><button class="code-copy-btn" type="button">Sao chép</button><code>${safeCode}</code></pre>`
    );
    return `\u0000CODEBLOCK_${idx}\u0000`;
  });

  const lines = text.split("\n");
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html.push("</ul>"); inUl = false; }
    if (inOl) { html.push("</ol>"); inOl = false; }
  };

  for (const line of lines) {
    const codeMatch = line.trim().match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
    if (codeMatch) {
      closeLists();
      html.push(codeBlocks[Number(codeMatch[1])]);
      continue;
    }

    const h3 = line.match(/^###\s+(.+)$/);
    if (h3) { closeLists(); html.push(`<h3>${renderInline(escapeHtml(h3[1]))}</h3>`); continue; }
    const h2 = line.match(/^##\s+(.+)$/);
    if (h2) { closeLists(); html.push(`<h2>${renderInline(escapeHtml(h2[1]))}</h2>`); continue; }
    const h1 = line.match(/^#\s+(.+)$/);
    if (h1) { closeLists(); html.push(`<h1>${renderInline(escapeHtml(h1[1]))}</h1>`); continue; }

    const ul = line.match(/^\s*[-*•]\s+(.+)$/);
    if (ul) {
      if (inOl) { html.push("</ol>"); inOl = false; }
      if (!inUl) { html.push("<ul>"); inUl = true; }
      html.push(`<li>${renderInline(escapeHtml(ul[1]))}</li>`);
      continue;
    }

    const ol = line.match(/^\s*\d+\.\s+(.+)$/);
    if (ol) {
      if (inUl) { html.push("</ul>"); inUl = false; }
      if (!inOl) { html.push("<ol>"); inOl = true; }
      html.push(`<li>${renderInline(escapeHtml(ol[1]))}</li>`);
      continue;
    }

    if (line.trim() === "") {
      closeLists();
      continue;
    }

    closeLists();
    html.push(`<p>${renderInline(escapeHtml(line))}</p>`);
  }
  closeLists();

  let joined = html.join("\n");
  // Restore any inline codeblock placeholders
  joined = joined.replace(/\u0000CODEBLOCK_(\d+)\u0000/g, (_, idx) => codeBlocks[Number(idx)] || "");
  return joined;
}

export function renderMarkdown(rawText) {
  if (!rawText) return "";
  let text = String(rawText);
  let thinkHtml = "";

  // Extract <think>...</think> reasoning block if present
  const thinkMatch = text.match(/<think>([\s\S]*?)<\/think>/);
  if (thinkMatch) {
    thinkHtml = `<details class="think-block"><summary>💭 Quá trình suy luận của AI</summary><div style="margin-top:6px;white-space:pre-wrap;">${escapeHtml(thinkMatch[1].trim())}</div></details>`;
    text = text.replace(thinkMatch[0], "").trim();
  } else if (text.includes("<think>") && !text.includes("</think>")) {
    const parts = text.split("<think>");
    thinkHtml = `<details class="think-block" open><summary>💭 Đang suy luận...</summary><div style="margin-top:6px;white-space:pre-wrap;">${escapeHtml(parts[1].trim())}</div></details>`;
    text = parts[0].trim();
  }

  return thinkHtml + renderMarkdownBlock(text);
}

export function bindCopyButtons(container) {
  container.querySelectorAll(".code-copy-btn").forEach((btn) => {
    if (btn.dataset.bound) return;
    btn.dataset.bound = "1";
    btn.addEventListener("click", async () => {
      const codeEl = btn.parentElement?.querySelector("code");
      if (!codeEl) return;
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Đã chép ✓";
        setTimeout(() => (btn.textContent = "Sao chép"), 1600);
      } catch {
        btn.textContent = "Lỗi chép";
      }
    });
  });
}
