"use strict";
/* Built-in Zero-Dependency Chat Tab for pico-thor / pico-muse.
   100% browser-local persistence (localStorage), strict CSP-safe (no external CDN/inline scripts),
   XSS-hardened via esc(), streams POST /v1/chat/completions with Thinking & Multimodal support. */
(function () {
  const STORE_KEY = "pico-thor.chats.v1";
  const CFG_KEY = "pico-thor.chatCfg.v1";
  const MAX_CHATS = 20;

  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const t = (k, p) => (window.BTI18N ? window.BTI18N.t(k, p) : k);

  function authHeaders() {
    let k = "";
    try { k = sessionStorage.getItem("pico-thor.key") || ""; } catch (_) {}
    return {
      "Content-Type": "application/json",
      ...(k ? { Authorization: `Bearer ${k}` } : {}),
    };
  }

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function loadCfg() {
    const def = { effort: "default", temperature: 0.7, maxTokens: 8192, system: "" };
    try {
      const o = JSON.parse(localStorage.getItem(CFG_KEY) || "null");
      if (o && typeof o === "object") return { ...def, ...o };
    } catch (_) {}
    return def;
  }

  function saveCfg(cfg) {
    try { localStorage.setItem(CFG_KEY, JSON.stringify(cfg)); } catch (_) {}
  }

  function loadChats() {
    try {
      const arr = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      if (Array.isArray(arr) && arr.length) return arr;
    } catch (_) {}
    return [{ id: uid(), title: "", created: Date.now(), msgs: [] }];
  }

  function saveChats(chats) {
    const trimImgs = arr => arr.map(c => ({
      ...c,
      msgs: (c.msgs || []).map(m => ({ ...m, images: (m.images || []).slice(0, 4) })),
    }));
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(trimImgs(chats).slice(0, MAX_CHATS)));
    } catch (_) {
      try {
        const lite = chats.slice(0, 10).map(c => ({
          ...c,
          msgs: (c.msgs || []).map(m => ({ ...m, images: [] })),
        }));
        localStorage.setItem(STORE_KEY, JSON.stringify(lite));
      } catch (__) {}
    }
  }

  function renderMd(raw) {
    const s = String(raw || "");
    if (!s) return "";
    const blocks = [];
    const placeholder = s.replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push({ lang: lang || "", code });
      return `\x00CODEBLOCK_${idx}\x00`;
    });
    let html = esc(placeholder);
    html = html.replace(/`([^`\n]+)`/g, (_, c) => `<code class="ch-ic">${c}</code>`);
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\n/g, "<br>");
    html = html.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, i) => {
      const b = blocks[+i];
      const hdr = b.lang ? `<div class="ch-chd"><span>${esc(b.lang)}</span></div>` : "";
      return `<div class="ch-pre">${hdr}<pre><code>${esc(b.code)}</code></pre></div>`;
    });
    return html;
  }

  const state = {
    mounted: false,
    root: null,
    model: "qwen4-35b-a3b",
    vision: true,
    chats: loadChats(),
    activeId: null,
    cfg: loadCfg(),
    pendingImages: [],
    streaming: false,
    abortCtrl: null,
    showSys: false,
  };
  state.activeId = state.chats[0].id;

  function activeChat() {
    let c = state.chats.find(x => x.id === state.activeId);
    if (!c) {
      c = state.chats[0] || { id: uid(), title: "", created: Date.now(), msgs: [] };
      if (!state.chats.length) state.chats.unshift(c);
      state.activeId = c.id;
    }
    return c;
  }

  function renderSidebar() {
    const list = state.root?.querySelector("#ch-list");
    if (!list) return;
    list.innerHTML = state.chats.map(c => {
      const on = c.id === state.activeId;
      const title = c.title || t("chat.newChat");
      return `<div class="ch-item${on ? " on" : ""}" data-cid="${esc(c.id)}">`
        + `<button type="button" class="ch-sel" title="${esc(title)}">${esc(title)}</button>`
        + `<button type="button" class="ch-del" data-del="${esc(c.id)}" aria-label="Delete">&times;</button>`
        + `</div>`;
    }).join("");
  }

  function renderMessages(scrollToBottom = true) {
    const box = state.root?.querySelector("#ch-msgs");
    if (!box) return;
    const chat = activeChat();
    if (!chat.msgs.length) {
      box.innerHTML = `<div class="ch-empty"><div class="ch-et">${esc(t("chat.emptyTitle"))}</div>`
        + `<div class="ch-es">${esc(t("chat.emptySub", { model: state.model }))}</div></div>`;
      return;
    }
    box.innerHTML = chat.msgs.map((m, idx) => {
      const isUser = m.role === "user";
      const imgsHtml = (m.images && m.images.length)
        ? `<div class="ch-mimgs">${m.images.map(u => `<img src="${esc(u)}" alt="">`).join("")}</div>`
        : "";
      let thinkHtml = "";
      if (m.reasoning) {
        const openAttr = (m.streaming && !m.content) ? " open" : "";
        thinkHtml = `<details class="ch-think"${openAttr}><summary>${esc(t("chat.thinking"))}</summary>`
          + `<div class="ch-thb">${esc(m.reasoning)}</div></details>`;
      }
      const bodyHtml = isUser
        ? `<div class="ch-utxt">${esc(m.content)}</div>`
        : `<div class="ch-atxt">${renderMd(m.content)}${m.streaming && !m.content && !m.reasoning ? `<span class="ch-dot">...</span>` : ""}</div>`;
      const errHtml = m.error ? `<div class="ch-err">${esc(m.error)}</div>` : "";
      const metaParts = [];
      if (m.ttftMs > 0) metaParts.push(`TTFT ${m.ttftMs >= 1000 ? (m.ttftMs / 1000).toFixed(2) + "s" : Math.round(m.ttftMs) + "ms"}`);
      if (m.tps > 0) metaParts.push(`${m.tps.toFixed(1)} tok/s`);
      if (m.tokens > 0) metaParts.push(`${m.tokens} tok`);
      const metaHtml = metaParts.length ? `<div class="ch-meta">${esc(metaParts.join(" · "))}</div>` : "";
      const roleLabel = isUser ? t("chat.you") : state.model;
      return `<div class="ch-msg ${isUser ? "u" : "a"}" data-idx="${idx}">`
        + `<div class="ch-mhd"><span>${esc(roleLabel)}</span>${metaHtml}</div>`
        + imgsHtml + thinkHtml + bodyHtml + errHtml
        + `</div>`;
    }).join("");
    if (scrollToBottom) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function renderAttachments() {
    const el = state.root?.querySelector("#ch-att");
    if (!el) return;
    if (!state.pendingImages.length) {
      el.hidden = true;
      el.innerHTML = "";
      return;
    }
    el.hidden = false;
    el.innerHTML = state.pendingImages.map((u, i) =>
      `<div class="ch-th"><img src="${esc(u)}" alt=""><button type="button" data-rm="${i}">&times;</button></div>`
    ).join("");
  }

  function syncButtons() {
    if (!state.root) return;
    const sendBtn = state.root.querySelector("#ch-send");
    const stopBtn = state.root.querySelector("#ch-stop");
    const imgBtn = state.root.querySelector("#ch-img-btn");
    if (sendBtn) sendBtn.hidden = state.streaming;
    if (stopBtn) stopBtn.hidden = !state.streaming;
    if (imgBtn) imgBtn.hidden = !state.vision;
  }

  function addImageFile(file) {
    if (!file || !file.type || !file.type.startsWith("image/")) return;
    if (state.pendingImages.length >= 8) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string" && reader.result.startsWith("data:image/")) {
        state.pendingImages.push(reader.result);
        renderAttachments();
      }
    };
    reader.readAsDataURL(file);
  }

  async function sendMessage() {
    if (state.streaming || !state.root) return;
    const ta = state.root.querySelector("#ch-in");
    const text = (ta?.value || "").trim();
    const imgs = state.pendingImages.slice();
    if (!text && !imgs.length) return;

    const chat = activeChat();
    if (!chat.title && text) {
      chat.title = text.slice(0, 36) + (text.length > 36 ? "..." : "");
    } else if (!chat.title && imgs.length) {
      chat.title = t("chat.imagePrompt");
    }

    chat.msgs.push({ role: "user", content: text, images: imgs });
    ta.value = "";
    ta.style.height = "";
    state.pendingImages = [];
    renderAttachments();

    const apiMsgs = [];
    if (state.cfg.system && state.cfg.system.trim()) {
      apiMsgs.push({ role: "system", content: state.cfg.system.trim() });
    }
    for (const m of chat.msgs) {
      if (m.role === "user") {
        if (m.images && m.images.length) {
          const parts = m.images.map(url => ({ type: "image_url", image_url: { url } }));
          if (m.content) parts.push({ type: "text", text: m.content });
          apiMsgs.push({ role: "user", content: parts });
        } else {
          apiMsgs.push({ role: "user", content: m.content });
        }
      } else if (m.role === "assistant" && m.content) {
        apiMsgs.push({ role: "assistant", content: m.content });
      }
    }

    const asstMsg = { role: "assistant", content: "", reasoning: "", streaming: true, ttftMs: 0, tps: 0, tokens: 0, error: "" };
    chat.msgs.push(asstMsg);
    state.streaming = true;
    state.abortCtrl = new AbortController();
    renderSidebar();
    renderMessages(true);
    syncButtons();

    const payload = {
      model: state.model,
      messages: apiMsgs,
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number(state.cfg.temperature) || 0,
      max_tokens: Math.max(16, Number(state.cfg.maxTokens) || 8192),
    };
    if (state.cfg.effort && state.cfg.effort !== "default") {
      payload.reasoning_effort = state.cfg.effort;
    }

    const t0 = performance.now();
    let tFirst = 0;
    let deltaCount = 0;
    let usageTokens = 0;
    let lastPaint = 0;

    try {
      const resp = await fetch("v1/chat/completions", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify(payload),
        signal: state.abortCtrl.signal,
      });
      if (!resp.ok || !resp.body) {
        const errTxt = await resp.text().catch(() => "");
        let msg = `HTTP ${resp.status}`;
        try { const ej = JSON.parse(errTxt); if (ej?.error?.message) msg = ej.error.message; } catch (_) {}
        throw new Error(msg);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let inInlineThink = false;

      const handleContentToken = piece => {
        if (!piece) return;
        let rest = piece;
        while (rest.length) {
          if (!inInlineThink) {
            const idx = rest.indexOf("<think>");
            if (idx < 0) { asstMsg.content += rest; break; }
            asstMsg.content += rest.slice(0, idx);
            inInlineThink = true;
            rest = rest.slice(idx + 7);
          } else {
            const idx = rest.indexOf("</think>");
            if (idx < 0) { asstMsg.reasoning += rest; break; }
            asstMsg.reasoning += rest.slice(0, idx);
            inInlineThink = false;
            rest = rest.slice(idx + 8);
          }
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(dataStr); } catch (_) { continue; }
          if (obj.usage && typeof obj.usage.completion_tokens === "number") {
            usageTokens = obj.usage.completion_tokens;
          }
          const delta = obj.choices?.[0]?.delta;
          if (!delta) continue;
          const r = delta.reasoning_content ?? delta.reasoning ?? "";
          const c = delta.content ?? "";
          if (r || c) {
            if (!tFirst) {
              tFirst = performance.now();
              asstMsg.ttftMs = tFirst - t0;
            }
            deltaCount += 1;
            if (r) asstMsg.reasoning += r;
            if (c) handleContentToken(c);
            const now = performance.now();
            const genSec = Math.max(0.02, (now - tFirst) / 1000);
            asstMsg.tokens = usageTokens || deltaCount;
            asstMsg.tps = asstMsg.tokens / genSec;
            if (now - lastPaint > 45) {
              lastPaint = now;
              renderMessages(true);
            }
          }
        }
      }
      if (usageTokens > 0 && tFirst > 0) {
        const genSec = Math.max(0.02, (performance.now() - tFirst) / 1000);
        asstMsg.tokens = usageTokens;
        asstMsg.tps = usageTokens / genSec;
      }
    } catch (err) {
      if (err?.name !== "AbortError") {
        asstMsg.error = err?.message || String(err);
      }
    } finally {
      asstMsg.streaming = false;
      state.streaming = false;
      state.abortCtrl = null;
      saveChats(state.chats);
      renderMessages(true);
      syncButtons();
    }
  }

  function buildShell() {
    if (!state.root) return;
    state.root.innerHTML = `
      <div class="ch-wrap">
        <aside class="ch-side">
          <div class="ch-shd">
            <button type="button" class="ch-btn ch-new" id="ch-new">+ ${esc(t("chat.newChat"))}</button>
            <button type="button" class="ch-btn sm" id="ch-clear">${esc(t("chat.clear"))}</button>
          </div>
          <div class="ch-list" id="ch-list"></div>
          <div class="ch-cfg">
            <div class="ch-cfrow">
              <label for="ch-eff">${esc(t("chat.effort"))}</label>
              <select id="ch-eff" class="bn-sel">
                <option value="default">${esc(t("chat.effortDefault"))}</option>
                <option value="off">off</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
              </select>
            </div>
            <div class="ch-cfrow2">
              <div><label for="ch-temp">Temp</label><input id="ch-temp" class="bn-in" type="number" min="0" max="2" step="0.1"></div>
              <div><label for="ch-maxt">${esc(t("chat.maxTokens"))}</label><input id="ch-maxt" class="bn-in" type="number" min="16" max="131072" step="128"></div>
            </div>
            <button type="button" class="ch-btn sm ch-sys-btn" id="ch-sys-btn">${esc(t("chat.systemBtn"))}</button>
            <textarea id="ch-sys" class="ch-sys" rows="3" placeholder="${esc(t("chat.systemPlaceholder"))}" hidden></textarea>
          </div>
        </aside>
        <div class="ch-main">
          <div class="ch-msgs" id="ch-msgs"></div>
          <div class="ch-comp">
            <div class="ch-att" id="ch-att" hidden></div>
            <div class="ch-row">
              <input type="file" id="ch-file" accept="image/*" multiple hidden>
              <button type="button" class="ch-btn sm" id="ch-img-btn" title="${esc(t("chat.attachImage"))}">${esc(t("chat.imageBtn"))}</button>
              <textarea id="ch-in" class="ch-in" rows="1" placeholder="${esc(t("chat.placeholder"))}"></textarea>
              <button type="button" class="ch-btn pri" id="ch-send">${esc(t("chat.send"))}</button>
              <button type="button" class="ch-btn warn" id="ch-stop" hidden>${esc(t("chat.stop"))}</button>
            </div>
          </div>
        </div>
      </div>`;

    const effEl = state.root.querySelector("#ch-eff");
    const tempEl = state.root.querySelector("#ch-temp");
    const maxEl = state.root.querySelector("#ch-maxt");
    const sysEl = state.root.querySelector("#ch-sys");
    effEl.value = state.cfg.effort || "default";
    tempEl.value = String(state.cfg.temperature ?? 0.7);
    maxEl.value = String(state.cfg.maxTokens ?? 8192);
    sysEl.value = state.cfg.system || "";
    sysEl.hidden = !state.showSys;

    effEl.addEventListener("change", () => { state.cfg.effort = effEl.value; saveCfg(state.cfg); });
    tempEl.addEventListener("change", () => { state.cfg.temperature = Math.max(0, Math.min(2, Number(tempEl.value) || 0)); saveCfg(state.cfg); });
    maxEl.addEventListener("change", () => { state.cfg.maxTokens = Math.max(16, Math.min(131072, Number(maxEl.value) || 8192)); saveCfg(state.cfg); });
    sysEl.addEventListener("input", () => { state.cfg.system = sysEl.value; saveCfg(state.cfg); });
    state.root.querySelector("#ch-sys-btn").addEventListener("click", () => {
      state.showSys = !state.showSys;
      sysEl.hidden = !state.showSys;
    });

    state.root.querySelector("#ch-new").addEventListener("click", () => {
      if (state.streaming) return;
      const c = { id: uid(), title: "", created: Date.now(), msgs: [] };
      state.chats.unshift(c);
      state.activeId = c.id;
      saveChats(state.chats);
      renderSidebar();
      renderMessages(true);
    });

    state.root.querySelector("#ch-clear").addEventListener("click", () => {
      if (state.streaming) return;
      const c = activeChat();
      c.msgs = [];
      c.title = "";
      saveChats(state.chats);
      renderSidebar();
      renderMessages(true);
    });

    state.root.querySelector("#ch-list").addEventListener("click", e => {
      if (state.streaming) return;
      const del = e.target.closest("button[data-del]");
      if (del) {
        const cid = del.dataset.del;
        state.chats = state.chats.filter(x => x.id !== cid);
        if (!state.chats.length) state.chats.push({ id: uid(), title: "", created: Date.now(), msgs: [] });
        if (state.activeId === cid) state.activeId = state.chats[0].id;
        saveChats(state.chats);
        renderSidebar();
        renderMessages(true);
        return;
      }
      const item = e.target.closest(".ch-item[data-cid]");
      if (item) {
        state.activeId = item.dataset.cid;
        renderSidebar();
        renderMessages(true);
      }
    });

    const fileInput = state.root.querySelector("#ch-file");
    state.root.querySelector("#ch-img-btn").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      for (const f of fileInput.files || []) addImageFile(f);
      fileInput.value = "";
    });
    state.root.querySelector("#ch-att").addEventListener("click", e => {
      const rm = e.target.closest("button[data-rm]");
      if (rm) {
        state.pendingImages.splice(+rm.dataset.rm, 1);
        renderAttachments();
      }
    });

    const ta = state.root.querySelector("#ch-in");
    ta.addEventListener("input", () => {
      ta.style.height = "auto";
      ta.style.height = Math.min(140, ta.scrollHeight) + "px";
    });
    ta.addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendMessage();
      }
    });
    ta.addEventListener("paste", e => {
      const items = e.clipboardData?.items || [];
      for (const it of items) {
        if (it.kind === "file" && it.type.startsWith("image/")) {
          addImageFile(it.getAsFile());
        }
      }
    });

    const mainEl = state.root.querySelector(".ch-main");
    mainEl.addEventListener("dragover", e => { e.preventDefault(); });
    mainEl.addEventListener("drop", e => {
      e.preventDefault();
      for (const f of e.dataTransfer?.files || []) addImageFile(f);
    });

    state.root.querySelector("#ch-send").addEventListener("click", sendMessage);
    state.root.querySelector("#ch-stop").addEventListener("click", () => {
      if (state.abortCtrl) state.abortCtrl.abort();
    });

    renderSidebar();
    renderMessages(true);
    renderAttachments();
    syncButtons();
  }

  window.PICO_CHAT = {
    mount(el, M) {
      if (!el) return;
      if (M?.engine?.model) state.model = M.engine.model;
      if (M?.engine && typeof M.engine.vision === "boolean") state.vision = M.engine.vision;
      if (!state.mounted || state.root !== el) {
        state.root = el;
        state.mounted = true;
        buildShell();
      } else {
        syncButtons();
      }
    },
    sync(M) {
      const prevModel = state.model;
      if (M?.engine?.model) state.model = M.engine.model;
      if (M?.engine && typeof M.engine.vision === "boolean") state.vision = M.engine.vision;
      if (state.mounted) {
        syncButtons();
        if (state.model !== prevModel && !activeChat().msgs.length) renderMessages(false);
      }
    },
    isStreaming() {
      return state.streaming;
    },
  };
})();
