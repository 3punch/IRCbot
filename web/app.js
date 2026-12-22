"use strict";

const chatEl = document.getElementById("chat");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("send");
const heroEl = document.getElementById("hero");
const sidebar = document.getElementById("sidebar");
const sidebarOverlay = document.getElementById("sidebar-overlay");
const menuToggle = document.getElementById("menu-toggle");

let token = sessionStorage.getItem("ircbot_token") || "";
let busy = false;
let currentPersona = "general";

/* ---------- ابزارهای عمومی ---------- */
function faNum(n) {
  return String(n).replace(/\d/g, d => "۰۱۲۳۴۵۶۷۸۹"[d]);
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// رندر سبک Markdown: بلوک کد، کد درون‌خطی، bold، italic
function renderMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/```([\w+-]*)\n([\s\S]*?)```/g, (_, lang, code) =>
    `<pre><code data-lang="${lang}">${code.replace(/\n$/, "")}</code></pre>`);
  html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|\n)\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return html;
}

async function api(path, options = {}) {
  const headers = Object.assign(
    { "Content-Type": "application/json" },
    options.headers || {},
    token ? { "X-Web-Token": token } : {}
  );
  const res = await fetch(path, Object.assign({ credentials: "same-origin" }, options, { headers }));
  if (res.status === 401) {
    openTokenModal();
    throw new Error("401");
  }
  return res;
}

function openTokenModal() {
  const modal = document.getElementById("token-modal");
  modal.classList.add("show");
  const input = document.getElementById("token-input");
  if (input) input.focus();
}

function saveToken() {
  const input = document.getElementById("token-input");
  const val = input.value.trim();
  if (!val) return;
  token = val;
  sessionStorage.setItem("ircbot_token", token);
  document.getElementById("token-modal").classList.remove("show");
  input.value = "";
  boot();
}

/* ---------- نوار کناری موبایل ---------- */
function setSidebarOpen(open) {
  document.body.classList.toggle("sidebar-open", open);
  sidebarOverlay.hidden = !open;
  menuToggle.setAttribute("aria-expanded", String(open));
}

function isMobileLayout() {
  return window.matchMedia("(max-width: 860px)").matches;
}

function closeSidebarOnMobile() {
  if (isMobileLayout()) setSidebarOpen(false);
}

/* ---------- ساخت حباب پیام ---------- */
function addMessage(role, text) {
  if (heroEl) heroEl.style.display = "none";
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "🧑" : currentPersonaIcon();
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = renderMarkdown(text);
  if (role === "bot" && text.trim()) {
    const speak = document.createElement("button");
    speak.type = "button";
    speak.className = "speak-btn";
    speak.title = "خواندن با صدای بلند (TTS)";
    speak.setAttribute("aria-label", "خواندن پاسخ با صدا");
    speak.textContent = "🔊";
    speak.onclick = () => speakText(text);
    bubble.appendChild(speak);
  }
  wrap.append(avatar, bubble);
  chatEl.appendChild(wrap);
  scrollDown();
  return bubble;
}

function currentPersonaIcon() {
  const btn = document.querySelector(".persona-btn.active .p-icon");
  return btn ? btn.textContent : "🤖";
}

function addTyping() {
  const wrap = document.createElement("div");
  wrap.className = "msg bot";
  wrap.id = "typing-msg";
  wrap.innerHTML = `<div class="avatar" aria-hidden="true">🤖</div><div class="bubble"><span class="typing" aria-label="در حال پاسخ"><i></i><i></i><i></i></span></div>`;
  chatEl.appendChild(wrap);
  scrollDown();
  return wrap;
}

function scrollDown() {
  chatEl.scrollTop = chatEl.scrollHeight;
}

/* ---------- استریم چت (SSE) ---------- */
async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;
  inputEl.value = "";
  inputEl.style.height = "auto";

  addMessage("user", text);
  const typing = addTyping();

  let bubble = null;
  let full = "";

  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message: text }),
    });
    if (!res.ok) {
      typing.remove();
      let detail = "";
      try { detail = (await res.json()).detail || ""; } catch { /* بدنه غیر JSON */ }
      addMessage("bot", "⚠️ خطایی رخ داد (کد " + res.status + ")." + (detail ? " " + detail : " دوباره تلاش کن."));
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // رویدادهای SSE با خط خالی جدا می‌شوند
      let sep;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const rawEvent = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        const line = rawEvent.trim();
        if (!line.startsWith("data:")) continue;

        let payload;
        try { payload = JSON.parse(line.slice(5).trim()); }
        catch { continue; }

        if (payload.type === "delta") {
          if (!bubble) { typing.remove(); bubble = addMessage("bot", ""); }
          full += payload.text;
          bubble.innerHTML = renderMarkdown(full);
          scrollDown();
        } else if (payload.type === "done") {
          if (!bubble) { typing.remove(); bubble = addMessage("bot", full || "…"); }
          finalizeBubble(bubble, payload);
        } else if (payload.type === "error") {
          if (!bubble) { typing.remove(); bubble = addMessage("bot", ""); }
          const err = document.createElement("div");
          err.className = "err-line";
          err.textContent = "⚠️ " + payload.text;
          bubble.appendChild(err);
        }
      }
    }
    if (!bubble && full) { bubble = addMessage("bot", full); }
  } catch (err) {
    typing.remove();
    if (err.message !== "401") addMessage("bot", "⚠️ اتصال قطع شد؛ دوباره تلاش کن.");
  } finally {
    busy = false;
    sendBtn.disabled = false;
    inputEl.focus();
    refreshStats();
  }
}

function finalizeBubble(bubble, payload) {
  const meta = document.createElement("div");
  meta.className = "meta-line";
  if (payload.demo) {
    const tag = document.createElement("span");
    tag.className = "demo-tag";
    tag.textContent = "🎭 حالت نمایشی — مدل متصل نیست";
    meta.appendChild(tag);
  }
  if (payload.tokens_per_sec > 0) {
    const speed = document.createElement("span");
    speed.className = "speed";
    const value = faNum(Number(payload.tokens_per_sec).toLocaleString("en-US", { maximumFractionDigits: 1 }));
    speed.textContent = `⚡ ${value} توکن/ثانیه`;
    meta.appendChild(speed);
  }
  if (meta.childElementCount) bubble.appendChild(meta);
}

/* ---------- شخصیت‌ها ---------- */
async function loadPersonas() {
  const res = await api("/api/personas");
  if (!res.ok) return;
  const list = await res.json();
  const grid = document.getElementById("persona-grid");
  grid.innerHTML = "";
  list.forEach(p => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "persona-btn" + (p.id === currentPersona ? " active" : "");
    btn.title = p.description;
    btn.setAttribute("aria-pressed", String(p.id === currentPersona));
    const icon = document.createElement("span");
    icon.className = "p-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = p.icon;
    const name = document.createElement("span");
    name.textContent = p.name;
    btn.append(icon, name);
    btn.onclick = () => pickPersona(p.id);
    grid.appendChild(btn);
  });
}

async function pickPersona(id) {
  const res = await api("/api/persona", { method: "POST", body: JSON.stringify({ persona_id: id }) });
  if (!res.ok) return;
  currentPersona = id;
  await loadPersonas();
  refreshStatus();
  closeSidebarOnMobile();
}

/* ---------- مزاج ---------- */
let currentMood = "none";
async function loadMoods() {
  const res = await api("/api/moods");
  if (!res.ok) return;
  const data = await res.json();
  currentMood = data.current.id;
  document.getElementById("mood-current").textContent =
    data.current.id === "none" ? "" : `${data.current.icon} ${data.current.name}`;
  const row = document.getElementById("mood-row");
  row.innerHTML = "";
  const off = document.createElement("button");
  off.type = "button";
  off.className = "mood-chip" + (currentMood === "none" ? " active" : "");
  off.textContent = "😐 عادی";
  off.onclick = () => pickMood("none");
  row.appendChild(off);
  data.available.forEach(m => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "mood-chip" + (m.id === currentMood ? " active" : "");
    chip.textContent = `${m.icon} ${m.name}`;
    chip.title = m.description;
    chip.onclick = () => pickMood(m.id);
    row.appendChild(chip);
  });
  const rnd = document.createElement("button");
  rnd.type = "button";
  rnd.className = "mood-chip";
  rnd.textContent = "🎲 تصادفی";
  rnd.onclick = () => pickMood("random");
  row.appendChild(rnd);
}

async function pickMood(id) {
  const res = await api("/api/mood", { method: "POST", body: JSON.stringify({ mood_id: id }) });
  if (!res.ok) return;
  await loadMoods();
  closeSidebarOnMobile();
}

/* ---------- پایگاه دانش (RAG) ---------- */
async function loadKnowledge() {
  const res = await api("/api/knowledge");
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById("kb-count").textContent =
    data.chunks ? `${faNum(data.chunks)} قطعه` : "";
  const box = document.getElementById("kb-sources");
  box.innerHTML = "";
  if (!data.chunks) {
    const empty = document.createElement("div");
    empty.className = "kb-empty";
    empty.textContent = "سندی ایندکس نشده. متن را بالا پیست کن یا در تلگرام فایل بفرست؛ بعد با «🔎» یا /recall از آن بپرس.";
    box.appendChild(empty);
    return;
  }
  data.sources.forEach(srcLine => {
    const name = srcLine.replace(/\s*\(\d+\s*قطعه\)$/, "");
    const item = document.createElement("div");
    item.className = "kb-source";
    const span = document.createElement("span");
    span.textContent = srcLine;
    span.title = srcLine;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "fact-del";
    del.textContent = "✕";
    del.title = "حذف این سند";
    del.setAttribute("aria-label", "حذف سند " + name);
    del.onclick = async () => {
      const response = await api("/api/knowledge", { method: "DELETE", body: JSON.stringify({ source: name }) });
      if (!response.ok) { alert("حذف سند ناموفق بود."); return; }
      loadKnowledge();
    };
    item.append(span, del);
    box.appendChild(item);
  });
}

async function addKnowledge() {
  const textEl = document.getElementById("kb-text");
  const sourceEl = document.getElementById("kb-source");
  const text = textEl.value.trim();
  if (!text) return;
  const source = sourceEl.value.trim() || "web-input";
  const res = await api("/api/knowledge", { method: "POST", body: JSON.stringify({ text, source }) });
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail || ""; } catch { /* بدنه غیر JSON */ }
    alert("ایندکس ناموفق بود." + (detail ? " " + detail : ""));
    return;
  }
  textEl.value = "";
  sourceEl.value = "";
  loadKnowledge();
}

async function searchKnowledge() {
  const query = document.getElementById("kb-query").value.trim();
  if (!query) return;
  const res = await api("/api/knowledge/search", { method: "POST", body: JSON.stringify({ query }) });
  if (!res.ok) return;
  const data = await res.json();
  const box = document.getElementById("kb-sources");
  box.innerHTML = "";
  if (!data.results.length) {
    const empty = document.createElement("div");
    empty.className = "kb-empty";
    empty.textContent = `چیزی برای «${query}» پیدا نشد.`;
    box.appendChild(empty);
    return;
  }
  data.results.forEach((r, i) => {
    const item = document.createElement("div");
    item.className = "kb-source kb-result";
    const title = document.createElement("b");
    title.textContent = `${i + 1}. ${r.source}`;
    const score = document.createElement("span");
    score.className = "score";
    score.textContent = Number(r.score).toFixed(2);
    item.append(title, document.createTextNode(" "), score, document.createElement("br"));
    item.append(document.createTextNode(String(r.text).slice(0, 220)));
    box.appendChild(item);
  });
}

/* ---------- صدا (TTS / STT) ---------- */
async function speakText(text) {
  try {
    const res = await api("/api/tts", { method: "POST", body: JSON.stringify({ text: text.slice(0, 2000) }) });
    if (!res.ok) {
      const detail = res.status === 424 ? "سرویس صوتی محلی در دسترس نیست." : "ساخت گفتار ناموفق بود.";
      alert("🔇 " + detail);
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.onended = () => URL.revokeObjectURL(url);
    audio.play().catch(() => URL.revokeObjectURL(url));
  } catch { /* مودال توکن یا خطای شبکه */ }
}

let mediaRecorder = null;
let recordedChunks = [];
const micBtn = document.getElementById("mic");

micBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => { if (e.data.size) recordedChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      micBtn.classList.remove("recording");
      micBtn.textContent = "🎤";
      const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      micBtn.disabled = true;
      try {
        const res = await api("/api/stt", {
          method: "POST",
          headers: { "Content-Type": blob.type || "audio/webm" },
          body: blob,
        });
        if (res.ok) {
          const data = await res.json();
          if (data.text) inputEl.value = (inputEl.value ? inputEl.value + " " : "") + data.text;
          inputEl.focus();
        } else if (res.status === 424) {
          alert("🎤 سرویس تبدیل گفتار محلی در دسترس نیست.");
        } else {
          alert("🎤 تبدیل گفتار ناموفق بود.");
        }
      } catch (err) {
        if (err.message !== "401") alert("🎤 تبدیل گفتار ناموفق بود.");
      } finally {
        micBtn.disabled = false;
      }
    };
    mediaRecorder.start();
    micBtn.classList.add("recording");
    micBtn.textContent = "⏹";
  } catch {
    alert("🎤 دسترسی میکروفون ممکن نشد؛ مرورگر اجازه نداد.");
  }
});

/* ---------- حافظهٔ ماندگار ---------- */
async function loadFacts() {
  const res = await api("/api/sessions");
  if (!res.ok) return;
  const sessions = await res.json();
  const web = sessions.find(s => s.chat_id === 999001);
  const facts = web ? web.facts : [];
  const listEl = document.getElementById("facts-list");
  document.getElementById("facts-count").textContent = facts.length ? `(${faNum(facts.length)})` : "";
  listEl.innerHTML = "";
  if (!facts.length) {
    const empty = document.createElement("div");
    empty.className = "fact-empty";
    empty.textContent = "هنوز چیزی ذخیره نکردی. با «＋» پایین، واقعیت‌های ماندگار اضافه کن — مثلاً اسمت، سلیقه‌ات، یا پروژهٔ فعلی‌ات.";
    listEl.appendChild(empty);
    return;
  }
  facts.forEach((fact, i) => {
    const item = document.createElement("div");
    item.className = "fact-item";
    const span = document.createElement("span");
    span.textContent = fact;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "fact-del";
    del.textContent = "✕";
    del.title = "حذف";
    del.setAttribute("aria-label", "حذف واقعیت");
    del.onclick = () => deleteFact(String(i + 1));
    item.append(span, del);
    listEl.appendChild(item);
  });
}

document.getElementById("fact-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("fact-input");
  const fact = input.value.trim();
  if (!fact) return;
  const res = await api("/api/facts", { method: "POST", body: JSON.stringify({ fact }) });
  if (res.ok) { input.value = ""; loadFacts(); refreshStats(); }
  else if (res.status === 409) { alert("سقف واقعیت‌های ماندگار پر است؛ یکی را حذف کن."); }
  else if (res.status !== 401) { alert("ذخیرهٔ واقعیت ناموفق بود."); }
});

async function deleteFact(key) {
  const res = await api("/api/facts/" + encodeURIComponent(key), { method: "DELETE" });
  if (res.ok) { loadFacts(); refreshStats(); }
}

/* ---------- وضعیت و آمار ---------- */
async function loadQuiz() {
  try {
    const res = await api("/api/quiz");
    if (!res.ok) return;
    const data = await res.json();
    const board = document.getElementById("quiz-board");
    const total = document.getElementById("quiz-total");
    // اول جدول همین چت وب؛ اگر خالی بود، جدول سراسری (بازیکنان تلگرام)
    const rows = ((data.leaderboard && data.leaderboard.length)
      ? data.leaderboard
      : data.global_leaderboard || []
    ).slice(0, 5);
    total.textContent = `${faNum(data.total_questions)} پرسش · ${faNum(data.round_seconds)} ثانیه`;
    board.innerHTML = "";
    if (!rows.length) {
      const empty = document.createElement("div");
      empty.className = "fact-empty";
      empty.textContent = "هنوز امتیازی ثبت نشده؛ در تلگرام /quiz را بزنید.";
      board.appendChild(empty);
      return;
    }
    const medals = ["🥇", "🥈", "🥉"];
    rows.forEach((row, i) => {
      const item = document.createElement("div");
      item.className = "fact-item";
      const name = document.createElement("span");
      name.textContent = `${medals[i] || (i + 1) + "."} ${row.name}`;
      const stats = document.createElement("span");
      stats.className = "score";
      stats.textContent = `${faNum(Number(row.score) || 0)} · ${faNum(Number(row.correct) || 0)} درست`;
      item.append(name, stats);
      board.appendChild(item);
    });
  } catch (err) {
    /* داشبورد نباید به خاطر مسابقه از کار بیفتد */
  }
}

async function resetQuiz() {
  if (!confirm("جدول امتیاز مسابقهٔ این چت پاک شود؟")) return;
  try {
    const res = await api("/api/quiz/reset", { method: "POST", body: JSON.stringify({}) });
    if (!res.ok) { alert("پاک‌کردن جدول ناموفق بود."); return; }
    loadQuiz();
  } catch (err) {
    if (err.message !== "401") alert("پاک‌کردن جدول ناموفق بود.");
  }
}

async function refreshStatus() {
  const res = await api("/api/status");
  if (!res.ok) return;
  const s = await res.json();
  const pills = document.getElementById("status-pills");
  pills.innerHTML = "";

  const modelPill = document.createElement("span");
  modelPill.className = `pill ${s.ollama_ok ? "ok" : "warn"}`;
  const dot = document.createElement("span");
  dot.className = "dot";
  modelPill.append(dot, document.createTextNode(s.ollama_ok ? "مدل متصل است" : "حالت نمایشی"));

  const namePill = document.createElement("span");
  namePill.className = "pill accent";
  namePill.title = "مدل فعال";
  namePill.textContent = `🧠 ${shortModel(s.model)}`;

  const personaPill = document.createElement("span");
  personaPill.className = "pill";
  personaPill.textContent = `${s.persona.icon} ${s.persona.name}`;

  pills.append(modelPill, namePill, personaPill);
  currentPersona = s.persona.id;
}

function shortModel(model) {
  const parts = String(model || "").split("/");
  const last = parts[parts.length - 1];
  return last.length > 28 ? last.slice(0, 26) + "…" : last;
}

async function refreshStats() {
  const res = await api("/api/status");
  if (!res.ok) return;
  const s = await res.json();
  document.getElementById("stat-turns").textContent = faNum(s.stats.turns);
  document.getElementById("stat-msgs").textContent = faNum(s.stats.messages_count);
  loadFacts();
}

/* ---------- عملیات ---------- */
async function clearChat() {
  const res = await api("/api/clear", { method: "POST" });
  if (!res.ok) return;
  chatEl.innerHTML = "";
  chatEl.appendChild(heroEl);
  heroEl.style.display = "";
  refreshStats();
  refreshStatus();
}

async function exportChat() {
  try {
    // توکن در هدر فرستاده می‌شود، نه در URL
    const res = await api("/api/export");
    if (!res.ok) { alert("خروجی گرفتن ناموفق بود."); return; }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "ircbot-chat.md";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    if (err.message !== "401") alert("خروجی گرفتن ناموفق بود.");
  }
}

function useSuggestion(text) {
  inputEl.value = text;
  sendMessage();
}

/* ---------- رویدادها ---------- */
sendBtn.addEventListener("click", sendMessage);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
});

document.querySelectorAll("[data-suggestion]").forEach(btn => {
  btn.addEventListener("click", () => useSuggestion(btn.dataset.suggestion || ""));
});
document.getElementById("kb-add").addEventListener("click", addKnowledge);
document.getElementById("kb-search").addEventListener("click", searchKnowledge);
document.getElementById("kb-query").addEventListener("keydown", e => {
  if (e.key === "Enter") { e.preventDefault(); searchKnowledge(); }
});
document.getElementById("quiz-reset").addEventListener("click", resetQuiz);
document.getElementById("clear-chat").addEventListener("click", clearChat);
document.getElementById("export-chat").addEventListener("click", exportChat);
document.getElementById("token-form").addEventListener("submit", e => {
  e.preventDefault();
  saveToken();
});
menuToggle.addEventListener("click", () => {
  setSidebarOpen(!document.body.classList.contains("sidebar-open"));
});
sidebarOverlay.addEventListener("click", () => setSidebarOpen(false));
document.addEventListener("keydown", e => {
  if (e.key === "Escape") setSidebarOpen(false);
});

/* ---------- راه‌اندازی ---------- */
async function boot() {
  try {
    // همهٔ بارگذاری‌ها مستقل‌اند؛ خطای یکی نباید بقیه را متوقف کند
    await Promise.allSettled([
      refreshStatus(),
      loadPersonas(),
      refreshStats(),
      loadMoods(),
      loadKnowledge(),
      loadQuiz(),
    ]);
    const res = await api("/api/history");
    if (res.ok) {
      const history = await res.json();
      if (history.length) {
        history.forEach(m => {
          if (m.role === "system") return;
          addMessage(m.role === "user" ? "user" : "bot", m.content);
        });
      }
    }
    inputEl.focus();
  } catch { /* مودال توکن باز می‌ماند تا کاربر توکن بدهد */ }
}

boot();
