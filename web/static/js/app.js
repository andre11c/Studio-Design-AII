// The page sends colors to the API and renders the JSON. Contrast math stays in Python.
const PANELS = ["overview", "contrast", "history", "color", "chat"];
const CHAT_KEY = "teny.chat.v1";
const LEVELS = [
  ["passes_aa_normal", "Обычный текст, AA"],
  ["passes_aaa_normal", "Обычный текст, AAA"],
  ["passes_aa_large", "Крупный текст, AA"],
  ["passes_aaa_large", "Крупный текст, AAA"],
];
const HARMONY_LABELS = {
  complementary: "Комплементарный",
  analogous: "Аналоговые",
  triadic: "Триада",
  split_complementary: "Split-complementary",
};
const DAMAGED = {
  record_corrupt: "Запись повреждена и не открывается.",
  record_mismatch: "Запись не совпадает с пересчётом и не открывается.",
  record_missing: "Файл проверки не найден.",
  journal_corrupt: "Журнал проверок повреждён.",
  journal_duplicate: "В журнале есть повторяющаяся запись.",
  check_id_invalid: "Идентификатор проверки не распознан.",
};

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-panel]").forEach((button) => {
    button.addEventListener("click", () => showPanel(button.dataset.panel));
  });
  bindColorPair("foreground", "foreground-picker");
  bindColorPair("background", "background-picker");
  bindColorPair("color-hex", "color-picker");
  document.querySelectorAll('input[name="text_size"]').forEach((input) => {
    input.addEventListener("change", paintPreview);
  });
  paintPreview();
  document.getElementById("contrast-form").addEventListener("submit", submitContrast);
  document.getElementById("color-form").addEventListener("submit", submitColor);
  document.getElementById("palette-save").addEventListener("click", savePalette);
  document.getElementById("history-refresh").addEventListener("click", loadHistory);
  document.getElementById("confirm-cancel").addEventListener("click", () => closeConfirm(false));
  document.getElementById("confirm-accept").addEventListener("click", () => closeConfirm(true));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !document.getElementById("confirm-dialog").hidden) closeConfirm(false);
  });
  const initial = location.hash.replace("#", "");
  showPanel(PANELS.includes(initial) ? initial : "overview");
});

function showPanel(name) {
  const panel = PANELS.includes(name) ? name : "overview";
  PANELS.forEach((item) => {
    document.getElementById(`panel-${item}`).hidden = item !== panel;
    const button = document.getElementById(`nav-${item}`);
    button.classList.toggle("active", item === panel);
    if (item === panel) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (location.hash !== `#${panel}`) history.replaceState(null, "", `#${panel}`);
  if (panel === "history") loadHistory();
  if (panel === "color") loadPalettes();
  if (panel === "chat") openChat();
}

function bindColorPair(textId, pickerId) {
  const text = document.getElementById(textId);
  const picker = document.getElementById(pickerId);
  const paint = textId === "color-hex" ? () => {} : paintPreview;
  text.addEventListener("input", () => {
    const css = cssColor(text.value);
    if (css) picker.value = css;
    paint();
  });
  picker.addEventListener("input", () => {
    text.value = picker.value.toUpperCase();
    paint();
  });
}

function paintPreview() {
  const preview = document.getElementById("contrast-preview");
  const sample = document.getElementById("preview-text");
  const caption = document.getElementById("preview-caption");
  const foreground = cssColor(document.getElementById("foreground").value);
  const background = cssColor(document.getElementById("background").value);
  const large = document.getElementById("text-large").checked;
  preview.classList.toggle("large", large);
  if (!foreground || !background) {
    preview.style.background = "#ffffff";
    sample.style.color = "#202631";
    caption.textContent = "Для предпросмотра нужны HEX #RGB или #RRGGBB";
    return;
  }
  preview.style.background = background;
  sample.style.color = foreground;
  caption.textContent = `${foreground.toUpperCase()} на ${background.toUpperCase()}`;
}

function cssColor(value) {
  const match = /^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.exec(String(value || "").trim());
  if (!match) return "";
  const digits = match[1].length === 3 ? match[1].replace(/./g, (character) => character + character) : match[1];
  return `#${digits.toLowerCase()}`;
}

async function submitContrast(event) {
  event.preventDefault();
  const error = document.getElementById("contrast-error");
  error.hidden = true;
  await withBusy(document.getElementById("contrast-submit"), "Считаю…", async () => {
    try {
      const payload = await postJson("/api/contrast", {
        foreground: document.getElementById("foreground").value,
        background: document.getElementById("background").value,
        text_size: document.getElementById("text-large").checked ? "large" : "normal",
      });
      renderContrast(document.getElementById("contrast-result"), payload, { allowDelete: false });
    } catch (problem) {
      error.hidden = false;
      error.textContent = problem.message;
    }
  });
}

async function submitColor(event) {
  event.preventDefault();
  const error = document.getElementById("color-error");
  error.hidden = true;
  await withBusy(document.getElementById("color-submit"), "Считаю…", async () => {
    try {
      renderColor(await postJson("/api/color", { hex: document.getElementById("color-hex").value }));
    } catch (problem) {
      error.hidden = false;
      error.textContent = problem.message;
    }
  });
}

async function savePalette() {
  const error = document.getElementById("color-error");
  error.hidden = true;
  await withBusy(document.getElementById("palette-save"), "Сохраняю…", async () => {
    try {
      const payload = await postJson("/api/palettes", { hex: document.getElementById("color-hex").value });
      renderColor(payload);
      await loadPalettes();
    } catch (problem) {
      error.hidden = false;
      error.textContent = problem.message;
    }
  });
}

async function loadHistory() {
  const list = document.getElementById("history-list");
  const error = document.getElementById("history-error");
  error.hidden = true;
  const status = document.getElementById("history-status");
  status.textContent = "Читаю сохранённые записи…";
  list.replaceChildren();
  try {
    const payload = await getJson("/api/contrast");
    const checks = Array.isArray(payload.checks) ? payload.checks : [];
    const damaged = Array.isArray(payload.damaged) ? payload.damaged : [];
    if (!checks.length && !damaged.length) {
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = "Сохранённых проверок пока нет.";
      list.append(empty);
      status.textContent = "";
      return;
    }
    checks.forEach((item) => list.append(historyButton(item)));
    damaged.forEach((item) => list.append(damagedNote(item, "contrast")));
    status.textContent = "";
  } catch (problem) {
    status.textContent = "";
    error.hidden = false;
    error.textContent = problem.message;
  }
}

function historyButton(item) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "history-item";
  const title = document.createElement("strong");
  title.textContent = `${shownHex(item.foreground)} на ${shownHex(item.background)}`;
  const meta = document.createElement("span");
  meta.textContent = `${shownDate(item.checked_at)} · ${shownRatio(item.ratio_text)}`;
  button.append(title, meta);
  const checkId = safeId(item.check_id);
  if (!checkId) {
    button.disabled = true;
    return button;
  }
  button.addEventListener("click", () => openCheck(checkId));
  return button;
}

function damagedNote(item, prefix) {
  const note = document.createElement("p");
  note.className = "form-error";
  const recordId = safeId(item.check_id || item.palette_id, prefix);
  const reason = DAMAGED[item.reason] || "Запись не открывается.";
  note.textContent = recordId ? `${recordId}: ${reason}` : reason;
  return note;
}

async function openCheck(checkId) {
  const error = document.getElementById("history-error");
  error.hidden = true;
  try {
    renderContrast(document.getElementById("history-detail"), await getJson(`/api/contrast/${checkId}`), { allowDelete: true });
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem.message;
  }
}

function renderContrast(container, item, options = {}) {
  container.hidden = false;
  container.replaceChildren();
  const heading = document.createElement("h2");
  heading.textContent = `${shownHex(item.foreground)} на ${shownHex(item.background)}`;
  const ratio = document.createElement("p");
  ratio.className = "ratio";
  ratio.textContent = shownRatio(item.ratio_text);
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = shownDate(item.checked_at);
  const summary = document.createElement("p");
  summary.className = "summary";
  summary.textContent = typeof item.summary === "string" ? item.summary : "";
  const checks = document.createElement("ul");
  checks.className = "checks";
  LEVELS.forEach(([key, label]) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = label;
    const mark = document.createElement("span");
    const passed = item[key] === true;
    mark.className = passed ? "pass" : "fail";
    mark.textContent = passed ? "Проходит" : "Не проходит";
    row.append(name, mark);
    checks.append(row);
  });
  const nonText = document.createElement("li");
  const nonTextName = document.createElement("span");
  nonTextName.textContent = "Нетекстовые элементы, 1.4.11";
  const nonTextMark = document.createElement("span");
  nonTextMark.className = item.passes_non_text === true ? "pass" : "fail";
  nonTextMark.textContent = item.passes_non_text === true ? "Проходит" : "Не проходит";
  nonText.append(nonTextName, nonTextMark);
  checks.append(nonText);
  const nonTextSummary = document.createElement("p");
  nonTextSummary.className = "summary";
  nonTextSummary.textContent = typeof item.non_text_summary === "string" ? item.non_text_summary : "";
  container.append(heading, ratio, meta, summary, nonTextSummary, checks);
  const checkId = safeId(item.check_id, "contrast");
  if (!checkId) return;
  const actions = document.createElement("div");
  actions.className = "result-actions";
  actions.append(downloadLink(`/api/contrast/${checkId}/export?format=json`, "Скачать JSON"));
  actions.append(downloadLink(`/api/contrast/${checkId}/export?format=html`, "Скачать HTML"));
  if (options.allowDelete) {
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Удалить";
    remove.addEventListener("click", () => deleteCheck(checkId));
    actions.append(remove);
  }
  container.append(actions);
}

function renderColor(payload) {
  const container = document.getElementById("color-result");
  container.hidden = false;
  container.replaceChildren();
  const heading = document.createElement("h2");
  heading.textContent = shownHex(payload.hex);
  const rgb = document.createElement("p");
  rgb.className = "meta";
  rgb.textContent = `RGB ${typeof payload.rgb_text === "string" ? payload.rgb_text : ""}`;
  const hsl = document.createElement("p");
  hsl.className = "meta";
  hsl.textContent = `HSL ${typeof payload.hsl_text === "string" ? payload.hsl_text : ""}`;
  container.append(heading, rgb, hsl);
  const paletteId = safeId(payload.palette_id, "palette");
  if (paletteId) {
    const actions = document.createElement("div");
    actions.className = "result-actions";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Удалить палитру";
    remove.addEventListener("click", () => deletePalette(paletteId));
    actions.append(remove);
    container.append(actions);
  }
  Object.entries(HARMONY_LABELS).forEach(([key, label]) => {
    const colors = payload.harmonies && Array.isArray(payload.harmonies[key]) ? payload.harmonies[key] : [];
    container.append(swatchGroup(label, colors, "Первый цвет — исходный. Остальные можно открыть отдельно."));
  });
  const tones = Array.isArray(payload.tones) ? payload.tones.map((item) => item && item.hex) : [];
  container.append(swatchGroup("Тональная шкала", tones, "Светлота 10, 30, 50, 70 и 90."));
}

function swatchGroup(label, colors, note) {
  const group = document.createElement("div");
  group.className = "group";
  const title = document.createElement("h3");
  title.textContent = label;
  const caption = document.createElement("p");
  caption.className = "meta";
  caption.textContent = note;
  const row = document.createElement("div");
  row.className = "swatch-row";
  colors.forEach((value) => {
    const hex = serverHex(value);
    if (!hex) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "swatch";
    const chip = document.createElement("i");
    chip.style.background = hex;
    const text = document.createElement("b");
    text.textContent = hex;
    button.append(chip, text);
    button.addEventListener("click", () => {
      document.getElementById("color-hex").value = hex;
      document.getElementById("color-picker").value = hex.toLowerCase();
      document.getElementById("color-form").requestSubmit();
    });
    row.append(button);
  });
  group.append(title, caption, row);
  return group;
}

async function postJson(url, payload) {
  return readResponse(await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }));
}

async function getJson(url) {
  return readResponse(await fetch(url));
}

async function readResponse(response) {
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const message = payload && typeof payload.message === "string" && payload.message
      ? payload.message
      : "Запрос не выполнен.";
    throw new Error(message);
  }
  if (!payload || typeof payload !== "object") throw new Error("Ответ сервера не распознан.");
  return payload;
}

function shownHex(value) {
  return serverHex(value) || "—";
}

function serverHex(value) {
  return typeof value === "string" && /^#[0-9A-F]{6}$/.test(value) ? value : "";
}

function shownRatio(value) {
  return typeof value === "string" && /^[0-9]+(?:\.[0-9]+)?:1$/.test(value) ? value : "—";
}

function shownDate(value) {
  if (typeof value !== "string") return "";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "";
  return parsed.toLocaleString("ru-RU");
}

function safeId(value, prefix = "contrast") {
  const pattern = prefix === "palette" ? /^palette-[0-9a-f]{32}$/ : /^contrast-[0-9a-f]{32}$/;
  return typeof value === "string" && pattern.test(value) ? value : "";
}

function downloadLink(href, label) {
  const link = document.createElement("a");
  link.href = href;
  link.textContent = label;
  return link;
}

async function loadPalettes() {
  const list = document.getElementById("palette-list");
  const error = document.getElementById("palette-error");
  error.hidden = true;
  list.replaceChildren();
  try {
    const payload = await getJson("/api/palettes");
    const palettes = Array.isArray(payload.palettes) ? payload.palettes : [];
    const damaged = Array.isArray(payload.damaged) ? payload.damaged : [];
    if (!palettes.length && !damaged.length) {
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = "Сохранённых палитр пока нет.";
      list.append(empty);
      return;
    }
    palettes.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-item";
      const title = document.createElement("strong");
      title.textContent = shownHex(item.hex);
      const meta = document.createElement("span");
      meta.textContent = shownDate(item.created_at);
      button.append(title, meta);
      const paletteId = safeId(item.palette_id, "palette");
      if (!paletteId) button.disabled = true;
      else button.addEventListener("click", () => openPalette(paletteId));
      list.append(button);
    });
    damaged.forEach((item) => list.append(damagedNote(item, "palette")));
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem.message;
  }
}

async function openPalette(paletteId) {
  const error = document.getElementById("palette-error");
  error.hidden = true;
  try {
    const payload = await getJson(`/api/palettes/${paletteId}`);
    document.getElementById("color-hex").value = payload.hex;
    document.getElementById("color-picker").value = String(payload.hex || "").toLowerCase();
    renderColor(payload);
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem.message;
  }
}

async function deleteCheck(checkId) {
  const accepted = await askConfirm("Проверка будет удалена с диска. Остальные записи останутся.");
  if (!accepted) return;
  const error = document.getElementById("history-error");
  error.hidden = true;
  try {
    await sendJson("DELETE", `/api/contrast/${checkId}`, { confirm: true });
    document.getElementById("history-detail").replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Запись удалена.";
    document.getElementById("history-detail").append(empty);
    await loadHistory();
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem.message;
  }
}

async function deletePalette(paletteId) {
  const accepted = await askConfirm("Палитра будет удалена с диска. Остальные записи останутся.");
  if (!accepted) return;
  const error = document.getElementById("palette-error");
  error.hidden = true;
  try {
    await sendJson("DELETE", `/api/palettes/${paletteId}`, { confirm: true });
    document.getElementById("color-result").hidden = true;
    document.getElementById("color-result").replaceChildren();
    await loadPalettes();
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem.message;
  }
}

let confirmResolver = null;

function askConfirm(text) {
  const dialog = document.getElementById("confirm-dialog");
  document.getElementById("confirm-text").textContent = text;
  dialog.hidden = false;
  document.getElementById("confirm-cancel").focus();
  return new Promise((resolve) => {
    confirmResolver = resolve;
  });
}

function closeConfirm(accepted) {
  document.getElementById("confirm-dialog").hidden = true;
  if (confirmResolver) confirmResolver(accepted);
  confirmResolver = null;
}

async function withBusy(button, label, action) {
  const previous = button.textContent;
  button.disabled = true;
  button.textContent = label;
  button.setAttribute("aria-busy", "true");
  try {
    await action();
  } finally {
    button.disabled = false;
    button.textContent = previous;
    button.removeAttribute("aria-busy");
  }
}

let chatReady = false;
let chatStatusMessage = document.getElementById("chat-status")
  ? document.getElementById("chat-status").textContent
  : "";

function openChat() {
  bindChatOnce();
  renderChat();
  refreshTenyStatus();
}

let chatBound = false;

function bindChatOnce() {
  if (chatBound) return;
  chatBound = true;
  document.getElementById("chat-form").addEventListener("submit", submitChat);
  document.getElementById("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitChat();
    }
  });
  document.getElementById("chat-new").addEventListener("click", () => {
    const store = chatStore();
    store.conversations.unshift(emptyConversation());
    store.active = store.conversations[0].id;
    saveChatStore(store);
    renderChat();
  });
  document.getElementById("chat-clear").addEventListener("click", () => {
    const store = chatStore();
    const current = activeConversation(store);
    current.messages = [];
    saveChatStore(store);
    renderChat();
  });
  document.getElementById("chat-delete").addEventListener("click", deleteConversation);
  document.getElementById("chat-conversations").addEventListener("change", (event) => {
    const store = chatStore();
    store.active = event.target.value;
    saveChatStore(store);
    renderChat();
  });
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = document.getElementById("chat-input");
      input.value = button.dataset.example || "";
      input.focus();
    });
  });
}

async function refreshTenyStatus() {
  const status = document.getElementById("chat-status");
  const error = document.getElementById("chat-error");
  error.hidden = true;
  try {
    const payload = await getJson("/api/teny/status");
    chatReady = payload.state === "model_ready" && payload.generation_available === true;
    chatStatusMessage = typeof payload.message === "string" ? payload.message : status.textContent;
    status.textContent = chatStatusMessage;
    status.dataset.state = payload.state || "model_error";
  } catch (problem) {
    chatReady = false;
    error.hidden = false;
    error.textContent = problem instanceof TypeError ? "Не удалось связаться с сервером." : (problem.message || "Не удалось получить статус модели.");
  }
  document.getElementById("chat-send").disabled = !chatReady;
}

async function submitChat(event) {
  if (event) event.preventDefault();
  const error = document.getElementById("chat-error");
  error.hidden = true;
  const input = document.getElementById("chat-input");
  const text = input.value.trim();
  if (!text) {
    error.hidden = false;
    error.textContent = "Сообщение пустое.";
    return;
  }
  if (!chatReady) {
    error.hidden = false;
    error.textContent = chatStatusMessage;
    return;
  }
  const store = chatStore();
  const current = activeConversation(store);
  const history = current.messages.slice(-19).map((item) => ({ role: item.role, content: item.content }));
  history.push({ role: "user", content: text });
  const pending = document.getElementById("chat-pending");
  const send = document.getElementById("chat-send");
  pending.hidden = false;
  send.disabled = true;
  send.setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/api/teny/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: current.id, messages: history }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok || !payload || typeof payload.reply !== "string") {
      chatReady = false;
      const message = payload && typeof payload.message === "string" ? payload.message : "Запрос не выполнен.";
      if (payload && payload.error === "model_not_trained") chatStatusMessage = message;
      error.hidden = false;
      error.textContent = message;
      document.getElementById("chat-status").textContent = chatStatusMessage;
      return;
    }
    current.messages.push({ role: "user", content: text });
    current.messages.push({ role: "assistant", content: payload.reply });
    if (!current.title) current.title = text.slice(0, 48);
    saveChatStore(store);
    input.value = "";
    renderChat();
  } catch (problem) {
    error.hidden = false;
    error.textContent = problem instanceof TypeError ? "Не удалось связаться с сервером." : (problem.message || "Не удалось отправить сообщение.");
  } finally {
    pending.hidden = true;
    send.removeAttribute("aria-busy");
    send.disabled = !chatReady;
  }
}

async function deleteConversation() {
  const accepted = await askConfirm("Этот диалог будет удалён из браузера. Остальные диалоги останутся.");
  if (!accepted) return;
  const store = chatStore();
  const current = activeConversation(store);
  store.conversations = store.conversations.filter((item) => item.id !== current.id);
  if (!store.conversations.length) store.conversations.push(emptyConversation());
  store.active = store.conversations[0].id;
  saveChatStore(store);
  renderChat();
}

function renderChat() {
  const store = chatStore();
  const current = activeConversation(store);
  const select = document.getElementById("chat-conversations");
  select.replaceChildren();
  store.conversations.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.title || "Новый диалог";
    option.selected = item.id === current.id;
    select.append(option);
  });
  const box = document.getElementById("chat-messages");
  box.replaceChildren();
  box.className = "chat-thread";
  document.getElementById("chat-empty").hidden = current.messages.length > 0;
  current.messages.forEach((message) => {
    const bubble = document.createElement("article");
    bubble.className = `chat-bubble ${message.role === "user" ? "user" : "assistant"}`;
    if (message.role === "assistant") renderMarkdown(bubble, message.content);
    else bubble.textContent = message.content;
    box.append(bubble);
  });
  const log = document.getElementById("chat-log");
  log.scrollTop = log.scrollHeight;
}

function renderMarkdown(container, source) {
  container.replaceChildren();
  String(source || "").split("```").forEach((chunk, index) => {
    if (index % 2 === 1) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      const newline = chunk.indexOf("\n");
      code.textContent = newline === -1 ? chunk : chunk.slice(newline + 1);
      pre.append(code);
      container.append(pre);
      return;
    }
    appendMarkdownBlocks(container, chunk);
  });
}

function appendMarkdownBlocks(container, source) {
  let list = null;
  let listKind = "";
  source.split("\n").forEach((line) => {
    const heading = /^(#{1,3}) (.+)$/.exec(line);
    if (heading) {
      list = null;
      const element = document.createElement(`h${heading[1].length + 1}`);
      element.append(...inlineNodes(heading[2]));
      container.append(element);
      return;
    }
    const bullet = /^- (.+)$/.exec(line);
    const numbered = /^\d+\. (.+)$/.exec(line);
    if (bullet || numbered) {
      const kind = bullet ? "ul" : "ol";
      if (!list || listKind !== kind) {
        list = document.createElement(kind);
        listKind = kind;
        container.append(list);
      }
      const item = document.createElement("li");
      item.append(...inlineNodes((bullet || numbered)[1]));
      list.append(item);
      return;
    }
    list = null;
    if (!line.trim()) return;
    const paragraph = document.createElement("p");
    paragraph.append(...inlineNodes(line));
    container.append(paragraph);
  });
}

function inlineNodes(text) {
  const nodes = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > last) nodes.push(document.createTextNode(text.slice(last, match.index)));
    const token = match[0];
    if (token.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      nodes.push(code);
    } else {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      nodes.push(strong);
    }
    last = match.index + token.length;
  }
  if (last < text.length) nodes.push(document.createTextNode(text.slice(last)));
  return nodes;
}

function chatStore() {
  try {
    const parsed = JSON.parse(localStorage.getItem(CHAT_KEY) || "");
    if (parsed && Array.isArray(parsed.conversations) && parsed.conversations.length) return parsed;
  } catch (problem) {
    /* A damaged browser record is replaced below. */
  }
  const store = freshChatStore();
  saveChatStore(store);
  return store;
}

function freshChatStore() {
  const conversation = emptyConversation();
  return { active: conversation.id, conversations: [conversation] };
}

function emptyConversation() {
  return { id: `chat-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`, title: "", messages: [] };
}

function activeConversation(store) {
  return store.conversations.find((item) => item.id === store.active) || store.conversations[0];
}

function saveChatStore(store) {
  localStorage.setItem(CHAT_KEY, JSON.stringify(store));
}

async function sendJson(method, url, payload) {
  return readResponse(await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }));
}
