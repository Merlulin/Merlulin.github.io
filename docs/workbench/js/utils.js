export const WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"];
export const WORK_TITLE_RE = /^\[([^\]]+)\]\s*([\s\S]*)$/;

export const $ = (id) => document.getElementById(id);
export const pad2 = (n) => String(n).padStart(2, "0");
export const toIso = (d) => `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
export const todayIso = () => toIso(new Date());

export const parseIso = (iso) => {
  const [y, m, d] = String(iso || todayIso()).split("-").map(Number);
  return new Date(y, (m || 1) - 1, d || 1);
};

export const addDays = (iso, n) => {
  const d = parseIso(iso);
  d.setDate(d.getDate() + n);
  return toIso(d);
};

export const startOfWeekMonday = (iso) => {
  const d = parseIso(iso);
  const offset = d.getDay() === 0 ? -6 : 1 - d.getDay();
  return addDays(iso, offset);
};

export const formatLong = (iso) => {
  const d = parseIso(iso);
  return `${d.getFullYear()}年${d.getMonth() + 1}月${d.getDate()}日 周${["日", "一", "二", "三", "四", "五", "六"][d.getDay()]}`;
};

export const formatMonth = (iso) => {
  const d = parseIso(iso);
  return `${d.getFullYear()}年${d.getMonth() + 1}月`;
};

export const daysBetween = (a, b) => Math.round((parseIso(b) - parseIso(a)) / 86400000);
export const newId = (prefix) => `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

export const timeToNum = (t) => {
  const [h, m] = String(t || "09:00").split(":").map(Number);
  return (h || 0) + (m || 0) / 60;
};

export const numToTime = (n) => `${pad2(Math.floor(n))}:${pad2(Math.round((n - Math.floor(n)) * 60) % 60)}`;

export function nowStamp() {
  const d = new Date();
  const tz = -d.getTimezoneOffset();
  const sign = tz >= 0 ? "+" : "-";
  const hh = pad2(Math.floor(Math.abs(tz) / 60));
  const mm = pad2(Math.abs(tz) % 60);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}T${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}${sign}${hh}:${mm}`;
}

export function formatStamp(updatedAt) {
  return updatedAt ? String(updatedAt).replace("T", " ").replace(/\+08:00$/, "（北京时间）") : "";
}

export function formatShortStamp(stamp) {
  if (!stamp) return "";
  return String(stamp).replace("T", " ").replace(/\+\d{2}:\d{2}$/, "").replace(/Z$/, "");
}

export function toDatetimeLocalValue(stamp) {
  const d = stamp ? new Date(stamp) : new Date();
  const src = Number.isNaN(d.getTime()) ? new Date() : d;
  return `${src.getFullYear()}-${pad2(src.getMonth() + 1)}-${pad2(src.getDate())}T${pad2(src.getHours())}:${pad2(src.getMinutes())}`;
}

export function fromDatetimeLocalValue(value) {
  if (!value) return nowStamp();
  const m = String(value).match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
  if (!m) return nowStamp();
  const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), 0);
  const tz = -d.getTimezoneOffset();
  const sign = tz >= 0 ? "+" : "-";
  const hh = pad2(Math.floor(Math.abs(tz) / 60));
  const mm = pad2(Math.abs(tz) % 60);
  return `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:00${sign}${hh}:${mm}`;
}

export function shanghaiTodayIso() {
  try {
    const parts = new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Shanghai",
      year: "numeric",
      month: "2-digit",
      day: "2-digit"
    }).formatToParts(new Date());
    const get = (type) => parts.find((p) => p.type === type)?.value || "";
    return `${get("year")}-${get("month")}-${get("day")}`;
  } catch {
    return todayIso();
  }
}

export function formatRecordMonth(ym) {
  const [y, m] = String(ym || "").split("-").map(Number);
  return `${y}年${m}月`;
}

export function shiftRecordMonth(ym, delta) {
  const [y, m] = String(ym || "").split("-").map(Number);
  const d = new Date(y, m - 1 + delta, 1);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}`;
}

export function formatWorkDateLabel(date) {
  if (!date || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return "未标日期";
  const [y, m, d] = date.split("-").map(Number);
  return `${y}年${m}月${d}日`;
}

export function formatFileSize(n) {
  const num = Number(n) || 0;
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(1)} MB`;
}

export function safeUploadFileName(name) {
  const base = String(name || "file").replace(/[\\/:*?"<>|]+/g, "_").trim() || "file";
  return base.slice(0, 120);
}

export function simpleHash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}

export const escapeHtml = (s) => String(s ?? "")
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;");

export const statusClass = (s) => ({
  "未开始": "todo",
  "进行中": "doing",
  "已完成": "done",
  "已暂停": "pause"
}[s] || "todo");

export function parseWorkLabel(raw, structured) {
  const source = String(raw || "").trim();
  const titleFromStruct = String(structured?.workTitle || structured?.titlePart || "").trim();
  const detailFromStruct = String(structured?.detail || structured?.detailPart || "").trim();
  if (titleFromStruct) {
    return {
      workTitle: titleFromStruct,
      detail: detailFromStruct,
      raw: source || composeWorkLabel(titleFromStruct, detailFromStruct)
    };
  }
  const m = source.match(WORK_TITLE_RE);
  if (m) return { workTitle: m[1].trim(), detail: (m[2] || "").trim(), raw: source };
  return { workTitle: "", detail: source, raw: source };
}

export function composeWorkLabel(workTitle, detail) {
  const title = String(workTitle || "").trim();
  const body = String(detail || "").trim();
  if (!title) return body;
  if (!body) return `[${title}]`;
  if (WORK_TITLE_RE.test(body) && body.startsWith(`[${title}]`)) return body;
  return `[${title}] ${body}`;
}

export function fillWorkFields(titleId, detailId, raw, structured) {
  const parsed = parseWorkLabel(raw, structured);
  const tEl = $(titleId);
  const dEl = $(detailId);
  if (tEl) tEl.value = parsed.workTitle;
  if (dEl) dEl.value = parsed.detail;
}

export function readWorkFields(titleId, detailId, errorId, emptyMsg) {
  const workTitle = ($(titleId)?.value || "").trim();
  const detail = ($(detailId)?.value || "").trim();
  const text = composeWorkLabel(workTitle, detail);
  if (!text) {
    if (errorId && $(errorId)) $(errorId).textContent = emptyMsg || "请填写工作标题或具体内容。";
    return null;
  }
  if (errorId && $(errorId)) $(errorId).textContent = "";
  return { workTitle, detail, text };
}

export function renderWorkHtml(raw, structured, options = {}) {
  const parsed = parseWorkLabel(raw, structured);
  if (parsed.workTitle) {
    const detail = parsed.detail
      ? `<div class="work-detail">${escapeHtml(parsed.detail)}</div>`
      : (options.allowEmptyDetail ? "" : `<div class="work-detail">${escapeHtml(parsed.workTitle)}</div>`);
    return `<div class="work-line"><span class="work-title">${escapeHtml(parsed.workTitle)}</span>${detail}</div>`;
  }
  return `<div class="work-line"><b class="work-name-plain">${escapeHtml(parsed.detail || raw || "")}</b></div>`;
}

export function renderWorkPlain(raw, structured) {
  const parsed = parseWorkLabel(raw, structured);
  if (parsed.workTitle && parsed.detail) return `[${parsed.workTitle}] ${parsed.detail}`;
  if (parsed.workTitle) return `[${parsed.workTitle}]`;
  return parsed.detail || String(raw || "");
}

export function inlineMarkdown(text) {
  let out = escapeHtml(text);
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return out;
}

export function renderMarkdown(md, emptyText = "暂无内容。") {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let i = 0;
  let para = [];
  const flushPara = () => {
    if (!para.length) return;
    html.push(`<p>${inlineMarkdown(para.join(" ").trim())}</p>`);
    para = [];
  };
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { flushPara(); i++; continue; }
    if (/^>\s?/.test(line)) {
      flushPara();
      const qLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^>\s?/, ""));
        i++;
      }
      html.push(`<blockquote>${qLines.map((l) => inlineMarkdown(l)).join("<br>")}</blockquote>`);
      continue;
    }
    if (/^\|/.test(line) && i + 1 < lines.length && /^\|?\s*-+/.test(lines[i + 1])) {
      flushPara();
      const rows = [];
      while (i < lines.length && /^\|/.test(lines[i])) {
        if (!/^\|?\s*-+/.test(lines[i])) rows.push(lines[i]);
        i++;
      }
      if (rows.length) {
        const cells = rows.map((row) => row.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim()));
        const head = cells[0];
        const body = cells.slice(1);
        html.push("<table><thead><tr>" + head.map((c) => `<th>${inlineMarkdown(c)}</th>`).join("") + "</tr></thead><tbody>"
          + body.map((r) => "<tr>" + r.map((c) => `<td>${inlineMarkdown(c)}</td>`).join("") + "</tr>").join("")
          + "</tbody></table>");
      }
      continue;
    }
    const heading = line.match(/^(#{1,3})\s+(.*)$/);
    if (heading) {
      flushPara();
      const level = heading[1].length;
      html.push(`<div class="md-h${level}">${inlineMarkdown(heading[2])}</div>`);
      i++;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      flushPara();
      html.push("<ul>");
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        html.push(`<li>${inlineMarkdown(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      html.push("</ul>");
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      flushPara();
      html.push("<ol>");
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        html.push(`<li>${inlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      html.push("</ol>");
      continue;
    }
    para.push(line.trim());
    i++;
  }
  flushPara();
  return html.join("") || `<div class="records-empty">${escapeHtml(emptyText)}</div>`;
}

export function showToast(message, options = {}) {
  const stack = $("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `<span>${escapeHtml(message)}</span>`;
  if (options.actionLabel && typeof options.onAction === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = options.actionLabel;
    btn.onclick = () => {
      options.onAction();
      el.remove();
    };
    el.appendChild(btn);
  }
  stack.appendChild(el);
  setTimeout(() => el.remove(), options.duration || 3200);
}

export async function copyText(text, label = "内容") {
  try {
    await navigator.clipboard.writeText(String(text || ""));
    showToast(`已复制${label}`);
  } catch {
    showToast(`复制失败，请手动复制`);
  }
}
