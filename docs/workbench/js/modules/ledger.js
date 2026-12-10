import {
  $, pad2, escapeHtml, todayIso, shanghaiTodayIso, nowStamp, newId,
  formatShortStamp, formatRecordMonth, shiftRecordMonth, formatWorkDateLabel,
  formatFileSize, safeUploadFileName, simpleHash, parseWorkLabel, renderWorkPlain,
  renderMarkdown, statusClass, showToast, copyText
} from "../utils.js";
import {
  LEDGER_SELECTION_KEY, MATERIAL_CATEGORIES, RECOMMENDED_PROJECT_TAGS,
  state, ui, isArchived, activeProjects, archivedProjects, ensureLedgerTagsArray,
  ensureProjectLedger, saveProjectLedger, projectSubtasks, subtaskChildren,
  countSubtaskTree, flattenSubtasks, blockersFor, isBlockerOpen, wikiPageById,
  ensureBlockersArray, saveStore, requestRender
} from "../state.js";
import { getToken, openSyncSettings, putRepoFile, deleteRepoFile, publicFileUrl, bytesToBase64, setSyncStatus } from "../sync.js";
import { openWikiPageEditor } from "./wiki.js";
import { renderSubtaskPanel, openProjectDialog } from "./projects.js";

let navigateCallback = null;
export function setLedgerNavigator(fn) {
  navigateCallback = fn;
}

export function loadStoredLedgerSelection() {
  try { return (localStorage.getItem(LEDGER_SELECTION_KEY) || "").trim() || null; } catch { return null; }
}
export function persistLedgerSelection(id) {
  ui.selectedLedgerProjectId = id || null;
  try {
    if (ui.selectedLedgerProjectId) localStorage.setItem(LEDGER_SELECTION_KEY, ui.selectedLedgerProjectId);
    else localStorage.removeItem(LEDGER_SELECTION_KEY);
  } catch {}
}

function sortLedgerTags(list) {
  return (list || []).slice().sort((a, b) => String(a.name || "").localeCompare(String(b.name || ""), "zh-Hans"));
}
function projectTagIds(p) {
  if (!p || !Array.isArray(p.tags)) return [];
  const known = new Set(ensureLedgerTagsArray().map((t) => t.id));
  return [...new Set(p.tags.filter((id) => id && known.has(id)))];
}
function resolveLedgerTags(ids) {
  const map = new Map(ensureLedgerTagsArray().map((t) => [t.id, t]));
  return (ids || []).map((id) => map.get(id)).filter(Boolean);
}
function renderTagChipsHtml(tags, options = {}) {
  if (!tags || !tags.length) {
    return options.empty ? `<span class="ledger-tag-chip muted">${escapeHtml(options.empty)}</span>` : "";
  }
  return tags.map((t) => {
    const rm = options.removableProjectId
      ? `<button type="button" data-remove-project-tag="${escapeHtml(options.removableProjectId)}" data-tag-id="${escapeHtml(t.id)}" aria-label="移除分类">×</button>`
      : "";
    return `<span class="ledger-tag-chip">${escapeHtml(t.name || "未命名")}${rm}</span>`;
  }).join("");
}

function projectDisplayStatus(p) {
  if (isArchived(p)) return { label: "已归档", cls: "done" };
  return { label: p.status || "进行中", cls: statusClass(p.status) };
}

function allProjects() {
  return (state.projects || []).slice();
}

/* =========================
   1. Project Management Dashboard
   ========================= */
function renderPmKpiStrip() {
  const el = $("pmKpiStrip");
  if (!el) return;
  const all = allProjects();
  const active = all.filter((p) => !isArchived(p));
  const archived = all.filter(isArchived);
  const doneAll = all.filter((p) => isArchived(p) || p.status === "已完成").length;
  const completionPct = all.length ? Math.round((doneAll / all.length) * 100) : 0;

  let totalSub = 0, doneSub = 0;
  for (const p of all) {
    const st = countSubtaskTree(projectSubtasks(p));
    totalSub += st.total;
    doneSub += st.done;
  }
  const subPct = totalSub ? Math.round((doneSub / totalSub) * 100) : 0;

  let filesCnt = 0, linksCnt = 0, recordsCnt = 0;
  for (const entry of Object.values(state.ledger || {})) {
    filesCnt += (entry?.files || []).length;
    linksCnt += (entry?.links || []).length;
    recordsCnt += (entry?.workRecords || []).length;
  }
  const resolvedBlockers = ensureBlockersArray().filter((b) => !isBlockerOpen(b)).length;

  el.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">全部项目</span></div>
      <div class="kpi-value">${all.length}</div>
      <div class="kpi-foot">
        <span class="kpi-pill teal">在办 ${active.length}</span>
        <span class="kpi-pill ok">已归档 ${archived.length}</span>
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">整体项目完成率</span></div>
      <div class="kpi-value">${completionPct}%</div>
      <div class="kpi-foot"><div class="kpi-bar"><span style="width:${completionPct}%"></span></div></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">子任务达成</span></div>
      <div class="kpi-value">${doneSub} / ${totalSub}</div>
      <div class="kpi-foot"><span class="kpi-pill ${subPct >= 70 ? "ok" : "teal"}">达成率 ${subPct}%</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">沉淀材料与打通堵点</span></div>
      <div class="kpi-value">${filesCnt + linksCnt + recordsCnt}</div>
      <div class="kpi-foot">
        <span class="kpi-pill">文件/外链 ${filesCnt + linksCnt}</span>
        <span class="kpi-pill ok">解决堵点 ${resolvedBlockers}</span>
      </div>
    </div>
  `;
}

function renderPmCategoryChart() {
  const el = $("pmCategoryChart");
  if (!el) return;
  const all = allProjects();
  const tags = sortLedgerTags(ensureLedgerTagsArray());
  const rows = tags.map((t) => {
    const items = all.filter((p) => projectTagIds(p).includes(t.id));
    const done = items.filter((p) => isArchived(p) || p.status === "已完成").length;
    const avgProg = items.length ? Math.round(items.reduce((s, p) => s + (Number(p.progress) || 0), 0) / items.length) : 0;
    return { id: t.id, name: t.name, total: items.length, done, active: items.length - done, avgProg };
  });
  const untagged = all.filter((p) => projectTagIds(p).length === 0);
  if (untagged.length || !rows.length) {
    const done = untagged.filter((p) => isArchived(p) || p.status === "已完成").length;
    const avgProg = untagged.length ? Math.round(untagged.reduce((s, p) => s + (Number(p.progress) || 0), 0) / untagged.length) : 0;
    rows.push({ id: "untagged", name: "未分类", total: untagged.length, done, active: untagged.length - done, avgProg });
  }
  const maxTotal = Math.max(...rows.map((r) => r.total), 1);

  if (!all.length) {
    el.innerHTML = `<div class="ledger-placeholder">暂无项目数据，新建项目并打上分类标签后将自动生成分类分布图。</div>`;
    return;
  }

  const hintHtml = !tags.length
    ? `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;border-radius:9px;background:var(--teal-soft);font-size:12px;color:var(--teal-deep);">
        <span>尚未创建项目分类，载入推荐分类后可按业务大类查看分布</span>
        <button type="button" class="btn tiny primary" data-seed-project-tags>载入推荐分类</button>
      </div>`
    : "";

  el.innerHTML = hintHtml + rows.map((r) => {
    const doneW = (r.done / maxTotal) * 100;
    const activeW = (r.active / maxTotal) * 100;
    const isSel = ui.ledgerTagFilter === r.id;
    return `
      <button type="button" class="pm-cat-row${isSel ? " active" : ""}" data-ledger-tag-filter="${escapeHtml(r.id)}">
        <div class="pm-cat-row-top">
          <span class="pm-cat-name">${escapeHtml(r.name)}</span>
          <span class="pm-cat-meta">${r.total} 个（已完成 ${r.done} / 在办 ${r.active}）· 均进度 ${r.avgProg}%</span>
        </div>
        <div class="pm-cat-bar-track">
          <span class="pm-cat-bar-done" style="width:${doneW}%"></span>
          <span class="pm-cat-bar-active" style="width:${activeW}%"></span>
        </div>
      </button>
    `;
  }).join("") + `
    <div class="pm-chart-legend">
      <span><i class="pm-legend-swatch teal"></i>已完成 / 已归档</span>
      <span><i class="pm-legend-swatch blue"></i>进行中 / 未开始</span>
      ${ui.ledgerTagFilter !== "all" ? `<button type="button" class="btn tiny ghost" data-ledger-tag-filter="all" style="margin-left:auto;">清除分类筛选</button>` : ""}
    </div>
  `;
}

function renderPmTrendChart() {
  const el = $("pmTrendChart");
  if (!el) return;
  const nowYm = shanghaiTodayIso().slice(0, 7);
  // Build last 6 months ending at current month (or latest project/todo month)
  const months = [];
  for (let i = -5; i <= 0; i++) months.push(shiftRecordMonth(nowYm, i));

  const all = allProjects();
  const todos = state.todos || [];
  const stats = months.map((ym) => {
    const projCount = all.filter((p) => {
      const s = (p.start || "").slice(0, 7);
      const e = (p.archivedAt || p.end || p.start || "").slice(0, 7);
      return (s && e && s <= ym && ym <= e) || (p.archivedAt || "").startsWith(ym);
    }).length;
    const archivedCount = all.filter((p) => isArchived(p) && (p.archivedAt || p.end || "").startsWith(ym)).length;
    const doneTodoCount = todos.filter((t) => t.done && (t.date || "").startsWith(ym)).length;
    return { ym, label: `${Number(ym.slice(5))}月`, projCount, archivedCount, doneTodoCount };
  });

  const maxProj = Math.max(...stats.map((s) => s.projCount), 1);
  const maxTodo = Math.max(...stats.map((s) => s.doneTodoCount), 1);

  el.innerHTML = `
    <div class="pm-trend-bars">
      ${stats.map((s) => {
        const projH = s.projCount ? Math.max(Math.round((s.projCount / maxProj) * 86), 8) : 3;
        const todoH = s.doneTodoCount ? Math.max(Math.round((s.doneTodoCount / maxTodo) * 86), 8) : 3;
        const tip = `${s.ym}：活跃/推进项目 ${s.projCount} 个（归档 ${s.archivedCount} 个），完成待办 ${s.doneTodoCount} 项`;
        return `
          <div class="pm-month-col" title="${escapeHtml(tip)}">
            <div class="pm-month-pair">
              <div class="pm-bar-wrap">
                <span class="pm-bar-val">${s.projCount || ""}</span>
                <div class="pm-bar-col proj" style="height:${projH}px"></div>
              </div>
              <div class="pm-bar-wrap">
                <span class="pm-bar-val">${s.doneTodoCount || ""}</span>
                <div class="pm-bar-col todo" style="height:${todoH}px"></div>
              </div>
            </div>
            <span class="pm-month-label">${escapeHtml(s.label)}</span>
          </div>
        `;
      }).join("")}
    </div>
    <div class="pm-chart-legend">
      <span><i class="pm-legend-swatch teal"></i>推进/归档项目数</span>
      <span><i class="pm-legend-swatch blue"></i>月度完成待办数</span>
    </div>
  `;
}

export function renderPmDashboard() {
  renderPmKpiStrip();
  renderPmCategoryChart();
  renderPmTrendChart();
}

/* =========================
   2. Unified All-Projects Explorer
   ========================= */
function projectSearchHaystack(p) {
  const tagNames = resolveLedgerTags(projectTagIds(p)).map((t) => t.name || "");
  const entry = state.ledger?.[p.id] || {};
  const subText = flattenSubtasks(projectSubtasks(p)).map((s) => s.label).join(" ");
  const fileNames = (entry.files || []).map((f) => `${f.name || ""} ${f.category || ""} ${f.note || ""}`);
  const linkNames = (entry.links || []).map((l) => `${l.title || ""} ${l.category || ""} ${l.note || ""} ${l.url || ""}`);
  const recordTexts = (entry.workRecords || []).map((r) => r.text || "");
  return [
    p.name, p.workTitle, p.detail, p.summary, p.status,
    p.start, p.end, formatShortStamp(p.archivedAt), subText,
    entry.notes, ...tagNames, ...fileNames, ...linkNames, ...recordTexts
  ].filter(Boolean).join(" ").toLowerCase();
}

function filteredProjects() {
  const q = ui.ledgerSearchQuery.trim().toLowerCase();
  let items = allProjects();

  if (ui.ledgerScopeFilter === "active") {
    items = items.filter((p) => !isArchived(p) && p.status !== "已完成");
  } else if (ui.ledgerScopeFilter === "ready") {
    items = items.filter((p) => !isArchived(p) && p.status === "已完成");
  } else if (ui.ledgerScopeFilter === "archived") {
    items = items.filter(isArchived);
  }

  if (ui.ledgerTagFilter === "untagged") {
    items = items.filter((p) => projectTagIds(p).length === 0);
  } else if (ui.ledgerTagFilter !== "all") {
    items = items.filter((p) => projectTagIds(p).includes(ui.ledgerTagFilter));
  }

  if (ui.ledgerYearFilter !== "all") {
    items = items.filter((p) => (p.archivedAt || p.end || p.start || "").startsWith(ui.ledgerYearFilter));
  }

  if (q) items = items.filter((p) => projectSearchHaystack(p).includes(q));

  if (ui.ledgerSort === "end") {
    items.sort((a, b) => String(b.end || "").localeCompare(String(a.end || "")));
  } else if (ui.ledgerSort === "archivedAt") {
    items.sort((a, b) => String(b.archivedAt || b.updatedAt || "").localeCompare(String(a.archivedAt || a.updatedAt || "")));
  } else if (ui.ledgerSort === "progress") {
    items.sort((a, b) => (Number(b.progress) || 0) - (Number(a.progress) || 0));
  } else {
    // updatedAt (active projects first on tie)
    items.sort((a, b) => String(b.updatedAt || b.archivedAt || b.start || "").localeCompare(String(a.updatedAt || a.archivedAt || a.start || "")));
  }
  return items;
}

function renderLedgerFilters() {
  const all = allProjects();
  const activeCnt = all.filter((p) => !isArchived(p) && p.status !== "已完成").length;
  const readyCnt = all.filter((p) => !isArchived(p) && p.status === "已完成").length;
  const archivedCnt = all.filter(isArchived).length;
  if ($("pmScopeAll")) $("pmScopeAll").textContent = String(all.length);
  if ($("pmScopeActive")) $("pmScopeActive").textContent = String(activeCnt);
  if ($("pmScopeReady")) $("pmScopeReady").textContent = String(readyCnt);
  if ($("pmScopeArchived")) $("pmScopeArchived").textContent = String(archivedCnt);
  document.querySelectorAll("[data-pm-scope]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-pm-scope") === ui.ledgerScopeFilter);
  });

  const tagEl = $("ledgerTagFilters");
  if (tagEl) {
    const tags = sortLedgerTags(ensureLedgerTagsArray());
    const chips = [{ id: "all", label: "全部分类" }, { id: "untagged", label: "未分类" }, ...tags.map((t) => ({ id: t.id, label: t.name }))];
    tagEl.innerHTML = chips.map((c) => `
      <button type="button" class="filter-chip${ui.ledgerTagFilter === c.id ? " active" : ""}" data-ledger-tag-filter="${escapeHtml(c.id)}">${escapeHtml(c.label)}</button>
    `).join("");
  }
  const yearSel = $("ledgerYearFilter");
  if (yearSel) {
    const years = [...new Set(all.map((p) => (p.archivedAt || p.end || p.start || "").slice(0, 4)).filter((y) => /^\d{4}$/.test(y)))].sort().reverse();
    const prev = ui.ledgerYearFilter;
    yearSel.innerHTML = [`<option value="all">全部年份</option>`].concat(years.map((y) => `<option value="${y}">${y}年</option>`)).join("");
    yearSel.value = [...yearSel.options].some((o) => o.value === prev) ? prev : "all";
  }
  if ($("ledgerSortSelect")) $("ledgerSortSelect").value = ui.ledgerSort;
}

export function renderLedgerList() {
  const listEl = $("ledgerList");
  const summary = $("ledgerSummary");
  if (!listEl) return;
  renderLedgerFilters();
  const all = allProjects();
  const items = filteredProjects();
  if (!ui.selectedLedgerProjectId || !all.some((p) => p.id === ui.selectedLedgerProjectId)) {
    persistLedgerSelection((items[0] || all[0])?.id || null);
  }
  const filterActive = ui.ledgerScopeFilter !== "all" || ui.ledgerTagFilter !== "all" || ui.ledgerYearFilter !== "all" || !!ui.ledgerSearchQuery.trim();
  if (summary) {
    summary.textContent = all.length
      ? `共 ${all.length} 个项目（在办 ${activeProjects().length} · 已归档 ${archivedProjects().length}）${filterActive ? ` · 当前筛选 ${items.length} 个` : ""}`
      : "还没有项目，点击右上角「+ 新建项目」开始管理。";
  }
  if (!items.length) {
    listEl.innerHTML = `<div class="list-empty" style="margin:0;">${all.length ? "当前筛选条件下没有匹配的项目。" : "暂无项目。"}</div>`;
    return;
  }
  listEl.innerHTML = items.map((p) => {
    const active = p.id === ui.selectedLedgerProjectId;
    const st = projectDisplayStatus(p);
    const entry = state.ledger?.[p.id] || {};
    const fileCnt = (entry.files || []).length + (entry.links || []).length;
    const recCnt = (entry.workRecords || []).length;
    const subStats = countSubtaskTree(projectSubtasks(p));
    const tags = resolveLedgerTags(projectTagIds(p));
    return `
      <button type="button" class="ledger-item${active ? " active" : ""}" data-select-ledger="${p.id}">
        <div class="ledger-item-head">
          <div class="ledger-item-title">${escapeHtml(renderWorkPlain(p.name, p))}</div>
          <span class="status ${st.cls}">${escapeHtml(st.label)}</span>
        </div>
        <p class="ledger-item-meta">${escapeHtml(p.start || "—")} 至 ${escapeHtml(p.end || "—")}</p>
        <div class="ledger-item-progress">
          <div class="ledger-item-bar"><span style="width:${Number(p.progress) || 0}%"></span></div>
          <span>${Number(p.progress) || 0}%</span>
        </div>
        <div class="ledger-item-stats">
          ${subStats.total ? `<span class="ledger-stat-pill">✓ ${subStats.done}/${subStats.total} 子任务</span>` : ""}
          <span class="ledger-stat-pill">📎 ${fileCnt} 材料</span>
          <span class="ledger-stat-pill">📝 ${recCnt} 记录</span>
        </div>
        <div class="ledger-tag-chips">${renderTagChipsHtml(tags, { empty: "未分类" })}</div>
      </button>
    `;
  }).join("");
}

// Auto-extract work records from monthly markdown
const monthlyMdCache = new Map();
let autoWorkSyncToken = 0;
const autoWorkSynced = new Set();

function projectMatchTokens(project) {
  const tokens = [];
  const push = (v) => { const s = String(v || "").trim(); if (s && !tokens.includes(s)) tokens.push(s); };
  push(project.name); push(project.workTitle); push(project.detail);
  const parsed = parseWorkLabel(project.name, project);
  push(parsed.workTitle); push(parsed.detail);
  push(renderWorkPlain(project.name, project));
  const paren = String(project.name || "").match(/^(.+?)[（(](.+?)[）)]$/);
  if (paren) { push(paren[1]); push(paren[2]); }
  return tokens.sort((a, b) => b.length - a.length);
}
function textMatchesProject(text, project) {
  const hay = String(text || "");
  if (!hay) return false;
  for (const token of projectMatchTokens(project)) {
    let from = 0;
    while (from <= hay.length) {
      const idx = hay.indexOf(token, from);
      if (idx < 0) break;
      const after = hay.slice(idx + token.length);
      if (/^\s*[0-9]/.test(after) || /^[0-9A-Za-z\u4e00-\u9fff]/.test(after)) { from = idx + 1; continue; }
      return true;
    }
  }
  return false;
}
function parseDayHeading(line, ym) {
  const m = String(line || "").match(/^###\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日/);
  if (!m) return null;
  const [y] = ym.split("-").map(Number);
  return `${y}-${pad2(Number(m[1]))}-${pad2(Number(m[2]))}`;
}
function extractAutoWorkSnippets(md, ym, project) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let section = "", currentDate = null, inProgressTable = false;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (/^##\s+/.test(line)) { section = line.replace(/^##\s+/, ""); currentDate = null; inProgressTable = section.includes("主要工作"); continue; }
    if (/^###\s+/.test(line)) { currentDate = parseDayHeading(line, ym); continue; }
    if (inProgressTable && /^\|/.test(line) && !/^\|?\s*-+/.test(line)) {
      const cells = line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      if (cells.length >= 2 && cells[0] !== "项目" && textMatchesProject(cells[0], project)) {
        const text = `【主要工作与进度】${cells[0]} · 起止 ${cells[1] || "—"} · 进度 ${cells[2] || "—"} · 状态 ${cells[3] || "—"}${cells[4] ? ` · ${cells[4]}` : ""}`;
        out.push({ date: `${ym}-01`, text, sourceKey: `${ym}|table|${simpleHash(cells[0] + "|" + (cells[4] || ""))}` });
      }
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      if (section.includes("本月概览")) continue;
      const bullet = line.replace(/^[-*]\s+/, "").trim();
      if (!bullet || !textMatchesProject(bullet, project)) continue;
      const date = currentDate || `${ym}-01`;
      const kind = section.includes("已完成") ? "done" : (section.includes("进行中") ? "ongoing" : "note");
      out.push({ date, text: bullet, sourceKey: `${ym}|${kind}|${date}|${simpleHash(bullet)}` });
    }
  }
  const seen = new Set();
  return out.filter((item) => { if (seen.has(item.sourceKey)) return false; seen.add(item.sourceKey); return true; });
}
async function fetchMonthlyMd(ym) {
  if (monthlyMdCache.has(ym)) return monthlyMdCache.get(ym);
  try {
    const res = await fetch(`records/${ym}.md?t=${Date.now()}`, { cache: "no-store" });
    if (!res.ok) { monthlyMdCache.set(ym, null); return null; }
    const md = await res.text();
    monthlyMdCache.set(ym, md);
    return md;
  } catch { monthlyMdCache.set(ym, null); return null; }
}
function monthsForProject(project) {
  const months = [];
  const start = (project.start || "").slice(0, 7);
  const end = (project.archivedAt || project.end || shanghaiTodayIso()).slice(0, 7);
  let cur = /^\d{4}-\d{2}$/.test(start) ? start : "2026-11";
  const stop = /^\d{4}-\d{2}$/.test(end) ? end : shanghaiTodayIso().slice(0, 7);
  for (let i = 0; i < 24; i++) {
    months.push(cur);
    if (cur >= stop) break;
    cur = shiftRecordMonth(cur, 1);
  }
  const nowYm = shanghaiTodayIso().slice(0, 7);
  if (!months.includes(nowYm)) months.push(nowYm);
  return months;
}
async function syncAutoWorkRecords(project) {
  if (!project?.id) return false;
  const entry = ensureProjectLedger(project.id);
  const existing = entry.workRecords || [];
  const bySource = new Map(existing.filter((r) => r.sourceKey).map((r) => [r.sourceKey, r]));
  let changed = false;
  const stamp = nowStamp();
  for (const ym of monthsForProject(project)) {
    const md = await fetchMonthlyMd(ym);
    if (!md) continue;
    for (const snip of extractAutoWorkSnippets(md, ym, project)) {
      const prev = bySource.get(snip.sourceKey);
      if (!prev) {
        const item = {
          id: newId("lr"), date: snip.date, text: snip.text, autoText: snip.text,
          source: "auto", sourceKey: snip.sourceKey, manualEdited: false,
          autoSyncedAt: stamp, createdAt: stamp, updatedAt: stamp
        };
        existing.push(item);
        bySource.set(snip.sourceKey, item);
        changed = true;
      } else {
        prev.autoText = snip.text;
        prev.autoSyncedAt = stamp;
        prev.date = snip.date || prev.date;
        if (!prev.manualEdited && prev.text !== snip.text) {
          prev.text = snip.text;
          prev.updatedAt = stamp;
          changed = true;
        }
      }
    }
  }
  if (changed) {
    entry.workRecords = existing;
    entry.updatedAt = stamp;
    state.updatedAt = stamp;
    saveStore(null, { keepStamp: true });
  }
  return changed;
}

function queueAutoWorkSync(project) {
  if (!project?.id || autoWorkSynced.has(project.id)) return;
  const token = ++autoWorkSyncToken;
  const status = $(`workRecordsStatus-${project.id}`);
  if (status) status.textContent = "正在从月度记录摘录…";
  syncAutoWorkRecords(project).then((changed) => {
    if (token !== autoWorkSyncToken) return;
    autoWorkSynced.add(project.id);
    if (ui.selectedLedgerProjectId === project.id && ui.activeBoard === "ledger") {
      renderLedger();
      const el = $(`workRecordsStatus-${project.id}`);
      if (el) el.textContent = changed ? "已根据月度记录更新摘录" : "月度摘录已是最新";
    }
  }).catch(() => {
    if (token !== autoWorkSyncToken) return;
    const el = $(`workRecordsStatus-${project.id}`);
    if (el) el.textContent = "月度摘录加载失败";
  });
}

function renderSubtaskSnapshot(nodes) {
  return nodes.map((n) => {
    const ch = subtaskChildren(n);
    return `
      <div>
        <div class="snapshot-item${n.done ? " done" : ""}">
          <span class="snapshot-dot${n.done ? "" : " open"}">${n.done ? "✓" : "•"}</span>
          <span>${escapeHtml(n.text || "")}</span>
        </div>
        ${ch.length ? `<div class="snapshot-children">${renderSubtaskSnapshot(ch)}</div>` : ""}
      </div>
    `;
  }).join("");
}

function renderWorkRecordsSection(project) {
  const entry = ensureProjectLedger(project.id);
  const rows = (entry.workRecords || []).slice().sort((a, b) =>
    (a.date || "").localeCompare(b.date || "") || String(a.createdAt || "").localeCompare(String(b.createdAt || ""))
  );
  const byDate = new Map();
  for (const r of rows) {
    const k = r.date || "undated";
    if (!byDate.has(k)) byDate.set(k, []);
    byDate.get(k).push(r);
  }
  const days = [...byDate.keys()].sort();
  const body = days.length ? days.map((date) => {
    const items = byDate.get(date).map((r) => {
      const badge = r.manualEdited
        ? `<span class="ledger-badge manual">已手改</span>`
        : `<span class="ledger-badge">${r.source === "manual" ? "手动添加" : "自动摘录"}</span>`;
      return `
        <div class="ledger-work-item">
          <p class="ledger-work-text">${escapeHtml(r.text || "")}</p>
          <div class="ledger-work-meta">
            ${badge}
            <button class="btn tiny" type="button" data-edit-work-record="${project.id}" data-record-id="${r.id}">编辑</button>
            <button class="btn tiny danger" type="button" data-del-work-record="${project.id}" data-record-id="${r.id}">删除</button>
          </div>
          <div class="ledger-inline-form" data-work-edit-form="${r.id}" hidden>
            <textarea data-work-edit-text="${r.id}">${escapeHtml(r.text || "")}</textarea>
            <div class="ledger-section-actions">
              <button class="btn tiny primary" type="button" data-save-work-record="${project.id}" data-record-id="${r.id}">保存</button>
              <button class="btn tiny ghost" type="button" data-cancel-work-edit="${r.id}">取消</button>
            </div>
          </div>
        </div>
      `;
    }).join("");
    return `<div class="ledger-work-day"><h5>${escapeHtml(formatWorkDateLabel(date === "undated" ? "" : date))}</h5>${items}</div>`;
  }).join("") : `<p class="ledger-placeholder">暂无过程工作记录。可点「从月度记录刷新」，或手动补充。</p>`;

  return `
    <div class="ledger-section-actions">
      <button class="btn tiny" type="button" data-refresh-work-records="${project.id}">从月度记录刷新</button>
      <button class="btn tiny primary" type="button" data-toggle-add-work="${project.id}">手动补充记录</button>
      <span class="ledger-item-meta" id="workRecordsStatus-${project.id}"></span>
    </div>
    <div class="ledger-inline-form" id="addWorkForm-${project.id}" hidden>
      <div class="fields">
        <div class="field"><label>日期</label><input type="date" id="addWorkDate-${project.id}" value="${escapeHtml(todayIso())}" /></div>
        <div class="field span-2"><label>内容</label><textarea id="addWorkText-${project.id}" placeholder="补充一条与本项目相关的工作记录"></textarea></div>
      </div>
      <div class="ledger-section-actions">
        <button class="btn tiny primary" type="button" data-add-work-record="${project.id}">保存</button>
        <button class="btn tiny ghost" type="button" data-toggle-add-work="${project.id}">取消</button>
      </div>
    </div>
    <div class="ledger-work-list">${body}</div>
  `;
}

function renderFilesSection(project) {
  const entry = ensureProjectLedger(project.id);
  const catFilter = ui.ledgerMaterialCat || "全部";
  const matchCat = (item) => catFilter === "全部" || (item.category || "其他") === catFilter;
  const files = (entry.files || []).filter(matchCat).slice().sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));
  const links = (entry.links || []).filter(matchCat).slice().sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));

  const catOptions = MATERIAL_CATEGORIES.filter((c) => c !== "全部").map((c) => `<option value="${c}">${c}</option>`).join("");
  const catChips = MATERIAL_CATEGORIES.map((c) => `
    <button type="button" class="filter-chip${catFilter === c ? " active" : ""}" data-ledger-mat-cat="${c}">${c}</button>
  `).join("");

  const fileRows = files.length ? files.map((f) => {
    const url = publicFileUrl(f.path);
    return `
      <div class="ledger-file-item">
        <div>
          <h5>${escapeHtml(f.name || "未命名文件")} <span class="ledger-badge cat">${escapeHtml(f.category || "其他")}</span></h5>
          <p><a href="${escapeHtml(url)}" target="_blank" rel="noopener">打开文件 ↗</a> · ${escapeHtml(formatFileSize(f.size))}</p>
          ${f.note ? `<p>${escapeHtml(f.note)}</p>` : ""}
        </div>
        <div class="ledger-section-actions" style="margin:0;justify-content:flex-end;">
          <button class="btn tiny" type="button" data-copy-text="${escapeHtml(url)}" data-copy-label="文件链接">复制链接</button>
          <button class="btn tiny" type="button" data-rename-ledger-file="${project.id}" data-file-id="${f.id}">重命名</button>
          <button class="btn tiny" type="button" data-note-ledger-file="${project.id}" data-file-id="${f.id}">备注</button>
          <button class="btn tiny" type="button" data-replace-ledger-file="${project.id}" data-file-id="${f.id}">替换</button>
          <button class="btn tiny danger" type="button" data-del-ledger-file="${project.id}" data-file-id="${f.id}">删除</button>
        </div>
      </div>
    `;
  }).join("") : `<p class="ledger-placeholder">当前分类下没有上传文件。</p>`;

  const linkRows = links.length ? links.map((l) => `
    <div class="ledger-link-item">
      <div>
        <h5>${escapeHtml(l.title || "未命名链接")} <span class="ledger-badge cat">${escapeHtml(l.category || "其他")}</span></h5>
        <p><a href="${escapeHtml(l.url || "#")}" target="_blank" rel="noopener">${escapeHtml(l.url || "")}</a></p>
        ${l.note ? `<p>${escapeHtml(l.note)}</p>` : ""}
      </div>
      <div class="ledger-section-actions" style="margin:0;justify-content:flex-end;">
        <button class="btn tiny" type="button" data-copy-text="${escapeHtml(l.url || "")}" data-copy-label="链接">复制</button>
        <button class="btn tiny" type="button" data-edit-ledger-link="${project.id}" data-link-id="${l.id}">编辑</button>
        <button class="btn tiny danger" type="button" data-del-ledger-link="${project.id}" data-link-id="${l.id}">删除</button>
      </div>
    </div>
  `).join("") : `<p class="ledger-placeholder">当前分类下没有外部链接。</p>`;

  return `
    <p class="ledger-warn">仓库为公开仓库：上传的文件可通过链接访问。合同原文、财务凭证等敏感材料建议只添加本地/云盘索引说明，勿上传敏感原文。</p>
    <div class="chip-row" style="margin-bottom:10px;">${catChips}</div>
    <div class="ledger-section-actions">
      <select id="uploadFileCat-${project.id}" class="project-sort-select" aria-label="上传材料分类">${catOptions}</select>
      <button class="btn tiny primary" type="button" data-upload-ledger-file="${project.id}">上传文件</button>
      <button class="btn tiny" type="button" data-toggle-add-link="${project.id}">添加外部链接</button>
      <input type="file" id="ledgerFileInput-${project.id}" hidden />
      <input type="file" id="ledgerFileReplaceInput-${project.id}" hidden />
      <span class="ledger-item-meta" id="ledgerFileStatus-${project.id}"></span>
    </div>
    <div class="ledger-inline-form" id="addLinkForm-${project.id}" hidden>
      <div class="fields">
        <div class="field"><label>标题</label><input id="addLinkTitle-${project.id}" placeholder="例如：课程方案云文档" /></div>
        <div class="field"><label>材料分类</label><select id="addLinkCat-${project.id}">${catOptions}</select></div>
        <div class="field span-2"><label>链接</label><input id="addLinkUrl-${project.id}" placeholder="https://" /></div>
        <div class="field span-2"><label>备注 / 存放位置说明（可选）</label><input id="addLinkNote-${project.id}" placeholder="可选说明" /></div>
      </div>
      <div class="ledger-section-actions">
        <button class="btn tiny primary" type="button" data-add-ledger-link="${project.id}">保存链接</button>
        <button class="btn tiny ghost" type="button" data-toggle-add-link="${project.id}">取消</button>
      </div>
    </div>
    <div class="ledger-file-list" style="margin-bottom:10px;">${fileRows}</div>
    <div class="ledger-link-list">${linkRows}</div>
  `;
}

function renderNotesSection(project) {
  const entry = ensureProjectLedger(project.id);
  const updated = entry.notesUpdatedAt ? `最近保存 ${escapeHtml(formatShortStamp(entry.notesUpdatedAt))}` : "尚未保存项目笔记";
  return `
    <div class="ledger-section-actions">
      <button class="btn tiny" type="button" data-toggle-notes-preview="${project.id}">${ui.ledgerNotesPreview ? "返回编辑" : "Markdown 预览"}</button>
      <button class="btn tiny" type="button" data-insert-review-tpl="${project.id}">插入复盘模板</button>
      <button class="btn tiny primary" type="button" data-save-ledger-notes="${project.id}">保存笔记</button>
      <span class="ledger-item-meta" id="ledgerNotesStatus-${project.id}">${updated}</span>
    </div>
    <div class="ledger-notes-box" ${ui.ledgerNotesPreview ? "hidden" : ""}>
      <textarea id="ledgerNotes-${project.id}" placeholder="支持 Markdown：项目目标、推进要点、关键对接人、材料存放路径、经验与避坑…">${escapeHtml(entry.notes || "")}</textarea>
    </div>
    ${ui.ledgerNotesPreview ? `<div class="ledger-notes-preview md-body">${renderMarkdown(entry.notes || "", "暂无项目笔记。")}</div>` : ""}
  `;
}

export function renderLedgerDetail() {
  const detail = $("ledgerDetail");
  if (!detail) return;
  const all = allProjects();
  const project = all.find((p) => p.id === ui.selectedLedgerProjectId) || null;
  if (!project) {
    detail.innerHTML = `<div class="ledger-detail-empty">从左侧选择一个项目，查看其子任务进度、材料文件、过程记录与复盘笔记。</div>`;
    return;
  }
  ensureProjectLedger(project.id);
  const archived = isArchived(project);
  const st = projectDisplayStatus(project);
  const subs = projectSubtasks(project);
  const stats = countSubtaskTree(subs);
  const assignedIds = projectTagIds(project);
  const assignedTags = resolveLedgerTags(assignedIds);
  const availableTags = sortLedgerTags(ensureLedgerTagsArray()).filter((t) => !assignedIds.includes(t.id));
  const wikiPage = project.wikiId ? wikiPageById(project.wikiId) : null;
  const related = blockersFor({ projectId: project.id });

  const blockersHtml = related.length
    ? `<div class="ledger-blocker-list">${related.map((b) => {
        const open = isBlockerOpen(b);
        const res = b.resolution;
        return `
          <div class="blocker-archive-row">
            <h4>${escapeHtml(b.title || "未命名堵点")} <span class="status ${open ? "pause" : "done"}">${open ? "未解决" : "已解决"}</span></h4>
            ${b.description ? `<div class="blocker-item-meta">${escapeHtml(b.description)}</div>` : ""}
            <div class="blocker-item-meta">创建于 ${escapeHtml(formatShortStamp(b.createdAt) || "—")}${b.resolvedAt ? ` · 解决于 ${escapeHtml(formatShortStamp(b.resolvedAt))}` : ""}</div>
            ${res ? `<div class="blocker-item-meta">解决说明：${escapeHtml(res.note || "—")}${res.result ? ` · 备注：${escapeHtml(res.result)}` : ""}</div>` : ""}
            ${open ? `<div class="blocker-item-actions" style="margin-top:6px;"><button class="btn tiny primary" type="button" data-resolve-blocker="${b.id}">填写解决记录</button></div>` : ""}
          </div>
        `;
      }).join("")}</div>`
    : `<p class="ledger-placeholder">暂无关联堵点记录。</p>`;

  const subtasksSectionHtml = !archived
    ? renderSubtaskPanel(project)
    : (subs.length ? `<div class="snapshot-tree">${renderSubtaskSnapshot(subs)}</div>` : `<p class="ledger-placeholder">该项目未拆分子任务。</p>`);

  detail.innerHTML = `
    <div class="ledger-detail-head">
      <div>
        <h3>${escapeHtml(renderWorkPlain(project.name, project))}</h3>
        <div class="wiki-meta-row" style="margin-top:6px;">
          <span class="status ${st.cls}">${escapeHtml(st.label)}</span>
          <span>进度 ${escapeHtml(String(project.progress ?? 0))}%</span>
          ${archived && project.archivedAt ? `<span>· 归档于 ${escapeHtml(formatShortStamp(project.archivedAt))}</span>` : ""}
          ${wikiPage ? `<button type="button" class="wiki-link-pill" data-open-linked-wiki="${wikiPage.id}">📖 参考流程：${escapeHtml(wikiPage.title)}</button>` : ""}
        </div>
      </div>
      <div class="ledger-detail-actions">
        ${!archived ? `<button class="btn tiny" type="button" data-add-project-blocker="${project.id}">+ 堵点</button>` : ""}
        ${!archived && project.status === "已完成" ? `<button class="btn tiny primary" type="button" data-archive-project="${project.id}">归档项目</button>` : ""}
        ${archived ? `<button class="btn tiny" type="button" data-unarchive-project="${project.id}">恢复进行中</button>` : ""}
        <button class="btn tiny" type="button" data-extract-to-wiki="${project.id}">提炼为 Wiki</button>
        <button class="btn tiny" type="button" data-edit-project="${project.id}">编辑</button>
        <button class="btn tiny danger" type="button" data-del-project="${project.id}">删除</button>
      </div>
    </div>
    ${project.summary ? `<div class="ledger-summary-box"><strong>结项摘要：</strong>${escapeHtml(project.summary)}</div>` : ""}

    <section class="ledger-section">
      <h4>基础信息与分类</h4>
      <dl class="ledger-kv">
        <dt>起止日期</dt><dd>${escapeHtml(project.start || "—")} 至 ${escapeHtml(project.end || "—")}</dd>
        <dt>子任务进度</dt><dd>${stats.total ? `${stats.done}/${stats.total} 已完成（${project.progress}%）` : `手动进度 ${project.progress ?? 0}%`}</dd>
        <dt>项目分类</dt>
        <dd>
          <div class="ledger-tag-editor">
            <div class="ledger-tag-chips">${renderTagChipsHtml(assignedTags, { empty: "未分类", removableProjectId: project.id })}</div>
            <div class="ledger-tag-picker">
              ${availableTags.length
                ? availableTags.map((t) => `<button type="button" class="ledger-tag-pick" data-add-project-tag="${project.id}" data-tag-id="${t.id}">+ ${escapeHtml(t.name)}</button>`).join("")
                : `<span class="ledger-item-meta">${ensureLedgerTagsArray().length ? "已添加全部分类" : "可点「管理分类」创建或载入推荐分类"}</span>`}
            </div>
          </div>
        </dd>
      </dl>
    </section>

    <section class="ledger-section">
      <h4>${archived ? "子任务完成快照" : "子任务推进清单"}</h4>
      ${subtasksSectionHtml}
    </section>

    <section class="ledger-section" id="ledgerFilesSection">
      <h4>项目材料库（文件与外链）</h4>
      ${renderFilesSection(project)}
    </section>

    <section class="ledger-section">
      <h4>关联堵点与解决记录</h4>
      ${blockersHtml}
    </section>

    <section class="ledger-section" id="ledgerWorkSection">
      <h4>过程工作记录</h4>
      ${renderWorkRecordsSection(project)}
    </section>

    <section class="ledger-section" id="ledgerNotesSection">
      <h4>项目与复盘笔记</h4>
      ${renderNotesSection(project)}
    </section>
  `;
  queueAutoWorkSync(project);
}

function renderLedgerTagsManager() {
  const list = $("ledgerTagsManageList");
  if (!list) return;
  const tags = sortLedgerTags(ensureLedgerTagsArray());
  list.innerHTML = tags.length ? tags.map((t) => `
    <div class="tag-manage-row">
      <input value="${escapeHtml(t.name || "")}" data-tag-name-input="${t.id}" maxlength="24" />
      <div class="tag-manage-actions">
        <button class="btn tiny" type="button" data-rename-ledger-tag="${t.id}">保存</button>
        <button class="btn tiny danger" type="button" data-delete-ledger-tag="${t.id}">删除</button>
      </div>
    </div>
  `).join("") : `<div class="list-empty" style="margin:0;">还没有项目分类，可手动添加或点下方「载入推荐分类」。</div>`;
}

export function seedRecommendedProjectTags() {
  const tags = ensureLedgerTagsArray();
  const names = new Set(tags.map((t) => t.name));
  const stamp = nowStamp();
  let added = 0;
  for (const name of RECOMMENDED_PROJECT_TAGS) {
    if (names.has(name)) continue;
    tags.push({ id: newId("lt"), name, createdAt: stamp, updatedAt: stamp });
    added++;
  }
  if (added) {
    saveStore();
    requestRender();
    showToast(`已载入 ${added} 个推荐项目分类`);
  }
}

// Monthly Records Modal
let recordsReq = 0;
let lastLoadedRecordMd = "";
export async function loadMonthlyRecord(ym) {
  const body = $("recordsBody");
  const title = $("recordsMonthTitle");
  const summary = $("recordsSummary");
  if (title) title.textContent = formatRecordMonth(ym);
  if (summary) summary.textContent = `${formatRecordMonth(ym)} · 整月汇总文档（records/${ym}.md）`;
  if (!body) return;
  const req = ++recordsReq;
  lastLoadedRecordMd = "";
  body.innerHTML = `<div class="records-empty">正在加载 ${escapeHtml(formatRecordMonth(ym))} 的工作记录…</div>`;
  try {
    const res = await fetch(`records/${ym}.md?t=${Date.now()}`, { cache: "no-store" });
    if (req !== recordsReq) return;
    if (!res.ok) { body.innerHTML = `<div class="records-empty">这个月还没有工作记录。</div>`; return; }
    const md = await res.text();
    if (req !== recordsReq) return;
    lastLoadedRecordMd = md;
    body.innerHTML = renderMarkdown(md, "这份月度记录还没有正文。");
  } catch {
    if (req !== recordsReq) return;
    body.innerHTML = `<div class="records-empty">这个月还没有工作记录。</div>`;
  }
}

export function openRecordsDialog() {
  loadMonthlyRecord(ui.recordsMonth);
  $("recordsDialog")?.showModal();
}

export function renderLedger() {
  renderPmDashboard();
  renderLedgerList();
  renderLedgerDetail();
  if ($("ledgerTagsDialog")?.open) renderLedgerTagsManager();
}

// File upload helper
let pendingReplaceFile = null;
async function uploadLedgerBinary({ projectId, file, replaceFileId }) {
  if (!file) return;
  const setStatus = (txt) => { const el = $(`ledgerFileStatus-${projectId}`); if (el) el.textContent = txt || ""; };
  if (!getToken()) { setStatus("请先在「云端设置」填写 GitHub 令牌后再上传。"); openSyncSettings(); return; }
  if (file.size > 20 * 1024 * 1024) { setStatus(`文件过大（${formatFileSize(file.size)}），请控制在 20MB 以内。`); return; }
  setStatus("正在上传…");
  try {
    const buf = new Uint8Array(await file.arrayBuffer());
    const contentBase64 = bytesToBase64(buf);
    const entry = ensureProjectLedger(projectId);
    const stamp = nowStamp();
    const target = replaceFileId ? (entry.files || []).find((f) => f.id === replaceFileId) : null;
    const displayName = safeUploadFileName(target?.name || file.name);
    const unique = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}-${safeUploadFileName(file.name)}`;
    const path = target?.path || `docs/workbench/files/${projectId}/${unique}`;
    const saved = await putRepoFile({ path, contentBase64, message: `workbench file ${replaceFileId ? "replace" : "upload"} ${displayName}`, sha: target?.sha || undefined });
    const sha = saved.content?.sha || saved.sha || "";
    const category = $(`uploadFileCat-${projectId}`)?.value || "其他";
    if (target) {
      target.name = displayName; target.path = path; target.sha = sha; target.size = file.size; target.updatedAt = stamp;
    } else {
      entry.files.push({ id: newId("lf"), name: displayName, category, path, sha, size: file.size, note: "", createdAt: stamp, updatedAt: stamp });
    }
    saveProjectLedger(projectId);
    renderLedger();
    showToast("文件上传成功");
  } catch (err) {
    if (err?.code === "auth") setSyncStatus("auth");
    setStatus(`上传失败：${err?.message || "未知错误"}`);
  }
}

export function bindLedgerEvents() {
  $("pmAddProjectBtn")?.addEventListener("click", () => openProjectDialog(null));
  $("ledgerSearch")?.addEventListener("input", (e) => { ui.ledgerSearchQuery = e.target.value || ""; renderLedger(); });
  $("ledgerYearFilter")?.addEventListener("change", (e) => { ui.ledgerYearFilter = e.target.value || "all"; renderLedger(); });
  $("ledgerSortSelect")?.addEventListener("change", (e) => { ui.ledgerSort = e.target.value || "updatedAt"; renderLedger(); });

  $("openRecordsBtn")?.addEventListener("click", openRecordsDialog);
  $("closeRecordsDialog")?.addEventListener("click", () => $("recordsDialog")?.close());
  $("copyRecordMdBtn")?.addEventListener("click", () => {
    if (lastLoadedRecordMd) copyText(lastLoadedRecordMd, "月度工作记录 Markdown");
    else showToast("当前没有可复制的记录内容");
  });
  $("prevRecordMonth")?.addEventListener("click", () => { ui.recordsMonth = shiftRecordMonth(ui.recordsMonth, -1); loadMonthlyRecord(ui.recordsMonth); });
  $("nextRecordMonth")?.addEventListener("click", () => { ui.recordsMonth = shiftRecordMonth(ui.recordsMonth, 1); loadMonthlyRecord(ui.recordsMonth); });
  $("toCurrentRecordMonth")?.addEventListener("click", () => { ui.recordsMonth = shanghaiTodayIso().slice(0, 7); loadMonthlyRecord(ui.recordsMonth); });

  const openTagsMgr = () => {
    $("ledgerTagsError").textContent = "";
    $("ledgerTagCreateName").value = "";
    renderLedgerTagsManager();
    $("ledgerTagsDialog")?.showModal();
  };
  $("manageLedgerTagsBtn")?.addEventListener("click", openTagsMgr);
  $("pmManageTagsTopBtn")?.addEventListener("click", openTagsMgr);
  $("closeLedgerTagsDialog")?.addEventListener("click", () => $("ledgerTagsDialog")?.close());
  $("seedProjectTagsBtn")?.addEventListener("click", () => {
    seedRecommendedProjectTags();
    renderLedgerTagsManager();
  });
  $("ledgerTagCreateForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const name = ($("ledgerTagCreateName")?.value || "").trim();
    if (!name) { $("ledgerTagsError").textContent = "请填写分类名称。"; return; }
    if (ensureLedgerTagsArray().some((t) => t.name === name)) { $("ledgerTagsError").textContent = "已有同名分类。"; return; }
    const stamp = nowStamp();
    ensureLedgerTagsArray().push({ id: newId("lt"), name, createdAt: stamp, updatedAt: stamp });
    $("ledgerTagCreateName").value = "";
    $("ledgerTagsError").textContent = "";
    saveStore();
    renderLedger();
  });
  $("ledgerTagsManageList")?.addEventListener("click", (e) => {
    const renameBtn = e.target.closest("[data-rename-ledger-tag]");
    const delBtn = e.target.closest("[data-delete-ledger-tag]");
    if (renameBtn) {
      const id = renameBtn.getAttribute("data-rename-ledger-tag");
      const name = ($("ledgerTagsManageList").querySelector(`[data-tag-name-input="${id}"]`)?.value || "").trim();
      if (!name) { $("ledgerTagsError").textContent = "分类名不能为空。"; return; }
      const stamp = nowStamp();
      state.ledgerTags = ensureLedgerTagsArray().map((t) => t.id === id ? { ...t, name, updatedAt: stamp } : t);
      $("ledgerTagsError").textContent = "";
      saveStore();
      renderLedger();
      return;
    }
    if (delBtn) {
      const id = delBtn.getAttribute("data-delete-ledger-tag");
      if (!confirm("确定删除该分类？相关项目将移除此分类标签。")) return;
      state.ledgerTags = ensureLedgerTagsArray().filter((t) => t.id !== id);
      if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
      const stamp = nowStamp();
      state.projects = state.projects.map((p) => Array.isArray(p.tags) && p.tags.includes(id) ? { ...p, tags: p.tags.filter((x) => x !== id), updatedAt: stamp } : p);
      if (ui.ledgerTagFilter === id) ui.ledgerTagFilter = "all";
      saveStore();
      renderLedger();
    }
  });

  document.body.addEventListener("click", (e) => {
    if (e.target.closest("[data-seed-project-tags]")) {
      seedRecommendedProjectTags();
      return;
    }
    const scopeBtn = e.target.closest("[data-pm-scope]");
    if (scopeBtn) {
      ui.ledgerScopeFilter = scopeBtn.getAttribute("data-pm-scope") || "all";
      renderLedger();
      return;
    }
    const tagFilter = e.target.closest("[data-ledger-tag-filter]");
    if (tagFilter) {
      const next = tagFilter.getAttribute("data-ledger-tag-filter") || "all";
      ui.ledgerTagFilter = (ui.ledgerTagFilter === next && next !== "all") ? "all" : next;
      renderLedger();
      return;
    }
    const matCat = e.target.closest("[data-ledger-mat-cat]");
    if (matCat) { ui.ledgerMaterialCat = matCat.getAttribute("data-ledger-mat-cat") || "全部"; renderLedgerDetail(); return; }
    const selLedger = e.target.closest("[data-select-ledger]");
    if (selLedger) {
      const id = selLedger.getAttribute("data-select-ledger");
      if (id && id !== ui.selectedLedgerProjectId) {
        persistLedgerSelection(id);
        ui.ledgerMaterialCat = "全部";
        ui.ledgerNotesPreview = false;
        renderLedger();
      }
      return;
    }
    const addTag = e.target.closest("[data-add-project-tag]");
    if (addTag) {
      const pid = addTag.getAttribute("data-add-project-tag");
      const tid = addTag.getAttribute("data-tag-id");
      const stamp = nowStamp();
      state.projects = state.projects.map((p) => p.id === pid ? { ...p, tags: [...new Set([...projectTagIds(p), tid])], updatedAt: stamp } : p);
      saveStore(); renderLedger(); return;
    }
    const rmTag = e.target.closest("[data-remove-project-tag]");
    if (rmTag) {
      e.preventDefault(); e.stopPropagation();
      const pid = rmTag.getAttribute("data-remove-project-tag");
      const tid = rmTag.getAttribute("data-tag-id");
      const stamp = nowStamp();
      state.projects = state.projects.map((p) => p.id === pid ? { ...p, tags: projectTagIds(p).filter((x) => x !== tid), updatedAt: stamp } : p);
      saveStore(); renderLedger(); return;
    }
    const extractWiki = e.target.closest("[data-extract-to-wiki]");
    if (extractWiki) {
      const pid = extractWiki.getAttribute("data-extract-to-wiki");
      const p = state.projects.find((x) => x.id === pid);
      if (!p) return;
      const entry = ensureProjectLedger(pid);
      const flat = flattenSubtasks(projectSubtasks(p));
      navigateCallback?.("wiki");
      openWikiPageEditor(null, {
        title: `${renderWorkPlain(p.name, p)} 标准流程`,
        scenario: p.summary || `提炼自项目「${renderWorkPlain(p.name, p)}」`,
        steps: flat.map((s) => ({ id: newId("ws"), title: s.label, detail: "", contactIds: [], deliverable: "", systemUrl: "", tip: "" })),
        body: entry.notes || ""
      });
      return;
    }
    const refreshWork = e.target.closest("[data-refresh-work-records]");
    if (refreshWork) {
      const pid = refreshWork.getAttribute("data-refresh-work-records");
      const p = state.projects.find((x) => x.id === pid);
      if (!p) return;
      autoWorkSynced.delete(pid); monthlyMdCache.clear();
      syncAutoWorkRecords(p).then(() => { autoWorkSynced.add(pid); renderLedger(); showToast("已刷新月度摘录"); });
      return;
    }
    const toggleAddWork = e.target.closest("[data-toggle-add-work]");
    if (toggleAddWork) { const f = $(`addWorkForm-${toggleAddWork.getAttribute("data-toggle-add-work")}`); if (f) f.hidden = !f.hidden; return; }
    const addWork = e.target.closest("[data-add-work-record]");
    if (addWork) {
      const pid = addWork.getAttribute("data-add-work-record");
      const date = ($(`addWorkDate-${pid}`)?.value || "").trim();
      const text = ($(`addWorkText-${pid}`)?.value || "").trim();
      if (!date || !text) { showToast("请填写日期和内容"); return; }
      const stamp = nowStamp();
      ensureProjectLedger(pid).workRecords.push({ id: newId("lr"), date, text, source: "manual", manualEdited: true, editedAt: stamp, createdAt: stamp, updatedAt: stamp });
      saveProjectLedger(pid); renderLedger(); return;
    }
    const editWork = e.target.closest("[data-edit-work-record]");
    if (editWork) {
      const rid = editWork.getAttribute("data-record-id");
      const form = document.querySelector(`[data-work-edit-form="${rid}"]`);
      if (form) form.hidden = false;
      return;
    }
    const cancelWork = e.target.closest("[data-cancel-work-edit]");
    if (cancelWork) {
      const form = document.querySelector(`[data-work-edit-form="${cancelWork.getAttribute("data-cancel-work-edit")}"]`);
      if (form) form.hidden = true;
      return;
    }
    const saveWork = e.target.closest("[data-save-work-record]");
    if (saveWork) {
      const pid = saveWork.getAttribute("data-save-work-record");
      const rid = saveWork.getAttribute("data-record-id");
      const text = (document.querySelector(`[data-work-edit-text="${rid}"]`)?.value || "").trim();
      if (!text) return;
      const stamp = nowStamp();
      const entry = ensureProjectLedger(pid);
      entry.workRecords = entry.workRecords.map((r) => r.id === rid ? { ...r, text, manualEdited: true, editedAt: stamp, updatedAt: stamp } : r);
      saveProjectLedger(pid); renderLedgerDetail(); return;
    }
    const delWork = e.target.closest("[data-del-work-record]");
    if (delWork) {
      if (!confirm("确定删除这条工作记录？")) return;
      const pid = delWork.getAttribute("data-del-work-record");
      const rid = delWork.getAttribute("data-record-id");
      const entry = ensureProjectLedger(pid);
      entry.workRecords = entry.workRecords.filter((r) => r.id !== rid);
      if (!state.deletedIds.includes(rid)) state.deletedIds.push(rid);
      saveProjectLedger(pid); renderLedger(); return;
    }
    const togglePreview = e.target.closest("[data-toggle-notes-preview]");
    if (togglePreview) {
      const pid = togglePreview.getAttribute("data-toggle-notes-preview");
      if (!ui.ledgerNotesPreview) {
        const entry = ensureProjectLedger(pid);
        entry.notes = $(`ledgerNotes-${pid}`)?.value ?? entry.notes;
      }
      ui.ledgerNotesPreview = !ui.ledgerNotesPreview;
      renderLedgerDetail();
      return;
    }
    const insertTpl = e.target.closest("[data-insert-review-tpl]");
    if (insertTpl) {
      const pid = insertTpl.getAttribute("data-insert-review-tpl");
      const ta = $(`ledgerNotes-${pid}`);
      if (!ta) return;
      const tpl = "## 项目背景与目标\n-\n\n## 核心交付成果\n-\n\n## 关键对接人\n-\n\n## 经验沉淀与避坑\n-";
      ta.value = ta.value.trim() ? `${ta.value.trim()}\n\n${tpl}` : tpl;
      ta.focus();
      return;
    }
    const saveNotes = e.target.closest("[data-save-ledger-notes]");
    if (saveNotes) {
      const pid = saveNotes.getAttribute("data-save-ledger-notes");
      const entry = ensureProjectLedger(pid);
      const stamp = nowStamp();
      if (!ui.ledgerNotesPreview && $(`ledgerNotes-${pid}`)) entry.notes = $(`ledgerNotes-${pid}`).value;
      entry.notesUpdatedAt = stamp;
      saveProjectLedger(pid);
      const el = $(`ledgerNotesStatus-${pid}`);
      if (el) el.textContent = `已保存 ${formatShortStamp(stamp)}`;
      showToast("已保存项目笔记");
      return;
    }
    const uploadFile = e.target.closest("[data-upload-ledger-file]");
    if (uploadFile) { pendingReplaceFile = null; $(`ledgerFileInput-${uploadFile.getAttribute("data-upload-ledger-file")}`)?.click(); return; }
    const replaceFile = e.target.closest("[data-replace-ledger-file]");
    if (replaceFile) {
      const pid = replaceFile.getAttribute("data-replace-ledger-file");
      pendingReplaceFile = { projectId: pid, fileId: replaceFile.getAttribute("data-file-id") };
      $(`ledgerFileReplaceInput-${pid}`)?.click();
      return;
    }
    const renameFile = e.target.closest("[data-rename-ledger-file]");
    if (renameFile) {
      const pid = renameFile.getAttribute("data-rename-ledger-file");
      const fid = renameFile.getAttribute("data-file-id");
      const file = ensureProjectLedger(pid).files.find((f) => f.id === fid);
      if (!file) return;
      const next = prompt("重命名文件", file.name || "");
      if (!next || !next.trim()) return;
      file.name = safeUploadFileName(next.trim()); file.updatedAt = nowStamp();
      saveProjectLedger(pid); renderLedgerDetail(); return;
    }
    const noteFile = e.target.closest("[data-note-ledger-file]");
    if (noteFile) {
      const pid = noteFile.getAttribute("data-note-ledger-file");
      const fid = noteFile.getAttribute("data-file-id");
      const file = ensureProjectLedger(pid).files.find((f) => f.id === fid);
      if (!file) return;
      const next = prompt("文件备注", file.note || "");
      if (next == null) return;
      file.note = next.trim(); file.updatedAt = nowStamp();
      saveProjectLedger(pid); renderLedgerDetail(); return;
    }
    const delFile = e.target.closest("[data-del-ledger-file]");
    if (delFile) {
      const pid = delFile.getAttribute("data-del-ledger-file");
      const fid = delFile.getAttribute("data-file-id");
      const entry = ensureProjectLedger(pid);
      const file = entry.files.find((f) => f.id === fid);
      if (!file || !confirm(`确定删除文件「${file.name}」？`)) return;
      (async () => {
        try { if (file.path && file.sha && getToken()) await deleteRepoFile({ path: file.path, sha: file.sha, message: `delete file ${file.name}` }); } catch {}
        entry.files = entry.files.filter((f) => f.id !== fid);
        if (!state.deletedIds.includes(fid)) state.deletedIds.push(fid);
        saveProjectLedger(pid); renderLedger();
      })();
      return;
    }
    const toggleAddLink = e.target.closest("[data-toggle-add-link]");
    if (toggleAddLink) { const f = $(`addLinkForm-${toggleAddLink.getAttribute("data-toggle-add-link")}`); if (f) f.hidden = !f.hidden; return; }
    const addLink = e.target.closest("[data-add-ledger-link]");
    if (addLink) {
      const pid = addLink.getAttribute("data-add-ledger-link");
      const title = ($(`addLinkTitle-${pid}`)?.value || "").trim();
      const url = ($(`addLinkUrl-${pid}`)?.value || "").trim();
      const note = ($(`addLinkNote-${pid}`)?.value || "").trim();
      const category = $(`addLinkCat-${pid}`)?.value || "其他";
      if (!title || !/^https?:\/\//i.test(url)) { showToast("请填写标题和以 http:// 或 https:// 开头的链接"); return; }
      const stamp = nowStamp();
      ensureProjectLedger(pid).links.push({ id: newId("ll"), title, category, url, note, createdAt: stamp, updatedAt: stamp });
      saveProjectLedger(pid); renderLedger(); showToast("已添加外部链接"); return;
    }
    const editLink = e.target.closest("[data-edit-ledger-link]");
    if (editLink) {
      const pid = editLink.getAttribute("data-edit-ledger-link");
      const lid = editLink.getAttribute("data-link-id");
      const link = ensureProjectLedger(pid).links.find((l) => l.id === lid);
      if (!link) return;
      const title = prompt("链接标题", link.title || ""); if (title == null) return;
      const url = prompt("链接 URL", link.url || ""); if (url == null) return;
      const note = prompt("备注（可空）", link.note || ""); if (note == null) return;
      if (!title.trim() || !/^https?:\/\//i.test(url.trim())) { showToast("标题或链接格式无效"); return; }
      link.title = title.trim(); link.url = url.trim(); link.note = note.trim(); link.updatedAt = nowStamp();
      saveProjectLedger(pid); renderLedgerDetail(); return;
    }
    const delLink = e.target.closest("[data-del-ledger-link]");
    if (delLink) {
      const pid = delLink.getAttribute("data-del-ledger-link");
      const lid = delLink.getAttribute("data-link-id");
      if (!confirm("确定删除这条外部链接？")) return;
      const entry = ensureProjectLedger(pid);
      entry.links = entry.links.filter((l) => l.id !== lid);
      if (!state.deletedIds.includes(lid)) state.deletedIds.push(lid);
      saveProjectLedger(pid); renderLedger();
    }
  });

  document.body.addEventListener("change", (e) => {
    const uploadInput = e.target.closest("input[id^='ledgerFileInput-']");
    if (uploadInput) {
      const projectId = uploadInput.id.replace("ledgerFileInput-", "");
      const file = uploadInput.files?.[0];
      uploadInput.value = "";
      uploadLedgerBinary({ projectId, file });
      return;
    }
    const replaceInput = e.target.closest("input[id^='ledgerFileReplaceInput-']");
    if (replaceInput) {
      const projectId = replaceInput.id.replace("ledgerFileReplaceInput-", "");
      const file = replaceInput.files?.[0];
      replaceInput.value = "";
      const replaceFileId = pendingReplaceFile?.projectId === projectId ? pendingReplaceFile.fileId : null;
      pendingReplaceFile = null;
      uploadLedgerBinary({ projectId, file, replaceFileId });
    }
  });
}
