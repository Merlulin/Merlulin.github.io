import {
  $, escapeHtml, todayIso, addDays, daysBetween, nowStamp, newId,
  statusClass, renderWorkHtml, renderWorkPlain, fillWorkFields, readWorkFields,
  parseWorkLabel, showToast
} from "../utils.js";
import {
  state, ui, activeProjects, archivedProjects, isArchived,
  projectSubtasks, subtaskChildren, cloneSubtaskList, updateSubtaskInTree,
  removeSubtaskFromTree, findSubtaskInTree, collectSubtaskIds, countSubtaskTree,
  hasSubtasks, syncProjectFromSubtasks, openBlockersFor, ensureLedgerTagsArray,
  ensureWiki, wikiPageById, saveStore, requestRender, removeItem, addTodoQuick
} from "../state.js";
import { renderOpenBlockerHighlights, renderBlockerPanel, beginPendingComplete } from "./blockers.js";

let navigateCallback = null;
export function setProjectsNavigator(fn) {
  navigateCallback = fn;
}

function filteredActiveProjects() {
  let items = activeProjects();
  if (ui.projectStatusFilter && ui.projectStatusFilter !== "all") {
    items = items.filter((p) => p.status === ui.projectStatusFilter);
  }
  if (ui.projectSort === "end") {
    items = items.slice().sort((a, b) => (a.end || "").localeCompare(b.end || ""));
  } else if (ui.projectSort === "progress") {
    items = items.slice().sort((a, b) => (b.progress || 0) - (a.progress || 0));
  } else if (ui.projectSort === "updatedAt") {
    items = items.slice().sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));
  }
  return items;
}

export function renderGantt(projects) {
  const today = todayIso();
  let from = projects.map((p) => p.start).reduce((a, b) => a < b ? a : b);
  let to = projects.map((p) => p.end).reduce((a, b) => a > b ? a : b);
  if (today < from) from = today;
  if (today > to) to = today;
  from = addDays(from, -2);
  to = addDays(to, 3);
  const count = Math.max(daysBetween(from, to) + 1, 1);
  const rowH = 42, headH = 38, width = 1040, labelW = 180, rightPad = 56, plotW = width - labelW - rightPad;
  const height = headH + projects.length * rowH + 8;
  const xFor = (iso) => labelW + (daysBetween(from, iso) / count) * plotW;
  const wFor = (s, e) => (Math.max(daysBetween(s, e) + 1, 1) / count) * plotW;
  const tickEvery = count > 90 ? 14 : 7;
  const rawTicks = [];
  for (let i = 0; i < count; i++) {
    const day = addDays(from, i);
    if (i === 0 || day.endsWith("-01") || i % tickEvery === 0) rawTicks.push(day);
  }
  const todayX = xFor(today);
  const ticks = [];
  let lastTickX = -Infinity;
  for (const day of rawTicks) {
    const x = xFor(day);
    if (x - lastTickX < 52) {
      if (day.endsWith("-01") && ticks.length && !ticks[ticks.length - 1].endsWith("-01")) {
        ticks[ticks.length - 1] = day;
        lastTickX = x;
      }
      continue;
    }
    ticks.push(day);
    lastTickX = x;
  }
  const tickSvg = ticks.map((tick) => {
    const x = xFor(tick);
    const label = `${tick.slice(5, 7)}/${tick.slice(8, 10)}`;
    const nearToday = Math.abs(x - todayX) < 34;
    return `<g>
      <line x1="${x}" x2="${x}" y1="${headH}" y2="${height - 4}" stroke="var(--gantt-grid)" />
      ${nearToday ? "" : `<text x="${x + 2}" y="22" fill="var(--gantt-muted)" font-size="11" font-family="inherit">${label}</text>`}
    </g>`;
  }).join("");

  const rows = projects.map((p, i) => {
    const rowTop = headH + i * rowH;
    const y = rowTop + 11;
    const x = xFor(p.start);
    const barW = Math.max(wFor(p.start, p.end), 16);
    const progressW = barW * ((p.progress || 0) / 100);
    const plainName = renderWorkPlain(p.name, p);
    const short = plainName.length > 12 ? `${escapeHtml(plainName.slice(0, 12))}…` : escapeHtml(plainName);
    const overdue = p.end < today && p.status !== "已完成";
    const barFill = p.status === "已完成" ? "var(--gantt-bar-done)"
      : (p.status === "已暂停" ? "var(--gantt-bar-pause)"
      : (p.status === "未开始" ? "var(--gantt-bar-todo)"
      : (i % 2 === 0 ? "var(--gantt-bar-doing)" : "var(--gantt-bar-doing-2)")));
    const pillX = Math.min(x + barW + 8, width - 44);
    return `<g>
      <line x1="0" x2="${width}" y1="${rowTop}" y2="${rowTop}" stroke="var(--gantt-grid)" />
      <text x="6" y="${y + 14}" fill="var(--gantt-text)" font-size="12.5" font-weight="500" font-family="inherit">${short}</text>
      <g class="gantt-hit" data-gantt-project="${p.id}" tabindex="0" role="button" aria-label="点击管理子任务：${escapeHtml(plainName)}">
        <rect x="${x}" y="${y}" width="${barW}" height="20" rx="8" fill="${barFill}" ${overdue ? 'stroke="var(--rose)" stroke-width="1.5"' : ""} />
        ${progressW > 0 ? `<rect x="${x}" y="${y}" width="${Math.max(progressW, 12)}" height="20" rx="8" fill="var(--gantt-progress)" />` : ""}
        <rect x="${pillX}" y="${y + 1}" width="38" height="18" rx="9" fill="var(--gantt-pill-bg)" />
        <text x="${pillX + 19}" y="${y + 13.5}" text-anchor="middle" fill="var(--gantt-pill-text)" font-size="10.5" font-weight="600">${p.progress}%</text>
      </g>
    </g>`;
  }).join("");

  return `<svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="项目进度甘特图，点击色条可编辑子任务">
    <rect width="${width}" height="${height}" fill="var(--gantt-bg)" rx="10" />
    ${tickSvg}
    ${rows}
    <line x1="${todayX}" x2="${todayX}" y1="${headH - 4}" y2="${height - 4}" stroke="var(--gantt-today)" stroke-width="1.4" stroke-dasharray="3 3" />
    <circle cx="${todayX}" cy="${headH - 5}" r="3.2" fill="var(--gantt-today)" />
    <text x="${todayX}" y="19" text-anchor="middle" fill="var(--gantt-today)" font-size="11" font-weight="600">今天</text>
  </svg>`;
}

function subtaskSummary(p) {
  const subs = projectSubtasks(p);
  if (!subs.length) return "子任务";
  const { total, done } = countSubtaskTree(subs);
  return `子任务 ${done}/${total}`;
}

export function renderSubtaskNode(p, node, level) {
  const children = subtaskChildren(node);
  const canAddChild = level < 3;
  return `
    <div class="subtask-node" data-subtask-node="${node.id}" data-level="${level}">
      <div class="subtask-row ${node.done ? "done" : ""}">
        <button class="check ${node.done ? "on" : ""}" data-toggle-subtask="${p.id}" data-subtask-id="${node.id}" type="button" aria-label="标记子任务完成">${node.done ? "✓" : ""}</button>
        <div class="subtask-text">${escapeHtml(node.text || "")}</div>
        <div class="subtask-row-actions">
          ${!node.done ? `<button class="btn tiny" data-subtask-to-todo="${p.id}" data-subtask-id="${node.id}" type="button" title="加入今日待办并保持勾选联动">+ 待办</button>` : ""}
          ${canAddChild ? `<button class="btn tiny" data-add-child-subtask="${p.id}" data-parent-subtask-id="${node.id}" type="button">子项</button>` : ""}
          <button class="btn tiny" data-edit-subtask="${p.id}" data-subtask-id="${node.id}" type="button">编辑</button>
          <button class="btn tiny danger" data-del-subtask="${p.id}" data-subtask-id="${node.id}" type="button">删除</button>
        </div>
      </div>
      ${children.length ? `<div class="subtask-children">${children.map((child) => renderSubtaskNode(p, child, level + 1)).join("")}</div>` : ""}
    </div>
  `;
}

export function renderSubtaskPanel(p) {
  const subs = projectSubtasks(p);
  const { total, done: doneCount } = countSubtaskTree(subs);
  const rows = subs.length
    ? subs.map((s) => renderSubtaskNode(p, s, 1)).join("")
    : `<div class="list-empty" style="margin:0;padding:10px;font-size:12px;">还没有子任务，可在下方逐条添加。</div>`;
  return `
    <div class="subtask-panel">
      <div class="subtask-head">
        <span>子任务</span>
        <span>${total ? `${doneCount}/${total} 已完成` : "可拆成几步做"}</span>
      </div>
      <div class="subtask-list">${rows}</div>
      <form class="composer" data-add-subtask="${p.id}">
        <input name="subtaskText" placeholder="添加一条子任务，按回车保存" autocomplete="off" />
        <button class="btn tiny primary" type="submit">添加</button>
      </form>
    </div>
  `;
}

function renderProjectCard(p) {
  const expanded = ui.expandedProjectIds.has(p.id);
  const today = todayIso();
  const overdue = p.end && p.end < today && p.status !== "已完成";
  const remain = p.end && !overdue && p.status !== "已完成" ? daysBetween(today, p.end) : null;
  const wikiPage = p.wikiId ? wikiPageById(p.wikiId) : null;
  return `
    <div class="project-card ${expanded ? "expanded" : ""} ${overdue ? "overdue" : ""}" data-project-card="${p.id}">
      <div class="project-row" data-toggle-project-fold="${p.id}" role="button" tabindex="0" aria-expanded="${expanded ? "true" : "false"}">
        <div>
          ${renderWorkHtml(p.name, p, { allowEmptyDetail: true })}
          <div class="meta">
            <span>${p.start} 至 ${p.end} · 进度 ${p.progress}%</span>
            ${overdue ? `<span class="meta-overdue">已逾期 ${daysBetween(p.end, today)} 天</span>` : ""}
            ${remain !== null && remain <= 3 ? `<span class="meta-soon">${remain === 0 ? "今天截止" : `还剩 ${remain} 天`}</span>` : ""}
            ${wikiPage ? `<button type="button" class="wiki-link-pill" data-no-fold data-open-linked-wiki="${wikiPage.id}">📖 ${escapeHtml(wikiPage.title)}</button>` : ""}
          </div>
        </div>
        <div class="project-row-actions">
          <span class="project-fold-hint">${escapeHtml(subtaskSummary(p))}</span>
          <span class="project-fold-chevron" aria-hidden="true">›</span>
          <span class="status ${statusClass(p.status)}">${p.status}</span>
          <span data-no-fold style="display:inline-flex;flex-wrap:wrap;gap:6px;align-items:center;">
            <button class="btn tiny" data-open-pm-project="${p.id}" type="button" title="在项目管理中查看完整档案与材料">档案 ↗</button>
            <button class="btn tiny" data-add-project-blocker="${p.id}" type="button">堵点</button>
            ${p.status === "已完成" ? `<button class="btn tiny primary" data-archive-project="${p.id}" type="button">归档</button>` : ""}
            <button class="btn tiny" data-edit-project="${p.id}" type="button">编辑</button>
          </span>
        </div>
      </div>
      ${renderOpenBlockerHighlights({ projectId: p.id }, { allowDelete: true })}
      ${expanded ? `${renderSubtaskPanel(p)}${renderBlockerPanel(p.id)}` : ""}
    </div>
  `;
}

export function renderProjects() {
  const list = $("projectList");
  const wrap = $("ganttWrap");
  if (!list || !wrap) return;
  const allActive = activeProjects();
  const items = filteredActiveProjects();
  const archived = archivedProjects();

  document.querySelectorAll("[data-proj-filter]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-proj-filter") === ui.projectStatusFilter);
  });
  if ($("projectSortSelect")) $("projectSortSelect").value = ui.projectSort;

  $("projectSummary").textContent = allActive.length
    ? `在办 ${allActive.length} 个项目${archived.length ? ` · 已归档 ${archived.length} 个` : ""} · 点击甘特色条管理子任务`
    : (archived.length ? `没有在办项目 · 已归档 ${archived.length} 个` : "还没有项目，点击右上角添加");

  if (!items.length) {
    wrap.innerHTML = "";
    list.innerHTML = `<div class="list-empty">${allActive.length ? "当前筛选条件下没有项目。" : (archived.length ? "当前项目都已归档，可在「工作归档」中查阅或恢复。" : "还没有项目，点击右上角「添加项目」或从工作 Wiki 套用流程。")}</div>`;
  } else {
    wrap.innerHTML = renderGantt(items);
    list.innerHTML = items.map(renderProjectCard).join("");
  }
}

export function fillSubtaskDialog(projectId) {
  const dialog = $("subtaskDialog");
  const p = state.projects.find((x) => x.id === projectId);
  if (!dialog || !p) return false;
  const subs = projectSubtasks(p);
  const { total, done: doneCount } = countSubtaskTree(subs);
  $("subtaskDialogTitle").textContent = renderWorkPlain(p.name, p);
  $("subtaskDialogMeta").textContent = `${p.start} 至 ${p.end} · 进度 ${p.progress}% · ${p.status}`
    + (total ? ` · 子任务 ${doneCount}/${total}` : " · 还没有子任务");
  $("subtaskDialogBody").innerHTML = renderSubtaskPanel(p);
  return true;
}

export function openSubtaskDialog(projectId) {
  if (!fillSubtaskDialog(projectId)) return;
  ui.subtaskDialogProjectId = projectId;
  $("subtaskDialog")?.showModal();
  focusSubtaskComposer(projectId);
}

export function closeSubtaskDialog() {
  ui.subtaskDialogProjectId = null;
  const dialog = $("subtaskDialog");
  if (dialog?.open) dialog.close();
}

function focusSubtaskComposer(projectId) {
  const dialog = $("subtaskDialog");
  const root = dialog?.open ? dialog : document;
  const input = root.querySelector(`[data-add-subtask="${projectId}"] input`);
  if (input) { input.focus(); input.select?.(); }
}

function setProjectProgressLocked(locked, project) {
  $("pProgress").disabled = !!locked;
  $("pStatus").disabled = !!locked;
  $("pProgressField").classList.toggle("locked", !!locked);
  $("pStatusField").classList.toggle("locked", !!locked);
  $("pProgressHint").hidden = !locked;
  $("pStatusHint").hidden = !locked;
  if (locked && project) {
    $("pProgress").value = String(project.progress);
    $("pStatus").value = project.status;
  }
}

function fillProjectWikiOptions(selectedId = "") {
  const sel = $("pWikiId");
  if (!sel) return;
  const pages = ensureWiki().pages;
  sel.innerHTML = [`<option value="">不关联流程模板</option>`].concat(
    pages.map((w) => `<option value="${w.id}"${w.id === selectedId ? " selected" : ""}>${escapeHtml(w.title)}${(w.steps || []).length ? `（${w.steps.length} 步）` : ""}</option>`)
  ).join("");
}

function fillProjectTagChoices(selectedIds = []) {
  const box = $("pTagChoices");
  if (!box) return;
  const tags = ensureLedgerTagsArray();
  const sel = new Set(Array.isArray(selectedIds) ? selectedIds : []);
  box.innerHTML = tags.length
    ? tags.map((t) => `
      <label class="filter-chip" style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
        <input type="checkbox" value="${t.id}"${sel.has(t.id) ? " checked" : ""} style="width:auto;" />
        <span>${escapeHtml(t.name)}</span>
      </label>
    `).join("")
    : `<span class="hint" style="margin:0;">暂无分类标签，可在「项目管理 → 管理分类」中创建或一键载入推荐分类。</span>`;
}

export function openProjectDialog(project = null, wikiTemplate = null) {
  ui.editingProjectId = project ? project.id : null;
  $("projectDialogTitle").textContent = project ? "编辑项目" : (wikiTemplate ? "按流程模板新建项目" : "添加项目");
  fillProjectWikiOptions(project?.wikiId || wikiTemplate?.id || "");
  fillProjectTagChoices(project?.tags || []);
  $("pWikiImportStepsField").hidden = !!project;
  $("pWikiImportSteps").checked = !!wikiTemplate;

  if (wikiTemplate && !project) {
    $("pWorkTitle").value = wikiTemplate.title.slice(0, 18);
    $("pDetail").value = "";
    $("pStart").value = todayIso();
    $("pEnd").value = addDays(todayIso(), 7);
    $("pProgress").value = "0";
    $("pStatus").value = "进行中";
  } else {
    fillWorkFields("pWorkTitle", "pDetail", project ? project.name : "", project || null);
    $("pStart").value = project ? project.start : todayIso();
    $("pEnd").value = project ? project.end : addDays(todayIso(), 7);
    $("pProgress").value = String(project ? project.progress : 0);
    $("pStatus").value = project ? project.status : "进行中";
  }
  $("projectError").textContent = "";
  setProjectProgressLocked(project ? hasSubtasks(project) : false, project);
  $("projectDialog")?.showModal();
  setTimeout(() => (wikiTemplate ? $("pDetail") : $("pWorkTitle"))?.focus(), 0);
}

export function updateProjectById(id, updater) {
  let touched = null;
  state.projects = state.projects.map((p) => {
    if (p.id !== id) return p;
    touched = syncProjectFromSubtasks(updater({ ...p, subtasks: cloneSubtaskList(projectSubtasks(p)) }));
    return touched;
  });
  if (!touched) return null;
  saveStore(touched);
  requestRender();
  return touched;
}

export function setProjectArchived(id, archived, extra = {}) {
  let touched = null;
  const stamp = nowStamp();
  state.projects = state.projects.map((p) => {
    if (p.id !== id) return p;
    touched = { ...p, archived: !!archived, updatedAt: stamp, archivedAt: stamp };
    if (extra.summary != null) {
      if (extra.summary.trim()) touched.summary = extra.summary.trim();
      else delete touched.summary;
    }
    if (Array.isArray(extra.tags)) touched.tags = extra.tags;
    return touched;
  });
  if (!touched) return;
  state.updatedAt = stamp;
  if (archived) {
    ui.selectedLedgerProjectId = id;
    try { localStorage.setItem("workbench.ledgerProjectId", id); } catch {}
  } else if (ui.selectedLedgerProjectId === id) {
    ui.selectedLedgerProjectId = null;
  }
  saveStore(touched, { keepStamp: true });
  requestRender();
  if (archived) {
    showToast(`已归档「${renderWorkPlain(touched.name, touched)}」`, {
      actionLabel: "去台账补材料",
      onAction: () => navigateCallback?.("ledger", id)
    });
  } else {
    showToast("已恢复到进行中项目");
  }
}

function openArchiveDialog(projectId) {
  const p = state.projects.find((x) => x.id === projectId);
  if (!p) return;
  ui.pendingArchiveProjectId = projectId;
  $("archiveDialogTitle").textContent = `归档项目：${renderWorkPlain(p.name, p)}`;
  $("archiveSummaryInput").value = p.summary || "";
  const tags = ensureLedgerTagsArray();
  const current = new Set(Array.isArray(p.tags) ? p.tags : []);
  $("archiveTagChoices").innerHTML = tags.length
    ? tags.map((t) => `
      <label class="filter-chip" style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
        <input type="checkbox" value="${t.id}"${current.has(t.id) ? " checked" : ""} />
        <span>${escapeHtml(t.name)}</span>
      </label>
    `).join("")
    : `<span class="hint" style="margin:0;">暂无台账标签，归档后可在「工作归档」中创建并分类。</span>`;
  $("archiveDialog")?.showModal();
}

export function bindProjectEvents() {
  $("addProjectBtn")?.addEventListener("click", () => openProjectDialog(null));
  $("goProjectManagerBtn")?.addEventListener("click", () => navigateCallback?.("ledger"));
  $("cancelProject")?.addEventListener("click", () => $("projectDialog")?.close());
  $("pWikiId")?.addEventListener("change", (e) => {
    if (!ui.editingProjectId) {
      $("pWikiImportSteps").checked = !!e.target.value;
    }
  });

  $("projectSortSelect")?.addEventListener("change", (e) => {
    ui.projectSort = e.target.value || "start";
    renderProjects();
  });

  $("projectForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const work = readWorkFields("pWorkTitle", "pDetail", "projectError", "请填写工作标题或具体内容。");
    if (!work) return;
    const start = $("pStart").value;
    const end = $("pEnd").value;
    const prev = ui.editingProjectId ? state.projects.find((p) => p.id === ui.editingProjectId) : null;
    const locked = prev ? hasSubtasks(prev) : false;
    const progress = Number($("pProgress").value);
    if (!start || !end) { $("projectError").textContent = "请填写开始和结束日期。"; return; }
    if (end < start) { $("projectError").textContent = "结束日期不能早于开始日期。"; return; }
    if (!locked && (!Number.isFinite(progress) || progress < 0 || progress > 100)) {
      $("projectError").textContent = "进度请填写 0 到 100。";
      return;
    }
    const requestedStatus = locked ? prev.status : $("pStatus").value;
    const wikiId = $("pWikiId")?.value || "";
    const stamp = nowStamp();
    let next = {
      id: ui.editingProjectId || newId("p"),
      name: work.text,
      workTitle: work.workTitle || undefined,
      detail: work.detail || undefined,
      start,
      end,
      progress: locked ? prev.progress : Math.round(progress),
      status: requestedStatus
    };
    if (!next.workTitle) delete next.workTitle;
    if (!next.detail) delete next.detail;
    if (wikiId) next.wikiId = wikiId;
    if (prev?.archived != null) next.archived = prev.archived;
    if (prev?.archivedAt) next.archivedAt = prev.archivedAt;
    if (prev?.summary) next.summary = prev.summary;
    const tagInputs = document.querySelectorAll("#pTagChoices input[type='checkbox']");
    if (tagInputs.length) {
      next.tags = [...tagInputs].filter((i) => i.checked).map((i) => i.value);
    } else if (Array.isArray(prev?.tags)) {
      next.tags = prev.tags.slice();
    }
    if (Array.isArray(prev?.subtasks)) next.subtasks = cloneSubtaskList(prev.subtasks);

    // Import Wiki SOP steps as initial subtasks when creating a new project
    if (!prev && wikiId && $("pWikiImportSteps")?.checked) {
      const page = wikiPageById(wikiId);
      if (page && Array.isArray(page.steps) && page.steps.length) {
        next.subtasks = page.steps.map((s) => ({
          id: newId("s"),
          text: s.title || s.detail,
          done: false,
          updatedAt: stamp
        }));
      }
    }

    const completing = requestedStatus === "已完成" && (!prev || prev.status !== "已完成");
    const openBlockers = completing && next.id ? openBlockersFor({ projectId: next.id }) : [];
    if (completing && openBlockers.length) {
      next.status = prev?.status && prev.status !== "已完成" ? prev.status : "进行中";
      next = syncProjectFromSubtasks(next);
      if (ui.editingProjectId) state.projects = state.projects.map((p) => p.id === ui.editingProjectId ? next : p);
      else state.projects.push(next);
      saveStore(next);
      $("projectDialog").close();
      requestRender();
      beginPendingComplete({ kind: "project-status", id: next.id, draft: { ...next, status: "已完成" } });
      return;
    }
    next = syncProjectFromSubtasks(next, completing ? { forceComplete: true } : {});
    if (completing) next.status = "已完成";
    if (ui.editingProjectId) state.projects = state.projects.map((p) => p.id === ui.editingProjectId ? next : p);
    else state.projects.push(next);
    saveStore(next);
    $("projectDialog").close();
    if (!prev && next.subtasks?.length) ui.expandedProjectIds.add(next.id);
    requestRender();
    showToast(prev ? "已更新项目" : (next.subtasks?.length ? `已按流程创建项目并生成 ${next.subtasks.length} 条子任务` : "已添加项目"));
  });

  $("cancelArchiveDialog")?.addEventListener("click", () => $("archiveDialog")?.close());
  $("archiveForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const id = ui.pendingArchiveProjectId;
    if (!id) return;
    const summary = $("archiveSummaryInput")?.value || "";
    const tags = [...document.querySelectorAll("#archiveTagChoices input:checked")].map((i) => i.value);
    ui.pendingArchiveProjectId = null;
    $("archiveDialog")?.close();
    setProjectArchived(id, true, { summary, tags });
  });

  $("closeSubtaskDialog")?.addEventListener("click", closeSubtaskDialog);
  $("subtaskDialog")?.addEventListener("close", () => { ui.subtaskDialogProjectId = null; });

  // Gantt click & hover tooltip
  const tooltip = $("ganttTooltip");
  $("ganttWrap")?.addEventListener("click", (e) => {
    const hit = e.target.closest("[data-gantt-project]");
    if (hit) openSubtaskDialog(hit.getAttribute("data-gantt-project"));
  });
  $("ganttWrap")?.addEventListener("pointermove", (e) => {
    if (!tooltip) return;
    const hit = e.target.closest("[data-gantt-project]");
    if (!hit) { tooltip.classList.remove("show"); return; }
    const p = state.projects.find((x) => x.id === hit.getAttribute("data-gantt-project"));
    if (!p) return;
    const stats = countSubtaskTree(projectSubtasks(p));
    const ob = openBlockersFor({ projectId: p.id }).length;
    tooltip.innerHTML = `
      <strong>${escapeHtml(renderWorkPlain(p.name, p))}</strong>
      <div>${p.start} 至 ${p.end} · ${p.status} (${p.progress}%)</div>
      ${stats.total ? `<div>子任务：${stats.done}/${stats.total} 已完成</div>` : ""}
      ${ob ? `<div style="color:var(--amber);font-weight:600;">未解决堵点：${ob} 个</div>` : ""}
    `;
    tooltip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 295)}px`;
    tooltip.style.top = `${Math.max(10, e.clientY - 12)}px`;
    tooltip.classList.add("show");
  });
  $("ganttWrap")?.addEventListener("pointerleave", () => tooltip?.classList.remove("show"));

  document.body.addEventListener("submit", (e) => {
    const form = e.target.closest("[data-add-subtask]");
    if (!form) return;
    e.preventDefault();
    const projectId = form.getAttribute("data-add-subtask");
    const parentId = form.getAttribute("data-parent-subtask-id") || "";
    const input = form.querySelector("input");
    const text = (input?.value || "").trim();
    if (!text) return;
    const stamp = nowStamp();
    const child = { id: newId("s"), text, done: false, updatedAt: stamp };
    updateProjectById(projectId, (p) => {
      if (!parentId) {
        const subtasks = projectSubtasks(p);
        subtasks.push(child);
        return { ...p, subtasks };
      }
      return {
        ...p,
        subtasks: updateSubtaskInTree(projectSubtasks(p), parentId, (parent) => {
          const children = subtaskChildren(parent);
          children.push(child);
          return { ...parent, children, updatedAt: stamp };
        })
      };
    });
    if (input) input.value = "";
    focusSubtaskComposer(projectId);
  });

  document.body.addEventListener("click", (e) => {
    const pf = e.target.closest("[data-proj-filter]");
    if (pf) {
      ui.projectStatusFilter = pf.getAttribute("data-proj-filter") || "all";
      renderProjects();
      return;
    }
    const openWiki = e.target.closest("[data-open-linked-wiki]");
    if (openWiki) {
      e.stopPropagation();
      navigateCallback?.("wiki", openWiki.getAttribute("data-open-linked-wiki"));
      return;
    }
    const openPm = e.target.closest("[data-open-pm-project]");
    if (openPm) {
      e.stopPropagation();
      navigateCallback?.("ledger", openPm.getAttribute("data-open-pm-project"));
      return;
    }
    const editP = e.target.closest("[data-edit-project]");
    if (editP) {
      const p = state.projects.find((x) => x.id === editP.getAttribute("data-edit-project"));
      if (p) openProjectDialog(p);
      return;
    }
    const delP = e.target.closest("[data-del-project]");
    if (delP) {
      if (confirm("确定删除这个项目？")) removeItem("projects", delP.getAttribute("data-del-project"));
      return;
    }
    const archiveP = e.target.closest("[data-archive-project]");
    if (archiveP) {
      const id = archiveP.getAttribute("data-archive-project");
      const p = state.projects.find((x) => x.id === id);
      if (p && p.status === "已完成" && !isArchived(p)) openArchiveDialog(id);
      return;
    }
    const unarchiveP = e.target.closest("[data-unarchive-project]");
    if (unarchiveP) {
      setProjectArchived(unarchiveP.getAttribute("data-unarchive-project"), false);
      return;
    }
    const foldRow = e.target.closest("[data-toggle-project-fold]");
    if (foldRow && !e.target.closest("button, a, input, select, textarea, label, [data-no-fold]")) {
      const id = foldRow.getAttribute("data-toggle-project-fold");
      if (ui.expandedProjectIds.has(id)) ui.expandedProjectIds.delete(id);
      else ui.expandedProjectIds.add(id);
      renderProjects();
      return;
    }
    const subToTodo = e.target.closest("[data-subtask-to-todo]");
    if (subToTodo) {
      const projectId = subToTodo.getAttribute("data-subtask-to-todo");
      const subId = subToTodo.getAttribute("data-subtask-id");
      const p = state.projects.find((x) => x.id === projectId);
      const sub = findSubtaskInTree(projectSubtasks(p), subId);
      if (!p || !sub) return;
      const parsed = parseWorkLabel(p.name, p);
      addTodoQuick({
        date: todayIso(),
        workTitle: parsed.workTitle || parsed.detail.slice(0, 12),
        detail: sub.text,
        projectId: p.id,
        subtaskId: sub.id
      });
      showToast(`已加入今日待办并关联子任务「${sub.text}」`);
      return;
    }
    const addChildS = e.target.closest("[data-add-child-subtask]");
    if (addChildS) {
      const projectId = addChildS.getAttribute("data-add-child-subtask");
      const parentId = addChildS.getAttribute("data-parent-subtask-id");
      const typed = prompt("添加子任务", "");
      if (!typed || !typed.trim()) return;
      const stamp = nowStamp();
      const child = { id: newId("s"), text: typed.trim(), done: false, updatedAt: stamp };
      updateProjectById(projectId, (proj) => ({
        ...proj,
        subtasks: updateSubtaskInTree(projectSubtasks(proj), parentId, (node) => ({
          ...node, children: [...subtaskChildren(node), child], updatedAt: stamp
        }))
      }));
      return;
    }
    const toggleS = e.target.closest("[data-toggle-subtask]");
    if (toggleS) {
      const projectId = toggleS.getAttribute("data-toggle-subtask");
      const subId = toggleS.getAttribute("data-subtask-id");
      const stamp = nowStamp();
      const touched = updateProjectById(projectId, (p) => ({
        ...p,
        subtasks: updateSubtaskInTree(projectSubtasks(p), subId, (node) => ({
          ...node, done: !node.done, updatedAt: stamp
        }))
      }));
      if (touched) {
        const stats = countSubtaskTree(projectSubtasks(touched));
        if (stats.total && stats.done === stats.total && openBlockersFor({ projectId }).length) {
          beginPendingComplete({ kind: "project-subtasks", id: projectId });
        }
      }
      return;
    }
    const editS = e.target.closest("[data-edit-subtask]");
    if (editS) {
      const projectId = editS.getAttribute("data-edit-subtask");
      const subId = editS.getAttribute("data-subtask-id");
      const p = state.projects.find((x) => x.id === projectId);
      const sub = findSubtaskInTree(projectSubtasks(p), subId);
      if (!sub) return;
      const next = prompt("编辑子任务", sub.text || "");
      if (!next || !next.trim()) return;
      const stamp = nowStamp();
      updateProjectById(projectId, (proj) => ({
        ...proj,
        subtasks: updateSubtaskInTree(projectSubtasks(proj), subId, (node) => ({
          ...node, text: next.trim(), updatedAt: stamp
        }))
      }));
      return;
    }
    const delS = e.target.closest("[data-del-subtask]");
    if (delS) {
      if (!confirm("确定删除这条子任务？")) return;
      const projectId = delS.getAttribute("data-del-subtask");
      const subId = delS.getAttribute("data-subtask-id");
      const p = state.projects.find((x) => x.id === projectId);
      const target = findSubtaskInTree(projectSubtasks(p), subId);
      for (const id of collectSubtaskIds(target)) {
        if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
      }
      updateProjectById(projectId, (proj) => ({
        ...proj, subtasks: removeSubtaskFromTree(projectSubtasks(proj), subId).list
      }));
    }
  });
}
