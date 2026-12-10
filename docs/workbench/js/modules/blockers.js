import {
  $, escapeHtml, nowStamp, newId, formatShortStamp,
  toDatetimeLocalValue, fromDatetimeLocalValue, renderWorkPlain
} from "../utils.js";
import {
  state, ui, activeProjects, ensureBlockersArray, isBlockerOpen,
  openBlockersFor, blockersFor, projectLabel, todoLabel,
  syncProjectFromSubtasks, saveStore, requestRender, removeItem,
  projectSubtasks, cloneSubtaskList
} from "../state.js";

export function blockerLinkLabel(b) {
  const parts = [];
  if (b.projectId) parts.push(`项目：${projectLabel(b.projectId)}`);
  if (b.todoId) parts.push(`待办：${todoLabel(b.todoId)}`);
  return parts.join(" · ") || "未关联项目 / 待办";
}

export function renderBlockerHighlight(b, options = {}) {
  if (!isBlockerOpen(b)) return "";
  const actions = [];
  if (options.showResolve !== false) {
    actions.push(`<button class="btn tiny primary" type="button" data-resolve-blocker="${b.id}">填写解决记录</button>`);
  }
  if (options.allowDelete) {
    actions.push(`<button class="btn tiny danger" type="button" data-del-blocker="${b.id}">删除</button>`);
  }
  return `
    <div class="blocker-highlight" data-blocker-id="${b.id}">
      <div class="blocker-highlight-title">堵点 · ${escapeHtml(b.title || "未命名堵点")}</div>
      ${b.description ? `<div class="blocker-highlight-desc">${escapeHtml(b.description)}</div>` : ""}
      ${actions.length ? `<div class="blocker-highlight-actions">${actions.join("")}</div>` : ""}
    </div>
  `;
}

export function renderOpenBlockerHighlights(ref, options = {}) {
  const list = openBlockersFor(ref);
  if (!list.length) return "";
  return `<div class="blocker-highlights">${list.map((b) => renderBlockerHighlight(b, options)).join("")}</div>`;
}

export function renderBlockerItem(b, options = {}) {
  const open = isBlockerOpen(b);
  const res = b.resolution || null;
  const actions = [];
  if (open) {
    actions.push(`<button class="btn tiny primary" type="button" data-resolve-blocker="${b.id}">填写解决记录</button>`);
  }
  if (options.allowDelete && open) {
    actions.push(`<button class="btn tiny danger" type="button" data-del-blocker="${b.id}">删除</button>`);
  }
  return `
    <div class="blocker-item ${open ? "open" : "resolved"}">
      <div class="blocker-item-title">${escapeHtml(b.title || "未命名堵点")} · ${open ? "未解决" : "已解决"}</div>
      ${b.description ? `<div class="blocker-item-meta">${escapeHtml(b.description)}</div>` : ""}
      <div class="blocker-item-meta">${escapeHtml(blockerLinkLabel(b))}</div>
      <div class="blocker-item-meta">创建于 ${escapeHtml(formatShortStamp(b.createdAt) || "—")}${b.resolvedAt ? ` · 解决于 ${escapeHtml(formatShortStamp(b.resolvedAt))}` : ""}</div>
      ${!open && res ? `<div class="blocker-item-meta">解决说明：${escapeHtml(res.note || "—")}${res.result ? ` · 备注：${escapeHtml(res.result)}` : ""}</div>` : ""}
      ${actions.length ? `<div class="blocker-item-actions">${actions.join("")}</div>` : ""}
    </div>
  `;
}

export function renderBlockerPanel(projectId) {
  const resolved = blockersFor({ projectId }).filter((b) => !isBlockerOpen(b));
  if (!resolved.length) return "";
  return `
    <div class="blocker-panel">
      <div class="blocker-panel-head"><span>已解决卡点 · ${resolved.length}</span></div>
      ${resolved.map((b) => renderBlockerItem(b)).join("")}
    </div>
  `;
}

function fillBlockerProjectOptions(selectedId = "") {
  const sel = $("blockerProject");
  if (!sel) return;
  const opts = [`<option value="">不关联项目</option>`].concat(
    activeProjects().map((p) => `<option value="${p.id}"${p.id === selectedId ? " selected" : ""}>${escapeHtml(renderWorkPlain(p.name, p))}</option>`)
  );
  sel.innerHTML = opts.join("");
}

export function openBlockerForm(ctx = {}) {
  ui.blockerFormContext = {
    projectId: ctx.projectId || "",
    todoId: ctx.todoId || "",
    showProjectSelect: !!ctx.showProjectSelect || (!!ctx.todoId && !ctx.projectId)
  };
  $("blockerFormTitle").textContent = "添加堵点";
  const bits = [];
  if (ui.blockerFormContext.todoId) bits.push(`待办：${todoLabel(ui.blockerFormContext.todoId)}`);
  if (ui.blockerFormContext.projectId) bits.push(`项目：${projectLabel(ui.blockerFormContext.projectId)}`);
  $("blockerFormHint").textContent = bits.length
    ? `为「${bits.join(" · ")}」记录当前卡点。`
    : "记录当前卡点，便于跟进与归档。";
  $("blockerTitle").value = "";
  $("blockerDesc").value = "";
  $("blockerFormError").textContent = "";
  $("blockerProjectField").hidden = !ui.blockerFormContext.showProjectSelect;
  fillBlockerProjectOptions(ui.blockerFormContext.projectId || "");
  $("blockerFormDialog")?.showModal();
  setTimeout(() => $("blockerTitle")?.focus(), 0);
}

export function refreshBlockerListDialog() {
  if (!ui.blockerListContext) return;
  const ref = {
    projectId: ui.blockerListContext.projectId || "",
    todoId: ui.blockerListContext.todoId || ""
  };
  const list = blockersFor(ref);
  const open = list.filter(isBlockerOpen);
  const titleBits = [];
  if (ref.todoId) titleBits.push(todoLabel(ref.todoId));
  if (ref.projectId) titleBits.push(projectLabel(ref.projectId));
  $("blockerListTitle").textContent = ui.blockerListContext.gate ? "完成前需处理卡点" : "堵点明细";
  $("blockerListMeta").textContent = titleBits.length
    ? `${titleBits.join(" · ")} · 共 ${list.length} 条${open.length ? `，未解决 ${open.length}` : list.length ? "，均已解决" : ""}`
    : (list.length ? `共 ${list.length} 条` : "暂无堵点");
  const gateNote = $("blockerListGateNote");
  if (ui.blockerListContext.gate) {
    gateNote.hidden = false;
    gateNote.textContent = open.length
      ? `还有 ${open.length} 个未解决卡点。请填写解决记录后，才能标记完成。`
      : "卡点已全部解决，可继续完成。";
  } else {
    gateNote.hidden = true;
    gateNote.textContent = "";
  }
  $("blockerListBody").innerHTML = list.length
    ? list.map((b) => renderBlockerItem(b, { allowDelete: true })).join("")
    : `<div class="list-empty" style="margin:0;">暂无堵点，可点击下方添加。</div>`;
  const cont = $("blockerListContinueBtn");
  if (cont) cont.hidden = !(ui.blockerListContext.gate && open.length === 0 && ui.pendingComplete);
}

export function openBlockerList(ctx = {}) {
  ui.blockerListContext = {
    projectId: ctx.projectId || "",
    todoId: ctx.todoId || "",
    gate: true
  };
  refreshBlockerListDialog();
  $("blockerListDialog")?.showModal();
}

export function beginPendingComplete(pending) {
  ui.pendingComplete = pending;
  const ref = pending.kind === "todo" ? { todoId: pending.id } : { projectId: pending.id };
  openBlockerList({ ...ref, gate: true });
}

export function applyPendingComplete() {
  const pending = ui.pendingComplete;
  ui.pendingComplete = null;
  if (!pending) return false;
  const stamp = nowStamp();
  if (pending.kind === "todo") {
    state.todos = state.todos.map((t) => t.id === pending.id ? { ...t, done: true, updatedAt: stamp } : t);
    saveStore();
    requestRender();
    return true;
  }
  if (pending.kind === "project-status") {
    if (pending.draft) {
      let next = syncProjectFromSubtasks({ ...pending.draft, status: "已完成" }, { forceComplete: true });
      next.status = "已完成";
      next.updatedAt = stamp;
      state.projects = state.projects.map((p) => p.id === pending.id ? next : p);
      saveStore(next, { keepStamp: true });
    } else {
      state.projects = state.projects.map((p) => {
        if (p.id !== pending.id) return p;
        const next = syncProjectFromSubtasks({ ...p, status: "已完成" }, { forceComplete: true });
        next.status = "已完成";
        next.updatedAt = stamp;
        return next;
      });
      state.updatedAt = stamp;
      saveStore(null, { keepStamp: true });
    }
    requestRender();
    return true;
  }
  if (pending.kind === "project-subtasks") {
    state.projects = state.projects.map((p) => {
      if (p.id !== pending.id) return p;
      const next = syncProjectFromSubtasks({ ...p, subtasks: cloneSubtaskList(projectSubtasks(p)), status: "已完成" }, { forceComplete: true });
      next.status = "已完成";
      next.updatedAt = stamp;
      return next;
    });
    saveStore();
    requestRender();
    return true;
  }
  return false;
}

function maybeFinishPendingComplete() {
  if (!ui.pendingComplete || !ui.blockerListContext?.gate) return;
  const ref = ui.pendingComplete.kind === "todo" ? { todoId: ui.pendingComplete.id } : { projectId: ui.pendingComplete.id };
  if (openBlockersFor(ref).length) {
    refreshBlockerListDialog();
    return;
  }
  ui.blockerListContext = null;
  applyPendingComplete();
  const dialog = $("blockerListDialog");
  if (dialog?.open) dialog.close();
}

export function openResolveBlocker(id) {
  const b = ensureBlockersArray().find((x) => x.id === id);
  if (!b || !isBlockerOpen(b)) return;
  ui.resolvingBlockerId = id;
  $("resolveBlockerHint").textContent = `堵点：${b.title || "未命名"}${b.description ? ` · ${b.description}` : ""}`;
  $("resolveNote").value = "";
  $("resolveResult").value = "";
  $("resolveAt").value = toDatetimeLocalValue();
  $("resolveBlockerError").textContent = "";
  $("resolveBlockerDialog")?.showModal();
  setTimeout(() => $("resolveNote")?.focus(), 0);
}

function resolveBlockerById(id, resolution) {
  const stamp = nowStamp();
  const resolvedAt = resolution.resolvedAt || stamp;
  let touched = null;
  state.blockers = ensureBlockersArray().map((b) => {
    if (b.id !== id) return b;
    touched = {
      ...b,
      status: "resolved",
      resolvedAt,
      updatedAt: stamp,
      resolution: {
        note: resolution.note,
        result: resolution.result || undefined,
        resolvedAt,
        updatedAt: stamp
      }
    };
    if (!touched.resolution.result) delete touched.resolution.result;
    return touched;
  });
  if (!touched) return null;
  saveStore(touched);
  return touched;
}

export function renderBlockersArchive() {
  const listEl = $("blockersArchiveList");
  const summary = $("blockersSummary");
  const filterSel = $("blockerFilterProject");
  if (!listEl || !summary) return;
  const q = ($("blockerSearch")?.value || "").trim().toLowerCase();
  const statusFilter = $("blockerFilterStatus")?.value || "all";
  const projectFilter = filterSel?.value || "all";
  if (filterSel) {
    const prev = projectFilter;
    const opts = [
      `<option value="all">全部项目</option>`,
      `<option value="none">未关联项目</option>`
    ].concat(state.projects.slice().sort((a, b) => renderWorkPlain(a.name, a).localeCompare(renderWorkPlain(b.name, b), "zh-Hans"))
      .map((p) => `<option value="${p.id}">${escapeHtml(renderWorkPlain(p.name, p))}</option>`));
    filterSel.innerHTML = opts.join("");
    filterSel.value = [...filterSel.options].some((o) => o.value === prev) ? prev : "all";
  }
  const all = ensureBlockersArray().slice().sort((a, b) => {
    const ao = isBlockerOpen(a) ? 0 : 1;
    const bo = isBlockerOpen(b) ? 0 : 1;
    if (ao !== bo) return ao - bo;
    return String(b.updatedAt || b.resolvedAt || b.createdAt || "").localeCompare(String(a.updatedAt || a.resolvedAt || a.createdAt || ""));
  });
  const openCount = all.filter(isBlockerOpen).length;
  const resolvedCount = all.length - openCount;
  summary.textContent = all.length
    ? `共 ${all.length} 条 · 未解决 ${openCount} · 已解决 ${resolvedCount}`
    : "记录项目与待办卡点，便于归档检索";
  const filtered = all.filter((b) => {
    if (statusFilter === "open" && !isBlockerOpen(b)) return false;
    if (statusFilter === "resolved" && isBlockerOpen(b)) return false;
    if (projectFilter === "none" && b.projectId) return false;
    if (projectFilter !== "all" && projectFilter !== "none" && b.projectId !== projectFilter) return false;
    if (!q) return true;
    const hay = [b.title, b.description, b.status, blockerLinkLabel(b), b.resolution?.note, b.resolution?.result]
      .filter(Boolean).join(" ").toLowerCase();
    return hay.includes(q);
  });
  listEl.innerHTML = filtered.length ? filtered.map((b) => {
    const open = isBlockerOpen(b);
    const res = b.resolution;
    return `
      <div class="blocker-archive-row">
        <h4>${escapeHtml(b.title || "未命名堵点")} · <span class="status ${open ? "pause" : "done"}">${open ? "未解决" : "已解决"}</span></h4>
        ${b.description ? `<div class="blocker-item-meta">${escapeHtml(b.description)}</div>` : ""}
        <div class="blocker-item-meta">${escapeHtml(blockerLinkLabel(b))}</div>
        <div class="blocker-item-meta">创建于 ${escapeHtml(formatShortStamp(b.createdAt) || "—")}${b.resolvedAt ? ` · 解决于 ${escapeHtml(formatShortStamp(b.resolvedAt))}` : ""}</div>
        ${res ? `<div class="blocker-item-meta">解决说明：${escapeHtml(res.note || "—")}${res.result ? ` · 备注：${escapeHtml(res.result)}` : ""}</div>` : ""}
        ${open ? `<div class="blocker-item-actions" style="margin-top:8px;"><button class="btn tiny primary" type="button" data-resolve-blocker="${b.id}">填写解决记录</button></div>` : ""}
      </div>
    `;
  }).join("") : `<div class="list-empty" style="margin:0;">没有匹配的堵点记录。</div>`;
}

export function bindBlockerEvents() {
  $("cancelBlockerForm")?.addEventListener("click", () => $("blockerFormDialog")?.close());
  $("blockerFormDialog")?.addEventListener("close", () => { ui.blockerFormContext = null; });
  $("blockerForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const title = ($("blockerTitle").value || "").trim();
    if (!title) { $("blockerFormError").textContent = "请填写堵点标题。"; return; }
    const description = ($("blockerDesc").value || "").trim();
    const stamp = nowStamp();
    const ctx = ui.blockerFormContext || {};
    let projectId = ctx.projectId || "";
    if (ctx.showProjectSelect) projectId = $("blockerProject").value || "";
    const item = { id: newId("b"), title, status: "open", createdAt: stamp, updatedAt: stamp };
    if (description) item.description = description;
    if (projectId) item.projectId = projectId;
    if (ctx.todoId) item.todoId = ctx.todoId;
    ensureBlockersArray().push(item);
    saveStore(item);
    $("blockerFormDialog")?.close();
    requestRender();
    if ($("blockerListDialog")?.open && ui.blockerListContext) refreshBlockerListDialog();
  });

  $("closeBlockerList")?.addEventListener("click", () => {
    ui.pendingComplete = null;
    ui.blockerListContext = null;
    $("blockerListDialog")?.close();
  });
  $("blockerListDialog")?.addEventListener("close", () => {
    if ($("resolveBlockerDialog")?.open) return;
    const wasGate = !!ui.blockerListContext?.gate;
    const pending = ui.pendingComplete;
    ui.blockerListContext = null;
    if (wasGate && pending) {
      const ref = pending.kind === "todo" ? { todoId: pending.id } : { projectId: pending.id };
      if (openBlockersFor(ref).length) ui.pendingComplete = null;
    }
  });
  $("blockerListAddBtn")?.addEventListener("click", () => {
    if (!ui.blockerListContext) return;
    openBlockerForm({
      projectId: ui.blockerListContext.projectId || "",
      todoId: ui.blockerListContext.todoId || "",
      showProjectSelect: !!ui.blockerListContext.todoId && !ui.blockerListContext.projectId
    });
  });
  $("blockerListContinueBtn")?.addEventListener("click", () => {
    if (!ui.pendingComplete) return;
    const ref = ui.pendingComplete.kind === "todo" ? { todoId: ui.pendingComplete.id } : { projectId: ui.pendingComplete.id };
    if (openBlockersFor(ref).length) { refreshBlockerListDialog(); return; }
    ui.blockerListContext = null;
    applyPendingComplete();
    $("blockerListDialog")?.close();
  });

  $("cancelResolveBlocker")?.addEventListener("click", () => $("resolveBlockerDialog")?.close());
  $("resolveBlockerDialog")?.addEventListener("close", () => { ui.resolvingBlockerId = null; });
  $("resolveBlockerForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!ui.resolvingBlockerId) return;
    const note = ($("resolveNote").value || "").trim();
    if (!note) { $("resolveBlockerError").textContent = "请填写解决说明 / 措施。"; return; }
    const result = ($("resolveResult").value || "").trim();
    const resolvedAt = fromDatetimeLocalValue($("resolveAt").value);
    resolveBlockerById(ui.resolvingBlockerId, { note, result, resolvedAt });
    $("resolveBlockerDialog")?.close();
    requestRender();
    if (ui.blockerListContext && $("blockerListDialog")?.open) {
      refreshBlockerListDialog();
      maybeFinishPendingComplete();
    } else if (ui.pendingComplete) {
      const ref = ui.pendingComplete.kind === "todo" ? { todoId: ui.pendingComplete.id } : { projectId: ui.pendingComplete.id };
      if (!openBlockersFor(ref).length) applyPendingComplete();
      else openBlockerList({ ...ref, gate: true });
    }
  });

  $("blockerSearch")?.addEventListener("input", renderBlockersArchive);
  $("blockerFilterStatus")?.addEventListener("change", renderBlockersArchive);
  $("blockerFilterProject")?.addEventListener("change", renderBlockersArchive);

  document.body.addEventListener("click", (e) => {
    const addProjectBlocker = e.target.closest("[data-add-project-blocker]");
    if (addProjectBlocker) {
      openBlockerForm({ projectId: addProjectBlocker.getAttribute("data-add-project-blocker") });
      return;
    }
    const resolveBtn = e.target.closest("[data-resolve-blocker]");
    if (resolveBtn) {
      openResolveBlocker(resolveBtn.getAttribute("data-resolve-blocker"));
      return;
    }
    const delBtn = e.target.closest("[data-del-blocker]");
    if (delBtn) {
      if (!confirm("确定删除这条堵点？")) return;
      removeItem("blockers", delBtn.getAttribute("data-del-blocker"));
    }
  });
}
