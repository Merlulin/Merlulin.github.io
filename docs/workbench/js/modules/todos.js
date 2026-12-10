import {
  $, escapeHtml, addDays, formatLong, nowStamp, newId,
  renderWorkHtml, renderWorkPlain, fillWorkFields, readWorkFields, parseWorkLabel, showToast
} from "../utils.js";
import {
  state, ui, activeProjects, itemsOnDate, historicalOpenTodos,
  sortTodosForDay, nextTodoOrder, openBlockersFor, projectSubtasks,
  flattenSubtasks, findSubtaskInTree, updateSubtaskInTree, projectLabel,
  saveStore, requestRender, removeItem
} from "../state.js";
import { renderOpenBlockerHighlights, openBlockerForm, beginPendingComplete } from "./blockers.js";
import { updateProjectById } from "./projects.js";

const todoDrag = {
  active: false, moved: false, id: null, startY: 0,
  pointerId: null, ghost: null, insertBeforeId: null, insertAfter: false
};
let suppressTodoClickUntil = 0;

function updateWorkTitleSuggestions() {
  const dl = $("workTitleSuggestions");
  if (!dl) return;
  const counts = new Map();
  const addTitle = (t) => {
    const s = String(t || "").trim();
    if (!s) return;
    counts.set(s, (counts.get(s) || 0) + 1);
  };
  for (const t of state.todos.slice(-120)) addTitle(parseWorkLabel(t.text, t).workTitle);
  for (const p of state.projects) addTitle(parseWorkLabel(p.name, p).workTitle);
  for (const e of state.events.slice(-40)) addTitle(parseWorkLabel(e.title, e).workTitle);
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 20).map(([k]) => k);
  dl.innerHTML = top.map((t) => `<option value="${escapeHtml(t)}"></option>`).join("");
}

function populateProjectSelect(selectEl, selectedProjectId = "") {
  if (!selectEl) return;
  selectEl.innerHTML = [`<option value="">关联项目（可选）</option>`].concat(
    activeProjects().map((p) => `<option value="${p.id}"${p.id === selectedProjectId ? " selected" : ""}>${escapeHtml(renderWorkPlain(p.name, p))}</option>`)
  ).join("");
}

function populateSubtaskSelect(selectEl, projectId, selectedSubtaskId = "") {
  if (!selectEl) return;
  const p = state.projects.find((x) => x.id === projectId);
  const list = p ? flattenSubtasks(projectSubtasks(p)) : [];
  selectEl.innerHTML = [`<option value="">关联子任务（可选）</option>`].concat(
    list.map((s) => `<option value="${s.id}"${s.id === selectedSubtaskId ? " selected" : ""}>${s.done ? "✓ " : ""}${escapeHtml(s.label)}</option>`)
  ).join("");
  selectEl.disabled = !projectId || !list.length;
}

export function renderTodosPanel() {
  updateWorkTitleSuggestions();
  const { events, todos } = itemsOnDate(ui.selectedDate);
  const openCount = todos.filter((t) => !t.done).length;
  const histCount = historicalOpenTodos().length;
  if ($("todoHeading")) $("todoHeading").textContent = `${formatLong(ui.selectedDate)}`;
  if ($("todoCount")) {
    $("todoCount").textContent = `${events.length} 场日程 · ${openCount}/${todos.length} 项待办未完成`;
  }
  if ($("todoCountBadge")) $("todoCountBadge").textContent = `${todos.length - openCount}/${todos.length}`;
  const overdueBtn = $("openOverdueBtn");
  if (overdueBtn) {
    overdueBtn.hidden = histCount === 0;
    overdueBtn.textContent = `历史未完 (${histCount})`;
  }
  const bulkCarryBtn = $("bulkCarryTomorrowBtn");
  if (bulkCarryBtn) bulkCarryBtn.hidden = openCount === 0;

  document.querySelectorAll("[data-todo-filter]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-todo-filter") === ui.todoFilter);
  });

  const curProj = $("todoLinkProject")?.value || "";
  const curSub = $("todoLinkSubtask")?.value || "";
  populateProjectSelect($("todoLinkProject"), curProj);
  populateSubtaskSelect($("todoLinkSubtask"), $("todoLinkProject")?.value || "", curSub);

  const visible = todos.filter((t) => {
    if (ui.todoFilter === "open") return !t.done;
    if (ui.todoFilter === "done") return !!t.done;
    return true;
  });

  if (!$("todoList")) return;
  $("todoList").innerHTML = visible.length ? visible.map((t) => {
    const highlights = renderOpenBlockerHighlights({ todoId: t.id }, { allowDelete: true });
    let linkBadge = "";
    if (t.projectId) {
      const p = state.projects.find((x) => x.id === t.projectId);
      const sub = p && t.subtaskId ? findSubtaskInTree(projectSubtasks(p), t.subtaskId) : null;
      const label = sub ? `${projectLabel(t.projectId)} / ${sub.text}` : projectLabel(t.projectId);
      linkBadge = `<span class="todo-link-badge" title="${escapeHtml(label)}">🔗 ${escapeHtml(label)}</span>`;
    }
    return `
      <div class="todo-block">
        <div class="todo-row ${t.done ? "done" : "draggable"}" data-todo-id="${t.id}" ${t.done ? "" : 'data-todo-open="1"'}>
          ${t.done ? "" : `<button class="todo-drag" type="button" data-todo-drag-handle="${t.id}" aria-label="拖动调整顺序" title="拖动调整顺序">⋮⋮</button>`}
          <button class="check ${t.done ? "on" : ""}" data-toggle-todo="${t.id}" type="button" aria-label="标记完成">${t.done ? "✓" : ""}</button>
          <div class="todo-text">
            ${renderWorkHtml(t.text, t, { allowEmptyDetail: true })}
            ${linkBadge}
          </div>
          <div class="todo-actions">
            <button class="btn tiny" data-carry-todo="${t.id}" type="button" title="延续到下一天">延续</button>
            <button class="btn tiny" data-edit-todo="${t.id}" type="button">编辑</button>
            <div class="todo-more">
              <button class="btn tiny todo-more-btn" type="button" data-todo-more="${t.id}" aria-haspopup="menu" aria-expanded="false" aria-label="更多">⋯</button>
              <div class="todo-more-menu" role="menu" hidden>
                <button type="button" role="menuitem" data-add-todo-blocker="${t.id}">添加堵点</button>
                <button type="button" role="menuitem" class="danger" data-del-todo="${t.id}">删除</button>
              </div>
            </div>
          </div>
        </div>
        ${highlights}
      </div>
    `;
  }).join("") : `<div class="list-empty" style="margin:0 0 10px;">${todos.length ? "当前筛选下没有待办。" : "这一天还没有待办。"}</div>`;
}

export function closeTodoMoreMenus(exceptBtn = null) {
  document.querySelectorAll(".todo-more-btn[aria-expanded='true']").forEach((btn) => {
    if (exceptBtn && btn === exceptBtn) return;
    btn.setAttribute("aria-expanded", "false");
    const menu = btn.parentElement?.querySelector(".todo-more-menu");
    if (menu) menu.hidden = true;
  });
}

function toggleTodoMoreMenu(btn) {
  const menu = btn?.parentElement?.querySelector(".todo-more-menu");
  if (!menu) return;
  const open = btn.getAttribute("aria-expanded") === "true";
  closeTodoMoreMenus(btn);
  btn.setAttribute("aria-expanded", open ? "false" : "true");
  menu.hidden = open;
}

function openTodoEditDialog(todo) {
  if (!todo) return;
  ui.editingTodoId = todo.id;
  $("todoDialogTitle").textContent = "编辑待办";
  fillWorkFields("editTodoTitle", "editTodoDetail", todo.text, todo);
  populateProjectSelect($("editTodoProject"), todo.projectId || "");
  populateSubtaskSelect($("editTodoSubtask"), todo.projectId || "", todo.subtaskId || "");
  $("todoEditError").textContent = "";
  $("todoDialog")?.showModal();
  const focusEl = $("editTodoTitle").value ? $("editTodoDetail") : $("editTodoTitle");
  setTimeout(() => focusEl?.focus(), 0);
}

function carryTodoToNextDay(id) {
  if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
  const current = state.todos.find((t) => t.id === id);
  if (!current) return;
  const nextDate = addDays(current.date, 1);
  const stamp = nowStamp();
  if (!current.done) {
    const order = nextTodoOrder(nextDate);
    state.todos = state.todos.map((t) => t.id === id ? { ...t, date: nextDate, done: false, order, orderAt: stamp, updatedAt: stamp } : t);
    ui.selectedDate = nextDate;
    ui.monthCursor = nextDate.slice(0, 7) + "-01";
    saveStore();
    requestRender();
    return;
  }
  const label = renderWorkPlain(current.text, current);
  const dup = state.todos.some((t) => t.date === nextDate && !t.done && renderWorkPlain(t.text, t) === label);
  if (!dup) {
    const item = {
      id: newId("t"), date: nextDate, text: current.text, done: false,
      order: nextTodoOrder(nextDate), orderAt: stamp, updatedAt: stamp
    };
    if (current.workTitle) item.workTitle = current.workTitle;
    if (current.detail) item.detail = current.detail;
    if (current.projectId) item.projectId = current.projectId;
    if (current.subtaskId) item.subtaskId = current.subtaskId;
    state.todos.push(item);
    saveStore(item);
  }
  ui.selectedDate = nextDate;
  ui.monthCursor = nextDate.slice(0, 7) + "-01";
  requestRender();
}

// Drag & Drop Reorder
function clearTodoDragMarks() {
  document.querySelectorAll(".todo-row.dragging, .todo-row.drag-insert-before, .todo-row.drag-insert-after").forEach((el) => {
    el.classList.remove("dragging", "drag-insert-before", "drag-insert-after");
  });
}
function removeTodoGhost() {
  if (todoDrag.ghost) { todoDrag.ghost.remove(); todoDrag.ghost = null; }
}
function openTodoRows() {
  return [...document.querySelectorAll('#todoList .todo-row[data-todo-open="1"]')];
}
function updateTodoDragIndicator(clientY) {
  const rows = openTodoRows().filter((row) => row.getAttribute("data-todo-id") !== todoDrag.id);
  clearTodoDragMarks();
  const dragging = document.querySelector(`#todoList .todo-row[data-todo-id="${todoDrag.id}"]`);
  if (dragging) dragging.classList.add("dragging");
  if (!rows.length) { todoDrag.insertBeforeId = null; todoDrag.insertAfter = false; return; }
  let target = rows[rows.length - 1];
  let after = true;
  for (const row of rows) {
    const rect = row.getBoundingClientRect();
    if (clientY < rect.top + rect.height / 2) { target = row; after = false; break; }
    target = row; after = true;
  }
  todoDrag.insertBeforeId = target.getAttribute("data-todo-id");
  todoDrag.insertAfter = after;
  target.classList.add(after ? "drag-insert-after" : "drag-insert-before");
}
function applyTodoReorder() {
  const date = ui.selectedDate;
  const open = sortTodosForDay(state.todos.filter((t) => t.date === date)).filter((t) => !t.done);
  const from = open.findIndex((t) => t.id === todoDrag.id);
  if (from < 0) return false;
  const moving = open[from];
  const rest = open.filter((t) => t.id !== todoDrag.id);
  let to = rest.length;
  if (todoDrag.insertBeforeId) {
    const idx = rest.findIndex((t) => t.id === todoDrag.insertBeforeId);
    if (idx >= 0) to = todoDrag.insertAfter ? idx + 1 : idx;
  }
  rest.splice(to, 0, moving);
  const stamp = nowStamp();
  const orderMap = new Map(rest.map((t, i) => [t.id, i]));
  state.todos = state.todos.map((t) => {
    if (t.date !== date || t.done || !orderMap.has(t.id)) return t;
    return { ...t, order: orderMap.get(t.id), orderAt: stamp, updatedAt: stamp };
  });
  state.updatedAt = stamp;
  saveStore(null, { keepStamp: true });
  return true;
}
function endTodoDrag(commit) {
  if (!todoDrag.active) return;
  const shouldCommit = commit && todoDrag.moved;
  if (todoDrag.moved) suppressTodoClickUntil = Date.now() + 350;
  removeTodoGhost();
  clearTodoDragMarks();
  const changed = shouldCommit ? applyTodoReorder() : false;
  todoDrag.active = false;
  todoDrag.moved = false;
  todoDrag.id = null;
  todoDrag.pointerId = null;
  todoDrag.insertBeforeId = null;
  todoDrag.insertAfter = false;
  if (changed) requestRender();
}
function startTodoDrag(handle, event) {
  if (event.button != null && event.button !== 0) return;
  const id = handle.getAttribute("data-todo-drag-handle");
  const row = handle.closest(".todo-row");
  if (!id || !row || row.classList.contains("done")) return;
  event.preventDefault();
  todoDrag.active = true; todoDrag.moved = false; todoDrag.id = id;
  todoDrag.startY = event.clientY; todoDrag.pointerId = event.pointerId;
  try { handle.setPointerCapture(event.pointerId); } catch {}
  const ghost = document.createElement("div");
  ghost.className = "todo-drag-ghost";
  ghost.textContent = row.querySelector(".todo-text")?.textContent || "待办";
  document.body.appendChild(ghost);
  todoDrag.ghost = ghost;
  ghost.style.left = `${Math.max(8, event.clientX - 20)}px`;
  ghost.style.top = `${Math.max(8, event.clientY - 16)}px`;
  row.classList.add("dragging");
}

export function bindTodoEvents() {
  $("todoLinkProject")?.addEventListener("change", (e) => {
    populateSubtaskSelect($("todoLinkSubtask"), e.target.value || "", "");
  });
  $("editTodoProject")?.addEventListener("change", (e) => {
    populateSubtaskSelect($("editTodoSubtask"), e.target.value || "", "");
  });
  $("toggleTodoLinkRowBtn")?.addEventListener("click", () => {
    const row = $("todoLinkComposer");
    if (row) row.hidden = !row.hidden;
  });

  $("bulkCarryTomorrowBtn")?.addEventListener("click", () => {
    const open = state.todos.filter((t) => t.date === ui.selectedDate && !t.done);
    if (!open.length) return;
    const nextDate = addDays(ui.selectedDate, 1);
    const stamp = nowStamp();
    let order = nextTodoOrder(nextDate);
    const ids = new Set(open.map((t) => t.id));
    state.todos = state.todos.map((t) => ids.has(t.id) ? { ...t, date: nextDate, order: order++, orderAt: stamp, updatedAt: stamp } : t);
    ui.selectedDate = nextDate;
    ui.monthCursor = nextDate.slice(0, 7) + "-01";
    saveStore();
    requestRender();
    showToast(`已将 ${open.length} 条未完成待办顺延至 ${nextDate}`);
  });

  $("todoForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const work = readWorkFields("todoTitle", "todoDetail", null, "");
    if (!work || !work.text) return;
    const stamp = nowStamp();
    const projectId = $("todoLinkProject")?.value || "";
    const subtaskId = projectId ? ($("todoLinkSubtask")?.value || "") : "";
    const item = {
      id: newId("t"),
      date: ui.selectedDate,
      text: work.text,
      done: false,
      order: nextTodoOrder(ui.selectedDate),
      orderAt: stamp,
      updatedAt: stamp
    };
    if (work.workTitle) item.workTitle = work.workTitle;
    if (work.detail) item.detail = work.detail;
    if (projectId) item.projectId = projectId;
    if (subtaskId) item.subtaskId = subtaskId;
    state.todos.push(item);
    $("todoTitle").value = "";
    $("todoDetail").value = "";
    if ($("todoLinkProject")) $("todoLinkProject").value = "";
    if ($("todoLinkSubtask")) { $("todoLinkSubtask").value = ""; $("todoLinkSubtask").disabled = true; }
    saveStore(item);
    requestRender();
  });

  $("cancelTodoEdit")?.addEventListener("click", () => {
    ui.editingTodoId = null;
    $("todoDialog")?.close();
  });
  $("todoEditForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!ui.editingTodoId) return;
    const work = readWorkFields("editTodoTitle", "editTodoDetail", "todoEditError", "请填写工作标题或具体内容。");
    if (!work) return;
    const stamp = nowStamp();
    const projectId = $("editTodoProject")?.value || "";
    const subtaskId = projectId ? ($("editTodoSubtask")?.value || "") : "";
    state.todos = state.todos.map((item) => {
      if (item.id !== ui.editingTodoId) return item;
      const next = { ...item, text: work.text, updatedAt: stamp };
      if (work.workTitle) next.workTitle = work.workTitle; else delete next.workTitle;
      if (work.detail) next.detail = work.detail; else delete next.detail;
      if (projectId) next.projectId = projectId; else delete next.projectId;
      if (subtaskId) next.subtaskId = subtaskId; else delete next.subtaskId;
      return next;
    });
    ui.editingTodoId = null;
    saveStore();
    $("todoDialog")?.close();
    requestRender();
  });

  $("todoList")?.addEventListener("pointerdown", (e) => {
    const handle = e.target.closest("[data-todo-drag-handle]");
    if (handle && $("todoList").contains(handle)) startTodoDrag(handle, e);
  });
  window.addEventListener("pointermove", (e) => {
    if (!todoDrag.active || (todoDrag.pointerId != null && e.pointerId !== todoDrag.pointerId)) return;
    if (Math.abs(e.clientY - todoDrag.startY) > 4) todoDrag.moved = true;
    if (todoDrag.ghost) {
      todoDrag.ghost.style.left = `${Math.max(8, e.clientX - 20)}px`;
      todoDrag.ghost.style.top = `${Math.max(8, e.clientY - 16)}px`;
    }
    updateTodoDragIndicator(e.clientY);
  });
  window.addEventListener("pointerup", (e) => {
    if (todoDrag.active && (todoDrag.pointerId == null || e.pointerId === todoDrag.pointerId)) endTodoDrag(true);
  });
  window.addEventListener("pointercancel", () => endTodoDrag(false));

  document.body.addEventListener("click", (e) => {
    if (!e.target.closest("[data-todo-more]") && !e.target.closest(".todo-more-menu")) closeTodoMoreMenus();

    const tf = e.target.closest("[data-todo-filter]");
    if (tf) {
      ui.todoFilter = tf.getAttribute("data-todo-filter") || "all";
      renderTodosPanel();
      return;
    }
    const toggleT = e.target.closest("[data-toggle-todo]");
    if (toggleT) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      const id = toggleT.getAttribute("data-toggle-todo");
      const current = state.todos.find((x) => x.id === id);
      if (!current) return;
      const becomingOpen = !!current.done;
      if (!becomingOpen && openBlockersFor({ todoId: id }).length) {
        beginPendingComplete({ kind: "todo", id });
        return;
      }
      const reopenOrder = becomingOpen ? nextTodoOrder(current.date) : null;
      const stamp = nowStamp();
      state.todos = state.todos.map((t) => {
        if (t.id !== id) return t;
        const next = { ...t, done: !t.done, updatedAt: stamp };
        if (becomingOpen) { next.order = reopenOrder; next.orderAt = stamp; }
        return next;
      });
      saveStore();

      // Bidirectional sync with linked project subtask when completing a todo
      if (!becomingOpen && current.projectId && current.subtaskId) {
        const proj = state.projects.find((p) => p.id === current.projectId);
        const sub = proj ? findSubtaskInTree(projectSubtasks(proj), current.subtaskId) : null;
        if (proj && sub && !sub.done) {
          updateProjectById(proj.id, (p) => ({
            ...p,
            subtasks: updateSubtaskInTree(projectSubtasks(p), current.subtaskId, (n) => ({ ...n, done: true, updatedAt: stamp }))
          }));
          showToast(`已同步完成关联子任务「${sub.text}」`, {
            actionLabel: "撤销子任务勾选",
            onAction: () => {
              updateProjectById(proj.id, (p) => ({
                ...p,
                subtasks: updateSubtaskInTree(projectSubtasks(p), current.subtaskId, (n) => ({ ...n, done: false, updatedAt: nowStamp() }))
              }));
            }
          });
          return;
        }
      }
      requestRender();
      return;
    }
    if (e.target.closest("[data-todo-more]")) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      e.preventDefault(); e.stopPropagation();
      toggleTodoMoreMenu(e.target.closest("[data-todo-more]"));
      return;
    }
    if (e.target.closest("[data-add-todo-blocker]")) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      const id = e.target.closest("[data-add-todo-blocker]").getAttribute("data-add-todo-blocker");
      closeTodoMoreMenus();
      openBlockerForm({ todoId: id, showProjectSelect: true });
      return;
    }
    if (e.target.closest("[data-carry-todo]")) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      closeTodoMoreMenus();
      carryTodoToNextDay(e.target.closest("[data-carry-todo]").getAttribute("data-carry-todo"));
      return;
    }
    const editT = e.target.closest("[data-edit-todo]");
    if (editT) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      closeTodoMoreMenus();
      const t = state.todos.find((x) => x.id === editT.getAttribute("data-edit-todo"));
      if (t) openTodoEditDialog(t);
      return;
    }
    const delT = e.target.closest("[data-del-todo]");
    if (delT) {
      if (todoDrag.active || Date.now() < suppressTodoClickUntil) return;
      closeTodoMoreMenus();
      if (confirm("确定删除这条待办？")) removeItem("todos", delT.getAttribute("data-del-todo"));
    }
  });
}
