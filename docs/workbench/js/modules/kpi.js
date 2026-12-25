import { $, escapeHtml, todayIso, daysBetween, numToTime, renderWorkPlain, nowStamp, showToast } from "../utils.js";
import {
  state, ui, activeProjects, itemsOnDate, historicalOpenTodos,
  ensureBlockersArray, isBlockerOpen, nextTodoOrder, saveStore, requestRender
} from "../state.js";
import { openBlockerList } from "./blockers.js";

export function renderKpiStrip() {
  const strip = $("kpiStrip");
  if (!strip) return;
  const today = todayIso();
  const projects = activeProjects();
  const overdueProjects = projects.filter((p) => p.end && p.end < today && p.status !== "已完成").length;
  const soonProjects = projects.filter((p) => {
    if (!p.end || p.status === "已完成" || p.end < today) return false;
    return daysBetween(today, p.end) <= 3;
  }).length;

  const { events, todos } = itemsOnDate(today);
  const doneTodos = todos.filter((t) => t.done).length;
  const todoPct = todos.length ? Math.round((doneTodos / todos.length) * 100) : 0;
  const histOpen = historicalOpenTodos();
  const openBlockers = ensureBlockersArray().filter(isBlockerOpen);
  const nextEvent = events[0];

  strip.innerHTML = `
    <button type="button" class="kpi-card" data-kpi-action="projects">
      <div class="kpi-top"><span class="kpi-label">进行中项目</span></div>
      <div class="kpi-value">${projects.length}</div>
      <div class="kpi-foot">
        ${overdueProjects ? `<span class="kpi-pill danger">逾期 ${overdueProjects}</span>`
          : (soonProjects ? `<span class="kpi-pill warn">临期 ${soonProjects}</span>`
          : `<span class="kpi-pill ok">节奏正常</span>`)}
      </div>
    </button>

    <button type="button" class="kpi-card" data-kpi-action="todos">
      <div class="kpi-top">
        <span class="kpi-label">今日待办</span>
        ${histOpen.length ? `<span class="kpi-pill warn">历史未完 ${histOpen.length}</span>` : ""}
      </div>
      <div class="kpi-value">${doneTodos} / ${todos.length}</div>
      <div class="kpi-foot"><div class="kpi-bar"><span style="width:${todoPct}%"></span></div></div>
    </button>

    <button type="button" class="kpi-card" data-kpi-action="events">
      <div class="kpi-top"><span class="kpi-label">今日日程</span></div>
      <div class="kpi-value">${events.length}</div>
      <div class="kpi-foot">
        <span class="kpi-pill">${nextEvent ? `${numToTime(nextEvent.start)} ${escapeHtml(renderWorkPlain(nextEvent.title, nextEvent).slice(0, 14))}` : "今日空闲"}</span>
      </div>
    </button>

    <button type="button" class="kpi-card" data-kpi-action="blockers">
      <div class="kpi-top"><span class="kpi-label">未解决堵点</span></div>
      <div class="kpi-value">${openBlockers.length}</div>
      <div class="kpi-foot">
        <span class="kpi-pill ${openBlockers.length ? "danger" : "ok"}">${openBlockers.length ? "待处理" : "畅通"}</span>
      </div>
    </button>
  `;
}

export function renderOverdueDialog() {
  const body = $("overdueDialogBody");
  if (!body) return;
  const list = historicalOpenTodos();
  $("overdueDialogMeta").textContent = list.length
    ? `共 ${list.length} 条历史未完成待办，可顺延到今天集中处理或直接标记完成。`
    : "所有历史待办都已清零！";
  $("carryAllOverdueBtn").hidden = !list.length;
  if (!list.length) {
    body.innerHTML = `<div class="list-empty" style="margin:0;">没有历史遗留的未完成待办。</div>`;
    return;
  }
  const byDate = new Map();
  for (const t of list) {
    if (!byDate.has(t.date)) byDate.set(t.date, []);
    byDate.get(t.date).push(t);
  }
  body.innerHTML = [...byDate.entries()].map(([date, items]) => `
    <div class="overdue-group">
      <h4>${escapeHtml(date)}（${items.length} 条）</h4>
      ${items.map((t) => `
        <div class="overdue-row">
          <div class="overdue-row-text">${escapeHtml(renderWorkPlain(t.text, t))}</div>
          <div class="overdue-row-actions">
            <button type="button" class="btn tiny primary" data-move-overdue-today="${t.id}">移至今天</button>
            <button type="button" class="btn tiny" data-done-overdue="${t.id}">已完成</button>
          </div>
        </div>
      `).join("")}
    </div>
  `).join("");
}

export function openOverdueDialog() {
  renderOverdueDialog();
  $("overdueDialog")?.showModal();
}

export function bindKpiEvents() {
  $("kpiStrip")?.addEventListener("click", (e) => {
    const card = e.target.closest("[data-kpi-action]");
    if (!card) return;
    const action = card.getAttribute("data-kpi-action");
    if (action === "projects") {
      $("projectCard")?.scrollIntoView({ behavior: "smooth", block: "start" });
    } else if (action === "todos") {
      if (historicalOpenTodos().length) {
        openOverdueDialog();
      } else {
        ui.selectedDate = todayIso();
        ui.monthCursor = todayIso().slice(0, 7) + "-01";
        requestRender();
        $("todoCard")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } else if (action === "events") {
      ui.selectedDate = todayIso();
      ui.monthCursor = todayIso().slice(0, 7) + "-01";
      requestRender();
      $("agendaSection")?.scrollIntoView({ behavior: "smooth", block: "start" });
    } else if (action === "blockers") {
      const open = ensureBlockersArray().filter(isBlockerOpen);
      if (!open.length) {
        showToast("当前没有未解决堵点");
        return;
      }
      const first = open[0];
      openBlockerList({
        projectId: first.projectId || "",
        todoId: first.todoId || ""
      });
    }
  });

  $("openOverdueBtn")?.addEventListener("click", openOverdueDialog);
  $("closeOverdueDialog")?.addEventListener("click", () => $("overdueDialog")?.close());
  $("carryAllOverdueBtn")?.addEventListener("click", () => {
    const list = historicalOpenTodos();
    if (!list.length) return;
    const today = todayIso();
    const stamp = nowStamp();
    let order = nextTodoOrder(today);
    const ids = new Set(list.map((t) => t.id));
    state.todos = state.todos.map((t) => {
      if (!ids.has(t.id)) return t;
      return { ...t, date: today, order: order++, orderAt: stamp, updatedAt: stamp };
    });
    ui.selectedDate = today;
    ui.monthCursor = today.slice(0, 7) + "-01";
    saveStore();
    requestRender();
    renderOverdueDialog();
    showToast(`已将 ${list.length} 条历史待办顺延至今天`);
  });

  $("overdueDialogBody")?.addEventListener("click", (e) => {
    const moveBtn = e.target.closest("[data-move-overdue-today]");
    const doneBtn = e.target.closest("[data-done-overdue]");
    const stamp = nowStamp();
    if (moveBtn) {
      const id = moveBtn.getAttribute("data-move-overdue-today");
      const today = todayIso();
      const order = nextTodoOrder(today);
      state.todos = state.todos.map((t) => t.id === id ? { ...t, date: today, order, orderAt: stamp, updatedAt: stamp } : t);
      saveStore();
      requestRender();
      renderOverdueDialog();
      showToast("已顺延至今天");
      return;
    }
    if (doneBtn) {
      const id = doneBtn.getAttribute("data-done-overdue");
      state.todos = state.todos.map((t) => t.id === id ? { ...t, done: true, updatedAt: stamp } : t);
      saveStore();
      requestRender();
      renderOverdueDialog();
      showToast("已标记完成");
    }
  });
}
