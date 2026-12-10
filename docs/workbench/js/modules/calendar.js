import {
  $, WEEKDAYS, escapeHtml, todayIso, toIso, parseIso, addDays,
  startOfWeekMonday, formatLong, formatMonth, timeToNum, numToTime,
  renderWorkHtml, renderWorkPlain, fillWorkFields, readWorkFields, newId, nowStamp, showToast
} from "../utils.js";
import {
  state, ui, activeProjects, itemsOnDate, projectLabel, saveStore, requestRender, removeItem
} from "../state.js";

let hoverTimer = 0;

function monthCells(monthIso) {
  const first = monthIso.slice(0, 7) + "-01";
  const gridStart = startOfWeekMonday(first);
  const next = addDays(first, 32).slice(0, 7) + "-01";
  const last = addDays(next, -1);
  const gridEnd = addDays(startOfWeekMonday(last), 6);
  const cells = [];
  for (let d = gridStart; d <= gridEnd; d = addDays(d, 1)) cells.push(d);
  return cells;
}

export function renderCalendar() {
  if (!$("monthTitle") || !$("calGrid")) return;
  $("monthTitle").textContent = formatMonth(ui.monthCursor);
  $("weekdays").innerHTML = WEEKDAYS.map((w) => `<span>${w}</span>`).join("");
  const month = ui.monthCursor.slice(0, 7);
  const today = todayIso();
  $("calGrid").innerHTML = monthCells(ui.monthCursor).map((iso) => {
    const inMonth = iso.slice(0, 7) === month;
    const { projects, events, todos } = itemsOnDate(iso);
    const doneTodos = todos.filter((t) => t.done).length;
    const cls = [
      "day",
      inMonth ? "" : "out",
      iso === today ? "today" : "",
      iso === ui.selectedDate ? "selected" : "",
      (projects.length + events.length + todos.length) ? "has-items" : ""
    ].join(" ");
    const preview = [
      ...events.map((e) => renderWorkPlain(e.title, e)),
      ...todos.filter((t) => !t.done).map((t) => renderWorkPlain(t.text, t))
    ][0] || "";
    const dots = [
      events.length ? '<i class="dot event"></i>' : "",
      todos.length ? '<i class="dot todo"></i>' : "",
      projects.length ? '<i class="dot project"></i>' : ""
    ].join("");
    const todoBadge = todos.length && inMonth
      ? `<span class="day-todo-badge${doneTodos === todos.length ? " all-done" : ""}">${doneTodos}/${todos.length}</span>`
      : "";
    return `<button type="button" class="${cls}" data-date="${iso}" aria-label="${formatLong(iso)}">
      <div class="day-top">
        <span class="num">${Number(iso.slice(8))}</span>
      </div>
      <div class="dots">${dots}</div>
      ${todoBadge}
      ${preview && inMonth ? `<div class="day-preview">${escapeHtml(preview)}</div>` : ""}
    </button>`;
  }).join("");
}

function hoverContent(iso) {
  const { projects, events, todos } = itemsOnDate(iso);
  const rows = [
    ...events.map((e) => `<div class="hc-item"><span class="tag">日程</span><div>${escapeHtml(renderWorkPlain(e.title, e))}<div class="muted">${numToTime(e.start)}–${numToTime(e.end)}${e.location ? ` · ${escapeHtml(e.location)}` : ""}</div></div></div>`),
    ...todos.map((t) => `<div class="hc-item"><span class="tag todo">待办</span><div>${t.done ? "✓ " : ""}${escapeHtml(renderWorkPlain(t.text, t))}</div></div>`),
    ...projects.map((p) => `<div class="hc-item"><span class="tag project">项目</span><div>${escapeHtml(renderWorkPlain(p.name, p))} · ${p.progress}%</div></div>`)
  ].join("");
  return `<h3>${formatLong(iso)}</h3>${rows || `<div class="muted">当天暂无安排</div>`}`;
}

function showHover(btn) {
  clearTimeout(hoverTimer);
  const card = $("hovercard");
  if (!card) return;
  card.innerHTML = hoverContent(btn.getAttribute("data-date"));
  const rect = btn.getBoundingClientRect();
  const width = 290;
  let left = Math.max(12, Math.min(rect.left + rect.width / 2 - width / 2, window.innerWidth - width - 12));
  card.style.left = `${left}px`;
  card.style.top = `${rect.bottom + 8}px`;
  card.classList.add("show");
  const cr = card.getBoundingClientRect();
  if (cr.bottom > window.innerHeight - 8) {
    card.style.top = `${Math.max(8, rect.top - cr.height - 8)}px`;
  }
}

function hideHover() {
  hoverTimer = setTimeout(() => $("hovercard")?.classList.remove("show"), 80);
}

export function renderEventsPanel() {
  const { events } = itemsOnDate(ui.selectedDate);
  if ($("eventPanelTitle")) $("eventPanelTitle").textContent = "日程安排";
  if ($("eventCountBadge")) $("eventCountBadge").textContent = String(events.length);
  if (!$("eventList")) return;
  $("eventList").innerHTML = events.length ? events.map((e) => {
    const extras = [];
    if (e.location) extras.push(`📍 ${e.location}`);
    if (e.projectId) extras.push(`📁 ${projectLabel(e.projectId)}`);
    if (e.note) extras.push(e.note);
    return `
      <div class="event-row">
        <div class="event-time">${numToTime(e.start)}–${numToTime(e.end)}</div>
        <div class="event-text">
          ${renderWorkHtml(e.title, e, { allowEmptyDetail: true })}
          ${extras.length ? `<div class="event-meta-sub">${escapeHtml(extras.join(" · "))}</div>` : ""}
        </div>
        <div class="todo-actions">
          <button class="btn tiny" data-edit-event="${e.id}" type="button">编辑</button>
          <button class="btn tiny danger" data-del-event="${e.id}" type="button">删除</button>
        </div>
      </div>
    `;
  }).join("") : `<div class="agenda-empty">当天暂无固定时间日程，可点右上角「+ 添加日程」安排。</div>`;
}

function fillEventProjectOptions(selectedId = "") {
  const sel = $("eProject");
  if (!sel) return;
  sel.innerHTML = [`<option value="">不关联项目</option>`].concat(
    activeProjects().map((p) => `<option value="${p.id}"${p.id === selectedId ? " selected" : ""}>${escapeHtml(renderWorkPlain(p.name, p))}</option>`)
  ).join("");
}

export function openEventDialog(ev = null) {
  ui.editingEventId = ev ? ev.id : null;
  $("eventDialogTitle").textContent = ev ? "编辑日程" : "添加日程";
  fillWorkFields("eWorkTitle", "eDetail", ev ? ev.title : "", ev || null);
  $("eDate").value = ev ? ev.date : ui.selectedDate;
  $("eStart").value = ev ? numToTime(ev.start) : "09:00";
  $("eEnd").value = ev ? numToTime(ev.end) : "10:00";
  $("eLocation").value = ev?.location || "";
  $("eNote").value = ev?.note || "";
  fillEventProjectOptions(ev?.projectId || "");
  $("eventError").textContent = "";
  $("eventDialog")?.showModal();
  setTimeout(() => $("eWorkTitle")?.focus(), 0);
}

export function bindCalendarEvents() {
  $("prevMonth")?.addEventListener("click", () => {
    const d = parseIso(ui.monthCursor);
    ui.monthCursor = toIso(new Date(d.getFullYear(), d.getMonth() - 1, 1));
    renderCalendar();
  });
  $("nextMonth")?.addEventListener("click", () => {
    const d = parseIso(ui.monthCursor);
    ui.monthCursor = toIso(new Date(d.getFullYear(), d.getMonth() + 1, 1));
    renderCalendar();
  });
  $("toToday")?.addEventListener("click", () => {
    ui.monthCursor = todayIso().slice(0, 7) + "-01";
    ui.selectedDate = todayIso();
    requestRender();
  });

  $("calGrid")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".day");
    if (!btn) return;
    ui.selectedDate = btn.getAttribute("data-date");
    requestRender();
  });
  $("calGrid")?.addEventListener("pointerover", (e) => {
    const btn = e.target.closest(".day");
    if (btn) showHover(btn);
  });
  $("calGrid")?.addEventListener("pointerout", (e) => {
    const btn = e.target.closest(".day");
    if (btn && !btn.contains(e.relatedTarget)) hideHover();
  });
  window.addEventListener("scroll", () => $("hovercard")?.classList.remove("show"), { passive: true });

  $("addEventBtn")?.addEventListener("click", () => openEventDialog(null));
  $("cancelEvent")?.addEventListener("click", () => $("eventDialog")?.close());
  $("eventForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const work = readWorkFields("eWorkTitle", "eDetail", "eventError", "请填写工作标题或具体内容。");
    if (!work) return;
    const date = $("eDate").value;
    const start = timeToNum($("eStart").value);
    const end = timeToNum($("eEnd").value);
    if (!date) { $("eventError").textContent = "请选择日期。"; return; }
    if (!(end > start)) { $("eventError").textContent = "结束时间必须晚于开始时间。"; return; }
    const stamp = nowStamp();
    const next = {
      id: ui.editingEventId || newId("e"),
      date,
      title: work.text,
      workTitle: work.workTitle || undefined,
      detail: work.detail || undefined,
      start,
      end,
      location: ($("eLocation")?.value || "").trim() || undefined,
      projectId: $("eProject")?.value || undefined,
      note: ($("eNote")?.value || "").trim() || undefined,
      updatedAt: stamp
    };
    for (const k of ["workTitle", "detail", "location", "projectId", "note"]) {
      if (!next[k]) delete next[k];
    }
    if (ui.editingEventId) {
      const prev = state.events.find((item) => item.id === ui.editingEventId);
      state.events = state.events.map((item) => item.id === ui.editingEventId ? { ...prev, ...next } : item);
    } else {
      state.events.push(next);
    }
    ui.selectedDate = date;
    ui.monthCursor = date.slice(0, 7) + "-01";
    saveStore(next);
    $("eventDialog")?.close();
    requestRender();
    showToast(ui.editingEventId ? "已更新日程" : "已添加日程");
  });

  document.body.addEventListener("click", (e) => {
    const editE = e.target.closest("[data-edit-event]");
    if (editE) {
      const ev = state.events.find((x) => x.id === editE.getAttribute("data-edit-event"));
      if (ev) openEventDialog(ev);
      return;
    }
    const delE = e.target.closest("[data-del-event]");
    if (delE && confirm("确定删除这条日程？")) {
      removeItem("events", delE.getAttribute("data-del-event"));
    }
  });
}
