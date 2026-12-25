import { $, escapeHtml, renderWorkPlain, numToTime, todayIso } from "./utils.js";
import {
  state, ui, activeProjects, archivedProjects, ensureWiki, ensureContactsArray,
  ensureMemosArray, ensureBlockersArray, wikiCategoryName, requestRender
} from "./state.js";
import { openProjectDialog } from "./modules/projects.js";
import { openEventDialog } from "./modules/calendar.js";
import { openWikiPageEditor, openContactDialog } from "./modules/wiki.js";
import { openRecordsDialog } from "./modules/ledger.js";
import { setMemoDrawerOpen } from "./memo.js";

let navigateCallback = null;
export function setSearchNavigator(fn) {
  navigateCallback = fn;
}

let activeIdx = 0;
let flatEntries = [];

function buildQuickActions() {
  return [
    { group: "快捷操作", title: "新建项目", sub: "在工作台创建项目并自动展示甘特图", tag: "工作台", run: () => { navigateCallback?.("workbench"); openProjectDialog(null); } },
    { group: "快捷操作", title: "新增工作 Wiki 流程指南", sub: "梳理 SOP 步骤、对接人与模板材料", tag: "Wiki", run: () => { navigateCallback?.("wiki"); openWikiPageEditor(null); } },
    { group: "快捷操作", title: "新增常用对接人", sub: "录入部门、电话与对接事项，便于快速反查", tag: "通讯录", run: () => { navigateCallback?.("wiki", "contacts"); openContactDialog(null); } },
    { group: "快捷操作", title: "添加日程", sub: `在 ${ui.selectedDate} 添加日程安排`, tag: "日历", run: () => { navigateCallback?.("workbench"); openEventDialog(null); } },
    { group: "快捷操作", title: "打开备忘录抽屉", sub: "随时记录零碎想法，支持一键转待办", tag: "备忘录", run: () => setMemoDrawerOpen(true) },
    { group: "快捷操作", title: "查看月度工作记录", sub: "浏览 records/YYYY-MM.md 汇总文档", tag: "归档", run: () => openRecordsDialog() }
  ];
}

function searchAll(query) {
  const q = query.trim().toLowerCase();
  if (!q) return buildQuickActions();
  const out = [];

  // 1. Wiki guides
  for (const p of ensureWiki().pages) {
    const stepStr = (p.steps || []).map((s) => `${s.title} ${s.detail} ${s.deliverable}`).join(" ");
    const hay = [p.title, p.scenario, p.body, wikiCategoryName(p.categoryId), ...(p.tags || []), stepStr].join(" ").toLowerCase();
    if (hay.includes(q)) {
      out.push({
        group: "工作 Wiki 流程",
        title: p.title,
        sub: p.scenario || `${wikiCategoryName(p.categoryId)} · ${(p.steps || []).length} 步骤`,
        tag: "Wiki",
        run: () => navigateCallback?.("wiki", p.id)
      });
    }
  }

  // 2. Contacts
  for (const c of ensureContactsArray()) {
    const hay = [c.name, c.department, c.role, c.phone, c.channel, c.scope, c.note].filter(Boolean).join(" ").toLowerCase();
    if (hay.includes(q)) {
      out.push({
        group: "对接人通讯录",
        title: `${c.name}${c.department ? `（${c.department}）` : ""}`,
        sub: [c.scope, c.phone, c.channel].filter(Boolean).join(" · "),
        tag: "对接人",
        run: () => {
          ui.contactsSearchQuery = c.name;
          if ($("contactsSearch")) $("contactsSearch").value = c.name;
          navigateCallback?.("wiki", "contacts");
        }
      });
    }
  }

  // 3. Active projects
  for (const p of activeProjects()) {
    const label = renderWorkPlain(p.name, p);
    const subStr = JSON.stringify(p.subtasks || []);
    if (`${label} ${subStr}`.toLowerCase().includes(q)) {
      out.push({
        group: "进行中项目",
        title: label,
        sub: `${p.start} 至 ${p.end} · ${p.status} ${p.progress}%`,
        tag: "项目管理",
        run: () => navigateCallback?.("ledger", p.id)
      });
    }
  }

  // 4. Archived projects & materials
  for (const p of archivedProjects()) {
    const label = renderWorkPlain(p.name, p);
    const entry = state.ledger?.[p.id] || {};
    const matStr = [...(entry.files || []).map((f) => `${f.name} ${f.note}`), ...(entry.links || []).map((l) => `${l.title} ${l.note}`), entry.notes || ""].join(" ");
    if (`${label} ${p.summary || ""} ${matStr}`.toLowerCase().includes(q)) {
      out.push({
        group: "已归档项目与材料",
        title: label,
        sub: `归档于 ${(p.archivedAt || "").slice(0, 10) || "—"} · ${(entry.files || []).length} 文件 / ${(entry.links || []).length} 链接`,
        tag: "已归档",
        run: () => navigateCallback?.("ledger", p.id)
      });
    }
  }

  // 5. Todos (up to 6)
  let todoHits = 0;
  for (const t of state.todos.slice().reverse()) {
    const label = renderWorkPlain(t.text, t);
    if (label.toLowerCase().includes(q)) {
      out.push({
        group: "每日待办",
        title: `${t.done ? "✓ " : ""}${label}`,
        sub: `日期：${t.date}`,
        tag: t.done ? "已完成" : "待办",
        run: () => {
          ui.selectedDate = t.date || todayIso();
          ui.monthCursor = ui.selectedDate.slice(0, 7) + "-01";
          navigateCallback?.("workbench");
          requestRender();
          setTimeout(() => $("todoCard")?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
        }
      });
      if (++todoHits >= 6) break;
    }
  }

  // 6. Events (up to 5)
  let evHits = 0;
  for (const ev of state.events.slice().reverse()) {
    const label = renderWorkPlain(ev.title, ev);
    if (`${label} ${ev.location || ""} ${ev.note || ""}`.toLowerCase().includes(q)) {
      out.push({
        group: "工作日历日程",
        title: label,
        sub: `${ev.date} ${numToTime(ev.start)}–${numToTime(ev.end)}${ev.location ? ` · ${ev.location}` : ""}`,
        tag: "日程",
        run: () => {
          ui.selectedDate = ev.date || todayIso();
          ui.monthCursor = ui.selectedDate.slice(0, 7) + "-01";
          navigateCallback?.("workbench");
          requestRender();
          setTimeout(() => $("calendarCard")?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
        }
      });
      if (++evHits >= 5) break;
    }
  }

  // 7. Blockers & Memos
  for (const b of ensureBlockersArray()) {
    if (`${b.title} ${b.description || ""} ${b.resolution?.note || ""}`.toLowerCase().includes(q)) {
      out.push({
        group: "堵点记录",
        title: b.title,
        sub: b.status === "resolved" ? `已解决：${b.resolution?.note || ""}` : "未解决卡点",
        tag: "堵点",
        run: () => {
          if (b.projectId) {
            navigateCallback?.("ledger", b.projectId);
            return;
          }
          if (b.todoId) {
            const todo = state.todos.find((t) => t.id === b.todoId);
            if (todo?.date) {
              ui.selectedDate = todo.date;
              ui.monthCursor = todo.date.slice(0, 7) + "-01";
            }
            navigateCallback?.("workbench");
            requestRender();
            setTimeout(() => $("todoCard")?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
            return;
          }
          navigateCallback?.("workbench");
        }
      });
    }
  }
  for (const m of ensureMemosArray()) {
    if (`${m.title || ""} ${m.body || ""}`.toLowerCase().includes(q)) {
      out.push({
        group: "备忘录",
        title: m.title || "无标题备忘",
        sub: String(m.body || "").slice(0, 60),
        tag: "备忘",
        run: () => setMemoDrawerOpen(true)
      });
    }
  }
  return out;
}

function renderResults(query) {
  const container = $("cmdResults");
  if (!container) return;
  flatEntries = searchAll(query);
  if (activeIdx >= flatEntries.length) activeIdx = 0;
  if (!flatEntries.length) {
    container.innerHTML = `<div class="list-empty" style="margin:12px;">没有找到与「${escapeHtml(query)}」匹配的内容。</div>`;
    return;
  }
  const groups = new Map();
  flatEntries.forEach((item, idx) => {
    if (!groups.has(item.group)) groups.set(item.group, []);
    groups.get(item.group).push({ ...item, idx });
  });
  container.innerHTML = [...groups.entries()].map(([g, items]) => `
    <div class="cmd-group-title">${escapeHtml(g)}</div>
    ${items.map((item) => `
      <button type="button" class="cmd-item${item.idx === activeIdx ? " active" : ""}" data-cmd-idx="${item.idx}">
        <div class="cmd-item-main">
          <div class="cmd-item-title">${escapeHtml(item.title)}</div>
          ${item.sub ? `<div class="cmd-item-sub">${escapeHtml(item.sub)}</div>` : ""}
        </div>
        <span class="cmd-tag">${escapeHtml(item.tag)}</span>
      </button>
    `).join("")}
  `).join("");
}

export function openCommandPalette() {
  const dialog = $("cmdDialog");
  if (!dialog) return;
  activeIdx = 0;
  if ($("cmdInput")) $("cmdInput").value = "";
  renderResults("");
  dialog.showModal();
  setTimeout(() => $("cmdInput")?.focus(), 0);
}

function executeIndex(idx) {
  const entry = flatEntries[idx];
  if (!entry) return;
  $("cmdDialog")?.close();
  entry.run();
}

export function bindSearchEvents() {
  $("openSearchBtn")?.addEventListener("click", openCommandPalette);
  $("cmdInput")?.addEventListener("input", (e) => {
    activeIdx = 0;
    renderResults(e.target.value || "");
  });
  $("cmdInput")?.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (flatEntries.length) { activeIdx = (activeIdx + 1) % flatEntries.length; renderResults($("cmdInput").value || ""); }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (flatEntries.length) { activeIdx = (activeIdx - 1 + flatEntries.length) % flatEntries.length; renderResults($("cmdInput").value || ""); }
    } else if (e.key === "Enter") {
      e.preventDefault();
      executeIndex(activeIdx);
    }
  });
  $("cmdResults")?.addEventListener("click", (e) => {
    const item = e.target.closest("[data-cmd-idx]");
    if (item) executeIndex(Number(item.getAttribute("data-cmd-idx")));
  });
  $("cmdDialog")?.addEventListener("click", (e) => {
    if (e.target === $("cmdDialog")) $("cmdDialog").close();
  });
}
