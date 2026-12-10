import { nowStamp, newId, todayIso, shanghaiTodayIso, renderWorkPlain } from "./utils.js";

export const STORAGE_KEY = "xiaofei-workbench-web-v1";
export const TOKEN_KEY = "xiaofei-workbench-github-token";
export const THEME_KEY = "workbench.theme";
export const BOARD_STORAGE_KEY = "workbench.activeBoard";
export const LEDGER_SELECTION_KEY = "workbench.ledgerProjectId";
export const WIKI_SELECTION_KEY = "workbench.wikiPageId";
export const DATA_URL = "data.json";
export const GH_REPO = "Merlulin/Merlulin.github.io";
export const GH_PATH = "docs/workbench/data.json";
export const GH_BRANCH = "main";
export const GH_API = `https://api.github.com/repos/${GH_REPO}/contents/${GH_PATH}`;
export const BOARD_IDS = ["workbench", "ledger", "wiki"];

export const MATERIAL_CATEGORIES = ["全部", "方案", "合同协议", "报销凭证", "课件材料", "通知宣传", "其他"];

export const RECOMMENDED_WIKI_CATEGORIES = [
  "财务与报销",
  "培训与送教",
  "教学与考务",
  "行政与合同",
  "宣传与材料",
  "项目申报"
];

export const RECOMMENDED_PROJECT_TAGS = [
  "培训与送教",
  "费用与报销",
  "方案与汇报",
  "教学与考务",
  "宣传与材料",
  "项目申报"
];

export const SEED = {
  updatedAt: "2026-11-17T09:31:00+08:00",
  projects: [],
  events: [],
  todos: [],
  blockers: [],
  memos: [],
  ledgerTags: [],
  ledger: {},
  contacts: [],
  wiki: { categories: [], pages: [] },
  deletedIds: []
};

export const ui = {
  activeBoard: "workbench",
  memoOpen: false,
  monthCursor: todayIso().slice(0, 7) + "-01",
  selectedDate: todayIso(),
  expandedProjectIds: new Set(),
  projectStatusFilter: "all",
  projectSort: "start",
  todoFilter: "all",
  selectedLedgerProjectId: null,
  ledgerScopeFilter: "all", // all | active | ready | archived
  ledgerSearchQuery: "",
  ledgerTagFilter: "all",
  ledgerYearFilter: "all",
  ledgerSort: "updatedAt",
  ledgerMaterialCat: "全部",
  ledgerNotesPreview: false,
  wikiMode: "guides", // "guides" | "contacts"
  selectedWikiPageId: null,
  wikiActiveFolderId: "",
  wikiCollapsedFolders: new Set(),
  wikiSearchQuery: "",
  wikiCategoryFilter: "all",
  contactsSearchQuery: "",
  recordsMonth: shanghaiTodayIso().slice(0, 7),
  subtaskDialogProjectId: null,
  editingProjectId: null,
  editingEventId: null,
  editingTodoId: null,
  editingMemoId: null,
  editingWikiPageId: null,
  editingContactId: null,
  blockerFormContext: null,
  blockerListContext: null,
  resolvingBlockerId: null,
  pendingComplete: null,
  pendingArchiveProjectId: null
};

let pushScheduler = null;
export function registerPushScheduler(fn) {
  pushScheduler = fn;
}

let renderCallback = null;
export function registerRenderAll(fn) {
  renderCallback = fn;
}
export function requestRender() {
  if (renderCallback) renderCallback();
}

export function readLocal() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"); } catch { return null; }
}

// Subtask tree utilities
export function projectSubtasks(p) {
  return Array.isArray(p?.subtasks) ? p.subtasks.filter((s) => s && s.id) : [];
}
export function subtaskChildren(node) {
  return Array.isArray(node?.children) ? node.children.filter((s) => s && s.id) : [];
}
export function cloneSubtaskTree(node) {
  if (!node || !node.id) return null;
  const next = { ...node };
  if (Array.isArray(node.children)) {
    next.children = node.children.map(cloneSubtaskTree).filter(Boolean);
  }
  return next;
}
export function cloneSubtaskList(list) {
  return (list || []).map(cloneSubtaskTree).filter(Boolean);
}
export function updateSubtaskInTree(list, id, updater) {
  let found = false;
  const next = (list || []).map((node) => {
    if (!node || !node.id) return node;
    if (node.id === id) {
      found = true;
      return updater({ ...node, children: cloneSubtaskList(node.children) });
    }
    if (!Array.isArray(node.children) || !node.children.length) return node;
    const children = updateSubtaskInTree(node.children, id, updater);
    if (children === node.children) return node;
    found = true;
    return { ...node, children };
  });
  return found ? next : list;
}
export function removeSubtaskFromTree(list, id) {
  let removed = null;
  const next = [];
  for (const node of list || []) {
    if (!node || !node.id) continue;
    if (node.id === id) { removed = node; continue; }
    if (Array.isArray(node.children) && node.children.length) {
      const childResult = removeSubtaskFromTree(node.children, id);
      if (childResult.removed) {
        removed = childResult.removed;
        next.push({ ...node, children: childResult.list });
        continue;
      }
    }
    next.push(node);
  }
  return { list: removed ? next : (list || []), removed };
}
export function findSubtaskInTree(list, id) {
  for (const node of list || []) {
    if (!node || !node.id) continue;
    if (node.id === id) return node;
    const nested = findSubtaskInTree(node.children, id);
    if (nested) return nested;
  }
  return null;
}
export function collectSubtaskIds(node, out = []) {
  if (!node || !node.id) return out;
  out.push(node.id);
  for (const child of subtaskChildren(node)) collectSubtaskIds(child, out);
  return out;
}
export function flattenSubtasks(list, prefix = "", out = []) {
  for (const node of list || []) {
    if (!node || !node.id) continue;
    const label = prefix ? `${prefix} / ${node.text}` : node.text;
    out.push({ id: node.id, text: node.text, label, done: !!node.done });
    flattenSubtasks(subtaskChildren(node), label, out);
  }
  return out;
}
export function countSubtaskTree(list) {
  let total = 0;
  let done = 0;
  const walk = (nodes) => {
    for (const node of nodes || []) {
      if (!node || !node.id) continue;
      total += 1;
      if (node.done) done += 1;
      walk(subtaskChildren(node));
    }
  };
  walk(list);
  return { total, done };
}
export function hasSubtasks(p) {
  return projectSubtasks(p).length > 0;
}

// Blockers
export function isBlockerOpen(b) {
  return !!b && b.status !== "resolved";
}
export function openBlockersFromList(list, ref = {}) {
  return (list || []).filter((b) => {
    if (!isBlockerOpen(b)) return false;
    if (ref.projectId && b.projectId === ref.projectId) return true;
    if (ref.todoId && b.todoId === ref.todoId) return true;
    return false;
  });
}

export function syncProjectFromSubtasks(project, options = {}) {
  if (!project) return project;
  const subs = projectSubtasks(project);
  if (!subs.length) {
    const next = { ...project };
    if (Array.isArray(project.subtasks) && project.subtasks.length === 0) next.subtasks = [];
    return next;
  }
  const { total, done: doneCount } = countSubtaskTree(subs);
  const progress = total ? Math.round((doneCount / total) * 100) : 0;
  let status = project.status || "未开始";
  const blockerSource = Array.isArray(options.blockers) ? options.blockers : (state?.blockers || []);
  const blocked = !options.forceComplete && openBlockersFromList(blockerSource, { projectId: project.id }).length > 0;
  if (total > 0 && doneCount === total) {
    if (blocked) {
      if (status === "已完成" || status === "未开始") status = "进行中";
    } else {
      status = "已完成";
    }
  } else if (status === "已完成") {
    status = doneCount === 0 ? "未开始" : "进行中";
  } else if (status === "未开始" && doneCount > 0) {
    status = "进行中";
  }
  return { ...project, subtasks: subs, progress, status };
}

export function payloadFrom(s) {
  return {
    updatedAt: s.updatedAt,
    projects: s.projects || [],
    events: s.events || [],
    todos: s.todos || [],
    blockers: s.blockers || [],
    memos: s.memos || [],
    ledgerTags: s.ledgerTags || [],
    ledger: s.ledger && typeof s.ledger === "object" ? s.ledger : {},
    contacts: s.contacts || [],
    wiki: {
      categories: s.wiki?.categories || [],
      pages: s.wiki?.pages || []
    },
    deletedIds: s.deletedIds || []
  };
}

export function mergeStores(cloud, local) {
  const deleted = new Set([...(cloud?.deletedIds || []), ...(local?.deletedIds || [])]);
  const mergeRecord = (prev, item) => {
    const useItem = (item.updatedAt || "") > (prev.updatedAt || "");
    const winner = useItem ? item : prev;
    const other = useItem ? prev : item;
    const merged = { ...winner };
    if (merged.done == null && other.done != null) merged.done = other.done;
    for (const k of [
      "text", "title", "name", "date", "workTitle", "detail", "body",
      "note", "url", "path", "sha", "category", "summary", "wikiId",
      "projectId", "subtaskId", "todoId", "location", "description",
      "status", "createdAt", "department", "role", "phone", "channel",
      "scope", "scenario", "estimatedDays", "categoryId", "parentId"
    ]) {
      if ((merged[k] == null || merged[k] === "") && other[k]) merged[k] = other[k];
    }
    if (merged.size == null && other.size != null) merged.size = other.size;
    if (merged.pinned == null && other.pinned != null) merged.pinned = other.pinned;

    if (winner.manualEdited || other.manualEdited) {
      const editedSide = winner.manualEdited && other.manualEdited
        ? (((winner.editedAt || winner.updatedAt || "") >= (other.editedAt || other.updatedAt || "")) ? winner : other)
        : (winner.manualEdited ? winner : other);
      merged.manualEdited = true;
      merged.text = editedSide.text;
      if (editedSide.editedAt) merged.editedAt = editedSide.editedAt;
    }
    if ((other.autoSyncedAt || "") > (merged.autoSyncedAt || "")) {
      if (other.autoText != null) merged.autoText = other.autoText;
      merged.autoSyncedAt = other.autoSyncedAt;
      if (other.sourceKey) merged.sourceKey = other.sourceKey;
    } else if (merged.autoText == null && other.autoText != null) {
      merged.autoText = other.autoText;
      if (other.autoSyncedAt) merged.autoSyncedAt = other.autoSyncedAt;
    }
    if ((other.orderAt || "") > (merged.orderAt || "")) {
      if (other.order != null) { merged.order = other.order; merged.orderAt = other.orderAt; }
    } else if (merged.order == null && other.order != null) {
      merged.order = other.order;
      if (other.orderAt != null) merged.orderAt = other.orderAt;
    }
    if ((other.archivedAt || "") > (merged.archivedAt || "")) {
      if (other.archived != null) { merged.archived = other.archived; merged.archivedAt = other.archivedAt; }
    } else if (merged.archived == null && other.archived != null) {
      merged.archived = other.archived;
      if (other.archivedAt != null) merged.archivedAt = other.archivedAt;
    }
    if (Array.isArray(winner.tags)) {
      merged.tags = winner.tags.filter((id) => id && !deleted.has(id));
    } else if (Array.isArray(other.tags)) {
      merged.tags = other.tags.filter((id) => id && !deleted.has(id));
    }
    if (Array.isArray(winner.subtasks) || Array.isArray(other.subtasks)) {
      merged.subtasks = mergeList(winner.subtasks || [], other.subtasks || []);
    }
    if (Array.isArray(winner.children) || Array.isArray(other.children)) {
      merged.children = mergeList(winner.children || [], other.children || []);
    }
    if ((other.resolvedAt || "") > (merged.resolvedAt || "")) {
      merged.resolvedAt = other.resolvedAt;
      if (other.status) merged.status = other.status;
    } else if (merged.resolvedAt == null && other.resolvedAt != null) {
      merged.resolvedAt = other.resolvedAt;
    }
    if (other.resolution || winner.resolution) {
      const wr = winner.resolution || null;
      const orr = other.resolution || null;
      if (!wr) merged.resolution = orr;
      else if (!orr) merged.resolution = wr;
      else {
        const useOtherRes = (orr.updatedAt || orr.resolvedAt || "") > (wr.updatedAt || wr.resolvedAt || "");
        const resWinner = useOtherRes ? orr : wr;
        const resOther = useOtherRes ? wr : orr;
        merged.resolution = { ...resWinner };
        if (!merged.resolution.note && resOther.note) merged.resolution.note = resOther.note;
        if (!merged.resolution.result && resOther.result) merged.resolution.result = resOther.result;
        if (!merged.resolution.resolvedAt && resOther.resolvedAt) merged.resolution.resolvedAt = resOther.resolvedAt;
      }
    }
    return merged;
  };

  const mergeList = (baseList, otherList) => {
    const map = new Map();
    for (const item of baseList || []) if (item && item.id && !deleted.has(item.id)) map.set(item.id, item);
    for (const item of otherList || []) {
      if (!item || !item.id || deleted.has(item.id)) continue;
      const prev = map.get(item.id);
      if (!prev) map.set(item.id, item);
      else map.set(item.id, mergeRecord(prev, item));
    }
    return [...map.values()];
  };

  const cloudTime = cloud?.updatedAt || "";
  const localTime = local?.updatedAt || "";
  const cloudFirst = !localTime || cloudTime >= localTime;
  const first = cloudFirst ? cloud : local;
  const second = cloudFirst ? local : cloud;

  const blockers = mergeList(first?.blockers || [], second?.blockers || []);
  const memos = mergeList(first?.memos || [], second?.memos || []);
  const ledgerTags = mergeList(first?.ledgerTags || [], second?.ledgerTags || []);
  const contacts = mergeList(first?.contacts || [], second?.contacts || []);
  const wikiCategories = mergeList(first?.wiki?.categories || [], second?.wiki?.categories || []);
  const wikiPages = mergeList(first?.wiki?.pages || [], second?.wiki?.pages || []);

  const mergeLedgerMap = (leftMap, rightMap) => {
    const out = {};
    const keys = new Set([
      ...Object.keys(leftMap && typeof leftMap === "object" ? leftMap : {}),
      ...Object.keys(rightMap && typeof rightMap === "object" ? rightMap : {})
    ]);
    for (const key of keys) {
      const left = leftMap?.[key];
      const right = rightMap?.[key];
      if (!left) { out[key] = right; continue; }
      if (!right) { out[key] = left; continue; }
      const notesSide = ((right.notesUpdatedAt || "") > (left.notesUpdatedAt || "")) ? right : left;
      const stamp = ((left.updatedAt || "") >= (right.updatedAt || "")) ? (left.updatedAt || right.updatedAt) : (right.updatedAt || left.updatedAt);
      out[key] = {
        ...(((right.updatedAt || "") > (left.updatedAt || "")) ? right : left),
        notes: notesSide.notes ?? "",
        notesUpdatedAt: notesSide.notesUpdatedAt || "",
        workRecords: mergeList(left.workRecords || [], right.workRecords || []),
        files: mergeList(left.files || [], right.files || []),
        links: mergeList(left.links || [], right.links || []),
        updatedAt: stamp || nowStamp()
      };
    }
    return out;
  };

  return {
    updatedAt: cloudTime >= localTime ? cloudTime : localTime,
    projects: mergeList(first?.projects, second?.projects).map((p) => syncProjectFromSubtasks(p, { blockers })),
    events: mergeList(first?.events, second?.events),
    todos: mergeList(first?.todos, second?.todos),
    blockers,
    memos,
    ledgerTags,
    ledger: mergeLedgerMap(first?.ledger, second?.ledger),
    contacts,
    wiki: { categories: wikiCategories, pages: wikiPages },
    deletedIds: [...deleted]
  };
}

export const state = mergeStores(SEED, readLocal());

export function saveStore(touched, options = {}) {
  if (!options.keepStamp) {
    const stamp = nowStamp();
    state.updatedAt = stamp;
    if (touched && touched.id) touched.updatedAt = stamp;
  }
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payloadFrom(state)));
  } catch {}
  if (!options.silent && pushScheduler) pushScheduler();
}

export function applyState(next, options = {}) {
  state.updatedAt = next.updatedAt;
  state.projects = next.projects || [];
  state.events = next.events || [];
  state.todos = next.todos || [];
  state.blockers = Array.isArray(next.blockers) ? next.blockers : [];
  state.memos = Array.isArray(next.memos) ? next.memos : [];
  state.ledgerTags = Array.isArray(next.ledgerTags) ? next.ledgerTags : [];
  state.ledger = next.ledger && typeof next.ledger === "object" ? next.ledger : {};
  state.contacts = Array.isArray(next.contacts) ? next.contacts : [];
  state.wiki = {
    categories: Array.isArray(next.wiki?.categories) ? next.wiki.categories : [],
    pages: Array.isArray(next.wiki?.pages) ? next.wiki.pages : []
  };
  state.deletedIds = Array.isArray(next.deletedIds) ? next.deletedIds : [];
  saveStore(null, { keepStamp: true, silent: options.silent !== false });
}

// Common selectors & accessors
export const isArchived = (p) => !!p && p.archived === true;
export const sortProjects = (list) => list.slice().sort((a, b) => a.start === b.start
  ? String(a.name || "").localeCompare(String(b.name || ""), "zh-Hans")
  : a.start < b.start ? -1 : 1);

export function activeProjects() {
  return sortProjects(state.projects.filter((p) => !isArchived(p)));
}
export function archivedProjects() {
  return state.projects.filter(isArchived).slice().sort((a, b) => {
    const ta = String(a.archivedAt || a.updatedAt || "");
    const tb = String(b.archivedAt || b.updatedAt || "");
    if (ta !== tb) return tb.localeCompare(ta);
    return String(a.name || "").localeCompare(String(b.name || ""), "zh-Hans");
  });
}

export function ensureBlockersArray() {
  if (!Array.isArray(state.blockers)) state.blockers = [];
  return state.blockers;
}
export function openBlockersFor(ref = {}) {
  return openBlockersFromList(ensureBlockersArray(), ref);
}
export function blockersFor(ref = {}) {
  return ensureBlockersArray().filter((b) => {
    if (ref.projectId && b.projectId === ref.projectId) return true;
    if (ref.todoId && b.todoId === ref.todoId) return true;
    return false;
  }).slice().sort((a, b) => {
    const ao = isBlockerOpen(a) ? 0 : 1;
    const bo = isBlockerOpen(b) ? 0 : 1;
    if (ao !== bo) return ao - bo;
    return String(b.updatedAt || b.createdAt || "").localeCompare(String(a.updatedAt || a.createdAt || ""));
  });
}

export function ensureMemosArray() {
  if (!Array.isArray(state.memos)) state.memos = [];
  return state.memos;
}
export function ensureLedgerTagsArray() {
  if (!Array.isArray(state.ledgerTags)) state.ledgerTags = [];
  return state.ledgerTags;
}
export function ensureLedgerMap() {
  if (!state.ledger || typeof state.ledger !== "object") state.ledger = {};
  return state.ledger;
}
export function ensureProjectLedger(projectId) {
  const map = ensureLedgerMap();
  if (!map[projectId] || typeof map[projectId] !== "object") {
    map[projectId] = {
      updatedAt: nowStamp(),
      notes: "",
      notesUpdatedAt: "",
      workRecords: [],
      files: [],
      links: []
    };
  } else {
    if (!Array.isArray(map[projectId].workRecords)) map[projectId].workRecords = [];
    if (!Array.isArray(map[projectId].files)) map[projectId].files = [];
    if (!Array.isArray(map[projectId].links)) map[projectId].links = [];
    if (map[projectId].notes == null) map[projectId].notes = "";
  }
  return map[projectId];
}
export function saveProjectLedger(projectId, options = {}) {
  const entry = ensureProjectLedger(projectId);
  entry.updatedAt = nowStamp();
  state.updatedAt = entry.updatedAt;
  saveStore(null, { keepStamp: true, silent: !!options.silent });
}

export function ensureContactsArray() {
  if (!Array.isArray(state.contacts)) state.contacts = [];
  return state.contacts;
}
export function ensureWiki() {
  if (!state.wiki || typeof state.wiki !== "object") state.wiki = { categories: [], pages: [] };
  if (!Array.isArray(state.wiki.categories)) state.wiki.categories = [];
  if (!Array.isArray(state.wiki.pages)) state.wiki.pages = [];
  return state.wiki;
}

export function projectLabel(id) {
  if (!id) return "";
  const p = state.projects.find((x) => x.id === id);
  return p ? renderWorkPlain(p.name, p) : "（已删除项目）";
}
export function todoLabel(id) {
  if (!id) return "";
  const t = state.todos.find((x) => x.id === id);
  return t ? renderWorkPlain(t.text, t) : "（已删除待办）";
}
export function contactById(id) {
  return ensureContactsArray().find((c) => c.id === id) || null;
}
export function wikiPageById(id) {
  return ensureWiki().pages.find((p) => p.id === id) || null;
}
export function wikiCategoryName(id) {
  if (!id) return "未分类";
  const cat = ensureWiki().categories.find((c) => c.id === id);
  return cat ? cat.name : "未分类";
}

export function sortTodosForDay(list) {
  const indexed = (list || []).map((t, i) => ({ t, i }));
  indexed.sort((a, b) => {
    const da = Number(!!a.t.done);
    const db = Number(!!b.t.done);
    if (da !== db) return da - db;
    if (!a.t.done && !b.t.done) {
      const oa = Number.isFinite(a.t.order) ? a.t.order : a.i + 1e9;
      const ob = Number.isFinite(b.t.order) ? b.t.order : b.i + 1e9;
      if (oa !== ob) return oa - ob;
    }
    return a.i - b.i;
  });
  return indexed.map((x) => x.t);
}

export function ensureDayTodoOrders(date) {
  const open = sortTodosForDay(state.todos.filter((t) => t.date === date && !t.done));
  if (!open.length || open.every((t) => Number.isFinite(t.order))) return false;
  const stamp = nowStamp();
  const orderMap = new Map(open.map((t, i) => [t.id, i]));
  state.todos = state.todos.map((t) => {
    if (!orderMap.has(t.id) || Number.isFinite(t.order)) return t;
    return { ...t, order: orderMap.get(t.id), orderAt: t.orderAt || stamp };
  });
  return true;
}

export function nextTodoOrder(date) {
  ensureDayTodoOrders(date);
  const open = state.todos.filter((t) => t.date === date && !t.done);
  const orders = open.map((t) => t.order).filter((n) => Number.isFinite(n));
  return orders.length ? Math.max(...orders) + 1 : open.length;
}

export function itemsOnDate(iso) {
  const projects = activeProjects().filter((p) => p.start <= iso && iso <= p.end);
  const events = state.events.filter((e) => e.date === iso).sort((a, b) => a.start - b.start);
  const todos = sortTodosForDay(state.todos.filter((t) => t.date === iso));
  return { projects, events, todos };
}

export function historicalOpenTodos() {
  const today = todayIso();
  return state.todos
    .filter((t) => !t.done && t.date && t.date < today)
    .slice()
    .sort((a, b) => (b.date || "").localeCompare(a.date || ""));
}

export function removeItem(kind, id) {
  state[kind] = (state[kind] || []).filter((item) => item.id !== id);
  if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
  saveStore();
  requestRender();
}

export function addTodoQuick({ date, workTitle, detail, projectId, subtaskId, wikiId }) {
  const targetDate = date || todayIso();
  const wt = String(workTitle || "").trim();
  const dt = String(detail || "").trim();
  const text = wt && dt ? `[${wt}] ${dt}` : (wt ? `[${wt}]` : dt);
  if (!text) return null;
  const stamp = nowStamp();
  const item = {
    id: newId("t"),
    date: targetDate,
    text,
    done: false,
    order: nextTodoOrder(targetDate),
    orderAt: stamp,
    updatedAt: stamp
  };
  if (wt) item.workTitle = wt;
  if (dt) item.detail = dt;
  if (projectId) item.projectId = projectId;
  if (subtaskId) item.subtaskId = subtaskId;
  if (wikiId) item.wikiId = wikiId;
  state.todos.push(item);
  saveStore(item);
  requestRender();
  return item;
}

export function exportBackupJson() {
  const data = JSON.stringify(payloadFrom(state), null, 2) + "\n";
  const blob = new Blob([data], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `workbench-backup-${todayIso()}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function importBackupJson(rawText) {
  const parsed = JSON.parse(rawText);
  if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.projects)) {
    throw new Error("备份文件格式不正确（缺少 projects 字段）。");
  }
  const merged = mergeStores(parsed, payloadFrom(state));
  merged.updatedAt = nowStamp();
  applyState(merged, { silent: false });
  requestRender();
}
