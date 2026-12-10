import { $, todayIso, formatLong } from "./utils.js";
import {
  BOARD_IDS, BOARD_STORAGE_KEY, THEME_KEY,
  state, ui, activeProjects, ensureWiki, ensureContactsArray, ensureMemosArray,
  registerRenderAll
} from "./state.js";
import { bindSyncEvents, refreshFromCloud } from "./sync.js";
import { renderKpiStrip, bindKpiEvents } from "./modules/kpi.js";
import { renderProjects, fillSubtaskDialog, closeSubtaskDialog, openProjectDialog, setProjectsNavigator, bindProjectEvents } from "./modules/projects.js";
import { renderCalendar, renderEventsPanel, bindCalendarEvents } from "./modules/calendar.js";
import { renderTodosPanel, closeTodoMoreMenus, bindTodoEvents } from "./modules/todos.js";
import { renderBlockersArchive, refreshBlockerListDialog, bindBlockerEvents } from "./modules/blockers.js";
import { renderLedger, loadStoredLedgerSelection, persistLedgerSelection, setLedgerNavigator, bindLedgerEvents } from "./modules/ledger.js";
import { renderWiki, loadStoredWikiSelection, persistWikiSelection, setCreateProjectFromWikiHandler, bindWikiEvents } from "./modules/wiki.js";
import { renderMemos, setMemoDrawerOpen, toggleMemoDrawer, setMemoNavigator, bindMemoEvents } from "./memo.js";
import { openCommandPalette, setSearchNavigator, bindSearchEvents } from "./search.js";

function loadStoredBoard() {
  try {
    const raw = (localStorage.getItem(BOARD_STORAGE_KEY) || "").trim();
    if (BOARD_IDS.includes(raw)) return raw;
  } catch {}
  return "workbench";
}

function applyTheme(theme) {
  const mode = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", mode);
  try { localStorage.setItem(THEME_KEY, mode); } catch {}
  const btn = $("themeToggleBtn");
  if (btn) {
    btn.textContent = mode === "dark" ? "☀" : "☾";
    btn.title = mode === "dark" ? "切换到浅色模式" : "切换到深色模式";
  }
}

function initTheme() {
  let saved = "";
  try { saved = localStorage.getItem(THEME_KEY) || ""; } catch {}
  if (!saved && window.matchMedia?.("(prefers-color-scheme: dark)").matches) saved = "dark";
  applyTheme(saved || "light");
}

function setSidebarOpen(open) {
  document.body.classList.toggle("sidebar-open", !!open);
}

function syncNavActiveStates() {
  const board = ui.activeBoard;
  document.querySelectorAll("#boardTabs [data-board]").forEach((btn) => {
    btn.setAttribute("aria-selected", btn.getAttribute("data-board") === board ? "true" : "false");
  });
  const activeSideKey = ui.memoOpen
    ? "memo"
    : (board === "wiki" && ui.wikiMode === "contacts" ? "contacts" : board);
  document.querySelectorAll("#sidebarNav [data-side-nav]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-side-nav") === activeSideKey);
  });
}

export function navigateTo(board, targetId = null, options = {}) {
  const next = BOARD_IDS.includes(board) ? board : "workbench";
  ui.activeBoard = next;
  if (next === "ledger" && targetId) {
    persistLedgerSelection(targetId);
  } else if (next === "wiki") {
    if (targetId === "contacts") {
      ui.wikiMode = "contacts";
    } else {
      ui.wikiMode = "guides";
      if (targetId) persistWikiSelection(targetId);
    }
  }
  setSidebarOpen(false);
  applyShell(options);
  if (!options.skipRender) renderAll();
}

function applyShell(options = {}) {
  const board = ui.activeBoard;
  $("workbenchView").hidden = board !== "workbench";
  $("ledgerView").hidden = board !== "ledger";
  $("wikiView").hidden = board !== "wiki";
  syncNavActiveStates();

  try { localStorage.setItem(BOARD_STORAGE_KEY, board); } catch {}
  if (!options.skipHash) {
    let hash = `#${board}`;
    if (board === "ledger" && ui.selectedLedgerProjectId) hash = `#ledger/${ui.selectedLedgerProjectId}`;
    else if (board === "wiki" && ui.wikiMode === "contacts") hash = "#wiki/contacts";
    else if (board === "wiki" && ui.selectedWikiPageId) hash = `#wiki/${ui.selectedWikiPageId}`;
    if (location.hash !== hash) history.replaceState(null, "", hash);
  }
}

function parseHashRoute() {
  const raw = (location.hash || "").replace(/^#/, "");
  if (!raw) return { board: loadStoredBoard(), targetId: null };
  if (raw === "memo") return { board: loadStoredBoard(), targetId: null, openMemo: true };
  const [rawBoard, ...rest] = raw.split("/");
  const board = rawBoard === "projects" ? "ledger" : rawBoard;
  const targetId = rest.join("/") || null;
  if (BOARD_IDS.includes(board)) return { board, targetId };
  return { board: loadStoredBoard(), targetId: null };
}

function renderHeaderAndBadges() {
  if ($("todayLabel")) $("todayLabel").textContent = formatLong(todayIso());
  if ($("navCountWorkbench")) $("navCountWorkbench").textContent = String(activeProjects().length);
  if ($("navCountLedger")) $("navCountLedger").textContent = String((state.projects || []).length);
  if ($("navCountWiki")) $("navCountWiki").textContent = String(ensureWiki().pages.length);
  if ($("navCountContacts")) $("navCountContacts").textContent = String(ensureContactsArray().length);
  if ($("navCountMemos")) $("navCountMemos").textContent = String(ensureMemosArray().length);
  syncNavActiveStates();
}

export function renderAll() {
  renderHeaderAndBadges();
  if (ui.activeBoard === "ledger") {
    renderLedger();
  } else if (ui.activeBoard === "wiki") {
    renderWiki();
  } else {
    renderKpiStrip();
    renderProjects();
    renderCalendar();
    renderEventsPanel();
    renderTodosPanel();
    renderBlockersArchive();
  }
  if (ui.memoOpen) renderMemos();
  if (ui.subtaskDialogProjectId && $("subtaskDialog")?.open) {
    if (!fillSubtaskDialog(ui.subtaskDialogProjectId)) closeSubtaskDialog();
  }
  if (ui.blockerListContext && $("blockerListDialog")?.open) refreshBlockerListDialog();
}

function init() {
  registerRenderAll(renderAll);
  setProjectsNavigator(navigateTo);
  setLedgerNavigator(navigateTo);
  setMemoNavigator(navigateTo);
  setSearchNavigator(navigateTo);
  setCreateProjectFromWikiHandler((page) => {
    navigateTo("workbench");
    openProjectDialog(null, page);
  });

  initTheme();
  $("themeToggleBtn")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  $("openSidebarBtn")?.addEventListener("click", () => setSidebarOpen(true));
  $("closeSidebarBtn")?.addEventListener("click", () => setSidebarOpen(false));
  $("memoBackdrop")?.addEventListener("click", () => setSidebarOpen(false));

  $("boardTabs")?.addEventListener("click", (e) => {
    const tab = e.target.closest("[data-board]");
    if (tab) navigateTo(tab.getAttribute("data-board"));
  });

  $("sidebarNav")?.addEventListener("click", (e) => {
    const item = e.target.closest("[data-side-nav]");
    if (!item) return;
    const key = item.getAttribute("data-side-nav");
    if (key === "memo") {
      setSidebarOpen(false);
      toggleMemoDrawer();
      syncNavActiveStates();
      return;
    }
    if (key === "contacts") {
      navigateTo("wiki", "contacts");
      return;
    }
    navigateTo(key);
  });

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openCommandPalette();
      return;
    }
    if (e.key === "Escape") {
      closeTodoMoreMenus();
      setSidebarOpen(false);
      if (ui.memoOpen && !document.querySelector("dialog[open]")) {
        setMemoDrawerOpen(false);
        syncNavActiveStates();
      }
    }
  });

  bindSyncEvents();
  bindKpiEvents();
  bindProjectEvents();
  bindCalendarEvents();
  bindTodoEvents();
  bindBlockerEvents();
  bindLedgerEvents();
  bindWikiEvents();
  bindMemoEvents();
  bindSearchEvents();

  ui.selectedLedgerProjectId = loadStoredLedgerSelection();
  ui.selectedWikiPageId = loadStoredWikiSelection();

  const initial = parseHashRoute();
  navigateTo(initial.board, initial.targetId, { skipRender: true });
  if (initial.openMemo) setMemoDrawerOpen(true);

  window.addEventListener("hashchange", () => {
    const r = parseHashRoute();
    navigateTo(r.board, r.targetId, { skipHash: true });
    if (r.openMemo) setMemoDrawerOpen(true);
  });

  renderAll();
  refreshFromCloud();
}

init();
