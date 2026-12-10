import { $, escapeHtml, nowStamp, newId, formatShortStamp, todayIso, showToast } from "./utils.js";
import { state, ui, ensureMemosArray, saveStore, removeItem, addTodoQuick, requestRender } from "./state.js";
import { openWikiPageEditor } from "./modules/wiki.js";

let navigateCallback = null;
export function setMemoNavigator(fn) {
  navigateCallback = fn;
}

function sortMemos(list) {
  return (list || []).slice().sort((a, b) => String(b.updatedAt || b.createdAt || "").localeCompare(String(a.updatedAt || a.createdAt || "")));
}

export function resetMemoForm() {
  ui.editingMemoId = null;
  if ($("memoTitle")) $("memoTitle").value = "";
  if ($("memoBody")) $("memoBody").value = "";
  if ($("memoFormError")) $("memoFormError").textContent = "";
  if ($("memoSubmitBtn")) $("memoSubmitBtn").textContent = "添加备忘";
  if ($("cancelMemoEdit")) $("cancelMemoEdit").hidden = true;
}

export function openMemoEditor(memo) {
  if (!memo) return;
  ui.editingMemoId = memo.id;
  $("memoTitle").value = memo.title || "";
  $("memoBody").value = memo.body || "";
  $("memoFormError").textContent = "";
  $("memoSubmitBtn").textContent = "保存修改";
  $("cancelMemoEdit").hidden = false;
  $("memoBody")?.focus();
}

export function setMemoDrawerOpen(open) {
  ui.memoOpen = !!open;
  document.body.classList.toggle("memo-open", ui.memoOpen);
  const sideBtn = $("memoSidebarBtn");
  if (sideBtn) {
    sideBtn.setAttribute("aria-pressed", ui.memoOpen ? "true" : "false");
  }
  if (ui.memoOpen) {
    renderMemos();
    setTimeout(() => $("memoBody")?.focus(), 160);
  }
}

export function toggleMemoDrawer() {
  setMemoDrawerOpen(!ui.memoOpen);
}

export function renderMemos() {
  const listEl = $("memoList");
  const summary = $("memoSummary");
  if (!listEl || !summary) return;
  const memos = sortMemos(ensureMemosArray());
  summary.textContent = memos.length ? `共 ${memos.length} 条 · 最近更新优先` : "随手记下想法、提醒与零碎事项";
  listEl.innerHTML = memos.length ? memos.map((m) => `
    <article class="memo-item" data-memo-id="${m.id}">
      ${m.title ? `<h3>${escapeHtml(m.title)}</h3>` : `<h3 style="color:var(--ink-3);font-weight:600;">无标题备忘</h3>`}
      <p class="memo-item-body">${escapeHtml(m.body || "")}</p>
      <div class="memo-item-meta">更新于 ${escapeHtml(formatShortStamp(m.updatedAt || m.createdAt) || "—")}</div>
      <div class="memo-item-actions">
        <button class="btn tiny" type="button" data-memo-to-todo="${m.id}">转今日待办</button>
        <button class="btn tiny" type="button" data-memo-to-wiki="${m.id}">转 Wiki 草稿</button>
        <button class="btn tiny" type="button" data-edit-memo="${m.id}">编辑</button>
        <button class="btn tiny danger" type="button" data-del-memo="${m.id}">删除</button>
      </div>
    </article>
  `).join("") : `<div class="list-empty" style="margin:0;">还没有备忘，在上方写下第一条吧。</div>`;
}

export function bindMemoEvents() {
  $("memoClip")?.addEventListener("click", toggleMemoDrawer);
  $("closeMemoDrawer")?.addEventListener("click", () => { setMemoDrawerOpen(false); requestRender(); });
  $("memoBackdrop")?.addEventListener("click", () => { setMemoDrawerOpen(false); requestRender(); });
  $("cancelMemoEdit")?.addEventListener("click", resetMemoForm);

  $("memoForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const title = ($("memoTitle").value || "").trim();
    const body = ($("memoBody").value || "").trim();
    if (!body) { $("memoFormError").textContent = "请填写备忘内容。"; return; }
    $("memoFormError").textContent = "";
    const stamp = nowStamp();
    if (ui.editingMemoId) {
      let touched = null;
      state.memos = ensureMemosArray().map((m) => {
        if (m.id !== ui.editingMemoId) return m;
        touched = { ...m, title, body, updatedAt: stamp };
        if (!touched.title) delete touched.title;
        return touched;
      });
      if (touched) { state.updatedAt = stamp; saveStore(touched, { keepStamp: true }); }
    } else {
      const item = { id: newId("m"), body, createdAt: stamp, updatedAt: stamp };
      if (title) item.title = title;
      ensureMemosArray().push(item);
      saveStore(item);
    }
    resetMemoForm();
    renderMemos();
    showToast("备忘已保存");
  });

  $("memoList")?.addEventListener("click", (e) => {
    const editM = e.target.closest("[data-edit-memo]");
    if (editM) {
      const m = ensureMemosArray().find((x) => x.id === editM.getAttribute("data-edit-memo"));
      if (m) openMemoEditor(m);
      return;
    }
    const delM = e.target.closest("[data-del-memo]");
    if (delM) {
      const id = delM.getAttribute("data-del-memo");
      if (!confirm("确定删除这条备忘？")) return;
      removeItem("memos", id);
      if (ui.editingMemoId === id) resetMemoForm();
      renderMemos();
      return;
    }
    const toTodo = e.target.closest("[data-memo-to-todo]");
    if (toTodo) {
      const m = ensureMemosArray().find((x) => x.id === toTodo.getAttribute("data-memo-to-todo"));
      if (!m) return;
      const firstLine = String(m.body || "").split("\n")[0].slice(0, 80);
      addTodoQuick({ date: todayIso(), workTitle: m.title || "备忘", detail: firstLine });
      showToast("已转为今日待办");
      return;
    }
    const toWiki = e.target.closest("[data-memo-to-wiki]");
    if (toWiki) {
      const m = ensureMemosArray().find((x) => x.id === toWiki.getAttribute("data-memo-to-wiki"));
      if (!m) return;
      setMemoDrawerOpen(false);
      navigateCallback?.("wiki");
      openWikiPageEditor(null, { title: m.title || "未命名流程", body: m.body || "" });
    }
  });
}
