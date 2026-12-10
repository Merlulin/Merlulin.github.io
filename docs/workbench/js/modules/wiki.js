import {
  $, escapeHtml, nowStamp, newId, formatShortStamp, renderMarkdown,
  safeUploadFileName, formatFileSize, showToast, copyText
} from "../utils.js";
import {
  WIKI_SELECTION_KEY, RECOMMENDED_WIKI_CATEGORIES,
  state, ui, ensureWiki, ensureContactsArray, contactById, wikiCategoryName,
  saveStore, requestRender, addTodoQuick
} from "../state.js";
import { getToken, openSyncSettings, putRepoFile, deleteRepoFile, publicFileUrl, bytesToBase64, setSyncStatus } from "../sync.js";

let createProjectFromWikiHandler = null;
export function setCreateProjectFromWikiHandler(fn) {
  createProjectFromWikiHandler = fn;
}

export function loadStoredWikiSelection() {
  try { return (localStorage.getItem(WIKI_SELECTION_KEY) || "").trim() || null; } catch { return null; }
}
export function persistWikiSelection(id) {
  ui.selectedWikiPageId = id || null;
  try {
    if (ui.selectedWikiPageId) localStorage.setItem(WIKI_SELECTION_KEY, ui.selectedWikiPageId);
    else localStorage.removeItem(WIKI_SELECTION_KEY);
  } catch {}
}

// Folder tree helpers
function sortCategories(list) {
  return (list || []).slice().sort((a, b) => {
    const oa = Number.isFinite(a.order) ? a.order : 1e9;
    const ob = Number.isFinite(b.order) ? b.order : 1e9;
    if (oa !== ob) return oa - ob;
    return String(a.name || "").localeCompare(String(b.name || ""), "zh-Hans");
  });
}

function sortPages(list) {
  return (list || []).slice().sort((a, b) => {
    const pa = a.pinned ? 0 : 1;
    const pb = b.pinned ? 0 : 1;
    if (pa !== pb) return pa - pb;
    return String(b.updatedAt || b.createdAt || "").localeCompare(String(a.updatedAt || a.createdAt || ""));
  });
}

function validParentId(cat, catMap) {
  const pid = cat?.parentId || "";
  if (!pid || pid === cat.id || !catMap.has(pid)) return "";
  // Guard against accidental cycle
  let cur = catMap.get(pid);
  let hops = 0;
  while (cur && hops < 10) {
    if (cur.id === cat.id) return "";
    cur = cur.parentId ? catMap.get(cur.parentId) : null;
    hops++;
  }
  return pid;
}

function folderDepth(id) {
  const cats = ensureWiki().categories;
  const map = new Map(cats.map((c) => [c.id, c]));
  let d = 0, cur = map.get(id), hops = 0;
  while (cur && hops < 10) {
    d++;
    cur = cur.parentId ? map.get(cur.parentId) : null;
    hops++;
  }
  return d;
}

function isDescendantFolder(candidateId, ancestorId) {
  if (!candidateId || !ancestorId) return false;
  if (candidateId === ancestorId) return true;
  const map = new Map(ensureWiki().categories.map((c) => [c.id, c]));
  let cur = map.get(candidateId), hops = 0;
  while (cur && hops < 10) {
    if (cur.parentId === ancestorId) return true;
    cur = cur.parentId ? map.get(cur.parentId) : null;
    hops++;
  }
  return false;
}

function folderPathParts(folderId) {
  if (!folderId) return ["未归档"];
  const map = new Map(ensureWiki().categories.map((c) => [c.id, c]));
  const parts = [];
  let cur = map.get(folderId), hops = 0;
  while (cur && hops < 10) {
    parts.unshift(cur.name || "未命名");
    cur = cur.parentId ? map.get(cur.parentId) : null;
    hops++;
  }
  return parts.length ? parts : ["未归档"];
}

function flatFolderOptions() {
  const cats = sortCategories(ensureWiki().categories);
  const map = new Map(cats.map((c) => [c.id, c]));
  const childrenOf = (pid) => cats.filter((c) => validParentId(c, map) === pid);
  const out = [];
  const walk = (pid, prefix) => {
    for (const c of childrenOf(pid)) {
      const label = prefix ? `${prefix} / ${c.name}` : c.name;
      out.push({ id: c.id, label });
      walk(c.id, label);
    }
  };
  walk("", "");
  return out;
}

function pageSearchHaystack(p) {
  const stepText = (p.steps || []).map((s) => [s.title, s.detail, s.deliverable, s.tip].filter(Boolean).join(" ")).join(" ");
  const contactText = (p.contacts || []).map((ref) => {
    const c = contactById(ref.contactId);
    return [c?.name, c?.department, c?.role, c?.phone, c?.channel, ref.duty].filter(Boolean).join(" ");
  }).join(" ");
  const matText = (p.materials || []).map((m) => [m.name, m.note, m.url].filter(Boolean).join(" ")).join(" ");
  return [
    p.title, p.scenario, p.body, ...folderPathParts(p.categoryId),
    ...(p.tags || []), stepText, contactText, matText
  ].filter(Boolean).join(" ").toLowerCase();
}

const SVG_FOLDER_OPEN = `<svg viewBox="0 0 24 24" fill="currentColor" width="15" height="15"><path d="M2 6a2 2 0 0 1 2-2h5l2 2h9a2 2 0 0 1 2 2v1H3.8a1.5 1.5 0 0 0-1.45 1.13L2 11.5V6zm.82 5h18.36a1 1 0 0 1 .97 1.24l-1.5 6A2 2 0 0 1 18.71 20H5.29a2 2 0 0 1-1.94-1.52l-1.5-6A1 1 0 0 1 2.82 11z"/></svg>`;
const SVG_FOLDER_CLOSED = `<svg viewBox="0 0 24 24" fill="currentColor" width="15" height="15"><path d="M3 5a2 2 0 0 1 2-2h4.6a2 2 0 0 1 1.4.59l1.42 1.41H19a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5z"/></svg>`;
const SVG_DOC = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" width="14" height="14"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>`;

function renderFileTreeRow(p) {
  const active = p.id === ui.selectedWikiPageId;
  const stepCnt = (p.steps || []).length;
  return `
    <div class="tree-file-row${active ? " active" : ""}" data-select-wiki="${p.id}" draggable="true" data-drag-type="page" data-drag-id="${p.id}" role="treeitem" tabindex="0">
      <span class="tree-icon file" aria-hidden="true">${SVG_DOC}</span>
      ${p.pinned ? '<span class="wiki-pin" title="已置顶">★</span>' : ""}
      <span class="tree-label" title="${escapeHtml(p.title || "未命名流程")}">${escapeHtml(p.title || "未命名流程")}</span>
      ${stepCnt ? `<span class="tree-count">${stepCnt}步</span>` : ""}
    </div>
  `;
}

function renderWikiCatalog() {
  const catalog = $("wikiCatalog");
  if (!catalog) return;
  const wiki = ensureWiki();
  const q = ui.wikiSearchQuery.trim().toLowerCase();
  const allPages = sortPages(wiki.pages);
  const matchingPages = q ? allPages.filter((p) => pageSearchHaystack(p).includes(q)) : allPages;

  if (!ui.selectedWikiPageId || !allPages.some((p) => p.id === ui.selectedWikiPageId)) {
    persistWikiSelection((matchingPages[0] || allPages[0])?.id || null);
  }

  const cats = sortCategories(wiki.categories);
  const catMap = new Map(cats.map((c) => [c.id, c]));
  const toggleBtn = $("toggleAllFoldersBtn");
  if (toggleBtn) {
    const anyCollapsed = cats.some((c) => ui.wikiCollapsedFolders.has(c.id)) || ui.wikiCollapsedFolders.has("__uncat__");
    toggleBtn.textContent = anyCollapsed ? "展开" : "折叠";
  }

  if (!cats.length && !allPages.length) {
    catalog.innerHTML = `
      <div class="list-empty" style="margin:6px;padding:18px 12px;">
        <div style="margin-bottom:10px;">目录为空，先建立几个常用业务文件夹吧</div>
        <button type="button" class="btn tiny primary" id="emptySeedFoldersBtn">一键载入推荐目录</button>
      </div>
    `;
    return;
  }

  const countSubtreePages = (folderId) => {
    let n = matchingPages.filter((p) => (p.categoryId || "") === folderId).length;
    for (const c of cats) {
      if (validParentId(c, catMap) === folderId) n += countSubtreePages(c.id);
    }
    return n;
  };

  const renderFolderNode = (cat, depth) => {
    const subFolders = cats.filter((c) => validParentId(c, catMap) === cat.id);
    const files = matchingPages.filter((p) => p.categoryId === cat.id);
    const totalCount = countSubtreePages(cat.id);
    if (q && totalCount === 0 && !String(cat.name || "").toLowerCase().includes(q)) return "";

    const isOpen = q ? true : !ui.wikiCollapsedFolders.has(cat.id);
    const isSel = ui.wikiActiveFolderId === cat.id;
    const canAddSub = depth < 3;
    const childrenHtml = isOpen
      ? `<div class="tree-children">
          ${subFolders.map((sub) => renderFolderNode(sub, depth + 1)).join("")}
          ${files.map(renderFileTreeRow).join("")}
          ${(!subFolders.length && !files.length) ? `<div class="tree-empty-folder">空文件夹（可拖入流程）</div>` : ""}
        </div>`
      : "";

    return `
      <div class="tree-node" data-folder-node="${cat.id}">
        <div class="tree-folder-row${isOpen ? " open" : ""}${isSel ? " selected-folder" : ""}"
             data-toggle-folder="${cat.id}"
             data-drop-folder="${cat.id}"
             draggable="true" data-drag-type="folder" data-drag-id="${cat.id}"
             role="treeitem" aria-expanded="${isOpen ? "true" : "false"}">
          <span class="tree-chevron" aria-hidden="true">▸</span>
          <span class="tree-icon folder" aria-hidden="true">${isOpen ? SVG_FOLDER_OPEN : SVG_FOLDER_CLOSED}</span>
          <span class="tree-label" title="${escapeHtml(cat.name)}">${escapeHtml(cat.name)}</span>
          <span class="tree-count">${totalCount}</span>
          <span class="tree-hover-actions" data-no-toggle>
            <button type="button" class="tree-act-btn" data-new-file-in="${cat.id}" title="在此文件夹新建流程">+</button>
            ${canAddSub ? `<button type="button" class="tree-act-btn" data-new-subfolder="${cat.id}" title="新建子文件夹">📁</button>` : ""}
            <button type="button" class="tree-act-btn" data-quick-rename-folder="${cat.id}" title="重命名文件夹">✎</button>
            <button type="button" class="tree-act-btn danger" data-quick-del-folder="${cat.id}" title="删除文件夹">✕</button>
          </span>
        </div>
        ${childrenHtml}
      </div>
    `;
  };

  const parts = [];

  // 1. Pinned favorites section (when not searching)
  const pinned = matchingPages.filter((p) => p.pinned);
  if (pinned.length && !q) {
    parts.push(`
      <div class="tree-section-label"><span>★ 常用置顶</span><span>${pinned.length}</span></div>
      ${pinned.map(renderFileTreeRow).join("")}
    `);
  }

  // 2. Folder hierarchy
  const rootFolders = cats.filter((c) => validParentId(c, catMap) === "");
  if (rootFolders.length) {
    parts.push(`<div class="tree-section-label"><span>流程目录</span><span>${allPages.length} 篇</span></div>`);
    parts.push(rootFolders.map((c) => renderFolderNode(c, 1)).join(""));
  }

  // 3. Uncategorized folder (always shown if there are uncategorized pages or folders exist so user can drop here)
  const uncatPages = matchingPages.filter((p) => !p.categoryId || !catMap.has(p.categoryId));
  if (uncatPages.length || !q) {
    const uncatOpen = q ? true : !ui.wikiCollapsedFolders.has("__uncat__");
    const isSel = ui.wikiActiveFolderId === "";
    parts.push(`
      <div class="tree-node">
        <div class="tree-folder-row${uncatOpen ? " open" : ""}${isSel ? " selected-folder" : ""}"
             data-toggle-folder="__uncat__"
             data-drop-folder="__uncat__"
             role="treeitem" aria-expanded="${uncatOpen ? "true" : "false"}">
          <span class="tree-chevron" aria-hidden="true">▸</span>
          <span class="tree-icon folder uncat" aria-hidden="true">${uncatOpen ? SVG_FOLDER_OPEN : SVG_FOLDER_CLOSED}</span>
          <span class="tree-label">未归档</span>
          <span class="tree-count">${uncatPages.length}</span>
          <span class="tree-hover-actions" data-no-toggle>
            <button type="button" class="tree-act-btn" data-new-file-in="" title="新建未归档流程">+</button>
          </span>
        </div>
        ${uncatOpen ? `<div class="tree-children">
          ${uncatPages.length ? uncatPages.map(renderFileTreeRow).join("") : `<div class="tree-empty-folder">暂无未归档流程</div>`}
        </div>` : ""}
      </div>
    `);
  }

  if (q && !matchingPages.length) {
    parts.push(`<div class="list-empty" style="margin:6px;padding:14px;">没有匹配的流程指南。</div>`);
  }

  catalog.innerHTML = parts.join("");
}

function renderWikiContactCard(ref) {
  const c = contactById(ref.contactId);
  if (!c) return "";
  const copyInfo = [c.name, c.department, c.phone, c.channel].filter(Boolean).join(" · ");
  return `
    <div class="contact-card">
      <div class="contact-card-top">
        <span class="contact-name">${escapeHtml(c.name)}</span>
        ${c.department ? `<span class="contact-dept">${escapeHtml(c.department)}${c.role ? ` · ${escapeHtml(c.role)}` : ""}</span>` : ""}
      </div>
      <div class="contact-duty">对接事项：${escapeHtml(ref.duty || c.scope || "未注明")}</div>
      ${(c.phone || c.channel) ? `
        <div class="contact-info-line">
          <span>${escapeHtml([c.phone, c.channel].filter(Boolean).join(" ｜ "))}</span>
          <button type="button" class="btn tiny" data-copy-text="${escapeHtml(copyInfo)}" data-copy-label="联系方式">复制</button>
        </div>` : ""}
      ${c.note ? `<div class="contact-note">${escapeHtml(c.note)}</div>` : ""}
    </div>
  `;
}

function renderWikiDetail() {
  const detail = $("wikiDetail");
  if (!detail) return;
  const wiki = ensureWiki();
  const page = wiki.pages.find((p) => p.id === ui.selectedWikiPageId) || null;
  if (!page) {
    const hasCats = wiki.categories.length > 0;
    detail.innerHTML = `
      <div class="wiki-empty-hero">
        <h3>按文件夹整理共性流程，随时速查“做什么、找谁办”</h3>
        <p>左侧支持多级文件夹目录与拖拽归档。将高频工作（如专家费用结算、师资培训筹办、校内外报销、合同盖章等）拆解为标准步骤与对接人卡片，之后可直接一键套用流程新建项目。</p>
        <div class="head-actions" style="justify-content:center;">
          <button type="button" class="btn primary" id="emptyAddWikiBtn">新增第一篇流程指南</button>
          ${!hasCats ? `<button type="button" class="btn" id="seedWikiCatsBtn">载入推荐目录</button>` : ""}
        </div>
      </div>
    `;
    return;
  }

  const breadcrumbHtml = folderPathParts(page.categoryId)
    .map((part) => `<span>${escapeHtml(part)}</span>`)
    .join(`<span class="wiki-breadcrumb-sep">›</span>`);
  const folderOpts = flatFolderOptions();
  const moveSelectHtml = `
    <select class="wiki-move-select" data-quick-move-wiki="${page.id}" aria-label="归档至文件夹" title="快速归档移动到指定文件夹">
      <option value=""${!page.categoryId ? " selected" : ""}>📁 未归档</option>
      ${folderOpts.map((o) => `<option value="${o.id}"${o.id === page.categoryId ? " selected" : ""}>📁 ${escapeHtml(o.label)}</option>`).join("")}
    </select>
  `;

  const contactsHtml = (page.contacts || []).map((ref) => renderWikiContactCard(ref)).filter(Boolean).join("");
  const steps = page.steps || [];
  const stepsHtml = steps.length ? steps.map((s, idx) => {
    const stepContacts = (s.contactIds || []).map((cid) => contactById(cid)).filter(Boolean);
    return `
      <div class="sop-step">
        <div class="sop-num">${idx + 1}</div>
        <div class="sop-body">
          <h5>${escapeHtml(s.title || `步骤 ${idx + 1}`)}</h5>
          ${s.detail ? `<p class="sop-detail">${escapeHtml(s.detail)}</p>` : ""}
          <div class="sop-tags">
            ${stepContacts.map((c) => `<span class="sop-pill contact">对接：${escapeHtml(c.name)}${c.department ? `（${escapeHtml(c.department)}）` : ""}</span>`).join("")}
            ${s.deliverable ? `<span class="sop-pill deliverable">材料：${escapeHtml(s.deliverable)}</span>` : ""}
            ${s.systemUrl ? `<a class="sop-pill" href="${escapeHtml(s.systemUrl)}" target="_blank" rel="noopener">打开办事入口 ↗</a>` : ""}
          </div>
          ${s.tip ? `<div class="sop-tip">注意：${escapeHtml(s.tip)}</div>` : ""}
        </div>
        <div class="sop-step-actions">
          <button type="button" class="btn tiny" data-wiki-step-to-todo="${page.id}" data-step-index="${idx}" title="加入今日待办">+ 今日待办</button>
        </div>
      </div>
    `;
  }).join("") : `<p class="ledger-placeholder">暂未配置标准执行步骤，点击「编辑指南」添加每一步做什么与找谁对接。</p>`;

  const mats = page.materials || [];
  const matsHtml = mats.length ? mats.map((m) => {
    const href = m.type === "file" && m.path ? publicFileUrl(m.path) : (m.url || "#");
    return `
      <div class="ledger-file-item">
        <div>
          <h5>${escapeHtml(m.name || "未命名材料")} <span class="ledger-badge">${m.type === "file" ? "仓库模板" : "外部链接"}</span></h5>
          <p><a href="${escapeHtml(href)}" target="_blank" rel="noopener">${m.type === "file" ? "下载 / 打开文件" : escapeHtml(m.url || "")}</a>${m.size ? ` · ${escapeHtml(formatFileSize(m.size))}` : ""}</p>
          ${m.note ? `<p>${escapeHtml(m.note)}</p>` : ""}
        </div>
        <div class="ledger-section-actions" style="margin:0;justify-content:flex-end;">
          <button type="button" class="btn tiny" data-copy-text="${escapeHtml(href)}" data-copy-label="链接">复制链接</button>
          <button type="button" class="btn tiny danger" data-del-wiki-mat="${page.id}" data-mat-id="${m.id}">删除</button>
        </div>
      </div>
    `;
  }).join("") : `<p class="ledger-placeholder">暂无常用表格或模板材料，可在下方上传模板或添加链接。</p>`;

  detail.innerHTML = `
    <div class="wiki-breadcrumb-bar">
      <div class="wiki-breadcrumb">
        <span>📁</span>
        ${breadcrumbHtml}
        <span class="wiki-breadcrumb-sep">›</span>
        <strong style="color:var(--ink);">${escapeHtml(page.title || "未命名流程")}</strong>
      </div>
      <div>${moveSelectHtml}</div>
    </div>

    <div class="wiki-detail-head">
      <div class="wiki-detail-copy">
        <div class="wiki-meta-row" style="margin-top:0;">
          <span class="status doing">${escapeHtml(wikiCategoryName(page.categoryId))}</span>
          ${page.estimatedDays ? `<span class="ledger-badge">参考耗时：${escapeHtml(page.estimatedDays)}</span>` : ""}
          ${(page.tags || []).map((t) => `<span class="ledger-tag-chip"># ${escapeHtml(t)}</span>`).join("")}
        </div>
        <h3>${page.pinned ? '<span class="wiki-pin">★</span> ' : ""}${escapeHtml(page.title || "未命名流程")}</h3>
        ${page.scenario ? `<p class="wiki-scenario">${escapeHtml(page.scenario)}</p>` : ""}
        <div class="wiki-meta-row">
          <span>更新于 ${escapeHtml(formatShortStamp(page.updatedAt || page.createdAt) || "—")}</span>
        </div>
      </div>
      <div class="wiki-detail-actions">
        <button type="button" class="btn primary" data-wiki-to-project="${page.id}">以此流程建项目</button>
        <button type="button" class="btn tiny" data-toggle-wiki-pin="${page.id}">${page.pinned ? "取消置顶" : "置顶"}</button>
        <button type="button" class="btn tiny" data-copy-wiki-steps="${page.id}">复制步骤</button>
        <button type="button" class="btn tiny" data-edit-wiki="${page.id}">编辑指南</button>
        <button type="button" class="btn tiny danger" data-del-wiki="${page.id}">删除</button>
      </div>
    </div>

    <section class="wiki-block">
      <div class="wiki-block-head">
        <h4>对接人速查（找谁办什么）</h4>
      </div>
      ${contactsHtml ? `<div class="contact-grid">${contactsHtml}</div>` : `<p class="ledger-placeholder">本流程尚未关联对接人。点「编辑指南」绑定联系人，随时速查电话与对接事项。</p>`}
    </section>

    <section class="wiki-block">
      <div class="wiki-block-head">
        <h4>标准执行步骤（SOP）</h4>
        <span class="ledger-item-meta">共 ${steps.length} 步 · 可单步加入今日待办或整套建项</span>
      </div>
      <div class="sop-list">${stepsHtml}</div>
    </section>

    <section class="wiki-block">
      <div class="wiki-block-head">
        <h4>常用材料与模板</h4>
        <div class="head-actions">
          <button type="button" class="btn tiny" data-upload-wiki-file="${page.id}">上传模板文件</button>
          <button type="button" class="btn tiny" data-toggle-wiki-mat-form="${page.id}">添加模板链接</button>
          <input type="file" id="wikiFileInput-${page.id}" hidden />
        </div>
      </div>
      <div class="ledger-inline-form" id="wikiMatForm-${page.id}" hidden>
        <div class="fields">
          <div class="field"><label>材料名称</label><input id="wikiMatName-${page.id}" placeholder="例如：专家劳务费造册表模板" /></div>
          <div class="field"><label>链接 URL</label><input id="wikiMatUrl-${page.id}" placeholder="https://" /></div>
          <div class="field span-2"><label>备注（可选）</label><input id="wikiMatNote-${page.id}" placeholder="例如：2026最新版，财务处要求双面打印" /></div>
        </div>
        <div class="ledger-section-actions">
          <button type="button" class="btn tiny primary" data-save-wiki-mat-link="${page.id}">保存链接</button>
          <button type="button" class="btn tiny ghost" data-toggle-wiki-mat-form="${page.id}">取消</button>
        </div>
      </div>
      <div class="ledger-file-list">${matsHtml}</div>
    </section>

    <section class="wiki-block">
      <div class="wiki-block-head">
        <h4>避坑指南与详细说明</h4>
      </div>
      <div class="md-body">${renderMarkdown(page.body || "", "暂无详细说明。")}</div>
    </section>
  `;
}

function renderContactsDirectory() {
  const pane = $("wikiContactsPane");
  if (!pane) return;
  const q = ui.contactsSearchQuery.trim().toLowerCase();
  const allContacts = ensureContactsArray().slice().sort((a, b) =>
    String(a.department || "").localeCompare(String(b.department || ""), "zh-Hans")
    || String(a.name || "").localeCompare(String(b.name || ""), "zh-Hans")
  );
  const filtered = q ? allContacts.filter((c) => {
    const hay = [c.name, c.department, c.role, c.phone, c.channel, c.scope, c.note].filter(Boolean).join(" ").toLowerCase();
    return hay.includes(q);
  }) : allContacts;

  const pages = ensureWiki().pages;
  const listEl = $("contactsDirGrid");
  if (!listEl) return;
  if (!filtered.length) {
    listEl.innerHTML = `<div class="list-empty" style="margin:0;">${allContacts.length ? "没有匹配的对接人。" : "还没有录入对接人，点击「新增对接人」建立你的常用对接人速查库。"}</div>`;
    return;
  }
  listEl.innerHTML = `<div class="contact-grid">${filtered.map((c) => {
    const relatedPages = pages.filter((p) =>
      (p.contacts || []).some((ref) => ref.contactId === c.id)
      || (p.steps || []).some((s) => (s.contactIds || []).includes(c.id))
    );
    const copyInfo = [c.name, c.department, c.phone, c.channel].filter(Boolean).join(" · ");
    return `
      <div class="contact-card">
        <div class="contact-card-top">
          <span class="contact-name">${escapeHtml(c.name)}</span>
          ${c.department ? `<span class="contact-dept">${escapeHtml(c.department)}${c.role ? ` · ${escapeHtml(c.role)}` : ""}</span>` : ""}
        </div>
        ${c.scope ? `<div class="contact-duty">负责事项：${escapeHtml(c.scope)}</div>` : ""}
        ${(c.phone || c.channel) ? `<div class="contact-info-line"><span>${escapeHtml([c.phone, c.channel].filter(Boolean).join(" ｜ "))}</span></div>` : ""}
        ${c.note ? `<div class="contact-note">${escapeHtml(c.note)}</div>` : ""}
        ${relatedPages.length ? `
          <div class="contact-ref-links">
            ${relatedPages.map((p) => `<button type="button" class="contact-ref-chip" data-jump-wiki-page="${p.id}">📖 ${escapeHtml(p.title)}</button>`).join("")}
          </div>` : ""}
        <div class="memo-item-actions">
          ${copyInfo ? `<button type="button" class="btn tiny" data-copy-text="${escapeHtml(copyInfo)}" data-copy-label="联系方式">复制信息</button>` : ""}
          <button type="button" class="btn tiny" data-edit-contact="${c.id}">编辑</button>
          <button type="button" class="btn tiny danger" data-del-contact="${c.id}">删除</button>
        </div>
      </div>
    `;
  }).join("")}</div>`;
}

export function renderWiki() {
  const summary = $("wikiSummary");
  if (summary) {
    const wiki = ensureWiki();
    const pageCnt = wiki.pages.length;
    const folderCnt = wiki.categories.length;
    const contactsCount = ensureContactsArray().length;
    summary.textContent = pageCnt || folderCnt || contactsCount
      ? `${folderCnt} 个目录 · ${pageCnt} 篇流程指南 · ${contactsCount} 位常用对接人`
      : "按文件目录树整理高频共性工作的标准流程（SOP）、对接人速查与模板";
  }
  const isContacts = ui.wikiMode === "contacts";
  document.querySelectorAll("[data-wiki-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-wiki-mode") === ui.wikiMode);
  });
  const guidesPane = $("wikiGuidesPane");
  const contactsPane = $("wikiContactsPane");
  if (guidesPane) guidesPane.hidden = isContacts;
  if (contactsPane) contactsPane.hidden = !isContacts;
  if (isContacts) {
    renderContactsDirectory();
  } else {
    renderWikiCatalog();
    renderWikiDetail();
  }
  if ($("wikiCategoriesDialog")?.open) renderWikiCategoriesManager();
}

// Folder CRUD helpers
function createFolder(name, parentId = "") {
  const trimmed = String(name || "").trim();
  if (!trimmed) return { error: "请输入文件夹名称。" };
  const wiki = ensureWiki();
  const dup = wiki.categories.some((c) => (c.parentId || "") === (parentId || "") && c.name === trimmed);
  if (dup) return { error: "同级目录下已有同名文件夹。" };
  if (parentId && folderDepth(parentId) >= 3) return { error: "最多支持 3 级目录。" };
  const stamp = nowStamp();
  const folder = { id: newId("wc"), name: trimmed, parentId: parentId || "", order: wiki.categories.length + 1, createdAt: stamp, updatedAt: stamp };
  wiki.categories.push(folder);
  ui.wikiCollapsedFolders.delete(parentId);
  ui.wikiActiveFolderId = folder.id;
  saveStore(folder);
  requestRender();
  return { folder };
}

function renameFolder(id, name) {
  const trimmed = String(name || "").trim();
  if (!trimmed) return { error: "文件夹名称不能为空。" };
  const wiki = ensureWiki();
  const stamp = nowStamp();
  wiki.categories = wiki.categories.map((c) => c.id === id ? { ...c, name: trimmed, updatedAt: stamp } : c);
  saveStore();
  requestRender();
  return { ok: true };
}

function deleteFolder(id) {
  const wiki = ensureWiki();
  const target = wiki.categories.find((c) => c.id === id);
  if (!target) return;
  const fallbackParent = target.parentId || "";
  const stamp = nowStamp();
  wiki.categories = wiki.categories
    .filter((c) => c.id !== id)
    .map((c) => c.parentId === id ? { ...c, parentId: fallbackParent, updatedAt: stamp } : c);
  if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
  wiki.pages = wiki.pages.map((p) => p.categoryId === id ? { ...p, categoryId: fallbackParent, updatedAt: stamp } : p);
  if (ui.wikiActiveFolderId === id) ui.wikiActiveFolderId = fallbackParent;
  saveStore();
  requestRender();
}

function moveWikiPageToFolder(pageId, targetFolderId) {
  const wiki = ensureWiki();
  const nextCat = targetFolderId === "__uncat__" || targetFolderId === "__root__" ? "" : (targetFolderId || "");
  const page = wiki.pages.find((p) => p.id === pageId);
  if (!page || (page.categoryId || "") === nextCat) return;
  const stamp = nowStamp();
  wiki.pages = wiki.pages.map((p) => p.id === pageId ? { ...p, categoryId: nextCat, updatedAt: stamp } : p);
  if (nextCat) ui.wikiCollapsedFolders.delete(nextCat);
  saveStore();
  requestRender();
  showToast(`已归档至「${nextCat ? folderPathParts(nextCat).join(" / ") : "未归档"}」`);
}

function moveFolderToParent(folderId, targetParentId) {
  const nextParent = (targetParentId === "__root__" || targetParentId === "__uncat__") ? "" : (targetParentId || "");
  if (folderId === nextParent) return;
  if (nextParent && isDescendantFolder(nextParent, folderId)) {
    showToast("不能将文件夹拖入自身的子目录中");
    return;
  }
  if (nextParent && folderDepth(nextParent) >= 3) {
    showToast("最多支持 3 级文件夹目录");
    return;
  }
  const wiki = ensureWiki();
  const folder = wiki.categories.find((c) => c.id === folderId);
  if (!folder || (folder.parentId || "") === nextParent) return;
  const stamp = nowStamp();
  wiki.categories = wiki.categories.map((c) => c.id === folderId ? { ...c, parentId: nextParent, updatedAt: stamp } : c);
  if (nextParent) ui.wikiCollapsedFolders.delete(nextParent);
  saveStore();
  requestRender();
  showToast(`已移动文件夹「${folder.name}」`);
}

function renderWikiCategoriesManager() {
  const list = $("wikiCategoriesManageList");
  if (!list) return;
  const opts = flatFolderOptions();
  const map = new Map(ensureWiki().categories.map((c) => [c.id, c]));
  list.innerHTML = opts.length ? opts.map((o) => {
    const c = map.get(o.id);
    return `
      <div class="tag-manage-row">
        <input value="${escapeHtml(c?.name || "")}" data-wiki-cat-input="${o.id}" maxlength="24" title="${escapeHtml(o.label)}" />
        <span class="ledger-item-meta" style="white-space:nowrap;">${escapeHtml(o.label.includes(" / ") ? o.label.split(" / ").slice(0, -1).join("/") : "根目录")}</span>
        <div class="tag-manage-actions">
          <button class="btn tiny" type="button" data-rename-wiki-cat="${o.id}">保存</button>
          <button class="btn tiny danger" type="button" data-del-wiki-cat="${o.id}">删除</button>
        </div>
      </div>
    `;
  }).join("") : `<div class="list-empty" style="margin:0;">还没有文件夹，可手动添加或一键载入推荐目录。</div>`;
}

export function seedRecommendedWikiCategories() {
  const wiki = ensureWiki();
  const existingNames = new Set(wiki.categories.map((c) => c.name));
  const stamp = nowStamp();
  let added = 0;
  RECOMMENDED_WIKI_CATEGORIES.forEach((name, idx) => {
    if (existingNames.has(name)) return;
    wiki.categories.push({ id: newId("wc"), name, parentId: "", order: wiki.categories.length + idx + 1, createdAt: stamp, updatedAt: stamp });
    added++;
  });
  if (added) {
    saveStore();
    requestRender();
    showToast(`已载入 ${added} 个推荐业务目录`);
  }
}

// Contact Editor Dialog
export function openContactDialog(contact = null) {
  ui.editingContactId = contact ? contact.id : null;
  $("contactDialogTitle").textContent = contact ? "编辑对接人" : "新增对接人";
  $("cName").value = contact?.name || "";
  $("cDept").value = contact?.department || "";
  $("cRole").value = contact?.role || "";
  $("cPhone").value = contact?.phone || "";
  $("cChannel").value = contact?.channel || "";
  $("cScope").value = contact?.scope || "";
  $("cNote").value = contact?.note || "";
  $("contactFormError").textContent = "";
  $("contactDialog")?.showModal();
  setTimeout(() => $("cName")?.focus(), 0);
}

// Wiki Page Editor Dialog
let editorDraftContacts = [];
let editorDraftSteps = [];

function renderEditorContactsRows() {
  const container = $("wikiEditorContactsList");
  if (!container) return;
  const allContacts = ensureContactsArray();
  if (!editorDraftContacts.length) {
    container.innerHTML = `<div class="hint" style="margin:0;">尚未绑定对接人，点击右上角「+ 绑定对接人」添加。</div>`;
    return;
  }
  container.innerHTML = editorDraftContacts.map((ref, idx) => `
    <div class="editor-row-card" data-editor-contact-idx="${idx}">
      <div class="editor-row-head">
        <span>对接人 #${idx + 1}</span>
        <button type="button" class="btn tiny danger" data-remove-editor-contact="${idx}">移除</button>
      </div>
      <div class="fields">
        <div class="field">
          <label>选择联系人</label>
          <select data-ec-contact-id="${idx}">
            <option value="">请选择对接人</option>
            ${allContacts.map((c) => `<option value="${c.id}"${c.id === ref.contactId ? " selected" : ""}>${escapeHtml(c.name)}${c.department ? `（${escapeHtml(c.department)}）` : ""}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label>在本流程负责对接什么</label>
          <input data-ec-duty="${idx}" value="${escapeHtml(ref.duty || "")}" placeholder="例如：审核造册格式、接收纸质单据" />
        </div>
      </div>
    </div>
  `).join("");
}

function renderEditorStepsRows() {
  const container = $("wikiEditorStepsList");
  if (!container) return;
  const allContacts = ensureContactsArray();
  if (!editorDraftSteps.length) {
    container.innerHTML = `<div class="hint" style="margin:0;">还没有步骤，点击右上角「+ 添加步骤」拆分流程。</div>`;
    return;
  }
  container.innerHTML = editorDraftSteps.map((s, idx) => {
    const selectedCid = (s.contactIds && s.contactIds[0]) || "";
    return `
      <div class="editor-row-card" data-editor-step-idx="${idx}">
        <div class="editor-row-head">
          <span>步骤 ${idx + 1}</span>
          <div class="head-actions">
            ${idx > 0 ? `<button type="button" class="btn tiny" data-move-editor-step="${idx}" data-dir="-1">上移</button>` : ""}
            ${idx < editorDraftSteps.length - 1 ? `<button type="button" class="btn tiny" data-move-editor-step="${idx}" data-dir="1">下移</button>` : ""}
            <button type="button" class="btn tiny danger" data-remove-editor-step="${idx}">删除</button>
          </div>
        </div>
        <div class="fields">
          <div class="field"><label>步骤标题</label><input data-es-title="${idx}" value="${escapeHtml(s.title || "")}" placeholder="例如：填写用友报销单并送审" /></div>
          <div class="field">
            <label>对接人（可选）</label>
            <select data-es-contact="${idx}">
              <option value="">无需特定对接人</option>
              ${allContacts.map((c) => `<option value="${c.id}"${c.id === selectedCid ? " selected" : ""}>${escapeHtml(c.name)}${c.department ? `（${escapeHtml(c.department)}）` : ""}</option>`).join("")}
            </select>
          </div>
          <div class="field span-2"><label>具体做什么</label><input data-es-detail="${idx}" value="${escapeHtml(s.detail || "")}" placeholder="详细操作要点或审批路径" /></div>
          <div class="field"><label>所需材料 / 交付物</label><input data-es-deliverable="${idx}" value="${escapeHtml(s.deliverable || "")}" placeholder="例如：签字造册表 + 授课通知" /></div>
          <div class="field"><label>办事系统链接（可选）</label><input data-es-url="${idx}" value="${escapeHtml(s.systemUrl || "")}" placeholder="https://" /></div>
          <div class="field span-2"><label>避坑提示（可选）</label><input data-es-tip="${idx}" value="${escapeHtml(s.tip || "")}" placeholder="例如：校外专家需附银行卡开户行支行信息" /></div>
        </div>
      </div>
    `;
  }).join("");
}

function captureEditorDraftInputs() {
  editorDraftContacts = editorDraftContacts.map((ref, idx) => ({
    contactId: document.querySelector(`[data-ec-contact-id="${idx}"]`)?.value || ref.contactId || "",
    duty: (document.querySelector(`[data-ec-duty="${idx}"]`)?.value || "").trim()
  }));
  editorDraftSteps = editorDraftSteps.map((s, idx) => {
    const cid = document.querySelector(`[data-es-contact="${idx}"]`)?.value || "";
    return {
      id: s.id || newId("ws"),
      title: (document.querySelector(`[data-es-title="${idx}"]`)?.value || "").trim(),
      detail: (document.querySelector(`[data-es-detail="${idx}"]`)?.value || "").trim(),
      contactIds: cid ? [cid] : [],
      deliverable: (document.querySelector(`[data-es-deliverable="${idx}"]`)?.value || "").trim(),
      systemUrl: (document.querySelector(`[data-es-url="${idx}"]`)?.value || "").trim(),
      tip: (document.querySelector(`[data-es-tip="${idx}"]`)?.value || "").trim()
    };
  });
}

export function openWikiPageEditor(page = null, prefill = null) {
  ui.editingWikiPageId = page ? page.id : null;
  $("wikiPageDialogTitle").textContent = page ? "编辑流程指南" : "新增流程指南";
  const folderOpts = flatFolderOptions();
  $("wpCategory").innerHTML = [`<option value="">未归档</option>`]
    .concat(folderOpts.map((o) => `<option value="${o.id}">${escapeHtml(o.label)}</option>`))
    .join("");
  const src = page || prefill || {};
  $("wpTitle").value = src.title || "";
  $("wpCategory").value = src.categoryId ?? (page ? "" : (ui.wikiActiveFolderId || ""));
  $("wpPinned").checked = !!src.pinned;
  $("wpScenario").value = src.scenario || "";
  $("wpEstimatedDays").value = src.estimatedDays || "";
  $("wpTags").value = Array.isArray(src.tags) ? src.tags.join(", ") : "";
  $("wpBody").value = src.body || "";
  $("wikiPageFormError").textContent = "";
  $("wpBodyPreview").hidden = true;
  $("wpBody").hidden = false;
  $("toggleWpPreviewBtn").textContent = "预览 Markdown";

  editorDraftContacts = (src.contacts || []).map((c) => ({ ...c }));
  editorDraftSteps = (src.steps || []).map((s) => ({ ...s, contactIds: [...(s.contactIds || [])] }));
  renderEditorContactsRows();
  renderEditorStepsRows();
  $("wikiPageDialog")?.showModal();
  setTimeout(() => $("wpTitle")?.focus(), 0);
}

async function uploadWikiTemplateFile(pageId, file) {
  if (!file) return;
  if (!getToken()) { showToast("请先在「云端设置」配置 GitHub 令牌后再上传模板"); openSyncSettings(); return; }
  if (file.size > 20 * 1024 * 1024) { showToast("文件超过 20MB 限制"); return; }
  showToast("正在上传模板文件…");
  try {
    const buf = new Uint8Array(await file.arrayBuffer());
    const contentBase64 = bytesToBase64(buf);
    const displayName = safeUploadFileName(file.name);
    const unique = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}-${displayName}`;
    const path = `docs/workbench/wiki-files/${pageId}/${unique}`;
    const saved = await putRepoFile({ path, contentBase64, message: `wiki template upload ${displayName}` });
    const sha = saved.content?.sha || saved.sha || "";
    const stamp = nowStamp();
    const page = ensureWiki().pages.find((p) => p.id === pageId);
    if (!page) return;
    if (!Array.isArray(page.materials)) page.materials = [];
    page.materials.push({ id: newId("wm"), type: "file", name: displayName, path, sha, size: file.size, note: "", createdAt: stamp, updatedAt: stamp });
    page.updatedAt = stamp;
    saveStore(page);
    requestRender();
    showToast("模板上传成功");
  } catch (err) {
    if (err?.code === "auth") setSyncStatus("auth");
    showToast(`上传失败：${err?.message || "未知错误"}`);
  }
}

let dragPayload = null; // { type: "page"|"folder", id }

export function bindWikiEvents() {
  $("addWikiPageBtn")?.addEventListener("click", () => openWikiPageEditor(null));
  $("newFileInFolderBtn")?.addEventListener("click", () => openWikiPageEditor(null, { categoryId: ui.wikiActiveFolderId || "" }));
  $("newRootFolderBtn")?.addEventListener("click", () => {
    const name = prompt("新建文件夹名称（例如：财务与报销）", "");
    if (!name || !name.trim()) return;
    const res = createFolder(name, "");
    if (res.error) showToast(res.error);
    else showToast(`已创建文件夹「${res.folder.name}」`);
  });
  $("toggleAllFoldersBtn")?.addEventListener("click", () => {
    const cats = ensureWiki().categories;
    const anyCollapsed = cats.some((c) => ui.wikiCollapsedFolders.has(c.id)) || ui.wikiCollapsedFolders.has("__uncat__");
    if (anyCollapsed) {
      ui.wikiCollapsedFolders.clear();
    } else {
      cats.forEach((c) => ui.wikiCollapsedFolders.add(c.id));
      ui.wikiCollapsedFolders.add("__uncat__");
    }
    renderWikiCatalog();
  });

  $("manageWikiCategoriesBtn")?.addEventListener("click", () => {
    $("wikiCategoriesError").textContent = "";
    $("wikiCategoryCreateName").value = "";
    renderWikiCategoriesManager();
    $("wikiCategoriesDialog")?.showModal();
  });
  $("closeWikiCategoriesDialog")?.addEventListener("click", () => $("wikiCategoriesDialog")?.close());
  $("seedCatsInDialogBtn")?.addEventListener("click", () => { seedRecommendedWikiCategories(); renderWikiCategoriesManager(); });
  $("wikiCategoryCreateForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const res = createFolder($("wikiCategoryCreateName")?.value || "", "");
    if (res.error) { $("wikiCategoriesError").textContent = res.error; return; }
    $("wikiCategoryCreateName").value = "";
    $("wikiCategoriesError").textContent = "";
  });
  $("wikiCategoriesManageList")?.addEventListener("click", (e) => {
    const renameBtn = e.target.closest("[data-rename-wiki-cat]");
    const delBtn = e.target.closest("[data-del-wiki-cat]");
    if (renameBtn) {
      const id = renameBtn.getAttribute("data-rename-wiki-cat");
      const name = ($("wikiCategoriesManageList").querySelector(`[data-wiki-cat-input="${id}"]`)?.value || "").trim();
      const res = renameFolder(id, name);
      if (res.error) $("wikiCategoriesError").textContent = res.error;
      else $("wikiCategoriesError").textContent = "";
      return;
    }
    if (delBtn) {
      if (!confirm("删除该文件夹？其下流程和子目录将自动移至上一级或未归档，不会删除流程本身。")) return;
      deleteFolder(delBtn.getAttribute("data-del-wiki-cat"));
    }
  });

  $("wikiSearch")?.addEventListener("input", (e) => { ui.wikiSearchQuery = e.target.value || ""; renderWikiCatalog(); });
  $("contactsSearch")?.addEventListener("input", (e) => { ui.contactsSearchQuery = e.target.value || ""; renderContactsDirectory(); });
  $("addContactBtn")?.addEventListener("click", () => openContactDialog(null));
  $("addContactFromEditorBtn")?.addEventListener("click", () => { captureEditorDraftInputs(); openContactDialog(null); });
  $("cancelContactDialog")?.addEventListener("click", () => $("contactDialog")?.close());
  $("contactForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const name = ($("cName").value || "").trim();
    if (!name) { $("contactFormError").textContent = "请填写对接人姓名或称呼。"; return; }
    const stamp = nowStamp();
    const payload = {
      id: ui.editingContactId || newId("c"), name,
      department: ($("cDept").value || "").trim(), role: ($("cRole").value || "").trim(),
      phone: ($("cPhone").value || "").trim(), channel: ($("cChannel").value || "").trim(),
      scope: ($("cScope").value || "").trim(), note: ($("cNote").value || "").trim(),
      updatedAt: stamp
    };
    const contacts = ensureContactsArray();
    if (ui.editingContactId) state.contacts = contacts.map((c) => c.id === ui.editingContactId ? { ...c, ...payload } : c);
    else { payload.createdAt = stamp; contacts.push(payload); }
    saveStore(payload);
    $("contactDialog")?.close();
    if ($("wikiPageDialog")?.open) {
      if (!ui.editingContactId) editorDraftContacts.push({ contactId: payload.id, duty: payload.scope || "" });
      renderEditorContactsRows(); renderEditorStepsRows();
    }
    requestRender();
    showToast(ui.editingContactId ? "已更新对接人" : "已新增对接人");
  });

  $("addEditorContactRowBtn")?.addEventListener("click", () => { captureEditorDraftInputs(); editorDraftContacts.push({ contactId: "", duty: "" }); renderEditorContactsRows(); });
  $("addEditorStepRowBtn")?.addEventListener("click", () => { captureEditorDraftInputs(); editorDraftSteps.push({ id: newId("ws"), title: "", detail: "", contactIds: [], deliverable: "", systemUrl: "", tip: "" }); renderEditorStepsRows(); });
  $("toggleWpPreviewBtn")?.addEventListener("click", () => {
    const preview = $("wpBodyPreview"), textarea = $("wpBody");
    if (!preview.hidden) { preview.hidden = true; textarea.hidden = false; $("toggleWpPreviewBtn").textContent = "预览 Markdown"; }
    else { preview.innerHTML = renderMarkdown(textarea.value || "", "暂无内容。"); preview.hidden = false; textarea.hidden = true; $("toggleWpPreviewBtn").textContent = "返回编辑"; }
  });
  $("cancelWikiPageDialog")?.addEventListener("click", () => $("wikiPageDialog")?.close());
  $("wikiPageForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const title = ($("wpTitle").value || "").trim();
    if (!title) { $("wikiPageFormError").textContent = "请填写流程标题。"; return; }
    captureEditorDraftInputs();
    const stamp = nowStamp();
    const tags = ($("wpTags").value || "").split(/[,，、\s]+/).map((s) => s.trim()).filter(Boolean);
    const contacts = editorDraftContacts.filter((c) => c.contactId);
    const steps = editorDraftSteps.filter((s) => s.title || s.detail);
    const wiki = ensureWiki();
    const existing = ui.editingWikiPageId ? wiki.pages.find((p) => p.id === ui.editingWikiPageId) : null;
    const categoryId = $("wpCategory").value || "";
    const next = {
      id: existing?.id || newId("wp"), title, categoryId,
      pinned: !!$("wpPinned").checked,
      scenario: ($("wpScenario").value || "").trim(),
      estimatedDays: ($("wpEstimatedDays").value || "").trim(),
      tags, contacts, steps,
      materials: existing?.materials ? existing.materials.slice() : [],
      body: $("wpBody").value || "",
      createdAt: existing?.createdAt || stamp, updatedAt: stamp
    };
    if (existing) wiki.pages = wiki.pages.map((p) => p.id === existing.id ? next : p);
    else wiki.pages.push(next);
    if (categoryId) ui.wikiCollapsedFolders.delete(categoryId);
    persistWikiSelection(next.id);
    ui.wikiActiveFolderId = categoryId;
    ui.wikiMode = "guides";
    saveStore(next);
    $("wikiPageDialog")?.close();
    requestRender();
    showToast(existing ? "已保存流程指南" : "已创建流程指南");
  });

  // Drag & Drop inside File Explorer
  const pane = $("wikiGuidesPane");
  pane?.addEventListener("dragstart", (e) => {
    const item = e.target.closest("[data-drag-type]");
    if (!item) return;
    dragPayload = { type: item.getAttribute("data-drag-type"), id: item.getAttribute("data-drag-id") };
    item.classList.add("dragging");
    try { e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", dragPayload.id); } catch {}
  });
  pane?.addEventListener("dragend", () => {
    dragPayload = null;
    pane.querySelectorAll(".dragging, .tree-drop-target").forEach((el) => el.classList.remove("dragging", "tree-drop-target"));
  });
  pane?.addEventListener("dragover", (e) => {
    if (!dragPayload) return;
    const target = e.target.closest("[data-drop-folder]");
    if (!target) return;
    e.preventDefault();
    pane.querySelectorAll(".tree-drop-target").forEach((el) => { if (el !== target) el.classList.remove("tree-drop-target"); });
    target.classList.add("tree-drop-target");
  });
  pane?.addEventListener("dragleave", (e) => {
    const target = e.target.closest("[data-drop-folder]");
    if (target && !target.contains(e.relatedTarget)) target.classList.remove("tree-drop-target");
  });
  pane?.addEventListener("drop", (e) => {
    if (!dragPayload) return;
    const target = e.target.closest("[data-drop-folder]");
    if (!target) return;
    e.preventDefault();
    const dest = target.getAttribute("data-drop-folder");
    target.classList.remove("tree-drop-target");
    const { type, id } = dragPayload;
    dragPayload = null;
    if (type === "page") moveWikiPageToFolder(id, dest);
    else if (type === "folder") moveFolderToParent(id, dest);
  });

  // Delegated clicks & quick folder actions
  document.body.addEventListener("click", (e) => {
    const modeBtn = e.target.closest("[data-wiki-mode]");
    if (modeBtn) { ui.wikiMode = modeBtn.getAttribute("data-wiki-mode") || "guides"; renderWiki(); return; }
    if (e.target.id === "emptyAddWikiBtn") { openWikiPageEditor(null); return; }
    if (e.target.id === "seedWikiCatsBtn" || e.target.id === "emptySeedFoldersBtn") { seedRecommendedWikiCategories(); return; }

    // Tree folder actions
    const newFileIn = e.target.closest("[data-new-file-in]");
    if (newFileIn) {
      e.stopPropagation();
      const fid = newFileIn.getAttribute("data-new-file-in") || "";
      ui.wikiActiveFolderId = fid;
      openWikiPageEditor(null, { categoryId: fid });
      return;
    }
    const newSub = e.target.closest("[data-new-subfolder]");
    if (newSub) {
      e.stopPropagation();
      const pid = newSub.getAttribute("data-new-subfolder");
      const name = prompt("新建子文件夹名称", "");
      if (!name || !name.trim()) return;
      const res = createFolder(name, pid);
      if (res.error) showToast(res.error);
      else showToast(`已创建子目录「${res.folder.name}」`);
      return;
    }
    const quickRen = e.target.closest("[data-quick-rename-folder]");
    if (quickRen) {
      e.stopPropagation();
      const id = quickRen.getAttribute("data-quick-rename-folder");
      const cur = ensureWiki().categories.find((c) => c.id === id);
      const next = prompt("重命名文件夹", cur?.name || "");
      if (!next || !next.trim()) return;
      const res = renameFolder(id, next);
      if (res.error) showToast(res.error);
      return;
    }
    const quickDel = e.target.closest("[data-quick-del-folder]");
    if (quickDel) {
      e.stopPropagation();
      const id = quickDel.getAttribute("data-quick-del-folder");
      const cur = ensureWiki().categories.find((c) => c.id === id);
      if (!confirm(`确定删除文件夹「${cur?.name || ""}」？其下流程将自动移至上一级或未归档，不会丢失。`)) return;
      deleteFolder(id);
      return;
    }
    const toggleFolder = e.target.closest("[data-toggle-folder]");
    if (toggleFolder && !e.target.closest("[data-no-toggle]")) {
      const fid = toggleFolder.getAttribute("data-toggle-folder");
      ui.wikiActiveFolderId = fid === "__uncat__" ? "" : fid;
      if (ui.wikiCollapsedFolders.has(fid)) ui.wikiCollapsedFolders.delete(fid);
      else ui.wikiCollapsedFolders.add(fid);
      renderWikiCatalog();
      return;
    }

    const selWiki = e.target.closest("[data-select-wiki]");
    if (selWiki) {
      const pid = selWiki.getAttribute("data-select-wiki");
      const p = ensureWiki().pages.find((x) => x.id === pid);
      persistWikiSelection(pid);
      if (p) ui.wikiActiveFolderId = p.categoryId || "";
      renderWiki();
      return;
    }
    const jumpWiki = e.target.closest("[data-jump-wiki-page]");
    if (jumpWiki) {
      persistWikiSelection(jumpWiki.getAttribute("data-jump-wiki-page"));
      ui.wikiMode = "guides";
      renderWiki();
      return;
    }
    const toProj = e.target.closest("[data-wiki-to-project]");
    if (toProj) {
      const page = ensureWiki().pages.find((p) => p.id === toProj.getAttribute("data-wiki-to-project"));
      if (page && createProjectFromWikiHandler) createProjectFromWikiHandler(page);
      return;
    }
    const pinBtn = e.target.closest("[data-toggle-wiki-pin]");
    if (pinBtn) {
      const id = pinBtn.getAttribute("data-toggle-wiki-pin");
      const stamp = nowStamp();
      ensureWiki().pages = ensureWiki().pages.map((p) => p.id === id ? { ...p, pinned: !p.pinned, updatedAt: stamp } : p);
      saveStore(); requestRender(); return;
    }
    const copySteps = e.target.closest("[data-copy-wiki-steps]");
    if (copySteps) {
      const page = ensureWiki().pages.find((p) => p.id === copySteps.getAttribute("data-copy-wiki-steps"));
      if (!page) return;
      const lines = [`# ${page.title}`];
      if (page.scenario) lines.push(`> ${page.scenario}`);
      if ((page.steps || []).length) {
        lines.push("", "## 执行步骤");
        page.steps.forEach((s, i) => {
          const cs = (s.contactIds || []).map((id) => contactById(id)?.name).filter(Boolean).join("/");
          lines.push(`${i + 1}. **${s.title}**${cs ? `（对接：${cs}）` : ""}${s.detail ? `：${s.detail}` : ""}`);
        });
      }
      copyText(lines.join("\n"), "流程步骤清单");
      return;
    }
    const editWiki = e.target.closest("[data-edit-wiki]");
    if (editWiki) {
      const page = ensureWiki().pages.find((p) => p.id === editWiki.getAttribute("data-edit-wiki"));
      if (page) openWikiPageEditor(page);
      return;
    }
    const delWiki = e.target.closest("[data-del-wiki]");
    if (delWiki) {
      const id = delWiki.getAttribute("data-del-wiki");
      if (!confirm("确定删除这篇流程指南？")) return;
      ensureWiki().pages = ensureWiki().pages.filter((p) => p.id !== id);
      if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
      if (ui.selectedWikiPageId === id) persistWikiSelection(null);
      saveStore(); requestRender(); return;
    }
    const stepTodo = e.target.closest("[data-wiki-step-to-todo]");
    if (stepTodo) {
      const page = ensureWiki().pages.find((p) => p.id === stepTodo.getAttribute("data-wiki-step-to-todo"));
      const step = page?.steps?.[Number(stepTodo.getAttribute("data-step-index"))];
      if (!page || !step) return;
      addTodoQuick({ workTitle: page.title.slice(0, 16), detail: step.title || step.detail, wikiId: page.id });
      showToast(`已将「${step.title}」加入今日待办`);
      return;
    }
    const toggleMatForm = e.target.closest("[data-toggle-wiki-mat-form]");
    if (toggleMatForm) { const f = $(`wikiMatForm-${toggleMatForm.getAttribute("data-toggle-wiki-mat-form")}`); if (f) f.hidden = !f.hidden; return; }
    const saveMatLink = e.target.closest("[data-save-wiki-mat-link]");
    if (saveMatLink) {
      const pageId = saveMatLink.getAttribute("data-save-wiki-mat-link");
      const name = ($(`wikiMatName-${pageId}`)?.value || "").trim();
      const url = ($(`wikiMatUrl-${pageId}`)?.value || "").trim();
      const note = ($(`wikiMatNote-${pageId}`)?.value || "").trim();
      if (!name || !/^https?:\/\//i.test(url)) { showToast("请填写材料名称和以 http:// 或 https:// 开头的链接"); return; }
      const page = ensureWiki().pages.find((p) => p.id === pageId);
      if (!page) return;
      if (!Array.isArray(page.materials)) page.materials = [];
      const stamp = nowStamp();
      page.materials.push({ id: newId("wm"), type: "link", name, url, note, createdAt: stamp, updatedAt: stamp });
      page.updatedAt = stamp;
      saveStore(page); requestRender(); showToast("已添加模板链接"); return;
    }
    const uploadWikiFile = e.target.closest("[data-upload-wiki-file]");
    if (uploadWikiFile) { $(`wikiFileInput-${uploadWikiFile.getAttribute("data-upload-wiki-file")}`)?.click(); return; }
    const delMat = e.target.closest("[data-del-wiki-mat]");
    if (delMat) {
      const pageId = delMat.getAttribute("data-del-wiki-mat");
      const matId = delMat.getAttribute("data-mat-id");
      const page = ensureWiki().pages.find((p) => p.id === pageId);
      const mat = page?.materials?.find((m) => m.id === matId);
      if (!page || !mat || !confirm(`确定删除材料「${mat.name}」？`)) return;
      (async () => {
        try { if (mat.type === "file" && mat.path && mat.sha && getToken()) await deleteRepoFile({ path: mat.path, sha: mat.sha, message: `delete wiki template ${mat.name}` }); } catch {}
        page.materials = page.materials.filter((m) => m.id !== matId);
        page.updatedAt = nowStamp();
        saveStore(page); requestRender();
      })();
      return;
    }
    const editContact = e.target.closest("[data-edit-contact]");
    if (editContact) { const c = contactById(editContact.getAttribute("data-edit-contact")); if (c) openContactDialog(c); return; }
    const delContact = e.target.closest("[data-del-contact]");
    if (delContact) {
      const id = delContact.getAttribute("data-del-contact");
      const c = contactById(id);
      if (!c || !confirm(`确定删除对接人「${c.name}」？`)) return;
      state.contacts = ensureContactsArray().filter((x) => x.id !== id);
      if (!state.deletedIds.includes(id)) state.deletedIds.push(id);
      saveStore(); requestRender(); return;
    }
    const copyBtn = e.target.closest("[data-copy-text]");
    if (copyBtn) { copyText(copyBtn.getAttribute("data-copy-text"), copyBtn.getAttribute("data-copy-label") || "内容"); return; }
    const rmEc = e.target.closest("[data-remove-editor-contact]");
    if (rmEc) { captureEditorDraftInputs(); editorDraftContacts.splice(Number(rmEc.getAttribute("data-remove-editor-contact")), 1); renderEditorContactsRows(); return; }
    const rmEs = e.target.closest("[data-remove-editor-step]");
    if (rmEs) { captureEditorDraftInputs(); editorDraftSteps.splice(Number(rmEs.getAttribute("data-remove-editor-step")), 1); renderEditorStepsRows(); return; }
    const mvEs = e.target.closest("[data-move-editor-step]");
    if (mvEs) {
      captureEditorDraftInputs();
      const idx = Number(mvEs.getAttribute("data-move-editor-step"));
      const target = idx + Number(mvEs.getAttribute("data-dir"));
      if (target >= 0 && target < editorDraftSteps.length) {
        const tmp = editorDraftSteps[idx]; editorDraftSteps[idx] = editorDraftSteps[target]; editorDraftSteps[target] = tmp;
        renderEditorStepsRows();
      }
    }
  });

  document.body.addEventListener("change", (e) => {
    const moveSel = e.target.closest("[data-quick-move-wiki]");
    if (moveSel) {
      moveWikiPageToFolder(moveSel.getAttribute("data-quick-move-wiki"), moveSel.value || "");
      return;
    }
    const input = e.target.closest("input[id^='wikiFileInput-']");
    if (!input) return;
    const pageId = input.id.replace("wikiFileInput-", "");
    const file = input.files?.[0];
    input.value = "";
    uploadWikiTemplateFile(pageId, file);
  });
}
