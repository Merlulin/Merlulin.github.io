import { $, formatStamp, nowStamp, showToast } from "./utils.js";
import {
  TOKEN_KEY, DATA_URL, GH_REPO, GH_BRANCH, GH_API,
  state, payloadFrom, mergeStores, readLocal, applyState,
  registerPushScheduler, requestRender, exportBackupJson, importBackupJson
} from "./state.js";

let cloudSha = "";
let pushTimer = 0;
let pushing = false;
let pushAgain = false;

export function getToken() {
  try { return (localStorage.getItem(TOKEN_KEY) || "").trim(); } catch { return ""; }
}
export function setToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function toBase64(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin);
}
function fromBase64(b64) {
  const bin = atob(String(b64).replace(/\s/g, ""));
  const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}
export function bytesToBase64(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}
function ghHeaders(token) {
  return {
    Accept: "application/vnd.github+json",
    Authorization: "Bearer " + token,
    "X-GitHub-Api-Version": "2022-11-28"
  };
}
export function ghContentsUrl(path) {
  const clean = String(path || "").replace(/^\/+/, "");
  return `https://api.github.com/repos/${GH_REPO}/contents/${clean.split("/").map(encodeURIComponent).join("/")}`;
}
export function publicFileUrl(path) {
  return `https://raw.githubusercontent.com/${GH_REPO}/${GH_BRANCH}/${String(path || "").replace(/^\/+/, "")}`;
}

export function setSyncStatus(kind, updatedAt) {
  const pill = $("syncStatusBtn");
  const textEl = $("syncStatusText");
  if (!pill || !textEl) return;
  const cls = { ok: "ok", off: "off", auth: "auth", error: "err", needtoken: "need", pushing: "pushing" }[kind] || "";
  pill.className = "sync-pill " + cls;
  if (kind === "ok") {
    const when = formatStamp(updatedAt);
    textEl.textContent = when ? "已同步 · " + when.replace("（北京时间）", "") : "已同步云端";
  } else if (kind === "off") {
    textEl.textContent = "离线 · 本地模式";
  } else if (kind === "needtoken") {
    textEl.textContent = "只读云端 · 设置令牌可写回";
  } else if (kind === "pushing") {
    textEl.textContent = "正在同步云端…";
  } else if (kind === "auth") {
    textEl.textContent = "令牌失效 · 点击重设";
  } else if (kind === "error") {
    textEl.textContent = "同步失败 · 已存本机";
  } else {
    textEl.textContent = "正在连接云端…";
  }
}

export async function putRepoFile({ path, contentBase64, message, sha }) {
  const token = getToken();
  if (!token) {
    const err = new Error("needtoken");
    err.code = "needtoken";
    throw err;
  }
  const body = {
    message: message || ("upload " + path),
    content: contentBase64,
    branch: GH_BRANCH
  };
  if (sha) body.sha = sha;
  const res = await fetch(ghContentsUrl(path), {
    method: "PUT",
    headers: { ...ghHeaders(token), "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (res.status === 401 || res.status === 403) {
    const err = new Error("auth");
    err.code = "auth";
    throw err;
  }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json())?.message || ""; } catch {}
    const err = new Error(detail || ("http " + res.status));
    err.code = "http";
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export async function deleteRepoFile({ path, sha, message }) {
  const token = getToken();
  if (!token) {
    const err = new Error("needtoken");
    err.code = "needtoken";
    throw err;
  }
  const res = await fetch(ghContentsUrl(path), {
    method: "DELETE",
    headers: { ...ghHeaders(token), "Content-Type": "application/json" },
    body: JSON.stringify({
      message: message || ("delete " + path),
      sha,
      branch: GH_BRANCH
    })
  });
  if (res.status === 401 || res.status === 403) {
    const err = new Error("auth");
    err.code = "auth";
    throw err;
  }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json())?.message || ""; } catch {}
    const err = new Error(detail || ("http " + res.status));
    err.code = "http";
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export async function fetchCloudViaApi(token) {
  const res = await fetch(GH_API + "?ref=" + encodeURIComponent(GH_BRANCH) + "&t=" + Date.now(), {
    headers: ghHeaders(token),
    cache: "no-store"
  });
  if (res.status === 401 || res.status === 403) {
    const err = new Error("auth");
    err.code = "auth";
    throw err;
  }
  if (!res.ok) throw new Error("http " + res.status);
  const body = await res.json();
  cloudSha = body.sha || "";
  return JSON.parse(fromBase64(body.content));
}

export async function fetchCloudViaPages() {
  const res = await fetch(DATA_URL + "?t=" + Date.now(), { cache: "no-store" });
  if (!res.ok) throw new Error("http " + res.status);
  return res.json();
}

export async function loadCloudData() {
  const token = getToken();
  if (token) return fetchCloudViaApi(token);
  return fetchCloudViaPages();
}

export async function pushToCloud() {
  const token = getToken();
  if (!token) {
    setSyncStatus("needtoken", state.updatedAt);
    return;
  }
  if (pushing) { pushAgain = true; return; }
  pushing = true;
  setSyncStatus("pushing");
  try {
    for (let attempt = 0; attempt < 3; attempt++) {
      if (!cloudSha) {
        try { await fetchCloudViaApi(token); } catch (e) {
          if (e.code === "auth") throw e;
        }
      }
      const body = {
        message: "sync workbench " + (state.updatedAt || nowStamp()),
        content: toBase64(JSON.stringify(payloadFrom(state), null, 2) + "\n"),
        branch: GH_BRANCH
      };
      if (cloudSha) body.sha = cloudSha;
      const res = await fetch(GH_API, {
        method: "PUT",
        headers: { ...ghHeaders(token), "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      if (res.status === 401 || res.status === 403) {
        const err = new Error("auth");
        err.code = "auth";
        throw err;
      }
      if (res.status === 409 || res.status === 422) {
        const cloud = await fetchCloudViaApi(token);
        applyState(mergeStores(cloud, payloadFrom(state)), { silent: true });
        continue;
      }
      if (!res.ok) throw new Error("http " + res.status);
      const saved = await res.json();
      cloudSha = saved.content?.sha || saved.sha || cloudSha;
      setSyncStatus("ok", state.updatedAt);
      return;
    }
    throw new Error("conflict");
  } catch (err) {
    setSyncStatus(err && err.code === "auth" ? "auth" : "error");
  } finally {
    pushing = false;
    if (pushAgain) {
      pushAgain = false;
      scheduleCloudPush();
    }
  }
}

export function scheduleCloudPush() {
  if (!getToken()) {
    setSyncStatus("needtoken", state.updatedAt);
    return;
  }
  clearTimeout(pushTimer);
  pushTimer = setTimeout(() => { pushToCloud(); }, 600);
}

registerPushScheduler(scheduleCloudPush);

export async function refreshFromCloud() {
  setSyncStatus("pending");
  try {
    const cloud = await loadCloudData();
    const local = readLocal();
    applyState(mergeStores(cloud, local), { silent: true });
    if (getToken()) {
      setSyncStatus("ok", state.updatedAt);
      if ((local?.updatedAt || "") > (cloud?.updatedAt || "")) scheduleCloudPush();
    } else {
      setSyncStatus("needtoken", state.updatedAt);
    }
    requestRender();
  } catch (err) {
    if (err && err.code === "auth") setSyncStatus("auth");
    else setSyncStatus(getToken() ? "error" : "off");
  }
}

export function updateTokenState() {
  if ($("tokenState")) {
    $("tokenState").textContent = getToken()
      ? "已在本机保存令牌。如需更换，请粘贴新令牌。"
      : "尚未在这台电脑保存令牌（当前为只读模式，改动仅保存在本地浏览器）。";
  }
  if ($("githubToken")) $("githubToken").value = "";
  if ($("syncError")) $("syncError").textContent = "";
}

export function openSyncSettings() {
  updateTokenState();
  $("syncDialog")?.showModal();
}

export function bindSyncEvents() {
  $("syncStatusBtn")?.addEventListener("click", openSyncSettings);
  $("syncSettingsBtn")?.addEventListener("click", openSyncSettings);
  $("cancelSync")?.addEventListener("click", () => $("syncDialog")?.close());
  $("refreshCloudBtn")?.addEventListener("click", async () => {
    await refreshFromCloud();
    showToast("已重新拉取云端数据");
  });
  $("exportBackupBtn")?.addEventListener("click", () => {
    exportBackupJson();
    showToast("已导出本地 JSON 备份");
  });
  $("importBackupBtn")?.addEventListener("click", () => $("importBackupInput")?.click());
  $("importBackupInput")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      importBackupJson(text);
      showToast("备份已合并导入");
      $("syncDialog")?.close();
    } catch (err) {
      if ($("syncError")) $("syncError").textContent = err?.message || "导入失败";
    }
  });
  $("clearTokenBtn")?.addEventListener("click", () => {
    if (!getToken() || confirm("确定清除本机保存的令牌？之后网页改动将不再写回云端。")) {
      setToken("");
      cloudSha = "";
      updateTokenState();
      setSyncStatus("needtoken", state.updatedAt);
    }
  });
  $("syncForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const typed = ($("githubToken")?.value || "").trim();
    const token = typed || getToken();
    if (!token) { $("syncError").textContent = "请先粘贴令牌。"; return; }
    $("syncError").textContent = "";
    const submitBtn = e.target.querySelector("button[type=submit]");
    submitBtn.disabled = true;
    try {
      setToken(token);
      await fetchCloudViaApi(token);
      $("syncDialog").close();
      await refreshFromCloud();
      await pushToCloud();
      showToast("云端连接成功");
    } catch (err) {
      if (typed) setToken("");
      $("syncError").textContent = (err && err.code === "auth")
        ? "令牌无效，或没有这个仓库 Contents 的读写权限。"
        : "连接失败，请检查网络后重试。";
      setSyncStatus(err && err.code === "auth" ? "auth" : "error");
    } finally {
      submitBtn.disabled = false;
      $("githubToken").value = "";
    }
  });
}
