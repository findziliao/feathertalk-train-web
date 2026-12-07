const $ = id => document.getElementById(id);
const audio = $("audio");
const canvas = $("stage");
const ctx = canvas.getContext("2d");
let state, token, clipsKey, portraitKey, candidate, generation = false;
let material, avatar, epoch = performance.now(), idleBase = 0, shown = 0;
let queued = [], current, preparing = false, serial = 0;
let rendered = "", painting = false;
const frames = new Map();

async function api(path, data) {
  const options = {cache: "no-store"};
  if (data !== undefined) {
    options.method = "POST";
    options.headers = {"X-Studio-Token": token};
    options.body = data;
    if (!(data instanceof FormData)) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(data);
    }
  }
  const response = await fetch("/api/" + path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

let noticeTimer;
function notice(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $("notice").hidden = true, 7000);
}
function action(fn) {
  return async (...args) => {
    try { await fn(...args); }
    catch (error) { notice(error.message); }
  };
}
function upload(file) {
  const form = new FormData();
  if (file) form.append("file", file);
  return form;
}
async function refresh() { render(await api("status")); }

function render(next) {
  const previous = state;
  const latestClip = material && next.projectId === previous.projectId ? next.clips[material.index] : null;
  if (material && !latestClip?.imported) closeClipPreview();
  state = next;
  token = next.token || token;
  $("demo").hidden = next.demoAvailable === false;
  $("project").textContent = next.project || "建立新專案，或開啟已有專案。";
  $("editor").disabled = !next.project;
  $("create").disabled = $("open").disabled = next.running;
  for (const id of ["generate","photo","language","build"]) $(id).disabled = next.running;
  $("build").textContent = next.running ? "製作中…" : "生成影片並訓練";
  $("pause").disabled = !next.running;
  $("own").disabled = !next.project;
  if (!$("language").options.length)
    for (const value of next.languages) $("language").add(new Option(value));
  if (next.config) $("language").value = next.config.language;
  const photoKey = next.config?.photo ? next.project + "/" + next.config.photo : "";
  if (photoKey !== portraitKey) {
    portraitKey = photoKey;
    $("portrait").hidden = !photoKey;
    $("photo-empty").hidden = !!photoKey;
    if (photoKey) $("portrait").src = "/api/portrait?v=" + encodeURIComponent(photoKey);
  }
  const signature = JSON.stringify([next.project, next.clips, next.running, next.activeClip]);
  if (signature !== clipsKey) {
    clipsKey = signature;
    const rows = next.clips.map(clip => {
      const row = document.createElement("li");
      const title = document.createElement("span");
      title.textContent = clip.index + "　" + clip.role;
      const hint = document.createElement("small");
      hint.textContent = next.activeClip === clip.index ? "生成中…" : clip.imported ? "已備妥" : clip.pending ? "可繼續查詢" : "待加入";
      const label = document.createElement("label");
      label.className = "button";
      label.textContent = clip.imported ? "替換影片" : "匯入影片";
      const input = document.createElement("input");
      input.type = "file";
      input.accept = "video/*,.mkv";
      input.disabled = next.running;
      input.setAttribute("aria-label", (clip.imported ? "替換" : "匯入") + clip.role + "影片");
      input.onchange = action(async () => {
        const file = input.files[0];
        input.value = "";
        if (!file) return;
        const projectId = next.projectId;
        const form = upload(file);
        form.append("projectId", projectId);
        label.textContent = "匯入中…";
        label.append(input);
        input.disabled = true;
        try {
          const result = await api("clip/" + clip.index, form);
          if (state.projectId !== projectId) return;
          render(result.state);
          const updated = result.state.clips[clip.index];
          if (material?.index !== updated.index || material.revision !== updated.revision) previewClip(updated);
          notice((result.replaced ? "已替換影片：" : "已匯入影片：") + file.name);
        } finally {
          if (input.isConnected) {
            label.textContent = clip.imported ? "替換影片" : "匯入影片";
            label.append(input);
            input.disabled = state.running;
          }
        }
      });
      label.append(input);
      const generateClip = document.createElement("button");
      generateClip.className = "quiet";
      const verb = clip.uncertain ? "重新提交" : clip.pending ? "繼續生成" : clip.imported ? "重新生成" : "生成";
      generateClip.textContent = verb;
      generateClip.setAttribute("aria-label", verb + clip.role + "影片");
      generateClip.disabled = next.running;
      generateClip.onclick = action(async () => {
        if (!state.config.photo) return notice("請先加入角色照片");
        if (!state.hasKey) return notice("請先設定矽基流動 API Key");
        if (clip.uncertain && !confirm("上一個請求未回傳任務編號。重新提交可能重複計費。繼續？")) return;
        generateClip.disabled = true;
        try {
          await api("clip/" + clip.index + "/generate", {retryUncertain: clip.uncertain});
          $("progress").open = true;
        } finally { await refresh(); }
      });
      const preview = document.createElement("button");
      preview.className = "quiet";
      preview.textContent = "預覽";
      preview.setAttribute("aria-label", "預覽" + clip.role + "影片");
      preview.disabled = !clip.imported;
      preview.onclick = () => previewClip(clip);
      const prompt = document.createElement("button");
      prompt.className = "quiet";
      prompt.textContent = "提示詞";
      prompt.setAttribute("aria-label", "顯示及編輯" + clip.role + "提示詞");
      prompt.onclick = action(() => openClipPrompt(clip));
      row.append(title, hint, preview, label, prompt, generateClip);
      return row;
    });
    $("clips").replaceChildren(...rows);
  }
  const ready = next.clips.filter(clip => clip.imported).length;
  $("summary").textContent = next.project ? ready + " / 9 段已備妥 · 每段生成請求為 10 秒" : "匯入影片，或由角色照片生成口播及待機素材。";
  $("retrain").disabled = next.running || ready !== 9;
  const trainingStatus = $("training-status");
  trainingStatus.hidden = !next.project;
  trainingStatus.textContent = next.running ? (next.activeClip === null ? "正在處理訓練素材及角色模型…" : "") :
    ready < 9 ? "備齊 9 段素材後，可以使用本機影片重新訓練。" :
    next.training === "stale" ? "目前的角色包需要更新。重新訓練完成後會載入新角色。" :
    next.training === "current" ? "角色包已使用目前素材。可在右側試播。" :
    "重新訓練會使用這 9 段本機影片，完成後可在右側試播。";
  const log = (next.failure ? next.failure + "\n\n" : "") + next.log;
  $("clear-log").disabled = !log.trim();
  if ($("log").textContent !== log) {
    $("log").textContent = log;
    $("log").scrollTop = $("log").scrollHeight;
  }
  const completed = previous?.running && previous.activeClip === null && !next.running &&
    !next.failure && next.training === "current" && next.avatar?.revision !== avatar?.revision;
  if (completed) closeClipPreview();
  if (next.avatar?.revision !== avatar?.revision) {
    stop();
    avatar = next.avatar;
    idleBase = shown = 0;

    $("zip").hidden = !avatar;
    if (avatar) $("zip").href = "/api/export/zip?rev=" + avatar.revision;
    $("mp4").hidden = true;
    for (const id of ["voice","sample","stop"]) $(id).disabled = !avatar;
    if (!material) $("live").textContent = avatar ? "待機" : "待載入";
  }
  showPreviewSurface();
  if (completed) notice("訓練結果已載入。可按「試播示範」或選 WAV。");
  else if (material && latestClip?.revision !== material.revision) previewClip(latestClip);
}

const clipVideo = $("clip-video");
function showPreviewSurface() {
  $("stage-empty").hidden = !!avatar || !!material;
  canvas.hidden = !avatar || !!material;
  clipVideo.hidden = !material;
  $("clip-controls").hidden = !material;
  $("avatar").textContent = material ? "訓練素材 · " + material.role :
    avatar ? avatar.name + " · FeatherTalk MNN" : "FeatherTalk 即時嘴形";
  if (material) $("live").textContent = "素材預覽";
}
function previewClip(clip) {
  stop();
  material = clip;
  showPreviewSurface();
  $("clip-status").textContent = "正在準備影片…";
  $("clip-status").hidden = false;
  clipVideo.src = "/api/clip/" + clip.index + "/preview?project=" + state.projectId + "&v=" + encodeURIComponent(clip.revision);
  clipVideo.play().catch(() => {});
  if (matchMedia("(max-width: 820px)").matches)
    $("player-title").scrollIntoView({block: "start"});
}
function closeClipPreview() {
  if (!material) return;
  material = null;
  clipVideo.pause();
  clipVideo.removeAttribute("src");
  clipVideo.load();
  $("live").textContent = avatar ? "待機" : "待載入";
  showPreviewSurface();
}
$("back-to-engine").onclick = closeClipPreview;
clipVideo.addEventListener("loadedmetadata", () => $("clip-status").hidden = true);
clipVideo.addEventListener("error", () => {
  if (material) {
    $("clip-status").textContent = "無法預覽這段影片，請檢查原始素材能否播放。";
    $("clip-status").hidden = false;
  }
});

let editingPrompt;
async function openClipPrompt(clip) {
  const projectId = state.projectId;
  const path = "clip/" + clip.index + "/prompt";
  const result = await api(path);
  if (state.projectId !== projectId) return;
  editingPrompt = {path, projectId, default: result.default, restore: false};
  $("prompt-title").textContent = "影片提示詞 · " + clip.role;
  $("clip-prompt-text").value = result.prompt;
  $("clip-prompt-status").hidden = true;
  $("clip-prompt-text").readOnly = state.running;
  $("reset-clip-prompt").disabled = $("save-clip-prompt").disabled = state.running;
  $("prompt-dialog").showModal();
}
$("clip-prompt-text").oninput = () => editingPrompt.restore = false;
$("reset-clip-prompt").onclick = () => {
  $("clip-prompt-text").value = editingPrompt.default;
  editingPrompt.restore = true;
};
$("close-clip-prompt").onclick = () => $("prompt-dialog").close();
$("save-clip-prompt").onclick = async () => {
  const button = $("save-clip-prompt");
  button.disabled = true;
  try {
    const prompt = editingPrompt.restore ? null : $("clip-prompt-text").value.trim();
    await api(editingPrompt.path, {prompt, projectId: editingPrompt.projectId});
    $("prompt-dialog").close();
    notice("已儲存。下次生成此段會使用最新提示詞。");
  } catch (error) {
    $("clip-prompt-status").textContent = error.message;
    $("clip-prompt-status").hidden = false;
  } finally { button.disabled = false; }
};

function inputDialog(title, label, type = "text", browse = false) {
  const dialog = $("input-dialog");
  $("dialog-title").textContent = title;
  $("dialog-label").textContent = label;
  $("dialog-value").type = type;
  $("dialog-value").value = "";
  ++browseVersion;
  dialog.returnValue = "";
  $("browse-project").hidden = !browse;
  $("browse-project").setAttribute("aria-expanded", "false");
  $("project-browser").hidden = true;
  dialog.showModal();
  return new Promise(resolve => {
    dialog.addEventListener("close", () => {
      const value = dialog.returnValue === "ok" ? $("dialog-value").value.trim() : "";
      $("dialog-value").value = "";
      resolve(value);
    }, {once: true});
  });
}
let browseVersion = 0;
async function browseFolders(options) {
  const version = ++browseVersion;
  $("browse-error").hidden = true;
  $("browse-up").disabled = true;
  $("browse-folders").replaceChildren();
  $("browse-path").textContent = "正在讀取…";
  try {
    const result = await api("project/browse", options);
    if (version !== browseVersion || !$("input-dialog").open) return;
    $("browse-path").textContent = result.path || "選擇磁碟機";
    $("browse-up").disabled = !result.path;
    $("browse-up").onclick = () => browseFolders(result.parent ? {path: result.parent} : {drives: true});
    const rows = result.folders.map(name => {
      const next = result.path ? result.path.replace(/[\\/]$/, "") + "\\" + name : name;
      return browseRow(name, () => browseFolders({path: next}));
    });
    if (result.project) {
      rows.unshift(browseRow("選用此專案（project.json）", () => {
        $("dialog-value").value = result.path;
        $("project-browser").hidden = true;
        $("browse-project").setAttribute("aria-expanded", "false");
        $("dialog-value").focus();
      }));
    }
    if (!rows.length) $("browse-path").textContent += " · 沒有子資料夾";
    $("browse-folders").replaceChildren(...rows);
  } catch (error) {
    if (version === browseVersion) {
      $("browse-path").textContent = "";
      $("browse-error").hidden = false;
      $("browse-error").textContent = error.message;
    }
  }
}
function browseRow(label, select) {
  const li = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.onclick = select;
  li.append(button);
  return li;
}
$("browse-project").onclick = () => {
  const panel = $("project-browser");
  panel.hidden = !panel.hidden;
  $("browse-project").setAttribute("aria-expanded", String(!panel.hidden));
  if (!panel.hidden) browseFolders({path: $("dialog-value").value});
  else ++browseVersion;
};
$("browse-drives").onclick = () => browseFolders({drives: true});

$("create").onclick = action(async () => {
  const name = await inputDialog("建立專案", "角色名稱");
  if (name) render(await api("project", {name}));
});
$("open").onclick = action(async () => {
  const path = await inputDialog("開啟專案", "本機專案資料夾或 project.json 的完整路徑", "text", true);
  if (path) render(await api("project", {path}));
});
$("settings").onclick = action(async () => {
  const apiKey = await inputDialog("矽基流動 API 設定", state.hasKey ? "輸入新的 API Key" : "API Key", "password");
  if (apiKey) { await api("settings", {apiKey}); await refresh(); notice("API Key 已儲存"); }
});
$("language").onchange = action(async event => {
  try {
    if (state.clips.some(clip => clip.index > 0 && clip.task) &&
        !confirm("更換口播語言會封存已生成的口播片段，繼續？")) return;
    await api("language", {language: event.target.value});
  } finally { await refresh(); }
});
function changePhoto() {
  return !state.clips.some(clip => clip.task) || confirm("更換角色圖會封存已生成的素材，繼續？");
}
$("photo").onchange = action(async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file && changePhoto()) { await api("photo", upload(file)); await refresh(); }
});
function showCandidate(name) {
  candidate = name;
  $("candidate").hidden = !name;
  $("choose").disabled = !name || generation;
  if (name) $("candidate").src = "/api/portrait?candidate=" + encodeURIComponent(name);
}
$("generate").onclick = () => {
  showCandidate(state.candidates[0]);
  $("generate-status").textContent = "";
  $("portrait-dialog").showModal();
};
$("gen-close").onclick = () => { if (!generation) $("portrait-dialog").close(); };
$("portrait-dialog").addEventListener("cancel", event => { if (generation) event.preventDefault(); });
$("gen-submit").onclick = action(async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) return notice("請先輸入角色描述");
  generation = true;
  $("gen-submit").disabled = $("gen-close").disabled = $("choose").disabled = true;
  $("generate-status").textContent = "正在生成並下載角色圖…";
  try {
    const result = await api("generate-portrait", {prompt});
    showCandidate(result.candidate);
    $("generate-status").textContent = "角色圖已儲存，可以預覽或使用。";
    await refresh();
  } catch (error) { $("generate-status").textContent = error.message; }
  finally {
    generation = false;
    $("gen-submit").disabled = $("gen-close").disabled = false;
    $("choose").disabled = !candidate;
  }
});
$("choose").onclick = action(async () => {
  if (changePhoto()) { await api("photo", {candidate}); $("portrait-dialog").close(); await refresh(); }
});
async function startBuild(localOnly) {
  $("build").disabled = $("retrain").disabled = true;
  try {
    await api("build", {localOnly});
    $("progress").open = true;
  } finally { await refresh(); }
}
$("build").onclick = action(() => startBuild(false));
$("retrain").onclick = action(() => startBuild(true));
$("clear-log").onclick = action(async () => {
  render(await api("log/clear", {projectId: state.projectId}));
});
$("pause").onclick = action(async () => { await api("pause", {}); await refresh(); });
$("demo").onclick = action(async () => render(await api("avatar", {demo: true})));
$("own").onclick = action(async () => { render(await api("avatar", {})); closeClipPreview(); });
$("bundle").onchange = action(async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) { render(await api("avatar", upload(file))); closeClipPreview(); }
});

function stop() {
  serial += 1;
  queued = [];
  preparing = false;
  current = null;
  for (const url of frames.keys()) frames.delete(url);
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  idleBase = shown;
  epoch = performance.now();
  $("live").textContent = avatar ? "待機" : "待載入";
}

function enqueue(files) {
  closeClipPreview();
  queued.push(...files);
  if (!current && !preparing) nextVoice();
}

async function nextVoice() {
  if (!queued.length) return;
  const reading = serial;
  preparing = true;
  $("live").textContent = "準備語音";
  try {
    const form = upload(queued.shift());
    form.append("start", shown);
    const voice = await api("voice", form);
    if (serial !== reading) return;
    current = voice;
    Promise.all([0,1,2,3].slice(0, voice.frames).map(i => frameImage("/api/frame/" + voice.id + "/" + i))).catch(() => {});
    audio.src = "/api/audio/" + voice.id;
    $("mp4").href = "/api/export/mp4?voice=" + voice.id;
    $("mp4").hidden = false;
    await audio.play();
    if (serial === reading) $("live").textContent = "播放中";
  } catch (error) {
    if (serial === reading) { stop(); notice(error.message); }
  } finally { if (serial === reading) preparing = false; }
}

audio.addEventListener("ended", () => {
  current = null;
  idleBase = shown;
  epoch = performance.now();
  $("live").textContent = "待機";
  nextVoice();
});
$("voice").onchange = event => { enqueue([...event.target.files]); event.target.value = ""; };
$("sample").onclick = () => enqueue([null]);
$("stop").onclick = () => { closeClipPreview(); stop(); };

function frameImage(url) {
  if (!frames.has(url)) {
    const img = new Image();
    const pending = new Promise((resolve, reject) => {
      img.onload = () => resolve(img);
      img.onerror = () => { frames.delete(url); reject(new Error("無法載入畫格")); };
      img.src = url;
    });
    frames.set(url, pending);
    if (frames.size > 18) frames.delete(frames.keys().next().value);
  }
  return frames.get(url);
}

function animate(now) {
  requestAnimationFrame(animate);
  if (!avatar || painting || material) return;
  const speaking = current && !audio.paused && !audio.ended;
  const step = speaking ? Math.min(current.frames - 1, Math.floor(audio.currentTime * 25)) : 0;
  const pose = speaking ? (current.start + step) % avatar.frames : (idleBase + Math.floor((now - epoch) / 40)) % avatar.frames;
  const url = speaking ? "/api/frame/" + current.id + "/" + step : "/api/idle/" + pose + "?rev=" + avatar.revision;
  if (rendered === url) return;
  const revision = avatar.revision;
  painting = true;
  frameImage(url).then(img => {
    if (avatar?.revision !== revision) return;
    if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
    }
    ctx.drawImage(img, 0, 0);
    rendered = url;
    shown = pose;
  }).catch(() => {}).finally(() => { painting = false; });
  if (speaking && step + 1 < current.frames)
    frameImage("/api/frame/" + current.id + "/" + (step + 1)).catch(() => {});
}

async function poll() {
  try { await refresh(); }
  catch (error) { notice(error.message); }
  finally { setTimeout(poll, 1800); }
}
poll();
requestAnimationFrame(animate);
