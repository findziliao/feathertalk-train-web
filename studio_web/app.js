const $ = id => document.getElementById(id);
const audio = $("audio");
const canvas = $("stage");
const ctx = canvas.getContext("2d");
let state, token, clipsKey, portraitKey, candidate, generation = false;
let material, avatar, epoch = performance.now(), idleBase = 0, shown = 0;
let queued = [], current, preparing = false, serial = 0;
let rendered = "", painting = false;
const frames = new Map();

async function api(path, data, signal) {
  const options = {cache: "no-store", signal};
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
  $("retrain").disabled = $("mouth-finetune").disabled = next.running || ready !== 9;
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
    updateSpeechButtons();
    $("mouth-detail-label").textContent = avatar?.mouthHD ? "高清嘴部" : "嘴部清晰";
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
async function startBuild(localOnly, mouthDetail = false) {
  $("build").disabled = $("retrain").disabled = $("mouth-finetune").disabled = true;
  try {
    await api("build", {localOnly, mouthDetail});
    $("progress").open = true;
  } finally { await refresh(); }
}
$("build").onclick = action(() => startBuild(false));
$("retrain").onclick = action(() => startBuild(true));
$("mouth-finetune").onclick = action(() => startBuild(true, true));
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

let activeQuestion;
let preparedAudioURL;
function releasePreparedAudio() {
  if (!preparedAudioURL) return;
  URL.revokeObjectURL(preparedAudioURL);
  preparedAudioURL = null;
}
function stop() {
  serial += 1;
  activeQuestion?.abort();
  activeQuestion = null;
  releasePreparedAudio();
  queued = [];
  preparing = false;
  current = null;
  for (const url of frames.keys()) frames.delete(url);
  audio.pause();
  $("resume-audio").hidden = true;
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
  else prepareNextSegments();
}

function prepareSegment(source) {
  if (!source?.streamed || source.ready) return;
  const revision = avatar.revision;
  const signal = source.signal;
  source.ready = (async () => {
    const voice = await api("speech/tts", {text: source.text, revision, start: 0}, signal);
    const reply = await fetch("/api/audio/" + voice.id, {signal});
    if (!reply.ok) throw new Error("無法讀取合成語音");
    return {voice, blob: await reply.blob()};
  })();
  source.ready.catch(() => {});
}
function prepareNextSegments() {
  for (const source of queued.slice(0, 2)) prepareSegment(source);
}

function updateSpeechExport(turn) {
  $("mp4").href = "/api/export/mp4?voice=" + turn.ids.join(",") + "&base=" + turn.base + "&detail=" + detailMode();
  $("mp4").hidden = !turn.finished || turn.ids.length !== turn.segments;
}

async function nextVoice() {
  if (!queued.length) return;
  const reading = serial;
  preparing = true;
  $("live").textContent = "準備語音";
  try {
    const source = queued.shift();
    let voice;
    const fromText = typeof source?.text === "string";
    let blob;
    if (source?.streamed) {
      prepareSegment(source);
      prepareNextSegments();
      ({voice, blob} = await source.ready);
      voice.start = shown;
    } else if (fromText) {
      speechStatus("正在合成語音…");
      voice = await api("speech/tts", {text: source.text, revision: avatar.revision, start: shown});
    } else {
      const form = upload(source);
      form.append("start", shown);
      voice = await api("voice", form);
    }
    if (serial !== reading) return;
    current = voice;
    Promise.all([0,1,2,3].slice(0, voice.frames).map(i => frameImage(speechFrameURL(voice, i)))).catch(() => {});
    releasePreparedAudio();
    if (blob) preparedAudioURL = URL.createObjectURL(blob);
    audio.src = preparedAudioURL || "/api/audio/" + voice.id;
    if (source?.streamed) {
      const turn = source.turn;
      if (!turn.ids.length) turn.base = voice.start;
      turn.ids.push(voice.id);
      updateSpeechExport(turn);
    } else {
      $("mp4").href = "/api/export/mp4?voice=" + voice.id + "&base=" + voice.start + "&detail=" + detailMode();
      $("mp4").hidden = false;
    }
    if (fromText && !source.streamed) speechStatus("");
    try {
      await audio.play();
      if (serial === reading) $("live").textContent = "播放中";
    } catch (error) {
      if (serial !== reading) return;
      if (error.name !== "NotAllowedError") throw error;
      $("resume-audio").hidden = false;
      $("live").textContent = "等待播放";
    }
  } catch (error) {
    if (serial === reading) { stop(); speechStatus(error.message); notice(error.message); }
  } finally { if (serial === reading) preparing = false; }
}

audio.addEventListener("ended", () => {
  releasePreparedAudio();
  current = null;
  idleBase = shown;
  epoch = performance.now();
  $("live").textContent = "待機";
  nextVoice();
});
$("voice").onchange = event => { enqueue([...event.target.files]); event.target.value = ""; };
$("sample").onclick = () => enqueue([null]);
$("stop").onclick = () => { closeClipPreview(); stop(); speechStatus(""); };
$("resume-audio").onclick = action(async () => {
  await audio.play();
  $("resume-audio").hidden = true;
  $("live").textContent = "播放中";
});

function detailMode() { return $("mouth-detail").checked ? "1" : "0"; }
function speechFrameURL(voice, step) {
  return "/api/frame/" + voice.id + "/" + step + "?base=" + voice.start + "&detail=" + detailMode();
}
$("mouth-detail").onchange = () => {
  if ($("mp4").hidden) return;
  const url = new URL($("mp4").href);
  url.searchParams.set("detail", detailMode());
  $("mp4").href = url.href;
};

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
  const url = speaking ? speechFrameURL(current, step) : "/api/idle/" + pose + "?rev=" + avatar.revision;
  if (rendered === url) return;
  const revision = avatar.revision;
  painting = true;
  frameImage(url).then(img => {
    if (avatar?.revision !== revision || material) return;
    if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
    }
    ctx.drawImage(img, 0, 0);
    rendered = url;
    shown = pose;
  }).catch(() => {}).finally(() => { painting = false; });
  if (speaking && step + 1 < current.frames)
    frameImage(speechFrameURL(current, step + 1)).catch(() => {});
}

let speechBusy = false, recorder, micTimer;
function speechStatus(message) {
  $("speech-status").textContent = message;
  $("speech-status").hidden = !message;
}
function updateSpeechButtons() {
  const disabled = !avatar || speechBusy || !!recorder;
  for (const id of ["speak-text", "ask-text", "asr-upload"]) $(id).disabled = disabled;
  $("record-voice").disabled = !avatar || speechBusy;
}
function showTurn(question, answer = "") {
  $("speech-turn").hidden = !question && !answer;
  $("question-text").textContent = question && "問題　" + question;
  $("question-text").hidden = !question;
  $("answer-text").textContent = answer && "回答　" + answer;
  $("answer-text").hidden = !answer;
}
async function* streamText(text, signal) {
  const response = await fetch("/api/speech/llm/stream", {method: "POST", signal,
    headers: {"X-Studio-Token": token, "Content-Type": "application/json"},
    body: JSON.stringify({text})});
  if (!response.ok) throw new Error((await response.json()).error);
  if (!response.body) throw new Error("此瀏覽器無法讀取回答串流");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw new Error("回答串流提早中斷");
      pending += value;
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.done) return;
        if (event.delta) yield event.delta;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function sentencePause(text, first) {
  let han = 0;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (/[㐀-鿿]/.test(char)) han++;
    if (char === "." && i === text.length - 1) break;
    const terminal = /[。！？!?；;\n]/.test(char) || (char === "." && /\s/.test(text[i + 1]));
    if (terminal && (han >= 5 || i >= 11)) return i + 1;
    if (first && /[，、：]/.test(char) && han >= 9) return i + 1;
  }
  if (text.length >= 120) {
    const earlier = text.slice(0,120);
    return Math.max(earlier.lastIndexOf(" "), earlier.lastIndexOf("，"), earlier.lastIndexOf(","), 59)+1;
  }
  return 0;
}

async function ask(text, file) {
  if (speechBusy || !avatar) return;
  stop();
  const revision = avatar.revision;
  const operation = serial;
  const controller = new AbortController();
  activeQuestion = controller;
  speechBusy = true;
  updateSpeechButtons();
  showTurn("");
  try {
    if (file) {
      speechStatus("正在辨識語音…");
      text = (await api("speech/asr", upload(file), controller.signal)).text;
      if (serial !== operation) return;
      $("speech-text").value = text;
    }
    showTurn(text);
    speechStatus("正在生成回答，首句就緒即播放…");
    let answer = "", pending = "", first = true;
    const turn = {ids: [], base: 0, segments: 0, finished: false};
    const send = sentence => {
      if (!sentence.trim()) return;
      turn.segments++;
      enqueue([{text: sentence.trim(), streamed: true, signal: controller.signal, turn}]);
      if (first) speechStatus("首段和後續段落會依序播報。");
      first = false;
    };
    for await (const delta of streamText(text, controller.signal)) {
      if (avatar?.revision !== revision || serial !== operation) return;
      answer += delta;
      pending += delta;
      showTurn(text, answer);
      for (let split; (split = sentencePause(pending, first)) > 0; ) {
        send(pending.slice(0, split));
        pending = pending.slice(split);
      }
    }
    send(pending);
    turn.finished = true;
    if (turn.ids.length) updateSpeechExport(turn);
    speechStatus("");
  } catch (error) { if (serial === operation) speechStatus(error.message); }
  finally { speechBusy = false; updateSpeechButtons(); }
}
$("speak-text").onclick = () => {
  const text = $("speech-text").value.trim();
  if (!text) return speechStatus("請輸入要播報的文字。");
  showTurn("");
  enqueue([{text}]);
};
$("ask-text").onclick = () => {
  const text = $("speech-text").value.trim();
  if (!text) return speechStatus("請輸入問題。");
  ask(text);
};
$("asr-upload").onchange = event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) ask("", file);
};
$("record-voice").onclick = action(async () => {
  if (recorder) {
    recorder.stop();
    $("record-voice").disabled = true;
    return;
  }
  if (!navigator.mediaDevices || !window.MediaRecorder) return speechStatus("此瀏覽器不支援錄音，請使用「選錄音提問」。");
  const revision = avatar.revision;
  speechBusy = true;
  updateSpeechButtons();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
    if (avatar?.revision !== revision) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    const capture = new MediaRecorder(stream);
    const chunks = [];
    recorder = capture;
    capture.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    capture.onerror = () => speechStatus("錄音失敗，請重試。");
    capture.onstop = () => {
      clearTimeout(micTimer);
      stream.getTracks().forEach(track => track.stop());
      recorder = null;
      $("record-voice").textContent = "錄音提問";
      updateSpeechButtons();
      if (avatar?.revision === revision && chunks.length) {
        const extension = capture.mimeType.includes("mp4") ? "m4a" : "webm";
        ask("", new File(chunks, "recording." + extension, {type: capture.mimeType}));
      }
    };
    capture.start();
    micTimer = setTimeout(() => { if (capture.state === "recording") capture.stop(); }, 30000);
    $("record-voice").textContent = "結束錄音並送出";
    speechStatus("錄音中，最長 30 秒。");
  } catch {
    recorder = null;
    if (stream) stream.getTracks().forEach(track => track.stop());
    speechStatus("無法使用麥克風。請確認瀏覽器權限，或選擇錄音檔。");
  } finally { speechBusy = false; updateSpeechButtons(); }
});

const speechFields = {
  asr: {base: "Base URL", model: "模型", language: "語言代碼（可空白）"},
  llm: {base: "Base URL", model: "模型", instruction: "系統提示詞（可空白）"},
  tts: {provider: "語音服務", base: "Base URL", model: "模型", voice: "音色"}
};
const edgeVoices = [
  ["zh-HK-WanLungNeural", "香港粵語 · 男聲 WanLung"],
  ["zh-HK-HiuMaanNeural", "香港粵語 · 女聲 HiuMaan"],
  ["zh-HK-HiuGaaiNeural", "香港粵語 · 女聲 HiuGaai"]
];

$("speech-settings").onclick = action(async () => {
  const settings = await api("speech/settings");
  const fields = $("speech-config-fields");
  fields.replaceChildren();
  for (const [stage, definitions] of Object.entries(speechFields)) {
    const box = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = stage.toUpperCase();
    box.append(legend);
    for (const [field, labelText] of Object.entries({...definitions, apiKey: "專用 API Key"})) {
      const label = document.createElement("label");
      label.textContent = labelText;
      const input = document.createElement(field === "provider" ? "select" : "input");
      input.name = stage + "." + field;
      if (field === "provider") {
        input.add(new Option("Edge TTS 直連", "edge-direct"));
        input.add(new Option("OpenAI 相容", "openai"));
      } else {
        input.type = field === "apiKey" ? "password" : field === "base" ? "url" : "text";
      }
      input.value = settings[stage][field] || "";
      input.required = ["base", "model", "voice"].includes(field);
      if (field === "apiKey") input.placeholder = settings[stage].hasDedicatedKey ? "已儲存，留空保留現有金鑰" : "需要專用金鑰才填寫";
      label.append(input);
      box.append(label);
    }
    if (settings[stage].hasDedicatedKey) {
      const label = document.createElement("label");
      const clear = document.createElement("input");
      clear.type = "checkbox";
      clear.name = stage + ".clearKey";
      label.append(clear, "清除專用金鑰");
      box.append(label);
    }
    if (stage === "tts") {
      const provider = box.querySelector('select[name="tts.provider"]');
      const voiceInput = box.querySelector('input[name="tts.voice"]');
      const voiceLabel = voiceInput.parentElement;
      const edgeVoice = document.createElement("select");
      edgeVoice.className = "edge-voice";
      edgeVoice.name = "tts.voice";
      for (const [value, label] of edgeVoices) edgeVoice.add(new Option(label, value));
      edgeVoice.add(new Option("自訂 Edge 音色", "custom"));
      const savedEdgeVoice = settings.tts.provider === "edge-direct" ? settings.tts.voice : "";
      edgeVoice.value = savedEdgeVoice || "zh-HK-HiuMaanNeural";
      if (!edgeVoice.value) edgeVoice.value = "custom";
      if (settings.tts.provider === "edge-direct") voiceInput.value = "";
      const edgeLabel = document.createElement("label");
      edgeLabel.append("音色", edgeVoice);
      voiceLabel.after(edgeLabel);

      const custom = document.createElement("input");
      custom.type = "text";
      custom.placeholder = "音色代碼";
      custom.required = true;
      custom.name = "tts.voice";
      custom.value = edgeVoice.value === "custom" ? savedEdgeVoice : "";
      const customLabel = document.createElement("label");
      customLabel.append("自訂 Edge 音色代碼", custom);
      edgeLabel.after(customLabel);

      const updateFields = () => {
        const edge = provider.value === "edge-direct";
        const useCustom = edge && edgeVoice.value === "custom";
        edgeLabel.hidden = !edge;
        edgeVoice.disabled = !edge;
        edgeVoice.name = useCustom ? "" : "tts.voice";
        voiceLabel.hidden = voiceInput.disabled = edge;
        custom.disabled = customLabel.hidden = !useCustom;
        for (const field of ["base", "model", "apiKey", "clearKey"]) {
          const input = box.querySelector('[name="tts.' + field + '"]');
          if (input) {
            input.disabled = edge;
            input.parentElement.hidden = edge;
          }
        }
      };
      provider.onchange = updateFields;
      edgeVoice.onchange = updateFields;
      updateFields();
    }
    fields.append(box);
  }
  $("speech-config-status").hidden = true;
  $("speech-dialog").showModal();
});
$("close-speech-config").onclick = () => $("speech-dialog").close();
$("speech-config").onsubmit = async event => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const body = {};
  for (const [stage, definitions] of Object.entries(speechFields)) {
    body[stage] = Object.fromEntries([...Object.keys(definitions), "apiKey"].map(field => [field, form.get(stage + "." + field) || ""]));
    body[stage].clearKey = form.has(stage + ".clearKey");
  }
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    await api("speech/settings", body);
    for (const input of $("speech-config-fields").querySelectorAll('input[type="password"]')) input.value = "";
    $("speech-dialog").close();
    notice("語音服務設定已儲存。");
  } catch (error) {
    $("speech-config-status").textContent = error.message;
    $("speech-config-status").hidden = false;
  } finally { button.disabled = false; }
};

async function poll() {
  try { await refresh(); }
  catch (error) { notice(error.message); }
  finally { setTimeout(poll, 1800); }
}
poll();
requestAnimationFrame(animate);
