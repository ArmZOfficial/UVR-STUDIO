// UTWO UVR Studio — UI Controller, i18n, Wavesurfer-style Canvas & Sample-Accurate Web Audio Stem Mixer

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const dialog = window.__TAURI__.dialog;
const opener = window.__TAURI__.opener;

const STEM_COLORS = {
  "Lead Vocals": "#8bc8f5",
  Harmonies: "#f6a66b",
  Vocals: "#8bc8f5",
  Instrumental: "#7ce0a3",
  Drums: "#ff8a80",
  Bass: "#ffd257",
  Guitar: "#f66bb0",
  Piano: "#c084fc",
  Other: "#b4b4bb",
};

const SIMPLE_PRESET_MAP = {
  vocal_inst: {
    best: "vocal_bs_roformer",
    fast: "vocal_fast_onnx",
  },
  vocal_harmo: {
    best: "vocal_fv7_harmo_becruily",
    fast: "vocal_fv7_harmo_gabox",
  },
  stems: {
    best: "stems_6_bs_roformer_sw",
    fast: "stems_6_htdemucs",
  },
};

const RECOMMENDED_IDS = new Set([
  "vocal_bs_roformer",
  "vocal_fv7_harmo_becruily",
  "stems_6_bs_roformer_sw",
]);
const WAVE_PAD_X = 16;
const WAVE_PAD_Y = 10;

// =====================================================================
// i18n (Thai default, offline strings.json)
// =====================================================================
let STRINGS = {};
let LANG = localStorage.getItem("uvr.lang") || "th";
if (LANG !== "th" && LANG !== "en") LANG = "th";

function t(key, vars = {}) {
  const raw = STRINGS[LANG]?.[key] ?? STRINGS.en?.[key] ?? key;
  return String(raw).replace(/\{(\w+)\}/g, (_, k) => (vars[k] !== undefined && vars[k] !== null ? String(vars[k]) : ""));
}

function applyI18n(root = document) {
  document.documentElement.lang = LANG;
  root.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });
  root.querySelectorAll("[data-i18n-title]").forEach((node) => {
    node.title = t(node.dataset.i18nTitle);
  });
  root.querySelectorAll("[data-i18n-aria]").forEach((node) => {
    node.setAttribute("aria-label", t(node.dataset.i18nAria));
  });
}

async function loadStrings() {
  try {
    const resp = await fetch("strings.json");
    STRINGS = await resp.json();
  } catch {
    STRINGS = { th: {}, en: {} };
  }
  applyI18n();
  syncLangButtons();
}

// =====================================================================
// Application State
// =====================================================================
const state = {
  system: null,
  presets: [],
  activeCategory: ["vocal_inst", "vocal_harmo", "stems"].includes(localStorage.getItem("uvr.mode"))
    ? localStorage.getItem("uvr.mode")
    : "vocal_inst",
  quality: localStorage.getItem("uvr.quality") === "fast" ? "fast" : "best",
  customPresetId: localStorage.getItem("uvr.customPreset") || null,
  selectedModel: "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
  outputFormat: ["WAV", "FLAC", "MP3"].includes(localStorage.getItem("uvr.format"))
    ? localStorage.getItem("uvr.format")
    : "WAV",
  autoOpenFolder: localStorage.getItem("uvr.autoOpenFolder") !== "false",
  deviceMode: ["auto", "cuda", "mps", "directml", "hybrid", "cpu"].includes(localStorage.getItem("uvr.device"))
    ? localStorage.getItem("uvr.device")
    : "auto",
  availableDevices: ["auto", "cpu"],
  openDeviceDropdown: null, // 'sidebar' | 'menu' | null
  setupStatus: { active: false, stage: "", message: "" },
  inputFile: null, // AudioInfo
  isSeparating: false,
  isCancelling: false,
  isInitializing: false,
  hasSeparated: false,
  lastStemCount: 0,
  jobOutputDir: null,
  defaultOutputDir: null,
  _warmedOnce: false,
  musicAnalysis: null,
  isAnalyzingMusic: false,
  _analysisToken: 0,

  // Dialog & popover UI state
  menuOpen: false,
  dialogOpen: false,
  dialogCategory: "vocal_inst",
  pendingPresetId: null,

  // Auto-updater state
  appVersion: "",
  update: {
    status: "idle", // idle | checking | available | downloading | verifying | ready | installing
    info: null,
    downloaded: 0,
    total: 0,
    percent: 0,
    dialogOpen: false,
    notifiedVersion: null,
  },

  // Hover preview state (synchronized across all lanes)
  hoverFrac: null,
  hoverLaneIdx: -1,
  waveRafPending: false,

  // Mixer audio state (preserved)
  audioCtx: null,
  masterGainNode: null,
  masterGain: 1.0,
  playbackRate: 1.0,
  duration: 0,
  offsetSec: 0,
  startedAtCtx: 0,
  isPlaying: false,
  compareOriginal: false,
  originalBuffer: null,
  originalSource: null,
  originalGainNode: null,
  stems: [],
  rafId: null,
};

// =====================================================================
// DOM References (all legacy IDs preserved)
// =====================================================================
const el = {
  pillGpu: document.getElementById("pill-gpu"),
  gpuLabel: document.getElementById("gpu-label"),
  pillOnnx: document.getElementById("pill-onnx"),
  onnxLabel: document.getElementById("onnx-label"),
  btnUnloadVram: document.getElementById("btn-unload-vram"),
  btnCheckUpdate: document.getElementById("btn-check-update"),
  btnCheckUpdateLabel: document.getElementById("btn-check-update-label"),
  appVersionLabel: document.getElementById("app-version-label"),
  btnUpdatePill: document.getElementById("btn-update-pill"),
  updatePillLabel: document.getElementById("update-pill-label"),
  btnOpenOutput: document.getElementById("btn-open-output"),
  btnMore: document.getElementById("btn-more"),
  moreMenu: document.getElementById("more-menu"),
  menuDeviceDropdown: document.getElementById("menu-device-dropdown"),
  btnMenuPickModel: document.getElementById("btn-menu-pick-model"),
  langSelector: document.getElementById("lang-selector"),

  step1Title: document.getElementById("step1-title"),
  btnBrowse: document.getElementById("btn-browse"),
  dropzone: document.getElementById("dropzone"),
  dropEmpty: document.getElementById("drop-empty"),
  dropLoaded: document.getElementById("drop-loaded"),
  fileName: document.getElementById("file-name"),
  fileMeta: document.getElementById("file-meta"),

  step2Card: document.getElementById("step2-card"),
  step2Title: document.getElementById("step2-title"),
  step2LockedMsg: document.getElementById("step2-locked-msg"),
  step2BusyMsg: document.getElementById("step2-busy-msg"),
  step2Controls: document.getElementById("step2-controls"),
  qualitySelector: document.getElementById("quality-selector"),
  deviceDropdown: document.getElementById("device-dropdown"),
  customModelBox: document.getElementById("custom-model-box"),
  customModelName: document.getElementById("custom-model-name"),
  btnCustomChange: document.getElementById("btn-custom-change"),
  btnCustomReset: document.getElementById("btn-custom-reset"),
  simpleModelRow: document.getElementById("simple-model-row"),
  simpleModelLine: document.getElementById("simple-model-line"),
  btnOpenModels: document.getElementById("btn-open-models"),

  step3Head: document.getElementById("step3-head"),
  step3Title: document.getElementById("step3-title"),
  step3FormatWrap: document.getElementById("step3-format-wrap"),
  formatHint: document.getElementById("format-hint"),
  btnSeparate: document.getElementById("btn-separate"),
  btnSeparateText: document.getElementById("btn-separate-text"),
  step3DoneLine: document.getElementById("step3-done-line"),
  step3DoneText: document.getElementById("step3-done-text"),
  progressBox: document.getElementById("progress-box"),
  progressStage: document.getElementById("progress-stage"),
  progressPct: document.getElementById("progress-pct"),
  progressFill: document.getElementById("progress-fill"),
  progressMsg: document.getElementById("progress-msg"),
  btnCancel: document.getElementById("btn-cancel"),
  btnCancelText: document.getElementById("btn-cancel-text"),
  btnCancelStage: document.getElementById("btn-cancel-stage"),
  btnCancelStageText: document.getElementById("btn-cancel-stage-text"),

  transportBar: document.getElementById("transport-bar"),
  transportRight: document.getElementById("transport-right"),
  transportLockedNote: document.getElementById("transport-locked-note"),
  btnPlay: document.getElementById("btn-play"),
  iconPlay: document.getElementById("icon-play"),
  iconPause: document.getElementById("icon-pause"),
  btnStop: document.getElementById("btn-stop"),
  btnAb: document.getElementById("btn-ab"),
  timeCurrent: document.getElementById("time-current"),
  timeTotal: document.getElementById("time-total"),
  speedSlider: document.getElementById("speed-slider"),
  speedVal: document.getElementById("speed-val"),
  toggleAutoOpen: document.getElementById("toggle-auto-open"),
  masterSlider: document.getElementById("master-slider"),
  masterVal: document.getElementById("master-val"),
  btnExportMix: document.getElementById("btn-export-mix"),

  mixerEmpty: document.getElementById("mixer-empty"),
  emptyDropBtn: document.getElementById("empty-drop-btn"),
  processingStage: document.getElementById("processing-stage"),
  skeletonLanes: document.getElementById("skeleton-lanes"),
  processingCard: document.getElementById("processing-card"),
  procPct: document.getElementById("proc-pct"),
  procTitle: document.getElementById("proc-title"),
  procBody: document.getElementById("proc-body"),

  mixerWorkspace: document.getElementById("mixer-workspace"),
  mixSummary: document.getElementById("mix-summary"),
  origBadge: document.getElementById("orig-badge"),
  musicInfoBar: document.getElementById("music-info-bar"),
  musicInfoLoading: document.getElementById("music-info-loading"),
  musicInfoChips: document.getElementById("music-info-chips"),
  valKey: document.getElementById("val-key"),
  valCamelot: document.getElementById("val-camelot"),
  valBpm: document.getElementById("val-bpm"),
  valTimesig: document.getElementById("val-timesig"),
  btnResetMix: document.getElementById("btn-reset-mix"),
  btnOpenJobDir: document.getElementById("btn-open-job-dir"),
  stemLanes: document.getElementById("stem-lanes"),

  modelDialog: document.getElementById("model-dialog"),
  btnCloseModels: document.getElementById("btn-close-models"),
  dialogCategorySeg: document.getElementById("dialog-category-seg"),
  presetList: document.getElementById("preset-list"),
  btnDialogReset: document.getElementById("btn-dialog-reset"),
  btnDialogApply: document.getElementById("btn-dialog-apply"),

  updateDialog: document.getElementById("update-dialog"),
  updateDialogTitle: document.getElementById("update-dialog-title"),
  updateVerCurrent: document.getElementById("update-ver-current"),
  updateVerLatest: document.getElementById("update-ver-latest"),
  updateSizeLabel: document.getElementById("update-size-label"),
  btnCloseUpdate: document.getElementById("btn-close-update"),
  updateNotesBox: document.getElementById("update-notes-box"),
  updateProgressWrap: document.getElementById("update-progress-wrap"),
  updateProgressFill: document.getElementById("update-progress-fill"),
  updateProgressText: document.getElementById("update-progress-text"),
  updateProgressPct: document.getElementById("update-progress-pct"),
  updateBusyNote: document.getElementById("update-busy-note"),
  updateDevNote: document.getElementById("update-dev-note"),
  btnUpdateGithub: document.getElementById("btn-update-github"),
  btnUpdateLater: document.getElementById("btn-update-later"),
  btnUpdateAction: document.getElementById("btn-update-action"),

  dragOverlay: document.getElementById("drag-overlay"),
  toastRoot: document.getElementById("toast-root"),
};

// =====================================================================
// Formatting & Helpers
// =====================================================================
function toast(msg, kind = "info") {
  const div = document.createElement("div");
  div.className = `toast ${kind === "ok" ? "toast-ok" : kind === "err" ? "toast-err" : ""}`;
  div.textContent = msg;
  const ttl = kind === "err" ? 12000 : 4200;
  const timer = setTimeout(() => div.remove(), ttl);
  div.addEventListener("dblclick", () => {
    clearTimeout(timer);
    div.remove();
  });
  el.toastRoot.appendChild(div);
}

function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
}

function fmtShortDur(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const total = Math.round(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function fmtPct(gain) {
  return `${Math.round(gain * 100)}%`;
}

function fmtDb(gain) {
  if (gain <= 0.001) return "-∞ dB";
  const db = 20 * Math.log10(gain);
  return `${db >= 0 ? "+" : ""}${db.toFixed(1)} dB`;
}

function stemStreamUrl(filePath) {
  return `http://stem.localhost/audio?path=${encodeURIComponent(filePath)}`;
}

function getPresetById(id) {
  return state.presets.find((p) => p.id === id) || null;
}

function getPresetName(preset) {
  if (!preset) return "—";
  const key = `preset.${preset.id}.name`;
  const val = t(key);
  return val === key ? preset.name : val;
}

function getPresetTag(preset) {
  if (!preset) return "";
  const key = `preset.${preset.id}.tag`;
  const val = t(key);
  return val === key ? preset.badge || "" : val;
}

function getPresetDesc(preset) {
  if (!preset) return "";
  const key = `preset.${preset.id}.desc`;
  const val = t(key);
  return val === key ? preset.description || "" : val;
}

function resolveActivePreset() {
  if (!state.presets.length) return null;

  if (state.customPresetId) {
    const custom = getPresetById(state.customPresetId);
    if (custom) {
      state.activeCategory = custom.category;
      state.selectedModel = custom.model_filename;
      return custom;
    }
    state.customPresetId = null;
    localStorage.removeItem("uvr.customPreset");
  }

  const mappedId = SIMPLE_PRESET_MAP[state.activeCategory]?.[state.quality];
  let preset = mappedId ? getPresetById(mappedId) : null;
  if (!preset) {
    const fallbackId = SIMPLE_PRESET_MAP[state.activeCategory]?.best;
    preset = (fallbackId && getPresetById(fallbackId)) || state.presets.find((p) => p.category === state.activeCategory) || state.presets[0];
  }
  if (preset) {
    state.selectedModel = preset.model_filename;
  }
  return preset;
}

// =====================================================================
// System Status & UI Synchronization
// =====================================================================
function isMacPlatform() {
  const plat = state.system?.worker?.platform;
  if (plat) return plat === "macos";
  return /mac/i.test(navigator.platform || navigator.userAgent || "");
}

function getEffectiveDeviceMode() {
  const avail = state.availableDevices?.length ? state.availableDevices : ["auto", "cpu"];
  if (state.deviceMode && avail.includes(state.deviceMode)) return state.deviceMode;
  return state.system?.worker?.default_device || (avail.includes("auto") ? "auto" : avail[0]) || "cpu";
}

function getResolvedBackendMode(mode) {
  const m = mode || getEffectiveDeviceMode();
  if (m === "auto") {
    const w = state.system?.worker;
    return w?.auto_resolved_device || w?.backend || "cpu";
  }
  return m;
}

function getDeviceShortLabel(mode) {
  const resolved = getResolvedBackendMode(mode);
  const key = `device.${resolved}.short`;
  const val = t(key);
  return val === key ? t(`device.${resolved}`) : val;
}

function getDeviceLabel(mode) {
  return getDeviceShortLabel(mode);
}

function getDeviceCatalog() {
  const w = state.system?.worker || {};
  const mac = isMacPlatform();
  const avail = new Set(state.availableDevices?.length ? state.availableDevices : ["auto", "cpu"]);
  const gpuName = w.gpu_name || "";
  const cpuName = w.cpu_name || "";

  const opts = [
    {
      id: "auto",
      title: t("device.auto"),
      sub: t("device.auto.desc"),
      badge: t("device.badge.recommended"),
      badgeClass: "badge-rec",
      supported: true,
    },
  ];

  if (mac) {
    const mpsSub =
      avail.has("mps") && gpuName
        ? gpuName
        : avail.has("mps")
        ? t("device.mps.desc")
        : t("device.unavail.mps");
    opts.push({
      id: "mps",
      title: t("device.mps"),
      sub: mpsSub,
      badge: t("device.badge.gpu"),
      badgeClass: "badge-gpu",
      supported: avail.has("mps"),
      unavailHint: t("device.unavail.mps"),
    });
  } else {
    if (avail.has("cuda") || !avail.has("directml")) {
      const cudaSub =
        avail.has("cuda") && gpuName
          ? gpuName
          : avail.has("cuda")
          ? t("device.cuda.desc")
          : t("device.unavail.cuda");
      opts.push({
        id: "cuda",
        title: t("device.cuda"),
        sub: cudaSub,
        badge: t("device.badge.gpu"),
        badgeClass: "badge-gpu",
        supported: avail.has("cuda"),
        unavailHint: t("device.unavail.cuda"),
      });
    }
    if (avail.has("directml")) {
      opts.push({
        id: "directml",
        title: t("device.directml"),
        sub: gpuName || t("device.directml.desc"),
        badge: t("device.badge.gpu"),
        badgeClass: "badge-gpu",
        supported: true,
      });
    }
    if (avail.has("hybrid")) {
      opts.push({
        id: "hybrid",
        title: t("device.hybrid"),
        sub: t("device.hybrid.desc"),
        badge: t("device.badge.hybrid"),
        badgeClass: "badge-hybrid",
        supported: true,
      });
    }
  }

  opts.push({
    id: "cpu",
    title: t("device.cpu"),
    sub: cpuName && state.system ? `${cpuName} · ${t("device.cpu.desc")}` : t("device.cpu.desc"),
    badge: t("device.badge.cpu"),
    badgeClass: "badge-cpu",
    supported: true,
  });

  return opts;
}

function closeDeviceDropdowns() {
  if (!state.openDeviceDropdown) return;
  state.openDeviceDropdown = null;
  renderDeviceUI();
}

function toggleDeviceDropdown(which) {
  if (state.isSeparating) return;
  state.openDeviceDropdown = state.openDeviceDropdown === which ? null : which;
  renderDeviceUI();
}

function renderDeviceUI() {
  const mode = getEffectiveDeviceMode();
  const resolved = getResolvedBackendMode(mode);
  const busy = state.isSeparating;
  const catalog = getDeviceCatalog();
  const activeOpt = catalog.find((o) => o.id === mode) || catalog[0];

  const triggerTitle = activeOpt ? activeOpt.title : t("device.auto");
  let triggerSub = "";
  if (!state.system) {
    triggerSub = state.setupStatus.active
      ? t(`status.setup.${state.setupStatus.stage || "installing"}`)
      : t("status.gpu.loading");
  } else if (mode === "auto") {
    triggerSub = t("device.auto.using", { backend: getDeviceShortLabel(resolved) });
  } else {
    triggerSub = activeOpt?.sub || t(`device.hint.${mode}`);
  }

  const checkSvg =
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>';

  const dropdowns = [
    { key: "sidebar", root: el.deviceDropdown },
    { key: "menu", root: el.menuDeviceDropdown },
  ];

  for (const { key, root } of dropdowns) {
    if (!root) continue;
    const isOpen = !busy && state.openDeviceDropdown === key;
    root.classList.toggle("is-open", isOpen);

    const trigger = root.querySelector(".device-trigger");
    const titleEl = root.querySelector(".device-trigger-title");
    const subEl = root.querySelector(".device-trigger-sub");
    const menuEl = root.querySelector(".device-menu");

    if (trigger) {
      trigger.disabled = busy;
      trigger.setAttribute("aria-expanded", String(isOpen));
      trigger.title = t(`device.hint.${mode}`);
    }
    if (titleEl) titleEl.textContent = triggerTitle;
    if (subEl) subEl.textContent = triggerSub;

    if (menuEl) {
      menuEl.classList.toggle("hidden", !isOpen);
      menuEl.innerHTML = "";
      for (const opt of catalog) {
        const selected = opt.id === mode;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `device-opt${selected ? " active" : ""}`;
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", String(selected));
        btn.disabled = busy || !opt.supported;
        btn.title = opt.supported ? t(`device.hint.${opt.id}`) : opt.unavailHint || "";

        const checkSpan = document.createElement("span");
        checkSpan.className = "device-opt-check";
        checkSpan.setAttribute("aria-hidden", "true");
        checkSpan.innerHTML = checkSvg;

        const copySpan = document.createElement("span");
        copySpan.className = "device-opt-copy";
        const tSpan = document.createElement("span");
        tSpan.className = "device-opt-title";
        tSpan.textContent = opt.title;
        const sSpan = document.createElement("span");
        sSpan.className = "device-opt-sub";
        sSpan.textContent = opt.sub;
        copySpan.append(tSpan, sSpan);

        const badgeSpan = document.createElement("span");
        badgeSpan.className = `device-badge ${opt.badgeClass}`;
        badgeSpan.textContent = opt.badge;

        btn.append(checkSpan, copySpan, badgeSpan);
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          setDeviceMode(opt.id);
        });
        menuEl.appendChild(btn);
      }
    }
  }

  if (el.procBody) {
    el.procBody.textContent = t("progress.card.body", { device: getDeviceLabel(mode) });
  }
}

function setDeviceMode(nextMode) {
  if (state.isSeparating) return;
  if (!state.availableDevices.includes(nextMode)) return;
  const prevResolved = getResolvedBackendMode(getEffectiveDeviceMode());
  state.deviceMode = nextMode;
  state.openDeviceDropdown = null;
  localStorage.setItem("uvr.device", nextMode);
  renderDeviceUI();
  updateGpuStatusUI();

  // If user switches to pure CPU mode, release any warmed-up GPU VRAM immediately
  if (nextMode === "cpu" && prevResolved !== "cpu" && state.system) {
    invoke("unload_vram").catch(() => {});
  }
}

function updateGpuStatusUI() {
  el.pillGpu.classList.remove("pill-loading", "pill-err", "pill-ok", "pill-busy");
  const mode = getEffectiveDeviceMode();
  const resolved = getResolvedBackendMode(mode);

  if (state.isSeparating) {
    el.pillGpu.classList.add("pill-busy");
    el.gpuLabel.textContent = t("status.gpu.busy", { device: getDeviceLabel(mode) });
    return;
  }
  if (!state.system) {
    el.pillGpu.classList.add("pill-loading");
    if (state.setupStatus.active) {
      const stageKey = `status.setup.${state.setupStatus.stage || "installing"}`;
      const label = t(stageKey);
      el.gpuLabel.textContent = label === stageKey ? t("status.setup.installing") : label;
      el.pillGpu.title = state.setupStatus.message || el.gpuLabel.textContent;
    } else {
      el.gpuLabel.textContent = t("status.gpu.loading");
      el.pillGpu.title = "";
    }
    return;
  }

  const w = state.system.worker;
  const onnx = state.system.onnx_cpp;
  const gb = w.vram_mb ? ` · ${(w.vram_mb / 1024).toFixed(0)}GB` : "";
  const cpuLabel = w.cpu_name || "CPU";

  el.pillGpu.classList.add("pill-ok");
  if (resolved === "cuda") {
    el.gpuLabel.textContent = t("status.gpu.ready");
    el.pillGpu.title = `${w.gpu_name}${gb} (CUDA) · ${t(`device.hint.${mode}`)}`;
  } else if (resolved === "mps") {
    el.gpuLabel.textContent = t("status.mps.ready");
    el.pillGpu.title = `${w.gpu_name} · ${t(`device.hint.${mode}`)}`;
  } else if (resolved === "directml") {
    el.gpuLabel.textContent = t("status.directml.ready");
    el.pillGpu.title = `${w.gpu_name} · ${t(`device.hint.${mode}`)}`;
  } else if (resolved === "hybrid") {
    el.gpuLabel.textContent = t("status.hybrid.ready");
    el.pillGpu.title = `${w.gpu_name}${gb} + ${cpuLabel} · ${t(`device.hint.${mode}`)}`;
  } else {
    el.gpuLabel.textContent = t("status.cpu.ready");
    el.pillGpu.title = `${cpuLabel} · ${t(`device.hint.${mode}`)}`;
  }

  const backendText = w.cuda_available
    ? `CUDA ${t("status.ok")}`
    : w.mps_available || w.backend === "mps"
    ? `Apple MPS ${t("status.ok")}`
    : w.directml_available
    ? `DirectML ${t("status.ok")}`
    : `CPU ${t("status.ok")}`;
  const onnxText = onnx && onnx.linked ? t("status.ok") : t("status.off");

  el.pillOnnx.classList.toggle("pill-ok", !!(onnx && onnx.linked));
  el.onnxLabel.textContent = t("status.detail", { backend: backendText, onnx: onnxText });
}

async function initSystem() {
  if (state.isInitializing) return;
  state.isInitializing = true;
  try {
    const status = await invoke("get_system_status");
    state.setupStatus = { active: false, stage: "", message: "" };
    state.system = status;
    state.defaultOutputDir = status.default_output_dir;
    const w = status.worker;
    state.presets = w.presets || [];

    const hasGpu =
      w.backend === "cuda" ||
      w.cuda_available ||
      w.backend === "mps" ||
      w.mps_available ||
      w.backend === "directml" ||
      w.directml_available;
    state.availableDevices = Array.isArray(w.available_devices) && w.available_devices.length
      ? w.available_devices
      : w.cuda_available
      ? ["auto", "cuda", "hybrid", "cpu"]
      : w.mps_available || w.backend === "mps"
      ? ["auto", "mps", "cpu"]
      : w.directml_available
      ? ["auto", "directml", "cpu"]
      : ["auto", "cpu"];

    // Migrate old saved "hybrid" on macOS/DirectML cleanly to "auto"
    if (!state.deviceMode || !state.availableDevices.includes(state.deviceMode)) {
      state.deviceMode = w.default_device || "auto";
    }

    // On CPU-only PCs with no saved custom choice, default quality to fast (Kim Vocal 2 ONNX)
    if (!hasGpu && !localStorage.getItem("uvr.quality") && !state.customPresetId) {
      state.quality = "fast";
    }

    renderDeviceUI();
    updateGpuStatusUI();
    renderStep2UI();
    if (state.dialogOpen) renderDialogPresets();
    updateSidebarState();

    // Silent background VRAM pre-warm on CUDA (skipped if user selected CPU-only mode)
    const activePreset = resolveActivePreset();
    const activeDevice = getEffectiveDeviceMode();
    const resolvedDevice = getResolvedBackendMode(activeDevice);
    if (
      (w.backend === "cuda" || w.cuda_available) &&
      resolvedDevice !== "cpu" &&
      !state._warmedOnce &&
      activePreset &&
      activePreset.downloaded
    ) {
      state._warmedOnce = true;
      invoke("warmup_model", {
        modelFilename: activePreset.model_filename,
        deviceMode: activeDevice,
      }).catch(() => {});
    }
  } catch (err) {
    state.setupStatus = { active: false, stage: "", message: "" };
    el.pillGpu.classList.remove("pill-loading", "pill-ok", "pill-busy");
    el.pillGpu.classList.add("pill-err");
    el.gpuLabel.textContent = t("status.gpu.error");
    el.pillGpu.title = String(err);
    renderDeviceUI();
    toast(t("toast.error", { msg: err }), "err");
  } finally {
    state.isInitializing = false;
  }
}

function renderFileMeta() {
  if (!state.inputFile) return;
  const info = state.inputFile;
  const ext = (info.filename.split(".").pop() || "AUDIO").toUpperCase();
  const chLabel = info.channels === 1 ? t("channels.mono") : t("channels.stereo");
  el.fileName.textContent = info.filename;
  el.fileMeta.textContent = t("step1.meta", {
    duration: fmtShortDur(info.duration_sec),
    format: ext,
    channels: chLabel,
  });
}

function renderStep2UI() {
  const active = resolveActivePreset();

  // Mode choice cards
  document.querySelectorAll(".mode-choice").forEach((btn) => {
    const m = btn.dataset.mode;
    const hasCategory = !state.presets.length || state.presets.some((p) => p.category === m);
    btn.classList.toggle("hidden", !hasCategory);
    btn.setAttribute("aria-pressed", String(state.activeCategory === m));
  });

  // Quality buttons (only show if corresponding preset exists in worker)
  el.qualitySelector.querySelectorAll("button[data-quality]").forEach((btn) => {
    const q = btn.dataset.quality;
    const mappedId = SIMPLE_PRESET_MAP[state.activeCategory]?.[q];
    const available = !state.presets.length || !mappedId || !!getPresetById(mappedId);
    btn.classList.toggle("hidden", !available);
    const pressed = !state.customPresetId && state.quality === q;
    btn.setAttribute("aria-pressed", String(pressed));
    btn.classList.toggle("active", pressed);
  });

  if (state.customPresetId && active) {
    el.customModelBox.classList.remove("hidden");
    el.simpleModelRow.classList.add("hidden");
    el.customModelName.textContent = getPresetName(active);
  } else {
    el.customModelBox.classList.add("hidden");
    el.simpleModelRow.classList.remove("hidden");
    if (active) {
      el.simpleModelLine.textContent = t("model.line", {
        model: getPresetName(active),
        state: active.downloaded ? t("model.cached") : t("model.download"),
      });
    } else {
      el.simpleModelLine.textContent = "—";
    }
  }
}

function renderFormatUI() {
  document.querySelectorAll("#format-selector .seg-btn").forEach((btn) => {
    const active = btn.dataset.format === state.outputFormat;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  el.formatHint.textContent = t(`fmt.${state.outputFormat}`);
}

function updateSidebarState() {
  const hasFile = !!state.inputFile;
  const busy = state.isSeparating;
  const active = resolveActivePreset();

  // Step 1
  el.step1Title.textContent = hasFile ? t("step1.titleLoaded") : t("step1.title");
  el.btnBrowse.classList.toggle("hidden", !hasFile || busy);
  el.dropEmpty.classList.toggle("hidden", hasFile);
  el.dropLoaded.classList.toggle("hidden", !hasFile);
  el.dropzone.classList.toggle("is-locked", busy);

  // Step 2 locking
  const lockStep2 = !hasFile || busy;
  el.step2Card.classList.toggle("is-locked", lockStep2);
  el.step2LockedMsg.classList.toggle("hidden", hasFile || busy);
  el.step2BusyMsg.classList.toggle("hidden", !busy);
  el.step2Controls.classList.toggle("hidden", !hasFile || busy);

  if (busy && active) {
    el.step2Title.textContent =
      state.activeCategory === "stems"
        ? t("mode.stems.title")
        : state.activeCategory === "vocal_harmo"
        ? t("mode.harmo.title")
        : t("mode.vi.title");
    const qLabel = state.customPresetId
      ? getPresetName(active)
      : state.quality === "fast"
      ? t("quality.fast")
      : t("quality.best");
    el.step2BusyMsg.textContent = `${t("tracks", { n: active.stems.length })} · ${qLabel} · ${getDeviceLabel()}`;
  } else {
    el.step2Title.textContent = t("step2.title");
  }

  // Step 3
  el.step3Head.classList.toggle("step-dim", !hasFile);
  el.step3Title.textContent = busy ? t("action.separating") : t("step3.title");
  el.step3FormatWrap.classList.toggle("hidden", !hasFile || busy);
  el.btnSeparate.classList.toggle("hidden", busy);
  el.btnSeparate.disabled = !hasFile || !state.system || busy;
  el.btnSeparateText.textContent = state.hasSeparated ? t("action.separateAgain") : t("action.separate");
  el.step3DoneLine.classList.toggle("hidden", busy || !state.hasSeparated);
  if (state.hasSeparated) {
    el.step3DoneText.textContent = t("action.done", { n: state.lastStemCount });
  }
  el.progressBox.classList.toggle("hidden", !busy);
  el.progressPct.classList.toggle("hidden", !busy);
  if (el.btnCancel) {
    el.btnCancel.classList.toggle("hidden", !busy);
    el.btnCancel.disabled = !busy || state.isCancelling;
  }
  if (el.btnCancelStage) {
    el.btnCancelStage.disabled = !busy || state.isCancelling;
  }
  const cancelLabel = state.isCancelling ? t("action.cancelling") : t("action.cancel");
  if (el.btnCancelText) el.btnCancelText.textContent = cancelLabel;
  if (el.btnCancelStageText) el.btnCancelStageText.textContent = cancelLabel;

  // Transport bar & right stage visibility
  const showTransport = busy || state.stems.length > 0;
  el.transportBar.classList.toggle("hidden", !showTransport);
  el.transportBar.classList.toggle("is-processing", busy);
  el.transportRight.classList.toggle("hidden", busy);
  renderUpdateUI();
  el.btnAb.classList.toggle("hidden", busy);
  el.btnStop.classList.toggle("hidden", busy);
  el.transportLockedNote.classList.toggle("hidden", !busy);

  el.mixerEmpty.classList.toggle("hidden", busy || state.stems.length > 0);
  el.processingStage.classList.toggle("hidden", !busy);
  el.mixerWorkspace.classList.toggle("hidden", busy || state.stems.length === 0);

  if (!busy && state.stems.length > 0) {
    for (const stem of state.stems) {
      stem.cachedPath = null;
    }
    scheduleWaveDraw();
  }

  updateGpuStatusUI();
  renderDeviceUI();
}

function renderSkeletonLanes(preset) {
  const stems = preset?.stems?.length ? preset.stems : ["Vocals", "Instrumental"];
  const h = stems.length > 4 ? "90px" : stems.length > 2 ? "128px" : "150px";
  el.skeletonLanes.innerHTML = "";
  stems.forEach((stemName, i) => {
    const color = STEM_COLORS[stemName] || "#b4b4bb";
    const row = document.createElement("div");
    row.className = "glite skeleton-lane";
    row.style.height = h;
    row.innerHTML = `
      <div class="skeleton-lane-left">
        <span class="skeleton-dot" style="background: ${color}"></span>
        <span class="skeleton-name">${t(`stem.${stemName}`)}</span>
      </div>
      <div class="skeleton-lane-right">
        <div class="shim skeleton-bar" style="animation-delay: -${(i * 0.18).toFixed(2)}s"></div>
      </div>
    `;
    el.skeletonLanes.appendChild(row);
  });
}

// =====================================================================
// Custom Model Dialog (5.6.1)
// =====================================================================
function openModelDialog() {
  const active = resolveActivePreset();
  state.dialogCategory = active ? active.category : state.activeCategory;
  state.pendingPresetId = active ? active.id : null;
  state.dialogOpen = true;
  closeMoreMenu();
  el.modelDialog.classList.remove("hidden");
  renderDialogPresets();
}

function closeModelDialog() {
  state.dialogOpen = false;
  el.modelDialog.classList.add("hidden");
}

function renderDialogPresets() {
  el.dialogCategorySeg.querySelectorAll("button[data-category]").forEach((btn) => {
    const active = btn.dataset.category === state.dialogCategory;
    btn.setAttribute("aria-pressed", String(active));
    btn.classList.toggle("active", active);
  });

  const list = state.presets.filter((p) => p.category === state.dialogCategory);
  el.presetList.innerHTML = "";

  for (const p of list) {
    const selected = state.pendingPresetId === p.id;
    const isRec = RECOMMENDED_IDS.has(p.id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `choice preset-card${selected ? " selected" : ""}`;
    btn.setAttribute("aria-pressed", String(selected));
    btn.innerHTML = `
      <span class="radio" aria-hidden="true"></span>
      <span class="choice-copy">
        <span class="preset-top">
          <span class="preset-name">${getPresetName(p)}</span>
          <span class="preset-badge${isRec ? " badge-rec" : ""}">${getPresetTag(p)}</span>
        </span>
        <span class="preset-desc">${getPresetDesc(p)}</span>
        <span class="preset-foot${p.downloaded ? " tag-cached" : ""}">
          ${t("tracks", { n: p.stems.length })} · ${p.downloaded ? t("model.cached") : t("model.download")}
        </span>
      </span>
    `;
    btn.addEventListener("click", () => {
      state.pendingPresetId = p.id;
      renderDialogPresets();
    });
    el.presetList.appendChild(btn);
  }
}

function applyDialogSelection() {
  const p = getPresetById(state.pendingPresetId);
  if (!p) {
    closeModelDialog();
    return;
  }
  state.activeCategory = p.category;
  localStorage.setItem("uvr.mode", p.category);

  const recBest = SIMPLE_PRESET_MAP[p.category]?.best;
  const recFast = SIMPLE_PRESET_MAP[p.category]?.fast;

  if (p.id === recBest) {
    state.quality = "best";
    state.customPresetId = null;
    localStorage.setItem("uvr.quality", "best");
    localStorage.removeItem("uvr.customPreset");
  } else if (p.id === recFast) {
    state.quality = "fast";
    state.customPresetId = null;
    localStorage.setItem("uvr.quality", "fast");
    localStorage.removeItem("uvr.customPreset");
  } else {
    state.customPresetId = p.id;
    localStorage.setItem("uvr.customPreset", p.id);
  }

  state.selectedModel = p.model_filename;
  closeModelDialog();
  renderStep2UI();
  updateSidebarState();
}

function resetDialogToRecommended() {
  state.customPresetId = null;
  state.quality = "best";
  localStorage.setItem("uvr.quality", "best");
  localStorage.removeItem("uvr.customPreset");
  closeModelDialog();
  renderStep2UI();
  updateSidebarState();
}

// =====================================================================
// More Menu Popover
// =====================================================================
function toggleMoreMenu() {
  state.menuOpen = !state.menuOpen;
  el.moreMenu.classList.toggle("hidden", !state.menuOpen);
  el.btnMore.setAttribute("aria-expanded", String(state.menuOpen));
}

function closeMoreMenu() {
  if (!state.menuOpen) return;
  state.menuOpen = false;
  if (state.openDeviceDropdown === "menu") {
    state.openDeviceDropdown = null;
    renderDeviceUI();
  }
  el.moreMenu.classList.add("hidden");
  el.btnMore.setAttribute("aria-expanded", "false");
}

// =====================================================================
// File Loading & Separation Pipeline (Tauri invoke preserved)
// =====================================================================
async function selectAudioPath(filePath) {
  if (!filePath || state.isSeparating) return;
  try {
    const info = await invoke("probe_audio_file", { path: filePath });
    state.inputFile = info;
    renderFileMeta();
    el.timeTotal.textContent = fmtTime(info.duration_sec);
    renderStep2UI();
    updateSidebarState();
    toast(t("toast.loaded"), "ok");
  } catch (err) {
    toast(t("toast.error", { msg: err }), "err");
  }
}

async function openFileDialog() {
  if (state.isSeparating) return;
  const selected = await dialog.open({
    multiple: false,
    filters: [
      { name: "Audio Files", extensions: ["wav", "flac", "mp3", "m4a", "ogg", "aac", "aiff"] },
    ],
  });
  if (typeof selected === "string") {
    await selectAudioPath(selected);
  }
}

function formatFriendlyProgress(stage, percent, rawMessage) {
  const pct = typeof percent === "number" ? Math.max(0, Math.min(100, Math.round(percent))) : null;
  if (stage === "downloading") {
    return t("progress.download", { pct: pct ?? 0 });
  }
  const chunkMatch = rawMessage && rawMessage.match(/(\d+)\s*\/\s*(\d+)/);
  if (stage === "separating" && chunkMatch) {
    return t("progress.chunk", { i: chunkMatch[1], n: chunkMatch[2] });
  }
  if (stage === "loading") return t("status.gpu.loading");
  if (stage === "analyzing") return t("analysis.analyzing");
  if (stage === "saving" || stage === "done") return t("action.separating");
  return t("action.separating");
}

function setProgressUI(pct, friendlyText, rawTitle = "") {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  el.progressPct.textContent = `${clamped}%`;
  el.procPct.textContent = `${clamped}%`;
  el.progressFill.style.width = `${clamped}%`;
  if (friendlyText) {
    el.progressMsg.textContent = friendlyText;
    el.progressMsg.title = rawTitle || friendlyText;
  }
}

async function runSeparation() {
  if (!state.inputFile || state.isSeparating) return;
  const activePreset = resolveActivePreset();
  const stemCount = activePreset?.stems?.length || 2;

  stopPlayback();
  state.isSeparating = true;
  state.isCancelling = false;
  state.musicAnalysis = null;
  state.isAnalyzingMusic = false;
  state._analysisToken += 1;
  renderMusicInfo();
  renderSkeletonLanes(activePreset);
  el.procTitle.textContent = t("progress.card.title", { n: stemCount });
  el.timeCurrent.textContent = fmtTime(0);
  el.timeTotal.textContent = fmtTime(state.inputFile.duration_sec);
  setProgressUI(5, t("status.gpu.loading"));
  updateSidebarState();

  try {
    const res = await invoke("separate_track", {
      req: {
        input_path: state.inputFile.path,
        model_filename: state.selectedModel,
        output_format: state.outputFormat,
        output_dir: null,
        single_stem: null,
        device_mode: getEffectiveDeviceMode(),
      },
    });

    if (state.isCancelling) return;

    state.jobOutputDir = res.output_dir;
    setProgressUI(98, t("action.separating"));

    // Use inline analysis returned alongside renamed stems (falls back to async analyze if missing)
    let analysisPromise = Promise.resolve();
    if (res.analysis) {
      state.musicAnalysis = res.analysis;
      state.isAnalyzingMusic = false;
      renderMusicInfo();
    } else {
      analysisPromise = runMusicAnalysis(res.stems, state.inputFile?.path ?? null);
    }

    await loadStemsIntoMixer(res);

    state.hasSeparated = true;
    state.lastStemCount = res.stems.length;
    setProgressUI(100, t("action.done", { n: res.stems.length }));
    toast(t("toast.separated"), "ok");

    const dirToOpen = state.jobOutputDir || state.defaultOutputDir;
    if (state.autoOpenFolder && dirToOpen) {
      invoke("open_in_explorer", { path: dirToOpen }).catch((err) => {
        console.warn("[auto-open] failed:", err);
      });
    }

    // Refresh cached model status after analysis finishes so worker commands never contend
    analysisPromise.finally(() => initSystem());
  } catch (err) {
    const wasCancelled =
      state.isCancelling || String(err || "").toLowerCase().includes("cancelled");
    if (wasCancelled) {
      toast(t("toast.cancelled"), "info");
      // Quietly warm up a fresh worker so the next separation starts cleanly
      state._warmedOnce = false;
      initSystem();
    } else {
      toast(t("toast.error", { msg: err }), "err");
    }
  } finally {
    state.isSeparating = false;
    state.isCancelling = false;
    updateSidebarState();
  }
}

async function cancelSeparation() {
  if (!state.isSeparating || state.isCancelling) return;
  state.isCancelling = true;
  updateSidebarState();
  try {
    await invoke("cancel_separation");
  } catch (err) {
    console.warn("[cancel] error:", err);
  }
}

function formatBpmValue(bpm) {
  if (!Number.isFinite(bpm) || bpm <= 0) return "—";
  return Math.abs(bpm - Math.round(bpm)) < 0.05 ? String(Math.round(bpm)) : bpm.toFixed(1);
}

function formatAnalysisCopyText(info) {
  if (!info) return "";
  const keyPart = info.camelot ? `${info.key} (${info.camelot})` : info.key;
  const bpmPart = `${formatBpmValue(info.bpm)} BPM`;
  return `${keyPart} · ${bpmPart} · ${info.time_signature}`;
}

function renderMusicInfo() {
  if (!el.musicInfoBar) return;
  const info = state.musicAnalysis;
  const show = state.isAnalyzingMusic || !!info;
  el.musicInfoBar.classList.toggle("hidden", !show);
  if (!show) return;

  if (state.isAnalyzingMusic && !info) {
    el.musicInfoLoading.classList.remove("hidden");
    el.musicInfoChips.classList.add("hidden");
    el.musicInfoBar.title = t("analysis.analyzing");
    return;
  }

  el.musicInfoLoading.classList.add("hidden");
  el.musicInfoChips.classList.remove("hidden");
  el.valKey.textContent = info.key || "—";
  el.valCamelot.textContent = info.camelot || "";
  el.valBpm.textContent = formatBpmValue(info.bpm);
  el.valTimesig.textContent = info.time_signature || "—";

  const tipParts = [formatAnalysisCopyText(info)];
  if (info.alt_key) {
    const altLabel = info.alt_camelot ? `${info.alt_key} (${info.alt_camelot})` : info.alt_key;
    tipParts.push(t("analysis.altKey", { alt: altLabel }));
  }
  if (Number.isFinite(info.half_bpm) && Number.isFinite(info.double_bpm)) {
    tipParts.push(`½× ${formatBpmValue(info.half_bpm)} · 2× ${formatBpmValue(info.double_bpm)}`);
  }
  if (Number.isFinite(info.tuning_hz) && Math.abs(info.tuning_hz - 440.0) >= 1.5) {
    tipParts.push(`A=${info.tuning_hz.toFixed(1)} Hz`);
  }
  if (Array.isArray(info.used_stems) && info.used_stems.length) {
    const stemLabels = info.used_stems.map((name) => {
      const k = `stem.${name}`;
      const translated = t(k);
      return translated === k ? name : translated;
    });
    tipParts.push(t("analysis.fromStems", { stems: stemLabels.join(", ") }));
  }
  tipParts.push(t("analysis.copyHint"));
  el.musicInfoBar.title = tipParts.join(" · ");
}

async function runMusicAnalysis(stems, fallbackPath) {
  const token = ++state._analysisToken;
  state.musicAnalysis = null;
  state.isAnalyzingMusic = true;
  renderMusicInfo();

  try {
    const payloadStems = (stems || []).map((s) => ({ name: s.name, path: s.path }));
    const data = await invoke("analyze_music", {
      stems: payloadStems,
      fallbackPath: fallbackPath || null,
    });
    if (token !== state._analysisToken) return;
    state.musicAnalysis = data;
  } catch (err) {
    console.warn("[music-analysis] failed:", err);
  } finally {
    if (token === state._analysisToken) {
      state.isAnalyzingMusic = false;
      renderMusicInfo();
    }
  }
}

// =====================================================================
// Web Audio Multi-Track Stem Mixer (Core Audio Logic Preserved)
// =====================================================================
function ensureAudioContext() {
  if (!state.audioCtx) {
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    state.masterGainNode = state.audioCtx.createGain();
    state.masterGainNode.gain.value = state.masterGain;
    state.masterGainNode.connect(state.audioCtx.destination);
  }
  return state.audioCtx;
}

async function decodeAudioFile(filePath) {
  const ctx = ensureAudioContext();
  let arr;
  try {
    // Primary: native Tauri 2 binary IPC (immune to #, [], +, Thai chars, CORS, or proxy issues)
    const raw = await invoke("read_audio_bytes", { path: filePath });
    if (raw instanceof ArrayBuffer) {
      arr = raw;
    } else if (ArrayBuffer.isView(raw)) {
      arr = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    } else if (Array.isArray(raw)) {
      arr = new Uint8Array(raw).buffer;
    } else {
      throw new Error("Unexpected audio buffer response");
    }
  } catch (ipcErr) {
    // Fallback to custom URI protocol
    const resp = await fetch(stemStreamUrl(filePath));
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading audio (${ipcErr})`);
    arr = await resp.arrayBuffer();
  }
  return await ctx.decodeAudioData(arr);
}

async function loadStemsIntoMixer(jobResult) {
  stopPlayback();
  const ctx = ensureAudioContext();

  const loaded = await Promise.all(
    jobResult.stems.map(async (s) => {
      const [wave, buffer] = await Promise.all([
        invoke("compute_waveform", { path: s.path, bins: 720 }),
        decodeAudioFile(s.path),
      ]);
      const gainNode = ctx.createGain();
      gainNode.gain.value = 1.0;
      gainNode.connect(state.masterGainNode);

      return {
        name: s.name,
        path: s.path,
        filename: s.filename,
        color: STEM_COLORS[s.name] || "#b4b4bb",
        peaks: wave.peaks,
        rms: wave.rms,
        buffer,
        gain: 1.0,
        muted: false,
        solo: false,
        gainNode,
        sourceNode: null,
        canvas: null,
        cachedPath: null,
        cachedW: 0,
        cachedH: 0,
        cachedGain: -1,
      };
    })
  );

  // Load original in background for A/B compare
  state.originalBuffer = null;
  if (state.inputFile) {
    decodeAudioFile(state.inputFile.path)
      .then((buf) => {
        state.originalBuffer = buf;
      })
      .catch(() => {});
  }

  state.stems = loaded;
  state.duration = Math.max(...loaded.map((s) => s.buffer.duration), 0);
  state.offsetSec = 0;
  state.compareOriginal = false;
  state.hoverFrac = null;
  state.hoverLaneIdx = -1;

  el.timeCurrent.textContent = fmtTime(0);
  el.timeTotal.textContent = fmtTime(state.duration);
  updateMixSummary();
  updateAbButton();

  el.btnPlay.disabled = false;
  el.btnStop.disabled = false;
  el.speedSlider.disabled = false;
  el.masterSlider.disabled = false;
  el.btnExportMix.disabled = false;

  renderStemLanes();
  applyStemGains();
}

function updateMixSummary() {
  if (!state.stems.length) return;
  el.mixSummary.textContent = t("mix.count", { n: state.stems.length });
  el.origBadge.classList.toggle("hidden", !state.compareOriginal);
}

function renderStemLanes() {
  el.stemLanes.innerHTML = "";
  const count = state.stems.length;
  const laneH = count > 4 ? "90px" : count > 2 ? "128px" : "150px";

  for (let i = 0; i < count; i++) {
    const stem = state.stems[i];
    const displayName = t(`stem.${stem.name}`);
    const lane = document.createElement("div");
    lane.className = "stem-lane glite";
    lane.style.setProperty("--stem-color", stem.color);
    lane.style.setProperty("--lane-h", laneH);

    lane.innerHTML = `
      <div class="stem-controls">
        <div class="stem-head">
          <span class="stem-dot" aria-hidden="true"></span>
          <span class="stem-name">${displayName}</span>
          <button class="stem-reveal" type="button" tabindex="-1"></button>
          <button class="btn-ms btn-mute tg" type="button" aria-pressed="${stem.muted}" title="${t("lane.mute.title")}">${t("lane.mute")}</button>
          <button class="btn-ms btn-solo tg" type="button" aria-pressed="${stem.solo}" title="${t("lane.solo.title", { key: i + 1 })}">${t("lane.solo")}</button>
        </div>
        <label class="stem-buttons">
          <span class="sr-only">${t("lane.volume", { name: displayName })}</span>
          <input class="stem-gain-slider" type="range" min="0" max="1.5" step="0.01" value="${stem.gain}" title="${fmtDb(stem.gain)}" />
          <span class="stem-db" title="${fmtDb(stem.gain)}">${fmtPct(stem.gain)}</span>
        </label>
      </div>
      <div class="stem-wave-wrap">
        <canvas class="stem-canvas"></canvas>
        <i class="wave-hover-line hidden" aria-hidden="true"></i>
        <span class="glass wave-hover-label hidden" aria-hidden="true"></span>
      </div>
    `;

    const btnMute = lane.querySelector(".btn-mute");
    const btnSolo = lane.querySelector(".btn-solo");
    const slider = lane.querySelector(".stem-gain-slider");
    const dbLabel = lane.querySelector(".stem-db");
    const btnReveal = lane.querySelector(".stem-reveal");
    const waveWrap = lane.querySelector(".stem-wave-wrap");
    const canvas = lane.querySelector(".stem-canvas");
    const hoverLine = lane.querySelector(".wave-hover-line");
    const hoverLabel = lane.querySelector(".wave-hover-label");

    stem.laneEl = lane;
    stem.btnMute = btnMute;
    stem.btnSolo = btnSolo;
    stem.sliderEl = slider;
    stem.dbEl = dbLabel;
    stem.canvas = canvas;
    stem.hoverLineEl = hoverLine;
    stem.hoverLabelEl = hoverLabel;
    stem.cachedPath = null;

    btnMute.addEventListener("click", () => {
      stem.muted = !stem.muted;
      if (stem.muted) stem.solo = false;
      applyStemGains();
      scheduleWaveDraw();
    });

    btnSolo.addEventListener("click", () => {
      stem.solo = !stem.solo;
      if (stem.solo) stem.muted = false;
      applyStemGains();
      scheduleWaveDraw();
    });

    slider.addEventListener("input", () => {
      stem.gain = parseFloat(slider.value);
      dbLabel.textContent = fmtPct(stem.gain);
      dbLabel.title = fmtDb(stem.gain);
      slider.title = fmtDb(stem.gain);
      stem.cachedPath = null; // rebuild cached waveform envelope for new gain
      applyStemGains();
      scheduleWaveDraw();
    });

    slider.addEventListener("dblclick", () => {
      stem.gain = 1.0;
      slider.value = "1.0";
      dbLabel.textContent = fmtPct(1.0);
      dbLabel.title = fmtDb(1.0);
      slider.title = fmtDb(1.0);
      stem.cachedPath = null;
      applyStemGains();
      scheduleWaveDraw();
    });

    btnReveal.addEventListener("click", () => {
      invoke("open_in_explorer", { path: stem.path });
    });

    // Hover preview + click seek (5.2.1)
    waveWrap.addEventListener("mousemove", (ev) => {
      if (!state.duration) return;
      const rect = waveWrap.getBoundingClientRect();
      const innerW = Math.max(1, rect.width - 2 * WAVE_PAD_X);
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - WAVE_PAD_X) / innerW));
      state.hoverFrac = frac;
      state.hoverLaneIdx = i;
      scheduleWaveDraw();
    });

    waveWrap.addEventListener("mouseleave", () => {
      if (state.hoverLaneIdx === i) {
        state.hoverFrac = null;
        state.hoverLaneIdx = -1;
        scheduleWaveDraw();
      }
    });

    waveWrap.addEventListener("click", (ev) => {
      if (!state.duration) return;
      const rect = waveWrap.getBoundingClientRect();
      const innerW = Math.max(1, rect.width - 2 * WAVE_PAD_X);
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - WAVE_PAD_X) / innerW));
      seekTo(frac * state.duration);
    });

    el.stemLanes.appendChild(lane);
  }

  scheduleWaveDraw();
}

function getEffectiveStemMuted(stem) {
  const anySolo = state.stems.some((s) => s.solo);
  if (anySolo) return !stem.solo;
  return stem.muted;
}

function applyStemGains() {
  const ctx = state.audioCtx;
  const now = ctx ? ctx.currentTime : 0;

  for (const stem of state.stems) {
    const effectivelyMuted = getEffectiveStemMuted(stem);
    const targetGain = state.compareOriginal || effectivelyMuted ? 0.0 : stem.gain;
    if (stem.gainNode) {
      stem.gainNode.gain.setTargetAtTime(targetGain, now, 0.012);
    }
    if (stem.laneEl) {
      stem.laneEl.classList.toggle("muted-lane", effectivelyMuted && !state.compareOriginal);
      stem.laneEl.classList.toggle("solo-lane", stem.solo);
      stem.btnMute.classList.toggle("active-mute", stem.muted);
      stem.btnMute.setAttribute("aria-pressed", String(stem.muted));
      stem.btnSolo.classList.toggle("active-solo", stem.solo);
      stem.btnSolo.setAttribute("aria-pressed", String(stem.solo));
    }
  }

  if (state.originalGainNode && ctx) {
    state.originalGainNode.gain.setTargetAtTime(state.compareOriginal ? 1.0 : 0.0, now, 0.012);
  }
}

function getCurrentTimeSec() {
  if (!state.isPlaying || !state.audioCtx) return state.offsetSec;
  const elapsed = (state.audioCtx.currentTime - state.startedAtCtx) * state.playbackRate;
  return Math.min(state.duration, state.offsetSec + elapsed);
}

function startPlayback() {
  if (!state.stems.length) return;
  const ctx = ensureAudioContext();
  if (ctx.state === "suspended") ctx.resume();

  stopSourcesOnly();
  if (state.offsetSec >= state.duration - 0.05) {
    state.offsetSec = 0;
  }

  const startAt = ctx.currentTime + 0.02;
  state.startedAtCtx = startAt;

  for (const stem of state.stems) {
    const src = ctx.createBufferSource();
    src.buffer = stem.buffer;
    src.playbackRate.value = state.playbackRate;
    src.connect(stem.gainNode);
    src.start(startAt, state.offsetSec);
    stem.sourceNode = src;
  }

  if (state.originalBuffer) {
    if (!state.originalGainNode) {
      state.originalGainNode = ctx.createGain();
      state.originalGainNode.connect(state.masterGainNode);
    }
    const origSrc = ctx.createBufferSource();
    origSrc.buffer = state.originalBuffer;
    origSrc.playbackRate.value = state.playbackRate;
    origSrc.connect(state.originalGainNode);
    origSrc.start(startAt, state.offsetSec);
    state.originalSource = origSrc;
  }

  state.isPlaying = true;
  applyStemGains();
  updatePlayIcon();
  tickLoop();
}

function stopSourcesOnly() {
  for (const stem of state.stems) {
    if (stem.sourceNode) {
      try {
        stem.sourceNode.stop();
        stem.sourceNode.disconnect();
      } catch {}
      stem.sourceNode = null;
    }
  }
  if (state.originalSource) {
    try {
      state.originalSource.stop();
      state.originalSource.disconnect();
    } catch {}
    state.originalSource = null;
  }
}

function pausePlayback() {
  if (!state.isPlaying) return;
  state.offsetSec = getCurrentTimeSec();
  stopSourcesOnly();
  state.isPlaying = false;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  updatePlayIcon();
  scheduleWaveDraw();
}

function stopPlayback() {
  stopSourcesOnly();
  state.isPlaying = false;
  state.offsetSec = 0;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  el.timeCurrent.textContent = fmtTime(0);
  updatePlayIcon();
  scheduleWaveDraw();
}

function seekTo(sec) {
  const wasPlaying = state.isPlaying;
  if (wasPlaying) stopSourcesOnly();
  state.offsetSec = Math.max(0, Math.min(state.duration, sec));
  el.timeCurrent.textContent = fmtTime(state.offsetSec);
  if (wasPlaying) {
    startPlayback();
  } else {
    scheduleWaveDraw();
  }
}

function updatePlayIcon() {
  el.iconPlay.classList.toggle("hidden", state.isPlaying);
  el.iconPause.classList.toggle("hidden", !state.isPlaying);
  el.btnPlay.setAttribute("aria-label", state.isPlaying ? t("transport.pause") : t("transport.play"));
}

function updateAbButton() {
  el.btnAb.classList.toggle("is-original", state.compareOriginal);
  el.btnAb.querySelectorAll("button[data-ab]").forEach((btn) => {
    const isOrigBtn = btn.dataset.ab === "original";
    const pressed = isOrigBtn ? state.compareOriginal : !state.compareOriginal;
    btn.setAttribute("aria-pressed", String(pressed));
    btn.classList.toggle("active", pressed);
  });
  updateMixSummary();
}

function setCompareOriginal(nextVal) {
  if (state.compareOriginal === nextVal) return;
  state.compareOriginal = nextVal;
  updateAbButton();
  applyStemGains();
  scheduleWaveDraw();
}

function tickLoop() {
  if (!state.isPlaying) return;
  const cur = getCurrentTimeSec();
  el.timeCurrent.textContent = fmtTime(cur);
  drawAllWaveforms();
  if (cur >= state.duration) {
    stopPlayback();
    return;
  }
  state.rafId = requestAnimationFrame(tickLoop);
}

// =====================================================================
// Wavesurfer-style Continuous Symmetrical Waveform + Hover Preview (5.2)
// =====================================================================
function scheduleWaveDraw() {
  if (state.waveRafPending) return;
  state.waveRafPending = true;
  requestAnimationFrame(() => {
    state.waveRafPending = false;
    drawAllWaveforms();
  });
}

function buildStemWaveformPath(stem, w, h) {
  const innerW = Math.max(1, w - 2 * WAVE_PAD_X);
  const usableH = Math.max(8, h - 2 * WAVE_PAD_Y);
  const mid = h / 2;
  const peaks = stem.peaks || [];
  const srcN = peaks.length;
  const path = new Path2D();

  if (!srcN) return path;

  // Resample to ~1 point per CSS pixel (taking max peak per bin)
  const pts = Math.max(2, Math.min(Math.round(innerW), 1400));
  const gainScale = Math.min(1.25, 0.4 + stem.gain * 0.6);
  const amps = new Float32Array(pts);

  for (let i = 0; i < pts; i++) {
    const s0 = Math.floor((i * srcN) / pts);
    const s1 = Math.max(s0 + 1, Math.floor(((i + 1) * srcN) / pts));
    let m = 0;
    for (let j = s0; j < s1 && j < srcN; j++) {
      if (peaks[j] > m) m = peaks[j];
    }
    amps[i] = Math.max(0.02, Math.min(1, m * gainScale));
  }

  const dx = innerW / (pts - 1);
  path.moveTo(WAVE_PAD_X, mid);
  for (let i = 0; i < pts; i++) {
    path.lineTo(WAVE_PAD_X + i * dx, mid - amps[i] * (usableH * 0.48));
  }
  for (let i = pts - 1; i >= 0; i--) {
    path.lineTo(WAVE_PAD_X + i * dx, mid + amps[i] * (usableH * 0.48));
  }
  path.closePath();
  return path;
}

function drawAllWaveforms() {
  const cur = getCurrentTimeSec();
  const progress = state.duration > 0 ? Math.max(0, Math.min(1, cur / state.duration)) : 0;
  const hx = state.hoverFrac;
  const hoverTimeStr = hx !== null ? fmtTime(hx * state.duration) : "";

  for (let i = 0; i < state.stems.length; i++) {
    const stem = state.stems[i];
    const canvas = stem.canvas;
    if (!canvas) continue;

    const wrap = canvas.parentElement || canvas;
    const rect = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (w < 4 || h < 4) continue;

    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      stem.cachedPath = null;
    }

    if (!stem.cachedPath || stem.cachedW !== w || stem.cachedH !== h || stem.cachedGain !== stem.gain) {
      stem.cachedPath = buildStemWaveformPath(stem, w, h);
      stem.cachedW = w;
      stem.cachedH = h;
      stem.cachedGain = stem.gain;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const innerW = Math.max(1, w - 2 * WAVE_PAD_X);
    const playX = WAVE_PAD_X + progress * innerW;
    const hoverX = hx !== null ? WAVE_PAD_X + hx * innerW : null;
    const isDim = getEffectiveStemMuted(stem) || state.compareOriginal;

    if (isDim) {
      // Single flat dim layer when muted / solo-excluded / A/B=original
      ctx.fillStyle = "rgba(255,255,255,0.10)";
      ctx.fill(stem.cachedPath);
    } else {
      // Layer 1: Unplayed region
      ctx.save();
      ctx.beginPath();
      ctx.rect(WAVE_PAD_X, 0, innerW, h);
      ctx.clip();
      ctx.fillStyle = "rgba(255,255,255,0.17)";
      ctx.fill(stem.cachedPath);
      ctx.restore();

      // Layer 2: Hover preview region (from playhead to hover line)
      if (hoverX !== null && hoverX > playX + 0.5) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(playX, 0, hoverX - playX, h);
        ctx.clip();
        ctx.fillStyle = "rgba(255,255,255,0.36)";
        ctx.fill(stem.cachedPath);
        ctx.restore();
      }

      // Layer 3: Played region in stem color + soft glow
      if (playX > WAVE_PAD_X + 0.5) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, playX, h);
        ctx.clip();
        ctx.fillStyle = stem.color;
        ctx.shadowColor = `${stem.color}66`;
        ctx.shadowBlur = 6;
        ctx.fill(stem.cachedPath);
        ctx.restore();
      }
    }

    // Center 1px hairline
    const mid = Math.round(h / 2) + 0.5;
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(WAVE_PAD_X, mid);
    ctx.lineTo(w - WAVE_PAD_X, mid);
    ctx.stroke();

    // Playhead (2px white glowing vertical line)
    ctx.save();
    ctx.fillStyle = "#ffffff";
    ctx.shadowColor = "rgba(255,255,255,0.7)";
    ctx.shadowBlur = 10;
    ctx.fillRect(playX - 1, 8, 2, Math.max(0, h - 16));
    ctx.restore();

    // Synced DOM hover line (every lane) + hover time label (active lane only)
    if (stem.hoverLineEl && stem.hoverLabelEl) {
      if (hx !== null) {
        const leftExpr = `calc(${WAVE_PAD_X}px + (100% - ${WAVE_PAD_X * 2}px) * ${hx.toFixed(5)})`;
        stem.hoverLineEl.classList.remove("hidden");
        stem.hoverLineEl.style.left = leftExpr;

        if (state.hoverLaneIdx === i) {
          stem.hoverLabelEl.classList.remove("hidden");
          stem.hoverLabelEl.textContent = hoverTimeStr;
          if (hx > 0.88) {
            stem.hoverLabelEl.style.left = "auto";
            stem.hoverLabelEl.style.right = `calc(100% - ${WAVE_PAD_X}px - (100% - ${WAVE_PAD_X * 2}px) * ${hx.toFixed(5)} + 6px)`;
          } else {
            stem.hoverLabelEl.style.right = "auto";
            stem.hoverLabelEl.style.left = `calc(${WAVE_PAD_X}px + (100% - ${WAVE_PAD_X * 2}px) * ${hx.toFixed(5)} + 6px)`;
          }
        } else {
          stem.hoverLabelEl.classList.add("hidden");
        }
      } else {
        stem.hoverLineEl.classList.add("hidden");
        stem.hoverLabelEl.classList.add("hidden");
      }
    }
  }
}

// =====================================================================
// Export Custom 24-bit WAV Mix (Tauri invoke preserved)
// =====================================================================
async function exportCustomMix() {
  if (!state.stems.length) return;
  const baseName = (state.inputFile?.filename || "mix").replace(/\.[^.]+$/, "").trim() || "mix";
  const info = state.musicAnalysis;
  const metaParts = [];
  if (info && Number.isFinite(info.bpm) && info.bpm > 0) metaParts.push(`${formatBpmValue(info.bpm)}BPM`);
  if (info?.key_short && info.key_short !== "—" && info.key_short !== "Unknown") metaParts.push(info.key_short);
  if (info?.time_signature) metaParts.push(info.time_signature.replace(/\//g, "-"));
  const metaTag = metaParts.length ? ` [${metaParts.join(" ")}]` : "";
  const activePreset = resolveActivePreset();
  const modelTag = activePreset?.short_tag ? ` (${activePreset.short_tag})` : "";
  const defaultFile = `${baseName}${metaTag} - Custom Mix${modelTag}.wav`;

  const target = await dialog.save({
    defaultPath: `${state.jobOutputDir || state.defaultOutputDir}\\${defaultFile}`,
    filters: [{ name: "24-bit Lossless WAV", extensions: ["wav"] }],
  });
  if (!target) return;

  el.btnExportMix.disabled = true;
  try {
    const stemsPayload = state.stems.map((s) => ({
      path: s.path,
      gain: s.gain,
      muted: getEffectiveStemMuted(s),
    }));
    const res = await invoke("export_custom_mix", {
      stems: stemsPayload,
      masterGain: state.masterGain,
      outputPath: target,
    });
    toast(t("toast.exported"), "ok");
    invoke("open_in_explorer", { path: res.output_path });
  } catch (err) {
    toast(t("toast.error", { msg: err }), "err");
  } finally {
    el.btnExportMix.disabled = false;
  }
}

// =====================================================================
// Language Switching
// =====================================================================
function syncLangButtons() {
  el.langSelector.querySelectorAll("button[data-lang]").forEach((btn) => {
    const active = btn.dataset.lang === LANG;
    btn.setAttribute("aria-pressed", String(active));
    btn.classList.toggle("active", active);
  });
}

function setLanguage(nextLang) {
  if (nextLang !== "th" && nextLang !== "en") return;
  LANG = nextLang;
  localStorage.setItem("uvr.lang", LANG);
  applyI18n();
  syncLangButtons();
  updateGpuStatusUI();
  renderDeviceUI();
  renderFileMeta();
  renderStep2UI();
  renderFormatUI();
  updateSidebarState();
  updatePlayIcon();
  updateAbButton();
  renderMusicInfo();
  renderUpdateUI();
  if (state.dialogOpen) renderDialogPresets();
  if (state.stems.length) {
    renderStemLanes();
    applyStemGains();
  }
}

// =====================================================================
// Event Wiring
// =====================================================================
el.langSelector.querySelectorAll("button[data-lang]").forEach((btn) => {
  btn.addEventListener("click", () => setLanguage(btn.dataset.lang));
});

el.pillGpu.addEventListener("click", (e) => {
  e.stopPropagation();
  if (!state.system && !state.isSeparating) {
    if (state.isInitializing) return;
    el.pillGpu.classList.remove("pill-err");
    el.pillGpu.classList.add("pill-loading");
    el.gpuLabel.textContent = t("status.gpu.loading");
    initSystem();
    return;
  }
  if (state.system && !state.isSeparating) {
    toggleMoreMenu();
  }
});

el.btnMore.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleMoreMenu();
});

document.addEventListener("click", (e) => {
  if (
    state.openDeviceDropdown &&
    !el.deviceDropdown?.contains(e.target) &&
    !el.menuDeviceDropdown?.contains(e.target)
  ) {
    closeDeviceDropdowns();
  }
  if (
    state.menuOpen &&
    !el.moreMenu.contains(e.target) &&
    !el.btnMore.contains(e.target) &&
    !el.pillGpu.contains(e.target)
  ) {
    closeMoreMenu();
  }
});

el.deviceDropdown?.querySelector(".device-trigger")?.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleDeviceDropdown("sidebar");
});

el.menuDeviceDropdown?.querySelector(".device-trigger")?.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleDeviceDropdown("menu");
});

el.btnMenuPickModel.addEventListener("click", openModelDialog);
el.btnOpenModels.addEventListener("click", openModelDialog);
el.btnCustomChange.addEventListener("click", openModelDialog);
el.btnCustomReset.addEventListener("click", resetDialogToRecommended);

el.btnCloseModels.addEventListener("click", closeModelDialog);
el.modelDialog.addEventListener("click", (e) => {
  if (e.target === el.modelDialog) closeModelDialog();
});
el.dialogCategorySeg.querySelectorAll("button[data-category]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.dialogCategory = btn.dataset.category;
    renderDialogPresets();
  });
});
el.btnDialogApply.addEventListener("click", applyDialogSelection);
el.btnDialogReset.addEventListener("click", resetDialogToRecommended);

// Step 2 Mode & Quality
document.querySelectorAll(".mode-choice").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeCategory = btn.dataset.mode;
    state.customPresetId = null;
    localStorage.setItem("uvr.mode", state.activeCategory);
    localStorage.removeItem("uvr.customPreset");
    renderStep2UI();
  });
});

el.qualitySelector.querySelectorAll("button[data-quality]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.quality = btn.dataset.quality;
    state.customPresetId = null;
    localStorage.setItem("uvr.quality", state.quality);
    localStorage.removeItem("uvr.customPreset");
    renderStep2UI();
  });
});

// Step 3 Format
document.querySelectorAll("#format-selector .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.outputFormat = btn.dataset.format;
    localStorage.setItem("uvr.format", state.outputFormat);
    renderFormatUI();
  });
});

el.btnBrowse.addEventListener("click", openFileDialog);
el.dropzone.addEventListener("click", openFileDialog);
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    openFileDialog();
  }
});
el.emptyDropBtn.addEventListener("click", openFileDialog);
el.btnSeparate.addEventListener("click", runSeparation);
el.btnCancel?.addEventListener("click", cancelSeparation);
el.btnCancelStage?.addEventListener("click", cancelSeparation);

el.btnPlay.addEventListener("click", () => {
  if (state.isPlaying) pausePlayback();
  else startPlayback();
});
el.btnStop.addEventListener("click", stopPlayback);

el.btnAb.querySelectorAll("button[data-ab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setCompareOriginal(btn.dataset.ab === "original");
  });
});

el.speedSlider.addEventListener("input", () => {
  const wasPlaying = state.isPlaying;
  if (wasPlaying) state.offsetSec = getCurrentTimeSec();
  state.playbackRate = parseFloat(el.speedSlider.value);
  el.speedVal.textContent = `${state.playbackRate.toFixed(2)}×`;
  if (wasPlaying) startPlayback();
});
el.speedSlider.addEventListener("dblclick", () => {
  const wasPlaying = state.isPlaying;
  if (wasPlaying) state.offsetSec = getCurrentTimeSec();
  state.playbackRate = 1.0;
  el.speedSlider.value = "1.00";
  el.speedVal.textContent = "1.00×";
  if (wasPlaying) startPlayback();
});

function syncAutoOpenToggle() {
  if (el.toggleAutoOpen) {
    el.toggleAutoOpen.checked = state.autoOpenFolder;
  }
}

el.toggleAutoOpen?.addEventListener("change", () => {
  state.autoOpenFolder = Boolean(el.toggleAutoOpen.checked);
  localStorage.setItem("uvr.autoOpenFolder", String(state.autoOpenFolder));
});

el.masterSlider.addEventListener("input", () => {
  state.masterGain = parseFloat(el.masterSlider.value);
  el.masterVal.textContent = fmtPct(state.masterGain);
  el.masterVal.title = fmtDb(state.masterGain);
  if (state.masterGainNode && state.audioCtx) {
    state.masterGainNode.gain.setTargetAtTime(state.masterGain, state.audioCtx.currentTime, 0.015);
  }
});
el.masterSlider.addEventListener("dblclick", () => {
  state.masterGain = 1.0;
  el.masterSlider.value = "1.00";
  el.masterVal.textContent = fmtPct(1.0);
  el.masterVal.title = fmtDb(1.0);
  if (state.masterGainNode && state.audioCtx) {
    state.masterGainNode.gain.setTargetAtTime(1.0, state.audioCtx.currentTime, 0.015);
  }
});

el.btnExportMix.addEventListener("click", exportCustomMix);

el.btnResetMix.addEventListener("click", () => {
  for (const stem of state.stems) {
    stem.gain = 1.0;
    stem.muted = false;
    stem.solo = false;
    stem.cachedPath = null;
    if (stem.sliderEl) {
      stem.sliderEl.value = "1.0";
      stem.sliderEl.title = fmtDb(1.0);
    }
    if (stem.dbEl) {
      stem.dbEl.textContent = fmtPct(1.0);
      stem.dbEl.title = fmtDb(1.0);
    }
  }
  state.compareOriginal = false;
  updateAbButton();
  applyStemGains();
  scheduleWaveDraw();
});

el.btnOpenJobDir.addEventListener("click", () => {
  if (state.jobOutputDir) invoke("open_in_explorer", { path: state.jobOutputDir });
});

el.musicInfoBar?.addEventListener("click", async () => {
  if (!state.musicAnalysis) return;
  const text = formatAnalysisCopyText(state.musicAnalysis);
  try {
    await navigator.clipboard.writeText(text);
    toast(t("toast.copiedAnalysis", { text }), "ok");
  } catch {
    toast(text, "info");
  }
});

el.btnOpenOutput.addEventListener("click", () => {
  if (state.defaultOutputDir) invoke("open_in_explorer", { path: state.defaultOutputDir });
});

el.btnUnloadVram.addEventListener("click", async () => {
  closeMoreMenu();
  try {
    await invoke("unload_vram");
    toast(t("toast.vramCleared"), "ok");
  } catch (err) {
    toast(t("toast.error", { msg: err }), "err");
  }
});

// =====================================================================
// Auto-Updater (GitHub Releases -> Background Download -> Silent Restart)
// =====================================================================
function fmtBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function appendFormattedInline(parent, text) {
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      parent.appendChild(strong);
    } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      parent.appendChild(code);
    } else {
      parent.appendChild(document.createTextNode(part));
    }
  }
}

function renderReleaseNotes(box, rawText) {
  if (!box) return;
  box.textContent = "";
  const cleaned = String(rawText || "").replace(/\r\n/g, "\n").trim();
  if (!cleaned) {
    const p = document.createElement("p");
    p.textContent = t("update.notesEmpty");
    box.appendChild(p);
    return;
  }

  for (const rawLine of cleaned.split("\n")) {
    const line = rawLine.trim();
    if (!line) continue;
    if (/^#{1,4}\s+/.test(line)) {
      const h = document.createElement("div");
      h.className = "notes-heading";
      h.textContent = line.replace(/^#{1,4}\s+/, "");
      box.appendChild(h);
    } else if (/^[-*•]\s+/.test(line)) {
      const row = document.createElement("div");
      row.className = "notes-item";
      const bullet = document.createElement("span");
      bullet.className = "notes-bullet";
      bullet.textContent = "•";
      const copy = document.createElement("span");
      appendFormattedInline(copy, line.replace(/^[-*•]\s+/, ""));
      row.append(bullet, copy);
      box.appendChild(row);
    } else {
      const p = document.createElement("div");
      appendFormattedInline(p, line);
      box.appendChild(p);
    }
  }
}

function openUpdateDialog() {
  if (!state.update.info?.has_update) return;
  closeMoreMenu();
  state.update.dialogOpen = true;
  renderUpdateUI();
  el.updateDialog?.classList.remove("hidden");
}

function closeUpdateDialog() {
  state.update.dialogOpen = false;
  el.updateDialog?.classList.add("hidden");
}

function renderUpdateUI() {
  const u = state.update;
  const info = u.info;
  const ver = state.appVersion || info?.current_version || "";
  if (el.appVersionLabel) {
    el.appVersionLabel.textContent = ver ? `v${ver}` : "—";
  }

  // More menu button
  if (el.btnCheckUpdate && el.btnCheckUpdateLabel) {
    const isReady = u.status === "ready" && info?.latest_version;
    const isChecking = u.status === "checking";
    el.btnCheckUpdate.disabled = isChecking || u.status === "installing";
    el.btnCheckUpdate.classList.toggle("has-update", Boolean(isReady));
    if (isReady) {
      el.btnCheckUpdateLabel.textContent = t("menu.updateReady", { version: info.latest_version });
    } else if (isChecking) {
      el.btnCheckUpdateLabel.textContent = t("menu.checkingUpdate");
    } else {
      el.btnCheckUpdateLabel.textContent = t("menu.checkUpdate");
    }
  }

  // Topbar pill
  if (el.btnUpdatePill && el.updatePillLabel) {
    const showPill =
      info?.has_update &&
      (u.status === "downloading" ||
        u.status === "verifying" ||
        u.status === "ready" ||
        u.status === "available" ||
        u.status === "installing");
    el.btnUpdatePill.classList.toggle("hidden", !showPill);
    el.btnUpdatePill.classList.toggle(
      "is-downloading",
      u.status === "downloading" || u.status === "verifying" || u.status === "installing"
    );
    el.btnUpdatePill.classList.toggle("is-ready", u.status === "ready");
    el.btnUpdatePill.title = t("update.pill.title");

    if (showPill && info) {
      if (u.status === "downloading") {
        el.updatePillLabel.textContent = t("update.pill.downloading", {
          version: info.latest_version,
          pct: Math.round(u.percent || 0),
        });
      } else if (u.status === "verifying") {
        el.updatePillLabel.textContent = t("update.pill.verifying", {
          version: info.latest_version,
        });
      } else if (u.status === "installing") {
        el.updatePillLabel.textContent = t("update.installing");
      } else {
        el.updatePillLabel.textContent = t("update.pill.ready", {
          version: info.latest_version,
        });
      }
    }
  }

  // Modal contents
  if (!el.updateDialog || !info) return;
  if (el.updateDialogTitle) {
    el.updateDialogTitle.textContent =
      u.status === "ready" ? t("update.dialog.titleReady") : t("update.dialog.title");
  }
  if (el.updateVerCurrent) el.updateVerCurrent.textContent = `v${info.current_version}`;
  if (el.updateVerLatest) el.updateVerLatest.textContent = `v${info.latest_version}`;
  if (el.updateSizeLabel) {
    el.updateSizeLabel.textContent = info.asset_size ? fmtBytes(info.asset_size) : "";
  }
  if (u.dialogOpen) {
    renderReleaseNotes(el.updateNotesBox, info.release_notes);
  }

  const showProgress = u.status === "downloading" || u.status === "verifying";
  el.updateProgressWrap?.classList.toggle("hidden", !showProgress);
  if (showProgress) {
    const pct = Math.max(0, Math.min(100, Math.round(u.percent || 0)));
    if (el.updateProgressFill) el.updateProgressFill.style.width = `${pct}%`;
    if (el.updateProgressPct) el.updateProgressPct.textContent = `${pct}%`;
    if (el.updateProgressText) {
      el.updateProgressText.textContent =
        u.status === "verifying"
          ? t("update.verifying")
          : t("update.downloading", {
              done: fmtBytes(u.downloaded),
              total: fmtBytes(u.total || info.asset_size || 0),
            });
    }
  }

  const busy = state.isSeparating;
  const devMode = Boolean(info.is_dev_mode);
  el.updateBusyNote?.classList.toggle("hidden", !busy);
  el.updateDevNote?.classList.toggle("hidden", !devMode);

  if (el.btnUpdateAction) {
    if (u.status === "ready") {
      el.btnUpdateAction.textContent = t("update.restartNow");
      el.btnUpdateAction.disabled = busy || devMode;
    } else if (u.status === "installing") {
      el.btnUpdateAction.textContent = t("update.installing");
      el.btnUpdateAction.disabled = true;
    } else if (u.status === "downloading" || u.status === "verifying") {
      el.btnUpdateAction.textContent = t("update.restartNow");
      el.btnUpdateAction.disabled = true;
    } else {
      el.btnUpdateAction.textContent = t("update.downloadNow");
      el.btnUpdateAction.disabled = !info.download_url;
    }
  }
}

async function startUpdateDownload(info, { silent = true } = {}) {
  if (!info?.download_url || !info?.asset_name) return;
  if (state.update.status === "downloading" || state.update.status === "verifying" || state.update.status === "ready") {
    return;
  }

  state.update.status = "downloading";
  state.update.downloaded = 0;
  state.update.total = info.asset_size || 0;
  state.update.percent = 0;
  renderUpdateUI();

  if (!silent) {
    toast(t("update.toast.downloading", { version: info.latest_version }), "info");
  }

  try {
    await invoke("download_update", {
      req: {
        version: info.latest_version,
        download_url: info.download_url,
        asset_name: info.asset_name,
        asset_size: info.asset_size ?? null,
        sha256: info.sha256 ?? null,
      },
    });
    state.update.status = "ready";
    state.update.percent = 100;
    renderUpdateUI();
    if (state.update.notifiedVersion !== info.latest_version) {
      state.update.notifiedVersion = info.latest_version;
      toast(t("update.toast.ready", { version: info.latest_version }), "ok");
    }
  } catch (err) {
    state.update.status = "available";
    renderUpdateUI();
    if (!silent) {
      toast(t("update.toast.downloadFailed", { msg: err }), "err");
    }
  }
}

async function checkForUpdates({ silent = true, autoDownload = true } = {}) {
  if (state.update.status === "checking" || state.update.status === "downloading" || state.update.status === "installing") {
    return;
  }
  const prevStatus = state.update.status;
  if (prevStatus !== "ready") {
    state.update.status = "checking";
    renderUpdateUI();
  }

  try {
    const info = await invoke("check_for_update");
    state.appVersion = info.current_version || state.appVersion;
    state.update.info = info;

    if (!info.has_update) {
      state.update.status = "idle";
      renderUpdateUI();
      if (!silent) {
        toast(t("update.toast.upToDate", { version: info.current_version }), "ok");
      }
      return;
    }

    if (info.ready) {
      state.update.status = "ready";
      state.update.percent = 100;
      renderUpdateUI();
      if (state.update.notifiedVersion !== info.latest_version) {
        state.update.notifiedVersion = info.latest_version;
        toast(t("update.toast.ready", { version: info.latest_version }), "ok");
      }
      if (!silent) openUpdateDialog();
      return;
    }

    state.update.status = "available";
    renderUpdateUI();
    if (!silent) openUpdateDialog();
    if (autoDownload && info.download_url) {
      startUpdateDownload(info, { silent });
    }
  } catch (err) {
    state.update.status = prevStatus === "ready" ? "ready" : "idle";
    renderUpdateUI();
    if (!silent) {
      toast(t("update.toast.checkFailed", { msg: err }), "err");
    }
  }
}

async function triggerInstallAndRestart() {
  const u = state.update;
  if (!u.info?.has_update || state.isSeparating || u.info.is_dev_mode) return;
  if (u.status !== "ready") {
    await startUpdateDownload(u.info, { silent: false });
    return;
  }

  u.status = "installing";
  renderUpdateUI();
  try {
    await invoke("install_update_and_restart", { lang: LANG });
  } catch (err) {
    u.status = "ready";
    renderUpdateUI();
    toast(t("toast.error", { msg: err }), "err");
  }
}

async function initAppVersionAndUpdater() {
  try {
    const ver = await invoke("get_app_version");
    state.appVersion = ver;
    renderUpdateUI();

    const prevVer = localStorage.getItem("uvr.lastAppVersion");
    if (prevVer && prevVer !== ver) {
      toast(t("update.toast.updated", { version: ver }), "ok");
    }
    localStorage.setItem("uvr.lastAppVersion", ver);
  } catch {}

  // Silent background check shortly after launch + periodic check every 6 hours
  setTimeout(() => {
    checkForUpdates({ silent: true, autoDownload: true });
  }, 2500);

  setInterval(() => {
    checkForUpdates({ silent: true, autoDownload: true });
  }, 6 * 60 * 60 * 1000);
}

el.btnUpdatePill?.addEventListener("click", () => {
  openUpdateDialog();
});

el.btnCheckUpdate?.addEventListener("click", () => {
  closeMoreMenu();
  if (state.update.status === "ready" && state.update.info?.has_update) {
    openUpdateDialog();
  } else {
    checkForUpdates({ silent: false, autoDownload: true });
  }
});

el.btnCloseUpdate?.addEventListener("click", closeUpdateDialog);
el.btnUpdateLater?.addEventListener("click", closeUpdateDialog);
el.updateDialog?.addEventListener("click", (e) => {
  if (e.target === el.updateDialog) closeUpdateDialog();
});
el.btnUpdateAction?.addEventListener("click", triggerInstallAndRestart);
el.btnUpdateGithub?.addEventListener("click", () => {
  const url = state.update.info?.release_url;
  if (!url) return;
  if (opener?.openUrl) {
    opener.openUrl(url).catch(() => window.open(url, "_blank"));
  } else {
    window.open(url, "_blank");
  }
});

// Keyboard shortcuts (Space, O, R, 1-6, Escape)
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (state.openDeviceDropdown) closeDeviceDropdowns();
    if (state.update.dialogOpen) closeUpdateDialog();
    if (state.dialogOpen) closeModelDialog();
    if (state.menuOpen) closeMoreMenu();
    return;
  }
  if (state.dialogOpen || state.update.dialogOpen) return;
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

  if (e.code === "Space" && state.stems.length && !state.isSeparating) {
    e.preventDefault();
    if (state.isPlaying) pausePlayback();
    else startPlayback();
  } else if (e.key.toLowerCase() === "o" && state.stems.length && !state.isSeparating) {
    setCompareOriginal(!state.compareOriginal);
  } else if (e.key.toLowerCase() === "r" && state.stems.length && !state.isSeparating) {
    el.btnResetMix.click();
  } else if (/^[1-6]$/.test(e.key) && !state.isSeparating) {
    const idx = parseInt(e.key, 10) - 1;
    if (state.stems[idx]) {
      state.stems[idx].solo = !state.stems[idx].solo;
      if (state.stems[idx].solo) state.stems[idx].muted = false;
      applyStemGains();
      scheduleWaveDraw();
    }
  }
});

window.addEventListener("resize", () => {
  for (const stem of state.stems) {
    stem.cachedPath = null;
  }
  if (state.stems.length) scheduleWaveDraw();
});

// =====================================================================
// Tauri Native Drag-and-Drop + Progress Events (Preserved)
// =====================================================================
async function setupListeners() {
  await listen("tauri://drag-enter", () => {
    if (!state.isSeparating) el.dragOverlay.classList.remove("hidden");
  });
  await listen("tauri://drag-leave", () => {
    el.dragOverlay.classList.add("hidden");
  });
  await listen("tauri://drag-drop", (event) => {
    el.dragOverlay.classList.add("hidden");
    const paths = event.payload?.paths;
    if (Array.isArray(paths) && paths.length > 0) {
      selectAudioPath(paths[0]);
    }
  });

  await listen("setup-status", (event) => {
    const p = event.payload;
    if (!p) return;
    state.setupStatus = {
      active: Boolean(p.active),
      stage: p.stage || "",
      message: p.message || "",
    };
    updateGpuStatusUI();
    renderDeviceUI();
  });

  await listen("separation-progress", (event) => {
    const p = event.payload;
    if (!p || !state.isSeparating) return;
    el.progressStage.textContent = (p.stage || "separating").toUpperCase();
    const friendly = formatFriendlyProgress(p.stage, p.percent, p.message || "");
    const pct = typeof p.percent === "number" ? p.percent : parseFloat(el.progressFill.style.width) || 10;
    setProgressUI(pct, friendly, p.message || "");
  });

  await listen("update-progress", (event) => {
    const p = event.payload;
    if (!p) return;
    if (p.stage === "downloading" || p.stage === "verifying" || p.stage === "ready") {
      state.update.status = p.stage;
    }
    if (typeof p.downloaded === "number") state.update.downloaded = p.downloaded;
    if (typeof p.total === "number") state.update.total = p.total;
    if (typeof p.percent === "number") state.update.percent = p.percent;
    renderUpdateUI();
  });
}

// Bootstrap
(async () => {
  await loadStrings();
  renderFormatUI();
  syncAutoOpenToggle();
  updateSidebarState();
  await setupListeners();
  initAppVersionAndUpdater();
  await initSystem();
})();
