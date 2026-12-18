(function () {
  "use strict";

  const JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6", "夹爪"];
  const PHASE_LABEL = {
    idle: "待机就绪",
    starting: "建立连接中",
    running: "TEMPO 推理中",
    stopping: "停臂保持中",
    moving: "平滑回起点",
  };
  const EXPORT_LABEL = {
    queued: "排队导出",
    exporting: "导出 MP4 中",
    paused: "为推理让路暂停",
    completed: "视频已就绪",
    failed: "导出失败",
  };

  let activeEpisodeId = "";
  let toastTimer = null;

  const els = {
    root: document.documentElement,
    phaseText: document.getElementById("phase-text"),
    modelMeta: document.getElementById("model-meta"),
    epTitle: document.getElementById("ep-title"),
    kpiElapsed: document.getElementById("kpi-elapsed"),
    kpiChunk: document.getElementById("kpi-chunk"),
    kpiRec: document.getElementById("kpi-rec"),
    kpiRecSub: document.getElementById("kpi-rec-sub"),
    kpiRuns: document.getElementById("kpi-runs"),
    kpiOkFail: document.getElementById("kpi-okfail"),
    activePrompt: document.getElementById("active-prompt"),
    jointRows: document.getElementById("joint-rows"),
    episodesList: document.getElementById("episodes-list"),
    exportSummary: document.getElementById("export-summary"),
    epIdReadout: document.getElementById("ep-id-readout"),
    btnV: document.getElementById("btn-v"),
    recBadge: document.getElementById("rec-badge"),
    btnSpace: document.getElementById("btn-space"),
    btnC: document.getElementById("btn-c"),
    btnF: document.getElementById("btn-f"),
    btnX: document.getElementById("btn-x"),
    btnR: document.getElementById("btn-r"),
    btnQ: document.getElementById("btn-q"),
    mRtt: document.getElementById("m-rtt"),
    mPolicy: document.getElementById("m-policy"),
    mSam: document.getElementById("m-sam"),
    cmdToast: document.getElementById("cmd-toast"),
  };

  function showToast(msg) {
    if (!els.cmdToast) return;
    els.cmdToast.textContent = msg;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.cmdToast.textContent = "就绪";
    }, 3000);
  }

  function tone(absVal, warnVal, okVal) {
    if (absVal <= okVal) return "ok";
    if (absVal <= warnVal) return "warn";
    return "bad";
  }

  function fmtVal(val, unit) {
    if (val === null || val === undefined || Number.isNaN(val)) return "--";
    return Number(val).toFixed(1) + unit;
  }

  function fmtSigned(val, unit) {
    if (val === null || val === undefined || Number.isNaN(val)) return "--" + unit;
    return (val >= 0 ? "+" : "") + Number(val).toFixed(1) + unit;
  }

  function renderCameras(data) {
    const cams = data.cameras || {};
    const isRec = Boolean((data.state || {}).recording);
    ["head", "left_wrist"].forEach((role) => {
      const info = cams[role] || {};
      const rateEl = document.getElementById("rate-" + role);
      const phEl = document.getElementById("ph-" + role);
      const recEl = document.getElementById("rec-" + role);
      if (rateEl) rateEl.textContent = info.fps ? Number(info.fps).toFixed(1) + " FPS" : "-- FPS";
      if (phEl) phEl.classList.toggle("hidden", Boolean(info.ready));
      if (recEl) recEl.hidden = !isRec;
    });
  }

  function renderJoints(data) {
    const rob = data.robot || {};
    const init = Array.isArray(rob.initial_deg_mm) ? rob.initial_deg_mm : [];
    const cur = Array.isArray(rob.current_deg_mm) ? rob.current_deg_mm : [];
    const del = Array.isArray(rob.delta_deg_mm) ? rob.delta_deg_mm : [];

    els.jointRows.innerHTML = JOINTS.map((label, idx) => {
      const unit = idx === 6 ? "mm" : "°";
      const fullScale = idx === 6 ? 40.0 : 45.0;
      const d = del[idx];
      let left = 50;
      let width = 0;
      let cls = "ok";
      if (d !== undefined && d !== null && !Number.isNaN(d)) {
        const clamped = Math.max(-fullScale, Math.min(fullScale, Number(d)));
        const pct = (Math.abs(clamped) / fullScale) * 50;
        width = Math.max(2, pct);
        left = clamped >= 0 ? 50 : 50 - width;
        cls = tone(Math.abs(d), 25.0, 8.0);
      }
      return (
        '<div class="joint-row" role="listitem">' +
        '<span class="j-name">' + label + "</span>" +
        '<span class="j-pos num">' + fmtVal(init[idx], unit) + "</span>" +
        '<span class="j-pos num">' + fmtVal(cur[idx], unit) + "</span>" +
        '<div class="j-track"><div class="j-safe"></div><div class="j-zero"></div>' +
        '<div class="j-fill ' + cls + '" style="left:' + left.toFixed(1) + "%;width:" + width.toFixed(1) + '%"></div>' +
        "</div>" +
        '<span class="j-delta num ' + cls + '">' + fmtSigned(d, unit) + "</span>" +
        "</div>"
      );
    }).join("");
  }

  function renderEpisodes(data) {
    const eps = Array.isArray(data.episodes) ? data.episodes : [];
    const st = data.state || {};
    els.exportSummary.textContent =
      "已完成 " + Number(st.export_done || 0) + " · 待导出 " + Number(st.export_pending || 0);
    if (!eps.length) {
      els.episodesList.innerHTML = '<div class="empty-hint">按 [1]-[4] 启动任务并停止后，将自动导出同步 1280×480 双视角 MP4</div>';
      return;
    }
    els.episodesList.innerHTML = eps.map((ep) => {
      const badgeCls = ep.status || "queued";
      const badgeTxt = EXPORT_LABEL[badgeCls] || badgeCls;
      const dl = ep.combined_name
        ? '<a class="ep-dl" href="/api/videos/' + encodeURIComponent(ep.combined_name) + '" target="_blank">下载双视角 MP4</a>'
        : "";
      const meta =
        "EP" + String(ep.ep_counter || 0).padStart(2, "0") +
        " · Task " + ep.task_id +
        " · " + (ep.outcome || "") +
        " · " + Number(ep.duration_s || 0).toFixed(1) + "s";
      return (
        '<div class="ep-row">' +
        '<div class="ep-meta"><span class="ep-name num">' + meta + "</span>" +
        '<span class="ep-badge ' + badgeCls + '">' + badgeTxt + "</span></div>" +
        dl +
        "</div>"
      );
    }).join("");
  }

  function renderTelemetry(data) {
    const st = data.state || {};
    const srv = data.server || {};
    const phase = st.phase || "idle";
    activeEpisodeId = st.episode_id || "";

    els.root.setAttribute("data-phase", phase);
    els.phaseText.textContent = PHASE_LABEL[phase] || st.phase_label || phase;
    els.modelMeta.textContent = (srv.config || "pi05_piper_tempo") + " · " + (srv.checkpoint || "epoch5");
    els.epTitle.textContent = "EP " + String(st.ep_counter || 0).padStart(2, "0");

    els.kpiElapsed.textContent = Number(st.ep_elapsed_s || 0).toFixed(1) + " s";
    els.kpiChunk.textContent = "CHK " + String(st.chunk_id || 0).padStart(3, "0") + " · " + Number(st.executed_actions || 0) + " 步";

    const rf = st.rec_frames || {};
    const recHead = Number(rf.head || 0);
    const recWrist = Number(rf.left_wrist || 0);
    els.kpiRec.textContent = String(Math.min(recHead, recWrist) || Math.max(recHead, recWrist));
    els.kpiRecSub.textContent = "H " + recHead + " · W " + recWrist;

    els.kpiRuns.textContent = String(Number(st.total_runs || 0));
    els.kpiOkFail.textContent = "成 " + Number(st.total_success || 0) + " · 败 " + Number(st.total_fail || 0);

    if (st.task_id !== null && st.task_id !== undefined && phase !== "idle") {
      els.activePrompt.textContent = "Task " + st.task_id + " | " + (st.prompt || "");
    } else if (st.phase_label) {
      els.activePrompt.textContent = st.phase_label;
    }

    els.epIdReadout.textContent = activeEpisodeId || "待命";
    els.mRtt.textContent = st.last_rtt_ms != null ? Math.round(st.last_rtt_ms) + " ms" : "-- ms";
    els.mPolicy.textContent = st.last_policy_ms != null ? Math.round(st.last_policy_ms) + " ms" : "-- ms";
    els.mSam.textContent = st.sam_frame_id != null
      ? "#" + st.sam_frame_id + " / " + (st.sam_lag_ms != null ? Math.round(st.sam_lag_ms) + "ms" : "--")
      : "--";

    const canStart = phase === "idle";
    const isRunning = phase === "starting" || phase === "running";
    document.querySelectorAll(".task-btn").forEach((btn) => {
      const tid = Number(btn.getAttribute("data-task-id"));
      btn.disabled = !canStart;
      btn.classList.toggle("is-active", isRunning && st.task_id === tid);
    });

    const autoRec = Boolean(st.auto_record);
    els.btnV.disabled = !canStart;
    els.btnV.classList.toggle("is-active", autoRec);
    els.btnV.setAttribute("aria-checked", autoRec ? "true" : "false");
    els.recBadge.textContent = autoRec ? "开启" : "关闭";

    els.btnSpace.disabled = !isRunning;
    els.btnC.disabled = !isRunning;
    els.btnF.disabled = !isRunning;
    els.btnX.disabled = !isRunning && phase !== "moving";
    els.btnR.disabled = !canStart;
    els.btnQ.disabled = false;
  }

  async function sendKey(key) {
    const payload = { key };
    if (["space", "c", "f", "x"].includes(key) && activeEpisodeId) {
      payload.episode_id = activeEpisodeId;
    }
    try {
      const res = await fetch("/api/key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (!res.ok || !out.ok) {
        showToast(out.error || "指令无效");
      } else {
        showToast("已触发 [" + String(out.key).toUpperCase() + "]");
      }
    } catch (_) {
      showToast("控制台连接断开");
    }
  }

  function bindInputs() {
    document.querySelectorAll("[data-key]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!btn.disabled) sendKey(btn.getAttribute("data-key"));
      });
    });

    const KEY_MAP = { "1": "1", "2": "2", "3": "3", "4": "4", v: "v", " ": "space", c: "c", f: "f", x: "x", r: "r", q: "q" };
    window.addEventListener("keydown", (ev) => {
      if (ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const raw = ev.key === " " ? " " : String(ev.key || "").toLowerCase();
      const mapped = KEY_MAP[raw];
      if (!mapped) return;
      ev.preventDefault();
      const btn = document.querySelector('[data-key="' + mapped + '"]');
      if (btn && btn.disabled) return;
      sendKey(mapped);
    });
  }

  async function pollOnce() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      renderCameras(data);
      renderJoints(data);
      renderEpisodes(data);
      renderTelemetry(data);
    } catch (_) {}
  }

  bindInputs();
  pollOnce();
  setInterval(pollOnce, 200);
})();
