/* ==========================================================================
   手语通 · SignBridge Studio — Dual-Hand Frontend Controller & Minimalist Renderer
   Supports 1-hand (21pt) & 2-hand (42pt) real-time webcam + offline simulator
   ========================================================================== */

(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants & Hand Skeleton Topology (MediaPipe 21-point standard)
  // ---------------------------------------------------------------------------
  const HAND_CONNECTIONS = [
    // Palm
    [0, 1], [0, 5], [0, 17],
    [5, 9], [9, 13], [13, 17],
    // Thumb
    [1, 2], [2, 3], [3, 4],
    // Index
    [5, 6], [6, 7], [7, 8],
    // Middle
    [9, 10], [10, 11], [11, 12],
    // Ring
    [13, 14], [14, 15], [15, 16],
    // Pinky
    [17, 18], [18, 19], [19, 20],
  ];

  const FINGERTIPS = [4, 8, 12, 16, 20];

  // Minimalist dual-hand palette: understated, crisp, zero neon clutter
  const HAND_STYLES = {
    left: {
      bone: "#E2E8F0",
      halo: "rgba(94, 234, 212, 0.22)",
      tip: "#5EEAD4",
      palmFill: "rgba(94, 234, 212, 0.08)",
      tagBg: "rgba(15, 23, 42, 0.80)",
      tagBorder: "rgba(94, 234, 212, 0.45)",
      code: "L",
    },
    right: {
      bone: "#FFFFFF",
      halo: "rgba(96, 165, 250, 0.24)",
      tip: "#60A5FA",
      palmFill: "rgba(96, 165, 250, 0.09)",
      tagBg: "rgba(17, 19, 24, 0.82)",
      tagBorder: "rgba(147, 197, 253, 0.45)",
      code: "R",
    },
  };

  // ---------------------------------------------------------------------------
  // Application State
  // ---------------------------------------------------------------------------
  const state = {
    sessionId: "studio_" + Math.random().toString(36).slice(2, 10),
    activeTab: "live",
    ttsAuto: true,
    ttsMode: "sentence",       // "sentence" | "word"
    sensitivity: "standard",   // "strict" | "standard" | "sensitive"
    recognitionMode: "auto",   // "auto" | "two_hands" | "single" | "fingerspell"
    mirrorWebcam: true,

    // Lexicon & Demo data
    signs: [],
    signMap: new Map(),
    demoSentences: [],
    deckCategory: "全部",
    deckSearch: "",
    lexiconCategory: "全部",
    lexiconSearch: "",

    // Live Stage mode
    mode: "sim", // "sim" | "webcam"
    currentHands: [], // Array of 1 or 2 normalized 21x3 landmarks
    targetHands: [],
    activeSignLabel: "待机演示 · 你好",
    lastFrameTime: performance.now(),
    fps: 60,

    // Playback queue for virtual simulator
    playbackToken: 0,
    isPlayingDemo: false,
    playingDemoId: null,
    idleSign: null,

    // Webcam & MediaPipe Hands (maxNumHands = 2)
    webcamActive: false,
    webcamStream: null,
    mpHands: null,
    mpLoaded: false,
    ws: null,
    wsReady: false,
    wsInFlight: false,
    wsInFlightTimer: null,
    lastRecognizeAt: 0,
    lastNoHandSentAt: 0,
    hadHandsInFrame: false,
    recognizeInFlight: false,
    latestWebcamHands: [], // [{landmarks, handedness}]
    latestIsoHands: [],    // [21x3, ...]
    smoothedIsoHands: [],  // EMA-smoothed [21x3, ...] for steady real-webcam recognition
    latestHandLabels: [],  // ["左手", "右手"]

    // Anti-spam TTS scheduling state
    pendingSpeakTimer: null,
    pendingSpeakText: "",
    pendingSpeakDeadline: 0,
    lastSpokenText: "",
    lastSpokenAt: 0,

    // Bidirectional Text-to-Sign state
    t2sSpeed: 1.0,
    t2sListening: false,
    t2sRecognition: null,

    // Pipeline state
    glossSequence: [],
    lastTranslation: "",
    liveRecognized: null,
    livePerHand: [],
    liveHandMode: "single",

    // Enrollment state
    enrollHandMode: "single", // "single" | "two"
    enrollMode: "slider",     // "slider" | "webcam"
    enrollCurls: [0.12, 0.08, 0.88, 0.90, 0.10],
    enrollTilt: 0,
    enrollSpacing: 0.28,
    enrollSamples: [],

    // Analytics & Charts
    metrics: null,
    chartModel: "single", // "single" | "dual"
    cmHoverCell: null,
    trainHoverIdx: null,
  };

  // ---------------------------------------------------------------------------
  // DOM Helpers
  // ---------------------------------------------------------------------------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  let toastTimer = null;
  function showToast(msg) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2500);
  }

  function showCameraNotice(msg) {
    $("#camera-notice-text").textContent = msg;
    $("#camera-notice").classList.remove("hidden");
  }

  function hideCameraNotice() {
    $("#camera-notice").classList.add("hidden");
  }

  // ---------------------------------------------------------------------------
  // Landmark Normalization, Interpolation & Synthetic 1/2-Hand Generator
  // ---------------------------------------------------------------------------
  function normalizeLandmarks(raw) {
    if (!Array.isArray(raw) || raw.length !== 21) return null;
    return raw.map((pt) => {
      if (Array.isArray(pt)) {
        return [Number(pt[0]) || 0, Number(pt[1]) || 0, Number(pt[2]) || 0];
      }
      return [Number(pt.x) || 0, Number(pt.y) || 0, Number(pt.z) || 0];
    });
  }

  function lerpLandmarks(a, b, t) {
    if (!a) return b;
    if (!b) return a;
    const clamped = Math.max(0, Math.min(1, t));
    const out = new Array(21);
    for (let i = 0; i < 21; i++) {
      out[i] = [
        a[i][0] + (b[i][0] - a[i][0]) * clamped,
        a[i][1] + (b[i][1] - a[i][1]) * clamped,
        a[i][2] + (b[i][2] - a[i][2]) * clamped,
      ];
    }
    return out;
  }

  function lerpHandsList(curHands, tgtHands, t) {
    if (!Array.isArray(tgtHands) || tgtHands.length === 0) return [];
    if (!Array.isArray(curHands) || curHands.length !== tgtHands.length) {
      return tgtHands.map((h) => h.map((p) => [...p]));
    }
    return tgtHands.map((h, idx) => lerpLandmarks(curHands[idx], h, t));
  }

  function synthesizeHandFromCurls(curls = [0.1, 0.1, 0.1, 0.1, 0.1], tilt = 0, options = {}) {
    const cx = typeof options.cx === "number" ? options.cx : 0.5;
    const cy = typeof options.cy === "number" ? options.cy : 0.78;
    const mirrorX = Boolean(options.mirrorX);
    const scale = typeof options.scale === "number" ? options.scale : 1.0;

    const pts = new Array(21);
    pts[0] = [0, 0, 0];

    // Thumb (1..4) in local frame
    const tc = curls[0];
    const thumbBase = [-0.10, -0.08, -0.02];
    const thumbMcp = [-0.16 + tc * 0.05, -0.17 + tc * 0.03, -0.03];
    const thumbIp = [thumbMcp[0] - 0.05 + tc * 0.12, thumbMcp[1] - 0.07 + tc * 0.05, -0.03 - tc * 0.03];
    const thumbTip = [thumbIp[0] - 0.03 + tc * 0.10, thumbIp[1] - 0.06 + tc * 0.07, -0.02 - tc * 0.04];
    pts[1] = thumbBase;
    pts[2] = thumbMcp;
    pts[3] = thumbIp;
    pts[4] = thumbTip;

    // Four fingers
    const specs = [
      { baseIdx: 5, xOff: -0.09, yOff: -0.24, len: 0.25, angle: -0.14, curl: curls[1] },
      { baseIdx: 9, xOff: -0.025, yOff: -0.26, len: 0.28, angle: -0.03, curl: curls[2] },
      { baseIdx: 13, xOff: 0.04, yOff: -0.245, len: 0.26, angle: 0.07, curl: curls[3] },
      { baseIdx: 17, xOff: 0.10, yOff: -0.21, len: 0.21, angle: 0.18, curl: curls[4] },
    ];

    for (const f of specs) {
      const mcp = [f.xOff, f.yOff, 0];
      const c = f.curl;
      const dx = Math.sin(f.angle);
      const dy = -Math.cos(f.angle);

      const pipLen = f.len * 0.42;
      const dipLen = f.len * 0.30;
      const tipLen = f.len * 0.28;

      const pip = [
        mcp[0] + dx * pipLen * (1 - c * 0.25),
        mcp[1] + dy * pipLen * (1 - c * 0.65),
        -0.01 - c * 0.04,
      ];
      const dip = [
        pip[0] + dx * dipLen * (1 - c * 0.7),
        pip[1] + dy * dipLen * (1 - c * 1.45),
        -0.015 - c * 0.06,
      ];
      const tip = [
        dip[0] + dx * tipLen * (1 - c * 0.9),
        dip[1] + dy * tipLen * (1 - c * 1.75),
        -0.01 - c * 0.04,
      ];

      pts[f.baseIdx] = mcp;
      pts[f.baseIdx + 1] = pip;
      pts[f.baseIdx + 2] = dip;
      pts[f.baseIdx + 3] = tip;
    }

    const effectiveTilt = mirrorX ? -tilt : tilt;
    const cosT = Math.cos(effectiveTilt);
    const sinT = Math.sin(effectiveTilt);

    return pts.map(([lx, ly, lz]) => {
      const mx = (mirrorX ? -lx : lx) * scale;
      const my = ly * scale;
      const rx = mx * cosT - my * sinT;
      const ry = mx * sinT + my * cosT;
      return [cx + rx, cy + ry, lz * scale];
    });
  }

  function synthesizeTwoHandsFromCurls(curls, tilt, spacing = 0.28) {
    const half = Math.max(0.08, Math.min(0.28, spacing * 0.5));
    const left = synthesizeHandFromCurls(curls, tilt, { cx: 0.5 - half, cy: 0.76, mirrorX: true, scale: 0.88 });
    const right = synthesizeHandFromCurls(curls, tilt, { cx: 0.5 + half, cy: 0.76, mirrorX: false, scale: 0.88 });
    return [left, right];
  }

  // ---------------------------------------------------------------------------
  // Minimalist HiDPI Dual-Hand Stage Renderer
  // ---------------------------------------------------------------------------
  function setupHiDPICanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, r);
    } else {
      ctx.rect(x, y, w, h);
    }
  }

  function drawHandsStage(canvas, handsEntries, options = {}) {
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const {
      video = null,
      mini = false,
      mirrorVideo = true,
      showOverlayTags = false,
    } = options;

    // 1. Backdrop: transparent overlay over live <video>, or matte graphite in simulation mode
    let videoCover = null;
    if (video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
      ctx.clearRect(0, 0, w, h);
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const vScale = Math.max(w / vw, h / vh);
      const dw = vw * vScale;
      const dh = vh * vScale;
      const dx = (w - dw) / 2;
      const dy = (h - dh) / 2;
      videoCover = { dx, dy, dw, dh };

      // Subtle top/bottom vignette for crisp HUD & skeleton legibility
      const vig = ctx.createLinearGradient(0, 0, 0, h);
      vig.addColorStop(0, "rgba(17, 19, 24, 0.22)");
      vig.addColorStop(0.22, "rgba(17, 19, 24, 0)");
      vig.addColorStop(0.74, "rgba(17, 19, 24, 0)");
      vig.addColorStop(1, "rgba(17, 19, 24, 0.44)");
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h);
    } else {
      ctx.fillStyle = "#14161B";
      ctx.fillRect(0, 0, w, h);
      // Minimalist fine dot matrix in simulation / preview mode
      const step = mini ? 22 : 28;
      ctx.fillStyle = "rgba(255, 255, 255, 0.075)";
      for (let x = step; x < w; x += step) {
        for (let y = step; y < h; y += step) {
          ctx.fillRect(x, y, 1.3, 1.3);
        }
      }
    }

    // Normalize handsEntries into [{landmarks, side}]
    const validHands = (Array.isArray(handsEntries) ? handsEntries : [])
      .map((entry, idx) => {
        if (!entry) return null;
        if (Array.isArray(entry) && entry.length === 21) {
          return {
            landmarks: entry,
            side: handsEntries.length === 2 ? (idx === 0 ? "left" : "right") : "right",
            label: handsEntries.length === 2 ? (idx === 0 ? "左手" : "右手") : "右手",
          };
        }
        if (entry.landmarks && entry.landmarks.length === 21) {
          return {
            landmarks: entry.landmarks,
            side: entry.side || (idx === 0 ? "left" : "right"),
            label: entry.label || (entry.side === "left" ? "左手" : "右手"),
          };
        }
        return null;
      })
      .filter(Boolean);

    if (validHands.length === 0) {
      if (!mini) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.56)";
        ctx.font = '500 13px "Noto Sans SC", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("请将单手或双手置于镜头视野内，或点击下方演示词条", w / 2, h / 2);
      }
      return;
    }

    // 2. Projection: exact video alignment in webcam mode, unified auto-fit bounding box in sim/mini mode
    let project;
    if (videoCover && !mini) {
      project = (pt) => {
        const nx = mirrorVideo ? 1 - pt[0] : pt[0];
        return [
          videoCover.dx + nx * videoCover.dw,
          videoCover.dy + pt[1] * videoCover.dh,
        ];
      };
    } else {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const item of validHands) {
        for (const p of item.landmarks) {
          if (p[0] < minX) minX = p[0];
          if (p[0] > maxX) maxX = p[0];
          if (p[1] < minY) minY = p[1];
          if (p[1] > maxY) maxY = p[1];
        }
      }
      const spanX = Math.max(0.20, maxX - minX);
      const spanY = Math.max(0.20, maxY - minY);
      const padX = mini ? w * 0.14 : (validHands.length === 2 ? w * 0.14 : w * 0.25);
      const padY = mini ? h * 0.15 : h * 0.20;
      const scale = Math.min((w - padX * 2) / spanX, (h - padY * 2) / spanY);
      const midX = (minX + maxX) / 2;
      const midY = (minY + maxY) / 2;
      const centerY = mini ? h * 0.52 : h * 0.45;

      project = (pt) => [
        w * 0.5 + (pt[0] - midX) * scale,
        centerY + (pt[1] - midY) * scale,
      ];
    }

    // 3. Draw each hand skeleton cleanly
    const handBoxes = [];
    validHands.forEach((item, hIdx) => {
      const style = HAND_STYLES[item.side] || HAND_STYLES.right;
      const pts2d = item.landmarks.map(project);

      let bx1 = Infinity, by1 = Infinity, bx2 = -Infinity, by2 = -Infinity;
      for (const [px, py] of pts2d) {
        if (px < bx1) bx1 = px;
        if (py < by1) by1 = py;
        if (px > bx2) bx2 = px;
        if (py > by2) by2 = py;
      }
      handBoxes.push({ bx1, by1, bx2, by2, style, item, hIdx, wrist: pts2d[0] });

      // Translucent minimalist palm fill
      const palmIdx = [0, 1, 5, 9, 13, 17];
      ctx.save();
      ctx.beginPath();
      palmIdx.forEach((idx, i) => {
        const [px, py] = pts2d[idx];
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = style.palmFill;
      ctx.fill();
      ctx.restore();

      // Clean bone segments
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (const [a, b] of HAND_CONNECTIONS) {
        const [x1, y1] = pts2d[a];
        const [x2, y2] = pts2d[b];

        // Soft halo
        ctx.strokeStyle = style.halo;
        ctx.lineWidth = mini ? 3.5 : 6;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Crisp core bone
        ctx.strokeStyle = style.bone;
        ctx.lineWidth = mini ? 1.6 : 2.3;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
      ctx.restore();

      // Minimalist joint dots
      for (let i = 0; i < 21; i++) {
        const [x, y] = pts2d[i];
        const isTip = FINGERTIPS.includes(i);
        ctx.beginPath();
        ctx.arc(x, y, mini ? (isTip ? 2.4 : 1.6) : (isTip ? 4.2 : 2.8), 0, Math.PI * 2);
        ctx.fillStyle = isTip ? style.tip : "#14161B";
        ctx.fill();
        ctx.lineWidth = mini ? 1.2 : 1.6;
        ctx.strokeStyle = style.bone;
        ctx.stroke();
      }

      // Subtle wrist L/R badge when 2 hands are rendered on main stage
      if (!mini && validHands.length === 2) {
        const [wx, wy] = pts2d[0];
        ctx.save();
        drawRoundedRect(ctx, wx - 11, wy + 8, 22, 18, 5);
        ctx.fillStyle = style.tagBg;
        ctx.strokeStyle = style.tagBorder;
        ctx.lineWidth = 1;
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = '600 10.5px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(style.code, wx, wy + 17.5);
        ctx.restore();
      }
    });

    // 4. Clean minimalist floating recognition tag(s) above hands on main stage
    if (!mini && showOverlayTags && state.liveRecognized && state.liveRecognized.gloss) {
      if (validHands.length === 2 && state.liveHandMode === "two_hands_independent" && state.livePerHand.length === 2) {
        // Show clean per-hand floating tags above Left & Right hands
        handBoxes.forEach((box, idx) => {
          const per = state.livePerHand[idx];
          if (!per || !per.best) return;
          const pct = Math.round((per.best.confidence || 0) * 100);
          const confOk = state.liveRecognized.isConfident !== false && pct >= 58;
          const txt = confOk ? `${box.style.code} · ${per.best.gloss} ${pct}%` : `${box.style.code} · 相似度 ${pct}%`;
          drawFloatingPill(ctx, txt, (box.bx1 + box.bx2) / 2, box.by1 - 16, w, confOk ? box.style.tagBorder : "rgba(156, 163, 175, 0.45)");
        });
      } else {
        // Unified clean floating pill above primary / combined two-hand bounding box
        let ux1 = Infinity, uy1 = Infinity, ux2 = -Infinity;
        for (const b of handBoxes) {
          if (b.bx1 < ux1) ux1 = b.bx1;
          if (b.by1 < uy1) uy1 = b.by1;
          if (b.bx2 > ux2) ux2 = b.bx2;
        }
        const pct = Math.round((state.liveRecognized.confidence || 0) * 100);
        const prefix = state.liveHandMode === "two_hands" ? "双手 · " : "";
        const isConf = state.liveRecognized.isConfident !== false;
        const txt = isConf ? `${prefix}${state.liveRecognized.gloss}  ${pct}%` : `${prefix}相似度 ${pct}% · 暂不翻译`;
        const border = !isConf
          ? "rgba(156, 163, 175, 0.45)"
          : state.liveHandMode === "two_hands"
            ? "rgba(96, 165, 250, 0.7)"
            : "rgba(255, 255, 255, 0.28)";
        drawFloatingPill(ctx, txt, (ux1 + ux2) / 2, uy1 - 18, w, border);
      }
    }
  }

  function drawFloatingPill(ctx, text, centerX, anchorY, canvasW, borderColor) {
    ctx.save();
    ctx.font = '600 13.5px "Noto Sans SC", "Microsoft YaHei", sans-serif';
    const tw = ctx.measureText(text).width;
    const pillW = tw + 22;
    const pillH = 28;
    const px = Math.max(14, Math.min(canvasW - pillW - 14, centerX - pillW / 2));
    const py = Math.max(48, anchorY - pillH);

    drawRoundedRect(ctx, px, py, pillW, pillH, 8);
    ctx.fillStyle = "rgba(17, 19, 24, 0.80)";
    ctx.strokeStyle = borderColor || "rgba(255, 255, 255, 0.25)";
    ctx.lineWidth = 1.2;
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#FFFFFF";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, px + pillW / 2, py + pillH / 2 + 0.5);
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // Backend API Wrapper & TTS
  // ---------------------------------------------------------------------------
  async function apiFetch(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status}: ${errText}`);
    }
    return res.json();
  }

  const SENSITIVITY_HOLD_LABELS = {
    strict: "0.85 秒",
    standard: "0.7 秒",
    sensitive: "0.4 秒",
  };

  function cancelPendingSpeech() {
    if (state.pendingSpeakTimer) {
      clearTimeout(state.pendingSpeakTimer);
      state.pendingSpeakTimer = null;
    }
    state.pendingSpeakText = "";
    state.pendingSpeakDeadline = 0;
  }

  function speakChinese(text, options = {}) {
    const clean = String(text || "").trim();
    if (!clean || !("speechSynthesis" in window)) return;
    const force = Boolean(options.force);
    const now = Date.now();
    if (!force) {
      if (clean === state.lastSpokenText && now - state.lastSpokenAt < 3500) {
        return;
      }
      if (now - state.lastSpokenAt < 700) {
        return;
      }
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(clean);
      utter.lang = "zh-CN";
      utter.rate = 1.02;
      utter.pitch = 1.0;
      window.speechSynthesis.speak(utter);
      state.lastSpokenText = clean;
      state.lastSpokenAt = now;
    } catch (_) {}
  }

  function flushPendingSpeech() {
    const text = state.pendingSpeakText;
    cancelPendingSpeech();
    if (!text || !state.ttsAuto) return;
    speakChinese(text, { force: false });
    const pill = $("#cslr-gate-pill");
    if (pill) {
      pill.textContent = "已播报整句";
      pill.className = "gate-status-pill is-emitted";
    }
  }

  function scheduleSentenceSpeech(text, delayMs = 1500) {
    const clean = String(text || "").trim();
    if (!clean || !state.ttsAuto) return;
    if (state.pendingSpeakTimer) {
      clearTimeout(state.pendingSpeakTimer);
    }
    state.pendingSpeakText = clean;
    state.pendingSpeakDeadline = Date.now() + delayMs;
    state.pendingSpeakTimer = setTimeout(() => {
      flushPendingSpeech();
    }, delayMs);
  }

  function expeditePendingSpeech(maxDelayMs = 750) {
    if (!state.pendingSpeakText || !state.pendingSpeakTimer || !state.ttsAuto || state.ttsMode !== "sentence") {
      return;
    }
    const remaining = state.pendingSpeakDeadline - Date.now();
    if (remaining > maxDelayMs) {
      scheduleSentenceSpeech(state.pendingSpeakText, maxDelayMs);
    }
  }

  function updateGateStatusUI(cslr) {
    const pill = $("#cslr-gate-pill");
    const fill = $("#hud-stability-fill");
    if (!cslr) return;

    const progress = Math.max(
      0,
      Math.min(1, Number(typeof cslr.hold_progress === "number" ? cslr.hold_progress : cslr.stability) || 0)
    );
    const pct = Math.round(progress * 100);
    const status = cslr.gate_status || "idle";

    if (fill) {
      fill.style.width = `${pct}%`;
      fill.classList.toggle("is-emitted", status === "emitted");
      fill.classList.toggle("is-transition", status === "transition");
    }

    if (!pill) return;
    pill.className = "gate-status-pill";
    if (status === "emitted") {
      pill.textContent = cslr.emitted_gloss ? `已入词：${cslr.emitted_gloss}` : "已入词";
      pill.classList.add("is-emitted");
    } else if (status === "holding") {
      pill.textContent = `定格确认 ${pct}%`;
      pill.classList.add("is-holding");
    } else if (status === "transition") {
      pill.textContent = "移动过渡 · 已忽略";
      pill.classList.add("is-warn");
    } else if (status === "low_similarity" || status === "low_confidence" || status === "low_margin") {
      pill.textContent = "相似度偏低 · 不翻译";
      pill.classList.add("is-warn");
    } else if (status === "cooldown") {
      pill.textContent = "防连发冷却中";
    } else if (status === "locked_duplicate") {
      pill.textContent = "已锁定 · 请换动作";
    } else if (status === "pingpong_blocked") {
      pill.textContent = "防抖已拦截";
      pill.classList.add("is-warn");
    } else {
      pill.textContent = state.pendingSpeakText ? "停顿后将播报整句" : "待机就绪";
    }
  }

  // ---------------------------------------------------------------------------
  // Sign Frame Extraction (Supports Both 1-Hand and 2-Hand Signs)
  // ---------------------------------------------------------------------------
  function getSignHandFrames(sign) {
    if (!sign) return [[synthesizeHandFromCurls()]];
    if (Array.isArray(sign.frames_hands) && sign.frames_hands.length > 0) {
      const cleaned = sign.frames_hands
        .map((frame) => (Array.isArray(frame) ? frame.map(normalizeLandmarks).filter(Boolean) : []))
        .filter((frame) => frame.length > 0);
      if (cleaned.length > 0) return cleaned;
    }
    if (Array.isArray(sign.frames) && sign.frames.length > 0) {
      const cleaned = sign.frames.map(normalizeLandmarks).filter(Boolean).map((lm) => [lm]);
      if (cleaned.length > 0) return cleaned;
    }
    if (Array.isArray(sign.canonical_hands) && sign.canonical_hands.length > 0) {
      const baseHands = sign.canonical_hands.map(normalizeLandmarks).filter(Boolean);
      if (baseHands.length > 0) {
        const frames = [];
        for (let f = 0; f < 12; f++) {
          const dy = Math.sin((f / 11) * Math.PI * 2) * 0.012;
          frames.push(baseHands.map((h) => h.map(([x, y, z]) => [x, y + dy, z])));
        }
        return frames;
      }
    }
    const base = normalizeLandmarks(sign.canonical_landmarks) || synthesizeHandFromCurls();
    const frames = [];
    for (let f = 0; f < 12; f++) {
      const dy = Math.sin((f / 11) * Math.PI * 2) * 0.012;
      frames.push([base.map(([x, y, z]) => [x, y + dy, z])]);
    }
    return frames;
  }

  function getSignCanonicalHands(sign) {
    if (!sign) return [synthesizeHandFromCurls()];
    if (Array.isArray(sign.canonical_hands) && sign.canonical_hands.length > 0) {
      const cleaned = sign.canonical_hands.map(normalizeLandmarks).filter(Boolean);
      if (cleaned.length > 0) return cleaned;
    }
    const single = normalizeLandmarks(sign.canonical_landmarks);
    if (single) return [single];
    return getSignHandFrames(sign)[0];
  }

  // ---------------------------------------------------------------------------
  // Stage Animation Loop (60 FPS smooth rendering)
  // ---------------------------------------------------------------------------
  let idlePhase = 0;
  function startStageLoop() {
    const canvas = $("#hand-stage");
    const video = $("#webcam-video");

    function tick(now) {
      const dt = now - state.lastFrameTime;
      state.lastFrameTime = now;
      if (dt > 0 && dt < 500) {
        state.fps = Math.round(state.fps * 0.88 + (1000 / dt) * 0.12);
      }

      if (state.activeTab === "live") {
        $("#hud-fps").textContent = String(state.fps);

        if (state.mode === "webcam" && state.webcamActive) {
          drawHandsStage(canvas, state.latestWebcamHands, {
            video,
            mini: false,
            mirrorVideo: state.mirrorWebcam,
            showOverlayTags: true,
          });
        } else {
          if (state.targetHands && state.targetHands.length > 0) {
            state.currentHands = lerpHandsList(state.currentHands, state.targetHands, 0.24);
          } else if (state.idleSign) {
            idlePhase += 0.025;
            const frames = getSignHandFrames(state.idleSign);
            const idx = Math.floor(((Math.sin(idlePhase) + 1) / 2) * (frames.length - 1));
            state.currentHands = lerpHandsList(state.currentHands, frames[idx], 0.15);
          }
          drawHandsStage(canvas, state.currentHands, {
            video: null,
            mini: false,
            showOverlayTags: true,
          });
        }
      }

      if (state.activeTab === "lexicon") {
        renderEnrollPreview();
      }

      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------------------
  // Recognition & Pipeline UI Updates (Single + Dual Hand)
  // ---------------------------------------------------------------------------
  function updateHandSlotsUI(perHand, handMode) {
    const leftSlot = $("#slot-left-hand");
    const rightSlot = $("#slot-right-hand");
    const leftVal = $("#slot-left-val");
    const rightVal = $("#slot-right-val");
    const leftConf = $("#slot-left-conf");
    const rightConf = $("#slot-right-conf");

    if (!Array.isArray(perHand) || perHand.length === 0) {
      leftSlot.classList.remove("active");
      rightSlot.classList.remove("active");
      leftVal.textContent = "未入镜";
      rightVal.textContent = "未入镜";
      leftConf.textContent = "--";
      rightConf.textContent = "--";
      return;
    }

    let leftEntry = null;
    let rightEntry = null;

    if (perHand.length === 2) {
      leftEntry = perHand.find((h) => String(h.handedness).includes("左")) || perHand[0];
      rightEntry = perHand.find((h) => h !== leftEntry) || perHand[1];
    } else {
      const only = perHand[0];
      if (String(only.handedness).includes("左")) leftEntry = only;
      else rightEntry = only;
    }

    if (leftEntry && leftEntry.best) {
      leftSlot.classList.add("active");
      leftVal.textContent = leftEntry.best.gloss;
      leftConf.textContent = `${Math.round((leftEntry.best.confidence || 0) * 100)}%`;
    } else {
      leftSlot.classList.remove("active");
      leftVal.textContent = "未入镜";
      leftConf.textContent = "--";
    }

    if (rightEntry && rightEntry.best) {
      rightSlot.classList.add("active");
      rightVal.textContent = rightEntry.best.gloss;
      rightConf.textContent = `${Math.round((rightEntry.best.confidence || 0) * 100)}%`;
    } else {
      rightSlot.classList.remove("active");
      rightVal.textContent = "未入镜";
      rightConf.textContent = "--";
    }
  }

  function applyRecognizeResponse(data) {
    if (!data || data.error) return;
    if (data.event === "no_hand") {
      if (data.cslr) {
        updateGateStatusUI(data.cslr);
      }
      return;
    }

    const handCount = Number(data.hand_count) || (Array.isArray(data.per_hand) ? data.per_hand.length : 1);
    const handMode = data.hand_mode || (handCount >= 2 ? "two_hands" : "single");
    state.liveHandMode = handMode;
    state.livePerHand = Array.isArray(data.per_hand) ? data.per_hand : [];

    $("#hud-hand-count").textContent = `${handCount} 手`;
    updateHandSlotsUI(state.livePerHand, handMode);

    // Latency
    if (typeof data.latency_ms === "number") {
      const lat = `${data.latency_ms.toFixed(1)} ms`;
      $("#hud-latency").textContent = lat;
      $("#islr-latency-pill").textContent = lat;
    }

    // Hand mode labels
    const modeLabel =
      handMode === "two_hands"
        ? "双手手语"
        : handMode === "two_hands_independent"
          ? "双手独立"
          : handMode === "fingerspell"
            ? "汉语指拼"
            : "单手";
    const isDual = handMode === "two_hands" || handMode === "two_hands_independent";

    const overlayTag = $("#overlay-hand-tag");
    const islrModeChip = $("#islr-hand-mode-chip");
    if (overlayTag) {
      overlayTag.textContent = modeLabel;
      overlayTag.classList.toggle("is-dual", isDual);
    }
    if (islrModeChip) {
      islrModeChip.textContent = modeLabel;
      islrModeChip.classList.toggle("is-dual", isDual);
    }

    // Best prediction (always keep similarity/confidence percentage visible, but gate translation on threshold)
    const isConfident = data.is_confident !== false;
    const minConfPct = Math.round((Number(data.min_confidence_threshold) || 0.7) * 100);
    if (data.best) {
      const gloss = data.best.gloss || "—";
      const conf = Number(data.best.confidence) || 0;
      const sim = typeof data.best.similarity === "number" ? Number(data.best.similarity) : conf;
      const confPct = Math.round(conf * 100);
      const simPct = Math.round(sim * 100);
      const signInfo = state.signMap.get(gloss);
      const category =
        (Array.isArray(data.top_k) && data.top_k[0] && data.top_k[0].category) ||
        (signInfo && signInfo.category) ||
        (handMode === "two_hands" ? "双手手语" : "手语词汇");

      state.liveRecognized = {
        gloss: isConfident ? gloss : `未达阈值(${gloss})`,
        rawGloss: gloss,
        isConfident,
        confidence: conf,
        similarity: sim,
        category,
        pinyin: isConfident && signInfo ? signInfo.pinyin : "",
        description: !isConfident
          ? `当前最接近「${gloss}」（识别率 ${confPct}% / 相似度 ${simPct}%，低于 ${minConfPct}% 阈值，暂不翻译）`
          : handMode === "two_hands_independent" && state.livePerHand.length === 2
            ? `双手独立识别：${state.livePerHand.map((h) => `${h.handedness}「${h.best.gloss}」`).join(" + ")}`
            : signInfo
              ? (signInfo.description || signInfo.handshape || "")
              : "自定义手语词汇",
      };

      $("#islr-best-gloss").textContent = isConfident ? gloss : "未达阈值";
      $("#islr-conf-text").textContent = `${confPct}%`;

      const dock = $("#stage-meaning-dock");
      if (dock) dock.classList.toggle("is-recognized", isConfident);
      $("#overlay-sign-gloss").textContent = isConfident ? gloss : `相似：${gloss}`;
      $("#overlay-sign-pinyin").textContent = state.liveRecognized.pinyin;
      $("#overlay-sign-conf").textContent = `${confPct}%`;
      $("#overlay-sign-desc").textContent = state.liveRecognized.description || `已识别手语词汇「${gloss}」`;

      if (state.mode === "webcam") {
        $("#hud-active-sign").textContent = isConfident
          ? `${handCount === 2 ? "双手追踪" : "单手追踪"} · ${gloss}`
          : `${handCount === 2 ? "双手追踪" : "单手追踪"} · 相似度 ${confPct}%（未达阈值）`;
      }

      const circumference = 2 * Math.PI * 26;
      const offset = circumference * (1 - Math.max(0, Math.min(1, conf)));
      const ring = $("#islr-conf-ring");
      ring.style.strokeDashoffset = String(offset);
      ring.style.stroke = isConfident ? "#181A20" : "#9CA3AF";
    }

    // Top-K bars
    if (Array.isArray(data.top_k) && data.top_k.length > 0) {
      $("#islr-best-category").textContent = data.top_k[0].category || "手语词汇";
      const list = $("#islr-topk-list");
      list.innerHTML = data.top_k
        .slice(0, 3)
        .map((item, idx) => {
          const pct = Math.round((item.confidence || 0) * 100);
          return `
            <div class="topk-row rank-${idx + 1}">
              <span class="topk-name">${escapeHtml(item.gloss)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
              <span class="mono-val">${pct}%</span>
            </div>
          `;
        })
        .join("");
    }

    // Feature summary telemetry
    if (data.feature_summary) {
      const fs = data.feature_summary;
      if (typeof fs.hand_openness === "number") {
        const openPct = `${Math.round(fs.hand_openness * 100)}%`;
        $("#hud-openness").textContent = openPct;
        $("#telemetry-openness").textContent = openPct;
      }
      if (typeof fs.inter_hand_distance === "number") {
        $("#hud-inter-dist").textContent = fs.inter_hand_distance.toFixed(2);
      } else {
        $("#hud-inter-dist").textContent = "--";
      }
      if (fs.palm_orientation) {
        $("#islr-palm-orient").textContent = `掌向 ${fs.palm_orientation}`;
      }
      if (Array.isArray(fs.finger_curl)) {
        fs.finger_curl.slice(0, 5).forEach((val, idx) => {
          const v = Math.max(0, Math.min(1, Number(val) || 0));
          const pct = `${Math.round(v * 100)}%`;
          const bar = $(`#curl-bar-${idx}`);
          const hudBar = $(`#hud-curl-${idx}`);
          const txt = $(`#curl-val-${idx}`);
          if (bar) bar.style.width = pct;
          if (hudBar) hudBar.style.width = pct;
          if (txt) txt.textContent = v.toFixed(2);
        });
      }
    }

    // CSLR stream & stability / hold progress
    if (data.cslr) {
      updateGateStatusUI(data.cslr);
      if (Array.isArray(data.cslr.gloss_sequence)) {
        renderGlossStream(data.cslr.gloss_sequence);
      }
    }

    // Inline translation from WebSocket / REST (with anti-spam sentence-pause TTS)
    const emittedNew = Boolean(data.cslr && data.cslr.emitted_new);
    const emittedGloss = data.cslr && data.cslr.emitted_gloss ? String(data.cslr.emitted_gloss) : "";
    let translationText = "";
    if (data.slt && typeof data.slt === "object" && data.slt.translation) {
      translationText = String(data.slt.translation).trim();
      renderTranslationResult(data.slt, false);
    } else if (typeof data.translation === "string" && data.translation.trim()) {
      translationText = data.translation.trim();
      renderTranslationResult(
        {
          translation: translationText,
          grammar_notes: "实时连续手语词流 → 自然汉语翻译",
          confidence: data.best ? data.best.confidence : 0.9,
          mode: "ws_stream",
        },
        false
      );
    } else if (state.glossSequence.length === 0) {
      const overlaySub = $("#overlay-live-subtitle");
      const textEl = $("#slt-translation-text");
      const noteEl = $("#slt-grammar-note");
      const confPct = data.best ? Math.round((Number(data.best.confidence) || 0) * 100) : 0;
      const holdTip = SENSITIVITY_HOLD_LABELS[state.sensitivity] || "0.7 秒";

      if (isConfident && typeof data.live_preview === "string" && data.live_preview.trim()) {
        if (overlaySub) overlaySub.textContent = `定格预览：${data.live_preview.trim()}`;
        if (textEl) {
          textEl.textContent = data.live_preview.trim();
          textEl.classList.remove("is-placeholder");
        }
        if (noteEl) {
          noteEl.textContent = `相似度达标（${confPct}%），保持定格 ${holdTip} 自动入词`;
        }
      } else {
        // Low confidence / transition: DO NOT output translation, keep similarity % only
        if (overlaySub) {
          overlaySub.textContent =
            data.cslr && data.cslr.is_transition
              ? "手势移动过渡中 · 暂不翻译"
              : `识别率 ${confPct}%（低于 ${minConfPct}% 阈值 · 暂不翻译）`;
        }
        if (textEl) {
          textEl.textContent = `识别率偏低（${confPct}% < ${minConfPct}%），暂不翻译，请摆出清晰标准手势…`;
          textEl.classList.add("is-placeholder");
        }
        if (noteEl) {
          noteEl.textContent =
            data.cslr && data.cslr.is_transition
              ? `手势移动中已忽略，摆稳并定格 ${holdTip} 后再翻译`
              : `仅展示实时相似度百分比，达到 ${minConfPct}% 以上并定格 ${holdTip} 后才会翻译`;
        }
      }
    }

    if (emittedNew && !state.isPlayingDemo && state.ttsAuto && translationText) {
      if (state.ttsMode === "word") {
        cancelPendingSpeech();
        speakChinese(emittedGloss || translationText, { force: false });
      } else {
        const pauseDelay = state.mode === "webcam" ? 1500 : 1000;
        scheduleSentenceSpeech(translationText, pauseDelay);
        const noteEl = $("#slt-grammar-note");
        if (noteEl && state.mode === "webcam") {
          noteEl.textContent = `已录入「${emittedGloss || "新词"}」· 停顿 ${(pauseDelay / 1000).toFixed(1)} 秒或移开手后自动播报整句`;
        }
      }
    }
  }

  function renderGlossStream(glosses) {
    state.glossSequence = Array.isArray(glosses) ? glosses : [];
    const container = $("#cslr-gloss-stream");
    if (state.glossSequence.length === 0) {
      container.innerHTML =
        '<div class="gloss-empty">尚未捕获手语词流。播放演示句、点击快捷手势或摄像头比划后，词元将自动去重入列。</div>';
      return;
    }

    container.innerHTML = state.glossSequence
      .map((g, idx) => {
        const arrow = idx < state.glossSequence.length - 1 ? '<span class="gloss-arrow">→</span>' : "";
        return `
          <span class="gloss-chip">
            <span class="gloss-idx">${idx + 1}</span>
            <span>${escapeHtml(g)}</span>
            <button class="gloss-remove" type="button" data-remove-idx="${idx}" title="移除该词元">×</button>
          </span>${arrow}
        `;
      })
      .join("");
  }

  function renderTranslationResult(res, autoSpeak = true) {
    const textEl = $("#slt-translation-text");
    const noteEl = $("#slt-grammar-note");
    const metaEl = $("#slt-meta-info");
    const overlaySub = $("#overlay-live-subtitle");

    if (!res || !res.translation) {
      textEl.textContent = "等待手语词流输入，自动生成自然流畅汉语…";
      textEl.classList.add("is-placeholder");
      noteEl.textContent = "手语语序 → 自然汉语";
      metaEl.textContent = "置信度 --";
      if (overlaySub) overlaySub.textContent = "等待连续手语翻译…";
      state.lastTranslation = "";
      return;
    }

    textEl.textContent = res.translation;
    textEl.classList.remove("is-placeholder");
    noteEl.textContent = res.grammar_notes || "手语语序 → 自然汉语";
    const conf = typeof res.confidence === "number" ? `${Math.round(res.confidence * 100)}%` : "--";
    const mode = res.mode ? ` · ${res.mode}` : "";
    metaEl.textContent = `置信度 ${conf}${mode}`;
    if (overlaySub) overlaySub.textContent = res.translation;
    state.lastTranslation = res.translation;

    if (autoSpeak && state.ttsAuto) {
      cancelPendingSpeech();
      speakChinese(res.translation, { force: true });
    }
  }

  async function sendRecognizeHands(
    handsList,
    appendToCslr = true,
    handedness = null,
    modeOverride = null,
    sensitivityOverride = null
  ) {
    const cleanHands = (Array.isArray(handsList) ? handsList : []).map(normalizeLandmarks).filter(Boolean);
    if (cleanHands.length === 0) return null;
    try {
      const payload = {
        hands: cleanHands,
        handedness: handedness || (cleanHands.length === 2 ? ["左手", "右手"] : ["右手"]),
        session_id: state.sessionId,
        append_to_cslr: appendToCslr,
        recognition_mode: modeOverride || state.recognitionMode,
        sensitivity: sensitivityOverride || state.sensitivity,
      };
      if (cleanHands.length === 1) {
        payload.landmarks = cleanHands[0];
      }
      const data = await apiFetch("/api/recognize", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      applyRecognizeResponse(data);
      return data;
    } catch (err) {
      console.error("Recognize failed:", err);
      return null;
    }
  }

  async function triggerTranslate(saveHistory = true, fallbackGlosses = null) {
    cancelPendingSpeech();
    const glosses = state.glossSequence.length > 0 ? state.glossSequence : fallbackGlosses || [];
    if (glosses.length === 0) {
      showToast("当前手语词流为空，请先演示或触发手势");
      return;
    }
    try {
      const res = await apiFetch("/api/translate", {
        method: "POST",
        body: JSON.stringify({ glosses, save_history: saveHistory }),
      });
      renderTranslationResult(res, true);
      if (saveHistory) {
        loadHistory();
      }
    } catch (err) {
      showToast("翻译请求失败：" + err.message);
    }
  }

  // ---------------------------------------------------------------------------
  // Virtual Hand Simulator Playback (1-Hand & 2-Hand Signs + Demo Sentences)
  // ---------------------------------------------------------------------------
  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function playSingleSign(sign, appendToCslr = true, token = null) {
    if (!sign) return;
    if (state.webcamActive) {
      stopWebcam();
    }
    const myToken = token !== null ? token : ++state.playbackToken;
    state.mode = "sim";
    const isTwo = sign.hand_mode === "two" || (sign.hands_required && sign.hands_required === 2);
    const isFs = sign.hand_mode === "fingerspell" || sign.category === "汉语指拼";
    state.activeSignLabel = `${isFs ? "字母指拼" : isTwo ? "双手演示" : "单手演示"} · ${sign.gloss}`;
    $("#hud-active-sign").textContent = state.activeSignLabel;

    $$(".gesture-pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.gloss === sign.gloss);
    });

    const frames = getSignHandFrames(sign);
    const stepIndices = [1, 3, 5, 7, 9, 11].map((i) => Math.min(i, frames.length - 1));
    const modeOverride = isFs ? "fingerspell" : (isTwo ? "auto" : "single");

    for (let f = 0; f < frames.length; f++) {
      if (state.playbackToken !== myToken) return;
      state.targetHands = frames[f];
      if (stepIndices.includes(f)) {
        await sendRecognizeHands(
          frames[f],
          appendToCslr,
          frames[f].length === 2 ? ["左手", "右手"] : ["右手"],
          modeOverride,
          "sim"
        );
      } else {
        await sleep(55);
      }
    }

    if (state.playbackToken === myToken) {
      state.idleSign = sign;
      $("#hud-active-sign").textContent = `当前手势 · ${sign.gloss}`;
    }
  }

  async function playDemoSentence(demo) {
    if (!demo || !Array.isArray(demo.glosses)) return;
    cancelPendingSpeech();
    if (state.webcamActive) {
      stopWebcam();
    }

    const myToken = ++state.playbackToken;
    state.isPlayingDemo = true;
    state.playingDemoId = demo.id;
    $("#btn-stop-demo").classList.remove("hidden");
    highlightPlayingDemo(demo.id);

    try {
      const resetRes = await apiFetch("/api/cslr/reset", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId }),
      });
      renderGlossStream(resetRes.gloss_sequence || []);
    } catch (_) {
      renderGlossStream([]);
    }

    for (const gloss of demo.glosses) {
      if (state.playbackToken !== myToken) break;
      const sign = state.signMap.get(gloss);
      if (sign) {
        await playSingleSign(sign, true, myToken);
        await sleep(160);
      }
    }

    if (state.playbackToken === myToken) {
      await triggerTranslate(true, demo.glosses);
    }

    if (state.playbackToken === myToken) {
      stopDemoUI();
    }
  }

  function stopDemoPlayback() {
    state.playbackToken++;
    stopDemoUI();
  }

  function stopDemoUI() {
    state.isPlayingDemo = false;
    state.playingDemoId = null;
    $("#btn-stop-demo").classList.add("hidden");
    highlightPlayingDemo(null);
  }

  function highlightPlayingDemo(id) {
    $$(".demo-btn").forEach((btn) => {
      btn.classList.toggle("playing", id !== null && btn.dataset.demoId === String(id));
    });
  }

  // ---------------------------------------------------------------------------
  // Real Webcam + Dual-Hand MediaPipe Hands (maxNumHands = 2) + WebSocket Stream
  // ---------------------------------------------------------------------------
  function loadScriptWithTimeout(url, timeoutMs = 8000) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${url}"]`);
      if (existing) {
        resolve();
        return;
      }
      const script = document.createElement("script");
      script.src = url;
      script.async = true;
      const timer = setTimeout(() => {
        script.remove();
        reject(new Error("CDN 加载超时"));
      }, timeoutMs);
      script.onload = () => {
        clearTimeout(timer);
        resolve();
      };
      script.onerror = () => {
        clearTimeout(timer);
        script.remove();
        reject(new Error("CDN 脚本加载失败"));
      };
      document.head.appendChild(script);
    });
  }

  function connectStreamWebSocket() {
    try {
      if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
        return;
      }
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
      state.ws = ws;
      ws.onopen = () => {
        state.wsReady = true;
        state.wsInFlight = false;
      };
      ws.onmessage = (evt) => {
        state.wsInFlight = false;
        if (state.wsInFlightTimer) {
          clearTimeout(state.wsInFlightTimer);
          state.wsInFlightTimer = null;
        }
        try {
          applyRecognizeResponse(JSON.parse(evt.data));
        } catch (_) {}
      };
      ws.onclose = () => {
        state.wsReady = false;
        state.wsInFlight = false;
      };
      ws.onerror = () => {
        state.wsReady = false;
        state.wsInFlight = false;
      };
    } catch (_) {
      state.wsReady = false;
    }
  }

  async function startWebcam() {
    stopDemoPlayback();
    hideCameraNotice();

    const btn = $("#btn-webcam-toggle");
    const label = $("#btn-webcam-label");
    btn.disabled = true;
    label.textContent = "启动中…";

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      btn.disabled = false;
      label.textContent = "开启摄像头";
      showCameraNotice("当前浏览器环境不支持摄像头访问，已为您保留「虚拟手势仿真」模式。");
      return;
    }

    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
          audio: false,
        });
      } catch (firstErr) {
        if (firstErr && (firstErr.name === "OverconstrainedError" || firstErr.name === "NotFoundError")) {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } else {
          throw firstErr;
        }
      }
      state.webcamStream = stream;
      const video = $("#webcam-video");
      video.srcObject = stream;
      video.classList.add("is-live");
      video.classList.toggle("is-mirrored", state.mirrorWebcam);
      await video.play();

      // Wait until video metadata/dimensions are actually ready (prevents 0x0 MediaPipe crash)
      for (let wTry = 0; wTry < 30 && (!video.videoWidth || video.readyState < 2); wTry++) {
        await sleep(50);
      }

      // Load local vendored MediaPipe Hands FIRST (zero CDN dependency, 100% offline-ready!)
      let mpBase = "/static/vendor/mediapipe/hands";
      label.textContent = "加载手部模型…";
      if (!state.mpLoaded) {
        const sources = [
          "/static/vendor/mediapipe/hands",
          "https://cdn.jsdelivr.net/npm/@mediapipe/hands",
          "https://unpkg.com/@mediapipe/hands",
        ];
        for (const base of sources) {
          try {
            await loadScriptWithTimeout(`${base}/hands.js`, base.startsWith("/") ? 5000 : 7500);
            if (typeof window.Hands === "function") {
              state.mpLoaded = true;
              mpBase = base;
              break;
            }
          } catch (_) {
            state.mpLoaded = false;
          }
        }
      }

      if (!state.mpLoaded || typeof window.Hands !== "function") {
        stopWebcam();
        showCameraNotice("手部追踪模型加载失败，已平滑切回「虚拟手势仿真」模式，离线演示与识别完全可用。");
        return;
      }

      if (!state.mpHands) {
        const hands = new window.Hands({
          locateFile: (file) => `${mpBase}/${file}`,
        });
        hands.setOptions({
          maxNumHands: 2,
          modelComplexity: 1,
          minDetectionConfidence: 0.65,
          minTrackingConfidence: 0.65,
        });
        hands.onResults(onMediaPipeResults);
        if (typeof hands.initialize === "function") {
          await hands.initialize();
        }
        state.mpHands = hands;
      }

      state.webcamActive = true;
      state.mode = "webcam";
      $("#hud-mode-badge").classList.add("is-webcam");
      $("#hud-mode-text").textContent = "摄像头实时";
      $("#hud-active-sign").textContent = "本地模型已就绪 · 请伸出单手或双手";
      btn.classList.add("is-active");
      label.textContent = "关闭摄像头";
      btn.disabled = false;
      const enrollCamBtn = $("#btn-enroll-webcam-toggle");
      if (enrollCamBtn) {
        enrollCamBtn.textContent = "关闭摄像头";
        enrollCamBtn.classList.add("is-active");
      }
      updateEnrollCaptions();

      connectStreamWebSocket();
      runWebcamDetectionLoop();
    } catch (err) {
      stopWebcam();
      let reason = err && err.message ? err.message : "权限被拒绝或未检测到设备";
      if (err && err.name === "NotFoundError") {
        reason = "未检测到可用摄像头设备，请检查物理开关或外接连接";
      } else if (err && err.name === "NotAllowedError") {
        reason = "摄像头权限被拒绝，请在浏览器地址栏允许访问后重试";
      } else if (err && err.name === "NotReadableError") {
        reason = "摄像头正被其他软件占用";
      }
      showCameraNotice(`无法访问摄像头：${reason}。已保持「虚拟手势仿真」模式。`);
    }
  }

  async function runWebcamDetectionLoop() {
    const video = $("#webcam-video");
    let consecutiveErr = 0;
    while (state.webcamActive && state.mpHands) {
      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        try {
          await state.mpHands.send({ image: video });
          consecutiveErr = 0;
        } catch (err) {
          consecutiveErr++;
          if (consecutiveErr === 5) {
            console.error("MediaPipe send error:", err);
            showCameraNotice(`手部关键点检测异常：${err && err.message ? err.message : "请刷新页面后重试"}`);
          }
        }
      }
      await sleep(36);
    }
  }

  function toIsotropicLandmarks(pts, videoEl) {
    if (!pts || !videoEl || !videoEl.videoWidth || !videoEl.videoHeight) return pts;
    const aspect = videoEl.videoWidth / videoEl.videoHeight;
    if (!Number.isFinite(aspect) || aspect <= 0.1) return pts;
    // Correct XY aspect ratio without amplifying noisy monocular Z depth
    return pts.map(([x, y, z]) => [0.5 + (x - 0.5) * aspect, y, z]);
  }

  function smoothIsoHandsList(rawIsoHands, alpha = 0.62) {
    if (!Array.isArray(rawIsoHands) || rawIsoHands.length === 0) {
      state.smoothedIsoHands = [];
      return [];
    }
    if (!Array.isArray(state.smoothedIsoHands) || state.smoothedIsoHands.length !== rawIsoHands.length) {
      state.smoothedIsoHands = rawIsoHands.map((h) => h.map((p) => [...p]));
      return state.smoothedIsoHands;
    }
    state.smoothedIsoHands = rawIsoHands.map((h, hi) =>
      lerpLandmarks(state.smoothedIsoHands[hi], h, alpha)
    );
    return state.smoothedIsoHands;
  }

  function inferHandSide(rawLandmarks, mpHandedness, index, totalHands) {
    // Use visual screen-X ordering cleanly when two hands are present so Left=screen left, Right=screen right
    if (mpHandedness && mpHandedness.label) {
      const lbl = String(mpHandedness.label).toLowerCase();
      // In mirrored selfie mode MediaPipe Left/Right is flipped vs viewer's physical hand
      if (state.mirrorWebcam) {
        return lbl === "left" ? "right" : "left";
      }
      return lbl === "left" ? "left" : "right";
    }
    return totalHands === 2 ? (index === 0 ? "left" : "right") : "right";
  }

  function onMediaPipeResults(results) {
    if (!state.webcamActive) return;
    const rawList = Array.isArray(results.multiHandLandmarks) ? results.multiHandLandmarks : [];
    const handednessList = Array.isArray(results.multiHandedness) ? results.multiHandedness : [];
    const badge = $("#hud-mode-badge");

    if (rawList.length > 0) {
      const video = $("#webcam-video");
      const maxCount = state.recognitionMode === "single" ? 1 : 2;
      const sliced = rawList.slice(0, maxCount);

      // Build hand entries with consistent Left/Right assignment
      let entries = sliced
        .map((lmRaw, idx) => {
          const pts = normalizeLandmarks(lmRaw);
          if (!pts) return null;
          const side = inferHandSide(pts, handednessList[idx], idx, sliced.length);
          const screenX = state.mirrorWebcam ? 1 - pts[0][0] : pts[0][0];
          return {
            landmarks: pts,
            iso: toIsotropicLandmarks(pts, video),
            side,
            screenX,
            label: side === "left" ? "左手" : "右手",
          };
        })
        .filter(Boolean);

      // If 2 hands got identical handedness label from MediaPipe, disambiguate cleanly by screen X
      if (entries.length === 2) {
        entries.sort((a, b) => a.screenX - b.screenX);
        if (entries[0].side === entries[1].side) {
          entries[0].side = "left";
          entries[0].label = "左手";
          entries[1].side = "right";
          entries[1].label = "右手";
        }
      }

      state.latestWebcamHands = entries;
      const rawIso = entries.map((e) => e.iso);
      state.latestIsoHands = smoothIsoHandsList(rawIso, 0.45);
      state.latestHandLabels = entries.map((e) => e.label);
      state.hadHandsInFrame = true;

      if (badge) badge.classList.add("has-hands");
      $("#hud-hand-count").textContent = `${entries.length} 手`;

      const now = performance.now();
      if (now - state.lastRecognizeAt > 120) {
        const payload = {
          hands: state.latestIsoHands,
          handedness: state.latestHandLabels,
          session_id: state.sessionId,
          recognition_mode: state.recognitionMode,
          sensitivity: state.sensitivity,
        };
        if (state.latestIsoHands.length === 1) {
          payload.landmarks = state.latestIsoHands[0];
        }

        if (state.wsReady && state.ws && state.ws.readyState === WebSocket.OPEN) {
          if (!state.wsInFlight) {
            state.lastRecognizeAt = now;
            state.wsInFlight = true;
            if (state.wsInFlightTimer) clearTimeout(state.wsInFlightTimer);
            state.wsInFlightTimer = setTimeout(() => {
              state.wsInFlight = false;
            }, 650);
            state.ws.send(JSON.stringify(payload));
          }
        } else {
          if (!state.ws || state.ws.readyState === WebSocket.CLOSED) {
            connectStreamWebSocket();
          }
          if (!state.recognizeInFlight) {
            state.lastRecognizeAt = now;
            state.recognizeInFlight = true;
            sendRecognizeHands(
              state.latestIsoHands,
              true,
              state.latestHandLabels,
              null,
              state.sensitivity
            ).finally(() => {
              state.recognizeInFlight = false;
            });
          }
        }
      }
    } else {
      const justLeftFrame = state.hadHandsInFrame;
      state.hadHandsInFrame = false;
      state.latestWebcamHands = [];
      state.latestIsoHands = [];
      state.smoothedIsoHands = [];
      state.latestHandLabels = [];
      state.liveRecognized = null;
      state.livePerHand = [];

      if (badge) badge.classList.remove("has-hands");
      $("#hud-hand-count").textContent = "0 手";
      $("#hud-active-sign").textContent = "未检测到手部";
      updateHandSlotsUI([], "single");

      const fill = $("#hud-stability-fill");
      if (fill) {
        fill.style.width = "0%";
        fill.classList.remove("is-emitted", "is-transition");
      }

      const now = performance.now();
      if (
        state.wsReady &&
        state.ws &&
        state.ws.readyState === WebSocket.OPEN &&
        (justLeftFrame || now - state.lastNoHandSentAt > 350)
      ) {
        state.lastNoHandSentAt = now;
        try {
          state.ws.send(
            JSON.stringify({
              action: "no_hand",
              session_id: state.sessionId,
              sensitivity: state.sensitivity,
            })
          );
        } catch (_) {}
      }

      // Putting hands down expedites pending sentence broadcast promptly
      if (justLeftFrame) {
        expeditePendingSpeech(750);
      }

      const pill = $("#cslr-gate-pill");
      if (pill) {
        pill.className = "gate-status-pill";
        pill.textContent = state.pendingSpeakText ? "即将播报整句…" : "未检测到手部";
      }

      const dock = $("#stage-meaning-dock");
      if (dock) dock.classList.remove("is-recognized");
      $("#overlay-sign-gloss").textContent = "请伸出单手或双手";
      $("#overlay-sign-pinyin").textContent = "";
      $("#overlay-sign-conf").textContent = "--%";
      $("#overlay-sign-desc").textContent = "检测到 21/42 关键点后，稳定定格即可防误触录入单手及双手手语";
    }
  }

  function stopWebcam() {
    state.webcamActive = false;
    state.mode = "sim";
    state.wsInFlight = false;
    state.hadHandsInFrame = false;
    if (state.wsInFlightTimer) {
      clearTimeout(state.wsInFlightTimer);
      state.wsInFlightTimer = null;
    }
    cancelPendingSpeech();
    state.latestWebcamHands = [];
    state.latestIsoHands = [];
    state.smoothedIsoHands = [];
    state.latestHandLabels = [];
    const pill = $("#cslr-gate-pill");
    if (pill) {
      pill.className = "gate-status-pill";
      pill.textContent = "待机就绪";
    }

    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
    }
    const video = $("#webcam-video");
    if (video) {
      video.srcObject = null;
      video.classList.remove("is-live");
    }

    if (state.ws) {
      try { state.ws.close(); } catch (_) {}
      state.ws = null;
      state.wsReady = false;
    }

    const btn = $("#btn-webcam-toggle");
    btn.classList.remove("is-active");
    btn.disabled = false;
    $("#btn-webcam-label").textContent = "开启摄像头";
    const enrollCamBtn = $("#btn-enroll-webcam-toggle");
    if (enrollCamBtn) {
      enrollCamBtn.textContent = "开启摄像头";
      enrollCamBtn.classList.remove("is-active");
    }
    updateEnrollCaptions();
    $("#hud-mode-badge").classList.remove("is-webcam", "has-hands");
    $("#hud-mode-text").textContent = "虚拟仿真";
    $("#hud-active-sign").textContent = state.idleSign ? `当前手势 · ${state.idleSign.gloss}` : "虚拟手势待机";
  }

  // ---------------------------------------------------------------------------
  // Data Loading: Health, Lexicon, History, Metrics
  // ---------------------------------------------------------------------------
  async function loadHealth() {
    const dot = $("#health-dot");
    const text = $("#health-text");
    try {
      const h = await apiFetch("/api/health");
      dot.classList.remove("offline");
      dot.classList.add("online");
      const acc = typeof h.accuracy === "number" ? `${(h.accuracy * 100).toFixed(1)}%` : "--%";
      const dAcc = typeof h.dual_accuracy === "number" && h.dual_accuracy > 0 ? `/${(h.dual_accuracy * 100).toFixed(1)}%` : "";
      const devTag = h.compute && h.compute.device_type === "cuda" ? "GPU" : "CPU";
      const coreN = h.num_classes || 200;
      const fsN = h.fingerspell_classes || 26;
      text.textContent = `${devTag} · ${coreN}词+${fsN}字母 · ${acc}${dAcc}`;
    } catch (_) {
      dot.classList.remove("online");
      dot.classList.add("offline");
      text.textContent = "后端离线";
    }
  }

  async function loadLexicon() {
    try {
      const data = await apiFetch("/api/lexicon");
      state.signs = Array.isArray(data.signs) ? data.signs : [];
      state.demoSentences = Array.isArray(data.demo_sentences) ? data.demo_sentences : [];
      state.signMap.clear();
      state.signs.forEach((s) => state.signMap.set(s.gloss, s));

      renderDemoSentences();
      renderDeckFilters();
      renderQuickDeck();
      renderLexiconFilters();
      renderLexiconGrid();

      if (!state.idleSign && state.signs.length > 0) {
        state.idleSign = state.signs[0];
        const frames = getSignHandFrames(state.idleSign);
        state.currentHands = frames[0];
        $("#hud-active-sign").textContent = `待机演示 · ${state.idleSign.gloss}`;
        sendRecognizeHands(frames[0], false);
      }
    } catch (err) {
      showToast("词表加载失败：" + err.message);
    }
  }

  function renderDemoSentences() {
    const container = $("#demo-sentences-container");
    if (state.demoSentences.length === 0) {
      container.innerHTML = '<div class="skeleton-loader">暂无演示句</div>';
      return;
    }
    container.innerHTML = state.demoSentences
      .map(
        (d) => `
        <button class="demo-btn" type="button" data-demo-id="${escapeHtml(String(d.id))}">
          <span class="demo-btn-title">▶ ${escapeHtml(d.title)}</span>
          <span class="demo-btn-chain">${(d.glosses || []).map(escapeHtml).join(" → ")}</span>
        </button>
      `
      )
      .join("");
  }

  function getUniqueCategories() {
    const cats = new Set(["全部", "双手手势"]);
    state.signs.forEach((s) => {
      if (s.category) cats.add(s.category);
    });
    return Array.from(cats);
  }

  function filterSignsByCategory(signs, cat) {
    if (cat === "全部") return signs;
    if (cat === "双手手势") return signs.filter((s) => s.hand_mode === "two" || s.hands_required === 2);
    return signs.filter((s) => s.category === cat);
  }

  function renderDeckFilters() {
    const cats = getUniqueCategories();
    $("#deck-category-filters").innerHTML = cats
      .map(
        (c) =>
          `<button class="mini-pill ${c === state.deckCategory ? "active" : ""}" type="button" data-deck-cat="${escapeHtml(c)}">${escapeHtml(c)}</button>`
      )
      .join("");
  }

  function renderQuickDeck() {
    const q = (state.deckSearch || "").trim().toLowerCase();
    const filtered = filterSignsByCategory(state.signs, state.deckCategory).filter((s) => {
      if (!q) return true;
      const hay = `${s.gloss} ${s.pinyin || ""} ${s.category || ""}`.toLowerCase();
      return hay.includes(q);
    });
    const pill = $("#deck-count-pill");
    if (pill) pill.textContent = `${filtered.length} 词`;
    if (filtered.length === 0) {
      $("#quick-gesture-deck").innerHTML = '<div class="skeleton-loader">未找到匹配的手势词条</div>';
      return;
    }
    $("#quick-gesture-deck").innerHTML = filtered
      .map((s) => {
        const isTwo = s.hand_mode === "two" || s.hands_required === 2;
        const isFs = s.hand_mode === "fingerspell" || s.category === "汉语指拼";
        const badge = isFs
          ? '<span class="gp-fs-tag">拼</span>'
          : isTwo
            ? '<span class="gp-dual-tag">双</span>'
            : "";
        return `
          <button class="gesture-pill" type="button" data-gloss="${escapeHtml(s.gloss)}">
            ${badge}
            <span>${escapeHtml(s.gloss)}</span>
            <span class="gp-py">${escapeHtml(s.pinyin || "")}</span>
          </button>
        `;
      })
      .join("");
  }

  function renderLexiconFilters() {
    const cats = getUniqueCategories();
    $("#lexicon-category-pills").innerHTML = cats
      .map(
        (c) =>
          `<button class="filter-pill ${c === state.lexiconCategory ? "active" : ""}" type="button" data-lex-cat="${escapeHtml(c)}">${escapeHtml(c)}</button>`
      )
      .join("");
  }

  function renderLexiconGrid() {
    const q = state.lexiconSearch.trim().toLowerCase();
    const filtered = filterSignsByCategory(state.signs, state.lexiconCategory).filter((s) => {
      if (!q) return true;
      const hay = `${s.gloss} ${s.pinyin || ""} ${s.category || ""} ${s.handshape || ""} ${s.description || ""}`.toLowerCase();
      return hay.includes(q);
    });

    $("#lexicon-count-badge").textContent = `${filtered.length} 词`;
    const grid = $("#lexicon-grid");

    if (filtered.length === 0) {
      grid.innerHTML = '<div class="skeleton-loader">未找到匹配的手语词汇</div>';
      return;
    }

    grid.innerHTML = filtered
      .map((s, idx) => {
        const isTwo = s.hand_mode === "two" || s.hands_required === 2;
        const isFs = s.hand_mode === "fingerspell" || s.category === "汉语指拼";
        const isCustom = Boolean(s.is_custom || s.gesture_type === "custom");
        const modeTagCls = isFs ? "is-fs" : isTwo ? "is-dual" : "";
        const modeTagText = isFs ? "指拼" : isTwo ? "双手" : "单手";
        const delBtn = isCustom
          ? `<button class="btn-del-custom" type="button" data-del-id="${escapeHtml(s.id)}" data-del-gloss="${escapeHtml(s.gloss)}" title="删除该自定义手势">删除</button>`
          : "";
        return `
          <article class="sign-card" data-sign-gloss="${escapeHtml(s.gloss)}">
            <div class="sign-canvas-box">
              <canvas class="lex-mini-canvas" data-canvas-idx="${idx}" data-gloss="${escapeHtml(s.gloss)}"></canvas>
              <span class="sign-hand-tag ${modeTagCls}">${modeTagText}</span>
              <span class="sign-type-tag">${escapeHtml(s.gesture_type === "dynamic" ? "动态" : isCustom ? "自定义" : "静态")}</span>
            </div>
            <div class="sign-card-body">
              <div class="sign-head">
                <span class="sign-gloss">${escapeHtml(s.gloss)}</span>
                <span class="sign-pinyin">${escapeHtml(s.pinyin || "")}</span>
              </div>
              <p class="sign-desc">${escapeHtml(s.handshape || s.description || "标准中国手语手势")}</p>
              <div class="sign-foot">
                <span class="category-chip">${escapeHtml(s.category || "通用")}</span>
                <div class="sign-card-actions">
                  ${delBtn}
                  <button class="btn btn-subtle btn-sm btn-try-sign" type="button" data-try-gloss="${escapeHtml(s.gloss)}">
                    ▶ 试演
                  </button>
                </div>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    requestAnimationFrame(() => drawAllLexiconCanvases());
  }

  function drawAllLexiconCanvases() {
    $$(".lex-mini-canvas").forEach((canvas) => {
      const sign = state.signMap.get(canvas.dataset.gloss);
      if (!sign) return;
      const hands = getSignCanonicalHands(sign);
      drawHandsStage(canvas, hands, { mini: true });
    });
  }

  async function loadHistory() {
    try {
      const data = await apiFetch("/api/history");
      const items = Array.isArray(data.items) ? data.items : [];
      const list = $("#history-list");
      if (items.length === 0) {
        list.innerHTML = '<div class="history-empty">暂无历史翻译记录</div>';
        return;
      }
      list.innerHTML = items
        .map((item) => {
          const glossStr = Array.isArray(item.glosses) ? item.glosses.join(" → ") : String(item.glosses || "");
          const timeStr = formatTime(item.created_at);
          return `
            <div class="history-item">
              <div class="history-item-top">
                <span class="history-glosses">${escapeHtml(glossStr)}</span>
                <span class="history-time">${escapeHtml(timeStr)}</span>
              </div>
              <div class="history-translation">${escapeHtml(item.translation || "")}</div>
            </div>
          `;
        })
        .join("");
    } catch (_) {}
  }

  // ---------------------------------------------------------------------------
  // Tab 2: Custom Few-Shot Gesture Enrollment (Single & Dual Hand)
  // ---------------------------------------------------------------------------
  function renderEnrollPreview() {
    const canvas = $("#enroll-preview-canvas");
    if (!canvas) return;
    if (state.enrollMode === "webcam" && state.latestWebcamHands.length > 0) {
      const slice = state.enrollHandMode === "two" ? state.latestWebcamHands.slice(0, 2) : state.latestWebcamHands.slice(0, 1);
      drawHandsStage(canvas, slice, { mini: false });
      return;
    }
    if (state.enrollHandMode === "two") {
      const pair = synthesizeTwoHandsFromCurls(state.enrollCurls, state.enrollTilt, state.enrollSpacing);
      drawHandsStage(canvas, pair, { mini: false });
    } else {
      const single = synthesizeHandFromCurls(state.enrollCurls, state.enrollTilt);
      drawHandsStage(canvas, [single], { mini: false });
    }
  }

  function updateEnrollDots() {
    const dots = $$("#enroll-capture-dots .cap-dot");
    dots.forEach((d, i) => d.classList.toggle("filled", i < state.enrollSamples.length));
    $("#btn-enroll-capture").textContent = `采集当前帧 (${state.enrollSamples.length}/5)`;
  }

  function jitterHand(lm) {
    return lm.map(([x, y, z]) => [
      x + (Math.random() - 0.5) * 0.012,
      y + (Math.random() - 0.5) * 0.012,
      z + (Math.random() - 0.5) * 0.008,
    ]);
  }

  function updateEnrollCaptions() {
    const isTwo = state.enrollHandMode === "two";
    $("#slider-spacing-row").classList.toggle("hidden", !isTwo);
    if (state.enrollMode === "webcam") {
      $("#enroll-preview-caption").textContent = state.webcamActive
        ? `摄像头已就绪，请比出${isTwo ? "双手" : "单手"}手势并点击「采集当前帧」`
        : `请先在「实时翻译台」开启摄像头采集${isTwo ? "双手" : "单手"}样本，或切回滑块合成`;
      $("#enroll-webcam-desc").textContent = isTwo
        ? "双手录入模式：请在「实时翻译台」开启摄像头并确保双手同时入镜，连续采集 5 帧 42 关键点样本。"
        : "单手录入模式：请在「实时翻译台」开启摄像头并对准单手，连续采集 5 帧 21 关键点样本。";
    } else {
      $("#enroll-preview-caption").textContent = isTwo
        ? "拖动五指弯曲与双手间距滑块，实时合成 42 关键点双手手型"
        : "拖动五指弯曲与倾角滑块，实时合成 21 关键点单手手型";
    }
  }

  async function handleEnrollSubmit(evt) {
    evt.preventDefault();
    const gloss = $("#enroll-gloss").value.trim();
    const category = $("#enroll-category").value;
    const statusEl = $("#enroll-status-msg");
    const btn = $("#btn-enroll-submit");

    if (!gloss) {
      showToast("请输入自定义手语词汇名称");
      return;
    }

    const isTwo = state.enrollHandMode === "two";
    let bodyPayload;

    if (state.enrollMode === "webcam") {
      if (state.enrollSamples.length < 3) {
        showToast("摄像头模式请至少采集 3 帧样本（建议 5 帧）");
        return;
      }
      bodyPayload = isTwo
        ? { gloss, category, hand_mode: "two", hands_samples: state.enrollSamples }
        : { gloss, category, hand_mode: "single", landmarks_samples: state.enrollSamples };
    } else {
      if (isTwo) {
        const [hl, hr] = synthesizeTwoHandsFromCurls(state.enrollCurls, state.enrollTilt, state.enrollSpacing);
        const samples = Array.from({ length: 5 }, () => [jitterHand(hl), jitterHand(hr)]);
        bodyPayload = { gloss, category, hand_mode: "two", hands_samples: samples };
      } else {
        const base = synthesizeHandFromCurls(state.enrollCurls, state.enrollTilt);
        const samples = Array.from({ length: 5 }, () => jitterHand(base));
        bodyPayload = { gloss, category, hand_mode: "single", landmarks_samples: samples };
      }
    }

    btn.disabled = true;
    statusEl.textContent = "正在注册原型并更新词表…";

    try {
      const res = await apiFetch("/api/enroll", {
        method: "POST",
        body: JSON.stringify(bodyPayload),
      });
      statusEl.textContent = `✓ 已录入${isTwo ? "双手" : "单手"}词「${res.gloss || gloss}」，当前共 ${res.total_classes || state.signs.length + 1} 词`;
      showToast(`自定义${isTwo ? "双手" : "单手"}手势「${gloss}」录入成功！`);
      $("#enroll-gloss").value = "";
      state.enrollSamples = [];
      updateEnrollDots();
      await Promise.all([loadLexicon(), loadHealth()]);
    } catch (err) {
      statusEl.textContent = "录入失败：" + err.message;
      showToast("录入失败：" + err.message);
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Tab 3: Metrics & Minimalist HiDPI Canvas Charts (Single + Dual Models)
  // ---------------------------------------------------------------------------
  async function loadMetrics() {
    try {
      const m = await apiFetch("/api/metrics");
      state.metrics = m;
      renderMetricsKPIs(m);
      if (state.activeTab === "analytics") {
        requestAnimationFrame(() => {
          drawTrainingChart();
          drawConfusionMatrix();
        });
      }
    } catch (err) {
      showToast("评测指标加载失败：" + err.message);
    }
  }

  function getActiveChartMetrics() {
    const m = state.metrics;
    if (!m) return null;
    if (state.chartModel === "dual" && m.dual_hand) {
      return m.dual_hand;
    }
    if (state.chartModel === "fingerspell" && m.fingerspell) {
      return m.fingerspell;
    }
    return m;
  }

  function renderTopConfusions() {
    const container = $("#top-confusions-list");
    const pill = $("#diag-branch-pill");
    if (!container) return;
    const m = getActiveChartMetrics();
    const branchNames = { single: "单手分支 (66类)", dual: "双手分支 (135类)", fingerspell: "汉语指拼分支 (26字母)" };
    if (pill) pill.textContent = branchNames[state.chartModel] || "单手分支";

    const items = m && Array.isArray(m.top_confusions) ? m.top_confusions : [];
    if (items.length === 0) {
      container.innerHTML = '<div class="confusion-clean">当前分支验证集零混淆（100% 分类精准）！</div>';
      return;
    }
    container.innerHTML = items
      .map(
        (it) => `
          <div class="confusion-item">
            <span class="confusion-pair">
              <span>${escapeHtml(it.true_gloss)}</span>
              <span class="confusion-arrow">→ 误判为</span>
              <span>${escapeHtml(it.pred_gloss)}</span>
            </span>
            <span class="confusion-count">${it.count} 次</span>
          </div>
        `
      )
      .join("");
  }

  function renderMetricsKPIs(m) {
    if (!m) return;
    const dm = m.dual_hand || {};
    const fm = m.fingerspell || {};
    const comp = m.compute || {};
    $("#kpi-accuracy").textContent = typeof m.accuracy === "number" ? `${(m.accuracy * 100).toFixed(2)}%` : "--%";
    const dAccStr = typeof dm.accuracy === "number" ? `双手 ${(dm.accuracy * 100).toFixed(2)}%` : "双手 --%";
    const fAccStr = typeof fm.accuracy === "number" ? ` · 指拼 ${(fm.accuracy * 100).toFixed(2)}%` : "";
    $("#kpi-dual-accuracy").textContent = `${dAccStr}${fAccStr}`;

    $("#kpi-f1").textContent = typeof m.macro_f1 === "number" ? `${(m.macro_f1 * 100).toFixed(2)}%` : "--%";
    const dF1Str = typeof dm.macro_f1 === "number" ? `双手 ${(dm.macro_f1 * 100).toFixed(2)}%` : "双手 --%";
    const fF1Str = typeof fm.macro_f1 === "number" ? ` · 指拼 ${(fm.macro_f1 * 100).toFixed(2)}%` : "";
    $("#kpi-dual-f1").textContent = `${dF1Str}${fF1Str}`;

    $("#kpi-latency").textContent = typeof m.avg_latency_ms === "number" ? `${m.avg_latency_ms.toFixed(2)} ms` : "-- ms";
    $("#kpi-dual-latency").textContent = typeof dm.avg_latency_ms === "number"
      ? `双手 ${dm.avg_latency_ms.toFixed(2)} ms · 训练 ${m.train_duration_s || "--"}s`
      : "双手推理 -- ms";

    const singleN = m.num_classes || 66;
    const dualN = m.num_dual_classes || (dm.num_sign_classes || 134);
    const fsN = m.num_fingerspell_classes || (fm.num_classes || 26);
    const dualOutN = dm.num_total_outputs || dualN + 1;
    $("#kpi-classes").textContent = `${singleN + dualN} 词 + ${fsN} 字母`;
    $("#kpi-arch-detail").textContent = `单手 ${singleN} + 双手 ${dualN} + 指拼 ${fsN} · 三分支 PyTorch`;

    const gpuBadge = $("#gpu-device-badge");
    if (gpuBadge) {
      if (comp.device_type === "cuda") {
        gpuBadge.classList.add("is-cuda");
        gpuBadge.textContent = `CUDA · ${comp.device_name || "GPU"} (${comp.peak_vram_mb || 0} MB)`;
      } else {
        gpuBadge.classList.remove("is-cuda");
        gpuBadge.textContent = comp.device_name || "CPU 推理模式";
      }
    }

    const btnSingle = $("#btn-chart-single");
    const btnDual = $("#btn-chart-dual");
    const btnFs = $("#btn-chart-fs");
    if (btnSingle) btnSingle.textContent = `单手 (${singleN}类)`;
    if (btnDual) btnDual.textContent = `双手 (${dualOutN}类)`;
    if (btnFs) btnFs.textContent = `指拼 (${fsN}类)`;
    renderTopConfusions();
  }

  function drawTrainingChart() {
    const canvas = $("#chart-training");
    const m = getActiveChartMetrics();
    if (!canvas || !m || !m.train_history) return;

    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const hist = m.train_history;
    const epochs = hist.epochs || [];
    const losses = hist.train_loss || [];
    const accs = hist.val_acc || [];
    if (epochs.length === 0) return;

    ctx.clearRect(0, 0, w, h);

    const pad = { top: 24, right: 48, bottom: 36, left: 48 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;

    const maxLoss = Math.max(0.5, ...losses) * 1.1;
    const minAcc = Math.max(0, Math.min(...accs, 0.5) - 0.05);
    const maxAcc = 1.0;

    ctx.strokeStyle = "#ECEEF2";
    ctx.lineWidth = 1;
    ctx.font = '11px "JetBrains Mono", monospace';

    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + cw, y);
      ctx.stroke();

      const lossVal = maxLoss * (1 - i / 4);
      ctx.fillStyle = "#8B92A2";
      ctx.textAlign = "right";
      ctx.fillText(lossVal.toFixed(2), pad.left - 8, y + 4);

      const accVal = minAcc + (maxAcc - minAcc) * (1 - i / 4);
      ctx.fillStyle = "#181A20";
      ctx.textAlign = "left";
      ctx.fillText(`${Math.round(accVal * 100)}%`, pad.left + cw + 8, y + 4);
    }

    const step = Math.max(1, Math.ceil(epochs.length / 6));
    ctx.fillStyle = "#8B92A2";
    ctx.textAlign = "center";
    for (let i = 0; i < epochs.length; i += step) {
      const x = pad.left + (i / Math.max(1, epochs.length - 1)) * cw;
      ctx.fillText(`E${epochs[i]}`, x, h - 12);
    }

    const xOf = (i) => pad.left + (i / Math.max(1, epochs.length - 1)) * cw;
    const yLoss = (v) => pad.top + ch * (1 - v / maxLoss);
    const yAcc = (v) => pad.top + ch * (1 - (v - minAcc) / Math.max(0.01, maxAcc - minAcc));

    // Minimalist subtle area fill under Val Accuracy
    const accGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ch);
    accGrad.addColorStop(0, "rgba(24, 26, 32, 0.08)");
    accGrad.addColorStop(1, "rgba(24, 26, 32, 0.0)");
    ctx.beginPath();
    accs.forEach((v, i) => {
      const x = xOf(i), y = yAcc(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(xOf(accs.length - 1), pad.top + ch);
    ctx.lineTo(xOf(0), pad.top + ch);
    ctx.closePath();
    ctx.fillStyle = accGrad;
    ctx.fill();

    // Loss curve (Cool Slate)
    ctx.beginPath();
    losses.forEach((v, i) => {
      const x = xOf(i), y = yLoss(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#94A3B8";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Val Acc curve (Matte Ink Black)
    ctx.beginPath();
    accs.forEach((v, i) => {
      const x = xOf(i), y = yAcc(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#181A20";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Hover crosshair
    if (state.trainHoverIdx !== null && state.trainHoverIdx >= 0 && state.trainHoverIdx < epochs.length) {
      const idx = state.trainHoverIdx;
      const hx = xOf(idx);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(17, 19, 24, 0.22)";
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + ch);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(hx, yLoss(losses[idx]), 4, 0, Math.PI * 2);
      ctx.fillStyle = "#94A3B8";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(hx, yAcc(accs[idx]), 4, 0, Math.PI * 2);
      ctx.fillStyle = "#181A20";
      ctx.fill();
    }
  }

  function drawConfusionMatrix() {
    const canvas = $("#chart-confusion");
    const m = getActiveChartMetrics();
    if (!canvas || !m || !Array.isArray(m.confusion_matrix)) return;

    const cm = m.confusion_matrix;
    const classes = m.classes || cm.map((_, i) => `C${i + 1}`);
    const n = cm.length;
    if (n === 0) return;

    $("#cm-summary-pill").textContent = `${n} × ${n}`;

    const { ctx, w, h } = setupHiDPICanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padLeft = 64;
    const padTop = 18;
    const padRight = 16;
    const padBottom = 60;
    const size = Math.min(w - padLeft - padRight, h - padTop - padBottom);
    const cell = size / n;
    const startX = padLeft + (w - padLeft - padRight - size) / 2;
    const startY = padTop;

    let maxVal = 1;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (cm[r][c] > maxVal) maxVal = cm[r][c];
      }
    }

    canvas._cmGeom = { startX, startY, cell, n, classes, cm };

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const val = cm[r][c] || 0;
        const ratio = val / maxVal;
        const x = startX + c * cell;
        const y = startY + r * cell;

        if (val === 0) {
          ctx.fillStyle = "#F6F7F9";
        } else if (r === c) {
          // Crisp charcoal ramp for diagonal correct predictions
          const alpha = 0.22 + ratio * 0.76;
          ctx.fillStyle = `rgba(24, 26, 32, ${alpha.toFixed(2)})`;
        } else {
          // Muted slate-blue highlight for off-diagonal confusions
          const alpha = 0.25 + ratio * 0.72;
          ctx.fillStyle = `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
        }

        ctx.fillRect(x + 0.8, y + 0.8, Math.max(1, cell - 1.6), Math.max(1, cell - 1.6));
      }
    }

    if (state.cmHoverCell) {
      const { r, c } = state.cmHoverCell;
      ctx.strokeStyle = "#2563EB";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(startX + c * cell, startY + r * cell, cell, cell);
    }

    ctx.fillStyle = "#525866";
    const labelStride = n > 48 ? 3 : n > 28 ? 2 : 1;
    ctx.font = `${Math.max(8, Math.min(10.5, cell * labelStride * 0.58))}px "Noto Sans SC", sans-serif`;

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let r = 0; r < n; r += labelStride) {
      const label = classes[r].length > 3 ? classes[r].slice(0, 3) : classes[r];
      ctx.fillText(label, startX - 6, startY + r * cell + cell / 2);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let c = 0; c < n; c += labelStride) {
      const label = classes[c].length > 3 ? classes[c].slice(0, 3) : classes[c];
      ctx.save();
      ctx.translate(startX + c * cell + cell / 2, startY + size + 7);
      ctx.rotate(-Math.PI / 3);
      ctx.fillText(label, 0, 0);
      ctx.restore();
    }
  }

  function bindChartInteractions() {
    const trainCanvas = $("#chart-training");
    const trainTip = $("#tooltip-training");
    trainCanvas.addEventListener("mousemove", (e) => {
      const m = getActiveChartMetrics();
      if (!m || !m.train_history || !m.train_history.epochs) return;
      const rect = trainCanvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const padLeft = 48, padRight = 48;
      const cw = rect.width - padLeft - padRight;
      const epochs = m.train_history.epochs;
      const ratio = (x - padLeft) / Math.max(1, cw);
      if (ratio < 0 || ratio > 1) {
        state.trainHoverIdx = null;
        trainTip.classList.add("hidden");
        drawTrainingChart();
        return;
      }
      const idx = Math.round(ratio * (epochs.length - 1));
      state.trainHoverIdx = idx;
      drawTrainingChart();

      const loss = m.train_history.train_loss[idx];
      const acc = m.train_history.val_acc[idx];
      trainTip.textContent = `Epoch ${epochs[idx]} · Loss ${Number(loss).toFixed(3)} · Acc ${(Number(acc) * 100).toFixed(1)}%`;
      trainTip.style.left = `${x}px`;
      trainTip.style.top = `${Math.max(46, e.clientY - rect.top)}px`;
      trainTip.classList.remove("hidden");
    });

    trainCanvas.addEventListener("mouseleave", () => {
      state.trainHoverIdx = null;
      trainTip.classList.add("hidden");
      drawTrainingChart();
    });

    const cmCanvas = $("#chart-confusion");
    const cmTip = $("#tooltip-confusion");
    cmCanvas.addEventListener("mousemove", (e) => {
      const g = cmCanvas._cmGeom;
      if (!g) return;
      const rect = cmCanvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const c = Math.floor((x - g.startX) / g.cell);
      const r = Math.floor((y - g.startY) / g.cell);
      if (r >= 0 && r < g.n && c >= 0 && c < g.n) {
        state.cmHoverCell = { r, c };
        drawConfusionMatrix();
        cmTip.textContent = `真实: ${g.classes[r]} · 预测: ${g.classes[c]} · 样本: ${g.cm[r][c]}`;
        cmTip.style.left = `${x}px`;
        cmTip.style.top = `${Math.max(44, y)}px`;
        cmTip.classList.remove("hidden");
      } else {
        state.cmHoverCell = null;
        cmTip.classList.add("hidden");
        drawConfusionMatrix();
      }
    });

    cmCanvas.addEventListener("mouseleave", () => {
      state.cmHoverCell = null;
      cmTip.classList.add("hidden");
      drawConfusionMatrix();
    });
  }

  // ---------------------------------------------------------------------------
  // Tab Switching & Global Event Bindings
  // ---------------------------------------------------------------------------
  function switchTab(tabName) {
    state.activeTab = tabName;
    $$(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "lexicon") {
      requestAnimationFrame(() => drawAllLexiconCanvases());
    } else if (tabName === "analytics") {
      if (!state.metrics) {
        loadMetrics();
      } else {
        requestAnimationFrame(() => {
          drawTrainingChart();
          drawConfusionMatrix();
          renderTopConfusions();
        });
      }
    }
  }

  function bindEvents() {
    // Top tabs
    $$(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // TTS auto toggle
    $("#tts-auto-toggle").addEventListener("click", () => {
      state.ttsAuto = !state.ttsAuto;
      const btn = $("#tts-auto-toggle");
      btn.classList.toggle("active", state.ttsAuto);
      btn.setAttribute("aria-pressed", String(state.ttsAuto));
      $("#tts-label").textContent = state.ttsAuto ? "自动朗读" : "已静音";
      if (!state.ttsAuto) {
        cancelPendingSpeech();
        if ("speechSynthesis" in window) {
          try { window.speechSynthesis.cancel(); } catch (_) {}
        }
      }
    });

    // Trigger sensitivity segmented control (严谨 / 标准 / 灵敏)
    const sensGroup = $("#sensitivity-mode-group");
    if (sensGroup) {
      sensGroup.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-item");
        if (!btn) return;
        state.sensitivity = btn.dataset.sensitivity || "standard";
        $$("#sensitivity-mode-group .seg-item").forEach((el) => {
          el.classList.toggle("active", el === btn);
        });
        const names = {
          strict: "严谨防误触（识别率 ≥ 78%，定格 0.85s）",
          standard: "标准防误触（识别率 ≥ 70%，定格 0.7s，推荐默认）",
          sensitive: "灵敏响应（识别率 ≥ 58%，定格 0.4s）",
        };
        showToast(`触发灵敏度已切换为：${names[state.sensitivity] || state.sensitivity}`);
      });
    }

    // TTS delivery mode segmented control (成句播报 / 逐词播报)
    const ttsModeGroup = $("#tts-mode-group");
    if (ttsModeGroup) {
      ttsModeGroup.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-item");
        if (!btn) return;
        state.ttsMode = btn.dataset.ttsMode || "sentence";
        $$("#tts-mode-group .seg-item").forEach((el) => {
          el.classList.toggle("active", el === btn);
        });
        cancelPendingSpeech();
        showToast(
          state.ttsMode === "sentence"
            ? "已切换为「成句播报」：停顿或放下手后统一朗读完整句"
            : "已切换为「逐词播报」：每稳定入词后仅朗读新词"
        );
      });
    }

    // Recognition mode segmented control (智能双模 / 双手优先 / 仅单手)
    $("#recog-mode-group").addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-item");
      if (!btn) return;
      state.recognitionMode = btn.dataset.recogMode || "auto";
      $$("#recog-mode-group .seg-item").forEach((el) => {
        el.classList.toggle("active", el === btn);
      });
      const modeNames = {
        auto: "智能双模（自动单/双手）",
        two_hands: "双手优先模式",
        single: "仅单手模式",
        fingerspell: "汉语字母指拼模式（A-Z）",
      };
      showToast(`已切换至${modeNames[state.recognitionMode] || state.recognitionMode}`);
    });

    // Mirror toggle
    $("#btn-mirror-toggle").addEventListener("click", () => {
      state.mirrorWebcam = !state.mirrorWebcam;
      const btn = $("#btn-mirror-toggle");
      btn.classList.toggle("active-toggle", state.mirrorWebcam);
      btn.setAttribute("aria-pressed", String(state.mirrorWebcam));
      const video = $("#webcam-video");
      if (video) video.classList.toggle("is-mirrored", state.mirrorWebcam);
      showToast(state.mirrorWebcam ? "已开启画面镜像" : "已关闭画面镜像");
    });

    // Webcam & Simulation controls
    $("#btn-webcam-toggle").addEventListener("click", () => {
      if (state.webcamActive) stopWebcam();
      else startWebcam();
    });

    $("#btn-sim-mode").addEventListener("click", () => {
      stopWebcam();
      hideCameraNotice();
      showToast("已切换至虚拟手势仿真模式");
    });

    $("#camera-notice-close").addEventListener("click", hideCameraNotice);
    $("#btn-stop-demo").addEventListener("click", stopDemoPlayback);

    // Bidirectional Chinese Text / Voice -> 3D Sign Animation
    async function runTextToSign(rawText) {
      const text = (rawText || "").trim();
      if (!text) {
        showToast("请先输入中文语句或使用语音输入");
        return;
      }
      if (state.webcamActive) {
        stopWebcam();
      }

      const playBtn = $("#btn-t2s-play");
      if (playBtn) playBtn.disabled = true;

      try {
        const res = await apiFetch("/api/text-to-sign", {
          method: "POST",
          body: JSON.stringify({ text }),
        });
        const items = Array.isArray(res.matched_items) ? res.matched_items : [];
        const outputBox = $("#t2s-output");
        const trackEl = $("#t2s-gloss-track");
        const noteEl = $("#t2s-note");

        if (outputBox) outputBox.classList.remove("hidden");
        if (noteEl) noteEl.textContent = res.csl_notes || "";

        if (items.length === 0) {
          if (trackEl) trackEl.innerHTML = '<span class="t2s-note">未匹配到可演示的手语词汇，请尝试常用词或英文字母指拼。</span>';
          showToast("未匹配到可演示的手语词");
          return;
        }

        if (trackEl) {
          trackEl.innerHTML = items
            .map((it, idx) => {
              const tag =
                it.hand_mode === "fingerspell"
                  ? '<span class="gp-fs-tag">拼</span>'
                  : it.hand_mode === "two"
                    ? '<span class="gp-dual-tag">双</span>'
                    : "";
              const arrow = idx < items.length - 1 ? '<span class="gloss-arrow">→</span>' : "";
              return `<span class="t2s-chip" data-t2s-idx="${idx}">${tag}<span>${escapeHtml(it.gloss)}</span></span>${arrow}`;
            })
            .join("");
        }

        const myToken = ++state.playbackToken;
        state.isPlayingDemo = true;
        state.mode = "sim";
        $("#btn-stop-demo").classList.remove("hidden");

        const overlaySub = $("#overlay-live-subtitle");
        if (overlaySub) overlaySub.textContent = `反向手语演示：${text}`;

        const frameDelay = Math.round(52 / (state.t2sSpeed || 1.0));
        const gapDelay = Math.round(210 / (state.t2sSpeed || 1.0));

        for (let idx = 0; idx < items.length; idx++) {
          if (state.playbackToken !== myToken) break;
          const item = items[idx];
          const sign = state.signMap.get(item.gloss);

          $$("#t2s-gloss-track .t2s-chip").forEach((el) => {
            const ci = Number(el.dataset.t2sIdx);
            el.classList.toggle("is-playing", ci === idx);
            el.classList.toggle("is-done", ci < idx);
          });

          if (!sign) continue;

          const isTwo = sign.hand_mode === "two" || sign.hands_required === 2;
          const isFs = sign.hand_mode === "fingerspell" || sign.category === "汉语指拼";
          $("#hud-active-sign").textContent = `双向演示 (${idx + 1}/${items.length}) · ${sign.gloss}`;
          $("#overlay-sign-gloss").textContent = sign.gloss;
          $("#overlay-sign-pinyin").textContent = sign.pinyin || "";
          $("#overlay-sign-conf").textContent = isFs ? "指拼" : isTwo ? "双手" : "单手";
          $("#overlay-sign-desc").textContent = sign.handshape || sign.description || "";
          const dock = $("#stage-meaning-dock");
          if (dock) dock.classList.add("is-recognized");

          state.liveHandMode = isFs ? "fingerspell" : isTwo ? "two_hands" : "single";
          state.liveRecognized = { gloss: sign.gloss, confidence: 1.0, category: sign.category || "" };

          const frames = getSignHandFrames(sign);
          for (let f = 0; f < frames.length; f++) {
            if (state.playbackToken !== myToken) break;
            state.targetHands = frames[f];
            await sleep(frameDelay);
          }
          if (state.playbackToken === myToken) {
            state.idleSign = sign;
            await sleep(gapDelay);
          }
        }

        if (state.playbackToken === myToken) {
          $$("#t2s-gloss-track .t2s-chip").forEach((el) => {
            el.classList.remove("is-playing");
            el.classList.add("is-done");
          });
          stopDemoUI();
        }
      } catch (err) {
        showToast("反向手语转换失败：" + err.message);
      } finally {
        if (playBtn) playBtn.disabled = false;
      }
    }

    const t2sForm = $("#t2s-form");
    if (t2sForm) {
      t2sForm.addEventListener("submit", (e) => {
        e.preventDefault();
        runTextToSign($("#t2s-input").value);
      });
    }

    const t2sSpeedGroup = $("#t2s-speed-group");
    if (t2sSpeedGroup) {
      t2sSpeedGroup.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-item");
        if (!btn) return;
        state.t2sSpeed = Number(btn.dataset.t2sSpeed) || 1.0;
        $$("#t2s-speed-group .seg-item").forEach((el) => el.classList.toggle("active", el === btn));
      });
    }

    const t2sExamples = $("#t2s-quick-examples");
    if (t2sExamples) {
      t2sExamples.addEventListener("click", (e) => {
        const btn = e.target.closest(".mini-pill");
        if (!btn) return;
        const sample = btn.dataset.t2sSample || "";
        const inp = $("#t2s-input");
        if (inp) inp.value = sample;
        runTextToSign(sample);
      });
    }

    const t2sVoiceBtn = $("#btn-t2s-voice");
    if (t2sVoiceBtn) {
      t2sVoiceBtn.addEventListener("click", () => {
        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRec) {
          showToast("当前浏览器不支持语音识别，请直接输入中文文本（推荐使用 Chrome / Edge）");
          return;
        }
        if (state.t2sListening && state.t2sRecognition) {
          state.t2sRecognition.stop();
          return;
        }
        try {
          const rec = new SpeechRec();
          rec.lang = "zh-CN";
          rec.interimResults = false;
          rec.maxAlternatives = 1;
          state.t2sRecognition = rec;
          state.t2sListening = true;
          t2sVoiceBtn.classList.add("is-listening");
          t2sVoiceBtn.textContent = "聆听中…";

          rec.onresult = (event) => {
            const transcript = event.results && event.results[0] && event.results[0][0] ? event.results[0][0].transcript : "";
            if (transcript) {
              $("#t2s-input").value = transcript;
              showToast(`语音识别：${transcript}`);
              runTextToSign(transcript);
            }
          };
          rec.onerror = (ev) => {
            showToast(`语音识别未完成：${ev && ev.error ? ev.error : "请检查麦克风权限"}`);
          };
          rec.onend = () => {
            state.t2sListening = false;
            t2sVoiceBtn.classList.remove("is-listening");
            t2sVoiceBtn.textContent = "🎤 语音";
          };
          rec.start();
        } catch (err) {
          state.t2sListening = false;
          t2sVoiceBtn.classList.remove("is-listening");
          t2sVoiceBtn.textContent = "🎤 语音";
          showToast("无法启动语音输入：" + err.message);
        }
      });
    }

    // Demo sentences delegation
    $("#demo-sentences-container").addEventListener("click", (e) => {
      const btn = e.target.closest(".demo-btn");
      if (!btn) return;
      const demo = state.demoSentences.find((d) => String(d.id) === btn.dataset.demoId);
      if (demo) playDemoSentence(demo);
    });

    // Deck search & category filter delegation
    const deckSearchEl = $("#deck-search");
    if (deckSearchEl) {
      deckSearchEl.addEventListener("input", (e) => {
        state.deckSearch = e.target.value;
        renderQuickDeck();
      });
    }

    $("#deck-category-filters").addEventListener("click", (e) => {
      const btn = e.target.closest(".mini-pill");
      if (!btn) return;
      state.deckCategory = btn.dataset.deckCat;
      renderDeckFilters();
      renderQuickDeck();
    });

    // Quick gesture deck delegation
    $("#quick-gesture-deck").addEventListener("click", (e) => {
      const btn = e.target.closest(".gesture-pill");
      if (!btn) return;
      const sign = state.signMap.get(btn.dataset.gloss);
      if (sign) playSingleSign(sign, true);
    });

    // CSLR token removal
    $("#cslr-gloss-stream").addEventListener("click", async (e) => {
      const btn = e.target.closest(".gloss-remove");
      if (!btn) return;
      const idx = Number(btn.dataset.removeIdx);
      cancelPendingSpeech();
      try {
        const res = await apiFetch("/api/cslr/remove", {
          method: "POST",
          body: JSON.stringify({ session_id: state.sessionId, index: idx }),
        });
        renderGlossStream(res.gloss_sequence || []);
        renderTranslationResult(res.slt || null, false);
      } catch (err) {
        showToast("移除词元失败：" + err.message);
      }
    });

    // CSLR Undo, Reset & Immediate Translate
    const undoBtn = $("#btn-cslr-undo");
    if (undoBtn) {
      undoBtn.addEventListener("click", async () => {
        cancelPendingSpeech();
        try {
          const res = await apiFetch("/api/cslr/undo", {
            method: "POST",
            body: JSON.stringify({ session_id: state.sessionId }),
          });
          renderGlossStream(res.gloss_sequence || []);
          renderTranslationResult(res.slt || null, false);
          showToast("已撤销上一个词元");
        } catch (err) {
          showToast("撤销失败：" + err.message);
        }
      });
    }

    $("#btn-cslr-reset").addEventListener("click", async () => {
      cancelPendingSpeech();
      try {
        const res = await apiFetch("/api/cslr/reset", {
          method: "POST",
          body: JSON.stringify({ session_id: state.sessionId }),
        });
        renderGlossStream(res.gloss_sequence || []);
        renderTranslationResult(null, false);
        showToast("已清空当前手语词流");
      } catch (err) {
        showToast("清空失败：" + err.message);
      }
    });

    $("#btn-slt-translate").addEventListener("click", () => triggerTranslate(true));

    // SLT Speak & Copy
    $("#btn-slt-speak").addEventListener("click", () => {
      if (!state.lastTranslation) {
        showToast("暂无可播报的翻译文本");
        return;
      }
      cancelPendingSpeech();
      speakChinese(state.lastTranslation, { force: true });
    });

    $("#btn-slt-copy").addEventListener("click", async () => {
      if (!state.lastTranslation) {
        showToast("暂无可复制的翻译文本");
        return;
      }
      try {
        await navigator.clipboard.writeText(state.lastTranslation);
        showToast("已复制翻译结果到剪贴板");
      } catch (_) {
        showToast("复制失败，请手动选择文本");
      }
    });

    // Export & Clear History
    const exportBtn = $("#btn-export-history");
    if (exportBtn) {
      exportBtn.addEventListener("click", async () => {
        try {
          const payload = await apiFetch("/api/history/export");
          const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `signbridge_history_${Date.now()}.json`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
          showToast(`已导出 ${payload.count || 0} 条翻译历史`);
        } catch (err) {
          showToast("导出历史失败：" + err.message);
        }
      });
    }

    $("#btn-clear-history").addEventListener("click", async () => {
      try {
        await apiFetch("/api/history", { method: "DELETE" });
        loadHistory();
        showToast("已清空历史翻译记录");
      } catch (err) {
        showToast("清空记录失败：" + err.message);
      }
    });

    // Lexicon category pills & search
    $("#lexicon-category-pills").addEventListener("click", (e) => {
      const btn = e.target.closest(".filter-pill");
      if (!btn) return;
      state.lexiconCategory = btn.dataset.lexCat;
      renderLexiconFilters();
      renderLexiconGrid();
    });

    $("#lexicon-search").addEventListener("input", (e) => {
      state.lexiconSearch = e.target.value;
      renderLexiconGrid();
    });

    // Lexicon card "Try on Live Stage" & "Delete Custom Sign"
    $("#lexicon-grid").addEventListener("click", async (e) => {
      const delBtn = e.target.closest(".btn-del-custom");
      if (delBtn) {
        const signId = delBtn.dataset.delId;
        const gloss = delBtn.dataset.delGloss || signId;
        try {
          await apiFetch(`/api/custom-signs/${encodeURIComponent(signId)}`, { method: "DELETE" });
          showToast(`已删除自定义手势「${gloss}」`);
          await Promise.all([loadLexicon(), loadHealth()]);
        } catch (err) {
          showToast("删除失败：" + err.message);
        }
        return;
      }
      const btn = e.target.closest(".btn-try-sign");
      if (!btn) return;
      const sign = state.signMap.get(btn.dataset.tryGloss);
      if (!sign) return;
      switchTab("live");
      setTimeout(() => playSingleSign(sign, true), 120);
    });

    // In-page webcam toggle inside Tab 2 enrollment panel
    const enrollCamBtn = $("#btn-enroll-webcam-toggle");
    if (enrollCamBtn) {
      enrollCamBtn.addEventListener("click", () => {
        if (state.webcamActive) stopWebcam();
        else startWebcam();
      });
    }

    // Enrollment hand mode (Single vs Two-Hand)
    $("#enroll-hand-single").addEventListener("click", () => {
      state.enrollHandMode = "single";
      state.enrollSamples = [];
      $("#enroll-hand-single").classList.add("active");
      $("#enroll-hand-two").classList.remove("active");
      updateEnrollDots();
      updateEnrollCaptions();
    });

    $("#enroll-hand-two").addEventListener("click", () => {
      state.enrollHandMode = "two";
      state.enrollSamples = [];
      $("#enroll-hand-two").classList.add("active");
      $("#enroll-hand-single").classList.remove("active");
      updateEnrollDots();
      updateEnrollCaptions();
    });

    // Enrollment source mode (Slider vs Webcam)
    $("#enroll-mode-slider").addEventListener("click", () => {
      state.enrollMode = "slider";
      $("#enroll-mode-slider").classList.add("active");
      $("#enroll-mode-webcam").classList.remove("active");
      $("#enroll-slider-panel").classList.remove("hidden");
      $("#enroll-webcam-panel").classList.add("hidden");
      updateEnrollCaptions();
    });

    $("#enroll-mode-webcam").addEventListener("click", () => {
      state.enrollMode = "webcam";
      $("#enroll-mode-webcam").classList.add("active");
      $("#enroll-mode-slider").classList.remove("active");
      $("#enroll-slider-panel").classList.add("hidden");
      $("#enroll-webcam-panel").classList.remove("hidden");
      updateEnrollCaptions();
    });

    // Enrollment sliders
    for (let i = 0; i < 5; i++) {
      const slider = $(`#slider-curl-${i}`);
      slider.addEventListener("input", () => {
        state.enrollCurls[i] = Number(slider.value);
        $(`#slider-val-${i}`).textContent = state.enrollCurls[i].toFixed(2);
      });
    }
    $("#slider-tilt").addEventListener("input", (e) => {
      state.enrollTilt = Number(e.target.value);
      $("#slider-val-tilt").textContent = state.enrollTilt.toFixed(2);
    });
    $("#slider-spacing").addEventListener("input", (e) => {
      state.enrollSpacing = Number(e.target.value);
      $("#slider-val-spacing").textContent = state.enrollSpacing.toFixed(2);
    });

    // Enrollment webcam capture (1-hand or 2-hand)
    $("#btn-enroll-capture").addEventListener("click", () => {
      const isTwo = state.enrollHandMode === "two";
      if (isTwo) {
        if (state.latestIsoHands.length < 2) {
          showToast("双手录入需要摄像头同时检测到左右双手（当前不足 2 只手）");
          return;
        }
      } else if (state.latestIsoHands.length < 1) {
        showToast("未检测到摄像头手部关键点，请先开启摄像头或改用滑块合成");
        return;
      }
      if (state.enrollSamples.length >= 5) {
        showToast("已采满 5 帧，请点击提交录入");
        return;
      }
      if (isTwo) {
        state.enrollSamples.push([
          state.latestIsoHands[0].map((p) => [...p]),
          state.latestIsoHands[1].map((p) => [...p]),
        ]);
      } else {
        state.enrollSamples.push(state.latestIsoHands[0].map((p) => [...p]));
      }
      updateEnrollDots();
    });

    $("#btn-enroll-clear-frames").addEventListener("click", () => {
      state.enrollSamples = [];
      updateEnrollDots();
    });

    $("#enroll-form").addEventListener("submit", handleEnrollSubmit);

    // Chart model switch (Single vs Dual vs Fingerspell)
    $("#chart-model-switch").addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-item");
      if (!btn) return;
      state.chartModel = btn.dataset.chartModel || "single";
      $$("#chart-model-switch .seg-item").forEach((el) => el.classList.toggle("active", el === btn));
      state.cmHoverCell = null;
      state.trainHoverIdx = null;
      drawTrainingChart();
      drawConfusionMatrix();
      renderTopConfusions();
    });

    // Retrain model button
    $("#btn-retrain-model").addEventListener("click", async () => {
      const btn = $("#btn-retrain-model");
      const spinner = $("#retrain-spinner");
      const label = $("#retrain-label");
      btn.disabled = true;
      spinner.classList.remove("hidden");
      label.textContent = "GPU 联合训练中…";

      try {
        const updated = await apiFetch("/api/train", { method: "POST" });
        state.metrics = updated;
        renderMetricsKPIs(updated);
        drawTrainingChart();
        drawConfusionMatrix();
        loadHealth();
        showToast(`三分支模型训练完成（耗时 ${updated.train_duration_s || "--"}s）！`);
      } catch (err) {
        showToast("重新训练失败：" + err.message);
      } finally {
        btn.disabled = false;
        spinner.classList.add("hidden");
        label.textContent = "GPU 重新训练";
      }
    });

    // Redraw HiDPI charts & mini canvases on resize
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTab === "lexicon") drawAllLexiconCanvases();
        if (state.activeTab === "analytics") {
          drawTrainingChart();
          drawConfusionMatrix();
        }
      }, 120);
    });

    bindChartInteractions();
  }

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTime(isoStr) {
    if (!isoStr) return "";
    try {
      const d = new Date(isoStr);
      if (isNaN(d.getTime())) return String(isoStr).slice(0, 16);
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      const ss = String(d.getSeconds()).padStart(2, "0");
      return `${hh}:${mm}:${ss}`;
    } catch (_) {
      return "";
    }
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  async function init() {
    bindEvents();
    updateEnrollCaptions();
    startStageLoop();
    await Promise.all([loadHealth(), loadLexicon(), loadHistory(), loadMetrics()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
