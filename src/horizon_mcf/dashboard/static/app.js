/* HORIZON-MCF Offline 3-Tab Finals Mission-Control Controller */
(() => {
  "use strict";

  const COLORS = {
    canvas: "#090B10",
    card: "#11151E",
    panel: "#161B26",
    plotBg: "#0C0F16",
    border: "rgba(255, 255, 255, 0.08)",
    grid: "rgba(148, 163, 184, 0.10)",
    bright: "#F8FAFC",
    subtext: "#CBD5E1",
    muted: "#94A3B8",
    cyan: "#38BDF8",
    cyanFill: "rgba(56, 189, 248, 0.12)",
    emerald: "#10B981",
    emeraldFill: "rgba(16, 185, 129, 0.13)",
    amber: "#F59E0B",
    crimson: "#F43F5E",
    crimsonFill: "rgba(244, 63, 94, 0.16)",
    slate: "#94A3B8",
    slateMid: "#64748B",
    slateDim: "#475569",
    violet: "#A78BFA",
  };

  const FONT_UI = "'Segoe UI Variable', 'Segoe UI', system-ui, -apple-system, sans-serif";
  const FONT_MONO = "'Cascadia Code', 'Consolas', monospace";
  const PLOT_CONFIG = { displayModeBar: false, displaylogo: false, responsive: true };

  // SVG topology geometry (viewBox 760 × 520)
  const HUB_X = 380;
  const HUB_Y = 252;
  const RING_RADIUS = 180;
  const NODE_RADIUS = 31;
  const TRUST_ARC_RADIUS = 40;
  const FOCUS_HALO_RADIUS = 48;
  const SPOTLIGHT_HALO_RADIUS = 54;

  // Readable slow-motion playback tiers (0.5x default ~880ms, 1x ~450ms, 2x ~200ms)
  const SPEED_CONFIGS = {
    "0.5": { stepDelayMs: 880, vehicleScale: 0.56, ringMotionMs: 400 },
    "1": { stepDelayMs: 450, vehicleScale: 0.88, ringMotionMs: 250 },
    "2": { stepDelayMs: 200, vehicleScale: 1.32, ringMotionMs: 140 },
  };

  // Guided 60-Second 4-Beat Story Choreography
  const STORY_BEATS = {
    1: {
      tone: "emerald",
      caption:
        "Step 1 — Calm City: Earned trust balances 56 vans with near-zero waiting queues while automatically isolating routine local noise on Z4.",
      spotlightCards: ["card-city-map"],
      spotlightZone: null,
      spotlightKpiQueue: false,
      spotlightCtas: false,
      nextTitle: "Advance to Step 2: 5× Shock & Cutoff",
    },
    2: {
      tone: "crimson",
      stepDelayMs: 1100,
      caption:
        "Step 2 — 5× Shock Strikes Z0: Error breaches P99 → Trust Ring contracts 5 → 3 → 1 (cutting h=2..5) and Calibration FREEZES so the shock cannot blind the alarm.",
      spotlightCards: ["card-trust-gate"],
      spotlightZone: 0,
      spotlightKpiQueue: false,
      spotlightCtas: false,
      nextTitle: "Advance to Step 3: MCF Reroutes & Beats Rival",
    },
    3: {
      tone: "cyan",
      stepDelayMs: 900,
      caption:
        "Step 3 — MCF Reroutes & Beats Rival: Calm zones dispatch idle vans into Z0—holding our cyan queue flat while ProportionalGreedy climbs.",
      spotlightCards: ["card-live-race"],
      spotlightZone: null,
      spotlightKpiQueue: true,
      spotlightCtas: false,
      nextTitle: "Advance to Step 4: 1-Step Spike Check",
    },
    4: {
      tone: "violet",
      stepDelayMs: 900,
      caption:
        "Step 4 — Spike Check: 1-step burst hits Z0 at t=100; 2-of-3 hysteresis holds H=5 on this burst (Evidence tab reports the 2/23 extreme-outlier cost of 3× instant trip).",
      spotlightCards: [],
      spotlightZone: 0,
      spotlightKpiQueue: false,
      spotlightCtas: true,
      nextTitle: "Restart Guided Story at Step 1: Calm City",
    },
  };

  const ZONE_POSITIONS = Array.from({ length: 8 }, (_, i) => {
    const angle = (-90 + i * 45) * (Math.PI / 180);
    return {
      x: HUB_X + RING_RADIUS * Math.cos(angle),
      y: HUB_Y + RING_RADIUS * Math.sin(angle),
      angle,
    };
  });

  // Runtime state & concurrency locks
  let latestState = null;
  let evidenceData = null;
  let activeView = "live"; // "live" | "xray" | "proof"
  let playbackSpeed = "0.5"; // "0.5" | "1" | "2"
  let activeStoryBeat = 1; // 1..4 when Guided Story spotlight/caption is active, null in free-form Q&A
  let lastStoryBeat = 1; // remembers last story beat so Next Step -> resumes smoothly after Q&A detours
  let spotlightZoneId = null;
  let manualDirty = false;
  let xrayLead = 1; // 1..5
  let proofBottomLeftMode = "scaling"; // "scaling" | "stress"
  let isPlaying = false;
  let autoPauseStep = null;
  let storyStepDelayMs = null;
  let playTimer = null;
  let inFlight = false;
  let stepInFlight = false;
  let stateEpoch = 0;
  let activeVehicleCurves = [];
  let zoneDomCache = [];
  let lastVehicleFrameMs = null;
  let vehiclePhaseClock = 0;

  // DOM elements
  const svgStageWrap = document.getElementById("svg-stage-wrap");
  const svgEl = document.getElementById("city-map");
  const svgNS = svgEl.namespaceURI;
  const gGrid = document.getElementById("svg-grid");
  const gTransfers = document.getElementById("svg-transfers");
  const gVehicles = document.getElementById("svg-vehicles");
  const gFlowCallout = document.getElementById("svg-flow-callout");
  const gZones = document.getElementById("svg-zones");
  const mapTooltip = document.getElementById("map-tooltip");

  const btnPlay = document.getElementById("btn-play");
  const playIcon = document.getElementById("play-icon");
  const playLabel = document.getElementById("play-label");
  const btnStep1 = document.getElementById("btn-step-1");
  const btnShock = document.getElementById("btn-shock");
  const btnSpike = document.getElementById("btn-spike");
  const btnReset = document.getElementById("btn-reset");
  const btnStoryNext = document.getElementById("btn-story-next");
  const selectBaseline = document.getElementById("select-baseline");

  function createSvg(tag, attrs = {}) {
    const el = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function polarPoint(cx, cy, r, deg) {
    const rad = (deg * Math.PI) / 180;
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
  }

  function describeArc(cx, cy, r, startDeg, endDeg) {
    const start = polarPoint(cx, cy, r, startDeg);
    const end = polarPoint(cx, cy, r, endDeg);
    const largeArc = endDeg - startDeg <= 180 ? 0 : 1;
    return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
  }

  function buildStaticGrid() {
    gGrid.replaceChildren();
    for (let x = 60; x <= 700; x += 80) {
      gGrid.appendChild(
        createSvg("line", {
          x1: x,
          y1: 16,
          x2: x,
          y2: 504,
          stroke: "rgba(255, 255, 255, 0.035)",
          "stroke-width": 1,
        })
      );
    }
    for (let y = 52; y <= 460; y += 80) {
      gGrid.appendChild(
        createSvg("line", {
          x1: 24,
          y1: y,
          x2: 736,
          y2: y,
          stroke: "rgba(255, 255, 255, 0.035)",
          "stroke-width": 1,
        })
      );
    }
    gGrid.appendChild(
      createSvg("circle", {
        cx: HUB_X,
        cy: HUB_Y,
        r: RING_RADIUS,
        fill: "none",
        stroke: "rgba(148, 163, 184, 0.22)",
        "stroke-width": 1.2,
        "stroke-dasharray": "4 6",
      })
    );
    for (const pos of ZONE_POSITIONS) {
      gGrid.appendChild(
        createSvg("line", {
          x1: HUB_X,
          y1: HUB_Y,
          x2: pos.x.toFixed(1),
          y2: pos.y.toFixed(1),
          stroke: "rgba(255, 255, 255, 0.05)",
          "stroke-width": 1,
        })
      );
    }
  }

  function buildPersistentZoneNodes() {
    gZones.replaceChildren();
    zoneDomCache = [];

    for (let id = 0; id < 8; id += 1) {
      const pos = ZONE_POSITIONS[id];
      const grp = createSvg("g", {
        class: "zone-group",
        "data-zone": id,
      });
      grp.addEventListener("click", () => selectFocusZone(id));

      const spotlightRing = createSvg("circle", {
        cx: pos.x.toFixed(1),
        cy: pos.y.toFixed(1),
        r: SPOTLIGHT_HALO_RADIUS,
        fill: "none",
        stroke: COLORS.cyan,
        "stroke-width": 2.0,
        "stroke-dasharray": "6 4",
        filter: "url(#glow-cyan)",
        class: "zone-spotlight-ring",
      });
      grp.appendChild(spotlightRing);

      const hoverRing = createSvg("circle", {
        cx: pos.x.toFixed(1),
        cy: pos.y.toFixed(1),
        r: FOCUS_HALO_RADIUS,
        fill: "none",
        stroke: "rgba(248, 250, 252, 0.42)",
        "stroke-width": 1.5,
        class: "zone-hover-ring",
      });
      grp.appendChild(hoverRing);

      const focusRing = createSvg("circle", {
        cx: pos.x.toFixed(1),
        cy: pos.y.toFixed(1),
        r: FOCUS_HALO_RADIUS,
        fill: "none",
        stroke: COLORS.bright,
        "stroke-width": 2.1,
        opacity: 0,
        class: "zone-focus-ring",
      });
      grp.appendChild(focusRing);

      const arcs = [];
      for (let h = 1; h <= 5; h += 1) {
        const startDeg = -90 + (h - 1) * 72 + 6;
        const endDeg = startDeg + 60;
        const arc = createSvg("path", {
          d: describeArc(pos.x, pos.y, TRUST_ARC_RADIUS, startDeg, endDeg),
          fill: "none",
          stroke: "#1E2534",
          "stroke-width": 5.2,
          "stroke-linecap": "round",
          class: "trust-arc",
        });
        grp.appendChild(arc);
        arcs.push(arc);
      }

      const coreCircle = createSvg("circle", {
        cx: pos.x.toFixed(1),
        cy: pos.y.toFixed(1),
        r: NODE_RADIUS,
        fill: "#0D1F1B",
        stroke: COLORS.emerald,
        "stroke-width": 1.9,
        class: "zone-core",
      });
      grp.appendChild(coreCircle);

      const zLabel = createSvg("text", {
        x: pos.x.toFixed(1),
        y: (pos.y - 4.5).toFixed(1),
        "text-anchor": "middle",
        fill: COLORS.bright,
        "font-family": FONT_UI,
        "font-size": "15",
        "font-weight": "700",
      });
      zLabel.textContent = `Z${id}`;
      grp.appendChild(zLabel);

      const hLabel = createSvg("text", {
        x: pos.x.toFixed(1),
        y: (pos.y + 13).toFixed(1),
        "text-anchor": "middle",
        fill: COLORS.cyan,
        "font-family": FONT_MONO,
        "font-size": "12",
        "font-weight": "700",
      });
      hLabel.textContent = "H=5";
      grp.appendChild(hLabel);

      const side = id >= 5 ? -1 : 1;
      const qx = pos.x + side * 78;
      const qy = pos.y - 8;
      const qRect = createSvg("rect", {
        x: (qx - 26).toFixed(1),
        y: (qy - 11).toFixed(1),
        width: "52",
        height: "22",
        rx: "11",
        fill: "#11151E",
        stroke: "rgba(255, 255, 255, 0.14)",
        "stroke-width": 1.2,
        class: "zone-q-rect",
      });
      grp.appendChild(qRect);

      const qText = createSvg("text", {
        x: qx.toFixed(1),
        y: (qy + 4.2).toFixed(1),
        "text-anchor": "middle",
        fill: COLORS.subtext,
        "font-family": FONT_MONO,
        "font-size": "12",
        "font-weight": "700",
      });
      qText.textContent = "Q: 0";
      grp.appendChild(qText);

      const fy = pos.y + 57;
      const frozenGroup = createSvg("g", {
        opacity: 0,
        class: "zone-frozen-group",
      });
      frozenGroup.appendChild(
        createSvg("rect", {
          x: (pos.x - 31).toFixed(1),
          y: (fy - 9).toFixed(1),
          width: 62,
          height: 18,
          rx: 9,
          fill: COLORS.crimson,
          filter: "url(#glow-crimson)",
        })
      );
      const fTxt = createSvg("text", {
        x: pos.x.toFixed(1),
        y: (fy + 3.5).toFixed(1),
        "text-anchor": "middle",
        fill: "#FFFFFF",
        "font-family": FONT_MONO,
        "font-size": "10",
        "font-weight": "800",
        "letter-spacing": "0.05em",
      });
      fTxt.textContent = "FROZEN";
      frozenGroup.appendChild(fTxt);
      grp.appendChild(frozenGroup);

      gZones.appendChild(grp);
      zoneDomCache.push({
        id,
        pos,
        qx,
        qy,
        spotlightRing,
        focusRing,
        arcs,
        coreCircle,
        hLabel,
        qRect,
        qText,
        frozenGroup,
      });
    }
  }

  function buildXraySelectors() {
    const zoneWrap = document.getElementById("xray-zone-pills");
    zoneWrap.replaceChildren();
    for (let z = 0; z < 8; z += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = z === 0 ? "seg-pill active" : "seg-pill";
      btn.dataset.zone = String(z);
      btn.textContent = `Z${z}`;
      btn.addEventListener("click", () => selectFocusZone(z));
      zoneWrap.appendChild(btn);
    }

    const leadWrap = document.getElementById("xray-lead-pills");
    leadWrap.replaceChildren();
    for (let ld = 1; ld <= 5; ld += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = ld === xrayLead ? "seg-pill active" : "seg-pill";
      btn.dataset.lead = String(ld);
      btn.textContent = `h = ${ld}`;
      btn.addEventListener("click", () => {
        xrayLead = ld;
        syncXrayLeadPills();
        if (latestState && activeView === "xray") {
          renderXrayErrorChart(latestState);
        }
      });
      leadWrap.appendChild(btn);
    }
  }

  function syncXrayZonePills(focusZone) {
    document.querySelectorAll("#xray-zone-pills .seg-pill").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.zone) === focusZone);
    });
  }

  function syncXrayLeadPills() {
    document.querySelectorAll("#xray-lead-pills .seg-pill").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.lead) === xrayLead);
    });
  }

  // --------------------------------------------------- Locked API & Playback Engine
  async function apiCall(path, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(path, opts);
    if (!res.ok) {
      throw new Error(`API ${path} failed (${res.status})`);
    }
    return res.json();
  }

  async function runLockedAction(actionFn) {
    if (inFlight) return;
    inFlight = true;
    stateEpoch += 1;
    try {
      await actionFn();
    } catch (err) {
      console.error("Action handler failed:", err);
    } finally {
      inFlight = false;
    }
  }

  function getPlaybackDelayMs() {
    if (storyStepDelayMs !== null) {
      return storyStepDelayMs;
    }
    return (SPEED_CONFIGS[playbackSpeed] || SPEED_CONFIGS["0.5"]).stepDelayMs;
  }

  function setPlaybackSpeed(speedKey) {
    if (!Object.prototype.hasOwnProperty.call(SPEED_CONFIGS, speedKey)) return;
    playbackSpeed = speedKey;
    storyStepDelayMs = null;
    const cfg = SPEED_CONFIGS[speedKey];
    document.querySelectorAll("#speed-pills .speed-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.speed === speedKey);
    });
    document.documentElement.style.setProperty(
      "--ring-motion",
      `${cfg.ringMotionMs}ms cubic-bezier(0.22, 1, 0.36, 1)`
    );
    if (isPlaying && playTimer !== null && !stepInFlight) {
      clearTimeout(playTimer);
      playTimer = null;
      scheduleNextTick(Math.min(cfg.stepDelayMs, 140));
    }
  }

  function clearSpotlightsOnly() {
    spotlightZoneId = null;
    for (const cardId of ["card-city-map", "card-live-race", "card-trust-gate"]) {
      const el = document.getElementById(cardId);
      if (el) el.classList.remove("story-spotlight");
    }
    const qTile = document.getElementById("kpi-queue-tile");
    if (qTile) qTile.classList.remove("story-kpi-spotlight");
    for (const ctaId of ["btn-inspect-xray", "tab-proof"]) {
      const ctaEl = document.getElementById(ctaId);
      if (ctaEl) ctaEl.classList.remove("story-cta-glow");
    }
    for (const dom of zoneDomCache) {
      if (dom && dom.spotlightRing) {
        dom.spotlightRing.classList.remove("active");
      }
    }
  }

  function syncZoneSpotlightRings() {
    for (const dom of zoneDomCache) {
      if (dom && dom.spotlightRing) {
        dom.spotlightRing.classList.toggle("active", spotlightZoneId === dom.id);
      }
    }
  }

  function applyStoryBeatUI(beatNum) {
    const cfg = STORY_BEATS[beatNum];
    if (!cfg) return;
    activeStoryBeat = beatNum;
    lastStoryBeat = beatNum;
    clearSpotlightsOnly();
    spotlightZoneId = cfg.spotlightZone;

    document.querySelectorAll(".story-pill[data-beat]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.beat) === beatNum);
    });

    for (const cardId of cfg.spotlightCards) {
      const el = document.getElementById(cardId);
      if (el) el.classList.add("story-spotlight");
    }
    if (cfg.spotlightKpiQueue) {
      const qTile = document.getElementById("kpi-queue-tile");
      if (qTile) qTile.classList.add("story-kpi-spotlight");
    }
    if (cfg.spotlightCtas) {
      for (const ctaId of ["btn-inspect-xray", "tab-proof"]) {
        const ctaEl = document.getElementById(ctaId);
        if (ctaEl) ctaEl.classList.add("story-cta-glow");
      }
    }
    if (btnStoryNext) {
      btnStoryNext.title = cfg.nextTitle;
    }
    syncZoneSpotlightRings();
  }

  function exitGuidedStory() {
    if (activeStoryBeat !== null) {
      lastStoryBeat = activeStoryBeat;
    }
    activeStoryBeat = null;
    clearSpotlightsOnly();
    document.querySelectorAll(".story-pill[data-beat]").forEach((btn) => {
      btn.classList.remove("active");
    });
    if (btnStoryNext) {
      btnStoryNext.title = "Continue Guided Story walkthrough";
    }
    if (latestState) {
      renderNarrativeStrip(latestState);
    }
  }

  function setPlaying(nextPlaying, stopAt = null, initialDelayMs = null, stepDelayOverrideMs = null) {
    isPlaying = Boolean(nextPlaying);
    autoPauseStep = isPlaying ? stopAt : null;
    storyStepDelayMs = isPlaying ? stepDelayOverrideMs : null;
    if (playTimer !== null) {
      clearTimeout(playTimer);
      playTimer = null;
    }
    btnPlay.classList.toggle("playing", isPlaying);
    playIcon.textContent = isPlaying ? "❚❚" : "▸";
    playLabel.textContent = isPlaying ? "Pause" : "Play";
    if (isPlaying) {
      const firstWait = initialDelayMs !== null ? initialDelayMs : Math.min(getPlaybackDelayMs(), 160);
      scheduleNextTick(firstWait);
    }
  }

  function scheduleNextTick(delayMs = null) {
    if (!isPlaying) return;
    const waitMs = delayMs !== null ? delayMs : getPlaybackDelayMs();
    playTimer = window.setTimeout(async () => {
      if (!isPlaying) return;
      if (inFlight || stepInFlight) {
        scheduleNextTick(90);
        return;
      }
      if (latestState && latestState.done) {
        setPlaying(false);
        return;
      }
      if (autoPauseStep !== null && latestState && latestState.step >= autoPauseStep) {
        setPlaying(false);
        return;
      }
      const tickEpoch = stateEpoch;
      stepInFlight = true;
      try {
        const state = await apiCall("/api/step", "POST", { steps: 1 });
        if (!isPlaying || tickEpoch !== stateEpoch) {
          return;
        }
        renderState(state);
        if (state.done || (autoPauseStep !== null && state.step >= autoPauseStep)) {
          setPlaying(false);
          return;
        }
      } catch (err) {
        console.error("Playback tick error:", err);
        setPlaying(false);
        return;
      } finally {
        stepInFlight = false;
      }
      scheduleNextTick(getPlaybackDelayMs());
    }, waitMs);
  }

  // --------------------------------------------------- SVG Dispatch Tooltip Helpers
  function showMapTooltip(text, clientX, clientY) {
    if (!mapTooltip || !svgStageWrap) return;
    mapTooltip.textContent = text;
    mapTooltip.classList.remove("hidden");
    const rect = svgStageWrap.getBoundingClientRect();
    const tipW = mapTooltip.offsetWidth || 290;
    const tipH = mapTooltip.offsetHeight || 28;
    let x = clientX - rect.left + 12;
    let y = clientY - rect.top - tipH - 8;
    if (x + tipW > rect.width - 8) {
      x = Math.max(8, rect.width - tipW - 8);
    }
    if (y < 8) {
      y = Math.min(rect.height - tipH - 8, clientY - rect.top + 14);
    }
    mapTooltip.style.left = `${x.toFixed(0)}px`;
    mapTooltip.style.top = `${y.toFixed(0)}px`;
  }

  function hideMapTooltip() {
    if (mapTooltip) {
      mapTooltip.classList.add("hidden");
    }
  }

  // --------------------------------------------------- SVG City Map Renderer
  function computeTransferCurve(origin, dest) {
    const pA = ZONE_POSITIONS[origin];
    const pB = ZONE_POSITIONS[dest];
    const dx = pB.x - pA.x;
    const dy = pB.y - pA.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;

    const trimStart = TRUST_ARC_RADIUS + 8;
    const trimEnd = TRUST_ARC_RADIUS + 10;
    const p0 = { x: pA.x + ux * trimStart, y: pA.y + uy * trimStart };
    const p2 = { x: pB.x - ux * trimEnd, y: pB.y - uy * trimEnd };

    const mx = (p0.x + p2.x) * 0.5;
    const my = (p0.y + p2.y) * 0.5;
    const nx = -uy;
    const ny = ux;
    const isOpposite = Math.abs(origin - dest) === 4;
    const bow = isOpposite ? 72 : 28;
    const pc = { x: mx + nx * bow, y: my + ny * bow };

    const mid = {
      x: 0.25 * p0.x + 0.5 * pc.x + 0.25 * p2.x,
      y: 0.25 * p0.y + 0.5 * pc.y + 0.25 * p2.y,
    };
    return { p0, pc, p2, mid };
  }

  function shortRivalName(name) {
    if (name === "ProportionalGreedy") return "PropGreedy";
    if (name === "ProportionalMCF") return "PropMCF";
    return name;
  }

  function renderCityMap(state) {
    document.getElementById("hub-idle-total").textContent =
      `${state.kpis.idle_vehicles} / ${state.kpis.total_vehicles}`;
    document.getElementById("hub-transit").textContent =
      `${state.kpis.in_transit_vehicles} in transit`;

    document.getElementById("map-focus-badge").textContent = `Focus: Z${state.focus_zone}`;
    const totalMoved = state.transfers.reduce((acc, f) => acc + f.count, 0);
    const routeWord = state.transfers.length === 1 ? "route" : "routes";
    const vanWord = totalMoved === 1 ? "van" : "vans";
    document.getElementById("map-routes-badge").textContent =
      state.transfers.length > 0
        ? `${state.transfers.length} ${routeWord} · ${totalMoved} ${vanWord}`
        : "Fleet balanced";

    const topRouteEl = document.getElementById("map-top-route-badge");
    if (state.transfers.length > 0) {
      const topTr = state.transfers[0];
      const trVanWord = topTr.count === 1 ? "van" : "vans";
      topRouteEl.textContent = `Z${topTr.origin} → Z${topTr.dest} · ${topTr.count} ${trVanWord} · ETA ${topTr.eta}`;
      topRouteEl.classList.remove("hidden");
    } else {
      topRouteEl.textContent = "";
      topRouteEl.classList.add("hidden");
      hideMapTooltip();
    }

    // Active MCF Transfers + Hover Tooltips + Vehicle Animation Curves
    gTransfers.replaceChildren();
    gFlowCallout.replaceChildren();
    const nextCurves = [];

    state.transfers.forEach((tr, idx) => {
      const curve = computeTransferCurve(tr.origin, tr.dest);
      const width = Math.min(4.2, 1.8 + tr.count * 0.4);
      const pathD =
        `M ${curve.p0.x.toFixed(1)} ${curve.p0.y.toFixed(1)} ` +
        `Q ${curve.pc.x.toFixed(1)} ${curve.pc.y.toFixed(1)} ` +
        `${curve.p2.x.toFixed(1)} ${curve.p2.y.toFixed(1)}`;

      const vWord = tr.count === 1 ? "1 van" : `${tr.count} vans`;
      const sWord = tr.eta === 1 ? "1 step" : `${tr.eta} steps`;
      const tipText = `Z${tr.origin} → Z${tr.dest} · ${vWord} · ETA ${sWord} · Exact OR-Tools MCF dispatch`;

      const trGroup = createSvg("g", {
        class: "mcf-transfer-group",
        "data-origin": tr.origin,
        "data-dest": tr.dest,
      });

      const titleNode = createSvg("title");
      titleNode.textContent = tipText;
      trGroup.appendChild(titleNode);

      // Wide transparent hit target for effortless auditorium mouse hover
      trGroup.appendChild(
        createSvg("path", {
          d: pathD,
          fill: "none",
          stroke: "transparent",
          "stroke-width": "15",
          "pointer-events": "stroke",
        })
      );

      trGroup.appendChild(
        createSvg("path", {
          d: pathD,
          fill: "none",
          stroke: COLORS.cyan,
          "stroke-width": width.toFixed(2),
          "stroke-opacity": idx === 0 ? "0.92" : "0.62",
          "marker-end": "url(#mcf-arrow)",
          filter: "url(#glow-cyan)",
          class: "mcf-transfer-line",
        })
      );

      trGroup.addEventListener("mouseenter", (ev) => showMapTooltip(tipText, ev.clientX, ev.clientY));
      trGroup.addEventListener("mousemove", (ev) => showMapTooltip(tipText, ev.clientX, ev.clientY));
      trGroup.addEventListener("mouseleave", hideMapTooltip);

      gTransfers.appendChild(trGroup);

      const dotCount = Math.min(3, Math.max(1, Math.ceil(tr.count / 2)));
      nextCurves.push({
        ...curve,
        dotCount,
        speed: 0.72 / Math.max(1, tr.eta * 0.65),
        radius: idx === 0 ? 4.2 : 3.5,
      });
    });

    activeVehicleCurves = nextCurves;
    rebuildVehicleDots();

    // Update persistent 8 Zone Nodes in-place for smooth 180ms CSS transitions
    if (zoneDomCache.length !== state.zones.length) {
      buildPersistentZoneNodes();
    }
    const postWarmup = state.step >= 25;

    for (const zone of state.zones) {
      const dom = zoneDomCache[zone.id];
      if (!dom) continue;

      dom.focusRing.setAttribute("opacity", zone.id === state.focus_zone ? "1" : "0");

      for (let h = 1; h <= 5; h += 1) {
        const arc = dom.arcs[h - 1];
        const earned = h <= zone.horizon;
        let segStroke = "#1E2534";
        let segFilter = "";
        if (earned) {
          segStroke = COLORS.emerald;
          if (zone.id === state.focus_zone) {
            segStroke = COLORS.cyan;
            segFilter = "url(#glow-cyan)";
          }
        } else if (zone.window_frozen || postWarmup) {
          segStroke = h === zone.horizon + 1 ? COLORS.crimson : "rgba(244, 63, 94, 0.42)";
          if (h === zone.horizon + 1) segFilter = "url(#glow-crimson)";
        }
        arc.setAttribute("stroke", segStroke);
        if (segFilter) {
          arc.setAttribute("filter", segFilter);
        } else {
          arc.removeAttribute("filter");
        }
      }

      let nodeFill = "#0D1F1B";
      let nodeStroke = COLORS.emerald;
      let nodeFilter = "";
      if (zone.load_level === "high") {
        nodeFill = "#291019";
        nodeStroke = COLORS.crimson;
        nodeFilter = "url(#glow-crimson)";
      } else if (zone.load_level === "medium") {
        nodeFill = "#251B0B";
        nodeStroke = COLORS.amber;
      }
      dom.coreCircle.setAttribute("fill", nodeFill);
      dom.coreCircle.setAttribute("stroke", nodeStroke);
      dom.coreCircle.setAttribute("stroke-width", zone.load_level === "high" ? "2.3" : "1.9");
      if (nodeFilter) {
        dom.coreCircle.setAttribute("filter", nodeFilter);
      } else {
        dom.coreCircle.removeAttribute("filter");
      }

      const hColor =
        zone.horizon >= 5 ? COLORS.cyan : zone.horizon >= 3 ? COLORS.amber : COLORS.crimson;
      dom.hLabel.setAttribute("fill", hColor);
      dom.hLabel.textContent = `H=${zone.horizon}`;

      let qStroke = "rgba(255, 255, 255, 0.14)";
      let qTextCol = COLORS.subtext;
      let qFill = "#11151E";
      if (zone.queue >= 10) {
        qStroke = COLORS.crimson;
        qTextCol = "#FDA4AF";
        qFill = "rgba(136, 19, 55, 0.52)";
      } else if (zone.queue >= 3) {
        qStroke = COLORS.amber;
        qTextCol = "#FDE68A";
        qFill = "rgba(120, 53, 15, 0.46)";
      }
      const qStr = `Q: ${zone.queue}`;
      const qW = Math.max(50, qStr.length * 7.5 + 14);
      dom.qRect.setAttribute("x", (dom.qx - qW / 2).toFixed(1));
      dom.qRect.setAttribute("width", qW.toFixed(1));
      dom.qRect.setAttribute("fill", qFill);
      dom.qRect.setAttribute("stroke", qStroke);
      dom.qText.setAttribute("fill", qTextCol);
      dom.qText.textContent = qStr;

      dom.frozenGroup.setAttribute("opacity", zone.window_frozen ? "1" : "0");
    }
    syncZoneSpotlightRings();
  }

  // 60fps requestAnimationFrame Vehicle Glider
  let vehicleNodes = [];

  function rebuildVehicleDots() {
    gVehicles.replaceChildren();
    vehicleNodes = [];
    for (const curve of activeVehicleCurves) {
      for (let k = 0; k < curve.dotCount; k += 1) {
        const halo = createSvg("circle", {
          r: (curve.radius * 1.9).toFixed(1),
          fill: "rgba(56, 189, 248, 0.2)",
        });
        const core = createSvg("circle", {
          r: curve.radius.toFixed(1),
          fill: "#F0F9FF",
          stroke: COLORS.cyan,
          "stroke-width": 1.3,
        });
        gVehicles.appendChild(halo);
        gVehicles.appendChild(core);
        vehicleNodes.push({
          curve,
          phaseOffset: k / curve.dotCount,
          halo,
          core,
        });
      }
    }
  }

  function animateVehicles(nowMs) {
    if (lastVehicleFrameMs === null) {
      lastVehicleFrameMs = nowMs;
    }
    const dtSec = Math.min(0.08, Math.max(0, (nowMs - lastVehicleFrameMs) * 0.001));
    lastVehicleFrameMs = nowMs;
    const vScale = (SPEED_CONFIGS[playbackSpeed] || SPEED_CONFIGS["0.5"]).vehicleScale;
    vehiclePhaseClock = (vehiclePhaseClock + dtSec * vScale) % 10000.0;

    for (const item of vehicleNodes) {
      const { p0, pc, p2, speed } = item.curve;
      const t = (vehiclePhaseClock * speed + item.phaseOffset) % 1.0;
      const omt = 1.0 - t;
      const x = omt * omt * p0.x + 2 * omt * t * pc.x + t * t * p2.x;
      const y = omt * omt * p0.y + 2 * omt * t * pc.y + t * t * p2.y;
      item.halo.setAttribute("cx", x.toFixed(1));
      item.halo.setAttribute("cy", y.toFixed(1));
      item.core.setAttribute("cx", x.toFixed(1));
      item.core.setAttribute("cy", y.toFixed(1));
    }
    window.requestAnimationFrame(animateVehicles);
  }

  // --------------------------------------------------- KPIs, Fleet Load & Trust Ladder
  function formatSigned(val, decimals, suffix = "") {
    const fixed = Math.abs(val).toFixed(decimals);
    const sign = val > 0 ? "+" : val < 0 ? "-" : "±";
    return `${sign}${fixed}${suffix}`;
  }

  function applyDeltaBadge(el, delta, higherIsBetter, text) {
    el.textContent = text;
    el.classList.remove("delta-good", "delta-bad", "delta-flat");
    if (Math.abs(delta) < 1e-6) {
      el.classList.add("delta-flat");
    } else if ((delta > 0) === higherIsBetter) {
      el.classList.add("delta-good");
    } else {
      el.classList.add("delta-bad");
    }
  }

  function setNarrativeCaption(text, highlightPrefix = false) {
    const el = document.getElementById("narrative-text");
    if (!el) return;
    el.replaceChildren();
    el.title = text;
    if (highlightPrefix) {
      const colonIdx = text.indexOf(": ");
      if (colonIdx > 0) {
        const prefixEl = document.createElement("strong");
        prefixEl.className = "story-step-prefix";
        prefixEl.textContent = text.slice(0, colonIdx + 1);
        el.append(prefixEl, document.createTextNode(text.slice(colonIdx + 1)));
        return;
      }
    }
    el.textContent = text;
  }

  function renderNarrativeStrip(state) {
    const phaseLabel = state.phase_label.toUpperCase();
    const liveTone =
      state.phase_tone ||
      (phaseLabel.includes("SHOCK")
        ? "crimson"
        : phaseLabel.includes("SPIKE")
        ? "violet"
        : phaseLabel.includes("TRUST GATE")
        ? "amber"
        : "emerald");

    const phaseBadge = document.getElementById("phase-badge");
    const dot = document.getElementById("narrative-dot");

    if (activeStoryBeat !== null && STORY_BEATS[activeStoryBeat]) {
      const beatCfg = STORY_BEATS[activeStoryBeat];
      if (phaseBadge) {
        phaseBadge.textContent = phaseLabel;
        phaseBadge.className = `phase-badge phase-${liveTone} mono hidden`;
      }
      if (dot) {
        dot.className = `narrative-dot ${beatCfg.tone}`;
      }
      setNarrativeCaption(beatCfg.caption, true);
    } else {
      if (phaseBadge) {
        phaseBadge.textContent = phaseLabel;
        phaseBadge.className = `phase-badge phase-${liveTone} mono`;
      }
      if (dot) {
        dot.className = `narrative-dot ${liveTone}`;
      }
      setNarrativeCaption(state.narrative, false);
    }
  }

  function renderHeaderAndKpis(state) {
    document.getElementById("step-counter").textContent =
      `Step ${state.step} / ${state.max_steps}`;

    renderNarrativeStrip(state);
    document.getElementById("decision-chip").textContent =
      `OR-Tools MCF · ${state.decision_ms.toFixed(2)} ms`;

    // Real-Time Citywide Capacity Utilization (Fleet Load Pill)
    const fleetPill = document.getElementById("fleet-load-pill");
    if (fleetPill) {
      const fl = state.fleet_load || {
        pct: state.fleet_load_pct ?? 0,
        tone: (state.fleet_load_pct ?? 0) < 75 ? "emerald" : (state.fleet_load_pct ?? 0) <= 95 ? "amber" : "crimson",
        label: `Fleet Load: ${Math.round(state.fleet_load_pct ?? 0)}%`,
      };
      fleetPill.textContent = fl.label;
      fleetPill.className = `meta-pill pill-${fl.tone} mono`;
    }

    if (selectBaseline.value !== state.baseline_name) {
      selectBaseline.value = state.baseline_name;
    }

    const rivalLabel = shortRivalName(state.baseline_name);

    const served = state.kpis.orders_served_pct;
    document.getElementById("kpi-served-val").textContent = `${served.horizon.toFixed(2)}%`;
    applyDeltaBadge(
      document.getElementById("kpi-served-delta"),
      served.delta,
      true,
      formatSigned(served.delta, 2, "%")
    );
    document.getElementById("kpi-served-sub").textContent =
      `vs ${served.baseline.toFixed(2)}% ${rivalLabel}`;

    const wq = state.kpis.waiting_queue;
    document.getElementById("kpi-queue-val").textContent = `${wq.horizon} req`;
    const qSign = wq.delta > 0 ? `+${wq.delta}` : `${wq.delta}`;
    applyDeltaBadge(
      document.getElementById("kpi-queue-delta"),
      wq.delta,
      false,
      `${qSign} queue`
    );
    document.getElementById("kpi-queue-sub").textContent =
      `vs ${wq.baseline} req ${rivalLabel}`;

    const fair = state.kpis.fairness;
    document.getElementById("kpi-fair-val").textContent = fair.horizon.toFixed(3);
    applyDeltaBadge(
      document.getElementById("kpi-fair-delta"),
      fair.delta,
      true,
      formatSigned(fair.delta, 3)
    );
    document.getElementById("kpi-fair-sub").textContent =
      `vs ${fair.baseline.toFixed(3)} ${rivalLabel}`;
  }

  function renderTrustGateCard(state) {
    const fz = state.zones[state.focus_zone];
    document.getElementById("gate-zone-title").textContent = `Zone Z${fz.id}`;

    const hBadge = document.getElementById("gate-h-badge");
    hBadge.textContent = `H = ${fz.horizon} / ${state.h_max}`;
    hBadge.className =
      "meta-pill mono " +
      (fz.horizon >= state.h_max
        ? "pill-cyan"
        : fz.horizon >= 3
        ? "pill-amber"
        : "pill-crimson");

    const calBadge = document.getElementById("gate-cal-badge");
    if (fz.window_frozen) {
      calBadge.textContent = `FROZEN (${fz.steps_frozen}/${state.freeze_timeout})`;
      calBadge.className = "meta-pill mono pill-crimson";
    } else {
      calBadge.textContent = "Calibration: ACTIVE";
      calBadge.className = "meta-pill mono pill-emerald";
    }

    const ladderEl = document.getElementById("trust-ladder");
    ladderEl.replaceChildren();
    for (const item of state.trust_ladder) {
      const block = document.createElement("div");
      block.setAttribute("role", "listitem");
      block.className = item.trusted
        ? "lead-block trusted"
        : item.is_cutoff
        ? "lead-block cutoff"
        : "lead-block distrusted";
      block.title = `Click to inspect Zone Z${fz.id}, lead h = ${item.lead} in Trust X-Ray`;

      const top = document.createElement("div");
      top.className = "lead-top mono";
      top.textContent = `h = ${item.lead}`;

      const verdict = document.createElement("div");
      verdict.className = "lead-verdict";
      verdict.textContent = item.trusted
        ? "● Trusted"
        : item.is_cutoff
        ? "✕ Cutoff"
        : "● Distrusted";

      const pred = document.createElement("div");
      pred.className = "lead-pred mono";
      const predVal = typeof item.forecast === "number" ? item.forecast : fz.demand;
      pred.textContent = `Pred: ${predVal.toFixed(1)} req`;

      const errLine = document.createElement("div");
      errLine.className = "lead-metric mono";
      errLine.textContent = `Err: ${item.error_norm.toFixed(2)}`;

      const p99Line = document.createElement("div");
      p99Line.className = "lead-metric mono";
      p99Line.textContent = `P99: ${item.p99_threshold.toFixed(2)}`;

      block.append(top, verdict, pred, errLine, p99Line);
      block.addEventListener("click", () => {
        xrayLead = item.lead;
        syncXrayLeadPills();
        switchView("xray");
      });
      ladderEl.appendChild(block);
    }
  }

  function computeFrozenSpans(steps, flags) {
    const spans = [];
    let start = null;
    for (let i = 0; i < steps.length; i += 1) {
      if (flags[i] && start === null) {
        start = steps[i] - 0.5;
      } else if (!flags[i] && start !== null) {
        spans.push([start, steps[i] - 0.5]);
        start = null;
      }
    }
    if (start !== null && steps.length > 0) {
      spans.push([start, steps[steps.length - 1] + 0.5]);
    }
    return spans;
  }

  function eventMarkerLines(events, dashStyle = "dash") {
    return (events || []).map((ev) => ({
      type: "line",
      xref: "x",
      yref: "paper",
      x0: ev.step,
      x1: ev.step,
      y0: 0,
      y1: 1,
      line: {
        color: ev.kind === "spike" ? COLORS.violet : COLORS.crimson,
        width: 1.5,
        dash: dashStyle,
      },
    }));
  }

  function renderLiveCharts(state) {
    if (typeof window.Plotly === "undefined") return;
    const s = state.series;
    const events = s.shock_events || [];

    // 1) Top-Right Hero Chart: Diverging Waiting Queue Over Time
    const queueShapes = eventMarkerLines(events, "dash");
    const queueAnnotations = events.map((ev) => ({
      xref: "x",
      yref: "paper",
      x: ev.step,
      y: 0.98,
      yanchor: "top",
      text: ev.label,
      showarrow: false,
      bgcolor: "rgba(12, 15, 22, 0.9)",
      borderpad: 2,
      font: {
        family: FONT_MONO,
        size: 10.5,
        color: ev.kind === "spike" ? "#DDD6FE" : "#FDA4AF",
      },
    }));

    const queueTraces = [
      {
        x: s.steps,
        y: s.baseline_queue,
        type: "scatter",
        mode: "lines",
        name: state.baseline_name,
        line: { color: COLORS.slate, width: 2.1, dash: "dash" },
        hovertemplate: `${state.baseline_name} t=%{x}: <b>%{y:.0f} req</b><extra></extra>`,
      },
      {
        x: s.steps,
        y: s.horizon_queue,
        type: "scatter",
        mode: "lines",
        name: "HORIZON-MCF",
        line: { color: COLORS.cyan, width: 2.5 },
        fill: "tozeroy",
        fillcolor: COLORS.cyanFill,
        hovertemplate: "HORIZON-MCF t=%{x}: <b>%{y:.0f} req</b><extra></extra>",
      },
    ];

    const maxQ = Math.max(12, ...s.horizon_queue, ...s.baseline_queue);
    const queueLayout = {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 26, r: 10, b: 28, l: 44 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
      title: {
        text: "Waiting Queue Over Time (requests · ↓ lower is better)",
        x: 0.01,
        xanchor: "left",
        font: { size: 12, color: COLORS.subtext },
      },
      legend: {
        orientation: "h",
        x: 1,
        xanchor: "right",
        y: 1.16,
        font: { size: 11.5, color: COLORS.subtext },
        bgcolor: "rgba(0,0,0,0)",
      },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      yaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        range: [0, maxQ * 1.16],
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      shapes: queueShapes,
      annotations: queueAnnotations,
    };

    window.Plotly.react("chart-queue-race", queueTraces, queueLayout, PLOT_CONFIG);

    // 2) Bottom-Right Stacked Dual Plot: Demand vs Forecast (h=1) + Earned H(t)
    const frozenSpans = computeFrozenSpans(s.steps, s.focus_frozen_flags);
    const gateShapes = [
      ...frozenSpans.map(([x0, x1]) => ({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0,
        x1,
        y0: 0,
        y1: 1,
        fillcolor: COLORS.crimsonFill,
        line: { width: 0 },
      })),
      ...eventMarkerLines(events, "dot"),
    ];

    const gateAnnotations = [];
    if (frozenSpans.length > 0) {
      const [fx0, fx1] = frozenSpans[frozenSpans.length - 1];
      gateAnnotations.push({
        xref: "x",
        yref: "paper",
        x: (fx0 + fx1) * 0.5,
        y: 0.99,
        yanchor: "top",
        text: "Calibration Frozen",
        showarrow: false,
        bgcolor: "rgba(136, 19, 55, 0.84)",
        borderpad: 2,
        font: { family: FONT_MONO, size: 10.5, color: "#FFE4E6" },
      });
    }

    const gateTraces = [
      {
        x: s.steps,
        y: s.focus_demand,
        type: "scatter",
        mode: "lines",
        name: `Z${state.focus_zone} Demand`,
        yaxis: "y",
        line: { color: COLORS.bright, width: 1.8 },
        hovertemplate: "Obs Demand t=%{x}: <b>%{y:.1f}</b><extra></extra>",
      },
      {
        x: s.steps,
        y: s.focus_forecast_h1,
        type: "scatter",
        mode: "lines",
        name: "Forecast (h=1)",
        yaxis: "y",
        line: { color: COLORS.cyan, width: 1.9, dash: "dash" },
        hovertemplate: "Forecast (h=1) t=%{x}: <b>%{y:.1f}</b><extra></extra>",
      },
      {
        x: s.steps,
        y: s.focus_horizon,
        type: "scatter",
        mode: "lines",
        name: "Earned H(t)",
        yaxis: "y2",
        line: { color: COLORS.emerald, width: 2.2, shape: "hv" },
        fill: "tozeroy",
        fillcolor: COLORS.emeraldFill,
        hovertemplate: "Earned H t=%{x}: <b>%{y}</b><extra></extra>",
      },
    ];

    const gateLayout = {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 22, r: 10, b: 26, l: 42 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
      legend: {
        orientation: "h",
        x: 0,
        y: 1.18,
        font: { size: 11.5, color: COLORS.subtext },
        bgcolor: "rgba(0,0,0,0)",
      },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      yaxis: {
        domain: [0.43, 1.0],
        gridcolor: COLORS.grid,
        zeroline: false,
        title: { text: "Req", font: { size: 11, color: COLORS.subtext } },
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      yaxis2: {
        domain: [0.0, 0.32],
        range: [-0.3, state.h_max + 0.5],
        tickvals: [0, 3, 5],
        gridcolor: COLORS.grid,
        zeroline: false,
        title: { text: "H(t)", font: { size: 11, color: COLORS.subtext } },
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      shapes: gateShapes,
      annotations: gateAnnotations,
    };

    window.Plotly.react("chart-trust-gate", gateTraces, gateLayout, PLOT_CONFIG);
  }

  // --------------------------------------------------- TAB 2: Trust X-Ray Renderer
  function renderXrayErrorChart(state) {
    if (typeof window.Plotly === "undefined" || !state.trust_xray) return;
    const xr = state.trust_xray;
    const xs = xr.series;
    const cal = xr.calibration;
    const leadKey = String(xrayLead);

    const errBadge = document.getElementById("xray-error-badge");
    if (cal.window_frozen) {
      errBadge.textContent = `Lead h = ${xrayLead} · FROZEN (${cal.steps_frozen} / ${cal.freeze_timeout})`;
      errBadge.className = "meta-pill mono pill-crimson";
    } else {
      errBadge.textContent = `Lead h = ${xrayLead} · Window ACTIVE`;
      errBadge.className = "meta-pill mono pill-emerald";
    }

    const errs = xs.errors_by_lead[leadKey] || [];
    const p99s = xs.p99_by_lead[leadKey] || [];
    const trip3x = xs.trip3x_by_lead[leadKey] || [];
    const frozenSpans = computeFrozenSpans(xs.steps, xs.window_frozen);

    const shapes = [
      ...frozenSpans.map(([x0, x1]) => ({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0,
        x1,
        y0: 0,
        y1: 1,
        fillcolor: COLORS.crimsonFill,
        line: { width: 0 },
      })),
      ...eventMarkerLines(xs.shock_events, "dot"),
    ];

    const annotations = [];
    if (frozenSpans.length > 0) {
      const [fx0, fx1] = frozenSpans[frozenSpans.length - 1];
      const frzLabel = cal.window_frozen
        ? `Window FROZEN (${cal.steps_frozen} / ${cal.freeze_timeout})`
        : `50-Step Window Freeze Protected P99`;
      annotations.push({
        xref: "x",
        yref: "paper",
        x: (fx0 + fx1) * 0.5,
        y: 0.98,
        yanchor: "top",
        text: frzLabel,
        showarrow: false,
        bgcolor: "rgba(136, 19, 55, 0.86)",
        borderpad: 2,
        font: { family: FONT_MONO, size: 10.5, color: "#FFE4E6" },
      });
    }

    const maxErrY = Math.max(2.0, ...errs, ...trip3x) * 1.14;

    window.Plotly.react(
      "chart-xray-errors",
      [
        {
          x: xs.steps,
          y: errs,
          type: "scatter",
          mode: "lines",
          name: `Norm Error e(h=${xrayLead})`,
          line: { color: COLORS.cyan, width: 2.2 },
          fill: "tozeroy",
          fillcolor: "rgba(56, 189, 248, 0.08)",
          hovertemplate: `e(h=${xrayLead}) t=%{x}: <b>%{y:.2f}</b><extra></extra>`,
        },
        {
          x: xs.steps,
          y: p99s,
          type: "scatter",
          mode: "lines",
          name: "Rolling P99",
          line: { color: COLORS.amber, width: 1.9, dash: "dash" },
          hovertemplate: "Rolling P99 t=%{x}: <b>%{y:.2f}</b><extra></extra>",
        },
        {
          x: xs.steps,
          y: trip3x,
          type: "scatter",
          mode: "lines",
          name: "3× P99 Instant Trip",
          line: { color: COLORS.crimson, width: 1.8, dash: "dot" },
          hovertemplate: "3× P99 Trip t=%{x}: <b>%{y:.2f}</b><extra></extra>",
        },
      ],
      {
        paper_bgcolor: COLORS.card,
        plot_bgcolor: COLORS.plotBg,
        margin: { t: 24, r: 12, b: 28, l: 46 },
        font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
        legend: {
          orientation: "h",
          x: 0,
          y: 1.16,
          font: { size: 11.5, color: COLORS.subtext },
          bgcolor: "rgba(0,0,0,0)",
        },
        xaxis: {
          gridcolor: COLORS.grid,
          zeroline: false,
          tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
        },
        yaxis: {
          gridcolor: COLORS.grid,
          zeroline: false,
          range: [0, maxErrY],
          title: { text: "Norm Residual", font: { size: 11, color: COLORS.subtext } },
          tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
        },
        shapes,
        annotations,
      },
      PLOT_CONFIG
    );
  }

  function renderXrayDecisionTrace(dt) {
    document.getElementById("xray-trace-badge").textContent = `Step ${dt.step} · Zone Z${dt.zone_id}`;
    const dq = dt.demand_and_queue;
    const tf = dt.trusted_forecast;
    const ab = dt.aci_safety_buffer;
    const ea = dt.eta_arrival_credit;
    const fm = dt.fairness_and_mcf;

    const leadSeqStr =
      tf.earned_horizon > 0
        ? `h=1..${tf.earned_horizon}: [${tf.lead_forecasts
            .slice(0, tf.earned_horizon)
            .map((v) => v.toFixed(1))
            .join(", ")}]`
        : `persistence @ ${dq.observed_demand.toFixed(1)}`;

    const rows = [
      {
        stage: "1. Demand & Queue",
        math: `Obs ${dq.observed_demand.toFixed(1)} req + Queue ${dq.waiting_queue.toFixed(1)} req = ${dq.immediate_workload.toFixed(1)} req`,
        hero: false,
      },
      {
        stage: "2. Trusted Forecast",
        math: `H = ${tf.earned_horizon}/${tf.h_max} (${leadSeqStr}) → ${tf.discounted_rate.toFixed(2)} req/step`,
        hero: false,
      },
      {
        stage: "3. ACI Safety Buffer",
        math: `+${ab.buffer_requests.toFixed(2)} req (τ=${ab.tau_steps}) → ${ab.gross_vehicle_need.toFixed(2)} gross vans`,
        hero: false,
      },
      {
        stage: "4. ETA Arrival Credit (D5)",
        math: `ETA[1..4]=[${ea.arrivals_by_eta.join(",")}] → −${ea.credited_capacity_vans.toFixed(2)} credit → ${ea.stage1_continuous_target.toFixed(2)} Stage 1`,
        hero: false,
      },
      {
        stage: "5. 20% Floor + MCF (D2, D4)",
        math: `Floor ${fm.pre_rounding_floor_vans.toFixed(2)} · Hamilton → Target ${fm.hamilton_integer_target} vans (idle ${fm.zone_idle_before}, +${fm.inbound_vans}/−${fm.outbound_vans})`,
        hero: true,
      },
    ];

    const stepsEl = document.getElementById("xray-trace-steps");
    stepsEl.replaceChildren();
    for (const r of rows) {
      const rowEl = document.createElement("div");
      rowEl.setAttribute("role", "listitem");
      rowEl.className = r.hero ? "trace-row trace-row-hero" : "trace-row";

      const stEl = document.createElement("div");
      stEl.className = "trace-stage";
      stEl.textContent = r.stage;

      const mEl = document.createElement("div");
      mEl.className = "trace-math mono";
      mEl.textContent = r.math;
      mEl.title = r.math;

      rowEl.append(stEl, mEl);
      stepsEl.appendChild(rowEl);
    }

    const expEl = document.getElementById("xray-trace-explain");
    expEl.replaceChildren();
    const lines = dt.explanation_lines || [dt.explanation || ""];
    for (const ln of lines) {
      const p = document.createElement("p");
      p.className = "trace-explain-line";
      p.textContent = ln;
      expEl.appendChild(p);
    }
  }

  function renderXrayView(state) {
    if (!state || !state.trust_xray) return;
    const xr = state.trust_xray;
    const xs = xr.series;
    const cs = xr.cold_start;
    const cal = xr.calibration;
    const aci = xr.aci;

    syncXrayZonePills(state.focus_zone);
    syncXrayLeadPills();

    // Top bar zone status summary
    const statusEl = document.getElementById("xray-zone-status");
    const calStr = cal.window_frozen
      ? `FROZEN (${cal.steps_frozen}/${cal.freeze_timeout})`
      : "Calibration ACTIVE";
    statusEl.textContent = `Zone Z${xr.zone_id} · H = ${cs.earned_horizon} / ${cs.h_max} · ${calStr}`;
    statusEl.className =
      "meta-pill mono " +
      (cal.window_frozen
        ? "pill-crimson"
        : cs.earned_horizon >= cs.h_max
        ? "pill-cyan"
        : "pill-amber");

    // Panel 1: Cold-start strip + Multi-Lead Forecasts (h = 1, 3, 5)
    document.getElementById("xray-coldstart-badge").textContent =
      `H(0) = 0 → Earned H = ${cs.earned_horizon} / ${cs.h_max}`;
    const stripEl = document.getElementById("xray-coldstart-strip");
    stripEl.replaceChildren();
    for (const ld of cs.leads) {
      const chip = document.createElement("div");
      const stateCls = ld.trusted
        ? "matured-trusted"
        : ld.matured < ld.required
        ? "warming"
        : "tripped";
      chip.className = `coldstart-chip ${stateCls}`;
      chip.title = `Lead h=${ld.lead}: ${ld.matured}/${ld.required} cold-start residuals matured (${ld.window_samples} total calibration samples)`;
      const left = document.createElement("span");
      left.textContent = `h=${ld.lead}`;
      const right = document.createElement("span");
      right.textContent = `${ld.matured}/${ld.required} matured`;
      chip.append(left, right);
      stripEl.appendChild(chip);
    }

    if (typeof window.Plotly !== "undefined") {
      const fc1 = xs.forecasts_by_lead["1"] || [];
      const fc3 = xs.forecasts_by_lead["3"] || [];
      const fc5 = xs.forecasts_by_lead["5"] || [];

      window.Plotly.react(
        "chart-xray-forecasts",
        [
          {
            x: xs.steps,
            y: xs.observed_demand,
            type: "scatter",
            mode: "lines",
            name: "Actual Demand",
            line: { color: COLORS.bright, width: 2.0 },
            hovertemplate: "Actual (Obs) t=%{x}: <b>%{y:.2f} req</b><extra></extra>",
          },
          {
            x: xs.steps,
            y: fc1,
            type: "scatter",
            mode: "lines",
            name: "RLS h = 1",
            line: { color: COLORS.cyan, width: 1.9 },
            hovertemplate: "RLS h=1 t=%{x}: <b>%{y:.2f} req</b><extra></extra>",
          },
          {
            x: xs.steps,
            y: fc3,
            type: "scatter",
            mode: "lines",
            name: "RLS h = 3",
            line: { color: COLORS.amber, width: 1.7, dash: "dash" },
            hovertemplate: "RLS h=3 t=%{x}: <b>%{y:.2f} req</b><extra></extra>",
          },
          {
            x: xs.steps,
            y: fc5,
            type: "scatter",
            mode: "lines",
            name: "RLS h = 5",
            line: { color: COLORS.slate, width: 1.7, dash: "dot" },
            hovertemplate: "RLS h=5 t=%{x}: <b>%{y:.2f} req</b><extra></extra>",
          },
        ],
        {
          paper_bgcolor: COLORS.card,
          plot_bgcolor: COLORS.plotBg,
          margin: { t: 22, r: 12, b: 26, l: 44 },
          font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
          legend: {
            orientation: "h",
            x: 0,
            y: 1.18,
            font: { size: 11.5, color: COLORS.subtext },
            bgcolor: "rgba(0,0,0,0)",
          },
          xaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            rangemode: "tozero",
            title: { text: "Req / step", font: { size: 11, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          shapes: eventMarkerLines(xs.shock_events, "dot"),
        },
        PLOT_CONFIG
      );

      // Panel 2: Normalized Error vs Rolling P99 & 3x Trip
      renderXrayErrorChart(state);

      // Panel 3: Lag-by-Lag Horizon Recovery & ACI Safety Buffer
      document.getElementById("xray-aci-badge").textContent =
        `Target: 90% empirical coverage (${aci.zone_empirical_coverage_pct.toFixed(1)}% live)`;
      const frozenSpans = computeFrozenSpans(xs.steps, xs.window_frozen);
      const maxBuf = Math.max(1.5, ...(xs.aci_buffer || [0])) * 1.22;

      window.Plotly.react(
        "chart-xray-horizon-aci",
        [
          {
            x: xs.steps,
            y: xs.earned_horizon,
            type: "scatter",
            mode: "lines",
            name: `Earned H(t) [0..${xr.h_max}]`,
            yaxis: "y",
            line: { color: COLORS.cyan, width: 2.3, shape: "hv" },
            fill: "tozeroy",
            fillcolor: COLORS.cyanFill,
            hovertemplate: "Earned H t=%{x}: <b>%{y}</b><extra></extra>",
          },
          {
            x: xs.steps,
            y: xs.aci_buffer,
            type: "scatter",
            mode: "lines",
            name: `ACI Buffer (+req, τ=${aci.tau_steps})`,
            yaxis: "y2",
            line: { color: COLORS.emerald, width: 2.1 },
            fill: "tozeroy",
            fillcolor: COLORS.emeraldFill,
            hovertemplate: "ACI Buffer t=%{x}: <b>+%{y:.2f} req</b><extra></extra>",
          },
        ],
        {
          paper_bgcolor: COLORS.card,
          plot_bgcolor: COLORS.plotBg,
          margin: { t: 22, r: 12, b: 28, l: 46 },
          font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
          legend: {
            orientation: "h",
            x: 0,
            y: 1.17,
            font: { size: 11.5, color: COLORS.subtext },
            bgcolor: "rgba(0,0,0,0)",
          },
          xaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          yaxis: {
            domain: [0.50, 1.0],
            range: [-0.3, xr.h_max + 0.5],
            tickvals: [0, 1, 2, 3, 4, 5],
            gridcolor: COLORS.grid,
            zeroline: false,
            title: { text: "H(t)", font: { size: 11, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          yaxis2: {
            domain: [0.0, 0.39],
            range: [0, maxBuf],
            gridcolor: COLORS.grid,
            zeroline: false,
            title: { text: "+ACI", font: { size: 11, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          shapes: [
            ...frozenSpans.map(([x0, x1]) => ({
              type: "rect",
              xref: "x",
              yref: "paper",
              x0,
              x1,
              y0: 0,
              y1: 1,
              fillcolor: COLORS.crimsonFill,
              line: { width: 0 },
            })),
            ...eventMarkerLines(xs.shock_events, "dot"),
          ],
          annotations: [
            {
              xref: "paper",
              yref: "paper",
              x: 0.99,
              y: 0.37,
              xanchor: "right",
              yanchor: "top",
              text: "Target: 90% empirical coverage",
              showarrow: false,
              bgcolor: "rgba(12, 15, 22, 0.85)",
              borderpad: 2,
              font: { family: FONT_MONO, size: 10.5, color: "#6EE7B7" },
            },
          ],
        },
        PLOT_CONFIG
      );
    }

    // Panel 4: Live 5-Stage Pipeline Trace + Plain-English Explanation
    renderXrayDecisionTrace(xr.decision_trace);
  }

  function renderState(state) {
    latestState = state;
    renderHeaderAndKpis(state);
    renderCityMap(state);
    renderTrustGateCard(state);
    if (activeView === "live") {
      renderLiveCharts(state);
    } else if (activeView === "xray") {
      renderXrayView(state);
    }
  }

  // --------------------------------------------------- TAB 3: Benchmark Evidence
  function baseProofLayout(extra = {}) {
    return {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 24, r: 12, b: 36, l: 50 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 11.5 },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_UI, size: 11.5, color: COLORS.subtext },
      },
      yaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
      },
      ...extra,
    };
  }

  function barColorFor(ctrl) {
    if (ctrl === "HORIZON-MCF") return COLORS.cyan;
    if (ctrl === "CUSUMReset") return COLORS.amber;
    if (ctrl === "ProportionalMCF") return "#CBD5E1";
    if (ctrl === "ProportionalGreedy") return COLORS.slate;
    if (ctrl === "Fixed-H5") return COLORS.slateMid;
    return COLORS.slateDim;
  }

  function renderStressCharts(ev) {
    if (typeof window.Plotly === "undefined" || !ev || !ev.stress_analysis) return;
    const st = ev.stress_analysis;
    if (!st.available) return;

    const plotRegime = (divId, regimeObj, yMinFloor) => {
      if (!regimeObj || !regimeObj.bars || regimeObj.bars.length === 0) return;
      const x = regimeObj.bars.map((b) => b.label);
      const y = regimeObj.bars.map((b) => b.post_shock_fulfilment_pct);
      const ci = regimeObj.bars.map((b) => b.post_shock_ci95_pct);
      const slopes = regimeObj.bars.map((b) => b.queue_slope_mean);
      const minVal = Math.min(...y.map((v, i) => v - ci[i]));
      const lowY = Math.max(0, Math.min(yMinFloor, Math.floor(minVal - 0.8)));

      window.Plotly.react(
        divId,
        [
          {
            type: "bar",
            x,
            y,
            customdata: slopes,
            marker: { color: regimeObj.bars.map((b) => barColorFor(b.controller)) },
            error_y: { type: "data", array: ci, color: COLORS.bright, thickness: 1.2, width: 3 },
            text: y.map((v) => `<b>${v.toFixed(2)}%</b>`),
            textposition: "outside",
            cliponaxis: false,
            textfont: { family: FONT_MONO, size: 10.5, color: COLORS.bright },
            hovertemplate:
              "<b>%{x}</b><br>Post-shock fulfilment: <b>%{y:.2f}%</b><br>Queue slope: %{customdata:.3f} req/step<extra></extra>",
          },
        ],
        baseProofLayout({
          title: {
            text: `${regimeObj.label} (Post-Shock %)`,
            x: 0.02,
            font: { size: 11.5, color: COLORS.subtext },
          },
          margin: { t: 28, r: 10, b: 60, l: 46 },
          xaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            automargin: true,
            tickangle: -25,
            tickfont: { family: FONT_UI, size: 10.5, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [lowY, 100.8],
            ticksuffix: "%",
            tickfont: { family: FONT_MONO, size: 11, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    };

    plotRegime("chart-proof-stress-inv", st.regimes.tight_spatial_inversion, 94.0);
    plotRegime("chart-proof-stress-stale", st.regimes.stale_forecaster_shock, 98.2);
  }

  function updateProofBottomLeftMode(mode) {
    proofBottomLeftMode = mode;
    const isScaling = mode === "scaling";
    document.getElementById("btn-mode-scaling").classList.toggle("active", isScaling);
    document.getElementById("btn-mode-stress").classList.toggle("active", !isScaling);
    document.getElementById("wrap-proof-scaling").classList.toggle("hidden", !isScaling);
    document.getElementById("wrap-proof-stress").classList.toggle("hidden", isScaling);

    const badgeEl = document.getElementById("badge-proof-scale");
    if (evidenceData) {
      if (isScaling && evidenceData.scalability && evidenceData.scalability.available) {
        badgeEl.textContent = `${evidenceData.scalability.conservation_violations} Conservation Violations`;
        badgeEl.className = "meta-pill pill-emerald mono";
      } else if (!isScaling && evidenceData.stress_analysis && evidenceData.stress_analysis.available) {
        const st = evidenceData.stress_analysis;
        badgeEl.textContent = `${st.stale_h0_within_10_steps}/${st.n_seeds} H→0 Fallback · ${st.invariant_violations} Violations`;
        badgeEl.className = "meta-pill pill-cyan mono";
        renderStressCharts(evidenceData);
      }
    }
    window.requestAnimationFrame(resizeVisiblePlots);
  }

  function renderProofView(ev) {
    if (!ev) return;

    // 1. Top 4 Headline Cards
    const headlinesEl = document.getElementById("proof-headlines");
    headlinesEl.replaceChildren();
    for (const h of ev.headlines) {
      const card = document.createElement("div");
      card.className = `headline-pill accent-${h.accent}`;
      const title = document.createElement("div");
      title.className = "headline-title";
      title.textContent = h.title;
      const sub = document.createElement("div");
      sub.className = "headline-sub";
      sub.textContent = h.sub;
      card.append(title, sub);
      headlinesEl.appendChild(card);
    }

    if (typeof window.Plotly === "undefined") return;

    // 2. Chart 1: Shock Queue Slope + ProportionalMCF Ablation
    const qCtrl = ev.shock_queue_control;
    if (qCtrl.available) {
      document.getElementById("badge-proof-slope").textContent =
        `${qCtrl.ratio_vs_propmcf.toFixed(1)}× vs PropMCF · ${qCtrl.ratio_vs_greedy.toFixed(1)}× vs Greedy`;
      const x = qCtrl.bars.map((b) => b.label);
      const y = qCtrl.bars.map((b) => b.mean);
      const ci = qCtrl.bars.map((b) => b.ci95);
      const cols = qCtrl.bars.map((b) => barColorFor(b.controller));
      const topY = Math.max(...y.map((v, i) => v + ci[i]), 0.05) * 1.28;

      window.Plotly.react(
        "chart-proof-slope",
        [
          {
            type: "bar",
            x,
            y,
            marker: { color: cols },
            error_y: { type: "data", array: ci, color: COLORS.bright, thickness: 1.3, width: 3 },
            text: y.map((v) => `<b>${v.toFixed(4)}</b>`),
            textposition: "outside",
            cliponaxis: false,
            textfont: { family: FONT_MONO, size: 11.5, color: COLORS.bright },
            hovertemplate: "<b>%{x}</b>: %{y:.4f} req/step<extra></extra>",
          },
        ],
        baseProofLayout({
          margin: { t: 24, r: 12, b: 42, l: 50 },
          xaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            automargin: true,
            tickfont: { family: FONT_UI, size: 11, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, topY],
            title: {
              text: "Queue Drift Slope (req/step · ↓ better)",
              font: { size: 11.5, color: COLORS.subtext },
            },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    // 3. Chart 2: Shock Recovery % & 5k-Step False Alarms (5.06×)
    const recFa = ev.recovery_and_false_alarms;
    if (recFa.available) {
      const hmRec = recFa.recovery_bars.find((b) => b.controller === "HORIZON-MCF");
      const recPctStr = hmRec ? `${hmRec.recovery_pct.toFixed(0)}% Recovery` : "Shock Recovery";
      document.getElementById("badge-proof-rec").textContent =
        `${recPctStr} · ${recFa.false_alarm_ratio_vs_cusum.toFixed(2)}× Fewer False Alarms`;

      const rx = recFa.recovery_bars.map((b) => b.label);
      const ry = recFa.recovery_bars.map((b) => b.recovery_pct);
      const rSteps = recFa.recovery_bars.map((b) => b.mean_recovery_steps);
      window.Plotly.react(
        "chart-proof-recovery",
        [
          {
            type: "bar",
            x: rx,
            y: ry,
            customdata: rSteps,
            marker: { color: recFa.recovery_bars.map((b) => barColorFor(b.controller)) },
            text: ry.map((v) => `<b>${v.toFixed(0)}%</b>`),
            textposition: "outside",
            cliponaxis: false,
            textfont: { family: FONT_MONO, size: 10.5, color: COLORS.bright },
            hovertemplate:
              "<b>%{x}</b>: %{y:.1f}% recovered<br>Mean steps (recovered): %{customdata:.1f}<extra></extra>",
          },
        ],
        baseProofLayout({
          title: {
            text: "Shock Recovery % (↑ Better)",
            x: 0.02,
            font: { size: 11.5, color: COLORS.subtext },
          },
          margin: { t: 28, r: 8, b: 56, l: 44 },
          xaxis: {
            gridcolor: COLORS.grid,
            zeroline: false,
            automargin: true,
            tickangle: -25,
            tickfont: { family: FONT_UI, size: 10.5, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, 95],
            ticksuffix: "%",
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );

      const fx = recFa.false_alarm_bars.map((b) => b.label);
      const fy = recFa.false_alarm_bars.map((b) => b.false_alarm_pct);
      const fci = recFa.false_alarm_bars.map((b) => b.ci95_pct);
      const fTop = Math.max(...fy.map((v, i) => v + fci[i]), 0.2) * 1.32;
      window.Plotly.react(
        "chart-proof-fa",
        [
          {
            type: "bar",
            x: fx,
            y: fy,
            marker: { color: recFa.false_alarm_bars.map((b) => barColorFor(b.controller)) },
            error_y: { type: "data", array: fci, color: COLORS.bright, thickness: 1.3, width: 3 },
            text: fy.map((v) => `<b>${v.toFixed(2)}%</b>`),
            textposition: "outside",
            cliponaxis: false,
            textfont: { family: FONT_MONO, size: 11.5, color: COLORS.bright },
            hovertemplate: "<b>%{x}</b>: %{y:.3f}% false-alarm rate<extra></extra>",
          },
        ],
        baseProofLayout({
          title: {
            text: "5k-Step False Alarms (↓ Better)",
            x: 0.02,
            font: { size: 11.5, color: COLORS.subtext },
          },
          margin: { t: 28, r: 8, b: 34, l: 48 },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, fTop],
            ticksuffix: "%",
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    // 4. Chart 3A: Real-Time Scalability (N = 8..100) + Chart 3B: Adversarial Stress
    const sc = ev.scalability;
    if (sc.available) {
      window.Plotly.react(
        "chart-proof-scaling",
        [
          {
            x: sc.num_zones,
            y: sc.stage1_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Stage 1 Planner p95",
            line: { color: COLORS.emerald, width: 2.1 },
            marker: { size: 7, color: COLORS.emerald },
          },
          {
            x: sc.num_zones,
            y: sc.stage2_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Stage 2 OR-Tools MCF p95",
            line: { color: COLORS.amber, width: 2.1 },
            marker: { size: 7, symbol: "diamond", color: COLORS.amber },
          },
          {
            x: sc.num_zones,
            y: sc.total_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Total p95 Latency",
            line: { color: COLORS.cyan, width: 2.5 },
            marker: { size: 8, symbol: "square", color: COLORS.cyan },
          },
        ],
        baseProofLayout({
          margin: { t: 26, r: 14, b: 38, l: 50 },
          legend: {
            orientation: "h",
            x: 0,
            y: 1.16,
            font: { size: 11.5, color: COLORS.subtext },
            bgcolor: "rgba(0,0,0,0)",
          },
          xaxis: {
            gridcolor: COLORS.grid,
            title: { text: "City Zones N (6 vans / zone)", font: { size: 11.5, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            rangemode: "tozero",
            title: { text: "p95 Latency (ms)", font: { size: 11.5, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    renderStressCharts(ev);
    updateProofBottomLeftMode(proofBottomLeftMode);

    // 5. Card 4: Calibration & Scientific Honesty (21 / 23 PASS)
    const cal = ev.calibration_and_honesty;
    if (cal.available) {
      document.getElementById("badge-proof-honesty").textContent =
        `${cal.overall_coverage_pct.toFixed(1)}% ACI · ${cal.phases_passed} / ${cal.phases_total} Phases PASS`;
      document.getElementById("audit-pass-count").textContent =
        `${cal.phases_passed} / ${cal.phases_total} PASS`;
      document.getElementById("proof-honesty-note").textContent = cal.honesty_note;

      const stripEl = document.getElementById("proof-phase-strip");
      stripEl.replaceChildren();
      for (const ph of cal.phase_strip) {
        const cell = document.createElement("div");
        cell.className = ph.passed ? "phase-cell" : "phase-cell miss";
        cell.title = `${ph.scenario} · ${ph.phase} vs ${ph.best_fixed_h}: ${ph.mean_diff_pp >= 0 ? "+" : ""}${ph.mean_diff_pp.toFixed(2)} pp (${ph.passed ? "PASS" : "MISS"})`;
        stripEl.appendChild(cell);
      }

      if (cal.by_scenario.length > 0) {
        const sx = cal.by_scenario.map((r) => r.label);
        const sy = cal.by_scenario.map((r) => r.mean_pct);
        const sci = cal.by_scenario.map((r) => r.ci95_pct);
        window.Plotly.react(
          "chart-proof-aci",
          [
            {
              type: "bar",
              x: sx,
              y: sy,
              marker: { color: "rgba(56, 189, 248, 0.82)" },
              error_y: { type: "data", array: sci, color: COLORS.bright, thickness: 1.2, width: 3 },
              text: sy.map((v) => `<b>${v.toFixed(1)}%</b>`),
              textposition: "outside",
              cliponaxis: false,
              textfont: { family: FONT_MONO, size: 11.5, color: COLORS.bright },
              hovertemplate: "<b>%{x}</b>: %{y:.2f}% empirical ACI coverage<extra></extra>",
            },
          ],
          baseProofLayout({
            title: {
              text: "Empirical ACI Coverage Across All 6 Regimes vs. 90.0% Target",
              x: 0.01,
              font: { size: 11.5, color: COLORS.subtext },
            },
            margin: { t: 26, r: 12, b: 28, l: 50 },
            yaxis: {
              gridcolor: COLORS.grid,
              range: [88.0, 92.4],
              ticksuffix: "%",
              tickfont: { family: FONT_MONO, size: 11.5, color: COLORS.subtext },
            },
            shapes: [
              {
                type: "line",
                xref: "paper",
                yref: "y",
                x0: 0,
                x1: 1,
                y0: cal.target_coverage_pct,
                y1: cal.target_coverage_pct,
                line: { color: COLORS.emerald, width: 1.8, dash: "dash" },
              },
            ],
          }),
          PLOT_CONFIG
        );
      }
    }
  }

  // --------------------------------------------------- Interactive & Guided Story Handlers
  async function selectFocusZone(zoneId) {
    exitGuidedStory();
    await runLockedAction(async () => {
      const state = await apiCall("/api/config", "POST", { focus_zone: zoneId });
      renderState(state);
    });
  }

  function activateViewDOM(nextView) {
    activeView = nextView;
    const isLive = nextView === "live";
    const isXray = nextView === "xray";
    const isProof = nextView === "proof";

    if (isProof && isPlaying) {
      setPlaying(false);
    }

    if (isXray || isProof) {
      for (const ctaId of ["btn-inspect-xray", "tab-proof"]) {
        const ctaEl = document.getElementById(ctaId);
        if (ctaEl) ctaEl.classList.remove("story-cta-glow");
      }
    }

    for (const [id, active] of [
      ["tab-live", isLive],
      ["tab-xray", isXray],
      ["tab-proof", isProof],
    ]) {
      const tabEl = document.getElementById(id);
      tabEl.classList.toggle("active", active);
      tabEl.setAttribute("aria-selected", String(active));
    }

    // Context-aware header & Guided Story Strip
    document.getElementById("stage-remote").classList.toggle("hidden", isProof);
    document.getElementById("evidence-provenance").classList.toggle("hidden", !isProof);
    document.getElementById("narrative-banner").classList.toggle("hidden", isProof);

    document.getElementById("view-live").classList.toggle("hidden", !isLive);
    document.getElementById("view-xray").classList.toggle("hidden", !isXray);
    document.getElementById("view-proof").classList.toggle("hidden", !isProof);
  }

  async function switchView(nextView) {
    activateViewDOM(nextView);
    const isLive = nextView === "live";
    const isXray = nextView === "xray";
    const isProof = nextView === "proof";

    if (isProof) {
      if (!evidenceData) {
        await runLockedAction(async () => {
          evidenceData = await apiCall("/api/evidence");
        });
      }
      window.requestAnimationFrame(() => {
        renderProofView(evidenceData);
        resizeVisiblePlots();
      });
    } else if (isXray && latestState) {
      window.requestAnimationFrame(() => {
        renderXrayView(latestState);
        resizeVisiblePlots();
      });
    } else if (isLive && latestState) {
      window.requestAnimationFrame(() => {
        renderLiveCharts(latestState);
        resizeVisiblePlots();
      });
    }
  }

  async function runStoryBeat(beatNum) {
    setPlaying(false);
    await runLockedAction(async () => {
      const switchedFromOtherTab = activeView !== "live";
      if (switchedFromOtherTab) {
        activateViewDOM("live");
      }

      if (beatNum === 1) {
        manualDirty = false;
        let state = await apiCall("/api/preset", "POST", {
          preset: "story_calm",
          playback: false,
        });
        if (state.baseline_name !== "ProportionalGreedy") {
          state = await apiCall("/api/config", "POST", {
            baseline: "ProportionalGreedy",
            focus_zone: 0,
          });
        }
        applyStoryBeatUI(1);
        renderState(state);
      } else if (beatNum === 2) {
        manualDirty = false;
        let state = await apiCall("/api/preset", "POST", {
          preset: "story_shock",
          playback: true,
        });
        if (state.baseline_name !== "ProportionalGreedy") {
          state = await apiCall("/api/config", "POST", {
            baseline: "ProportionalGreedy",
            focus_zone: 0,
          });
        }
        applyStoryBeatUI(2);
        renderState(state);
        setPlaying(true, 152, STORY_BEATS[2].stepDelayMs, STORY_BEATS[2].stepDelayMs);
      } else if (beatNum === 3) {
        const canContinue =
          latestState &&
          latestState.scenario === "shock" &&
          latestState.seed === 42 &&
          !manualDirty &&
          latestState.step >= 148 &&
          latestState.step < 170;

        if (canContinue) {
          let state = latestState;
          if (state.baseline_name !== "ProportionalGreedy" || state.focus_zone !== 0) {
            state = await apiCall("/api/config", "POST", {
              baseline: "ProportionalGreedy",
              focus_zone: 0,
            });
          }
          applyStoryBeatUI(3);
          renderState(state);
          setPlaying(true, 170, STORY_BEATS[3].stepDelayMs, STORY_BEATS[3].stepDelayMs);
        } else {
          manualDirty = false;
          let state = await apiCall("/api/preset", "POST", {
            preset: "story_reroute",
            playback: true,
          });
          if (state.baseline_name !== "ProportionalGreedy") {
            state = await apiCall("/api/config", "POST", {
              baseline: "ProportionalGreedy",
              focus_zone: 0,
            });
          }
          applyStoryBeatUI(3);
          renderState(state);
          setPlaying(true, 170, STORY_BEATS[3].stepDelayMs, STORY_BEATS[3].stepDelayMs);
        }
      } else if (beatNum === 4) {
        manualDirty = false;
        let state = await apiCall("/api/preset", "POST", {
          preset: "story_spike",
          playback: true,
        });
        if (state.baseline_name !== "ProportionalGreedy") {
          state = await apiCall("/api/config", "POST", {
            baseline: "ProportionalGreedy",
            focus_zone: 0,
          });
        }
        applyStoryBeatUI(4);
        renderState(state);
        setPlaying(true, 106, STORY_BEATS[4].stepDelayMs, STORY_BEATS[4].stepDelayMs);
      }

      if (switchedFromOtherTab) {
        window.requestAnimationFrame(resizeVisiblePlots);
      }
    });
  }

  function resizeVisiblePlots() {
    if (typeof window.Plotly === "undefined") return;
    let ids = [];
    if (activeView === "live") {
      ids = ["chart-queue-race", "chart-trust-gate"];
    } else if (activeView === "xray") {
      ids = ["chart-xray-forecasts", "chart-xray-errors", "chart-xray-horizon-aci"];
    } else {
      ids = [
        "chart-proof-slope",
        "chart-proof-recovery",
        "chart-proof-fa",
        ...(proofBottomLeftMode === "scaling"
          ? ["chart-proof-scaling"]
          : ["chart-proof-stress-inv", "chart-proof-stress-stale"]),
        "chart-proof-aci",
      ];
    }
    for (const id of ids) {
      const node = document.getElementById(id);
      if (node && node.data) {
        window.Plotly.Plots.resize(node);
      }
    }
  }

  function bindControls() {
    btnPlay.addEventListener("click", () => {
      const nextPlay = !isPlaying;
      exitGuidedStory();
      setPlaying(nextPlay, null, 160);
    });

    document.querySelectorAll("#speed-pills .speed-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        setPlaybackSpeed(btn.dataset.speed);
      });
    });

    btnStep1.addEventListener("click", () => {
      setPlaying(false);
      exitGuidedStory();
      runLockedAction(async () => {
        const state = await apiCall("/api/step", "POST", { steps: 1 });
        renderState(state);
      });
    });

    btnShock.addEventListener("click", () => {
      const wasPlaying = isPlaying;
      setPlaying(false);
      manualDirty = true;
      exitGuidedStory();
      runLockedAction(async () => {
        const targetZone = latestState ? latestState.focus_zone : 0;
        const state = await apiCall("/api/inject", "POST", {
          kind: "shock",
          zone: targetZone,
          factor: 5.0,
          steps: 2,
        });
        renderState(state);
        if (wasPlaying && !state.done) {
          setPlaying(true, null);
        }
      });
    });

    btnSpike.addEventListener("click", () => {
      const wasPlaying = isPlaying;
      setPlaying(false);
      manualDirty = true;
      exitGuidedStory();
      runLockedAction(async () => {
        const targetZone = latestState ? latestState.focus_zone : 0;
        const state = await apiCall("/api/inject", "POST", {
          kind: "spike",
          zone: targetZone,
          factor: 4.0,
          steps: 2,
        });
        renderState(state);
        if (wasPlaying && !state.done) {
          setPlaying(true, null);
        }
      });
    });

    btnReset.addEventListener("click", () => {
      setPlaying(false);
      manualDirty = false;
      exitGuidedStory();
      lastStoryBeat = 0;
      runLockedAction(async () => {
        const state = await apiCall("/api/reset", "POST", { preset: "calm" });
        renderState(state);
      });
    });

    document.querySelectorAll(".story-pill[data-beat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const beatNum = Number(btn.dataset.beat);
        if (beatNum >= 1 && beatNum <= 4) {
          runStoryBeat(beatNum);
        }
      });
    });

    if (btnStoryNext) {
      btnStoryNext.addEventListener("click", () => {
        const baseBeat = activeStoryBeat !== null ? activeStoryBeat : lastStoryBeat;
        const nextBeat = baseBeat >= 1 && baseBeat <= 3 ? baseBeat + 1 : 1;
        runStoryBeat(nextBeat);
      });
    }

    selectBaseline.addEventListener("change", () => {
      const wasPlaying = isPlaying;
      setPlaying(false);
      exitGuidedStory();
      runLockedAction(async () => {
        const state = await apiCall("/api/config", "POST", {
          baseline: selectBaseline.value,
        });
        renderState(state);
        if (wasPlaying) {
          setPlaying(true, null);
        }
      });
    });

    document.getElementById("tab-live").addEventListener("click", () => switchView("live"));
    document.getElementById("tab-xray").addEventListener("click", () => switchView("xray"));
    document.getElementById("tab-proof").addEventListener("click", () => switchView("proof"));

    document.getElementById("btn-inspect-xray").addEventListener("click", () => switchView("xray"));
    document.getElementById("btn-back-map").addEventListener("click", () => switchView("live"));

    document.getElementById("btn-mode-scaling").addEventListener("click", () => {
      updateProofBottomLeftMode("scaling");
    });
    document.getElementById("btn-mode-stress").addEventListener("click", () => {
      updateProofBottomLeftMode("stress");
    });

    window.addEventListener("resize", () => {
      window.requestAnimationFrame(resizeVisiblePlots);
    });
  }

  async function init() {
    buildStaticGrid();
    buildPersistentZoneNodes();
    buildXraySelectors();
    setPlaybackSpeed("0.5");
    bindControls();
    window.requestAnimationFrame(animateVehicles);
    await runLockedAction(async () => {
      const [state, ev] = await Promise.all([
        apiCall("/api/state"),
        apiCall("/api/evidence"),
      ]);
      evidenceData = ev;
      if (
        state.scenario === "shock" &&
        state.seed === 42 &&
        state.step === 45 &&
        state.baseline_name === "ProportionalGreedy"
      ) {
        applyStoryBeatUI(1);
      } else {
        activeStoryBeat = null;
        lastStoryBeat = 0;
        clearSpotlightsOnly();
        document.querySelectorAll(".story-pill[data-beat]").forEach((btn) => {
          btn.classList.remove("active");
        });
      }
      renderState(state);
    });
  }

  init();
})();
