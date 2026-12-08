/* HORIZON-MCF Offline Single-Screen Finals Prototype Controller */
(() => {
  "use strict";

  const COLORS = {
    canvas: "#070B14",
    card: "#0F172A",
    plotBg: "#0A101E",
    border: "#1E293B",
    grid: "rgba(148, 163, 184, 0.11)",
    text: "#E2E8F0",
    subtext: "#CBD5E1",
    bright: "#F8FAFC",
    muted: "#94A3B8",
    cyan: "#00E5FF",
    cyanFill: "rgba(0, 229, 255, 0.11)",
    emerald: "#10B981",
    amber: "#F59E0B",
    crimson: "#EF4444",
    rival: "#FB7185",
    slate: "#94A3B8",
    violet: "#8B5CF6",
  };

  const FONT_UI = "'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif";
  const FONT_MONO = "'Cascadia Mono', 'Consolas', monospace";
  const PLOT_CONFIG = { displayModeBar: false, displaylogo: false, responsive: true };

  // SVG topology geometry (viewBox 760 × 520)
  const HUB_X = 380;
  const HUB_Y = 252;
  const RING_RADIUS = 180;
  const NODE_RADIUS = 31;
  const TRUST_ARC_RADIUS = 40;
  const FOCUS_HALO_RADIUS = 48;

  const ZONE_POSITIONS = Array.from({ length: 8 }, (_, i) => {
    const angle = (-90 + i * 45) * (Math.PI / 180);
    return {
      x: HUB_X + RING_RADIUS * Math.cos(angle),
      y: HUB_Y + RING_RADIUS * Math.sin(angle),
      angle,
    };
  });

  // Runtime state
  let latestState = null;
  let evidenceData = null;
  let evidenceRendered = false;
  let activeView = "live";
  let activePreset = "calm";
  let isPlaying = false;
  let autoPauseStep = null;
  let playTimer = null;
  let stepInFlight = false;
  let activeVehicleCurves = [];

  // DOM elements
  const svgEl = document.getElementById("city-map");
  const svgNS = svgEl.namespaceURI;
  const gGrid = document.getElementById("svg-grid");
  const gTransfers = document.getElementById("svg-transfers");
  const gVehicles = document.getElementById("svg-vehicles");
  const gFlowCallout = document.getElementById("svg-flow-callout");
  const gZones = document.getElementById("svg-zones");

  const btnPlay = document.getElementById("btn-play");
  const playIcon = document.getElementById("play-icon");
  const playLabel = document.getElementById("play-label");
  const btnStep1 = document.getElementById("btn-step-1");
  const btnStep10 = document.getElementById("btn-step-10");
  const btnShock = document.getElementById("btn-shock");
  const btnSpike = document.getElementById("btn-spike");
  const btnReset = document.getElementById("btn-reset");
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
          stroke: "rgba(30, 41, 59, 0.35)",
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
          stroke: "rgba(30, 41, 59, 0.35)",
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
        stroke: "rgba(51, 65, 85, 0.45)",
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
          stroke: "rgba(30, 41, 59, 0.45)",
          "stroke-width": 1,
        })
      );
    }
  }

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

  // --------------------------------------------------- Playback engine
  function setPlaying(nextPlaying, stopAt = null) {
    isPlaying = Boolean(nextPlaying);
    autoPauseStep = isPlaying ? stopAt : null;
    if (playTimer !== null) {
      clearTimeout(playTimer);
      playTimer = null;
    }
    btnPlay.classList.toggle("playing", isPlaying);
    playIcon.textContent = isPlaying ? "❚❚" : "▸";
    playLabel.textContent = isPlaying ? "Pause" : "Play";
    if (isPlaying) {
      scheduleNextTick(60);
    }
  }

  function scheduleNextTick(delayMs = 220) {
    if (!isPlaying) return;
    playTimer = window.setTimeout(async () => {
      if (!isPlaying || stepInFlight) return;
      if (latestState && latestState.done) {
        setPlaying(false);
        return;
      }
      if (autoPauseStep !== null && latestState && latestState.step >= autoPauseStep) {
        setPlaying(false);
        return;
      }
      stepInFlight = true;
      try {
        const state = await apiCall("/api/step", "POST", { steps: 1 });
        renderState(state);
        if (state.done || (autoPauseStep !== null && state.step >= autoPauseStep)) {
          setPlaying(false);
          return;
        }
      } catch (err) {
        console.error(err);
        setPlaying(false);
        return;
      } finally {
        stepInFlight = false;
      }
      scheduleNextTick(220);
    }, delayMs);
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

    // Trim endpoints cleanly outside the 5-segment Trust Ring
    const trimStart = TRUST_ARC_RADIUS + 8;
    const trimEnd = TRUST_ARC_RADIUS + 10;
    const p0 = { x: pA.x + ux * trimStart, y: pA.y + uy * trimStart };
    const p2 = { x: pB.x - ux * trimEnd, y: pB.y - uy * trimEnd };

    const mx = (p0.x + p2.x) * 0.5;
    const my = (p0.y + p2.y) * 0.5;
    // Perpendicular offset bowed gently so bidirectional lanes separate cleanly
    const nx = -uy;
    const ny = ux;
    const isOpposite = Math.abs(origin - dest) === 4;
    const bow = isOpposite ? 72 : 28;
    const pc = { x: mx + nx * bow, y: my + ny * bow };

    // True midpoint on quadratic Bézier at t = 0.5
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
    // Central Fleet Hub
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

    // Dedicated sleek inline top-route pill in map header (zero SVG node collision)
    const topRouteEl = document.getElementById("map-top-route-badge");
    if (state.transfers.length > 0) {
      const topTr = state.transfers[0];
      const trVanWord = topTr.count === 1 ? "van" : "vans";
      topRouteEl.textContent = `Z${topTr.origin} → Z${topTr.dest} · ${topTr.count} ${trVanWord} · τ=${topTr.eta}`;
      topRouteEl.classList.remove("hidden");
    } else {
      topRouteEl.textContent = "";
      topRouteEl.classList.add("hidden");
    }

    // Active MCF Transfers + Vehicle Animation Curves
    gTransfers.replaceChildren();
    gFlowCallout.replaceChildren();
    const nextCurves = [];

    state.transfers.forEach((tr, idx) => {
      const curve = computeTransferCurve(tr.origin, tr.dest);
      const width = Math.min(4.4, 1.8 + tr.count * 0.42);
      const pathD =
        `M ${curve.p0.x.toFixed(1)} ${curve.p0.y.toFixed(1)} ` +
        `Q ${curve.pc.x.toFixed(1)} ${curve.pc.y.toFixed(1)} ` +
        `${curve.p2.x.toFixed(1)} ${curve.p2.y.toFixed(1)}`;

      gTransfers.appendChild(
        createSvg("path", {
          d: pathD,
          fill: "none",
          stroke: COLORS.cyan,
          "stroke-width": width.toFixed(2),
          "stroke-opacity": idx === 0 ? "0.92" : "0.62",
          "marker-end": "url(#mcf-arrow)",
          filter: "url(#glow-cyan)",
        })
      );

      const dotCount = Math.min(3, Math.max(1, Math.ceil(tr.count / 2)));
      nextCurves.push({
        ...curve,
        dotCount,
        speed: 0.72 / Math.max(1, tr.eta * 0.65),
        radius: idx === 0 ? 4.4 : 3.6,
      });
    });

    activeVehicleCurves = nextCurves;
    rebuildVehicleDots();

    // 8 Zone Nodes + 5-Segment Circular Trust Rings
    gZones.replaceChildren();
    const postWarmup = state.step >= 25;

    for (const zone of state.zones) {
      const pos = ZONE_POSITIONS[zone.id];
      const isFocus = zone.id === state.focus_zone;
      const grp = createSvg("g", {
        class: "zone-group",
        "data-zone": zone.id,
      });
      grp.addEventListener("click", () => selectFocusZone(zone.id));

      // Subtle hover ring
      grp.appendChild(
        createSvg("circle", {
          cx: pos.x.toFixed(1),
          cy: pos.y.toFixed(1),
          r: FOCUS_HALO_RADIUS,
          fill: "none",
          stroke: "rgba(248, 250, 252, 0.45)",
          "stroke-width": 1.5,
          class: "zone-hover-ring",
        })
      );

      // Selected Focus Zone white outer ring
      if (isFocus) {
        grp.appendChild(
          createSvg("circle", {
            cx: pos.x.toFixed(1),
            cy: pos.y.toFixed(1),
            r: FOCUS_HALO_RADIUS,
            fill: "none",
            stroke: COLORS.bright,
            "stroke-width": 2.2,
          })
        );
      }

      // 5-Segment Circular Trust Ring (h = 1..5)
      for (let h = 1; h <= 5; h += 1) {
        const startDeg = -90 + (h - 1) * 72 + 6;
        const endDeg = startDeg + 60;
        const earned = h <= zone.horizon;
        let segStroke = "#1E293B";
        let segFilter = "";
        if (earned) {
          segStroke = COLORS.cyan;
          segFilter = "url(#glow-cyan)";
        } else if (zone.window_frozen || postWarmup) {
          segStroke = h === zone.horizon + 1 ? COLORS.crimson : "rgba(239, 68, 68, 0.48)";
          if (h === zone.horizon + 1) segFilter = "url(#glow-crimson)";
        }
        const arcAttrs = {
          d: describeArc(pos.x, pos.y, TRUST_ARC_RADIUS, startDeg, endDeg),
          fill: "none",
          stroke: segStroke,
          "stroke-width": 5.4,
          "stroke-linecap": "round",
        };
        if (segFilter) arcAttrs.filter = segFilter;
        grp.appendChild(createSvg("path", arcAttrs));
      }

      // Inner Zone Circle colored by load_level
      let nodeFill = "#091D19";
      let nodeStroke = COLORS.emerald;
      let nodeFilter = "";
      if (zone.load_level === "high") {
        nodeFill = "#2A0E15";
        nodeStroke = COLORS.crimson;
        nodeFilter = "url(#glow-crimson)";
      } else if (zone.load_level === "medium") {
        nodeFill = "#241A09";
        nodeStroke = COLORS.amber;
      }

      const circleAttrs = {
        cx: pos.x.toFixed(1),
        cy: pos.y.toFixed(1),
        r: NODE_RADIUS,
        fill: nodeFill,
        stroke: nodeStroke,
        "stroke-width": zone.load_level === "high" ? 2.4 : 1.9,
      };
      if (nodeFilter) circleAttrs.filter = nodeFilter;
      grp.appendChild(createSvg("circle", circleAttrs));

      // Zone ID + Earned Horizon H=k inside node (projector-ready 15px / 12px)
      const zLabel = createSvg("text", {
        x: pos.x.toFixed(1),
        y: (pos.y - 4.5).toFixed(1),
        "text-anchor": "middle",
        fill: COLORS.bright,
        "font-family": FONT_UI,
        "font-size": "15",
        "font-weight": "700",
      });
      zLabel.textContent = `Z${zone.id}`;
      grp.appendChild(zLabel);

      const hColor =
        zone.horizon >= 5 ? COLORS.cyan : zone.horizon >= 3 ? COLORS.amber : COLORS.crimson;
      const hLabel = createSvg("text", {
        x: pos.x.toFixed(1),
        y: (pos.y + 13).toFixed(1),
        "text-anchor": "middle",
        fill: hColor,
        "font-family": FONT_MONO,
        "font-size": "12",
        "font-weight": "700",
      });
      hLabel.textContent = `H=${zone.horizon}`;
      grp.appendChild(hLabel);

      // Clean Queue Badge next to node (12px bold, clear of ring and FROZEN pill)
      const side = zone.id >= 5 ? -1 : 1;
      const qx = pos.x + side * 78;
      const qy = pos.y - 8;
      let qStroke = "#475569";
      let qTextCol = COLORS.subtext;
      let qFill = "#0B1220";
      if (zone.queue >= 10) {
        qStroke = COLORS.crimson;
        qTextCol = "#FCA5A5";
        qFill = "rgba(127, 29, 29, 0.56)";
      } else if (zone.queue >= 3) {
        qStroke = COLORS.amber;
        qTextCol = "#FDE68A";
        qFill = "rgba(120, 53, 15, 0.48)";
      }

      const qStr = `Q: ${zone.queue}`;
      const qW = Math.max(50, qStr.length * 7.6 + 14);
      grp.appendChild(
        createSvg("rect", {
          x: (qx - qW / 2).toFixed(1),
          y: (qy - 11).toFixed(1),
          width: qW.toFixed(1),
          height: 22,
          rx: 11,
          fill: qFill,
          stroke: qStroke,
          "stroke-width": 1.2,
        })
      );
      const qTxt = createSvg("text", {
        x: qx.toFixed(1),
        y: (qy + 4.2).toFixed(1),
        "text-anchor": "middle",
        fill: qTextCol,
        "font-family": FONT_MONO,
        "font-size": "12",
        "font-weight": "700",
      });
      qTxt.textContent = qStr;
      grp.appendChild(qTxt);

      // Crisp crimson FROZEN pill directly beneath frozen zone
      if (zone.window_frozen) {
        const fy = pos.y + 57;
        grp.appendChild(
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
        grp.appendChild(fTxt);
      }

      gZones.appendChild(grp);
    }
  }

  // 60fps requestAnimationFrame Vehicle Glider
  let vehicleNodes = [];

  function rebuildVehicleDots() {
    gVehicles.replaceChildren();
    vehicleNodes = [];
    for (const curve of activeVehicleCurves) {
      for (let k = 0; k < curve.dotCount; k += 1) {
        const halo = createSvg("circle", {
          r: (curve.radius * 2.1).toFixed(1),
          fill: "rgba(0, 229, 255, 0.24)",
        });
        const core = createSvg("circle", {
          r: curve.radius.toFixed(1),
          fill: "#E0FCFF",
          stroke: COLORS.cyan,
          "stroke-width": 1.4,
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
    const tSec = nowMs * 0.001;
    for (const item of vehicleNodes) {
      const { p0, pc, p2, speed } = item.curve;
      const t = (tSec * speed + item.phaseOffset) % 1.0;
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

  // --------------------------------------------------- KPIs, Ladder & Live Charts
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

  function renderHeaderAndKpis(state) {
    document.getElementById("step-counter").textContent =
      `Step ${state.step} / ${state.max_steps}`;

    const phaseLabel = state.phase_label.toUpperCase();
    const tone =
      state.phase_tone ||
      (phaseLabel.includes("SHOCK")
        ? "crimson"
        : phaseLabel.includes("SPIKE")
        ? "violet"
        : phaseLabel.includes("TRUST GATE")
        ? "amber"
        : "emerald");

    const phaseBadge = document.getElementById("phase-badge");
    phaseBadge.textContent = phaseLabel;
    phaseBadge.className = `phase-badge phase-${tone} mono`;

    const dot = document.getElementById("narrative-dot");
    dot.className = `narrative-dot ${tone}`;

    document.getElementById("narrative-text").textContent = state.narrative;
    document.getElementById("decision-chip").textContent =
      `OR-Tools MCF · ${state.decision_ms.toFixed(2)} ms`;

    if (selectBaseline.value !== state.baseline_name) {
      selectBaseline.value = state.baseline_name;
    }

    const rivalLabel = shortRivalName(state.baseline_name);

    // 3 Plain-English KPIs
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
    hBadge.className = "meta-pill mono " + (
      fz.horizon >= state.h_max
        ? "pill-cyan"
        : fz.horizon >= 3
        ? "pill-amber"
        : "pill-crimson"
    );

    const calBadge = document.getElementById("gate-cal-badge");
    if (fz.window_frozen) {
      calBadge.textContent = `CALIBRATION FROZEN (${fz.steps_frozen}/${state.freeze_timeout})`;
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
      const cls = item.trusted
        ? "lead-block trusted"
        : item.is_cutoff
        ? "lead-block cutoff"
        : "lead-block distrusted";
      block.className = cls;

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

      const metric = document.createElement("div");
      metric.className = "lead-metric mono";
      metric.textContent = `${item.error_norm.toFixed(2)} / ${item.p99_threshold.toFixed(2)}`;

      block.append(top, verdict, metric);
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

  function renderLiveCharts(state) {
    if (typeof window.Plotly === "undefined") return;
    const s = state.series;
    const events = s.shock_events || [];

    // 1) Top-Right Hero Chart: Diverging Waiting Queue Over Time
    const queueShapes = events.map((ev) => ({
      type: "line",
      xref: "x",
      yref: "paper",
      x0: ev.step,
      x1: ev.step,
      y0: 0,
      y1: 1,
      line: {
        color: ev.kind === "spike" ? COLORS.violet : COLORS.crimson,
        width: 1.7,
        dash: "dash",
      },
    }));

    const queueAnnotations = events.map((ev) => ({
      xref: "x",
      yref: "paper",
      x: ev.step,
      y: 0.98,
      yanchor: "top",
      text: ev.label,
      showarrow: false,
      bgcolor: "rgba(7, 11, 20, 0.86)",
      borderpad: 2,
      font: {
        family: FONT_MONO,
        size: 11,
        color: ev.kind === "spike" ? "#C4B5FD" : "#FCA5A5",
      },
    }));

    const queueTraces = [
      {
        x: s.steps,
        y: s.baseline_queue,
        type: "scatter",
        mode: "lines",
        name: state.baseline_name,
        line: { color: COLORS.rival, width: 2.1, dash: "dash" },
        hovertemplate: `${state.baseline_name} t=%{x}: <b>%{y:.0f} req</b><extra></extra>`,
      },
      {
        x: s.steps,
        y: s.horizon_queue,
        type: "scatter",
        mode: "lines",
        name: "HORIZON-MCF",
        line: { color: COLORS.cyan, width: 2.6 },
        fill: "tozeroy",
        fillcolor: COLORS.cyanFill,
        hovertemplate: "HORIZON-MCF t=%{x}: <b>%{y:.0f} req</b><extra></extra>",
      },
    ];

    const maxQ = Math.max(12, ...s.horizon_queue, ...s.baseline_queue);
    const queueLayout = {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 28, r: 12, b: 30, l: 46 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 12 },
      title: {
        text: "Waiting Queue Over Time (requests · ↓ lower is better)",
        x: 0.01,
        xanchor: "left",
        font: { size: 12.5, color: COLORS.subtext },
      },
      legend: {
        orientation: "h",
        x: 1,
        xanchor: "right",
        y: 1.16,
        font: { size: 12, color: COLORS.subtext },
        bgcolor: "rgba(0,0,0,0)",
      },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
      },
      yaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        range: [0, maxQ * 1.16],
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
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
        fillcolor: "rgba(239, 68, 68, 0.16)",
        line: { width: 0 },
      })),
      ...events.map((ev) => ({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: ev.step,
        x1: ev.step,
        y0: 0,
        y1: 1,
        line: {
          color: ev.kind === "spike" ? COLORS.violet : COLORS.crimson,
          width: 1.4,
          dash: "dot",
        },
      })),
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
        bgcolor: "rgba(127, 29, 29, 0.78)",
        borderpad: 2,
        font: { family: FONT_MONO, size: 11, color: "#FECACA" },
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
        line: { color: COLORS.bright, width: 1.9 },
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
        line: { color: COLORS.emerald, width: 2.3, shape: "hv" },
        fill: "tozeroy",
        fillcolor: "rgba(16, 185, 129, 0.14)",
        hovertemplate: "Earned H t=%{x}: <b>%{y}</b><extra></extra>",
      },
    ];

    const gateLayout = {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 24, r: 12, b: 28, l: 44 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 12 },
      legend: {
        orientation: "h",
        x: 0,
        y: 1.17,
        font: { size: 12, color: COLORS.subtext },
        bgcolor: "rgba(0,0,0,0)",
      },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
      },
      yaxis: {
        domain: [0.43, 1.0],
        gridcolor: COLORS.grid,
        zeroline: false,
        title: { text: "Req", font: { size: 11.5, color: COLORS.subtext } },
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
      },
      yaxis2: {
        domain: [0.0, 0.32],
        range: [-0.3, state.h_max + 0.5],
        tickvals: [0, 3, 5],
        gridcolor: COLORS.grid,
        zeroline: false,
        title: { text: "H(t)", font: { size: 11.5, color: COLORS.subtext } },
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
      },
      shapes: gateShapes,
      annotations: gateAnnotations,
    };

    window.Plotly.react("chart-trust-gate", gateTraces, gateLayout, PLOT_CONFIG);
  }

  function renderState(state) {
    latestState = state;
    renderHeaderAndKpis(state);
    renderCityMap(state);
    renderTrustGateCard(state);
    if (activeView === "live") {
      renderLiveCharts(state);
    }
  }

  // --------------------------------------------------- View 2: 30-Seed Proof
  function baseProofLayout(extra = {}) {
    return {
      paper_bgcolor: COLORS.card,
      plot_bgcolor: COLORS.plotBg,
      margin: { t: 24, r: 12, b: 36, l: 50 },
      font: { family: FONT_UI, color: COLORS.subtext, size: 12 },
      xaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_UI, size: 12, color: COLORS.subtext },
      },
      yaxis: {
        gridcolor: COLORS.grid,
        zeroline: false,
        tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
      },
      ...extra,
    };
  }

  function barColorFor(ctrl) {
    if (ctrl === "HORIZON-MCF") return COLORS.cyan;
    if (ctrl === "CUSUMReset") return COLORS.amber;
    if (ctrl === "ProportionalMCF") return "#60A5FA";
    if (ctrl === "ProportionalGreedy") return COLORS.rival;
    return "#64748B";
  }

  function renderProofView(ev) {
    // 1. Top 4 Headline Pills (crisp, non-truncating)
    const headlinesEl = document.getElementById("proof-headlines");
    headlinesEl.replaceChildren();
    for (const h of ev.headlines) {
      const card = document.createElement("div");
      card.className = `headline-pill accent-${h.accent}`;
      const title = document.createElement("div");
      title.className = "headline-title";
      title.textContent = h.title.replace("100% Win Rate vs Greedy", "100% Win vs Greedy");
      const sub = document.createElement("div");
      sub.className = "headline-sub";
      sub.textContent = h.sub;
      card.append(title, sub);
      headlinesEl.appendChild(card);
    }

    if (typeof window.Plotly === "undefined") return;

    // 2. Chart 1: Shock Queue Slope
    const qCtrl = ev.shock_queue_control;
    if (qCtrl.available) {
      document.getElementById("badge-proof-slope").textContent =
        `${qCtrl.ratio_vs_greedy.toFixed(1)}× Lower vs Greedy · ${qCtrl.ratio_vs_propmcf.toFixed(1)}× vs PropMCF`;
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
            textfont: { family: FONT_MONO, size: 12, color: COLORS.bright, weight: 700 },
            hovertemplate: "<b>%{x}</b>: %{y:.4f} req/step<extra></extra>",
          },
        ],
        baseProofLayout({
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, topY],
            title: { text: "Queue Drift Slope (req/step · ↓ better)", font: { size: 12, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    // 3. Chart 2: Shock Recovery % & 5k-Step False Alarms
    const recFa = ev.recovery_and_false_alarms;
    if (recFa.available) {
      const hmRec = recFa.recovery_bars.find((b) => b.controller === "HORIZON-MCF");
      const recPctStr = hmRec ? `${hmRec.recovery_pct.toFixed(0)}% Recovery` : "Shock Recovery";
      document.getElementById("badge-proof-rec").textContent =
        `${recPctStr} · ${recFa.false_alarm_ratio_vs_cusum.toFixed(2)}× Fewer False Alarms`;

      const rx = recFa.recovery_bars.map((b) => b.label);
      const ry = recFa.recovery_bars.map((b) => b.recovery_pct);
      window.Plotly.react(
        "chart-proof-recovery",
        [
          {
            type: "bar",
            x: rx,
            y: ry,
            marker: { color: recFa.recovery_bars.map((b) => barColorFor(b.controller)) },
            text: ry.map((v) => `<b>${v.toFixed(0)}%</b>`),
            textposition: "outside",
            cliponaxis: false,
            textfont: { family: FONT_MONO, size: 12, color: COLORS.bright, weight: 700 },
            hovertemplate: "<b>%{x}</b>: %{y:.1f}% recovered<extra></extra>",
          },
        ],
        baseProofLayout({
          title: { text: "Shock Recovery % (↑ Better)", x: 0.02, font: { size: 12, color: COLORS.subtext } },
          margin: { t: 30, r: 8, b: 34, l: 44 },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, 95],
            ticksuffix: "%",
            tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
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
            textfont: { family: FONT_MONO, size: 12, color: COLORS.bright, weight: 700 },
            hovertemplate: "<b>%{x}</b>: %{y:.2f}% false-alarm rate<extra></extra>",
          },
        ],
        baseProofLayout({
          title: { text: "5k-Step False Alarms (↓ Better)", x: 0.02, font: { size: 12, color: COLORS.subtext } },
          margin: { t: 30, r: 8, b: 34, l: 48 },
          yaxis: {
            gridcolor: COLORS.grid,
            range: [0, fTop],
            ticksuffix: "%",
            tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    // 4. Chart 3: Real-Time Scalability (N = 8..100)
    const sc = ev.scalability;
    if (sc.available) {
      document.getElementById("badge-proof-scale").textContent =
        `${sc.conservation_violations} Conservation Violations`;
      window.Plotly.react(
        "chart-proof-scaling",
        [
          {
            x: sc.num_zones,
            y: sc.stage1_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Stage 1 Planner p95",
            line: { color: COLORS.emerald, width: 2.2 },
            marker: { size: 7, color: COLORS.emerald },
          },
          {
            x: sc.num_zones,
            y: sc.stage2_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Stage 2 OR-Tools MCF p95",
            line: { color: COLORS.amber, width: 2.2 },
            marker: { size: 7, symbol: "diamond", color: COLORS.amber },
          },
          {
            x: sc.num_zones,
            y: sc.total_p95_ms,
            type: "scatter",
            mode: "lines+markers",
            name: "Total p95 Latency",
            line: { color: COLORS.cyan, width: 2.6 },
            marker: { size: 8, symbol: "square", color: COLORS.cyan },
          },
        ],
        baseProofLayout({
          margin: { t: 28, r: 14, b: 40, l: 50 },
          legend: {
            orientation: "h",
            x: 0,
            y: 1.16,
            font: { size: 12, color: COLORS.subtext },
            bgcolor: "rgba(0,0,0,0)",
          },
          xaxis: {
            gridcolor: COLORS.grid,
            title: { text: "City Zones N (6 vans / zone)", font: { size: 12, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
          },
          yaxis: {
            gridcolor: COLORS.grid,
            rangemode: "tozero",
            title: { text: "p95 Latency (ms)", font: { size: 12, color: COLORS.subtext } },
            tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
          },
        }),
        PLOT_CONFIG
      );
    }

    // 5. Card 4: Calibration & Scientific Honesty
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
              marker: { color: "rgba(0, 229, 255, 0.78)" },
              error_y: { type: "data", array: sci, color: COLORS.bright, thickness: 1.2, width: 3 },
              text: sy.map((v) => `<b>${v.toFixed(1)}%</b>`),
              textposition: "outside",
              cliponaxis: false,
              textfont: { family: FONT_MONO, size: 12, color: COLORS.bright, weight: 700 },
              hovertemplate: "<b>%{x}</b>: %{y:.2f}% empirical ACI coverage<extra></extra>",
            },
          ],
          baseProofLayout({
            title: {
              text: "Empirical ACI Coverage Across All 6 Regimes vs. 90.0% Target",
              x: 0.01,
              font: { size: 12, color: COLORS.subtext },
            },
            margin: { t: 28, r: 12, b: 30, l: 50 },
            yaxis: {
              gridcolor: COLORS.grid,
              range: [88.0, 92.4],
              ticksuffix: "%",
              tickfont: { family: FONT_MONO, size: 12, color: COLORS.subtext },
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

    evidenceRendered = true;
  }

  // --------------------------------------------------- Interactive Handlers
  async function selectFocusZone(zoneId) {
    const state = await apiCall("/api/config", "POST", { focus_zone: zoneId });
    renderState(state);
  }

  function highlightPresetPill(presetName) {
    activePreset = presetName;
    document.querySelectorAll(".pill-btn[data-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === presetName);
    });
  }

  async function switchView(nextView) {
    activeView = nextView;
    const isLive = nextView === "live";
    if (!isLive && isPlaying) {
      setPlaying(false);
    }
    document.getElementById("tab-live").classList.toggle("active", isLive);
    document.getElementById("tab-live").setAttribute("aria-selected", String(isLive));
    document.getElementById("tab-proof").classList.toggle("active", !isLive);
    document.getElementById("tab-proof").setAttribute("aria-selected", String(!isLive));

    document.getElementById("narrative-banner").classList.toggle("hidden", !isLive);
    document.getElementById("view-live").classList.toggle("hidden", !isLive);
    document.getElementById("view-proof").classList.toggle("hidden", isLive);

    if (!isLive) {
      if (!evidenceData) {
        evidenceData = await apiCall("/api/evidence");
      }
      window.requestAnimationFrame(() => {
        renderProofView(evidenceData);
        resizeVisiblePlots();
      });
    } else if (latestState) {
      window.requestAnimationFrame(() => {
        renderLiveCharts(latestState);
        resizeVisiblePlots();
      });
    }
  }

  function resizeVisiblePlots() {
    if (typeof window.Plotly === "undefined") return;
    const ids =
      activeView === "live"
        ? ["chart-queue-race", "chart-trust-gate"]
        : [
            "chart-proof-slope",
            "chart-proof-recovery",
            "chart-proof-fa",
            "chart-proof-scaling",
            "chart-proof-aci",
          ];
    for (const id of ids) {
      const node = document.getElementById(id);
      if (node && node.data) {
        window.Plotly.Plots.resize(node);
      }
    }
  }

  function bindControls() {
    btnPlay.addEventListener("click", () => {
      setPlaying(!isPlaying, null);
    });

    btnStep1.addEventListener("click", async () => {
      setPlaying(false);
      highlightPresetPill("");
      const state = await apiCall("/api/step", "POST", { steps: 1 });
      renderState(state);
    });

    btnStep10.addEventListener("click", async () => {
      setPlaying(false);
      highlightPresetPill("");
      const state = await apiCall("/api/step", "POST", { steps: 10 });
      renderState(state);
    });

    btnShock.addEventListener("click", async () => {
      const wasPlaying = isPlaying;
      setPlaying(false);
      highlightPresetPill("");
      const targetZone = latestState ? latestState.focus_zone : 0;
      const state = await apiCall("/api/inject", "POST", {
        kind: "shock",
        zone: targetZone,
        factor: 5.0,
        steps: 2,
      });
      renderState(state);
      if (wasPlaying) {
        setPlaying(true, null);
      }
    });

    btnSpike.addEventListener("click", async () => {
      const wasPlaying = isPlaying;
      setPlaying(false);
      highlightPresetPill("");
      const targetZone = latestState ? latestState.focus_zone : 0;
      const state = await apiCall("/api/inject", "POST", {
        kind: "spike",
        zone: targetZone,
        factor: 4.0,
        steps: 2,
      });
      renderState(state);
      if (wasPlaying) {
        setPlaying(true, null);
      }
    });

    btnReset.addEventListener("click", async () => {
      setPlaying(false);
      highlightPresetPill("calm");
      const state = await apiCall("/api/reset", "POST", { preset: "calm" });
      renderState(state);
    });

    document.querySelectorAll(".pill-btn[data-preset]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const preset = btn.dataset.preset;
        setPlaying(false);
        highlightPresetPill(preset);
        if (activeView !== "live") {
          await switchView("live");
        }
        // Shock Demo jumps to t = 147 (3 steps pre-shock) and auto-plays 25 steps to t = 172!
        if (preset === "shock_demo") {
          const state = await apiCall("/api/preset", "POST", {
            preset: "shock_demo",
            playback: true,
          });
          renderState(state);
          setPlaying(true, 172);
        } else {
          const state = await apiCall("/api/preset", "POST", {
            preset,
            playback: false,
          });
          renderState(state);
        }
      });
    });

    selectBaseline.addEventListener("change", async () => {
      const wasPlaying = isPlaying;
      const savedStop = autoPauseStep;
      setPlaying(false);
      const state = await apiCall("/api/config", "POST", {
        baseline: selectBaseline.value,
      });
      renderState(state);
      if (wasPlaying) {
        setPlaying(true, savedStop);
      }
    });

    document.getElementById("tab-live").addEventListener("click", () => switchView("live"));
    document.getElementById("tab-proof").addEventListener("click", () => switchView("proof"));
    window.addEventListener("resize", () => {
      window.requestAnimationFrame(resizeVisiblePlots);
    });
  }

  async function init() {
    buildStaticGrid();
    bindControls();
    window.requestAnimationFrame(animateVehicles);
    try {
      const [state, ev] = await Promise.all([
        apiCall("/api/state"),
        apiCall("/api/evidence"),
      ]);
      evidenceData = ev;
      renderState(state);
    } catch (err) {
      console.error("Initialization error:", err);
    }
  }

  init();
})();
