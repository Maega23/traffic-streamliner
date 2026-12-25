/**
 * Main Dashboard Coordinator: navigation, Overview KPIs, Simulation configuration/controls,
 * non-overlapping state polling, Starvation/Green-Wave panels, and real-time charts.
 */
(function (global) {
  "use strict";

  const api = global.TrafficAPI;

  const state = {
    section: "overview",
    health: null,
    config: null,
    schedulers: null,
    scenarios: null,
    topology: null,
    activeRunId: null,
    activeRun: null,
    lastSnapshot: null,
    lastMetrics: null,
    liveHistory: [],
    poller: null,
    busyAction: false,
    selectionSeq: 0,
  };

  function showGlobalError(msg) {
    const region = document.getElementById("global-alert-region");
    if (!region) return;
    while (region.firstChild) region.removeChild(region.firstChild);
    if (!msg) return;
    const dismiss = api.el("button", {
      type: "button",
      className: "btn btn-secondary btn-sm",
      textContent: "Dismiss",
      onClick: () => showGlobalError(""),
    });
    region.appendChild(api.el("div", { className: "inline-error", style: "display:flex;justify-content:space-between;align-items:center;gap:10px;" }, [
      api.el("span", { textContent: msg }),
      dismiss,
    ]));
  }

  function setSimFormError(msg) {
    const box = document.getElementById("sim-form-error");
    if (!box) return;
    if (!msg) {
      box.textContent = "";
      box.classList.add("hidden");
    } else {
      box.textContent = msg;
      box.classList.remove("hidden");
    }
  }

  function switchSection(sectionName) {
    state.section = sectionName;
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${sectionName}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      const isMatch = btn.getAttribute("data-section") === sectionName;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-selected", isMatch ? "true" : "false");
    });

    const titles = {
      overview: ["System Overview", "Real-time control telemetry & persisted run summary"],
      simulation: ["Traffic Simulation & Control", "Interactive queue stage, controller lifecycle & real-time analytics"],
      detection: ["Vehicle Detection & Density", "YOLOv8 tracking samples & VIDEO / ESTIMATED lane observations"],
      comparison: ["Algorithm Comparison", "Asynchronous identical-trace multi-scheduler evaluation"],
      history: ["Run History & Audits", "Persisted runs, events, completeness warnings & JSON/CSV exports"],
    };
    const t = titles[sectionName] || ["Traffic Streamliner", ""];
    document.getElementById("topbar-title").textContent = t[0];
    document.getElementById("topbar-subtitle").textContent = t[1];

    // Mobile drawer auto-close
    document.getElementById("sidebar-nav").classList.remove("open");

    // Polling hygiene across navigation
    if (sectionName !== "comparison" && global.ComparisonPanel) {
      global.ComparisonPanel.stopPolling();
    } else if (sectionName === "comparison" && global.ComparisonPanel) {
      global.ComparisonPanel.resumeIfActive();
    }
    if (sectionName === "history" && global.HistoryPanel) {
      global.HistoryPanel.refreshList();
    }
    if (sectionName === "detection" && global.DetectionPanel) {
      global.DetectionPanel.refreshVideoRuns();
    }

    // Resume live simulation poller only when viewing Overview or Simulation and run is RUNNING
    if ((sectionName === "overview" || sectionName === "simulation") && state.activeRun && state.activeRun.status === "RUNNING") {
      ensureSimPolling();
    } else if (state.poller) {
      state.poller.stop();
    }
  }

  function syncTopbar() {
    const r = state.activeRun;
    const ridEl = document.getElementById("top-run-id");
    const stEl = document.getElementById("top-run-status");
    const clkEl = document.getElementById("top-sim-clock");
    const provEl = document.getElementById("top-provenance");

    if (!r) {
      ridEl.textContent = "None";
      stEl.textContent = "IDLE";
      stEl.className = "state-badge state-none";
      clkEl.textContent = "0.0s";
      return;
    }

    ridEl.textContent = r.run_id;
    stEl.textContent = r.status;
    stEl.className = `state-badge state-${r.status}`;
    const simTime = state.lastSnapshot ? state.lastSnapshot.current_sim_time_sec : r.current_sim_time_sec;
    clkEl.textContent = `${Number(simTime || 0).toFixed(1)}s / ${Number(r.duration_sec || 0).toFixed(0)}s`;

    const isVid = r.source_type === "video";
    provEl.textContent = isVid ? "VIDEO / ESTIMATED" : "SIMULATION / MEASURED";
    provEl.className = `provenance-badge ${isVid ? "provenance-video" : "provenance-sim"}`;
  }

  function syncLifecycleButtons() {
    const r = state.activeRun;
    const st = r ? r.status : null;
    const isActiveSess = Boolean(r && r.session_active !== false);
    const busy = state.busyAction;

    document.getElementById("btn-create-run").disabled = busy;
    document.getElementById("btn-start-run").disabled = busy || !isActiveSess || st !== "CREATED";
    document.getElementById("btn-pause-run").disabled = busy || !isActiveSess || st !== "RUNNING";
    document.getElementById("btn-resume-run").disabled = busy || !isActiveSess || st !== "PAUSED";
    document.getElementById("btn-step-run").disabled = busy || !isActiveSess || (st !== "CREATED" && st !== "PAUSED");
    document.getElementById("btn-stop-run").disabled = busy || !isActiveSess || (st !== "CREATED" && st !== "RUNNING" && st !== "PAUSED");
    document.getElementById("btn-reset-run").disabled = busy || !r || st === "RUNNING";
  }

  function syncConfigConstraints() {
    const runType = document.getElementById("cfg-run-type").value;
    const algo = document.getElementById("cfg-algorithm").value;
    const scenSel = document.getElementById("cfg-scenario");

    if (state.scenarios) {
      const list = state.scenarios[runType] || [];
      const prev = scenSel.value;
      while (scenSel.firstChild) scenSel.removeChild(scenSel.firstChild);
      list.forEach((sc) => scenSel.appendChild(api.el("option", { value: sc, textContent: sc })));
      if (list.includes(prev)) scenSel.value = prev;
    }

    const isMulti = runType === "multi_intersection";
    const isHybrid = algo === "hybrid";
    const isAdaptiveAlgo = algo === "hybrid" || algo === "fcfs" || algo === "priority";

    const coordEl = document.getElementById("cfg-coordination");
    const spillEl = document.getElementById("cfg-spillback");
    const gwEl = document.getElementById("cfg-greenwave");
    const adaptiveDtEl = document.getElementById("cfg-adaptive-dt");

    coordEl.disabled = !(isMulti && isHybrid);
    spillEl.disabled = !(isMulti && isHybrid);
    gwEl.disabled = !(isMulti && isHybrid);
    if (!isMulti || !isHybrid) {
      coordEl.checked = false;
      spillEl.checked = false;
      gwEl.checked = false;
    }
    document.getElementById("wrap-cfg-coord").classList.toggle("disabled", coordEl.disabled);
    document.getElementById("wrap-cfg-spillback").classList.toggle("disabled", spillEl.disabled);
    document.getElementById("wrap-cfg-greenwave").classList.toggle("disabled", gwEl.disabled);

    adaptiveDtEl.disabled = !isAdaptiveAlgo;

    const noteEl = document.getElementById("cfg-constraint-note");
    if (noteEl) {
      if (!isMulti) {
        noteEl.textContent = "Multi-intersection coordination flags are disabled in single-intersection mode.";
      } else if (!isHybrid) {
        noteEl.textContent = `${algo} runs independently without Hybrid coordination; Fixed-Time/Round Robin commit full phase greens without adaptive decision cadence.`;
      } else {
        noteEl.textContent = "Hybrid coordinated mode active on 2×2 network; spillback & green-wave controls enabled.";
      }
    }
  }

  function renderOverview() {
    const empty = document.getElementById("overview-empty-state");
    const content = document.getElementById("overview-content");
    const r = state.activeRun;
    if (!r) {
      empty.classList.remove("hidden");
      content.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    content.classList.remove("hidden");

    const snap = state.lastSnapshot || {};
    const liveSum = snap.live_summary || (state.lastMetrics && state.lastMetrics.summary) || (r.metrics && r.metrics.summary) || {};
    const isSingle = r.run_type === "single_intersection";
    const simTime = snap.current_sim_time_sec ?? r.current_sim_time_sec ?? 0;

    document.getElementById("overview-run-caption").textContent =
      `Run ${r.run_id} | Scenario=${r.scenario} | Seed=${r.seed} | Phase Plan=${r.phase_plan} | Provenance=${r.source_type.toUpperCase()}/${r.metric_precision.toUpperCase()}`;

    const compBadge = document.getElementById("overview-completeness-badge");
    const gaps = Number(r.cursor_gaps_detected || 0);
    if (r.telemetry_complete === false || gaps > 0) {
      compBadge.textContent = `Incomplete (${gaps} cursor gap${gaps === 1 ? "" : "s"})`;
      compBadge.className = "badge badge-warning";
    } else {
      compBadge.textContent = "Telemetry Complete";
      compBadge.className = "badge badge-ok";
    }

    const arrivals = isSingle ? liveSum.total_arrivals : liveSum.total_external_arrivals;
    const departuresOrExits = isSingle ? liveSum.total_departures : liveSum.final_network_exits;
    const remaining = isSingle
      ? liveSum.remaining_total
      : (liveSum.remaining_at_intersections !== undefined && liveSum.remaining_on_links !== undefined
          ? Number(liveSum.remaining_at_intersections) + Number(liveSum.remaining_on_links)
          : undefined);
    const obsAvgWait = isSingle ? liveSum.observed_all_avg_queued_wait_sec : liveSum.observed_all_avg_network_wait_sec;
    const compAvgWait = isSingle ? liveSum.completed_avg_queued_wait_sec : liveSum.completed_avg_network_wait_sec;
    const tp = isSingle ? liveSum.throughput_vpm : liveSum.network_exit_throughput_vpm;
    const normFair = liveSum.demand_normalized_jains_fairness;
    const consOk = liveSum.conservation_verified;

    const kpis = [
      { label: "Run Status", val: r.status, sub: r.session_active ? "Active in memory" : "Persisted archive", cls: r.status === "FAILED" ? "highlight-err" : "" },
      { label: "Active Scheduler", val: r.algorithm, sub: `${r.phase_plan} plan` },
      { label: "Simulation Mode", val: isSingle ? "Single (I1)" : "2×2 Network", sub: r.scenario },
      { label: "Simulation Clock", val: `${api.fmtNum(simTime, 1)}s`, sub: `of ${api.fmtNum(r.duration_sec, 0)}s` },
      { label: isSingle ? "Total Arrivals" : "External Arrivals", val: arrivals ?? "—", sub: isSingle ? "Single intersection" : `Int transfers: ${liveSum.total_internal_transfers ?? 0}` },
      { label: isSingle ? "Completed Departures" : "Final Network Exits", val: departuresOrExits ?? "—", sub: isSingle ? "Discharged from I1" : `Intersection deps: ${liveSum.total_intersection_departures ?? 0}` },
      { label: "Remaining Vehicles", val: remaining ?? "—", sub: isSingle ? `Overflow: ${liveSum.remaining_overflow ?? liveSum.remaining_in_overflow ?? 0}` : `On links: ${liveSum.remaining_on_links ?? 0}` },
      { label: "Avg Observed Wait", val: `${api.fmtNum(obsAvgWait)}s`, sub: "Completed + unfinished by horizon" },
      { label: "Completed-Vehicle Wait", val: compAvgWait !== null && compAvgWait !== undefined ? `${api.fmtNum(compAvgWait)}s` : "—", sub: "Excludes still-waiting vehicles" },
      { label: isSingle ? "Throughput" : "Network Exit Throughput", val: `${api.fmtNum(tp)} vpm`, sub: "Vehicles / minute" },
      { label: "Starvation Events", val: liveSum.starvation_event_count ?? 0, sub: r.starvation_enabled ? "Starvation monitoring ON" : "Disabled", cls: Number(liveSum.starvation_event_count || 0) > 0 ? "highlight-warn" : "" },
      { label: "Unresolved Starvation", val: liveSum.unresolved_starvation_episodes ?? 0, sub: "Active unresolved episodes", cls: Number(liveSum.unresolved_starvation_episodes || 0) > 0 ? "highlight-err" : "" },
      { label: "Demand-Normalized Fairness", val: normFair !== null && normFair !== undefined ? api.fmtNum(normFair, 3) : "—", sub: isSingle ? `Raw throughput JFI: ${api.fmtNum(liveSum.jains_fairness_index, 3)}` : "See per-intersection metrics" },
      { label: "Conservation Status", val: consOk === true ? "VERIFIED" : consOk === false ? "VIOLATION" : "PENDING", sub: "Arrivals = Exits + Remaining", cls: consOk === true ? "highlight-ok" : consOk === false ? "highlight-err" : "" },
      { label: "Data Completeness", val: (r.telemetry_complete === false || gaps > 0) ? `GAPS (${gaps})` : "COMPLETE", sub: `Source: ${r.source_type}`, cls: gaps > 0 ? "highlight-warn" : "" },
    ];

    const grid = document.getElementById("overview-kpi-grid");
    while (grid.firstChild) grid.removeChild(grid.firstChild);
    kpis.forEach((k) => {
      grid.appendChild(api.el("div", { className: `kpi-card ${k.cls || ""}` }, [
        api.el("div", { className: "kpi-label", textContent: k.label }),
        api.el("div", { className: "kpi-value", textContent: k.val }),
        api.el("div", { className: "kpi-sub", textContent: k.sub }),
      ]));
    });

    document.getElementById("ov-service-semantics").textContent = isSingle
      ? `Single intersection reports completed stop-line departures (${departuresOrExits ?? 0}).`
      : `2×2 network distinguishes internal link transfers (${liveSum.total_internal_transfers ?? 0}) from final boundary network exits (${departuresOrExits ?? 0}).`;
    document.getElementById("ov-wait-semantics").textContent =
      `Completed average wait (${api.fmtNum(compAvgWait)}s) measures exited vehicles only, whereas Observed-All average wait (${api.fmtNum(obsAvgWait)}s) includes vehicles still waiting at t=${api.fmtNum(simTime, 1)}s.`;
    document.getElementById("ov-fairness-semantics").textContent =
      isSingle
        ? `Demand-normalized Jain fairness=${api.fmtNum(normFair, 3)} vs raw throughput Jain=${api.fmtNum(liveSum.jains_fairness_index, 3)}.`
        : "Per-intersection demand-normalized fairness available inside per-intersection run metrics.";
    document.getElementById("ov-conservation-semantics").textContent =
      `Conservation=${consOk === true ? "VERIFIED" : "PENDING/FALSE"} | Cursor gaps=${gaps}.`;
  }

  function renderStageAndPanels(snap, starvRes, tsRes, sigRes) {
    const empty = document.getElementById("stage-empty");
    const singleWrap = document.getElementById("single-viz-container");
    const netWrap = document.getElementById("network-viz-container");
    const r = state.activeRun;
    if (!r || !snap) {
      empty.classList.remove("hidden");
      singleWrap.classList.add("hidden");
      netWrap.classList.add("hidden");
      return;
    }

    empty.classList.add("hidden");
    const isSingle = r.run_type === "single_intersection";
    if (isSingle) {
      singleWrap.classList.remove("hidden");
      netWrap.classList.add("hidden");
      const i1 = (snap.intersections && snap.intersections.I1) || {};
      document.getElementById("stage-title").textContent = "Single-Intersection Schematic Stage (I1)";
      document.getElementById("stage-phase-badge").textContent = `Phase: ${i1.active_phase_id || "—"}`;
      document.getElementById("stage-signal-badge").textContent = `Signal: ${i1.signal_state || "ALL_RED"}`;
      document.getElementById("stage-countdown-badge").textContent = `Rem: ${api.fmtNum(i1.remaining_sec, 1)}s`;
      global.SingleIntersectionViz.render(snap);
    } else {
      singleWrap.classList.add("hidden");
      netWrap.classList.remove("hidden");
      const i1 = (snap.intersections && snap.intersections.I1) || {};
      document.getElementById("stage-title").textContent = "2×2 Multi-Intersection Network Stage (I1–I4)";
      document.getElementById("stage-phase-badge").textContent = `I1 Phase: ${i1.active_phase_id || "—"}`;
      document.getElementById("stage-signal-badge").textContent = `I1 Signal: ${i1.signal_state || "ALL_RED"}`;
      document.getElementById("stage-countdown-badge").textContent = `Sim: ${api.fmtNum(snap.current_sim_time_sec, 1)}s`;
      global.NetworkViz.render(snap, state.topology);
    }

    // Congestion & Starvation KPIs
    const liveSum = snap.live_summary || (state.lastMetrics && state.lastMetrics.summary) || (r.metrics && r.metrics.summary) || {};
    const allLanes = [];
    Object.values(snap.intersections || {}).forEach((inter) => {
      Object.values(inter.lanes || {}).forEach((ln) => allLanes.push(ln));
    });
    const maxWait = allLanes.reduce((m, l) => Math.max(m, Number(l.oldest_queued_wait_sec || 0)), 0);
    const maxAging = allLanes.reduce((m, l) => Math.max(m, Number(l.aging_score || 0)), 0);
    const highCnt = allLanes.filter((l) => l.congestion_level === "high").length;
    const modCnt = allLanes.filter((l) => l.congestion_level === "moderate").length;
    const lowCnt = allLanes.filter((l) => l.congestion_level === "low").length;
    const blockedMv = Object.values(snap.intersections || {}).reduce((acc, i) => acc + (i.blocked_phases || []).length, 0);

    const starvKpis = document.getElementById("congestion-starv-kpis");
    while (starvKpis.firstChild) starvKpis.removeChild(starvKpis.firstChild);
    [
      ["Density Levels (H/M/L)", `${highCnt} / ${modCnt} / ${lowCnt}`],
      ["Max Oldest Wait", `${api.fmtNum(maxWait, 1)}s`],
      ["Max Aging Score", api.fmtNum(maxAging, 3)],
      ["Unresolved Starvation", liveSum.unresolved_starvation_episodes ?? 0],
      ["Blocked Movements", blockedMv],
      ["Spillback (mv·s)", api.fmtNum(liveSum.stop_bar_spillback_movement_seconds ?? 0, 1)],
      ["Blocked Demand (veh·s)", api.fmtNum(liveSum.blocked_demand_vehicle_seconds ?? 0, 1)],
      ["Link-End Wait (veh·s)", api.fmtNum(liveSum.total_link_end_wait_vehicle_seconds ?? 0, 1)],
    ].forEach(([lbl, v]) => {
      starvKpis.appendChild(api.el("div", { className: "mini-kpi" }, [api.el("span", { textContent: lbl }), api.el("strong", { textContent: v })]));
    });
    const unres = Number(liveSum.unresolved_starvation_episodes || 0);
    const unresBadge = document.getElementById("starv-unresolved-badge");
    unresBadge.textContent = `${unres} Unresolved`;
    unresBadge.className = `badge ${unres > 0 ? "badge-danger" : "badge-ok"}`;

    // Starvation table
    const starvTbody = document.getElementById("live-starvation-tbody");
    const starvItems = (starvRes && starvRes.items) || [];
    while (starvTbody.firstChild) starvTbody.removeChild(starvTbody.firstChild);
    if (starvItems.length === 0) {
      starvTbody.appendChild(api.el("tr", null, api.el("td", { colSpan: 5, className: "muted-center", textContent: "No starvation events recorded." })));
    } else {
      starvItems.slice(-20).reverse().forEach((ev) => {
        starvTbody.appendChild(api.el("tr", null, [
          api.el("td", { textContent: `${api.fmtNum(ev.timestamp_sec, 1)}s` }),
          api.el("td", { textContent: `${ev.intersection_id}:${ev.lane_id}` }),
          api.el("td", { textContent: ev.event_type }),
          api.el("td", { textContent: ev.resolution_status }),
          api.el("td", { textContent: api.fmtNum(ev.oldest_queued_wait_sec, 1) }),
        ]));
      });
    }

    // Green-Wave & Downstream Coordination Panel
    const coordBadge = document.getElementById("coord-status-badge");
    if (r.coordination_enabled) {
      coordBadge.textContent = `Enabled (Spillback=${r.spillback_aware ? "ON" : "OFF"}, GW=${r.green_wave_enabled ? "ON" : "OFF"})`;
      coordBadge.className = "badge badge-ok";
    } else {
      coordBadge.textContent = "Disabled";
      coordBadge.className = "badge badge-neutral";
    }
    const gwBox = document.getElementById("greenwave-kpis");
    while (gwBox.firstChild) gwBox.removeChild(gwBox.firstChild);
    const maxGwBonus = allLanes.reduce((m, l) => Math.max(m, Number(l.green_wave_bonus || 0)), 0);
    const maxDownOcc = allLanes.reduce((m, l) => Math.max(m, Number(l.downstream_occupancy || 0)), 0);
    [
      ["GW Recommendations", liveSum.green_wave_recommendation_count ?? 0],
      ["GW-Attributed Admissions", liveSum.realized_green_wave_admissions ?? 0],
      ["Ordinary Green Admissions", liveSum.ordinary_green_link_admissions ?? 0],
      ["Blockage Overrides", liveSum.downstream_block_override_count ?? 0],
      ["Peak GW Bonus", api.fmtNum(maxGwBonus, 3)],
      ["Peak Downstream Occ", api.fmtPct(maxDownOcc)],
    ].forEach(([lbl, v]) => {
      gwBox.appendChild(api.el("div", { className: "mini-kpi" }, [api.el("span", { textContent: lbl }), api.el("strong", { textContent: v })]));
    });

    // Record live wait/throughput point for chart 4 without fabricating gaps
    const tNow = Number(snap.current_sim_time_sec || 0);
    const avgW = isSingle ? Number(liveSum.observed_all_avg_queued_wait_sec || 0) : Number(liveSum.observed_all_avg_network_wait_sec || 0);
    const tpNow = isSingle ? Number(liveSum.throughput_vpm || 0) : Number(liveSum.network_exit_throughput_vpm || 0);
    const lastPt = state.liveHistory[state.liveHistory.length - 1];
    if (!lastPt || Math.abs(lastPt.t - tNow) > 1e-4) {
      state.liveHistory.push({ t: tNow, avgWait: avgW, throughput: tpNow });
    }

    global.TrafficCharts.renderSimulationTelemetryCharts({
      timeseries: tsRes,
      transitions: (sigRes && sigRes.transitions && sigRes.transitions.items) || [],
      runType: r.run_type,
      liveHistory: state.liveHistory,
    });
  }

  async function refreshActiveRunAll(signal, expectedSeq) {
    if (!state.activeRunId) return null;
    const rid = state.activeRunId;
    const seq = expectedSeq !== undefined ? expectedSeq : state.selectionSeq;
    const [runRow, snap, starvRes, tsRes, sigRes] = await Promise.all([
      api.getRun(rid, signal),
      api.getSnapshot(rid, signal),
      api.getStarvationEvents(rid, { limit: 100, offset: 0 }),
      api.getTimeseries(rid, 180, signal),
      api.getSignals(rid, { limit: 200, offset: 0 }),
    ]);
    // Ignore stale in-flight responses if user switched runs
    if (seq !== state.selectionSeq || state.activeRunId !== rid) {
      return null;
    }
    state.activeRun = runRow;
    state.lastSnapshot = snap;
    state.lastMetrics = runRow.metrics || null;

    syncTopbar();
    syncLifecycleButtons();
    renderOverview();
    renderStageAndPanels(snap, starvRes, tsRes, sigRes);
    return runRow;
  }

  function ensureSimPolling() {
    if (state.poller && state.poller.isActive()) return;
    const pollSeq = state.selectionSeq;
    state.poller = new api.SafePoller(async (signal) => {
      if (!state.activeRunId || pollSeq !== state.selectionSeq) return false;
      const runRow = await refreshActiveRunAll(signal, pollSeq);
      if (!runRow || runRow.status !== "RUNNING") {
        return false;
      }
      return true;
    }, 900);
    state.poller.start();
  }

  async function attachExistingRun(runId) {
    if (state.poller) state.poller.stop();
    state.selectionSeq += 1;
    const mySeq = state.selectionSeq;
    // Clear stale UI/charts before loading the selected run
    state.lastSnapshot = null;
    state.lastMetrics = null;
    state.liveHistory = [];
    global.TrafficCharts.clearCharts([
      "chart-queue-time",
      "chart-density-time",
      "chart-arrivals-departures",
      "chart-wait-throughput",
      "chart-intersection-link",
      "chart-starv-signal",
    ]);
    try {
      const candidate = await api.getRun(runId);
      if (mySeq !== state.selectionSeq) return;
      if (candidate.source_type === "video" || candidate.run_type === "video_analysis") {
        switchSection("detection");
        if (global.DetectionPanel) global.DetectionPanel.refreshVideoRuns(runId);
        return;
      }
      state.activeRunId = runId;
      state.activeRun = candidate;
      const r = await refreshActiveRunAll(undefined, mySeq);
      if (r && r.status === "RUNNING") ensureSimPolling();
    } catch (err) {
      showGlobalError(err.message);
    }
  }

  async function runLifecycleAction(actionFn) {
    if (!state.activeRunId || state.busyAction) return;
    state.busyAction = true;
    setSimFormError("");
    syncLifecycleButtons();
    try {
      await actionFn(state.activeRunId);
      const r = await refreshActiveRunAll();
      if (r && r.status === "RUNNING") {
        ensureSimPolling();
      } else if (state.poller) {
        state.poller.stop();
      }
    } catch (err) {
      setSimFormError(err.message);
    } finally {
      state.busyAction = false;
      syncLifecycleButtons();
    }
  }

  async function init() {
    // Wire Navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.getAttribute("data-section")));
    });
    document.querySelectorAll("[data-goto-section]").forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.getAttribute("data-goto-section")));
    });

    const openNav = document.getElementById("btn-open-nav");
    const closeNav = document.getElementById("btn-close-nav");
    if (openNav) openNav.addEventListener("click", () => document.getElementById("sidebar-nav").classList.add("open"));
    if (closeNav) closeNav.addEventListener("click", () => document.getElementById("sidebar-nav").classList.remove("open"));

    // Clean polling on window close / navigation away
    global.addEventListener("beforeunload", () => {
      if (state.poller) state.poller.stop();
      if (global.ComparisonPanel) global.ComparisonPanel.stopPolling();
    });

    // Discover backend metadata
    try {
      const [health, cfg, scheds, scenarios, topo] = await Promise.all([
        api.getHealth(),
        api.getConfig(),
        api.getSchedulers(),
        api.getScenarios(),
        api.getDefaultTopology(),
      ]);
      state.health = health;
      state.config = cfg;
      state.schedulers = scheds;
      state.scenarios = scenarios;
      state.topology = topo;

      document.getElementById("health-dot").className = "status-dot dot-ok";
      document.getElementById("health-label").textContent = `API OK · SQLite v${health.database.schema_version}`;
      if (health.prototype_notice) document.getElementById("prototype-notice").textContent = health.prototype_notice;

      // Hydrate simulation form selectors & defaults from backend config
      const algoSel = document.getElementById("cfg-algorithm");
      while (algoSel.firstChild) algoSel.removeChild(algoSel.firstChild);
      (scheds.schedulers || []).forEach((s) => algoSel.appendChild(api.el("option", { value: s.id, textContent: s.label })));
      algoSel.value = "hybrid";

      const planSel = document.getElementById("cfg-phase-plan");
      while (planSel.firstChild) planSel.removeChild(planSel.firstChild);
      (scheds.phase_plans || []).forEach((p) => planSel.appendChild(api.el("option", { value: p, textContent: p })));
      if (cfg.signal_control) planSel.value = cfg.signal_control.phase_plan;
      if (cfg.system) document.getElementById("cfg-seed").value = cfg.system.default_seed;
      if (cfg.simulation) {
        document.getElementById("cfg-tick-dt").value = cfg.simulation.tick_dt_sec;
        document.getElementById("cfg-adaptive-dt").value = cfg.simulation.adaptive_decision_interval_sec;
      }

      syncConfigConstraints();
      document.getElementById("cfg-run-type").addEventListener("change", syncConfigConstraints);
      document.getElementById("cfg-algorithm").addEventListener("change", syncConfigConstraints);

      if (global.ComparisonPanel) global.ComparisonPanel.init(cfg, scheds, scenarios);
      if (global.HistoryPanel) global.HistoryPanel.init();
      if (global.DetectionPanel) global.DetectionPanel.init();
    } catch (err) {
      document.getElementById("health-dot").className = "status-dot dot-err";
      document.getElementById("health-label").textContent = "Backend Disconnected";
      showGlobalError(err.message);
      return;
    }

    // Create Run submission
    document.getElementById("sim-config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (state.busyAction) return;
      setSimFormError("");
      const dur = Number(document.getElementById("cfg-duration").value);
      const tick = Number(document.getElementById("cfg-tick-dt").value);
      const seed = Number(document.getElementById("cfg-seed").value);
      if (!Number.isFinite(dur) || dur <= 0) { setSimFormError("Duration must be > 0 seconds."); return; }
      if (!Number.isFinite(tick) || tick < 0.05) { setSimFormError("Tick step must be >= 0.05 seconds."); return; }
      if (!Number.isInteger(seed) || seed < 0) { setSimFormError("Seed must be a non-negative integer."); return; }

      const payload = {
        run_type: document.getElementById("cfg-run-type").value,
        algorithm: document.getElementById("cfg-algorithm").value,
        scenario: document.getElementById("cfg-scenario").value,
        phase_plan: document.getElementById("cfg-phase-plan").value,
        duration_sec: dur,
        seed,
        tick_dt_sec: tick,
        adaptive_decision_interval_sec: Number(document.getElementById("cfg-adaptive-dt").value),
        observation_interval_sec: Number(document.getElementById("cfg-obs-dt").value),
        starvation_enabled: document.getElementById("cfg-starvation").checked,
        coordination_enabled: document.getElementById("cfg-coordination").checked,
        spillback_aware: document.getElementById("cfg-spillback").checked,
        green_wave_enabled: document.getElementById("cfg-greenwave").checked,
        auto_start: false,
      };
      state.busyAction = true;
      syncLifecycleButtons();
      try {
        const created = await api.createRun(payload);
        await attachExistingRun(created.run_id);
      } catch (err) {
        setSimFormError(err.message);
      } finally {
        state.busyAction = false;
        syncLifecycleButtons();
      }
    });

    document.getElementById("btn-start-run").addEventListener("click", () => runLifecycleAction((id) => api.startRun(id)));
    document.getElementById("btn-pause-run").addEventListener("click", () => runLifecycleAction((id) => api.pauseRun(id)));
    document.getElementById("btn-resume-run").addEventListener("click", () => runLifecycleAction((id) => api.resumeRun(id)));
    document.getElementById("btn-stop-run").addEventListener("click", () => runLifecycleAction((id) => api.stopRun(id)));
    document.getElementById("btn-step-run").addEventListener("click", () => {
      const steps = Math.max(1, Math.min(50, Math.floor(Number(document.getElementById("step-count-input").value || 1))));
      runLifecycleAction((id) => api.stepRun(id, { steps }));
    });
    document.getElementById("btn-reset-run").addEventListener("click", async () => {
      if (!state.activeRunId || state.busyAction) return;
      state.busyAction = true;
      setSimFormError("");
      syncLifecycleButtons();
      try {
        const newRun = await api.resetRun(state.activeRunId);
        await attachExistingRun(newRun.run_id);
      } catch (err) {
        setSimFormError(err.message);
      } finally {
        state.busyAction = false;
        syncLifecycleButtons();
      }
    });

    renderOverview();
    syncTopbar();
    syncLifecycleButtons();
  }

  global.TrafficDashboard = {
    init,
    switchSection,
    attachExistingRun,
    showGlobalError,
    openRunInHistory: (runId) => {
      switchSection("history");
      if (global.HistoryPanel) global.HistoryPanel.openRunDetail(runId);
    },
  };

  document.addEventListener("DOMContentLoaded", init);
})(window);
