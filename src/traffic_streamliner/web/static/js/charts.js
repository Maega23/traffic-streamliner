/**
 * Chart.js lifecycle manager with single-instance reuse, downsampling, and offline fallback.
 */
(function (global) {
  "use strict";

  const PALETTE = [
    "#22d3ee",
    "#38bdf8",
    "#22c55e",
    "#facc15",
    "#f97316",
    "#c084fc",
    "#fb7185",
    "#34d399",
  ];

  const MAX_POINTS = 180;
  const instances = new Map();

  function chartAvailable() {
    return typeof global.Chart !== "undefined";
  }

  function showFallback(canvasId, text) {
    const fb = document.querySelector(`[data-fallback-for="${canvasId}"]`);
    const canvas = document.getElementById(canvasId);
    if (canvas) canvas.style.display = "none";
    if (fb) {
      fb.textContent = text;
      fb.classList.remove("hidden");
    }
  }

  function hideFallback(canvasId) {
    const fb = document.querySelector(`[data-fallback-for="${canvasId}"]`);
    const canvas = document.getElementById(canvasId);
    if (canvas) canvas.style.display = "block";
    if (fb) fb.classList.add("hidden");
  }

  function downsampleIndices(len, maxPts) {
    if (len <= maxPts) return Array.from({ length: len }, (_, i) => i);
    const out = [];
    const step = (len - 1) / (maxPts - 1);
    for (let i = 0; i < maxPts; i += 1) {
      out.push(Math.round(i * step));
    }
    return out;
  }

  function upsertChart(canvasId, configBuilder) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    if (!chartAvailable()) {
      const banner = document.getElementById("chartjs-missing-banner");
      if (banner) banner.classList.remove("hidden");
      showFallback(canvasId, configBuilder.fallbackText || "Chart dependency unavailable offline.");
      return;
    }
    hideFallback(canvasId);

    const cfg = configBuilder();
    const existing = instances.get(canvasId);
    if (existing && existing.config.type === cfg.type) {
      existing.data = cfg.data;
      existing.options = cfg.options;
      existing.update("none");
      return;
    }
    if (existing) {
      existing.destroy();
      instances.delete(canvasId);
    }
    const created = new global.Chart(canvas.getContext("2d"), cfg);
    instances.set(canvasId, created);
  }

  function baseOptions(xLabel, yLabel) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } },
        },
      },
      scales: {
        x: {
          title: { display: Boolean(xLabel), text: xLabel || "", color: "#94a3b8" },
          ticks: { color: "#94a3b8", maxTicksLimit: 8 },
          grid: { color: "rgba(148, 163, 184, 0.12)" },
        },
        y: {
          beginAtZero: true,
          title: { display: Boolean(yLabel), text: yLabel || "", color: "#94a3b8" },
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(148, 163, 184, 0.12)" },
        },
      },
    };
  }

  function renderSimulationTelemetryCharts(params) {
    const {
      observations,
      linkObservations,
      transitions,
      runType,
      liveHistory,
    } = params;

    // Group lane observations cleanly by timestamp_sec
    const byTs = new Map();
    const keys = new Set();
    (observations || []).forEach((row) => {
      const ts = Number(row.timestamp_sec).toFixed(1);
      if (!byTs.has(ts)) byTs.set(ts, {});
      const seriesKey = runType === "single_intersection" ? row.lane_id : `${row.intersection_id}:${row.lane_id}`;
      keys.add(seriesKey);
      byTs.get(ts)[seriesKey] = row;
    });

    const sortedTs = Array.from(byTs.keys()).sort((a, b) => Number(a) - Number(b));
    const idxList = downsampleIndices(sortedTs.length, MAX_POINTS);
    const tsLabels = idxList.map((i) => `${sortedTs[i]}s`);
    const sampleCountEl = document.getElementById("charts-sample-count");
    if (sampleCountEl) sampleCountEl.textContent = `${sortedTs.length} sample timestamps`;

    // 1. Queue length over simulation time
    const orderedKeys = Array.from(keys).sort().slice(0, 8);
    const queueDatasets = orderedKeys.map((k, idx) => ({
      label: k,
      data: idxList.map((i) => {
        const row = byTs.get(sortedTs[i])[k];
        return row ? Number(row.queued_count || 0) : null;
      }),
      borderColor: PALETTE[idx % PALETTE.length],
      borderWidth: 2,
      pointRadius: 1.5,
      spanGaps: false,
      tension: 0.1,
    }));
    upsertChart("chart-queue-time", Object.assign(
      () => ({
        type: "line",
        data: { labels: tsLabels, datasets: queueDatasets },
        options: baseOptions("Simulation Time (s)", "Queued Vehicles"),
      }),
      { fallbackText: `Latest timestamps: ${tsLabels.length}` }
    ));

    // 2. Lane density over time
    const densityDatasets = orderedKeys.map((k, idx) => ({
      label: k,
      data: idxList.map((i) => {
        const row = byTs.get(sortedTs[i])[k];
        return row ? Number(row.density_score || 0) : null;
      }),
      borderColor: PALETTE[idx % PALETTE.length],
      borderWidth: 2,
      pointRadius: 1.5,
      spanGaps: false,
      tension: 0.1,
    }));
    upsertChart("chart-density-time", Object.assign(
      () => ({
        type: "line",
        data: { labels: tsLabels, datasets: densityDatasets },
        options: baseOptions("Simulation Time (s)", "Density (PCU/Cap)"),
      }),
      { fallbackText: "Lane density series rendered." }
    ));

    // 3. Cumulative Arrivals & Departures from observations + liveHistory
    const cumLabels = [];
    const cumArr = [];
    const cumDep = [];
    idxList.forEach((i) => {
      const t = sortedTs[i];
      cumLabels.push(`${t}s`);
      let a = 0;
      let d = 0;
      Object.values(byTs.get(t)).forEach((r) => {
        a += Number(r.cumulative_count || 0);
        d += Number(r.discharged_count || 0);
      });
      cumArr.push(a);
      cumDep.push(d);
    });
    upsertChart("chart-arrivals-departures", Object.assign(
      () => ({
        type: "line",
        data: {
          labels: cumLabels,
          datasets: [
            { label: "Cumulative Arrivals (sum across lanes)", data: cumArr, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 1.5 },
            { label: "Cumulative Lane Departures", data: cumDep, borderColor: "#22c55e", borderWidth: 2, pointRadius: 1.5 },
          ],
        },
        options: baseOptions("Simulation Time (s)", "Vehicles (Cumulative)"),
      }),
      { fallbackText: `Latest arrivals=${cumArr[cumArr.length - 1] ?? 0}, departures=${cumDep[cumDep.length - 1] ?? 0}` }
    ));

    // 4. Average Observed Waiting Time & Throughput from liveHistory (or obs aging/wait fallback)
    const histPts = (liveHistory || []).slice(-MAX_POINTS);
    const wtLabels = histPts.length > 0 ? histPts.map((p) => `${Number(p.t).toFixed(1)}s`) : tsLabels;
    const avgWaitSeries = histPts.length > 0
      ? histPts.map((p) => p.avgWait)
      : idxList.map((i) => {
          const vals = Object.values(byTs.get(sortedTs[i])).map((r) => r.oldest_queued_wait_sec).filter((v) => v !== null && v !== undefined);
          return vals.length ? Math.max(...vals) : 0;
        });
    const tpSeries = histPts.length > 0 ? histPts.map((p) => p.throughput) : null;
    const wtDatasets = [
      {
        label: histPts.length > 0 ? "Observed Avg Wait (sec)" : "Max Queued Wait (sec)",
        data: avgWaitSeries,
        borderColor: "#facc15",
        borderWidth: 2,
        pointRadius: 1.5,
      },
    ];
    if (tpSeries) {
      wtDatasets.push({
        label: "Throughput (vpm)",
        data: tpSeries,
        borderColor: "#22d3ee",
        borderWidth: 2,
        pointRadius: 1.5,
      });
    }
    upsertChart("chart-wait-throughput", Object.assign(
      () => ({
        type: "line",
        data: { labels: wtLabels, datasets: wtDatasets },
        options: baseOptions("Simulation Time (s)", "Value"),
      }),
      { fallbackText: "Wait & throughput points tracked." }
    ));

    // 5. Per-Intersection Queue Comparison / Link Occupancy over Time
    if (runType === "multi_intersection" && linkObservations && linkObservations.length > 0) {
      const lTsMap = new Map();
      const linkIds = new Set();
      linkObservations.forEach((r) => {
        const ts = Number(r.timestamp_sec).toFixed(1);
        if (!lTsMap.has(ts)) lTsMap.set(ts, {});
        linkIds.add(r.link_id);
        lTsMap.get(ts)[r.link_id] = Number(r.occupancy_ratio || 0);
      });
      const lSorted = Array.from(lTsMap.keys()).sort((a, b) => Number(a) - Number(b));
      const lIdx = downsampleIndices(lSorted.length, MAX_POINTS);
      const lLabels = lIdx.map((i) => `${lSorted[i]}s`);
      const lDatasets = Array.from(linkIds).sort().slice(0, 8).map((lid, idx) => ({
        label: lid,
        data: lIdx.map((i) => lTsMap.get(lSorted[i])[lid] ?? null),
        borderColor: PALETTE[idx % PALETTE.length],
        borderWidth: 1.8,
        pointRadius: 1,
        spanGaps: false,
      }));
      upsertChart("chart-intersection-link", Object.assign(
        () => ({
          type: "line",
          data: { labels: lLabels, datasets: lDatasets },
          options: baseOptions("Simulation Time (s)", "Link Occupancy Ratio"),
        }),
        { fallbackText: `Tracked ${linkIds.size} connecting links.` }
      ));
    } else {
      // Bar chart of latest queue across intersections or approaches
      const lastTs = sortedTs[sortedTs.length - 1];
      const latestMap = lastTs ? byTs.get(lastTs) : {};
      const barLabels = Object.keys(latestMap).sort();
      const barVals = barLabels.map((k) => Number(latestMap[k].queued_count || 0));
      upsertChart("chart-intersection-link", Object.assign(
        () => ({
          type: "bar",
          data: {
            labels: barLabels,
            datasets: [{ label: "Current Queue (vehicles)", data: barVals, backgroundColor: "#38bdf8" }],
          },
          options: baseOptions("Lane / Intersection", "Queued Vehicles"),
        }),
        { fallbackText: "Current lane queue comparison." }
      ));
    }

    // 6. Starvation Aging Score + Signal Phase Transitions Timeline
    const maxAgingSeries = idxList.map((i) => {
      const vals = Object.values(byTs.get(sortedTs[i])).map((r) => Number(r.aging_score || 0));
      return vals.length ? Math.max(...vals) : 0;
    });
    const datasets6 = [
      {
        label: "Max Aging Score [0..1]",
        data: maxAgingSeries,
        borderColor: "#f97316",
        borderWidth: 2,
        pointRadius: 1.5,
      },
    ];
    if (transitions && transitions.length > 0) {
      const stateToCode = { GREEN: 1.0, YELLOW: 0.5, ALL_RED: 0.1 };
      const tSliced = transitions.slice(-MAX_POINTS);
      const tSeries = tSliced.map((tr) => stateToCode[tr.next_state] ?? 0);
      datasets6.push({
        label: "Signal State Level (G=1.0, Y=0.5, R=0.1 on transition)",
        data: idxList.map((_, i) => (i < tSeries.length ? tSeries[i] : null)),
        borderColor: "#22c55e",
        stepped: true,
        borderWidth: 1.5,
        pointRadius: 0,
      });
    }
    upsertChart("chart-starv-signal", Object.assign(
      () => ({
        type: "line",
        data: { labels: tsLabels, datasets: datasets6 },
        options: baseOptions("Simulation Time (s)", "Normalized Level"),
      }),
      { fallbackText: "Aging score timeline." }
    ));
  }

  function renderComparisonCharts(members, runType) {
    const labels = members.map((m) => m.label);
    const getSum = (m) => (m && (m.metrics || (m.run && m.run.metrics && m.run.metrics.summary))) || {};
    const obsWait = members.map((m) => {
      const s = getSum(m);
      return Number(runType === "single_intersection" ? s.observed_all_avg_queued_wait_sec : s.observed_all_avg_network_wait_sec) || 0;
    });
    const compWait = members.map((m) => {
      const s = getSum(m);
      const v = runType === "single_intersection" ? s.completed_avg_queued_wait_sec : s.completed_avg_network_wait_sec;
      return v === null || v === undefined ? 0 : Number(v);
    });
    const tp = members.map((m) => {
      const s = getSum(m);
      return Number(runType === "single_intersection" ? s.throughput_vpm : s.network_exit_throughput_vpm) || 0;
    });
    const exits = members.map((m) => {
      const s = getSum(m);
      return Number(runType === "single_intersection" ? s.total_departures : s.final_network_exits) || 0;
    });

    upsertChart("chart-cmp-wait", Object.assign(
      () => ({
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Observed-All Avg Wait (s)", data: obsWait, backgroundColor: "#38bdf8" },
            { label: "Completed Avg Wait (s)", data: compWait, backgroundColor: "#facc15" },
          ],
        },
        options: baseOptions("Configuration", "Seconds (Lower is Better)"),
      }),
      { fallbackText: "Comparison waiting chart rendered." }
    ));

    upsertChart("chart-cmp-throughput", Object.assign(
      () => ({
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Throughput (vpm)", data: tp, backgroundColor: "#22c55e" },
            { label: runType === "single_intersection" ? "Departures" : "Final Network Exits", data: exits, backgroundColor: "#22d3ee" },
          ],
        },
        options: baseOptions("Configuration", "Count / VPM (Higher is Better)"),
      }),
      { fallbackText: "Comparison throughput chart rendered." }
    ));
  }

  function renderHistoricalCharts(observations) {
    const byTs = new Map();
    const lanes = new Set();
    (observations || []).forEach((row) => {
      const ts = Number(row.timestamp_sec).toFixed(1);
      if (!byTs.has(ts)) byTs.set(ts, {});
      const key = `${row.intersection_id}:${row.lane_id}`;
      lanes.add(key);
      byTs.get(ts)[key] = row;
    });
    const sorted = Array.from(byTs.keys()).sort((a, b) => Number(a) - Number(b));
    const idxList = downsampleIndices(sorted.length, MAX_POINTS);
    const labels = idxList.map((i) => `${sorted[i]}s`);

    const totalQueue = idxList.map((i) =>
      Object.values(byTs.get(sorted[i])).reduce((acc, r) => acc + Number(r.queued_count || 0), 0)
    );
    const peakDensity = idxList.map((i) => {
      const ds = Object.values(byTs.get(sorted[i])).map((r) => Number(r.density_score || 0));
      return ds.length ? Math.max(...ds) : 0;
    });
    upsertChart("chart-hist-profile", Object.assign(
      () => ({
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Total Queued Vehicles", data: totalQueue, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 1.5 },
            { label: "Peak Lane Density", data: peakDensity, borderColor: "#f97316", borderWidth: 2, pointRadius: 1.5 },
          ],
        },
        options: baseOptions("Simulation Time (s)", "Queue / Density"),
      }),
      { fallbackText: `Historical timestamps: ${labels.length}` }
    ));

    const arr = idxList.map((i) =>
      Object.values(byTs.get(sorted[i])).reduce((acc, r) => acc + Number(r.cumulative_count || 0), 0)
    );
    const dep = idxList.map((i) =>
      Object.values(byTs.get(sorted[i])).reduce((acc, r) => acc + Number(r.discharged_count || 0), 0)
    );
    upsertChart("chart-hist-flow", Object.assign(
      () => ({
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Cumulative Arrivals", data: arr, borderColor: "#22d3ee", borderWidth: 2, pointRadius: 1.5 },
            { label: "Cumulative Departures", data: dep, borderColor: "#22c55e", borderWidth: 2, pointRadius: 1.5 },
          ],
        },
        options: baseOptions("Simulation Time (s)", "Cumulative Vehicles"),
      }),
      { fallbackText: `Arrivals=${arr[arr.length - 1] ?? 0}, Departures=${dep[dep.length - 1] ?? 0}` }
    ));
  }

  function renderVideoDensityChart(observations) {
    const byTs = new Map();
    const lanes = new Set();
    (observations || []).forEach((row) => {
      const ts = Number(row.timestamp_sec).toFixed(2);
      if (!byTs.has(ts)) byTs.set(ts, {});
      lanes.add(row.lane_id);
      byTs.get(ts)[row.lane_id] = Number(row.density_score || 0);
    });
    const sorted = Array.from(byTs.keys()).sort((a, b) => Number(a) - Number(b));
    const labels = sorted.map((t) => `${t}s`);
    const datasets = Array.from(lanes).sort().map((lid, idx) => ({
      label: `${lid} (VIDEO / EST.)`,
      data: sorted.map((t) => byTs.get(t)[lid] ?? null),
      borderColor: PALETTE[idx % PALETTE.length],
      borderWidth: 2,
      pointRadius: 2,
      spanGaps: false,
    }));
    upsertChart("chart-video-density", Object.assign(
      () => ({
        type: "line",
        data: { labels, datasets },
        options: baseOptions("Video Timestamp (s)", "Estimated Density (PCU/Cap)"),
      }),
      { fallbackText: `Video timestamps: ${labels.length}` }
    ));
  }

  global.TrafficCharts = {
    chartAvailable,
    renderSimulationTelemetryCharts,
    renderComparisonCharts,
    renderHistoricalCharts,
    renderVideoDensityChart,
  };
})(window);
