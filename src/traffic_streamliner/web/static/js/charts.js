/**
 * Chart.js lifecycle manager with single-instance reuse, full-horizon time series,
 * explicit unavailable/null gap handling, and offline fallback.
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

  function clearCharts(canvasIds) {
    (canvasIds || []).forEach((id) => {
      const existing = instances.get(id);
      if (existing) {
        existing.destroy();
        instances.delete(id);
      }
    });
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
    if (existing && existing.config.type === cfg.type && Object.keys(existing.options.scales || {}).length === Object.keys(cfg.options.scales || {}).length) {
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

  function coverageLabelText(tsData) {
    if (!tsData || !tsData.timestamps || tsData.timestamps.length === 0) {
      return "0 samples";
    }
    const ret = tsData.returned_timestamps ?? tsData.timestamps.length;
    const tot = tsData.total_timestamps ?? ret;
    const s = Number(tsData.coverage_start_sec ?? tsData.timestamps[0]).toFixed(1);
    const e = Number(tsData.coverage_end_sec ?? tsData.timestamps[tsData.timestamps.length - 1]).toFixed(1);
    return tsData.downsampled
      ? `${ret} of ${tot} timestamps (${s}s–${e}s, downsampled cleanly)`
      : `${tot} timestamps (${s}s–${e}s)`;
  }

  function renderSimulationTelemetryCharts(params) {
    const { timeseries, transitions, runType, liveHistory } = params;
    const tsData = timeseries || {};
    const timestamps = tsData.timestamps || [];
    const tsLabels = timestamps.map((t) => `${Number(t).toFixed(1)}s`);
    const laneSeries = tsData.lane_series || {};
    const orderedKeys = Object.keys(laneSeries).sort().slice(0, 8);

    const sampleCountEl = document.getElementById("charts-sample-count");
    if (sampleCountEl) {
      sampleCountEl.textContent = coverageLabelText(tsData);
      sampleCountEl.className = `badge ${tsData.downsampled ? "badge-warning" : "badge-info"}`;
    }

    // 1. Queue length over simulation time
    const queueDatasets = orderedKeys.map((k, idx) => ({
      label: k,
      data: (laneSeries[k] && laneSeries[k].queued) || [],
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
      { fallbackText: coverageLabelText(tsData) }
    ));

    // 2. Lane density over time
    const densityDatasets = orderedKeys.map((k, idx) => ({
      label: k,
      data: (laneSeries[k] && laneSeries[k].density) || [],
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

    // 3. Cumulative Arrivals & Departures (complete timestamp groups only; omitted for video)
    const cumArr = tsData.cumulative_arrivals_sum || [];
    const cumDep = tsData.cumulative_departures_sum || [];
    upsertChart("chart-arrivals-departures", Object.assign(
      () => ({
        type: "line",
        data: {
          labels: tsLabels,
          datasets: [
            { label: "Cumulative Arrivals (eligible lanes)", data: cumArr, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
            { label: "Cumulative Lane Departures", data: cumDep, borderColor: "#22c55e", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
          ],
        },
        options: baseOptions("Simulation Time (s)", "Vehicles (Cumulative)"),
      }),
      { fallbackText: `Latest arrivals=${cumArr[cumArr.length - 1] ?? "N/A"}, departures=${cumDep[cumDep.length - 1] ?? "N/A"}` }
    ));

    // 4. Average Observed Waiting Time & Throughput (bounded liveHistory or DB oldest-wait series)
    const histPts = (liveHistory || []).slice(-MAX_POINTS);
    const wtLabels = histPts.length > 0 ? histPts.map((p) => `${Number(p.t).toFixed(1)}s`) : tsLabels;
    const avgWaitSeries = histPts.length > 0
      ? histPts.map((p) => p.avgWait)
      : (tsData.max_oldest_wait_sec || []);
    const tpSeries = histPts.length > 0 ? histPts.map((p) => p.throughput) : null;
    const wtDatasets = [
      {
        label: histPts.length > 0 ? "Observed Avg Wait (sec)" : "Max Oldest Queued Wait (sec)",
        data: avgWaitSeries,
        borderColor: "#facc15",
        borderWidth: 2,
        pointRadius: 1.5,
        spanGaps: false,
      },
    ];
    if (tpSeries) {
      wtDatasets.push({
        label: "Throughput (vpm)",
        data: tpSeries,
        borderColor: "#22d3ee",
        borderWidth: 2,
        pointRadius: 1.5,
        spanGaps: false,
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
    const linkSeries = tsData.link_series || {};
    const linkIds = Object.keys(linkSeries).sort().slice(0, 8);
    if (runType === "multi_intersection" && linkIds.length > 0) {
      const lLabels = (tsData.link_timestamps || []).map((t) => `${Number(t).toFixed(1)}s`);
      const lDatasets = linkIds.map((lid, idx) => ({
        label: lid,
        data: linkSeries[lid] || [],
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
        { fallbackText: `Tracked ${linkIds.length} connecting links.` }
      ));
    } else {
      const lastIdx = timestamps.length - 1;
      const barVals = orderedKeys.map((k) => {
        const arr = laneSeries[k] && laneSeries[k].queued;
        return arr && lastIdx >= 0 ? arr[lastIdx] : null;
      });
      upsertChart("chart-intersection-link", Object.assign(
        () => ({
          type: "bar",
          data: {
            labels: orderedKeys,
            datasets: [{ label: "Latest Queue (vehicles)", data: barVals, backgroundColor: "#38bdf8" }],
          },
          options: baseOptions("Lane", "Queued Vehicles"),
        }),
        { fallbackText: "Latest lane queue comparison." }
      ));
    }

    // 6. Starvation Aging Score + Signal Transitions Timeline
    const datasets6 = [
      {
        label: "Max Aging Score [0..1]",
        data: tsData.max_aging_score || [],
        borderColor: "#f97316",
        borderWidth: 2,
        pointRadius: 1.5,
        spanGaps: false,
      },
    ];
    if (transitions && transitions.length > 0) {
      const stateToCode = { GREEN: 1.0, YELLOW: 0.5, ALL_RED: 0.1 };
      // Align transitions smoothly to timestamps instead of slicing by index!
      let trIdx = 0;
      let curCode = null;
      const alignedState = timestamps.map((t) => {
        while (trIdx < transitions.length && Number(transitions[trIdx].timestamp_sec) <= Number(t) + 1e-6) {
          curCode = stateToCode[transitions[trIdx].next_state] ?? curCode;
          trIdx += 1;
        }
        return curCode;
      });
      datasets6.push({
        label: "Signal State Level (G=1.0, Y=0.5, R=0.1)",
        data: alignedState,
        borderColor: "#22c55e",
        stepped: true,
        borderWidth: 1.5,
        pointRadius: 0,
        spanGaps: false,
      });
    }
    upsertChart("chart-starv-signal", Object.assign(
      () => ({
        type: "line",
        data: { labels: tsLabels, datasets: datasets6 },
        options: baseOptions("Simulation Time (s)", "Normalized Level"),
      }),
      { fallbackText: "Aging score & signal timeline." }
    ));
  }

  function finiteOrNull(v) {
    if (v === null || v === undefined || typeof v === "boolean") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function renderComparisonCharts(members, runType) {
    const labels = members.map((m) => m.label);
    const getSum = (m) => (m && (m.metrics || (m.run && m.run.metrics && m.run.metrics.summary))) || null;
    const isCompleted = (m) => (m.status || (m.run && m.run.status)) === "COMPLETED";

    const obsWait = members.map((m) => {
      const s = isCompleted(m) ? getSum(m) : null;
      return s ? finiteOrNull(runType === "single_intersection" ? s.observed_all_avg_queued_wait_sec : s.observed_all_avg_network_wait_sec) : null;
    });
    const compWait = members.map((m) => {
      const s = isCompleted(m) ? getSum(m) : null;
      return s ? finiteOrNull(runType === "single_intersection" ? s.completed_avg_queued_wait_sec : s.completed_avg_network_wait_sec) : null;
    });
    const tp = members.map((m) => {
      const s = isCompleted(m) ? getSum(m) : null;
      return s ? finiteOrNull(runType === "single_intersection" ? s.throughput_vpm : s.network_exit_throughput_vpm) : null;
    });
    const exits = members.map((m) => {
      const s = isCompleted(m) ? getSum(m) : null;
      return s ? finiteOrNull(runType === "single_intersection" ? s.total_departures : s.final_network_exits) : null;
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
      { fallbackText: "Comparison waiting chart rendered (unavailable entries omitted)." }
    ));

    const dualOpts = baseOptions("Configuration", "Throughput (vpm)");
    dualOpts.scales.y1 = {
      type: "linear",
      position: "right",
      beginAtZero: true,
      title: { display: true, text: runType === "single_intersection" ? "Departures (veh)" : "Final Network Exits (veh)", color: "#22d3ee" },
      ticks: { color: "#22d3ee" },
      grid: { drawOnChartArea: false },
    };
    upsertChart("chart-cmp-throughput", Object.assign(
      () => ({
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Throughput (vpm)", data: tp, backgroundColor: "#22c55e", yAxisID: "y" },
            { label: runType === "single_intersection" ? "Departures (veh)" : "Final Network Exits (veh)", data: exits, backgroundColor: "#22d3ee", yAxisID: "y1" },
          ],
        },
        options: dualOpts,
      }),
      { fallbackText: "Comparison throughput & exits rendered on independent axes." }
    ));
  }

  function renderHistoricalCharts(tsData) {
    const covEl = document.getElementById("hist-charts-coverage");
    if (covEl) {
      covEl.textContent = coverageLabelText(tsData);
      covEl.className = `badge ${tsData && tsData.downsampled ? "badge-warning" : "badge-info"}`;
    }

    const timestamps = (tsData && tsData.timestamps) || [];
    const labels = timestamps.map((t) => `${Number(t).toFixed(1)}s`);
    const laneSeries = (tsData && tsData.lane_series) || {};
    const keys = Object.keys(laneSeries);

    const totalQueue = timestamps.map((_, i) => {
      let sum = 0;
      let hasAny = false;
      keys.forEach((k) => {
        const v = laneSeries[k] && laneSeries[k].queued[i];
        if (v !== null && v !== undefined) {
          sum += Number(v);
          hasAny = true;
        }
      });
      return hasAny ? sum : null;
    });
    const peakDensity = timestamps.map((_, i) => {
      const vals = keys.map((k) => laneSeries[k] && laneSeries[k].density[i]).filter((v) => v !== null && v !== undefined);
      return vals.length ? Math.max(...vals.map(Number)) : null;
    });

    upsertChart("chart-hist-profile", Object.assign(
      () => ({
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Total Queued Vehicles (available lanes)", data: totalQueue, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
            { label: "Peak Lane Density", data: peakDensity, borderColor: "#f97316", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
          ],
        },
        options: baseOptions("Time (s)", "Queue / Density"),
      }),
      { fallbackText: coverageLabelText(tsData) }
    ));

    const isVideo = tsData && tsData.source_type === "video";
    if (isVideo) {
      // Never sum global unique tracking counts across lanes for video runs!
      const pcuDatasets = keys.sort().slice(0, 6).map((k, idx) => ({
        label: `${k} PCU (VIDEO / EST.)`,
        data: (laneSeries[k] && laneSeries[k].pcu) || [],
        borderColor: PALETTE[idx % PALETTE.length],
        borderWidth: 2,
        pointRadius: 2,
        spanGaps: false,
      }));
      upsertChart("chart-hist-flow", Object.assign(
        () => ({
          type: "line",
          data: { labels, datasets: pcuDatasets },
          options: baseOptions("Video Time (s)", "Estimated PCU Load"),
        }),
        { fallbackText: "Per-lane estimated PCU load." }
      ));
      return;
    }

    const arr = (tsData && tsData.cumulative_arrivals_sum) || [];
    const dep = (tsData && tsData.cumulative_departures_sum) || [];
    upsertChart("chart-hist-flow", Object.assign(
      () => ({
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Cumulative Arrivals (eligible lanes)", data: arr, borderColor: "#22d3ee", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
            { label: "Cumulative Departures", data: dep, borderColor: "#22c55e", borderWidth: 2, pointRadius: 1.5, spanGaps: false },
          ],
        },
        options: baseOptions("Simulation Time (s)", "Cumulative Vehicles"),
      }),
      { fallbackText: `Arrivals=${arr[arr.length - 1] ?? "N/A"}, Departures=${dep[dep.length - 1] ?? "N/A"}` }
    ));
  }

  function renderVideoCharts(tsData) {
    const timestamps = (tsData && tsData.timestamps) || [];
    const labels = timestamps.map((t) => `${Number(t).toFixed(2)}s`);
    const laneSeries = (tsData && tsData.lane_series) || {};
    const keys = Object.keys(laneSeries).sort();

    const densityDatasets = keys.map((k, idx) => ({
      label: `${k} Density (VIDEO / EST.)`,
      data: (laneSeries[k] && laneSeries[k].density) || [],
      borderColor: PALETTE[idx % PALETTE.length],
      borderWidth: 2,
      pointRadius: 2,
      spanGaps: false,
    }));
    upsertChart("chart-video-density", Object.assign(
      () => ({
        type: "line",
        data: { labels, datasets: densityDatasets },
        options: baseOptions("Video Timestamp (s)", "Estimated Density (PCU/Cap)"),
      }),
      { fallbackText: coverageLabelText(tsData) }
    ));

    const occDatasets = [];
    keys.forEach((k, idx) => {
      occDatasets.push({
        label: `${k} Occ`,
        data: (laneSeries[k] && laneSeries[k].occupancy) || [],
        borderColor: PALETTE[idx % PALETTE.length],
        borderWidth: 2,
        pointRadius: 2,
        spanGaps: false,
      });
      occDatasets.push({
        label: `${k} Queued`,
        data: (laneSeries[k] && laneSeries[k].queued) || [],
        borderColor: PALETTE[idx % PALETTE.length],
        borderDash: [4, 4],
        borderWidth: 1.5,
        pointRadius: 1.5,
        spanGaps: false,
      });
    });
    upsertChart("chart-video-counts", Object.assign(
      () => ({
        type: "line",
        data: { labels, datasets: occDatasets },
        options: baseOptions("Video Timestamp (s)", "Vehicles in Lane"),
      }),
      { fallbackText: "Per-lane estimated occupancy and queue counts." }
    ));
  }

  function renderBenchmarkChart(entries, scenarioLabel) {
    const labels = (entries || []).map((e) => e.label);
    const waitMeans = (entries || []).map((e) => finiteOrNull(e.metrics && e.metrics.observed_all_avg_wait_sec && e.metrics.observed_all_avg_wait_sec.mean));
    const tpMeans = (entries || []).map((e) => finiteOrNull(e.metrics && e.metrics.throughput_vpm && e.metrics.throughput_vpm.mean));

    const opts = baseOptions(`Variants (${scenarioLabel})`, "Obs Avg Wait (sec, Lower Better)");
    opts.scales.y1 = {
      type: "linear",
      position: "right",
      beginAtZero: true,
      title: { display: true, text: "Throughput (vpm, Higher Better)", color: "#22c55e" },
      ticks: { color: "#22c55e" },
      grid: { drawOnChartArea: false },
    };

    upsertChart("chart-bench-multiseed", Object.assign(
      () => ({
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Obs Avg Wait Mean (s)", data: waitMeans, backgroundColor: "#38bdf8", yAxisID: "y" },
            { label: "Throughput Mean (vpm)", data: tpMeans, backgroundColor: "#22c55e", yAxisID: "y1" },
          ],
        },
        options: opts,
      }),
      { fallbackText: `Multi-seed summary for ${scenarioLabel}` }
    ));
  }

  global.TrafficCharts = {
    chartAvailable,
    clearCharts,
    renderSimulationTelemetryCharts,
    renderComparisonCharts,
    renderHistoricalCharts,
    renderVideoCharts,
    renderBenchmarkChart,
  };
})(window);
