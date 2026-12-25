/**
 * Asynchronous Algorithm Comparison panel (`HTTP 202`, progress polling, ablation,
 * strict unavailable-metric handling, and Phase 12 statistical report compatibility).
 */
(function (global) {
  "use strict";

  const api = global.TrafficAPI;
  let activeCid = null;
  let poller = null;
  let scenariosCache = { single_intersection: [], multi_intersection: [] };
  let benchmarkCache = null;

  function setError(msg) {
    const box = document.getElementById("cmp-form-error");
    if (!box) return;
    if (!msg) {
      box.textContent = "";
      box.classList.add("hidden");
    } else {
      box.textContent = msg;
      box.classList.remove("hidden");
    }
  }

  function populateSelectors(config, schedulersData, scenariosData) {
    scenariosCache = scenariosData || scenariosCache;
    const planSel = document.getElementById("cmp-phase-plan");
    if (planSel && schedulersData && schedulersData.phase_plans) {
      while (planSel.firstChild) planSel.removeChild(planSel.firstChild);
      schedulersData.phase_plans.forEach((pp) => {
        planSel.appendChild(api.el("option", { value: pp, textContent: pp }));
      });
      if (config && config.signal_control) planSel.value = config.signal_control.phase_plan;
    }

    const algoBox = document.getElementById("cmp-algo-checks");
    if (algoBox && schedulersData && schedulersData.schedulers) {
      while (algoBox.firstChild) algoBox.removeChild(algoBox.firstChild);
      schedulersData.schedulers.forEach((sc) => {
        const cb = api.el("input", { type: "checkbox", name: "cmp-algo", value: sc.id, checked: "checked" });
        algoBox.appendChild(api.el("label", { className: "checkbox-field" }, [cb, api.el("span", { textContent: sc.label })]));
      });
    }

    syncModeUI();
  }

  function syncModeUI() {
    const modeSel = document.getElementById("cmp-run-type");
    const scenSel = document.getElementById("cmp-scenario");
    const ablCb = document.getElementById("cmp-ablations");
    const ablWrap = document.getElementById("wrap-cmp-ablations");
    if (!modeSel || !scenSel) return;

    const mode = modeSel.value;
    const list = scenariosCache[mode] || [];
    const prev = scenSel.value;
    while (scenSel.firstChild) scenSel.removeChild(scenSel.firstChild);
    list.forEach((s) => scenSel.appendChild(api.el("option", { value: s, textContent: s })));
    if (list.includes(prev)) scenSel.value = prev;

    const isMulti = mode === "multi_intersection";
    if (ablCb) {
      ablCb.disabled = !isMulti;
      if (!isMulti) ablCb.checked = false;
    }
    if (ablWrap) ablWrap.classList.toggle("disabled", !isMulti);
  }

  function validNum(v) {
    if (v === null || v === undefined || typeof v === "boolean") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function renderResults(comp) {
    const badge = document.getElementById("cmp-status-badge");
    const progBlock = document.getElementById("cmp-progress-block");
    const progLabel = document.getElementById("cmp-progress-label");
    const progPct = document.getElementById("cmp-progress-pct");
    const progFill = document.getElementById("cmp-progress-fill");
    const traceNote = document.getElementById("cmp-trace-note");
    const stopBtn = document.getElementById("btn-stop-comparison");
    const ctxBox = document.getElementById("cmp-loaded-context");
    const warnBox = document.getElementById("cmp-failed-warning");
    const emptyBox = document.getElementById("cmp-empty");
    const resultsWrap = document.getElementById("cmp-results-wrap");
    const tbody = document.getElementById("cmp-results-tbody");

    if (badge) {
      badge.textContent = comp.status;
      badge.className = `badge ${comp.status === "COMPLETED" ? "badge-ok" : comp.status === "FAILED" || comp.status === "STOPPED" ? "badge-danger" : "badge-info"}`;
    }
    if (progBlock) progBlock.classList.remove("hidden");
    const pct = Number(comp.progress_pct || 0);
    if (progLabel) progLabel.textContent = `${comp.completed_members || 0} / ${comp.total_members || 0} members completed (failed: ${comp.failed_members || 0})`;
    if (progPct) progPct.textContent = `${pct.toFixed(0)}%`;
    if (progFill) progFill.style.width = `${pct}%`;
    if (traceNote) traceNote.textContent = `Comparison ID: ${comp.comparison_id} | Shared Trace Hash: ${String(comp.arrival_trace_hash || "").slice(0, 16)}…`;

    if (ctxBox) {
      const cfg = comp.config || {};
      ctxBox.textContent =
        `Displayed Comparison: ${comp.comparison_id} | Mode=${comp.run_type} | Scenario=${comp.scenario} | Seed=${comp.seed} | ` +
        `Duration=${comp.duration_sec}s | Plan=${comp.phase_plan} | Starvation=${cfg.starvation_enabled === false ? "OFF" : "ON"} | ` +
        `TraceHash=${String(comp.arrival_trace_hash || "").slice(0, 12)}…`;
      ctxBox.classList.remove("hidden");
    }

    const active = comp.status === "CREATED" || comp.status === "RUNNING";
    if (stopBtn) stopBtn.disabled = !active;

    const members = comp.members || [];
    const nonCompleted = members.filter((m) => (m.status || (m.run && m.run.status)) !== "COMPLETED");
    if (warnBox) {
      if (nonCompleted.length > 0 && !active) {
        warnBox.textContent = `Non-completed / Incomplete members (${nonCompleted.map((m) => `${m.label}: ${m.status || (m.run ? m.run.status : "missing")}`).join(", ")}). Unavailable metrics are rendered as N/A and omitted from chart bars and best-value highlighting.`;
        warnBox.classList.remove("hidden");
      } else if (comp.error_message) {
        warnBox.textContent = `Comparison error: ${comp.error_message}`;
        warnBox.classList.remove("hidden");
      } else {
        warnBox.classList.add("hidden");
      }
    }

    if (members.length === 0) {
      if (emptyBox) emptyBox.classList.remove("hidden");
      if (resultsWrap) resultsWrap.classList.add("hidden");
      return;
    }

    if (emptyBox) emptyBox.classList.add("hidden");
    if (resultsWrap) resultsWrap.classList.remove("hidden");

    const runType = comp.run_type;
    const isSingle = runType === "single_intersection";

    const extracted = members.map((m) => {
      const st = m.status || (m.run && m.run.status) || "CREATED";
      const s = st === "COMPLETED" ? (m.metrics || (m.run && m.run.metrics && m.run.metrics.summary) || null) : null;
      return {
        label: m.label,
        runId: m.run_id,
        status: st,
        exits: s ? validNum(isSingle ? s.total_departures : s.final_network_exits) : null,
        obsWait: s ? validNum(isSingle ? s.observed_all_avg_queued_wait_sec : s.observed_all_avg_network_wait_sec) : null,
        compWait: s ? validNum(isSingle ? s.completed_avg_queued_wait_sec : s.completed_avg_network_wait_sec) : null,
        maxWait: s ? validNum(isSingle ? s.observed_all_max_queued_wait_sec : s.observed_all_max_network_wait_sec) : null,
        throughput: s ? validNum(isSingle ? s.throughput_vpm : s.network_exit_throughput_vpm) : null,
        twQueue: s ? validNum(isSingle ? s.time_weighted_avg_queue_length : s.network_time_weighted_avg_queue_length) : null,
        peakDens: s ? validNum(m.peak_density ?? s.peak_density ?? s.peak_link_occupancy_ratio) : null,
        normFair: s ? validNum(s.demand_normalized_jains_fairness) : null,
        starv: s ? validNum(s.starvation_event_count) : null,
        spillback: s ? validNum(s.stop_bar_spillback_movement_seconds) : null,
        cons: s ? (m.conservation_verified ?? s.conservation_verified ?? null) : null,
      };
    });

    const completedRows = extracted.filter((x) => x.status === "COMPLETED");
    const bestMin = (key) => {
      const vals = completedRows.map((r) => r[key]).filter((v) => v !== null);
      return vals.length >= 2 ? Math.min(...vals) : null;
    };
    const bestMax = (key) => {
      const vals = completedRows.map((r) => r[key]).filter((v) => v !== null);
      return vals.length >= 2 ? Math.max(...vals) : null;
    };

    const best = {
      exits: bestMax("exits"),
      obsWait: bestMin("obsWait"),
      compWait: bestMin("compWait"),
      maxWait: bestMin("maxWait"),
      throughput: bestMax("throughput"),
      twQueue: bestMin("twQueue"),
      peakDens: bestMin("peakDens"),
      normFair: bestMax("normFair"),
      spillback: bestMin("spillback"),
    };

    const isBest = (row, key, val) =>
      row.status === "COMPLETED" && best[key] !== null && val !== null && Math.abs(val - best[key]) < 1e-6;

    if (tbody) {
      while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
      extracted.forEach((row) => {
        const inspectBtn = api.el("button", {
          type: "button",
          className: "btn btn-secondary btn-sm",
          textContent: "Inspect",
          onClick: () => {
            if (global.TrafficDashboard && row.runId) {
              global.TrafficDashboard.openRunInHistory(row.runId);
            }
          },
        });
        const tr = api.el("tr", null, [
          api.el("td", { textContent: row.label }),
          api.el("td", null, api.el("span", { className: `state-badge state-${row.status}`, textContent: row.status })),
          api.el("td", { className: isBest(row, "exits", row.exits) ? "cell-best" : "", textContent: row.exits !== null ? String(row.exits) : "N/A" }),
          api.el("td", { className: isBest(row, "obsWait", row.obsWait) ? "cell-best" : "", textContent: row.obsWait !== null ? api.fmtNum(row.obsWait) : "N/A" }),
          api.el("td", { className: isBest(row, "compWait", row.compWait) ? "cell-best" : "", textContent: row.compWait !== null ? api.fmtNum(row.compWait) : "N/A" }),
          api.el("td", { className: isBest(row, "maxWait", row.maxWait) ? "cell-best" : "", textContent: row.maxWait !== null ? api.fmtNum(row.maxWait) : "N/A" }),
          api.el("td", { className: isBest(row, "throughput", row.throughput) ? "cell-best" : "", textContent: row.throughput !== null ? api.fmtNum(row.throughput) : "N/A" }),
          api.el("td", { className: isBest(row, "twQueue", row.twQueue) ? "cell-best" : "", textContent: row.twQueue !== null ? api.fmtNum(row.twQueue) : "N/A" }),
          api.el("td", { className: isBest(row, "peakDens", row.peakDens) ? "cell-best" : "", textContent: row.peakDens !== null ? api.fmtNum(row.peakDens) : "N/A" }),
          api.el("td", { className: isBest(row, "normFair", row.normFair) ? "cell-best" : "", textContent: row.normFair !== null ? api.fmtNum(row.normFair, 3) : "N/A" }),
          api.el("td", { textContent: row.starv !== null ? String(row.starv) : "N/A" }),
          api.el("td", { className: isBest(row, "spillback", row.spillback) ? "cell-best" : "", textContent: row.spillback !== null ? api.fmtNum(row.spillback, 1) : "N/A" }),
          api.el("td", { textContent: row.cons === true ? "PASS" : row.cons === false ? "FAIL" : "N/A" }),
          api.el("td", null, inspectBtn),
        ]);
        tbody.appendChild(tr);
      });
    }

    global.TrafficCharts.renderComparisonCharts(members, runType);
  }

  async function refreshRecentComparisons() {
    const sel = document.getElementById("cmp-history-select");
    if (!sel) return;
    try {
      const res = await api.listComparisons({ limit: 25, offset: 0 });
      while (sel.firstChild) sel.removeChild(sel.firstChild);
      sel.appendChild(api.el("option", { value: "", textContent: "— Select a saved comparison —" }));
      (res.items || []).forEach((c) => {
        sel.appendChild(api.el("option", {
          value: c.comparison_id,
          textContent: `${c.comparison_id} | ${c.run_type} | ${c.scenario} (seed ${c.seed}) [${c.status}]`,
        }));
      });
      if (activeCid) sel.value = activeCid;
    } catch (_) {
      // ignore if disconnected; global bar displays API errors
    }
  }

  async function loadComparison(cid) {
    if (!cid) return;
    activeCid = cid;
    stopPolling();
    try {
      const comp = await api.getComparison(cid);
      renderResults(comp);
      if (comp.status === "CREATED" || comp.status === "RUNNING") {
        startPolling(cid);
      }
    } catch (err) {
      setError(err.message);
    }
  }

  function startPolling(cid) {
    stopPolling();
    poller = new api.SafePoller(async (signal) => {
      const comp = await api.getComparison(cid, signal);
      renderResults(comp);
      if (comp.status === "COMPLETED" || comp.status === "FAILED" || comp.status === "STOPPED") {
        await refreshRecentComparisons();
        return false;
      }
      return true;
    }, 900);
    poller.start();
  }

  function stopPolling() {
    if (poller) {
      poller.stop();
      poller = null;
    }
  }

  function init(config, schedulersData, scenariosData) {
    populateSelectors(config, schedulersData, scenariosData);
    const modeSel = document.getElementById("cmp-run-type");
    const form = document.getElementById("cmp-form");
    const stopBtn = document.getElementById("btn-stop-comparison");
    const histSel = document.getElementById("cmp-history-select");

    if (modeSel) modeSel.addEventListener("change", syncModeUI);
    if (histSel) histSel.addEventListener("change", () => loadComparison(histSel.value));

    if (stopBtn) {
      stopBtn.addEventListener("click", async () => {
        if (!activeCid) return;
        stopBtn.disabled = true;
        try {
          const updated = await api.stopComparison(activeCid);
          renderResults(updated);
        } catch (err) {
          setError(err.message);
        }
      });
    }

    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        setError("");
        const selectedAlgos = Array.from(document.querySelectorAll('input[name="cmp-algo"]:checked')).map((el) => el.value);
        if (selectedAlgos.length === 0) {
          setError("Select at least one scheduling algorithm.");
          return;
        }
        const payload = {
          run_type: document.getElementById("cmp-run-type").value,
          scenario: document.getElementById("cmp-scenario").value,
          phase_plan: document.getElementById("cmp-phase-plan").value,
          seed: Number(document.getElementById("cmp-seed").value),
          duration_sec: Number(document.getElementById("cmp-duration").value),
          observation_interval_sec: Number(document.getElementById("cmp-obs-interval").value),
          algorithms: selectedAlgos,
          include_hybrid_ablations: document.getElementById("cmp-ablations").checked,
          starvation_enabled: document.getElementById("cmp-starvation").checked,
        };
        const submitBtn = document.getElementById("btn-start-comparison");
        if (submitBtn) submitBtn.disabled = true;
        try {
          const res = await api.createComparison(payload);
          const comp = res.data;
          activeCid = comp.comparison_id;
          renderResults(comp);
          await refreshRecentComparisons();
          startPolling(comp.comparison_id);
        } catch (err) {
          setError(err.message);
        } finally {
          if (submitBtn) submitBtn.disabled = false;
        }
      });
    }

    refreshRecentComparisons();
    loadLatestBenchmark();
  }

  function renderBenchmarkScenario() {
    const modeSel = document.getElementById("bench-mode-select");
    const scenSel = document.getElementById("bench-scenario-select");
    const tbody = document.getElementById("bench-results-tbody");
    const ciNote = document.getElementById("bench-ci-note");
    if (!benchmarkCache || !benchmarkCache.available || !modeSel || !scenSel || !tbody) return;

    const mode = modeSel.value;
    const scenario = scenSel.value;
    const entries = (benchmarkCache.aggregated_summary || []).filter((e) => e.mode === mode && e.scenario === scenario);
    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

    const fmtStat = (st, dec = 2) => {
      if (!st || st.mean === null || st.mean === undefined) return "N/A";
      const m = Number(st.mean).toFixed(dec);
      if (st.std !== null && st.std !== undefined) return `${m} ± ${Number(st.std).toFixed(dec)}`;
      return m;
    };
    const fmtPct = (p) => {
      if (!p || p.pct_improvement_vs_baseline === null || p.pct_improvement_vs_baseline === undefined) return "N/A";
      const v = Number(p.pct_improvement_vs_baseline);
      return `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`;
    };

    entries.forEach((e) => {
      const m = e.metrics || {};
      const p = e.paired_vs_fixed_time || {};
      tbody.appendChild(api.el("tr", null, [
        api.el("td", { textContent: e.label }),
        api.el("td", { textContent: e.group }),
        api.el("td", { textContent: String(e.seeds_count) }),
        api.el("td", { textContent: fmtStat(m.observed_all_avg_wait_sec) }),
        api.el("td", { textContent: e.variant_id === "fixed_time" ? "Baseline" : fmtPct(p.observed_all_avg_wait_sec) }),
        api.el("td", { textContent: fmtStat(m.completed_avg_wait_sec) }),
        api.el("td", { textContent: fmtStat(m.throughput_vpm) }),
        api.el("td", { textContent: fmtStat(m.jains_fairness_normalized, 3) }),
        api.el("td", { textContent: fmtStat(m.starvation_event_count, 1) }),
        api.el("td", { textContent: fmtStat(m.stop_bar_spillback_movement_seconds, 1) }),
      ]));
    });

    if (ciNote && entries.length > 0) {
      const st = entries[0].metrics && entries[0].metrics.observed_all_avg_wait_sec;
      ciNote.textContent = (st && st.ci_note) ? `${st.ci_note} Conservation verified across all ${benchmarkCache.total_runs} runs: ${benchmarkCache.all_conservation_verified}.` : "";
    }
    if (global.TrafficCharts && global.TrafficCharts.renderBenchmarkChart) {
      global.TrafficCharts.renderBenchmarkChart(entries, `${mode}:${scenario}`);
    }
  }

  function syncBenchmarkScenarios() {
    const modeSel = document.getElementById("bench-mode-select");
    const scenSel = document.getElementById("bench-scenario-select");
    if (!benchmarkCache || !benchmarkCache.available || !modeSel || !scenSel) return;
    const mode = modeSel.value;
    const scens = Array.from(new Set((benchmarkCache.aggregated_summary || []).filter((e) => e.mode === mode).map((e) => e.scenario)));
    while (scenSel.firstChild) scenSel.removeChild(scenSel.firstChild);
    scens.forEach((s) => scenSel.appendChild(api.el("option", { value: s, textContent: s })));
    renderBenchmarkScenario();
  }

  async function loadLatestBenchmark() {
    const emptyBox = document.getElementById("bench-empty");
    const contentBox = document.getElementById("bench-content");
    const subtitle = document.getElementById("bench-subtitle");
    try {
      benchmarkCache = await api.getLatestBenchmark();
      if (!benchmarkCache || !benchmarkCache.available) {
        if (emptyBox) {
          emptyBox.textContent = (benchmarkCache && benchmarkCache.notice) || "No benchmark results generated yet.";
          emptyBox.classList.remove("hidden");
        }
        if (contentBox) contentBox.classList.add("hidden");
        if (subtitle) subtitle.textContent = "Awaiting CLI benchmark execution";
        return;
      }
      if (emptyBox) emptyBox.classList.add("hidden");
      if (contentBox) contentBox.classList.remove("hidden");
      const cfg = benchmarkCache.benchmark_config || {};
      if (subtitle) {
        subtitle.textContent = `Seeds=${JSON.stringify(cfg.seeds || [])} | Duration=${cfg.duration_sec}s | Total Runs=${benchmarkCache.total_runs} | Generated=${benchmarkCache.generated_at_utc}`;
      }
      const modeSel = document.getElementById("bench-mode-select");
      const scenSel = document.getElementById("bench-scenario-select");
      if (modeSel) modeSel.addEventListener("change", syncBenchmarkScenarios);
      if (scenSel) scenSel.addEventListener("change", renderBenchmarkScenario);
      syncBenchmarkScenarios();
    } catch (_) {
      // ignore if disconnected
    }
  }

  global.ComparisonPanel = {
    init,
    refreshRecentComparisons,
    stopPolling,
    resumeIfActive: () => {
      if (activeCid) loadComparison(activeCid);
    },
  };
})(window);
