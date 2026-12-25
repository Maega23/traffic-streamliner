/**
 * Asynchronous Algorithm Comparison panel (`HTTP 202`, progress polling, ablation, neutral highlights).
 */
(function (global) {
  "use strict";

  const api = global.TrafficAPI;
  let activeCid = null;
  let poller = null;
  let scenariosCache = { single_intersection: [], multi_intersection: [] };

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

  function renderResults(comp) {
    const badge = document.getElementById("cmp-status-badge");
    const progBlock = document.getElementById("cmp-progress-block");
    const progLabel = document.getElementById("cmp-progress-label");
    const progPct = document.getElementById("cmp-progress-pct");
    const progFill = document.getElementById("cmp-progress-fill");
    const traceNote = document.getElementById("cmp-trace-note");
    const stopBtn = document.getElementById("btn-stop-comparison");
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

    const active = comp.status === "CREATED" || comp.status === "RUNNING";
    if (stopBtn) stopBtn.disabled = !active;

    const members = comp.members || [];
    const incomplete = members.filter((m) => (m.status || (m.run && m.run.status)) !== "COMPLETED");
    if (warnBox) {
      if (incomplete.length > 0 && !active) {
        warnBox.textContent = `Incomplete / Failed members detected (${incomplete.map((m) => `${m.label}: ${m.status || (m.run ? m.run.status : "missing")}`).join(", ")}). Metrics below reflect only recorded member outcomes.`;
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
      const s = m.metrics || (m.run && m.run.metrics && m.run.metrics.summary) || {};
      const st = m.status || (m.run && m.run.status) || "CREATED";
      return {
        label: m.label,
        runId: m.run_id,
        status: st,
        exits: isSingle ? s.total_departures : s.final_network_exits,
        obsWait: isSingle ? s.observed_all_avg_queued_wait_sec : s.observed_all_avg_network_wait_sec,
        compWait: isSingle ? s.completed_avg_queued_wait_sec : s.completed_avg_network_wait_sec,
        maxWait: isSingle ? s.observed_all_max_queued_wait_sec : s.observed_all_max_network_wait_sec,
        throughput: isSingle ? s.throughput_vpm : s.network_exit_throughput_vpm,
        twQueue: isSingle ? s.time_weighted_avg_queue_length : s.network_time_weighted_avg_queue_length,
        peakDens: m.peak_density ?? s.peak_density ?? s.peak_link_occupancy_ratio,
        normFair: s.demand_normalized_jains_fairness,
        starv: s.starvation_event_count,
        spillback: s.stop_bar_spillback_movement_seconds ?? 0,
        cons: m.conservation_verified ?? s.conservation_verified,
      };
    });

    const completedRows = extracted.filter((x) => x.status === "COMPLETED");
    const bestMin = (key) => {
      const vals = completedRows.map((r) => r[key]).filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)));
      return vals.length ? Math.min(...vals.map(Number)) : null;
    };
    const bestMax = (key) => {
      const vals = completedRows.map((r) => r[key]).filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)));
      return vals.length ? Math.max(...vals.map(Number)) : null;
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
      row.status === "COMPLETED" && best[key] !== null && val !== null && val !== undefined && Math.abs(Number(val) - best[key]) < 1e-6;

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
          api.el("td", { className: isBest(row, "exits", row.exits) ? "cell-best" : "", textContent: row.exits ?? "—" }),
          api.el("td", { className: isBest(row, "obsWait", row.obsWait) ? "cell-best" : "", textContent: api.fmtNum(row.obsWait) }),
          api.el("td", { className: isBest(row, "compWait", row.compWait) ? "cell-best" : "", textContent: api.fmtNum(row.compWait) }),
          api.el("td", { className: isBest(row, "maxWait", row.maxWait) ? "cell-best" : "", textContent: api.fmtNum(row.maxWait) }),
          api.el("td", { className: isBest(row, "throughput", row.throughput) ? "cell-best" : "", textContent: api.fmtNum(row.throughput) }),
          api.el("td", { className: isBest(row, "twQueue", row.twQueue) ? "cell-best" : "", textContent: api.fmtNum(row.twQueue) }),
          api.el("td", { className: isBest(row, "peakDens", row.peakDens) ? "cell-best" : "", textContent: api.fmtNum(row.peakDens) }),
          api.el("td", { className: isBest(row, "normFair", row.normFair) ? "cell-best" : "", textContent: row.normFair !== null && row.normFair !== undefined ? api.fmtNum(row.normFair, 3) : "—" }),
          api.el("td", { textContent: row.starv ?? "—" }),
          api.el("td", { className: isBest(row, "spillback", row.spillback) ? "cell-best" : "", textContent: api.fmtNum(row.spillback, 1) }),
          api.el("td", { textContent: row.cons === true ? "PASS" : row.cons === false ? "FAIL" : "—" }),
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
