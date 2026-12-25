/**
 * Persisted Run History panel: filtering, pagination, audit tabs, full-horizon charts,
 * strict provenance gating, JSON/CSV downloads, and confirmation-guarded deletion.
 */
(function (global) {
  "use strict";

  const api = global.TrafficAPI;
  const PAGE_SIZE = 12;
  let offset = 0;
  let totalRuns = 0;
  let loadedItems = [];
  let selectedRun = null;
  let currentSubtab = "transitions";
  let pendingDeleteRunId = null;
  let detailSeq = 0;

  function renderRunTable() {
    const tbody = document.getElementById("hist-runs-tbody");
    const pageInfo = document.getElementById("hist-page-info");
    const prevBtn = document.getElementById("btn-hist-prev");
    const nextBtn = document.getElementById("btn-hist-next");
    if (!tbody) return;

    const search = String((document.getElementById("hist-search") || {}).value || "").trim().toLowerCase();
    const filtered = search
      ? loadedItems.filter((r) => r.run_id.toLowerCase().includes(search) || String(r.scenario || "").toLowerCase().includes(search))
      : loadedItems;

    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
    if (filtered.length === 0) {
      tbody.appendChild(api.el("tr", null, api.el("td", { colSpan: 9, className: "muted-center", textContent: "No persisted runs match the current filters." })));
    } else {
      filtered.forEach((r) => {
        const provText = r.source_type === "video" ? "VIDEO / ESTIMATED" : "SIMULATION / MEASURED";
        const provCls = r.source_type === "video" ? "provenance-video" : "provenance-sim";
        const openBtn = api.el("button", {
          type: "button",
          className: "btn btn-primary btn-sm",
          textContent: "Details",
          onClick: () => openRunDetail(r.run_id),
        });
        const delBtn = api.el("button", {
          type: "button",
          className: "btn btn-danger btn-sm",
          textContent: "Delete",
          onClick: () => requestDelete(r.run_id),
        });
        tbody.appendChild(api.el("tr", null, [
          api.el("td", { textContent: r.run_id }),
          api.el("td", null, [
            api.el("span", { textContent: `${r.run_type} ` }),
            api.el("span", { className: `provenance-badge ${provCls}`, textContent: provText }),
          ]),
          api.el("td", { textContent: r.algorithm }),
          api.el("td", { textContent: r.scenario }),
          api.el("td", { textContent: r.seed }),
          api.el("td", null, api.el("span", { className: `state-badge state-${r.status}`, textContent: r.status })),
          api.el("td", { textContent: `${api.fmtNum(r.current_sim_time_sec, 1)}s / ${api.fmtNum(r.duration_sec, 1)}s` }),
          api.el("td", { textContent: String(r.created_at_utc || "").slice(0, 19).replace("T", " ") }),
          api.el("td", null, api.el("div", { className: "btn-row" }, [openBtn, delBtn])),
        ]));
      });
    }

    if (pageInfo) pageInfo.textContent = `Showing ${filtered.length} of ${totalRuns} persisted runs (offset ${offset})`;
    if (prevBtn) prevBtn.disabled = offset <= 0;
    if (nextBtn) nextBtn.disabled = offset + PAGE_SIZE >= totalRuns;
  }

  async function refreshList() {
    const params = {
      limit: PAGE_SIZE,
      offset,
      run_type: (document.getElementById("hist-filter-type") || {}).value || "",
      algorithm: (document.getElementById("hist-filter-algo") || {}).value || "",
      status: (document.getElementById("hist-filter-status") || {}).value || "",
    };
    try {
      const res = await api.listRuns(params);
      totalRuns = Number(res.total || 0);
      loadedItems = res.items || [];
      renderRunTable();
    } catch (err) {
      if (global.TrafficDashboard) global.TrafficDashboard.showGlobalError(err.message);
    }
  }

  function updateExportLinks(runId) {
    const dsSel = document.getElementById("hist-export-dataset");
    const ds = dsSel ? dsSel.value : "summary";
    const jLink = document.getElementById("btn-export-json");
    const cLink = document.getElementById("btn-export-csv");
    if (jLink) jLink.href = api.exportUrl(runId, "json", ds);
    if (cLink) cLink.href = api.exportUrl(runId, "csv", ds);
  }

  async function loadSubtabData(runId) {
    const thead = document.getElementById("hist-subtable-head");
    const tbody = document.getElementById("hist-subtable-body");
    if (!thead || !tbody) return;
    while (thead.firstChild) thead.removeChild(thead.firstChild);
    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

    try {
      if (currentSubtab === "transitions") {
        const res = await api.getSignals(runId, { limit: 200, offset: 0 });
        const rows = (res.transitions && res.transitions.items) || [];
        thead.appendChild(api.el("tr", null, ["Seq", "t (s)", "Intersection", "From → To", "Phase", "Actual Green (s)", "Reason", "Override"].map((h) => api.el("th", { textContent: h }))));
        rows.forEach((r) => {
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: r.sequence_id }),
            api.el("td", { textContent: api.fmtNum(r.timestamp_sec, 2) }),
            api.el("td", { textContent: r.intersection_id }),
            api.el("td", { textContent: `${r.previous_state} → ${r.next_state}` }),
            api.el("td", { textContent: `${r.previous_phase_id || "—"} → ${r.next_phase_id || "—"}` }),
            api.el("td", { textContent: api.fmtNum(r.actual_green_sec, 2) }),
            api.el("td", { textContent: r.transition_reason }),
            api.el("td", { textContent: r.controller_override ? `Yes (${r.override_reason})` : "No" }),
          ]));
        });
      } else if (currentSubtab === "starvation") {
        const res = await api.getStarvationEvents(runId, { limit: 200, offset: 0 });
        thead.appendChild(api.el("tr", null, ["Seq", "t (s)", "Lane", "Event", "Status", "Wait (s)", "Aging", "Provenance"].map((h) => api.el("th", { textContent: h }))));
        (res.items || []).forEach((r) => {
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: r.sequence_id }),
            api.el("td", { textContent: api.fmtNum(r.timestamp_sec, 2) }),
            api.el("td", { textContent: `${r.intersection_id}:${r.lane_id}` }),
            api.el("td", { textContent: r.event_type }),
            api.el("td", { textContent: r.resolution_status }),
            api.el("td", { textContent: api.fmtNum(r.oldest_queued_wait_sec, 2) }),
            api.el("td", { textContent: api.fmtNum(r.aging_score, 3) }),
            api.el("td", { textContent: `${r.source_type}/${r.metric_precision}` }),
          ]));
        });
      } else if (currentSubtab === "coordination") {
        const res = await api.getCoordinationEvents(runId, { limit: 200, offset: 0 });
        thead.appendChild(api.el("tr", null, ["Seq", "t (s)", "Intersection", "Type", "Phase/Approach", "Link", "Detail"].map((h) => api.el("th", { textContent: h }))));
        (res.items || []).forEach((r) => {
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: r.sequence_id }),
            api.el("td", { textContent: api.fmtNum(r.timestamp_sec, 2) }),
            api.el("td", { textContent: r.intersection_id }),
            api.el("td", { textContent: r.event_type }),
            api.el("td", { textContent: `${r.phase_id || "—"} (${r.approach || "—"})` }),
            api.el("td", { textContent: r.link_id || "—" }),
            api.el("td", { textContent: r.detail || "" }),
          ]));
        });
      } else {
        const res = await api.getVehicles(runId, { limit: 200, offset: 0 });
        const rows = (res.vehicles && res.vehicles.items) || [];
        thead.appendChild(api.el("tr", null, ["Vehicle ID", "Type", "Origin", "Entry (s)", "Exit (s)", "Total Wait (s)", "Service (s)", "Status"].map((h) => api.el("th", { textContent: h }))));
        rows.forEach((r) => {
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: r.vehicle_id }),
            api.el("td", { textContent: `${r.vehicle_type} (${r.pcu_weight})` }),
            api.el("td", { textContent: `${r.entry_intersection_id}:${r.entry_approach}` }),
            api.el("td", { textContent: api.fmtNum(r.network_entry_time_sec, 2) }),
            api.el("td", { textContent: r.final_exit_time_sec !== null ? api.fmtNum(r.final_exit_time_sec, 2) : "In System" }),
            api.el("td", { textContent: api.fmtNum(r.total_network_wait_sec, 2) }),
            api.el("td", { textContent: api.fmtNum(r.accumulated_service_sec, 2) }),
            api.el("td", { textContent: r.status }),
          ]));
        });
      }
      if (tbody.children.length === 0) {
        tbody.appendChild(api.el("tr", null, api.el("td", { colSpan: 8, className: "muted-center", textContent: `No ${currentSubtab} records persisted for this run.` })));
      }
    } catch (err) {
      tbody.appendChild(api.el("tr", null, api.el("td", { colSpan: 8, className: "muted-center", textContent: err.message })));
    }
  }

  async function openRunDetail(runId) {
    const seq = ++detailSeq;
    const card = document.getElementById("hist-detail-card");
    const title = document.getElementById("hist-detail-title");
    const subtitle = document.getElementById("hist-detail-subtitle");
    const warn = document.getElementById("hist-completeness-warning");
    const kpiBox = document.getElementById("hist-detail-kpis");
    const loadStageBtn = document.getElementById("btn-hist-load-stage");
    const openDetBtn = document.getElementById("btn-hist-open-detection");
    if (!card) return;

    global.TrafficCharts.clearCharts(["chart-hist-profile", "chart-hist-flow"]);

    try {
      const [runRow, tsRes] = await Promise.all([
        api.getRun(runId),
        api.getTimeseries(runId, 180),
      ]);
      if (seq !== detailSeq) return;
      selectedRun = runRow;
      card.classList.remove("hidden");
      const isVideo = runRow.source_type === "video" || runRow.run_type === "video_analysis";

      if (title) title.textContent = `Run ${runRow.run_id} (${runRow.status})`;
      if (subtitle) {
        subtitle.textContent = `${runRow.run_type} | scheduler=${runRow.algorithm} | scenario=${runRow.scenario} | seed=${runRow.seed} | provenance=${runRow.source_type.toUpperCase()}/${runRow.metric_precision.toUpperCase()}`;
      }

      if (loadStageBtn) {
        loadStageBtn.disabled = isVideo;
        loadStageBtn.classList.toggle("hidden", isVideo);
        loadStageBtn.title = isVideo ? "VIDEO / ESTIMATED runs cannot be loaded into simulation controls" : "";
      }
      if (openDetBtn) {
        openDetBtn.classList.toggle("hidden", !isVideo);
      }

      if (warn) {
        const gaps = Number(runRow.cursor_gaps_detected || 0);
        if (runRow.telemetry_complete === false || gaps > 0) {
          warn.textContent = `Data completeness warning: ${gaps} event cursor gap(s) detected during simulation buffering; some historical audit events may be incomplete.`;
          warn.classList.remove("hidden");
        } else if (tsRes && tsRes.downsampled) {
          warn.textContent = `Chart coverage notice: displaying ${tsRes.returned_timestamps} evenly sampled complete timestamps across all ${tsRes.total_timestamps} persisted timestamps (${Number(tsRes.coverage_start_sec || 0).toFixed(1)}s–${Number(tsRes.coverage_end_sec || 0).toFixed(1)}s).`;
          warn.classList.remove("hidden");
        } else {
          warn.classList.add("hidden");
        }
      }

      updateExportLinks(runId);

      const s = (runRow.metrics && runRow.metrics.summary) || {};
      if (kpiBox) {
        while (kpiBox.firstChild) kpiBox.removeChild(kpiBox.firstChild);
        let pairs;
        if (isVideo) {
          pairs = [
            ["Provenance", "VIDEO / ESTIMATED"],
            ["Source Clip", runRow.scenario],
            ["Observation Rows", tsRes ? tsRes.total_observation_rows : 0],
            ["Timestamps", tsRes ? tsRes.total_timestamps : 0],
            ["Simulation Controls", "Isolated (N/A)"],
          ];
        } else {
          const isSingle = runRow.run_type === "single_intersection";
          pairs = [
            [isSingle ? "Completed Departures" : "Final Network Exits", isSingle ? (s.total_departures ?? "N/A") : (s.final_network_exits ?? "N/A")],
            ...(isSingle ? [] : [["Intersection Departures", s.total_intersection_departures ?? "N/A"]]),
            ["Obs Avg Wait (s)", s.observed_all_avg_queued_wait_sec !== undefined || s.observed_all_avg_network_wait_sec !== undefined ? api.fmtNum(isSingle ? s.observed_all_avg_queued_wait_sec : s.observed_all_avg_network_wait_sec) : "N/A"],
            ["Throughput (vpm)", s.throughput_vpm !== undefined || s.network_exit_throughput_vpm !== undefined ? api.fmtNum(isSingle ? s.throughput_vpm : s.network_exit_throughput_vpm) : "N/A"],
            ["Starvation Events", s.starvation_event_count ?? 0],
            ["Conservation", s.conservation_verified === true ? "VERIFIED" : s.conservation_verified === false ? "FAILED" : "N/A"],
          ];
        }
        pairs.forEach(([k, v]) => {
          kpiBox.appendChild(api.el("div", { className: "mini-kpi" }, [api.el("span", { textContent: k }), api.el("strong", { textContent: v ?? "N/A" })]));
        });
      }

      global.TrafficCharts.renderHistoricalCharts(tsRes);
      await loadSubtabData(runId);
      card.scrollIntoView({ behavior: "auto", block: "nearest" });
    } catch (err) {
      if (global.TrafficDashboard) global.TrafficDashboard.showGlobalError(err.message);
    }
  }

  function requestDelete(runId) {
    pendingDeleteRunId = runId;
    const dlg = document.getElementById("confirm-delete-dialog");
    const txt = document.getElementById("del-dialog-text");
    if (txt) txt.textContent = `Permanently delete run '${runId}' and all scoped observations, transitions, vehicles, and metrics?`;
    if (dlg && typeof dlg.showModal === "function") {
      dlg.showModal();
    } else if (global.confirm(txt ? txt.textContent : `Delete ${runId}?`)) {
      confirmDelete();
    }
  }

  async function confirmDelete() {
    if (!pendingDeleteRunId) return;
    const rid = pendingDeleteRunId;
    pendingDeleteRunId = null;
    const dlg = document.getElementById("confirm-delete-dialog");
    if (dlg && dlg.open) dlg.close();
    try {
      await api.deleteRun(rid);
      if (selectedRun && selectedRun.run_id === rid) {
        selectedRun = null;
        document.getElementById("hist-detail-card").classList.add("hidden");
      }
      await refreshList();
    } catch (err) {
      if (global.TrafficDashboard) global.TrafficDashboard.showGlobalError(err.message);
    }
  }

  function init() {
    const refreshBtn = document.getElementById("btn-refresh-history");
    const prevBtn = document.getElementById("btn-hist-prev");
    const nextBtn = document.getElementById("btn-hist-next");
    const searchInput = document.getElementById("hist-search");
    const dsSel = document.getElementById("hist-export-dataset");
    const loadStageBtn = document.getElementById("btn-hist-load-stage");
    const openDetBtn = document.getElementById("btn-hist-open-detection");
    const delBtn = document.getElementById("btn-hist-delete");
    const dlgCancel = document.getElementById("btn-del-cancel");
    const dlgConfirm = document.getElementById("btn-del-confirm");

    ["hist-filter-type", "hist-filter-algo", "hist-filter-status"].forEach((id) => {
      const node = document.getElementById(id);
      if (node) {
        node.addEventListener("change", () => {
          offset = 0;
          refreshList();
        });
      }
    });
    if (searchInput) searchInput.addEventListener("input", renderRunTable);
    if (refreshBtn) refreshBtn.addEventListener("click", refreshList);
    if (prevBtn) prevBtn.addEventListener("click", () => { offset = Math.max(0, offset - PAGE_SIZE); refreshList(); });
    if (nextBtn) nextBtn.addEventListener("click", () => { offset += PAGE_SIZE; refreshList(); });
    if (dsSel) dsSel.addEventListener("change", () => { if (selectedRun) updateExportLinks(selectedRun.run_id); });

    document.querySelectorAll("[data-hist-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-hist-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentSubtab = btn.getAttribute("data-hist-tab");
        if (selectedRun) loadSubtabData(selectedRun.run_id);
      });
    });

    if (loadStageBtn) {
      loadStageBtn.addEventListener("click", () => {
        if (selectedRun && selectedRun.source_type !== "video" && global.TrafficDashboard) {
          global.TrafficDashboard.attachExistingRun(selectedRun.run_id);
          global.TrafficDashboard.switchSection("simulation");
        }
      });
    }
    if (openDetBtn) {
      openDetBtn.addEventListener("click", () => {
        if (selectedRun && global.TrafficDashboard) {
          global.TrafficDashboard.switchSection("detection");
          if (global.DetectionPanel) global.DetectionPanel.refreshVideoRuns(selectedRun.run_id);
        }
      });
    }
    if (delBtn) delBtn.addEventListener("click", () => { if (selectedRun) requestDelete(selectedRun.run_id); });
    if (dlgCancel) dlgCancel.addEventListener("click", () => { const d = document.getElementById("confirm-delete-dialog"); if (d && d.open) d.close(); });
    if (dlgConfirm) dlgConfirm.addEventListener("click", confirmDelete);

    refreshList();
  }

  global.HistoryPanel = { init, refreshList, openRunDetail };
})(window);
