/**
 * Vehicle Detection & Lane-Density panel (strict VIDEO / ESTIMATED provenance,
 * Chiang Mai dict-ROI metadata, full executable CLI commands, and video charts).
 */
(function (global) {
  "use strict";

  const api = global.TrafficAPI;
  let samplesData = null;
  let galleryMode = "lane_frames";

  function renderGallery() {
    const img = document.getElementById("det-sample-img");
    const empty = document.getElementById("det-sample-empty");
    const thumbs = document.getElementById("det-sample-thumbs");
    if (!thumbs || !samplesData) return;

    const list = galleryMode === "frames" ? (samplesData.frames || []) : (samplesData.lane_frames || []);
    while (thumbs.firstChild) thumbs.removeChild(thumbs.firstChild);

    if (list.length === 0) {
      if (img) img.classList.add("hidden");
      if (empty) {
        empty.textContent = "No pre-rendered annotated PNG frames present in data/outputs/. Run the CLI commands below to regenerate frames.";
        empty.classList.remove("hidden");
      }
      return;
    }

    if (empty) empty.classList.add("hidden");
    const selectImg = (item) => {
      if (img) {
        img.src = item.url;
        img.alt = `Annotated sample ${item.filename} (VIDEO / ESTIMATED)`;
        img.classList.remove("hidden");
      }
      Array.from(thumbs.children).forEach((b) => {
        b.classList.toggle("active", b.textContent === item.filename);
      });
    };

    list.forEach((item) => {
      const btn = api.el("button", {
        type: "button",
        className: "btn btn-secondary btn-sm",
        textContent: item.filename,
        onClick: () => selectImg(item),
      });
      thumbs.appendChild(btn);
    });
    selectImg(list[0]);
  }

  async function refreshSamples() {
    try {
      samplesData = await api.getVideoSamples();
      const notice = document.getElementById("det-honest-notice");
      const attrPre = document.getElementById("det-attribution-pre");
      const roiTbody = document.getElementById("det-roi-tbody");
      const cliDet = document.getElementById("det-cli-detection");
      const cliDen = document.getElementById("det-cli-density");
      if (notice && samplesData.notice) notice.textContent = samplesData.notice;
      if (cliDet && samplesData.cli_commands && samplesData.cli_commands.vehicle_detection) {
        cliDet.textContent = samplesData.cli_commands.vehicle_detection;
      }
      if (cliDen && samplesData.cli_commands && samplesData.cli_commands.lane_density) {
        cliDen.textContent = samplesData.cli_commands.lane_density;
      }
      if (attrPre) attrPre.textContent = samplesData.attribution || "No attribution document loaded.";
      if (roiTbody) {
        while (roiTbody.firstChild) roiTbody.removeChild(roiTbody.firstChild);
        const lanes = (samplesData.roi_summary && samplesData.roi_summary.lanes) || [];
        lanes.forEach((ln) => {
          roiTbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: ln.lane_id }),
            api.el("td", { textContent: ln.approach }),
            api.el("td", { textContent: ln.role }),
            api.el("td", { textContent: ln.scheduling_eligible ? "Yes" : "No" }),
            api.el("td", { textContent: ln.observation_available === false ? "No (Unavailable)" : "Yes" }),
            api.el("td", { textContent: ln.capacity_pcu }),
          ]));
        });
      }
      renderGallery();
    } catch (err) {
      const empty = document.getElementById("det-sample-empty");
      if (empty) empty.textContent = err.message;
    }
  }

  async function loadVideoRunObservations(runId) {
    const empty = document.getElementById("det-run-empty");
    const detail = document.getElementById("det-run-detail");
    const tbody = document.getElementById("det-obs-tbody");
    global.TrafficCharts.clearCharts(["chart-video-density", "chart-video-counts"]);
    if (!runId) {
      if (empty) empty.classList.remove("hidden");
      if (detail) detail.classList.add("hidden");
      return;
    }
    try {
      const [obsRes, tsRes] = await Promise.all([
        api.getObservations(runId, { limit: 500, offset: 0 }),
        api.getTimeseries(runId, 180),
      ]);
      const rows = obsRes.items || [];
      if (empty) empty.classList.add("hidden");
      if (detail) detail.classList.remove("hidden");
      if (tbody) {
        while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
        rows.forEach((r) => {
          const isAvail = r.observation_available !== false && r.observation_available !== 0;
          const waitVal = r.oldest_queued_wait_sec ?? r.avg_queued_wait_sec;
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: api.fmtNum(r.timestamp_sec, 2) }),
            api.el("td", { textContent: `${r.lane_id} (${r.lane_role})` }),
            api.el("td", { textContent: isAvail ? String(r.occupancy_count) : "UNAVAILABLE" }),
            api.el("td", { textContent: isAvail ? String(r.queued_count) : "UNAVAILABLE" }),
            api.el("td", { textContent: isAvail ? api.fmtNum(r.pcu_load, 2) : "UNAVAILABLE" }),
            api.el("td", { textContent: isAvail ? `${api.fmtNum(r.density_score, 2)} (${r.congestion_level})` : "UNAVAILABLE" }),
            api.el("td", { textContent: isAvail && waitVal !== null && waitVal !== undefined ? api.fmtNum(waitVal, 1) : "N/A" }),
            api.el("td", null, api.el("span", { className: "provenance-badge provenance-video", textContent: `${String(r.source_type || "video").toUpperCase()} / ${String(r.metric_precision || "estimated").toUpperCase()}` })),
          ]));
        });
      }
      global.TrafficCharts.renderVideoCharts(tsRes);
    } catch (err) {
      if (global.TrafficDashboard) global.TrafficDashboard.showGlobalError(err.message);
    }
  }

  async function refreshVideoRuns(selectRunId) {
    const sel = document.getElementById("det-run-select");
    if (!sel) return;
    try {
      const res = await api.listRuns({ run_type: "video_analysis", limit: 50, offset: 0 });
      const items = res.items || [];
      while (sel.firstChild) sel.removeChild(sel.firstChild);
      if (items.length === 0) {
        sel.appendChild(api.el("option", { value: "", textContent: "— No video_analysis runs persisted —" }));
        await loadVideoRunObservations("");
        return;
      }
      items.forEach((r) => {
        sel.appendChild(api.el("option", {
          value: r.run_id,
          textContent: `${r.run_id} | ${r.scenario} [${r.status}] (${r.created_at_utc.slice(0, 19)})`,
        }));
      });
      if (selectRunId) sel.value = selectRunId;
      await loadVideoRunObservations(sel.value);
    } catch (err) {
      if (global.TrafficDashboard) global.TrafficDashboard.showGlobalError(err.message);
    }
  }

  function init() {
    const btnLane = document.getElementById("btn-gallery-lane");
    const btnDet = document.getElementById("btn-gallery-det");
    const btnRef = document.getElementById("btn-refresh-video-runs");
    const runSel = document.getElementById("det-run-select");
    const importForm = document.getElementById("det-import-form");

    if (btnLane) {
      btnLane.addEventListener("click", () => {
        galleryMode = "lane_frames";
        btnLane.classList.add("active");
        if (btnDet) btnDet.classList.remove("active");
        renderGallery();
      });
    }
    if (btnDet) {
      btnDet.addEventListener("click", () => {
        galleryMode = "frames";
        btnDet.classList.add("active");
        if (btnLane) btnLane.classList.remove("active");
        renderGallery();
      });
    }
    if (btnRef) btnRef.addEventListener("click", () => refreshVideoRuns());
    if (runSel) runSel.addEventListener("change", () => loadVideoRunObservations(runSel.value));

    if (importForm) {
      importForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const errBox = document.getElementById("det-import-error");
        if (errBox) { errBox.textContent = ""; errBox.classList.add("hidden"); }

        let parsed;
        let obsArray;
        let detectedIid = document.getElementById("det-intersection-id").value.trim();
        let detectedLabel = document.getElementById("det-source-label").value.trim();
        try {
          parsed = JSON.parse(document.getElementById("det-json-input").value || "[]");
          if (Array.isArray(parsed)) {
            obsArray = parsed;
          } else if (parsed && typeof parsed === "object" && Array.isArray(parsed.observations)) {
            obsArray = parsed.observations;
            if (parsed.intersection_id) detectedIid = String(parsed.intersection_id);
            if (parsed.source_label) detectedLabel = String(parsed.source_label);
          } else {
            throw new Error("Provide a JSON array of observations or a CLI export object containing 'observations'.");
          }
          if (obsArray.length === 0) {
            throw new Error("Observations list cannot be empty.");
          }
        } catch (parseErr) {
          if (errBox) { errBox.textContent = parseErr.message; errBox.classList.remove("hidden"); }
          return;
        }

        try {
          const created = await api.createVideoRun({ source_label: detectedLabel, intersection_id: detectedIid });
          await api.ingestVideoObservations(created.run_id, { intersection_id: detectedIid, observations: obsArray });
          await refreshVideoRuns(created.run_id);
        } catch (err) {
          if (errBox) { errBox.textContent = err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    refreshSamples();
    refreshVideoRuns();
  }

  global.DetectionPanel = { init, refreshVideoRuns };
})(window);
