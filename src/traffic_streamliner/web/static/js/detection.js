/**
 * Vehicle Detection & Lane-Density panel (strict VIDEO / ESTIMATED provenance, safe sample viewer & JSON importer).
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
        empty.textContent = "No pre-rendered annotated PNG frames present in data/outputs/. Run the CLI script to generate frames.";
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
      if (notice && samplesData.notice) notice.textContent = samplesData.notice;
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
    if (!runId) {
      if (empty) empty.classList.remove("hidden");
      if (detail) detail.classList.add("hidden");
      return;
    }
    try {
      const res = await api.getObservations(runId, { limit: 500, offset: 0 });
      const rows = res.items || [];
      if (empty) empty.classList.add("hidden");
      if (detail) detail.classList.remove("hidden");
      if (tbody) {
        while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
        rows.forEach((r) => {
          tbody.appendChild(api.el("tr", null, [
            api.el("td", { textContent: api.fmtNum(r.timestamp_sec, 2) }),
            api.el("td", { textContent: `${r.lane_id} (${r.lane_role})` }),
            api.el("td", { textContent: r.occupancy_count }),
            api.el("td", { textContent: r.queued_count }),
            api.el("td", { textContent: api.fmtNum(r.pcu_load, 2) }),
            api.el("td", { textContent: `${api.fmtNum(r.density_score, 2)} (${r.congestion_level})` }),
            api.el("td", { textContent: (r.oldest_queued_wait_sec ?? r.avg_queued_wait_sec) !== null && (r.oldest_queued_wait_sec ?? r.avg_queued_wait_sec) !== undefined ? api.fmtNum(r.oldest_queued_wait_sec ?? r.avg_queued_wait_sec, 1) : "—" }),
            api.el("td", null, api.el("span", { className: "provenance-badge provenance-video", textContent: `${String(r.source_type || "video").toUpperCase()} / ${String(r.metric_precision || "estimated").toUpperCase()}` })),
          ]));
        });
      }
      global.TrafficCharts.renderVideoDensityChart(rows);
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
          textContent: `${r.run_id} | ${r.scenario} [${r.created_at_utc.slice(0, 19)}]`,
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
        try {
          parsed = JSON.parse(document.getElementById("det-json-input").value || "[]");
          if (!Array.isArray(parsed) || parsed.length === 0) {
            throw new Error("Provide a non-empty JSON array of observation objects.");
          }
        } catch (parseErr) {
          if (errBox) { errBox.textContent = parseErr.message; errBox.classList.remove("hidden"); }
          return;
        }

        const sourceLabel = document.getElementById("det-source-label").value.trim();
        const iid = document.getElementById("det-intersection-id").value.trim();
        try {
          const created = await api.createVideoRun({ source_label: sourceLabel, intersection_id: iid });
          await api.ingestVideoObservations(created.run_id, { intersection_id: iid, observations: parsed });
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
