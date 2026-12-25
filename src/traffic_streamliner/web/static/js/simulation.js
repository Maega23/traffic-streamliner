/**
 * Single-Intersection Interactive SVG Renderer (Schematic queue-based representation).
 */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => node.setAttribute(k, String(attrs[k])));
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function lightStyle(colorName) {
    const upper = String(colorName || "RED").toUpperCase();
    if (upper === "GREEN") return { fill: "#22c55e", text: "G", stroke: "#86efac" };
    if (upper === "YELLOW") return { fill: "#eab308", text: "Y", stroke: "#fef08a" };
    return { fill: "#ef4444", text: "R", stroke: "#fca5a5" };
  }

  function buildVehicleSlots(lane) {
    const q = Number(lane.queued_count || 0);
    const vt = lane.queued_vehicle_types || {};
    const glyphs = [];
    const order = [
      { key: "truck", code: "T", color: "#f97316", len: 18 },
      { key: "bus", code: "B", color: "#eab308", len: 17 },
      { key: "car", code: "C", color: "#38bdf8", len: 13 },
      { key: "motorcycle", code: "M", color: "#a78bfa", len: 9 },
    ];
    order.forEach((spec) => {
      const cnt = Number(vt[spec.key] || 0);
      for (let i = 0; i < cnt && glyphs.length < 10; i += 1) {
        glyphs.push(spec);
      }
    });
    while (glyphs.length < Math.min(q, 10)) {
      glyphs.push({ key: "vehicle", code: "V", color: "#94a3b8", len: 12 });
    }
    return glyphs;
  }

  function render(snapshotPayload) {
    const svg = document.getElementById("single-intersection-svg");
    const tbody = document.getElementById("single-lane-tbody");
    const decNote = document.getElementById("single-decision-note");
    if (!svg || !tbody) return;

    while (svg.firstChild) svg.removeChild(svg.firstChild);
    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

    const inter = (snapshotPayload.intersections && snapshotPayload.intersections.I1) || null;
    if (!inter) {
      svg.appendChild(svgEl("text", { x: 320, y: 260, fill: "#94a3b8", "text-anchor": "middle" }, "No I1 telemetry available"));
      return;
    }

    const lanes = inter.lanes || {};
    const lights = inter.approach_lights || {};

    // Road geometry
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 640, height: 520, fill: "#090f1d" }));
    // Horizontal & Vertical roads
    svg.appendChild(svgEl("rect", { x: 0, y: 195, width: 640, height: 130, fill: "#1e293b" }));
    svg.appendChild(svgEl("rect", { x: 255, y: 0, width: 130, height: 520, fill: "#1e293b" }));
    // Intersection box
    svg.appendChild(svgEl("rect", { x: 255, y: 195, width: 130, height: 130, fill: "#263248", stroke: "#475569", "stroke-width": 1.5 }));
    // Center dividers
    svg.appendChild(svgEl("line", { x1: 320, y1: 0, x2: 320, y2: 195, stroke: "#facc15", "stroke-dasharray": "8,6", "stroke-width": 2 }));
    svg.appendChild(svgEl("line", { x1: 320, y1: 325, x2: 320, y2: 520, stroke: "#facc15", "stroke-dasharray": "8,6", "stroke-width": 2 }));
    svg.appendChild(svgEl("line", { x1: 0, y1: 260, x2: 255, y2: 260, stroke: "#facc15", "stroke-dasharray": "8,6", "stroke-width": 2 }));
    svg.appendChild(svgEl("line", { x1: 385, y1: 260, x2: 640, y2: 260, stroke: "#facc15", "stroke-dasharray": "8,6", "stroke-width": 2 }));

    // Stop lines (incoming lanes are right-hand driving side entering intersection)
    const stopLines = [
      { x1: 257, y1: 194, x2: 318, y2: 194 }, // N incoming (top-left, heading south)
      { x1: 322, y1: 326, x2: 383, y2: 326 }, // S incoming (bottom-right, heading north)
      { x1: 386, y1: 197, x2: 386, y2: 258 }, // E incoming (right-top, heading west)
      { x1: 254, y1: 262, x2: 254, y2: 323 }, // W incoming (left-bottom, heading east)
    ];
    stopLines.forEach((sl) => {
      svg.appendChild(svgEl("line", { x1: sl.x1, y1: sl.y1, x2: sl.x2, y2: sl.y2, stroke: "#f8fafc", "stroke-width": 3.5 }));
    });

    // Outgoing labels (clear separation from incoming lanes)
    svg.appendChild(svgEl("text", { x: 352, y: 24, fill: "#64748b", "font-size": 10, "text-anchor": "middle" }, "OUT N"));
    svg.appendChild(svgEl("text", { x: 288, y: 506, fill: "#64748b", "font-size": 10, "text-anchor": "middle" }, "OUT S"));
    svg.appendChild(svgEl("text", { x: 604, y: 294, fill: "#64748b", "font-size": 10, "text-anchor": "middle" }, "OUT E"));
    svg.appendChild(svgEl("text", { x: 36, y: 230, fill: "#64748b", "font-size": 10, "text-anchor": "middle" }, "OUT W"));

    const approachGeom = {
      N: { sigX: 228, sigY: 168, qStartX: 287, qStartY: 175, dx: 0, dy: -16, badgeX: 145, badgeY: 74, dir: "vert" },
      S: { sigX: 412, sigY: 352, qStartX: 352, qStartY: 344, dx: 0, dy: 16, badgeX: 495, badgeY: 425, dir: "vert" },
      E: { sigX: 412, sigY: 168, qStartX: 404, qStartY: 228, dx: 18, dy: 0, badgeX: 525, badgeY: 120, dir: "horiz" },
      W: { sigX: 228, sigY: 352, qStartX: 236, qStartY: 292, dx: -18, dy: 0, badgeX: 115, badgeY: 405, dir: "horiz" },
    };

    ["N", "S", "E", "W"].forEach((app) => {
      const g = approachGeom[app];
      const lane = lanes[app] || Object.values(lanes).find((l) => l.approach === app) || {};
      const st = lightStyle(lights[app]);

      // Signal head + accessible letter
      svg.appendChild(svgEl("circle", { cx: g.sigX, cy: g.sigY, r: 16, fill: st.fill, stroke: st.stroke, "stroke-width": 2.5 }));
      svg.appendChild(svgEl("text", { x: g.sigX, y: g.sigY + 4.5, fill: "#090f1d", "font-weight": 800, "font-size": 13, "text-anchor": "middle" }, st.text));

      // Schematic queued vehicles strictly from actual backend queued_count
      const slots = buildVehicleSlots(lane);
      slots.forEach((slot, i) => {
        const cx = g.qStartX + g.dx * i;
        const cy = g.qStartY + g.dy * i;
        const w = g.dir === "vert" ? 18 : slot.len;
        const h = g.dir === "vert" ? slot.len : 18;
        svg.appendChild(svgEl("rect", {
          x: cx - w / 2,
          y: cy - h / 2,
          width: w,
          height: h,
          rx: 3,
          fill: slot.color,
          stroke: "#090f1d",
          "stroke-width": 1,
        }));
        svg.appendChild(svgEl("text", { x: cx, y: cy + 3.5, fill: "#090f1d", "font-size": 8.5, "font-weight": 800, "text-anchor": "middle" }, slot.code));
      });

      // Approach info callout card
      const qCount = Number(lane.queued_count || 0);
      const ovfCount = Number(lane.overflow_count || 0);
      const dens = Number(lane.density_score || 0);
      const waitSec = lane.oldest_queued_wait_sec !== null && lane.oldest_queued_wait_sec !== undefined
        ? `${Number(lane.oldest_queued_wait_sec).toFixed(1)}s`
        : "—";
      const starv = Boolean(lane.starvation_triggered);

      svg.appendChild(svgEl("rect", {
        x: g.badgeX - 88,
        y: g.badgeY - 38,
        width: 176,
        height: 76,
        rx: 6,
        fill: "#111827",
        stroke: starv ? "#ef4444" : "#334155",
        "stroke-width": starv ? 2 : 1,
      }));
      svg.appendChild(svgEl("text", {
        x: g.badgeX - 78,
        y: g.badgeY - 19,
        fill: starv ? "#fca5a5" : "#38bdf8",
        "font-size": 11.5,
        "font-weight": 700,
      }, `${app} Incoming (${st.text})${starv ? " ★STARV" : ""}`));
      svg.appendChild(svgEl("text", {
        x: g.badgeX - 78,
        y: g.badgeY - 2,
        fill: "#e2e8f0",
        "font-size": 10.5,
      }, `Q: ${qCount}  Ovf: ${ovfCount}  Occ: ${Number(lane.occupancy_count || 0)}`));
      svg.appendChild(svgEl("text", {
        x: g.badgeX - 78,
        y: g.badgeY + 14,
        fill: "#cbd5e1",
        "font-size": 10.5,
      }, `Dens: ${dens.toFixed(2)} (${lane.congestion_level || "low"})`));
      svg.appendChild(svgEl("text", {
        x: g.badgeX - 78,
        y: g.badgeY + 30,
        fill: "#94a3b8",
        "font-size": 10,
      }, `Oldest Wait: ${waitSec}`));
    });

    // Center phase / countdown HUD inside intersection
    svg.appendChild(svgEl("text", { x: 320, y: 252, fill: "#f8fafc", "font-size": 11.5, "font-weight": 700, "text-anchor": "middle" }, inter.signal_state || "ALL_RED"));
    svg.appendChild(svgEl("text", { x: 320, y: 268, fill: "#22d3ee", "font-size": 11, "text-anchor": "middle" }, `${inter.active_phase_id || "—"}`));
    svg.appendChild(svgEl("text", { x: 320, y: 284, fill: "#cbd5e1", "font-size": 10.5, "text-anchor": "middle" }, `Rem: ${Number(inter.remaining_sec || 0).toFixed(1)}s`));

    // Legend bar at bottom-left
    svg.appendChild(svgEl("text", { x: 14, y: 510, fill: "#94a3b8", "font-size": 9.5 }, "Glyphs: C=Car M=Motorcycle B=Bus T=Truck (schematic up to 10 shown; exact totals in table)"));

    // Populate lane telemetry table
    Object.values(lanes).forEach((ln) => {
      const lt = lights[ln.approach] || "RED";
      const st = lightStyle(lt);
      const waitTxt = ln.oldest_queued_wait_sec !== null && ln.oldest_queued_wait_sec !== undefined
        ? `${Number(ln.oldest_queued_wait_sec).toFixed(1)}s`
        : "—";
      const tr = global.TrafficAPI.el("tr", null, [
        global.TrafficAPI.el("td", { textContent: `${ln.lane_id} (${ln.approach})` }),
        global.TrafficAPI.el("td", { textContent: ln.lane_role || "incoming" }),
        global.TrafficAPI.el("td", null, global.TrafficAPI.el("span", {
          className: `badge ${lt === "GREEN" ? "badge-ok" : lt === "YELLOW" ? "badge-warning" : "badge-danger"}`,
          textContent: `${lt} (${st.text})`,
        })),
        global.TrafficAPI.el("td", { textContent: `${ln.occupancy_count} / ${ln.queued_count} / ${ln.overflow_count}` }),
        global.TrafficAPI.el("td", { textContent: `${Number(ln.density_score || 0).toFixed(2)} (${ln.congestion_level})` }),
        global.TrafficAPI.el("td", { textContent: waitTxt }),
        global.TrafficAPI.el("td", { textContent: ln.starvation_triggered ? `TRIGGERED (${Number(ln.aging_score || 0).toFixed(2)})` : `OK (${Number(ln.aging_score || 0).toFixed(2)})` }),
      ]);
      tbody.appendChild(tr);
    });

    if (decNote) {
      const d = inter.last_decision;
      decNote.textContent = d
        ? `Latest Decision [${d.algorithm}]: phase=${d.recommended_phase_id}, green=${Number(d.recommended_green_sec).toFixed(1)}s, score=${Number(d.priority_score).toFixed(3)} — ${d.reason}`
        : "Latest Scheduler Decision: Initial all-red clearance or awaiting decision checkpoint.";
    }
  }

  global.SingleIntersectionViz = { render };
})(window);
