/**
 * Multi-Intersection 2x2 Road Network SVG Renderer & Node/Link Inspector.
 */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  let selectedItem = { type: "intersection", id: "I1" };
  let lastSnapshot = null;
  let lastTopology = null;

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => node.setAttribute(k, String(attrs[k])));
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function signalColor(sig) {
    const u = String(sig || "RED").toUpperCase();
    if (u === "GREEN") return "#22c55e";
    if (u === "YELLOW") return "#eab308";
    return "#ef4444";
  }

  function nodeCoords(topoIntersections) {
    const pos = {};
    (topoIntersections || []).forEach((n, idx) => {
      const gx = n.grid_pos && n.grid_pos.length >= 2 ? Number(n.grid_pos[0]) : idx % 2;
      const gy = n.grid_pos && n.grid_pos.length >= 2 ? Number(n.grid_pos[1]) : Math.floor(idx / 2);
      pos[n.intersection_id] = {
        x: 185 + gx * 390,
        y: 140 + gy * 255,
        meta: n,
      };
    });
    return pos;
  }

  function renderInspector() {
    const box = document.getElementById("network-inspector-body");
    if (!box || !lastSnapshot) return;
    while (box.firstChild) box.removeChild(box.firstChild);

    const api = global.TrafficAPI;
    if (selectedItem.type === "link") {
      const lk = (lastSnapshot.links && lastSnapshot.links[selectedItem.id]) || null;
      if (!lk) {
        box.appendChild(api.el("p", { className: "muted-text", textContent: `Select a link to inspect (${selectedItem.id} unavailable).` }));
        return;
      }
      const list = api.el("dl", { className: "metric-def-list" }, [
        api.el("div", null, [api.el("dt", { textContent: "Link ID & Direction" }), api.el("dd", { textContent: `${lk.link_id} (${lk.from_intersection_id}:${lk.from_approach} → ${lk.to_intersection_id}:${lk.to_approach})` })]),
        api.el("div", null, [api.el("dt", { textContent: "Occupied + Reserved / Capacity" }), api.el("dd", { textContent: `${api.fmtNum(lk.occupied_pcu)} + ${api.fmtNum(lk.reserved_pcu)} = ${api.fmtNum(lk.occupied_and_reserved_pcu)} / ${api.fmtNum(lk.capacity_pcu)} PCU` })]),
        api.el("div", null, [api.el("dt", { textContent: "Occupancy Ratio & Available" }), api.el("dd", { textContent: `${api.fmtPct(lk.occupancy_ratio)} (Available receiving: ${api.fmtNum(lk.available_receiving_pcu)} PCU)` })]),
        api.el("div", null, [api.el("dt", { textContent: "Transit vs Link-End Waiting" }), api.el("dd", { textContent: `In Transit: ${lk.in_transit_count} veh | Waiting at Downstream End: ${api.fmtNum(lk.waiting_at_downstream_pcu)} PCU` })]),
      ]);
      box.appendChild(list);
      return;
    }

    const inter = (lastSnapshot.intersections && lastSnapshot.intersections[selectedItem.id]) || null;
    if (!inter) {
      box.appendChild(api.el("p", { className: "muted-text", textContent: "Click an intersection node to inspect live lanes." }));
      return;
    }
    box.appendChild(api.el("p", {
      className: "small-note",
      textContent: `${inter.intersection_id}: ${inter.signal_state} | Phase=${inter.active_phase_id || "—"} | Rem=${Number(inter.remaining_sec || 0).toFixed(1)}s | Blocked=[${(inter.blocked_phases || []).join(", ") || "None"}]`,
    }));
    const rows = Object.values(inter.lanes || {}).map((ln) =>
      api.el("tr", null, [
        api.el("td", { textContent: ln.lane_id }),
        api.el("td", { textContent: (inter.approach_lights || {})[ln.approach] || "RED" }),
        api.el("td", { textContent: `${ln.queued_count} (+${ln.overflow_count})` }),
        api.el("td", { textContent: Number(ln.density_score || 0).toFixed(2) }),
        api.el("td", { textContent: ln.starvation_triggered ? "STARV" : (ln.green_wave_bonus > 0 ? `+GW ${ln.green_wave_bonus.toFixed(2)}` : "OK") }),
      ])
    );
    const tbl = api.el("table", { className: "data-table compact" }, [
      api.el("thead", null, api.el("tr", null, [
        api.el("th", { textContent: "Lane" }),
        api.el("th", { textContent: "Light" }),
        api.el("th", { textContent: "Q (Ovf)" }),
        api.el("th", { textContent: "Dens" }),
        api.el("th", { textContent: "Alert" }),
      ])),
      api.el("tbody", null, rows),
    ]);
    box.appendChild(api.el("div", { className: "table-scroll" }, tbl));
  }

  function render(snapshotPayload, topology) {
    lastSnapshot = snapshotPayload;
    if (topology) lastTopology = topology;

    const svg = document.getElementById("network-map-svg");
    const linksTbody = document.getElementById("live-links-tbody");
    if (!svg) return;

    while (svg.firstChild) svg.removeChild(svg.firstChild);

    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 760, height: 540, fill: "#090f1d" }));
    const defs = svgEl("defs");
    [["arrow-norm", "#38bdf8"], ["arrow-warn", "#facc15"], ["arrow-crit", "#ef4444"]].forEach(([id, color]) => {
      const marker = svgEl("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
      marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: color }));
      defs.appendChild(marker);
    });
    svg.appendChild(defs);

    const coords = nodeCoords(lastTopology ? lastTopology.intersections : []);
    const linksMeta = lastTopology ? lastTopology.links || [] : [];
    const liveLinks = snapshotPayload.links || {};

    // Draw all 8 directed road links with lateral offsets so opposing pairs never overlap
    linksMeta.forEach((lkMeta) => {
      const src = coords[lkMeta.from_intersection_id];
      const dst = coords[lkMeta.to_intersection_id];
      if (!src || !dst) return;

      const dx = dst.x - src.x;
      const dy = dst.y - src.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;
      // Right-hand side normal offset separates opposite directions cleanly
      const nx = -uy * 18;
      const ny = ux * 18;
      const pad = 64;
      const x1 = src.x + ux * pad + nx;
      const y1 = src.y + uy * pad + ny;
      const x2 = dst.x - ux * pad + nx;
      const y2 = dst.y - uy * pad + ny;

      const lk = liveLinks[lkMeta.link_id] || {
        link_id: lkMeta.link_id,
        occupancy_ratio: 0,
        occupied_and_reserved_pcu: 0,
        capacity_pcu: lkMeta.capacity_pcu,
        in_transit_count: 0,
        waiting_at_downstream_pcu: 0,
      };
      const ratio = Number(lk.occupancy_ratio || 0);
      const isCrit = ratio >= 0.8;
      const isWarn = ratio >= 0.5 && ratio < 0.8;
      const stroke = isCrit ? "#ef4444" : isWarn ? "#eab308" : "#38bdf8";
      const markerUrl = isCrit ? "url(#arrow-crit)" : isWarn ? "url(#arrow-warn)" : "url(#arrow-norm)";
      const isSel = selectedItem.type === "link" && selectedItem.id === lkMeta.link_id;

      const grp = svgEl("g", { style: "cursor:pointer" });
      grp.addEventListener("click", () => {
        selectedItem = { type: "link", id: lkMeta.link_id };
        render(lastSnapshot, lastTopology);
      });

      grp.appendChild(svgEl("line", {
        x1, y1, x2, y2,
        stroke,
        "stroke-width": isSel ? 5 : 3,
        "marker-end": markerUrl,
        opacity: 0.9,
      }));

      const mx = (x1 + x2) / 2 + (-uy * 12);
      const my = (y1 + y2) / 2 + (ux * 12);
      grp.appendChild(svgEl("rect", {
        x: mx - 42, y: my - 11, width: 84, height: 22, rx: 4,
        fill: "#111827", stroke: isSel ? "#22d3ee" : "#334155", "stroke-width": isSel ? 1.8 : 1,
      }));
      grp.appendChild(svgEl("text", {
        x: mx, y: my + 3.5, fill: "#e2e8f0", "font-size": 9.5, "font-weight": 600, "text-anchor": "middle",
      }, `${Math.round(ratio * 100)}% | T:${lk.in_transit_count} W:${Number(lk.waiting_at_downstream_pcu || 0).toFixed(0)}`));
      svg.appendChild(grp);
    });

    // Draw intersection boxes I1..I4
    Object.keys(coords).sort().forEach((iid) => {
      const c = coords[iid];
      const inter = (snapshotPayload.intersections && snapshotPayload.intersections[iid]) || {};
      const lanes = inter.lanes || {};
      const lights = inter.approach_lights || {};
      const totalQ = Object.values(lanes).reduce((a, l) => a + Number(l.queued_count || 0), 0);
      const hasStarv = Object.values(lanes).some((l) => Boolean(l.starvation_triggered));
      const blockedCount = (inter.blocked_phases || []).length;
      const gwMax = Object.values(lanes).reduce((a, l) => Math.max(a, Number(l.green_wave_bonus || 0)), 0);
      const isSel = selectedItem.type === "intersection" && selectedItem.id === iid;

      const grp = svgEl("g", { style: "cursor:pointer" });
      grp.addEventListener("click", () => {
        selectedItem = { type: "intersection", id: iid };
        render(lastSnapshot, lastTopology);
      });

      grp.appendChild(svgEl("rect", {
        x: c.x - 58, y: c.y - 52, width: 116, height: 104, rx: 10,
        fill: "#172033",
        stroke: isSel ? "#22d3ee" : (hasStarv ? "#ef4444" : "#475569"),
        "stroke-width": isSel || hasStarv ? 2.6 : 1.5,
      }));

      // Per-approach signal dots around intersection perimeter
      const dotPos = {
        N: { dx: 0, dy: -41 },
        S: { dx: 0, dy: 41 },
        E: { dx: 45, dy: 0 },
        W: { dx: -45, dy: 0 },
      };
      ["N", "S", "E", "W"].forEach((app) => {
        const dp = dotPos[app];
        const col = signalColor(lights[app]);
        grp.appendChild(svgEl("circle", { cx: c.x + dp.dx, cy: c.y + dp.dy, r: 6.5, fill: col, stroke: "#090f1d", "stroke-width": 1.2 }));
      });

      grp.appendChild(svgEl("text", { x: c.x, y: c.y - 16, fill: "#f8fafc", "font-size": 13, "font-weight": 800, "text-anchor": "middle" }, iid));
      grp.appendChild(svgEl("text", { x: c.x, y: c.y, fill: "#38bdf8", "font-size": 10.5, "font-weight": 600, "text-anchor": "middle" }, `${inter.active_phase_id || "—"} (${inter.signal_state || "ALL_RED"})`));
      grp.appendChild(svgEl("text", { x: c.x, y: c.y + 15, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle" }, `Queue: ${totalQ} | Rem: ${Number(inter.remaining_sec || 0).toFixed(1)}s`));

      const flags = [];
      if (hasStarv) flags.push("STARV");
      if (blockedCount > 0) flags.push(`BLK:${blockedCount}`);
      if (gwMax > 0) flags.push("GW");
      if (flags.length > 0) {
        grp.appendChild(svgEl("text", { x: c.x, y: c.y + 30, fill: hasStarv ? "#fca5a5" : "#fde047", "font-size": 9.5, "font-weight": 700, "text-anchor": "middle" }, flags.join(" · ")));
      }
      svg.appendChild(grp);
    });

    // Update Connecting Links summary table
    if (linksTbody) {
      while (linksTbody.firstChild) linksTbody.removeChild(linksTbody.firstChild);
      const entries = Object.values(liveLinks);
      if (entries.length === 0) {
        const tr = global.TrafficAPI.el("tr", null, global.TrafficAPI.el("td", { colSpan: 5, className: "muted-center", textContent: "Single-intersection run or no links active." }));
        linksTbody.appendChild(tr);
      } else {
        entries.sort((a, b) => a.link_id.localeCompare(b.link_id)).forEach((lk) => {
          const api = global.TrafficAPI;
          const tr = api.el("tr", null, [
            api.el("td", { textContent: lk.link_id }),
            api.el("td", { textContent: `${api.fmtNum(lk.occupied_pcu, 1)} + ${api.fmtNum(lk.reserved_pcu, 1)} / ${api.fmtNum(lk.capacity_pcu, 1)}` }),
            api.el("td", { textContent: api.fmtPct(lk.occupancy_ratio) }),
            api.el("td", { textContent: String(lk.in_transit_count ?? 0) }),
            api.el("td", { textContent: api.fmtNum(lk.waiting_at_downstream_pcu, 1) }),
          ]);
          linksTbody.appendChild(tr);
        });
      }
    }

    renderInspector();
  }

  global.NetworkViz = { render };
})(window);
