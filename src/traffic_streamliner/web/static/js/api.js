/**
 * Centralized same-origin REST API client, safe DOM helpers, and non-overlapping poller.
 */
(function (global) {
  "use strict";

  const API_BASE = "/api/v1";

  class ApiError extends Error {
    constructor(status, code, message, details) {
      super(message || `HTTP ${status}`);
      this.name = "ApiError";
      this.status = status;
      this.code = code || "http_error";
      this.details = details || {};
    }
  }

  function escapeHtml(raw) {
    if (raw === null || raw === undefined) return "";
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => {
        const val = attrs[k];
        if (val === undefined || val === null) return;
        if (k === "className") {
          node.className = val;
        } else if (k === "textContent") {
          node.textContent = String(val);
        } else if (k.startsWith("on") && typeof val === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), val);
        } else {
          node.setAttribute(k, String(val));
        }
      });
    }
    if (children !== undefined && children !== null) {
      const list = Array.isArray(children) ? children : [children];
      list.forEach((child) => {
        if (child === null || child === undefined) return;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      });
    }
    return node;
  }

  function fmtNum(v, decimals = 2, fallback = "—") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return fallback;
    return Number(v).toFixed(decimals);
  }

  function fmtPct(v, decimals = 1, fallback = "—") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return fallback;
    return `${(Number(v) * 100).toFixed(decimals)}%`;
  }

  async function requestJson(path, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body !== undefined && typeof opts.body !== "string") {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    let resp;
    try {
      resp = await fetch(`${API_BASE}${path}`, opts);
    } catch (networkErr) {
      if (networkErr && networkErr.name === "AbortError") {
        throw new ApiError(0, "aborted", "Request aborted", {});
      }
      throw new ApiError(
        0,
        "backend_disconnected",
        "Unable to reach Traffic Streamliner backend API (check local Flask server).",
        {}
      );
    }

    const text = await resp.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_) {
        data = null;
      }
    }

    if (!resp.ok) {
      const errObj = data && data.error ? data.error : {};
      let msg = errObj.message || `Request failed with HTTP ${resp.status}`;
      if (resp.status === 429) {
        msg = errObj.message || "Too many concurrent requests or active sessions; retry shortly.";
      }
      throw new ApiError(resp.status, errObj.code || "http_error", msg, errObj.details || {});
    }

    return { status: resp.status, data };
  }

  /**
   * Serial non-overlapping poller ensuring at most one in-flight async poll at a time.
   */
  class SafePoller {
    constructor(fn, intervalMs) {
      this._fn = fn;
      this._intervalMs = intervalMs || 900;
      this._timer = null;
      this._running = false;
      this._inFlight = false;
      this._abort = null;
    }

    start() {
      if (this._running) return;
      this._running = true;
      this._schedule(0);
    }

    stop() {
      this._running = false;
      if (this._timer !== null) {
        clearTimeout(this._timer);
        this._timer = null;
      }
      if (this._abort) {
        this._abort.abort();
        this._abort = null;
      }
    }

    isActive() {
      return this._running;
    }

    _schedule(delayMs) {
      if (!this._running) return;
      if (this._timer !== null) clearTimeout(this._timer);
      this._timer = setTimeout(() => this._tick(), delayMs);
    }

    async _tick() {
      if (!this._running || this._inFlight) return;
      this._inFlight = true;
      this._abort = typeof AbortController !== "undefined" ? new AbortController() : null;
      let keepGoing = true;
      try {
        keepGoing = await this._fn(this._abort ? this._abort.signal : undefined);
      } catch (err) {
        if (!err || err.code !== "aborted") {
          console.error("Poller callback error:", err);
        }
      } finally {
        this._inFlight = false;
        this._abort = null;
        if (this._running && keepGoing !== false) {
          this._schedule(this._intervalMs);
        } else {
          this._running = false;
        }
      }
    }
  }

  const client = {
    API_BASE,
    ApiError,
    SafePoller,
    escapeHtml,
    el,
    fmtNum,
    fmtPct,

    getHealth: () => requestJson("/health").then((r) => r.data),
    getConfig: () => requestJson("/config").then((r) => r.data),
    getSchedulers: () => requestJson("/schedulers").then((r) => r.data),
    getScenarios: () => requestJson("/scenarios").then((r) => r.data),
    getDefaultTopology: () => requestJson("/network/topology").then((r) => r.data),

    createRun: (payload) => requestJson("/runs", { method: "POST", body: payload }).then((r) => r.data),
    listRuns: (params) => {
      const qs = new URLSearchParams();
      Object.keys(params || {}).forEach((k) => {
        if (params[k] !== undefined && params[k] !== null && params[k] !== "") {
          qs.set(k, String(params[k]));
        }
      });
      const q = qs.toString();
      return requestJson(`/runs${q ? `?${q}` : ""}`).then((r) => r.data);
    },
    getRun: (runId, signal) => requestJson(`/runs/${encodeURIComponent(runId)}`, { signal }).then((r) => r.data),
    deleteRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}`, { method: "DELETE" }).then((r) => r.data),

    startRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/start`, { method: "POST" }).then((r) => r.data),
    pauseRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/pause`, { method: "POST" }).then((r) => r.data),
    resumeRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/resume`, { method: "POST" }).then((r) => r.data),
    stopRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/stop`, { method: "POST" }).then((r) => r.data),
    resetRun: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/reset`, { method: "POST" }).then((r) => r.data),
    stepRun: (runId, payload) =>
      requestJson(`/runs/${encodeURIComponent(runId)}/step`, { method: "POST", body: payload || { steps: 1 } }).then((r) => r.data),

    getSnapshot: (runId, signal) => requestJson(`/runs/${encodeURIComponent(runId)}/snapshot`, { signal }).then((r) => r.data),
    getMetrics: (runId, signal) => requestJson(`/runs/${encodeURIComponent(runId)}/metrics`, { signal }).then((r) => r.data),
    getTimeseries: (runId, maxPoints, signal) =>
      requestJson(`/runs/${encodeURIComponent(runId)}/timeseries?max_points=${encodeURIComponent(maxPoints || 180)}`, { signal }).then((r) => r.data),
    getObservations: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/observations?${qs.toString()}`).then((r) => r.data);
    },
    getSignals: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/signals?${qs.toString()}`).then((r) => r.data);
    },
    getStarvationEvents: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/starvation-events?${qs.toString()}`).then((r) => r.data);
    },
    getCoordinationEvents: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/coordination-events?${qs.toString()}`).then((r) => r.data);
    },
    getLinks: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/links?${qs.toString()}`).then((r) => r.data);
    },
    getVehicles: (runId, params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/runs/${encodeURIComponent(runId)}/vehicles?${qs.toString()}`).then((r) => r.data);
    },
    exportUrl: (runId, format, dataset) =>
      `${API_BASE}/runs/${encodeURIComponent(runId)}/export?format=${encodeURIComponent(format)}&dataset=${encodeURIComponent(dataset || "summary")}`,

    createComparison: (payload) => requestJson("/comparisons", { method: "POST", body: payload }),
    listComparisons: (params) => {
      const qs = new URLSearchParams(params || {});
      return requestJson(`/comparisons?${qs.toString()}`).then((r) => r.data);
    },
    getComparison: (cid, signal) => requestJson(`/comparisons/${encodeURIComponent(cid)}`, { signal }).then((r) => r.data),
    stopComparison: (cid) => requestJson(`/comparisons/${encodeURIComponent(cid)}/stop`, { method: "POST" }).then((r) => r.data),
    getLatestBenchmark: () => requestJson("/benchmarks/latest").then((r) => r.data),

    getVideoSamples: () => requestJson("/video-samples").then((r) => r.data),
    createVideoRun: (payload) => requestJson("/video-runs", { method: "POST", body: payload }).then((r) => r.data),
    ingestVideoObservations: (runId, payload) =>
      requestJson(`/video-runs/${encodeURIComponent(runId)}/observations`, { method: "POST", body: payload }).then((r) => r.data),
  };

  global.TrafficAPI = client;
})(window);
