// Thin client for the S1 API. Every response is an envelope: {ok: true, data} or {ok: false, error}.
// Dashboard GETs are cached in memory: the dataset is read-only while the backend runs.

const BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/+$/, "");
const SESSION_KEY = "bizoracle.session";
const cache = new Map();

export class ApiError extends Error {
  constructor(status, type, message, extra = {}) {
    super(message || type || "Request failed");
    this.name = "ApiError";
    this.status = status;
    this.type = type;
    this.parameter = extra.parameter;
    this.data = extra.data;
  }
}

function randomId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** The Analyst session id: 8–64 letters, digits or hyphens, generated once and kept in this browser. */
export function sessionId() {
  let id = null;
  try {
    id = localStorage.getItem(SESSION_KEY);
  } catch {
    /* storage unavailable: fall back to a per-page id */
  }
  if (!id || !/^[A-Za-z0-9-]{8,64}$/.test(id)) {
    id = randomId();
    try {
      localStorage.setItem(SESSION_KEY, id);
    } catch {
      /* ignore */
    }
  }
  return id;
}

export function buildUrl(path, params) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== undefined && value !== null && value !== "") query.set(key, String(value));
  }
  const qs = query.toString();
  return `${BASE}${path}${qs ? `?${qs}` : ""}`;
}

async function request(path, { params, method = "GET", body, session = false, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (session) headers["X-Session-Id"] = sessionId();
  let response;
  try {
    response = await fetch(buildUrl(path, params), {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new ApiError(0, "network_error", "The BizOracle API is not reachable. Start the backend and try again.");
  }
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    throw new ApiError(response.status, "invalid_response", `Unexpected response (HTTP ${response.status})`);
  }
  if (!response.ok || !payload || payload.ok !== true) {
    const err = payload?.error || {};
    throw new ApiError(response.status, err.type, err.message, { parameter: err.parameter, data: payload?.data });
  }
  return payload.data;
}

/** GET with an in-memory cache (dashboard data does not change while the backend runs). */
export function get(path, params, { signal, fresh = false } = {}) {
  const url = buildUrl(path, params);
  if (!fresh && cache.has(url)) return cache.get(url);
  const promise = request(path, { params, signal }).catch((error) => {
    cache.delete(url);
    throw error;
  });
  cache.set(url, promise);
  return promise;
}

export const api = {
  health: () => request("/api/health"),
  meta: () => get("/api/meta"),
  kpi: (kpiId, params) => get(`/api/kpis/${encodeURIComponent(kpiId)}`, params),
  summary: (params) => get("/api/dashboard/summary", params),
  trends: (params) => get("/api/dashboard/trends", params),
  categories: (params) => get("/api/dashboard/categories", params),
  products: (params) => get("/api/dashboard/products", params),
  customers: (params) => get("/api/dashboard/customers", params),
  inventory: (params) => get("/api/dashboard/inventory", params),
  returns: (params) => get("/api/dashboard/returns", params),
  expenses: (params) => get("/api/dashboard/expenses", params),
  marketing: (params) => get("/api/dashboard/marketing", params),

  // ML outputs (saved at training time; read-only while the backend runs)
  mlForecast: (params) => get("/api/ml/forecast", params),
  mlAnomalies: (params) => get("/api/ml/anomalies", params),
  mlAnomaly: (id) => get(`/api/ml/anomalies/${encodeURIComponent(id)}`),

  // Analyst: never cached; scoped by the session header
  ask: (question, conversationId) =>
    request("/api/analyst/chat", {
      method: "POST",
      session: true,
      body: conversationId ? { question, conversation_id: conversationId } : { question },
    }),
  conversations: (limit = 50) => request("/api/analyst/conversations", { params: { limit }, session: true }),
  conversation: (id) => request(`/api/analyst/conversations/${encodeURIComponent(id)}`, { session: true }),
};
