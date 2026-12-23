import { recall, remember } from "./storage.js";

const SESSION = "scrub.session";
const UNREACHABLE = "Can't reach the server. Check your connection and try again.";
const NOT_JSON = "The server did not answer properly. Try again in a minute.";

/** A failure with a message that can be shown as it is. */
export class ApiError extends Error {
  constructor(message, { status = 0, code = "" } = {}) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function sessionId() {
  const saved = recall(SESSION);
  if (saved && /^[A-Za-z0-9_-]{16,64}$/.test(saved)) return saved;
  const made = crypto.randomUUID();
  remember(SESSION, made);
  return made;
}

async function call(method, path, { body, session = false, signal } = {}) {
  const headers = {};
  if (body) headers["Content-Type"] = "application/json";
  if (session) headers["X-Session-Id"] = sessionId();
  let response;
  let text;
  try {
    response = await fetch(path, { method, headers, body: body && JSON.stringify(body), signal });
    text = await response.text();
  } catch {
    signal?.throwIfAborted();
    throw new ApiError(UNREACHABLE);
  }
  const { status } = response;
  if (status === 204) return null;
  let reply;
  try {
    reply = JSON.parse(text);
  } catch {
    throw new ApiError(NOT_JSON, { status });
  }
  if (!response.ok) {
    throw new ApiError(reply?.error?.message ?? NOT_JSON, { status, code: reply?.error?.code });
  }
  return reply;
}

export const health = () => call("GET", "/api/health");

export const addVideo = (url) => call("POST", "/api/videos", { body: { url } });

export const getVideo = (id) => call("GET", `/api/videos/${encodeURIComponent(id)}`);

export const getTranscript = (id) =>
  call("GET", `/api/videos/${encodeURIComponent(id)}/transcript`);

export const addTranscript = (id, text) =>
  call("POST", `/api/videos/${encodeURIComponent(id)}/transcript`, { body: { text } });

/** `language` is "" to match the question. */
export const ask = (videoId, question, language, signal) =>
  call("POST", "/api/ask", {
    body: { video_id: videoId, question, ...(language && { language }) },
    session: true,
    signal,
  });

export function getHistory(videoId = null) {
  const query = new URLSearchParams({ limit: "100", ...(videoId && { video_id: videoId }) });
  return call("GET", `/api/history?${query}`, { session: true });
}

export const clearHistory = () => call("DELETE", "/api/history", { session: true });
