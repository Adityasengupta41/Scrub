// Pure functions only: nothing here touches the page, the network or the clock.

export const LANGUAGES = {
  en: { name: "English", tag: "en" },
  hi: { name: "हिंदी", tag: "hi" },
  bn: { name: "বাংলা", tag: "bn" },
  hinglish: { name: "Hinglish", tag: "hi-Latn" },
  banglish: { name: "Banglish", tag: "bn-Latn" },
};

const VIDEO_ID = /^[A-Za-z0-9_-]{11}$/;
const MIN_BAR = 0.08;
// Evidence this soon after the moment starts belongs to it, even when the moment is one point.
const MAIN_GROUP_S = 15;

/** "5:41", or "05:41" when padded. Hours appear only when there are any. */
export function clock(seconds, padded = false) {
  const whole = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const two = (number) => String(number).padStart(2, "0");
  if (hours) return `${hours}:${two(minutes)}:${two(whole % 60)}`;
  return `${padded ? two(minutes) : minutes}:${two(whole % 60)}`;
}

/** The video ID in a YouTube link, or null. The server decides about anything unusual. */
export function videoIdFrom(text) {
  const trimmed = text.trim();
  if (VIDEO_ID.test(trimmed)) return trimmed;
  let url;
  try {
    url = new URL(/^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`);
  } catch {
    return null;
  }
  const host = url.hostname.replace(/^(www|m|music)\./, "");
  const parts = url.pathname.split("/").filter(Boolean);
  let id = null;
  if (host === "youtu.be") id = parts[0];
  else if (host === "youtube.com" || host === "youtube-nocookie.com") {
    id = ["shorts", "embed", "live"].includes(parts[0]) ? parts[1] : url.searchParams.get("v");
  }
  return id && VIDEO_ID.test(id) ? id : null;
}

/** Height of each bar from 0.08 to 1: the words spoken in its slice, next to the busiest slice. */
export function speechBars(lines, duration, count) {
  const words = new Array(count).fill(0);
  const width = duration / count;
  for (const line of lines) {
    const spoken = line.text.split(/\s+/).filter(Boolean).length;
    const [first, last] = barsOf(line, duration, count);
    const length = line.end - line.start;
    for (let i = first; i <= last; i += 1) {
      const inside = Math.min(line.end, (i + 1) * width) - Math.max(line.start, i * width);
      words[i] += first === last || length <= 0 ? spoken : (spoken * Math.max(0, inside)) / length;
    }
  }
  const most = Math.max(...words);
  return words.map((number) => (most > 0 ? Math.max(MIN_BAR, number / most) : MIN_BAR));
}

export function barAt(seconds, duration, count) {
  return Math.min(count - 1, Math.max(0, Math.floor((seconds / duration) * count)));
}

/** First and last bar that a time range touches. A single point is in one bar. */
export function barsOf({ start, end }, duration, count) {
  const first = barAt(start, duration, count);
  const last = Math.min(count - 1, Math.ceil((end / duration) * count) - 1);
  return [first, Math.max(first, last)];
}

/** For each bar "answer", "also" or "": what the answer says about that part of the video. */
export function barKinds(answer, duration, count) {
  const kinds = new Array(count).fill("");
  if (!answer?.covered) return kinds;
  const mark = (range, kind) => {
    const [first, last] = barsOf(range, duration, count);
    kinds.fill(kind, first, last + 1);
  };
  for (const range of [...answer.also_at, ...(answer.retrieval?.matches ?? [])]) mark(range, "also");
  mark(answer.moment, "answer");
  return kinds;
}

export function inMainGroup(line, moment) {
  const until = Math.max(moment.end, moment.start + MAIN_GROUP_S);
  return line.start >= moment.start && line.start <= until;
}

export function cacheChip({ cache, similarity }) {
  if (cache === "exact") return "cache · hit";
  if (cache === "semantic") return `cache · similar ${similarity.toFixed(2)}`;
  return "cache · miss";
}

export function chunksText(count) {
  return count === 1 ? "1 chunk" : `${count} chunks`;
}

/** What was really done for this answer. */
export function pipelineRows(answer) {
  const rows = [];
  const { cache, retrieval } = answer;
  if (cache !== "miss") {
    const value = cache === "exact" ? "exact" : "similar question";
    rows.push({ label: "Answered from cache", value });
  } else if (retrieval) {
    // Answers saved before `retrieval` existed are a miss without it, and skip these rows.
    rows.push({
      label: "Hybrid search · keywords + meaning",
      value: chunksText(retrieval.candidates),
    });
    if (retrieval.reranked_by === "jina") {
      rows.push({ label: "Reranked · Jina", value: `top ${retrieval.kept}` });
    } else {
      rows.push({
        label: "Rerank skipped · Jina unavailable",
        value: "search order",
        warning: true,
      });
    }
  }
  if (answer.covered) rows.push({ label: "Timestamps from transcript times", value: "no LLM" });
  return rows;
}

export function tookText(ms) {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** The time of each step that ran, or "" for an answer from the cache. */
export function stepTimes(timings) {
  const names = { embed: "read question", search: "search", rerank: "rerank", llm: "write answer" };
  return Object.entries(names)
    .filter(([step]) => timings[step] > 0)
    .map(([step, name]) => `${name} ${tookText(timings[step])}`)
    .join(" · ");
}

/** Cut between whole letters: a Hindi or Bengali letter can be several characters. */
export function shorten(text, limit) {
  const letters = Array.from(new Intl.Segmenter().segment(text), (part) => part.segment);
  return letters.length <= limit ? text : `${letters.slice(0, limit - 1).join("").trimEnd()}…`;
}

export function agoText(iso, now) {
  const minutes = Math.floor((now - Date.parse(iso)) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.floor(hours / 24);
  return days === 1 ? "yesterday" : `${days} days ago`;
}

/** Each question about a video once, as it was last asked. `items` come newest first. */
export function latestOfEach(items) {
  const seen = new Map();
  for (const item of items) {
    const key = `${item.video_id} ${item.question.trim().toLowerCase()}`;
    if (!seen.has(key)) seen.set(key, item);
  }
  return [...seen.values()];
}

/**
 * One pin for each question that has a moment. All items are about the same video.
 * `left` is a percentage. Pins that would cover each other are moved one bar apart.
 */
export function pinsFor(items, duration, count) {
  const pins = items
    .filter((item) => item.answer.moment)
    .sort((a, b) => a.answer.moment.start - b.answer.moment.start)
    .map((item) => ({ item, left: Math.min(100, (item.answer.moment.start / duration) * 100) }));
  const gap = 100 / count;
  for (let i = 1; i < pins.length; i += 1) {
    pins[i].left = Math.min(100, Math.max(pins[i].left, pins[i - 1].left + gap));
  }
  return pins;
}

/** Characters as the server counts them. */
export function questionLength(text) {
  return Array.from(text.trim()).length;
}
