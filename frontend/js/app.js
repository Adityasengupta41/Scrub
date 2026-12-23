import { showAnswer, showEmpty, showProblem } from "./answer.js";
import * as api from "./api.js";
import { button, el } from "./dom.js";
import { History } from "./history.js";
import { LANGUAGES, chunksText, clock, questionLength, videoIdFrom } from "./logic.js";
import { Player } from "./player.js";
import { recall, remember } from "./storage.js";
import { Timeline } from "./timeline.js";

const LANGUAGE = "scrub.language";
const ASK_LIMIT_MS = 45_000;
const SHOW_SECONDS_AFTER = 3;
const FAST_POLLS_MS = 30_000;
const MISSED_POLLS = 5;
const WAKING_AFTER_MS = 3000;
const NOT_WAKING_AFTER_MS = 150_000;
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const TOO_SLOW = "This is taking too long, so it was stopped. Try again in a moment.";
const CANCELLED = Symbol("cancelled");
const LATE = Symbol("late");
const CAN_PASTE = ["TRANSCRIPT_BLOCKED", "NO_CAPTIONS"];
const STAGES = {
  fetching: "Fetching captions…",
  chunking: "Splitting into chunks…",
  embedding: "Embedding chunks…",
  storing: "Saving…",
  ready: "Saving…",
};

const $ = (selector) => document.querySelector(selector);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const views = document.querySelectorAll("[data-view]");
const link = $("#link");
const clearLink = $("#clear-link");
const badge = $("#badge");
const question = $("#question");
const askButton = $("#ask-button");
const askNote = $("#ask-note");
const answerPanel = $("#answer");
const pasteBox = $("#paste-text");
const pasteProblem = $("#paste-problem");
const pasteButton = $("#paste-button");

let loads = 0; // counts the videos opened, so that a late reply for an earlier one is dropped
let video = null; // the status reply of the open video, once it is ready
let asking = null; // the AbortController of the question being answered
let retry = null;
let pasting = null; // the ID of the video that needs a pasted transcript
let playFrom = 0;
const titles = new Map();

const player = new Player($("#player"), {
  onTime: (videoId, seconds) => {
    if (videoId === video?.video_id) timeline.setTime(seconds);
  },
  onError: (message) => showPlayerProblem(message),
  onStart: () => {
    $("#player-loading").hidden = true;
    $("#player-problem").hidden = true;
  },
  onSlow: () => {
    $("#player-loading").hidden = true;
  },
});
const timeline = new Timeline($("#timeline"), {
  onSeek: (seconds) => play(seconds),
  onPin: (item) => reopen(item),
});
const history = new History(
  { toggle: $("#history-toggle"), panel: $("#history") },
  {
    titleOf,
    onOpenItem: (item) => reopen(item),
    onPins: (items) => {
      timeline.setPins(items);
      $("#pin-legend").hidden = !history.isOn;
    },
  },
);

// The player card

function show(view) {
  for (const node of views) node.hidden = node.dataset.view !== view;
}

function setBadge(kind, text = "") {
  badge.className = `badge mono ${kind}`;
  badge.querySelector(".badge-text").textContent = text;
  badge.hidden = !kind;
}

function showStage(stage) {
  $("#stage").textContent = STAGES[stage] ?? "Opening…";
  show("indexing");
}

function showFailure(message, again) {
  retry = again;
  setBadge("failed", "failed");
  $("#failure").textContent = message;
  show("failed");
}

function showPaste(videoId, { code, message }) {
  if (pasting !== videoId) pasteBox.value = "";
  pasting = videoId;
  setBadge("waiting", "needs transcript");
  $("#paste-message").textContent = message;
  $("#paste-steps").hidden = code !== "TRANSCRIPT_BLOCKED"; // without captions there is no panel
  sayPasteProblem("");
  show("paste");
}

function showReady(ready) {
  const { title, duration, chunk_count: chunks, transcript_source: source } = ready;
  const length = duration === null ? null : clock(duration);
  const fetched = source === "uploaded" ? "transcript pasted" : "transcript fetched";
  $("#ready-label").textContent = length ? `Ready · ${length}` : "Ready";
  $("#ready-title").textContent = title;
  $("#ready-details").textContent = [length, fetched, chunks && `${chunksText(chunks)} embedded`]
    .filter(Boolean)
    .join(" · ");
  setBadge("ready", chunks ? `${chunksText(chunks)} indexed` : "indexed");
  show("ready");
}

function play(seconds) {
  if (!video) return;
  playFrom = seconds;
  $("#player-problem").hidden = true;
  $("#player-loading-title").textContent = video.title;
  $("#player-loading").hidden = false; // until the video plays, there is only a black box
  show("playing");
  timeline.setTime(seconds);
  player.play(video.video_id, seconds);
}

function showPlayerProblem(message) {
  if (!video) return;
  $("#player-problem-text").textContent = message;
  const address = new URL("https://www.youtube.com/watch");
  address.search = new URLSearchParams({ v: video.video_id, t: `${playFrom}s` });
  $("#player-problem-link").href = address;
  $("#player-problem").hidden = false;
}

// Opening a video

function setAddress(videoId) {
  const address = new URL(window.location.pathname, window.location.origin);
  address.searchParams.set("v", videoId);
  window.history.replaceState(null, "", address);
}

/** Wait until the video is ready or failed. Null if another video was opened meanwhile. */
async function finished(first, load) {
  const began = performance.now();
  let current = first;
  let missed = 0;
  while (current.status === "indexing") {
    setBadge("indexing", "indexing");
    showStage(current.stage);
    await sleep(performance.now() - began < FAST_POLLS_MS ? 1000 : 2000);
    if (load !== loads) return null;
    try {
      current = await api.getVideo(first.video_id);
      missed = 0;
    } catch (error) {
      missed += 1;
      if (error.status === 404 || missed >= MISSED_POLLS) throw error;
    }
    if (load !== loads) return null;
  }
  return current;
}

async function loadTranscript(videoId, load) {
  try {
    const { lines } = await api.getTranscript(videoId);
    if (load === loads) timeline.setLines(lines);
  } catch (error) {
    console.warn("The timeline has no speech heights:", error.message);
    if (load === loads) timeline.setLines(null);
  }
}

/** Ask the server with `start`, then show the video. True if it is ready and still wanted. */
async function openVideo(start, again) {
  loads += 1;
  const load = loads;
  video = null;
  asking?.abort(CANCELLED);
  player.stop();
  timeline.clear();
  history.setVideo(null);
  showEmpty(answerPanel);
  allowQuestions();
  setBadge("");
  showStage(null);
  try {
    const first = await start();
    if (load !== loads) return false;
    setAddress(first.video_id);
    const last = await finished(first, load);
    if (last === null) return false;
    if (last.status === "failed") {
      if (CAN_PASTE.includes(last.error.code)) showPaste(last.video_id, last.error);
      else showFailure(last.error.message, again);
      return false;
    }
    video = last;
  } catch (error) {
    if (load === loads) showFailure(error.message, again);
    return false;
  }
  titles.set(video.video_id, Promise.resolve(video.title));
  showReady(video);
  allowQuestions();
  timeline.setDuration(video.duration ?? 0);
  history.setVideo(video.video_id);
  loadTranscript(video.video_id, load);
  return true;
}

function addLink(text) {
  const start = () => api.addVideo(videoIdFrom(text) ?? text);
  return openVideo(start, () => addLink(text));
}

/** A video that is probably stored already. It is only added if it is not. */
function openStored(videoId) {
  link.value = `youtube.com/watch?v=${videoId}`;
  drawLink();
  const start = async () => {
    try {
      return await api.getVideo(videoId);
    } catch (error) {
      if (error.code === "NOT_INDEXED") return api.addVideo(videoId);
      throw error;
    }
  };
  return openVideo(start, () => addLink(videoId));
}

function titleOf(videoId) {
  if (!titles.has(videoId)) {
    const title = api.getVideo(videoId).then(
      (reply) => reply.title ?? videoId,
      () => {
        titles.delete(videoId); // so that it is tried again next time
        return videoId;
      },
    );
    titles.set(videoId, title);
  }
  return titles.get(videoId);
}

function drawLink() {
  clearLink.hidden = !link.value;
}

function submitLink() {
  const text = link.value.trim();
  if (text) addLink(text);
}

$("#link-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitLink();
});
link.addEventListener("focus", () => link.select()); // so that a paste replaces the old link
link.addEventListener("input", drawLink);
link.addEventListener("paste", () => setTimeout(submitLink)); // after the text is in the box
clearLink.addEventListener("click", () => {
  link.value = "";
  drawLink();
  link.focus();
});
document.addEventListener("paste", (event) => {
  if (event.target.closest?.("input, textarea, select")) return;
  const text = event.clipboardData?.getData("text").trim();
  if (!text) return;
  link.value = text;
  drawLink();
  // Other text, such as copied code, must not close the open video.
  if (videoIdFrom(text)) submitLink();
});
$("#play").addEventListener("click", () => play(0));
$("#skip-video").addEventListener("click", () => question.focus());
$("#retry").addEventListener("click", () => retry?.());

// Pasting a transcript

function sayPasteProblem(message) {
  pasteProblem.textContent = message;
  pasteProblem.hidden = !message;
}

$("#paste-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = ""; // so that the same file can be chosen again
  if (!file) return;
  if (file.size > MAX_FILE_BYTES) {
    sayPasteProblem("That file is over 2 MB. Choose a smaller one.");
    return;
  }
  try {
    pasteBox.value = await file.text();
    sayPasteProblem("");
  } catch {
    sayPasteProblem("That file could not be read. Try again.");
  }
});

$("#paste-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = pasteBox.value.trim();
  const load = loads;
  const videoId = pasting;
  if (!text) {
    sayPasteProblem("Paste the transcript first.");
    return;
  }
  pasteButton.disabled = true;
  try {
    const started = await api.addTranscript(videoId, text);
    if (load === loads) openVideo(async () => started, () => addLink(videoId));
  } catch (error) {
    if (load === loads) sayPasteProblem(error.message);
  } finally {
    pasteButton.disabled = false;
  }
});

// Asking

function allowQuestions() {
  question.disabled = !video;
  question.placeholder = video
    ? "Ask anything — English, हिंदी, বাংলা, Hinglish, Banglish…"
    : "Add a video first";
  askButton.disabled = !video || asking !== null;
}

function noteLength() {
  const length = questionLength(question.value);
  askNote.classList.toggle("over", length > 300);
  askNote.textContent = length > 250 ? `${length} / 300` : "";
}

/** Shows how long it takes. Returns a function that ends it. */
function showAsking() {
  const label = askButton.querySelector(".label");
  const began = performance.now();
  askButton.classList.add("busy");
  answerPanel.setAttribute("aria-busy", "true");
  label.textContent = "Asking…";
  const timer = setInterval(() => {
    const seconds = Math.floor((performance.now() - began) / 1000);
    if (seconds >= SHOW_SECONDS_AFTER) label.textContent = `Asking… ${seconds} s`;
  }, 250);
  return () => {
    clearInterval(timer);
    askButton.classList.remove("busy");
    answerPanel.removeAttribute("aria-busy");
    label.textContent = "Ask";
  };
}

function present(text, answer) {
  showAnswer(answerPanel, { question: text, answer, title: video.title }, play);
  timeline.setAnswer(answer.covered ? answer : null);
}

async function ask() {
  const text = question.value.trim();
  if (!video || asking) return;
  const length = questionLength(text);
  if (length < 3 || length > 300) {
    askNote.classList.add("over");
    askNote.textContent = "Write a question of 3 to 300 characters.";
    return;
  }
  const controller = new AbortController();
  asking = controller;
  allowQuestions();
  const done = showAsking();
  const giveUp = setTimeout(() => controller.abort(LATE), ASK_LIMIT_MS);
  try {
    const answer = await api.ask(
      video.video_id,
      text,
      $("#language").value,
      controller.signal,
    );
    if (controller.signal.reason === CANCELLED) return;
    present(text, answer);
    if (answer.covered) play(answer.moment.start);
    history.refresh();
  } catch (error) {
    if (controller.signal.reason === CANCELLED) return;
    timeline.setAnswer(null);
    showProblem(answerPanel, error === LATE ? TOO_SLOW : error.message);
  } finally {
    clearTimeout(giveUp);
    done();
    asking = null;
    allowQuestions();
  }
}

/** Show a stored answer again, without asking or playing anything. */
async function reopen(item) {
  if (item.video_id === video?.video_id) asking?.abort(CANCELLED);
  else if (!(await openStored(item.video_id))) return;
  question.value = item.question;
  noteLength();
  present(item.question, item.answer);
}

$("#ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
question.addEventListener("input", noteLength);

// Language

const language = $("#language");
for (const [code, { name, tag }] of Object.entries(LANGUAGES)) {
  language.append(el("option", { value: code, text: name, lang: tag }));
}
language.value = recall(LANGUAGE) in LANGUAGES ? recall(LANGUAGE) : "";
language.addEventListener("change", () => remember(LANGUAGE, language.value));

// Starting

/** Resolves when the server answers. Free hosting puts it to sleep after 15 quiet minutes. */
async function awake() {
  const banner = $("#waking");
  const began = performance.now();
  const timer = setTimeout(() => {
    banner.hidden = false;
  }, WAKING_AFTER_MS);
  for (;;) {
    try {
      await api.health();
      break;
    } catch (error) {
      if (performance.now() - began > NOT_WAKING_AFTER_MS) banner.textContent = error.message;
      await sleep(WAKING_AFTER_MS);
    }
  }
  clearTimeout(timer);
  banner.hidden = true;
}

async function showDemos() {
  const list = $("#demos");
  let ids;
  try {
    ids = await (await fetch("demo-videos.json")).json();
  } catch {
    return; // the page works without them
  }
  await Promise.all(
    ids.map(async (id) => {
      const place = el("li", { className: "demo-place" });
      list.append(place);
      const status = await api.getVideo(id).catch(() => null);
      if (status?.status !== "ready") {
        place.remove();
        return;
      }
      titles.set(id, Promise.resolve(status.title));
      const words = el("span", { className: "demo-words" }, [
        el("span", { className: "demo-title", text: status.title }),
        el("span", { className: "demo-ready mono", text: "ready to ask" }),
      ]);
      const picture = el("img", {
        src: `https://i.ytimg.com/vi/${id}/mqdefault.jpg`,
        alt: "",
        width: "320",
        height: "180",
      });
      place.className = "";
      place.append(button({ className: "demo" }, [picture, words], () => openStored(id)));
    }),
  );
}

async function begin() {
  const wanted = videoIdFrom(new URLSearchParams(window.location.search).get("v") ?? "");
  showEmpty(answerPanel);
  allowQuestions();
  $("#pin-legend").hidden = !history.isOn;
  if (wanted) showStage(null);
  const load = loads;
  await awake();
  if (load !== loads) return; // a link was pasted while the server was waking
  if (wanted) openStored(wanted);
  else showDemos();
}

begin();
