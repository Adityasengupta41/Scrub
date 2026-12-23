import { button, el, icon } from "./dom.js";
import {
  LANGUAGES,
  cacheChip,
  clock,
  inMainGroup,
  pipelineRows,
  stepTimes,
  tookText,
} from "./logic.js";

const PASTED =
  "This transcript was pasted by a visitor. Nobody has checked that it matches the video.";

function header(answer) {
  return el("div", { className: "answer-head" }, [
    el("h2", { className: "eyebrow", text: "Answer" }),
    el("span", { className: "chip language", text: LANGUAGES[answer.language].name }),
    el("span", { className: "chip mono", text: cacheChip(answer) }),
  ]);
}

function pipeline(answer) {
  const rows = pipelineRows(answer).map(({ label, value, warning }) =>
    el("li", { className: warning ? "warning" : "" }, [
      icon(warning ? "warning" : "check"),
      el("span", { text: label }),
      el("span", { className: "mono value", text: value }),
    ]),
  );
  const steps = stepTimes(answer.timings_ms);
  const took = el("p", {
    className: "took mono",
    text: `answered in ${tookText(answer.timings_ms.total)}`,
  });
  const parts = [el("ul", { className: "rows" }, rows), took];
  if (!steps) return el("div", { className: "pipeline" }, parts);
  // Can take the focus, so the times also show without a mouse.
  const options = {
    className: "pipeline has-steps",
    tabindex: "0",
    role: "group",
    "aria-label": "How this answer was made",
  };
  return el("div", options, [...parts, el("p", { className: "steps mono", text: steps })]);
}

function alsoAt(answer, onSeek) {
  if (!answer.also_at.length) return [];
  const chips = answer.also_at.map((moment) =>
    button(
      { className: "time-chip mono", "aria-label": `Play from ${moment.label}` },
      [moment.label],
      () => onSeek(moment.start),
    ),
  );
  return [el("div", { className: "also-at" }, [el("span", { text: "Also mentioned at" }), ...chips])];
}

function evidence(answer, onSeek) {
  if (!answer.evidence.length) return [];
  const lines = answer.evidence.map((line) =>
    el("li", { className: inMainGroup(line, answer.moment) ? "main" : "" }, [
      button(
        { className: "line-time mono", "aria-label": `Play from ${clock(line.start)}` },
        [clock(line.start)],
        () => onSeek(Math.floor(line.start)),
      ),
      el("span", { text: line.text }),
    ]),
  );
  return [
    el("details", { className: "evidence" }, [
      el("summary", { text: `Show the lines it's based on (${lines.length})` }),
      el("ul", {}, lines),
    ]),
  ];
}

function momentCard(moment, title, onSeek) {
  const isRange = moment.end > moment.start;
  const times = isRange ? `${clock(moment.start)} → ${clock(moment.end)}` : clock(moment.start);
  const words = [
    el("p", { className: "moment-time mono", text: times }),
    el("p", { className: "moment-title", text: title }),
  ];
  if (isRange) {
    const clip = `${moment.end - moment.start} s clip`;
    words.push(el("p", { className: "moment-clip", text: clip }));
  }
  return el("div", { className: "moment" }, [
    el("div", { className: "moment-words" }, words),
    button({ className: "primary jump" }, ["Jump", icon("play")], () => onSeek(moment.start)),
  ]);
}

/** The whole answer panel. `onSeek` gets the second to play from. */
export function showAnswer(panel, { question, answer, title }, onSeek) {
  const body = el("div", { className: "answer-body" }, [
    header(answer),
    pipeline(answer),
    el("p", { className: "question", text: `“${question}”` }),
    el("p", {
      className: "summary",
      text: answer.summary,
      lang: LANGUAGES[answer.language].tag,
    }),
  ]);
  if (answer.transcript_source === "uploaded") {
    body.append(el("p", { className: "notice", text: PASTED }));
  }
  body.append(...alsoAt(answer, onSeek), ...evidence(answer, onSeek));
  const foot = answer.covered
    ? momentCard(answer.moment, title, onSeek)
    : el("p", { className: "chip not-covered", text: "Not in this video" });
  panel.replaceChildren(body, foot);
}

export function showEmpty(panel) {
  panel.replaceChildren(
    el("p", {
      className: "answer-empty",
      text: "Ask a question — the answer and the exact moment land here.",
    }),
  );
}

export function showProblem(panel, message) {
  panel.replaceChildren(
    el("div", { className: "problem" }, [icon("warning"), el("p", { text: message })]),
  );
}
