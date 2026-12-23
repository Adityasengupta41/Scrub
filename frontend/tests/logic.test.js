// Run with: node --test "frontend/tests/*.test.js"

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  LANGUAGES,
  agoText,
  barAt,
  barKinds,
  barsOf,
  cacheChip,
  chunksText,
  clock,
  inMainGroup,
  latestOfEach,
  pinsFor,
  pipelineRows,
  questionLength,
  shorten,
  speechBars,
  stepTimes,
  tookText,
  videoIdFrom,
} from "../js/logic.js";

const ID = "dQw4w9WgXcQ";

function item(question, start, videoId = ID) {
  const moment = start === null ? null : { start, end: start };
  return { video_id: videoId, question, answer: { moment } };
}

test("clock", () => {
  assert.equal(clock(0), "0:00");
  assert.equal(clock(65.9), "1:05");
  assert.equal(clock(65, true), "01:05");
  assert.equal(clock(3600), "1:00:00");
  assert.equal(clock(-3), "0:00");
});

test("a video ID is found in every kind of YouTube link", () => {
  for (const link of [
    ID,
    `  ${ID}  `,
    `https://www.youtube.com/watch?v=${ID}&t=42s`,
    `youtube.com/watch?v=${ID}`,
    `https://m.youtube.com/watch?list=x&v=${ID}`,
    `https://youtu.be/${ID}?si=abc`,
    `https://www.youtube.com/shorts/${ID}`,
    `https://www.youtube.com/live/${ID}`,
    `https://www.youtube-nocookie.com/embed/${ID}`,
  ]) {
    assert.equal(videoIdFrom(link), ID, link);
  }
});

test("other text gives no video ID", () => {
  for (const text of [
    "",
    "hello",
    "https://example.com/watch?v=" + ID,
    "https://youtube.com.example.com/watch?v=" + ID,
    "https://youtu.be/",
    "https://www.youtube.com/watch?v=short",
    "https://",
  ]) {
    assert.equal(videoIdFrom(text), null, text);
  }
});

test("bars show how much is said in each part of the video", () => {
  const lines = [
    { start: 0, end: 10, text: "one two three four" },
    { start: 10, end: 20, text: "one two" },
  ];
  assert.deepEqual(speechBars(lines, 40, 4), [1, 0.5, 0.08, 0.08]);
});

test("a line across two bars is shared between them", () => {
  const lines = [
    { start: 0, end: 10, text: "a b c d" },
    { start: 10, end: 30, text: "a b c d" },
  ];
  assert.deepEqual(speechBars(lines, 30, 3), [1, 0.5, 0.5]);
});

test("a video without speech has only the lowest bars", () => {
  assert.deepEqual(speechBars([], 40, 2), [0.08, 0.08]);
});

test("times map to bars, and never outside them", () => {
  assert.equal(barAt(0, 100, 10), 0);
  assert.equal(barAt(99.9, 100, 10), 9);
  assert.equal(barAt(500, 100, 10), 9);
  assert.deepEqual(barsOf({ start: 10, end: 30 }, 100, 10), [1, 2]);
  assert.deepEqual(barsOf({ start: 10, end: 25 }, 100, 10), [1, 2]);
  assert.deepEqual(barsOf({ start: 15, end: 15 }, 100, 10), [1, 1]);
});

test("the answer's bars win over the also relevant ones", () => {
  const answer = {
    covered: true,
    moment: { start: 20, end: 40 },
    also_at: [{ start: 70, end: 70 }],
    retrieval: { matches: [{ start: 10, end: 30 }] },
  };
  assert.deepEqual(barKinds(answer, 100, 10), [
    "",
    "also",
    "answer",
    "answer",
    "",
    "",
    "",
    "also",
    "",
    "",
  ]);
  assert.deepEqual(barKinds({ ...answer, covered: false }, 100, 2), ["", ""]);
  assert.deepEqual(barKinds(null, 100, 2), ["", ""]);
});

test("evidence belongs to the moment up to its end, or 15 s after a single point", () => {
  assert.equal(inMainGroup({ start: 100 }, { start: 100, end: 100 }), true);
  assert.equal(inMainGroup({ start: 115 }, { start: 100, end: 100 }), true);
  assert.equal(inMainGroup({ start: 116 }, { start: 100, end: 100 }), false);
  assert.equal(inMainGroup({ start: 140 }, { start: 100, end: 140 }), true);
  assert.equal(inMainGroup({ start: 99 }, { start: 100, end: 140 }), false);
});

test("the cache chip", () => {
  assert.equal(cacheChip({ cache: "exact", similarity: 1 }), "cache · hit");
  assert.equal(cacheChip({ cache: "semantic", similarity: 0.947 }), "cache · similar 0.95");
  assert.equal(cacheChip({ cache: "miss", similarity: null }), "cache · miss");
});

test("one chunk, or several", () => {
  assert.equal(chunksText(1), "1 chunk");
  assert.equal(chunksText(20), "20 chunks");
  const retrieval = { candidates: 1, kept: 1, reranked_by: "jina" };
  assert.equal(pipelineRows({ covered: true, cache: "miss", retrieval })[0].value, "1 chunk");
});

const labels = (answer) => pipelineRows(answer).map((row) => row.label);
const TIMES = "Timestamps from transcript times";

test("the pipeline rows tell only what really happened", () => {
  const retrieval = { candidates: 20, kept: 5, reranked_by: "jina" };
  const live = { covered: true, cache: "miss", retrieval };
  assert.deepEqual(pipelineRows(live), [
    { label: "Hybrid search · keywords + meaning", value: "20 chunks" },
    { label: "Reranked · Jina", value: "top 5" },
    { label: TIMES, value: "no LLM" },
  ]);
  const noJina = { ...live, retrieval: { ...retrieval, reranked_by: "none" } };
  assert.equal(pipelineRows(noJina)[1].label, "Rerank skipped · Jina unavailable");
  assert.equal(pipelineRows(noJina)[1].warning, true);
  assert.deepEqual(labels({ covered: true, cache: "exact", retrieval: null }), [
    "Answered from cache",
    TIMES,
  ]);
  assert.ok(!labels({ ...live, covered: false }).includes(TIMES));
});

test("an old history item shows only the timestamps row", () => {
  assert.deepEqual(labels({ covered: true, cache: "miss", retrieval: null }), [TIMES]);
});

test("times taken", () => {
  assert.equal(tookText(359), "359 ms");
  assert.equal(tookText(3600), "3.6 s");
  const timings = { embed: 700, search: 300, rerank: 0, llm: 1900, total: 2900 };
  assert.equal(stepTimes(timings), "read question 700 ms · search 300 ms · write answer 1.9 s");
  assert.equal(stepTimes({ embed: 0, search: 0, rerank: 0, llm: 0, total: 9 }), "");
});

test("text is cut between whole letters", () => {
  assert.equal(shorten("short", 10), "short");
  assert.equal(shorten("binary search", 8), "binary…");
  assert.equal(shorten("किकिकि", 2), "कि…"); // each letter here is two characters
});

test("how long ago", () => {
  const now = Date.parse("2026-12-25T12:00:00Z");
  assert.equal(agoText("2026-12-25T11:59:30+00:00", now), "just now");
  assert.equal(agoText("2026-12-25T11:15:00+00:00", now), "45 min ago");
  assert.equal(agoText("2026-12-25T09:00:00+00:00", now), "3 h ago");
  assert.equal(agoText("2026-12-24T11:00:00+00:00", now), "yesterday");
  assert.equal(agoText("2026-12-22T11:00:00+00:00", now), "3 days ago");
});

test("history shows each question about a video once, with its newest item", () => {
  const newest = item("What is a stack?", 10);
  const other = item("What is a stack?", 10, "aaaaaaaaaaa");
  const items = [newest, other, item(" what is a STACK? ", 5)];
  assert.deepEqual(latestOfEach(items), [newest, other]);
});

test("pins are in time order and never cover each other", () => {
  const pins = pinsFor([item("b", 50), item("a", 50), item("none", null), item("c", 10)], 100, 10);
  assert.deepEqual(
    pins.map((pin) => [pin.item.question, pin.left]),
    [
      ["c", 10],
      ["b", 50],
      ["a", 60],
    ],
  );
  assert.equal(pinsFor([item("end", 500)], 100, 10)[0].left, 100);
});

test("every language of the API has a name", () => {
  assert.deepEqual(Object.keys(LANGUAGES), ["en", "hi", "bn", "hinglish", "banglish"]);
});

test("a question is counted in characters, as the server counts them", () => {
  assert.equal(questionLength("  hello  "), 5);
  assert.equal(questionLength("😀😀😀"), 3);
});
