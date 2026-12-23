import { button, el } from "./dom.js";
import { barAt, barKinds, clock, pinsFor, shorten, speechBars } from "./logic.js";

const NARROW = window.matchMedia("(max-width: 599.98px)");
const EMPTY_BAR = 0.08;
const PLAIN_BAR = 0.45; // while the speech in the video is not known
const PIN_LETTERS = 40;

function percent(value) {
  return `${value}%`;
}

/** Keep a label inside the card when it belongs to a place near one of the ends. */
function sideOf(left) {
  if (left < 20) return "from-left";
  return left > 80 ? "from-right" : "centred";
}

export class Timeline {
  #root;
  #area;
  #bars;
  #pinLane;
  #playhead;
  #tip;
  #axis;
  #clip;
  #note;
  #onSeek;
  #onPin;
  #duration = 0;
  #lines = null; // null until the transcript is here
  #answer = null;
  #items = [];
  #cursor = 0;
  #time = 0;

  constructor(root, { onSeek, onPin }) {
    this.#root = root;
    this.#onSeek = onSeek;
    this.#onPin = onPin;
    this.#area = root.querySelector(".bars");
    this.#pinLane = root.querySelector(".pins");
    this.#playhead = root.querySelector(".playhead");
    this.#tip = root.querySelector(".bar-tip");
    this.#axis = root.querySelector(".axis");
    this.#clip = root.querySelector(".clip");
    this.#note = root.querySelector(".timeline-note");
    this.#area.addEventListener("click", (event) => this.#click(event));
    this.#area.addEventListener("keydown", (event) => this.#key(event));
    this.#area.addEventListener("pointermove", (event) => this.#hover(event));
    this.#area.addEventListener("pointerleave", () => this.#hideTip());
    this.#area.addEventListener("focus", () => this.#moveCursor(this.#cursor));
    this.#area.addEventListener("blur", () => this.#hideTip());
    NARROW.addEventListener("change", () => this.#draw());
    this.#draw();
  }

  clear() {
    this.#duration = 0;
    this.#lines = null;
    this.#sayLoading(false);
    this.#answer = null;
    this.#items = [];
    this.#cursor = 0;
    this.#time = 0;
    this.#draw();
  }

  /** The length of the video. Its transcript is still on the way. */
  setDuration(seconds) {
    this.#duration = seconds;
    this.#sayLoading(true);
    this.#draw();
  }

  /** `lines` is null when the transcript could not be read. */
  setLines(lines) {
    this.#lines = lines;
    this.#sayLoading(false);
    this.#draw();
  }

  #sayLoading(loading) {
    this.#area.classList.toggle("loading", loading);
    this.#note.textContent = loading ? "loading timeline…" : "";
  }

  /** `answer` is null when there is nothing to highlight. */
  setAnswer(answer) {
    this.#answer = answer;
    if (answer?.moment && this.#duration) {
      this.#cursor = barAt(answer.moment.start, this.#duration, this.#count());
    }
    this.#draw();
  }

  setPins(items) {
    this.#items = items;
    this.#drawPins();
  }

  setTime(seconds) {
    this.#time = seconds;
    this.#drawPlayhead();
  }

  #count() {
    return NARROW.matches ? 32 : 64;
  }

  #startOf(bar) {
    return Math.floor((bar / this.#count()) * this.#duration);
  }

  #draw() {
    const count = this.#count();
    const ready = this.#duration > 0;
    this.#cursor = Math.min(this.#cursor, count - 1);
    const heights =
      ready && this.#lines
        ? speechBars(this.#lines, this.#duration, count)
        : new Array(count).fill(ready ? PLAIN_BAR : EMPTY_BAR);
    const kinds = barKinds(ready ? this.#answer : null, this.#duration, count);
    this.#bars = heights.map((height, i) => {
      const bar = el("span", { className: kinds[i] ? `bar in-${kinds[i]}` : "bar" });
      bar.style.height = percent(height * 100);
      return bar;
    });
    this.#area.replaceChildren(...this.#bars);
    this.#area.setAttribute("aria-disabled", String(!ready));
    this.#area.setAttribute("aria-valuemax", String(this.#duration));
    this.#describeCursor();
    this.#axis.replaceChildren(
      ...(ready ? [0, 0.25, 0.5, 0.75, 1] : []).map((part) =>
        el("span", { text: clock(part * this.#duration, true) }),
      ),
    );
    this.#drawClip();
    this.#drawPlayhead();
    this.#drawPins();
  }

  #drawClip() {
    const moment = this.#answer?.moment;
    this.#clip.hidden = !moment;
    if (!moment) return;
    this.#clip.textContent =
      moment.end > moment.start ? `Clip ${moment.label}` : `At ${moment.label}`;
  }

  #drawPlayhead() {
    this.#playhead.hidden = !this.#duration;
    if (!this.#duration) return;
    this.#playhead.style.left = percent(Math.min(1, this.#time / this.#duration) * 100);
  }

  #drawPins() {
    const pins = this.#duration ? pinsFor(this.#items, this.#duration, this.#count()) : [];
    this.#pinLane.replaceChildren(
      ...pins.map(({ item, left }) => {
        const { start } = item.answer.moment;
        const pill = el("span", {
          className: `pill ${sideOf(left)}`,
          text: shorten(item.question, PIN_LETTERS),
        });
        const label = `You asked before, at ${clock(start)}: ${item.question}`;
        const pin = button({ className: "pin", "aria-label": label }, [pill], () =>
          this.#onPin(item),
        );
        pin.style.left = percent(left);
        return pin;
      }),
    );
  }

  #barUnder(event) {
    const box = this.#area.getBoundingClientRect();
    return barAt(event.clientX - box.left, box.width, this.#count());
  }

  #click(event) {
    if (!this.#duration) return;
    this.#cursor = this.#barUnder(event);
    this.#describeCursor();
    this.#onSeek(this.#startOf(this.#cursor));
  }

  #key(event) {
    if (!this.#duration || event.ctrlKey || event.metaKey || event.altKey) return;
    const last = this.#count() - 1;
    const moves = {
      ArrowRight: this.#cursor + 1,
      ArrowUp: this.#cursor + 1,
      ArrowLeft: this.#cursor - 1,
      ArrowDown: this.#cursor - 1,
      Home: 0,
      End: last,
    };
    if (event.key === "Enter") this.#onSeek(this.#startOf(this.#cursor));
    else if (event.key in moves) this.#moveCursor(Math.min(last, Math.max(0, moves[event.key])));
    else return;
    event.preventDefault();
  }

  #hover(event) {
    if (this.#duration) this.#showTip(this.#barUnder(event));
  }

  #moveCursor(bar) {
    this.#cursor = bar;
    this.#describeCursor();
    // A mouse click also gives focus, but the pointer already shows its own time.
    if (this.#duration && this.#area.matches(":focus-visible")) this.#showTip(bar);
  }

  #describeCursor() {
    const start = this.#startOf(this.#cursor);
    this.#area.setAttribute("aria-valuenow", String(start));
    this.#area.setAttribute("aria-valuetext", clock(start));
  }

  #showTip(bar) {
    const left = ((bar + 0.5) / this.#count()) * 100;
    this.#tip.textContent = clock(this.#startOf(bar), true);
    this.#tip.className = `bar-tip ${sideOf(left)}`;
    this.#tip.style.left = percent(left);
    this.#tip.hidden = false;
    this.#bars.forEach((node, i) => node.classList.toggle("pointed", i === bar));
  }

  #hideTip() {
    this.#tip.hidden = true;
    for (const node of this.#bars) node.classList.remove("pointed");
  }
}
