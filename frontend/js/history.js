import * as api from "./api.js";
import { button, el } from "./dom.js";
import { agoText, latestOfEach } from "./logic.js";
import { recall, remember } from "./storage.js";

const SWITCH = "scrub.history";
const SHOWN = 50;

/**
 * The History button, its panel, and the past questions of the open video for the timeline.
 *
 * On and open are separate, because the panel covers the answer: closing the panel keeps the pins.
 */
export class History {
  #toggle;
  #label;
  #panel;
  #list;
  #note;
  #onlyThis;
  #clear;
  #confirm;
  #titleOf;
  #onOpenItem;
  #onPins;
  #on = recall(SWITCH) === "on";
  #videoId = null;
  #all = [];
  #ofVideo = [];
  #request = 0;

  constructor({ toggle, panel }, { titleOf, onOpenItem, onPins }) {
    this.#toggle = toggle;
    this.#label = toggle.querySelector(".label");
    this.#panel = panel;
    this.#list = panel.querySelector(".history-list");
    this.#note = panel.querySelector(".history-note");
    this.#onlyThis = panel.querySelector(".only-this");
    this.#clear = panel.querySelector(".clear");
    this.#confirm = panel.querySelector(".confirm");
    this.#titleOf = titleOf;
    this.#onOpenItem = onOpenItem;
    this.#onPins = onPins;
    toggle.addEventListener("click", () => this.#press());
    this.#onlyThis.addEventListener("change", () => this.#draw());
    this.#clear.addEventListener("click", () => this.#ask(true));
    panel.querySelector(".confirm-no").addEventListener("click", () => {
      this.#ask(false);
      this.#clear.focus(); // the button that had the focus is hidden now
    });
    panel.querySelector(".confirm-yes").addEventListener("click", () => this.#clearAll());
    panel.querySelector(".close").addEventListener("click", () => this.#close());
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !panel.hidden) this.#close();
    });
    document.addEventListener("pointerdown", (event) => {
      if (!panel.contains(event.target) && !toggle.contains(event.target)) panel.hidden = true;
      this.#drawToggle();
    });
    this.#drawToggle();
  }

  get isOn() {
    return this.#on;
  }

  /** The video whose questions belong on the timeline, or null. */
  setVideo(videoId) {
    this.#videoId = videoId;
    this.#ofVideo = [];
    this.#onlyThis.disabled = !videoId;
    if (!videoId) this.#onlyThis.checked = false;
    if (videoId || !this.#panel.hidden) this.refresh();
  }

  async refresh() {
    if (!this.#on) return;
    this.#request += 1;
    const request = this.#request;
    const videoId = this.#videoId;
    try {
      const [all, ofVideo] = await Promise.all([
        api.getHistory(),
        videoId ? api.getHistory(videoId) : { items: [] },
      ]);
      if (request !== this.#request) return;
      this.#all = latestOfEach(all.items).slice(0, SHOWN);
      this.#ofVideo = latestOfEach(ofVideo.items).slice(0, SHOWN);
      this.#draw();
      this.#onPins(this.#ofVideo);
    } catch (error) {
      if (request === this.#request) this.#say(error.message);
    }
  }

  #press() {
    if (this.#on && !this.#panel.hidden) this.#turnOff();
    else this.#open();
  }

  #open() {
    this.#on = true;
    remember(SWITCH, "on");
    this.#panel.hidden = false;
    this.#ask(false);
    this.#drawToggle();
    this.#panel.focus();
    if (!this.#all.length) this.#say("Loading…");
    this.refresh();
  }

  #turnOff() {
    this.#on = false;
    this.#request += 1;
    remember(SWITCH, "off");
    this.#panel.hidden = true;
    this.#drawToggle();
    this.#onPins([]);
  }

  #close() {
    this.#panel.hidden = true;
    this.#drawToggle();
    this.#toggle.focus();
  }

  #drawToggle() {
    this.#label.textContent = this.#on ? "History on" : "History";
    this.#toggle.setAttribute("aria-pressed", String(this.#on));
    this.#toggle.setAttribute("aria-expanded", String(!this.#panel.hidden));
  }

  #say(message) {
    this.#note.textContent = message;
    this.#note.hidden = !message;
  }

  #draw() {
    const items = this.#onlyThis.checked ? this.#ofVideo : this.#all;
    this.#list.replaceChildren(...items.map((item) => el("li", {}, [this.#row(item)])));
    this.#clear.disabled = !this.#all.length;
    this.#say(items.length ? "" : "No questions yet. Answers you get will be kept here.");
  }

  #row(item) {
    const title = el("span", { className: "history-title" });
    this.#titleOf(item.video_id).then((text) => {
      title.textContent = text;
    });
    const { moment } = item.answer;
    const details = el("span", { className: "history-details" }, [
      el("span", { className: moment ? "mono at" : "", text: moment?.label ?? "Not in the video" }),
      el("span", { text: agoText(item.created_at, Date.now()) }),
    ]);
    const question = el("span", { className: "history-question", text: item.question });
    return button({ className: "history-item" }, [question, title, details], () => {
      this.#close();
      this.#onOpenItem(item);
    });
  }

  #ask(asking) {
    this.#confirm.hidden = !asking;
    this.#clear.hidden = asking;
    if (asking) this.#confirm.querySelector(".confirm-no").focus();
  }

  async #clearAll() {
    try {
      await api.clearHistory();
    } catch (error) {
      this.#say(error.message);
      return;
    } finally {
      this.#ask(false);
    }
    this.#request += 1; // drop a list that was asked for before the delete
    this.#all = [];
    this.#ofVideo = [];
    this.#draw();
    this.#onPins([]);
    this.#panel.focus();
  }
}
