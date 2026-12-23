const API_URL = "https://www.youtube.com/iframe_api";
const HOST = "https://www.youtube-nocookie.com";
const TICK_MS = 250;
const LOAD_LIMIT_MS = 20_000;
const START_LIMIT_MS = 4000; // a browser that blocks autoplay needs YouTube's own play button
const NOT_LOADED = "The YouTube player could not be loaded.";
const NOT_ALLOWED = "This video cannot be played here.";

let api = null;

function loadApi() {
  api ??= new Promise((resolve, reject) => {
    window.onYouTubeIframeAPIReady = () => resolve(window.YT);
    const script = document.createElement("script");
    script.src = API_URL;
    script.addEventListener("error", () => {
      api = null; // so that the next try loads it again
      script.remove();
      reject(new Error(NOT_LOADED));
    });
    document.head.append(script);
  });
  return api;
}

/** The YouTube embed. It is made when something is first played, and then kept. */
export class Player {
  #mount;
  #onTime;
  #onError;
  #onStart;
  #onSlow;
  #player = null;
  #ready = null;
  #videoId = null;
  #request = 0;
  #timer = null;
  #started = false; // whether the current video has shown a picture

  /** `onStart` is called when the video plays, `onSlow` when it is ready but has not started. */
  constructor(mount, { onTime, onError, onStart, onSlow }) {
    this.#mount = mount;
    this.#onTime = onTime;
    this.#onError = onError;
    this.#onStart = onStart;
    this.#onSlow = onSlow;
  }

  async play(videoId, seconds) {
    this.#request += 1;
    const request = this.#request;
    const tooLong = setTimeout(() => {
      if (request === this.#request) this.#onError(NOT_LOADED);
    }, LOAD_LIMIT_MS);
    let YT;
    try {
      YT = await loadApi();
    } catch (error) {
      clearTimeout(tooLong);
      if (request === this.#request) this.#onError(error.message);
      return;
    }
    if (request === this.#request && !this.#player) this.#create(YT, videoId, seconds);
    await this.#ready;
    clearTimeout(tooLong);
    if (request !== this.#request) return;
    if (this.#videoId !== videoId) this.#started = false;
    if (this.#started) this.#onStart();
    else setTimeout(() => request === this.#request && this.#onSlow(), START_LIMIT_MS);
    if (this.#videoId === videoId) {
      this.#player.seekTo(seconds, true);
      this.#player.playVideo();
    } else {
      this.#videoId = videoId;
      this.#player.loadVideoById({ videoId, startSeconds: seconds });
    }
  }

  /** Stop, and forget a video that is still loading. */
  async stop() {
    this.#request += 1;
    const request = this.#request;
    if (!this.#player) return;
    await this.#ready;
    if (request === this.#request) this.#player.pauseVideo();
  }

  #create(YT, videoId, seconds) {
    this.#videoId = videoId;
    this.#ready = new Promise((resolve) => {
      this.#player = new YT.Player(this.#mount, {
        host: HOST,
        width: "100%",
        height: "100%",
        videoId,
        playerVars: {
          autoplay: 1,
          start: seconds,
          playsinline: 1,
          rel: 0,
          origin: window.location.origin,
        },
        events: {
          onReady: () => resolve(),
          onStateChange: ({ data }) => this.#follow(data === YT.PlayerState.PLAYING),
          onError: () => this.#onError(NOT_ALLOWED),
        },
      });
    });
  }

  #follow(playing) {
    clearInterval(this.#timer);
    if (playing && !this.#started) {
      this.#started = true;
      this.#onStart();
    }
    const tell = () => this.#onTime(this.#videoId, this.#player.getCurrentTime());
    tell();
    if (playing) this.#timer = setInterval(tell, TICK_MS);
  }
}
