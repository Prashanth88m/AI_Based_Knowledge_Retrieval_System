"""Unified chat composition, browser speech input, and answer playback."""

from collections.abc import Callable

import streamlit as st


def append_transcript(draft: str, transcript: str) -> str:
    """Append recognized speech to the editable chat draft."""
    existing_text = draft.strip()
    recognized_text = transcript.strip()
    return f"{existing_text} {recognized_text}".strip()


_CHAT_COMPOSER = st.components.v2.component(
    "nexus_chat_composer",
    html="""
    <div class="composer-shell">
      <textarea
        class="composer-input"
        rows="1"
        aria-label="Ask anything about your knowledge base"
        placeholder="Ask anything about your knowledge base..."
      ></textarea>
      <div class="composer-actions">
        <button
          type="button"
          class="composer-microphone"
          aria-label="Open voice input"
          title="Speak a question"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Z"></path>
            <path d="M19 11a7 7 0 0 1-14 0M12 18v4m-4 0h8"></path>
          </svg>
        </button>
        <button
          type="button"
          class="composer-send"
          aria-label="Send message"
          title="Send message"
          disabled
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 19V5m-7 7 7-7 7 7"></path>
          </svg>
        </button>
      </div>
    </div>
    """,
    css="""
    .composer-shell {
      display: flex;
      align-items: flex-end;
      gap: 8px;
      width: 100%;
      box-sizing: border-box;
      padding: 8px;
      border: 1px solid #dce3eb;
      border-radius: 22px;
      background: #fff;
      box-shadow: 0 4px 16px rgba(31, 51, 72, 0.065);
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    .composer-shell:focus-within {
      border-color: #3985d6;
      box-shadow: 0 0 0 2px rgba(57, 133, 214, 0.13);
    }
    .composer-input {
      display: block;
      flex: 1 1 auto;
      min-width: 0;
      min-height: 42px;
      max-height: none;
      box-sizing: border-box;
      padding: 9px 10px;
      border: 0;
      outline: 0;
      resize: none;
      overflow: hidden;
      background: transparent;
      color: #202b38;
      font: 16px/1.5 Inter, "Segoe UI", Arial, sans-serif;
    }
    .composer-input::placeholder {
      color: #7a8491;
    }
    .composer-actions {
      display: flex;
      flex: 0 0 auto;
      align-items: center;
      gap: 6px;
    }
    .composer-shell button {
      display: inline-flex;
      width: 40px;
      height: 40px;
      align-items: center;
      justify-content: center;
      padding: 0;
      border: 0;
      border-radius: 50%;
      cursor: pointer;
      transition: background-color 140ms ease, opacity 140ms ease;
    }
    .composer-shell button svg {
      width: 21px;
      height: 21px;
      fill: none;
      stroke: currentColor;
      stroke-linecap: round;
      stroke-linejoin: round;
      stroke-width: 1.8;
    }
    .composer-microphone {
      background: #f0f3f7;
      color: #344054;
    }
    .composer-microphone:hover {
      background: #e4e9ef;
    }
    .composer-send {
      background: #3985d6;
      color: #fff;
    }
    .composer-send:hover:not(:disabled) {
      background: #2f74bd;
    }
    .composer-send:disabled {
      background: #e6ebf0;
      color: #9aa5b1;
      cursor: not-allowed;
    }
    @media (max-width: 480px) {
      .composer-shell {
        gap: 4px;
        padding: 6px;
        border-radius: 19px;
      }
      .composer-actions {
        gap: 3px;
      }
      .composer-shell button {
        width: 38px;
        height: 38px;
      }
      .composer-input {
        padding-left: 7px;
        font-size: 15px;
      }
    }
    """,
    js="""
    const instances = new WeakMap();

    export default function(component) {
      const { data = {}, parentElement, setStateValue, setTriggerValue } = component;
      const shell = parentElement.querySelector(".composer-shell");
      const input = parentElement.querySelector(".composer-input");
      const sendButton = parentElement.querySelector(".composer-send");
      const microphoneButton = parentElement.querySelector(".composer-microphone");
      if (!shell || !input || !sendButton || !microphoneButton) return;

      const sidebarWidth = data.sidebarWidth || "17rem";
      const composerWidth =
        `min(48rem, calc(100vw - ${sidebarWidth} - 2.5rem))`;
      const requestMobileRail = () => {
        if (window.innerWidth <= 700 && sidebarWidth !== "4.8rem") {
          setTriggerValue("mobile_compact", true);
        }
      };
      requestMobileRail();

      shell.style.position = "fixed";
      shell.style.left =
        `calc(${sidebarWidth} + (100vw - ${sidebarWidth} - ${composerWidth}) / 2)`;
      shell.style.bottom = "8px";
      shell.style.width = composerWidth;
      shell.style.zIndex = "1001";

      let state = instances.get(parentElement);
      if (!state) {
        state = { value: "", lastPythonValue: null };
        instances.set(parentElement, state);
      }

      const incoming = String(data.value || "");
      if (state.lastPythonValue !== incoming) {
        state.lastPythonValue = incoming;
        state.value = incoming;
        if (input.value !== incoming) input.value = incoming;
      }

      const resize = () => {
        input.style.height = "auto";
        input.style.height = `${input.scrollHeight}px`;
      };
      const updateSendButton = () => {
        sendButton.disabled = !input.value.trim();
      };
      const handleResize = () => {
        resize();
        requestMobileRail();
      };
      window.addEventListener("resize", handleResize);
      const resizeObserver = new ResizeObserver(handleResize);
      resizeObserver.observe(shell);
      const submit = () => {
        const value = input.value.trim();
        if (!value) return;
        state.value = input.value;
        setStateValue("value", state.value);
        setTriggerValue("submitted", value);
      };
      const persistDraft = () => {
        state.value = input.value;
        setStateValue("value", state.value);
      };

      resize();
      updateSendButton();
      input.oninput = () => {
        state.value = input.value;
        resize();
        updateSendButton();
      };
      input.onblur = event => {
        if (
          event.relatedTarget !== sendButton &&
          event.relatedTarget !== microphoneButton
        ) {
          persistDraft();
        }
      };
      input.onkeydown = event => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          submit();
        }
      };
      sendButton.onclick = submit;
      microphoneButton.onclick = () => {
        state.value = input.value;
        setStateValue("value", state.value);
        setTriggerValue("open_voice", true);
      };
      return () => {
        window.removeEventListener("resize", handleResize);
        resizeObserver.disconnect();
        input.oninput = null;
        input.onblur = null;
        input.onkeydown = null;
        sendButton.onclick = null;
        microphoneButton.onclick = null;
      };
    }
    """,
)


_VOICE_COMPONENT = st.components.v2.component(
    "nexus_voice_interaction",
    html="""
    <div class="voice-root">
      <section class="recording-controls">
        <div class="recording-header">
          <div class="mic-indicator" aria-hidden="true">
            <svg viewBox="0 0 24 24">
              <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Z"></path>
              <path d="M19 11a7 7 0 0 1-14 0M12 18v4m-4 0h8"></path>
            </svg>
          </div>
          <div>
            <p class="voice-title">Voice input</p>
            <p class="voice-status" aria-live="polite">
              Start when you're ready to ask a question.
            </p>
          </div>
        </div>
        <p class="recognized-text" aria-live="polite"></p>
        <div class="recording-actions">
          <button type="button" data-action="start" class="start-button">
            Start listening
          </button>
          <button type="button" data-action="stop" class="quiet" disabled>
            Stop
          </button>
        </div>
      </section>
      <section class="playback-controls">
        <div class="playback-row">
          <button type="button" data-action="play" class="play-button">
            Play
          </button>
          <button
            type="button"
            data-action="pause"
            class="quiet"
            aria-label="Pause speech"
            disabled
          >Pause</button>
          <button
            type="button"
            data-action="resume"
            class="quiet"
            aria-label="Resume speech"
            disabled
          >Resume</button>
          <button
            type="button"
            data-action="stop-speech"
            class="quiet"
            aria-label="Stop speech"
            disabled
          >Stop</button>
        </div>
        <p class="playback-status" aria-live="polite">
          Answer is available to read aloud.
        </p>
      </section>
    </div>
    """,
    css="""
    .voice-root {
      box-sizing: border-box;
      width: 100%;
      color: var(--st-text-color, #202b38);
      font: 14px/1.5 Inter, "Segoe UI", Arial, sans-serif;
    }
    .recording-controls,
    .playback-controls {
      width: 100%;
    }
    .recording-header {
      display: flex;
      align-items: center;
      gap: 16px;
      padding: 8px 0 14px;
    }
    .mic-indicator {
      display: flex;
      width: 62px;
      height: 62px;
      flex: 0 0 62px;
      align-items: center;
      justify-content: center;
      border-radius: 50%;
      background: #eaf3fe;
      color: #3985d6;
    }
    .mic-indicator svg {
      width: 28px;
      height: 28px;
      fill: none;
      stroke: currentColor;
      stroke-linecap: round;
      stroke-linejoin: round;
      stroke-width: 1.7;
    }
    .mic-indicator.is-listening {
      animation: nexus-listening 1.5s ease-out infinite;
    }
    @keyframes nexus-listening {
      0% { box-shadow: 0 0 0 0 rgba(57, 133, 214, 0.35); }
      70% { box-shadow: 0 0 0 13px rgba(57, 133, 214, 0); }
      100% { box-shadow: 0 0 0 0 rgba(57, 133, 214, 0); }
    }
    .voice-title {
      margin: 0 0 3px;
      color: #202b38;
      font-size: 1rem;
      font-weight: 650;
    }
    .voice-status,
    .playback-status {
      margin: 0;
      color: #667085;
      line-height: 1.5;
      overflow-wrap: anywhere;
    }
    .recognized-text {
      min-height: 1.5em;
      margin: 0 0 14px;
      color: #202b38;
      overflow-wrap: anywhere;
      white-space: pre-wrap;
    }
    .recording-actions,
    .playback-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .voice-root button {
      min-height: 38px;
      padding: 8px 13px;
      border: 1px solid #dce3eb;
      border-radius: 10px;
      background: #fff;
      color: #202b38;
      cursor: pointer;
      font: inherit;
      font-weight: 600;
    }
    .voice-root button.start-button,
    .voice-root button.play-button {
      border-color: #3985d6;
      background: #3985d6;
      color: #fff;
    }
    .voice-root button:hover:not(:disabled) {
      filter: brightness(0.97);
    }
    .voice-root button:disabled {
      cursor: not-allowed;
      opacity: 0.48;
    }
    .playback-status {
      margin-top: 6px;
      font-size: 0.84rem;
    }
    @media (max-width: 480px) {
      .recording-header { gap: 12px; }
      .mic-indicator {
        width: 54px;
        height: 54px;
        flex-basis: 54px;
      }
      .recording-actions,
      .playback-row { gap: 6px; }
    }
    """,
    js="""
    const instances = new WeakMap();

    function recognitionError(code) {
      const messages = {
        "not-allowed": "Microphone permission was denied. Allow microphone access and try again.",
        "service-not-allowed": "Speech recognition is blocked by this browser or device.",
        "audio-capture": "No microphone was found. Connect a microphone and try again.",
        "no-speech": "No speech was detected. Try again when ready.",
        "network": "The browser speech service is unavailable. Check your connection and retry.",
        "aborted": "Voice input was cancelled."
      };
      return messages[code] || "Voice input failed. Check microphone access and try again.";
    }

    function speechBus() {
      if (!window.__nexusSpeechPlayback) {
        window.__nexusSpeechPlayback = {
          activeKey: null,
          status: "",
          utterance: null,
          controls: new Map()
        };
      }
      return window.__nexusSpeechPlayback;
    }

    function refreshPlayback(bus, synthesis) {
      for (const [key, controls] of bus.controls) {
        const active = bus.activeKey === key && synthesis.speaking;
        controls.play.disabled = active && !synthesis.paused;
        controls.pause.disabled = !active || synthesis.paused;
        controls.resume.disabled = !active || !synthesis.paused;
        controls.stop.disabled = !active;
        controls.status.textContent = active
          ? bus.status
          : "Answer is available to read aloud.";
      }
    }

    export default function(component) {
      const {
        data = {},
        key,
        parentElement,
        setTriggerValue
      } = component;
      const root = parentElement.querySelector(".voice-root");
      if (!root) return;

      let state = instances.get(parentElement);
      if (!state) {
        state = {
          recognition: null,
          transcript: "",
          listening: false,
          stopRequested: false,
          resetToken: data.resetToken
        };
        instances.set(parentElement, state);
      }

      if (state.resetToken !== data.resetToken) {
        if (state.recognition && state.listening) {
          try { state.recognition.abort(); } catch (_) {}
        }
        state.resetToken = data.resetToken;
        state.recognition = null;
        state.transcript = "";
        state.listening = false;
        state.stopRequested = false;
      }

      const recording = root.querySelector(".recording-controls");
      const playback = root.querySelector(".playback-controls");
      recording.hidden = data.mode !== "recording";
      playback.hidden = data.mode !== "playback";

      if (data.mode === "recording") {
        const status = recording.querySelector(".voice-status");
        const transcriptNode = recording.querySelector(".recognized-text");
        const indicator = recording.querySelector(".mic-indicator");
        const startButton = recording.querySelector('[data-action="start"]');
        const stopButton = recording.querySelector('[data-action="stop"]');
        const Recognition =
          window.SpeechRecognition || window.webkitSpeechRecognition;

        if (!Recognition) {
          status.textContent =
            "Speech recognition is not supported in this browser. You can close this dialog and type your question.";
          startButton.disabled = true;
          stopButton.disabled = true;
          return () => {};
        }

        const updateListeningState = () => {
          indicator.classList.toggle("is-listening", state.listening);
          startButton.disabled = state.listening;
          stopButton.disabled = !state.listening;
        };
        transcriptNode.textContent = state.transcript;
        updateListeningState();

        startButton.onclick = () => {
          if (state.listening) return;
          const recognition = new Recognition();
          state.recognition = recognition;
          state.stopRequested = false;
          state.listening = true;
          recognition.lang = data.language === "auto"
            ? (navigator.language || "en-US")
            : (data.language || "en-US");
          recognition.continuous = true;
          recognition.interimResults = true;
          recognition.maxAlternatives = 1;
          status.textContent = "Listening… speak clearly, then select Stop.";
          updateListeningState();

          recognition.onresult = event => {
            state.transcript = Array.from(event.results)
              .map(result => result[0].transcript)
              .join(" ")
              .trim();
            transcriptNode.textContent = state.transcript;
          };
          recognition.onerror = event => {
            if (state.recognition !== recognition) return;
            state.listening = false;
            state.stopRequested = false;
            status.textContent = recognitionError(event.error);
            updateListeningState();
          };
          recognition.onend = () => {
            if (state.recognition !== recognition) return;
            state.listening = false;
            updateListeningState();
            if (state.stopRequested) {
              const transcript = state.transcript.trim();
              state.recognition = null;
              if (transcript) {
                setTriggerValue("completed", transcript);
              } else {
                status.textContent =
                  "No speech was captured. Start again or cancel.";
              }
            } else if (state.transcript) {
              status.textContent =
                "Recognition paused. Start again to continue, or cancel.";
            } else {
              status.textContent =
                "Listening stopped. Start again or cancel.";
            }
          };
          try {
            recognition.start();
          } catch (_) {
            state.recognition = null;
            state.listening = false;
            status.textContent =
              "Could not start the microphone. Check its permission and try again.";
            updateListeningState();
          }
        };

        stopButton.onclick = () => {
          if (!state.recognition || !state.listening) return;
          state.stopRequested = true;
          status.textContent = "Finishing transcription…";
          try {
            state.recognition.stop();
          } catch (_) {
            state.stopRequested = false;
            status.textContent =
              "Could not stop the microphone. Try again or cancel.";
          }
        };
        return () => {
          if (state.recognition && state.listening) {
            try { state.recognition.abort(); } catch (_) {}
          }
        };
      }

      const synthesis = window.speechSynthesis;
      const play = playback.querySelector('[data-action="play"]');
      const pause = playback.querySelector('[data-action="pause"]');
      const resume = playback.querySelector('[data-action="resume"]');
      const stop = playback.querySelector('[data-action="stop-speech"]');
      const status = playback.querySelector(".playback-status");
      const answer = String(data.answer || "");
      const bus = speechBus();
      const controls = { play, pause, resume, stop, status };
      bus.controls.set(key, controls);

      if (!synthesis || !window.SpeechSynthesisUtterance) {
        status.textContent =
          "Speech playback is not supported in this browser. The answer remains available as text.";
        play.disabled = true;
        pause.disabled = true;
        resume.disabled = true;
        stop.disabled = true;
        return () => bus.controls.delete(key);
      }

      if (state.answer !== undefined && state.answer !== answer) {
        if (bus.activeKey === key) synthesis.cancel();
        state.answer = answer;
        if (bus.activeKey === key) {
          bus.activeKey = null;
          bus.status = "";
          bus.utterance = null;
        }
      } else {
        state.answer = answer;
      }

      refreshPlayback(bus, synthesis);
      play.disabled = !answer || play.disabled;
      play.onclick = () => {
        synthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(answer);
        utterance.lang = data.language === "auto"
          ? (navigator.language || "en-US")
          : (data.language || "en-US");
        bus.activeKey = key;
        bus.status = "Reading answer aloud…";
        bus.utterance = utterance;
        refreshPlayback(bus, synthesis);
        utterance.onstart = () => {
          bus.status = "Reading answer aloud…";
          refreshPlayback(bus, synthesis);
        };
        utterance.onend = () => {
          if (bus.activeKey !== key) return;
          bus.activeKey = null;
          bus.status = "Finished reading the answer.";
          refreshPlayback(bus, synthesis);
        };
        utterance.onerror = () => {
          if (bus.activeKey !== key) return;
          bus.activeKey = null;
          bus.status = "Speech playback stopped or could not be completed.";
          refreshPlayback(bus, synthesis);
        };
        synthesis.speak(utterance);
      };
      pause.onclick = () => {
        if (bus.activeKey === key && synthesis.speaking && !synthesis.paused) {
          synthesis.pause();
          bus.status = "Speech paused.";
          refreshPlayback(bus, synthesis);
        }
      };
      resume.onclick = () => {
        if (bus.activeKey === key && synthesis.paused) {
          synthesis.resume();
          bus.status = "Reading answer aloud…";
          refreshPlayback(bus, synthesis);
        }
      };
      stop.onclick = () => {
        if (bus.activeKey !== key) return;
        synthesis.cancel();
        bus.activeKey = null;
        bus.status = "Speech playback stopped.";
        bus.utterance = null;
        refreshPlayback(bus, synthesis);
      };
      return () => {
        bus.controls.delete(key);
        if (bus.activeKey === key) {
          synthesis.cancel();
          bus.activeKey = null;
          bus.utterance = null;
        }
      };
    }
    """,
)


def chat_composer(
    *,
    value: str = "",
    key: str = "chat_composer",
    sidebar_width: str = "17rem",
    on_value_change: Callable[[], None] | None = None,
):
    """Render the message field with integrated microphone and send controls."""
    return _CHAT_COMPOSER(
        key=key,
        data={"value": value, "sidebarWidth": sidebar_width},
        width="stretch",
        height="content",
        on_value_change=on_value_change or (lambda: None),
        on_submitted_change=lambda: None,
        on_open_voice_change=lambda: None,
        on_mobile_compact_change=lambda: None,
    )


def voice_interaction(
    *,
    mode: str,
    key: str,
    language: str = "en-US",
    answer: str = "",
    reset_token: int = 0,
):
    """Render a recording dialog body or per-answer playback controls."""
    if mode not in {"recording", "playback"}:
        raise ValueError("mode must be either 'recording' or 'playback'.")
    return _VOICE_COMPONENT(
        key=key,
        data={
            "mode": mode,
            "language": language,
            "answer": answer,
            "resetToken": reset_token,
        },
        width="stretch",
        height="content",
        on_completed_change=lambda: None,
    )
