"use strict";

const startButton = document.getElementById("start");
const sampleButton = document.getElementById("sample");
const stopButton = document.getElementById("stop");
const confirmButton = document.getElementById("confirm");
const clearDraftButton = document.getElementById("clear-draft");
const copyButton = document.getElementById("copy");
const clearButton = document.getElementById("clear");
const status = document.getElementById("status");
const statusDetail = document.getElementById("status-detail");
const transcript = document.getElementById("transcript");
const finalText = document.getElementById("final-text");
const placeholder = document.getElementById("placeholder");
const draftText = document.getElementById("draft-text");
const draftList = document.getElementById("draft-segments");

const sampleRate = 16000;
const frameBytes = 4096;
const pendingLimit = 64;
const confirmed = [];
const draftSegments = [];
const semanticQueue = [];
let semanticRequest = null;
let recording = null;
let confirming = false;

function setStatus(label, detail = "", state = "idle") {
  status.textContent = label;
  status.dataset.state = state;
  statusDetail.textContent = detail;
}

function updateControls() {
  const busy = recording !== null || confirming;
  startButton.disabled = busy;
  sampleButton.disabled = busy;
  stopButton.disabled = confirming || !recording?.running;
  const canConfirm = recording
    ? recording.running && recording.mode === "microphone"
    : draftSegments.length > 0;
  confirmButton.disabled = confirming || !canConfirm;
  clearDraftButton.disabled = busy || draftSegments.length === 0;
  const hasText = confirmed.length > 0 || draftSegments.length > 0;
  copyButton.disabled = busy || !hasText;
  clearButton.disabled = busy || !hasText;
}

async function request(url, body, {
  type = "application/octet-stream",
  controller = new AbortController(),
  timeoutMs = 30000,
  service = "语音识别服务",
} = {}) {
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: body ? { "Content-Type": type } : undefined,
      body,
      signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || service + "暂时无法处理请求。");
    }
    return data;
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error(service + "响应超时。");
    }
    if (error instanceof TypeError || error instanceof SyntaxError) {
      throw new Error("无法连接本地" + service + "。");
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function showSemantic(result, interpretation) {
  if (interpretation.kind === "reject") {
    result.textContent = "未识别到有效的搬运指令。";
    return;
  }
  const colors = new Map([["red", "红色"], ["green", "绿色"], ["blue", "蓝色"]]);
  const actions = new Map([["pick", "抓取"], ["cross_stairs", "跨越台阶"], ["place", "放下"]]);
  const color = colors.get(interpretation.color);
  const { actions: sequence, placement } = interpretation;
  const picksAndCrosses = Array.isArray(sequence) &&
    sequence[0] === "pick" && sequence[1] === "cross_stairs";
  const holds = picksAndCrosses && sequence.length === 2 && placement === null;
  const places = picksAndCrosses && sequence.length === 3 &&
    sequence[2] === "place" && placement === "far_side_ground";
  if (interpretation.kind !== "transport" || !color || !(holds || places)) {
    throw new Error("语义解析服务返回了无法显示的结果。");
  }
  const order = document.createElement("ol");
  for (const action of sequence) {
    const step = document.createElement("li");
    step.textContent = actions.get(action);
    order.append(step);
  }
  const placementLabel = holds ? "不放下，保持夹持" : "对侧地面";
  const details = document.createElement("dl");
  details.className = "semantic-details";
  for (const [label, value] of [["目标颜色", color], ["动作顺序", order], ["放置位置", placementLabel]]) {
    const field = document.createElement("div");
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    if (typeof value === "string") {
      description.textContent = value;
    } else {
      description.append(value);
    }
    field.append(term, description);
    details.append(field);
  }
  result.replaceChildren(details);
}

async function drainSemanticQueue() {
  if (semanticRequest) {
    return;
  }
  while (semanticQueue.length > 0) {
    const { text, result } = semanticQueue.shift();
    semanticRequest = new AbortController();
    result.textContent = "正在解析指令…";
    try {
      const interpretation = await request("/semantic", JSON.stringify({ text }), {
        type: "application/json",
        controller: semanticRequest,
        timeoutMs: 120000,
        service: "语义解析服务",
      });
      if (result.isConnected) {
        showSemantic(result, interpretation);
      }
    } catch (error) {
      if (result.isConnected) {
        result.dataset.state = "error";
        result.textContent = error.message;
      }
    } finally {
      semanticRequest = null;
    }
  }
}

function assembleDraft() {
  // A VAD boundary can add a sentence mark in the middle of one spoken command.
  return draftSegments.map((segment, index) => {
    const text = segment.trim();
    return index === draftSegments.length - 1 ? text : text.replace(/[。！？!?.,，、；;]+$/, "");
  }).filter(Boolean).join("，");
}

function appendSegments(list, segments) {
  for (const segment of segments) {
    const item = document.createElement("li");
    item.textContent = segment;
    list.append(item);
  }
}

function refreshDraft() {
  const text = assembleDraft();
  draftText.textContent = text || "说话后，转写会追加到这里。";
  draftText.dataset.empty = String(!text);
  draftList.hidden = draftSegments.length === 0;
  updateControls();
}

function clearDraft() {
  draftSegments.length = 0;
  draftList.replaceChildren();
  refreshDraft();
}

function showTranscript({ segments }) {
  const nonempty = segments.filter((segment) => segment.trim());
  if (nonempty.length === 0) {
    return;
  }
  draftSegments.push(...nonempty);
  appendSegments(draftList, nonempty);
  refreshDraft();
}

function appendHistory(text, segments) {
  const follow = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 48;
  const entry = document.createElement("article");
  entry.className = "utterance";
  const paragraph = document.createElement("p");
  paragraph.className = "utterance-text";
  paragraph.textContent = text;
  const source = document.createElement("details");
  const sourceLabel = document.createElement("summary");
  sourceLabel.textContent = "原始转写片段";
  const originals = document.createElement("ol");
  originals.className = "source-segments";
  appendSegments(originals, segments);
  source.append(sourceLabel, originals);
  const result = document.createElement("div");
  result.className = "semantic-result";
  result.setAttribute("role", "status");
  result.textContent = "等待解析…";
  entry.append(paragraph, source, result);
  finalText.append(entry);
  placeholder.hidden = true;
  semanticQueue.push({ text, result });
  if (follow) {
    transcript.scrollTop = transcript.scrollHeight;
  }
}

async function confirmDraft() {
  if (confirmButton.disabled) {
    return;
  }
  confirming = true;
  updateControls();
  try {
    const capture = recording;
    if (capture) {
      await finishRecording(capture);
      if (capture.issue) {
        return;
      }
    }
    const text = assembleDraft();
    if (!text) {
      setStatus("没有识别到语音", "请重新录音后确认。");
      return;
    }
    const originals = draftSegments.slice();
    appendHistory(text, originals);
    confirmed.push(...originals);
    clearDraft();
    setStatus("指令已确认");
    void drainSemanticQueue();
  } finally {
    confirming = false;
    updateControls();
  }
}

async function drainPackets(capture) {
  try {
    while (capture.packets.length > 0) {
      const packet = capture.packets.shift();
      showTranscript(await request(capture.endpoint + "/audio", packet));
    }
  } catch (error) {
    capture.packets.length = 0;
    capture.discardAudio = true;
    finishRecording(capture, error.message);
  } finally {
    capture.uploading = null;
  }
}

function queuePacket(capture, buffer) {
  if (capture.discardAudio) {
    return;
  }
  if (capture.packets.length >= pendingLimit) {
    capture.discardAudio = true;
    finishRecording(capture, "识别速度跟不上录音，已停止录制并保留前面收到的文字。");
    return;
  }
  capture.packets.push(buffer);
  capture.uploading ??= drainPackets(capture);
}

async function openSession(capture) {
  const { session } = await request("/sessions?backend=sensevoice");
  capture.endpoint = "/sessions/" + encodeURIComponent(session);
  capture.running = true;
  updateControls();
}

function stopTracks(capture) {
  capture.stream?.getTracks().forEach((track) => track.stop());
  capture.stream = null;
}

async function releaseMicrophone(capture) {
  let flushed;
  if (capture.source) {
    flushed = new Promise((resolve) => {
      const timeout = setTimeout(() => {
        capture.issue ||= "麦克风停止响应，已提交收到的音频。";
        resolve();
      }, 1000);
      capture.resolveFlush = () => {
        clearTimeout(timeout);
        resolve();
      };
      capture.worklet.port.postMessage("flush");
    });
  }
  stopTracks(capture);
  await flushed;
  capture.source?.disconnect();
  capture.worklet?.disconnect();
  capture.worklet?.port.close();
  if (capture.context && capture.context.state !== "closed") {
    await capture.context.close();
  }
}

async function finishRecording(capture, issue = "") {
  capture.issue ||= issue;
  if (capture.finishing) {
    return capture.finishing;
  }
  capture.running = false;
  setStatus("正在完成", "正在识别剩余音频，请稍候。");
  updateControls();

  capture.finishing = (async () => {
    try {
      await releaseMicrophone(capture);
    } catch {
      capture.issue ||= "麦克风停止响应，已提交收到的音频。";
    }
    try {
      await capture.uploading;
      if (capture.endpoint) {
        showTranscript(await request(capture.endpoint + "/stop"));
      }
    } catch (error) {
      capture.issue ||= error.message;
    } finally {
      recording = null;
      updateControls();
      if (capture.issue) {
        setStatus("转写中断", capture.issue, "error");
      } else {
        const detail = draftSegments.length > 0 ? "可继续录音追加，或点击「确认并解析」。" : "";
        setStatus("转写结束", detail);
      }
    }
  })();
  return capture.finishing;
}

function microphoneError(error) {
  const explanations = {
    NotAllowedError: "麦克风权限被拒绝。请在浏览器的地址栏开启麦克风权限，或试转写示例。",
    NotFoundError: "没有检测到麦克风。请连接麦克风，或点击「试转写示例」。",
    NotReadableError: "无法读取麦克风。请检查系统麦克风权限或关闭可能占用它的应用。",
    NotSupportedError: "当前浏览器或音频设备不支持 16 kHz 录音，请用新版 Firefox 或 Chrome 打开。",
    SecurityError: "浏览器阻止了麦克风访问。请检查浏览器和系统设置，或试转写示例。",
  };
  return explanations[error.name] || error.message;
}

function newCapture(mode) {
  const capture = { mode, packets: [], running: false, issue: "" };
  recording = capture;
  updateControls();
  return capture;
}

async function startMicrophone() {
  const capture = newCapture("microphone");
  setStatus("正在连接麦克风", "浏览器询问时，请允许访问麦克风。");
  try {
    if (!window.isSecureContext) {
      throw new Error("麦克风需要安全的页面。请从本机的 localhost 地址打开此窗口。");
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext || !window.AudioWorkletNode) {
      throw new Error("当前浏览器无法录音。请用新版 Firefox 或 Chrome 打开，或试转写示例。");
    }

    capture.context = new AudioContext({ sampleRate, latencyHint: "interactive" });
    if (capture.context.sampleRate !== sampleRate) {
      throw new Error("当前浏览器无法以 16 kHz 录音。请用新版 Firefox 或 Chrome 打开。");
    }
    const playing = capture.context.resume();
    playing.catch(() => {});
    capture.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    await playing;
    await capture.context.audioWorklet.addModule("/pcm-worklet.js");

    capture.worklet = new AudioWorkletNode(capture.context, "speech-pcm", {
      channelCount: 1,
      channelCountMode: "explicit",
    });
    capture.worklet.port.onmessage = ({ data }) => {
      if (data.type === "audio") {
        queuePacket(capture, data.buffer);
      } else if (data.type === "flushed") {
        capture.resolveFlush?.();
      }
    };
    capture.worklet.addEventListener("processorerror", () => {
      capture.discardAudio = true;
      finishRecording(capture, "录音发生错误，请重新开始。");
    });

    setStatus("正在启动识别", "首次加载模型可能需要一点时间。");
    await openSession(capture);
    capture.stream.getTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        finishRecording(capture, "麦克风已断开。");
      }, { once: true });
      if (track.readyState === "ended") {
        throw new Error("麦克风已断开。");
      }
    });
    capture.source = capture.context.createMediaStreamSource(capture.stream);
    capture.worklet.connect(capture.context.destination);
    capture.source.connect(capture.worklet);
    setStatus("正在录音", "停顿后追加转写。说完后可点击「确认并解析」。", "active");
  } catch (error) {
    await finishRecording(capture, microphoneError(error));
  }
}

function sampleAudio(wav) {
  const view = new DataView(wav);
  const invalid = () => new Error("示例音频须为 16 kHz、单声道、16 位 PCM WAV。");
  // Locate the data chunk because WAV metadata may appear between fmt and data.
  if (view.byteLength < 44 || view.getUint32(0) !== 0x52494646 ||
      view.getUint32(8) !== 0x57415645) {
    throw invalid();
  }
  let validFormat = false;
  let pcm;
  for (let offset = 12; offset + 8 <= view.byteLength;) {
    const id = view.getUint32(offset);
    const size = view.getUint32(offset + 4, true);
    const start = offset + 8;
    const end = start + size;
    if (end > view.byteLength) {
      throw invalid();
    }
    if (id === 0x666d7420 && size >= 16) {
      validFormat = view.getUint16(start, true) === 1 &&
        view.getUint16(start + 2, true) === 1 &&
        view.getUint32(start + 4, true) === sampleRate &&
        view.getUint16(start + 14, true) === 16;
    } else if (id === 0x64617461 && size > 0 && size % 2 === 0) {
      pcm = wav.slice(start, end);
    }
    offset = end + size % 2;
  }
  if (!validFormat || !pcm) {
    throw invalid();
  }
  return pcm;
}

async function startSample() {
  const capture = newCapture("sample");
  setStatus("正在加载示例");
  try {
    const response = await fetch("/sample.wav");
    if (!response.ok) {
      throw new Error("当前无法加载示例音频。");
    }
    const pcm = sampleAudio(await response.arrayBuffer());
    setStatus("正在启动识别", "首次加载模型可能需要一点时间。");
    await openSession(capture);
    setStatus("正在转写示例", "已使用内置录音。", "active");
    const begin = performance.now();
    for (let offset = 0; offset < pcm.byteLength && capture.running; offset += frameBytes) {
      const deadline = begin + offset * 1000 / (sampleRate * 2);
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, deadline - performance.now())));
      if (capture.running) {
        queuePacket(capture, pcm.slice(offset, offset + frameBytes));
      }
    }
    if (capture.running) {
      await finishRecording(capture);
    }
  } catch (error) {
    await finishRecording(capture, error.message);
  }
}

startButton.addEventListener("click", startMicrophone);
sampleButton.addEventListener("click", startSample);
stopButton.addEventListener("click", () => finishRecording(recording));
confirmButton.addEventListener("click", confirmDraft);
clearDraftButton.addEventListener("click", () => {
  clearDraft();
  setStatus("草稿已清空");
});
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText([...confirmed, ...draftSegments].join("\n"));
    setStatus("已复制转写文字");
  } catch {
    setStatus("复制失败", "可以直接选中文字后手动复制。", "error");
  }
});
clearButton.addEventListener("click", () => {
  confirmed.length = 0;
  semanticQueue.length = 0;
  finalText.replaceChildren();
  semanticRequest?.abort();
  placeholder.hidden = false;
  clearDraft();
  setStatus("准备就绪");
});
window.addEventListener("pagehide", () => {
  if (recording) {
    stopTracks(recording);
    if (recording.endpoint) {
      navigator.sendBeacon?.(recording.endpoint + "/stop");
    }
  }
});
updateControls();
