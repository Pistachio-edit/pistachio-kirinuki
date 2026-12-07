// 내 컴퓨터 안의 앱(엔진 서버)과 연결하기 — HTTP 와 WebSocket.
// 1단계에서는 scripts/uxp_test_server.py (테스트 서버)와 연결해 본다.
"use strict";

const identity = require("../identity.js");

function errorText(e) {
  if (!e) return "알 수 없는 오류";
  return e.message ? e.message : String(e);
}

function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`시간 초과 (${ms}ms)`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function baseUrl(host, port) {
  return `http://${host}:${port}`;
}

/** HTTP 로 /hello 를 불러 "우리 앱"이 응답하는지 확인 */
async function probeHttp(host, port, timeoutMs) {
  const url = `${baseUrl(host, port)}/hello`;
  const started = Date.now();
  try {
    const response = await withTimeout(fetch(url, { headers: { Accept: "application/json" } }), timeoutMs || 1500);
    const body = await response.json();
    const ours = body && body.service === identity.engineServiceId;
    return {
      ok: Boolean(response.ok && ours),
      url,
      ms: Date.now() - started,
      status: response.status,
      body,
      error: ours ? undefined : "다른 프로그램이 이 포트를 쓰고 있습니다",
    };
  } catch (e) {
    return { ok: false, url, ms: Date.now() - started, error: errorText(e) };
  }
}

/** WebSocket 으로 연결해 ping → pong 이 오가는지 확인 */
function probeWebSocket(host, port, timeoutMs) {
  const url = `ws://${host}:${port}/ws`;
  const started = Date.now();
  return new Promise((resolve) => {
    let socket = null;
    let finished = false;
    const done = (result) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      try {
        if (socket) socket.close();
      } catch (e) {
        // 이미 닫힘
      }
      resolve(Object.assign({ url, ms: Date.now() - started }, result));
    };
    const timer = setTimeout(() => done({ ok: false, error: `시간 초과 (${timeoutMs || 2000}ms)` }), timeoutMs || 2000);
    try {
      socket = new WebSocket(url);
    } catch (e) {
      done({ ok: false, error: errorText(e) });
      return;
    }
    socket.onopen = () => socket.send(JSON.stringify({ type: "ping" }));
    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message.type === "pong") done({ ok: true });
      } catch (e) {
        done({ ok: false, error: `응답을 읽지 못했습니다: ${errorText(e)}` });
      }
    };
    socket.onerror = (event) => done({ ok: false, error: `연결 오류 ${event && event.message ? event.message : ""}`.trim() });
    socket.onclose = () => done({ ok: false, error: "연결이 닫혔습니다" });
  });
}

/** 후보 주소(이름 × 포트)를 차례로 확인해 처음 응답하는 앱을 찾는다 */
async function findEngine(timeoutMs) {
  const tried = [];
  for (const host of identity.engineHosts) {
    for (const port of identity.enginePorts) {
      const result = await probeHttp(host, port, timeoutMs || 800);
      tried.push(result);
      if (result.ok) return { found: true, host, port, hello: result.body, tried };
    }
  }
  return { found: false, tried };
}

/**
 * 연결 시험 전체: 주소 이름(localhost / 127.0.0.1)마다 HTTP·WebSocket 이 되는지.
 * 1단계 보고용이므로 되는 것을 찾아도 멈추지 않고 모두 확인한다.
 */
async function runConnectionTest() {
  const rows = [];
  for (const host of identity.engineHosts) {
    let httpOk = null;
    for (const port of identity.enginePorts) {
      const result = await probeHttp(host, port, 1500);
      if (result.ok) {
        httpOk = { port, result };
        break;
      }
      if (port === identity.enginePorts[0]) rows.push({ host, port, kind: "HTTP", result });
    }
    if (httpOk) {
      rows.push({ host, port: httpOk.port, kind: "HTTP", result: httpOk.result });
      rows.push({ host, port: httpOk.port, kind: "WebSocket", result: await probeWebSocket(host, httpOk.port, 3000) });
    } else {
      const port = identity.enginePorts[0];
      rows.push({ host, port, kind: "WebSocket", result: await probeWebSocket(host, port, 3000) });
    }
  }
  return rows;
}

/**
 * 앱과 계속 연결해 두는 WebSocket (진행률 받기, 개발용 원격 명령 받기).
 * onMessage(message) 로 서버가 보낸 내용을 받는다.
 */
class EngineLink {
  constructor(host, port, onMessage, onClose) {
    this.host = host;
    this.port = port;
    this.onMessage = onMessage;
    this.onClose = onClose;
    this.socket = null;
  }

  get url() {
    return `ws://${this.host}:${this.port}/ws`;
  }

  get http() {
    return baseUrl(this.host, this.port);
  }

  open(timeoutMs) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("WebSocket 연결 시간 초과")), timeoutMs || 3000);
      const socket = new WebSocket(this.url);
      socket.onopen = () => {
        clearTimeout(timer);
        this.socket = socket;
        resolve(this);
      };
      socket.onerror = () => {
        clearTimeout(timer);
        reject(new Error("WebSocket 연결 오류"));
      };
      socket.onmessage = (event) => {
        let message = null;
        try {
          message = JSON.parse(event.data);
        } catch (e) {
          return;
        }
        if (this.onMessage) this.onMessage(message);
      };
      socket.onclose = () => {
        const wasOpen = this.socket === socket;
        this.socket = null;
        if (wasOpen && this.onClose) this.onClose();
      };
    });
  }

  get isOpen() {
    return Boolean(this.socket);
  }

  send(message) {
    if (!this.socket) return false;
    this.socket.send(JSON.stringify(message));
    return true;
  }

  close() {
    if (this.socket) this.socket.close();
    this.socket = null;
  }

  async postJson(path, body, timeoutMs) {
    const response = await withTimeout(
      fetch(`${this.http}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
      timeoutMs || 5000
    );
    if (!response.ok) throw new Error(`${path} 요청 실패 (HTTP ${response.status})`);
    return response.json();
  }

  async getJson(path, timeoutMs) {
    const response = await withTimeout(fetch(`${this.http}${path}`), timeoutMs || 5000);
    if (!response.ok) throw new Error(`${path} 요청 실패 (HTTP ${response.status})`);
    return response.json();
  }
}

module.exports = { probeHttp, probeWebSocket, findEngine, runConnectionTest, EngineLink, withTimeout };
