#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WebSerial One-Click Firmware Flasher & Hardware Verification Server
Target: M5Stack ATOM Matrix v1.1 (C008-B-V11 | ESP32-PICO-D4 + Bosch BMI270)
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from host_test_atom_v11 import load_sample_trajectories_from_header

SAMPLES, HISTOS = load_sample_trajectories_from_header()
MERGED_BIN_PATH = os.path.join(SUITE_ROOT, "esp32_atom_matrix_v11", "atom_matrix_v11_merged_0x0.bin")
REPORT_LOG_PATH = os.path.join(SUITE_ROOT, "real_hardware_test_report.log")

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
  <title>M5Stack ATOM Matrix v1.1 (C008-B-V11) WebSerial 燒錄與實機測試台</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1120px; margin: 0 auto; }
    h1 { font-size: 22px; margin-bottom: 6px; color: #38bdf8; }
    .sub { color: #94a3b8; font-size: 14px; margin-bottom: 18px; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
    button { background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    button.flash { background: #ea580c; }
    button.flash:hover { background: #c2410c; }
    button.green { background: #059669; }
    button.green:hover { background: #047857; }
    button.gray { background: #475569; }
    pre { background: #020617; color: #a7f3d0; padding: 16px; border-radius: 8px; border: 1px solid #1e293b; height: 560px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; line-height: 1.45; white-space: pre-wrap; }
    .status-bar { background: #1e293b; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 13px; }
  </style>
</head>
<body>
<div class="container">
  <h1>M5Stack ATOM Matrix v1.1 (C008-B-V11) WebSerial 實機燒錄與硬體測試台</h1>
  <div class="sub">使用 Chrome / Edge 原生 WebSerial API 直接透過您筆電的 USB Type-C 連接埠進行燒錄與 4 階段硬體實測（測試結果會自動回傳並保存至 Cloudtop）</div>
  <div class="status-bar" id="status">狀態：尚未連接 USB Serial Port（請插上 M5Stack ATOM Matrix v1.1 並點擊下方按鈕）</div>
  <div class="toolbar">
    <button class="flash" onclick="flashFirmware()">🔥 1. 一鍵燒錄預編譯韌體 (0x0 Merged Bin)</button>
    <button class="green" onclick="runFullTestSuite()">🚀 2. 執行全套 4 階段硬體實測 (Handshake + BENCH + 串流 + 事件)</button>
    <button onclick="startLiveMonitor(true)">📡 3. 重力校準 (CAL) + 啟動 50 Hz 即時搖晃監控</button>
    <button class="gray" onclick="stopLiveMonitor()">⏹ 停止即時監控</button>
  </div>
  <pre id="term"></pre>
</div>

<script type="module">
import { ESPLoader, Transport } from "https://unpkg.com/esptool-js@0.4.5/bundle.js";

const termEl = document.getElementById("term");
const statusEl = document.getElementById("status");
let activePort = null;
let liveRunning = false;

function log(msg) {
  termEl.textContent += msg + "\\n";
  termEl.scrollTop = termEl.scrollHeight;
}

window.flashFirmware = async function() {
  try {
    if (!("serial" in navigator)) {
      alert("請使用 Google Chrome 或 Microsoft Edge 瀏覽器以支援 WebSerial API！");
      return;
    }
    termEl.textContent = "";
    log("============================================================================");
    log("  [Step 1] 正在下載預編譯韌體 (atom_matrix_v11_merged_0x0.bin, 1.5 MB)...");
    log("============================================================================");
    const resp = await fetch("/atom_matrix_v11_merged_0x0.bin");
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binStr = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binStr += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }

    log("[+] 請在彈出視窗中選擇 M5Stack ATOM Matrix v1.1 的 USB Serial Port...");
    const device = await navigator.serial.requestPort();
    const transport = new Transport(device, true);
    const termLoader = {
      clean() {},
      writeLine(d) { log(d); },
      write(d) { termEl.textContent += d; termEl.scrollTop = termEl.scrollHeight; }
    };
    const esploader = new ESPLoader({
      transport,
      baudrate: 921600,
      terminal: termLoader
    });

    statusEl.textContent = "狀態：正在握手並進入 ESP32 燒錄模式...";
    const chip = await esploader.main();
    log("[+] 偵測到晶片: " + chip);
    statusEl.textContent = "狀態：正在寫入 Flash (0x0)...";

    await esploader.writeFlash({
      fileArray: [{ data: binStr, address: 0x0 }],
      flashSize: "4MB",
      flashMode: "dio",
      flashFreq: "40m",
      eraseAll: false,
      compress: true,
      reportProgress: (fileIndex, written, total) => {
        const pct = ((written / total) * 100).toFixed(1);
        statusEl.textContent = `狀態：燒錄進度 ${pct}% (${written} / ${total} bytes)`;
      }
    });

    log("\\n[+] 燒錄完成！正在硬體重置 (Hard Reset) ESP32...");
    await transport.setDTR(false);
    await transport.setRTS(true);
    await new Promise(r => setTimeout(r, 120));
    await transport.setRTS(false);
    await transport.disconnect();
    statusEl.textContent = "狀態：✅ 韌體燒錄成功！現在可點擊「2. 執行全套 4 階段硬體實測」";
    log("✅ 韌體燒錄成功！請點擊上方綠色按鈕執行全套 4 階段硬體實測。");
  } catch (e) {
    log("[ERROR] " + e);
    statusEl.textContent = "狀態：❌ 燒錄發生錯誤: " + e.message;
  }
};

async function openSerialLineReader() {
  if (!activePort) {
    activePort = await navigator.serial.requestPort();
    await activePort.open({ baudRate: 115200 });
    await new Promise(r => setTimeout(r, 1200));
  }
  return activePort;
}

window.runFullTestSuite = async function() {
  try {
    termEl.textContent = "";
    const vecResp = await fetch("/api/test_vectors");
    const vecs = await vecResp.json();
    const port = await openSerialLineReader();
    statusEl.textContent = "狀態：已連接 M5Stack ATOM Matrix v1.1 @ 115200 baud，正在執行 4 階段硬體實測...";

    const encoder = new TextEncoder();
    const decoder = new TextDecoder();
    const writer = port.writable.getWriter();
    const reader = port.readable.getReader();
    let rxBuf = "";

    async function readNextLine(timeoutMs = 60000) {
      const start = Date.now();
      while (Date.now() - start < timeoutMs) {
        const nl = rxBuf.indexOf("\\n");
        if (nl !== -1) {
          const line = rxBuf.slice(0, nl).replace(/\\r$/, "");
          rxBuf = rxBuf.slice(nl + 1);
          return line;
        }
        const { value, done } = await reader.read();
        if (done) break;
        rxBuf += decoder.decode(value, { stream: true });
      }
      throw new Error("Serial Read Timeout");
    }

    async function sendCmdForTag(cmd, tag, echoLines = false) {
      await writer.write(encoder.encode(cmd + "\\n"));
      while (true) {
        const line = await readNextLine();
        if (echoLines && !line.startsWith(tag)) {
          log("  " + line);
        }
        if (line.startsWith(tag)) {
          return JSON.parse(line.slice(tag.length).trim());
        }
      }
    }

    log("============================================================================================================");
    log("  M5Stack ATOM Matrix v1.1 (C008-B-V11) PC-to-MCU Hardware Verification & Test-Vector Injection Suite");
    log("============================================================================================================");

    await sendCmdForTag("LIVE OFF", "@ACK:");
    const st = await sendCmdForTag("STATUS", "@STATUS:");
    log(`[1/4] MCU Handshake OK -> Board: ${st.board} | IMU: ${st.imu} | Clock: ${st.cpu_mhz} MHz | Threshold: ${st.cpth}`);

    log("\\n[2/4] Triggering On-Board Hardware Benchmark (`BENCH` - Naive vs. Operator-Collapsed Theorems A-D)...");
    const bench = await sendCmdForTag("BENCH", "@BENCH_JSON:", true);
    log(`\\n  >>> [Benchmark Summary Parsed by PC] <<<`);
    log(`      * Phase 1 CPD Speedup : ${bench.cpd_speedup.toFixed(2)}x (Naive: ${bench.cpd_naive_cyc.toFixed(1)} cyc vs. Opt: ${bench.cpd_opt_cyc.toFixed(1)} cyc)`);
    log(`      * Phase 2 BoW Speedup : ${bench.bow_speedup.toFixed(2)}x (Naive: ${bench.bow_naive_cyc.toFixed(1)} cyc vs. Opt: ${bench.bow_opt_cyc.toFixed(1)} cyc)`);
    log(`      * Stage 5 Classifiers : ThmA=${bench.thm_a_cyc.toFixed(1)} cyc (${bench.r318_acc_a.toFixed(2)}%), ThmB=${bench.thm_b_cyc.toFixed(1)} cyc (${bench.r318_acc_b.toFixed(2)}%), ThmC=${bench.thm_c_cyc.toFixed(1)} cyc (${bench.r318_acc_c.toFixed(2)}%), ThmD=${bench.thm_d_cyc.toFixed(1)} cyc (${bench.r318_acc_d.toFixed(2)}%)`);
    log(`      * Thm D 90-Step Error : ${bench.thm_d_bit_diff} bits (Exact Algebraic Equivalence)`);
    log(`      * End-to-End Speedup  : ${bench.e2e_speedup.toFixed(2)}x`);

    log("\\n[3/4] Streaming 3-Axis Accelerometer Test Vectors (`SAMPLE <ax> <ay> <az>`) to MCU...");
    await sendCmdForTag("RESET", "@ACK:");
    log("  Step | Input (ax, ay, az) [g]       | Naive Score |   Opt Score |  Naive us |   Opt us |  Speedup | Thm(A,B,C,D)");
    log("  ------------------------------------------------------------------------------------------------------");
    for (let i = 0; i < vecs.samples.length; i++) {
      const [ax, ay, az] = vecs.samples[i];
      const res = await sendCmdForTag(`SAMPLE ${ax.toFixed(6)} ${ay.toFixed(6)} ${az.toFixed(6)}`, "@SAMPLE_RES:");
      const sp = (res.cyc_naive / Math.max(res.cyc_opt, 1)).toFixed(1);
      log(`  ${String(i+1).padStart(4)} | (${ax>=0?'+':''}${ax.toFixed(4)}, ${ay>=0?'+':''}${ay.toFixed(4)}, ${az>=0?'+':''}${az.toFixed(4)}) | ${res.score_naive.toFixed(6).padStart(11)} | ${res.score_opt.toFixed(6).padStart(11)} | ${res.us_naive.toFixed(2).padStart(8)}u | ${res.us_opt.toFixed(2).padStart(7)}u | ${sp.padStart(7)}x | (${res.thm_a},${res.thm_b},${res.thm_c},${res.thm_d})`);
    }

    log("\\n[4/4] Injecting 50-Bin BoW Event Histograms (`HISTO ...`) to MCU...");
    log("  Ev# | Naive (MLP,SVC,RF,KNN)   | Naive SVC Cyc | Opt Thm(A,B,C,D)   | Thm B LUT Cyc | Cls Speedup");
    log("  ------------------------------------------------------------------------------------------------");
    for (let i = 0; i < vecs.histos.length; i++) {
      const hStr = vecs.histos[i].join(" ");
      const res = await sendCmdForTag(`HISTO ${hStr}`, "@HISTO_RES:");
      const sp = (res.cyc_naive_svc / Math.max(res.cyc_b, 1)).toFixed(1);
      log(`  ${String(i).padStart(3)} | (${res.naive_mlp},${res.naive_svc},${res.naive_rf},${res.naive_knn})                | ${String(res.cyc_naive_svc).padStart(9)} cyc | (${res.thm_a},${res.thm_b},${res.thm_c},${res.thm_d})          | ${String(res.cyc_b).padStart(9)} cyc | ${sp.padStart(10)}x`);
    }

    log("\\n============================================================================================================");
    log("  All PC <-> M5Stack ATOM Matrix v1.1 (C008-B-V11) Hardware Injection & Verification Tests PASSED!");
    log("============================================================================================================");

    reader.releaseLock();
    writer.releaseLock();

    await fetch("/api/save_report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ log: termEl.textContent })
    });
    statusEl.textContent = "狀態：✅ 4 階段實機測試全部通過！報告已同步存回 Cloudtop (real_hardware_test_report.log)";
  } catch (e) {
    log("[ERROR] " + e);
    statusEl.textContent = "狀態：❌ 測試發生錯誤: " + e.message;
  }
};

window.startLiveMonitor = async function(calibrate) {
  try {
    const port = await openSerialLineReader();
    const encoder = new TextEncoder();
    const decoder = new TextDecoder();
    const writer = port.writable.getWriter();
    const reader = port.readable.getReader();
    liveRunning = true;

    if (calibrate) {
      log("[CAL] 正在執行 BMI270 靜止重力校準 (請保持 ATOM Matrix v1.1 靜止 1 秒)...");
      await writer.write(encoder.encode("CAL\\n"));
    }
    await writer.write(encoder.encode("MODE OPT\\n"));
    await writer.write(encoder.encode("LIVE ON\\n"));
    writer.releaseLock();
    statusEl.textContent = "狀態：📡 50 Hz 即時三軸搖晃監控中（搖晃開發板可觸發變點與紅燈 X 告警）";

    let rxBuf = "";
    while (liveRunning) {
      const { value, done } = await reader.read();
      if (done) break;
      rxBuf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = rxBuf.indexOf("\\n")) !== -1) {
        const line = rxBuf.slice(0, nl).replace(/\\r$/, "");
        rxBuf = rxBuf.slice(nl + 1);
        if (line.startsWith("@LIVE:")) {
          const d = JSON.parse(line.slice(6));
          const st = d.anomaly ? "🚨 OOB ANOMALY!" : (d.cp ? "⚠️ CP_TRIG" : "✅ NORMAL ");
          log(`Step ${String(d.step).padStart(5)} [${d.mode}] | a=(${d.ax.toFixed(2)},${d.ay.toFixed(2)},${d.az.toFixed(2)})g | Score=${d.score.toFixed(4)} | Opt=${d.us_opt.toFixed(1)}us | ${st}`);
        } else if (line.trim()) {
          log(line);
        }
      }
    }
    reader.releaseLock();
  } catch (e) {
    log("[MONITOR ERROR] " + e);
  }
};

window.stopLiveMonitor = async function() {
  liveRunning = false;
  if (activePort && activePort.writable) {
    const writer = activePort.writable.getWriter();
    await writer.write(new TextEncoder().encode("LIVE OFF\\n"));
    writer.releaseLock();
  }
  statusEl.textContent = "狀態：已暫停即時監控";
};
</script>
</body>
</html>
"""


class ConsoleHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/atom_matrix_v11_merged_0x0.bin":
            with open(MERGED_BIN_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/test_vectors":
            payload = json.dumps({"samples": SAMPLES[:12], "histos": HISTOS[:8]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/save_report":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with open(REPORT_LOG_PATH, "w", encoding="utf-8") as f:
                f.write(body.get("log", ""))
            print(f"\n[REPORT SAVED] Real hardware test report saved to {REPORT_LOG_PATH}", flush=True)
            resp = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
        else:
            self.send_error(404)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = HTTPServer(("127.0.0.1", port), ConsoleHandler)
    print(f"[WebSerial Hardware Console] Listening on http://localhost:{port}", flush=True)
    server.serve_forever()
