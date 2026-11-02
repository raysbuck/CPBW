#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates the High-Resolution Complete System Design Diagram for:
  In-MCU CPBW Out-of-Band (OOB) Autonomous Driving Safety Monitor
  on M5Stack ATOM Matrix v1.1 (C008-B-V11 | ESP32-PICO-D4 + Bosch BMI270)
  with 100% Full Original `H_testing` 5-Trip Dataset (7,682 Samples, 7,467 Steps, 318 CPs)
"""

import os
import subprocess
from PIL import Image, ImageChops

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #ffffff;
    font-family: 'Noto Sans CJK TC', 'Droid Sans Fallback', 'DejaVu Sans', sans-serif;
    padding: 26px 32px;
    display: inline-block;
    color: #0f172a;
  }
  .canvas {
    width: 2660px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    background: #ffffff;
  }
  /* Header */
  .header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 52%, #0369a1 100%);
    color: #ffffff;
    padding: 20px 28px;
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.18);
  }
  .header-title {
    font-size: 27px;
    font-weight: 900;
    letter-spacing: 0.4px;
  }
  .header-sub {
    font-size: 15.5px;
    color: #bae6fd;
    margin-top: 6px;
    font-weight: 600;
  }
  .header-badges {
    display: flex;
    gap: 11px;
  }
  .badge {
    background: rgba(255, 255, 255, 0.12);
    border: 1.5px solid rgba(255, 255, 255, 0.38);
    padding: 8px 14px;
    border-radius: 12px;
    text-align: center;
    min-width: 175px;
  }
  .badge-val {
    font-size: 19px;
    font-weight: 900;
    color: #fde047;
  }
  .badge-lbl {
    font-size: 12px;
    color: #e0f2fe;
    margin-top: 3px;
  }

  /* Section Containers */
  .section {
    border: 2px solid #cbd5e1;
    border-radius: 14px;
    background: #f8fafc;
    padding: 15px 18px;
  }
  .sec-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    padding-bottom: 7px;
    border-bottom: 2px solid #e2e8f0;
  }
  .sec-title {
    font-size: 19px;
    font-weight: 900;
    color: #0f172a;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .sec-pill {
    background: #1e40af;
    color: #ffffff;
    font-size: 12.5px;
    font-weight: 800;
    padding: 4px 10px;
    border-radius: 6px;
  }
  .sec-sub {
    font-size: 13.5px;
    font-weight: 700;
    color: #475569;
  }

  /* Grid Layouts */
  .grid-4 {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1fr;
    gap: 13px;
  }
  .grid-3-wide {
    display: grid;
    grid-template-columns: 1.05fr 1.40fr 0.92fr;
    gap: 14px;
  }
  .grid-5 {
    display: grid;
    grid-template-columns: 1fr 1fr 1.05fr 1fr 1.35fr;
    gap: 12px;
  }
  .grid-2-asym {
    display: grid;
    grid-template-columns: 1.18fr 1.12fr;
    gap: 16px;
  }

  /* Cards */
  .card {
    background: #ffffff;
    border: 1.5px solid #cbd5e1;
    border-radius: 11px;
    padding: 12px 15px;
    box-shadow: 0 2px 5px rgba(15, 23, 42, 0.04);
  }
  .card-blue { border-top: 5px solid #2563eb; }
  .card-teal { border-top: 5px solid #0d9488; }
  .card-amber { border-top: 5px solid #d97706; }
  .card-rose { border-top: 5px solid #e11d48; }
  .card-purple { border-top: 5px solid #7c3aed; }

  .card-title {
    font-size: 15.5px;
    font-weight: 900;
    color: #0f172a;
    margin-bottom: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .tag {
    font-size: 11px;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 5px;
  }
  .tag-blue { background: #dbeafe; color: #1e40af; }
  .tag-green { background: #d1fae5; color: #065f46; }
  .tag-amber { background: #fef3c7; color: #92400e; }
  .tag-red { background: #ffe4e6; color: #9f1239; }
  .tag-purple { background: #ede9fe; color: #5b21b6; }

  ul.spec-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 13px;
    line-height: 1.42;
    color: #334155;
  }
  ul.spec-list li {
    position: relative;
    padding-left: 13px;
  }
  ul.spec-list li::before {
    content: "▸";
    position: absolute;
    left: 0;
    color: #2563eb;
    font-weight: 900;
  }
  .mono {
    font-family: 'DejaVu Sans Mono', monospace;
    background: #f1f5f9;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 12px;
    color: #0f172a;
    font-weight: 700;
  }
  .math {
    font-family: 'DejaVu Serif', Georgia, serif;
    font-style: italic;
    font-weight: 700;
    color: #0f172a;
  }

  /* Timeline Bar for 5-Trip H_testing Loop */
  .timeline-wrap {
    margin-top: 8px;
    border: 1.5px solid #cbd5e1;
    border-radius: 10px;
    padding: 10px 12px;
    background: #f8fafc;
  }
  .timeline-bar {
    display: flex;
    width: 100%;
    height: 40px;
    border-radius: 8px;
    overflow: hidden;
    border: 1.5px solid #475569;
    font-size: 11.5px;
    font-weight: 900;
  }
  .seg-t0 {
    background: #dbeafe;
    color: #1e3a8a;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    border-right: 1.5px solid #3b82f6;
  }
  .seg-t1 {
    background: #fef3c7;
    color: #92400e;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    border-right: 1.5px solid #d97706;
  }
  .seg-t2 {
    background: #fce7f3;
    color: #9d174d;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }

  /* Engine Comparison Boxes inside Stage Cards */
  .dual-box {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 6px;
  }
  .naive-lane {
    background: #fff1f2;
    border: 1.5px solid #fda4af;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
    line-height: 1.4;
    color: #881337;
  }
  .naive-lane-title {
    font-weight: 900;
    color: #be123c;
    margin-bottom: 2px;
    display: flex;
    justify-content: space-between;
  }
  .opt-lane {
    background: #ecfdf5;
    border: 1.5px solid #6ee7b7;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
    line-height: 1.4;
    color: #064e3b;
  }
  .opt-lane-title {
    font-weight: 900;
    color: #047857;
    margin-bottom: 2px;
    display: flex;
    justify-content: space-between;
  }

  /* 5x5 Pixel Grid Visual */
  .matrix-row {
    display: flex;
    gap: 12px;
    margin-top: 8px;
    align-items: center;
  }
  .matrix-card {
    flex: 1;
    border: 1.5px solid #cbd5e1;
    border-radius: 9px;
    padding: 7px 8px;
    background: #0f172a;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 9px;
  }
  .pix-grid {
    display: grid;
    grid-template-columns: repeat(5, 9px);
    grid-template-rows: repeat(5, 9px);
    gap: 2px;
    background: #1e293b;
    padding: 3px;
    border-radius: 4px;
  }
  .px-off { background: #334155; border-radius: 2px; }
  .px-g   { background: #22c55e; box-shadow: 0 0 4px #22c55e; border-radius: 2px; }
  .px-y   { background: #facc15; box-shadow: 0 0 4px #facc15; border-radius: 2px; }
  .px-r   { background: #ef4444; box-shadow: 0 0 4px #ef4444; border-radius: 2px; }

  /* Flow Steps */
  .flow-steps {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 6px;
  }
  .flow-step {
    background: #f8fafc;
    border: 1.5px solid #94a3b8;
    border-radius: 9px;
    padding: 9px 11px;
  }
  .flow-num {
    font-size: 12.5px;
    font-weight: 900;
    color: #1d4ed8;
    margin-bottom: 3px;
  }
  .flow-desc {
    font-size: 12.2px;
    color: #334155;
    line-height: 1.38;
  }

  /* Data Table */
  table.perf-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-top: 5px;
  }
  table.perf-tbl th {
    background: #1e293b;
    color: #ffffff;
    padding: 6px 9px;
    text-align: left;
    font-weight: 800;
  }
  table.perf-tbl td {
    padding: 5.5px 9px;
    border-bottom: 1px solid #cbd5e1;
    color: #1e293b;
  }
  table.perf-tbl tr:nth-child(even) td {
    background: #f1f5f9;
  }
  table.perf-tbl tr.highlight td {
    background: #ecfdf5;
    font-weight: 800;
    color: #065f46;
  }
  table.perf-tbl tr.naive-row td {
    background: #fff1f2;
    font-weight: 800;
    color: #9f1239;
  }
</style>
</head>
<body>
<div class="canvas">

  <!-- TOP BANNER -->
  <div class="header">
    <div>
      <div class="header-title">In-MCU CPBW 自駕物理層帶外安全監測系統 — 100% 原始 5 趟 H_testing 測資與雙引擎實機完整系統架構圖</div>
      <div class="header-sub">實機硬體：M5Stack ATOM Matrix v1.1 (C008-B-V11 | ESP32-PICO-D4 @ 240 MHz, MAC: 14:08:08:54:b7:9c) ｜ 內嵌 7,682 點三軸軌跡、318 個變化點與 4 大原模型 (MLP/SVC/RF/KNN) + Theorems A–D</div>
    </div>
    <div class="header-badges">
      <div class="badge">
        <div class="badge-val">7,467 步 &amp; 318 CPs</div>
        <div class="badge-lbl">5 趟 H_testing 100% Bit-Exact 吻合</div>
      </div>
      <div class="badge">
        <div class="badge-val">5 / 5 車趟 (100%)</div>
        <div class="badge-lbl">Driver A/B/C 辨識全對 (MLP 92.5%)</div>
      </div>
      <div class="badge">
        <div class="badge-val">🟢 76.2% ↔ 🔴 23.8%</div>
        <div class="badge-lbl">20 Hz 實機紅綠燈 (CP 步比例 4.26%)</div>
      </div>
      <div class="badge">
        <div class="badge-val">32.8 KB SRAM</div>
        <div class="badge-lbl">RAM 僅佔 10.0% | Flash 52.6%</div>
      </div>
    </div>
  </div>

  <!-- LAYER 1: OFFLINE MATLAB/PYTHON MODEL EXTRACTION & FLASH .RODATA MEMORY LAYOUT -->
  <div class="section">
    <div class="sec-header">
      <div class="sec-title">
        <span class="sec-pill">LAYER 1</span>
        離線 MATLAB / Python 原模型與 100% 原始 H_testing 測資提取（Zero-SRAM Flash <span class="mono" style="font-size:16px;">.rodata</span> Layout）
      </div>
      <div class="sec-sub">將 <span class="mono">H_44_50.pkl</span> 與 <span class="mono">DI_Online/data/H_testing</span> 全部 5 趟真實軌跡編入 4 MB SPI Flash DROM (<span class="mono">0x3F400000</span>)，實現 0 Bytes <span class="mono">malloc()</span></div>
    </div>
    <div class="grid-4">
      <div class="card card-blue">
        <div class="card-title">
          <span>1A. 100% 原始 5 趟 H_testing 測資 (<span class="mono">cpbw_full_h_testing.h</span>)</span>
          <span class="tag tag-blue">~210 KB Flash</span>
        </div>
        <ul class="spec-list">
          <li><strong>完整 5 趟真實行車三軸軌跡</strong>：<span class="mono">FULL_H_RAW[7682][3]</span> 與正規化 <span class="mono">FULL_H_NORM[7682][3]</span>：
            <br>• <strong>Driver A (<span class="mono">0</span>)</strong>：<span class="mono">A_H_trip_9</span> (1,165點/40 CPs)、<span class="mono">trip_10</span> (1,249點/46 CPs)、<span class="mono">trip_11</span> (1,910點/71 CPs)
            <br>• <strong>Driver B (<span class="mono">1</span>)</strong>：<span class="mono">B_H_trip_2</span> (1,479點/64 CPs) ｜ <strong>Driver C (<span class="mono">2</span>)</strong>：<span class="mono">C_H_trip_1</span> (1,879點/97 CPs)</li>
          <li><strong>MATLAB 黃金分數基準</strong>：<span class="mono">FULL_H_MATLAB_SCORE[7682]</span>，門檻 <span class="mono">CPBW_CPTH = 0.08499358</span>。</li>
          <li><strong>即時視窗切片</strong>：於全部 <strong>318 個變化點</strong>直接從連續軌跡切出 <span class="mono">&amp;raw_trip[i - 22]</span> (<span class="mono">tw=44</span>)。</li>
        </ul>
      </div>

      <div class="card card-rose">
        <div class="card-title">
          <span>1B. Python <span class="mono">H_44_50.pkl</span> 四大原模型無損嵌入</span>
          <span class="tag tag-red">~520 KB Flash</span>
        </div>
        <ul class="spec-list">
          <li><strong>[原模型 1] MLP (<span class="mono">50➔100➔100➔100➔3</span>)</strong>：完整保留 25,300 個 IEEE-754 FP32 權重 <span class="mono">MLP_W1..W4</span> 與 <span class="mono">MLP_B1..B4</span>（約 101 KB）。</li>
          <li><strong>[原模型 2] RBF-SVC (<span class="mono">481×50</span> 支持向量)</strong>：利用 BoW 計數 ∈ [0, 44] 整數特性，以 <span class="mono">uint8_t SVC_SV_U8[481][50]</span> <strong>100% 無損壓縮 4 倍</strong>（24 KB）＋ FP32 <span class="mono">SVC_DUAL_COEF[2][481]</span>。</li>
          <li><strong>[原模型 3] Random Forest</strong>：將 Python 指標樹扁平化為 <span class="mono">8-Byte RF_Node</span> 結構陣列 <span class="mono">RF_NODES[]</span>（含左右子樹索引、特徵與整數門檻）。</li>
          <li><strong>[原模型 4] KNN (<span class="mono">1578×50</span>)</strong>：無損 <span class="mono">uint8_t KNN_X_U8[1578][50]</span> 與標籤 <span class="mono">KNN_Y[1578]</span>（<span class="math">K</span>=5 歐氏距離加權投票）。</li>
        </ul>
      </div>

      <div class="card card-teal">
        <div class="card-title">
          <span>1C. 算子坍縮模型權重 (<span class="mono">ads_1000hr_weights.h</span>)</span>
          <span class="tag tag-green">僅 6.90 KB Flash</span>
        </div>
        <ul class="spec-list">
          <li><strong>[Theorem A] 譜展開低秩 SVC (<span class="math">r</span>=12)</strong>：將 481 個支持向量坍縮為 12 維譜特徵投影 <span class="mono">SPECTRAL_SVC_U_F32[50][12]</span>（1.32 KB）。</li>
          <li><strong>[Theorem B] 單純形格點 ANOVA LUT</strong>：將整座隨機森林預先求值為 <span class="mono">int8_t TREE_LUT_I8[50][91]</span> 直接查表（1.57 KB，零分支）。</li>
          <li><strong>[Theorem C] Marchenko-Pastur 低秩 QDA</strong>：正則化馬氏距離低秩投影核（1.32 KB）。</li>
          <li><strong>[Theorem D] 零乘法移位差分 Δ-MLP</strong>：第一層 <span class="mono">int16_t DELTA_W1_I16[50][24]</span> 配合後段 <span class="mono">int8_t</span> 權重（2.69 KB）。</li>
        </ul>
      </div>

      <div class="card card-purple">
        <div class="card-title">
          <span>1D. ESP32-PICO-D4 實機記憶體配置表</span>
          <span class="tag tag-purple">SRAM 僅用 10.0%</span>
        </div>
        <ul class="spec-list">
          <li><strong>Flash 總使用量</strong>：<span class="mono">1,655,299 / 3,145,728 Bytes (52.6%)</span>（採用 <span class="mono">huge_app.csv</span> 3 MB 單一應用程式分區，內含完整 7,682 點測資與四大模型）。</li>
          <li><strong>SRAM 靜態配置 (<span class="mono">.data + .bss</span>)</strong>：僅佔 <span class="mono">32,840 / 327,680 Bytes (10.0%)</span>，開機後可用 Free Heap 高達 <span class="mono">254,376 Bytes</span>。</li>
          <li><strong>特殊 eFuse SPI Flash 腳位綁定</strong>：此批 v1.1 內封 Flash 腳位為 <span class="mono">CLK:6, Q:17, D:8, HD:11, CS:16</span>（燒錄時需帶 <span class="mono">--spi-connection 6,17,8,11,16</span>）。</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- LAYER 2: INFINITE 5-TRIP H_TESTING LOOP & INPUT MULTIPLEXER -->
  <div class="section">
    <div class="sec-header">
      <div class="sec-title">
        <span class="sec-pill">LAYER 2</span>
        實機三軸輸入多工器與 5 趟 H_testing (7,467 步 / 318 CPs) 無限迴圈狀態機（<span class="mono" style="font-size:16px;">cpbw_atom_run_matlab_sim_step()</span>）
      </div>
      <div class="sec-sub">預設以 20 Hz (Δ<i>t</i> = 50 ms) 依序走訪 5 趟完整真實行車軌跡，完全比照 <span class="mono">online.ipynb</span> 於變化點即時切片推論駕駛身分 (Driver A/B/C)</div>
    </div>
    <div class="grid-3-wide">
      <div class="card card-blue">
        <div class="card-title">
          <span>2A. 三軸資料源雙模式與即時視窗切片器</span>
          <span class="tag tag-blue">20 Hz (50 ms / step)</span>
        </div>
        <ul class="spec-list">
          <li><strong>模式 1（預設）：H_testing 5 趟完整測資無限循環 (<span class="mono">g_atom_sim_matlab = 1</span>)</strong>：
            <br>• 每趟走訪有效步號 <span class="mono">i = 22 .. len - 22</span>（5 趟共 <strong>7,467 步</strong>，可由指令 <span class="mono">TRIP 0..4</span> 跳轉）。
            <br>• 每趟起點 (<span class="mono">i == 22</span>) 自動初始化對稱核矩陣與 <span class="mono">O(1) Ring-BoW</span> 前 43 點視窗 (<span class="mono">raw_trip[0..42]</span>)。
            <br>• 當 <span class="math">S<sub>t</sub></span> ≥ <span class="mono">0.08499358</span> 觸發變化點（共 <strong>318 個 CPs</strong>）時，直接切出 <span class="mono">&amp;raw_trip[i - 22]</span> (<span class="mono">tw=44</span>) 送入 BoW 與 4 大原模型推論駕駛類別 (<span class="mono">0:A, 1:B, 2:C</span>)！</li>
          <li><strong>模式 0（選用）：實機 Bosch BMI270 50 Hz 即時採樣</strong>（內部 I2C1 <span class="mono">G25/G21, 0x68</span>）。</li>
        </ul>
      </div>

      <div class="card card-amber">
        <div class="card-title">
          <span>2B. H_testing 5 趟完整軌跡時間軸、紅燈比例與實機駕駛辨識準確率</span>
          <span class="tag tag-amber">CP 步數 4.26% | 視覺紅燈 23.84%</span>
        </div>
        <div style="font-size:12.5px; color:#334155; line-height:1.4;">
          實機連續走訪 5 趟車程共 <strong>7,467 步</strong>，觸發 <strong>318 個變化點 (4.26%)</strong>；每次觸發紅燈維持閃爍 <span class="mono">320 ms</span>（肉眼紅燈佔比 <strong>23.84%</strong>）：
        </div>
        <div class="timeline-wrap">
          <div class="timeline-bar">
            <div class="seg-t0" style="width:15.0%;">A_H_trip_9 (GT=0)<br>1,122步 | 40 CPs (3.6%)</div>
            <div class="seg-t0" style="width:16.2%;">A_H_trip_10 (GT=0)<br>1,206步 | 46 CPs (3.8%)</div>
            <div class="seg-t0" style="width:25.0%;">A_H_trip_11 (GT=0)<br>1,867步 | 71 CPs (3.8%)</div>
            <div class="seg-t1" style="width:19.2%;">B_H_trip_2 (GT=1)<br>1,436步 | 64 CPs (4.5%)</div>
            <div class="seg-t2" style="width:24.6%;">C_H_trip_1 (GT=2)<br>1,836步 | 97 CPs (5.3%)</div>
          </div>
          <ul class="spec-list" style="margin-top:8px; font-size:12.3px;">
            <li><strong>Driver A (<span class="mono">GT=0</span>, 前 3 趟共 157 CPs)</strong>：實機 <span class="mono">MLP</span> 與 <span class="mono">SVC</span> 皆 <strong>157/157 (100%)</strong> 判為 <span class="mono">0</span>；<span class="mono">RF</span> 154/157 (98.1%) ➔ <strong>✅ 辨識為 Driver A (0)</strong>。</li>
            <li><strong>Driver B (<span class="mono">GT=1</span>, <span class="mono">B_H_trip_2</span> 64 CPs)</strong>：實機 <span class="mono">MLP</span> 48/64 (75.0%)、<span class="mono">RF</span> 45/64 (70.3%)、<span class="mono">KNN</span> 35/64 判為 <span class="mono">1</span> ➔ <strong>✅ 多數決辨識為 Driver B (1)</strong>。</li>
            <li><strong>Driver C (<span class="mono">GT=2</span>, <span class="mono">C_H_trip_1</span> 97 CPs)</strong>：實機 <span class="mono">MLP</span> 與 <span class="mono">SVC</span> 皆 <strong>89/97 (91.8%)</strong>、<span class="mono">RF</span> 74/97 判為 <span class="mono">2</span> ➔ <strong>✅ 多數決辨識為 Driver C (2)</strong>。</li>
          </ul>
        </div>
      </div>

      <div class="card card-rose">
        <div class="card-title">
          <span>2C. 正面 5×5 WS2812C 點陣實機視覺狀態</span>
          <span class="tag tag-red">GPIO27 (亮度 ≤ 18)</span>
        </div>
        <div style="font-size:12.3px; color:#334155;">硬體保護亮度鎖定 <span class="mono">ATOM_SAFE_BRIGHT = 18</span>，即時狀態點陣圖案：</div>
        <div class="matrix-row">
          <div class="matrix-card">
            <div class="pix-grid">
              <div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-off"></div><div class="px-g"></div><div class="px-off"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-g"></div><div class="px-g"></div><div class="px-g"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-off"></div><div class="px-g"></div><div class="px-off"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div>
            </div>
            <div>
              <div style="font-size:12.5px; font-weight:900; color:#4ade80;">🟢 NORMAL (+)</div>
              <div style="font-size:11px; color:#cbd5e1;">S_t &lt; 0.08499<br>平穩步 (95.74%)</div>
            </div>
          </div>
          <div class="matrix-card">
            <div class="pix-grid">
              <div class="px-r"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-r"></div>
              <div class="px-off"></div><div class="px-r"></div><div class="px-off"></div><div class="px-r"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-off"></div><div class="px-r"></div><div class="px-off"></div><div class="px-off"></div>
              <div class="px-off"></div><div class="px-r"></div><div class="px-off"></div><div class="px-r"></div><div class="px-off"></div>
              <div class="px-r"></div><div class="px-off"></div><div class="px-off"></div><div class="px-off"></div><div class="px-r"></div>
            </div>
            <div>
              <div style="font-size:12.5px; font-weight:900; color:#f87171;">🔴 CP EVENT (X)</div>
              <div style="font-size:11px; color:#cbd5e1;">S_t ≥ 0.08499<br>318 CPs (Hold 320ms)</div>
            </div>
          </div>
        </div>
        <ul class="spec-list" style="margin-top:8px; font-size:12.2px;">
          <li><strong>面板實體按鍵 (<span class="mono">GPIO39</span>)</strong>：單擊切換 <span class="mono">NAIVE / OPT / DUAL</span>；雙擊重跑 <span class="mono">BENCH</span>；長按 1 秒執行 BMI270 姿態校準。</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- LAYER 3: DUAL-ENGINE IN-MCU INFERENCE PIPELINE -->
  <div class="section">
    <div class="sec-header">
      <div class="sec-title">
        <span class="sec-pill">LAYER 3</span>
        In-MCU 同機雙軌推論管線：MATLAB 原模型 vs. 算子坍縮引擎（Dual-Track Inference Pipeline — <span class="mono" style="font-size:16px;">cpbw_atom_v11_engine.h</span>）
      </div>
      <div class="sec-sub">在 <span class="mono">DUAL</span> 模式下，每一拍同時執行「紅框：MATLAB/Python 原模型 (Naive)」與「綠框：算子坍縮模型 (Theorems A–D)」，實機同步計時比對</div>
    </div>
    <div class="grid-5">
      <!-- Stage 1 -->
      <div class="card card-blue">
        <div class="card-title">
          <span>Stage 1: 視窗核矩陣建構</span>
          <span class="tag tag-blue">10×3 滑動視窗</span>
        </div>
        <div style="font-size:12px; color:#475569;">雙視窗 <span class="math">Y</span><sub>ref</sub>, <span class="math">Y</span><sub>test</sub> ∈ ℝ<sup>10×3</sup>，中心化投影 <span class="math">Q = I</span> − (1/10)<b>11</b><sup>T</sup></div>
        <div class="dual-box">
          <div class="naive-lane">
            <div class="naive-lane-title"><span>[原模型] 全矩陣 + 500× expf()</span><span>O(m²)</span></div>
            每步重算 500 個成對三軸歐氏距離平方，並呼叫 500 次標準單精度指數函數 <span class="mono">expf(-d² / 2σ²)</span> 建構高斯核矩陣。
          </div>
          <div class="opt-lane">
            <div class="opt-lane-title"><span>★ [最佳化] 增量對稱 + Horner</span><span>0 expf</span></div>
            • 利用滑動視窗 Toeplitz 區塊對稱性，每步僅算 <strong>19 個新距離</strong><br>
            • 以 <strong>4 階 Horner 多項式倒數核</strong> (1+<i>u</i>+<i>u</i>²/2+<i>u</i>³/6+<i>u</i>⁴/24)⁻¹ 取代 <span class="mono">expf()</span>。
          </div>
        </div>
      </div>

      <!-- Stage 2 -->
      <div class="card card-teal">
        <div class="card-title">
          <span>Stage 2: 變異點線性求解 (CPD)</span>
          <span class="tag tag-green">實機 93.44x 加速</span>
        </div>
        <div style="font-size:12px; color:#475569;">求解 (<span class="math">Q K</span><sub>ref</sub> <span class="math">Q</span> + λ<span class="math">I</span><sub>10</sub>) <b>α</b> = <span class="math">Q K</span><sub>test</sub>，計算統計量 <span class="math">S<sub>t</sub></span></div>
        <div class="dual-box">
          <div class="naive-lane">
            <div class="naive-lane-title"><span>[原模型] Cholesky 分解</span><span>1,028,741 cyc</span></div>
            執行完整 10×10 <span class="math">L L</span><sup>T</sup> Cholesky 分解（含 10 次 <span class="mono">sqrtf()</span> 與除法）及前後向代換。<br>
            • 實機耗時：<strong>4,286.42 μs (4.29 ms)</strong><br>
            • 準確度：<strong>7,467 / 7,467 步 100% 命中 MATLAB</strong>
          </div>
          <div class="opt-lane">
            <div class="opt-lane-title"><span>★ [最佳化] 無開根號對稱 LDLᵀ</span><span>11,010 cyc</span></div>
            透過無開根號 <span class="math">L D L</span><sup>T</sup> 分解與對角倒數快取直接求解。<br>
            • 實機耗時：<strong>45.88 μs (快 93.44 倍！)</strong><br>
            • 準確度：<strong>7,467 / 7,467 步 100% 命中 (max_err=4e-7)</strong>
          </div>
        </div>
      </div>

      <!-- Stage 3 -->
      <div class="card card-amber">
        <div class="card-title">
          <span>Stage 3: 詞袋量化 (BoW K=50)</span>
          <span class="tag tag-amber">實機 172.08x 加速</span>
        </div>
        <div style="font-size:12px; color:#475569;">將即時切片三軸視窗 <span class="mono">&amp;raw_trip[i-22]</span> (<span class="math">T<sub>w</sub></span>=44) 轉為 <b>h</b> ∈ ℕ<sup>50</sup></div>
        <div class="dual-box">
          <div class="naive-lane">
            <div class="naive-lane-title"><span>[原模型] 44 點批次重算</span><span>209,593 cyc</span></div>
            <span class="mono">bow_naive_batch_mod()</span>：對 <span class="mono">&amp;raw_trip[i-22]</span> 全部 44 點重新計算與 50 個質心的歐氏距離 (2,200 次)。<br>
            • 實機耗時：<strong>873.30 μs</strong> (318/318 Bit-Exact)
          </div>
          <div class="opt-lane">
            <div class="opt-lane-title"><span>★ [最佳化] O(1) 環狀佇列差分</span><span>1,218 cyc</span></div>
            <span class="mono">mod4_3_ring_diff_update()</span>：每步僅量化最新進入點 <span class="mono">raw_trip[i+21]</span>，執行 <span class="mono">h[w_new]++ ; h[w_old]--</span>。<br>
            • 實機耗時：<strong>5.08 μs (318/318 100% Bit-Exact！)</strong>
          </div>
        </div>
      </div>

      <!-- Stage 4 -->
      <div class="card card-rose">
        <div class="card-title">
          <span>Stage 4A: Python 四大原模型推論</span>
          <span class="tag tag-red">318 CPs 實機推論</span>
        </div>
        <div style="font-size:12px; color:#475569;">當 <span class="math">S<sub>t</sub></span> ≥ <span class="mono">0.084994</span> 時，實機同時執行 4 個未壓縮原模型：</div>
        <div class="dual-box">
          <div class="naive-lane" style="padding:8px 9px;">
            • <strong>[1] 原模型 MLP (<span class="mono">naive_mlp_fp32_infer</span>)</strong>：<br>
            &nbsp;&nbsp;4 層 FP32 矩陣乘法 ➔ <strong>218,327 cyc (909.70 μs)</strong> | <strong>294/318 (92.5%)</strong><br>
            • <strong>[2] 原模型 SVC (<span class="mono">naive_svc_fp32_expf_infer</span>)</strong>：<br>
            &nbsp;&nbsp;481 個 SV × <span class="mono">expf()</span> ➔ <strong>4,251,771 cyc (17,715.71 μs)</strong> | <strong>266/318 (83.6%)</strong><br>
            • <strong>[3] 原模型 RF (<span class="mono">naive_rf_30tree_infer</span>)</strong>：<br>
            &nbsp;&nbsp;決策樹節點走訪 ➔ <strong>17,891 cyc (74.55 μs)</strong> | <strong>273/318 (85.8%)</strong><br>
            • <strong>[4] 原模型 KNN (<span class="mono">naive_knn_481_infer</span>)</strong>：<br>
            &nbsp;&nbsp;訓練集 L2 距離排序 ➔ <strong>6,785,436 cyc (28,272.65 μs)</strong> | <strong>259/318 (81.4%)</strong>
          </div>
        </div>
      </div>

      <!-- Stage 5 -->
      <div class="card card-purple">
        <div class="card-title">
          <span>Stage 4B: 算子坍縮分類器 (Theorems A–D)</span>
          <span class="tag tag-purple">最高 3,187x 加速</span>
        </div>
        <div style="font-size:12px; color:#475569;">消除非線性核與矩陣乘法，常駐 L1 Cache (總重僅 6.90 KB)：</div>
        <div class="dual-box">
          <div class="opt-lane" style="padding:8px 9px;">
            • <strong>[Thm A] 對偶轉原始譜展開 SVC (<span class="math">r</span>=12)</strong>：<br>
            &nbsp;&nbsp;<strong>40,664 cyc (169.43 μs)</strong> ｜ 較原模型 SVC <strong>快 104.5 倍</strong> ｜ 準確率 <strong>96.23%</strong><br>
            • <strong>[Thm B] 單純形格點 ANOVA Tree LUT (Int8)</strong>：<br>
            &nbsp;&nbsp;<strong>1,334 cyc (5.56 μs)</strong> ｜ 較原模型 SVC <strong>快 3,187.5 倍</strong> ｜ 準確率 <strong>97.17%</strong><br>
            • <strong>[Thm C] Marchenko-Pastur 低秩 QDA (<span class="math">r</span>=12)</strong>：<br>
            &nbsp;&nbsp;<strong>41,949 cyc (174.79 μs)</strong> ｜ 較原模型 KNN <strong>快 161.8 倍</strong> ｜ 準確率 <strong>94.34%</strong><br>
            • <strong>[Thm D] 零乘法移位差分 Δ-MLP (Step + Tail)</strong>：<br>
            &nbsp;&nbsp;<strong>3,371 cyc (14.04 μs)</strong> ｜ 較原模型 MLP <strong>快 64.8 倍</strong> ｜ 90 步誤差 <strong>0 bits</strong>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- LAYER 4: REMOTE CLOUDTOP <-> MAC RFC2217 BRIDGE & REAL SILICON BENCHMARK TABLE -->
  <div class="section">
    <div class="sec-header">
      <div class="sec-title">
        <span class="sec-pill">LAYER 4</span>
        跨機端到端燒錄與即時監控鏈路（Cloudtop ⇄ SSH Reverse Tunnel ⇄ Mac USB-Serial ⇄ ATOM Matrix v1.1）與實機量測總表
      </div>
      <div class="sec-sub">透過 RFC2217 序列埠重導向技術，直接由 Cloudtop 編譯、燒錄並連續擷取 319,800+ 步實機推論遙測 (<span class="mono">matlab_loop_live_output.log</span>)</div>
    </div>
    <div class="grid-2-asym">
      <div>
        <div style="font-size:15px; font-weight:900; color:#0f172a; margin-bottom:5px;">
          ▸ 跨機端到端通訊與帶外告警架構（Cloudtop ➔ Mac ➔ ESP32-PICO-D4）
        </div>
        <div class="flow-steps">
          <div class="flow-step">
            <div class="flow-num">1. Cloudtop 編譯與控制</div>
            <div class="flow-desc">
              PlatformIO 編譯 <span class="mono">firmware.bin</span>；透過 <span class="mono">esptool</span> 與 <span class="mono">host_test_atom_v11.py</span> 連線至本機 <span class="mono">rfc2217://localhost:7000</span>。
            </div>
          </div>
          <div class="flow-step">
            <div class="flow-num">2. SSH 反向隧道 (:7000)</div>
            <div class="flow-desc">
              透過 <span class="mono">ssh -N -R 7000:localhost:7000</span> 將 Cloudtop 的 TCP 7000 埠映射至桌機 Mac 的本地 7000 埠。
            </div>
          </div>
          <div class="flow-step">
            <div class="flow-num">3. Mac RFC2217 橋接服務</div>
            <div class="flow-desc">
              Mac 執行 <span class="mono">esp_rfc2217_server.py -p 7000 /dev/cu.usbserial-*</span>，將 TCP 轉為實體 USB UART 控制流。
            </div>
          </div>
          <div class="flow-step">
            <div class="flow-num">4. 實機 LED + BLE + JSON</div>
            <div class="flow-desc">
              實機獨立循環推論：正面 <span class="mono">5×5 LED</span> 交替亮綠/紅燈、打包 <span class="mono">BLE 5.0 CRC24 PDU</span>（14.7 μs），並輸出 <span class="mono">@LIVE:</span>。
            </div>
          </div>
        </div>
        <div style="margin-top:9px; background:#0f172a; color:#e2e8f0; padding:10px 14px; border-radius:8px; font-family:'DejaVu Sans Mono',monospace; font-size:11.6px; line-height:1.45;">
          <span style="color:#fde047; font-weight:800;"># 實機 5 趟完整 H_testing 連續運行 319,800+ 步真實輸出節錄 (matlab_loop_live_output.log)：</span><br>
          <span style="color:#fca5a5;">Step   41 [A_H_trip_9  i=  62] | a=(-0.031,+0.063,+0.902)g | S=+0.08536 | Naive=33275.4us Opt=2272.4us | MLP=0 SVC=0 RF=0 KNN=0 | 🔴 RED (X) 🚨 CP #  1 (GT=0)</span><br>
          <span style="color:#fca5a5;">Step 1136 [A_H_trip_10 i=  35] | a=(+0.109,-0.020,+0.897)g | S=+0.09339 | Naive=33052.9us Opt=1909.9us | MLP=0 SVC=0 RF=0 KNN=0 | 🔴 RED (X) 🚨 CP # 40 (GT=0)</span><br>
          <span style="color:#fca5a5;">Step 2371 [A_H_trip_11 i=  64] | a=(+0.094,+0.021,+0.800)g | S=+0.08639 | Naive=32966.4us Opt=2364.6us | MLP=0 SVC=0 RF=0 KNN=0 | 🔴 RED (X) 🚨 CP # 86 (GT=0)</span><br>
          <span style="color:#fcd34d;">Step 4330 [B_H_trip_2  i= 156] | a=(+0.060,+0.165,+0.917)g | S=+0.09286 | Naive=33422.6us Opt=1912.1us | MLP=1 SVC=0 RF=1 KNN=1 | 🔴 RED (X) 🚨 CP #157 (GT=1)</span><br>
          <span style="color:#f472b6;">Step 5701 [C_H_trip_1  i=  91] | a=(+0.057,+0.036,+0.894)g | S=+0.08815 | Naive=32781.9us Opt=2219.3us | MLP=2 SVC=2 RF=2 KNN=2 | 🔴 RED (X) 🚨 CP #221 (GT=2)</span>
        </div>
      </div>

      <div>
        <div style="font-size:15px; font-weight:900; color:#0f172a; margin-bottom:5px;">
          ▸ 實機雙引擎效能與 5 趟完整測資準確率總表（ESP32-PICO-D4 @ 240 MHz 實測）
        </div>
        <table class="perf-tbl">
          <tr>
            <th>推論階段 / 算子模組</th>
            <th>MATLAB / Python 原模型 (實機)</th>
            <th>★ 算子坍縮最佳化版 (實機)</th>
            <th>實機加速比</th>
            <th>H_testing 完整 5 趟驗證結果</th>
          </tr>
          <tr>
            <td><strong>Stage 1–2: CPD 變異點偵測</strong></td>
            <td>1,028,741.3 cyc (4,286.42 μs)</td>
            <td><strong>11,010.0 cyc (45.88 μs)</strong></td>
            <td><strong>93.44x</strong></td>
            <td><strong>7,467/7,467 (100% 命中)</strong> | max_err = 4.02e-7</td>
          </tr>
          <tr>
            <td><strong>Stage 3: BoW 50-Bin 量化</strong></td>
            <td>209,593.0 cyc (873.30 μs)</td>
            <td><strong>1,218.0 cyc (5.08 μs)</strong></td>
            <td><strong>172.08x</strong></td>
            <td><strong>318/318 Bit-Exact (0 誤差)</strong></td>
          </tr>
          <tr class="naive-row">
            <td><strong>Stage 4: 原模型分類器 (4 組全跑)</strong></td>
            <td>MLP: 910μs | SVC: 17,716μs | KNN: 28,273μs</td>
            <td>— (見下方 Theorems A–D)</td>
            <td>1.00x (基準)</td>
            <td><strong>5 趟車程駕駛辨識 5/5 (100%) 全數正確</strong></td>
          </tr>
          <tr class="highlight">
            <td><strong>Stage 4: [Thm B] 單純形格點 LUT</strong></td>
            <td>4,251,770.6 cyc (原模型 RBF-SVC)</td>
            <td><strong>1,333.9 cyc (5.56 μs)</strong></td>
            <td><strong>3,187.47x</strong></td>
            <td><strong>97.17% (309/318)</strong> | 僅佔 1.57 KB Flash</td>
          </tr>
          <tr class="highlight">
            <td><strong>Stage 4: [Thm D] 零乘法 Δ-MLP</strong></td>
            <td>218,327.0 cyc (原模型 FP32 MLP)</td>
            <td><strong>3,370.5 cyc (14.04 μs)</strong></td>
            <td><strong>64.78x</strong></td>
            <td><strong>90 步遞迴與完整矩陣乘法誤差 = 0 bits</strong></td>
          </tr>
          <tr>
            <td><strong>端到端單步總計 (CPD+BoW+Cls+BLE)</strong></td>
            <td>5,490,104.9 cyc (22,875.44 μs)</td>
            <td><strong>17,084.2 cyc (71.18 μs)</strong></td>
            <td><strong>321.36x</strong></td>
            <td>50 Hz CPU 負載由 <strong>114.4% (超載) 降至 0.356%</strong></td>
          </tr>
        </table>
      </div>
    </div>
  </div>

</div>
</body>
</html>
"""

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    scratch_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../docs"))
    artifact_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../docs"))
    os.makedirs(scratch_dir, exist_ok=True)

    html_path = os.path.join(scratch_dir, "atom_complete_system_diagram.html")
    raw_png = os.path.join(scratch_dir, "atom_complete_raw.png")
    out_suite_png = os.path.join(here, "atom_v11_system_design_diagram.png")
    out_artifact_png = os.path.join(artifact_dir, "atom_v11_system_design_diagram.png")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--screenshot={raw_png}",
        "--window-size=2740,1880",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)

    im = Image.open(raw_png)
    bg = Image.new(im.mode, im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        pad = 16
        bbox = (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(im.width, bbox[2] + pad),
            min(im.height, bbox[3] + pad),
        )
        cropped = im.crop(bbox)
        cropped.save(out_suite_png, "PNG")
        cropped.save(out_artifact_png, "PNG")
        print(f"[OK] Saved system design diagram: {out_suite_png} ({cropped.size})")
    else:
        im.save(out_suite_png, "PNG")
        im.save(out_artifact_png, "PNG")
        print(f"[OK] Saved uncropped diagram: {out_suite_png} ({im.size})")


if __name__ == "__main__":
    main()
