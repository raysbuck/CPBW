#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates the High-Resolution 4-Stage Algorithm & Hardware Resource Diagram:
  `atom_v11_algorithm_flowchart.png`
Includes:
  - Stage 1: 5-Trip `H_testing` (7,682x3) Stream & Dual Sliding Windows + Flash/SRAM Hardware Resource
  - Stage 2: Kernel CPD (Naive 500x expf + Cholesky vs. Track B Symmetric LDLT + Horner) + Hardware Resource
  - Stage 3: Bag-of-Words K=50, Tw=44 (Naive Batch 44x50 vs. O(1) Ring-Buffer Diff) + Hardware Resource
  - Stage 4: 4 Original Classifiers (MLP/SVC/RF/KNN) vs. Theorems A-D + Driver A/B/C Identification + Hardware Resource
"""

import os
import subprocess
from PIL import Image, ImageChops

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 2660px;
    background: #F8FAFC;
    font-family: "Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans", sans-serif;
    color: #0F172A;
    padding: 24px 32px;
    display: inline-block;
  }
  .header {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0F766E 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 18px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.14);
  }
  .header h1 {
    font-size: 27px;
    font-weight: 900;
    letter-spacing: 0.4px;
  }
  .header p {
    font-size: 15px;
    color: #BAE6FD;
    margin-top: 5px;
    font-weight: 600;
  }
  .badges {
    display: flex;
    gap: 12px;
  }
  .badge {
    background: rgba(255,255,255,0.14);
    border: 1.5px solid rgba(255,255,255,0.34);
    padding: 8px 14px;
    border-radius: 10px;
    text-align: center;
    min-width: 170px;
  }
  .badge .v { font-size: 18.5px; font-weight: 900; color: #FDE047; }
  .badge .l { font-size: 11.5px; color: #E2E8F0; margin-top: 2px; }

  .pipeline-grid {
    display: grid;
    grid-template-columns: 1.02fr 40px 1.15fr 40px 1.12fr 40px 1.35fr;
    align-items: stretch;
  }

  .stage-col {
    background: #FFFFFF;
    border: 2px solid #CBD5E1;
    border-radius: 14px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 11px;
    box-shadow: 0 4px 12px rgba(15,23,42,0.05);
  }

  .s1 { border-top: 7px solid #2563EB; }
  .s2 { border-top: 7px solid #0284C7; }
  .s3 { border-top: 7px solid #7C3AED; }
  .s4 { border-top: 7px solid #059669; }

  .stage-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 8px;
    border-bottom: 2px solid #F1F5F9;
  }
  .stage-header .st-title {
    font-size: 18.5px;
    font-weight: 900;
    color: #0F172A;
  }
  .stage-header .st-tag {
    font-size: 12px;
    font-weight: 800;
    padding: 4px 10px;
    border-radius: 999px;
    color: #FFFFFF;
  }
  .tag-blue { background: #2563EB; }
  .tag-cyan { background: #0284C7; }
  .tag-purple { background: #7C3AED; }
  .tag-green { background: #059669; }

  .box {
    border-radius: 10px;
    padding: 11px 13px;
    font-size: 13.5px;
    line-height: 1.48;
  }
  .box-io {
    background: #F8FAFC;
    border: 1.5px solid #94A3B8;
  }
  .box-orig {
    background: #FFF1F2;
    border: 1.5px solid #FDA4AF;
  }
  .box-fast {
    background: #ECFDF5;
    border: 1.5px solid #34D399;
  }
  .box-hw {
    background: #F5F3FF;
    border: 1.5px solid #C4B5FD;
  }

  .box-title {
    font-size: 14.5px;
    font-weight: 900;
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .box-orig .box-title { color: #BE123C; }
  .box-fast .box-title { color: #047857; }
  .box-io .box-title { color: #0F172A; }
  .box-hw .box-title { color: #5B21B6; }

  .math {
    font-family: "DejaVu Serif", Georgia, serif;
    background: rgba(255,255,255,0.95);
    border: 1.5px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 10px;
    margin: 5px 0;
    font-size: 13.8px;
    font-weight: 700;
    color: #0F172A;
    text-align: center;
  }
  .code {
    font-family: "DejaVu Sans Mono", monospace;
    background: #0F172A;
    color: #38BDF8;
    border-radius: 6px;
    padding: 6px 10px;
    margin: 5px 0;
    font-size: 12px;
    line-height: 1.42;
  }
  .metric-bar {
    margin-top: auto;
    background: #0F172A;
    color: #FFFFFF;
    border-radius: 10px;
    padding: 11px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
  }
  .metric-bar .sp {
    font-size: 15.5px;
    font-weight: 900;
    color: #34D399;
  }

  .arrow-col {
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    gap: 10px;
    color: #475569;
    font-weight: 900;
    font-size: 28px;
  }
  .arrow-label {
    writing-mode: vertical-rl;
    text-orientation: mixed;
    font-size: 12.5px;
    font-weight: 800;
    color: #1E40AF;
    background: #DBEAFE;
    padding: 8px 4px;
    border-radius: 6px;
    border: 1px solid #93C5FD;
  }
  ul { padding-left: 17px; }
  li { margin-bottom: 3.5px; }
  code {
    background: rgba(15,23,42,0.08);
    padding: 1px 5px;
    border-radius: 4px;
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
  }
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>In-MCU CPBW 四階段演算法數學推導、雙軌算子與硬體資源配置圖 (Algorithm &amp; Hardware Resource Map)</h1>
    <p>ESP32-PICO-D4 @ 240 MHz ｜ Track A: MATLAB/Python 原模型 (Naive) vs. Track B: 算子坍縮引擎 (Theorems A–D) ｜ 100% 原始 5 趟 H_testing (7,682 點 / 318 CPs)</p>
  </div>
  <div class="badges">
    <div class="badge"><div class="v">Flash: 52.6%</div><div class="l">1.65 MB / 3.14 MB (.rodata)</div></div>
    <div class="badge"><div class="v">SRAM: 10.0%</div><div class="l">32.8 KB / 320 KB (0 malloc)</div></div>
    <div class="badge"><div class="v">4.26% CP Rate</div><div class="l">318 CPs / 7,467 Steps (20Hz)</div></div>
    <div class="badge"><div class="v">321.4× Speedup</div><div class="l">22.88 ms ➔ 71.2 µs on MCU</div></div>
  </div>
</div>

<div class="pipeline-grid">

  <!-- STAGE 1 -->
  <div class="stage-col s1">
    <div class="stage-header">
      <div class="st-title">Stage 1: 三軸串流與雙滑動視窗</div>
      <div class="st-tag tag-blue">Input &amp; Windows</div>
    </div>

    <div class="box box-io">
      <div class="box-title"><span>1. 實機三軸資料源 (5 趟 H_testing / BMI270)</span><span>20 Hz / 50 Hz</span></div>
      <ul>
        <li><b>Mode 1 (預設：5 趟 H_testing 真實車程)</b>：直接自 Flash 讀取 <code>FULL_H_RAW[7682][3]</code> 與 <code>FULL_H_NORM[7682][3]</code>（含 <code>A_9, A_10, A_11, B_2, C_1</code> 共 <b>7,467</b> 個有效步）。</li>
        <li><b>Mode 0 (選用：Bosch BMI270 硬體感測)</b>：透過 I2C1 (<code>G25/G21, 0x68</code>) 即時讀取三軸加速度 (<i>a<sub>x</sub>, a<sub>y</sub>, a<sub>z</sub></i>) 並補償重力偏移。</li>
      </ul>
      <div class="math"><b>x</b><sub><i>t</i></sub> = [ <i>a<sub>x</sub></i>(<i>t</i>) , &nbsp;<i>a<sub>y</sub></i>(<i>t</i>) , &nbsp;<i>a<sub>z</sub></i>(<i>t</i>) ]<sup>T</sup> ∈ ℝ<sup>3</sup></div>
    </div>

    <div class="box box-orig">
      <div class="box-title"><span>2. 雙滑動視窗與成對距離矩陣 (Dual Windows)</span><span>w = 10</span></div>
      <ul>
        <li>於每個評估步 <i>i</i> ∈ [22, <i>L</i>−22]（<code>start_t = i - 4</code>），取相鄰兩個 10×3 視窗：</li>
        <li><b>Reference Window</b>：<i>Y</i><sub>ref</sub> = <code>norm_trip[start_t .. start_t+9]</code> ∈ ℝ<sup>10×3</sup></li>
        <li><b>Test Window</b>：<i>Y</i><sub>test</sub> = <code>norm_trip[start_t+10 .. start_t+19]</code> ∈ ℝ<sup>10×3</sup></li>
      </ul>
      <div class="math"><i>D<sub>p,q</sub></i> = ‖ <b>y</b><sub><i>p</i></sub> − <b>y</b><sub><i>q</i></sub> ‖<sub>2</sub><sup>2</sup>, &nbsp;&nbsp; σ = Median({√<i>D<sub>p,q</sub></i>})</div>
      <div class="code">// Track B: 每步僅計算新進入點與前 19 點之距離 (O(w) vs O(w²))<br>step_symmetric_cpd_core_mod(&amp;g_atom_cpd_opt, y_new, y_mid, 1);</div>
    </div>

    <div class="box box-hw">
      <div class="box-title"><span>3. Stage 1 硬體資源配置 (Hardware Resources)</span><span>ESP32-PICO-D4</span></div>
      <ul>
        <li><b>Flash (<code>.rodata</code>)</b>：<code>cpbw_full_h_testing.h</code> 佔 <b>215.1 KB</b>（<code>FULL_H_RAW</code> 92.2 KB + <code>FULL_H_NORM</code> 92.2 KB + <code>SCORE</code> 30.7 KB）。</li>
        <li><b>SRAM (<code>.bss</code>)</b>：對稱距離環形狀態 <code>g_atom_cpd_opt</code> 僅佔 <b>912 Bytes</b>。</li>
        <li><b>I/O 介面</b>：Internal I2C1 (<code>GPIO25/21 @ 400kHz</code>) + Front Button (<code>GPIO39</code>)。</li>
      </ul>
    </div>

    <div class="metric-bar">
      <div>5 趟總樣本：<b>7,682 點 (7,467 步)</b></div>
      <div class="sp">Flash: 215KB | SRAM: 912B</div>
    </div>
  </div>

  <div class="arrow-col">
    <div class="arrow-label">Y_ref, Y_test (2×10×3)</div>
    <div>➔</div>
  </div>

  <!-- STAGE 2 -->
  <div class="stage-col s2">
    <div class="stage-header">
      <div class="st-title">Stage 2: 核密度比變點偵測 (CPD)</div>
      <div class="st-tag tag-cyan">Change-Point Detection</div>
    </div>

    <div class="box box-orig">
      <div class="box-title"><span>Track A: 原版 MATLAB 高斯核 + Cholesky</span><span>4,286.4 µs</span></div>
      <ul>
        <li><b>Step 2a (500× <code>expf</code> 高斯核)</b>：計算 5 個 10×10 區塊核矩陣並執行中心化投影 <i>Q</i> = <i>I</i> − (1/10)<b>11</b><sup>T</sup>：</li>
      </ul>
      <div class="math"><i>A</i> = <i>Q K</i><sub>ref</sub> <i>Q</i> + λ<i>I</i><sub>10</sub>, &nbsp;&nbsp; <i>B</i> = <i>Q K</i><sub>test</sub></div>
      <ul>
        <li><b>Step 2b (10×10 Cholesky <i>LL</i><sup>T</sup> 分解)</b>：含 10 次 <code>sqrtf()</code> 與三角回代求解 <i>A X</i> = <i>B</i>：</li>
      </ul>
      <div class="math"><i>L<sub>j,j</sub></i> = √( <i>A<sub>j,j</sub></i> − ∑ <i>L<sub>j,k</sub></i><sup>2</sup> ), &nbsp;&nbsp; <i>S<sub>i</sub></i> = (1/10) Tr( <i>B</i><sup>T</sup> <i>X</i> )</div>
    </div>

    <div class="box box-fast">
      <div class="box-title"><span>Track B: 無開根號對稱 LDLᵀ + 4 階 Horner 核</span><span>45.9 µs (93.4×)</span></div>
      <ul>
        <li><b>算子坍縮 1 (4 階 Horner 倒數多項式核)</b>：完全消除超越函數 <code>expf(-u)</code>（<b>0 次 <code>expf()</code></b>）：</li>
      </ul>
      <div class="math"><i>K̂</i>(<i>u</i>) = 1 / ( 1 + <i>u</i> + <i>u</i><sup>2</sup>/2 + <i>u</i><sup>3</sup>/6 + <i>u</i><sup>4</sup>/24 )</div>
      <ul>
        <li><b>算子坍縮 2 (無開根號對稱 <i>LDL</i><sup>T</sup> + 對角倒數快取)</b>：0 次 <code>sqrtf()</code>，以預存 <code>inv_D[j] = 1.0f / D[j]</code> 取代內部迴圈除法：</li>
      </ul>
      <div class="math"><i>D<sub>j</sub></i> = <i>A<sub>j,j</sub></i> − ∑ <i>L<sub>j,k</sub></i><sup>2</sup> <i>D<sub>k</sub></i>, &nbsp;&nbsp; <i>L<sub>i,j</sub></i> = (<i>A<sub>i,j</sub></i> − ∑ <i>L<sub>i,k</sub>L<sub>j,k</sub>D<sub>k</sub></i>) · <i>D<sub>j</sub></i><sup>−1</sup></div>
    </div>

    <div class="box box-hw">
      <div class="box-title"><span>Stage 2 硬體資源與變點門檻 (CP Gate)</span><span>τ_cp = 0.08499358</span></div>
      <div class="code">int cp_trig = (S_i &gt;= 0.08499358f); // 318 / 7,467 steps (4.26%)</div>
      <ul>
        <li><b>CPU 週期</b>：Track A <code>1,028,741 cyc</code> vs. Track B <code>11,010 cyc</code> (Xtensa FPU)。</li>
        <li><b>平穩步休眠機制</b>：<b>95.74%</b> 步數 (<i>S<sub>i</sub></i> &lt; τ<sub>cp</sub>) 直接跳過後端分類器！</li>
      </ul>
    </div>

    <div class="metric-bar">
      <div>命中率：<b>7,467 / 7,467 (100% 吻合)</b></div>
      <div class="sp">93.44× 加速</div>
    </div>
  </div>

  <div class="arrow-col">
    <div class="arrow-label">CP Trigger (318 CPs) ➔ &amp;raw_trip[i-22]</div>
    <div>➔</div>
  </div>

  <!-- STAGE 3 -->
  <div class="stage-col s3">
    <div class="stage-header">
      <div class="st-title">Stage 3: 詞袋特徵量化 (BoW)</div>
      <div class="st-tag tag-purple">K = 50, Tw = 44</div>
    </div>

    <div class="box box-io">
      <div class="box-title"><span>1. 即時視窗切片與 K=50 字典 (Live Window Slice)</span><span>C ∈ ℝ<sup>50×3</sup></span></div>
      <ul>
        <li>比照 <code>online.ipynb</code>，當第 <i>i</i> 步觸發變化點時，直接從當前連續車趟切出前後各 22 點（共 <i>T<sub>w</sub></i> = 44 點）：<code>&amp;raw_trip[i - 22]</code>。</li>
        <li>每個 3D 樣本先除以 <code>CPBW_MAX_ABS[3] = {1.134, 0.682, 1.311}</code> 正規化，再對照 <code>CPBW_CODEBOOK[50][3]</code> 量化為字元 ID <i>w</i> ∈ {0..49}。</li>
      </ul>
    </div>

    <div class="box box-orig">
      <div class="box-title"><span>Track A: 原版 44 點批次重算 (Batch BoW)</span><span>873.3 µs</span></div>
      <ul>
        <li>呼叫 <code>bow_naive_batch_mod(&amp;raw_trip[i - 22], h)</code>：對視窗內全部 44 個三軸點重算與 50 個 3D 質心的歐氏距離（44 × 50 = <b>2,200 次 3D 距離</b>）：</li>
      </ul>
      <div class="math"><i>w</i><sub>τ</sub> = argmin<sub><i>k</i> ∈ {0..49}</sub> ‖ <b>s̃</b><sub>τ</sub> − <b>C</b><sub><i>k</i></sub> ‖<sub>2</sub><sup>2</sup>, &nbsp;&nbsp; <i>h<sub>k</sub></i> = ∑<sub>τ=0..43</sub> 𝕀(<i>w</i><sub>τ</sub> = <i>k</i>)</div>
    </div>

    <div class="box box-fast">
      <div class="box-title"><span>Track B: O(1) 環狀佇列差分更新 (Ring-BoW)</span><span>5.08 µs (172×)</span></div>
      <ul>
        <li><b>時間平移不變性</b>：相鄰時刻視窗重疊 43 點！每步僅需量化最新進入視窗右緣的單一點 <code>raw_trip[i + 21]</code> 得出 <i>w</i><sub>new</sub>（僅 50 次 3D 距離）。</li>
        <li>由環形佇列 <code>ring_words[44]</code> 取出最舊點 <i>w</i><sub>old</sub> 執行 O(1) 整數加減：</li>
      </ul>
      <div class="code">uint8_t w_old = ring_words[head];<br>histo[w_old]--; histo[w_new]++; ring_words[head] = w_new;</div>
    </div>

    <div class="box box-hw">
      <div class="box-title"><span>Stage 3 硬體資源配置 (Hardware Resources)</span><span>Bit-Exact = 100%</span></div>
      <ul>
        <li><b>Flash (<code>.rodata</code>)</b>：<code>CPBW_CODEBOOK[50][3]</code> 僅佔 <b>600 Bytes</b>。</li>
        <li><b>SRAM (<code>.bss</code>)</b>：<code>g_atom_bow_opt</code> (<code>histo[50] + ring[44]</code>) 僅佔 <b>100 Bytes</b>！</li>
      </ul>
    </div>

    <div class="metric-bar">
      <div>直方圖驗證：<b>318 / 318 (100% Bit-Exact)</b></div>
      <div class="sp">172.08× 加速</div>
    </div>
  </div>

  <div class="arrow-col">
    <div class="arrow-label">50-Bin Histogram h[50] ∈ [0,44]⁵⁰</div>
    <div>➔</div>
  </div>

  <!-- STAGE 4 -->
  <div class="stage-col s4">
    <div class="stage-header">
      <div class="st-title">Stage 4: 駕駛辨識分類器與硬體輸出</div>
      <div class="st-tag tag-green">Driver ID (0:A, 1:B, 2:C)</div>
    </div>

    <div class="box box-orig">
      <div class="box-title"><span>Track A: Python H_44_50.pkl 四大原模型 (實機全跑)</span><span>~32.8 ms</span></div>
      <ul>
        <li><b>1. MLP (<code>50→100→100→100→3</code> FP32)</b>：<code>909.7 µs</code> ｜ 318 CPs 命中 <b>294/318 (92.5%)</b></li>
        <li><b>2. RBF-SVC (<code>481×50</code> SV + 481× <code>expf</code>)</b>：<code>17,715.7 µs</code> ｜ 命中 <b>266/318 (83.6%)</b></li>
        <li><b>3. Random Forest (<code>30 Trees</code> 節點走訪)</b>：<code>74.6 µs</code> ｜ 命中 <b>273/318 (85.8%)</b></li>
        <li><b>4. KNN (<code>1,578×50</code> L2 距離排序, K=5)</b>：<code>28,272.7 µs</code> ｜ 命中 <b>259/318 (81.4%)</b></li>
        <li><b>5 趟車程多數決辨識</b>：<code>A_9(0), A_10(0), A_11(0), B_2(1), C_1(2)</code> ➔ <b>5/5 (100%) 全對</b>！</li>
      </ul>
    </div>

    <div class="box box-fast">
      <div class="box-title"><span>Track B: 算子坍縮分類器 (Theorems A–D, 僅 6.90 KB)</span><span>5.56 – 174 µs</span></div>
      <ul>
        <li><b>[Thm A] 譜展開低秩 SVC (r=12)</b>：481 SV 坍縮為 12 維投影 (<code>169.4 µs</code>, <b>104.5×</b>)</li>
        <li><b>[Thm B] 單純形格點 Int8 ANOVA LUT</b>：<code>TREE_LUT_I8[50][91]</code> 零乘法查表 (<code>5.56 µs</code>, <b>3,187×</b>)</li>
        <li><b>[Thm C] Marchenko-Pastur 低秩 QDA (r=12)</b>：正則化馬氏二次型 (<code>174.8 µs</code>, <b>161.8×</b>)</li>
        <li><b>[Thm D] 零乘法移位差分 Δ-MLP</b>：<code>z1[j] += W1[w_new] - W1[w_old]</code> (<code>14.04 µs</code>, <b>0-bit 誤差</b>)</li>
      </ul>
    </div>

    <div class="box box-hw">
      <div class="box-title"><span>Stage 4 硬體資源與實體 I/O 致動 (Hardware &amp; Actuation)</span><span>GPIO27 &amp; UART0</span></div>
      <ul>
        <li><b>Flash 權重對比</b>：原模型 <code>cpbw_weights.h</code> <b>~520 KB</b> vs. 坍縮權重 <code>ads_1000hr_weights.h</code> <b>6.90 KB</b>（節省 98.7% Flash）。</li>
        <li><b>SRAM 緩衝區</b>：<code>g_naive_mlp_h1/h2</code> (800 B) + <code>g_atom_delta_z1_i16</code> (48 B)。</li>
        <li><b>5×5 RGB LED (<code>GPIO27</code>)</b>：平穩步亮 🟢 綠燈 <code>+</code> (76.2% 時間)；CP 步閃 🔴 紅燈 <code>X</code> (Hold 320ms = 23.8% 時間) + 輸出 <code>@LIVE: JSON</code> 與 20B BLE PDU。</li>
      </ul>
    </div>

    <div class="metric-bar">
      <div>整趟駕駛辨識：<b>5 / 5 車趟 (100%)</b></div>
      <div class="sp">321.4× 總加速</div>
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

    html_path = os.path.join(scratch_dir, "atom_algorithm_flowchart.html")
    raw_png = os.path.join(scratch_dir, "atom_algorithm_raw.png")
    out_suite_png = os.path.join(here, "atom_v11_algorithm_flowchart.png")
    out_artifact_png = os.path.join(artifact_dir, "atom_v11_algorithm_flowchart.png")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--screenshot={raw_png}",
        "--window-size=2740,1500",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)

    im = Image.open(raw_png)
    bg = Image.new(im.mode, im.size, (248, 250, 252))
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
        print(f"[OK] Saved algorithm flowchart: {out_suite_png} ({cropped.size})")
    else:
        im.save(out_suite_png, "PNG")
        im.save(out_artifact_png, "PNG")
        print(f"[OK] Saved uncropped flowchart: {out_suite_png} ({im.size})")


if __name__ == "__main__":
    main()
