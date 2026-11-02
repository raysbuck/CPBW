import os
import subprocess
from PIL import Image
import PIL.ImageChops as ImageChops

html_content = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #ffffff;
    font-family: 'Droid Sans Fallback', 'DejaVu Sans', 'Noto Sans TC', sans-serif;
    padding: 28px 36px;
    display: inline-block;
  }
  .canvas {
    width: 2560px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    background: #ffffff;
  }
  /* Header Banner */
  .header {
    background: linear-gradient(135deg, #0D47A1 0%, #1565C0 55%, #1E88E5 100%);
    color: #ffffff;
    padding: 18px 28px;
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 6px 16px rgba(13, 71, 161, 0.18);
  }
  .header-title {
    font-size: 28px;
    font-weight: 900;
    letter-spacing: 0.4px;
  }
  .header-sub {
    font-size: 16.5px;
    color: #E3F2FD;
    margin-top: 5px;
    font-weight: 500;
  }
  .header-badges {
    display: flex;
    gap: 12px;
  }
  .badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1.5px solid rgba(255, 255, 255, 0.45);
    padding: 8px 15px;
    border-radius: 12px;
    text-align: center;
  }
  .badge-val {
    font-size: 19px;
    font-weight: 800;
    color: #FFF59D;
  }
  .badge-lbl {
    font-size: 13px;
    color: #E3F2FD;
    margin-top: 2px;
  }

  /* Constraint Tag Pills */
  .hw-tag {
    display: inline-block;
    font-size: 12.5px;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 5px;
    margin-right: 4px;
    vertical-align: middle;
  }
  .c1 { background: #FFCDD2; color: #B71C1C; border: 1px solid #E57373; }
  .c2 { background: #FFE0B2; color: #E65100; border: 1px solid #FFB74D; }
  .c3 { background: #B2DFDB; color: #004D40; border: 1px solid #4DB6AC; }
  .c4 { background: #C5CAE9; color: #1A237E; border: 1px solid #7986CB; }
  .c5 { background: #F8BBD0; color: #880E4F; border: 1px solid #F06292; }
  .c6 { background: #DCEDC8; color: #33691E; border: 1px solid #AED581; }

  /* Main 3-Column Architecture Row */
  .main-row {
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    gap: 14px;
  }

  /* Left & Right Peripheral Columns */
  .side-col {
    width: 335px;
    border-radius: 16px;
    padding: 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex-shrink: 0;
  }
  .col-sensor {
    background: #ECEFF1;
    border: 3px solid #455A64;
  }
  .col-egress {
    background: #E8F5E9;
    border: 3px solid #2E7D32;
  }
  .col-header {
    font-size: 19.5px;
    font-weight: 900;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 2px solid rgba(0,0,0,0.12);
    text-align: center;
  }
  .sub-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 13px 15px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.06);
    margin-bottom: 12px;
    border-left: 6px solid #546E7A;
  }
  .sub-card-green {
    border-left: 6px solid #2E7D32;
  }
  .sub-card-title {
    font-size: 16.5px;
    font-weight: 800;
    color: #1A237E;
    margin-bottom: 6px;
  }
  .sub-card ul {
    margin-left: 18px;
    font-size: 14px;
    line-height: 1.45;
    color: #263238;
  }
  .sub-card li { margin-bottom: 3px; }

  /* Center MCU Core Box */
  .mcu-core {
    flex: 1;
    background: #FAFAFA;
    border: 3.5px solid #1565C0;
    border-radius: 18px;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    position: relative;
    box-shadow: 0 6px 20px rgba(0,0,0,0.06);
  }
  .mcu-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #E3F2FD;
    border: 2px solid #90CAF9;
    padding: 8px 18px;
    border-radius: 12px;
  }
  .mcu-banner-title {
    font-size: 20px;
    font-weight: 900;
    color: #0D47A1;
  }
  .mcu-banner-tag {
    font-size: 14.5px;
    font-weight: 800;
    color: #1565C0;
    background: #ffffff;
    padding: 4px 12px;
    border-radius: 8px;
    border: 1.5px solid #64B5F6;
  }

  /* Phase Track Box */
  .phase-track {
    border-radius: 14px;
    padding: 13px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .track-cpd {
    background: #E1F5FE;
    border: 2.5px solid #0288D1;
  }
  .track-bow {
    background: #FFF8E1;
    border: 2.5px solid #F57C00;
  }
  .track-clf {
    background: #F3E5F5;
    border: 2.5px solid #7B1FA2;
  }
  .track-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .track-title {
    font-size: 18px;
    font-weight: 900;
  }
  .track-meta {
    font-size: 14px;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 8px;
    background: rgba(255,255,255,0.9);
  }
  .stages-row {
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    gap: 8px;
  }
  .stage-box {
    flex: 1;
    background: #ffffff;
    border-radius: 10px;
    padding: 10px 12px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    border: 1.5px solid rgba(0,0,0,0.1);
  }
  .stage-box-highlight {
    border: 2.5px solid #D32F2F;
    background: #FFF5F5;
  }
  .stage-name {
    font-size: 15.5px;
    font-weight: 800;
    margin-bottom: 5px;
    color: #0D47A1;
  }
  .stage-desc {
    font-size: 13.5px;
    line-height: 1.42;
    color: #37474F;
  }
  .stage-desc ul {
    margin-left: 16px;
  }
  .stage-desc li { margin-bottom: 2px; }

  .mini-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    font-weight: 900;
    color: #455A64;
    padding: 0 1px;
  }

  /* Trigger Gate Bar */
  .trigger-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 18px;
    background: #FFEBEE;
    border: 2.5px dashed #D32F2F;
    border-radius: 10px;
    padding: 8px 20px;
  }
  .trigger-diamond {
    background: #D32F2F;
    color: #ffffff;
    font-weight: 900;
    font-size: 15.5px;
    padding: 5px 14px;
    border-radius: 8px;
  }
  .trigger-text {
    font-size: 14.5px;
    font-weight: 700;
    color: #B71C1C;
  }

  /* Bottom Memory Hierarchy Row */
  .mem-row {
    display: flex;
    gap: 14px;
    justify-content: space-between;
  }
  .mem-card {
    flex: 1;
    border-radius: 14px;
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
  }
  .mem-flash {
    background: #E8EAF6;
    border: 2.5px solid #3949AB;
  }
  .mem-sram {
    background: #E0F2F1;
    border: 2.5px solid #00897B;
  }
  .mem-fpu {
    background: #FFF3E0;
    border: 2.5px solid #FB8C00;
  }
  .mem-title {
    font-size: 17px;
    font-weight: 900;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .mem-list {
    font-size: 14px;
    line-height: 1.45;
    color: #263238;
    margin-left: 18px;
  }

  /* Scaling Row */
  .scale-row {
    display: flex;
    gap: 14px;
    justify-content: space-between;
  }
  .scale-card {
    flex: 1;
    background: #F8FAFC;
    border: 2.5px solid #37474F;
    border-radius: 14px;
    padding: 13px 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .scale-title {
    font-size: 16.5px;
    font-weight: 900;
    color: #102027;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #CFD8DC;
    padding-bottom: 6px;
  }
  table.sc-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  table.sc-tbl th {
    background: #CFD8DC;
    color: #263238;
    font-weight: 800;
    padding: 4px 6px;
    text-align: center;
    border: 1px solid #B0BEC5;
  }
  table.sc-tbl td {
    padding: 4px 6px;
    text-align: center;
    border: 1px solid #CFD8DC;
    color: #263238;
    font-weight: 600;
  }
  tr.hl-row td {
    background: #FFF9C4;
    font-weight: 900;
    color: #B71C1C;
  }

  .code {
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    background: rgba(0,0,0,0.08);
    padding: 1px 5px;
    border-radius: 4px;
  }
  .conn-col {
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    width: 60px;
    gap: 6px;
    font-weight: 800;
    font-size: 13px;
    color: #37474F;
    text-align: center;
  }
</style>
</head>
<body>
<div class="canvas" id="capture">

  <!-- Top Title Banner -->
  <div class="header">
    <div>
      <div class="header-title">In-MCU End-to-End CPBW System Architecture &amp; Constrained Hardware Scaling (Cortex-M4F @ 180MHz)</div>
      <div class="header-sub">100% 對齊 MATLAB 雙向對稱 RuLSIF (myDivScore.m + myRuLSIF.m) ＋ O(1) 串流詞袋量化 (bow.py) ＋ 暫存器分塊邊緣推論與硬體資源縮放模型</div>
    </div>
    <div class="header-badges">
      <div class="badge">
        <div class="badge-val">MAE 3.1×10⁻⁶</div>
        <div class="badge-lbl">對齊 MATLAB H_scores (r=0.99999998)</div>
      </div>
      <div class="badge">
        <div class="badge-val">1,336 Bytes</div>
        <div class="badge-lbl">全系統靜態與雙緩衝 SRAM (&lt;16KB)</div>
      </div>
      <div class="badge">
        <div class="badge-val">0 Spill / 0 malloc</div>
        <div class="badge-lbl">32 FPU Regs 閉環 &amp; 零動態配置</div>
      </div>
      <div class="badge">
        <div class="badge-val">92.5% ➔ 98.1%</div>
        <div class="badge-lbl">O(1) 視窗擴展駕駛辨識準確率</div>
      </div>
    </div>
  </div>

  <!-- Main 3-Column Diagram -->
  <div class="main-row">

    <!-- Left Column: Automotive Sensor Ingress -->
    <div class="side-col col-sensor">
      <div>
        <div class="col-header" style="color: #263238;">【1. 車載感測與硬體輸入】<br><span style="font-size: 14px; font-weight: 600;">Sensor Ingress (28×28mm LQFP-208)</span></div>
        
        <div class="sub-card">
          <div class="sub-card-title">📡 三軸 MEMS 加速度計</div>
          <ul>
            <li>連續採樣三維車體加速度：<br><span class="code">s(t) = [Ax(t), Ay(t), Az(t)]ᵀ</span></li>
            <li><span class="hw-tag c1">C1 時序約束</span>硬實時採樣率 <strong>100Hz ~ 1kHz</strong></li>
            <li>16~24 bit ADC 轉 <span class="code">FP32</span> 匹配 FPv4-SP</li>
          </ul>
        </div>

        <div class="sub-card">
          <div class="sub-card-title">⚡ SPI (20MHz) + DMA 雙緩衝</div>
          <ul>
            <li><strong>DMA Ping-Pong</strong>：背景直接寫入 SRAM，<strong>0% CPU 搬移開銷</strong></li>
            <li><strong>NVIC 硬體中斷</strong>：固定 <strong>12 Cycles</strong> 確定性延遲喚醒運算管線</li>
          </ul>
        </div>
      </div>

      <div class="sub-card" style="margin-bottom: 0; background: #CFD8DC;">
        <div class="sub-card-title" style="color: #B71C1C;">🛡️ 車載物理與硬體資源約束 (C1~C6)</div>
        <ul>
          <li><span class="hw-tag c1">C1 時脈</span><strong>180MHz</strong> 無風扇被動散熱 (TDP&lt;1W)</li>
          <li><span class="hw-tag c2">C2 暫存器</span><strong>32 × FP32 Regs (S0~S31)</strong></li>
          <li><span class="hw-tag c3">C3 記憶體</span><strong>SRAM ≤ 16KB</strong>, <span class="code">Heap ≡ 0</span></li>
          <li><span class="hw-tag c4">C4 唯讀區</span><strong>Flash ≤ 64~512KB</strong> (.rodata)</li>
          <li><span class="hw-tag c5">C5 除法器</span>非管線 <span class="code">VDIV/VSQRT</span> <strong>14c 凍結</strong></li>
          <li><span class="hw-tag c6">C6 管線</span>3階循序無動態預測 (Flush 懲罰)</li>
        </ul>
      </div>
    </div>

    <!-- Connector Left -> Center -->
    <div class="conn-col">
      <span>DMA<br>中斷觸發</span>
      <svg width="50" height="26" viewBox="0 0 50 26"><path d="M0 13 L38 13 M28 4 L41 13 L28 22" stroke="#1565C0" stroke-width="4" fill="none"/></svg>
      <span class="code">[Ax,Ay,Az]</span>
      <span style="font-size: 12px; color: #546E7A;">MaxAbs 正規化<br>同步餵入 P1&amp;P2</span>
    </div>

    <!-- Center Column: In-MCU Compute Engine -->
    <div class="mcu-core">
      <div class="mcu-banner">
        <div class="mcu-banner-title">🖥️ ARM Cortex-M4F 裸機協同運算核心 (100% MATLAB 數學規格對齊 + 誤差可控微架構加速)</div>
        <div class="mcu-banner-tag">對齊驗證：A_H_score_10.csv 改變點觸發 100% 完全吻合 (MAE = 3.08×10⁻⁶)</div>
      </div>

      <!-- Track 1: Phase 1 MATLAB-Aligned Symmetric Fused 3-Stage CPD -->
      <div class="phase-track track-cpd">
        <div class="track-header">
          <div class="track-title" style="color: #01579B;">【Phase 1】常駐前段：MATLAB 對齊之雙向對稱 Fused 3-Stage RuLSIF (myDivScore.m + myRuLSIF.m, n=5, k=2)</div>
          <div class="track-meta" style="color: #01579B; border: 1.5px solid #0288D1;">⏱️ 116,369 Cycles (0.646 ms, 加速 2.74x vs. MATLAB Naive) ｜ 💾 共享狀態 SRAM: 640 Bytes</div>
        </div>
        <div class="stages-row">
          <div class="stage-box">
            <div class="stage-name">Macro-Stage I：10×10 距離平移與雙向共享</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c3">C3 記憶體</span>維護 <span class="code">S_win[10][6]</span> (240B) + <span class="code">D_all[10][10]</span> (400B)</li>
                <li><strong>9×9 距離矩陣滑動重用</strong>：每步僅算 <strong>9 個新 6D 歐氏距離</strong> (省去 90% 距離重算)，同時供給正向 <span class="code">pe1</span> 與反向 <span class="code">pe2</span></li>
              </ul>
            </div>
          </div>
          <div class="mini-arrow">➔</div>
          <div class="stage-box stage-box-highlight">
            <div class="stage-name" style="color: #B71C1C;">Macro-Stage II：45點共享中位數 + 區間縮放 Horner-P4 + LDLᵀ</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c6">C6 零分支</span>提取 <span class="code">xMed=[Y_t, Y_tn]</span> 上三角 <strong>45 個正距離</strong> 取共用中位數 <span class="code">med</span></li>
                <li><span class="hw-tag c5">C5 消滅expf</span><strong>區間縮放 4階 Horner 倒數核</strong> <span class="code">(P₄(u/4))⁻⁴</span>：僅加 2 次 <span class="code">VMUL</span> 將誤差降至 <strong>2.29×10⁻⁶</strong></li>
                <li><span class="hw-tag c2">C2 零溢出</span>精確對齊 <span class="code">rng(9029)</span> 之 <span class="code">cv_de=[0,4,2,1,3]</span> 外積降階 + <strong>免開方 5×5 LDLᵀ (32 Regs 0 Spill)</strong></li>
              </ul>
            </div>
          </div>
          <div class="mini-arrow">➔</div>
          <div class="stage-box">
            <div class="stage-name">Macro-Stage III：雙向對稱回配與散度相加</div>
            <div class="stage-desc">
              <ul>
                <li>嚴格遵循 <span class="code">myDivScore.m</span> 雙向對稱定義：<br><span class="code">pe1 = myRuLSIF(Y_t, Y_tn)</span><br><span class="code">pe2 = myRuLSIF(Y_tn, Y_t)</span></li>
                <li>重用最佳核矩陣 <span class="code">best_K</span> 完成全模型 <span class="code">LDLᵀ</span> 回配，輸出 <span class="code">Score(t) = pe1 + pe2</span></li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <!-- Track 2: Phase 2 O(1) Streaming BoW -->
      <div class="phase-track track-bow">
        <div class="track-header">
          <div class="track-title" style="color: #E65100;">【Phase 2】常駐同步：O(1) 串流詞袋量化與滑動直方圖 (100% Bit-Exact 對齊 Python bow.py)</div>
          <div class="track-meta" style="color: #E65100; border: 1.5px solid #F57C00;">⏱️ 1,401 Cycles (0.0078 ms, 加速 29.8x) ｜ 💾 狀態 SRAM: 96 Bytes</div>
        </div>
        <div class="stages-row">
          <div class="stage-box">
            <div class="stage-name" style="color: #E65100;">Step 2.1：單點無除法 MaxAbs 正規化</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c5">C5 零除法</span>Flash 預存倒數 <span class="code">1/maxAbs[3]</span>，以 3 次單週期 <span class="code">VMUL.F32</span> 消除 42 週期除法停頓</li>
              </ul>
            </div>
          </div>
          <div class="mini-arrow">➔</div>
          <div class="stage-box">
            <div class="stage-name" style="color: #E65100;">Step 2.2：Flash Codebook 群心量化</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c4">C4 唯讀區</span>比對 Flash 內 <span class="code">codebook[K=50][3]</span> (600B)，150 次 <span class="code">VMLA.F32</span> 產出字元 <span class="code">w_new ∈ [0, K-1]</span></li>
              </ul>
            </div>
          </div>
          <div class="mini-arrow">➔</div>
          <div class="stage-box">
            <div class="stage-name" style="color: #E65100;">Step 2.3：O(1) 環狀佇列與直方圖差分更新</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c1">C1 零回溯延遲</span>維護 <span class="code">ring[tw]</span> + <span class="code">histo[K]</span>：<span class="code">histo[w_old]--; histo[w_new]++;</span> <strong>複雜度與視窗長度 tw 完全解耦！</strong></li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <!-- Event Trigger Gate -->
      <div class="trigger-bar">
        <div class="trigger-diamond">⚡ 事件觸發閘門 (Event Gate)：Score(t) ≥ cpth (0.0850586) ？</div>
        <div class="trigger-text">
          • <strong>否 (95% 常態步)</strong>：總延遲 <strong>0.654 ms</strong> (支援 1,528 Hz)　｜　
          • <strong>是 (5% 改變點事件)</strong>：0 Cycles 延遲直接讀取現成 <span class="code">histo[K]</span> 觸發 Phase 3 推論 (總延遲 <strong>0.757 ms</strong>) ⬇
        </div>
      </div>

      <!-- Track 3: Phase 3 Event-Triggered Classifier Inference -->
      <div class="phase-track track-clf">
        <div class="track-header">
          <div class="track-title" style="color: #4A148C;">【Phase 3】事件觸發後段：In-MCU 邊緣分類推論與演算法選擇 (100% 對齊 scikit-learn H_tw_K.pkl)</div>
          <div class="track-meta" style="color: #4A148C; border: 1.5px solid #7B1FA2;">⏱️ 18,559 Cycles (0.103 ms, 加速 2.96x) ｜ 💾 Ping-Pong SRAM: 600 Bytes</div>
        </div>
        <div class="stages-row">
          <div class="stage-box" style="border: 2px solid #7B1FA2;">
            <div class="stage-name" style="color: #4A148C;">🌟 主力引擎：Sparse-BoW + 1×8 FPU Tiled 4層 MLP</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c2">C2 暫存器分塊</span>拓撲 <span class="code">K ➔ 100 ➔ 50 ➔ 10 ➔ 3</span>；利用直方圖稀疏性跳過零值，8 路 <span class="code">VMLA.F32</span> 並發累加 (<strong>0 Spill</strong>)</li>
                <li><span class="hw-tag c6">C6 無分支ReLU</span>單週期 <span class="code">VMAX.F32</span> 取代條件跳轉；預測與 Sklearn <strong>30/30 (100%) 完全一致</strong></li>
              </ul>
            </div>
          </div>
          <div class="mini-arrow">⇄</div>
          <div class="stage-box">
            <div class="stage-name" style="color: #4A148C;">🔬 輕量替換核心：Horner-RBF SVC (小 K 首選)</div>
            <div class="stage-desc">
              <ul>
                <li><span class="hw-tag c4">C4 壓縮70%</span>支援向量轉 <span class="code">uint8_t</span> + 預存 <span class="code">||sv||²</span>，Flash 由 93.95KB 壓至 <strong>28.18KB</strong> (K=18 時僅 <strong>14.55KB</strong>)</li>
                <li><span class="hw-tag c5">C5 零expf</span>稀疏內積展開 + 4階 Horner 倒數核取代 481 次 <span class="code">expf()</span>，推論僅 <strong>0.175 ms (2.34x 加速)</strong></li>
              </ul>
            </div>
          </div>
        </div>
      </div>

    </div>

    <!-- Connector Center -> Right -->
    <div class="conn-col">
      <span>事件推論<br>結果輸出</span>
      <svg width="50" height="26" viewBox="0 0 50 26"><path d="M0 13 L38 13 M28 4 L41 13 L28 22" stroke="#2E7D32" stroke-width="4" fill="none"/></svg>
      <span class="code">Driver ID<br>/ Alert</span>
      <span style="font-size: 12px; color: #2E7D32;">硬實時響應<br>0.757 ms</span>
    </div>

    <!-- Right Column: Automotive Egress & Actuation -->
    <div class="side-col col-egress">
      <div>
        <div class="col-header" style="color: #1B5E20;">【4. 車載通訊與即時控制】<br><span style="font-size: 14px; font-weight: 600;">Automotive Real-Time Egress</span></div>
        
        <div class="sub-card sub-card-green">
          <div class="sub-card-title" style="color: #1B5E20;">🚗 CAN / CAN-FD 緊急控制</div>
          <ul>
            <li>於硬實時預算內發送高優先級車載訊框</li>
            <li>即時廣播 <strong>駕駛身分識別 (Driver A/B/C)</strong> 與 <strong>異常換手警報</strong></li>
            <li>聯動主動懸吊 (CDC) 與車身穩定系統 (ESP) 個人化參數</li>
          </ul>
        </div>

        <div class="sub-card sub-card-green">
          <div class="sub-card-title" style="color: #1B5E20;">🌐 100BASE-T1 車載乙太網</div>
          <ul>
            <li>當 <span class="code">Score(t) ≥ cpth</span> 觸發時，將事件視窗與稀疏直方圖 <span class="code">histo[K]</span> 上傳至車載黑盒子 (EDR)</li>
          </ul>
        </div>
      </div>

      <div class="sub-card sub-card-green" style="margin-bottom: 0; background: #C8E6C9;">
        <div class="sub-card-title" style="color: #1B5E20;">🏆 三級車規 MCU 硬體適配分級</div>
        <ul>
          <li><strong>Tier-1 極限型 (16KB SRAM / 64KB Flash)</strong>：<br>部署 <span class="code">n=5, tw=44~120, K=18~50</span> (MLP/SVC)</li>
          <li><strong>Tier-2 主流型 (32KB SRAM / 256KB Flash)</strong>：<br>部署 <span class="code">n=5~10, tw=120, K=50~150</span> (Acc 98.1%)</li>
          <li><strong>Tier-3 旗艦型 (128KB SRAM / 1MB Flash)</strong>：<br>可容納未剪枝 RF (619KB) 或多模態模型</li>
        </ul>
      </div>
    </div>

  </div>

  <!-- Row 3: On-Chip Memory Hierarchy & Hardware Resource Allocation -->
  <div class="mem-row">
    <div class="mem-card mem-flash">
      <div class="mem-title" style="color: #283593;">
        <span>📦 1. 唯讀記憶體約束 (C4: Flash .rodata) — 0 Byte SRAM 佔用</span>
        <span class="code" style="background: #C5CAE9; color: #1A237E;">H_44_50 實測：MLP 41.77 KB ｜ Horner-SVC 28.18 KB</span>
      </div>
      <ul class="mem-list">
        <li><strong>BoW Codebook</strong>：<span class="code">3K × 4B</span> (K=50 時僅 <strong>600 Bytes</strong>) ｜ <strong>MLP 權重</strong>：<span class="code">(100K + 5693) × 4B</span>，隨 K 線性溫和增長 (K=5 時 24.2KB ➔ K=150 時 80.8KB)</li>
        <li><strong>模型淘汰判定</strong>：Random Forest 需 <strong>619.0 KB ~ 1,123.7 KB</strong> (超出 512KB 車規 Flash ❌)；KNN 需 <strong>78.6 KB ~ 232.7 KB</strong> 且推論最慢 (0.662 ms) ❌</li>
      </ul>
    </div>

    <div class="mem-card mem-sram">
      <div class="mem-title" style="color: #00695C;">
        <span>💾 2. 讀寫記憶體約束 (C3: Static SRAM + Stack ≤ 16KB, Zero malloc)</span>
        <span class="code" style="background: #B2DFDB; color: #004D40;">全系統靜態+緩衝：1,336 Bytes (含 Stack &lt; 2.0 KB，佔 16KB 之 12%)</span>
      </div>
      <ul class="mem-list">
        <li><strong>Phase 1 對稱 CPD 狀態</strong>：<span class="code">S_win[10][6]</span> (240B) + <span class="code">D_all[10][10]</span> (400B) = <strong>640 Bytes</strong> ｜ <strong>Phase 2 BoW 狀態</strong>：<span class="code">ring[tw] + histo[K]</span> = <strong>96 Bytes</strong> (tw=44, K=50)</li>
        <li><strong>Phase 3 MLP Ping-Pong 激活區</strong>：<span class="code">mlp_ping[100] + mlp_pong[50]</span> = <strong>600 Bytes</strong> (固定常數，與 tw、K 完全無關！)</li>
      </ul>
    </div>

    <div class="mem-card mem-fpu">
      <div class="mem-title" style="color: #E65100;">
        <span>⚡ 3. 浮點暫存器池約束 (C2: 32 FPU Regs S0~S31 = 128B, 0 Stack Spill)</span>
        <span class="code" style="background: #FFE0B2; color: #E65100;">n=5 時 100% 駐留暫存器 (0 Spill) ｜ n≥10 時跨越 32 Regs 硬體斷崖</span>
      </div>
      <ul class="mem-list">
        <li><strong>CPD 5×5 LDLᵀ 求解</strong>：下三角 L (10) + D⁻¹ (5) + 解向量 (5) + 累加器 = <strong>20~32 Regs 完美閉環，0 次 SRAM 溢出讀寫</strong></li>
        <li><strong>MLP 1×8 暫存器分塊</strong>：<span class="code">S0~S7</span> (8 路並發累加) + <span class="code">S8~S15</span> (非零特徵快取) + <span class="code">S16~S31</span> (權重預取)，徹底隱藏 LSU 載入延遲</li>
      </ul>
    </div>
  </div>

  <!-- Row 4: 3-Axis Constrained Hardware Resource Scaling Matrix -->
  <div class="scale-row">
    <!-- Axis 1: CPD Window Size n Scaling -->
    <div class="scale-card">
      <div class="scale-title">
        <span>📈 縮放維度一：CPD 視窗大小 n 擴展 (k=2, α=0.9, 對齊 main.m)</span>
        <span class="hw-tag c2">C2 32-Reg 硬體斷崖</span>
      </div>
      <table class="sc-tbl">
        <tr>
          <th>視窗參數 (n, k)</th>
          <th>中位數對數</th>
          <th>LDLᵀ 維度 (250次/步)</th>
          <th>週期 (@180MHz)</th>
          <th>狀態 + Stack RAM</th>
          <th>FPU 暫存器溢出與可行性</th>
        </tr>
        <tr class="hl-row">
          <td>★ n = 5, k = 2 (標準)</td>
          <td>45 對</td>
          <td>5 × 5 (20 變數)</td>
          <td>116.4k (0.65 ms)</td>
          <td>1,120 B (0.64KB 狀態)</td>
          <td>✅ 0 Spill (100% S0~S31 駐留)</td>
        </tr>
        <tr>
          <td>n = 10, k = 2</td>
          <td>190 對</td>
          <td>10 × 10 (65 變數)</td>
          <td>1,232.1k (6.84 ms)</td>
          <td>4,720 B (2.08KB 狀態)</td>
          <td>⚠️ 跨越 32 Regs (慢 10.6x)</td>
        </tr>
        <tr>
          <td>n = 15, k = 2</td>
          <td>435 對</td>
          <td>15 × 15 (135 變數)</td>
          <td>2,523.3k (14.02 ms)</td>
          <td>10,200 B (4.32KB 狀態)</td>
          <td>❌ 嚴重 Spill (慢 21.7x，違反 &lt;1ms)</td>
        </tr>
      </table>
    </div>

    <!-- Axis 2: Codebook Size K Scaling -->
    <div class="scale-card">
      <div class="scale-title">
        <span>📈 縮放維度二：BoW 群心字典大小 K 擴展 (固定 tw = 44, H_44_K.pkl)</span>
        <span class="hw-tag c4">C4 Flash 容量邊界</span>
      </div>
      <table class="sc-tbl">
        <tr>
          <th>群心數 K</th>
          <th>Batch BoW 週期</th>
          <th>Stream BoW 週期</th>
          <th>BoW SRAM</th>
          <th>MLP Flash</th>
          <th>Horner-SVC Flash</th>
          <th>最佳辨識 Acc</th>
        </tr>
        <tr>
          <td>K = 5 / 9</td>
          <td>7.8k / 14.2k</td>
          <td>~702 ~ 1,046 cyc</td>
          <td>51 / 55 B</td>
          <td>24.2 / 25.8 KB</td>
          <td>12.9 / 13.0 KB</td>
          <td>70.8% / 70.1%</td>
        </tr>
        <tr>
          <td>K = 18 / 30</td>
          <td>24.0k / 40.6k</td>
          <td>861 / 1,351 cyc</td>
          <td>64 / 76 B</td>
          <td>29.3 / 34.0 KB</td>
          <td>14.6 / 19.6 KB</td>
          <td>91.8% / 93.7%</td>
        </tr>
        <tr class="hl-row">
          <td>★ K = 50 (甜蜜點)</td>
          <td>41,735 cyc</td>
          <td>1,401 cyc (29.8x)</td>
          <td>96 B</td>
          <td>41.77 KB</td>
          <td>28.18 KB</td>
          <td>92.5% (MLP)</td>
        </tr>
        <tr>
          <td>K = 100 / 150</td>
          <td>142.5k / 193.7k</td>
          <td>3,404 / 6,561 cyc</td>
          <td>146 / 196 B</td>
          <td>61.3 / 80.8 KB</td>
          <td>54.1 / 83.1 KB</td>
          <td>82.4% / 86.5%</td>
        </tr>
      </table>
    </div>

    <!-- Axis 3: Event Window tw Scaling -->
    <div class="scale-card">
      <div class="scale-title">
        <span>📈 縮放維度三：事件視窗長度 tw 擴展 (固定 K = 50, H_tw_50.pkl)</span>
        <span class="hw-tag c1">C1 O(1) 零延遲擴展</span>
      </div>
      <table class="sc-tbl">
        <tr>
          <th>視窗長度 tw</th>
          <th>Batch BoW 週期 (O(tw))</th>
          <th>Stream BoW 週期 (O(1))</th>
          <th>BoW SRAM (tw+52)</th>
          <th>MLP Flash</th>
          <th>MLP 辨識準確率</th>
        </tr>
        <tr>
          <td>tw = 10 / 20 / 30</td>
          <td>14.2k / 18.3k / 36.1k</td>
          <td>~1.4k~1.8k cyc (恆定!)</td>
          <td>62 / 72 / 82 B</td>
          <td>41.77 KB (恆定)</td>
          <td>74.4% ➔ 77.5% ➔ 89.3%</td>
        </tr>
        <tr class="hl-row">
          <td>★ tw = 44 (預設基準)</td>
          <td>41,735 cyc (0.232ms)</td>
          <td>1,401 cyc (0.008ms)</td>
          <td>96 B</td>
          <td>41.77 KB (恆定)</td>
          <td>92.5%</td>
        </tr>
        <tr>
          <td>tw = 60 / 74 / 90</td>
          <td>52.3k / 67.4k / 85.2k</td>
          <td>~1.4k~1.7k cyc (恆定!)</td>
          <td>112 / 126 / 142 B</td>
          <td>41.77 KB (恆定)</td>
          <td>93.7% ➔ 96.5% ➔ 97.1%</td>
        </tr>
        <tr class="hl-row">
          <td>★ w = 121 (tw=120)</td>
          <td>188,759 cyc (67.9x 慢)</td>
          <td>2,782 cyc (0 額外週期!)</td>
          <td>172 B (+76B only)</td>
          <td>42.38 KB (恆定)</td>
          <td>🚀 98.1% (+5.6% 免費提升)</td>
        </tr>
      </table>
    </div>
  </div>

  <!-- Row 5: IEEE IoT-J Paper Full Protocol Reproduction (Tables IV, V, VI & Section V-C Line 682) -->
  <div class="scale-row">
    <!-- Paper Tables IV, V, VI Multi-Vehicle Summary -->
    <div class="scale-card" style="flex: 1.35; border-color: #1565C0; background: #F0F7FF;">
      <div class="scale-title" style="color: #0D47A1; border-bottom-color: #90CAF9;">
        <span>🏆 論文實驗完整對齊 (一)：Tables IV, V, VI 三大車款資料集 (Hyundai H / Toyota Y / Mixed Both, 168 組模型)</span>
        <span class="hw-tag c4">解決論文 RF 記憶體爆炸 (334~1,160 KB ➔ &lt;53 KB Flash)</span>
      </div>
      <table class="sc-tbl">
        <tr>
          <th>論文資料集 (測試集規模)</th>
          <th>視窗長度 w = tw + 1</th>
          <th>論文最佳模型 (ACC / F1)</th>
          <th>論文模型 Flash</th>
          <th>★ 本研究 &lt;64KB MCU 最佳模型 (ACC / F1)</th>
          <th>MCU Flash 佔用 (壓縮比)</th>
        </tr>
        <tr>
          <td><strong>Table IV: Hyundai (H)</strong><br>(5 Trips, 7,682s, 318 Events)</td>
          <td>w = 31 / 45 / 61<br>★ w = 75 / 91 / 121</td>
          <td>RF: 90.6% / 93.7% / 94.3%<br>MLP: 96.5% / 97.1% / <strong>98.1%</strong></td>
          <td>724 / 626 / 534 KB ❌<br>42.38 KB ✅</td>
          <td>Sparse-Tiled MLP: 90.3% / 92.5% / 93.7%<br><strong>Sparse-Tiled MLP: 96.5% / 97.1% / 98.1%</strong></td>
          <td><strong>34.33 ~ 42.38 KB</strong><br>(較 RF 省 <strong>12.6x ~ 27.4x</strong>)</td>
        </tr>
        <tr>
          <td><strong>Table V: Toyota (Y)</strong><br>(5 Trips, 8,200s, 302 Events)</td>
          <td>w = 45 / 61 / 75<br>★ w = 91 / 121</td>
          <td>RF: 85.8% / 88.8% / 90.1%<br>SVC: <strong>91.3%</strong> ｜ MLP: <strong>92.0%</strong></td>
          <td>471 / 398 / 334 KB ❌<br>35.2 / 34.3 KB ✅</td>
          <td>MLP / Horner-SVC: 84.4% / 88.1% / 89.0%<br><strong>Horner-SVC: 91.3% (100%吻合) ｜ MLP: 92.0%</strong></td>
          <td><strong>11.73 ~ 34.33 KB</strong><br>(較 RF 省 <strong>13.7x ~ 30.0x</strong>)</td>
        </tr>
        <tr class="hl-row">
          <td><strong>Table VI: Mixed (Both)</strong><br>(8 Trips, 13,204s, 666 Events)</td>
          <td>★ w = 11, 21, 31, 45, 61, 75<br>w = 91 (MLP) / w = 121 (RF)</td>
          <td>SVC: 74.0% ➔ <strong>84.8%</strong> (6視窗冠軍)<br>MLP: 84.3% ｜ RF: <strong>85.1%</strong></td>
          <td>78.6 ~ 152.0 KB<br>25.9 KB ｜ 948.5 KB ❌</td>
          <td><strong>Horner-SVC: 74.0% ➔ 84.8% (6視窗 100% 零損吻合!)</strong><br>MLP: 84.3% ｜ Horner-SVC(K=9): 84.4%</td>
          <td><strong>24.90 ~ 52.18 KB</strong><br>(較 RF 省 <strong>38.1x</strong>, 較原 SVC 省 3x)</td>
        </tr>
      </table>
    </div>

    <!-- Paper Section V-C (Line 682) End-to-End Identification Latency -->
    <div class="scale-card" style="flex: 1; border-color: #2E7D32; background: #F1F8E9;">
      <div class="scale-title" style="color: #1B5E20; border-bottom-color: #A5D6A7;">
        <span>⚡ 論文實驗完整對齊 (二)：Section V-C (Line 682) 端到端辨識延遲 (CPD ➔ Output)</span>
        <span class="hw-tag c1">消除 2.7x 視窗延遲膨脹</span>
      </div>
      <table class="sc-tbl">
        <tr>
          <th>論文指定組態 (w, K)</th>
          <th>論文 PC 實測 (i7-10700)</th>
          <th>MCU Naive E2E</th>
          <th>★ 本研究 MCU Ours E2E</th>
          <th>vs. Naive 加速</th>
          <th>vs. 論文 PC 加速</th>
        </tr>
        <tr>
          <td><strong>(w = 31, K = 18)</strong></td>
          <td>20.175 ms</td>
          <td>1.631 ms</td>
          <td><strong>0.800 ms</strong> (144.0k cyc)</td>
          <td>2.04x</td>
          <td><strong>25.2x FASTER</strong></td>
        </tr>
        <tr>
          <td><strong>(w = 31, K = 100)</strong></td>
          <td>21.062 ms</td>
          <td>2.326 ms</td>
          <td><strong>0.810 ms</strong> (145.8k cyc)</td>
          <td>2.87x</td>
          <td><strong>26.0x FASTER</strong></td>
        </tr>
        <tr class="hl-row">
          <td><strong>★ (w = 91, K = 18)</strong></td>
          <td>54.433 ms (膨脹 2.7x!)</td>
          <td>1.830 ms</td>
          <td><strong>0.796 ms</strong> (視窗零膨脹!)</td>
          <td>2.30x</td>
          <td><strong>🚀 68.4x FASTER</strong></td>
        </tr>
        <tr class="hl-row">
          <td><strong>★ (w = 91, K = 100)</strong></td>
          <td>56.984 ms (膨脹 2.7x!)</td>
          <td>3.317 ms</td>
          <td><strong>0.820 ms</strong> (視窗零膨脹!)</td>
          <td>4.05x</td>
          <td><strong>🚀 69.5x FASTER</strong></td>
        </tr>
      </table>
    </div>
  </div>

</div>
</body>
</html>
"""

html_path = "/tmp/cpbw_system_diagram.html"
png_path = "/tmp/cpbw_system_diagram_raw.png"
out_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpbw_system_diagram.png")
artifact_img = os.path.abspath(os.path.join(os.path.dirname(__file__), "../docs/cpbw_system_diagram.png"))
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print("Rendering with headless Chrome...")
cmd = [
    "google-chrome",
    "--headless",
    "--disable-gpu",
    "--screenshot=" + png_path,
    "--window-size=2660,2200",
    "file://" + html_path
]
subprocess.run(cmd, check=True)

print("Cropping image...")
im = Image.open(png_path)
bg = Image.new(im.mode, im.size, (255, 255, 255))
diff = ImageChops.difference(im, bg)
bbox = diff.getbbox()
if bbox:
    pad = 16
    bbox = (max(0, bbox[0]-pad), max(0, bbox[1]-pad), min(im.width, bbox[2]+pad), min(im.height, bbox[3]+pad))
    cropped = im.crop(bbox)
    cropped.save(out_img, "PNG")
    os.makedirs(os.path.dirname(artifact_img), exist_ok=True)
    cropped.save(artifact_img, "PNG")
    print(f"Saved cropped image to {out_img} and {artifact_img}, size: {cropped.size}")
else:
    im.save(out_img, "PNG")
    print(f"Saved uncropped image to {out_img}, size: {im.size}")
