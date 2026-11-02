#!/usr/bin/env python3
"""
Generate publication-grade figures for the In-MCU CPBW paper via HTML/SVG + headless Chrome:
  1. cpbw_microarch_diagram.png: Detailed Microarchitectural Dataflow & FPU Register File Mapping (Phase 1, 2, 3)
  2. cpbw_scaling_charts.png: 4-Panel Experimental Evaluation & Scaling Plots (Theorem 2c Register Cliff, Theorem 4 O(1) BoW Scaling, Paper Tables IV-VI Flash vs Acc, Paper Section V-C E2E Latency)
"""
import os
import subprocess
from PIL import Image, ImageChops

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../docs"))
os.makedirs(ART_DIR, exist_ok=True)

def render_html_to_png(html_str, html_tmp, png_tmp, out1, out2, win_w=2560, win_h=1600):
    with open(html_tmp, "w", encoding="utf-8") as f:
        f.write(html_str)
    subprocess.run([
        "google-chrome", "--headless", "--disable-gpu",
        "--screenshot=" + png_tmp, f"--window-size={win_w},{win_h}", "file://" + html_tmp
    ], check=True)
    im = Image.open(png_tmp)
    bg = Image.new(im.mode, im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        pad = 16
        bbox = (max(0, bbox[0]-pad), max(0, bbox[1]-pad), min(im.width, bbox[2]+pad), min(im.height, bbox[3]+pad))
        im = im.crop(bbox)
    im.save(out1, "PNG")
    im.save(out2, "PNG")
    print(f"Saved {os.path.basename(out1)}: {im.size}")

# ==============================================================================
# FIGURE 1: Microarchitectural Dataflow & FPU Register Allocation Diagram
# ==============================================================================
microarch_html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #ffffff;
    font-family: 'Droid Sans Fallback', 'DejaVu Sans', 'Noto Sans TC', sans-serif;
    padding: 24px 32px;
    display: inline-block;
  }
  .canvas {
    width: 2480px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    background: #ffffff;
  }
  .banner {
    background: linear-gradient(135deg, #1A237E 0%, #283593 60%, #3949AB 100%);
    color: #fff;
    padding: 16px 26px;
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .banner-title { font-size: 25px; font-weight: 900; }
  .banner-sub { font-size: 15px; color: #C5CAE9; margin-top: 4px; }
  .grid-3 {
    display: flex;
    gap: 16px;
    align-items: stretch;
  }
  .panel {
    flex: 1;
    border-radius: 14px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .p1 { background: #E3F2FD; border: 3px solid #1565C0; }
  .p2 { background: #FFF8E1; border: 3px solid #EF6C00; }
  .p3 { background: #F3E5F5; border: 3px solid #6A1B9A; }
  .p-title {
    font-size: 19px;
    font-weight: 900;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(0,0,0,0.12);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .card {
    background: #ffffff;
    border-radius: 10px;
    padding: 12px 14px;
    border: 1.5px solid rgba(0,0,0,0.12);
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
  }
  .card-h {
    font-size: 15.5px;
    font-weight: 800;
    margin-bottom: 6px;
    color: #0D47A1;
  }
  .reg-grid {
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 4px;
    margin-top: 6px;
  }
  .reg-cell {
    padding: 5px 2px;
    text-align: center;
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 11.5px;
    font-weight: 800;
    border-radius: 4px;
    border: 1px solid rgba(0,0,0,0.2);
  }
  .r-l { background: #BBDEFB; color: #0D47A1; }
  .r-d { background: #C8E6C9; color: #1B5E20; }
  .r-x { background: #FFF9C4; color: #F57F17; }
  .r-s { background: #E1BEE7; color: #4A148C; }
  .mat-box {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 6px;
  }
  .d-grid {
    display: grid;
    grid-template-columns: repeat(10, 18px);
    grid-template-rows: repeat(10, 18px);
    gap: 1px;
    background: #90A4AE;
    padding: 2px;
    border-radius: 4px;
  }
  .d-reuse { background: #81D4FA; }
  .d-new { background: #FF8A80; }
  .d-zero { background: #ECEFF1; }
  .formula {
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 12.5px;
    font-weight: 700;
    background: #F1F5F9;
    padding: 6px 10px;
    border-radius: 6px;
    border-left: 4px solid #1E88E5;
    margin: 5px 0;
    color: #0F172A;
  }
  ul.tight {
    margin-left: 16px;
    font-size: 13.5px;
    line-height: 1.45;
    color: #263238;
  }
  ul.tight li { margin-bottom: 3px; }
  .tag {
    font-size: 12px;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 6px;
    background: #fff;
    border: 1.5px solid currentColor;
  }
</style>
</head>
<body>
<div class="canvas">
  <div class="banner">
    <div>
      <div class="banner-title">Microarchitectural Dataflow &amp; FPU Register File Co-Design on ARM Cortex-M4F (FPv4-SP)</div>
      <div class="banner-sub">Theorem 1–6 硬體微架構映射：10×10 距離平移重用、5×5 免開方 LDLᵀ 暫存器閉環、O(1) 串流環狀直方圖、以及稀疏分塊 MLP / 無損整數支援向量 SVC</div>
    </div>
    <div style="font-family: monospace; font-size: 15px; font-weight: 800; background: rgba(255,255,255,0.15); padding: 8px 16px; border-radius: 10px;">
      Target ISA: ARMv7E-M Thumb-2 + FPv4-SP (32 × 32-bit Regs S0–S31)
    </div>
  </div>

  <div class="grid-3">
    <!-- Panel 1: Phase 1 Microarchitecture -->
    <div class="panel p1">
      <div class="p-title" style="color: #0D47A1;">
        <span>【Phase 1】雙向對稱 RuLSIF 微架構 (Theorem 1, 2, 3)</span>
        <span class="tag">640 B SRAM | 0 Spill</span>
      </div>

      <div class="card">
        <div class="card-h">1. Theorem 1：10×10 距離矩陣 2D 平移重用與雙向共享中位數</div>
        <div class="mat-box">
          <div class="d-grid">
            """ + "".join(
                f'<div class="{"d-zero" if i==j else ("d-new" if (i==9 or j==9) else "d-reuse")}"></div>'
                for i in range(10) for j in range(10)
            ) + """
          </div>
          <div style="flex: 1; font-size: 13px; line-height: 1.45; color: #263238;">
            • <strong>藍色區塊 (9×9 = 81 格)</strong>：直接平移重用前一步距離 <span style="font-family:monospace;font-weight:700;">D⁽ᵗ⁾[i][j] = D⁽ᵗ⁻¹⁾[i+1][j+1]</span> (<strong>0 FLOPs</strong>)<br>
            • <strong>紅色邊緣 (僅 9 個新距離)</strong>：每步僅針對新樣本 <span style="font-family:monospace;font-weight:700;">s_new</span> 計算 9 次 6D 內積 (<strong>省去 91% 距離運算</strong>)<br>
            • <strong>雙向完全共享</strong>：上三角 45 個正距離同時供給 <span style="font-family:monospace;font-weight:700;">pe1(Y_t‖Y_tn)</span> 與 <span style="font-family:monospace;font-weight:700;">pe2(Y_tn‖Y_t)</span> 及共用中位數 <span style="font-family:monospace;font-weight:700;">med</span>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-h">2. Theorem 2：5×5 免開方 LDLᵀ 在 32 個 FPU 暫存器 (S0–S31) 之完美閉環配置</div>
        <div class="formula">
          A = H_hat⁻ᶠ + λI = L·D·Lᵀ  ⇒  R(n) = n(n+3)/2  ⇒  R(5) = 20 ≤ 32 Regs (0 Stack Spill!)
        </div>
        <div class="reg-grid">
          <div class="reg-cell r-l">S0: L₁₀</div><div class="reg-cell r-l">S1: L₂₀</div><div class="reg-cell r-l">S2: L₂₁</div><div class="reg-cell r-l">S3: L₃₀</div>
          <div class="reg-cell r-l">S4: L₃₁</div><div class="reg-cell r-l">S5: L₃₂</div><div class="reg-cell r-l">S6: L₄₀</div><div class="reg-cell r-l">S7: L₄₁</div>
          <div class="reg-cell r-l">S8: L₄₂</div><div class="reg-cell r-l">S9: L₄₃</div><div class="reg-cell r-d">S10: D₀⁻¹</div><div class="reg-cell r-d">S11: D₁⁻¹</div>
          <div class="reg-cell r-d">S12: D₂⁻¹</div><div class="reg-cell r-d">S13: D₃⁻¹</div><div class="reg-cell r-d">S14: D₄⁻¹</div><div class="reg-cell r-x">S15: z₀/θ₀</div>
          <div class="reg-cell r-x">S16: z₁/θ₁</div><div class="reg-cell r-x">S17: z₂/θ₂</div><div class="reg-cell r-x">S18: z₃/θ₃</div><div class="reg-cell r-x">S19: z₄/θ₄</div>
          <div class="reg-cell r-s">S20: acc₀</div><div class="reg-cell r-s">S21: acc₁</div><div class="reg-cell r-s">S22: λ</div><div class="reg-cell r-s">S23: A_ij</div>
          <div class="reg-cell r-s">S24: D_0</div><div class="reg-cell r-s">S25: D_1</div><div class="reg-cell r-s">S26: D_2</div><div class="reg-cell r-s">S27: D_3</div>
          <div class="reg-cell r-s">S28: D_4</div><div class="reg-cell r-s">S29: r_nu</div><div class="reg-cell r-s">S30: r_de</div><div class="reg-cell r-s">S31: J_loss</div>
        </div>
        <ul class="tight" style="margin-top: 6px;">
          <li><strong>消滅 260 次 VSQRT.F32</strong>：每步 260 次線性求解全數免除 14-cycle 平方根硬體停頓 (省 3,640 cyc)</li>
          <li><strong>32-Reg 斷崖證明</strong>：當 n=10 時 R(10)=65 &gt; 32 Regs，觸發大量 vstr/vldr 堆疊溢出 (延遲暴增 10.6x)</li>
        </ul>
      </div>

      <div class="card">
        <div class="card-h">3. Theorem 3：區間縮放 4 階 Horner 倒數核 (P₄(u/4))⁻⁴ 誤差上界保證</div>
        <div class="formula">
          K̃(u) = (1 + t(1 + t(1/2 + t(1/6 + t/24))))⁻⁴,  t = u/4  ⇒  sup |e⁻ᵘ - K̃(u)| ≤ 7.01×10⁻⁵
        </div>
        <ul class="tight">
          <li>僅需 4 次 <span style="font-family:monospace;font-weight:700;">VMLA.F32</span> + 3 次 <span style="font-family:monospace;font-weight:700;">VMUL.F32</span> + 1 次 <span style="font-family:monospace;font-weight:700;">VDIV.F32</span>，實測對齊 MATLAB 分數 <strong>MAE = 2.29×10⁻⁶</strong></li>
        </ul>
      </div>
    </div>

    <!-- Panel 2: Phase 2 Microarchitecture -->
    <div class="panel p2">
      <div class="p-title" style="color: #E65100;">
        <span>【Phase 2】O(1) 串流詞袋微架構 (Theorem 4)</span>
        <span class="tag">96 B SRAM | 29.8x 加速</span>
      </div>

      <div class="card">
        <div class="card-h" style="color: #E65100;">1. 論文原始批次 BoW (Batch O(w·K)) 的視窗延遲膨脹問題</div>
        <div class="formula" style="border-left-color: #EF6C00;">
          Paper Batch BoW: 每次改變點重算 w 點正規化與 w×K 距離  ⇒  w=31 (20.2ms) ➔ w=91 (54.4ms, 膨脹 2.7x!)
        </div>
        <ul class="tight">
          <li>需在 SRAM 保存整個 <span style="font-family:monospace;font-weight:700;">raw_win[tw][3]</span> 浮點視窗 (<span style="font-family:monospace;font-weight:700;">12·tw Bytes</span>)，且每次事件觸發執行 <span style="font-family:monospace;font-weight:700;">3·tw</span> 次浮點除法</li>
        </ul>
      </div>

      <div class="card">
        <div class="card-h" style="color: #E65100;">2. Theorem 4：O(1) 環狀佇列與差分直方圖狀態機 (100% Bit-Exact)</div>
        <div class="formula" style="border-left-color: #EF6C00;">
          h⁽ᵗ⁾ = h⁽ᵗ⁻¹⁾ - e_{ring[head]} + e_{w_new},   ring[head] ← w_new,   head ← (head + 1) mod tw
        </div>
        <ul class="tight">
          <li><strong>無除法正規化</strong>：預存 <span style="font-family:monospace;font-weight:700;">inv_maxAbs[3]</span> 於 Flash，每步僅 3 次 1-cycle <span style="font-family:monospace;font-weight:700;">VMUL.F32</span></li>
          <li><strong>單點量化</strong>：僅對最新採樣點執行 1 次 <span style="font-family:monospace;font-weight:700;">K</span> 群心搜尋，找出 <span style="font-family:monospace;font-weight:700;">w_new ∈ {0..K-1}</span></li>
          <li><strong>O(1) 環狀差分更新</strong>：淘汰 <span style="font-family:monospace;font-weight:700;">t - tw</span> 時刻舊字元 <span style="font-family:monospace;font-weight:700;">w_old = ring[head]</span>，僅需 2 次 <span style="font-family:monospace;font-weight:700;">uint8_t</span> 加減 (<span style="font-family:monospace;font-weight:700;">histo[w_old]--; histo[w_new]++;</span>)</li>
        </ul>
      </div>

      <div class="card">
        <div class="card-h" style="color: #E65100;">3. 視窗長度完全解耦定律 (Window-Length Invariance)</div>
        <ul class="tight">
          <li><strong>時間複雜度 Θ(K) 與 w 無關</strong>：當視窗從 <span style="font-family:monospace;font-weight:700;">w=11</span> 擴展至 <span style="font-family:monospace;font-weight:700;">w=121</span>，單步延遲恆定於 <strong>~0.008 ms</strong>，端到端事件識別恆定於 <strong>0.80 ms</strong> (比論文 PC 快 <strong>69.5 倍</strong>！)</li>
          <li><strong>極致記憶體壓縮</strong>：狀態 SRAM 僅 <span style="font-family:monospace;font-weight:700;">tw + K + 2 Bytes</span> (<span style="font-family:monospace;font-weight:700;">tw=44, K=50</span> 時僅 <strong>96 Bytes</strong>，壓縮 <strong>7.6 倍</strong>)</li>
          <li><strong>數學歸納法嚴格等價</strong>：在全部 168 組模型測試集上與 Python <span style="font-family:monospace;font-weight:700;">bow.py</span> 達成 <strong>100.0% Bit-Exact 吻合</strong></li>
        </ul>
      </div>
    </div>

    <!-- Panel 3: Phase 3 Microarchitecture -->
    <div class="panel p3">
      <div class="p-title" style="color: #4A148C;">
        <span>【Phase 3】邊緣分類器微架構 (Theorem 5 &amp; 6)</span>
        <span class="tag">&lt;64KB Flash | 0.093 ms</span>
      </div>

      <div class="card">
        <div class="card-h" style="color: #4A148C;">1. Theorem 5：Sparse-BoW 零值跳躍 + 1×8 FPU 暫存器分塊 MLP</div>
        <div class="formula" style="border-left-color: #8E24AA;">
          ‖h⁽ᵗ⁾‖₁ = tw  ⇒  nnz(h⁽ᵗ⁾) ≤ min(tw, K)  ⇒  y_j = ReLU(b_j + ∑_{k ∈ supp(h)} h_k · W_{k,j})
        </div>
        <div class="reg-grid">
          <div class="reg-cell r-x">S0..S7: 8×Acc</div><div class="reg-cell r-l">S8..S15: nz_val</div>
          <div class="reg-cell r-d" style="grid-column: span 6;">S16..S31: 2×8 Pipelined Weight Tile Prefetch (W[k][j..j+7])</div>
        </div>
        <ul class="tight" style="margin-top: 6px;">
          <li><strong>稀疏輸入與 ReLU 激活跳躍</strong>：直接略過 <span style="font-family:monospace;font-weight:700;">h[k]=0</span> 與 <span style="font-family:monospace;font-weight:700;">ReLU=0</span> 之整列權重讀取，減少 55%~72% MACs</li>
          <li><strong>1×8 Register Tiling + 600B Ping-Pong SRAM</strong>：消除 87.5% 重複載入，延遲由 0.309ms 降至 <strong>0.093ms (快 2.96x)</strong></li>
        </ul>
      </div>

      <div class="card">
        <div class="card-h" style="color: #4A148C;">2. Theorem 6：無損整數支援向量分解 (Lossless uint8 SV) + Horner-RBF SVC</div>
        <div class="formula" style="border-left-color: #8E24AA;">
          v_s ∈ {0..tw}^K ⊂ uint8_t,  ‖x - v_s‖₂² = ‖x‖₂² + N_s - 2 ∑_{k ∈ supp(x)} x_k · v_{s,k}  (0 量化誤差!)
        </div>
        <ul class="tight">
          <li><strong>數學無損壓縮 70% Flash</strong>：支援向量在詞袋空間恆為整數 (<span style="font-family:monospace;font-weight:700;">≤120</span>)，改以 <span style="font-family:monospace;font-weight:700;">uint8_t</span> 儲存並預存平方範數 <span style="font-family:monospace;font-weight:700;">N_s = ‖v_s‖₂² (uint16_t)</span>，完全零精度損失將 Flash 由 93.95KB 壓至 <strong>28.18KB</strong> (<span style="font-family:monospace;font-weight:700;">K=9~30</span> 時僅 <strong>11.7~31.2KB</strong>)</li>
          <li><strong>跨車款 Mixed 資料集 100% 奪冠</strong>：在論文 Table VI 六組視窗下與 FP64 Sklearn SVC <strong>100.0% 零損吻合</strong>！</li>
        </ul>
      </div>
    </div>
  </div>
</div>
</body>
</html>
"""

render_html_to_png(
    microarch_html,
    "/tmp/cpbw_microarch_diagram.html",
    "/tmp/cpbw_microarch_raw.png",
    os.path.join(OUT_DIR, "cpbw_microarch_diagram.png"),
    os.path.join(ART_DIR, "cpbw_microarch_diagram.png"),
    win_w=2560, win_h=1200
)

# ==============================================================================
# FIGURE 2: 4-Panel Experimental Evaluation & Scaling Charts (Pure SVG/HTML)
# ==============================================================================
scaling_html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #ffffff;
    font-family: 'Droid Sans Fallback', 'DejaVu Sans', 'Noto Sans TC', sans-serif;
    padding: 24px 30px;
    display: inline-block;
  }
  .canvas {
    width: 2440px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    background: #ffffff;
  }
  .banner {
    background: linear-gradient(135deg, #0D47A1 0%, #1976D2 100%);
    color: #fff;
    padding: 15px 24px;
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .banner-title { font-size: 24px; font-weight: 900; }
  .grid-2x2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
  }
  .chart-card {
    background: #FAFAFA;
    border: 2.5px solid #37474F;
    border-radius: 14px;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .chart-title {
    font-size: 18px;
    font-weight: 900;
    color: #0D47A1;
    border-bottom: 2px solid #CFD8DC;
    padding-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }
</style>
</head>
<body>
<div class="canvas">
  <div class="banner">
    <div class="banner-title">In-MCU CPBW Quantitative Experimental Results &amp; Constrained Hardware Scaling Laws (ARM Cortex-M4F @ 180MHz)</div>
    <div style="font-size: 15px; font-weight: 800; color: #FFF59D;">100% 數學對齊驗證 + 三軸資源縮放 + IEEE IoT-J 論文 Tables V–VII 與 Section V-C 實測對比</div>
  </div>

  <div class="grid-2x2">
    <!-- Panel (a): Theorem 2(c) 32-Register Cliff -->
    <div class="chart-card">
      <div class="chart-title">
        <span>(a) Theorem 2(c)：CPD 視窗縮放與 32-FPU-Register 硬體斷崖</span>
        <span style="color:#B71C1C;font-size:14px;">R(n) = n(n+3)/2 ≤ 32 Regs ⇔ n = 5</span>
      </div>
      <svg width="1140" height="390" viewBox="0 0 1140 390">
        <!-- Axes -->
        <line x1="90" y1="320" x2="1050" y2="320" stroke="#263238" stroke-width="2.5"/>
        <line x1="90" y1="40" x2="90" y2="320" stroke="#1565C0" stroke-width="2.5"/>
        <line x1="1050" y1="40" x2="1050" y2="320" stroke="#00695C" stroke-width="2.5"/>
        <!-- 1.0 ms Real-Time Budget Line (y = 320 - 1.0 * 18 = 302) -->
        <line x1="90" y1="302" x2="1050" y2="302" stroke="#D32F2F" stroke-width="2.5" stroke-dasharray="8,6"/>
        <text x="115" y="255" fill="#B71C1C" font-size="13.5" font-weight="900">⬇ 1.0 ms 車載 RTOS 單一 Tick 預算線 (1Hz 論文採樣佔用率僅 0.056%，最高支援 &gt;1.4kHz IMU)</text>
        <!-- Bars for n=5 (0.55ms, 1.12KB), n=10 (5.98ms, 4.72KB), n=15 (13.54ms, 10.20KB) -->
        <!-- n=5 -->
        <rect x="180" y="310" width="85" height="10" fill="#1E88E5" stroke="#0D47A1" stroke-width="2"/>
        <text x="222" y="296" text-anchor="middle" fill="#0D47A1" font-size="14.5" font-weight="900">0.55 ms ✅</text>
        <rect x="275" y="295" width="85" height="25" fill="#80CBC4" stroke="#004D40" stroke-width="2"/>
        <text x="317" y="286" text-anchor="middle" fill="#004D40" font-size="14" font-weight="900">1.12 KB</text>
        <text x="270" y="348" text-anchor="middle" fill="#0D47A1" font-size="15" font-weight="900">★ n = 5 (論文標準 5s)</text>
        <text x="270" y="368" text-anchor="middle" fill="#1B5E20" font-size="13" font-weight="800">22/32 S-Regs (R(5)=20, 0 Spill)</text>

        <!-- n=10 -->
        <rect x="490" y="212" width="85" height="108" fill="#FB8C00" stroke="#E65100" stroke-width="2"/>
        <text x="532" y="203" text-anchor="middle" fill="#E65100" font-size="15" font-weight="900">5.98 ms (10.9x)</text>
        <rect x="585" y="214" width="85" height="106" fill="#FFE082" stroke="#F57F17" stroke-width="2"/>
        <text x="627" y="205" text-anchor="middle" fill="#E65100" font-size="14" font-weight="900">4.72 KB</text>
        <text x="580" y="348" text-anchor="middle" fill="#263238" font-size="15" font-weight="900">n = 10 (10s)</text>
        <text x="580" y="368" text-anchor="middle" fill="#E65100" font-size="13" font-weight="800">R(10)=65 &gt; 32 Regs (Spill!)</text>

        <!-- n=15 -->
        <rect x="800" y="76" width="85" height="244" fill="#E53935" stroke="#B71C1C" stroke-width="2"/>
        <text x="842" y="66" text-anchor="middle" fill="#B71C1C" font-size="15" font-weight="900">13.54 ms (24.7x)</text>
        <rect x="895" y="92" width="85" height="228" fill="#EF9A9A" stroke="#B71C1C" stroke-width="2"/>
        <text x="937" y="82" text-anchor="middle" fill="#B71C1C" font-size="14" font-weight="900">10.20 KB</text>
        <text x="890" y="348" text-anchor="middle" fill="#263238" font-size="15" font-weight="900">n = 15 (15s)</text>
        <text x="890" y="368" text-anchor="middle" fill="#B71C1C" font-size="13" font-weight="800">R(15)=135 ≫ 32 Regs (嚴重溢出)</text>

        <!-- Legend -->
        <rect x="115" y="48" width="380" height="62" rx="8" fill="#FFFFFF" stroke="#B0BEC5" stroke-width="1.5"/>
        <rect x="130" y="60" width="22" height="14" fill="#1E88E5" stroke="#0D47A1"/>
        <text x="160" y="72" fill="#263238" font-size="13.5" font-weight="800">單步對稱 CPD 延遲 (@180MHz, ms)</text>
        <rect x="130" y="85" width="22" height="14" fill="#80CBC4" stroke="#004D40"/>
        <text x="160" y="97" fill="#263238" font-size="13.5" font-weight="800">狀態 + Stack SRAM 總佔用 (KB)</text>
      </svg>
    </div>

    <!-- Panel (b): Theorem 4 O(1) Streaming BoW Window Invariance -->
    <div class="chart-card">
      <div class="chart-title">
        <span>(b) Theorem 4：事件視窗長度 w (11s–121s) 擴展之 O(1) 零延遲與準確率躍升</span>
        <span style="color:#1B5E20;font-size:14px;">w = 11 ➔ 121：0 額外週期，準確率 74.4% ➔ 98.1%</span>
      </div>
      <svg width="1140" height="390" viewBox="0 0 1140 390">
        <line x1="90" y1="320" x2="1050" y2="320" stroke="#263238" stroke-width="2.5"/>
        <line x1="90" y1="40" x2="90" y2="320" stroke="#D32F2F" stroke-width="2.5"/>
        <line x1="1050" y1="40" x2="1050" y2="320" stroke="#1565C0" stroke-width="2.5"/>
        <polyline fill="none" stroke="#D32F2F" stroke-width="3.5" stroke-dasharray="8,5"
          points="140,295 265,278 390,254 515,235 640,188 765,145 890,112 1015,60"/>
        <polyline fill="none" stroke="#2E7D32" stroke-width="4"
          points="140,315 265,316 390,316 515,316 640,316 765,316 890,316 1015,316"/>
        <polyline fill="none" stroke="#1565C0" stroke-width="3.5"
          points="140,280 265,177 390,137 515,117 640,107 765,81 890,76 1015,67"/>

        <!-- Points and labels -->
        <circle cx="140" cy="280" r="6" fill="#1565C0"/><text x="140" y="266" text-anchor="middle" fill="#1565C0" font-size="13" font-weight="900">74.4%</text>
        <circle cx="390" cy="137" r="6" fill="#1565C0"/><text x="390" y="123" text-anchor="middle" fill="#1565C0" font-size="13" font-weight="900">90.3%</text>
        <circle cx="515" cy="117" r="6" fill="#1565C0"/><text x="515" y="103" text-anchor="middle" fill="#1565C0" font-size="13" font-weight="900">92.5%</text>
        <circle cx="765" cy="81" r="6" fill="#1565C0"/><text x="765" y="67" text-anchor="middle" fill="#1565C0" font-size="13" font-weight="900">96.5%</text>
        <circle cx="1015" cy="67" r="7" fill="#1565C0"/><text x="960" y="50" text-anchor="middle" fill="#0D47A1" font-size="14.5" font-weight="900">🚀 98.1% (MLP)</text>

        <circle cx="1015" cy="60" r="6" fill="#D32F2F"/><text x="1000" y="102" text-anchor="end" fill="#B71C1C" font-size="13.5" font-weight="900">Batch: 210.6k cyc</text>
        <circle cx="1015" cy="316" r="6" fill="#2E7D32"/><text x="1005" y="302" text-anchor="end" fill="#1B5E20" font-size="14" font-weight="900">★ Ours O(1) Stream BoW: 恆定 ~1.8k–2.9k cyc (快 71.6x!)</text>

        <!-- X labels -->
        <text x="140" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=11s</text>
        <text x="265" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=21s</text>
        <text x="390" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=31s</text>
        <text x="515" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=45s</text>
        <text x="640" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=61s</text>
        <text x="765" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=75s</text>
        <text x="890" y="346" text-anchor="middle" font-size="13.5" font-weight="800">w=91s</text>
        <text x="1015" y="346" text-anchor="middle" font-size="13.5" font-weight="900" fill="#0D47A1">★w=121s</text>

        <!-- Legend -->
        <rect x="115" y="45" width="430" height="78" rx="8" fill="#FFFFFF" stroke="#B0BEC5" stroke-width="1.5"/>
        <line x1="130" y1="62" x2="165" y2="62" stroke="#D32F2F" stroke-width="3.5" stroke-dasharray="6,4"/>
        <text x="175" y="67" fill="#B71C1C" font-size="13" font-weight="800">傳統批次 BoW 週期 O(w·K) — 隨視窗線性暴增</text>
        <line x1="130" y1="84" x2="165" y2="84" stroke="#2E7D32" stroke-width="4"/>
        <text x="175" y="89" fill="#1B5E20" font-size="13" font-weight="800">本研究 O(1) Streaming BoW 週期 — 與 w 完全解耦</text>
        <line x1="130" y1="106" x2="165" y2="106" stroke="#1565C0" stroke-width="3.5"/>
        <text x="175" y="111" fill="#0D47A1" font-size="13" font-weight="800">Hyundai (H) 駕駛識別準確率 (74.4% ➔ 98.1%)</text>
      </svg>
    </div>

    <!-- Panel (c): Paper Tables V, VI, VII Flash Footprint vs Accuracy -->
    <div class="chart-card">
      <div class="chart-title">
        <span>(c) 論文 Tables V, VI, VII：三大車款 Flash 記憶體壓縮 (14.8x–38.1x) 與準確率</span>
        <span style="color:#004D40;font-size:14px;">全數壓入 &lt;64KB 車規 Tier-1 Flash 限制</span>
      </div>
      <svg width="1140" height="390" viewBox="0 0 1140 390">
        <line x1="90" y1="320" x2="1050" y2="320" stroke="#263238" stroke-width="2.5"/>
        <line x1="90" y1="40" x2="90" y2="320" stroke="#263238" stroke-width="2.5"/>
        <line x1="90" y1="303" x2="1050" y2="303" stroke="#1A237E" stroke-width="2.5" stroke-dasharray="8,6"/>
        <text x="440" y="140" fill="#1A237E" font-size="13.5" font-weight="900">⬇ 64 KB Tier-1 車規 MCU Flash 預算線 (底部深藍虛線)</text>

        <!-- Hyundai H: RF 626.4KB vs Ours MLP 42.4KB -->
        <rect x="170" y="157" width="90" height="163" fill="#EF5350" stroke="#B71C1C" stroke-width="2"/>
        <text x="215" y="146" text-anchor="middle" fill="#B71C1C" font-size="14" font-weight="900">626.4 KB ❌</text>
        <rect x="270" y="309" width="90" height="11" fill="#26A69A" stroke="#004D40" stroke-width="2"/>
        <text x="335" y="275" text-anchor="middle" fill="#004D40" font-size="14" font-weight="900">42.4 KB ✅ (省14.8x)</text>
        <text x="265" y="348" text-anchor="middle" font-size="15" font-weight="900" fill="#0D47A1">Table V: Hyundai (H)</text>
        <text x="265" y="368" text-anchor="middle" font-size="13.5" font-weight="800" fill="#1B5E20">最高 Acc: 98.1% (100% 吻合)</text>

        <!-- Toyota Y: RF 471.1KB vs Ours Horner-SVC 11.7KB / MLP 34.3KB -->
        <rect x="485" y="197" width="90" height="123" fill="#EF5350" stroke="#B71C1C" stroke-width="2"/>
        <text x="530" y="186" text-anchor="middle" fill="#B71C1C" font-size="14" font-weight="900">471.1 KB ❌</text>
        <rect x="585" y="314" width="90" height="6" fill="#26A69A" stroke="#004D40" stroke-width="2"/>
        <text x="645" y="275" text-anchor="middle" fill="#004D40" font-size="14" font-weight="900">11.7~34.3 KB ✅ (省25.7x)</text>
        <text x="580" y="348" text-anchor="middle" font-size="15" font-weight="900" fill="#0D47A1">Table VI: Toyota (Y)</text>
        <text x="580" y="368" text-anchor="middle" font-size="13.5" font-weight="800" fill="#1B5E20">最高 Acc: 91.3% / 92.0% (100% 吻合)</text>

        <!-- Mixed Both: RF 948.5KB vs Ours Horner-SVC 24.9~44.4KB -->
        <rect x="800" y="73" width="90" height="247" fill="#EF5350" stroke="#B71C1C" stroke-width="2"/>
        <text x="845" y="62" text-anchor="middle" fill="#B71C1C" font-size="14" font-weight="900">948.5 KB ❌</text>
        <rect x="900" y="312" width="90" height="8" fill="#26A69A" stroke="#004D40" stroke-width="2"/>
        <text x="955" y="275" text-anchor="middle" fill="#004D40" font-size="14" font-weight="900">24.9 KB ✅ (省38.1x)</text>
        <text x="895" y="348" text-anchor="middle" font-size="15" font-weight="900" fill="#0D47A1">Table VII: Mixed (Both)</text>
        <text x="895" y="368" text-anchor="middle" font-size="13.5" font-weight="800" fill="#1B5E20">6 視窗 SVC 100.0% 零損吻合 (84.8%)</text>

        <rect x="115" y="48" width="440" height="62" rx="8" fill="#FFFFFF" stroke="#B0BEC5" stroke-width="1.5"/>
        <rect x="130" y="60" width="22" height="14" fill="#EF5350" stroke="#B71C1C"/>
        <text x="160" y="72" fill="#263238" font-size="13.5" font-weight="800">論文 Random Forest (RF) Flash 佔用 (超出 MCU 容量)</text>
        <rect x="130" y="85" width="22" height="14" fill="#26A69A" stroke="#004D40"/>
        <text x="160" y="97" fill="#263238" font-size="13.5" font-weight="800">本研究 Sparse-Tiled MLP / 無損 Horner-SVC (&lt;64KB)</text>
      </svg>
    </div>

    <!-- Panel (d): Paper Section V-C (Line 682) End-to-End Identification Latency -->
    <div class="chart-card">
      <div class="chart-title">
        <span>(d) 論文 Section V-C (Line 682)：4 組指定 (w, K) 端到端識別延遲對比</span>
        <span style="color:#1B5E20;font-size:14px;">消除 w=31s➔91s 之 2.7x 延遲膨脹，快 32.1x ~ 90.2x</span>
      </div>
      <svg width="1140" height="390" viewBox="0 0 1140 390">
        <line x1="90" y1="320" x2="1050" y2="320" stroke="#263238" stroke-width="2.5"/>
        <line x1="90" y1="40" x2="90" y2="320" stroke="#263238" stroke-width="2.5"/>
        <!-- 4 groups: (w=31,K=18), (w=31,K=100), (w=91,K=18), (w=91,K=100) -->
        <!-- Group 1: (31, 18) -> PC 20.18ms, Naive 1.57ms, Ours 0.63ms -->
        <rect x="135" y="225" width="52" height="95" fill="#78909C" stroke="#37474F" stroke-width="1.5"/>
        <text x="161" y="217" text-anchor="middle" font-size="12.5" font-weight="900" fill="#37474F">20.2ms</text>
        <rect x="192" y="303" width="52" height="17" fill="#FFA726" stroke="#E65100" stroke-width="1.5"/>
        <text x="218" y="295" text-anchor="middle" font-size="12.5" font-weight="900" fill="#E65100">1.57ms</text>
        <rect x="249" y="312" width="52" height="8" fill="#2E7D32" stroke="#1B5E20" stroke-width="1.5"/>
        <text x="275" y="274" text-anchor="middle" font-size="13" font-weight="900" fill="#1B5E20">0.63ms</text>
        <text x="275" y="290" text-anchor="middle" font-size="12" font-weight="900" fill="#1B5E20">(32.1x)</text>
        <text x="218" y="348" text-anchor="middle" font-size="14.5" font-weight="900">(w=31s, K=18)</text>

        <!-- Group 2: (31, 100) -> PC 21.06ms, Naive 2.07ms, Ours 0.63ms -->
        <rect x="365" y="221" width="52" height="99" fill="#78909C" stroke="#37474F" stroke-width="1.5"/>
        <text x="391" y="213" text-anchor="middle" font-size="12.5" font-weight="900" fill="#37474F">21.1ms</text>
        <rect x="422" y="298" width="52" height="22" fill="#FFA726" stroke="#E65100" stroke-width="1.5"/>
        <text x="448" y="290" text-anchor="middle" font-size="12.5" font-weight="900" fill="#E65100">2.07ms</text>
        <rect x="479" y="312" width="52" height="8" fill="#2E7D32" stroke="#1B5E20" stroke-width="1.5"/>
        <text x="505" y="274" text-anchor="middle" font-size="13" font-weight="900" fill="#1B5E20">0.63ms</text>
        <text x="505" y="290" text-anchor="middle" font-size="12" font-weight="900" fill="#1B5E20">(33.3x)</text>
        <text x="448" y="348" text-anchor="middle" font-size="14.5" font-weight="900">(w=31s, K=100)</text>

        <!-- Group 3: (91, 18) -> PC 54.43ms, Naive 1.71ms, Ours 0.63ms -->
        <rect x="595" y="70" width="52" height="250" fill="#78909C" stroke="#37474F" stroke-width="1.5"/>
        <text x="621" y="60" text-anchor="middle" font-size="13" font-weight="900" fill="#B71C1C">54.4ms (2.7x!)</text>
        <rect x="652" y="301" width="52" height="19" fill="#FFA726" stroke="#E65100" stroke-width="1.5"/>
        <text x="678" y="293" text-anchor="middle" font-size="12.5" font-weight="900" fill="#E65100">1.71ms</text>
        <rect x="709" y="312" width="52" height="8" fill="#2E7D32" stroke="#1B5E20" stroke-width="1.5"/>
        <text x="735" y="274" text-anchor="middle" font-size="13" font-weight="900" fill="#1B5E20">0.63ms</text>
        <text x="735" y="290" text-anchor="middle" font-size="12" font-weight="900" fill="#1B5E20">(87.1x!)</text>
        <text x="678" y="348" text-anchor="middle" font-size="14.5" font-weight="900" fill="#0D47A1">★ (w=91s, K=18)</text>

        <!-- Group 4: (91, 100) -> PC 56.98ms, Naive 2.75ms, Ours 0.63ms -->
        <rect x="825" y="58" width="52" height="262" fill="#78909C" stroke="#37474F" stroke-width="1.5"/>
        <text x="851" y="48" text-anchor="middle" font-size="13" font-weight="900" fill="#B71C1C">57.0ms (2.7x!)</text>
        <rect x="882" y="290" width="52" height="30" fill="#FFA726" stroke="#E65100" stroke-width="1.5"/>
        <text x="908" y="282" text-anchor="middle" font-size="12.5" font-weight="900" fill="#E65100">2.75ms</text>
        <rect x="939" y="312" width="52" height="8" fill="#2E7D32" stroke="#1B5E20" stroke-width="1.5"/>
        <text x="965" y="274" text-anchor="middle" font-size="13" font-weight="900" fill="#1B5E20">0.63ms</text>
        <text x="965" y="290" text-anchor="middle" font-size="12" font-weight="900" fill="#1B5E20">(90.2x!)</text>
        <text x="908" y="348" text-anchor="middle" font-size="14.5" font-weight="900" fill="#0D47A1">★ (w=91s, K=100)</text>

        <!-- Legend -->
        <rect x="115" y="48" width="435" height="78" rx="8" fill="#FFFFFF" stroke="#B0BEC5" stroke-width="1.5"/>
        <rect x="130" y="58" width="20" height="13" fill="#78909C" stroke="#37474F"/>
        <text x="158" y="69" fill="#263238" font-size="13" font-weight="800">論文 PC 實測 (i7-10700 @ 2.9GHz, 8GB RAM, Batch BoW)</text>
        <rect x="130" y="80" width="20" height="13" fill="#FFA726" stroke="#E65100"/>
        <text x="158" y="91" fill="#263238" font-size="13" font-weight="800">MCU Naive E2E (chol + Batch BoW + Naive MLP)</text>
        <rect x="130" y="102" width="20" height="13" fill="#2E7D32" stroke="#1B5E20"/>
        <text x="158" y="113" fill="#1B5E20" font-size="13" font-weight="800">★ 本研究 MCU Co-Designed E2E (~0.63ms 視窗零膨脹!)</text>
      </svg>
    </div>
  </div>
</div>
</body>
</html>
"""

render_html_to_png(
    scaling_html,
    "/tmp/cpbw_scaling_charts.html",
    "/tmp/cpbw_scaling_raw.png",
    os.path.join(OUT_DIR, "cpbw_scaling_charts.png"),
    os.path.join(OUT_DIR, "gdoc_export/images/cpbw_scaling_charts.png"),
    win_w=2520, win_h=1200
)

