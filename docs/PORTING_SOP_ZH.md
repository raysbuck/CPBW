# In-MCU CPBW 系統設定、無損模型封裝、8 大數學閉合解與實機遠端燒錄完整標準作業程序 (Complete Configuration & Porting SOP)

![In-MCU CPBW M5Stack ATOM Matrix v1.1 Complete System Design Diagram](atom_v11_system_design_diagram.png)

本文件（[`<REPO_ROOT>/PORTING_SOP_ZH.md`](../PORTING_SOP_ZH.md)）完整記錄 **In-MCU CPBW 帶外（Out-of-Band, OOB）自駕物理層安全監測與駕駛身分辨識系統** 在 `M5Stack ATOM Matrix v1.1 (ESP32-PICO-D4 @ 240 MHz)` 上的 **所有軟硬體設定方法、編譯配置、模型無損壓縮設定、問題定義 (Problem Formulation) 與 8 大數學 Closed-Form 推導邏輯、跨機遠端燒錄流程、即時 Log 監控與簡報／架構圖自動更新方法**。

---

## 一、專案目錄結構與核心設定檔總覽

```text
porting_test_suite/
├── PORTING_SOP_ZH.md                        # 本文件：全系統設定、編譯、模型封裝、燒錄與驗證完整 SOP
├── atom_v11_system_design_diagram.png       # 4 層式軟硬體系統架構設計圖 (HW Resources + SW Algorithms)
├── atom_v11_algorithm_flowchart.png         # CPBW 四階段演算法與雙軌算子 (Track A vs. Track B) 流程圖
├── generate_atom_system_design_diagram.py   # 自動渲染高解析度系統設計圖腳本 (Headless Chrome)
├── generate_algorithm_flowchart.py          # 自動渲染演算法流程圖腳本 (Headless Chrome)
├── flash_and_test_local.sh                  # 本機 (Mac/Linux) 一鍵燒錄、4 階段測試與即時監控腳本
├── real_hardware_test_report.log            # M5Stack ATOM Matrix v1.1 實機 4 階段基準測試完整報告
├── matlab_loop_live_output.log              # 實機連續運行 5 趟 H_testing 即時遙測紀錄 (背景 Daemon 持續寫入)
├── Makefile                                 # 頂層一鍵建置與測試 (PC Digital-Twin + ARM Cortex-M4F + ESP32)
├── pylibs/                                  # 內建免安裝純 Python 套件 (esptool + pyserial + intelhex)
├── esp32_atom_matrix_v11/                   # [實機韌體目錄] M5Stack ATOM Matrix v1.1 (ESP32-PICO-D4)
│   ├── platformio.ini                       # PlatformIO 核心編譯設定檔 (huge_app.csv, 240MHz, -O3)
│   ├── atom_matrix_v11.ino                  # 主韌體 (狀態機、I2C1 BMI270、WS2812C LED、UART/BLE 遙測)
│   ├── cpbw_atom_v11_engine.h               # 雙軌推論引擎 (Track A 原模型無損推論 + Track B Theorems 1–4 & A–D)
│   ├── unit_test_atomic_modules.h           # 原子算子單元測試模組
│   ├── cpbw_full_h_testing.h                # 100% 原始 H_testing 5 趟完整三軸測資 (7,682 點 / 7,467 步 / 318 CPs)
│   ├── cpbw_weights.h                       # Track A：Python H_44_50.pkl 四大原模型無損封裝權重 (783.0 KB Flash)
│   ├── ads_1000hr_weights.h                 # Track B：Theorems A–D 算子坍縮閉合解權重 (僅 6.90 KB Flash)
│   ├── firmware_0x10000.bin                 # 編譯後之單獨 App 韌體映像檔 (燒錄位址 0x10000)
│   └── atom_matrix_v11_merged_0x0.bin       # 含 Bootloader + Partition Table 之完整 4MB 映像檔 (0x0)
└── host_test_tools/                         # [電腦端橋接與監控工具]
    ├── esp_rfc2217_server.py                # Mac/Linux USB-Serial 轉 TCP RFC2217 橋接伺服器
    ├── host_test_atom_v11.py                # 電腦端自動化驗證、測資注入與即時滾動監控腳本
    └── host_sim_atom_v11.cpp                # 電腦端 C++ Digital-Twin 模擬器 (免插板驗證全套協議與數值)
```

---

## 二、SOP 1：開發板硬體腳位、編譯環境與超參數設定方法

### 2.1 PlatformIO 編譯設定檔（[`esp32_atom_matrix_v11/platformio.ini`](../esp32_atom_matrix_v11/platformio.ini)）
為了將 **5 趟完整測試集 (`215 KB`) + 四大原始分類模型 (`783 KB`) + 算子坍縮模型 (`6.9 KB`)** 同時裝入單一韌體映像檔（總計 `1,655,299 Bytes`），必須在 [`platformio.ini`](../esp32_atom_matrix_v11/platformio.ini) 中啟用 `huge_app.csv` 分割表（將單一 App 上限由預設 `1.2 MB` 擴充至 `3.0 MB`）：

```ini
[env:m5stack-atom-v11]
platform = espressif32
board = m5stack-atom
framework = arduino

; 1. 鎖定 CPU 時脈 240 MHz 與 Flash 40MHz DIO 模式
board_build.f_cpu = 240000000L
board_build.f_flash = 40000000L
board_build.flash_mode = dio

; 2. 關鍵設定：使用 huge_app.csv 提供 3,145,728 Bytes (3.0 MB) 單一 App Flash 空間
board_build.partitions = huge_app.csv

; 3. 序列埠監控與最佳化編譯旗標 (-O3 搭配硬體單精度 FPU)
monitor_speed = 115200
upload_speed = 115200
build_flags =
    -O3
    -ffast-math
    -DCORE_DEBUG_LEVEL=0
    -I../include

; 4. 硬體依賴函式庫 (支援 ATOM Matrix v1.1 的 BMI270 與 5x5 WS2812C LED)
lib_deps =
    m5stack/M5Unified @ ^0.1.16
    adafruit/Adafruit NeoPixel @ ^1.12.0
```

### 2.2 硬體 I/O 腳位與感測器設定方法（[`atom_matrix_v11.ino`](../esp32_atom_matrix_v11/atom_matrix_v11.ino)）
| 硬體模組 | ESP32-PICO-D4 腳位 / 介面 | 設定值與注意事項 | 程式碼位置 |
| :--- | :--- | :--- | :--- |
| **內部 SPI Flash** | `CLK:6, Q:17, D:8, HD:11, CS:16` | **燒錄時必填 `--spi-connection 6,17,8,16`**（對應 `ESP32-PICO-D4` 封裝內 eFuse 設定） | `esptool` 參數 |
| **6 軸 IMU (`Bosch BMI270`)** | `I2C1`: `SDA = GPIO 25`, `SCL = GPIO 21` | I2C 位址 `0x68`，時脈 `400 kHz`，量程 `±4g`，實機即時模式取樣率 `50 Hz` (`20 ms`) | [`atom_matrix_v11.ino` L75-L120](../esp32_atom_matrix_v11/atom_matrix_v11.ino#L75-L120) |
| **正面 `5×5 RGB LED` (`WS2812C`)** | `Data = GPIO 27` (`25` 顆燈珠) | `NEO_GRB + NEO_KHZ800`，亮度上限鎖定為 `20 / 255`（保護透明面板不過熱），紅燈變化點閃爍保持 `320 ms` | [`atom_matrix_v11.ino` L34-L45](../esp32_atom_matrix_v11/atom_matrix_v11.ino#L34-L45) |
| **正面實體按鍵 (`Button`)** | `GPIO 39` (`INPUT_PULLUP`, 低電位觸發) | 硬體去彈跳 `250 ms`；短按一下切換 `模式 1 (5 趟 H_testing 20Hz 循環)` $\leftrightarrow$ `模式 0 (實體 BMI270 50Hz 感測)` | [`atom_matrix_v11.ino` L220-L242](../esp32_atom_matrix_v11/atom_matrix_v11.ino#L220-L242) |
| **USB-UART0 遙測介面** | `GPIO 1 (TX0)` / `GPIO 3 (RX0)` | `115200 bps, 8N1`；支援即時 ASCII 儀表板與 `@JSON` 雙格式輸出 | [`atom_matrix_v11.ino` L155-L215](../esp32_atom_matrix_v11/atom_matrix_v11.ino#L155-L215) |

### 2.3 演算法超參數設定方法（[`cpbw_weights.h`](../include/cpbw_weights.h#L10-L16) & [`cpbw_atom_v11_engine.h`](../include/cpbw_atom_v11_engine.h#L24-L28)）
```c
#define CPBW_N_WINDOW       10          // Stage 1-2: CPD 前後對照視窗長度 n = 10 (總視窗 2n = 20 點)
#define CPBW_TW             44          // Stage 1-3: BoW 詞袋滑動視窗長度 Tw = 44 點 (i-22 .. i+21)
#define CPBW_K_WORDS        50          // Stage 3:   K-Means 動作字典字元數 K = 50
#define CPBW_ALPHA          0.5f        // Stage 2:   RuLSIF 相對散度參數 α = 0.5
#define CPBW_LAMBDA         0.01f       // Stage 2:   Tikhonov 正則化係數 λ = 0.01
#define CPBW_SIGMA          1.0f        // Stage 2:   基準核頻寬參數 (實機動態執行 Median Trick)
#define CPBW_CPD_THRESHOLD  0.08499358f // Stage 2:   95% 分位數變點觸發門檻 τ = 0.08499358
```

---

## 三、SOP 2：模型無損封裝（Track A）與數學閉合解（Track B）設定方法

### 3.1 問題定義（Problem Formulation）與四環推導邏輯鏈
在微控制器剛性資源限制（$M_{\text{SRAM}} \le 320\text{ KB}$、$M_{\text{Flash}} \le 3\text{ MB}$、無雙精度 FPU）下，我們將車載串流系統定義為尋找等價閉合算子流形 $\tilde{\mathcal{F}} = (\tilde{\Phi}_{\text{CPD}}, \tilde{\Phi}_{\text{BoW}}, \tilde{\Phi}_{\text{Clf}})$ 的受限最佳化問題：
$$\min_{\tilde{\mathcal{F}}} \; \mathcal{C}_{\text{cycles}}(\tilde{\mathcal{F}}) + \lambda_M \mathcal{M}_{\text{Flash}}(\tilde{\mathcal{F}}) \quad \text{s.t.} \quad \mathbb{P}\big[\mathbb{I}(\tilde{S}_t \ge \tau) \neq \mathbb{I}(S_t \ge \tau)\big] = 0, \;\; \mathbb{P}\big[\hat{y}_{\tilde{\mathcal{F}}} \neq \hat{y}_{\mathcal{F}}\big] \le \varepsilon$$

我們依循**四環因果邏輯鏈**完成全系統改寫：
1. **【邏輯一：消除時間軸滑動視窗重疊冗餘】**
   - **Theorem 1（二階核矩陣平移不變性）**：$D_t(i, j) = D_{t-1}(i+1, j+1)$，將每步歐氏距離對由 `190` 對降至 `19` 對（省 90%）。
   - **Theorem 4（一階詞袋環形佇列位移差分）**：$\mathbf{c}^{(t)} = \mathbf{c}^{(t-1)} + \mathbf{e}_{w_{\text{new}}} - \mathbf{e}_{w_{\text{old}}}$，將詞袋距離搜尋由 $44\times 50 = 2,200$ 次降至 $1\times 50 = 50$ 次（省 97.7%，實機 `5.08 µs`，加速 `172.1×`）。
2. **【邏輯二：消除超越函數與矩陣求逆開根號瓶頸】**
   - **Theorem 2（4 階 Horner 有理多項式核）**：$\hat{K}(u) = c_0 + u(c_1 + u(c_2 + u(c_3 + c_4 u)))$，消除每步 `500` 次 `expf()` 呼叫。
   - **Theorem 3（無開根號 $LDL^\top$ 二次型純量坍縮）**：將 $G+\lambda I = LDL^\top$ 代入變點分數，證明 $S_t = \frac{1}{2}\mathbf{h}^\top \boldsymbol{\alpha} = \frac{1}{2}\sum_{i=1}^{10} (y_i^2 / D_i)$（其中 $L\mathbf{y}=\mathbf{h}$），消除 `10` 次 `sqrtf()` 與整段上三角回代（實機 `45.9 µs`，加速 `93.4×`）。
3. **【邏輯三：利用 Theorem 4 導出的「離散單純形整數格點性質 $c_k \in \{0..44\}$」跨階段解鎖】**
   - **Track A 原模型 8× 無損壓縮（[`cpbw_weights.h`](../include/cpbw_weights.h)）**：
     - `KNN_X_U8[1578][50]` (`78.90 KB`) 與 `SVC_SV_U8[481][50]` (`24.05 KB`) 以 `uint8_t` 整數無損儲存（0% 量化誤差），距離平方改用純 `int` 累加。
     - `RandomForest` (`200` 棵樹、`79,134` 個節點) 封裝為 8-Byte [`RF_Node`](../include/cpbw_weights.h#L785-L787) 陣列 (`633.47 KB`)，分裂門檻取整為 `uint8_t thresh`，葉節點機率採用「存二推一」`p2 = 255 - p0 - p1`。
     - `MLP` (`50→100→50→10→3`) 採用 `42.73 KB` `float32` 權重 + `640 Bytes` 靜態 `.bss` 緩衝區 (`g_naive_mlp_h1/h2/h3`)，並省略輸出層多餘的 Softmax `expf()`。
   - **Theorem B（決策樹坍縮為格點泛函 ANOVA 查表，[`SIMPLEX_ANOVA_LUT_I8`](../include/ads_1000hr_weights.h#L32)）**：$\hat{f}_{\text{Tree}}(\mathbf{c}) = b + \sum_{k=1}^{50} \text{LUT}_k[\min(c_k, 31)]$（僅 `1.57 KB`，`5.56 µs`）。
   - **Theorem D（MLP 首層零乘法位移差分，[`DELTA_W1_I16`](../include/ads_1000hr_weights.h#L106)）**：$\mathbf{z}_1^{(t)} = \mathbf{z}_1^{(t-1)} + \mathbf{W}_1[:, w_{\text{new}}] - \mathbf{W}_1[:, w_{\text{old}}]$（首層 `0` 次乘法，僅 `2.69 KB`，`14.04 µs`，準確率 `92.5%` 與原版 MLP 完全一致）。
4. **【邏輯四：消除實例記憶模型 $O(N_{\text{train}})$ 空間爆炸之低秩流形投影】**
   - **Theorem A（RBF-SVC 對偶轉原始譜投影秩-12 二次型，[`SPECTRAL_P_R_I16`](../include/ads_1000hr_weights.h#L13)）**：$\hat{f}_{\text{SVC}}(\mathbf{h}) = w_0 + \mathbf{w}_1^\top \mathbf{h} + \sum_{r=1}^{12} \lambda_r (\mathbf{p}_r^\top \mathbf{h})^2$（僅 `1.32 KB`，`23.95 µs`）。
   - **Theorem C（KNN 轉 Marchenko-Pastur 去噪低秩馬氏 QDA，[`QDA_MP_U_R_I16`](../include/ads_1000hr_weights.h#L87)）**：$\hat{f}_{\text{QDA}}(\mathbf{h}) = \gamma_0 + \boldsymbol{\gamma}_1^\top \mathbf{h} + \sum_{r=1}^{12} \nu_r (\mathbf{u}_r^\top \mathbf{h})^2$（僅 `1.32 KB`，`25.81 µs`）。

---

## 四、SOP 3：Cloudtop 透過 Mac 遠端燒錄與監控 `M5Stack ATOM Matrix v1.1` 標準流程

### 步驟 4.1：首次同步工具包至 Mac 本機（僅首次需執行）
在 **Mac 的 Terminal** 執行：
```bash
scp -r <USER>@<REMOTE_HOST>:<REPO_ROOT>/{pylibs,host_test_tools,flash_and_test_local.sh} ~/porting_test_suite/
```

### 步驟 4.2：在 Mac 啟動 RFC2217 橋接服務與 SSH 反向通道（Port `7000`）
1. **在 Mac Terminal 啟動本地 USB-to-TCP 轉發（背景執行）**：
   ```bash
   pkill -9 -f esp_rfc2217_server
   python3 ~/porting_test_suite/host_test_tools/esp_rfc2217_server.py -p 7000 /dev/cu.usbserial-9D524CCDE2 &
   ```
2. **在 Mac Terminal 建立 SSH 反向隧道至 Cloudtop（前景執行以利按 Gnubby）**：
   ```bash
   ssh -N -R 7000:localhost:7000 <USER>@<REMOTE_HOST>
   ```

### 步驟 4.3：在 Cloudtop 編譯並燒錄韌體至實機
在 **Cloudtop Terminal** 執行：
```bash
# 1. 重新編譯 PlatformIO 韌體
cd <REPO_ROOT>/esp32_atom_matrix_v11
pio run

# 2. 先暫停板載即時串流 (LIVE OFF)，避免序列埠緩衝區干擾燒錄握手
python3 -c '
import serial, time
try:
    s = serial.serial_for_url("rfc2217://localhost:7000?ign_set_control", baudrate=115200, timeout=1.0)
    s.write(b"\nLIVE OFF\n"); s.flush(); time.sleep(0.5); s.reset_input_buffer(); s.close()
except Exception:
    pass
'

# 3. 透過 RFC2217 隧道將韌體寫入板載 Flash (必填 --spi-connection 6,17,8,11,16)
python3 -m esptool \
    --chip esp32 \
    --port "rfc2217://localhost:7000?ign_set_control" \
    --baud 115200 \
    --before default-reset \
    --after hard-reset \
    write-flash -z \
    --flash-mode dio \
    --flash-freq 40m \
    --flash-size 4MB \
    --spi-connection 6,17,8,11,16 \
    0x10000 .pio/build/m5stack-atom-v11/firmware.bin
```

### 步驟 4.4：在 Cloudtop 啟動背景持續監控並觀看即時輸出 Log
```bash
# 1. 啟動背景監控並持續寫入 matlab_loop_live_output.log
nohup python3 -u \
    <REPO_ROOT>/host_test_tools/host_test_atom_v11.py \
    --port "rfc2217://localhost:7000?ign_set_control" \
    --mode monitor \
    --engine dual > <REPO_ROOT>/matlab_loop_live_output.log 2>&1 &

# 2. 即時觀看滾動輸出（全部步數：綠燈 + 紅燈）
tail -f <REPO_ROOT>/matlab_loop_live_output.log

# 3. 只過濾觀看「🔴 紅燈變化點 + 4 大模型駕駛辨識結果 (MLP/SVC/RF/KNN)」
tail -f <REPO_ROOT>/matlab_loop_live_output.log | grep "🔴 RED"
```

---

## 五、SOP 4：實機紅綠燈比例與 5 趟 `H_testing` 駕駛辨識結果判讀

| 車趟名稱 (`H_testing`) | 總樣本數 (`len`) | 評估步數 (`i=22..L-22`) | 變化點數 (`CPs` / 比例) | 含 `320ms` 視覺紅燈佔比 | 真實駕駛 (`GT`) | 實機 `MLP` 推論正確率 | 實機 `RF` 推論正確率 | 實機 `KNN` 推論正確率 | **整趟多數決辨識結果** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_H_trip_9`** | `1,165` | `1,122` | `40` (**3.57%**) | `20.41%` | **Driver A (`0`)** | `40/40` (**100%**) | `37/40` (**92.5%**) | `34/40` (**85.0%**) | ✅ **Driver A (`0`)** |
| **`A_H_trip_10`** | `1,249` | `1,206` | `46` (**3.81%**) | `22.47%` | **Driver A (`0`)** | `46/46` (**100%**) | `46/46` (**100%**) | `46/46` (**100%**) | ✅ **Driver A (`0`)** |
| **`A_H_trip_11`** | `1,910` | `1,867` | `71` (**3.80%**) | `20.30%` | **Driver A (`0`)** | `71/71` (**100%**) | `71/71` (**100%**) | `71/71` (**100%**) | ✅ **Driver A (`0`)** |
| **`B_H_trip_2`** | `1,479` | `1,436` | `64` (**4.46%**) | `25.70%` | **Driver B (`1`)** | `48/64` (**75.0%**) | `45/64` (**70.3%**) | `35/64` (**54.7%**) | ✅ **Driver B (`1`)** |
| **`C_H_trip_1`** | `1,879` | `1,836` | `97` (**5.28%**) | `28.98%` | **Driver C (`2`)** | `89/97` (**91.8%**) | `74/97` (**76.3%**) | `73/97` (**75.3%**) | ✅ **Driver C (`2`)** |
| **總計 (All 5 Trips)** | **`7,682`** | **`7,467`** | **`318` (4.26%)** | **`23.84%`** | **A / B / C** | **`294/318` (92.5%)** | **`273/318` (85.8%)** | **`259/318` (81.4%)** | ✅ **5/5 車趟全數正確 (100%)** |

---

## 六、SOP 5：USB Serial CLI 指令規格與架構圖／簡報自動重新生成

### 6.1 USB Serial CLI 通訊指令表（115200 bps, `8N1`, `\n` 結尾）
| 電腦端發送指令 | 功能說明 | 開發板回傳 JSON Tag 範例 |
| :--- | :--- | :--- |
| `PING` | 連線握手測試 | `@PONG:{"status":"OK","board":"M5Stack_ATOM_Matrix_v1.1_C008-B-V11",...}` |
| `STATUS` | 查詢板載 IMU 型號、CPU 時脈、門檻值與模式 | `@STATUS:{"board":...,"imu":"Bosch_BMI270...","cpu_mhz":240,...}` |
| `TRIP <0..4>` | 立即切換至指定的 `H_testing` 車趟 (`0`:`A_9`, `1`:`A_10`, `2`:`A_11`, `3`:`B_2`, `4`:`C_1`) | `@ACK:{"cmd":"TRIP","trip_id":3,"trip_name":"B_H_trip_2"}` |
| `SIM ON` / `SIM OFF` | 切換 `H_testing` 5 趟無限迴圈模式 (`SIM ON`) 或實體 `BMI270` 搖晃感測模式 (`SIM OFF`) | `@ACK:{"cmd":"SIM","sim_matlab":1}` |
| `LIVE ON` / `LIVE OFF` | 開啟或暫停即時推論推播（燒錄前請先發送 `LIVE OFF`） | `@ACK:{"cmd":"LIVE","enabled":1}` |
| `MODE OPT` / `NAIVE` / `DUAL` | 切換即時推論引擎模式 | `@ACK:{"cmd":"MODE","mode":"DUAL"}` |
| `BENCH` | 在板子上執行完整 Stage 1–5 Naive vs. Theorems A–D 基準測試 | `@BENCH_JSON:{"cpd_naive_cyc":...,"cpd_opt_cyc":...,"e2e_speedup":...}` |
| `CAL` | 採樣 50 點靜止加速度並自動計算 `BMI270` 重力補償偏移量 | `@CAL:{"status":"OK","raw_mean":[...],"offset":[...]}` |

### 6.2 自動重新生成系統架構圖、演算法流程圖與 Google Slides 簡報
```bash
# 1. 重新渲染高解析度系統架構圖 (atom_v11_system_design_diagram.png) 與演算法流程圖 (atom_v11_algorithm_flowchart.png)
python3 <REPO_ROOT>/generate_atom_system_design_diagram.py
python3 <REPO_ROOT>/generate_algorithm_flowchart.py

# 2. 重新生成並批次更新 Google Slides 簡報 (1jgnxQzRRBJLE3RDfYl6y7N7XjXvECnedeG41yJZtfSM)
```
