# In-MCU CPBW: Real-Time Change-Point Detection & Bag-of-Words Driver Identification on Microcontrollers

![System Design](docs/atom_v11_system_design_diagram.png)

End-to-end algorithm–microarchitecture co-design and hardware porting suite for **Change-Point-Detection and Bag-of-Words (CPBW)** driver identification on resource-constrained microcontrollers (**M5Stack ATOM Matrix v1.1 / ESP32-PICO-D4** and **ARM Cortex-M4F**).

## Highlights

- **100% Change-Point & Histogram Equivalence**: Matches reference MATLAB two-sided `RuLSIF` (`7,467 / 7,467` steps) and Python `BoW` (`318 / 318` events, `0` error) across all 5 full `H_testing` highway driving trips (`7,682` triaxial accelerometer samples).
- **Dual-Track Classifier Porting**:
  - **Track A (Lossless Original Models)**: Lossless integer-grid packing (`c_k in {0..44}`) of original `MLP`, `RBF-SVC`, `RandomForest` (8-Byte `RF_Node`), and `KNN` into `783 KB` Flash (`.rodata`) + `640 B` SRAM with **100% prediction match** against Python `scikit-learn`.
  - **Track B (8 Mathematical Closed-Form Operator Collapses)**: Incremental Hankel distance shift (`Thm 1`), 4th-order Horner reciprocal kernel (`Thm 2`), square-root-free `LDL^T` quadratic form (`Thm 3`), `O(1)` differential ring-buffer `BoW` (`Thm 4`), rank-12 spectral `SVC` (`Thm A`), simplex-grid functional ANOVA `RF` LUT (`Thm B`), Marchenko-Pastur `QDA-KNN` (`Thm C`), and zero-multiply `Delta-MLP` (`Thm D`) — compressing all 4 classifiers to **`6.9 KB` Flash** and **`117.8 us`** end-to-end latency (**321.4x** speedup).

![Algorithm Flowchart](docs/atom_v11_algorithm_flowchart.png)

## Repository Structure

```text
in-mcu-cpbw/
├── include/                      # Cross-platform C99 inference headers & quantized model weights
│   ├── cpd_common.h              # Cycle counter HAL, Horner kernel, sqrt-free 5x5 LDL^T solver
│   ├── cpbw_stage1..5_*.h        # Optimized In-MCU CPBW pipeline stages
│   ├── naive_stage1..5_*.h       # Reference baseline stages for dual-engine verification
│   ├── cpbw_atom_v11_engine.h    # Dual-track (Track A + Track B) streaming engine for ESP32 / PC
│   ├── cpbw_weights.h            # Track A lossless integer-packed MLP / SVC / RF / KNN weights
│   ├── ads_1000hr_weights.h      # Track B closed-form operator-collapsed weights (6.9 KB)
│   └── cpbw_full_h_testing.h     # Complete 5-trip H_testing dataset (7,682 samples, 318 CPs)
├── esp32_atom_matrix_v11/        # M5Stack ATOM Matrix v1.1 (ESP32-PICO-D4 + BMI270 + 5x5 RGB LED)
│   ├── platformio.ini            # PlatformIO config (240 MHz, huge_app.csv 3MB partition)
│   ├── atom_matrix_v11.ino       # Dual-mode firmware (5-trip H_testing replay & live 50Hz BMI270)
│   └── src/main.cpp              # PlatformIO entry wrapper
├── arm_cortex_m4f/               # Bare-metal ARM Cortex-M4F firmware, 3D scaling & linker scripts
│   ├── v4_firmware_ads64k.c      # Strict <=64KB Flash / <=16KB SRAM bare-metal firmware
│   ├── benchmark_ads_1000hr_m4.c # Cycle-accurate QEMU Cortex-M4F benchmark
│   └── cpbw_inference_m4.c       # 3D constrained hardware scaling evaluation (n, K, t_w)
├── host_test_tools/              # PC C++ Digital-Twin simulator, automated test runner & web UI
├── scripts/                      # Python model export, operator-collapse training & figure scripts
├── third_party/esptool/          # BSD-3-Clause RFC2217 serial-over-TCP bridge for remote flashing
└── docs/                         # Detailed Chinese Porting SOP (PORTING_SOP_ZH.md) & diagrams
```

## Quick Start

### 1. Run PC Digital-Twin + ARM Cortex-M4F Verification Suite
```bash
make test-all
```

### 2. Build & Flash M5Stack ATOM Matrix v1.1 (`ESP32-PICO-D4`)
```bash
cd esp32_atom_matrix_v11
pio run

# Direct USB or RFC2217 remote bridge (note --spi-connection 6,17,8,11,16 for ESP32-PICO-D4)
python3 -m esptool --chip esp32 --port /dev/ttyUSB0 --baud 115200 \
    --before default-reset --after hard-reset write-flash -z \
    --flash-mode dio --flash-freq 40m --flash-size 4MB --spi-connection 6,17,8,11,16 \
    0x10000 .pio/build/m5stack-atom-v11/firmware.bin
```

For full hardware pinout, mathematical derivations, and remote RFC2217 flashing instructions, see [`docs/PORTING_SOP_ZH.md`](docs/PORTING_SOP_ZH.md).
