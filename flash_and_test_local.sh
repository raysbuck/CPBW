#!/usr/bin/env bash
# ============================================================================
# One-Click Pre-Compiled Firmware Flasher, 4-Stage Tester & 50Hz Live Monitor
# Target: M5Stack ATOM Matrix v1.1 (C008-B-V11 | ESP32-PICO-D4 + Bosch BMI270)
# Zero-Install: Uses bundled pure-Python esptool & pyserial in ./pylibs
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Use bundled pure-Python esptool + pyserial + intelhex (zero pip install / zero network needed!)
export PYTHONPATH="$SCRIPT_DIR/pylibs:${PYTHONPATH:-}"

MERGED_BIN="$SCRIPT_DIR/esp32_atom_matrix_v11/atom_matrix_v11_merged_0x0.bin"
APP_BIN="${APP_BIN:-$SCRIPT_DIR/esp32_atom_matrix_v11/.pio/build/m5stack-atom-v11/firmware.bin}"
PORT="${1:-}"

echo "============================================================================"
echo "  M5Stack ATOM Matrix v1.1 (C008-B-V11) Flash & Hardware Verification"
echo "============================================================================"

# 1. Auto-detect USB Serial port on macOS / Linux OR forwarded RFC2217 tunnel on Cloudtop port 7000
if [ -z "$PORT" ] || [[ "$PORT" == --* ]]; then
    PORT=""
    if command -v ss >/dev/null 2>&1 && ss -tln | grep -q ":7000 "; then
        PORT="rfc2217://localhost:7000?ign_set_control"
    else
        for pat in /dev/cu.wchusbserial* /dev/cu.usbserial* /dev/cu.SLAB_USBtoUART* /dev/cu.usbmodem* /dev/ttyUSB* /dev/ttyACM*; do
            for dev in $pat; do
                if [ -e "$dev" ]; then
                    PORT="$dev"
                    break 2
                fi
            done
        done
    fi
fi

if [ -z "$PORT" ]; then
    echo "[!] 在此機器上未偵測到 M5Stack ATOM Matrix v1.1 的 USB Serial 連接埠！"
    echo "    目前本機 /dev/cu.* 列表："
    ls -1 /dev/cu.* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true
    exit 1
fi

echo "[+] 偵測到實機 USB Serial Port: $PORT"
echo "[+] 已載入內建免安裝 esptool 與 pyserial ($SCRIPT_DIR/pylibs)"

# 2. Flash pre-compiled merged binary (0x0) to M5Stack ATOM Matrix v1.1
echo ""
echo "[1/3] 正在燒錄預編譯雙引擎韌體 ($MERGED_BIN) 至 $PORT ..."
python3 -m esptool --chip esp32 --port "$PORT" --baud 460800 \
    --before default_reset --after hard_reset write_flash -z \
    --flash_mode dio --flash_freq 40m --flash_size 4MB --spi-connection 6,17,8,11,16 \
    0x10000 "$APP_BIN" || \
python3 -m esptool --chip esp32 --port "$PORT" --baud 115200 \
    --before default_reset --after hard_reset write_flash -z \
    --flash_mode dio --flash_freq 40m --flash_size 4MB --spi-connection 6,17,8,11,16 \
    0x10000 "$APP_BIN"

echo ""
echo "[+] 韌體燒錄成功！等待 2 秒讓 ESP32 與 BMI270 完成開機初始化..."
sleep 2

# 3. Run full 4-stage PC-to-MCU hardware verification & benchmark
echo ""
echo "[2/3] 啟動電腦對實機 4 階段硬體實測 (Handshake + 板載 BENCH + 三軸串流 + 8 筆真實事件)..."
python3 "$SCRIPT_DIR/host_test_tools/host_test_atom_v11.py" --port "$PORT" --mode all | tee "$SCRIPT_DIR/real_hardware_test_report.log"

# 4. Automatically launch 50 Hz Live Shaking Monitor (unless --no-monitor is passed)
if [[ "$*" != *"--no-monitor"* ]]; then
    echo ""
    echo "[3/3] 自動執行 BMI270 靜止重力校準 (CAL) 並進入 50 Hz 即時搖晃監控模式 (按 Ctrl+C 可結束)..."
    python3 "$SCRIPT_DIR/host_test_tools/host_test_atom_v11.py" --port "$PORT" --mode monitor --calibrate
fi
