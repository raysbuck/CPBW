# ============================================================================
# Unified Makefile for In-MCU CPBW Firmware, Digital-Twin & Hardware Suite
# ============================================================================

ARM_CC   = arm-none-eabi-gcc
ARM_SIZE = arm-none-eabi-size
HOST_CXX = g++
QEMU     = qemu-system-arm -cpu cortex-m4 -machine netduinoplus2 -nographic -semihosting

INC_DIR  = include
M4_DIR   = arm_cortex_m4f
HOST_DIR = host_test_tools
ATOM_DIR = esp32_atom_matrix_v11

ARM_CFLAGS = -O3 -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \
             -ffunction-sections -fdata-sections -DBARE_METAL_M4 -I$(INC_DIR)

ARM_LDFLAGS_BENCH = -Wl,--gc-sections --specs=picolibc.specs --oslib=semihost -lm

.PHONY: all host-sim test-host build-m4 test-m4 test-all build-atom flash-atom monitor-atom clean

all: host-sim build-m4

# 1. Build PC C++ Digital-Twin Simulator
host-sim: $(HOST_DIR)/host_sim_atom_v11

$(HOST_DIR)/host_sim_atom_v11: $(HOST_DIR)/host_sim_atom_v11.cpp $(INC_DIR)/cpbw_atom_v11_engine.h
	$(HOST_CXX) -O2 -I$(INC_DIR) -I$(HOST_DIR) $(HOST_DIR)/host_sim_atom_v11.cpp -o $(HOST_DIR)/host_sim_atom_v11 -lm

# 2. Run PC Python Test-Vector Injection & Verification against Digital-Twin
test-host: host-sim
	python3 $(HOST_DIR)/host_test_atom_v11.py --self-test

# 3. Build ARM Cortex-M4F 64KB Firmware, 1000hr Benchmark & 3D Hardware Scaling Suite
build-m4: $(M4_DIR)/v4_firmware_ads64k.elf $(M4_DIR)/benchmark_ads_1000hr_m4.elf $(M4_DIR)/cpbw_inference_16k.elf

$(M4_DIR)/v4_firmware_ads64k.elf: $(M4_DIR)/v4_firmware_ads64k.c
	$(ARM_CC) -O2 -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -ffunction-sections -fdata-sections -DBARE_METAL_M4 -I$(INC_DIR) -T $(M4_DIR)/stm32f4_64k_strict.ld $< -Wl,--gc-sections -nostdlib -lgcc -o $@
	$(ARM_SIZE) -A $@

$(M4_DIR)/benchmark_ads_1000hr_m4.elf: $(M4_DIR)/benchmark_ads_1000hr_m4.c
	$(ARM_CC) $(ARM_CFLAGS) -T $(M4_DIR)/stm32f4_128k.ld $< $(ARM_LDFLAGS_BENCH) -o $@
	$(ARM_SIZE) $@

$(M4_DIR)/cpbw_inference_16k.elf: $(M4_DIR)/cpbw_inference_m4.c
	$(ARM_CC) $(ARM_CFLAGS) -T $(M4_DIR)/stm32f4_16k.ld $< $(ARM_LDFLAGS_BENCH) -o $@
	$(ARM_SIZE) $@

# 4. Run Cycle-Accurate ARM Cortex-M4F Benchmark in QEMU
test-m4: build-m4
	$(QEMU) -kernel $(M4_DIR)/benchmark_ads_1000hr_m4.elf

# 5. Run Full End-to-End Verification Suite (PC Digital-Twin + ARM Cortex-M4F QEMU)
test-all: test-host test-m4

# 6. Build & Flash Physical M5Stack ATOM Matrix v1.1 (ESP32-PICO-D4)
build-atom:
	cd $(ATOM_DIR) && pio run

flash-atom:
	cd $(ATOM_DIR) && pio run -t upload

monitor-atom:
	python3 $(HOST_DIR)/host_test_atom_v11.py --mode monitor --engine opt --calibrate

clean:
	rm -f $(HOST_DIR)/host_sim_atom_v11 $(M4_DIR)/*.elf
