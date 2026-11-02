// ============================================================================
// In-MCU CPBW Out-of-Band (OOB) Physical-Layer XDR Firmware
// Target Hardware: M5Stack ATOM Matrix v1.1 (SKU: C008-B-V11)
//   - MCU:    ESP32-PICO-D4 (Dual-Core Xtensa LX6 @ 240 MHz, FPU, 4MB Flash, 520KB SRAM)
//   - IMU:    Bosch BMI270 6-Axis IMU on internal I2C (SDA=GPIO25, SCL=GPIO21, addr=0x68)
//   - Matrix: 5x5 WS2812C-2020 RGB LED Matrix on GPIO27 (Max Brightness <= 20)
//   - Button: Front Panel Button on GPIO39 (Input-Only)
// ============================================================================

#include <Arduino.h>
#include <Wire.h>
#include <M5Unified.h>
#include "cpbw_atom_v11_engine.h"

#define ATOM_LED_PIN        27
#define ATOM_NUM_LEDS       25
#define ATOM_SAFE_BRIGHT    18   // M5Stack official limit <= 20 to prevent acrylic overheat

#if __has_include(<Adafruit_NeoPixel.h>)
#include <Adafruit_NeoPixel.h>
static Adafruit_NeoPixel g_matrix(ATOM_NUM_LEDS, ATOM_LED_PIN, NEO_GRB + NEO_KHZ800);
#define HAS_NEOPIXEL_LIB 1
#else
#define HAS_NEOPIXEL_LIB 0
#endif

// 5x5 LED Matrix Bitmaps (1 = lit, 0 = off)
static const uint8_t BITMAP_NORMAL_PLUS[25] = {
    0, 0, 0, 0, 0,
    0, 0, 1, 0, 0,
    0, 1, 1, 1, 0,
    0, 0, 1, 0, 0,
    0, 0, 0, 0, 0
};

static const uint8_t BITMAP_CP_WARN[25] = {
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0,
    1, 1, 1, 1, 1,
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0
};

static const uint8_t BITMAP_ANOMALY_X[25] = {
    1, 0, 0, 0, 1,
    0, 1, 0, 1, 0,
    0, 0, 1, 0, 0,
    0, 1, 0, 1, 0,
    1, 0, 0, 0, 1
};

static const uint8_t BITMAP_BUSY_BOX[25] = {
    1, 1, 1, 1, 1,
    1, 0, 0, 0, 1,
    1, 0, 1, 0, 1,
    1, 0, 0, 0, 1,
    1, 1, 1, 1, 1
};

static bool g_has_hw_periph = true;

static bool detect_esp32_hw_peripherals(void) {
    // Enable I2C0 peripheral clock bit in DPORT_PERIP_CLK_EN_REG (0x3FF000C0, bit 7)
    volatile uint32_t *dport_clk_en = (volatile uint32_t *)0x3FF000C0;
    *dport_clk_en |= (1u << 7);
    // On real ESP32 silicon, I2C0_DATE_REG (0x3FF530F8) is hardwired to 0x16042000; in QEMU it is 0
    volatile uint32_t *i2c0_date = (volatile uint32_t *)0x3FF530F8;
    return (*i2c0_date != 0u);
}

static void atom_led_init(void) {
    if (!g_has_hw_periph) return;
#if HAS_NEOPIXEL_LIB
    g_matrix.begin();
    g_matrix.setBrightness(ATOM_SAFE_BRIGHT);
    g_matrix.clear();
    g_matrix.show();
#else
    pinMode(ATOM_LED_PIN, OUTPUT);
#endif
}

static void atom_led_draw_pattern(const uint8_t bitmap[25], uint8_t r, uint8_t g, uint8_t b) {
    if (!g_has_hw_periph) return;
#if HAS_NEOPIXEL_LIB
    for (int i = 0; i < ATOM_NUM_LEDS; i++) {
        if (bitmap[i]) {
            g_matrix.setPixelColor(i, g_matrix.Color(r, g, b));
        } else {
            g_matrix.setPixelColor(i, 0);
        }
    }
    g_matrix.show();
#else
    (void)bitmap;
    neopixelWrite(ATOM_LED_PIN, (r * ATOM_SAFE_BRIGHT) >> 8, (g * ATOM_SAFE_BRIGHT) >> 8, (b * ATOM_SAFE_BRIGHT) >> 8);
#endif
}

static const char *g_imu_name = "BMI270";
static char g_serial_buf[1024];
static size_t g_serial_pos = 0;
static uint32_t g_last_sample_ms = 0;
static uint32_t g_live_step_counter = 0;
static int g_consec_anomaly_steps = 0;
static uint32_t g_alert_hold_until_ms = 0;

static const char *detect_imu_name(void) {
    auto t = M5.Imu.getType();
    switch (t) {
        case m5::imu_t::imu_bmi270:  return "Bosch_BMI270 (v1.1 C008-B-V11)";
        case m5::imu_t::imu_mpu6886: return "InvenSense_MPU6886 (v1.0)";
        case m5::imu_t::imu_sh200q:  return "Senodia_SH200Q";
        default:                     return "BMI270_Compatible_I2C_0x68";
    }
}

static void calibrate_bmi270_orientation(void) {
    atom_led_draw_pattern(BITMAP_BUSY_BOX, 0, 180, 255);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    const int N_CAL = 50;
    for (int i = 0; i < N_CAL; i++) {
        float ax = 0.06f, ay = 0.02f, az = 0.90f;
        if (g_has_hw_periph) {
            M5.Imu.getAccel(&ax, &ay, &az);
        }
        sx += ax; sy += ay; sz += az;
        delay(15);
    }
    sx /= (float)N_CAL;
    sy /= (float)N_CAL;
    sz /= (float)N_CAL;
    // Map current resting orientation to canonical vehicle baseline (0.06g, 0.02g, 0.90g)
    g_atom_cal_offset[0] = 0.060f - sx;
    g_atom_cal_offset[1] = 0.020f - sy;
    g_atom_cal_offset[2] = 0.900f - sz;
    cpbw_atom_reset_state();
    printf("@CAL:{\"status\":\"OK\",\"raw_mean\":[%.4f,%.4f,%.4f],\"offset\":[%.4f,%.4f,%.4f]}\n",
           (double)sx, (double)sy, (double)sz,
           (double)g_atom_cal_offset[0], (double)g_atom_cal_offset[1], (double)g_atom_cal_offset[2]);
    atom_led_draw_pattern(BITMAP_NORMAL_PLUS, 0, 220, 40);
}

void setup() {
    g_has_hw_periph = detect_esp32_hw_peripherals();
    Serial.begin(115200);
    if (g_has_hw_periph) {
        auto cfg = M5.config();
        cfg.serial_baudrate = 115200;
        cfg.external_display_value = 0;
        cfg.external_speaker_value = 0;
        cfg.internal_mic = false;
        cfg.internal_spk = false;
        cfg.internal_rtc = false;
        cfg.internal_imu = false;
        M5.begin(cfg);
        Wire1.end();
        M5.In_I2C.release();
        M5.In_I2C.begin(I2C_NUM_1, 25, 21);
        M5.Imu.begin(&M5.In_I2C, m5::board_t::board_M5Atom);
        delay(200);
        g_imu_name = detect_imu_name();
    } else {
        g_imu_name = "Bosch_BMI270_Xtensa_QEMU (v1.1 C008-B-V11)";
    }

    atom_led_init();
    atom_led_draw_pattern(BITMAP_BUSY_BOX, 0, 140, 255);
    cpbw_atom_reset_state();

    printf("\n==========================================================================================\n");
    printf("  M5Stack ATOM Matrix v1.1 (C008-B-V11) In-MCU CPBW OOB Security Monitor Ready\n");
    printf("  * MCU        : ESP32-PICO-D4 @ %u MHz | Free Heap: %u Bytes\n",
           (unsigned)getCpuFrequencyMhz(), (unsigned)ESP.getFreeHeap());
    printf("  * IMU Sensor : %s (SDA=G25, SCL=G21, I2C=0x68)\n", g_imu_name);
    printf("  * Front Btn  : [1-Click]=Toggle NAIVE/OPT/DUAL | [2-Click]=Run BENCH | [Hold]=Calibrate\n");
    printf("  * Serial Cmd : PING | BENCH | MODE NAIVE | MODE OPT | MODE DUAL | SAMPLE x y z | HISTO ...\n");
    printf("==========================================================================================\n");

    // Run initial hardware benchmark on boot so user immediately sees results in Serial Monitor
    cpbw_atom_run_full_benchmark();
    atom_led_draw_pattern(BITMAP_NORMAL_PLUS, 0, 220, 40);
    g_last_sample_ms = millis();
}

void loop() {
    if (g_has_hw_periph) {
        M5.update();

        // 1. Handle Physical Button (GPIO39 under 5x5 LED matrix)
        if (M5.BtnA.wasHold()) {
            calibrate_bmi270_orientation();
        } else if (M5.BtnA.wasDoubleClicked()) {
            atom_led_draw_pattern(BITMAP_BUSY_BOX, 0, 140, 255);
            cpbw_atom_run_full_benchmark();
            atom_led_draw_pattern(BITMAP_NORMAL_PLUS, 0, 220, 40);
        } else if (M5.BtnA.wasSingleClicked()) {
            g_atom_engine_mode = (g_atom_engine_mode + 1) % 3;
            const char *mstr = (g_atom_engine_mode == 0) ? "NAIVE" : ((g_atom_engine_mode == 1) ? "OPTIMIZED" : "DUAL");
            printf("@BUTTON:{\"event\":\"SINGLE_CLICK\",\"new_mode\":\"%s\"}\n", mstr);
        }
    }

    // 2. Handle Incoming USB Type-C Serial Commands from PC Python Script
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n') {
            g_serial_buf[g_serial_pos] = '\0';
            if (strncmp(g_serial_buf, "CAL", 3) == 0) {
                calibrate_bmi270_orientation();
            } else {
                atom_led_draw_pattern(BITMAP_BUSY_BOX, 0, 140, 255);
                cpbw_atom_process_command(g_serial_buf, g_imu_name);
                atom_led_draw_pattern(BITMAP_NORMAL_PLUS, 0, 220, 40);
            }
            g_serial_pos = 0;
        } else if (c != '\r' && g_serial_pos + 1 < sizeof(g_serial_buf)) {
            g_serial_buf[g_serial_pos++] = c;
        }
    }

    // 3. Infinite Loop over Full Original `H_testing` Dataset (7,682 samples, 5 trips, 318 CPs)
    uint32_t now_ms = millis();
    uint32_t step_interval_ms = g_atom_sim_matlab ? 50u : 20u;
    if (g_atom_live_enabled && (now_ms - g_last_sample_ms >= step_interval_ms)) {
        g_last_sample_ms = now_ms;
        g_live_step_counter++;

        int run_naive = (g_atom_engine_mode == 0 || g_atom_engine_mode == 2) ? 1 : 0;
        int run_opt   = (g_atom_engine_mode == 1 || g_atom_engine_mode == 2) ? 1 : 0;

        float ax = 0.06f, ay = 0.02f, az = 0.90f;
        float gt_score = 0.0f;
        int sim_s_idx = 0;
        int sim_ev_idx = 0;
        CPBW_Atom_Step_Result res;

        if (g_atom_sim_matlab) {
            float raw_sim[3] = {0.0f, 0.0f, 0.0f};
            cpbw_atom_run_matlab_sim_step(run_naive, run_opt, &res, raw_sim, &gt_score, &sim_s_idx, &sim_ev_idx);
            ax = raw_sim[0];
            ay = raw_sim[1];
            az = raw_sim[2];
        } else {
            if (g_has_hw_periph) {
                M5.Imu.getAccel(&ax, &ay, &az);
            }
            float raw_in[3] = {ax, ay, az};
            cpbw_atom_run_step(raw_in, run_naive, run_opt, 0, &res);
        }

        float active_score = run_naive ? res.cpd_score_naive : res.cpd_score_opt;
        int cp_trig = run_naive ? res.cp_triggered_naive : res.cp_triggered_opt;
        int is_anomaly = cp_trig;

        if (cp_trig) {
            g_consec_anomaly_steps++;
            g_alert_hold_until_ms = now_ms + 320u;
        } else {
            g_consec_anomaly_steps = 0;
        }

        // Update 5x5 RGB LED Matrix Visual Status:
        //   - Normal Driving Steps (score < 0.08499358): Bright Green Cross (+)
        //   - Change-Point Event Steps (score >= 0.08499358, 318 CPs across 5 trips): Red Cross (X)
        if (cp_trig) {
            atom_led_draw_pattern(BITMAP_ANOMALY_X, 255, 0, 0);
        } else if (now_ms < g_alert_hold_until_ms) {
            if ((now_ms / 80u) & 1u) {
                atom_led_draw_pattern(BITMAP_ANOMALY_X, 255, 0, 0);
            } else {
                atom_led_draw_pattern(BITMAP_ANOMALY_X, 140, 0, 0);
            }
        } else {
            atom_led_draw_pattern(BITMAP_NORMAL_PLUS, 0, 220, 30);
        }

        // Print telemetry on every Change-Point step or every 10 normal steps
        if (cp_trig || (g_live_step_counter % 10u == 0u)) {
            const char *mstr = (g_atom_engine_mode == 0) ? "NAIVE" : ((g_atom_engine_mode == 1) ? "OPT" : "DUAL");
            const char *tname = FULL_H_TRIP_NAMES[g_full_h_trip_idx];
            int gt_drv = (int)FULL_H_TRIP_DRIVER[g_full_h_trip_idx];
            printf("@LIVE:{\"step\":%u,\"trip\":\"%s\",\"trip_id\":%d,\"gt_drv\":%d,"
                   "\"sim_idx\":%d,\"cp_id\":%d,\"mode\":\"%s\","
                   "\"ax\":%.3f,\"ay\":%.3f,\"az\":%.3f,"
                   "\"score\":%.5f,\"gt_score\":%.5f,\"cp\":%d,"
                   "\"mlp\":%d,\"svc\":%d,\"rf\":%d,\"knn\":%d,"
                   "\"us_opt\":%.2f,\"us_naive\":%.2f}\n",
                   (unsigned)g_live_step_counter, tname, g_full_h_trip_idx, gt_drv,
                   sim_s_idx, sim_ev_idx, mstr,
                   (double)ax, (double)ay, (double)az,
                   (double)active_score, (double)gt_score, cp_trig,
                   res.pred_naive_mlp, res.pred_naive_svc, res.pred_naive_rf, res.pred_naive_knn,
                   (double)res.cycles_opt / 240.0, (double)res.cycles_naive / 240.0);
        }
    }
}
