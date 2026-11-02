// ============================================================================
// Seeed Studio XIAO nRF52840 Sense (ARM Cortex-M4F @ 64 MHz + 1MB Flash + 256KB SRAM)
// In-MCU CPBW Out-of-Band (OOB) Physical-Layer XDR Firmware
//   - Onboard IMU: ST LSM6DS3TR-C (via Seeed_Arduino_LSM6DS3 library on internal I2C 0x6A)
//   - Cycle Timer: ARM CoreDebug DWT->CYCCNT (0xE0001004) hardware cycle register
//   - Optional Wi-Fi OOB Bridge: UART1 (D6=TX, D7=RX @ 115200 bps -> XIAO ESP32C3)
//   - Shares 100% identical USB Serial JSON protocol with host_test_atom_v11.py!
// ============================================================================

#include <Arduino.h>
#include <LSM6DS3.h>
#include <Wire.h>
#include "cpbw_atom_v11_engine.h"

static LSM6DS3 g_imu(I2C_MODE, 0x6A);
static const char *g_imu_name = "ST_LSM6DS3TR-C (XIAO_nRF52840_Sense)";
static char g_serial_buf[1024];
static size_t g_serial_pos = 0;
static uint32_t g_last_sample_ms = 0;
static uint32_t g_live_step_counter = 0;
static int g_consec_anomaly_steps = 0;

static void xiao_set_rgb(bool r_on, bool g_on, bool b_on) {
    // XIAO nRF52840 onboard RGB LED is active-LOW
    digitalWrite(LED_RED,   r_on ? LOW : HIGH);
    digitalWrite(LED_GREEN, g_on ? LOW : HIGH);
    digitalWrite(LED_BLUE,  b_on ? LOW : HIGH);
}

static void calibrate_lsm6ds3_orientation(void) {
    xiao_set_rgb(false, false, true);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    const int N_CAL = 50;
    for (int i = 0; i < N_CAL; i++) {
        sx += g_imu.readFloatAccelX();
        sy += g_imu.readFloatAccelY();
        sz += g_imu.readFloatAccelZ();
        delay(15);
    }
    sx /= (float)N_CAL;
    sy /= (float)N_CAL;
    sz /= (float)N_CAL;
    g_atom_cal_offset[0] = 0.060f - sx;
    g_atom_cal_offset[1] = 0.020f - sy;
    g_atom_cal_offset[2] = 0.900f - sz;
    cpbw_atom_reset_state();
    printf("@CAL:{\"status\":\"OK\",\"raw_mean\":[%.4f,%.4f,%.4f],\"offset\":[%.4f,%.4f,%.4f]}\n",
           (double)sx, (double)sy, (double)sz,
           (double)g_atom_cal_offset[0], (double)g_atom_cal_offset[1], (double)g_atom_cal_offset[2]);
    xiao_set_rgb(false, true, false);
}

void setup() {
    pinMode(LED_RED, OUTPUT);
    pinMode(LED_GREEN, OUTPUT);
    pinMode(LED_BLUE, OUTPUT);
    xiao_set_rgb(false, false, true);

    Serial.begin(115200);
    Serial1.begin(115200); // Optional UART TX/RX bridge to XIAO ESP32C3
    delay(300);

    init_timer();          // Enable ARM CoreDebug DWT->CYCCNT cycle counter
    if (g_imu.begin() != 0) {
        g_imu_name = "LSM6DS3TR-C_INIT_WARN";
    }
    cpbw_atom_reset_state();

    printf("\n==========================================================================================\n");
    printf("  Seeed XIAO nRF52840 Sense (ARM Cortex-M4F @ 64MHz) In-MCU CPBW OOB Monitor Ready\n");
    printf("  * IMU Sensor : %s\n", g_imu_name);
    printf("  * Serial Cmd : PING | STATUS | BENCH | MODE NAIVE | MODE OPT | SAMPLE x y z | HISTO ...\n");
    printf("==========================================================================================\n");

    cpbw_atom_run_full_benchmark();
    xiao_set_rgb(false, true, false);
    g_last_sample_ms = millis();
}

void loop() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n') {
            g_serial_buf[g_serial_pos] = '\0';
            if (strncmp(g_serial_buf, "CAL", 3) == 0) {
                calibrate_lsm6ds3_orientation();
            } else {
                xiao_set_rgb(false, false, true);
                cpbw_atom_process_command(g_serial_buf, g_imu_name);
                xiao_set_rgb(false, true, false);
            }
            g_serial_pos = 0;
        } else if (c != '\r' && g_serial_pos + 1 < sizeof(g_serial_buf)) {
            g_serial_buf[g_serial_pos++] = c;
        }
    }

    uint32_t now_ms = millis();
    if (g_atom_live_enabled && (now_ms - g_last_sample_ms >= 20u)) {
        g_last_sample_ms = now_ms;
        g_live_step_counter++;

        float raw_in[3] = {
            g_imu.readFloatAccelX(),
            g_imu.readFloatAccelY(),
            g_imu.readFloatAccelZ()
        };

        int run_naive = (g_atom_engine_mode == 0 || g_atom_engine_mode == 2) ? 1 : 0;
        int run_opt   = (g_atom_engine_mode == 1 || g_atom_engine_mode == 2) ? 1 : 0;

        CPBW_Atom_Step_Result res;
        cpbw_atom_run_step(raw_in, run_naive, run_opt, 0, &res);

        float active_score = run_opt ? res.cpd_score_opt : res.cpd_score_naive;
        int cp_trig = run_opt ? res.cp_triggered_opt : res.cp_triggered_naive;
        int is_anomaly = 0;

        if (cp_trig) {
            int votes = res.pred_thm_a + res.pred_thm_b + res.pred_thm_c + res.pred_thm_d;
            is_anomaly = (votes >= 2) ? 1 : 0;
            if (is_anomaly) {
                g_consec_anomaly_steps++;
                xiao_set_rgb(true, false, false);
                Serial1.printf("@ALERT:{\"step\":%u,\"score\":%.5f,\"votes\":%d}\n",
                               (unsigned)g_live_step_counter, (double)active_score, votes);
            } else {
                g_consec_anomaly_steps = 0;
                xiao_set_rgb(true, true, false);
            }
        } else {
            g_consec_anomaly_steps = 0;
            xiao_set_rgb(false, true, false);
        }

        if (cp_trig || (g_live_step_counter % 10u == 0u)) {
            const char *mstr = (g_atom_engine_mode == 0) ? "NAIVE" : ((g_atom_engine_mode == 1) ? "OPT" : "DUAL");
            printf("@LIVE:{\"step\":%u,\"mode\":\"%s\",\"ax\":%.3f,\"ay\":%.3f,\"az\":%.3f,"
                   "\"score\":%.5f,\"cp\":%d,\"anomaly\":%d,\"consec\":%d,"
                   "\"us_opt\":%.2f,\"us_naive\":%.2f}\n",
                   (unsigned)g_live_step_counter, mstr,
                   (double)raw_in[0], (double)raw_in[1], (double)raw_in[2],
                   (double)active_score, cp_trig, is_anomaly, g_consec_anomaly_steps,
                   (double)res.cycles_opt / 64.0, (double)res.cycles_naive / 64.0);
        }
    }
}
