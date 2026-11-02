#ifndef CPD_COMMON_H
#define CPD_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// ============================================================================
// Cross-Platform Hardware Cycle Counter & Timer HAL
// Supports:
//   1. ESP32 Xtensa LX6 (M5Stack ATOM Matrix v1.1 C008-B-V11) -> rsr ccount
//   2. ESP32-C3 / RISC-V (XIAO ESP32C3)                       -> rdcycle / esp_cpu
//   3. ARM Cortex-M4F Bare-Metal / QEMU (-DBARE_METAL_M4)     -> SysTick + Vector Table
//   4. ARM Cortex-M4F RTOS / Arduino (Seeed XIAO nRF52840)    -> CoreDebug DWT->CYCCNT
//   5. Host PC Digital-Twin (Linux / macOS)                   -> CLOCK_MONOTONIC
// ============================================================================

#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32) || defined(__XTENSA__)
#include <Arduino.h>
static inline void init_timer(void) {}

static inline uint32_t atom_read_cycles(void) {
#if defined(__XTENSA__)
    uint32_t ccount;
    __asm__ __volatile__("rsr %0, ccount" : "=a"(ccount));
    return ccount;
#elif defined(__riscv)
    uint32_t ccount;
    __asm__ __volatile__("rdcycle %0" : "=r"(ccount));
    return ccount;
#else
    return (uint32_t)ESP.getCycleCount();
#endif
}

static inline uint64_t get_time_value(void) {
    return (uint64_t)atom_read_cycles();
}

static inline uint64_t atom_read_micros(void) {
    return (uint64_t)micros();
}
#define TIME_UNIT "cycles"
#define TO_UNIT(x) ((double)(x))

#elif defined(__arm__) && defined(BARE_METAL_M4)
#define SYSTICK_CTRL  (*((volatile uint32_t*)0xE000E010))
#define SYSTICK_LOAD  (*((volatile uint32_t*)0xE000E014))
#define SYSTICK_VAL   (*((volatile uint32_t*)0xE000E018))
#define CPACR         (*((volatile uint32_t*)0xE000ED88))

volatile uint32_t systick_overflows = 0;

void SysTick_Handler(void) {
    systick_overflows++;
}

static inline void init_timer(void) {
    SYSTICK_CTRL = 0;
    SYSTICK_LOAD = 0x00FFFFFF;
    SYSTICK_VAL = 0;
    systick_overflows = 0;
    SYSTICK_CTRL = 7;
    while (SYSTICK_VAL == 0) {
        __asm volatile("nop");
    }
    (void)SYSTICK_CTRL;
    systick_overflows = 0;
}

static inline uint64_t get_time_value(void) {
    __asm volatile("" ::: "memory");
    uint32_t overflows = systick_overflows;
    uint32_t val = SYSTICK_VAL;
    if ((SYSTICK_CTRL & (1 << 16)) && (val > 16777000)) {
        overflows++;
    }
    __asm volatile("" ::: "memory");
    return (uint64_t)overflows * 0x01000000ULL + (0x00FFFFFFULL - val);
}

static inline uint32_t atom_read_cycles(void) {
    return (uint32_t)get_time_value();
}

static inline uint64_t atom_read_micros(void) {
    // At 64 MHz Cortex-M4F clock: 64 cycles = 1 us
    return get_time_value() / 64ULL;
}

extern unsigned int _estack;
extern void _start(void);
void Default_Handler(void) { while (1); }
void HardFault_Handler_C(unsigned int *args) {
    printf("\n[HardFault] Stack Overflow or Invalid Memory Access! PC=0x%08x\n", args[6]);
    exit(1);
}
__attribute__((naked)) void HardFault_Handler(void) {
    __asm volatile ("tst lr, #4\n ite eq\n mrseq r0, msp\n mrsne r0, psp\n b HardFault_Handler_C\n");
}
void Reset_Handler(void) {
    CPACR |= ((3UL << 10*2) | (3UL << 11*2));
    __asm volatile ("dsb\n isb\n");
    extern uint32_t __data_loadaddr, __data_start__, __data_end__;
    uint32_t *src = &__data_loadaddr;
    uint32_t *dst = &__data_start__;
    while (dst < &__data_end__) { *dst++ = *src++; }
    extern uint32_t __bss_start__, __bss_end__;
    dst = &__bss_start__;
    while (dst < &__bss_end__) { *dst++ = 0; }
    _start();
}
__attribute__((section(".isr_vector"))) const void *vector_table[] = {
    (void *)&_estack, Reset_Handler, Default_Handler, HardFault_Handler,
    Default_Handler, Default_Handler, Default_Handler, 0, 0, 0, 0,
    Default_Handler, Default_Handler, 0, Default_Handler, SysTick_Handler
};
#define TIME_UNIT "cycles"
#define TO_UNIT(x) ((double)(x))

#elif defined(__arm__)
// ARM Cortex-M4F with Arduino / Zephyr / FreeRTOS (e.g. Seeed XIAO nRF52840 Sense)
// Uses ARM CoreDebug DEMCR + DWT->CYCCNT hardware cycle register
#define ARM_DEMCR      (*((volatile uint32_t*)0xE000EDFC))
#define ARM_DWT_CTRL   (*((volatile uint32_t*)0xE0001000))
#define ARM_DWT_CYCCNT (*((volatile uint32_t*)0xE0001004))

static inline void init_timer(void) {
    ARM_DEMCR |= (1UL << 24);   // Enable TRCENA
    ARM_DWT_CYCCNT = 0;
    ARM_DWT_CTRL |= 1UL;        // Enable CYCCNT
}

static inline uint32_t atom_read_cycles(void) {
    return ARM_DWT_CYCCNT;
}

static inline uint64_t get_time_value(void) {
    return (uint64_t)ARM_DWT_CYCCNT;
}

static inline uint64_t atom_read_micros(void) {
    return (uint64_t)(ARM_DWT_CYCCNT / 64UL);
}
#define TIME_UNIT "cycles"
#define TO_UNIT(x) ((double)(x))

#else
// Host PC Digital-Twin (Linux / macOS / POSIX)
#include <time.h>
static inline void init_timer(void) {}
static inline uint64_t get_time_value(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static inline uint32_t atom_read_cycles(void) {
    return (uint32_t)((get_time_value() * 240ULL) / 1000ULL);
}
static inline uint64_t atom_read_micros(void) {
    return get_time_value() / 1000ULL;
}
#define TIME_UNIT "ns"
#define TO_UNIT(x) ((double)(x))
#endif

static const float SIGMA_FACTORS[5] = {0.6f, 0.8f, 1.0f, 1.2f, 1.4f};
static const float LAMBDA_CANDIDATES[5] = {0.001f, 0.01f, 0.1f, 1.0f, 10.0f};

// Exact MATLAB rng(9029) relative 5-fold CV pairing:
// When cv_nu = {0, 1, 2, 3, 4}, MATLAB's 3rd randperm(5) yields cv_de = {0, 4, 2, 1, 3}
static const uint8_t MATLAB_CV_DE_MAP[5] = {0, 4, 2, 1, 3};

#define SWAP_IF_GT(a, b) do { if ((a) > (b)) { float tmp = (a); (a) = (b); (b) = tmp; } } while(0)

// 29-Step Branchless Bose-Nelson Sorting Network for 10 elements
static inline float compute_median_10(float d[10]) {
    SWAP_IF_GT(d[0], d[5]); SWAP_IF_GT(d[1], d[6]); SWAP_IF_GT(d[2], d[7]);
    SWAP_IF_GT(d[3], d[8]); SWAP_IF_GT(d[4], d[9]);
    SWAP_IF_GT(d[0], d[3]); SWAP_IF_GT(d[5], d[8]); SWAP_IF_GT(d[1], d[4]);
    SWAP_IF_GT(d[6], d[9]); SWAP_IF_GT(d[0], d[2]); SWAP_IF_GT(d[3], d[6]);
    SWAP_IF_GT(d[7], d[9]); SWAP_IF_GT(d[0], d[1]); SWAP_IF_GT(d[2], d[4]);
    SWAP_IF_GT(d[5], d[7]); SWAP_IF_GT(d[8], d[9]); SWAP_IF_GT(d[1], d[2]);
    SWAP_IF_GT(d[3], d[5]); SWAP_IF_GT(d[4], d[6]); SWAP_IF_GT(d[7], d[8]);
    SWAP_IF_GT(d[1], d[3]); SWAP_IF_GT(d[4], d[7]); SWAP_IF_GT(d[2], d[5]);
    SWAP_IF_GT(d[6], d[8]); SWAP_IF_GT(d[2], d[3]); SWAP_IF_GT(d[4], d[5]);
    SWAP_IF_GT(d[6], d[7]); SWAP_IF_GT(d[3], d[4]); SWAP_IF_GT(d[5], d[6]);
    return 0.5f * (d[4] + d[5]);
}

// Fast Quickselect / Partition Median for MATLAB's 45 pairwise distances (dist2 > 0)
static inline float compute_median_positive(float *arr, int count) {
    if (count <= 0) return 1.0f;
    for (int i = 1; i < count; i++) {
        float key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
    if (count & 1) {
        return arr[count >> 1];
    } else {
        int mid = count >> 1;
        return 0.5f * (arr[mid - 1] + arr[mid]);
    }
}

// Controlled-Error Range-Reduced 4th-Order Horner Reciprocal Kernel:
// exp(-u) = (exp(u/4))^-4 ~= (1 + t + t^2/2! + t^3/3! + t^4/4!)^-4 where t = u/4.
static inline float fast_recip_kernel(float u) {
    if (u < 0.0f) u = 0.0f;
    float t = 0.25f * u;
    float p = 1.0f + t * (1.0f + t * (0.5f + t * (0.16666667f + t * 0.041666668f)));
    float p2 = p * p;
    float p4 = p2 * p2;
    return 1.0f / p4;
}

static inline float fast_recip_kernel_svc(float u) {
    return fast_recip_kernel(u);
}

// Square-Root-Free 5x5 LDL^T Solver (100% resident in FPU registers, 0 Stack Spill, 0 Branches)
static inline __attribute__((always_inline)) void ldlt_solve_5x5(
    const float A[5][5],
    float lambda,
    const float b[5],
    float x[5]
) {
    float d0 = A[0][0] + lambda;
    if (d0 < 1e-9f) d0 = 1e-9f;
    float di0 = 1.0f / d0;
    float l10 = A[1][0] * di0;
    float l20 = A[2][0] * di0;
    float l30 = A[3][0] * di0;
    float l40 = A[4][0] * di0;

    float d1 = (A[1][1] + lambda) - l10 * l10 * d0;
    if (d1 < 1e-9f) d1 = 1e-9f;
    float di1 = 1.0f / d1;
    float l21 = (A[2][1] - l20 * l10 * d0) * di1;
    float l31 = (A[3][1] - l30 * l10 * d0) * di1;
    float l41 = (A[4][1] - l40 * l10 * d0) * di1;

    float d2 = (A[2][2] + lambda) - l20 * l20 * d0 - l21 * l21 * d1;
    if (d2 < 1e-9f) d2 = 1e-9f;
    float di2 = 1.0f / d2;
    float l32 = (A[3][2] - l30 * l20 * d0 - l31 * l21 * d1) * di2;
    float l42 = (A[4][2] - l40 * l20 * d0 - l41 * l21 * d1) * di2;

    float d3 = (A[3][3] + lambda) - l30 * l30 * d0 - l31 * l31 * d1 - l32 * l32 * d2;
    if (d3 < 1e-9f) d3 = 1e-9f;
    float di3 = 1.0f / d3;
    float l43 = (A[4][3] - l40 * l30 * d0 - l41 * l31 * d1 - l42 * l32 * d2) * di3;

    float d4 = (A[4][4] + lambda) - l40 * l40 * d0 - l41 * l41 * d1 - l42 * l42 * d2 - l43 * l43 * d3;
    if (d4 < 1e-9f) d4 = 1e-9f;
    float di4 = 1.0f / d4;

    float z0 = b[0];
    float z1 = b[1] - l10 * z0;
    float z2 = b[2] - l20 * z0 - l21 * z1;
    float z3 = b[3] - l30 * z0 - l31 * z1 - l32 * z2;
    float z4 = b[4] - l40 * z0 - l41 * z1 - l42 * z2 - l43 * z3;

    float x4 = z4 * di4;
    float x3 = z3 * di3 - l43 * x4;
    float x2 = z2 * di2 - l32 * x3 - l42 * x4;
    float x1 = z1 * di1 - l21 * x2 - l31 * x3 - l41 * x4;
    float x0 = z0 * di0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4;

    x[0] = x0; x[1] = x1; x[2] = x2; x[3] = x3; x[4] = x4;
}

#endif // CPD_COMMON_H
