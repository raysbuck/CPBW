// ============================================================================
// Host Digital-Twin of M5Stack ATOM Matrix v1.1 (C008-B-V11) Firmware
// Compiles `cpbw_atom_v11_engine.h` directly under C++ (g++) and speaks the
// exact USB Serial protocol over stdin/stdout for `host_test_atom_v11.py --self-test`
// ============================================================================

#include "cpbw_atom_v11_engine.h"

int main(int argc, char **argv) {
    cpbw_atom_reset_state();

    if (argc > 1 && strcmp(argv[1], "--bench-only") == 0) {
        cpbw_atom_run_full_benchmark();
        return 0;
    }

    char line[2048];
    while (fgets(line, sizeof(line), stdin) != NULL) {
        if (strncmp(line, "QUIT", 4) == 0 || strncmp(line, "EXIT", 4) == 0) {
            break;
        }
        cpbw_atom_process_command(line, "Bosch_BMI270_Sim (v1.1 C008-B-V11)");
    }
    return 0;
}
