#!/usr/bin/env python3
"""Export all 5 H_testing driving trips into include/cpbw_full_h_testing.h."""

import csv
import os
from pathlib import Path

DI_ONLINE_DIR = Path(
    os.environ.get(
        "DI_ONLINE_DIR",
        Path(__file__).resolve().parent.parent.parent / "DI_Online",
    )
)
OUT_HEADER = Path(__file__).resolve().parent.parent / "include" / "cpbw_full_h_testing.h"

TRIPS = [
    ("A_H_trip_9", 0),
    ("A_H_trip_10", 0),
    ("A_H_trip_11", 0),
    ("B_H_trip_2", 1),
    ("C_H_trip_1", 2),
]


def main():
    test_dir = DI_ONLINE_DIR / "data" / "H_testing"
    samples = []
    offsets, lengths, drivers = [], [], []
    for name, drv in TRIPS:
        csv_path = test_dir / f"{name}.csv"
        offsets.append(len(samples))
        rows = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append((float(row["Ax"]), float(row["Ay"]), float(row["Az"])))
        samples.extend(rows)
        lengths.append(len(rows))
        drivers.append(drv)

    lines = [
        "#ifndef CPBW_FULL_H_TESTING_H",
        "#define CPBW_FULL_H_TESTING_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define FULL_H_NUM_TRIPS {len(TRIPS)}",
        f"#define FULL_H_TOTAL_SAMPLES {len(samples)}",
        "",
        "static const char* const FULL_H_TRIP_NAMES[FULL_H_NUM_TRIPS] = {",
        "    " + ", ".join(f'"{t[0]}"' for t in TRIPS),
        "};",
        "",
        "static const int32_t FULL_H_TRIP_OFFSETS[FULL_H_NUM_TRIPS] = { "
        + ", ".join(str(x) for x in offsets)
        + " };",
        "static const int32_t FULL_H_TRIP_LENGTHS[FULL_H_NUM_TRIPS] = { "
        + ", ".join(str(x) for x in lengths)
        + " };",
        "static const uint8_t FULL_H_TRIP_DRIVER[FULL_H_NUM_TRIPS] = { "
        + ", ".join(str(x) for x in drivers)
        + " };",
        "",
        f"static const float FULL_H_RAW[{len(samples)}][3] = {{",
    ]
    for ax, ay, az in samples:
        lines.append(f"    {{ {ax:.8ef}f, {ay:.8ef}f, {az:.8ef}f }}".replace("ef", "e"))
    lines[-1] = lines[-1]
    for i in range(len(lines) - len(samples), len(lines) - 1):
        lines[i] += ","
    lines.append("};")
    lines.append("")
    lines.append("#endif // CPBW_FULL_H_TESTING_H")
    OUT_HEADER.write_text("\n".join(lines) + "\n")
    print(f"Exported {len(samples)} samples across {len(TRIPS)} trips -> {OUT_HEADER}")


if __name__ == "__main__":
    main()
