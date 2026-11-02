#!/usr/bin/env bash
set -euo pipefail

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SUITE_DIR}"

echo "================================================================================"
echo " [Step 1/2] Running Host Digital-Twin & USB Protocol Verification (--self-test)"
echo "================================================================================"
make test-host

echo ""
echo "================================================================================"
echo " [Step 2/2] Building & Running ARM Cortex-M4F Bare-Metal QEMU Verification"
echo "================================================================================"
make test-m4

echo ""
echo "================================================================================"
echo " ALL PORTING SUITE TESTS PASSED SUCCESSFULLY!"
echo "================================================================================"
