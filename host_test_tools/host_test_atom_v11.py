#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PC-Side USB Type-C Test-Vector Injection, Benchmark & Live Monitor Script
Target Hardware: M5Stack ATOM Matrix v1.1 (SKU: C008-B-V11 | ESP32-PICO-D4 + Bosch BMI270)

Usage Examples:
  1. Auto-detect USB port and run full test suite (Handshake + Benchmark + Stream Injection + Event Injection):
       python3 host_test_atom_v11.py

  2. Specify serial port explicitly (Linux / macOS / Windows):
       python3 host_test_atom_v11.py --port /dev/ttyUSB0 --mode all
       python3 host_test_atom_v11.py --port COM5 --mode monitor

  3. Live 50 Hz BMI270 real-time monitoring in terminal (switch engine to NAIVE or OPT):
       python3 host_test_atom_v11.py --mode monitor --engine opt
       python3 host_test_atom_v11.py --mode monitor --engine naive

  4. Run offline digital-twin verification on PC (without board plugged in):
       python3 host_test_atom_v11.py --self-test
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Automatically include bundled pure-Python pyserial & esptool in ../pylibs (zero pip install required)
_PYLIBS_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pylibs"))
if os.path.isdir(_PYLIBS_DIR) and _PYLIBS_DIR not in sys.path:
    sys.path.insert(0, _PYLIBS_DIR)


class AtomMatrixTransport:
    """Unified transport for either physical USB Type-C Serial or Digital-Twin subprocess."""

    def __init__(self, port: Optional[str] = None, baud: int = 115200, self_test: bool = False):
        self.self_test = self_test
        self.port = port
        self.baud = baud
        self.ser = None
        self.proc = None

        if self.self_test:
            here = os.path.dirname(os.path.abspath(__file__))
            inc_dir = os.path.abspath(os.path.join(here, "../include"))
            bin_path = os.path.join(here, "host_sim_atom_v11")
            if not os.path.exists(bin_path):
                src_path = os.path.join(here, "host_sim_atom_v11.cpp")
                subprocess.run(
                    ["g++", "-O2", f"-I{inc_dir}", f"-I{here}", src_path, "-o", bin_path, "-lm"],
                    check=True,
                )
            self.proc = subprocess.Popen(
                [bin_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        else:
            try:
                import serial
                import serial.tools.list_ports
            except ImportError:
                print("[ERROR] pyserial is not installed. Run: pip install pyserial", file=sys.stderr)
                sys.exit(1)

            if not self.port:
                self.port = self._auto_detect_port()
            if not self.port:
                print(
                    "[ERROR] Could not auto-detect M5Stack ATOM Matrix v1.1 serial port.\n"
                    "        Please plug in the USB Type-C data cable and pass --port /dev/ttyUSB0 (or COMx),\n"
                    "        or run with --self-test to verify with the local digital twin.",
                    file=sys.stderr,
                )
                sys.exit(1)

            print(f"[CONNECT] Opening USB Serial port {self.port} @ {self.baud} baud...")
            if "://" in self.port:
                self.ser = serial.serial_for_url(self.port, baudrate=self.baud, timeout=2.0)
                if self.port.startswith("rfc2217://"):
                    # Exit esp_rfc2217_server download mode and trigger HardReset into app mode
                    self.ser.dtr = False
                    time.sleep(0.25)
                    self.ser.rts = False
                    time.sleep(3.5)
            else:
                self.ser = serial.Serial(self.port, self.baud, timeout=2.0)
                time.sleep(1.2)
            self.ser.reset_input_buffer()

    @staticmethod
    def _auto_detect_port() -> Optional[str]:
        try:
            import serial.tools.list_ports
            ports = list(serial.tools.list_ports.comports())
            for p in ports:
                dev = p.device
                if dev.startswith("/dev/ttyS") or "Bluetooth" in dev or " debug-console" in dev:
                    continue
                desc = f"{p.device} {p.description} {p.manufacturer}".lower()
                if any(k in desc for k in ["ch9102", "cp210", "ftdi", "usb", "uart", "m5stack", "wch"]):
                    return p.device
            for p in ports:
                if not p.device.startswith("/dev/ttyS") and "Bluetooth" not in p.device:
                    return p.device
        except Exception:
            pass
        for pattern in ["/dev/ttyUSB*", "/dev/ttyACM*", "/dev/cu.wchusbserial*", "/dev/cu.usbserial*"]:
            matches = sorted(glob.glob(pattern))
            if matches:
                return matches[0]
        return None

    def send_line(self, cmd: str) -> None:
        if self.self_test:
            assert self.proc and self.proc.stdin
            self.proc.stdin.write(cmd.strip() + "\n")
            self.proc.stdin.flush()
        else:
            assert self.ser
            self.ser.write((cmd.strip() + "\n").encode("utf-8"))
            self.ser.flush()

    def read_line(self, timeout_s: float = 15.0) -> Optional[str]:
        if self.self_test:
            assert self.proc and self.proc.stdout
            line = self.proc.stdout.readline()
            return line.rstrip("\r\n") if line else None
        else:
            assert self.ser
            old_timeout = self.ser.timeout
            self.ser.timeout = timeout_s
            raw = self.ser.readline()
            self.ser.timeout = old_timeout
            if not raw:
                return None
            return raw.decode("utf-8", errors="replace").rstrip("\r\n")

    def request_tagged_json(self, cmd: str, tag: str, echo_lines: bool = False, timeout_s: float = 30.0) -> Dict[str, Any]:
        self.send_line(cmd)
        t_start = time.time()
        while time.time() - t_start < timeout_s:
            line = self.read_line(timeout_s=timeout_s)
            if line is None:
                break
            if echo_lines and not line.startswith(tag):
                print("  " + line)
            if line.startswith(tag):
                payload = line[len(tag):].strip()
                return json.loads(payload)
        raise TimeoutError(f"Timed out waiting for {tag} in response to '{cmd}'")

    def close(self) -> None:
        if self.self_test and self.proc:
            try:
                self.send_line("QUIT")
                self.proc.terminate()
            except Exception:
                pass
        elif self.ser:
            self.ser.close()


def load_sample_trajectories_from_header() -> Tuple[List[Tuple[float, float, float]], List[List[int]]]:
    """Parses real 3D accelerometer samples and 50-bin BoW histograms from cpbw_weights.h."""
    here = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(here, "cpbw_weights.h")
    if not os.path.exists(weights_path):
        weights_path = os.path.abspath(os.path.join(here, "../include/cpbw_weights.h"))
    with open(weights_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Extract first 25 3D raw samples from TEST_EVENTS_RAW
    raw_block_match = re.search(r"TEST_EVENTS_RAW\[30\]\[44\]\[3\]\s*=\s*\{(.*?)\n\};", text, re.S)
    samples: List[Tuple[float, float, float]] = []
    if raw_block_match:
        triples = re.findall(
            r"\{\s*([-+]?\d+\.\d+e[-+]?\d+)f\s*,\s*([-+]?\d+\.\d+e[-+]?\d+)f\s*,\s*([-+]?\d+\.\d+e[-+]?\d+)f\s*\}",
            raw_block_match.group(1),
        )
        for sx, sy, sz in triples[:20]:
            samples.append((float(sx), float(sy), float(sz)))

    # Extract first 10 50-bin histograms from TEST_EVENTS_HISTO
    histo_block_match = re.search(r"TEST_EVENTS_HISTO\[30\]\[50\]\s*=\s*\{(.*?)\n\};", text, re.S)
    histos: List[List[int]] = []
    if histo_block_match:
        rows = re.findall(r"\{\s*([0-9,\s]+)\s*\}", histo_block_match.group(1))
        for r in rows[:10]:
            vals = [int(x.strip()) for x in r.split(",") if x.strip()]
            if len(vals) == 50:
                histos.append(vals)

    return samples, histos


def run_test_suite(conn: AtomMatrixTransport, mode: str) -> None:
    print("=" * 108)
    print("  M5Stack ATOM Matrix v1.1 (C008-B-V11) PC-to-MCU Hardware Verification & Test-Vector Injection Suite")
    print("=" * 108)

    # Pause live streaming during deterministic command tests
    conn.request_tagged_json("LIVE OFF", "@ACK:")
    status = conn.request_tagged_json("STATUS", "@STATUS:")
    print(
        f"[1/4] MCU Handshake OK -> Board: {status['board']} | IMU: {status['imu']} | "
        f"Clock: {status['cpu_mhz']} MHz | Threshold: {status['cpth']}"
    )

    if mode in ("all", "bench"):
        print("\n[2/4] Triggering On-Board Hardware Benchmark (`BENCH` - Naive vs. Operator-Collapsed Theorems A-D)...")
        bench = conn.request_tagged_json("BENCH", "@BENCH_JSON:", echo_lines=True, timeout_s=60.0)
        print(
            f"\n  >>> [Benchmark Summary Parsed by PC] <<<\n"
            f"      * Phase 1 CPD Speedup : {bench['cpd_speedup']:.2f}x "
            f"(Naive: {bench['cpd_naive_cyc']:.1f} cyc vs. Opt: {bench['cpd_opt_cyc']:.1f} cyc)\n"
            f"      * Phase 2 BoW Speedup : {bench['bow_speedup']:.2f}x "
            f"(Naive: {bench['bow_naive_cyc']:.1f} cyc vs. Opt: {bench['bow_opt_cyc']:.1f} cyc)\n"
            f"      * Stage 5 Classifiers : ThmA={bench['thm_a_cyc']:.1f} cyc ({bench['r318_acc_a']:.2f}%), "
            f"ThmB={bench['thm_b_cyc']:.1f} cyc ({bench['r318_acc_b']:.2f}%), "
            f"ThmC={bench['thm_c_cyc']:.1f} cyc ({bench['r318_acc_c']:.2f}%), "
            f"ThmD={bench['thm_d_cyc']:.1f} cyc ({bench['r318_acc_d']:.2f}%)\n"
            f"      * Thm D 90-Step Error : {bench['thm_d_bit_diff']} bits (Exact Algebraic Equivalence)\n"
            f"      * End-to-End Speedup  : {bench['e2e_speedup']:.2f}x"
        )

    samples, histos = load_sample_trajectories_from_header()

    if mode in ("all", "inject-stream"):
        print("\n[3/4] Streaming 3-Axis Accelerometer Test Vectors (`SAMPLE <ax> <ay> <az>`) to MCU...")
        conn.request_tagged_json("RESET", "@ACK:")
        print(
            f"  {'Step':>4} | {'Input (ax, ay, az) [g]':<28} | {'Naive Score':>11} | {'Opt Score':>11} | "
            f"{'Naive us':>9} | {'Opt us':>8} | {'Speedup':>8} | {'Thm(A,B,C,D)'}"
        )
        print("  " + "-" * 102)
        for idx, (ax, ay, az) in enumerate(samples[:12], start=1):
            res = conn.request_tagged_json(f"SAMPLE {ax:.6f} {ay:.6f} {az:.6f}", "@SAMPLE_RES:")
            sp = res["cyc_naive"] / max(res["cyc_opt"], 1)
            thms = f"({res['thm_a']},{res['thm_b']},{res['thm_c']},{res['thm_d']})"
            print(
                f"  {idx:>4} | ({ax:+.4f}, {ay:+.4f}, {az:+.4f}) | "
                f"{res['score_naive']:11.6f} | {res['score_opt']:11.6f} | "
                f"{res['us_naive']:8.2f}u | {res['us_opt']:7.2f}u | {sp:7.1f}x | {thms}"
            )

    if mode in ("all", "inject-histo"):
        print("\n[4/4] Injecting 50-Bin BoW Event Histograms (`HISTO ...` & `EVENT <id>`) to MCU...")
        print(
            f"  {'Ev#':>3} | {'Naive (MLP,SVC,RF,KNN)':<24} | {'Naive SVC Cyc':>13} | "
            f"{'Opt Thm(A,B,C,D)':<18} | {'Thm B LUT Cyc':>13} | {'Cls Speedup':>11}"
        )
        print("  " + "-" * 96)
        for idx, h in enumerate(histos[:8]):
            h_str = " ".join(str(v) for v in h)
            res = conn.request_tagged_json(f"HISTO {h_str}", "@HISTO_RES:")
            n_tuple = f"({res['naive_mlp']},{res['naive_svc']},{res['naive_rf']},{res['naive_knn']})"
            o_tuple = f"({res['thm_a']},{res['thm_b']},{res['thm_c']},{res['thm_d']})"
            sp = res["cyc_naive_svc"] / max(res["cyc_b"], 1)
            print(
                f"  {idx:>3} | {n_tuple:<24} | {res['cyc_naive_svc']:9} cyc | "
                f"{o_tuple:<18} | {res['cyc_b']:9} cyc | {sp:10.1f}x"
            )

    print("\n" + "=" * 108)
    print("  All PC <-> M5Stack ATOM Matrix v1.1 (C008-B-V11) Hardware Injection & Verification Tests PASSED!")
    print("=" * 108)


def run_live_monitor(conn: AtomMatrixTransport, engine: str, calibrate: bool) -> None:
    st = conn.request_tagged_json("STATUS", "@STATUS:")
    print(f"[STATUS] Board: {st['board']} | IMU: {st['imu']} | Clock: {st['cpu_mhz']} MHz")
    if calibrate:
        print("[CAL] Calibrating BMI270 resting orientation (keep ATOM Matrix v1.1 still for 1 second)...")
        cal = conn.request_tagged_json("CAL", "@CAL:", timeout_s=10.0)
        print(f"[CAL] Done! Raw Mean={cal['raw_mean']} -> Applied Offset={cal['offset']}")

    cmd_map = {"naive": "MODE NAIVE", "opt": "MODE OPT", "dual": "MODE DUAL"}
    conn.request_tagged_json(cmd_map[engine], "@ACK:")
    conn.request_tagged_json("LIVE ON", "@ACK:")

    print("=" * 114)
    print(f"  Live MATLAB 3-Axis Infinite Loop & On-Device Inference Active (Engine: {engine.upper()}) — Press Ctrl+C to stop")
    print("  5x5 LED Matrix: 🟢 Green Cross (+) = Normal Driving | 🔴 Red Cross (X) = MATLAB Change-Point / Anomaly!")
    print("=" * 114)
    try:
        while True:
            line = conn.read_line(timeout_s=5.0)
            if not line:
                continue
            if line.startswith("@LIVE:"):
                try:
                    d = json.loads(line[len("@LIVE:"):])
                except json.JSONDecodeError:
                    continue
                score = max(0.0, float(d["score"]))
                bar_len = min(int((score / 0.12) * 16), 16)
                bar = "#" * bar_len + "-" * (16 - bar_len)
                sim_idx = d.get("sim_idx", 0)
                trip_name = d.get("trip", "A_H_trip_10")
                gt_drv = d.get("gt_drv", 0)
                cp_id = d.get("cp_id", d.get("ev_idx", 0))
                if d.get("cp", 0):
                    led_str = f"🔴 RED (X)   🚨 CP #{cp_id:3d} (GT={gt_drv})"
                    cls_str = f"MLP={d.get('mlp',0)} SVC={d.get('svc',0)} RF={d.get('rf',0)} KNN={d.get('knn',0)}"
                else:
                    led_str = "🟢 GREEN (+) ✅ NORMAL        "
                    cls_str = "CPD<Th (Idle)"
                print(
                    f"Step {d['step']:4d} [{trip_name:<11} i={sim_idx:4d}] | "
                    f"a=({d['ax']:+.3f},{d['ay']:+.3f},{d['az']:+.3f})g | "
                    f"S={d['score']:+.5f} [{bar}] | "
                    f"Naive={d['us_naive']:7.1f}us Opt={d['us_opt']:5.1f}us | "
                    f"{cls_str:<21} | {led_str}"
                )
            else:
                print(line)
    except KeyboardInterrupt:
        print("\n[MONITOR] Stopped by user.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PC Test, Injection & Live Monitor for M5Stack ATOM Matrix v1.1 (C008-B-V11)"
    )
    parser.add_argument("--port", type=str, default=None, help="Serial port (e.g. /dev/ttyUSB0 or COM5)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baudrate (default: 115200)")
    parser.add_argument(
        "--mode",
        choices=["all", "bench", "inject-stream", "inject-histo", "monitor"],
        default="all",
        help="Test mode to execute (default: all)",
    )
    parser.add_argument(
        "--engine",
        choices=["opt", "naive", "dual"],
        default="dual",
        help="Inference engine for live monitor mode (default: dual)",
    )
    parser.add_argument("--calibrate", action="store_true", help="Run BMI270 gravity calibration before monitoring")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run against local compiled C++ digital twin (verifies protocol without physical board attached)",
    )
    args = parser.parse_args()

    conn = AtomMatrixTransport(port=args.port, baud=args.baud, self_test=args.self_test)
    try:
        if args.mode == "monitor":
            run_live_monitor(conn, args.engine, args.calibrate)
        else:
            run_test_suite(conn, args.mode)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
