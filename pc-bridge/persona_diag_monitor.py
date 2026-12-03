#!/usr/bin/env python3
"""
PersonaVRC PC Diagnostics & Profiler Receiver (UDP :9097)

Receives 2 Hz JSON profiling & expression diagnostics packets from Vision Pro,
replies with 1 Hz `PVRC_ACK:Diag` heartbeat so Vision Pro lights up `PC: Diag`,
prints a live summary, and logs compact JSONL to `captures/diag_live.jsonl`
(auto-rotated at 5 MB) for instant offline or live debugging.
"""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

DEFAULT_PORT = 9097
MAX_LOG_BYTES = 5 * 1024 * 1024


def format_line(pkt: dict) -> str:
    perf = pkt.get("perf", {})
    cal = pkt.get("cal", {})
    tng = pkt.get("tongue", {})
    chk = pkt.get("cheeks", {})
    gz = pkt.get("gaze", {})
    top = pkt.get("top", {})
    top_str = " ".join(f"{k}={v:.2f}" for k, v in list(top.items())[:5] if v >= 0.08) or "neutral"
    rgb = tng.get("rgb", [0, 0, 0])
    return (
        f"[Perf] Cam {perf.get('cam_fps', 0):4.1f}fps | Synth {perf.get('synth_fps', 0):4.1f}Hz "
        f"({perf.get('synth_us', 0):.0f}us) | Vis {perf.get('vision_ms', 0):4.1f}ms "
        f"Prb {perf.get('probe_ms', 0):3.1f}ms A:{perf.get('loop_a_ms', 0):4.1f}ms"
        f"(p95 {perf.get('loop_a_p95', 0):4.1f}) | {perf.get('mem_mb', 0):.0f}MB {perf.get('thermal', '?')} | "
        f"UDP {perf.get('udp_sent', 0)} err={perf.get('udp_err', 0)}\n"
        f"  [Cal ] active={cal.get('active')} gaze={cal.get('gaze')} perEye={cal.get('per_eye')} "
        f"smooth={cal.get('smooth')} bite={cal.get('bite_asym', 0):+.2f}({cal.get('bite_cancel')})\n"
        f"  [Tng ] pink={tng.get('pink', 0):.2f} (in={tng.get('in', 0):.2f} out={tng.get('out', 0):.2f}) "
        f"rgb={rgb} red={tng.get('red', 0):+d} flr={tng.get('flr', 0):.2f}..{tng.get('pk', 0):.2f} "
        f"gate={tng.get('gate')} -> {tng.get('val', 0):.2f}\n"
        f"  [Chk ] R({chk.get('exp_r', 0):+.1f}% sh{chk.get('sh_r', 0):+.2f} P={chk.get('puff_r', 0):.2f} S={chk.get('suck_r', 0):.2f}) "
        f"L({chk.get('exp_l', 0):+.1f}% sh{chk.get('sh_l', 0):+.2f} P={chk.get('puff_l', 0):.2f} S={chk.get('suck_l', 0):.2f})\n"
        f"  [Gaze] {gz.get('state', '?')} R({gz.get('yr', 0):+.1f},{gz.get('pr', 0):+.1f}) "
        f"L({gz.get('yl', 0):+.1f},{gz.get('pl', 0):+.1f}) DnX({gz.get('dnx_r', 0):+.2f},{gz.get('dnx_l', 0):+.2f}) | Top: {top_str}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="PersonaVRC PC Diagnostics & Profiler Receiver")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP listen port (default 9097)")
    parser.add_argument(
        "--log",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "captures" / "diag_live.jsonl",
        help="JSONL output log path",
    )
    parser.add_argument("--quiet", action="store_true", help="Write JSONL log only without console printing")
    args = parser.parse_args()

    args.log.parent.mkdir(parents=True, exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(1.0)

    if not args.quiet:
        print(f"PersonaVRC Diagnostics Receiver listening on UDP 0.0.0.0:{args.port}")
        print(f"Logging live profiling & expression telemetry -> {args.log}")
        sys.stdout.flush()

    last_ack_time = 0.0
    pkt_count = 0

    try:
        while True:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break

            now = time.time()
            if now - last_ack_time >= 1.0:
                try:
                    sock.sendto(b"PVRC_ACK:Diag", addr)
                    last_ack_time = now
                except OSError:
                    pass

            try:
                pkt = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            pkt["pc_rx_ts"] = round(now, 3)
            pkt["src_ip"] = addr[0]
            pkt_count += 1

            # Rotate log cleanly if > 5 MB
            try:
                if args.log.exists() and args.log.stat().st_size > MAX_LOG_BYTES:
                    backup = args.log.with_suffix(".jsonl.prev")
                    if backup.exists():
                        backup.unlink()
                    args.log.rename(backup)
                with args.log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(pkt, separators=(",", ":")) + "\n")
            except OSError:
                pass

            if not args.quiet and (pkt_count == 1 or pkt_count % 2 == 0):
                print(f"\n--- #{pkt_count} from {addr[0]} @ {time.strftime('%H:%M:%S')} ---")
                print(format_line(pkt))
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
