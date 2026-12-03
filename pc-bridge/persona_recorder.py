#!/usr/bin/env python3
"""
PersonaVRC Record / Replay / Inspect / Synthetic Generator for VRCFT & VRChat Debugging.

Compact binary capture format (`.pvrc`, ~10.4 KB/s at 90 Hz):
  Header (16 bytes):  magic="PVRC" (4B) | version=1 (<H) | reserved=0 (<H) | unix_start (<d)
  Record (116 bytes): rel_time_sec (<d) | raw_108_byte_packet (108B)

Subcommands:
  record   Capture live Vision Pro 90 Hz packets to .pvrc (with optional live pass-through to VRCFT)
  replay   Stream a .pvrc capture into VRCFT (UDP 127.0.0.1:9095) or VRChat native /tracking/face/v1
  synth    Generate (and optionally stream) a synthetic saccade/blink/expression .pvrc test capture
  inspect  Print capture stats, active UE channel summary, and optional CSV export
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import BinaryIO, Iterator, Optional

from persona_vrc_bridge import (
    PACKET_SIZE,
    PAYLOAD_SIZE,
    UE_NAMES,
    encode_osc_face_v1_blob,
    format_monitor_line,
    is_newer_sequence,
    unpack_108_packet,
)

PVRC_MAGIC = b"PVRC"
PVRC_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sHHd")  # 16 bytes
RECORD_STRUCT = struct.Struct("<d108s")  # 116 bytes


@dataclass
class RecordedFrame:
    rel_time: float
    packet_108: bytes


class PVRCRecorder:
    """Streaming writer for `.pvrc` binary captures."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fp: BinaryIO = open(path, "wb")
        self._start_mono: Optional[float] = None
        self.frame_count: int = 0
        self._fp.write(HEADER_STRUCT.pack(PVRC_MAGIC, PVRC_VERSION, 0, time.time()))
        self._fp.flush()

    def write(self, packet_108: bytes, mono_now: Optional[float] = None) -> float:
        if len(packet_108) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(packet_108)}")
        t = time.monotonic() if mono_now is None else mono_now
        if self._start_mono is None:
            self._start_mono = t
        rel = max(0.0, t - self._start_mono)
        self._fp.write(RECORD_STRUCT.pack(rel, packet_108))
        self.frame_count += 1
        return rel

    def write_at(self, rel_time: float, packet_108: bytes) -> None:
        if len(packet_108) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(packet_108)}")
        self._fp.write(RECORD_STRUCT.pack(max(0.0, rel_time), packet_108))
        self.frame_count += 1

    def flush(self) -> None:
        self._fp.flush()

    def close(self) -> None:
        self._fp.flush()
        self._fp.close()

    def __enter__(self) -> "PVRCRecorder":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_pvrc(path: str) -> tuple[float, list[RecordedFrame]]:
    """Load all frames from a `.pvrc` capture file."""
    with open(path, "rb") as fp:
        hdr = fp.read(HEADER_STRUCT.size)
        if len(hdr) < HEADER_STRUCT.size:
            raise ValueError("Truncated .pvrc header")
        magic, version, _flags, start_unix = HEADER_STRUCT.unpack(hdr)
        if magic != PVRC_MAGIC:
            raise ValueError(f"Invalid magic {magic!r}; expected {PVRC_MAGIC!r}")
        if version != PVRC_VERSION:
            raise ValueError(f"Unsupported .pvrc version {version}")

        frames: list[RecordedFrame] = []
        while True:
            chunk = fp.read(RECORD_STRUCT.size)
            if not chunk:
                break
            if len(chunk) < RECORD_STRUCT.size:
                break
            rel_time, pkt = RECORD_STRUCT.unpack(chunk)
            frames.append(RecordedFrame(rel_time=rel_time, packet_108=pkt))
    return start_unix, frames


def rewrite_sequence(packet_108: bytes, new_seq: int) -> bytes:
    """Replace bytes [0..3] with a fresh monotonic sequence so looped replays are never dropped."""
    return struct.pack("<I", new_seq & 0xFFFFFFFF) + packet_108[4:]


def generate_synthetic_frames(duration_sec: float = 10.0, fps: float = 90.0) -> list[RecordedFrame]:
    """Generate a rich 90 Hz synthetic test capture exercising eyes, blinks, brows, jaw, smile, pucker & tongue."""
    total = max(1, int(round(duration_sec * fps)))
    dt = 1.0 / fps
    frames: list[RecordedFrame] = []

    gaze_targets = [(0.0, 0.0), (0.65, 0.25), (-0.70, 0.15), (0.45, -0.45), (-0.50, -0.30)]

    for i in range(total):
        t = i * dt
        payload = bytearray(PAYLOAD_SIZE)

        # Smooth minimum-jerk saccade transitions every 1.6s
        slot_f = t / 1.6
        slot = int(slot_f) % len(gaze_targets)
        prev_slot = (slot - 1) % len(gaze_targets)
        local_t = (slot_f - int(slot_f)) * 1.6
        if local_t < 0.06:
            tau = local_t / 0.06
            s = tau * tau * (3.0 - 2.0 * tau)
            gx = gaze_targets[prev_slot][0] + (gaze_targets[slot][0] - gaze_targets[prev_slot][0]) * s
            gy = gaze_targets[prev_slot][1] + (gaze_targets[slot][1] - gaze_targets[prev_slot][1]) * s
        else:
            gx, gy = gaze_targets[slot]

        # Slight natural convergence (+0.08)
        rx = max(-1.0, min(1.0, gx - 0.04))
        lx = max(-1.0, min(1.0, gx + 0.04))
        ry = max(-1.0, min(1.0, gy))
        ly = ry

        payload[0] = int(round(max(0.0, rx) * 255))   # EyeLookOutRight
        payload[1] = int(round(max(0.0, -rx) * 255))  # EyeLookInRight
        payload[2] = int(round(max(0.0, ry) * 255))   # EyeLookUpRight
        payload[3] = int(round(max(0.0, -ry) * 255))  # EyeLookDownRight
        payload[4] = int(round(max(0.0, -lx) * 255))  # EyeLookOutLeft
        payload[5] = int(round(max(0.0, lx) * 255))   # EyeLookInLeft
        payload[6] = int(round(max(0.0, ly) * 255))   # EyeLookUpLeft
        payload[7] = int(round(max(0.0, -ly) * 255))  # EyeLookDownLeft

        # Procedural blink every 3.0s (45 ms close, 55 ms hold, 85 ms open)
        bt = t % 3.0
        blink = 0.0
        if 2.60 <= bt < 2.645:
            u = (bt - 2.60) / 0.045
            blink = u * u * u
        elif 2.645 <= bt < 2.700:
            blink = 1.0
        elif 2.700 <= bt < 2.785:
            u = (bt - 2.700) / 0.085
            blink = 1.0 - (u * u * (3.0 - 2.0 * u))
        payload[8] = int(round(blink * 255))
        payload[9] = int(round(blink * 255))

        # Phased expression choreography so every avatar blendshape group is easy to verify
        phase = t % 10.0
        def pulse(center: float, half_w: float) -> float:
            d = abs(phase - center)
            if d >= half_w:
                return 0.0
            return 0.5 * (1.0 + math.cos(math.pi * d / half_w))

        smile = pulse(1.5, 1.2)
        jaw = pulse(3.5, 1.0)
        pucker = pulse(5.2, 0.9)
        funnel = pulse(6.6, 0.8)
        brows = pulse(2.5, 1.2)
        puff = pulse(8.0, 0.9)
        tongue = pulse(9.1, 0.7)

        payload[22] = payload[23] = int(round(brows * 230))  # BrowInnerUp R/L
        payload[24] = payload[25] = int(round(brows * 190))  # BrowOuterUp R/L
        payload[30] = payload[31] = int(round(smile * 160))  # CheekSquint R/L
        payload[32] = payload[33] = int(round(puff * 220))   # CheekPuff R/L
        payload[36] = int(round(jaw * 240))                  # JawOpen
        payload[50] = payload[51] = payload[52] = payload[53] = int(round(funnel * 220))
        payload[54] = payload[55] = payload[56] = payload[57] = int(round(pucker * 230))
        payload[70] = payload[71] = int(round(smile * 240))  # MouthCornerPull R/L
        payload[86] = int(round(tongue * 230))               # TongueOut

        pkt = struct.pack("<IH", i + 1, 0x0003) + bytes(payload)
        frames.append(RecordedFrame(rel_time=t, packet_108=pkt))

    return frames


def cmd_record(args: argparse.Namespace) -> int:
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind((args.listen_host, args.listen_port))
    rx_sock.settimeout(0.20)

    fwd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.forward_port > 0 else None
    fwd_target = (args.forward_host, args.forward_port)

    last_seq: Optional[int] = None
    drops = 0
    win_start = time.monotonic()
    win_frames = 0
    last_print = 0.0
    start_ts: Optional[float] = None

    print(f"Recording udp://{args.listen_host}:{args.listen_port} -> {args.output}")
    if fwd_sock:
        print(f"Live pass-through enabled -> udp://{fwd_target[0]}:{fwd_target[1]}")
    if args.duration > 0:
        print(f"Auto-stop after {args.duration:.1f}s (or press Ctrl+C anytime)")
    else:
        print("Press Ctrl+C to stop recording.")

    with PVRCRecorder(args.output) as rec:
        try:
            while True:
                now = time.monotonic()
                if args.duration > 0 and start_ts is not None and (now - start_ts) >= args.duration:
                    break
                try:
                    data, _ = rx_sock.recvfrom(256)
                except socket.timeout:
                    continue
                if len(data) != PACKET_SIZE:
                    continue
                seq, flags, payload = unpack_108_packet(data)
                if not is_newer_sequence(seq, last_seq):
                    continue
                if last_seq is not None:
                    gap = ((seq - last_seq) & 0xFFFFFFFF) - 1
                    if 0 < gap < 1000:
                        drops += gap
                last_seq = seq

                if start_ts is None:
                    start_ts = now
                rel = rec.write(data, mono_now=now)
                if fwd_sock:
                    fwd_sock.sendto(data, fwd_target)

                win_frames += 1
                if now - last_print >= 0.25:
                    elapsed = max(0.001, now - win_start)
                    hz = win_frames / elapsed
                    if elapsed >= 1.0:
                        win_frames = 0
                        win_start = now
                    last_print = now
                    line = format_monitor_line(hz, 0.0, drops, flags, f"REC {rel:4.1f}s"[:6], payload)
                    print(f"\r{line:<135}", end="", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            rx_sock.close()
            if fwd_sock:
                fwd_sock.close()

    size_kb = os.path.getsize(args.output) / 1024.0
    print(f"\nSaved {rec.frame_count} frames ({size_kb:.1f} KB) to {args.output} (dropped={drops}).")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    _start_unix, all_frames = read_pvrc(args.input)
    if not all_frames:
        print("Capture file contains 0 frames.", file=sys.stderr)
        return 1

    # Optional slice window [start, end]
    frames = [
        f for f in all_frames
        if f.rel_time >= args.start and (args.end <= 0 or f.rel_time <= args.end)
    ]
    if not frames:
        print("No frames inside requested --start/--end window.", file=sys.stderr)
        return 1

    t0_offset = frames[0].rel_time
    clip_dur = frames[-1].rel_time - t0_offset
    speed = max(0.05, args.speed)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (args.host, args.port)
    mode_label = "VRC-OSC" if args.osc_native else "VRCFT"

    print(
        f"Replaying {len(frames)} frames ({clip_dur:.2f}s @ {speed:.2f}x) from {args.input} "
        f"-> {mode_label} udp://{target[0]}:{target[1]} (loop={args.loop})"
    )

    tx_seq = 1
    loop_idx = 0
    last_print = 0.0

    try:
        while True:
            loop_idx += 1
            wall_start = time.perf_counter()
            for idx, frame in enumerate(frames):
                target_wall = wall_start + ((frame.rel_time - t0_offset) / speed)
                while True:
                    rem = target_wall - time.perf_counter()
                    if rem <= 0:
                        break
                    if rem > 0.004:
                        time.sleep(rem - 0.002)

                pkt = rewrite_sequence(frame.packet_108, tx_seq)
                tx_seq += 1
                _seq, flags, payload = unpack_108_packet(pkt)

                if args.osc_native:
                    sock.sendto(encode_osc_face_v1_blob(payload), target)
                elif args.raw_102:
                    sock.sendto(payload, target)
                else:
                    sock.sendto(pkt, target)

                now = time.perf_counter()
                if now - last_print >= 0.20:
                    last_print = now
                    hz = (len(frames) / max(0.01, clip_dur)) * speed
                    line = format_monitor_line(hz, 0.0, 0, flags, f"PLAY#{loop_idx}"[:6], payload)
                    print(f"\r[{idx+1:5d}/{len(frames):5d}] {line:<120}", end="", flush=True)

            if not args.loop:
                break
    except KeyboardInterrupt:
        print("\nReplay stopped.")
    finally:
        sock.close()

    print(f"\nFinished replaying {tx_seq - 1} packets across {loop_idx} pass(es).")
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    frames = generate_synthetic_frames(duration_sec=args.duration, fps=args.fps)
    if args.output:
        with PVRCRecorder(args.output) as rec:
            for f in frames:
                rec.write_at(f.rel_time, f.packet_108)
        size_kb = os.path.getsize(args.output) / 1024.0
        print(f"Generated synthetic capture: {args.output} ({len(frames)} frames, {args.duration:.1f}s, {size_kb:.1f} KB)")

    if args.stream:
        # Reuse replay logic directly over generated frames
        replay_ns = argparse.Namespace(
            input=args.output,
            host=args.host,
            port=args.port,
            speed=args.speed,
            loop=args.loop,
            start=0.0,
            end=0.0,
            osc_native=args.osc_native,
            raw_102=False,
        )
        if not args.output:
            # Stream in-memory without writing disk file
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            target = (args.host, args.port)
            tx_seq = 1
            loop_idx = 0
            print(f"Streaming live synthetic 90 Hz pattern -> udp://{target[0]}:{target[1]} (Ctrl+C to stop)")
            try:
                while True:
                    loop_idx += 1
                    wall_start = time.perf_counter()
                    for f in frames:
                        target_wall = wall_start + (f.rel_time / max(0.05, args.speed))
                        rem = target_wall - time.perf_counter()
                        if rem > 0.002:
                            time.sleep(rem)
                        pkt = rewrite_sequence(f.packet_108, tx_seq)
                        tx_seq += 1
                        if args.osc_native:
                            sock.sendto(encode_osc_face_v1_blob(pkt[6:108]), target)
                        else:
                            sock.sendto(pkt, target)
                    if not args.loop:
                        break
            except KeyboardInterrupt:
                print("\nSynthetic stream stopped.")
            finally:
                sock.close()
            return 0
        return cmd_replay(replay_ns)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    start_unix, frames = read_pvrc(args.input)
    if not frames:
        print("Empty capture.")
        return 0

    dur = frames[-1].rel_time - frames[0].rel_time
    avg_hz = (len(frames) - 1) / dur if dur > 0 else 0.0
    max_vals = [0] * PAYLOAD_SIZE
    sum_vals = [0] * PAYLOAD_SIZE
    drops = 0
    last_seq: Optional[int] = None

    for f in frames:
        seq, _flags, payload = unpack_108_packet(f.packet_108)
        if last_seq is not None and is_newer_sequence(seq, last_seq):
            gap = ((seq - last_seq) & 0xFFFFFFFF) - 1
            if 0 < gap < 1000:
                drops += gap
        last_seq = seq
        for i in range(PAYLOAD_SIZE):
            v = payload[i]
            if v > max_vals[i]:
                max_vals[i] = v
            sum_vals[i] += v

    print(f"File      : {args.input}")
    print(f"Recorded  : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_unix))}")
    print(f"Frames    : {len(frames)} ({dur:.2f}s, avg {avg_hz:.1f} Hz, seq drops={drops})")
    print("Active Unified Expressions channels (peak > 0.02):")
    active = [
        (max_vals[i] / 255.0, (sum_vals[i] / len(frames)) / 255.0, i, UE_NAMES[i])
        for i in range(PAYLOAD_SIZE)
        if max_vals[i] >= 5
    ]
    for peak, mean, idx, name in sorted(active, reverse=True)[:20]:
        print(f"  [{idx:3d}] {name:<22s}  peak={peak:.2f}  mean={mean:.2f}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["rel_time_s", "seq", "flags"] + UE_NAMES)
            for f in frames:
                seq, flags, payload = unpack_108_packet(f.packet_108)
                writer.writerow([f"{f.rel_time:.6f}", seq, flags] + [f"{b/255.0:.4f}" for b in payload])
        print(f"Exported CSV -> {args.csv}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PersonaVRC Record / Replay / Synth Debugger for VRCFT")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record live 90 Hz 108B UDP packets from Vision Pro to .pvrc")
    p_rec.add_argument("output", help="Destination .pvrc file path")
    p_rec.add_argument("--listen-host", default="0.0.0.0")
    p_rec.add_argument("--listen-port", type=int, default=9095)
    p_rec.add_argument("--forward-host", default="127.0.0.1", help="Optional live forward host (e.g. VRCFT)")
    p_rec.add_argument("--forward-port", type=int, default=0, help="Optional live forward port (0=disabled)")
    p_rec.add_argument("--duration", type=float, default=0.0, help="Auto-stop seconds (0=until Ctrl+C)")

    p_rep = sub.add_parser("replay", help="Replay a .pvrc capture into VRCFT (UDP 9095) or VRChat native OSC")
    p_rep.add_argument("input", help="Source .pvrc capture file")
    p_rep.add_argument("--host", default="127.0.0.1")
    p_rep.add_argument("--port", type=int, default=9095, help="Target UDP port (default: 9095 for VRCFT module)")
    p_rep.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 0.25, 1.0, 2.0)")
    p_rep.add_argument("--loop", action="store_true", help="Loop playback continuously")
    p_rep.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_rep.add_argument("--end", type=float, default=0.0, help="End offset in seconds (0=end of clip)")
    p_rep.add_argument("--osc-native", action="store_true", help="Send VRChat native /tracking/face/v1 OSC instead of 108B UDP")
    p_rep.add_argument("--raw-102", action="store_true", help="Send raw 102B payload instead of 108B packet")

    p_syn = sub.add_parser("synth", help="Generate and/or live-stream synthetic 90 Hz tracking choreography into VRCFT")
    p_syn.add_argument("--output", default="", help="Optional .pvrc output file path")
    p_syn.add_argument("--duration", type=float, default=10.0)
    p_syn.add_argument("--fps", type=float, default=90.0)
    p_syn.add_argument("--stream", action="store_true", help="Stream immediately into VRCFT / VRChat")
    p_syn.add_argument("--loop", action="store_true", help="Loop live stream")
    p_syn.add_argument("--speed", type=float, default=1.0)
    p_syn.add_argument("--host", default="127.0.0.1")
    p_syn.add_argument("--port", type=int, default=9095)
    p_syn.add_argument("--osc-native", action="store_true")

    p_ins = sub.add_parser("inspect", help="Inspect a .pvrc capture and optionally export CSV")
    p_ins.add_argument("input", help="Source .pvrc capture file")
    p_ins.add_argument("--csv", default="", help="Optional CSV export path")

    args = parser.parse_args()
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "synth":
        return cmd_synth(args)
    if args.cmd == "inspect":
        return cmd_inspect(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
