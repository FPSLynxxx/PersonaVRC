#!/usr/bin/env python3
"""
PersonaVRC PC Bridge Daemon (Windows / Linux)
Section 6.2 of the Vision Pro -> VRChat Event-Synthesized Face & Eye Tracking Spec.

Features (zero third-party pip dependencies):
  - Receives 108-byte WMM AC_VO UDP packets from Apple Vision Pro at 90 Hz (~9.72 KB/s)
  - Drops out-of-order / duplicate sequence numbers immediately
  - Packet Loss Guard: holds last valid 102B state for 50 ms, then smoothly decays
    mouth/lower-face expressions to 0 over 150 ms if link interruption persists
  - OSCQuery check for `/avatar/avatarfullfacetracking`
  - Primary Native Path: packs exact 102-byte OSC 1.0 `,b` blob (with mandatory 2-byte
    zero padding to 4-byte alignment) to `/tracking/face/v1` on 127.0.0.1:9000
  - Legacy Fallback: emits `/tracking/eye/LeftRightPitchYaw` + `/tracking/eye/EyesClosedAmount`
    and optional raw 102B localhost relay to VRCFaceTracking
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

PACKET_SIZE = 108
PAYLOAD_SIZE = 102

UE_NAMES = [
    "EyeLookOutRight", "EyeLookInRight", "EyeLookUpRight", "EyeLookDownRight",
    "EyeLookOutLeft", "EyeLookInLeft", "EyeLookUpLeft", "EyeLookDownLeft",
    "EyeClosedRight", "EyeClosedLeft", "EyeDilationRight", "EyeDilationLeft",
    "EyeConstrictRight", "EyeConstrictLeft", "EyeSquintRight", "EyeSquintLeft",
    "EyeWideRight", "EyeWideLeft", "BrowPinchRight", "BrowPinchLeft",
    "BrowLowererRight", "BrowLowererLeft", "BrowInnerUpRight", "BrowInnerUpLeft",
    "BrowOuterUpRight", "BrowOuterUpLeft", "NasalDilationRight", "NasalDilationLeft",
    "NasalConstrictRight", "NasalConstrictLeft", "CheekSquintRight", "CheekSquintLeft",
    "CheekPuffRight", "CheekPuffLeft", "CheekSuckRight", "CheekSuckLeft",
    "JawOpen", "JawRight", "JawLeft", "JawForward",
    "JawBackward", "JawClench", "JawMandibleRaise", "MouthClosed",
    "LipSuckUpperRight", "LipSuckUpperLeft", "LipSuckLowerRight", "LipSuckLowerLeft",
    "LipSuckCornerRight", "LipSuckCornerLeft", "LipFunnelUpperRight", "LipFunnelUpperLeft",
    "LipFunnelLowerRight", "LipFunnelLowerLeft", "LipPuckerUpperRight", "LipPuckerUpperLeft",
    "LipPuckerLowerRight", "LipPuckerLowerLeft", "MouthUpperUpRight", "MouthUpperUpLeft",
    "MouthUpperDeepenRight", "MouthUpperDeepenLeft", "NoseSneerRight", "NoseSneerLeft",
    "MouthLowerDownRight", "MouthLowerDownLeft", "MouthUpperRight", "MouthUpperLeft",
    "MouthLowerRight", "MouthLowerLeft", "MouthCornerPullRight", "MouthCornerPullLeft",
    "MouthCornerSlantRight", "MouthCornerSlantLeft", "MouthFrownRight", "MouthFrownLeft",
    "MouthStretchRight", "MouthStretchLeft", "MouthDimpleRight", "MouthDimpleLeft",
    "MouthRaiserUpper", "MouthRaiserLower", "MouthPressRight", "MouthPressLeft",
    "MouthTightenerRight", "MouthTightenerLeft", "TongueOut", "TongueUp",
    "TongueDown", "TongueRight", "TongueLeft", "TongueRoll",
    "TongueBendDown", "TongueCurlUp", "TongueSquish", "TongueFlat",
    "TongueTwistRight", "TongueTwistLeft", "SoftPalateClose", "ThroatSwallow",
    "NeckFlexRight", "NeckFlexLeft",
]
assert len(UE_NAMES) == PAYLOAD_SIZE


def osc_pad_string(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) % 4)) % 4
    return raw + (b"\x00" * pad)


def encode_osc_face_v1_blob(payload_102: bytes) -> bytes:
    """Encode `/tracking/face/v1` with OSC 1.0 `,b` blob + mandatory 2-byte zero pad."""
    if len(payload_102) != PAYLOAD_SIZE:
        raise ValueError(f"Expected {PAYLOAD_SIZE} payload bytes, got {len(payload_102)}")
    pad_len = (4 - (PAYLOAD_SIZE % 4)) % 4  # 2 bytes for 102 -> 104
    return (
        osc_pad_string("/tracking/face/v1")
        + osc_pad_string(",b")
        + struct.pack(">I", PAYLOAD_SIZE)
        + payload_102
        + (b"\x00" * pad_len)
    )


def encode_osc_floats(address: str, values: list[float]) -> bytes:
    tags = "," + ("f" * len(values))
    body = struct.pack(">" + ("f" * len(values)), *values)
    return osc_pad_string(address) + osc_pad_string(tags) + body


def unpack_108_packet(data: bytes) -> tuple[int, int, bytes]:
    if len(data) != PACKET_SIZE:
        raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(data)}")
    seq, flags = struct.unpack_from("<IH", data, 0)
    return seq, flags, data[6:108]


def is_newer_sequence(seq: int, last_seq: Optional[int]) -> bool:
    if last_seq is None:
        return True
    diff = (seq - last_seq) & 0xFFFFFFFF
    return 0 < diff < 0x80000000


@dataclass
class PacketLossGuard:
    """Section 6.2.4: Hold last 102B state for 50 ms, then smoothly decay mouth over 150 ms."""
    hold_sec: float = 0.050
    decay_sec: float = 0.150
    last_payload: bytearray = field(default_factory=lambda: bytearray(PAYLOAD_SIZE))
    last_rx_time: float = 0.0
    has_received: bool = False

    def on_packet(self, payload_102: bytes, now: float) -> bytes:
        self.last_payload[:] = payload_102
        self.last_rx_time = now
        self.has_received = True
        return bytes(self.last_payload)

    def sample_on_timeout(self, now: float) -> Optional[bytes]:
        if not self.has_received:
            return None
        elapsed = now - self.last_rx_time
        if elapsed <= self.hold_sec:
            return bytes(self.last_payload)
        decay_t = min(1.0, (elapsed - self.hold_sec) / self.decay_sec)
        scale = 1.0 - decay_t
        out = bytearray(self.last_payload)
        # Smoothly decay lower-face / mouth / tongue expressions (bytes 30..90) toward 0
        for idx in range(30, 91):
            out[idx] = int(round(out[idx] * scale))
        return bytes(out)


def query_vrchat_full_face_tracking(oscquery_url: str, timeout: float = 0.35) -> Optional[bool]:
    """Query `/avatar/avatarfullfacetracking` via VRChat OSCQuery HTTP JSON."""
    url = oscquery_url.rstrip("/") + "/avatar/avatarfullfacetracking"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            val = data.get("VALUE")
            if isinstance(val, list) and val:
                return bool(val[0])
            if isinstance(val, bool):
                return val
    except Exception:
        return None
    return None


def emit_legacy_eye_osc(osc_sock: socket.socket, target: tuple[str, int], payload_102: bytes) -> None:
    """Fallback for avatars without native full face tracking: 90 Hz gaze + procedural blink."""
    max_deg = 32.0
    r_yaw = (payload_102[0] - payload_102[1]) / 255.0 * max_deg
    r_pitch = (payload_102[2] - payload_102[3]) / 255.0 * max_deg
    l_yaw = (payload_102[5] - payload_102[4]) / 255.0 * max_deg
    l_pitch = (payload_102[6] - payload_102[7]) / 255.0 * max_deg
    closed = (payload_102[8] + payload_102[9]) / (2.0 * 255.0)

    osc_sock.sendto(
        encode_osc_floats("/tracking/eye/LeftRightPitchYaw", [l_pitch, l_yaw, r_pitch, r_yaw]),
        target,
    )
    osc_sock.sendto(
        encode_osc_floats("/tracking/eye/EyesClosedAmount", [closed]),
        target,
    )


def format_monitor_line(
    hz: float,
    jitter_ms: float,
    drops: int,
    flags: int,
    mode: str,
    payload: bytes,
) -> str:
    flag_str = (
        ("F" if (flags & 1) else "-")
        + ("E" if (flags & 2) else "-")
        + ("O" if (flags & 4) else "-")
    )
    r_yaw = (payload[0] - payload[1]) / 255.0 * 32.0
    r_pitch = (payload[2] - payload[3]) / 255.0 * 32.0
    blink_r = payload[8] / 255.0
    blink_l = payload[9] / 255.0
    jaw = payload[36] / 255.0
    smile = max(payload[70], payload[71]) / 255.0

    # Find top 3 non-eye expressions
    ranked = sorted(
        ((payload[i], UE_NAMES[i]) for i in range(14, 91) if payload[i] >= 12),
        reverse=True,
    )[:3]
    top_str = ", ".join(f"{name}={val/255.0:.2f}" for val, name in ranked) or "rest"
    return (
        f"[{mode:6s}] {hz:5.1f} Hz | jit {jitter_ms:4.1f} ms | drop {drops:4d} | "
        f"flg {flag_str} | gaze({r_yaw:+5.1f},{r_pitch:+5.1f})° | "
        f"blink({blink_r:.2f},{blink_l:.2f}) | jaw {jaw:.2f} smile {smile:.2f} | {top_str}"
    )


def run_bridge(args: argparse.Namespace) -> int:
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind((args.listen_host, args.listen_port))
    rx_sock.settimeout(0.015)

    osc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vrc_target = (args.vrc_host, args.vrc_port)
    vrcft_target = (args.vrc_host, args.vrcft_port) if args.vrcft_port > 0 else None

    loss_guard = PacketLossGuard()
    recorder = None
    if getattr(args, "record", ""):
        from persona_recorder import PVRCRecorder
        recorder = PVRCRecorder(args.record)
        print(f"Recording live stream to {args.record}")
    last_seq: Optional[int] = None
    drops = 0
    rx_count_win = 0
    win_start = time.monotonic()
    last_rx_ts: Optional[float] = None
    ema_jitter_ms = 0.0
    last_flags = 0
    last_status_print = 0.0
    last_oscquery_poll = 0.0
    native_supported = True if args.mode == "native" else (False if args.mode == "legacy" else True)

    print(
        f"PersonaVRC PC Bridge listening on udp://{args.listen_host}:{args.listen_port} "
        f"-> VRChat OSC {args.vrc_host}:{args.vrc_port} (mode={args.mode})"
    )
    if vrcft_target:
        print(f"VRCFaceTracking fallback relay enabled -> udp://{vrcft_target[0]}:{vrcft_target[1]}")

    try:
        while True:
            now = time.monotonic()

            # Periodically refresh OSCQuery capability in auto mode
            if args.mode == "auto" and (now - last_oscquery_poll >= 2.0):
                last_oscquery_poll = now
                detected = query_vrchat_full_face_tracking(args.oscquery_url)
                if detected is not None:
                    native_supported = detected

            payload_to_send: Optional[bytes] = None
            try:
                data, _addr = rx_sock.recvfrom(256)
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
                last_flags = flags

                if last_rx_ts is not None:
                    dt_ms = (now - last_rx_ts) * 1000.0
                    err_ms = abs(dt_ms - 11.111)
                    ema_jitter_ms = ema_jitter_ms * 0.9 + err_ms * 0.1
                last_rx_ts = now
                rx_count_win += 1
                if recorder is not None:
                    recorder.write(data, mono_now=now)
                payload_to_send = loss_guard.on_packet(payload, now)
            except socket.timeout:
                # Apply 50 ms hold / 150 ms smooth mouth decay during brief Wi-Fi drops
                payload_to_send = loss_guard.sample_on_timeout(now)

            if payload_to_send is not None and args.mode != "monitor":
                if native_supported:
                    osc_sock.sendto(encode_osc_face_v1_blob(payload_to_send), vrc_target)
                else:
                    emit_legacy_eye_osc(osc_sock, vrc_target, payload_to_send)
                    if vrcft_target:
                        osc_sock.sendto(payload_to_send, vrcft_target)

            if args.monitor and (now - last_status_print >= 0.25):
                elapsed = max(0.001, now - win_start)
                hz = rx_count_win / elapsed
                if elapsed >= 1.0:
                    rx_count_win = 0
                    win_start = now
                last_status_print = now
                active_mode = "MON" if args.mode == "monitor" else ("NATIVE" if native_supported else "LEGACY")
                buf = payload_to_send if payload_to_send is not None else bytes(PAYLOAD_SIZE)
                line = format_monitor_line(hz, ema_jitter_ms, drops, last_flags, active_mode, buf)
                print(f"\r{line:<135}", end="", flush=True)
    except KeyboardInterrupt:
        print("\nBridge stopped.")
        return 0
    finally:
        if recorder is not None:
            recorder.close()
            print(f"Saved {recorder.frame_count} recorded frames to {recorder.path}")
        rx_sock.close()
        osc_sock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="PersonaVRC 90 Hz UDP -> VRChat OSC Bridge")
    parser.add_argument("--listen-host", default="0.0.0.0", help="UDP bind IP (default: 0.0.0.0)")
    parser.add_argument("--listen-port", type=int, default=9095, help="UDP bind port (default: 9095)")
    parser.add_argument("--vrc-host", default="127.0.0.1", help="VRChat OSC host (default: 127.0.0.1)")
    parser.add_argument("--vrc-port", type=int, default=9000, help="VRChat OSC port (default: 9000)")
    parser.add_argument("--vrcft-port", type=int, default=0, help="Optional localhost UDP port for VRCFT fallback")
    parser.add_argument(
        "--oscquery-url",
        default="http://127.0.0.1:9001",
        help="VRChat OSCQuery HTTP base URL (default: http://127.0.0.1:9001)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "native", "legacy", "monitor"],
        default="auto",
        help="OSC routing mode (default: auto)",
    )
    parser.add_argument("--record", default="", help="Optional .pvrc file path to record live packets while bridging")
    parser.add_argument("--no-monitor", dest="monitor", action="store_false", help="Disable live status line")
    parser.set_defaults(monitor=True)
    return run_bridge(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
