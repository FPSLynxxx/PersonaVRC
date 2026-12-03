#!/usr/bin/env python3
"""
PersonaVRC Replay Deck — Simple Live Monitor, Record, Replay, Skim & Loop GUI for VRCFT.

Zero third-party dependencies (pure Python standard library tkinter + socket).
- Always listens live on UDP `Listen Port` (default 9096) so incoming Vision Pro packets
  animate the preview immediately and optionally pass straight through to VRCFT (127.0.0.1:9095).
- Click `Record` to capture live frames, `Stop Rec` to finish, then drag the Skim slider,
  step single frames, or click `Replay` with `Loop` ON to drive VRCFT deterministically.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

from persona_recorder import (
    PVRCRecorder,
    RecordedFrame,
    generate_synthetic_frames,
    read_pvrc,
    rewrite_sequence,
)
from persona_vrc_bridge import (
    PACKET_SIZE,
    PAYLOAD_SIZE,
    is_newer_sequence,
    unpack_108_packet,
)

# Tokyo Night palette
BG = "#1a1b26"
CARD = "#24283b"
BORDER = "#3b4261"
FG = "#c0caf5"
MUTED = "#787c99"
CYAN = "#7dcfff"
GREEN = "#9ece6a"
RED = "#f7768e"
PURPLE = "#bb9af7"
YELLOW = "#e0af68"


class PersonaDeckApp:
    def __init__(self, root: tk.Tk, initial_file: str = ""):
        self.root = root
        self.root.title("PersonaVRC Deck — Live / Record / Replay / Skim / Loop")
        self.root.configure(bg=BG)
        self.root.geometry("780x480")
        self.root.minsize(720, 440)

        self.frames: list[RecordedFrame] = []
        self.current_index: int = 0
        self.is_playing: bool = False
        self.is_recording: bool = False
        self.loop_enabled = tk.BooleanVar(value=True)
        self.speed_var = tk.DoubleVar(value=1.0)
        self.target_host = tk.StringVar(value="127.0.0.1")
        self.target_port = tk.StringVar(value="9095")
        self.listen_port = tk.StringVar(value="9096")
        self.pass_through = tk.BooleanVar(value=True)

        self.tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx_seq: int = 1

        self._lock = threading.Lock()
        self._scrubbing = False
        self._closed = False

        # Always-on live UDP receiver state
        self._rx_stop = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._bound_port: int | None = None
        self._rx_error: str = ""
        self._rx_total_packets: int = 0
        self._rx_last_time: float = 0.0
        self._rx_last_sender: str = ""
        self._rx_hz: float = 0.0
        self._rec_start_mono: float | None = None

        # Replay worker state
        self._play_stop = threading.Event()
        self._play_thread: threading.Thread | None = None

        # Live preview state
        self._last_payload = bytes(PAYLOAD_SIZE)
        self._last_flags = 0

        self._build_ui()
        self._bind_shortcuts()

        # Preload demo_10s.pvrc if present
        default_demo = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "captures",
            "demo_10s.pvrc",
        )
        load_path = initial_file if (initial_file and os.path.isfile(initial_file)) else (
            default_demo if os.path.isfile(default_demo) else ""
        )
        if load_path:
            self._load_file(load_path)
        else:
            self.frames = generate_synthetic_frames(duration_sec=10.0, fps=90.0)
            self._after_clip_loaded("Synthetic 10s Demo (in-memory)")

        # Start always-on UDP listener immediately!
        self.restart_listener()

        self._ui_tick()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        pad = {"padx": 14, "pady": 6}

        # Header
        top = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x", **pad)

        tk.Label(top, text="PersonaVRC Deck", bg=CARD, fg=CYAN, font=("Segoe UI", 13, "bold")).pack(
            side="left", padx=12, pady=10
        )
        self.clip_label = tk.Label(top, text="No clip loaded", bg=CARD, fg=MUTED, font=("Segoe UI", 9))
        self.clip_label.pack(side="left", padx=8)

        tk.Button(
            top, text="Open .pvrc", command=self._open_dialog,
            bg=BORDER, fg=FG, relief="flat", padx=10, pady=4, cursor="hand2"
        ).pack(side="right", padx=(4, 10), pady=8)
        tk.Button(
            top, text="Save .pvrc", command=self._save_dialog,
            bg=BORDER, fg=FG, relief="flat", padx=10, pady=4, cursor="hand2"
        ).pack(side="right", padx=4, pady=8)
        tk.Button(
            top, text="Synth Demo", command=self._load_synth,
            bg=BORDER, fg=PURPLE, relief="flat", padx=10, pady=4, cursor="hand2"
        ).pack(side="right", padx=4, pady=8)

        # Network bar
        net = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        net.pack(fill="x", padx=14, pady=4)

        tk.Label(net, text="Listen UDP:", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(12, 4), pady=8)
        tk.Entry(net, textvariable=self.listen_port, width=6, bg=BG, fg=CYAN, insertbackground=FG, relief="flat").pack(side="left", padx=2)
        tk.Button(
            net, text="Bind", command=self.restart_listener,
            bg=BORDER, fg=FG, font=("Segoe UI", 8, "bold"), relief="flat", padx=8, pady=2, cursor="hand2"
        ).pack(side="left", padx=(4, 14))

        tk.Label(net, text="VRCFT Out:", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, 4))
        tk.Entry(net, textvariable=self.target_host, width=12, bg=BG, fg=FG, insertbackground=FG, relief="flat").pack(side="left", padx=2)
        tk.Label(net, text=":", bg=CARD, fg=MUTED).pack(side="left")
        tk.Entry(net, textvariable=self.target_port, width=6, bg=BG, fg=FG, insertbackground=FG, relief="flat").pack(side="left", padx=(2, 10))

        tk.Checkbutton(
            net, text="Pass-Through", variable=self.pass_through,
            bg=CARD, fg=FG, selectcolor=BG, activebackground=CARD, activeforeground=FG
        ).pack(side="left", padx=6)

        self.status_badge = tk.Label(net, text="LISTENING", bg=BORDER, fg=FG, font=("Consolas", 9, "bold"), padx=10, pady=3)
        self.status_badge.pack(side="right", padx=12)

        # Live RX Telemetry Strip
        rx_bar = tk.Frame(self.root, bg=BG)
        rx_bar.pack(fill="x", padx=16, pady=(2, 0))
        self.rx_label = tk.Label(
            rx_bar,
            text="RX: waiting for Vision Pro on UDP :9096  (set Port = 9096 Deck + Stream 90 Hz on headset)",
            bg=BG, fg=MUTED, font=("Consolas", 9)
        )
        self.rx_label.pack(side="left")

        # Live Preview Canvas
        preview = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        preview.pack(fill="both", expand=True, **pad)

        self.canvas = tk.Canvas(preview, bg=BG, height=130, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=12)

        # Timeline Skim Slider
        skim_box = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        skim_box.pack(fill="x", padx=14, pady=4)

        time_row = tk.Frame(skim_box, bg=CARD)
        time_row.pack(fill="x", padx=12, pady=(8, 0))
        self.time_label = tk.Label(time_row, text="0.00s / 0.00s  (Frame 0 / 0)", bg=CARD, fg=CYAN, font=("Consolas", 10))
        self.time_label.pack(side="left")
        tk.Label(
            time_row, text="Drag slider to skim live into VRCFT  |  Space: Play/Pause  |  ←/→: Step",
            bg=CARD, fg=MUTED, font=("Segoe UI", 8)
        ).pack(side="right")

        self.slider = tk.Scale(
            skim_box, from_=0, to=0, orient="horizontal", showvalue=False,
            bg=CARD, fg=CYAN, troughcolor=BG, activebackground=CYAN,
            highlightthickness=0, sliderlength=20, command=self._on_slider_move
        )
        self.slider.pack(fill="x", padx=12, pady=(4, 10))
        self.slider.bind("<ButtonPress-1>", self._on_scrub_start)
        self.slider.bind("<ButtonRelease-1>", self._on_scrub_end)

        # Transport Controls
        ctrl = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        ctrl.pack(fill="x", **pad)

        self.rec_btn = tk.Button(
            ctrl, text="● Record", command=self.toggle_record,
            bg=RED, fg="#15161e", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=16, pady=8, cursor="hand2"
        )
        self.rec_btn.pack(side="left", padx=(12, 6), pady=10)

        self.play_btn = tk.Button(
            ctrl, text="▶ Replay", command=self.toggle_play,
            bg=GREEN, fg="#15161e", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=18, pady=8, cursor="hand2"
        )
        self.play_btn.pack(side="left", padx=6, pady=10)

        tk.Button(
            ctrl, text="◀ -1", command=lambda: self.step_frame(-1),
            bg=BORDER, fg=FG, font=("Segoe UI", 9, "bold"), relief="flat", padx=10, pady=8, cursor="hand2"
        ).pack(side="left", padx=4, pady=10)

        tk.Button(
            ctrl, text="+1 ▶", command=lambda: self.step_frame(1),
            bg=BORDER, fg=FG, font=("Segoe UI", 9, "bold"), relief="flat", padx=10, pady=8, cursor="hand2"
        ).pack(side="left", padx=4, pady=10)

        tk.Checkbutton(
            ctrl, text="Loop", variable=self.loop_enabled,
            bg=CARD, fg=YELLOW, selectcolor=BG, activebackground=CARD, activeforeground=YELLOW,
            font=("Segoe UI", 10, "bold")
        ).pack(side="left", padx=14)

        tk.Label(ctrl, text="Speed:", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(side="right", padx=(8, 4))
        for spd in (2.0, 1.0, 0.5, 0.25):
            tk.Radiobutton(
                ctrl, text=f"{spd:g}x", variable=self.speed_var, value=spd,
                indicatoron=False, bg=BG, fg=FG, selectcolor=CYAN,
                activebackground=BORDER, relief="flat", padx=8, pady=4, cursor="hand2"
            ).pack(side="right", padx=2, pady=10)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", lambda _e: self.toggle_play())
        self.root.bind("<Left>", lambda _e: self.step_frame(-1))
        self.root.bind("<Right>", lambda _e: self.step_frame(1))

    # ------------------------------------------------------------------ Always-On UDP Receiver

    def restart_listener(self) -> None:
        self._stop_listener()
        try:
            port = int(self.listen_port.get().strip())
        except ValueError:
            port = 9096
            self.listen_port.set("9096")

        self._rx_stop.clear()
        self._rx_error = ""
        self._rx_thread = threading.Thread(target=self._rx_worker, args=(port,), daemon=True)
        self._rx_thread.start()

    def _stop_listener(self) -> None:
        self._rx_stop.set()
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.4)
        self._rx_thread = None
        self._bound_port = None

    def _rx_worker(self, port: int) -> None:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            rx.bind(("0.0.0.0", port))
        except OSError as exc:
            self._rx_error = f"Port {port} busy ({exc}). Use 9096 while VRCFT owns 9095."
            rx.close()
            return

        self._bound_port = port
        self._rx_error = ""
        rx.settimeout(0.10)

        last_seq: int | None = None
        win_start = time.monotonic()
        win_count = 0

        try:
            while not self._rx_stop.is_set() and not self._closed:
                try:
                    data, addr = rx.recvfrom(512)
                except socket.timeout:
                    if time.monotonic() - self._rx_last_time > 1.0:
                        self._rx_hz = 0.0
                    continue

                if len(data) != PACKET_SIZE:
                    continue

                seq, flags, payload = unpack_108_packet(data)
                if seq == 0:
                    # Ignore zero-seq Local Network permission probe packet
                    continue
                if not is_newer_sequence(seq, last_seq):
                    # Handle headset app restart where seq resets back to 1
                    if seq < 20 and (last_seq is not None and last_seq > 50):
                        last_seq = seq
                    else:
                        continue
                else:
                    last_seq = seq

                now = time.monotonic()
                self._rx_total_packets += 1
                self._rx_last_time = now
                self._rx_last_sender = f"{addr[0]}:{addr[1]}"

                win_count += 1
                elapsed = now - win_start
                if elapsed >= 0.5:
                    self._rx_hz = win_count / elapsed
                    win_count = 0
                    win_start = now

                # Update live preview & pass through whenever not actively replaying a clip
                if not self.is_playing:
                    self._last_flags = flags
                    self._last_payload = payload
                    if self.pass_through.get():
                        target = self._target_endpoint()
                        if target[1] != port:
                            self._send_packet(data)

                if self.is_recording:
                    if self._rec_start_mono is None:
                        self._rec_start_mono = now
                    rel = now - self._rec_start_mono
                    with self._lock:
                        self.frames.append(RecordedFrame(rel_time=rel, packet_108=data))
        finally:
            rx.close()

    # ------------------------------------------------------------------ Helpers & File Ops

    def _target_endpoint(self) -> tuple[str, int]:
        host = self.target_host.get().strip() or "127.0.0.1"
        try:
            port = int(self.target_port.get().strip())
        except ValueError:
            port = 9095
        return host, port

    def _send_packet(self, packet_108: bytes) -> None:
        pkt = rewrite_sequence(packet_108, self.tx_seq)
        self.tx_seq += 1
        _seq, flags, payload = unpack_108_packet(pkt)
        self._last_flags = flags
        self._last_payload = payload
        try:
            self.tx_sock.sendto(pkt, self._target_endpoint())
        except OSError:
            pass

    def _after_clip_loaded(self, name: str) -> None:
        n = len(self.frames)
        self.current_index = 0
        self.slider.configure(to=max(0, n - 1))
        self.slider.set(0)
        dur = self.frames[-1].rel_time - self.frames[0].rel_time if n > 1 else 0.0
        self.clip_label.configure(text=f"{name}  ({n} frames, {dur:.2f}s)")
        if n > 0:
            self._send_packet(self.frames[0].packet_108)

    def _load_file(self, path: str) -> None:
        self.stop_play()
        self.stop_record()
        try:
            _unix, loaded = read_pvrc(path)
            self.frames = loaded
            self._after_clip_loaded(os.path.basename(path))
        except Exception as exc:
            messagebox.showerror("Load Failed", str(exc))

    def _open_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Open PersonaVRC Capture",
            filetypes=[("PersonaVRC Capture", "*.pvrc"), ("All Files", "*.*")],
        )
        if path:
            self._load_file(path)

    def _save_dialog(self) -> None:
        if not self.frames:
            messagebox.showinfo("Nothing to Save", "Record or load a clip first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save PersonaVRC Capture",
            defaultextension=".pvrc",
            filetypes=[("PersonaVRC Capture", "*.pvrc")],
        )
        if not path:
            return
        with PVRCRecorder(path) as rec:
            for f in self.frames:
                rec.write_at(f.rel_time, f.packet_108)
        self.clip_label.configure(text=f"Saved {os.path.basename(path)} ({len(self.frames)} frames)")

    def _load_synth(self) -> None:
        self.stop_play()
        self.stop_record()
        self.frames = generate_synthetic_frames(duration_sec=10.0, fps=90.0)
        self._after_clip_loaded("Synthetic 10s Demo")

    # ------------------------------------------------------------------ Record Toggle

    def toggle_record(self) -> None:
        if self.is_recording:
            self.stop_record()
        else:
            self.start_record()

    def start_record(self) -> None:
        self.stop_play()
        if self._bound_port is None:
            self.restart_listener()
        with self._lock:
            self.frames = []
        self._rec_start_mono = None
        self.is_recording = True
        self.rec_btn.configure(text="■ Stop Rec", bg=YELLOW)

    def stop_record(self) -> None:
        if not self.is_recording:
            return
        self.is_recording = False
        self.rec_btn.configure(text="● Record", bg=RED)
        with self._lock:
            n = len(self.frames)
        if n > 0:
            self._after_clip_loaded("Live Recording")

    # ------------------------------------------------------------------ Replay & Skim

    def toggle_play(self) -> None:
        if self.is_playing:
            self.stop_play()
        else:
            self.start_play()

    def start_play(self) -> None:
        if self.is_recording:
            self.stop_record()
        if not self.frames:
            return
        if self.current_index >= len(self.frames) - 1:
            self.current_index = 0

        self.is_playing = True
        self._play_stop.clear()
        self.play_btn.configure(text="❚❚ Pause", bg=YELLOW)
        self._play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self._play_thread.start()

    def stop_play(self) -> None:
        if not self.is_playing:
            return
        self.is_playing = False
        self._play_stop.set()
        if self._play_thread and self._play_thread.is_alive():
            self._play_thread.join(timeout=0.5)
        self.play_btn.configure(text="▶ Replay", bg=GREEN)

    def _play_worker(self) -> None:
        while not self._play_stop.is_set() and self.is_playing:
            with self._lock:
                if not self.frames:
                    break
                idx = self.current_index
                n = len(self.frames)
                if idx >= n:
                    if self.loop_enabled.get():
                        idx = 0
                        self.current_index = 0
                    else:
                        break
                frame = self.frames[idx]
                next_dt = (
                    self.frames[idx + 1].rel_time - frame.rel_time
                    if idx + 1 < n
                    else (1.0 / 90.0)
                )

            if not self._scrubbing:
                self._send_packet(frame.packet_108)
                with self._lock:
                    if self.current_index == idx:
                        self.current_index = idx + 1

            speed = max(0.1, float(self.speed_var.get()))
            wait = max(0.002, min(0.25, next_dt / speed))
            deadline = time.perf_counter() + wait
            while time.perf_counter() < deadline:
                if self._play_stop.is_set() or not self.is_playing:
                    break
                rem = deadline - time.perf_counter()
                if rem > 0.003:
                    time.sleep(min(0.01, rem - 0.002))

            if self.current_index >= len(self.frames):
                if self.loop_enabled.get():
                    with self._lock:
                        self.current_index = 0
                else:
                    self.root.after(0, self.stop_play)
                    break

    def _on_scrub_start(self, _event) -> None:
        self._scrubbing = True

    def _on_scrub_end(self, _event) -> None:
        self._scrubbing = False
        self._skim_to(int(self.slider.get()))

    def _on_slider_move(self, val: str) -> None:
        if self._scrubbing or not self.is_playing:
            self._skim_to(int(float(val)))

    def _skim_to(self, idx: int) -> None:
        if not self.frames:
            return
        clamped = max(0, min(len(self.frames) - 1, idx))
        with self._lock:
            self.current_index = clamped
            pkt = self.frames[clamped].packet_108
        self._send_packet(pkt)

    def step_frame(self, delta: int) -> None:
        if self.is_playing:
            self.stop_play()
        if not self.frames:
            return
        target = (self.current_index + delta) % len(self.frames)
        self._skim_to(target)
        self.slider.set(target)

    # ------------------------------------------------------------------ UI Refresh (~30 Hz)

    def _ui_tick(self) -> None:
        now = time.monotonic()
        live_active = (now - self._rx_last_time) < 1.0 and self._rx_total_packets > 0

        if self._rx_error:
            self.rx_label.configure(text=f"ERR: {self._rx_error}", fg=RED)
            self.status_badge.configure(text="PORT ERR", bg=RED, fg="#15161e")
        elif self.is_recording:
            self.status_badge.configure(text=f"REC :{self._bound_port}", bg=RED, fg="#15161e")
            self.rx_label.configure(
                text=f"LIVE RX: {self._rx_hz:5.1f} Hz | {self._rx_total_packets} pkts from {self._rx_last_sender or 'waiting...'}",
                fg=GREEN if live_active else YELLOW,
            )
        elif self.is_playing:
            self.status_badge.configure(text="PLAYING", bg=GREEN, fg="#15161e")
            self.rx_label.configure(
                text=f"REPLAY -> {self.target_host.get()}:{self.target_port.get()}  (Listener :{self._bound_port} standby)",
                fg=CYAN,
            )
        elif live_active:
            self.status_badge.configure(text=f"LIVE {self._rx_hz:.0f}Hz", bg=GREEN, fg="#15161e")
            fwd = f" -> VRCFT {self.target_host.get()}:{self.target_port.get()}" if self.pass_through.get() else ""
            self.rx_label.configure(
                text=f"LIVE RX: {self._rx_hz:5.1f} Hz | {self._rx_total_packets} pkts from {self._rx_last_sender}{fwd}",
                fg=GREEN,
            )
        else:
            self.status_badge.configure(text=f"WAIT :{self._bound_port or '?'}", bg=BORDER, fg=FG)
            self.rx_label.configure(
                text=f"Listening on UDP :{self._bound_port} — on Vision Pro tap '9096 Deck' + 'Stream 90 Hz'",
                fg=MUTED,
            )

        if self.is_recording:
            with self._lock:
                n = len(self.frames)
                dur = self.frames[-1].rel_time if n > 0 else 0.0
            self.time_label.configure(text=f"REC {dur:.2f}s  ({n} frames)")
        else:
            with self._lock:
                n = len(self.frames)
                idx = min(self.current_index, max(0, n - 1))
                cur_t = self.frames[idx].rel_time if n > 0 else 0.0
                tot_t = self.frames[-1].rel_time if n > 0 else 0.0
            if not self._scrubbing and n > 0:
                self.slider.set(idx)
            self.time_label.configure(text=f"{cur_t:.2f}s / {tot_t:.2f}s  (Frame {idx + 1 if n else 0} / {n})")

        self._draw_preview()
        self.root.after(33, self._ui_tick)

    def _draw_preview(self) -> None:
        c = self.canvas
        c.delete("all")
        w = max(400, c.winfo_width())
        h = max(120, c.winfo_height())
        p = self._last_payload

        rx = (p[0] - p[1]) / 255.0
        ry = (p[2] - p[3]) / 255.0
        lx = (p[5] - p[4]) / 255.0
        ly = (p[6] - p[7]) / 255.0
        r_closed = p[8] / 255.0
        l_closed = p[9] / 255.0

        for cx, gx, gy, closed, label in (
            (72, rx, ry, r_closed, "R Eye"),
            (178, lx, ly, l_closed, "L Eye"),
        ):
            cy = h * 0.48
            rad = 38
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=CARD, outline=CYAN, width=2)
            ix = cx + gx * 18
            iy = cy - gy * 16
            c.create_oval(ix - 12, iy - 12, ix + 12, iy + 12, fill=CYAN, outline="")
            c.create_oval(ix - 5, iy - 5, ix + 5, iy + 5, fill=BG, outline="")
            if closed > 0.02:
                lid_y = (cy - rad) + closed * (2 * rad)
                c.create_rectangle(cx - rad, cy - rad, cx + rad, lid_y, fill="#363c5e", outline="")
            c.create_text(cx, cy + rad + 12, text=label, fill=MUTED, font=("Segoe UI", 8))

        bars = [
            ("JawOpen", p[36] / 255.0, CYAN),
            ("Smile", max(p[70], p[71]) / 255.0, GREEN),
            ("BrowUp", max(p[22], p[23], p[24], p[25]) / 255.0, PURPLE),
            ("Pucker/Funnel", max(p[50], p[54]) / 255.0, YELLOW),
            ("CheekPuff", max(p[32], p[33]) / 255.0, CYAN),
            ("TongueOut", p[86] / 255.0, RED),
        ]
        bx0 = 250
        bar_w = max(120, w - bx0 - 62)
        for i, (name, val, col) in enumerate(bars):
            y = 14 + i * 19
            c.create_text(bx0, y + 6, text=name, anchor="w", fill=FG, font=("Consolas", 9))
            x1 = bx0 + 110
            c.create_rectangle(x1, y + 1, x1 + bar_w - 110, y + 12, fill=CARD, outline=BORDER)
            fill_w = max(0, (bar_w - 110) * val)
            if fill_w > 1:
                c.create_rectangle(x1, y + 1, x1 + fill_w, y + 12, fill=col, outline="")
            c.create_text(x1 + bar_w - 102, y + 6, text=f"{val:.2f}", anchor="w", fill=MUTED, font=("Consolas", 8))

    def _on_close(self) -> None:
        self._closed = True
        self.stop_play()
        self.stop_record()
        self._stop_listener()
        self.tx_sock.close()
        self.root.destroy()


def main() -> int:
    initial = sys.argv[1] if len(sys.argv) > 1 else ""
    root = tk.Tk()
    PersonaDeckApp(root, initial_file=initial)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
