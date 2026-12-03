# PersonaVRC — Vision Pro → VRChat Event-Synthesized Face & Eye Tracking PoC

End-to-end visionOS 2.0+ Proof of Concept implementing the **30 Hz Stateful ANE Perception + 90 Hz Oculomotor Motion Synthesis + 108-byte WMM `AC_VO` UDP + VRChat `/tracking/face/v1`** architecture.

## What This PoC Validates on Apple Vision Pro Hardware

1. **Loop A (30 Hz Persona Capture & Luma Idle Gate):** Zero-copy NV12 `IOSurface` capture via `AVCaptureDevice.systemPreferredCamera`, Plane-0 luma mean absolute difference idle gate (`< 0.8/255` for 3 consecutive frames), live Persona preview, and live Vision face-landmark extraction for immediate real tracking.
2. **Stateful ANE Core ML (`MLState` + `MLComputePlan`):** Bundled `PersonaFaceTracker.mlpackage` built strictly from 32-channel-aligned 4D `Conv2d` + `1×1 Conv2d` gated `MLState` FP16 recurrence (`.cpuAndNeuralEngine`, 0% GPU). Runs on-device `MLComputePlan` audit and measures real ANE p50/p95 inference latency.
3. **Loop B (90 Hz Oculomotor & Face Synthesizer):**
   - `BlinkLatch`: 1-frame gaze rollback to snapshot `t - 1` + 45 ms cubic close / 85 ms smoothstep open + 33 ms bilateral phase sync
   - Binocular conjugate vergence solver (shared pitch `P`, version `V`, clamped convergence `C ∈ [0°, 12°]`)
   - `FIXATION` / `SACCADE` / `VOR` state machine (`2.5°` trigger, minimum-jerk S-curve, 0 ms `DeviceAnchor` VOR head-lock)
   - Cross-talk cancellation (`-0.35 * CheekSquint`), asymmetric One-Euro filter, and optional `AVAudioEngine` mic plosive assist (`P/B/M` 45 ms `MouthClosed` pulse)
4. **ImmersiveSpace Coexistence Probe:** Opens a lightweight `ImmersiveSpace` with a room-anchored Liquid Glass HUD to directly verify on Vision Pro hardware whether `AVCaptureSession` Persona frames remain live alongside `WorldTrackingProvider` + `ImmersiveSpace`.
5. **108-Byte WMM `AC_VO` UDP → Windows PC VRChat Bridge:** Streams at 90 Hz (~9.72 KB/s) with `SO_TC_VO` + DSCP `0xB8` (`EF`) to `pc-bridge/persona_vrc_bridge.py`, which routes `/tracking/face/v1` (102-byte padded OSC blob) or legacy eye OSC to VRChat (`127.0.0.1:9000`).

## Quick Start (Windows + Apple Vision Pro)

### 1. Run the PC Bridge / Live Monitor
```powershell
python pc-bridge/persona_vrc_bridge.py --listen-port 9095 --mode auto
```

### 2. Sign & Push Unsigned IPA Wirelessly
```powershell
.\scripts\deploy-avp.ps1 -UnsignedIpa C:\Users\refle\Downloads\PersonaVRC-unsigned.ipa
```
