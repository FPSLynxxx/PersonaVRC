import Foundation
import simd

/// Current state of the 90 Hz Oculomotor State Machine (Section 5.2).
public enum OculomotorState: String, Sendable {
    case fixation = "FIXATION"
    case saccade = "SACCADE"
    case blinkLatch = "BLINK_LATCH"
}

/// Output snapshot emitted every 11.11 ms (90 Hz) by `OculomotorSynthesizer`.
public struct SynthesizedFrame90Hz: Sendable {
    public var timestamp: TimeInterval
    public var state: OculomotorState
    public var pitchRightDeg: Float
    public var yawRightDeg: Float
    public var pitchLeftDeg: Float
    public var yawLeftDeg: Float
    public var convergenceDeg: Float
    public var eyeClosedRight: Float
    public var eyeClosedLeft: Float
    public var vorDeltaYawDeg: Float
    public var vorDeltaPitchDeg: Float
    public var blinkLatchActive: Bool
    public var micPlosivePulseActive: Bool
    public var flags: TrackingStatusFlags
    public var ueWeights: [Float] // Exact 102 floats in Appendix A order

    public static let empty = SynthesizedFrame90Hz(
        timestamp: 0,
        state: .fixation,
        pitchRightDeg: 0,
        yawRightDeg: 0,
        pitchLeftDeg: 0,
        yawLeftDeg: 0,
        convergenceDeg: 0,
        eyeClosedRight: 0,
        eyeClosedLeft: 0,
        vorDeltaYawDeg: 0,
        vorDeltaPitchDeg: 0,
        blinkLatchActive: false,
        micPlosivePulseActive: false,
        flags: [],
        ueWeights: Array(repeating: 0, count: UEKey.payloadCount)
    )
}

/// Asymmetric One-Euro Filter per Section 5.2:
///   - Fast attack on rising weights (minCutoff = 3.5 Hz, beta = 0.8)
///   - Smooth release toward zero (minCutoff = 1.1 Hz, beta = 0.2, deadzone < 0.02)
public struct AsymmetricOneEuroFilter: Sendable {
    private var prevX: Float = 0
    private var prevDX: Float = 0
    private var initialized: Bool = false

    public var attackMinCutoff: Float
    public var attackBeta: Float
    public var releaseMinCutoff: Float
    public var releaseBeta: Float
    public var dCutoff: Float
    public var deadzone: Float

    public init(
        attackMinCutoff: Float = 1.5,
        attackBeta: Float = 0.18,
        releaseMinCutoff: Float = 1.0,
        releaseBeta: Float = 0.11,
        dCutoff: Float = 1.0,
        deadzone: Float = 0.028
    ) {
        self.attackMinCutoff = attackMinCutoff
        self.attackBeta = attackBeta
        self.releaseMinCutoff = releaseMinCutoff
        self.releaseBeta = releaseBeta
        self.dCutoff = dCutoff
        self.deadzone = deadzone
    }

    public mutating func reset() {
        prevX = 0
        prevDX = 0
        initialized = false
    }

    public mutating func filter(_ rawValue: Float, dt: Float) -> Float {
        let clampedDT = max(0.001, min(dt, 0.25))
        let x = rawValue < deadzone ? 0.0 : rawValue

        if !initialized {
            prevX = x
            prevDX = 0
            initialized = true
            return x
        }

        let dx = (x - prevX) / clampedDT
        let alphaD = Self.alpha(cutoff: dCutoff, dt: clampedDT)
        let edx = alphaD * dx + (1.0 - alphaD) * prevDX

        let isRising = x > prevX
        let minCutoff = isRising ? attackMinCutoff : releaseMinCutoff
        let beta = isRising ? attackBeta : releaseBeta
        let cutoff = minCutoff + beta * abs(edx)
        let alphaX = Self.alpha(cutoff: cutoff, dt: clampedDT)

        var filtered = alphaX * x + (1.0 - alphaX) * prevX
        if filtered < deadzone && x == 0.0 {
            filtered = 0.0
        }

        prevX = filtered
        prevDX = edx
        return min(max(filtered, 0.0), 1.0)
    }

    @inline(__always)
    private static func alpha(cutoff: Float, dt: Float) -> Float {
        let tau = 1.0 / (2.0 * Float.pi * max(0.01, cutoff))
        return 1.0 / (1.0 + tau / dt)
    }
}

/// Scalar symmetric One-Euro filter used for steady ocular fixation drift damping (minCutoff = 0.4 Hz).
public struct ScalarOneEuroFilter: Sendable {
    private var prevX: Float = 0
    private var prevDX: Float = 0
    private var initialized: Bool = false
    public var minCutoff: Float
    public var beta: Float
    public var dCutoff: Float

    public init(minCutoff: Float = 0.4, beta: Float = 0.02, dCutoff: Float = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    public mutating func snap(to value: Float) {
        prevX = value
        prevDX = 0
        initialized = true
    }

    public mutating func filter(_ x: Float, dt: Float) -> Float {
        let clampedDT = max(0.001, min(dt, 0.25))
        if !initialized {
            snap(to: x)
            return x
        }
        let dx = (x - prevX) / clampedDT
        let aD = Self.alpha(cutoff: dCutoff, dt: clampedDT)
        let edx = aD * dx + (1.0 - aD) * prevDX
        let cutoff = minCutoff + beta * abs(edx)
        let aX = Self.alpha(cutoff: cutoff, dt: clampedDT)
        let out = aX * x + (1.0 - aX) * prevX
        prevX = out
        prevDX = edx
        return out
    }

    @inline(__always)
    private static func alpha(cutoff: Float, dt: Float) -> Float {
        let tau = 1.0 / (2.0 * Float.pi * max(0.01, cutoff))
        return 1.0 / (1.0 + tau / dt)
    }
}

/// Loop B (90 Hz): Deterministic Biomechanical Event & Motion Synthesizer (Section 5.2).
/// Executes every 11.11 ms:
///   1. BlinkLatch (1-frame gaze rollback + 45 ms cubic close / 85 ms smoothstep open + 33 ms bilateral sync)
///   2. Binocular Conjugate Vergence Solver (shared pitch P, version V, clamped convergence C in [0, 12] deg)
///   3. FIXATION / SACCADE / VOR Oculomotor State Machine (2.5 deg trigger, minimum-jerk S-curve, 0 ms VOR lock)
///   4. Cross-Talk Cancellation, Asymmetric 1-Euro Filter & 45 ms Mic Plosive Assist
public final class OculomotorSynthesizer {
    // Configuration
    public var vorEnabled: Bool = true
    public var blinkLatchEnabled: Bool = true
    public var micPlosiveEnabled: Bool = true
    public var perEyeGazeEnabled: Bool = true
    public var smoothingLevel: SmoothingLevel = .medium
    public var maxGazeDegrees: Float = 32.0

    // 3-frame camera history for 1-frame BlinkLatch rollback
    private var history = CameraHistoryRing()
    private var prevObsEyeClosedR: Float = 0
    private var prevObsEyeClosedL: Float = 0

    // BlinkLatch per-eye procedural state
    private enum BlinkPhase {
        case open
        case closing(elapsed: Float, startVal: Float)
        case holdingClosed
        case opening(elapsed: Float, startVal: Float)
    }
    private var blinkPhaseR: BlinkPhase = .open
    private var blinkPhaseL: BlinkPhase = .open
    private var wantClosedR: Bool = false
    private var wantClosedL: Bool = false
    private var blinkOnsetTimeR: TimeInterval = -10
    private var blinkOnsetTimeL: TimeInterval = -10
    private var blinkFreezeStartTime: TimeInterval = 0
    private var blinkClearFramesRemaining: Int = 0
    private var isGazeFrozenForBlink: Bool = false
    private var frozenGazeRight = SIMD2<Float>(0, 0) // (yaw, pitch)
    private var frozenGazeLeft = SIMD2<Float>(0, 0)

    // Oculomotor state machine (FIXATION / SACCADE)
    private var oculoState: OculomotorState = .fixation
    private var anchorRight = SIMD2<Float>(0, 0)
    private var anchorLeft = SIMD2<Float>(0, 0)
    private var saccadeStartRight = SIMD2<Float>(0, 0)
    private var saccadeStartLeft = SIMD2<Float>(0, 0)
    private var saccadeTargetRight = SIMD2<Float>(0, 0)
    private var saccadeTargetLeft = SIMD2<Float>(0, 0)
    private var saccadeElapsed: Float = 0
    private var saccadeDuration: Float = 0.045
    private var currentGazeRight = SIMD2<Float>(0, 0)
    private var currentGazeLeft = SIMD2<Float>(0, 0)

    // Heavy fixation drift filters (minCutoff = 0.4 Hz)
    private var fixYawR = ScalarOneEuroFilter(minCutoff: 0.4, beta: 0.02)
    private var fixPitchR = ScalarOneEuroFilter(minCutoff: 0.4, beta: 0.02)
    private var fixYawL = ScalarOneEuroFilter(minCutoff: 0.4, beta: 0.02)
    private var fixPitchL = ScalarOneEuroFilter(minCutoff: 0.4, beta: 0.02)

    // VOR head-rotation tracking between 33.3 ms camera ticks
    private var hasHeadPose: Bool = false
    private var lastHeadYawDeg: Float = 0
    private var lastHeadPitchDeg: Float = 0
    private var accumulatedVORYawDeg: Float = 0
    private var accumulatedVORPitchDeg: Float = 0

    // Asymmetric One-Euro filters for all 102 UE keys + 30->90 Hz linear target interpolation
    private var faceFilters: [AsymmetricOneEuroFilter] = Array(
        repeating: AsymmetricOneEuroFilter(),
        count: UEKey.payloadCount
    )
    private var prevObsUE: [Float] = Array(repeating: 0, count: UEKey.payloadCount)
    private var ticksSinceFreshObs: Int = 0
    private var appliedSmoothingLevel: SmoothingLevel = .medium

    // 45 ms bilabial plosive pulse timer (P/B/M)
    private var plosivePulseRemaining: Float = 0
    private var lastTimestamp: TimeInterval = 0
    private var latestObs: Observation30Hz = .empty

    public init() {}

    public func reset() {
        history.reset()
        prevObsEyeClosedR = 0
        prevObsEyeClosedL = 0
        blinkPhaseR = .open
        blinkPhaseL = .open
        wantClosedR = false
        wantClosedL = false
        blinkFreezeStartTime = 0
        blinkClearFramesRemaining = 0
        isGazeFrozenForBlink = false
        oculoState = .fixation
        hasHeadPose = false
        accumulatedVORYawDeg = 0
        accumulatedVORPitchDeg = 0
        plosivePulseRemaining = 0
        for i in 0..<faceFilters.count {
            faceFilters[i].reset()
            prevObsUE[i] = 0
        }
        ticksSinceFreshObs = 0
    }

    private func syncFilterTuningIfNeeded() {
        guard appliedSmoothingLevel != smoothingLevel else { return }
        appliedSmoothingLevel = smoothingLevel
        let aCut = smoothingLevel.attackMinCutoff
        let aBeta = smoothingLevel.attackBeta
        let rCut = smoothingLevel.releaseMinCutoff
        let rBeta = smoothingLevel.releaseBeta
        for i in 0..<faceFilters.count {
            faceFilters[i].attackMinCutoff = aCut
            faceFilters[i].attackBeta = aBeta
            faceFilters[i].releaseMinCutoff = rCut
            faceFilters[i].releaseBeta = rBeta
        }
        let fixCut = smoothingLevel.fixationCutoff
        fixYawR.minCutoff = fixCut
        fixPitchR.minCutoff = fixCut
        fixYawL.minCutoff = fixCut
        fixPitchL.minCutoff = fixCut
    }

    /// Advances the 90 Hz synthesizer by one tick (`dt ~= 0.01111 s`).
    /// - Parameters:
    ///   - observation: Latest 30 Hz observation from the triple buffer.
    ///   - isFreshObservation: True on the ~30 Hz ticks where Loop A published a new frame.
    ///   - now: Monotonic timestamp (`CACurrentMediaTime()`).
    ///   - headYawDeg: Current HMD yaw in degrees from 90 Hz `DeviceAnchor` (optional).
    ///   - headPitchDeg: Current HMD pitch in degrees from 90 Hz `DeviceAnchor` (optional).
    ///   - micPlosiveTriggered: True if `MicPlosiveMonitor` detected a rapid consonant valley.
    public func step(
        observation: Observation30Hz,
        isFreshObservation: Bool,
        now: TimeInterval,
        headYawDeg: Float? = nil,
        headPitchDeg: Float? = nil,
        micPlosiveTriggered: Bool = false
    ) -> SynthesizedFrame90Hz {
        let dt: Float
        if lastTimestamp > 0 && now > lastTimestamp {
            dt = Float(min(0.05, max(0.002, now - lastTimestamp)))
        } else {
            dt = 1.0 / 90.0
        }
        lastTimestamp = now

        // Track incremental 90 Hz HMD angular delta for VOR head-lock
        var stepHeadDYaw: Float = 0
        var stepHeadDPitch: Float = 0
        if let hYaw = headYawDeg, let hPitch = headPitchDeg {
            if hasHeadPose {
                stepHeadDYaw = Self.wrapAngleDelta(hYaw - lastHeadYawDeg)
                stepHeadDPitch = Self.wrapAngleDelta(hPitch - lastHeadPitchDeg)
            }
            lastHeadYawDeg = hYaw
            lastHeadPitchDeg = hPitch
            hasHeadPose = true
        }

        syncFilterTuningIfNeeded()

        if isFreshObservation {
            prevObsUE = latestObs.directUEOverrides
            latestObs = observation
            ticksSinceFreshObs = 0
            history.push(observation)
            // Softly decay accumulated inter-frame VOR delta instead of hard-zeroing so VOR readout & lock stay smooth
            accumulatedVORYawDeg *= 0.35
            accumulatedVORPitchDeg *= 0.35
            handleFreshCameraFrame(observation, now: now)
        } else {
            ticksSinceFreshObs = min(3, ticksSinceFreshObs + 1)
        }

        // Safety guard: never allow BlinkLatch gaze freeze to hang > 0.35s on ambiguous mid-blink frames
        if isGazeFrozenForBlink && (now - blinkFreezeStartTime) > 0.35 && max(latestObs.blinkProbRight, latestObs.blinkProbLeft) < 0.72 {
            isGazeFrozenForBlink = false
            blinkClearFramesRemaining = 0
            oculoState = .fixation
        }

        // --- Stage 1: Procedural BlinkLatch Envelope (90 Hz, deadlock-proof) ---
        let (lidR, lidL) = advanceBlinkEnvelopes(dt: dt)

        // --- Stage 2 & 3: Oculomotor State Machine + 90 Hz VOR Lock ---
        if isGazeFrozenForBlink {
            oculoState = .blinkLatch
            currentGazeRight = frozenGazeRight
            currentGazeLeft = frozenGazeLeft
        } else if oculoState == .saccade {
            saccadeElapsed += dt
            let tau = min(1.0, saccadeElapsed / max(0.015, saccadeDuration))
            // Minimum-jerk trajectory s(tau) = 3*tau^2 - 2*tau^3
            let s = tau * tau * (3.0 - 2.0 * tau)
            currentGazeRight = saccadeStartRight + (saccadeTargetRight - saccadeStartRight) * s
            currentGazeLeft = saccadeStartLeft + (saccadeTargetLeft - saccadeStartLeft) * s

            if tau >= 1.0 {
                oculoState = .fixation
                anchorRight = saccadeTargetRight
                anchorLeft = saccadeTargetLeft
                fixYawR.snap(to: currentGazeRight.x)
                fixPitchR.snap(to: currentGazeRight.y)
                fixYawL.snap(to: currentGazeLeft.x)
                fixPitchL.snap(to: currentGazeLeft.y)
            }
        } else {
            // FIXATION: heavy drift damping + 0 ms VOR head-lock between 33.3 ms ticks
            oculoState = .fixation
            if vorEnabled && hasHeadPose {
                // Clamp accumulated VOR delta to +/- 8 deg so deliberate large head+eye turns never fight saccades
                accumulatedVORYawDeg = max(-8.0, min(8.0, accumulatedVORYawDeg - stepHeadDYaw))
                accumulatedVORPitchDeg = max(-6.0, min(6.0, accumulatedVORPitchDeg - stepHeadDPitch))
            } else {
                accumulatedVORYawDeg = 0
                accumulatedVORPitchDeg = 0
            }

            let targetYR = anchorRight.x + accumulatedVORYawDeg
            let targetPR = anchorRight.y + accumulatedVORPitchDeg
            let targetYL = anchorLeft.x + accumulatedVORYawDeg
            let targetPL = anchorLeft.y + accumulatedVORPitchDeg

            currentGazeRight = SIMD2<Float>(
                fixYawR.filter(targetYR, dt: dt),
                fixPitchR.filter(targetPR, dt: dt)
            )
            currentGazeLeft = SIMD2<Float>(
                fixYawL.filter(targetYL, dt: dt),
                fixPitchL.filter(targetPL, dt: dt)
            )
        }

        // Apply either Per-Eye Independent Gaze OR Binocular Conjugate Vergence Constraint
        let finalYR: Float
        let finalPR: Float
        let finalYL: Float
        let finalPL: Float
        let convDeg: Float
        if perEyeGazeEnabled {
            var yR = max(-maxGazeDegrees, min(maxGazeDegrees, currentGazeRight.x))
            var yL = max(-maxGazeDegrees, min(maxGazeDegrees, currentGazeLeft.x))
            let pR = max(-maxGazeDegrees, min(maxGazeDegrees, currentGazeRight.y))
            let pL = max(-maxGazeDegrees, min(maxGazeDegrees, currentGazeLeft.y))
            // Allow genuine inward convergence (cross-eyes up to +25 deg) & independent pitch,
            // while softly capping outward divergence (wall-eyes) to -3.0 deg so 1-frame glitches stay natural!
            let rawConv = yL - yR
            if rawConv < -3.0 {
                let excess = (-3.0 - rawConv) * 0.5
                yL += excess
                yR -= excess
            } else if rawConv > 25.0 {
                let excess = (rawConv - 25.0) * 0.5
                yL -= excess
                yR += excess
            }
            finalYR = max(-maxGazeDegrees, min(maxGazeDegrees, yR))
            finalPR = pR
            finalYL = max(-maxGazeDegrees, min(maxGazeDegrees, yL))
            finalPL = pL
            convDeg = finalYL - finalYR
        } else {
            let solved = Self.solveBinocularConjugateVergence(
                yawRight: currentGazeRight.x,
                pitchRight: currentGazeRight.y,
                yawLeft: currentGazeLeft.x,
                pitchLeft: currentGazeLeft.y
            )
            finalYR = solved.yawRight
            finalPR = solved.pitchRight
            finalYL = solved.yawLeft
            finalPL = solved.pitchLeft
            convDeg = solved.convergence
        }

        // --- Stage 4: Cross-Talk Cancellation, Asymmetric 1€ Filter & Mic Plosive Assist ---
        var ue = Array(repeating: Float(0), count: UEKey.payloadCount)

        // Populate bytes 0..7 from 90 Hz Gaze Synth
        let normScale = 1.0 / max(10.0, maxGazeDegrees)
        ue[UEKey.eyeLookOutRight.rawValue] = clamp01(finalYR * normScale)
        ue[UEKey.eyeLookInRight.rawValue] = clamp01(-finalYR * normScale)
        ue[UEKey.eyeLookUpRight.rawValue] = clamp01(finalPR * normScale)
        ue[UEKey.eyeLookDownRight.rawValue] = clamp01(-finalPR * normScale)

        ue[UEKey.eyeLookOutLeft.rawValue] = clamp01(-finalYL * normScale)
        ue[UEKey.eyeLookInLeft.rawValue] = clamp01(finalYL * normScale)
        ue[UEKey.eyeLookUpLeft.rawValue] = clamp01(finalPL * normScale)
        ue[UEKey.eyeLookDownLeft.rawValue] = clamp01(-finalPL * normScale)

        // Populate bytes 8..9 from BlinkLatch + Cross-Talk Cancellation
        let rawCheekSquintR = latestObs.directUEOverrides[UEKey.cheekSquintRight.rawValue]
        let rawCheekSquintL = latestObs.directUEOverrides[UEKey.cheekSquintLeft.rawValue]
        let nonBlinkLidR = max(0, latestObs.rawEyeClosedRight - 0.35 * rawCheekSquintR)
        let nonBlinkLidL = max(0, latestObs.rawEyeClosedLeft - 0.35 * rawCheekSquintL)
        ue[UEKey.eyeClosedRight.rawValue] = clamp01(max(lidR, nonBlinkLidR * (isGazeFrozenForBlink ? 1.0 : 0.6)))
        ue[UEKey.eyeClosedLeft.rawValue] = clamp01(max(lidL, nonBlinkLidL * (isGazeFrozenForBlink ? 1.0 : 0.6)))

        // Populate bytes 14..90 via 30->90 Hz linear interpolation + Asymmetric One-Euro filter!
        // Interpolating across the 3 ticks per 30 Hz camera frame eliminates 3x derivative velocity spikes!
        let interpFrac = min(1.0, Float(ticksSinceFreshObs + 1) / 3.0)
        for idx in 14...90 {
            // Keep strictly zeroed nasal constrict unused; CheekSuck is now active!
            if idx == UEKey.nasalConstrictRight.rawValue || idx == UEKey.nasalConstrictLeft.rawValue {
                ue[idx] = 0
                continue
            }
            let targetRaw = idx < latestObs.directUEOverrides.count ? latestObs.directUEOverrides[idx] : 0
            let prevRaw = idx < prevObsUE.count ? prevObsUE[idx] : targetRaw
            let smoothRaw = prevRaw + (targetRaw - prevRaw) * interpFrac
            ue[idx] = faceFilters[idx].filter(smoothRaw, dt: dt)
        }

        // Mic Plosive Assist: 45 ms MouthClosed / MouthPress pulse during P/B/M consonant valleys while JawOpen > 0.12
        let jawOpen = ue[UEKey.jawOpen.rawValue]
        if micPlosiveEnabled && micPlosiveTriggered && jawOpen > 0.12 {
            plosivePulseRemaining = 0.045
        }
        var plosiveActive = false
        if plosivePulseRemaining > 0 {
            plosiveActive = true
            let pulseEnv = min(1.0, plosivePulseRemaining / 0.025)
            ue[UEKey.mouthClosed.rawValue] = max(ue[UEKey.mouthClosed.rawValue], 0.85 * pulseEnv)
            ue[UEKey.mouthPressRight.rawValue] = max(ue[UEKey.mouthPressRight.rawValue], 0.65 * pulseEnv)
            ue[UEKey.mouthPressLeft.rawValue] = max(ue[UEKey.mouthPressLeft.rawValue], 0.65 * pulseEnv)
            plosivePulseRemaining = max(0, plosivePulseRemaining - dt)
        }

        return SynthesizedFrame90Hz(
            timestamp: now,
            state: oculoState,
            pitchRightDeg: finalPR,
            yawRightDeg: finalYR,
            pitchLeftDeg: finalPL,
            yawLeftDeg: finalYL,
            convergenceDeg: convDeg,
            eyeClosedRight: ue[UEKey.eyeClosedRight.rawValue],
            eyeClosedLeft: ue[UEKey.eyeClosedLeft.rawValue],
            vorDeltaYawDeg: accumulatedVORYawDeg,
            vorDeltaPitchDeg: accumulatedVORPitchDeg,
            blinkLatchActive: isGazeFrozenForBlink,
            micPlosivePulseActive: plosiveActive,
            flags: latestObs.flags,
            ueWeights: ue
        )
    }

    // MARK: - 30 Hz Event Processing

    private func handleFreshCameraFrame(_ obs: Observation30Hz, now: TimeInterval) {
        let deltaClosedR = obs.rawEyeClosedRight - prevObsEyeClosedR
        let deltaClosedL = obs.rawEyeClosedLeft - prevObsEyeClosedL
        prevObsEyeClosedR = obs.rawEyeClosedRight
        prevObsEyeClosedL = obs.rawEyeClosedLeft

        // 1. BlinkLatch Onset Detection (Section 5.2.1) — deadlock-proof with unilateral wink isolation!
        let blinkTriggerR = blinkLatchEnabled && (obs.blinkProbRight > 0.55 || deltaClosedR > 0.32)
        let blinkTriggerL = blinkLatchEnabled && (obs.blinkProbLeft > 0.55 || deltaClosedL > 0.32)
        let keepClosedR = blinkLatchEnabled && (obs.blinkProbRight > 0.40 || obs.rawEyeClosedRight > 0.55)
        let keepClosedL = blinkLatchEnabled && (obs.blinkProbLeft > 0.40 || obs.rawEyeClosedLeft > 0.55)
        wantClosedR = blinkTriggerR || keepClosedR
        wantClosedL = blinkTriggerL || keepClosedL

        // Never promote an asymmetric wink into a bilateral BlinkLatch!
        // Both eyes must be closing together (|R - L| < 0.28 and both > 0.42) to freeze gaze & sync lids.
        let eyeAsym = abs(obs.rawEyeClosedRight - obs.rawEyeClosedLeft)
        let bilateralBlink = blinkTriggerR && blinkTriggerL
            && eyeAsym < 0.28
            && obs.rawEyeClosedRight > 0.42
            && obs.rawEyeClosedLeft > 0.42
        let anyBlinkTrigger = blinkTriggerR || blinkTriggerL
        let maxBlinkProb = max(obs.blinkProbRight, obs.blinkProbLeft)

        if bilateralBlink {
            if !isGazeFrozenForBlink {
                // Roll active gaze back to camera snapshot t - 1 to erase pre-blink downward eye roll!
                let prevSnap = history.snapshot(back: 1)
                if perEyeGazeEnabled {
                    frozenGazeRight = SIMD2<Float>(prevSnap.yawRightDeg, prevSnap.pitchRightDeg)
                    frozenGazeLeft = SIMD2<Float>(prevSnap.yawLeftDeg, prevSnap.pitchLeftDeg)
                } else {
                    let (yr, pr, yl, pl, _) = Self.solveBinocularConjugateVergence(
                        yawRight: prevSnap.yawRightDeg,
                        pitchRight: prevSnap.pitchRightDeg,
                        yawLeft: prevSnap.yawLeftDeg,
                        pitchLeft: prevSnap.pitchLeftDeg
                    )
                    frozenGazeRight = SIMD2<Float>(yr, pr)
                    frozenGazeLeft = SIMD2<Float>(yl, pl)
                }
                isGazeFrozenForBlink = true
                blinkFreezeStartTime = now
            }
            blinkClearFramesRemaining = 1

            if case .open = blinkPhaseR {
                blinkOnsetTimeR = now
                blinkPhaseR = .closing(elapsed: 0, startVal: 0)
            }
            if case .open = blinkPhaseL {
                blinkOnsetTimeL = now
                blinkPhaseL = .closing(elapsed: 0, startVal: 0)
            }
            if case .closing(let eR, _) = blinkPhaseR, case .closing(let eL, _) = blinkPhaseL {
                let synced = max(eR, eL)
                blinkPhaseR = .closing(elapsed: synced, startVal: 0)
                blinkPhaseL = .closing(elapsed: synced, startVal: 0)
            }
            return
        }

        if anyBlinkTrigger {
            // Unilateral wink: drive ONLY the winking eye's procedural lid without locking gaze or the other eye!
            if blinkTriggerR, case .open = blinkPhaseR {
                blinkOnsetTimeR = now
                blinkPhaseR = .closing(elapsed: 0, startVal: 0)
            }
            if blinkTriggerL, case .open = blinkPhaseL {
                blinkOnsetTimeL = now
                blinkPhaseL = .closing(elapsed: 0, startVal: 0)
            }
        }

        // Release BlinkLatch cleanly once blinkProb drops below 0.44 (no deadzone gap!)
        if isGazeFrozenForBlink {
            if maxBlinkProb < 0.44 {
                if blinkClearFramesRemaining > 0 {
                    blinkClearFramesRemaining -= 1
                }
                if blinkClearFramesRemaining == 0 {
                    isGazeFrozenForBlink = false
                    oculoState = .fixation
                }
            }
            if isGazeFrozenForBlink {
                return
            }
        }

        // 2. Solve target gaze from fresh 30 Hz observation (per-eye independent OR conjugate vergence)
        let targetR: SIMD2<Float>
        let targetL: SIMD2<Float>
        if perEyeGazeEnabled {
            targetR = SIMD2<Float>(obs.yawRightDeg, obs.pitchRightDeg)
            targetL = SIMD2<Float>(obs.yawLeftDeg, obs.pitchLeftDeg)
        } else {
            let (targetYR, targetPR, targetYL, targetPL, _) = Self.solveBinocularConjugateVergence(
                yawRight: obs.yawRightDeg,
                pitchRight: obs.pitchRightDeg,
                yawLeft: obs.yawLeftDeg,
                pitchLeft: obs.pitchLeftDeg
            )
            targetR = SIMD2<Float>(targetYR, targetPR)
            targetL = SIMD2<Float>(targetYL, targetPL)
        }

        let stepDegR = simd_length(targetR - anchorRight)
        let stepDegL = simd_length(targetL - anchorLeft)
        let stepDeg = max(stepDegR, stepDegL)
        let varianceHigh = max(obs.gazeVariance.x, obs.gazeVariance.y) > 7.5

        // 3. Saccade Trigger (> 4.2 deg outside a blink) or mid-flight endpoint refinement
        // Raised from 2.5 deg so calibrated 1-2 deg pupil jitter stays locked in smooth FIXATION!
        if oculoState == .saccade {
            if !varianceHigh {
                // Refine landing endpoint cleanly when low-variance frame t+1 arrives
                saccadeTargetRight = targetR
                saccadeTargetLeft = targetL
            }
        } else if stepDeg > 4.2 || varianceHigh {
            oculoState = .saccade
            saccadeStartRight = currentGazeRight
            saccadeStartLeft = currentGazeLeft
            saccadeTargetRight = targetR
            saccadeTargetLeft = targetL
            saccadeElapsed = 0
            // T = clamp(25 ms + 1.8 ms/deg * dTheta, 35 ms, 75 ms)
            let ms = min(75.0, max(35.0, 25.0 + 1.8 * stepDeg))
            saccadeDuration = ms / 1000.0
        } else {
            // Smooth micro-adjustment inside FIXATION anchor
            anchorRight = anchorRight * 0.78 + targetR * 0.22
            anchorLeft = anchorLeft * 0.78 + targetL * 0.22
        }
    }

    private func advanceBlinkEnvelopes(dt: Float) -> (Float, Float) {
        let r = stepOneLid(&blinkPhaseR, wantClosed: wantClosedR, dt: dt)
        let l = stepOneLid(&blinkPhaseL, wantClosed: wantClosedL, dt: dt)
        return (r, l)
    }

    private func stepOneLid(_ phase: inout BlinkPhase, wantClosed: Bool, dt: Float) -> Float {
        switch phase {
        case .open:
            return 0.0
        case .closing(let elapsed, let startVal):
            let next = elapsed + dt
            let t = min(1.0, next / 0.045) // 45 ms cubic snap shut
            let val = startVal + (1.0 - startVal) * (t * t * t)
            if t >= 1.0 {
                // Deadlock-proof: if eye already started opening during the 45 ms close, open immediately!
                phase = wantClosed ? .holdingClosed : .opening(elapsed: 0, startVal: 1.0)
                return 1.0
            }
            phase = .closing(elapsed: next, startVal: startVal)
            return val
        case .holdingClosed:
            if !wantClosed {
                phase = .opening(elapsed: 0, startVal: 1.0)
            }
            return 1.0
        case .opening(let elapsed, let startVal):
            if wantClosed {
                let currentVal = startVal * (1.0 - min(1.0, elapsed / 0.085))
                phase = .closing(elapsed: 0, startVal: currentVal)
                return currentVal
            }
            let next = elapsed + dt
            let t = min(1.0, next / 0.085) // 85 ms smoothstep open
            let smooth = t * t * (3.0 - 2.0 * t)
            let val = startVal * (1.0 - smooth)
            if t >= 1.0 {
                phase = .open
                return 0.0
            }
            phase = .opening(elapsed: next, startVal: startVal)
            return val
        }
    }

    // MARK: - Binocular Conjugate Vergence Solver (Section 5.2.2)

    /// Enforces shared vertical pitch `P = 0.5*(PL + PR)`, horizontal version `V = 0.5*(YL + YR)`,
    /// and clamped convergence `C = clamp(YL - YR, 0, 12)` so eyes converge naturally without ever diverging.
    public static func solveBinocularConjugateVergence(
        yawRight: Float,
        pitchRight: Float,
        yawLeft: Float,
        pitchLeft: Float
    ) -> (yawRight: Float, pitchRight: Float, yawLeft: Float, pitchLeft: Float, convergence: Float) {
        let p = 0.5 * (pitchLeft + pitchRight)
        let v = 0.5 * (yawLeft + yawRight)
        let c = min(12.0, max(0.0, yawLeft - yawRight))
        let yL = v + 0.5 * c
        let yR = v - 0.5 * c
        return (yR, p, yL, p, c)
    }

    @inline(__always)
    private static func wrapAngleDelta(_ d: Float) -> Float {
        var x = d
        while x > 180 { x -= 360 }
        while x < -180 { x += 360 }
        return x
    }

    @inline(__always)
    private func clamp01(_ v: Float) -> Float {
        min(max(v, 0.0), 1.0)
    }
}
