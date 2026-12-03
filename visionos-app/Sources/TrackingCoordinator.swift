import ARKit
import AudioToolbox
import CoreGraphics
import Foundation
import QuartzCore
import SwiftUI
import os
import simd

/// Throttled (~15 Hz) immutable snapshot consumed by SwiftUI Dashboard & Immersive HUD.
/// Prevents 90 Hz `@Published` re-evaluation overhead.
public struct UITelemetrySnapshot: Sendable {
    public var capture = CaptureDiagnostics()
    public var aneAudit = ANEComputePlanAudit()
    public var aneLastMs: Double = 0
    public var aneP50Ms: Double = 0
    public var aneP95Ms: Double = 0
    public var aneInferenceCount: UInt64 = 0
    public var udp = UDPTransportStats()
    public var synthFPS: Double = 0
    public var frame = SynthesizedFrame90Hz.empty
    public var headTrackingActive: Bool = false
    public var headYawDeg: Float = 0
    public var headPitchDeg: Float = 0
    public var micRMS: Float = 0
    public var micRunning: Bool = false
    public var immersiveProbeOpen: Bool = false
    public var topExpressions: [(name: String, value: Float)] = []
}

/// Non-isolated real-time execution engine owning Loop A (30 Hz), Loop B (90 Hz),
/// ARKit `WorldTrackingProvider`, `MicPlosiveMonitor`, and `PrioritizedUDPClient`.
/// Keeps the 90 Hz synthesis timer 100% free of `@MainActor` hops or lock contention.
public final class TrackingPipelineRuntime: @unchecked Sendable {
    private let tripleBuffer = TripleBuffer<Observation30Hz>(initial: .empty)
    public let aneTracker = ANEStatefulTracker()
    public let captureEngine: PersonaCaptureEngine
    private let synthesizer = OculomotorSynthesizer()
    private let udpClient = PrioritizedUDPClient()
    private let micMonitor = MicPlosiveMonitor()

    private let synthQueue = DispatchQueue(label: "com.picode.avp.ft.synth90", qos: .userInteractive)
    private var synthTimer: DispatchSourceTimer?

    private let headPoseLock = OSAllocatedUnfairLock(
        initialState: (active: false, yawDeg: Float(0), pitchDeg: Float(0), transform: matrix_identity_float4x4, provider: nil as WorldTrackingProvider?)
    )

    private struct SynthConfig {
        var syntheticDemo: Bool = false
        var vorEnabled: Bool = true
        var blinkLatchEnabled: Bool = true
        var micPlosiveEnabled: Bool = false
        var perEyeGazeEnabled: Bool = true
        var smoothingLevel: SmoothingLevel = .medium
        var immersiveOpen: Bool = false
    }
    private let synthConfigLock = OSAllocatedUnfairLock(initialState: SynthConfig())

    private var synthTickCount: UInt64 = 0
    private var synthFPSStart: TimeInterval = 0
    private var synthFPSCount: Int = 0
    private var currentSynthFPS: Double = 0
    private var syntheticPhaseTime: TimeInterval = 0
    private var lastSyntheticObsTick: TimeInterval = 0

    private let latestSnapshotLock = OSAllocatedUnfairLock(initialState: UITelemetrySnapshot())
    public var onTelemetrySnapshot: ((UITelemetrySnapshot) -> Void)?

    public init() {
        self.captureEngine = PersonaCaptureEngine(tripleBuffer: tripleBuffer, aneTracker: aneTracker)
    }

    public func start90HzLoop() {
        guard synthTimer == nil else { return }
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: synthQueue)
        timer.schedule(deadline: .now(), repeating: .nanoseconds(11_111_111), leeway: .milliseconds(1))
        synthFPSStart = CACurrentMediaTime()
        timer.setEventHandler { [weak self] in
            self?.run90HzTick()
        }
        timer.resume()
        self.synthTimer = timer
    }

    public func currentSnapshot() -> UITelemetrySnapshot {
        latestSnapshotLock.withLock { $0 }
    }

    /// Lock-safe 90 Hz head transform for head-locked `.cameraAnchor` inside RealityView (zero @Published churn).
    public func latestHeadTransform() -> simd_float4x4? {
        headPoseLock.withLock { state in
            state.active ? state.transform : nil
        }
    }

    public func setSyntheticDemo(_ enabled: Bool) {
        synthConfigLock.withLock { $0.syntheticDemo = enabled }
    }

    public func setSynthFlags(vor: Bool, blinkLatch: Bool, micPlosive: Bool, perEyeGaze: Bool, smoothing: SmoothingLevel) {
        synthConfigLock.withLock {
            $0.vorEnabled = vor
            $0.blinkLatchEnabled = blinkLatch
            $0.micPlosiveEnabled = micPlosive
            $0.perEyeGazeEnabled = perEyeGaze
            $0.smoothingLevel = smoothing
        }
    }

    public func configureUDP(host: String, port: UInt16, enabled: Bool) {
        udpClient.configure(host: host, port: port, enabled: enabled)
    }

    public func setMicRunning(_ enabled: Bool) {
        if enabled {
            micMonitor.start()
        } else {
            micMonitor.stop()
        }
    }

    public func injectManualBlink() {
        let now = CACurrentMediaTime()
        var obs = Observation30Hz.empty
        obs.captureTimestamp = now
        obs.blinkProbRight = 0.95
        obs.blinkProbLeft = 0.95
        obs.rawEyeClosedRight = 0.92
        obs.rawEyeClosedLeft = 0.92
        obs.pitchRightDeg = -18.0
        obs.pitchLeftDeg = -18.0
        obs.flags = [.faceValid, .eyesValid]
        tripleBuffer.publish(obs)
    }

    public func attachWorldTracking(_ provider: WorldTrackingProvider) {
        synthConfigLock.withLock { $0.immersiveOpen = true }
        headPoseLock.withLock {
            $0.provider = provider
            $0.active = true
        }
    }

    public func detachWorldTracking() {
        synthConfigLock.withLock { $0.immersiveOpen = false }
        headPoseLock.withLock {
            $0.active = false
            $0.provider = nil
        }
    }

    private func run90HzTick() {
        let now = CACurrentMediaTime()
        synthTickCount += 1
        synthFPSCount += 1
        if now - synthFPSStart >= 1.0 {
            currentSynthFPS = Double(synthFPSCount) / (now - synthFPSStart)
            synthFPSStart = now
            synthFPSCount = 0
        }

        let cfg = synthConfigLock.withLock { $0 }
        synthesizer.vorEnabled = cfg.vorEnabled
        synthesizer.blinkLatchEnabled = cfg.blinkLatchEnabled
        synthesizer.micPlosiveEnabled = cfg.micPlosiveEnabled
        synthesizer.perEyeGazeEnabled = cfg.perEyeGazeEnabled
        synthesizer.smoothingLevel = cfg.smoothingLevel

        var headYaw: Float? = nil
        var headPitch: Float? = nil
        let activeProvider: WorldTrackingProvider? = headPoseLock.withLock { $0.active ? $0.provider : nil }
        if let provider = activeProvider, provider.state == .running,
           let anchor = provider.queryDeviceAnchor(atTimestamp: now) {
            let m = anchor.originFromAnchorTransform
            let fwd = SIMD3<Float>(-m.columns.2.x, -m.columns.2.y, -m.columns.2.z)
            let horizLen = max(0.001, hypot(fwd.x, fwd.z))
            let yaw = atan2(fwd.x, -fwd.z) * (180.0 / Float.pi)
            let pitch = atan2(fwd.y, horizLen) * (180.0 / Float.pi)
            headYaw = yaw
            headPitch = pitch
            headPoseLock.withLock {
                $0.yawDeg = yaw
                $0.pitchDeg = pitch
                $0.transform = m
            }
        }

        let mic = micMonitor.pollFor90HzTick()
        captureEngine.setMicSilent(mic.isSilent)

        let obs: Observation30Hz
        let isFresh: Bool
        if cfg.syntheticDemo {
            if now - lastSyntheticObsTick >= (1.0 / 30.0) {
                lastSyntheticObsTick = now
                syntheticPhaseTime += (1.0 / 30.0)
                obs = Self.makeSyntheticObservation(t: syntheticPhaseTime, now: now, frame: synthTickCount / 3)
                isFresh = true
            } else {
                obs = .empty
                isFresh = false
            }
        } else {
            let consumed = tripleBuffer.consume()
            obs = consumed.value
            isFresh = consumed.isFresh
        }

        let frame = synthesizer.step(
            observation: obs,
            isFreshObservation: isFresh,
            now: now,
            headYawDeg: headYaw,
            headPitchDeg: headPitch,
            micPlosiveTriggered: mic.plosiveTriggered
        )

        udpClient.sendFrame(flags: frame.flags, ueWeights: frame.ueWeights)

        // Emit throttled UI snapshot at ~7.5 Hz (every 12th 90 Hz tick) so SwiftUI & RealityView stay 90 fps smooth!
        if synthTickCount % 12 == 0 {
            let headInfo = headPoseLock.withLock { $0 }
            let snap = UITelemetrySnapshot(
                capture: captureEngine.currentDiagnostics(),
                aneAudit: aneTracker.audit,
                aneLastMs: aneTracker.lastLatencyMs,
                aneP50Ms: aneTracker.p50LatencyMs,
                aneP95Ms: aneTracker.p95LatencyMs,
                aneInferenceCount: aneTracker.inferenceCount,
                udp: udpClient.currentStats(),
                synthFPS: currentSynthFPS,
                frame: frame,
                headTrackingActive: headInfo.active,
                headYawDeg: headInfo.yawDeg,
                headPitchDeg: headInfo.pitchDeg,
                micRMS: mic.rms,
                micRunning: mic.running,
                immersiveProbeOpen: cfg.immersiveOpen,
                topExpressions: Self.extractTopExpressions(from: frame.ueWeights)
            )
            latestSnapshotLock.withLock { $0 = snap }
            onTelemetrySnapshot?(snap)
        }
    }

    private static func makeSyntheticObservation(t: TimeInterval, now: TimeInterval, frame: UInt64) -> Observation30Hz {
        var obs = Observation30Hz.empty
        obs.captureTimestamp = now
        obs.frameIndex = frame
        obs.flags = [.faceValid, .eyesValid]

        let stepSlot = Int(t / 1.4) % 5
        let targets: [(Float, Float)] = [(0, 0), (18, 6), (-20, 4), (12, -10), (-14, -6)]
        let (baseYaw, basePitch) = targets[stepSlot]

        let blinkCycle = t.truncatingRemainder(dividingBy: 3.5)
        let isBlinking = blinkCycle > 3.22 && blinkCycle < 3.40
        let preBlinkArtifact: Float = (blinkCycle > 3.19 && blinkCycle < 3.40) ? -15.0 : 0.0

        obs.yawRightDeg = baseYaw - 1.5
        obs.yawLeftDeg = baseYaw + 1.5
        obs.pitchRightDeg = basePitch + preBlinkArtifact
        obs.pitchLeftDeg = basePitch + preBlinkArtifact
        obs.blinkProbRight = isBlinking ? 0.92 : 0.04
        obs.blinkProbLeft = isBlinking ? 0.92 : 0.04
        obs.rawEyeClosedRight = isBlinking ? 0.95 : 0.05
        obs.rawEyeClosedLeft = isBlinking ? 0.95 : 0.05
        obs.gazeVariance = SIMD2<Float>(0.25, 0.25)

        var ue = Array(repeating: Float(0), count: UEKey.payloadCount)
        let smile = Float(max(0, sin(t * 1.1))) * 0.78
        let jaw = Float(max(0, sin(t * 2.3))) * 0.55
        let brow = Float(max(0, sin(t * 0.8 + 1.0))) * 0.65
        let pucker = Float(max(0, sin(t * 1.5 + 2.2))) * 0.50

        ue[UEKey.mouthCornerPullRight.rawValue] = smile
        ue[UEKey.mouthCornerPullLeft.rawValue] = smile
        ue[UEKey.cheekSquintRight.rawValue] = smile * 0.55
        ue[UEKey.cheekSquintLeft.rawValue] = smile * 0.55
        ue[UEKey.jawOpen.rawValue] = jaw
        ue[UEKey.browInnerUpRight.rawValue] = brow
        ue[UEKey.browInnerUpLeft.rawValue] = brow
        ue[UEKey.browOuterUpRight.rawValue] = brow * 0.7
        ue[UEKey.browOuterUpLeft.rawValue] = brow * 0.7
        ue[UEKey.lipPuckerUpperRight.rawValue] = pucker
        ue[UEKey.lipPuckerUpperLeft.rawValue] = pucker
        ue[UEKey.lipPuckerLowerRight.rawValue] = pucker
        ue[UEKey.lipPuckerLowerLeft.rawValue] = pucker
        obs.directUEOverrides = ue
        return obs
    }

    private static func extractTopExpressions(from weights: [Float]) -> [(name: String, value: Float)] {
        let tracked: [UEKey] = [
            .eyeClosedRight, .eyeClosedLeft,
            .jawOpen, .mouthClosed,
            .mouthCornerPullRight, .mouthCornerPullLeft,
            .browInnerUpRight, .browOuterUpRight, .browLowererRight,
            .cheekSquintRight, .cheekPuffRight,
            .lipPuckerUpperRight, .lipFunnelUpperRight, .lipSuckUpperRight,
            .mouthFrownRight, .mouthPressRight, .tongueOut
        ]
        var pairs: [(name: String, value: Float)] = []
        pairs.reserveCapacity(tracked.count)
        for key in tracked {
            let idx = key.rawValue
            let val: Float = idx < weights.count ? weights[idx] : 0
            pairs.append((name: key.displayName, value: val))
        }
        pairs.sort { $0.value > $1.value }
        return Array(pairs.prefix(8))
    }
}

/// Main-actor UI state bridge observing the 15 Hz snapshots from `TrackingPipelineRuntime`.
@MainActor
public final class TrackingCoordinator: ObservableObject {
    @Published public var trackingEnabled: Bool = false
    @Published public var syntheticDemoMode: Bool = false
    @Published public var udpEnabled: Bool = false
    @Published public var targetHost: String = "192.168.1.99"
    @Published public var targetPortText: String = "9095"
    @Published public var mirrorHorizontal: Bool = true
    @Published public var runANEBenchmark: Bool = false
    @Published public var previewEnabled: Bool = true
    @Published public var idleGateEnabled: Bool = true
    @Published public var vorLockEnabled: Bool = true
    @Published public var blinkLatchEnabled: Bool = true
    @Published public var perEyeGazeEnabled: Bool = true
    @Published public var biteCancelEnabled: Bool = true
    @Published public var showDebugPanel: Bool = true
    @Published public var micPlosiveEnabled: Bool = false
    @Published public var mouthGain: Float = 1.25
    @Published public var eyeGain: Float = 1.25
    @Published public var symmetryAssist: SymmetryAssistLevel = .balanced
    @Published public var smoothingLevel: SmoothingLevel = .medium
    @Published public var activePreset: AvatarPreset = .balanced
    @Published public var activeWizardStep: CalibrationStep? = nil
    @Published public var wizardGazeOnlyMode: Bool = false
    @Published public var wizardSingleStepMode: Bool = false
    @Published public var showStepPicker: Bool = false
    @Published public var wizardCountdown: Int = 0
    @Published public var wizardCapturing: Bool = false
    @Published public var quickNeutralCountdown: Int = 0
    @Published public var hasCustomCalibration: Bool = false
    @Published public var immersiveProbeOpen: Bool = false

    @Published public var telemetry = UITelemetrySnapshot()
    @Published public var previewImage: CGImage? = nil

    private let runtime = TrackingPipelineRuntime()
    private var wizardTimerTask: Task<Void, Never>? = nil
    private var quickNeutralTask: Task<Void, Never>? = nil

    /// Non-isolated head transform accessor for RealityView's 90 Hz SceneEvents.Update loop.
    nonisolated public func latestHeadTransform() -> simd_float4x4? {
        runtime.latestHeadTransform()
    }

    public init() {
        runtime.captureEngine.onPreviewImage = { [weak self] cgImage in
            Task { @MainActor [weak self] in
                self?.previewImage = cgImage
            }
        }
        runtime.captureEngine.onCalibrationStepCompleted = { [weak self] completed in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.wizardCapturing = false
                self.hasCustomCalibration = true
                AudioServicesPlaySystemSound(1114) // Crisp completion chime (eyes-closed friendly!)
                let nextStep: CalibrationStep?
                if self.wizardSingleStepMode {
                    nextStep = nil
                } else if self.wizardGazeOnlyMode {
                    let steps = CalibrationStep.gazeOnlySteps
                    if let idx = steps.firstIndex(of: completed), idx + 1 < steps.count {
                        nextStep = steps[idx + 1]
                    } else {
                        nextStep = nil
                    }
                } else {
                    nextStep = completed.next
                }
                if let nextStep {
                    self.activeWizardStep = nextStep
                    self.scheduleAutoCountdown(for: nextStep)
                } else {
                    self.activeWizardStep = nil
                    self.wizardGazeOnlyMode = false
                    self.wizardSingleStepMode = false
                    self.wizardCountdown = 0
                }
            }
        }
        hasCustomCalibration = runtime.captureEngine.isProfileCustomCalibrated()
        runtime.onTelemetrySnapshot = { [weak self] snap in
            Task { @MainActor [weak self] in
                self?.telemetry = snap
            }
        }
        runtime.start90HzLoop()
        Task {
            let audit = await runtime.aneTracker.loadAndAudit()
            self.telemetry.aneAudit = audit
        }
    }

    public func toggleTracking(_ enabled: Bool) {
        trackingEnabled = enabled
        if enabled {
            applyCaptureSettings()
            runtime.captureEngine.start()
        } else {
            runtime.captureEngine.stop()
            previewImage = nil
        }
    }

    public func toggleSyntheticDemo(_ enabled: Bool) {
        syntheticDemoMode = enabled
        runtime.setSyntheticDemo(enabled)
    }

    public func applyUDPSettings() {
        let port = UInt16(targetPortText.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 9095
        let host = targetHost.trimmingCharacters(in: .whitespacesAndNewlines)
        runtime.configureUDP(host: host, port: port, enabled: udpEnabled)
    }

    public func toggleUDP(_ enabled: Bool) {
        udpEnabled = enabled
        applyUDPSettings()
    }

    public func applyCaptureSettings() {
        runtime.captureEngine.setMirrorHorizontal(mirrorHorizontal)
        runtime.captureEngine.setRunANEBenchmark(runANEBenchmark)
        runtime.captureEngine.setEnablePreviewImage(previewEnabled)
        runtime.captureEngine.setEnableIdleGate(idleGateEnabled)
        runtime.captureEngine.setBiteCancelEnabled(biteCancelEnabled)
        runtime.captureEngine.setMouthGain(mouthGain)
        runtime.captureEngine.setEyeGain(eyeGain)
        runtime.captureEngine.setSymmetryAssist(symmetryAssist)
        if !previewEnabled {
            previewImage = nil
        }
    }

    /// Starts a hands-free 2-second centered countdown before capturing neutral so your eyes
    /// are looking dead-center at the reticle (not off-center at a button!).
    public func calibrateNeutralFace() {
        quickNeutralTask?.cancel()
        quickNeutralCountdown = 2
        quickNeutralTask = Task { @MainActor [weak self] in
            guard let self else { return }
            AudioServicesPlaySystemSound(1104)
            try? await Task.sleep(for: .milliseconds(900))
            guard !Task.isCancelled else { return }
            self.quickNeutralCountdown = 1
            AudioServicesPlaySystemSound(1104)
            try? await Task.sleep(for: .milliseconds(900))
            guard !Task.isCancelled else { return }
            self.quickNeutralCountdown = 0
            AudioServicesPlaySystemSound(1114)
            self.runtime.captureEngine.requestNeutralCalibration()
        }
    }

    public func startCalibrationWizard() {
        quickNeutralTask?.cancel()
        quickNeutralCountdown = 0
        showStepPicker = false
        if !trackingEnabled {
            toggleTracking(true)
        }
        wizardGazeOnlyMode = false
        wizardSingleStepMode = false
        wizardCapturing = false
        activeWizardStep = .neutral
        scheduleAutoCountdown(for: .neutral)
    }

    public func startGazeCalibrationWizard() {
        quickNeutralTask?.cancel()
        quickNeutralCountdown = 0
        showStepPicker = false
        if !trackingEnabled {
            toggleTracking(true)
        }
        wizardGazeOnlyMode = true
        wizardSingleStepMode = false
        wizardCapturing = false
        activeWizardStep = .neutral
        scheduleAutoCountdown(for: .neutral)
    }

    public func startSingleStepCalibration(_ step: CalibrationStep) {
        quickNeutralTask?.cancel()
        quickNeutralCountdown = 0
        showStepPicker = false
        if !trackingEnabled {
            toggleTracking(true)
        }
        wizardGazeOnlyMode = false
        wizardSingleStepMode = true
        wizardCapturing = false
        activeWizardStep = step
        scheduleAutoCountdown(for: step)
    }

    public func cycleAvatarPreset() {
        activePreset = activePreset.next()
        eyeGain = activePreset.eyeGain
        mouthGain = activePreset.mouthGain
        symmetryAssist = activePreset.symmetry
        applyCaptureSettings()
    }

    private func scheduleAutoCountdown(for step: CalibrationStep) {
        wizardTimerTask?.cancel()
        let ticks: [Int] = step.isFastGazeStep ? [2, 1] : [3, 2, 1]
        wizardCountdown = ticks.first ?? 3
        wizardTimerTask = Task { @MainActor [weak self] in
            guard let self else { return }
            for tick in ticks {
                guard !Task.isCancelled, self.activeWizardStep == step else { return }
                self.wizardCountdown = tick
                AudioServicesPlaySystemSound(1104) // Soft countdown tick
                try? await Task.sleep(for: .milliseconds(900))
            }
            guard !Task.isCancelled, self.activeWizardStep == step else { return }
            self.wizardCountdown = 0
            self.wizardCapturing = true
            AudioServicesPlaySystemSound(1113) // Capture start tone
            self.runtime.captureEngine.captureCalibrationStep(step)
        }
    }

    public func skipCurrentWizardStep() {
        wizardTimerTask?.cancel()
        runtime.captureEngine.cancelCalibrationStep()
        wizardCapturing = false
        wizardCountdown = 0
        let nextStep: CalibrationStep?
        if wizardSingleStepMode {
            nextStep = nil
        } else if wizardGazeOnlyMode, let cur = activeWizardStep {
            let steps = CalibrationStep.gazeOnlySteps
            if let idx = steps.firstIndex(of: cur), idx + 1 < steps.count {
                nextStep = steps[idx + 1]
            } else {
                nextStep = nil
            }
        } else {
            nextStep = activeWizardStep?.next
        }
        if let next = nextStep {
            activeWizardStep = next
            scheduleAutoCountdown(for: next)
        } else {
            activeWizardStep = nil
            wizardGazeOnlyMode = false
            wizardSingleStepMode = false
        }
    }

    public func cancelCalibrationWizard() {
        wizardTimerTask?.cancel()
        quickNeutralTask?.cancel()
        runtime.captureEngine.cancelCalibrationStep()
        wizardCapturing = false
        wizardCountdown = 0
        quickNeutralCountdown = 0
        wizardGazeOnlyMode = false
        wizardSingleStepMode = false
        showStepPicker = false
        activeWizardStep = nil
    }

    public func resetAllToDefaults() {
        cancelCalibrationWizard()
        runtime.captureEngine.resetCalibrationToDefaults()
        hasCustomCalibration = false
        mirrorHorizontal = true
        runANEBenchmark = false
        previewEnabled = true
        idleGateEnabled = true
        vorLockEnabled = true
        blinkLatchEnabled = true
        perEyeGazeEnabled = true
        biteCancelEnabled = true
        showDebugPanel = true
        activePreset = .balanced
        mouthGain = 1.25
        eyeGain = 1.25
        symmetryAssist = .balanced
        smoothingLevel = .medium
        if micPlosiveEnabled {
            toggleMicPlosive(false)
        }
        applyCaptureSettings()
        applySynthSettings()
    }

    public func applySynthSettings() {
        runtime.setSynthFlags(
            vor: vorLockEnabled,
            blinkLatch: blinkLatchEnabled,
            micPlosive: micPlosiveEnabled,
            perEyeGaze: perEyeGazeEnabled,
            smoothing: smoothingLevel
        )
    }

    public func toggleMicPlosive(_ enabled: Bool) {
        micPlosiveEnabled = enabled
        applySynthSettings()
        runtime.setMicRunning(enabled)
    }

    public func triggerManualBlinkTest() {
        runtime.injectManualBlink()
    }

    public func attachWorldTrackingForImmersive(_ provider: WorldTrackingProvider) {
        immersiveProbeOpen = true
        runtime.attachWorldTracking(provider)
    }

    public func detachWorldTrackingForImmersive() {
        immersiveProbeOpen = false
        runtime.detachWorldTracking()
    }
}
