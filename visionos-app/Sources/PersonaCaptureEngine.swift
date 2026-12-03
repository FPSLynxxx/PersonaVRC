import AVFoundation
import Accelerate
import CoreImage
import CoreVideo
import Foundation
import QuartzCore
import Vision
import os

/// Live low-overhead diagnostic metrics for Tongue, CheekPuff, Resting Bite Cancellation, and Per-Eye Gaze.
public struct ExpressionDebugTelemetry: Sendable {
    // Tongue probe diagnostics
    public var tonguePinkRatio: Float = 0
    public var tongueInnerPink: Float = 0
    public var tongueOuterPink: Float = 0
    public var tongueMeanR: Int = 0
    public var tongueMeanG: Int = 0
    public var tongueMeanB: Int = 0
    public var tongueMeanRedness: Int = 0
    public var tongueFloor: Float = 0.12
    public var tonguePeak: Float = 0.45
    public var tongueGateOpen: Bool = false
    public var tongueOut: Float = 0
    public var tongueU: Float = 0
    public var tongueV: Float = 0

    // CheekPuff L/R diagnostics
    public var cheekHalfR: Float = 0.81
    public var cheekBaseR: Float = 0.81
    public var cheekExpandRPct: Float = 0
    public var cheekHalfL: Float = 0.81
    public var cheekBaseL: Float = 0.81
    public var cheekExpandLPct: Float = 0
    public var cheekShadeDeltaR: Float = 0
    public var cheekShadeDeltaL: Float = 0
    public var cheekGate: Float = 1.0
    public var cheekPuffR: Float = 0
    public var cheekPuffL: Float = 0
    public var cheekSuckR: Float = 0
    public var cheekSuckL: Float = 0

    // Resting bite / lip-suck cancellation diagnostics
    public var biteCancelEnabled: Bool = true
    public var restingBiteAsym: Float = 0
    public var upperLipBand: Float = 0.10
    public var upperLipBase: Float = 0.10
    public var lowerLipBand: Float = 0.12
    public var lowerLipBase: Float = 0.12
    public var innerGap: Float = 0.02
    public var innerGapBase: Float = 0.02
    public var lipSuckUpper: Float = 0
    public var lipSuckLower: Float = 0
    public var mouthPress: Float = 0

    // Per-eye gaze calibration & live raw deltas
    public var gazeCalibrated: Bool = false
    public var rawPupilDXRight: Float = 0
    public var rawPupilDYRight: Float = 0
    public var rawPupilDXLeft: Float = 0
    public var rawPupilDYLeft: Float = 0
    public var calSpanXRight: Float = 1.10
    public var calSpanXLeft: Float = 1.10
    public var calSpanYRight: Float = 0.84
    public var calSpanYLeft: Float = 0.84
    public var downCrossXRight: Float = 0
    public var downCrossXLeft: Float = 0
    public var pitchDriftWarning: Bool = false
}

/// Snapshot of Loop A capture health for the HUD preview.
public struct CaptureDiagnostics: Sendable {
    public var cameraAuthorized: Bool = false
    public var isRunning: Bool = false
    public var cameraName: String = "Not started"
    public var resolution: String = "—"
    public var pixelFormat: String = "—"
    public var captureFPS: Double = 0
    public var lumaDelta: Float = 0
    public var idleGateActive: Bool = false
    public var idleSkippedFrames: UInt64 = 0
    public var totalFrames: UInt64 = 0
    public var faceDetected: Bool = false
    public var faceYawDeg: Float = 0
    public var facePitchDeg: Float = 0
    public var faceRollDeg: Float = 0
    public var isInterrupted: Bool = false
    public var interruptionReason: String = "None"
    public var lastError: String? = nil
    public var isCustomCalibrated: Bool = false
    public var gazeCalibrated: Bool = false
    public var calibrationSamplesCaptured: Int = 0
    public var calibrationSamplesTarget: Int = 18
    public var lastSampleTimestamp: TimeInterval = 0
    public var visionMs: Double = 0
    public var probeMs: Double = 0
    public var loopATotalMs: Double = 0
    public var loopAP95Ms: Double = 0
    public var debug = ExpressionDebugTelemetry()
}

/// Loop A (30 Hz): Zero-copy NV12 IOSurface Persona capture, vImage luma idle gate,
/// live Vision face-landmark perception, and optional co-scheduled Stateful ANE Core ML benchmark.
public final class PersonaCaptureEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let perceptionQueue = DispatchQueue(
        label: "com.picode.avp.ft.perception",
        qos: .userInteractive
    )
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let tripleBuffer: TripleBuffer<Observation30Hz>
    public let aneTracker: ANEStatefulTracker

    // vImage / Plane-0 luma idle gate buffers (pre-allocated once, zero per-frame alloc)
    private var previousLumaROI: [UInt8] = []
    private var lumaROIWidth: Int = 0
    private var lumaROIHeight: Int = 0
    private var consecutiveStaticFrames: Int = 0
    private var staticSilenceStartTime: TimeInterval = 0

    // Reusable 224x224 BGRA CVPixelBuffer for Core ML ANE input
    private var cropPixelBuffer: CVPixelBuffer?
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let restartThrottleLock = OSAllocatedUnfairLock(initialState: TimeInterval(0))

    // Mutable settings protected by lightweight lock
    private struct Config {
        var mirrorHorizontal: Bool = true
        var runANEBenchmark: Bool = false
        var enableIdleGate: Bool = true
        var enablePreviewImage: Bool = true
        var biteCancelEnabled: Bool = true
        var micSilent: Bool = true
        var mouthGain: Float = 1.25
        var eyeGain: Float = 1.25
        var symmetryAssist: SymmetryAssistLevel = .balanced
        var recalibrateNeutralRequested: Bool = false
        var resetProfileRequested: Bool = false
        var activeCalibrationStep: CalibrationStep? = nil
        var calibrationSamplesRemaining: Int = 0
    }
    private let configLock = OSAllocatedUnfairLock(initialState: Config())

    // Persistent per-side anatomical calibration profile (loaded from UserDefaults)
    private var profile: FaceCalibrationProfile = FaceCalibrationProfile.load()
    private var prevCheekSquintR: Float = 0
    private var prevCheekSquintL: Float = 0
    private var prevBrowLowerR: Float = 0
    private var prevBrowLowerL: Float = 0
    private var winkLatchSide: Int = 0 // +1 = Right winking (Left open), -1 = Left winking (Right open)
    private var winkLatchHoldFrames: Int = 0
    private var baseBrowInnerDistIOD: Float = 0.34
    private var browInnerDistInitialized: Bool = false
    private var loopAMsRing: [Double] = Array(repeating: 0, count: 60)
    private var loopAMsRingIdx: Int = 0
    private var loopAMsRingCount: Int = 0
    private var emaVisionMs: Double = 0
    private var emaProbeMs: Double = 0
    private var emaLoopAMs: Double = 0

    // 3-frame spike-rejecting median filters for raw 30 Hz Vision landmarks (erases 1-frame Vision jitter!)
    private struct Median3 {
        var a: Float = 0
        var b: Float = 0
        var c: Float = 0
        var count: Int = 0

        mutating func reset() { count = 0 }

        @inline(__always)
        mutating func filter(_ x: Float) -> Float {
            if count == 0 {
                a = x; b = x; c = x; count = 1
                return x
            } else if count == 1 {
                b = x; c = x; count = 2
                return 0.5 * (a + b)
            }
            a = b; b = c; c = x
            if (a <= b && b <= c) || (c <= b && b <= a) { return b }
            if (b <= a && a <= c) || (c <= a && a <= b) { return a }
            return c
        }
    }

    private struct EyePupilMedianPair {
        var x = Median3()
        var y = Median3()
    }

    private struct LandmarkMedianBank {
        var rightPupil = EyePupilMedianPair()
        var leftPupil = EyePupilMedianPair()
        var mouthW = Median3(), halfR = Median3(), halfL = Median3()
        var outerH = Median3(), innerH = Median3()
        var cornerR = Median3(), cornerL = Median3()
        var upperDist = Median3(), lowerDist = Median3()
        var noseMidX = Median3(), mouthOffsetX = Median3()
        var upperBand = Median3(), lowerBand = Median3()
        var cheekR = Median3(), cheekL = Median3()
        var rBrowInnerGap = Median3(), rBrowOuterGap = Median3(), rBrowMidGap = Median3()
        var lBrowInnerGap = Median3(), lBrowOuterGap = Median3(), lBrowMidGap = Median3()
        var browInnerDist = Median3()
        var tonguePink = Median3()

        mutating func reset() {
            self = LandmarkMedianBank()
        }
    }
    private var medianBank = LandmarkMedianBank()

    // Callback fired on perception queue when a guided wizard step finishes its 18-frame capture burst
    public var onCalibrationStepCompleted: ((CalibrationStep) -> Void)?

    // Diagnostics & preview callback
    private let diagLock = OSAllocatedUnfairLock(initialState: CaptureDiagnostics())
    private var frameCounter: UInt64 = 0
    private var fpsWindowStart: TimeInterval = 0
    private var fpsWindowFrames: Int = 0
    private var lastPreviewTime: TimeInterval = 0
    private var prevGazeRight = SIMD2<Float>(0, 0)
    private var prevGazeLeft = SIMD2<Float>(0, 0)
    private var lastPublishedObs: Observation30Hz = .empty

    public var onPreviewImage: ((CGImage) -> Void)?

    public init(tripleBuffer: TripleBuffer<Observation30Hz>, aneTracker: ANEStatefulTracker) {
        self.tripleBuffer = tripleBuffer
        self.aneTracker = aneTracker
        super.init()
        self.cropPixelBuffer = Self.makeCropPixelBuffer(width: 224, height: 224)
        let initCal = profile.isCustomCalibrated
        let initGaze = profile.gazeCalibrated
        diagLock.withLock {
            $0.isCustomCalibrated = initCal
            $0.gazeCalibrated = initGaze
        }
        registerSessionNotifications()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    private func registerSessionNotifications() {
        let nc = NotificationCenter.default
        nc.addObserver(
            self,
            selector: #selector(handleSessionInterrupted(_:)),
            name: AVCaptureSession.wasInterruptedNotification,
            object: session
        )
        nc.addObserver(
            self,
            selector: #selector(handleSessionInterruptionEnded(_:)),
            name: AVCaptureSession.interruptionEndedNotification,
            object: session
        )
        nc.addObserver(
            self,
            selector: #selector(handleSessionRuntimeError(_:)),
            name: AVCaptureSession.runtimeErrorNotification,
            object: session
        )
    }

    @objc private func handleSessionInterrupted(_ notification: Notification) {
        let reasonText: String
        if let raw = notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int {
            switch raw {
            case 1: reasonText = "videoDeviceNotAvailableInBackground (1)"
            case 2: reasonText = "audioDeviceInUseByAnotherClient (2)"
            case 3: reasonText = "videoDeviceInUseByAnotherClient (3)"
            case 4: reasonText = "videoDeviceNotAvailableWithMultipleForegroundApps (4)"
            case 5: reasonText = "videoDeviceNotAvailableDueToSystemPressure (5)"
            default: reasonText = "InterruptionReason(\(raw))"
            }
        } else {
            reasonText = "Interrupted (no reason code)"
        }
        diagLock.withLock {
            $0.isInterrupted = true
            $0.interruptionReason = reasonText
        }
    }

    @objc private func handleSessionInterruptionEnded(_ notification: Notification) {
        diagLock.withLock {
            $0.isInterrupted = false
            $0.interruptionReason = "None (resumed)"
        }
        perceptionQueue.async { [weak self] in
            guard let self else { return }
            if !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    @objc private func handleSessionRuntimeError(_ notification: Notification) {
        let msg = (notification.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "AVCapture runtime error"
        diagLock.withLock {
            $0.lastError = msg
        }
    }

    // MARK: - Configuration setters

    public func setMirrorHorizontal(_ mirror: Bool) {
        configLock.withLock { $0.mirrorHorizontal = mirror }
    }

    public func setRunANEBenchmark(_ enabled: Bool) {
        configLock.withLock { $0.runANEBenchmark = enabled }
    }

    public func setEnableIdleGate(_ enabled: Bool) {
        configLock.withLock { $0.enableIdleGate = enabled }
    }

    public func setEnablePreviewImage(_ enabled: Bool) {
        configLock.withLock { $0.enablePreviewImage = enabled }
    }

    public func setBiteCancelEnabled(_ enabled: Bool) {
        configLock.withLock { $0.biteCancelEnabled = enabled }
    }

    public func setMicSilent(_ silent: Bool) {
        configLock.withLock { $0.micSilent = silent }
    }

    public func setMouthGain(_ gain: Float) {
        configLock.withLock { $0.mouthGain = max(0.5, min(2.5, gain)) }
    }

    public func setEyeGain(_ gain: Float) {
        configLock.withLock { $0.eyeGain = max(0.7, min(2.2, gain)) }
    }

    public func setSymmetryAssist(_ level: SymmetryAssistLevel) {
        configLock.withLock { $0.symmetryAssist = level }
    }

    public func requestNeutralCalibration() {
        configLock.withLock { $0.recalibrateNeutralRequested = true }
    }

    public func captureCalibrationStep(_ step: CalibrationStep) {
        diagLock.withLock {
            $0.calibrationSamplesCaptured = 0
            $0.calibrationSamplesTarget = 18
        }
        configLock.withLock {
            $0.activeCalibrationStep = step
            $0.calibrationSamplesRemaining = 18 // ~0.6s @ 30 Hz
        }
    }

    public func cancelCalibrationStep() {
        diagLock.withLock { $0.calibrationSamplesCaptured = 0 }
        configLock.withLock {
            $0.activeCalibrationStep = nil
            $0.calibrationSamplesRemaining = 0
        }
    }

    /// Returns true if the camera session is supposed to be running but hasn't delivered a frame in > 3.0s.
    public func isSessionStalled(now: TimeInterval) -> Bool {
        let diag = diagLock.withLock { $0 }
        guard diag.isRunning else { return false }
        let lastRestart = restartThrottleLock.withLock { $0 }
        if diag.lastSampleTimestamp <= 0 {
            return (now - lastRestart) > 3.5
        }
        return (now - diag.lastSampleTimestamp) > 3.0
    }

    /// Cleanly tears down and restarts `AVCaptureSession` to recover from a silent visionOS Persona stall.
    public func restartSession(force: Bool = false) {
        let now = CACurrentMediaTime()
        let allowed = restartThrottleLock.withLock { last -> Bool in
            if !force && (now - last) <= 3.5 { return false }
            last = now
            return true
        }
        guard allowed else { return }
        perceptionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.diagLock.withLock {
                $0.isRunning = false
                $0.captureFPS = 0
                $0.faceDetected = false
                $0.interruptionReason = "Recovering..."
            }
            self.configureAndRunSessionLocked()
        }
    }

    public func resetCalibrationToDefaults() {
        FaceCalibrationProfile.clearSaved()
        diagLock.withLock {
            $0.isCustomCalibrated = false
            $0.gazeCalibrated = false
        }
        configLock.withLock {
            $0.resetProfileRequested = true
            $0.activeCalibrationStep = nil
            $0.calibrationSamplesRemaining = 0
        }
    }

    public func isProfileCustomCalibrated() -> Bool {
        diagLock.withLock { $0.isCustomCalibrated }
    }

    public func isProfileGazeCalibrated() -> Bool {
        diagLock.withLock { $0.gazeCalibrated }
    }

    public func currentDiagnostics() -> CaptureDiagnostics {
        let now = CACurrentMediaTime()
        var copy = diagLock.withLock { $0 }
        if copy.isRunning && copy.lastSampleTimestamp > 0 && (now - copy.lastSampleTimestamp) > 1.5 {
            copy.captureFPS = 0
            copy.faceDetected = false
        }
        return copy
    }

    // MARK: - Lifecycle

    public func start() {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            diagLock.withLock { $0.cameraAuthorized = true; $0.lastError = nil }
            configureAndRunSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                self.diagLock.withLock {
                    $0.cameraAuthorized = granted
                    $0.lastError = granted ? nil : "Camera permission denied by user."
                }
                if granted {
                    self.configureAndRunSession()
                }
            }
        default:
            diagLock.withLock {
                $0.cameraAuthorized = false
                $0.lastError = "Camera permission denied/restricted. Enable in Settings > Privacy > Camera."
            }
        }
    }

    public func stop() {
        perceptionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.aneTracker.resetState()
            self.medianBank.reset()
            self.diagLock.withLock { $0.isRunning = false; $0.captureFPS = 0 }
        }
    }

    private func configureAndRunSession() {
        let now = CACurrentMediaTime()
        restartThrottleLock.withLock { $0 = now }
        perceptionQueue.async { [weak self] in
            self?.configureAndRunSessionLocked()
        }
    }

    private func configureAndRunSessionLocked() {
        if self.session.isRunning { return }

        self.session.beginConfiguration()

        // Clear any previous inputs/outputs on restart
        for input in self.session.inputs { self.session.removeInput(input) }
        for output in self.session.outputs { self.session.removeOutput(output) }

        // Section 5.1: Bind AVCaptureDevice.systemPreferredCamera (Persona virtual camera on visionOS)
        guard let device = AVCaptureDevice.systemPreferredCamera else {
            self.session.commitConfiguration()
            self.diagLock.withLock {
                $0.isRunning = false
                $0.lastError = "No systemPreferredCamera / Persona virtual camera available."
            }
            return
        }

        do {
            let input = try AVCaptureDeviceInput(device: device)
            if self.session.canAddInput(input) {
                self.session.addInput(input)
            }

            // Proven visionOS Persona virtual camera format (matches alvr-visionos CameraView.swift)
            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
            ]
            self.videoOutput.alwaysDiscardsLateVideoFrames = true
            self.videoOutput.setSampleBufferDelegate(self, queue: self.perceptionQueue)

            if self.session.canAddOutput(self.videoOutput) {
                self.session.addOutput(self.videoOutput)
            }

            self.diagLock.withLock {
                $0.cameraName = device.localizedName
                $0.lastError = nil
            }
        } catch {
            self.session.commitConfiguration()
            self.diagLock.withLock {
                $0.isRunning = false
                $0.lastError = "AVCapture setup failed: \(error.localizedDescription)"
            }
            return
        }

        // CRITICAL: commitConfiguration() MUST finish BEFORE startRunning() (otherwise AVFCapture throws NSGenericException!)
        self.session.commitConfiguration()
        self.session.startRunning()
        self.fpsWindowStart = CACurrentMediaTime()
        self.fpsWindowFrames = 0
        self.diagLock.withLock {
            $0.isRunning = self.session.isRunning
            $0.isInterrupted = false
            $0.interruptionReason = "Active"
            $0.lastSampleTimestamp = CACurrentMediaTime()
        }
    }

    // MARK: - AVCaptureVideoDataOutputSampleBufferDelegate (Loop A @ 30 Hz)

    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let now = CACurrentMediaTime()
        frameCounter += 1
        fpsWindowFrames += 1

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let pixFmt = CVPixelBufferGetPixelFormatType(pixelBuffer)

        if now - fpsWindowStart >= 1.0 {
            let fps = Double(fpsWindowFrames) / (now - fpsWindowStart)
            fpsWindowStart = now
            fpsWindowFrames = 0
            diagLock.withLock {
                $0.captureFPS = fps
                $0.resolution = "\(width)×\(height)"
                $0.pixelFormat = Self.fourCCString(pixFmt)
                $0.totalFrames = frameCounter
            }
        }

        let cfg = configLock.withLock { $0 }

        // 1. Zero-Copy Luma Idle Gate (gates ANE NPU execution only — NEVER freezes live Vision perception!)
        let lumaDelta = computeCenterLumaMeanAbsDiff(pixelBuffer: pixelBuffer)
        let isStaticFrame = lumaDelta < 0.65
        if isStaticFrame {
            if consecutiveStaticFrames == 0 {
                staticSilenceStartTime = now
            }
            consecutiveStaticFrames += 1
        } else {
            consecutiveStaticFrames = 0
            staticSilenceStartTime = 0
        }

        let skipANE = cfg.enableIdleGate && consecutiveStaticFrames >= 3
        let updateNeutral = isStaticFrame && cfg.micSilent && (now - staticSilenceStartTime > 1.0)

        // Optional throttled live Persona camera preview (~2 Hz, 160px wide -> near-zero GPU/SwiftUI overhead!)
        if cfg.enablePreviewImage && (now - lastPreviewTime >= 0.50), let onPreviewImage {
            lastPreviewTime = now
            if let cg = renderDownsampledPreview(pixelBuffer: pixelBuffer, mirror: cfg.mirrorHorizontal) {
                onPreviewImage(cg)
            }
        }

        // 2. Optional Stateful ANE Core ML Inference Benchmark (skipped during static idle frames to drop NPU power)
        var aneMs: Double = 0
        if !skipANE && cfg.runANEBenchmark, let cropPB = cropPixelBuffer {
            if copyCenterCrop224(from: pixelBuffer, to: cropPB, mirror: cfg.mirrorHorizontal) {
                let (_, ms) = aneTracker.runInference(faceCropBGRA224: cropPB, updateNeutral: updateNeutral)
                aneMs = ms
            }
        }

        // 3. Live Vision Face Landmarks Perception -> ALWAYS runs at 30 Hz so expressions/blinks never freeze!
        var obs = extractLiveVisionObservation(
            pixelBuffer: pixelBuffer,
            timestamp: now,
            frameIndex: frameCounter,
            mirrorHorizontal: cfg.mirrorHorizontal,
            mouthGain: cfg.mouthGain,
            eyeGain: cfg.eyeGain,
            biteCancelEnabled: cfg.biteCancelEnabled,
            symmetryAssist: cfg.symmetryAssist
        )
        obs.lumaDelta = lumaDelta
        obs.idleSkipped = skipANE
        obs.aneLatencyMs = aneMs

        lastPublishedObs = obs
        tripleBuffer.publish(obs)

        let faceDetected = obs.flags.contains(.faceValid)
        let total = frameCounter
        let totalMs = (CACurrentMediaTime() - now) * 1000.0
        emaLoopAMs = emaLoopAMs == 0 ? totalMs : (emaLoopAMs * 0.85 + totalMs * 0.15)
        loopAMsRing[loopAMsRingIdx] = totalMs
        loopAMsRingIdx = (loopAMsRingIdx + 1) % loopAMsRing.count
        loopAMsRingCount = min(loopAMsRing.count, loopAMsRingCount + 1)
        var p95LoopA = emaLoopAMs
        if loopAMsRingCount >= 10 && (frameCounter % 10 == 0) {
            let sorted = loopAMsRing.prefix(loopAMsRingCount).sorted()
            p95LoopA = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.95))]
        }
        let vMs = emaVisionMs
        let pMs = emaProbeMs
        let lMs = emaLoopAMs
        let updateP95 = (loopAMsRingCount >= 10 && (frameCounter % 10 == 0))
        diagLock.withLock {
            $0.lumaDelta = lumaDelta
            $0.idleGateActive = skipANE
            if skipANE { $0.idleSkippedFrames += 1 }
            $0.faceDetected = faceDetected
            $0.totalFrames = total
            $0.lastSampleTimestamp = now
            $0.visionMs = vMs
            $0.probeMs = pMs
            $0.loopATotalMs = lMs
            if updateP95 { $0.loopAP95Ms = p95LoopA }
        }
    }

    // MARK: - Plane-0 Luma Idle Gate (NV12 Zero-Copy)

    private func computeCenterLumaMeanAbsDiff(pixelBuffer: CVPixelBuffer) -> Float {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let isPlanar = CVPixelBufferIsPlanar(pixelBuffer)
        let width = isPlanar ? CVPixelBufferGetWidthOfPlane(pixelBuffer, 0) : CVPixelBufferGetWidth(pixelBuffer)
        let height = isPlanar ? CVPixelBufferGetHeightOfPlane(pixelBuffer, 0) : CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = isPlanar ? CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0) : CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let baseAddr = (isPlanar ? CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) : CVPixelBufferGetBaseAddress(pixelBuffer)) else {
            return 10.0
        }

        // Center 50% ROI sampled at stride 8 (ultra-fast <0.01 ms even on 1080p Persona frames!)
        let strideStep = 8
        let x0 = width / 4
        let y0 = height / 4
        let roiW = max(1, (width / 2) / strideStep)
        let roiH = max(1, (height / 2) / strideStep)
        let sampleCount = roiW * roiH

        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)
        let pixelStride = isPlanar ? 1 : 4
        let channelOffset = isPlanar ? 0 : 1

        if previousLumaROI.count != sampleCount || lumaROIWidth != roiW || lumaROIHeight != roiH {
            previousLumaROI = Array(repeating: 0, count: sampleCount)
            lumaROIWidth = roiW
            lumaROIHeight = roiH
            var idx = 0
            for ry in 0..<roiH {
                let rowOffset = (y0 + ry * strideStep) * bytesPerRow
                for rx in 0..<roiW {
                    previousLumaROI[idx] = ptr[rowOffset + (x0 + rx * strideStep) * pixelStride + channelOffset]
                    idx += 1
                }
            }
            return 10.0
        }

        var sumAbsDiff: Int = 0
        var idx = 0
        for ry in 0..<roiH {
            let rowOffset = (y0 + ry * strideStep) * bytesPerRow
            for rx in 0..<roiW {
                let cur = ptr[rowOffset + (x0 + rx * strideStep) * pixelStride + channelOffset]
                let prev = previousLumaROI[idx]
                sumAbsDiff += abs(Int(cur) - Int(prev))
                previousLumaROI[idx] = cur
                idx += 1
            }
        }
        return Float(sumAbsDiff) / Float(sampleCount)
    }

    // MARK: - Live Vision Face Landmarks Extractor (Immediate Real Tracking for PoC)

    private func extractLiveVisionObservation(
        pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        frameIndex: UInt64,
        mirrorHorizontal: Bool,
        mouthGain: Float,
        eyeGain: Float,
        biteCancelEnabled: Bool,
        symmetryAssist: SymmetryAssistLevel
    ) -> Observation30Hz {
        var obs = Observation30Hz.empty
        obs.captureTimestamp = timestamp
        obs.frameIndex = frameIndex

        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision3
        request.usesCPUOnly = false

        // Use per-frame VNImageRequestHandler inside autoreleasepool (Apple recommended for face landmarks):
        // prevents VNSequenceRequestHandler state wedging after camera restarts & keeps memory flat!
        let orientation: CGImagePropertyOrientation = mirrorHorizontal ? .upMirrored : .up
        let tVision0 = CACurrentMediaTime()
        var visionOK = false
        autoreleasepool {
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
            do {
                try handler.perform([request])
                visionOK = true
            } catch {
                visionOK = false
            }
        }
        guard visionOK else { return obs }
        let vElapsedMs = (CACurrentMediaTime() - tVision0) * 1000.0
        emaVisionMs = emaVisionMs == 0 ? vElapsedMs : (emaVisionMs * 0.85 + vElapsedMs * 0.15)

        guard let face = request.results?.first, let lm = face.landmarks else {
            return obs
        }

        let (needResetProfile, needNeutralOnly, activeStep) = configLock.withLock { cfg -> (Bool, Bool, CalibrationStep?) in
            let rProf = cfg.resetProfileRequested
            cfg.resetProfileRequested = false
            let rNeut = cfg.recalibrateNeutralRequested
            cfg.recalibrateNeutralRequested = false
            return (rProf, rNeut, cfg.activeCalibrationStep)
        }

        if needResetProfile {
            profile = .defaults
            prevCheekSquintR = 0
            prevCheekSquintL = 0
            prevBrowLowerR = 0
            prevBrowLowerL = 0
            browInnerDistInitialized = false
            baseBrowInnerDistIOD = 0.34
            medianBank.reset()
        } else if needNeutralOnly {
            profile.neutralSampleCount = 0
            browInnerDistInitialized = false
        }

        var flags: TrackingStatusFlags = [.faceValid]

        // Convert Vision face-box normalized landmarks into aspect-true image-pixel coordinates.
        let imgW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let imgH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let bb = face.boundingBox

        func toImage(_ pts: [CGPoint]?) -> [CGPoint] {
            guard let pts else { return [] }
            return pts.map { p in
                CGPoint(
                    x: (bb.origin.x + p.x * bb.size.width) * imgW,
                    y: (bb.origin.y + p.y * bb.size.height) * imgH
                )
            }
        }

        let rawREye = toImage(lm.rightEye?.normalizedPoints)
        let rawLEye = toImage(lm.leftEye?.normalizedPoints)
        let eyeCenterR = Self.centroid(rawREye)
        let eyeCenterL = Self.centroid(rawLEye)

        // Rigid anatomical scale ruler: Inter-Ocular Distance (IOD) in pixels.
        // Subtract resting `neutralEyeLineAngleRad` so anatomical eye-height asymmetry NEVER tilts the mouth!
        let leftMostEye = eyeCenterL.x <= eyeCenterR.x ? eyeCenterL : eyeCenterR
        let rightMostEye = eyeCenterL.x <= eyeCenterR.x ? eyeCenterR : eyeCenterL
        let dxEye = rightMostEye.x - leftMostEye.x
        let dyEye = rightMostEye.y - leftMostEye.y
        let iod = max(20.0, Float(hypot(dxEye, dyEye)))
        let rawEyeLineAngle = Float(atan2(dyEye, dxEye))
        let dynamicRollRad = max(-0.8, min(0.8, rawEyeLineAngle - profile.neutralEyeLineAngleRad))
        let eyeMid = CGPoint(x: (leftMostEye.x + rightMostEye.x) * 0.5, y: (leftMostEye.y + rightMostEye.y) * 0.5)
        let cosR = CGFloat(cos(-dynamicRollRad))
        let sinR = CGFloat(sin(-dynamicRollRad))

        func unroll(_ pts: [CGPoint]) -> [CGPoint] {
            pts.map { p in
                let tx = p.x - eyeMid.x
                let ty = p.y - eyeMid.y
                return CGPoint(
                    x: (tx * cosR - ty * sinR) / CGFloat(iod),
                    y: (tx * sinR + ty * cosR) / CGFloat(iod)
                )
            }
        }

        let rEyeU = unroll(rawREye)
        let lEyeU = unroll(rawLEye)
        let rPupilU = unroll(toImage(lm.rightPupil?.normalizedPoints))
        let lPupilU = unroll(toImage(lm.leftPupil?.normalizedPoints))
        let rBrowU = unroll(toImage(lm.rightEyebrow?.normalizedPoints))
        let lBrowU = unroll(toImage(lm.leftEyebrow?.normalizedPoints))
        let noseU = unroll(toImage(lm.nose?.normalizedPoints))
        let rawOuterLips = toImage(lm.outerLips?.normalizedPoints)
        let rawInnerLips = toImage(lm.innerLips?.normalizedPoints)
        let outerLipsU = unroll(rawOuterLips)
        let innerLipsU = unroll(rawInnerLips)
        let faceContourU = unroll(toImage(lm.faceContour?.normalizedPoints))

        let curNoseTipY: Float = noseU.isEmpty ? -0.48 : Float(noseU.min(by: { $0.y < $1.y })!.y)
        let vnPitchRad: Float = face.pitch?.floatValue ?? 0.0
        let vnYawRad: Float = face.yaw?.floatValue ?? 0.0
        let degPerRad: Float = 180.0 / Float.pi
        let liveYawDeg = vnYawRad * degPerRad
        let livePitchDeg = vnPitchRad * degPerRad
        let liveRollDeg = dynamicRollRad * degPerRad
        diagLock.withLock {
            $0.faceYawDeg = liveYawDeg
            $0.facePitchDeg = livePitchDeg
            $0.faceRollDeg = liveRollDeg
        }

        let pitchDeltaIOD: Float = profile.neutralSampleCount > 0 ? (curNoseTipY - profile.noseTipY) : 0.0
        let headPitchNorm: Float = max(-1.0, min(1.0, (pitchDeltaIOD * 4.0) + (vnPitchRad * 1.4)))

        // Analyze eyes with per-eye [closedEAR, openEAR], per-eye neutral pupil X/Y,
        // per-eye 4-direction extreme gaze multipliers + Up/Down->X & L/R->Y cross-axis decoupling +
        // 3-frame spike-rejecting median filter (via local stack copy -> zero Swift exclusivity conflicts!)
        var rPupilFilter = medianBank.rightPupil
        var rightEyeMetrics = analyzeEyeIOD(
            contour: rEyeU,
            pupil: rPupilU,
            pupilFilter: &rPupilFilter,
            openEAR: profile.openEARRight,
            closedEAR: profile.closedEARRight,
            basePupilRelX: profile.pupilRelXRight,
            basePupilRelY: profile.pupilRelYRight,
            calRightDX: profile.gazeRightDeltaXRight,
            calLeftDX: profile.gazeLeftDeltaXRight,
            calUpDY: profile.gazeUpDeltaYRight,
            calDownDY: profile.gazeDownDeltaYRight,
            calUpCrossX: profile.gazeUpCrossXRight,
            calDownCrossX: profile.gazeDownCrossXRight,
            calRightCrossY: profile.gazeRightCrossYRight,
            calLeftCrossY: profile.gazeLeftCrossYRight,
            downGazeEARFactor: profile.downGazeEARFactorRight,
            gazeCalibrated: profile.gazeCalibrated,
            headPitchNorm: headPitchNorm,
            cheekSquint: prevCheekSquintR,
            browLowerer: prevBrowLowerR,
            eyeGain: eyeGain
        )
        medianBank.rightPupil = rPupilFilter

        var lPupilFilter = medianBank.leftPupil
        var leftEyeMetrics = analyzeEyeIOD(
            contour: lEyeU,
            pupil: lPupilU,
            pupilFilter: &lPupilFilter,
            openEAR: profile.openEARLeft,
            closedEAR: profile.closedEARLeft,
            basePupilRelX: profile.pupilRelXLeft,
            basePupilRelY: profile.pupilRelYLeft,
            calRightDX: profile.gazeRightDeltaXLeft,
            calLeftDX: profile.gazeLeftDeltaXLeft,
            calUpDY: profile.gazeUpDeltaYLeft,
            calDownDY: profile.gazeDownDeltaYLeft,
            calUpCrossX: profile.gazeUpCrossXLeft,
            calDownCrossX: profile.gazeDownCrossXLeft,
            calRightCrossY: profile.gazeRightCrossYLeft,
            calLeftCrossY: profile.gazeLeftCrossYLeft,
            downGazeEARFactor: profile.downGazeEARFactorLeft,
            gazeCalibrated: profile.gazeCalibrated,
            headPitchNorm: headPitchNorm,
            cheekSquint: prevCheekSquintL,
            browLowerer: prevBrowLowerL,
            eyeGain: eyeGain
        )
        medianBank.leftPupil = lPupilFilter

        // Measure raw mouth/brow/cheek/lip features and run 3-frame spike-rejecting median filter!
        var rawFeatures = measureFaceFeatures(
            outer: outerLipsU,
            inner: innerLipsU,
            nose: noseU,
            contour: faceContourU,
            rBrow: rBrowU,
            lBrow: lBrowU,
            rEye: rEyeU,
            lEye: lEyeU
        )
        if rawFeatures.validMouth {
            rawFeatures.mouthW = medianBank.mouthW.filter(rawFeatures.mouthW)
            rawFeatures.halfRightW = medianBank.halfR.filter(rawFeatures.halfRightW)
            rawFeatures.halfLeftW = medianBank.halfL.filter(rawFeatures.halfLeftW)
            rawFeatures.outerH = medianBank.outerH.filter(rawFeatures.outerH)
            rawFeatures.innerH = medianBank.innerH.filter(rawFeatures.innerH)
            rawFeatures.rightCornerRelY = medianBank.cornerR.filter(rawFeatures.rightCornerRelY)
            rawFeatures.leftCornerRelY = medianBank.cornerL.filter(rawFeatures.leftCornerRelY)
            rawFeatures.upperLipDistFromNose = medianBank.upperDist.filter(rawFeatures.upperLipDistFromNose)
            rawFeatures.lowerLipDistFromNose = medianBank.lowerDist.filter(rawFeatures.lowerLipDistFromNose)
            rawFeatures.noseMidX = medianBank.noseMidX.filter(rawFeatures.noseMidX)
            rawFeatures.mouthCenterOffsetX = medianBank.mouthOffsetX.filter(rawFeatures.mouthCenterOffsetX)
            rawFeatures.upperLipBand = medianBank.upperBand.filter(rawFeatures.upperLipBand)
            rawFeatures.lowerLipBand = medianBank.lowerBand.filter(rawFeatures.lowerLipBand)
            rawFeatures.cheekHalfRightIOD = medianBank.cheekR.filter(rawFeatures.cheekHalfRightIOD)
            rawFeatures.cheekHalfLeftIOD = medianBank.cheekL.filter(rawFeatures.cheekHalfLeftIOD)
        }
        if rawFeatures.validBrows {
            rawFeatures.rBrowInnerGap = medianBank.rBrowInnerGap.filter(rawFeatures.rBrowInnerGap)
            rawFeatures.rBrowOuterGap = medianBank.rBrowOuterGap.filter(rawFeatures.rBrowOuterGap)
            rawFeatures.rBrowMidGap = medianBank.rBrowMidGap.filter(rawFeatures.rBrowMidGap)
            rawFeatures.lBrowInnerGap = medianBank.lBrowInnerGap.filter(rawFeatures.lBrowInnerGap)
            rawFeatures.lBrowOuterGap = medianBank.lBrowOuterGap.filter(rawFeatures.lBrowOuterGap)
            rawFeatures.lBrowMidGap = medianBank.lBrowMidGap.filter(rawFeatures.lBrowMidGap)
            rawFeatures.browInnerDistIOD = medianBank.browInnerDist.filter(rawFeatures.browInnerDistIOD)
        }

        // Measure live Persona tongue chroma ratio + buccal cheek luminance shading ratio (timed for profiler)!
        let tProbe0 = CACurrentMediaTime()
        var tongueProbe = probeOralCavityTongue(
            pixelBuffer: pixelBuffer,
            outerLipsImg: rawOuterLips,
            innerLipsImg: rawInnerLips,
            mirrorHorizontal: mirrorHorizontal
        )
        tongueProbe.pinkRatio = medianBank.tonguePink.filter(tongueProbe.pinkRatio)
        let cheekShade = probeCheekShading(
            pixelBuffer: pixelBuffer,
            outerLipsImg: rawOuterLips,
            faceContourImg: toImage(lm.faceContour?.normalizedPoints),
            noseImg: toImage(lm.nose?.normalizedPoints),
            mirrorHorizontal: mirrorHorizontal
        )
        let pElapsedMs = (CACurrentMediaTime() - tProbe0) * 1000.0
        emaProbeMs = emaProbeMs == 0 ? pElapsedMs : (emaProbeMs * 0.85 + pElapsedMs * 0.15)

        // Auto-calibrate resting neutral on first 20 calm frames when no custom wizard profile is saved
        if activeStep == nil && !profile.isCustomCalibrated && profile.neutralSampleCount < 20 {
            let calmEyes = rightEyeMetrics.valid && leftEyeMetrics.valid && rightEyeMetrics.ear > 0.16 && leftEyeMetrics.ear > 0.16
            let calmMouth = !rawFeatures.validMouth || rawFeatures.innerH < 0.09
            if profile.neutralSampleCount == 0 || (calmEyes && calmMouth) {
                absorbNeutralSample(
                    rawEyeLineAngle: rawEyeLineAngle,
                    curNoseTipY: curNoseTipY,
                    rightEye: rightEyeMetrics,
                    leftEye: leftEyeMetrics,
                    features: rawFeatures,
                    cheekShade: cheekShade
                )
            }
        }

        // Guided 14-step per-side Calibration Wizard capture burst
        if let step = activeStep {
            absorbWizardSample(
                step: step,
                rawEyeLineAngle: rawEyeLineAngle,
                curNoseTipY: curNoseTipY,
                rightEye: rightEyeMetrics,
                leftEye: leftEyeMetrics,
                features: rawFeatures,
                tonguePinkRatio: tongueProbe.pinkRatio,
                cheekShade: cheekShade
            )
        }

        // Ironclad Unilateral Wink Isolation with 3-frame release hysteresis!
        // Apple Vision Pro Persona couples the opposite eyelid slightly during a wink; whenever one eye
        // is clearly closing more than the other (asymDiff > 0.12) and the open eye stays above 0.28..0.32,
        // keep the open eye strictly at EyeClosed = 0.00 and BlinkProb = 0.00 (converting mild sympathetic
        // narrowing purely into natural EyeSquint, NEVER a bilateral blink!).
        if rightEyeMetrics.valid && leftEyeMetrics.valid {
            let ratioR = rightEyeMetrics.openRatio
            let ratioL = leftEyeMetrics.openRatio
            let asymDiff = ratioL - ratioR
            let bothFirmlyClosed = (ratioR < 0.26 && ratioL < 0.26)

            if bothFirmlyClosed {
                winkLatchSide = 0
                winkLatchHoldFrames = 0
            } else {
                let floorL = min(0.32, max(0.24, profile.winkOpenFloorLeft - 0.14))
                let floorR = min(0.32, max(0.24, profile.winkOpenFloorRight - 0.14))

                let activeRightWink = (asymDiff > 0.12 && ratioR < 0.78 && ratioL >= floorL)
                    || (ratioR < 0.36 && ratioL > 0.32)
                let activeLeftWink = (asymDiff < -0.12 && ratioL < 0.78 && ratioR >= floorR)
                    || (ratioL < 0.36 && ratioR > 0.32)

                if activeRightWink {
                    winkLatchSide = 1
                    winkLatchHoldFrames = 3
                } else if activeLeftWink {
                    winkLatchSide = -1
                    winkLatchHoldFrames = 3
                } else if winkLatchHoldFrames > 0 {
                    winkLatchHoldFrames -= 1
                    if winkLatchHoldFrames == 0 {
                        winkLatchSide = 0
                    }
                }

                if winkLatchSide == 1 && ratioL >= floorL {
                    leftEyeMetrics.eyeClosed = 0.0
                    leftEyeMetrics.blinkProb = 0.0
                    rightEyeMetrics.yawDeg = leftEyeMetrics.yawDeg
                    rightEyeMetrics.pitchDeg = leftEyeMetrics.pitchDeg
                } else if winkLatchSide == -1 && ratioR >= floorR {
                    rightEyeMetrics.eyeClosed = 0.0
                    rightEyeMetrics.blinkProb = 0.0
                    leftEyeMetrics.yawDeg = rightEyeMetrics.yawDeg
                    leftEyeMetrics.pitchDeg = rightEyeMetrics.pitchDeg
                }
            }
        }

        if rightEyeMetrics.valid || leftEyeMetrics.valid {
            flags.insert(.eyesValid)
        }

        obs.yawRightDeg = rightEyeMetrics.yawDeg
        obs.pitchRightDeg = rightEyeMetrics.pitchDeg
        obs.yawLeftDeg = leftEyeMetrics.yawDeg
        obs.pitchLeftDeg = leftEyeMetrics.pitchDeg

        let curR = SIMD2<Float>(obs.yawRightDeg, obs.pitchRightDeg)
        let curL = SIMD2<Float>(obs.yawLeftDeg, obs.pitchLeftDeg)
        let jumpR = simd_length(curR - prevGazeRight)
        let jumpL = simd_length(curL - prevGazeLeft)
        prevGazeRight = curR
        prevGazeLeft = curL
        obs.gazeVariance = SIMD2<Float>(
            max(0.15, (jumpR * jumpR) * 0.04),
            max(0.15, (jumpL * jumpL) * 0.04)
        )

        obs.rawEyeClosedRight = rightEyeMetrics.eyeClosed
        obs.rawEyeClosedLeft = leftEyeMetrics.eyeClosed
        obs.blinkProbRight = rightEyeMetrics.blinkProb
        obs.blinkProbLeft = leftEyeMetrics.blinkProb

        var ue = Array(repeating: Float(0), count: UEKey.payloadCount)
        ue[UEKey.eyeWideRight.rawValue] = rightEyeMetrics.eyeWide
        ue[UEKey.eyeWideLeft.rawValue] = leftEyeMetrics.eyeWide
        ue[UEKey.eyeSquintRight.rawValue] = rightEyeMetrics.eyeSquint
        ue[UEKey.eyeSquintLeft.rawValue] = leftEyeMetrics.eyeSquint

        // Per-side normalized eyebrows + BrowRaise -> EyeWide cross-talk decoupling
        solveBrowsNormalized(features: rawFeatures, symmetry: symmetryAssist, into: &ue)
        ue[UEKey.eyeWideRight.rawValue] = max(0, ue[UEKey.eyeWideRight.rawValue] - 0.22 * ue[UEKey.browInnerUpRight.rawValue])
        ue[UEKey.eyeWideLeft.rawValue] = max(0, ue[UEKey.eyeWideLeft.rawValue] - 0.22 * ue[UEKey.browInnerUpLeft.rawValue])

        // Per-side normalized mouth + Resting Overbite/Underbite Cancel + Closed/Teeth Smile +
        // Independent L/R CheekPuff + Calibrated Inner/Outer TongueOut + Live Debug Telemetry!
        var dbg = ExpressionDebugTelemetry()
        dbg.biteCancelEnabled = biteCancelEnabled
        dbg.gazeCalibrated = profile.gazeCalibrated
        dbg.rawPupilDXRight = rightEyeMetrics.rawPupilRelX - profile.pupilRelXRight
        dbg.rawPupilDYRight = rightEyeMetrics.rawPupilRelY - profile.pupilRelYRight
        dbg.rawPupilDXLeft = leftEyeMetrics.rawPupilRelX - profile.pupilRelXLeft
        dbg.rawPupilDYLeft = leftEyeMetrics.rawPupilRelY - profile.pupilRelYLeft
        dbg.calSpanXRight = abs(profile.gazeRightDeltaXRight) + abs(profile.gazeLeftDeltaXRight)
        dbg.calSpanXLeft = abs(profile.gazeRightDeltaXLeft) + abs(profile.gazeLeftDeltaXLeft)
        dbg.calSpanYRight = abs(profile.gazeUpDeltaYRight) + abs(profile.gazeDownDeltaYRight)
        dbg.calSpanYLeft = abs(profile.gazeUpDeltaYLeft) + abs(profile.gazeDownDeltaYLeft)
        dbg.downCrossXRight = profile.gazeDownCrossXRight
        dbg.downCrossXLeft = profile.gazeDownCrossXLeft
        dbg.pitchDriftWarning = abs(livePitchDeg) > 13.0 || abs(pitchDeltaIOD) > 0.14

        solveMouthNormalized(
            features: rawFeatures,
            tongueProbe: tongueProbe,
            cheekShade: cheekShade,
            headPitchNorm: headPitchNorm,
            faceYawRad: vnYawRad,
            gain: mouthGain,
            biteCancelEnabled: biteCancelEnabled,
            symmetry: symmetryAssist,
            into: &ue,
            debug: &dbg
        )
        // Decouple JawOpen -> EyeWide so big yawns/laughs never make the avatar bug-eyed!
        let curJawOpen = ue[UEKey.jawOpen.rawValue]
        ue[UEKey.eyeWideRight.rawValue] = max(0, ue[UEKey.eyeWideRight.rawValue] - 0.28 * curJawOpen)
        ue[UEKey.eyeWideLeft.rawValue] = max(0, ue[UEKey.eyeWideLeft.rawValue] - 0.28 * curJawOpen)

        diagLock.withLock { $0.debug = dbg }

        // Feed Duchenne smile & brow furrow into next frame's EAR decoupling
        prevCheekSquintR = ue[UEKey.cheekSquintRight.rawValue]
        prevCheekSquintL = ue[UEKey.cheekSquintLeft.rawValue]
        prevBrowLowerR = ue[UEKey.browLowererRight.rawValue]
        prevBrowLowerL = ue[UEKey.browLowererLeft.rawValue]

        obs.directUEOverrides = ue
        var basis = Array(repeating: Float(0), count: BasisProjection.basisCount)
        for (idx, keys) in BasisProjection.targets.enumerated() {
            var acc: Float = 0
            for k in keys { acc += ue[k.rawValue] }
            basis[idx] = acc / Float(max(1, keys.count))
        }
        obs.basisWeights = basis
        obs.flags = flags
        return obs
    }

    private struct EyeMetrics {
        var valid: Bool = false
        var yawDeg: Float = 0
        var pitchDeg: Float = 0
        var ear: Float = 0.29
        var openRatio: Float = 1.0
        var rawPupilRelX: Float = 0
        var rawPupilRelY: Float = 0
        var eyeClosed: Float = 0
        var blinkProb: Float = 0
        var eyeWide: Float = 0
        var eyeSquint: Float = 0
    }

    private struct RawFaceFeatures {
        var validMouth: Bool = false
        var validBrows: Bool = false
        var mouthW: Float = 0.76
        var halfRightW: Float = 0.38
        var halfLeftW: Float = 0.38
        var outerH: Float = 0.24
        var innerH: Float = 0.02
        var rightCornerRelY: Float = 0
        var leftCornerRelY: Float = 0
        var upperLipDistFromNose: Float = 0.48
        var lowerLipDistFromNose: Float = 0.72
        var noseMidX: Float = 0
        var mouthCenterOffsetX: Float = 0
        var upperLipBand: Float = 0.10
        var lowerLipBand: Float = 0.12
        var chinToLowerLipIOD: Float = 0.44
        var cheekWidthIOD: Float = 1.62
        var cheekHalfRightIOD: Float = 0.81
        var cheekHalfLeftIOD: Float = 0.81
        var rBrowInnerGap: Float = 0.30
        var rBrowOuterGap: Float = 0.30
        var rBrowMidGap: Float = 0.30
        var lBrowInnerGap: Float = 0.30
        var lBrowOuterGap: Float = 0.30
        var lBrowMidGap: Float = 0.30
        var browInnerDistIOD: Float = 0.34
    }

    private func analyzeEyeIOD(
        contour: [CGPoint],
        pupil: [CGPoint],
        pupilFilter: inout EyePupilMedianPair,
        openEAR: Float,
        closedEAR: Float,
        basePupilRelX: Float,
        basePupilRelY: Float,
        calRightDX: Float,
        calLeftDX: Float,
        calUpDY: Float,
        calDownDY: Float,
        calUpCrossX: Float,
        calDownCrossX: Float,
        calRightCrossY: Float,
        calLeftCrossY: Float,
        downGazeEARFactor: Float,
        gazeCalibrated: Bool,
        headPitchNorm: Float,
        cheekSquint: Float,
        browLowerer: Float,
        eyeGain: Float
    ) -> EyeMetrics {
        guard contour.count >= 4 else { return EyeMetrics() }

        var minX: CGFloat = 10, maxX: CGFloat = -10, minY: CGFloat = 10, maxY: CGFloat = -10
        for p in contour {
            minX = min(minX, p.x); maxX = max(maxX, p.x)
            minY = min(minY, p.y); maxY = max(maxY, p.y)
        }
        let width = max(0.05, Float(maxX - minX))
        let height = max(0.005, Float(maxY - minY))
        let ear = height / width

        var yawDeg: Float = 0
        var pitchDeg: Float = 0
        var rawPupilRelX: Float = 0
        var rawPupilRelY: Float = 0
        if let p = pupil.first {
            let cx = Float(minX + maxX) * 0.5
            let leftCorner = contour.min(by: { $0.x < $1.x })!
            let rightCorner = contour.max(by: { $0.x < $1.x })!
            let cornerMidY = Float(leftCorner.y + rightCorner.y) * 0.5

            rawPupilRelX = pupilFilter.x.filter((Float(p.x) - cx) / (width * 0.42))
            rawPupilRelY = pupilFilter.y.filter((Float(p.y) - cornerMidY) / (width * 0.30))

            let centeredX = rawPupilRelX - basePupilRelX
            let centeredY = rawPupilRelY - basePupilRelY
            let pitchDamp: Float = 1.0 - 0.18 * min(1.0, abs(headPitchNorm))

            // Per-Eye 4-Direction Extreme Calibration Multiplier + Cross-Axis Decoupling:
            // 1. Estimate raw axis fractions using this eye's personal calibrated extremes.
            // 2. Subtract calibrated Up/Down -> X inward convergence drift & L/R -> Y contour tilt drift.
            // 3. Apply a soft ~1.8 deg center eye-contact micro-deadzone and multiply to full +/-32° / +/-28°.
            let defaultXSpan: Float = gazeCalibrated ? 0.55 : 0.85
            let defaultYSpan: Float = gazeCalibrated ? 0.42 : 0.65
            let rDelta: Float = abs(calRightDX) >= 0.08 ? calRightDX : defaultXSpan
            let lDelta: Float = (abs(calLeftDX) >= 0.08 && (calLeftDX * rDelta < 0)) ? calLeftDX : -rDelta
            let uDelta: Float = abs(calUpDY) >= 0.06 ? calUpDY : defaultYSpan
            let dDelta: Float = (abs(calDownDY) >= 0.06 && (calDownDY * uDelta < 0)) ? calDownDY : -uDelta

            let prelimYaw: Float = (centeredX * rDelta >= 0)
                ? min(1.0, abs(centeredX) / max(0.08, abs(rDelta)))
                : -min(1.0, abs(centeredX) / max(0.08, abs(lDelta)))
            let prelimPitch: Float = (centeredY * uDelta >= 0)
                ? min(1.0, abs(centeredY) / max(0.06, abs(uDelta)))
                : -min(1.0, abs(centeredY) / max(0.06, abs(dDelta)))

            let crossX: Float = prelimPitch >= 0
                ? (prelimPitch * max(-0.25, min(0.25, calUpCrossX)))
                : ((-prelimPitch) * max(-0.25, min(0.25, calDownCrossX)))
            let crossY: Float = prelimYaw >= 0
                ? (prelimYaw * max(-0.18, min(0.18, calRightCrossY)))
                : ((-prelimYaw) * max(-0.18, min(0.18, calLeftCrossY)))

            let decoupledX = centeredX - crossX
            let decoupledY = centeredY - crossY

            let rawNormYaw: Float = (decoupledX * rDelta >= 0)
                ? min(1.0, abs(decoupledX) / max(0.08, abs(rDelta)))
                : -min(1.0, abs(decoupledX) / max(0.08, abs(lDelta)))
            let rawNormPitch: Float = (decoupledY * uDelta >= 0)
                ? min(1.0, abs(decoupledY) / max(0.06, abs(uDelta)))
                : -min(1.0, abs(decoupledY) / max(0.06, abs(dDelta)))

            let normYaw = Self.applySoftSignedDeadzone(rawNormYaw, deadzone: 0.055)
            let normPitch = Self.applySoftSignedDeadzone(rawNormPitch, deadzone: 0.055)

            let maxYawTarget: Float = gazeCalibrated ? 32.0 : 28.0
            let maxPitchTarget: Float = gazeCalibrated ? 28.0 : 24.0
            yawDeg = max(-32.0, min(32.0, normYaw * maxYawTarget * eyeGain * pitchDamp))
            pitchDeg = max(-28.0, min(28.0, normPitch * maxPitchTarget * eyeGain))
        }

        // Cross-talk decoupling BEFORE blink/closure detection:
        // Downward gaze (calibrated per eye!), head pitch, Duchenne cheek squint, and brow furrow all narrow open EAR!
        let downLookFactor = clamp01((-pitchDeg - 4.0) / 18.0)
        let headPitchFactor = clamp01(abs(headPitchNorm) * 0.85)
        let smileNarrow = profile.smileEARFactor * cheekSquint
        let browNarrow = 0.12 * browLowerer
        let downFactorClamped = max(0.10, min(0.42, downGazeEARFactor))
        let expectedOpen = max(
            closedEAR + 0.05,
            openEAR * max(0.52, 1.0 - downFactorClamped * downLookFactor - 0.14 * headPitchFactor - smileNarrow - browNarrow)
        )
        let earSpan = max(0.05, expectedOpen - closedEAR)
        let openRatio = clamp01((ear - closedEAR) / earSpan)

        // Half-lidded gaze pitch damping: as lids narrow past 32% closed, damp vertical pitch toward 0°
        // so relaxed/sleepy upper eyelashes never make the avatar stare at the floor!
        let prelimClosed = 1.0 - openRatio
        if prelimClosed > 0.32 {
            let damp = 1.0 - clamp01((prelimClosed - 0.32) / 0.40) * 0.85
            pitchDeg *= damp
        }

        let eyeClosed = Self.shapeResponse(clamp01((0.76 - openRatio) / 0.62), toe: 0.05, gamma: 0.90)
        let blinkProb = clamp01((0.58 - openRatio) / 0.38)
        let eyeWide = clamp01(((ear / max(0.14, openEAR)) - 1.14) / 0.35)
        let eyeSquint = clamp01((0.86 - openRatio) / 0.32) * (1.0 - eyeClosed * 0.85)

        return EyeMetrics(
            valid: true,
            yawDeg: yawDeg,
            pitchDeg: pitchDeg,
            ear: ear,
            openRatio: openRatio,
            rawPupilRelX: rawPupilRelX,
            rawPupilRelY: rawPupilRelY,
            eyeClosed: eyeClosed,
            blinkProb: blinkProb,
            eyeWide: eyeWide,
            eyeSquint: eyeSquint
        )
    }

    private func measureFaceFeatures(
        outer: [CGPoint],
        inner: [CGPoint],
        nose: [CGPoint],
        contour: [CGPoint],
        rBrow: [CGPoint],
        lBrow: [CGPoint],
        rEye: [CGPoint],
        lEye: [CGPoint]
    ) -> RawFaceFeatures {
        var f = RawFaceFeatures()

        if !rBrow.isEmpty, !lBrow.isEmpty, !rEye.isEmpty, !lEye.isEmpty {
            f.validBrows = true
            let rEyeY = Float(Self.centroid(rEye).y)
            let lEyeY = Float(Self.centroid(lEye).y)
            let rSorted = rBrow.sorted { $0.x < $1.x }
            let lSorted = lBrow.sorted { $0.x < $1.x }
            f.rBrowOuterGap = Float(rSorted.first!.y) - rEyeY
            f.rBrowInnerGap = Float(rSorted.last!.y) - rEyeY
            f.rBrowMidGap = Float(rSorted[rSorted.count / 2].y) - rEyeY
            f.lBrowInnerGap = Float(lSorted.first!.y) - lEyeY
            f.lBrowOuterGap = Float(lSorted.last!.y) - lEyeY
            f.lBrowMidGap = Float(lSorted[lSorted.count / 2].y) - lEyeY
            f.browInnerDistIOD = max(0.08, Float(lSorted.first!.x - rSorted.last!.x))
        }

        if outer.count >= 6, inner.count >= 4 {
            f.validMouth = true
            var rightCorner = outer[0]
            var leftCorner = outer[0]
            var oMinY: CGFloat = 10, oMaxY: CGFloat = -10
            for p in outer {
                if p.x < rightCorner.x { rightCorner = p }
                if p.x > leftCorner.x { leftCorner = p }
                oMinY = min(oMinY, p.y)
                oMaxY = max(oMaxY, p.y)
            }
            var iMinY: CGFloat = 10, iMaxY: CGFloat = -10
            for p in inner {
                iMinY = min(iMinY, p.y)
                iMaxY = max(iMaxY, p.y)
            }

            let noseTipY: Float = nose.isEmpty ? -0.48 : Float(nose.min(by: { $0.y < $1.y })!.y)
            let noseMidX: Float = nose.isEmpty ? 0.0 : Float(Self.centroid(nose).x)
            let mouthMidY = Float((oMinY + oMaxY) * 0.5)

            f.mouthW = Float(max(0.05, leftCorner.x - rightCorner.x))
            f.outerH = Float(max(0.02, oMaxY - oMinY))
            f.innerH = Float(max(0.0, iMaxY - iMinY))
            f.halfRightW = max(0.02, noseMidX - Float(rightCorner.x))
            f.halfLeftW = max(0.02, Float(leftCorner.x) - noseMidX)
            f.rightCornerRelY = Float(rightCorner.y) - mouthMidY
            f.leftCornerRelY = Float(leftCorner.y) - mouthMidY
            f.upperLipDistFromNose = max(0.05, noseTipY - Float(oMaxY))
            f.lowerLipDistFromNose = max(0.05, noseTipY - Float(oMinY))
            f.noseMidX = noseMidX
            f.mouthCenterOffsetX = Float((rightCorner.x + leftCorner.x) * 0.5) - noseMidX

            // Bundle B: Visible upper & lower vermilion lip band thickness (distinguishes LipSuck vs LipFunnel)
            f.upperLipBand = max(0.005, Float(oMaxY - iMaxY))
            f.lowerLipBand = max(0.005, Float(iMinY - oMinY))

            // Bundle B: Independent Left/Right lower-cheek (buccal) contour width + chin-to-lower-lip distance!
            if contour.count >= 8 {
                let chinY = Float(contour.min(by: { $0.y < $1.y })!.y)
                f.chinToLowerLipIOD = max(0.10, Float(oMinY) - chinY)
                let bandPts = contour.filter { abs(Float($0.y) - mouthMidY) < 0.38 }
                if bandPts.count >= 2 {
                    let minCX = Float(bandPts.min(by: { $0.x < $1.x })!.x)
                    let maxCX = Float(bandPts.max(by: { $0.x < $1.x })!.x)
                    f.cheekWidthIOD = max(0.4, maxCX - minCX)
                    f.cheekHalfRightIOD = max(0.20, noseMidX - minCX)
                    f.cheekHalfLeftIOD = max(0.20, maxCX - noseMidX)
                }
            }
        }
        return f
    }

    private struct CheekShadeResult {
        var valid: Bool = false
        var ratioRight: Float = 1.0
        var ratioLeft: Float = 1.0
    }

    private func absorbNeutralSample(
        rawEyeLineAngle: Float,
        curNoseTipY: Float,
        rightEye: EyeMetrics,
        leftEye: EyeMetrics,
        features f: RawFaceFeatures,
        cheekShade: CheekShadeResult
    ) {
        let a: Float = profile.neutralSampleCount == 0 ? 1.0 : 0.18
        let om = 1.0 - a
        profile.neutralEyeLineAngleRad = profile.neutralEyeLineAngleRad * om + max(-0.25, min(0.25, rawEyeLineAngle)) * a
        profile.noseTipY = profile.noseTipY * om + curNoseTipY * a
        if rightEye.valid {
            profile.openEARRight = profile.openEARRight * om + rightEye.ear * a
            profile.pupilRelXRight = profile.pupilRelXRight * om + rightEye.rawPupilRelX * a
            profile.pupilRelYRight = profile.pupilRelYRight * om + rightEye.rawPupilRelY * a
        }
        if leftEye.valid {
            profile.openEARLeft = profile.openEARLeft * om + leftEye.ear * a
            profile.pupilRelXLeft = profile.pupilRelXLeft * om + leftEye.rawPupilRelX * a
            profile.pupilRelYLeft = profile.pupilRelYLeft * om + leftEye.rawPupilRelY * a
        }
        if f.validBrows {
            profile.browGapRightIOD = profile.browGapRightIOD * om + f.rBrowMidGap * a
            profile.browGapLeftIOD = profile.browGapLeftIOD * om + f.lBrowMidGap * a
            baseBrowInnerDistIOD = browInnerDistInitialized
                ? (baseBrowInnerDistIOD * om + f.browInnerDistIOD * a)
                : f.browInnerDistIOD
            browInnerDistInitialized = true
        }
        if f.validMouth {
            profile.noseMidX = profile.noseMidX * om + f.noseMidX * a
            profile.mouthWidthIOD = profile.mouthWidthIOD * om + f.mouthW * a
            profile.mouthHalfRightIOD = profile.mouthHalfRightIOD * om + f.halfRightW * a
            profile.mouthHalfLeftIOD = profile.mouthHalfLeftIOD * om + f.halfLeftW * a
            profile.outerHeightIOD = profile.outerHeightIOD * om + f.outerH * a
            profile.innerHeightIOD = profile.innerHeightIOD * om + f.innerH * a
            profile.cornerRightRelY = profile.cornerRightRelY * om + f.rightCornerRelY * a
            profile.cornerLeftRelY = profile.cornerLeftRelY * om + f.leftCornerRelY * a
            profile.upperLipToNoseIOD = profile.upperLipToNoseIOD * om + f.upperLipDistFromNose * a
            profile.lowerLipToNoseIOD = profile.lowerLipToNoseIOD * om + f.lowerLipDistFromNose * a
            profile.chinToLowerLipIOD = profile.chinToLowerLipIOD * om + f.chinToLowerLipIOD * a
            profile.mouthCenterOffsetX = profile.mouthCenterOffsetX * om + f.mouthCenterOffsetX * a
            profile.cheekWidthIOD = profile.cheekWidthIOD * om + f.cheekWidthIOD * a
            profile.cheekHalfRightIOD = profile.cheekHalfRightIOD * om + f.cheekHalfRightIOD * a
            profile.cheekHalfLeftIOD = profile.cheekHalfLeftIOD * om + f.cheekHalfLeftIOD * a
            profile.upperLipBandIOD = profile.upperLipBandIOD * om + f.upperLipBand * a
            profile.lowerLipBandIOD = profile.lowerLipBandIOD * om + f.lowerLipBand * a
            let bandSum = max(0.04, profile.upperLipBandIOD + profile.lowerLipBandIOD)
            profile.restingBiteAsym = max(-0.85, min(0.85, (profile.upperLipBandIOD - profile.lowerLipBandIOD) / bandSum))
        }
        if cheekShade.valid {
            profile.cheekShadeBaseRight = profile.cheekShadeBaseRight * om + cheekShade.ratioRight * a
            profile.cheekShadeBaseLeft = profile.cheekShadeBaseLeft * om + cheekShade.ratioLeft * a
        }
        profile.neutralSampleCount += 1
    }

    private func absorbWizardSample(
        step: CalibrationStep,
        rawEyeLineAngle: Float,
        curNoseTipY: Float,
        rightEye: EyeMetrics,
        leftEye: EyeMetrics,
        features f: RawFaceFeatures,
        tonguePinkRatio: Float,
        cheekShade: CheekShadeResult
    ) {
        let remaining = configLock.withLock { cfg -> Int in
            guard cfg.activeCalibrationStep == step, cfg.calibrationSamplesRemaining > 0 else { return -1 }
            cfg.calibrationSamplesRemaining -= 1
            let rem = cfg.calibrationSamplesRemaining
            if rem == 0 {
                cfg.activeCalibrationStep = nil
            }
            return rem
        }
        guard remaining >= 0 else { return }
        let captured = max(1, 18 - remaining)
        diagLock.withLock { $0.calibrationSamplesCaptured = captured }

        let isFirst = (remaining == 17)
        let a: Float = isFirst ? 1.0 : 0.22
        let om = 1.0 - a

        switch step {
        case .neutral:
            if isFirst { profile.neutralSampleCount = 0 }
            absorbNeutralSample(
                rawEyeLineAngle: rawEyeLineAngle,
                curNoseTipY: curNoseTipY,
                rightEye: rightEye,
                leftEye: leftEye,
                features: f,
                cheekShade: cheekShade
            )
        case .lookRight:
            if rightEye.valid {
                let dx = rightEye.rawPupilRelX - profile.pupilRelXRight
                let cy = max(-0.18, min(0.18, rightEye.rawPupilRelY - profile.pupilRelYRight))
                if abs(dx) >= 0.08 {
                    profile.gazeRightDeltaXRight = isFirst ? dx : (profile.gazeRightDeltaXRight * om + dx * a)
                }
                profile.gazeRightCrossYRight = isFirst ? cy : (profile.gazeRightCrossYRight * om + cy * a)
            }
            if leftEye.valid {
                let dx = leftEye.rawPupilRelX - profile.pupilRelXLeft
                let cy = max(-0.18, min(0.18, leftEye.rawPupilRelY - profile.pupilRelYLeft))
                if abs(dx) >= 0.08 {
                    profile.gazeRightDeltaXLeft = isFirst ? dx : (profile.gazeRightDeltaXLeft * om + dx * a)
                }
                profile.gazeRightCrossYLeft = isFirst ? cy : (profile.gazeRightCrossYLeft * om + cy * a)
            }
            profile.gazeCalibrated = true
        case .lookLeft:
            if rightEye.valid {
                let dx = rightEye.rawPupilRelX - profile.pupilRelXRight
                let cy = max(-0.18, min(0.18, rightEye.rawPupilRelY - profile.pupilRelYRight))
                if abs(dx) >= 0.08 {
                    profile.gazeLeftDeltaXRight = isFirst ? dx : (profile.gazeLeftDeltaXRight * om + dx * a)
                }
                profile.gazeLeftCrossYRight = isFirst ? cy : (profile.gazeLeftCrossYRight * om + cy * a)
            }
            if leftEye.valid {
                let dx = leftEye.rawPupilRelX - profile.pupilRelXLeft
                let cy = max(-0.18, min(0.18, leftEye.rawPupilRelY - profile.pupilRelYLeft))
                if abs(dx) >= 0.08 {
                    profile.gazeLeftDeltaXLeft = isFirst ? dx : (profile.gazeLeftDeltaXLeft * om + dx * a)
                }
                profile.gazeLeftCrossYLeft = isFirst ? cy : (profile.gazeLeftCrossYLeft * om + cy * a)
            }
            profile.gazeCalibrated = true
        case .lookUp:
            if rightEye.valid {
                let dy = rightEye.rawPupilRelY - profile.pupilRelYRight
                let cx = max(-0.25, min(0.25, rightEye.rawPupilRelX - profile.pupilRelXRight))
                if abs(dy) >= 0.05 {
                    profile.gazeUpDeltaYRight = isFirst ? dy : (profile.gazeUpDeltaYRight * om + dy * a)
                }
                profile.gazeUpCrossXRight = isFirst ? cx : (profile.gazeUpCrossXRight * om + cx * a)
            }
            if leftEye.valid {
                let dy = leftEye.rawPupilRelY - profile.pupilRelYLeft
                let cx = max(-0.25, min(0.25, leftEye.rawPupilRelX - profile.pupilRelXLeft))
                if abs(dy) >= 0.05 {
                    profile.gazeUpDeltaYLeft = isFirst ? dy : (profile.gazeUpDeltaYLeft * om + dy * a)
                }
                profile.gazeUpCrossXLeft = isFirst ? cx : (profile.gazeUpCrossXLeft * om + cx * a)
            }
            profile.gazeCalibrated = true
        case .lookDown:
            if rightEye.valid {
                let dy = rightEye.rawPupilRelY - profile.pupilRelYRight
                let cx = max(-0.25, min(0.25, rightEye.rawPupilRelX - profile.pupilRelXRight))
                if abs(dy) >= 0.05 {
                    profile.gazeDownDeltaYRight = isFirst ? dy : (profile.gazeDownDeltaYRight * om + dy * a)
                }
                profile.gazeDownCrossXRight = isFirst ? cx : (profile.gazeDownCrossXRight * om + cx * a)
                let downNarrowR = max(0.10, min(0.42, 1.0 - (rightEye.ear / max(0.14, profile.openEARRight))))
                profile.downGazeEARFactorRight = isFirst ? downNarrowR : (profile.downGazeEARFactorRight * om + downNarrowR * a)
            }
            if leftEye.valid {
                let dy = leftEye.rawPupilRelY - profile.pupilRelYLeft
                let cx = max(-0.25, min(0.25, leftEye.rawPupilRelX - profile.pupilRelXLeft))
                if abs(dy) >= 0.05 {
                    profile.gazeDownDeltaYLeft = isFirst ? dy : (profile.gazeDownDeltaYLeft * om + dy * a)
                }
                profile.gazeDownCrossXLeft = isFirst ? cx : (profile.gazeDownCrossXLeft * om + cx * a)
                let downNarrowL = max(0.10, min(0.42, 1.0 - (leftEye.ear / max(0.14, profile.openEARLeft))))
                profile.downGazeEARFactorLeft = isFirst ? downNarrowL : (profile.downGazeEARFactorLeft * om + downNarrowL * a)
            }
            profile.gazeCalibrated = true
        case .eyesClosed:
            if rightEye.valid {
                let target = min(profile.openEARRight - 0.06, rightEye.ear)
                profile.closedEARRight = isFirst ? target : (profile.closedEARRight * om + target * a)
            }
            if leftEye.valid {
                let target = min(profile.openEARLeft - 0.06, leftEye.ear)
                profile.closedEARLeft = isFirst ? target : (profile.closedEARLeft * om + target * a)
            }
        case .winkRight:
            // Record the exact lowest openRatio the LEFT eye reaches while closing RIGHT eye
            if leftEye.valid {
                let rL = max(0.28, min(0.95, leftEye.openRatio))
                profile.winkOpenFloorLeft = isFirst ? rL : min(profile.winkOpenFloorLeft, rL)
            }
        case .winkLeft:
            // Record the exact lowest openRatio the RIGHT eye reaches while closing LEFT eye
            if rightEye.valid {
                let rR = max(0.28, min(0.95, rightEye.openRatio))
                profile.winkOpenFloorRight = isFirst ? rR : min(profile.winkOpenFloorRight, rR)
            }
        case .closedSmile:
            if f.validMouth {
                let rRaw = max(0.06, ((f.halfRightW - profile.mouthHalfRightIOD) / max(0.08, profile.mouthHalfRightIOD)) + max(0, f.rightCornerRelY - profile.cornerRightRelY) * 2.2)
                let lRaw = max(0.06, ((f.halfLeftW - profile.mouthHalfLeftIOD) / max(0.08, profile.mouthHalfLeftIOD)) + max(0, f.leftCornerRelY - profile.cornerLeftRelY) * 2.2)
                profile.smilePeakRight = isFirst ? rRaw : max(profile.smilePeakRight * 0.92, rRaw)
                profile.smilePeakLeft = isFirst ? lRaw : max(profile.smilePeakLeft * 0.92, lRaw)
            }
        case .teethSmile:
            if f.validMouth {
                let rRaw = max(0.06, ((f.halfRightW - profile.mouthHalfRightIOD) / max(0.08, profile.mouthHalfRightIOD)) + max(0, f.rightCornerRelY - profile.cornerRightRelY) * 2.2)
                let lRaw = max(0.06, ((f.halfLeftW - profile.mouthHalfLeftIOD) / max(0.08, profile.mouthHalfLeftIOD)) + max(0, f.leftCornerRelY - profile.cornerLeftRelY) * 2.2)
                profile.smilePeakRight = max(profile.smilePeakRight, rRaw)
                profile.smilePeakLeft = max(profile.smilePeakLeft, lRaw)

                let tInner = max(0.04, f.innerH - profile.innerHeightIOD)
                let uLift = max(0.025, profile.upperLipToNoseIOD - f.upperLipDistFromNose)
                let lDrop = max(0.04, f.lowerLipDistFromNose - profile.lowerLipToNoseIOD)
                profile.teethSmileInnerH = isFirst ? tInner : (profile.teethSmileInnerH * om + tInner * a)
                profile.teethUpperLipLiftPeak = isFirst ? uLift : max(profile.teethUpperLipLiftPeak * 0.92, uLift)
                profile.teethLowerLipDropPeak = isFirst ? lDrop : max(profile.teethLowerLipDropPeak * 0.92, lDrop)
            }
            if rightEye.valid && leftEye.valid {
                let avgNarrow = max(0.10, min(0.45, 1.0 - 0.5 * (rightEye.ear / max(0.14, profile.openEARRight) + leftEye.ear / max(0.14, profile.openEARLeft))))
                profile.smileEARFactor = isFirst ? avgNarrow : (profile.smileEARFactor * om + avgNarrow * a)
            }
        case .jawAndBrows:
            if f.validMouth {
                let jawPeak = max(0.14, f.innerH - profile.innerHeightIOD)
                profile.jawOpenPeakIOD = isFirst ? jawPeak : max(profile.jawOpenPeakIOD * 0.92, jawPeak)
            }
            // Calibrate open-mouth pink baseline with TONGUE IN so TongueOut triggers cleanly above this floor!
            profile.openMouthPinkFloor = isFirst ? tonguePinkRatio : (profile.openMouthPinkFloor * om + tonguePinkRatio * a)
            if f.validBrows {
                let rUp = max(0.04, max(f.rBrowInnerGap, f.rBrowOuterGap) - profile.browGapRightIOD)
                let lUp = max(0.04, max(f.lBrowInnerGap, f.lBrowOuterGap) - profile.browGapLeftIOD)
                profile.browUpPeakRight = isFirst ? rUp : max(profile.browUpPeakRight * 0.92, rUp)
                profile.browUpPeakLeft = isFirst ? lUp : max(profile.browUpPeakLeft * 0.92, lUp)
            }
        case .tongueOut:
            let peakPink = max(profile.openMouthPinkFloor + 0.08, tonguePinkRatio)
            profile.tongueOutPinkPeak = isFirst ? peakPink : max(profile.tongueOutPinkPeak * 0.92, peakPink)
        case .pucker:
            if f.validMouth {
                let narrow = max(0.10, (profile.mouthWidthIOD - f.mouthW) / max(0.15, profile.mouthWidthIOD))
                profile.puckerNarrowPeak = isFirst ? narrow : max(profile.puckerNarrowPeak * 0.92, narrow)
            }
        case .cheekPuff:
            if f.validMouth {
                let expR = max(0.0, (f.cheekHalfRightIOD - profile.cheekHalfRightIOD) / max(0.30, profile.cheekHalfRightIOD))
                let expL = max(0.0, (f.cheekHalfLeftIOD - profile.cheekHalfLeftIOD) / max(0.30, profile.cheekHalfLeftIOD))
                let shR = cheekShade.valid ? max(0.0, cheekShade.ratioRight - profile.cheekShadeBaseRight) : 0.0
                let shL = cheekShade.valid ? max(0.0, cheekShade.ratioLeft - profile.cheekShadeBaseLeft) : 0.0
                let sigR = max(0.032, expR + shR * 0.35)
                let sigL = max(0.032, expL + shL * 0.35)
                profile.cheekPuffPeakRight = isFirst ? sigR : max(profile.cheekPuffPeakRight * 0.92, sigR)
                profile.cheekPuffPeakLeft = isFirst ? sigL : max(profile.cheekPuffPeakLeft * 0.92, sigL)
            }
        }

        if remaining == 0 {
            profile.isCustomCalibrated = true
            profile.save()
            let calGaze = profile.gazeCalibrated
            diagLock.withLock {
                $0.isCustomCalibrated = true
                $0.gazeCalibrated = calGaze
            }
            onCalibrationStepCompleted?(step)
        }
    }

    private func solveBrowsNormalized(
        features f: RawFaceFeatures,
        symmetry: SymmetryAssistLevel,
        into ue: inout [Float]
    ) {
        guard f.validBrows else { return }
        let rPeak = max(0.045, profile.browUpPeakRight)
        let lPeak = max(0.045, profile.browUpPeakLeft)

        let rawInnerR = Self.shapeResponse(clamp01((f.rBrowInnerGap - profile.browGapRightIOD - 0.012) / rPeak))
        let rawInnerL = Self.shapeResponse(clamp01((f.lBrowInnerGap - profile.browGapLeftIOD - 0.012) / lPeak))
        let rawOuterR = Self.shapeResponse(clamp01((f.rBrowOuterGap - profile.browGapRightIOD - 0.012) / rPeak))
        let rawOuterL = Self.shapeResponse(clamp01((f.lBrowOuterGap - profile.browGapLeftIOD - 0.012) / lPeak))
        let rawLowerR = Self.shapeResponse(clamp01((profile.browGapRightIOD - f.rBrowMidGap - 0.012) / 0.085))
        let rawLowerL = Self.shapeResponse(clamp01((profile.browGapLeftIOD - f.lBrowMidGap - 0.012) / 0.085))

        let (innerR, innerL) = Self.applySmartSymmetry(rawInnerR, rawInnerL, maxBlend: symmetry.blendWeight)
        let (outerR, outerL) = Self.applySmartSymmetry(rawOuterR, rawOuterL, maxBlend: symmetry.blendWeight)
        let (lowerR, lowerL) = Self.applySmartSymmetry(rawLowerR, rawLowerL, maxBlend: symmetry.blendWeight)

        // BrowPinch (feeds FT/v2/BrowExpressionL/R): inner brows pulling horizontally together!
        if !browInnerDistInitialized {
            baseBrowInnerDistIOD = f.browInnerDistIOD
            browInnerDistInitialized = true
        }
        let pinchFrac = max(0.0, (baseBrowInnerDistIOD - f.browInnerDistIOD) / max(0.14, baseBrowInnerDistIOD) - 0.055)
        let browPinchBase = Self.shapeResponse(clamp01(pinchFrac * 5.2))
        let browPinchR = clamp01(max(browPinchBase, lowerR * 0.45))
        let browPinchL = clamp01(max(browPinchBase, lowerL * 0.45))

        ue[UEKey.browPinchRight.rawValue] = browPinchR
        ue[UEKey.browPinchLeft.rawValue] = browPinchL
        ue[UEKey.browInnerUpRight.rawValue] = innerR
        ue[UEKey.browInnerUpLeft.rawValue] = innerL
        ue[UEKey.browOuterUpRight.rawValue] = outerR
        ue[UEKey.browOuterUpLeft.rawValue] = outerL
        ue[UEKey.browLowererRight.rawValue] = lowerR
        ue[UEKey.browLowererLeft.rawValue] = lowerL
    }

    private struct TongueProbeResult {
        var pinkRatio: Float = 0
        var innerPinkRatio: Float = 0
        var outerPinkRatio: Float = 0
        var meanR: Int = 0
        var meanG: Int = 0
        var meanB: Int = 0
        var meanRedness: Int = 0
        var meanU: Float = 0
        var meanV: Float = 0
    }

    private func solveMouthNormalized(
        features f: RawFaceFeatures,
        tongueProbe: TongueProbeResult,
        cheekShade: CheekShadeResult,
        headPitchNorm: Float,
        faceYawRad: Float,
        gain: Float,
        biteCancelEnabled: Bool,
        symmetry: SymmetryAssistLevel,
        into ue: inout [Float],
        debug dbg: inout ExpressionDebugTelemetry
    ) {
        guard f.validMouth else { return }
        let b = profile

        // Resting Anatomical Overbite / Underbite Cancellation:
        // - Overbite (`restingBiteAsym > 0`): tucked/thin lower lip, slightly parted inner lip resting gap.
        // - Underbite (`restingBiteAsym < 0`): tucked/thin upper lip, tighter upper lip compression.
        // All resting bite offsets are canceled cleanly back to 0.00 neutral!
        let biteAsym: Float = biteCancelEnabled ? b.restingBiteAsym : 0.0
        let biteMag: Float = min(0.65, abs(biteAsym))
        let overbiteGuard: Float = max(0.0, biteAsym) * 0.36
        let underbiteGuard: Float = max(0.0, -biteAsym) * 0.36

        // 1. JawOpen normalized against personal calibrated jawOpenPeakIOD + resting inner-gap cancellation
        let restingInnerMargin: Float = biteCancelEnabled ? max(0.016, b.innerHeightIOD * 0.35 + 0.012) : 0.012
        let innerDelta = max(0.0, f.innerH - max(0.022, b.innerHeightIOD + restingInnerMargin))
        let outerStretch = max(0.0, f.outerH - b.outerHeightIOD - (0.025 + 0.010 * biteMag))
        let jawPeak = max(0.16, b.jawOpenPeakIOD)
        let rawJawOpen = Self.shapeResponse(
            clamp01(((innerDelta / jawPeak) * 0.85 + (outerStretch / (jawPeak * 1.25)) * 0.30) * gain)
        )

        // 2. Head-Yaw 2D Perspective Compensation (geometry-exact via noseMidX shift in unrolled IOD space!)
        // When head turns toward +X, noseMidX shifts +X -> cancels fake JawLeft/Right & fake near-side smirk!
        let noseShiftX = max(-0.22, min(0.22, f.noseMidX - b.noseMidX))
        let jawShiftX = (f.mouthCenterOffsetX - b.mouthCenterOffsetX) + noseShiftX * 0.65
        let jawLeft = Self.shapeResponse(clamp01(((jawShiftX - 0.028) / 0.13) * gain))
        let jawRight = Self.shapeResponse(clamp01(((-jawShiftX - 0.028) / 0.13) * gain))

        // 3. Jaw-Coupled + Head-Yaw Compensated Neutral Curve
        let expectedMouthW = b.mouthWidthIOD * (1.0 - 0.14 * rawJawOpen)
        let expectedHalfR = max(0.12, b.mouthHalfRightIOD * (1.0 - 0.14 * rawJawOpen) + noseShiftX * 0.52)
        let expectedHalfL = max(0.12, b.mouthHalfLeftIOD * (1.0 - 0.14 * rawJawOpen) - noseShiftX * 0.52)
        let expectedCornerDrop = 0.028 * rawJawOpen

        // 4. Per-Side Normalized Smile (Closed-Lip Smile vs Smile With Teeth!)
        let pitchAbs = abs(headPitchNorm)
        let pitchSmileDeadband: Float = 0.024 * pitchAbs
        let pitchLiftDeadband: Float = 0.025 * pitchAbs
        let pitchAtten: Float = 1.0 - 0.35 * min(1.0, pitchAbs)

        let rightWidthGain = max(0.0, (f.halfRightW - expectedHalfR) / max(0.08, expectedHalfR) - pitchSmileDeadband)
        let leftWidthGain = max(0.0, (f.halfLeftW - expectedHalfL) / max(0.08, expectedHalfL) - pitchSmileDeadband)
        let rightLift = max(0.0, f.rightCornerRelY - (b.cornerRightRelY - expectedCornerDrop) - 0.012 - pitchLiftDeadband)
        let leftLift = max(0.0, f.leftCornerRelY - (b.cornerLeftRelY - expectedCornerDrop) - 0.012 - pitchLiftDeadband)

        let rawSmileMetricR = rightWidthGain + rightLift * 2.2
        let rawSmileMetricL = leftWidthGain + leftLift * 2.2
        let normSmileR = Self.shapeResponse(clamp01((rawSmileMetricR / max(0.14, b.smilePeakRight)) * gain * pitchAtten))
        let normSmileL = Self.shapeResponse(clamp01((rawSmileMetricL / max(0.14, b.smilePeakLeft)) * gain * pitchAtten))
        let (smileR, smileL) = Self.applySmartSymmetry(normSmileR, normSmileL, maxBlend: symmetry.blendWeight)

        // Distinguish Closed-Lip Smile (innerDelta near 0) from Smile With Teeth (lips part cleanly)!
        let teethOpenGate = clamp01((innerDelta - 0.014) / max(0.035, b.teethSmileInnerH))
        let closedSmileGate = 1.0 - teethOpenGate

        // 5. Frown (decoupled from JawOpen + resting bite deadband)
        let frownGate: Float = rawJawOpen > 0.45 ? max(0.0, 1.0 - (rawJawOpen - 0.45) * 2.5) : 1.0
        let frownDeadband: Float = 0.015 + 0.010 * biteMag
        let rightDrop = max(0.0, (b.cornerRightRelY - expectedCornerDrop) - f.rightCornerRelY - frownDeadband)
        let leftDrop = max(0.0, (b.cornerLeftRelY - expectedCornerDrop) - f.leftCornerRelY - frownDeadband)
        let rawFrownR = Self.shapeResponse(clamp01((rightDrop * 9.5) * gain * frownGate * (1.0 - smileR * 0.85)))
        let rawFrownL = Self.shapeResponse(clamp01((leftDrop * 9.5) * gain * frownGate * (1.0 - smileL * 0.85)))
        let (frownR, frownL) = Self.applySmartSymmetry(rawFrownR, rawFrownL, maxBlend: symmetry.blendWeight)

        // 6. LipPucker & LipFunnel + JawOpen-Funnel Blending (keeps "O" visemes round, never double-gaping!)
        let widthNarrow = max(0.0, (expectedMouthW - f.mouthW) / max(0.15, expectedMouthW))
        let puckerPeak = max(0.12, b.puckerNarrowPeak)
        let aspectRatio = f.outerH / max(0.10, f.mouthW)
        let baseAspect = b.outerHeightIOD / max(0.10, b.mouthWidthIOD)
        let aspectGain = max(0.0, aspectRatio - baseAspect - 0.06)

        let pucker = Self.shapeResponse(
            clamp01(((widthNarrow / puckerPeak) * 0.85 + aspectGain * 0.65) * gain * max(0.0, 1.0 - rawJawOpen * 1.15))
        )
        let funnel = Self.shapeResponse(
            clamp01(((widthNarrow / puckerPeak) * 0.60 + aspectGain * 1.25) * gain * clamp01((rawJawOpen - 0.10) * 3.0))
        )
        let jawOpen = rawJawOpen * (1.0 - 0.25 * funnel)

        // 7. Bite-Safe LipSuck: scale-safe denominator + absolute thinning floor + overbite/underbite lip guard
        let upperAbsThin = max(0.0, b.upperLipBandIOD - f.upperLipBand - (biteCancelEnabled ? 0.013 : 0.005))
        let lowerAbsThin = max(0.0, b.lowerLipBandIOD - f.lowerLipBand - (biteCancelEnabled ? 0.013 : 0.005))
        let upperRelThin = max(0.0, upperAbsThin / max(0.065, b.upperLipBandIOD) - (0.18 + underbiteGuard))
        let lowerRelThin = max(0.0, lowerAbsThin / max(0.065, b.lowerLipBandIOD) - (0.18 + overbiteGuard))
        let lipSuckGate = max(0.0, 1.0 - jawOpen * 1.6) * (1.0 - funnel)
        let lipSuckUpper = Self.shapeResponse(clamp01(upperRelThin * 2.6 * gain * lipSuckGate))
        let lipSuckLower = Self.shapeResponse(clamp01(lowerRelThin * 2.6 * gain * lipSuckGate))

        // 8. Bite-Safe MouthPress & MouthClosed
        let pressDeadband: Float = 0.018 + 0.022 * biteMag
        let lipCompress = max(0.0, (b.outerHeightIOD - f.outerH - pressDeadband) / max(0.11, b.outerHeightIOD))
        let mouthPress = Self.shapeResponse(clamp01((lipCompress * 3.6) * gain * (1.0 - jawOpen * 2.0)))
        let closedSmileSeal = max(smileR, smileL) * closedSmileGate * 0.35
        let mouthClosed = clamp01(max(mouthPress * 0.85, max(lipSuckUpper, lipSuckLower) * 0.45, closedSmileSeal))

        // 9. Calibrated Independent Left & Right CheekPuff (buccal contour width + buccal shading highlight + yaw guard!)
        let rawExpandR = (f.cheekHalfRightIOD - b.cheekHalfRightIOD) / max(0.30, b.cheekHalfRightIOD)
        let rawExpandL = (f.cheekHalfLeftIOD - b.cheekHalfLeftIOD) / max(0.30, b.cheekHalfLeftIOD)
        let shadeDeltaR = cheekShade.valid ? max(0.0, cheekShade.ratioRight - b.cheekShadeBaseRight) : 0.0
        let shadeDeltaL = cheekShade.valid ? max(0.0, cheekShade.ratioLeft - b.cheekShadeBaseLeft) : 0.0
        let bilateralMin = max(0.0, min(rawExpandR, rawExpandL))
        let yawGuard = max(abs(faceYawRad) * 0.16, abs(noseShiftX) * 0.45)
        let cleanExpandR = max(bilateralMin, max(0.0, rawExpandR - yawGuard))
        let cleanExpandL = max(bilateralMin, max(0.0, rawExpandL - yawGuard))
        let cheekSignalR = max(0.0, cleanExpandR - 0.015) + max(0.0, shadeDeltaR - 0.025) * 0.35
        let cheekSignalL = max(0.0, cleanExpandL - 0.015) + max(0.0, shadeDeltaL - 0.025) * 0.35
        let cheekGate = max(0.0, 1.0 - jawOpen * 2.0) * max(0.0, 1.0 - max(smileR, smileL) * 0.80)
        let rawCheekPuffR = Self.shapeResponse(clamp01((cheekSignalR / max(0.04, b.cheekPuffPeakRight)) * gain * cheekGate))
        let rawCheekPuffL = Self.shapeResponse(clamp01((cheekSignalL / max(0.04, b.cheekPuffPeakLeft)) * gain * cheekGate))
        let (cheekPuffR, cheekPuffL) = Self.applySmartSymmetry(rawCheekPuffR, rawCheekPuffL, maxBlend: symmetry.blendWeight)

        // 9b. Independent CheekSuck (inward buccal pull + shading darkening -> negative half of FT/v2/CheekPuffSuckL/R)
        let rawInwardR = max(0.0, -rawExpandR - yawGuard - 0.024)
        let rawInwardL = max(0.0, -rawExpandL - yawGuard - 0.024)
        let shadeDarkR = cheekShade.valid ? max(0.0, b.cheekShadeBaseRight - cheekShade.ratioRight - 0.025) : 0.0
        let shadeDarkL = cheekShade.valid ? max(0.0, b.cheekShadeBaseLeft - cheekShade.ratioLeft - 0.025) : 0.0
        let suckGate = cheekGate * max(0.0, 1.0 - max(cheekPuffR, cheekPuffL) * 2.0)
        let rawSuckR = Self.shapeResponse(clamp01(((rawInwardR + shadeDarkR * 0.25) / 0.065) * gain * suckGate))
        let rawSuckL = Self.shapeResponse(clamp01(((rawInwardL + shadeDarkL * 0.25) / 0.065) * gain * suckGate))
        let (cheekSuckR, cheekSuckL) = Self.applySmartSymmetry(rawSuckR, rawSuckL, maxBlend: symmetry.blendWeight)

        // 9c. MouthRaiserLower / MouthRaiserUpper (closed-mouth chin/lip pout), NoseSneer & MouthTightener!
        let closedMouthGate = max(0.0, 1.0 - jawOpen * 3.0) * (1.0 - max(smileR, smileL) * 0.7)
        let lowerRaiseDelta = max(0.0, b.lowerLipToNoseIOD - f.lowerLipDistFromNose - (0.022 + 0.014 * biteMag))
        let upperRaiseDelta = max(0.0, b.upperLipToNoseIOD - f.upperLipDistFromNose - (0.018 + 0.012 * biteMag))
        let mouthRaiserLower = Self.shapeResponse(clamp01((lowerRaiseDelta / 0.075) * gain * closedMouthGate))
        let mouthRaiserUpper = Self.shapeResponse(clamp01((upperRaiseDelta / 0.065) * gain * closedMouthGate))

        let sneerGate = max(0.0, 1.0 - max(smileR, smileL) * 0.85) * max(0.0, 1.0 - jawOpen * 1.4)
        let browScrunchR = max(ue[UEKey.browLowererRight.rawValue], ue[UEKey.browPinchRight.rawValue])
        let browScrunchL = max(ue[UEKey.browLowererLeft.rawValue], ue[UEKey.browPinchLeft.rawValue])
        let rawSneerR = Self.shapeResponse(clamp01(((upperRaiseDelta / 0.055) * (0.45 + 0.75 * browScrunchR)) * gain * sneerGate))
        let rawSneerL = Self.shapeResponse(clamp01(((upperRaiseDelta / 0.055) * (0.45 + 0.75 * browScrunchL)) * gain * sneerGate))
        let (noseSneerR, noseSneerL) = Self.applySmartSymmetry(rawSneerR, rawSneerL, maxBlend: symmetry.blendWeight)

        let mouthTightenerR = clamp01(mouthPress * 0.72 * (1.0 - smileR * 0.65))
        let mouthTightenerL = clamp01(mouthPress * 0.72 * (1.0 - smileL * 0.65))

        // 10. Upper lip raise & lower lip drop — gated cleanly for teeth reveal vs closed smile!
        let upperLiftNorm = clamp01(((b.upperLipToNoseIOD - f.upperLipDistFromNose - (0.010 + 0.010 * underbiteGuard)) / max(0.03, b.teethUpperLipLiftPeak)) * gain)
        let lowerDropNorm = clamp01(((f.lowerLipDistFromNose - b.lowerLipToNoseIOD - (0.018 + 0.010 * overbiteGuard)) / max(0.06, b.teethLowerLipDropPeak)) * gain)
        let upperUpR = Self.shapeResponse(clamp01((upperLiftNorm + smileR * 0.55) * teethOpenGate))
        let upperUpL = Self.shapeResponse(clamp01((upperLiftNorm + smileL * 0.55) * teethOpenGate))
        let lowerDownR = Self.shapeResponse(clamp01((lowerDropNorm * 0.85 + smileR * 0.35 + jawOpen * 0.25) * clamp01(teethOpenGate + jawOpen)))
        let lowerDownL = Self.shapeResponse(clamp01((lowerDropNorm * 0.85 + smileL * 0.35 + jawOpen * 0.25) * clamp01(teethOpenGate + jawOpen)))

        let rawStretchR = Self.shapeResponse(clamp01(((rightWidthGain * 2.4) * clamp01(jawOpen * 1.6 + teethOpenGate * 0.65)) * gain))
        let rawStretchL = Self.shapeResponse(clamp01(((leftWidthGain * 2.4) * clamp01(jawOpen * 1.6 + teethOpenGate * 0.65)) * gain))
        let (stretchR, stretchL) = Self.applySmartSymmetry(rawStretchR, rawStretchL, maxBlend: symmetry.blendWeight)

        // 11. Calibrated Persona TongueOut + Cardinal Deflection (supports small bleps too!)
        var tongueOut: Float = 0
        var tongueLeft: Float = 0
        var tongueRight: Float = 0
        var tongueUp: Float = 0
        var tongueDown: Float = 0
        let tongueGateOpen = (innerDelta > 0.012 || jawOpen > 0.06 || outerStretch > 0.020)
        let pinkFloor = max(0.05, b.openMouthPinkFloor + 0.035)
        let pinkSpan = max(0.08, b.tongueOutPinkPeak - pinkFloor)
        if tongueGateOpen {
            let rawTongue = clamp01((tongueProbe.pinkRatio - pinkFloor) / pinkSpan)
            tongueOut = Self.shapeResponse(rawTongue, toe: 0.065, gamma: 1.12)
            if tongueOut > 0.12 {
                tongueRight = clamp01(-tongueProbe.meanU * 1.5) * tongueOut
                tongueLeft = clamp01(tongueProbe.meanU * 1.5) * tongueOut
                tongueUp = clamp01(tongueProbe.meanV * 1.5) * tongueOut
                tongueDown = clamp01(-tongueProbe.meanV * 1.5) * tongueOut
            }
        }

        // Populate live Tongue / Cheek / Bite debug telemetry
        dbg.tonguePinkRatio = tongueProbe.pinkRatio
        dbg.tongueInnerPink = tongueProbe.innerPinkRatio
        dbg.tongueOuterPink = tongueProbe.outerPinkRatio
        dbg.tongueMeanR = tongueProbe.meanR
        dbg.tongueMeanG = tongueProbe.meanG
        dbg.tongueMeanB = tongueProbe.meanB
        dbg.tongueMeanRedness = tongueProbe.meanRedness
        dbg.tongueFloor = pinkFloor
        dbg.tonguePeak = b.tongueOutPinkPeak
        dbg.tongueGateOpen = tongueGateOpen
        dbg.tongueOut = tongueOut
        dbg.tongueU = tongueProbe.meanU
        dbg.tongueV = tongueProbe.meanV

        dbg.cheekHalfR = f.cheekHalfRightIOD
        dbg.cheekBaseR = b.cheekHalfRightIOD
        dbg.cheekExpandRPct = rawExpandR * 100.0
        dbg.cheekHalfL = f.cheekHalfLeftIOD
        dbg.cheekBaseL = b.cheekHalfLeftIOD
        dbg.cheekExpandLPct = rawExpandL * 100.0
        dbg.cheekShadeDeltaR = shadeDeltaR
        dbg.cheekShadeDeltaL = shadeDeltaL
        dbg.cheekGate = cheekGate
        dbg.cheekPuffR = cheekPuffR
        dbg.cheekPuffL = cheekPuffL
        dbg.cheekSuckR = cheekSuckR
        dbg.cheekSuckL = cheekSuckL

        dbg.restingBiteAsym = b.restingBiteAsym
        dbg.upperLipBand = f.upperLipBand
        dbg.upperLipBase = b.upperLipBandIOD
        dbg.lowerLipBand = f.lowerLipBand
        dbg.lowerLipBase = b.lowerLipBandIOD
        dbg.innerGap = f.innerH
        dbg.innerGapBase = b.innerHeightIOD
        dbg.lipSuckUpper = lipSuckUpper
        dbg.lipSuckLower = lipSuckLower
        dbg.mouthPress = mouthPress

        ue[UEKey.jawOpen.rawValue] = jawOpen
        ue[UEKey.jawLeft.rawValue] = jawLeft
        ue[UEKey.jawRight.rawValue] = jawRight
        ue[UEKey.jawForward.rawValue] = 0.0
        ue[UEKey.jawBackward.rawValue] = 0.0
        ue[UEKey.mouthClosed.rawValue] = mouthClosed
        ue[UEKey.mouthUpperLeft.rawValue] = jawLeft
        ue[UEKey.mouthUpperRight.rawValue] = jawRight
        ue[UEKey.mouthLowerLeft.rawValue] = jawLeft
        ue[UEKey.mouthLowerRight.rawValue] = jawRight
        ue[UEKey.mouthRaiserUpper.rawValue] = mouthRaiserUpper
        ue[UEKey.mouthRaiserLower.rawValue] = mouthRaiserLower
        ue[UEKey.noseSneerRight.rawValue] = noseSneerR
        ue[UEKey.noseSneerLeft.rawValue] = noseSneerL
        ue[UEKey.mouthPressRight.rawValue] = mouthPress
        ue[UEKey.mouthPressLeft.rawValue] = mouthPress
        ue[UEKey.mouthTightenerRight.rawValue] = mouthTightenerR
        ue[UEKey.mouthTightenerLeft.rawValue] = mouthTightenerL
        ue[UEKey.mouthCornerPullRight.rawValue] = smileR
        ue[UEKey.mouthCornerPullLeft.rawValue] = smileL
        ue[UEKey.mouthCornerSlantRight.rawValue] = clamp01(smileR * 0.65)
        ue[UEKey.mouthCornerSlantLeft.rawValue] = clamp01(smileL * 0.65)
        ue[UEKey.mouthFrownRight.rawValue] = frownR
        ue[UEKey.mouthFrownLeft.rawValue] = frownL
        ue[UEKey.mouthStretchRight.rawValue] = stretchR
        ue[UEKey.mouthStretchLeft.rawValue] = stretchL
        ue[UEKey.lipSuckUpperRight.rawValue] = lipSuckUpper
        ue[UEKey.lipSuckUpperLeft.rawValue] = lipSuckUpper
        ue[UEKey.lipSuckLowerRight.rawValue] = lipSuckLower
        ue[UEKey.lipSuckLowerLeft.rawValue] = lipSuckLower
        ue[UEKey.lipPuckerUpperRight.rawValue] = pucker
        ue[UEKey.lipPuckerUpperLeft.rawValue] = pucker
        ue[UEKey.lipPuckerLowerRight.rawValue] = pucker
        ue[UEKey.lipPuckerLowerLeft.rawValue] = pucker
        ue[UEKey.lipFunnelUpperRight.rawValue] = funnel
        ue[UEKey.lipFunnelUpperLeft.rawValue] = funnel
        ue[UEKey.lipFunnelLowerRight.rawValue] = funnel
        ue[UEKey.lipFunnelLowerLeft.rawValue] = funnel
        ue[UEKey.mouthUpperUpRight.rawValue] = upperUpR
        ue[UEKey.mouthUpperUpLeft.rawValue] = upperUpL
        ue[UEKey.mouthLowerDownRight.rawValue] = lowerDownR
        ue[UEKey.mouthLowerDownLeft.rawValue] = lowerDownL
        ue[UEKey.cheekSquintRight.rawValue] = clamp01(smileR * 0.72)
        ue[UEKey.cheekSquintLeft.rawValue] = clamp01(smileL * 0.72)
        ue[UEKey.cheekPuffRight.rawValue] = cheekPuffR
        ue[UEKey.cheekPuffLeft.rawValue] = cheekPuffL
        ue[UEKey.cheekSuckRight.rawValue] = cheekSuckR
        ue[UEKey.cheekSuckLeft.rawValue] = cheekSuckL
        ue[UEKey.mouthDimpleRight.rawValue] = clamp01(smileR * 0.35 + mouthPress * 0.25)
        ue[UEKey.mouthDimpleLeft.rawValue] = clamp01(smileL * 0.35 + mouthPress * 0.25)
        ue[UEKey.tongueOut.rawValue] = tongueOut
        ue[UEKey.tongueRight.rawValue] = tongueRight
        ue[UEKey.tongueLeft.rawValue] = tongueLeft
        ue[UEKey.tongueUp.rawValue] = tongueUp
        ue[UEKey.tongueDown.rawValue] = tongueDown
    }

    /// Dual-Region Persona Tongue Chroma Probe + RGB Diagnostic Sampler:
    /// 1. Inner oral cavity (`innerLips` 8x6 grid): strongly dark when tongue is IN, rosy-pink when tongue is OUT!
    /// 2. Lower-mouth spill (`outerLips` 10x8 grid extending slightly below lower lip): catches protruding tongue tip!
    private func probeOralCavityTongue(
        pixelBuffer: CVPixelBuffer,
        outerLipsImg: [CGPoint],
        innerLipsImg: [CGPoint],
        mirrorHorizontal: Bool
    ) -> TongueProbeResult {
        guard !CVPixelBufferIsPlanar(pixelBuffer) else { return TongueProbeResult() }
        let refPts = outerLipsImg.count >= 6 ? outerLipsImg : innerLipsImg
        guard refPts.count >= 4 else { return TongueProbeResult() }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return TongueProbeResult() }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)

        func sampleBox(
            x0: CGFloat, x1: CGFloat, y0: CGFloat, y1: CGFloat, cols: Int, rows: Int
        ) -> (ratio: Float, meanR: Int, meanG: Int, meanB: Int, meanRed: Int, u: Float, v: Float) {
            var pinkHits = 0
            var sumU: Float = 0
            var sumV: Float = 0
            var sumR = 0, sumG = 0, sumB = 0, sumRed = 0
            var total = 0

            for r in 0..<rows {
                let vFrac = (Float(r) + 0.5) / Float(rows)
                let imgY = y0 + CGFloat(vFrac) * (y1 - y0)
                let py = max(0, min(height - 1, height - 1 - Int(imgY)))
                let rowOff = py * bytesPerRow
                for c in 0..<cols {
                    let uFrac = (Float(c) + 0.5) / Float(cols)
                    let imgX = x0 + CGFloat(uFrac) * (x1 - x0)
                    let rawPx = mirrorHorizontal ? (width - 1 - Int(imgX)) : Int(imgX)
                    let px = max(0, min(width - 1, rawPx))
                    let off = rowOff + px * 4
                    let bVal = Int(ptr[off])
                    let gVal = Int(ptr[off + 1])
                    let rVal = Int(ptr[off + 2])
                    let redness = rVal - ((gVal + bVal) / 2)
                    sumR += rVal
                    sumG += gVal
                    sumB += bVal
                    sumRed += redness
                    total += 1

                    if rVal > 82 && redness > 16 && (rVal - gVal) > 10 {
                        pinkHits += 1
                        sumU += (uFrac * 2.0 - 1.0)
                        sumV += (vFrac * 2.0 - 1.0)
                    }
                }
            }
            guard total > 0 else { return (0, 0, 0, 0, 0, 0, 0) }
            let ratio = Float(pinkHits) / Float(total)
            let u = pinkHits > 0 ? (sumU / Float(pinkHits)) : 0
            let v = pinkHits > 0 ? (sumV / Float(pinkHits)) : 0
            return (ratio, sumR / total, sumG / total, sumB / total, sumRed / total, u, v)
        }

        // Outer box (including just below lower lip)
        var oMinX = CGFloat(width), oMaxX: CGFloat = 0, oMinY = CGFloat(height), oMaxY: CGFloat = 0
        for p in refPts {
            oMinX = min(oMinX, p.x); oMaxX = max(oMaxX, p.x)
            oMinY = min(oMinY, p.y); oMaxY = max(oMaxY, p.y)
        }
        let oBoxW = oMaxX - oMinX
        let oBoxH = oMaxY - oMinY
        guard oBoxW >= 10, oBoxH >= 6 else { return TongueProbeResult() }

        let outerSample = sampleBox(
            x0: oMinX + oBoxW * 0.18,
            x1: oMaxX - oBoxW * 0.18,
            y0: max(0, oMinY - oBoxH * 0.14),
            y1: oMaxY - oBoxH * 0.24,
            cols: 10,
            rows: 8
        )

        // Inner cavity box (strictly inside innerLips when parted)
        var innerSample = outerSample
        var hasInner = false
        if innerLipsImg.count >= 4 {
            var iMinX = CGFloat(width), iMaxX: CGFloat = 0, iMinY = CGFloat(height), iMaxY: CGFloat = 0
            for p in innerLipsImg {
                iMinX = min(iMinX, p.x); iMaxX = max(iMaxX, p.x)
                iMinY = min(iMinY, p.y); iMaxY = max(iMaxY, p.y)
            }
            let iW = iMaxX - iMinX
            let iH = iMaxY - iMinY
            if iW >= 8, iH >= 4 {
                hasInner = true
                innerSample = sampleBox(
                    x0: iMinX + iW * 0.14,
                    x1: iMaxX - iW * 0.14,
                    y0: iMinY + iH * 0.08,
                    y1: iMaxY - iH * 0.08,
                    cols: 8,
                    rows: 6
                )
            }
        }

        let blendedPink = hasInner ? (innerSample.ratio * 0.65 + outerSample.ratio * 0.35) : outerSample.ratio
        let dirSample = hasInner && innerSample.ratio > 0.05 ? innerSample : outerSample
        return TongueProbeResult(
            pinkRatio: blendedPink,
            innerPinkRatio: innerSample.ratio,
            outerPinkRatio: outerSample.ratio,
            meanR: innerSample.meanR,
            meanG: innerSample.meanG,
            meanB: innerSample.meanB,
            meanRedness: innerSample.meanRed,
            meanU: dirSample.u,
            meanV: dirSample.v
        )
    }

    /// Lighting-invariant buccal cheek shading probe:
    /// Samples left & right cheek patches halfway between mouth corners and outer jaw contour,
    /// normalized by nose-bridge luminance. Puffed Persona cheeks catch brighter front shading!
    private func probeCheekShading(
        pixelBuffer: CVPixelBuffer,
        outerLipsImg: [CGPoint],
        faceContourImg: [CGPoint],
        noseImg: [CGPoint],
        mirrorHorizontal: Bool
    ) -> CheekShadeResult {
        guard !CVPixelBufferIsPlanar(pixelBuffer),
              outerLipsImg.count >= 6,
              faceContourImg.count >= 8,
              noseImg.count >= 3 else {
            return CheekShadeResult()
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return CheekShadeResult() }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)

        func meanPatchLuma(center: CGPoint, radius: Int) -> Float {
            var sum = 0
            var count = 0
            let step = max(1, radius / 2)
            var dy = -radius
            while dy <= radius {
                let py = max(0, min(height - 1, height - 1 - Int(center.y) + dy))
                let rowOff = py * bytesPerRow
                var dx = -radius
                while dx <= radius {
                    let rawPx = mirrorHorizontal ? (width - 1 - Int(center.x) + dx) : (Int(center.x) + dx)
                    let px = max(0, min(width - 1, rawPx))
                    let off = rowOff + px * 4
                    // Fast integer luma: (B + 2*G + R) / 4
                    sum += (Int(ptr[off]) + 2 * Int(ptr[off + 1]) + Int(ptr[off + 2])) >> 2
                    count += 1
                    dx += step
                }
                dy += step
            }
            return count > 0 ? Float(sum) / Float(count) : 100.0
        }

        let rightMouth = outerLipsImg.min(by: { $0.x < $1.x })!
        let leftMouth = outerLipsImg.max(by: { $0.x < $1.x })!
        let mouthY = (rightMouth.y + leftMouth.y) * 0.5
        let mouthSpan = max(12.0, leftMouth.x - rightMouth.x)

        let band = faceContourImg.filter { abs($0.y - mouthY) < mouthSpan * 0.7 }
        guard let outerRight = band.min(by: { $0.x < $1.x }),
              let outerLeft = band.max(by: { $0.x < $1.x }) else {
            return CheekShadeResult()
        }

        let rightCheekPt = CGPoint(x: rightMouth.x * 0.45 + outerRight.x * 0.55, y: mouthY + mouthSpan * 0.14)
        let leftCheekPt = CGPoint(x: leftMouth.x * 0.45 + outerLeft.x * 0.55, y: mouthY + mouthSpan * 0.14)
        let nosePt = Self.centroid(noseImg)

        let patchR = max(4, min(14, Int(mouthSpan * 0.14)))
        let refLuma = max(25.0, meanPatchLuma(center: nosePt, radius: patchR))
        let rLuma = meanPatchLuma(center: rightCheekPt, radius: patchR)
        let lLuma = meanPatchLuma(center: leftCheekPt, radius: patchR)

        return CheekShadeResult(
            valid: true,
            ratioRight: rLuma / refLuma,
            ratioLeft: lLuma / refLuma
        )
    }

    /// Soft signed center micro-deadzone (locks steady eye contact without dead-center jitter).
    @inline(__always)
    private static func applySoftSignedDeadzone(_ v: Float, deadzone: Float) -> Float {
        let a = abs(v)
        if a <= deadzone { return 0.0 }
        let scaled = min(1.0, (a - deadzone) / max(0.01, 1.0 - deadzone))
        return v >= 0 ? scaled : -scaled
    }

    /// Anti-jitter toe-deadzone + silky slightly-convex curve (zero micro-twitch amplification near rest!).
    @inline(__always)
    private static func shapeResponse(_ v: Float, toe: Float = 0.075, gamma: Float = 1.12) -> Float {
        if v <= toe { return 0 }
        let scaled = min(1.0, (v - toe) / max(0.01, 1.0 - toe))
        return pow(scaled, gamma)
    }

    /// Smart Symmetry Assist: equalizes mild noise/muscle-weakness when |L - R| is small (< 0.24),
    /// and automatically drops to 0% blend when |L - R| > 0.38 so intentional smirks & single-brow raises stay crisp!
    @inline(__always)
    private static func applySmartSymmetry(_ r: Float, _ l: Float, maxBlend: Float) -> (Float, Float) {
        guard maxBlend > 0.001 else { return (r, l) }
        let diff = abs(r - l)
        if diff >= 0.38 { return (r, l) }
        let asymFactor: Float = diff <= 0.20 ? 1.0 : (1.0 - (diff - 0.20) / 0.18)
        let w = maxBlend * asymFactor
        let avg = 0.5 * (r + l)
        return (r * (1.0 - w) + avg * w, l * (1.0 - w) + avg * w)
    }

    private static func centroid(_ pts: [CGPoint]) -> CGPoint {
        guard !pts.isEmpty else { return .zero }
        var sx: CGFloat = 0
        var sy: CGFloat = 0
        for p in pts {
            sx += p.x
            sy += p.y
        }
        let inv = 1.0 / CGFloat(pts.count)
        return CGPoint(x: sx * inv, y: sy * inv)
    }

    // MARK: - Helpers

    private func copyCenterCrop224(from src: CVPixelBuffer, to dst: CVPixelBuffer, mirror: Bool) -> Bool {
        var ci = CIImage(cvPixelBuffer: src)
        if mirror {
            ci = ci.oriented(.upMirrored)
        }
        let ext = ci.extent
        let side = min(ext.width, ext.height)
        let cropRect = CGRect(
            x: ext.midX - side * 0.5,
            y: ext.midY - side * 0.5,
            width: side,
            height: side
        )
        let scale = 224.0 / side
        let transformed = ci
            .cropped(to: cropRect)
            .transformed(by: CGAffineTransform(translationX: -cropRect.origin.x, y: -cropRect.origin.y))
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        ciContext.render(transformed, to: dst)
        return true
    }

    private func renderDownsampledPreview(pixelBuffer: CVPixelBuffer, mirror: Bool) -> CGImage? {
        var ci = CIImage(cvPixelBuffer: pixelBuffer)
        if mirror {
            ci = ci.oriented(.upMirrored)
        }
        let targetWidth: CGFloat = 160.0
        let scale = targetWidth / max(1, ci.extent.width)
        let scaled = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return ciContext.createCGImage(scaled, from: scaled.extent)
    }

    private static func makeCropPixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        return pb
    }

    private static func fourCCString(_ code: OSType) -> String {
        let bytes: [CChar] = [
            CChar(bitPattern: UInt8((code >> 24) & 0xFF)),
            CChar(bitPattern: UInt8((code >> 16) & 0xFF)),
            CChar(bitPattern: UInt8((code >> 8) & 0xFF)),
            CChar(bitPattern: UInt8(code & 0xFF)),
            0
        ]
        return String(cString: bytes)
    }

    @inline(__always)
    private func clamp01(_ v: Float) -> Float {
        min(max(v, 0.0), 1.0)
    }
}
