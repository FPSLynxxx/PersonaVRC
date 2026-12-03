import AVFoundation
import Accelerate
import CoreImage
import CoreVideo
import Foundation
import QuartzCore
import Vision
import os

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
    public var isInterrupted: Bool = false
    public var interruptionReason: String = "None"
    public var lastError: String? = nil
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

    // Reusable Vision sequence request handler
    private let visionHandler = VNSequenceRequestHandler()

    // Mutable settings protected by lightweight lock
    private struct Config {
        var mirrorHorizontal: Bool = true
        var runANEBenchmark: Bool = true
        var enableIdleGate: Bool = true
        var enablePreviewImage: Bool = true
        var micSilent: Bool = true
    }
    private let configLock = OSAllocatedUnfairLock(initialState: Config())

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

    public func setMicSilent(_ silent: Bool) {
        configLock.withLock { $0.micSilent = silent }
    }

    public func currentDiagnostics() -> CaptureDiagnostics {
        diagLock.withLock { $0 }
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
            self.diagLock.withLock { $0.isRunning = false; $0.captureFPS = 0 }
        }
    }

    private func configureAndRunSession() {
        perceptionQueue.async { [weak self] in
            guard let self else { return }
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

                // Prefer zero-copy NV12 full-range IOSurface when supported; fall back cleanly to 420v or 32BGRA
                let available = self.videoOutput.availableVideoPixelFormatTypes
                let chosenFormat: OSType
                if available.contains(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
                    chosenFormat = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                } else if available.contains(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
                    chosenFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                } else {
                    chosenFormat = kCVPixelFormatType_32BGRA
                }

                self.videoOutput.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: Int(chosenFormat)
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
            }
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

        // 1. Zero-Copy Plane-0 Luma Idle Gate (Section 5.1)
        let lumaDelta = computeCenterLumaMeanAbsDiff(pixelBuffer: pixelBuffer)
        let isStaticFrame = lumaDelta < 0.8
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

        // Optional throttled live Persona camera preview (~10 Hz)
        if cfg.enablePreviewImage && (now - lastPreviewTime >= 0.10), let onPreviewImage {
            lastPreviewTime = now
            if let cg = renderDownsampledPreview(pixelBuffer: pixelBuffer, mirror: cfg.mirrorHorizontal) {
                onPreviewImage(cg)
            }
        }

        // If static gate engaged, keep last snapshot and skip neural execution (near-0 NPU power!)
        if skipANE {
            var held = lastPublishedObs
            held.captureTimestamp = now
            held.frameIndex = frameCounter
            held.lumaDelta = lumaDelta
            held.idleSkipped = true
            held.aneLatencyMs = 0
            tripleBuffer.publish(held)

            diagLock.withLock {
                $0.lumaDelta = lumaDelta
                $0.idleGateActive = true
                $0.idleSkippedFrames += 1
                $0.totalFrames = frameCounter
            }
            return
        }

        // 2. Optional Stateful ANE Core ML Inference Benchmark (Section 4.1)
        var aneMs: Double = 0
        if cfg.runANEBenchmark, let cropPB = cropPixelBuffer {
            if copyCenterCrop224(from: pixelBuffer, to: cropPB, mirror: cfg.mirrorHorizontal) {
                let (_, ms) = aneTracker.runInference(faceCropBGRA224: cropPB, updateNeutral: updateNeutral)
                aneMs = ms
            }
        }

        // 3. Live Vision Face Landmarks Perception -> Observation30Hz
        var obs = extractLiveVisionObservation(
            pixelBuffer: pixelBuffer,
            timestamp: now,
            frameIndex: frameCounter,
            mirrorHorizontal: cfg.mirrorHorizontal
        )
        obs.lumaDelta = lumaDelta
        obs.idleSkipped = false
        obs.aneLatencyMs = aneMs

        lastPublishedObs = obs
        tripleBuffer.publish(obs)

        let faceDetected = obs.flags.contains(.faceValid)
        let total = frameCounter
        diagLock.withLock {
            $0.lumaDelta = lumaDelta
            $0.idleGateActive = false
            $0.faceDetected = faceDetected
            $0.totalFrames = total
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

        // Center 50% ROI sampled at stride 2 (fast, ~120x90 = 10,800 pixels -> <0.05 ms on CPU)
        let x0 = width / 4
        let y0 = height / 4
        let roiW = max(1, (width / 2) / 2)
        let roiH = max(1, (height / 2) / 2)
        let sampleCount = roiW * roiH

        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)
        let pixelStride = isPlanar ? 1 : 4

        if previousLumaROI.count != sampleCount || lumaROIWidth != roiW || lumaROIHeight != roiH {
            previousLumaROI = Array(repeating: 0, count: sampleCount)
            lumaROIWidth = roiW
            lumaROIHeight = roiH
            var idx = 0
            for ry in 0..<roiH {
                let rowOffset = (y0 + ry * 2) * bytesPerRow
                for rx in 0..<roiW {
                    previousLumaROI[idx] = ptr[rowOffset + (x0 + rx * 2) * pixelStride]
                    idx += 1
                }
            }
            return 10.0
        }

        var sumAbsDiff: Int = 0
        var idx = 0
        for ry in 0..<roiH {
            let rowOffset = (y0 + ry * 2) * bytesPerRow
            for rx in 0..<roiW {
                let cur = ptr[rowOffset + (x0 + rx * 2) * pixelStride]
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
        mirrorHorizontal: Bool
    ) -> Observation30Hz {
        var obs = Observation30Hz.empty
        obs.captureTimestamp = timestamp
        obs.frameIndex = frameIndex

        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision3
        // Keep Vision off GPU when possible so GPU stays free for compositor/PCVR
        request.usesCPUOnly = false

        let orientation: CGImagePropertyOrientation = mirrorHorizontal ? .upMirrored : .up
        do {
            try visionHandler.perform([request], on: pixelBuffer, orientation: orientation)
        } catch {
            return obs
        }

        guard let face = request.results?.first, let lm = face.landmarks else {
            return obs
        }

        var flags: TrackingStatusFlags = [.faceValid]

        // Vision coordinates are normalized [0, 1] inside face bounding box (origin bottom-left).
        // When viewing wearer face-on (non-mirrored), wearer's anatomical RIGHT eye is on image LEFT.
        // Because we pass `.upMirrored` when `mirrorHorizontal == true`, Vision's `leftEye` / `rightEye`
        // corresponds cleanly to anatomical polarity (adjustable via the Mirror toggle in UI!).
        let rightEyeMetrics = analyzeEye(contour: lm.rightEye, pupil: lm.rightPupil)
        let leftEyeMetrics = analyzeEye(contour: lm.leftEye, pupil: lm.leftPupil)

        if rightEyeMetrics.valid || leftEyeMetrics.valid {
            flags.insert(.eyesValid)
        }

        obs.yawRightDeg = rightEyeMetrics.yawDeg
        obs.pitchRightDeg = rightEyeMetrics.pitchDeg
        obs.yawLeftDeg = leftEyeMetrics.yawDeg
        obs.pitchLeftDeg = leftEyeMetrics.pitchDeg

        // Estimate heteroscedastic motion-blur variance proxy from inter-frame angular jump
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

        // Blink onset probability & raw EyeClosed from Eye Aspect Ratio (EAR)
        obs.rawEyeClosedRight = rightEyeMetrics.eyeClosed
        obs.rawEyeClosedLeft = leftEyeMetrics.eyeClosed
        obs.blinkProbRight = rightEyeMetrics.blinkProb
        obs.blinkProbLeft = leftEyeMetrics.blinkProb

        // Upper face: Brows & EyeWide / EyeSquint
        var ue = Array(repeating: Float(0), count: UEKey.payloadCount)
        ue[UEKey.eyeWideRight.rawValue] = rightEyeMetrics.eyeWide
        ue[UEKey.eyeWideLeft.rawValue] = leftEyeMetrics.eyeWide
        ue[UEKey.eyeSquintRight.rawValue] = rightEyeMetrics.eyeSquint
        ue[UEKey.eyeSquintLeft.rawValue] = leftEyeMetrics.eyeSquint

        if let rBrow = lm.rightEyebrow?.normalizedPoints, let rEye = lm.rightEye?.normalizedPoints {
            let (innerUp, outerUp, lower) = analyzeBrow(brow: rBrow, eye: rEye, isRightSide: true)
            ue[UEKey.browInnerUpRight.rawValue] = innerUp
            ue[UEKey.browOuterUpRight.rawValue] = outerUp
            ue[UEKey.browLowererRight.rawValue] = lower
        }
        if let lBrow = lm.leftEyebrow?.normalizedPoints, let lEye = lm.leftEye?.normalizedPoints {
            let (innerUp, outerUp, lower) = analyzeBrow(brow: lBrow, eye: lEye, isRightSide: false)
            ue[UEKey.browInnerUpLeft.rawValue] = innerUp
            ue[UEKey.browOuterUpLeft.rawValue] = outerUp
            ue[UEKey.browLowererLeft.rawValue] = lower
        }

        // Lower face: Jaw, Smile, Frown, Pucker, Funnel, MouthClosed
        if let outerLips = lm.outerLips?.normalizedPoints, let innerLips = lm.innerLips?.normalizedPoints {
            analyzeMouth(outer: outerLips, inner: innerLips, into: &ue)
        }

        // Populate both directUEOverrides and 64-basis vector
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
        var eyeClosed: Float = 0
        var blinkProb: Float = 0
        var eyeWide: Float = 0
        var eyeSquint: Float = 0
    }

    private func analyzeEye(contour: VNFaceLandmarkRegion2D?, pupil: VNFaceLandmarkRegion2D?) -> EyeMetrics {
        guard let pts = contour?.normalizedPoints, pts.count >= 4 else { return EyeMetrics() }

        var minX: CGFloat = 1, maxX: CGFloat = 0, minY: CGFloat = 1, maxY: CGFloat = 0
        for p in pts {
            minX = min(minX, p.x); maxX = max(maxX, p.x)
            minY = min(minY, p.y); maxY = max(maxY, p.y)
        }
        let width = max(0.001, maxX - minX)
        let height = max(0.0001, maxY - minY)
        let ear = Float(height / width) // Typical open EAR ~0.26-0.34; closed ~0.08-0.14

        let eyeClosed = clamp01((0.24 - ear) / 0.13)
        let blinkProb = clamp01((0.23 - ear) / 0.10)
        let eyeWide = clamp01((ear - 0.34) / 0.14)
        let eyeSquint = clamp01((0.27 - ear) / 0.09) * (1.0 - eyeClosed)

        var yawDeg: Float = 0
        var pitchDeg: Float = 0
        if let p = pupil?.normalizedPoints.first {
            let cx = (minX + maxX) * 0.5
            let cy = (minY + maxY) * 0.5
            let normX = Float((p.x - cx) / (width * 0.5))
            let normY = Float((p.y - cy) / (height * 0.5))
            yawDeg = max(-32, min(32, normX * 28.0))
            pitchDeg = max(-24, min(24, normY * 22.0))
        }

        return EyeMetrics(
            valid: true,
            yawDeg: yawDeg,
            pitchDeg: pitchDeg,
            eyeClosed: eyeClosed,
            blinkProb: blinkProb,
            eyeWide: eyeWide,
            eyeSquint: eyeSquint
        )
    }

    private func analyzeBrow(
        brow: [CGPoint],
        eye: [CGPoint],
        isRightSide: Bool
    ) -> (innerUp: Float, outerUp: Float, lowerer: Float) {
        guard !brow.isEmpty, !eye.isEmpty else { return (0, 0, 0) }
        let eyeCenterY = eye.reduce(CGFloat(0)) { $0 + $1.y } / CGFloat(eye.count)
        let sortedBrow = brow.sorted { $0.x < $1.x }
        let leftEndY = sortedBrow.first!.y
        let rightEndY = sortedBrow.last!.y
        let midY = sortedBrow[sortedBrow.count / 2].y

        // Inner brow is closer to nose bridge (x = 0.5)
        let innerY = isRightSide ? rightEndY : leftEndY
        let outerY = isRightSide ? leftEndY : rightEndY

        let innerGap = Float(innerY - eyeCenterY)
        let outerGap = Float(outerY - eyeCenterY)
        let midGap = Float(midY - eyeCenterY)

        let innerUp = clamp01((innerGap - 0.085) / 0.055)
        let outerUp = clamp01((outerGap - 0.085) / 0.055)
        let lowerer = clamp01((0.075 - midGap) / 0.035)
        return (innerUp, outerUp, lowerer)
    }

    private func analyzeMouth(outer: [CGPoint], inner: [CGPoint], into ue: inout [Float]) {
        guard outer.count >= 6, inner.count >= 4 else { return }

        var oMinX: CGFloat = 1, oMaxX: CGFloat = 0, oMinY: CGFloat = 1, oMaxY: CGFloat = 0
        var leftCorner = outer[0], rightCorner = outer[0]
        for p in outer {
            if p.x < oMinX { oMinX = p.x; leftCorner = p }
            if p.x > oMaxX { oMaxX = p.x; rightCorner = p }
            oMinY = min(oMinY, p.y); oMaxY = max(oMaxY, p.y)
        }

        var iMinY: CGFloat = 1, iMaxY: CGFloat = 0
        for p in inner {
            iMinY = min(iMinY, p.y); iMaxY = max(iMaxY, p.y)
        }

        let mouthW = Float(max(0.01, oMaxX - oMinX))
        let outerH = Float(max(0.001, oMaxY - oMinY))
        let innerH = Float(max(0.0, iMaxY - iMinY))
        let centerY = (oMinY + oMaxY) * 0.5

        // Jaw open from inner mouth aperture
        let jawOpen = clamp01((innerH - 0.014) / 0.13)
        let mouthClosed = clamp01((0.022 - innerH) / 0.020) * (jawOpen < 0.08 ? 0.25 : 0.0)

        // Smile / frown from corner height relative to mouth vertical center + width
        let leftLift = Float(leftCorner.y - centerY)
        let rightLift = Float(rightCorner.y - centerY)
        let widthSmile = clamp01((mouthW - 0.30) / 0.12)

        let smileR = clamp01(widthSmile * 0.5 + clamp01(rightLift / 0.038) * 0.7)
        let smileL = clamp01(widthSmile * 0.5 + clamp01(leftLift / 0.038) * 0.7)
        let frownR = clamp01((-rightLift - 0.008) / 0.032)
        let frownL = clamp01((-leftLift - 0.008) / 0.032)

        // Pucker & Funnel from narrow width + round lip height
        let narrow = clamp01((0.26 - mouthW) / 0.09)
        let pucker = clamp01(narrow * (1.0 - jawOpen * 0.7))
        let funnel = clamp01(narrow * clamp01((outerH - 0.07) / 0.08) * clamp01(jawOpen * 2.2))

        // Cheek squint softly coupled with broad smiles
        let cheekSquintR = clamp01(smileR * 0.65)
        let cheekSquintL = clamp01(smileL * 0.65)

        ue[UEKey.jawOpen.rawValue] = jawOpen
        ue[UEKey.mouthClosed.rawValue] = mouthClosed
        ue[UEKey.mouthCornerPullRight.rawValue] = smileR
        ue[UEKey.mouthCornerPullLeft.rawValue] = smileL
        ue[UEKey.mouthFrownRight.rawValue] = frownR
        ue[UEKey.mouthFrownLeft.rawValue] = frownL
        ue[UEKey.lipPuckerUpperRight.rawValue] = pucker
        ue[UEKey.lipPuckerUpperLeft.rawValue] = pucker
        ue[UEKey.lipPuckerLowerRight.rawValue] = pucker
        ue[UEKey.lipPuckerLowerLeft.rawValue] = pucker
        ue[UEKey.lipFunnelUpperRight.rawValue] = funnel
        ue[UEKey.lipFunnelUpperLeft.rawValue] = funnel
        ue[UEKey.lipFunnelLowerRight.rawValue] = funnel
        ue[UEKey.lipFunnelLowerLeft.rawValue] = funnel
        ue[UEKey.cheekSquintRight.rawValue] = cheekSquintR
        ue[UEKey.cheekSquintLeft.rawValue] = cheekSquintL
        ue[UEKey.mouthUpperUpRight.rawValue] = clamp01(jawOpen * 0.35 + smileR * 0.25)
        ue[UEKey.mouthUpperUpLeft.rawValue] = clamp01(jawOpen * 0.35 + smileL * 0.25)
        ue[UEKey.mouthLowerDownRight.rawValue] = clamp01(jawOpen * 0.55)
        ue[UEKey.mouthLowerDownLeft.rawValue] = clamp01(jawOpen * 0.55)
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
        let targetWidth: CGFloat = 240.0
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
