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
    public var faceYawDeg: Float = 0
    public var facePitchDeg: Float = 0
    public var faceRollDeg: Float = 0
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
        var mouthGain: Float = 1.25
        var recalibrateNeutralRequested: Bool = false
    }
    private let configLock = OSAllocatedUnfairLock(initialState: Config())

    // Roll-leveled, IOD-normalized neutral mouth/eye/brow baseline (zero-calibration + manual reset)
    private struct FaceNeutralBaseline {
        var calibrated: Bool = false
        var sampleCount: Int = 0
        var earRight: Float = 0.29
        var earLeft: Float = 0.29
        var pupilRelYRight: Float = 0.0
        var pupilRelYLeft: Float = 0.0
        var noseTipY: Float = -0.48
        var mouthWidthIOD: Float = 0.76
        var mouthHalfLeftIOD: Float = 0.38
        var mouthHalfRightIOD: Float = 0.38
        var outerHeightIOD: Float = 0.24
        var innerHeightIOD: Float = 0.02
        var cornerLeftRelY: Float = 0.0
        var cornerRightRelY: Float = 0.0
        var upperLipToNoseIOD: Float = 0.48
        var lowerLipToNoseIOD: Float = 0.72
        var mouthCenterOffsetX: Float = 0.0
        var browGapLeftIOD: Float = 0.30
        var browGapRightIOD: Float = 0.30
    }
    private var faceBaseline = FaceNeutralBaseline()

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

    public func setMouthGain(_ gain: Float) {
        configLock.withLock { $0.mouthGain = max(0.5, min(2.5, gain)) }
    }

    public func requestNeutralCalibration() {
        configLock.withLock { $0.recalibrateNeutralRequested = true }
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
            mirrorHorizontal: cfg.mirrorHorizontal,
            mouthGain: cfg.mouthGain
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
        mirrorHorizontal: Bool,
        mouthGain: Float
    ) -> Observation30Hz {
        var obs = Observation30Hz.empty
        obs.captureTimestamp = timestamp
        obs.frameIndex = frameIndex

        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision3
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

        let needReset = configLock.withLock { cfg -> Bool in
            if cfg.recalibrateNeutralRequested {
                cfg.recalibrateNeutralRequested = false
                return true
            }
            return false
        }
        if needReset {
            faceBaseline = FaceNeutralBaseline()
        }

        var flags: TrackingStatusFlags = [.faceValid]

        // Convert Vision face-box normalized landmarks into aspect-true image-pixel coordinates
        // and un-roll around the eye midpoint using eye-to-eye angle (eliminates tilt unevenness!).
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
        // Always order leftMost -> rightMost in image X so rollAngle stays near 0° (never ±180°!).
        let leftMostEye = eyeCenterL.x <= eyeCenterR.x ? eyeCenterL : eyeCenterR
        let rightMostEye = eyeCenterL.x <= eyeCenterR.x ? eyeCenterR : eyeCenterL
        let dxEye = rightMostEye.x - leftMostEye.x
        let dyEye = rightMostEye.y - leftMostEye.y
        let iod = max(20.0, Float(hypot(dxEye, dyEye)))
        let rollAngle = atan2(dyEye, dxEye) // Rotate by -rollAngle to level eyes horizontally with +Y UP
        let eyeMid = CGPoint(x: (leftMostEye.x + rightMostEye.x) * 0.5, y: (leftMostEye.y + rightMostEye.y) * 0.5)
        let cosR = cos(-rollAngle)
        let sinR = sin(-rollAngle)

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

        // Vision coordinates have +Y upward, +X right. After unrolling around eyeMid in IOD units:
        //   eyes sit near (-0.5, 0) and (+0.5, 0), nose ~ (0, -0.45), mouth ~ (0, -1.05).
        let rEyeU = unroll(rawREye)
        let lEyeU = unroll(rawLEye)
        let rPupilU = unroll(toImage(lm.rightPupil?.normalizedPoints))
        let lPupilU = unroll(toImage(lm.leftPupil?.normalizedPoints))
        let rBrowU = unroll(toImage(lm.rightEyebrow?.normalizedPoints))
        let lBrowU = unroll(toImage(lm.leftEyebrow?.normalizedPoints))
        let noseU = unroll(toImage(lm.nose?.normalizedPoints))
        let outerLipsU = unroll(toImage(lm.outerLips?.normalizedPoints))
        let innerLipsU = unroll(toImage(lm.innerLips?.normalizedPoints))

        // Estimate head pitch proxy from vertical nose-tip position in IOD space (+ = looking up, - = looking down)
        // plus Vision's native 3D face.pitch when provided.
        let curNoseTipY: Float = noseU.isEmpty ? -0.48 : Float(noseU.min(by: { $0.y < $1.y })!.y)
        let vnPitchRad: Float = face.pitch?.floatValue ?? 0.0
        let vnYawRad: Float = face.yaw?.floatValue ?? 0.0
        let degPerRad: Float = 180.0 / Float.pi
        let liveYawDeg = vnYawRad * degPerRad
        let livePitchDeg = vnPitchRad * degPerRad
        let liveRollDeg = Float(rollAngle) * degPerRad
        diagLock.withLock {
            $0.faceYawDeg = liveYawDeg
            $0.facePitchDeg = livePitchDeg
            $0.faceRollDeg = liveRollDeg
        }
        let pitchDeltaIOD: Float = faceBaseline.sampleCount > 0 ? (curNoseTipY - faceBaseline.noseTipY) : 0.0
        // Positive = pitched up, Negative = pitched down (in approximate degrees-normalized [-1, 1] units)
        let headPitchNorm: Float = max(-1.0, min(1.0, (pitchDeltaIOD * 4.0) + (vnPitchRad * 1.4)))

        // Analyze eyes in roll-leveled IOD coordinates with width-normalized vertical gaze
        // (eliminates gaze jumping when lids narrow) & downward-gaze EAR compensation
        var rightEyeMetrics = analyzeEyeIOD(
            contour: rEyeU,
            pupil: rPupilU,
            baseEAR: faceBaseline.earRight,
            basePupilRelY: faceBaseline.pupilRelYRight,
            headPitchNorm: headPitchNorm
        )
        var leftEyeMetrics = analyzeEyeIOD(
            contour: lEyeU,
            pupil: lPupilU,
            baseEAR: faceBaseline.earLeft,
            basePupilRelY: faceBaseline.pupilRelYLeft,
            headPitchNorm: headPitchNorm
        )

        // Auto-calibrate resting neutral EAR, pupil vertical center, and nose Y on calm open-eye frames
        if faceBaseline.sampleCount < 20 && rightEyeMetrics.valid && leftEyeMetrics.valid {
            let eyesOpenEnough = rightEyeMetrics.ear > 0.16 && leftEyeMetrics.ear > 0.16
            if faceBaseline.sampleCount == 0 || eyesOpenEnough {
                let a: Float = faceBaseline.sampleCount == 0 ? 1.0 : 0.18
                faceBaseline.earRight = faceBaseline.earRight * (1 - a) + rightEyeMetrics.ear * a
                faceBaseline.earLeft = faceBaseline.earLeft * (1 - a) + leftEyeMetrics.ear * a
                faceBaseline.pupilRelYRight = faceBaseline.pupilRelYRight * (1 - a) + rightEyeMetrics.rawPupilRelY * a
                faceBaseline.pupilRelYLeft = faceBaseline.pupilRelYLeft * (1 - a) + leftEyeMetrics.rawPupilRelY * a
                faceBaseline.noseTipY = faceBaseline.noseTipY * (1 - a) + curNoseTipY * a
            }
        }

        // Unilateral Wink Isolation:
        // When closing ONE eye, the open eye naturally narrows 15-25% (sympathetic squint).
        // Detect clear asymmetry between open ratios and suppress false-positive closure/blink on the open eye!
        if rightEyeMetrics.valid && leftEyeMetrics.valid {
            let ratioR = rightEyeMetrics.openRatio
            let ratioL = leftEyeMetrics.openRatio
            let asymDiff = ratioL - ratioR // positive => Right eye much more closed than Left
            if asymDiff > 0.15 && ratioR < 0.65 {
                // Intentional RIGHT wink -> keep LEFT eye cleanly open, allow only gentle squint
                let suppress = clamp01((asymDiff - 0.12) / 0.25)
                leftEyeMetrics.eyeClosed = max(0, leftEyeMetrics.eyeClosed * (1.0 - 0.85 * suppress))
                leftEyeMetrics.blinkProb = leftEyeMetrics.blinkProb * (1.0 - 0.90 * suppress)
                // Mirror open eye's clean gaze onto winking eye so gaze stays locked on target
                rightEyeMetrics.yawDeg = leftEyeMetrics.yawDeg
                rightEyeMetrics.pitchDeg = leftEyeMetrics.pitchDeg
            } else if asymDiff < -0.15 && ratioL < 0.65 {
                // Intentional LEFT wink -> keep RIGHT eye cleanly open
                let suppress = clamp01(((-asymDiff) - 0.12) / 0.25)
                rightEyeMetrics.eyeClosed = max(0, rightEyeMetrics.eyeClosed * (1.0 - 0.85 * suppress))
                rightEyeMetrics.blinkProb = rightEyeMetrics.blinkProb * (1.0 - 0.90 * suppress)
                leftEyeMetrics.yawDeg = rightEyeMetrics.yawDeg
                leftEyeMetrics.pitchDeg = rightEyeMetrics.pitchDeg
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

        analyzeBrowsIOD(
            rBrow: rBrowU,
            lBrow: lBrowU,
            rEye: rEyeU,
            lEye: lEyeU,
            into: &ue
        )

        // Roll-leveled, IOD-normalized, pitch-compensated, auto-neutral-calibrated lower face & mouth
        analyzeMouthIOD(
            outer: outerLipsU,
            inner: innerLipsU,
            nose: noseU,
            headPitchNorm: headPitchNorm,
            gain: mouthGain,
            into: &ue
        )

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
        var rawPupilRelY: Float = 0
        var eyeClosed: Float = 0
        var blinkProb: Float = 0
        var eyeWide: Float = 0
        var eyeSquint: Float = 0
    }

    /// Roll-leveled IOD eye analyzer:
    /// - Uses stable eye WIDTH (not shrinking lid height!) as vertical gaze divisor so looking down
    ///   never amplifies vertical jitter into wild gaze jumps.
    /// - Uses per-eye calibrated neutral EAR + downward-gaze / head-pitch compensation so looking down
    ///   never triggers false eye closure.
    private func analyzeEyeIOD(
        contour: [CGPoint],
        pupil: [CGPoint],
        baseEAR: Float,
        basePupilRelY: Float,
        headPitchNorm: Float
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

        // Compute pupil gaze relative to stable eye corners (inner/outer corner Y is immune to upper-lid descent!)
        var yawDeg: Float = 0
        var pitchDeg: Float = 0
        var rawPupilRelY: Float = 0
        if let p = pupil.first {
            let cx = Float(minX + maxX) * 0.5
            // Corner anchor Y = average of leftmost and rightmost eye contour points (doesn't drop on blinks!)
            let leftCorner = contour.min(by: { $0.x < $1.x })!
            let rightCorner = contour.max(by: { $0.x < $1.x })!
            let cornerMidY = Float(leftCorner.y + rightCorner.y) * 0.5

            let normX = (Float(p.x) - cx) / (width * 0.42)
            // Divide vertical pupil offset by stable eye WIDTH (eyeball radius ~ 0.30 * eyeWidth)
            rawPupilRelY = (Float(p.y) - cornerMidY) / (width * 0.30)
            let centeredRelY = rawPupilRelY - basePupilRelY

            // Mildly damp horizontal yaw crosstalk during strong vertical head pitch
            let pitchDamp: Float = 1.0 - 0.25 * min(1.0, abs(headPitchNorm))
            yawDeg = max(-30, min(30, normX * 26.0 * pitchDamp))
            pitchDeg = max(-22, min(22, centeredRelY * 22.0))
        }

        // Compensate expected open EAR when looking down (upper lid naturally descends with downward gaze/pitch)
        let downLookFactor = clamp01((-pitchDeg - 4.0) / 18.0)
        let headPitchFactor = clamp01(abs(headPitchNorm) * 0.85)
        let expectedOpenEAR = max(0.14, baseEAR * (1.0 - 0.26 * downLookFactor - 0.16 * headPitchFactor))
        let openRatio = ear / expectedOpenEAR

        // Tighter, pitch-immune closure & blink onset curves:
        // Open eye ~ 0.85-1.10; subtle squint ~ 0.65-0.82; true close/blink < 0.55
        let eyeClosed = clamp01((0.72 - openRatio) / 0.36)
        let blinkProb = clamp01((0.60 - openRatio) / 0.26)
        let eyeWide = clamp01((openRatio - 1.15) / 0.35)
        let eyeSquint = clamp01((0.86 - openRatio) / 0.28) * (1.0 - eyeClosed * 0.85)

        return EyeMetrics(
            valid: true,
            yawDeg: yawDeg,
            pitchDeg: pitchDeg,
            ear: ear,
            openRatio: openRatio,
            rawPupilRelY: rawPupilRelY,
            eyeClosed: eyeClosed,
            blinkProb: blinkProb,
            eyeWide: eyeWide,
            eyeSquint: eyeSquint
        )
    }

    private func analyzeBrowsIOD(
        rBrow: [CGPoint],
        lBrow: [CGPoint],
        rEye: [CGPoint],
        lEye: [CGPoint],
        into ue: inout [Float]
    ) {
        guard !rBrow.isEmpty, !lBrow.isEmpty, !rEye.isEmpty, !lEye.isEmpty else { return }
        let rEyeY = Float(Self.centroid(rEye).y)
        let lEyeY = Float(Self.centroid(lEye).y)

        let rSorted = rBrow.sorted { $0.x < $1.x }
        let lSorted = lBrow.sorted { $0.x < $1.x }

        // In unrolled IOD space, right eye/brow is near x = -0.5, left eye/brow is near x = +0.5
        let rOuterY = Float(rSorted.first!.y)
        let rInnerY = Float(rSorted.last!.y)
        let rMidY = Float(rSorted[rSorted.count / 2].y)

        let lInnerY = Float(lSorted.first!.y)
        let lOuterY = Float(lSorted.last!.y)
        let lMidY = Float(lSorted[lSorted.count / 2].y)

        let rGap = rMidY - rEyeY
        let lGap = lMidY - lEyeY

        if faceBaseline.sampleCount < 20 {
            let a: Float = faceBaseline.sampleCount == 0 ? 1.0 : 0.15
            faceBaseline.browGapRightIOD = faceBaseline.browGapRightIOD * (1 - a) + rGap * a
            faceBaseline.browGapLeftIOD = faceBaseline.browGapLeftIOD * (1 - a) + lGap * a
        }

        let rBase = faceBaseline.browGapRightIOD
        let lBase = faceBaseline.browGapLeftIOD

        ue[UEKey.browInnerUpRight.rawValue] = clamp01(((rInnerY - rEyeY) - rBase - 0.015) / 0.12)
        ue[UEKey.browOuterUpRight.rawValue] = clamp01(((rOuterY - rEyeY) - rBase - 0.015) / 0.12)
        ue[UEKey.browLowererRight.rawValue] = clamp01((rBase - rGap - 0.012) / 0.09)

        ue[UEKey.browInnerUpLeft.rawValue] = clamp01(((lInnerY - lEyeY) - lBase - 0.015) / 0.12)
        ue[UEKey.browOuterUpLeft.rawValue] = clamp01(((lOuterY - lEyeY) - lBase - 0.015) / 0.12)
        ue[UEKey.browLowererLeft.rawValue] = clamp01((lBase - lGap - 0.012) / 0.09)
    }

    /// Roll-corrected, IOD-normalized, auto-neutral-calibrated mouth & jaw extractor.
    /// Fixes both asymmetry (via head-roll removal + per-side resting neutral) and weak gain
    /// (via rigid IOD normalization immune to face-box stretching on JawOpen).
    private func analyzeMouthIOD(
        outer: [CGPoint],
        inner: [CGPoint],
        nose: [CGPoint],
        headPitchNorm: Float,
        gain: Float,
        into ue: inout [Float]
    ) {
        guard outer.count >= 6, inner.count >= 4 else { return }

        // Find exact anatomical corners in unrolled IOD coordinates (+X = wearer's left, -X = wearer's right)
        var rightCorner = outer[0] // minimum X
        var leftCorner = outer[0]  // maximum X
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

        // Nose anchor (stable upper-face reference)
        let noseTipY: Float = nose.isEmpty ? -0.48 : Float(nose.min(by: { $0.y < $1.y })!.y)
        let noseMidX: Float = nose.isEmpty ? 0.0 : Float(Self.centroid(nose).x)

        let mouthW = Float(max(0.05, leftCorner.x - rightCorner.x))
        let outerH = Float(max(0.02, oMaxY - oMinY))
        let innerH = Float(max(0.0, iMaxY - iMinY))
        let mouthCenterX = Float((rightCorner.x + leftCorner.x) * 0.5)
        let mouthMidY = Float((oMinY + oMaxY) * 0.5)

        // Per-side horizontal reach from nose midline (stable symmetric reference even if jaw shifts)
        let halfRightW = max(0.02, noseMidX - Float(rightCorner.x))
        let halfLeftW = max(0.02, Float(leftCorner.x) - noseMidX)

        // Corner vertical position relative to mouth midline (+Y is UP!)
        let rightCornerRelY = Float(rightCorner.y) - mouthMidY
        let leftCornerRelY = Float(leftCorner.y) - mouthMidY

        let upperLipDistFromNose = max(0.05, noseTipY - Float(oMaxY))
        let lowerLipDistFromNose = max(0.05, noseTipY - Float(oMinY))

        // Auto-calibrate resting neutral baseline on the first 20 calm frames (or after manual Calibrate Neutral)
        let looksCalm = innerH < 0.09
        if faceBaseline.sampleCount < 20 && (faceBaseline.sampleCount == 0 || looksCalm) {
            let a: Float = faceBaseline.sampleCount == 0 ? 1.0 : 0.18
            faceBaseline.mouthWidthIOD = faceBaseline.mouthWidthIOD * (1 - a) + mouthW * a
            faceBaseline.mouthHalfRightIOD = faceBaseline.mouthHalfRightIOD * (1 - a) + halfRightW * a
            faceBaseline.mouthHalfLeftIOD = faceBaseline.mouthHalfLeftIOD * (1 - a) + halfLeftW * a
            faceBaseline.outerHeightIOD = faceBaseline.outerHeightIOD * (1 - a) + outerH * a
            faceBaseline.innerHeightIOD = faceBaseline.innerHeightIOD * (1 - a) + innerH * a
            faceBaseline.cornerRightRelY = faceBaseline.cornerRightRelY * (1 - a) + rightCornerRelY * a
            faceBaseline.cornerLeftRelY = faceBaseline.cornerLeftRelY * (1 - a) + leftCornerRelY * a
            faceBaseline.upperLipToNoseIOD = faceBaseline.upperLipToNoseIOD * (1 - a) + upperLipDistFromNose * a
            faceBaseline.lowerLipToNoseIOD = faceBaseline.lowerLipToNoseIOD * (1 - a) + lowerLipDistFromNose * a
            faceBaseline.mouthCenterOffsetX = faceBaseline.mouthCenterOffsetX * (1 - a) + (mouthCenterX - noseMidX) * a
            faceBaseline.sampleCount += 1
            if faceBaseline.sampleCount >= 8 {
                faceBaseline.calibrated = true
            }
        }

        let b = faceBaseline

        // 1. JawOpen: inner aperture delta + outer height stretch in rigid IOD units (strong, full 0..1 range!)
        let innerDelta = max(0.0, innerH - max(0.025, b.innerHeightIOD + 0.015))
        let outerStretch = max(0.0, outerH - b.outerHeightIOD - 0.025)
        let jawOpen = clamp01(((innerDelta / 0.28) * 0.80 + (outerStretch / 0.34) * 0.40) * gain)

        // 2. JawLeft / JawRight: horizontal shift of mouth center relative to neutral nose midline
        let jawShiftX = (mouthCenterX - noseMidX) - b.mouthCenterOffsetX
        let jawLeft = clamp01(((jawShiftX - 0.030) / 0.13) * gain)
        let jawRight = clamp01(((-jawShiftX - 0.030) / 0.13) * gain)

        // 3. Smile (MouthCornerPull R/L): combine per-side width expansion + roll-corrected upward corner lift.
        //    Compensate perspective pitch distortion: tilting head up/down foreshortens vertical corner-to-midY
        //    distance and makes corners appear artificially lifted, so raise deadband proportionally to |headPitchNorm|.
        let pitchAbs = abs(headPitchNorm)
        let pitchSmileDeadband: Float = 0.025 * pitchAbs
        let pitchLiftDeadband: Float = 0.026 * pitchAbs

        let totalWidthGain = max(0.0, (mouthW - b.mouthWidthIOD) / max(0.15, b.mouthWidthIOD) - pitchSmileDeadband)
        let rightWidthGain = max(0.0, (halfRightW - b.mouthHalfRightIOD) / max(0.08, b.mouthHalfRightIOD) - pitchSmileDeadband)
        let leftWidthGain = max(0.0, (halfLeftW - b.mouthHalfLeftIOD) / max(0.08, b.mouthHalfLeftIOD) - pitchSmileDeadband)

        let rightLift = max(0.0, rightCornerRelY - b.cornerRightRelY - 0.012 - pitchLiftDeadband)
        let leftLift = max(0.0, leftCornerRelY - b.cornerLeftRelY - 0.012 - pitchLiftDeadband)

        // Require actual width expansion OR strong corner lift so pure perspective pitch never creates a ghost smile
        let pitchAtten: Float = 1.0 - 0.35 * min(1.0, pitchAbs)
        let rawSmileR = clamp01(((rightWidthGain * 3.4) + (totalWidthGain * 1.4) + (rightLift * 7.5)) * gain * pitchAtten)
        let rawSmileL = clamp01(((leftWidthGain * 3.4) + (totalWidthGain * 1.4) + (leftLift * 7.5)) * gain * pitchAtten)
        // Stabilize mild 2D landmark noise between sides when both sides are smiling together
        let avgSmile = 0.5 * (rawSmileR + rawSmileL)
        let smileR = (rawSmileR > 0.12 && rawSmileL > 0.12) ? (rawSmileR * 0.65 + avgSmile * 0.35) : rawSmileR
        let smileL = (rawSmileR > 0.12 && rawSmileL > 0.12) ? (rawSmileL * 0.65 + avgSmile * 0.35) : rawSmileL

        // 4. Frown (MouthFrown R/L): downward corner drop relative to neutral, suppressed during wide jaw-open speech
        let frownGate: Float = jawOpen > 0.45 ? max(0.0, 1.0 - (jawOpen - 0.45) * 2.5) : 1.0
        let rightDrop = max(0.0, b.cornerRightRelY - rightCornerRelY - 0.014)
        let leftDrop = max(0.0, b.cornerLeftRelY - leftCornerRelY - 0.014)
        let frownR = clamp01((rightDrop * 10.0) * gain * frownGate * (1.0 - smileR * 0.8))
        let frownL = clamp01((leftDrop * 10.0) * gain * frownGate * (1.0 - smileL * 0.8))

        // 5. LipPucker (narrowed mouth with closed/nearly-closed lips) & LipFunnel (O-shape while speaking/open)
        let widthNarrow = max(0.0, (b.mouthWidthIOD - mouthW) / max(0.15, b.mouthWidthIOD))
        let aspectRatio = outerH / max(0.10, mouthW)
        let baseAspect = b.outerHeightIOD / max(0.10, b.mouthWidthIOD)
        let aspectGain = max(0.0, aspectRatio - baseAspect - 0.06)

        let pucker = clamp01(((widthNarrow * 4.2) + (aspectGain * 0.9)) * gain * max(0.0, 1.0 - jawOpen * 1.15))
        let funnel = clamp01(((widthNarrow * 2.6) + (aspectGain * 1.8)) * gain * clamp01((jawOpen - 0.08) * 3.0))

        // 6. MouthPress & MouthClosed: lips compressed thinner than neutral while aperture is closed
        let lipCompress = max(0.0, (b.outerHeightIOD - outerH - 0.018) / max(0.08, b.outerHeightIOD))
        let mouthPress = clamp01((lipCompress * 3.8) * gain * (1.0 - jawOpen * 2.0))
        let mouthClosed = clamp01(mouthPress * 0.85)

        // 7. Upper lip raise & lower lip drop relative to neutral nose anchor
        let upperUp = clamp01(((b.upperLipToNoseIOD - upperLipDistFromNose - 0.015) / 0.085) * gain)
        let lowerDown = clamp01(((lowerLipDistFromNose - b.lowerLipToNoseIOD - 0.025) / 0.24) * gain)

        // 8. MouthStretch (wide open horizontal stretch) & CheekSquint (coupled with strong smiles)
        let stretchR = clamp01(((rightWidthGain * 2.6) * clamp01(jawOpen * 1.8 + 0.25)) * gain)
        let stretchL = clamp01(((leftWidthGain * 2.6) * clamp01(jawOpen * 1.8 + 0.25)) * gain)
        let cheekSquintR = clamp01(smileR * 0.72)
        let cheekSquintL = clamp01(smileL * 0.72)

        ue[UEKey.jawOpen.rawValue] = jawOpen
        ue[UEKey.jawLeft.rawValue] = jawLeft
        ue[UEKey.jawRight.rawValue] = jawRight
        ue[UEKey.mouthClosed.rawValue] = mouthClosed
        ue[UEKey.mouthPressRight.rawValue] = mouthPress
        ue[UEKey.mouthPressLeft.rawValue] = mouthPress
        ue[UEKey.mouthCornerPullRight.rawValue] = smileR
        ue[UEKey.mouthCornerPullLeft.rawValue] = smileL
        ue[UEKey.mouthFrownRight.rawValue] = frownR
        ue[UEKey.mouthFrownLeft.rawValue] = frownL
        ue[UEKey.mouthStretchRight.rawValue] = stretchR
        ue[UEKey.mouthStretchLeft.rawValue] = stretchL
        ue[UEKey.lipPuckerUpperRight.rawValue] = pucker
        ue[UEKey.lipPuckerUpperLeft.rawValue] = pucker
        ue[UEKey.lipPuckerLowerRight.rawValue] = pucker
        ue[UEKey.lipPuckerLowerLeft.rawValue] = pucker
        ue[UEKey.lipFunnelUpperRight.rawValue] = funnel
        ue[UEKey.lipFunnelUpperLeft.rawValue] = funnel
        ue[UEKey.lipFunnelLowerRight.rawValue] = funnel
        ue[UEKey.lipFunnelLowerLeft.rawValue] = funnel
        ue[UEKey.mouthUpperUpRight.rawValue] = clamp01(upperUp + smileR * 0.22)
        ue[UEKey.mouthUpperUpLeft.rawValue] = clamp01(upperUp + smileL * 0.22)
        ue[UEKey.mouthLowerDownRight.rawValue] = clamp01(lowerDown * 0.85 + jawOpen * 0.25)
        ue[UEKey.mouthLowerDownLeft.rawValue] = clamp01(lowerDown * 0.85 + jawOpen * 0.25)
        ue[UEKey.cheekSquintRight.rawValue] = cheekSquintR
        ue[UEKey.cheekSquintLeft.rawValue] = cheekSquintL
        ue[UEKey.mouthDimpleRight.rawValue] = clamp01(smileR * 0.35 + mouthPress * 0.25)
        ue[UEKey.mouthDimpleLeft.rawValue] = clamp01(smileL * 0.35 + mouthPress * 0.25)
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
