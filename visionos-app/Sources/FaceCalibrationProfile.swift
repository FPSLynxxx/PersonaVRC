import Foundation

/// Guided per-side calibration steps for eliminating natural facial asymmetry,
/// uneven eye height, contralateral wink squint, and per-user dynamic range differences.
public enum CalibrationStep: Int, CaseIterable, Sendable {
    case neutral = 0
    case eyesClosed = 1
    case winkRight = 2
    case winkLeft = 3
    case bigSmile = 4
    case jawAndBrows = 5
    case pucker = 6

    public var title: String {
        switch self {
        case .neutral: return "Step 1/7 — Relaxed Neutral"
        case .eyesClosed: return "Step 2/7 — Both Eyes Shut"
        case .winkRight: return "Step 3/7 — Wink Right Eye"
        case .winkLeft: return "Step 4/7 — Wink Left Eye"
        case .bigSmile: return "Step 5/7 — Full Symmetric Smile"
        case .jawAndBrows: return "Step 6/7 — Jaw Open + Brows Up"
        case .pucker: return "Step 7/7 — Tight Pucker (OOO)"
        }
    }

    public var instruction: String {
        switch self {
        case .neutral: return "Relax your face completely and look straight at the center."
        case .eyesClosed: return "Close both eyes firmly (comfortable full blink)."
        case .winkRight: return "Close ONLY your anatomical RIGHT eye; keep your left eye relaxed."
        case .winkLeft: return "Close ONLY your anatomical LEFT eye; keep your right eye relaxed."
        case .bigSmile: return "Hold a big, even smile at comfortable 100% effort."
        case .jawAndBrows: return "Open your jaw wide and raise both eyebrows high."
        case .pucker: return "Push your lips forward into a tight 'OOO' / kiss shape."
        }
    }

    public var next: CalibrationStep? {
        CalibrationStep(rawValue: rawValue + 1)
    }
}

/// Smart Symmetry Assist level: gently equalizes mild noise/weak-side lag when |L - R| is small,
/// while dropping smoothly to 0% blend on intentional smirks, winks, and single-brow raises.
public enum SymmetryAssistLevel: Int, CaseIterable, Sendable {
    case off = 0
    case balanced = 35
    case smooth = 65

    public var blendWeight: Float {
        switch self {
        case .off: return 0.0
        case .balanced: return 0.35
        case .smooth: return 0.65
        }
    }

    public var label: String {
        switch self {
        case .off: return "Sym: Off"
        case .balanced: return "Sym: 35%"
        case .smooth: return "Sym: 65%"
        }
    }

    public func next() -> SymmetryAssistLevel {
        let all = Self.allCases
        let idx = all.firstIndex(of: self) ?? 0
        return all[(idx + 1) % all.count]
    }
}

/// Persistent per-user anatomical calibration profile covering resting neutral floors,
/// per-side 100% effort ceilings, anatomical eye-height roll offset, and contralateral wink coupling.
public struct FaceCalibrationProfile: Codable, Sendable {
    public var isCustomCalibrated: Bool = false
    public var neutralSampleCount: Int = 0

    // Resting eye geometry (independent Left & Right!)
    public var neutralEyeLineAngleRad: Float = 0.0
    public var openEARRight: Float = 0.29
    public var openEARLeft: Float = 0.29
    public var closedEARRight: Float = 0.09
    public var closedEARLeft: Float = 0.09
    public var pupilRelXRight: Float = 0.0
    public var pupilRelXLeft: Float = 0.0
    public var pupilRelYRight: Float = 0.0
    public var pupilRelYLeft: Float = 0.0

    // Learned contralateral sympathetic wink coupling (how much open eye's openRatio drops on wink)
    public var winkCouplingRtoL: Float = 0.24
    public var winkCouplingLtoR: Float = 0.24

    // Smile -> Eye EAR narrowing factor (Duchenne cheek squint decoupling)
    public var smileEARFactor: Float = 0.24

    // Resting face & mouth baseline in rigid IOD units
    public var noseTipY: Float = -0.48
    public var mouthWidthIOD: Float = 0.76
    public var mouthHalfRightIOD: Float = 0.38
    public var mouthHalfLeftIOD: Float = 0.38
    public var outerHeightIOD: Float = 0.24
    public var innerHeightIOD: Float = 0.02
    public var cornerRightRelY: Float = 0.0
    public var cornerLeftRelY: Float = 0.0
    public var upperLipToNoseIOD: Float = 0.48
    public var lowerLipToNoseIOD: Float = 0.72
    public var mouthCenterOffsetX: Float = 0.0
    public var browGapRightIOD: Float = 0.30
    public var browGapLeftIOD: Float = 0.30

    // Bundle B baselines: lower cheek silhouette width & visible lip band thickness in IOD units
    public var cheekWidthIOD: Float = 1.62
    public var upperLipBandIOD: Float = 0.10
    public var lowerLipBandIOD: Float = 0.12

    // Independent per-side 100% effort ceilings (normalizes weaker side to match stronger side!)
    public var smilePeakRight: Float = 0.32
    public var smilePeakLeft: Float = 0.32
    public var jawOpenPeakIOD: Float = 0.34
    public var puckerNarrowPeak: Float = 0.24
    public var browUpPeakRight: Float = 0.12
    public var browUpPeakLeft: Float = 0.12

    public static let defaults = FaceCalibrationProfile()
    private static let storageKey = "PersonaVRC.FaceCalibrationProfile.v1"

    public static func load() -> FaceCalibrationProfile {
        guard let data = UserDefaults.standard.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(FaceCalibrationProfile.self, from: data) else {
            return .defaults
        }
        return decoded
    }

    public func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.storageKey)
        }
    }

    public static func clearSaved() {
        UserDefaults.standard.removeObject(forKey: storageKey)
    }
}
