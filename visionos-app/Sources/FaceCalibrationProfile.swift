import Foundation

/// Guided hands-free dead-center calibration steps (saved to `UserDefaults`).
/// Eliminates natural asymmetry, uneven eye height, contralateral wink closure,
/// closed-vs-teeth smile ambiguity, and Persona tongue chroma thresholds.
public enum CalibrationStep: Int, CaseIterable, Sendable {
    case neutral = 0
    case eyesClosed = 1
    case winkRight = 2
    case winkLeft = 3
    case closedSmile = 4
    case teethSmile = 5
    case jawAndBrows = 6
    case tongueOut = 7
    case pucker = 8

    public var title: String {
        switch self {
        case .neutral: return "Step 1/9 — Relaxed Neutral"
        case .eyesClosed: return "Step 2/9 — Both Eyes Shut"
        case .winkRight: return "Step 3/9 — Wink Right Eye"
        case .winkLeft: return "Step 4/9 — Wink Left Eye"
        case .closedSmile: return "Step 5/9 — Closed-Lip Smile"
        case .teethSmile: return "Step 6/9 — Big Smile With Teeth"
        case .jawAndBrows: return "Step 7/9 — Jaw Wide + Brows Up (Tongue IN)"
        case .tongueOut: return "Step 8/9 — Stick Tongue Out"
        case .pucker: return "Step 9/9 — Tight Pucker (OOO)"
        }
    }

    public var instruction: String {
        switch self {
        case .neutral: return "Relax your face completely and look dead-center at the dot."
        case .eyesClosed: return "Close both eyes firmly (listen for the chime to reopen)."
        case .winkRight: return "Close ONLY your anatomical RIGHT eye; keep your left eye open at the dot."
        case .winkLeft: return "Close ONLY your anatomical LEFT eye; keep your right eye open at the dot."
        case .closedSmile: return "Smile wide with your LIPS CLOSED (no teeth showing)."
        case .teethSmile: return "Give a big, full smile SHOWING YOUR TEETH."
        case .jawAndBrows: return "Open your jaw wide (keep tongue IN) and raise both eyebrows high."
        case .tongueOut: return "Open your mouth and stick your TONGUE OUT clearly."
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
/// per-side 100% effort ceilings, anatomical eye-height roll offset, hard unilateral wink
/// open-eye floors, closed-vs-teeth smile separation, and Persona tongue chroma baselines.
public struct FaceCalibrationProfile: Codable, Sendable {
    public var isCustomCalibrated: Bool = false
    public var neutralSampleCount: Int = 0

    // Resting eye geometry (independent Left & Right)
    public var neutralEyeLineAngleRad: Float = 0.0
    public var openEARRight: Float = 0.29
    public var openEARLeft: Float = 0.29
    public var closedEARRight: Float = 0.09
    public var closedEARLeft: Float = 0.09
    public var pupilRelXRight: Float = 0.0
    public var pupilRelXLeft: Float = 0.0
    public var pupilRelYRight: Float = 0.0
    public var pupilRelYLeft: Float = 0.0

    // Hard unilateral wink open-eye floors: minimum openRatio the open eye drops to during a wink.
    // Above this floor during a unilateral wink, EyeClosed stays strictly 0.00!
    public var winkOpenFloorLeft: Float = 0.58
    public var winkOpenFloorRight: Float = 0.58

    // Smile -> Eye EAR narrowing factor (Duchenne cheek squint decoupling)
    public var smileEARFactor: Float = 0.26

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

    // Bundle B baselines: cheek contour width, lip band thickness, and tongue chroma ratio
    public var cheekWidthIOD: Float = 1.62
    public var upperLipBandIOD: Float = 0.10
    public var lowerLipBandIOD: Float = 0.12
    public var openMouthPinkFloor: Float = 0.12
    public var tongueOutPinkPeak: Float = 0.45

    // Independent per-side 100% effort ceilings (closed smile + teeth smile + jaw + brows + pucker)
    public var smilePeakRight: Float = 0.30
    public var smilePeakLeft: Float = 0.30
    public var teethSmileInnerH: Float = 0.11
    public var teethUpperLipLiftPeak: Float = 0.065
    public var teethLowerLipDropPeak: Float = 0.14
    public var jawOpenPeakIOD: Float = 0.34
    public var puckerNarrowPeak: Float = 0.24
    public var browUpPeakRight: Float = 0.12
    public var browUpPeakLeft: Float = 0.12

    public static let defaults = FaceCalibrationProfile()
    private static let storageKey = "PersonaVRC.FaceCalibrationProfile.v2"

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
