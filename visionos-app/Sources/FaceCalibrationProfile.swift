import Foundation

/// Directional gaze target alignment during guided hands-free calibration.
public enum CalibrationTargetPosition: Sendable {
    case center
    case right
    case left
    case top
    case bottom
}

/// Guided hands-free calibration steps (saved to `UserDefaults`).
/// Covers resting neutral + anatomical bite baseline, 4-direction per-eye extreme gaze range,
/// bilateral/unilateral blink floors, closed-vs-teeth smile separation, tongue chroma, and pucker.
public enum CalibrationStep: Int, CaseIterable, Sendable {
    case neutral = 0
    case lookRight = 1
    case lookLeft = 2
    case lookUp = 3
    case lookDown = 4
    case eyesClosed = 5
    case winkRight = 6
    case winkLeft = 7
    case closedSmile = 8
    case teethSmile = 9
    case jawAndBrows = 10
    case tongueOut = 11
    case pucker = 12
    case cheekPuff = 13

    public static let gazeOnlySteps: [CalibrationStep] = [
        .neutral, .lookRight, .lookLeft, .lookUp, .lookDown
    ]

    public var targetPosition: CalibrationTargetPosition {
        switch self {
        case .lookRight: return .right
        case .lookLeft: return .left
        case .lookUp: return .top
        case .lookDown: return .bottom
        default: return .center
        }
    }

    public var isFastGazeStep: Bool {
        switch self {
        case .lookRight, .lookLeft, .lookUp, .lookDown: return true
        default: return false
        }
    }

    public var title: String {
        switch self {
        case .neutral: return "Step 1/14 — Relaxed Neutral & Bite Baseline"
        case .lookRight: return "Step 2/14 — Look Far RIGHT (Eyes Only)"
        case .lookLeft: return "Step 3/14 — Look Far LEFT (Eyes Only)"
        case .lookUp: return "Step 4/14 — Look Far UP (Eyes Only)"
        case .lookDown: return "Step 5/14 — Look Far DOWN (Eyes Only)"
        case .eyesClosed: return "Step 6/14 — Both Eyes Shut"
        case .winkRight: return "Step 7/14 — Wink Right Eye"
        case .winkLeft: return "Step 8/14 — Wink Left Eye"
        case .closedSmile: return "Step 9/14 — Closed-Lip Smile"
        case .teethSmile: return "Step 10/14 — Big Smile With Teeth"
        case .jawAndBrows: return "Step 11/14 — Jaw Wide + Brows Up (Tongue IN)"
        case .tongueOut: return "Step 12/14 — Stick Tongue Out"
        case .pucker: return "Step 13/14 — Tight Pucker (OOO)"
        case .cheekPuff: return "Step 14/14 — Puff Both Cheeks"
        }
    }

    public var shortTitle: String {
        switch self {
        case .neutral: return "Neutral & Bite"
        case .lookRight: return "Look Right"
        case .lookLeft: return "Look Left"
        case .lookUp: return "Look Up"
        case .lookDown: return "Look Down"
        case .eyesClosed: return "Eyes Shut"
        case .winkRight: return "Wink Right"
        case .winkLeft: return "Wink Left"
        case .closedSmile: return "Closed Smile"
        case .teethSmile: return "Teeth Smile"
        case .jawAndBrows: return "Jaw + Brows"
        case .tongueOut: return "Tongue Out"
        case .pucker: return "Pucker (OOO)"
        case .cheekPuff: return "Cheek Puff"
        }
    }

    public var instruction: String {
        switch self {
        case .neutral: return "Relax your jaw, lips, and resting bite completely. Look dead-center at the dot."
        case .lookRight: return "Keep your HEAD straight — move ONLY your eyes to the RIGHT target dot!"
        case .lookLeft: return "Keep your HEAD straight — move ONLY your eyes to the LEFT target dot!"
        case .lookUp: return "Keep your HEAD straight — look UP as far as comfortable at the TOP dot!"
        case .lookDown: return "Keep your HEAD straight — look DOWN as far as comfortable at the BOTTOM dot!"
        case .eyesClosed: return "Close both eyes firmly (listen for the chime to reopen)."
        case .winkRight: return "Close ONLY your anatomical RIGHT eye; keep your left eye open at the dot."
        case .winkLeft: return "Close ONLY your anatomical LEFT eye; keep your right eye open at the dot."
        case .closedSmile: return "Smile wide with your LIPS CLOSED (no teeth showing)."
        case .teethSmile: return "Give a big, full smile SHOWING YOUR TEETH."
        case .jawAndBrows: return "Open your jaw wide (keep tongue IN) and raise both eyebrows high."
        case .tongueOut: return "Open your mouth and stick your TONGUE OUT clearly."
        case .pucker: return "Push your lips forward into a tight 'OOO' / kiss shape."
        case .cheekPuff: return "Fill BOTH cheeks full of air with your lips sealed."
        }
    }

    public var next: CalibrationStep? {
        CalibrationStep(rawValue: rawValue + 1)
    }
}

/// One-tap VRChat avatar expressiveness presets (Realistic vs Balanced vs Anime/Expressive).
public enum AvatarPreset: String, CaseIterable, Sendable {
    case realistic = "Preset: Subtle"
    case balanced = "Preset: Balanced"
    case expressive = "Preset: Expressive"

    public var eyeGain: Float {
        switch self {
        case .realistic: return 1.00
        case .balanced: return 1.25
        case .expressive: return 1.60
        }
    }

    public var mouthGain: Float {
        switch self {
        case .realistic: return 1.00
        case .balanced: return 1.25
        case .expressive: return 1.60
        }
    }

    public var symmetry: SymmetryAssistLevel {
        switch self {
        case .realistic: return .balanced
        case .balanced: return .balanced
        case .expressive: return .smooth
        }
    }

    public func next() -> AvatarPreset {
        let all = Self.allCases
        let idx = all.firstIndex(of: self) ?? 0
        return all[(idx + 1) % all.count]
    }
}

/// Live anti-jitter smoothing level for the 90 Hz Oculomotor & Face Synthesizer.
public enum SmoothingLevel: Int, CaseIterable, Sendable {
    case low = 0
    case medium = 1
    case high = 2

    public var label: String {
        switch self {
        case .low: return "Smooth: Low"
        case .medium: return "Smooth: Med"
        case .high: return "Smooth: High"
        }
    }

    public var attackMinCutoff: Float {
        switch self {
        case .low: return 2.4
        case .medium: return 1.5
        case .high: return 0.95
        }
    }

    public var attackBeta: Float {
        switch self {
        case .low: return 0.35
        case .medium: return 0.18
        case .high: return 0.10
        }
    }

    public var releaseMinCutoff: Float {
        switch self {
        case .low: return 1.6
        case .medium: return 1.0
        case .high: return 0.65
        }
    }

    public var releaseBeta: Float {
        switch self {
        case .low: return 0.22
        case .medium: return 0.11
        case .high: return 0.06
        }
    }

    public var fixationCutoff: Float {
        switch self {
        case .low: return 0.55
        case .medium: return 0.35
        case .high: return 0.22
        }
    }

    public func next() -> SmoothingLevel {
        let all = Self.allCases
        let idx = all.firstIndex(of: self) ?? 0
        return all[(idx + 1) % all.count]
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

    // Per-Eye 4-Direction Extreme Gaze Calibration (signed deltas from neutral pupilRelX/Y)
    // Sign-proof: each eye maps its own personal 100% extreme in each direction to full +/-32° / +/-28°!
    public var gazeCalibrated: Bool = false
    public var gazeRightDeltaXRight: Float = 0.55
    public var gazeRightDeltaXLeft: Float = 0.55
    public var gazeLeftDeltaXRight: Float = -0.55
    public var gazeLeftDeltaXLeft: Float = -0.55
    public var gazeUpDeltaYRight: Float = 0.42
    public var gazeUpDeltaYLeft: Float = 0.42
    public var gazeDownDeltaYRight: Float = -0.42
    public var gazeDownDeltaYLeft: Float = -0.42
    public var downGazeEARFactorRight: Float = 0.24
    public var downGazeEARFactorLeft: Float = 0.24

    // Cross-axis gaze coupling captured for free during Look Up/Down/Left/Right:
    // Cancels inward convergence when looking straight down/up & vertical tilt when looking sideways!
    public var gazeUpCrossXRight: Float = 0.0
    public var gazeUpCrossXLeft: Float = 0.0
    public var gazeDownCrossXRight: Float = 0.0
    public var gazeDownCrossXLeft: Float = 0.0
    public var gazeRightCrossYRight: Float = 0.0
    public var gazeRightCrossYLeft: Float = 0.0
    public var gazeLeftCrossYRight: Float = 0.0
    public var gazeLeftCrossYLeft: Float = 0.0

    // Hard unilateral wink open-eye floors: minimum openRatio the open eye drops to during a wink.
    // Above this floor during a unilateral wink, EyeClosed stays strictly 0.00!
    public var winkOpenFloorLeft: Float = 0.58
    public var winkOpenFloorRight: Float = 0.58

    // Smile -> Eye EAR narrowing factor (Duchenne cheek squint decoupling)
    public var smileEARFactor: Float = 0.26

    // Resting face, mouth & anatomical bite baseline in rigid IOD units
    public var noseTipY: Float = -0.48
    public var noseMidX: Float = 0.0
    public var mouthWidthIOD: Float = 0.76
    public var mouthHalfRightIOD: Float = 0.38
    public var mouthHalfLeftIOD: Float = 0.38
    public var outerHeightIOD: Float = 0.24
    public var innerHeightIOD: Float = 0.02
    public var cornerRightRelY: Float = 0.0
    public var cornerLeftRelY: Float = 0.0
    public var upperLipToNoseIOD: Float = 0.48
    public var lowerLipToNoseIOD: Float = 0.72
    public var chinToLowerLipIOD: Float = 0.44
    public var mouthCenterOffsetX: Float = 0.0
    public var browGapRightIOD: Float = 0.30
    public var browGapLeftIOD: Float = 0.30

    // Bundle B baselines: independent L/R buccal cheek widths, shading, lip bands, resting bite asym, tongue chroma
    public var cheekWidthIOD: Float = 1.62
    public var cheekHalfRightIOD: Float = 0.81
    public var cheekHalfLeftIOD: Float = 0.81
    public var cheekPuffPeakRight: Float = 0.085
    public var cheekPuffPeakLeft: Float = 0.085
    public var cheekShadeBaseRight: Float = 1.0
    public var cheekShadeBaseLeft: Float = 1.0
    public var upperLipBandIOD: Float = 0.10
    public var lowerLipBandIOD: Float = 0.12
    public var restingBiteAsym: Float = 0.0 // > +0.18 => overbite tendency (thin/tucked lower lip); < -0.18 => underbite tendency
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
    private static let storageKey = "PersonaVRC.FaceCalibrationProfile.v4"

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
