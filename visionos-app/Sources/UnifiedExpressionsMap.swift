import Foundation
import simd

/// Complete 102-byte zero-based VRChat `/tracking/face/v1` Unified Expressions payload map
/// matching Appendix A of the Vision Pro -> VRChat Event-Synthesized Face & Eye Tracking Spec.
public enum UEKey: Int, CaseIterable, Sendable {
    // 0..7: 90 Hz Gaze Synth
    case eyeLookOutRight = 0
    case eyeLookInRight = 1
    case eyeLookUpRight = 2
    case eyeLookDownRight = 3
    case eyeLookOutLeft = 4
    case eyeLookInLeft = 5
    case eyeLookUpLeft = 6
    case eyeLookDownLeft = 7

    // 8..9: 90 Hz BlinkLatch
    case eyeClosedRight = 8
    case eyeClosedLeft = 9

    // 10..13: Pupil dilation/constriction (Zero)
    case eyeDilationRight = 10
    case eyeDilationLeft = 11
    case eyeConstrictRight = 12
    case eyeConstrictLeft = 13

    // 14..25: Eyelids & Brows
    case eyeSquintRight = 14
    case eyeSquintLeft = 15
    case eyeWideRight = 16
    case eyeWideLeft = 17
    case browPinchRight = 18
    case browPinchLeft = 19
    case browLowererRight = 20
    case browLowererLeft = 21
    case browInnerUpRight = 22
    case browInnerUpLeft = 23
    case browOuterUpRight = 24
    case browOuterUpLeft = 25

    // 26..29: Nasal
    case nasalDilationRight = 26
    case nasalDilationLeft = 27
    case nasalConstrictRight = 28
    case nasalConstrictLeft = 29

    // 30..35: Cheeks
    case cheekSquintRight = 30
    case cheekSquintLeft = 31
    case cheekPuffRight = 32
    case cheekPuffLeft = 33
    case cheekSuckRight = 34
    case cheekSuckLeft = 35

    // 36..43: Jaw & MouthClosed
    case jawOpen = 36
    case jawRight = 37
    case jawLeft = 38
    case jawForward = 39
    case jawBackward = 40
    case jawClench = 41
    case jawMandibleRaise = 42
    case mouthClosed = 43

    // 44..57: Lip Suck / Funnel / Pucker
    case lipSuckUpperRight = 44
    case lipSuckUpperLeft = 45
    case lipSuckLowerRight = 46
    case lipSuckLowerLeft = 47
    case lipSuckCornerRight = 48
    case lipSuckCornerLeft = 49
    case lipFunnelUpperRight = 50
    case lipFunnelUpperLeft = 51
    case lipFunnelLowerRight = 52
    case lipFunnelLowerLeft = 53
    case lipPuckerUpperRight = 54
    case lipPuckerUpperLeft = 55
    case lipPuckerLowerRight = 56
    case lipPuckerLowerLeft = 57

    // 58..85: Mouth & Nose Sneer
    case mouthUpperUpRight = 58
    case mouthUpperUpLeft = 59
    case mouthUpperDeepenRight = 60
    case mouthUpperDeepenLeft = 61
    case noseSneerRight = 62
    case noseSneerLeft = 63
    case mouthLowerDownRight = 64
    case mouthLowerDownLeft = 65
    case mouthUpperRight = 66
    case mouthUpperLeft = 67
    case mouthLowerRight = 68
    case mouthLowerLeft = 69
    case mouthCornerPullRight = 70
    case mouthCornerPullLeft = 71
    case mouthCornerSlantRight = 72
    case mouthCornerSlantLeft = 73
    case mouthFrownRight = 74
    case mouthFrownLeft = 75
    case mouthStretchRight = 76
    case mouthStretchLeft = 77
    case mouthDimpleRight = 78
    case mouthDimpleLeft = 79
    case mouthRaiserUpper = 80
    case mouthRaiserLower = 81
    case mouthPressRight = 82
    case mouthPressLeft = 83
    case mouthTightenerRight = 84
    case mouthTightenerLeft = 85

    // 86..97: Tongue
    case tongueOut = 86
    case tongueUp = 87
    case tongueDown = 88
    case tongueRight = 89
    case tongueLeft = 90
    case tongueRoll = 91
    case tongueBendDown = 92
    case tongueCurlUp = 93
    case tongueSquish = 94
    case tongueFlat = 95
    case tongueTwistRight = 96
    case tongueTwistLeft = 97

    // 98..101: Soft Palate / Throat / Neck (Zero)
    case softPalateClose = 98
    case throatSwallow = 99
    case neckFlexRight = 100
    case neckFlexLeft = 101

    public static let payloadCount = 102
    public static let packetByteCount = 108

    public var displayName: String {
        switch self {
        case .eyeLookOutRight: return "EyeLookOutRight"
        case .eyeLookInRight: return "EyeLookInRight"
        case .eyeLookUpRight: return "EyeLookUpRight"
        case .eyeLookDownRight: return "EyeLookDownRight"
        case .eyeLookOutLeft: return "EyeLookOutLeft"
        case .eyeLookInLeft: return "EyeLookInLeft"
        case .eyeLookUpLeft: return "EyeLookUpLeft"
        case .eyeLookDownLeft: return "EyeLookDownLeft"
        case .eyeClosedRight: return "EyeClosedRight"
        case .eyeClosedLeft: return "EyeClosedLeft"
        case .eyeSquintRight: return "EyeSquintRight"
        case .eyeSquintLeft: return "EyeSquintLeft"
        case .eyeWideRight: return "EyeWideRight"
        case .eyeWideLeft: return "EyeWideLeft"
        case .browInnerUpRight: return "BrowInnerUpR"
        case .browInnerUpLeft: return "BrowInnerUpL"
        case .browOuterUpRight: return "BrowOuterUpR"
        case .browOuterUpLeft: return "BrowOuterUpL"
        case .browLowererRight: return "BrowLowererR"
        case .browLowererLeft: return "BrowLowererL"
        case .cheekSquintRight: return "CheekSquintR"
        case .cheekSquintLeft: return "CheekSquintL"
        case .cheekPuffRight: return "CheekPuffR"
        case .cheekPuffLeft: return "CheekPuffL"
        case .jawOpen: return "JawOpen"
        case .mouthClosed: return "MouthClosed"
        case .lipPuckerUpperRight: return "LipPuckerUpR"
        case .lipPuckerUpperLeft: return "LipPuckerUpL"
        case .lipFunnelUpperRight: return "LipFunnelUpR"
        case .lipFunnelUpperLeft: return "LipFunnelUpL"
        case .mouthCornerPullRight: return "SmileR"
        case .mouthCornerPullLeft: return "SmileL"
        case .mouthFrownRight: return "FrownR"
        case .mouthFrownLeft: return "FrownL"
        case .mouthPressRight: return "MouthPressR"
        case .mouthPressLeft: return "MouthPressL"
        case .tongueOut: return "TongueOut"
        default: return String(describing: self)
        }
    }
}

/// Bitmask stored in bytes [4..5] of the 108-byte UDP packet.
public struct TrackingStatusFlags: OptionSet, Sendable {
    public let rawValue: UInt16
    public init(rawValue: UInt16) { self.rawValue = rawValue }

    public static let faceValid = TrackingStatusFlags(rawValue: 1 << 0)
    public static let eyesValid = TrackingStatusFlags(rawValue: 1 << 1)
    public static let occluded = TrackingStatusFlags(rawValue: 1 << 2)
}

/// Explicit 64-element orthogonal basis -> 102-byte UE projection table.
/// Resolves the spec's 64 neural basis outputs cleanly into the 73 active non-gaze/non-blink
/// Appendix A slots (mirroring symmetric Persona shading channels such as CheekPuff).
public enum BasisProjection {
    public static let basisCount = 64

    /// Maps each of the 64 orthogonal basis indices to one or more Appendix A UEKey targets.
    public static let targets: [[UEKey]] = [
        // 0..11: Upper lids & Brows (12)
        [.eyeSquintRight], [.eyeSquintLeft],
        [.eyeWideRight], [.eyeWideLeft],
        [.browPinchRight], [.browPinchLeft],
        [.browLowererRight], [.browLowererLeft],
        [.browInnerUpRight], [.browInnerUpLeft],
        [.browOuterUpRight], [.browOuterUpLeft],
        // 12..15: Nasal & Cheeks (4 -> 7 slots; symmetric CheekPuff & NasalDilation)
        [.nasalDilationRight, .nasalDilationLeft],
        [.cheekSquintRight], [.cheekSquintLeft],
        [.cheekPuffRight, .cheekPuffLeft],
        // 16..22: Jaw & MouthClosed (7 -> 8 slots)
        [.jawOpen], [.jawRight], [.jawLeft], [.jawForward],
        [.jawBackward, .jawClench], [.jawMandibleRaise], [.mouthClosed],
        // 23..34: Lip Suck / Funnel / Pucker (12 -> 14 slots)
        [.lipSuckUpperRight], [.lipSuckUpperLeft],
        [.lipSuckLowerRight], [.lipSuckLowerLeft],
        [.lipSuckCornerRight, .lipSuckCornerLeft],
        [.lipFunnelUpperRight], [.lipFunnelUpperLeft],
        [.lipFunnelLowerRight], [.lipFunnelLowerLeft],
        [.lipPuckerUpperRight, .lipPuckerLowerRight],
        [.lipPuckerUpperLeft, .lipPuckerLowerLeft],
        [.mouthRaiserUpper],
        // 35..58: Mouth shapes & Nose Sneer (24 -> 27 slots)
        [.mouthUpperUpRight], [.mouthUpperUpLeft],
        [.mouthUpperDeepenRight], [.mouthUpperDeepenLeft],
        [.noseSneerRight], [.noseSneerLeft],
        [.mouthLowerDownRight], [.mouthLowerDownLeft],
        [.mouthUpperRight], [.mouthUpperLeft],
        [.mouthLowerRight], [.mouthLowerLeft],
        [.mouthCornerPullRight], [.mouthCornerPullLeft],
        [.mouthCornerSlantRight], [.mouthCornerSlantLeft],
        [.mouthFrownRight], [.mouthFrownLeft],
        [.mouthStretchRight], [.mouthStretchLeft],
        [.mouthDimpleRight], [.mouthDimpleLeft],
        [.mouthRaiserLower],
        [.mouthPressRight],
        // 59..63: Mouth press/tightener + Cardinal Tongue (5 -> 8 slots)
        [.mouthPressLeft],
        [.mouthTightenerRight, .mouthTightenerLeft],
        [.tongueOut],
        [.tongueUp, .tongueDown],
        [.tongueRight, .tongueLeft]
    ]

    /// Direct lookup for setting a specific UEKey inside a 64-basis array during Vision-landmark fallback.
    public static let keyToBasisIndex: [UEKey: Int] = {
        var map: [UEKey: Int] = [:]
        for (idx, keys) in targets.enumerated() {
            for k in keys where map[k] == nil {
                map[k] = idx
            }
        }
        return map
    }()
}

/// 30 Hz observation published from Loop A to Loop B across the triple buffer.
public struct Observation30Hz: Sendable {
    public var captureTimestamp: TimeInterval
    public var frameIndex: UInt64

    /// Binocular gaze angles in degrees (positive yaw = wearer's right, positive pitch = up).
    public var pitchRightDeg: Float
    public var yawRightDeg: Float
    public var pitchLeftDeg: Float
    public var yawLeftDeg: Float

    /// Heteroscedastic gaze uncertainty variance (sigma^2) for right/left eyes.
    public var gazeVariance: SIMD2<Float>

    /// Blink onset probability [0, 1] per eye.
    public var blinkProbRight: Float
    public var blinkProbLeft: Float

    /// Raw eye-closed estimate [0, 1] per eye for single-frame spike detection (>0.25).
    public var rawEyeClosedRight: Float
    public var rawEyeClosedLeft: Float

    /// 64 orthogonal anatomical basis weights [0, 1].
    public var basisWeights: [Float]

    /// Direct 102-channel override values (optional; used by live Vision landmark extractor).
    public var directUEOverrides: [Float]

    public var flags: TrackingStatusFlags
    public var lumaDelta: Float
    public var idleSkipped: Bool
    public var aneLatencyMs: Double

    public static let empty = Observation30Hz(
        captureTimestamp: 0,
        frameIndex: 0,
        pitchRightDeg: 0,
        yawRightDeg: 0,
        pitchLeftDeg: 0,
        yawLeftDeg: 0,
        gazeVariance: SIMD2<Float>(0.2, 0.2),
        blinkProbRight: 0,
        blinkProbLeft: 0,
        rawEyeClosedRight: 0,
        rawEyeClosedLeft: 0,
        basisWeights: Array(repeating: 0, count: BasisProjection.basisCount),
        directUEOverrides: Array(repeating: 0, count: UEKey.payloadCount),
        flags: [],
        lumaDelta: 0,
        idleSkipped: false,
        aneLatencyMs: 0
    )
}

/// Exact 108-byte UDP packet builder per Section 6.1:
///   [0..3]   UInt32 little-endian monotonic sequence number
///   [4..5]   UInt16 little-endian status bitmask
///   [6..107] UInt8[102] quantized Unified Expressions payload (round(clamp(v, 0, 1) * 255))
public enum Packet108Serializer {
    @inline(__always)
    public static func quantize(_ value: Float) -> UInt8 {
        let clamped = min(max(value, 0.0), 1.0)
        return UInt8((clamped * 255.0).rounded())
    }

    public static func pack(
        sequence: UInt32,
        flags: TrackingStatusFlags,
        ueWeights: [Float],
        into buffer: inout [UInt8]
    ) {
        if buffer.count != UEKey.packetByteCount {
            buffer = Array(repeating: 0, count: UEKey.packetByteCount)
        }
        let seqLE = sequence.littleEndian
        buffer[0] = UInt8(truncatingIfNeeded: seqLE)
        buffer[1] = UInt8(truncatingIfNeeded: seqLE >> 8)
        buffer[2] = UInt8(truncatingIfNeeded: seqLE >> 16)
        buffer[3] = UInt8(truncatingIfNeeded: seqLE >> 24)

        let flagsLE = flags.rawValue.littleEndian
        buffer[4] = UInt8(truncatingIfNeeded: flagsLE)
        buffer[5] = UInt8(truncatingIfNeeded: flagsLE >> 8)

        let count = min(ueWeights.count, UEKey.payloadCount)
        for i in 0..<count {
            buffer[6 + i] = quantize(ueWeights[i])
        }
        if count < UEKey.payloadCount {
            for i in count..<UEKey.payloadCount {
                buffer[6 + i] = 0
            }
        }
    }
}
