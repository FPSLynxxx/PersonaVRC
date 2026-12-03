import XCTest
@testable import PersonaVRC

final class PersonaVRCTests: XCTestCase {

    func testAppendixAOffsetsAndCount() {
        XCTAssertEqual(UEKey.allCases.count, 102)
        XCTAssertEqual(UEKey.eyeLookOutRight.rawValue, 0)
        XCTAssertEqual(UEKey.eyeClosedRight.rawValue, 8)
        XCTAssertEqual(UEKey.eyeClosedLeft.rawValue, 9)
        XCTAssertEqual(UEKey.jawOpen.rawValue, 36)
        XCTAssertEqual(UEKey.mouthClosed.rawValue, 43)
        XCTAssertEqual(UEKey.lipFunnelUpperLeft.rawValue, 51)
        XCTAssertEqual(UEKey.mouthCornerPullRight.rawValue, 70)
        XCTAssertEqual(UEKey.mouthPressRight.rawValue, 82)
        XCTAssertEqual(UEKey.tongueOut.rawValue, 86)
        XCTAssertEqual(UEKey.neckFlexLeft.rawValue, 101)
    }

    func testPacket108Serialization() {
        var weights = Array(repeating: Float(0), count: UEKey.payloadCount)
        weights[UEKey.jawOpen.rawValue] = 1.0
        weights[UEKey.eyeClosedRight.rawValue] = 0.5
        weights[UEKey.neckFlexLeft.rawValue] = -0.25 // clamps to 0

        var packet: [UInt8] = []
        Packet108Serializer.pack(
            sequence: 0x11223344,
            flags: [.faceValid, .eyesValid],
            ueWeights: weights,
            into: &packet
        )

        XCTAssertEqual(packet.count, 108)
        XCTAssertEqual(packet[0], 0x44)
        XCTAssertEqual(packet[1], 0x33)
        XCTAssertEqual(packet[2], 0x22)
        XCTAssertEqual(packet[3], 0x11)
        XCTAssertEqual(packet[4], 0x03)
        XCTAssertEqual(packet[5], 0x00)
        XCTAssertEqual(packet[6 + UEKey.jawOpen.rawValue], 255)
        XCTAssertEqual(packet[6 + UEKey.eyeClosedRight.rawValue], 128)
        XCTAssertEqual(packet[6 + UEKey.neckFlexLeft.rawValue], 0)
    }

    func testBinocularConjugateVergenceNeverDiverges() {
        // Divergent wall-eyed raw estimate (left looking left -10, right looking right +10 => YL - YR = -20)
        let res = OculomotorSynthesizer.solveBinocularConjugateVergence(
            yawRight: 10.0,
            pitchRight: 4.0,
            yawLeft: -10.0,
            pitchLeft: 8.0
        )
        XCTAssertEqual(res.convergence, 0.0, accuracy: 0.001)
        XCTAssertEqual(res.yawRight, res.yawLeft, accuracy: 0.001)
        XCTAssertEqual(res.pitchRight, 6.0, accuracy: 0.001)
        XCTAssertEqual(res.pitchLeft, 6.0, accuracy: 0.001)

        // Excessive convergence (YL - YR = 24 deg) clamps cleanly to 12 deg
        let conv = OculomotorSynthesizer.solveBinocularConjugateVergence(
            yawRight: -12.0,
            pitchRight: 0.0,
            yawLeft: 12.0,
            pitchLeft: 0.0
        )
        XCTAssertEqual(conv.convergence, 12.0, accuracy: 0.001)
        XCTAssertEqual(conv.yawLeft - conv.yawRight, 12.0, accuracy: 0.001)
    }

    func testBlinkLatchRollsBackPreBlinkDownwardEyeRoll() {
        let synth = OculomotorSynthesizer()

        // Frame t-1: clean horizontal gaze at pitch +5 deg
        var obs1 = Observation30Hz.empty
        obs1.captureTimestamp = 1.000
        obs1.pitchRightDeg = 5.0
        obs1.pitchLeftDeg = 5.0
        obs1.flags = [.faceValid, .eyesValid]
        _ = synth.step(observation: obs1, isFreshObservation: true, now: 1.000)

        // Frame t: blink onset with -20 deg downward eyelash artifact
        var obs2 = Observation30Hz.empty
        obs2.captureTimestamp = 1.033
        obs2.pitchRightDeg = -20.0
        obs2.pitchLeftDeg = -20.0
        obs2.blinkProbRight = 0.85
        obs2.blinkProbLeft = 0.85
        obs2.rawEyeClosedRight = 0.75
        obs2.rawEyeClosedLeft = 0.75
        obs2.flags = [.faceValid, .eyesValid]
        let out = synth.step(observation: obs2, isFreshObservation: true, now: 1.033)

        XCTAssertTrue(out.blinkLatchActive)
        XCTAssertEqual(out.state, .blinkLatch)
        // Rolled back to snapshot t-1 (+5 deg), NOT -20 deg!
        XCTAssertEqual(out.pitchRightDeg, 5.0, accuracy: 0.5)
        XCTAssertEqual(out.pitchLeftDeg, 5.0, accuracy: 0.5)
    }

    func testAsymmetricOneEuroFastAttackVsSmoothRelease() {
        var filter = AsymmetricOneEuroFilter()
        let dt: Float = 1.0 / 90.0

        _ = filter.filter(0.0, dt: dt)
        let afterAttack = filter.filter(1.0, dt: dt)

        // Reset to 1.0 and measure single-step release toward 0.0
        var releaseFilter = AsymmetricOneEuroFilter()
        _ = releaseFilter.filter(1.0, dt: dt)
        let afterRelease = releaseFilter.filter(0.0, dt: dt)

        let attackStep = afterAttack - 0.0
        let releaseStep = 1.0 - afterRelease
        XCTAssertGreaterThan(attackStep, releaseStep, "Rising attack must be faster than return-to-rest release")
    }

    func testPerEyeIndependentGazePreservesAsymmetricEyes() {
        let synth = OculomotorSynthesizer()
        synth.perEyeGazeEnabled = true

        var obs = Observation30Hz.empty
        obs.captureTimestamp = 1.0
        obs.yawRightDeg = -14.0
        obs.pitchRightDeg = 8.0
        obs.yawLeftDeg = 12.0
        obs.pitchLeftDeg = -6.0
        obs.flags = [.faceValid, .eyesValid]

        var out = SynthesizedFrame90Hz.empty
        for i in 0..<15 {
            out = synth.step(observation: obs, isFreshObservation: i == 0, now: 1.0 + Double(i) * (1.0 / 90.0))
        }
        // In per-eye mode, right & left pitches remain genuinely distinct (not averaged!)
        XCTAssertGreaterThan(out.pitchRightDeg, 2.0)
        XCTAssertLessThan(out.pitchLeftDeg, -1.0)
    }
}
