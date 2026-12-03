import ARKit
import AVKit
import RealityKit
import SwiftUI
import simd

/// Selectable Persona `.cameraAnchor` lock strategies inside `ImmersiveProbeView`.
public enum PersonaAnchorMode: String, CaseIterable, Sendable {
    case headFlipper = "Head + Flipper"
    case headPitchOverdrive = "Head + Pitch 1.5x"
    case headStatic = "Head Static"

    public func next() -> PersonaAnchorMode {
        let all = Self.allCases
        let idx = all.firstIndex(of: self) ?? 0
        return all[(idx + 1) % all.count]
    }
}

/// RealityKit ImmersiveSpace probe with a strict single-anchor `AnchorEntity(.head)` Persona lock:
/// - Mounts `.cameraAnchor(isActive:)` directly under `AnchorEntity(.head)` at `(0, 0, -0.80)` so
///   it locks to head yaw, pitch, and roll at 90 Hz from frame 0 with zero `ARKitSession` delay.
/// - Applies ALVR's 2-tick `isEnabled` toggle (`Head + Flipper`) or `1.5x` vertical pitch overdrive
///   to defeat Apple's FaceTime camera-lag spring and test vertical pitch clamping live.
/// - Displays live Persona camera preview + exact `Face Yaw / Pitch / Roll (°)` degrees on the HUD!
public struct ImmersiveProbeView: View {
    let coordinator: TrackingCoordinator
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace

    @State private var anchorDriver = PersonaAnchorDriver()
    @State private var anchorArmed: Bool = false
    @State private var anchorMode: PersonaAnchorMode = .headFlipper

    public init(coordinator: TrackingCoordinator) {
        self.coordinator = coordinator
    }

    public var body: some View {
        RealityView { content, attachments in
            // 1. Room-anchored spatial HUD at comfortable 1.45 m viewing distance (visionOS HIG)
            let hudRoot = AnchorEntity(world: SIMD3<Float>(0, 1.38, -1.45))
            if let hud = attachments.entity(for: "probe-hud") {
                hud.position = SIMD3<Float>(0, 0, 0)
                hudRoot.addChild(hud)
            }
            content.add(hudRoot)

            // 2. Rigid 90 Hz head-locked `.cameraAnchor` directly under `AnchorEntity(.head)`!
            //    No opacity-zero hack (avoids SwiftUI/RealityKit culling of cameraAnchor registration).
            let headAnchor = AnchorEntity(.head)
            headAnchor.name = "persona_head_anchor"
            if let camAnchorEnt = attachments.entity(for: "persona_camera") {
                camAnchorEnt.name = "persona_camera_ent"
                camAnchorEnt.position = SIMD3<Float>(0, 0, -0.80)
                camAnchorEnt.isEnabled = true
                headAnchor.addChild(camAnchorEnt)
                anchorDriver.attach(entity: camAnchorEnt, scene: content, coordinator: coordinator)
            }
            content.add(headAnchor)
        } attachments: {
            Attachment(id: "persona_camera") {
                Text(" ")
                    .frame(width: 40, height: 40)
                    .cameraAnchor(isActive: anchorArmed)
            }
            Attachment(id: "probe-hud") {
                ImmersiveProbeHUDCard(
                    coordinator: coordinator,
                    anchorMode: anchorMode,
                    onCycleMode: {
                        anchorMode = anchorMode.next()
                        anchorDriver.setMode(anchorMode)
                    },
                    onCalibrateNeutral: {
                        coordinator.calibrateNeutralFace()
                    },
                    onExit: {
                        Task {
                            anchorArmed = false
                            await dismissImmersiveSpace()
                        }
                    }
                )
            }
        }
        .task {
            // Delay arming by 60 ms so DashboardView's anchor is 100% released first (single-anchor rule)
            try? await Task.sleep(for: .milliseconds(60))
            guard !Task.isCancelled else { return }
            anchorArmed = true
            anchorDriver.setMode(anchorMode)
            await runFreshWorldTrackingSession()
        }
        .onDisappear {
            anchorArmed = false
            anchorDriver.detach()
            coordinator.detachWorldTrackingForImmersive()
        }
    }

    @MainActor
    private func runFreshWorldTrackingSession() async {
        coordinator.immersiveProbeOpen = true
        guard WorldTrackingProvider.isSupported else { return }

        var activeSession: ARKitSession? = nil
        var activeProvider: WorldTrackingProvider? = nil
        for attempt in 0..<3 {
            let delayMs = attempt == 0 ? 180 : 350
            try? await Task.sleep(for: .milliseconds(delayMs))
            guard !Task.isCancelled else { return }

            let session = ARKitSession()
            let provider = WorldTrackingProvider()
            do {
                try await session.run([provider])
                for _ in 0..<25 {
                    if Task.isCancelled {
                        session.stop()
                        return
                    }
                    if provider.state == .running { break }
                    try? await Task.sleep(for: .milliseconds(40))
                }
                if provider.state == .running {
                    activeSession = session
                    activeProvider = provider
                    break
                } else {
                    session.stop()
                }
            } catch {
                session.stop()
            }
        }

        guard let session = activeSession, let provider = activeProvider else { return }
        coordinator.attachWorldTrackingForImmersive(provider)
        defer {
            coordinator.detachWorldTrackingForImmersive()
            session.stop()
        }

        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(250))
        }
    }
}

/// Drives the head-locked `.cameraAnchor` entity at 90 Hz via `SceneEvents.Update` with zero SwiftUI churn.
private final class PersonaAnchorDriver {
    private var updateSub: EventSubscription?
    private weak var cameraAnchorEntity: Entity?
    private var flipperIdx: Int = 0
    private var flipperState: Bool = true
    private var mode: PersonaAnchorMode = .headFlipper

    func setMode(_ newMode: PersonaAnchorMode) {
        self.mode = newMode
        if newMode == .headStatic {
            cameraAnchorEntity?.isEnabled = true
            cameraAnchorEntity?.position = SIMD3<Float>(0, 0, -0.80)
        }
    }

    func attach(entity: Entity, scene content: RealityViewContent, coordinator: TrackingCoordinator) {
        self.cameraAnchorEntity = entity
        updateSub?.cancel()
        updateSub = content.subscribe(to: SceneEvents.Update.self) { [weak self] _ in
            guard let self, let ent = self.cameraAnchorEntity else { return }
            switch self.mode {
            case .headStatic:
                ent.position = SIMD3<Float>(0, 0, -0.80)
                ent.isEnabled = true
            case .headFlipper:
                ent.position = SIMD3<Float>(0, 0, -0.80)
                ent.isEnabled = self.flipperState
                self.flipperIdx += 1
                if self.flipperIdx % 2 == 0 {
                    self.flipperState.toggle()
                }
            case .headPitchOverdrive:
                // Exaggerate vertical anchor offset by +0.5x of physical head pitch to counter Apple's
                // internal gravity-leveled Persona pitch damping when looking up/down!
                let pitchDeg = coordinator.telemetryPitchEstimate()
                let extraRad = (pitchDeg * 0.50) * (Float.pi / 180.0)
                let dist: Float = 0.80
                let dy = sin(extraRad) * dist
                let dz = -cos(extraRad) * dist
                ent.position = SIMD3<Float>(0, dy, dz)
                ent.orientation = simd_quatf(angle: extraRad, axis: SIMD3<Float>(1, 0, 0))

                ent.isEnabled = self.flipperState
                self.flipperIdx += 1
                if self.flipperIdx % 2 == 0 {
                    self.flipperState.toggle()
                }
            }
        }
    }

    func detach() {
        updateSub?.cancel()
        updateSub = nil
        cameraAnchorEntity = nil
    }
}

private extension TrackingCoordinator {
    /// Non-isolated head pitch readout in degrees from the 90 Hz head transform.
    nonisolated func telemetryPitchEstimate() -> Float {
        guard let m = latestHeadTransform() else { return 0 }
        let fwd = SIMD3<Float>(-m.columns.2.x, -m.columns.2.y, -m.columns.2.z)
        let horizLen = max(0.001, hypot(fwd.x, fwd.z))
        return atan2(fwd.y, horizLen) * (180.0 / Float.pi)
    }
}

/// Separate view observing `coordinator` inside the RealityView attachment so the outer
/// `RealityView` closure never re-evaluates on telemetry ticks.
private struct ImmersiveProbeHUDCard: View {
    @ObservedObject var coordinator: TrackingCoordinator
    let anchorMode: PersonaAnchorMode
    let onCycleMode: () -> Void
    let onCalibrateNeutral: () -> Void
    let onExit: () -> Void

    var body: some View {
        let t = coordinator.telemetry
        VStack(spacing: 14) {
            HStack(spacing: 12) {
                Image(systemName: "visionpro")
                    .font(.title3)
                    .foregroundStyle(Color.cyan)
                Text("Front-On Persona Camera Lab")
                    .font(.headline)
                Spacer()
                Text(t.capture.captureFPS > 1.0 ? "PERSONA LIVE" : (t.capture.isInterrupted ? "INTERRUPTED" : "PAUSED"))
                    .font(.caption.bold().monospaced())
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(
                        (t.capture.captureFPS > 1.0 ? Color.green : Color.orange).opacity(0.25),
                        in: Capsule()
                    )
                    .foregroundStyle(t.capture.captureFPS > 1.0 ? Color.green : Color.orange)
            }

            HStack(spacing: 16) {
                // Live Persona preview right inside ImmersiveSpace so you can see front-on lock in 360°!
                ZStack {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color.black.opacity(0.35))
                        .frame(width: 170, height: 128)
                    if let cg = coordinator.previewImage {
                        Image(decorative: cg, scale: 1.0)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 170, height: 128)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    } else {
                        Text("No Feed")
                            .font(.caption)
                            .foregroundStyle(Color.secondary)
                    }
                }

                VStack(spacing: 10) {
                    HStack(spacing: 10) {
                        statTile("Face Yaw", String(format: "%+.1f°", t.capture.faceYawDeg))
                        statTile("Face Pitch", String(format: "%+.1f°", t.capture.facePitchDeg))
                        statTile("Face Roll", String(format: "%+.1f°", t.capture.faceRollDeg))
                    }
                    HStack(spacing: 10) {
                        statTile("Cam FPS", String(format: "%.1f", t.capture.captureFPS))
                        statTile("Head Pitch", String(format: "%+.1f°", t.headPitchDeg))
                        statTile("VOR ΔYaw", String(format: "%+.1f°", t.frame.vorDeltaYawDeg))
                    }
                }
            }

            HStack(spacing: 14) {
                Button(action: onCycleMode) {
                    Label("Anchor: \(anchorMode.rawValue)", systemImage: "camera.viewfinder")
                        .frame(minWidth: 235, minHeight: 46)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.cyan)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button(action: onCalibrateNeutral) {
                    Label("Calibrate Neutral", systemImage: "face.dashed")
                        .frame(minWidth: 180, minHeight: 46)
                }
                .buttonStyle(.bordered)
                .tint(Color.mint)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button(action: onExit) {
                    Label("Exit", systemImage: "xmark.circle.fill")
                        .frame(minWidth: 110, minHeight: 46)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.red)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)
            }
        }
        .padding(22)
        .frame(width: 720)
        .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))
    }

    private func statTile(_ title: String, _ value: String) -> some View {
        VStack(spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(Color.secondary)
            Text(value)
                .font(.subheadline.bold().monospacedDigit())
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}
