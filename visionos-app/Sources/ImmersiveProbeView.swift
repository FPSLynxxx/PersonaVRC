import ARKit
import AVKit
import RealityKit
import SwiftUI
import UIKit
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

/// RealityKit ImmersiveSpace probe with:
/// - Strict single-anchor `AnchorEntity(.head)` Persona lock (completely independent of the HUD!)
/// - Native visionOS-style bottom 3D grab bar to pinch-and-drag the HUD anywhere in 3D room space
/// - Auto-reopens the main Dashboard window cleanly on Exit or Digital Crown dismissal
public struct ImmersiveProbeView: View {
    let coordinator: TrackingCoordinator
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace
    @Environment(\.openWindow) private var openWindow

    @State private var anchorDriver = PersonaAnchorDriver()
    @State private var hudDragDriver = HUDDragDriver()
    @State private var anchorArmed: Bool = false
    @State private var anchorMode: PersonaAnchorMode = .headFlipper

    public init(coordinator: TrackingCoordinator) {
        self.coordinator = coordinator
    }

    public var body: some View {
        RealityView { content, attachments in
            // 1. Room-anchored spatial HUD spawned slightly off-center-left so dead center stays clear,
            //    with a native visionOS bottom 3D grab bar to drag anywhere in room space!
            let hudRoot = AnchorEntity(world: SIMD3<Float>(-0.36, 1.34, -1.45))
            hudRoot.orientation = simd_quatf(angle: 0.24, axis: SIMD3<Float>(0, 1, 0))

            if let hud = attachments.entity(for: "probe-hud") {
                hud.position = SIMD3<Float>(0, 0, 0)
                hudRoot.addChild(hud)
            }

            // Native visionOS bottom grab pill (below HUD, never overlapping SwiftUI buttons!)
            let grabBar = Self.makeBottomGrabBar()
            hudRoot.addChild(grabBar)

            content.add(hudRoot)
            hudDragDriver.attach(hudRoot: hudRoot, coordinator: coordinator)

            // 2. Rigid 90 Hz head-locked `.cameraAnchor` directly under `AnchorEntity(.head)`.
            //    Completely decoupled from `hudRoot` so moving the HUD NEVER moves the Persona camera!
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
                    live: coordinator.live,
                    previewStore: coordinator.previewStore,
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
        .gesture(
            DragGesture()
                .targetedToAnyEntity()
                .onChanged { value in
                    guard value.entity.name == "hud_grab_bar" else { return }
                    let delta = value.convert(value.translation3D, from: .local, to: .scene)
                    hudDragDriver.updateDrag(delta: delta)
                }
                .onEnded { value in
                    guard value.entity.name == "hud_grab_bar" else { return }
                    hudDragDriver.endDrag()
                }
        )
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
            hudDragDriver.detach()
            coordinator.detachWorldTrackingForImmersive()
            // Reopen the main Dashboard window ONLY if it was dismissed (never spawn a duplicate menu!)
            if !coordinator.mainWindowOpen {
                coordinator.mainWindowOpen = true
                openWindow(id: "main")
            }
        }
    }

    /// Builds a visionOS HIG bottom window grab pill (22 cm wide frosted bar, generous 3x gaze hitbox).
    private static func makeBottomGrabBar() -> ModelEntity {
        let visualMesh = MeshResource.generateBox(
            width: 0.22,
            height: 0.011,
            depth: 0.011,
            cornerRadius: 0.0055
        )
        var mat = UnlitMaterial(color: UIColor(white: 1.0, alpha: 0.65))
        mat.blending = .transparent(opacity: .init(scale: 0.65))
        let bar = ModelEntity(mesh: visualMesh, materials: [mat])
        bar.name = "hud_grab_bar"
        // Positioned cleanly below the 720x270pt HUD (~0.21 m below center)
        bar.position = SIMD3<Float>(0, -0.215, 0.004)
        // Generous gaze/pinch collision envelope (26 cm wide x 5.5 cm tall)
        bar.components.set(CollisionComponent(shapes: [.generateBox(size: SIMD3<Float>(0.26, 0.055, 0.045))]))
        bar.components.set(InputTargetComponent())
        bar.components.set(HoverEffectComponent())
        return bar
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

/// Handles 90 Hz 3D drag positioning of `hudRoot` directly on RealityKit entities (zero SwiftUI churn).
/// Keeps `hudRoot.orientation` FROZEN during drag so `.local -> .scene` vector conversion never oscillates,
/// then gently faces the user on release (`endDrag`).
private final class HUDDragDriver {
    private weak var hudRoot: Entity?
    private weak var coordinator: TrackingCoordinator?
    private var dragOrigin: SIMD3<Float>? = nil

    func attach(hudRoot: Entity, coordinator: TrackingCoordinator) {
        self.hudRoot = hudRoot
        self.coordinator = coordinator
    }

    func updateDrag(delta: SIMD3<Float>) {
        guard let root = hudRoot else { return }
        if dragOrigin == nil {
            dragOrigin = root.position
        }
        guard let origin = dragOrigin else { return }
        var nextPos = origin + delta
        // Keep HUD within comfortable reach (0.65 m .. 2.8 m) and sensible height
        nextPos.y = max(0.55, min(2.35, nextPos.y))
        let headPos = currentHeadPos()
        let offset = nextPos - headPos
        let dist = simd_length(offset)
        if dist > 0.01 {
            let clampedDist = max(0.65, min(2.80, dist))
            nextPos = headPos + (offset / dist) * clampedDist
        }
        root.position = nextPos
    }

    func endDrag() {
        defer { dragOrigin = nil }
        guard let root = hudRoot else { return }
        // Gently face the user around world Y ONLY after release so drag coordinates stay rock-solid!
        let headPos = currentHeadPos()
        let dx = headPos.x - root.position.x
        let dz = headPos.z - root.position.z
        if hypot(dx, dz) > 0.15 {
            let yaw = atan2(dx, dz)
            root.orientation = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
        }
    }

    private func currentHeadPos() -> SIMD3<Float> {
        if let m = coordinator?.latestHeadTransform() {
            return SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        }
        return SIMD3<Float>(0, 1.4, 0)
    }

    func detach() {
        hudRoot = nil
        coordinator = nil
        dragOrigin = nil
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

/// Separate view observing ONLY `live` inside the RealityView attachment so the outer
/// `RealityView` closure never re-evaluates on telemetry ticks.
private struct ImmersiveProbeHUDCard: View {
    @ObservedObject var live: LiveTelemetryStore
    @ObservedObject var previewStore: PreviewImageStore
    let anchorMode: PersonaAnchorMode
    let onCycleMode: () -> Void
    let onCalibrateNeutral: () -> Void
    let onExit: () -> Void

    var body: some View {
        let t = live.telemetry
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
                ZStack {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color.black.opacity(0.35))
                        .frame(width: 170, height: 128)
                    if let cg = previewStore.previewImage {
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
                    Label("Quick Neutral", systemImage: "face.dashed")
                        .frame(minWidth: 165, minHeight: 46)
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

            Text("Pinch & drag the bar below to move this HUD anywhere (camera stays head-locked)")
                .font(.caption2)
                .foregroundStyle(Color.secondary)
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
