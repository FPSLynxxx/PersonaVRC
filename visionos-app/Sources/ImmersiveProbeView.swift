import ARKit
import AVKit
import RealityKit
import SwiftUI
import simd

/// Lightweight RealityKit ImmersiveSpace probe with ALVR's head-tracked `.cameraAnchor(isActive: true)`
/// workaround so the Persona virtual camera stays locked to the user's face at 0 lag in 360° inside
/// an `ImmersiveSpace` alongside 90 Hz `WorldTrackingProvider` VOR head-lock.
///
/// Owns a fresh `ARKitSession` + `WorldTrackingProvider` per ImmersiveSpace lifecycle (never reused
/// after `stop()`, matching Apple visionOS 2.0 requirements).
public struct ImmersiveProbeView: View {
    let coordinator: TrackingCoordinator
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace

    // Non-@Published controller driving the 90 Hz head-tracked cameraAnchor without SwiftUI re-renders
    @State private var anchorDriver = PersonaAnchorDriver()

    public init(coordinator: TrackingCoordinator) {
        self.coordinator = coordinator
    }

    public var body: some View {
        RealityView { content, attachments in
            // 1. Room-anchored spatial status HUD at comfortable 1.45 m viewing distance (visionOS HIG)
            let hudRoot = AnchorEntity(world: SIMD3<Float>(0, 1.38, -1.45))
            if let hud = attachments.entity(for: "probe-hud") {
                hud.position = SIMD3<Float>(0, 0, 0)
                hudRoot.addChild(hud)
            }
            content.add(hudRoot)

            // 2. Hidden `.cameraAnchor(isActive: true)` entity kept 1 m in front of head (ALVR workaround)
            if let camAnchorEnt = attachments.entity(for: "persona_camera") {
                camAnchorEnt.name = "persona_camera_ent"
                camAnchorEnt.position = SIMD3<Float>(0, 1.45, -1.0)
                camAnchorEnt.isEnabled = true
                content.add(camAnchorEnt)
                anchorDriver.attach(entity: camAnchorEnt, scene: content, coordinator: coordinator)
            }
        } attachments: {
            Attachment(id: "persona_camera") {
                Text("")
                    .frame(width: 2, height: 2)
                    .opacity(0.001)
                    .cameraAnchor(isActive: true)
            }
            Attachment(id: "probe-hud") {
                ImmersiveProbeHUDCard(coordinator: coordinator) {
                    Task {
                        await dismissImmersiveSpace()
                    }
                }
            }
        }
        .task {
            await runFreshWorldTrackingSession()
        }
        .onDisappear {
            anchorDriver.detach()
            coordinator.detachWorldTrackingForImmersive()
        }
    }

    /// Creates a brand-new `ARKitSession` + `WorldTrackingProvider` inside the active `ImmersiveSpace`
    /// on `@MainActor`, preventing `ARKitCore` stopped-provider `SIGABRT` exceptions.
    @MainActor
    private func runFreshWorldTrackingSession() async {
        coordinator.immersiveProbeOpen = true
        guard WorldTrackingProvider.isSupported else { return }

        // Retry up to 3 times with short settle delays so WorldTrackingProvider always locks reliably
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
                // Wait briefly for provider.state to become .running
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
            // visionOS 2.0 SDK: ARKitSession.stop() is synchronous
            session.stop()
        }

        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(250))
        }
    }
}

/// Drives the head-following `.cameraAnchor` entity via `SceneEvents.Update` with the 2-tick
/// `isEnabled` toggle (`cameraFlipper`) so visionOS keeps snapping the Persona camera to the head.
private final class PersonaAnchorDriver {
    private var updateSub: EventSubscription?
    private weak var cameraAnchorEntity: Entity?
    private var flipperIdx: Int = 0
    private var flipperState: Bool = true

    func attach(entity: Entity, scene content: RealityViewContent, coordinator: TrackingCoordinator) {
        self.cameraAnchorEntity = entity
        updateSub?.cancel()
        updateSub = content.subscribe(to: SceneEvents.Update.self) { [weak self] _ in
            guard let self, let ent = self.cameraAnchorEntity else { return }
            if let m = coordinator.latestHeadTransform() {
                let headPos = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
                let backVec = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
                ent.position = headPos - backVec
                ent.orientation = simd_quatf(m)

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

/// Separate view observing `coordinator` inside the RealityView attachment so the outer
/// `RealityView` closure never re-evaluates on telemetry ticks.
private struct ImmersiveProbeHUDCard: View {
    @ObservedObject var coordinator: TrackingCoordinator
    let onExit: () -> Void

    var body: some View {
        let t = coordinator.telemetry
        VStack(spacing: 14) {
            HStack(spacing: 12) {
                Image(systemName: "visionpro")
                    .font(.title3)
                    .foregroundStyle(Color.cyan)
                Text("ImmersiveSpace + Head-Locked .cameraAnchor")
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

            HStack(spacing: 14) {
                statTile("Cam FPS", String(format: "%.1f", t.capture.captureFPS))
                statTile("ANE p50", String(format: "%.2f ms", t.aneP50Ms))
                statTile("Head Yaw", String(format: "%+.1f°", t.headYawDeg))
                statTile("VOR ΔYaw", String(format: "%+.1f°", t.frame.vorDeltaYawDeg))
                statTile("UDP Pkts", "\(t.udp.packetsSent)")
            }

            if t.capture.isInterrupted || t.capture.interruptionReason != "None" {
                Text("AVCapture status: \(t.capture.interruptionReason)")
                    .font(.caption.monospaced())
                    .foregroundStyle(t.capture.isInterrupted ? Color.orange : Color.green)
            }

            Text("Turn your head 360° — the hidden .cameraAnchor tracks 1 m in front of your face so your Persona stays centered.")
                .font(.caption)
                .foregroundStyle(Color.secondary)
                .multilineTextAlignment(.center)

            Button(action: onExit) {
                Label("Exit Immersive Probe", systemImage: "xmark.circle.fill")
                    .frame(minWidth: 210, minHeight: 46)
            }
            .buttonStyle(.borderedProminent)
            .tint(Color.red)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)
        }
        .padding(22)
        .frame(width: 680)
        .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))
    }

    private func statTile(_ title: String, _ value: String) -> some View {
        VStack(spacing: 4) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(Color.secondary)
            Text(value)
                .font(.headline.monospacedDigit())
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}
