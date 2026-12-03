import RealityKit
import SwiftUI

/// Lightweight RealityKit ImmersiveSpace probe designed to test two critical visionOS hypotheses
/// on real Vision Pro hardware:
///   1. Does `AVCaptureDevice.systemPreferredCamera` (Persona) keep delivering 30 Hz frames
///      while an `ImmersiveSpace` is open?
///   2. Does 90 Hz `WorldTrackingProvider.queryDeviceAnchor` deliver smooth 0 ms VOR head-lock?
///
/// Follows Apple visionOS HIG: room-anchored spatial HUD at comfortable 1.45 m viewing distance
/// (never rigid head-lock!) and zero high-frequency `@Published` churn on `RealityView`.
public struct ImmersiveProbeView: View {
    let coordinator: TrackingCoordinator
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace

    public init(coordinator: TrackingCoordinator) {
        self.coordinator = coordinator
    }

    public var body: some View {
        RealityView { content, attachments in
            let root = AnchorEntity(world: SIMD3<Float>(0, 1.38, -1.45))
            if let hud = attachments.entity(for: "probe-hud") {
                hud.position = SIMD3<Float>(0, 0, 0)
                root.addChild(hud)
            }
            content.add(root)
        } attachments: {
            Attachment(id: "probe-hud") {
                ImmersiveProbeHUDCard(coordinator: coordinator) {
                    Task {
                        await dismissImmersiveSpace()
                        coordinator.stopWorldTrackingForImmersive()
                    }
                }
            }
        }
        .onDisappear {
            coordinator.stopWorldTrackingForImmersive()
        }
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
                Text("ImmersiveSpace + VOR Coexistence Probe")
                    .font(.headline)
                Spacer()
                Text(t.capture.captureFPS > 1.0 ? "PERSONA LIVE" : "PERSONA PAUSED")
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
                statTile("Cam FPS", String(format: "%.1f", t.capture.captureFPS))
                statTile("Synth Hz", String(format: "%.0f", t.synthFPS))
                statTile("Head Yaw", String(format: "%+.1f°", t.headYawDeg))
                statTile("VOR ΔYaw", String(format: "%+.1f°", t.frame.vorDeltaYawDeg))
                statTile("UDP Pkts", "\(t.udp.packetsSent)")
            }

            Text("Nod or turn your head gently to verify 0 ms VOR eye-lock & confirm whether Persona camera FPS stays at 30 Hz inside ImmersiveSpace.")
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
        .frame(width: 640)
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
