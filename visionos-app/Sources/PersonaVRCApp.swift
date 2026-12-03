import SwiftUI

@main
public struct PersonaVRCApp: App {
    @StateObject private var coordinator = TrackingCoordinator()
    @State private var immersionStyle: ImmersionStyle = .mixed

    public init() {}

    public var body: some Scene {
        WindowGroup(id: "main") {
            DashboardView(coordinator: coordinator)
        }
        .windowStyle(.plain)
        .defaultSize(width: 1040, height: 740)

        ImmersiveSpace(id: "ImmersiveProbe") {
            ImmersiveProbeView(coordinator: coordinator)
        }
        .immersionStyle(selection: $immersionStyle, in: .mixed, .progressive)
    }
}
