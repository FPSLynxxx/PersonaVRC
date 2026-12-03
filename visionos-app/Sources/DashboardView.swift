import AVKit
import SwiftUI

/// Primary visionOS HIG Liquid Glass control & live telemetry dashboard.
/// Follows Apple visionOS HIG: 44-48pt capsule targets (>= 60pt spacing), restrained native glass,
/// mandatory `.hoverEffect`, opt-in camera toggle, single active `.cameraAnchor`, compact Shared Space
/// pill mode, and standalone Live Tracking Preview.
public struct DashboardView: View {
    @ObservedObject var coordinator: TrackingCoordinator
    @Environment(\.openImmersiveSpace) private var openImmersiveSpace
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace
    @Environment(\.dismissWindow) private var dismissWindow
    @State private var compactMode: Bool = false

    public init(coordinator: TrackingCoordinator) {
        self.coordinator = coordinator
    }

    public var body: some View {
        Group {
            if compactMode {
                compactPillBar
            } else {
                fullDashboard
            }
        }
        // Keep exactly ONE active `.cameraAnchor`: active here in Shared Space, handed off to
        // `ImmersiveProbeView`'s head-tracked anchor whenever ImmersiveProbe is open.
        .cameraAnchor(isActive: !coordinator.immersiveProbeOpen && coordinator.trackingEnabled)
        .onAppear {
            coordinator.activeMainWindowCount += 1
            if coordinator.activeMainWindowCount > 1 {
                dismissWindow()
                return
            }
            if coordinator.trackingEnabled {
                Task { @MainActor in
                    try? await Task.sleep(for: .milliseconds(600))
                    coordinator.handleForegroundResume()
                }
            }
        }
        .onDisappear {
            coordinator.activeMainWindowCount = max(0, coordinator.activeMainWindowCount - 1)
        }
    }

    private var compactPillBar: some View {
        HStack(spacing: 14) {
            LiveCompactStatusStrip(live: coordinator.live)
            dashStatusPill(
                label: coordinator.hasCustomCalibration
                    ? (coordinator.hasGazeCalibration ? "CAL: FULL" : "CAL: FACE")
                    : "NO CAL",
                color: coordinator.hasCustomCalibration ? Color.mint : Color.orange
            )
            Button {
                coordinator.toggleUDP(!coordinator.udpEnabled)
            } label: {
                Image(systemName: coordinator.udpEnabled ? "stop.fill" : "paperplane.fill")
                    .frame(width: 44, height: 44)
            }
            .buttonStyle(.borderedProminent)
            .tint(coordinator.udpEnabled ? Color.red : Color.cyan)
            .buttonBorderShape(.circle)
            .contentShape(Circle())
            .hoverEffect(.highlight)

            Button {
                compactMode = false
            } label: {
                Label("Expand", systemImage: "arrow.up.left.and.arrow.down.right")
                    .frame(minWidth: 100, minHeight: 44)
            }
            .buttonStyle(.bordered)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .glassBackgroundEffect(in: Capsule())
    }

    private var fullDashboard: some View {
        ZStack {
            let overlayActive = coordinator.activeWizardStep != nil
                || coordinator.quickNeutralCountdown > 0
                || coordinator.showStepPicker
            ScrollView {
                VStack(spacing: 18) {
                    headerBar
                    HStack(alignment: .top, spacing: 20) {
                        leftColumn
                        rightColumn
                    }
                    controlsFooter
                }
                .padding(24)
            }
            .opacity(overlayActive ? 0.22 : 1.0)
            .allowsHitTesting(!overlayActive)

            // Dead-center / directional hands-free calibration overlay or single-step tweak picker!
            if let step = coordinator.activeWizardStep {
                centeredCalibrationOverlay(step: step)
            } else if coordinator.quickNeutralCountdown > 0 {
                quickNeutralOverlay(seconds: coordinator.quickNeutralCountdown)
            } else if coordinator.showStepPicker {
                stepPickerOverlay
            }
        }
        .frame(minWidth: 1020, minHeight: 700)
        .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))
    }

    private func quickNeutralOverlay(seconds: Int) -> some View {
        VStack(spacing: 20) {
            Text("Quick Neutral Calibration")
                .font(.title2.bold())
            centerReticle(countdown: seconds, capturing: false)
            Text("Relax your face and look dead-center at the dot")
                .font(.headline)
                .foregroundStyle(Color.secondary)
        }
        .padding(36)
        .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))
    }

    private var stepPickerOverlay: some View {
        let cols = [
            GridItem(.flexible(), spacing: 12),
            GridItem(.flexible(), spacing: 12),
            GridItem(.flexible(), spacing: 12)
        ]
        return VStack(spacing: 18) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Tweak Single Calibration Step")
                        .font(.title2.bold())
                        .foregroundStyle(Color.mint)
                    Text("Tap any pose to recalibrate just that one expression hands-free (3s).")
                        .font(.subheadline)
                        .foregroundStyle(Color.secondary)
                }
                Spacer()
                Button {
                    coordinator.showStepPicker = false
                } label: {
                    Label("Close", systemImage: "xmark")
                        .frame(minWidth: 100, minHeight: 44)
                }
                .buttonStyle(.bordered)
                .tint(Color.red)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)
            }

            LazyVGrid(columns: cols, spacing: 12) {
                ForEach(CalibrationStep.allCases, id: \.rawValue) { step in
                    let done = coordinator.isStepCalibrated(step)
                    Button {
                        coordinator.startSingleStepCalibration(step)
                    } label: {
                        HStack(spacing: 6) {
                            if done {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(Color.green)
                                    .font(.caption)
                            }
                            Text(step.shortTitle)
                                .font(.subheadline.weight(.semibold))
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity, minHeight: 48)
                    }
                    .buttonStyle(.bordered)
                    .tint(done ? Color.green : (step.isFastGazeStep ? Color.cyan : Color.mint))
                    .buttonBorderShape(.capsule)
                    .contentShape(Capsule())
                    .hoverEffect(.highlight)
                }
            }
        }
        .padding(28)
        .frame(maxWidth: 740)
        .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))
    }

    private func calibrationStepHeading(_ step: CalibrationStep) -> String {
        if coordinator.wizardSingleStepMode {
            return "Tweak — \(step.shortTitle)"
        }
        if coordinator.wizardGazeOnlyMode,
           let idx = CalibrationStep.gazeOnlySteps.firstIndex(of: step) {
            return "Gaze \(idx + 1)/\(CalibrationStep.gazeOnlySteps.count) — \(step.shortTitle)"
        }
        return step.title
    }

    private func calibrationProgressFraction(_ step: CalibrationStep) -> Double {
        if coordinator.wizardSingleStepMode { return 1.0 }
        if coordinator.wizardGazeOnlyMode,
           let idx = CalibrationStep.gazeOnlySteps.firstIndex(of: step) {
            return Double(idx + 1) / Double(CalibrationStep.gazeOnlySteps.count)
        }
        return Double(step.rawValue + 1) / Double(CalibrationStep.allCases.count)
    }

    private func centeredCalibrationOverlay(step: CalibrationStep) -> some View {
        let pos = step.targetPosition
        return ZStack {
            VStack(spacing: 16) {
                ProgressView(value: calibrationProgressFraction(step))
                    .tint(Color.mint)
                    .frame(maxWidth: 460)

                Text(calibrationStepHeading(step))
                    .font(.title2.bold())
                    .foregroundStyle(Color.mint)

                Text(step.instruction)
                    .font(.headline)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 500)

                if pos == .center {
                    centerReticle(countdown: coordinator.wizardCountdown, capturing: coordinator.wizardCapturing)
                } else {
                    VStack(spacing: 6) {
                        Text(coordinator.wizardCapturing ? "HOLD EYES ON DOT" : "LOOK AT TARGET DOT")
                            .font(.title3.bold().monospaced())
                            .foregroundStyle(coordinator.wizardCapturing ? Color.green : Color.cyan)
                        if !coordinator.wizardCapturing && coordinator.wizardCountdown > 0 {
                            Text("\(coordinator.wizardCountdown)")
                                .font(.largeTitle.bold().monospacedDigit())
                                .foregroundStyle(Color.cyan)
                        }
                    }
                    .padding(.vertical, 8)
                }

                LiveCalibrationStatusStrip(
                    live: coordinator.live,
                    waitingForCamera: coordinator.wizardWaitingForCamera,
                    capturing: coordinator.wizardCapturing,
                    isCenter: pos == .center
                )

                HStack(spacing: 14) {
                    Button {
                        coordinator.retryCameraNow()
                    } label: {
                        Label("Retry Cam", systemImage: "arrow.clockwise")
                            .frame(minWidth: 124, minHeight: 46)
                    }
                    .buttonStyle(.bordered)
                    .tint(Color.cyan)
                    .buttonBorderShape(.capsule)
                    .contentShape(Capsule())
                    .hoverEffect(.highlight)

                    Button {
                        coordinator.skipCurrentWizardStep()
                    } label: {
                        Text("Skip Step")
                            .frame(minWidth: 112, minHeight: 46)
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .contentShape(Capsule())
                    .hoverEffect(.highlight)

                    Button {
                        coordinator.cancelCalibrationWizard()
                    } label: {
                        Text("Cancel")
                            .frame(minWidth: 102, minHeight: 46)
                    }
                    .buttonStyle(.bordered)
                    .tint(Color.red)
                    .buttonBorderShape(.capsule)
                    .contentShape(Capsule())
                    .hoverEffect(.highlight)
                }
                .padding(.top, 4)
            }
            .padding(32)
            .frame(maxWidth: 580)
            .glassBackgroundEffect(in: RoundedRectangle(cornerRadius: 28, style: .continuous))

            // Directional edge target dot for extreme per-eye gaze calibration!
            if pos != .center {
                edgeGazeTarget(position: pos, capturing: coordinator.wizardCapturing, countdown: coordinator.wizardCountdown)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func edgeGazeTarget(position: CalibrationTargetPosition, capturing: Bool, countdown: Int) -> some View {
        let color: Color = capturing ? .green : .cyan
        let targetDot = ZStack {
            Circle()
                .stroke(color, lineWidth: 5)
                .frame(width: 92, height: 92)
            Circle()
                .stroke(color.opacity(0.40), lineWidth: 2)
                .frame(width: 52, height: 52)
            Circle()
                .fill(capturing ? Color.green : Color.white)
                .frame(width: 16, height: 16)
            if capturing {
                Text("HOLD")
                    .font(.caption2.bold().monospaced())
                    .foregroundStyle(Color.green)
                    .offset(y: 30)
            } else if countdown > 0 {
                Text("\(countdown)")
                    .font(.headline.bold().monospacedDigit())
                    .foregroundStyle(Color.cyan)
                    .offset(y: 30)
            }
        }
        .padding(24)

        let alignment: Alignment
        switch position {
        case .right: alignment = .trailing
        case .left: alignment = .leading
        case .top: alignment = .top
        case .bottom: alignment = .bottom
        case .center: alignment = .center
        }
        return Color.clear.overlay(alignment: alignment) {
            targetDot
        }
    }

    private func centerReticle(countdown: Int, capturing: Bool) -> some View {
        ZStack {
            Circle()
                .stroke(capturing ? Color.green : Color.cyan, lineWidth: 4)
                .frame(width: 118, height: 118)
            Circle()
                .stroke((capturing ? Color.green : Color.cyan).opacity(0.35), lineWidth: 2)
                .frame(width: 68, height: 68)
            Circle()
                .fill(capturing ? Color.green : Color.white)
                .frame(width: 12, height: 12)
            if capturing {
                Text("HOLD")
                    .font(.caption.bold().monospaced())
                    .foregroundStyle(Color.green)
                    .offset(y: 34)
            } else if countdown > 0 {
                Text("\(countdown)")
                    .font(.title.bold().monospacedDigit())
                    .foregroundStyle(Color.cyan)
                    .offset(y: 36)
            }
        }
        .padding(.vertical, 6)
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("PersonaVRC PoC")
                    .font(.title.bold())
                Text("30 Hz Stateful ANE Perception  →  90 Hz Oculomotor Synth  →  108B WMM AC_VO UDP")
                    .font(.subheadline)
                    .foregroundStyle(Color.secondary)
            }
            Spacer()
            dashStatusPill(
                label: coordinator.hasCustomCalibration
                    ? (coordinator.hasGazeCalibration ? "CAL: FACE+GAZE" : "CAL: ACTIVE")
                    : "CAL: DEFAULT",
                color: coordinator.hasCustomCalibration
                    ? (coordinator.hasGazeCalibration ? Color.mint : Color.green)
                    : Color.orange
            )
            LiveHeaderStatusPills(live: coordinator.live)
            Button {
                compactMode = true
            } label: {
                Label("Compact", systemImage: "arrow.down.right.and.arrow.up.left")
                    .frame(minWidth: 108, minHeight: 44)
            }
            .buttonStyle(.bordered)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
        .background(Color.black.opacity(0.18), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    // MARK: - Left Column: Live Eye/Face Preview + Persona Camera Feed (Isolated Live Subviews)

    private var leftColumn: some View {
        VStack(spacing: 18) {
            LiveOcularCard(live: coordinator.live)
                .frame(height: 295)
            LiveCameraCard(
                live: coordinator.live,
                previewStore: coordinator.previewStore,
                syntheticDemoMode: coordinator.syntheticDemoMode,
                onQuickNeutral: { coordinator.calibrateNeutralFace() }
            )
            .frame(height: 222)
            if coordinator.showDebugPanel {
                LiveDebugCard(
                    live: coordinator.live,
                    perEyeGazeEnabled: coordinator.perEyeGazeEnabled
                )
                .frame(height: 220)
            }
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: - Right Column: ANE Audit + Top UE Weights + UDP Transport

    private var rightColumn: some View {
        VStack(spacing: 18) {
            LiveANECard(live: coordinator.live)
                .frame(height: 158)
            LiveExpressionsCard(live: coordinator.live)
                .frame(height: 245)
            udpTransportCard
        }
        .frame(maxWidth: .infinity)
    }

    private var udpTransportCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("PC VRChat UDP Uplink (108B @ 90 Hz)", systemImage: "wifi")
                    .font(.headline)
                Spacer()
                LiveUDPStatusPills(live: coordinator.live)
            }

            // Row 1: IP + Port + Stream button (100% isolated from 5 Hz telemetry ticks!)
            HStack(spacing: 12) {
                TextField("PC IP", text: $coordinator.targetHost)
                    .textFieldStyle(.roundedBorder)
                    .frame(minWidth: 145)
                    .onSubmit { coordinator.applyUDPSettings() }
                TextField("Port", text: $coordinator.targetPortText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 80)
                    .onSubmit { coordinator.applyUDPSettings() }
                Button {
                    coordinator.toggleUDP(!coordinator.udpEnabled)
                } label: {
                    Label(
                        coordinator.udpEnabled ? "Stop Stream" : "Stream 90 Hz",
                        systemImage: coordinator.udpEnabled ? "stop.fill" : "paperplane.fill"
                    )
                    .frame(minWidth: 148, minHeight: 46)
                }
                .buttonStyle(.borderedProminent)
                .tint(coordinator.udpEnabled ? Color.red : Color.cyan)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)
            }

            // Row 2: Clear, un-squished port presets with explicit explanations
            HStack(spacing: 12) {
                Text("Port Preset:")
                    .font(.caption)
                    .foregroundStyle(Color.secondary)
                Button {
                    coordinator.targetPortText = "9095"
                    if coordinator.udpEnabled { coordinator.applyUDPSettings() } else { coordinator.saveSettings() }
                } label: {
                    Text("9095 · Direct VRCFT")
                        .font(.caption.bold())
                        .fixedSize(horizontal: true, vertical: false)
                        .padding(.horizontal, 14)
                        .frame(minHeight: 44)
                }
                .buttonStyle(.bordered)
                .tint(coordinator.targetPortText == "9095" ? Color.cyan : Color.secondary)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.targetPortText = "9096"
                    if coordinator.udpEnabled { coordinator.applyUDPSettings() } else { coordinator.saveSettings() }
                } label: {
                    Text("9096 · PersonaDeck")
                        .font(.caption.bold())
                        .fixedSize(horizontal: true, vertical: false)
                        .padding(.horizontal, 14)
                        .frame(minHeight: 44)
                }
                .buttonStyle(.bordered)
                .tint(coordinator.targetPortText == "9096" ? Color.purple : Color.secondary)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)
                Spacer(minLength: 0)
            }

            LiveUDPCountersRow(live: coordinator.live, diagUplinkEnabled: coordinator.diagUplinkEnabled)
        }
        .padding(18)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }

    // MARK: - Controls Footer (HIG 44-48pt Capsules, >= 16pt Spacing)

    private var controlsFooter: some View {
        VStack(spacing: 14) {
            primaryActionRow
            tuningToggleRow
            Text("Local LAN only: Persona frames stay in volatile on-device memory and are never recorded or uploaded.")
                .font(.caption2)
                .foregroundStyle(Color.secondary)
        }
        .padding(16)
        .background(Color.black.opacity(0.18), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }

    private var primaryActionRow: some View {
        HStack(spacing: 12) {
                Button {
                    coordinator.toggleTracking(!coordinator.trackingEnabled)
                } label: {
                    Label(
                        coordinator.trackingEnabled ? "Stop Persona" : "Start Persona",
                        systemImage: coordinator.trackingEnabled ? "video.slash.fill" : "video.fill"
                    )
                    .frame(minWidth: 152, minHeight: 48)
                }
                .buttonStyle(.borderedProminent)
                .tint(coordinator.trackingEnabled ? Color.orange : Color.green)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.startCalibrationWizard()
                } label: {
                    Label(
                        coordinator.hasCustomCalibration ? "Calibrate (14)" : "Calibrate Face",
                        systemImage: "slider.horizontal.3"
                    )
                    .frame(minWidth: 156, minHeight: 48)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.mint)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.startGazeCalibrationWizard()
                } label: {
                    Label("Gaze Cal", systemImage: "eye.trianglebadge.exclamationmark")
                        .frame(minWidth: 120, minHeight: 48)
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.cyan)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.showStepPicker = true
                } label: {
                    Label("Tweak", systemImage: "wrench.and.screwdriver")
                        .frame(minWidth: 108, minHeight: 48)
                }
                .buttonStyle(.bordered)
                .tint(Color.mint)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.calibrateNeutralFace()
                } label: {
                    Label("Neutral", systemImage: "face.dashed")
                        .frame(minWidth: 108, minHeight: 48)
                }
                .buttonStyle(.bordered)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    coordinator.resetAllToDefaults()
                } label: {
                    Label("Reset", systemImage: "arrow.counterclockwise")
                        .frame(minWidth: 96, minHeight: 48)
                }
                .buttonStyle(.bordered)
                .tint(Color.orange)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)

                Button {
                    Task {
                        if coordinator.immersiveProbeOpen {
                            await dismissImmersiveSpace()
                            coordinator.detachWorldTrackingForImmersive()
                        } else {
                            // CRITICAL: Deactivate DashboardView's `.cameraAnchor` BEFORE opening ImmersiveSpace
                            // so visionOS never sees two simultaneous anchors and hands ownership cleanly!
                            coordinator.immersiveProbeOpen = true
                            try? await Task.sleep(for: .milliseconds(60))
                            let res = await openImmersiveSpace(id: "ImmersiveProbe")
                            if case .opened = res {
                                // Auto-hide the main dashboard window while immersed so passthrough stays unobstructed!
                                dismissWindow()
                            } else {
                                coordinator.immersiveProbeOpen = false
                            }
                        }
                    }
                } label: {
                    Label(
                        coordinator.immersiveProbeOpen ? "Exit Immersive" : "Immersive + VOR",
                        systemImage: coordinator.immersiveProbeOpen ? "xmark.circle" : "visionpro"
                    )
                    .frame(minWidth: 165, minHeight: 48)
                }
                .buttonStyle(.borderedProminent)
                .tint(coordinator.immersiveProbeOpen ? Color.red : Color.indigo)
                .buttonBorderShape(.capsule)
                .contentShape(Capsule())
                .hoverEffect(.highlight)
            }
    }

    private var tuningToggleRow: some View {
        VStack(spacing: 10) {
            tuningRowPrimary
            tuningRowSystem
        }
    }

    private var tuningRowPrimary: some View {
        HStack(spacing: 12) {
            togglePill("Per-Eye", isOn: $coordinator.perEyeGazeEnabled) {
                coordinator.applySynthSettings()
            }
            togglePill("Bite Cancel", isOn: $coordinator.biteCancelEnabled) {
                coordinator.applyCaptureSettings()
            }
            togglePill("Debug", isOn: $coordinator.showDebugPanel) {
                coordinator.saveSettings()
            }

            Button {
                coordinator.cycleAvatarPreset()
            } label: {
                Text(coordinator.activePreset.rawValue)
                    .font(.caption.bold())
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color.indigo)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)

            Button {
                coordinator.symmetryAssist = coordinator.symmetryAssist.next()
                coordinator.applyCaptureSettings()
            } label: {
                Text(coordinator.symmetryAssist.label)
                    .font(.caption.bold())
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color.purple)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)

            Button {
                coordinator.smoothingLevel = coordinator.smoothingLevel.next()
                coordinator.applySynthSettings()
            } label: {
                Text(coordinator.smoothingLevel.label)
                    .font(.caption.bold())
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color.teal)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)

            Button {
                if coordinator.eyeGain < 1.12 {
                    coordinator.eyeGain = 1.25
                } else if coordinator.eyeGain < 1.45 {
                    coordinator.eyeGain = 1.60
                } else {
                    coordinator.eyeGain = 1.00
                }
                coordinator.applyCaptureSettings()
            } label: {
                Text(String(format: "Eye %.2fx", coordinator.eyeGain))
                    .font(.caption.bold().monospacedDigit())
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color.mint)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)

            Button {
                if coordinator.mouthGain < 1.1 {
                    coordinator.mouthGain = 1.25
                } else if coordinator.mouthGain < 1.45 {
                    coordinator.mouthGain = 1.60
                } else {
                    coordinator.mouthGain = 1.00
                }
                coordinator.applyCaptureSettings()
            } label: {
                Text(String(format: "Mouth %.2fx", coordinator.mouthGain))
                    .font(.caption.bold().monospacedDigit())
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color.cyan)
            .buttonBorderShape(.capsule)
            .contentShape(Capsule())
            .hoverEffect(.highlight)
        }
    }

    private var tuningRowSystem: some View {
        HStack(spacing: 10) {
            togglePill("AutoStart", isOn: $coordinator.autoStartEnabled) {
                coordinator.saveSettings()
            }
            togglePill("PC Diag", isOn: $coordinator.diagUplinkEnabled) {
                coordinator.applySynthSettings()
            }
            togglePill("Mirror", isOn: $coordinator.mirrorHorizontal) {
                coordinator.applyCaptureSettings()
            }
            togglePill("HUD", isOn: $coordinator.hudLiveEnabled) {}
            togglePill("Preview", isOn: $coordinator.previewEnabled) {
                coordinator.applyCaptureSettings()
            }
            togglePill("Demo", isOn: $coordinator.syntheticDemoMode) {
                coordinator.toggleSyntheticDemo(coordinator.syntheticDemoMode)
            }
            togglePill("ANE", isOn: $coordinator.runANEBenchmark) {
                coordinator.applyCaptureSettings()
            }
            togglePill("Idle", isOn: $coordinator.idleGateEnabled) {
                coordinator.applyCaptureSettings()
            }
            togglePill("Blink", isOn: $coordinator.blinkLatchEnabled) {
                coordinator.applySynthSettings()
            }
            togglePill("VOR", isOn: $coordinator.vorLockEnabled) {
                coordinator.applySynthSettings()
            }
            togglePill("Mic", isOn: $coordinator.micPlosiveEnabled) {
                coordinator.toggleMicPlosive(coordinator.micPlosiveEnabled)
            }
        }
    }

    // MARK: - Small Reusable Subviews

    private func togglePill(_ title: String, isOn: Binding<Bool>, onChange: @escaping () -> Void) -> some View {
        Button {
            isOn.wrappedValue.toggle()
            onChange()
        } label: {
            HStack(spacing: 6) {
                Circle()
                    .fill(isOn.wrappedValue ? Color.green : Color.secondary.opacity(0.5))
                    .frame(width: 8, height: 8)
                Text(title)
                    .font(.caption.weight(.medium))
                    .fixedSize(horizontal: true, vertical: false)
            }
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
        }
        .buttonStyle(.bordered)
        .buttonBorderShape(.capsule)
        .contentShape(Capsule())
        .hoverEffect(.highlight)
    }
}

// MARK: - Shared Lightweight HUD Helpers

private func dashStatusPill(label: String, color: Color, minWidth: CGFloat? = nil) -> some View {
    Text(label)
        .font(.caption.bold().monospaced())
        .lineLimit(1)
        .frame(minWidth: minWidth)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(color.opacity(0.22), in: Capsule())
        .foregroundStyle(color)
}

private func dashMetricBadge(title: String, value: String, accent: Color) -> some View {
    VStack(alignment: .leading, spacing: 3) {
        Text(title)
            .font(.caption2)
            .foregroundStyle(Color.secondary)
        Text(value)
            .font(.subheadline.bold().monospacedDigit())
            .foregroundStyle(accent)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(10)
    .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
}

private func dashDiagRow(_ key: String, _ value: String) -> some View {
    HStack {
        Text(key)
            .font(.caption)
            .foregroundStyle(Color.secondary)
            .frame(width: 68, alignment: .leading)
        Text(value)
            .font(.caption.monospacedDigit())
            .lineLimit(1)
    }
}

private func dashStateColor(_ state: OculomotorState) -> Color {
    switch state {
    case .fixation: return Color.green
    case .saccade: return Color.cyan
    case .blinkLatch: return Color.purple
    }
}

private func dashFlagsSummary(_ flags: TrackingStatusFlags) -> String {
    var parts: [String] = []
    if flags.contains(.faceValid) { parts.append("FACE") }
    if flags.contains(.eyesValid) { parts.append("EYES") }
    if flags.contains(.occluded) { parts.append("OCC") }
    return parts.isEmpty ? "NONE" : parts.joined(separator: "+")
}

// MARK: - Isolated 5 Hz Live Subviews (Zero Re-Evaluation of Buttons, Hover Effects, or TextFields!)

private struct LiveCalibrationStatusStrip: View {
    @ObservedObject var live: LiveTelemetryStore
    let waitingForCamera: Bool
    let capturing: Bool
    let isCenter: Bool

    var body: some View {
        let cap = live.telemetry.capture
        let hasCam = cap.isRunning && cap.captureFPS > 1.0
        let hasFace = cap.faceDetected
        let statusText: String
        let statusColor: Color
        if waitingForCamera {
            statusText = "Warming up Persona camera — look directly at this window..."
            statusColor = Color.cyan
        } else if !hasCam {
            statusText = "Persona camera stalled (0 fps) — auto-recovering or tap Retry Cam"
            statusColor = Color.orange
        } else if !hasFace {
            statusText = "No face lock — look straight at this window so Persona appears"
            statusColor = Color.orange
        } else if capturing {
            statusText = "Hold steady — capturing \(cap.calibrationSamplesCaptured)/\(cap.calibrationSamplesTarget) frames..."
            statusColor = Color.green
        } else {
            statusText = isCenter
                ? "Hands-free auto-capture: look dead-center at the dot (chime cues Eyes Shut)"
                : "Keep your head facing forward — move ONLY your eyes to the glowing edge dot!"
            statusColor = Color.secondary
        }

        return VStack(spacing: 8) {
            HStack(spacing: 10) {
                dashStatusPill(
                    label: hasCam ? String(format: "Cam %.0f fps", cap.captureFPS) : "Cam 0 fps",
                    color: hasCam ? Color.green : Color.orange,
                    minWidth: 88
                )
                dashStatusPill(
                    label: hasFace ? "Face: LOCKED" : "Face: NONE",
                    color: hasFace ? Color.green : Color.orange,
                    minWidth: 96
                )
                if capturing {
                    dashStatusPill(
                        label: "\(cap.calibrationSamplesCaptured)/\(cap.calibrationSamplesTarget)",
                        color: Color.mint,
                        minWidth: 56
                    )
                }
            }
            Text(statusText)
                .font(.subheadline)
                .foregroundStyle(statusColor)
                .multilineTextAlignment(.center)
                .frame(minHeight: 36)
        }
    }
}

private struct LiveCompactStatusStrip: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        let t = live.telemetry
        HStack(spacing: 12) {
            dashStatusPill(
                label: t.capture.isRunning ? String(format: "Cam %.0f", t.capture.captureFPS) : "Cam Off",
                color: !t.capture.isRunning ? Color.secondary : (t.capture.captureFPS > 1.0 ? Color.green : Color.orange),
                minWidth: 74
            )
            dashStatusPill(
                label: t.frame.state.rawValue,
                color: dashStateColor(t.frame.state),
                minWidth: 86
            )
            Text("UDP: \(t.udp.packetsSent)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(t.udp.enabled ? Color.cyan : Color.secondary)
            if t.capture.isInterrupted {
                dashStatusPill(label: "INT", color: Color.orange)
            }
        }
    }
}

private struct LiveHeaderStatusPills: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        let t = live.telemetry
        HStack(spacing: 12) {
            dashStatusPill(
                label: t.frame.state.rawValue,
                color: dashStateColor(t.frame.state),
                minWidth: 96
            )
            dashStatusPill(
                label: String(format: "Synth %.0f Hz", t.synthFPS),
                color: t.synthFPS > 80 ? Color.green : Color.orange,
                minWidth: 98
            )
            dashStatusPill(
                label: t.capture.isRunning
                    ? String(format: "Cam %.1f fps", t.capture.captureFPS)
                    : "Cam Idle",
                color: !t.capture.isRunning ? Color.secondary : (t.capture.captureFPS > 1.0 ? Color.cyan : Color.orange),
                minWidth: 106
            )
        }
    }
}

private struct LiveOcularCard: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        let t = live.telemetry
        let frame = t.frame
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Live 90 Hz Ocular Preview", systemImage: "eye.circle.fill")
                    .font(.headline)
                Spacer()
                if frame.blinkLatchActive {
                    dashStatusPill(label: "BLINK ROLLBACK", color: Color.purple)
                }
                if frame.micPlosivePulseActive {
                    dashStatusPill(label: "P/B/M PULSE", color: Color.pink)
                }
            }

            HStack(spacing: 28) {
                EyePreviewCanvas(
                    title: "Right Eye (Anat.)",
                    yawDeg: frame.yawRightDeg,
                    pitchDeg: frame.pitchRightDeg,
                    closed: frame.eyeClosedRight
                )
                EyePreviewCanvas(
                    title: "Left Eye (Anat.)",
                    yawDeg: frame.yawLeftDeg,
                    pitchDeg: frame.pitchLeftDeg,
                    closed: frame.eyeClosedLeft
                )
            }
            .frame(maxWidth: .infinity)

            HStack(spacing: 18) {
                dashMetricBadge(
                    title: "Vergence",
                    value: String(format: "%.1f°", frame.convergenceDeg),
                    accent: Color.cyan
                )
                dashMetricBadge(
                    title: "VOR ΔYaw",
                    value: String(format: "%+.1f°", frame.vorDeltaYawDeg),
                    accent: t.headTrackingActive ? Color.green : Color.secondary
                )
                dashMetricBadge(
                    title: "VOR ΔPitch",
                    value: String(format: "%+.1f°", frame.vorDeltaPitchDeg),
                    accent: t.headTrackingActive ? Color.green : Color.secondary
                )
                dashMetricBadge(
                    title: "Flags",
                    value: dashFlagsSummary(frame.flags),
                    accent: frame.flags.contains(.faceValid) ? Color.green : Color.orange
                )
            }
        }
        .padding(18)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }
}

private struct LiveCameraPreviewBox: View {
    @ObservedObject var previewStore: PreviewImageStore
    let syntheticDemoMode: Bool

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color.black.opacity(0.35))
                .frame(width: 210, height: 158)
            if let cg = previewStore.previewImage {
                Image(decorative: cg, scale: 1.0)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 210, height: 158)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            } else {
                VStack(spacing: 8) {
                    Image(systemName: "person.crop.circle.badge.questionmark")
                        .font(.system(size: 30))
                        .foregroundStyle(Color.secondary)
                    Text(syntheticDemoMode ? "Synthetic Demo Active" : "Camera Off (Opt-In)")
                        .font(.caption)
                        .foregroundStyle(Color.secondary)
                }
            }
        }
    }
}

private struct LiveCameraCard: View {
    @ObservedObject var live: LiveTelemetryStore
    let previewStore: PreviewImageStore
    let syntheticDemoMode: Bool
    let onQuickNeutral: () -> Void

    var body: some View {
        let cap = live.telemetry.capture
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Loop A: Persona Virtual Camera", systemImage: "video.fill")
                    .font(.headline)
                Spacer()
                if cap.faceDetected && cap.debug.pitchDriftWarning {
                    Button(action: onQuickNeutral) {
                        Text("Pitch Drift — Neutral")
                            .font(.caption2.bold())
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.orange)
                    .buttonBorderShape(.capsule)
                    .contentShape(Capsule())
                    .hoverEffect(.highlight)
                } else {
                    Text(cap.cameraName)
                        .font(.caption)
                        .foregroundStyle(Color.secondary)
                }
            }

            HStack(spacing: 16) {
                LiveCameraPreviewBox(
                    previewStore: previewStore,
                    syntheticDemoMode: syntheticDemoMode
                )

                VStack(alignment: .leading, spacing: 8) {
                    dashDiagRow("Format", "\(cap.resolution)  \(cap.pixelFormat)")
                    dashDiagRow("Luma Δ", String(format: "%.2f / 255", cap.lumaDelta))
                    dashDiagRow("Idle Gate", cap.idleGateActive ? "SKIPPED (0% NPU)" : "ACTIVE")
                    dashDiagRow("Skipped", "\(cap.idleSkippedFrames) / \(cap.totalFrames) frames")
                    dashDiagRow("Face Lock", cap.faceDetected ? "YES" : "NO")
                    dashDiagRow("Session", cap.isInterrupted ? "INT: \(cap.interruptionReason)" : cap.interruptionReason)
                    if let err = cap.lastError {
                        Text(err)
                            .font(.caption2)
                            .foregroundStyle(Color.orange)
                            .lineLimit(2)
                    }
                }
                Spacer(minLength: 0)
            }
        }
        .padding(18)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }
}

private struct LiveDebugCard: View {
    @ObservedObject var live: LiveTelemetryStore
    let perEyeGazeEnabled: Bool

    var body: some View {
        let t = live.telemetry
        let cap = t.capture
        let dbg = cap.debug
        let biteLabel: String
        if dbg.restingBiteAsym > 0.16 {
            biteLabel = String(format: "Overbite (%+.2f)", dbg.restingBiteAsym)
        } else if dbg.restingBiteAsym < -0.16 {
            biteLabel = String(format: "Underbite (%+.2f)", dbg.restingBiteAsym)
        } else {
            biteLabel = String(format: "Balanced (%+.2f)", dbg.restingBiteAsym)
        }

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Profiler & Tongue / Cheek / Bite / Gaze Debug", systemImage: "waveform.path.ecg")
                    .font(.headline)
                Spacer()
                dashStatusPill(
                    label: dbg.biteCancelEnabled ? "BITE CANCEL ON" : "BITE RAW",
                    color: dbg.biteCancelEnabled ? Color.mint : Color.orange
                )
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("Perf")
                        .font(.caption.bold().monospaced())
                        .foregroundStyle(Color.green)
                        .frame(width: 56, alignment: .leading)
                    Text(
                        String(
                            format: "Vis %.1fms Prb %.1fms A:%.1f(p95 %.1f) 90Hz %.0fus | %.0fMB ",
                            cap.visionMs, cap.probeMs, cap.loopATotalMs, cap.loopAP95Ms,
                            t.synthTickUs, t.memoryMB
                        ) + t.thermalState
                    )
                    .font(.caption2.monospacedDigit())
                    .lineLimit(1)
                }

                Divider().opacity(0.25)

                HStack(spacing: 8) {
                    Text("Tongue")
                        .font(.caption.bold().monospaced())
                        .foregroundStyle(Color.pink)
                        .frame(width: 56, alignment: .leading)
                    Text(String(
                        format: "Pink %.2f (In %.2f Out %.2f) | Flr %.2f..%.2f | Out %.2f",
                        dbg.tonguePinkRatio, dbg.tongueInnerPink, dbg.tongueOuterPink,
                        dbg.tongueFloor, dbg.tonguePeak, dbg.tongueOut
                    ))
                    .font(.caption2.monospacedDigit())
                    .lineLimit(1)
                }
                HStack(spacing: 8) {
                    Text("  RGB")
                        .font(.caption2.monospaced())
                        .foregroundStyle(Color.secondary)
                        .frame(width: 56, alignment: .leading)
                    Text(
                        "(\(dbg.tongueMeanR),\(dbg.tongueMeanG),\(dbg.tongueMeanB)) Red "
                        + String(format: "%+d", dbg.tongueMeanRedness)
                        + " | Gate:\(dbg.tongueGateOpen ? "OPEN" : "SHUT") | "
                        + String(format: "Dir(%+.2f,%+.2f)", dbg.tongueU, dbg.tongueV)
                    )
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(dbg.tongueGateOpen ? Color.primary : Color.secondary)
                    .lineLimit(1)
                }

                Divider().opacity(0.25)

                HStack(spacing: 8) {
                    Text("Cheeks")
                        .font(.caption.bold().monospaced())
                        .foregroundStyle(Color.cyan)
                        .frame(width: 56, alignment: .leading)
                    Text(String(
                        format: "R(%+.1f%% sh%+.2f) P:%.2f S:%.2f | L(%+.1f%% sh%+.2f) P:%.2f S:%.2f",
                        dbg.cheekExpandRPct, dbg.cheekShadeDeltaR, dbg.cheekPuffR, dbg.cheekSuckR,
                        dbg.cheekExpandLPct, dbg.cheekShadeDeltaL, dbg.cheekPuffL, dbg.cheekSuckL
                    ))
                    .font(.caption2.monospacedDigit())
                    .lineLimit(1)
                }

                Divider().opacity(0.25)

                HStack(spacing: 8) {
                    Text("Bite")
                        .font(.caption.bold().monospaced())
                        .foregroundStyle(Color.mint)
                        .frame(width: 56, alignment: .leading)
                    Text(
                        "\(biteLabel) | "
                        + String(
                            format: "Up %.2f/%.2f Lo %.2f/%.2f Gap %.2f/%.2f",
                            dbg.upperLipBand, dbg.upperLipBase,
                            dbg.lowerLipBand, dbg.lowerLipBase, dbg.innerGap, dbg.innerGapBase
                        )
                    )
                    .font(.caption2.monospacedDigit())
                    .lineLimit(1)
                }
                HStack(spacing: 8) {
                    Text("  Lips")
                        .font(.caption2.monospaced())
                        .foregroundStyle(Color.secondary)
                        .frame(width: 56, alignment: .leading)
                    Text(String(
                        format: "LipSuck U:%.2f L:%.2f | MouthPress:%.2f",
                        dbg.lipSuckUpper, dbg.lipSuckLower, dbg.mouthPress
                    ))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Color.secondary)
                    .lineLimit(1)
                }

                Divider().opacity(0.25)

                HStack(spacing: 8) {
                    Text("Gaze")
                        .font(.caption.bold().monospaced())
                        .foregroundStyle(Color.yellow)
                        .frame(width: 56, alignment: .leading)
                    Text(
                        "\(perEyeGazeEnabled ? "PerEye" : "Conj") Cal:\(dbg.gazeCalibrated ? "YES" : "DEF") | "
                        + String(
                            format: "R(%+.2f,%+.2f) L(%+.2f,%+.2f) DnX(%+.2f,%+.2f)",
                            dbg.rawPupilDXRight, dbg.rawPupilDYRight,
                            dbg.rawPupilDXLeft, dbg.rawPupilDYLeft,
                            dbg.downCrossXRight, dbg.downCrossXLeft
                        )
                    )
                    .font(.caption2.monospacedDigit())
                    .lineLimit(1)
                }
            }
        }
        .padding(16)
        .background(Color.black.opacity(0.24), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }
}

private struct LiveANECard: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        let t = live.telemetry
        let audit = t.aneAudit
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Stateful ANE (MLState + MLComputePlan)", systemImage: "cpu.fill")
                    .font(.headline)
                Spacer()
                dashStatusPill(
                    label: audit.modelLoaded ? "0% GPU" : "No Model",
                    color: audit.modelLoaded && audit.gpuOperations == 0 ? Color.green : Color.orange
                )
            }

            Text(audit.statusMessage)
                .font(.caption)
                .foregroundStyle(Color.secondary)

            HStack(spacing: 14) {
                dashMetricBadge(
                    title: "ANE Ops",
                    value: "\(audit.aneOperations)/\(audit.totalOperations)",
                    accent: Color.mint
                )
                dashMetricBadge(
                    title: "p50 Latency",
                    value: String(format: "%.2f ms", t.aneP50Ms),
                    accent: Color.cyan
                )
                dashMetricBadge(
                    title: "p95 Latency",
                    value: String(format: "%.2f ms", t.aneP95Ms),
                    accent: Color.blue
                )
                dashMetricBadge(
                    title: "Runs",
                    value: "\(t.aneInferenceCount)",
                    accent: Color.indigo
                )
            }
        }
        .padding(18)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }
}

private struct LiveExpressionsCard: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Live Unified Expressions (102B Blob)", systemImage: "face.smiling.inverse")
                    .font(.headline)
                Spacer()
                Text("Asymmetric 1€")
                    .font(.caption)
                    .foregroundStyle(Color.secondary)
            }

            // Fixed-width bars (zero GeometryReader layout thrashing inside ScrollView!)
            VStack(spacing: 7) {
                ForEach(Array(live.telemetry.topExpressions.enumerated()), id: \.offset) { _, item in
                    HStack(spacing: 10) {
                        Text(item.name)
                            .font(.caption.monospaced())
                            .frame(width: 122, alignment: .leading)
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(Color.white.opacity(0.12))
                                .frame(width: 220, height: 8)
                            Capsule()
                                .fill(Color.cyan.opacity(0.85))
                                .frame(width: max(2, 220 * CGFloat(min(max(item.value, 0), 1))), height: 8)
                        }
                        Spacer(minLength: 0)
                        Text(String(format: "%.2f", item.value))
                            .font(.caption2.monospacedDigit())
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }
        }
        .padding(18)
        .background(Color.black.opacity(0.20), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }
}

private struct LiveUDPStatusPills: View {
    @ObservedObject var live: LiveTelemetryStore

    var body: some View {
        let udp = live.telemetry.udp
        HStack(spacing: 8) {
            dashStatusPill(
                label: udp.pcLinked ? "PC: \(udp.pcLinkSource)" : "PC: WAIT",
                color: udp.pcLinked ? Color.green : Color.secondary
            )
            dashStatusPill(
                label: udp.wmmVoiceQueueActive ? "WMM AC_VO" : "Socket Off",
                color: udp.wmmVoiceQueueActive ? Color.mint : Color.secondary
            )
        }
    }
}

private struct LiveUDPCountersRow: View {
    @ObservedObject var live: LiveTelemetryStore
    let diagUplinkEnabled: Bool

    var body: some View {
        let udp = live.telemetry.udp
        HStack(spacing: 16) {
            Text("Sent: \(udp.packetsSent) pkts")
                .font(.caption.monospacedDigit())
            Text("Diag(:9097): \(udp.diagPacketsSent)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(diagUplinkEnabled ? Color.cyan : Color.secondary)
            Text("Errors: \(udp.sendErrors)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(udp.sendErrors > 0 ? Color.orange : Color.secondary)
            if let err = udp.lastError {
                Text(err)
                    .font(.caption2)
                    .foregroundStyle(Color.orange)
            }
        }
    }
}

/// Animated 90 Hz eye gaze + procedural eyelid visualizer for standalone reviewer & developer testing.
private struct EyePreviewCanvas: View {
    let title: String
    let yawDeg: Float
    let pitchDeg: Float
    let closed: Float

    var body: some View {
        VStack(spacing: 8) {
            ZStack {
                Circle()
                    .fill(Color.white.opacity(0.10))
                    .overlay(Circle().stroke(Color.cyan.opacity(0.45), lineWidth: 2))
                    .frame(width: 112, height: 112)

                // Crosshair
                Path { path in
                    path.move(to: CGPoint(x: 56, y: 14))
                    path.addLine(to: CGPoint(x: 56, y: 98))
                    path.move(to: CGPoint(x: 14, y: 56))
                    path.addLine(to: CGPoint(x: 98, y: 56))
                }
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
                .frame(width: 112, height: 112)

                // Iris + pupil displaced by synthesized yaw & pitch
                let dx = CGFloat(max(-1.0, min(1.0, yawDeg / 32.0))) * 30.0
                let dy = CGFloat(max(-1.0, min(1.0, -pitchDeg / 26.0))) * 26.0
                ZStack {
                    Circle()
                        .fill(Color.cyan.opacity(0.85))
                        .frame(width: 34, height: 34)
                    Circle()
                        .fill(Color.black)
                        .frame(width: 16, height: 16)
                    Circle()
                        .fill(Color.white.opacity(0.9))
                        .frame(width: 5, height: 5)
                        .offset(x: -4, y: -4)
                }
                .offset(x: dx, y: dy)

                // Procedural eyelid curtain driven by BlinkLatch
                let lidHeight = CGFloat(max(0.0, min(1.0, closed))) * 112.0
                VStack(spacing: 0) {
                    Rectangle()
                        .fill(Color.indigo.opacity(0.88))
                        .frame(width: 112, height: lidHeight)
                    Spacer(minLength: 0)
                }
                .frame(width: 112, height: 112)
                .clipShape(Circle())
            }
            .drawingGroup()

            Text(title)
                .font(.caption.weight(.semibold))
            Text(String(format: "Y %+.1f°  P %+.1f°", yawDeg, pitchDeg))
                .font(.caption2.monospacedDigit())
                .foregroundStyle(Color.secondary)
        }
    }
}
