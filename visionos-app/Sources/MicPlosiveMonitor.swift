import AVFoundation
import Foundation
import os

/// Lightweight non-blocking microphone energy & zero-crossing monitor (Section 5.1 & 5.2.4):
///   - Reports silence state (`isSilent`) for Loop A `z_neutral` EMA updates.
///   - Detects rapid bilabial consonant valleys (P/B/M) for Loop B 45 ms `MouthClosed` pulses.
public final class MicPlosiveMonitor {
    private struct AudioState {
        var running: Bool = false
        var rms: Float = 0
        var prevRms: Float = 0
        var zeroCrossingRate: Float = 0
        var plosivePending: Bool = false
        var isSilent: Bool = true
        var lastError: String? = nil
    }

    private let engine = AVAudioEngine()
    private let lock = OSAllocatedUnfairLock(initialState: AudioState())

    public init() {}

    public func start() {
        let alreadyRunning = lock.withLock { $0.running }
        if alreadyRunning { return }

        AVAudioApplication.requestRecordPermission { [weak self] granted in
            guard let self else { return }
            guard granted else {
                self.lock.withLock { $0.lastError = "Microphone permission denied" }
                return
            }
            self.startEngine()
        }
    }

    private func startEngine() {
        do {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(.playAndRecord, mode: .measurement, options: [.mixWithOthers, .allowBluetooth])
            try audioSession.setActive(true)

            let inputNode = engine.inputNode
            let format = inputNode.outputFormat(forBus: 0)
            guard format.channelCount > 0, format.sampleRate > 0 else {
                lock.withLock { $0.lastError = "No active microphone input format" }
                return
            }

            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 512, format: format) { [weak self] buffer, _ in
                guard let self, let channelData = buffer.floatChannelData?[0] else { return }
                let count = Int(buffer.frameLength)
                guard count > 1 else { return }

                var sumSq: Float = 0
                var crossings: Int = 0
                var prev = channelData[0]
                for i in 0..<count {
                    let s = channelData[i]
                    sumSq += s * s
                    if (s >= 0 && prev < 0) || (s < 0 && prev >= 0) {
                        crossings += 1
                    }
                    prev = s
                }
                let rms = sqrt(sumSq / Float(count))
                let zcr = Float(crossings) / Float(count)

                self.lock.withLock { st in
                    let wasSpeech = st.prevRms > 0.028
                    let suddenValley = rms < 0.012 && zcr < 0.10
                    if wasSpeech && suddenValley {
                        st.plosivePending = true
                    }
                    st.prevRms = st.rms * 0.65 + rms * 0.35
                    st.rms = rms
                    st.zeroCrossingRate = zcr
                    st.isSilent = rms < 0.010
                }
            }

            engine.prepare()
            try engine.start()
            lock.withLock { $0.running = true; $0.lastError = nil }
        } catch {
            lock.withLock {
                $0.running = false
                $0.lastError = "Mic tap error: \(error.localizedDescription)"
            }
        }
    }

    public func stop() {
        let wasRunning = lock.withLock { $0.running }
        guard wasRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        lock.withLock {
            $0.running = false
            $0.rms = 0
            $0.isSilent = true
            $0.plosivePending = false
        }
    }

    /// Consumes any pending bilabial plosive valley trigger and returns current RMS + silence flag.
    public func pollFor90HzTick() -> (plosiveTriggered: Bool, rms: Float, isSilent: Bool, running: Bool) {
        lock.withLock { st in
            let triggered = st.plosivePending
            st.plosivePending = false
            return (triggered, st.rms, st.isSilent, st.running)
        }
    }
}
