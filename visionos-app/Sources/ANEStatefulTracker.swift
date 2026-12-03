import CoreML
import CoreVideo
import Foundation
import Accelerate
import QuartzCore

/// Diagnostic report produced by `MLComputePlan.load(contentsOf:configuration:)` per Section 4.3.
public struct ANEComputePlanAudit: Sendable {
    public var modelLoaded: Bool = false
    public var modelName: String = "PersonaFaceTracker"
    public var totalOperations: Int = 0
    public var aneOperations: Int = 0
    public var cpuOperations: Int = 0
    public var gpuOperations: Int = 0
    public var stateSupported: Bool = false
    public var statusMessage: String = "Pending audit"

    public var anePercentage: Double {
        guard totalOperations > 0 else { return 0 }
        return (Double(aneOperations) / Double(totalOperations)) * 100.0
    }
}

/// Manages the visionOS 2+ Stateful FP16 Core ML model (`MLState`) running strictly on
/// `.cpuAndNeuralEngine` (0.0% GPU overhead) on a single serial perception queue.
public final class ANEStatefulTracker {
    private var model: MLModel?
    private var mlState: MLState?
    private var zNeutralArray: MLMultiArray?
    private var zNeutralFloats: [Float] = Array(repeating: 0, count: 128)
    private var neutralSamples: Int = 0

    public private(set) var audit = ANEComputePlanAudit()
    public private(set) var lastLatencyMs: Double = 0
    public private(set) var p50LatencyMs: Double = 0
    public private(set) var p95LatencyMs: Double = 0
    public private(set) var inferenceCount: UInt64 = 0

    private var latencyWindow: [Double] = []
    private let maxWindow = 90

    public init() {}

    /// Loads `PersonaFaceTracker.mlmodelc` from the app bundle and audits compute binding via `MLComputePlan`.
    public func loadAndAudit() async -> ANEComputePlanAudit {
        guard let modelURL = Bundle.main.url(forResource: "PersonaFaceTracker", withExtension: "mlmodelc") else {
            audit = ANEComputePlanAudit(
                modelLoaded: false,
                modelName: "PersonaFaceTracker",
                totalOperations: 0,
                aneOperations: 0,
                cpuOperations: 0,
                gpuOperations: 0,
                stateSupported: false,
                statusMessage: "Model bundle not found (build with include_ane_model=true)"
            )
            return audit
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine

        do {
            let loadedModel = try MLModel(contentsOf: modelURL, configuration: config)
            let state = loadedModel.makeState()
            let neutralArr = try MLMultiArray(shape: [1, 128, 1, 1], dataType: .float16)
            zeroOut(neutralArr)

            self.model = loadedModel
            self.mlState = state
            self.zNeutralArray = neutralArr

            // Run Apple MLComputePlan audit (Section 4.3)
            var totalOps = 0
            var aneOps = 0
            var cpuOps = 0
            var gpuOps = 0

            do {
                let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: config)
                if case .program(let program) = plan.modelStructure,
                   let mainFn = program.functions["main"] {
                    for op in mainFn.block.operations {
                        // Ignore trivial const / identity metadata ops when counting compute bindings
                        if op.operatorName == "const" { continue }
                        totalOps += 1
                        if let usage = plan.deviceUsage(for: op) {
                            switch usage.preferred {
                            case .neuralEngine(_):
                                aneOps += 1
                            case .cpu(_):
                                cpuOps += 1
                            case .gpu(_):
                                gpuOps += 1
                            @unknown default:
                                cpuOps += 1
                            }
                        }
                    }
                }
            } catch {
                // Model still runs even if MLComputePlan introspection throws on Simulator
                audit = ANEComputePlanAudit(
                    modelLoaded: true,
                    modelName: "PersonaFaceTracker.mlmodelc",
                    totalOperations: 0,
                    aneOperations: 0,
                    cpuOperations: 0,
                    gpuOperations: 0,
                    stateSupported: true,
                    statusMessage: "Loaded (.cpuAndNeuralEngine + MLState); plan note: \(error.localizedDescription)"
                )
                return audit
            }

            let summary: String
            if gpuOps == 0 && aneOps > 0 {
                summary = "PASS: \(aneOps)/\(totalOps) ops on ANE, 0 GPU ops, MLState active"
            } else {
                summary = "Loaded: \(aneOps) ANE / \(cpuOps) CPU / \(gpuOps) GPU"
            }

            audit = ANEComputePlanAudit(
                modelLoaded: true,
                modelName: "PersonaFaceTracker.mlmodelc",
                totalOperations: totalOps,
                aneOperations: aneOps,
                cpuOperations: cpuOps,
                gpuOperations: gpuOps,
                stateSupported: true,
                statusMessage: summary
            )
            return audit
        } catch {
            audit = ANEComputePlanAudit(
                modelLoaded: false,
                modelName: "PersonaFaceTracker.mlmodelc",
                totalOperations: 0,
                aneOperations: 0,
                cpuOperations: 0,
                gpuOperations: 0,
                stateSupported: false,
                statusMessage: "Load failed: \(error.localizedDescription)"
            )
            return audit
        }
    }

    /// Resets in-place NPU MLState momentum after tracking interruptions (Section 4.3).
    public func resetState() {
        guard let model else { return }
        self.mlState = model.makeState()
    }

    /// Runs one stateful FP16 inference step on the serial perception queue.
    /// Must only be invoked from a single serial `DispatchQueue`.
    public func runInference(faceCropBGRA224: CVPixelBuffer, updateNeutral: Bool) -> (preds: [Float]?, latencyMs: Double) {
        guard let model, let state = mlState, let zNeutralArray else {
            return (nil, 0)
        }

        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "face_crop": MLFeatureValue(pixelBuffer: faceCropBGRA224),
                "z_neutral": MLFeatureValue(multiArray: zNeutralArray)
            ])

            let t0 = CACurrentMediaTime()
            let output = try model.prediction(from: provider, using: state)
            let dtMs = (CACurrentMediaTime() - t0) * 1000.0

            recordLatency(dtMs)

            // Automatic z_neutral EMA accumulation during quiet static frames (Section 5.1)
            if updateNeutral, let zCurArr = output.featureValue(for: "z_cur")?.multiArrayValue {
                accumulateNeutral(from: zCurArr)
            }

            if let predsArr = output.featureValue(for: "preds")?.multiArrayValue {
                let count = min(predsArr.count, 72)
                var out = Array(repeating: Float(0), count: count)
                for i in 0..<count {
                    out[i] = predsArr[i].floatValue
                }
                return (out, dtMs)
            }
            return (nil, dtMs)
        } catch {
            return (nil, 0)
        }
    }

    private func accumulateNeutral(from zCurArr: MLMultiArray) {
        guard let zNeutralArray else { return }
        let count = min(128, min(zCurArr.count, zNeutralArray.count))
        let alpha: Float = neutralSamples < 10 ? 0.25 : 0.01
        let oneMinus = 1.0 - alpha

        for i in 0..<count {
            let cur = zCurArr[i].floatValue
            let updated = oneMinus * zNeutralFloats[i] + alpha * cur
            zNeutralFloats[i] = updated
            zNeutralArray[i] = NSNumber(value: updated)
        }
        neutralSamples += 1
    }

    private func zeroOut(_ arr: MLMultiArray) {
        let count = arr.count
        for i in 0..<count {
            arr[i] = 0
        }
    }

    private func recordLatency(_ ms: Double) {
        lastLatencyMs = ms
        inferenceCount += 1
        latencyWindow.append(ms)
        if latencyWindow.count > maxWindow {
            latencyWindow.removeFirst(latencyWindow.count - maxWindow)
        }
        let sorted = latencyWindow.sorted()
        if !sorted.isEmpty {
            p50LatencyMs = sorted[sorted.count / 2]
            let p95Idx = min(sorted.count - 1, Int(Double(sorted.count) * 0.95))
            p95LatencyMs = sorted[p95Idx]
        }
    }
}
