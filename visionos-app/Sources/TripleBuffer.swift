import Foundation
import os

/// Wait-free-style 3-slot triple buffer bridging the 30 Hz perception queue (Loop A)
/// and the 90 Hz real-time motion synthesizer (Loop B).
/// Only the 3 tiny integer slot indices touch the unfair lock during a swap (~10 ns).
public final class TripleBuffer<T>: @unchecked Sendable {
    private var slots: [T]
    private var writeIndex: Int = 0
    private var readyIndex: Int = 1
    private var readIndex: Int = 2
    private var hasNewData: Bool = false
    private let indexLock = OSAllocatedUnfairLock()

    public init(initial: T) {
        self.slots = [initial, initial, initial]
    }

    /// Called exclusively by Loop A (30 Hz producer).
    public func publish(_ value: T) {
        slots[writeIndex] = value
        indexLock.withLock {
            swap(&writeIndex, &readyIndex)
            hasNewData = true
        }
    }

    /// Called exclusively by Loop B (90 Hz consumer).
    /// Returns `(latestValue, didAdvance)` where `didAdvance` is true iff a fresh 30 Hz snapshot arrived.
    public func consume() -> (value: T, isFresh: Bool) {
        let advanced = indexLock.withLock { () -> Bool in
            guard hasNewData else { return false }
            swap(&readIndex, &readyIndex)
            hasNewData = false
            return true
        }
        return (slots[readIndex], advanced)
    }
}

/// Fixed 3-frame camera snapshot history (`t`, `t - 1`, `t - 2`) for BlinkLatch 1-frame rollback.
public struct CameraHistoryRing: Sendable {
    private var ring: [Observation30Hz] = [.empty, .empty, .empty]
    private var head: Int = 0
    private var count: Int = 0

    public init() {}

    public mutating func push(_ obs: Observation30Hz) {
        head = (head + 1) % 3
        ring[head] = obs
        if count < 3 { count += 1 }
    }

    /// `offset = 0` -> current (`t`), `1` -> previous (`t - 1`), `2` -> (`t - 2`).
    public func snapshot(back offset: Int) -> Observation30Hz {
        guard count > 0 else { return .empty }
        let clampedOffset = min(max(offset, 0), count - 1)
        let idx = (head - clampedOffset + 3) % 3
        return ring[idx]
    }

    public mutating func reset() {
        ring = [.empty, .empty, .empty]
        head = 0
        count = 0
    }
}
