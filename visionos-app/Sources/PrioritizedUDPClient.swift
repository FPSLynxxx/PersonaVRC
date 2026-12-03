import Darwin
import Foundation
import Network
import QuartzCore
import os

/// Snapshot of UDP transport statistics for the HUD.
public struct UDPTransportStats: Sendable {
    public var enabled: Bool = false
    public var host: String = "192.168.1.99"
    public var port: UInt16 = 9095
    public var diagPort: UInt16 = 9097
    public var packetsSent: UInt64 = 0
    public var diagPacketsSent: UInt64 = 0
    public var sendErrors: UInt64 = 0
    public var wmmVoiceQueueActive: Bool = false
    public var dscpEFActive: Bool = false
    public var pcLinked: Bool = false
    public var pcLinkSource: String = "—"
    public var lastError: String? = nil
}

/// Section 6.1: Non-blocking POSIX `SOCK_DGRAM` UDP sender configured for
/// IEEE 802.11e Hardware Voice Queue (`SO_TC_VO`) and DSCP Expedited Forwarding (`0xB8`).
/// Transmits exact 108-byte datagrams at 90 Hz (~9.72 KB/s uplink) to `host:port`,
/// plus 2 Hz JSON profiling/diagnostics telemetry to `host:9097`, and listens for
/// tiny 1 Hz `PVRC_ACK` heartbeats back from PC VRCFT / PersonaDeck / DiagMonitor!
public final class PrioritizedUDPClient {
    private struct SocketState {
        var fd: Int32 = -1
        var destAddr = sockaddr_in()
        var diagFd: Int32 = -1
        var diagAddr = sockaddr_in()
        var lastAckTime: TimeInterval = -100
    }
    private let socketLock = OSAllocatedUnfairLock(initialState: SocketState())
    private var sequence: UInt32 = 0
    private var packetBuffer: [UInt8] = Array(repeating: 0, count: UEKey.packetByteCount)
    private var ackScratch: [UInt8] = Array(repeating: 0, count: 64)
    private var permissionProbe: NWConnection?

    private let lock = OSAllocatedUnfairLock(initialState: UDPTransportStats())

    public init(host: String = "192.168.1.99", port: UInt16 = 9095) {
        lock.withLock {
            $0.host = host
            $0.port = port
        }
        configureDiagnosticsSocket(host: host, diagPort: 9097)
    }

    deinit {
        closeSocket()
        closeDiagSocket()
    }

    public func currentStats() -> UDPTransportStats {
        let now = CACurrentMediaTime()
        let lastAck = socketLock.withLock { $0.lastAckTime }
        let linked = (now - lastAck) < 4.5
        return lock.withLock { s in
            var copy = s
            copy.pcLinked = linked
            if !linked { copy.pcLinkSource = "—" }
            return copy
        }
    }

    /// Configures the always-ready non-blocking diagnostics uplink (`host:9097`).
    public func configureDiagnosticsSocket(host: String, diagPort: UInt16 = 9097) {
        closeDiagSocket()
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = diagPort.bigEndian
        let ipOK = host.withCString { inet_pton(AF_INET, $0, &addr.sin_addr) }
        guard ipOK == 1 else { return }

        let sock = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard sock >= 0 else { return }
        let flags = fcntl(sock, F_GETFL, 0)
        _ = fcntl(sock, F_SETFL, flags | O_NONBLOCK)
        socketLock.withLock {
            $0.diagFd = sock
            $0.diagAddr = addr
        }
        lock.withLock {
            $0.host = host
            $0.diagPort = diagPort
        }
    }

    /// Configures and opens the non-blocking WMM AC_VO socket targeting `host:port`.
    public func configure(host: String, port: UInt16, enabled: Bool) {
        configureDiagnosticsSocket(host: host, diagPort: 9097)

        lock.withLock { state in
            state.host = host
            state.port = port
            state.enabled = enabled
            state.lastError = nil
        }

        if !enabled {
            closeSocket()
            return
        }

        closeSocket()

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian

        let ipOK = host.withCString { cstr in
            inet_pton(AF_INET, cstr, &addr.sin_addr)
        }
        guard ipOK == 1 else {
            lock.withLock {
                $0.enabled = false
                $0.lastError = "Invalid IPv4 address: \(host)"
            }
            return
        }

        let sock = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard sock >= 0 else {
            lock.withLock {
                $0.enabled = false
                $0.lastError = "socket() failed (errno=\(errno))"
            }
            return
        }

        // Set O_NONBLOCK so 90 Hz loop never blocks on Wi-Fi buffer pressure
        let flags = fcntl(sock, F_GETFL, 0)
        _ = fcntl(sock, F_SETFL, flags | O_NONBLOCK)

        // Map socket to Wi-Fi WMM AC_VO hardware voice queue
        // Darwin XNU <sys/socket.h>: SO_TRAFFIC_CLASS = 0x1086, SO_TC_VO = 600
        let kSO_TRAFFIC_CLASS: Int32 = 0x1086
        let kSO_TC_VO: Int32 = 600
        var trafficClass: Int32 = kSO_TC_VO
        let tcResult = setsockopt(
            sock,
            SOL_SOCKET,
            kSO_TRAFFIC_CLASS,
            &trafficClass,
            socklen_t(MemoryLayout<Int32>.size)
        )

        // DSCP Expedited Forwarding (46 << 2 = 0xB8)
        var dscpEF: Int32 = 0xB8
        let tosResult = setsockopt(
            sock,
            IPPROTO_IP,
            IP_TOS,
            &dscpEF,
            socklen_t(MemoryLayout<Int32>.size)
        )

        socketLock.withLock {
            $0.fd = sock
            $0.destAddr = addr
        }
        lock.withLock {
            $0.wmmVoiceQueueActive = (tcResult == 0)
            $0.dscpEFActive = (tosResult == 0)
            $0.lastError = nil
        }

        // Trigger visionOS Local Network permission prompt cleanly via Network.framework once
        triggerLocalNetworkPermission(host: host, port: port)
    }

    private func triggerLocalNetworkPermission(host: String, port: UInt16) {
        permissionProbe?.cancel()
        guard let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        let conn = NWConnection(host: NWEndpoint.Host(host), port: nwPort, using: .udp)
        conn.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                let probe = Data(count: UEKey.packetByteCount)
                conn.send(content: probe, completion: .contentProcessed { _ in
                    conn.cancel()
                    if self?.permissionProbe === conn {
                        self?.permissionProbe = nil
                    }
                })
            case .failed(_), .cancelled:
                conn.cancel()
                if self?.permissionProbe === conn {
                    self?.permissionProbe = nil
                }
            default:
                break
            }
        }
        permissionProbe = conn
        conn.start(queue: DispatchQueue.global(qos: .utility))
    }

    public func closeSocket() {
        socketLock.withLock { state in
            if state.fd >= 0 {
                Darwin.close(state.fd)
                state.fd = -1
            }
        }
        lock.withLock {
            $0.wmmVoiceQueueActive = false
            $0.dscpEFActive = false
        }
    }

    private func closeDiagSocket() {
        socketLock.withLock { state in
            if state.diagFd >= 0 {
                Darwin.close(state.diagFd)
                state.diagFd = -1
            }
        }
    }

    /// Non-blocking drain of any tiny `PVRC_ACK:<source>` replies from PC VRCFT / PersonaDeck / DiagMonitor.
    public func pollAck(now: TimeInterval) {
        var matchedSource: String? = nil
        socketLock.withLock { state in
            if let s = drainAckLocked(socketFd: state.fd) {
                state.lastAckTime = now
                matchedSource = s
            }
            if let s = drainAckLocked(socketFd: state.diagFd) {
                state.lastAckTime = now
                matchedSource = s
            }
        }
        if let src = matchedSource {
            lock.withLock {
                $0.pcLinked = true
                $0.pcLinkSource = src.isEmpty ? "PC" : src
            }
        }
    }

    private func drainAckLocked(socketFd: Int32) -> String? {
        guard socketFd >= 0 else { return nil }
        var matched: String? = nil
        var attempts = 0
        while attempts < 4 {
            attempts += 1
            let n: Int = ackScratch.withUnsafeMutableBytes { buf in
                Darwin.recv(socketFd, buf.baseAddress, buf.count, 0)
            }
            if n <= 0 { break }
            if n >= 8, let text = String(bytes: ackScratch.prefix(n), encoding: .utf8), text.hasPrefix("PVRC_ACK") {
                let parts = text.split(separator: ":")
                matched = parts.count >= 2 ? String(parts[1]).trimmingCharacters(in: .whitespacesAndNewlines) : "PC"
            }
        }
        return matched
    }

    /// Sends a lightweight JSON profiling & diagnostics snapshot to `host:9097` (non-blocking, ~2 Hz).
    public func sendDiagnosticJSON(_ data: Data) {
        guard !data.isEmpty, data.count <= 1400 else { return }
        let sent: Int = socketLock.withLock { state in
            guard state.diagFd >= 0 else { return -1 }
            var addrCopy = state.diagAddr
            return data.withUnsafeBytes { rawBuf in
                withUnsafePointer(to: &addrCopy) { addrPtr in
                    addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                        Darwin.sendto(
                            state.diagFd,
                            rawBuf.baseAddress,
                            rawBuf.count,
                            0,
                            saPtr,
                            socklen_t(MemoryLayout<sockaddr_in>.size)
                        )
                    }
                }
            }
        }
        if sent == data.count {
            lock.withLock { $0.diagPacketsSent += 1 }
        }
    }

    /// Packs and transmits one 108-byte Unified Expressions datagram without heap allocation.
    public func sendFrame(flags: TrackingStatusFlags, ueWeights: [Float]) {
        let isEnabled = lock.withLock { $0.enabled }
        guard isEnabled else { return }

        sequence &+= 1
        Packet108Serializer.pack(
            sequence: sequence,
            flags: flags,
            ueWeights: ueWeights,
            into: &packetBuffer
        )

        let (sent, err): (Int, Int32) = socketLock.withLock { state in
            guard state.fd >= 0 else { return (-2, 0) }
            var addrCopy = state.destAddr
            let n = packetBuffer.withUnsafeBytes { rawBuf in
                withUnsafePointer(to: &addrCopy) { addrPtr in
                    addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                        Darwin.sendto(
                            state.fd,
                            rawBuf.baseAddress,
                            UEKey.packetByteCount,
                            0,
                            saPtr,
                            socklen_t(MemoryLayout<sockaddr_in>.size)
                        )
                    }
                }
            }
            return (n, n == UEKey.packetByteCount ? 0 : errno)
        }

        if sent == -2 { return }
        if sent == UEKey.packetByteCount {
            lock.withLock { $0.packetsSent += 1 }
        } else {
            lock.withLock {
                $0.sendErrors += 1
                if err != EAGAIN && err != EWOULDBLOCK {
                    $0.lastError = "sendto errno=\(err)"
                }
            }
        }
    }
}
