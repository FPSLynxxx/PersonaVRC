import Darwin
import Foundation
import Network
import os

/// Snapshot of UDP transport statistics for the HUD.
public struct UDPTransportStats: Sendable {
    public var enabled: Bool = false
    public var host: String = "192.168.1.99"
    public var port: UInt16 = 9095
    public var packetsSent: UInt64 = 0
    public var sendErrors: UInt64 = 0
    public var wmmVoiceQueueActive: Bool = false
    public var dscpEFActive: Bool = false
    public var lastError: String? = nil
}

/// Section 6.1: Non-blocking POSIX `SOCK_DGRAM` UDP sender configured for
/// IEEE 802.11e Hardware Voice Queue (`SO_TC_VO`) and DSCP Expedited Forwarding (`0xB8`).
/// Transmits exact 108-byte datagrams at 90 Hz (~9.72 KB/s uplink).
public final class PrioritizedUDPClient {
    private var fd: Int32 = -1
    private var destAddr = sockaddr_in()
    private var sequence: UInt32 = 0
    private var packetBuffer: [UInt8] = Array(repeating: 0, count: UEKey.packetByteCount)
    private var permissionProbe: NWConnection?

    private let lock = OSAllocatedUnfairLock(initialState: UDPTransportStats())

    public init(host: String = "192.168.1.99", port: UInt16 = 9095) {
        lock.withLock {
            $0.host = host
            $0.port = port
        }
    }

    deinit {
        closeSocket()
    }

    public func currentStats() -> UDPTransportStats {
        lock.withLock { $0 }
    }

    /// Configures and opens the non-blocking WMM AC_VO socket targeting `host:port`.
    public func configure(host: String, port: UInt16, enabled: Bool) {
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

        self.fd = sock
        self.destAddr = addr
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
                // Send a tiny 1-byte probe? No — send a valid 108B zero-flag frame so visionOS forces LAN permission check!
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
        if fd >= 0 {
            Darwin.close(fd)
            fd = -1
        }
        lock.withLock {
            $0.wmmVoiceQueueActive = false
            $0.dscpEFActive = false
        }
    }

    /// Packs and transmits one 108-byte Unified Expressions datagram without heap allocation.
    public func sendFrame(flags: TrackingStatusFlags, ueWeights: [Float]) {
        guard fd >= 0 else { return }
        let isEnabled = lock.withLock { $0.enabled }
        guard isEnabled else { return }

        sequence &+= 1
        Packet108Serializer.pack(
            sequence: sequence,
            flags: flags,
            ueWeights: ueWeights,
            into: &packetBuffer
        )

        var addrCopy = destAddr
        let sent: Int = packetBuffer.withUnsafeBytes { rawBuf in
            withUnsafePointer(to: &addrCopy) { addrPtr in
                addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                    Darwin.sendto(
                        fd,
                        rawBuf.baseAddress,
                        UEKey.packetByteCount,
                        0,
                        saPtr,
                        socklen_t(MemoryLayout<sockaddr_in>.size)
                    )
                }
            }
        }

        if sent == UEKey.packetByteCount {
            lock.withLock { $0.packetsSent += 1 }
        } else {
            let err = errno
            lock.withLock {
                $0.sendErrors += 1
                if err != EAGAIN && err != EWOULDBLOCK {
                    $0.lastError = "sendto errno=\(err)"
                }
            }
        }
    }
}
