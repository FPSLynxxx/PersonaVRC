using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using Microsoft.Extensions.Logging;
using VRCFaceTracking;
using VRCFaceTracking.Core.Library;
using VRCFaceTracking.Core.Params.Expressions;
using VRCFaceTracking.Core.Types;

namespace PersonaVRC.VRCFT;

/// <summary>
/// VRCFaceTracking Unified Expressions v2 ExtTrackingModule for Apple Vision Pro (PersonaVRC).
///
/// Accepts both:
///   - Direct 108-byte WMM AC_VO UDP datagrams from Vision Pro:
///       [0..3]   UInt32 little-endian monotonic sequence number
///       [4..5]   UInt16 little-endian status flags (bit 0: face_valid, bit 1: eyes_valid, bit 2: occluded)
///       [6..107] UInt8[102] Appendix A Unified Expressions payload
///   - Raw 102-byte localhost relay datagrams from pc-bridge/persona_vrc_bridge.py (--vrcft-port)
///
/// Maps bytes [0..9] to UnifiedEyeData and bytes [14..101] 1-to-1 into all 88 UnifiedExpressions v2 shapes.
/// </summary>
public sealed class PersonaVRCTrackingModule : ExtTrackingModule
{
    public const int DirectPacketBytes = 108;
    public const int PayloadBytes = 102;
    public const int ExpressionsOffset = 14;
    public const int ExpressionShapeCount = (int)UnifiedExpressions.Max; // 88

    private const ushort FlagFaceValid = 1 << 0;
    private const ushort FlagEyesValid = 1 << 1;

    private UdpClient? _udpClient;
    private PersonaVRCConfig _config = new();
    private bool _eyeEnabled;
    private bool _expressionEnabled;

    // Sequence tracking & Packet Loss Guard (50 ms hold, 150 ms smooth lower-face decay)
    private bool _hasSequence;
    private uint _lastSequence;
    private ulong _receivedPackets;
    private ulong _droppedPackets;

    private readonly byte[] _lastPayload = new byte[PayloadBytes];
    private ushort _lastFlags;
    private bool _hasValidFrame;
    private long _lastPacketTimestamp;
    private long _lastValidFaceTimestamp;
    private long _lastAckTimestamp;
    private long _lastStatsLogTimestamp;
    private ulong _statsWindowPackets;
    private static readonly byte[] AckBytes = System.Text.Encoding.ASCII.GetBytes("PVRC_ACK:VRCFT");

    public override (bool SupportsEye, bool SupportsExpression) Supported => (true, true);

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(bool eyeAvailable, bool expressionAvailable)
    {
        var dir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) ?? AppContext.BaseDirectory;
        _config = PersonaVRCConfig.LoadOrCreate(dir);

        ModuleInformation.Name = "PersonaVRC (Vision Pro 90 Hz)";

        _eyeEnabled = eyeAvailable;
        _expressionEnabled = expressionAvailable;

        try
        {
            var client = new UdpClient();
            client.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            client.Client.ReceiveBufferSize = 65536;
            client.Client.ReceiveTimeout = 15; // 15 ms wake so VRCFT Update() loop stays responsive at 90+ Hz
            client.Client.Bind(new IPEndPoint(IPAddress.Any, _config.ListenPort));
            _udpClient = client;

            _hasSequence = false;
            _hasValidFrame = false;
            _receivedPackets = 0;
            _droppedPackets = 0;
            _statsWindowPackets = 0;
            var now = Stopwatch.GetTimestamp();
            _lastStatsLogTimestamp = now;
            _lastValidFaceTimestamp = now;

            Status = ModuleState.Active;
            Logger.LogInformation(
                "[PersonaVRC] Listening for 90 Hz Vision Pro UDP packets on port {Port} (hold={HoldMs}ms, decay={DecayMs}ms).",
                _config.ListenPort,
                _config.HoldMs,
                _config.DecayMs);
            return (_eyeEnabled, _expressionEnabled);
        }
        catch (Exception ex)
        {
            Logger.LogError(ex, "[PersonaVRC] Failed to bind UDP port {Port}.", _config.ListenPort);
            Status = ModuleState.Idle;
            return (false, false);
        }
    }

    public override void Update()
    {
        if (Status != ModuleState.Active || _udpClient is null)
        {
            Thread.Sleep(50);
            return;
        }

        var gotFreshPacket = ReceiveLatestPacket();
        var nowTicks = Stopwatch.GetTimestamp();

        if (gotFreshPacket)
        {
            _lastPacketTimestamp = nowTicks;
            var faceValid = (_lastFlags & FlagFaceValid) != 0 || !_hasSequence;
            if (faceValid)
            {
                _lastValidFaceTimestamp = nowTicks;
                ApplyPayloadToUnifiedTracking(_lastPayload, _lastFlags, lowerDecayScale: 1.0f, fullNeutralScale: 1.0f);
            }
            else
            {
                // Headset lifted or face occluded while packets still arrive -> smoothly return to relaxed eyes-open neutral!
                var occludedMs = Stopwatch.GetElapsedTime(_lastValidFaceTimestamp, nowTicks).TotalMilliseconds;
                var fullDecayT = Math.Clamp((occludedMs - 200.0) / 1000.0, 0.0, 1.0);
                var scale = (float)(1.0 - fullDecayT);
                ApplyPayloadToUnifiedTracking(_lastPayload, _lastFlags, lowerDecayScale: scale, fullNeutralScale: scale);
            }
            LogPeriodicStats(nowTicks);
            return;
        }

        if (!_hasValidFrame)
        {
            return;
        }

        // Two-stage Packet Loss & Disconnect Guard:
        //   1) 0..HoldMs (50ms): hold cleanly across brief Wi-Fi jitter
        //   2) HoldMs..HoldMs+DecayMs (200ms): smoothly decay lower-face mouth/tongue weights
        //   3) 250ms..1250ms (sustained disconnect / headset off): smoothly return eyes to centered open & brows to 0!
        var elapsedMs = Stopwatch.GetElapsedTime(_lastPacketTimestamp, nowTicks).TotalMilliseconds;
        if (elapsedMs <= _config.HoldMs)
        {
            ApplyPayloadToUnifiedTracking(_lastPayload, _lastFlags, lowerDecayScale: 1.0f, fullNeutralScale: 1.0f);
        }
        else
        {
            var lowerT = Math.Clamp((elapsedMs - _config.HoldMs) / Math.Max(1.0, _config.DecayMs), 0.0, 1.0);
            var lowerScale = (float)(1.0 - lowerT);
            var fullStartMs = _config.HoldMs + _config.DecayMs + 50.0;
            var fullT = Math.Clamp((elapsedMs - fullStartMs) / 1000.0, 0.0, 1.0);
            var fullScale = (float)(1.0 - fullT);
            ApplyPayloadToUnifiedTracking(_lastPayload, _lastFlags, lowerDecayScale: lowerScale, fullNeutralScale: fullScale);
        }
    }

    public override void Teardown()
    {
        Status = ModuleState.Idle;
        try
        {
            _udpClient?.Close();
            _udpClient?.Dispose();
        }
        catch
        {
            // Ignore shutdown socket errors
        }
        finally
        {
            _udpClient = null;
        }
        Logger.LogInformation(
            "[PersonaVRC] Stopped. Total received={Received}, dropped={Dropped}.",
            _receivedPackets,
            _droppedPackets);
    }

    /// <summary>
    /// Waits up to ReceiveTimeout for the next datagram, then drains any additional queued datagrams
    /// so we always present the freshest 90 Hz observation with minimum latency.
    /// </summary>
    private bool ReceiveLatestPacket()
    {
        if (_udpClient is null) return false;

        var updated = false;
        IPEndPoint remote = new(IPAddress.Any, 0);

        try
        {
            // Blocking wait (up to 15 ms) for first packet when idle, then drain all buffered packets
            var raw = _udpClient.Receive(ref remote);
            if (ProcessDatagram(raw))
            {
                updated = true;
                MaybeSendAck(remote);
            }

            while (_udpClient.Available > 0)
            {
                raw = _udpClient.Receive(ref remote);
                updated |= ProcessDatagram(raw);
            }
        }
        catch (SocketException ex) when (
            ex.SocketErrorCode == SocketError.TimedOut ||
            ex.SocketErrorCode == SocketError.WouldBlock ||
            ex.SocketErrorCode == SocketError.Interrupted)
        {
            // Expected timeout when stream is paused or between packets
        }
        catch (ObjectDisposedException)
        {
            // Expected during Teardown()
        }
        catch (Exception ex)
        {
            Logger.LogWarning(ex, "[PersonaVRC] UDP receive error.");
        }

        return updated;
    }

    private void MaybeSendAck(IPEndPoint remote)
    {
        if (_udpClient is null || remote.Address.Equals(IPAddress.Any)) return;
        var now = Stopwatch.GetTimestamp();
        if (Stopwatch.GetElapsedTime(_lastAckTimestamp, now).TotalMilliseconds < 1000.0) return;
        _lastAckTimestamp = now;
        try
        {
            _udpClient.Send(AckBytes, AckBytes.Length, remote);
        }
        catch
        {
            // Non-fatal: ACK is best-effort telemetry only
        }
    }

    internal bool ProcessDatagram(ReadOnlySpan<byte> datagram)
    {
        if (datagram.Length == DirectPacketBytes)
        {
            var seq = BinaryPrimitives.ReadUInt32LittleEndian(datagram.Slice(0, 4));
            var flags = BinaryPrimitives.ReadUInt16LittleEndian(datagram.Slice(4, 2));

            if (!IsNewerSequence(seq, _hasSequence, _lastSequence))
            {
                return false;
            }

            if (_hasSequence)
            {
                var gap = unchecked(seq - _lastSequence) - 1;
                if (gap > 0 && gap < 1000)
                {
                    _droppedPackets += gap;
                }
            }

            _hasSequence = true;
            _lastSequence = seq;
            _lastFlags = flags;
            datagram.Slice(6, PayloadBytes).CopyTo(_lastPayload);
            _hasValidFrame = true;
            _receivedPackets++;
            _statsWindowPackets++;
            return true;
        }

        if (datagram.Length == PayloadBytes)
        {
            // Localhost 102-byte relay packet from persona_vrc_bridge.py
            _lastFlags = FlagFaceValid | FlagEyesValid;
            datagram.CopyTo(_lastPayload);
            _hasValidFrame = true;
            _receivedPackets++;
            _statsWindowPackets++;
            return true;
        }

        return false;
    }

    internal static bool IsNewerSequence(uint seq, bool hasLast, uint lastSeq)
    {
        if (!hasLast) return true;
        var diff = unchecked(seq - lastSeq);
        return diff > 0 && diff < 0x8000_0000u;
    }

    internal void ApplyPayloadToUnifiedTracking(ReadOnlySpan<byte> payload, ushort flags, float lowerDecayScale, float fullNeutralScale = 1.0f)
    {
        const float Inv255 = 1.0f / 255.0f;

        if (_eyeEnabled)
        {
            var eyesValid = (flags & FlagEyesValid) != 0 || !_hasSequence;
            if (eyesValid || fullNeutralScale < 0.999f)
            {
                var xSign = _config.InvertEyeX ? -1.0f : 1.0f;
                var ySign = _config.InvertEyeY ? -1.0f : 1.0f;

                // Appendix A bytes 0..7:
                // Right eye: Out=0 (+X), In=1 (-X), Up=2 (+Y), Down=3 (-Y)
                // Left eye:  Out=4 (-X), In=5 (+X), Up=6 (+Y), Down=7 (-Y)
                var rightX = Math.Clamp((payload[0] - payload[1]) * Inv255 * xSign, -1.0f, 1.0f) * fullNeutralScale;
                var rightY = Math.Clamp((payload[2] - payload[3]) * Inv255 * ySign, -1.0f, 1.0f) * fullNeutralScale;
                var leftX = Math.Clamp((payload[5] - payload[4]) * Inv255 * xSign, -1.0f, 1.0f) * fullNeutralScale;
                var leftY = Math.Clamp((payload[6] - payload[7]) * Inv255 * ySign, -1.0f, 1.0f) * fullNeutralScale;

                // Appendix A bytes 8..9: EyeClosedRight, EyeClosedLeft -> VRCFT Openness = 1 - Closed
                // On sustained disconnect, decay closedness toward 0 so avatar gently opens eyes instead of freezing mid-blink!
                var rightClosed = (payload[8] * Inv255) * fullNeutralScale;
                var leftClosed = (payload[9] * Inv255) * fullNeutralScale;
                var rightOpen = Math.Clamp(1.0f - rightClosed, 0.0f, 1.0f);
                var leftOpen = Math.Clamp(1.0f - leftClosed, 0.0f, 1.0f);

                UnifiedTracking.Data.Eye.Right.Gaze = new Vector2(rightX, rightY);
                UnifiedTracking.Data.Eye.Right.Openness = rightOpen;
                UnifiedTracking.Data.Eye.Left.Gaze = new Vector2(leftX, leftY);
                UnifiedTracking.Data.Eye.Left.Openness = leftOpen;
            }
        }

        if (_expressionEnabled)
        {
            var shapes = UnifiedTracking.Data.Shapes;
            var maxCount = Math.Min(ExpressionShapeCount, Math.Min(shapes.Length, PayloadBytes - ExpressionsOffset));

            // Exact 1-to-1 mapping: Appendix A byte (14 + i) == VRCFT UnifiedExpressions index i (0..87)!
            for (var i = 0; i < maxCount; i++)
            {
                var payloadIndex = ExpressionsOffset + i;
                var weight = payload[payloadIndex] * Inv255;

                // Fast lower-face/mouth/tongue decay during brief Wi-Fi dropouts,
                // plus full upper-face/brow neutral return during sustained disconnect / headset removal!
                if (payloadIndex >= 30 && payloadIndex <= 97)
                {
                    weight *= Math.Min(lowerDecayScale, fullNeutralScale);
                }
                else if (fullNeutralScale < 0.999f)
                {
                    weight *= fullNeutralScale;
                }

                shapes[i].Weight = Math.Clamp(weight, 0.0f, 1.0f);
            }
        }
    }

    private void LogPeriodicStats(long nowTicks)
    {
        if (_config.StatsLogIntervalSeconds <= 0) return;
        var elapsed = Stopwatch.GetElapsedTime(_lastStatsLogTimestamp, nowTicks).TotalSeconds;
        if (elapsed < _config.StatsLogIntervalSeconds) return;

        var hz = _statsWindowPackets / Math.Max(0.001, elapsed);
        Logger.LogInformation(
            "[PersonaVRC] Streaming {Hz:F1} Hz | total={Total} | dropped={Dropped}",
            hz,
            _receivedPackets,
            _droppedPackets);
        _statsWindowPackets = 0;
        _lastStatsLogTimestamp = nowTicks;
    }
}
