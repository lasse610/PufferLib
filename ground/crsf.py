"""Bidirectional CRSF link: RC_CHANNELS_PACKED (0x16) encoder + telemetry parser
(ATTITUDE 0x1E, BATTERY_SENSOR 0x08, LINK_STATISTICS 0x14) matching Betaflight's
src/main/telemetry/crsf.c bit-for-bit.

Frame: [address, length, type, payload..., crc]
    length = bytes after the length byte = 1 (type) + len(payload) + 1 (crc)
    crc = CRC8 DVB-S2 (poly 0xD5, init 0) over type + payload
Channel values are 172..1811 (988..2012 us); 992 is center (1500 us).
"""

import struct
import time

import numpy as np

CRSF_SYNC = 0xC8           # sync byte; EdgeTX sends 0xEE (CRSF_ADDR_TRANSMITTER) instead
CRSF_ADDR_TRANSMITTER = 0xEE
CRSF_ADDR_HANDSET = 0xEA
TYPE_BATTERY_SENSOR = 0x08
TYPE_LINK_STATISTICS = 0x14
TYPE_RC_CHANNELS_PACKED = 0x16
TYPE_ATTITUDE = 0x1E
CRSF_MIN, CRSF_MID, CRSF_MAX = 172, 992, 1811


def _crc8_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ 0xD5) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        table.append(c)
    return table


_CRC_TABLE = _crc8_table()


def crc8_dvb_s2(data):
    crc = 0
    for b in data:
        crc = _CRC_TABLE[crc ^ b]
    return crc


def us_to_crsf(us):
    """988..2012 us -> 172..1811 linearly, as ExpressLRS maps them (1500 us -> 992)."""
    v = int(np.floor((us - 988.0) * 1639.0 / 1024.0 + CRSF_MIN + 0.5))
    return max(CRSF_MIN, min(CRSF_MAX, v))


def crsf_to_us(v):
    return (v - CRSF_MIN) * 1024.0 / 1639.0 + 988.0


def pack_channels(channels):
    """16 CRSF channel values (0..2047) -> 22 payload bytes."""
    if len(channels) != 16:
        raise ValueError("CRSF needs exactly 16 channels")
    bits = 0
    for i, v in enumerate(channels):
        v = int(v)
        if not 0 <= v <= 2047:
            raise ValueError(f"channel {i} value {v} out of 11-bit range")
        bits |= v << (11 * i)
    return bits.to_bytes(22, "little")


def unpack_channels(payload):
    """22 payload bytes -> 16 CRSF 11-bit channel values (0..2047)."""
    if len(payload) != 22:
        raise ValueError("CRSF RC payload must be 22 bytes")
    bits = int.from_bytes(payload, "little")
    return [(bits >> (11 * i)) & 0x7FF for i in range(16)]


def rc_channels_frame(channels, address=CRSF_SYNC):
    body = bytes([TYPE_RC_CHANNELS_PACKED]) + pack_channels(channels)
    return bytes([address, len(body) + 1]) + body + bytes([crc8_dvb_s2(body)])


def channels_us_to_frame(channels_us, address=CRSF_SYNC):
    """16 channel values in microseconds -> complete CRSF frame."""
    return rc_channels_frame([us_to_crsf(us) for us in channels_us], address)


def decode_rc_frame_us(frame):
    """Validate and decode a complete 0x16 CRSF frame -> 16 channel values in microseconds."""
    if len(frame) != 26 or frame[1] != 24 or frame[2] != TYPE_RC_CHANNELS_PACKED:
        raise ValueError("invalid CRSF RC_CHANNELS_PACKED frame")
    if crc8_dvb_s2(frame[2:25]) != frame[25]:
        raise ValueError("CRSF CRC mismatch")
    return [crsf_to_us(v) for v in unpack_channels(frame[3:25])]


def attitude_frame(roll_rad, pitch_rad, yaw_cw_rad, address=CRSF_ADDR_HANDSET):
    """Encode Betaflight CRSF_FRAMETYPE_ATTITUDE (0x1E): big-endian int16 [pitch, roll, yaw] * 1e4 rad."""
    def _wrap_i16(rad):
        w = ((rad + np.pi) % (2.0 * np.pi)) - np.pi
        return max(-32768, min(32767, int(round(w * 10000.0))))
    payload = struct.pack(">hhh", _wrap_i16(pitch_rad), _wrap_i16(roll_rad), _wrap_i16(yaw_cw_rad))
    body = bytes([TYPE_ATTITUDE]) + payload
    return bytes([address, len(body) + 1]) + body + bytes([crc8_dvb_s2(body)])


class CrsfTelemetryParser:
    """Streaming byte-level CRSF telemetry parser (tolerates noise, partial frames, bad CRCs).

    Decodes:
      - ATTITUDE (0x1E): (roll_rad, pitch_rad, yaw_flu_rad)  [yaw converted CW -> FLU CCW!]
      - BATTERY_SENSOR (0x08): (voltage_v, current_a, mah, remaining_pct)
      - LINK_STATISTICS (0x14): (lq_up, rssi_dbm, snr_db)
    """

    def __init__(self):
        self._buf = bytearray()
        self.attitude = None       # (roll, pitch, yaw_flu, rx_time)
        self.battery = None        # (volts, amps, mah, pct, rx_time)
        self.link_stats = None     # (lq, rssi, snr, rx_time)
        self.att_count = 0
        self.crc_errors = 0

    def feed(self, data: bytes, now: float | None = None):
        """Feed incoming serial/socket bytes; returns list of newly parsed ('att'|'bat'|'link', val)."""
        if not data:
            return []
        t = time.monotonic() if now is None else now
        self._buf.extend(data)
        events = []
        i = 0
        n = len(self._buf)
        while i + 4 <= n:
            addr = self._buf[i]
            if addr not in (CRSF_SYNC, CRSF_ADDR_HANDSET, CRSF_ADDR_TRANSMITTER, 0xEC, 0xEA):
                i += 1
                continue
            flen = self._buf[i + 1]
            if flen < 2 or flen > 62:
                i += 1
                continue
            total = flen + 2
            if i + total > n:
                break  # wait for remaining bytes of this frame
            body = bytes(self._buf[i + 2 : i + total - 1])
            crc = self._buf[i + total - 1]
            if crc8_dvb_s2(body) != crc:
                self.crc_errors += 1
                i += 1
                continue
            ftype = body[0]
            payload = body[1:]
            if ftype == TYPE_ATTITUDE and len(payload) == 6:
                pit_i, rol_i, yaw_i = struct.unpack(">hhh", payload)
                roll = rol_i * 1e-4
                pitch = pit_i * 1e-4
                # Betaflight CRSF yaw is compass CW+; convert to FLU CCW+ and wrap to [-pi, pi]
                yaw_flu = float(((-yaw_i * 1e-4) + np.pi) % (2.0 * np.pi) - np.pi)
                self.attitude = (roll, pitch, yaw_flu, t)
                self.att_count += 1
                events.append(("att", self.attitude))
            elif ftype == TYPE_BATTERY_SENSOR and len(payload) >= 8:
                v10, a10 = struct.unpack(">HH", payload[:4])
                mah = (payload[4] << 16) | (payload[5] << 8) | payload[6]
                pct = payload[7]
                self.battery = (v10 * 0.1, a10 * 0.1, mah, pct, t)
                events.append(("bat", self.battery))
            elif ftype == TYPE_LINK_STATISTICS and len(payload) >= 10:
                rssi = -int(payload[0])
                lq = int(payload[2])
                snr = struct.unpack("b", payload[3:4])[0]
                self.link_stats = (lq, rssi, snr, t)
                events.append(("link", self.link_stats))
            i += total
        if i > 0:
            del self._buf[:i]
        return events


class CrsfLink:
    """Bidirectional CRSF serial link to an ExpressLRS TX module. dry_run=True logs instead of opening a port."""

    def __init__(self, port, baud=400000, address=CRSF_SYNC, dry_run=False, log=None):
        self.address, self.dry_run, self.log = address, dry_run, log
        self.serial = None
        self.frames_sent = 0
        self.last_frame = None
        self.telemetry = CrsfTelemetryParser()
        if not dry_run:
            import serial  # pyserial; imported lazily so dry runs need no port
            self.serial = serial.Serial(
                port, baudrate=baud, timeout=0, write_timeout=0.01,
                rtscts=False, dsrdtr=False,
            )
            # Drop BOTH DTR and RTS so ESP32 auto-reset circuits (RadioMaster Ranger Micro/Nano USB-C)
            # do not hold GPIO0 low / stay stuck in bootloader!
            try:
                self.serial.dtr = False
                self.serial.rts = False
            except OSError:
                pass

    def poll_telemetry(self):
        """Non-blocking read of incoming CRSF telemetry frames (ATTITUDE / BATTERY / LINK_STATS)."""
        if self.serial is None:
            return []
        avail = self.serial.in_waiting
        if not avail:
            return []
        return self.telemetry.feed(self.serial.read(avail))

    def send_us(self, channels_us):
        frame = channels_us_to_frame(channels_us, self.address)
        self.last_frame = frame
        self.frames_sent += 1
        if self.serial is not None:
            self.serial.write(frame)
            self.poll_telemetry()
        elif self.log is not None:
            self.log(f"{time.monotonic():.4f} CRSF " + " ".join(f"{int(round(c))}" for c in channels_us[:8]))
        return frame

    def close(self):
        if self.serial is not None:
            self.serial.close()
