"""CRSF RC_CHANNELS_PACKED encoder and a serial link to an ExpressLRS TX module.

Frame: [address, length, type=0x16, 22-byte payload, crc]
    length = bytes after the length byte = type + payload + crc = 24
    payload = 16 channels x 11 bits, packed little-endian (channel 0 in the lowest bits)
    crc = CRC8 DVB-S2 (poly 0xD5, init 0) over type + payload
Channel values are 172..1811 (988..2012 us); 992 is center (1500 us).
"""

import time

import numpy as np

CRSF_SYNC = 0xC8           # sync byte; EdgeTX sends 0xEE (CRSF_ADDR_TRANSMITTER) instead
CRSF_ADDR_TRANSMITTER = 0xEE
TYPE_RC_CHANNELS_PACKED = 0x16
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


def rc_channels_frame(channels, address=CRSF_SYNC):
    body = bytes([TYPE_RC_CHANNELS_PACKED]) + pack_channels(channels)
    return bytes([address, len(body) + 1]) + body + bytes([crc8_dvb_s2(body)])


def channels_us_to_frame(channels_us, address=CRSF_SYNC):
    """16 channel values in microseconds -> complete CRSF frame."""
    return rc_channels_frame([us_to_crsf(us) for us in channels_us], address)


class CrsfLink:
    """Writes RC frames to the TX module. dry_run=True logs instead of opening a port."""

    def __init__(self, port, baud=400000, address=CRSF_SYNC, dry_run=False, log=None):
        self.address, self.dry_run, self.log = address, dry_run, log
        self.serial = None
        self.frames_sent = 0
        self.last_frame = None
        if not dry_run:
            import serial  # pyserial; imported lazily so dry runs need no port
            self.serial = serial.Serial(port, baudrate=baud, timeout=0, write_timeout=0.01)
            # pyserial asserts RTS on open; an LED left on RTS (tools/stamp_offset.py) would
            # then shine in flight as a stray blob. Not every device has modem lines.
            try:
                self.serial.rts = False
            except OSError:
                pass

    def send_us(self, channels_us):
        frame = channels_us_to_frame(channels_us, self.address)
        self.last_frame = frame
        self.frames_sent += 1
        if self.serial is not None:
            self.serial.write(frame)
            # The module sends telemetry/timing frames back; drop them so the input buffer
            # does not fill. Parsing them (link stats, ELRS timing sync) is not done yet.
            if self.serial.in_waiting:
                self.serial.reset_input_buffer()
        elif self.log is not None:
            self.log(f"{time.monotonic():.4f} CRSF " + " ".join(f"{int(round(c))}" for c in channels_us[:8]))
        return frame

    def close(self):
        if self.serial is not None:
            self.serial.close()
