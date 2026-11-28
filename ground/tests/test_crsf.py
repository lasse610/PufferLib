import pytest

from crsf import (CRSF_MAX, CRSF_MID, CRSF_MIN, CrsfTelemetryParser, attitude_frame,
                  channels_us_to_frame, crc8_dvb_s2, crsf_to_us, decode_rc_frame_us,
                  pack_channels, rc_channels_frame, unpack_channels, us_to_crsf)


def test_crc8_dvb_s2_check_value():
    # Standard check value of CRC-8/DVB-S2 (poly 0xD5, init 0, no reflection).
    assert crc8_dvb_s2(b"123456789") == 0xBC


def test_center_frame_hand_computed():
    # 992 = 0b011_1110_0000. Packing 11-bit values little-endian, 8 channels fill 11 bytes:
    #   b0 = 992 & 0xFF = 0xE0
    #   b1 = 992 >> 8 | (992 << 3) & 0xFF = 0x03 | 0x00 = 0x03
    #   b2 = 992 >> 5 | (992 << 6) & 0xFF = 0x1F
    #   b3 = (992 >> 2) & 0xFF = 0xF8
    #   b4 = 992 >> 10 | (992 << 1) & 0xFF = 0x00 | 0xC0 = 0xC0
    #   b5 = 992 >> 7 | (992 << 4) & 0xFF = 0x07
    #   b6 = 992 >> 4 | (992 << 7) & 0xFF = 0x3E
    #   b7 = (992 >> 1) & 0xFF = 0xF0
    #   b8 = 992 >> 9 | (992 << 2) & 0xFF = 0x01 | 0x80 = 0x81
    #   b9 = 992 >> 6 | (992 << 5) & 0xFF = 0x0F
    #   b10 = 992 >> 3 = 0x7C
    eleven = bytes([0xE0, 0x03, 0x1F, 0xF8, 0xC0, 0x07, 0x3E, 0xF0, 0x81, 0x0F, 0x7C])
    payload = eleven * 2
    assert pack_channels([CRSF_MID] * 16) == payload
    frame = rc_channels_frame([CRSF_MID] * 16)
    assert frame[:3] == bytes([0xC8, 24, 0x16])
    assert frame[3:25] == payload
    assert frame[25] == crc8_dvb_s2(bytes([0x16]) + payload)
    assert len(frame) == 26


def test_mixed_frame_against_bit_string():
    ch = [172, 1811, 992, 0, 2047, 1, 1000, 1500, 172, 1811, 992, 333, 444, 555, 666, 777]
    bits = "".join(format(v, "011b")[::-1] for v in ch)  # LSB first
    expected = bytes(int(bits[i:i + 8][::-1], 2) for i in range(0, 176, 8))
    assert pack_channels(ch) == expected


def test_us_mapping_endpoints():
    assert us_to_crsf(1500) == CRSF_MID
    assert us_to_crsf(988) == CRSF_MIN
    assert us_to_crsf(2012) == CRSF_MAX
    assert us_to_crsf(1000) == 191 and us_to_crsf(2000) == 1792
    assert us_to_crsf(500) == CRSF_MIN and us_to_crsf(2500) == CRSF_MAX
    assert abs(crsf_to_us(us_to_crsf(1234)) - 1234) < 0.7


def test_frame_from_us_and_errors():
    f = channels_us_to_frame([1500] * 16, address=0xEE)
    assert f[0] == 0xEE and f[3:25] == pack_channels([CRSF_MID] * 16)
    with pytest.raises(ValueError):
        pack_channels([992] * 15)
    with pytest.raises(ValueError):
        pack_channels([2048] + [992] * 15)


def test_rc_roundtrip_and_attitude_telemetry():
    us_in = [1500, 1620, 1340, 1210, 1800, 1000] + [1500] * 10
    f = channels_us_to_frame(us_in, address=0xC8)
    us_out = decode_rc_frame_us(f)
    for a, b in zip(us_in, us_out):
        assert abs(a - b) < 0.7

    parser = CrsfTelemetryParser()
    # Leading junk bytes + corrupted frame + valid ATTITUDE frame (roll=+0.25, pitch=-0.18, yaw_cw=+0.70)
    bad = bytearray(attitude_frame(0.1, 0.2, 0.3))
    bad[-1] ^= 0xFF
    good = attitude_frame(0.25, -0.18, 0.70)
    # Feed byte-by-byte to prove streaming resilience!
    stream = b"\x00\x55\xAA" + bytes(bad) + good
    events = []
    for k in range(0, len(stream), 3):
        events.extend(parser.feed(stream[k : k + 3], now=1.23))
    assert parser.crc_errors >= 1
    assert parser.att_count == 1
    assert len(events) == 1 and events[0][0] == "att"
    roll, pitch, yaw_flu, t = parser.attitude
    assert abs(roll - 0.25) < 2e-4
    assert abs(pitch - (-0.18)) < 2e-4
    assert abs(yaw_flu - (-0.70)) < 2e-4  # CW+ converted to FLU CCW+!
    assert t == 1.23
