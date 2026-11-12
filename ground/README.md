# Ground station

Flies a 65 mm tiny whoop with a policy trained in `ocean/drone`. A laptop tracks IR LEDs on
the drone with PS3 Eye cameras, builds the same observation as the sim, runs the policy, and
sends collective thrust + body rates as RC sticks over ExpressLRS to Betaflight in ACRO mode.

```
cameras (V4L2, own thread each) -> blob detection -> triangulation -> pose (LED labeling)
  -> alpha-beta filter -> observation (obs.py) -> policy (policy.py) -> sticks (mapping.py)
  -> CRSF frames (crsf.py) -> ELRS TX module -> drone
                         safety.py gates everything: arm, kill, tracking loss, safety box
```

Loop rate 100 Hz, the sim's policy rate (`ACTION_DT` = 10 ms).

| File | What |
|---|---|
| `policy.py` | Numpy port of `src/puffercpu.c` (encoder, MinGRU x N, decoder). Recurrent state, reset per flight. |
| `obs.py` | Port of `compute_drone_observations` (`ocean/drone/dronelib.h`). |
| `mapping.py` | CTBR action -> Betaflight sticks and throttle; axis signs; channel order. |
| `crsf.py` | CRSF `RC_CHANNELS_PACKED` encoder and serial link. |
| `safety.py` | Arming state machine. |
| `tracking/` | `capture`, `detect`, `camera` (model + file), `calib`, `triangulate`, `pose`, `filter`, `tracker`, `synth` (synthetic room). |
| `run.py` | Main loop; `--dry-run`, `--synthetic`, `--bench`. |
| `tools/led_view.py` | Live blob view for one camera. |
| `tools/calibrate.py` | Intrinsics, recordings, extrinsic solve. |
| `tools/synth_accuracy.py` | Hardware-free accuracy report for the tracking pipeline. |
| `ground.toml` | All settings. Values marked MEASURE are placeholders. |

## Setup (Ubuntu 24.04)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt install v4l-utils
sudo usermod -aG dialout,video $USER     # serial port + cameras; log out and in
cd ground && uv sync && uv run pytest     # all tests run without hardware
```

The C parity tests need a C compiler (`sudo apt install clang` or gcc); they skip otherwise.

### Cameras

**Placement: a "virtual room"** (SITL layout `stands`, `tracking/synth.py`). The flight
area is a 1.6 x 1.6 m square of the bedroom floor; the safety box in `ground.toml`, not the
walls, is its boundary, and the real walls stay >= 0.6 m away. What matters in SITL is the
small area with clearance around it: cameras high on the walls watching it (layout
`walls_small`) do as well as stands, so use whatever mounting is easiest. 3 cameras are
enough. Keep stands, tripod legs and furniture outside the hard box (box +
`box_hard_margin`): a hard-box disarm drops the drone where it is. Stands in the room
corners have their tripod legs (~0.4 m footprint) inside the hard box's corners, which is
one more reason to prefer wall or shelf mounting (also cheaper: no stands).

```
   ┌─────────────── bedroom ───────────────┐
   │                  [C3]  2.2 m, 0.8 m    │
   │                         beyond the box │
   │        ┌──────────────┐                │
   │        │  flight area │ 1.6 x 1.6 m    │
   │        │   (safety    │                │
   │        │     box)     │                │
   │        └──────────────┘                │
   │ [C1]        [laptop]             [C2]  │  C1, C2: 2.2 m, against the near wall
   └────────────────────────────────────────┘
```

- Cameras 2.2 m high (light stands, a shelf or wardrobe top, or the wall), aimed at about
  0.6 m above the centre of the area. In `led_view.py` the drone sitting on the take-off spot
  must be well inside every image, not near the bottom edge: with stands at 2.0 m and the far
  one only 0.45 m out, the floor sat at the far camera's bottom edge and arming failed in
  2 of 128 SITL runs.
- Each camera on its own USB controller (below), its own cable to the laptop, no hubs
  shared between cameras. Cable runs along the floor: ~4 m to C1/C2 (camera cable + a 3 m
  passive extension), ~6 m to C3 (camera cable + a 5 m active extension). Passive USB 2.0
  stops working reliably past ~5 m in total; do not use cheap USB-over-Ethernet extenders
  (many are USB 1.1).
- Nothing may move after calibration.

- `v4l2-ctl --list-devices` shows the cameras. Use the stable names under
  `/dev/v4l/by-path/` in `ground.toml`, so the order survives replugging (calibration is per
  camera).
- `v4l2-ctl -d <dev> --list-formats-ext` lists the modes. The ov534 driver offers
  320x240 up to 187 fps and 640x480 up to 60 fps.
- **USB bandwidth**: an uncompressed 320x240 at 187 fps stream is about 29 MB/s, and USB 2.0
  gives about 35-40 MB/s per controller in practice. Put each camera on its own controller
  (`lsusb -t` shows the tree), or use 320x240 at 100-125 fps. If a camera stops delivering
  frames when a second one opens, this is why.
- Exposure: with the visible-cut filter, turn exposure and gain down until only the LEDs show
  (`uv run python tools/led_view.py /dev/video0 --width 320 --height 240 --fps 187 --exposure 20`).
  The exposure units depend on the driver; `v4l2-ctl -d <dev> -l` lists the controls and ranges.
  **Automatic gain must be off**: the ov534 driver's `gain_automatic` is on by default,
  overrides the manual gain, and turns it up in a dark scene (noisier, bigger blobs that
  merge). `[cameras] v4l2_controls` sets it with v4l2-ctl at start-up and warns if a control
  does not read back; check the names with `v4l2-ctl -l` first.
- Blob size: in `led_view.py`, the LED blobs should be ~2-3 px across. Bigger blobs (too
  much exposure/gain) merge when two LEDs line up in a view.
- Frame rate: `run.py` prints the measured fps and dropped-frame count per camera every 5 s.
- Timestamps: the capture thread uses the V4L2 buffer timestamp (CLOCK_MONOTONIC) and falls
  back to the grab time if the driver gives something else; it prints a line if it falls back.
- **Timestamp offset** (`[cameras] stamp_offset_s`, the delay from exposure to the frame's
  stamp): wire an IR LED from the USB-UART adapter's 3.3 V pin through 330 Ohm to its RTS pin,
  hold it in the middle of every camera's view, and run
  `uv run python tools/stamp_offset.py --events 60 --exposure-ms <exposure>` (see the tool's
  help for the exposure units). Use the 3.3 V pin, and disconnect the LED before flying if it
  is on the TX module's adapter. It switches the LED at known times and
  prints the offset per camera; put the value in `ground.toml`.

First test with a laptop webcam and one LED: `uv run python tools/led_view.py 0`. Raise the
threshold slider until only the LED is circled.

### ExpressLRS TX module

The ground station sends CRSF frames to the TX module the way a radio handset does.

- **Wiring (module bay pins)**: the CRSF line of a TX module is the S.Port / CRSF pin,
  half-duplex, not inverted. Use a USB-UART adapter that can do 400000 baud
  (FTDI FT232R or CP2102N; check the datasheet). Connect adapter TX to the CRSF pin through a
  1 kOhm resistor (the module also drives this line when it sends telemetry), ground to
  ground, and power the module from a supply that meets its spec (many JR-bay modules want
  6-13 V; nano modules accept less). Telemetry back from the module is ignored for now.
- **USB on the module**: on most ELRS TX modules the USB port is for flashing and the WiFi/
  backpack, not the CRSF input. Some designs (the "PC as the radio" idea, e.g. DeckTX) route
  CRSF over USB. Check your module before relying on it.
- Baud: EdgeTX talks to ELRS TX modules at 400000 by default (the module also accepts some
  higher rates; 420000 is the receiver-to-flight-controller rate, not the handset rate). Set
  `[crsf] baud` and check that the module's LED/screen shows a connected handset while
  `run.py` runs.
- Address byte: `0xC8` (sync byte); EdgeTX sends `0xEE` (transmitter address). ExpressLRS
  accepts both, so changing it will not help; if the module ignores the frames, check baud,
  wiring (TX -> CRSF pin through 1 kOhm, common ground) and the module's power.
- ELRS settings (WiFi web UI or Lua): same binding phrase on TX and receiver, packet rate 250
  or 500 Hz, telemetry ratio off or low, switch mode hybrid or wide (AUX1 is sent with every
  packet in both).

## Betaflight setup

In Betaflight Configurator (CLI names in brackets):

1. **Receiver**: Serial-based receiver, CRSF (the Mobula6 ELRS / Meteor65 Pro receivers are
   on a UART already set up). Channel map `AETR1234`. Deadband 0 [`deadband = 0`,
   `yaw_deadband = 0`].
2. **Modes**: ARM on AUX1, range 1700-2100. ANGLE on AUX2, range 1700-2100: used for the
   scripted take-off and landing, the soft-box recovery and the tracking-loss blind hold;
   the policy flies in ACRO. In ELRS hybrid switch mode AUX2 is sent round-robin, so a mode
   switch reaches the FC a few packets after the sticks; `run.py` centres roll/pitch/yaw for
   `[link] mode_switch_centre_s` (60 ms) around each switch. Put the ANGLE-mode tilt limit in
   `[mapping] bf_angle_limit_deg` (scripted tilt sticks are scaled by it): CLI
   `get angle_limit` on Betaflight 4.5+ (default 60), **`get level_limit` on 4.4 and older**
   (default 55). On 4.4, `get angle_limit` only prints `acro_trainer_angle_limit` (20):
   that is a different setting, do not use it (tilt would come out 2.75x too large).
   **Calibrate the accelerometer** (Setup tab, drone on a level surface): with ANGLE on a
   switch Betaflight refuses to arm until it is calibrated, and the ground station cannot
   see the refusal (no telemetry); it would just time out the take-off. A tilted calibration
   also makes ANGLE mode hold a tilt (the hold's integral only covers 1-3 deg).
3. **Airmode** on (Configuration tab "Permanently enable Airmode", or AIR MODE on AUX1
   together with ARM). The sim's rate loop desaturates like airmode.
4. **Rates**: type ACTUAL [`rates_type = ACTUAL`]. Roll, pitch, yaw: center sensitivity
   570, max rate 570, expo 0 [`roll_rc_rate = 57`, `roll_srate = 57`, `roll_expo = 0`,
   same for pitch and yaw]. The rate curve in the Rates tab must be a straight line up to
   570 deg/s. This is `bf_rate_dps` in `ground.toml`; the policy's `max_rate = 10 rad/s` is
   573 deg/s, so policy commands above 99.5% of full rate saturate.
5. **Throttle**: throttle mid 0.5, throttle expo 0, no throttle limit [`thr_mid = 50`,
   `thr_expo = 0`, `throttle_limit_type = OFF`]. The mapping calibration absorbs the rest.
6. **Feedforward**: the sim's rate loop has no feedforward. Start with feedforward 0
   [`f_roll = 0`, `f_pitch = 0`, `f_yaw = 0`] to stay close to the sim; revisit later.
7. **Failsafe**: Stage 2 procedure DROP [`failsafe_procedure = DROP`], short guard time
   [`failsafe_delay = 2`, 0.2 s], and make the arm channel drop to "off" in stage 1:
   [`rxfail 4 s 1000`] (channel 4 = AUX1; Failsafe tab, "Channel fallback settings", AUX1
   "Set" 1000). Stage 1 otherwise HOLDS the AUX channels, so the drone stays armed until
   stage 2.
   What happens when the ground station is lost: a normal quit, Ctrl-C, Ctrl-Z, a closed
   terminal or `kill` make `run.py` send disarm first. A crash of the laptop, `kill -9` or an
   unplugged USB-UART cannot: the ExpressLRS TX module keeps transmitting the **last frame
   for ~1 s** (its handset timeout), then stops; the receiver declares signal loss ~0.1 s
   later and the fallback above disarms. Worst case is ~1.1 s of the last command, which can
   be a full-thrust or fast-rotation command. Keep the first flights low and keep the
   laptop on mains power. Check this on the bench (C below).

Save, power cycle, and check the Receiver tab before the bench test.

## Calibration

All recordings store only blob detections and timestamps (`calib/rec_*.json`).

1. **Intrinsics**, per camera, before or after removing the IR-cut filter but with the same
   lens focus as in flight. With the visible-cut filter the checkerboard needs IR light
   (sunlight, a halogen/incandescent lamp, or an 850 nm illuminator). Print a 9x6 inner-corner
   board, measure the square size, then:
   `uv run python tools/calibrate.py intrinsics 0 --square 0.025` (SPACE grabs a view;
   take 15-25 views covering the image corners at varied tilts; `c` computes and saves;
   aim for RMS < 0.5 px). Repeat for cameras 1 and 2.
2. **Wand**: one LED, room dark or exposure low.
   `uv run python tools/calibrate.py record wand --seconds 60`. Walk through the whole flight
   volume waving the LED slowly (the cameras are not synced; samples are paired by timestamp,
   so at 0.5 m/s the pairing error stays near 1 mm).
3. **Scale**: two LEDs on a stick, centre distance measured with calipers (e.g. 0.300 m).
   `uv run python tools/calibrate.py record stick --seconds 30`, waving it slowly.
4. **World frame**: put the single LED on the floor at the origin, then on the +x axis
   (1-2 m away), then anywhere on the +y side: `record origin`, `record xaxis`, `record yside`
   (2 s each, LED still). z comes out up, as in the sim. The policy never sees absolute
   position (only the target offset, velocity and attitude in the body frame, plus the world
   x axis), so the origin only matters for `[target]` and `[safety]`; the direction of +x does
   matter. To share coordinates with the bedroom task, put the origin at the floor centre.
5. **Solve**: `uv run python tools/calibrate.py solve --stick-length 0.300 --origin 0.5 0.5 0.01`
   (`--origin` = coordinates of the origin LED in the world frame you want, here 0.5 m from
   both walls of a corner and 1 cm above the floor). Check the bundle-adjustment RMS
   (expect < 0.5 px) and the printed camera positions with a tape measure.
6. **Check**: `uv run python run.py --bench --dry-run` prints the tracked position; place the
   drone at a few measured spots.

## LED layout

Measure the LED positions in the drone's body frame: **x towards the nose, y to the left,
z up** (FLU, the sim's body frame), origin at the flight controller centre, metres. Put them in
`[leds] layout`.

**Design** (SITL-tested, see `ground.toml`): two light carbon rods (1-1.5 mm) crossing at the
flight-controller centre at about 67 deg, glued on top of the frame:

```
   seen from above, nose up (the drone's left is the left of the page)

                 nose (+x)
                    *  LED 87 mm forward
                    |          *  LED 89 mm right-front (10 mm up)
                    |        /
                    |      /     rod A: ~16 cm, 67 deg from rod B
                    |    /
                    |  /
                    X  flight controller centre
                  / |
                /   |
   LED 65 mm  *     |            rod B: nose-tail, ~17 cm
   left-rear        |
                    *  LED 80 mm back
```

(The sketch is not to scale; the numbers are.) The pattern is deliberately irregular: the
tracker tells the LEDs apart by their six pair distances. Size matters most: two LEDs closer
than ~4 px in an image merge into one blob (2-4 px blobs at 320x240), and the earlier ~14 cm
pattern never got stable tracking in most simulated flights. Wide-angle SMD LEDs (120-140
deg viewing angle) facing up; 5 mm LEDs are too narrow. Build it roughly as drawn, then
measure the real positions and put them in `[leds] layout`. The rods add ~1.5-2 g and ~10%
roll/pitch/yaw inertia: measure the finished drone (Thrust calibration section).

Labeling which triangulated point is which LED depends on the six pair distances being
different. With ~3 mm triangulation noise (320x240), keep every two pair distances at least
8 mm apart; `run.py` warns otherwise (`tracking.pose.layout_separation`). Mounting one LED
raised (on the camera mount or a short post) helps both labeling and attitude accuracy.
Re-acquisition needs all LEDs visible; while tracking, 3 suffice.

## Bench sign test (PROPS OFF)

Do this with every new airframe, radio setup, or LED layout. **Remove the propellers.**

**A. Tracking frame.** `uv run python run.py --bench --dry-run` (cameras on, link not opened)
prints position, nose and up axes, and body rates at 5 Hz.

1. Drone flat on the floor, nose pointing along world +x: `nose ~ [1 0 0]`, `up ~ [0 0 1]`.
   Wrong nose = wrong LED layout axes.
2. Lift it: `pos` z grows. Move it towards +x: x grows.
3. Quick rotations by hand, watching `omega_body`:
   roll right (right side down) -> x positive; nose down -> y positive;
   nose left (counter-clockwise seen from above) -> z positive.

**B. Command signs.** Connect the drone to Betaflight Configurator, Receiver tab. Run
`uv run python run.py --bench` (link open, arm switch held low in bench mode). Keys:

| Key | Policy action | Expected in the Receiver tab |
|---|---|---|
| 0 | all zero (hover) | roll/pitch/yaw 1500, throttle at hover_throttle |
| 1 | +x body rate (roll right) | Roll > 1500, model preview rolls right |
| 2 | +y body rate (nose down) | Pitch > 1500, model pitches nose down |
| 3 | +z body rate (nose left) | **Yaw < 1500**, model yaws left |
| 4 / 5 | thrust +0.3 / -0.5 | Throttle above / below hover |

AUX1 must stay at 1000 throughout. If a direction is wrong, flip `sign` for that axis under
`[mapping]`, not the Betaflight settings. The scripted ANGLE-mode tilt goes through the same
axis signs, so one fix covers both. With AUX2 high in the Receiver tab (ANGLE), the model
preview should tilt the same way as in steps 1 and 2 when the hold steers (see C).

Why these defaults: the sim body frame is FLU and rates are right-handed, so +x lifts the left
side (= roll right), +y tips the nose down (= pitch forward), +z turns the nose left. Betaflight
sticks: roll high = roll right, pitch high = nose down, yaw high = nose right. Only yaw flips.

**C. Arming and kill (still props off).** Battery in, `uv run python run.py`. Press `a`: AUX1
goes high, throttle is held low for 0.5 s, then the policy runs and the motors change speed.
Press SPACE: motors stop at once and the drone stays disarmed (re-arm refused until restart).
Restart; arm; cover the drone with a box: disarm within ~0.1 s. Restart; arm; carry it out of
the safety box: AUX2 goes high (scripted landing) and the throttle drops toward the descent
value; carry it `box_hard_margin` further: disarm. While the scripted landing holds a spot,
carry the drone 20 cm sideways: in the Receiver tab the roll/pitch sticks should point back
toward the spot (e.g. drone moved to its right -> roll stick left). Finally, arm and **pull
the USB-UART out of the laptop**: the motors must stop within ~1.5 s (TX holdover ~1 s +
receiver timeout + the AUX1 fallback). If they keep spinning, fix the failsafe settings
before flying.

## Thrust calibration (MEASURE)

`throttle = hover_throttle * (thrust / weight) ** (1 / gamma)`.

- `hover_throttle`: fly a manual hover (or read the Betaflight blackbox) and take the
  throttle stick fraction (0..1 over 1000..2000 us). Measure `gamma` against the same stick
  fraction, not the Motors-tab percentage: Betaflight maps `min_check` (1050 us) .. 2000 us
  to 0-100% throttle, so the model's zero is ~5% off (calibration absorbs it near hover).
- `gamma`: on a thrust stand, thrust at several throttle values, fit `thrust ~ throttle^gamma`
  near hover.
- `sim_twr`: thrust-to-weight of the training profile, 3.80 for the whoop profile. If the
  real drone's TWR (`hover_throttle ** -gamma`) is lower, full-thrust commands clip at
  `throttle_max`; retrain with the measured profile.

## First-flight checklist

- [ ] Checkpoint is CTBR (`action_mode = 1`), whoop profile, trained with realism (delays,
      noise), from a bf16 (default) build. `ground.toml` `[sim]` and `[mapping]` match its
      config (`max_vel`, `max_omega`, `max_rate`, `sim_twr`).
- [ ] Thrust calibration filled in; `throttle_max` conservative (0.7-0.85).
- [ ] Calibration fresh (cameras not bumped); BA RMS < 0.5 px; spot-checked with a tape measure.
- [ ] LED layout measured; `layout_separation` warning absent.
- [ ] Bench test A, B, C passed today.
- [ ] Safety box fits the room with margin; tracking timeout 0.1 s.
- [ ] Hover target well inside the box; start position within the training spawn distance.
- [ ] Betaflight: ACRO, airmode, linear 570 deg/s rates, failsafe DROP, ARM on AUX1,
      ANGLE on AUX2 (verify with props off: AUX2 high + tilting the drone by hand spins up
      the low-side motors).
- [ ] Tracking lost in flight: ANGLE-mode hold at the learned hover throttle for 1 s, then
      0.9x for 0.5 s and the learned value again; it settles a few % below true hover
      (`[adapt]`), so expect a slowly accelerating descent rather than a hold. The policy
      resumes 0.15 s after tracking is back; disarm after `blind_timeout_s` (4 s). Lost
      below `blind_min_z` (0.15 m): disarm at once.
- [ ] Prop guards/ducts on, people out of the volume, soft floor, eye protection.
- [ ] Hand on SPACE. Sequence after `a`: 0.5 s arm hold at zero throttle, then a scripted
      take-off in ANGLE mode (climb at 0.3 m/s from tracked vertical speed, horizontal hold
      over the take-off spot, `[flight]` in `ground.toml`) until the tracked height passes
      `handover_z` (0.25 m), then the bedroom policy flies to `[target]`. No handover within
      3 s -> disarm. `l` = landing: the policy flies to 0.7 m above the spot, then a scripted
      ANGLE-mode descent at 0.3 m/s with the same hold, disarm 3 cm above the floor height
      recorded at arming. Leaving the safety box also triggers the scripted landing.
- [ ] After the flight: look at `logs/run-*.csv` (state, actions, channels per tick).

## Hardware-free testing

```bash
uv run pytest -s                       # prints parity and accuracy numbers
uv run python tools/synth_accuracy.py  # full tracking report (--width 640 for 640x480@60)
uv run python run.py --dry-run --synthetic --seconds 5   # main loop, synthetic cameras
```

The synthetic room is 3 x 3.5 x 2.5 m with PS3 Eye-like cameras high on the walls, 0.2 px
centroid noise, dropouts, merged blobs and unsynced frames.

## Known limitations

- Float32 (`--float`) checkpoints are not supported: the loader assumes the bf16 build's
  8-float alignment, like `src/puffercpu.c`. They load and give wrong actions.
- Angular rate comes from differentiating tracked attitude (about 0.4 rad/s error in the
  synthetic test, more under aggressive motion because of filter lag). The flight controller's
  gyro is better but would need ELRS telemetry at a high rate.
- The sim has no ground effect; take-off and landing are scripted (`flight.py`), not learned.
  The policy only flies between handover (0.25 m) and the landing command, with targets
  0.5-2.0 m high and 0.5 m from the walls, as in training.
- Tracking cost is about 2 ms per tick on an Apple M-series laptop in pure Python; measure on
  the target laptop (`run.py` warns when the loop falls behind).
