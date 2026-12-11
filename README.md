<div align="center">

<h1>wifi-wall-mapping</h1>

<p><strong>Simulation of how accurately one Wi-Fi AP finds room walls from CSI multipath.</strong></p>

[![License](https://img.shields.io/github/license/zyx1121/wifi-wall-mapping?style=flat-square)](LICENSE)

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

</div>

![Wall detection rate against bandwidth, for 2, 4 and 8 AP antennas and 5 estimators](results/stage2/detect_vs_bw.png)

Wall detection rate for one client position at 30 dB SNR (100 random positions per point). Antennas help as much as bandwidth: with MUSIC, 8 antennas at 80 MHz find more walls than 4 antennas at 160 MHz.

Watch 3 APs map an apartment while a person walks through every room. The page shows the walls, the rooms and the signal map: [dev.zyx.tw/wall-mapping](https://dev.zyx.tw/wall-mapping).

A home AP sees each wall as an echo of the client. This repo measures how close to the true wall position the AP gets, as a function of bandwidth, antenna count, estimator and hardware error.

## Features

- **Synthesize CSI**: 802.11 tone grids for 80, 160 and 320 MHz at 6.425 GHz, with an exact wideband array response.
- **Compare 5 estimators**: IFFT, OMP, NOMP, joint angle and delay MUSIC, and Matrix Pencil.
- **Add hardware errors**: random packet phase, timing offset, antenna phase, AGC, 8-bit quantization and RF chain ripple.
- **Fuse client positions**: cluster candidate walls, test consistency and solve the unknown LoS length.
- **Close rooms**: cut the plane with the wall lines, then merge the cells that the walk connects.
- **Model wall materials**: reflection and transmission of layered walls from ITU-R P.2040.
- **Fit wall loss**: the direct-path amplitude gives the loss of each found wall and a radio map.
- **Track the phone**: an EKF fuses phone dead reckoning with the AP's direct-path angle and FTM range.

## Results

The reference setup is 160 MHz, 4 antennas and 30 dB.

| Stage | Question | Result |
|-------|----------|--------|
| 1 | Is the geometry exact? | Yes. Wall error with true path parameters is below 1e-14 m. |
| 1 | How exact must the path parameters be? | Median wall error stays at or below 0.3 m for length noise up to 0.5 m. |
| 2 | Which estimator, one client position? | MUSIC: median 0.04 m, p90 0.15 m, 75% of walls found. IFFT finds 24%. |
| 3 | Which hardware error hurts? | Antenna phase most. Without calibration, MUSIC finds 8% of walls instead of 71%. RF chain ripple lowers MUSIC to 52%. |
| 4 | Does fusion remove false walls? | Yes, with NOMP and known LoS length: 0.1 false walls per map at 100 positions. An unknown LoS length leaves 1.4. |
| 5 | Do the walls close into rooms? | Partly. On the held-out apartment, MUSIC at 160 MHz gives 3 of 5 rooms (mean IoU 0.40). The true walls give 5 of 5 (0.95). |
| 6 | Do real wall materials break it? | NOMP holds: 3 of 5 rooms, 5 of 7 walls. MUSIC takes a reflection as the direct path on 27% of links and drops to 1 room. |
| 7 | What does direct-path loss add? | The loss of each wall: 10 cm concrete fits 14.7 to 15.3 dB (true 15.6). With these losses the radio map error behind walls is 1.1 dB (median). |
| 8 | What if the phone position is unknown? | IMU plus angle plus FTM tracks the phone to 0.10 m (median) and keeps 2.3 of 5 rooms. FTM alone gives 0.23 m but jumpy positions, and the rooms fall apart. |
| 9 | Do more APs help? | Yes. 1 AP in the living room gives 3.0 of 5 rooms (mean IoU 0.41). Add 1 or 2 APs and NOMP gives 3.7 and 4.1 rooms (0.58 and 0.68). The best run gives 5 of 5 (0.92). |
| 10 | After one walk, where should the AP go? | The map from the walk picks a spot that raises the weakest 10% of the house by 1.7 to 7.3 dB. A pick from the distance only does as well. The true walls pick a spot 3 dB better. |
| 11 | Does it hold in real apartments? | No. On 12 Swiss Dwellings apartments, 3 APs find 2.9 to 3.9 of 9.1 inner walls and 1.4 to 1.8 of 5.8 rooms (IoU 0.27 to 0.36). True paths find 5.1 to 6.2 walls. Moving the AP gains 16 to 28 dB at the weakest spots. The map picks no better spot than the distance alone. |

Stage 3 at the reference setup, median wall error (m) and detection rate:

| Impairment | NOMP | MUSIC |
|------------|------|-------|
| none | 0.07, 0.72 | 0.04, 0.71 |
| all, antenna phase calibrated to 5 degrees | 0.09, 0.66 | 0.08, 0.49 |
| all, antenna phase uncalibrated | 0.28, 0.18 | 0.25, 0.09 |

Random packet phase, AGC and timing offset have no effect. The estimators use delay and angle relative to the LoS path, and these errors are common to all paths.

Stage 4 in 2D with all calibrated hardware errors, NOMP, 12 random rooms. Cells: median wall error (m), detection rate, false walls per map:

| LoS length | Bandwidth | 1 position | 10 positions | 100 positions |
|------------|-----------|------------|--------------|---------------|
| known | 160 MHz | 0.12, 0.61, 10.4 | 0.07, 0.83, 3.1 | 0.03, 0.92, 0.1 |
| known | 320 MHz | 0.06, 0.83, 11.1 | 0.02, 0.97, 5.3 | 0.02, 0.97, 0.4 |
| FTM, 0.3 m noise | 320 MHz | 0.13, 0.83, 11.1 | 0.06, 0.97, 5.6 | 0.03, 0.97, 0.3 |
| unknown | 320 MHz | not solvable | 0.14, 0.86, 7.3 | 0.06, 0.92, 1.4 |

MUSIC loses walls when it fuses more positions (160 MHz: 0.42 at 1 position, 0.25 at 100). The cause is not known yet. Floor and ceiling bounces (2.5D) leave 1.7 false walls per map with NOMP at 320 MHz.

Stage 5 on apartment B (held out, 3 walks, known LoS length, ideal hardware). A room counts when its IoU with a found room is 0.5 or more:

| Walls from | Mean IoU | Rooms | Walls found | False walls |
|------------|----------|-------|-------------|-------------|
| walk only | 0.07 | 0 / 5 | none | none |
| true walls | 0.95 | 5 / 5 | 7 / 7 | 0 |
| MUSIC, 160 MHz | 0.40 | 3.0 / 5 | 5 / 7 | 1.0 |
| NOMP, 160 MHz | 0.41 | 3.0 / 5 | 5 / 7 | 1.0 |
| NOMP, 320 MHz | 0.51 | 3.7 / 5 | 5 / 7 | 10.3 |

The AP sees few reflections from walls between 2 far rooms. Here those walls are the bedroom and bathroom wall and the kitchen and bedroom wall, so each pair of rooms becomes 1 room. A false wall near the AP splits the living room.

Stages 6 and 7 use walls from ITU-R P.2040. Plan `B` has 15 cm concrete outside and 12 cm brick and drywall inside. Plan `B-rc` has 10 cm concrete in place of the brick. The noise floor stays the same for every link, so walls lower the SNR. Radio map error in the rooms behind walls, NOMP at 160 MHz, median and p90 (dB):

| Prediction | B | B-rc |
|------------|---|------|
| free space | 1.7, 4.5 | 2.4, 10.8 |
| true walls, 5 dB each (TGax) | 2.0, 5.2 | 3.1, 6.8 |
| found walls, 5 dB each | 2.8, 7.1 | 2.5, 7.1 |
| found walls, fitted loss | 1.1, 4.7 | 1.7, 5.4 |

The fit reads the direct path at the known LoS length. The power rule of `relative_params` takes a reflection when a wall weakens the direct path, and then the concrete fits only 7 dB. Drywall fits 3.6 to 5.7 dB against 1.8 dB at normal incidence: most links cross it at a steep angle. The loss test removes the false wall near the AP, but the room count stays the same.

Stage 8 on plan B, NOMP at 160 MHz, phone IMU (4% step scale, 3 degrees of heading noise per step). The start heading is unknown except for `pdr`, which starts from the true pose:

| Positions from | Position error p50, p90 (m) | Walls found | False walls | Rooms |
|----------------|-----------------------------|-------------|-------------|-------|
| truth | 0, 0 | 5.0 / 7 | 4.3 | 3.0 / 5 |
| FTM only | 0.23, 0.54 | 4.0 / 7 | 2.3 | 0 / 5 |
| PDR only, known start | 0.15, 0.34 | 4.7 / 7 | 3.7 | 1.7 / 5 |
| IMU and angle | 0.40, 0.55 | 4.3 / 7 | 4.0 | 1.7 / 5 |
| IMU, angle and FTM | 0.10, 0.18 | 4.7 / 7 | 3.7 | 2.3 / 5 |

Without FTM, the IMU and the angle still find the LoS length to 0.38 m (median). The room step needs a smooth walk: noisy positions look like a person who walks through walls.

Stage 9 on plan B, NOMP at 160 MHz. Each room has 1 AP site on the middle of its longest outer wall. 1 AP sees a wall only where its mirror reflection lands on the wall. From the living room, no position of the walk sees the wall between bedroom A and the bathroom. The rows give the mean over the 3 walks and every set of rooms in the row:

| APs | Sets | Inner walls found | False walls | Rooms | Mean IoU |
|-----|------|-------------------|-------------|-------|----------|
| living room | 1 | 2.0 / 4 | 4.3 | 3.0 / 5 | 0.41 |
| 1 in another room | 4 | 2.1 / 4 | 1.8 | 0.9 / 5 | 0.21 |
| living room and 1 more | 4 | 3.2 / 4 | 6.2 | 3.7 / 5 | 0.58 |
| living room and 2 more | 6 | 3.8 / 4 | 8.0 | 4.1 / 5 | 0.68 |

With the true paths in place of NOMP, 1 AP in the living room gives 3.7 of 5 rooms and 3 APs give 4.3. So the AP sites limit the result more than the estimator does. NOMP needs the AP in the living room, where the walk spends most of its time. An AP in a small room alone finds less than 1 room.

Stage 10 on plan B, NOMP at 160 MHz. The AP starts at the site of 1 room and the phone walks once. We predict the 10th percentile of the received power (p10, the weakest spots) for 257 AP positions and take the best. The true plan scores the pick. The mean is over the 3 walks:

| AP now | Rooms found | p10 now (dBm) | p10 at the pick of the map | p10 at the pick of free space | Best p10 |
|--------|-------------|---------------|----------------------------|-------------------------------|----------|
| living room | 3.0 / 5 | -53.2 | -51.5 | -52.4 | -49.1 |
| kitchen | 2.7 / 5 | -57.2 | -52.7 | -52.4 | -49.1 |
| bedroom B | 0.7 / 5 | -53.8 | -51.9 | -52.4 | -49.1 |
| bedroom A | 0.0 / 5 | -59.6 | -52.3 | -52.4 | -49.1 |
| bathroom | 0.0 / 5 | -55.0 | -52.4 | -52.4 | -49.1 |

The true walls and materials pick the best spot, also with the direct path only. The true walls at 5 dB each reach -50.7 dBm. The map of 1 walk with 1 AP finds too few walls to beat free space. This plan is small, so the best spot is only 3 dB better than the middle of the house.

### Stage 11: real apartments

Stage 11 asks the questions of stages 9 and 10 on 12 real apartments from [Swiss Dwellings](https://zenodo.org/records/7788422) (CC BY 4.0). `wallmap/swiss.py` turns the wall, window, door and room polygons of each apartment into a plan:

- Each wall becomes 1 segment on its centre line, with its own thickness. The walls are cut at every door and window.
- A window is double glazing. The entrance door is 4.5 cm wood. Inner doors are open.
- Rooms with no wall between them (an open living room and kitchen) count as 1 room.
- The walk visits every room, with about 1 stop per 2 m². Each room with a long outer wall gets 1 AP site. The array cannot tell front from back, so each AP drops the positions behind it (3% of them).

The dataset has no materials, so 2 rules give them:

- swiss: outer walls are concrete of their own thickness. Inner walls of 15 cm or more are concrete (61% of them), and thinner ones are plasterboard on studs.
- taiwan: outer walls are 15 cm concrete. Inner walls are 12 cm brick.

Stage 11 settings are the same as for stage 9: NOMP at 160 MHz, P.2040 walls and the fixed noise floor. The table gives the mean over the AP sets of each apartment, then the mean over the 12 apartments. "Truth" closes the rooms over the true walls, which is the best that the room step can do:

| Walls | APs | Inner walls found | False walls | Rooms | IoU |
|-------|-----|-------------------|-------------|-------|-----|
| truth | - | 8.8 / 9.1 | 0.0 | 3.1 / 5.8 | 0.49 |
| swiss, NOMP | 1 | 1.1 / 9.1 | 1.1 | 0.4 / 5.8 | 0.12 |
| swiss, NOMP | 3 | 2.9 / 9.1 | 3.4 | 1.4 / 5.8 | 0.27 |
| swiss, true paths | 3 | 5.1 / 9.1 | 5.0 | 2.7 / 5.8 | 0.44 |
| taiwan, NOMP | 1 | 1.7 / 9.1 | 2.0 | 0.6 / 5.8 | 0.15 |
| taiwan, NOMP | 3 | 3.9 / 9.1 | 5.9 | 1.8 / 5.8 | 0.36 |
| taiwan, true paths | 3 | 6.2 / 9.1 | 9.0 | 2.7 / 5.8 | 0.46 |

The results:

- The sensing is the limit. Even the true paths show only 56 to 68% of the inner walls. Each AP sees a wall only where its mirror image falls on the wall.
- The thinner brick walls of the taiwan rule give more walls than the concrete of the swiss rule. More signal goes through them, so the phone sees reflections in more rooms.
- More APs bring more false walls. In a non-convex plan, an AP also sees reflections from rooms around a corner.
- The room step also fails on real plans. It cuts the plane along whole wall lines, and the many short walls of a real plan cut the rooms into pieces. With the true walls it finds only 3.1 of 5.8 rooms.

We tried a fix on 12 other apartments (the dev set, `swiss_pick.py` seed 1): extend each wall by 1.5 m, not to a whole line. With the true walls, this raises the test set from 3.1 to 4.4 rooms (IoU 0.49 to 0.65). With the sensed walls it makes the result worse (3 APs, swiss: 0.6 rooms, IoU 0.15). The sensed walls are shorter than the true walls, so 1.5 m does not close them. `results/stage11/rooms.json` holds both settings.

The second question, where to put the AP. The p10 is the 10th percentile of the received power over the house. The mean is over the 48 AP sites, per apartment first:

| Walls | p10 now | Pick of the map | Pick of free space | Best |
|-------|---------|-----------------|--------------------|------|
| swiss | -107.2 | -79.1 | -79.6 | -69.9 |
| taiwan | -72.8 | -57.0 | -57.1 | -55.4 |

Moving the AP from a room to the middle of the house gains 16 dB (taiwan) to 28 dB (swiss). The map from 1 walk does not beat free space. It is better by 0.5 dB in 6 to 15% of the runs and worse in 6 to 8%. With concrete walls, the true plan finds a spot 10 dB better than both. So a better map is worth more in a concrete house.

## Reproduce

```sh
uv sync
cd experiments
uv run python stage1.py
uv run python stage2.py 100
uv run python stage3.py 100
uv run python stage4.py 12
uv run python stage5.py
uv run python stage6.py
uv run python stage7.py
uv run python stage8.py
uv run python stage9.py
uv run python stage10.py
uv run python swiss_pick.py 12 0
uv run python stage11.py
```

Stage 11 needs `geometries.csv` from [Swiss Dwellings v3.0.0](https://zenodo.org/records/7788422) (CC BY 4.0, 1.1 GB). Set `SWISS_CSV` to its path. The default path is `../data/swiss-dwellings/geometries.csv`, next to the repo. Git does not keep the data.

Each script writes JSON and PNG files to `results/<stage>/`. `demo_walk.py` writes the walk that the web demo in `demo/` plays. On 8 CPU cores, stage 2 takes 29 minutes and stage 3 takes 15 minutes. Stage 4 takes 28 minutes, stage 5 takes 7 minutes and stage 6 takes 15 minutes. Stages 7 and 8 reuse the links of stage 6. Stage 9 takes about 25 minutes and stage 10 about 20 minutes. Stage 11 takes about 1 hour.

## How it works

```mermaid
flowchart LR
  A[Room and client position] --> B[Image-source paths]
  B --> C[CSI with hardware errors]
  C --> D[Estimator: angle and delay per path]
  D --> E[Mirror image of the client]
  E --> F[Wall = bisector of client and image]
  F --> G[Fuse many client positions]
```

The model is 2D. The AP is on one wall with a linear array, so it measures only the cosine of the angle. Wi-Fi gives delay relative to the LoS path, so the LoS length must be known, measured by FTM or solved by fusion. Floor and ceiling bounces are optional interference (2.5D).

## For AI agents

Facts for coding agents and LLM tools. The rules for changing the code are in [AGENTS.md](AGENTS.md).

- **Summary**: Monte Carlo simulation of wall localization from Wi-Fi CSI multipath with one AP.
- **Type**: research
- **Interfaces**: none
- **Install**: `uv sync`
- **Run**: `cd experiments && uv run python stage2.py 100`
- **Verify**: `uv run pytest -q`
- **Config**: none
- **Secrets**: none
- **Limits**: 2D only, rectangular rooms in stages 1 to 4. The Swiss Dwellings plans have no wall materials, so stage 11 assigns them by rule. No ray tracing or diffuse scattering yet. No hardware measurements yet.
- **Data**: stage 11 reads Swiss Dwellings v3.0.0 (CC BY 4.0, Zenodo 7788422), which you download yourself.

## Development

```sh
git clone https://github.com/zyx1121/wifi-wall-mapping && cd wifi-wall-mapping
uv sync
uv run pytest -q
```

CI runs the alint grep rules on pull requests.

## License

[MIT](LICENSE). The Swiss Dwellings data that stage 11 reads stays under CC BY 4.0.
