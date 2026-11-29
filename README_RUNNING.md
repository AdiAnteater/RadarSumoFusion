# Running scenarios from the terminal

Every command works on Windows and Linux. Run them from the repo root with your
venv active. On Windows use `python`, on Linux `python3` (or `python` inside the venv).
Paths with `/` work on both.

## 1. One-time setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install -r dataset/requirements.txt
pip install traci sumolib carla==0.9.16
```

SUMO 1.27+. Any of these works:

| OS | Install | SUMO_HOME |
|---|---|---|
| Windows | Eclipse installer | set by the installer |
| Linux | `sudo apt install sumo sumo-tools` | optional (`/usr/share/sumo`) |
| Any | `pip install eclipse-sumo` | not needed |

The code finds `sumo`, `sumo-gui` and `netconvert` from `SUMO_HOME/bin` or `PATH`.
The GUIs need Tk (Linux: `sudo apt install python3-tk`). BEV videos need ffmpeg
(Linux: `sudo apt install ffmpeg`).

Start CARLA 0.9.16 before anything that touches CARLA:

```bash
# Windows
CarlaUE4.exe
# Linux (add -RenderOffScreen on a headless server)
./CarlaUE4.sh -RenderOffScreen
```

The SUMO network is already built. Only rebuild it if you change the .xodr:
`python traffic/build_network.py`.

## 2. Scenarios

To see where traffic can travel, run this with CARLA open on `Town10HD_Opt`.
**Cyan** marks vehicle and bicycle lanes. **Amber** marks pedestrian paths,
crosswalks, and outlines of walking areas. The overlay shows network access
across the map, regardless of which scenario is running.

```bash
python traffic/show_sumo_access.py --overview --duration 300
```

`--overview` moves the spectator overhead. Omit it to keep your current view.
The debug lines expire after the requested number of simulation seconds.

| # | Scenario | # | Scenario |
|---|---|---|---|
| 1 | Free flow | 7 | Aggressive lane changing |
| 2 | Moderate demand | 8 | Bottleneck / work zone |
| 3 | Heavy demand | 9 | Overtaking |
| 4 | Stop and go | 10 | Simultaneous multi-lane overtake |
| 5 | Mixed vehicles (bus stop) | 11 | Occlusion |
| 6 | Directional rush hour | | |

Common traffic flags (all commands below): `--density 1-100`, `--duration <s>`,
`--direction WB|EB|BOTH`, `--ambient-vehicles 0-100`, `--pedestrians 0-100`,
`--bicycles 0-100`.

## 3. SUMO only (no CARLA)

Check that every scenario behaves (headless, about 1 min for all 11):

```bash
python traffic/validate_scenarios.py --density 60 --duration 240 --ambient-vehicles 30 --pedestrians 20 --bicycles 10
python traffic/validate_scenarios.py --scenarios 4 8 11
```

Writes `traffic/validation_report.md` and `.json`.

Watch one scenario in sumo-gui:

```bash
python traffic/runner.py --scenario 3 --density 60 --duration 300 --gui
```

Unit tests: `python traffic/tests/test_demand.py` (same for the other `test_*.py` files).

## 4. SUMO mirrored into CARLA (no recording)

With CARLA running:

```bash
python traffic/runner.py --scenario 3 --density 60 --duration 300 --pedestrians 20 --bicycles 10
```

The headless standalone runner paces SUMO by wall time while CARLA runs asynchronously. Ctrl+C stops it and removes its actors.
GUI version: `python traffic/gui_launcher.py`.

If a hard-killed run left actors behind: `python traffic/clear_carla_actors.py --walkers`.

### V2 traffic-only co-simulation

Use a dedicated asynchronous CARLA server on `Town10HD_Opt`. The command runs the selected scenario in headless SUMO and mirrors its actors and corridor signal aspects into CARLA. It reports the paired frame count, peak actor counts and any deferred collision spawns.

```bash
python -m fusion.traffic_session --carla-port 2000 --scenario 1 --steps 800 --step-length 0.05 --pedestrians 12 --bicycles 8
```

The default mirror radius is 150 m. Use `--render-radius` to change it or `--no-cull` to mirror the whole map. `--stretch-signals static` uses the imported SUMO signal programs. Use `--ready-timeout` for simulator startup and `--rpc-timeout` for simulator calls. The command cleans up its actors and SUMO child, restores CARLA settings, and returns control of the signals to CARLA on exit. [Refactor progress](docs/refactor/PROGRESS.md)

Use `--diverse-traffic` for occasional lane changes on eligible multilane
roads and pedestrian trips to 10 unmarked crossings across Town10HD_Opt.
Pedestrians spawn outside the radar zone and wait for gaps before crossing.
The run seed controls the order of crossing sites and the lane-change
requests. SUMO checks lane-change gaps and route continuity. Longer runs or
higher pedestrian demand show more of the crossing sites. Use `--no-cull` to
keep actors visible throughout the map.

```bash
python -m fusion.traffic_session --scenario 1 --steps 8400 --density 55 --pedestrians 100 --ambient-vehicles 20 --bicycles 10 --diverse-traffic --no-cull
```

The flag also works with `run_fusion.py --engine v2`. In the campaign GUI, use
**Unmarked crossings and random lane changes (v2)**. Saved campaign JSON uses
`"diverse_traffic": true`.

## 5. Record a dataset (one scenario)

```bash
python run_fusion.py --scenario 3 --density 60 --duration 300 --radars 8 --rate-hz 20 --pedestrians 20 --bicycles 10
```

Output goes to `dataset/Data/sensor_capture_<timestamp>/`. Labeling and
post-processing run automatically (`--no-label`, `--no-postprocess` to skip).

### V2 single-run capture

Standard 20 Hz single runs use v2 by default. Start a dedicated asynchronous CARLA server on `Town10HD_Opt` with rendering enabled. Use `--carla-port` to select a separate server.

Use `--engine legacy` to reproduce a legacy single run. Single-run commands with a custom `--rate-hz` or `--tm-port` select legacy when the engine is omitted. To migrate a custom command, add `--engine v2` and remove `--tm-port`. V2 mirrors traffic directly from SUMO. The rate must have a whole-millisecond tick period. V2 verifies consecutive CARLA ticks at the requested interval before starting a capture. The bundled server passed at 20 and 40 Hz. If a rate fails the startup check, choose a verified rate or keep that command on legacy until the required rate is supported.

```bash
python run_fusion.py --engine legacy --scenario 3 --density 60 --duration 300 --radars 8 --rate-hz 20
```

The output includes the existing radar and camera CSVs, camera PNGs, actor geometry and sensor extrinsics. `capture_frames.jsonl` lists the received and missing sensors for each paired frame. `run_meta.json` summarizes completion and stream coverage. The existing Doppler and RCS postprocessing requires matched radar returns for calibration.

The [capture benchmark](docs/refactor/BENCHMARK.md) compares sensor coverage, traffic synchronization and recording time for the legacy and v2 engines.

V2 uses two camera PNG encoders by default. Set `DATASET_CAMERA_ENCODER_THREADS` to choose 1–8 workers. The writers share the same frame limit at every worker count.

For an exact step count and a specific new capture directory, use the lower-level command.

```bash
python -m fusion.traffic_session --scenario 1 --steps 600 --radars 8 --ambient-vehicles 30 --capture-dir dataset/Data/sensor_capture_v2_example --label
```

## 6. Record a campaign (several scenarios, one capture)

Write a campaign file (or save one from `python fusion_gui.py`).
`campaigns/example_campaign.json` runs scenarios 1, 3 and 4 back to back:

```bash
python run_fusion.py --campaign campaigns/example_campaign.json
python run_fusion.py --engine v2 --campaign campaigns/example_campaign.json
```

New campaigns in `fusion_gui.py` start with **v2** selected. The GUI and CLI both honor the engine in a saved or autosaved plan, and plans without an `engine` field use legacy. To run an older plan with v2, select **v2** before starting it in the GUI or pass `--engine v2` on the CLI. To prepare and validate a separate v2 copy without starting the simulators, run the following command with a new output filename.

```bash
python run_fusion.py --campaign campaigns/example_campaign.json --migrate-to-v2 my_campaign_v2.json
```

The converter preserves the source plan and its settings, sets the copy's engine to v2, and validates it before writing. Pass `--rate-hz 20` or `--rate-hz 40` if you intend to change the saved rate. `traffic_manager_port`, `sensor_settle_s`, and `cleanup_verify_s` are legacy settings. Review any custom values for those fields before switching the campaign. Load the new file in the GUI or run it with `--campaign my_campaign_v2.json` to verify the requested clock on your CARLA server.

V2 starts a fresh SUMO session for each row. Consecutive rows with the same sensor rig share a capture directory. Warm-up advances both simulators before recording starts. `segments.json` lists the inclusive CARLA frame range actually saved for each row. `campaign.json` reports completed, interrupted and skipped rows. The offline labeler uses `segments.json` to fill `segment_id` and `scenario_id` in `radar_data_labeled.csv`.

### Record different sites on Town10HD_Opt

Open a two-site example in the GUI or run the same plan headless.

```bash
python fusion_gui.py campaigns/mapwide_example.json
python run_fusion.py --campaign campaigns/mapwide_example.json --validate-campaign
python run_fusion.py --campaign campaigns/mapwide_example.json
```

Use **Add run → Configure rig** to place radars on the map or enter their exact CARLA world poses. The JSON `rig.radars` list takes `x`, `y`, `z` in world meters and `yaw`, `pitch`, `roll` in degrees. Each radar can also set `range_m`, `horizontal_fov_deg`, `vertical_fov_deg`, and `points_per_second`. A custom rig can include one RGB camera in `rig.camera` using the same pose fields. Omit `rig` to use the campaign's boulevard setup.

Under **Actor movement**, choose a scenario preset or load a SUMO `.rou.xml` file. A custom route file defines traffic on the bundled Town10HD_Opt network using SUMO edge IDs, types, departures, speeds, stops, and pedestrian walks. Define any named actor types in the file. The route file replaces the preset traffic and runs the network's normal signal programs. Relative `route_file` paths in JSON are resolved from the campaign file. Preset rows can independently override the campaign's diverse-traffic switch.

If the rig changes between rows, the campaign directory contains `capture_001`, `capture_002`, and so on. Each has its own sensor data, calibration, and segment manifest. The top-level `campaign.json` and `segments.json` map rows to their capture folders. For headless CARLA with an RGB camera, use off-screen rendering.

## 7. After a capture

Run these from `dataset/`:

```bash
cd dataset
# Re-label or re-post-process an existing capture
python capture/LabelRadarCapture.py --capture-dir Data/sensor_capture_XXXX
python capture/PostProcessDataset.py --capture-dir Data/sensor_capture_XXXX
# BEV video -> Data/sensor_capture_XXXX/bev.mp4
python tools/render_bev_video.py Data/sensor_capture_XXXX
# RCS and Doppler distributions -> Data/sensor_capture_XXXX/radar_distributions/
python tools/plot_rcs_doppler.py Data/sensor_capture_XXXX
```

## Stopping

Use Ctrl+C in the terminal or **Stop** in the GUI. In v2, the coordinator checks the request between paired steps, saves confirmed frames, releases the rig and the active SUMO session, and restores CARLA settings. Any later campaign rows are skipped. For v2 the CLI exits `0` on completion, `130` on interruption, and `1` on a run or finalization error.

When enabled, the scene cleanup and tree controls hide static environment objects until the map is reloaded.
