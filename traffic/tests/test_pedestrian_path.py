"""Pedestrian sidewalk lock and walking step, without CARLA.

    python traffic/tests/test_pedestrian_path.py
"""

import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TRAFFIC = os.path.dirname(HERE)
if TRAFFIC not in sys.path:
    sys.path.insert(0, TRAFFIC)

import pedestrian_path as ped  # noqa: E402
import validate_scenarios as val  # noqa: E402


class SidewalkLockTests(unittest.TestCase):
    def test_rejects_another_lane_even_a_metre_away(self):
        raw = (0.0, 0.0)
        locked = (0.2, 0.0)
        other_side = (0.2, 1.0)
        chosen = ped.choose_sidewalk_point(
            raw, other_side, locked, snap_max=3.0,
            nearest_lane=(7, 1), locked_lane=(7, 0))
        self.assertEqual(chosen, locked)

    def test_follows_the_same_sidewalk_as_it_walks(self):
        raw = (1.0, 0.0)
        locked = (0.2, 0.0)
        nearest = (1.1, 0.1)
        chosen = ped.choose_sidewalk_point(
            raw, nearest, locked, snap_max=3.0,
            nearest_lane=(7, 0), locked_lane=(7, 0))
        self.assertEqual(chosen, nearest)

    def test_lookup_follows_the_locked_pavement_plus_the_step(self):
        # SUMO is a metre into the road. The step is along the pavement.
        query = ped.sidewalk_query_point(
            raw=(1.0, 1.0), locked=(0.0, 0.0), prev_raw=(0.0, 1.0))
        self.assertEqual(query, (1.0, 0.0))

    def test_rendered_step_is_capped_at_the_walk(self):
        stepped = ped.step_toward((0.0, 0.0), (10.0, 0.0), sumo_moved=0.14)
        moved = math.hypot(stepped[0], stepped[1])
        self.assertAlmostEqual(moved, 0.14 + ped.CORRECTION_M)

    def test_a_stopped_walker_does_not_flicker_at_the_kerb(self):
        state = {
            "locked": (0.0, 0.0),
            "locked_lane": (7, 0),
            "rendered": (0.0, 0.0),
            "yaw": 0.0,
            "prev_raw": (0.2, 0.5),
            "crossing_ticks": 0,
        }
        # Same SUMO sample. The nearest pavement is the other side of the street.
        x, y, yaw, state = ped.next_pose(
            (0.2, 0.5), 180.0, "20_0", (0.0, 1.0), (7, 1), state, snap_max=3.0)
        self.assertEqual((x, y), (0.0, 0.0))
        self.assertEqual(yaw, 0.0)
        self.assertEqual(state["locked"], (0.0, 0.0))
        # The lane id flips to the walking area. They are still waiting.
        x, y, yaw, state = ped.next_pose(
            (0.2, 0.5), 180.0, ":189_w0_0", None, None, state, snap_max=3.0)
        self.assertEqual((x, y), (0.0, 0.0))
        self.assertEqual(yaw, 0.0)
        self.assertEqual(state["locked"], (0.0, 0.0))

    def test_a_real_crossing_is_approached_by_walking(self):
        state = {
            "locked": (0.0, 0.0),
            "locked_lane": (7, 0),
            "rendered": (0.0, 0.0),
            "yaw": 0.0,
            "prev_raw": (0.0, 2.0),
            "crossing_ticks": ped.CROSSING_COMMIT_TICKS - 1,
        }
        raw = (0.12, 2.0)
        x, y, yaw, state = ped.next_pose(
            raw, 180.0, ":189_c0_0", None, None, state, snap_max=3.0)
        moved = math.hypot(x, y)
        self.assertAlmostEqual(moved, 0.12 * ped.CATCHUP_FACTOR + ped.CORRECTION_M)
        self.assertGreater(math.hypot(x - raw[0], y - raw[1]), 1.0)
        self.assertNotAlmostEqual(yaw, 180.0, places=3)
        self.assertEqual(state["crossing_ticks"], ped.CROSSING_COMMIT_TICKS)
        # Still within snap of the pavement, so the lock is kept.
        self.assertEqual(state["locked"], (0.0, 0.0))

    def test_unmarked_connector_leaves_the_sidewalk_before_entering_the_crossing(self):
        state = {"locked": (0.0, 0.0), "rendered": (0.0, 0.0), "prev_raw": (0.0, 0.0)}
        args = ((0.0, 0.08), 90.0, ":841_w0_0", (0.0, 0.0), (7, 0), state)
        regular = ped.next_pose(*args, snap_max=3.0)
        unmarked = ped.next_pose(*args, snap_max=3.0, follow_crossing_connector=True)
        self.assertEqual(regular[:2], (0.0, 0.0))
        self.assertEqual(unmarked[:2], (0.0, 0.08))

    def test_lock_releases_only_after_a_real_crossing_and_distance(self):
        far = {
            "locked": (0.0, 0.0),
            "locked_lane": (7, 0),
            "rendered": (0.0, 0.0),
            "yaw": 0.0,
            "prev_raw": (0.0, 4.0),
            "crossing_ticks": 0,
        }
        _, _, _, early = ped.next_pose(
            (0.1, 4.0), 0.0, ":189_c0_0", None, None, far, snap_max=3.0)
        self.assertEqual(early["locked"], (0.0, 0.0))
        far["crossing_ticks"] = ped.CROSSING_COMMIT_TICKS - 1
        _, _, _, released = ped.next_pose(
            (0.1, 4.0), 0.0, ":189_c0_0", None, None, far, snap_max=3.0)
        self.assertIsNone(released["locked"])

    def test_first_tick_uses_the_target(self):
        x, y, yaw, state = ped.next_pose(
            (2.0, 0.5), 90.0, "20_0", (2.0, 0.0), (7, 0), None, snap_max=3.0)
        self.assertEqual((x, y), (2.0, 0.0))
        self.assertEqual(yaw, 90.0)
        self.assertEqual(state["locked"], (2.0, 0.0))
        self.assertEqual(state["locked_lane"], (7, 0))

    def test_crossing_lane_ids(self):
        self.assertTrue(ped.is_crossing_lane(":189_c0_0"))
        self.assertTrue(ped.is_crossing_lane(":189_w1_0"))
        self.assertFalse(ped.is_crossing_lane("20_0"))
        self.assertTrue(ped.is_zebra_crossing(":189_c0_0"))
        self.assertFalse(ped.is_zebra_crossing(":189_w1_0"))
        self.assertTrue(ped.is_walking_area(":19.18_w1_0"))
        self.assertFalse(ped.is_walking_area(":189_c0_0"))
        self.assertFalse(ped.is_walking_area("-20_0"))
        self.assertFalse(ped.is_zebra_crossing(":189_12_0"))   # vehicle internal lane

    def test_walking_area_never_uses_the_raw_road_position(self):
        # SUMO cuts the corner 4 m into the road; the pavement is at (0, 0).
        state = {"locked": (0.0, -1.0), "locked_lane": (7, 0),
                 "rendered": (0.0, -1.0), "yaw": 90.0,
                 "prev_raw": (3.5, 2.0), "crossing_ticks": 0}
        x, y, _, state = ped.next_pose(
            (4.0, 2.0), 90.0, ":719_w1_0", (0.0, 0.0), (9, 0), state, snap_max=3.0)
        self.assertLess(math.hypot(x, y + 1.0), 1.0)      # walked toward the kerb
        self.assertGreater(math.hypot(x - 4.0, y - 2.0), 3.0)
        # A new sidewalk lane round the corner is adopted on a walking area.
        self.assertEqual(state["locked_lane"], (9, 0))
        # No pavement found: hold the lock, never the road.
        x, y, _, state = ped.next_pose(
            (4.5, 2.0), 90.0, ":719_w1_0", None, None, state, snap_max=3.0)
        self.assertGreater(math.hypot(x - 4.5, y - 2.0), 3.0)

    def test_a_walking_area_does_not_count_as_a_crossing(self):
        state = {"crossing_ticks": ped.CROSSING_COMMIT_TICKS + 5}
        self.assertFalse(ped.crossing_will_be_real(state, ":189_w0_0"))
        self.assertTrue(ped.crossing_will_be_real(
            {"crossing_ticks": ped.CROSSING_COMMIT_TICKS - 1}, ":189_c0_0"))


class _CrossingShare:
    """Temporarily set SUMO_PED_CROSSING_SHARE for one test."""

    def __init__(self, value):
        self.value = value
        self.old = None

    def __enter__(self):
        self.old = os.environ.get("SUMO_PED_CROSSING_SHARE")
        os.environ["SUMO_PED_CROSSING_SHARE"] = str(self.value)

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("SUMO_PED_CROSSING_SHARE", None)
        else:
            os.environ["SUMO_PED_CROSSING_SHARE"] = self.old


class PedestrianRouteTests(unittest.TestCase):
    def test_most_walking_time_is_not_inside_junctions(self):
        # Guards the sidewalk corridors against parking people in junctions.
        # The crossing walks wait at the boulevard crosswalks on purpose, so
        # they are switched off here and checked in the test below.
        with _CrossingShare(0):
            self._check_sidewalk_corridors()

    def test_crossing_walks_use_boulevard_crosswalks(self):
        import traci
        with _CrossingShare(1.0):
            cfg, tmp = val.build_files(1, 40, 480, "BOTH", 0, 60, 0, 42, 0.1)
        log_path = tempfile.mktemp(suffix="_pedx.log")
        traci.start([val.sumo_binary(), "-c", cfg, "--start", "--log", log_path,
                     "--no-step-log"], label="pedx")
        used = set()
        try:
            import stretch_signals
            stretch_signals.apply_corridor_priority(val.runner.NET_FILE, verbose=False)
            # The crossing walks cross the boulevard on the CARLA zebras at
            # its two ends: :532_c2 (x_east) and :719_c1 (x_west). Their walk
            # from outside the radar zone takes a few minutes.
            for _ in range(4800):
                traci.simulationStep()
                for pid in traci.person.getIDList():
                    lane = traci.person.getLaneID(pid)
                    if lane.startswith(":532_c2") or lane.startswith(":719_c1"):
                        used.add(lane.split("_c")[0])
                if len(used) == 2:
                    break
        finally:
            traci.close()
            val._cleanup(tmp)
        self.assertEqual(used, {":532", ":719"},
                         msg=f"boulevard crosswalks used: {sorted(used)}")

    def _check_sidewalk_corridors(self):
        args = val.argparse.Namespace(
            density=40,
            duration=120,
            direction="BOTH",
            ambient_vehicles=0,
            pedestrians=20,
            bicycles=0,
            seed=42,
            step_length=0.1,
            stretch_signals="green",
        )
        log_path = tempfile.mktemp(suffix="_ped.log")
        res = val.run_one(1, args, log_path)
        self.assertGreater(res["pedestrians_seen"], 0, msg=res["problems"])
        self.assertGreater(res["ped_max_on_stretch"], 0)
        self.assertLess(
            res["ped_crossing_fraction"], 0.45,
            msg=f"crossing fraction {res['ped_crossing_fraction']}",
        )


if __name__ == "__main__":
    unittest.main()
