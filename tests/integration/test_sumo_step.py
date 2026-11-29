from itertools import count
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fusion.simulation_engine import SimulationEngine
from fusion.traffic_session import build_scenario_config, open_row_sumo
from traffic.diversity import RandomLaneSwitches, UNMARKED_ARMS
from traffic.stretch_signals import apply_corridor_priority
from traffic import validate_scenarios as validator

traci = validator.traci


class SumoStepIntegrationTests(unittest.TestCase):
    def run_session(self, initial_carla_frame, *, scenario=1, duration=10):
        fixed_delta_s = 0.05
        config, temp_files = validator.build_files(
            scenario_id=scenario,
            density=60,
            duration=duration,
            direction="BOTH",
            ambient_vehicles=0,
            pedestrians=0,
            bicycles=0,
            seed=42,
            step_length=fixed_delta_s,
        )
        try:
            traci.start([
                validator.sumo_binary(), "-c", config, "--no-step-log",
                "--duration-log.disable", "true",
            ])
            try:
                return self.step_session(initial_carla_frame, duration, fixed_delta_s)
            finally:
                traci.close()
        finally:
            for path in temp_files:
                Path(path).unlink(missing_ok=True)

    def step_session(self, initial_carla_frame, duration, fixed_delta_s):
        frame_ids = count(initial_carla_frame + 1)
        vehicle_ids_by_step = []

        def advance_sumo():
            traci.simulationStep()
            return traci.simulation.getTime()

        def read_traffic():
            vehicle_ids_by_step.append(tuple(sorted(traci.vehicle.getIDList())))

        self.assertEqual(traci.simulation.getDeltaT(), fixed_delta_s)
        engine = SimulationEngine(
            fixed_delta_s=fixed_delta_s,
            initial_sumo_time_s=traci.simulation.getTime(),
            initial_carla_frame=initial_carla_frame,
            advance_sumo=advance_sumo,
            sync_traffic=read_traffic,
            tick_carla=lambda: next(frame_ids),
        )
        step_count = round(duration / fixed_delta_s)
        frames = [engine.step() for _ in range(step_count)]
        self.assertEqual(frames[-1].sumo_time_s, duration)
        self.assertEqual(
            [frame.carla_frame for frame in frames],
            list(range(initial_carla_frame + 1, initial_carla_frame + step_count + 1)),
        )
        self.assertEqual(len(vehicle_ids_by_step), step_count)
        self.assertTrue(any(vehicle_ids_by_step))
        return [frame.sumo_time_s for frame in frames], vehicle_ids_by_step

    def test_repeated_sumo_sessions_pair_each_step_with_a_simulated_carla_frame(self):
        first = self.run_session(initial_carla_frame=500)
        second = self.run_session(initial_carla_frame=700)

        self.assertEqual(first, second)

    def test_short_multilane_overtake_run_starts_before_delayed_flows(self):
        times, _ = self.run_session(initial_carla_frame=900, scenario=10, duration=7)
        self.assertEqual(len(times), 140)

    def test_diverse_traffic_crosses_and_switches_lanes_across_the_map(self):
        duration, delta, seed = 420, 0.05, 42
        with TemporaryDirectory() as directory:
            config = build_scenario_config(
                directory, scenario=1, density=55, duration=duration, direction="BOTH",
                ambient_vehicles=20, pedestrians=100, bicycles=10, seed=seed,
                step_length=delta, diverse_traffic=True,
            )
            with open_row_sumo(config, delta, ready_timeout_s=15, rpc_timeout_s=10) as sumo:
                connection = sumo.connection
                net = connection.simulation.getOption("net-file")
                apply_corridor_priority(net, connection=connection, verbose=False)
                switches = RandomLaneSwitches(connection, seed, delta, scenario=1)
                requests, crossing_entries, crossed, completed = {}, {}, set(), set()
                vehicle = connection.vehicle
                change_lane = vehicle.changeLaneRelative

                def record_request(vid, direction, seconds):
                    requests[vid] = (vehicle.getRoadID(vid), vehicle.getLaneIndex(vid) + direction)
                    change_lane(vid, direction, seconds)

                with patch.object(vehicle, "changeLaneRelative", side_effect=record_request):
                    for index in range(round(duration / delta)):
                        sumo.advance()
                        switches.step()
                        self.assertEqual(connection.simulation.getCollidingVehiclesNumber(), 0)
                        self.assertEqual(connection.simulation.getStartingTeleportNumber(), 0)
                        if index % 10 == 0:
                            for pid in connection.person.getIDList():
                                if not pid.startswith("ped_stretch_jaywalk_"):
                                    continue
                                junction = pid.removeprefix("ped_stretch_jaywalk_").partition("_")[0]
                                road = connection.person.getRoadID(pid)
                                if road.startswith(f":{junction}_c"):
                                    position = connection.person.getPosition(pid)
                                    entry = crossing_entries.setdefault((pid, road), position)
                                    if dist(entry, position) >= 8:
                                        crossed.add(junction)
                            for vid in set(vehicle.getIDList()) & (requests.keys() - completed):
                                if (vehicle.getRoadID(vid), vehicle.getLaneIndex(vid)) == requests[vid]:
                                    completed.add(vid)
                self.assertEqual(crossed, {junction for junction, *_ in UNMARKED_ARMS})
                roads = {requests[vid][0] for vid in completed}
                self.assertGreaterEqual(len(roads - {"20", "-20"}), 4)
