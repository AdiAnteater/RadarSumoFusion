"""Optional, seeded variation for v2 traffic scenes."""

from math import ceil
from pathlib import Path
from random import Random
import subprocess
import xml.etree.ElementTree as ET

from .sumo_env import sumo_binary


# Unmarked priority-junction arms in the Town10HD_Opt OpenDRIVE network.
# Each pair is the two directions of the road being crossed.
UNMARKED_ARMS = (
    ("10.0", "0", "-0"), ("16.15", "-16", "16"), ("17.10", "10", "-10"),
    ("19.18", "19", "-19"), ("3.0", "0", "-0"), ("664", "1", "-1"),
    ("7.17", "17", "-17"), ("8.1", "-1", "1"), ("8.4", "-8", "8"),
    ("841", "20", "-20"),
)


def build_crossing_network(net_file, directory):
    """Build the optional network and return the matched pedestrian routes."""
    directory = Path(directory)
    connections = directory / "unmarked_crossings.con.xml"
    elements = ET.Element("connections")
    for node, first, second in UNMARKED_ARMS:
        ET.SubElement(elements, "crossing", node=node, edges=f"{first} {second}",
                      priority="false", width="2.0")
    ET.ElementTree(elements).write(connections, encoding="utf-8", xml_declaration=True)
    output = directory / "unmarked_crossings.net.xml"
    result = subprocess.run(
        [sumo_binary("netconvert"), "--sumo-net-file", str(net_file),
         "--connection-files", str(connections), "--walkingareas", "true",
         "--crossings.guess", "false", "--keep-nodes-unregulated.explicit", "true",
         "--output-file", str(output)],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"SUMO could not build the unmarked crossings: {result.stderr.strip()}")

    edges = {element.get("id"): element for element in ET.parse(output).findall("edge")}
    crossings = {
        (edge_id[1:].rsplit("_c", 1)[0], frozenset(edge.get("crossingEdges", "").split())): edge_id
        for edge_id, edge in edges.items() if edge.get("function") == "crossing"
    }
    walks = []
    for node, first, second in UNMARKED_ARMS:
        crossing = crossings.get((node, frozenset((first, second))))
        if crossing is None:
            raise RuntimeError(f"SUMO did not add the unmarked crossing at junction {node}")
        if node in ("19.18", "841"):
            # Approach the monitored stretch from the perimeter so the radar
            # corridor stays clear of spawn and despawn points.
            north = ("-6", "18", "19", "20") if node == "841" else ("-6", "18")
            south = ("-5", "-18", "-19", "-20") if node == "841" else ("-5", "-18")
            north_to_south = " ".join((*north, crossing, *reversed(south)))
            south_to_north = " ".join((*south, crossing, *reversed(north)))
            walks.append((
                (f"jaywalk_{node}_0", north_to_south, 35.0, 45.0),
                (f"jaywalk_{node}_1", south_to_north, 45.0, 35.0),
            ))
        else:
            start = _sidewalk_position(edges[first], node)
            end = _sidewalk_position(edges[second], node)
            walks.append((
                (f"jaywalk_{node}_0", f"{first} {crossing} {second}", start, end),
                (f"jaywalk_{node}_1", f"{second} {crossing} {first}", end, start),
            ))
    return str(output), walks


def _sidewalk_position(edge, node):
    sidewalk = next(lane for lane in edge.findall("lane") if lane.get("allow") == "pedestrian")
    length = float(sidewalk.get("length"))
    offset = min(12.0, length / 2)
    return offset if edge.get("from") == node else length - offset


class RandomLaneSwitches:
    """Request occasional adjacent-lane changes while SUMO retains its safety checks."""

    def __init__(self, connection, seed, step_length, scenario):
        self._connection = connection
        self._rng = Random(seed)
        self._check_every = ceil(1 / step_length)
        self._steps = 0
        self._requested = set()
        # Leave scenario-specific vehicles to their controller in scripted scenarios.
        self._ambient_only = scenario in (4, 7, 8, 9, 10, 11)

    def step(self):
        self._steps += 1
        if self._steps % self._check_every or self._rng.random() >= 0.35:
            return
        connection = self._connection
        vehicle = connection.vehicle
        candidates = sorted(vid for vid in vehicle.getIDList() if vid not in self._requested)
        self._rng.shuffle(candidates)
        for vid in candidates:
            if self._ambient_only and not vid.startswith("amb_veh_"):
                continue
            if vehicle.getVehicleClass(vid) != "passenger":
                continue
            # Bits 8 and 9 must retain gap checking for TraCI requests.
            if ((vehicle.getLaneChangeMode(vid) >> 8) & 3) < 2:
                continue
            speed = vehicle.getSpeed(vid)
            lane = vehicle.getLaneID(vid)
            if not lane or lane.startswith(":") or speed < 4:
                continue
            position = vehicle.getLanePosition(vid)
            # The configured lane change lasts three seconds. Leave room to
            # finish it before the next junction or unmarked crossing.
            if position < 5 or connection.lane.getLength(lane) - position < 3 * speed + 4:
                continue
            lane_index = vehicle.getLaneIndex(vid)
            edge = vehicle.getRoadID(vid)
            continuations = {data[0] for data in vehicle.getBestLanes(vid) if data[4]}
            directions = [-1, 1]
            self._rng.shuffle(directions)
            for direction in directions:
                if (f"{edge}_{lane_index + direction}" in continuations
                        and vehicle.couldChangeLane(vid, direction)):
                    vehicle.changeLaneRelative(vid, direction, 3)
                    self._requested.add(vid)
                    return
