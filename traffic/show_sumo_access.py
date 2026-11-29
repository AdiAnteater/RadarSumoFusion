"""Draw SUMO lane permissions in the CARLA spectator view."""

import argparse
from math import isfinite

from sumo_env import ensure_traci_importable

ensure_traci_importable()
import carla
from sumolib.net import readNet

from build_network import OUT_NET
from carla_sync import FALLBACK_Z, sumo_to_carla_xy_yaw


VEHICLE_CLASSES = ("passenger", "bus", "truck", "motorcycle", "bicycle")
VEHICLE_COLOR = carla.Color(0, 210, 255)
PEDESTRIAN_COLOR = carla.Color(255, 185, 35)


def access_paths():
    """Yield CARLA XY paths and their permitted actor types."""
    net = readNet(OUT_NET, withInternal=True, withPedestrianConnections=True)
    for edge in net.getEdges():
        for lane in edge.getLanes():
            vehicles = any(lane.allows(kind) for kind in VEHICLE_CLASSES)
            pedestrians = lane.allows("pedestrian")
            if not (vehicles or pedestrians):
                continue
            points = [sumo_to_carla_xy_yaw(x, y, 0)[:2] for x, y in lane.getShape()]
            if len(points) < 2:
                continue
            if edge.getFunction() == "walkingarea" and points[-1] != points[0]:
                points.append(points[0])
            yield points, vehicles, pedestrians


def draw_access(world, carla_map, duration, overview):
    counts = {"vehicles": 0, "pedestrians": 0}
    map_points = []
    debug = world.debug
    for points, vehicles, pedestrians in access_paths():
        locations = []
        for x, y in points:
            waypoint = carla_map.get_waypoint(carla.Location(x=x, y=y))
            road_z = waypoint.transform.location.z if waypoint is not None else FALLBACK_Z
            locations.append(carla.Location(x=x, y=y, z=road_z + 0.25))
        map_points.extend(locations)

        # On shared lanes, draw a narrow amber stripe inside the cyan line.
        if vehicles:
            for start, end in zip(locations, locations[1:]):
                debug.draw_line(start, end, 0.46, VEHICLE_COLOR, duration)
            counts["vehicles"] += 1
        if pedestrians:
            lift = carla.Location(z=0.02) if vehicles else carla.Location()
            thickness = 0.14 if vehicles else 0.36
            for start, end in zip(locations, locations[1:]):
                debug.draw_line(start + lift, end + lift, thickness, PEDESTRIAN_COLOR, duration)
            counts["pedestrians"] += 1

    if overview and map_points:
        xs = [point.x for point in map_points]
        ys = [point.y for point in map_points]
        height = 1.1 * max(max(xs) - min(xs), max(ys) - min(ys))
        world.get_spectator().set_transform(carla.Transform(
            carla.Location(x=(min(xs) + max(xs)) / 2, y=(min(ys) + max(ys)) / 2,
                           z=max(point.z for point in map_points) + height),
            carla.Rotation(pitch=-90),
        ))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--duration", type=float, default=120,
                        help="overlay lifetime in simulation seconds (default: 120)")
    parser.add_argument("--overview", action="store_true", help="move the spectator above the map")
    args = parser.parse_args()
    if not isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a finite positive number")

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    try:
        world = client.get_world()
        carla_map = world.get_map()
        if carla_map.name.rsplit("/", 1)[-1] != "Town10HD_Opt":
            parser.exit(1, f"Load Town10HD_Opt before drawing the overlay (current map: {carla_map.name}).\n")
        counts = draw_access(world, carla_map, args.duration, args.overview)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Could not draw the SUMO overlay: {exc}\n")

    print(f"Cyan: vehicles and bicycles ({counts['vehicles']} lanes).")
    print(f"Amber: pedestrians ({counts['pedestrians']} lanes and walking areas).")
    print(f"Overlay lifetime: {args.duration:g} simulation seconds.")


if __name__ == "__main__":
    main()
