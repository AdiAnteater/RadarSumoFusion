"""World-space sensor placement for a custom campaign rig."""

from dataclasses import dataclass
from math import isfinite


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class SensorPose:
    x: float
    y: float
    z: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def errors(self):
        return [f"{key} must be a finite number" for key in ("x", "y", "z", "yaw", "pitch", "roll")
                if not _finite_number(getattr(self, key))]

    def transform(self):
        import carla

        return carla.Transform(
            carla.Location(x=self.x, y=self.y, z=self.z),
            carla.Rotation(yaw=self.yaw, pitch=self.pitch, roll=self.roll),
        )


@dataclass(frozen=True)
class RadarSpec(SensorPose):
    range_m: float | None = None
    horizontal_fov_deg: float | None = None
    vertical_fov_deg: float | None = None
    points_per_second: int | None = None

    def errors(self):
        errors = super().errors()
        if self.range_m is not None and (not _finite_number(self.range_m) or self.range_m <= 0):
            errors.append("range_m must be finite and positive")
        for key in ("horizontal_fov_deg", "vertical_fov_deg"):
            value = getattr(self, key)
            if value is not None and (not _finite_number(value) or not 0 < value < 180):
                errors.append(f"{key} must be greater than 0 and less than 180")
        pps = self.points_per_second
        if pps is not None and (type(pps) is not int or not 0 < pps <= 2**31 - 1):
            errors.append("points_per_second must be a positive CARLA integer")
        return errors

    def attributes(self):
        return {name: str(value) for name, value in (
            ("range", self.range_m), ("horizontal_fov", self.horizontal_fov_deg),
            ("vertical_fov", self.vertical_fov_deg), ("points_per_second", self.points_per_second),
        ) if value is not None}


@dataclass(frozen=True)
class RigSpec:
    radars: tuple[RadarSpec, ...] = ()
    camera: SensorPose | None = None

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or not isinstance(data.get("radars"), (list, tuple)):
            raise ValueError("rig must contain a radars list")
        camera = data.get("camera")
        return cls(tuple(RadarSpec(**radar) for radar in data["radars"]),
                   None if camera is None else SensorPose(**camera))

    def errors(self):
        errors = [] if self.radars else ["custom rig needs at least one radar"]
        for i, radar in enumerate(self.radars, 1):
            errors.extend(f"radar {i}: {error}" for error in radar.errors())
        if self.camera is not None:
            errors.extend(f"camera: {error}" for error in self.camera.errors())
        return errors
