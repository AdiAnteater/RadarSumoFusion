"""Animate physics-disabled CARLA meshes from their mirrored movement."""

from math import atan2, cos, degrees, hypot, radians, sin, tau

import carla


MIN_MOVEMENT_M = 0.0001


class WheelAnimation:
    def __init__(self, actor):
        self._actor = actor
        # CARLA reports wheel radii in centimetres, in animation wheel order.
        self._wheels = tuple(
            (carla.VehicleWheelLocation(index), wheel.radius / 100)
            for index, wheel in enumerate(actor.get_physics_control().wheels)
            if wheel.radius > 0
        )
        self._travel_m = 0.0

    def advance(self, start, target, step_s):
        delta = target.location - start.location
        forward = start.get_forward_vector()
        travel = delta.x * forward.x + delta.y * forward.y
        if abs(travel) < MIN_MOVEMENT_M:
            return
        self._travel_m += travel
        for wheel, radius_m in self._wheels:
            pitch = -degrees(self._travel_m / radius_m) % 360
            self._actor.set_wheel_pitch_angle(wheel, pitch)


class WalkerJoint:
    def __init__(self, bone):
        self.name = bone.name
        self._neutral = bone.relative
        # The gait swings along the actor's forward direction. Convert its lateral
        # axis into this joint's parent frame since the rigs use different bone axes.
        component = bone.component
        lateral = component.inverse_transform(component.location + carla.Location(y=1))
        parent_axis = self._neutral.transform(lateral) - self._neutral.location
        self._axis = parent_axis.make_unit_vector()
        self._forward = self._neutral.get_forward_vector()
        self._right = self._neutral.get_right_vector()
        self._up = self._neutral.get_up_vector()

    def pose(self, angle_deg):
        sine, cosine = sin(radians(angle_deg)), cos(radians(angle_deg))
        axis = self._axis

        def rotate(vector):
            return vector * cosine + axis.cross(vector) * sine + axis * (axis.dot(vector) * (1 - cosine))

        forward, right, up = rotate(self._forward), rotate(self._right), rotate(self._up)
        horizontal = hypot(forward.x, forward.y)
        if horizontal > 1e-6:
            yaw = atan2(forward.y, forward.x)
            roll = atan2(-right.z, up.z)
        else:
            yaw = atan2(-right.x, right.y)
            roll = 0.0
        rotation = carla.Rotation(
            pitch=degrees(atan2(forward.z, horizontal)), yaw=degrees(yaw), roll=degrees(roll),
        )
        return self.name, carla.Transform(self._neutral.location, rotation)


class WalkingAnimation:
    def __init__(self, actor):
        self._actor = actor
        # One gait cycle covers two steps. Scale stride length to the walker rig.
        self._stride_m = max(0.6, 1.4 * actor.bounding_box.extent.z)
        self._phase = 0.0
        self._blend = 0.0
        self._joints = None

    def advance(self, start, target, step_s):
        travel = 0.0 if target is None else hypot(
            target.location.x - start.location.x, target.location.y - start.location.y,
        )
        if travel < MIN_MOVEMENT_M and self._blend == 0:
            return
        if self._joints is None:
            bones = {bone.name: bone for bone in self._actor.get_bones().bone_transforms}
            names = [f"crl_{joint}__{side}" for side in ("L", "R")
                     for joint in ("thigh", "leg", "foot", "arm", "foreArm")]
            if not bones:
                return
            self._joints = {name: WalkerJoint(bones[name]) for name in names if name in bones}
        if not self._joints:
            return

        if travel >= MIN_MOVEMENT_M:
            self._phase = (self._phase + tau * travel / self._stride_m) % tau
            transforms = []
            for side, phase in (("L", self._phase), ("R", self._phase + tau / 2)):
                swing = cos(phase)
                thigh = -24 * swing
                knee = 48 * max(0.0, -sin(phase))
                ankle = -0.65 * (thigh + knee)
                for joint, angle in (("thigh", thigh), ("leg", knee), ("foot", ankle),
                                     ("arm", 16 * swing), ("foreArm", -5 * (1 - swing))):
                    bone = self._joints.get(f"crl_{joint}__{side}")
                    if bone is not None:
                        transforms.append(bone.pose(angle))
            self._actor.set_bones(carla.WalkerBoneControlIn(transforms))

        desired_blend = min(1.0, travel / (0.6 * step_s))
        change = min(step_s / 0.15, abs(desired_blend - self._blend))
        if change:
            self._blend += change if desired_blend > self._blend else -change
            self._actor.blend_pose(self._blend)
