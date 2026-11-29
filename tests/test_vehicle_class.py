"""Vehicle class labels distinguish large vs normal-sized traffic blueprints."""

import unittest

from dataset.capture.CaptureRadarCameraData import (
    LARGE_VEHICLE_CLASSES,
    resolve_actor_class,
    return_class_for_match,
    vehicle_class_from_type_id,
)


class VehicleClassTests(unittest.TestCase):
    def test_project_traffic_blueprints(self):
        self.assertEqual(vehicle_class_from_type_id("vehicle.tesla.model3"), "car")
        self.assertEqual(vehicle_class_from_type_id("vehicle.bmw.grandtourer"), "car")
        self.assertEqual(vehicle_class_from_type_id("vehicle.carlamotors.carlacola"), "truck")
        self.assertEqual(vehicle_class_from_type_id("vehicle.carlamotors.european_hgv"), "truck")
        self.assertEqual(vehicle_class_from_type_id("vehicle.volkswagen.t2"), "bus")
        self.assertEqual(vehicle_class_from_type_id("vehicle.mitsubishi.fusorosa"), "bus")
        self.assertEqual(vehicle_class_from_type_id("vehicle.mercedes.sprinter"), "van")
        self.assertEqual(vehicle_class_from_type_id("vehicle.bh.crossbike"), "bicycle")
        self.assertEqual(vehicle_class_from_type_id("vehicle.gazelle.omafiets"), "bicycle")
        self.assertEqual(vehicle_class_from_type_id("vehicle.kawasaki.ninja"), "motorcycle")

    def test_offline_relabel_overrides_stale_car_class(self):
        self.assertEqual(
            resolve_actor_class("vehicle", "vehicle.carlamotors.carlacola", "car"),
            "truck",
        )
        self.assertEqual(
            resolve_actor_class("vehicle", "vehicle.volkswagen.t2", "car"),
            "bus",
        )
        self.assertEqual(
            resolve_actor_class("pedestrian", "walker.pedestrian.0001", "pedestrian"),
            "pedestrian",
        )

    def test_return_class_splits_large_vehicles(self):
        self.assertEqual(return_class_for_match("vehicle", "car"), "vehicle")
        self.assertEqual(return_class_for_match("vehicle", "van"), "vehicle")
        self.assertEqual(return_class_for_match("vehicle", "truck"), "large_vehicle")
        self.assertEqual(return_class_for_match("vehicle", "bus"), "large_vehicle")
        self.assertTrue(LARGE_VEHICLE_CLASSES >= {"truck", "bus", "trailer"})


if __name__ == "__main__":
    unittest.main()
