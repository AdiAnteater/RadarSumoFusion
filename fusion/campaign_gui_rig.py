"""Tk editor for a run's world-space CARLA rig."""

from dataclasses import replace
from functools import lru_cache
from math import cos, radians, sin
import tkinter as tk
from tkinter import messagebox, ttk

from .campaign_rig import RadarSpec, RigSpec, SensorPose


@lru_cache(maxsize=1)
def _map_paths():
    from sumolib.net import readNet
    from traffic.carla_sync import sumo_to_carla_xy_yaw
    from traffic.runner import NET_FILE

    net = readNet(NET_FILE)
    return [
        (edge.getID(), [sumo_to_carla_xy_yaw(x, y, 0)[:2]
                        for x, y in edge.getShape(includeJunctions=True)])
        for edge in net.getEdges()
    ]


def _center_window(window, parent):
    window.update_idletasks()
    width, height = window.winfo_reqwidth(), window.winfo_reqheight()
    x = parent.winfo_rootx() + (parent.winfo_width() - width) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - height) // 2
    x = max(0, min(x, window.winfo_screenwidth() - width))
    y = max(0, min(y, window.winfo_screenheight() - height))
    window.geometry(f"+{x}+{y}")


class SensorDialog(tk.Toplevel):
    def __init__(self, parent, sensor):
        super().__init__(parent)
        self.title("Radar settings" if isinstance(sensor, RadarSpec) else "RGB camera settings")
        self.transient(parent)
        self.resizable(False, False)
        self.result = None
        self.sensor = sensor
        fields = ttk.Frame(self, padding=16)
        fields.pack(fill="both", expand=True)
        self.values = {}
        labels = {
            "x": "X (m)", "y": "Y (m)", "z": "Z (m)", "yaw": "Yaw (°)",
            "pitch": "Pitch (°)", "roll": "Roll (°)", "range_m": "Range (m)",
            "horizontal_fov_deg": "Horizontal field of view (°)",
            "vertical_fov_deg": "Vertical field of view (°)",
            "points_per_second": "Points per second",
        }
        for i, key in enumerate(sensor.__dataclass_fields__):
            value = getattr(sensor, key)
            var = tk.StringVar(value="" if value is None else f"{value:g}")
            self.values[key] = var
            ttk.Label(fields, text=labels[key]).grid(row=i, column=0, sticky="w", pady=3, padx=(0, 15))
            entry = ttk.Entry(fields, textvariable=var, width=16)
            entry.grid(row=i, column=1, sticky="ew", pady=3)
            if i == 0:
                entry.focus_set()
        if isinstance(sensor, RadarSpec):
            ttk.Label(fields, text="Blank radar settings use the campaign defaults.").grid(
                columnspan=2, sticky="w", pady=(5, 0))
        ttk.Button(fields, text="Apply sensor", command=self._apply).grid(column=1, sticky="e", pady=(10, 0))
        self.bind("<Return>", lambda _e: self._apply())
        self.bind("<Escape>", lambda _e: self.destroy())
        _center_window(self, parent)
        self.grab_set()

    def _apply(self):
        parsed = {}
        for key, var in self.values.items():
            raw = var.get().strip()
            try:
                parsed[key] = (
                    None if not raw and key not in SensorPose.__dataclass_fields__
                    else int(raw) if key == "points_per_second"
                    else float(raw)
                )
            except ValueError:
                messagebox.showerror("Invalid sensor", f"Enter a number for {key}.", parent=self)
                return
        sensor = replace(self.sensor, **parsed)
        errors = sensor.errors()
        if errors:
            messagebox.showerror("Invalid sensor", "\n".join(errors), parent=self)
            return
        self.result = sensor
        self.destroy()


class RigDialog(tk.Toplevel):
    def __init__(self, parent, initial):
        paths = _map_paths()
        super().__init__(parent)
        self.title("Custom sensor rig · Town10HD_Opt")
        self.transient(parent)
        self._paths = paths
        self.result = initial
        self.rig = initial if initial is not None else RigSpec()
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        sensors = ttk.Frame(self, padding=14)
        sensors.grid(row=0, column=0, sticky="nsew")
        ttk.Label(sensors, text="Sensors", font=("", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.table = ttk.Treeview(sensors, columns=("sensor", "position"), show="headings",
                                  selectmode="browse", height=10)
        self.table.heading("sensor", text="Sensor")
        self.table.heading("position", text="World position (m)")
        self.table.column("sensor", width=75, stretch=False)
        self.table.column("position", width=155)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Double-1>", lambda _e: self._edit())
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._draw())
        buttons = ttk.Frame(sensors)
        buttons.pack(fill="x", pady=6)
        ttk.Button(buttons, text="Add radar", command=self._add).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.camera_button = ttk.Button(buttons, text="Add camera", command=self._camera)
        self.camera_button.grid(row=0, column=1, sticky="ew")
        self.edit_button = ttk.Button(buttons, text="Edit", command=self._edit)
        self.edit_button.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.remove_button = ttk.Button(buttons, text="Remove", command=self._remove)
        self.remove_button.grid(row=1, column=1, sticky="ew", pady=4)

        preview = ttk.Frame(self, padding=(0, 14, 14, 14))
        preview.grid(row=0, column=1, sticky="nsew")
        ttk.Label(preview, text="Click the map to place a radar").pack(anchor="w", pady=(0, 6))
        self.map = tk.Canvas(preview, width=520, height=370, bg="#111d2e", highlightthickness=0)
        self.map.pack(fill="both", expand=True)
        self.map.bind("<Configure>", lambda _e: self._draw())
        self.map.bind("<Button-1>", self._place)
        self.map.bind("<Motion>", self._hover)
        self.pointer = ttk.Label(preview, text="Hover a road for its SUMO edge ID")
        self.pointer.pack(anchor="w", pady=(4, 0))
        actions = ttk.Frame(self, padding=(14, 0, 14, 14))
        actions.grid(row=1, column=0, columnspan=2, sticky="ew")
        ttk.Button(actions, text="Use campaign default", command=self._reset).pack(side="left")
        ttk.Button(actions, text="Use custom rig", command=self._apply).pack(side="right")
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        self._refresh()
        self.bind("<Escape>", lambda _e: self.destroy())
        _center_window(self, parent)
        self.grab_set()

    def _selection(self):
        selected = self.table.selection()
        return selected[0] if selected else ""

    def _refresh(self, select=""):
        self.table.delete(*self.table.get_children())
        for key, name, sensor in self._sensors():
            self.table.insert("", "end", iid=key, values=(name, f"{sensor.x:g}, {sensor.y:g}, {sensor.z:g}"))
        if select:
            self.table.selection_set(select)
        self.camera_button.configure(text="Edit camera" if self.rig.camera else "Add camera")
        self._draw()

    def _sensors(self):
        for i, radar in enumerate(self.rig.radars):
            yield str(i), f"R{i + 1}", radar
        if self.rig.camera:
            yield "camera", "C10", self.rig.camera

    def _draw(self):
        selected = self._selection()
        for button in (self.edit_button, self.remove_button):
            button.configure(state="normal" if selected else "disabled")
        self.map.delete("all")
        points = [point for _, line in self._paths for point in line]
        points.extend((sensor.x, sensor.y) for _, _, sensor in self._sensors())
        xs, ys = zip(*points)
        left, top = min(xs) - 8, min(ys) - 8
        width, height = self.map.winfo_width(), self.map.winfo_height()
        scale = min(width / (max(xs) + 8 - left), height / (max(ys) + 8 - top))
        offset_x = (width - (max(xs) + 8 - left) * scale) / 2 - left * scale
        offset_y = (height - (max(ys) + 8 - top) * scale) / 2 - top * scale
        self._projection = (scale, offset_x, offset_y)

        def project(x, y):
            return offset_x + x * scale, offset_y + y * scale

        for edge, line in self._paths:
            if len(line) >= 2:
                self.map.create_line(*(v for point in line for v in project(*point)),
                                     fill="#526780", width=2, tags=(f"edge:{edge}",))
        for key, name, sensor in self._sensors():
            color = "#73e5ef" if isinstance(sensor, RadarSpec) else "#ffcd86"
            x, y = project(sensor.x, sensor.y)
            yaw = radians(sensor.yaw)
            if isinstance(sensor, RadarSpec) and key == selected:
                fov = sensor.horizontal_fov_deg or 120
                radius = (sensor.range_m or 35) * scale
                self.map.create_arc(x - radius, y - radius, x + radius, y + radius,
                                    start=-sensor.yaw - fov / 2, extent=fov,
                                    outline=color, fill="#234259", stipple="gray50")
            self.map.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="")
            self.map.create_line(x, y, x + 16 * cos(yaw), y + 16 * sin(yaw), fill=color, arrow="last")
            self.map.create_text(x + 6, y - 7, text=name, fill=color, anchor="sw")

    def _sensor_dialog(self, sensor):
        dialog = SensorDialog(self, sensor)
        self.wait_window(dialog)
        self.grab_set()
        return dialog.result

    def _place(self, event):
        scale, x, y = self._projection
        self._add(round((event.x - x) / scale, 2), round((event.y - y) / scale, 2))

    def _hover(self, event):
        scale, x, y = self._projection
        text = f"X {(event.x - x) / scale:.1f} m    Y {(event.y - y) / scale:.1f} m"
        edges = [tag.removeprefix("edge:")
                 for item in self.map.find_overlapping(event.x - 3, event.y - 3, event.x + 3, event.y + 3)
                 for tag in self.map.gettags(item) if tag.startswith("edge:")]
        if edges:
            text += "    SUMO edge " + ", ".join(edges)
        self.pointer.configure(text=text)

    def _add(self, x=0, y=0):
        radar = self._sensor_dialog(RadarSpec(x, y, 3))
        if radar is not None:
            self.rig = replace(self.rig, radars=(*self.rig.radars, radar))
            self._refresh(str(len(self.rig.radars) - 1))

    def _camera(self):
        first = self.rig.radars[0] if self.rig.radars else SensorPose(0, 0, 3)
        camera = self._sensor_dialog(
            self.rig.camera or SensorPose(first.x, first.y, first.z + 5, yaw=first.yaw, pitch=-20),
        )
        if camera is not None:
            self.rig = replace(self.rig, camera=camera)
            self._refresh("camera")

    def _edit(self):
        key = self._selection()
        if key == "camera":
            self._camera()
        elif key:
            index = int(key)
            sensor = self._sensor_dialog(self.rig.radars[index])
            if sensor is not None:
                radars = list(self.rig.radars)
                radars[index] = sensor
                self.rig = replace(self.rig, radars=tuple(radars))
                self._refresh(key)

    def _remove(self):
        key = self._selection()
        if key == "camera":
            self.rig = replace(self.rig, camera=None)
        elif key:
            i = int(key)
            self.rig = replace(self.rig, radars=self.rig.radars[:i] + self.rig.radars[i + 1:])
        self._refresh()

    def _reset(self):
        self.result = None
        self.destroy()

    def _apply(self):
        errors = self.rig.errors()
        if errors:
            messagebox.showerror("Invalid rig", "\n".join(errors), parent=self)
            return
        self.result = self.rig
        self.destroy()
