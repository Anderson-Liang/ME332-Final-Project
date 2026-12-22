"""Build the Gazebo worlds from the course geometry."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from me332_nav.maze import load_maze
from me332_nav.stairs import CARGO_CUBES, CUBES, LANE_Y, SURFACES, WIDTH


CUBE_SIZE = 0.05
CUBE_COLORS = {
    "red": "0.88 0.035 0.025 1",
    "green": "0.025 0.68 0.12 1",
    "blue": "0.04 0.19 0.90 1",
}


def element(parent, tag, value=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    child.text = value
    return child


def numbers(values):
    return " ".join(f"{value:.6g}" for value in values)


def box_model(world, name, pose, size, color, static=True, link_name="link", *, collidable=True):
    model = element(world, "model", name=name)
    element(model, "static", str(static).lower())
    element(model, "pose", numbers((*pose, 0, 0, 0)))
    link = element(model, "link", name=link_name)
    if not static:
        inertia = element(link, "inertial")
        mass = 0.032
        element(inertia, "mass", str(mass))
        tensor = element(inertia, "inertia")
        x, y, z = size
        for axis, square_sum in (("ixx", y*y + z*z), ("iyy", x*x + z*z), ("izz", x*x + y*y)):
            element(tensor, axis, numbers((mass * square_sum / 12,)))
    shapes = ("collision", "visual") if collidable else ("visual",)
    for shape in shapes:
        shape_element = element(link, shape, name=shape)
        box = element(element(shape_element, "geometry"), "box")
        element(box, "size", numbers(size))
    visual = link.find("visual")
    if not collidable:
        element(visual, "cast_shadows", "false")
    material = element(visual, "material")
    element(material, "ambient", color)
    element(material, "diffuse", color)
    element(material, "specular", "0.07 0.07 0.07 1")


def make_world(name):
    root = ET.Element("sdf", version="1.9")
    world = element(root, "world", name=name)
    physics = element(world, "physics", name="course_physics", type="ignored")
    element(physics, "max_step_size", "0.002")
    element(physics, "real_time_factor", "1.0")
    for filename, plugin in (
        ("physics", "Physics"),
        ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"),
        ("imu", "Imu"),
        ("contact", "Contact"),
    ):
        element(
            world, "plugin", filename=f"gz-sim-{filename}-system",
            name=f"gz::sim::systems::{plugin}",
        )
    scene = element(world, "scene")
    element(scene, "ambient", "0.55 0.57 0.62 1")
    element(scene, "background", "0.11 0.15 0.21 1")
    element(scene, "shadows", "true")
    light = element(world, "light", name="sun", type="directional")
    element(light, "pose", "0 0 8 0 0 0")
    element(light, "cast_shadows", "true")
    element(light, "diffuse", "0.93 0.92 0.89 1")
    element(light, "specular", "0.16 0.16 0.16 1")
    element(light, "direction", "-0.35 0.3 -0.8")
    attenuation = element(light, "attenuation")
    element(attenuation, "range", "1000")
    element(attenuation, "constant", "0.9")
    element(attenuation, "linear", "0.01")
    element(attenuation, "quadratic", "0.001")
    return root, world


def cubes(world, locations, *, prefix="me332"):
    for color, x, y in locations:
        box_model(
            world, f"{prefix}_{color}_cube", (x, y, CUBE_SIZE / 2), (CUBE_SIZE,) * 3,
            CUBE_COLORS[color], static=False, link_name="cube_link",
        )


def formatted(root):
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def maze_walls(world, maze, *, entrance=None, clockwise=False, y_offset=0.0):
    for wall in maze.walls():
        if wall.name == entrance:
            continue
        boundary = (
            wall.name.startswith("wall_ns") and (
                abs(wall.x - maze.origin[0]) < 1e-9
                or abs(wall.x - maze.origin[0] - maze.columns * maze.cell_size) < 1e-9
            )
            or wall.name.startswith("wall_ew") and (
                abs(wall.y - maze.origin[1]) < 1e-9
                or abs(wall.y - maze.origin[1] - maze.rows * maze.cell_size) < 1e-9
            )
        )
        paint = "0.12 0.22 0.31 1" if boundary else "0.23 0.42 0.51 1"
        x, y, dx, dy = wall.x, wall.y, wall.dx, wall.dy
        if clockwise:
            x, y, dx, dy = y, -x, dy, dx
        box_model(
            world, wall.name, (x, y + y_offset, maze.wall_height / 2),
            (dx, dy, maze.wall_height), paint,
        )


def stair_models(world, lane_y):
    for surface in SURFACES[:-1]:
        paint = "0.62 0.40 0.19 1" if surface.name == "ascending_3" else "0.46 0.28 0.16 1"
        box_model(
            world, f"stair_{surface.name}",
            ((surface.left + surface.right) / 2, lane_y, surface.height / 2),
            (surface.right - surface.left, WIDTH, surface.height), paint,
        )


def maze_world(maze):
    root, world = make_world("me332_maze")
    center_x = maze.origin[0] + maze.columns * maze.cell_size / 2
    center_y = maze.origin[1] + maze.rows * maze.cell_size / 2
    size = (maze.columns * maze.cell_size + 1.0, maze.rows * maze.cell_size + 1.0, 0.10)
    box_model(world, "maze_floor", (center_x, center_y, -0.05), size, "0.37 0.42 0.47 1")
    maze_walls(world, maze)
    cubes(world, maze.cubes)
    return formatted(root)


def steps_world(locations=CUBES):
    root, world = make_world("me332_steps")
    box_model(world, "steps_floor", (3.2, LANE_Y, -0.05), (7.4, 3.4, 0.10), "0.40 0.43 0.46 1")
    stair_models(world, LANE_Y)
    cubes(world, locations)
    return formatted(root)


def combined_world(maze):
    root, world = make_world("me332_combined")
    element(world.find("scene"), "grid", "false")
    box_model(world, "combined_floor", (3.25, -1.05, -0.05), (8.0, 9.8, 0.10), "0.37 0.42 0.47 1")

    # Paint the route on one continuous collision surface so its edges are flat.
    for name, x, y, dx, dy, paint in (
        ("start_pad", 0.8, LANE_Y, 0.76, 0.72, "0.50 0.56 0.57 1"),
        ("flat_bypass", 3.355, LANE_Y, 4.35, 1.60, "0.43 0.49 0.51 1"),
        ("far_landing", 6.29, 1.62, 1.52, 3.24, "0.50 0.56 0.57 1"),
    ):
        box_model(world, name, (x, y, 0.0015), (dx, dy, 0.001), paint, collidable=False)

    # Go2 faces +x at the start; its left is +y and its right is -y.
    stair_models(world, 2.50)
    maze_walls(world, maze, entrance="wall_ns_0_0", clockwise=True, y_offset=-1.20)

    cubes(world, CUBES)
    cubes(
        world, (("red", 6.45, 1.29), ("green", 6.45, 1.58), ("blue", 6.45, 1.87)),
        prefix="me332_far",
    )
    # Original maze cells (1,3), (2,1), and (3,3), respectively.
    cubes(
        world, (("red", 3.55, -3.10), ("green", 1.70, -3.57), ("blue", 3.70, -4.95)),
        prefix="me332_maze",
    )
    return formatted(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="me332_nav package directory")
    parser.add_argument("--maze-variant", choices=("long",), help="regenerate only the named maze")
    args = parser.parse_args()
    worlds = args.package / "worlds"
    worlds.mkdir(exist_ok=True)
    suffix = f"_{args.maze_variant}" if args.maze_variant else ""
    maze = load_maze(args.package / "config" / f"maze{suffix}.json")
    (worlds / f"me332_maze{suffix}.sdf").write_text(maze_world(maze), encoding="utf-8", newline="\n")
    if args.maze_variant:
        return
    (worlds / "me332_steps.sdf").write_text(steps_world(), encoding="utf-8", newline="\n")
    (worlds / "me332_steps_cargo.sdf").write_text(
        steps_world(CARGO_CUBES), encoding="utf-8", newline="\n",
    )
    (worlds / "自制楼梯迷宫混合地图.sdf").write_text(combined_world(maze), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
