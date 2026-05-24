"""Export helpers for Depth Seeker outputs."""

from . import dependencies as deps


def resolve_intrinsics(width, height, fx=None, fy=None, cx=None, cy=None):
    if fx is None:
        fx = max(height, width)
    if fy is None:
        fy = max(height, width)
    if cx is None:
        cx = width / 2
    if cy is None:
        cy = height / 2

    return fx, fy, cx, cy


def export_pointcloud(depth_raw, image_bgr, output_path, sample_step=2, fx=None, fy=None, cx=None, cy=None):
    """Export a PLY point cloud from depth and color data."""
    h, w = depth_raw.shape
    fx, fy, cx, cy = resolve_intrinsics(w, h, fx=fx, fy=fy, cx=cx, cy=cy)

    points = []

    for y in range(0, h, sample_step):
        for x in range(0, w, sample_step):
            z = float(depth_raw[y, x])
            if not deps.np.isfinite(z) or z <= 0:
                continue

            x3d = (x - cx) * z / fx
            y3d = (y - cy) * z / fy
            b, g, r = image_bgr[y, x]

            points.append((x3d, y3d, z, int(r), int(g), int(b)))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")

        for point in points:
            f.write("{} {} {} {} {} {}\n".format(*point))
