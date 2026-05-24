"""Export helpers for Depth Seeker outputs."""

from . import dependencies as deps


def export_pointcloud(depth_raw, image_bgr, output_path, sample_step=2):
    """Export an approximate uncalibrated point cloud from depth and color data."""
    h, w = depth_raw.shape
    fx = fy = max(h, w)
    cx, cy = w / 2, h / 2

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
