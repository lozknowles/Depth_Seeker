import argparse
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from depth_seeker import dependencies as deps
from depth_seeker.cli import build_parser, validate_args
from depth_seeker.export import resolve_intrinsics
from depth_seeker.processing import estimate_object_distance, find_image_files, make_video_output_path


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        deps.np = np

    def test_estimate_object_distance_uses_box_median(self):
        depth = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ]
        )

        self.assertEqual(estimate_object_distance(depth, box=(0, 0, 2, 2)), 3.0)

    def test_estimate_object_distance_filters_nonfinite_values(self):
        depth = np.array([[1.0, np.nan], [np.inf, 7.0]])
        mask = np.array([[1, 1], [1, 1]])

        self.assertEqual(estimate_object_distance(depth, mask=mask), 4.0)

    def test_make_video_output_path_uses_input_stem(self):
        output = make_video_output_path("clips/walk.mp4", "out", "video")

        self.assertEqual(output, Path("out") / "walk_depth_seeker.mp4")

    def test_make_video_output_path_accepts_output_name(self):
        output = make_video_output_path("clips/walk.mp4", "out", "video", "custom.mp4")

        self.assertEqual(output, Path("out") / "custom.mp4")

    def test_resolve_intrinsics_uses_synthetic_defaults(self):
        self.assertEqual(resolve_intrinsics(width=640, height=480), (640, 640, 320, 240))

    def test_resolve_intrinsics_preserves_calibrated_values(self):
        self.assertEqual(resolve_intrinsics(640, 480, fx=500, fy=501, cx=300, cy=301), (500, 501, 300, 301))

    def test_find_image_files_ignores_non_images(self):
        root = Path("images")

        with patch.object(Path, "is_file", return_value=False), patch.object(
            Path,
            "iterdir",
            return_value=iter([root / "sample.JPG", root / "notes.txt"]),
        ):
            files = find_image_files(root)

        self.assertEqual(files, [root / "sample.JPG"])

    def test_validate_args_rejects_bad_frame_stride(self):
        parser = build_parser()
        args = argparse.Namespace(
            input="0",
            mode="webcam",
            conf=0.35,
            frame_stride=0,
            max_frames=0,
            resize_width=0,
            pointcloud_step=2,
            metric=False,
            depth_model=None,
            fx=None,
            fy=None,
            cx=None,
            cy=None,
            output_video_name=None,
        )

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            validate_args(parser, args)

    def test_validate_args_rejects_partial_intrinsics(self):
        parser = build_parser()
        args = argparse.Namespace(
            input="0",
            mode="webcam",
            conf=0.35,
            frame_stride=1,
            max_frames=0,
            resize_width=0,
            pointcloud_step=2,
            metric=False,
            depth_model=None,
            fx=500,
            fy=None,
            cx=None,
            cy=None,
            output_video_name=None,
        )

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            validate_args(parser, args)


if __name__ == "__main__":
    unittest.main()
