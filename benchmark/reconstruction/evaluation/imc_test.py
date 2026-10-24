# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for IMC dataset ground-truth preparation."""

from pathlib import Path

import numpy as np

import pycolmap

from .imc import DatasetIMC2023, DatasetIMC2024
from .utils import SceneInfo


def _write_fake_imc_scene(
    root: Path, scale_factor: float | None
) -> tuple[pycolmap.Reconstruction, Path]:
    scene_dir = root / "imc2023" / "train" / "heritage" / "cyprus"
    images_dir = scene_dir / "images"
    sfm_dir = scene_dir / "sfm"
    images_dir.mkdir(parents=True)
    sfm_dir.mkdir(parents=True)

    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 1
    options.num_frames_per_rig = 4
    options.num_points3D = 20
    rec = pycolmap.synthesize_dataset(options)
    for image in rec.images.values():
        (images_dir / image.name).write_bytes(b"jpg")
    rec.write_text(sfm_dir)
    if scale_factor is not None:
        (sfm_dir / "scale_factor.txt").write_text(
            f"{scale_factor}\n", encoding="ascii"
        )
    return rec, scene_dir


def test_imc_prepare_scene_applies_scale_factor_and_refreshes_stale_gt(
    tmp_path: Path,
) -> None:
    scale = 2.65693
    src_rec, scene_dir = _write_fake_imc_scene(tmp_path, scale_factor=scale)
    dataset = DatasetIMC2023(
        data_path=tmp_path,
        categories=[],
        scenes=[],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    infos = dataset.list_scenes()
    assert len(infos) == 1

    # Simulate an existing unscaled sparse_gt/ from before scale_factor support.
    infos[0].sparse_gt_path.mkdir(parents=True)
    src_rec.write(infos[0].sparse_gt_path)

    dataset.prepare_scene(infos[0])
    gt = pycolmap.Reconstruction(str(infos[0].sparse_gt_path))
    assert gt.num_images() == src_rec.num_images()
    assert (infos[0].sparse_gt_path / ".scale_factor").is_file()
    src_by_name = {im.name: im for im in src_rec.images.values()}
    for im in gt.images.values():
        np.testing.assert_allclose(
            im.projection_center(),
            scale * src_by_name[im.name].projection_center(),
            rtol=1e-5,
            atol=1e-6,
        )

    # Idempotent second call reuses scaled sparse_gt without rebuilding.
    dataset.prepare_scene(infos[0])
    assert (scene_dir / "sparse_gt" / ".scale_factor").is_file()


def test_imc_prepare_scene_without_scale_factor(tmp_path: Path) -> None:
    src_rec, _ = _write_fake_imc_scene(tmp_path, scale_factor=None)
    dataset = DatasetIMC2023(
        data_path=tmp_path,
        categories=[],
        scenes=[],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    infos = dataset.list_scenes()
    assert len(infos) == 1
    dataset.prepare_scene(infos[0])

    gt = pycolmap.Reconstruction(str(infos[0].sparse_gt_path))
    assert not (infos[0].sparse_gt_path / ".scale_factor").exists()
    src_by_name = {im.name: im for im in src_rec.images.values()}
    for im in gt.images.values():
        np.testing.assert_allclose(
            im.projection_center(),
            src_by_name[im.name].projection_center(),
            rtol=1e-5,
            atol=1e-6,
        )


def _write_sfm(sfm_path: Path, image_names: list[str]) -> None:
    reconstruction = pycolmap.Reconstruction()
    camera = pycolmap.Camera.create_from_model_name(
        1, "SIMPLE_PINHOLE", 100.0, 100, 100
    )
    reconstruction.add_camera_with_trivial_rig(camera)
    for image_id, name in enumerate(image_names, start=1):
        image = pycolmap.Image(
            name=name, camera_id=camera.camera_id, image_id=image_id
        )
        reconstruction.add_image_with_trivial_frame(
            image,
            pycolmap.Rigid3d(
                pycolmap.Rotation3d(),
                np.array([[float(image_id)], [0.0], [0.0]]),
            ),
        )
    sfm_path.mkdir(parents=True)
    reconstruction.write_text(sfm_path)


def test_prepare_scene_takes_the_on_disk_image_names(tmp_path: Path) -> None:
    scene_path = tmp_path / "imc2024" / "train" / "all" / "scene"
    image_path = scene_path / "images"
    image_path.mkdir(parents=True)
    for name in ("00001.png", "00002.png"):
        (image_path / name).touch()
    # The ground truth names the images jpg; one of them is not on disk.
    _write_sfm(scene_path / "sfm", ["00001.jpg", "00002.jpg", "00003.jpg"])

    scene_info = SceneInfo(
        dataset="imc2024",
        category="all",
        scene="scene",
        num_images=2,
        workspace_path=tmp_path / "workspace",
        image_path=image_path,
        sparse_gt_path=scene_path / "sparse_gt",
        has_camera_priors=False,
        colmap_extra_args=[],
    )
    dataset = DatasetIMC2024(tmp_path, [], [], tmp_path / "runs", "run")
    dataset.prepare_scene(scene_info)

    sparse_gt = pycolmap.Reconstruction(str(scene_info.sparse_gt_path))
    assert sorted(image.name for image in sparse_gt.images.values()) == [
        "00001.png",
        "00002.png",
    ]
