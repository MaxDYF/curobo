# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Focused Warp tests for mesh SDF broad-phase behavior."""

# Standard Library
from typing import Any

# Third Party
import pytest
import torch
import trimesh
import warp as wp

# CuRobo
from curobo._src.geom.collision.wp_collision_kernel import sphere_obstacle_collision_kernel
from curobo._src.geom.data import data_mesh
from curobo._src.geom.types import Mesh, SceneCfg
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.util.warp import get_warp_device_stream


_compute_local_sdf = wp.func(data_mesh.compute_local_sdf, module=__name__)
_compute_local_sdf_with_grad = wp.func(data_mesh.compute_local_sdf_with_grad, module=__name__)


@wp.kernel(enable_backward=False)
def _mesh_sdf_kernel(
    obs_set: Any,
    query_points: wp.array(dtype=wp.vec3),
    obs_local_idx: wp.int32,
    out_sdf: wp.array(dtype=wp.float32),
    out_sdf_with_grad: wp.array(dtype=wp.vec4),
):
    tid = wp.tid()
    local_pt = query_points[tid]
    out_sdf[tid] = _compute_local_sdf(obs_set, wp.int32(0), obs_local_idx, local_pt)
    out_sdf_with_grad[tid] = _compute_local_sdf_with_grad(
        obs_set, wp.int32(0), obs_local_idx, local_pt
    )


def _translated_box(name: str, center: list[float], extents: list[float]) -> Mesh:
    """Create a watertight box whose local-frame bbox is not at the origin."""
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    return Mesh(
        name=name,
        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        vertices=box.vertices.tolist(),
        faces=box.faces.reshape(-1).tolist(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mesh_sdf_aabb_early_out_preserves_query_semantics():
    """Keep near/inside hits exact while bypassing a guaranteed remote miss."""
    device_cfg = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)
    scene = SceneCfg(
        mesh=[
            _translated_box("small", [0.4, -0.2, 0.3], [0.02, 0.02, 0.02]),
            _translated_box("large", [2.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ]
    )
    mesh_data = data_mesh.MeshData.from_scene_cfg(
        scene, device_cfg, max_dist=0.1
    )
    mesh_warp = mesh_data.to_warp()

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # guaranteed outside the small bbox + query radius
            [0.44, -0.2, 0.3],  # 0.03 m from the small box surface
            [0.4, -0.2, 0.3],  # inside the small box
        ],
        dtype=torch.float32,
        device="cuda:0",
    )
    out_sdf = torch.empty(points.shape[0], dtype=torch.float32, device=points.device)
    out_sdf_with_grad = torch.empty(
        (points.shape[0], 4), dtype=torch.float32, device=points.device
    )

    device, stream = get_warp_device_stream(points)
    wp.launch(
        kernel=_mesh_sdf_kernel,
        dim=points.shape[0],
        inputs=[
            mesh_warp,
            wp.from_torch(points, dtype=wp.vec3),
            wp.int32(0),
            wp.from_torch(out_sdf),
            wp.from_torch(out_sdf_with_grad, dtype=wp.vec4),
        ],
        device=device,
        stream=stream,
    )
    wp.synchronize_device(device)

    # The remote miss keeps the configured positive miss distance and has no
    # gradient.  The near hit proves the small mesh is not limited by its bbox
    # radius, while the inside hit proves the larger query radius is retained.
    assert out_sdf[0].item() == pytest.approx(0.1, abs=1e-5)
    assert out_sdf[1].item() == pytest.approx(0.03, abs=1e-5)
    assert out_sdf[2].item() < 0.0
    torch.testing.assert_close(out_sdf, out_sdf_with_grad[:, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out_sdf_with_grad[0, 1:],
        torch.zeros(3, dtype=torch.float32, device=points.device),
        atol=1e-6,
        rtol=0.0,
    )

    # The large box has a 0.866 m bbox radius; a 0.1 m query would miss its
    # center.  This guards the deep-inside signed-distance behavior.
    deep_inside = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32, device="cuda:0")
    deep_sdf = torch.empty(1, dtype=torch.float32, device=points.device)
    deep_grad_sdf = torch.empty((1, 4), dtype=torch.float32, device=points.device)
    wp.launch(
        kernel=_mesh_sdf_kernel,
        dim=1,
        inputs=[
            mesh_warp,
            wp.from_torch(deep_inside, dtype=wp.vec3),
            wp.int32(1),
            wp.from_torch(deep_sdf),
            wp.from_torch(deep_grad_sdf, dtype=wp.vec4),
        ],
        device=device,
        stream=stream,
    )
    wp.synchronize_device(device)
    assert deep_sdf.item() == pytest.approx(-0.5, abs=1e-5)
    assert deep_grad_sdf[0, 0].item() == pytest.approx(deep_sdf.item(), abs=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mesh_sdf_works_through_sphere_collision_kernel():
    """Verify the collision caller sees remote miss as no penetration."""
    device_cfg = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)
    scene = SceneCfg(
        mesh=[
            _translated_box("small_collision", [0.4, -0.2, 0.3], [0.02, 0.02, 0.02])
        ]
    )
    mesh_data = data_mesh.MeshData.from_scene_cfg(scene, device_cfg, max_dist=0.1)

    spheres = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.01],
            [0.44, -0.2, 0.3, 0.02],
        ],
        dtype=torch.float32,
        device="cuda:0",
    )
    weight = torch.ones(1, dtype=torch.float32, device=spheres.device)
    activation_distance = torch.tensor([0.02], dtype=torch.float32, device=spheres.device)
    env_query_idx = torch.zeros(1, dtype=torch.int32, device=spheres.device)
    distance = torch.zeros(2, dtype=torch.float32, device=spheres.device)
    gradient = torch.zeros(8, dtype=torch.float32, device=spheres.device)

    device, stream = get_warp_device_stream(spheres)
    wp.launch(
        kernel=sphere_obstacle_collision_kernel,
        dim=2,
        inputs=[
            mesh_data.to_warp(),
            wp.from_torch(spheres, dtype=wp.vec4),
            wp.from_torch(weight),
            wp.from_torch(activation_distance),
            wp.from_torch(env_query_idx, dtype=wp.int32),
            wp.from_torch(distance),
            wp.from_torch(gradient),
            1,
            1,
            2,
            1,
            wp.uint8(0),
        ],
        device=device,
        stream=stream,
    )
    wp.synchronize_device(device)

    assert distance[0].item() == pytest.approx(0.0, abs=1e-6)
    assert distance[1].item() > 0.0
