"""Build a pseudo-LiDAR point cloud from an RGB image + depth map."""
import numpy as np


def depth_to_pointcloud(rgb, depth, fx_scale=0.9, depth_trunc=10.0, voxel_size=0.0):
    """Back-project an RGB-D pair into a colored Open3D point cloud.

    Camera intrinsics are *assumed* (fx = fy = fx_scale * width, principal point
    at the image centre) because real calibration is unavailable.

    rgb: uint8 array (H, W, 3), RGB order. depth: float array (H, W).
    """
    import open3d as o3d

    h, w = depth.shape
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    depth = np.ascontiguousarray(depth, dtype=np.float32)

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(rgb),
        o3d.geometry.Image(depth),
        depth_scale=1.0,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        w, h, fx_scale * w, fx_scale * w, w / 2, h / 2
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)
    # Flip so the cloud is upright when viewed in Open3D
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


def save_pointcloud(pcd, path):
    import open3d as o3d

    o3d.io.write_point_cloud(path, pcd)
