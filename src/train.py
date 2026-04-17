from render import get_rays, sample_points_from_rays
from load_data import load_colmap_data
#from render import get_rays
import torch
from model import position_encoding
from model import position_encoding, SimpleNeRF
from render import get_rays, sample_points_from_rays, volume_rendering

images, poses, H, W, focal = load_colmap_data(
    "../data/transforms_colmap.json",
    "../data/images/train",
    resize=(200, 200)
)

print("images shape:", images.shape)
print("poses shape:", poses.shape)
print("H, W, focal =", H, W, focal)

pose0 = torch.tensor(poses[0], dtype=torch.float32)
rays_o, rays_d = get_rays(H, W, focal, pose0)

near = 2.0
far = 6.0
N_samples = 32

pts, z_vals = sample_points_from_rays(rays_o, rays_d, near, far, N_samples)

print("pts shape:", pts.shape)
print("z_vals shape:", z_vals.shape)
print("first z_vals:", z_vals[:5])
print("center ray first sample:", pts[H//2, W//2, 0])
print("center ray last sample:", pts[H//2, W//2, -1])

print("rays_o shape:", rays_o.shape)
print("rays_d shape:", rays_d.shape)
print("center ray direction:", rays_d[H//2, W//2])
print("top-left ray direction:", rays_d[0, 0])
print("bottom-right ray direction:", rays_d[-1, -1])

pts_encoded = position_encoding(pts, L=10)
model = SimpleNeRF(in_dim=63, hidden_dim=32)

rgb, sigma = model(pts_encoded)
rgb_map, weights = volume_rendering(rgb, sigma, z_vals)

print("rgb_map shape:", rgb_map.shape)
print("weights shape:", weights.shape)
print("center pixel color:", rgb_map[H//2, W//2])
print("center pixel weights sum:", weights[H//2, W//2].sum())

print("rgb shape:", rgb.shape)
print("sigma shape:", sigma.shape)
print("one rgb sample:", rgb[H//2, W//2, 0])
print("one sigma sample:", sigma[H//2, W//2, 0])

print("pts_encoded shape:", pts_encoded.shape)
print("one encoded point shape:", pts_encoded[H//2, W//2, 0].shape)
print("one encoded point:", pts_encoded[H//2, W//2, 0][:10])