from load_data import load_colmap_data
from render import get_rays, sample_points_from_rays, volume_rendering
from model import position_encoding, SimpleNeRF

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ===== 1. load data =====
images, poses, H, W, focal = load_colmap_data(
    "../data/transforms_colmap.json",
    "../data/images/train",
    resize=(100, 100)
)

device = torch.device("cpu")

images = torch.tensor(images, dtype=torch.float32, device=device)
poses = torch.tensor(poses, dtype=torch.float32, device=device)

print("images shape:", images.shape)
print("poses shape:", poses.shape)
print("H, W, focal =", H, W, focal)

# ===== 2. hyperparameters =====
near = 2.0
far = 6.0
N_samples = 32
L = 10
num_iters = 2000
lr = 5e-4

# ===== 3. model =====
model = SimpleNeRF(in_dim=3 + 3 * 2 * L, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
loss_fn = nn.MSELoss()

loss_history = []

# ===== 4. training loop =====
for step in range(num_iters):
    idx = torch.randint(0, images.shape[0], (1,)).item()

    target_img = images[idx]   # (H, W, 3)
    pose = poses[idx]          # (4, 4)

    rays_o, rays_d = get_rays(H, W, focal, pose)
    pts, z_vals = sample_points_from_rays(rays_o, rays_d, near, far, N_samples)
    pts_encoded = position_encoding(pts, L=L)

    rgb, sigma = model(pts_encoded)
    rgb_map, _ = volume_rendering(rgb, sigma, z_vals)

    loss = loss_fn(rgb_map, target_img)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if step % 50 == 0:
        print(f"step {step}: loss = {loss.item():.6f}")

# ===== 5. plot loss =====
os.makedirs("../outputs", exist_ok=True)

plt.figure(figsize=(6, 4))
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("MSE Loss")
plt.title("Training Loss")
plt.tight_layout()
plt.savefig("../outputs/loss_curve.png")
plt.close()

# ===== 6. save one main comparison figure =====
with torch.no_grad():
    pose = poses[0]
    rays_o, rays_d = get_rays(H, W, focal, pose)
    pts, z_vals = sample_points_from_rays(rays_o, rays_d, near, far, N_samples)
    pts_encoded = position_encoding(pts, L=L)

    rgb, sigma = model(pts_encoded)
    rgb_map, _ = volume_rendering(rgb, sigma, z_vals)

    pred = rgb_map.cpu().numpy()
    gt = images[0].cpu().numpy()

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(gt)
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(pred)
plt.title("Rendered")
plt.axis("off")

plt.tight_layout()
plt.savefig("../outputs/train_view_0.png")
plt.close()

# ===== 7. save 5-6 training-view comparisons =====
os.makedirs("../outputs/train_views", exist_ok=True)

train_indices = [0, 10, 20, 30, 40, 50]

with torch.no_grad():
    for idx in train_indices:
        pose = poses[idx]

        rays_o, rays_d = get_rays(H, W, focal, pose)
        pts, z_vals = sample_points_from_rays(rays_o, rays_d, near, far, N_samples)
        pts_encoded = position_encoding(pts, L=L)

        rgb, sigma = model(pts_encoded)
        rgb_map, _ = volume_rendering(rgb, sigma, z_vals)

        pred = rgb_map.cpu().numpy()
        gt = images[idx].cpu().numpy()

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(gt)
        plt.title(f"Ground Truth {idx}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(pred)
        plt.title(f"Rendered {idx}")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(f"../outputs/train_views/train_view_{idx}.png")
        plt.close()

print("Saved:")
print(" - ../outputs/loss_curve.png")
print(" - ../outputs/train_view_0.png")
print(" - ../outputs/train_views/train_view_*.png")