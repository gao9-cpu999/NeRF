import torch

def get_rays(H, W, focal, c2w):
    """
    H, W: image height and width
    focal: focal length
    c2w: (4,4) camera-to-world pose matrix

    returns:
        rays_o: (H, W, 3) ray origins
        rays_d: (H, W, 3) ray directions
    """
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        indexing="xy"
    )

    # NeRF 常见相机坐标写法
    dirs = torch.stack([
        (i - W * 0.5) / focal,
        -(j - H * 0.5) / focal,
        -torch.ones_like(i)
    ], dim=-1)  # (H, W, 3)

    R = c2w[:3, :3]
    t = c2w[:3, 3]

    rays_d = torch.sum(dirs[..., None, :] * R, dim=-1)   # (H, W, 3)
    rays_o = t.expand(rays_d.shape)                      # (H, W, 3)

    return rays_o, rays_d

def sample_points_from_rays(rays_o, rays_d, near, far, N_samples, perturb=False):
    """
    rays_o: (H, W, 3)
    rays_d: (H, W, 3)

    returns:
        pts: (H, W, N_samples, 3)
        z_vals: (N_samples,)
    """
    device = rays_o.device

    z_vals = torch.linspace(near, far, N_samples, device=device)

    if perturb:
        mids = 0.5 * (z_vals[:-1] + z_vals[1:])
        upper = torch.cat([mids, z_vals[-1:]], dim=0)
        lower = torch.cat([z_vals[:1], mids], dim=0)
        t_rand = torch.rand_like(z_vals)
        z_vals = lower + (upper - lower) * t_rand

    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[None, None, :, None]

    return pts, z_vals

def volume_rendering(rgb, sigma, z_vals):
    """
    rgb:   (H, W, N_samples, 3)
    sigma: (H, W, N_samples, 1)
    z_vals:(N_samples,)

    returns:
        rgb_map: (H, W, 3)
        weights: (H, W, N_samples)
    """
    sigma = sigma.squeeze(-1)  # (H, W, N_samples)

    deltas = z_vals[1:] - z_vals[:-1]
    last_delta = torch.tensor([1e10], device=z_vals.device, dtype=z_vals.dtype)
    deltas = torch.cat([deltas, last_delta], dim=0)  # (N_samples,)

    alpha = 1.0 - torch.exp(-sigma * deltas[None, None, :])  # (H, W, N_samples)

    ones = torch.ones_like(alpha[..., :1])
    trans = torch.cumprod(
        torch.cat([ones, 1.0 - alpha[..., :-1] + 1e-10], dim=-1),
        dim=-1
    )  # (H, W, N_samples)

    weights = alpha * trans
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)  # (H, W, 3)

    return rgb_map, weights