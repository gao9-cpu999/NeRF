import os
import json
import numpy as np
from PIL import Image

def load_colmap_data(json_path, image_dir, resize=(200, 200)):
    with open(json_path, "r") as f:
        meta = json.load(f)

    frames = meta["frames"]

    images = []
    poses = []

    # 读取原始相机参数
    if "camera_angle_x" in meta:
        camera_angle_x = meta["camera_angle_x"]
    else:
        raise ValueError("JSON里没有 camera_angle_x")

    for frame in frames:
        file_path = frame["file_path"]

        # 兼容 ./images/xxx 或 xxx.png
        file_name = os.path.basename(file_path)
        if not (file_name.endswith(".png") or file_name.endswith(".jpg") or file_name.endswith(".jpeg")):
            possible_png = file_name + ".png"
            possible_jpg = file_name + ".jpg"
            if os.path.exists(os.path.join(image_dir, possible_png)):
                file_name = possible_png
            elif os.path.exists(os.path.join(image_dir, possible_jpg)):
                file_name = possible_jpg

        img_path = os.path.join(image_dir, file_name)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"找不到图片: {img_path}")

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        img = img.resize(resize)
        img = np.array(img).astype(np.float32) / 255.0

        images.append(img)
        poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

    images = np.stack(images, axis=0)
    poses = np.stack(poses, axis=0)

    H, W = resize[1], resize[0]

    # 按缩放后宽度重新计算 focal
    focal = 0.5 * W / np.tan(0.5 * camera_angle_x)

    return images, poses, H, W, focal
