"""Video preprocessing, quality fusion, and latent metrics."""
from pathlib import Path

import cv2
import numpy as np
import torch


def sample_frames(video_path, target_fps=25):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError("Cannot open video: " + str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise ValueError("Video has invalid FPS")
    step, index = max(1, round(fps / target_fps)), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                yield index, index / fps, frame
            index += 1
    finally:
        cap.release()


def extract_video(video_path, output_path, feature_model, faceqnet, target_fps=25, device="cpu"):
    """Use RetinaFace and FaceQnet adapters; missing detections get q=0."""
    from retinaface import RetinaFace
    feature_model.to(device).eval()
    embeddings, quality, indices, times = [], [], [], []
    with torch.inference_mode():
        for index, timestamp, frame in sample_frames(video_path, target_fps):
            result = RetinaFace.detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = list(result.values()) if isinstance(result, dict) else []
            indices.append(index)
            times.append(timestamp)
            if not faces:
                embeddings.append(None)
                quality.append(0.0)
                continue
            box = max((f["facial_area"] for f in faces), key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
            if crop.size == 0:
                embeddings.append(None)
                quality.append(0.0)
                continue
            qimg = cv2.resize(crop, (224, 224))
            qtensor = torch.from_numpy(qimg.transpose(2,0,1).copy()).float().unsqueeze(0).to(device)
            q = float(faceqnet(qtensor).reshape(-1)[0].clamp(0, 1).cpu())
            gray = cv2.cvtColor(cv2.resize(crop, (197,197)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            x = np.repeat(gray[None], 3, axis=0)
            x = torch.from_numpy(((x - 128.8006) / 64.6497).copy()).unsqueeze(0).to(device)
            e = feature_model(x, return_embedding=True).reshape(-1).cpu().numpy()
            embeddings.append(e.astype(np.float32))
            quality.append(q)
    valid = next((x for x in embeddings if x is not None), None)
    if valid is None:
        raise ValueError("No face detected in video")
    e = np.stack([np.zeros_like(valid) if x is None else x for x in embeddings])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, embeddings=e, quality=np.asarray(quality, np.float32),
                        frame_index=np.asarray(indices), timestamp=np.asarray(times))
    return output_path


def quality_fusion(embeddings, quality):
    if embeddings.shape[:-1] != quality.shape:
        raise ValueError("quality shape must match all embedding dimensions except feature")
    return embeddings * quality.unsqueeze(-1).to(embeddings.dtype)


def latent_metrics(z, alpha=0.9, window=None):
    """Return windowed LSI/LVI arrays and EMA TDI for [time, latent] states."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or len(z) == 0:
        raise ValueError("z must be a non-empty [time, latent_dim] array")
    width = window or len(z)
    lsi, lvi = [], []
    for end in range(1, len(z) + 1):
        part = z[max(0, end-width):end]
        mu, sigma = part.mean(0), part.std(0) + 1e-8
        lsi.append(np.linalg.norm((part-mu)/sigma, axis=1).mean())
        lvi.append(np.square(part-mu).sum(1).mean())
    tdi, ema = [0.0], 0.0
    for i in range(1, len(z)):
        delta = np.linalg.norm(z[i]-z[i-1])
        ema = alpha*ema + (1-alpha)*delta
        tdi.append(ema)
    return {"LSI": np.asarray(lsi), "TDI": np.asarray(tdi), "LVI": np.asarray(lvi)}
