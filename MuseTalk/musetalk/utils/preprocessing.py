import sys
from .face_detection import FaceAlignment, LandmarksType
from os import listdir, path
import subprocess
import numpy as np
import cv2
import pickle
import os
import json
from mmcv.transforms import Compose
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmpose.apis import inference_topdown, init_model
from mmpose.structures import merge_data_samples
import torch
from tqdm import tqdm

# Initialise the MMPose model once per inference process.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config_file = "./musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py"
checkpoint_file = "./models/dwpose/dw-ll_ucoco_384.pth"
model = init_model(config_file, checkpoint_file, device=device)
pose_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)

# Initialise the face detector once per inference process.
face_device = "cuda" if torch.cuda.is_available() else "cpu"
fa = FaceAlignment(LandmarksType._2D, flip_input=False, device=face_device)

coord_placeholder = (0.0, 0.0, 0.0, 0.0)


def inference_topdown_batch(images):
    """Run the same top-down pose pipeline on a small CPU-friendly image batch."""
    scope = model.cfg.get("default_scope", "mmpose")
    if scope is not None:
        init_default_scope(scope)

    data_list = []
    for img in images:
        h, w = img.shape[:2]
        bbox = np.array([0, 0, w, h], dtype=np.float32)
        data_info = {
            "img": img,
            "bbox": bbox[None],
            "bbox_score": np.ones(1, dtype=np.float32),
        }
        data_info.update(model.dataset_meta)
        data_list.append(pose_pipeline(data_info))

    batch = pseudo_collate(data_list)
    with torch.no_grad():
        return model.test_step(batch)


def resize_landmark(landmark, w, h, new_w, new_h):
    w_ratio = new_w / w
    h_ratio = new_h / h
    landmark_norm = landmark / [w, h]
    landmark_resized = landmark_norm * [new_w, new_h]
    return landmark_resized


def read_imgs(img_list):
    frames = []
    print("reading images...")
    for img_path in tqdm(img_list):
        frame = cv2.imread(img_path)
        if frame is None:
            raise RuntimeError(f"Could not read frame: {img_path}")
        frames.append(frame)
    return frames


def get_bbox_range(img_list, upperbondrange=0):
    frames = read_imgs(img_list)
    batch_size_fa = 1
    batches = [frames[i:i + batch_size_fa] for i in range(0, len(frames), batch_size_fa)]
    coords_list = []
    landmarks = []
    if upperbondrange != 0:
        print("get key_landmark and face bounding boxes with the bbox_shift:", upperbondrange)
    else:
        print("get key_landmark and face bounding boxes with the default value")
    average_range_minus = []
    average_range_plus = []
    for fb in tqdm(batches):
        results = inference_topdown(model, np.asarray(fb)[0])
        results = merge_data_samples(results)
        keypoints = results.pred_instances.keypoints
        face_land_mark = keypoints[0][23:91]
        face_land_mark = face_land_mark.astype(np.int32)
        bbox = fa.get_detections_for_batch(np.asarray(fb))
        for j, f in enumerate(bbox):
            if f is None:
                coords_list += [coord_placeholder]
                continue
            half_face_coord = face_land_mark[29]
            range_minus = (face_land_mark[30] - face_land_mark[29])[1]
            range_plus = (face_land_mark[29] - face_land_mark[28])[1]
            average_range_minus.append(range_minus)
            average_range_plus.append(range_plus)
            if upperbondrange != 0:
                half_face_coord[1] = upperbondrange + half_face_coord[1]
            half_face_dist = np.max(face_land_mark[:, 1]) - half_face_coord[1]
            min_upper_bond = 0
            upper_bond = max(min_upper_bond, half_face_coord[1] - half_face_dist)
            f_landmark = (np.min(face_land_mark[:, 0]), int(upper_bond),
                          np.max(face_land_mark[:, 0]), np.max(face_land_mark[:, 1]))
            x1, y1, x2, y2 = f_landmark
            if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
                coords_list += [f]
            else:
                coords_list += [f_landmark]
    if average_range_minus:
        summary = f"Total frame:「{len(frames)}」 Manually adjust range : [ -{int(sum(average_range_minus) / len(average_range_minus))}~{int(sum(average_range_plus) / len(average_range_plus))} ] , the current value: {upperbondrange}"
    else:
        summary = f"Total frame:「{len(frames)}」 No valid face landmarks were detected."
    return summary


def get_landmark_and_bbox(img_list, upperbondrange=0):
    frames = read_imgs(img_list)
    # Small batches let MMPose use multiple CPU cores without changing model weights or precision.
    batch_size_fa = 4
    batches = [frames[i:i + batch_size_fa] for i in range(0, len(frames), batch_size_fa)]
    coords_list = []
    average_range_minus = []
    average_range_plus = []

    if upperbondrange != 0:
        print("get key_landmark and face bounding boxes with the bbox_shift:", upperbondrange)
    else:
        print("get key_landmark and face bounding boxes with the default value")

    processed = 0
    for fb in tqdm(batches):
        pose_results = inference_topdown_batch(fb)
        face_boxes = fa.get_detections_for_batch(np.asarray(fb))

        for pose_result, face_box in zip(pose_results, face_boxes):
            if face_box is None:
                coords_list.append(coord_placeholder)
                processed += 1
                continue

            keypoints = pose_result.pred_instances.keypoints
            face_land_mark = keypoints[0][23:91].astype(np.int32)
            half_face_coord = face_land_mark[29]
            range_minus = (face_land_mark[30] - face_land_mark[29])[1]
            range_plus = (face_land_mark[29] - face_land_mark[28])[1]
            average_range_minus.append(range_minus)
            average_range_plus.append(range_plus)

            if upperbondrange != 0:
                half_face_coord[1] = upperbondrange + half_face_coord[1]

            half_face_dist = np.max(face_land_mark[:, 1]) - half_face_coord[1]
            upper_bond = max(0, half_face_coord[1] - half_face_dist)
            f_landmark = (
                np.min(face_land_mark[:, 0]),
                int(upper_bond),
                np.max(face_land_mark[:, 0]),
                np.max(face_land_mark[:, 1]),
            )
            x1, y1, x2, y2 = f_landmark
            if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
                coords_list.append(face_box)
            else:
                coords_list.append(f_landmark)
            processed += 1

        face_pct = 28 + int(10 * processed / max(1, len(frames)))
        print(f"MUSE_FACE_PROGRESS:{face_pct}", flush=True)

    if average_range_minus:
        print("********************************************bbox_shift parameter adjustment**********************************************************")
        print(f"Total frame:「{len(frames)}」 Manually adjust range : [ -{int(sum(average_range_minus) / len(average_range_minus))}~{int(sum(average_range_plus) / len(average_range_plus))} ] , the current value: {upperbondrange}")
        print("*************************************************************************************************************************************")
    else:
        print(f"Total frame:「{len(frames)}」 No valid face landmarks were detected.")

    return coords_list, frames


if __name__ == "__main__":
    img_list = ["./results/lyria/00000.png", "./results/lyria/00001.png", "./results/lyria/00002.png", "./results/lyria/00003.png"]
    crop_coord_path = "./coord_face.pkl"
    coords_list, full_frames = get_landmark_and_bbox(img_list)
    with open(crop_coord_path, "wb") as f:
        pickle.dump(coords_list, f)
    for bbox, frame in zip(coords_list, full_frames):
        if bbox == coord_placeholder:
            continue
        x1, y1, x2, y2 = bbox
        crop_frame = frame[y1:y2, x1:x2]
        print("Cropped shape", crop_frame.shape)
    print(coords_list)
