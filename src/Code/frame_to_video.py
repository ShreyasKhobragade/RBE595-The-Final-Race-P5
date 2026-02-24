# video_utils.py
import cv2
import glob
import os
import numpy as np


def load_sorted_frames(folder, pattern="*.png"):
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    if not paths:
        raise FileNotFoundError(f"No frames in {folder}")
    return paths


def resize_keep_aspect(img, target_height):
    h, w = img.shape[:2]
    if h == target_height:
        return img
    scale = target_height / h
    new_w = int(w * scale)
    return cv2.resize(img, (new_w, target_height))


def make_side_by_side_video(dir1, dir2, output_path, fps=30, pattern="*.png"):
    frames1 = load_sorted_frames(dir1, pattern)
    frames2 = load_sorted_frames(dir2, pattern)

    n1, n2 = len(frames1), len(frames2)
    max_len = max(n1, n2)

    first1 = cv2.imread(frames1[0])
    first2 = cv2.imread(frames2[0])

    h1, w1 = first1.shape[:2]
    h2, w2 = first2.shape[:2]
    target_height = max(h1, h2)

    sample1 = resize_keep_aspect(first1, target_height)
    sample2 = resize_keep_aspect(first2, target_height)

    out_width = sample1.shape[1] + sample2.shape[1]
    out_height = target_height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))

    for i in range(max_len):
        idx1 = min(i, n1 - 1)
        idx2 = min(i, n2 - 1)

        img1 = cv2.imread(frames1[idx1])
        img2 = cv2.imread(frames2[idx2])

        img1 = resize_keep_aspect(img1, target_height)
        img2 = resize_keep_aspect(img2, target_height)

        img1 = cv2.resize(img1, (sample1.shape[1], target_height))
        img2 = cv2.resize(img2, (sample2.shape[1], target_height))

        combined = np.hstack((img1, img2))
        writer.write(combined)

    writer.release()
    print(f"[INFO] Saved side-by-side video → {output_path}")

def main():
    # ... your entire simulation code ...

    # Call side-by-side video generator at the end
    make_side_by_side_video(
        dir1="./output/run1_frames",
        dir2="./output/run2_frames",
        output_path="./output/comparison.mp4",
        fps=30,
        pattern="*.png",
    )

if __name__ == "__main__":
    main()