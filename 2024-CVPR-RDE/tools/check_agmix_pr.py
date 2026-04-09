import argparse
import json
import os
from collections import Counter


ANNOTATION_CANDIDATES = (
    "AGMix_PR.json",
    "AGMix-PR.json",
    "agmix_pr.json",
    "agmix-pr.json",
    "reid_raw.json",
)


def resolve_annotation_path(dataset_dir):
    for name in ANNOTATION_CANDIDATES:
        path = os.path.join(dataset_dir, name)
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description="Inspect AGMix-PR dataset layout.")
    parser.add_argument("--root_dir", required=True, help="Directory that contains AGMix_PR/")
    args = parser.parse_args()

    dataset_dir = os.path.join(args.root_dir, "AGMix_PR")
    print("dataset_dir:", dataset_dir)
    print("dataset_dir_exists:", os.path.isdir(dataset_dir))
    if not os.path.isdir(dataset_dir):
        return 1

    annotation_path = resolve_annotation_path(dataset_dir)
    print("annotation_path:", annotation_path)
    if annotation_path is None:
        print("annotation_candidates:", ", ".join(ANNOTATION_CANDIDATES))
        return 2

    with open(annotation_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("num_annotations:", len(data))
    split_counter = Counter(str(item.get("split", "")).strip().lower() for item in data)
    print("splits:", dict(split_counter))

    if not data:
        return 3

    sample = data[0]
    print("sample_keys:", sorted(sample.keys()))

    path_key = next((key for key in ("file_path", "img_path", "image_path", "image", "file_name") if key in sample), None)
    print("path_key:", path_key)
    if path_key is not None:
        rel_path = sample[path_key]
        abs_path = rel_path if os.path.isabs(rel_path) else os.path.join(dataset_dir, rel_path)
        print("sample_rel_path:", rel_path)
        print("sample_abs_exists:", os.path.exists(abs_path))

    caption_key = next((key for key in ("captions", "caption", "texts", "descriptions") if key in sample), None)
    print("caption_key:", caption_key)
    if caption_key is not None:
        captions = sample[caption_key]
        if isinstance(captions, list):
            print("sample_caption_count:", len(captions))
            if captions:
                print("sample_caption_preview:", str(captions[0])[:200])
        else:
            print("sample_caption_preview:", str(captions)[:200])

    pid_key = next((key for key in ("id", "pid", "identity", "person_id") if key in sample), None)
    print("pid_key:", pid_key)
    if pid_key is not None:
        print("sample_pid:", sample[pid_key])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
