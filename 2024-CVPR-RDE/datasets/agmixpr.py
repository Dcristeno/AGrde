import os.path as op
from typing import Iterable, List

from utils.iotools import read_json
from .bases import BaseDataset


class AGMixPR(BaseDataset):
    """
    AGMix-PR dataset.

    The released benchmark follows a CUHK-PEDES-like annotation style, but
    local copies may differ slightly in json filename and key naming. This
    loader accepts a few common variants to make server-side deployment less
    brittle.
    """

    dataset_dir = "AGMix_PR"
    annotation_candidates = (
        "AGMix_PR.json",
        "AGMix-PR.json",
        "agmix_pr.json",
        "agmix-pr.json",
        "reid_raw.json",
    )

    def __init__(self, root="", verbose=True):
        super(AGMixPR, self).__init__()
        self.dataset_dir = op.join(root, self.dataset_dir)
        self.img_dir = self.dataset_dir
        self.anno_path = self._resolve_annotation_path()
        self._check_before_run()

        self.train_annos, self.test_annos, self.val_annos = self._split_anno(self.anno_path)
        self.train, self.train_id_container = self._process_anno(self.train_annos, training=True)
        self.test, self.test_id_container = self._process_anno(self.test_annos)
        self.val, self.val_id_container = self._process_anno(self.val_annos)

        if verbose:
            self.logger.info("=> AGMix-PR Images and Captions are loaded")
            self.logger.info("=> Annotation file: {}".format(self.anno_path))
            self.show_dataset_info()

    def _resolve_annotation_path(self):
        for name in self.annotation_candidates:
            path = op.join(self.dataset_dir, name)
            if op.exists(path):
                return path
        return op.join(self.dataset_dir, self.annotation_candidates[0])

    def _split_anno(self, anno_path: str):
        train_annos, test_annos, val_annos = [], [], []
        annos = read_json(anno_path)
        for anno in annos:
            split = str(anno.get("split", "")).strip().lower()
            if split == "train":
                train_annos.append(anno)
            elif split == "test":
                test_annos.append(anno)
            elif split in {"val", "valid", "validation", "dev"}:
                val_annos.append(anno)
            else:
                raise KeyError("Unsupported split '{}' in {}".format(anno.get("split"), anno_path))
        return train_annos, test_annos, val_annos

    def _process_anno(self, annos: List[dict], training=False):
        pid_container = set()
        if training:
            raw_pids = sorted({self._get_pid(anno) for anno in annos})
            pid2label = {pid: idx for idx, pid in enumerate(raw_pids)}
            dataset = []
            image_id = 0
            for anno in annos:
                raw_pid = self._get_pid(anno)
                pid = pid2label[raw_pid]
                pid_container.add(pid)
                img_path = self._resolve_img_path(anno)
                for caption in self._get_captions(anno):
                    dataset.append((pid, image_id, img_path, caption))
                image_id += 1
            return dataset, pid_container

        img_paths = []
        captions = []
        image_pids = []
        caption_pids = []
        for anno in annos:
            pid = self._get_pid(anno)
            pid_container.add(pid)
            img_path = self._resolve_img_path(anno)
            img_paths.append(img_path)
            image_pids.append(pid)
            for caption in self._get_captions(anno):
                captions.append(caption)
                caption_pids.append(pid)
        dataset = {
            "image_pids": image_pids,
            "img_paths": img_paths,
            "caption_pids": caption_pids,
            "captions": captions,
        }
        return dataset, pid_container

    def _resolve_img_path(self, anno):
        rel_path = self._pick_first(anno, ("file_path", "img_path", "image_path", "image", "file_name"))
        if rel_path is None:
            raise KeyError("Cannot find image path key in annotation: {}".format(sorted(anno.keys())))
        rel_path = str(rel_path)
        if op.isabs(rel_path):
            return rel_path
        return op.join(self.img_dir, rel_path)

    def _get_pid(self, anno):
        pid = self._pick_first(anno, ("id", "pid", "identity", "person_id"))
        if pid is None:
            raise KeyError("Cannot find pid key in annotation: {}".format(sorted(anno.keys())))
        return int(pid)

    def _get_captions(self, anno):
        captions = self._pick_first(anno, ("captions", "caption", "texts", "descriptions"))
        if captions is None:
            raise KeyError("Cannot find caption key in annotation: {}".format(sorted(anno.keys())))
        if isinstance(captions, str):
            captions = [captions]
        if not isinstance(captions, Iterable):
            raise TypeError("Captions must be a string or iterable, got {}".format(type(captions)))
        cleaned = [str(caption).strip() for caption in captions if str(caption).strip()]
        if not cleaned:
            raise ValueError("Empty captions found for pid {}".format(self._get_pid(anno)))
        return cleaned

    @staticmethod
    def _pick_first(anno, keys):
        for key in keys:
            if key in anno:
                return anno[key]
        return None

    def _check_before_run(self):
        if not op.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not op.exists(self.anno_path):
            raise RuntimeError(
                "Annotation file is not available under '{}'. Tried: {}".format(
                    self.dataset_dir,
                    ", ".join(self.annotation_candidates),
                )
            )
