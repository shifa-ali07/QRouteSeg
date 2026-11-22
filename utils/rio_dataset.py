import json
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_utils
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.llava.constants import DEFAULT_IMAGE_TOKEN
from model.segment_anything.utils.transforms import ResizeLongestSide


def is_rio_spec(name):
    return isinstance(name, str) and name.lower().startswith("rio|")


def parse_rio_split(name):
    """
    Supports:
      RIO|train
      RIO|common
      RIO|uncommon
    """
    parts = name.split("|")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid RIO spec: {name}. Use RIO|train, RIO|common, or RIO|uncommon"
        )

    split = parts[1].strip().lower()
    if split not in ["train", "common", "uncommon"]:
        raise ValueError(
            f"Invalid RIO split: {split}. Use train, common, or uncommon"
        )

    return split


def _load_json(path):
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    for key in ["annotations", "data", "items", "samples"]:
        if key in data and isinstance(data[key], list):
            return data[key]

    raise ValueError(f"Could not find annotation list in {path}")


def _find_first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p

    raise FileNotFoundError(
        "None of these paths exists:\n" + "\n".join(paths)
    )


def find_rio_annotation(base_image_dir, split):
    """
    Tries several common file names because different RIO downloads/repos
    may use slightly different annotation names.
    """
    rio_dir = os.path.join(base_image_dir, "rio")

    if split == "train":
        names = [
            "refcoco_task_train.json",
            "RIO_train.json",
            "train.json",
        ]
    elif split == "common":
        names = [
            "refcoco_task_test_common.json",
            "RIO_common_all_thing.json",
            "RIO_common.json",
            "test_common.json",
            "common.json",
        ]
    elif split == "uncommon":
        names = [
            "refcoco_task_test_uncommon.json",
            "RIO_uncommon_all_thing.json",
            "RIO_uncommon.json",
            "test_uncommon.json",
            "uncommon.json",
        ]
    else:
        raise ValueError(f"Unknown RIO split: {split}")

    candidates = [os.path.join(rio_dir, n) for n in names]
    return _find_first_existing(candidates)


def get_coco_image_path(base_image_dir, image_id, split, record=None):
    """
    Robust COCO2014 path finder.

    Your existing dataset.py uses:
      images/mscoco/images/train2014

    This function also checks:
      coco2014/train2014
      train2014
      images/train2014
    """
    if record is not None:
        for key in ["file_name", "filename", "image", "image_path"]:
            if key in record:
                value = record[key]

                if os.path.isabs(value) and os.path.exists(value):
                    return value

                candidates = [
                    os.path.join(base_image_dir, value),
                    os.path.join(base_image_dir, "rio", value),
                    os.path.join(base_image_dir, "images", value),
                    os.path.join(base_image_dir, "coco2014", value),
                ]

                for p in candidates:
                    if os.path.exists(p):
                        return p

    image_id = int(image_id)

    if split == "train":
        coco_split = "train2014"
        prefix = "train2014"
    else:
        coco_split = "val2014"
        prefix = "val2014"

    filename = f"COCO_{prefix}_{image_id:012d}.jpg"

    candidates = [
        os.path.join(base_image_dir, "images", "mscoco", "images", coco_split, filename),
        os.path.join(base_image_dir, "coco2014", coco_split, filename),
        os.path.join(base_image_dir, "images", coco_split, filename),
        os.path.join(base_image_dir, coco_split, filename),
    ]

    return _find_first_existing(candidates)


def decode_single_mask(seg, height, width):
    """
    Decode one RIO/COCO mask.

    Supports:
      - polygon
      - list of polygons
      - compressed RLE
      - uncompressed RLE
      - dense binary mask
    """
    if seg is None:
        return np.zeros((height, width), dtype=np.uint8)

    if isinstance(seg, np.ndarray):
        if seg.ndim == 3:
            seg = seg[..., 0]
        return (seg > 0).astype(np.uint8)

    if isinstance(seg, list):
        if len(seg) == 0:
            return np.zeros((height, width), dtype=np.uint8)

        # Dense H x W list.
        if (
            isinstance(seg[0], list)
            and len(seg) == height
            and len(seg[0]) == width
        ):
            return (np.array(seg) > 0).astype(np.uint8)

        # List of RLE dicts.
        if isinstance(seg[0], dict):
            out = np.zeros((height, width), dtype=np.uint8)
            for rle_item in seg:
                out |= decode_single_mask(rle_item, height, width)
            return out

        # COCO polygon.
        if all(isinstance(x, (int, float)) for x in seg):
            rles = mask_utils.frPyObjects([seg], height, width)
        else:
            rles = mask_utils.frPyObjects(seg, height, width)

        rle = mask_utils.merge(rles)
        decoded = mask_utils.decode(rle)

        if decoded.ndim == 3:
            decoded = decoded[..., 0]

        return (decoded > 0).astype(np.uint8)

    if isinstance(seg, dict):
        rle = dict(seg)

        # Some JSON files store compressed RLE counts as string.
        if isinstance(rle.get("counts", None), str):
            rle["counts"] = rle["counts"].encode("utf-8")

        # Uncompressed RLE counts are lists.
        if isinstance(rle.get("counts", None), list):
            rle = mask_utils.frPyObjects(rle, height, width)

        decoded = mask_utils.decode(rle)

        if decoded.ndim == 3:
            decoded = decoded[..., 0]

        return (decoded > 0).astype(np.uint8)

    raise TypeError(f"Unsupported mask type: {type(seg)}")


def decode_rio_mask_list(mask_list, height, width):
    """
    RIO has mask_list because one intention can refer to multiple objects.

    For LISA/VLTP, one intention should produce one binary target mask.
    So we union all object instance masks.
    """
    union = np.zeros((height, width), dtype=np.uint8)

    if mask_list is None:
        return union

    if isinstance(mask_list, dict):
        mask_list = [mask_list]

    for seg in mask_list:
        union |= decode_single_mask(seg, height, width)

    return union


class RIODataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    ignore_label = 255

    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        samples_per_epoch=None,
        precision="fp32",
        image_size=1024,
        num_classes_per_sample=3,
        exclude_val=False,
        rio_data="RIO|train",
        explanatory=0.1,
        random_sample=True,
    ):
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.vision_tower = vision_tower
        self.samples_per_epoch = samples_per_epoch
        self.precision = precision
        self.image_size = image_size
        self.num_classes_per_sample = num_classes_per_sample
        self.exclude_val = exclude_val
        self.explanatory = explanatory

        self.split = parse_rio_split(rio_data)
        self.random_sample = random_sample and self.split == "train"

        ann_path = find_rio_annotation(base_image_dir, self.split)
        self.records = _load_json(ann_path)

        self.transform = ResizeLongestSide(image_size)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(vision_tower)

        print(
            f"[RIO] split={self.split}, ann={ann_path}, "
            f"records={len(self.records)}, random_sample={self.random_sample}"
        )

    def __len__(self):
        if self.samples_per_epoch is not None:
            return int(self.samples_per_epoch)
        return len(self.records)

    def preprocess(self, x):
        x = (x - self.pixel_mean) / self.pixel_std

        h, w = x.shape[-2:]
        padh = self.image_size - h
        padw = self.image_size - w

        x = F.pad(x, (0, padw, 0, padh))
        return x

    def _get_record(self, idx):
        if self.random_sample:
            return random.choice(self.records)
        return self.records[idx % len(self.records)]

    def _get_expression(self, record):
        expr = record.get("expressions", "")

        if isinstance(expr, list):
            if len(expr) == 0:
                return ""
            return random.choice(expr).strip()

        return str(expr).strip()

    def _build_conversation(self, expression):
        """
        Important:
        The answer must contain [SEG], otherwise your LISA forward cannot
        extract pred_embeddings for SAM/VLTP guidance.
        """
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []

        question = (
            DEFAULT_IMAGE_TOKEN
            + "\n"
            + expression
            + " Please output segmentation mask."
        )

        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], "[SEG].")

        return conv.get_prompt(), question, expression

    def __getitem__(self, idx):
        last_error = None

        for _ in range(30):
            record = self._get_record(idx)

            try:
                image_id = record["image_id"]

                image_path = get_coco_image_path(
                    self.base_image_dir,
                    image_id=image_id,
                    split=self.split,
                    record=record,
                )

                image = cv2.imread(image_path)
                if image is None:
                    raise FileNotFoundError(f"Could not read image: {image_path}")

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                height = int(record.get("height", image.shape[0]))
                width = int(record.get("width", image.shape[1]))

                expression = self._get_expression(record)
                if expression == "":
                    idx = random.randint(0, len(self.records) - 1)
                    continue

                mask_list = record.get("mask_list", None)
                union_mask = decode_rio_mask_list(mask_list, height, width)

                if union_mask.sum() == 0:
                    idx = random.randint(0, len(self.records) - 1)
                    continue

                # CLIP/LLaVA image.
                image_clip = self.clip_image_processor.preprocess(
                    image,
                    return_tensors="pt",
                )["pixel_values"][0]

                # SAM image.
                image_sam = self.transform.apply_image(image)
                resize = image_sam.shape[:2]

                image_sam = torch.from_numpy(image_sam).permute(2, 0, 1).contiguous()
                image_sam = self.preprocess(image_sam)

                # One intention -> one union binary mask.
                masks = torch.from_numpy(union_mask).float().unsqueeze(0)

                label = torch.ones(height, width) * self.ignore_label

                conversation, question, sampled_class = self._build_conversation(
                    expression
                )

                conversations = [conversation]
                questions = [question]
                sampled_classes = [sampled_class]

                return (
                    image_path,
                    image_sam,
                    image_clip,
                    conversations,
                    masks,
                    label,
                    resize,
                    questions,
                    sampled_classes,
                )

            except Exception as e:
                last_error = e
                idx = random.randint(0, len(self.records) - 1)

        raise RuntimeError(f"RIO __getitem__ failed after retries: {last_error}")