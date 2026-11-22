import argparse
import sys

sys.path.append(".")

import transformers

from model.llava import conversation as conversation_lib
from utils.rio_dataset import RIODataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--split", default="common", choices=["train", "common", "uncommon"])
    parser.add_argument("--vision_tower", default="openai/clip-vit-large-patch14")
    parser.add_argument(
        "--version",
        default="liuhaotian/llava-llama-2-13b-chat-lightning-preview",
    )
    parser.add_argument("--image_size", default=1024, type=int)
    args = parser.parse_args()

    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        model_max_length=1024,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[SEG]")

    ds = RIODataset(
        args.dataset_dir,
        tokenizer,
        args.vision_tower,
        samples_per_epoch=None,
        image_size=args.image_size,
        rio_data=f"RIO|{args.split}",
        random_sample=False,
    )

    print("len:", len(ds))

    sample = ds[0]

    (
        image_path,
        image,
        image_clip,
        conversations,
        masks,
        label,
        resize,
        questions,
        sampled_classes,
    ) = sample

    print("image_path:", image_path)
    print("image:", tuple(image.shape), image.dtype)
    print("image_clip:", tuple(image_clip.shape), image_clip.dtype)
    print("masks:", tuple(masks.shape), masks.dtype, "sum:", masks.sum().item())
    print("label:", tuple(label.shape), label.dtype)
    print("resize:", resize)
    print("question:", questions[0])
    print("sampled_classes:", sampled_classes)
    print("conversation_has_SEG:", "[SEG]" in conversations[0])
    print("conversation_preview:")
    print(conversations[0][:700])


if __name__ == "__main__":
    main()