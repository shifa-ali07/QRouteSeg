<div align="center">

# QRouteSeg: Query-Conditioned Dynamic Token Routing for Efficient Reasoning Segmentation

**InternVL3 + SAM ViT-H with Mixture-of-Depths token routing**

[Qualitative Results](#qualitative-results) | [Architecture](#architecture) | [Setup](#setup) | [Training](#training-example) | [Evaluation](#evaluation-and-reproducibility) | [Credits](#credit-and-licensing)

</div>

## Qualitative Results

QRouteSeg predicts segmentation masks from implicit natural-language
descriptions. The following example illustrates how segmentation
predictions vary across different routing capacities.

<p align="center">
  <img src="assets/qrouteseg/trainer-masks.png" width="100%">
</p>

<p align="center">
  <em>Qualitative comparison across routing capacities
  (0.3, 0.5, 0.7, 0.8 and 0.9) and ground truth (GT)
  on the ReasonSeg validation set.</em>
</p>

| Reasoning query | Model inference output |
| :--- | :--- |
| **Document storage**<br><br>“In an organized workspace, one might have a designated area to store important documents and files. What piece of furniture in the picture could be used for this purpose?”<br><br>**Target:** red filing cabinet / drawer unit | <img src="assets/filing_cabinet_inference.png" alt="Five inference visualizations highlighting the red filing cabinet" width="580"> |
| **Protecting eyes underwater**<br><br>“something that protects the woman's eyes from getting wet”<br><br>**Target:** swimmer's protective goggles | <img src="assets/snorkeler_capacity_comparison.png" alt="Inference across MoD capacities 0.3, 0.5, 0.7, 0.8, 0.9 with predicted segmentation masks below" width="580"> |

**MoD capacity comparison (second example).** From left to right, capacities are **0.3, 0.5, 0.7, 0.8 and 0.9**. Each input visualization is paired with its predicted binary mask underneath (white = foreground). The filing cabinet figure contains five views but does not show capacity labels or separate binary masks.

> **Note:** These images illustrate the model's predictions. Quantitative comparisons should use evaluation metrics and matched compute measurements; do not interpret the pictures alone as evidence of improved performance.

---

## Architecture

1. An image and text query are processed using InternVL3.
2. The hidden representation associated with the `[SEG]` token is projected into SAM prompt-embedding space.
3. SAM ViT-H extracts image features. Configurable router modules in later encoder blocks select tokens for deeper computation, using vanilla MoD or query-aware routing options.
4. SAM's mask decoder predicts a segmentation mask with the learned prompt.

This follows the **reasoning-segmentation paradigm of LISA**, but uses an InternVL3 backbone and experiments with token-routing inside SAM. It is not an official LISA release.

## Dense baseline architecture

![Dense baseline architecture: SAM image encoder and InternVL3 language-guided segmentation pipeline](assets/dense_baseline_architecture.png)

**Dense baseline (without MoD routing).** The input image is processed by SAM ViT-H to produce dense image embeddings. In parallel, InternVL3 processes the image and natural-language query. A hidden state corresponding to the `[SEG]` token provides a segmentation prompt for the SAM mask decoder, which predicts the target mask. The diagram is a **dense baseline** illustration and should not be interpreted as showing the MoD routers; the routing variants are implemented in the source code.

## Repository layout

```text
model/
  LISA_internvl3_mod_lora.py       # InternVL3 + SAM integration
  mod_lora_router.py              # vanilla routing logic
  query_aware_mod_router.py       # query-aware routing
  sam_lora.py                     # SAM LoRA support
  segment_anything/              # SAM implementation adapted for token routing
  llava/                         # inherited LISA/LLaVA helper modules
utils/                             # dataset loading, conversations, metrics
train_ds_internvl3.py             # InternVL3 training entry point
infer_internvl3_mod_save_masks.py # inference / predicted masks
estimate_vltp_mod_flops.py        # FLOPs estimation helper
requirements.txt                  # indicative core dependencies
requirements-lisa-legacy.txt      # historic LISA requirements (not current install target)
```

## Setup

Use a Linux environment with compatible NVIDIA drivers, CUDA and PyTorch. Install an **InternVL3-compatible** version of Transformers and optional efficient attention dependencies according to the upstream InternVL3 instructions. The historical LISA dependencies are not sufficient for InternVL3.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_ds_internvl3.py --help
```

Obtain the **InternVL3-8B-Instruct** model, **SAM ViT-H checkpoint**, and any relevant datasets from their respective owners and comply with their licenses. Provide local paths through script arguments. Training requires substantial GPU memory.

## Training example

Adapt the dataset paths and training parameters to your environment:

```bash
deepspeed --num_gpus=3 train_ds_internvl3.py \
  --version /path/to/InternVL3-8B-Instruct \
  --vision_tower /path/to/InternVL3-8B-Instruct \
  --vision_pretrained /path/to/sam_vit_h_4b8939.pth \
  --dataset_dir /path/to/datasets \
  --dataset 'sem_seg||refer_seg||vqa' \
  --val_dataset 'ReasonSeg|val' \
  --precision bf16 --image_size 1024 \
  --use_vanilla_mod \
  --vanilla_mod_layers '17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32' \
  --vanilla_mod_capacity 0.125 \
  --vanilla_mod_context_mode selected \
  --train_mask_decoder
```

Check `python train_ds_internvl3.py --help` for the complete set of required training arguments. This command is illustrative, not a verified reproduction recipe.

## Evaluation and reproducibility

Use the dataset readers in `utils/`, the inference helper, and FLOPs estimator. Benchmark measurements should specify whether compute counts are for **SAM only** or the full InternVL3 + SAM system. No unverified benchmark results are claimed in this release.

## Credit and licensing

This project builds on **[LISA](https://github.com/JIA-Lab-research/LISA)** (Lai et al., CVPR 2024), **[Segment Anything](https://github.com/facebookresearch/segment-anything)**, **[InternVL](https://github.com/OpenGVLab/InternVL)**, and the **[Mixture-of-Depths](https://arxiv.org/abs/2404.02258)** research direction. Code descended from LISA and its dependencies retains upstream notices; see `LICENSE` and upstream source repositories. Check licenses and attribution of any inherited third-party source before relicensing or redistribution.
