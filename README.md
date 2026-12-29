<h1 align="center">QRouteSeg</h1>
<p align="center"><strong>Query-Conditioned Dynamic Token Routing for Efficient Reasoning Segmentation</strong></p>
<p align="center">InternVL3 · SAM ViT-H · Mixture-of-Depths</p>

<p align="center">
  <a href="#qualitative-results">Qualitative Results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#training-example">Training</a> ·
  <a href="#evaluation-and-reproducibility">Evaluation</a> ·
  <a href="#credit-and-licensing">Credits</a>
</p>

## Qualitative Results

QRouteSeg predicts a segmentation mask from an implicit natural-language description.

### Example 1: Skating Trainer

In this example from the ReasonSeg validation set, the model must identify the person most likely to be the girl's trainer.

<p align="center">
  <img src="assets/qrouteseg/trainer-overlays-masks.png" width="100%" alt="Skating scene with five predictions and the ground truth in red across the top. Each overlay has its matching black-and-white mask directly underneath.">
</p>
<p align="center"><em>The first five columns show routing capacities 0.3, 0.5, 0.7, 0.8 and 0.9. The last column shows the ground truth (GT). Red highlights the selected region in the top row. White marks the same region in the masks below.</em></p>

[Original photograph](assets/qrouteseg/trainer-input.jpg) · [Full-resolution binary comparison](assets/qrouteseg/trainer-masks.png) · [ReasonSeg annotation](https://huggingface.co/datasets/fcxfcx/ReasonSeg/blob/main/val/107574647_0269b8ec6b_o.json)

### Example 2: Dental Examination Chair

**Query:** “What is the place where the patient lies down to receive examination in this image? Please output segmentation mask.”

<p align="center">
  <img src="assets/qrouteseg/dental-chair-qualitative.png" width="100%" alt="Dental examination chair predictions at routing capacities 30%, 50%, 70%, 80% and 90%, with red overlays above binary masks.">
</p>

<p align="center"><em>From left to right: routing capacities 0.3, 0.5, 0.7, 0.8 and 0.9. The top row shows red prediction overlays; the bottom row shows corresponding binary masks. Ground truth is not included in this figure.</em></p>

The predictions consistently identify the dental chair, although the lowest capacity also selects parts of the surrounding equipment. These visualizations are qualitative and do not establish numerical accuracy or compute savings.

### Example 3: Natural Shade and Shelter

**Query:** “In a rural landscape, what objects in the picture could provide shade and shelter for animals or humans? Please output segmentation mask.”

<p align="center">
  <img src="assets/qrouteseg/forest-qualitative.png" width="100%" alt="Forest segmentation predictions at routing capacities 30%, 50%, 70%, 80% and 90%, with red overlays above corresponding binary masks.">
</p>

<p align="center"><em>From left to right: routing capacities 0.3, 0.5, 0.7, 0.8 and 0.9. Red overlays are shown in the top row and corresponding binary masks in the bottom row. Ground truth is not included in this figure.</em></p>

The model identifies the tree-covered regions as potential sources of shade and shelter. At 30% capacity, the prediction contains more fragmented regions and isolated foreground selections; the higher-capacity predictions show more continuous forest boundaries. These observations are qualitative and do not establish accuracy against ground truth.

### More reasoning queries

| Original image | Reasoning query | Prediction |
| :---: | :--- | :---: |
| <img src="assets/qrouteseg/drawers-input.jpg" alt="A chest of drawers covered in printed pages" width="220"> | **Document storage**<br><br>“In an organized workspace, one might have a designated area to store important documents and files. What piece of furniture in the picture could be used for this purpose?” | <img src="assets/qrouteseg/drawers-output.png" alt="Red overlay on the drawer unit" width="220"><br>Chest of drawers |
| <img src="assets/qrouteseg/goggles-input.jpg" alt="A swimmer wearing a snorkeling mask" width="220"> | **Eye protection**<br><br>“something that protects the woman's eyes from getting wet” | <img src="assets/qrouteseg/goggles-output.png" alt="Red overlay on the swimmer’s snorkeling mask" width="220"><br>Snorkeling mask |

<details>
<summary><strong>View all five predictions for each query</strong></summary>

**Document storage.** The five predictions appear in their original order, followed by the ground truth (GT). The source figure has no capacity labels or separate binary masks. The GT overlay uses the existing annotation recolored in red.

![Five red prediction overlays for the drawer unit followed by the red ground-truth overlay.](assets/qrouteseg/drawers-comparison.png)

**Eye protection.** The first five columns show predictions at capacities 0.3, 0.5, 0.7, 0.8 and 0.9. The last column shows the ground truth. Each red overlay appears above its binary mask.

![Five predictions followed by ground truth for the snorkeling mask, each shown as a red overlay above a black-and-white mask.](assets/qrouteseg/goggles-comparison.png)

</details>

## Architecture

QRouteSeg uses the same query representation to guide **which image tokens SAM updates** and **which region its mask decoder segments**.

![InternVL3 processes the image and query. The projected segmentation embedding conditions the SAM token routers and prompt encoder. The mask decoder combines the resulting features.](assets/qrouteseg/seg-film.svg)

1. **Encode the query.** InternVL3 processes the image and text. A learned projection maps the hidden state at `[SEG]` into SAM’s prompt space.
2. **Score image tokens.** In SEG-FiLM mode, the projected query scales and shifts the features that each router uses to score the image tokens.
3. **Update selected tokens.** Each routed SAM block updates its highest-scoring tokens. The remaining tokens keep their previous features and can be selected in a later block.
4. **Decode the mask.** SAM combines the image features with the segmentation prompt to predict the target region.

**Routing capacity** sets the fraction of tokens selected in each routed block. For example, at a capacity of 0.5, a block selects 2,048 of the 4,096 tokens on a 64 × 64 grid. The selected positions can change across blocks. Capacity alone does not determine the FLOPs or latency of the entire model.

<details>
<summary><strong>Dense baseline architecture</strong></summary>

![The dense SAM image encoder and InternVL3 process the image in parallel. The mask decoder uses the projected segmentation prompt and dense image features.](assets/dense_baseline_architecture.png)

In the dense baseline, every SAM encoder block processes all image tokens. InternVL3 still supplies the segmentation prompt to the mask decoder.

</details>

## Repository layout

| Path | Purpose |
| :--- | :--- |
| `model/LISA_internvl3_mod_lora.py` | Connects InternVL3, the segmentation projection and SAM |
| `model/mod_lora_router.py` | Implements image-only and SEG-conditioned MoD routing |
| `model/query_aware_mod_router.py` | Implements the alternative query-aware router |
| `model/sam_lora.py` | Adds LoRA adapters to the SAM encoder |
| `model/segment_anything/` | Contains SAM and the routed encoder blocks |
| `model/llava/` | Provides conversation and multimodal helpers |
| `utils/` | Loads datasets, prepares prompts and computes metrics |
| `train_ds_internvl3.py` | Trains and validates the model with DeepSpeed |
| `infer_internvl3_mod_save_masks.py` | Exports masks, overlays and metadata |
| `estimate_vltp_mod_flops.py` | Estimates computation for encoder configurations |

## Setup

These commands cover the DeepSpeed scripts in the repository root. Start in the repository directory on Linux with compatible NVIDIA drivers and a CUDA-enabled PyTorch environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install the CUDA build of PyTorch and torchvision for your system.
python -m pip install -r requirements.txt
python -m pip install tensorboard tqdm matplotlib scikit-image timm
python -m pip check
python train_ds_internvl3.py --help
python infer_internvl3_mod_save_masks.py --help
```

Use a Transformers version compatible with your InternVL3 checkpoint. The file `requirements-lisa-legacy.txt` records the original LISA environment.

Provide local paths for **InternVL3-8B-Instruct**, a **CLIP-compatible image processor** for the dataset readers, the **SAM ViT-H checkpoint** and the datasets. For ReasonSeg validation, place matching image and annotation files under `reason_seg/ReasonSeg/val/` within the dataset directory.

## Training example

This example trains an **image-only MoD baseline** at 12.5% capacity in SAM blocks 17–32. It samples semantic segmentation, referring segmentation and visual question answering in a 9:3:3 ratio. ReasonSeg is used for validation.

```bash
deepspeed --num_gpus=3 train_ds_internvl3.py \
  --version /path/to/InternVL3-8B-Instruct \
  --vision_tower /path/to/clip-image-processor \
  --vision_pretrained /path/to/sam_vit_h_4b8939.pth \
  --dataset_dir /path/to/datasets \
  --dataset 'sem_seg||refer_seg||vqa' \
  --sample_rates '9,3,3' \
  --val_dataset 'ReasonSeg|val' \
  --precision bf16 --image_size 1024 \
  --use_vanilla_mod \
  --vanilla_mod_conditioning none \
  --vanilla_mod_layers '17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32' \
  --vanilla_mod_capacity 0.125 \
  --vanilla_mod_context_mode selected \
  --exp_name qrouteseg_image_only_0125 \
  --train_mask_decoder
```

**The skating example uses SEG-FiLM.** Its inference record specifies query conditioning and SAM LoRA in blocks 16–32. For that configuration, set `--vanilla_mod_conditioning seg_film` and use blocks 16–32 for both `--vanilla_mod_layers` and `--sam_lora_layers`. Use a separate experiment name for each run.

## Evaluation and reproducibility

To export validation examples at the five capacities in the skating figure, use a trained checkpoint with matching routing, LoRA and preprocessing settings. Replace the paths below. The helper starts with the first validation sample.

```bash
LAYERS="$(seq -s, 16 32)"
CUDA_VISIBLE_DEVICES=0 python infer_internvl3_mod_save_masks.py \
  --version /path/to/InternVL3-8B-Instruct \
  --vision_tower /path/to/clip-image-processor \
  --vision_pretrained /path/to/sam_vit_h_4b8939.pth \
  --ckpt_dir /path/to/segfilm/ckpt_model \
  --dataset_dir /path/to/datasets \
  --val_dataset 'ReasonSeg|val' \
  --output_dir ./vis_output \
  --precision bf16 --image_size 1024 \
  --use_vanilla_mod --vanilla_mod_conditioning seg_film \
  --vanilla_mod_layers "$LAYERS" --sam_lora_layers "$LAYERS" \
  --vanilla_mod_context_mode selected \
  --eval_route_rates '0.3,0.5,0.7,0.8,0.9' \
  --max_samples 1
```

Each capacity has separate `pred_masks/`, `overlays/` and `meta/` directories under `vis_output/`. The validation loader includes an assistant `[SEG]` token, so this export measures mask prediction with that token supplied. The commands illustrate the workflow and require a compatible local environment and checkpoint.

When reporting results, specify the data split, checkpoint, routing settings and evaluation protocol. Report segmentation metrics separately from estimated FLOPs and measured latency, and state which model components the compute estimate covers.

## Credit and licensing

QRouteSeg builds on [LISA and ReasonSeg](https://github.com/JIA-Lab-research/LISA), [Segment Anything](https://github.com/facebookresearch/segment-anything), [InternVL](https://github.com/OpenGVLab/InternVL), [LLaVA](https://github.com/haotian-liu/LLaVA) and [Mixture-of-Depths](https://arxiv.org/abs/2404.02258).

See the repository’s `LICENSE` and upstream notices for the code. Model weights, datasets and example images retain their respective terms and attribution requirements.
