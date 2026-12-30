<h1 align="center">QRouteSeg</h1>
<p align="center"><strong>Query-Conditioned Dynamic Token Routing for Efficient Reasoning Segmentation</strong></p>
<p align="center">InternVL3 · SAM ViT-H · Mixture-of-Depths</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#qualitative-results">Qualitative Results</a> ·
  <a href="#quantitative-results">Quantitative Results</a> ·
  <a href="#repository-layout">Repository Layout</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#training-example">Training</a> ·
  <a href="#evaluation-and-reproducibility">Evaluation</a> ·
  <a href="#credit-and-licensing">Credits</a>
</p>

## Architecture

QRouteSeg uses a multimodal segmentation embedding to guide both image-token routing in the SAM encoder and the final mask prediction.

### Dense Baseline Architecture

![Dense baseline architecture](assets/qrouteseg/dense-baseline.webp)

InternVL3 processes the input image and natural-language query to produce a `[SEG]` token. Its hidden representation is projected into the SAM prompt space and used to condition mask prediction. In the dense baseline, SAM ViT processes every image token through the encoder.

### SEG-Conditioned Mixture-of-Depths

![SEG-conditioned Mixture-of-Depths in SAM ViT](assets/qrouteseg/seg-conditioned-mod.webp)

QRouteSeg inserts query-conditioned MoD routers into configurable SAM ViT encoder blocks. Each router uses the projected segmentation embedding to score image tokens, selecting the highest-scoring tokens for self-attention and MLP computation with LoRA adapters. The remaining tokens bypass computation, and the two groups are recombined in their original spatial order before the next block. SAM's mask decoder combines the resulting image features with the segmentation prompt to predict the requested region.

Routing capacity controls the fraction of tokens selected in each routed block. It does not by itself determine the total FLOPs or end-to-end inference latency.

## Qualitative Results

QRouteSeg predicts segmentation masks from implicit natural-language queries. The columns show routing capacities 0.3, 0.5, 0.7, 0.8 and 0.9, followed by ground truth (GT) where available. Red overlays appear above their corresponding binary masks wherever both are available. These examples illustrate qualitative behavior rather than numerical accuracy or measured compute savings.

### Skating Trainer

**Query:** the person who is most likely to be the girl's trainer.

<p align="center">
  <img src="assets/qrouteseg/trainer-overlays-masks.png" width="100%" alt="Skating Trainer segmentation comparison">
</p>

### Dental Examination Chair

**Query:** the place where the patient lies down to receive examination.

<p align="center">
  <img src="assets/qrouteseg/dental-chair-qualitative.png" width="100%" alt="Dental Examination Chair segmentation comparison">
</p>

*GT not supplied.*

### Natural Shade and Shelter

**Query:** objects that could provide shade and shelter for animals or humans.

<p align="center">
  <img src="assets/qrouteseg/forest-qualitative.png" width="100%" alt="Natural Shade and Shelter segmentation comparison">
</p>

*GT not supplied.*

### Fighter Identification

**Query:** the man who seems to lose in this image.

<p align="center">
  <img src="assets/qrouteseg/fighter-qualitative.png" width="100%" alt="Fighter Identification segmentation comparison">
</p>

*GT not supplied.*

### Document Storage

**Query:** What piece of furniture could be used to store important documents and files?

<p align="center">
  <img src="assets/qrouteseg/drawers-comparison.png" width="100%" alt="Document Storage segmentation comparison">
</p>

*The existing source figure contains overlays only; capacity labels and separate binary masks are unavailable.*

### Eye Protection

**Query:** something that protects the woman's eyes from getting wet

<p align="center">
  <img src="assets/qrouteseg/goggles-comparison.png" width="100%" alt="Eye Protection segmentation comparison">
</p>

## Quantitative Results

Quantitative evaluation results will be added once finalized.

## Repository layout

| Path | Purpose |
| :--- | :--- |
| `model/LISA_internvl3_mod_lora.py` | Integrates InternVL3 with the segmentation embedding projection, SAM image encoder and mask decoder |
| `model/mod_lora_router.py` | Implements per-layer SEG-FiLM conditioning, token scoring and top-K selection |
| `model/query_aware_mod_router.py` | Contains the alternative query-aware routing module |
| `model/sam_lora.py` | Injects LoRA adapters into the selected SAM ViT encoder blocks |
| `model/segment_anything/` | SAM implementation, including routed transformer blocks and the mask decoder |
| `model/llava/` | Conversation templates, tokenization and multimodal helpers |
| `utils/` | Dataset readers, prompt construction, batching and segmentation metrics |
| `train_ds_internvl3.py` | DeepSpeed training, validation, capacity scheduling, checkpointing and FLOPs estimation |
| `infer_internvl3_mod_save_masks.py` | Checkpoint-based inference, capacity sweeps and mask/overlay exports |
| `estimate_vltp_mod_flops.py` | Standalone analytical FLOPs estimation utilities |
| `assets/qrouteseg/` | Architecture diagrams and qualitative results |

## Setup

Requirements
- Operating system: Linux
- Hardware: NVIDIA CUDA-enabled GPUs
- Python: 3.10
- Deep learning: PyTorch, Torchvision, Transformers, PEFT, Accelerate
- Distributed training: DeepSpeed 0.9.5, NCCL 2.19.3 (CUDA 12.3 build)
- Data processing and evaluation: NumPy, SciPy, Pillow, OpenCV, pycocotools, scikit-image, Matplotlib, tqdm
- Experiment tracking: TensorBoard
The experiments were conducted in a multi-GPU Linux environment using CUDA acceleration, BF16 mixed precision, DeepSpeed distributed training and LoRA-based parameter-efficient fine-tuning.

For installation, ensure compatibility between PyTorch, CUDA, Transformers and the InternVL3 checkpoint.


### Installation

```bash
git clone https://github.com/shifa-ali07/QRouteSeg.git
cd QRouteSeg

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# First install the matching CUDA builds of torch and torchvision for your system.
# Install the remaining dependencies in that compatible environment:
python -m pip install transformers peft accelerate deepspeed \
  sentencepiece einops packaging numpy scipy Pillow opencv-python \
  pycocotools scikit-image matplotlib tqdm tensorboard timm bitsandbytes

python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python train_ds_internvl3.py --help
python infer_internvl3_mod_save_masks.py --help
```

Use the compatible core dependencies listed in `requirements.txt` as a reference. FlashAttention is optional when the checkpoint implementation supports a fallback. Once the environment is working, record its exact packages with `python -m pip freeze > environment-qrouteseg.txt`.

### Model weights

| Component | Checkpoint |
| :--- | :--- |
| Multimodal backbone | [OpenGVLab/InternVL3-8B-Instruct](https://huggingface.co/OpenGVLab/InternVL3-8B-Instruct) |
| SAM image encoder | [SAM ViT-H (sam_vit_h_4b8939.pth)](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| Dataset image processor | Local directory containing a processor configuration compatible with `CLIPImageProcessor.from_pretrained` |

Download the checkpoints from their official sources and supply the local paths below. The recorded training launcher uses the InternVL3 checkpoint directory for both `--version` and `--vision_tower`; if your checkpoint directory does not provide a compatible processor configuration, set the latter to the appropriate local processor directory.

### Dataset preparation

The training example uses the same dataset mixture recorded in the supplied training configuration: semantic segmentation, referring segmentation and visual question answering.

| Task | Datasets | Sampling weight |
| :--- | :--- | ---: |
| Semantic segmentation | COCO-Stuff, Pascal-Part, PACO-LVIS, Mapillary Vistas | 9 |
| Referring segmentation | RefCLEF, RefCOCO, RefCOCO+, RefCOCOg | 3 |
| Visual question answering | LLaVA-Instruct-150K | 3 |
| Validation | ReasonSeg validation split | — |

Organize data according to the paths expected by the dataset readers in `utils/`:

```text
datasets/
├── coco/
│   └── train2017/
├── cocostuff/
│   └── train2017/                    # Semantic label PNGs
├── vlpart/
│   ├── pascal_part/
│   │   └── train.json                # Images at annotation-relative paths
│   └── paco/
│       └── annotations/
│           └── paco_lvis_v1_train.json
├── mapillary/
│   ├── config_v2.0.json
│   └── training/
│       ├── images/
│       └── v2.0/labels/
├── refer_seg/
│   ├── refclef/                       # refs(unc).p and instances.json
│   ├── refcoco/
│   ├── refcoco+/
│   ├── refcocog/                      # refs(umd).p and instances.json
│   └── images/
│       ├── saiapr_tc-12/
│       └── mscoco/images/train2014/
├── llava_dataset/
│   └── llava_instruct_150k.json
└── reason_seg/
    └── ReasonSeg/
        └── val/                       # Matching .jpg and .json files
```

The COCO directory must also contain the image paths referenced by the PACO-LVIS annotations, and the Pascal-Part directory must contain the images referenced by its annotation file. Each RefCOCO/RefCOCO+ directory requires `refs(unc).p` and `instances.json`. Download and arrange datasets using their respective official distributions and licenses.

## Training example

### QRouteSeg with SEG-FiLM and multi-capacity training

The following example adapts the recorded multi-GPU training settings to the **SEG-FiLM** configuration. It uses InternVL3-8B-Instruct and SAM ViT-H, applies feature-wise scale and shift conditioning from the projected segmentation embedding, and routes the highest-scoring image tokens through the selected SAM blocks.

Routing and SAM LoRA are configured for blocks 16–32, consistent with the available SEG-FiLM inference metadata. The layer list is configurable; use the same list when training and loading a checkpoint. This is an example configuration, not a claim that it reproduces the exact training run behind every qualitative figure.

```bash
MODEL_DIR=/path/to/InternVL3-8B-Instruct
VISION_TOWER=/path/to/clip-compatible-image-processor
SAM_CKPT=/path/to/sam_vit_h_4b8939.pth
DATASET_DIR=/path/to/datasets
LAYERS="$(seq -s, 16 32)"
TRAIN_CAPACITIES="0.125,0.3,0.5,0.7,0.8,0.9"
EVAL_CAPACITIES="0.125,0.3,0.5,0.7,0.8,0.9,1.0"
EXP_NAME=qrouteseg_segfilm_multicap

export TOKENIZERS_PARALLELISM=false

deepspeed --num_gpus=3 train_ds_internvl3.py \
  --version "$MODEL_DIR" \
  --vision_tower "$VISION_TOWER" \
  --vision_pretrained "$SAM_CKPT" \
  --dataset_dir "$DATASET_DIR" \
  --dataset 'sem_seg||refer_seg||vqa' \
  --sample_rates '9,3,3' \
  --sem_seg_data 'cocostuff||pascal_part||paco_lvis||mapillary' \
  --refer_seg_data 'refclef||refcoco||refcoco+||refcocog' \
  --vqa_data llava_instruct_150k \
  --val_dataset 'ReasonSeg|val' \
  --log_base_dir ./runs --exp_name "$EXP_NAME" \
  --precision bf16 --image_size 1024 --model_max_length 1024 \
  --batch_size 1 --grad_accumulation_steps 36 \
  --steps_per_epoch 500 --epochs 100 \
  --workers 4 --val_batch_size 1 \
  --lr 1e-4 --gradient_checkpointing --train_mask_decoder \
  --use_mm_start_end --conv_type llava_llama_2 \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --use_vanilla_mod \
  --vanilla_mod_conditioning seg_film \
  --vanilla_mod_layers "$LAYERS" \
  --vanilla_mod_capacity 0.125 \
  --vanilla_mod_context_mode selected \
  --vanilla_mod_gate_mode auto \
  --vanilla_mod_hidden_dim 0 --vanilla_mod_dropout 0.0 \
  --train_route_rates "$TRAIN_CAPACITIES" \
  --train_route_schedule cycle \
  --eval_route_rates "$EVAL_CAPACITIES" \
  --sam_lora_r 8 --sam_lora_alpha 16 --sam_lora_dropout 0.05 \
  --sam_lora_layers "$LAYERS" \
  --sam_lora_target_modules attn.qkv,attn.proj,mlp.lin1,mlp.lin2 \
  --baseline_sam_gflops 2976 \
  --router_gflops_per_call -1.0 \
  --sam_global_layers 8,16,24,32 \
  --print_freq 1
```

### Training configuration

| Setting | Example value |
| :--- | :--- |
| Backbone | InternVL3-8B-Instruct + SAM ViT-H |
| Conditioning | SEG-FiLM (feature-wise scale and shift) |
| Routed SAM blocks | 16–32 (configurable) |
| Routing context | Selected tokens |
| Router gate | Automatic (sigmoid for SEG-FiLM) |
| Capacity schedule | Cycle; one shared capacity per micro-batch across distributed ranks |
| Training capacities | 0.125, 0.3, 0.5, 0.7, 0.8, 0.9 |
| Validation capacities | 0.125, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 for language model and SAM adapters |
| Precision | BF16 |
| SAM image size / maximum sequence length | 1024 / 1024 |
| GPUs / per-GPU micro-batch | 3 / 1 |
| Gradient accumulation | 36 |
| Effective global batch size | 108 |
| Optimizer | AdamW, learning rate 1e-4, betas (0.9, 0.95), weight decay 0 |
| LR scheduler | WarmupDecayLR, 100 warmup steps |
| Gradient clipping | 1.0 |
| DeepSpeed optimization | ZeRO stage 0 |
| Epochs / optimizer steps per epoch | 100 / 500 |

With multi-capacity training enabled, `--train_route_rates` controls the capacities used across micro-batches; `--vanilla_mod_capacity` supplies the fixed-capacity value if a schedule is not provided. Each capacity specifies the fraction of tokens selected for block computation, not the percentage of FLOPs saved.

The InternVL3 language model LoRA, segmentation projection, SEG-FiLM routers, SAM LoRA adapters and SAM mask decoder are trainable; the SAM encoder base weights remain frozen. The training objective combines language modeling and segmentation losses (binary cross-entropy and Dice). In the SEG-FiLM router, the token scoring uses the segmentation embedding rather than an auxiliary ground-truth routing loss.

The DeepSpeed configuration is constructed in `train_ds_internvl3.py`. ZeRO stage 0 keeps model parameters replicated across GPUs, so sufficient per-GPU memory is required. Adapt the micro-batch size and accumulation steps to your hardware. Use a unique experiment name for fresh runs; an existing checkpoint in the same experiment directory may be resumed automatically.

### Checkpoints and logs

The training implementation writes the following artifacts under `runs/<experiment>/`:

- `ckpt_model/` — latest DeepSpeed checkpoint, used to resume training.
- `ckpt_model_best/` — checkpoint with the highest validation cIoU across the configured capacity sweep.
- `metrics.csv` — training and validation metrics and estimated compute.
- `meta_latest.pth` and `meta_best_ciou.pth` — checkpoint selection metadata.

To resume, reuse the corresponding training arguments and supply `--resume /path/to/ckpt_model`.

## Evaluation and reproducibility

### Quantitative validation

The training script evaluates the ReasonSeg validation split at the capacities specified by `--eval_route_rates` after each epoch. To evaluate an existing DeepSpeed checkpoint without training, reuse the matching training command, add `--eval_only --resume /path/to/ckpt_model_best`, and set the desired evaluation capacity list. Keep the required training datasets accessible because this entry point initializes the dataset loaders before evaluation.

The validation implementation reports:

- **cIoU:** cumulative foreground intersection over union.
- **gIoU:** mean foreground IoU across evaluated masks, with an empty prediction/target union treated as 1.
- **mIoU:** mean cumulative IoU of valid foreground and background classes.
- **Estimated SAM computation:** SAM encoder GFLOPs, router overhead, combined estimate and savings relative to the configured dense SAM reference of 2976 GFLOPs.

The capacity-1.0 run evaluates the same trained model with full token computation; it is not automatically equivalent to an independently trained dense baseline.

### Qualitative inference and capacity sweep

Export masks and overlays from a trained SEG-FiLM checkpoint at the five capacities displayed in the qualitative comparisons. Run this from the repository root with your model, processor, SAM weights and dataset paths configured as above. The example uses the same LoRA and routing settings as the training command.

```bash
LAYERS="$(seq -s, 16 32)"
CKPT_DIR=./runs/qrouteseg_segfilm_multicap/ckpt_model_best

CUDA_VISIBLE_DEVICES=0 python infer_internvl3_mod_save_masks.py \
  --version "$MODEL_DIR" \
  --vision_tower "$VISION_TOWER" \
  --vision_pretrained "$SAM_CKPT" \
  --ckpt_dir "$CKPT_DIR" \
  --dataset_dir "$DATASET_DIR" \
  --val_dataset 'ReasonSeg|val' \
  --output_dir ./vis_output \
  --precision bf16 --image_size 1024 --model_max_length 1024 \
  --conv_type llava_llama_2 --use_mm_start_end \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --use_vanilla_mod --vanilla_mod_conditioning seg_film \
  --vanilla_mod_layers "$LAYERS" \
  --vanilla_mod_context_mode selected \
  --vanilla_mod_hidden_dim 0 --vanilla_mod_dropout 0.0 \
  --sam_lora_r 8 --sam_lora_alpha 16 --sam_lora_dropout 0.05 \
  --sam_lora_layers "$LAYERS" \
  --sam_lora_target_modules attn.qkv,attn.proj,mlp.lin1,mlp.lin2 \
  --eval_route_rates '0.3,0.5,0.7,0.8,0.9' \
  --max_samples 1
```

The inference script accepts a DeepSpeed checkpoint directory, a specific `global_step.../` directory or an `mp_rank_00_model_states.pt` file. Use the exact checkpoint tag for reproducibility and inspect the reported missing/unexpected keys to confirm that the model and adapters load successfully.

Results are organized by dataset and capacity under `vis_output/`, with `pred_masks/`, `overlays/` and `meta/` subdirectories. Set `--max_samples -1` to export the entire validation split; the example processes only one sample from the loader.

### Evaluation protocol

The validation loader supplies an assistant `[SEG]` token, so the validation and mask-export commands above evaluate segmentation with that token provided. Distinguish this protocol from autonomous inference, in which InternVL3 must first generate the segmentation token before mask prediction. The model's `evaluate()` method implements generation followed by extraction of the segmentation embedding.

When reporting results, record the checkpoint, code revision, data split, routing layers, capacity, conditioning and context mode, LoRA configuration and evaluation protocol. Report estimated SAM encoder and router FLOPs separately from end-to-end latency and full-model compute; capacity is a token budget, not a measured FLOPs reduction.

## Credit and licensing

QRouteSeg builds on [LISA and ReasonSeg](https://github.com/JIA-Lab-research/LISA), [Segment Anything](https://github.com/facebookresearch/segment-anything), [InternVL](https://github.com/OpenGVLab/InternVL), [LLaVA](https://github.com/haotian-liu/LLaVA) and [Mixture-of-Depths](https://arxiv.org/abs/2404.02258).

See the repository’s `LICENSE` and upstream notices for the code. Model weights, datasets and example images retain their respective terms and attribution requirements.
