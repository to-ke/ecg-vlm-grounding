# Training Configurations, Checkpoint Provenance, and Model Baselines

This document records the production training configurations, realized exposures, validation checkpoint selection receipts, and cryptographic identities for all models evaluated in the WaveGround paper. For high-level setup and CLI usage, see [the README](../README.md). For dataset construction and Contract-v2 specifications, see [the contract specification](../../contract/SPEC.md) and [dataset card](../../contract/DATASET_CARD.md).

---

## 1. Qwen3.5-4B LoRA Training Configuration

All six Qwen3.5-4B fine-tuning jobs (three perception arms and three diagnosis arms) shared the following configuration on a single NVIDIA A100-SXM4-40GB GPU per run:

| Setting | Production Value |
| --- | --- |
| **Base model & revision** | `Qwen/Qwen3.5-4B`, Hugging Face commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| **Precision** | Unquantized BFloat16 base weights with CUDA BFloat16 autocast; FP32 trainable LoRA adapter weights |
| **LoRA configuration** | PEFT LoRA: `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"` |
| **Target modules (`qv16`)** | 16 linear modules: `q_proj` and `v_proj` in `model.language_model.layers.{3,7,11,15,19,23,27,31}.self_attn` |
| **Trainable parameters** | Exactly `1,835,008` parameters (all in language-model LoRA layers) |
| **Frozen parameters** | All pretrained weights—including the full vision encoder, multimodal merger/projector, language backbone, embeddings, and LM head (`4,539,265,536` frozen / `4,541,100,544` total including adapters, measured in a same-revision instrumented parameter-count check; final run configs log `trainable_params` only) |
| **Objective & loss masking** | Teacher-forced causal next-token cross-entropy on assistant completion and EOS tokens only; prompt tokens and attention-mask padding are masked with `-100`; thinking mode disabled (`enable_thinking=False`). Each micro-example loss is divided by the accumulation window length |
| **Image preprocessing** | PIL RGB full-resolution page passed to the pinned `Qwen2VLImageProcessor` (dynamic resize area limits `65,536` to `16,777,216` px, bicubic resampling `resample=3`, rescale `1/255`, mean/std `(0.5, 0.5, 0.5)`, patch `16`, temporal patch `2`, spatial merge `2`). The frozen nonoverlapping `Conv3d` patch projection executes via an equivalent flattened linear layer (`ecgtrain/vision_patch.py`) verified on the first forward pass |
| **Optimizer & schedule** | `AdamW` on trainable adapters only: constant learning rate `1e-4`, default `betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.01`, zero warmup, no LR scheduler |
| **Regularization & memory** | Gradient norm clipped at `1.0`; non-reentrant gradient checkpointing enabled; KV cache disabled during training |
| **Batching & determinism** | Microbatch size `1`, gradient accumulation `8` (effective batch size `8`); single pass over a seeded (`seed = 42`) shuffle of the locked training cohort prefix |
| **Recorded software stack** | Python `3.12.3`, PyTorch `2.9.1+cu129`, Transformers `5.24.1`, PEFT `0.22.0`, NumPy `2.5.5`, pandas `3.1.1`, Pillow `13.0.0`, Pydantic `2.14.4` (Transformers/PEFT and secondary package versions come from same-revision model-load and evaluation receipts where training configs log `torch` only) |

---

## 2. Training Arms, Realized Exposures, and Checkpoint Selection

Training saved immutable checkpoint directories at step 1, every 50 steps, and completion, while logging teacher-forced validation loss on the first 36 locked validation examples every 100 steps and at completion. For each run, the two distinct lowest validation-loss steps and the final step formed a deduplicated shortlist evaluated on the complete 180-example locked validation split (see [evaluation policy](evaluation.md) for selection utilities and tie-breaking rules).

### Arm Naming, Schedules, and Validation Results

| Paper Name | Internal Code / Evidence Label | Completed Steps / Examples | Selected Step / Examples | Shortlisted Steps | Selected Val Score |
| --- | --- | --- | --- | --- | ---: |
| **Grounding** | `grounding` (`perception_fastpatch_v1`) | 4,104 / 32,832 | 4,100 / 32,800 | 4100, 4104 | 0.6980379597 |
| **PO-B** (equal-budget perception) | `perception` (`ablation_fastpatch_v1`) | 4,104 / 32,832 | 3,900 / 31,200 | 3500, 3900, 4104 | 0.5771998680 |
| **PO-E** (equal-exposure perception) | `exposure` (`exposure_control_v1`) | 2,736 / 21,888 | 2,736 / 21,888 | 2400, 1600, 2736 | 0.5205148176 |
| **Diagnosis-only** | `diagnosis_only` (`diagnosis_only_v1`) | 2,000 / 16,000 | 2,000 / 16,000 | 2000, 1200 | 0.5490196078 |
| **Grounding transfer** | `grounding_transfer` (`grounding_assisted_diagnosis_v1`) | 2,000 / 16,000 | 2,000 / 16,000 | 2000, 1700 | 0.5711159737 |
| **PO-B transfer** | `perception_transfer` (`perception_assisted_diagnosis_v1`) | 2,000 / 16,000 | 2,000 / 16,000 | 1900, 2000 | 0.5587583149 |

### Exposure Matching Semantics
- **Completed perception schedules:** Grounding at step 4,104 saw `21,888` nonspatial and `10,944` spatial examples (`3,648` per task across 9 tasks). PO-B at step 4,104 saw `32,832` nonspatial examples (`5,472` per task across 6 nonspatial tasks). PO-E at step 2,736 saw the exact same `21,888` nonspatial sample IDs as completed Grounding (`3,648` per task).
- **Validation-selected exposure mismatch:** Because validation selected step 4,100 for Grounding (`21,865` nonspatial and `10,935` spatial examples), step 3,900 for PO-B (`31,200` nonspatial examples), and step 2,736 for PO-E (`21,888` nonspatial examples, 23 more nonspatial examples than selected Grounding), matched-budget sensitivity evaluations also evaluated the completed final step 4,104 checkpoints for Grounding and PO-B as single-candidate runs.
- **Diagnostic transfer initialization:** Diagnosis-only initialized a fresh LoRA adapter on the pinned base model. Grounding transfer and PO-B transfer loaded only the LoRA adapter weights from their respective completed step-4,104 parent checkpoints (`is_trainable=True`) and initialized fresh AdamW optimizer states. All three diagnosis arms processed the exact same ordered sequence of `16,000` training examples (ordered sample-ID SHA-256: `10534a76d975d07ee400357ad3da309f1b72b8697cade613d2c6fb21d5ba0916`).

---

## 3. Cryptographic Identities (Manifests and Trained Adapters)

### Locked Cohort Manifest SHA-256 Digests

| Cohort Manifest | Rows | Patients / Records | SHA-256 |
| --- | ---: | --- | --- |
| Perception `train.jsonl` (locked 9-task sampling pool) | 100,000 | 14,202 / 16,299 | `09e0bb6c972ee50ea3cf4973b7e1d90ddc0c1d261a5b2db2e2f2b22f3b522983` |
| Perception `val.jsonl` (fold 9, 20/task) | 180 | 168 / 170 | `ff0ab05ba92596b81b90622b4947b3d682d12b08cb3a61589771a6e3f70c5c77` |
| Perception `test.jsonl` (fold 10, 100/task) | 900 | 697 / 728 | `35075f971828d834d34709615a531a81b318b185f83e4a1936ceb73ba83293ef` |
| PO-B `train.jsonl` (`equal-budget`) | 32,832 | 12,371 / 13,918 | `cc5c437011453672897764c670e51784d861d45e41ca39305a8243e365882531` |
| PO-E `train.jsonl` (`exposure-matched`) | 21,888 | 10,691 / 11,857 | `f316874ce785c323050a6a5645a605fca21de5dc43eef96dc65c59c70dabdb38` |
| Diagnosis `train.jsonl` (folds 1–8) | 16,000 | 11,282 / 12,605 | `4357d74b5a8b8774ff338ec2d7dd7e10263e111aa3ae2a12da15e3f7f8cd3620` |
| Diagnosis `val.jsonl` (fold 9) | 180 | 176 / 177 | `f3ee14f9ea46e58374392009d6f0c5d9c2b80d2b34d6ed31d2a370bee4320d37` |
| Diagnosis `test.jsonl` (fold 10) | 900 | 775 / 824 | `2ed23d708423e6e875060ad192f29ae598857da652a66df726b97a5c020e50a6` |
| Full perception training pool (prior fit) | 543,550 | — | `adfe68b3c8641240c3c52e043bd050ad9b91ad65fa694122ea92d72988242e00` |
| External `counterfactual/samples.jsonl` | 339 | 87 / 89 (113 triplets) | `b1905c6f177dc8ec7c01dcbdd3fa4ba666fc461a88fda4ebe40909c3f51cb3a7` |
| External `ludb/samples.jsonl` | 1,985 | 199 / 199 | `ab0e27c522ef8fdc9b7c60c55f7cd0266840e04c0e29e9ecbfc90c89cf9701b2` |
| External `crops/samples.jsonl` | 980 | — | `26520a4c773fa1699a27ffb5717349daf1186178b14ab590af95b35eef197ace` |
| External `real/samples.jsonl` | 14,700 | 108 / 110 (perception subset) | `09324ee2d6966dff1df9ac21846c2dcd59174a482b181d7a9731ad46f062deeb` |
| Synthetic test perception pool (`--paired-clean`) | — | — | `252fa2153ec34b50c08133a6c9f687c7b744ae0c7005a0af34b24122b32563c9` |
| Frozen pretrained shuffle donor reference | 600 | 512 / 525 | `bd3489b1544f1eab3abac4dffde30aec1dad02bdc96e3c9095ac2b1e942638b4` |

### Evaluated LoRA Adapter Weights SHA-256 Digests

| Model / Checkpoint | Step | `adapter_model.safetensors` SHA-256 |
| --- | ---: | --- |
| **Grounding** (selected) | 4,100 | `5c5ef41dec6b06389f96149864c2e8dd9e433e742eb199788d8a9c6c3d09c491` |
| **PO-B** (selected) | 3,900 | `fc8c445c07edf35c01102687833c97255af1f7c52bdf1b2b0773dfd298fbe4d0` |
| **PO-E** (selected) | 2,736 | `c528b4925eca49afc9134fb6b928a3819bc697ec0f2257e97cdb1299d6d8cc19` |
| **Grounding (step 4,104)** (final budget & transfer parent) | 4,104 | `e05da36fca808e461c6948d97e9f50e9f4903225f412a5fce3276eec0d24acfd` |
| **PO-B (step 4,104)** (final budget & transfer parent) | 4,104 | `f5d033d40d5558e030e637eb87e55679fdbe9ecdb2512a5b010c846279a2b5b5` |
| **Diagnosis-only** (selected) | 2,000 | `38090f39d74a6d48a2fe67833395c82facfcb8bd6f0edcf6bb113cf6d905a019` |
| **Grounding transfer** (selected) | 2,000 | `a1044017b8749cf099d140fc208892631a8d7cca050e4e931ae15ff1fcbb2626` |
| **PO-B transfer** (selected) | 2,000 | `a8192a0e07ddf396ec69212816d85d0c80b67c715a4ae7109248f7e17d56f0b3` |

---

## 4. ResNet-50 and Zero-Shot Baselines

### Image-Only ResNet-50 (`ecgtrain/train_cnn.py`)
- **Architecture & initialization:** `torchvision.models.resnet50` initialized from `ResNet50_Weights.IMAGENET1K_V2`, with a 71-logit fully connected classification head matching the frozen PTB-XL SCP vocabulary. All weights are trainable.
- **Preprocessing:** PIL RGB converted with aspect-preserving bilinear resize and white padding to `512 × 512`, `ToTensor()`, and ImageNet channel normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Optimization:** Unweighted `BCEWithLogitsLoss`, `AdamW` (`lr = 1e-4`, `weight_decay = 0.01`), CUDA BFloat16 autocast, `channels_last` memory format, batch size `16`, `seed = 42`, shuffled training loader. Trained for `12` epochs over the locked `16,000`-row diagnosis training cohort (`12,000` optimizer updates / `192,000` example presentations).
- **Selection & test evaluation:** After each epoch, a single global sigmoid probability threshold is scanned from `0.10` to `0.90` in steps of `0.05` on the 180-example validation split to maximize micro-F1 (ties favor the lowest threshold and earliest epoch). Production training selected **epoch 6** and **threshold `0.40`** (positive predicted when `probability >= 0.40`) for the 900-example test evaluation.

### Zero-Shot Qwen3.5-4B and Gemini 3.8 Flash
- **Pretrained Qwen3.5-4B:** Evaluated at the same pinned commit (`851bf6e8...`), BFloat16, greedy decoding (`do_sample=False`), thinking disabled, `max_new_tokens = 128`, full processor-default image resolution. The locked evaluator uses the verified linear vision patch; historical pretrained predictions retain their original generation metadata.
- **Zero-shot Gemini 3.8 Flash (`ecgtrain/eval_baselines.py`):** Evaluated on the 900-question perception test split using `model_id = "gemini-3.8-flash"` (matching both requested and returned version metadata), `condition = "zero_shot"`, `thinking_level = "low"`, `max_output_tokens = 2048`, provider-default temperature and media resolution, `mvp_formatted` prompts, and `xy_norm1000` coordinate prompts.
