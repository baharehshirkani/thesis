# Hierarchical Learning for Fine-Grained Visual Recognition Using Vision-Language Models

Master's thesis code. Friedrich-Alexander-Universität Erlangen-Nürnberg,
Pattern Recognition Lab. Author: Bahareh Shirkani. Advisor: Mathias Zinnen.

## What this is

Fine-grained object and gesture recognition in historical artworks, done in two
stages instead of one trained detector:

1. **Stage 1** — SAM 3 is prompted with text and returns boxes. It is never
   trained on the target data. Each box carries the supercategory of the prompt
   that found it, for example *mammal*.
2. **Stage 2** — a vision-language model (Qwen3-VL or LLaVA-1.6) is shown each
   region and the list of leaf categories belonging to that supercategory, and
   writes the correct one, for example *pig*. Evaluated zero-shot and after
   LoRA fine-tuning.

Datasets: **ODOR**, the Object Detection for Olfactory References dataset, and
**SensoryArt**, which annotates sensory gestures. Neither is included here; see *Data* below.

## Main results

| | Ours | Supervised baseline |
|---|---|---|
| ODOR, supercategory mAP (Stage 1) | 23.00 | 32.5 |
| ODOR, leaf mAP (full pipeline) | 14.32 | 22.6 |
| ODOR, leaf mAP with ground-truth boxes | 39.56 | 22.6 |
| SensoryArt, person detection mAP | 61.84 | 45.32 |
| SensoryArt, gesture detection mAP | 30.24 | 20.52 |

Three findings. Prompt wording matters as much as the model: renaming the
Stage-1 targets moves supercategory mAP from 15.50 to 23.00 with no change to
the model. The pipeline beats the published baselines on SensoryArt and falls
short on ODOR, and the difference is how well each stage's vocabulary is
grounded in the models' pretraining. On ODOR the shortfall is localization,
not classification, since the same classifier reaches 39.56 mAP when given
ground-truth boxes.

## Repository layout

```
code/
  stage1_sam3/       Stage 1: SAM 3 prompting (supercategory-only, leaf-only,
                     hybrid, selected) and SensoryArt person detection
  prompt_selection/  Choosing the prompt level per supercategory on a held-out
                     split drawn from the training set
  stage2/            Stage 2 on ODOR: crops, zero-shot, LoRA training and
                     evaluation, full pipeline, oracle, verification
  stage2_sensory/    Stage 2 on SensoryArt: gesture classification and pipeline
  evaluation/        COCO mAP at supercategory and leaf level, diagnostics,
                     confidence threshold sweep
  figures/           Scripts that produce the figures in the thesis
```

Each folder also contains the SLURM job scripts (`*.sh`) and the run logs
(`*.o<jobid>`) of every result reported in the thesis.

## Order things run in

```
1. Stage 1          stage1_sam3/only_super.py | only_leaf.py | test_sam3_super.py
                    -> one JSON of detections per image
2. Stage-1 scores   evaluation/compute_map*.py
3. Crops            stage2/build_crops.py, stage2/build_train_jsonl.py
4. Stage 2 alone    stage2/zeroshot_*.py, stage2/train_*_lora*.py, stage2/eval_*.py
5. Full pipeline    stage2/run_full_pipeline_all_official.py --folder <stage1 output>
6. Oracle           stage2/run_odor_pipeline_oracle_official.py
7. Verification     stage2/verify_rerank.py
```

SensoryArt follows the same order using `stage2_sensory/`, starting from
`stage1_sam3/sam3_person_sensoryart.py`.

## Running

The scripts were written for a SLURM cluster with one A100. Submit a job with
`sbatch <script>.sh`; the `.sh` files show which conda environment each one
needs (`py310_qwen25` for Qwen3-VL, `py310_llava` for LLaVA-1.6). The scripts
under `evaluation/` and `figures/` need no GPU and run directly with `python3`.

**Paths are absolute** and point at `/home/woody/iwi5/iwi5380h/`. Anyone running
this elsewhere has to change the constants at the top of each script, which are
grouped there for that reason.

## Data

Images and annotations are not in this repository.

- **ODOR**: annotations and a download script at
  <https://github.com/mathiaszinnen/odor-dataset>. The scripts expect
  `instances_train.json`, `instances_test.json` and `instances_all.json`
  (the unfiltered 227-name vocabulary), plus the images.
- **SensoryArt**: see <https://github.com/mathiaszinnen/SensoryGestureRecognition>.

Crops, model adapters, detection outputs and prediction files are also excluded,
being large and reproducible from the scripts.

## Models

- `Qwen/Qwen3-VL-4B-Instruct`
- `llava-hf/llava-v1.6-mistral-7b-hf`
- SAM 3, used through the `sam3` package

LoRA settings for the object task: rank 16, alpha 32, dropout 0.05, on the
attention and MLP projections, one epoch at 1e-4. The gesture adapters differ
and are described in the thesis.
