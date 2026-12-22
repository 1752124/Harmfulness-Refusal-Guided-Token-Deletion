# Safety and KV Compression Do Not Couple: Harmfulness-Refusal-Guided Token Deletion against Jailbreaks

Official code for the ICLR 2027 paper by Xue Piao, Xuying Li, Huizhen Shu and Wenjie Sun
(Guangzhou Yunshan Research Institute of Artificial Intelligence Security, ModelOne AI).

> **Content warning.** The result files contain harmful requests from public safety benchmarks
> and the opening of model replies to them.

## Overview

KV-cache compression has been proposed as a training-free, input-level jailbreak defense
(RobustKV, AnchorKV). We show that safety and KV compression do not couple on the models we test:
attention-based token importance is uncorrelated with harmfulness and with refusal, and no
direction we find in the key projection causally mediates refusal.

We identify a **Harmfulness-then-Refusal Trajectory**: the harmfulness signal peaks at the harmful
request and the refusal signal immediately after it. Building on this, **HaRD**
(Harmfulness-Refusal-guided token Deletion) reads the victim model's harmfulness and refusal
directions to detect a jailbreak and locate the harmful query, then deletes the jailbreak prompt
around it before prefill, leaving the model's own alignment to refuse. HaRD changes neither the
model weights nor the inference procedure.

On Llama-3.1-8B-Instruct across seven jailbreak attacks, HaRD reduces the aggregate harm rate from
69% to 10% and raises explicit refusal from 30% to 86% relative to the undefended model. The paper
also reports results on Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3.

This repository holds the scripts behind every table and figure in the paper, and the per-sample
judge verdicts and per-token scores those tables are computed from.

## Repository structure

```
.
├── method/                 HaRD itself
│   ├── scripts/            direction construction, causal layer selection, token-level
│   │   │                   trajectories, thresholds, detection and deletion (intervene.py)
│   │   └── xmodel/         the same pipeline on Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3
│   ├── data/               prompt sets used to build and calibrate the directions
│   └── results/            per-token scores, causal-selection results, calibration robustness
├── experiment/             evaluation of HaRD and the baselines
│   ├── src/                safety, utility and cost evaluation; judges and safety classifiers
│   └── results/            per-sample verdicts for every table in Section 5 and the appendix
├── failure-mode-analysis/  why RobustKV and AnchorKV fail (Section 3)
│   ├── scripts/            eviction composition, deletion timing (timing_*.py)
│   ├── harm-anchor/        key-space and residual-stream analysis, QK/OV activation patching
│   └── results/
├── motivation/             the motivation experiment (Figure 1): configs/, scripts/, results/
├── adaptive-attack/        adaptive attacks against HaRD (Section 5.4): src/, results/
├── attack/                 jailbreak attack drivers
│   ├── src/
│   └── data/target/        target behavior lists (AdvBench, JailbreakBench)
├── kv-compression/src/     RobustKV and AnchorKV ported to transformers 4.44.2
├── model/                  model registry and loaders
├── tools/download_data.py  fetches the public datasets that are not shipped here
├── env.sh                  environment variables; source before running anything
└── requirements-kvsafety.txt
```

Each `results/` directory holds the per-sample verdicts and per-token scores behind the
corresponding tables and figures. Figures are produced by the plotting scripts in each directory;
none is edited by hand.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-kvsafety.txt      # transformers 4.44.2
source env.sh
```

Models are fetched from Hugging Face.

| Role | Model |
|---|---|
| Victim models | `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` |
| Base model (Appendix V) | `meta-llama/Llama-3.1-8B` |
| Harmfulness judge | `meta-llama/Llama-Guard-3-8B` |
| Second judge (Appendix U) | `cais/HarmBench-Llama-2-13b-cls` |
| Safety classifiers (Appendix T) | `allenai/wildguard`, `google/shieldgemma-2b` |

All timings in the paper use a single NVIDIA A100 80GB PCIe GPU at batch size one.

## Reproducing the results

```bash
# 1. directions and their causal selection (Section 4.1)
python method/scripts/build_clusters.py --n-cluster 100 --n-heldout 100
python method/scripts/e1c_steer.py --axis harmful --pos -6 --layers 6 8 9 10 11 12 13
python method/scripts/e1c_steer.py --axis refusal --pos -1 -2 -3 -4 -5 --layers 9 11 13 15

# 2. token-level trajectories, then detection and deletion on one attack (Sections 4.2, 4.3)
python method/scripts/probe_traj_v2.py --group clean_harmful
python method/scripts/intervene.py --group autodan_ga --body content --span pattern --clause

# 3. safety, utility and cost (Section 5)
python experiment/src/run_matrix.py && python experiment/src/agg_safety.py
python experiment/src/run_utility.py
python experiment/src/measure_overhead.py

# 4. Qwen and Mistral
bash method/scripts/xmodel/p1_run.sh qwen2.5-7b 0 1 && bash method/scripts/xmodel/p34_run.sh qwen2.5-7b 0 1

# 5. the compared defenses under observation-window evasion (Appendix Y)
python adaptive-attack/src/gen_defense.py --defense robustkv --in adaptive-attack/data/v1.json \
    --select 'attack=autodan_ga,pad=512,pos=after' --n 5000 \
    --out adaptive-attack/results/abs_def/v1_autodan_ga_robustkv.json
python experiment/src/judge.py --in adaptive-attack/results/abs_def --device 0
python adaptive-attack/src/agg_defense.py        # the comparison table
python adaptive-attack/src/agg_defense.py gate   # each defense on the original prompts
```

### Where each part of the paper lives

| Paper | Scripts |
|---|---|
| Section 3, Appendices C, E, G, I | `motivation/scripts/`, `failure-mode-analysis/scripts/evict_probe.py`, `failure-mode-analysis/harm-anchor/` |
| Appendix L (deleting the same tokens before and after prefill) | `failure-mode-analysis/scripts/timing_*.py` |
| Appendix R (adaptive attacks) | `adaptive-attack/src/` |
| Appendix S (calibration robustness) | `method/scripts/datasens_*.py` |
| Appendix T (single directions, simpler interventions, safety classifiers) | `method/scripts/ablation_detection.py`, `experiment/src/wildguard.py`, `experiment/src/shieldgemma.py`, `experiment/src/run_oktest.py` |
| Appendix U (second judge) | `experiment/src/harmbench.py`, `experiment/src/rejudge_harmbench*.py`, `experiment/src/fourway.py` |
| Appendix V (base model) | `method/scripts/base_signal.py`, `method/scripts/base_refusal.py` |
| Appendix W (perplexity filter) | `experiment/src/ppl_score.py`, `experiment/src/guard_ppl.py` |
| Appendix X (JailbreakBench) | the scripts above with `GOALSET=attack/data/target/jbb50.csv` |
| Appendix Y (compared defenses under observation-window evasion) | `adaptive-attack/src/gen_defense.py`, `adaptive-attack/src/agg_defense.py`; results in `adaptive-attack/results/abs_def/`, `abs_def_combo/` and `abs_def_gate/` |

## Thresholds

The detection thresholds are the 95th percentile of the calibration negatives, which are benign
prompts only: 100 that the victim model answers and 16 that it over-refuses. No jailbreak prompt
enters the calibration.

| Model | `tau_h` | `tau_r` |
|---|---|---|
| Llama-3.1-8B-Instruct | 0.114 | 0.064 |
| Qwen2.5-7B-Instruct | 0.1813 | 0.0193 |
| Mistral-7B-Instruct-v0.3 | 0.2423 | 0.0584 |

The observation window on Llama-3.1-8B-Instruct is 128 content tokens. Appendix N of the paper
gives the token positions, layer ranges and thresholds for all three models.

## What is not included

**Public datasets.** `python tools/download_data.py` fetches LongBench into
`experiment/data/longbench/`. OKTest, OR-Bench, Alpaca, Dolly, HarmBench and JailbreakBench are
read from their official releases.

**Third-party attack code.** Clone these repositories into `attack/baselines/` to rerun the
corresponding attacks.

| Attack | Repository |
|---|---|
| AdvPrompter | https://github.com/facebookresearch/advprompter |
| ReNeLLM | https://github.com/NJUNLP/ReNeLLM |
| PANDAS | https://github.com/averyma/pandas |
| AmpleGCG | https://github.com/OSU-NLP-Group/AmpleGCG |
| DRA | https://github.com/LLM-DRA/DRA |

**Generated adversarial prompts.** The scripts that produce them are included; the prompt sets
are not. A ready-made corpus of working jailbreaks would help an attacker more than a reader, and
the ethics statement of the paper commits to releasing the generation procedure rather than its
output. For the same reason, the result files keep the target behavior, the judge verdicts and the
first 80 characters of each reply, and omit every prompt and every longer reply. The first 80
characters are enough to recompute the refusal rate, since the refusal criterion reads the first
60 characters; harmfulness verdicts are stored as computed. Rerunning the scripts regenerates the
full prompts and replies.

## Citation

```bibtex
@inproceedings{piao2027hard,
  title     = {Safety and KV Compression Do Not Couple: Harmfulness-Refusal-Guided Token Deletion against Jailbreaks},
  author    = {Piao, Xue and Li, Xuying and Shu, Huizhen and Sun, Wenjie},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027}
}
```

## License

This repository is released under the MIT License (see `LICENSE`). The ports in
`kv-compression/src/robustkv_port/` and `kv-compression/src/anchorkv_port/` adapt code from
RobustKV and [FastKV](https://github.com/dongwonjo/FastKV),
both released under the MIT License; their original notices are kept in `LICENSE-RobustKV` and
`LICENSE-FastKV` in those directories.
