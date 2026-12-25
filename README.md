<div align="center">
  <h1>FailForge: Distilling Procedural Competence from Persistent Failures into Code Agents</h1>
  <h3>AAAI 2027</h3>
  <a href="https://arxiv.org/abs/2608.08570"><img src="https://img.shields.io/badge/arXiv-2608.08570-b31b1b.svg" alt="arXiv: 2608.08570"></a>
</div>

Official implementation of **FailForge**, a framework for recovering training supervision from persistently failed software engineering tasks by inducing transferable procedural skills, filtering patch leakage, re-rolling out with skill guidance, and distilling the recovered trajectories into compact student code agents.

## Overview

```
Persistent Failures (F)
        │
        ▼
  1. Agentic Skill Induction  ──►  SKILL.md
        │
        ▼
  2. Leakage Judge Filtering  ──►  Clean procedural skills (regenerate if leaked)
        │
        ▼
  3. Skill-Guided Re-Rollout  ──►  Verified recovered trajectories
        │
        ▼
  4. Strip <skill_guidance>   ──►  Clean SFT mixture (RFT corpus + recovered traces)
        │
        ▼
  5. Full-Parameter SFT       ──►  Compact Student Code Agent (Qwen3.5-4B / 9B)
```

## Repository Structure

```text
FailForge/
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   └── endpoints.example.yaml       # Example OpenAI-compatible endpoint config
├── failforge/
│   ├── induce_and_rerollout.py      # Skill induction, leakage judge, and guided re-rollout
│   ├── run_eval.py                  # OpenHands evaluation runner
│   ├── strip_skill_guidance.py      # Removes <skill_guidance> blocks before SFT
│   └── task_pool.py                 # Multi-worker file-based task pool
└── scripts/
    ├── build_sft_data.py            # Converts verified trajectories to SFT JSONL
    ├── train_sft.sh                 # Full-parameter SFT launch script (ms-swift)
```

## Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Install [OpenHands](https://github.com/All-Hands-AI/OpenHands) and [SWE-bench](https://github.com/princeton-nlp/SWE-bench) (and [ms-swift](https://github.com/modelscope/ms-swift) for SFT training).
3. Configure your API endpoints via environment variables:
   ```bash
   export LLM_BASE_URL="http://localhost:8000/v1"
   export LLM_API_KEY="your-api-key"
   export LEAK_JUDGE_API_BASE="https://api.openai.com/v1"
   export LEAK_JUDGE_API_KEY="your-judge-api-key"
   ```

## Usage

### 1. Skill Induction, Leakage Filtering, and Guided Re-Rollout
```bash
python3 failforge/induce_and_rerollout.py \
  --original-run-dir ./runs/initial_rft \
  --output-dir ./runs/failforge_recovered \
  --skill-dir ./runs/skills \
  --leak-history-dir ./runs/leak_history \
  --parquet ./data/swe_gym.parquet \
  --llm-base-url "${LLM_BASE_URL}" \
  --llm-model "openai/your-teacher-model"
```

### 2. Build SFT Dataset & Strip Skill Guidance
```bash
python3 scripts/build_sft_data.py --help
python3 failforge/strip_skill_guidance.py \
  ./data/recovered_with_skill.jsonl \
  ./data/recovered_clean.jsonl
```

### 3. Train Student Code Agent (Full-Parameter SFT)
```bash
MODEL=Qwen/Qwen3.5-4B \
DATA_RFT=./data/rft_corpus.jsonl \
DATA_RECOVERED=./data/recovered_clean.jsonl \
OUTPUT_DIR=./checkpoints/failforge-qwen35-4b \
bash scripts/train_sft.sh
```

### 4. Evaluate on SWE-bench
```bash
python3 failforge/run_eval.py \
  --parquet ./data/swebench_verified.parquet \
  --output-dir ./eval_runs/failforge-qwen35-4b \
  --llm-base-url "${LLM_BASE_URL}" \
  --llm-model "openai/failforge-qwen35-4b"
```

## Citation

```bibtex
@inproceedings{lv2027failforge,
  title     = {FailForge: Distilling Procedural Competence from Persistent Failures into Code Agents},
  author    = {Lv, Dongyi and E, Fushun and Cai, Aichen and Huang, Liang and Zhang, Ya and Ding, Qiuyu and Wu, Canhui and Wang, Zhi and Zhang, Yuesong and Wang, Jiaqi and Duan, Nan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
