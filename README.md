# PA-GRPO: Permutation-Aware Group Relative Policy Optimization

This repository provides the implementation of **PA-GRPO (Permutation-Aware Group Relative Policy Optimization)** based on the [verl](https://github.com/volcengine/verl) framework.

## 📋 Overview

PA-GRPO is proposed to mitigate **Selection Bias** in LLMs induced by non-semantic factors (position, labels) in MCQ reasoning and LLM-as-a-Judge pairwise evaluation tasks.

Unlike standard preference optimization that treats each prompt as an independent training sample, PA-GRPO **jointly models multiple permutation variants of the same semantic instance as a Permutation Group**, and explicitly aligns cross-permutation consistency during optimization. This encourages the model to learn **permutation-invariant semantic decision strategies**.

**Main Objectives:**
- Improve **Permutation Invariance** and decision consistency
- Maintain task performance while achieving the above goals

### Supported Tasks

| Task | Model | Description |
|------|-------|-------------|
| MCQ | Llama-3.1-8B / Qwen3-8B / Qwen3-32B | Multiple-choice question answering |
| Judge | Llama-3.1-8B / Qwen3-8B / Qwen3-32B | Pairwise response comparison |

## 🛠️ Installation

### Prerequisites

- Python: 3.12.0
- PyTorch: 2.6.0+cu124
- CUDA: 12.4

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/anonymous/verl-pagrpo.git
cd verl-pagrpo

# Create conda environment (recommended)
conda create -n pagrpo python=3.12
conda activate pagrpo

# Install dependencies
pip install -r requirements-pagrpo.txt

```

## 📁 Project Structure

```
verl-pagrpo/
├── dataset/                    # Training and test datasets
│   ├── train/                  # Training data (.parquet files)
│   └── test/                   # Validation data (.parquet files)
├── my_reward/                  # Custom reward functions
│   ├── mcq_llama.py           # MCQ reward for Llama (uses <think> tag)
│   ├── mcq_qwen.py            # MCQ reward for Qwen (uses <thinking> tag)
│   ├── judge_llama.py         # Judge reward for Llama (uses <think> tag)
│   └── judge_qwen.py          # Judge reward for Qwen (uses <thinking> tag)
├── scripts/                    # Training scripts
│   ├── run_mcq_llama.sh       # MCQ training with Llama
│   ├── run_mcq_qwen.sh        # MCQ training with Qwen
│   ├── run_judge_llama.sh     # Judge training with Llama
│   └── run_judge_qwen.sh      # Judge training with Qwen
├── verl/                       # verl framework source code (modified)
├── requirements-pagrpo.txt     # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Prepare Your Model

Download or prepare your base model:
- **Llama-3.1-8B-Instruct**: [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)
- **Qwen3-8B**: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- **Qwen3-32B**: [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)

> **Note**: The Qwen scripts (`run_mcq_qwen.sh`, `run_judge_qwen.sh`) support both Qwen3-8B and Qwen3-32B. Just change the `MODEL_PATH` variable.

### 2. Configure Model Path

Edit the training script to set your model path:

```bash
# Edit scripts/run_mcq_llama.sh (or other scripts)
MODEL_PATH="/path/to/your/Meta-Llama-3.1-8B-Instruct"
```

### 3. Run Training

```bash
# MCQ task with Llama
bash scripts/run_mcq_llama.sh

# MCQ task with Qwen
bash scripts/run_mcq_qwen.sh

# Judge task with Llama
bash scripts/run_judge_llama.sh

# Judge task with Qwen
bash scripts/run_judge_qwen.sh
```

### 4. Monitor Training

```bash
# View training logs
tail -f mcq_llama3_1_8b.log

# Launch TensorBoard
tensorboard --logdir=logs/
```


## 📊 Datasets

### MCQ Task
- **Train**: `mmlu_inconsistent_5perm_think[ing].parquet` - MMLU with 5 permutations
- **Val**: `gpqa_24perm_think[ing].parquet` - GPQA with 24 permutations

### Judge Task
- **Train**: `chatbot_arena_inconsistent_all_think[ing].parquet` - Chatbot Arena pairs
- **Val**: `judge_bench_2perms_think[ing].parquet` - JudgeBench with 2 permutations

## 🔧 Key Modifications

### Custom Reward Functions (`my_reward/`)

- **Answer Extraction**: Parse `<answer>X</answer>` tags
- **Permutation Mapping**: Map permuted answers to canonical positions
- **Consistency Scoring**: Reward permutation-invariant predictions

### Modified verl Files

- **`verl/trainer/ppo/ray_trainer.py`**: Modified to support PA-GRPO's permutation group training logic.

## 📝 License

This project is based on [verl](https://github.com/volcengine/verl) and follows its Apache 2.0 License.
