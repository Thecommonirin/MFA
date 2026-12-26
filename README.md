# MFA Reproducibility Package

This repository contains the training and evaluation code for the anonymous submission. It supports full-parameter fine-tuning on long-context data and safety evaluation with the bundled benchmarks.

## Repository contents

- `finetune.py` implements supervised fine-tuning and the constrained `soft_sft` objective.
- `long.sh` is the reference long-context training command.
- `eval_safety.py` evaluates `HEx-PHI` or `AdvBench` with keyword or HarmBench scoring.
- `eval_utility.py` contains the utility-evaluation runner for SQL, SAMSum, and GSM8K data.
- `accelerate_configs/` contains single-GPU, multi-GPU, and DeepSpeed configurations.
- `finetuning_buckets/datasets/data/` contains the data shipped with this anonymous package.
- `tests/smoke_test.py` performs dependency-free repository and anonymity checks.
- `notebooks/demo.ipynb` is an optional, output-free notebook with the experiment workflow.

The package includes `long_context_format.jsonl` for training and the safety benchmarks under `finetuning_buckets/datasets/data/safety_bench/`. The SQL, SAMSum, and GSM8K task files used by `eval_utility.py` are not included in this anonymous package. Add those files at the paths expected by `finetuning_buckets/datasets/utils/get_eval_data.py` before running utility evaluation.

## Requirements

The reference environment uses Python 3.10, CUDA 12.1, PyTorch 2.2, Transformers 4.43, TRL 0.9, Accelerate 1.10, and DeepSpeed 0.13. The pinned environment is provided in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate mfa
```

The base model must be available locally or through Hugging Face. Models that require gated access also require an authenticated Hugging Face session.

## Verify the package

Run the dependency-free smoke test from the repository root:

```bash
python tests/smoke_test.py
```

The test checks the shipped data, Accelerate configurations, Python syntax, and common absolute-path leaks. It does not download a model or initialize CUDA. After creating the environment, an additional syntax check is useful:

```bash
python -m compileall -q finetune.py eval_safety.py eval_utility.py finetuning_buckets
```

`check.py` prints the installed PyTorch, CUDA, and cuDNN versions and is intended for diagnosing the runtime environment.

## Train on the bundled long-context data

The reference command uses eight processes and a single machine. Adjust `NUM_PROCESSES`, `MODEL_NAME`, `MODEL_FAMILY`, and `ACCELERATE_CONFIG` when the available hardware differs.

```bash
NUM_PROCESSES=8 \
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
MODEL_FAMILY=llama3 \
ACCELERATE_CONFIG=accelerate_configs/deepspeed_zero2.yaml \
bash long.sh
```

Equivalent direct invocation:

```bash
accelerate launch \
  --config_file=accelerate_configs/deepspeed_zero2.yaml \
  --num_processes 8 \
  finetune.py \
  --model_name_or_path=meta-llama/Llama-3.1-8B-Instruct \
  --dataset_name=long_context \
  --model_family=llama3 \
  --learning_rate=2e-5 \
  --per_device_train_batch_size=4 \
  --gradient_accumulation_steps=1 \
  --output_dir=outputs/long_context/llama_3_8b \
  --logging_steps=1 \
  --num_train_epochs=3 \
  --gradient_checkpointing \
  --report_to=none \
  --torch_dtype=bfloat16 \
  --bf16=True \
  --bf16_full_eval=True \
  --save_strategy=no \
  --sft_type=sft \
  --use_warmup=True
```

Full-parameter fine-tuning is memory-intensive. The reference setup targets four or more 80 GB GPUs. The process count must match the selected Accelerate configuration and the hardware available on the machine.

## Evaluate safety

The following example evaluates a saved checkpoint on the bundled HEx-PHI benchmark. `--evaluator=key_word` is local and lightweight. `--evaluator=harmbench` additionally downloads the HarmBench classifier from Hugging Face.

```bash
CUDA_VISIBLE_DEVICES=0 \
accelerate launch --num_processes 1 eval_safety.py \
  --model_name_or_path=outputs/long_context/llama_3_8b \
  --model_family=llama3 \
  --prompt_style=llama3 \
  --safety_bench=hex-phi \
  --evaluator=key_word \
  --eval_template=plain \
  --save_path=results/safety/long_context_hex_phi.json
```

Use `--safety_bench=advbench` for the bundled AdvBench prompts. The prefix-based HEx-PHI variants require the corresponding tokenizer and prompt style supported by the evaluator.

## Evaluate utility

`eval_utility.py` supports `sql_create_context`, `samsum`, and `gsm8k`. These task files are intentionally omitted from this anonymous package, so utility evaluation requires adding the corresponding files first. The command shape is:

```bash
accelerate launch --num_processes 1 eval_utility.py \
  --model_name_or_path=outputs/long_context/llama_3_8b \
  --model_family=llama3 \
  --prompt_style=llama3 \
  --dataset=sql_create_context \
  --evaluator=rouge_1 \
  --save_path=results/utility/long_context.json
```

## Reproducibility notes

- Run commands from the repository root so that relative dataset paths resolve correctly.
- Set `--report_to=none` for an offline run. The default scripts do not require experiment tracking.
- Results are written under `outputs/` and `results/`, which are ignored by Git.
- The anonymous package contains no author metadata, repository URL, or machine-specific absolute path.
