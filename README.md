# Qwen3 Embedding Performance Lab

CLI tools for measuring Qwen3 embedding inference and intent classification across CPU and NVIDIA GPU configurations. Runs record their configuration, timing, memory measurements, and outcome as JSON, with comparison reports generated from those files.

**Stack:** Python · PyTorch · Transformers · PEFT · bitsandbytes · scikit-learn · pandas

## Features

- Embedding generation with Qwen3-Embedding 0.6B, 4B, and 8B models.
- CPU and PyTorch CUDA execution, model-loading memory checks, and configurable batches, sequence lengths, sample counts, and seeds.
- Native embedding dimensions or Matryoshka-style truncation to a selected output size, followed by L2 normalization.
- Intent classification with frozen embeddings and a classifier head, or LoRA fine-tuning. The classification CLI accepts 0.6B and 4B models.
- Per-run JSON and logs, a single-vector inspection tool, and Excel aggregation for embedding runs.

Data comes from the [`clinc/clinc_oos`](https://huggingface.co/datasets/clinc/clinc_oos) `plus` configuration. Model weights are downloaded from Hugging Face on first use.

## Setup

Use Python 3.11 and install a PyTorch build appropriate for the machine. NVIDIA GPU runs require a compatible CUDA environment; quantized models also use bitsandbytes.

```sh
python -m venv .venv
# Linux/macOS:
. .venv/bin/activate
# Windows PowerShell instead: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the runtime before choosing a device:

```sh
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Generate embeddings

Start with a small CPU run:

```sh
python src/generate_embeddings.py --model-size 0.6b --device cpu --dimension 768 --num-samples 200 --batch-size 16 --max-length 256 --seed 42
```

Run the corresponding GPU configuration on a CUDA-capable machine:

```sh
python src/generate_embeddings.py --model-size 0.6b --device cuda --dimension 768 --num-samples 200 --batch-size 16 --max-length 256 --seed 42
```

For a larger model, use a smaller batch and its native dimension:

```sh
python src/generate_embeddings.py --model-size 4b --device cuda --dimension default --num-samples 200 --batch-size 8 --max-length 256 --seed 42
python compare_embedding_results.py
```

The loader currently selects these precision paths:

| Model | CUDA | CPU |
|---|---|---|
| 0.6B | FP16 | FP32 |
| 4B / 8B | 4-bit NF4, BF16 compute | BF16 |

Larger CPU models require enough system RAM. The preflight checks reject configurations that exceed estimated available memory, including larger-model LoRA on CPU.

## Run classification

```sh
python src/run_experiment.py --model-size 0.6b --mode frozen --device cpu --train-samples 2000 --test-samples 500 --seed 42
python src/run_experiment.py --model-size 0.6b --mode lora --device cuda --train-samples 2000 --test-samples 500 --seed 42
python compare_results.py
```

Frozen mode extracts embeddings before training the classifier head. LoRA mode updates adapters and the head. Classification reports include accuracy, macro-F1, weighted-F1, timing, and configuration.

Inspect a normalized vector independently:

```sh
python src/inspect_embedding.py --model-size 0.6b --device cpu --dimension 768 --text "Find a nearby restaurant"
```

## Outputs and verification

| Output | Contents |
|---|---|
| `results/embeddings/*.json` | Embedding configuration, status, elapsed time, samples/second, output shape, normalization statistics, and memory field |
| `results/embeddings/comparison.xlsx` | Raw runs and throughput/memory comparison sheets |
| `results/*.json` | Classification configuration, metrics, and timings |
| `results/sample_vectors/*.json` | Input text, model metadata, and full embedding vector |
| `logs/` | Run configuration, environment details, and errors |

Check `status` and `actual_num_samples` in each embedding result before comparing runs. `output_dimension` should match the selected vector size, and normalized vectors should have L2 norms close to one. A failed run records its error and returns a nonzero exit code.

The field named `peak_mem_gb` uses CUDA peak allocated memory on GPU and process RSS change on CPU; those measurements are not equivalent. Results and logs are generated locally and excluded from version control.

## Interpreting comparisons

Treat each invocation as a single experiment. The scripts do not implement a repeated-trial or warm-up protocol, and CPU/GPU precision differs by default. Record hardware and software versions, keep data and batching settings aligned, and retain the individual JSON files when evaluating results. Throughput differences across these configurations are not an isolated measure of hardware speedup.

The GPU path uses PyTorch CUDA operations and library quantization. An experimental, unverified MLX embedding adapter is also present for Apple Silicon.

`run_embedding_comparison.ps1` provides a model/device/dimension matrix, but its Python and certificate paths must be adjusted for the local environment before use.

## Repository layout

```text
src/                         Model loading, data, inference, training, metrics
compare_embedding_results.py Embedding JSON aggregation and Excel export
compare_results.py           Classification result comparison
run_embedding_comparison.ps1 Configurable PowerShell run matrix
requirements.txt             Runtime dependencies
```
