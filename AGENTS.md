# torchforge Project Instructions

## Project Overview
torchforge is a PyTorch-native LLM post-training library (sft, rl) on top of monarch. This project is in early experimental stage and therefore expect inconsistent abstractions.

## Tech Stack
- **Python**: 3.10-3.12 (strict requirement)
- **Core Dependencies**:
  - PyTorch 2.9.0
  - monarch (orchestrator)
  - torchtitan (distributed training)
  - vLLM (LLM inference)
  - torchstore (weight sync)
- **ML Stack**: Hugging Face (datasets, tokenizers), wandb
- **Config**: OmegaConf for YAML-based configuration

## Project Structure
```
pytorch/torchforge/
├── src/forge/          # Core library code
├── apps/               # Example applications
│   ├── grpo/          # GRPO training app
│   └── sft/           # Supervised fine-tuning app
├── tests/             # Test suite
├── docs/              # Documentation
├── scripts/           # Installation and utility scripts
└── assets/            # Project assets
```

## Development Workflow

### Testing
- **Framework**: pytest with coverage
<!-- - **Run tests**: `buck2 test fbcode//pytorch/torchforge:test_target` -->
- **Test files**: Located in `tests/` directory
- **Config**: See `[tool.pytest.ini_options]` in pyproject.toml
- **Show locals**: Tests automatically show local variables in tracebacks

### Running Applications
Check if conda environment is available, it's usually called `forge`

```bash
# GRPO training (requires 3+ GPUs)
python -m apps.grpo.main --config apps/grpo/qwen3_1_7b.yaml
# or with uv
uv run apps/grpo/main.py --config apps/grpo/qwen3_1_7b.yaml
# SFT training
python -m apps.sft.main --config apps/sft/llama3_8b.yaml
```

### Installation
```bash
# Standard installation
conda create -n forge python=3.10
conda activate forge
uv pip install .

# Or use install script (with system deps)
./scripts/install.sh
```

## Code Style & Linting
- **Linter**: flake8 (config in `.flake8`)
- **Pre-commit hooks**: Configured in `.pre-commit-config.yaml`
<!-- - **Before committing**: Always run `arc lint --apply-patches` -->

## Important Constraints
- **Early stage**: Expect bugs, incomplete features, API changes

## Meta-specific Context
- **Location**: `fbcode//pytorch/torchforge`
<!-- - **Build system**: Use Buck2 for all builds and tests -->
- **Source control**: Sapling (sl/hg commands)
<!-- - **Package manager**: uv is preferred, but pip/conda also work -->

## When Making Changes
1. **Focus on abstractions**: Keep infra separate from model logic
2. **Maintain usability**: Changes should preserve rapid research iteration
<!-- 3. **Test with Buck2**: Never run tests directly with Python -->
4. **Follow RL patterns**: Align with existing RL loop abstractions
5. **Document configs**: Apps use YAML configs extensively

## Key Files to Know
- `fbcode/monarch/`: mirror of the monarch Github repro.
- `fbcode/pytorch/torchforge/`: mirror of the torchforge Github repro.
- `fbcode/pytorch/torchstore/`: mirror of the torchstore Github repro.
- `pyproject.toml`: Project metadata, dependencies, build config
- `apps/*/main.py`: Application entry points
- Config files in `apps/`: YAML configs for different models (Llama3, Qwen, etc.)

## External Resources
- **Documentation**: https://meta-pytorch.org/torchforge
- **GitHub**: https://github.com/meta-pytorch/torchforge

## Troubleshooting

### Issue 1: Missing Keys in Checkpoint State Dict

**Symptom**:
```
RuntimeError: Missing key in checkpoint state_dict: lm_head.weight
```

**Potential Root Cause**: HuggingFace cache has partial download - config and tokenizer files present but model weight files (`.safetensors`) are missing.
**Potential Root Cause**: HuggingFace safe tensor file for that specific model has different schema than the one expected by TorchTitan. e.g. You can find the schema for Qwen3-1.7B-Base in https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/model.safetensors

### Issue 2: Checkpoint Folder Reuse When Switching Models

**Symptom**: Loading fails or uses wrong weights when switching between models (e.g., switching from Qwen3-1.7B to Qwen3-0.6B).

**Potential Root Cause**: The `checkpoint.folder` path in your YAML config points to checkpoint from a different model.
