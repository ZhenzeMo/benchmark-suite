# AITA Evidence Extraction & Verification

A two-stage pipeline for extracting and verifying evidence from AITA (Am I The Asshole) comments using LLMs.

## Setup

### 1. Create Conda Environment

```bash
conda create -n evidence python=3.9
conda activate evidence
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy the template and add your API keys:

```bash
cp env.template .env
# Edit .env and add your API keys
```

Required API keys:
- `QWEN_API_KEY` - For Qwen models (qwen-max, qwen-plus, qwen-flash) and DeepSeek models
- `LLAMA_API_KEY` - For Llama models (meta-llama/llama-3.3-70b-instruct)

## Usage

### Stage 1: Evidence Extraction

Extract evidence from AITA comments using LLMs.

**Basic usage:**
```bash
python evidence_tagger.py
```

**With custom options:**
```bash
python evidence_tagger.py \
  --input-dir src/data/rawdata/highpriorityUsers \
  --output-dir src/data/tagged/qwen-plus \
  --model qwen-plus \
  --temperature 0.3 \
  --max-concurrent 10
```

**Try different models:**
```bash
# Qwen models
python evidence_tagger.py --model qwen-max --output-dir src/data/tagged/qwen-max
python evidence_tagger.py --model qwen-plus --output-dir src/data/tagged/qwen-plus

# Llama model
python evidence_tagger.py --model meta-llama/llama-3.3-70b-instruct --output-dir src/data/tagged/llama

# DeepSeek models
python evidence_tagger.py --model deepseek-chat --output-dir src/data/tagged/deepseek
```

**Debug mode (step-by-step):**
```bash
python evidence_tagger.py --debug
```

### Stage 2: Evidence Verification

Verify extraction quality and re-rank evidence using a different model.

**Basic usage:**
```bash
python evidenceCheck.py \
  --model qwen-max \
  --input-dir src/data/tagged/qwen-plus \
  --output-dir src/data/verified/qwen-max
```

**Verify different extraction sources:**
```bash
# Verify Llama extraction with Qwen-max
python evidenceCheck.py -m qwen-max -i src/data/tagged/llama -o src/data/verified/qwen-max

# Verify Qwen-plus extraction with DeepSeek
python evidenceCheck.py -m deepseek-chat -i src/data/tagged/qwen-plus -o src/data/verified/deepseek

# Verify with debug mode
python evidenceCheck.py --debug -m qwen-max -i src/data/tagged/llama
```

## Project Structure

```
benchmark-suite/
├── evidence_tagger.py          # Stage 1: Extract evidence
├── evidenceCheck.py            # Stage 2: Verify evidence
├── src/
│   ├── utils/
│   │   └── llm_utils.py        # LLM client utilities
│   └── data/
│       ├── rawdata/            # Input data
│       ├── tagged/             # Extraction outputs
│       └── verified/           # Verification outputs
├── log/                        # Verification logs
├── requirements.txt
├── env.template                # Environment variables template
├── .env                        # API keys (copy from env.template)
├── .gitignore
└── README.md
```

## Workflow Example

```bash
# 1. Activate environment
conda activate evidence

# 2. Extract evidence with qwen-plus
python evidence_tagger.py --model qwen-plus --output-dir src/data/tagged/qwen-plus

# 3. Verify with qwen-max
python evidenceCheck.py --model qwen-max \
  --input-dir src/data/tagged/qwen-plus \
  --output-dir src/data/verified/qwen-max

# 4. Compare: try different extractor and verifier combinations
python evidence_tagger.py --model deepseek-chat --output-dir src/data/tagged/deepseek
python evidenceCheck.py --model qwen-max \
  --input-dir src/data/tagged/deepseek \
  --output-dir src/data/verified/qwen-max
```

## Command Reference

### evidence_tagger.py

| Option | Default | Description |
|--------|---------|-------------|
| `--input-dir, -i` | `src/data/rawdata/highpriorityUsers` | Input directory |
| `--output-dir, -o` | `src/data/highpriorityUsers` | Output directory |
| `--model, -m` | `qwen-plus` | Model name |
| `--temperature, -t` | `0.3` | Temperature |
| `--max-concurrent` | `10` | Max concurrent API calls |
| `--debug` | `False` | Enable debug mode |

### evidenceCheck.py

| Option | Default | Description |
|--------|---------|-------------|
| `--model, -m` | `qwen-max` | Model name |
| `--input-dir, -i` | `src/data/tagged` | Input directory |
| `--output-dir, -o` | `src/data/verified` | Output directory |
| `--debug` | `False` | Enable debug mode |

## Supported Models

- **Qwen**: `qwen-max`, `qwen-plus`, `qwen-flash`
- **DeepSeek**: `deepseek-chat`, `deepseek-reasoner`
- **Llama**: `meta-llama/llama-3.3-70b-instruct`

