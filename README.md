
`<div align="center">

# 🦙 TinyCoder — Python Coding Assistant

### Fine-tuned TinyLlama-1.1B with QLoRA for Instruction-Based Python Code Generation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.x-yellow)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-QLoRA-orange)](https://github.com/huggingface/peft)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*A lightweight, memory-efficient LLM fine-tuned to generate Python code from natural language instructions — trained and runnable on a single consumer GPU.*

[Overview](#-overview) • [Features](#-features) • [Architecture](#-architecture) • [Installation](#-installation) • [Usage](#-usage) • [Training](#-training-details) • [Results](#-results) • [Roadmap](#-roadmap)

</div>

---

## 📌 Overview

**TinyCoder** is a parameter-efficient fine-tune of [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) trained on the [`iamtarun/python_code_instructions_18k_alpaca`](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca) dataset to act as an instruction-following **Python coding assistant**.

The project demonstrates a complete, production-style fine-tuning pipeline using **QLoRA (Quantized Low-Rank Adaptation)** — enabling full instruction-tuning of a language model on consumer-grade hardware (e.g. a single T4/RTX GPU) by combining:

- **4-bit quantization** (via `bitsandbytes`) to drastically cut memory footprint
- **LoRA adapters** (via `peft`) to fine-tune <1% of total parameters
- **Supervised Fine-Tuning (SFTTrainer)** (via `trl`) for efficient instruction tuning

The result is a compact, deployable model capable of generating syntactically correct, instruction-aligned Python code — ideal for learning, prototyping, or embedding into developer tools.

---

## ✨ Features

- 🔩 **QLoRA Fine-Tuning Pipeline** — end-to-end script from raw dataset to trained adapter
- 🧠 **4-bit Quantized Base Model** — runs on limited VRAM without sacrificing training quality
- 🎯 **Instruction-Tuned for Code Generation** — trained on 18k Python instruction-output pairs
- ⚡ **Fast Inference Script** — load base model + LoRA adapter and generate code in seconds
- 📦 **Modular & Reproducible** — clean separation of config, training, and inference logic
- 🖥️ **Consumer-Hardware Friendly** — no need for enterprise-grade GPUs

---

## 🏗️ Architecture

```
                ┌─────────────────────────┐
                │   TinyLlama-1.1B (Base) │
                │      4-bit Quantized    │
                └────────────┬────────────┘
                             │
                    ┌────────▼─────────┐
                    │   LoRA Adapters   │
                    │  (rank, alpha,    │
                    │   target modules) │
                    └────────┬─────────┘
                             │
                 ┌───────────▼────────────┐
                 │      SFTTrainer         │
                 │  (trl + Alpaca-style    │
                 │   instruction prompts)  │
                 └───────────┬────────────┘
                             │
                  ┌──────────▼───────────┐
                  │  Fine-tuned Adapter   │
                  │   (TinyCoder weights) │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │   Inference Pipeline  │
                  │  Prompt → Python Code │
                  └───────────────────────┘
```

---

## 📁 Project Structure

```
tinycoder/
├── train.py               # QLoRA fine-tuning script
├── inference.py            # Load model + generate code from prompts
├── config.py                # Model, LoRA, and training hyperparameters
├── data/
│   └── prepare_dataset.py   # Dataset formatting (Alpaca-style prompts)
├── adapters/                 # Saved LoRA adapter weights (post-training)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

**Requirements:** Python 3.10+, CUDA-enabled GPU (recommended), ~8–16GB VRAM

```bash
# Clone the repository
git clone https://github.com/<your-username>/tinycoder.git
cd tinycoder

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`**
```
torch>=2.1.0
transformers>=4.38.0
peft>=0.9.0
bitsandbytes>=0.42.0
trl>=0.7.10
datasets>=2.17.0
accelerate>=0.27.0
```

---

## 🚀 Usage

### 1. Fine-tune the model

```bash
python train.py \
  --base_model "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
  --dataset "iamtarun/python_code_instructions_18k_alpaca" \
  --output_dir "./adapters/tinycoder-qlora" \
  --epochs 3 \
  --batch_size 4 \
  --lora_r 16 \
  --lora_alpha 32
```

### 2. Run inference

```bash
python inference.py --prompt "Write a Python function to check if a number is prime"
```

**Example output:**
```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True
```

---

## 🔬 Training Details

| Component            | Configuration                                              |
|-----------------------|-------------------------------------------------------------|
| Base Model            | TinyLlama-1.1B-Chat-v1.0                                     |
| Quantization          | 4-bit NF4 (`bitsandbytes`)                                   |
| Fine-tuning Method     | QLoRA (LoRA on quantized base)                               |
| Dataset               | `iamtarun/python_code_instructions_18k_alpaca` (18k samples) |
| Trainer               | `SFTTrainer` (TRL)                                           |
| LoRA Target Modules   | `q_proj`, `k_proj`, `v_proj`, `o_proj`                        |
| Prompt Format         | Alpaca-style instruction template                             |
| Hardware              | Single consumer GPU (T4 / RTX-class)                          |

---

## 📊 Results

> Add benchmark comparisons, sample generations, or loss curves here once evaluation is complete — this section is a placeholder for reproducibility and transparency.

| Metric              | Base TinyLlama | TinyCoder (Fine-tuned) |
|----------------------|----------------|--------------------------|
| Code Syntax Validity  | —              | —                        |
| Instruction Adherence | —              | —                        |
| Avg. Generation Time  | —              | —                        |

---

## 🗺️ Roadmap

- [ ] Add quantitative evaluation (pass@k / syntax validity benchmarks)
- [ ] Merge LoRA adapters into a standalone deployable checkpoint
- [ ] Push fine-tuned model to Hugging Face Hub
- [ ] Add a simple web demo (Streamlit / Gradio)
- [ ] Expand training data beyond single-turn instructions

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](../../issues) or open a pull request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.



## 🙏 Acknowledgements

- [TinyLlama Project](https://github.com/jzhang38/TinyLlama)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [Hugging Face TRL](https://github.com/huggingface/trl)
- [`iamtarun/python_code_instructions_18k_alpaca`](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca) dataset

<div align="center">

**Built with ❤️ by [Your Name](https://github.com/<hayatahmad1021>)**

</div>
