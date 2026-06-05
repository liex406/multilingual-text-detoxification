# Multilingual and Explainable Text Detoxification

Reproduction of **COLING 2025** paper:  
> Dementieva et al., *Multilingual and Explainable Text Detoxification with Parallel Corpora*  
> https://aclanthology.org/2025.coling-main.535/

## Environment

- GPU: RTX 3090 24GB
- CUDA: 12.1
- Python: 3.12
- PyTorch: 2.3.0

## Project Structure
scripts/
├── train_classifier.py       # Module 1: XLM-R toxicity classifier
├── train_mbart.py            # Module 2: mBART detoxification fine-tuning
├── eval_mbart.py             # Per-language chrF evaluation
├── joint_eval.py             # Joint Score evaluation (STA × SIM × ChrF)
├── delete_with_lexicon.py    # Delete baseline with official toxic lexicon
├── final_plot.py             # Visualization of all results
└── qwen_explainable_detox.py # Explainable detox using Qwen2.5-7B (GPT-4 replacement)
outputs/
├── joint_score_comparison.png
└── final_reproduction_report.png

## Quick Start

```bash
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com

# Train classifier
python scripts/train_classifier.py

# Fine-tune mBART
python scripts/train_mbart.py

# Evaluate Joint Score
python scripts/joint_eval.py

# Explainable detoxification (local Qwen2.5-7B)
python scripts/qwen_explainable_detox.py
```

## Results Summary

| Method | AVG Joint Score |
|--------|----------------|
| Duplicate [Paper] | 0.126 |
| Duplicate [Ours]  | 0.127 |
| Delete [Paper]    | 0.302 |
| Delete [Ours]     | 0.350 |
| mBART [Paper]     | 0.283 |
| mBART [Ours]      | 0.330 |

## Citation

```bibtex
@inproceedings{dementieva-etal-2025-multilingual,
    title     = "Multilingual and Explainable Text Detoxification with Parallel Corpora",
    author    = "Dementieva, Daryna et al.",
    booktitle = "Proceedings of the 31st International Conference on Computational Linguistics",
    year      = "2025",
    url       = "https://aclanthology.org/2025.coling-main.535/"
}
```
