# GNN training

Install the [runtime dependencies](../requirements.txt) from the repository root. Use the same graph JSON format as the synthesis pipeline with Train, Validation, and Test splits.

```sh
python -m pip install -r requirements.txt
python Verification/train_llm.py --dataset SubCora --data_dir data --gpu 0
```

Add `--v` to train on `SubCora_enhanced.json`. Choose architectures with `--models`; use `--gpu -1` for CPU execution. Run `python Verification/train_llm.py --help` for encoder and training options.
