# Clinic no-shows: should the clinic overbook this slot?

A classification tree fit on past appointments. The clinic overbooks a slot when the tree predicts a no-show, and holds it otherwise. Every fit number comes from the 30% of appointments the tree never saw.

## Reproduce the numbers

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python analysis.py
```

On macOS or Linux, use `.venv/bin/python` instead of `.venv/Scripts/python`.

The script writes:

- `output/report.txt` — the split, the tree, test-set fit, dollar value, and the calls for appointments D and E
- `output/tree_v1.png` — the fitted tree
- `output/confusion_matrices.png` — baseline and v1 on the test appointments
- `output/value_per_appointment.png` — value per test appointment
- `output/noshow_rates_training.png` — no-show rate by prior misses and text reminder, on the training appointments

The split uses `train_test_split(..., test_size=0.3, random_state=42, stratify=y)`. A fresh run matches these files.
