# ROAR Simulation Racing, Fall 2026: Team ISLAB_HCMUTE

Ho Chi Minh City University of Technology and Education (HCMUTE), Vietnam.

## Run

```
conda activate roar_competition
cd competition_code
python competition_runner.py
```

No extra packages (numpy only). `competition_runner.py` and `infrastructure.py` are the official files, unchanged.
See [instruction.txt](instruction.txt).

## Approach

- An offline minimum-time racing line for Monza.
- A speed planner and model-based steering control that follow the line.

All code is our own, apart from the two official files.
