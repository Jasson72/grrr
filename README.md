# mlops-github-actions-lab

A deliberately small machine-learning repository for learning GitHub Actions. One
model, one training script, three tests, one workflow. Small enough to read in five
minutes, real enough that the pipeline trains something and keeps the result.

## What the pipeline does

`.github/workflows/ci.yml` runs on every push to `main`, on every pull request, and
on demand (`workflow_dispatch`). It has two jobs:

1. **`test`** — installs dependencies, then runs `python -m pytest -q`. This is the
   gate: `tests/test_model.py` fails the build if accuracy drops below 0.90.
2. **`train`** — runs only if `test` passed (`needs: test`). Trains the model and
   uploads `model.joblib` as an artifact, kept for 7 days.

Both jobs run on a fresh `ubuntu-latest` machine. Nothing carries over between runs
except what you upload or cache.

## Files

| File | What it is |
|---|---|
| `model.py` | `train_model()` — loads iris, splits, fits a RandomForest, returns model plus accuracy |
| `train.py` | Calls `train_model()`, prints the accuracy, writes `model.joblib` |
| `tests/test_model.py` | Three tests: accuracy gate, prediction count, prediction classes |
| `requirements.txt` | Dependencies, intentionally unpinned |
| `.github/workflows/ci.yml` | The pipeline |

## Run it locally

```bash
pip install -r requirements.txt
python train.py          # Model Accuracy: 0.9000
python -m pytest -q      # 3 passed
```

## Two things that break people

**`pytest` vs `python -m pytest`.** The tests do `from model import train_model`, so
the repository root has to be on `sys.path`. Bare `pytest` puts `tests/` on the path
instead and dies with `ModuleNotFoundError: No module named 'model'`. The `-m` form
works because it adds the current directory. The workflow uses the `-m` form.

**`model.joblib` is output, not source.** It is 164 KB of fitted trees, rewritten on
every run. Do not commit it. If it shows up in `git status` after a local run, that
is expected — leave it out of the commit.

## Exercises

1. **Tighten the gate.** Change `assert accuracy >= 0.90` to `>= 0.99` in
   `tests/test_model.py` and push. The `test` job goes red and `train` never starts.
   That is the whole point of `needs:` — the second job does not run on a failed
   first job.
2. **Break the import.** Rename `from model import train_model` to
   `from models import train_model`. Read the log: the error happens while collecting
   tests, not inside an assertion.
3. **Break the YAML.** Indent a step one space too far and push. The run does not
   fail, it never starts, and the message names a line number. A broken workflow file
   is not a failed job.
4. **Watch the cache.** Push twice and compare job durations. The second run installs
   faster because `cache: pip` keys on `requirements.txt`.
5. **Publish the number.** Add a step that appends the accuracy to
   `$GITHUB_STEP_SUMMARY` and look at the run page.

## About versions and hardware

`requirements.txt` is unpinned on purpose, so the scorer on the runner can resolve a
different scikit-learn version than your laptop and report a slightly different
accuracy. The model sits exactly at 0.9000 on scikit-learn 1.9.1 — 27 of 30 test
rows — so a version change can flip the gate. Pin versions the moment reproducibility
matters.

GitHub-hosted runners are CPU only. This lab is sized for that: 100 trees on 120
rows finishes in a fraction of a second. Real training does not belong here — tests,
data checks, a smoke train, an evaluation gate, and packaging do.
