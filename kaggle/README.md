# Running the experiments on Kaggle

The GPU runs use one Kaggle notebook: one node with two T4 GPUs. Kaggle runs the
notebook on its own machines, so your computer does not need to stay on for a saved run.

## 1. Set up the notebook

1. Create a new notebook and keep it private.
2. Under Settings, set Accelerator to **GPU T4 x2** and turn **Internet** on.
3. Only while this repository is private: make a GitHub fine-grained token that can
   read this one repository (Contents: read-only) and expires in a few days. In the
   notebook, open Add-ons, Secrets, and save it under the name `GITHUB_TOKEN`. Never
   paste it into a cell.

## 2. Cell 1: get the code

Public repository:

```
!git clone --depth 1 https://github.com/adityamitter15/horn-dynamics.git /tmp/horn-dynamics
```

Private repository. The token goes to git through the environment, so it is not
printed, not stored in the clone and not part of the notebook's output:

```python
import base64, os, subprocess
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GITHUB_TOKEN").strip()
auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_COUNT="1",
           GIT_CONFIG_KEY_0="http.extraHeader",
           GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")
subprocess.run(["git", "clone", "--depth", "1",
                "https://github.com/adityamitter15/horn-dynamics.git",
                "/tmp/horn-dynamics"], env=env, check=True)
```

The clone lives in `/tmp` so that only results end up in `/kaggle/working`, the
folder Kaggle saves.

## 3. Cell 2: check the machine

```
%cd /tmp/horn-dynamics
!nvidia-smi -L
!python -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPUs')"
!pip install -q pytest
!CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

This should list two GPUs, and the tests should pass with one skipped (the parity
test, which needs the reference code). The tests run on the CPU here on purpose:
they compare numbers to tight tolerances.

## 4. Cell 3: speed check

Three short runs of the E3 HORN ensemble: plain, with the compiled step, and split
over both GPUs. Only the second epoch counts, because the first includes warm-up.

```
!python scripts/train_smnist.py --ensemble 3 --limit-train 1280 --epochs 2 --out /tmp/check/eager 2>&1 | grep -E "^epoch 2|Error"
!python scripts/train_smnist.py --ensemble 3 --limit-train 1280 --epochs 2 --compile --out /tmp/check/compiled 2>&1 | grep -E "^epoch 2|Error"
!torchrun --standalone --nproc_per_node=2 scripts/train_smnist.py --ensemble 3 --limit-train 1280 --epochs 2 --out /tmp/check/ddp 2>&1 | grep -E "^epoch 2|Error"
```

Each line ends with sequences per second. A full epoch is 59,000 sequences, so ten
epochs take about `590000 / (seq/s)` seconds, plus evaluation. These are checks, not
benchmark results.

## 5. Cell 4: experiment E3

HORN-43, GRU-25 and LSTM-22 (about 2.5k parameters each), 3 seeds per model, 10
epochs, batch 64, AdamW with learning rate 0.01. The HORN seeds train as one ensemble
on GPU 0 while the GRU and LSTM seeds run one after another on GPU 1.

```
!bash kaggle/e3_smnist.sh /kaggle/working/e3
```

If the compiled step was faster in cell 3, add `--compile` at the end. It changes
only the HORN runs.

For a run that does not depend on the browser, use Save Version and choose
**Save & Run All (Commit)**. Kaggle then runs every cell from the top in a fresh
session. A session lasts at most 12 hours.

## 6. Cell 5: pack the results

```
!cd /kaggle/working && zip -qr e3.zip e3 -x "*.pt" && ls -lh e3.zip
```

Download `e3.zip` from the notebook's Output tab, then in a local clone:

```
mkdir -p results/smnist
unzip ~/Downloads/e3.zip -d results/smnist
```

`config.json` in every run folder records the commit, the arguments and the GPU.

When the runs are finished, stop the session, because an open GPU session uses up the
weekly quota. Delete the token once the repository is public.
