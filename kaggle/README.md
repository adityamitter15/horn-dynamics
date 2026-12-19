# Running the experiments on Kaggle

The GPU experiments (E1 to E4, and E6) run in one Kaggle notebook on one node with two T4
GPUs. Kaggle runs a saved notebook on its own machines, so your computer does not
need to stay on.

| | What | Script |
|---|---|---|
| E1 | Our HORN against the reference implementation, number by number | `scripts/check_reference.py` |
| E2 | Time per training step, and one GPU against two | `kaggle/e2_throughput.sh` |
| E3 | HORN, GRU and LSTM on sequential MNIST at about 2.5k parameters, 3 seeds each | `kaggle/e3_smnist.sh` |
| E4 | 16 HORNs in one ensemble: 4 natural frequencies by 4 dampings | `scripts/train_smnist.py --grid` |
| E6 | One GPU against two as the network grows from 43 to 1024 nodes | `kaggle/e6_scaling.sh` |

## Steps

1. In Kaggle, create a notebook, choose File, Import Notebook and upload
   `kaggle/experiments.ipynb`. Keep the notebook private.
2. Under Settings, set Accelerator to **GPU T4 x2** and turn **Internet** on.
3. Only while this repository is private: make a GitHub fine-grained token that can
   read this one repository (Contents: read-only) and expires in a few days. Save it
   under Add-ons, Secrets as `GITHUB_TOKEN`. Never paste it into a cell.
4. Run the first two code cells by hand. They should show two GPUs and passing tests,
   with one test skipped (it needs the reference code).
5. Choose Save Version, then **Save & Run All (Commit)**. Kaggle runs every cell from
   the top in a fresh session, which may last up to 12 hours. Then stop the
   interactive session, because an open one uses up the weekly GPU quota.
6. When it has finished, download `results.zip` from the Output tab and unpack it in
   a local clone:

   ```
   unzip ~/Downloads/results.zip -d results
   ```

Every training run folder has a `config.json` with the commit, the arguments and the
GPU. Checkpoints (`best.pt`) stay on Kaggle. Delete the token once the repository is
public.

E6 was added later and is not in the notebook. Run the first cell (it fetches the code),
then this in a new cell, and unpack the zip in the same way:

```
!bash kaggle/e6_scaling.sh /kaggle/working/e6
!cd /kaggle/working && zip -qr e6.zip e6 -x "*.pt"
```

## Notes

- E3 runs the HORN ensemble on one GPU and the GRU and LSTM seeds on the other. These
  networks are too small to gain much from splitting a batch of 64 over two GPUs. E2
  measures that.
- E3 uses the same settings for every model: batch 64 and AdamW with learning rate
  0.01, the defaults of the reference HORN code. The GRU and LSTM are not tuned.
- If E3 would take too long, put `EPOCHS=5` in front of its command, and say so when
  reporting the result.
