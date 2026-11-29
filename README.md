# DELTA: minimal reproduction

Companion code to *DELTA: Online Disturbance Learning for Cross-Track Vehicle Dynamics Prediction in Autonomous Racing*
([arXiv:2611.41687](https://arxiv.org/abs/2611.41687)).

Three self-contained files reproduce parts of the results on the RACECAR data:

- `delta_min.py` (212 lines, NumPy only) reproduces the physics rows of Table II (Putnam 4.2 → LVMS, DDM protocol and
  DynSSM protocol) and of the ablation protocol:
  - a single-track physics model fitted on Putnam run4_2 (parameters in the file, nothing is fitted at run time);
  - DELTA, the online disturbance observer: a table of one-step velocity residuals over speed × lateral acceleration
    plus a decaying fast term. It learns only from residuals that are already known when a prediction starts.
- `delta_latency.py` (146 lines, PyTorch) measures the run time of the same rollout for many candidate input sequences at
  once (see [Run time](#run-time)).
- `dynssm_min.py` (129 lines, PyTorch) trains and evaluates DynSSM\*, our unofficial re-implementation of DynSSM, under the
  DynSSM protocol with one seed, without and with DELTA (see [DynSSM\*](#dynssm)). It uses the observer of
  `delta_min.py`, so both files must lie in the same folder.

Not included: DDM, the other data sets and the ablations.

## Data

The recordings come from the `deep_dynamics/data/` folder of the Deep Dynamics repository
([linklab-uva/deep-dynamics](https://github.com/linklab-uva/deep-dynamics), commit `88c85653`). `delta_min.py` reads
`LVMS_23_01_04_A.csv` and `LVMS_23_01_04_B.csv`, `delta_latency.py` any one recording, and `dynssm_min.py` both LVMS
recordings and `Putnam_park2023_run2_1.csv`, `Putnam_park2023_run4_1.csv` and `Putnam_park2023_run4_2.csv`.

## Usage

```
pip install numpy
python delta_min.py <path to deep-dynamics>/deep_dynamics/data
```

Runtime: a few seconds on a laptop CPU.

Options for the bank angle in the rollouts (default: measured at the start and held, no future information):
`--roll` uses the measured roll of every future row, `--map` a map built from the other LVMS recording.

## Protocols

- **S1, DDM protocol (Table II):** LVMS A, first contiguous section with |v_x| ≥ 5 m/s, as in the Deep Dynamics parser;
  a start needs 15 rows of history and 51 rows of future. This gives 13 356 starts.
- **S2, ablation protocol:** the same on LVMS A and B (9 982 starts on B, 23 338 in total).
- **S3, DynSSM protocol (Table II):** every row of LVMS A and B with 14 rows of history and 15 rows of future (56 544 of
  the 56 602 rows). For the 2 s horizon, the last row is repeated; the car stands at the end of both recordings.
- The script checks all start counts.
- Horizon 50 steps (2 s at 25 Hz); mean position error at 0.6 s and 2 s.
- Variants as in Table II: `Extrapolation` (constant velocities), `Oracle` (measured velocities integrated), `P`
  (physics model alone), `P+` (physics model + DELTA).
- Paired circular moving-block bootstrap (blocks of 750 starts, i.e. 30 s, 2000 replicates, seed 0), 95 % intervals.
- `source_loss(d)` recomputes the fit criterion of the physics model on Putnam run4_2 (0.691 m).

## Expected output

```
Bank angle: measured at the start, held over the horizon (Oracle: measured roll)
Mean position error [m] at 0.6 s / 2 s (relative to Extrapolation); L = (Extrapolation - P+) / (Extrapolation - Oracle)

S1 DDM protocol, Putnam 4.2 -> LVMS A (13356 starts)
  Extrapolation 0.178 (  +0 %)   0.971 (  +0 %)
  Oracle        0.157 ( -12 %)   0.504 ( -48 %)
  P             0.196 ( +10 %)   1.469 ( +51 %)
  P+            0.161 ( -10 %)   0.584 ( -40 %)
  L(P+)         81 %   83 %
  Paired bootstrap: P+ against Extrapolation / P, relative difference [95 % interval], 0.6 s | 2 s
  P+ - Extrapolation -9.5 % [-16.6; -4.0] | -39.8 % [-49.6; -29.1]
  P+ - P             -17.6 % [-22.6; -10.7] | -60.3 % [-65.2; -52.1]

S2 ablation protocol, Putnam 4.2 -> LVMS A+B (23338 starts)
  Extrapolation 0.178 (  +0 %)   1.098 (  +0 %)
  Oracle        0.135 ( -24 %)   0.422 ( -62 %)
  P             0.184 (  +3 %)   1.263 ( +15 %)
  P+            0.144 ( -20 %)   0.587 ( -47 %)
  L(P+)         80 %   76 %
  Paired bootstrap: P+ against Extrapolation / P, relative difference [95 % interval], 0.6 s | 2 s
  P+ - Extrapolation -19.6 % [-25.5; -12.7] | -46.6 % [-52.2; -38.9]
  P+ - P             -22.0 % [-25.2; -17.9] | -53.6 % [-58.3; -47.2]

S3 DynSSM protocol, Putnam 4.2 -> LVMS A+B (56544 starts)
  Extrapolation 0.230 (  +0 %)   1.446 (  +0 %)
  Oracle        0.177 ( -23 %)   0.573 ( -60 %)
  P             0.283 ( +23 %)   2.329 ( +61 %)
  P+            0.194 ( -15 %)   0.860 ( -41 %)
  L(P+)         67 %   67 %
  Paired bootstrap: P+ against Extrapolation / P, relative difference [95 % interval], 0.6 s | 2 s
  P+ - Extrapolation -15.3 % [-19.1; -11.8] | -40.5 % [-45.1; -35.6]
  P+ - P             -31.3 % [-34.4; -28.0] | -63.1 % [-66.6; -58.8]
```

S1 and S3 are the physics rows of Table II.

## Run time

```
pip install numpy torch
python delta_latency.py <path to deep-dynamics>/deep_dynamics/data/Putnam_park2023_run4_2.csv [--max N]
```

`delta_latency.py` rolls out the physics model + DELTA for B candidate input sequences from the same measured state
(one control cycle of a sampling-based MPC). All candidates share one disturbance table and look it up at their own
predicted states. The script

1. checks the PyTorch rollout against `delta_min.rollout` on every start of the recording (float64), once with the
   measured roll as bank angle and once flat;
2. times one cycle of 50 steps in float32: as a CUDA graph and eagerly on the GPU, eagerly on the CPU;
3. times the observer update per measurement (NumPy).

Any recording of the data folder works; the run time does not depend on the data. The timing uses the recording without
the bank angle, because the roll channel of Putnam run4_2 is not usable as a bank angle. The first check uses it anyway,
to exercise the bank-angle terms; on LVMS A (bank angle up to 0.35 rad), both checks give 1.1e-13 m.

### Expected output

Measured on a laptop:

- CPU: AMD Ryzen AI 7 350 (8 cores, 16 threads);
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU;
- Windows 11, Python 3.12, NumPy 2.4.3, PyTorch 2.11.0 (CUDA 12.8).

```
Check against delta_min.rollout (11441 starts, float64, bank angle): max deviation 3.1e-12 m
Check against delta_min.rollout (11441 starts, float64, flat): max deviation 1.1e-13 m

Latency of one cycle, K = 50 steps, float32 (median / p95)
device                  B       ms      p95      Hz  ms / candidate
CPU, eager              1    50.49    67.66      20        50.49045
CPU, eager             16    47.12    54.26      21         2.94469
CPU, eager            256    57.33    59.18      17         0.22396
GPU, eager              1   201.56   243.49       5       201.56350
GPU, eager           1024   216.01   240.02       5         0.21095
GPU, eager          16384   221.58   276.47       5         0.01352
GPU, CUDA graph         1     9.76    10.89     102         9.76085
GPU, CUDA graph        16    10.22    12.86      98         0.63876
GPU, CUDA graph       256     9.92    13.30     101         0.03875
GPU, CUDA graph      1024    10.03    11.59     100         0.00980
GPU, CUDA graph      4096    10.54    13.36      95         0.00257
GPU, CUDA graph     16384     9.65    11.98     104         0.00059
GPU: NVIDIA GeForce RTX 5060 Laptop GPU | torch 2.11.0+cu128
Observer update per measurement (NumPy): 0.0056 ms (p95 0.0058 ms)
```

The check lines are exact up to rounding. The times depend on the hardware. Between runs on this laptop, the CUDA-graph
times varied by a few percent; the eager times are bound by the CPU and varied by up to about 25 %.
Without a CUDA device, only the CPU rows and the observer update are printed.

Notes:

- **The numbers need a CUDA graph.** The rollout consists of many small GPU operations, so the time is set by the number
  of kernel launches, not by the batch size. Run eagerly, one cycle takes 170 to 220 ms on the same GPU, for any B. The
  script prints both. In this regime the eager time is bound by the CPU, which issues the launches.
- **The time is nearly constant in B** up to 16 384 candidates, for the same reason.
- **On the CPU, use NumPy.** The eager PyTorch rollout on the CPU takes 40 to 56 ms for one candidate; the NumPy rollout
  in `delta_min.py` is faster there.
- This file is a compact re-implementation for the repository. The run times reported in the paper were measured with the
  full evaluation pipeline on an RTX 5060 Ti (9.4 ms for one candidate, about 10 ms for 16 384); the laptop numbers above
  are in the same range, but they are not the same measurement.
- The run times of the learned models are not part of this repository.
- **Side note, beyond 16 384 candidates:** `--max N` continues the CUDA-graph rows in powers of two up to B = 2^N. On the
  same laptop GPU (8 GB), the time stays near 10 ms up to about 32 000 candidates and then grows linearly, at roughly
  0.2 µs per candidate: 131 072 candidates take about 19 ms (54 Hz), one million about 177 ms. Memory ends between 4 and
  8 million candidates (`--max 22` still fits). This covers the rollout only, without cost evaluation, and is not part of
  the paper.

## DynSSM\*

`dynssm_min.py` is a compact version of our **unofficial re-implementation** of DynSSM (Arrafi et al. 2026,
[arXiv:2605.08489](https://arxiv.org/abs/2605.08489)), the learned host marked DynSSM\* in the paper. The authors of
DynSSM have not published their code, so this is not their implementation; the open choices are listed under
[Assumptions and deviations](#assumptions-and-deviations). The script covers the DynSSM protocol of Table II, without
and with DELTA, with one seed. No data are included (see [Data](#data)).

```
pip install numpy torch
python dynssm_min.py <path to deep-dynamics>/deep_dynamics/data [seed]
```

Runtime: about 13 min on the laptop GPU of [Run time](#run-time) (100 training epochs, then the evaluation). A CUDA device is recommended;
without one, the script runs on the CPU, but the training takes much longer.

- **Model:** a physics layer (single-track model with longitudinal load transfer and a load-dependent Pacejka tyre,
  one Euler step), a diagonal state-space encoder and a GRU over the window of 15 rows, bounded coefficients and a
  gated residual.
  - Layer sizes, nominal coefficients and vehicle constants: see [Assumptions and deviations](#assumptions-and-deviations).
- **Training:** one-step pairs of Putnam run2_1 + 2 × run4_2.
  - These are 62 419 rows, the sample count of the DynSSM paper.
  - Kept are the 56 554 pairs whose window rows and target all have v_x ≥ 5 m/s.
  - Loss: normalised targets plus a penalty on the coefficients (λ = 1e-3).
  - Adam (learning rate 1e-3, batch 128), 100 epochs. Kept is the epoch with the smallest one-step loss on Putnam
    run4_1 (41 684 pairs).
- **Test (DynSSM protocol):** every start of LVMS A and B with 14 rows of history (56 544 starts).
  - Recursive rollout: the prediction enters the window, the inputs come from the recording, and the positions are
    integrated on a flat plane. For the 2 s horizon, the last row of a recording is repeated.
  - Reported: the mean position error after 15 steps (0.6 s) and after 50 steps (2 s).
- **With DELTA:** the observer of `delta_min.py` (`observer`, `cell`), unchanged; the same layer as for the physics host.
  - Input: the one-step residuals of the network on every row of the recording, (v_{j+1} − f(window j)) / Δt.
  - Each start uses only the residuals that are known before it.
  - In the rollout, the table is read at the predicted state, and the fast term decays with τ = 0.3 s (Eq. 7 of the
    paper). The corrected velocities also enter the window of the network.

### Assumptions and deviations

The DynSSM paper leaves the following open. This re-implementation sets them as listed.

| Item | DynSSM paper | Here |
|---|---|---|
| Layer sizes | not given | Back-calculated from the parameter counts of the ablations (Tab. IV): GRU 48, SSM with 64 states and 16 outputs, fusion 128–128, conditioning 128, parameter head 128 → 17, residual 158 → 128 → 64 → 3 plus gate. This gives 84 151 parameters instead of 81 100. |
| Nominal coefficients θ0 | not given | Midpoint of the bounds |
| Bounds | Tab. III | Tab. III; C_m1, C_m2, C_r0 and C_r2 (not in Tab. III) from the Deep Dynamics config |
| Vehicle constants | not given | Deep Dynamics config (790 kg, l_f 1.248 m, l_r 1.7328 m); h_cg = 0.3 m and F_z0 = m g / 2 are assumptions |
| Loss and residual | weights not given | α_θ = 1, λ_θ = 1e-3, λ_r = 1; residual output without bound |
| Training data | 62 419 samples, three laps at Putnam | run2_1 + 2 × run4_2, the only combination of the recordings that gives this count |
| Validation and epochs | validation curve (Fig. 3), set and number of epochs not named | Epoch with the smallest one-step loss on run4_1. This script trains 100 epochs; our full runs trained 2 500, and the selected epoch lay between 44 and 64 for all five seeds. |
| Optimiser | not given | Adam, learning rate 1e-3, batch 128 |
| Multi-step prediction | recursive rollout (Sec. IV-A), window update not described | The predicted v_x, v_y and r enter the window, the inputs come from the recording, v_x ≥ 0.1 m/s |

**Choices made with LVMS results in view.** The goal of the re-implementation was to reach the published LVMS numbers.
θ0 was chosen by comparing candidates with the physics-only row of Tab. IV of the DynSSM paper, which is an LVMS result.
Both can only favour DynSSM\*.

**Seeds.** Table II of the paper reports the mean over five seeds (42 to 46). `dynssm_min.py` trains one seed per call:
42 by default, another one as the second argument.

### Expected output

Measured on the laptop of [Run time](#run-time):

```
epoch 50, FDE 0.6 s / 2 s [m] over the starts of LVMS A and B:
  DynSSM*          0.2723 / 1.9693
  DynSSM* + DELTA  0.1966 / 1.0136
```

Notes:

- **One seed, and the training depends on the GPU.**
  - Table II reports the mean over five seeds: 0.236 / 2.816 m alone, 0.194 / 1.128 m with DELTA.
  - In the run of the paper (RTX 5060 Ti), seed 42 gave 0.270 / 1.891 m alone and 0.196 / 0.975 m with DELTA.
  - Spread of the five seeds: alone 0.216 to 0.270 m at 0.6 s and 1.89 to 4.72 m at 2 s; with DELTA 0.190 to 0.196 m
    and 0.91 to 1.45 m. With DELTA, one seed is therefore much closer to the mean.
  - Loaded with the weights of that run (not in this repository), this file gives the same numbers in both rows, up to
    5e-7 m.
  - Training on another GPU follows a slightly different path (here epoch 50 instead of 54). Expect a value near the
    spread of the seeds, not the same digits. The laptop run above lies 0.5 to 4 % from seed 42 of the paper run. At
    0.6 s it is slightly above the spread, both alone and with DELTA.
  - On one and the same GPU, this file and our full pipeline train to bitwise identical weights. We checked this over 3
    epochs.
- The DynSSM paper reports 0.246 m at 0.6 s.
- The physics rows of the same protocol (P and P+, 56 544 starts) come from `delta_min.py` (S3), so the comparison of P+
  with DynSSM\* + DELTA in Table II can be checked with the two files.
- Not included: the DDM protocol of Table II.

## Vehicle data

`delta_min.py` and `delta_latency.py`: mass and axle distances from Yahya et al. 2023, Tab. III (803.2 kg, l_f 1.657 m,
l_r 1.315 m). Sources of the remaining constants are given as comments in the file. `dynssm_min.py` uses the constants
of the Deep Dynamics config, as our full re-implementation of DynSSM (see [DynSSM\*](#dynssm)).

## License

MIT, see `LICENSE`.
