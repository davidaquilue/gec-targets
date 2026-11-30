# Methods

## 1. Empirical targets (`gectargets/targets.py`)

Per subject, each epoch is

1. band-passed (if the dataset has a `band`): Butterworth, zero-phase
   (`sosfiltfilt`), 4th order for the EEG / MEG bands; the fMRI datasets
   stored without filtering (HCP, sleep) use `bold`, 0.008-0.08 Hz of 2nd
   order, as the lab's HCP pipeline (which detrends and z-scores before
   filtering; the order changes FC / FS by < 1e-3 in correlation);
2. detrended (linear);
3. optionally orthogonalised (`orthogonalize`): Löwdin symmetric
   orthogonalisation (Colclough et al. 2015), from the covariance pooled over
   epochs, each node keeping the sign of its original signal;
4. z-scored;
5. optionally replaced by its Hilbert envelope (`envelope`).

Then, per epoch, and averaged over epochs:

    FC_ij = corr(x_i(t), x_j(t))
    FS_ij = < x_i(t + tau) x_j(t) > / sqrt(var_i var_j)

FS is divided by the **zero-lag** variances, so `FS_ii = acf_i(tau)`. Row =
the later node: this is the orientation of the model's `expm(tau A) S`, so
data and model share the sign of `FS_A`.

**tau** (`preprocessing.tau: "FIT"`): first lag at which the autocorrelation,
averaged over subjects, epochs and nodes, falls to 1/e. One value per dataset
and signal variant; `tau` in a dataset block fixes it for that dataset.

**Length** (`max_times` in a dataset block): every epoch is cut to its first
T samples before preprocessing. The noise in FS_A grows as the recording
gets shorter (HCP: the split-half noise power of FS_A is 2.2 times larger in
the 405-TR working-memory run than in the 1200-TR rest run), so conditions
of different lengths are compared at the same length (`HCP_RESTLR_405`).

**Split halves**: the same targets from odd and from even epochs; with a
single epoch (fMRI), from the first and the second half of the run.

**Per-epoch matrices**: with more than one epoch, FC and FS of every epoch
are also stored (`fc_epochs`, `fs_epochs`, (n_epochs, N, N)).

## 2. Models (`gectargets/models.py`)

All models are linear, `dx/dt = A x + sigma xi`. With S the stationary
covariance (`A S + S A' = -sigma^2 I`) and the first N state variables
observed:

    FC_sim = corr(S[:N, :N])
    FS_sim = (expm(tau A) S)[:N, :N] / norm

`norm` is `sqrt(S_ii S_jj)` ("zerolag", as the data) or
`sqrt(FS_ii FS_jj)` of the lagged matrix itself ("lagged", so FS_ii = 1).

| Model | Drift A | Constraint after each step | FS norm |
|---|---|---|---|
| `legacy` | `-C`, `C_ii = sum_j abs(C_ij)` | `max(C) = maxC`; `abs(S)` if `use_abs` | lagged |
| `network` | `-theta (I - gamma W)` | `W >= 0`, zero diagonal, spectral radius 1 | zerolag |
| `linear_hopf` | `[[a I - L, -diag(w)], [diag(w), a I - L]]`, `L` Laplacian of C, `w = 2 pi f` | zero diagonal, `max(C) = maxC` (`coupling_norm: "max"`); no abs | lagged |

* `network`: theta (1/s) is the mean decay rate over modes (`tr(B)/N`);
  `theta: "FIT"` uses the mean over nodes of `-ln(acf_i(tau)) / tau` from the
  targets. gamma in (0, 1) is the coupling relative to the decay.
* `linear_hopf`: one frequency per node from `freqs_path` (Hz; `{subject}` in
  the path for one file per subject), set in the dataset block (overrides the
  model's) so datasets can share or differ. `scripts/compute_node_freqs.py`
  computes it: per subject, the PSD of every node (Welch, one Hann window per
  epoch, signals preprocessed as for the targets), averaged over subjects;
  the frequency of the maximum within [fmin, fmax] (default 0.008-0.08 Hz).
  Only x is observed; the lag is applied
  to the full 2N-dimensional state. With the "lagged" normalisation, FS_ii is
  proportional to the autocovariance at tau, which becomes negative when
  `2 pi f tau > pi/2` (alpha at 10 Hz: tau > 25 ms); the fit then fails
  (non-finite FS). Use `"fs_norm": "zerolag"` in that case.
* `linear_hopf` `coupling_norm`: `"max"` (default, as neuronumba's
  `FitGEC`) keeps C without self-coupling and scales it to `max(C) = maxC`;
  the Laplacian makes the diagonal of the drift. `"diag"` is the
  normalisation of the earlier fits, the legacy one: the row sums are put on
  the diagonal before scaling, so `maxC` bounds the largest row sum and the
  coupling is weaker by the largest row sum over the largest coupling
  (about 11 times for the AAL90 sleep SC). With it the lab-default fits stopped
  within tens of iterations, and the FDT violation did not depend on the
  asymmetry of C (the same for (C + C')/2). Set it explicitly in the config:
  it is part of the fit folder name.
* Any model accepts `sigma` and `fs_norm`. FC and FS do not depend on sigma.

## 3. Learning rule (`gectargets/fitting.py`)

Starting from the SC (`prepare`: absolute value, symmetrised, normalised) or
from `|randn|` (seed from `seed`, the subject id and the initialisation
index), on the entries that are non-zero at the start:

    C += eps_fc (FC - FC_sim) + eps_fs (FS - FS_sim)
    C  = max(C, 0);  C = constraint(C)

With `step_norm: "rms"` (the updated fit of Study 4, with `fc_fs_a`) the FS
error is split into its symmetric
and antisymmetric parts, each scaled to the size of FC:

    C += eps_fc dFC + eps_fs (w_S dFS_S + w_A dFS_A)
    w_k = rms(FC) / rms(target_k)

with the rms over the off-diagonal entries (upper triangle) of the
subject's own empirical targets, so that FS_A, much smaller than FC, pulls
as hard on C as FC does. FC keeps weight 1, so eps_fc means the same as in
the original step; w_S is close to 1 when FS_S is of the size of FC. The
weights are saved with the fit (`step_weights`: FC, FS_S, FS_A). The default
`"none"` is the original step.

Every `check_every` iterations an error E is computed and the fit stops when
`(E_old - E) / E < tol` (this includes E increasing). tol bounds the
improvement between two checks, not per iteration: checking every 10
iterations stops about 10 times earlier than every 100 (neuronumba's
default, used in the fMRI and electrophysiology configs), and a single step
that raises E stops the fit.

* `legacy`: `E = mean((FC - FC_sim)^2) + mean((FS - FS_sim)^2)`;
* `normalized`: `E = sum_k mse_k / mean(target_k^2)` over FC, FS_S, FS_A
  (off-diagonal), so FS_A counts as much as FC;
* `fc_fs_a` (the updated fit): as `normalized`, over FC and FS_A only;
* `none`: never stop before `max_iter`.

Note `mse(FS) = mse(FS_S) + mse(FS_A)`: the legacy error contains FS_A, but
weighted by its size, which is small.

Every `log_every` iterations the correlation and mse of FC, FS, FS_S, FS_A
are logged (`history_*` in the subject's `.npz`).

## 4. Metrics (`gectargets/analysis.py`)

* **Edge vectors**: FC, FS_S, FS_A upper triangle; FS all off-diagonal.
* **Between-subject similarity**: correlation of edge vectors between
  subjects.
* **Leave-one-out**: corr(subject, mean of the other subjects). For FS_A, a
  sign-flip null (each subject's FS_A multiplied by a random ±1: time
  reversal) tests whether the shared direction exceeds noise.
* **Split-half identifiability** (Amico & Goñi 2018): `i_self` = mean
  corr(odd half of s, even half of s), `i_others` = mean over s != t,
  `i_diff = i_self - i_others`, accuracy = fraction of halves whose best match
  is the same subject.
* **Signal to noise of a subject's targets** (study 1, section 6). Power =
  mean square over edges, uncentred (for FS_A, 0 is the reversible
  reference); SNR = (total power - noise power) / noise power of the
  full-data estimate, < 0 when no signal is detectable.
  * split half (`snr_split_half`): noise power of (odd + even) / 2 =
    mean((odd - even)^2) / 4, since the difference holds no signal;
  * epochs (`snr_epochs`, subjects with > 1 epoch, so not fMRI): noise power
    = mean over edges of var_epochs / K. For FS_A also a one-sample t-test
    of every edge against 0 (fraction of edges passing Benjamini-Hochberg at
    5 %) and a sign-flip test of the total power (`epoch_signflip`): time
    reversal flips an epoch's FS_A exactly, so under reversibility each
    epoch's sign is arbitrary.

  Both assume independent noise between halves / epochs; correlated
  neighbouring epochs make the noise look smaller than it is.
* **Metrics over tau** (study 1, section 8): FS (all epochs, halves and,
  with more than one epoch, every epoch) is recomputed at log-spaced lags
  from 1 sample to 3 x the fitted tau of each dataset and variant, so an
  envelope is scanned over its own (longer) timescale
  (`targets.compute_tau_scan`, cached in `targets/tau_scan/tau-<tau>/`), and
  any of `analysis.SNR_METRICS` is followed over tau:
  * within subject: `snr` (split half) and `snr_epochs` (epochs), as above;
    `fdr_edges` and `epoch_signflip` (FS_A, epochs: fraction of edges
    passing FDR, fraction of subjects with sign-flip p < 0.05); `within_r`
    and `within_snr = 2 r / (1 - r)`, r the mean split-half correlation (the
    centred counterpart of `snr`);
  * between subjects: `between_r`, `loo_r`, `signflip_z` (FS_A: mean LOO r
    in SDs of the subject sign-flip null), and `i_diff`, `accuracy`.

  Epoch metrics are skipped for single-epoch data (fMRI).
* **GEC similarity**: on the support of the initial matrix only (the
  entries outside it are 0 for every subject). Reported with `r_to_sc`, the
  similarity of each GEC to the SC it started from, since a shared SC makes
  all subjects alike; split-half identifiability cancels this shared part.
* **Entropy production rate** of the fitted system:
  `Phi = tr(Q' D^-1 Q S^-1)` with `D = sigma^2 / 2 I` and `A S = -(D + Q)`,
  Q antisymmetric (Godrèche & Luck 2019). 0 for a reversible system;
  independent of sigma.
* **Downstream measures of Study 3** (`gectargets/downstream.py`), computed
  from the saved fits with fdt_eeg's own functions (verbatim copies in
  `gectargets/fdt_eeg/`), called as in fdt_eeg's
  `studies/4c_analytical_GEC_features`, with B = -jacobian (dx/dt = -B x)
  and the fit's sigma:
  * FDT violation of each node: `pipeline_analytical_fdt_integral(B, sigma
    * ones, normalizations=False)`, the integral violation with fdt_eeg's
    defaults (tmax 100 s, ts 0, Gaussian V0 of SD 0.05, not thermalised). 0
    for a symmetric B. For linear_hopf B is the full 2N system and the N
    observed (x) nodes are kept;
  * Onsager FDT violation of each node (`gectargets/onsager_fdt.py`, port of
    Deco's `Compute_FDT_Violation_Onsager.m`): with `S` the stationary
    covariance of the jacobian A (`A S + S A' = -sigma^2 I`),
    `chi = |2 S / sigma^2 + inv(A)|`, `chi2 = |inv(A)|` and, for each
    observed node j, `chij = mean_i chi_ij / mean_i chi2_ij` over the N x N
    observed block. 0 for a symmetric A (equilibrium). For linear_hopf it
    grows with the node frequencies (~f^2), irreversible by themselves;
  * IV-FDT of the lab's updated HCP pipeline (neuro_HCP, `gectargets/ivfdt.py`,
    checked against their `ivfdt_metrics.py` to machine precision): with
    Gamma = -A and Q = sigma^2 I, the stationary violation
    `I_inf = V - inv(Gamma) Q / 2` (the t -> infinity limit of I(t, s)
    from the stationary state, every pair of variables), variance-normalised
    `I_var = Delta^-1/2 I_inf Delta^-1/2` with Delta = diag(V), x block.
    Per node `I_tot(i) = sqrt(mean_j I_var(i,j)^2)`, per subject its RMS over
    nodes (their `I_tot^RMS`), and the order parameter
    `rho_brk = ||I_skew|| / (||I_skew|| + ||I_sym||)` (RMS over the
    off-diagonal of the antisymmetric / symmetric parts). The integral
    violation above is close to the diagonal of `I_inf` (not normalised):
    the two differ by the normalisation and the cross terms, and can move
    in opposite directions with the coupling strength;
  * which FDT measures are computed and shown is the config's
    `fdt_metrics` (`integral`, file key `fdt`; `onsager`, `fdt_onsager`;
    `ivfdt`, `fdt_ivfdt` and `rho_brk`);
  * EPR: `compute_entropy_production(B, compute_theoretical_covariance(B,
    sigma), sigma)`, equal to the Phi above; legacy and network only.
  Fits that are not stable (an eigenvalue of the jacobian with real part
  >= 0) get no measures.

## 5. Differences from fdt_eeg

* Subject fits start from the SC (or seeded random matrix). fdt_eeg started
  each subject from a cohort-level fit; there are no group fits here.
* Band-pass with scipy (same filter design as MNE's default IIR); the cached
  `_eegEpochs_<band>.h5` files of fdt_eeg are not used.
* tau is fitted on the preprocessed signals (after detrending,
  orthogonalisation and z-scoring); fdt_eeg used the filtered (and
  enveloped) epochs.
* FS is stored in the model orientation directly (no transposes).
* The returned FC_sim / FS_sim are those of the returned C (MATLAB returned
  those of the previous iteration when the loop ran to `max_iter`).
* The linear Hopf coupling is normalised as in neuronumba (`max(C) =
  maxC`, no diagonal), not as fdt_eeg's legacy MOU (`coupling_norm`).
* The linear Hopf branch keeps the full 2N covariance (in the MATLAB code
  `expm(tau A)` (2N x 2N) multiplied the N x N block, a dimension error).
* New: the `normalized` / `fc_fs_a` / `none` convergence rules, the
  weighted step (`step_norm`), the logged history, `split_half`.
* Not ported: `legacy_noabs` (use `legacy` with `"use_abs": false`), the
  leakage operator M (the fit loop can take it later: `M S M'`).
