# Numerical environment calibration

**Recommended reference profile: strict.** All 30 profile runs and the automated comparison passed in [GitHub Actions run 50992341810](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50992341810). [Comparison job](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50992341810/job/157429797384).

## What was held fixed

- Public 40-subject derivative cohort (20 ADHD / 20 controls) and public NYU cohort (187 eligible participants, not the historical 226-subject CanICA archive).
- Strictly prepared cortical parcels, independently downloaded on each runner; same atlas, data manifest, participant order, labels, model parameters, UMAP curve, random seed and validation folds.
- Linux x86-64, Python 3.12.16 and the pinned dependency versions in requirements.txt.
- Fresh process and fresh JIT cache for each profile; the paired compute time excludes data acquisition.
- Three independent hosts per cohort, 5 profiles per host. Public 40: AMD EPYC 7763, 9V74, 9V45. Public NYU: AMD EPYC 9V74 and Intel Xeon 6975P-C (two independent Intel hosts).
- All 22 fingerprint comparisons within each profile and dataset matched across the tested processors. The strict reference was previously validated on both Intel and AMD for both cohorts in [run 50990195992](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50990195992).

## Results (PDE model)

| Profile | Same as strict at all stages | 40 CV | 40 LOO | NYU CV | NYU LOO | 40 paired runtime | NYU paired runtime |
|---|---|---:|---:|---:|---:|---:|---:|
| Strict (reference) | Yes | 45.00% | 45.00% | 49.19% | 4.81% | 1.000× | 1.000× |
| NumPy AVX2 only | Yes | 45.00% | 45.00% | 49.19% | 4.81% | 1.004× | 1.002× |
| Numba fixed Haswell | No | 45.00% | 0.00% | 47.55% | 49.73% | 1.035× | 1.019× |
| NumPy AVX2 + Numba Haswell | No | 45.00% | 0.00% | 47.55% | 49.73% | 1.037× | 1.009× |
| OpenBLAS two threads | No | 55.00% | 55.00% | 49.19% | 50.80% | 0.998× | 0.992× |

CV: mean five-fold accuracy; LOO: leave-one-out. Runtime is the median ratio to strict measured on the same host; <1 is faster. Strict median compute time was 40.43 s and 47.63 s for the 40 and NYU cohorts respectively.

**Interpretation.** Allowing NumPy's shared AVX2-era dispatch while keeping the fixed UMAP curve reproduced every strict fingerprint but did not accelerate the calculation. Changing Numba's compilation target first changed UMAP graph weights (9 of 22 fingerprints ultimately differed). Switching BLAS from one to two threads first changed PCA (12/22 fingerprints differed for 40, 14/22 for NYU).

The two-thread profile was reproducible within the tested hardware and had stronger observed PDE scores on these two datasets. However, the experiment is not a test of external predictive performance: selecting the arithmetic environment by these accuracy scores would tune on the evaluation data, and group features may use all subjects. The public cohorts can overlap. This profile is an exploratory alternative for locked, independent validation, not a replacement of the reference or evidence of higher accuracy on new patients. In particular, many PDE coefficient pairs remain zero (strict: 35/40 and 169/187; BLAS two threads: 36/40 and 171/187). The low LOO scores warrant a model-level investigation.

## Recommended settings

Use the strict launcher before importing NumPy, SciPy, Numba or UMAP. It enforces:
- OPENBLAS_CORETYPE=HASWELL
- NUMBA_CPU_NAME=generic
- OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMBA_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1, BLIS_NUM_THREADS=1
- PYTHONHASHSEED=0
- NPY_DISABLE_CPU_FEATURES set to the complete optional dispatch list of the installed pinned NumPy wheel (not its baseline features).
- Fixed UMAP curve parameters for the default min_dist=0.1 and spread=1.0: a=1.5769434601962196, b=0.8950608779914887.

For the reference public experiment on a compatible Linux x86-64 CPU, after installing requirements.txt:

~~~bash
python -m lab.deterministic_audit --cohort 40 --strict-only
python -m lab.deterministic_audit --cohort 226 --strict-only
~~~

To rerun all five profiles on one host:

~~~bash
AUDIT_REPLICA=1 python -m lab.numerical_tuning --cohort 40
AUDIT_REPLICA=1 python -m lab.numerical_tuning --cohort 226
~~~

The script rejects unverified CPU targets and thread/dispatch settings. Keep private working directories local; only aggregate JSON fingerprints and metrics are intended for sharing. Results apply to this pinned Linux x86-64 public pipeline; identical results on Windows, ARM, different library versions or the private CanICA archive have not been established by this calibration. The main app is unchanged.
