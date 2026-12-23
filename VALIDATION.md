# Hosted real-data validation

**2026-12-21** · [Return to the research walkthrough](docs/research/README.md) · [Real-data validation jobs](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50862311379) · [Main-branch software checks](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50862861252)

These jobs download actual public ADHD-200 fMRIPrep derivatives from INDI, align cortical vertices with the checksum-verified fsaverage5 Schaefer atlas, and run the independent pipeline through classification. There are no simulated participants in these jobs. They do not require a local dataset, a study ZIP, or an access token for the data source.

Settings: one stratified five-fold evaluation, selection inside each training fold, UMAP random state 42, 31 neighbors, minimum distance 0.1, filtering cutoff 0.1136, two PDE terms, RBF SVM C=2.5, one numerical thread.

| Cohort | Platform | Actual n | Connectivity | Training-fold selected | PDE | PDE LOO | Compute time | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Balanced 40 | Windows | 40 | 52.50% | 37.50% | 52.50% | 52.50% | 131.4 s | Passed |
| Balanced 40 | Linux | 40 | 52.50% | 37.50% | 60.00% | 60.00% | 3,579.4 s | Passed |
| NYU | Windows | 187 | 55.56% | 59.32% | 49.74% | 50.27% | 163.1 s | Passed |
| NYU | Linux | 187 | 55.56% | 59.32% | 49.72% | 49.73% | 139.2 s | Passed |

The **226 NYU option** is the historical reference size. The hosted mode used 187 eligible public NYU participants (96 ADHD, 91 controls; 32,912 frames). The **40 option** used 20 ADHD and 20 controls (6,683 frames), including 19 of the original Nilearn subject IDs.

## Reproducibility

- Balanced 40. Full and training-fold selected connectivity had the same accuracies on both platforms. Five-fold PDE accuracy was 24/40 on Linux and 21/40 on Windows, a 7.50 percentage point difference. The [Linux job summary](docs/research/data/public40-linux.json) completes the original four-job table.
- NYU: manifests match; evaluation split fingerprints match; processed-input digests differ. Linux minus Windows five-fold accuracy: all 0.00 pp; selected 0.00 pp; PDE -0.03 pp.

The two environments use pinned scientific package versions but have different operating systems, Python patch versions and numerical library builds. The data manifest fingerprint identifies the selected public objects and the split fingerprint identifies the held-out fold indices. The processed-input digest is calculated after the shared PCA preprocessing. A different digest shows a numerical difference before UMAP; it does not establish its magnitude or prove that CPU hardware alone is responsible. UMAP and surface fitting can amplify numerical changes. Results are not expected to be bitwise identical across all platforms.

## Scope and limitations

- The GitHub workflow tests the independently implemented public pipeline. It does not recreate the original CanICA-based checkpoints, and these scores are not directly comparable with historical Windows and Colab benchmarks in [METHODS.md](METHODS.md).
- The legacy Nilearn NITRC archive endpoint returned an anti-bot HTML page to the hosted runners. Public fMRIPrep derivatives are an alternate real data source.
- Historical exact-cohort runs require an authorized original study ZIP. The desktop execution connection was unavailable during this hosted test, so the original 40- and 226-subject checkpoints were not rerun here. The hosted Colab notebook supports private upload of those checkpoints; the notebook's code cells passed compilation, but a live Colab run was not verified.
- Group PCA and UMAP use all participants. Training-fold selection avoids using held-out labels for the selector, but this is not a fully inductive or clinical evaluation.
- All public job artifacts contain aggregate summaries only. The private per-participant files remain on the temporary runner.

The linked software check passed its test job and all three launcher jobs on Windows, Linux and macOS. See the [numerical controls](docs/research/RESULTS.md#numerical-controls) for the separate fixed-partition experiments.
