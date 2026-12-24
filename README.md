# fMRI Pipeline Lab

Can two coefficients learned from a resting-state brain scan distinguish participants with ADHD from controls? We repeated the original 40-person analysis, tested the approach in 226 NYU participants and investigated why identical inputs sometimes gave different predictions.

**[Start the research walkthrough](docs/research/README.md)** · [Seven-page figure guide](docs/research/reading/Research_companion.pdf) · [Results and ROC curves](docs/research/RESULTS.md) · [Run the pipeline](RUNNING.md)

## The two findings to start with

**The starting point mattered.** The original classifier reproduced 30/40 correct predictions with the saved features. Relearning the UMAP embedding from the original signals gave 21/40. In the larger NYU sample, the two PDE coefficients gave 51.94% accuracy and a mean ROC AUC of 0.491.

**Feature selection changed the conclusion.** Choosing correlations using all 226 diagnoses allowed test labels to influence the model. Repeating selection within the training folds lowered accuracy from 72.20% to 53.87% and AUC from 0.804 to 0.545. Both metrics fell in all 200 matched partitions.

| Archived NYU 226 · same 200 five-fold partitions | Accuracy | Mean ROC AUC |
| --- | ---: | ---: |
| All 210 correlation entries | 57.12% | 0.555 |
| Correlations selected within training folds | 53.87% | 0.545 |
| Two partial differential equation (PDE) coefficients | 51.94% | 0.491 |

The majority-class baseline is 54.42% accuracy. Chance ranking corresponds to an AUC of 0.5. Shared group preprocessing still used the full cohort. These are exploratory research results.

## Same frames, different UMAP coordinates

![Two aligned UMAP density maps for AMD and Intel with their absolute difference. Both axes are unitless learned coordinates.](docs/research/figures/aligned.png)

Both systems processed the **same 6,683 frames from 40 public participants**. The left and middle maps have been aligned to the same reference without rescaling. Darker cells on the right show larger differences in displayed frame counts. The overall shapes remain similar. This separate public experiment measured the geometry of the embedding.

[View the native maps, aligned maps and numerical controls](docs/research/README.md#the-umap-comparison) · [Inspect all four hosts](docs/research/RESULTS.md#umap) · [Open the source run](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51417199702)

## Presentation and report

| For the meeting | What to open |
| --- | --- |
| Follow the experiment from the first scan to the conclusions | [fMRI Pipeline Reproducibility (6 slides)](docs/research/reading/ADHD_fMRI_Two_Archives.pdf) · [PowerPoint with notes](docs/research/reading/ADHD_fMRI_Two_Archives.pptx) · [Original 21-slide deck](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/36bd50cca72bb976336f486484417414efee7ab1/docs/research/reading/ADHD_fMRI_Two_Archives.pptx) |
| Read the detailed research companion and experiment walkthrough | [Illustrated companion](docs/research/reading/Research_companion.pdf) · [Six-slide walkthrough](docs/research/README.md) |
| Check the methods, tables and hardware trials | [Original research report](docs/research/reading/NYU_fMRI_Reproducibility_Report.pdf) · [Results by experiment](docs/research/RESULTS.md) |
| Check the calculations | [Aggregate records](docs/research/data/) · [Analysis and plotting scripts](docs/research/code/README.md) · [Methods](METHODS.md) |

## Run the app

[Download ZIP](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/archive/refs/heads/main.zip) · [Open in Colab](https://colab.research.google.com/github/HauTuocTreTuoi/fmri-pipeline-lab/blob/main/Run_fMRI_Lab.ipynb) · [GitHub Actions](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/workflows/run-pipeline.yml) · [Setup and troubleshooting](RUNNING.md)

- **View offline.** Extract the ZIP and open `index.html` to explore the archived comparison. The new research figures are in `docs/research/`.
- **Compute locally.** Launch `Start_Windows.cmd` on Windows or run `sh Start_macOS_Linux.command` on macOS or Linux. Choose public data for an automatic download.
- **Run online.** Use Colab or fork the repo and select **Actions → Run fMRI pipeline → Run workflow**. The [hosted validation](VALIDATION.md) used 40 balanced participants or 187 eligible NYU participants. Public preprocessing differs from the archived 40 and 226.

The public repository contains aggregate evidence. Historical replay requires a separate authorized study package. Keep study files, local run outputs and participant data private. For research and teaching only.

[Original article by Bica et al. (2025)](https://doi.org/10.1186/s40708-025-00283-w) · [Data and methods](METHODS.md) · [Software checks](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/workflows/check.yml)
