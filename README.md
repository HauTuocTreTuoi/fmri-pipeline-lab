# fMRI Pipeline Lab

Explore how fMRI signals become ADHD classification features, then compare predictions across runs. Includes a seven-step walkthrough, a Windows–Colab comparison for two cohorts, and a local Python runner. For research and teaching only.

**[Download the app as a ZIP](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/archive/refs/heads/main.zip)** · [See automatic checks](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions) · [Read the research notes](METHODS.md) · [Hosted real-data validation](VALIDATION.md)


**[Real fMRI UMAP embedding comparison across AMD and Intel CPUs](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/tree/diagnostics/umap-embedding-visualization/docs/umap-comparison)** — measured density maps from 40 public ADHD-200 participants on four hosts, exact-input fingerprint checks, and a matched numerical-profile control.

## Run online from GitHub

**[Open the hosted Colab notebook](https://colab.research.google.com/github/HauTuocTreTuoi/fmri-pipeline-lab/blob/main/Run_fMRI_Lab.ipynb)** — choose a data source and run the setup and experiment cells. The public mode downloads data automatically; the historical modes accept the original ZIP in your private Colab runtime.

**[GitHub Actions — Run fMRI pipeline](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/workflows/run-pipeline.yml)** — run on a hosted Windows or Linux machine. To start your own run with an ordinary GitHub account:

1. Fork this repository. Open **Actions**, enable workflows in the fork if prompted, and select **Run fMRI pipeline**.
2. Select **Run workflow**. Choose public actual data or simulated data, the 40/NYU cohort option, platform, seed, neighbors, and validation settings.
3. Open the completed run. Its summary shows the actual cohort size and model accuracy. Download the aggregate summary artifact if needed.

Only aggregate reports are uploaded by GitHub Actions. Public inputs and individual outputs are held on the temporary runner and are excluded from the repository and artifact. The 40 public experiment uses balanced labels; the NYU public experiment uses the eligible labeled NYU release, with its actual count reported. Neither is a guaranteed match to the archived study.

The local and Colab command-line entry point also accepts the original study checkpoints. For example, after installing dependencies and placing the study ZIP beside the repo:
~~~bash
python -m lab.batch --source saved --cohort 40 --selection benchmark
python -m lab.batch --source saved --cohort 226 --selection benchmark --repeats 200
~~~

## First run

Extract the ZIP into a writable folder. For participant data, choose a private location outside shared or synced folders.

| I want to… | Open or run |
| --- | --- |
| Explore the study without installing anything | Open `index.html` in a browser. The archived charts and walkthrough work offline. |
| Run the analysis on Windows | Double-click `Start_Windows.cmd`. |
| Run the analysis on macOS or Linux | Open a terminal in the extracted folder and run `sh Start_macOS_Linux.command`. |

The launcher downloads [uv](https://docs.astral.sh/uv/), Python 3.12 if needed, and the scientific packages on first use. It keeps the environment under `.runtime`. Leave the terminal open. A browser tab opens at a local 127.0.0.1 address. If the browser stays closed, open the address printed in the terminal. Use Ctrl+C there to exit.

1. Open **Experiment**. For a quick check choose **40 subjects → Simulated**. This generates synthetic time series locally. It requires no scans.
2. Choose **Run pipeline**. The first UMAP fit can take longer while the numerical code compiles.
3. Open **Results**. Choose a model, repeat, participant and signal component. Use **Export ZIP** for the predictions, coefficients, run metadata and arrays.
4. Use **Reuse settings**, change one parameter, and run again. **Compare → Compare local runs** shows accuracy differences and prediction flips for matching inputs and splits.

To compare **different computers**, extract both results ZIPs and select each `report.json` under **Compare → Reports from different computers**. This also works in the offline preview. The app displays paired flip counts only when the input and fold fingerprints match.

## Which data do I need?

| Source | Included in the GitHub download? | What happens |
| --- | --- | --- |
| Windows and Colab study summaries | Yes | View aggregate results for 40 and 226 participants. No individual records are present. |
| Simulated signals | Generated on demand | Tests the workflow from 20 regional signals through classification. |
| Public ADHD-200 fMRIPrep derivatives | Automatically downloaded | Choose **Public ADHD-200 · fMRIPrep** in either cohort. Uses public resting CIFTI files, Schaefer cortical parcels, and group PCA. New experiment with different preprocessing and potentially different subjects. |
| 40 preprocessed scans | Upstream availability required | Select **Download 40 scans** and **Download & run**. Nilearn downloads the images, confounds and labels from its upstream source. In our cloud tests NITRC returned a browser challenge instead of the archive. Choose public derivatives or use your verified regional checkpoint if that persists. Allow several GB of disk space, internet access and time for CanICA. Review the [dataset information](https://nilearn.github.io/stable/modules/description/adhd.html) first. |
| Original regional signals and saved features | Separate study package | Both cohorts, including the 226-participant NYU cohort, are available to users with the earlier local study ZIP. |
| Paper embedding and coefficients | Separate study package | The 40-subject checkpoint options skip selected modeling stages. |

**If you already have the study package**, place `fMRI_Pipeline_Lab.zip` or `fMRI_Pipeline_Lab_Windows_Offline.zip` next to `Start_Windows.cmd`, or leave it in Downloads. Keep the original name. Click **Rescan** in **Experiment**. There is no need to extract the original ZIP. The app also checks for an extracted `fMRI_Pipeline_Lab` folder in the same locations or the parent folder. It accepts only named files that match the embedded SHA-256 checksums. A downloaded ZIP with a suffix such as `(1)` must be renamed.

The public repository excludes the individual study files and original solver sources. The public solver is an independent implementation. With matching original modules present, new study fits can use the local study solver. Each report states which path ran. The simulated and public derivative runs always use the independent solver. Results from the new code can differ from the archived study. See [methods and limitations](METHODS.md).

## Privacy and troubleshooting

- Keep `.study/`, `runs/`, any downloaded study archives, and exports private. The server listens on the local machine only. Exported files contain participant-level labels, predictions and derived features.
- **View only** means the browser opened the static preview. Use the launcher to compute. A new download does not contain previous local run history.
- For **Missing study file**, check the original filename, select **Rescan**, and check the count of recognized data files. The separate NYU checkpoint is required to compute on the original 226 participants; the public NYU mode does not require it.
- For a failed computation, check **Run log** or `runs/<run-id>/run.log`. The 40-scan download depends on upstream availability. Do not post run logs containing private information to a public issue.
- If setup is blocked, use Python 3.12 in a virtual environment. Install `python -m pip install -r requirements.txt` and launch `python app.py`. On macOS, XGBoost may require an OpenMP runtime such as `libomp`.
- Run `python -m unittest discover -s tests -v` for the numerical checks. See [the workflow](.github/workflows/check.yml) for the Chrome test and platform launch checks. The ordinary automated code and browser tests use generated inputs. The separate hosted-run workflow fetches actual public inputs when requested.

## Project map

- `index.html`, `lab.css`, `lab.js`, `archive.js` and `mark.svg` form the offline interface.
- `app.py` provides the local HTTP API and starts a new process for each run.
- `lab/config.py` checks inputs and imports matching study files. `lab/model.py` handles signal processing and fitting. `lab/evaluate.py` scores the models. `lab/run.py` writes reports and charts.
- `tests/` covers validation, modeling, the browser interface and export.
