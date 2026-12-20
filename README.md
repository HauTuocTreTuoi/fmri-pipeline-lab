# fMRI Pipeline Lab

Explore how fMRI signals become ADHD classification features, then compare predictions across runs. Includes a seven-step walkthrough, a Windows–Colab comparison for two cohorts, and a local Python runner. For research and teaching only.

**[Download the app as a ZIP](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/archive/refs/heads/main.zip)** · [See automatic checks](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions) · [Read the research notes](METHODS.md)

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
| 40 preprocessed scans | Available from the app | Select **Download 40 scans** and **Download & run**. Nilearn downloads the images, confounds and labels from its upstream source. Allow several GB of disk space, internet access and time for CanICA. Review the [dataset information](https://nilearn.github.io/stable/modules/description/adhd.html) first. |
| Original regional signals and saved features | Separate study package | Both cohorts, including the 226-participant NYU cohort, are available to users with the earlier local study ZIP. |
| Paper embedding and coefficients | Separate study package | The 40-subject checkpoint options skip selected modeling stages. |

**If you already have the study package**, place `fMRI_Pipeline_Lab.zip` or `fMRI_Pipeline_Lab_Windows_Offline.zip` next to `Start_Windows.cmd`, or leave it in Downloads. Keep the original name. Click **Rescan** in **Experiment**. There is no need to extract the original ZIP. The app also checks for an extracted `fMRI_Pipeline_Lab` folder in the same locations or the parent folder. It accepts only named files that match the embedded SHA-256 checksums. A downloaded ZIP with a suffix such as `(1)` must be renamed.

The public repository excludes the individual study files and original solver sources. The public solver is an independent implementation. With matching original modules present, new study fits can use the local study solver. Each report states which path ran. The simulated run always uses the independent solver. Results from the new code can differ from the archived study. See [methods and limitations](METHODS.md).

## Privacy and troubleshooting

- Keep `.study/`, `runs/`, any downloaded study archives, and exports private. The server listens on the local machine only. Exported files contain participant-level labels, predictions and derived features.
- **View only** means the browser opened the static preview. Use the launcher to compute. A new download does not contain previous local run history.
- For **Missing study file**, check the original filename, select **Rescan**, and check the count of recognized data files. The separate NYU checkpoint is required to compute on those 226 participants.
- For a failed computation, check **Run log** or `runs/<run-id>/run.log`. The 40-scan download depends on upstream availability. Do not post run logs containing private information to a public issue.
- If setup is blocked, use Python 3.12 in a virtual environment. Install `python -m pip install -r requirements.txt` and launch `python app.py`. On macOS, XGBoost may require an OpenMP runtime such as `libomp`.
- Run `python -m unittest discover -s tests -v` for the numerical checks. See [the workflow](.github/workflows/check.yml) for the Chrome test and platform launch checks. The automated tests use generated inputs and do not fetch participant data.

## Project map

- `index.html`, `lab.css`, `lab.js`, `archive.js` and `mark.svg` form the offline interface.
- `app.py` provides the local HTTP API and starts a new process for each run.
- `lab/config.py` checks inputs and imports matching study files. `lab/model.py` handles signal processing and fitting. `lab/evaluate.py` scores the models. `lab/run.py` writes reports and charts.
- `tests/` covers validation, modeling, the browser interface and export.
