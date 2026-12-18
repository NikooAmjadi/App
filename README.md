# Emotion Detection Thesis App

## Run locally

From the App folder, use a Python installation with Tkinter. The Windows Python installer includes Tcl/Tk by default.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Select **Identify and prepare datasets** from the main menu. The dataset screen shows the input and output paths, preparation progress, and errors. To run preparation from a terminal, use `python app.py --prepare`.

The app checks each expected HDF5 output before building. It reuses existing files that open and contain the expected dataset schema. If an existing file is reported invalid, move it out of `data` and retry. A failed build leaves the other datasets available, and a retry picks up the missing output.

## Dataset layout

| Dataset | Input under `datasets` | Output under `data` |
|---|---|---|
| Emognition | `emognition/` with numbered participant folders and the original JSON files | `emognition.h5` |
| DEAP | `deap/data_preprocessed_python/s01.dat` through `s32.dat`, plus `deap/deap_labels_from_metadata.csv` | `deap.h5` |
| CASE | `case/metadata/` and `case/data/raw/` from the CASE release | `case.h5` |

The Emognition and CASE builders come from the thesis source and retain their HDF5 schemas. DEAP uses the local thesis audit's CSV derived from `Metadata/participant_ratings.xls`. The DAT files use Python pickle, so use only trusted dataset files.

The DEAP file stores one group per participant under `/participants`. Each group contains `signals` in experiment × channel × sample order, `ratings` from the audited metadata, `embedded_ratings` from the DAT, and `presentation_trials` to map experiment order to presentation order. The root includes channel and rating names, experiment IDs, the 128 Hz sampling rate, and the 384-sample baseline length. The builder retains the baseline and all 40 channels for downstream analysis. [DEAP dataset paper](https://eecs.qmul.ac.uk/mmv/datasets/deap/doc/tac_special_issue_2011.pdf)

## Explore signals

Select **Explore dataset signals** on the main menu. Choose a dataset, participant, trial or video, phase, and channel. The chart toolbar supports zooming, panning, and saving an image. The **Statistics** tab describes the current view. The **Labels & ratings** tab shows the selected trial's metadata, including available video emotion or condition labels.

Enter the window length and overlap in seconds, then select **Create windows**. Use the arrows beside the window number or enter a number and press Enter. Windows use the recorded timestamps, start every `length − overlap` seconds, and include samples from the start up to the end of the window. Only complete windows are generated. **Full signal** returns to the selected phase.

## Build feature CSVs

Select **Build feature CSVs** on the main menu. Choose a window of 15, 30, 45, or 60 seconds and an overlap of 12.5%, 25%, or 50%, then click **Build feature CSVs**. Each dataset gets a windowed CSV and a companion `_aggregated.csv` in `data`. For example, 15 seconds with 12.5% overlap produces `case_features_w15_o1p875.csv` and `case_features_w15_o1p875_aggregated.csv`, where `1p875` is the overlap in seconds. The app derives a missing aggregate from the corresponding existing windowed CSV.

The aggregate has one row per subject, video order, and emotion. It preserves the trial ratings and records the number of windows. Each feature has a mean (`__mean`) and a population standard deviation (`__std`, with `ddof=0)), as in the thesis model pipeline. The export includes all extracted trials so model-specific condition filters can be applied later.

The thesis extractors compute handcrafted and visibility-graph features using the prepared HDF5 files in `data`. DEAP reads the audited ratings stored in `deap.h5`. The app publishes the CSVs and uses the extractors' JSON manifests only during the build.

## Create VG caches

Select **Create VG caches** on the main menu, choose the window length and overlap, then click **Create VG caches**. Use the same settings as feature extraction to match the window identifiers. Each dataset produces a file such as `data/case_vg_w60_o30.h5` with binary HVG and NVG edges for each signal. The app checks and reuses matching caches.

The cache uses the prepared signal HDF5 files and the thesis preprocessing and 4 Hz graph resampling. It stores one unweighted HVG and NVG per channel (EDA, PPG/BVP, and SKT/TEMP) for each usable window. Each row in `windows` identifies a window by subject, trial, emotion, video order, and window index. The corresponding `<channel>/nodes` row contains the normalized signal values in time order. Node times are the window start plus the zero-based node index divided by 4 Hz. In each `<channel>/<family>` group, slice `edge_index` between consecutive `edge_offsets` for that row to get its undirected node pairs.

Select **View cached graphs** on the main menu. Choose a dataset, cached window setting, participant, trial, window, signal, and graph type. **Signal & edges** connects graph nodes at their recorded time and normalized amplitude. **Adjacency matrix** shows the same edges by node index. The viewer reads the cache directly.

## Prepare and view weighted visibility graphs

Select **Create Weighted VG caches** after preparing the binary caches for the same window and overlap. This creates separate files such as `data/case_wvg_ccf_plus_one_v2_w60_o30.h5` containing unfiltered WHVG and WNVG graphs. Open **View weighted graphs** to inspect saved graphs and apply display thresholds.

Each weighted graph contains signal samples in the PPG/BVP, EDA, and SKT/TEMP layers, connected across layers by Cross-HV. All within-layer edges have weight 1. Each Cross-HV edge has weight `1 + abs(CCF)`, where CCF is evaluated at that edge's lag using Eq. (1) of Mitsis et al. (2020). The calculation divides the sum of overlapping sample products by the overlap count and both full-window standard deviations. A constant channel gives a cross-edge weight of 1, and short overlaps can produce weights above 2.

Use **Layers & edges** to inspect the topology or **Weighted adjacency matrix** to inspect weights. The app builds the selected graph in memory from the cache.

Set a finite nonnegative cross-layer threshold, then select **Apply**. Cross-HV edges below the threshold appear red in both views. Check **Remove below threshold** to omit those edges from the displayed graph. The threshold starts at zero.

## Analyze signal lag

Select **Analyze signal lag**, then choose the dataset, participant, trial, window, and signal pair. The app reads the selected trial from its prepared HDF5 and shows the pair's signals above a single CCF chart with up to three ranked candidates. Results are calculated on demand in memory.

Lag analysis compares **IBI → EDA**, **IBI → SKT**, and **EDA → SKT**. It derives IBI in seconds from consecutive detected PPG beats, assigns each interval to the midpoint of its two beats, and linearly interpolates onto the 4 Hz grid within beat coverage. CASE uses linear padding during resampling for lag analysis. The viewer centers and peak-scales each displayed trace into the −1 to +1 range.

The viewer uses 60-second stimulus windows, 30-second overlap, and a ±20-second lag search. It applies quadratic detrending and autoregressive prewhitening before computing the CCF. A positive lag means the second signal follows the first. The three candidates prioritize separate local maxima and rank by signed correlation `r`. If fewer than three maxima are available, other lag points can fill the list, with at least two samples between candidates. The accepted peak appears red and other candidates appear blue. An accepted negative peak outside the signed top three appears as an additional red diamond.

## Prepare lag data and view statistics

Open **Prepare lag data** in the main menu and click **Prepare lag files** to calculate results from the three prepared HDF5 datasets. The app saves the observations in `data/lag_results.csv` and `data/lag_results.xlsx`. Open **View lag statistics** to review the saved CSV.

Filter the statistics by dataset, stimulus label, or neutral classification. The status table reports window counts and percentages for each signal pair. The pooled column counts every window–pair result, so one window can contribute to multiple statuses. Mean signed lags use only valid results. Each pair shows which signal leads, and a combined order is shown when the mean directions establish a unique order.

The saved files contain one row per complete window and signal pair from trials that pass preprocessing. `lag_sec` is filled for accepted lags, `candidate_lag_sec` records the strongest absolute-correlation peak when available, and `p_value` contains the adjusted p-value shown in the lag view.

## Compare lag p-values

Select **Compare lag p-values** and scan one dataset or all three. The scan uses the same preprocessing and signal pairs as the lag viewer. For every usable 60-second window and signal pair, it ranks lag points in ±20 seconds by absolute correlation and keeps the top five. Neighboring lag points can both qualify. The cumulative chart shows the share of candidates at or below each p-value. Filter by signal pair or rank, and enter a threshold to see the count at or below it for each dataset. The scan runs in the background and keeps results in memory.

Raw p-values use the two-sided Pearson test after detrending and prewhitening. The adjusted view applies Bonferroni across the tested lag points and signal pairs within each window. Treat these distributions as exploratory when choosing a cutoff. Overlap and residual autocorrelation can affect inference across windows. [SciPy Pearson correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html) · [NIST Bonferroni method](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)

## View models and search grids

Select **View models and search grids** to browse the default grid-search parameters and combinations for each model. The viewer opens with the **Full** grid. Check **Show Quick grid** to see the smaller grid.

## Run a model

Select **Run model** and choose a feature dataset, model, input mode, representation, task, and target. The **Full** grid is the default. Check **Quick grid** for the smaller search. To override selected parameters for this run, enter a JSON object such as `{"C": [0.5, 1], "gamma": "scale"}`. Each list is searched and each scalar fixes a parameter to one value. Use nested lists for tuple-valued options, such as `{"hidden_layer_sizes": [[128], [256, 128]]}`.

The app runs the thesis pipeline on CPU with leave-one-subject-out evaluation and grouped inner grid search. Set **Outer folds** to 0 for all subjects. For aggregated models, the pipeline computes trial means and population standard deviations from the selected windowed CSV. For GCN and GAT, select **Binary** or **Weighted** under **Graph cache** and choose a windowed HVG or NVG representation. Binary runs use the three cached signal layers with unit-weight edges, and weighted runs use the saved multilayer graph. Weighted edge thresholds start at zero.

Set **CPU threads** before starting each evaluation. The default is four, capped at the logical CPU count. The setting controls PyTorch CPU threads and supported estimators' parallel jobs. Grid candidates and folds run sequentially.

Choose **all** to evaluate every representation supported by the selected model as a separate candidate on the same folds. This evaluates five representations for tabular models and both HVG and NVG for GCN and GAT. In `summary.csv`, `weighted_graph` is True for weighted GNNs, False for binary GNNs, and blank for tabular models.

Open **Analysis options** to set bootstrap repeats, the random seed, and inner CV folds, or enable SHAP, permutation importance, correlations, label distribution, and paired tests. An empty bootstrap field uses the run default. Zero turns bootstrap off. SHAP and feature permutation importance apply to tabular models, and paired tests compare the candidates in an **all** run.

The live log reports progress and the results folder. **Stop run** ends the active evaluation and keeps any files already written. Runs write the summary, held-out subject results, trial predictions, inner search scores, and configuration under `model_results`.

Open **View run statistics** under **Statistics View** to compare saved summaries from the App's `model_results` folder. Filter by dataset, window and overlap, target, task, input mode, model, representation, graph type, and run status. The comparison ranks results within matching evaluation settings. Select a row to see its metrics, saved confidence intervals, fit times, and held-out subject scores. The chart ranks the top ten candidates across all active filters for the selected metric, with separate panels for different primary metrics when necessary.

Choose **Resume unfinished run** from the main menu or the run screen. Select a folder to review its saved grid searches and evaluations, then click **Resume selected run**. The runner restores the original settings and validates the input hashes before reusing checkpoints. A partially completed search may repeat. Completed folders receive a `[C]` prefix and disappear from the list.

## Project structure

- `app.py` starts the desktop or command-line workflow.
- `thesis_app/gui.py` owns the menu, dataset screen, and background worker.
- `thesis_app/signal_viewer.py` owns the signal chart, controls, and detail tabs.
- `thesis_app/signals.py` reads the three HDF5 schemas and computes window boundaries.
- `thesis_app/preparation.py` registers dataset builders and handles reuse, progress, and publication.
- `thesis_app/builders/` contains the three independent dataset converters.
- `thesis_app/features.py` checks and publishes feature CSVs with the copied thesis scripts in `thesis_app/extractors/`.
- `thesis_app/feature_aggregation.py` exports per-trial statistics from the windowed features.
- `thesis_app/vg_cache.py` builds and validates the visibility graph HDF5 caches.
- `thesis_app/graph_viewer.py` displays individual cached visibility graphs.
- `thesis_app/weighted_graph.py` combines the cached layers into a single weighted graph.
- `thesis_app/lag.py` and `thesis_app/lag_viewer.py` calculate and plot signal lag on demand.
- `thesis_app/model_run.py` configures the copied training pipeline in `thesis_ml/`.

Future thesis phases can add a menu action and call their own workflow modules independently of Tkinter.
