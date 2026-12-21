# Autonomous Driving Capstone: vehicle detection and autopilot safety

A two-tab Streamlit app built from two projects:

- **Tab 1, Vehicle Detection (Part 1).** A CPU-trained Keras model finds vehicles in road images, names their type and draws a box around each one. Three approaches are trained on the same split and compared; only the best one is served.
- **Tab 2, Autopilot Safety Dashboard (Part 2).** A static Plotly dashboard on Tesla fatal events, centred on one comparison: fatal events with Autopilot (verified or claimed) versus events without.

Live app: _add the Streamlit Community Cloud link here after deployment_

## Data

| Part | File | What it is |
|---|---|---|
| 1 | `Images.zip`, `labels.csv` | 5,626 road-camera images and 17,967 boxes in 11 vehicle classes (67% are `car`; `motorcycle` has 95 boxes) |
| 2 | `Tesla - Deaths.csv` | 294 fatal events involving a Tesla, 2013 to January 2023 |

The images are not in the repo (`.gitignore`). Names of the people in the Tesla file are dropped during cleaning and never shown.

## Approach (Part 1)

| | Approach 1 | Approach 2 | Approach 3 |
|---|---|---|---|
| Model | custom CNN, two heads | MobileNetV2 backbone, two heads | KerasHub RetinaNet (ResNet-50 FPN, COCO) |
| Output | class + box of the largest vehicle | class + box of the largest vehicle | every vehicle: class, box, confidence |
| Imbalance | class weights | class weights | focal loss |
| Notebook | `02_custom_cnn` | `03_transfer_learning` | `04_retinanet` |

**Current status.** Approaches 1 and 2 are trained and compared; **Approach 2 (MobileNetV2) is deployed** (accuracy 0.65, macro F1 0.37). Both predict one box per image (the largest vehicle), so crowded scenes are only partly covered. Approach 3 (RetinaNet), which finds every vehicle, was not trained on the laptop; run `colab/train_retinanet_colab.ipynb` on a free Colab GPU to train it, compare it and host the model on the Hugging Face Hub (set `HF_REPO` in `app.py`).

Results (accuracy, macro F1, IoU, mAP, CPU time, file size) are written by `05_evaluation.ipynb` to `outputs/model_comparison.csv`, and the written deployment decision to `outputs/model_decision.md`. Tab 1 shows the same table.

## Findings (Part 2)

The central comparison and its written finding are at the top of Tab 2 and in `07_tesla_eda.ipynb`. **Limit:** the data lists fatal events only, with no miles driven and no non-fatal crashes, so it compares fatal events, not crash rates.

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-notebooks.txt   # notebooks + app (requirements.txt alone is enough for just the app)
```

Run the notebooks in `notebooks/` in order, top to bottom, in VS Code or Jupyter with the `.venv` kernel:

| # | Notebook | Does |
|---|---|---|
| 01 | `01_data_preparation` | workspace, unzip, clean and validate labels, EDA, split, `tf.data` pipeline |
| 02 | `02_custom_cnn` | Approach 1 |
| 03 | `03_transfer_learning` | Approach 2 |
| 04 | `04_retinanet` | Approach 3 (the slowest on CPU) |
| 05 | `05_evaluation` | test-set scores, comparison table, model choice, `models/best_model.keras` |
| 06 | `06_inference` | `predict_image()`, sample predictions, `sample_images/` |
| 07 | `07_tesla_eda` | Part 2 cleaning, EDA, central comparison, `data/tesla_deaths_clean.csv` |

Then start the app:

```bash
streamlit run app.py                # http://localhost:8501
```

Tab 2 only needs `data/tesla_deaths_clean.csv` (run notebook 07). Tab 1 needs the output of notebooks 01 to 06.

## Repo layout

```
app.py                 Streamlit app (Tab 1 detection, Tab 2 dashboard)
requirements.txt       app / Streamlit Cloud dependencies
requirements-notebooks.txt  adds what the notebooks need
notebooks/             01 to 07 (+ common.py: paths and the shared tf.data pipeline)
models/best_model.keras  the deployed detector (or its Hugging Face Hub link)
data/tesla_deaths_clean.csv  the only data file the app reads
outputs/               class_names.json, model_comparison.csv, training_summary.csv, best_model.json, figures/
sample_images/         demo images for Tab 1
```

## Deploy

Push to a public GitHub repo, then on Streamlit Community Cloud pick the repo, branch `main`, file `app.py`, Python 3.11. `requirements.txt` is already cloud-safe (headless OpenCV, CPU TensorFlow). A model file over 100 MB cannot go to GitHub: upload it to the Hugging Face Hub and set `HF_REPO` in `app.py`.
