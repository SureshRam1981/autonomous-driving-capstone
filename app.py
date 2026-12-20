"""Autonomous Driving AI - Streamlit app.

Tab 1: vehicle detection (Part 1).   Tab 2: Tesla autopilot safety dashboard (Part 2).
Run:  streamlit run app.py
Tab 2 never imports TensorFlow; Tab 1 loads the model lazily, once.
"""
import colorsys
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
HF_REPO = ""   # optional: "<user>/<repo>" on the Hugging Face Hub, used only if models/best_model.keras is missing (model over 100 MB)

st.set_page_config(page_title="Autonomous Driving AI", layout="wide")


def show(fig, takeaway=None):
    """Static chart (no toolbar, hover kept) with a one-line takeaway under it."""
    st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
    if takeaway:
        st.markdown(f"*{takeaway}*")


# =============================================================== Part 1: prediction function (notebook 06, Subtask 28)
def class_colors(class_names):
    """One fixed RGB colour per class."""
    n = len(class_names)
    return {name: tuple(int(c * 255) for c in colorsys.hsv_to_rgb(i / n, 0.85, 0.95)) for i, name in enumerate(class_names)}


def load_rgb(image):
    """Image path, file bytes or an RGB array -> RGB uint8 array (grayscale and PNG alpha are handled)."""
    if isinstance(image, np.ndarray):
        return image
    if isinstance(image, (bytes, bytearray)):
        bgr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)   # nothing is written to disk
    else:
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("This file could not be read as an image. Please use a JPG or PNG road photo.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)                                  # 1. read + BGR -> RGB


def predict_image(model, image, class_names, kind, size, threshold=0.5):
    """Detect vehicles in one image.

    model: loaded Keras model; kind: "single" (class + one box: Approaches 1 and 2) or
    "detector" (RetinaNet: every vehicle); size: model input size (224 or 384).
    Returns (annotated RGB image, list of detections as dicts with class, confidence, box in original pixels).
    """
    rgb = load_rgb(image)
    h, w = rgb.shape[:2]
    x = cv2.resize(rgb, (size, size))[None].astype("float32")                    # 2. resize (raw 0-255 pixels)
    out = model.predict(x, verbose=0)                                             # 3. predict
    detections = []
    if kind == "detector":
        n = int(out["num_detections"][0])
        for box, conf, label in zip(out["boxes"][0][:n], out["confidence"][0][:n], out["labels"][0][:n]):
            if conf >= threshold and label >= 0:                                  # 5. confidence threshold
                x1, y1, x2, y2 = box * np.array([w / size, h / size, w / size, h / size])   # 4. back to original pixels
                detections.append((int(label), float(conf), (x1, y1, x2, y2)))
    else:
        if isinstance(out, (list, tuple)):
            out = dict(zip(["class", "box"], out))
        probs, box = out["class"][0], out["box"][0]
        label = int(np.argmax(probs))
        if probs[label] >= threshold:
            x1, y1, x2, y2 = box * np.array([w, h, w, h])
            detections.append((label, float(probs[label]), (x1, y1, x2, y2)))

    colors = class_colors(class_names)
    annotated = rgb.copy()
    scale = max(h, w) / 720
    result = []
    for label, conf, (x1, y1, x2, y2) in detections:
        x1, x2 = np.clip([x1, x2], 0, w - 1); y1, y2 = np.clip([y1, y2], 0, h - 1)
        name = class_names[label]
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), colors[name], max(2, int(2 * scale)))
        cv2.putText(annotated, f"{name} {conf:.2f}", (int(x1), max(int(y1) - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * max(scale, 0.8), colors[name], max(1, int(scale)))     # 6. draw box + label, one colour per class
        result.append({"class": name, "confidence": round(conf, 3), "box": [int(x1), int(y1), int(x2), int(y2)]})
    return annotated, result

# =============================================================== Tab 1: vehicle detection
@st.cache_resource                       # load the model once, not on every click
def load_model():
    import keras
    import keras_hub  # noqa: F401  (registers RetinaNet classes; harmless for the other models)
    path = ROOT / "models" / "best_model.keras"
    if not path.exists() and HF_REPO:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(HF_REPO, "best_model.keras"))
    if not path.exists():
        return None
    return keras.saving.load_model(path)


def render_tab1():
    cfg_path = ROOT / "outputs" / "best_model.json"
    names_path = ROOT / "outputs" / "class_names.json"
    if not (cfg_path.exists() and names_path.exists()):
        st.warning("The detector is not ready yet: run notebooks 01 to 06 first (they create the model and class list).")
        return
    cfg = json.loads(cfg_path.read_text())
    class_names = json.loads(names_path.read_text())

    st.subheader("Detect vehicles in a road image")
    c1, c2 = st.columns([1, 2])
    with c1:
        source = st.radio("Image source", ["Sample image", "Upload your own"], horizontal=True)
        image, label, detections = None, "", None
        if source == "Sample image":
            samples = sorted((ROOT / "sample_images").glob("*.jpg"))
            if samples:
                choice = st.selectbox("Sample", [p.name for p in samples])
                image, label = (ROOT / "sample_images" / choice).read_bytes(), choice
            else:
                st.info("No sample images found in sample_images/.")
        else:
            up = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])
            if up is not None:
                image, label = up.getvalue(), up.name           # read from bytes: nothing is written to disk
        confidence = st.slider("Confidence threshold", 0.1, 0.9, 0.5)
        st.caption(f"Model: {cfg['model']}")

    with c2:
        if image is None:
            st.info("Pick a sample image or upload your own to see the detected vehicles.")
        else:
            try:
                model = load_model()
                if model is None:
                    st.error("Model file models/best_model.keras was not found.")
                else:
                    import time
                    t0 = time.perf_counter()
                    annotated, detections = predict_image(model, image, class_names, cfg["kind"], cfg["input_size"], confidence)
                    ms = (time.perf_counter() - t0) * 1000
                    st.image(annotated, caption=f"{label}: {len(detections)} vehicle(s) found in {ms:.0f} ms", width="stretch")
            except ValueError as e:
                st.error(str(e))
                detections = None
            except Exception:
                st.error("Something went wrong while running the detector. Please try another image.")
                detections = None

    if image is not None and detections is not None:
        if not detections:
            st.info("No vehicle found at this confidence. Try lowering the threshold.")
        else:
            table = pd.DataFrame(detections)[["class", "confidence", "box"]]
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Detected vehicles**")
                st.dataframe(table, hide_index=True, width="stretch")
            with t2:
                st.markdown("**Count per class**")
                st.dataframe(table["class"].value_counts().rename_axis("class").reset_index(name="count"), hide_index=True, width="stretch")

    comp_path = ROOT / "outputs" / "model_comparison.csv"
    if comp_path.exists():
        with st.expander("Why this model? Comparison of the three approaches"):
            comp = pd.read_csv(comp_path)
            st.dataframe(comp, hide_index=True, width="stretch")
            long = comp.melt(id_vars="model", value_vars=["accuracy", "macro_f1", "mean_iou", "iou_50"])
            fig = px.bar(long, x="variable", y="value", color="model", barmode="group", template="plotly_white",
                         title="Test-set quality of the largest vehicle, by approach")
            fig.update_xaxes(title_text="metric"); fig.update_yaxes(title_text="score (0-1)")
            show(fig, "Approaches 1 and 2 find the largest vehicle; Approach 3 finds every vehicle, so its mAP is in the table above.")


# =============================================================== Tab 2 chart functions (copied from notebook 07)
TEMPLATE = "plotly_white"
GROUP_ORDER = ["Verified Autopilot", "Claimed, not verified", "No Autopilot claim"]
GROUP_COLORS = {"Verified Autopilot": "#C0392B", "Claimed, not verified": "#E67E22",
                "No Autopilot claim": "#7F8C8D"}   # same colour for a group in every chart
SIDE_COLORS = {"Autopilot (verified + claimed)": "#C0392B", "Non-autopilot": "#7F8C8D"}
VICTIM_COLORS = {"Tesla driver": "#1F77B4", "Tesla passenger": "#7FB3D5",
                 "Other vehicle": "#8E44AD", "Cyclist or pedestrian": "#27AE60"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
VICTIM_COLS = {"tesla_driver": "Tesla driver", "tesla_occupant": "Tesla passenger",
               "other_vehicle": "Other vehicle", "cyclist_ped": "Cyclist or pedestrian"}


# ---------------------------------------------------------------- helpers
def _style(fig, title, x=None, y=None, legend=True):
    fig.update_layout(template=TEMPLATE, title=dict(text=title, font=dict(size=16)),
                      margin=dict(l=10, r=10, t=60, b=10), showlegend=legend)
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


def _pct(part, whole):
    return 100.0 * part / whole if whole else 0.0


def side_of(df):
    return np.where(df["autopilot_group"] == "No Autopilot claim", "Non-autopilot", "Autopilot (verified + claimed)")


def group_summary(df):
    """One row per autopilot group (Subtasks 49, 50, 53)."""
    g = df.groupby("autopilot_group")
    s = pd.DataFrame({
        "events": g.size(),
        "deaths": g["deaths"].sum(),
        "pct_multi_fatality": g["multi_fatality"].mean() * 100,
        "pct_occupant_death": g["occupant_died"].mean() * 100,
        "pct_cyclist_ped_death": g["vru_died"].mean() * 100,
        "pct_other_vehicle_death": g["other_vehicle_died"].mean() * 100,
    }).reindex(GROUP_ORDER).fillna(0)
    s.insert(2, "deaths_per_event", (s["deaths"] / s["events"].replace(0, np.nan)).fillna(0))
    return s.round(2).reset_index().rename(columns={"autopilot_group": "group"})


def kpis(df):
    return {"events": len(df), "deaths": int(df["deaths"].sum()),
            "years": f"{int(df['year'].min())}-{int(df['year'].max())}",
            "claimed": int((df["autopilot_claimed"] > 0).sum()),
            "verified": int(df["verified_ap_deaths"].sum())}


def victim_mix(df, by=None):
    cols = list(VICTIM_COLS)
    t = df[cols].sum().to_frame().T if by is None else df.groupby(by)[cols].sum()
    t = t.rename(columns=VICTIM_COLS)
    return t


# ---------------------------------------------------------------- Task 4: autopilot vs non-autopilot (49-53)
def fig_groups(df):                                                   # 49 (three groups)
    s = group_summary(df).melt(id_vars="group", value_vars=["events", "deaths"])
    fig = px.bar(s, x="group", y="value", color="group", facet_col="variable", text="value",
                 color_discrete_map=GROUP_COLORS, category_orders={"group": GROUP_ORDER})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].capitalize()))
    fig.update_yaxes(matches=None, title_text="count")
    fig.update_xaxes(title_text=None)
    return _style(fig, "Most fatal events carry no Autopilot claim", legend=False)


def fig_two_way(df):                                                  # 49 (two-way split)
    d = df.assign(side=side_of(df)).groupby("side").agg(events=("case_id", "size"), deaths=("deaths", "sum")).reset_index()
    d = d.melt(id_vars="side", value_vars=["events", "deaths"])
    fig = px.bar(d, x="side", y="value", color="side", facet_col="variable", text="value", color_discrete_map=SIDE_COLORS)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].capitalize()))
    fig.update_yaxes(matches=None, title_text="count")
    fig.update_xaxes(title_text=None)
    return _style(fig, "Autopilot (verified + claimed) versus non-autopilot", legend=False)


def fig_severity(df):                                                 # 50
    s = group_summary(df).rename(columns={"deaths_per_event": "Deaths per event", "pct_multi_fatality": "% multi-fatality events"})
    long = s.melt(id_vars="group", value_vars=["Deaths per event", "% multi-fatality events"])
    fig = px.bar(long, x="variable", y="value", color="group", barmode="group", text="value",
                 color_discrete_map=GROUP_COLORS, category_orders={"group": GROUP_ORDER}, facet_col="variable")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.for_each_annotation(lambda a: a.update(text=""))
    fig.update_yaxes(matches=None, title_text=None)
    fig.update_xaxes(title_text=None)
    fig.update_yaxes(title_text="deaths per event", col=1)
    fig.update_yaxes(title_text="% of events", col=2)
    return _style(fig, "Severity per event by autopilot group")


def fig_who_dies(df):                                                 # 51
    m = victim_mix(df, by="autopilot_group").reindex(GROUP_ORDER).fillna(0)
    share = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    long = share.reset_index().melt(id_vars="autopilot_group", var_name="who", value_name="share")
    fig = px.bar(long, y="autopilot_group", x="share", color="who", orientation="h", text="share",
                 color_discrete_map=VICTIM_COLORS, category_orders={"autopilot_group": GROUP_ORDER[::-1], "who": list(VICTIM_COLORS)})
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100])
    return _style(fig, "Who dies in each group of fatal events", "share of people killed (%)", None)


def fig_events_year_group(df):                                        # 52
    d = df.groupby(["year", "autopilot_group"]).size().reset_index(name="events")
    fig = px.bar(d, x="year", y="events", color="autopilot_group", color_discrete_map=GROUP_COLORS,
                 category_orders={"autopilot_group": GROUP_ORDER})
    return _style(fig, "Fatal events per year, by autopilot group", "year", "events")


def fig_model_mix_group(df):                                          # 52
    d = df.groupby(["autopilot_group", "model"]).size().reset_index(name="events")
    fig = px.bar(d, x="autopilot_group", y="events", color="model", barmode="relative",
                 category_orders={"autopilot_group": GROUP_ORDER, "model": ["S", "3", "X", "Y", "Unknown"]},
                 color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(barnorm="percent")
    return _style(fig, "Tesla model mix inside each group", None, "share of events (%)")


def fig_usa_world_group(df):                                          # 52
    d = df.assign(region=np.where(df["country"] == "USA", "USA", "Rest of world")).groupby(["autopilot_group", "region"]).size().reset_index(name="events")
    fig = px.bar(d, x="autopilot_group", y="events", color="region",
                 category_orders={"autopilot_group": GROUP_ORDER, "region": ["USA", "Rest of world"]},
                 color_discrete_map={"USA": "#34495E", "Rest of world": "#AAB7B8"})
    fig.update_layout(barnorm="percent")
    return _style(fig, "USA versus rest of the world inside each group", None, "share of events (%)")


def comparison_table(df):                                             # 53
    t = group_summary(df).rename(columns={
        "group": "Group", "events": "Events", "deaths": "Deaths", "deaths_per_event": "Deaths per event",
        "pct_multi_fatality": "% multi-fatality", "pct_occupant_death": "% with a Tesla occupant death",
        "pct_cyclist_ped_death": "% with a cyclist/pedestrian death", "pct_other_vehicle_death": "% with an other-vehicle death"})
    return t


def finding_text(df):                                                 # 53 (numbers come from the data)
    s = group_summary(df).set_index("group")
    ap = s.loc[["Verified Autopilot", "Claimed, not verified"]]
    ap_events, ap_deaths = int(ap["events"].sum()), int(ap["deaths"].sum())
    non = s.loc["No Autopilot claim"]
    ap_dpe = ap_deaths / ap_events if ap_events else 0.0
    ap_occ = _pct((df[df["autopilot_group"] != "No Autopilot claim"]["occupant_died"]).sum(), ap_events)
    ap_vru = _pct((df[df["autopilot_group"] != "No Autopilot claim"]["vru_died"]).sum(), ap_events)
    return (f"Of {len(df)} fatal events, {ap_events} ({_pct(ap_events, len(df)):.0f}%) involve Autopilot, verified or only claimed, "
            f"and {int(non['events'])} have no Autopilot claim. "
            f"Autopilot events average {ap_dpe:.2f} deaths per event against {non['deaths_per_event']:.2f} without a claim, "
            f"and a Tesla occupant died in {ap_occ:.0f}% of Autopilot events versus {non['pct_occupant_death']:.0f}% of the rest, "
            f"while a cyclist or pedestrian died in {ap_vru:.0f}% versus {non['pct_cyclist_ped_death']:.0f}%. "
            f"Claims are not proof of use, so read the verified group on its own.")


DATA_LIMIT = ("**Data limit:** the data lists fatal events only. It has no miles driven, no share of time Autopilot was on "
              "and no non-fatal crashes, so this compares fatal events, not crash rates.")


# ---------------------------------------------------------------- Task 2: when and where (39-42)
def fig_year(df):                                                     # 39
    d = df.groupby("year").agg(events=("case_id", "size"), deaths=("deaths", "sum")).reset_index().melt(id_vars="year")
    fig = px.bar(d, x="year", y="value", color="variable", barmode="group",
                 color_discrete_map={"events": "#34495E", "deaths": "#AAB7B8"})
    ev = df.groupby("year").size()
    return _style(fig, f"Fatal events rose from {int(ev.iloc[0])} in {ev.index[0]} to a peak of {int(ev.max())} in {ev.idxmax()}", "year", "count")


def fig_month(df):                                                    # 40
    d = df.groupby("year_month").size().reset_index(name="events").sort_values("year_month")
    fig = px.line(d, x="year_month", y="events", markers=True, color_discrete_sequence=["#34495E"])
    return _style(fig, "Fatal events per month show spikes and quiet periods", "month", "events", legend=False)


def fig_weekday(df):                                                  # 41
    d = df["weekday"].value_counts().reindex(WEEKDAYS).fillna(0).reset_index()
    d.columns = ["weekday", "events"]
    fig = px.bar(d, x="weekday", y="events", color_discrete_sequence=["#34495E"])
    return _style(fig, "Fatal events by day of the week", None, "events", legend=False)


def fig_country_weekday(df):                                          # 41
    ct = pd.crosstab(df["country"], df["weekday"]).reindex(columns=WEEKDAYS, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues", labels=dict(color="events"))
    return _style(fig, "Country by weekday: where and when events cluster", "weekday", "country")


def fig_country(df):                                                  # 42
    d = df["country"].value_counts().reset_index()
    d.columns = ["country", "events"]
    fig = px.bar(d.sort_values("events"), x="events", y="country", orientation="h", color_discrete_sequence=["#34495E"])
    return _style(fig, "The USA dominates fatal events", "events", None, legend=False)


def fig_state_map(df):                                                # 42
    d = df[df["country"] == "USA"]["state"].value_counts().reset_index()
    d.columns = ["state", "events"]
    d = d[d["state"].str.len() == 2]
    fig = px.choropleth(d, locations="state", locationmode="USA-states", color="events", scope="usa",
                        color_continuous_scale="Reds")
    top = d.sort_values("events", ascending=False)["state"].tolist()[:2]
    return _style(fig, f"{' and '.join(top)} lead US fatal events")


def fig_year_country(df):                                             # 42
    top = df["country"].value_counts().index[:8]
    d = df.assign(country=np.where(df["country"].isin(top), df["country"], "Other countries"))
    ct = pd.crosstab(d["country"], d["year"])
    fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Oranges", labels=dict(color="events"))
    return _style(fig, "Year by country: where the growth comes from", "year", "country (top 8 + other)")


# ---------------------------------------------------------------- Task 2: the death events (43-46)
def fig_deaths_per_event(df):                                         # 43
    d = df["deaths"].value_counts().sort_index().reset_index()
    d.columns = ["deaths_per_event", "events"]
    fig = px.bar(d, x="deaths_per_event", y="events", text="events", color_discrete_sequence=["#34495E"])
    fig.update_xaxes(type="category")
    return _style(fig, "Most fatal events kill one person", "deaths in the event", "events", legend=False)


def fig_driver_deaths_year(df):                                       # 44
    d = df.groupby("year").agg(events_with_driver_death=("tesla_driver", lambda s: int((s > 0).sum())),
                               drivers_killed=("tesla_driver", "sum")).reset_index().melt(id_vars="year")
    fig = px.bar(d, x="year", y="value", color="variable", barmode="group",
                 color_discrete_map={"events_with_driver_death": "#1F77B4", "drivers_killed": "#85C1E9"})
    return _style(fig, "Tesla driver deaths per year", "year", "count")


def fig_occupant_donut(df):                                           # 45
    n = int(df["occupant_died"].sum())
    d = pd.DataFrame({"outcome": ["A Tesla driver or passenger died", "No Tesla occupant died"], "events": [n, len(df) - n]})
    fig = px.pie(d, names="outcome", values="events", hole=0.55,
                 color="outcome", color_discrete_map={"A Tesla driver or passenger died": "#1F77B4", "No Tesla occupant died": "#D5D8DC"})
    return _style(fig, "Share of events where a Tesla occupant died")


def fig_vru_year(df):                                                 # 46
    d = df.groupby("year")["vru_died"].sum().reset_index()
    fig = px.bar(d, x="year", y="vru_died", color_discrete_sequence=["#27AE60"])
    return _style(fig, "Events that killed a cyclist or pedestrian, per year", "year", "events", legend=False)


def fig_other_vehicle_year(df):                                       # 46
    d = df.groupby("year")["other_vehicle_died"].sum().reset_index()
    fig = px.bar(d, x="year", y="other_vehicle_died", color_discrete_sequence=["#8E44AD"])
    return _style(fig, "Events that killed people in another vehicle, per year", "year", "events", legend=False)


def fig_victim_mix(df):                                               # 46
    m = victim_mix(df).iloc[0]
    d = pd.DataFrame({"who": ["All events"] * 4, "group": m.index, "share": 100 * m.values / m.sum()})
    fig = px.bar(d, y="who", x="share", color="group", orientation="h", text="share",
                 color_discrete_map=VICTIM_COLORS, category_orders={"group": list(VICTIM_COLORS)})
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig.update_layout(barmode="stack", height=260)
    fig.update_xaxes(range=[0, 100])
    return _style(fig, "Who died across all fatal events", "share of people killed (%)", None)


# ---------------------------------------------------------------- Task 3: models and verified deaths (47-48)
def fig_models(df):                                                   # 47
    d = df.groupby("model").agg(events=("case_id", "size"), deaths=("deaths", "sum")).reindex(["S", "3", "X", "Y", "Unknown"]).fillna(0)
    d = d.reset_index().melt(id_vars="model")
    fig = px.bar(d, x="model", y="value", color="variable", barmode="group",
                 color_discrete_map={"events": "#34495E", "deaths": "#AAB7B8"})
    return _style(fig, "Model is unknown for most fatal events", "Tesla model", "count")


def fig_verified_year(df):                                            # 48
    d = df.groupby("year")["verified_ap_deaths"].sum().reset_index()
    fig = px.bar(d, x="year", y="verified_ap_deaths", color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    return _style(fig, "Verified Autopilot deaths per year", "year", "verified deaths", legend=False)


def fig_verified_model(df):                                           # 48
    d = df.groupby("model")["verified_ap_deaths"].sum().reindex(["S", "3", "X", "Y", "Unknown"]).fillna(0).reset_index()
    fig = px.bar(d, x="model", y="verified_ap_deaths", color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    return _style(fig, "Verified Autopilot deaths by Tesla model", "Tesla model", "verified deaths", legend=False)


def fig_verified_country(df):                                         # 48
    d = df.groupby("country")["verified_ap_deaths"].sum()
    d = d[d > 0].sort_values().reset_index()
    fig = px.bar(d, x="verified_ap_deaths", y="country", orientation="h", color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    return _style(fig, "Verified Autopilot deaths by country", "verified deaths", None, legend=False)


def fig_funnel(df):                                                   # 48
    stages = ["All fatal events", "Autopilot claimed (or verified)", "Autopilot verified"]
    counts = [len(df), int((df["autopilot_group"] != "No Autopilot claim").sum()), int((df["verified_ap_deaths"] > 0).sum())]
    fig = px.funnel(pd.DataFrame({"stage": stages, "events": counts}), x="events", y="stage",
                    color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    return _style(fig, "Few events narrow from all events to verified Autopilot", None, None, legend=False)


def fig_regulatory_year(df):                                          # 48 (broader regulatory count)
    d = df.groupby("year").agg(verified=("verified_ap_deaths", "sum"),
                               verified_plus_nhtsa=("verified_ap_sgo_deaths", "sum")).reset_index().melt(id_vars="year")
    fig = px.line(d, x="year", y="value", color="variable", markers=True,
                  color_discrete_map={"verified": GROUP_COLORS["Verified Autopilot"], "verified_plus_nhtsa": "#2C3E50"})
    return _style(fig, "Broader regulatory count: verified deaths plus deaths reported to NHTSA SGO", "year", "deaths")


# ---------------------------------------------------------------- one-line takeaways (shown under every chart)
def _peak(s):
    return s.idxmax(), int(s.max())


TAKEAWAYS = {
    "groups": lambda d: f"{int((d['autopilot_group'] == 'Verified Autopilot').sum())} events have verified Autopilot deaths and {int((d['autopilot_group'] == 'Claimed, not verified').sum())} only a claim; {int((d['autopilot_group'] == 'No Autopilot claim').sum())} have no claim.",
    "two_way": lambda d: f"Autopilot side: {int((d['autopilot_group'] != 'No Autopilot claim').sum())} events and {int(d.loc[d['autopilot_group'] != 'No Autopilot claim', 'deaths'].sum())} deaths.",
    "severity": lambda d: "Compare the bars within each panel: deaths per event and the share of events with more than one death.",
    "who_dies": lambda d: "Each bar shows who was killed in that group's events, so you can see whether occupants or other road users carry more of the risk.",
    "events_year_group": lambda d: "Stacked bars show whether Autopilot-linked events grow over time next to the rest.",
    "model_mix_group": lambda d: f"{_pct((d['model'] == 'Unknown').sum(), len(d)):.0f}% of all events have an unknown model, which limits this chart.",
    "usa_world_group": lambda d: f"{_pct((d['country'] == 'USA').sum(), len(d)):.0f}% of all events are in the USA.",
    "year": lambda d: "Peak year: {} with {} events.".format(*_peak(d.groupby("year").size())),
    "month": lambda d: "Busiest month: {} with {} events.".format(*_peak(d.groupby("year_month").size())),
    "weekday": lambda d: "Most events fall on {} ({}).".format(*_peak(d["weekday"].value_counts())),
    "country_weekday": lambda d: "Darker cells mark the weekdays with the most events in each country.",
    "country": lambda d: f"The USA has {int((d['country'] == 'USA').sum())} of {len(d)} events ({_pct((d['country'] == 'USA').sum(), len(d)):.0f}%).",
    "state_map": lambda d: "Top US state: {} with {} events.".format(*_peak(d[d['country'] == 'USA']['state'].value_counts())),
    "year_country": lambda d: "Rows are countries (top 8 plus other), columns are years: compare how the USA row grows against the rest.",
    "deaths_per_event": lambda d: f"{int((d['deaths'] > 1).sum())} events ({_pct((d['deaths'] > 1).sum(), len(d)):.0f}%) killed more than one person.",
    "driver_deaths_year": lambda d: f"Tesla drivers died in {int((d['tesla_driver'] > 0).sum())} events, {int(d['tesla_driver'].sum())} drivers in total.",
    "occupant_donut": lambda d: f"A Tesla driver or passenger died in {int(d['occupant_died'].sum())} of {len(d)} events ({_pct(d['occupant_died'].sum(), len(d)):.0f}%).",
    "vru_year": lambda d: f"A cyclist or pedestrian died in {int(d['vru_died'].sum())} events ({_pct(d['vru_died'].sum(), len(d)):.0f}%); {int(d['occupant_and_vru_died'].sum())} of them also killed a Tesla occupant.",
    "other_vehicle_year": lambda d: f"People in another vehicle died in {int(d['other_vehicle_died'].sum())} events ({_pct(d['other_vehicle_died'].sum(), len(d)):.0f}%).",
    "victim_mix": lambda d: "Share of all people killed, by who they were.",
    "models": lambda d: f"The model is unknown for {int((d['model'] == 'Unknown').sum())} of {len(d)} events ({_pct((d['model'] == 'Unknown').sum(), len(d)):.0f}%), so model-level conclusions are weak.",
    "verified_year": lambda d: f"{int(d['verified_ap_deaths'].sum())} verified Autopilot deaths in total.",
    "verified_model": lambda d: "Verified deaths by Tesla model (unknown models included).",
    "verified_country": lambda d: "Countries with at least one verified Autopilot death.",
    "funnel": lambda d: f"Of {len(d)} events, {int((d['autopilot_group'] != 'No Autopilot claim').sum())} involve a claim or verification and {int((d['verified_ap_deaths'] > 0).sum())} are verified.",
    "regulatory_year": lambda d: "The broader count adds deaths reported to the US regulator (NHTSA SGO) to the verified deaths.",
}

CHARTS = {
    "groups": fig_groups, "two_way": fig_two_way, "severity": fig_severity, "who_dies": fig_who_dies,
    "events_year_group": fig_events_year_group, "model_mix_group": fig_model_mix_group, "usa_world_group": fig_usa_world_group,
    "year": fig_year, "month": fig_month, "weekday": fig_weekday, "country_weekday": fig_country_weekday,
    "country": fig_country, "state_map": fig_state_map, "year_country": fig_year_country,
    "deaths_per_event": fig_deaths_per_event, "driver_deaths_year": fig_driver_deaths_year, "occupant_donut": fig_occupant_donut,
    "vru_year": fig_vru_year, "other_vehicle_year": fig_other_vehicle_year, "victim_mix": fig_victim_mix,
    "models": fig_models, "verified_year": fig_verified_year, "verified_model": fig_verified_model,
    "verified_country": fig_verified_country, "funnel": fig_funnel, "regulatory_year": fig_regulatory_year,
}

# =============================================================== Part 2: Tab 2 charts (notebook 07)
@st.cache_data
def load_tesla():
    return pd.read_csv(ROOT / "data" / "tesla_deaths_clean.csv")


def chart(key, df):
    show(CHARTS[key](df), TAKEAWAYS[key](df))


def render_tab2():
    df = load_tesla()
    st.header("Tesla Autopilot and Road Safety")
    st.caption("Fatal events only, no miles driven: this compares fatal events, not crash rates.")

    # 1 key numbers
    k = kpis(df)
    cols = st.columns(5)
    for col, (label, value) in zip(cols, [("Fatal events", k["events"]), ("Deaths", k["deaths"]), ("Years covered", k["years"]),
                                          ("Autopilot-claimed events", k["claimed"]), ("Verified Autopilot deaths", k["verified"])]):
        col.metric(label, value)

    # 2 central comparison
    st.subheader("Autopilot versus non-autopilot fatal events")
    a, b = st.columns(2)
    with a:
        chart("groups", df)
    with b:
        chart("two_way", df)
    a, b = st.columns(2)
    with a:
        chart("severity", df)
    with b:
        chart("events_year_group", df)
    chart("who_dies", df)                                                    # full width: the most telling chart
    a, b = st.columns(2)
    with a:
        chart("model_mix_group", df)
    with b:
        chart("usa_world_group", df)
    st.markdown("**Comparison table**")
    st.dataframe(comparison_table(df), hide_index=True, width="stretch")
    st.markdown("**Finding.** " + finding_text(df))
    st.markdown(DATA_LIMIT)

    # 3 when and where
    st.subheader("When and where")
    a, b = st.columns(2)
    with a:
        chart("year", df)
    with b:
        chart("month", df)
    a, b = st.columns(2)
    with a:
        chart("weekday", df)
    with b:
        chart("country", df)
    chart("country_weekday", df)
    chart("state_map", df)
    chart("year_country", df)

    # 4 the death events
    st.subheader("The death events")
    a, b = st.columns(2)
    with a:
        chart("deaths_per_event", df)
    with b:
        chart("driver_deaths_year", df)
    a, b = st.columns(2)
    with a:
        chart("occupant_donut", df)
        st.metric("Events where a Tesla occupant died", f"{df['occupant_died'].mean() * 100:.0f}%")
    with b:
        chart("vru_year", df)
    a, b = st.columns(2)
    with a:
        chart("other_vehicle_year", df)
    with b:
        chart("victim_mix", df)

    # 5 models and verified autopilot deaths
    st.subheader("Models and verified Autopilot deaths")
    a, b = st.columns(2)
    with a:
        chart("models", df)
    with b:
        chart("verified_year", df)
    a, b = st.columns(2)
    with a:
        chart("verified_model", df)
    with b:
        chart("verified_country", df)
    a, b = st.columns(2)
    with a:
        chart("funnel", df)
    with b:
        chart("regulatory_year", df)

    # 6 about the data
    with st.expander("About the data"):
        st.markdown(ABOUT)


ABOUT = """
**Source:** one row per fatal event involving a Tesla (294 events, 2013 to January 2023), from the supplied `Tesla - Deaths.csv`.

**What the columns mean**
- *Deaths*: all people killed in the event. *Tesla driver* / *Tesla passenger*: Tesla occupants killed. *Other vehicle*: people killed in the other vehicle(s), not a count of vehicles. *Cyclists/Peds*: cyclists or pedestrians killed.
- *Autopilot claimed*: someone (driver, family, police, media) claimed Autopilot or FSD was engaged. It says nothing about insurance.
- *Verified Autopilot deaths*: deaths where Autopilot involvement was verified. *Verified + NHTSA SGO*: verified deaths plus deaths reported to the US regulator under its Standing General Order.
- *Autopilot group*: **Verified Autopilot** if verified deaths > 0, else **Claimed, not verified** if a claim exists, else **No Autopilot claim**.

**Cleaning summary:** 8 spreadsheet total rows without a case number were removed, dashes and blanks became 0, five years that disagreed with the date were taken from the date,
names of the people who died and source links were dropped (personal data is never shown), and a few spelling variants (Holland/Netherlands, state HA/HI) were merged.

**Limits:** fatal events only. No miles driven, no share of time Autopilot was on, no non-fatal crashes. Many events have no recorded Tesla model.
This dashboard compares fatal events with and without Autopilot; it cannot say whether Autopilot is safer or more dangerous.
"""


# =============================================================== app layout
st.title("Autonomous Driving AI")
tab1, tab2 = st.tabs(["Vehicle Detection", "Autopilot Safety Dashboard"])

with tab1:
    try:
        render_tab1()
    except Exception as e:                       # a problem in one tab never breaks the other
        st.error(f"Vehicle detection is unavailable: {e}")

with tab2:
    try:
        render_tab2()
    except Exception as e:
        st.error(f"The dashboard could not be shown: {e}")
