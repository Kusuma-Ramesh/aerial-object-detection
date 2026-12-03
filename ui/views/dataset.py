"""Dataset Explorer - structure, class balance, samples and augmentation preview."""
from __future__ import annotations

import streamlit as st
from PIL import Image

from src import config, data_pipeline as dp
from ui import charts, components as C, data as D


def render() -> None:
    C.hero("Dataset <br>Explorer",
           "Understand the data before modelling: folder structure, class imbalance, image statistics, "
           "samples and the augmentation pipeline.",
           ["224x224 resize", "Pixels -> [0, 1]", "Class weights", "Augmentation"],
           eyebrow="Data intelligence", radar=False)

    info = D.dataset_stats()
    if info is None:
        C.empty_state("🗂️", "Dataset not found",
                      "Extract the classification dataset into ./data using the helper script:",
                      ['python setup_data.py "path/to/classification_dataset.zip"'])
        return

    summ, imb = info["summary"], info["imbalance"]
    total = sum(sum(v.values()) for v in summ.values())
    C.kpi_row([("Total images", f"{total:,}", "train + valid + test"),
               ("Train", f"{sum(summ['train'].values()):,}", f"bird {summ['train']['bird']} - drone {summ['train']['drone']}", "var(--violet)"),
               ("Imbalance ratio", f"{imb['ratio']:.2f}x", imb["note"], "var(--amber)"),
               ("Input size", "224x224", "RGB - source images 416x416", "var(--green)")])

    a, b = st.columns([1.5, 1], gap="large")
    a.plotly_chart(charts.class_split_bar(info["df"]), use_container_width=True, key="ds_bar")
    tr = summ["train"]
    b.plotly_chart(charts.donut(["bird", "drone"], [tr["bird"], tr["drone"]],
                                [charts.COLORS["bird"], charts.COLORS["drone"]], "Training class balance"),
                   use_container_width=True, key="ds_donut")

    C.section("Image statistics", "Sampled from the training set - do the classes differ in brightness or contrast?")
    s = info["stats"]
    c1, c2 = st.columns(2, gap="large")
    c1.plotly_chart(charts.histogram(s, "brightness", "Mean brightness"), use_container_width=True, key="ds_h1")
    c2.plotly_chart(charts.histogram(s, "contrast", "Contrast (pixel std-dev)"), use_container_width=True, key="ds_h2")

    C.section("Sample gallery")
    g1, g2, g3 = st.columns([1, 1, 1])
    split = g1.selectbox("Split", list(config.SPLITS))
    cls = g2.selectbox("Class", config.CLASS_NAMES)
    if g3.button("Shuffle", use_container_width=True):
        st.session_state["gal_seed"] = st.session_state.get("gal_seed", 0) + 1
    paths = dp.sample_images(split, cls, 8, st.session_state.get("gal_seed", 0), root=info["root"])
    cols = st.columns(4)
    for i, p in enumerate(paths):
        cols[i % 4].image(Image.open(p), use_container_width=True, caption=p.name[:22])

    C.section("Augmentation lab", "Rotation, flips, zoom, shift/crop, brightness and contrast applied on the fly")
    if not paths:
        return
    if st.toggle("Generate augmented variants", value=False):
        try:
            import numpy as np
            aug = dp.build_augmenter()
            base = np.asarray(Image.open(paths[0]).convert("RGB").resize(config.IMG_SIZE), dtype="float32") / 255.0
            cols = st.columns(5)
            cols[0].image(base, caption="original", clamp=True, use_container_width=True)
            for i in range(1, 5):
                out = np.clip(aug(base[None], training=True).numpy()[0], 0, 1)
                cols[i].image(out, caption=f"augmented {i}", clamp=True, use_container_width=True)
        except ImportError:
            st.info("TensorFlow is required for the augmentation preview.")
