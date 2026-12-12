"""
Aplikasi Web Streamlit — Deteksi Penyakit Daun Tomat (UAS Pengolahan Citra Digital)
===================================================================================
Menampilkan:
- Dashboard utama dengan informasi algoritma: ResNet-18 From Scratch (weights=None, Non-MobileNet, 100 Epoch)
- Sidebar kiri yang ringkas & informatif (karakteristik dataset, hasil model, insight pelatihan, kontrol prediksi)
- Pengujian interaktif foto daun tomat dari luar dataset (upload / kamera / sampel uji) + Grad-CAM + TTA
- Visualisasi kurva pelatihan 100 epoch, Confusion Matrix Test Set, dan karakteristik dataset
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

STREAMLIT_DIR = Path(__file__).resolve().parent
if str(STREAMLIT_DIR) not in sys.path:
    sys.path.insert(0, str(STREAMLIT_DIR))

import model_utils as mu

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA RINGKAS
# ==============================================================================
st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat — UAS PCD",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1220px;
        }
        .hero-box {
            background: linear-gradient(135deg, #ecfdf5 0%, #f0f9ff 100%);
            border: 1px solid #d1fae5;
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #064e3b;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            font-size: 0.94rem;
            color: #334155;
            margin: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.45rem;
        }
        .badge-green  { background: #d1fae5; color: #065f46; border: 1px solid #a7f3d0; }
        .badge-blue   { background: #e0f2fe; color: #075985; border: 1px solid #bae6fd; }
        .badge-amber  { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
        .badge-purple { background: #ede9fe; color: #5b21b6; border: 1px solid #ddd6fe; }
        .diag-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #059669;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .diag-card-warn { border-left-color: #d97706; }
        .diag-card-healthy { border-left-color: #10b981; background: #f0fdf4; }
        .sidebar-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.75rem;
        }
        .small-muted { font-size: 0.82rem; color: #64748b; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED LOADERS
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model terbaik dari folder runs/...")
def get_model_and_bundle():
    run_dir = mu.discover_latest_run_dir()
    if run_dir is None:
        return None, None, None, None
    bundle = mu.load_run_bundle(run_dir)
    model, ckpt, device = mu.load_trained_model(run_dir)
    return model, ckpt, device, bundle


model, ckpt, device, bundle = get_model_and_bundle()

if bundle is None or model is None:
    st.warning(
        "Model hasil training belum ditemukan di folder `UAS_SABIANDIKA_PCD/runs/`. "
        "Jalankan terlebih dahulu `python training/train_pipeline.py` (atau notebook `training/uas_training.ipynb`) "
        "agar checkpoint model, metrik evaluasi, dan metadata tersimpan di `runs/`, lalu refresh halaman ini."
    )
    st.stop()

meta: Dict[str, Any] = bundle["metadata"]
ds_sum: Dict[str, Any] = bundle["dataset_summary"]
model_info = meta["model"]
train_cfg = meta["training_config"]
metrics = meta["metrics"]
history_df: pd.DataFrame = bundle["history_df"]
cm_df: pd.DataFrame = bundle["cm_df"]
report_df: pd.DataFrame = bundle["report_df"]

# ==============================================================================
# SIDEBAR KIRI — INFORMATIF, RINGKAS & RAPI UNTUK DOSEN
# ==============================================================================
with st.sidebar:
    st.markdown("### 🍅 Info Model & Dataset")

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="small-muted">Algoritma Model Terlatih</div>
            <div style="font-size:1.1rem;font-weight:700;color:#065f46;margin:2px 0;">
                {model_info['display_name']}
            </div>
            <div class="small-muted">{model_info['params_m']}M params ({model_info['model_size_mb']} MB) • Input {model_info['input_size']}×{model_info['input_size']}</div>
            <div>
                <span class="badge badge-green">✓ Non-MobileNet</span>
                <span class="badge badge-purple">✓ {model_info.get('pretrained_weights', 'Pretrained')}</span>
                <span class="badge badge-blue">{train_cfg['epochs']} Epoch</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    c1.metric("Test Acc", f"{metrics['test_accuracy']*100:.1f}%")
    c2.metric("Test Macro-F1", f"{metrics['test_f1_macro']*100:.1f}%")
    c3, c4 = st.columns(2)
    c3.metric("Best Val Acc", f"{metrics['val_accuracy']*100:.1f}%")
    c4.metric("Inferensi", f"{metrics['inference_ms_per_image']:.1f} ms")

    st.divider()

    with st.expander("📊 Karakteristik Dataset (Roboflow VOC)", expanded=True):
        st.markdown(
            f"""
            - **Sumber:** Roboflow `tomato-n9beu` (v4)
            - **Format Anotasi:** {ds_sum['annotation_format']}
            - **Total Citra:** **{ds_sum['total_images']:,}** ({ds_sum['num_classes']} kelas)
            - **Pembagian Split:**
              - Train: **{ds_sum['splits']['train']}** ({ds_sum['splits']['train_pct']}%)
              - Valid: **{ds_sum['splits']['valid']}** ({ds_sum['splits']['valid_pct']}%)
              - Test: **{ds_sum['splits']['test']}** ({ds_sum['splits']['test_pct']}%)
            - **Resolusi Asli:** {ds_sum['image_resolution']} → Input `{model_info['input_size']}×{model_info['input_size']}`
            - **Keseimbangan:** {ds_sum['balance_status']} (rasio {ds_sum['imbalance_ratio']}×)
            - **Anotasi VOC:** {ds_sum['single_object_pct']}% berisi 1 daun/citra (rata-rata area BBox **{ds_sum['bbox_area_ratio']['mean']*100:.1f}%**)
            """
        )

    with st.expander("💡 Insight Hasil Pelatihan", expanded=False):
        st.caption(
            f"Best Epoch: **#{train_cfg['best_epoch']}/{train_cfg['epochs']}** • "
            f"Durasi: **{train_cfg['training_time_sec']/60:.1f} menit** • "
            f"Hardware: `{train_cfg['hardware']}`"
        )
        for item in meta.get("insights", []):
            st.markdown(f"- {item}")

    st.divider()

    st.markdown("#### ⚙️ Pengaturan Prediksi")
    conf_threshold = st.slider(
        "Ambang Keyakinan (Confidence)",
        min_value=30,
        max_value=95,
        value=60,
        step=5,
        format="%d%%",
        help="Jika probabilitas tertinggi di bawah ambang ini, sistem menampilkan peringatan verifikasi visual.",
    )
    use_tta = st.toggle(
        "Test-Time Augmentation (TTA)",
        value=True,
        help="Merata-ratakan prediksi dari orientasi asli, mirror horizontal, dan crop ringan agar lebih stabil pada foto luar dataset.",
    )
    show_gradcam = st.toggle(
        "Visualisasi Grad-CAM",
        value=True,
        help="Menampilkan peta panas (heatmap) area daun yang paling memengaruhi keputusan model.",
    )
    center_crop = st.toggle(
        "Crop Fokus Tengah (1:1)",
        value=False,
        help="Aktifkan jika foto dari luar dataset memiliki latar belakang sangat luas di tepi gambar.",
    )

# ==============================================================================
# HEADER DASHBOARD UTAMA
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">🍅 Sistem Klasifikasi Penyakit Daun Tomat</div>
        <div class="hero-sub">
            Dashboard Interaktif UAS Pengolahan Citra Digital • Menggunakan algoritma
            <strong>{model_info['display_name']}</strong> (<em>{model_info['family']}</em>)
            yang dilatih penuh <strong>{train_cfg['epochs']} epoch</strong> pada dataset Roboflow Pascal VOC.
        </div>
        <div>
            <span class="badge badge-green">Algoritma: {model_info['display_name']}</span>
            <span class="badge badge-purple">{model_info.get('pretrained_weights', 'Pretrained')}</span>
            <span class="badge badge-blue">Test Accuracy: {metrics['test_accuracy']*100:.2f}%</span>
            <span class="badge badge-blue">Macro F1: {metrics['test_f1_macro']*100:.2f}%</span>
            <span class="badge badge-amber">Best Checkpoint: Epoch {train_cfg['best_epoch']}/{train_cfg['epochs']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# NAVIGASI 3 TAB BERSIH & INTERAKTIF
# ==============================================================================
tab_predict, tab_eval, tab_dataset = st.tabs(
    [
        "🔍 Uji Foto Baru (Prediksi)",
        "📈 Evaluasi Model & Kurva 100 Epoch",
        "📊 Karakteristik Dataset & Spesifikasi Model",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: UJI FOTO BARU (FOKUS UTAMA INTERAKTIF)
# ------------------------------------------------------------------------------
with tab_predict:
    source_mode = st.radio(
        "Pilih sumber foto daun tomat:",
        options=["Upload Foto dari Perangkat (Luar Dataset)", "Ambil dari Kamera", "Coba Sampel Test Set"],
        horizontal=True,
    )

    uploaded_pil: Image.Image | None = None
    ground_truth_label: str | None = None

    if source_mode == "Upload Foto dari Perangkat (Luar Dataset)":
        uploaded_file = st.file_uploader(
            "Unggah foto daun tomat (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            help="Untuk hasil optimal pada foto luar dataset, usahakan 1 helai daun tomat terlihat jelas dengan pencahayaan cukup.",
        )
        if uploaded_file is not None:
            uploaded_pil = Image.open(uploaded_file)

    elif source_mode == "Ambil dari Kamera":
        cam_mode = st.radio(
            "Metode akses kamera:",
            options=["Kamera Browser (Streamlit)", "Kamera Lokal (OpenCV — jika kamera browser diblokir)"],
            horizontal=True,
        )
        if cam_mode == "Kamera Browser (Streamlit)":
            st.caption(
                "Tips jika izin kamera tetap gagal di browser: buka lewat `http://localhost:8501` "
                "(bukan IP `192.168.x.x` atau preview iframe di IDE), lalu cek Windows Settings → Privacy & security → Camera."
            )
            cam_file = st.camera_input("Arahkan kamera ke daun tomat")
            if cam_file is not None:
                uploaded_pil = Image.open(cam_file)
        else:
            col_cam1, col_cam2, col_cam3 = st.columns([1, 1.3, 1])
            with col_cam1:
                cam_idx = int(st.number_input("Index Kamera", min_value=0, max_value=5, value=0, step=1))
            with col_cam2:
                st.write("")
                capture_btn = st.button("📸 Ambil Foto dari Webcam", type="primary", use_container_width=True)
            with col_cam3:
                st.write("")
                if st.button("🗑️ Reset Foto", use_container_width=True):
                    st.session_state.pop("opencv_cam_img", None)

            if capture_btn:
                frame_pil, cam_err = mu.capture_webcam_frame(camera_index=cam_idx)
                if cam_err:
                    st.error(cam_err)
                elif frame_pil is not None:
                    st.session_state["opencv_cam_img"] = frame_pil

            if "opencv_cam_img" in st.session_state:
                uploaded_pil = st.session_state["opencv_cam_img"]

    else:
        samples = mu.list_test_sample_images(limit_per_class=2)
        if not samples:
            st.info("Cache sampel Test Set tidak terdeteksi di perangkat ini. Silakan gunakan mode Upload Foto.")
        else:
            selected_name = st.selectbox(
                "Pilih contoh citra dari Test Set (belum pernah dilihat saat training):", list(samples.keys())
            )
            uploaded_pil = Image.open(samples[selected_name])
            ground_truth_label = selected_name.split(" — ")[0]

    if uploaded_pil is None:
        st.info(
            "👆 Unggah foto daun tomat dari luar dataset (atau pilih sampel Test Set) untuk memulai deteksi penyakit secara real-time."
        )
    else:
        proc_img = mu.preprocess_uploaded_image(uploaded_pil, center_square_crop=center_crop)

        t0 = time.perf_counter()
        result = mu.predict_image(model, proc_img, ckpt, device, use_tta=use_tta)
        pred_ms = (time.perf_counter() - t0) * 1000.0

        pred_cls = result["predicted_class"]
        conf_pct = result["confidence"] * 100.0
        info = result["info"]

        col_vis, col_res = st.columns([1.05, 1.15], gap="large")

        with col_vis:
            if show_gradcam:
                top_idx = ckpt["class_names"].index(pred_cls)
                cam_img = mu.generate_gradcam_overlay(model, proc_img, ckpt, device, target_class_idx=top_idx)
                v1, v2 = st.columns(2)
                v1.image(proc_img, caption="Foto Masukan", width="stretch")
                v2.image(cam_img, caption="Grad-CAM (Area Fokus Model)", width="stretch")
                st.caption(
                    "Area berwarna merah/kuning pada Grad-CAM menunjukkan bagian daun yang paling kuat memengaruhi keputusan ResNet-18."
                )
            else:
                st.image(proc_img, caption="Foto Masukan", width="stretch")

        with col_res:
            is_healthy = pred_cls == "healthy"
            is_low_conf = conf_pct < conf_threshold
            card_class = "diag-card-healthy" if (is_healthy and not is_low_conf) else ("diag-card-warn" if is_low_conf else "")

            status_label = (
                "⚠️ Keyakinan Rendah — Verifikasi Visual Disarankan"
                if is_low_conf
                else ("✅ Daun Terdeteksi Sehat" if is_healthy else "🩺 Terindikasi Penyakit Daun")
            )

            gt_html = ""
            if ground_truth_label:
                match_str = "Cocok ✓" if ground_truth_label == pred_cls else f"Label Asli: {ground_truth_label}"
                gt_html = f"<div class='small-muted' style='margin-top:4px;'>Ground Truth Test Set: <strong>{ground_truth_label}</strong> ({match_str})</div>"

            st.markdown(
                f"""
                <div class="diag-card {card_class}">
                    <div class="small-muted">{status_label} • {pred_ms:.1f} ms {'(TTA aktif)' if use_tta else ''}</div>
                    <div style="font-size:1.3rem;font-weight:700;color:#0f172a;margin:4px 0 2px 0;">
                        {info['nama_id']}
                    </div>
                    <div class="small-muted">
                        Kelas Model: <code>{pred_cls}</code> • Confidence: <strong>{conf_pct:.2f}%</strong> • Tingkat Risiko: <strong>{info['tingkat']}</strong>
                    </div>
                    {gt_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if is_low_conf:
                st.warning(
                    f"Confidence ({conf_pct:.1f}%) berada di bawah ambang {conf_threshold}%. "
                    "Pastikan objek adalah daun tomat yang fokus, pencahayaan merata, atau coba aktifkan *Crop Fokus Tengah* di sidebar."
                )

            top5 = pd.DataFrame(result["top_predictions"][:5])
            top5["prob_pct"] = top5["probability"] * 100.0
            top5 = top5.iloc[::-1]

            fig_prob = go.Figure(
                go.Bar(
                    x=top5["prob_pct"],
                    y=top5["class_key"],
                    orientation="h",
                    marker_color=["#cbd5e1"] * (len(top5) - 1) + ["#059669"],
                    text=[f"{v:.1f}%" for v in top5["prob_pct"]],
                    textposition="outside",
                )
            )
            fig_prob.update_layout(
                title="Top-5 Probabilitas Kelas",
                xaxis_title="Probabilitas (%)",
                xaxis=dict(range=[0, 112]),
                yaxis_title="",
                height=235,
                margin=dict(l=10, r=30, t=35, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_prob, width="stretch")

            with st.container(border=True):
                st.markdown(f"**Patogen / Penyebab:** {info['patogen']}")
                st.markdown(f"**Ciri Visual Utama:** {info['gejala']}")
                st.markdown(f"**Rekomendasi Penanganan:** {info['penanganan']}")

# ------------------------------------------------------------------------------
# TAB 2: EVALUASI MODEL & KURVA PELATIHAN 100 EPOCH
# ------------------------------------------------------------------------------
with tab_eval:
    st.subheader(f"Kurva Pelatihan {train_cfg['epochs']} Epoch — {model_info['display_name']}")
    best_ep = int(train_cfg["best_epoch"])

    col_c1, col_c2 = st.columns(2, gap="medium")
    with col_c1:
        fig_acc = go.Figure()
        fig_acc.add_trace(
            go.Scatter(x=history_df["epoch"], y=history_df["train_acc"] * 100, name="Train Acc (%)", line=dict(color="#0284c7", width=2))
        )
        fig_acc.add_trace(
            go.Scatter(x=history_df["epoch"], y=history_df["val_acc"] * 100, name="Val Acc (%)", line=dict(color="#059669", width=2.5))
        )
        fig_acc.add_trace(
            go.Scatter(
                x=history_df["epoch"],
                y=history_df["val_f1_macro"] * 100,
                name="Val Macro-F1 (%)",
                line=dict(color="#7c3aed", width=1.8, dash="dot"),
            )
        )
        fig_acc.add_vline(x=best_ep, line_dash="dash", line_color="#059669", annotation_text=f"Best Ep {best_ep}")
        fig_acc.update_layout(
            title="Accuracy & Macro-F1 (Epoch 1–100)",
            xaxis_title="Epoch",
            yaxis=dict(title="Skor (%)", range=[0, 105]),
            height=350,
            margin=dict(l=15, r=15, t=40, b=20),
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_acc, width="stretch")

    with col_c2:
        fig_loss = go.Figure()
        fig_loss.add_trace(
            go.Scatter(x=history_df["epoch"], y=history_df["train_loss"], name="Train Loss", line=dict(color="#0284c7", width=2))
        )
        fig_loss.add_trace(
            go.Scatter(x=history_df["epoch"], y=history_df["val_loss"], name="Val Loss", line=dict(color="#f97316", width=2.3))
        )
        fig_loss.add_vline(x=best_ep, line_dash="dash", line_color="#059669", annotation_text=f"Best Ep {best_ep}")
        fig_loss.update_layout(
            title="Cross-Entropy Loss (Epoch 1–100)",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            height=350,
            margin=dict(l=15, r=15, t=40, b=20),
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_loss, width="stretch")

    st.divider()
    st.subheader("Evaluasi Final pada Test Set (100 Citra Unseen)")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Accuracy", f"{metrics['test_accuracy']*100:.2f}%")
    k2.metric("Precision (Macro)", f"{metrics['test_precision_macro']*100:.2f}%")
    k3.metric("Recall (Macro)", f"{metrics['test_recall_macro']*100:.2f}%")
    k4.metric("F1-Score (Macro)", f"{metrics['test_f1_macro']*100:.2f}%")

    col_cm, col_rep = st.columns([1.15, 1.0], gap="medium")

    with col_cm:
        fig_cm = px.imshow(
            cm_df.values,
            x=cm_df.columns.tolist(),
            y=cm_df.index.tolist(),
            text_auto=True,
            color_continuous_scale="Greens",
            labels=dict(x="Predicted Label", y="True Label", color="Jumlah"),
            title=f"Confusion Matrix Test Set — {model_info['display_name']}",
        )
        fig_cm.update_layout(height=470, margin=dict(l=10, r=10, t=45, b=20))
        fig_cm.update_xaxes(tickangle=35)
        st.plotly_chart(fig_cm, width="stretch")

    with col_rep:
        st.markdown("##### Classification Report per Kelas")
        class_only = report_df.loc[ds_sum["class_names"], ["precision", "recall", "f1-score", "support"]].copy()
        class_only["precision"] = (class_only["precision"] * 100).round(1)
        class_only["recall"] = (class_only["recall"] * 100).round(1)
        class_only["f1-score"] = (class_only["f1-score"] * 100).round(1)
        class_only["support"] = class_only["support"].astype(int)
        class_only.columns = ["Precision (%)", "Recall (%)", "F1-Score (%)", "Support"]
        st.dataframe(class_only, height=395, width="stretch")

# ------------------------------------------------------------------------------
# TAB 3: KARAKTERISTIK DATASET & SPESIFIKASI ARSITEKTUR MODEL
# ------------------------------------------------------------------------------
with tab_dataset:
    st.subheader("Profil Algoritma & Alasan Pemilihan")
    with st.container(border=True):
        st.markdown(f"**Algoritma:** `{model_info['display_name']}` ({model_info['family']})")
        st.markdown(f"**Bobot Awal:** `{model_info.get('pretrained_weights', 'None (From Scratch)')}`")
        st.markdown(f"**Deskripsi Arsitektur:** {model_info.get('description', '-')}")
        if model_info.get("selection_reason"):
            st.markdown(f"**Alasan Pemilihan:** {model_info['selection_reason']}")

    st.divider()

    st.subheader("Distribusi Dataset Roboflow VOC & Konfigurasi Pelatihan")
    col_d1, col_d2 = st.columns([1.2, 1.0], gap="medium")

    with col_d1:
        dist_df = pd.DataFrame(ds_sum["class_distribution"]).T.reset_index().rename(columns={"index": "Kelas"})
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Bar(name="Train (70%)", x=dist_df["Kelas"], y=dist_df["train"], marker_color="#10b981"))
        fig_dist.add_trace(go.Bar(name="Valid (20%)", x=dist_df["Kelas"], y=dist_df["valid"], marker_color="#0284c7"))
        fig_dist.add_trace(go.Bar(name="Test (10%)", x=dist_df["Kelas"], y=dist_df["test"], marker_color="#f59e0b"))
        fig_dist.update_layout(
            barmode="stack",
            title=f"Distribusi {ds_sum['num_classes']} Kelas Daun Tomat (Total {ds_sum['total_images']:,} Citra)",
            yaxis_title="Jumlah Citra",
            height=360,
            margin=dict(l=15, r=15, t=40, b=30),
            xaxis=dict(tickangle=28),
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_dist, width="stretch")

    with col_d2:
        st.markdown("##### Spesifikasi Pelatihan")
        spec_rows = [
            ("Algoritma", f"{model_info['display_name']}"),
            ("Status Pretrained", model_info.get("pretrained_weights", "None (0% Pretrained)")),
            ("Kepatuhan Non-MobileNet", "Terverifikasi ✓ (MobileNet diblokir)"),
            ("Total Epoch / Best Epoch", f"{train_cfg['epochs']} epoch / Best di Epoch {train_cfg['best_epoch']}"),
            ("Optimizer & Base LR", f"{train_cfg['optimizer']}, LR={train_cfg['base_lr']}"),
            ("LR Scheduler", train_cfg["scheduler"]),
            ("Loss Function", train_cfg["loss_function"]),
            ("Strategi Augmentasi", train_cfg["augmentation"]),
            ("Hardware Training", train_cfg["hardware"]),
            ("Total Waktu Training", f"{train_cfg['training_time_sec']} detik ({train_cfg['training_time_sec']/60:.1f} menit)"),
        ]
        st.dataframe(pd.DataFrame(spec_rows, columns=["Parameter", "Nilai"]), hide_index=True, height=380, width="stretch")
