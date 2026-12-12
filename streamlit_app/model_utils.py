"""
Utilitas Model ResNet-18 From Scratch, Loader Artefak `runs/`, Inferensi (+ TTA),
Grad-CAM (`layer4[-1]`), dan Basis Pengetahuan Penyakit Daun Tomat untuk Streamlit.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

STREAMLIT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STREAMLIT_DIR.parent
RUNS_DIR = PROJECT_ROOT / "runs"

_TEST_DIR_CANDIDATES = [
    STREAMLIT_DIR / "sample_test_images",
    PROJECT_ROOT.parent / "tomato-4" / "test",
    PROJECT_ROOT.parent / "data" / "tomato-4" / "test",
    PROJECT_ROOT / "tomato-4" / "test",
    Path(tempfile.gettempdir()) / "roboflow_tomato_voc" / "test",
]

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ==============================================================================
# BASIS PENGETAHUAN PENYAKIT DAUN TOMAT (10 KELAS)
# ==============================================================================
DISEASE_INFO: Dict[str, Dict[str, str]] = {
    "bacterial_spot": {
        "nama_id": "Bercak Bakteri (Bacterial Spot)",
        "patogen": "Xanthomonas spp. (Bakteri)",
        "tingkat": "Sedang – Tinggi",
        "gejala": "Bercak kecil gelap kecokelatan hingga hitam bertekstur berminyak (water-soaked) yang sering dikelilingi lingkaran kuning tipis.",
        "penanganan": "Buang daun terinfeksi, hindari penyiraman dari atas daun, gunakan bakterisida berbasis tembaga (copper), dan lakukan rotasi tanaman.",
    },
    "early_blight": {
        "nama_id": "Hawar Daun Dini (Early Blight)",
        "patogen": "Alternaria solani (Jamur)",
        "tingkat": "Tinggi",
        "gejala": "Bercak cokelat tua dengan pola cincin konsentris khas seperti papan target (bullseye) yang biasanya muncul dari daun bagian bawah.",
        "penanganan": "Pangkas daun bawah yang terinfeksi, jaga sirkulasi udara, gunakan mulsa, dan aplikasikan fungisida berbahan aktif mankozeb/azoksistrobin.",
    },
    "healthy": {
        "nama_id": "Daun Sehat (Healthy)",
        "patogen": "Tidak ada patogen terdeteksi",
        "tingkat": "Sehat",
        "gejala": "Permukaan daun berwarna hijau segar merata, tidak terdapat bercak nekrotik, jamur, mosaik, ataupun penggulungan daun abnormal.",
        "penanganan": "Pertahankan pola penyiraman teratur di area akar, pemupukan berimbang, serta pemantauan rutin mingguan.",
    },
    "late_blight": {
        "nama_id": "Hawar Daun Lanjut (Late Blight)",
        "patogen": "Phytophthora infestans (Oomycetes)",
        "tingkat": "Sangat Tinggi (Kritis)",
        "gejala": "Bercak besar basah berwarna hijau keabu-abuan hingga cokelat kehitaman yang menyebar cepat, sering disertai lapisan putih halus di balik daun saat lembap.",
        "penanganan": "Segera isolasi/musnahkan bagian terinfeksi berat, kurangi kelembapan lingkungan, dan aplikasikan fungisida protektan/sistemik secara preventif.",
    },
    "leaf_mold": {
        "nama_id": "Kapang Daun (Leaf Mold)",
        "patogen": "Passalora fulva / Fulvia fulva (Jamur)",
        "tingkat": "Sedang",
        "gejala": "Bercak kuning pucat di permukaan atas daun disertai lapisan kapang beludru berwarna hijau zaitun hingga keunguan di bagian bawah daun.",
        "penanganan": "Tingkatkan ventilasi (terutama di greenhouse), kurangi kelembapan relatif di bawah 85%, dan gunakan fungisida sesuai anjuran.",
    },
    "mosaic_virus": {
        "nama_id": "Virus Mosaik Tomat (Tomato Mosaic Virus)",
        "patogen": "ToMV / TMV (Virus)",
        "tingkat": "Tinggi",
        "gejala": "Pola belang hijau terang dan hijau gelap (mosaik) pada helaian daun, kadang disertai distorsi bentuk daun menjadi sempit atau keriting.",
        "penanganan": "Cabut tanaman yang terinfeksi parah agar tidak menular, sterilkan alat potong dengan larutan sabun/disinfektan, dan kendalikan serangga vektor.",
    },
    "septoria_spot": {
        "nama_id": "Bercak Daun Septoria (Septoria Leaf Spot)",
        "patogen": "Septoria lycopersici (Jamur)",
        "tingkat": "Sedang – Tinggi",
        "gejala": "Banyak bercak bulat kecil berpusat abu-abu keputihan dengan tepi cokelat tua; titik hitam kecil (piknidia) sering tampak di tengah bercak.",
        "penanganan": "Bersihkan gulma dan sisa daun gugur, siram langsung ke tanah (bukan daun), dan lakukan penyemprotan fungisida berkala.",
    },
    "spotted_spider_mites": {
        "nama_id": "Tungau Laba-Laba (Two-Spotted Spider Mites)",
        "patogen": "Tetranychus urticae (Hama Tungau)",
        "tingkat": "Sedang",
        "gejala": "Bintik-bintik kecil kekuningan/perunggu (stippling) akibat isapan cairan sel daun, disertai jaring halus tipis di bawah daun pada serangan berat.",
        "penanganan": "Semprot bagian bawah daun dengan air bertekanan lembut, gunakan minyak nimba (neem oil) atau akarisida nabati/kimia secara tepat.",
    },
    "target_spot": {
        "nama_id": "Bercak Target (Target Spot)",
        "patogen": "Corynespora cassiicola (Jamur)",
        "tingkat": "Sedang – Tinggi",
        "gejala": "Bercak cokelat berukuran kecil hingga sedang dengan cincin konsentris halus dan tepi gelap yang dapat memicu gugurnya daun tua.",
        "penanganan": "Tingkatkan jarak tanam agar tajuk tidak terlalu rimbun, pangkas daun bawah, dan aplikasikan fungisida spektrum luas.",
    },
    "yellow_leaf_curl": {
        "nama_id": "Keriting Kuning (Tomato Yellow Leaf Curl Virus)",
        "patogen": "TYLCV — ditularkan kutu kebul Bemisia tabaci (Virus)",
        "tingkat": "Sangat Tinggi",
        "gejala": "Daun muda menguning di bagian tepi, menggulung ke atas berbentuk mangkuk (cupping), ukuran daun mengecil, dan pertumbuhan tanaman kerdil.",
        "penanganan": "Kendalikan kutu kebul (perangkap likat kuning / insektisida ramah lingkungan), pasang mulsa reflektif, dan cabut tanaman terinfeksi dini.",
    },
}


# ==============================================================================
# BUILD MODEL (RESNET-18 FROM SCRATCH — STRICT NON-MOBILENET)
# ==============================================================================
def build_inference_model(model_key: str, num_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
    return model


# ==============================================================================
# DISCOVERY & LOADER ARTEFAK `runs/`
# ==============================================================================
def discover_latest_run_dir(runs_dir: Path = RUNS_DIR) -> Optional[Path]:
    latest_ptr = runs_dir / "latest_run.json"
    if latest_ptr.exists():
        with open(latest_ptr, "r", encoding="utf-8") as f:
            info = json.load(f)
        candidate = runs_dir / info["run_folder"]
        if candidate.is_dir():
            return candidate

    if runs_dir.is_dir():
        candidates = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "run_metadata.json").exists()]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
    return None


def load_run_bundle(run_dir: Path) -> Dict[str, Any]:
    with open(run_dir / "run_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(run_dir / "dataset_summary.json", "r", encoding="utf-8") as f:
        dataset_summary = json.load(f)

    return {
        "run_dir": run_dir,
        "metadata": metadata,
        "dataset_summary": dataset_summary,
        "history_df": pd.read_csv(run_dir / "training_history.csv"),
        "cm_df": pd.read_csv(run_dir / "confusion_matrix.csv", index_col=0),
        "report_df": pd.read_csv(run_dir / "classification_report.csv", index_col=0),
        "summary_df": pd.read_csv(run_dir / "summary_metrics.csv"),
    }


def load_trained_model(run_dir: Path) -> Tuple[nn.Module, Dict[str, Any], torch.device]:
    with open(run_dir / "run_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_name = metadata.get("checkpoint_file", "Best.pt")
    ckpt_path = run_dir / ckpt_name
    if not ckpt_path.exists():
        for candidate_name in ("Best.pt", "best.pt", "best_resnet18.pth"):
            candidate = run_dir / candidate_name
            if candidate.exists():
                ckpt_path = candidate
                break
        else:
            pt_files = list(run_dir.glob("*.pt")) + list(run_dir.glob("*.pth"))
            if pt_files:
                ckpt_path = pt_files[0]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = build_inference_model(ckpt["model_key"], num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt, device


# ==============================================================================
# PREPROCESSING, PREDIKSI (+ TTA) & GRAD-CAM
# ==============================================================================
def preprocess_uploaded_image(img: Image.Image, center_square_crop: bool = False) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if center_square_crop:
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    return img


def predict_image(
    model: nn.Module,
    img: Image.Image,
    ckpt: Dict[str, Any],
    device: torch.device,
    use_tta: bool = True,
) -> Dict[str, Any]:
    input_size = int(ckpt.get("input_size", 224))
    mean = ckpt.get("norm_mean", ckpt.get("imagenet_mean", NORM_MEAN))
    std = ckpt.get("norm_std", ckpt.get("imagenet_std", NORM_STD))
    class_names: List[str] = ckpt["class_names"]

    base_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    views = [img]
    if use_tta:
        views.append(ImageOps.mirror(img))
        w, h = img.size
        mx, my = int(w * 0.06), int(h * 0.06)
        if w - 2 * mx >= 32 and h - 2 * my >= 32:
            views.append(img.crop((mx, my, w - mx, h - my)))

    batch = torch.stack([base_tf(v) for v in views]).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = F.softmax(logits, dim=1).mean(dim=0).cpu().numpy()

    ranked_indices = np.argsort(probs)[::-1]
    top_idx = int(ranked_indices[0])
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    top_predictions = [
        {
            "class_key": class_names[int(i)],
            "nama_id": DISEASE_INFO.get(class_names[int(i)], {}).get("nama_id", class_names[int(i)]),
            "probability": float(probs[int(i)]),
        }
        for i in ranked_indices
    ]

    return {
        "predicted_class": top_class,
        "confidence": top_conf,
        "top_predictions": top_predictions,
        "info": DISEASE_INFO.get(
            top_class,
            {"nama_id": top_class, "patogen": "-", "tingkat": "-", "gejala": "-", "penanganan": "-"},
        ),
    }


def generate_gradcam_overlay(
    model: nn.Module,
    img: Image.Image,
    ckpt: Dict[str, Any],
    device: torch.device,
    target_class_idx: Optional[int] = None,
    alpha: float = 0.42,
) -> Image.Image:
    input_size = int(ckpt.get("input_size", 224))
    mean = ckpt.get("norm_mean", ckpt.get("imagenet_mean", NORM_MEAN))
    std = ckpt.get("norm_std", ckpt.get("imagenet_std", NORM_STD))

    tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    input_tensor = tf(img).unsqueeze(0).to(device)

    target_layer = model.layer4[-1]
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    h_fwd = target_layer.register_forward_hook(lambda _m, _i, o: activations.append(o.detach()))
    h_bwd = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            if target_class_idx is None:
                target_class_idx = int(logits.argmax(dim=1).item())
            logits[0, target_class_idx].backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    act = activations[0]
    grad = gradients[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(img.height, img.width), mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()

    cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_np = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_np = np.zeros_like(cam_np)

    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    orig_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    blended = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0.0)
    return Image.fromarray(blended)


def list_test_sample_images(limit_per_class: int = 2) -> Dict[str, Path]:
    """Menyediakan sampel dari Test Set lokal jika cache dataset tersedia di perangkat."""
    test_dir = next((p for p in _TEST_DIR_CANDIDATES if p.is_dir()), None)
    if test_dir is None:
        return {}

    samples: Dict[str, Path] = {}
    counts: Dict[str, int] = {}
    for jpg in sorted(test_dir.glob("*.jpg")):
        prefix = jpg.name.split("-")[0]
        if counts.get(prefix, 0) < limit_per_class:
            counts[prefix] = counts.get(prefix, 0) + 1
            samples[f"{prefix} — {jpg.name[:34]}"] = jpg
    return samples


def capture_webcam_frame(camera_index: int = 0) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Mengambil 1 frame langsung dari webcam lokal via OpenCV sebagai fallback jika kamera browser diblokir."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    cap = None
    for backend in backends:
        candidate = cv2.VideoCapture(camera_index, backend)
        if candidate is not None and candidate.isOpened():
            cap = candidate
            break
        if candidate is not None:
            candidate.release()

    if cap is None:
        return (
            None,
            f"Webcam index {camera_index} tidak bisa dibuka. Pastikan tidak sedang dipakai aplikasi lain "
            "(Zoom/OBS/Camera) dan izin kamera Windows untuk aplikasi desktop aktif.",
        )

    try:
        frame = None
        # Buang beberapa frame awal agar auto-exposure webcam stabil
        for _ in range(5):
            ok, tmp = cap.read()
            if ok and tmp is not None:
                frame = tmp
        if frame is None:
            return None, "Webcam terbuka, tetapi gagal membaca frame gambar."
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), None
    finally:
        cap.release()
