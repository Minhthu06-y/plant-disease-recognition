"""Giao diện Streamlit demo nhận diện bệnh trên lá cây."""

from __future__ import annotations

import hashlib
import html
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_architectures import build_demo_model
from src.config import get_device
from src.gradcam import compute_gradcam
from src.preprocessing import resolve_norm_stats


APP_TITLE = "Nhận diện bệnh trên lá cây"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
HISTORY_DB = ROOT / "results" / "app_history.sqlite3"

# Mô hình đề xuất đứng đầu danh sách nên được chọn mặc định.
DEFAULT_MODEL = "06 · EfficientNet-B0 (đề xuất)"
MODEL_OPTIONS: dict[str, dict[str, Any]] = {
    "06 · EfficientNet-B0 (đề xuất)": {
        "use_processed_v2": True,
        "architecture": "efficientnet_b0",
        "norm_mode": "imagenet",
        "checkpoint": ROOT / "model" / "outputs" / "06_efficientnet-b0-tl-mixed-v3" / "06_efficientnet_b0_tl_mixed_v3.pth",
        "note": "Transfer learning trên dữ liệu mixed-v3. Được đánh giá tốt nhất, nên dùng khi không chắc.",
    },
    "01 · VGG-CNN Raw": {
        "use_processed_v2": False,
        "architecture": "vgg_cnn",
        "norm_mode": "imagenet",
        "checkpoint": ROOT / "model" / "outputs" / "01_vgg-cnn-raw" / "model_from_scratch.pth",
        "note": "Mô hình nền, chỉ học ảnh PlantVillage gốc.",
    },
    "02 · VGG-CNN Mixed V2": {
        "use_processed_v2": True,
        "architecture": "vgg_cnn",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "02_vgg-cnn-mixed-v2" / "vgg_cnn_mixed_v2.pth",
        "note": "Thêm ảnh ngoài thực địa vào dữ liệu train.",
    },
    "03 · VGG-CNN Focal": {
        "use_processed_v2": True,
        "architecture": "vgg_cnn",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "03_vgg-cnn-mixed-v2-bal-focal" / "vgg_cnn_mixed_v2_bal_focal.pth",
        "note": "Cân bằng lớp và dùng Focal loss.",
    },
    "04 · VGG-CNN-SE Mixed V2": {
        "use_processed_v2": True,
        "architecture": "vgg_cnn_se",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "04_vgg-cnn-se-mixed-v2" / "vgg_cnn_se_mixed_v2.pth",
        "note": "Mạng nhẹ có khối chú ý SE.",
    },
    "05 · VGG-CNN-SE Mixed V3": {
        "use_processed_v2": True,
        "architecture": "vgg_cnn_se",
        "norm_mode": "mixed_v3",
        "checkpoint": ROOT / "model" / "outputs" / "05_vgg-cnn-se-mixed-v3" / "05_vgg_cnn_se_mixed_v3.pth",
        "note": "Mạng SE nhẹ, train trên dữ liệu mixed-v3.",
    },
}

PLANT_NAMES = {"Pepper__bell": "Ớt chuông", "Potato": "Khoai tây", "Tomato": "Cà chua"}

# Thông tin tham khảo cho từng lớp: (tên tiếng Việt, tác nhân, dấu hiệu, việc nên làm)
LEAF_INFO: dict[str, tuple[str, str, str, str]] = {
    "Pepper__bell___Bacterial_spot": ("Đốm vi khuẩn", "Vi khuẩn Xanthomonas",
        "Đốm nhỏ sũng nước, sau chuyển nâu sẫm, có thể có viền vàng; lá nặng dễ rụng.",
        "Bỏ lá bệnh, tránh tưới lên lá, không làm vườn khi lá ướt, dùng hạt và cây giống sạch."),
    "Pepper__bell___healthy": ("Khỏe mạnh", "Không phát hiện bệnh",
        "Lá xanh đều, không có đốm hay biến dạng rõ.", "Tiếp tục tưới ở gốc và kiểm tra lá định kỳ."),
    "Potato___Early_blight": ("Đốm vòng (cháy sớm)", "Nấm Alternaria",
        "Đốm nâu có các vòng đồng tâm, thường bắt đầu ở lá già phía dưới.",
        "Cắt bỏ lá bệnh, bón phân cân đối, luân canh và dọn tàn dư sau vụ."),
    "Potato___Late_blight": ("Mốc sương (cháy muộn)", "Phytophthora infestans",
        "Mảng tối sũng nước lan nhanh, khi ẩm có lớp mốc trắng ở mặt dưới lá.",
        "Cách ly và tiêu hủy phần bệnh sớm, giữ tán thoáng. Bệnh lan rất nhanh nên hỏi cán bộ bảo vệ thực vật."),
    "Potato___healthy": ("Khỏe mạnh", "Không phát hiện bệnh",
        "Lá xanh đều, không có vết cháy hay đốm rõ.", "Theo dõi định kỳ, nhất là sau những ngày mưa ẩm."),
    "Tomato_Bacterial_spot": ("Đốm vi khuẩn", "Vi khuẩn Xanthomonas",
        "Nhiều đốm nhỏ sẫm màu, hay kèm quầng vàng.",
        "Bỏ lá bệnh, tránh tưới phun lên lá, khử trùng dụng cụ."),
    "Tomato_Early_blight": ("Đốm vòng (cháy sớm)", "Nấm Alternaria",
        "Đốm nâu vòng đồng tâm trên lá già, xung quanh vàng.",
        "Tỉa lá sát đất, phủ gốc để đất không bắn lên lá, luân canh."),
    "Tomato_Late_blight": ("Mốc sương (cháy muộn)", "Phytophthora infestans",
        "Mảng xanh xám đến nâu lan nhanh, mặt dưới có mốc trắng khi ẩm.",
        "Tiêu hủy phần bệnh, giãn tán, tránh để lá ướt qua đêm và hỏi cán bộ bảo vệ thực vật."),
    "Tomato_Leaf_Mold": ("Mốc lá", "Nấm Passalora fulva",
        "Mặt trên có mảng vàng nhạt, mặt dưới có mốc màu ô liu.",
        "Giảm ẩm, tăng thông gió (nhất là nhà màng), bỏ lá bệnh."),
    "Tomato_Septoria_leaf_spot": ("Đốm lá Septoria", "Nấm Septoria lycopersici",
        "Nhiều đốm tròn nhỏ, tâm xám nhạt, viền sẫm, thường từ lá dưới.",
        "Ngắt lá bệnh, tưới ở gốc, dọn tàn dư và luân canh."),
    "Tomato_Spider_mites_Two_spotted_spider_mite": ("Nhện đỏ hai chấm", "Tetranychus urticae (nhện hại)",
        "Lá lấm tấm vàng trắng, có tơ mịn ở mặt dưới.",
        "Soi mặt dưới lá, phun nước rửa trôi, giữ thiên địch; mật độ cao thì hỏi cán bộ kỹ thuật."),
    "Tomato__Target_Spot": ("Đốm mắt cua", "Nấm Corynespora cassiicola",
        "Đốm nâu có vòng như hồng tâm, có thể lan thành mảng.",
        "Tỉa cho thoáng, bỏ lá bệnh, hạn chế lá ướt lâu."),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": ("Xoăn vàng lá", "Virus, lây qua bọ phấn trắng",
        "Lá non nhỏ, cong lên, vàng mép; cây còi cọc.",
        "Nhổ bỏ cây bệnh, kiểm soát bọ phấn, che lưới và chọn giống kháng."),
    "Tomato__Tomato_mosaic_virus": ("Khảm lá", "Tomato mosaic virus",
        "Lá loang lổ xanh đậm nhạt, có thể nhăn hoặc biến dạng.",
        "Bỏ cây bệnh, rửa tay và khử trùng dụng cụ, dùng giống sạch bệnh."),
    "Tomato_healthy": ("Khỏe mạnh", "Không phát hiện bệnh",
        "Lá xanh đều, không có đốm, mốc hay xoăn rõ.", "Duy trì tưới ở gốc và quan sát cây thường xuyên."),
}


def _connect_db() -> sqlite3.Connection:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY_DB, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize_history() -> None:
    with closing(_connect_db()) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    image_blob BLOB NOT NULL,
                    checkpoint_name TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    top_predictions_json TEXT NOT NULL
                )
                """
            )


def _save_prediction(
    image_name: str,
    image_bytes: bytes,
    checkpoint_name: str,
    prediction: dict[str, Any],
) -> int:
    with closing(_connect_db()) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    created_at, image_name, image_sha256, image_blob, checkpoint_name,
                    predicted_label, confidence, inference_time_ms, top_predictions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                    image_name,
                    hashlib.sha256(image_bytes).hexdigest(),
                    sqlite3.Binary(image_bytes),
                    checkpoint_name,
                    prediction["predicted_label"],
                    float(prediction["confidence"]),
                    float(prediction["inference_time_ms"]),
                    json.dumps(prediction["top_k_predictions"], ensure_ascii=False),
                ),
            )
        return int(cursor.lastrowid)


def _load_history(limit: int = 30) -> list[sqlite3.Row]:
    with closing(_connect_db()) as connection:
        return list(
            connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        )


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def _get_model(
    checkpoint_path: str,
    summary_path: str,
    checkpoint_mtime_ns: int,
    summary_mtime_ns: int,
    architecture: str,
    num_classes: int,
):
    """Nạp state_dict thuần cùng metadata đặt cạnh checkpoint."""
    del checkpoint_mtime_ns, summary_mtime_ns  # Hai giá trị tham gia khóa cache.
    device = get_device()
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Checkpoint không phải state_dict hợp lệ: {checkpoint_path}")

    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    class_names = summary.get("class_names")
    if not isinstance(class_names, list) or len(class_names) != num_classes:
        raise ValueError(f"Danh sách lớp trong metadata không hợp lệ: {summary_path}")

    model = build_demo_model(architecture, num_classes)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), class_names, summary


def _model_bundle(model_label: str):
    spec = MODEL_OPTIONS[model_label]
    checkpoint_path = Path(spec["checkpoint"])
    summary_path = checkpoint_path.with_name("results_summary.json")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy metadata lớp: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    class_names = summary.get("class_names", [])
    if not class_names:
        raise ValueError(f"Metadata không có class_names: {summary_path}")
    model, class_names, summary = _get_model(
        str(checkpoint_path),
        str(summary_path),
        checkpoint_path.stat().st_mtime_ns,
        summary_path.stat().st_mtime_ns,
        spec["architecture"],
        len(class_names),
    )
    return model, class_names, summary, spec


def _label_parts(label: str) -> tuple[str, str]:
    label = label.strip()
    if label.startswith("Tomato_"):
        return "Tomato", label[len("Tomato_") :].lstrip("_")
    if "___" in label:
        return tuple(label.split("___", maxsplit=1))  # type: ignore[return-value]
    if "_" in label:
        return tuple(label.split("_", maxsplit=1))  # type: ignore[return-value]
    return label, ""


def _format_label(label: str) -> str:
    plant, condition = _label_parts(label)
    if label in LEAF_INFO:
        return f"{PLANT_NAMES[plant]} · {LEAF_INFO[label][0]}"
    plant = " ".join(plant.replace("_", " ").split())
    condition = " ".join(condition.replace("_", " ").split())
    return f"{plant} — {condition}" if condition else plant


def _prediction_status(label: str) -> tuple[str, str]:
    _, condition = _label_parts(label)
    if condition.casefold() == "healthy":
        return "Có vẻ khỏe mạnh", "Ảnh được xếp vào nhóm lá khỏe mạnh. Tiếp tục theo dõi cây."
    if condition:
        return "Có dấu hiệu cần kiểm tra", "Nên đối chiếu triệu chứng trên lá khác trước khi xử lý cây."
    return "Chưa xác định tình trạng", "Hãy kiểm tra lại tên lớp trong metadata của mô hình."


def _preview(image: np.ndarray | Image.Image) -> Image.Image:
    """Bản thu nhỏ chỉ để hiển thị, không đưa vào mô hình."""
    preview = Image.fromarray(image) if isinstance(image, np.ndarray) else image.copy()
    preview.thumbnail((960, 960), Image.Resampling.BILINEAR)
    return preview


def _preprocess_with_trace(
    rgb_image: Image.Image,
    norm_mode: str,
    use_processed_v2: bool,
    input_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, list[dict[str, Any]], list[float], list[float]]:
    """Tiền xử lý theo từng model và ghi lại ảnh các bước."""
    original = rgb_image.convert("RGB")
    source_size = original.size
    stages = [
        {"name": "Ảnh gốc", "image": _preview(original), "caption": f"Kích thước nguồn: {source_size[0]} × {source_size[1]} px"},
    ]
    target = (input_size[1], input_size[0])
    if use_processed_v2:
        filtered = cv2.bilateralFilter(np.asarray(original), d=5, sigmaColor=15, sigmaSpace=15)
        blurred = cv2.GaussianBlur(filtered, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(filtered, 1.35, blurred, -0.35, 0)
        resized = Image.fromarray(cv2.resize(sharpened, target, interpolation=cv2.INTER_AREA))
        stages += [
            {"name": "Bilateral Filter", "image": _preview(filtered), "caption": "d=5, sigmaColor=15, sigmaSpace=15"},
            {"name": "Unsharp Mask", "image": _preview(sharpened), "caption": "sigma=1.0, amount=0.35"},
        ]
        method = "INTER_AREA"
    else:
        resized = original.resize(target, Image.Resampling.BILINEAR)
        method = "Bilinear"
    mean, std = resolve_norm_stats(norm_mode=norm_mode)
    unit_rgb = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (unit_rgb - np.asarray(mean, dtype=np.float32)) / np.asarray(
        std, dtype=np.float32
    )
    tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)

    # Hai bước sau Resize có cùng màu khi hiển thị; caption ghi rõ thang giá trị
    # tensor để người xem phân biệt dữ liệu hiển thị với tensor đưa vào mạng.
    tensor_rgb = np.clip(unit_rgb * 255.0, 0, 255).astype(np.uint8)
    normalized_for_display = np.clip((normalized + 3.0) / 6.0 * 255.0, 0, 255).astype(
        np.uint8
    )
    stages += [
        {"name": "Resize", "image": resized, "caption": f"{method} → {input_size[1]} × {input_size[0]} px"},
        {"name": "ToTensor", "image": tensor_rgb, "caption": f"RGB float32, khoảng [{unit_rgb.min():.3f}, {unit_rgb.max():.3f}]"},
        {
            "name": "Normalize",
            "image": normalized_for_display,
            "caption": (
                f"mean={tuple(round(x, 4) for x in mean)}, "
                f"std={tuple(round(x, 4) for x in std)}; hiển thị tensor chuẩn hóa "
                f"qua thang [-3, 3] → [0, 255] (tensor đưa vào mạng giữ nguyên)"
            ),
        },
    ]
    return tensor, stages, list(mean), list(std)


def _run_prediction(
    rgb_image: Image.Image,
    model_label: str,
    model: torch.nn.Module,
    class_names: list[str],
    summary: dict[str, Any],
    spec: dict[str, Any],
    top_k: int = 3,
) -> dict[str, Any]:
    norm_mode = str(summary.get("norm_mode") or spec["norm_mode"])
    tensor, stages, mean, std = _preprocess_with_trace(
        rgb_image, norm_mode, spec["use_processed_v2"]
    )
    device = get_device()
    tensor = tensor.to(device)
    use_tta = bool(summary.get("use_tta", False))
    views = [tensor]
    view_names = ["Ảnh chuẩn"]
    if use_tta:
        views.extend([torch.flip(tensor, dims=[3]), torch.flip(tensor, dims=[2])])
        view_names.extend(["Lật ngang", "Lật dọc"])

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    with torch.inference_mode():
        probabilities = []
        for view in views:
            with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                probabilities.append(torch.softmax(model(view).float(), dim=1))
        final_probs = torch.stack(probabilities).mean(dim=0).squeeze(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    top_probs, top_indices = torch.topk(final_probs, k=min(top_k, len(class_names)))
    top_predictions = [
        {"label": class_names[int(index)], "probability_pct": round(float(prob) * 100, 2)}
        for prob, index in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist())
    ]

    tta_views = []
    if use_tta:
        resized = np.asarray(
            next(stage["image"] for stage in stages if stage["name"] == "Resize"), dtype=np.uint8
        )
        tta_views = [
            {"name": view_name, "image": np.ascontiguousarray(np.flip(resized, axis=axis)) if axis is not None else resized}
            for view_name, axis in zip(view_names, (None, 1, 0))
        ]

    # Grad-CAM tính trên ảnh chuẩn (không lật), theo lớp mà app dự đoán.
    architecture = spec["architecture"]
    if architecture == "efficientnet_b0":
        target = model.features[-1]
    elif architecture == "vgg_cnn_se":
        target = model.cnn_block_5[6]
    else:
        target = model.cnn_block_4[0]

    cam, _, _ = compute_gradcam(
        model, tensor, target_layer=target, class_index=int(top_indices[0])
    )
    base = np.asarray(
        next(s["image"] for s in stages if s["name"] == "Resize"), dtype=np.uint8
    )
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 0.58, heatmap, 0.42, 0)

    return {
        "gradcam": overlay,
        "predicted_label": top_predictions[0]["label"],
        "confidence": top_predictions[0]["probability_pct"],
        "top_k_predictions": top_predictions,
        "inference_time_ms": round(float(elapsed_ms), 3),
        "used_tta": use_tta,
        "preprocessing_stages": stages,
        "tta_views": tta_views,
        "normalization": {"mode": norm_mode, "mean": mean, "std": std},
        "model_name": model_label,
    }


def _display_prediction(prediction: dict[str, Any], show_steps: bool = True) -> None:
    label = prediction["predicted_label"]
    confidence = float(prediction["confidence"])
    status, advice = _prediction_status(label)
    healthy = _label_parts(label)[1].casefold() == "healthy"
    tone = "good" if healthy else "alert"
    st.markdown('<div class="section-heading">Nhận diện</div>', unsafe_allow_html=True)
    image_col, result_col = st.columns([0.9, 1.1], gap="large")
    image_col.image(
        prediction["preprocessing_stages"][0]["image"],
        caption="Ảnh đã phân tích",
        width="stretch",
    )
    result_col.markdown(
        f'<div class="verdict {tone}"><div class="result-status">{"🌿" if healthy else "🍂"} {status}</div>'
        f'<div class="result-disease">{html.escape(_format_label(label))}</div></div>',
        unsafe_allow_html=True,
    )
    metric_confidence, metric_time = result_col.columns(2)
    metric_confidence.metric("Độ tin cậy", f"{confidence:.2f}%")
    metric_time.metric("Thời gian", f"{prediction['inference_time_ms']:.2f} ms")
    result_col.caption(f"Mô hình: {prediction['model_name']}")

    if confidence < 60:
        st.warning(
            "Mô hình chưa chắc chắn về kết quả. Hãy chọn ảnh lá rõ nét, đủ sáng và "
            "chiếm phần lớn khung hình."
        )

    st.markdown('<div class="section-heading small-heading">Kết luận</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="leaf-card {tone}">{advice}</div>', unsafe_allow_html=True)
    info = LEAF_INFO.get(label)
    if info:
        cards = "".join(
            f'<div class="info-tile shade-{index}"><b>{title}</b><span>{text}</span></div>'
            for index, (title, text) in enumerate(
                zip(("🔬 Tác nhân", "🔍 Dấu hiệu nhận biết", "🪴 Việc nên làm"), info[1:]), start=1
            )
        )
        st.markdown(f'<div class="info-grid">{cards}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading small-heading">Các khả năng hàng đầu</div>',
        unsafe_allow_html=True,
    )
    bars = ""
    for rank, item in enumerate(prediction["top_k_predictions"], start=1):
        probability = float(item["probability_pct"])
        bars += (
            f'<div class="rank-row"><span>{html.escape(_format_label(item["label"]))}</span>'
            f'<b>{probability:.2f}%</b></div><div class="rank-track">'
            f'<div class="rank-fill shade-{min(rank, 3)}" style="width:{min(max(probability, 0), 100):.2f}%"></div></div>'
        )
    st.markdown(bars, unsafe_allow_html=True)

    if show_steps:
        st.markdown(
            '<div class="section-heading small-heading">Ảnh trung gian qua từng bước xử lý</div>',
            unsafe_allow_html=True,
        )
        stages = prediction["preprocessing_stages"]
        for start in range(0, len(stages), 3):
            for col, stage in zip(st.columns(3), stages[start : start + 3]):
                col.image(stage["image"], caption=stage["name"], width="stretch")
                col.caption(stage["caption"])
        if prediction["used_tta"]:
            with st.expander("Các góc nhìn TTA dùng để gộp dự đoán"):
                tta_cols = st.columns(len(prediction["tta_views"]))
                for col, view in zip(tta_cols, prediction["tta_views"]):
                    col.image(view["image"], caption=view["name"], width="stretch")

    st.markdown(
        '<div class="section-heading small-heading">Vùng mô hình chú ý (Grad-CAM)</div>',
        unsafe_allow_html=True,
    )
    st.image(prediction["gradcam"], width=420)
    st.caption("Màu đỏ là vùng ảnh hưởng nhiều đến kết quả, không phải ranh giới vết bệnh.")

    st.caption(
        "Đây là dự đoán tự động của mô hình; xác suất softmax không thay thế đánh giá chuyên môn."
    )


@st.dialog("🌿 Kết quả phân tích lá", width="large")
def _result_dialog(prediction: dict[str, Any]) -> None:
    _display_prediction(prediction)


def _render_history() -> None:
    history = _load_history()
    st.markdown('<div class="section-heading">Lịch sử chẩn đoán</div>', unsafe_allow_html=True)
    st.write("Xem lại ảnh, kết quả và các khả năng mô hình đã nhận diện trước đó.")
    if not history:
        st.info("Chưa có lần nhận dạng nào. Tải ảnh lá lên hoặc chụp bằng camera để bắt đầu.")
        return
    for row in history:
        with st.expander(
            f"🌿 {_format_label(row['predicted_label'])} · {row['confidence']:.2f}% · "
            f"{row['created_at']} · {row['image_name']}"
        ):
            image_col, details_col = st.columns([0.8, 1.2], gap="large")
            image_col.image(bytes(row["image_blob"]), width="stretch")
            details_col.markdown(f"**{_prediction_status(row['predicted_label'])[0]}**")
            details_col.subheader(_format_label(row["predicted_label"]))
            details_col.write(f"Mô hình: {row['checkpoint_name']}")
            details_col.write(f"Thời gian suy luận: {row['inference_time_ms']:.2f} ms")
            details_col.write("Các khả năng hàng đầu:")
            for item in json.loads(row["top_predictions_json"]):
                details_col.write(
                    f"{_format_label(item['label'])}: {item['probability_pct']:.2f}%"
                )


def _history_count() -> int:
    with closing(_connect_db()) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


def _analyze_single_upload(
    uploaded_file,
    model_label: str,
    model: torch.nn.Module,
    class_names: list[str],
    summary: dict[str, Any],
    spec: dict[str, Any],
    source: str,
) -> None:
    image_bytes = uploaded_file.getvalue()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        st.error("Ảnh vượt quá giới hạn 10 MB.")
        return
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
            rgb_image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Không đọc được ảnh này. Hãy chọn một tệp JPG, PNG hoặc WEBP hợp lệ.")
        return

    content_hash = hashlib.sha256(image_bytes + str(spec["checkpoint"]).encode()).hexdigest()
    result_key = f"single_result_{source}"
    st.image(rgb_image, caption=uploaded_file.name, width=420)
    open_dialog = False
    if st.button("Phân tích ảnh", type="primary", key=f"analyze_{source}"):
        try:
            with st.spinner("Đang phân tích ảnh..."):
                prediction = _run_prediction(
                    rgb_image, model_label, model, class_names, summary, spec
                )
                history_id = _save_prediction(
                    uploaded_file.name, image_bytes, Path(spec["checkpoint"]).name, prediction
                )
            st.session_state[result_key] = {
                "content_hash": content_hash,
                "prediction": prediction,
                "history_id": history_id,
            }
            open_dialog = True
        except (ValueError, FileNotFoundError, OSError, RuntimeError, sqlite3.Error) as exc:
            st.error(f"Không thể phân tích ảnh: {exc}")

    latest = st.session_state.get(result_key)
    if latest and latest["content_hash"] == content_hash:
        st.divider()
        _display_prediction(latest["prediction"])
        st.caption(f"Đã lưu vào lịch sử · lượt #{latest['history_id']}")
        if st.button("Mở lại cửa sổ kết quả", key=f"reopen_{source}"):
            open_dialog = True
        if open_dialog:
            _result_dialog(latest["prediction"])


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --green: #72aa79;
            --green-dark: #4c8a59;
            --green-deep: #2f6b42;
            --tint-1: rgba(114, 170, 121, .09);
            --tint-2: rgba(114, 170, 121, .17);
            --tint-3: rgba(114, 170, 121, .28);
            --line: rgba(114, 170, 121, .34);
            --amber: rgba(222, 150, 62, .16);
        }
        html, body, [class*="css"], button, input, textarea {
            font-family: Arial, "Segoe UI", sans-serif !important;
        }
        .stApp {
            background-image:
                radial-gradient(ellipse at 90% 0%, var(--tint-3) 0, transparent 34%),
                radial-gradient(ellipse at 0% 45%, var(--tint-2) 0, transparent 30%),
                radial-gradient(ellipse at 80% 100%, var(--tint-2) 0, transparent 35%);
        }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1120px; padding-top: 3.2rem; padding-bottom: 3rem; }
        .topnav {
            display: flex; align-items: center; justify-content: space-between;
            gap: .6rem; flex-wrap: wrap; min-height: 3.5rem; padding: .3rem 0 .9rem;
            border-bottom: 2px dashed var(--line); margin-bottom: 1.2rem;
        }
        .brand { font-size: 1.2rem; font-weight: 700; }
        .brand-mark {
            display: inline-flex; width: 2.3rem; height: 2.3rem; align-items: center;
            justify-content: center; margin-right: .55rem; border-radius: 50% 8px 50% 50%;
            background: linear-gradient(135deg, var(--tint-3), var(--tint-1));
        }
        .top-pill {
            border: 1px solid var(--line); border-radius: 999px; padding: .45rem .9rem;
            background: var(--tint-2); font-size: .9rem;
        }
        .hero {
            position: relative; overflow: hidden; padding: 1.6rem 1.7rem; margin-bottom: 1.3rem;
            border-radius: 1.4rem 1.4rem 1.4rem .3rem;
            background: linear-gradient(115deg, #24573a 0%, #3f7f50 62%, #72aa79 100%);
        }
        .hero::after {
            content: "🍃  🌿\\A      🍃"; white-space: pre; position: absolute; right: 1.4rem;
            top: .8rem; font-size: 2.4rem; line-height: 1.3; opacity: .55;
        }
        .hero .welcome { color: #fff; font-size: clamp(1.7rem, 3.4vw, 2.5rem); font-weight: 750; line-height: 1.2; }
        .hero .intro-copy { color: #eaf7ec; max-width: 640px; margin-top: .45rem; font-size: 1.02rem; }
        .section-heading {
            margin: 1.2rem 0 .6rem; padding-left: .7rem; border-left: 5px solid var(--green);
            font-size: 1.35rem; font-weight: 700;
        }
        .small-heading { margin-top: 1.6rem; font-size: 1.12rem; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid var(--line); }
        [data-testid="stTabs"] [data-baseweb="tab"] {
            height: 2.8rem; padding: 0 1.1rem; border-radius: 999px 999px 0 0; background: var(--tint-1);
        }
        [data-testid="stTabs"] [aria-selected="true"] { background: var(--tint-3); font-weight: 700; }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 8rem; border: 2px dashed var(--green); border-radius: 1.1rem; background: var(--tint-1);
        }
        [data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img { border-radius: 1.1rem; }
        div.stButton > button {
            min-height: 2.7rem; padding: 0 1.3rem; border: 0; border-radius: 999px;
            background: linear-gradient(135deg, var(--green-dark), var(--green-deep));
            color: #fff; font-weight: 650;
        }
        div.stButton > button p { color: #fff; }
        div.stButton > button:hover { border: 0; color: #fff; filter: brightness(1.12); }
        div.stButton > button:focus-visible { outline: 3px solid var(--green); outline-offset: 2px; }
        .model-note, .tips {
            border: 1px solid var(--line); border-radius: 1rem; background: var(--tint-1);
            padding: .85rem 1rem; margin-bottom: .6rem;
        }
        .tips { background: linear-gradient(160deg, var(--tint-2), var(--tint-1)); }
        .tips div { padding: .25rem 0; }
        .chip { display: inline-block; margin: .5rem .4rem 0 0; padding: .2rem .7rem;
                border-radius: 999px; background: var(--tint-3); font-size: .85rem; }
        [data-testid="stMetric"] {
            padding: .7rem .9rem; border: 1px solid var(--line); border-radius: 1rem; background: var(--tint-1);
        }
        .verdict, .leaf-card { border-radius: 1rem; padding: .9rem 1.1rem; margin-bottom: .7rem; }
        .good { background: var(--tint-2); border: 1px solid var(--line); border-left: 7px solid var(--green); }
        .alert { background: var(--amber); border: 1px solid rgba(222,150,62,.4); border-left: 7px solid #d9923c; }
        .result-status { font-size: .95rem; font-weight: 700; }
        .result-disease { margin-top: .3rem; font-size: 1.6rem; font-weight: 750; line-height: 1.25; }
        .info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .7rem; }
        .info-tile { border-radius: 1rem; padding: .85rem 1rem; border: 1px solid var(--line); }
        .info-tile b { display: block; margin-bottom: .35rem; }
        .info-tile.shade-1 { background: var(--tint-1); }
        .info-tile.shade-2 { background: var(--tint-2); }
        .info-tile.shade-3 { background: var(--tint-3); }
        .rank-row { display: flex; justify-content: space-between; gap: 1rem; margin-top: .55rem; }
        .rank-track { height: .7rem; border-radius: 999px; background: var(--tint-2); overflow: hidden; }
        .rank-fill { height: 100%; border-radius: 999px; }
        .rank-fill.shade-1 { background: linear-gradient(90deg, var(--green), var(--green-deep)); }
        .rank-fill.shade-2 { background: var(--green); }
        .rank-fill.shade-3 { background: #a8d2ad; }
        [data-testid="stExpander"] { margin: .45rem 0; border: 1px solid var(--line); border-radius: 1rem; background: var(--tint-1); }
        hr { border-color: var(--line); }
        @media (max-width: 700px) {
            .block-container { padding: 3rem .8rem 2rem; }
            .hero::after { display: none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_input_tips(source: str) -> None:
    tips = ("• Lấy nét rõ trên lá",
            "• Ánh sáng đều, tránh bóng gắt",
            "• Để lá chiếm phần lớn khung hình",
            "• Tránh nhiều lá che khuất nhau")
    st.markdown(
        '<div class="tips"><b>Gợi ý để kết quả tốt hơn</b>'
        + "".join(f"<div>{tip}</div>" for tip in tips) + "</div>",
        unsafe_allow_html=True,
    )
    if source == "camera":
        st.caption("Cho phép trình duyệt truy cập camera khi được hỏi.")


def _score_chips(summary: dict[str, Any]) -> str:
    """Tạo hai nhãn F1 cho mọi mô hình, dù tên khóa trong JSON khác nhau."""
    # Mô hình 01 chỉ lưu F1 PlantVillage ở khóa "test_macro_f1".
    plantvillage = summary.get("test_plantvillage") or {"macro_f1": summary.get("test_macro_f1")}
    # 05, 06 dùng "test_outdoor"; 01-04 dùng "test_plantdoc".
    outdoor = summary.get("test_outdoor") or summary.get("test_plantdoc")

    chips = ""
    for title, result in (("F1 PlantVillage", plantvillage), ("F1 ngoài thực địa", outdoor)):
        score = result.get("macro_f1") if isinstance(result, dict) else None
        value = f"{score:.1%}" if score is not None else "chưa có số liệu"
        chips += f'<span class="chip">{title}: {value}</span>'
    return chips


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🌿", layout="wide")
    _inject_styles()
    _initialize_history()

    available_models = {
        label: spec
        for label, spec in MODEL_OPTIONS.items()
        if Path(spec["checkpoint"]).is_file()
        and Path(spec["checkpoint"]).with_name("results_summary.json").is_file()
    }
    if not available_models:
        expected = "\n".join(f"- `{spec['checkpoint'].relative_to(ROOT)}`" for spec in MODEL_OPTIONS.values())
        st.error(f"Không tìm thấy checkpoint cùng metadata. Các đường dẫn đã kiểm tra:\n{expected}")
        st.stop()

    st.markdown(
        '<div class="topnav"><div class="brand"><span class="brand-mark">🌿</span>'
        f'Plant Disease Recognition</div><div class="top-pill">{_history_count()} lượt đã lưu</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero"><div class="welcome">Nhận diện bệnh trên lá cây</div>'
        '<div class="intro-copy">Tải ảnh hoặc chụp bằng camera để biết lá có dấu hiệu gì '
        'và nên làm gì tiếp theo.</div></div>',
        unsafe_allow_html=True,
    )
    diagnosis_tab, history_tab = st.tabs(["🌱  Chẩn đoán mới", "◷  Lịch sử"])

    with diagnosis_tab:
        st.markdown('<div class="section-heading">Tải nội dung để bắt đầu</div>', unsafe_allow_html=True)
        st.write("Chọn mô hình và nguồn đầu vào cần phân tích.")
        settings_col, source_col = st.columns([1, 1.3], gap="large")
        with settings_col:
            selected_model = st.selectbox(
                "Mô hình nhận dạng",
                list(available_models),
                index=(
                    list(available_models).index(DEFAULT_MODEL)
                    if DEFAULT_MODEL in available_models
                    else 0
                ),
            )
        with source_col:
            source = st.radio(
                "Nguồn đầu vào",
                ["Tải ảnh", "Camera"],
                horizontal=True,
            )

        try:
            model, class_names, summary, spec = _model_bundle(selected_model)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f"Không thể nạp mô hình: {exc}")
            st.stop()
        chips = _score_chips(summary)
        settings_col.markdown(
            f'<div class="model-note">{spec["note"]}<br>{chips}</div>', unsafe_allow_html=True
        )
        st.caption(
            f"Thiết bị: {get_device()} · {len(class_names)} lớp · "
            f"Chuẩn hóa: {summary.get('norm_mode', spec['norm_mode'])}"
        )

        if source == "Tải ảnh":
            upload_col, tips_col = st.columns([1.25, 0.75], gap="large")
            with upload_col:
                upload = st.file_uploader(
                    "Tải ảnh lá cây",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="image_upload",
                    help="Dung lượng tối đa 10 MB.",
                )
            with tips_col:
                _render_input_tips("image")
            if upload is not None:
                _analyze_single_upload(
                    upload, selected_model, model, class_names, summary, spec, "upload"
                )

        else:
            camera_col, tips_col = st.columns([1.25, 0.75], gap="large")
            with camera_col:
                capture = st.camera_input("Chụp ảnh lá cây bằng camera")
            with tips_col:
                _render_input_tips("camera")
            if capture is not None:
                _analyze_single_upload(
                    capture, selected_model, model, class_names, summary, spec, "camera"
                )

    with history_tab:
        _render_history()

    st.markdown(
        '<div style="text-align:center;opacity:.65;padding-top:2rem">'
        '🌱 Plant Disease Recognition · Kết quả chỉ để tham khảo</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()