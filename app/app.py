"""Giao diện Streamlit demo nhận diện bệnh trên lá cây."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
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
from src.preprocessing import resolve_norm_stats


APP_TITLE = "Nhận diện bệnh trên lá cây"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
HISTORY_DB = ROOT / "results" / "app_history.sqlite3"

# Đường dẫn khớp với các thư mục và checkpoint đang có trong model/outputs.
MODEL_OPTIONS: dict[str, dict[str, Any]] = {
    "VGG-CNN Raw": {
        "architecture": "vgg_cnn",
        "norm_mode": "imagenet",
        "checkpoint": ROOT / "model" / "outputs" / "01_vgg-cnn-raw" / "model_from_scratch.pth",
    },
    "VGG-CNN Mixed V2": {
        "architecture": "vgg_cnn",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "02_vgg-cnn-mixed-v2" / "vgg_cnn_mixed_v2.pth",
    },
    "VGG-CNN Mixed V2 Balanced Focal": {
        "architecture": "vgg_cnn",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "03_vgg-cnn-mixed-v2-bal-focal" / "vgg_cnn_mixed_v2_bal_focal.pth",
    },
    "VGG-CNN SE Mixed V2": {
        "architecture": "vgg_cnn_se",
        "norm_mode": "mixed_v2",
        "checkpoint": ROOT / "model" / "outputs" / "04_vgg-cnn-se-mixed-v2" / "vgg_cnn_se_mixed_v2.pth",
    },
    "VGG16 TL Mixed V2": {
        "architecture": "vgg16_bn",
        "norm_mode": "imagenet",
        "checkpoint": ROOT / "model" / "outputs" / "05_vgg16-tl-mixed-v2" / "vgg16_tl_mixed_v2.pth",
    },
    "VGG16 TL Mixed V3 TTA": {
        "architecture": "vgg16_bn",
        "norm_mode": "imagenet",
        "checkpoint": ROOT / "model" / "outputs" / "06_vgg16-tl-mixed-v3-tta" / "vgg16_tl_mixed_v3_tta.pth",
    },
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


def _preprocess_with_trace(
    rgb_image: Image.Image,
    norm_mode: str,
    input_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, list[dict[str, Any]], list[float], list[float]]:
    """Thực hiện đúng Resize -> ToTensor -> Normalize và ghi lại ảnh các bước."""
    original = rgb_image.convert("RGB")
    source_size = original.size
    resized = original.resize(
        (input_size[1], input_size[0]), Image.Resampling.BILINEAR
    )
    original_preview = original.copy()
    original_preview.thumbnail((960, 960), Image.Resampling.BILINEAR)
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
    stages = [
        {"name": "Ảnh gốc", "image": original_preview, "caption": f"Kích thước nguồn: {source_size[0]} × {source_size[1]} px"},
        {"name": "Resize", "image": resized, "caption": f"Bilinear → {input_size[1]} × {input_size[0]} px"},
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
    tensor, stages, mean, std = _preprocess_with_trace(rgb_image, norm_mode)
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
        resized = np.asarray(stages[1]["image"], dtype=np.uint8)
        tta_views = [
            {"name": view_name, "image": np.ascontiguousarray(np.flip(resized, axis=axis)) if axis is not None else resized}
            for view_name, axis in zip(view_names, (None, 1, 0))
        ]

    return {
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
    st.markdown('<div class="section-heading">Kết quả chẩn đoán</div>', unsafe_allow_html=True)
    image_col, result_col = st.columns([0.9, 1.1], gap="large")
    image_col.image(
        prediction["preprocessing_stages"][0]["image"],
        caption="Ảnh đã phân tích",
        width="stretch",
    )
    result_col.markdown(
        f'<div class="result-status">{status}</div>'
        f'<div class="result-disease">{_format_label(label)}</div>',
        unsafe_allow_html=True,
    )
    metric_confidence, metric_time = result_col.columns(2)
    metric_confidence.metric("Độ tin cậy", f"{confidence:.2f}%")
    metric_time.metric("Thời gian", f"{prediction['inference_time_ms']:.2f} ms")
    result_col.markdown("**Thông tin thêm**")
    result_col.write(advice)

    if confidence < 60:
        st.warning(
            "Mô hình chưa chắc chắn về kết quả. Hãy chọn ảnh lá rõ nét, đủ sáng và "
            "chiếm phần lớn khung hình."
        )

    st.markdown(
        '<div class="section-heading small-heading">Các khả năng hàng đầu</div>',
        unsafe_allow_html=True,
    )
    for item in prediction["top_k_predictions"]:
        probability = float(item["probability_pct"])
        st.write(f"{_format_label(item['label'])} — {probability:.2f}%")
        st.progress(min(max(probability / 100.0, 0.0), 1.0))

    if show_steps:
        st.markdown(
            '<div class="section-heading small-heading">Ảnh trung gian qua từng bước xử lý</div>',
            unsafe_allow_html=True,
        )
        stage_cols = st.columns(len(prediction["preprocessing_stages"]))
        for col, stage in zip(stage_cols, prediction["preprocessing_stages"]):
            col.image(stage["image"], caption=stage["name"], width="stretch")
            col.caption(stage["caption"])
        if prediction["used_tta"]:
            with st.expander("Các góc nhìn TTA dùng để gộp dự đoán"):
                tta_cols = st.columns(len(prediction["tta_views"]))
                for col, view in zip(tta_cols, prediction["tta_views"]):
                    col.image(view["image"], caption=view["name"], width="stretch")

    st.caption(
        "Đây là dự đoán tự động của mô hình; xác suất softmax không thay thế đánh giá chuyên môn."
    )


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


def _video_frames(
    video_bytes: bytes,
    suffix: str,
    frame_stride: int,
    max_frames: int,
):
    """Đọc video theo khoảng khung hình, tránh giải mã toàn bộ vào RAM."""
    temp_path: Path | None = None
    capture: cv2.VideoCapture | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(video_bytes)
            temp_path = Path(temp_file.name)
        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            raise ValueError("Không mở được video. Hãy thử tệp MP4 hoặc định dạng video phổ biến khác.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps if np.isfinite(fps) and fps > 0 else 25.0
        frame_number = 0
        sampled = 0
        while sampled < max_frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if frame_number % frame_stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                yield frame_number, frame_number / fps, Image.fromarray(frame_rgb)
                sampled += 1
            frame_number += 1
    finally:
        if capture is not None:
            capture.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _analyze_video(
    video_bytes: bytes,
    suffix: str,
    frame_stride: int,
    max_frames: int,
    model_label: str,
    model: torch.nn.Module,
    class_names: list[str],
    summary: dict[str, Any],
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    frames = []
    progress = st.progress(0, text="Đang lấy mẫu và phân tích khung hình...")
    for frame_number, timestamp, image in _video_frames(
        video_bytes, suffix, frame_stride, max_frames
    ):
        prediction = _run_prediction(
            image, model_label, model, class_names, summary, spec
        )
        frame_preview = image.copy()
        frame_preview.thumbnail((960, 960), Image.Resampling.BILINEAR)
        frames.append(
            {
                "frame_number": frame_number,
                "timestamp": timestamp,
                "image": frame_preview,
                "prediction": prediction,
            }
        )
        progress.progress(
            min(len(frames) / max_frames, 1.0),
            text=f"Đã phân tích {len(frames)} khung hình...",
        )
    progress.empty()
    return frames


def _render_video_results(frames: list[dict[str, Any]], video_name: str) -> None:
    if not frames:
        st.warning("Không đọc được khung hình nào từ video.")
        return

    from collections import Counter

    labels = [frame["prediction"]["predicted_label"] for frame in frames]
    common_label, common_count = Counter(labels).most_common(1)[0]
    st.markdown("### Kết quả video")
    summary_cols = st.columns(3)
    summary_cols[0].metric("Khung hình đã phân tích", len(frames))
    summary_cols[1].metric("Nhãn xuất hiện nhiều nhất", _format_label(common_label))
    summary_cols[2].metric("Tỷ lệ khung hình", f"{common_count / len(frames):.1%}")
    st.caption(
        f"Video: {video_name}. Kết quả video được tổng hợp từ các khung hình đã lấy mẫu; "
        "đây không phải dự đoán cho từng pixel hay từng cây trong khung hình."
    )

    table_rows = [
        {
            "Thời điểm (giây)": round(frame["timestamp"], 2),
            "Khung hình": frame["frame_number"],
            "Dự đoán": _format_label(frame["prediction"]["predicted_label"]),
            "Độ tin cậy (%)": frame["prediction"]["confidence"],
        }
        for frame in frames
    ]
    st.dataframe(table_rows, hide_index=True, width="stretch")

    selected_index = st.selectbox(
        "Chọn khung hình để xem kết quả và các bước xử lý",
        range(len(frames)),
        format_func=lambda index: (
            f"{frames[index]['timestamp']:.2f} giây · "
            f"{_format_label(frames[index]['prediction']['predicted_label'])}"
        ),
        key="video_frame_selection",
    )
    selected = frames[selected_index]
    st.image(selected["image"], caption=f"Khung hình tại {selected['timestamp']:.2f} giây", width=500)
    _display_prediction(selected["prediction"])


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
        except (ValueError, FileNotFoundError, OSError, RuntimeError, sqlite3.Error) as exc:
            st.error(f"Không thể phân tích ảnh: {exc}")

    latest = st.session_state.get(result_key)
    if latest and latest["content_hash"] == content_hash:
        st.divider()
        _display_prediction(latest["prediction"])
        st.caption(f"Đã lưu vào lịch sử · lượt #{latest['history_id']}")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --paper: #ffffff;
            --canvas: #f2faf3;
            --ink: #26372d;
            --muted: #6c8072;
            --green: #72aa79;
            --green-dark: #568f63;
            --green-light: #e3f4e6;
            --line: #dcecdf;
            font-family: Arial, "Segoe UI", sans-serif;
        }
        html, body, [class*="css"], button, input, textarea {
            font-family: Arial, "Segoe UI", sans-serif !important;
        }
        .stApp {
            background: radial-gradient(ellipse at 88% 3%, #e5f6e8 0, transparent 32%), var(--canvas);
            color: var(--ink);
        }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1120px; padding-top: 1.1rem; padding-bottom: 3rem; }
        h1, h2, h3, p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
            color: var(--ink);
            font-family: Arial, "Segoe UI", sans-serif;
        }
        .topnav {
            display: flex;
            align-items: center;
            justify-content: space-between;
            min-height: 3.5rem;
            padding: .3rem 0 .9rem;
            border-bottom: 1px solid var(--line);
            margin-bottom: 1.6rem;
        }
        .brand { color: var(--ink); font-size: 1.2rem; font-weight: 700; }
        .brand-mark {
            display: inline-flex;
            width: 2rem;
            height: 2rem;
            align-items: center;
            justify-content: center;
            margin-right: .45rem;
            border-radius: .7rem;
            background: var(--green-light);
        }
        .top-pill {
            border: 1px solid #cde6d1;
            border-radius: 999px;
            padding: .45rem .8rem;
            color: #527c59;
            background: #f8fff8;
            font-size: .9rem;
        }
        .welcome {
            margin: .7rem 0 .35rem;
            color: var(--ink);
            font-size: clamp(1.8rem, 3.4vw, 2.7rem);
            font-weight: 750;
            line-height: 1.15;
        }
        .intro-copy { max-width: 760px; margin-bottom: 1.4rem; color: var(--muted); font-size: 1.05rem; }
        .section-heading { margin: 1.2rem 0 .4rem; color: var(--ink); font-size: 1.4rem; font-weight: 700; }
        .small-heading { margin-top: 1.8rem; font-size: 1.15rem; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid var(--line); }
        [data-testid="stTabs"] [data-baseweb="tab"] {
            height: 2.8rem;
            padding: 0 1rem;
            border-radius: .6rem .6rem 0 0;
            color: var(--muted);
        }
        [data-testid="stTabs"] [aria-selected="true"] { background: var(--green-light); color: #416c49; }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 8rem;
            border: 1px dashed #a8d2ad;
            border-radius: .9rem;
            background: #fbfffb;
        }
        div.stButton > button {
            min-height: 2.6rem;
            border: 0;
            border-radius: .65rem;
            background: #6ba878;
            color: white;
            font-weight: 650;
        }
        div.stButton > button:hover { border: 0; background: var(--green-dark); color: white; }
        [data-testid="stMetric"] {
            padding: .7rem .9rem;
            border: 1px solid var(--line);
            border-radius: .8rem;
            background: var(--paper);
        }
        .result-status { color: var(--green-dark); font-size: .82rem; font-weight: 750; letter-spacing: .04em; text-transform: uppercase; }
        .result-disease { margin: .35rem 0 .9rem; color: var(--ink); font-size: 1.65rem; font-weight: 700; }
        [data-testid="stExpander"] { margin: .45rem 0; border: 1px solid var(--line); border-radius: .85rem; background: var(--paper); }
        [data-testid="stProgress"] > div > div { background: var(--green); }
        hr { border-color: var(--line); }
        @media (max-width: 700px) { .block-container { padding: 1rem .8rem 2rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_input_tips(source: str) -> None:
    st.markdown("#### Gợi ý để kết quả tốt hơn")
    st.markdown(
        "- Lấy nét rõ trên lá\n"
        "- Dùng ánh sáng đều, tránh bóng gắt\n"
        "- Để lá chiếm phần lớn khung hình\n"
        "- Tránh nhiều lá che khuất nhau"
    )
    if source == "video":
        st.caption("Video được phân tích bằng cách lấy mẫu một số khung hình.")
    elif source == "camera":
        st.caption("Cho phép trình duyệt truy cập camera khi được hỏi.")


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
    st.markdown('<div class="welcome">Nhận diện bệnh trên lá cây</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro-copy">Tải ảnh, chụp bằng camera hoặc chọn video để xem dự đoán, '
        'độ tin cậy và ảnh trung gian qua từng bước xử lý.</div>',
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
                    list(available_models).index("VGG16 TL Mixed V3 TTA")
                    if "VGG16 TL Mixed V3 TTA" in available_models
                    else 0
                ),
            )
        with source_col:
            source = st.radio(
                "Nguồn đầu vào",
                ["Tải ảnh", "Camera", "Tải video"],
                horizontal=True,
            )

        try:
            model, class_names, summary, spec = _model_bundle(selected_model)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f"Không thể nạp mô hình: {exc}")
            st.stop()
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

        elif source == "Camera":
            camera_col, tips_col = st.columns([1.25, 0.75], gap="large")
            with camera_col:
                capture = st.camera_input("Chụp ảnh lá cây bằng camera")
            with tips_col:
                _render_input_tips("camera")
            if capture is not None:
                _analyze_single_upload(
                    capture, selected_model, model, class_names, summary, spec, "camera"
                )

        else:
            video_col, tips_col = st.columns([1.25, 0.75], gap="large")
            with video_col:
                video = st.file_uploader(
                    "Tải video lá cây",
                    type=["mp4", "mov", "avi", "mkv", "webm"],
                    key="video_upload",
                    help="Dung lượng tối đa 200 MB. Ứng dụng phân tích khung hình được lấy mẫu.",
                )
            with tips_col:
                _render_input_tips("video")
            if video is not None:
                video_bytes = video.getvalue()
                if len(video_bytes) > MAX_VIDEO_BYTES:
                    st.error("Video vượt quá giới hạn 200 MB.")
                else:
                    stride_col, max_col = st.columns(2)
                    frame_stride = stride_col.slider(
                        "Lấy một khung hình sau mỗi N khung",
                        min_value=1,
                        max_value=30,
                        value=5,
                    )
                    max_frames = max_col.slider(
                        "Số khung hình phân tích tối đa",
                        min_value=5,
                        max_value=60,
                        value=20,
                    )
                    content_hash = hashlib.sha256(
                        video_bytes
                        + str(spec["checkpoint"]).encode()
                        + f"{frame_stride}:{max_frames}".encode()
                    ).hexdigest()
                    result_key = "latest_video_result"
                    if st.button("Phân tích video", type="primary"):
                        try:
                            suffix = Path(video.name).suffix.lower() or ".mp4"
                            frames = _analyze_video(
                                video_bytes,
                                suffix,
                                frame_stride,
                                max_frames,
                                selected_model,
                                model,
                                class_names,
                                summary,
                                spec,
                            )
                            st.session_state[result_key] = {
                                "content_hash": content_hash,
                                "frames": frames,
                            }
                        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                            st.error(f"Không thể phân tích video: {exc}")
                    latest = st.session_state.get(result_key)
                    if latest and latest["content_hash"] == content_hash:
                        st.divider()
                        _render_video_results(latest["frames"], video.name)

    with history_tab:
        _render_history()

    st.markdown(
        '<div style="text-align:center;color:#839087;padding-top:2rem">'
        'Plant Disease Recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
