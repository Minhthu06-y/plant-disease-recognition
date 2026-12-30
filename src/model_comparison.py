"""Đánh giá gọn sáu checkpoint hiện có trên các split mixed-v3.

Module chỉ đọc checkpoint và ảnh trong ZIP; không huấn luyện hay ghi đè dữ liệu gốc.
"""

from __future__ import annotations

import io
import hashlib
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision.models import efficientnet_b0

from src.preprocessing import build_torchvision_transforms

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("data/data_splits_mixed_v3.zip")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
SPLITS = ("val", "test_plantvillage", "test_outdoor")
AUDIT_SPLITS = ("train", *SPLITS)

@dataclass(frozen=True)
class ModelSpec:
    """Vị trí checkpoint và cấu hình kiến trúc/preprocessing lúc huấn luyện."""

    key: str
    name: str
    output_dir: str
    checkpoint: str
    architecture: str
    norm_mode: str
    train_preprocessing: str
    pretrained_weights: str

MODELS = (
    ModelSpec("01", "01 VGG-CNN Raw (baseline)", "01_vgg-cnn-raw", "model_from_scratch.pth", "vgg_cnn", "imagenet",
              "Raw RGB; resize 224; ImageNet mean/std; TrivialAugmentWide", "None (from scratch)"),
    ModelSpec("02", "02 VGG-CNN Mixed-v2", "02_vgg-cnn-mixed-v2", "vgg_cnn_mixed_v2.pth", "vgg_cnn", "mixed_v2",
              "Mixed-v2; resize 224; mixed_v2 mean/std; shared random crop/flip/rotation/color/erase", "None (from scratch)"),
    ModelSpec("03", "03 VGG-CNN Focal", "03_vgg-cnn-mixed-v2-bal-focal", "vgg_cnn_mixed_v2_bal_focal.pth", "vgg_cnn", "mixed_v2",
              "Mixed-v2; resize 224; mixed_v2 mean/std; shared random crop/flip/rotation/color/erase", "None (from scratch)"),
    ModelSpec("04", "04 VGG-CNN-SE", "04_vgg-cnn-se-mixed-v2", "vgg_cnn_se_mixed_v2.pth", "vgg_cnn_se", "mixed_v2",
              "Mixed-v2; resize 224; mixed_v2 mean/std; shared random crop/flip/rotation/color/erase", "None (from scratch)"),
    ModelSpec("05", "05 VGG-CNN-SE Mixed-v3", "05_vgg-cnn-se-mixed-v3", "05_vgg_cnn_se_mixed_v3.pth", "vgg_cnn_se", "mixed_v3",
              "Mixed-v3; resize 224; mixed_v3 mean/std; shared random crop/flip/rotation/color/erase", "None (from scratch)"),
    ModelSpec("06", "06 EfficientNet-B0 TL Mixed-v3", "06_efficientnet-b0-tl-mixed-v3", "06_efficientnet_b0_tl_mixed_v3.pth", "efficientnet_b0", "imagenet",
              "Mixed-v3; resize 224; ImageNet mean/std; shared random crop/flip/rotation/color/erase", "Torchvision EfficientNet-B0 IMAGENET1K_V1"),
)

class VGG_CNN(nn.Module):
    """Kiến trúc gốc dùng bởi checkpoint 01, 02 và 03."""

    def __init__(self, num_classes: int = 15):
        super().__init__()
        channels = (3, 32, 64, 128, 256)
        blocks = []
        for in_ch, out_ch in zip(channels, channels[1:]):
            blocks.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2, 2),
            ))
        self.blocks = nn.ModuleList(blocks)
        # Tên các tầng là một phần của state_dict đã lưu trong checkpoint.
        self.cnn_block_1, self.cnn_block_2 = self.blocks[0], self.blocks[1]
        self.cnn_block_3, self.cnn_block_4 = self.blocks[2], self.blocks[3]
        del self.blocks
        self.neural_network = nn.Sequential(
            nn.Flatten(), nn.Linear(14 * 14 * 256, 512), nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn_block_1(x)
        x = self.cnn_block_2(x)
        x = self.cnn_block_3(x)
        x = self.cnn_block_4(x)
        return self.neural_network(x)

class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.excite(self.squeeze(x))

def _conv_block(in_ch: int, out_ch: int) -> list[nn.Module]:
    return [
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    ]

class VGG_CNN_SE(nn.Module):
    """Kiến trúc SE của checkpoint 04."""

    def __init__(self, num_classes: int = 15):
        super().__init__()
        self.cnn_block_1 = nn.Sequential(*_conv_block(3, 32), nn.MaxPool2d(2, 2))
        self.cnn_block_2 = nn.Sequential(
            *_conv_block(32, 64), *_conv_block(64, 64), nn.MaxPool2d(2, 2),
        )
        self.cnn_block_3 = nn.Sequential(
            *_conv_block(64, 128), *_conv_block(128, 128), SEBlock(128), nn.MaxPool2d(2, 2),
        )
        self.cnn_block_4 = nn.Sequential(
            *_conv_block(128, 256), *_conv_block(256, 256), SEBlock(256), nn.MaxPool2d(2, 2),
        )
        self.cnn_block_5 = nn.Sequential(
            *_conv_block(256, 512), *_conv_block(512, 512), SEBlock(512), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256),
            nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in (self.cnn_block_1, self.cnn_block_2, self.cnn_block_3,
                      self.cnn_block_4, self.cnn_block_5):
            x = block(x)
        return self.classifier(x)

class VGG16_BN(nn.Module):
    """Backbone VGG16-BN tường minh với classifier của checkpoint VGG16-BN."""

    def __init__(self, num_classes: int = 15):
        super().__init__()
        cfg: tuple[int | str, ...] = (
            64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
            512, 512, 512, "M", 512, 512, 512, "M",
        )
        layers: list[nn.Module] = []
        in_ch = 3
        for value in cfg:
            if value == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                out_ch = int(value)
                layers.extend((nn.Conv2d(in_ch, out_ch, 3, padding=1),
                               nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)))
                in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(self.features(x))
        return self.classifier(torch.flatten(x, 1))

class EfficientNetB0_TL(nn.Module):
    """Backbone EfficientNet-B0 và classifier của checkpoint 06."""

    def __init__(self, num_classes: int = 15):
        super().__init__()
        backbone = efficientnet_b0(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(1280, 256, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.avgpool(self.features(x)))

def _build_model(architecture: str, num_classes: int) -> nn.Module:
    builders = {"vgg_cnn": VGG_CNN, "vgg_cnn_se": VGG_CNN_SE, "vgg16_bn": VGG16_BN,
                "efficientnet_b0": EfficientNetB0_TL}
    return builders[architecture](num_classes=num_classes)

def _read_archive(archive_path: Path) -> tuple[list[str], dict[str, list[tuple[str, int]]]]:
    """Lấy lớp theo thứ tự ImageFolder và danh sách ảnh từ ZIP mixed-v3."""
    found: dict[str, list[tuple[str, str]]] = {split: [] for split in SPLITS}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            path = PurePosixPath(member)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = path.parts
            for split in SPLITS:
                if split in parts:
                    pos = parts.index(split)
                    if pos + 2 < len(parts):
                        found[split].append((member, parts[pos + 1]))
                    break
    names = sorted({class_name for rows in found.values() for _, class_name in rows})
    if not names or any(not found[split] for split in SPLITS):
        raise FileNotFoundError(f"Không đọc đủ split {SPLITS} trong {archive_path}.")
    class_to_idx = {name: index for index, name in enumerate(names)}
    records = {
        split: sorted(((member, class_to_idx[label]) for member, label in rows),
                      key=lambda row: (row[1], row[0]))
        for split, rows in found.items()
    }
    return names, records

def _split_leakage(archive_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit byte-identical and decoded-RGB-identical files across archive splits."""
    by_split: dict[str, dict[str, list[str]]] = {split: {} for split in AUDIT_SPLITS}
    by_pixel: dict[str, dict[str, list[str]]] = {split: {} for split in AUDIT_SPLITS}
    raw_by_member: dict[str, dict[str, str]] = {split: {} for split in AUDIT_SPLITS}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            path = PurePosixPath(member)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = path.parts
            split = next((name for name in AUDIT_SPLITS if name in parts), None)
            if split is None:
                continue
            raw = archive.read(member)
            raw_digest = hashlib.sha256(raw).hexdigest()
            by_split[split].setdefault(raw_digest, []).append(member)
            raw_by_member[split][member] = raw_digest
            with Image.open(io.BytesIO(raw)) as image:
                rgb = image.convert("RGB")
                pixel_digest = hashlib.sha256(
                    f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes()
                ).hexdigest()
            by_pixel[split].setdefault(pixel_digest, []).append(member)

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for left_index, split_a in enumerate(AUDIT_SPLITS):
        for split_b in AUDIT_SPLITS[left_index + 1:]:
            raw_overlap = sorted(set(by_split[split_a]) & set(by_split[split_b]))
            pixel_overlap = sorted(set(by_pixel[split_a]) & set(by_pixel[split_b]))
            summary_rows.append({
                "split_a": split_a, "split_b": split_b,
                "images_a": sum(map(len, by_split[split_a].values())),
                "images_b": sum(map(len, by_split[split_b].values())),
                "byte_identical_hashes": len(raw_overlap),
                "decoded_rgb_identical_hashes": len(pixel_overlap),
                "status": "LEAK" if pixel_overlap else "PASS",
            })
            for digest in pixel_overlap:
                detail_rows.append({
                    "split_a": split_a, "split_b": split_b, "decoded_rgb_sha256": digest,
                    "members_a": " | ".join(by_pixel[split_a][digest]),
                    "members_b": " | ".join(by_pixel[split_b][digest]),
                    "byte_identical": any(
                        raw_by_member[split_a][member_a] == raw_by_member[split_b][member_b]
                        for member_a in by_pixel[split_a][digest]
                        for member_b in by_pixel[split_b][digest]
                    ),
                })
    return pd.DataFrame(summary_rows), pd.DataFrame(
        detail_rows, columns=["split_a", "split_b", "decoded_rgb_sha256", "members_a", "members_b", "byte_identical"]
    )

class ZipImageDataset(Dataset):
    def __init__(self, archive_path: Path, records: list[tuple[str, int]], transform):
        self.archive = zipfile.ZipFile(archive_path)
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        member, label = self.records[index]
        with Image.open(io.BytesIO(self.archive.read(member))) as image:
            # ImageFolder của torchvision chuyển RGB, không áp dụng EXIF transpose.
            tensor = self.transform(image.convert("RGB"))
        return tensor, label

    def close(self) -> None:
        self.archive.close()

def _transform(norm_mode: str):
    if norm_mode not in {"imagenet", "mixed_v2", "mixed_v3"}:
        raise ValueError(f"Preprocessing chưa khai báo: {norm_mode}")
    return build_torchvision_transforms(
        image_size=(224, 224), norm_mode=norm_mode, use_augmentation=False,
    )[1]

def _probabilities(model: nn.Module, images: torch.Tensor, use_tta: bool,
                   device: torch.device, use_amp: bool) -> torch.Tensor:
    amp = device.type == "cuda" and use_amp
    with torch.autocast(device_type=device.type, enabled=amp):
        if not use_tta:
            return torch.softmax(model(images).float(), dim=1)
        views = (images, torch.flip(images, [3]), torch.flip(images, [2]))
        probs = [torch.softmax(model(view).float(), dim=1) for view in views]
        return torch.stack(probs).mean(dim=0)

def _predict(model: nn.Module, loader: DataLoader, device: torch.device,
             use_tta: bool, use_amp: bool) -> tuple[np.ndarray, np.ndarray]:
    truths, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            probs = _probabilities(model, images, use_tta, device, use_amp)
            truths.extend(labels.numpy().tolist())
            predictions.extend(probs.argmax(1).cpu().numpy().tolist())
    return np.asarray(truths, dtype=np.int64), np.asarray(predictions, dtype=np.int64)

def _score(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
           model_id: str, model_name: str, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    present = np.unique(y_true)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0,
    )
    row = {
        "model_id": model_id, "model": model_name, "split": split,
        "samples": len(y_true), "classes_present": len(present),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f1,
    }
    by_class = {int(label): (float(p), float(r), float(score), int(n))
                for label, p, r, score, n in zip(present, precision, recall, f1, support)}
    class_rows = []
    for index, name in enumerate(class_names):
        p, r, score, count = by_class.get(index, (np.nan, np.nan, np.nan, 0))
        class_rows.append({
            "model_id": model_id, "model": model_name, "split": split,
            "class_index": index, "class_name": name, "support": count,
            "precision": p, "recall": r, "f1": score,
        })
    return row, class_rows

def _latency_ms(model: nn.Module, device: torch.device, use_tta: bool,
                use_amp: bool, warmup: int = 20, repeats: int = 100) -> float:
    sample = torch.zeros((1, 3, 224, 224), device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _probabilities(model, sample, use_tta, device, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(repeats):
            _probabilities(model, sample, use_tta, device, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - started) * 1000 / repeats

def _evaluation_rows(root: Path, batch_size: int, device: torch.device,
                     eval_amp: bool):
    archive_path = root / ARCHIVE
    class_names, records = _read_archive(archive_path)
    metric_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    checkpoint_meta: dict[str, dict[str, Any]] = {}

    for spec in MODELS:
        output_dir = root / "model" / "outputs" / spec.output_dir
        checkpoint_path = output_dir / spec.checkpoint
        summary_path = output_dir / "results_summary.json"
        if not checkpoint_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint hoặc metadata: {output_dir}")
        metadata = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint_meta[spec.key] = metadata
        if metadata.get("class_names") != class_names:
            raise ValueError(f"Sai thứ tự lớp trong metadata của mô hình {spec.key}.")
        expected_mapping = {name: i for i, name in enumerate(class_names)}
        if metadata.get("class_to_idx") != expected_mapping:
            raise ValueError(f"class_to_idx không khớp ở mô hình {spec.key}.")

        model = _build_model(spec.architecture, len(class_names))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError(f"Checkpoint không phải state_dict thuần: {checkpoint_path}")
        model.load_state_dict(state, strict=True)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if parameter_count != int(metadata["total_params"]):
            raise ValueError(f"Số tham số không khớp metadata của mô hình {spec.key}.")
        model = model.to(device).eval()
        transform = _transform(spec.norm_mode)
        variants = [(spec.key, spec.name, False)]
        for model_id, model_name, use_tta in variants:
            latency = _latency_ms(model, device, use_tta, eval_amp)
            for split in SPLITS:
                dataset = ZipImageDataset(archive_path, records[split], transform)
                loader = DataLoader(
                    dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                    pin_memory=device.type == "cuda",
                )
                y_true, y_pred = _predict(model, loader, device, use_tta, eval_amp)
                metric, per_class = _score(y_true, y_pred, class_names,
                                           model_id, model_name, split)
                metric.update({
                    "architecture": spec.architecture, "norm_mode": spec.norm_mode,
                    "tta": use_tta, "parameter_count": parameter_count,
                    "checkpoint_bytes": checkpoint_path.stat().st_size,
                    "checkpoint_mib": checkpoint_path.stat().st_size / (1024 ** 2),
                    "latency_ms_batch1": latency, "fps_batch1": 1000 / latency,
                    "eval_amp": eval_amp,
                    "eval_amp_mode": "CUDA FP16" if eval_amp else "disabled",
                    "training_dataset": metadata.get(
                        "dataset", "data_splits_raw.zip" if spec.key == "01" else "N/A"
                    ),
                    "training_preprocessing": spec.train_preprocessing,
                    "pretrained_weights": spec.pretrained_weights,
                    "training_epochs": metadata.get("epochs_ran", "N/A"),
                    "training_amp": metadata.get("use_amp", False),
                    "training_amp_recorded": "use_amp" in metadata,
                    "training_time_seconds": metadata.get("training_time_seconds", "N/A"),
                    "training_sampler": metadata.get("sampler", "default / not recorded"),
                    "training_loss": metadata.get("loss", "default / not recorded"),
                })
                metric_rows.append(metric)
                class_rows.extend(per_class)
                dataset.close()
            print(f"Đã đánh giá {model_name} | norm={spec.norm_mode} | eval AMP={eval_amp}")
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return class_names, pd.DataFrame(metric_rows), pd.DataFrame(class_rows), checkpoint_meta

def _comparison_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    order = {"01": None, "02": "01", "03": "02", "04": "03", "05": "04",
             "06": "05"}
    rows = []
    test_rows = metrics[metrics["split"].str.startswith("test_")]
    for _, current in test_rows.iterrows():
        split = current["split"]
        baseline = metrics[(metrics.model_id == "01") & (metrics.split == split)].iloc[0]
        previous_id = order[current["model_id"]]
        previous = None if previous_id is None else metrics[
            (metrics.model_id == previous_id) & (metrics.split == split)
        ].iloc[0]
        row: dict[str, Any] = {
            "model_id": current["model_id"], "model": current["model"], "split": split,
        }
        for metric in METRICS:
            row[f"delta_vs_01_{metric}_pp"] = (current[metric] - baseline[metric]) * 100
            row[f"delta_vs_previous_{metric}_pp"] = (
                np.nan if previous is None else (current[metric] - previous[metric]) * 100
            )
        rows.append(row)
    return pd.DataFrame(rows)

def _plot_metrics(metrics: pd.DataFrame, path: Path) -> None:
    test_rows = metrics[metrics["split"].str.startswith("test_")]
    model_order = list(dict.fromkeys(test_rows["model_id"]))
    names = test_rows.drop_duplicates("model_id").set_index("model_id")["model"].to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=True)
    colors = ("#3569a8", "#dd8733", "#49a078", "#bb5260")
    for axis, split in zip(axes, ("test_plantvillage", "test_outdoor")):
        subset = test_rows[test_rows.split == split].set_index("model_id").loc[model_order]
        x = np.arange(len(model_order))
        width = 0.19
        for index, metric in enumerate(METRICS):
            axis.bar(x + (index - 1.5) * width, subset[metric], width,
                     label=metric.replace("macro_", "").replace("_", " "),
                     color=colors[index])
        axis.set_title("PlantVillage" if split == "test_plantvillage" else "Outdoor")
        axis.set_xticks(x, [names[key].replace(" VGG16-BN", "\nVGG16-BN") for key in model_order],
                        rotation=28, ha="right")
        axis.set_ylim(0, 1.05)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylabel("Điểm số")
    axes[0].legend(ncols=2, fontsize=9)
    fig.suptitle("So sánh metric tổng trên hai tập test mixed-v3")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def _plot_class_f1(class_f1: pd.DataFrame, path: Path) -> None:
    model_order = list(dict.fromkeys(class_f1["model_id"]))
    names = class_f1.drop_duplicates("model_id").set_index("model_id")["model"].to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(21, 8), sharey=True)
    x = np.arange(15)
    for axis, split in zip(axes, ("test_plantvillage", "test_outdoor")):
        subset = class_f1[class_f1.split == split]
        class_names = subset.drop_duplicates("class_index").sort_values("class_index")["class_name"]
        for model_id in model_order:
            row = subset[subset.model_id == model_id].sort_values("class_index")
            axis.plot(x, row["f1"], marker="o", markersize=3, linewidth=1.5,
                      label=names[model_id])
        axis.set_title("PlantVillage" if split == "test_plantvillage" else "Outdoor")
        axis.set_xticks(x, [name.replace("Tomato__", "T_").replace("Tomato_", "T_")
                            .replace("Pepper__bell___", "Pepper_")
                            .replace("Potato___", "Potato_").replace("_", " ")
                            for name in class_names], rotation=75, ha="right", fontsize=8)
        axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.25)
        axis.set_ylabel("F1 theo lớp")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("F1 theo lớp trên hai tập test mixed-v3 (lớp không có mẫu có support = 0)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def _reference_check(metrics: pd.DataFrame, metadata: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Đối chiếu metric đã lưu: 01–04 trên PV, 05–06 trên cả hai test mixed-v3."""
    refs = []
    for spec in MODELS:
        saved = metadata[spec.key]
        same_split = spec.key in {"05", "06"}
        splits = ("test_plantvillage", "test_outdoor") if same_split else ("test_plantvillage",)
        for split in splits:
            if spec.key == "01":
                expected = {"accuracy": saved["test_accuracy"], "macro_f1": saved["test_macro_f1"]}
                source_split = "historical raw PlantVillage test"
            else:
                expected = saved[split]
                source_split = "mixed-v3" if same_split else "historical mixed-v2 test_plantvillage"
            measured = metrics[(metrics.model_id == spec.key) & (metrics.split == split)].iloc[0]
            refs.append({
                "model_id": spec.key, "model": measured["model"], "split": split,
                "saved_metric_source_split": source_split,
                "same_split_as_current": same_split,
                "accuracy_saved": expected["accuracy"], "accuracy_rerun": measured["accuracy"],
                "macro_f1_saved": expected["macro_f1"], "macro_f1_rerun": measured["macro_f1"],
                # Cho phép lệch tối đa 0,5 điểm % do khác GPU/AMP (vài ảnh sát ranh giới).
                "match": bool(abs(expected["accuracy"] - measured["accuracy"]) <= 0.005
                              and abs(expected["macro_f1"] - measured["macro_f1"]) <= 0.005),
                "note": ("Cùng split mixed-v3." if same_split else
                         "Khác phiên bản split; chỉ metric re-eval mixed-v3 dùng để so ngang hàng."),
            })
    return pd.DataFrame(refs)

@dataclass
class ComparisonResult:
    metrics: pd.DataFrame
    class_f1: pd.DataFrame
    deltas: pd.DataFrame
    reference_check: pd.DataFrame
    validation_ranking: pd.DataFrame
    selected_model: str
    output_dir: Path

def audit_mixed_v3_splits(root: Path | str = ROOT) -> pd.DataFrame:
    """Write exact-file and decoded-RGB duplicate counts across train/val/test."""
    root = Path(root).resolve()
    output_dir = root / "results" / "metrics" / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, details = _split_leakage(root / ARCHIVE)
    summary.to_csv(output_dir / "split_leakage.csv", index=False, encoding="utf-8-sig")
    details.to_csv(output_dir / "split_leakage_details.csv", index=False, encoding="utf-8-sig")
    return summary

def run_comparison(root: Path | str = ROOT, batch_size: int = 32,
                   device: str | torch.device | None = None,
                   amp_enabled: bool | None = None) -> ComparisonResult:
    """Đánh giá cùng split; dùng một chế độ AMP cho mọi checkpoint và lưu audit."""
    root = Path(root).resolve()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    eval_amp = device.type == "cuda" if amp_enabled is None else (device.type == "cuda" and amp_enabled)
    output_dir = root / "results" / "metrics" / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    split_leakage = audit_mixed_v3_splits(root)
    overlap_pairs = int((split_leakage["status"] == "LEAK").sum())
    print(f"Audit trùng split mixed-v3: {overlap_pairs} cặp có RGB trùng; xem split_leakage.csv.")
    _, metrics, class_f1, metadata = _evaluation_rows(root, batch_size, device, eval_amp)
    deltas = _comparison_deltas(metrics)
    reference_check = _reference_check(metrics, metadata)
    validation = metrics[metrics.split == "val"].copy()
    validation_ranking = validation.sort_values(
        ["macro_f1", "latency_ms_batch1", "checkpoint_mib"],
        ascending=[False, True, True], kind="stable",
    )[["model_id", "model", "macro_f1", "latency_ms_batch1", "checkpoint_mib"]].copy()
    best_validation_f1 = float(validation_ranking.iloc[0]["macro_f1"])
    eligible = validation_ranking[validation_ranking["macro_f1"] >= best_validation_f1 - 0.01]
    selected = eligible.sort_values(
        ["latency_ms_batch1", "checkpoint_mib"], ascending=[True, True], kind="stable"
    ).iloc[0]
    selected_model = str(selected["model"])
    validation_ranking["macro_f1_gap_pp"] = (best_validation_f1 - validation_ranking["macro_f1"]) * 100
    validation_ranking["within_1pp_of_best"] = validation_ranking["macro_f1"] >= best_validation_f1 - 0.01
    validation_ranking["selected_for_demo"] = validation_ranking["model_id"] == selected["model_id"]

    figure_dir = root / "results" / "figures" / "model_comparison"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    class_f1.to_csv(output_dir / "per_class_f1.csv", index=False, encoding="utf-8-sig", na_rep="N/A")
    deltas.to_csv(output_dir / "test_metric_deltas.csv", index=False, encoding="utf-8-sig")
    validation_ranking.to_csv(output_dir / "validation_demo_selection.csv", index=False, encoding="utf-8-sig")
    reference_check.to_csv(output_dir / "metric_reference_check.csv", index=False, encoding="utf-8-sig")
    setup_columns = [
        "model_id", "model", "architecture", "training_dataset", "training_preprocessing",
        "pretrained_weights", "training_epochs", "training_amp", "training_amp_recorded",
        "training_time_seconds", "training_sampler", "training_loss", "parameter_count",
        "checkpoint_bytes", "checkpoint_mib", "eval_amp_mode",
    ]
    metrics.drop_duplicates("model_id")[setup_columns].to_csv(
        output_dir / "model_setup.csv", index=False, encoding="utf-8-sig"
    )
    _plot_metrics(metrics, figure_dir / "metric_comparison.png")
    _plot_class_f1(class_f1, figure_dir / "class_f1.png")
    print(f"Thiết bị: {device}; eval AMP: {eval_amp}; batch đánh giá: {batch_size}; latency: batch 1, 20 warm-up, 100 lượt.")
    return ComparisonResult(metrics, class_f1, deltas, reference_check,
                            validation_ranking, selected_model, output_dir)