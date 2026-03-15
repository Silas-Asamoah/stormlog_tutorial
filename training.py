from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

import config
from artifact_helpers import write_json
from data import build_dataloaders
from leak_patterns import build_retention
from model import build_model
from plotting import plot_timeline_html, plot_timeline_png
from tracking_helpers import AlertRecorder, create_tracker, export_tracker_artifacts


def _evaluate(
    *,
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for features, labels in val_loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += float(loss.detach().cpu().item()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_examples += int(labels.size(0))
    model.train()
    return {
        "val_loss": total_loss / max(total_examples, 1),
        "val_accuracy": total_correct / max(total_examples, 1),
    }


def run_training(mode: str, *, output_dir: Path, device: torch.device) -> dict[str, Any]:
    if mode not in {"baseline", "leaky", "fixed"}:
        raise ValueError(f"Unsupported mode: {mode}")

    epochs = {
        "baseline": config.BASELINE_EPOCHS,
        "leaky": config.LEAKY_EPOCHS,
        "fixed": config.FIXED_EPOCHS,
    }[mode]

    train_loader, val_loader = build_dataloaders()
    model = build_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = torch.nn.CrossEntropyLoss()
    retention = build_retention(mode)
    alert_recorder = AlertRecorder()
    tracker = create_tracker(
        device=device,
        enable_oom_flight_recorder=(mode == "leaky"),
        oom_dump_dir=output_dir / "oom_flight_recorder",
    )
    tracker.add_alert_callback(alert_recorder)

    epoch_metrics: list[dict[str, float]] = []
    step_metrics: list[dict[str, float]] = []
    start = time.perf_counter()
    tracker.start_tracking()

    try:
        with tracker.capture_oom(context=f"{mode}-training"):
            global_step = 0
            for epoch in range(epochs):
                running_loss = 0.0
                examples = 0
                for features, labels in train_loader:
                    features = features.to(device)
                    labels = labels.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits, hidden = model(features, return_hidden=True)
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()

                    retention.observe(
                        hidden=hidden,
                        logits=logits,
                        loss=loss,
                        step=global_step,
                    )

                    batch_examples = int(labels.size(0))
                    running_loss += float(loss.detach().cpu().item()) * batch_examples
                    examples += batch_examples
                    step_metrics.append(
                        {
                            "global_step": float(global_step),
                            "loss": float(loss.detach().cpu().item()),
                            "cached_bytes": float(retention.cached_bytes()),
                        }
                    )
                    global_step += 1
                    del features, labels, logits, hidden, loss

                validation = _evaluate(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    criterion=criterion,
                )
                epoch_metrics.append(
                    {
                        "epoch": float(epoch),
                        "train_loss": running_loss / max(examples, 1),
                        **validation,
                    }
                )
    finally:
        tracker.stop_tracking()

    elapsed = time.perf_counter() - start
    artifact_paths = export_tracker_artifacts(
        tracker,
        output_dir=output_dir,
        alert_recorder=alert_recorder,
    )
    plot_timeline_png(
        artifact_paths["events_json"],
        output_dir / "timeline.png",
        title=f"Stormlog tutorial: {mode} run",
    )
    plot_timeline_html(
        artifact_paths["events_json"],
        output_dir / "timeline.html",
        title=f"Stormlog tutorial: {mode} run",
    )

    summary = {
        "mode": mode,
        "device": str(device),
        "elapsed_seconds": elapsed,
        "epochs": epochs,
        "epoch_metrics": epoch_metrics,
        "retention": retention.finalize(),
        "tracker_stats": tracker.get_statistics(),
        "last_oom_dump_path": tracker.last_oom_dump_path,
    }
    write_json(output_dir / "run_summary.json", summary)
    write_json(output_dir / "step_metrics.json", step_metrics)
    return summary
