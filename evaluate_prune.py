import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils import data

from main import fetch_adult, load_adult, plot_confusion_matrix
from mutual_information import (
    RUN as ORIGINAL_RUN,
)
from mutual_information import (
    get_representations,
    load_model,
    mi_table,
    mine_table,
    output_mi_table,
    plot_mi_heatmap,
    plot_mine,
    protected_attributes,
)
from prune import PRUNED_DIR

ROOT_DIR = PRUNED_DIR  # pruned_models/<activation>, written by prune.py


def load_final_model(path, input_dim):
    """Original model (same architecture and activation) with the pruned weights."""
    print("loading pruned weights from", path)
    model = load_model(ORIGINAL_RUN, input_dim)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    device = torch.device("cpu")

    print("Dispositivo MINE:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Cargar los datos una sola vez
    train, val, test = load_adult()
    input_dim = train.tensors[0].shape[1]

    # Preparar el conjunto test una sola vez
    test_SPLIT = "test"
    x, y = test.tensors
    y = y.numpy()

    X_raw, _ = fetch_adult(protected_attributes=[])
    Z = protected_attributes(test_SPLIT, X_raw)

    trainer = L.Trainer(accelerator="auto", devices="auto", logger=False)

    for RUN in sorted(ROOT_DIR.rglob("pruned_model.pth")):
        OUT_DIR = RUN.parent

        NEURON_CSV = OUT_DIR / "mi_per_neuron.csv"
        OUTPUT_CSV = OUT_DIR / "mi_output.csv"
        MINE_CSV = OUT_DIR / "mi_mine_por_capa.csv"
        HEATMAP_FIG = OUT_DIR / "figures/mi_heatmap.pdf"
        MINE_FIG = OUT_DIR / "figures/mi_mine_por_capa.pdf"
        HEATMAP_FIG.parent.mkdir(parents=True, exist_ok=True)

        # MINE is slow: skip the models already evaluated, so an interrupted run can resume
        if MINE_CSV.exists():
            print("already evaluated, skipping", OUT_DIR)
            continue

        model = load_final_model(RUN, input_dim)

        results = trainer.test(
            model=model,
            dataloaders=data.DataLoader(test, batch_size=1024, num_workers=0),
        )

        cm = model.confmat.cpu().numpy()

        y_true = []
        y_pred = []

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                y_true.extend([i] * cm[i, j])
                y_pred.extend([j] * cm[i, j])

        accuracy = np.trace(cm) / np.sum(cm)
        balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average="macro")

        metrics = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "f1_macro": float(f1_macro),
            "confusion_matrix": cm.tolist(),
        }

        with open(OUT_DIR / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        print(model.confmat)

        plot_confusion_matrix(
            model.confmat,
            ["<=50K", ">50K"],
            path=OUT_DIR / "confusion_matrix.pdf",  # type:ignore
        )

        # Obtener las representaciones del modelo una sola vez
        activations, logits = get_representations(model, x)

        # KSG, per neuron
        result = mi_table(model, x, y, Z, activations)
        result.to_csv(NEURON_CSV, index=False)

        output_result = output_mi_table(model, x, y, Z, logits)
        output_result.to_csv(OUTPUT_CSV, index=False)

        plot_mi_heatmap(result, output_result, HEATMAP_FIG)
        print(f"saved {NEURON_CSV}, {OUTPUT_CSV}, {HEATMAP_FIG}")

        mi_cols = [c for c in result.columns if c.startswith("I(")]
        print("\nmean MI per layer (bits), averaged over neurons:")
        print(result.groupby("layer")[mi_cols + ["dead"]].mean().round(4))

        print("\nMI between the network output and each variable (bits):")
        print(output_result.set_index("output").round(4))

        # MINE, per layer
        print()

        mine = mine_table(
            model, x, y, Z, device, activations=activations, logits=logits
        )

        mine.to_csv(MINE_CSV)
        plot_mine(mine, MINE_FIG)

        print(f"saved {MINE_CSV}, {MINE_FIG}")
        print("\nMINE per layer (bits):")
        print(mine.round(4))
