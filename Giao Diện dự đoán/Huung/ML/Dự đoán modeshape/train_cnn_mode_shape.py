"""Train a conditional CNN for signed skin mode-shape prediction.

The script uses the same fixed split as the mode-shape U-Net++ experiment:

* ``All_Cases_ML_Data_Development1900.csv`` is used for training and an
  internal validation split.
* ``All_Cases_ML_Data_Test100.csv`` is kept completely independent for the
  final evaluation.

The target is the signed Abaqus ``SkinNode*_U3`` field on the common
97 x 101 skin grid.  The network receives the seven design variables and
three spatial channels (normalised x, y, and a geometry/rib-distance channel).
It saves a checkpoint, test metrics, predictions, a training curve, and a
three-panel FEM/CNN/Difference figure for the first two fixed test cases.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Windows consoles may default to cp1252, which cannot print the Vietnamese
# characters in this project's paths.  Keep logging robust without changing
# the data/model workflow.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass


# The data/geometry utility is kept in this folder so the CNN workflow can be
# copied and run independently.
CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parents[2]
sys.path.insert(0, str(CODE_DIR))
from mode_shape_data_utils import FEATURES, read_skin_modes, spatial_inputs  # noqa: E402


DEFAULT_TRAIN_CSV = ROOT / "Script_auto" / "Results" / "All_Cases_ML_Data_Development1900.csv"
DEFAULT_TEST_CSV = ROOT / "Script_auto" / "Results" / "All_Cases_ML_Data_Test100.csv"
DEFAULT_OUTPUT = CODE_DIR / "results_cnn_1900_converged"
DEFAULT_CACHE_ROOT = CODE_DIR / "_cache"


class ConditionalCNN(nn.Module):
    """A compact encoder-decoder CNN conditioned on the seven design values."""

    def __init__(self, design_count: int = len(FEATURES), base_channels: int = 24):
        super().__init__()
        in_channels = 3 + design_count
        c = base_channels
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.SiLU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1),
            nn.SiLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(4 * c, 4 * c, 3, padding=1),
            nn.SiLU(),
        )
        self.mid = nn.Sequential(
            nn.Conv2d(4 * c, 4 * c, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(4 * c, 4 * c, 3, padding=1),
            nn.SiLU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(6 * c, 2 * c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1),
            nn.SiLU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(3 * c, c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, spatial: torch.Tensor, design: torch.Tensor) -> torch.Tensor:
        condition = design[:, :, None, None].expand(-1, -1, spatial.shape[-2], spatial.shape[-1])
        x = torch.cat((spatial, condition), dim=1)
        e1 = self.enc1(x)
        e2 = self.down1(F.avg_pool2d(e1, 2))
        e3 = self.down2(F.avg_pool2d(e2, 2))
        m = self.mid(e3)
        d2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((d2, e2), dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((d1, e1), dim=1))
        return self.output(d1)


def load_geometry(designs: np.ndarray, x: np.ndarray, y: np.ndarray, cache_path: Path) -> np.ndarray:
    """Reuse a previously generated geometry cache when available."""
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            cached_designs = cached["designs"]
            geometry = cached["geometry"]
            if (
                geometry.shape[0] == len(designs)
                and geometry.shape[-2:] == x.shape
                and np.array_equal(cached_designs, designs)
            ):
                print(f"Loading geometry cache: {cache_path}", flush=True)
                return np.asarray(geometry, dtype=np.float32)
        print("Geometry cache does not match this CSV; rebuilding it.", flush=True)
    return spatial_inputs(designs, x, y).astype(np.float32, copy=False)


def mode_scores(reference: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Return case-wise MAE, RMSE, and squared cosine MAC."""
    ref = reference.reshape(len(reference), -1)
    pred = prediction.reshape(len(prediction), -1)
    error = pred - ref
    product = np.sum(ref * pred, axis=1)
    denominator = np.sum(ref**2, axis=1) * np.sum(pred**2, axis=1)
    mac = np.divide(product**2, denominator, out=np.zeros_like(product), where=denominator > 0)
    return np.column_stack((np.abs(error).mean(axis=1), np.sqrt((error**2).mean(axis=1)), mac.clip(0, 1)))


def _predict(model, spatial, design, indices, batch_size, residual_scale, mean_mode):
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            normalized = model(spatial[batch], design[batch]).cpu().numpy()
            outputs.append(normalized)
    prediction = np.concatenate(outputs, axis=0) * residual_scale + mean_mode
    return prediction.astype(np.float32, copy=False)


def upsample_modes(prediction: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Interpolate a low-resolution CNN output back to the native node grid."""
    tensor = torch.as_tensor(prediction, dtype=torch.float32)
    full = F.interpolate(tensor, size=target_shape, mode="bilinear", align_corners=False)
    return full.numpy().astype(np.float32, copy=False)


def save_surface_plot(path: Path, ids, x, y, fem, predicted, chosen=(0, 1)):
    """Save FEM, CNN and difference surfaces for selected fixed-test cases."""
    chosen = [i for i in chosen if 0 <= i < len(ids)]
    if not chosen:
        raise ValueError("No valid cases were selected for plotting")
    x_m = (x - x.min()) / 1000.0
    y_m = (y - y.min()) / 1000.0
    selected_ids = np.asarray(ids)[chosen]
    fem = np.asarray(fem)[chosen, 0]
    predicted = np.asarray(predicted)[chosen, 0]
    difference = predicted - fem
    shape_min = min(0.0, float(fem.min()), float(predicted.min()))
    shape_max = max(1.0, float(fem.max()), float(predicted.max()))

    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9}):
        # Match the compact U-Net++ layout: one row of three surfaces,
        # followed by a centered case caption for each selected case.
        fig = plt.figure(figsize=(7.65, 2.775 * len(chosen)))
        height_ratios = tuple(value for _ in chosen for value in (1, 0.14))
        grid = fig.add_gridspec(
            2 * len(chosen),
            3,
            height_ratios=height_ratios,
            left=0.04,
            right=0.94,
            bottom=0.04,
            top=0.89,
            wspace=0.14,
            hspace=0.18,
        )
        for row, case_id in enumerate(selected_ids):
            error_bound = max(float(np.abs(difference[row]).max()), 1e-6)
            error_ticks = MaxNLocator(nbins=4, symmetric=True).tick_values(-error_bound, error_bound)
            for col, (title, values) in enumerate(
                (("FEM", fem[row]), ("CNN", predicted[row]), ("Difference", difference[row]))
            ):
                ax = fig.add_subplot(grid[2 * row, col], projection="3d")
                is_error = col == 2
                limits = (error_ticks[0], error_ticks[-1]) if is_error else (shape_min, shape_max)
                ax.plot_surface(
                    x_m,
                    y_m,
                    values,
                    rcount=70,
                    ccount=70,
                    linewidth=0,
                    antialiased=True,
                    cmap="rainbow",
                    norm=Normalize(*limits),
                )
                ax.set(
                    xlim=(0, x_m.max()),
                    ylim=(0, y_m.max()),
                    zlim=limits,
                    xticks=np.linspace(0, x_m.max(), 4),
                    yticks=np.linspace(0, y_m.max(), 4)[1:],
                )
                ax.set_title(title, pad=8, fontsize=10)
                ax.set_xlabel("$x$ (m)", labelpad=0)
                ax.set_ylabel("$y$ (m)", labelpad=0)
                ax.set_zlabel(r"$\bar{U}_3$" if not is_error else r"$\Delta\bar{U}_3$", labelpad=-1)
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.zaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                if is_error:
                    ax.set_zticks(error_ticks)
                else:
                    ax.set_zticks([0.0, 0.25, 0.50, 0.75, 1.0])
                ax.tick_params(labelsize=7.5, pad=0)
                ax.set_box_aspect((1, 1, 0.73))
                ax.view_init(elev=25, azim=-60)
            caption = fig.add_subplot(grid[2 * row + 1, :])
            caption.set_axis_off()
            caption.text(0.5, 0.5, f"Case {case_id}", ha="center", va="center", fontsize=10)
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.08)
        plt.close(fig)


def save_training_plot(path: Path, history):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
    ax1.plot(epochs, history["train_loss"], color="#2c7fb8", label="Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Normalised training MSE", color="#2c7fb8")
    ax1.tick_params(axis="y", labelcolor="#2c7fb8")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_mae"], color="#d95f02", label="Validation MAE")
    ax2.set_ylabel("Validation MAE (U3 units)", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax1.set_title("CNN training history")
    fig.tight_layout()
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def write_metrics(path: Path, ids, values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Case_ID", "MAE", "RMSE", "MAC"))
        for case_id, row in zip(ids, values):
            writer.writerow((int(case_id), *(f"{float(v):.8f}" for v in row)))


def write_training_history(path: Path, history):
    """Save one row per epoch so the training curve can be redrawn exactly."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_mse", "validation_mse", "validation_mae"))
        for epoch, train_mse, validation_mse, validation_mae in zip(
            history["epoch"],
            history["train_loss"],
            history["val_mse"],
            history["val_mae"],
        ):
            writer.writerow(
                (
                    int(epoch),
                    f"{train_mse:.10f}",
                    f"{validation_mse:.10f}",
                    f"{validation_mae:.10f}",
                )
            )


def train(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Reading signed SkinNode*_U3 mode shapes...", flush=True)
    train_ids, train_designs, train_modes, x, y = read_skin_modes(args.train_csv)
    test_ids, test_designs, test_modes, test_x, test_y = read_skin_modes(args.test_csv)
    if not np.array_equal(x, test_x) or not np.array_equal(y, test_y):
        raise ValueError("Training and test files do not use the same skin grid")
    if np.intersect1d(train_ids, test_ids).size:
        raise ValueError("Training and fixed-test Case_ID sets overlap")

    order = rng.permutation(len(train_ids))
    validation_count = max(1, round(args.validation_fraction * len(train_ids)))
    validation = np.sort(order[:validation_count])
    training = np.sort(order[validation_count:])
    print(
        f"Development cases: {len(train_ids)}; train/validation: {len(training)}/{len(validation)}; "
        f"fixed test: {len(test_ids)}; grid: {x.shape}; device: {device}",
        flush=True,
    )

    # Train on a coarser representation to keep CPU training practical.  The
    # final prediction is interpolated back to the native 97 x 101 node grid
    # before metrics and figures are generated.
    stride = args.grid_stride
    x_low = x[::stride, ::stride]
    y_low = y[::stride, ::stride]
    train_modes_low = train_modes[:, :, ::stride, ::stride]

    feature_mean = train_designs[training].mean(axis=0)
    feature_std = train_designs[training].std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    mean_mode = train_modes[training].mean(axis=0)
    mean_mode_low = mean_mode[:, ::stride, ::stride]
    residual_scale = max(float(np.sqrt(np.mean((train_modes[training] - mean_mode) ** 2))), 1e-6)

    cache_root = args.cache_root
    spatial_train_np = load_geometry(
        train_designs, x, y, cache_root / "branch_A_development_spatial.npz"
    )
    spatial_test_np = load_geometry(
        test_designs, x, y, cache_root / "branch_A_test_spatial.npz"
    )
    spatial_train = torch.as_tensor(
        spatial_train_np[:, :, ::stride, ::stride], dtype=torch.float32, device=device
    )
    spatial_test = torch.as_tensor(
        spatial_test_np[:, :, ::stride, ::stride], dtype=torch.float32, device=device
    )
    design_train = torch.as_tensor(
        (train_designs - feature_mean) / feature_std, dtype=torch.float32, device=device
    )
    design_test = torch.as_tensor(
        (test_designs - feature_mean) / feature_std, dtype=torch.float32, device=device
    )
    target_train = torch.as_tensor(
        (train_modes_low - mean_mode_low) / residual_scale, dtype=torch.float32, device=device
    )

    model = ConditionalCNN(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    history = {"epoch": [], "train_loss": [], "val_mse": [], "val_mae": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = rng.permutation(training)
        loss_sum = 0.0
        seen = 0
        for start in range(0, len(shuffled), args.batch_size):
            batch = shuffled[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(spatial_train[batch], design_train[batch])
            loss = F.mse_loss(prediction, target_train[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)
            seen += len(batch)

        model.eval()
        with torch.inference_mode():
            val_prediction = model(spatial_train[validation], design_train[validation])
            val_mse = float(F.mse_loss(val_prediction, target_train[validation]).item())
            val_mae = float(F.l1_loss(val_prediction, target_train[validation]).item() * residual_scale)
        train_loss = loss_sum / max(seen, 1)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_mse"].append(val_mse)
        history["val_mae"].append(val_mae)
        scheduler.step(val_mae)
        if val_mae < best_val - 1e-6:
            best_val = val_mae
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:3d}: train loss={train_loss:.6f}, val MAE={val_mae:.6f}, best={best_val:.6f}", flush=True)
        if epoch - best_epoch >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}.", flush=True)
            break

    if best_state is None:
        raise RuntimeError("No valid CNN checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    predicted_low = _predict(
        model,
        spatial_test,
        design_test,
        np.arange(len(test_ids)),
        args.batch_size,
        residual_scale,
        mean_mode_low,
    )
    predicted = upsample_modes(predicted_low, x.shape)
    metrics = mode_scores(test_modes, predicted)

    write_metrics(output / "cnn_test_metrics.csv", test_ids, metrics)
    np.savez_compressed(
        output / "cnn_test_predictions.npz",
        case_id=test_ids,
        x_mm=x,
        y_mm=y,
        abaqus_u3=test_modes[:, 0],
        predicted_u3=predicted[:, 0],
    )
    torch.save(
        {
            "state_dict": best_state,
            "feature_names": FEATURES,
            "feature_mean": torch.from_numpy(feature_mean),
            "feature_std": torch.from_numpy(feature_std),
            "mean_mode": torch.from_numpy(mean_mode),
            "residual_scale": residual_scale,
            "x_mm": torch.from_numpy(x),
            "y_mm": torch.from_numpy(y),
            "training_ids": train_ids[training].tolist(),
            "validation_ids": train_ids[validation].tolist(),
            "test_ids": test_ids.tolist(),
            "best_epoch": best_epoch,
            "validation_mae": best_val,
            "seed": args.seed,
            "grid_shape": list(x.shape),
            "grid_stride": stride,
            "training_grid_shape": list(x_low.shape),
            "base_channels": args.base_channels,
            "model_class": "ConditionalCNN",
        },
        output / "best_cnn_mode_shape_model.pt",
    )
    save_surface_plot(output / "cnn_test_mode_shapes_first2.png", test_ids, x, y, test_modes, predicted)
    save_training_plot(output / "cnn_training_history.png", history)
    write_training_history(output / "training_history.csv", history)
    np.savetxt(
        output / "cnn_summary_metrics.csv",
        np.array([[metrics[:, 0].mean(), metrics[:, 1].mean(), metrics[:, 2].mean()]]),
        delimiter=",",
        header="mean_MAE,mean_RMSE,mean_MAC",
        comments="",
    )
    with (output / "cnn_run_metadata.txt").open("w", encoding="utf-8") as stream:
        stream.write(f"train_csv={args.train_csv}\n")
        stream.write(f"test_csv={args.test_csv}\n")
        stream.write(f"train_cases={len(training)}\nvalidation_cases={len(validation)}\n")
        stream.write(f"fixed_test_cases={len(test_ids)}\ngrid={x.shape[0]}x{x.shape[1]}\n")
        stream.write(f"training_grid={x_low.shape[0]}x{x_low.shape[1]}\ngrid_stride={stride}\n")
        stream.write(f"best_epoch={best_epoch}\nvalidation_MAE={best_val:.8f}\n")
        stream.write(f"test_mean_MAE={metrics[:, 0].mean():.8f}\n")
        stream.write(f"test_mean_RMSE={metrics[:, 1].mean():.8f}\n")
        stream.write(f"test_mean_MAC={metrics[:, 2].mean():.8f}\n")

    print(
        "Fixed-test mean (MAE, RMSE, MAC): "
        f"{metrics.mean(axis=0)}",
        flush=True,
    )
    print(f"Saved CNN model and plots to: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Large safety cap; validation-based early stopping normally ends training earlier.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=25,
        help="Stop after this many epochs without a validation-MAE improvement.",
    )
    parser.add_argument("--base-channels", type=int, default=12)
    parser.add_argument(
        "--grid-stride",
        type=int,
        default=2,
        help="Train on every Nth native node in both directions; predictions are interpolated back.",
    )
    args = parser.parse_args()
    if min(
        args.epochs,
        args.batch_size,
        args.threads,
        args.early_stopping_patience,
        args.base_channels,
        args.grid_stride,
    ) < 1:
        parser.error("epochs, batch-size, threads, patience and base-channels must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("validation-fraction must be between 0 and 1")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
