"""Reproduce the same-fold FP32/INT8 comparison for the ESP32 audio project."""

# Set thread and determinism controls before importing TensorFlow and NumPy.
import os

for name, value in (
    ("TF_CPP_MIN_LOG_LEVEL", "2"),
    ("TF_ENABLE_ONEDNN_OPTS", "0"),
    ("TF_DETERMINISTIC_OPS", "1"),
    ("CUDA_VISIBLE_DEVICES", "-1"),
    ("TF_NUM_INTRAOP_THREADS", "1"),
    ("TF_NUM_INTEROP_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("OMP_NUM_THREADS", "1"),
):
    os.environ[name] = value

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

from fetch_esc50 import CLASSES, ESC_REV

MODEL_DIR = Path(__file__).resolve().parent
LABELS = ("clap", "knock", "other")
SR = 8_000
WINDOW = 4_000
PRETRIGGER = 1_000
FRAME, HOP, NFFT, MELS = 160, 80, 256, 24
INPUT_SHAPE = (1 + (WINDOW - FRAME) // HOP, MELS, 1)
SEED, BATCH, EPOCHS = 2026, 24, 40
AUGMENTATIONS = 2
PEAK_PAIR = 25 * 12 * (16 + 32)
WARMUPS, BLOCKS, RUNS = 60, 8, 250

warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow.lite")
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


def make_mel_matrix():
    """Triangular HTK mel bank over 80–3700 Hz, without area normalization."""
    edge_freqs = 700 * (
        10 ** (np.linspace(
            2595 * np.log10(1 + 80 / 700),
            2595 * np.log10(1 + 3700 / 700),
            MELS + 2,
        ) / 2595) - 1
    )
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)[:, None]
    rising = (freqs - edge_freqs[:-2]) / np.diff(edge_freqs)[:-1]
    falling = (edge_freqs[2:] - freqs) / np.diff(edge_freqs)[1:]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


MEL_MATRIX = make_mel_matrix()
HANN = np.hanning(FRAME).astype(np.float32)


def logmel(audio):
    """Return a fixed-range log-mel window, relative to the peak mel energy."""
    signal = audio - audio.mean()
    frames = np.lib.stride_tricks.sliding_window_view(signal, FRAME)[::HOP]
    spectrum = np.fft.rfft(frames * HANN, n=NFFT)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
    energy = power @ MEL_MATRIX
    peak = float(energy.max())
    if peak < 1e-10:
        return np.zeros(INPUT_SHAPE, dtype=np.float32)
    # A 60 dB floor reduces the influence of very weak bins and bounds INT8 input.
    decibels = 10.0 * np.log10(np.maximum(energy / peak, 1e-6))
    return ((decibels + 60) / 60).astype(np.float32)[..., None]


def event_window(path):
    """Form one proxy-triggered event from each original five-second clip."""
    rate, pcm = wavfile.read(path)
    if pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Expected mono PCM16: {path}")
    common = math.gcd(rate, SR)
    x = resample_poly(pcm.astype(np.float32) / 32768, SR // common, rate // common)
    x = x - x.mean()
    # Peak of 10-ms smoothed energy. Searching the complete clip is offline only.
    envelope = np.convolve(x * x, np.ones(80, dtype=np.float32) / 80, mode="same")
    peak = int(np.argmax(envelope))
    padded = np.pad(x, (PRETRIGGER, WINDOW - PRETRIGGER))
    return padded[peak:peak + WINDOW]


def load_data(root):
    waves, labels, folds, names, categories = [], [], [], [], []
    with (root / "meta" / "esc50.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            category = row["category"]
            if category not in CLASSES:
                continue
            name = row["filename"]
            waves.append(event_window(root / "audio" / name))
            labels.append(CLASSES[category])
            folds.append(int(row["fold"]))
            names.append(name)
            categories.append(category)
    counts = np.bincount(labels, minlength=3).tolist()
    if counts != [40, 40, 200]:
        raise ValueError(f"Unexpected split: {counts}")
    return np.stack(waves), np.array(labels), np.array(folds), names, categories


def augment(wave, rng):
    """Perturb only training audio, using zero-padded shifts and low white noise."""
    shift = int(rng.integers(-240, 241))
    shifted = np.roll(wave, shift)
    if shift > 0:
        shifted[:shift] = 0
    if shift < 0:
        shifted[shift:] = 0
    rms = np.sqrt(np.mean(shifted ** 2))
    noise_rms = rms * 10 ** (-rng.uniform(18, 35) / 20)
    shifted += rng.normal(0, noise_rms, len(wave)).astype(np.float32)
    return shifted


def make_model():
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(INPUT_SHAPE, name="logmel"),
        layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(3, name="logits"),
    ], name="impulse_cnn")


def scores(truth, predicted):
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    tp = confusion.diagonal()
    actual = confusion.sum(axis=1)
    called = confusion.sum(axis=0)
    f1 = np.divide(2 * tp, actual + called, out=np.zeros(3), where=(actual + called) > 0)
    recall = np.divide(tp, actual, out=np.zeros(3), where=actual > 0)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(tp.sum() / confusion.sum()),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "confusion": confusion.tolist(),
        "other_as_event_fraction": float(confusion[2, :2].sum() / actual[2]),
    }


def train(waves, x, y, train_ids, val_ids, fold):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    # Each training clip has one unchanged window and two fixed augmented views.
    train_x = np.concatenate([x[train_ids]] + [
        np.stack([logmel(augment(waves[i], rng)) for i in train_ids])
        for _ in range(AUGMENTATIONS)
    ])
    train_y = np.tile(y[train_ids], AUGMENTATIONS + 1)
    weights = len(train_y) / (3 * np.bincount(train_y))
    model = make_model()
    steps = math.ceil(len(train_y) / BATCH)
    schedule = tf.keras.optimizers.schedules.CosineDecay(0.002, EPOCHS * steps, alpha=0.1)
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(schedule), loss=loss)

    best_key, best_weights, best_epoch = (-1, -np.inf), None, None
    for epoch in range(1, EPOCHS + 1):
        shuffled = rng.permutation(len(train_y))
        for start in range(0, len(train_y), BATCH):
            ids = shuffled[start:start + BATCH]
            model.train_on_batch(train_x[ids], train_y[ids], sample_weight=weights[train_y[ids]])
        logits = model(x[val_ids], training=False).numpy()
        f1 = scores(y[val_ids], logits.argmax(axis=1))["macro_f1"]
        val_loss = float(loss(y[val_ids], logits))
        key = (f1, -val_loss)
        if key > best_key:
            best_key, best_weights, best_epoch = key, model.get_weights(), epoch
    model.set_weights(best_weights)
    return model, best_epoch, best_key[0]


def export_pair(model, calibration_x, paths):
    # Export the same selected checkpoint twice. Calibration is forward-only.
    with tempfile.TemporaryDirectory() as directory:
        model.export(directory, verbose=False)
        for mode in ("fp32", "int8"):
            converter = tf.lite.TFLiteConverter.from_saved_model(directory)
            if mode == "int8":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]

                def representative():
                    # Float features from all 168 original train clips, batch=1.
                    for window in calibration_x:
                        yield [window[None, ...]]

                converter.representative_dataset = representative
                # Require INT8 kernels and INT8 boundaries. No float fallback.
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            paths[mode].write_bytes(converter.convert())


def make_interpreter(path):
    resolver = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    interpreter = tf.lite.Interpreter(
        model_path=str(path), num_threads=1, experimental_op_resolver_type=resolver
    )
    interpreter.allocate_tensors()
    return interpreter


def prepare(x, details):
    if details["dtype"] == np.float32:
        return x
    scale, zero = details["quantization"]
    if details["dtype"] != np.int8 or scale <= 0:
        raise ValueError(f"Unexpected input quantization: {details}")
    return np.clip(np.rint(x / scale + zero), -128, 127).astype(np.int8)


def evaluate(interpreter, inputs):
    input_id = interpreter.get_input_details()[0]["index"]
    output_id = interpreter.get_output_details()[0]["index"]
    labels = []
    for x in inputs:
        interpreter.set_tensor(input_id, x[None, ...])
        interpreter.invoke()
        # Output uses one positive affine scale shared by the three logits.
        labels.append(int(interpreter.get_tensor(output_id)[0].argmax()))
    return np.array(labels)


def timestamped_inference(fold, engines, features):
    """Measure invoke() with the same sample order and alternating block order."""
    timings = {mode: [] for mode in engines}
    input_ids = {mode: engine.get_input_details()[0]["index"] for mode, engine in engines.items()}
    for mode, engine in engines.items():
        for index in range(WARMUPS):
            engine.set_tensor(input_ids[mode], features[mode][index % len(features[mode])][None, ...])
            engine.invoke()

    for block in range(BLOCKS):
        modes = list(engines)
        if (fold + block) % 2 == 0:
            modes.reverse()
        for mode in modes:
            engine = engines[mode]
            windows = features[mode]
            for index in range(RUNS):
                window = windows[(block * RUNS + index) % len(windows)]
                engine.set_tensor(input_ids[mode], window[None, ...])
                start = perf_counter_ns()
                engine.invoke()
                timings[mode].append((perf_counter_ns() - start) / 1_000)
    return timings


def tensor_evidence(engine, mode):
    tensors = engine.get_tensor_details()
    if mode == "int8":
        assert not any(np.dtype(item["dtype"]).kind == "f" for item in tensors)
        assert engine.get_input_details()[0]["dtype"] == np.int8
        assert engine.get_output_details()[0]["dtype"] == np.int8
    activations = []
    for shape in ([1, 25, 12, 16], [1, 25, 12, 32]):
        matches = [t for t in tensors if t["shape"].tolist() == shape]
        assert len(matches) == 1, matches
        activations.append(int(np.prod(shape)) * matches[0]["dtype"]().itemsize)
    expected = PEAK_PAIR * (4 if mode == "fp32" else 1)
    assert sum(activations) == expected
    return {
        "pair_activation_bytes": sum(activations),
        "activation_pair_components_bytes": activations,
        "input_quantization": list(engine.get_input_details()[0]["quantization"]),
        "output_quantization": list(engine.get_output_details()[0]["quantization"]),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        output = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def quantiles(values):
    return {"p50_us": float(np.quantile(values, 0.5)), "p95_us": float(np.quantile(values, 0.95))}


def host_processor():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor()


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    models.mkdir(exist_ok=True)
    waves, y, folds, filenames, categories = load_data(data)
    x = np.stack([logmel(wave) for wave in waves])
    by_fold, predictions, all_timings = [], [], []
    for fold in range(1, 6):
        val_fold = fold % 5 + 1
        train_ids = np.flatnonzero((folds != fold) & (folds != val_fold))
        val_ids = np.flatnonzero(folds == val_fold)
        test_ids = np.flatnonzero(folds == fold)
        model, epoch, val_f1 = train(waves, x, y, train_ids, val_ids, fold)
        assert model.count_params() == 18_819
        paths = {mode: models / f"fold{fold}_{mode}.tflite" for mode in ("fp32", "int8")}
        export_pair(model, x[train_ids], paths)
        engines = {mode: make_interpreter(path) for mode, path in paths.items()}
        inputs = {mode: prepare(x[test_ids], engine.get_input_details()[0]) for mode, engine in engines.items()}
        timings = timestamped_inference(fold, engines, inputs)
        details = {}
        for mode, engine in engines.items():
            evidence = tensor_evidence(engine, mode)
            predicted = evaluate(engine, inputs[mode])
            details[mode] = {
                **scores(y[test_ids], predicted),
                **quantiles(timings[mode]),
                **evidence,
                "model_bytes": paths[mode].stat().st_size,
            }
            for i, pred in zip(test_ids, predicted):
                predictions.append({
                    "fold": fold, "file": filenames[i], "original_category": categories[i],
                    "truth": LABELS[y[i]], "mode": mode, "prediction": LABELS[pred],
                })
            for index, dt in enumerate(timings[mode]):
                all_timings.append({
                    "fold": fold, "mode": mode, "block": index // RUNS + 1,
                    "sample": index % RUNS + 1, "invoke_us": dt,
                })

        by_fold.append({"test_fold": fold, "val_fold": val_fold,
                       "selected_epoch": epoch, "val_macro_f1": val_f1, **details})
        print(f"fold={fold} epoch={epoch} macro_f1 FP32={details['fp32']['macro_f1']:.3f}"
              f" INT8={details['int8']['macro_f1']:.3f}"
              f" p50_us FP32={details['fp32']['p50_us']:.1f} INT8={details['int8']['p50_us']:.1f}",
              flush=True)

    summary = {}
    for mode in ("fp32", "int8"):
        rows = [row for row in predictions if row["mode"] == mode]
        summary[mode] = {
            **scores([LABELS.index(row["truth"]) for row in rows],
                     [LABELS.index(row["prediction"]) for row in rows]),
            **quantiles([row["invoke_us"] for row in all_timings if row["mode"] == mode]),
            "mean_fold_macro_f1": float(np.mean([f[mode]["macro_f1"] for f in by_fold])),
            "fold_macro_f1": [f[mode]["macro_f1"] for f in by_fold],
            "model_bytes": by_fold[0][mode]["model_bytes"],
            "pair_activation_bytes": by_fold[0][mode]["pair_activation_bytes"],
        }
        assert len({f[mode]["model_bytes"] for f in by_fold}) == 1
    pair = {(r["mode"], r["file"]): r["prediction"] for r in predictions}
    summary["prediction_disagreements"] = sum(
        pair["fp32", name] != pair["int8", name] for name in filenames
    )
    metadata = {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": host_processor(), "tensorflow": tf.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "esc50_revision": ESC_REV,
        "seed_base": SEED, "warmups_per_model_fold": WARMUPS,
        "measured_blocks": BLOCKS, "measured_runs_per_block": RUNS, "cpu_threads": 1,
        "delegate": "disabled", "parameters": 18819, "conv_dense_macs": 2421072,
    }
    report = {"metadata": metadata, "summary": summary, "folds": by_fold}
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "latency.csv", all_timings)
    write_csv(out / "fold_metrics.csv", [
        {"test_fold": row["test_fold"], "validation_fold": row["val_fold"],
         "selected_epoch": row["selected_epoch"], "mode": mode,
         **{key: row[mode][key] for key in (
             "macro_f1", "accuracy", "other_as_event_fraction", "p50_us", "p95_us",
             "model_bytes", "pair_activation_bytes"
         )}}
        for row in by_fold for mode in ("fp32", "int8")
    ])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=MODEL_DIR / "data" / "esc50")
    parser.add_argument("--out", type=Path, default=MODEL_DIR / "results")
    args = parser.parse_args()
    run(args.data, args.out)
