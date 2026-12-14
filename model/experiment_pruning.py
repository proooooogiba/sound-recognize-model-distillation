import argparse
import json
from pathlib import Path

import experiment as exp
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema

CHANNELS = 32
EPOCHS = 15
VARIANTS = ("baseline_fp32", "baseline_int8", "pruned_fp32", "pruned_int8")


def model_ops(path):
    flatbuffer = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = flatbuffer.Subgraphs(0)
    return [
        (flatbuffer.OperatorCodes(op.OpcodeIndex()).BuiltinCode(), op.InputsAsNumpy())
        for op in (graph.Operators(index) for index in range(graph.OperatorsLength()))
    ]


def restore_model(path):
    model = exp.make_model()
    engine = exp.make_interpreter(path)
    weights = []
    for opcode, inputs in model_ops(path):
        if opcode == schema.BuiltinOperator.CONV_2D:
            kernel = engine.get_tensor(inputs[1]).transpose(1, 2, 3, 0)
        elif opcode == schema.BuiltinOperator.FULLY_CONNECTED:
            kernel = engine.get_tensor(inputs[1]).T
        else:
            continue
        weights.extend((kernel, engine.get_tensor(inputs[2])))
    model.set_weights(weights)
    return model, engine


def prune(model):
    layers = exp.tf.keras.layers
    first, second, pool, last, average, dense = model.layers
    config = last.get_config()
    config["filters"] = CHANNELS
    smaller = exp.tf.keras.Sequential([
        layers.Input(exp.INPUT_SHAPE, name="logmel"),
        type(first).from_config(first.get_config()),
        type(second).from_config(second.get_config()),
        type(pool).from_config(pool.get_config()),
        layers.Conv2D.from_config(config),
        type(average).from_config(average.get_config()),
        type(dense).from_config(dense.get_config()),
    ], name="pruned_impulse_cnn")

    kernel, bias = last.get_weights()
    dense_kernel, dense_bias = dense.get_weights()
    keep = np.sort(np.argsort(np.abs(kernel).sum(axis=(0, 1, 2)), kind="stable")[-CHANNELS:])
    smaller.set_weights([
        *first.get_weights(), *second.get_weights(),
        kernel[..., keep], bias[keep], dense_kernel[keep, :], dense_bias,
    ])
    assert smaller.count_params() == 14_147
    return smaller


def fine_tune(model, waves, x, y, train_ids, val_ids, seed):
    rng = np.random.default_rng(seed)
    train_x = np.concatenate([x[train_ids]] + [
        np.stack([exp.logmel(exp.augment(waves[i], rng)) for i in train_ids])
        for _ in range(exp.AUGMENTATIONS)
    ])
    train_y = np.tile(y[train_ids], exp.AUGMENTATIONS + 1)
    weights = len(train_y) / (3 * np.bincount(train_y))
    loss = exp.tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=exp.tf.keras.optimizers.Adam(learning_rate=0.0003), loss=loss)

    def validation_key():
        logits = model(x[val_ids], training=False).numpy()
        f1 = exp.scores(y[val_ids], logits.argmax(axis=1))["macro_f1"]
        return f1, -float(loss(y[val_ids], logits))

    best_key, best_weights, best_epoch = validation_key(), model.get_weights(), 0
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), exp.BATCH):
            ids = order[start:start + exp.BATCH]
            model.train_on_batch(train_x[ids], train_y[ids], sample_weight=weights[train_y[ids]])
        key = validation_key()
        if key > best_key:
            best_key, best_weights, best_epoch = key, model.get_weights(), epoch
    model.set_weights(best_weights)
    return best_epoch


def metric_row(truth, predicted, timings):
    result = exp.scores(truth, predicted)
    return {
        "test_windows": len(truth),
        "macro_f1": result["macro_f1"],
        "accuracy": result["accuracy"],
        **{f"recall_{label}": recall for label, recall in zip(exp.LABELS, result["recall"])},
        "other_as_event": sum(result["confusion"][2][:2]),
        "other_windows": sum(result["confusion"][2]),
        "timed_invocations": len(timings),
        **exp.quantiles(timings),
    }


def run(data, baseline, models):
    if baseline.resolve() == models.resolve():
        raise ValueError("Choose a separate output directory for the pruned models.")
    waves, y, folds, files, categories = exp.load_data(data)
    x = np.stack([exp.logmel(wave) for wave in waves])
    models.mkdir(parents=True, exist_ok=True)
    predictions = {name: np.full(len(y), -1) for name in VARIANTS}
    before_tuning = np.full(len(y), -1)
    times = {name: [] for name in VARIANTS}
    model_info, by_fold = {}, []
    for fold in range(1, 6):
        val_fold = fold % 5 + 1
        train_ids = np.flatnonzero((folds != fold) & (folds != val_fold))
        val_ids = np.flatnonzero(folds == val_fold)
        test_ids = np.flatnonzero(folds == fold)
        exp.tf.keras.backend.clear_session()
        seed = exp.SEED + fold
        exp.tf.keras.utils.set_random_seed(seed)
        original_fp32 = baseline / f"fold{fold}_fp32.tflite"
        original_int8 = baseline / f"fold{fold}_int8.tflite"
        original, original_engine = restore_model(original_fp32)
        smaller = prune(original)
        before_tuning[test_ids] = smaller(x[test_ids], training=False).numpy().argmax(axis=1)
        epoch = fine_tune(smaller, waves, x, y, train_ids, val_ids, seed)
        paths = {mode: models / f"fold{fold}_{mode}.tflite" for mode in ("fp32", "int8")}
        exp.export_pair(smaller, x[train_ids], paths)
        assert [opcode for opcode, _ in model_ops(paths["int8"])] == [
            opcode for opcode, _ in model_ops(original_int8)
        ]
        variants = dict(zip(VARIANTS, (original_fp32, original_int8, paths["fp32"], paths["int8"])))
        engines = {"baseline_fp32": original_engine}
        engines.update({name: exp.make_interpreter(path) for name, path in variants.items()
                        if name != "baseline_fp32"})
        features = {}
        for name, engine in engines.items():
            mode = name.rsplit("_", 1)[1]
            input_details, output_details = engine.get_input_details()[0], engine.get_output_details()[0]
            assert input_details["shape"].tolist() == [1, *exp.INPUT_SHAPE]
            assert output_details["shape"].tolist() == [1, len(exp.LABELS)]
            dtype = np.int8 if mode == "int8" else np.float32
            assert input_details["dtype"] == output_details["dtype"] == dtype
            evidence = exp.tensor_evidence(engine, mode)
            info = {
                "parameters": (smaller if name.startswith("pruned_") else original).count_params(),
                "tflite_bytes": variants[name].stat().st_size,
                "conv2_activation_pair_bytes": evidence["pair_activation_bytes"],
            }
            assert model_info.setdefault(name, info) == info
            features[name] = exp.prepare(x[test_ids], input_details)
            predictions[name][test_ids] = exp.evaluate(engine, features[name])
        np.testing.assert_array_equal(
            original(x[test_ids], training=False).numpy().argmax(axis=1),
            predictions["baseline_fp32"][test_ids],
        )
        fold_times = exp.timestamped_inference(fold, engines, features)
        for name, latencies in fold_times.items():
            times[name].extend(latencies)
            by_fold.append({
                "test_fold": fold, "validation_fold": val_fold, "variant": name,
                "fine_tune_epoch": epoch if name.startswith("pruned_") else "",
                **metric_row(y[test_ids], predictions[name][test_ids], latencies),
            })
        print(f"Fold {fold} complete, selected fine-tuning epoch {epoch}", flush=True)

    assert all(np.all(pred >= 0) for pred in [*predictions.values(), before_tuning])
    metrics = [
        {"variant": name, **model_info[name], **metric_row(y, pred, times[name])}
        for name, pred in predictions.items()
    ]
    exp.write_csv(models / "metrics.csv", metrics)
    exp.write_csv(models / "fold_metrics.csv", by_fold)
    exp.write_csv(models / "predictions.csv", [
        {"fold": folds[i], "file": file, "category": categories[i], "truth": exp.LABELS[y[i]],
         **{name: exp.LABELS[pred[i]] for name, pred in predictions.items()},
         "pruned_fp32_before_tuning": exp.LABELS[before_tuning[i]]}
        for i, file in enumerate(files)
    ])
    print(f"{exp.host_processor()}, TFLite single thread", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prune, fine-tune and quantize the ESP32 audio model.")
    parser.add_argument("--data", type=Path, default=exp.MODEL_DIR / "data" / "esc50")
    parser.add_argument("--baseline", type=Path, default=exp.MODEL_DIR / "results" / "models",
                        help="Directory with the models exported by experiment.py")
    parser.add_argument("--out", type=Path, default=exp.MODEL_DIR / "results" / "pruned",
                        help="Output directory for the pruned TFLite models")
    args = parser.parse_args()
    run(args.data, args.baseline, args.out)
