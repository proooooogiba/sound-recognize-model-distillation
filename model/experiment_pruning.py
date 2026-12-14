import argparse
from pathlib import Path
from time import perf_counter_ns

import experiment as exp
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema

CHANNELS = 32
EPOCHS = 15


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


def compare_latency(models):
    timings = {name: [] for name in models}
    for engine, windows in models.values():
        input_id = engine.get_input_details()[0]["index"]
        for index in range(exp.WARMUPS):
            engine.set_tensor(input_id, windows[index % len(windows)][None, ...])
            engine.invoke()
    for block in range(exp.BLOCKS):
        names = list(models)
        if block % 2:
            names.reverse()
        for name in names:
            engine, windows = models[name]
            input_id = engine.get_input_details()[0]["index"]
            for index in range(exp.RUNS):
                window = windows[(block * exp.RUNS + index) % len(windows)]
                engine.set_tensor(input_id, window[None, ...])
                start = perf_counter_ns()
                engine.invoke()
                timings[name].append((perf_counter_ns() - start) / 1_000)
    return timings


def run(data, baseline, models):
    if baseline.resolve() == models.resolve():
        raise ValueError("Choose a separate output directory for the pruned models.")
    waves, y, folds, _, _ = exp.load_data(data)
    x = np.stack([exp.logmel(wave) for wave in waves])
    models.mkdir(parents=True, exist_ok=True)
    predictions = {name: np.full(len(y), -1) for name in (
        "baseline FP32", "pruned FP32 before fine-tuning", "pruned FP32",
        "baseline INT8", "pruned INT8",
    )}
    times = {name: [] for name in ("baseline INT8", "pruned INT8")}
    sizes = {name: [] for name in times}
    for fold in range(1, 6):
        val_fold = fold % 5 + 1
        train_ids = np.flatnonzero((folds != fold) & (folds != val_fold))
        val_ids = np.flatnonzero(folds == val_fold)
        test_ids = np.flatnonzero(folds == fold)
        exp.tf.keras.backend.clear_session()
        seed = exp.SEED + fold
        exp.tf.keras.utils.set_random_seed(seed)
        original, original_engine = restore_model(baseline / f"fold{fold}_fp32.tflite")
        predictions["baseline FP32"][test_ids] = exp.evaluate(original_engine, x[test_ids])
        np.testing.assert_array_equal(
            original(x[test_ids], training=False).numpy().argmax(axis=1),
            predictions["baseline FP32"][test_ids],
        )
        smaller = prune(original)
        predictions["pruned FP32 before fine-tuning"][test_ids] = (
            smaller(x[test_ids], training=False).numpy().argmax(axis=1)
        )
        epoch = fine_tune(smaller, waves, x, y, train_ids, val_ids, seed)
        paths = {mode: models / f"fold{fold}_{mode}.tflite" for mode in ("fp32", "int8")}
        exp.export_pair(smaller, x[train_ids], paths)
        predictions["pruned FP32"][test_ids] = exp.evaluate(exp.make_interpreter(paths["fp32"]), x[test_ids])

        engines = {}
        original_int8 = baseline / f"fold{fold}_int8.tflite"
        assert [opcode for opcode, _ in model_ops(paths["int8"])] == [
            opcode for opcode, _ in model_ops(original_int8)
        ]
        for name, path in zip(times, (original_int8, paths["int8"])):
            engine = exp.make_interpreter(path)
            assert all(np.dtype(tensor["dtype"]).kind != "f" for tensor in engine.get_tensor_details())
            input_details, output_details = engine.get_input_details()[0], engine.get_output_details()[0]
            assert input_details["shape"].tolist() == [1, *exp.INPUT_SHAPE]
            assert output_details["shape"].tolist() == [1, len(exp.LABELS)]
            assert input_details["dtype"] == output_details["dtype"] == np.int8
            windows = exp.prepare(x[test_ids], input_details)
            predictions[name][test_ids] = exp.evaluate(engine, windows)
            sizes[name].append(path.stat().st_size)
            engines[name] = engine, windows
        for name, latencies in compare_latency(engines).items():
            times[name].extend(latencies)
        fold_f1 = {
            name: exp.scores(y[test_ids], pred[test_ids])["macro_f1"] for name, pred in predictions.items()
        }
        print(f"Fold {fold}, validation selected epoch {epoch}: {fold_f1}", flush=True)

    print(f"{exp.host_processor()}, TFLite single thread", flush=True)
    for name, pred in predictions.items():
        assert np.all(pred >= 0)
        print(name, exp.scores(y, pred), flush=True)
        if name in times:
            print(f"  bytes per fold: {sizes[name]}, invoke: {exp.quantiles(times[name])}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prune, fine-tune and quantize the ESP32 audio model.")
    parser.add_argument("--data", type=Path, default=exp.MODEL_DIR / "data" / "esc50")
    parser.add_argument("--baseline", type=Path, default=exp.MODEL_DIR / "results" / "models",
                        help="Directory with the models exported by experiment.py")
    parser.add_argument("--out", type=Path, default=exp.MODEL_DIR / "results" / "pruned",
                        help="Output directory for the pruned TFLite models")
    args = parser.parse_args()
    run(args.data, args.baseline, args.out)
