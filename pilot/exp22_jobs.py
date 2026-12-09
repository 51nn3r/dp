"""Experiment 22 for the GPU gate: CIFAR-10 (cells_cifar.py): the looped cell system (one conv block rewriting the
cells) trained by the Dreamer or by gradient descent, against a ResNet (same block, untied), plain CNNs and ViTs
trained by gradient descent. Usage: python3 exp22_jobs.py DATA_DIR > runs/exp22_jobs.json
(DATA_DIR: the folder with data_batch_1..5.bin and test_batch.bin, listed in the gate's read_dirs)."""
import json
import sys

data = sys.argv[1]
jobs = []
arms = {"loop64_dr0.1": ["--method", "dreamer", "--beta", "0.1"],
        "loop64_dr0.1_sn": ["--method", "dreamer", "--beta", "0.1", "--norm", "sample"],
        "loop64_dr0.3": ["--method", "dreamer", "--beta", "0.3"],
        "loop64_bptt": ["--method", "bptt"],
        "loop64_bptt_n4": ["--method", "bptt", "--nmin", "4"],
        "loop64_tp0.1_n4": ["--method", "dreamer", "--prop", "tp", "--beta", "0.1", "--nmin", "4"],
        "loop64_tp0.1": ["--method", "dreamer", "--prop", "tp", "--beta", "0.1"],
        "loop96_dr0.1": ["--method", "dreamer", "--beta", "0.1", "--width", "96"],
        "loop96_bptt": ["--method", "bptt", "--width", "96"],
        "resnet64": ["--method", "resnet"],
        "cnn18": ["--method", "cnn", "--cnn_w", "18"],
        "cnn27": ["--method", "cnn", "--cnn_w", "27"],
        "vit64": ["--method", "vit", "--vit_d", "64"],
        "vit96": ["--method", "vit", "--vit_d", "96"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c22_cifar_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--data", data, "--epochs", "30", "--seed", str(s), "--device", "cuda:0",
                                                "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
