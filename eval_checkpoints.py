"""Independently re-evaluate a list of checkpoints with one consistent AP methodology
(11-point interpolated AP, first N images of the VOC person-filtered validation split,
confidence threshold 0.0, NMS 0.5).

Exists because a training log doesn't always match what actually shipped: one of the training
runs this pipeline was built to deploy had a log describing a gentler pruning schedule than the
checkpoint files on disk actually contained (an artifact of a later, more aggressive run
overwriting the same filenames without the log being regenerated). Only an independent, fresh
measurement can be trusted over a changelog - see the README's "rigor note."

    python3 eval_checkpoints.py checkpoint_a.pt checkpoint_b.pt ...
"""
import argparse
import json
import time

import torch
import tqdm

from utils.model_utils import load_any_model
from utils.dataloader import VOCDataLoaderPerson
from utils.ap import precision_recall_levels, ap as compute_ap
from utils.yolo import nms, filter_boxes


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def evaluate(model, loader, device, num_samples):
    model.eval()
    precisions, recalls = [], []
    with torch.no_grad():
        for idx, (input, target) in tqdm.tqdm(enumerate(loader), total=num_samples, leave=False):
            input = input.to(device)
            output = model(input, yolo=True)
            if output.is_cuda:
                output = output.cpu()
            output = filter_boxes(output, 0.0)
            output = nms(output, 0.5)
            precision, recall = precision_recall_levels(target[0], output[0])
            precisions.append(precision)
            recalls.append(recall)
            if idx == num_samples - 1:
                break
    return compute_ap(precisions, recalls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="one or more .pt checkpoint paths")
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    loader = VOCDataLoaderPerson(train=False, batch_size=1)

    results = []
    for path in args.checkpoints:
        t0 = time.perf_counter()
        try:
            model = load_any_model(path, device=device)
        except Exception as e:
            print(f"{path}: FAILED TO LOAD ({e})")
            continue
        params = num_params(model)
        the_ap = evaluate(model, loader, device, args.num_samples)
        dt = time.perf_counter() - t0
        print(f"{path:>40}: AP={the_ap:.4f}  params={params / 1e6:6.2f}M  ({dt:.0f}s)")
        results.append({"checkpoint": path, "ap": the_ap, "params": params})

    with open(args.output, "w") as fd:
        json.dump(results, fd, indent=2)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
