import torch
from tinyyolov2 import TinyYoloV2
from utils.augment import VOCDataLoaderPersonAug
from utils.dataloader import VOCDataLoaderPerson
from utils.prune import iterative_prune, load_pruned
from utils.reporting import print_results_table, plot_pruning_curve
from utils.train_utils import evaluate_ap
from utils.bench import benchmark_fps

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load best trained (un-fused, BN present) model
net = TinyYoloV2(num_classes=1).to(device)
net.load_state_dict(torch.load("person_best_aug.pt"))  # or _moredata

loader_train = VOCDataLoaderPersonAug(train=True, batch_size=64,
                                      shuffle=True, num_workers=2)
loader_test  = VOCDataLoaderPerson(train=False, batch_size=1)

results = iterative_prune(
    net, loader_train, loader_test, device,
    step_ratios=(0.05, 0.05, 0.05, 0.05, 0.05),
    retrain_epochs=4, retrain_lr=1e-4,
    save_dir="checkpoints/pruned", mode="global")

print_results_table(results)
plot_pruning_curve(results, save_path="pruning_curve.png",
                   baseline_ap=results[0]["ap"], target_fps=15)

# Reload the last one
final = load_pruned(results[-1]["path"], device=device)
print("Final pruned model channels:", final.channels)