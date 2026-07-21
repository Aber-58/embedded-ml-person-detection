import torch
from tinyyolov2 import TinyYoloV2
from utils.dataloader import VOCDataLoaderPerson
from utils.train_utils import train_yolo, evaluate_ap, freeze_layers
from utils.baseline import baseline_ap
from utils.sanity import overfit_one_batch

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Baseline
baseline = baseline_ap(weights="voc_pretrained.pt", num_samples=300, device=device)

# Model
net = TinyYoloV2(num_classes=1)
sd = torch.load("voc_pretrained.pt")
net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("conv9")},
                    strict=False)
net = net.to(device)
freeze_layers(net, layer_ids=range(1, 8))   # conv8 stays trainable

# Data
loader_train = VOCDataLoaderPerson(train=True, batch_size=64, shuffle=True)
loader_test  = VOCDataLoaderPerson(train=False, batch_size=1)

# Train
history, best_ap = train_yolo(net, loader_train, loader_test, device,
                              num_epochs=15, lr=1e-4,
                              save_path="person_best.pt",
                              num_eval_samples=200, coord_prefill=12800,use_cosine=True)
print(f"Best AP: {best_ap:.4f}  (baseline was {baseline:.4f})")