import torch
from tinyyolov2 import TinyYoloV2
from utils.dataloader import VOCDataLoaderPerson
from utils.augment  import VOCDataLoaderPersonAug
from utils.train_utils import train_yolo, freeze_layers
from utils.sanity  import visualize_batch

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Visualize a few augmented samples first (check bboxes still align)
aug_loader = VOCDataLoaderPersonAug(train=True, batch_size=8, shuffle=True,
                                    num_workers=0)
visualize_batch(aug_loader, num_images=4, prefix="aug_check")

# Full augmented training loader (multi-worker)
loader_train = VOCDataLoaderPersonAug(train=True, batch_size=64,
                                      shuffle=True, num_workers=2)
loader_test  = VOCDataLoaderPerson(train=False, batch_size=1)

# Start from the best model of Task 1
net = TinyYoloV2(num_classes=1).to(device)
net.load_state_dict(torch.load("person_best.pt"))
freeze_layers(net, layer_ids=range(1, 7))   # unfreeze a bit more this round

history, best_ap = train_yolo(net, loader_train, loader_test, device,
                              num_epochs=12, lr=3e-4,
                              save_path="person_best_aug.pt",
                              coord_prefill=0, use_cosine=True)
print(f"Augmented best AP: {best_ap:.4f}")