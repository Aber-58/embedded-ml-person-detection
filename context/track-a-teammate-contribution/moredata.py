import torch
from tinyyolov2 import TinyYoloV2
from utils.augment  import VOCTransformAug
from utils.moredata import VOCDataLoaderPerson0712
from utils.dataloader import VOCDataLoaderPerson
from utils.train_utils import train_yolo, freeze_layers

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

train_tf = VOCTransformAug(train=True, only_person=True)

loader_train = VOCDataLoaderPerson0712(train=True, batch_size=64, shuffle=True,
                                       num_workers=2, transform=train_tf)
loader_test  = VOCDataLoaderPerson(train=False, batch_size=1)   # keep VOC12 test

net = TinyYoloV2(num_classes=1).to(device)
net.load_state_dict(torch.load("person_best_aug.pt"))
freeze_layers(net, layer_ids=range(1, 6))

history, best_ap = train_yolo(net, loader_train, loader_test, device,
                              num_epochs=12, lr=3e-4,
                              save_path="person_best_moredata.pt",
                              coord_prefill=0, use_cosine=True)
print(f"More-data best AP: {best_ap:.4f}")