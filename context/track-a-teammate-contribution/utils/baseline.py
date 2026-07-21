import torch, tqdm
from tinyyolov2 import TinyYoloV2
from utils.dataloader import VOCDataLoaderPerson
from utils.yolo import filter_boxes, nms
from utils.ap import precision_recall_levels, ap

PERSON_CLASS = 14  # index in dataloader.CLASSES

def _remap_person_only(pred_list):
    """Keep only class-14 predictions and relabel them to class 0."""
    out = []
    for p in pred_list:
        if p.numel() == 0:
            out.append(p); continue
        m = p[:, -1].long() == PERSON_CLASS
        q = p[m].clone()
        if q.numel() > 0:
            q[:, -1] = 0.0
        out.append(q)
    return out

@torch.no_grad()
def baseline_ap(weights="voc_pretrained.pt", num_samples=300,
                device="cuda", conf=0.0, nms_thr=0.5):
    net = TinyYoloV2(num_classes=20)
    net.load_state_dict(torch.load(weights))
    net = net.to(device).eval()
    loader = VOCDataLoaderPerson(train=False, batch_size=1)
    ps, rs = [], []
    for idx, (x, y) in enumerate(tqdm.tqdm(loader, total=num_samples)):
        if idx >= num_samples:
            break
        out = net(x.to(device), yolo=True)
        out = filter_boxes(out, conf)
        out = nms(out, nms_thr)
        out = _remap_person_only(out)
        precision, recall = precision_recall_levels(y[0], out[0].cpu())
        ps.append(precision); rs.append(recall)
    v = ap(ps, rs)
    print(f"Baseline (20-class → person filter) AP = {v:.4f}")
    return v