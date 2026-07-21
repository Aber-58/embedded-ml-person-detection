"""Combined VOC2007 + VOC2012 person-only loader."""
import os, torch, torchvision
import xml.etree.ElementTree as ET
from pathlib import Path
from utils.dataloader import VOCTransform

def _person_indices(voc_root, year, image_set):
    dev = Path(voc_root) / "VOCdevkit" / f"VOC{year}"
    ann = dev / "Annotations"
    with open(dev / "ImageSets" / "Main" / f"{image_set}.txt") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    keep = []
    for i, iid in enumerate(ids):
        xml = ann / f"{iid}.xml"
        if not xml.exists():
            continue
        root = ET.parse(xml).getroot()
        if any(o.find("name").text == "person" for o in root.findall("object")):
            keep.append(i)
    return keep

def VOCDataLoaderPerson0712(train=True, batch_size=64, shuffle=True,
                            num_workers=2, transform=None,
                            years=("2007", "2012")):
    image_set = "train" if train else "val"
    if transform is None:
        transform = VOCTransform(train=train, only_person=True)
    parts = []
    for year in years:
        # 2007 test set uses image_set='test'
        try:
            ds = torchvision.datasets.VOCDetection(
                "data/", year=year, image_set=image_set,
                download=False, transforms=transform)
        except (RuntimeError, FileNotFoundError):
            torchvision.datasets.VOCDetection(
                "data/", year=year, image_set=image_set, download=True)
            ds = torchvision.datasets.VOCDetection(
                "data/", year=year, image_set=image_set,
                download=False, transforms=transform)
        idx = _person_indices("data/", year, image_set)
        parts.append(torch.utils.data.Subset(ds, idx))
        print(f"VOC{year} {image_set}: {len(idx)} person-images")
    combined = torch.utils.data.ConcatDataset(parts)
    return torch.utils.data.DataLoader(
        combined, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0))