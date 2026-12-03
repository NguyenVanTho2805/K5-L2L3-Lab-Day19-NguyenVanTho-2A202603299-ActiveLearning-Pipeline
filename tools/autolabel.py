"""Auto-label images using pretrained YOLO and generate CVAT XML for al.py import."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from core import CLASSES, HEIGHT, MIN_HEIGHT, WIDTH, Box, iou

COCO_MAP = {0: "pedestrian", 2: "car", 7: "truck"}


def detect(model, image_paths, conf=0.15):
    from ultralytics import YOLO
    results = {}
    for path in image_paths:
        name = Path(path).name
        output = model.predict(str(path), conf=conf, imgsz=640,
                               classes=sorted(COCO_MAP.keys()), verbose=False)[0]
        boxes = []
        for x1, y1, x2, y2, score, cls_id in output.boxes.data.cpu().tolist():
            cls_id = int(cls_id)
            if cls_id not in COCO_MAP:
                continue
            label = COCO_MAP[cls_id]
            x1 = max(0.0, x1)
            y1 = max(0.0, y1)
            x2 = min(float(WIDTH), x2)
            y2 = min(float(HEIGHT), y2)
            if x2 <= x1 or (y2 - y1) < MIN_HEIGHT:
                continue
            boxes.append(Box(label, round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), score))
        # Remove near-duplicate boxes (IoU > 0.90)
        filtered = []
        for box in sorted(boxes, key=lambda b: -b.conf):
            if not any(iou(box, f) > 0.90 for f in filtered):
                filtered.append(box)
        results[name] = filtered
    return results


def to_cvat_xml(labels, reviewed=True):
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for idx, name in enumerate(sorted(labels)):
        attrs = {"id": str(idx), "name": name, "width": str(WIDTH), "height": str(HEIGHT)}
        if reviewed:
            attrs["reviewed"] = "1"
        image = ET.SubElement(root, "image", **attrs)
        for box in labels[name]:
            ET.SubElement(image, "box", label=box.label,
                          xtl=f"{box.x1:.2f}", ytl=f"{box.y1:.2f}",
                          xbr=f"{box.x2:.2f}", ybr=f"{box.y2:.2f}",
                          occluded="0", z_order="0")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def autolabel_batch(batch_name):
    from ultralytics import YOLO
    from core import split_names, image_path, read_ids

    model = YOLO("yolo11n.pt")

    if batch_name == "test":
        names = split_names("test")
    else:
        sel_path = ROOT / "selections" / f"{batch_name}.txt"
        names = read_ids(sel_path)

    paths = [image_path(n) for n in names]
    labels = detect(model, paths, conf=0.15)
    xml = to_cvat_xml(labels)

    out = ROOT / "out" / "autolabel"
    out.mkdir(parents=True, exist_ok=True)
    xml_path = out / f"{batch_name}.xml"
    xml_path.write_text(xml, encoding="utf-8")
    total_boxes = sum(len(v) for v in labels.values())
    print(f"Auto-labeled {len(names)} images with {total_boxes} boxes -> {xml_path}")
    return xml_path


if __name__ == "__main__":
    batch = sys.argv[1] if len(sys.argv) > 1 else "test"
    autolabel_batch(batch)
