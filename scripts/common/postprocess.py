"""Model çıktılarını COCO formatında tespitlere çeviren son işleme.

Bu adımlar benchmark'ta "sadece model" süresine DAHİL DEĞİL, ayrı ölçülür.
Eşik değerleri her modelin kendi resmi değerlendirme ayarlarından alındı:
  YOLOv8 : conf 0.001, NMS IoU 0.7, en fazla 300 tespit (ultralytics val)
  YOLOX  : conf 0.001, NMS IoU 0.65 (YOLOX eval)
  SSD    : NMS modelin içinde (TFLite_Detection_PostProcess), sadece koordinat çevrimi
  TI lite: NMS modelin içinde (TIDL tespit katmanı), sadece koordinat çevrimi
"""
import numpy as np

# 80 sınıflı YOLO indekslerini COCO kategori numaralarına (1..90, boşluklu) çevirir
COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
                65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88,
                89, 90]


def nms(boxes, scores, iou_thr):
    """Basit NMS. boxes: [N,4] x1y1x2y2."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def batched_nms(boxes, scores, classes, iou_thr):
    """Sınıf bazında NMS: kutular sınıfa göre kaydırılıp tek NMS çalıştırılır."""
    if boxes.size == 0:
        return np.zeros(0, dtype=np.int64)
    offset = classes[:, None].astype(np.float32) * (boxes.max() + 1)
    return nms(boxes + offset, scores, iou_thr)


def _to_coco(image_id, boxes, scores, cat_ids):
    out = []
    for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), cat_ids):
        out.append({"image_id": image_id, "category_id": int(c),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(s), 5)})
    return out


def _clip(boxes, hw):
    h, w = hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


def yolov8(outputs, meta, image_id, conf=0.001, iou=0.7, max_det=300):
    p = outputs[0][0].T                       # [8400, 84]
    cls_scores = p[:, 4:]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(p)), cls]
    m = score > conf
    p, cls, score = p[m], cls[m], score[m]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = batched_nms(boxes, score, cls, iou)[:max_det]
    boxes, score, cls = boxes[keep], score[keep], cls[keep]
    padx, pady = meta["pad"]
    boxes[:, [0, 2]] -= padx
    boxes[:, [1, 3]] -= pady
    boxes /= meta["ratio"]
    boxes = _clip(boxes, meta["orig_hw"])
    return _to_coco(image_id, boxes, score, [COCO80_TO_91[c] for c in cls])


_YOLOX_GRID = {}


def _yolox_grid(size, strides=(8, 16, 32)):
    if size not in _YOLOX_GRID:
        grids, st = [], []
        for s in strides:
            n = size // s
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack([xv, yv], -1).reshape(-1, 2))
            st.append(np.full((n * n, 1), s))
        _YOLOX_GRID[size] = (np.concatenate(grids).astype(np.float32),
                             np.concatenate(st).astype(np.float32))
    return _YOLOX_GRID[size]


def yolox(outputs, meta, image_id, conf=0.001, iou=0.65, max_det=300, size=640):
    p = outputs[0][0]                          # [8400, 85]; obj ve cls zaten sigmoid'li
    grid, stride = _yolox_grid(size)
    xy = (p[:, :2] + grid) * stride
    wh = np.exp(p[:, 2:4]) * stride
    cls = p[:, 5:].argmax(1)
    score = p[:, 4] * p[np.arange(len(p)), 5 + cls]
    m = score > conf
    xy, wh, cls, score = xy[m], wh[m], cls[m], score[m]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    keep = batched_nms(boxes, score, cls, iou)[:max_det]
    boxes, score, cls = boxes[keep] / meta["ratio"], score[keep], cls[keep]
    boxes = _clip(boxes, meta["orig_hw"])
    return _to_coco(image_id, boxes, score, [COCO80_TO_91[c] for c in cls])


def ssd_tflite(outputs, meta, image_id, conf=0.001):
    """outputs: {'boxes':[1,N,4] (ymin,xmin,ymax,xmax 0-1), 'classes':[1,N], 'scores':[1,N], 'num':[1]}"""
    n = int(np.asarray(outputs["num"]).reshape(-1)[0])
    b = outputs["boxes"][0][:n]
    s = outputs["scores"][0][:n]
    c = outputs["classes"][0][:n].astype(np.int64)
    m = s > conf
    b, s, c = b[m], s[m], c[m]
    h, w = meta["orig_hw"]
    boxes = np.stack([b[:, 1] * w, b[:, 0] * h, b[:, 3] * w, b[:, 2] * h], 1)
    # TF OD API sınıf indeksi 0 tabanlı; +1 COCO kategori numarasını verir (TI: label_offset=1)
    return _to_coco(image_id, boxes, s, (c + 1).tolist())


def ti_od(outputs, meta, image_id, conf=0.001):
    """TI lite modelleri (NMS modelin içinde, TIDL meta_arch).

    Çıktılar: kutular [1,N,5] = x1,y1,x2,y2,skor (640'lık giriş koordinatında) ve sınıflar [1,N] (0..79).
    Sıra her zaman garanti olmadığı için kutu dizisini şekline göre buluyoruz.
    Dolgu sağ-alt köşede olduğu için sadece ölçek geri alınıyor.
    """
    arrs = [np.asarray(o) for o in outputs]
    # Kutu dizisi en az 2 boyutlu ve son boyutu 5. Tam 5 tespit çıkan görüntüde sınıf dizisi de [.., 5]
    # olabildiği için sadece son boyuta bakmak yetmiyor (2026-12-14'te float koşuda bu yüzden çöktü).
    i = next(k for k, a in enumerate(arrs) if a.ndim >= 2 and a.shape[-1] == 5 and a.size % 5 == 0
             and any(b.size * 5 == a.size for j, b in enumerate(arrs) if j != k))
    dets = arrs[i].reshape(-1, 5)
    labels = next(a for j, a in enumerate(arrs) if j != i).reshape(-1)
    m = dets[:, 4] > conf
    dets, labels = dets[m], labels[m].astype(np.int64)
    boxes = _clip(dets[:, :4] / meta["ratio"], meta["orig_hw"])
    return _to_coco(image_id, boxes, dets[:, 4], [COCO80_TO_91[c] for c in labels])


POSTPROCESS = {"yolov8": yolov8, "yolox": yolox, "ssd_tflite": ssd_tflite, "ti_od": ti_od}
