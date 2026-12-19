from pathlib import Path
from D_inf_multilabel import DISEASE_CLASSES
import numpy as np

THRESHOLD_FILES = [
    "best_EfficientNetB0_thresholds.npy",
    "best_MobileNetV3_thresholds.npy",
    "best_MnasNetA1_thresholds.npy",
]

UPDATED_THRESHOLDS = {
    "Atrial Fibrillation": 0.82,
    "ST drop down": 0.88,
}


def update_threshold_files():
  for fname in THRESHOLD_FILES:
    p = Path(fname)
    if not p.exists():
      print(f"[ATLANDI] Dosya bulunamadı: {fname}")
      continue

    ths = np.load(p).astype(np.float32)
    backup = p.with_suffix(".bak.npy")
    if not backup.exists():
      np.save(backup, ths)
      print(f"[YEDEK] {backup.name} oluşturuldu.")

    for cls_name, val in UPDATED_THRESHOLDS.items():
      if cls_name in DISEASE_CLASSES:
        idx = DISEASE_CLASSES.index(cls_name)
        ths[idx] = float(val)

    np.save(p, ths)
    print(f"[GÜNCELLENDİ] {fname}")
    for cls_name, val in UPDATED_THRESHOLDS.items():
      if cls_name in DISEASE_CLASSES:
        idx = DISEASE_CLASSES.index(cls_name)
        print(f"   - {cls_name}: %{ths[idx]*100:.1f}")


if __name__ == "__main__":
  update_threshold_files()