from pathlib import Path
import re
from D_EfficentNet import EfficientNetB0
from D_Mnasnet import MnasNetA1
from D_MobileNetV3 import MobileNetV3_small
from gradcam_ekg import GradCAM1D, plot_ekg_gradcam, plot_multi_gradcam
import numpy as np
import torch
import torch.nn as nn

# ─────────────────────────────────────────
#  AYARLAR
# ─────────────────────────────────────────
TARGET_LENGTH = 5000
N_CHANNELS = 12
DEFAULT_THRESHOLD = 0.5
SAVE_PER_CLASS_12LEAD = True  # Her tespit edilen sınıf için ayrı 12-lead görsel

DISEASE_CLASSES = [
    "Sinus Bradycardia",
    "Sinus Rhythm",
    "Atrial Flutter",
    "Sinus Tachycardia",
    "Atrial Fibrillation",
    "Sinus Irregularity",
    "atrial premature beats",
    "T wave Change",
    "Supraventricular Tachycardia",
    "ST drop down",
    "Other",
]


def _slugify(text: str) -> str:
  return re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_")


def preprocess(signal: np.ndarray) -> torch.Tensor:
  signal = np.nan_to_num(
      signal.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
  )

  if signal.ndim == 1:
    signal = signal[np.newaxis, :]
  elif signal.ndim == 2 and signal.shape[0] > signal.shape[1]:
    signal = signal.T

  n_ch, t_len = signal.shape
  if t_len >= TARGET_LENGTH:
    signal = signal[:, :TARGET_LENGTH]
  else:
    pad = np.zeros((n_ch, TARGET_LENGTH - t_len), dtype=np.float32)
    signal = np.concatenate([signal, pad], axis=1)

  for ch in range(signal.shape[0]):
    mean = signal[ch].mean()
    std = signal[ch].std()
    if std > 1e-6:
      signal[ch] = (signal[ch] - mean) / std
    else:
      signal[ch] = signal[ch] - mean

  return torch.tensor(signal, dtype=torch.float32).unsqueeze(0)


def load_compatible_state(
    model: nn.Module, weights_path: str, device: torch.device
):
  state_dict = torch.load(weights_path, map_location=device, weights_only=True)
  model_state = model.state_dict()
  compatible = {
      k: v
      for k, v in state_dict.items()
      if k in model_state and model_state[k].shape == v.shape
  }
  model_state.update(compatible)
  model.load_state_dict(model_state)


def load_thresholds(th_path: str, num_classes: int) -> np.ndarray:
  if th_path and Path(th_path).exists():
    ths = np.load(th_path).astype(np.float32)
    if ths.shape[0] == num_classes:
      return ths
  return np.full(num_classes, DEFAULT_THRESHOLD, dtype=np.float32)


def load_ensemble_models(model_configs: list, device: torch.device):
  loaded = []
  th_list = []

  for cfg in model_configs:
    name = cfg["name"]
    arch = cfg["model"]
    weights_path = cfg["weights"]
    th_path = cfg.get("thresholds", "")

    if Path(weights_path).exists():
      load_compatible_state(arch, weights_path, device)
      arch.to(device)
      arch.eval()
      loaded.append((name, arch))
      th_list.append(load_thresholds(th_path, len(DISEASE_CLASSES)))
      print(f"[YÜKLENDİ] {name} <- {weights_path}")
    else:
      print(f"[ATLANDI] {name} ağırlığı bulunamadı: {weights_path}")

  ensemble_thresholds = (
      np.mean(th_list, axis=0)
      if th_list
      else np.full(len(DISEASE_CLASSES), DEFAULT_THRESHOLD, dtype=np.float32)
  )
  return loaded, ensemble_thresholds


def predict_signal(
    loaded_models: list,
    signal: np.ndarray,
    thresholds: np.ndarray,
    device: torch.device,
    weights: list = None,
) -> dict:
  if not loaded_models:
    raise RuntimeError(
        "Yüklü hiçbir model bulunamadı! .pth dosya adlarını kontrol et."
    )

  tensor = preprocess(signal).to(device)
  model_probs = []

  with torch.no_grad():
    for _, model in loaded_models:
      logits = model(tensor)
      probs = torch.sigmoid(logits)[0].cpu().numpy()
      model_probs.append(probs)

  probs_arr = np.asarray(model_probs, dtype=np.float32)
  if weights is not None and len(weights) == len(loaded_models):
    w = np.asarray(weights, dtype=np.float32)
    w = w / np.sum(w)
    mean_probs = np.average(probs_arr, axis=0, weights=w)
  else:
    mean_probs = np.mean(probs_arr, axis=0)

  all_probs_pct = {}
  detected = []

  for idx, disease in enumerate(DISEASE_CLASSES):
    p_pct = round(float(mean_probs[idx]) * 100.0, 1)
    all_probs_pct[disease] = p_pct
    if mean_probs[idx] >= float(thresholds[idx]):
      detected.append({
          "index": idx,
          "disease": disease,
          "prob": p_pct,
          "threshold": round(float(thresholds[idx]) * 100.0, 1),
      })

  return {
      "tespit_edilenler": detected,
      "tum_olasiliklar": all_probs_pct,
      "tensor": tensor,
      "mean_probs": mean_probs,
  }


def run_gradcam_for_findings(
    loaded_models: list,
    signal: np.ndarray,
    tensor: torch.Tensor,
    detected_findings: list,
    mean_probs: np.ndarray,
    save_path: str = "gradcam_sonuc.png",
    save_per_class: bool = True,
):
  mobilenet = next(
      (m for name, m in loaded_models if name == "MobileNetV3"), None
  )
  if mobilenet is None:
    print("[Grad-CAM] MobileNetV3 yüklü değil, görselleştirme atlandı.")
    return

  last_block = mobilenet.features[-2]
  target_layer = (
      getattr(last_block, "conv", None)
      or getattr(last_block, "bn", None)
      or getattr(last_block, "bath", None)
  )
  if target_layer is None:
    print("[Grad-CAM] Hedef katman bulunamadı, görselleştirme atlandı.")
    return

  # Hiçbir sınıf eşiği geçmezse en yüksek olasılıklı sınıfı yedek olarak al
  targets = (
      detected_findings
      if detected_findings
      else [
          {
              "index": int(np.argmax(mean_probs)),
              "disease": DISEASE_CLASSES[int(np.argmax(mean_probs))],
              "prob": round(float(np.max(mean_probs)) * 100.0, 1),
              "threshold": round(DEFAULT_THRESHOLD * 100.0, 1),
          }
      ]
  )

  gradcam = GradCAM1D(mobilenet, target_layer)
  findings_cams = []
  base_out = Path(save_path)

  try:
    for rank, item in enumerate(targets, start=1):
      cls_idx = item["index"]
      cam, _ = gradcam.generate(tensor, class_idx=cls_idx)
      entry = {**item, "cam": cam}
      findings_cams.append(entry)

      if save_per_class:
        cls_slug = _slugify(item["disease"])
        per_cls_path = base_out.with_name(
            f"{base_out.stem}_{rank}_{cls_slug}{base_out.suffix}"
        )
        plot_ekg_gradcam(
            signal=signal,
            cam=cam,
            disease_name=item["disease"],
            prob=item["prob"],
            save_path=str(per_cls_path),
        )

    plot_multi_gradcam(
        signal=signal,
        findings_cams=findings_cams,
        save_path=str(base_out),
        lead_idx=1,  # Derivasyon II
    )
  finally:
    gradcam.remove()


if __name__ == "__main__":
  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  veri_yolu = "C:/Users/AFK/Desktop/EKG/hedef/JS04998_temiz.npy"
  num_classes = len(DISEASE_CLASSES)

  ensemble_configs = [
      {
          "name": "EfficientNetB0",
          "model": EfficientNetB0(in_channels=N_CHANNELS, classes=num_classes),
          "weights": "best_EfficientNetB0_finetuned.pth",
          "thresholds": "best_EfficientNetB0_thresholds.npy",
      },
      {
          "name": "MobileNetV3",
          "model": MobileNetV3_small(
              in_channels=N_CHANNELS, classes=num_classes
          ),
          "weights": "best_MobileNetV3_finetuned.pth",
          "thresholds": "best_MobileNetV3_thresholds.npy",
      },
      {
          "name": "MnasNetA1",
          "model": MnasNetA1(in_channels=N_CHANNELS, classes=num_classes),
          "weights": "best_MnasNetA1_finetuned.pth",
          "thresholds": "best_MnasNetA1_thresholds.npy",
      },
  ]

  ensemble_weights = [0.40, 0.35, 0.25]

  try:
    models, opt_thresholds = load_ensemble_models(
        ensemble_configs, device=DEVICE
    )
    signal = np.load(veri_yolu)

    result = predict_signal(
        loaded_models=models,
        signal=signal,
        thresholds=opt_thresholds,
        device=DEVICE,
        weights=ensemble_weights,
    )

    print("\n" + "=" * 55)
    print("🚨 TESPİT EDİLEN BULGULAR (Optimize Eşiğe Göre):")
    if result["tespit_edilenler"]:
      for item in result["tespit_edilenler"]:
        print(
            f"   • {item['disease']:<30} : %{item['prob']}"
            f"  (Eşik: %{item['threshold']})"
        )
    else:
      print("   (Eşik değerinin üzerinde bulgu saptanmadı)")

    print("\n📊 TÜM SINIFLARIN ENSEMBLE OLASILIKLARI:")
    for disease, prob_pct in result["tum_olasiliklar"].items():
      print(f"   - {disease:<30} : %{prob_pct}")
    print("=" * 55)

    run_gradcam_for_findings(
        loaded_models=models,
        signal=signal,
        tensor=result["tensor"],
        detected_findings=result["tespit_edilenler"],
        mean_probs=result["mean_probs"],
        save_path="gradcam_sonuc.png",
        save_per_class=SAVE_PER_CLASS_12LEAD,
    )

  except FileNotFoundError as e:
    print(f"[HATA] Dosya bulunamadı: {e}")
  except RuntimeError as e:
    print(f"[HATA] {e}")