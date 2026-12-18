from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def _set_inplace(model: torch.nn.Module, enabled: bool) -> dict:
  prev_states = {}
  for name, module in model.named_modules():
    if hasattr(module, "inplace") and isinstance(module.inplace, bool):
      prev_states[name] = module.inplace
      module.inplace = enabled
  return prev_states


def _restore_inplace(model: torch.nn.Module, prev_states: dict):
  for name, module in model.named_modules():
    if name in prev_states:
      module.inplace = prev_states[name]


class GradCAM1D:

  def __init__(self, model, target_layer):
    self.model = model
    self.target_layer = target_layer
    self.gradients = None
    self.activations = None

    self._fwd_handle = self.target_layer.register_forward_hook(
        self._save_activation
    )
    self._bwd_handle = self.target_layer.register_full_backward_hook(
        self._save_gradient
    )

  def _save_activation(self, module, input, output):
    self.activations = output.detach().clone()

  def _save_gradient(self, module, grad_input, grad_output):
    if grad_output and grad_output[0] is not None:
      self.gradients = grad_output[0].detach().clone()

  def generate(
      self, input_tensor: torch.Tensor, class_idx: int = None
  ) -> tuple[np.ndarray, int]:
    self.model.eval()
    self.gradients = None
    self.activations = None

    prev_inplace = _set_inplace(self.model, False)
    x = input_tensor.detach().clone().requires_grad_(True)

    try:
      with torch.enable_grad():
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)

        if class_idx is None:
          class_idx = int(torch.sigmoid(logits)[0].argmax().item())

        score = logits[0, class_idx]
        score.backward()
    finally:
      _restore_inplace(self.model, prev_inplace)

    if self.gradients is None or self.activations is None:
      raise RuntimeError(
          "Grad-CAM aktivasyon veya gradyan tensörleri yakalanamadı."
      )

    weights = self.gradients.mean(dim=2, keepdim=True)
    cam = (weights * self.activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam, size=x.shape[2], mode="linear", align_corners=False
    )
    cam = cam.squeeze().detach().cpu().numpy()

    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min > 1e-7:
      cam = (cam - cam_min) / (cam_max - cam_min)
    else:
      cam = np.zeros_like(cam)

    return cam, class_idx

  def remove(self):
    if self._fwd_handle is not None:
      self._fwd_handle.remove()
      self._fwd_handle = None
    if self._bwd_handle is not None:
      self._bwd_handle.remove()
      self._bwd_handle = None


def _normalize_signal(signal: np.ndarray) -> np.ndarray:
  if signal.ndim == 1:
    signal = signal[np.newaxis, :]
  elif signal.shape[0] > signal.shape[1]:
    signal = signal.T
  return signal


def _resize_cam(cam: np.ndarray, sig_len: int) -> np.ndarray:
  if len(cam) == sig_len:
    return cam
  cam_t = torch.from_numpy(cam).float().view(1, 1, -1)
  return (
      F.interpolate(cam_t, size=sig_len, mode="linear", align_corners=False)
      .squeeze()
      .numpy()
  )


def plot_ekg_gradcam(
    signal: np.ndarray,
    cam: np.ndarray,
    disease_name: str,
    prob: float,
    save_path: str = "gradcam_sonuc.png",
):
  """Tek bir sınıf için 12 derivasyonlu Grad-CAM görseli kaydeder."""
  lead_names = [
      "I",
      "II",
      "III",
      "aVR",
      "aVL",
      "aVF",
      "V1",
      "V2",
      "V3",
      "V4",
      "V5",
      "V6",
  ]
  signal = _normalize_signal(signal)
  num_leads, sig_len = signal.shape
  time_axis = np.arange(sig_len)
  cam = _resize_cam(cam, sig_len)

  fig, axes = plt.subplots(num_leads, 1, figsize=(15, 18), sharex=True)
  fig.suptitle(
      f"Grad-CAM Analizi | Tahmin: {disease_name} (%{prob})",
      fontsize=15,
      fontweight="bold",
  )

  for i in range(num_leads):
    ax = axes[i] if num_leads > 1 else axes
    ax.plot(time_axis, signal[i], color="black", linewidth=0.9, zorder=2)

    y_min, y_max = float(signal[i].min()), float(signal[i].max())
    margin = (y_max - y_min) * 0.1 if y_max != y_min else 1.0
    ax.imshow(
        cam[np.newaxis, :],
        aspect="auto",
        cmap="jet",
        alpha=0.35,
        extent=[0, sig_len, y_min - margin, y_max + margin],
        zorder=1,
    )
    name = lead_names[i] if i < len(lead_names) else f"Lead {i+1}"
    ax.set_ylabel(name, rotation=0, labelpad=20, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

  plt.xlabel("Zaman (Örnek Sayısı)")
  plt.tight_layout(rect=[0, 0.02, 1, 0.97])
  plt.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"[Grad-CAM] Görsel kaydedildi: {save_path}")


def plot_multi_gradcam(
    signal: np.ndarray,
    findings_cams: list[dict],
    save_path: str = "gradcam_sonuc.png",
    lead_idx: int = 1,
):
  """Tespit edilen tüm sınıfların Grad-CAM odak bölgelerini tek görselde gösterir.

  findings_cams elemanları:
    {"disease": str, "prob": float, "threshold": float, "cam": np.ndarray}
  """
  if not findings_cams:
    print("[Grad-CAM] Tespit edilen bulgu yok, çoklu görsel atlandı.")
    return

  lead_names = [
      "I",
      "II",
      "III",
      "aVR",
      "aVL",
      "aVF",
      "V1",
      "V2",
      "V3",
      "V4",
      "V5",
      "V6",
  ]
  signal = _normalize_signal(signal)
  num_leads, sig_len = signal.shape
  active_lead = min(max(0, lead_idx), num_leads - 1)
  lead_label = (
      lead_names[active_lead]
      if active_lead < len(lead_names)
      else f"Lead {active_lead+1}"
  )
  time_axis = np.arange(sig_len)

  n_panels = len(findings_cams)
  fig, axes = plt.subplots(
      n_panels, 1, figsize=(15, 3.6 * n_panels), sharex=True
  )
  if n_panels == 1:
    axes = [axes]

  fig.suptitle(
      f"Çoklu Bulgu Grad-CAM Analizi (Referans Derivasyon: {lead_label})",
      fontsize=15,
      fontweight="bold",
  )

  for ax, item in zip(axes, findings_cams):
    disease = item["disease"]
    prob = item["prob"]
    th = item["threshold"]
    cam = _resize_cam(item["cam"], sig_len)

    # Sinyali [0, 1] aralığına ölçekleyerek CAM eğrisiyle aynı eksende kıyasla
    ch_sig = signal[active_lead].astype(np.float32)
    s_min, s_max = float(ch_sig.min()), float(ch_sig.max())
    if s_max - s_min > 1e-7:
      sig_norm = (ch_sig - s_min) / (s_max - s_min)
    else:
      sig_norm = np.zeros_like(ch_sig)

    ax.imshow(
        cam[np.newaxis, :],
        aspect="auto",
        cmap="jet",
        alpha=0.35,
        extent=[0, sig_len, 0.0, 1.0],
        zorder=1,
    )
    ax.plot(
        time_axis,
        sig_norm,
        color="black",
        linewidth=1.0,
        label=f"{lead_label} Sinyali",
        zorder=3,
    )
    ax.plot(
        time_axis,
        cam,
        color="crimson",
        linewidth=1.2,
        linestyle="--",
        label="CAM Odak Yoğunluğu",
        zorder=4,
    )
    ax.fill_between(time_axis, 0.0, cam, color="crimson", alpha=0.12, zorder=2)

    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Yoğunluk", fontweight="bold")
    ax.set_title(
        f"{disease} — Olasılık: %{prob} (Eşik: %{th})",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9)

  axes[-1].set_xlabel("Zaman (Örnek Sayısı)")
  plt.tight_layout(rect=[0, 0.02, 1, 0.96])
  plt.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"[Grad-CAM] Çoklu bulgu görseli kaydedildi: {save_path}")