from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TARGET_LENGTH = 5000
N_CHANNELS = 12


def normalize_signal_per_channel(signal: np.ndarray) -> np.ndarray:
  """inference / inf_multilabel ile birebir aynı kanal bazlı z-score ve uzunluk ayarı."""
  signal = np.nan_to_num(signal.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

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

  return signal


class EKGDataset(Dataset):

  def __init__(self, csv_file, npy_dir):
    self.labels_df = pd.read_csv(csv_file)
    self.npy_dir = Path(npy_dir)
    self.label_columns = [
        col for col in self.labels_df.columns if col != "dosya_adi"
    ]

  def __len__(self):
    return len(self.labels_df)

  def __getitem__(self, idx):
    raw_file_name = str(self.labels_df.iloc[idx]["dosya_adi"])
    file_name = Path(raw_file_name).name

    labels = (
        self.labels_df.iloc[idx][self.label_columns].values.astype(np.float32)
    )
    path = self.npy_dir / file_name

    try:
      raw_signal = np.load(path)
      signal = normalize_signal_per_channel(raw_signal)
    except Exception as e:
      print(f"Hata: {path} dosyası yüklenemedi! {e}")
      return (
          torch.zeros((N_CHANNELS, TARGET_LENGTH), dtype=torch.float32),
          torch.zeros(len(self.label_columns), dtype=torch.float32),
      )

    signal_tensor = torch.from_numpy(signal).float()
    label_tensor = torch.from_numpy(labels).float()
    return signal_tensor, label_tensor

  def get_num_classes(self):
    return len(self.label_columns)