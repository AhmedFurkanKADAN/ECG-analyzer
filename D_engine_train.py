from pathlib import Path
import time
from ekgdataset1 import EKGDataset, N_CHANNELS
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from D_EfficentNet import EfficientNetB0
from D_Mnasnet import MnasNetA1
from D_MobileNetV3 import MobileNetV3_small

# ─────────────────────────────────────────
#  AYARLAR
# ─────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

DATA_DIR = "C:/Users/AFK/Desktop/temiz"
CSV_PATH = "liste_multilabel.csv"
RESULTS_CSV = "iyilestirme_ozet.csv"

BATCH_SIZE = 64
EPOCHS = 8
LR = 3e-4
THRESHOLD = 0.5
PRINT_FREQ = 100
SEED = 42

RESUME_WEIGHTS = {
    "MobileNetV3": "best_MobileNetV3_multilabel.pth",
    "EfficientNetB0": "best_EfficientNetB0_multilabel.pth",
    "MnasNetA1": "best_MnasNetA1_multilabel.pth",
}


def append_result_csv(csv_path: str, row_dict: dict):
  out_file = Path(csv_path)
  df_row = pd.DataFrame([row_dict])
  write_header = not out_file.exists()
  df_row.to_csv(
      out_file, mode="a", header=write_header, index=False, encoding="utf-8"
  )


def compute_train_pos_weight(
    dataset: EKGDataset, train_indices, device: torch.device
):
  train_labels = (
      dataset.labels_df.iloc[list(train_indices)][dataset.label_columns]
      .values.astype(np.float32)
  )
  pos_counts = np.sum(train_labels, axis=0)
  neg_counts = len(train_labels) - pos_counts
  pos_weights = np.clip(neg_counts / (pos_counts + 1e-5), 0.1, 20.0)
  return torch.tensor(pos_weights, dtype=torch.float32, device=device)


def load_compatible_weights(
    model: nn.Module, weights_path: str, device: torch.device
):
  """Checkpoint içinden yalnızca boyutu birebir eşleşen katmanları yükler."""
  state_dict = torch.load(weights_path, map_location=device, weights_only=True)
  model_state = model.state_dict()

  compatible_dict = {}
  skipped_keys = []
  for k, v in state_dict.items():
    if k in model_state and model_state[k].shape == v.shape:
      compatible_dict[k] = v
    else:
      skipped_keys.append(k)

  model_state.update(compatible_dict)
  model.load_state_dict(model_state)
  print(
      f"  [BAŞLANGIÇ] {len(compatible_dict)} tensör yüklendi,"
      f" {len(skipped_keys)} uyuşmayan tensör atlandı ({weights_path})"
  )


def optimize_thresholds(probs: np.ndarray, labels: np.ndarray):
  """Her sınıf için F1'i maksimize eden eşikleri bulur."""
  num_classes = labels.shape[1]
  best_ths = np.full(num_classes, 0.5, dtype=np.float32)
  candidates = np.linspace(0.20, 0.80, 25)

  for c in range(num_classes):
    y_true = labels[:, c]
    y_prob = probs[:, c]
    if y_true.sum() == 0:
      continue
    best_c_f1 = -1.0
    best_c_th = 0.5
    for th in candidates:
      pred_c = (y_prob >= th).astype(np.float32)
      score = f1_score(y_true, pred_c, zero_division=0)
      if score > best_c_f1:
        best_c_f1 = score
        best_c_th = float(th)
    best_ths[c] = best_c_th

  cal_preds = (probs >= best_ths[None, :]).astype(np.float32)
  cal_f1_macro = f1_score(labels, cal_preds, average="macro", zero_division=0)
  return best_ths, cal_f1_macro


def evaluate(model, loader, threshold: float = 0.5):
  model.eval()
  all_probs = []
  all_labels = []

  with torch.no_grad():
    for signals, labels in loader:
      signals = signals.to(DEVICE, non_blocking=True)
      with torch.amp.autocast("cuda", enabled=USE_AMP):
        outputs = model(signals)
        probs = torch.sigmoid(outputs)
      all_probs.append(probs.float().cpu().numpy())
      all_labels.append(labels.numpy())

  all_probs = np.vstack(all_probs)
  all_labels = np.vstack(all_labels)

  preds = (all_probs >= threshold).astype(np.float32)
  acc = 100.0 * np.mean(preds == all_labels)
  f1_macro = f1_score(all_labels, preds, average="macro", zero_division=0)
  f1_micro = f1_score(all_labels, preds, average="micro", zero_division=0)
  best_ths, cal_f1_macro = optimize_thresholds(all_probs, all_labels)
  return acc, f1_macro, f1_micro, cal_f1_macro, best_ths


def main():
  torch.manual_seed(SEED)
  np.random.seed(SEED)
  if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

  full_dataset = EKGDataset(CSV_PATH, DATA_DIR)
  num_classes = full_dataset.get_num_classes()

  train_size = int(0.8 * len(full_dataset))
  test_size = len(full_dataset) - train_size
  generator = torch.Generator().manual_seed(SEED)
  train_data, test_data = random_split(
      full_dataset, [train_size, test_size], generator=generator
  )

  pin_mem = DEVICE.type == "cuda"
  train_loader = DataLoader(
      train_data,
      batch_size=BATCH_SIZE,
      shuffle=True,
      num_workers=0,
      pin_memory=pin_mem,
  )
  test_loader = DataLoader(
      test_data,
      batch_size=BATCH_SIZE,
      shuffle=False,
      num_workers=0,
      pin_memory=pin_mem,
  )

  pos_weight_tensor = compute_train_pos_weight(
      full_dataset, train_data.indices, DEVICE
  )

  print(
      f"Toplam: {len(full_dataset)} | Eğitim: {train_size} | Test:"
      f" {test_size} | Cihaz: {DEVICE} | AMP: {USE_AMP}"
  )

  models_to_train = {
      "MobileNetV3": MobileNetV3_small(
          in_channels=N_CHANNELS, classes=num_classes
      ),
      "EfficientNetB0": EfficientNetB0(
          in_channels=N_CHANNELS, classes=num_classes
      ),
      "MnasNetA1": MnasNetA1(in_channels=N_CHANNELS, classes=num_classes),
  }

  for model_name, model_instance in models_to_train.items():
    print(f"\n{'=' * 60}")
    print(f"✨ İyileştirme Başlıyor: {model_name}")
    print(f"{'=' * 60}")

    model = model_instance.to(DEVICE)
    resume_path = RESUME_WEIGHTS.get(model_name)
    if resume_path and Path(resume_path).exists():
      load_compatible_weights(model, resume_path, DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_f1 = -1.0
    model_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
      epoch_start = time.perf_counter()
      model.train()
      running_loss = 0.0

      for batch_idx, (signals, labels) in enumerate(train_loader):
        signals = signals.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
          outputs = model(signals)
          loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        if (batch_idx + 1) % PRINT_FREQ == 0:
          print(
              f"  [{model_name}] Epoch [{epoch}/{EPOCHS}] | Adım"
              f" [{batch_idx+1}/{len(train_loader)}] | Loss: {loss.item():.4f}"
          )

      avg_loss = running_loss / max(1, len(train_loader))
      test_acc, test_f1_macro, test_f1_micro, cal_f1_macro, best_ths = (
          evaluate(model, test_loader, threshold=THRESHOLD)
      )
      scheduler.step(cal_f1_macro)

      epoch_time = time.perf_counter() - epoch_start
      total_time = time.perf_counter() - model_start
      current_lr = optimizer.param_groups[0]["lr"]

      score_for_best = max(test_f1_macro, cal_f1_macro)
      is_best = score_for_best > best_f1
      if is_best:
        best_f1 = score_for_best
        torch.save(model.state_dict(), f"best_{model_name}_finetuned.pth")
        np.save(f"best_{model_name}_thresholds.npy", best_ths)

      print(
          f"  -> [{model_name}] Epoch {epoch}/{EPOCHS} | Loss: {avg_loss:.4f}"
          f" | Acc: %{test_acc:.2f} | F1@0.5: {test_f1_macro:.4f} | F1@Opt:"
          f" {cal_f1_macro:.4f} | Süre: {epoch_time:.1f}s"
          + (" [BEST]" if is_best else "")
      )

      append_result_csv(
          RESULTS_CSV,
          {
              "model": model_name,
              "epoch": epoch,
              "train_loss": round(avg_loss, 5),
              "test_acc_pct": round(test_acc, 2),
              "test_f1_macro_05": round(test_f1_macro, 4),
              "test_f1_macro_opt": round(cal_f1_macro, 4),
              "test_f1_micro_05": round(test_f1_micro, 4),
              "mean_opt_th": round(float(np.mean(best_ths)), 3),
              "lr": current_lr,
              "epoch_time_sec": round(epoch_time, 2),
              "total_time_sec": round(total_time, 2),
              "is_best_so_far": int(is_best),
          },
      )

    del model
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  print(f"\n✅ Üçlü model iyileştirmesi tamamlandı. Özet: {RESULTS_CSV}")


if __name__ == "__main__":
  main()