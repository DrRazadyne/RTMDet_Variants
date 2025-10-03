import os
import re
import pandas as pd
import matplotlib.pyplot as plt

# === CONFIGURACIÓN ===
#log_dir = r"A:\Python Projects\mmdetection\work_dirs\RTMDetL_swin_custom_config"
#log_dir = r"A:\Python Projects\mmdetection\work_dirs\RTMDetM_custom_config"
log_dir = r"A:\Python Projects\mmdetection\work_dirs\RTMDetS_custom_config"
log_suffix = ".log"

def parse_log(log_path):
    train_data, val_data = [], []
    val_epoch = None

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            # Entrenamiento
            if "Epoch(train)" in line and "loss:" in line:
                match = re.search(
                    r"Epoch\(train\)\s+\[(\d+)\].*?loss:\s+([\d\.]+).*?loss_cls:\s+([\d\.]+).*?loss_bbox:\s+([\d\.]+)", line)
                if match:
                    train_data.append({
                        'epoch': int(match.group(1)),
                        'train_loss': float(match.group(2)),
                        'train_loss_cls': float(match.group(3)),
                        'train_loss_bbox': float(match.group(4))
                    })

            # Guardar epoch de validación
            epoch_match = re.search(r"Epoch\(val\)\s+\[(\d+)\]", line)
            if epoch_match:
                val_epoch = int(epoch_match.group(1))

            # Extraer bbox_mAP_copypaste de validación
            if "bbox_mAP_copypaste:" in line and val_epoch is not None:
                m = re.search(r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+).*?(\d+\.\d+)", line)
                if m:
                    val_data.append({
                        'epoch': val_epoch,
                        'val_mAP': float(m.group(1)),
                        'val_mAP_50': float(m.group(2)),
                        'val_mAP_75': float(m.group(3)),
                        'val_AR': float(m.group(4))
                    })
                val_epoch = None  # Reset para evitar asignaciones incorrectas

    return pd.DataFrame(train_data), pd.DataFrame(val_data)

def process_log_file(log_path):
    run_name = os.path.basename(log_path).replace(".log", "")
    excel_out = log_path.replace(".log", "_metrics.xlsx")
    plot_out = log_path.replace(".log", "_metrics_plot.png")

    print(f"\n[🔍] Procesando {run_name}")
    df_train, df_val = parse_log(log_path)

    if df_train.empty and df_val.empty:
        print("[⚠] No se encontraron métricas.")
        return

    # Merge y exportar
    if not df_train.empty and not df_val.empty:
        df = pd.merge(df_train, df_val, on='epoch', how='outer').sort_values('epoch')
    elif not df_train.empty:
        df = df_train.sort_values('epoch')
    else:
        df = df_val.sort_values('epoch')

    df.to_excel(excel_out, index=False)
    print(f"[✔] Excel exportado: {excel_out}")

    # === GRAFICAR
    plt.figure(figsize=(10, 6))
    for col in ['train_loss', 'train_loss_cls', 'train_loss_bbox', 'val_mAP', 'val_mAP_50', 'val_AR']:
        if col in df.columns:
            plt.plot(df['epoch'], df[col], label=col, marker='o')

    if 'val_mAP' in df.columns and not df['val_mAP'].isna().all():
        best_idx = df['val_mAP'].idxmax()
        best_epoch = df.loc[best_idx, 'epoch']
        best_value = df.loc[best_idx, 'val_mAP']
        plt.axvline(best_epoch, color='gray', linestyle='--', alpha=0.6)
        plt.text(best_epoch + 0.5, best_value, f"Best mAP @ {best_epoch}", color='gray')
        print(f"[⭐] Mejor val_mAP: {best_value:.4f} en época {best_epoch}")

    if 'val_mAP_50' in df.columns and not df['val_mAP_50'].isna().all():
        best_idx_50 = df['val_mAP_50'].idxmax()
        best_epoch_50 = df.loc[best_idx_50, 'epoch']
        best_value_50 = df.loc[best_idx_50, 'val_mAP_50']
        print(f"[💯] Mejor val_mAP_50: {best_value_50:.4f} en época {best_epoch_50}")

    plt.title(run_name)
    plt.xlabel("Época")
    plt.ylabel("Métrica")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_out)
    print(f"[✔] Gráfico generado: {plot_out}")
    plt.close()

# === Recorre todas las subcarpetas con logs
for folder in os.listdir(log_dir):
    subdir = os.path.join(log_dir, folder)
    if os.path.isdir(subdir):
        for file in os.listdir(subdir):
            if file.endswith(log_suffix) and "backup" not in file:
                process_log_file(os.path.join(subdir, file))
#By DSO.