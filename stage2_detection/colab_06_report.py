import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def generate_reports_and_plots(csv_path="/content/drive/MyDrive/experiment_results/experiment_summary.csv", output_dir="/content/drive/MyDrive/experiment_results"):
    if not os.path.exists(csv_path):
        # Fallback local path
        csv_path = "/content/experiment_results/experiment_summary.csv"
        output_dir = "/content/experiment_results"
    if not os.path.exists(csv_path):
        print(f"⚠️ HATA: Rapor CSV dosyası bulunamadı ({csv_path})!")
        return

    df = pd.read_csv(csv_path)
    df["HSI_Model"] = df["HSI_Model"].fillna("None")
    print("=" * 60)
    print("📊 [6/6] DENEY SONUÇLARI ANALİZİ VE LATEX TABLO ÜRETİCİSİ (5 TOHUM)")
    print("=" * 60)

    # 1. Bireysel Run Listesi
    print(f"\n--- TOPLAM {len(df)} KOŞULUN DETAYLI LİSTESİ ---")
    print(df[["Run_ID", "Group", "Detector", "HSI_Model", "Seed", "mAP50", "mAP_0.50_0.95", "Status"]].to_string(index=False))

    # 2. Seed'ler Üzerinden Ortalama ve Standart Sapma Hesaplama
    grouped = df[df["mAP50"] > 0].groupby(["Group", "Detector", "Is_HSI", "HSI_Model"], dropna=False).agg(
        mAP50_mean=("mAP50", "mean"),
        mAP50_std=("mAP50", "std"),
        mAP_all_mean=("mAP_0.50_0.95", "mean"),
        mAP_all_std=("mAP_0.50_0.95", "std"),
        run_count=("Run_ID", "count")
    ).reset_index()

    print("\n--- ÖZET SONUÇ TABLOSU (Tohum Ortalamaları ± Standart Sapma) ---")
    print(grouped.to_string(index=False))

    # 3. Yüksek Kaliteli Karşılaştırma Grafiği
    plt.figure(figsize=(10, 6), dpi=300)
    detector_order = ["Faster R-CNN", "YOLO11s", "RT-DETR-l"]
    detector_labels = ["Faster R-CNN\n(İki Aşamalı)", "YOLO11s\n(Tek Aşamalı)", "RT-DETR-l\n(Dönüştürücü)"]
    x = np.arange(len(detector_order))
    width = 0.35

    rgb_means, hsi_means, rgb_stds, hsi_stds = [], [], [], []

    for det in detector_order:
        rgb_row = grouped[(grouped["Detector"] == det) & (~grouped["Is_HSI"])]
        hsi_row = grouped[(grouped["Detector"] == det) & (grouped["Is_HSI"]) & (grouped["HSI_Model"] == "restormer")]

        rgb_m = rgb_row["mAP_all_mean"].values[0] if len(rgb_row) > 0 else 0
        hsi_m = hsi_row["mAP_all_mean"].values[0] if len(hsi_row) > 0 else 0
        rgb_s = rgb_row["mAP_all_std"].values[0] if (len(rgb_row) > 0 and not np.isnan(rgb_row["mAP_all_std"].values[0])) else 0.0
        hsi_s = hsi_row["mAP_all_std"].values[0] if (len(hsi_row) > 0 and not np.isnan(hsi_row["mAP_all_std"].values[0])) else 0.0

        rgb_means.append(rgb_m)
        hsi_means.append(hsi_m)
        rgb_stds.append(rgb_s)
        hsi_stds.append(hsi_s)

    rects1 = plt.bar(x - width/2, rgb_means, width, label='3-Kanal RGB Referans', color='#2980B9', edgecolor='black', linewidth=0.8)
    rects2 = plt.bar(x + width/2, hsi_means, width, label='31-Kanal HSI (Restormer, 5 Tohum Ort. ± $\\sigma$)', color='#E74C3C', yerr=hsi_stds, capsize=6, edgecolor='black', linewidth=0.8)

    # Değer Etiketleri
    for rect in rects1:
        height = rect.get_height()
        if height > 0:
            plt.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    for rect in rects2:
        height = rect.get_height()
        if height > 0:
            plt.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.ylabel('mAP (0.50:0.95)', fontsize=12, fontweight='bold')
    plt.title('PASCAL VOC 2012 — RGB Referans vs 31-Kanal HSI (5 Tohum)', fontsize=13, fontweight='bold', pad=15)
    plt.xticks(x, detector_labels, fontsize=11, fontweight='bold')
    plt.legend(fontsize=11, loc='upper left')
    plt.ylim(0.30, 0.50)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "detection_comparison_16runs.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\n[OK] Grafik Kaydedildi: {plot_path}")

    # 4. LaTeX Tablo Kodu Üretimi (Tez Formatı Uyumlu)
    latex_code = """% PASCAL VOC 2012 Doğrulama Tablosu (22 Koşul / 5 Tohum)
\\begin{table}[htbp]
    \\centering
    \\caption{PASCAL VOC 2012 veri kümesi üzerinde 22 deneysel koşulun nesne tespiti sonuçları (5 tohum doğrulaması).}
    \\label{tab:pascal_22runs}
    \\footnotesize
    \\resizebox{\\textwidth}{!}{%
    \\begin{tabular}{clllccc}
        \\hline
        \\textbf{Koşul} & \\textbf{Deney Grubu} & \\textbf{Dedektör} & \\textbf{Spektral Model} & \\textbf{Tohum} & \\textbf{mAP$_{50}$} & \\textbf{mAP (0.50:0.95)} \\\\
        \\hline
"""
    for _, row in df.iterrows():
        rid = row["Run_ID"]
        grp = row["Group"]
        det = row["Detector"]
        hsi_m = row["HSI_Model"] if row["HSI_Model"] != "None" else "—"
        seed_val = row["Seed"]
        m50 = f"{row['mAP50']:.4f}"
        mall = f"{row['mAP_0.50_0.95']:.4f}"
        latex_code += f"        {rid} & {grp} & {det} & {hsi_m} & {seed_val} & {m50} & {mall} \\\\\n"

    latex_code += """        \\hline
    \\end{tabular}%
    }
\\end{table}
"""

    tex_out_path = os.path.join(output_dir, "latex_results_table.tex")
    with open(tex_out_path, "w", encoding="utf-8") as f:
        f.write(latex_code)
    print(f"[OK] LaTeX Tablosu Üretildi: {tex_out_path}\n")

if __name__ == "__main__":
    generate_reports_and_plots()
