"""
Ana script: Tüm adımları sırayla çalıştırır
"""
import os
import sys

from model import available_models

def step1_preprocessing():
    """Adım 1: Veri ön işleme"""
    print("=" * 60)
    print("ADIM 1: Veri Ön İşleme")
    print("=" * 60)
    
    from data_preprocessing import process_mat_files
    
    MAT_FOLDER = "NTIRE2020_Train_Spectral"
    OUTPUT_RGB = "data/rgb"
    OUTPUT_HSI = "data/hsi_7band"
    
    if not os.path.exists(MAT_FOLDER):
        print(f"HATA: {MAT_FOLDER} klasörü bulunamadı!")
        return False
    
    process_mat_files(MAT_FOLDER, OUTPUT_RGB, OUTPUT_HSI, visualize_sample=True)
    return True

def step2_train(model_name):
    """Adım 2: Model eğitimi"""
    print("\n" + "=" * 60)
    print("ADIM 2: Model Eğitimi")
    print("=" * 60)
    
    # Veri klasörlerinin varlığını kontrol et
    if not os.path.exists("data/rgb") or not os.path.exists("data/hsi_7band"):
        print("HATA: Önce veri ön işleme yapılmalı!")
        print("Çalıştırın: python data_preprocessing.py")
        return False
    
    import subprocess
    result = subprocess.run(
        [sys.executable, "train.py", "--model", model_name], capture_output=False
    )
    return result.returncode == 0

def step3_test(model_name):
    """Adım 3: Test ve değerlendirme"""
    print("\n" + "=" * 60)
    print("ADIM 3: Test ve Değerlendirme")
    print("=" * 60)
    
    ckpt_path = os.path.join("checkpoints", model_name, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print("HATA: Eğitilmiş model bulunamadı!")
        print("Önce eğitim yapılmalı: python train.py")
        return False
    
    import subprocess
    result = subprocess.run(
        [sys.executable, "test.py", "--model", model_name], capture_output=False
    )
    return result.returncode == 0

def step4_visualize(model_name):
    """Adım 4: Görselleştirme"""
    print("\n" + "=" * 60)
    print("ADIM 4: Görselleştirme")
    print("=" * 60)
    
    ckpt_path = os.path.join("checkpoints", model_name, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print("HATA: Eğitilmiş model bulunamadı!")
        return False
    
    import subprocess
    # Tahminleri görselleştir
    result1 = subprocess.run(
        [
            sys.executable,
            "visualize.py",
            "--model",
            model_name,
            "--num_samples",
            "10",
        ],
        capture_output=False,
    )
    
    # Eğitim geçmişini çiz
    history_path = os.path.join("results", model_name, "training_history.json")
    if os.path.exists(history_path):
        subprocess.run(
            [sys.executable, "visualize.py", "--model", model_name, "--plot_history"],
            capture_output=False,
        )
    
    return result1.returncode == 0

def main():
    """Ana fonksiyon"""
    import argparse
    
    parser = argparse.ArgumentParser(description="RGB to HSI Projesi - Tüm Adımlar")
    parser.add_argument("--step", type=int, choices=[1, 2, 3, 4],
                       help="Sadece belirli bir adımı çalıştır (1: preprocessing, 2: train, 3: test, 4: visualize)")
    parser.add_argument("--skip-preprocessing", action="store_true",
                       help="Ön işlemeyi atla (veriler zaten hazırsa)")
    parser.add_argument("--skip-train", action="store_true",
                       help="Eğitimi atla")
    parser.add_argument("--skip-test", action="store_true",
                       help="Testi atla")
    parser.add_argument("--skip-visualize", action="store_true",
                       help="Görselleştirmeyi atla")
    parser.add_argument(
        "--model",
        type=str,
        default="hscnn",
        choices=available_models(),
        help="Çalıştırılacak model",
    )
    
    args = parser.parse_args()
    model_name = args.model.lower()
    
    # Tek adım çalıştırma
    if args.step:
        if args.step == 1:
            step1_preprocessing()
        elif args.step == 2:
            step2_train(model_name)
        elif args.step == 3:
            step3_test(model_name)
        elif args.step == 4:
            step4_visualize(model_name)
        return
    
    # Tüm adımları çalıştır
    print("\n" + "=" * 60)
    print("RGB to HSI Projesi - Tüm Adımlar")
    print("=" * 60)
    
    success = True
    
    # Adım 1: Veri ön işleme
    if not args.skip_preprocessing:
        success = step1_preprocessing()
        if not success:
            print("\nVeri ön işleme başarısız! Devam edilemiyor.")
            return
    else:
        print("\nVeri ön işleme atlandı.")
    
    # Adım 2: Eğitim
    if not args.skip_train:
        success = step2_train(model_name)
        if not success:
            print("\nEğitim başarısız!")
            return
    else:
        print("\nEğitim atlandı.")
    
    # Adım 3: Test
    if not args.skip_test:
        success = step3_test(model_name)
        if not success:
            print("\nTest başarısız!")
    else:
        print("\nTest atlandı.")
    
    # Adım 4: Görselleştirme
    if not args.skip_visualize:
        step4_visualize(model_name)
    else:
        print("\nGörselleştirme atlandı.")
    
    print("\n" + "=" * 60)
    print("Tüm adımlar tamamlandı!")
    print("=" * 60)

if __name__ == "__main__":
    main()



