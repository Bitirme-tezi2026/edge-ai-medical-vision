import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# 14 Patoloji ve Bulgu Sınıfı
CHEXPERT_14_CLASSES = [
    'No Finding',
    'Enlarged Cardiomediastinum',
    'Cardiomegaly',
    'Lung Opacity',
    'Lung Lesion',
    'Edema',
    'Consolidation',
    'Pneumonia',
    'Atelectasis',
    'Pneumothorax',
    'Pleural Effusion',
    'Pleural Other',
    'Fracture',
    'Support Devices'
]

# Stanford yaklaşımına göre U-Ones uygulanacak kritik sınıflar
U_ONES_CLASSES = ['Atelectasis', 'Edema']


class CheXpertDataset(Dataset):
    def __init__(self, csv_file, root_dir, classes=CHEXPERT_14_CLASSES, u_ones_classes=U_ONES_CLASSES, transform=None):
        """
        csv_file: train.csv veya valid.csv dosya yolu
        root_dir: Görsellerin ana klasörü (E:/Kaggle-VeriSeti-Tez)
        classes: Hedef 14 sınıf listesi
        u_ones_classes: Belirsizleri (-1) 1 yapılacak sınıflar
        transform: Görüntü ön işleme ve artırma adımları
        """
        self.root_dir = root_dir
        self.classes = classes
        self.transform = transform

        # CSV'yi oku
        self.df = pd.read_csv(csv_file)

        # 1. Adım: Önce tüm NaN (boş) değerleri 0.0 yap
        self.df[self.classes] = self.df[self.classes].fillna(0.0)

        # 2. Adım: Belirlenen sınıflarda -1.0 olanları 1.0 yap (U-Ones)
        for col in u_ones_classes:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(-1.0, 1.0)

        # 3. Adım: Geriye kalan tüm sınıflardaki -1.0 olanları 0.0 yap (U-Zeros)
        self.df[self.classes] = self.df[self.classes].replace(-1.0, 0.0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Görsel yolunu al ve diski oku
        img_rel_path = self.df.iloc[idx]['Path']

        # 2. CSV'den gelen baştaki 'CheXpert-v1.0-small/' fazlalığını temizle
        img_rel_path = img_rel_path.replace('CheXpert-v1.0-small/', '')

        img_full_path = os.path.join(self.root_dir, img_rel_path)

        # RGB formatına dönüştür (3 kanal)
        image = Image.open(img_full_path).convert('RGB')

        # Görüntü dönüşümlerini (Resize, Normalize vb.) uygula
        if self.transform:
            image = self.transform(image)

        # 14 sınıfın etiketlerini float32 tensörüne çevir
        labels = self.df.iloc[idx][self.classes].values.astype('float32')
        labels = torch.tensor(labels)

        return image, labels


# Test bloğu: Doğrudan src/dataset.py çalıştırıldığında test eder
if __name__ == "__main__":
    CSV_PATH = r"E:\Kaggle-VeriSeti-Tez\train.csv"
    ROOT_DIR = r"E:\Kaggle-VeriSeti-Tez"

    # Hızlı test dönüşümü (224x224 boyutuna indirgeme)
    simple_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    print("Dataset yükleniyor...")
    dataset = CheXpertDataset(
        csv_file=CSV_PATH,
        root_dir=ROOT_DIR,
        transform=simple_transform
    )

    print(f"Toplam Veri Sayısı: {len(dataset)}")

    # İlk görsel ve etiketini test et
    img, lbl = dataset[0]
    print(f"Görsel Boyutu (Tensor): {img.shape}")
    print(f"Etiket Tensörü (14 Sınıf): {lbl}")
    print(f"Etiket Şekli: {lbl.shape}")