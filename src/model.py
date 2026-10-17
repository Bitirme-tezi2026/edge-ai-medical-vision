import torch
import torch.nn as nn
from torchvision import models


class CheXpertDenseNet121(nn.Module):
    def __init__(self, num_classes=14, pretrained=True):
        """
        num_classes: Tahmin edilecek hastalık sayısı (14)
        pretrained: ImageNet üzerinde önceden eğitilmiş ağırlıkları kullan
        """
        super(CheXpertDenseNet121, self).__init__()

        # 1. Önceden eğitilmiş DenseNet-121 modelini yükle
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.densenet = models.densenet121(weights=weights)

        # 2. DenseNet'in orijinal son katmanındaki (classifier) giriş boyutunu öğren (1024)
        num_ftrs = self.densenet.classifier.in_features

        # 3. Son katmanı sök ve yerine 14 sınıf üreten katmanımızı yerleştir
        self.densenet.classifier = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        """
        İleriye yayılım (Forward pass):
        Girdi x: [Batch_Size, 3, 224, 224] boyutunda görsel tensörü
        Çıktı: [Batch_Size, 14] boyutunda ham skorlar (logits)
        """
        return self.densenet(x)


# Test bloğu: src/model.py doğrudan çalıştırıldığında mimariyi test eder
if __name__ == "__main__":
    print("DenseNet-121 modeli oluşturuluyor...")
    model = CheXpertDenseNet121(num_classes=14, pretrained=True)

    # Sahte bir mini-batch görseli üret (Örn: 2 adet 224x224 RGB resim)
    dummy_input = torch.randn(2, 3, 224, 224)

    # Modeli test et
    output = model(dummy_input)

    print(f"Model başarıyla kuruldu.")
    print(f"Girdi Boyutu  : {dummy_input.shape}")
    print(f"Çıktı Boyutu  : {output.shape} (Beklenen: [2, 14])")