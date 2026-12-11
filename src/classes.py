"""CheXpert sınıf sözleşmesi (bağımlılıksız).

14 çıktı logit'inin sırası bu listeyle belirlenir. torch/torchvision import etmez; böylece API ve
ONNX-only betikler (Raspberry Pi) sınıf listesine erişmek için torch yüklemek zorunda kalmaz.
`src.dataset.CHEXPERT_14_CLASSES` aynı nesneyi yeniden dışa aktarır.
"""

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

# CheXpert yarışmasının 5 ana değerlendirme sınıfı
CHEXPERT_5_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
