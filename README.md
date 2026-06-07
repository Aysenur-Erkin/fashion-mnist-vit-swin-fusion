# ViT ve Swin Transformer ile Fashion-MNIST Sınıflandırması

Bu proje, Fashion-MNIST veri setindeki kıyafet görüntülerini ViT tabanlı modeller kullanarak sınıflandırmayı amaçlar. Çalışmada Vanilla ViT ve Swin Transformer modellerinden çıkarılan özellikler tek başına ve birleştirilmiş şekilde değerlendirilmiştir.

## Projenin Amacı

Bu projede amaç, transformer tabanlı iki farklı görüntü modelinin Fashion-MNIST veri setindeki başarısını karşılaştırmak ve bu modellerden elde edilen özelliklerin birleştirilmesinin sonuca etkisini incelemektir.

Projede kullanılan modeller:

- Vanilla ViT
- Swin Transformer

Bu modeller hem feature extraction yöntemiyle hem de fine-tuning yaklaşımıyla değerlendirilmiştir.

## Kullanılan Veri Seti

Projede Fashion-MNIST veri seti kullanılmıştır. Veri seti 10 farklı kıyafet sınıfından oluşur.

Sınıflar:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

Deneylerde bilgisayar kaynaklarını zorlamamak için veri setinin tamamı kullanılmamıştır:

- Eğitim verisi: 1000 görüntü
- Doğrulama verisi: 300 görüntü
- Test verisi: 500 görüntü

Fashion-MNIST görüntüleri normalde 28x28 boyutunda ve gri seviyelidir. ViT ve Swin Transformer modelleri 224x224 boyutunda 3 kanallı görüntü beklediği için görüntüler yeniden boyutlandırılmış ve 3 kanallı hale getirilmiştir.

## Kullanılan Modeller

### Vanilla ViT

ViT, görüntüyü küçük parçalara yani patchlere ayırarak çalışır. Bu parçalar arasındaki ilişkileri öğrenmeye çalışır. Böylece görüntünün farklı bölgeleri arasındaki bağlantıları dikkate alabilir.

Kodda kullanılan model:

```text
vit_tiny_patch16_224
```

### Swin Transformer

Swin Transformer da transformer tabanlı bir modeldir. Ancak görüntüyü doğrudan tüm patchler üzerinden değil, pencere tabanlı bir yapı ile işler. Önce küçük bölgelerdeki bilgileri öğrenir, sonra daha genel bir temsil oluşturur.

Kodda kullanılan model:

```text
swin_tiny_patch4_window7_224
```

## Kullanılan Yöntemler

Projede aşağıdaki yöntemler uygulanmıştır:

1. **Feature Extraction**
   - ViT ve Swin modellerinin son sınıflandırma başlıkları kaldırılmıştır.
   - `num_classes=0` kullanılarak modeller özellik çıkarıcı olarak çalıştırılmıştır.

2. **Feature Scaling**
   - Çıkarılan özellikler `StandardScaler` ile ölçeklendirilmiştir.

3. **Feature Fusion**
   - ViT ve Swin özellikleri iki farklı yöntemle birleştirilmiştir:
     - Concatenation
     - Weighted fusion

4. **MLP Classification**
   - Tekli ve birleştirilmiş özellikler `MLPClassifier` ile sınıflandırılmıştır.

5. **Fine-tuning**
   - Modellerin son bloklarından bir kısmı eğitime açılmıştır.
   - Böylece modellerin Fashion-MNIST veri setine uyum sağlayıp sağlamadığı incelenmiştir.

## Fusion Yöntemleri

### Concatenation

Concatenation yönteminde ViT ve Swin Transformer modellerinden gelen özellik vektörleri yan yana eklenmiştir. Böylece daha uzun bir özellik vektörü elde edilmiştir.

### Weighted Fusion

Weighted fusion yönteminde özellik vektörleri ortak en küçük boyuta indirilmiş ve eşit ağırlıklarla toplanmıştır. Bu yöntem daha kısa bir temsil oluşturur ancak bazı bilgilerin kaybolmasına neden olabilir.

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install torch torchvision timm numpy scikit-learn
```

## Çalıştırma

Python dosyasını çalıştırmak için:

```bash
python vit_fusion.py
```

Kod çalıştırıldığında:

- Fashion-MNIST veri seti indirilir.
- Görüntüler 224x224 boyutuna getirilir ve 3 kanallı yapılır.
- ViT ve Swin modellerinden özellik çıkarılır.
- Tek model, concatenation ve weighted fusion deneyleri yapılır.
- Fine-tuning deneyleri çalıştırılır.
- Sonuçlar tablo halinde ekrana yazdırılır.

## Deney Sonuçları

Deneylerde en yüksek F1-score değeri Single_Swin deneyinde elde edilmiştir. En yüksek accuracy değeri ise Weighted_ViT_Swin deneyinde görülmüştür.

| Deney | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Single_Swin | 0.8480 | 0.8418 | 0.8393 | 0.8392 |
| Weighted_ViT_Swin | 0.8500 | 0.8411 | 0.8395 | 0.8386 |
| Concat_ViT_Swin | 0.8440 | 0.8357 | 0.8319 | 0.8331 |
| FineTuning_Swin | 0.8160 | 0.8309 | 0.8029 | 0.8038 |
| Single_ViT | 0.7720 | 0.7577 | 0.7578 | 0.7561 |
| FineTuning_ViT | 0.5940 | 0.5898 | 0.5678 | 0.5661 |

## Genel Değerlendirme

Sonuçlara göre Swin Transformer, Vanilla ViT modeline göre daha başarılı özellikler çıkarmıştır. Weighted fusion accuracy değerini artırmış olsa da F1-score açısından Single_Swin deneyi çok küçük farkla daha başarılı olmuştur.

Fine-tuning deneyleri feature extraction kadar iyi sonuç vermemiştir. Bunun nedeni eğitim verisinin sınırlı olması, fine-tuning epoch sayısının düşük tutulması ve deneylerin CPU üzerinde çalıştırılması olabilir.

## Proje Dosyaları

Örnek dosya yapısı:

```text
project/
│
├── vit_fusion.py
├── README.md
└── rapor.pdf
```

## Kullanılan Teknolojiler

- Python
- PyTorch
- torchvision
- timm
- NumPy
- scikit-learn
- Fashion-MNIST
- Vanilla ViT
- Swin Transformer

## Not

Bu proje, transformer tabanlı görüntü sınıflandırma modellerinin Fashion-MNIST veri seti üzerindeki başarısını ve özellik füzyonunun etkisini incelemek amacıyla hazırlanmıştır.
