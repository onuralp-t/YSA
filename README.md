# Movie Guesser
* Kaggle'daki public domain'de olan [Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)'i kullanıldı. Verinin %80'i training için kullanıldı ve kalan %20'si [3_evaluate.py](./3_evaluate.py) scripti ile modellerin ne kadar iyi tahmin yapabildiklerini ölçmek için kullanıldı.
* Filmlerin çıkış tarihleri, bütçeleri ve ne kadar uzun sürdüklerine dayanarak yapay sinir ağı eğitildi, Linear Regression modeli ve Neural Network yöntemleri karşılaştırıldı.
## Kullanımı
* [requirements.txt](./requirements.txt)'daki kütüphaneleri yükle.
* Bu komutları yürüt:
```sh
python .\1_prepare_data.py
python .\2_train_model.py # biraz uzun sürebilir, bitmesini bekle
python .\3_evaluate.py
```
## Gerçek filmlerle tahmin doğruluğu testi
```console
PS C:\github\onuralp-t\YSA> python .\3_evaluate.py

Evaluating on 956 held-out movies (never seen during training)

Model                    RMSE (log $)       R²       MAPE
──────────────────────────────────────────────────────────
Linear Regression              1.5813   0.4616    1455.3%
Neural Network                 1.5761   0.4651    1275.5%

── Sample predictions (Linear Regression) ──────────────────────────────
Title                                          Actual $    Predicted $    Error
────────────────────────────────────────────────────────────────────────────────
Soulless                                 $   13,218,980 $    3,889,840   -70.6%
Win a Date with Tad Hamilton!            $   16,980,098 $   23,891,317   +40.7%
Love Happens                             $   36,133,014 $   25,606,138   -29.1%
Bluffmaster!                             $    7,133,082 $    3,696,366   -48.2%
The Secret of Moonacre                   $    7,070,330 $   16,746,801  +136.9%
The Darjeeling Limited                   $   24,377,151 $   20,482,625   -16.0%
Star Trek II: The Wrath of Khan          $   96,800,000 $   22,377,888   -76.9%
Big Fish                                 $  122,919,055 $  109,206,292   -11.2%
The Emoji Movie                          $   66,913,939 $   55,436,520   -17.2%
Torque                                   $   46,546,197 $   50,463,121    +8.4%
```
