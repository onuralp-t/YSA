# Movie Guesser
* Kaggle'daki public domain'de olan [Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)'i kullanıldı. Verinin %80'i training için kullanıldı ve kalan %20'si [3_evaluate.py](./3_evaluate.py) scripti ile modellerin ne kadar iyi tahmin yapabildiklerini ölçmek için kullanıldı.
* Filmlerin çıkış tarihleri, bütçeleri ve ne kadar uzun sürdüklerine dayanarak iki farklı model eğitildi, basit bir Linear Regression modeli ve bir tane Neural Network.
## Kullanımı
* [requirements.txt](./requirements.txt)'daki kütüphaneleri yükle.
* Bu komutları yürüt:
```sh
python .\1_prepare_data.py
python .\2_train_model.py # biraz uzun sürebilir, bitmesini bekle
python .\3_evaluate.py
```
