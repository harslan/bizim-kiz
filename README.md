# Bizim Kız

Anne sözleriyle büyüyen minik bir dil modeli. Işığa dokun, konuşsun: **https://harslan.github.io/bizim-kiz/**

![Bizim Kız](kart.jpg)

Sıfırdan eğitildi. Bildiği tek şey [`anne.txt`](anne.txt) içindeki cümleler. İlk gün büyürken gerçekten söyledikleri:

| Adım | Ne dedi |
|---|---|
| 1 | `N?mOpğDz.SV…` |
| 22 | mrav |
| 99 | Çoyon arunler? |
| 317 | Üstüne bir sön. |
| 847 | Ağlama, geçti geçti. |

Bebekken uyduruyor, büyüyünce duyduğunu söylüyor. Bu kadar az cümleyle sonunda ezberliyor.

## Sen de öğret

Çocukken sana en çok söylenen cümle neydi?

- X'te [@harslan_ai](https://x.com/harslan_ai) hesabına yaz, ya da
- `anne.txt` dosyasının sonuna ekleyip pull request aç. İstersen adını da yaz: `Varınca haber ver. | Ayşe`

Uygun cümleler eklenince kız kendiliğinden yeniden büyür (GitHub Actions) ve günlüğüne yazılır. Cümle en çok 80 harf olsun. İsim, telefon gibi özel şeyler yazma.

## Kendi kızını büyüt

```
pip install jax optax
python buyut.py          # anne.txt'yi değiştirip çalıştır, bir iki dakika sürer
python -m http.server    # sonra http://localhost:8000
```

`buyut.py` modeli eğitir, `beyin.js` tarayıcıda konuşturur. Sunucu yok.

## Kimden

İlham, [Avenox'un filmindeki](https://x.com/Avenoxai/status/2136142035761701114) küçük mum. Fikir Hasan Arslan ve Claude Opus 5.6. İlk 85 cümleyi, kodu ve çizimleri Opus 5.6 yazdı.

Kod MIT lisanslı. Yazı tipleri Baloo 2 ve Nunito, SIL Open Font License.
