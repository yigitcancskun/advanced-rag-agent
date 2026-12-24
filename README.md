# Advanced RAG Agent

<p align="left">
  <a href="https://github.com/yigitcancskun/advanced-rag-agent"><img src="https://img.shields.io/badge/GitHub-yigitcancskun%2Fadvanced--rag--agent-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" /></a>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langgraph&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Chroma-FF6446?style=flat-square" alt="Chroma" />
</p>

LangGraph ile kurulmuş, kendi cevabını denetleyen bir RAG sistemi. Soruyu vektör
veritabanına veya web aramasına yönlendirir, bulunan dokümanların alakasını
değerlendirir, cevabın dokümanlara dayanıp dayanmadığını ve soruyu yanıtlayıp
yanıtlamadığını kontrol eder.

<p align="center"><img src="assets/readme/soru.gif" width="840" alt="&quot;Yapay zeka ajanı nedir?&quot; sorusu yağmurlu bir akşamda bir kütüphaneye geliyor. Baykuş kütüphaneci soruyu raydan rafa yolluyor. Raftan gelen parçalara tek tek bakıyor, biri sepete düşüyor, sonra web'den bir kâğıt ekleniyor. Bunlara bakılarak yazılan cevaba onay damgası vuruluyor ve sayfa sorana dönüyor."></p>

Tek bir soruyu baştan sona izleyelim: "Yapay zeka ajanı nedir?" Soru önce nereye
bakılacağını öğrenir, bulunanlar elenir, yazılan cevap da gösterilmeden önce
kontrol edilir. Bu yolculuk temsilîdir; bir parçanın elenip elenmeyeceğine ve
cevabın kaçıncı denemede geçeceğine her çalıştırmada dil modeli karar verir.

## 1. Rafa mı, web'e mi?

<p align="center"><img src="assets/readme/yonlendirici.gif" width="840" alt="Yönlendirici baykuş, soru kartını iki raydan rafa gidene yolluyor ve raftan metin parçaları çekiliyor. Tabelalarda &quot;yapay zeka ajanları → raf&quot; ve &quot;diğer her şey → web&quot; yazıyor; web rayı boş kalıyor."></p>

Yönlendirici bir dil modelidir. Yapay zeka ajanlarıyla ilgili soruları, önceden
indekslenen sayfaların durduğu rafa (Chroma), diğer her şeyi web aramasına
gönderir. Bizim sorumuz için beklenen yol raftır.

## 2. Gelenler eleniyor

<p align="center"><img src="assets/readme/eleme.gif" width="840" alt="Baykuş, raftan gelen parçaları tek tek soruyla karşılaştırıyor. İlgili olanlar tepside kalıyor, ilgisiz bulunan biri sepete düşüyor. Bunun üzerine web'e de bakılıyor ve gelen tek kâğıt tepsideki parçaların yanına ekleniyor."></p>

Raftan gelen parçalar tek tek soruyla karşılaştırılır ve ilgisiz olanlar atılır.
Tek bir parça bile elenirse web'de de arama yapılır; sonuç, ayrıca elenmeden
kalan parçaların yanına eklenir.

## 3. Cevap kendini kontrol ediyor

<p align="center"><img src="assets/readme/kontrol.gif" width="840" alt="Cevap iki kapıdan sırayla geçiyor: &quot;belgelere dayanıyor mu?&quot; ve &quot;soruyu yanıtlıyor mu?&quot; İlk deneme birinci kapıda kalıp buruşturuluyor. İkinci deneme iki kapıdan da geçip onay damgası alıyor."></p>

Modelden, cevabı yalnızca eldeki belgelere bakarak yazması istenir. Sonra önce
cevabın belgelere dayanıp dayanmadığı, ardından soruyu yanıtlayıp yanıtlamadığı
sorulur. Belgelere dayanmayan cevap yeniden yazılır; soruyu yanıtlamayan cevap
için, henüz bakılmadıysa, önce web'de arama yapılır.

## 4. En fazla üç deneme

<p align="center"><img src="assets/readme/uc-deneme.gif" width="840" alt="Üç cevap denemesi de kapıdan dönüyor ve üç deneme kutusu doluyor. Son cevap terminalde şu uyarıyla gösteriliyor: &quot;Uyarı: bu cevap kalite kontrolünden geçemedi (not_grounded).&quot;"></p>

Toplam üretim sayısı `MAX_ATTEMPTS = 3` ile sınırlı. Kontrolden geçemeyen cevap
uyarıyla birlikte gösterilir.

## Akış

```mermaid
flowchart TD
  S([Soru]) --> R{Yönlendirici}
  R -- ajan konuları --> RET[retrieve]
  R -- diğer --> WEB[web_search]
  RET --> GD[grade_documents]
  GD -- hepsi alakalı --> GEN[generate]
  GD -- alakasız var --> WEB
  WEB --> GEN
  GEN --> GG[grade_generation]
  GG -- dayanaksız --> GEN
  GG -- yetersiz, web denenmedi --> WEB
  GG -- yeterli veya deneme hakkı bitti --> E([Cevap])
```

## Kurulum

Python 3.12 gerekir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env             # OPENAI_API_KEY değerini doldur
python ingestion.py              # sources.txt içindeki sayfaları indeksler
python main.py "Yapay zeka ajanı nedir?"
```

Web araması DuckDuckGo ile yapılır, ayrı bir anahtar gerekmez.

## Ölçüm

`eval/questions.jsonl` içinde 26 soru var: 20'si indekslenen üç kaynaktan, 6'sı
web aramasından cevaplanması gereken sorular.

```bash
python -m eval.evaluate                   # tam ölçüm
python -m eval.evaluate --retrieval-only  # yalnızca doküman bulma
python -m eval.evaluate --limit 3         # hızlı deneme
```

| Metrik | Anlamı |
| --- | --- |
| `routing_accuracy` | Soru doğru kaynağa yönlendirildi mi |
| `retrieval_hit_rate` | Beklenen kaynaktan kanıt metnini içeren parça bulundu mu |
| `answer_accuracy` | LLM hakemine göre cevap referansla uyuşuyor mu |
| `verified_rate` | Cevap sistemin kendi kontrolünden geçti mi |
| `avg_attempts` | Soru başına ortalama üretim sayısı |
| `web_search_rate` | Web aramasına başvurulan soru oranı |

`answer_accuracy` bir LLM hakemine dayanır; sonuçları `eval/results/` altındaki
ayrıntı dosyasından elle de kontrol et.

## Testler

```bash
pytest
```

Testler API anahtarı ve internet istemez; LLM, arama ve embedding yerine sahte
bileşenler kullanır.

## Yapı

```
├── main.py              # komut satırı girişi
├── ingestion.py         # sayfaları indirip Chroma'ya yazar
├── sources.txt          # indekslenen URL'ler
├── graph/
│   ├── graph.py         # LangGraph akışı
│   ├── state.py
│   ├── chains/          # yönlendirici, üretim ve değerlendirici chain'ler
│   └── nodes/
├── eval/                # soru seti ve ölçüm betiği
└── tests/
```

---

Projenin temeli, Atıl Samancıoğlu'nun "Yapay Zeka Uygulamaları: LangChain, RAG,
LLM Orchestration" kursuna dayanır. Akıştaki düzeltmeler, testler ve ölçüm
altyapısı sonradan eklenmiştir.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yigitcancskun/advanced-rag-agent&type=date&legend=top-left)](https://www.star-history.com/#yigitcancskun/advanced-rag-agent&type=date&legend=top-left)
