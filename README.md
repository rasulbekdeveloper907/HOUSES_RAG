# HOUSES_RAG
### Construction Standards Knowledge Base — RAG System

**HOUSES_RAG** — bu SHNK (Shaharsozlik normalari va qoidalari), SHNQ va QMQ kabi qurilish sohasiga oid me'yoriy hujjatlar asosida foydalanuvchilarning savollariga javob beruvchi Retrieval-Augmented Generation (RAG) tizimi.

Loyihaning asosiy maqsadi — katta hajmdagi qurilish me'yoriy hujjatlari ichidan kerakli ma'lumotlarni topish, ularni tahlil qilish va foydalanuvchiga tegishli hujjat, band hamda sahifa manbalarini ko'rsatgan holda javob qaytarish.

---

## 1. Project Objectives

- SHNK, SHNQ va QMQ hujjatlarini PDF formatida tizimga yuklash.
- Hujjatlardan matn va kerakli metadata ma'lumotlarini ajratib olish.
- Hujjatlarni tozalash va mantiqiy qismlarga (chunks) ajratish.
- Matnlarni embedding vektorlariga aylantirish.
- Embeddinglarni Qdrant Vector Database'da saqlash.
- Foydalanuvchi savollariga semantik qidiruv orqali tegishli ma'lumotlarni topish.
- Topilgan ma'lumotlar asosida LLM yordamida javob generatsiya qilish.
- Javob bilan birga hujjat nomi, bandi va sahifa raqamini ko'rsatish.
- Hujjatlarda javob topilmasa, buni ochiq bildirish.

## 2. System Architecture

Loyiha ikkita asosiy pipeline asosida ishlaydi:

### A. Indexing Pipeline

Bu jarayon me'yoriy hujjatlarni RAG tizimiga tayyorlash uchun ishlatiladi.

```text
PDF Documents
      |
      v
Document Loading
      |
      v
Document Cleaning
      |
      v
Metadata Extraction
      |
      v
Text Chunking
      |
      v
Embedding Generation
      |
      v
Qdrant Vector Database
```

### B. Retrieval & Generation Pipeline

Bu jarayon foydalanuvchi savoliga javob topish uchun ishlatiladi.

```text
User Question
      |
      v
Query Processing
      |
      v
Query Embedding
      |
      v
Vector Search (Qdrant)
      |
      v
Reranking
      |
      v
Context Building
      |
      v
Prompt Engineering
      |
      v
LLM Generation
      |
      v
Source Citation
      |
      v
Final Answer
```

## 3. Project Structure

```text
HOUSES_RAG/
│
├── Extra/
│   ├── logs/
│   ├── reports/
│   ├── experiments/
│   └── utils/
│
├── config/
│   ├── settings.py
│   ├── qdrant_config.py
│   ├── embedding_config.py
│   └── llm_config.py
│
├── indexing/
│   ├── 01_DOCUMENTS/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── metadata/
│   │
│   ├── 02_DOCUMENT_LOADING/
│   ├── 03_DOCUMENT_CLEANING/
│   ├── 04_METADATA_EXTRACTION/
│   ├── 05_CHUNKING/
│   ├── 06_EMBEDDINGS/
│   ├── 07_VECTOR_INDEXING/
│   ├── 08_INDEXING_PIPELINE/
│   └── 09_INDEXING_EVALUATION/
│
├── retrieved_generation/
│   ├── 01_QUERY_PROCESSING/
│   ├── 02_QUERY_EMBEDDING/
│   ├── 03_RETRIEVAL/
│   ├── 04_RERANKING/
│   ├── 05_CONTEXT_BUILDING/
│   ├── 06_PROMPT_ENGINEERING/
│   ├── 07_LLM_GENERATION/
│   ├── 08_SOURCE_CITATION/
│   ├── 09_RAG_PIPELINE/
│   └── 10_RETRIEVAL_EVALUATION/
│
├── qdrant_local/
│
├── UI/
│   ├── components/
│   └── assets/
│
├── tests/
├── scripts/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| PDF Processing | PyMuPDF / PyPDF |
| Text Processing | Python |
| Embedding Model | BGE-M3 (planned) |
| Vector Database | Qdrant |
| LLM | Ollama / compatible LLM API |
| Retrieval | Semantic Search |
| Reranking | Cross-Encoder (planned) |
| Backend / UI | Streamlit (planned) |
| Environment | Python Virtual Environment |
| Version Control | Git / GitHub |

*Texnologiyalar loyiha davomida test natijalariga qarab aniqlashtiriladi.*

## 5. Document Metadata

Har bir hujjat va uning chunklari bilan birga quyidagi metadata saqlanishi rejalashtirilgan:

- `document_id` — hujjatning unikal identifikatori.
- `document_name` — hujjat nomi.
- `document_number` — SHNK yoki SHNQ hujjat raqami.
- `document_type` — hujjat turi.
- `section` — bo'lim nomi.
- `clause` — hujjat bandi.
- `page_number` — PDF sahifa raqami.
- `text` — chunk matni.
- `source_file` — asl PDF fayl manzili.

Bu metadata foydalanuvchiga javobning qaysi me'yoriy hujjat va qaysi banddan olinganini ko'rsatish uchun xizmat qiladi.

## 6. Example Usage

**User Question:**

> SHNK hujjatiga ko'ra, qurilish loyihalarida qanday talablar belgilangan?

**Expected RAG Response:**

Tizim tegishli SHNK hujjatini qidiradi, savolga mos bandlarni topadi va quyidagi shaklda javob qaytaradi:

**Javob:**  
Topilgan me'yoriy hujjatdagi tegishli talablar asosida javob shakllantiriladi.

**Manba:**
- Hujjat: SHNK [hujjat raqami]
- Bo'lim: [bo'lim nomi]
- Band: [band raqami]
- Sahifa: [sahifa raqami]

*Yuqoridagi javob formati namuna hisoblanadi, haqiqiy me'yoriy talab emas.*

## 7. Core Principles

1. **Source-Based Answers** — javoblar yuklangan me'yoriy hujjatlarga asoslanishi kerak.
2. **Accurate Retrieval** — savolga eng mos hujjat qismlari topilishi kerak.
3. **Source Citation** — har bir muhim javob uchun manba ko'rsatilishi kerak.
4. **No Hallucination** — hujjatda asos topilmasa, tizim taxminiy me'yoriy talab yaratmasligi kerak.
5. **Modular Architecture** — har bir jarayon alohida modulda tashkil qilinadi.
6. **Scalability** — kelajakda yangi SHNK, SHNQ va QMQ hujjatlarini qo'shish imkoniyati bo'lishi kerak.

## 8. Installation

Repository'ni klon qilish:

```bash
git clone https://github.com/rasulbekdeveloper907/HOUSES_RAG.git
cd HOUSES_RAG
```

Virtual environment yaratish:

```bash
python -m venv .venv
```

Windows Git Bash'da faollashtirish:

```bash
source .venv/Scripts/activate
```

Kutubxonalarni o'rnatish:

```bash
pip install -r requirements.txt
```

## 9. Project Status

**Current Stage:** Initial Architecture Setup

- [x] GitHub repository yaratildi.
- [x] Asosiy papkalar yaratildi.
- [x] Modular RAG arxitekturasi belgilandi.
- [ ] PDF document loading.
- [ ] Document cleaning.
- [ ] Metadata extraction.
- [ ] Text chunking.
- [ ] Embedding generation.
- [ ] Qdrant indexing.
- [ ] Retrieval pipeline.
- [ ] Reranking.
- [ ] LLM integration.
- [ ] Source citation.
- [ ] Web UI.
- [ ] RAG evaluation.

## 10. Future Development

Kelajakda tizim quyidagi imkoniyatlar bilan kengaytirilishi mumkin:

- Bir nechta me'yoriy hujjatlarni parallel qidirish.
- O'zbek va rus tillaridagi hujjatlar bilan ishlash.
- Hybrid Search (Dense + Sparse Retrieval).
- Reranking orqali qidiruv aniqligini oshirish.
- Hujjatlarning yangilangan va eski versiyalarini farqlash.
- Javoblar uchun sahifa va band bo'yicha manbalarni ko'rsatish.
- RAG tizimi sifatini avtomatik baholash.

---

**Developer:** Rasulbek Ruzmetov  
**Project:** HOUSES_RAG  
**Repository:** https://github.com/rasulbekdeveloper907/HOUSES_RAG  
**Purpose:** Construction Regulatory Documents Question Answering System