# Retrieval evaluation

- Date: 2026-12-22
- Questions: 30 covered questions (of 40 in the golden set).
- Labels: Gold times were set by a model reading the captions (claude_from_captions). 10 of 30 have `human_checked: true`; the rest are unchecked, so this is not a human-labelled set.
- Embedding: `@cf/baai/bge-m3`. Vector store: qdrant local.
- `hybrid + rerank`: Jina `jina-reranker-v3.5`. `hybrid + Cloudflare rerank`: `@cf/baai/bge-reranker-base`. The two never stand in for each other here.
- Rerank setups score the hybrid top 20; the app keeps the top 5, so Hit@5 is what the app sees.
- A chunk is correct if it overlaps `gold_start`–`gold_end` or a `gold_extra` range.
- Latency is per question: embedding + Qdrant (+ rerank). A cached call counts the time its live call took, not the cache read. Waits for rate limits are not counted.
- Live calls this run: 0 embedding, 0 Jina (0 tokens), 0 Cloudflare rerank.
- With 30 questions, one question is about 3.3 points. A gap of one or two questions is noise, not an improvement.

## All covered questions

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | 60% (18/30) | 80% (24/30) | 87% (26/30) | 0.72 | 508 | 1528 |
| sparse | 37% (11/30) | 47% (14/30) | 50% (15/30) | 0.41 | 523 | 1544 |
| hybrid | 60% (18/30) | 80% (24/30) | 90% (27/30) | 0.73 | 533 | 1550 |
| hybrid + rerank | 63% (19/30) | 93% (28/30) | 93% (28/30) | 0.77 | 1492 | 3573 |
| hybrid + Cloudflare rerank | 53% (16/30) | 70% (21/30) | 80% (24/30) | 0.65 | 1380 | 2536 |

## By group

Each cell: Hit@5 count / group size · MRR@10.

### By caption language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| en | 15 | 15/15 · 0.97 | 13/15 · 0.69 | 15/15 · 0.97 | 15/15 · 0.93 | 15/15 · 0.88 |
| hi | 15 | 11/15 · 0.48 | 2/15 · 0.13 | 12/15 · 0.49 | 13/15 · 0.60 | 9/15 · 0.41 |

### By question language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| banglish | 4 | 2/4 · 0.42 | 2/4 · 0.31 | 2/4 · 0.42 | 3/4 · 0.46 | 2/4 · 0.34 |
| bn | 4 | 4/4 · 1.00 | 2/4 · 0.33 | 4/4 · 1.00 | 4/4 · 0.71 | 4/4 · 0.69 |
| en | 8 | 8/8 · 0.94 | 5/8 · 0.54 | 8/8 · 0.94 | 8/8 · 0.92 | 8/8 · 0.85 |
| hi | 4 | 3/4 · 0.66 | 2/4 · 0.50 | 4/4 · 0.69 | 4/4 · 0.75 | 3/4 · 0.78 |
| hinglish | 10 | 9/10 · 0.59 | 4/10 · 0.35 | 9/10 · 0.59 | 9/10 · 0.80 | 7/10 · 0.53 |

### By script

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| Hinglish or Banglish (Roman letters) on Hindi captions | 8 | 5/8 · 0.26 | 0/8 · 0.00 | 5/8 · 0.26 | 6/8 · 0.54 | 3/8 · 0.24 |

## Missed by `hybrid + rerank` at Hit@5

- **q26** (banglish on hi captions) window slide korar por notun sum kivabe ber kore?  
  Gold: 24:09–25:06, 25:19–25:45, 34:56–35:52. First correct rank: none in top 20. Returned:
  1. 14:13–15:12 एरे ही देखना है। हर बार आपको दो-दो साइज का सब एरे देखना है और उसमें से सम बताना
  2. 32:35–33:32 रेस्ट और सम। ठीक है? इसका क्या मतलब होता है कि अगर अगर अभी का रिजल्ट अभी सम से क
  3. 33:26–34:23 स्लाइड हो गया। विंडो आपका स्लाइड हो गया ना? जी देखिए कहां था एरे? ये करते ही आपक
  4. 18:25–19:25 उसका गोल है कंप्यूटर को इंसान की तरह सोचवाना। जितना भी इमेज प्रोसेसिंग वो क्या ह
  5. 5:48–6:48 का साइज नहीं बदल रहा है अगर विंडो तीन साइज का है तो वो विंडो तीन ही साइज का है ब
- **q30** (hinglish on hi captions) window ki length high minus low plus one kyun hoti hai?  
  Gold: 1:03:29–1:03:58. First correct rank: none in top 20. Returned:
  1. 45:56–46:54 एक इसका नाइव सॉल्यूशन क्या है? पिछले क्वेश्चन में हम लोग क्या कर रहे थे? पिछले क
  2. 28:20–29:20 पे। ठीक है? जब K आपका साइज़ हो के कुछ और हो गया तो नहीं ऐसा मत करिएगा। ठीक है? अब
  3. 44:16–45:14 क्वेश्चन पढ़ेंगे तो आपसे ये पूछा जाएगा आपको ये बिल्कुल नहीं आएगा। ठीक है? क्यों?
  4. 14:13–15:12 एरे ही देखना है। हर बार आपको दो-दो साइज का सब एरे देखना है और उसमें से सम बताना
  5. 55:05–56:04 रहा था। वेरी गुड। अब आपका लेंथ क्या है? अब आपका विंडो क्या है? इसको निकाल दिए। इ
