# Retrieval evaluation

- Date: 2026-12-22
- Questions: 30 covered questions (of 40 in the golden set).
- Labels: Gold times were set by a model reading the captions (claude_from_captions). 10 of 30 have `human_checked: true`; the rest are unchecked, so this is not a human-labelled set.
- Embedding: `@cf/baai/bge-m3`. Vector store: qdrant local.
- `hybrid + rerank`: Jina `jina-reranker-v3.5`. `hybrid + Cloudflare rerank`: `@cf/baai/bge-reranker-base`. The two never stand in for each other here. The app does not use Cloudflare reranking, which measured worse than no reranking; its row keeps that visible.
- Rerank setups score the hybrid top 20; the app keeps the top 5, so Hit@5 is what the app sees.
- A chunk is correct if it overlaps `gold_start`–`gold_end` or a `gold_extra` range.
- Latency is per question: embedding + Qdrant (+ rerank). A cached call counts the time its live call took, not the cache read. Waits for rate limits are not counted.
- Live calls this run: 0 embedding, 13 Jina (71483 tokens), 13 Cloudflare rerank.
- Jina tokens per question (mean, cached calls included): 8,141.
- With 30 questions, one question is about 3.3 points. A gap of one or two questions is noise, not an improvement.

## All covered questions

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | 57% (17/30) | 83% (25/30) | 87% (26/30) | 0.70 | 513 | 1531 |
| sparse | 37% (11/30) | 50% (15/30) | 50% (15/30) | 0.43 | 537 | 1552 |
| hybrid | 53% (16/30) | 83% (25/30) | 87% (26/30) | 0.69 | 550 | 1568 |
| hybrid + rerank | 80% (24/30) | 90% (27/30) | 93% (28/30) | 0.85 | 1143 | 2391 |
| hybrid + Cloudflare rerank | 63% (19/30) | 77% (23/30) | 87% (26/30) | 0.72 | 1088 | 1992 |

## By group

Each cell: Hit@5 count / group size · MRR@10.

### By caption language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| en | 15 | 15/15 · 0.84 | 13/15 · 0.72 | 15/15 · 0.86 | 15/15 · 0.96 | 15/15 · 0.88 |
| hi | 15 | 11/15 · 0.56 | 2/15 · 0.14 | 11/15 · 0.53 | 13/15 · 0.75 | 11/15 · 0.56 |

### By question language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| banglish | 4 | 3/4 · 0.46 | 2/4 · 0.33 | 3/4 · 0.46 | 3/4 · 0.49 | 2/4 · 0.41 |
| bn | 4 | 4/4 · 1.00 | 2/4 · 0.50 | 4/4 · 1.00 | 4/4 · 1.00 | 4/4 · 1.00 |
| en | 8 | 8/8 · 0.94 | 5/8 · 0.56 | 8/8 · 0.88 | 8/8 · 1.00 | 8/8 · 0.92 |
| hi | 4 | 4/4 · 0.83 | 2/4 · 0.42 | 4/4 · 0.75 | 4/4 · 1.00 | 4/4 · 0.80 |
| hinglish | 10 | 7/10 · 0.44 | 4/10 · 0.35 | 7/10 · 0.49 | 9/10 · 0.75 | 8/10 · 0.55 |

### By script

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| Hinglish or Banglish (Roman letters) on Hindi captions | 8 | 4/8 · 0.24 | 0/8 · 0.00 | 4/8 · 0.24 | 6/8 · 0.52 | 4/8 · 0.28 |

## Missed by `hybrid + rerank` at Hit@5

- **q26** (banglish on hi captions) window slide korar por notun sum kivabe ber kore?  
  Gold: 24:09–25:06, 25:19–25:45, 34:56–35:52. First correct rank: 7. Returned:
  1. 5:17–6:00 है। स्लाइडिंग डोर देखे होंगे ना हाथ से स्लाइड करते हैं। तो ऐसे ही पहले ये विंडो
  2. 5:51–6:35 साइज का है तो वो विंडो तीन ही साइज का है बस स्लाइड आप करा रहे हैं इधर से उधर तक
  3. 14:32–15:16 कोई भी सब एरे दो का ही होना चाहिए। कहने को तो 400 भी अकेले एक सब एरे हैं। कहने क
  4. 12:10–12:54 हो, s2 हो, s3 हो। इनमें जो भी मैक्सिमम है उसको रिटर्न कर दीजिए। तो अगर इस क्वेश्
  5. 33:42–34:27 गया। आपका विंडो स्लाइड हो गया। ठीक है? वेरी गुड। अगला स्टेप क्या था? इस विंडो का
- **q30** (hinglish on hi captions) window ki length high minus low plus one kyun hoti hai?  
  Gold: 1:03:29–1:03:58. First correct rank: none in top 20. Returned:
  1. 27:54–28:39 नंबर टू पे। इससे हम लोग को क्या फॉर्मेट समझ में आ रहा है? कि जब k = 2 है और आपका
  2. 44:16–45:00 क्वेश्चन पढ़ेंगे तो आपसे ये पूछा जाएगा आपको ये बिल्कुल नहीं आएगा। ठीक है? क्यों?
  3. 46:37–47:20 ज़ीरो कर दिए और हाई को कुछ और मतलब जैसे टू या थ्री या कहीं कहीं और रख दिए। क्यों?
  4. 58:53–59:36 क्या है? इनफार्मेशन क्या है विंडो का? सम। शुरू में आपके पास कितना है? मतलब कितना
  5. 36:03–36:48 भी आगे बढ़ गया। उसका कोई दिक्कत नहीं है। लो माइनस वन हट गया। हाई प्लस प्लस आती ह
