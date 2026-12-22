# Retrieval evaluation

- Date: 2026-12-22
- Questions: 11 covered questions (of 13 in the holdout set).
- Labels: Gold times were set by a model reading the captions (claude_from_captions). 0 of 11 have `human_checked: true`; the rest are unchecked, so this is not a human-labelled set.
- Embedding: `@cf/baai/bge-m3`. Vector store: qdrant local.
- `hybrid + rerank`: Jina `jina-reranker-v3.5`. `hybrid + Cloudflare rerank`: `@cf/baai/bge-reranker-base`. The two never stand in for each other here. The app does not use Cloudflare reranking, which measured worse than no reranking; its row keeps that visible.
- Rerank setups score the hybrid top 20; the app keeps the top 5, so Hit@5 is what the app sees.
- A chunk is correct if it overlaps `gold_start`–`gold_end` or a `gold_extra` range.
- Latency is per question: embedding + Qdrant (+ rerank). A cached call counts the time its live call took, not the cache read. Waits for rate limits are not counted.
- Live calls this run: 11 embedding, 11 Jina (140540 tokens), 11 Cloudflare rerank.
- Jina tokens per question (mean, cached calls included): 12,776.
- With 11 questions, one question is about 9.1 points. A gap of one or two questions is noise, not an improvement.

## All covered questions

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | 36% (4/11) | 55% (6/11) | 64% (7/11) | 0.50 | 442 | 1432 |
| sparse | 0% (0/11) | 0% (0/11) | 9% (1/11) | 0.02 | 465 | 1448 |
| hybrid | 36% (4/11) | 55% (6/11) | 64% (7/11) | 0.50 | 475 | 1463 |
| hybrid + rerank | 18% (2/11) | 55% (6/11) | 64% (7/11) | 0.36 | 1499 | 2342 |
| hybrid + Cloudflare rerank | 18% (2/11) | 27% (3/11) | 64% (7/11) | 0.31 | 996 | 2205 |

## By group

Each cell: Hit@5 count / group size · MRR@10.

### By caption language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| hi | 11 | 7/11 · 0.50 | 1/11 · 0.02 | 7/11 · 0.50 | 7/11 · 0.36 | 7/11 · 0.31 |

### By question language

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| banglish | 4 | 2/4 · 0.54 | 1/4 · 0.05 | 2/4 · 0.54 | 2/4 · 0.38 | 3/4 · 0.38 |
| hinglish | 7 | 5/7 · 0.48 | 0/7 · 0.00 | 5/7 · 0.48 | 5/7 · 0.35 | 4/7 · 0.28 |

### By script

| Group | n | dense | sparse | hybrid | hybrid + rerank | hybrid + Cloudflare rerank |
|---|---|---|---|---|---|---|
| Hinglish or Banglish (Roman letters) on Hindi captions | 11 | 7/11 · 0.50 | 1/11 · 0.02 | 7/11 · 0.50 | 7/11 · 0.36 | 7/11 · 0.31 |

## Missed by `hybrid + rerank` at Hit@5

- **h02** (hinglish on hi captions) merge two sorted array ka TC kya hoga  
  Gold: 18:48–19:09. First correct rank: 15. Returned:
  1. 11:45–12:28 क्वेश्चन इसको सेटिस्फाई कर रहा है? हां भाई, कर रहा है। क्या बोला गया है? दो एरे
  2. 19:19–20:02 6 8 सॉर्टेड है। कैसे हुआ सॉर्टेड? क्योंकि हम लोग टू पॉइंटर का यूज करें कंपेयर कर
  3. 29:57–30:42 हैं? कैसे करेंगे? सेम कैसे क्या करेंगे? 0 1 लिख लीजिए। 0 1 2 लिख लीजिए। i को यहा
  4. 29:22–30:07 तो सही है। 0 9 100 कुछ कुछ समझ में आ रहा है? अब आपके पास दो एरे हैं। क्या ये एरे
  5. 21:09–21:51 रेस n बना लीजिए। या तो एक इंट रेस n ऐसा करके बना लीजिए। ये n नहीं है। ये n + m ह
- **h06** (hinglish on hi captions) sliding window me low aur high ka matlab kya h  
  Gold: 26:52–27:20. First correct rank: none in top 20. Returned:
  1. 30:15–30:59 आ जाएगा। यही होता है। अब एक और बार स्लाइड करेंगे तो आपका लो यहां आएगा। लेकिन आपक
  2. 29:40–30:25 है? विंडो को स्लाइड कैसे करते हैं? विंडो को स्लाइड कैसे करते हैं? उसके लिए सबसे
  3. 46:37–47:20 ज़ीरो कर दिए और हाई को कुछ और मतलब जैसे टू या थ्री या कहीं कहीं और रख दिए। क्यों?
  4. 33:09–33:52 विंडो है। स्लाइड कैसे करेंगे? स्लाइड करने के लिए सबसे पहले तो ये क्या है? लो प्ल
  5. 12:46–13:31 क्वेश्चन में ये ये लिखा होगा तो स्लाइडिंग विंडो होता है तो वो तो अच्छी बात है। ल
- **h07** (banglish on hi captions) max sum ta kivabe update kore?  
  Gold: 32:05–32:40. First correct rank: 6. Returned:
  1. 39:03–39:44 यहां पे लिख दीजिए ठीक है ये वाला जो कंडीशन है आप यहां पे लिख दीजिए ठीक है इस वाल
  2. 38:28–39:12 होता रहेगा। अब न्यू विंडो का इनफार्मेशन ये 500 कब काम आएगा? 500 अब काम आएगा। अगल
  3. 37:17–38:01 प्लस 300 हो गया। प्लस a ऑफ़ हाई जो कि हाई टू पे आ चुका होगा। अब ठीक है? अभी आपके
  4. 37:53–38:36 किए? i लेस < n का लूप चलाए। वेरी गुड। जैसे ही आए इस विंडो में इस विंडो का काम कर
  5. 12:10–12:54 हो, s2 हो, s3 हो। इनमें जो भी मैक्सिमम है उसको रिटर्न कर दीजिए। तो अगर इस क्वेश्
- **h11** (banglish on hi captions) window ta kokhon porjonto chhoto korbo?  
  Gold: 1:05:26–1:06:35. First correct rank: none in top 20. Returned:
  1. 23:52–24:34 क्योंकि आपके पास ₹ था आपके पास जो पांच आदमी था आपके पास कोई रेफरेंस ही नहीं है आ
  2. 38:28–39:12 होता रहेगा। अब न्यू विंडो का इनफार्मेशन ये 500 कब काम आएगा? 500 अब काम आएगा। अगल
  3. 19:47–20:32 अब आप लोग अभी क्या बोल रहे हैं कि नए विंडो का सम कैसे निकालेंगे? जैसे पुराने विं
  4. 18:38–19:22 करना है। लूप वूप बाद में लिख लेंगे। आप ह्यूमन की तरह सोचिए। आपको इन दोनों का सम
  5. 6:26–7:09 स्टेप है कि आप फाइंड आउट करिए कि क्या इस क्वेश्चन में फिक्स विंडो का काम है या व
