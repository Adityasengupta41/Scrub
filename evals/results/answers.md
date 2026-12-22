# Answer evaluation

- Date: 2026-12-23
- Questions: 40 of the 40 golden questions, 30 covered and 10 not.
- Labels: set by a model reading the captions. 10 of 40 have `human_checked: true`, so this is not a human-labelled set.
- LLM: `openai/gpt-oss-120b`. Reranker: `jina-reranker-v3.5`. Embedding: `@cf/baai/bge-m3`. Vector store: qdrant local.
- The answer cache is off. Retrieval was tuned on these same covered questions.
- Timestamp accuracy: the moment starts inside a gold range or within 15 s of one. A wrong refusal counts as a miss.
- Language match covers every summary the LLM wrote. Script and word lists decide it, so it can misjudge a short Roman-letter summary, and it does not judge how natural the language is.
- Latency is the full pipeline without waits for rate limits. A saved reply counts the time its live call took.
- Groq tokens for all replies used: 76,499. New Groq calls this run: 0; the rest were saved replies.

| Metric | Result |
|---|---|
| Timestamp accuracy | 77% (23/30) |
| Correct refusals | 90% (9/10) |
| Wrong refusals | 3% (1/30) |
| Language match, all | 100% (30/30) |
| Language match, en | 100% (8/8) |
| Language match, hi | 100% (5/5) |
| Language match, bn | 100% (4/4) |
| Language match, hinglish | 100% (9/9) |
| Language match, banglish | 100% (4/4) |
| Summaries that mention a line number | 0% (0/30) |
| No usable reply | 0% (0/40) |
| p50 latency | 2165 ms |
| p95 latency | 3430 ms |

## Where the moment starts

**Decision, 2026-12-23: the app uses (c).** All three rules tied on accuracy within 15 s, and a tie goes to (c). So these numbers do not show that (c) is better. It was also chosen on the same 30 questions it is scored on.

| Start rule | Within 15 s | Range overlaps gold |
|---|---|---|
| (a) first cited line of the group | 77% (23/30) | 73% (22/30) |
| (b) main line | 77% (23/30) | 73% (22/30) |
| (c) main line minus 5 s, not before the group | 77% (23/30) | 73% (22/30) |

Questions where the rules give different starts:

| Question | Gold | (a) | (b) | (c) |
|---|---|---|---|---|
| q06 | 33:03–34:14 | 33:05 right | 33:08 right | 33:05 right |
| q10 | 45:40–47:08 | 44:52 wrong | 45:14 wrong | 45:09 wrong |
| q16 | 6:37–7:18 | 7:07 right | 7:11 right | 7:07 right |
| q28 | 57:31–58:34 | 57:40 right | 57:42 right | 57:40 right |

## Reranker "too low" score

**Decision, 2026-12-23: the app does not use this score.** The LLM already refuses all three uncovered questions it would refuse (q31, q32, q36), so it would only save three LLM calls. It does not catch q40, the one uncovered question that was answered: q40 scores higher than the covered question q20, so any score that refuses q40 also refuses q20. The margin is thin, and q20 alone sets it, so a new covered question could easily be refused.

A question whose best chunk scores under the threshold can be refused without the LLM.

**This threshold was tuned on the same questions it is scored on, so the numbers here are the best case. New questions will do worse.**

- Lowest best score of a covered question: 0.0334
- Suggested threshold: **0.0247**, halfway between that and the highest refused question
- Uncovered questions it refuses: 30% (3/10); covered questions it refuses: 0

| Question | Kind | Best score | Pipeline |
|---|---|---|---|
| q31 | **uncovered** | -0.0450 | refused |
| q32 | **uncovered** | 0.0053 | refused |
| q36 | **uncovered** | 0.0160 | refused |
| q20 | covered | 0.0334 | answered |
| q33 | **uncovered** | 0.0466 | refused |
| q40 | **uncovered** | 0.0764 | answered |
| q18 | covered | 0.0794 | answered |
| q37 | **uncovered** | 0.0851 | refused |
| q34 | **uncovered** | 0.0975 | refused |
| q38 | **uncovered** | 0.1149 | refused |
| q13 | covered | 0.1207 | answered |
| q26 | covered | 0.1223 | answered |
| q35 | **uncovered** | 0.1253 | refused |
| q04 | covered | 0.1278 | answered |
| q22 | covered | 0.1285 | answered |
| q21 | covered | 0.1473 | answered |
| q29 | covered | 0.1635 | answered |
| q27 | covered | 0.1642 | answered |
| q16 | covered | 0.2646 | answered |
| q06 | covered | 0.2706 | answered |
| q19 | covered | 0.2909 | answered |
| q39 | **uncovered** | 0.2931 | refused |
| q09 | covered | 0.3011 | answered |
| q30 | covered | 0.3143 | refused |
| q23 | covered | 0.3190 | answered |
| q02 | covered | 0.3384 | answered |
| q07 | covered | 0.3460 | answered |
| q08 | covered | 0.3494 | answered |
| q03 | covered | 0.3658 | answered |
| q24 | covered | 0.3733 | answered |
| q28 | covered | 0.3777 | answered |
| q10 | covered | 0.3805 | answered |
| q14 | covered | 0.4156 | answered |
| q01 | covered | 0.4187 | answered |
| q05 | covered | 0.4314 | answered |
| q11 | covered | 0.4346 | answered |
| q17 | covered | 0.4418 | answered |
| q25 | covered | 0.4618 | answered |
| q15 | covered | 0.5025 | answered |
| q12 | covered | 0.5378 | answered |

## Failures

- **q03** (bn on en captions): wrong time  
  Question: টাপল আর লিস্টের মধ্যে পার্থক্য কী?  
  Gold: 28:26–29:00. Best score: 0.3658.  
  Got: 28:07  
  Summary: টাপল এবং লিস্ট উভয়ই উপাদানগুলোর সংগ্রহ, তবে লিস্টে স্কোয়ার ব্র্যাকেট ব্যবহার করা হয় এবং টাপলে প্যারেনথেসিস ব্যবহার করা হয়। টাপল অপরিবর্তনীয় (immutable), তাই একবার তৈরি হলে তার মান পরিবর্তন করা যায় না, যেখানে লিস্ট পরিবর্তনযোগ্য (mutable)।
- **q10** (hinglish on en captions): wrong time  
  Question: Pydantic class aur normal Python class mein kya fark hai?  
  Gold: 45:40–47:08. Best score: 0.3805.  
  Got: 45:09–46:58  
  Summary: Normal Python class ek blueprint hota hai jisme aap methods aur attributes define karte hain aur objects usse banate hain. Pydantic class ko aap BaseModel se inherit karte hain aur sirf type-hinted fields define karte hain, jisme automatic type validation hoti hai aur methods nahi hote. Isliye Pydantic class type enforcement ke liye useful hai, jabki normal class zyada flexible hoti hai.
- **q12** (hinglish on en captions): wrong time  
  Question: .env file se API key ko code mein kaise load karte hain?  
  Gold: 50:38–51:24. Best score: 0.5378.  
  Got: 49:43  
  Summary: Sabse pehle aap apne project folder mein .env file banate hain. Is file mein aap "Google API key=YOUR_KEY" likhte hain. Phir aap .env module install karte hain aur uska method call karte hain. Ye method .env file se key ko environment variable mein load karta hai, jise aapka code use kar sakta hai.
- **q13** (hi on en captions): wrong time  
  Question: फाइल खोलते समय with का इस्तेमाल क्यों करते हैं?  
  Gold: 1:15:57–1:16:40. Best score: 0.1207.  
  Got: 1:15:20  
  Summary: फ़ाइल खोलते समय `with` का उपयोग करने से एक context manager सक्रिय हो जाता है, जो फ़ाइल हैंडल को स्वचालित रूप से बंद कर देता है। इस प्रकार हमें `f.close()` को मैन्युअल रूप से लिखने की ज़रूरत नहीं पड़ती और फ़ाइल को बंद करना भूलने से बचा जा सकता है।
- **q18** (banglish on hi captions): wrong time  
  Question: duto sorted array kivabe merge kore?  
  Gold: 14:19–15:05, 19:22–19:46. Best score: 0.0794.  
  Got: 18:47  
  Summary: Duto sorted array merge korar jonno duita pointer use kore compare kora hoy. Prothome i and j pointer duita array er start e set kora hoy, tarpor choto element ta result array te add kore sei pointer ke increment kora hoy. Eibhabe shob element merge hoye ekta sorted array paoa jay, ebong time complexity O(n+m).
- **q26** (banglish on hi captions): wrong time  
  Question: window slide korar por notun sum kivabe ber kore?  
  Gold: 24:09–25:06, 25:19–25:45, 34:56–35:52. Best score: 0.1223.  
  Got: 33:46–34:10  
  Summary: Jokhon window slide kore, ager window er sum ke use kore notun sum ber kora jay. Pichoner element ta sum theke minus kora hoy, ar notun element ta sum e add kora hoy, eivabe protiti slide e sum update hoy.
- **q30** (hinglish on hi captions): wrong refusal  
  Question: window ki length high minus low plus one kyun hoti hai?  
  Gold: 1:03:29–1:03:58. Best score: 0.3143.  
- **q40** (hi on hi captions): answered an uncovered question  
  Question: कडाने एल्गोरिदम कैसे काम करता है?  
  Gold: not covered. Best score: 0.0764.  
  Got: 11:49–12:17  
  Summary: कडाने एल्गोरिदम एरे को लगातार छोटे‑छोटे सब‑एरे में विभाजित करता है और प्रत्येक सब‑एरे का योग (जैसे s1, s2, s3) निकालता है। इन सभी योगों में से अधिकतम मान को लौटाता है, जिससे अधिकतम सब‑एरे का योग प्राप्त होता है। यह प्रक्रिया स्लाइडिंग विंडो की तरह आगे बढ़ती है, जहाँ हाई पॉइंटर एरे के बाहर निकलते ही विंडो समाप्त हो जाती है।
