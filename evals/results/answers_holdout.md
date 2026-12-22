# Answer evaluation

- Date: 2026-12-23
- Questions: 13 of the 13 questions in `holdout.jsonl`, 11 covered and 2 not.
- Labels: set by a model reading the captions. 0 of 13 have `human_checked: true`, so this is not a human-labelled set.
- LLM: `openai/gpt-oss-120b`. Reranker: `jina-reranker-v3.5`. Embedding: `@cf/baai/bge-m3`. Vector store: qdrant local.
- The answer cache is off. The start rule was chosen on the golden questions, not on these.
- Timestamp accuracy: the moment starts inside a gold range or within 15 s of one. A wrong refusal counts as a miss.
- Language match covers every summary the LLM wrote. Script and word lists decide it, so it can misjudge a short Roman-letter summary, and it does not judge how natural the language is.
- Latency is the full pipeline without waits for rate limits. A saved reply counts the time its live call took.
- Groq tokens for all replies used: 28,137. New Groq calls this run: 0; the rest were saved replies.

## Label corrected after the run

**The label of h03 was changed on 2026-12-23, after the answers had been seen.** Rule (d) started at
47:01, which the first label counted as wrong. The project owner watched it: the Python code
walkthrough there explains the negative/positive split again, so it also answers the question. The
range 46:59–47:14 was added as `gold_extra`. The same 13 saved replies were then scored again, with no
new calls. The first scoring made 13 Groq calls.

| Start rule, within 15 s | First label | Corrected label |
|---|---|---|
| (c) main line, the old rule | 55% (6/11) | 55% (6/11) |
| (d) Jina, the app's rule | 45% (5/11) | 55% (6/11) |

- The change helps only (d), and h03 was reviewed because the two rules disagreed on it. The other
  labels were not reviewed the same way, so this is no longer a fully blind result.
- With either label, (d) is not better than (c) here. Its gain on the golden questions did not repeat.
- The app keeps (d).
- All numbers below use the corrected label.

## Results

| Metric | Result |
|---|---|
| Timestamp accuracy | 55% (6/11) |
| Correct refusals | 100% (2/2) |
| Wrong refusals | 9% (1/11) |
| Language match, all | 100% (10/10) |
| Language match, en | n/a |
| Language match, hi | n/a |
| Language match, bn | n/a |
| Language match, hinglish | 100% (6/6) |
| Language match, banglish | 100% (4/4) |
| Summaries that mention a line number | 0% (0/10) |
| No usable reply | 0% (0/13) |
| p50 latency | 2797 ms |
| p95 latency | 3542 ms |

## Where the moment starts

**Decision, 2026-12-23: the app uses (d).** It falls back to (c) when Jina fails or only one line is cited.

| Start rule | Within 15 s | Range overlaps gold |
|---|---|---|
| (a) first cited line of the group | 55% (6/11) | 55% (6/11) |
| (b) main line | 55% (6/11) | 55% (6/11) |
| (c) main line minus 5 s, not before the group | 55% (6/11) | 55% (6/11) |
| (d) cited lines Jina ranks best, minus 5 s (what the app did) | 55% (6/11) | 55% (6/11) |

Questions where the rules give different starts:

| Question | Gold | (a) | (b) | (c) | (d) |
|---|---|---|---|---|---|
| h01 | 17:16–17:31 | 17:18 right | 17:18 right | 17:18 right | 17:15 right |
| h03 | 40:20–40:33, 46:59–47:14 | 40:19 right | 40:19 right | 40:19 right | 47:01 right |
| h04 | 41:18–41:29 | 41:22 right | 41:22 right | 41:22 right | 41:21 right |
| h05 | 39:39–39:46 | 7:07 wrong | 7:07 wrong | 7:07 wrong | 7:06 wrong |
| h06 | 26:52–27:20 | 29:48 wrong | 29:48 wrong | 29:48 wrong | 30:01 wrong |
| h07 | 32:05–32:40 | 38:32 wrong | 38:32 wrong | 38:32 wrong | 38:29 wrong |
| h08 | 40:04–41:13 | 40:04 right | 40:06 right | 40:04 right | 40:06 right |
| h10 | 57:10–57:26 | 57:09 right | 57:19 right | 57:14 right | 57:19 right |
| h11 | 1:05:26–1:06:35 | 18:52 wrong | 18:52 wrong | 18:52 wrong | 18:51 wrong |

## Failures

- **h02** (hinglish on hi captions): wrong refusal  
  Question: merge two sorted array ka TC kya hoga  
  Gold: 18:48–19:09. Best score: 0.1178.  
- **h05** (banglish on hi captions): wrong time  
  Question: puro solution er time complexity koto hoy?  
  Gold: 39:39–39:46. Best score: 0.1229.  
  Got: 7:06  
  Summary: Solution er total time complexity holo n log n, karon ekta task e n time lagche (square) ar onno task e n log n (sorting), ar duita independent task er max holo n log n.
- **h06** (hinglish on hi captions): wrong time  
  Question: sliding window me low aur high ka matlab kya h  
  Gold: 26:52–27:20. Best score: 0.1024.  
  Got: 30:01–30:08  
  Summary: Sliding window me low aur high indices ko represent karte hain. Low window ke start index ko point karta hai aur high window ke end index ko point karta hai. Window slide karne par dono low aur high ko increment karna padta hai taki window aage ki subarray ko cover kare.
- **h07** (banglish on hi captions): wrong time  
  Question: max sum ta kivabe update kore?  
  Gold: 32:05–32:40. Best score: 0.1514.  
  Got: 38:29–38:42  
  Summary: Jokhon notun window chole, ager window er sum (500) update hoye 500 theke 700 hoy. Ekhane max sum ta notun window er sum er sathe compare kore, jodi boro hoy tahole max sum ke oi notun sum e update kora hoy.
- **h11** (banglish on hi captions): wrong time  
  Question: window ta kokhon porjonto chhoto korbo?  
  Gold: 1:05:26–1:06:35. Best score: -0.0164.  
  Got: 18:51  
  Summary: Jokhon notun element ashe, ager window theke oldest element ta ber kore dewa hoy. Tai 100 remove kore 200 ar 300 diye notun window banano hoy, ebong ei bhabe window chhoto kora hoy.
