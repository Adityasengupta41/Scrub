# ytrag

Paste a YouTube tutorial link, ask a question in English, Hindi, Bengali, Hinglish or Banglish, and
get a short answer with the moment in the video that it comes from.

## Known limits

- **New videos:** YouTube blocks most cloud servers, so the live site gets the captions of new videos
  from [Supadata](https://supadata.ai): 100 new videos a month on Supadata's free plan; after that, new
  videos need a pasted transcript until the next month. Videos that are already added keep working.
- **Dubbed videos:** when YouTube blocks the server before it lists the caption languages, Supadata
  picks one. For a dubbed video that can be a dub: the English one of a Hindi tutorial, for example.
  Questions still work in every language, but the lines shown under an answer are then the dub's.
- **Videos without captions** are not supported.
