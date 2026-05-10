# License

## Code
MIT License — see below.

## Data
This repository ships **no data**. All data sources are fetched at runtime
from third-party providers under their own terms. The pipeline does not
redistribute any third-party content.

| Source | License |
|---|---|
| GDELT 2.0 DOC API | Open data — see https://www.gdeltproject.org/about.html#termsofuse |
| Kenneth R. French Data Library | Free for academic and commercial use; see Tuck terms |
| FRED (Federal Reserve Economic Data) | Public domain |
| yfinance (Yahoo Finance) | Yahoo's TOS apply |
| FinBERT-tone (HuggingFace) | Apache 2.0 (per model card) |

Users are responsible for complying with each upstream provider's terms.

## Synthetic data — not in repo
This pipeline contains **no synthetic, fabricated, or placebo data**. An
earlier development iteration briefly used a deterministic synthetic news
corpus for code wiring validation; it was deleted before any results were
produced. See [`docs/CHANGELOG.md`](docs/CHANGELOG.md) §"Synthetic Data — Used
Briefly, Then Removed" for the audit trail.

---

## MIT License

Copyright (c) 2026 TJ / Dataism Laboratory for Quantitative Finance

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
