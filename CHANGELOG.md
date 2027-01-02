# Changelog

## 2.0.0

### Added

* Keyword search with SQLite FTS5 and BM25, joined with the vector search by reciprocal rank fusion.
* A reranker that reads the question with the best 20 passages, and a minimum score to answer.
* Each statement carries a quote, and code checks that the quote is in the passage.
* `/search`, which returns passages without calling the model.
* An evaluation of the search with 100 questions, and another one of the answers.
* Titles of the guidelines, read from their covers and headers.
* Limits of length and of questions per minute, and one log line per question with its cost.
* Tests that need no index, and continuous integration on Linux and Windows.

### Changed

* The API is in English: `/ask` with `question` instead of `/preguntar` with `texto`.
* The default model is `claude-haiku-5-5`, and its name comes from `ANTHROPIC_MODEL`.
* The local models run with ONNX Runtime. PyTorch and sentence-transformers are not needed, and the vectors are the same.
* Dependencies are locked with uv.

### Fixed

* The server could delete the index when the database was locked or could not be read.
* Passages that began in the middle of a sentence could lose a negation.
* Internal errors were sent to the browser.
* Any website could call the API.
* The reply was read from the first block, which fails with models that think first.

## 1.0.0

* First public version.
