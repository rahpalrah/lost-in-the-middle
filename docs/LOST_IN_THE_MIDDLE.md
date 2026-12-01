# Checking lost in the middle on your own PDF

"Lost in the middle": a model reading a long prompt uses facts at the start and the end
better than facts in the middle. This guide measures it on any PDF (for example a file of
merged Supreme Court judgments) and checks whether RM3 avoids it.

## What the test does

1. Cuts the PDF into **windows** of consecutive pages, of the sizes you choose (in tokens).
2. Places one answer at a known **depth** of each window: 0% (start), 25%, 50%, 75%, 100% (end).
3. Asks five systems the question:
   * **full context**: the model reads the whole window, the setting where the dip appears;
   * **traditional RAG + model**: the top chunks by similarity (about 6,000 characters) go to
     the model, the usual RAG setup;
   * **traditional RAG (extractive)**: the same retrieval, no model;
   * **RM3 + model**: RM3 selects a few passages from the same window and the model answers;
   * **RM3 (extractive)**: no model, a baseline that cannot be lost in the middle.
4. Prints accuracy for every system, window and depth, with 95% confidence intervals.

**Expected if lost in the middle is present:** full context is lower at 25–75% than at 0% and
100%, and the dip deepens as the window grows. **What RM3 should show:** flat across depths,
because it sends the model about 300–900 tokens, so there is no middle to get lost in.

## Step 1: get the latest code

```bash
git pull
```

## Step 2: give Ollama a context large enough for the windows

The full-context system needs the whole window in the model's context. If it does not fit,
Ollama **silently cuts the prompt**, which looks exactly like a middle dip. The benchmark
detects this (it compares the prompt size the server reports with what was sent), counts
those cases as `cut` and leaves them out of accuracy.

| Window | Model | Notes |
|---|---|---|
| 4,000 tokens | `qwen3:4b-instruct` | fits the default context |
| 16,000 tokens | `qwen3-4b-16k` | your model with a 16k context built in |
| 32,000 tokens | a model built with `num_ctx 32768` | needs more GPU memory, see below |

If the GPU runs out of memory (`cudaMalloc failed`), quit the Ollama tray app and start it
with a smaller key-value cache:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

To make a 32k model from your instruct model:

```bash
printf 'FROM qwen3:4b-instruct\nPARAMETER num_ctx 32768\n' > Modelfile32k
```
```bash
ollama create qwen3-4b-32k -f Modelfile32k
```

## Step 3: planted facts (automatic)

Each case inserts one unique made-up sentence into real judgment text, for example
"The registry fee recorded for matter KT-4471 was Rs. 38,250.", and asks for it.

```bash
python benchmarks/public_eval.py lim-pdf --data "C:/Users/rahul/Downloads/archive_supreme_court_judgments_2025_merged.pdf" --windows 4000 --n 20 --llm ollama --model qwen3:4b-instruct --out lim_pdf_4k.json
```
```bash
python benchmarks/public_eval.py lim-pdf --data "C:/Users/rahul/Downloads/archive_supreme_court_judgments_2025_merged.pdf" --windows 16000 --n 20 --llm ollama --model qwen3-4b-16k --out lim_pdf_16k.json
```

`--n 20` gives 20 cases per depth: 100 questions per system and window. Use `--depths` to
choose other depths (default `0,0.25,0.5,0.75,1`) and `--seed` for a different sample.

A planted fact carries a unique code, so any keyword search finds it: on a 53-page contract
both traditional RAG and RM3 (without a model) found it 10/10 at every depth, in 2,000- and
8,000-token windows. Planted facts therefore test whether *reading the whole window* loses the
middle; they cannot tell traditional RAG and RM3 apart. Real questions (step 4) can.

## Step 4: your own checked questions (stronger evidence)

Planted facts are standard but artificial. Real questions make the result convincing:

1. Draft questions from the PDF:
   ```bash
   python rm3rag.py --llm ollama --model qwen3:4b-instruct draft-qa "C:/Users/rahul/Downloads/archive_supreme_court_judgments_2025_merged.pdf" --n 100 --out sc_qa.json
   ```
2. Open `sc_qa.json`. For each draft read `passage`, check `question` and `expect`, then set
   `"status": "keep"` (correct) or fix it and set `"status": "fixed"`. Leave wrong ones
   `"unchecked"`; they are ignored.
3. Run the test with them. Each window is built so the real answer page sits at each depth:
   ```bash
   python benchmarks/public_eval.py lim-pdf --data "C:/Users/rahul/Downloads/archive_supreme_court_judgments_2025_merged.pdf" --qa sc_qa.json --windows 4000,16000 --n 20 --llm ollama --model qwen3-4b-16k --out lim_pdf_real.json
   ```

## Step 5: read the result

The run ends with a table like this (illustrative layout, not a result):

```
Accuracy by answer depth (truncated cases excluded):
  system @ window                              0%     25%     50%     75%    100%
  full context + ollama:qwen3-4b-16k @ 16000  ../20   ../20   ../20   ../20   ../20
  RM3 + ollama:qwen3-4b-16k @ 16000           ../20   ../20   ../20   ../20   ../20
```

* Compare the middle columns (25–75%) of **full context** with its edges (0%, 100%): a lower
  middle, beyond the confidence intervals in the JSON, is the lost-in-the-middle effect.
* Compare **RM3**'s row across depths: flat means RM3 is not affected by where the answer is.
* Compare **traditional RAG** with **RM3**: both send the model a short prompt, so both should
  be flatter than full context; the difference between them is how often retrieval finds the
  answer at all, and whether the answer survives in the model's reply.
* Any `(k cut)` in a cell means the model's context was too small for that window: raise it
  (step 2) and re-run before drawing conclusions.
* With `--n 20`, differences under about 5 of 20 are within noise; use `--n 50` for a paper.

Send the JSON files (`lim_pdf_*.json`) and they can be added to `docs/RM3.md`.
