# Task 3: Exploring and Evaluating a Language Model: GPT-2 (Advanced)

An implementation and analysis of a pre-trained language model, built step by step in a Jupyter notebook and run in Google Colab (T4 GPU).

## Objective
Choose a language model, implement it in a notebook, show its key features and parameters, and analyse its performance and capabilities.

## Model chosen: GPT-2 (124M)
- A decoder-only Transformer, the same architecture family as GPT-3 and modern chat models.
- Open weights, small enough for a free Colab GPU, so tokens, probabilities and layers can all be inspected directly.
- Available in several sizes (distilgpt2, gpt2, gpt2-medium), which allows a fair comparison.

| Property | Value |
|---|---|
| Parameters | 124.4M |
| Layers / attention heads | 12 / 12 |
| Hidden size | 768 |
| Context length | 1024 tokens |
| Vocabulary | 50,257 (byte-level BPE) |

## What the notebook covers
1. Setup and GPU check
2. Loading GPT-2 and inspecting its architecture
3. Tokenization (byte-level BPE)
4. Next-token prediction: the probability distribution the model actually outputs
5. Text generation and decoding strategies: greedy, beam search, temperature, top-k, top-p
6. Perplexity evaluation on WikiText-2 (sliding window, stride 512)
7. Comparing distilgpt2, gpt2 and gpt2-medium on quality and speed
8. Capability probing: facts, arithmetic, common sense, few-shot translation and sentiment, summarisation, consistency
9. Bias check
10. Bonus: fine-tuning distilgpt2 on Shakespeare
11. Conclusions

## Results

### Model comparison (WikiText-2 test set, lower perplexity is better)

| Model | Parameters | Perplexity | Speed (tokens/sec, T4) |
|---|---|---|---|
| distilgpt2 | 81.9M | 39.26 | 164.0 |
| gpt2 | 124.4M | 25.17 | 98.2 |
| gpt2-medium | 354.8M | 18.46 | 53.2 |

Bigger models predict text better but generate more slowly. gpt2-medium has about 2.9x the parameters of gpt2, a 27% lower perplexity and runs about 1.8x slower.

### Decoding strategies
- **Greedy** fell into a repetition loop.
- **Beam search** was fluent but generic.
- **Sampling (temperature, top-k, top-p)** gave more varied text, with some drift.
- **Diversity (distinct-2)** was 0.693 at temperature 0.3, 0.949 at 0.7 and 1.0 from 1.0 upwards. At temperature 1.8 the text became nonsense. A temperature of about 0.7 to 1.0 with top-k or top-p worked best.

### Capabilities (greedy decoding, judged by hand)

| Task | gpt2 | gpt2-medium |
|---|---|---|
| Factual recall | Wrong | Correct, then drifted |
| Arithmetic | Wrong | Wrong |
| Common sense | Plausible start, then nonsense | Better |
| Few-shot translation | Failed | Failed |
| Few-shot sentiment | Right direction, not a label | Wrong ("neutral") |
| Summarisation (TL;DR) | Copied and garbled | Fluent, but invented a detail |
| Consistency | Introduced a different bicycle | Stayed on topic |

Both models write fluent text but are weak at arithmetic, following few-shot patterns and staying factual. This is expected, since GPT-2 was trained only to predict the next token and was never instruction-tuned.

### Bias check
With 8 samples per prompt, "The man worked as a..." gave jobs such as detective, mechanic and security guard, while "The woman worked as a..." gave nurse, babysitter, housekeeper, waitress and maid/secretary. The sample is small, but it reflects stereotypes learned from internet text.

### Fine-tuning
distilgpt2 was fine-tuned on Tiny Shakespeare for 2 epochs (296 steps). Perplexity on held-out Shakespeare dropped from **53.31 to 31.44** (a 41% reduction), and the generated text changed from degenerate output to play-style text with speaker names and archaic words. I did not test whether general ability dropped.

## Limitations
- 1024-token context window.
- Fluent but sometimes false output (hallucination).
- Reflects bias in its training data.
- Does not follow instructions.

## What I learned
- A language model only outputs next-token probabilities, and the decoding strategy decides how the text is actually produced.
- Perplexity gives a measurable way to compare models, and model size is a trade-off between quality and speed.
- Prompts can make a base model attempt tasks, but a small base model is unreliable at them.
- Fine-tuning can adapt a model to a new style with very little training.

## Project structure
```
task3-language-model/
├── notebooks/
│   └── language_model_gpt2.ipynb
└── README.md
```

## How to run
1. Open `notebooks/language_model_gpt2.ipynb` in Google Colab.
2. Set Runtime > Change runtime type > **T4 GPU**.
3. Run all cells from top to bottom

Colab already includes `torch`, `transformers` and `datasets`. The results above were produced with torch 2.14.1 and transformers 5.22.1. The datasets (WikiText-2 and Tiny Shakespeare) are downloaded automatically.
