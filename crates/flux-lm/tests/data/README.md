# Test data

- `splits.json`: how GPT-2's word pattern cuts some tricky strings, produced with JavaScript's regular expressions.
- `tiny-gpt2/`: a GPT-2 with 2 layers and random weights, stored exactly as Hugging Face stores GPT-2, and the scores it should give. Made by `make_tiny_gpt2.py`, which runs GPT-2 in plain numpy, sharing no code with Flux.
