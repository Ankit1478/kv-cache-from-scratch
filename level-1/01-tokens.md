# Step 1: What is a token, and what does a model do?

## What is a token?

A **token** is a small piece of text. It can be a whole word, part of a word, or a space plus a word.

The model cannot read letters. So every token gets a number, called its **id**. The list of all tokens and their ids is called the **vocabulary**.

```text
"I love cats"
→ split into tokens: ["I", " love", " cats"]
→ turned into ids:   [40, 3021, 19987]
```

The id numbers here are only an example. Each model has its own vocabulary, so the ids are different in every model.

## What does a model do?

A language model does **one job**: it looks at the tokens so far and **guesses the next token**.

```text
input:  "I love"
output: " cats"   (the most likely next token)
```

## How it writes a whole answer: the repeat loop

To write more than one token, the model repeats the same job again and again. Each new token is added to the input, and the model guesses the next one.

```text
step 1: "I love"               → " cats"
step 2: "I love cats"          → " and"
step 3: "I love cats and"      → " dogs"
step 4: "I love cats and dogs" → "."  (stop)
```

This one-token-at-a-time loop is called **decoding**.

## Prefill and decode

A request has two parts.

- **Prefill:** the model reads your whole prompt (all its tokens) in one go. This happens once, at the start.
- **Decode:** the model makes new tokens, one per step, using the repeat loop above.

```text
prompt "I love" → PREFILL (read "I", " love" together)
                → DECODE " cats" → " and" → " dogs" → "."
```

**In short:** text is cut into tokens with number ids, and the model's only job is to guess the next token, again and again.

---

[Home](../README.md) | [Next: Inside one layer →](02-inside-one-layer.md)
