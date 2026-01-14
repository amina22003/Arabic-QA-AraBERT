# Arabic Question Answering using AraBERT

This project fine-tunes AraBERT on Arabic SQuAD to build a Question Answering system.

## Trained Model
The trained model is available on Hugging Face:

https://huggingface.co/ouabdelkrimmina/Arabic-QA-AraBERT

## Load the model

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

model = AutoModelForQuestionAnswering.from_pretrained(
    "ouabdelkrimmina/Arabic-QA-AraBERT"
)
tokenizer = AutoTokenizer.from_pretrained(
    "ouabdelkrimmina/Arabic-QA-AraBERT"
)
