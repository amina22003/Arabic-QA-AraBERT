from datasets import load_dataset
from transformers import AutoTokenizer

# 1 Charger le dataset brut
raw = load_dataset("Mostafa3zazi/Arabic_SQuAD")

# 2 Split Train / Val / Test
raw = raw["train"].train_test_split(test_size=0.15, seed=42)
temp = raw["test"].train_test_split(test_size=0.5, seed=42)

raw_dataset = {
    "train": raw["train"],
    "validation": temp["train"],
    "test": temp["test"]
}

# 3 Tokenizer
tokenizer = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabert")
MAX_LENGTH = 384

# 4 Preprocessing
def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]

    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        padding="max_length",
        max_length=MAX_LENGTH,
        return_offsets_mapping=True
    )

    offsets = tokenized.pop("offset_mapping")
    start_positions, end_positions = [], []

    for i, offset in enumerate(offsets):
        answer_start = examples["answer_start"][i]
        answer_text = examples["text"][i]
        answer_end = answer_start + len(answer_text)

        sequence_ids = tokenized.sequence_ids(i)
        context_start = sequence_ids.index(1)
        context_end = len(sequence_ids) - 1 - sequence_ids[::-1].index(1)

        start_pos = end_pos = 0
        for idx in range(context_start, context_end):
            if offset[idx][0] <= answer_start < offset[idx][1]:
                start_pos = idx
            if offset[idx][0] < answer_end <= offset[idx][1]:
                end_pos = idx

        start_positions.append(start_pos)
        end_positions.append(end_pos)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized

# 5 Tokenized datasets
tokenized_dataset = {}
for split in ["train", "validation", "test"]:
    tokenized_dataset[split] = raw_dataset[split].map(
        preprocess_function,
        batched=True,
        remove_columns=raw_dataset[split].column_names
    )

# 6 Sauvegardes
raw_dataset["train"].save_to_disk("data/raw/train")
raw_dataset["validation"].save_to_disk("data/raw/validation")
raw_dataset["test"].save_to_disk("data/raw/test")

tokenized_dataset["train"].save_to_disk("data/processed/train")
tokenized_dataset["validation"].save_to_disk("data/processed/validation")
tokenized_dataset["test"].save_to_disk("data/processed/test")

print("Raw and processed datasets saved successfully.")
