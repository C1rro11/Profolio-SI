import os 
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

# tokenizer setting, unknown token, bytelevel and prefix, decoder
tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

# training params
trainer = trainers.BpeTrainer(
    vocab_size=4096,
    special_tokens=["<|endoftext|>", "<|unk|>", "<|pad|>"],
    show_progress=True
)

#Training set
def get_training_corpus():  #parquet which is compressed, so we just need to get the text row.
    ds = load_dataset("parquet", data_files="data/dataset.parquet", split="train")
    for i, line in enumerate(ds):
        if i > 500000:
            break
        yield line["text"]

tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)

os.makedirs("tyStory_tokenizer", exist_ok=True)
tokenizer.save("tyStory_tokenizer/tyStory_tokenizer.json")
print("====✅ Tokenizer Finished training====")

encoded = tokenizer.encode("Once upon a time")
print("results ID: ", encoded.ids)
print("results: ", encoded.tokens)
