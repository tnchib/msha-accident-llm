"""Build tiny random GPT-2 and Qwen2 models + a local BPE tokenizer so the training code can be
smoke-tested offline. Real runs use the pretrained 'gpt2' and 'Qwen/Qwen2.5-0.5B' from Hugging Face."""
import sys
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

data, out = Path(sys.argv[1]), Path(sys.argv[2])
texts = pd.read_csv(data / "train.csv").text.tolist()
bpe = Tokenizer(models.BPE())
bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
bpe.decoder = decoders.ByteLevel()
bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=500, special_tokens=["<|endoftext|>"],
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|endoftext|>")

for name, model in [
    ("tiny-gpt2", GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=2, n_head=2, n_positions=256))),
    ("tiny-qwen2", Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                                 max_position_embeddings=256))),
]:
    model.config.eos_token_id = tok.eos_token_id
    model.save_pretrained(out / name); tok.save_pretrained(out / name)
    print("saved", out / name)
