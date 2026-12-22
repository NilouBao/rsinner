"""Generate a small random local MoE checkpoint for path validation only."""
import sys
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

torch.manual_seed(42)
cfg = Qwen3MoeConfig(vocab_size=1024, hidden_size=512, intermediate_size=1024,
    moe_intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=128, num_experts=8, num_experts_per_tok=2,
    max_position_embeddings=2048, decoder_sparse_step=1, tie_word_embeddings=False,
    bos_token_id=1, eos_token_id=2, pad_token_id=0)
cfg._attn_implementation = "eager"
model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
model.save_pretrained(sys.argv[1])
print("Random MoE fixture:", sum(p.numel() for p in model.parameters()))
