import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer

# ================= 1. 必須同訓練時一模一樣嘅設定 =================
VOCAB_SIZE = 4096
BLOCK_SIZE = 256
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6

TOKENIZER_PATH = "tyStory_tokenizer/tyStory_tokenizer.json"
# 改成你最新或想測試嗰個 .safetensors 路徑
WEIGHTS_PATH = "tyStory_model/tiny_gpt_step_300000.safetensors" 

# ================= 2. 複製返模型架構 =================
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.c_proj = nn.Linear(N_EMBD, N_EMBD)
        self.n_head = N_HEAD
        self.head_dim = N_EMBD // N_HEAD

    def __call__(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.c_proj(y)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.ln_2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
        )

    def __call__(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.wpe = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = [Block() for _ in range(N_LAYER)]
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE, bias=False)

    def __call__(self, idx):
        B, T = idx.shape
        pos = mx.arange(0, T)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def generate(self, idx, max_new_tokens=150, temperature=0.8):
        eot_id = tokenizer.token_to_id("<|endoftext|>")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits = self(idx_cond)[:, -1, :] / temperature
            next_id = mx.random.categorical(logits)
            
            # 如果模型生成咗結束符號，就提早停，唔使寫落去
            if eot_id is not None and next_id.item() == eot_id:
                break
                
            idx = mx.concatenate([idx, next_id[:, None]], axis=1)
        return idx

# ================= 3. 載入 Tokenizer 同 權重 =================
print("⏳ 正在載入模型與權重...")
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
model = TinyGPT()
model.load_weights(WEIGHTS_PATH)
mx.eval(model.parameters()) # 確保權重真正載入去 M4 記憶體
print("✅ 載入完成！輸入 'quit' 離開。\n")

# ================= 4. 互動測試 Loop =================
while True:
    query = input("📝 輸入故事開頭 (Query): ")
    if query.strip().lower() == "quit":
        break
    if not query.strip():
        continue

    # 1. 將你打嘅字 encode 成 token IDs，並包多一層中括號變成 Batch=1 嘅 2D 陣列
    input_ids = mx.array([tokenizer.encode(query).ids])
    
    # 2. 丟入模型生成
    output_ids = model.generate(input_ids, max_new_tokens=150, temperature=0.8)
    
    # 3. 轉返做 Python list 再 decode 成英文/中文
    result_text = tokenizer.decode(output_ids[0].tolist())
    
    print("\n🤖 生成結果:")
    print(result_text)
    print("-" * 50)