import os
import re
import glob  # 搜尋存檔用
import time  # 計時用
import numpy as np
from datasets import load_dataset
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from tokenizers import Tokenizer

# ================= 1. 訓練與模型參數設定 =================
VOCAB_SIZE = 4096
BLOCK_SIZE = 256
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6

BATCH_SIZE = 32 #
LEARNING_RATE = 1e-4
MAX_ITERS = 300000
SAVE_INTERVAL = 30000  # 每 30,000 步存檔一次
LOG_INTERVAL = 500     # 每 500 步印一次 log

TOKENIZER_PATH = "tyStory_tokenizer/tyStory_tokenizer.json"
PARQUET_PATH = "data/dataset.parquet"
SAVE_DIR = "tyStory_model"

# ================= 2. 準備數據與 Tokenizer =================
os.makedirs(SAVE_DIR, exist_ok=True)
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)


def prepare_data():
    # 將整份數據轉成 token IDs 陣列存低，之後訓練唔使次次重新 encode
    bin_path = os.path.join(SAVE_DIR, "train_tokens.npy")
    if os.path.exists(bin_path):
        print("=== 發現已快取嘅 train_tokens.npy，直接載入繼續訓練 ===")
        return np.load(bin_path)

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"搵唔到數據檔：{PARQUET_PATH}")

    print(f"正在讀取 {PARQUET_PATH}，預計需時 1~2 分鐘...")
    ds = load_dataset("parquet", data_files=PARQUET_PATH, split="train")

    token_list = []
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    if eot_id is None:
        raise ValueError("Tokenizer 搵唔到 <|endoftext|> token，請檢查 tokenizer 設定。")

    for i, line in enumerate(ds):
        ids = tokenizer.encode(line["text"]).ids
        token_list.extend(ids)
        token_list.append(eot_id)
        if (i + 1) % 30000 == 0:
            print(f"已完成 {i + 1:,} 條數據編碼...")

    arr = np.array(token_list, dtype=np.uint16)
    np.save(bin_path, arr)
    print(f"數據預處理完成！共 {len(arr):,} 個 tokens")
    return arr


data = prepare_data()


def get_batch():
    # 隨機抽 BATCH_SIZE 個起點，x 係輸入序列，y 係向右移一位嘅目標序列（下一個 token）
    ix = np.random.randint(0, len(data) - BLOCK_SIZE - 1, size=(BATCH_SIZE,))
    x = np.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = np.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32))


# ================= 3. 模型架構（Decoder-Only Transformer） =================
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 一次過投影出 Q, K, V（3 * N_EMBD）
        self.c_attn = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.c_proj = nn.Linear(N_EMBD, N_EMBD)
        self.n_head = N_HEAD
        self.head_dim = N_EMBD // N_HEAD
        assert N_EMBD % N_HEAD == 0, "N_EMBD 必須可以被 N_HEAD 整除"

    def __call__(self, x):
        B, T, C = x.shape

        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        # 拆成多個 Head 並調換維度成 (B, n_head, T, head_dim)
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # 因果遮罩（Causal Mask），防止偷睇未來 token
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        # 合併返做 (B, T, C)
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

    def generate(self, idx, max_new_tokens=100, temperature=0.8):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits = self(idx_cond)[:, -1, :] / temperature
            next_id = mx.random.categorical(logits)
            idx = mx.concatenate([idx, next_id[:, None]], axis=1)
        return idx


# ================= 4. 啟動 M4 GPU 訓練（含自動斷點續練） =================
model = TinyGPT()
optimizer = optim.AdamW(learning_rate=LEARNING_RATE)

start_step = 1
saved_files = glob.glob(os.path.join(SAVE_DIR, "tiny_gpt_step_*.safetensors"))
if saved_files:
    latest_file = max(
        saved_files, key=lambda x: int(re.search(r"step_(\d+)", x).group(1))
    )
    start_step = int(re.search(r"step_(\d+)", latest_file).group(1)) + 1
    model.load_weights(latest_file)
    print(f"🔄 發現舊存檔 {latest_file}！將從 Step {start_step:,} 繼續訓練...")

mx.eval(model.parameters())
num_params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
print(f"🧠 模型建立成功！總參數量: {num_params / 1e6:.2f}M")


def loss_fn(model, x, y):
    logits = model(x)
    return nn.losses.cross_entropy(logits, y, reduction="mean")


loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

print("🔥 開始喺 M4 GPU 上訓練...")
start_time = time.time()

for step in range(start_step, MAX_ITERS + 1):
    xb, yb = get_batch()
    loss, grads = loss_and_grad_fn(model, xb, yb)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)

    if step % LOG_INTERVAL == 0:
        dt = time.time() - start_time
        print(f"Step {step:7,d}/{MAX_ITERS:,} | Loss: {loss.item():.4f} | 耗時: {dt:.1f}s")

    if step % SAVE_INTERVAL == 0:
        ckpt_path = os.path.join(SAVE_DIR, f"tiny_gpt_step_{step}.safetensors")
        model.save_weights(ckpt_path)
        print(f"\n💾 [里程碑存檔] 已成功儲存進度至: {ckpt_path}")

        prompt_ids = mx.array([tokenizer.encode("Once upon a time, a little").ids])
        out_ids = model.generate(prompt_ids, max_new_tokens=80)[0].tolist()
        print("📖 [即時故事生成測試]:")
        print(tokenizer.decode(out_ids))
        print("-" * 60)

print("🎉 全部訓練完成！")