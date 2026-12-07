"""
ian_gpt3.py - GPT training that can run for hours or days on a laptop.

  1. python3 prepare_data.py --input input.txt --out data_hume       (make tokens.bin first)
  2. python3 ian_gpt3.py --data data_hume --out out_hume             (train; Ctrl+C is safe)
  3. rerun the same command to RESUME from the last checkpoint
  4. python3 ian_gpt3.py --data data_hume --out out_hume --sample --prompt "The mind"

Quick speed test before a long run:
  python3 ian_gpt3.py --data data_hume --out out_test --max_iters 50 --eval_interval 25 --fresh

Keep the Mac awake on long runs:
  caffeinate -i python3 ian_gpt3.py --data data_hume --out out_hume
"""
import os, sys, time, math, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

script_dir = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ settings
# Every one of these can be overridden on the command line, e.g.  --n_layer 8
cfg = dict(
  batch_size=32,
  block_size=256,        # context length in tokens
  max_iters=20000,       # total training steps (the LR schedule is stretched over this)
  eval_interval=500,
  eval_iters=50,
  log_interval=50,
  learning_rate=1e-3,
  min_lr=1e-4,           # learning rate decays from learning_rate down to this
  warmup_iters=200,
  weight_decay=0.1,
  grad_clip=1.0,
  n_embd=384,            # must be divisible by n_head
  n_head=6,
  n_layer=6,
  dropout=0.1,           # use ~0.2 for tiny datasets like one book, ~0.0 for huge ones
  ckpt_minutes=10,       # save a resumable checkpoint this often
)
ap = argparse.ArgumentParser()
for k, v in cfg.items():
  ap.add_argument('--' + k, type=type(v), default=v)
ap.add_argument('--data', default=os.path.join(script_dir, 'data'), help='folder made by prepare_data.py')
ap.add_argument('--out', default=os.path.join(script_dir, 'out'), help='where checkpoints go')
ap.add_argument('--fresh', action='store_true', help='ignore any checkpoint and start over')
ap.add_argument('--sample', action='store_true', help='generate text from the checkpoint and exit')
ap.add_argument('--prompt', default='')
ap.add_argument('--tokens', type=int, default=300)
ap.add_argument('--temperature', type=float, default=0.8)
ap.add_argument('--top_k', type=int, default=50)
args = ap.parse_args()
cfg.update({k: getattr(args, k) for k in cfg})
globals().update(cfg)            # so the model code below can just say n_embd, n_head, ...

device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = os.path.expanduser(args.data)
out_dir = os.path.expanduser(args.out)
os.makedirs(out_dir, exist_ok=True)
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
best_path = os.path.join(out_dir, 'best.pt')
ARCH_KEYS = ['n_embd', 'n_head', 'n_layer', 'block_size']

ckpt = None
if os.path.exists(ckpt_path) and (args.sample or not args.fresh):
  ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
  if args.sample:                                    # sampling must use the saved architecture
    cfg.update(ckpt['config'])
    globals().update(cfg)

with open(os.path.join(data_dir, 'meta.json')) as f:
  meta = json.load(f)
vocab_size = meta['vocab_size']

torch.manual_seed(1000)
np.random.seed(1000)


# ------------------------------------------------------------------ data (streamed from disk)
def load_data():
  tokens = np.memmap(os.path.join(data_dir, 'tokens.bin'), dtype=np.uint16, mode='r')
  split = int((1 - meta['val_frac']) * len(tokens))
  tr, va = tokens[:split], tokens[split:]
  if len(va) < block_size + 2 or len(tr) < block_size + 2:
    sys.exit('Not enough tokens for this block_size. Use more text or a smaller --block_size.')
  return tr, va

def get_batch(split):
  d = train_data if split == 'train' else val_data
  ix = np.random.randint(0, len(d) - block_size - 1, size=batch_size)
  x = torch.from_numpy(np.stack([d[i:i + block_size] for i in ix]).astype(np.int64))
  y = torch.from_numpy(np.stack([d[i + 1:i + 1 + block_size] for i in ix]).astype(np.int64))
  return x.to(device), y.to(device)


# ------------------------------------------------------------------ model
class CausalSelfAttention(nn.Module):
  """All heads at once. The causal mask (decoder behaviour) is is_causal=True."""
  def __init__(self):
    super().__init__()
    assert n_embd % n_head == 0, 'n_embd must be divisible by n_head'
    self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
    self.proj = nn.Linear(n_embd, n_embd)
    self.resid_dropout = nn.Dropout(dropout)

  def forward(self, x):
    B, T, C = x.shape
    q, k, v = self.qkv(x).split(n_embd, dim=2)
    q = q.view(B, T, n_head, C // n_head).transpose(1, 2)   # (B, heads, T, head_size)
    k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
    v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout if self.training else 0.0, is_causal=True)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return self.resid_dropout(self.proj(y))

class FeedForward(nn.Module):
  def __init__(self):
    super().__init__()
    self.fc = nn.Linear(n_embd, 4 * n_embd)
    self.proj = nn.Linear(4 * n_embd, n_embd)
    self.drop = nn.Dropout(dropout)

  def forward(self, x):
    return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
  def __init__(self):
    super().__init__()
    self.ln1 = nn.LayerNorm(n_embd)
    self.sa = CausalSelfAttention()
    self.ln2 = nn.LayerNorm(n_embd)
    self.ffwd = FeedForward()

  def forward(self, x):
    x = x + self.sa(self.ln1(x))
    x = x + self.ffwd(self.ln2(x))
    return x

class GPT(nn.Module):
  def __init__(self):
    super().__init__()
    self.tok_emb = nn.Embedding(vocab_size, n_embd)
    self.pos_emb = nn.Embedding(block_size, n_embd)
    self.drop = nn.Dropout(dropout)
    self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
    self.ln_f = nn.LayerNorm(n_embd)
    self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
    self.lm_head.weight = self.tok_emb.weight          # weight tying: saves vocab*n_embd weights
    self.apply(self._init_weights)
    for name, p in self.named_parameters():            # smaller init on the residual outputs
      if name.endswith('proj.weight'):
        nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

  @staticmethod
  def _init_weights(m):
    if isinstance(m, nn.Linear):
      nn.init.normal_(m.weight, mean=0.0, std=0.02)
      if m.bias is not None:
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
      nn.init.normal_(m.weight, mean=0.0, std=0.02)

  def forward(self, idx, targets=None):
    B, T = idx.shape
    x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
    x = self.blocks(self.drop(x))
    logits = self.lm_head(self.ln_f(x))                 # (B, T, vocab_size)
    loss = None
    if targets is not None:
      loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    return logits, loss

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8, top_k=50):
  model.eval()
  for _ in range(max_new_tokens):
    logits, _ = model(idx[:, -block_size:])
    logits = logits[:, -1, :] / max(temperature, 1e-6)
    if top_k:
      v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
      logits[logits < v[:, [-1]]] = -float('inf')
    idx = torch.cat((idx, torch.multinomial(F.softmax(logits, dim=-1), 1)), dim=1)
  return idx

def print_sample(model, prompt='', n=300, temperature=0.8, top_k=50):
  from tokenizers import Tokenizer
  tok = Tokenizer.from_file(os.path.join(data_dir, 'tokenizer.json'))
  ids = tok.encode(prompt).ids if prompt else [meta['eos_id']]
  idx = torch.tensor([ids], dtype=torch.long, device=device)
  out = generate(model, idx, n, temperature, top_k)[0].tolist()
  print(tok.decode(out))


# ------------------------------------------------------------------ helpers
@torch.no_grad()
def estimate_loss(model):
  model.eval()
  out = {}
  for split in ['train', 'val']:
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
      X, Y = get_batch(split)
      losses[k] = model(X, Y)[1].item()
    out[split] = losses.mean().item()
  model.train()
  return out

def get_lr(it):
  if it < warmup_iters:
    return learning_rate * (it + 1) / warmup_iters
  if it >= max_iters:
    return min_lr
  ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
  return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)

def save_ckpt(model, optimizer, it, best_val):
  tmp = ckpt_path + '.tmp'
  torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), iter=it,
                  best_val=best_val, config=cfg, vocab_size=vocab_size), tmp)
  os.replace(tmp, ckpt_path)                           # never leaves a half-written checkpoint


# ------------------------------------------------------------------ build model (and resume)
model = GPT().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"device: {device} | {n_params / 1e6:.2f}M parameters | vocab {vocab_size}")

if args.sample:
  if ckpt is None:
    sys.exit(f'No checkpoint found at {ckpt_path}')
  model.load_state_dict(ckpt['model'])
  print_sample(model, args.prompt, args.tokens, args.temperature, args.top_k)
  sys.exit(0)

train_data, val_data = load_data()
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay},
                               {'params': no_decay, 'weight_decay': 0.0}],
                              lr=learning_rate, betas=(0.9, 0.95))
it, best_val = 0, float('inf')
if ckpt is not None:
  bad = [k for k in ARCH_KEYS if ckpt['config'].get(k) != cfg[k]] + \
        (['vocab_size'] if ckpt['vocab_size'] != vocab_size else [])
  if bad:
    sys.exit(f"Checkpoint doesn't match these settings: {bad}. Use --fresh to start over, "
             f"or use a different --out folder.")
  model.load_state_dict(ckpt['model'])
  optimizer.load_state_dict(ckpt['optimizer'])
  it, best_val = ckpt['iter'], ckpt['best_val']
  np.random.seed(1000 + it)
  print(f"Resumed from step {it} (best val loss so far {best_val:.4f})")
del ckpt

tokens_per_iter = batch_size * block_size
print(f"{len(train_data):,} train tokens | {len(val_data):,} val tokens | {tokens_per_iter:,} tokens per step")
print(f"Training to step {max_iters} = {max_iters * tokens_per_iter / 1e6:.0f}M tokens "
      f"({max_iters * tokens_per_iter / len(train_data):.2f} passes over the data)")


# ------------------------------------------------------------------ train
model.train()
last_ckpt, step_time, run_loss, run_n = time.time(), 0.0, 0.0, 0
try:
  while it < max_iters:
    lr = get_lr(it)
    for g in optimizer.param_groups:
      g['lr'] = lr

    if it % eval_interval == 0 or it == max_iters - 1:
      losses = estimate_loss(model)
      print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
      if losses['val'] < best_val:
        best_val = losses['val']
        torch.save(model.state_dict(), best_path)

    ts = time.time()
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    it += 1

    run_loss += loss.item()              # .item() waits for the GPU, so the timing below is honest
    step_time += time.time() - ts
    run_n += 1
    if it % log_interval == 0:
      print(f"  iter {it} | loss {run_loss / run_n:.4f} | lr {lr:.2e} | "
            f"{run_n * tokens_per_iter / step_time:,.0f} tokens/s | {step_time / run_n * 1000:.0f} ms/step")
      step_time, run_loss, run_n = 0.0, 0.0, 0

    if time.time() - last_ckpt > ckpt_minutes * 60:
      save_ckpt(model, optimizer, it, best_val)
      last_ckpt = time.time()
      print(f"  [checkpoint saved at step {it}]")
except KeyboardInterrupt:
  print('\nInterrupted - saving checkpoint...')

save_ckpt(model, optimizer, it, best_val)
print(f"Saved {ckpt_path} at step {it}. Run the same command again to resume.")
print('\n--- sample ---')
print_sample(model, args.prompt, 200, args.temperature, args.top_k)
