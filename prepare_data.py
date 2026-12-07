"""
prepare_data.py - turn text into a token file that training can stream from disk.

Examples:
  python3 prepare_data.py --input ~/VSCode/Ian-gpt/input.txt --out data_hume
  python3 prepare_data.py --input /path/to/folder_of_txt_files --out data_books
  python3 prepare_data.py --hf roneneldan/TinyStories --field text --out data_tinystories

Writes into --out:
  tokens.bin      every token as uint16 (read later with numpy.memmap, never fully loaded)
  tokenizer.json  the BPE tokenizer learned from YOUR text
  meta.json       vocab size, token count, validation fraction

Needs:  python3 -m pip install numpy tokenizers   (and `datasets` for --hf)
"""
import os, sys, json, glob, argparse
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

EOS = '<|endoftext|>'
CHUNK_CHARS = 1_000_000          # read big files in ~1M character pieces
script_dir = os.path.dirname(os.path.abspath(__file__))


def file_chunks(path):
  """Yield (text, end_of_document) pieces of a file, cutting only at line ends."""
  buf, size = [], 0
  with open(path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
      buf.append(line)
      size += len(line)
      if size >= CHUNK_CHARS:
        yield ''.join(buf), False
        buf, size = [], 0
  if buf:
    yield ''.join(buf), True
  else:
    yield '', True


def make_stream(args):
  """Return a function that gives a fresh iterator of (text, end_of_document)."""
  if args.hf:
    from datasets import load_dataset
    ds = load_dataset(args.hf, split=args.split)
    return lambda: ((row[args.field], True) for row in ds)
  p = os.path.expanduser(args.input)
  if os.path.isfile(p):
    paths = [p]
  else:
    paths = sorted(glob.glob(os.path.join(p, '**', '*.txt'), recursive=True))
  if not paths:
    sys.exit(f"No text found at {p}")

  def gen():
    for path in paths:
      for piece in file_chunks(path):
        yield piece
  return gen


def flush(batch, tok, eos_id, fout):
  encs = tok.encode_batch([t for t, _ in batch])
  n = 0
  for enc, (_, end) in zip(encs, batch):
    ids = list(enc.ids) + ([eos_id] if end else [])
    fout.write(np.asarray(ids, dtype=np.uint16).tobytes())
    n += len(ids)
  return n


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--input', help='a .txt file, or a folder of .txt files')
  ap.add_argument('--hf', help='a Hugging Face dataset name, e.g. roneneldan/TinyStories')
  ap.add_argument('--split', default='train')
  ap.add_argument('--field', default='text')
  ap.add_argument('--out', default=os.path.join(script_dir, 'data'))
  ap.add_argument('--vocab_size', type=int, default=0, help='0 = pick automatically from data size')
  ap.add_argument('--val_frac', type=float, default=None, help='default 0.1 for files, 0.01 for --hf')
  ap.add_argument('--tok_sample_chars', type=int, default=30_000_000,
                  help='how much text the tokenizer learns from')
  args = ap.parse_args()
  if not args.input and not args.hf:
    ap.error('give --input or --hf')
  val_frac = args.val_frac if args.val_frac is not None else (0.01 if args.hf else 0.1)
  os.makedirs(args.out, exist_ok=True)
  stream = make_stream(args)

  # ---- 1. learn the tokenizer from a sample of the text ----
  sample, size, exhausted = [], 0, True
  for text, _ in stream():
    sample.append(text)
    size += len(text)
    if size >= args.tok_sample_chars:
      exhausted = False
      break
  if exhausted:
    # small dataset: keep the validation part of the text out of the tokenizer
    joined = ''.join(sample)
    sample = [joined[:int(len(joined) * (1 - val_frac))]]
    size = len(sample[0])
  vocab = args.vocab_size or max(512, min(8192, size // 300))
  if vocab > 65535:
    sys.exit('vocab_size must be below 65536 (tokens are stored as uint16)')
  print(f"Learning a {vocab}-token vocabulary from {size:,} characters...")

  tok = Tokenizer(models.BPE())
  tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
  tok.decoder = decoders.ByteLevel()
  trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[EOS],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                show_progress=True)
  tok.train_from_iterator(sample, trainer)
  tok.save(os.path.join(args.out, 'tokenizer.json'))
  eos_id = tok.token_to_id(EOS)
  del sample

  # ---- 2. tokenize everything, streaming straight to disk ----
  tokens_path = os.path.join(args.out, 'tokens.bin')
  batch, batch_chars, total_chars, total_tokens = [], 0, 0, 0
  with open(tokens_path, 'wb') as fout:
    for text, end in stream():
      batch.append((text, end))
      batch_chars += len(text)
      total_chars += len(text)
      if batch_chars >= 4_000_000 or len(batch) >= 5000:
        total_tokens += flush(batch, tok, eos_id, fout)
        batch, batch_chars = [], 0
        print(f"  {total_chars:,} characters -> {total_tokens:,} tokens", end='\r')
    if batch:
      total_tokens += flush(batch, tok, eos_id, fout)

  meta = dict(vocab_size=tok.get_vocab_size(), n_tokens=total_tokens, dtype='uint16',
              val_frac=val_frac, eos_id=eos_id, source=args.hf or args.input,
              chars_per_token=round(total_chars / max(1, total_tokens), 3))
  with open(os.path.join(args.out, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
  print(f"\nDone. {total_tokens:,} tokens, vocab {meta['vocab_size']}, "
        f"{meta['chars_per_token']} characters per token.")
  print(f"Files in {args.out}: tokens.bin, tokenizer.json, meta.json")


if __name__ == '__main__':
  main()
