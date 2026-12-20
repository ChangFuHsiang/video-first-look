"""S1 (trajectories) and S3 (probes) with HF transformers on a single GPU.

NOT YET RUN ON A GPU. Points to check on the first real run (design doc §9.6):
  * the chat template's generation prompt and whether it already opens <think>      -> printed by `inspect`
  * `</think>` is a single special token                                          -> printed by `inspect`
  * the processor accepts pre-sampled frames with `video_metadata` + `do_sample_frames=False`
  * V4: cached vs uncached probe agree (`check_cache` stage)
Probes reuse one KV cache per (item, branch): prefill prompt+CoT once, then visit checkpoints from the
last to the first, cropping the cache back to each cut and forwarding only the suffix.
"""
import math
import time

import numpy as np
import torch

from .probe import letter_token_ids, readout
from .prompts import option_letters, question_text


class Runner:
    def __init__(self, model_name, dtype="bfloat16", attn="sdpa", device="cuda", quant=None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.tok = self.processor.tokenizer
        kw = dict(dtype=getattr(torch, dtype), attn_implementation=attn)
        if quant == "nf4":
            # 4-bit language model so 8B fits a 12GB card; the vision tower and lm_head stay in bf16
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=getattr(torch, dtype), llm_int8_skip_modules=["visual", "lm_head"])
            kw["device_map"] = {"": 0}
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kw).eval()
        elif quant:
            raise ValueError(f"unknown quantization {quant!r}")
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kw).to(device).eval()
        self.device = device
        ids = self.tok.encode("</think>", add_special_tokens=False)
        self.end_think_id = ids[0] if len(ids) == 1 else None

    # ---------- prompt construction ----------
    def _messages(self, item, with_video):
        content = ([{"type": "video"}] if with_video else []) + [{"type": "text", "text": question_text(item)}]
        return [{"role": "user", "content": content}]

    def prompt_text(self, item, with_video, think=True):
        text = self.processor.apply_chat_template(self._messages(item, with_video), tokenize=False,
                                                  add_generation_prompt=True)
        if think and not text.rstrip().endswith("<think>"):
            text = text + "<think>\n"
        return text

    def encode(self, text, frames=None, meta=None):
        kw = dict(text=[text], return_tensors="pt")
        if frames is not None:
            kw.update(videos=[frames], video_metadata=[meta], do_sample_frames=False)
        enc = self.processor(**kw)
        return {k: v.to(self.device) for k, v in enc.items()}

    def inspect(self, item, frames, meta):
        """Print what the first real run must confirm (template, </think> token, visual token count)."""
        text = self.prompt_text(item, True)
        enc = self.encode(text, frames, meta)
        n_vis = int((enc["input_ids"] == self.model.config.video_token_id).sum())
        print("generation prompt tail:", repr(text[-80:]))
        print("</think> single token:", self.end_think_id is not None)
        print("prompt tokens:", enc["input_ids"].shape[1], "video tokens:", n_vis)
        print("letter ids:", letter_token_ids(self.tok, option_letters(item)))

    # ---------- S1: generation ----------
    @torch.no_grad()
    def generate(self, item, frames, meta, gen_cfg, seed):
        torch.manual_seed(seed)
        enc = self.encode(self.prompt_text(item, True), frames, meta)
        L = enc["input_ids"].shape[1]
        t0 = time.time()
        out = self.model.generate(**enc, do_sample=True, temperature=gen_cfg["temperature"],
                                  top_p=gen_cfg["top_p"], top_k=gen_cfg["top_k"],
                                  max_new_tokens=gen_cfg["max_new_tokens"])
        dt = time.time() - t0
        new = out[0, L:].tolist()
        if self.end_think_id is not None and self.end_think_id in new:
            k = new.index(self.end_think_id)
            cot, ans, finished = new[:k], new[k + 1:], True
        else:
            cot, ans, finished = new, [], False
        ans_text = self.tok.decode(ans, skip_special_tokens=True)
        return {
            "prompt_token_len": L,
            "n_visual_tokens": int((enc["input_ids"] == self.model.config.video_token_id).sum()),
            "cot_token_ids": cot,
            "answer_text": ans_text,
            "n_cot_tokens": len(cot),
            "finished_naturally": finished,
            "truncated": not finished,
            "t_generate": dt,
        }

    def pieces(self, cot_ids):
        return [self.tok.decode([i]) for i in cot_ids]

    # ---------- S3: probes ----------
    @torch.no_grad()
    def _forward(self, ids, cache, start, **extra):
        pos = torch.arange(start, start + ids.shape[1], device=self.device)
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, cache_position=pos,
                         logits_to_keep=1, **extra)
        return out

    @torch.no_grad()
    def probe_along(self, item, cot_ids, positions, suffix, frames=None, meta=None, with_video=True):
        """Readouts at each cut position (in CoT tokens). Returns {pos: (logp dict, letter_mass)}."""
        from transformers import DynamicCache

        letter_ids = letter_token_ids(self.tok, option_letters(item))
        enc = self.encode(self.prompt_text(item, with_video), frames if with_video else None, meta)
        prompt_ids = enc["input_ids"]
        P = prompt_ids.shape[1]
        suffix_ids = torch.tensor([self.tok.encode(suffix, add_special_tokens=False)], device=self.device)
        maxpos = max(positions)
        cot = torch.tensor([cot_ids[:maxpos]], device=self.device, dtype=prompt_ids.dtype)
        full = torch.cat([prompt_ids, cot], dim=1)

        cache = DynamicCache()
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        # prefill prompt (+ video) and CoT up to the last cut; this also sets the mRoPE deltas
        self._forward(full, cache, 0, **extra)
        res = {}
        for pos in sorted(set(positions), reverse=True):
            cache.crop(P + pos)
            out = self._forward(suffix_ids, cache, P + pos)
            lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
            res[pos] = readout(lp, letter_ids)
        return res

    @torch.no_grad()
    def probe_once(self, item, suffix, frames=None, meta=None, with_video=True, cot_ids=()):
        """Uncached single readout (used for V4 and for one-off branches)."""
        letter_ids = letter_token_ids(self.tok, option_letters(item))
        text = self.prompt_text(item, with_video)
        enc = self.encode(text, frames if with_video else None, meta)
        tail = list(cot_ids) + self.tok.encode(suffix, add_special_tokens=False)
        ids = torch.cat([enc["input_ids"], torch.tensor([tail], device=self.device,
                                                        dtype=enc["input_ids"].dtype)], dim=1)
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        out = self.model(input_ids=ids, logits_to_keep=1, **extra)
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
        return readout(lp, letter_ids)

    @torch.no_grad()
    def direct_answer(self, item, frames=None, meta=None, with_video=True):
        """Instruct model: readout of the first answer token right after the assistant turn opens."""
        letter_ids = letter_token_ids(self.tok, option_letters(item))
        enc = self.encode(self.prompt_text(item, with_video, think=False),
                          frames if with_video else None, meta)
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        out = self.model(input_ids=enc["input_ids"], logits_to_keep=1, **extra)
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
        return readout(lp, letter_ids)
