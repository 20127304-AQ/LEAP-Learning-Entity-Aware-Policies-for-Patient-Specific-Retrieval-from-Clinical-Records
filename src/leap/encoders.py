"""Dense encoders (heavy imports happen lazily inside the classes; CPU-only code paths never import torch).

medcpt        ncbi/MedCPT-Query-Encoder, [CLS], L2-normalised, max_length = retrieval.query_encoder_max_tokens
              (64 = MedCPT training length; longer caps are an explicit, recorded choice). Queries are encoded ONE AT
              A TIME by default so embeddings never depend on batch composition (padding).
              retrieval.query_encoder_max_tokens applies ONLY to this MedCPT query encoder (retrievers medcpt and
              hybrid, every system). NV-Embed-v2 queries use published_systems.nv_embed.max_length and DR.EHR-large
              queries use published_systems.dr_ehr_large.max_length (their published settings); Qwen3 uses
              published_systems.hybrid_rag.qwen3_max_length (default 8192 = model maximum when the key is absent).
medcpt_article  ncbi/MedCPT-Article-Encoder on ["", text], max_length 512, [CLS], L2-normalised (index build)
nv_embed      nvidia/NV-Embed-v2 model.encode(texts, instruction, max_length) (trust_remote_code; env `embed442`)
dr_ehr        THUMedInfo/DR.EHR-large, same interface (trust_remote_code; env `embed442`; max_length 1024 = adaptation)
qwen3_embedding  Qwen/Qwen3-Embedding-8B, left padding, last-token pooling, 'Instruct: {task}\\nQuery:{q}' (env `train`)
synthetic_hash   deterministic bag-of-words hashing encoder for SYNTHETIC tests only (never valid for results)
"""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from typing import List, Optional, Sequence

import numpy as np


def _device(pref: Optional[str] = None) -> str:
    if pref:
        return pref
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class SyntheticHashEncoder:
    """Synthetic tests only. 256-dim signed hashing of word unigrams; L2-normalised."""
    name = "synthetic_hash"
    synthetic = True

    def __init__(self, dim: int = 256, max_length: int = 64):
        self.dim, self.max_length = dim, max_length
        self.tokenizer = _WhitespaceTok()

    def n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text)["input_ids"])

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            ws = re.findall(r"[a-z0-9]+", str(t).lower())[: self.max_length - 2]
            for w in ws:
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            n = np.linalg.norm(out[i])
            out[i] /= n if n > 0 else 1.0
        return out


class _WhitespaceTok:
    """Tokenizer-like object (offsets + specials) used with the synthetic encoder in tests."""

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False, truncation=False, max_length=None):
        offs = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        if add_special_tokens:
            offs = [(0, 0)] + offs + [(0, 0)]
        if truncation and max_length is not None and len(offs) > max_length:
            offs = offs[: max_length - 1] + ([(0, 0)] if add_special_tokens else [offs[max_length - 1]])
        r = {"input_ids": list(range(len(offs)))}
        if return_offsets_mapping:
            r["offset_mapping"] = offs
        return r


class MedCPTQueryEncoder:
    name = "medcpt"
    synthetic = False

    def __init__(self, model_id: str = "ncbi/MedCPT-Query-Encoder", revision: Optional[str] = None,
                 max_length: int = 64, device: Optional[str] = None, one_at_a_time: bool = True, cache_size: int = 4096):
        self.model_id, self.revision, self.max_length = model_id, revision, int(max_length)
        self._device, self.one_at_a_time = device, one_at_a_time
        self._tok = self._model = None
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.cache_size = cache_size

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self._model = AutoModel.from_pretrained(self.model_id, revision=self.revision).eval()
        self._device = _device(self._device)
        self._model.to(self._device)

    @property
    def tokenizer(self):
        if self._tok is None:
            self._load()
        return self._tok

    def n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    def _encode(self, batch: List[str]) -> np.ndarray:
        with self._torch.no_grad():
            enc = self._tok(batch, truncation=True, padding=True, return_tensors="pt",
                            max_length=self.max_length).to(self._device)
            e = self._model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        return e

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if self._tok is None:
            self._load()
        texts = [str(t).strip() for t in texts]
        miss = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if miss:
            embs = np.concatenate([self._encode([t]) for t in miss]) if self.one_at_a_time else self._encode(miss)
            for t, v in zip(miss, embs):
                self._cache[t] = v.astype("float32")
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return np.stack([self._cache[t] for t in texts]).astype("float32")


class MedCPTArticleEncoder:
    """Index build: ["", text] pairs, max_length 512, [CLS], L2-normalised (inventory build rule)."""

    def __init__(self, model_id="ncbi/MedCPT-Article-Encoder", revision=None, device=None, batch_size=32):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModel.from_pretrained(model_id, revision=revision).eval().to(_device(device))
        self.bs = batch_size

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bs):
                b = [["", t] for t in texts[i:i + self.bs]]
                enc = self.tok(b, truncation=True, padding=True, return_tensors="pt", max_length=512).to(self.model.device)
                e = self.model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
                out.append(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12))
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)


class RemoteCodeEncoder:
    """NV-Embed-v2 / DR.EHR-large: AutoModel(trust_remote_code).encode(texts, instruction=..., max_length=...)."""

    def __init__(self, name: str, model_id: str, revision: Optional[str], query_prefix: str, max_length: int,
                 device: Optional[str] = None, batch_size: int = 4):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.name, self.torch = name, torch
        self.model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True,
                                               torch_dtype=torch.bfloat16).to(_device(device)).eval()
        # NV-Embed-style remote code builds its own tokenizer (model.tokenizer, from text_config._name_or_path).
        # DR.EHR-large ships NO tokenizer files (its text_config points to nvidia/NV-Embed-v2), so AutoTokenizer on
        # the DR.EHR repo fails (v0.3.0 bug, found in v0.4.0 B1): use the model's tokenizer whenever it exists.
        self.tok = getattr(self.model, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True)
        self.prefix, self.max_length, self.bs = query_prefix, int(max_length), batch_size

    @property
    def tokenizer(self):
        """Same interface as MedCPTQueryEncoder.tokenizer (used by retrieval.query_field_budget)."""
        return self.tok

    def n_tokens(self, text: str, query: bool = True) -> int:
        return len(self.tok((self.prefix if query else "") + text)["input_ids"])

    def _enc(self, texts, instr):
        import torch.nn.functional as F
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bs):
                e = self.model.encode(list(texts[i:i + self.bs]), instruction=instr, max_length=self.max_length)
                out.append(F.normalize(e.float(), p=2, dim=1).cpu().numpy())
        return np.concatenate(out)

    def queries(self, texts):
        return self._enc(texts, self.prefix)

    def passages(self, texts):
        return self._enc(texts, "")

    __call__ = queries


class Qwen3Embedder:
    def __init__(self, model_id: str, revision: Optional[str], task: str, device=None, batch_size: int = 8,
                 max_length: int = 8192, query_format: str = "Instruct: {task}\nQuery:{query}"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        self.model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=torch.bfloat16).to(_device(device)).eval()
        self.task, self.bs, self.max_length, self.fmt = task, batch_size, int(max_length), query_format

    @property
    def tokenizer(self):
        return self.tok

    def n_tokens(self, text: str, query: bool = False) -> int:
        t = self.fmt.format(task=self.task, query=text) if query else text
        return len(self.tok(t)["input_ids"])

    def _enc(self, texts):
        import torch.nn.functional as F
        vs = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bs):
                b = self.tok(list(texts[i:i + self.bs]), padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt").to(self.model.device)
                h = self.model(**b).last_hidden_state[:, -1]
                vs.append(F.normalize(h.float(), p=2, dim=1).cpu().numpy())
        return np.concatenate(vs)

    def queries(self, texts):
        return self._enc([self.fmt.format(task=self.task, query=t) for t in texts])

    def passages(self, texts):
        return self._enc(list(texts))


QWEN3_MAX_LENGTH_DEFAULT = 8192      # Qwen3-Embedding-8B published maximum; manifest key published_systems.hybrid_rag.qwen3_max_length


def qwen3_settings(settings) -> dict:
    """Qwen3-Embedding-8B settings from the manifest (task, query format, max_length). The optional key
    published_systems.hybrid_rag.qwen3_max_length is absent from the v0.4.0 manifest (keeps the science hash
    identical); absent -> 8192. The validator only allows 8192."""
    cfg = settings.m("published_systems.hybrid_rag")
    return {"task": cfg["qwen3_task"], "query_format": cfg["qwen3_query_format"],
            "max_length": int(cfg.get("qwen3_max_length", QWEN3_MAX_LENGTH_DEFAULT))}


def qwen3_embedder(settings, device=None, workload: str = "embed:qwen3"):
    m = settings.model("qwen3_embedding")
    q = qwen3_settings(settings)
    from .memory import preflight
    preflight(settings, workload)             # pre-load check against the machine profile (exit 3 if it cannot fit)
    e = Qwen3Embedder(m["id"], m.get("revision"), q["task"], device=device, max_length=q["max_length"],
                      query_format=q["query_format"], batch_size=embed_batch_size(settings, 8))
    e.exec = exec_fingerprint(settings, "qwen3", e)
    return e


def embed_batch_size(settings, default: int) -> int:
    """Machine profile resources.embed_batch_size (hardware only; null -> encoder default 4 / 8). v0.4.0 measurement:
    one NV-Embed-v2 or DR.EHR-large command peaks at ~16 GiB allocated (batch 4) and ~15.3 GiB (batch 1), i.e. within a
    24 GB shard; lower the batch only if a shard reports out-of-memory."""
    v = settings.p("resources.embed_batch_size") if hasattr(settings, "p") else None
    return int(v) if v else default


def exec_fingerprint(settings, name: str, encoder) -> dict:
    """Execution fingerprint of an embedding model instance (recorded in emb_<name>.json; compared at retrieval)."""
    from .execfp import fingerprint
    m = settings.model({"medcpt": "query_encoder", "qwen3": "qwen3_embedding"}.get(name, name))
    return fingerprint(settings, "embedding", encoder=name, revision=m.get("revision"), dtype=getattr(encoder, "dtype_name", "bfloat16"),
                       embed_batch_size=getattr(encoder, "bs", None), max_length=getattr(encoder, "max_length", None))


def query_encoder(settings, kind: str = "medcpt", synthetic: bool = False, max_length: Optional[int] = None):
    if synthetic or kind == "synthetic_hash":
        return SyntheticHashEncoder(max_length=max_length or settings.m("retrieval.query_encoder_max_tokens"))
    from .memory import preflight
    preflight(settings, f"embed:{kind}")      # pre-load check against the machine profile (exit 3 if it cannot fit)
    if kind == "medcpt":
        m = settings.model("query_encoder")
        e = MedCPTQueryEncoder(m["id"], m.get("revision"), max_length or settings.m("retrieval.query_encoder_max_tokens"),
                               one_at_a_time=settings.m("retrieval.encode_queries_one_at_a_time", True))
        e.dtype_name = "float32"
        e.exec = exec_fingerprint(settings, "medcpt", e)
        return e
    if kind in ("nv_embed", "dr_ehr"):
        m = settings.model(kind)
        cfg = settings.m("published_systems." + ("nv_embed" if kind == "nv_embed" else "dr_ehr_large"))
        e = RemoteCodeEncoder(kind, m["id"], m.get("revision"), cfg["query_prefix"], cfg["max_length"],
                              batch_size=embed_batch_size(settings, 4))
        e.exec = exec_fingerprint(settings, kind, e)
        return e
    raise ValueError(f"unknown query encoder {kind}")
