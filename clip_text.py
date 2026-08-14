from __future__ import annotations

from pathlib import Path

import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

from utils import l2_normalize


class FrozenCLIPText:
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device = device
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_name).to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @torch.no_grad()
    def encode(self, categories: list[str], prompt_template: str, batch_size: int = 128) -> torch.Tensor:
        embeddings = []
        prompts = [prompt_template.format(category=c) for c in categories]
        for start in range(0, len(prompts), batch_size):
            tokens = self.tokenizer(prompts[start:start + batch_size], padding=True, truncation=True, return_tensors="pt").to(self.device)
            output = self.model(**tokens)
            embeddings.append(l2_normalize(output.text_embeds.float()).cpu())
        return torch.cat(embeddings, dim=0)


def get_text_embeddings(
    categories: list[str],
    prompt_template: str,
    clip_model: str,
    cache_path: str | Path,
    device: torch.device,
) -> torch.Tensor:
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached["categories"] == categories and cached["prompt_template"] == prompt_template and cached["clip_model"] == clip_model:
            return cached["embeddings"].float()
    encoder = FrozenCLIPText(clip_model, device)
    embeddings = encoder.encode(categories, prompt_template)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"categories": categories, "prompt_template": prompt_template, "clip_model": clip_model, "embeddings": embeddings}, cache_path)
    return embeddings
