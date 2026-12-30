
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPModel
class CLIPTextEncoder:
    def __init__(self, model_name="openai/clip-vit-large-patch14", local_path=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        local_path = Path(local_path) if local_path is not None else None
        source = str(local_path.resolve()) if local_path is not None and local_path.is_dir() else model_name
        print("Loading CLIP text model:", source)
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = CLIPModel.from_pretrained(source).to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.embedding_dim = int(self.model.config.projection_dim)
        print("CLIP device:", self.device)
        print("CLIP text embedding dimension:", self.embedding_dim)
    @torch.inference_mode()
    def encode(self, texts, batch_size=16):
        if isinstance(texts, str):
            texts = [texts]
        results = []
        for start in range(0, len(texts), batch_size):
            batch_texts = [str(text) for text in texts[start:start + batch_size]]
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            text_outputs = self.model.text_model(**inputs)
            pooled = text_outputs.pooler_output
            features = self.model.text_projection(pooled)
            features = F.normalize(features.float(), dim=-1)
            results.append(features.cpu())
        if not results:
            return torch.empty((0, self.embedding_dim), dtype=torch.float32)
        return torch.cat(results, dim=0)
        
    @torch.inference_mode()
    def encode_token_features(self, texts, batch_size=16):
        if isinstance(texts, str):
            texts = [texts]
        feature_batches = []
        mask_batches = []
        for start in range(0, len(texts), batch_size):
            batch_texts = [str(text) for text in texts[start:start + batch_size]]
            inputs = self.tokenizer(batch_texts, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(self.device)
            text_outputs = self.model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            token_features = self.model.text_projection(text_outputs.last_hidden_state)
            attention_mask = inputs["attention_mask"].bool()
            token_features = token_features.float()
            token_features = token_features.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
            feature_batches.append(token_features.cpu())
            mask_batches.append(attention_mask.cpu())
        if not feature_batches:
            return torch.empty((0, 77, self.embedding_dim)), torch.empty((0, 77), dtype=torch.bool)
        return torch.cat(feature_batches, dim=0), torch.cat(mask_batches, dim=0)


