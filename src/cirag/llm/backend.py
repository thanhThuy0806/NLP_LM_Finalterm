"""Backend LLM thống nhất. Mọi module gọi LLM qua lớp này. (B)"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


class HFBackend:
    """Qwen2.5 4-bit (nf4) bằng transformers. Phù hợp T4: fp16 + sdpa."""

    def __init__(self, model_id, device_map="cuda:0", adapter_path=None):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb,
            device_map=device_map,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        if adapter_path:  # student sau distillation
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    @torch.no_grad()
    def chat(self, messages, max_new_tokens=512):
        """messages: [{"role": "...", "content": "..."}]. Trả về chuỗi trả lời (greedy)."""
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        return self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)

    @torch.no_grad()
    def chat_batch(self, batch_messages, max_new_tokens=512, max_input_tokens=3584):
        """Chạy theo lô (batch=4 trên T4) để tăng tốc trích triple và inference."""
        if not batch_messages:
            return []
        texts = [
            self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in batch_messages
        ]
        enc = self.tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        ).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        return [
            self.tok.decode(out[i, in_len:], skip_special_tokens=True)
            for i in range(len(batch_messages))
        ]
