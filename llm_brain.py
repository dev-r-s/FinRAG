import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

class QwenBrain:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct"):

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="auto"
        )

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )

    def generate_answer(self, prompt):

        messages = [
            {"role": "system", "content": "You are FinRAG, a strict financial assistant."},
            {"role": "user", "content": prompt}
        ]

        outputs = self.pipe(
            messages,
            max_new_tokens=400,
            temperature=0.1,
            do_sample=False
        )

        return outputs[0]["generated_text"][-1]["content"]