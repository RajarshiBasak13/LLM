import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from transformers import TextIteratorStreamer, StoppingCriteria
import threading
from threading import Event

# The model that you want to train from the Hugging Face hub
model_name = "NousResearch/Llama-2-7b-chat-hf"
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class UserStoppingCriteria(StoppingCriteria):
    def __init__(self):
        self.user_continue = Event()
        self.is_not_available = Event()
    def __call__(self,input_ids, scores):
        return self.user_continue.is_set()

userStopCriteria = UserStoppingCriteria()

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map={"": "cpu"},
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.config.pretraining_tp = 1

# Load LLaMA tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right" # Fix weird overflow issue with fp16 training


def get_response(prompt):
    prompt = f"{prompt} answer in 180 words strictly."
    inputs = tokenizer(prompt, return_tensors="pt")

    streamer = TextIteratorStreamer(
                                    tokenizer,
                                    skip_special_tokens=True,
                                    skip_prompt=True
                                    )

    def generate():
        with torch.inference_mode():
            model.generate(  **inputs,
                            max_new_tokens=250,
                            do_sample=False,
                            streamer=streamer,
                            stopping_criteria=[userStopCriteria])

    thread = threading.Thread(target=generate)
    thread.start()
    return streamer
