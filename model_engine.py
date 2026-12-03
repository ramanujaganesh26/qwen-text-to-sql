
import os
import json
import time

from pathlib import Path

import torch
import torch.nn as nn

from huggingface_hub import snapshot_download

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig
)

from peft import PeftModel


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

with open(
    ROOT / "model_config.json",
    encoding="utf-8"
) as f:
    CONFIG = json.load(f)


# ==========================================
# CUSTOM LORA IMPLEMENTATION
# ==========================================

class LoRALinear(nn.Module):

    def __init__(self, original_layer, rank, alpha):

        super().__init__()

        self.original_layer = original_layer
        self.scaling = alpha / rank

        self.A = nn.Parameter(
            original_layer.weight.new_zeros(
                rank,
                original_layer.in_features
            )
        )

        self.B = nn.Parameter(
            original_layer.weight.new_zeros(
                original_layer.out_features,
                rank
            )
        )

    def forward(self, x):

        return (
            self.original_layer(x)
            + self.scaling * ((x @ self.A.T) @ self.B.T)
        )


# ==========================================
# SQL MODEL INFERENCE ENGINE
# ==========================================

class SQLModel:

    def __init__(self):

        # ==================================
        # HARDWARE DETECTION
        # ==================================

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.name = CONFIG["name"]

        base_name = CONFIG["base_model"]
        kind = CONFIG["kind"]

        # ==================================
        # CLOUD MEMORY OPTIMIZATION
        # ==================================

        self.cloud_mode = (
            os.getenv("SQL_CLOUD", "0") == "1"
        )

        self.dtype = (
            torch.bfloat16
            if self.device == "cpu"
            and self.cloud_mode
            else torch.float32
        )

        print("=" * 50)
        print("Selected model:", self.name)
        print("Running on:", self.device)
        print("Cloud mode:", self.cloud_mode)
        print("Model precision:", self.dtype)
        print("=" * 50)

        # ==================================
        # LOAD LOCAL OR HUGGING FACE MODEL
        # ==================================

        checkpoint = ROOT / CONFIG["checkpoint"]

        if kind != "base":

            if checkpoint.exists():

                print(
                    "Using local checkpoint:",
                    checkpoint
                )

            else:

                print(
                    "Downloading model from Hugging Face..."
                )

                downloaded = Path(
                    snapshot_download(
                        repo_id=CONFIG["hub_repo"]
                    )
                )

                if kind == "manual":

                    checkpoint = (
                        downloaded
                        / CONFIG["checkpoint"]
                    )

                else:

                    checkpoint = downloaded

                print(
                    "Checkpoint downloaded successfully!"
                )

        # ==================================
        # LOAD TOKENIZER
        # ==================================

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_name
        )

        if self.tokenizer.pad_token is None:

            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        print("Tokenizer loaded successfully!")

        # ==================================
        # LOAD QUANTIZED MODEL
        # ==================================

        if kind == "qlora":

            if self.device != "cuda":

                raise RuntimeError(
                    "This NF4 deployment requires a CUDA GPU."
                )

            quantization = BitsAndBytesConfig(

                load_in_4bit=True,

                bnb_4bit_quant_type="nf4",

                bnb_4bit_use_double_quant=True,

                bnb_4bit_compute_dtype=torch.float16

            )

            base = AutoModelForCausalLM.from_pretrained(

                base_name,

                quantization_config=quantization,

                torch_dtype=torch.float16,

                device_map={"": 0}

            )

            self.model = PeftModel.from_pretrained(

                base,

                str(checkpoint),

                is_trainable=False

            )

        # ==================================
        # LOAD STANDARD MODEL
        # ==================================

        else:

            source = (
                str(checkpoint)
                if kind == "full"
                else base_name
            )

            self.model = AutoModelForCausalLM.from_pretrained(

                source,

                torch_dtype=self.dtype,

                low_cpu_mem_usage=True

            ).to(self.device)

            # ==============================
            # LOAD PEFT ADAPTER
            # ==============================

            if kind == "peft":

                self.model = PeftModel.from_pretrained(

                    self.model,

                    str(checkpoint),

                    is_trainable=False

                )

                print(
                    "PEFT adapter loaded successfully!"
                )

            # ==============================
            # LOAD CUSTOM LORA ADAPTER
            # ==============================

            elif kind == "manual":

                saved = torch.load(

                    checkpoint,

                    map_location="cpu",

                    weights_only=True

                )

                for layer in self.model.model.layers:

                    for target in saved["target_modules"]:

                        original = getattr(

                            layer.self_attn,

                            target

                        )

                        setattr(

                            layer.self_attn,

                            target,

                            LoRALinear(

                                original,

                                saved["rank"],

                                saved["alpha"]

                            )

                        )

                expected_keys = {

                    name

                    for name, _

                    in self.model.named_parameters()

                    if name.endswith((".A", ".B"))

                }

                assert (
                    set(saved["adapter_state"])
                    == expected_keys
                ), "Manual LoRA checkpoint mismatch"

                self.model.load_state_dict(

                    saved["adapter_state"],

                    strict=False

                )

        # ==================================
        # PREPARE MODEL FOR INFERENCE
        # ==================================

        self.model.eval()

        self.model.requires_grad_(False)

        self.model.config.pad_token_id = (
            self.tokenizer.pad_token_id
        )

        print(
            "Model loaded successfully!"
        )

        print(
            "Actual model dtype:",
            next(self.model.parameters()).dtype
        )

        print("Inference engine ready!")

    # ======================================
    # NATURAL LANGUAGE TO SQL
    # ======================================

    @torch.inference_mode()
    def generate_sql(self, question):

        prompt = (

            "### Instruction:\n"

            "Convert the question into SQLite SQL.\n\n"

            "### Schema:\n"

            "employees(id, name, department, salary)\n\n"

            f"### Question:\n{question}\n\n"

            "### SQL:\n"

        )

        inputs = self.tokenizer(

            prompt,

            return_tensors="pt"

        ).to(self.device)

        config = GenerationConfig(

            max_new_tokens=60,

            do_sample=False,

            eos_token_id=self.tokenizer.eos_token_id,

            bos_token_id=self.model.config.bos_token_id,

            pad_token_id=self.tokenizer.pad_token_id,

            use_cache=True

        )

        # Synchronize GPU before timing

        if self.device == "cuda":

            torch.cuda.synchronize()

        start = time.perf_counter()

        # Generate SQL

        output = self.model.generate(

            **inputs,

            generation_config=config

        )

        if self.device == "cuda":

            torch.cuda.synchronize()

        latency = time.perf_counter() - start

        # Extract only newly generated tokens

        generated = output[0][
            inputs["input_ids"].shape[1]:
        ]

        # Convert tokens into SQL text

        sql = self.tokenizer.decode(

            generated,

            skip_special_tokens=True

        ).strip()

        return sql, round(latency, 4)
