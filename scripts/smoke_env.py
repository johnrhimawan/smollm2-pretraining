"""Environment smoke test, run inside a GPU job by jobs/smoke_env.pbs.

Reports the hardware and the facts later phases depend on: GPU type and count,
bf16 throughput, a bf16 forward/backward pass through a small Llama-style model,
and whether the compute node can reach Hugging Face and W&B.
"""

import platform
import time
import urllib.request

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM


def reachable(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return f"reachable (HTTP {response.status})"
    except OSError as error:  # URLError, HTTPError and timeouts; report, do not die
        return f"NOT reachable ({type(error).__name__}: {error})"


def main() -> None:
    print(
        "python",
        platform.python_version(),
        "| torch",
        torch.__version__,
        "| transformers",
        transformers.__version__,
    )
    assert torch.cuda.is_available(), "no CUDA device visible"
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(f"gpu{index}: {properties.name}, {properties.total_memory / 2**30:.0f} GiB")

    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    a @ a
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    print(f"bf16 matmul: {20 * 2 * 8192**3 / (time.time() - start) / 1e12:.0f} TFLOP/s")
    del a

    config = LlamaConfig(
        vocab_size=49152,
        hidden_size=256,
        intermediate_size=704,
        num_hidden_layers=4,
        num_attention_heads=4,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config).cuda()
    tokens = torch.randint(0, config.vocab_size, (4, 2048), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=tokens, labels=tokens).loss
    loss.backward()
    print(
        f"tiny Llama forward/backward OK, loss {loss.item():.3f} "
        f"(ln(vocab) = {torch.log(torch.tensor(49152.0)).item():.3f})"
    )

    for name, url in [
        ("huggingface.co", "https://huggingface.co/api/models/gpt2"),
        ("api.wandb.ai", "https://api.wandb.ai/healthz"),
    ]:
        print(f"internet {name}: {reachable(url)}")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
