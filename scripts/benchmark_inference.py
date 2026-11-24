"""Inference Latency & Throughput Benchmarking Tool for LLM Serving (vLLM / OpenAI-compatible).

Measures:
- Time-to-First-Token (TTFT) via streaming chunk arrival
- Tokens per second (Throughput)
- End-to-end request latency (Mean, P50, P95)
- Concurrent client concurrency scaling

Designed for the MoMo AI Engineering portfolio to demonstrate hands-on experience
with LLM serving optimization and inference profiling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings


def update_latest_metrics(key: str, data: dict[str, Any]) -> None:
    """Save component benchmark results into data/eval/latest_metrics.json."""
    metrics_path = PROJECT_ROOT / "data" / "eval" / "latest_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing[key] = data
    existing["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


async def benchmark_single_stream(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Execute a single streaming request measuring TTFT, total tokens, and throughput."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Bạn là chuyên gia tài chính. Hãy trả lời ngắn gọn, chính xác.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }

    t_start = time.perf_counter()
    ttft_ms: Optional[float] = None
    first_chunk_received = False
    tokens_generated = 0
    full_text = []

    try:
        async with client.stream("POST", url, headers=headers, json=payload, timeout=60.0) as response:
            if response.status_code != 200:
                body = await response.aread()
                return {
                    "success": False,
                    "error": f"HTTP {response.status_code}: {body.decode('utf-8', errors='ignore')}",
                }

            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break

                if not first_chunk_received:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    first_chunk_received = True

                tokens_generated += 1

        t_end = time.perf_counter()
        total_time_s = t_end - t_start
        total_latency_ms = total_time_s * 1000.0
        generation_time_s = max(0.001, (total_latency_ms - (ttft_ms or 0)) / 1000.0)
        tokens_per_sec = (tokens_generated / generation_time_s) if tokens_generated > 0 else 0.0

        return {
            "success": True,
            "ttft_ms": round(ttft_ms or total_latency_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "tokens_generated": tokens_generated,
            "tokens_per_sec": round(tokens_per_sec, 2),
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
        }


async def run_benchmark(
    base_url: str,
    api_key: str,
    model: str,
    prompts: list[str],
    concurrency: int = 1,
    max_tokens: int = 512,
) -> None:
    """Run full benchmarking suite with specified concurrency and print summary metrics."""
    print("=" * 70)
    print("FINRAG LLM INFERENCE BENCHMARKING SUITE")
    print(f"Target Endpoint: {base_url}")
    print(f"Model:           {model}")
    print(f"Concurrency:     {concurrency} parallel requests")
    print(f"Total Requests:  {len(prompts)}")
    print("=" * 70)

    async with httpx.AsyncClient() as client:
        # Warmup request
        print("\n[Warmup] Sending initial warmup ping...")
        warmup_res = await benchmark_single_stream(
            client=client,
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt="Xin chào, bạn có thể tóm tắt ngắn gọn khái niệm RAG là gì không?",
            max_tokens=64,
        )
        if not warmup_res.get("success"):
            print(f"[WARNING] Warmup failed: {warmup_res.get('error')}")
            print("Note: If the vLLM server is not running locally, start it with:")
            print("      docker-compose -f deploy/docker-compose.vllm.yml up")
            print("Or point --base-url to an active OpenAI-compatible endpoint.")
            return

        print(f"[Warmup Success] TTFT: {warmup_res.get('ttft_ms')} ms | Latency: {warmup_res.get('total_latency_ms')} ms")

        # Execute benchmark tasks in batches matching concurrency
        print(f"\n[Benchmarking] Dispatching {len(prompts)} queries across {concurrency} workers...")
        semaphore = asyncio.Semaphore(concurrency)

        async def worker(prompt_text: str) -> dict[str, Any]:
            async with semaphore:
                return await benchmark_single_stream(
                    client=client,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    prompt=prompt_text,
                    max_tokens=max_tokens,
                )

        t_bench_start = time.perf_counter()
        results = await asyncio.gather(*(worker(p) for p in prompts))
        t_bench_end = time.perf_counter()

    successful = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success")]

    if not successful:
        print(f"\n[ERROR] All {len(failed)} requests failed. Error: {failed[0].get('error') if failed else 'Unknown'}")
        return

    ttft_values = [r["ttft_ms"] for r in successful]
    latency_values = [r["total_latency_ms"] for r in successful]
    tps_values = [r["tokens_per_sec"] for r in successful]
    total_tokens = sum(r["tokens_generated"] for r in successful)
    wall_clock_time = t_bench_end - t_bench_start

    mean_ttft = statistics.mean(ttft_values)
    p50_ttft = statistics.median(ttft_values)
    p95_ttft = statistics.quantiles(ttft_values, n=20)[18] if len(ttft_values) >= 20 else max(ttft_values)

    mean_lat = statistics.mean(latency_values)
    p50_lat = statistics.median(latency_values)
    p95_lat = statistics.quantiles(latency_values, n=20)[18] if len(latency_values) >= 20 else max(latency_values)

    mean_tps = statistics.mean(tps_values)
    system_throughput = total_tokens / wall_clock_time if wall_clock_time > 0 else 0.0

    print("\n" + "=" * 70)
    print("INFERENCE PROFILING RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total Completed Requests:  {len(successful)} / {len(results)} ({len(failed)} failed)")
    print(f"Total Wall-clock Time:     {wall_clock_time:.2f} s")
    print(f"Total Generated Tokens:    {total_tokens} tokens")
    print(f"System Throughput:         {system_throughput:.2f} tokens/second")
    print("-" * 70)
    print(f"Time-to-First-Token (TTFT):")
    print(f"  - Mean TTFT:             {mean_ttft:.2f} ms")
    print(f"  - P50 TTFT (Median):      {p50_ttft:.2f} ms")
    print(f"  - P95 TTFT:              {p95_ttft:.2f} ms")
    print("-" * 70)
    print(f"End-to-End Latency:")
    print(f"  - Mean Latency:          {mean_lat:.2f} ms")
    print(f"  - P50 Latency (Median):  {p50_lat:.2f} ms")
    print(f"  - P95 Latency:           {p95_lat:.2f} ms")
    print("-" * 70)
    print(f"Per-Stream Generation Speed: {mean_tps:.2f} tokens/second")
    print("=" * 70)

    # Save to single source of truth latest_metrics.json
    summary_data = {
        "model": model,
        "endpoint": base_url,
        "total_requests": len(successful),
        "system_throughput_tps": round(system_throughput, 2),
        "mean_tps_per_stream": round(mean_tps, 2),
        "ttft_ms": {
            "mean": round(mean_ttft, 2),
            "p50": round(p50_ttft, 2),
            "p95": round(p95_ttft, 2),
        },
        "latency_ms": {
            "mean": round(mean_lat, 2),
            "p50": round(p50_lat, 2),
            "p95": round(p95_lat, 2),
        },
    }
    update_latest_metrics("inference_profiling", summary_data)
    print("Updated inference profiling metrics in 'data/eval/latest_metrics.json'")


def main() -> None:
    """CLI entrypoint."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Profile TTFT and throughput of vLLM / OpenAI endpoints.")
    parser.add_argument("--base-url", type=str, default=settings.llm_base_url, help="Base URL of OpenAI-compatible API.")
    parser.add_argument("--api-key", type=str, default=settings.llm_api_key, help="API Key.")
    parser.add_argument("--model", type=str, default=settings.llm_model_name, help="Target model identifier.")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel concurrency level (default: 1 for free-tier).")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens per stream.")
    parser.add_argument("--num-requests", type=int, default=5, help="Number of test requests to run.")

    args = parser.parse_args()

    sample_financial_prompts = [
        "Biểu phí rút tiền từ ví điện tử về ngân hàng liên kết trực tiếp được quy định như thế nào?",
        "Hạn mức giao dịch tối đa một ngày sau khi xác thực sinh trắc học NFC CCCD là bao nhiêu?",
        "Thời hạn gửi khiếu nại tra soát sau khi chuyển nhầm tiền là bao lâu?",
        "Phí nạp tiền bằng thẻ tín dụng quốc tế Visa/Mastercard được tính theo công thức nào?",
        "Tại sao giao dịch chuyển tiền bị báo lỗi quá hạn mức ngày?",
        "Các trường hợp nào ví điện tử không hỗ trợ hoàn tiền giao dịch?",
    ]

    prompts = (sample_financial_prompts * ((args.num_requests // len(sample_financial_prompts)) + 1))[: args.num_requests]

    asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            prompts=prompts,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
        )
    )


if __name__ == "__main__":
    main()
