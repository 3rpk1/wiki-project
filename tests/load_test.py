"""
Load test for Science Explore API.
Fires queries and prints latency stats. Run this then check Grafana.

Usage:
    python tests/load_test.py
    python tests/load_test.py --requests 200 --concurrent 5
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL = "http://localhost:5001/search"

QUERIES = [
    "how does photosynthesis work",
    "explain quantum entanglement",
    "theory of relativity",
    "DNA replication process",
    "black holes and event horizons",
    "chemical bonding types",
    "newtons laws of motion",
    "evolution natural selection",
    "thermodynamics entropy",
    "electromagnetic spectrum",
    "plate tectonics earthquakes",
    "organic chemistry reactions",
    "machine learning algorithms",
    "nuclear fusion energy",
    "cell biology mitosis",
    "fourier transform applications",
    "climate change greenhouse effect",
    "superconductivity materials",
    "human nervous system",
    "calculus integration differentiation",
]


def send_query(query, top_k=10):
    payload = json.dumps({"query": query, "top_k": top_k}).encode()
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=30)
        data = json.loads(resp.read())
        latency = time.time() - start
        return {
            "query": query,
            "latency": latency,
            "results": len(data.get("results", [])),
            "status": "ok",
        }
    except Exception as e:
        return {
            "query": query,
            "latency": time.time() - start,
            "results": 0,
            "status": str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=100, help="total requests")
    parser.add_argument("--concurrent", type=int, default=4, help="concurrent workers")
    args = parser.parse_args()

    print(f"Load test: {args.requests} requests, {args.concurrent} concurrent")
    print(f"Target: {API_URL}")
    print()

    # build query list by cycling through samples
    queries = [QUERIES[i % len(QUERIES)] for i in range(args.requests)]

    results = []
    errors = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=args.concurrent) as pool:
        futures = {pool.submit(send_query, q): q for q in queries}
        done = 0
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            done += 1
            if r["status"] != "ok":
                errors += 1
            if done % 20 == 0:
                print(f"  {done}/{args.requests} done...")

    total_time = time.time() - start
    latencies = [r["latency"] for r in results if r["status"] == "ok"]
    latencies.sort()

    print()
    print("=" * 50)
    print(f"  Completed: {len(results)} requests in {total_time:.1f}s")
    print(f"  Errors: {errors}")
    print(f"  Throughput: {len(results) / total_time:.1f} req/s")
    print()
    print(f"  Latency (seconds):")
    print(f"    min:  {latencies[0]:.3f}")
    print(f"    p50:  {latencies[len(latencies)//2]:.3f}")
    print(f"    p95:  {latencies[int(len(latencies)*0.95)]:.3f}")
    print(f"    p99:  {latencies[int(len(latencies)*0.99)]:.3f}")
    print(f"    max:  {latencies[-1]:.3f}")
    print("=" * 50)
    print()
    print("Check Grafana at http://localhost:3000 for the traffic spike")


if __name__ == "__main__":
    main()
