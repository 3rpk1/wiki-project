"""
Long-running randomized load test for the Science Explore API.

The script is intentionally aimed at the local API only. It continuously sends
search requests with a traffic level that changes from hour to hour, plus
smaller random changes during each hour. Leave it running while the service and
Grafana are running, then stop it with Ctrl+C.

Examples:
    # Run forever (until Ctrl+C)
    python load_test_random.py

    # Run for 6 hours
    python load_test_random.py --hours 6

    # Allow more overlapping requests
    python load_test_random.py --concurrent 8

    # Make the hourly changes happen every 10 minutes for a short demo
    python load_test_random.py --traffic-period 600
"""

import argparse
import json
import random
import time
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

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

# Requests per minute. One profile is chosen randomly for each traffic period.
# The defaults deliberately stay modest because this script is meant to run for
# hours, not generate a single destructive spike.
TRAFFIC_PROFILES = {
    "quiet": (2, 6),
    "light": (6, 15),
    "normal": (15, 30),
    "busy": (30, 60),
}

PROFILE_NAMES = list(TRAFFIC_PROFILES)
PROFILE_WEIGHTS = [0.20, 0.30, 0.35, 0.15]


def send_query(query, top_k=10):
    payload = json.dumps({"query": query, "top_k": top_k}).encode()
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        latency = time.monotonic() - start
        return {
            "query": query,
            "latency": latency,
            "results": len(data.get("results", [])),
            "status": "ok",
        }
    except Exception as exc:
        return {
            "query": query,
            "latency": time.monotonic() - start,
            "results": 0,
            "status": str(exc),
        }


def percentile(values, fraction):
    if not values:
        return 0.0
    values = sorted(values)
    index = min(len(values) - 1, int((len(values) - 1) * fraction))
    return values[index]


def choose_profile():
    name = random.choices(PROFILE_NAMES, weights=PROFILE_WEIGHTS, k=1)[0]
    low, high = TRAFFIC_PROFILES[name]
    return name, random.uniform(low, high)


def jitter_rate(base_rpm):
    """Small within-period variation so the graph is not perfectly flat."""
    multiplier = random.uniform(0.65, 1.35)
    return max(0.5, base_rpm * multiplier)


def next_delay_seconds(rpm):
    """
    Generate random request arrival times.

    Exponential spacing approximates independent user arrivals better than a
    fixed sleep. For example, 30 RPM averages one request every 2 seconds, but
    individual gaps vary naturally.
    """
    requests_per_second = max(rpm, 0.1) / 60.0
    return random.expovariate(requests_per_second)


def print_stats(label, records, elapsed):
    if not records:
        print(f"[{label}] no completed requests yet")
        return

    ok = [r for r in records if r["status"] == "ok"]
    errors = len(records) - len(ok)
    latencies = [r["latency"] for r in ok]
    throughput = len(records) / elapsed if elapsed > 0 else 0.0

    print(
        f"[{label}] requests={len(records)} errors={errors} "
        f"throughput={throughput:.2f} req/s "
        f"p50={percentile(latencies, 0.50):.3f}s "
        f"p95={percentile(latencies, 0.95):.3f}s "
        f"max={max(latencies, default=0.0):.3f}s"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Continuously generate randomized local API traffic."
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=4,
        help="maximum worker threads (default: 4)",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=0,
        help="stop after this many hours; 0 means run until Ctrl+C",
    )
    parser.add_argument(
        "--traffic-period",
        type=int,
        default=3600,
        help="seconds before choosing a new traffic profile (default: 3600)",
    )
    parser.add_argument(
        "--rate-refresh",
        type=int,
        default=300,
        help="seconds between small random RPM changes (default: 300)",
    )
    parser.add_argument(
        "--report-every",
        type=int,
        default=60,
        help="seconds between console summaries (default: 60)",
    )
    args = parser.parse_args()

    if args.concurrent < 1:
        parser.error("--concurrent must be at least 1")
    if args.hours < 0:
        parser.error("--hours cannot be negative")
    if args.traffic_period < 10:
        parser.error("--traffic-period must be at least 10 seconds")
    if args.rate_refresh < 5:
        parser.error("--rate-refresh must be at least 5 seconds")
    if args.report_every < 5:
        parser.error("--report-every must be at least 5 seconds")

    started = time.monotonic()
    stop_at = started + args.hours * 3600 if args.hours else None

    profile_name, base_rpm = choose_profile()
    current_rpm = jitter_rate(base_rpm)

    next_profile_change = started + args.traffic_period
    next_rate_refresh = started + args.rate_refresh
    next_report = started + args.report_every
    next_request = started + random.uniform(0.1, 1.0)

    total_records = []
    period_records = []
    rolling_records = deque()
    pending = set()
    max_pending = max(args.concurrent * 4, args.concurrent)
    period_started = started
    dropped_arrivals = 0

    print("Random continuous load test")
    print(f"Target: {API_URL}")
    print(f"Workers: {args.concurrent}")
    print(
        "Duration: "
        + (f"{args.hours:g} hour(s)" if args.hours else "until Ctrl+C")
    )
    print(
        f"Traffic profile: {profile_name} | base={base_rpm:.1f} RPM | "
        f"current={current_rpm:.1f} RPM"
    )
    print("-" * 72)

    try:
        with ThreadPoolExecutor(max_workers=args.concurrent) as pool:
            while True:
                now = time.monotonic()

                if stop_at is not None and now >= stop_at:
                    break

                # Pick a completely new traffic level each period (hour by
                # default), so some periods are intentionally much busier.
                if now >= next_profile_change:
                    print_stats(
                        f"period {profile_name}",
                        period_records,
                        max(now - period_started, 0.001),
                    )
                    period_records.clear()
                    period_started = now

                    profile_name, base_rpm = choose_profile()
                    current_rpm = jitter_rate(base_rpm)
                    next_profile_change = now + args.traffic_period
                    next_rate_refresh = now + args.rate_refresh

                    print(
                        f"\n>>> new traffic period: {profile_name} | "
                        f"base={base_rpm:.1f} RPM | current={current_rpm:.1f} RPM"
                    )

                # Add smaller changes inside the period.
                if now >= next_rate_refresh:
                    current_rpm = jitter_rate(base_rpm)
                    next_rate_refresh = now + args.rate_refresh
                    print(
                        f"    rate update: {current_rpm:.1f} RPM "
                        f"({profile_name})"
                    )

                # Submit a request whenever its randomized arrival time occurs.
                # If workers are backed up, do not create an unbounded queue.
                if now >= next_request:
                    if len(pending) < max_pending:
                        query = random.choice(QUERIES)
                        top_k = random.choice([5, 10, 10, 10, 15, 20])
                        pending.add(pool.submit(send_query, query, top_k))
                    else:
                        dropped_arrivals += 1

                    next_request = now + next_delay_seconds(current_rpm)

                # Harvest any completed requests without blocking the scheduler.
                if pending:
                    done, pending = wait(
                        pending,
                        timeout=0,
                        return_when=FIRST_COMPLETED,
                    )
                    for future in done:
                        result = future.result()
                        completed_at = time.monotonic()
                        total_records.append(result)
                        period_records.append(result)
                        rolling_records.append((completed_at, result))

                # Periodic rolling report for terminal + easy correlation with Grafana.
                if now >= next_report:
                    cutoff = now - args.report_every
                    while rolling_records and rolling_records[0][0] < cutoff:
                        rolling_records.popleft()

                    print_stats(
                        f"{profile_name} @ {current_rpm:.1f} RPM",
                        [record for _, record in rolling_records],
                        args.report_every,
                    )
                    if dropped_arrivals:
                        print(
                            f"    backpressure: {dropped_arrivals} scheduled arrivals "
                            "were skipped because workers were already busy"
                        )
                    next_report = now + args.report_every

                # Keep CPU usage tiny while preserving sub-second scheduling.
                sleep_for = min(0.20, max(0.01, next_request - time.monotonic()))
                time.sleep(sleep_for)

            # Finish requests already in flight before final summary.
            if pending:
                done, _ = wait(pending)
                for future in done:
                    result = future.result()
                    completed_at = time.monotonic()
                    total_records.append(result)
                    period_records.append(result)
                    rolling_records.append((completed_at, result))

    except KeyboardInterrupt:
        print("\nStopping after Ctrl+C ...")

    elapsed = time.monotonic() - started
    print("\n" + "=" * 72)
    print_stats("overall", total_records, elapsed)
    print(f"Runtime: {elapsed / 3600:.2f} hours")
    print("Check Grafana at http://localhost:3000 for the changing traffic pattern")
    print("=" * 72)


if __name__ == "__main__":
    main()
