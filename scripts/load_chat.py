"""Exercise only disposable loopback instances. No external host or database arguments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from scripts.benchmark_chat import environment
from scripts.experiments import read, run_dir, save, source_hash
from scripts.local_instance import instance


def event(client, session, role, text):
    return client.post(
        "/events", json=dict(user_id="local", session_id=session, role=role, text=text)
    ).raise_for_status()


def question(client, session, query, budget):
    return (
        client.post(
            "/compile",
            json=dict(
                user_id="local",
                session_id=session,
                message=query,
                input_budget_tokens=budget,
                max_output_tokens=16,
            ),
        )
        .raise_for_status()
        .json()
    )


def check_canaries(client, budget):
    tokens = [f"Zebra-{700 + i}-Topaz" for i in range(10)]
    for i, t in enumerate(tokens):
        event(client, "isolation" + str(i), "user", "My launch codename is " + t + ".")
    for i, t in enumerate(tokens):
        r = question(client, "isolation" + str(i), "What was my launch codename?", budget)
        assert [x for x in tokens if x in r["compiled_prompt"]] == [t]
        client.post(
            "/v2/memory/delete", json=dict(user_id="local", session_id="isolation" + str(i))
        ).raise_for_status()
        assert (
            t
            not in question(client, "isolation" + str(i), "What was my launch codename?", budget)[
                "compiled_prompt"
            ]
        )


def scaling(client, budget, count):
    result = {}
    session = "scaling"
    for n in range(1, 1001):
        event(
            client,
            session,
            "user",
            "Our launch codename is Periwinkle."
            if n == 1
            else f"Review the packing list for workshop {n}.",
        )
        event(client, session, "assistant", f"Recorded inventory for workshop {n}.")
        if n not in (20, 100, 1000):
            continue
        elapsed = []
        inputs = []
        for i in range(count + 10):
            start = perf_counter()
            d = question(client, session, "What was our launch codename?", budget)
            ms = (perf_counter() - start) * 1000
            assert d["total_input_tokens"] <= budget
            if i >= 10:
                elapsed.append(ms)
                inputs.append(d["total_input_tokens"])
        result[n] = dict(http_ms=elapsed, inputs=inputs)
        print("Compile workload", n, "pairs", len(elapsed), "timed requests", flush=True)
    return result


def batch(client, level, count, budget, tag, stress=False):
    base = [dict(user_id="local", session_id=f"{tag}-{i}") for i in range(count)]
    for i, scope in enumerate(base):
        event(client, scope["session_id"], "user", f"The shipment label is Cedar-{i + 1}.")
        event(client, scope["session_id"], "assistant", "I have noted the label.")

    def submit(i):
        body = dict(
            base[i],
            message="Repeat the shipment label and state what it identifies.",
            input_budget_tokens=budget,
            max_output_tokens=16,
        )
        route = "/chat"
        if stress and i == 0:
            body.pop("max_output_tokens")
            body["message"] = "Give only the shipment label."
            route = "/ui/compare"
        start = perf_counter()
        try:
            response = client.post(route, json=body, headers={"Idempotency-Key": tag + str(i)})
        except httpx.HTTPError:
            return dict(status="transport", elapsed_ms=(perf_counter() - start) * 1000)
        elapsed = (perf_counter() - start) * 1000
        h = response.headers

        def number(k):
            return float(h[k]) if k in h else None

        if response.status_code != 200:
            return dict(status=str(response.status_code), retry="retry-after" in h, elapsed_ms=elapsed)
        result = response.json()
        return dict(
            status="ok",
            elapsed_ms=elapsed,
            queue_ms=number("x-queue-ms"),
            depth=number("x-queue-depth"),
            generation_ms=number("x-llm-call-ms"),
            before_model_ms=number("x-pre-generation-ms"),
            assemble_ms=number("x-compile-ms"),
            trace=result.get("request_id"),
            compare=result.get("comparable") if route == "/ui/compare" else None,
        )

    with ThreadPoolExecutor(level) as pool:
        start = perf_counter()
        rows = list(pool.map(submit, range(count)))
        elapsed = perf_counter() - start
    for i, row in enumerate(rows):
        key = row.pop("trace", None)
        if key:
            d = (
                client.get("/ui/sessions/" + base[i]["session_id"] + "/traces/" + key, params=base[i])
                .raise_for_status()
                .json()
            )
            assert d["count"] <= budget
            row["output"] = d["usage"].get("completion_tokens")
            row["input"] = d["count"]
            row["mode"] = d["usage"].get("mode", "model")
    if stress:
        history = (
            client.get("/ui/sessions/" + base[0]["session_id"], params=base[0]).raise_for_status().json()
        )
        assert len(history) == 2
    return dict(seconds=elapsed, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--isolated", action="store_true", required=True)
    p.add_argument("--run-id", default="local-load-v2")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.count <= 1000 or not set(a.concurrency) <= {1, 2, 4}:
        p.error("Invalid workload")
    root = run_dir(a.run_id)
    env = dict(
        machine=environment(),
        source=source_hash(),
        levels=a.concurrency,
        count=a.count,
        budget=a.budget,
        output_cap=16,
    )
    manifest = root / "load-manifest.json"
    if manifest.exists() and (not a.resume or read(manifest) != env):
        raise ValueError("Use a new run ID")
    save(manifest, env)
    for policy in ("current", "adaptive_v2"):
        path = root / (policy + ".json")
        result = read(path) if path.exists() else {}
        if result.get("done"):
            continue
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / ".isolated").touch()
            with instance(folder, policy) as (client, child, cold):
                result.setdefault("cold_ms", []).append(cold)
                check_canaries(client, a.budget)
                if "scale" not in result:
                    result["scale"] = scaling(client, a.budget, a.count)
                    save(path, result)
                for level in a.concurrency:
                    tag = f"c{level}"
                    if tag in result:
                        continue
                    batch(client, level, 10, a.budget, "warm-" + tag)
                    pilot = batch(client, level, min(20, a.count), a.budget, "pilot-" + tag)
                    if all(row["status"] == "ok" for row in pilot["rows"]) and a.count > 20:
                        rest = batch(client, level, a.count - 20, a.budget, tag)
                        pilot["rows"] += rest["rows"]
                        pilot["seconds"] += rest["seconds"]
                    result[tag] = pilot
                    save(path, result)
                    print(policy, level, len(pilot["rows"]), round(pilot["seconds"], 1), "s", flush=True)
                result["burst"] = batch(client, 8, 8, a.budget, "burst", stress=True)
                result["post"] = batch(client, 1, 1, a.budget, "recovery")
                result["peak"] = client.get("/ui/capacity").json()["peak_waiting"]
                result["done"] = True
                save(path, result)
                print(policy, "done", flush=True)


if __name__ == "__main__":
    main()
