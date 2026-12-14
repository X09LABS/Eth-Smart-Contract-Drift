"""Fallback to BigQuery: creation tx and timestamp from the Etherscan V2 API.

Endpoint: module=contract&action=getcontractcreation (up to 5 addresses per call;
documented at https://docs.etherscan.io/api-reference/endpoint/getcontractcreation).
Needs an Etherscan API key in the environment variable ETHERSCAN_API_KEY.

Usage:
    python fetch_creation_times_etherscan.py xspide_addresses.csv creation_times.csv
"""
import csv
import os
import sys
import time

import requests

URL = "https://api.etherscan.io/v2/api"


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def main(inp, out, pause=0.25):
    key = os.environ["ETHERSCAN_API_KEY"]
    with open(inp) as f:
        addrs = [r["address"].strip().lower() for r in csv.DictReader(f)]
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {r["address"] for r in csv.DictReader(f)}
    todo = [a for a in addrs if a not in done]
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, ["address", "creator", "tx_hash", "block_number", "timestamp", "status"])
        if new:
            w.writeheader()
        for batch in chunks(todo, 5):
            params = dict(chainid=1, module="contract", action="getcontractcreation",
                          contractaddresses=",".join(batch), apikey=key)
            for attempt in range(5):
                r = requests.get(URL, params=params, timeout=30)
                js = r.json()
                if js.get("status") == "1" or "No data" in str(js.get("message", "")):
                    break
                time.sleep(2 ** attempt)
            found = {}
            for item in js.get("result") or []:
                if isinstance(item, dict):
                    found[item.get("contractAddress", "").lower()] = item
            for a in batch:
                it = found.get(a, {})
                w.writerow(dict(address=a, creator=it.get("contractCreator", ""),
                                tx_hash=it.get("txHash", ""), block_number=it.get("blockNumber", ""),
                                timestamp=it.get("timestamp", ""), status="ok" if it else "missing"))
            f.flush()
            time.sleep(pause)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
