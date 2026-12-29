"""Ask the sample questions against a running API and append the results to a Markdown file.

    python scripts/run_samples.py --heading "After first sync" --out docs/sample_outputs.md
"""
import argparse
import json
import time

import httpx

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--out", default="docs/sample_outputs.md")
    ap.add_argument("--heading", default="Sample queries")
    ap.add_argument("--admin-token", default="")
    ap.add_argument("--question", action="append", help="ask these instead of the default list")
    ap.add_argument("--filters", default="", help='JSON filters, e.g. \'{"folders": ["Policies"]}\'')
    args = ap.parse_args()

    lines = [f"\n## {args.heading}\n"]
    headers = {"X-Admin-Token": args.admin_token} if args.admin_token else {}
    for q in args.question or QUESTIONS:
        body = {"query": q} | ({"filters": json.loads(args.filters)} if args.filters else {})
        t0 = time.time()
        r = httpx.post(f"{args.api}/ask", json=body, headers=headers, timeout=300)
        r.raise_for_status()
        d = r.json()
        print(f"{q}\n  -> {d['answer']}\n  sources: {d['sources']}\n")
        lines += [
            f"**Q: {q}**" + (f"  \nfilters: `{args.filters}`" if args.filters else "") + "\n",
            "```json",
            json.dumps({"answer": d["answer"], "sources": d["sources"]}, indent=2, ensure_ascii=False),
            "```",
            f"<sub>{time.time() - t0:.1f}s; cited: "
            + ", ".join(f"{c['path']}/{c['file_name']} ({c['section'] or 'no section'})" for c in d["citations"])
            + "</sub>\n",
        ]
    with open(args.out, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
