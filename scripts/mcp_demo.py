"""Talk to the MCP server the way an agent would: list tools, list documents, search.

    python scripts/mcp_demo.py "21700 cell" "stainless screw"
    python scripts/mcp_demo.py --url http://localhost:8765/mcp --token $ADL_MCP_TOKEN "o-ring"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _rows(result) -> list | dict:
    data = result.structuredContent
    return data.get("result", data) if isinstance(data, dict) else data


async def demo(session: ClientSession, queries: list[str], assembly: str = "BP-7") -> None:
    await session.initialize()
    tools = (await session.list_tools()).tools
    print("tools:", ", ".join(t.name for t in tools))

    docs = _rows(await session.call_tool("list_documents", {}))
    print(f"\n{len(docs)} document(s):")
    for d in docs:
        print(f"  {d['id']}  {d['status']:<10} {d.get('part_count', 0):>4} parts  {d['filename']}")

    for q in queries:
        hits = _rows(await session.call_tool("search_parts", {"query": q, "limit": 5}))
        print(f"\nsearch_parts({q!r}) -> {len(hits)} hit(s)")
        for h in hits:
            where = f"p.{h['page']}" if "page" in h else h.get("locator", "")
            print(f"  {h.get('part_number', '—'):<20} {h['name'][:45]:<45} {h['filename']} {where}  [{', '.join(h.get('matched_on', []))}]")
        if hits:
            part = _rows(await session.call_tool("get_part", {"part_id": hits[0]["id"]}))
            print("  top hit in full:", json.dumps({k: v for k, v in part.items() if v not in (None, "", {})}, ensure_ascii=False)[:400])

    await question(session, assembly)


async def question(session: ClientSession, assembly: str, component: str = "CEL") -> None:
    """'Whose <component> were inside <assembly> when the incident report arrived?'"""
    print(f"\n--- Whose cells were inside {assembly} when the incident report arrived? ---")
    found = _rows(await session.call_tool("find_entities", {"query": assembly}))
    entity = next((e for e in found if e["kind"] == "assembly"), None)
    if entity is None:
        print("  no such assembly yet: ingest the samples first")
        return
    events = _rows(await session.call_tool("timeline", {"entity_id": entity["id"]}))
    for e in events:
        l = e["link"]
        print(f"  {e['date']}  {e['event']:<6} {l['src']['name']} -{l['rel']}-> {l['dst']['name']}")
    reports = [e for e in events if e["link"]["rel"] == "about" and "report" in (e["link"]["filename"] or "")]
    if not reports:
        return
    day = reports[-1]["date"]
    state = _rows(await session.call_tool("walk", {"entity_id": entity["id"], "as_of": day, "rels": ["uses"]}))
    for link in state["links"]:
        if link["dst"]["name"].upper().startswith(component):
            ev = _rows(await session.call_tool("get_evidence", {"link_id": link["id"]}))
            maker = (ev.get("part") or {}).get("manufacturer")
            print(f"\n  On {day}: {link['dst']['name']} (x{link['props'].get('quantity')}), made by {maker}")
            print(f"  evidence: {link['filename']} p.{link['page']}: {link['evidence']}")
            print(f"  recorded {link['recorded_at']} by model {ev['arrival']['model_id']}, prompt {ev['arrival']['prompt_version']}")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queries", nargs="*", default=["21700 cell", "thermistor"])
    ap.add_argument("--url", help="streamable HTTP endpoint; default launches the server over stdio")
    ap.add_argument("--assembly", default="BP-7", help="assembly for the time-travel question")
    ap.add_argument("--token", default=os.environ.get("ADL_MCP_TOKEN"))
    args = ap.parse_args()

    if args.url:
        from mcp.client.streamable_http import streamablehttp_client

        headers = {"Authorization": f"Bearer {args.token}"} if args.token else None
        async with streamablehttp_client(args.url, headers=headers) as (read, write, _), ClientSession(read, write) as s:
            await demo(s, args.queries, args.assembly)
    else:
        params = StdioServerParameters(command=sys.executable, args=["-m", "agentic_data_layer.mcp_server"], env=dict(os.environ))
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await demo(s, args.queries, args.assembly)


if __name__ == "__main__":
    asyncio.run(main())
