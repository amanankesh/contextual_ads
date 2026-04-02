import argparse
from pathlib import Path
from typing import Any, Dict, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from basic_search_v1 import basic_search, read_yaml
from advanced_search_v1 import advanced_search
from utils.query_config import load_search_queries, repo_root


class E2EState(TypedDict, total=False):
    mode: str
    queries: Dict[str, Any]
    config: Dict[str, Any]
    output_dir: str
    basic_df: pd.DataFrame
    advanced_df: pd.DataFrame
    advanced_threshold: float
    errors: list[str]
    logs: list[str]


def _ensure_state_lists(state: E2EState) -> None:
    if "errors" not in state:
        state["errors"] = []
    if "logs" not in state:
        state["logs"] = []


def _mock_basic_df(movies: list[str]) -> pd.DataFrame:
    rows = []
    for i, movie in enumerate(movies or ["DEMO_MOVIE"]):
        rows.append(
            {
                "movie": movie,
                "start_second": i * 5,
                "end_second": i * 5 + 4,
                "frame_similarity": 0.5,
                "similarity_future_moving_avg": 0.5,
                "description_availability%": 100.0,
                "30min_segment": "seg_0mins-30mins",
                "overlap": False,
            }
        )
    return pd.DataFrame(rows)


def _mock_advanced_df(movies: list[str]) -> pd.DataFrame:
    rows = []
    for i, movie in enumerate(movies or ["DEMO_MOVIE"]):
        rows.append(
            {
                "movie": movie,
                "start_second": i * 10,
                "end_second": i * 10 + 9,
                "overall_weighted_score": 0.55,
                "ideal_match": True,
                "30min_segment": "seg_0mins-30mins",
                "overlap": False,
            }
        )
    return pd.DataFrame(rows)


def load_inputs(state: E2EState) -> E2EState:
    _ensure_state_lists(state)
    queries = load_search_queries()
    cfg = read_yaml(str(repo_root() / queries["pipeline_config"]))
    state["queries"] = queries
    state["config"] = cfg
    state["logs"].append("Loaded query/config files.")
    return state


def run_basic_node(state: E2EState) -> E2EState:
    _ensure_state_lists(state)
    bs = state["queries"]["basic_search"]
    cfg = state["config"]
    movies = bs["movies"]
    try:
        if state["mode"] == "mock":
            raise RuntimeError("Mock mode requested.")
        df, _ = basic_search(
            movies,
            bs["semantic_queries"],
            threshold=float(bs.get("threshold", 0.5)),
            wsize=int(bs.get("wsize", 1)),
            network=cfg["network"],
            media_type=cfg["media_type"],
            language=cfg["language"],
            channel=cfg.get("channel"),
        )
        state["basic_df"] = df
        state["logs"].append(f"Basic search completed with {len(df)} rows.")
    except Exception as exc:
        if state["mode"] == "live":
            raise
        state["errors"].append(f"basic_search live failed: {exc}")
        state["basic_df"] = _mock_basic_df(movies)
        state["logs"].append("Basic search fallback to mock output.")
    return state


def run_advanced_node(state: E2EState) -> E2EState:
    _ensure_state_lists(state)
    adv = state["queries"]["advanced_search"]
    movies = adv["movies"]
    feature_query = {k: v for k, v in (adv.get("feature_query") or {}).items() if v is not None}
    feature_query = feature_query if feature_query else None
    try:
        if state["mode"] == "mock":
            raise RuntimeError("Mock mode requested.")
        df, th = advanced_search(
            movies,
            desc_query=adv.get("desc_query") or "",
            sim_threshold=float(adv.get("sim_threshold", 0.4)),
            feature_query=feature_query,
            wsize=int(adv.get("wsize", 10)),
            network=adv.get("network", "viacom18"),
            media_type=adv.get("media_type", "movies"),
            language=adv.get("language", "hindi"),
            channel=adv.get("channel"),
        )
        if df is None:
            df = pd.DataFrame()
        state["advanced_df"] = df
        state["advanced_threshold"] = float(th)
        state["logs"].append(f"Advanced search completed with {len(df)} rows.")
    except Exception as exc:
        if state["mode"] == "live":
            raise
        state["errors"].append(f"advanced_search live failed: {exc}")
        state["advanced_df"] = _mock_advanced_df(movies)
        state["advanced_threshold"] = 0.5
        state["logs"].append("Advanced search fallback to mock output.")
    return state


def persist_outputs(state: E2EState) -> E2EState:
    _ensure_state_lists(state)
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    basic_path = out_dir / "basic_search_results.xlsx"
    advanced_path = out_dir / "advanced_search_results.xlsx"
    report_path = out_dir / "run_report.txt"

    state["basic_df"].to_excel(basic_path, index=False)
    state["advanced_df"].to_excel(advanced_path, index=False)

    lines = [
        "LangGraph E2E run completed.",
        f"mode={state['mode']}",
        f"basic_rows={len(state['basic_df'])}",
        f"advanced_rows={len(state['advanced_df'])}",
        f"advanced_threshold={state.get('advanced_threshold', 0.0)}",
        "",
        "logs:",
        *[f"- {x}" for x in state["logs"]],
    ]
    if state["errors"]:
        lines.extend(["", "errors:", *[f"- {e}" for e in state["errors"]]])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    state["logs"].append(f"Wrote outputs to {out_dir}")
    return state


def build_graph():
    graph = StateGraph(E2EState)
    graph.add_node("load_inputs", load_inputs)
    graph.add_node("run_basic", run_basic_node)
    graph.add_node("run_advanced", run_advanced_node)
    graph.add_node("persist_outputs", persist_outputs)
    graph.set_entry_point("load_inputs")
    graph.add_edge("load_inputs", "run_basic")
    graph.add_edge("run_basic", "run_advanced")
    graph.add_edge("run_advanced", "persist_outputs")
    graph.add_edge("persist_outputs", END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end search flow via LangGraph.")
    parser.add_argument("--mode", choices=["auto", "live", "mock"], default="auto")
    parser.add_argument("--output-dir", default="outputs/e2e")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "live"

    app = build_graph()
    state: E2EState = {"mode": mode, "output_dir": args.output_dir}
    try:
        final_state = app.invoke(state)
    except Exception as exc:
        # Auto mode fallback: rerun in mock if live infrastructure is unavailable.
        if args.mode != "auto":
            raise
        final_state = app.invoke(
            {
                "mode": "mock",
                "output_dir": args.output_dir,
                "errors": [f"live_run_failed: {exc}"],
                "logs": ["Auto mode fallback from live to mock."],
            }
        )

    print("DONE")
    print(f"basic_rows={len(final_state['basic_df'])}")
    print(f"advanced_rows={len(final_state['advanced_df'])}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
