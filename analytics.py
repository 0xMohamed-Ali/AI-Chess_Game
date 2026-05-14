"""
analytics.py — Plotly charts for the analytics dashboard.
"""
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import List, Dict, Any


_COLORS = {
    "win":  "#22c55e",
    "loss": "#ef4444",
    "draw": "#f59e0b",
    "blue": "#3b82f6",
    "bg":   "rgba(0,0,0,0)",
}


def _base_layout(**kwargs) -> dict:
    return dict(
        paper_bgcolor=_COLORS["bg"],
        plot_bgcolor=_COLORS["bg"],
        font=dict(color="#e2e8f0"),
        margin=dict(l=40, r=20, t=40, b=40),
        **kwargs,
    )


# ── Charts ────────────────────────────────────────────────────────────────────

def result_pie(games: List[Dict[str, Any]]) -> go.Figure:
    """Win / Loss / Draw donut."""
    counts = {"Wins": 0, "Losses": 0, "Draws": 0}
    for g in games:
        r = g.get("result", "")
        if r == "player_win":
            counts["Wins"] += 1
        elif r == "ai_win":
            counts["Losses"] += 1
        else:
            counts["Draws"] += 1

    fig = go.Figure(go.Pie(
        labels=list(counts.keys()),
        values=list(counts.values()),
        hole=0.5,
        marker_colors=[_COLORS["win"], _COLORS["loss"], _COLORS["draw"]],
        textinfo="label+percent",
    ))
    fig.update_layout(**_base_layout(title="Game Results"))
    return fig


def move_time_trend(games: List[Dict[str, Any]]) -> go.Figure:
    """Player vs AI average move time per game."""
    if not games:
        return _empty_fig("No data yet")

    df = pd.DataFrame(games).tail(20)
    df["game_num"] = range(1, len(df) + 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["game_num"], y=df["player_avg_time"],
        name="Player", mode="lines+markers",
        line=dict(color=_COLORS["blue"], width=2),
        marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=df["game_num"], y=df["ai_avg_time"],
        name="AI", mode="lines+markers",
        line=dict(color=_COLORS["loss"], width=2, dash="dot"),
        marker=dict(size=7),
    ))
    fig.update_layout(**_base_layout(
        title="Avg Move Time per Game (seconds)",
        xaxis_title="Game #",
        yaxis_title="Seconds",
    ))
    return fig


def moves_per_game(games: List[Dict[str, Any]]) -> go.Figure:
    """Bar chart of total moves per game."""
    if not games:
        return _empty_fig("No data yet")

    df = pd.DataFrame(games).tail(20)
    df["game_num"] = range(1, len(df) + 1)
    colors = [
        _COLORS["win"] if r == "player_win"
        else _COLORS["loss"] if r == "ai_win"
        else _COLORS["draw"]
        for r in df["result"]
    ]
    fig = go.Figure(go.Bar(
        x=df["game_num"],
        y=df["total_moves"],
        marker_color=colors,
        text=df["result"].str.replace("player_win", "W").str.replace("ai_win", "L").str.replace("draw", "D"),
        textposition="outside",
    ))
    fig.update_layout(**_base_layout(
        title="Moves per Game (green=win, red=loss, amber=draw)",
        xaxis_title="Game #",
        yaxis_title="Total Moves",
    ))
    return fig


def capture_rate_trend(games: List[Dict[str, Any]]) -> go.Figure:
    """Player capture rate over recent games."""
    if not games:
        return _empty_fig("No data yet")

    df = pd.DataFrame(games).tail(20).copy()
    df["game_num"] = range(1, len(df) + 1)
    df["capture_rate"] = df.apply(
        lambda r: r["player_captures"] / max(r["total_moves"] / 2, 1), axis=1
    )

    fig = go.Figure(go.Scatter(
        x=df["game_num"],
        y=df["capture_rate"],
        mode="lines+markers",
        fill="tozeroy",
        line=dict(color=_COLORS["draw"], width=2),
        marker=dict(size=7),
    ))
    fig.update_layout(**_base_layout(
        title="Player Capture Rate (aggression index)",
        xaxis_title="Game #",
        yaxis_title="Captures / Player Moves",
        yaxis=dict(range=[0, 1]),
    ))
    return fig


def ai_depth_trend(games: List[Dict[str, Any]]) -> go.Figure:
    """AI search depth over games — shows the adaptation."""
    if not games:
        return _empty_fig("No data yet")

    df = pd.DataFrame(games).tail(20)
    df["game_num"] = range(1, len(df) + 1)

    fig = go.Figure(go.Scatter(
        x=df["game_num"],
        y=df["ai_depth"],
        mode="lines+markers+text",
        text=df["ai_depth"],
        textposition="top center",
        line=dict(color="#a78bfa", width=2),
        marker=dict(size=8, color="#a78bfa"),
    ))
    fig.update_layout(**_base_layout(
        title="AI Adaptive Depth Over Time",
        xaxis_title="Game #",
        yaxis_title="Search Depth",
        yaxis=dict(range=[0, 7], dtick=1),
    ))
    return fig


def duration_histogram(games: List[Dict[str, Any]]) -> go.Figure:
    """Distribution of game durations."""
    if not games:
        return _empty_fig("No data yet")

    durations = [g["duration_sec"] / 60 for g in games if g.get("duration_sec")]
    fig = go.Figure(go.Histogram(
        x=durations,
        nbinsx=10,
        marker_color=_COLORS["blue"],
        opacity=0.8,
    ))
    fig.update_layout(**_base_layout(
        title="Game Duration Distribution (minutes)",
        xaxis_title="Minutes",
        yaxis_title="Count",
    ))
    return fig


def _empty_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, showarrow=False,
                       font=dict(size=18, color="#94a3b8"), xref="paper", yref="paper")
    fig.update_layout(**_base_layout())
    return fig
