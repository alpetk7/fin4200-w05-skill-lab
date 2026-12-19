"""Skill or Luck Lab -- can you tell a skilled fund from a lucky one? A simulation for FIN 4200, Week 5."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from skill import (MKT_RET, MKT_VOL, N_FUNDS, active_returns, draws, estimate_alpha, market_returns, planted_alpha,
                   power, se_alpha, skilled_ids, wealth, years_to_detect)

BLUE, ORANGE, GRAY = "#2563eb", "#ea580c", "#9ca3af"

st.set_page_config(page_title="Skill or Luck Lab", page_icon="🎲", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1rem; max-width: 1400px;}
.takeaway {border-left: 6px solid #ea580c; background:#fff7ed; padding:.7rem 1rem; border-radius:6px; font-size:1.05rem;}
</style>
""",
    unsafe_allow_html=True,
)


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def fresh_seed() -> int:
    return int(np.random.default_rng().integers(1, 999_999))


if "seed" not in st.session_state:
    st.session_state.seed = fresh_seed()


@st.cache_data(show_spinner=False)
def cached_draws(seed: int):
    return draws(seed)


def style(fig: go.Figure, h: int = 340, top: int = 40) -> go.Figure:
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=top, b=10),
                      legend=dict(orientation="h", y=1.12, x=0), font=dict(size=13))
    return fig


def wealth_chart(w_fund: np.ndarray, w_mkt: np.ndarray, years: int, skilled: np.ndarray, reveal: bool) -> go.Figure:
    """Each gray line is one fund's growth of $1 divided by the market's. Above 1 = beating the market."""
    idx = np.arange(0, years * 12 + 1, 12)
    ratio = w_fund[:, idx] / w_mkt[idx]
    x = np.arange(len(idx))
    xs = np.tile(np.append(x, np.nan), ratio.shape[0])
    ys = np.concatenate([np.append(r, np.nan) for r in ratio])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=GRAY, width=0.8), opacity=0.45,
                             name=f"{ratio.shape[0]:,} funds", hoverinfo="skip"))
    if reveal:
        for j, f in enumerate(skilled):
            fig.add_trace(go.Scatter(x=x, y=ratio[f], mode="lines", line=dict(color=ORANGE, width=3),
                                     name="Skilled fund", showlegend=j == 0,
                                     hovertemplate=f"fund {f + 1}: year %{{x}}, %{{y:.2f}}× the market<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=BLUE, dash="dash", width=2), annotation_text="Same as the market",
                  annotation_position="bottom left", annotation_font_color=BLUE)
    fig.update_xaxes(title="Years", dtick=max(1, years // 10))
    lo, hi = float(ratio.min()), float(ratio.max())
    ticks = [t for t in (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 30) if lo / 1.3 <= t <= hi * 1.3]
    fig.update_yaxes(title="Fund's growth of $1 ÷ market's growth of $1", type="log", tickvals=ticks,
                     ticktext=[f"{t:g}" for t in ticks], range=[np.log10(lo / 1.1), np.log10(hi * 1.1)])
    return style(fig, 380, top=50)


def alpha_hist(alpha_hat: np.ndarray, skilled: np.ndarray, true_alpha: float, reveal: bool) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=alpha_hat * 100, nbinsx=40, marker_color=GRAY, name="Estimated alpha of each fund",
                               hovertemplate="alpha %{x:.1f}%: %{y} funds<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=BLUE, dash="dash", width=2), annotation_text="Zero alpha",
                  annotation_position="top left", annotation_font_color=BLUE)
    if reveal:
        fig.add_vline(x=true_alpha * 100, line=dict(color=ORANGE, width=2), annotation_text="True alpha of a skilled fund",
                      annotation_position="top right", annotation_font_color=ORANGE)
        for f in skilled:
            fig.add_trace(go.Scatter(x=[alpha_hat[f] * 100], y=[0], mode="markers", marker=dict(color=ORANGE, size=13, symbol="diamond"),
                                     name="Skilled fund's estimate", showlegend=bool(f == skilled[0]),
                                     hovertemplate="skilled fund: estimated alpha %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Estimated annual alpha (%)", ticksuffix="%")
    fig.update_yaxes(title="Number of funds")
    fig.update_layout(showlegend=reveal, bargap=0.05)
    return style(fig, 380, top=50)


# ---- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎲 Skill or Luck Lab")
    ir = st.slider("Information ratio of a skilled fund", 0.0, 0.6, 0.3, 0.05, format="%.2f",
                   help="Alpha per unit of firm-specific risk: IR = alpha ÷ tracking error. Alpha = IR × tracking error. Zero-skill funds have IR = 0.")
    te = st.slider("Firm-specific risk (tracking error)", 0.02, 0.15, 0.07, 0.01, format="%.2f",
                   help="Annual standard deviation of a fund's return relative to the market. Every fund has it; only skilled funds have alpha.")
    st.metric("True alpha of a skilled fund", pct(planted_alpha(ir, te)),
              help="Information ratio × tracking error. Alpha and tracking error move together, so you set the IR and the risk, and alpha follows.")
    years = st.slider("Years of history", 1, 40, 10, 1)
    k = st.slider("Number of skilled funds", 1, 50, 1, 1, help=f"Out of {N_FUNDS:,} funds. All the others have zero alpha.")
    st.divider()
    code = st.text_input("Market code", value=str(st.session_state.seed),
                         help="Same code = same simulated returns. Share it with a classmate to compare.")
    if code.strip().isdigit() and int(code) != st.session_state.seed:
        st.session_state.seed = int(code)
        st.rerun()
    if st.button("🎲 Simulate new funds", width="stretch"):
        st.session_state.seed = fresh_seed()
        st.rerun()
    with st.expander("How the simulation works"):
        st.markdown(
            f"- {N_FUNDS:,} funds, monthly returns, up to 40 years. Every fund has beta = 1 to the same market "
            f"({pct(MKT_RET, 0)} expected return, {pct(MKT_VOL, 0)} volatility).\n"
            "- Fund return = market return + alpha ÷ 12 + a firm-specific shock. The shock is random luck, drawn separately for each fund.\n"
            "- Most funds have alpha = 0. The skilled fund(s) have the alpha you chose. **You** only see returns, so you must estimate alpha.\n"
            "- Estimated alpha = the average return in excess of the market, annualized. Its standard error is firm-specific risk ÷ √years.\n"
            "- Everything is simulated; nothing here is investment advice."
        )

# ---- Main --------------------------------------------------------------------
st.title("🎲 Skill or Luck Lab")
st.caption("Some funds beat the market. Are they skilled, or lucky?")

st.info(f"**Before you move any slider:** {'one fund' if k == 1 else f'{k} funds'} out of {N_FUNDS:,} {'has' if k == 1 else 'have'} real skill (a true alpha of {pct(planted_alpha(ir, te), 1)} a year). "
        f"All the others are pure luck. After {years} years, can you pick out the skilled fund{'' if k == 1 else 's'} from the record alone? How many years would you need?")

z_mkt, z_fund, order = cached_draws(st.session_state.seed)
skilled = skilled_ids(order, k)
act = active_returns(z_fund, order, k, ir, te, years)
r_mkt = market_returns(z_mkt, years)
alpha_hat, se_hat, t_stat = estimate_alpha(act)
w_fund, w_mkt = wealth(act, r_mkt)
true_alpha = planted_alpha(ir, te)

reveal = st.checkbox("Reveal the skilled fund(s)", value=False, key="reveal",
                     help="Highlights the funds that were given skill. Make your guess first.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Every fund against the market")
    st.plotly_chart(wealth_chart(w_fund, w_mkt, years, skilled, reveal), width="stretch")
    st.caption("A line above 1 means that fund has grown more than the market. Many funds end above 1 by luck alone.")
with c2:
    st.subheader("What each fund's record suggests about its alpha")
    st.plotly_chart(alpha_hist(alpha_hat, skilled, true_alpha, reveal), width="stretch")
    st.caption("Even if no fund had skill, estimated alphas would spread out on both sides of zero.")

looks_skilled = int((t_stat > 2).sum())
need = years_to_detect(ir)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Funds that look skilled (t-stat above 2)", f"{looks_skilled}",
          help="Funds whose estimated alpha is more than 2 standard errors above zero.")
m2.metric("Standard error of estimated alpha", pct(se_alpha(te, years), 2),
          help="Firm-specific risk ÷ √years. It shrinks only as years of history grow.")
m3.metric("Years until skill is clearly visible", "never" if ir == 0 else f"{need:.0f}",
          help="Years until a skilled fund's estimated alpha is expected to be 2 standard errors above zero: (2 ÷ IR)².")
m4.metric("Chance a skilled fund looks skilled now", pct(power(ir, years), 0),
          help="Probability that a skilled fund's t-stat is above 2 after this many years of history.")

st.markdown("#### Play detective: the 10 best records")
order_t = np.argsort(-t_stat)[:10]
rows = [{"Rank": r + 1, "Fund": f"Fund {f + 1}", "Estimated alpha": pct(alpha_hat[f], 1), "t-stat": f"{t_stat[f]:.1f}",
         **({"Truly skilled?": "Yes" if f in skilled else "No, luck"} if reveal else {})}
        for r, f in enumerate(order_t)]
st.dataframe(rows, hide_index=True, width="stretch")
if reveal:
    in_top = int(np.isin(order_t, skilled).sum())
    luck = int(((t_stat > 2) & ~np.isin(np.arange(N_FUNDS), skilled)).sum())
    st.caption(f"{in_top} of the top 10 are truly skilled. Of the {looks_skilled} funds with t-stat above 2, "
               f"{looks_skilled - luck} are skilled and {luck} are just lucky.")

end_f = w_fund[skilled, -1]
if reveal:
    sk_txt = f"The skilled fund{'s' if k > 1 else ''} turned $1 into ${end_f.mean():.2f} against ${w_mkt[-1]:.2f} for the market."
else:
    sk_txt = "Check “Reveal” to see how the skilled fund did."
more = (f"With {years} years of data and firm-specific risk of {pct(te, 0)}, an estimated alpha is only accurate to about "
        f"±{pct(2 * se_alpha(te, years), 1)}.")
st.markdown(
    f"<div class='takeaway'><b>Reading the numbers.</b> {sk_txt} {more} "
    f"Skill takes about <b>{'∞' if ir == 0 else f'{need:.0f}'} years</b> to show up clearly, and about "
    f"{N_FUNDS * 0.023:.0f} of {N_FUNDS:,} zero-skill funds look skilled at any horizon. "
    f"More data points are not more evidence. More years are.</div>",
    unsafe_allow_html=True,
)
st.caption(f"Market code {st.session_state.seed} · simulated data only, not a forecast.")
st.markdown("<div style='text-align:center;color:#6b7280;font-size:.85rem;margin-top:1.5rem'>"
            "FIN4200 Applied Finance Lab | University of Denver</div>", unsafe_allow_html=True)
