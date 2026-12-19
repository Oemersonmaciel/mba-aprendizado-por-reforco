import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.rl_engine import (
    build_calibration,
    extract_policy_table,
    load_datasets,
    resumir_segmento,
    run_full_simulation,
)

st.set_page_config(
    page_title="Datacorp AI Lab — Otimização Google Ads com RL",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_base_data():
    df_diario, df_horario = load_datasets()
    calibracao = build_calibration(df_diario, df_horario)
    return df_diario, df_horario, calibracao


@st.cache_data(show_spinner="Treinando agentes de Aprendizado por Reforço (Q-Learning & SARSA)...")
def get_simulation_results(orcamento_mensal: float, valor_lead: float, n_episodios: int):
    _, _, calibracao = get_base_data()
    return run_full_simulation(
        calibracao,
        orcamento_mensal=orcamento_mensal,
        valor_lead=valor_lead,
        n_episodios_treino=n_episodios,
        n_episodios_teste=200,
    )


df_diario, df_horario, calibracao = get_base_data()

# ==================== SIDEBAR (TEMA + SIMULADOR EXECUTIVO) ====================
with st.sidebar:
    modo_tema = st.radio(
        "🎨 Aparência do Dashboard",
        options=["🌙 Dark Mode", "☀️ Light Mode"],
        index=0,
        horizontal=True,
    )
    is_dark = modo_tema.startswith("🌙")
    st.divider()

    st.markdown("### ⚙️ Simulador de Cenários")
    st.caption("Ajuste os parâmetros de negócio da Datacorp S/A para simular o impacto do modelo em tempo real.")

    orcamento_mensal = st.slider(
        "Orçamento Mensal (R$)",
        min_value=1000,
        max_value=5000,
        value=1800,
        step=200,
        help="Verba disponível para a campanha de Google Ads Search no ciclo de 30 dias ativos.",
    )
    valor_lead = st.slider(
        "Valor Econômico do Lead (R$)",
        min_value=20,
        max_value=60,
        value=30,
        step=5,
        help="Receita/margem esperada por lead gerado. Valores maiores priorizam volume; menores priorizam CPL mínimo.",
    )
    meta_cpl = st.slider(
        "Meta de CPL (R$)",
        min_value=10.0,
        max_value=25.0,
        value=15.0,
        step=0.5,
    )
    n_episodios = st.select_slider(
        "Episódios de Treinamento RL",
        options=[2000, 3000, 5000, 6000],
        value=3000,
    )

    st.divider()
    st.markdown("**Enquadramento do Projeto**")
    st.markdown(
        "- **Empresa:** Datacorp S/A\n"
        "- **Canal:** Google Ads Search\n"
        "- **Objetivo:** Geração de Leads (CPL/CPC)\n"
        "- **Base:** 01/11 a 19/12/2026 (anonimizada)\n"
        "- **Algoritmos:** Q-Learning & SARSA"
    )

# Estilo visual dinâmico (Dark Mode / Light Mode sincronizado com gráficos Plotly)
if is_dark:
    bg_app = "#0b1120"
    bg_sidebar = "#111827"
    bg_card = "#1e293b"
    border_card = "#334155"
    text_main = "#f1f5f9"
    text_muted = "#94a3b8"
    alert_bg = "#1e293b"
    alert_border = "#3b82f6"
    alert_text = "#e2e8f0"
    delta_bg = "rgba(16, 185, 129, 0.18)"
    delta_text = "#6ee7b7"
    pio.templates.default = "plotly_dark"
else:
    bg_app = "#f8fafc"
    bg_sidebar = "#ffffff"
    bg_card = "#ffffff"
    border_card = "#cbd5e1"
    text_main = "#0f172a"
    text_muted = "#475569"
    alert_bg = "#eff6ff"
    alert_border = "#3b82f6"
    alert_text = "#1e3a8a"
    delta_bg = "#dcfce7"
    delta_text = "#166534"
    pio.templates.default = "plotly_white"

st.markdown(
    f"""
    <style>
        header[data-testid="stHeader"] {{
            background-color: {bg_app};
        }}
        .stApp {{
            background-color: {bg_app};
            color: {text_main};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_card};
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li {{
            color: {text_main};
        }}
        .stApp [data-testid="stCaptionContainer"] p {{
            color: {text_muted} !important;
        }}
        .block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; }}
        div[data-testid="stMetric"] {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-radius: 10px;
            padding: 14px 16px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {text_muted} !important;
            font-weight: 500;
        }}
        div[data-testid="stMetricValue"] {{
            color: {text_main} !important;
        }}
        div[data-testid="stMetricDelta"] {{
            background-color: {delta_bg} !important;
            color: {delta_text} !important;
            border-radius: 999px;
            padding: 2px 8px;
        }}
        div[data-testid="stMetricDelta"] * {{
            color: {delta_text} !important;
        }}
        .callout-info {{
            background-color: {alert_bg};
            border-left: 4px solid #3b82f6;
            border: 1px solid {border_card};
            border-left-width: 4px;
            border-left-color: #3b82f6;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 0.6rem 0 1rem 0;
            color: {alert_text};
            font-size: 0.95rem;
            line-height: 1.5;
        }}
        .callout-success {{
            background-color: {"#064e3b" if is_dark else "#ecfdf5"};
            border: 1px solid {"#059669" if is_dark else "#a7f3d0"};
            border-left: 4px solid #10b981;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 0.5rem 0 0.85rem 0;
            color: {"#d1fae5" if is_dark else "#065f46"};
            font-size: 0.93rem;
            line-height: 1.5;
        }}
        .callout-info strong, .callout-success strong {{
            color: inherit !important;
        }}
        .proposal-banner {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }}
        .proposal-banner h1 {{ color: #ffffff !important; margin: 0; font-size: 1.65rem; }}
        .proposal-banner p {{ color: #cbd5e1 !important; margin: 0.35rem 0 0 0; font-size: 0.96rem; }}
        .pill {{
            display: inline-block;
            background: rgba(255,255,255,0.14);
            color: #e2e8f0;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            margin-right: 0.4rem;
            margin-top: 0.6rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

df_comp, Q_ql, Q_sarsa, hist_ql, hist_sarsa = get_simulation_results(
    float(orcamento_mensal), float(valor_lead), int(n_episodios)
)

base_row = df_comp.loc["1. Operação Atual (Baseline)"]
ql_row = df_comp.loc["5. Agente RL — Q-Learning"]
sarsa_row = df_comp.loc["4. Agente RL — SARSA"]
heur_row = df_comp.loc["3. Heurística Avançada"]

# ==================== CABEÇALHO EXECUTIVO ====================
st.markdown(
    f"""
    <div class="proposal-banner">
        <h1>📊 Datacorp AI Lab — Proposta de Otimização Google Ads com Aprendizado por Reforço</h1>
        <p>Automação inteligente de lances por dia, turno e dispositivo para reduzir CPL/CPC e maximizar retorno líquido sobre a verba de mídia.</p>
        <span class="pill">Canal: Google Ads Search</span>
        <span class="pill">Objetivo: Geração de Leads (CPL ≤ R$ {meta_cpl:.2f})</span>
        <span class="pill">Verba Simulada: R$ {orcamento_mensal:,.0f}/mês</span>
        <span class="pill">Valor do Lead: R$ {valor_lead:.0f}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================== ABAS ====================
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Resumo Executivo (Proposta)",
    "🔍 2. Diagnóstico da Conta Atual",
    "🤖 3. Política Aprendida pelo Modelo",
    "🗺️ 4. Plano de Ação & Otimizações",
])

# -------------------- ABA 1: RESUMO EXECUTIVO --------------------
with tab1:
    economia_mensal = base_row["custo_medio"] - ql_row["custo_medio"]
    economia_anual = economia_mensal * 12
    ganho_liq_mensal = ql_row["recompensa_media"] - base_row["recompensa_media"]
    ganho_liq_anual = ganho_liq_mensal * 12

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Retorno Líquido Mensal (Q-Learning)",
        f"R$ {ql_row['recompensa_media']:,.2f}",
        f"{ql_row['ganho_recompensa_pct']:+.1f}% vs. Atual (+R$ {ganho_liq_mensal:,.0f}/mês)",
    )
    c2.metric(
        "CPL Médio (Custo por Lead)",
        f"R$ {ql_row['cpl_medio']:.2f}",
        f"{-ql_row['reducao_cpl_pct']:+.1f}% vs. Atual (R$ {base_row['cpl_medio']:.2f})",
        delta_color="inverse",
    )
    c3.metric(
        "CPC Médio (Custo por Clique)",
        f"R$ {ql_row['cpc_medio']:.2f}",
        f"{100 * (ql_row['cpc_medio'] - base_row['cpc_medio']) / base_row['cpc_medio']:+.1f}% vs. Atual (R$ {base_row['cpc_medio']:.2f})",
        delta_color="inverse",
    )
    c4.metric(
        "Economia de Verba Projetada",
        f"R$ {economia_mensal:,.2f} / mês",
        f"~R$ {economia_anual:,.0f} / ano livres para reinvestir",
    )

    st.markdown(
        f"""
        <div class="callout-info">
            <strong>Resumo para a Diretoria:</strong> Aplicando o agente <strong>Q-Learning</strong> sobre o orçamento de
            <strong>R$ {orcamento_mensal:,.0f}/mês</strong>, a Datacorp reduz o CPL de <strong>R$ {base_row['cpl_medio']:.2f}</strong>
            para <strong>R$ {ql_row['cpl_medio']:.2f}</strong> (<strong>-{ql_row['reducao_cpl_pct']:.1f}%</strong>,
            {'abaixo' if ql_row['cpl_medio'] <= meta_cpl else 'próximo'} da meta de R$ {meta_cpl:.2f}) e eleva o retorno líquido mensal em
            <strong>+R$ {ganho_liq_mensal:,.2f}</strong> (~<strong>R$ {ganho_liq_anual:,.0f}/ano</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_g1, col_g2, col_g3 = st.columns(3)
    df_plot = df_comp.reset_index().rename(columns={"index": "Estratégia"})
    nomes_curtos = [
        "Operação Atual",
        "Regra Simples",
        "Heurística Avançada",
        "RL — SARSA",
        "RL — Q-Learning",
    ]
    df_plot["Curto"] = nomes_curtos
    cores = ["#94a3b8", "#60a5fa", "#3b82f6", "#f59e0b", "#10b981"]

    with col_g1:
        fig_rew = px.bar(
            df_plot,
            x="Curto",
            y="recompensa_media",
            text=df_plot["recompensa_media"].map(lambda v: f"R$ {v:,.0f}"),
            color="Curto",
            color_discrete_sequence=cores,
            title="Retorno Líquido Médio (R$/mês)",
        )
        fig_rew.update_layout(showlegend=False, xaxis_title="", yaxis_title="R$ / mês", height=360)
        fig_rew.update_traces(textposition="outside")
        st.plotly_chart(fig_rew, width="stretch", theme=None)

    with col_g2:
        fig_cpl = px.bar(
            df_plot,
            x="Curto",
            y="cpl_medio",
            text=df_plot["cpl_medio"].map(lambda v: f"R$ {v:.2f}"),
            color="Curto",
            color_discrete_sequence=cores,
            title="CPL Médio (R$) — Menor é Melhor",
        )
        fig_cpl.add_hline(
            y=meta_cpl,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Meta CPL (R$ {meta_cpl:.2f})",
            annotation_position="top left",
            annotation_yshift=10,
        )
        fig_cpl.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_title="CPL (R$)",
            yaxis_range=[0, max(df_plot["cpl_medio"].max(), meta_cpl) * 1.25],
            height=360,
        )
        fig_cpl.update_traces(textposition="outside")
        st.plotly_chart(fig_cpl, width="stretch", theme=None)

    with col_g3:
        fig_conv = px.bar(
            df_plot,
            x="Curto",
            y="conversoes_medias",
            text=df_plot["conversoes_medias"].map(lambda v: f"{v:.1f}"),
            color="Curto",
            color_discrete_sequence=cores,
            title="Conversões Médias / Mês",
        )
        fig_conv.update_layout(showlegend=False, xaxis_title="", yaxis_title="Leads / mês", height=360)
        fig_conv.update_traces(textposition="outside")
        st.plotly_chart(fig_conv, width="stretch", theme=None)

    st.markdown("#### Comparativo Completo (Média de 200 Ciclos Mensais Simulados)")
    tabela_show = df_comp[
        [
            "recompensa_media",
            "conversoes_medias",
            "custo_medio",
            "cpc_medio",
            "cpl_medio",
            "reducao_cpl_pct",
            "ganho_recompensa_pct",
            "economia_mensal_brl",
        ]
    ].rename(
        columns={
            "recompensa_media": "Retorno Líquido (R$)",
            "conversoes_medias": "Conversões / mês",
            "custo_medio": "Custo Médio (R$)",
            "cpc_medio": "CPC Médio (R$)",
            "cpl_medio": "CPL Médio (R$)",
            "reducao_cpl_pct": "Redução CPL (%)",
            "ganho_recompensa_pct": "Ganho Retorno (%)",
            "economia_mensal_brl": "Economia / mês (R$)",
        }
    )
    st.dataframe(
        tabela_show.style.format(
            {
                "Retorno Líquido (R$)": "R$ {:,.2f}",
                "Conversões / mês": "{:.1f}",
                "Custo Médio (R$)": "R$ {:,.2f}",
                "CPC Médio (R$)": "R$ {:.2f}",
                "CPL Médio (R$)": "R$ {:.2f}",
                "Redução CPL (%)": "{:+.1f}%",
                "Ganho Retorno (%)": "{:+.1f}%",
                "Economia / mês (R$)": "R$ {:+,.2f}",
            }
        ),
        width="stretch",
    )

# -------------------- ABA 2: DIAGNÓSTICO DA CONTA ATUAL --------------------
with tab2:
    st.markdown("### Onde a Datacorp está perdendo eficiência hoje (Dados Reais Anonimizados)")
    st.caption("Período analisado: 01/11/2026 a 19/12/2026 (38 dias com veiculação em Google Ads Search).")

    tot_imp = int(df_diario["impressoes"].sum())
    tot_cli = int(df_diario["cliques"].sum())
    tot_custo = float(df_diario["custo_brl"].sum())
    tot_conv = float(df_diario["conversoes"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Impressões", f"{tot_imp:,}".replace(",", "."))
    k2.metric("Cliques", f"{tot_cli:,}".replace(",", "."), f"CTR {100 * tot_cli / tot_imp:.2f}%")
    k3.metric("Conversões (Leads)", f"{int(tot_conv)}", f"CVR {100 * tot_conv / tot_cli:.1f}%")
    k4.metric("CPC Histórico", f"R$ {tot_custo / tot_cli:.2f}")
    k5.metric("CPL Histórico", f"R$ {tot_custo / tot_conv:.2f}")

    res_disp = resumir_segmento(df_diario, "dispositivo").reset_index()
    res_turno = resumir_segmento(df_horario, "turno").reset_index()
    res_dow = (
        resumir_segmento(df_diario, "dia_semana")
        .reindex(["segunda", "terca", "quarta", "quinta", "sexta", "sabado"])
        .reset_index()
    )
    res_hora = resumir_segmento(df_horario, "hora").reset_index()
    res_grupo = resumir_segmento(df_diario, "grupo_anuncio").reset_index()

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig_dow = px.bar(
            res_dow,
            x="dia_semana",
            y="cpl_brl",
            text=res_dow["cpl_brl"].map(lambda v: f"R$ {v:.2f}"),
            color=res_dow["cpl_brl"].map(lambda v: "Crítico (> R$ 25)" if v > 25 else "Saudável / Regular"),
            color_discrete_map={"Crítico (> R$ 25)": "#ef4444", "Saudável / Regular": "#3b82f6"},
            title="CPL (R$) por Dia da Semana — Sábado é 2,5× mais caro",
        )
        fig_dow.add_hline(y=tot_custo / tot_conv, line_dash="dash", line_color="#334155")
        fig_dow.update_layout(xaxis_title="", yaxis_title="CPL (R$)", legend_title="", height=360)
        fig_dow.update_traces(textposition="outside")
        st.plotly_chart(fig_dow, width="stretch", theme=None)

    with r1c2:
        fig_turno = px.bar(
            res_turno,
            x="turno",
            y="cpl_brl",
            text=res_turno.apply(lambda r: f"R$ {r['cpl_brl']:.2f} ({int(r['conversoes'])} leads)", axis=1),
            color=res_turno["cpl_brl"].map(lambda v: "Caro" if v > 17 else "Eficiente"),
            color_discrete_map={"Caro": "#f97316", "Eficiente": "#10b981"},
            title="CPL (R$) por Turno — Tarde e Noite superam Manhã",
        )
        fig_turno.add_hline(y=tot_custo / tot_conv, line_dash="dash", line_color="#334155")
        fig_turno.update_layout(xaxis_title="", yaxis_title="CPL (R$)", legend_title="", height=360)
        fig_turno.update_traces(textposition="outside")
        st.plotly_chart(fig_turno, width="stretch", theme=None)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig_disp = px.bar(
            res_disp,
            x="dispositivo",
            y="cvr_pct",
            text=res_disp.apply(
                lambda r: f"CVR {r['cvr_pct']:.1f}% | "
                + (f"CPL R$ {r['cpl_brl']:.2f}" if pd.notna(r["cpl_brl"]) else "0 conv."),
                axis=1,
            ),
            color="dispositivo",
            color_discrete_map={"desktop": "#10b981", "mobile": "#3b82f6", "tablet": "#ef4444"},
            title="Taxa de Conversão (%) e CPL por Dispositivo",
        )
        fig_disp.update_layout(showlegend=False, xaxis_title="", yaxis_title="Taxa de Conversão (%)", height=360)
        fig_disp.update_traces(textposition="outside")
        st.plotly_chart(fig_disp, width="stretch", theme=None)

    with r2c2:
        fig_h = go.Figure()
        fig_h.add_trace(
            go.Bar(
                x=res_hora["hora"],
                y=res_hora["conversoes"],
                name="Conversões",
                marker_color="#10b981",
                opacity=0.75,
            )
        )
        fig_h.add_trace(
            go.Scatter(
                x=res_hora["hora"],
                y=res_hora["cpc_brl"],
                name="CPC Médio (R$)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#f97316", width=2.5),
            )
        )
        fig_h.update_layout(
            title="Conversões vs. CPC Médio por Hora do Dia (6h–21h)",
            xaxis=dict(title="Hora do Dia", dtick=1),
            yaxis=dict(title="Conversões"),
            yaxis2=dict(title="CPC Médio (R$)", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=360,
        )
        st.plotly_chart(fig_h, width="stretch", theme=None)

    st.markdown("#### Performance por Grupo de Anúncios")
    st.dataframe(res_grupo, width="stretch")

# -------------------- ABA 3: POLÍTICA APRENDIDA PELO MODELO --------------------
with tab3:
    st.markdown("### Como o Agente Q-Learning Decide em Cada Contexto")
    st.caption(
        "Sem receber nenhuma regra manual, o agente aprendeu qual multiplicador de lance aplicar em cada combinação de dia, turno, dispositivo e orçamento restante."
    )

    budget_opt = st.radio(
        "Nível de Orçamento Restante no Mês:",
        options=[2, 1, 0],
        format_func=lambda b: {
            2: "🟢 Orçamento Saudável (> 60% restante)",
            1: "🟡 Orçamento Intermediário (20% a 60% restante)",
            0: "🔴 Orçamento Baixo (≤ 20% restante)",
        }[b],
        horizontal=True,
    )

    piv_mult, piv_lbl = extract_policy_table(Q_ql, budget_bin=budget_opt)

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=piv_mult.values,
            x=piv_mult.columns.tolist(),
            y=piv_mult.index.tolist(),
            text=piv_lbl.values,
            texttemplate="%{text}",
            textfont={"size": 12, "color": "#0f172a"},
            colorscale="RdYlGn",
            zmin=0.0,
            zmax=1.30,
            colorbar=dict(title="Multiplicador"),
        )
    )
    fig_hm.update_layout(
        title="Mapa de Decisão do Q-Learning (Ação Ótima por Contexto × Dispositivo)",
        height=430,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_hm, width="stretch", theme=None)

    st.markdown("#### Convergência do Treinamento (Q-Learning vs. SARSA)")
    w = 100
    ep_idx = np.arange(1, len(hist_ql["recompensa"]) + 1)
    ql_rew_mm = pd.Series(hist_ql["recompensa"]).rolling(w, min_periods=1).mean()
    sarsa_rew_mm = pd.Series(hist_sarsa["recompensa"]).rolling(w, min_periods=1).mean()
    ql_cpl_mm = pd.Series(hist_ql["cpl"]).rolling(w, min_periods=1).mean()
    sarsa_cpl_mm = pd.Series(hist_sarsa["cpl"]).rolling(w, min_periods=1).mean()

    tc1, tc2 = st.columns(2)
    with tc1:
        fig_tr1 = go.Figure()
        fig_tr1.add_trace(go.Scatter(x=ep_idx, y=ql_rew_mm, name="Q-Learning", line=dict(color="#10b981", width=2)))
        fig_tr1.add_trace(go.Scatter(x=ep_idx, y=sarsa_rew_mm, name="SARSA", line=dict(color="#f59e0b", width=2)))
        fig_tr1.add_hline(
            y=base_row["recompensa_media"],
            line_dash="dash",
            line_color="#64748b",
            annotation_text="Baseline Atual",
        )
        fig_tr1.update_layout(
            title="Evolução da Recompensa Líquida (Média Móvel 100 eps)",
            xaxis_title="Episódio",
            yaxis_title="Recompensa (R$)",
            height=340,
        )
        st.plotly_chart(fig_tr1, width="stretch", theme=None)

    with tc2:
        fig_tr2 = go.Figure()
        fig_tr2.add_trace(go.Scatter(x=ep_idx, y=ql_cpl_mm, name="Q-Learning", line=dict(color="#10b981", width=2)))
        fig_tr2.add_trace(go.Scatter(x=ep_idx, y=sarsa_cpl_mm, name="SARSA", line=dict(color="#f59e0b", width=2)))
        fig_tr2.add_hline(
            y=base_row["cpl_medio"],
            line_dash="dash",
            line_color="#64748b",
            annotation_text="Baseline Atual",
        )
        fig_tr2.update_layout(
            title="Evolução do CPL Médio (Média Móvel 100 eps)",
            xaxis_title="Episódio",
            yaxis_title="CPL (R$)",
            height=340,
        )
        st.plotly_chart(fig_tr2, width="stretch", theme=None)

# -------------------- ABA 4: PLANO DE AÇÃO & OTIMIZAÇÕES --------------------
with tab4:
    st.markdown("### Roadmap de Implantação e Otimizações Recomendadas")

    p1, p2 = st.columns(2)
    with p1:
        st.markdown("#### ⚡ Curto Prazo — Quick Wins (Semana 1 a 4)")
        st.markdown(
            '<div class="callout-success">'
            "<strong>1. Programação de Anúncios (Ad Schedule)</strong><br>"
            "Pausar ou reduzir lances aos <strong>sábados</strong> (CPL R$ 42,78) e reduzir na <strong>manhã (6h–11h)</strong> (CPL R$ 22,93), "
            "concentrando orçamento na <strong>tarde (12h–17h)</strong> e <strong>noite (18h–21h)</strong>."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="callout-success">'
            "<strong>2. Ajuste de Lance por Dispositivo</strong><br>"
            "Aplicar ajuste negativo severo/negativação em <strong>tablet</strong> (0 conversões) e ajuste positivo em <strong>desktop</strong> "
            "(taxa de conversão de 58,1% e CPL de R$ 14,07)."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="callout-success">'
            f"<strong>3. Reinvestimento da Economia (~R$ {economia_mensal:,.0f}/mês)</strong><br>"
            "Redirecionar a verba poupada pelo Q-Learning para escalar os grupos de nicho (<code>Grupo_C_Nicho</code> e <code>Grupo_D_Complementar</code>) "
            "ou ativar uma campanha dedicada de <strong>Remarketing</strong>."
            "</div>",
            unsafe_allow_html=True,
        )

    with p2:
        st.markdown("#### 🚀 Médio Prazo — Evolução de Mídia & IA (Meses 2 a 6)")
        st.markdown(
            '<div class="callout-info">'
            "<strong>4. Otimização de Landing Page Mobile (CRO)</strong><br>"
            "<code>mobile</code> traz <strong>89% dos cliques</strong>, mas converte bem menos que <code>desktop</code> (36,1% vs. 58,1%). "
            "Melhorar velocidade, formulário curto e botão de WhatsApp mobile destrava forte queda adicional no CPL."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="callout-info">'
            "<strong>5. Validação Segura via Google Ads Experiments (Teste A/B)</strong><br>"
            "Aplicar a política aprendida em <strong>50% do tráfego por 30 dias</strong> contra a configuração atual antes do rollout 100%."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="callout-info">'
            "<strong>6. Offline Conversion Import (OCI) + Evolução para DQN / Offline RL</strong><br>"
            "Integrar leads qualificados (SQL/vendas) do CRM como sinal de recompensa e, com 6–12 meses de histórico, "
            "evoluir de Q-Learning tabular para <strong>Deep Q-Network (DQN)</strong> ou <strong>Contextual Bandits</strong>."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Matriz Executiva de Priorização")
    df_roadmap = pd.DataFrame(
        [
            {"Ação": "Ajuste de Ad Schedule (pausar/reduzir Sábado e Manhã)", "Origem": "Agente RL (Q-Learning)", "Esforço": "Baixo", "Impacto no CPL": "Alto", "Prazo": "Imediato"},
            {"Ação": "Negativar Tablet e priorizar Desktop", "Origem": "Agente RL + EDA", "Esforço": "Baixo", "Impacto no CPL": "Médio-Alto", "Prazo": "Imediato"},
            {"Ação": "Higiene semanal de Termos de Pesquisa", "Origem": "Gestão de Mídia", "Esforço": "Baixo", "Impacto no CPL": "Médio", "Prazo": "Contínuo"},
            {"Ação": "CRO de Landing Page Mobile", "Origem": "Diagnóstico EDA", "Esforço": "Médio", "Impacto no CPL": "Alto", "Prazo": "30–60 dias"},
            {"Ação": "Teste A/B via Google Ads Experiments (50/50)", "Origem": "Governança ML", "Esforço": "Baixo", "Impacto no CPL": "Validação", "Prazo": "30 dias"},
            {"Ação": "Integração CRM (OCI) + Evolução para DQN", "Origem": "Datacorp AI Lab", "Esforço": "Alto", "Impacto no CPL": "Muito Alto", "Prazo": "3–6 meses"},
        ]
    )
    st.dataframe(df_roadmap, width="stretch", hide_index=True)
