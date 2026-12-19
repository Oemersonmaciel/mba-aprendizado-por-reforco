from pathlib import Path
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_datasets():
    df_diario = pd.read_csv(DATA_DIR / "datacorp_google_ads_diario.csv")
    df_horario = pd.read_csv(DATA_DIR / "datacorp_google_ads_horario.csv")
    df_diario["data"] = pd.to_datetime(df_diario["data"])
    df_horario["data"] = pd.to_datetime(df_horario["data"])
    df_horario["turno"] = pd.cut(
        df_horario["hora"],
        bins=[5, 11, 17, 22],
        labels=["manha", "tarde", "noite"],
    )
    df_diario["tipo_dia"] = np.where(df_diario["dia_semana"] == "sabado", "sabado", "dia_util")
    return df_diario, df_horario


def resumir_segmento(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=False)[["impressoes", "cliques", "custo_brl", "conversoes"]].sum()
    g["ctr_pct"] = np.where(g["impressoes"] > 0, 100 * g["cliques"] / g["impressoes"], 0.0).round(2)
    g["cvr_pct"] = np.where(g["cliques"] > 0, 100 * g["conversoes"] / g["cliques"], 0.0).round(2)
    g["cpc_brl"] = np.where(g["cliques"] > 0, g["custo_brl"] / g["cliques"], np.nan).round(2)
    g["cpl_brl"] = np.where(g["conversoes"] > 0, g["custo_brl"] / g["conversoes"], np.nan).round(2)
    return g


def build_calibration(df_diario: pd.DataFrame, df_horario: pd.DataFrame) -> dict:
    tot_cli = df_diario["cliques"].sum()
    tot_custo = df_diario["custo_brl"].sum()
    tot_conv = df_diario["conversoes"].sum()

    global_cpc = float(tot_custo / tot_cli)
    global_cvr = float(tot_conv / tot_cli)

    res_disp = resumir_segmento(df_diario, "dispositivo")
    res_turno = resumir_segmento(df_horario, "turno")
    res_tipo_dia = resumir_segmento(df_diario, "tipo_dia")
    dias_por_tipo = df_diario.groupby("tipo_dia")["data"].nunique().to_dict()

    return {
        "global_cpc": global_cpc,
        "global_cvr": global_cvr,
        "cli_por_dia_tipo": {
            k: float(res_tipo_dia.loc[k, "cliques"] / dias_por_tipo[k]) for k in res_tipo_dia.index
        },
        "disp_share_cli": (res_disp["cliques"] / tot_cli).to_dict(),
        "disp_cvr_mult": {
            k: float(v / (100 * global_cvr)) if v > 0 else 0.02
            for k, v in res_disp["cvr_pct"].items()
        },
        "disp_cpc_mult": {k: float(v / global_cpc) for k, v in res_disp["cpc_brl"].items()},
        "turno_share_cli": (res_turno["cliques"] / tot_cli).to_dict(),
        "turno_cvr_mult": {k: float(v / (100 * global_cvr)) for k, v in res_turno["cvr_pct"].items()},
        "turno_cpc_mult": {k: float(v / global_cpc) for k, v in res_turno["cpc_brl"].items()},
        "tipo_dia_cvr_mult": {
            k: float(res_tipo_dia.loc[k, "cvr_pct"] / (100 * global_cvr)) for k in res_tipo_dia.index
        },
        "tipo_dia_cpc_mult": {
            k: float(res_tipo_dia.loc[k, "cpc_brl"] / global_cpc) for k in res_tipo_dia.index
        },
    }


class DatacorpAdsEnv(gym.Env):
    """Ambiente Gymnasium calibrado com dados reais anonimizados da Datacorp S/A."""

    metadata = {"render_modes": []}
    TIPOS_DIA = ["dia_util", "sabado"]
    TURNOS = ["manha", "tarde", "noite"]
    DISPOSITIVOS = ["mobile", "desktop", "tablet"]

    ACTION_MEANINGS = [
        "PAUSAR (0%)",
        "LANCE -30%",
        "LANCE -15%",
        "MANTER (0%)",
        "LANCE +15%",
        "LANCE +30%",
    ]
    BID_MULTIPLIERS = [0.0, 0.70, 0.85, 1.00, 1.15, 1.30]

    def __init__(
        self,
        calibracao: dict,
        orcamento_mensal: float = 1800.0,
        valor_lead: float = 30.0,
        n_dias: int = 30,
        seed: int | None = None,
    ):
        super().__init__()
        self.cal = calibracao
        self.orcamento_mensal = float(orcamento_mensal)
        self.valor_lead = float(valor_lead)
        self.n_dias = int(n_dias)

        self.action_space = spaces.Discrete(len(self.BID_MULTIPLIERS))
        self.n_states = 2 * 3 * 3 * 3
        self.observation_space = spaces.Discrete(self.n_states)

        self.schedule = []
        for dia in range(self.n_dias):
            tipo_dia_idx = 1 if (dia % 6 == 5) else 0
            for turno_idx in range(3):
                for disp_idx in range(3):
                    self.schedule.append((tipo_dia_idx, turno_idx, disp_idx))
        self._schedule_len = len(self.schedule)

        # Pré-computação das tabelas empíricas (2 x 3 x 3) para alta velocidade no loop de RL
        self._base_cli = np.zeros((2, 3, 3), dtype=np.float64)
        self._cpc_base = np.zeros((2, 3, 3), dtype=np.float64)
        self._cvr_slot = np.zeros((2, 3, 3), dtype=np.float64)
        for td_i, td in enumerate(self.TIPOS_DIA):
            for tr_i, tr in enumerate(self.TURNOS):
                for dp_i, dp in enumerate(self.DISPOSITIVOS):
                    self._base_cli[td_i, tr_i, dp_i] = (
                        self.cal["cli_por_dia_tipo"][td]
                        * self.cal["turno_share_cli"][tr]
                        * self.cal["disp_share_cli"][dp]
                    )
                    self._cpc_base[td_i, tr_i, dp_i] = (
                        self.cal["global_cpc"]
                        * self.cal["tipo_dia_cpc_mult"][td]
                        * self.cal["turno_cpc_mult"][tr]
                        * self.cal["disp_cpc_mult"][dp]
                    )
                    cvr = (
                        self.cal["global_cvr"]
                        * self.cal["tipo_dia_cvr_mult"][td]
                        * self.cal["turno_cvr_mult"][tr]
                        * self.cal["disp_cvr_mult"][dp]
                    )
                    self._cvr_slot[td_i, tr_i, dp_i] = float(np.clip(cvr, 0.005, 0.85))

        self._mult_pow = np.array([m ** 0.85 if m > 0 else 0.0 for m in self.BID_MULTIPLIERS], dtype=np.float64)
        self._cpc_mult_leilao = np.array([1.0 + 0.90 * (m - 1.0) for m in self.BID_MULTIPLIERS], dtype=np.float64)

        self.rng = np.random.default_rng(seed)
        self._reset_counters()

    def _reset_counters(self):
        self.step_idx = 0
        self.orcamento_restante = self.orcamento_mensal
        self.total_custo = 0.0
        self.total_cliques = 0
        self.total_conversoes = 0

    def _encode_state(self, tipo_dia_idx: int, turno_idx: int, disp_idx: int, orcamento_restante: float) -> int:
        frac = orcamento_restante / self.orcamento_mensal if self.orcamento_mensal > 0 else 0.0
        budget_bin = 0 if frac <= 0.20 else (1 if frac <= 0.60 else 2)
        return ((tipo_dia_idx * 3 + turno_idx) * 3 + disp_idx) * 3 + budget_bin

    def decode_state(self, state_id: int):
        budget_bin = state_id % 3
        tmp = state_id // 3
        disp_idx = tmp % 3
        tmp //= 3
        turno_idx = tmp % 3
        tipo_dia_idx = tmp // 3
        return tipo_dia_idx, turno_idx, disp_idx, budget_bin

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_counters()
        td, tr, dp = self.schedule[0]
        obs = self._encode_state(td, tr, dp, self.orcamento_restante)
        return obs, {"orcamento_restante": self.orcamento_restante}

    def step(self, action: int):
        td_idx, tr_idx, dp_idx = self.schedule[self.step_idx]
        act = int(action)
        custo = 0.0
        cliques = 0
        conversoes = 0

        if act > 0 and self.orcamento_restante > 0.5:
            lambda_cli = self._base_cli[td_idx, tr_idx, dp_idx] * self._mult_pow[act]
            cliques_raw = int(self.rng.poisson(lambda_cli)) if lambda_cli > 0.0 else 0

            if cliques_raw > 0:
                cpc_slot = self._cpc_base[td_idx, tr_idx, dp_idx] * self._cpc_mult_leilao[act] * float(self.rng.normal(1.0, 0.08))
                if cpc_slot < 1.0:
                    cpc_slot = 1.0
                max_cliques_orc = int(self.orcamento_restante // cpc_slot)
                cliques = cliques_raw if cliques_raw <= max_cliques_orc else max_cliques_orc
                if cliques > 0:
                    custo = cliques * cpc_slot
                    conversoes = int(self.rng.binomial(cliques, self._cvr_slot[td_idx, tr_idx, dp_idx]))

        self.orcamento_restante = max(0.0, self.orcamento_restante - custo)
        self.total_custo += custo
        self.total_cliques += cliques
        self.total_conversoes += conversoes

        reward = float(conversoes * self.valor_lead - custo)

        self.step_idx += 1
        terminated = self.step_idx >= self._schedule_len

        if not terminated:
            n_td, n_tr, n_dp = self.schedule[self.step_idx]
            obs = self._encode_state(n_td, n_tr, n_dp, self.orcamento_restante)
        else:
            obs = 0

        return obs, reward, terminated, False, {
            "total_custo": self.total_custo,
            "total_cliques": self.total_cliques,
            "total_conversoes": self.total_conversoes,
        }


def estrategia_simples(obs: int, env: DatacorpAdsEnv) -> int:
    return 3


def estrategia_media(obs: int, env: DatacorpAdsEnv) -> int:
    _, _, disp_idx, _ = env.decode_state(obs)
    if disp_idx == 2:
        return 0
    if disp_idx == 1:
        return 4
    return 3


def estrategia_avancada(obs: int, env: DatacorpAdsEnv) -> int:
    tipo_dia_idx, turno_idx, disp_idx, _ = env.decode_state(obs)
    if disp_idx == 2 or tipo_dia_idx == 1:
        return 0
    if turno_idx == 0:
        return 1 if disp_idx == 0 else 2
    if disp_idx == 1:
        return 5
    return 4 if turno_idx == 1 else 3


def treinar_td(
    calibracao: dict,
    orcamento_mensal: float = 1800.0,
    valor_lead: float = 30.0,
    algoritmo: str = "q_learning",
    n_episodios: int = 5000,
    alpha_inicio: float = 0.15,
    alpha_fim: float = 0.005,
    gamma: float = 0.99,
    eps_inicio: float = 1.0,
    eps_fim: float = 0.02,
    eps_decay: float = 0.9991,
    seed: int = 42,
):
    env = DatacorpAdsEnv(calibracao, orcamento_mensal=orcamento_mensal, valor_lead=valor_lead)
    Q = np.zeros((env.observation_space.n, env.action_space.n), dtype=np.float64)
    rng = np.random.default_rng(seed)

    hist_recompensa = np.empty(n_episodios, dtype=np.float64)
    hist_cpl = np.empty(n_episodios, dtype=np.float64)
    hist_conversoes = np.empty(n_episodios, dtype=np.float64)
    eps = eps_inicio

    def escolher_acao(s, epsilon):
        if rng.random() < epsilon:
            return int(rng.integers(env.action_space.n))
        return int(np.argmax(Q[s]))

    for ep in range(n_episodios):
        alpha = alpha_inicio - (alpha_inicio - alpha_fim) * (ep / max(1, n_episodios - 1))
        s, _ = env.reset(seed=seed + ep)
        a = escolher_acao(s, eps) if algoritmo == "sarsa" else 0
        done = False
        ep_reward = 0.0

        while not done:
            if algoritmo == "q_learning":
                a = escolher_acao(s, eps)
                s_next, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                td_target = r if done else r + gamma * np.max(Q[s_next])
                Q[s, a] += alpha * (td_target - Q[s, a])
                s = s_next
            else:
                s_next, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                a_next = escolher_acao(s_next, eps) if not done else 0
                td_target = r if done else r + gamma * Q[s_next, a_next]
                Q[s, a] += alpha * (td_target - Q[s, a])
                s, a = s_next, a_next

            ep_reward += r

        eps = max(eps_fim, eps * eps_decay)
        hist_recompensa[ep] = ep_reward
        hist_conversoes[ep] = info["total_conversoes"]
        hist_cpl[ep] = info["total_custo"] / info["total_conversoes"] if info["total_conversoes"] > 0 else np.nan

    return Q, {
        "recompensa": hist_recompensa,
        "conversoes": hist_conversoes,
        "cpl": hist_cpl,
    }


def avaliar_politica(
    calibracao: dict,
    policy_fn,
    orcamento_mensal: float = 1800.0,
    valor_lead: float = 30.0,
    n_episodios: int = 200,
    seed_base: int = 1000,
) -> dict:
    recompensas, conversoes, custos, cliques = [], [], [], []
    env = DatacorpAdsEnv(calibracao, orcamento_mensal=orcamento_mensal, valor_lead=valor_lead)
    for ep in range(n_episodios):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action = policy_fn(obs, env)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        recompensas.append(ep_reward)
        conversoes.append(info["total_conversoes"])
        custos.append(info["total_custo"])
        cliques.append(info["total_cliques"])

    custo_medio = float(np.mean(custos))
    conv_medio = float(np.mean(conversoes))
    cli_medio = float(np.mean(cliques))
    return {
        "recompensa_media": float(np.mean(recompensas)),
        "conversoes_medias": conv_medio,
        "cliques_medios": cli_medio,
        "custo_medio": custo_medio,
        "cpc_medio": custo_medio / cli_medio if cli_medio > 0 else np.nan,
        "cpl_medio": custo_medio / conv_medio if conv_medio > 0 else np.nan,
    }


def run_full_simulation(
    calibracao: dict,
    orcamento_mensal: float = 1800.0,
    valor_lead: float = 30.0,
    n_episodios_treino: int = 5000,
    n_episodios_teste: int = 200,
):
    Q_ql, hist_ql = treinar_td(
        calibracao, orcamento_mensal, valor_lead, algoritmo="q_learning", n_episodios=n_episodios_treino
    )
    Q_sarsa, hist_sarsa = treinar_td(
        calibracao, orcamento_mensal, valor_lead, algoritmo="sarsa", n_episodios=n_episodios_treino
    )

    pol_ql = lambda obs, env: int(np.argmax(Q_ql[obs]))
    pol_sarsa = lambda obs, env: int(np.argmax(Q_sarsa[obs]))

    rows = [
        ("1. Operação Atual (Baseline)", avaliar_politica(calibracao, estrategia_simples, orcamento_mensal, valor_lead, n_episodios_teste)),
        ("2. Regra Simples (Dispositivo)", avaliar_politica(calibracao, estrategia_media, orcamento_mensal, valor_lead, n_episodios_teste)),
        ("3. Heurística Avançada", avaliar_politica(calibracao, estrategia_avancada, orcamento_mensal, valor_lead, n_episodios_teste)),
        ("4. Agente RL — SARSA", avaliar_politica(calibracao, pol_sarsa, orcamento_mensal, valor_lead, n_episodios_teste)),
        ("5. Agente RL — Q-Learning", avaliar_politica(calibracao, pol_ql, orcamento_mensal, valor_lead, n_episodios_teste)),
    ]

    df_comp = pd.DataFrame([r[1] for r in rows], index=[r[0] for r in rows])
    base = df_comp.iloc[0]
    df_comp["reducao_cpl_pct"] = 100 * (base["cpl_medio"] - df_comp["cpl_medio"]) / base["cpl_medio"]
    df_comp["ganho_recompensa_pct"] = 100 * (df_comp["recompensa_media"] - base["recompensa_media"]) / abs(base["recompensa_media"])
    df_comp["economia_mensal_brl"] = base["custo_medio"] - df_comp["custo_medio"]

    return df_comp, Q_ql, Q_sarsa, hist_ql, hist_sarsa


def extract_policy_table(Q: np.ndarray, budget_bin: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    td_labels = {"dia_util": "Dia Útil", "sabado": "Sábado"}
    tr_labels = {"manha": "Manhã (6h–11h)", "tarde": "Tarde (12h–17h)", "noite": "Noite (18h–21h)"}
    for td_idx, td in enumerate(DatacorpAdsEnv.TIPOS_DIA):
        for tr_idx, tr in enumerate(DatacorpAdsEnv.TURNOS):
            for dp_idx, dp in enumerate(DatacorpAdsEnv.DISPOSITIVOS):
                s_id = ((td_idx * 3 + tr_idx) * 3 + dp_idx) * 3 + budget_bin
                acao = int(np.argmax(Q[s_id]))
                rows.append({
                    "Contexto": f"{td_labels[td]} | {tr_labels[tr]}",
                    "Dispositivo": dp.capitalize(),
                    "Multiplicador": DatacorpAdsEnv.BID_MULTIPLIERS[acao],
                    "Acao": DatacorpAdsEnv.ACTION_MEANINGS[acao],
                })
    df_pol = pd.DataFrame(rows)
    cols = ["Desktop", "Mobile", "Tablet"]
    piv_mult = df_pol.pivot(index="Contexto", columns="Dispositivo", values="Multiplicador")[cols]
    piv_lbl = df_pol.pivot(index="Contexto", columns="Dispositivo", values="Acao")[cols]
    return piv_mult, piv_lbl
