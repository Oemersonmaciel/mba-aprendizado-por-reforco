# MBA em Ciência de Dados — Métodos de Aprendizado por Reforço

Repositório do projeto **Datacorp Solutions** da disciplina **Métodos de Aprendizado por Reforço** do MBA em Ciência de Dados da **UNIFOR** (Professor: Ms. Alex Lima).

## Visão Geral do Projeto

Solução de **Aprendizado por Reforço (Q-Learning e SARSA)** aplicada à otimização de lances em campanhas de **Google Ads Search** da **Datacorp S/A**, com foco em **geração de leads (redução de CPL e CPC e maximização de retorno líquido)** sob orçamento mensal fixo de R\$ 1.800,00.

O ambiente customizado (`DatacorpAdsEnv` em `gymnasium`) foi calibrado com dados reais anonimizados do período de **01/11/2026 a 19/12/2026**, seguindo a estrutura didática do notebook de referência *Space Invaders*.

## Principais Resultados (200 Episódios de Teste)

| Política | Recompensa Líquida (R\$) | Conversões / mês | Custo Médio (R\$) | CPC Médio (R\$) | CPL Médio (R\$) | Redução de CPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Estratégia Simples (Baseline) | R\$ 1.327,89 | 104,2 | R\$ 1.797,36 | R\$ 6,60 | R\$ 17,25 | — |
| Estratégia Média (Dispositivo) | R\$ 1.255,04 | 101,8 | R\$ 1.797,91 | R\$ 6,74 | R\$ 17,67 | -2,40% |
| Estratégia Avançada (Heurística) | R\$ 1.606,92 | 112,6 | R\$ 1.770,93 | R\$ 6,58 | R\$ 15,73 | +8,84% |
| Agente RL — SARSA | R\$ 1.604,61 | 100,6 | R\$ 1.414,29 | R\$ 5,68 | R\$ 14,05 | +18,54% |
| **Agente RL — Q-Learning** | **R\$ 1.632,46** | **100,6** | **R\$ 1.386,44** | **R\$ 5,68** | **R\$ 13,78** | **+20,15%** |

## Estrutura do Repositório

- `PROJETO - APRENDIZADO POR REFORÇO.ipynb` — Notebook principal completo e executado (enquadramento de negócio, EDA, `DatacorpAdsEnv`, baselines, Q-Learning, SARSA, gráficos comparativos e recomendações práticas).
- `app.py` — Dashboard executivo em **Streamlit + Plotly** para apresentação da proposta à diretoria da Datacorp S/A (com Simulador de Cenários e alternância Dark/Light Mode).
- `src/rl_engine.py` — Motor reutilizável com o ambiente `DatacorpAdsEnv`, baselines heurísticos, Q-Learning e SARSA.
- `.streamlit/config.toml` — Configuração padrão de tema do dashboard.
- `Space Invaders - Estratégias simples.ipynb` — Notebook de referência fornecido pelo professor.
- `data/datacorp_google_ads_diario.csv` — Dataset anonimizado diário (grupo de anúncios × dispositivo).
- `data/datacorp_google_ads_horario.csv` — Dataset anonimizado horário (dia × hora).
- `requirements.txt` — Dependências Python do projeto.

## Como Executar Localmente

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Executar o dashboard executivo
streamlit run app.py
```
