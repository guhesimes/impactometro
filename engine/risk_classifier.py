"""
Risk Classifier
================
Classifica o risco de cada square afetado pela simulação,
comparando deltas com metas do cluster.
"""

import pandas as pd
import numpy as np


# Limiares de classificação
RISK_LEVELS = {
    "CRITICO": 4,
    "ALTO": 3,
    "MEDIO": 2,
    "BAIXO": 1,
}


def classify_risk(deltas_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifica o risco de cada square afetado.

    Regras:
    - CRITICO: Square fica 100% descoberto OU indicador cai abaixo de 70% da meta
    - ALTO: Indicador cai abaixo da meta
    - MEDIO: Indicador cai mas permanece acima da meta
    - BAIXO: Impacto insignificante (<2pp de queda)

    Args:
        deltas_df: DataFrame com baseline, simulado, deltas e metas

    Returns:
        DataFrame com colunas adicionais:
        - risco_dc, risco_fill_rate, risco_sla35
        - risco_geral (pior dos três)
        - risco_score (numérico para ordenação)
    """
    df = deltas_df.copy()

    if df.empty:
        return df

    # Classificar cada indicador
    df["risco_dc"] = df.apply(
        lambda r: _classify_indicator(
            r.get("dc", 0), r.get("dc_sim", 0),
            r.get("dc_delta", 0), r.get("meta_dc", 0),
            r.get("n_parceiros", 0), is_dc=True
        ), axis=1
    )

    df["risco_fill_rate"] = df.apply(
        lambda r: _classify_indicator(
            r.get("fill_rate", 0), r.get("fill_rate_sim", 0),
            r.get("fill_rate_delta", 0), r.get("meta_fill_rate", 0)
        ), axis=1
    )

    df["risco_sla35"] = df.apply(
        lambda r: _classify_indicator(
            r.get("sla35", 0), r.get("sla35_sim", 0),
            r.get("sla35_delta", 0), r.get("meta_sla35", 0)
        ), axis=1
    )

    # Risco geral = pior dos três
    df["risco_geral"] = df.apply(
        lambda r: _worst_risk(r["risco_dc"], r["risco_fill_rate"], r["risco_sla35"]),
        axis=1
    )

    # Score numérico para ordenação (maior = pior)
    df["risco_score"] = df["risco_geral"].map(RISK_LEVELS).fillna(0)

    # Ordenar por risco (pior primeiro)
    df = df.sort_values("risco_score", ascending=False)

    return df


def _classify_indicator(
    baseline_val: float,
    sim_val: float,
    delta: float,
    meta: float,
    n_parceiros: float = 1,
    is_dc: bool = False
) -> str:
    """
    Classifica risco de um indicador individual.

    Args:
        baseline_val: Valor baseline
        sim_val: Valor simulado
        delta: Delta (sim - baseline)
        meta: Meta do cluster
        n_parceiros: Número de parceiros (apenas para DC)
        is_dc: Se é o indicador DC

    Returns:
        Nível de risco: CRITICO, ALTO, MEDIO, BAIXO
    """
    # Se DC e square fica sem parceiros → CRITICO
    if is_dc and sim_val == 0 and n_parceiros <= 1:
        return "CRITICO"

    # Se não houve queda
    if delta >= 0:
        return "BAIXO"

    # Queda insignificante (<2pp)
    if abs(delta) < 0.02:
        return "BAIXO"

    # Verificar contra meta
    if meta > 0:
        # Abaixo de 70% da meta → CRITICO
        if sim_val < meta * 0.70:
            return "CRITICO"

        # Abaixo da meta → ALTO
        if sim_val < meta:
            # Já estava abaixo da meta?
            if baseline_val < meta:
                # Já estava abaixo, piora é MEDIO
                if abs(delta) >= 0.05:
                    return "ALTO"
                return "MEDIO"
            return "ALTO"

    # Acima da meta mas com queda significativa
    if abs(delta) >= 0.10:
        return "MEDIO"

    return "BAIXO"


def _worst_risk(*risks: str) -> str:
    """Retorna o pior nível de risco entre os fornecidos."""
    order = ["CRITICO", "ALTO", "MEDIO", "BAIXO"]
    for level in order:
        if level in risks:
            return level
    return "BAIXO"


def summarize_risk(classified_df: pd.DataFrame) -> dict:
    """
    Gera resumo executivo do risco da simulação.

    Returns:
        Dicionário com:
        - total_squares_afetados
        - squares_por_risco (contagem por nível)
        - dc_medio_baseline, dc_medio_sim
        - fill_rate_medio_baseline, fill_rate_medio_sim
        - sla35_medio_baseline, sla35_medio_sim
        - pedidos_em_risco (estimativa)
        - receita_em_risco (estimativa)
    """
    if classified_df.empty:
        return {
            "total_squares_afetados": 0,
            "squares_por_risco": {},
            "dc_medio_baseline": 0,
            "dc_medio_sim": 0,
            "fill_rate_medio_baseline": 0,
            "fill_rate_medio_sim": 0,
            "sla35_medio_baseline": 0,
            "sla35_medio_sim": 0,
            "acessos_perdidos": 0,
            "total_acessos": 0,
            "pct_perda_acessos": 0.0,
        }

    df = classified_df

    # Contagem por risco
    risk_counts = df["risco_geral"].value_counts().to_dict()

    # Médias ponderadas por total_acessos
    total_acessos = df["total_acessos"].sum()
    if total_acessos > 0:
        dc_medio_base = (df["dc"] * df["total_acessos"]).sum() / total_acessos
        dc_medio_sim = (df["dc_sim"] * df["total_acessos"]).sum() / total_acessos
    else:
        dc_medio_base = dc_medio_sim = 0

    total_pedidos = df["total_pedidos"].sum()
    if total_pedidos > 0:
        fr_medio_base = (df["fill_rate"] * df["total_pedidos"]).sum() / total_pedidos
        fr_medio_sim = (df["fill_rate_sim"] * df["total_pedidos"]).sum() / total_pedidos
    else:
        fr_medio_base = fr_medio_sim = 0

    delivered_total = df["delivered_total"].sum()
    if delivered_total > 0:
        sla_medio_base = (df["sla35"] * df["delivered_total"]).sum() / delivered_total
        sla_medio_sim = (df["sla35_sim"] * df["delivered_total"]).sum() / delivered_total
    else:
        sla_medio_base = sla_medio_sim = 0

    # Acessos perdidos: acessos que eram IN_DELIVERY_RANGE e deixaram de ser
    in_range_base = df["in_delivery_range"].sum() if "in_delivery_range" in df.columns else 0
    in_range_sim = df["in_delivery_range_sim"].sum() if "in_delivery_range_sim" in df.columns else in_range_base
    acessos_perdidos = max(0, int(in_range_base - in_range_sim))
    pct_perda_acessos = (acessos_perdidos / total_acessos) if total_acessos > 0 else 0.0

    return {
        "total_squares_afetados": len(df),
        "squares_por_risco": risk_counts,
        "dc_medio_baseline": dc_medio_base,
        "dc_medio_sim": dc_medio_sim,
        "dc_delta": dc_medio_sim - dc_medio_base,
        "fill_rate_medio_baseline": fr_medio_base,
        "fill_rate_medio_sim": fr_medio_sim,
        "fill_rate_delta": fr_medio_sim - fr_medio_base,
        "sla35_medio_baseline": sla_medio_base,
        "sla35_medio_sim": sla_medio_sim,
        "sla35_delta": sla_medio_sim - sla_medio_base,
        "acessos_perdidos": acessos_perdidos,
        "total_acessos": int(total_acessos),
        "pct_perda_acessos": pct_perda_acessos,
    }


def prioritize_squares(classified_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Prioriza os squares mais críticos para ação.

    Ordenação por:
    1. Risco geral (CRITICO primeiro)
    2. Volume de acessos (maior primeiro)
    3. Delta de DC (maior queda primeiro)

    Returns:
        Top N squares priorizados
    """
    if classified_df.empty:
        return classified_df

    df = classified_df.copy()
    df["risco_num"] = df["risco_geral"].map(RISK_LEVELS).fillna(0)

    df = df.sort_values(
        ["risco_num", "total_acessos", "dc_delta"],
        ascending=[False, False, True]
    )

    return df.head(top_n)

