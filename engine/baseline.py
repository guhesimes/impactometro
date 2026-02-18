"""
Baseline Calculator
====================
Calcula os indicadores baseline (DC, Fill Rate, SLA35) por square
usando os dados pré-processados.
"""

import pandas as pd
import numpy as np
import streamlit as st

# Incrementar para forçar invalidação do cache do baseline
BASELINE_VERSION = 4


def compute_baseline_dc(acessos_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula Demand Coverage baseline por square.

    DC = IN_DELIVERY_RANGE / TOTAL_ACESSOS

    Também retorna contagens por tipo de demanda.

    Args:
        acessos_df: DataFrame de acessos com square_id e demand_type

    Returns:
        DataFrame com colunas:
        - square_id
        - total_acessos
        - in_delivery_range
        - out_delivery_service
        - out_delivery_range
        - dc (demand coverage como fração 0-1)
    """
    # Contagem por square e tipo
    pivot = (acessos_df
             .groupby(["square_id", "demand_type"])
             .size()
             .unstack(fill_value=0)
             .reset_index())

    # Garantir que todas as colunas existam
    for col in ["IN_DELIVERY_RANGE", "OUT_DELIVERY_SERVICE", "OUT_DELIVERY_RANGE"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["total_acessos"] = (pivot["IN_DELIVERY_RANGE"] +
                               pivot.get("OUT_DELIVERY_SERVICE", 0) +
                               pivot.get("OUT_DELIVERY_RANGE", 0))

    pivot["dc"] = np.where(
        pivot["total_acessos"] > 0,
        pivot["IN_DELIVERY_RANGE"] / pivot["total_acessos"],
        0.0
    )

    result = pivot.rename(columns={
        "IN_DELIVERY_RANGE": "in_delivery_range",
        "OUT_DELIVERY_SERVICE": "out_delivery_service",
        "OUT_DELIVERY_RANGE": "out_delivery_range"
    })[["square_id", "total_acessos", "in_delivery_range",
        "out_delivery_service", "out_delivery_range", "dc"]]

    return result


def compute_baseline_fill_rate(pedidos_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula Fill Rate baseline por square.

    Fill Rate = Delivered / Total Pedidos
    Delivered: order_status_id = 9

    Args:
        pedidos_df: DataFrame de pedidos com square_id e order_status_id

    Returns:
        DataFrame com colunas:
        - square_id
        - total_pedidos
        - delivered
        - fill_rate (fração 0-1)
    """
    stats = pedidos_df.groupby("square_id").agg(
        total_pedidos=("order_number", "count"),
        delivered=("order_status_id", lambda x: (x == 9).sum())
    ).reset_index()

    stats["fill_rate"] = np.where(
        stats["total_pedidos"] > 0,
        stats["delivered"] / stats["total_pedidos"],
        0.0
    )

    return stats


def compute_baseline_sla35(pedidos_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula SLA35 baseline por square.

    SLA35 = % pedidos Delivered com delivery_time_in_minutes <= 35

    Args:
        pedidos_df: DataFrame de pedidos com square_id, order_status_id,
                    delivery_time_in_minutes

    Returns:
        DataFrame com colunas:
        - square_id
        - delivered_total
        - delivered_sla35
        - sla35 (fração 0-1)
    """
    # Filtrar apenas delivered
    delivered = pedidos_df[pedidos_df["order_status_id"] == 9].copy()

    stats = delivered.groupby("square_id").agg(
        delivered_total=("order_number", "count"),
        delivered_sla35=("delivery_time_in_minutes",
                         lambda x: (x <= 35).sum())
    ).reset_index()

    stats["sla35"] = np.where(
        stats["delivered_total"] > 0,
        stats["delivered_sla35"] / stats["delivered_total"],
        0.0
    )

    return stats


def compute_baseline_poc_per_square(acessos_df: pd.DataFrame,
                                     square_poc_mapping: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna informação de parceiros por square (do mapeamento pré-computado).

    Args:
        acessos_df: DataFrame de acessos (para lista de squares ativos)
        square_poc_mapping: DataFrame com square_id e poc_ids (lista)

    Returns:
        DataFrame com square_id, poc_ids, n_parceiros
    """
    mapping = square_poc_mapping.copy()
    mapping["n_parceiros"] = mapping["poc_ids"].apply(
        lambda x: len(x) if hasattr(x, '__len__') else 0
    )
    return mapping


@st.cache_data(show_spinner="Calculando baseline completo...")
def compute_full_baseline(
    _acessos_df: pd.DataFrame,
    _pedidos_df: pd.DataFrame,
    _square_poc_mapping: pd.DataFrame,
    _squares_gdf,
    _metas_df: pd.DataFrame,
    version: int = BASELINE_VERSION,
) -> pd.DataFrame:
    """
    Calcula baseline completo para todos os squares.

    Retorna DataFrame consolidado com:
    - Todos os indicadores (DC, Fill Rate, SLA35)
    - Metas do cluster
    - Informações de cobertura
    """
    # Calcular cada indicador
    dc_df = compute_baseline_dc(_acessos_df)
    fr_df = compute_baseline_fill_rate(_pedidos_df)
    sla_df = compute_baseline_sla35(_pedidos_df)
    poc_df = compute_baseline_poc_per_square(_acessos_df, _square_poc_mapping)

    # Base: todos os squares
    base = _squares_gdf[["square_id", "cluster", "state_uf", "city_name",
                          "centroid_lat", "centroid_lon"]].copy()

    # Merge tudo
    result = base.merge(dc_df, on="square_id", how="left")
    result = result.merge(fr_df, on="square_id", how="left")
    result = result.merge(sla_df[["square_id", "delivered_total",
                                   "delivered_sla35", "sla35"]],
                          on="square_id", how="left")
    result = result.merge(poc_df[["square_id", "poc_ids", "n_parceiros"]],
                          on="square_id", how="left")

    # Merge com metas
    result = result.merge(_metas_df, on="cluster", how="left")

    # Preencher NaN com 0
    fill_cols = ["total_acessos", "in_delivery_range", "out_delivery_service",
                 "out_delivery_range", "dc", "total_pedidos", "delivered",
                 "fill_rate", "delivered_total", "delivered_sla35", "sla35",
                 "n_parceiros"]
    for col in fill_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0)

    # Status de cobertura do square
    result["status_cobertura"] = result.apply(_classify_coverage, axis=1)

    return result


def _classify_coverage(row) -> str:
    """Classifica o status de cobertura do square."""
    if row.get("n_parceiros", 0) == 0:
        return "SEM_COBERTURA"
    if row.get("dc", 0) >= 0.9:
        return "BEM_COBERTO"
    if row.get("dc", 0) >= 0.7:
        return "COBERTURA_PARCIAL"
    return "COBERTURA_INSUFICIENTE"

