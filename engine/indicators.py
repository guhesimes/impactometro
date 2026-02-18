"""
Indicators
===========
Recalcula DC, Fill Rate e SLA35 pós-simulação para os squares afetados.
Calcula deltas entre baseline e simulado.
"""

import pandas as pd
import numpy as np

from engine.simulator import SimulationResult


def compute_simulated_dc(sim_result: SimulationResult) -> pd.DataFrame:
    """
    Calcula DC simulado para os squares afetados.

    Usa os acessos reclassificados do resultado da simulação.

    Returns:
        DataFrame com: square_id, total_acessos_sim, in_delivery_range_sim,
        out_delivery_service_sim, out_delivery_range_sim, dc_sim
    """
    df = sim_result.acessos_reclassified
    if df.empty:
        return pd.DataFrame(columns=[
            "square_id", "total_acessos_sim", "in_delivery_range_sim",
            "out_delivery_service_sim", "out_delivery_range_sim", "dc_sim"
        ])

    # Contar por tipo simulado
    pivot = (df.groupby(["square_id", "demand_type_sim"])
             .size()
             .unstack(fill_value=0)
             .reset_index())

    for col in ["IN_DELIVERY_RANGE", "OUT_DELIVERY_SERVICE", "OUT_DELIVERY_RANGE"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["total_acessos_sim"] = (pivot["IN_DELIVERY_RANGE"] +
                                   pivot.get("OUT_DELIVERY_SERVICE", 0) +
                                   pivot.get("OUT_DELIVERY_RANGE", 0))

    pivot["dc_sim"] = np.where(
        pivot["total_acessos_sim"] > 0,
        pivot["IN_DELIVERY_RANGE"] / pivot["total_acessos_sim"],
        0.0
    )

    result = pivot.rename(columns={
        "IN_DELIVERY_RANGE": "in_delivery_range_sim",
        "OUT_DELIVERY_SERVICE": "out_delivery_service_sim",
        "OUT_DELIVERY_RANGE": "out_delivery_range_sim"
    })[["square_id", "total_acessos_sim", "in_delivery_range_sim",
        "out_delivery_service_sim", "out_delivery_range_sim", "dc_sim"]]

    return result


def compute_simulated_fill_rate(sim_result: SimulationResult) -> pd.DataFrame:
    """
    Calcula Fill Rate simulado para os squares afetados.

    Pedidos do parceiro afetado sem alternativa → não delivered.

    Returns:
        DataFrame com: square_id, total_pedidos_sim, delivered_sim, fill_rate_sim
    """
    df = sim_result.pedidos_reclassified
    if df.empty:
        return pd.DataFrame(columns=[
            "square_id", "total_pedidos_sim", "delivered_sim", "fill_rate_sim"
        ])

    stats = df.groupby("square_id").agg(
        total_pedidos_sim=("order_number", "count"),
        delivered_sim=("order_status_id_sim", lambda x: (x == 9).sum())
    ).reset_index()

    stats["fill_rate_sim"] = np.where(
        stats["total_pedidos_sim"] > 0,
        stats["delivered_sim"] / stats["total_pedidos_sim"],
        0.0
    )

    return stats


def compute_simulated_sla35(sim_result: SimulationResult) -> pd.DataFrame:
    """
    Calcula SLA35 simulado para os squares afetados.

    Returns:
        DataFrame com: square_id, delivered_total_sim, delivered_sla35_sim, sla35_sim
    """
    df = sim_result.pedidos_reclassified
    if df.empty:
        return pd.DataFrame(columns=[
            "square_id", "delivered_total_sim", "delivered_sla35_sim", "sla35_sim"
        ])

    # Filtrar delivered simulados
    delivered = df[df["order_status_id_sim"] == 9].copy()

    if delivered.empty:
        # Todos os squares afetados ficam com SLA = 0
        return pd.DataFrame({
            "square_id": sim_result.affected_squares,
            "delivered_total_sim": 0,
            "delivered_sla35_sim": 0,
            "sla35_sim": 0.0
        })

    stats = delivered.groupby("square_id").agg(
        delivered_total_sim=("order_number", "count"),
        delivered_sla35_sim=("delivery_time_sim",
                             lambda x: (x <= 35).sum())
    ).reset_index()

    stats["sla35_sim"] = np.where(
        stats["delivered_total_sim"] > 0,
        stats["delivered_sla35_sim"] / stats["delivered_total_sim"],
        0.0
    )

    return stats


def compute_deltas(
    baseline_df: pd.DataFrame,
    sim_result: SimulationResult
) -> pd.DataFrame:
    """
    Calcula todos os indicadores simulados e os deltas vs baseline.

    Args:
        baseline_df: DataFrame com baseline completo
        sim_result: Resultado da simulação

    Returns:
        DataFrame com baseline, simulado e deltas para cada square afetado.
        Colunas incluem:
        - dc, dc_sim, dc_delta
        - fill_rate, fill_rate_sim, fill_rate_delta
        - sla35, sla35_sim, sla35_delta
        - E todas as contagens correspondentes
    """
    affected = sim_result.affected_squares
    if not affected:
        return pd.DataFrame()

    # Baseline dos squares afetados
    base = baseline_df[baseline_df["square_id"].isin(affected)].copy()

    # Calcular indicadores simulados
    dc_sim = compute_simulated_dc(sim_result)
    fr_sim = compute_simulated_fill_rate(sim_result)
    sla_sim = compute_simulated_sla35(sim_result)

    # Merge
    result = base.merge(dc_sim, on="square_id", how="left")
    result = result.merge(fr_sim, on="square_id", how="left")
    result = result.merge(sla_sim, on="square_id", how="left")

    # Preencher NaN — squares sem dados simulados mantêm baseline
    for col_base, col_sim in [
        ("dc", "dc_sim"),
        ("fill_rate", "fill_rate_sim"),
        ("sla35", "sla35_sim")
    ]:
        result[col_sim] = result[col_sim].fillna(result[col_base])

    # Calcular deltas (simulado - baseline)
    result["dc_delta"] = result["dc_sim"] - result["dc"]
    result["fill_rate_delta"] = result["fill_rate_sim"] - result["fill_rate"]
    result["sla35_delta"] = result["sla35_sim"] - result["sla35"]

    # Delta de contagens
    for base_col, sim_col in [
        ("in_delivery_range", "in_delivery_range_sim"),
        ("out_delivery_service", "out_delivery_service_sim"),
        ("out_delivery_range", "out_delivery_range_sim"),
        ("delivered", "delivered_sim"),
    ]:
        if sim_col in result.columns and base_col in result.columns:
            result[f"{base_col}_delta"] = (
                result[sim_col].fillna(0) - result[base_col].fillna(0)
            )

    return result

