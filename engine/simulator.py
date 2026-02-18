"""
Simulator
==========
Aplica alterações simuladas (redução de horário, redução de polígono,
encerramento) e reclassifica acessos/pedidos nos squares afetados.
"""

import pandas as pd
import numpy as np
from shapely.geometry import Point
from shapely import wkt, points as shapely_points
from shapely.strtree import STRtree

from engine.spatial_index import SpatialIndex
from engine.data_loader import is_poc_active


# ---------------------------------------------------------------------------
# Severidade dos tipos de demanda (maior = pior)
# Usado para garantir que simulação de REMOÇÃO nunca melhore o demand_type.
# ---------------------------------------------------------------------------
_DEMAND_SEVERITY = {
    "IN_DELIVERY_RANGE": 0,
    "OUT_DELIVERY_SERVICE": 1,
    "OUT_DELIVERY_RANGE": 2,
}
_SEVERITY_TO_TYPE = {v: k for k, v in _DEMAND_SEVERITY.items()}


def _enforce_no_improvement(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que demand_type_sim nunca seja MELHOR que demand_type original.

    Remover cobertura (encerramento, redução de horário, redução de polígono)
    só pode manter ou piorar o estado do acesso, nunca melhorar.

    Se a classificação original diz OUT e a simulação diz IN,
    mantemos OUT (o dado original é a verdade).
    """
    if "demand_type" not in df.columns or "demand_type_sim" not in df.columns:
        return df

    orig_sev = df["demand_type"].map(_DEMAND_SEVERITY).fillna(2).astype(int)
    sim_sev = df["demand_type_sim"].map(_DEMAND_SEVERITY).fillna(2).astype(int)

    # O resultado final é o PIOR (maior severidade) entre original e simulado
    final_sev = np.maximum(orig_sev.values, sim_sev.values)
    df["demand_type_sim"] = [
        _SEVERITY_TO_TYPE.get(s, "OUT_DELIVERY_RANGE") for s in final_sev
    ]
    return df


# ---------------------------------------------------------------------------
# Tipos de simulação
# ---------------------------------------------------------------------------

class SimulationResult:
    """Container para resultados de uma simulação."""

    def __init__(self, poc_id: int, sim_type: str, description: str):
        self.poc_id = poc_id
        self.sim_type = sim_type  # "horario", "poligono", "encerramento"
        self.description = description
        self.affected_squares: list[str] = []
        self.acessos_reclassified: pd.DataFrame = pd.DataFrame()
        self.pedidos_reclassified: pd.DataFrame = pd.DataFrame()


def simulate_horario_reduction(
    poc_id: int,
    new_horarios: dict,  # {weekday: [h_00..h_23]} — novas horas
    original_horarios: dict,  # Horários completos de TODOS parceiros
    acessos_df: pd.DataFrame,
    pedidos_df: pd.DataFrame,
    spatial_idx: SpatialIndex,
    square_poc_mapping: pd.DataFrame,
) -> SimulationResult:
    """
    Simula redução de horário de um parceiro.
    """
    result = SimulationResult(
        poc_id=poc_id,
        sim_type="horario",
        description=f"Redução de horário do parceiro {poc_id}"
    )

    # Identificar horas removidas por dia da semana
    removed_hours = {}  # {weekday: [hours]}
    old_horarios = original_horarios.get(poc_id, {})

    for weekday, new_hours in new_horarios.items():
        old_hours = old_horarios.get(weekday, [0] * 24)
        removed = []
        for h in range(24):
            if old_hours[h] > 0 and new_hours[h] == 0:
                removed.append(h)
        if removed:
            removed_hours[weekday] = removed

    if not removed_hours:
        return result  # Sem mudança

    # Encontrar squares cobertos pelo parceiro
    affected_squares = spatial_idx.find_squares_for_poc(poc_id)
    result.affected_squares = affected_squares

    if not affected_squares:
        return result

    # Criar horários simulados (cópia modificada)
    sim_horarios = _deep_copy_horarios(original_horarios)
    sim_horarios[poc_id] = {**old_horarios, **new_horarios}

    # Reclassificar acessos nos squares afetados
    result.acessos_reclassified = _reclassify_acessos(
        acessos_df, affected_squares, spatial_idx, sim_horarios,
        square_poc_mapping
    )

    # Reclassificar pedidos nos squares afetados
    result.pedidos_reclassified = _reclassify_pedidos(
        pedidos_df, affected_squares, poc_id, sim_horarios,
        spatial_idx, square_poc_mapping
    )

    return result


def simulate_polygon_reduction(
    poc_id: int,
    new_polygon_wkt: str,  # Novo polígono WKT
    original_horarios: dict,
    acessos_df: pd.DataFrame,
    pedidos_df: pd.DataFrame,
    spatial_idx: SpatialIndex,
    square_poc_mapping: pd.DataFrame,
) -> SimulationResult:
    """
    Simula redução de polígono de cobertura de um parceiro.
    """
    result = SimulationResult(
        poc_id=poc_id,
        sim_type="poligono",
        description=f"Redução de polígono do parceiro {poc_id}"
    )

    old_geom = spatial_idx.get_poc_geometry(poc_id)
    if old_geom is None:
        return result

    new_geom = wkt.loads(new_polygon_wkt)

    # Validar geometrias antes de operação de diferença
    from shapely.validation import make_valid
    if not old_geom.is_valid:
        old_geom = make_valid(old_geom)
    if not new_geom.is_valid:
        new_geom = make_valid(new_geom)

    # Área removida = diferença
    try:
        removed_area = old_geom.difference(new_geom)
    except Exception:
        # Fallback: buffer(0) para corrigir topologia
        removed_area = old_geom.buffer(0).difference(new_geom.buffer(0))
    if removed_area.is_empty:
        return result

    # Squares afetados pela área removida
    old_squares = set(spatial_idx.find_squares_for_poc(poc_id))
    new_squares = set(spatial_idx.find_squares_in_geometry(new_geom))
    affected_squares = list(old_squares - new_squares) + \
        list(old_squares & new_squares)  # Todos potencialmente afetados

    result.affected_squares = list(old_squares)

    # Reclassificar acessos
    result.acessos_reclassified = _reclassify_acessos_polygon(
        acessos_df, list(old_squares), removed_area, poc_id,
        spatial_idx, original_horarios, square_poc_mapping
    )

    # Reclassificar pedidos
    result.pedidos_reclassified = _reclassify_pedidos_polygon(
        pedidos_df, list(old_squares), removed_area, poc_id,
        spatial_idx, original_horarios, square_poc_mapping
    )

    return result


def simulate_encerramento(
    poc_id: int,
    original_horarios: dict,
    acessos_df: pd.DataFrame,
    pedidos_df: pd.DataFrame,
    spatial_idx: SpatialIndex,
    square_poc_mapping: pd.DataFrame,
) -> SimulationResult:
    """
    Simula encerramento total do contrato de um parceiro.
    Equivale a remover completamente o parceiro.
    """
    result = SimulationResult(
        poc_id=poc_id,
        sim_type="encerramento",
        description=f"Encerramento total do parceiro {poc_id}"
    )

    affected_squares = spatial_idx.find_squares_for_poc(poc_id)
    result.affected_squares = affected_squares

    if not affected_squares:
        return result

    # Horários simulados: parceiro com 0 em tudo
    sim_horarios = _deep_copy_horarios(original_horarios)
    sim_horarios[poc_id] = {wd: [0] * 24 for wd in range(7)}

    # Reclassificar acessos
    result.acessos_reclassified = _reclassify_acessos(
        acessos_df, affected_squares, spatial_idx, sim_horarios,
        square_poc_mapping
    )

    # Reclassificar pedidos
    result.pedidos_reclassified = _reclassify_pedidos(
        pedidos_df, affected_squares, poc_id, sim_horarios,
        spatial_idx, square_poc_mapping
    )

    return result


# ---------------------------------------------------------------------------
# Funções internas de reclassificação
# ---------------------------------------------------------------------------

def _deep_copy_horarios(horarios: dict) -> dict:
    """Cópia profunda dos horários."""
    return {
        poc: {wd: list(hours) for wd, hours in wds.items()}
        for poc, wds in horarios.items()
    }


def _get_weekday_from_date(date_str: str) -> int:
    """Extrai dia da semana de uma string de data. 0=domingo."""
    dt = pd.to_datetime(date_str)
    # Python: Monday=0, Sunday=6 → converter para Sunday=0
    return (dt.dayofweek + 1) % 7


def _reclassify_acessos(
    acessos_df: pd.DataFrame,
    affected_squares: list[str],
    spatial_idx: SpatialIndex,
    sim_horarios: dict,
    square_poc_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reclassifica acessos nos squares afetados com horários simulados.

    Usa verificação PONTO-EM-POLÍGONO real (não nível de square)
    para determinar quais POCs cobrem cada acesso.

    REGRA FUNDAMENTAL: remover cobertura NUNCA pode melhorar o demand_type.
    O demand_type_sim final é o PIOR entre o original e o recalculado.
    """
    # Filtrar acessos dos squares afetados
    mask = acessos_df["square_id"].isin(affected_squares)
    df = acessos_df[mask].copy()

    if df.empty:
        return df

    # Calcular weekday de forma vetorizada
    df["weekday"] = (pd.to_datetime(df["date"]).dt.dayofweek + 1) % 7

    # Batch spatial query: quais POCs cobrem cada ponto?
    pts = shapely_points(df["longitude"].values, df["latitude"].values)
    point_pocs = spatial_idx.find_pocs_for_points_batch(pts)

    # Classificar cada ponto
    hours_arr = df["hour"].values
    weekdays_arr = df["weekday"].values

    new_demand_types = []
    for i in range(len(df)):
        covering_pocs = point_pocs.get(i, [])

        if not covering_pocs:
            new_demand_types.append("OUT_DELIVERY_RANGE")
            continue

        weekday = int(weekdays_arr[i])
        hour = int(hours_arr[i])

        any_active = any(
            is_poc_active(sim_horarios, pid, weekday, hour)
            for pid in covering_pocs
        )

        if any_active:
            new_demand_types.append("IN_DELIVERY_RANGE")
        else:
            new_demand_types.append("OUT_DELIVERY_SERVICE")

    df["demand_type_sim"] = new_demand_types

    # REGRA: simulação de remoção nunca melhora o demand_type original
    df = _enforce_no_improvement(df)

    return df


def _reclassify_pedidos(
    pedidos_df: pd.DataFrame,
    affected_squares: list[str],
    removed_poc_id: int,
    sim_horarios: dict,
    spatial_idx: SpatialIndex,
    square_poc_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reclassifica pedidos nos squares afetados.

    Pedidos do parceiro removido/reduzido são avaliados com
    verificação PONTO-EM-POLÍGONO:
    - Se há outro parceiro cujo polígono cobre o ponto E está ativo → mantido
      (com penalidade de tempo estimada)
    - Caso contrário → pedido seria perdido (não delivered)
    """
    mask = pedidos_df["square_id"].isin(affected_squares)
    df = pedidos_df[mask].copy()

    if df.empty:
        return df

    # Obter weekday
    df["weekday"] = df["data"].apply(_get_weekday_from_date)

    # Para pedidos do parceiro afetado, verificar se há alternativa
    is_from_poc = df["poc_id"] == removed_poc_id
    df["has_alternative"] = True
    df["reassigned"] = False

    for idx in df[is_from_poc].index:
        row = df.loc[idx]
        weekday = row["weekday"]
        hour = int(row["hora1"])
        lon = row["longitude"]
        lat = row["latitude"]

        # Verificação PONTO-EM-POLÍGONO
        covering_pocs = spatial_idx.find_pocs_for_point(lon, lat)

        has_alt = False
        for pid in covering_pocs:
            if is_poc_active(sim_horarios, pid, weekday, hour):
                has_alt = True
                break

        df.at[idx, "has_alternative"] = has_alt
        if has_alt:
            df.at[idx, "reassigned"] = True

    # Simular: pedidos sem alternativa do poc afetado → não delivered
    df["order_status_id_sim"] = df["order_status_id"]
    df.loc[is_from_poc & ~df["has_alternative"], "order_status_id_sim"] = 0

    # delivery_time simulado:
    # - pedidos perdidos → NaN (sem SLA)
    # - pedidos reatribuídos → penalidade de +30% no tempo
    df["delivery_time_sim"] = df["delivery_time_in_minutes"]
    df.loc[is_from_poc & ~df["has_alternative"], "delivery_time_sim"] = np.nan
    df.loc[is_from_poc & df["reassigned"], "delivery_time_sim"] = (
        df.loc[is_from_poc & df["reassigned"], "delivery_time_in_minutes"] * 1.30
    )

    return df


def _reclassify_acessos_polygon(
    acessos_df: pd.DataFrame,
    affected_squares: list[str],
    removed_area,
    poc_id: int,
    spatial_idx: SpatialIndex,
    horarios: dict,
    square_poc_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reclassifica acessos quando há redução de polígono.
    Acessos na área removida perdem o parceiro específico.
    Usa verificação PONTO-EM-POLÍGONO real.

    REGRA FUNDAMENTAL: remover cobertura NUNCA pode melhorar o demand_type.
    """
    mask = acessos_df["square_id"].isin(affected_squares)
    df = acessos_df[mask].copy()

    if df.empty:
        return df

    df["weekday"] = (pd.to_datetime(df["date"]).dt.dayofweek + 1) % 7

    # Batch spatial query: quais POCs cobrem cada ponto?
    pts_array = shapely_points(df["longitude"].values, df["latitude"].values)
    point_pocs = spatial_idx.find_pocs_for_points_batch(pts_array)

    # Determinar quais pontos estão na área removida (batch)
    removed_tree = STRtree([removed_area])
    in_removed_idxs, _ = removed_tree.query(pts_array, predicate="intersects")
    in_removed = set(in_removed_idxs.tolist())

    hours_arr = df["hour"].values
    weekdays_arr = df["weekday"].values

    new_demand_types = []
    for i in range(len(df)):
        covering_pocs = point_pocs.get(i, [])
        weekday = int(weekdays_arr[i])
        hour = int(hours_arr[i])

        # Se o ponto está na área removida, excluir o poc_id da lista
        if i in in_removed:
            effective_pocs = [p for p in covering_pocs if p != poc_id]
        else:
            effective_pocs = covering_pocs

        if not effective_pocs:
            new_demand_types.append("OUT_DELIVERY_RANGE")
            continue

        any_active = any(
            is_poc_active(horarios, pid, weekday, hour)
            for pid in effective_pocs
        )

        if any_active:
            new_demand_types.append("IN_DELIVERY_RANGE")
        else:
            new_demand_types.append("OUT_DELIVERY_SERVICE")

    df["demand_type_sim"] = new_demand_types

    # REGRA: simulação de remoção nunca melhora o demand_type original
    df = _enforce_no_improvement(df)

    return df


def _reclassify_pedidos_polygon(
    pedidos_df: pd.DataFrame,
    affected_squares: list[str],
    removed_area,
    poc_id: int,
    spatial_idx: SpatialIndex,
    horarios: dict,
    square_poc_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reclassifica pedidos quando há redução de polígono.
    Usa verificação ponto-em-polígono para alternativas.
    """
    mask = pedidos_df["square_id"].isin(affected_squares)
    df = pedidos_df[mask].copy()

    if df.empty:
        return df

    df["weekday"] = df["data"].apply(_get_weekday_from_date)

    is_from_poc = df["poc_id"] == poc_id
    df["has_alternative"] = True
    df["reassigned"] = False

    for idx in df[is_from_poc].index:
        row = df.loc[idx]
        pt = Point(row["longitude"], row["latitude"])

        # Só afeta se ponto está na área removida
        if not removed_area.contains(pt):
            continue

        weekday = row["weekday"]
        hour = int(row["hora1"])

        # Verificação ponto-em-polígono
        covering_pocs = spatial_idx.find_pocs_for_point(
            row["longitude"], row["latitude"]
        )
        alt_pocs = [p for p in covering_pocs if p != poc_id]
        has_alt = any(
            is_poc_active(horarios, pid, weekday, hour)
            for pid in alt_pocs
        )
        df.at[idx, "has_alternative"] = has_alt
        if has_alt:
            df.at[idx, "reassigned"] = True

    df["order_status_id_sim"] = df["order_status_id"]
    df.loc[is_from_poc & ~df["has_alternative"], "order_status_id_sim"] = 0

    df["delivery_time_sim"] = df["delivery_time_in_minutes"]
    df.loc[is_from_poc & ~df["has_alternative"], "delivery_time_sim"] = np.nan
    df.loc[is_from_poc & df["reassigned"], "delivery_time_sim"] = (
        df.loc[is_from_poc & df["reassigned"], "delivery_time_in_minutes"] * 1.30
    )

    return df
