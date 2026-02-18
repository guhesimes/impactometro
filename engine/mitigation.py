"""
Mitigation Suggestions
=======================
Identifica parceiros adjacentes que podem expandir cobertura,
sugere extensão de horário e quantifica o impacto de cada mitigação.

O impacto de extensão de horário é detalhado **por dia da semana**,
permitindo avaliar individualmente cada ajuste. Uma linha de resumo
(TOTAL) consolida o impacto completo por parceiro.
"""

import pandas as pd
import numpy as np

from engine.spatial_index import SpatialIndex
from engine.data_loader import is_poc_active


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

WEEKDAY_NAMES = {
    0: "Dom", 1: "Seg", 2: "Ter", 3: "Qua",
    4: "Qui", 5: "Sex", 6: "Sáb",
}

RESULT_COLUMNS = [
    "square_id", "risco_geral", "sugestao_tipo",
    "poc_sugerido", "poc_nome", "dia_semana", "detalhes",
    "acessos_recuperados", "pct_recuperacao",
    "impacto_dc_pp", "pedidos_recuperados",
    "impacto_fr_pp", "impacto_sla_pp",
]


# ---------------------------------------------------------------------------
# Helpers para valores seguros (NaN-safe)
# ---------------------------------------------------------------------------

def _safe(row, col, default=0):
    """Obtém valor de uma Series tratando NaN."""
    v = row.get(col, default)
    try:
        if pd.isna(v):
            return default
    except (TypeError, ValueError):
        pass
    return v


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------

def suggest_mitigations(
    classified_df: pd.DataFrame,
    spatial_idx: SpatialIndex,
    horarios: dict,
    pdvs_gdf,
    removed_poc_id: int,
    sim_acessos: pd.DataFrame = None,
    sim_pedidos: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Gera sugestões de mitigação com impacto quantificado para squares afetados.

    Para extensão de horário, gera uma linha **por dia da semana** com gap,
    mais uma linha de TOTAL por parceiro/square.

    Colunas de impacto:
    - acessos_recuperados, pct_recuperacao, impacto_dc_pp
    - pedidos_recuperados, impacto_fr_pp, impacto_sla_pp
    - dia_semana: "Dom", "Seg", ..., "TOTAL" ou None (para outros tipos)
    """
    if classified_df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    suggestions = []

    # Filtrar squares com risco MEDIO ou superior
    risky = classified_df[classified_df["risco_geral"].isin(
        ["CRITICO", "ALTO", "MEDIO"]
    )]

    if risky.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Lookup de nomes dos parceiros
    poc_names = dict(zip(
        pdvs_gdf["poc_id"].astype(int),
        pdvs_gdf["poc_name"],
    ))

    # Index classified_df por square para lookup rápido
    classified_lookup = {}
    for _, r in classified_df.iterrows():
        classified_lookup[r["square_id"]] = r

    # ------------------------------------------------------------------
    # Pré-computar acessos e pedidos PERDIDOS por square
    # ------------------------------------------------------------------
    has_acessos = (
        sim_acessos is not None
        and not sim_acessos.empty
        and "demand_type_sim" in sim_acessos.columns
        and "demand_type" in sim_acessos.columns
    )
    has_pedidos = (
        sim_pedidos is not None
        and not sim_pedidos.empty
        and "order_status_id_sim" in sim_pedidos.columns
    )

    lost_ac_by_sq: dict[str, pd.DataFrame] = {}
    lost_ped_by_sq: dict[str, pd.DataFrame] = {}

    sq_ids_risky = set(risky["square_id"].unique())

    if has_acessos:
        ac_risky = sim_acessos[sim_acessos["square_id"].isin(sq_ids_risky)]
        lost_ac_all = ac_risky[
            (ac_risky["demand_type"] == "IN_DELIVERY_RANGE")
            & (ac_risky["demand_type_sim"] != "IN_DELIVERY_RANGE")
        ]
        for sq_id, grp in lost_ac_all.groupby("square_id"):
            lost_ac_by_sq[sq_id] = grp

    if has_pedidos:
        ped_risky = sim_pedidos[sim_pedidos["square_id"].isin(sq_ids_risky)]
        lost_ped_all = ped_risky[
            (ped_risky["order_status_id"] == 9)
            & (ped_risky["order_status_id_sim"] != 9)
        ]
        for sq_id, grp in lost_ped_all.groupby("square_id"):
            lost_ped_by_sq[sq_id] = grp

    empty_df = pd.DataFrame()

    # ------------------------------------------------------------------
    # Gerar sugestões com impacto para cada square
    # ------------------------------------------------------------------
    for _, row in risky.iterrows():
        square_id = row["square_id"]
        risco = row["risco_geral"]
        classified_row = classified_lookup.get(square_id, row)

        lost_ac = lost_ac_by_sq.get(square_id, empty_df)
        lost_ped = lost_ped_by_sq.get(square_id, empty_df)
        total_lost_ac = len(lost_ac)
        total_lost_ped = len(lost_ped)

        # Parceiros que cobrem este square (exceto o removido)
        all_pocs = spatial_idx.find_pocs_for_square(square_id)
        other_pocs = [p for p in all_pocs if p != removed_poc_id]

        if other_pocs:
            for poc_id in other_pocs:
                poc_name = poc_names.get(poc_id, f"Parceiro {poc_id}")

                # Verificar gaps de horário
                gaps = _find_hour_gaps(horarios, poc_id, removed_poc_id)

                if gaps:
                    # -------------------------------------------------
                    # Gerar uma linha POR DIA DA SEMANA com gap
                    # -------------------------------------------------
                    day_impacts = []
                    for weekday in sorted(gaps.keys()):
                        day_hours = gaps[weekday]
                        day_gap = {weekday: day_hours}
                        impact = _quantify_horario_extension(
                            day_gap, lost_ac, lost_ped, classified_row,
                        )
                        wd_name = WEEKDAY_NAMES.get(weekday, str(weekday))
                        hours_str = _compress_hours(day_hours)
                        suggestions.append({
                            "square_id": square_id,
                            "risco_geral": risco,
                            "sugestao_tipo": "EXTENSAO_HORARIO",
                            "poc_sugerido": poc_id,
                            "poc_nome": poc_name,
                            "dia_semana": wd_name,
                            "detalhes": f"{wd_name} {hours_str}",
                            **impact,
                        })
                        day_impacts.append(impact)

                    # -------------------------------------------------
                    # Linha de TOTAL consolidando todos os dias
                    # -------------------------------------------------
                    total_impact = _quantify_horario_extension(
                        gaps, lost_ac, lost_ped, classified_row,
                    )
                    gap_str = _format_gaps(gaps)
                    suggestions.append({
                        "square_id": square_id,
                        "risco_geral": risco,
                        "sugestao_tipo": "EXTENSAO_HORARIO_TOTAL",
                        "poc_sugerido": poc_id,
                        "poc_nome": poc_name,
                        "dia_semana": "TOTAL",
                        "detalhes": f"Todos os gaps: {gap_str}",
                        **total_impact,
                    })
                else:
                    # Já cobre — impacto "adicional" é zero
                    suggestions.append({
                        "square_id": square_id,
                        "risco_geral": risco,
                        "sugestao_tipo": "JA_COBRE",
                        "poc_sugerido": poc_id,
                        "poc_nome": poc_name,
                        "dia_semana": None,
                        "detalhes": (
                            "Parceiro já cobre o square com horário compatível"
                        ),
                        "acessos_recuperados": 0,
                        "pct_recuperacao": 0.0,
                        "impacto_dc_pp": 0.0,
                        "pedidos_recuperados": 0,
                        "impacto_fr_pp": 0.0,
                        "impacto_sla_pp": 0.0,
                    })
        else:
            # Sem parceiros no square — buscar nas proximidades
            square_geom = spatial_idx.get_square_geometry(square_id)
            if square_geom is not None:
                buffered = square_geom.buffer(0.045)  # ~5 km
                nearby_pocs = spatial_idx.find_pocs_for_geometry(buffered)
                nearby_pocs = [p for p in nearby_pocs
                               if p != removed_poc_id]

                if nearby_pocs:
                    for poc_id in nearby_pocs[:3]:
                        poc_name = poc_names.get(poc_id, f"Parceiro {poc_id}")
                        impact = _quantify_polygon_expansion(
                            lost_ac, lost_ped, classified_row,
                        )
                        suggestions.append({
                            "square_id": square_id,
                            "risco_geral": risco,
                            "sugestao_tipo": "EXPANSAO_POLIGONO",
                            "poc_sugerido": poc_id,
                            "poc_nome": poc_name,
                            "dia_semana": None,
                            "detalhes": (
                                "Parceiro próximo — expandir polígono "
                                "para cobrir"
                            ),
                            **impact,
                        })
                else:
                    suggestions.append({
                        "square_id": square_id,
                        "risco_geral": risco,
                        "sugestao_tipo": "SEM_ALTERNATIVA",
                        "poc_sugerido": None,
                        "poc_nome": None,
                        "dia_semana": None,
                        "detalhes": (
                            f"Sem parceiros na região — "
                            f"{total_lost_ac} acessos e "
                            f"{total_lost_ped} pedidos em risco"
                        ),
                        "acessos_recuperados": 0,
                        "pct_recuperacao": 0.0,
                        "impacto_dc_pp": 0.0,
                        "pedidos_recuperados": 0,
                        "impacto_fr_pp": 0.0,
                        "impacto_sla_pp": 0.0,
                    })

    if not suggestions:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    return pd.DataFrame(suggestions)


# ---------------------------------------------------------------------------
# Quantificação de impacto por tipo de sugestão
# ---------------------------------------------------------------------------

def _quantify_horario_extension(
    gaps: dict,
    lost_ac: pd.DataFrame,
    lost_ped: pd.DataFrame,
    classified_row,
) -> dict:
    """
    Quantifica impacto de estender horário do parceiro candidato
    para cobrir os gaps do parceiro removido.

    Aceita gaps parciais (um só dia) ou completos (todos os dias).
    """
    total_acessos = _safe(classified_row, "total_acessos")
    total_pedidos = _safe(classified_row, "total_pedidos")
    delivered_total_sim = _safe(classified_row, "delivered_total_sim")
    delivered_sla35_sim = _safe(classified_row, "delivered_sla35_sim")
    sla35_sim = _safe(classified_row, "sla35_sim")

    # Montar set de (weekday, hour) dos gaps
    gap_set = set()
    for wd, hrs in gaps.items():
        for h in hrs:
            gap_set.add((int(wd), int(h)))

    acessos_rec = 0
    pedidos_rec = 0

    # Acessos: filtrar perdidos que caem nos horários de gap
    if (
        not lost_ac.empty
        and gap_set
        and "weekday" in lost_ac.columns
        and "hour" in lost_ac.columns
    ):
        wh = list(zip(
            lost_ac["weekday"].astype(int),
            lost_ac["hour"].astype(int),
        ))
        acessos_rec = sum(1 for pair in wh if pair in gap_set)

    # Pedidos: filtrar perdidos que caem nos horários de gap
    if (
        not lost_ped.empty
        and gap_set
        and "weekday" in lost_ped.columns
        and "hora1" in lost_ped.columns
    ):
        wh = list(zip(
            lost_ped["weekday"].astype(int),
            lost_ped["hora1"].astype(int),
        ))
        pedidos_rec = sum(1 for pair in wh if pair in gap_set)

    total_lost_ac = len(lost_ac) if not lost_ac.empty else 0
    pct_rec = acessos_rec / total_lost_ac if total_lost_ac > 0 else 0.0
    impacto_dc = acessos_rec / total_acessos if total_acessos > 0 else 0.0
    impacto_fr = pedidos_rec / total_pedidos if total_pedidos > 0 else 0.0

    # SLA: estimar quantos pedidos recuperados ainda cumprem SLA35
    impacto_sla = 0.0
    if pedidos_rec > 0 and not lost_ped.empty:
        if "delivery_time_in_minutes" in lost_ped.columns:
            times = lost_ped["delivery_time_in_minutes"].dropna()
            if len(times) > 0:
                rec_sla35 = min(
                    int((times * 1.3 <= 35).sum()),
                    pedidos_rec,
                )
                new_del_total = delivered_total_sim + pedidos_rec
                new_del_sla35 = delivered_sla35_sim + rec_sla35
                if new_del_total > 0:
                    new_sla = new_del_sla35 / new_del_total
                    impacto_sla = new_sla - sla35_sim

    return {
        "acessos_recuperados": acessos_rec,
        "pct_recuperacao": pct_rec,
        "impacto_dc_pp": impacto_dc,
        "pedidos_recuperados": pedidos_rec,
        "impacto_fr_pp": impacto_fr,
        "impacto_sla_pp": impacto_sla,
    }


def _quantify_polygon_expansion(
    lost_ac: pd.DataFrame,
    lost_ped: pd.DataFrame,
    classified_row,
) -> dict:
    """
    Quantifica impacto estimado de expandir o polígono de um parceiro próximo.
    Usa estimativa conservadora de ~70% de recuperação.
    """
    total_acessos = _safe(classified_row, "total_acessos")
    total_pedidos = _safe(classified_row, "total_pedidos")

    total_lost_ac = len(lost_ac) if not lost_ac.empty else 0
    total_lost_ped = len(lost_ped) if not lost_ped.empty else 0

    # Foco em acessos OUT_DELIVERY_RANGE (sem cobertura de polígono)
    if not lost_ac.empty and "demand_type_sim" in lost_ac.columns:
        out_range = lost_ac[
            lost_ac["demand_type_sim"] == "OUT_DELIVERY_RANGE"
        ]
        acessos_rec = int(len(out_range) * 0.7)
    else:
        acessos_rec = int(total_lost_ac * 0.7)

    pedidos_rec = int(total_lost_ped * 0.7)

    pct_rec = acessos_rec / total_lost_ac if total_lost_ac > 0 else 0.0
    impacto_dc = acessos_rec / total_acessos if total_acessos > 0 else 0.0
    impacto_fr = pedidos_rec / total_pedidos if total_pedidos > 0 else 0.0

    return {
        "acessos_recuperados": acessos_rec,
        "pct_recuperacao": pct_rec,
        "impacto_dc_pp": impacto_dc,
        "pedidos_recuperados": pedidos_rec,
        "impacto_fr_pp": impacto_fr,
        "impacto_sla_pp": 0.0,
    }


# ---------------------------------------------------------------------------
# Utilitários de horário
# ---------------------------------------------------------------------------

def _find_hour_gaps(
    horarios: dict,
    candidate_poc: int,
    removed_poc: int,
) -> dict:
    """
    Encontra gaps de horário onde o parceiro removido operava
    mas o candidato não.

    Returns:
        Dict {weekday: [horas_com_gap]}
    """
    gaps = {}
    removed_hours = horarios.get(removed_poc, {})
    candidate_hours = horarios.get(candidate_poc, {})

    for weekday in range(7):
        removed_wh = removed_hours.get(weekday, [0] * 24)
        candidate_wh = candidate_hours.get(weekday, [0] * 24)

        day_gaps = []
        for h in range(24):
            if removed_wh[h] > 0 and candidate_wh[h] == 0:
                day_gaps.append(h)

        if day_gaps:
            gaps[weekday] = day_gaps

    return gaps


def _format_gaps(gaps: dict) -> str:
    """Formata gaps de horário em texto legível."""
    parts = []
    for wd, hours in sorted(gaps.items()):
        if hours:
            ranges = _compress_hours(hours)
            wd_name = WEEKDAY_NAMES.get(wd, str(wd))
            parts.append(f"{wd_name} {ranges}")

    return "; ".join(parts)


def _compress_hours(hours: list[int]) -> str:
    """Comprime lista de horas em ranges (ex: [10,11,12,14] → '10-12h, 14h')."""
    if not hours:
        return ""

    hours = sorted(hours)
    ranges = []
    start = hours[0]
    end = hours[0]

    for h in hours[1:]:
        if h == end + 1:
            end = h
        else:
            ranges.append(
                f"{start:02d}-{end+1:02d}h" if start != end
                else f"{start:02d}h"
            )
            start = end = h

    ranges.append(
        f"{start:02d}-{end+1:02d}h" if start != end
        else f"{start:02d}h"
    )

    return ", ".join(ranges)
