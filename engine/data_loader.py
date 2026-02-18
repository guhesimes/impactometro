"""
Data Loader — Upload Version
==============================
Carga e processamento de dados a partir de arquivos uploadados pelo usuário
via st.file_uploader do Streamlit.

Inclui pré-processamento on-the-fly (spatial join para atribuir square_id)
que na versão original era feito offline por scripts separados.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from shapely import wkt
from shapely.strtree import STRtree
import streamlit as st


# =====================================================================
# Parsers: transformam UploadedFile → DataFrame / GeoDataFrame
# =====================================================================

def parse_squares(uploaded_file) -> gpd.GeoDataFrame:
    """Carrega base_squares como GeoDataFrame com dissolve por square_id."""
    df = pd.read_csv(uploaded_file)
    df["geometry"] = df["geometry_4326"].apply(wkt.loads)
    gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
    gdf_dissolved = gdf.dissolve(by="square_id", aggfunc="first").reset_index()
    gdf_dissolved["centroid_lat"] = gdf_dissolved.geometry.centroid.y
    gdf_dissolved["centroid_lon"] = gdf_dissolved.geometry.centroid.x
    return gdf_dissolved


def parse_pdvs(uploaded_file) -> gpd.GeoDataFrame:
    """Carrega base_pdvs como GeoDataFrame com geometria MULTIPOLYGON."""
    df = pd.read_csv(uploaded_file)
    df["geometry"] = df["coverage_area"].apply(wkt.loads)
    gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
    return gdf


def parse_horarios(uploaded_file) -> dict:
    """
    Carrega base_horarios e retorna dicionário otimizado.

    Formato: {poc_id: {weekday: [h_00, h_01, ..., h_23]}}
    Onde cada h_XX é o número de minutos operados naquela hora.
    """
    df = pd.read_csv(uploaded_file)
    hour_cols = [f"h_{i:02d}" for i in range(24)]

    horarios = {}
    for _, row in df.iterrows():
        poc_id = int(row["poc_id"])
        weekday = int(row["week_day"])
        hours = [int(row[h]) for h in hour_cols]

        if poc_id not in horarios:
            horarios[poc_id] = {}
        horarios[poc_id][weekday] = hours

    return horarios


def parse_horarios_df(uploaded_file) -> pd.DataFrame:
    """Carrega base_horarios como DataFrame para manipulação direta."""
    uploaded_file.seek(0)  # Rebobinar caso já tenha sido lido
    df = pd.read_csv(uploaded_file)
    df["poc_id"] = df["poc_id"].astype(int)
    df["week_day"] = df["week_day"].astype(int)
    return df


def parse_metas(uploaded_file) -> pd.DataFrame:
    """Carrega metas por cluster."""
    df = pd.read_csv(uploaded_file, sep=";")
    for col in ["Demand Coverage", "SLA 35", "Fill Rate"]:
        df[col] = df[col].str.replace("%", "").astype(float) / 100.0
    df = df.rename(columns={
        "Cluster": "cluster",
        "Demand Coverage": "meta_dc",
        "SLA 35": "meta_sla35",
        "Fill Rate": "meta_fill_rate"
    })
    return df


# =====================================================================
# Pré-processamento on-the-fly (substitui preprocess_acessos.py e
# preprocess_pedidos.py)
# =====================================================================

def preprocess_acessos(
    uploaded_file,
    squares_gdf: gpd.GeoDataFrame,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Lê base_acessos.csv em chunks, faz spatial join com squares
    para atribuir square_id, e retorna DataFrame consolidado.

    Args:
        uploaded_file: arquivo CSV uploadado (UploadedFile)
        squares_gdf: GeoDataFrame dos squares já processado
        progress_callback: função(pct) para reportar progresso (0-100)

    Returns:
        DataFrame de acessos com square_id e cluster atribuídos
    """
    # Construir STRtree dos squares
    geometries = squares_gdf.geometry.values
    tree = STRtree(geometries)
    square_ids_array = squares_gdf["square_id"].values
    square_clusters = squares_gdf["cluster"].values

    chunk_size = 200_000
    all_chunks = []
    total_rows = 0
    chunk_num = 0

    for chunk in pd.read_csv(uploaded_file, chunksize=chunk_size):
        chunk_num += 1
        n = len(chunk)
        total_rows += n

        # Criar pontos
        points = gpd.points_from_xy(chunk["longitude"], chunk["latitude"])

        assigned_square_ids = []
        assigned_clusters = []

        for pt in points:
            idxs = tree.query(pt, predicate="intersects")
            if len(idxs) > 0:
                idx = idxs[0]
                assigned_square_ids.append(square_ids_array[idx])
                assigned_clusters.append(square_clusters[idx])
            else:
                assigned_square_ids.append(None)
                assigned_clusters.append(None)

        chunk["square_id"] = assigned_square_ids
        chunk["cluster"] = assigned_clusters

        chunk_valid = chunk.dropna(subset=["square_id"])
        all_chunks.append(chunk_valid)

        if progress_callback:
            # Estimativa de progresso (sem saber total, usa chunks processados)
            progress_callback(chunk_num, total_rows, len(chunk_valid))

    if not all_chunks:
        return pd.DataFrame()

    df_result = pd.concat(all_chunks, ignore_index=True)

    # Remover colunas de geometria texto
    cols_to_drop = [c for c in df_result.columns if c.startswith("geometry")]
    df_result.drop(columns=cols_to_drop, errors="ignore", inplace=True)

    return df_result


def preprocess_pedidos(
    uploaded_file,
    squares_gdf: gpd.GeoDataFrame,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Lê base_pedidos.csv, faz spatial join com squares para atribuir
    square_id, e retorna DataFrame consolidado.

    Args:
        uploaded_file: arquivo CSV uploadado (UploadedFile)
        squares_gdf: GeoDataFrame dos squares já processado
        progress_callback: função(chunk_num, total, valid) para progresso

    Returns:
        DataFrame de pedidos com square_id e cluster atribuídos
    """
    # Construir STRtree dos squares
    geometries = squares_gdf.geometry.values
    tree = STRtree(geometries)
    square_ids_array = squares_gdf["square_id"].values
    square_clusters = squares_gdf["cluster"].values

    df = pd.read_csv(uploaded_file)

    # Criar pontos
    points = gpd.points_from_xy(df["longitude"], df["latitude"])

    assigned_square_ids = []
    assigned_clusters = []

    total = len(df)
    for i, pt in enumerate(points):
        idxs = tree.query(pt, predicate="intersects")
        if len(idxs) > 0:
            idx = idxs[0]
            assigned_square_ids.append(square_ids_array[idx])
            assigned_clusters.append(square_clusters[idx])
        else:
            assigned_square_ids.append(None)
            assigned_clusters.append(None)

        if progress_callback and (i + 1) % 50000 == 0:
            progress_callback(i + 1, total)

    df["square_id"] = assigned_square_ids
    df["cluster"] = assigned_clusters

    df_valid = df.dropna(subset=["square_id"])
    return df_valid


def build_square_poc_mapping(
    squares_gdf: gpd.GeoDataFrame,
    pdvs_gdf: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """
    Pré-computa quais parceiros cobrem cada square (spatial join).

    Returns:
        DataFrame com colunas: square_id, poc_ids (lista de ints)
    """
    joined = gpd.sjoin(
        squares_gdf[["square_id", "geometry"]],
        pdvs_gdf[["poc_id", "geometry"]],
        how="left",
        predicate="intersects",
    )

    mapping = (
        joined.dropna(subset=["poc_id"])
        .groupby("square_id")["poc_id"]
        .apply(lambda x: list(x.unique().astype(int)))
        .reset_index()
        .rename(columns={"poc_id": "poc_ids"})
    )

    return mapping


# =====================================================================
# Utilitário (usado pelo simulator.py e outros módulos)
# =====================================================================

def is_poc_active(horarios: dict, poc_id: int, weekday: int, hour: int) -> bool:
    """
    Verifica se um parceiro está ativo em determinado dia/hora.

    Args:
        horarios: dicionário de horários {poc_id: {weekday: [h_00..h_23]}}
        poc_id: ID do parceiro
        weekday: dia da semana (0=domingo, 6=sábado)
        hour: hora do dia (0-23)

    Returns:
        True se o parceiro opera (minutos > 0) naquela hora.
    """
    if poc_id not in horarios:
        return False
    if weekday not in horarios[poc_id]:
        return False
    return horarios[poc_id][weekday][hour] > 0

