"""
Spatial Index
==============
Indexação espacial usando STRtree (Shapely) para interseções rápidas
entre pontos e polígonos (squares e parceiros).
"""

import numpy as np
import geopandas as gpd
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.strtree import STRtree
from shapely.ops import unary_union
import streamlit as st

# Incrementar para forçar invalidação do cache do spatial index
SPATIAL_INDEX_VERSION = 2


class SpatialIndex:
    """
    Índice espacial para consultas rápidas de contenção/interseção.
    Suporta consultas ponto-em-polígono e polígono-polígono.
    """

    def __init__(self, squares_gdf: gpd.GeoDataFrame, pdvs_gdf: gpd.GeoDataFrame):
        """
        Inicializa índices espaciais para squares e parceiros.

        Args:
            squares_gdf: GeoDataFrame dos squares com geometria
            pdvs_gdf: GeoDataFrame dos parceiros com geometria MULTIPOLYGON
        """
        self.squares_gdf = squares_gdf
        self.pdvs_gdf = pdvs_gdf

        # Arrays para lookup rápido
        self.square_ids = squares_gdf["square_id"].values
        self.square_clusters = squares_gdf["cluster"].values
        self.square_geoms = squares_gdf.geometry.values

        self.poc_ids = pdvs_gdf["poc_id"].values
        self.poc_geoms = pdvs_gdf.geometry.values

        # Construir STRtrees
        self._square_tree = STRtree(self.square_geoms)
        self._poc_tree = STRtree(self.poc_geoms)

    def find_square_for_point(self, lon: float, lat: float) -> str | None:
        """Retorna o square_id que contém o ponto, ou None."""
        pt = Point(lon, lat)
        idxs = self._square_tree.query(pt, predicate="intersects")
        if len(idxs) > 0:
            return self.square_ids[idxs[0]]
        return None

    def find_pocs_for_point(self, lon: float, lat: float) -> list[int]:
        """Retorna lista de poc_ids cujo polígono contém o ponto."""
        pt = Point(lon, lat)
        idxs = self._poc_tree.query(pt, predicate="intersects")
        return [int(self.poc_ids[i]) for i in idxs]

    def find_pocs_for_square(self, square_id: str) -> list[int]:
        """Retorna lista de poc_ids que intersectam o square."""
        mask = self.square_ids == square_id
        if not mask.any():
            return []
        square_geom = self.square_geoms[mask][0]
        idxs = self._poc_tree.query(square_geom, predicate="intersects")
        return [int(self.poc_ids[i]) for i in idxs]

    def find_squares_for_poc(self, poc_id: int) -> list[str]:
        """Retorna lista de square_ids cobertos pelo polígono do parceiro."""
        mask = self.poc_ids == poc_id
        if not mask.any():
            return []
        poc_geom = self.poc_geoms[mask][0]
        idxs = self._square_tree.query(poc_geom, predicate="intersects")
        return [self.square_ids[i] for i in idxs]

    def find_squares_in_geometry(self, geom) -> list[str]:
        """Retorna lista de square_ids que intersectam uma geometria arbitrária."""
        idxs = self._square_tree.query(geom, predicate="intersects")
        return [self.square_ids[i] for i in idxs]

    def find_pocs_for_geometry(self, geom) -> list[int]:
        """Retorna lista de poc_ids que intersectam uma geometria arbitrária."""
        idxs = self._poc_tree.query(geom, predicate="intersects")
        return [int(self.poc_ids[i]) for i in idxs]

    def get_poc_geometry(self, poc_id: int):
        """Retorna a geometria de um parceiro."""
        mask = self.poc_ids == poc_id
        if not mask.any():
            return None
        return self.poc_geoms[mask][0]

    def get_square_geometry(self, square_id: str):
        """Retorna a geometria de um square."""
        mask = self.square_ids == square_id
        if not mask.any():
            return None
        return self.square_geoms[mask][0]

    def get_square_cluster(self, square_id: str) -> str | None:
        """Retorna o cluster de um square."""
        mask = self.square_ids == square_id
        if not mask.any():
            return None
        return self.square_clusters[mask][0]

    def find_pocs_for_points_batch(self, points_array) -> dict:
        """
        Batch query: para um array de geometrias de pontos,
        retorna quais POCs cobrem cada ponto.

        Args:
            points_array: numpy array de geometrias Point (shapely)

        Returns:
            dict mapeando índice_do_ponto -> lista de poc_ids
        """
        from collections import defaultdict
        input_idxs, poc_idxs = self._poc_tree.query(
            points_array, predicate="intersects"
        )
        result = defaultdict(list)
        for pt_idx, poc_idx in zip(input_idxs, poc_idxs):
            result[int(pt_idx)].append(int(self.poc_ids[poc_idx]))
        return dict(result)


@st.cache_resource(show_spinner="Construindo índice espacial...")
def build_spatial_index(
    _squares_gdf: gpd.GeoDataFrame,
    _pdvs_gdf: gpd.GeoDataFrame,
    version: int = SPATIAL_INDEX_VERSION,
) -> SpatialIndex:
    """
    Constrói e cacheia o índice espacial.
    Prefixo _ nos params evita serialização pelo Streamlit.
    O param version força invalidação quando o código muda.
    """
    return SpatialIndex(_squares_gdf, _pdvs_gdf)

