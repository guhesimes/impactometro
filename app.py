"""
Impactometro - Motor de Simulacao Territorial (Upload Version)
================================================================
Versao com upload de dados pela interface.
Cada usuario faz upload dos seus proprios CSVs e o pre-processamento
acontece on-the-fly.

Executar com:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
import streamlit.components.v1 as components
from streamlit_folium import st_folium
from folium.plugins import Draw
from shapely import wkt
from shapely.geometry import shape as shapely_shape, Point as ShapelyPoint
from shapely.ops import transform as shapely_transform
from io import BytesIO
import traceback
import pyproj

# Engine imports
from engine.data_loader import (
    parse_squares, parse_pdvs, parse_horarios, parse_horarios_df,
    parse_metas, preprocess_acessos, preprocess_pedidos,
    build_square_poc_mapping, is_poc_active,
)
from engine.spatial_index import SpatialIndex, build_spatial_index
from engine.baseline import compute_full_baseline
from engine.simulator import (
    simulate_horario_reduction,
    simulate_polygon_reduction,
    simulate_encerramento,
)
from engine.indicators import compute_deltas
from engine.risk_classifier import classify_risk, summarize_risk, prioritize_squares
from engine.mitigation import suggest_mitigations

pd.set_option('future.no_silent_downcasting', True)

# ---------------------------------------------------------------------------
# Configuracao da pagina
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Impactometro - Simulacao Territorial",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .risk-critico { background-color: #e03131; color: white; padding: 3px 8px; border-radius: 4px; }
    .risk-alto { background-color: #fd7e14; color: white; padding: 3px 8px; border-radius: 4px; }
    .risk-medio { background-color: #fcc419; color: black; padding: 3px 8px; border-radius: 4px; }
    .risk-baixo { background-color: #51cf66; color: white; padding: 3px 8px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Inicializacao de session_state
# ---------------------------------------------------------------------------
def _init_session_state():
    """Garante que todas as chaves de session_state existam."""
    defaults = {
        "data_loaded": False,
        "sim_executed": False,
        "sim_classified": None,
        "sim_suggestions": None,
        "sim_summary": None,
        "sim_description": None,
        "sim_error": None,
        "run_triggered": False,
        "drawn_polygon": None,
        "drawn_polygon_geojson": None,
        # Dados processados
        "squares": None,
        "pdvs": None,
        "horarios": None,
        "horarios_df": None,
        "acessos": None,
        "pedidos": None,
        "mapping": None,
        "metas": None,
        "spatial_idx": None,
        # Tracking de uploads para detectar mudanca de arquivo
        "upload_hashes": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()


# ---------------------------------------------------------------------------
# Upload e processamento de dados
# ---------------------------------------------------------------------------
def _file_hash(uploaded_file) -> str:
    """Gera hash simples para detectar se o arquivo mudou."""
    if uploaded_file is None:
        return ""
    return f"{uploaded_file.name}_{uploaded_file.size}"


def render_upload_sidebar() -> bool:
    """
    Renderiza widgets de upload na sidebar.
    Retorna True se todos os dados estao carregados e prontos.
    """
    st.sidebar.title("🗺️ Impactometro")
    st.sidebar.markdown("**Motor de Simulacao Territorial**")
    st.sidebar.divider()

    if st.session_state.data_loaded:
        # Dados ja carregados — mostrar resumo e opcao de recarregar
        st.sidebar.success("✅ Dados carregados!")
        with st.sidebar.expander("📊 Resumo dos dados", expanded=False):
            st.caption(f"Squares: {len(st.session_state.squares):,}")
            st.caption(f"Parceiros: {len(st.session_state.pdvs):,}")
            st.caption(f"Acessos: {len(st.session_state.acessos):,}")
            st.caption(f"Pedidos: {len(st.session_state.pedidos):,}")
        if st.sidebar.button("🔄 Carregar novos dados", key="btn_reload_data"):
            _clear_all_data()
            st.rerun()
        st.sidebar.divider()
        return True

    # ----- Widgets de upload -----
    st.sidebar.subheader("📁 Upload dos Dados")
    st.sidebar.caption(
        "Faca upload dos 6 arquivos CSV necessarios. "
        "Limite: 500 MB por arquivo."
    )

    file_squares = st.sidebar.file_uploader(
        "base_squares.csv", type=["csv"], key="up_squares",
        help="Arquivo com squares (square_id, geometry_4326, cluster, ...)"
    )
    file_pdvs = st.sidebar.file_uploader(
        "base_pdvs.csv", type=["csv"], key="up_pdvs",
        help="Arquivo com parceiros (poc_id, poc_name, coverage_area, ...)"
    )
    file_horarios = st.sidebar.file_uploader(
        "base_horarios.csv", type=["csv"], key="up_horarios",
        help="Arquivo com horarios (poc_id, week_day, h_00..h_23)"
    )
    file_metas = st.sidebar.file_uploader(
        "base_metas_squares.csv", type=["csv"], key="up_metas",
        help="Arquivo com metas por cluster (separador ;)"
    )
    file_acessos = st.sidebar.file_uploader(
        "base_acessos.csv", type=["csv"], key="up_acessos",
        help="Arquivo com acessos (latitude, longitude, demand_type, ...)"
    )
    file_pedidos = st.sidebar.file_uploader(
        "base_pedidos.csv", type=["csv"], key="up_pedidos",
        help="Arquivo com pedidos (latitude, longitude, order_status_id, ...)"
    )

    all_files = {
        "squares": file_squares,
        "pdvs": file_pdvs,
        "horarios": file_horarios,
        "metas": file_metas,
        "acessos": file_acessos,
        "pedidos": file_pedidos,
    }

    # Contagem de arquivos carregados
    loaded_count = sum(1 for f in all_files.values() if f is not None)
    st.sidebar.progress(loaded_count / 6, text=f"{loaded_count}/6 arquivos")

    if loaded_count < 6:
        missing = [k for k, v in all_files.items() if v is None]
        st.sidebar.warning(f"Faltam: {', '.join(missing)}")
        return False

    # Todos os 6 arquivos presentes — botao de processar
    st.sidebar.divider()
    if st.sidebar.button(
        "⚙️ Processar Dados",
        type="primary",
        use_container_width=True,
        key="btn_process_data",
    ):
        _process_uploaded_data(all_files)
        if st.session_state.data_loaded:
            st.rerun()

    return False


def _process_uploaded_data(files: dict):
    """Processa todos os arquivos uploadados e armazena em session_state."""
    try:
        progress = st.progress(0, text="Iniciando processamento...")

        # PASSO 1: Squares (5%)
        progress.progress(0.02, text="Processando squares...")
        squares = parse_squares(files["squares"])
        st.session_state.squares = squares
        progress.progress(0.08, text=f"Squares: {len(squares):,} carregados")

        # PASSO 2: PDVs (15%)
        progress.progress(0.10, text="Processando parceiros...")
        pdvs = parse_pdvs(files["pdvs"])
        st.session_state.pdvs = pdvs
        progress.progress(0.18, text=f"Parceiros: {len(pdvs):,} carregados")

        # PASSO 3: Horarios (20%)
        progress.progress(0.20, text="Processando horarios...")
        horarios = parse_horarios(files["horarios"])
        files["horarios"].seek(0)
        horarios_df = parse_horarios_df(files["horarios"])
        st.session_state.horarios = horarios
        st.session_state.horarios_df = horarios_df
        progress.progress(0.25, text=f"Horarios: {len(horarios)} parceiros")

        # PASSO 4: Metas (25%)
        progress.progress(0.26, text="Processando metas...")
        metas = parse_metas(files["metas"])
        st.session_state.metas = metas
        progress.progress(0.28, text=f"Metas: {len(metas)} clusters")

        # PASSO 5: Mapeamento square-poc (30%)
        progress.progress(0.30, text="Calculando mapeamento square-parceiros...")
        mapping = build_square_poc_mapping(squares, pdvs)
        st.session_state.mapping = mapping
        progress.progress(0.35, text=f"Mapeamento: {len(mapping):,} squares")

        # PASSO 6: Acessos com spatial join (35% → 75%)
        progress.progress(0.36, text="Processando acessos (spatial join)... Pode levar alguns minutos.")

        def acessos_progress(chunk_num, total_rows, valid_rows):
            # Progresso de 36% a 70%
            pct = min(0.70, 0.36 + chunk_num * 0.04)
            progress.progress(
                pct,
                text=f"Acessos: {total_rows:,} linhas processadas ({valid_rows:,} com square)"
            )

        acessos = preprocess_acessos(files["acessos"], squares, acessos_progress)
        st.session_state.acessos = acessos
        progress.progress(0.72, text=f"Acessos: {len(acessos):,} com square atribuido")

        # PASSO 7: Pedidos com spatial join (75% → 90%)
        progress.progress(0.75, text="Processando pedidos (spatial join)...")

        def pedidos_progress(processed, total):
            pct = min(0.90, 0.75 + (processed / total) * 0.15)
            progress.progress(pct, text=f"Pedidos: {processed:,}/{total:,}")

        pedidos = preprocess_pedidos(files["pedidos"], squares, pedidos_progress)
        st.session_state.pedidos = pedidos
        progress.progress(0.92, text=f"Pedidos: {len(pedidos):,} com square atribuido")

        # PASSO 8: Indice espacial (90% → 100%)
        progress.progress(0.94, text="Construindo indice espacial...")
        spatial_idx = SpatialIndex(squares, pdvs)
        st.session_state.spatial_idx = spatial_idx
        progress.progress(0.98, text="Indice espacial construido!")

        # Concluido
        st.session_state.data_loaded = True
        progress.progress(1.0, text="Processamento concluido!")
        st.success(
            f"✅ Dados processados com sucesso!\n\n"
            f"- **{len(squares):,}** squares\n"
            f"- **{len(pdvs):,}** parceiros\n"
            f"- **{len(acessos):,}** acessos\n"
            f"- **{len(pedidos):,}** pedidos"
        )

    except Exception as e:
        st.error(
            f"❌ Erro ao processar dados:\n\n"
            f"```\n{type(e).__name__}: {e}\n\n{traceback.format_exc()}\n```\n\n"
            f"Verifique se os arquivos CSV estao no formato correto."
        )
        st.session_state.data_loaded = False


def _clear_all_data():
    """Limpa todos os dados carregados da session_state."""
    keys_to_clear = [
        "data_loaded", "squares", "pdvs", "horarios", "horarios_df",
        "acessos", "pedidos", "mapping", "metas", "spatial_idx",
        "sim_executed", "sim_classified", "sim_suggestions",
        "sim_summary", "sim_description", "sim_error", "run_triggered",
        "drawn_polygon", "drawn_polygon_geojson", "upload_hashes",
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    # Reinicializar defaults
    _init_session_state()


# ---------------------------------------------------------------------------
# Callback do botao — roda ANTES do rerun
# ---------------------------------------------------------------------------
def _on_run_clicked():
    """Callback executado ANTES do rerun quando o botao e clicado."""
    st.session_state.run_triggered = True
    st.session_state.sim_error = None


def _on_reset_clicked():
    """Callback para limpar resultados."""
    st.session_state.sim_executed = False
    st.session_state.sim_classified = None
    st.session_state.sim_suggestions = None
    st.session_state.sim_summary = None
    st.session_state.sim_description = None
    st.session_state.sim_error = None
    st.session_state.run_triggered = False
    st.session_state.drawn_polygon = None
    st.session_state.drawn_polygon_geojson = None


# ---------------------------------------------------------------------------
# Sidebar de simulacao (mostrada apos dados carregados)
# ---------------------------------------------------------------------------
def render_sidebar() -> dict | None:
    """Renderiza a sidebar de simulacao e retorna configuracao."""
    pdvs = st.session_state.pdvs

    # --- Selecao do parceiro ---
    st.sidebar.subheader("1. Selecione o Parceiro")

    poc_options = pdvs[["poc_id", "poc_name", "city_name", "state_uf"]].copy()
    poc_options["label"] = (poc_options["poc_id"].astype(str) + " - " +
                            poc_options["poc_name"].str.strip() + " (" +
                            poc_options["city_name"] + "/" +
                            poc_options["state_uf"] + ")")
    poc_options = poc_options.sort_values("label").reset_index(drop=True)
    labels_list = poc_options["label"].tolist()

    selected_label = st.sidebar.selectbox(
        "Parceiro",
        options=labels_list,
        index=None,
        placeholder="Buscar por nome ou ID...",
        key="sel_parceiro"
    )

    if selected_label is None:
        return None

    selected_poc_id = int(selected_label.split(" - ")[0])

    poc_info = pdvs[pdvs["poc_id"] == selected_poc_id].iloc[0]
    st.sidebar.info(
        f"**{poc_info['poc_name'].strip()}**\n\n"
        f"📍 {poc_info['city_name']}/{poc_info['state_uf']}\n\n"
        f"🆔 POC ID: {selected_poc_id}"
    )

    st.sidebar.divider()

    # --- Tipo de simulacao ---
    st.sidebar.subheader("2. Tipo de Alteracao")
    sim_type = st.sidebar.radio(
        "Selecione o tipo",
        options=["Reducao de Horario", "Reducao de Poligono", "Encerramento Total"],
        index=0,
        key="sel_sim_type"
    )

    st.sidebar.divider()

    # --- Parametros ---
    st.sidebar.subheader("3. Parametros")

    if sim_type == "Reducao de Horario":
        _render_horario_params(selected_poc_id)
    elif sim_type == "Reducao de Poligono":
        _render_polygon_params(selected_poc_id)
    else:
        st.sidebar.warning(
            "⚠️ Esta simulacao ira remover completamente o parceiro. "
            "Todos os squares cobertos exclusivamente por ele ficarao descobertos."
        )

    st.sidebar.divider()

    # --- Botoes ---
    st.sidebar.button(
        "🚀 Executar Simulacao",
        type="primary",
        use_container_width=True,
        on_click=_on_run_clicked,
        key="btn_run"
    )

    if st.session_state.sim_executed:
        st.sidebar.button(
            "🔄 Nova Simulacao",
            use_container_width=True,
            on_click=_on_reset_clicked,
            key="btn_reset"
        )

    return {
        "poc_id": selected_poc_id,
        "sim_type": sim_type,
    }


def _render_horario_params(poc_id: int):
    """Renderiza controles para reducao de horario."""
    horarios = st.session_state.horarios
    poc_hours = horarios.get(poc_id, {})

    weekday_names = {
        0: "Domingo", 1: "Segunda", 2: "Terca", 3: "Quarta",
        4: "Quinta", 5: "Sexta", 6: "Sabado"
    }

    st.sidebar.markdown("**Horario atual do parceiro:**")
    for wd in range(7):
        hours = poc_hours.get(wd, [0] * 24)
        active_hours = [h for h in range(24) if hours[h] > 0]
        if active_hours:
            st.sidebar.caption(
                f"{weekday_names[wd]}: {active_hours[0]:02d}h - {active_hours[-1]+1:02d}h"
            )
        else:
            st.sidebar.caption(f"{weekday_names[wd]}: Fechado")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Novo horario (selecione horas ativas):**")

    selected_days = st.sidebar.multiselect(
        "Dias a alterar",
        options=list(range(7)),
        format_func=lambda x: weekday_names[x],
        default=[],
        key="sel_days"
    )

    for wd in selected_days:
        current = poc_hours.get(wd, [0] * 24)
        active_current = [h for h in range(24) if current[h] > 0]

        st.sidebar.slider(
            f"Novo horario - {weekday_names[wd]}",
            min_value=0, max_value=23,
            value=(min(active_current) if active_current else 0,
                   max(active_current) if active_current else 23),
            key=f"slider_{wd}"
        )


def _render_polygon_params(poc_id: int):
    """Renderiza controles para ajuste de poligono."""
    st.sidebar.info(
        "✏️ Use o mapa na area principal para **ajustar** "
        "o poligono de cobertura do parceiro.\n\n"
        "1. Escolha a operacao: **Adicionar** ou **Subtrair** area\n"
        "2. Desenhe a area no mapa\n"
        "3. Clique em **Aplicar**"
    )
    if st.session_state.drawn_polygon is not None:
        st.sidebar.success("✅ Poligono ajustado capturado!")
        if st.sidebar.button("🗑️ Resetar poligono", key="btn_clear_polygon"):
            st.session_state.drawn_polygon = None
            st.session_state.drawn_polygon_geojson = None
            st.rerun()
    else:
        st.sidebar.warning(
            "⚠️ Desenhe e aplique o ajuste no mapa antes de executar."
        )


# ---------------------------------------------------------------------------
# Utilitarios de poligono
# ---------------------------------------------------------------------------
def _circle_to_polygon(center_lon, center_lat, radius_meters):
    """Cria poligono circular a partir de centro + raio em metros."""
    to_3857 = pyproj.Transformer.from_crs(
        "EPSG:4326", "EPSG:3857", always_xy=True
    ).transform
    to_4326 = pyproj.Transformer.from_crs(
        "EPSG:3857", "EPSG:4326", always_xy=True
    ).transform
    center_proj = shapely_transform(to_3857, ShapelyPoint(center_lon, center_lat))
    circle_proj = center_proj.buffer(radius_meters, resolution=64)
    return shapely_transform(to_4326, circle_proj)


def _get_new_polygon_geometry(poc_id, spatial_idx):
    """Obtem a nova geometria do poligono editado/desenhado."""
    drawn = st.session_state.get("drawn_polygon")
    if drawn is None:
        st.warning(
            "Edite ou desenhe o novo poligono no mapa antes de executar."
        )
        return None
    return drawn


def _geojson_feature_to_shapely(feature):
    """Converte um GeoJSON feature (de st_folium Draw) para geometria Shapely."""
    geom = feature.get("geometry", {})
    props = feature.get("properties", {})

    if geom.get("type") == "Point" and "radius" in props:
        center = shapely_shape(geom)
        radius_m = props["radius"]
        return _circle_to_polygon(center.x, center.y, radius_m)
    else:
        return shapely_shape(geom)


def _multipolygon_to_geojson_features(geom):
    """Converte Shapely Polygon/MultiPolygon em lista de GeoJSON features."""
    from shapely.geometry import MultiPolygon as MP, Polygon as PL, mapping
    features = []
    if isinstance(geom, MP):
        for poly in geom.geoms:
            features.append({
                "type": "Feature",
                "properties": {},
                "geometry": mapping(poly),
            })
    elif isinstance(geom, PL):
        features.append({
            "type": "Feature",
            "properties": {},
            "geometry": mapping(geom),
        })
    else:
        features.append({
            "type": "Feature",
            "properties": {},
            "geometry": mapping(geom),
        })
    return features


def render_polygon_editor(poc_id: int):
    """
    Renderiza editor de poligono com abordagem DESENHAR + ADICIONAR/SUBTRAIR.
    """
    spatial_idx = st.session_state.spatial_idx
    poc_geom = spatial_idx.get_poc_geometry(poc_id)

    if poc_geom is None:
        st.error("Poligono do parceiro nao encontrado.")
        return

    if st.session_state.drawn_polygon is not None:
        _show_edited_polygon_preview(poc_id, poc_geom)
        return

    st.markdown("#### ✏️ Ajustar Poligono de Cobertura")

    operation = st.radio(
        "Operacao sobre o poligono original:",
        ["➕ Adicionar area", "➖ Subtrair area"],
        horizontal=True,
        key="polygon_operation",
        help=(
            "**Adicionar**: expande a cobertura do parceiro para uma nova regiao.\n"
            "**Subtrair**: remove uma parte da cobertura atual do parceiro."
        ),
    )
    is_add = "Adicionar" in operation

    if is_add:
        st.info(
            "**Modo: Adicionar area**\n\n"
            "1. **Desenhe um poligono** no mapa (clique no icone de poligono "
            "no canto superior esquerdo)\n"
            "2. Trace a area que deseja **ADICIONAR** a cobertura atual\n"
            "3. Clique no primeiro ponto para fechar o poligono\n"
            "4. Clique em **Aplicar** abaixo do mapa\n\n"
            "🔵 Azul = Cobertura atual (referencia) · "
            "🔴 Vermelho = Area a ser adicionada"
        )
    else:
        st.info(
            "**Modo: Subtrair area**\n\n"
            "1. **Desenhe um poligono** no mapa (clique no icone de poligono "
            "no canto superior esquerdo)\n"
            "2. Trace a area que deseja **REMOVER** da cobertura atual\n"
            "3. Clique no primeiro ponto para fechar o poligono\n"
            "4. Clique em **Aplicar** abaixo do mapa\n\n"
            "🔵 Azul = Cobertura atual (referencia) · "
            "🔴 Vermelho = Area a ser removida"
        )

    center = poc_geom.centroid
    m = folium.Map(
        location=[center.y, center.x],
        zoom_start=12,
        tiles="CartoDB positron",
    )

    folium.GeoJson(
        poc_geom.__geo_interface__,
        style_function=lambda x: {
            "fillColor": "#3388ff",
            "color": "#3388ff",
            "weight": 2,
            "fillOpacity": 0.20,
        },
        tooltip="Poligono Atual do Parceiro",
    ).add_to(m)

    draw_color = "#2ecc71" if is_add else "#e03131"
    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "polygon": {
                "shapeOptions": {
                    "color": draw_color,
                    "fillColor": draw_color,
                    "fillOpacity": 0.3,
                },
            },
            "rectangle": {
                "shapeOptions": {
                    "color": draw_color,
                    "fillColor": draw_color,
                    "fillOpacity": 0.3,
                },
            },
            "circle": {
                "shapeOptions": {
                    "color": draw_color,
                    "fillColor": draw_color,
                    "fillOpacity": 0.3,
                },
            },
            "circlemarker": False,
            "marker": False,
        },
        edit_options={"edit": False, "remove": True},
    ).add_to(m)

    output = st_folium(
        m,
        width=None,
        height=550,
        use_container_width=True,
        key="polygon_editor_map",
    )

    if output and output.get("all_drawings"):
        st.session_state["_last_polygon_drawings"] = output["all_drawings"]

    drawings = st.session_state.get("_last_polygon_drawings")
    has_drawing = drawings is not None and len(drawings) > 0

    col_btn, col_status = st.columns([1, 2])
    with col_btn:
        if st.button(
            "✅ Aplicar" if has_drawing else "⏳ Desenhe uma area no mapa",
            key="btn_apply_polygon_op",
            type="primary" if has_drawing else "secondary",
            disabled=not has_drawing,
            use_container_width=True,
        ):
            _apply_polygon_operation(poc_geom, is_add)

    with col_status:
        if has_drawing:
            n = len(drawings)
            op_label = "adicionar" if is_add else "subtrair"
            st.success(
                f"✅ {n} area(s) desenhada(s) — pronto para **{op_label}**. "
                f"Clique em **Aplicar**."
            )
        else:
            st.caption(
                "Desenhe um poligono no mapa usando as ferramentas do canto "
                "superior esquerdo, depois clique em **Aplicar**."
            )


def _apply_polygon_operation(poc_geom, is_add: bool):
    """Aplica a operacao de adicionar ou subtrair ao poligono original."""
    drawings = st.session_state.get("_last_polygon_drawings")
    if not drawings:
        st.warning("Nenhum poligono desenhado.")
        return

    try:
        from shapely.ops import unary_union as _union
        from shapely.validation import make_valid as _make_valid

        drawn_geoms = []
        for feat in drawings:
            g = _geojson_feature_to_shapely(feat)
            if g is not None and not g.is_empty:
                if not g.is_valid:
                    g = _make_valid(g)
                g = g.buffer(0)
                if not g.is_empty:
                    drawn_geoms.append(g)

        if not drawn_geoms:
            st.warning("Nao foi possivel processar a(s) geometria(s) desenhada(s).")
            return

        drawn_combined = _union(drawn_geoms)
        if not drawn_combined.is_valid:
            drawn_combined = _make_valid(drawn_combined)

        original = poc_geom
        if not original.is_valid:
            original = _make_valid(original)

        if is_add:
            try:
                new_polygon = original.union(drawn_combined)
            except Exception:
                new_polygon = original.buffer(0).union(drawn_combined.buffer(0))
        else:
            try:
                new_polygon = original.difference(drawn_combined)
            except Exception:
                new_polygon = original.buffer(0).difference(drawn_combined.buffer(0))

        if new_polygon.is_empty:
            st.error("A operacao resultou em um poligono vazio. Desenhe uma area menor.")
            return

        if not new_polygon.is_valid:
            new_polygon = _make_valid(new_polygon)

        st.session_state.drawn_polygon = new_polygon
        st.session_state.drawn_polygon_geojson = new_polygon.__geo_interface__
        st.session_state.pop("_last_polygon_drawings", None)
        st.rerun()

    except Exception as e:
        st.error(f"Erro ao processar poligono: {e}")


def _show_edited_polygon_preview(poc_id: int, poc_geom):
    """Exibe preview estatico do poligono editado + metricas + botao reset."""
    drawn = st.session_state.drawn_polygon

    st.markdown("#### ✅ Poligono Editado")

    try:
        to_3857 = pyproj.Transformer.from_crs(
            "EPSG:4326", "EPSG:3857", always_xy=True
        ).transform
        old_area_km2 = shapely_transform(to_3857, poc_geom).area / 1e6
        new_area_km2 = shapely_transform(to_3857, drawn).area / 1e6
        delta_area = old_area_km2 - new_area_km2
        pct = (delta_area / old_area_km2 * 100) if old_area_km2 > 0 else 0

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Area Original", f"{old_area_km2:.1f} km2")
        with col2:
            st.metric("Area Nova", f"{new_area_km2:.1f} km2")
        with col3:
            label = "Reducao" if delta_area > 0 else "Expansao"
            st.metric(label, f"{abs(pct):.0f}%")
        with col4:
            if st.button("🔄 Editar Novamente", key="btn_reedit_polygon"):
                st.session_state.drawn_polygon = None
                st.session_state.drawn_polygon_geojson = None
                st.rerun()
    except Exception:
        st.success("Poligono capturado!")
        if st.button("🔄 Editar Novamente", key="btn_reedit_polygon_fallback"):
            st.session_state.drawn_polygon = None
            st.session_state.drawn_polygon_geojson = None
            st.rerun()

    center = poc_geom.centroid
    m = folium.Map(
        location=[center.y, center.x], zoom_start=12,
        tiles="CartoDB positron",
    )
    folium.GeoJson(
        poc_geom.__geo_interface__,
        style_function=lambda x: {
            "fillColor": "#e03131", "color": "#e03131",
            "weight": 1, "fillOpacity": 0.10, "dashArray": "5 5",
        },
        tooltip="Poligono Original",
    ).add_to(m)
    folium.GeoJson(
        drawn.__geo_interface__,
        style_function=lambda x: {
            "fillColor": "#3388ff", "color": "#3388ff",
            "weight": 2, "fillOpacity": 0.25,
        },
        tooltip="Poligono Editado",
    ).add_to(m)

    components.html(m._repr_html_(), height=400, scrolling=False)

    st.markdown(
        "👈 Clique em **Executar Simulacao** na barra lateral para "
        "calcular o impacto."
    )


# ---------------------------------------------------------------------------
# Execucao da simulacao
# ---------------------------------------------------------------------------
def execute_simulation(config: dict):
    """Executa simulacao completa, armazena tudo em session_state."""
    poc_id = config["poc_id"]
    sim_type = config["sim_type"]

    horarios = st.session_state.horarios
    acessos = st.session_state.acessos
    pedidos = st.session_state.pedidos
    spatial_idx = st.session_state.spatial_idx
    mapping = st.session_state.mapping

    try:
        with st.spinner("Executando simulacao... Isso pode levar alguns segundos."):
            # --- PASSO 1: Rodar simulacao ---
            if sim_type == "Reducao de Horario":
                poc_hours = horarios.get(poc_id, {})
                selected_days = st.session_state.get("sel_days", [])

                if not selected_days:
                    st.warning("Selecione pelo menos um dia para alterar o horario.")
                    st.session_state.run_triggered = False
                    return

                new_horarios = {}
                for wd in selected_days:
                    slider_val = st.session_state.get(f"slider_{wd}", (0, 23))
                    new_hours = [0] * 24
                    for h in range(slider_val[0], slider_val[1] + 1):
                        new_hours[h] = 59
                    new_horarios[wd] = new_hours

                sim_result = simulate_horario_reduction(
                    poc_id=poc_id,
                    new_horarios=new_horarios,
                    original_horarios=horarios,
                    acessos_df=acessos,
                    pedidos_df=pedidos,
                    spatial_idx=spatial_idx,
                    square_poc_mapping=mapping,
                )

            elif sim_type == "Reducao de Poligono":
                new_geom = _get_new_polygon_geometry(poc_id, spatial_idx)
                if new_geom is None:
                    st.session_state.run_triggered = False
                    return

                sim_result = simulate_polygon_reduction(
                    poc_id=poc_id,
                    new_polygon_wkt=new_geom.wkt,
                    original_horarios=horarios,
                    acessos_df=acessos,
                    pedidos_df=pedidos,
                    spatial_idx=spatial_idx,
                    square_poc_mapping=mapping,
                )

            else:  # Encerramento
                sim_result = simulate_encerramento(
                    poc_id=poc_id,
                    original_horarios=horarios,
                    acessos_df=acessos,
                    pedidos_df=pedidos,
                    spatial_idx=spatial_idx,
                    square_poc_mapping=mapping,
                )

            # --- PASSO 2: Calcular baseline ---
            baseline = compute_full_baseline(
                acessos, pedidos, mapping,
                st.session_state.squares, st.session_state.metas,
            )

            # --- PASSO 3: Calcular deltas e classificar risco ---
            deltas = compute_deltas(baseline, sim_result)
            classified = classify_risk(deltas)
            summary = summarize_risk(classified)

            suggestions = suggest_mitigations(
                classified, spatial_idx, horarios,
                st.session_state.pdvs, sim_result.poc_id,
                sim_acessos=sim_result.acessos_reclassified,
                sim_pedidos=sim_result.pedidos_reclassified,
            )

            # --- PASSO 4: Persistir TUDO em session_state ---
            st.session_state.sim_executed = True
            st.session_state.sim_classified = classified
            st.session_state.sim_suggestions = suggestions
            st.session_state.sim_summary = summary
            st.session_state.sim_description = sim_result.description
            st.session_state.sim_error = None

    except Exception as e:
        st.session_state.sim_error = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
        st.session_state.sim_executed = False

    finally:
        st.session_state.run_triggered = False


# ---------------------------------------------------------------------------
# Visualizacao de resultados (le TUDO de session_state)
# ---------------------------------------------------------------------------
def render_persisted_results():
    """Renderiza resultados da simulacao a partir do session_state."""
    classified = st.session_state.sim_classified
    suggestions = st.session_state.sim_suggestions
    summary = st.session_state.sim_summary
    description = st.session_state.sim_description

    if classified is None or (hasattr(classified, 'empty') and classified.empty):
        st.info("Nenhum square afetado pela simulacao. "
                "O parceiro pode nao ter cobertura mapeada nos squares.")
        return

    st.markdown(f"### Resultado da Simulacao: {description}")
    st.divider()

    _render_kpis(summary)
    st.divider()

    _render_map(classified)
    st.divider()

    _render_summary_table(summary)
    st.divider()

    _render_detail_table(classified)
    st.divider()

    _render_suggestions(suggestions)
    st.divider()

    _render_export(classified, suggestions)


def _render_kpis(summary: dict):
    """Renderiza cards de KPIs."""
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Squares Afetados", f"{summary['total_squares_afetados']:,}")

    with col2:
        dc_delta = summary.get("dc_delta", 0)
        st.metric("DC Medio", f"{summary['dc_medio_sim']:.1%}",
                  delta=f"{dc_delta:+.1%}",
                  delta_color="inverse" if dc_delta < 0 else "normal")

    has_pedidos = summary.get("fill_rate_medio_baseline", 0) > 0 or summary.get("fill_rate_medio_sim", 0) > 0

    with col3:
        if has_pedidos:
            fr_delta = summary.get("fill_rate_delta", 0)
            st.metric("Fill Rate Medio", f"{summary['fill_rate_medio_sim']:.1%}",
                      delta=f"{fr_delta:+.1%}",
                      delta_color="inverse" if fr_delta < 0 else "normal")
        else:
            st.metric("Fill Rate Medio", "N/A")
            st.caption("Sem pedidos nos squares")

    with col4:
        if has_pedidos:
            sla_delta = summary.get("sla35_delta", 0)
            st.metric("SLA35 Medio", f"{summary['sla35_medio_sim']:.1%}",
                      delta=f"{sla_delta:+.1%}",
                      delta_color="inverse" if sla_delta < 0 else "normal")
        else:
            st.metric("SLA35 Medio", "N/A")
            st.caption("Sem pedidos nos squares")

    with col5:
        acessos_perdidos = summary.get("acessos_perdidos", 0)
        pct_perda = summary.get("pct_perda_acessos", 0)
        st.metric(
            "Acessos Perdidos",
            f"{acessos_perdidos:,}",
            delta=f"{pct_perda:.1%} do total",
            delta_color="inverse" if acessos_perdidos > 0 else "off",
        )

    st.markdown("#### Distribuicao de Risco")
    risk_cols = st.columns(4)
    risk_order = ["CRITICO", "ALTO", "MEDIO", "BAIXO"]
    risk_icons = {"CRITICO": "🔴", "ALTO": "🟠", "MEDIO": "🟡", "BAIXO": "🟢"}

    for i, level in enumerate(risk_order):
        count = summary.get("squares_por_risco", {}).get(level, 0)
        with risk_cols[i]:
            st.metric(f"{risk_icons[level]} {level}", f"{count} squares")


def _render_map(classified_df: pd.DataFrame):
    """Renderiza mapa interativo com Folium."""
    st.markdown("#### Mapa de Impacto Territorial")

    if classified_df.empty:
        st.info("Sem dados para exibir no mapa.")
        return

    center_lat = classified_df["centroid_lat"].mean()
    center_lon = classified_df["centroid_lon"].mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10,
                   tiles="CartoDB positron")

    risk_colors_map = {
        "CRITICO": "#e03131", "ALTO": "#fd7e14",
        "MEDIO": "#fcc419", "BAIXO": "#51cf66"
    }

    squares_gdf = st.session_state.squares

    for _, row in classified_df.iterrows():
        square_id = row["square_id"]
        risco = row.get("risco_geral", "BAIXO")
        color = risk_colors_map.get(risco, "#888888")

        sq_mask = squares_gdf["square_id"] == square_id
        if not sq_mask.any():
            continue

        geom = squares_gdf.loc[sq_mask, "geometry"].values[0]

        _in_base = row.get('in_delivery_range', 0) or 0
        _in_sim = row.get('in_delivery_range_sim', 0) or 0
        _acessos_perdidos = max(0, int(_in_base - _in_sim))
        _total_ac = int(row.get('total_acessos', 0))
        _pct_perda = (_acessos_perdidos / _total_ac * 100) if _total_ac > 0 else 0

        popup_html = (
            f"<b>Square:</b> {square_id}<br>"
            f"<b>Cluster:</b> {row.get('cluster', 'N/A')}<br>"
            f"<b>Risco:</b> <span style='color:{color};font-weight:bold'>{risco}</span><br>"
            f"<hr>"
            f"<b>DC:</b> {row.get('dc', 0):.1%} -> {row.get('dc_sim', 0):.1%} "
            f"({row.get('dc_delta', 0):+.1%})<br>"
            f"<b>Fill Rate:</b> {row.get('fill_rate', 0):.1%} -> {row.get('fill_rate_sim', 0):.1%} "
            f"({row.get('fill_rate_delta', 0):+.1%})<br>"
            f"<b>SLA35:</b> {row.get('sla35', 0):.1%} -> {row.get('sla35_sim', 0):.1%} "
            f"({row.get('sla35_delta', 0):+.1%})<br>"
            f"<b>Acessos Totais:</b> {_total_ac:,}<br>"
            f"<b>Acessos Perdidos:</b> {_acessos_perdidos:,} ({_pct_perda:.1f}%)"
        )

        folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda x, c=color: {
                "fillColor": c, "color": c,
                "weight": 2, "fillOpacity": 0.5,
            },
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{square_id} | Risco: {risco}"
        ).add_to(m)

    components.html(m._repr_html_(), height=520, scrolling=False)


def _render_summary_table(summary: dict):
    """Tabela resumo comparativo."""
    st.markdown("#### Resumo Comparativo (Baseline vs Simulado)")

    has_pedidos = (
        summary.get("fill_rate_medio_baseline", 0) > 0
        or summary.get("fill_rate_medio_sim", 0) > 0
    )

    def _fmt_pct(val, fallback="N/A"):
        if val == 0 and not has_pedidos:
            return fallback
        return f"{val:.2%}"

    data = {
        "Indicador": ["Demand Coverage", "Fill Rate", "SLA 35"],
        "Baseline": [
            f"{summary['dc_medio_baseline']:.2%}",
            _fmt_pct(summary['fill_rate_medio_baseline']),
            _fmt_pct(summary['sla35_medio_baseline']),
        ],
        "Simulado": [
            f"{summary['dc_medio_sim']:.2%}",
            _fmt_pct(summary['fill_rate_medio_sim']),
            _fmt_pct(summary['sla35_medio_sim']),
        ],
        "Delta": [
            f"{summary.get('dc_delta', 0):+.2%}",
            _fmt_pct(summary.get('fill_rate_delta', 0)),
            _fmt_pct(summary.get('sla35_delta', 0)),
        ]
    }
    st.table(pd.DataFrame(data))

    if not has_pedidos:
        st.caption(
            "⚠️ Sem dados de pedidos nos squares afetados. "
            "FR e SLA aparecem como N/A. "
            "Verifique se a base de pedidos cobre esta regiao."
        )


def _render_detail_table(classified_df: pd.DataFrame):
    """Tabela detalhada por square."""
    st.markdown("#### Detalhamento por Square")

    if classified_df.empty:
        st.info("Sem squares afetados.")
        return

    work_df = classified_df.copy()
    if "in_delivery_range" in work_df.columns and "in_delivery_range_sim" in work_df.columns:
        work_df["acessos_perdidos"] = (
            work_df["in_delivery_range"].fillna(0) - work_df["in_delivery_range_sim"].fillna(0)
        ).clip(lower=0).astype(int)
        work_df["pct_perda"] = np.where(
            work_df["total_acessos"] > 0,
            work_df["acessos_perdidos"] / work_df["total_acessos"],
            0.0,
        )
    else:
        work_df["acessos_perdidos"] = 0
        work_df["pct_perda"] = 0.0

    display_cols = [
        "square_id", "cluster", "city_name", "state_uf",
        "risco_geral", "n_parceiros",
        "total_acessos", "acessos_perdidos", "pct_perda",
        "dc", "dc_sim", "dc_delta",
        "total_pedidos", "fill_rate", "fill_rate_sim", "fill_rate_delta",
        "sla35", "sla35_sim", "sla35_delta",
    ]
    available_cols = [c for c in display_cols if c in work_df.columns]
    display_df = work_df[available_cols].copy()

    pct_cols = ["dc", "dc_sim", "dc_delta", "fill_rate", "fill_rate_sim",
                "fill_rate_delta", "sla35", "sla35_sim", "sla35_delta", "pct_perda"]
    for col in pct_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(
                lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"
            )

    col_names = {
        "square_id": "Square ID", "cluster": "Cluster",
        "city_name": "Cidade", "state_uf": "UF",
        "risco_geral": "Risco", "n_parceiros": "Parceiros",
        "total_acessos": "Acessos", "acessos_perdidos": "Acessos Perdidos",
        "pct_perda": "% Perda",
        "dc": "DC Base", "dc_sim": "DC Sim", "dc_delta": "DC Delta",
        "total_pedidos": "Pedidos",
        "fill_rate": "FR Base", "fill_rate_sim": "FR Sim", "fill_rate_delta": "FR Delta",
        "sla35": "SLA Base", "sla35_sim": "SLA Sim", "sla35_delta": "SLA Delta",
    }
    display_df = display_df.rename(columns=col_names)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        risk_filter = st.multiselect(
            "Filtrar por risco",
            options=["CRITICO", "ALTO", "MEDIO", "BAIXO"],
            default=["CRITICO", "ALTO", "MEDIO", "BAIXO"],
            key="filter_risk"
        )
    with col_f2:
        all_clusters = sorted(
            [c for c in classified_df["cluster"].unique() if pd.notna(c)]
        )
        cluster_filter = st.multiselect(
            "Filtrar por cluster",
            options=all_clusters,
            default=all_clusters,
            key="filter_cluster"
        )

    mask = (
        classified_df["risco_geral"].isin(risk_filter) &
        classified_df["cluster"].isin(cluster_filter)
    )
    display_df = display_df[mask.values]

    st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)
    st.caption(f"Exibindo {len(display_df)} de {len(classified_df)} squares afetados")


def _render_suggestions(suggestions_df: pd.DataFrame):
    """Sugestoes de mitigacao com impacto quantificado (detalhado por dia)."""
    st.markdown("#### Sugestoes de Mitigacao")

    if suggestions_df is None or suggestions_df.empty:
        st.info("Sem sugestoes de mitigacao disponiveis.")
        return

    has_impact = "acessos_recuperados" in suggestions_df.columns

    if has_impact:
        totals_mask = (
            (suggestions_df["sugestao_tipo"] == "EXTENSAO_HORARIO_TOTAL")
            | (~suggestions_df["sugestao_tipo"].isin(
                ["EXTENSAO_HORARIO", "EXTENSAO_HORARIO_TOTAL"]
            ))
        )
        summary_df = suggestions_df[totals_mask]
        best_ac = (
            summary_df.groupby("square_id")["acessos_recuperados"]
            .max().sum()
        )
        best_ped = (
            summary_df.groupby("square_id")["pedidos_recuperados"]
            .max().sum()
        )
        if best_ac > 0 or best_ped > 0:
            st.success(
                f"**Potencial de recuperacao (melhor cenario por square):** "
                f"ate **{int(best_ac):,}** acessos e "
                f"**{int(best_ped):,}** pedidos recuperaveis"
            )

    _render_horario_section(suggestions_df, has_impact)
    _render_generic_section(suggestions_df, "EXPANSAO_POLIGONO", has_impact)
    _render_generic_section(suggestions_df, "JA_COBRE", has_impact)
    _render_generic_section(suggestions_df, "SEM_ALTERNATIVA", has_impact)


def _render_horario_section(suggestions_df: pd.DataFrame, has_impact: bool):
    """Renderiza secao de Extensao de Horario com detalhe por dia da semana."""
    day_rows = suggestions_df[
        suggestions_df["sugestao_tipo"] == "EXTENSAO_HORARIO"
    ]
    total_rows = suggestions_df[
        suggestions_df["sugestao_tipo"] == "EXTENSAO_HORARIO_TOTAL"
    ]

    if day_rows.empty and total_rows.empty:
        return

    ref = total_rows if not total_rows.empty else day_rows
    tipo_ac = int(ref["acessos_recuperados"].sum()) if has_impact else 0
    tipo_ped = int(ref["pedidos_recuperados"].sum()) if has_impact else 0
    n_parceiros = ref["poc_sugerido"].nunique() if not ref.empty else 0

    header = f"🕐 Extensao de Horario ({n_parceiros} parceiros"
    if has_impact and tipo_ac > 0:
        header += f" | ~{tipo_ac:,} acessos recuperaveis"
    header += ")"

    with st.expander(header, expanded=True):
        if has_impact and tipo_ac > 0:
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("Acessos Recuperaveis (Total)", f"{tipo_ac:,}")
            with mc2:
                st.metric("Pedidos Recuperaveis (Total)", f"{tipo_ped:,}")
            with mc3:
                avg_dc = (
                    ref["impacto_dc_pp"].mean()
                    if "impacto_dc_pp" in ref.columns else 0
                )
                st.metric("Melhoria DC Media", f"+{avg_dc:.1%}")
            st.markdown("---")

        all_horario = pd.concat([day_rows, total_rows], ignore_index=True)
        groups = all_horario.groupby(
            ["square_id", "poc_sugerido"], sort=False,
        )

        for (sq_id, poc_id), grp in groups:
            poc_nome = grp["poc_nome"].iloc[0] if "poc_nome" in grp.columns else f"Parceiro {poc_id}"
            risco = grp["risco_geral"].iloc[0] if "risco_geral" in grp.columns else ""

            is_total = grp["sugestao_tipo"] == "EXTENSAO_HORARIO_TOTAL"
            per_day = grp[~is_total].copy()
            total_line = grp[is_total].copy()

            st.markdown(
                f"**Parceiro {poc_id}** — {poc_nome} "
                f"| Square `{sq_id}` | Risco: **{risco}**"
            )

            if not per_day.empty:
                display = _build_horario_display(per_day, include_dia=True)
                st.dataframe(
                    display,
                    use_container_width=True,
                    hide_index=True,
                )

            if not total_line.empty:
                t = total_line.iloc[0]
                ac_rec = int(t.get("acessos_recuperados", 0))
                ped_rec = int(t.get("pedidos_recuperados", 0))
                pct_r = t.get("pct_recuperacao", 0)
                dc_d = t.get("impacto_dc_pp", 0)
                fr_d = t.get("impacto_fr_pp", 0)
                sla_d = t.get("impacto_sla_pp", 0)

                tc1, tc2, tc3, tc4, tc5, tc6 = st.columns(6)
                with tc1:
                    st.metric("Acessos Recup.", f"{ac_rec:,}")
                with tc2:
                    st.metric("% Recup.", f"{pct_r:.0%}")
                with tc3:
                    st.metric("DC Delta", f"{dc_d:+.2%}")
                with tc4:
                    st.metric("Pedidos Recup.", f"{ped_rec:,}")
                with tc5:
                    st.metric("FR Delta", f"{fr_d:+.2%}")
                with tc6:
                    st.metric("SLA Delta", f"{sla_d:+.2%}")

            st.markdown("---")


def _build_horario_display(df: pd.DataFrame, include_dia: bool = False):
    """Constroi DataFrame formatado para exibicao de extensao de horario."""
    base_cols = []
    if include_dia and "dia_semana" in df.columns:
        base_cols.append("dia_semana")
    base_cols.append("detalhes")

    impact_cols = [
        "acessos_recuperados", "pct_recuperacao",
        "impacto_dc_pp", "pedidos_recuperados",
        "impacto_fr_pp", "impacto_sla_pp",
    ]
    all_cols = base_cols + [c for c in impact_cols if c in df.columns]
    display = df[all_cols].copy()

    if "pct_recuperacao" in display.columns:
        display["pct_recuperacao"] = display["pct_recuperacao"].apply(
            lambda x: f"{x:.0%}" if pd.notna(x) else "0%"
        )
    for pcol in ["impacto_dc_pp", "impacto_fr_pp", "impacto_sla_pp"]:
        if pcol in display.columns:
            display[pcol] = display[pcol].apply(
                lambda x: f"{x:+.2%}" if pd.notna(x) else "+0.00%"
            )

    col_names = {
        "dia_semana": "Dia",
        "detalhes": "Faixa de Horario",
        "acessos_recuperados": "Acessos Recup.",
        "pct_recuperacao": "% Recup.",
        "impacto_dc_pp": "DC Delta",
        "pedidos_recuperados": "Pedidos Recup.",
        "impacto_fr_pp": "FR Delta",
        "impacto_sla_pp": "SLA Delta",
    }
    display = display.rename(columns=col_names)
    return display


def _render_generic_section(
    suggestions_df: pd.DataFrame,
    stype: str,
    has_impact: bool,
):
    """Renderiza secao generica (nao-horario) de sugestoes."""
    subset = suggestions_df[suggestions_df["sugestao_tipo"] == stype]
    if subset.empty:
        return

    icons = {
        "EXPANSAO_POLIGONO": "📐",
        "JA_COBRE": "✅",
        "SEM_ALTERNATIVA": "⚠️",
    }
    labels = {
        "EXPANSAO_POLIGONO": "Expansao de Poligono",
        "JA_COBRE": "Parceiro Ja Cobre",
        "SEM_ALTERNATIVA": "Sem Alternativa",
    }

    tipo_ac = int(subset["acessos_recuperados"].sum()) if has_impact else 0
    tipo_ped = int(subset["pedidos_recuperados"].sum()) if has_impact else 0

    header = (
        f"{icons.get(stype, '📋')} {labels.get(stype, stype)} "
        f"({len(subset)} sugestoes"
    )
    if has_impact and tipo_ac > 0:
        header += f" | ~{tipo_ac:,} acessos recuperaveis"
    header += ")"

    with st.expander(
        header,
        expanded=(stype == "SEM_ALTERNATIVA"),
    ):
        if has_impact and tipo_ac > 0:
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("Acessos Recuperaveis", f"{tipo_ac:,}")
            with mc2:
                st.metric("Pedidos Recuperaveis", f"{tipo_ped:,}")
            with mc3:
                avg_dc = (
                    subset["impacto_dc_pp"].mean()
                    if "impacto_dc_pp" in subset.columns else 0
                )
                st.metric("Melhoria DC Media", f"+{avg_dc:.1%}")
            st.markdown("---")

        base_cols = [
            "square_id", "risco_geral", "poc_sugerido",
            "poc_nome", "detalhes",
        ]
        impact_cols = [
            "acessos_recuperados", "pct_recuperacao",
            "impacto_dc_pp", "pedidos_recuperados",
            "impacto_fr_pp", "impacto_sla_pp",
        ]
        all_cols = base_cols + [
            c for c in impact_cols if c in subset.columns
        ]
        display = subset[all_cols].copy()

        if "pct_recuperacao" in display.columns:
            display["pct_recuperacao"] = display["pct_recuperacao"].apply(
                lambda x: f"{x:.0%}" if pd.notna(x) else "0%"
            )
        for pcol in ["impacto_dc_pp", "impacto_fr_pp", "impacto_sla_pp"]:
            if pcol in display.columns:
                display[pcol] = display[pcol].apply(
                    lambda x: f"{x:+.2%}" if pd.notna(x) else "+0.00%"
                )

        col_names = {
            "square_id": "Square", "risco_geral": "Risco",
            "poc_sugerido": "POC ID", "poc_nome": "Parceiro",
            "detalhes": "Detalhes",
            "acessos_recuperados": "Acessos Recup.",
            "pct_recuperacao": "% Recup.",
            "impacto_dc_pp": "DC Delta",
            "pedidos_recuperados": "Pedidos Recup.",
            "impacto_fr_pp": "FR Delta",
            "impacto_sla_pp": "SLA Delta",
        }
        display = display.rename(columns=col_names)
        st.dataframe(display, use_container_width=True, hide_index=True)


def _render_export(classified_df: pd.DataFrame, suggestions_df: pd.DataFrame):
    """Botoes de exportacao."""
    st.markdown("#### Exportar Resultados")

    col1, col2, col3 = st.columns(3)

    with col1:
        export_cols = [c for c in classified_df.columns
                       if c not in ["poc_ids", "geometry"]]
        csv = classified_df[export_cols].to_csv(index=False)
        st.download_button(
            "📥 Download Deltas (CSV)", data=csv,
            file_name="simulacao_deltas.csv", mime="text/csv",
            use_container_width=True, key="dl_csv"
        )

    with col2:
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            export_cols = [c for c in classified_df.columns
                           if c not in ["poc_ids", "geometry"]]
            classified_df[export_cols].to_excel(
                writer, sheet_name="Deltas", index=False
            )
            if suggestions_df is not None and not suggestions_df.empty:
                suggestions_df.to_excel(
                    writer, sheet_name="Mitigacao", index=False
                )
            summary = st.session_state.sim_summary
            if summary:
                summary_flat = {k: [v] for k, v in summary.items()
                                if not isinstance(v, dict)}
                pd.DataFrame(summary_flat).to_excel(
                    writer, sheet_name="Resumo", index=False
                )

        st.download_button(
            "📥 Download Completo (Excel)", data=buffer.getvalue(),
            file_name="simulacao_completa.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True, key="dl_excel"
        )

    with col3:
        if suggestions_df is not None and not suggestions_df.empty:
            csv_sug = suggestions_df.to_csv(index=False)
            st.download_button(
                "📥 Download Mitigacao (CSV)", data=csv_sug,
                file_name="sugestoes_mitigacao.csv", mime="text/csv",
                use_container_width=True, key="dl_sug"
            )


# ---------------------------------------------------------------------------
# Telas auxiliares
# ---------------------------------------------------------------------------
def render_overview():
    """Visao geral quando nenhum parceiro esta selecionado."""
    st.info("👈 Selecione um parceiro na barra lateral para iniciar uma simulacao.")

    col1, col2, col3, col4 = st.columns(4)
    squares = st.session_state.squares
    pdvs = st.session_state.pdvs
    acessos = st.session_state.acessos
    pedidos = st.session_state.pedidos

    with col1:
        st.metric("Total Squares", f"{len(squares):,}")
    with col2:
        st.metric("Total Parceiros", f"{len(pdvs):,}")
    with col3:
        st.metric("Total Acessos", f"{len(acessos):,}")
    with col4:
        st.metric("Total Pedidos", f"{len(pedidos):,}")

    st.markdown("#### Distribuicao por Cluster")
    cluster_stats = squares.groupby("cluster").size().reset_index(name="count")
    st.bar_chart(cluster_stats.set_index("cluster")["count"])

    st.markdown("#### Metas por Cluster")
    metas = st.session_state.metas.copy()
    metas["meta_dc"] = metas["meta_dc"].apply(lambda x: f"{x:.0%}")
    metas["meta_sla35"] = metas["meta_sla35"].apply(lambda x: f"{x:.0%}")
    metas["meta_fill_rate"] = metas["meta_fill_rate"].apply(lambda x: f"{x:.0%}")
    metas.columns = ["Cluster", "Meta DC", "Meta SLA35", "Meta Fill Rate"]
    st.table(metas)


def render_partner_info(poc_id: int, sim_type: str = ""):
    """Informacoes do parceiro selecionado antes da simulacao."""
    pdvs = st.session_state.pdvs
    spatial_idx = st.session_state.spatial_idx

    poc_info = pdvs[pdvs["poc_id"] == poc_id].iloc[0]

    st.markdown(f"### Parceiro: {poc_info['poc_name'].strip()}")
    st.markdown(f"📍 {poc_info['city_name']}/{poc_info['state_uf']} | 🆔 POC ID: {poc_id}")

    covered_squares = spatial_idx.find_squares_for_poc(poc_id)
    squares_gdf = st.session_state.squares

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Squares Cobertos", len(covered_squares))
    with col2:
        if covered_squares:
            clusters = squares_gdf[squares_gdf["square_id"].isin(covered_squares)]["cluster"]
            st.metric("Clusters", ", ".join(sorted(clusters.unique())))
    with col3:
        pedidos = st.session_state.pedidos
        n_pedidos = pedidos[pedidos["square_id"].isin(covered_squares)].shape[0]
        st.metric("Pedidos nos Squares", f"{n_pedidos:,}")

    st.divider()

    if sim_type == "Reducao de Poligono":
        render_polygon_editor(poc_id)
        return

    if covered_squares:
        st.markdown("#### Cobertura do Parceiro")

        covered_df = squares_gdf[squares_gdf["square_id"].isin(covered_squares)]
        center_lat = covered_df["centroid_lat"].mean()
        center_lon = covered_df["centroid_lon"].mean()

        m = folium.Map(location=[center_lat, center_lon], zoom_start=11,
                       tiles="CartoDB positron")

        poc_geom = spatial_idx.get_poc_geometry(poc_id)
        if poc_geom is not None:
            folium.GeoJson(
                poc_geom.__geo_interface__,
                style_function=lambda x: {
                    "fillColor": "#3388ff", "color": "#3388ff",
                    "weight": 2, "fillOpacity": 0.2,
                },
                tooltip=f"Cobertura POC {poc_id}"
            ).add_to(m)

        for _, sq_row in covered_df.iterrows():
            folium.GeoJson(
                sq_row.geometry.__geo_interface__,
                style_function=lambda x: {
                    "fillColor": "#51cf66", "color": "#51cf66",
                    "weight": 1, "fillOpacity": 0.3,
                },
                tooltip=f"{sq_row['square_id']} ({sq_row['cluster']})"
            ).add_to(m)

        components.html(m._repr_html_(), height=470, scrolling=False)

    st.info("👈 Configure a simulacao na barra lateral e clique em **Executar Simulacao**.")


# ---------------------------------------------------------------------------
# Tela de upload (quando dados nao carregados)
# ---------------------------------------------------------------------------
def render_upload_page():
    """Pagina inicial instruindo o usuario a fazer upload."""
    st.markdown(
        "### 📁 Upload dos Dados\n\n"
        "Para iniciar, faca upload dos **6 arquivos CSV** na barra lateral:\n\n"
        "| Arquivo | Descricao |\n"
        "|---------|----------|\n"
        "| `base_squares.csv` | Squares geograficos (5x5 km) |\n"
        "| `base_pdvs.csv` | Parceiros logisticos e poligonos |\n"
        "| `base_horarios.csv` | Horarios de operacao |\n"
        "| `base_metas_squares.csv` | Metas por cluster |\n"
        "| `base_acessos.csv` | Acessos (demand type) |\n"
        "| `base_pedidos.csv` | Pedidos (orders) |\n\n"
        "Apos fazer upload de todos os arquivos, clique em **Processar Dados**."
    )

    st.markdown("---")
    st.markdown(
        "#### Como funciona?\n\n"
        "1. **Upload**: Faca upload dos seus 6 CSVs na barra lateral\n"
        "2. **Processamento**: O sistema processa e indexa os dados automaticamente\n"
        "3. **Simulacao**: Selecione um parceiro e simule alteracoes\n"
        "4. **Resultados**: Veja o impacto nos KPIs, mapa e sugestoes de mitigacao\n"
        "5. **Exportacao**: Exporte os resultados em CSV ou Excel"
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    st.title("🗺️ Impactometro")
    st.markdown(
        "**Motor de Simulacao Territorial** — Simule o impacto de alteracoes "
        "em parceiros logisticos antes de aprovar mudancas."
    )

    # Fase 1: Upload e processamento
    data_ready = render_upload_sidebar()

    if not data_ready:
        render_upload_page()
        return

    # Fase 2: Sidebar de simulacao
    config = render_sidebar()

    if config is None:
        render_overview()
        return

    # Se o botao foi clicado (flag setada pelo callback), rodar simulacao
    if st.session_state.run_triggered:
        execute_simulation(config)

    # Mostrar erro se houver
    if st.session_state.sim_error:
        st.error(f"Erro na simulacao:\n\n```\n{st.session_state.sim_error}\n```")

    # Mostrar resultados persistidos OU info do parceiro
    if st.session_state.sim_executed:
        render_persisted_results()
    else:
        render_partner_info(config["poc_id"], config.get("sim_type", ""))


if __name__ == "__main__":
    main()

