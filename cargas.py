##### LIBRERÍAS #####

import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from io import BytesIO
import plotly.express as px


##### CONFIGURACIÓN DE PÁGINA #####

st.set_page_config(
    page_title="ENESEM - Asignación de Cargas",
    page_icon="📊",
    layout="wide",
)

st.title("Asignación Equilibrada de Empresas para Revisores de la Calidad")
st.markdown(
    """
    Herramienta para distribuir cargas de revisión de inconsistencias de la ENESEM.
    Permite trabajar con **Coordinaciones Zonales** (con continuidad del revisor)
    y con **Planta Central** (asignación nueva equilibrada).
    """
)


##### FUNCIONES GENERALES #####

def normalizar_id(valor) -> str:
    """Normaliza identificadores para evitar problemas por tipos numéricos o espacios."""
    if pd.isna(valor):
        return ""

    if isinstance(valor, (int, np.integer)):
        return str(int(valor))

    if isinstance(valor, (float, np.floating)) and float(valor).is_integer():
        return str(int(valor))

    texto = str(valor).strip()
    return texto[:-2] if texto.endswith(".0") else texto


def columnas_archivo(df: pd.DataFrame) -> list[str]:
    """Devuelve nombres de columnas como texto."""
    return [str(col) for col in df.columns]


def sugerir_columna(columnas: list[str], candidatos: list[str]) -> int:
    """
    Busca una columna probable.
    Si no encuentra una coincidencia, devuelve la primera.
    """
    columnas_lower = [c.lower().strip() for c in columnas]

    for candidato in candidatos:
        candidato_lower = candidato.lower()
        if candidato_lower in columnas_lower:
            return columnas_lower.index(candidato_lower)

    for i, columna in enumerate(columnas_lower):
        if any(candidato.lower() in columna for candidato in candidatos):
            return i

    return 0


def leer_excel(archivo) -> pd.DataFrame:
    """Lee la primera hoja del Excel."""
    return pd.read_excel(archivo)


def preparar_base_actual(df: pd.DataFrame, columna_id: str):
    """
    Prepara la base actual.
    Se asume que cada fila representa una inconsistencia/error.
    """
    salida = df.copy()
    salida[columna_id] = salida[columna_id].map(normalizar_id)

    filas_sin_id = int((salida[columna_id] == "").sum())
    salida = salida[salida[columna_id] != ""].copy()

    errores_por_empresa = (
        salida.groupby(columna_id, sort=False)
        .size()
        .rename("errores_empresa")
    )

    return salida, errores_por_empresa, filas_sin_id


def distribuir_objetivo(
    total: int,
    n_personas: int,
    carga_fija: np.ndarray | None = None,
) -> np.ndarray:
    """
    Distribuye un total entero de la forma más homogénea posible.
    Si existen cargas fijas, el residuo se entrega primero a quienes
    parten con menor carga.
    """
    if carga_fija is None:
        carga_fija = np.zeros(n_personas, dtype=int)

    base, residuo = divmod(total, n_personas)
    objetivo = np.full(n_personas, base, dtype=int)

    orden = np.argsort(carga_fija, kind="stable")

    for indice in orden[:residuo]:
        objetivo[indice] += 1

    return objetivo


def optimizar_asignacion(
    empresas_nuevas: list[str],
    errores_dict: dict,
    revisores: list[str],
    empresas_fijas: np.ndarray,
    errores_fijos: np.ndarray,
    total_empresas: int,
    total_errores: int,
    peso_empresas: float = 1.0,
    peso_errores: float = 1.0,
):
    """
    Optimiza la asignación de empresas indivisibles.

    Objetivos:
    - aproximar el número de empresas al objetivo de cada revisor;
    - aproximar el número de errores al objetivo de cada revisor.

    Las cargas fijas ya están asignadas y solo se optimizan empresas_nuevas.
    """
    m = len(revisores)
    n = len(empresas_nuevas)

    objetivo_empresas = distribuir_objetivo(
        total_empresas,
        m,
        empresas_fijas,
    )

    objetivo_errores = distribuir_objetivo(
        total_errores,
        m,
        errores_fijos,
    )

    # Si no hay empresas nuevas, no es necesario optimizar.
    if n == 0:
        return {}, objetivo_empresas, objetivo_errores

    pesos_errores = np.array(
        [errores_dict[empresa] for empresa in empresas_nuevas],
        dtype=float,
    )

    # x[i,j] = 1 si la empresa i se asigna al revisor j.
    n_x = n * m

    # Variables de desviación absoluta para empresas y errores.
    inicio_emp_pos = n_x
    inicio_emp_neg = inicio_emp_pos + m
    inicio_err_pos = inicio_emp_neg + m
    inicio_err_neg = inicio_err_pos + m

    n_variables = n_x + 4 * m

    def posicion_x(i, j):
        return i * m + j

    # Función objetivo.
    c = np.zeros(n_variables, dtype=float)

    normalizador_empresas = max(total_empresas / m, 1)
    normalizador_errores = max(total_errores / m, 1)

    for j in range(m):
        c[inicio_emp_pos + j] = peso_empresas / normalizador_empresas
        c[inicio_emp_neg + j] = peso_empresas / normalizador_empresas
        c[inicio_err_pos + j] = peso_errores / normalizador_errores
        c[inicio_err_neg + j] = peso_errores / normalizador_errores

    # Desempate mínimo para soluciones equivalentes.
    for i in range(n):
        for j in range(m):
            c[posicion_x(i, j)] = ((i + j) % m) * 1e-8

    # Restricciones:
    # 1) cada empresa nueva va a una sola persona;
    # 2) balance de número de empresas;
    # 3) balance de número de errores.
    n_restricciones = n + m + m

    A = lil_matrix((n_restricciones, n_variables), dtype=float)
    lb = np.zeros(n_restricciones, dtype=float)
    ub = np.zeros(n_restricciones, dtype=float)

    # 1) Una empresa -> un solo revisor.
    for i in range(n):
        for j in range(m):
            A[i, posicion_x(i, j)] = 1

        lb[i] = 1
        ub[i] = 1

    # 2) Balance de empresas.
    fila_empresas = n

    for j in range(m):
        for i in range(n):
            A[fila_empresas + j, posicion_x(i, j)] = 1

        A[fila_empresas + j, inicio_emp_pos + j] = -1
        A[fila_empresas + j, inicio_emp_neg + j] = 1

        valor = objetivo_empresas[j] - empresas_fijas[j]
        lb[fila_empresas + j] = valor
        ub[fila_empresas + j] = valor

    # 3) Balance de errores.
    fila_errores = n + m

    for j in range(m):
        for i in range(n):
            A[fila_errores + j, posicion_x(i, j)] = pesos_errores[i]

        A[fila_errores + j, inicio_err_pos + j] = -1
        A[fila_errores + j, inicio_err_neg + j] = 1

        valor = objetivo_errores[j] - errores_fijos[j]
        lb[fila_errores + j] = valor
        ub[fila_errores + j] = valor

    # x binarias; desviaciones continuas no negativas.
    integralidad = np.zeros(n_variables, dtype=int)
    integralidad[:n_x] = 1

    limite_inferior = np.zeros(n_variables, dtype=float)
    limite_superior = np.full(n_variables, np.inf)
    limite_superior[:n_x] = 1

    resultado = milp(
        c=c,
        integrality=integralidad,
        bounds=Bounds(limite_inferior, limite_superior),
        constraints=LinearConstraint(A.tocsr(), lb, ub),
        options={"time_limit": 120},
    )

    if not resultado.success:
        raise RuntimeError(
            f"No se encontró una asignación válida. Detalle: {resultado.message}"
        )

    matriz_x = resultado.x[:n_x].reshape(n, m)

    asignacion_nueva = {
        empresa: revisores[int(np.argmax(matriz_x[i]))]
        for i, empresa in enumerate(empresas_nuevas)
    }

    return asignacion_nueva, objetivo_empresas, objetivo_errores


def construir_resumen(
    empresas_salida: pd.DataFrame,
    columna_id: str,
    columna_revisor: str = "asignado_actual",
) -> pd.DataFrame:
    """Genera un resumen general por revisor."""
    resumen = (
        empresas_salida.groupby(columna_revisor, as_index=False)
        .agg(
            empresas=(columna_id, "nunique"),
            errores=("errores_empresa", "sum"),
        )
        .rename(columns={columna_revisor: "revisor"})
    )

    resumen["promedio_errores_empresa"] = (
        resumen["errores"] / resumen["empresas"]
    )

    return resumen


def validar_empresa_unica(
    asignacion_filas: pd.DataFrame,
    columna_id: str,
    columna_revisor: str = "asignado_actual",
) -> int:
    """Cuenta empresas que quedaron asignadas a más de una persona."""
    validacion = (
        asignacion_filas.groupby(columna_id)[columna_revisor]
        .nunique()
    )

    return int((validacion > 1).sum())


def metricas_equilibrio(resumen: pd.DataFrame):
    """Calcula diferencias máximas entre revisores."""
    diferencia_empresas = int(
        resumen["empresas"].max() - resumen["empresas"].min()
    )

    diferencia_errores = int(
        resumen["errores"].max() - resumen["errores"].min()
    )

    return diferencia_empresas, diferencia_errores


def mostrar_graficos_generales(resumen: pd.DataFrame):
    """Muestra gráficos simples de empresas y errores."""
    col1, col2 = st.columns(2)

    with col1:
        fig_empresas = px.bar(
            resumen,
            x="revisor",
            y="empresas",
            title="Empresas por Revisor",
            labels={
                "revisor": "Revisor",
                "empresas": "Cantidad de Empresas",
            },
            text_auto=True,
        )
        st.plotly_chart(fig_empresas, use_container_width=True)

    with col2:
        fig_errores = px.bar(
            resumen,
            x="revisor",
            y="errores",
            title="Inconsistencias por Revisor",
            labels={
                "revisor": "Revisor",
                "errores": "Cantidad de Inconsistencias",
            },
            text_auto=True,
        )
        st.plotly_chart(fig_errores, use_container_width=True)


def generar_excel_zonal(
    resumen: pd.DataFrame,
    empresas_salida: pd.DataFrame,
    asignacion_filas: pd.DataFrame,
    continuidad: pd.DataFrame,
) -> bytes:
    """Genera el Excel de salida para Coordinaciones Zonales."""
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        resumen.to_excel(writer, sheet_name="Resumen", index=False)
        empresas_salida.to_excel(writer, sheet_name="Empresas", index=False)
        asignacion_filas.to_excel(writer, sheet_name="Asignacion", index=False)
        continuidad.to_excel(writer, sheet_name="Continuidad", index=False)

    output.seek(0)
    return output.getvalue()


def generar_excel_central(
    resumen: pd.DataFrame,
    empresas_salida: pd.DataFrame,
    asignacion_filas: pd.DataFrame,
) -> bytes:
    """Genera el Excel de salida para Planta Central."""
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        resumen.to_excel(writer, sheet_name="Resumen", index=False)
        empresas_salida.to_excel(writer, sheet_name="Empresas", index=False)
        asignacion_filas.to_excel(writer, sheet_name="Asignacion", index=False)

    output.seek(0)
    return output.getvalue()


##### INTERFAZ PRINCIPAL #####

tab_zonal, tab_central = st.tabs(
    [
        "🏢 Coordinaciones Zonales",
        "🏛️ Planta Central",
    ]
)


# ============================================================
# MÓDULO 1: COORDINACIONES ZONALES
# ============================================================

with tab_zonal:
    st.header("Coordinaciones Zonales")
    st.caption(
        """
        Mantiene la continuidad de las empresas que ya tenían revisor
        y distribuye las empresas nuevas buscando equilibrio de empresas
        e inconsistencias.
        """
    )

    col_archivo_1, col_archivo_2 = st.columns(2)

    with col_archivo_1:
        archivo_actual_zonal = st.file_uploader(
            "Matriz de repartición actual",
            type=["xlsx"],
            key="archivo_actual_zonal",
        )

    with col_archivo_2:
        archivo_anterior_zonal = st.file_uploader(
            "Matriz de asignación anterior",
            type=["xlsx"],
            key="archivo_anterior_zonal",
        )

    if archivo_actual_zonal and archivo_anterior_zonal:
        try:
            actual_raw_zonal = leer_excel(archivo_actual_zonal)
            anterior_raw_zonal = leer_excel(archivo_anterior_zonal)

            columnas_actuales = columnas_archivo(actual_raw_zonal)
            columnas_anteriores = columnas_archivo(anterior_raw_zonal)

            st.subheader("Configuración de columnas")

            c1, c2 = st.columns(2)

            with c1:
                indice_id_actual = sugerir_columna(
                    columnas_actuales,
                    [
                        "id_empresa",
                        "inec_identificador_empresa",
                        "identificador_empresa",
                        "ruc",
                    ],
                )

                col_id_actual = st.selectbox(
                    "Columna que identifica a la empresa",
                    columnas_actuales,
                    index=indice_id_actual,
                    key="zonal_id_actual",
                )

            with c2:
                indice_id_anterior = sugerir_columna(
                    columnas_anteriores,
                    [
                        "id_empresa",
                        "inec_identificador_empresa",
                        "identificador_empresa",
                        "ruc",
                    ],
                )

                col_id_anterior = st.selectbox(
                    "Columna de empresa en la matriz anterior",
                    columnas_anteriores,
                    index=indice_id_anterior,
                    key="zonal_id_anterior",
                )

            indice_revisor = sugerir_columna(
                columnas_anteriores,
                [
                    "carga anterior",
                    "carga de junio",
                    "revisor",
                    "asignado",
                    "responsable",
                ],
            )

            col_revisor_anterior = st.selectbox(
                "Columna del revisor asignado anteriormente",
                columnas_anteriores,
                index=indice_revisor,
                key="zonal_revisor_anterior",
            )

            with st.expander("Configuración avanzada"):
                peso_empresas_zonal = st.slider(
                    "Peso del equilibrio de empresas",
                    0.0,
                    5.0,
                    1.0,
                    step=0.1,
                    key="peso_empresas_zonal",
                )

                peso_errores_zonal = st.slider(
                    "Peso del equilibrio de inconsistencias",
                    0.0,
                    5.0,
                    1.0,
                    step=0.1,
                    key="peso_errores_zonal",
                )

            if st.button(
                "Ejecutar asignación zonal",
                type="primary",
                key="boton_zonal",
            ):
                with st.spinner("Asignando carga equilibrada..."):
                    actual, errores_por_empresa, filas_sin_id = preparar_base_actual(
                        actual_raw_zonal,
                        col_id_actual,
                    )

                    anterior = anterior_raw_zonal.copy()
                    anterior[col_id_anterior] = anterior[col_id_anterior].map(
                        normalizar_id
                    )

                    anterior = anterior[
                        anterior[col_id_anterior] != ""
                    ].copy()

                    anterior = anterior[
                        anterior[col_revisor_anterior].notna()
                    ].copy()

                    anterior[col_revisor_anterior] = (
                        anterior[col_revisor_anterior]
                        .astype(str)
                        .str.strip()
                    )

                    anterior = anterior[
                        anterior[col_revisor_anterior] != ""
                    ].copy()

                    if filas_sin_id > 0:
                        st.warning(
                            f"Se excluyeron {filas_sin_id} filas sin identificador de empresa."
                        )

                    conflictos = (
                        anterior.groupby(col_id_anterior)[col_revisor_anterior]
                        .nunique()
                    )

                    ids_conflictivos = conflictos[
                        conflictos > 1
                    ].index.tolist()

                    if ids_conflictivos:
                        raise ValueError(
                            "Hay empresas con más de un revisor en la matriz anterior. "
                            f"Ejemplos: {ids_conflictivos[:10]}"
                        )

                    mapa_anterior = (
                        anterior.drop_duplicates(col_id_anterior)
                        .set_index(col_id_anterior)[col_revisor_anterior]
                        .to_dict()
                    )

                    revisores = (
                        anterior[col_revisor_anterior]
                        .drop_duplicates()
                        .tolist()
                    )

                    if len(revisores) < 2:
                        raise ValueError(
                            "Se requieren al menos dos revisores en la matriz anterior."
                        )

                    errores_dict = errores_por_empresa.to_dict()

                    # Una fila por empresa.
                    empresas = (
                        actual.groupby(
                            col_id_actual,
                            as_index=False,
                            sort=False,
                        )
                        .first()
                    )

                    empresas["errores_empresa"] = (
                        empresas[col_id_actual].map(errores_dict)
                    )

                    ids_actuales = set(empresas[col_id_actual])

                    asignacion_fija = {
                        empresa: revisor
                        for empresa, revisor in mapa_anterior.items()
                        if empresa in ids_actuales
                    }

                    indice_revisor_dict = {
                        revisor: i
                        for i, revisor in enumerate(revisores)
                    }

                    n_revisores = len(revisores)

                    empresas_fijas = np.zeros(
                        n_revisores,
                        dtype=int,
                    )

                    errores_fijos = np.zeros(
                        n_revisores,
                        dtype=int,
                    )

                    for empresa, revisor in asignacion_fija.items():
                        j = indice_revisor_dict[revisor]
                        empresas_fijas[j] += 1
                        errores_fijos[j] += int(
                            errores_dict[empresa]
                        )

                    empresas_nuevas = [
                        empresa
                        for empresa in empresas[col_id_actual]
                        if empresa not in asignacion_fija
                    ]

                    total_empresas = len(empresas)
                    total_errores = int(
                        empresas["errores_empresa"].sum()
                    )

                    asignacion_nueva, objetivo_empresas, objetivo_errores = (
                        optimizar_asignacion(
                            empresas_nuevas=empresas_nuevas,
                            errores_dict=errores_dict,
                            revisores=revisores,
                            empresas_fijas=empresas_fijas,
                            errores_fijos=errores_fijos,
                            total_empresas=total_empresas,
                            total_errores=total_errores,
                            peso_empresas=peso_empresas_zonal,
                            peso_errores=peso_errores_zonal,
                        )
                    )

                    asignacion_final = {
                        **asignacion_fija,
                        **asignacion_nueva,
                    }

                    empresas_salida = empresas.copy()

                    empresas_salida["carga_anterior"] = (
                        empresas_salida[col_id_actual]
                        .map(mapa_anterior)
                        .fillna("")
                    )

                    empresas_salida["asignado_actual"] = (
                        empresas_salida[col_id_actual]
                        .map(asignacion_final)
                    )

                    empresas_salida["criterio_asignacion"] = np.where(
                        empresas_salida[col_id_actual].isin(
                            asignacion_fija
                        ),
                        "Continuidad carga anterior",
                        "Asignación equilibrada",
                    )

                    empresas_salida["continuidad_conservada"] = np.where(
                        empresas_salida[
                            "criterio_asignacion"
                        ].eq("Continuidad carga anterior"),
                        np.where(
                            empresas_salida[
                                "carga_anterior"
                            ].eq(
                                empresas_salida[
                                    "asignado_actual"
                                ]
                            ),
                            "Sí",
                            "No",
                        ),
                        "No aplica",
                    )

                    asignacion_filas = actual.copy()

                    asignacion_filas["errores_empresa"] = (
                        asignacion_filas[col_id_actual]
                        .map(errores_dict)
                    )

                    asignacion_filas["carga_anterior"] = (
                        asignacion_filas[col_id_actual]
                        .map(mapa_anterior)
                        .fillna("")
                    )

                    asignacion_filas["asignado_actual"] = (
                        asignacion_filas[col_id_actual]
                        .map(asignacion_final)
                    )

                    asignacion_filas["criterio_asignacion"] = np.where(
                        asignacion_filas[col_id_actual].isin(
                            asignacion_fija
                        ),
                        "Continuidad carga anterior",
                        "Asignación equilibrada",
                    )

                    resumen = construir_resumen(
                        empresas_salida,
                        col_id_actual,
                    )

                    continuidad_resumen = (
                        empresas_salida[
                            empresas_salida[
                                "criterio_asignacion"
                            ].eq(
                                "Continuidad carga anterior"
                            )
                        ]
                        .groupby(
                            "asignado_actual",
                            as_index=False,
                        )
                        .agg(
                            empresas_continuidad=(
                                col_id_actual,
                                "nunique",
                            ),
                            errores_continuidad=(
                                "errores_empresa",
                                "sum",
                            ),
                        )
                        .rename(
                            columns={
                                "asignado_actual": "revisor"
                            }
                        )
                    )

                    resumen = (
                        resumen.merge(
                            continuidad_resumen,
                            on="revisor",
                            how="left",
                        )
                        .fillna(
                            {
                                "empresas_continuidad": 0,
                                "errores_continuidad": 0,
                            }
                        )
                    )

                    resumen["empresas_continuidad"] = (
                        resumen["empresas_continuidad"]
                        .astype(int)
                    )

                    resumen["errores_continuidad"] = (
                        resumen["errores_continuidad"]
                        .astype(int)
                    )

                    resumen["empresas_nuevas"] = (
                        resumen["empresas"]
                        - resumen["empresas_continuidad"]
                    )

                    resumen["errores_nuevos"] = (
                        resumen["errores"]
                        - resumen["errores_continuidad"]
                    )

                    continuidad = empresas_salida[
                        empresas_salida[
                            "criterio_asignacion"
                        ].eq("Continuidad carga anterior")
                    ].copy()

                    empresas_divididas = validar_empresa_unica(
                        asignacion_filas,
                        col_id_actual,
                    )

                    diferencia_empresas, diferencia_errores = (
                        metricas_equilibrio(resumen)
                    )

                    st.success("Asignación zonal terminada.")

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric(
                        "Empresas",
                        total_empresas,
                    )

                    m2.metric(
                        "Inconsistencias",
                        total_errores,
                    )

                    m3.metric(
                        "Empresas con continuidad",
                        len(asignacion_fija),
                    )

                    m4.metric(
                        "Empresas divididas",
                        empresas_divididas,
                    )

                    st.subheader("Resumen de asignación")
                    st.dataframe(
                        resumen,
                        use_container_width=True,
                    )

                    st.caption(
                        f"Diferencia máxima entre revisores: "
                        f"{diferencia_empresas} empresa(s) y "
                        f"{diferencia_errores} inconsistencia(s)."
                    )

                    mostrar_graficos_generales(resumen)

                    excel_zonal = generar_excel_zonal(
                        resumen,
                        empresas_salida,
                        asignacion_filas,
                        continuidad,
                    )

                    st.download_button(
                        label="📥 Descargar asignación zonal",
                        data=excel_zonal,
                        file_name=(
                            "reparticion_equilibrada_con_continuidad.xlsx"
                        ),
                        mime=(
                            "application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sheet"
                        ),
                        key="descarga_zonal",
                    )

        except Exception as e:
            st.error(f"Error: {str(e)}")

    else:
        st.info(
            "Cargue la matriz actual y la matriz anterior para comenzar."
        )


# ============================================================
# MÓDULO 2: PLANTA CENTRAL
# ============================================================

with tab_central:
    st.header("Planta Central")
    st.caption(
        """
        Asigna una matriz nueva entre 2 y 10 revisores.
        Cada empresa se mantiene completa: todos sus errores quedan con
        la misma persona. El algoritmo busca igualar simultáneamente
        número de empresas y número de inconsistencias.
        """
    )

    archivo_central = st.file_uploader(
        "Matriz de inconsistencias",
        type=["xlsx"],
        key="archivo_central",
    )

    if archivo_central:
        try:
            central_raw = leer_excel(archivo_central)
            columnas_central = columnas_archivo(central_raw)

            st.subheader("1. Identificación de empresas")

            indice_id_central = sugerir_columna(
                columnas_central,
                [
                    "inec_identificador_empresa",
                    "id_empresa",
                    "identificador_empresa",
                    "ruc",
                ],
            )

            col_id_central = st.selectbox(
                "Seleccione la columna que identifica a la empresa",
                columnas_central,
                index=indice_id_central,
                key="central_id",
            )

            central_preparada, errores_central, filas_sin_id_central = (
                preparar_base_actual(
                    central_raw,
                    col_id_central,
                )
            )

            total_empresas_central = int(
                errores_central.shape[0]
            )

            total_errores_central = int(
                errores_central.sum()
            )

            if filas_sin_id_central > 0:
                st.warning(
                    f"La matriz contiene {filas_sin_id_central} fila(s) "
                    "sin identificador de empresa. No serán asignadas."
                )

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Empresas únicas detectadas",
                total_empresas_central,
            )

            p2.metric(
                "Inconsistencias detectadas",
                total_errores_central,
            )

            promedio = (
                total_errores_central / total_empresas_central
                if total_empresas_central > 0
                else 0
            )

            p3.metric(
                "Promedio inconsistencias/empresa",
                f"{promedio:.2f}",
            )

            with st.expander("Vista previa de la matriz"):
                st.dataframe(
                    central_raw.head(10),
                    use_container_width=True,
                )

            st.subheader("2. Revisores")

            n_revisores_central = st.number_input(
                "Número de personas que realizarán la validación",
                min_value=2,
                max_value=10,
                value=5,
                step=1,
                key="n_revisores_central",
            )

            n_revisores_central = int(
                n_revisores_central
            )

            if total_empresas_central < n_revisores_central:
                st.error(
                    "No existen suficientes empresas para asignar "
                    "al menos una empresa a cada revisor."
                )
            else:
                revisores_central = []

                st.markdown("**Nombres de los revisores**")

                columnas_nombres = st.columns(2)

                for i in range(n_revisores_central):
                    with columnas_nombres[i % 2]:
                        nombre = st.text_input(
                            f"Revisor {i + 1}",
                            value=f"Revisor {i + 1}",
                            key=f"nombre_revisor_central_{i}",
                        )

                    revisores_central.append(nombre.strip())

                nombres_validos = all(
                    nombre != ""
                    for nombre in revisores_central
                )

                nombres_unicos = (
                    len(set(revisores_central))
                    == len(revisores_central)
                )

                if not nombres_validos:
                    st.error(
                        "Todos los revisores deben tener un nombre."
                    )

                if not nombres_unicos:
                    st.error(
                        "Los nombres de los revisores deben ser distintos."
                    )

                # Objetivos teóricos antes de optimizar.
                objetivo_empresas_previo = distribuir_objetivo(
                    total_empresas_central,
                    n_revisores_central,
                )

                objetivo_errores_previo = distribuir_objetivo(
                    total_errores_central,
                    n_revisores_central,
                )

                st.subheader("3. Objetivo de equilibrio")

                o1, o2 = st.columns(2)

                o1.info(
                    "Empresas objetivo por persona: "
                    f"{objetivo_empresas_previo.min()}–"
                    f"{objetivo_empresas_previo.max()}"
                )

                o2.info(
                    "Inconsistencias objetivo por persona: "
                    f"{objetivo_errores_previo.min()}–"
                    f"{objetivo_errores_previo.max()}"
                )

                with st.expander(
                    "Configuración avanzada de equilibrio"
                ):
                    st.caption(
                        """
                        Por defecto ambos criterios tienen la misma importancia.
                        Puede modificarlos si en algún operativo se desea priorizar
                        empresas o inconsistencias.
                        """
                    )

                    peso_empresas_central = st.slider(
                        "Peso del equilibrio de empresas",
                        0.0,
                        5.0,
                        1.0,
                        step=0.1,
                        key="peso_empresas_central",
                    )

                    peso_errores_central = st.slider(
                        "Peso del equilibrio de inconsistencias",
                        0.0,
                        5.0,
                        1.0,
                        step=0.1,
                        key="peso_errores_central",
                    )

                if st.button(
                    "Generar asignación para Planta Central",
                    type="primary",
                    key="boton_central",
                    disabled=(
                        not nombres_validos
                        or not nombres_unicos
                    ),
                ):
                    with st.spinner(
                        "Buscando la combinación más equilibrada..."
                    ):
                        # Una fila por empresa, conservando las demás columnas.
                        empresas_central = (
                            central_preparada.groupby(
                                col_id_central,
                                as_index=False,
                                sort=False,
                            )
                            .first()
                        )

                        errores_dict_central = (
                            errores_central.to_dict()
                        )

                        empresas_central["errores_empresa"] = (
                            empresas_central[col_id_central]
                            .map(errores_dict_central)
                        )

                        lista_empresas = (
                            empresas_central[
                                col_id_central
                            ].tolist()
                        )

                        empresas_fijas_central = np.zeros(
                            n_revisores_central,
                            dtype=int,
                        )

                        errores_fijos_central = np.zeros(
                            n_revisores_central,
                            dtype=int,
                        )

                        (
                            asignacion_central,
                            objetivo_empresas,
                            objetivo_errores,
                        ) = optimizar_asignacion(
                            empresas_nuevas=lista_empresas,
                            errores_dict=errores_dict_central,
                            revisores=revisores_central,
                            empresas_fijas=empresas_fijas_central,
                            errores_fijos=errores_fijos_central,
                            total_empresas=total_empresas_central,
                            total_errores=total_errores_central,
                            peso_empresas=peso_empresas_central,
                            peso_errores=peso_errores_central,
                        )

                        empresas_salida_central = (
                            empresas_central.copy()
                        )

                        empresas_salida_central[
                            "asignado_actual"
                        ] = (
                            empresas_salida_central[
                                col_id_central
                            ]
                            .map(asignacion_central)
                        )

                        empresas_salida_central[
                            "criterio_asignacion"
                        ] = "Asignación equilibrada Planta Central"

                        asignacion_filas_central = (
                            central_preparada.copy()
                        )

                        asignacion_filas_central[
                            "errores_empresa"
                        ] = (
                            asignacion_filas_central[
                                col_id_central
                            ]
                            .map(errores_dict_central)
                        )

                        asignacion_filas_central[
                            "asignado_actual"
                        ] = (
                            asignacion_filas_central[
                                col_id_central
                            ]
                            .map(asignacion_central)
                        )

                        asignacion_filas_central[
                            "criterio_asignacion"
                        ] = "Asignación equilibrada Planta Central"

                        resumen_central = construir_resumen(
                            empresas_salida_central,
                            col_id_central,
                        )

                        # Ordenar según el orden escrito por el usuario.
                        orden_revisores = {
                            revisor: i
                            for i, revisor in enumerate(
                                revisores_central
                            )
                        }

                        resumen_central["orden"] = (
                            resumen_central["revisor"]
                            .map(orden_revisores)
                        )

                        resumen_central = (
                            resumen_central.sort_values("orden")
                            .drop(columns="orden")
                            .reset_index(drop=True)
                        )

                        empresas_divididas_central = (
                            validar_empresa_unica(
                                asignacion_filas_central,
                                col_id_central,
                            )
                        )

                        (
                            diferencia_empresas_central,
                            diferencia_errores_central,
                        ) = metricas_equilibrio(
                            resumen_central
                        )

                        st.success(
                            "Asignación para Planta Central terminada."
                        )

                        r1, r2, r3, r4 = st.columns(4)

                        r1.metric(
                            "Empresas",
                            total_empresas_central,
                        )

                        r2.metric(
                            "Inconsistencias",
                            total_errores_central,
                        )

                        r3.metric(
                            "Diferencia máx. empresas",
                            diferencia_empresas_central,
                        )

                        r4.metric(
                            "Diferencia máx. errores",
                            diferencia_errores_central,
                        )

                        if empresas_divididas_central == 0:
                            st.success(
                                "✅ Ninguna empresa fue dividida entre revisores."
                            )
                        else:
                            st.error(
                                f"Se detectaron {empresas_divididas_central} "
                                "empresa(s) asignadas a más de una persona."
                            )

                        if (
                            diferencia_empresas_central <= 1
                            and diferencia_errores_central <= 1
                        ):
                            st.success(
                                "🎯 La distribución obtenida es prácticamente perfecta."
                            )
                        elif diferencia_empresas_central <= 1:
                            st.info(
                                "El número de empresas quedó equilibrado. "
                                "La diferencia restante en errores se debe a "
                                "la cantidad de inconsistencias concentradas "
                                "en determinadas empresas."
                            )

                        st.subheader("Resumen de asignación")

                        st.dataframe(
                            resumen_central,
                            use_container_width=True,
                        )

                        mostrar_graficos_generales(
                            resumen_central
                        )

                        excel_central = generar_excel_central(
                            resumen_central,
                            empresas_salida_central,
                            asignacion_filas_central,
                        )

                        st.download_button(
                            label=(
                                "📥 Descargar asignación Planta Central"
                            ),
                            data=excel_central,
                            file_name=(
                                "asignacion_equilibrada_planta_central.xlsx"
                            ),
                            mime=(
                                "application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet"
                            ),
                            key="descarga_central",
                        )

        except Exception as e:
            st.error(f"Error: {str(e)}")

    else:
        st.info(
            "Cargue una matriz de inconsistencias para comenzar."
        )
