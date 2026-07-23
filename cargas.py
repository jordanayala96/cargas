##### LIBRERÍAS #####

import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from io import BytesIO
import plotly.express as px


##### CONFIGURACIÓN DE PÁGINA #####
st.set_page_config(page_title="ENESEM - Asignación de Empresas", layout="wide")

st.title("Asignación Equilibrada de Empresas para Revisores de la Calidad")
st.markdown(
    "Esta herramienta distribuye la carga de revisión de inconsistencias para las Coordinaciones Zonales.")

##### CREACIÓN DE FUNCIONES #####

def normalizar_id(valor) -> str:
    if pd.isna(valor):
        return ""
    if isinstance(valor, (int, np.integer)):
        return str(int(valor))
    if isinstance(valor, (float, np.floating)) and float(valor).is_integer():
        return str(int(valor))
    texto = str(valor).strip()
    return texto[:-2] if texto.endswith(".0") else texto


def validar_columnas(df: pd.DataFrame, columnas: list[str], nombre_archivo: str) -> None:
    faltantes = [col for col in columnas if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"En el archivo {nombre_archivo} faltan las columnas {faltantes}. "
            f"Columnas disponibles: {list(df.columns)}"
        )


def distribuir_objetivo(total: int, n_personas: int, carga_fija: np.ndarray) -> np.ndarray:
    base, residuo = divmod(total, n_personas)
    objetivo = np.full(n_personas, base, dtype=int)
    orden = np.argsort(carga_fija, kind="stable")
    for indice in orden[:residuo]:
        objetivo[indice] += 1
    return objetivo


##### INTERFAZ #####

with st.sidebar:
    st.header("1. Carga de Archivos")
    archivo_actual = st.file_uploader("Matriz de repartición", type=["xlsx"])
    archivo_anterior = st.file_uploader("Matriz de repartición asignación (anterior)", type=["xlsx"])

    st.header("2. Configuracion de pesos")
    peso_empresas = st.slider("Equilibrio de Empresas", 0.0, 5.0, 1.0, step=0.1)
    peso_errores = st.slider("Equilibrio de Errores", 0.0, 5.0, 1.0, step=0.1)

    st.header("3. Nombres de Columnas")
    col_id_actual = st.text_input("Empresa", "id_empresa")
    col_estado = st.text_input("Estado de la inconsistencia", "estado")
    col_division = st.text_input("División de carga", "division_carga")
    col_id_anterior = st.text_input("Empresa (Anterior)", "id_empresa")
    col_revisor_anterior = st.text_input("Columna de revisor asignado", "CARGA ANTERIOR")

##### PÁGINA PRINCIPAL #####

if archivo_actual and archivo_anterior:
    if st.button("Ejecutar Asignación", type="primary"):
        with st.spinner("Asignando carga equilibrada..."):
            try:
                # Lectura
                actual = pd.read_excel(archivo_actual, dtype={col_id_actual: object})
                anterior = pd.read_excel(archivo_anterior, dtype={col_id_anterior: object})

                # Validaciones
                validar_columnas(actual, [col_id_actual, col_estado, col_division], "Actual")
                validar_columnas(anterior, [col_id_anterior, col_revisor_anterior], "Anterior")

                # Procesamiento y limpieza
                actual[col_id_actual] = actual[col_id_actual].map(normalizar_id)
                anterior[col_id_anterior] = anterior[col_id_anterior].map(normalizar_id)

                actual = actual[actual[col_id_actual] != ""].copy()
                anterior = anterior[anterior[col_id_anterior] != ""].copy()
                anterior[col_revisor_anterior] = anterior[col_revisor_anterior].astype(str).str.strip()

                # Agrupaciones
                errores_por_empresa = actual.groupby(col_id_actual, sort=False).size().rename("errores_empresa")
                empresas = (
                    actual.groupby(col_id_actual, as_index=False, sort=False)
                    .agg({col_estado: "first", col_division: "first"})
                    .merge(errores_por_empresa.reset_index(), on=col_id_actual, how="left")
                )

                # Validar errores
                conflictos = anterior.groupby(col_id_anterior)[col_revisor_anterior].nunique()
                ids_conflictivos = conflictos[conflictos > 1].index.tolist()
                if ids_conflictivos:
                    raise ValueError(
                        f"Hay empresas con más de un revisor en la matriz anterior: {ids_conflictivos[:10]}")

                mapa_anterior = anterior.drop_duplicates(col_id_anterior).set_index(col_id_anterior)[
                    col_revisor_anterior].to_dict()
                revisores = anterior[col_revisor_anterior].drop_duplicates().tolist()

                if len(revisores) < 2:
                    raise ValueError("Se requieren al menos dos revisores en la base anterior.")

                indice_revisor = {revisor: i for i, revisor in enumerate(revisores)}
                n_revisores = len(revisores)

                # Continuidad
                ids_actuales = set(empresas[col_id_actual])
                asignacion_fija = {emp: rev for emp, rev in mapa_anterior.items() if emp in ids_actuales}

                errores_dict = errores_por_empresa.to_dict()
                empresas_fijas = np.zeros(n_revisores, dtype=int)
                errores_fijos = np.zeros(n_revisores, dtype=int)

                for empresa, revisor in asignacion_fija.items():
                    j = indice_revisor[revisor]
                    empresas_fijas[j] += 1
                    errores_fijos[j] += int(errores_dict[empresa])

                empresas_nuevas = [emp for emp in empresas[col_id_actual] if emp not in asignacion_fija]
                pesos_errores = np.array([errores_dict[emp] for emp in empresas_nuevas], dtype=float)

                total_empresas = len(empresas)
                total_errores = int(empresas["errores_empresa"].sum())

                objetivo_empresas = distribuir_objetivo(total_empresas, n_revisores, empresas_fijas)
                objetivo_errores = distribuir_objetivo(total_errores, n_revisores, errores_fijos)

                # Optimización
                n_empresas_nuevas = len(empresas_nuevas)
                m = n_revisores
                n_x = n_empresas_nuevas * m

                inicio_emp_pos = n_x
                inicio_emp_neg = inicio_emp_pos + m
                inicio_err_pos = inicio_emp_neg + m
                inicio_err_neg = inicio_err_pos + m
                n_variables = n_x + 4 * m


                def posicion_x(i, j):
                    return i * m + j


                c = np.zeros(n_variables, dtype=float)
                normalizador_empresas = max(total_empresas / m, 1)
                normalizador_errores = max(total_errores / m, 1)

                for j in range(m):
                    c[inicio_emp_pos + j] = peso_empresas / normalizador_empresas
                    c[inicio_emp_neg + j] = peso_empresas / normalizador_empresas
                    c[inicio_err_pos + j] = peso_errores / normalizador_errores
                    c[inicio_err_neg + j] = peso_errores / normalizador_errores

                for i in range(n_empresas_nuevas):
                    for j in range(m):
                        c[posicion_x(i, j)] = ((i + j) % m) * 1e-8

                n_restricciones = n_empresas_nuevas + m + m
                A = lil_matrix((n_restricciones, n_variables), dtype=float)
                lb = np.zeros(n_restricciones, dtype=float)
                ub = np.zeros(n_restricciones, dtype=float)

                for i in range(n_empresas_nuevas):
                    for j in range(m):
                        A[i, posicion_x(i, j)] = 1
                    lb[i] = 1
                    ub[i] = 1

                fila_empresas = n_empresas_nuevas
                for j in range(m):
                    for i in range(n_empresas_nuevas):
                        A[fila_empresas + j, posicion_x(i, j)] = 1
                    A[fila_empresas + j, inicio_emp_pos + j] = -1
                    A[fila_empresas + j, inicio_emp_neg + j] = 1
                    valor = objetivo_empresas[j] - empresas_fijas[j]
                    lb[fila_empresas + j] = valor
                    ub[fila_empresas + j] = valor

                fila_errores = n_empresas_nuevas + m
                for j in range(m):
                    for i in range(n_empresas_nuevas):
                        A[fila_errores + j, posicion_x(i, j)] = pesos_errores[i]
                    A[fila_errores + j, inicio_err_pos + j] = -1
                    A[fila_errores + j, inicio_err_neg + j] = 1
                    valor = objetivo_errores[j] - errores_fijos[j]
                    lb[fila_errores + j] = valor
                    ub[fila_errores + j] = valor

                integralidad = np.zeros(n_variables, dtype=int)
                integralidad[:n_x] = 1
                limite_inferior = np.zeros(n_variables, dtype=float)
                limite_superior = np.full(n_variables, np.inf)
                limite_superior[:n_x] = 1

                resultado = milp(
                    c=c, integrality=integralidad,
                    bounds=Bounds(limite_inferior, limite_superior),
                    constraints=LinearConstraint(A.tocsr(), lb, ub),
                    options={"time_limit": 120}
                )

                if not resultado.success:
                    raise RuntimeError(f"No se encontró asignación válida. Detalle: {resultado.message}")

                # Estructurar salidas
                matriz_x = resultado.x[:n_x].reshape(n_empresas_nuevas, m)
                asignacion_nueva = {emp: revisores[int(np.argmax(matriz_x[i]))] for i, emp in
                                    enumerate(empresas_nuevas)}
                asignacion_final = {**asignacion_fija, **asignacion_nueva}

                empresas_salida = empresas.copy()
                empresas_salida["carga_anterior"] = empresas_salida[col_id_actual].map(mapa_anterior).fillna("")
                empresas_salida["asignado_actual"] = empresas_salida[col_id_actual].map(asignacion_final)
                empresas_salida["criterio_asignacion"] = np.where(
                    empresas_salida[col_id_actual].isin(asignacion_fija), "Continuidad carga anterior",
                    "Asignación equilibrada"
                )
                empresas_salida["continuidad_conservada"] = np.where(
                    empresas_salida["criterio_asignacion"].eq("Continuidad carga anterior"),
                    np.where(
                        empresas_salida["carga_anterior"].eq(
                            empresas_salida["asignado_actual"]
                        ),
                        "Sí",
                        "No",
                    ),
                    "No aplica",
                )

                asignacion_filas = actual.copy()
                asignacion_filas["errores_empresa"] = asignacion_filas[col_id_actual].map(errores_dict)
                asignacion_filas["carga_anterior"] = asignacion_filas[col_id_actual].map(mapa_anterior).fillna("")
                asignacion_filas["asignado_actual"] = asignacion_filas[col_id_actual].map(asignacion_final)
                asignacion_filas["criterio_asignacion"] = np.where(
                    asignacion_filas[col_id_actual].isin(asignacion_fija), "Continuidad carga anterior",
                    "Asignación equilibrada"
                )

                resumen_general = empresas_salida.groupby("asignado_actual", as_index=False).agg(
                    empresas=(col_id_actual, "nunique"), errores=("errores_empresa", "sum")
                ).rename(columns={"asignado_actual": "revisor"})

                continuidad_resumen = empresas_salida[
                    empresas_salida["criterio_asignacion"].eq("Continuidad carga anterior")].groupby("asignado_actual",
                                                                                                   as_index=False).agg(
                    empresas_continuidad=(col_id_actual, "nunique"), errores_continuidad=("errores_empresa", "sum")
                ).rename(columns={"asignado_actual": "revisor"})

                resumen = resumen_general.merge(continuidad_resumen, on="revisor", how="left").fillna(0)
                resumen["empresas_nuevas"] = resumen["empresas"] - resumen["empresas_continuidad"]
                resumen["errores_nuevos"] = resumen["errores"] - resumen["errores_continuidad"]
                resumen["promedio_errores_empresa"] = (resumen["errores"] / resumen["empresas"])

                continuidad = empresas_salida[
                    empresas_salida["criterio_asignacion"].eq("Continuidad carga anterior")
                ].copy()

                st.success("Asignación terminada")

                # GENERACIÓN DE TABLA
                st.subheader("Resumen de Asignación")
                st.dataframe(resumen, use_container_width=True)

                # GENERACIÓN DE GRÁFICOS
                st.subheader("Distribución de Cargas de Trabajo")
                col1, col2 = st.columns(2)

                with col1:
                    fig_empresas = px.bar(
                        resumen,
                        x="revisor",
                        y=["empresas_continuidad", "empresas_nuevas"],
                        title="Empresas por Revisor",
                        labels={"value": "Cantidad de Empresas", "variable": "Tipo de Asignación",
                                "revisor": "Revisor"},
                        color_discrete_sequence=["#4b6efa", "#86859b"],
                        barmode="stack"
                    )

                    newnames = {'empresas_continuidad': 'Continuidad', 'empresas_nuevas': 'Nuevas'}
                    fig_empresas.for_each_trace(lambda t: t.update(name=newnames[t.name]))
                    st.plotly_chart(fig_empresas, use_container_width=True)

                with col2:
                    fig_errores = px.bar(
                        resumen,
                        x="revisor",
                        y=["errores_continuidad", "errores_nuevos"],
                        title="Inconsistencias por Revisor",
                        labels={"value": "Cantidad de Errores", "variable": "Tipo de Asignación", "revisor": "Revisor"},
                        color_discrete_sequence=["#d7d7d7", "#6e86ff"],
                        barmode="stack"
                    )
                    newnames_err = {'errores_continuidad': 'Continuidad', 'errores_nuevos': 'Nuevos'}
                    fig_errores.for_each_trace(lambda t: t.update(name=newnames_err[t.name]))
                    st.plotly_chart(fig_errores, use_container_width=True)

                ##### GENERAR EXCEL A EXPORTAR #####
                output = BytesIO()

                with pd.ExcelWriter(output, engine="openpyxl") as writer:
                    resumen.to_excel(writer, sheet_name="Resumen", index=False)
                    empresas_salida.to_excel(writer, sheet_name="Empresas", index=False)
                    asignacion_filas.to_excel(writer, sheet_name="Asignacion", index=False)
                    continuidad.to_excel(writer, sheet_name="Continuidad", index=False)

                output.seek(0)

                st.download_button(
                    label="📥 Descargar Excel de Asignación",
                    data=output,
                    file_name="reparticion_equilibrada_con_continuidad.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

            except Exception as e:
                st.error(f"Error durante la ejecución: {str(e)}")
else:
    st.info("Por favor, suba los archivos de Excel en el panel lateral.")
