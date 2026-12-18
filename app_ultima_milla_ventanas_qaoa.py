import io
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.converters import QuadraticProgramToQubo
from scipy.optimize import Bounds, LinearConstraint, milp
import streamlit as st

st.set_page_config(
    page_title="Proyecto 18 · Última Milla, Muelle y Ventanas Horarias (QAOA)",
    page_icon="🚚",
    layout="wide",
)

# --- IDENTIDAD VISUAL: ASFALTO, PIZARRA Y ÁMBAR DE MUELLE ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@400;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Space Grotesk', sans-serif;
        }
        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #eef2f6 100%);
            color: #0f172a;
        }
        [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.5rem !important;
            color: #1e293b;
        }
        .dock-header {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-left: 6px solid #ea580c;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        }
        .dock-tag {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #ea580c;
            margin-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #e2e8f0;
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
            font-weight: 600;
            color: #1e293b;
            transform: none !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1e293b !important;
            color: #ffffff !important;
            transform: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

REQUIRED_COLUMNS = [
    "Ruta_Ventana_Muelle",
    "Zona_Operativa",
    "Cumplimiento_Ventana_Idx",
    "Previsibilidad_Jornada_Idx",
    "Riesgo_Segunda_Visita_Pct",
    "Coste_Ruta_EUR",
    "Coste_Friccion_Muelle_EUR",
]

DEFAULT_CATALOGO = pd.DataFrame({
    "Ruta_Ventana_Muelle": [
        "R01: Centro-Historico-06-08h",
        "R02: Eje-Comercial-07-09h",
        "R03: Poligono-Norte-06-10h",
        "R04: HORECA-Madrugada-05-07h",
        "R05: Farmacia-Express-08-10h",
        "R06: Capilar-Sur-09-12h",
        "R07: Puerto-Dique-07-11h",
        "R08: Paqueteria-Urbana-10-13h",
        "R09: Frio-Alimentario-06-09h",
        "R10: Eje-Oeste-08-11h",
        "R11: Retorno-Consolidado-12-14h",
        "R12: MicroHub-Bicicargo-09-12h",
        "R13: Gran-Superficie-05-08h",
        "R14: Residencial-Tarde-15-18h",
        "R15: Recogida-Devoluciones-14-17h",
        "R16: Muelle-Saturado-Sin-Cita",
    ],
    "Zona_Operativa": [
        "Centro-ZBE", "Eje-Comercial", "Poligono-Industrial", "HORECA-Centro",
        "Salud-Ventana-Dura", "Sur-Urbano", "Muelle-Pesado", "Urbano-Densidad",
        "Cadena-Frio", "Oeste-Logistico", "Inversa-Hub", "Ultima-Milla-Cero",
        "Gran-Cuenta", "Residencial", "Devoluciones", "Cuello-Botella",
    ],
    "Cumplimiento_Ventana_Idx": [
        87.0, 83.0, 80.0, 86.0, 89.0, 77.0, 78.0, 76.0,
        84.0, 81.0, 75.0, 85.0, 82.0, 74.0, 73.0, 48.0,
    ],
    "Previsibilidad_Jornada_Idx": [
        82.0, 80.0, 84.0, 79.0, 85.0, 76.0, 75.0, 77.0,
        81.0, 82.0, 78.0, 83.0, 80.0, 75.0, 74.0, 46.0,
    ],
    "Riesgo_Segunda_Visita_Pct": [
        14.0, 16.0, 12.0, 15.0, 10.0, 21.0, 19.0, 20.0,
        13.0, 15.0, 22.0, 12.0, 14.0, 24.0, 25.0, 46.0,
    ],
    "Coste_Ruta_EUR": [
        195.0, 175.0, 160.0, 185.0, 205.0, 150.0, 220.0, 155.0,
        190.0, 165.0, 140.0, 145.0, 210.0, 135.0, 130.0, 290.0,
    ],
    "Coste_Friccion_Muelle_EUR": [
        135.0, 120.0, 100.0, 140.0, 125.0, 115.0, 165.0, 110.0,
        130.0, 110.0, 105.0, 95.0, 145.0, 100.0, 110.0, 240.0,
    ],
})


def validar_catalogo(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    avisos: list[str] = []
    faltantes = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(faltantes)}")

    df = df_raw[REQUIRED_COLUMNS].dropna(subset=["Ruta_Ventana_Muelle", "Zona_Operativa"]).reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("El catálogo debe tener al menos 3 rutas/ventanas válidas.")

    df["Ruta_Ventana_Muelle"] = df["Ruta_Ventana_Muelle"].astype(str).str.strip()
    df["Zona_Operativa"] = df["Zona_Operativa"].astype(str).str.strip()

    num_cols = [
        "Cumplimiento_Ventana_Idx",
        "Previsibilidad_Jornada_Idx",
        "Riesgo_Segunda_Visita_Pct",
        "Coste_Ruta_EUR",
        "Coste_Friccion_Muelle_EUR",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or (df[col] < 0.0).any():
            raise ValueError(f"'{col}' debe contener valores numéricos >= 0.")

    max_riesgo = float(df["Riesgo_Segunda_Visita_Pct"].max())
    if 0.0 < max_riesgo <= 1.0:
        df["Riesgo_Segunda_Visita_Pct"] = df["Riesgo_Segunda_Visita_Pct"] * 100.0
        avisos.append("'Riesgo_Segunda_Visita_Pct' parecía en escala 0-1 y se convirtió a %.")
    if (df["Riesgo_Segunda_Visita_Pct"] > 100.0).any():
        raise ValueError("'Riesgo_Segunda_Visita_Pct' no puede superar 100.")
    return df, avisos


def detectar_incompatibilidades(
    df: pd.DataFrame,
    activar_auto: bool,
    pares_manuales: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, str]]:
    pares: dict[tuple[int, int], str] = {}
    nombres = df["Ruta_Ventana_Muelle"].str.upper().tolist()
    zonas = df["Zona_Operativa"].str.upper().tolist()

    if activar_auto:
        for i in range(len(df)):
            for j in range(i + 1, len(df)):
                doble_riesgo = (
                    float(df.loc[i, "Riesgo_Segunda_Visita_Pct"]) >= 35.0
                    and float(df.loc[j, "Riesgo_Segunda_Visita_Pct"]) >= 35.0
                )
                choque_muelle = (
                    ("SATURADO" in nombres[i] and ("05-07H" in nombres[j] or "05-08H" in nombres[j]))
                    or ("SATURADO" in nombres[j] and ("05-07H" in nombres[i] or "05-08H" in nombres[i]))
                )
                doble_zbe = ("CENTRO-ZBE" in zonas[i] and "CENTRO-ZBE" in zonas[j])
                if doble_riesgo or choque_muelle or doble_zbe:
                    pares[(i, j)] = f"{df.loc[i, 'Ruta_Ventana_Muelle']} vs {df.loc[j, 'Ruta_Ventana_Muelle']} (Auto)"

    if pares_manuales:
        for i, j in pares_manuales:
            if 0 <= i < len(df) and 0 <= j < len(df) and i != j:
                a, b = sorted((int(i), int(j)))
                if (a, b) not in pares:
                    pares[(a, b)] = f"{df.loc[a, 'Ruta_Ventana_Muelle']} vs {df.loc[b, 'Ruta_Ventana_Muelle']} (Manual)"
    return [(i, j, d) for (i, j), d in pares.items()]


def coste_variable_ruta_eur(df: pd.DataFrame, factor_friccion: float) -> np.ndarray:
    return (df["Coste_Ruta_EUR"].values + df["Coste_Friccion_Muelle_EUR"].values * float(factor_friccion)).astype(float)


def coste_total_dia_eur(indices: list[int], df: pd.DataFrame, fijo_eur: float, factor_friccion: float) -> float:
    if not indices:
        return float(fijo_eur)
    return float(fijo_eur + coste_variable_ruta_eur(df, factor_friccion)[indices].sum())


def scores_unitarios(df: pd.DataFrame, k: int, factor_friccion: float, prev_obj: float) -> np.ndarray:
    k_eff = max(1, int(k))
    c_var = coste_variable_ruta_eur(df, factor_friccion)
    base = (
        0.65 * df["Cumplimiento_Ventana_Idx"].values
        + 0.45 * df["Previsibilidad_Jornada_Idx"].values
        - 0.60 * df["Riesgo_Segunda_Visita_Pct"].values
    ) / float(k_eff)
    bono = np.where(df["Previsibilidad_Jornada_Idx"].values >= max(40.0, prev_obj), 4.0 / float(k_eff), 0.0)
    return (base + bono - 0.025 * c_var).astype(float)


def puntuar_configuracion(
    indices: list[int],
    df: pd.DataFrame,
    pares_incomp: list[tuple[int, int, str]],
    factor_friccion: float,
    prev_obj: float,
    presupuesto_max_eur: float | None = None,
    fijo_eur: float = 0.0,
) -> float:
    if not indices:
        return -1e9
    cump = float(df["Cumplimiento_Ventana_Idx"].iloc[indices].mean())
    prev = float(df["Previsibilidad_Jornada_Idx"].iloc[indices].mean())
    riesgo = float(df["Riesgo_Segunda_Visita_Pct"].iloc[indices].mean())
    c_var = float(coste_variable_ruta_eur(df, factor_friccion)[indices].sum())
    zonas_cubiertas = int(df["Zona_Operativa"].iloc[indices].nunique())

    pen_prev = 1.4 * max(0.0, float(prev_obj) - prev)
    sel = set(indices)
    viol = sum(1 for i, j, _ in pares_incomp if i in sel and j in sel)

    pen_pres = 0.0
    if presupuesto_max_eur is not None:
        total = float(fijo_eur + c_var)
        if total > presupuesto_max_eur:
            pen_pres = 0.12 * (total - presupuesto_max_eur) + 25.0

    return float(
        0.65 * cump + 0.45 * prev - 0.60 * riesgo - pen_prev
        - 0.025 * c_var + 4.0 * zonas_cubiertas - 60.0 * viol - pen_pres
    )


def reparar_factibilidad(
    candidatos: list[int],
    k: int,
    presupuesto_max_eur: float,
    fijo_eur: float,
    factor_friccion: float,
    prev_obj: float,
    df: pd.DataFrame,
    pares_incomp: list[tuple[int, int, str]],
    scores_u: np.ndarray,
) -> tuple[list[int], int]:
    incomp_map: dict[int, set[int]] = {i: set() for i in range(len(df))}
    for a, b, _ in pares_incomp:
        incomp_map[a].add(b)
        incomp_map[b].add(a)

    elegidos: list[int] = []
    for idx in candidatos:
        if 0 <= idx < len(df) and idx not in elegidos:
            if any(e in elegidos for e in incomp_map[idx]):
                continue
            if coste_total_dia_eur(elegidos + [idx], df, fijo_eur, factor_friccion) <= presupuesto_max_eur:
                elegidos.append(idx)
            if len(elegidos) == k:
                break
    conservados = len(elegidos)

    while len(elegidos) < k:
        cand_scores: list[tuple[float, int]] = []
        for i in range(len(df)):
            if i in elegidos or any(e in elegidos for e in incomp_map[i]):
                continue
            if coste_total_dia_eur(elegidos + [i], df, fijo_eur, factor_friccion) <= presupuesto_max_eur:
                sc = puntuar_configuracion(
                    elegidos + [i], df, pares_incomp, factor_friccion, prev_obj, presupuesto_max_eur, fijo_eur
                )
                cand_scores.append((sc, i))
        if not cand_scores:
            break
        cand_scores.sort(key=lambda x: (-x[0], -float(scores_u[x[1]])))
        elegidos.append(cand_scores[0][1])

    if len(elegidos) < k:
        c_var = coste_variable_ruta_eur(df, factor_friccion)
        for i in np.argsort(c_var):
            ii = int(i)
            if ii not in elegidos and not any(e in elegidos for e in incomp_map[ii]):
                elegidos.append(ii)
                if len(elegidos) == k:
                    break
    return elegidos[:k], conservados


def resolver_milp(
    df: pd.DataFrame,
    k: int,
    presupuesto_max_eur: float,
    fijo_eur: float,
    factor_friccion: float,
    pares_incomp: list[tuple[int, int, str]],
    scores_u: np.ndarray,
    fallback: list[int],
) -> list[int]:
    n = len(df)
    c_var = coste_variable_ruta_eur(df, factor_friccion)
    pres_var = max(0.0, float(presupuesto_max_eur) - float(fijo_eur))
    filas = [c_var, np.ones(n), -np.ones(n)]
    cotas = [pres_var, float(k), float(-k)]
    for i, j, _ in pares_incomp:
        row = np.zeros(n)
        row[i] = 1.0
        row[j] = 1.0
        filas.append(row)
        cotas.append(1.0)
    res = milp(
        c=-scores_u,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(filas), -np.inf, np.array(cotas)),
    )
    if res.success and res.x is not None:
        sel = [int(i) for i in np.where(np.round(res.x) == 1)[0]]
        if len(sel) == k:
            return sel
    return fallback


def resolver_qaoa_bloque(
    sub_idx: list[int],
    k_sub: int,
    scores_u: np.ndarray,
    pares_incomp: list[tuple[int, int, str]],
    seed: int,
) -> tuple[list[int], int, int]:
    m = len(sub_idx)
    k_eff = max(1, min(k_sub, m))
    local_map = {g: p for p, g in enumerate(sub_idx)}
    escala = max(1.0, float(np.max(np.abs(scores_u[sub_idx])))) if m > 0 else 1.0
    pen_card = 4.0 * escala
    pen_incomp = 25.0 * escala

    qp = QuadraticProgram(f"RUTA_{sub_idx[0]}_{sub_idx[-1]}")
    for p in range(m):
        qp.binary_var(name=f"x_{p}")
    lin = {f"x_{p}": float(-scores_u[g]) + pen_card * (1.0 - 2.0 * k_eff) for p, g in enumerate(sub_idx)}
    quad: dict[tuple[str, str], float] = {}
    for p1 in range(m):
        for p2 in range(p1 + 1, m):
            quad[(f"x_{p1}", f"x_{p2}")] = quad.get((f"x_{p1}", f"x_{p2}"), 0.0) + 2.0 * pen_card
    for a, b, _ in pares_incomp:
        if a in local_map and b in local_map:
            p1, p2 = sorted((local_map[a], local_map[b]))
            quad[(f"x_{p1}", f"x_{p2}")] = quad.get((f"x_{p1}", f"x_{p2}"), 0.0) + pen_incomp
    qp.minimize(linear=lin, quadratic=quad)

    qubo = QuadraticProgramToQubo().convert(qp)
    op, _ = qubo.to_ising()
    qaoa = QAOA(sampler=StatevectorSampler(seed=seed), optimizer=COBYLA(maxiter=30), reps=1)
    sol = MinimumEigenOptimizer(qaoa).solve(qp)
    x = np.round(sol.x).astype(int) if sol.x is not None else np.zeros(m, dtype=int)
    sel = [sub_idx[p] for p, v in enumerate(x) if v == 1]

    prof, puertas = 0, 0
    if op.num_qubits > 0:
        ansatz = qaoa.ansatz.assign_parameters(np.zeros(qaoa.ansatz.num_parameters))
        qc = QuantumCircuit(ansatz.num_qubits)
        qc.compose(ansatz, inplace=True)
        qc.measure_all()
        tqc = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1)
        prof = int(tqc.depth() or 0)
        puertas = int(sum(tqc.count_ops().values()))
    return sel, prof, puertas


def simular_monte_carlo(
    indices: list[int],
    df: pd.DataFrame,
    n_iter: int,
    horizonte: int,
    pres_max: float,
    fijo: float,
    factor_friccion: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c_base = np.clip(df["Cumplimiento_Ventana_Idx"].iloc[indices].values / 100.0, 0.05, 0.95)
    p_base = np.clip(df["Previsibilidad_Jornada_Idx"].iloc[indices].values / 100.0, 0.05, 0.95)
    c_sim = rng.beta(
        np.maximum(c_base * 30.0, 0.2),
        np.maximum((1.0 - c_base) * 30.0, 0.2),
        size=(n_iter, len(indices)),
    ) * 100.0
    p_sim = rng.beta(
        np.maximum(p_base * 30.0, 0.2),
        np.maximum((1.0 - p_base) * 30.0, 0.2),
        size=(n_iter, len(indices)),
    ) * 100.0
    coste_dia = coste_total_dia_eur(indices, df, fijo, factor_friccion) * np.clip(
        rng.normal(1.0, 0.08, size=n_iter), 0.75, 1.35
    )
    return {
        "cump_media": c_sim.mean(axis=1),
        "prev_media": p_sim.mean(axis=1),
        "coste_dia": coste_dia,
        "coste_horizonte": coste_dia * horizonte,
        "cumple_pres": coste_dia <= pres_max,
    }


st.markdown(
    """
    <div class="dock-header">
        <div class="dock-tag">Proyecto 18 · Muelle, Ventanas Horarias &amp; Auditoría en Euros (€)</div>
        <h1 style="margin:0; font-size:1.85rem; color:#0f172a;">🚚 Optimizador de Última Milla, Muelle y Ventanas Horarias (QAOA)</h1>
        <p style="margin:0.4rem 0 0 0; color:#334155;">
            Selección de rutas y bloques de muelle evitando salidas tarde, segundas visitas y fricción en <code>€</code>
            contrastando Regla Base, <code>MILP</code> y <code>QAOA</code> híbrido por bloques.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("📘 Metodología, Personalización con Datos Reales y Transparencia", expanded=False):
    st.markdown(
        """
- **Personalización con datos reales:** Los catálogos y valores por defecto son ejemplos orientativos; puedes editar la tabla en la pestaña 1 o subir tu propio CSV/Excel con costes en euros (`€`).
- **Motores evaluados bajo las mismas reglas:** Regla Base, `MILP` exacto (`SciPy`) y `QAOA` híbrido por bloques (`Qiskit` + reparación clásica).
"""
    )

st.sidebar.header("⚙️ Parámetros de Muelle y Presupuesto (€)")
num_rutas = st.sidebar.slider("Rutas / ventanas objetivo por jornada (k):", 2, 8, 5)
presupuesto_dia_eur = st.sidebar.slider("Presupuesto máximo diario de despacho (€/jornada):", 700, 4500, 2100, step=50)
coste_fijo_eur = st.sidebar.slider("Coste fijo diario de coordinación / muelle (€/jornada):", 100, 1400, 350, step=25)
factor_friccion = st.sidebar.slider("Factor de fricción / horas extra en muelle:", 0.85, 1.75, 1.15, step=0.05)
prev_objetivo = st.sidebar.slider("Índice objetivo mínimo de previsibilidad:", 50, 95, 76)
iter_mc = st.sidebar.selectbox("Iteraciones Monte Carlo:", [500, 1000, 2000], index=1)
horizonte = st.sidebar.number_input("Horizonte (jornadas):", min_value=5, max_value=240, value=20, step=1)
aplicar_incomp = st.sidebar.checkbox("Aplicar incompatibilidades automáticas", value=True)
seed_val = st.sidebar.number_input("Semilla reproducible (seed):", min_value=0, max_value=99999, value=42, step=1)

st.sidebar.header("📦 Referencia Convencional (Sin Optimización)")
coste_conv_eur = st.sidebar.slider("Coste diario equivalente despacho tradicional (€/jornada):", 800, 6000, 2900, step=50)
sobrecoste_pct = st.sidebar.slider("Sobrecoste por segundas visitas / retrasos (%):", 0, 50, 15, step=1)

st.sidebar.header("📂 Catálogo de Rutas y Ventanas")
archivo = st.sidebar.file_uploader("Sube tu tabla CSV/Excel:", type=["csv", "xlsx"])
if archivo is not None:
    try:
        df_raw = pd.read_csv(archivo) if archivo.name.lower().endswith(".csv") else pd.read_excel(archivo)
        df_base, avisos = validar_catalogo(df_raw)
        for av in avisos:
            st.sidebar.info(av)
    except Exception as exc:
        st.sidebar.error(f"Error en archivo: {exc}. Se usa el catálogo por defecto.")
        df_base = DEFAULT_CATALOGO.copy()
else:
    df_base = DEFAULT_CATALOGO.copy()

st.sidebar.download_button(
    label="📥 Descargar plantilla CSV de ejemplo",
    data=DEFAULT_CATALOGO.to_csv(index=False).encode("utf-8"),
    file_name="catalogo_ultima_milla_ventanas.csv",
    mime="text/csv",
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🚚 1. Catálogo y Reglas",
    "📊 2. Decisión y Comparativa",
    "🎲 3. Monte Carlo y Telemetría",
    "📑 4. Auditoría y Exportación (.xlsx)",
])

with tab1:
    st.subheader("Catálogo de Rutas, Ventanas Horarias y Costes (€)")
    df_edit_raw = st.data_editor(df_base, hide_index=True, use_container_width=True)
    try:
        df_edit, avisos_ed = validar_catalogo(df_edit_raw)
        for av in avisos_ed:
            st.warning(av)
    except Exception as exc:
        st.error(f"Revisa la tabla: {exc}")
        st.stop()

    st.subheader("Bloqueos Manuales de Muelle / Ventana")
    ops = df_edit["Ruta_Ventana_Muelle"].tolist()
    pares_manuales: list[tuple[int, int]] = []
    c1, c2 = st.columns(2)
    ra = c1.selectbox("Ruta A:", ["Ninguno"] + ops, index=0)
    rb = c2.selectbox("Ruta B:", ["Ninguno"] + ops, index=0)
    if ra != "Ninguno" and rb != "Ninguno" and ra != rb:
        pares_manuales.append((ops.index(ra), ops.index(rb)))

k_act = min(num_rutas, len(df_edit))

with tab2:
    ejecutar = st.button("🚀 Ejecutar Optimización (Regla Base, MILP, QAOA) y Monte Carlo", type="primary")
    if "res_p18" not in st.session_state:
        st.session_state["res_p18"] = None

    if ejecutar:
        with st.spinner("Resolviendo MILP, QAOA por bloques y Monte Carlo..."):
            n = len(df_edit)
            pares = detectar_incompatibilidades(df_edit, aplicar_incomp, pares_manuales)
            c_var = coste_variable_ruta_eur(df_edit, float(factor_friccion))
            coste_min = float(coste_fijo_eur + np.sort(c_var)[:k_act].sum())
            su = scores_unitarios(df_edit, k_act, float(factor_friccion), float(prev_objetivo))

            raw_base = list(np.argsort(-df_edit["Cumplimiento_Ventana_Idx"].values)[:k_act])
            idx_base, _ = reparar_factibilidad(
                raw_base, k_act, float(presupuesto_dia_eur), float(coste_fijo_eur),
                float(factor_friccion), float(prev_objetivo), df_edit, pares, su
            )
            idx_milp = resolver_milp(
                df_edit, k_act, float(presupuesto_dia_eur), float(coste_fijo_eur),
                float(factor_friccion), pares, su, idx_base
            )
            idx_milp, _ = reparar_factibilidad(
                idx_milp, k_act, float(presupuesto_dia_eur), float(coste_fijo_eur),
                float(factor_friccion), float(prev_objetivo), df_edit, pares, su
            )

            cand_qaoa: list[int] = []
            prof_tot, puert_tot, bloques = 0, 0, 0
            for ini in range(0, n, 4):
                sub = list(range(ini, min(ini + 4, n)))
                ks = max(1, round(k_act * (len(sub) / n)))
                sel_b, pr, pu = resolver_qaoa_bloque(sub, ks, su, pares, int(seed_val) + bloques)
                cand_qaoa.extend(sel_b)
                prof_tot += pr
                puert_tot += pu
                bloques += 1
            idx_qaoa, directos_qaoa = reparar_factibilidad(
                cand_qaoa, k_act, float(presupuesto_dia_eur), float(coste_fijo_eur),
                float(factor_friccion), float(prev_objetivo), df_edit, pares, su
            )

            def resumir(idxs: list[int]) -> dict[str, float | int | str]:
                ce = coste_total_dia_eur(idxs, df_edit, float(coste_fijo_eur), float(factor_friccion))
                return {
                    "Configuracion": " + ".join(df_edit["Ruta_Ventana_Muelle"].iloc[idxs].tolist()),
                    "Cumplimiento_Media_Idx": float(df_edit["Cumplimiento_Ventana_Idx"].iloc[idxs].mean()),
                    "Previsibilidad_Media_Idx": float(df_edit["Previsibilidad_Jornada_Idx"].iloc[idxs].mean()),
                    "Riesgo_Segunda_Visita_Pct": float(df_edit["Riesgo_Segunda_Visita_Pct"].iloc[idxs].mean()),
                    "Zonas_Cubiertas": int(df_edit["Zona_Operativa"].iloc[idxs].nunique()),
                    "Coste_Exacto": ce,
                    "Coste_EUR_Dia": int(round(ce)),
                    "Score_Objetivo": puntuar_configuracion(
                        idxs, df_edit, pares, float(factor_friccion),
                        float(prev_objetivo), float(presupuesto_dia_eur), float(coste_fijo_eur)
                    ),
                }

            mb, mm, mq = resumir(idx_base), resumir(idx_milp), resumir(idx_qaoa)
            ops_res = [("MILP", idx_milp, mm), ("QAOA", idx_qaoa, mq), ("Regla Base", idx_base, mb)]
            en_pres = [x for x in ops_res if float(x[2]["Coste_Exacto"]) <= float(presupuesto_dia_eur)]
            metodo_ref, idx_ref, m_ref = max(en_pres or ops_res, key=lambda x: float(x[2]["Score_Objetivo"]))

            conv_aj = int(round(float(coste_conv_eur) * (1.0 + sobrecoste_pct / 100.0)))
            dif_hor = int((conv_aj - int(m_ref["Coste_EUR_Dia"])) * int(horizonte))

            mc_ref = simular_monte_carlo(
                idx_ref, df_edit, int(iter_mc), int(horizonte),
                float(presupuesto_dia_eur), float(coste_fijo_eur), float(factor_friccion), int(seed_val)
            )
            mc_base = simular_monte_carlo(
                idx_base, df_edit, int(iter_mc), int(horizonte),
                float(presupuesto_dia_eur), float(coste_fijo_eur), float(factor_friccion), int(seed_val)
            )

            st.session_state["res_p18"] = {
                "df": df_edit, "k": k_act, "pares": pares, "c_var": c_var, "coste_min": coste_min, "su": su,
                "idx_base": idx_base, "idx_milp": idx_milp, "idx_qaoa": idx_qaoa,
                "mb": mb, "mm": mm, "mq": mq, "metodo_ref": metodo_ref, "idx_ref": idx_ref, "m_ref": m_ref,
                "conv_aj": conv_aj, "dif_hor": dif_hor, "mc_ref": mc_ref, "mc_base": mc_base,
                "bloques": bloques, "directos_qaoa": directos_qaoa, "prof": prof_tot, "puertas": puert_tot,
                "params": {
                    "pres": int(presupuesto_dia_eur), "fijo": int(coste_fijo_eur), "friccion": float(factor_friccion),
                    "prev_obj": int(prev_objetivo), "iter_mc": int(iter_mc), "horizonte": int(horizonte),
                    "incomp": bool(aplicar_incomp), "seed": int(seed_val),
                },
            }

    res = st.session_state["res_p18"]
    if res is None:
        st.info("Ajusta los parámetros y pulsa **Ejecutar Optimización** para auditar el despacho en euros (`€`).")
    else:
        df_r, mb, mm, mq, m_ref = res["df"], res["mb"], res["mm"], res["mq"], res["m_ref"]
        ps = res["params"]
        mc_ref, mc_base = res["mc_ref"], res["mc_base"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"Mejor ({res['metodo_ref']}) — Ventana",
            f"{m_ref['Cumplimiento_Media_Idx']:.1f} / 100",
            delta=f"{float(m_ref['Cumplimiento_Media_Idx']) - float(mb['Cumplimiento_Media_Idx']):+.1f} pts vs. Base",
        )
        k2.metric("Coste Total Jornada", f"{int(m_ref['Coste_EUR_Dia']):,} €/jornada", delta=f"Tope: {ps['pres']:,} €/jornada")
        k3.metric("Ventana Media (MC)", f"{mc_ref['cump_media'].mean():.1f} / 100", delta=f"Prev. obj.: {ps['prev_obj']}")
        k4.metric(f"Dif. Horizonte ({ps['horizonte']} j.)", f"{int(res['dif_hor']):,} €", delta=f"Conv.: {int(res['conv_aj']):,} €/jornada")

        st.success(f"**Estrategia recomendada ({res['metodo_ref']}):** {m_ref['Configuracion']} | **Score:** {m_ref['Score_Objetivo']:.2f}")
        ratio = (float(mq["Score_Objetivo"]) / float(mm["Score_Objetivo"]) * 100.0) if float(mm["Score_Objetivo"]) > 0 else 0.0
        st.info(
            f"**Benchmark transparente:** MILP `{float(mm['Score_Objetivo']):.2f}` vs. QAOA híbrido `{float(mq['Score_Objetivo']):.2f}` "
            f"({ratio:.1f}% vs. MILP, `{res['directos_qaoa']}/{res['k']}` rutas directas antes de reparación)."
        )

        st.dataframe(
            pd.DataFrame([
                {
                    "Motor": "Regla Base", "Configuracion": mb["Configuracion"],
                    "Score": round(float(mb["Score_Objetivo"]), 2),
                    "Ventana_Idx": round(float(mb["Cumplimiento_Media_Idx"]), 1),
                    "Previsibilidad": round(float(mb["Previsibilidad_Media_Idx"]), 1),
                    "Riesgo_2Visita_Pct": round(float(mb["Riesgo_Segunda_Visita_Pct"]), 1),
                    "Zonas": mb["Zonas_Cubiertas"], "Coste_EUR_Dia": int(mb["Coste_EUR_Dia"]),
                },
                {
                    "Motor": "MILP", "Configuracion": mm["Configuracion"],
                    "Score": round(float(mm["Score_Objetivo"]), 2),
                    "Ventana_Idx": round(float(mm["Cumplimiento_Media_Idx"]), 1),
                    "Previsibilidad": round(float(mm["Previsibilidad_Media_Idx"]), 1),
                    "Riesgo_2Visita_Pct": round(float(mm["Riesgo_Segunda_Visita_Pct"]), 1),
                    "Zonas": mm["Zonas_Cubiertas"], "Coste_EUR_Dia": int(mm["Coste_EUR_Dia"]),
                },
                {
                    "Motor": "QAOA Híbrido", "Configuracion": mq["Configuracion"],
                    "Score": round(float(mq["Score_Objetivo"]), 2),
                    "Ventana_Idx": round(float(mq["Cumplimiento_Media_Idx"]), 1),
                    "Previsibilidad": round(float(mq["Previsibilidad_Media_Idx"]), 1),
                    "Riesgo_2Visita_Pct": round(float(mq["Riesgo_Segunda_Visita_Pct"]), 1),
                    "Zonas": mq["Zonas_Cubiertas"], "Coste_EUR_Dia": int(mq["Coste_EUR_Dia"]),
                },
            ]),
            hide_index=True,
            use_container_width=True,
        )

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.2))
        bars = ax1.bar(
            ["Base", "MILP", "QAOA"],
            [float(mb["Score_Objetivo"]), float(mm["Score_Objetivo"]), float(mq["Score_Objetivo"])],
            color=["#94a3b8", "#1e293b", "#ea580c"],
            width=0.5,
        )
        ax1.set_title("Score Objetivo (Misma Función)")
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.hist(mc_base["cump_media"], bins=25, alpha=0.5, color="#94a3b8", label="Base")
        ax2.hist(mc_ref["cump_media"], bins=25, alpha=0.75, color="#1e293b", label=res["metodo_ref"])
        ax2.axvline(ps["prev_obj"], color="#ea580c", linestyle="--", label="Prev. Obj.")
        ax2.set_title(f"Cumplimiento Ventana ({ps['iter_mc']} sim.)")
        ax2.legend(fontsize=7.5)

        p_min = max(400, int(np.floor((ps["fijo"] + float(np.sort(res["c_var"])[:res["k"]].sum())) / 50.0) * 50))
        p_max = max(p_min + 1200, int(np.ceil(ps["pres"] / 50.0) * 50) + 400)
        p_grid = sorted(set(list(range(p_min, p_max + 1, 50)) + [ps["pres"]]))
        cap_grid = []
        for pv in p_grid:
            ip = resolver_milp(df_r, res["k"], float(pv), float(ps["fijo"]), float(ps["friccion"]), res["pares"], res["su"], res["idx_base"])
            ip, _ = reparar_factibilidad(ip, res["k"], float(pv), float(ps["fijo"]), float(ps["friccion"]), float(ps["prev_obj"]), df_r, res["pares"], res["su"])
            cap_grid.append(float(df_r["Cumplimiento_Ventana_Idx"].iloc[ip].mean()))
        ax3.plot(p_grid, cap_grid, marker="o", markersize=3, color="#1e293b")
        ax3.axvline(ps["pres"], color="#dc2626", linestyle="--", label="Presupuesto")
        ax3.set_title("Sensibilidad Presupuestaria (MILP)")
        ax3.legend(fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("🚚 Coste Operativo Ajustado por Ruta Seleccionada (€)")
        df_sel = df_r.iloc[res["idx_ref"]].copy()
        df_sel["Coste_Ruta_Ajustado_EUR"] = (
            df_sel["Coste_Ruta_EUR"] + df_sel["Coste_Friccion_Muelle_EUR"] * float(ps["friccion"])
        ).round(0).astype(int)
        fig_r, ax_r = plt.subplots(figsize=(9.5, 3.2))
        ax_r.barh(df_sel["Ruta_Ventana_Muelle"], df_sel["Coste_Ruta_Ajustado_EUR"], color="#ea580c", alpha=0.9)
        ax_r.invert_yaxis()
        ax_r.set_xlabel("Coste Ajustado por Ruta (€)")
        plt.tight_layout()
        st.pyplot(fig_r)
        st.dataframe(df_sel, hide_index=True, use_container_width=True)

with tab3:
    res = st.session_state.get("res_p18")
    if res is None:
        st.info("Ejecuta primero la optimización en la pestaña 2.")
    else:
        mc_ref, mc_base, ps = res["mc_ref"], res["mc_base"], res["params"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Prob. Cumplir Presupuesto / Día", f"{mc_ref['cumple_pres'].mean() * 100:.1f}%")
        m2.metric("Coste Medio Simulado / Jornada", f"{int(round(float(mc_ref['coste_dia'].mean()))):,} €")
        m3.metric(f"Coste Medio Horizonte ({ps['horizonte']} j.)", f"{int(round(float(mc_ref['coste_horizonte'].mean()))):,} €")
        fig_m, ax_m = plt.subplots(figsize=(9.5, 3.4))
        ax_m.hist(mc_base["coste_dia"], bins=25, alpha=0.5, color="#94a3b8", label="Base")
        ax_m.hist(mc_ref["coste_dia"], bins=25, alpha=0.75, color="#ea580c", label=res["metodo_ref"])
        ax_m.axvline(ps["pres"], color="#dc2626", linestyle="--", label="Tope")
        ax_m.legend()
        plt.tight_layout()
        st.pyplot(fig_m)

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Bloques QAOA", f"{res['bloques']}")
        t2.metric("Rutas Directas QAOA", f"{res['directos_qaoa']} / {res['k']}")
        t3.metric("Profundidad Acumulada", f"{res['prof']}")
        t4.metric("Puertas Totales", f"{res['puertas']}")

with tab4:
    res = st.session_state.get("res_p18")
    if res is None:
        st.info("Ejecuta primero la optimización en la pestaña 2.")
    else:
        ps = res["params"]
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            pd.DataFrame([res["mb"], res["mm"], res["mq"]]).to_excel(writer, sheet_name="Comparativa_Motores", index=False)
            res["df"].iloc[res["idx_ref"]].to_excel(writer, sheet_name="Rutas_Seleccionadas", index=False)
            pd.DataFrame({
                "Escenario_ID": np.arange(1, ps["iter_mc"] + 1),
                "Coste_Dia_EUR": np.round(res["mc_ref"]["coste_dia"], 2),
                "Cumple_Presupuesto": res["mc_ref"]["cumple_pres"],
            }).to_excel(writer, sheet_name="Monte_Carlo", index=False)
            pd.DataFrame({
                "Fecha": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                "Motor_Referencia": [res["metodo_ref"]],
                "Presupuesto_EUR_Dia": [ps["pres"]],
                "Dif_Horizonte_EUR": [int(res["dif_hor"])],
                "Semilla": [ps["seed"]],
            }).to_excel(writer, sheet_name="Auditoria", index=False)
        st.download_button(
            label="📊 Descargar Informe Auditado (.xlsx)",
            data=buf.getvalue(),
            file_name=f"auditoria_ultima_milla_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
