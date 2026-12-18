# Optimizador de Última Milla, Muelle y Ventanas Horarias (QAOA)

Aplicación en Streamlit para seleccionar `k` rutas, ventanas horarias y bloques de muelle en euros (`€`), evitando salidas tarde, bloqueos de muelle, fricción operativa y segundas visitas.

https://optimizador-logistica-ultima-milla-ventanas.streamlit.app/




<img width="1613" height="725" alt="Captura de pantalla 2026-12-18 161831" src="https://github.com/user-attachments/assets/d80c570e-4f69-47ef-bae9-88c1815ba9ad" />
<img width="1645" height="754" alt="Captura de pantalla 2026-12-18 161814" src="https://github.com/user-attachments/assets/408fa2f8-383b-4202-a498-2cf4940cc866" />
<img width="1639" height="665" alt="Captura de pantalla 2026-12-18 161726" src="https://github.com/user-attachments/assets/e52ba04b-ab2d-4423-af11-2ad4600744b8" />


## Motores y metodología
- **Regla Base:** selección inicial por cumplimiento de ventana con reparación de factibilidad.
- **MILP (`SciPy`):** optimización entera bajo restricciones de cardinalidad, presupuesto diario en `€` e incompatibilidades.
- **QAOA híbrido por bloques (`Qiskit` + reparación clásica):** resolución por subbloques (`StatevectorSampler` + `COBYLA`, `reps=1`), telemetría del circuito transpilado y reparación clásica para garantizar factibilidad.
- **Evaluación y trazabilidad:** simulación Monte Carlo, análisis de sensibilidad presupuestaria y exportación `.xlsx` de 4 hojas (`Comparativa_Motores`, `Rutas_Seleccionadas`, `Monte_Carlo`, `Auditoria`).

## Estructura y ejecución
- `app_ultima_milla_ventanas_qaoa.py`: interfaz, validación de catálogo, motores de optimización, gráficos y exportación.
- `requirements.txt`: dependencias (`streamlit`, `numpy`, `pandas`, `scipy`, `qiskit`, `qiskit-algorithms`, `qiskit-optimization`, `matplotlib`, `openpyxl`).
- Arranque local: `streamlit run app_ultima_milla_ventanas_qaoa.py`.

## Adaptabilidad con datos reales
Los valores cargados por defecto son orientativos. Puedes editar la tabla en la pestaña 1, subir un `.csv`/`.xlsx` o descargar la plantilla desde la barra lateral.
- **Columnas requeridas:** `Ruta_Ventana_Muelle`, `Zona_Operativa`, `Cumplimiento_Ventana_Idx`, `Previsibilidad_Jornada_Idx`, `Riesgo_Segunda_Visita_Pct`, `Coste_Ruta_EUR`, `Coste_Friccion_Muelle_EUR`.
- **Reglas:** detección automática de incompatibilidades (doble riesgo alto, choque de muelle, doble `Centro-ZBE`), bloqueos manuales y penalización explícita si el presupuesto diario queda por debajo del coste real.

## Contacto y personalización
- **Autora:** Cindy De Mota (`nhemesysgonzalez@gmail.com`)
- **Sugerencias y adaptaciones a datos reales:** Issues en GitHub (`nhemesysgonzalez-stack`)

## Datos auditados (captura de referencia)
- **Configuración:** `k = 4`, presupuesto `1,250 €/jornada`, fijo `800 €/jornada`, fricción `1.00`, previsibilidad objetivo `66`, `2,000` iteraciones Monte Carlo, horizonte `20` jornadas, `seed = 37`.
- **Estrategia seleccionada (`QAOA Híbrido`):** `R03: Poligono-Norte-06-10h + R14: Residencial-Tarde-15-18h + R12: MicroHub-Bicicargo-09-12h + R15: Recogida-Devoluciones-14-17h` (`Score: -21.08`, `4` zonas, `1,775 €/jornada`).
- **Comparativa de motores:** `Regla Base` (`-29.35`, `1,845 €/jornada`), `MILP` (`-29.35`, `1,845 €/jornada`), `QAOA Híbrido` (`-21.08`, `1,775 €/jornada`, `2/4` rutas directas).
- **Impacto:** diferencia frente a referencia convencional ajustada (`1,855 €/jornada`) de `1,600 €` en `20` jornadas (escenario de tensión presupuestaria donde el coste real supera el tope de `1,250 €/jornada`; pestaña de telemetría/Monte Carlo no incluida en las capturas recortadas).
