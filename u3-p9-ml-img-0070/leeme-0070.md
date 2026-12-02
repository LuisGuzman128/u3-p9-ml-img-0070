# UIII Act 9: Aprendizaje Semisupervisado — Detección de Fraude Bancario
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26

---

## 1. Estructura de Carpetas y Archivos
![alt text](image.png)
```text
u3-p9-ml-img-0070/
├── datos/
│   └── transacciones.csv
├── resultados-0070/
│   └── 01_deteccion_fraude_0070.png
├── detector_fraude0070.py
├── requirements.txt
└── leeme-0070.md
```

---

## 2. Desarrollo Numerado Paso a Paso

1. **Configuración del entorno e importación de librerías:**
   Se emplearon `numpy` y `pandas` para generar los 100 movimientos bancarios, `StandardScaler` para estandarizar las variables, `RandomForestClassifier` como estimador base, `SelfTrainingClassifier` para el aprendizaje semisupervisado y `accuracy_score` para evaluar el acierto.
2. **Generación del dataset bancario (`datos/transacciones.csv`):**
   Se simularon 80 transacciones legítimas (`~$150 USD` en horario diurno) y 20 fraudulentas (`~$1,800 USD` de madrugada). Se ocultó el **90%** de las etiquetas asignándoles `-1` y se conservaron únicamente **10 registros auditados**.
3. **Escalado de características (`StandardScaler`):**
   Se normalizaron `Monto_USD` y `Hora_Dia` a media $\mu = 0$ y desviación estándar $\sigma = 1$.
4. **Entrenamiento semisupervisado (`SelfTrainingClassifier` con `threshold=0.85`):**
   El modelo propagó etiquetas de forma iterativa hacia los 90 registros desconocidos cada vez que la confianza superó el **85%**.
5. **Actividad de Evaluación (Retos resueltos):**
   - **Reto 1:** Cálculo de precisión real con `accuracy_score` frente a las etiquetas verdaderas.
   - **Reto 2:** Comparación de comportamiento entre `threshold=0.99` (mayor exigencia de seguridad) y `threshold=0.60` (convergencia más rápida con mayor tolerancia al riesgo).
   - **Reto 3:** Evaluador de transacciones en tiempo real mediante `input()` probando un cargo sospechoso de **`$2,100.00 USD` a las `2.5` hrs**.
6. **Visualización comparativa (Antes vs. Después):**
   Se generó `01_deteccion_fraude_0070.png` mostrando la propagación de etiquetas.

---

## 3. Resultados Obtenidos en Consola
![alt text](image-1.png)
![alt text](image-2.png)
```text
=== 1. RESUMEN DE ETIQUETAS INICIALES ===

Etiqueta_Conocida

Sin Etiquetar (-1)    90

Normal (0)             5

Fraude (1)             5

Name: count, dtype: int64



=== 2. ITERACIONES DE AUTO-ENTRENAMIENTO (THRESHOLD = 0.85) ===

End of iteration 1, added 90 new labels.



=== 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ===

Estado_Final

Legitima            80

FRAUDE DETECTADO    20

Name: count, dtype: int64



Ejemplos de fraudes descubiertos automaticamente (que estaban en -1):

   Transaccion_ID  Monto_USD  ...  Prediccion_Final      Estado_Final

85         TX-086    1965.11  ...                 1  FRAUDE DETECTADO

86         TX-087    2128.82  ...                 1  FRAUDE DETECTADO

87         TX-088    2558.72  ...                 1  FRAUDE DETECTADO

88         TX-089    1701.84  ...                 1  FRAUDE DETECTADO

89         TX-090    1498.51  ...                 1  FRAUDE DETECTADO



[5 rows x 6 columns]



=== 4. RETO 1: PRECISION REAL (ACCURACY SCORE) ===

Precision alcanzada usando solo el 10% de datos etiquetados: 100.00%



=== 5. RETO 2: PRUEBA DE UMBRALES (0.99 VS 0.60) ===

Threshold = 0.99 -> Iteraciones: 2 | Precision: 100.00%

Threshold = 0.60 -> Iteraciones: 1 | Precision: 100.00%



=== 6. RETO 3: EVALUADOR EN TIEMPO REAL ===

Ingresa el monto de la transaccion ($ USD): Caso evaluado -> Monto: $2100.00 USD | Hora: 2.5 hrs

Decision del sistema: BLOQUEAR TARJETA (ALERTA DE FRAUDE) (Confianza: 100.0%)



Grafica guardada en: resultados-0070\01_deteccion_fraude_0070.png
```

---

## 4. Evidencia Gráfica (Antes vs. Después del Auto-Entrenamiento)
![Detección de Fraude Semisupervisado](./resultados-0070/01_deteccion_fraude_0070.png)