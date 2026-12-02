# ===========================================================================
# UIII Act 9: Aprendizaje Semisupervisado - Deteccion de Fraude Bancario
# Alumno: Axel Guzman | NC: 0070 | Numero de Lista: 26
# ===========================================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Paso 1: Simulacion del Dataset Bancario (10% Etiquetado vs 90% Sin Etiquetar)
os.makedirs('datos', exist_ok=True)
os.makedirs('resultados-0070', exist_ok=True)
np.random.seed(42)

monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)
monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0]*80 + [1]*20)  # 0 = Normal, 1 = Fraude

# Ocultamos el 90% de las etiquetas asignandoles -1
etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    'Transaccion_ID': [f'TX-{i:03d}' for i in range(1, 101)],
    'Monto_USD': np.round(montos, 2),
    'Hora_Dia': np.round(horas, 1),
    'Etiqueta_Conocida': etiquetas_semisupervisadas
})
df.to_csv('datos/transacciones.csv', index=False)

print('=== 1. RESUMEN DE ETIQUETAS INICIALES ===')
print(df['Etiqueta_Conocida'].value_counts().rename({-1: 'Sin Etiquetar (-1)', 0: 'Normal (0)', 1: 'Fraude (1)'}))

# Paso 2: Escalado de Caracteristicas
X = df[['Monto_USD', 'Hora_Dia']]
y_semi = df['Etiqueta_Conocida']
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Paso 3: Entrenamiento Semisupervisado (threshold=0.85)
print('\n=== 2. ITERACIONES DE AUTO-ENTRENAMIENTO (THRESHOLD = 0.85) ===')
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)
modelo_semisupervisado.fit(X_escalado, y_semi)

df['Prediccion_Final'] = modelo_semisupervisado.predict(X_escalado)
df['Estado_Final'] = df['Prediccion_Final'].map({0: 'Legitima', 1: 'FRAUDE DETECTADO'})

print('\n=== 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ===')
print(df['Estado_Final'].value_counts())
print('\nEjemplos de fraudes descubiertos automaticamente (que estaban en -1):')
print(df[(df['Etiqueta_Conocida'] == -1) & (df['Prediccion_Final'] == 1)].head(5))

# Reto 1: Precision real con accuracy_score
acc_85 = accuracy_score(etiquetas_reales, df['Prediccion_Final']) * 100
print('\n=== 4. RETO 1: PRECISION REAL (ACCURACY SCORE) ===')
print(f'Precision alcanzada usando solo el 10% de datos etiquetados: {acc_85:.2f}%')

# Reto 2: Comparacion de umbrales (0.99 vs 0.60)
# - threshold=0.99: Exige 99% de seguridad; tarda mas iteraciones o deja casos dudosos sin etiquetar, evitando falsos positivos.
# - threshold=0.60: Acepta predicciones desde 60% de confianza; converge en menos iteraciones, pero con mayor riesgo de propagar errores.
print('\n=== 5. RETO 2: PRUEBA DE UMBRALES (0.99 VS 0.60) ===')
for umb in [0.99, 0.60]:
    clf_test = SelfTrainingClassifier(estimator=RandomForestClassifier(n_estimators=100, random_state=42), threshold=umb, verbose=False)
    clf_test.fit(X_escalado, y_semi)
    acc_test = accuracy_score(etiquetas_reales, clf_test.predict(X_escalado)) * 100
    print(f'Threshold = {umb:.2f} -> Iteraciones: {clf_test.n_iter_} | Precision: {acc_test:.2f}%')

# Reto 3: Evaluador en tiempo real
print('\n=== 6. RETO 3: EVALUADOR EN TIEMPO REAL ===')
try:
    monto_usuario = float(input('Ingresa el monto de la transaccion ($ USD): '))
    hora_usuario = float(input('Ingresa la hora del dia (0 - 24 hrs): '))
except (EOFError, ValueError):
    monto_usuario, hora_usuario = 2100.0, 2.5
    print(f'Caso evaluado -> Monto: ${monto_usuario:.2f} USD | Hora: {hora_usuario} hrs')

nueva_tx = pd.DataFrame([[monto_usuario, hora_usuario]], columns=['Monto_USD', 'Hora_Dia'])
pred_tx = modelo_semisupervisado.predict(scaler.transform(nueva_tx))[0]
prob_tx = modelo_semisupervisado.predict_proba(scaler.transform(nueva_tx))[0][pred_tx] * 100
decision = 'BLOQUEAR TARJETA (ALERTA DE FRAUDE)' if pred_tx == 1 else 'APROBAR TRANSACCION (LEGITIMA)'
print(f'Decision del sistema: {decision} (Confianza: {prob_tx:.1f}%)')

# Paso 4: Visualizacion (Antes vs Despues)
df['Etiqueta_Inicial_Texto'] = df['Etiqueta_Conocida'].map({
    -1: 'Sin Etiquetar (-1)',
    0: 'Normal (0)',
    1: 'Fraude (1)'
})

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(
    data=df, x='Hora_Dia', y='Monto_USD',
    hue='Etiqueta_Inicial_Texto',
    palette={'Sin Etiquetar (-1)': 'lightgray', 'Normal (0)': 'dodgerblue', 'Fraude (1)': 'crimson'},
    s=90, ax=axes[0]
)
axes[0].set_title('1. Datos Iniciales (90% Sin Etiquetar en Gris)')
axes[0].set_xlabel('Hora del Dia (0 - 24 hrs)')
axes[0].set_ylabel('Monto de Transaccion ($ USD)')

sns.scatterplot(
    data=df, x='Hora_Dia', y='Monto_USD',
    hue='Estado_Final',
    palette={'Legitima': 'dodgerblue', 'FRAUDE DETECTADO': 'crimson'},
    s=90, ax=axes[1]
)
axes[1].scatter(hora_usuario, monto_usuario, color='gold', edgecolor='black', s=220, marker='*', zorder=5, label='Nueva TX Evaluada')
axes[1].legend()
axes[1].set_title('2. Resultado Semisupervisado (Etiquetas Propagadas)')
axes[1].set_xlabel('Hora del Dia (0 - 24 hrs)')
axes[1].set_ylabel('Monto de Transaccion ($ USD)')

plt.suptitle('Deteccion de Fraude Bancario - Self-Training (Axel Guzman - NC 0070)', fontsize=13, fontweight='bold')
plt.tight_layout()
ruta_img = os.path.join('resultados-0070', '01_deteccion_fraude_0070.png')
plt.savefig(ruta_img, dpi=150)
plt.close()
print(f'\nGrafica guardada en: {ruta_img}')
print("Axel Guzman 0070")