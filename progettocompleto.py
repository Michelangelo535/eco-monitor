# =========================================================
#  ECO-MONITOR — Mini IA per Irrigazione Intelligente
#  Modello: Random Forest Classifier
#  Librerie: numpy, pandas, matplotlib, scikit-learn
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

np.random.seed(42)

# ---------------------------------------------------------
#  1. DATASET — 200 letture di sensori IoT
# ---------------------------------------------------------

n = 200

umidita   = np.random.uniform(10, 80, n)   # % umidità nel suolo
temp      = np.random.uniform(15, 42, n)   # temperatura °C
ore_secco = np.random.uniform(0, 72, n)    # ore senza pioggia

# Regola: irrigare se suolo secco E caldo E senza pioggia da tempo
irrigare = ((umidita < 35) & (temp > 28) & (ore_secco > 24)).astype(int)

df = pd.DataFrame({'umidita': umidita, 'temp': temp,
                   'ore_secco': ore_secco, 'irrigare': irrigare})

print("ECO-MONITOR — Dataset:", len(df), "letture sensori")
print(f"  Irrigare: {irrigare.sum()}  |  Non irrigare: {(irrigare==0).sum()}")
print(df.head(4).to_string(index=False))

# ---------------------------------------------------------
#  2. GRAFICO EDA — Confronto medie per classe
# ---------------------------------------------------------

etichette = ['Non irrigare', 'Irrigare']
colori    = ['#2ecc71', '#e74c3c']

# Calcoliamo la media di ogni variabile per classe
medie = df.groupby('irrigare')[['umidita', 'temp', 'ore_secco']].mean()
variabili = ['Umidita (%)', 'Temperatura (C)', 'Ore senza pioggia']

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(variabili))
larghezza = 0.35

for i, (classe, colore, etich) in enumerate(zip([0, 1], colori, etichette)):
    valori = medie.loc[classe].values
    barre  = ax.bar(x + i * larghezza, valori, larghezza,
                    label=etich, color=colore, edgecolor='black', linewidth=0.7)
    for b, v in zip(barre, valori):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5,
                f'{v:.0f}', ha='center', fontsize=9, fontweight='bold')

ax.set_title('ECO-MONITOR — Medie delle Variabili per Classe', fontweight='bold')
ax.set_xticks(x + larghezza / 2)
ax.set_xticklabels(variabili)
ax.legend()
plt.tight_layout()
plt.savefig('eco_monitor_grafico.png', dpi=120, bbox_inches='tight')
plt.show()
print("Grafico salvato: eco_monitor_grafico.png")

# ---------------------------------------------------------
#  3. MODELLO ML
# ---------------------------------------------------------

X = df[['umidita', 'temp', 'ore_secco']]
y = df['irrigare']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modello = RandomForestClassifier(n_estimators=50, random_state=42)
modello.fit(X_train, y_train)
y_pred = modello.predict(X_test)

print(f"\nAccuratezza del modello: {accuracy_score(y_test, y_pred)*100:.1f}%")

# ---------------------------------------------------------
#  4. GRAFICO RISULTATI — Matrice di confusione
# ---------------------------------------------------------

cm  = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Greens')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(etichette); ax.set_yticklabels(etichette)
ax.set_xlabel('Predizione'); ax.set_ylabel('Reale')
ax.set_title('ECO-MONITOR — Matrice di Confusione', fontweight='bold')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=18, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.tight_layout()
plt.savefig('eco_monitor_risultati.png', dpi=120, bbox_inches='tight')
plt.show()
print("Risultati salvati: eco_monitor_risultati.png")

# ---------------------------------------------------------
#  5. SIMULATORE — Predizione su nuove zone
# ---------------------------------------------------------

print("\nSIMULATORE:")
nuovi = pd.DataFrame({'umidita': [20, 65, 30],
                       'temp':    [38, 22, 35],
                       'ore_secco':[48,  5, 36]})
pred = modello.predict(nuovi)
for i, row in nuovi.iterrows():
    esito = "IRRIGARE" if pred[i] == 1 else "NON IRRIGARE"
    print(f"  Zona {i+1}: umidita={row['umidita']:.0f}% temp={row['temp']:.0f}C"
          f" ore_secco={row['ore_secco']:.0f}h  →  {esito}")