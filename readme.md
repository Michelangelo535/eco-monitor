# 🌱 ECO-FLY

### Mini IA per Irrigazione Intelligente

---

## 🚀 Descrizione

**ECO-FLY** è un progetto di **Machine Learning** che simula un sistema intelligente per l’irrigazione automatica in agricoltura.

L’obiettivo è aiutare gli agricoltori a decidere **quando irrigare**, basandosi su dati ambientali provenienti da sensori IoT.

👉 Il sistema analizza condizioni del terreno e del clima e fornisce una decisione automatica:

* Irrigare
* Non irrigare

---

## 🧠 Come funziona

Il modello utilizza un algoritmo di **Random Forest Classifier** per apprendere da dati simulati e fare previsioni.

### 📥 Input

* Umidità del suolo (%)
* Temperatura (°C)
* Ore senza pioggia

### 📤 Output

* `0` → NON IRRIGARE
* `1` → IRRIGARE

---

## ⚙️ Pipeline del progetto

### 1. 📊 Generazione Dataset

Il codice genera un dataset di **200 letture simulate**:

```python
umidita   = np.random.uniform(10, 80, n)
temp      = np.random.uniform(15, 42, n)
ore_secco = np.random.uniform(0, 72, n)
```

Viene applicata una regola logica per creare le etichette:

```python
irrigare = ((umidita < 35) & (temp > 28) & (ore_secco > 24)).astype(int)
```

👉 Il sistema impara da questa logica per generalizzare su nuovi dati.

---

### 2. 📈 Analisi dei dati (EDA)

Il progetto include un’analisi esplorativa che confronta le medie delle variabili tra:

* Zone da irrigare
* Zone non da irrigare

📁 Output generato:

```
eco_monitor_grafico.png
```

---

### 3. 🤖 Addestramento modello

* Algoritmo: Random Forest
* Suddivisione dati: 80% training / 20% test

```python
modello = RandomForestClassifier(n_estimators=50, random_state=42)
modello.fit(X_train, y_train)
```

---

### 4. 📊 Valutazione

Il modello viene valutato tramite:

* Accuratezza
* Matrice di confusione

📁 Output:

```
eco_monitor_risultati.png
```

---

### 5. 🧪 Simulatore

Il sistema permette di testare nuove condizioni ambientali:

```python
nuovi = pd.DataFrame({
    'umidita': [20, 65, 30],
    'temp': [38, 22, 35],
    'ore_secco': [48, 5, 36]
})
```

Esempio di output:

```
Zona 1 → IRRIGARE
Zona 2 → NON IRRIGARE
Zona 3 → IRRIGARE
```

---

## 🛠️ Tech Stack

* **Python**
* **NumPy** → calcolo numerico
* **Pandas** → gestione dati
* **Matplotlib** → visualizzazione
* **Scikit-learn** → Machine Learning

---

## 📁 Struttura del progetto

```
eco-monitor/
│
├── eco_monitor.py
├── eco_monitor_grafico.png
├── eco_monitor_risultati.png
├── README.md
```

---

## ▶️ Come eseguire

### 1. Clona il repository

```bash
git clone https://github.com/tuo-username/eco-monitor.git
cd eco-monitor
```

### 2. Installa le dipendenze

```bash
pip install numpy pandas matplotlib scikit-learn
```

### 3. Esegui il progetto

```bash
python eco_monitor.py
```

---

## 📈 Risultati

Il modello è in grado di:

* Identificare condizioni di stress idrico
* Prevedere quando irrigare
* Simulare decisioni realistiche

---

## 🌍 Applicazioni reali

Questo progetto può essere esteso per:

* Agricoltura di precisione
* Sistemi IoT reali
* Automazione irrigazione
* Smart farming

---

## 👨‍💻 Made By

Carlotta Ettore Antonino
Calabrò Gaetano
Anzalone Michelangelo
Piombo Claudio

---