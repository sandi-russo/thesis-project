## Setup

### Prerequisiti

- [uv](https://github.com/astral-sh/uv) per la gestione delle dipendenze Python
- Ansible installato sulla macchina primary
- Docker Engine su ogni nodo WSL2
- Accesso SSH tra i nodi configurato

### Installazione dipendenze

```bash
uv sync
```

### Configurazione

Crea il file `.env` nella root del progetto con le credenziali del cluster:

```env
DB_PASSWORD=la_tua_password
NODE_NAME=neo4j-primary
NODE_MODE=PRIMARY
NODE_IP=10.0.0.5
DISCOVERY_ENDPOINTS=10.0.0.5:6000,10.0.0.6:6000,10.0.0.7:6000,10.0.0.8:6000
```

### Deploy del cluster

```bash
ansible-playbook ansible/deploy.yml --ask-become-pass
```

### Caricamento dataset

```bash
# Ferma il cluster
ansible-playbook ansible/stop.yml

# Carica il dump sulla primary
docker run --rm -it \
  -e NEO4J_ACCEPT_LICENSE_AGREEMENT=yes \
  -v $(pwd)/cluster/data:/data \
  -v $(pwd)/data/raw:/backups \
  neo4j:2026.04.0-enterprise \
  neo4j-admin database load pharmebinet \
    --from-path=/backups/ \
    --overwrite-destination=true

# Recupera i permessi e riavvia
sudo chown -R $USER:$USER cluster/data cluster/logs
ansible-playbook ansible/deploy.yml --ask-become-pass

# Distribuisce pharmebinet sulle secondary (nel browser Neo4j su :7474)
# SHOW SERVERS → prendi il server ID della primary
# CREATE DATABASE pharmebinet TOPOLOGY 1 PRIMARY 3 SECONDARY
# OPTIONS { existingData: 'use', existingDataSeedServer: '<SERVER_ID>' };
```

## Utilizzo

Le variabili d'ambiente devono essere caricate prima di eseguire qualsiasi script Python:

```bash
export $(grep -v '^#' .env | xargs)
```

### Pipeline completa

Esegue benchmark infrastrutturale, training dei tre modelli su 5 run e salva tutti i risultati:

```bash
./run_pipeline.sh
```

### Comandi singoli

```bash
# Benchmark su una configurazione specifica
uv run src/benchmark.py 4_nodes   # cluster completo
uv run src/benchmark.py 2_nodes   # 2 nodi attivi
uv run src/benchmark.py 1_node    # solo primary (bolt diretto)

# Training con numero di run configurabile
uv run src/train.py --runs 5

# Solo estrazione dati (test connessione)
uv run src/extractor.py

# Generazione grafici
uv run src/plot_results.py
```

### Gestione cluster

```bash
# Deploy e avvio
ansible-playbook ansible/deploy.yml --ask-become-pass

# Stop
ansible-playbook ansible/stop.yml

# Reset completo (cancella tutti i dati)
ansible-playbook ansible/reset.yml --ask-become-pass
```

## Algoritmi

**GraphSAGE** — aggrega le feature dei vicini campionandone un sottoinsieme fisso a ogni layer. Tratta il grafo in modo omogeneo, fondendo Chemical e Disease in un unico spazio di embedding. Convergenza rapida, AUC-ROC ~0.993.

**TransE** — modella le relazioni come traslazioni nello spazio vettoriale: dato un link (h, r, t) ottimizza h + r ≈ t. Il più veloce in training (~146s per 200 epoche), AUC-ROC ~0.984.

**HashGNN** — gestisce nativamente l'eterogeneità del grafo mantenendo spazi di embedding separati per ogni tipo di nodo, arricchiti tramite proiezioni casuali fisse (locality-sensitive hashing). AUC-ROC ~0.992, training più lento (~624s).

## Risultati

### Link prediction (Chemical → Disease, 5 run, 200 epoche)

| Modello | AUC-ROC medio | Tempo medio |
|---------|---------------|-------------|
| GraphSAGE | 0.9934 | ~449s |
| TransE | 0.9839 | ~146s |
| HashGNN | 0.9923 | ~624s |

GraphSAGE ottiene la precisione più alta. TransE è il più efficiente: sacrifica ~0.01 di AUC per un training 3x più veloce, vantaggio rilevante in scenari con grafi di scala industriale. HashGNN conferma la robustezza su grafi eterogenei ma richiede più epoche per convergere.

### Benchmark infrastrutturale

| Configurazione | Tempo estrazione |
|---------------|-----------------|
| 4 nodi | ~37s |
| 2 nodi | ~34s |
| 1 nodo | ~33s |

Con query sequenziali il cluster non produce speedup significativo rispetto al singolo nodo: il bottleneck è la capacità di I/O della query, non la disponibilità di nodi. L'overhead di coordinazione del cluster compensa il vantaggio del parallelismo in questo scenario di estrazione batch.